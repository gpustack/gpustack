import io
import tarfile
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from pydantic import SecretStr

from gpustack.client.motor_client import get_motor_launch_material
from gpustack.worker.motor_deployer import (
    MotorDockerDeployer,
    assert_runtime_contract,
    motor_docker_options,
)


@pytest.mark.parametrize(
    ('status', 'message'),
    [(409, r'KV Conductor is not ready \(HTTP 409\)'), (200, 'validation errors')],
)
def test_motor_launch_errors_explain_failure_without_showing_private_material(
    status, message
):
    instance = SimpleNamespace(
        id=1, pd_revision_id=2, group_id="group", restart_count=0, spec_digest="digest"
    )
    clientset = Mock()
    clientset.http_client.get_httpx_client.return_value.get.return_value = (
        httpx.Response(
            status,
            json={"message": "private-material", "management_key": "private-material"},
        )
    )

    with pytest.raises(ValueError, match=message) as error:
        get_motor_launch_material(clientset, instance)

    assert "private-material" not in str(error.value)


def test_motor_cpu_runtime_drops_host_accelerators_and_privilege():
    assert_runtime_contract()
    mirrored = {
        "privileged": True,
        "runtime": "ascend",
        "devices": ["/dev/davinci0"],
        "mounts": ["engine-weights"],
        "ipc_mode": "host",
        "pid_mode": "host",
        "environment": {"ASCEND_RT_VISIBLE_DEVICES": "0"},
    }
    options = motor_docker_options(mirrored, {"TZ": "UTC"})

    assert options["runtime"] == "runc"
    assert not options["privileged"]
    assert not options["devices"]
    assert not options["device_requests"]
    assert not options["mounts"]
    assert options["ipc_mode"] == "private"
    assert options["pid_mode"] != "host"
    assert options["user"] == "1000:1000"
    assert "ASCEND_RT_VISIBLE_DEVICES" not in options["environment"]


def test_motor_offline_cpu_tokenizer_has_a_writable_compiler_cache():
    env = motor_docker_options({}, tokenizer_offline=True)["environment"]
    assert env["TORCHINDUCTOR_CACHE_DIR"] == "/tmp/gpustack-motor-torchinductor"
    assert env["TORCH_DEVICE_BACKEND_AUTOLOAD"] == "0"
    assert env["HF_HUB_OFFLINE"] == env["TRANSFORMERS_OFFLINE"] == "1"


@pytest.mark.parametrize(
    "name", ["TORCHINDUCTOR_CACHE_DIR", "TORCH_DEVICE_BACKEND_AUTOLOAD"]
)
def test_motor_keeps_the_cpu_tokenizer_environment_platform_managed(name):
    with pytest.raises(
        ValueError, match="Motor environment variables are platform managed"
    ):
        motor_docker_options({}, {name: "override"}, tokenizer_offline=True)


def test_management_key_arrives_only_in_late_private_file():
    deployer = MotorDockerDeployer.__new__(MotorDockerDeployer)
    deployer._motor_key = SecretStr("fixture-management-key")
    deployer._motor_config = {"config": "nonsecret"}
    writes = {}

    def put_archive(path, data):
        writes[path] = data
        return True

    deployer._upload_ephemeral_files(None, SimpleNamespace(put_archive=put_archive))
    with tarfile.open(fileobj=io.BytesIO(writes["/"])) as uploaded:
        key = uploaded.getmember("run/gpustack-motor/management.key")
        assert (key.uid, key.gid, key.mode) == (1000, 1000, 0o600)
        assert uploaded.extractfile(key).read() == b"fixture-management-key"
        cfg = uploaded.extractfile("run/gpustack-motor/coordinator.json").read()
        assert b"fixture-management-key" not in cfg


def test_motor_process_readiness_uses_the_management_port(monkeypatch):
    from unittest.mock import Mock

    from gpustack.schemas.models import PortBand
    from gpustack.worker import serve_manager

    model = SimpleNamespace(
        _frozen_pd_mode=SimpleNamespace(router=SimpleNamespace(adapter="motor_v1"))
    )
    router = SimpleNamespace(
        role="router",
        worker_ip="::1",
        port=40100,
        named_ports={"management": PortBand(base=40101)},
    )
    response = Mock(status_code=200)
    response.json.return_value = {"ready": True}
    probe = Mock(return_value=response)
    monkeypatch.setattr(serve_manager.requests, "get", probe)

    assert serve_manager.is_ready("Custom", router, "/v1/models", model)
    probe.assert_called_once_with("http://[::1]:40101/readiness", timeout=1)
    response.json.return_value = {"ready": False}
    assert not serve_manager.is_ready("Custom", router, "/v1/models", model)
    router.named_ports.clear()
    assert not serve_manager.is_ready("Custom", router, "/v1/models", model)


def test_conductor_uses_its_dedicated_readiness_contract(monkeypatch):
    from unittest.mock import Mock

    from gpustack.worker import serve_manager
    from gpustack.worker.backends import kv_conductor

    probe = Mock(return_value=True)
    monkeypatch.setattr(kv_conductor, "kv_conductor_ready", probe)
    instance = SimpleNamespace(role="kv-conductor", worker_ip="10.0.0.2", port=42000)

    assert serve_manager.is_ready("Custom", instance, "/health")
    probe.assert_called_once_with("10.0.0.2", 42000)
