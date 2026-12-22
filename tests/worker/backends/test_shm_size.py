import logging
import types
from unittest.mock import MagicMock, Mock

import pytest

from gpustack.utils.unit import BYTES_TO_GIB, BYTES_TO_MIB
from gpustack.worker.backends.base import (
    DEFAULT_SHM_SIZE_GIB,
    InferenceServer,
)
from gpustack.worker.backends.custom import CustomServer


class _DummyServer(InferenceServer):
    def start(self):
        pass


def _make_server(total_ram=None, reserved_ram=0):
    server = object.__new__(_DummyServer)
    if total_ram is None:
        server._worker = None
    else:
        server._worker = types.SimpleNamespace(
            status=types.SimpleNamespace(
                memory=types.SimpleNamespace(total=total_ram),
            ),
            system_reserved=types.SimpleNamespace(ram=reserved_ram),
        )
    return server


@pytest.mark.parametrize(
    "total_ram,reserved_ram,expected_bytes",
    [
        (2048 * BYTES_TO_GIB, 0, 1024 * BYTES_TO_GIB),
        (64 * BYTES_TO_GIB, 8 * BYTES_TO_GIB, 28 * BYTES_TO_GIB),
        (16 * BYTES_TO_GIB, 0, 8 * BYTES_TO_GIB),
        (None, 0, int(DEFAULT_SHM_SIZE_GIB * BYTES_TO_GIB)),
        (0, 0, int(DEFAULT_SHM_SIZE_GIB * BYTES_TO_GIB)),
        (
            64 * BYTES_TO_GIB,
            64 * BYTES_TO_GIB,
            int(DEFAULT_SHM_SIZE_GIB * BYTES_TO_GIB),
        ),
        # Non-finite, boolean, negative, or mock metadata must be safely ignored.
        (True, 0, int(DEFAULT_SHM_SIZE_GIB * BYTES_TO_GIB)),
        (float("inf"), 0, int(DEFAULT_SHM_SIZE_GIB * BYTES_TO_GIB)),
        (64 * BYTES_TO_GIB, -8 * BYTES_TO_GIB, 32 * BYTES_TO_GIB),
        (64 * BYTES_TO_GIB, True, 32 * BYTES_TO_GIB),
        (64 * BYTES_TO_GIB, float("inf"), 32 * BYTES_TO_GIB),
        (64 * BYTES_TO_GIB, Mock(), 32 * BYTES_TO_GIB),
        (64 * BYTES_TO_GIB, MagicMock(), 32 * BYTES_TO_GIB),
    ],
)
def test_default_shm_size_follows_half_allocatable_ram(
    total_ram, reserved_ram, expected_bytes
):
    server = _make_server(total_ram=total_ram, reserved_ram=reserved_ram)
    config = server._get_container_env_config({})
    assert server._resolve_shm_size(config) == expected_bytes


@pytest.mark.parametrize(
    "total_ram,resources,expected_bytes",
    [
        (
            2048 * BYTES_TO_GIB,
            {"cpu": 1, "memory": 2 * BYTES_TO_GIB},
            1 * BYTES_TO_GIB,
        ),
        (
            2048 * BYTES_TO_GIB,
            {"memory": "4Gi"},
            2 * BYTES_TO_GIB,
        ),
        (
            2048 * BYTES_TO_GIB,
            {"memory": "512Mi"},
            256 * BYTES_TO_MIB,
        ),
        (
            16 * BYTES_TO_GIB,
            {"memory": "32Gi"},
            8 * BYTES_TO_GIB,
        ),
        (
            2048 * BYTES_TO_GIB,
            {"nvidia.com/gpu": "8"},
            1024 * BYTES_TO_GIB,
        ),
    ],
)
def test_default_shm_size_caps_to_half_container_memory_limit(
    total_ram, resources, expected_bytes
):
    server = _make_server(total_ram=total_ram)
    config = server._get_container_env_config({})
    assert server._resolve_shm_size(config, resources) == expected_bytes


@pytest.mark.parametrize(
    "raw_value,expected_bytes",
    [
        ("64", 64 * BYTES_TO_GIB),
        ("1.5", int(1.5 * BYTES_TO_GIB)),
        ("512", 512 * BYTES_TO_GIB),
    ],
)
def test_explicit_shm_size_env_overrides_default_and_memory_cap(
    raw_value, expected_bytes
):
    server = _make_server(total_ram=2048 * BYTES_TO_GIB)
    env = {"GPUSTACK_MODEL_RUNTIME_SHM_SIZE_GIB": raw_value}
    config = server._get_container_env_config(env)
    assert config.shm_size_explicit is True
    assert (
        server._resolve_shm_size(config, {"memory": 2 * BYTES_TO_GIB}) == expected_bytes
    )


@pytest.mark.parametrize("raw_value", ["invalid", "0", "-4", "nan", "inf", "1e-10"])
def test_invalid_shm_size_env_falls_back_to_dynamic_default(raw_value, caplog):
    server = _make_server(total_ram=128 * BYTES_TO_GIB, reserved_ram=8 * BYTES_TO_GIB)
    env = {"GPUSTACK_MODEL_RUNTIME_SHM_SIZE_GIB": raw_value}
    with caplog.at_level(logging.WARNING):
        config = server._get_container_env_config(env)
    assert config.shm_size_explicit is False
    assert server._resolve_shm_size(config) == 60 * BYTES_TO_GIB
    assert server._resolve_shm_size(config, {"memory": "2Gi"}) == 1 * BYTES_TO_GIB
    assert "Invalid GPUSTACK_MODEL_RUNTIME_SHM_SIZE_GIB value" in caplog.text


def test_explicit_shm_size_with_host_ipc_logs_warning(caplog):
    server = _make_server(total_ram=128 * BYTES_TO_GIB)
    env = {"GPUSTACK_MODEL_RUNTIME_SHM_SIZE_GIB": "64"}
    config = server._get_container_env_config(env)
    with caplog.at_level(logging.WARNING):
        shm_bytes = server._resolve_shm_size(config, host_ipc=True)
    assert shm_bytes == 64 * BYTES_TO_GIB
    assert "ignored when host_ipc is enabled" in caplog.text


def test_default_shm_size_with_host_ipc_does_not_warn(caplog):
    server = _make_server(total_ram=128 * BYTES_TO_GIB)
    config = server._get_container_env_config({})
    with caplog.at_level(logging.WARNING):
        shm_bytes = server._resolve_shm_size(config, host_ipc=True)
    assert shm_bytes == 64 * BYTES_TO_GIB
    assert "ignored when host_ipc is enabled" not in caplog.text


def test_format_shm_size_for_log():
    assert InferenceServer._format_shm_size_for_log(64 * BYTES_TO_GIB, False) == (
        "64.0 GiB"
    )
    assert InferenceServer._format_shm_size_for_log(64 * BYTES_TO_GIB, True) == (
        "host (ignored under host_ipc)"
    )


@pytest.mark.parametrize(
    "resources,host_ipc,expected_shm_bytes,expected_log_fragment",
    [
        (
            {"cpu": 1, "memory": 2 * BYTES_TO_GIB},
            False,
            1 * BYTES_TO_GIB,
            "shm_size: 1.0 GiB, host_ipc: False",
        ),
        (
            {"nvidia.com/gpu": "8"},
            False,
            1024 * BYTES_TO_GIB,
            "shm_size: 1024.0 GiB, host_ipc: False",
        ),
        (
            {"nvidia.com/gpu": "8"},
            True,
            1024 * BYTES_TO_GIB,
            "shm_size: host (ignored under host_ipc), host_ipc: True",
        ),
    ],
)
def test_custom_backend_wires_shm_size_and_log(
    monkeypatch,
    caplog,
    resources,
    host_ipc,
    expected_shm_bytes,
    expected_log_fragment,
):
    backend = CustomServer.__new__(CustomServer)
    backend._worker = types.SimpleNamespace(
        status=types.SimpleNamespace(
            memory=types.SimpleNamespace(total=2048 * BYTES_TO_GIB),
        ),
        system_reserved=types.SimpleNamespace(ram=0),
    )
    backend._model_spec = types.SimpleNamespace(
        image_name="gpustack/runner:test",
        env={},
        disaggregation=None,
        roles=[],
    )
    backend._model = types.SimpleNamespace(
        image_name="gpustack/runner:test",
        env={},
        disaggregation=None,
        roles=[],
        backend_version=None,
    )
    backend.inference_backend = None
    backend._router_launch = None
    backend._config = types.SimpleNamespace(
        log_otlp_ca_file=None,
        log_otlp_authorization=None,
        log_pod_release=None,
        log_otlp_endpoint=None,
        effective_trace_otlp_endpoint=None,
        _local_trace_proxy_endpoint=None,
        get_trace_tls_dir=lambda: None,
    )
    backend._model_instance = types.SimpleNamespace(
        id=1, name="test-instance", model_id=1, role=None, restart_count=0
    )
    backend._get_configured_image = lambda: "gpustack/runner:test"
    backend._get_configured_resources = lambda: dict(resources)
    backend._get_configured_mounts = lambda: []
    backend._get_configured_ports = lambda: []
    backend._host_ipc_enabled = lambda: host_ipc
    backend._transform_workload_plan = lambda plan, **_: plan

    workloads = []
    monkeypatch.setattr(
        "gpustack.worker.backends.custom.create_workload", workloads.append
    )
    with caplog.at_level(logging.INFO):
        backend._create_workload(
            deployment_metadata=types.SimpleNamespace(name="test-instance"),
            command=None,
            command_args=["serve"],
            env={},
        )

    assert len(workloads) == 1
    assert workloads[0].shm_size == expected_shm_bytes
    assert workloads[0].host_ipc is host_ipc
    assert expected_log_fragment in caplog.text
