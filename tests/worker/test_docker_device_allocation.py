from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from gpustack_runtime.deployer import (
    Container,
    ContainerExecution,
    ContainerProfileEnum,
    DockerDeployer,
)
from gpustack_runtime.deployer.docker import DockerWorkloadPlan

from gpustack.worker.backends.custom import create_workload
from gpustack.worker.backends.base import InferenceServer
from gpustack.schemas.models import ComputedResourceClaim


@pytest.mark.parametrize("mode", ["slice", "whole"])
@pytest.mark.parametrize("phase", ["create", "after_pull", "start"])
@pytest.mark.parametrize("actual_id", ["replacement-engine", None])
def test_protected_launch_checks_the_client_that_will_run_it(
    monkeypatch, mode, phase, actual_id
):
    from gpustack_runtime.deployer import OperationError
    from gpustack.worker import docker_slice
    from gpustack.worker.docker_devices import AllocatedDockerDeployer

    label = "gpustack.ai/docker-daemon-id"
    assigned_client = Mock()
    assigned_client.info.return_value = {"ID": "original-engine"}
    actual_client = Mock()
    actual_client.info.return_value = {"ID": actual_id}
    actual_client.api.containers.return_value = []
    runner = Mock(name="runner", status="created")
    broker = Mock(name="broker", status="created")
    if mode == "slice":
        deployer = object.__new__(docker_slice.DockerSliceDeployer)
        deployer._check_authority = lambda: assigned_client.info()["ID"]
        deployer._uploaded_containers = [runner, broker]
        containers = [runner, broker]
    else:
        deployer = object.__new__(AllocatedDockerDeployer)
        deployer.assignments = {}
        containers = [runner]
    deployer._client = actual_client
    deployer._expected_daemon_id = assigned_client.info()["ID"]
    create, start = Mock(), Mock()
    monkeypatch.setattr(DockerDeployer, "_create", create)
    monkeypatch.setattr(DockerDeployer, "_get_image", Mock(return_value="image"))
    monkeypatch.setattr(DockerDeployer, "_start_containers", start)
    plan = DockerWorkloadPlan(
        name="protected",
        labels={label: "original-engine"},
        containers=[Container(name="default", image="runner:test")],
    )
    with pytest.raises(OperationError, match="Docker daemon"):
        if phase == "create":
            deployer._create(plan)
        elif phase == "after_pull":
            deployer._get_image("runner:test")
        else:
            deployer._start_containers(containers)
    create.assert_not_called()
    start.assert_not_called()


def test_cache_inventory_blocks_old_gpu_cache_and_preserves_a_live_slice_fence():
    from gpustack_runtime.deployer.docker import _LABEL_COMPONENT_NAME
    from gpustack.worker.docker_devices import docker_cache_inventory

    broker = {
        "Labels": {_LABEL_COMPONENT_NAME: "gpu-slice-hostpid"},
        "State": "running",
    }
    legacy = {"Labels": {"type": "cache-service"}, "State": "running"}
    cpu = {
        "Labels": {
            "type": "cache-service",
            "cache-service-instance-id": "21",
            "gpustack.ai/docker-device-allocation": "cpu",
            "gpustack.ai/lmcache-host-transfer": "engine_driven",
        },
        "State": "running",
    }
    report = docker_cache_inventory([broker, legacy, cpu], opted_in=False)
    assert report.protected and report.unisolated_cache
    assert report.host_transfer_ids == [21]
    assert not docker_cache_inventory([broker, cpu], opted_in=True).unisolated_cache
    assert not docker_cache_inventory([cpu], opted_in=False).protected


def test_engine_inventory_includes_legacy_caches_without_counting_runtime_helpers():
    from gpustack_runtime.deployer.docker import _LABEL_COMPONENT
    from gpustack.worker.docker_devices import docker_cache_inventory_on

    records = [{"Labels": {"type": "cache-service"}, "State": "running"}]
    client = Mock()

    def containers(**kwargs):
        assert kwargs["all"]
        filters = kwargs.get("filters", {}).get("label", [])
        selectors = [label.split("=", 1) for label in filters]
        return [
            record
            for record in records
            if all((record.get("Labels") or {}).get(k) == v for k, v in selectors)
        ]

    client.api.containers.side_effect = containers
    assert docker_cache_inventory_on(client).unisolated_cache
    records[:] = [
        {"Labels": {"type": "cache-service", _LABEL_COMPONENT: role}}
        for role in ("pause", "unhealthy-restart")
    ] + [{"Labels": None}]
    assert not docker_cache_inventory_on(client).unisolated_cache


def test_existing_gpu_cache_without_labels_is_rejected_as_unverified():
    from gpustack_runtime.deployer import OperationError
    from gpustack.worker.docker_devices import GPUCacheDockerDeployer

    deployer = object.__new__(GPUCacheDockerDeployer)
    with pytest.raises(OperationError, match="verify GPU cache RUN container labels"):
        deployer._start_containers([SimpleNamespace(labels=None)])


@pytest.mark.parametrize("slice_kind", ["none", "old-runner", "new-runner"])
def test_gpu_cache_rechecks_for_a_slice_after_its_run_container_is_created(
    monkeypatch, slice_kind
):
    from gpustack_runtime import envs
    from gpustack_runtime.deployer import OperationError
    from gpustack_runtime.deployer.docker import _LABEL_COMPONENT
    from gpustack.worker import docker_devices

    records = []
    preflight_client = Mock()
    preflight_client.api.containers.return_value = []
    client = Mock()
    client.api.containers.side_effect = lambda **kwargs: list(records)
    monkeypatch.setattr(
        DockerDeployer,
        "_get_client",
        staticmethod(lambda **kw: preflight_client if kw.get("timeout") else client),
    )
    monkeypatch.setattr(DockerDeployer, "is_supported", staticmethod(lambda: True))
    monkeypatch.delenv("GPUSTACK_DOCKER_SLICE_GPU_UUIDS", raising=False)
    cache = SimpleNamespace(
        name="cache-run-0",
        status="created",
        labels={"type": "cache-service", _LABEL_COMPONENT: "run"},
        start=Mock(),
        remove=Mock(),
    )

    def create(deployer, workload, **kwargs):
        assert deployer._client is client
        if slice_kind == "old-runner":
            # This Runner predates the explicit label and its broker is gone.
            records.append(
                {
                    "Labels": {_LABEL_COMPONENT: "run"},
                    "Mounts": [{"Destination": "/run/gpustack-slice-hostpid"}],
                    "State": "running",
                }
            )
        if slice_kind == "new-runner":
            records.append(
                {
                    "Labels": {
                        _LABEL_COMPONENT: "run",
                        "gpustack.ai/docker-gpu-slice": "true",
                    },
                    "State": "created",
                }
            )
        records.append({"Labels": cache.labels, "State": cache.status})
        deployer._upload_ephemeral_files(workload.containers[0], cache)
        deployer._start_containers([cache])

    monkeypatch.setattr(DockerDeployer, "_create", create)
    monkeypatch.setattr(
        docker_devices,
        "runtime_create_workload",
        lambda workload: create(DockerDeployer(), workload),
    )
    key = envs.GPUSTACK_RUNTIME_DETECT_BACKEND_MAP_RESOURCE_KEY["cuda"]
    workload = DockerWorkloadPlan(
        name="cache",
        labels={"type": "cache-service"},
        containers=[
            Container(name="default", image="cache:test", resources={key: "all"})
        ],
    )
    if slice_kind != "none":
        with pytest.raises(OperationError, match="GPU slicing"):
            create_workload(workload)
        cache.start.assert_not_called()
        cache.remove.assert_called_once_with()
    else:
        create_workload(workload)
        cache.start.assert_called_once_with()
        cache.remove.assert_not_called()
    preflight_client.api.containers.assert_called_once()
    client.api.containers.assert_called_once()


@pytest.mark.parametrize("slice_enabled", [True, False])
def test_cpu_runner_never_inherits_workers_nvidia_devices(monkeypatch, slice_enabled):
    """Exercise the custom Runner entry point and the pinned Docker mirror."""
    if slice_enabled:
        monkeypatch.setenv("GPUSTACK_DOCKER_SLICE_GPU_UUIDS", "GPU-example")
    else:
        monkeypatch.delenv("GPUSTACK_DOCKER_SLICE_GPU_UUIDS", raising=False)
    host_request = {"Driver": "nvidia", "Count": -1, "Capabilities": [["gpu"]]}
    worker = SimpleNamespace(
        short_id="worker",
        image=SimpleNamespace(attrs={"Config": {"Env": []}}),
        attrs={
            "HostConfig": {"Runtime": "nvidia", "DeviceRequests": [host_request]},
            "Config": {"Env": ["NVIDIA_VISIBLE_DEVICES=all"]},
            "Mounts": [],
        },
    )
    monkeypatch.setattr(DockerDeployer, "_find_self_container", lambda self: worker)
    monkeypatch.setattr(DockerDeployer, "is_supported", staticmethod(lambda: True))
    monkeypatch.setattr(
        DockerDeployer, "_get_client", staticmethod(lambda **kw: Mock())
    )
    captured = []

    def capture(self, workload, **kwargs):
        self._prepare_mirrored_deployment()
        c = workload.containers[0]
        captured.append(
            self._mutate_create_options(
                {
                    "name": "tiny-run-0",
                    "privileged": c.execution.privileged,
                    "environment": {},
                    "mounts": [],
                    "labels": None,
                }
            )
        )

    monkeypatch.setattr(DockerDeployer, "create", capture)
    plan = DockerWorkloadPlan(
        name="tiny",
        containers=[
            Container(
                image="repo/auto",
                name="default",
                profile=ContainerProfileEnum.RUN,
                execution=ContainerExecution(privileged=True),
            )
        ],
    )
    create_workload(plan)
    (options,) = captured
    assert options["privileged"] is False
    assert not options.get("device_requests")
    assert options["environment"]["NVIDIA_VISIBLE_DEVICES"] == "void"
    assert options["environment"]["CUDA_VISIBLE_DEVICES"] == ""


def test_whole_model_uses_reserved_uuid_on_the_worker():
    from gpustack.worker.backends.vllm import VLLMServer

    backend = object.__new__(VLLMServer)
    backend._model_instance = SimpleNamespace(
        distributed_servers=None,
        gpu_indexes=[0],
        gpu_type="cuda",
        computed_resource_claim=ComputedResourceClaim(docker_gpu_uuids={0: "GPU-A"}),
    )
    a = SimpleNamespace(index=1, type="cuda", uuid="GPU-A")
    b = SimpleNamespace(index=0, type="cuda", uuid="GPU-B")
    backend._worker = SimpleNamespace(status=SimpleNamespace(gpu_devices=[b, a]))
    assert InferenceServer._get_selected_gpu_devices(backend) == [a]
    InferenceServer._get_selected_gpu_devices.cache_clear()
    backend._worker.status.gpu_devices = [b]
    with pytest.raises(RuntimeError, match="physical CUDA GPU"):
        InferenceServer._get_selected_gpu_devices(backend)


def test_protected_workload_plan_carries_this_workers_daemon_id(monkeypatch):
    from gpustack.worker.backends import base
    from gpustack.worker.backends.vllm import VLLMServer
    from gpustack.worker.docker_daemon import DOCKER_DAEMON_ID
    from tests.utils.model import new_model_instance

    backend = object.__new__(VLLMServer)
    backend._model = SimpleNamespace(gpu_type_selector=None)
    backend._config = None
    backend._fallback_registry = None
    backend._model_instance = new_model_instance(
        1,
        "deployment",
        model_id=1,
        worker_id=1,
        computed_resource_claim=ComputedResourceClaim(
            docker_slice_exclusive=True,
            docker_daemon_ids={1: "primary-engine", 2: "local-engine"},
        ),
    )
    backend._worker = SimpleNamespace(id=2)
    plan = DockerWorkloadPlan(
        name="deployment",
        labels={"existing": "label"},
        containers=[Container(name="default", image="runner:test")],
    )
    monkeypatch.setattr(base, "transform_workload_plan", lambda *_: plan)
    assert backend._transform_workload_plan(plan).labels == {
        "existing": "label",
        DOCKER_DAEMON_ID: "local-engine",
    }
    backend._worker.id = 3
    with pytest.raises(RuntimeError, match="bound Docker daemon"):
        backend._transform_workload_plan(plan)


@pytest.mark.parametrize("sidecar_uses_gpu", [False, True], ids=["router", "ray-head"])
def test_whole_gpu_uses_per_container_device_requests(monkeypatch, sidecar_uses_gpu):
    from gpustack_runtime import envs
    from gpustack.worker.docker_devices import ASSIGNED_GPUS

    key = envs.GPUSTACK_RUNTIME_DETECT_BACKEND_MAP_RESOURCE_KEY["cuda"]
    worker = SimpleNamespace(
        short_id="worker",
        image=SimpleNamespace(attrs={"Config": {"Env": []}}),
        attrs={
            "HostConfig": {
                "Runtime": "nvidia",
                "DeviceRequests": [
                    {"Driver": "nvidia", "Count": -1, "Capabilities": [["gpu"]]}
                ],
            },
            "Config": {"Env": []},
            "Mounts": [],
        },
    )
    monkeypatch.setattr(DockerDeployer, "_find_self_container", lambda self: worker)
    monkeypatch.setattr(
        DockerDeployer, "_get_client", staticmethod(lambda **kw: Mock())
    )
    captures = []

    def capture(self, workload, **kwargs):
        self._prepare_mirrored_deployment()
        for i, c in enumerate(workload.containers):
            captures.append(
                self._mutate_create_options(
                    {
                        "name": f"model-run-{i}",
                        "privileged": c.execution.privileged,
                        "environment": {},
                    }
                )
            )

    monkeypatch.setattr(DockerDeployer, "create", capture)
    engine_resources = {key: "0"}
    create_workload(
        DockerWorkloadPlan(
            name="model",
            labels={ASSIGNED_GPUS: "GPU-physical"},
            containers=[
                Container(
                    name="engine", image="repo/engine", resources=engine_resources
                ),
                Container(
                    name="ray-head" if sidecar_uses_gpu else "router",
                    image="repo/sidecar",
                    resources=engine_resources if sidecar_uses_gpu else None,
                ),
            ],
        )
    )
    engine, sidecar = captures
    assert engine["device_requests"][0]["DeviceIDs"] == ["GPU-physical"]
    assert engine["environment"]["CUDA_VISIBLE_DEVICES"] == "0"
    if sidecar_uses_gpu:
        assert sidecar["device_requests"] == engine["device_requests"]
        assert sidecar["environment"]["CUDA_VISIBLE_DEVICES"] == "0"
    else:
        assert not sidecar["device_requests"]
    assert not engine["privileged"] and not sidecar["privileged"]
    assert engine_resources == {key: "0"}


def test_whole_gpu_keeps_explicit_rdma_devices_without_exposing_other_gpus(monkeypatch):
    from gpustack.worker.docker_devices import AllocatedDockerDeployer

    rdma = "/dev/infiniband/uverbs0"
    cm = "/dev/infiniband/rdma_cm"
    gpu = "/dev/nvidia0"
    worker = SimpleNamespace(
        short_id="worker",
        image=SimpleNamespace(attrs={"Config": {"Env": []}}),
        attrs={
            "HostConfig": {
                "Runtime": "nvidia",
                "DeviceRequests": [
                    {"Driver": "nvidia", "Count": -1, "Capabilities": [["gpu"]]}
                ],
                "Devices": [
                    {
                        "PathOnHost": source,
                        "PathInContainer": target,
                        "CgroupPermissions": mode,
                    }
                    for source, target, mode in [
                        (rdma, rdma, "rw"),
                        (cm, cm, "rwm"),
                        (gpu, gpu, "rwm"),
                        (gpu, rdma + "2", "rwm"),
                        ("/dev/infiniband/../nvidia0", rdma + "3", "rwm"),
                    ]
                ],
            },
            "Config": {"Env": []},
            "Mounts": [],
        },
    )
    monkeypatch.setattr(DockerDeployer, "_find_self_container", lambda self: worker)
    dep = object.__new__(AllocatedDockerDeployer)
    dep.assignments = {"model": ("GPU-physical",)}
    dep._prepare_mirrored_deployment()
    opts = dep._mutate_create_options({"name": "model", "privileged": True})
    assert opts["devices"] == [f"{rdma}:{rdma}:rw", f"{cm}:{cm}:rwm"]
    assert opts["cap_add"] == ["IPC_LOCK"]
    assert opts["device_requests"][0]["DeviceIDs"] == ["GPU-physical"]
    assert len(opts["device_requests"]) == 1
    assert not opts["privileged"]


def test_other_vendor_device_request_keeps_only_its_devices_on_slice_host(monkeypatch):
    from gpustack.worker.docker_devices import AllocatedDockerDeployer

    def mirror_init(self):
        self._mutate_create_options = lambda opts: opts

    monkeypatch.setattr(DockerDeployer, "_prepare_mirrored_deployment", mirror_init)
    dep = object.__new__(AllocatedDockerDeployer)
    dep.assignments = {"amd": None}
    dep._prepare_mirrored_deployment()
    amd = {"Driver": "cdi", "DeviceIDs": ["amd.com/gpu=0"]}
    opts = dep._mutate_create_options(
        {
            "name": "amd",
            "privileged": True,
            "device_requests": [amd, {"Driver": "nvidia", "Count": -1}],
            "devices": ["/dev/kfd:/dev/kfd:rwm", "/dev/nvidia0:/dev/nvidia0:rwm"],
        }
    )
    assert opts["device_requests"] == [amd]
    assert opts["devices"] == ["/dev/kfd:/dev/kfd:rwm"]
    assert opts["environment"]["NVIDIA_VISIBLE_DEVICES"] == "void"
    assert not opts["privileged"]
