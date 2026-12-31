from types import SimpleNamespace
from unittest.mock import MagicMock

import docker
import pytest

from gpustack_runtime import envs as runtime_envs
from gpustack_runtime.deployer.docker import DockerDeployer, DockerWorkloadPlan
from gpustack_runtime.deployer import kubernetes as kubernetes_runtime

from gpustack.policies.base import ModelInstanceScheduleCandidate
from gpustack.scheduler.scheduler import _snapshot_container_resources
from gpustack.schemas.models import (
    ComputedResourceClaim,
    DistributedServers,
    GPUTypeSelector,
    Model,
    ModelInstanceSubordinateWorker,
    RoleResources,
    RoleSpec,
    ROUTER_DEFAULT_CPU,
    ROUTER_DEFAULT_MEMORY,
)
from gpustack.worker.backends import base, custom
from tests.utils.model import new_model_instance

GIB = 1024**3


@pytest.fixture
def frontend(config, monkeypatch):
    backend = custom.CustomServer.__new__(custom.CustomServer)
    backend._model = Model(
        name="frontend",
        source="local_path",
        local_path="/models/tokenizer",
        backend="Custom",
        image_name="test:frontend",
        run_command="python -m frontend",
        env={"GPUSTACK_NON_MODEL_WORKLOAD": "true"},
    )
    backend._model_instance = new_model_instance(1, "frontend", 1, worker_id=1)
    backend._model_instance.backend = "Custom"
    backend._model_instance.computed_resource_claim = ComputedResourceClaim(
        ram=2 * GIB,
        vram={},
        non_model_workload=True,
    )
    backend._config = config
    backend._worker = SimpleNamespace(id=1, status=SimpleNamespace(gpu_devices=[]))
    backend._get_configured_image = lambda: "test:frontend"
    backend._get_configured_mounts = lambda: []
    backend._get_configured_ports = lambda: []
    backend._host_ipc_enabled = lambda: False
    monkeypatch.setattr(
        "gpustack.utils.runtime.DockerDeployer.is_supported", lambda *_: False
    )
    monkeypatch.setattr(DockerDeployer, "_get_client", lambda *_: None)
    monkeypatch.setattr(
        runtime_envs, "GPUSTACK_RUNTIME_DEPLOY_MIRRORED_DEPLOYMENT", False
    )
    return backend


def test_get_model_reads_non_model_resources(frontend, expected_resources):
    model = frontend._model
    frontend._clientset = MagicMock()
    frontend._clientset.models.get.return_value = model
    frontend._clientset.model_instances.get.return_value = frontend._model_instance

    frontend.get_model()

    assert frontend._model is model
    assert frontend._get_configured_resources() == expected_resources
    frontend._clientset.models.get.assert_called_once_with(
        id=frontend._model_instance.model_id, use_cache=True
    )
    frontend._clientset.model_instances.get.assert_not_called()


@pytest.fixture(
    params=[
        {},
        {"cpu": 1.5},
        {"memory": 64 * 1024**2},
        {"cpu": 2.0, "memory": 4 * GIB},
    ],
    ids=["undeclared", "cpu-only", "ram-only", "both"],
)
def expected_resources(frontend, request):
    for resource, value in request.param.items():
        key = (
            "GPUSTACK_MODEL_CPU_CLAIM"
            if resource == "cpu"
            else "GPUSTACK_MODEL_RAM_CLAIM"
        )
        frontend._model.env[key] = str(value)
    expected = {"memory": 2 * GIB, **request.param}
    frontend._model_instance.computed_resource_claim = ComputedResourceClaim(
        ram=expected["memory"],
        vram={},
        cpu=expected.get("cpu"),
        non_model_workload=True,
    )
    return expected


def capture_workload(monkeypatch, backend, env=None):
    plans = []
    if not hasattr(backend, "_clientset"):
        backend._clientset = MagicMock()
    backend._clientset.model_instances.get.return_value = backend._model_instance
    monkeypatch.setattr(custom, "create_workload", plans.append)
    if env is None:
        env = {
            "CUDA_VISIBLE_DEVICES": "-1",
            "NVIDIA_VISIBLE_DEVICES": "all",
            "APP_SETTING": "keep",
        }
    backend._create_workload(
        SimpleNamespace(name="frontend"),
        ["python3"],
        ["-m", "frontend"],
        env,
    )
    assert len(plans) == 1
    return plans[0]


def test_frontend_plan_uses_ram_default_and_explicit_resource_overrides(
    monkeypatch, frontend, expected_resources
):
    # Even a stale instance binding cannot turn this service into a GPU request.
    frontend._model_instance.gpu_indexes = [0]
    monkeypatch.setattr(base, "_is_kubernetes_deployer", lambda: True)
    plan = capture_workload(monkeypatch, frontend)
    assert not {
        base.REQUIRED_ACCELERATOR_ANNOTATION,
        base.REQUIRED_ACCELERATOR_INDEX,
    }.intersection(plan.annotations or {})
    assert plan.instance_type is None
    container = plan.containers[0]
    assert container.resources == expected_resources
    assert container.execution.privileged
    env = {item.name: item.value for item in container.envs}
    assert env["CUDA_VISIBLE_DEVICES"] == "-1"
    assert env["NVIDIA_VISIBLE_DEVICES"] == "all"
    assert "ASCEND_VISIBLE_DEVICES" not in env
    assert "TORCH_DEVICE_BACKEND_AUTOLOAD" not in env
    assert env["APP_SETTING"] == "keep"


@pytest.mark.parametrize(
    "device_env",
    [
        {},
        {
            "NVIDIA_VISIBLE_DEVICES": "0",
            "ASCEND_VISIBLE_DEVICES": "1",
            "CUDA_VISIBLE_DEVICES": "1",
            "TORCH_DEVICE_BACKEND_AUTOLOAD": "1",
        },
        {"CUDA_VISIBLE_DEVICES": "-1", "TORCH_DEVICE_BACKEND_AUTOLOAD": "0"},
    ],
)
def test_non_model_preserves_runtime_device_environment(
    monkeypatch, frontend, device_env
):
    plan = capture_workload(monkeypatch, frontend, env=device_env)
    env = {item.name: item.value for item in plan.containers[0].envs}
    assert env == device_env


@pytest.mark.parametrize("mirrored", [False, True])
@pytest.mark.parametrize(
    "device_env",
    [
        {},
        {"CUDA_VISIBLE_DEVICES": "-1", "TORCH_DEVICE_BACKEND_AUTOLOAD": "0"},
        {"CUDA_VISIBLE_DEVICES": "1", "TORCH_DEVICE_BACKEND_AUTOLOAD": "1"},
    ],
)
def test_docker_conversion_preserves_cpu_resources_and_gpu_visibility(
    monkeypatch, frontend, mirrored, device_env, expected_resources
):
    monkeypatch.setattr(
        "gpustack.utils.runtime.DockerDeployer.is_supported", lambda *_: True
    )
    monkeypatch.setattr(
        runtime_envs, "GPUSTACK_RUNTIME_DEPLOY_MIRRORED_DEPLOYMENT", mirrored
    )
    monkeypatch.setattr(runtime_envs, "GPUSTACK_RUNTIME_DEPLOY_MIRRORED_NAME", "worker")
    workload = capture_workload(monkeypatch, frontend, env=device_env)
    assert isinstance(workload, DockerWorkloadPlan)
    assert workload.containers[0].resources == expected_resources
    workload.validate_and_default()
    device_request = docker.types.DeviceRequest(
        driver="nvidia", count=-1, capabilities=[["gpu"]]
    )
    worker_env = {
        "CUDA_VISIBLE_DEVICES": "0,1",
        "NVIDIA_VISIBLE_DEVICES": "all",
        "TORCH_DEVICE_BACKEND_AUTOLOAD": "1",
    }
    worker = SimpleNamespace(
        short_id="worker",
        image=SimpleNamespace(attrs={"Config": {"Env": []}}),
        attrs={
            "HostConfig": {"DeviceRequests": [device_request]},
            "Config": {"Env": [f"{key}={value}" for key, value in worker_env.items()]},
            "Mounts": [],
        },
    )

    def get_container(name):
        if name == "worker":
            return worker
        raise docker.errors.NotFound("absent")

    deployer = DockerDeployer.__new__(DockerDeployer)
    deployer._client = MagicMock()
    deployer._client.containers.get.side_effect = get_container
    deployer._get_image = lambda image, *_: image
    deployer._mutate_create_options = None
    deployer._prepare_mirrored_deployment()
    deployer._create_containers(workload, {}, SimpleNamespace(id="pause"))
    options = deployer._client.containers.create.call_args.kwargs
    assert options.get("device_requests", []) == ([device_request] if mirrored else [])
    assert not options.get("devices")
    expected_env = {**(worker_env if mirrored else {}), **device_env}
    for key in worker_env:
        assert options["environment"].get(key) == expected_env.get(key)
    cpu = expected_resources.get("cpu")
    assert options.get("cpu_shares") == (cpu * 1024 if cpu is not None else None)
    assert "cpu_quota" not in options
    for key in ("mem_limit", "mem_reservation", "memswap_limit"):
        assert options.get(key) == expected_resources["memory"]
    assert options["privileged"] is True


@pytest.mark.parametrize("injection", ["kdp", "env"])
def test_kubernetes_conversion_requests_no_gpu_resource(
    monkeypatch, frontend, injection, expected_resources
):
    plan = capture_workload(monkeypatch, frontend)
    workload = kubernetes_runtime.KubernetesWorkloadPlan(**plan.__dict__)
    workload.validate_and_default()
    deployer = kubernetes_runtime.KubernetesDeployer.__new__(
        kubernetes_runtime.KubernetesDeployer
    )
    deployer._client = MagicMock()
    deployer._node_name = "worker"
    deployer._mutate_create_pod = lambda pod: pod
    deployer._resolve_resource_injection_policy = lambda: injection
    api = MagicMock()
    api.read_namespaced_pod.return_value = None
    api.create_namespaced_pod.side_effect = lambda **kwargs: kwargs["body"]
    monkeypatch.setattr(
        kubernetes_runtime.kubernetes.client, "CoreV1Api", lambda _: api
    )
    monkeypatch.setattr(
        kubernetes_runtime, "_resolve_runtime_class_name", lambda *_: None
    )
    pod = deployer._create_pod(workload, {})
    container = pod.spec.containers[0]
    assert container.resources.requests == container.resources.limits
    assert container.resources.requests == {
        key: str(value) for key, value in expected_resources.items()
    }
    assert container.security_context.privileged
    assert not any("instance-type" in key for key in pod.metadata.labels)
    assert not {
        "device.gpustack.ai/accelerator.required-id",
        "device.gpustack.ai/accelerator.required-index",
    }.intersection(pod.metadata.annotations or {})
    env = {item.name: item.value for item in container.env}
    assert env["CUDA_VISIBLE_DEVICES"] == "-1"
    assert env["NVIDIA_VISIBLE_DEVICES"] == "all"
    assert "TORCH_DEVICE_BACKEND_AUTOLOAD" not in env


@pytest.mark.parametrize("enabled", ["false", "true"])
@pytest.mark.parametrize("gpu_allocated", [False, True])
@pytest.mark.parametrize("with_selector", [False, True])
@pytest.mark.parametrize("original_backend", ["Custom", "vLLM"])
def test_model_placement_keeps_custom_resources_after_flag_change(
    monkeypatch, frontend, enabled, gpu_allocated, with_selector, original_backend
):
    frontend._model.backend = original_backend
    frontend._model.env = {}
    frontend._model_instance.backend = original_backend
    frontend._model_instance.gpu_indexes = [1] if gpu_allocated else None
    candidate = ModelInstanceScheduleCandidate(
        worker=frontend._worker,
        gpu_indexes=frontend._model_instance.gpu_indexes,
        computed_resource_claim=ComputedResourceClaim(
            ram=2 * GIB,
            vram={1: GIB} if gpu_allocated else {},
        ),
    )
    _snapshot_container_resources(frontend._model, None, candidate)
    assert candidate.computed_resource_claim.non_model_workload is False
    stored_claim = candidate.computed_resource_claim.model_dump_json()

    frontend._model.backend = "Custom"
    frontend._model.env = {
        "GPUSTACK_NON_MODEL_WORKLOAD": enabled,
        "GPUSTACK_MODEL_CPU_CLAIM": "invalid",
        "GPUSTACK_MODEL_RAM_CLAIM": "invalid",
    }
    frontend._model.gpu_type_selector = (
        GPUTypeSelector(type="desired-slice", accelerator_sliced_memory_percentage=80)
        if with_selector
        else None
    )
    frontend._get_selected_gpu_devices = lambda: (
        [SimpleNamespace(type="cuda", index=1)] if gpu_allocated else []
    )
    frontend._clientset = MagicMock()
    frontend._clientset.models.get.return_value = frontend._model
    key = runtime_envs.GPUSTACK_RUNTIME_DETECT_BACKEND_MAP_RESOURCE_KEY["cuda"]
    for _ in range(2):
        frontend._model_instance.computed_resource_claim = (
            ComputedResourceClaim.model_validate_json(stored_claim)
        )
        frontend.get_model()
        plan = capture_workload(monkeypatch, frontend)
        container = plan.containers[0]
        assert container.resources == ({key: "1"} if gpu_allocated else {})
        assert plan.instance_type is None
        assert container.execution.privileged
        env = {item.name: item.value for item in container.envs}
        assert env["NVIDIA_VISIBLE_DEVICES"] == "all"
        assert (
            frontend._model_instance.computed_resource_claim.model_dump_json()
            == stored_claim
        )


@pytest.mark.parametrize(
    "current_env",
    [
        None,
        {},
        {"GPUSTACK_NON_MODEL_WORKLOAD": "false"},
        {"GPUSTACK_NON_MODEL_WORKLOAD": "true"},
        {
            "GPUSTACK_NON_MODEL_WORKLOAD": "true",
            "GPUSTACK_MODEL_CPU_CLAIM": "9",
            "GPUSTACK_MODEL_RAM_CLAIM": str(16 * GIB),
        },
        {
            "GPUSTACK_NON_MODEL_WORKLOAD": "true",
            "GPUSTACK_MODEL_CPU_CLAIM": "invalid",
            "GPUSTACK_MODEL_RAM_CLAIM": "invalid",
        },
    ],
)
def test_non_model_restarts_use_placement_resources_after_configuration_changes(
    monkeypatch, frontend, expected_resources, current_env
):
    frontend._model.env = current_env
    stored_claim = frontend._model_instance.computed_resource_claim.model_dump_json()
    frontend._clientset = MagicMock()
    frontend._clientset.models.get.return_value = frontend._model

    for _ in range(2):
        # Reconstruct the instance as a fresh Worker process does on restart.
        frontend._model_instance.computed_resource_claim = (
            ComputedResourceClaim.model_validate_json(stored_claim)
        )
        frontend.get_model()
        plan = capture_workload(monkeypatch, frontend)
        assert plan.containers[0].resources == expected_resources
        assert (
            frontend._model_instance.computed_resource_claim.model_dump_json()
            == stored_claim
        )


@pytest.mark.parametrize("binding", ["indexes", "addresses", "gpu_type", "vram"])
@pytest.mark.parametrize("subordinate", [False, True])
def test_legacy_gpu_allocation_takes_priority_over_current_flag(
    monkeypatch, frontend, binding, subordinate
):
    instance = frontend._model_instance
    instance.computed_resource_claim = ComputedResourceClaim(ram=2 * GIB, vram={})
    if subordinate:
        member = ModelInstanceSubordinateWorker(
            worker_id=2,
            computed_resource_claim=ComputedResourceClaim(ram=2 * GIB, vram={}),
        )
        instance.distributed_servers = DistributedServers(subordinate_workers=[member])
        frontend._worker = SimpleNamespace(id=2)
    else:
        member = instance
    if binding == "indexes":
        member.gpu_indexes = [1]
    elif binding == "addresses":
        member.gpu_addresses = ["GPU-existing"]
    elif binding == "gpu_type":
        member.gpu_type = "cuda"
    else:
        member.computed_resource_claim.vram = {1: GIB}
    frontend._get_selected_gpu_devices = lambda: [SimpleNamespace(type="cuda", index=1)]
    stored_instance = instance.model_dump_json()

    plan = capture_workload(monkeypatch, frontend)

    key = runtime_envs.GPUSTACK_RUNTIME_DETECT_BACKEND_MAP_RESOURCE_KEY["cuda"]
    assert plan.containers[0].resources == {key: "1"}
    assert instance.model_dump_json() == stored_instance


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("with_claim", [False, True])
def test_legacy_cpu_placement_keeps_existing_flag_behavior(
    frontend, enabled, with_claim
):
    frontend._model.env = {
        "GPUSTACK_NON_MODEL_WORKLOAD": str(enabled).lower(),
        "GPUSTACK_MODEL_CPU_CLAIM": "1.5",
        "GPUSTACK_MODEL_RAM_CLAIM": str(4 * GIB),
    }
    frontend._model_instance.computed_resource_claim = (
        ComputedResourceClaim(ram=2 * GIB, vram={}) if with_claim else None
    )
    stored_instance = frontend._model_instance.model_dump_json()

    assert frontend._get_configured_resources() == (
        {"cpu": 1.5, "memory": 4 * GIB} if enabled else {}
    )
    assert frontend._model_instance.model_dump_json() == stored_instance


@pytest.mark.parametrize("declared", [None, RoleResources(cpu=3, memory=6 * GIB)])
def test_router_resources_keep_role_defaults_and_overrides(frontend, declared):
    frontend._model.roles = [RoleSpec(name="router", resources=declared)]
    frontend._model_instance.role = "router"
    frontend._model_instance.computed_resource_claim.non_model_workload = None

    assert frontend._get_configured_resources() == {
        "cpu": declared.cpu if declared else ROUTER_DEFAULT_CPU,
        "memory": declared.memory if declared else ROUTER_DEFAULT_MEMORY,
    }


@pytest.mark.parametrize(
    "selector,expected_resources",
    [
        (
            GPUTypeSelector(
                type="placed-slice",
                accelerator_sliced_memory_percentage=40,
                accelerator_sliced_cores_percentage=30,
            ),
            {
                "nvidia.com/gpu.sliced": "1",
                "nvidia.com/gpu.sliced.memory-percentage": "40",
                "nvidia.com/gpu.sliced.cores-percentage": "30",
            },
        ),
        (
            GPUTypeSelector(
                type="placed-partition", accelerator_partitioned_profile="1g.5gb"
            ),
            {
                "nvidia.com/gpu.partitioned": "1",
                "nvidia.com/gpu.partitioned.mig-1g.5gb": "1",
            },
        ),
        (
            GPUTypeSelector(
                type="placed-exclusive",
                accelerator_sliced_memory_percentage=0,
                accelerator_sliced_cores_percentage=0,
            ),
            {"nvidia.com/gpu": "2"},
        ),
    ],
)
@pytest.mark.parametrize("cleared", [False, True])
@pytest.mark.parametrize("enabled", ["false", "true"])
@pytest.mark.parametrize("original_backend", ["Custom", "vLLM"])
def test_gpu_type_placement_keeps_resources_and_instance_type_after_selector_edit(
    monkeypatch,
    frontend,
    selector,
    expected_resources,
    cleared,
    enabled,
    original_backend,
):
    frontend._model.backend = original_backend
    frontend._model.env = {}
    frontend._model.gpu_type_selector = selector
    frontend._model_instance.backend = original_backend
    frontend._model_instance.gpu_type = "cuda"
    candidate = ModelInstanceScheduleCandidate(
        worker=frontend._worker,
        gpu_indexes=None,
        computed_resource_claim=ComputedResourceClaim(
            ram=2 * GIB,
            vram={0: GIB, 1: GIB},
        ),
    )
    _snapshot_container_resources(frontend._model, None, candidate)
    assert candidate.computed_resource_claim.non_model_workload is False
    stored_claim = candidate.computed_resource_claim.model_dump_json()

    frontend._model.backend = "Custom"
    frontend._model.gpu_type_selector = (
        None
        if cleared
        else GPUTypeSelector(
            type="desired-new-type", accelerator_sliced_memory_percentage=80
        )
    )
    frontend._model.env = {
        "GPUSTACK_NON_MODEL_WORKLOAD": enabled,
        "GPUSTACK_MODEL_CPU_CLAIM": "invalid",
        "GPUSTACK_MODEL_RAM_CLAIM": "invalid",
    }
    frontend._clientset = MagicMock()
    frontend._clientset.models.get.return_value = frontend._model

    for _ in range(2):
        frontend._model_instance.computed_resource_claim = (
            ComputedResourceClaim.model_validate_json(stored_claim)
        )
        frontend.get_model()
        plan = capture_workload(monkeypatch, frontend)
        assert plan.containers[0].resources == expected_resources
        assert plan.instance_type == selector.type
        assert (
            frontend._model_instance.computed_resource_claim.model_dump_json()
            == stored_claim
        )


@pytest.mark.parametrize(
    "selector",
    [
        GPUTypeSelector(type="desired-slice", accelerator_sliced_memory_percentage=80),
        GPUTypeSelector(
            type="desired-partition", accelerator_partitioned_profile="1g.5gb"
        ),
        GPUTypeSelector(
            type="desired-exclusive",
            accelerator_sliced_memory_percentage=0,
            accelerator_sliced_cores_percentage=0,
        ),
    ],
)
def test_non_model_snapshot_never_injects_current_gpu_instance_type(
    monkeypatch, frontend, expected_resources, selector
):
    frontend._model.gpu_type_selector = selector
    frontend._model.env = {}

    plan = capture_workload(monkeypatch, frontend)

    assert plan.containers[0].resources == expected_resources
    assert plan.instance_type is None
