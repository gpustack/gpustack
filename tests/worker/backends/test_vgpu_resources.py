"""
Tests for the vGPU (gpu_type_selector) translation in the worker backend:

- ``_get_configured_resources`` emits the operator-recognized exclusive /
  sliced / partitioned resource keys instead of the whole-card device key.
- ``_transform_workload_plan`` hands the selector's InstanceType name to the
  runtime via ``WorkloadPlan.instance_type`` (the runtime owns Kueue queue
  admission; gpustack carries no Kueue code).
- Non-vGPU deployments stay bit-identical.
"""

import types

import pytest

from gpustack_runtime.deployer import Container, WorkloadPlan

import gpustack.worker.backends.base as base_module
from gpustack.schemas.models import (
    ComputedResourceClaim,
    DevicePoolClaim,
    GPUTypeSelector,
    ModelInstance,
    SourceEnum,
)
from gpustack.worker.backends.custom import CustomServer

# An operator-style InstanceType name (see docs/user-guide/gpuservice-instance-types.md).
TYPE_NAME = "gpustack--generic-ln-x64-12c-46g--nvidia-a10g-1d"


def _gpu_device(index=0, device_type="cuda"):
    return types.SimpleNamespace(
        index=index,
        type=device_type,
        runtime_version="12.8",
        arch_family=None,
    )


def _backend(
    gpu_type_selector=None,
    gpu_type="cuda",
    gpu_indexes=None,
    gpu_devices=None,
):
    backend = CustomServer.__new__(CustomServer)
    backend._model = types.SimpleNamespace(gpu_type_selector=gpu_type_selector)
    backend._model_instance = ModelInstance(
        name="instance",
        model_id=1,
        model_name="model",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/repo",
        worker_id=1,
        gpu_indexes=gpu_indexes if gpu_indexes is not None else [0],
        gpu_type=gpu_type,
    )
    if gpu_devices is None:
        gpu_devices = [_gpu_device(device_type=gpu_type or "cuda")]
    backend._worker = types.SimpleNamespace(
        id=1,
        status=types.SimpleNamespace(gpu_devices=gpu_devices),
    )
    return backend


# --- vGPU resource translation --- #


def test_vgpu_soft_slice_resources():
    backend = _backend(
        gpu_type_selector=GPUTypeSelector(
            type=TYPE_NAME,
            accelerator_sliced_memory_percentage=40,
            accelerator_sliced_cores_percentage=40,
        ),
        gpu_indexes=[],
    )

    resources = backend._get_configured_resources()

    assert dict(resources) == {
        "nvidia.com/gpu.sliced": "1",
        "nvidia.com/gpu.sliced.memory-percentage": "40",
        "nvidia.com/gpu.sliced.cores-percentage": "40",
    }


def test_vgpu_unset_cores_percentage_defaults_to_100():
    # The schema mirrors the operator webhook defaulting rule: an unset cores
    # percentage defaults to 100 (a full compute budget).
    backend = _backend(
        gpu_type_selector=GPUTypeSelector(
            type=TYPE_NAME, accelerator_sliced_memory_percentage=30
        ),
        gpu_indexes=[],
    )

    resources = backend._get_configured_resources()

    assert dict(resources) == {
        "nvidia.com/gpu.sliced": "1",
        "nvidia.com/gpu.sliced.memory-percentage": "30",
        "nvidia.com/gpu.sliced.cores-percentage": "100",
    }


def test_vgpu_zero_percentage_is_exclusive_whole_card():
    # Both 0 means whole-card exclusive: the bare base resource, requested
    # through the type-based path (never the whole-card device key, and no
    # slicing keys — the operator webhook rejects percentage budgets of 0).
    backend = _backend(
        gpu_type_selector=GPUTypeSelector(
            type=TYPE_NAME,
            accelerator_sliced_memory_percentage=0,
            accelerator_sliced_cores_percentage=0,
        ),
        gpu_indexes=[],
    )

    resources = backend._get_configured_resources()

    assert dict(resources) == {"nvidia.com/gpu": "1"}


def test_vgpu_whole_card_exclusive_works_on_amd():
    # Exclusive also works on pools without slicing capability (e.g. AMD).
    backend = _backend(
        gpu_type_selector=GPUTypeSelector(
            type=TYPE_NAME,
            accelerator_sliced_memory_percentage=0,
            accelerator_sliced_cores_percentage=0,
        ),
        gpu_type="rocm",
        gpu_indexes=[],
    )

    resources = backend._get_configured_resources()

    assert dict(resources) == {"amd.com/gpu": "1"}


def test_vgpu_partitioned_profile_resources():
    backend = _backend(
        gpu_type_selector=GPUTypeSelector(
            type=TYPE_NAME, accelerator_partitioned_profile="1g.5gb"
        ),
        gpu_indexes=[],
    )

    resources = backend._get_configured_resources()

    assert dict(resources) == {
        "nvidia.com/gpu.partitioned": "1",
        "nvidia.com/gpu.partitioned.mig-1g.5gb": "1",
    }


def test_vgpu_amd_resource_base():
    backend = _backend(
        gpu_type_selector=GPUTypeSelector(
            type=TYPE_NAME,
            accelerator_sliced_memory_percentage=50,
        ),
        gpu_type="rocm",
        gpu_indexes=[],
    )

    resources = backend._get_configured_resources()

    assert dict(resources) == {
        "amd.com/gpu.sliced": "1",
        "amd.com/gpu.sliced.memory-percentage": "50",
        "amd.com/gpu.sliced.cores-percentage": "100",
    }


def test_vgpu_resource_base_falls_back_to_worker_device_type():
    # gpu_type not stamped on the instance: fall back to the worker's device.
    backend = _backend(
        gpu_type_selector=GPUTypeSelector(
            type=TYPE_NAME,
            accelerator_sliced_memory_percentage=25,
        ),
        gpu_type=None,
        gpu_indexes=[],
        gpu_devices=[_gpu_device(device_type="cuda")],
    )

    resources = backend._get_configured_resources()

    assert "nvidia.com/gpu.sliced" in resources


def test_vgpu_unresolvable_resource_base_fails_closed():
    # No GPU type anywhere: refuse to build the request rather than deploy
    # without isolation.
    backend = _backend(
        gpu_type_selector=GPUTypeSelector(
            type=TYPE_NAME,
            accelerator_sliced_memory_percentage=40,
        ),
        gpu_type=None,
        gpu_indexes=[],
        gpu_devices=[],
    )

    with pytest.raises(RuntimeError, match="gpu_type_selector"):
        backend._get_configured_resources()


def test_vgpu_unknown_gpu_type_fails_closed():
    backend = _backend(
        gpu_type_selector=GPUTypeSelector(
            type=TYPE_NAME,
            accelerator_sliced_memory_percentage=40,
        ),
        gpu_type="not-a-backend",
        gpu_indexes=[],
        gpu_devices=[_gpu_device(device_type="not-a-backend")],
    )

    with pytest.raises(RuntimeError, match="gpu_type_selector"):
        backend._get_configured_resources()


# --- Non-vGPU stays bit-identical --- #


def test_non_vgpu_resources_unchanged():
    backend = _backend(
        gpu_indexes=[0, 1],
        gpu_devices=[_gpu_device(index=0), _gpu_device(index=1)],
    )

    resources = backend._get_configured_resources()

    assert dict(resources) == {"nvidia.com/devices": "0,1"}


# --- WorkloadPlan instance_type handoff --- #


@pytest.fixture
def passthrough_transform(monkeypatch):
    # Keep _transform_workload_plan deployer-agnostic: the docker transform is
    # covered elsewhere and irrelevant to the instance_type handoff.
    monkeypatch.setattr(
        base_module, "transform_workload_plan", lambda _c, w, _f=None: w
    )
    # Whether the Server still wants the replica is asked in test_pool_replica_label.
    monkeypatch.setattr(CustomServer, "_leave_unless_wanted", lambda self: None)


def _plan_backend(gpu_type_selector):
    backend = _backend(gpu_type_selector=gpu_type_selector)
    backend._config = types.SimpleNamespace(system_default_container_registry=None)
    backend._fallback_registry = None
    return backend


def test_vgpu_workload_carries_instance_type(passthrough_transform):
    backend = _plan_backend(
        GPUTypeSelector(type=TYPE_NAME, accelerator_sliced_memory_percentage=40)
    )
    plan = WorkloadPlan(name="w1")

    backend._transform_workload_plan(plan)

    assert plan.instance_type == TYPE_NAME


def test_vgpu_whole_card_exclusive_carries_instance_type(passthrough_transform):
    backend = _plan_backend(
        GPUTypeSelector(
            type=TYPE_NAME,
            accelerator_sliced_memory_percentage=0,
            accelerator_sliced_cores_percentage=0,
        )
    )
    plan = WorkloadPlan(name="w1")

    backend._transform_workload_plan(plan)

    assert plan.instance_type == TYPE_NAME


def test_non_vgpu_workload_instance_type_untouched(passthrough_transform):
    backend = _plan_backend(None)
    plan = WorkloadPlan(name="w1")

    backend._transform_workload_plan(plan)

    assert plan.instance_type is None
    assert plan.labels is None


@pytest.mark.parametrize("cpu_millicores", [None, 1250])
def test_a_role_that_takes_no_accelerator_claims_no_slice(cpu_millicores):
    """`gpu_type_selector` is a Model-level field every role inherits by
    projection, so a managed router asked the device plugin for a slice of the
    very card its own prefill and decode were sharing. Measured on a live
    cluster: the scheduler had correctly placed it with no VRAM claim, the
    container asked anyway, and nothing failed — the group ran, one card
    carrying three 40% claims where two were intended."""
    from types import SimpleNamespace

    from gpustack.schemas.models import (
        ComputedResourceClaim,
        DisaggregationSpec,
        GPUTypeSelector,
        Model,
        PDModeEnum,
        RoleSpec,
        SourceEnum,
    )
    from gpustack.worker.backends.base import InferenceServer

    model = Model(
        id=1,
        name="m",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/repo",
        gpu_type_selector=GPUTypeSelector(
            type="a-pool", accelerator_sliced_memory_percentage=40
        ),
        roles=[
            RoleSpec(name="prefill", replicas=1),
            RoleSpec(name="router", replicas=1),
        ],
        disaggregation=DisaggregationSpec(mode=PDModeEnum.VLLM_NIXL),
    )

    def _resources(role):
        fake = SimpleNamespace(
            _model=model,
            _model_spec=model,
            _model_instance=SimpleNamespace(
                role=role,
                computed_resource_claim=ComputedResourceClaim(
                    cpu_millicores=cpu_millicores
                ),
            ),
            _get_vgpu_configured_resources=lambda r: "asked-for-a-slice",
        )
        # The real one, bound: what the router asks for *instead* of a slice is
        # the other half of this test's subject.
        fake._get_accelerator_free_resources = (
            lambda r: InferenceServer._get_accelerator_free_resources(fake, r)
        )
        return InferenceServer._get_configured_resources(fake)

    router = _resources("router")
    assert router != "asked-for-a-slice"
    assert _resources("prefill") == "asked-for-a-slice"

    # Not merely "no slice": a Pod with no requests at all is invisible to
    # kubelet admission, so the router declares the floor it actually needs.
    from gpustack.schemas.models import ROUTER_DEFAULT_CPU, ROUTER_DEFAULT_MEMORY

    assert router["cpu"] == (1.25 if cpu_millicores is not None else ROUTER_DEFAULT_CPU)
    assert router["memory"] == ROUTER_DEFAULT_MEMORY


# --- RDMA declaration --- #


@pytest.mark.parametrize(
    "resources,expected",
    [
        ({"nvidia.com/devices": "0,1"}, True),
        ({"nvidia.com/gpu.sliced": "1"}, True),
        ({"amd.com/gpu.partitioned": "1"}, True),
        ({"huawei.com/devices": "0"}, True),
        ({"cpu": 2, "memory": "4Gi"}, False),
        ({}, False),
    ],
)
def test_should_enable_rdma_inspects_resources(resources, expected):
    backend = _backend()
    assert backend._should_enable_rdma(resources) is expected


def test_should_enable_rdma_respects_vgpu_selector_and_devices_without_resources():
    vgpu_backend = _backend(
        gpu_type_selector=GPUTypeSelector(
            type=TYPE_NAME, accelerator_sliced_memory_percentage=40
        ),
        gpu_indexes=[],
        gpu_devices=[],
    )
    assert vgpu_backend._should_enable_rdma() is True

    gpu_backend = _backend(gpu_indexes=[0], gpu_devices=[_gpu_device(index=0)])
    assert gpu_backend._should_enable_rdma() is True

    cpu_backend = _backend(gpu_indexes=[], gpu_devices=[])
    assert cpu_backend._should_enable_rdma() is False


def test_should_enable_rdma_excludes_accelerator_free_roles():
    from gpustack.schemas.models import Model, RoleSpec

    model = Model(
        id=1,
        name="m",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/repo",
        gpu_type_selector=GPUTypeSelector(
            type=TYPE_NAME, accelerator_sliced_memory_percentage=40
        ),
        roles=[
            RoleSpec(name="prefill", replicas=1),
            RoleSpec(name="router", replicas=1),
        ],
    )
    backend = _backend(gpu_type_selector=model.gpu_type_selector)
    backend._model = model
    backend._model_spec = model
    backend._model_instance.role = "router"
    assert backend._should_enable_rdma({"nvidia.com/devices": "0"}) is False

    backend._model_instance.role = "prefill"
    assert backend._should_enable_rdma({"nvidia.com/gpu.sliced": "1"}) is True


@pytest.mark.parametrize(
    "gpu_type_selector,gpu_indexes,gpu_devices",
    [
        (None, [0], [_gpu_device(index=0)]),
        (
            GPUTypeSelector(type=TYPE_NAME, accelerator_sliced_memory_percentage=40),
            [],
            [],
        ),
    ],
)
def test_vllm_create_workload_enables_rdma_on_engine_only_not_ray_head(
    monkeypatch, gpu_type_selector, gpu_indexes, gpu_devices
):
    from gpustack.worker.backends.vllm import VLLMServer

    backend = VLLMServer.__new__(VLLMServer)
    backend._model = types.SimpleNamespace(
        gpu_type_selector=gpu_type_selector,
        backend_parameters=[],
        env={},
        roles=[],
    )
    backend._model_instance = ModelInstance(
        name="vllm-distributed",
        model_id=1,
        model_name="model",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/repo",
        worker_id=1,
        worker_ip="10.0.0.1",
        gpu_indexes=gpu_indexes,
        gpu_type="cuda",
    )
    backend._worker = types.SimpleNamespace(
        id=1,
        ip="10.0.0.1",
        status=types.SimpleNamespace(gpu_devices=gpu_devices or [_gpu_device(index=0)]),
    )
    backend._config = types.SimpleNamespace(
        ray_port_range="40000-40020",
        system_default_container_registry=None,
    )
    backend._fallback_registry = None
    backend._get_configured_mounts = lambda: []
    backend._get_configured_ports = lambda: []
    backend._get_configured_files = lambda: []
    backend._get_container_env_config = lambda env: types.SimpleNamespace(
        user=0, group=0, shm_size_gib=1
    )
    backend._host_ipc_enabled = lambda: False
    backend._executor_backend = lambda: "ray"
    backend._transform_workload_plan = lambda plan: plan

    captured = []
    monkeypatch.setattr(
        "gpustack.worker.backends.vllm.create_workload", captured.append
    )

    backend._create_workload(
        types.SimpleNamespace(
            name="vllm-w1",
            distributed_leader=True,
            distributed_follower=False,
            distributed=True,
        ),
        ["vllm", "serve"],
        None,
        ["/models/m"],
        {},
        "vllm/vllm-openai:latest",
    )

    plan = captured[0]
    run_container = next(c for c in plan.containers if c.name == "default")
    sidecar_container = next(c for c in plan.containers if c.name == "ray-head")
    assert getattr(run_container, "rdma", False) is True
    assert run_container.execution.privileged is True
    assert getattr(sidecar_container, "rdma", False) is False


@pytest.mark.parametrize(
    "gpu_type, gpu_devices, distributed_leader, expect_pid_shared",
    [
        ("cuda", [_gpu_device(index=0)], True, True),
        ("cuda", [_gpu_device(index=0)], False, False),
        (
            "ascend",
            [
                types.SimpleNamespace(
                    index=0,
                    type="ascend",
                    vendor="ascend",
                    arch_family="Ascend950PR",
                )
            ],
            True,
            True,
        ),
    ],
    ids=["cuda-leader", "ray-follower", "ascend-a5-leader"],
)
def test_vllm_create_workload_shares_pid_namespace_for_ray_head_sidecar(
    monkeypatch, gpu_type, gpu_devices, distributed_leader, expect_pid_shared
):
    from gpustack.worker.backends.vllm import VLLMServer

    backend = VLLMServer.__new__(VLLMServer)
    backend._model = types.SimpleNamespace(
        gpu_type_selector=None,
        backend_parameters=[],
        env={},
        roles=[],
    )
    backend._model_instance = ModelInstance(
        name="vllm-distributed",
        model_id=1,
        model_name="model",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/repo",
        worker_id=1,
        worker_ip="10.0.0.1",
        gpu_indexes=[0],
        gpu_type=gpu_type,
    )
    backend._worker = types.SimpleNamespace(
        id=1,
        ip="10.0.0.1",
        status=types.SimpleNamespace(gpu_devices=gpu_devices),
    )
    backend._config = types.SimpleNamespace(
        ray_port_range="40000-40020",
        system_default_container_registry=None,
    )
    backend._fallback_registry = None
    backend._get_configured_mounts = lambda: []
    backend._get_configured_ports = lambda: []
    backend._get_configured_files = lambda: []
    backend._get_container_env_config = lambda env: types.SimpleNamespace(
        user=0, group=0, shm_size_gib=1
    )
    backend._host_ipc_enabled = lambda: False
    backend._executor_backend = lambda: "ray"
    backend._transform_workload_plan = lambda plan: plan

    captured = []
    monkeypatch.setattr(
        "gpustack.worker.backends.vllm.create_workload", captured.append
    )

    backend._create_workload(
        types.SimpleNamespace(
            name="vllm-w1",
            distributed_leader=distributed_leader,
            distributed_follower=not distributed_leader,
            distributed=True,
        ),
        ["vllm", "serve"],
        None,
        ["/models/m"],
        {},
        "vllm/vllm-openai:latest",
    )

    plan = captured[0]
    has_sidecar = any(c.name == "ray-head" for c in plan.containers)
    assert has_sidecar is distributed_leader
    assert plan.pid_shared is expect_pid_shared


def test_sglang_create_workload_enables_rdma_while_smg_stays_disabled(monkeypatch):
    from gpustack.schemas.models import ModelInstanceComponent
    from gpustack.utils.model_instance_workers import SGLangRouting
    from gpustack.worker.backends.sglang import SGLangServer, build_sglang_smg_workload

    backend = SGLangServer.__new__(SGLangServer)
    backend._model = types.SimpleNamespace(
        gpu_type_selector=None,
        backend_parameters=[],
        env={},
        roles=[],
    )
    backend._model_instance = ModelInstance(
        name="sglang-inst",
        model_id=1,
        model_name="model",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/repo",
        worker_id=1,
        gpu_indexes=[0],
        gpu_type="cuda",
    )
    backend._worker = types.SimpleNamespace(
        id=1,
        ip="10.0.0.1",
        status=types.SimpleNamespace(gpu_devices=[_gpu_device(index=0)]),
    )
    backend._get_configured_mounts = lambda: []
    backend._get_configured_ports = lambda: []
    backend._get_container_env_config = lambda env: types.SimpleNamespace(
        user=0, group=0, shm_size_gib=1
    )
    backend._host_ipc_enabled = lambda: False
    backend._transform_workload_plan = lambda plan: plan

    captured = []
    monkeypatch.setattr(
        "gpustack.worker.backends.sglang.create_workload", captured.append
    )

    backend._create_workload(
        types.SimpleNamespace(name="sglang-w1"),
        ["sglang", "serve"],
        None,
        ["/models/m"],
        {},
        "lmsysorg/sglang:latest",
    )

    run_container = captured[0].containers[0]
    assert getattr(run_container, "rdma", False) is True
    assert run_container.execution.privileged is True

    smg_plan = build_sglang_smg_workload(
        name="smg-w1",
        image="lmsysorg/sglang:latest",
        routing=SGLangRouting(policy="round_robin"),
        component=ModelInstanceComponent(
            kind="sglang_smg", api_port=40002, metrics_port=40003
        ),
        worker_ip="10.0.0.1",
        engine_url="http://10.0.0.1:40000",
    )
    assert getattr(smg_plan.containers[0], "rdma", False) is False


def test_ascend_mindie_create_workload_enables_rdma(monkeypatch):
    from gpustack.worker.backends.ascend_mindie import AscendMindIEServer

    backend = AscendMindIEServer.__new__(AscendMindIEServer)
    backend._model = types.SimpleNamespace(gpu_type_selector=None, roles=[])
    backend._model_instance = ModelInstance(
        name="mindie-inst",
        model_id=1,
        model_name="model",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/repo",
        worker_id=1,
        gpu_indexes=[0],
        gpu_type="cann",
    )
    backend._worker = types.SimpleNamespace(
        id=1,
        ip="10.0.0.1",
        status=types.SimpleNamespace(
            gpu_devices=[_gpu_device(index=0, device_type="cann")]
        ),
    )
    backend._get_configured_image = lambda backend=None: "mindie:latest"
    backend._get_configured_mounts = lambda: []
    backend._get_configured_ports = lambda: []
    backend._get_container_env_config = lambda env: types.SimpleNamespace(
        user=0, group=0, shm_size_gib=1
    )
    backend._host_ipc_enabled = lambda: False
    backend._transform_workload_plan = lambda plan: plan

    captured = []
    monkeypatch.setattr(
        "gpustack.worker.backends.ascend_mindie.create_workload", captured.append
    )

    backend._create_workload(
        types.SimpleNamespace(name="mindie-w1", distributed=False),
        None,
        None,
        ["mindie", "--port", "8080"],
        {},
        [],
        None,
    )

    run_container = captured[0].containers[0]
    assert getattr(run_container, "rdma", False) is True
    assert run_container.execution.privileged is True


def test_vox_box_create_workload_enables_rdma_only_when_gpus_present(monkeypatch):
    from gpustack.worker.backends.vox_box import VoxBoxServer

    def _run(gpu_indexes, gpu_devices):
        backend = VoxBoxServer.__new__(VoxBoxServer)
        backend._model = types.SimpleNamespace(gpu_type_selector=None, roles=[])
        backend._model_instance = ModelInstance(
            name="vox-inst",
            model_id=1,
            model_name="model",
            source=SourceEnum.HUGGING_FACE,
            huggingface_repo_id="org/repo",
            worker_id=1,
            gpu_indexes=gpu_indexes,
            gpu_type="cuda" if gpu_devices else None,
        )
        backend._worker = types.SimpleNamespace(
            id=1,
            ip="10.0.0.1",
            status=types.SimpleNamespace(gpu_devices=gpu_devices),
        )
        backend._get_configured_image = lambda: "voxbox:latest"
        backend._get_configured_mounts = lambda: []
        backend._get_configured_ports = lambda: []
        backend._get_container_env_config = lambda env: types.SimpleNamespace(
            user=0, group=0, shm_size_gib=1
        )
        backend._host_ipc_enabled = lambda: False
        backend._transform_workload_plan = lambda plan: plan

        captured = []
        monkeypatch.setattr(
            "gpustack.worker.backends.vox_box.create_workload", captured.append
        )
        backend._create_workload(
            types.SimpleNamespace(name="vox-w1"),
            None,
            None,
            ["vox-box", "start"],
            {},
        )
        return captured[0].containers[0]

    gpu_container = _run([0], [_gpu_device(index=0)])
    assert getattr(gpu_container, "rdma", False) is True
    assert gpu_container.execution.privileged is True

    cpu_container = _run([], [])
    assert getattr(cpu_container, "rdma", False) is False


@pytest.mark.parametrize(
    "role,expected_rdma,expected_privileged",
    [
        ("decode", True, True),
        ("router", False, False),
    ],
)
def test_custom_create_workload_rdma_follows_accelerator_role(
    monkeypatch, role, expected_rdma, expected_privileged
):
    from gpustack.schemas.models import DisaggregationSpec, Model, PDModeEnum, RoleSpec

    model = Model(
        id=1,
        name="pd-model",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/repo",
        image_name="custom/engine:latest",
        disaggregation=DisaggregationSpec(mode=PDModeEnum.VLLM_NIXL),
        roles=[
            RoleSpec(name="decode", replicas=1),
            RoleSpec(name="router", replicas=1, run_command="custom-router"),
        ],
    )
    backend = CustomServer.__new__(CustomServer)
    backend._model_spec = model
    backend._model = model
    backend._model_instance = ModelInstance(
        name=f"custom-{role}",
        model_id=1,
        model_name="pd-model",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/repo",
        worker_id=1,
        role=role,
        gpu_indexes=[0] if role == "decode" else [],
        gpu_type="cuda" if role == "decode" else None,
    )
    backend._worker = types.SimpleNamespace(
        id=1,
        ip="10.0.0.1",
        status=types.SimpleNamespace(gpu_devices=[_gpu_device(index=0)]),
    )
    backend._config = types.SimpleNamespace(
        log_otlp_endpoint=None,
        effective_trace_otlp_endpoint=None,
        _local_trace_proxy_endpoint=None,
    )
    backend._clientset = types.SimpleNamespace(headers={})
    backend._get_configured_image = lambda: "custom/engine:latest"
    backend._get_configured_mounts = lambda: []
    backend._get_configured_ports = lambda: []
    backend._get_container_env_config = lambda env: types.SimpleNamespace(
        user=0, group=0, shm_size_gib=1
    )
    backend._host_ipc_enabled = lambda: False
    backend._transform_workload_plan = lambda plan, **_: plan

    captured = []
    monkeypatch.setattr(
        "gpustack.worker.backends.custom.create_workload", captured.append
    )

    backend._create_workload(
        types.SimpleNamespace(name=f"custom-{role}-w"),
        ["serve"],
        ["--port", "8000"],
        {},
    )

    run_container = captured[0].containers[0]
    assert getattr(run_container, "rdma", False) is expected_rdma
    assert run_container.execution.privileged is expected_privileged


# --- A GPU the operator hands out of a pool --- #

UUID = "GPU-1"


def _pooled_backend(**claim):
    backend = _plan_backend(None)
    backend._config.data_dir = "/nowhere"
    backend._model_instance.computed_resource_claim = ComputedResourceClaim(
        **{
            "vram": {0: 1},
            "gpu_uuids": {0: UUID},
            "device_pool": DevicePoolClaim(),
            **claim,
        }
    )
    return backend


def test_pool_replica_asks_the_operator_for_its_very_gpu(passthrough_transform):
    backend = _pooled_backend()
    plan = WorkloadPlan(name="w1", annotations={"kept": "yes"})

    backend._transform_workload_plan(plan)

    assert dict(backend._get_configured_resources()) == {"nvidia.com/gpu": "1"}
    assert plan.instance_type is None
    assert plan.annotations == {
        "kept": "yes",
        "device.gpustack.ai/accelerator.required-id": UUID,
    }


def test_pool_replica_lists_required_uuids_in_order(passthrough_transform):
    backend = _pooled_backend(gpu_uuids={0: "GPU-z", 1: "GPU-a"})
    plan = WorkloadPlan(name="w1")

    backend._transform_workload_plan(plan)

    assert plan.instance_type is None
    assert plan.annotations == {
        "device.gpustack.ai/accelerator.required-id": "GPU-a,GPU-z",
    }


@pytest.mark.parametrize(
    "shared, pool_sleep", [(True, False), (True, None), (False, True)]
)
def test_replica_asks_for_a_share_of_a_gpu_others_may_sleep_on(shared, pool_sleep):
    """One that stops instead of sleeping still needs the GPU beside them."""
    backend = _pooled_backend(
        device_pool=DevicePoolClaim(shared=shared), pool_sleep=pool_sleep
    )

    assert dict(backend._get_configured_resources()) == {"nvidia.com/gpu.shared": "1"}


@pytest.mark.parametrize("shared", [{}, {"shared": True}])
def test_pool_replica_accepts_a_stored_claim_with_legacy_fields(
    passthrough_transform, shared
):
    backend = _pooled_backend(
        device_pool={"pool": "pool-1", "instance_type": TYPE_NAME, **shared}
    )
    plan = WorkloadPlan(name="w1")

    backend._transform_workload_plan(plan)

    resource = "nvidia.com/gpu.shared" if shared else "nvidia.com/gpu"
    assert dict(backend._get_configured_resources()) == {resource: "1"}
    assert plan.instance_type is None
    assert plan.annotations == {"device.gpustack.ai/accelerator.required-id": UUID}


@pytest.mark.parametrize("uuids", [None, {}, {0: ""}])
def test_pool_replica_without_a_known_gpu_is_not_deployed(uuids):
    with pytest.raises(RuntimeError, match="not known by its UUID"):
        _pooled_backend(gpu_uuids=uuids)._get_configured_resources()


def test_pool_replica_the_operator_does_not_serve_sees_its_gpu(passthrough_transform):
    backend = _pooled_backend(device_pool=None)
    plan = WorkloadPlan(name="w1")

    backend._transform_workload_plan(plan)

    assert dict(backend._get_configured_resources()) == {"nvidia.com/devices": "0"}
    assert (plan.instance_type, plan.annotations) == (None, None)


@pytest.mark.parametrize("resource", ["nvidia.com/gpu", "nvidia.com/gpu.shared"])
@pytest.mark.parametrize("pinned_uuid", [False, True])
def test_an_unavailable_scheduled_gpu_does_not_fall_back_to_a_free_pool_gpu(
    monkeypatch, passthrough_transform, resource, pinned_uuid
):
    monkeypatch.setattr(base_module, "_is_kubernetes_deployer", lambda: True)
    backend = _plan_backend(None)
    backend._config.data_dir = "/nowhere"
    instance = backend._model_instance
    instance.worker_id = backend._worker.id
    instance.gpu_indexes = [1]
    instance.computed_resource_claim = ComputedResourceClaim(
        vram={1: 1},
        gpu_uuids={1: "GPU-scheduled"} if pinned_uuid else None,
    )
    plan = WorkloadPlan(
        name="ordinary",
        containers=[
            Container(name="engine", image="example", resources={resource: "1"})
        ],
    )
    backend._transform_workload_plan(plan)

    assignable = {0: "GPU-for-a-pool"}
    if pinned_uuid:
        assert (
            plan.annotations[base_module.REQUIRED_ACCELERATOR_ANNOTATION]
            == "GPU-scheduled"
        )
        assert not set(assignable.values()).intersection(
            plan.annotations[base_module.REQUIRED_ACCELERATOR_ANNOTATION].split(",")
        )
    else:
        assert plan.annotations[base_module.REQUIRED_ACCELERATOR_INDEX] == "1"
        assert (
            int(plan.annotations[base_module.REQUIRED_ACCELERATOR_INDEX])
            not in assignable
        )


@pytest.mark.parametrize(
    "recorded_uuid,listed_uuid,annotation,value",
    [
        (None, "GPU-1", base_module.REQUIRED_ACCELERATOR_ANNOTATION, "GPU-1"),
        (
            "GPU-recorded",
            "GPU-1",
            base_module.REQUIRED_ACCELERATOR_ANNOTATION,
            "GPU-recorded",
        ),
        (None, "", base_module.REQUIRED_ACCELERATOR_INDEX, "1"),
    ],
)
def test_operator_restart_pins_only_the_recorded_gpu(
    monkeypatch, passthrough_transform, recorded_uuid, listed_uuid, annotation, value
):
    monkeypatch.setattr(base_module, "_is_kubernetes_deployer", lambda: True)
    backend = _plan_backend(GPUTypeSelector(type=TYPE_NAME))
    backend._config.data_dir = "/nowhere"
    backend._model_instance.gpu_indexes = [1]
    backend._model_instance.computed_resource_claim = ComputedResourceClaim(
        vram={1: 1},
        gpu_uuids={1: recorded_uuid} if recorded_uuid else None,
        operator_gpu_allowlist={1: listed_uuid, 2: "GPU-2"},
    )
    plan = WorkloadPlan(name="restart")

    backend._transform_workload_plan(plan)

    assert plan.annotations == {annotation: value}


def test_operator_restart_without_pool_does_not_pin_recorded_gpu(
    monkeypatch, passthrough_transform
):
    monkeypatch.setattr(base_module, "_is_kubernetes_deployer", lambda: True)
    backend = _plan_backend(GPUTypeSelector(type=TYPE_NAME))
    backend._config.data_dir = "/nowhere"
    backend._model_instance.gpu_indexes = [1]
    backend._model_instance.computed_resource_claim = ComputedResourceClaim(
        vram={1: 1},
        gpu_uuids={1: "GPU-recorded"},
        operator_gpu_allowlist=None,
    )
    plan = WorkloadPlan(name="restart-unpooled")

    backend._transform_workload_plan(plan)

    assert base_module.REQUIRED_ACCELERATOR_ANNOTATION not in (plan.annotations or {})
    assert base_module.REQUIRED_ACCELERATOR_INDEX not in (plan.annotations or {})


@pytest.mark.parametrize(
    "expected, observed", [(UUID, ""), ("", ""), (UUID, "GPU-other")]
)
def test_non_operator_pool_identity_is_rechecked_after_the_launch_report(
    monkeypatch, passthrough_transform, expected, observed
):
    backend = _pooled_backend(device_pool=None, gpu_uuids={0: expected})
    backend._model.resource_pool_id = "pool"
    backend._model_instance.worker_id = backend._worker.id
    backend._model_instance.gpu_indexes = [0]
    plan = WorkloadPlan(
        name="pool", containers=[Container(name="engine", image="example")]
    )
    monkeypatch.setattr(
        backend,
        "_record_injected_env",
        lambda _env: None,
    )
    monkeypatch.setattr(
        base_module.gpu_memory,
        "read_gpu_memory",
        lambda: {0: base_module.gpu_memory.GPUMemory(observed, 100, 100)},
    )
    with pytest.raises(RuntimeError, match="the replica was placed on"):
        backend._record_workload_env(plan)
