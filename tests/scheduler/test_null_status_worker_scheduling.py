from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest

from gpustack.policies.base import Allocated, ModelInstanceScheduleCandidate
from gpustack.policies.blocked_gpus import find_blocked_gpus
from gpustack.policies.resource_view import (
    Allocatable,
    ResourceView,
    compute_allocatable,
)
from gpustack.policies.worker_filters.status_filter import ReportedStatusFilter
from gpustack.scheduler import scheduler
from gpustack.scheduler.scheduler import (
    _METADATA_FILTER_TYPES,
    _load_vram_reservations,
    find_candidate,
    placement_worker_filters,
)
from gpustack.schemas.models import (
    BackendEnum,
    CategoryEnum,
    ComputedResourceClaim,
    DisaggregationSpec,
    GPUSelector,
    Model,
    PDModeEnum,
    RoleNameEnum,
    RoleSpec,
    SourceEnum,
    role_effective_model,
)
from gpustack.schemas.port_reservations import WorkerPortAvailability
from gpustack.schemas.workers import (
    CPUInfo,
    GPUDeviceStatus,
    MemoryInfo,
    Worker,
    WorkerStateEnum,
    WorkerStatus,
)

GIB = 1024**3
_FAKE_PRETRAINED_CONFIG = SimpleNamespace(
    architectures=["LlamaForCausalLM"],
    num_attention_heads=32,
    num_key_value_heads=8,
    num_hidden_layers=32,
    hidden_size=4096,
    vocab_size=32000,
    max_position_embeddings=4096,
    torch_dtype="bfloat16",
)


@pytest.fixture(autouse=True)
def _mock_worker_port_availability(monkeypatch):
    """Keep placement cases independent of live Worker port RPCs."""

    async def snapshots(workers, exclude_instance_id=None):
        return {
            worker.id: WorkerPortAvailability(
                worker_id=worker.id,
                generation=uuid4(),
                port_range="40000-40063",
                unavailable_ports=[],
            )
            for worker in workers
        }

    monkeypatch.setattr(
        "gpustack.scheduler.port_budget.worker_port_snapshots", snapshots
    )


def _gpu_worker(worker_id: int, name: str, *, status=...) -> Worker:
    if status is ...:
        status = WorkerStatus(
            cpu=CPUInfo(total=16),
            memory=MemoryInfo(total=64 * GIB, is_unified_memory=False),
            gpu_devices=[
                GPUDeviceStatus(
                    vendor="nvidia",
                    type="cuda",
                    index=0,
                    name="NVIDIA Test GPU",
                    uuid=f"GPU-{worker_id}-0",
                    memory=MemoryInfo(total=24 * GIB, used=0, is_unified_memory=False),
                )
            ],
        )
    return Worker(
        id=worker_id,
        name=name,
        hostname=name,
        ip=f"192.0.2.{worker_id}",
        ifname="eth0",
        port=10150,
        worker_uuid=f"worker-uuid-{worker_id}",
        cluster_id=1,
        state=WorkerStateEnum.READY,
        status=status,
    )


def _model(
    backend: BackendEnum,
    *,
    image_name: str = "custom/engine:latest",
    gpu_selector: GPUSelector = None,
    backend_parameters=None,
) -> Model:
    return Model(
        id=1,
        name=f"test-{backend.value.lower()}",
        cluster_id=1,
        source=SourceEnum.LOCAL_PATH,
        local_path="/models/tiny",
        backend=backend.value,
        image_name=image_name,
        categories=[CategoryEnum.LLM],
        replicas=1,
        gpu_selector=gpu_selector,
        backend_parameters=backend_parameters or [],
        env={"GPUSTACK_MODEL_VRAM_CLAIM": str(4 * GIB)},
    )


class _DeferredMetadataWorker:
    def __init__(self, worker: Worker):
        self.id = worker.id
        self.name = worker.name
        self.cluster_id = worker.cluster_id
        self.state = worker.state
        self.labels = worker.labels
        self.worker_uuid = worker.worker_uuid
        self.gpu_selector = None

    @property
    def status(self):
        raise AssertionError("Metadata filter must not access deferred Worker.status")


def test_reported_status_filter_is_post_metadata_across_all_roles():
    assert ReportedStatusFilter not in _METADATA_FILTER_TYPES

    base = _model(BackendEnum.VLLM)
    assert any(
        isinstance(f, ReportedStatusFilter)
        for f in placement_worker_filters(base, None)
    )

    pd_model = Model(
        id=2,
        name="pd",
        cluster_id=1,
        source=SourceEnum.LOCAL_PATH,
        local_path="/models/m",
        backend=BackendEnum.VLLM.value,
        replicas=1,
        roles=[
            RoleSpec(name=RoleNameEnum.PREFILL, replicas=1),
            RoleSpec(name=RoleNameEnum.DECODE, replicas=1),
            RoleSpec(name=RoleNameEnum.ROUTER, replicas=1),
            RoleSpec(name=RoleNameEnum.KV_CONDUCTOR, replicas=1),
        ],
        disaggregation=DisaggregationSpec(mode=PDModeEnum.VLLM_NIXL),
    )
    embedded_router = role_effective_model(pd_model, RoleNameEnum.ROUTER)
    standalone_router = role_effective_model(
        pd_model.model_copy(
            update={
                "roles": [
                    RoleSpec(name=RoleNameEnum.PREFILL, replicas=1),
                    RoleSpec(name=RoleNameEnum.DECODE, replicas=1),
                    RoleSpec(
                        name=RoleNameEnum.ROUTER,
                        replicas=1,
                        image_name="corp/router:1",
                    ),
                ]
            }
        ),
        RoleNameEnum.ROUTER,
    )
    conductor = role_effective_model(pd_model, RoleNameEnum.KV_CONDUCTOR)

    for projected, role in (
        (embedded_router, RoleNameEnum.ROUTER),
        (standalone_router, RoleNameEnum.ROUTER),
        (conductor, RoleNameEnum.KV_CONDUCTOR),
    ):
        assert any(
            isinstance(f, ReportedStatusFilter)
            for f in placement_worker_filters(projected, role)
        )


@pytest.mark.asyncio
async def test_find_candidate_sglang_manual_placement_skips_null_status_worker(config):
    worker_a = _gpu_worker(1, "worker-a")
    worker_b = _gpu_worker(2, "worker-b", status=None)
    model = _model(
        BackendEnum.SGLANG,
        gpu_selector=GPUSelector(
            gpu_ids=["worker-a:cuda:0", "worker-b:cuda:0"],
            gpus_per_replica=1,
        ),
        backend_parameters=["--tp=1"],
    )

    with (
        patch.object(
            scheduler,
            "resolve_scheduling_backend_families",
            AsyncMock(return_value={None: {}}),
        ),
        patch(
            "gpustack.policies.candidate_selectors.base_candidate_selector."
            "get_pretrained_config_with_workers",
            AsyncMock(return_value=_FAKE_PRETRAINED_CONFIG),
        ),
        patch(
            "gpustack.policies.worker_filters.backend_framework_filter."
            "BackendFrameworkFilter.filter",
            AsyncMock(side_effect=lambda ws: (ws, [])),
        ),
        patch(
            "gpustack.policies.worker_filters.local_path_filter."
            "LocalPathFilter.filter",
            AsyncMock(side_effect=lambda ws: (ws, [])),
        ),
    ):
        candidate, messages = await find_candidate(
            None,
            config,
            model,
            [worker_a, worker_b],
            [],
            resource_view=ResourceView([]),
        )

    assert candidate is not None
    assert candidate.worker.name == "worker-a"
    assert candidate.gpu_indexes == [0]
    assert any("reported status" in msg for msg in messages)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "backend,image_name,local_path,backend_parameters",
    [
        (BackendEnum.SGLANG, "custom/sglang:latest", "/models/tiny", ["--tp=1"]),
        (BackendEnum.VLLM, "custom/vllm:latest", "/models/tiny", []),
        (BackendEnum.CUSTOM, "", "/models/tiny.gguf", []),
    ],
)
async def test_find_candidate_auto_placement_skips_null_status_worker(
    config, backend, image_name, local_path, backend_parameters
):
    worker_a = _gpu_worker(1, "worker-a")
    worker_b = _gpu_worker(2, "worker-b", status=None)
    model = _model(
        backend,
        image_name=image_name,
        backend_parameters=backend_parameters,
    )
    model.local_path = local_path

    async def _fake_gguf_filter(workers):
        assert [w.name for w in workers] == ["worker-a"]
        return [
            ModelInstanceScheduleCandidate(
                worker=workers[0],
                gpu_indexes=[0],
                gpu_type="cuda",
                computed_resource_claim=ComputedResourceClaim(ram=0, vram={0: 4 * GIB}),
            )
        ]

    with (
        patch.object(
            scheduler,
            "resolve_scheduling_backend_families",
            AsyncMock(return_value={None: {}}),
        ),
        patch(
            "gpustack.policies.candidate_selectors.base_candidate_selector."
            "get_pretrained_config_with_workers",
            AsyncMock(return_value=_FAKE_PRETRAINED_CONFIG),
        ),
        patch(
            "gpustack.policies.candidate_selectors.gguf_resource_fit_selector."
            "GGUFResourceFitSelector._set_offload_resource_claim",
            AsyncMock(return_value=None),
        ),
        patch(
            "gpustack.policies.candidate_selectors.gguf_resource_fit_selector."
            "GGUFResourceFitSelector._set_model_parameters",
            return_value=None,
        ),
        patch(
            "gpustack.policies.candidate_selectors.gguf_resource_fit_selector."
            "GGUFResourceFitSelector._filter_in_sequence",
            AsyncMock(side_effect=_fake_gguf_filter),
        ),
        patch(
            "gpustack.policies.worker_filters.backend_framework_filter."
            "BackendFrameworkFilter.filter",
            AsyncMock(side_effect=lambda ws: (ws, [])),
        ),
        patch(
            "gpustack.policies.worker_filters.local_path_filter."
            "LocalPathFilter.filter",
            AsyncMock(side_effect=lambda ws: (ws, [])),
        ),
    ):
        candidate, messages = await find_candidate(
            None,
            config,
            model,
            [worker_a, worker_b],
            [],
            resource_view=ResourceView([]),
        )

    assert any("reported status" in msg for msg in messages)
    assert candidate is not None
    assert candidate.worker.name == "worker-a"
    assert candidate.gpu_indexes == [0]


@pytest.mark.asyncio
async def test_find_candidate_deferred_metadata_workers_skips_hydrated_null_status(
    config,
):
    worker_a = _gpu_worker(1, "worker-a")
    worker_b = _gpu_worker(2, "worker-b", status=None)
    metadata_workers = [
        _DeferredMetadataWorker(worker_a),
        _DeferredMetadataWorker(worker_b),
    ]
    model = _model(BackendEnum.SGLANG, backend_parameters=["--tp=1"])

    with (
        patch.object(
            scheduler,
            "resolve_scheduling_backend_families",
            AsyncMock(return_value={None: {}}),
        ),
        patch(
            "gpustack.policies.candidate_selectors.base_candidate_selector."
            "get_pretrained_config_with_workers",
            AsyncMock(return_value=_FAKE_PRETRAINED_CONFIG),
        ),
        patch(
            "gpustack.policies.worker_filters.backend_framework_filter."
            "BackendFrameworkFilter.filter",
            AsyncMock(side_effect=lambda ws: (ws, [])),
        ),
        patch(
            "gpustack.policies.worker_filters.local_path_filter."
            "LocalPathFilter.filter",
            AsyncMock(side_effect=lambda ws: (ws, [])),
        ),
    ):
        candidate, messages = await find_candidate(
            None,
            config,
            model,
            [worker_a, worker_b],
            [],
            resource_view=ResourceView([]),
            metadata_workers=metadata_workers,
        )

    assert candidate is not None
    assert candidate.worker.name == "worker-a"
    assert any("Matched 1/2 workers with reported status." in msg for msg in messages)


@pytest.mark.asyncio
async def test_find_candidate_all_null_status_returns_refusal_message(config):
    worker_a = _gpu_worker(1, "worker-a", status=None)
    worker_b = _gpu_worker(2, "worker-b", status=None)
    model = _model(
        BackendEnum.SGLANG,
        gpu_selector=GPUSelector(
            gpu_ids=["worker-a:cuda:0", "worker-b:cuda:0"],
            gpus_per_replica=1,
        ),
        backend_parameters=["--tp=1"],
    )

    with patch.object(
        scheduler,
        "resolve_scheduling_backend_families",
        AsyncMock(return_value={None: {}}),
    ):
        candidate, messages = await find_candidate(
            None,
            config,
            model,
            [worker_a, worker_b],
            [],
            resource_view=ResourceView([]),
        )

    assert candidate is None
    assert any("Matched 0/2 workers with reported status." in msg for msg in messages)


@pytest.mark.asyncio
async def test_low_level_helpers_tolerate_null_status():
    worker_null = _gpu_worker(1, "worker-null", status=None)
    allocatable = compute_allocatable(worker_null, Allocated(ram=0, vram={}))
    assert allocatable == Allocatable(ram=0, vram={})

    blocked = find_blocked_gpus(
        [worker_null],
        ResourceView([]),
        {"*": 0.9},
        owner_principal_id=None,
    )
    assert blocked.blocked == {}
    assert blocked.checked == set()

    model = _model(BackendEnum.VLLM)
    with patch.object(
        scheduler,
        "load_resource_view",
        AsyncMock(return_value=ResourceView([])),
    ) as mock_load:
        await _load_vram_reservations(None, model, {1: worker_null}, {1})
    mock_load.assert_awaited_once_with(None, [], cluster_id=1, worker_ids=[])
