from types import SimpleNamespace

import pytest

from gpustack.policies.candidate_selectors import (
    AscendMindIEResourceFitSelector,
    GGUFResourceFitSelector,
    SGLangResourceFitSelector,
    VGPUResourceFitSelector,
    VLLMResourceFitSelector,
)
from gpustack.policies.candidate_selectors.custom_backend_resource_fit_selector import (
    CustomBackendResourceFitSelector,
)
from gpustack.policies.candidate_selectors.instance_type_whole_card_selector import (
    InstanceTypeWholeCardSelector,
)
from gpustack.policies.base import Allocated
from gpustack.policies.resource_view import ResourceView
from gpustack.schemas.models import (
    BackendEnum,
    ComputedResourceClaim,
    Model,
    ModelInstanceSleepStatus,
    SleepPhaseEnum,
    SleepReasonEnum,
    SourceEnum,
    PlacementStrategyEnum,
)
from gpustack.schemas.workers import MemoryInfo, SystemReserved, Worker, WorkerStatus


def _instance(instance_id, ram=10, vram=20):
    return SimpleNamespace(
        id=instance_id,
        worker_id=1,
        gpu_type="cuda",
        gpu_indexes=[0],
        computed_resource_claim=ComputedResourceClaim(ram=ram, vram={0: vram}),
        distributed_servers=None,
    )


def _worker():
    return Worker(
        id=1,
        name="worker",
        hostname="worker",
        ip="127.0.0.1",
        status=WorkerStatus(memory=MemoryInfo(total=100)),
        system_reserved=SystemReserved(ram=10, vram=0),
    )


def _model():
    return Model(
        name="router",
        source=SourceEnum.LOCAL_PATH,
        local_path="/models/router",
        backend="custom",
        placement_strategy=PlacementStrategyEnum.BINPACK,
    )


def test_retry_excludes_main_and_subordinate_claims_but_retains_other_workloads():
    retry = _instance(1)
    retry.distributed_servers = SimpleNamespace(
        subordinate_workers=[
            SimpleNamespace(
                worker_id=2,
                gpu_type=None,
                computed_resource_claim=ComputedResourceClaim(
                    ram=0,
                    vram={1: 30},
                ),
            ),
        ]
    )
    view = ResourceView([retry, _instance(2)], {1: Allocated(ram=40, vram={})})
    placement = view.with_model_instances([_instance(2)])

    assert placement.allocated(1) == Allocated(ram=50, vram={0: 20})
    assert placement.allocated(2) == Allocated(ram=0, vram={})
    assert view.allocated(1) == Allocated(ram=60, vram={0: 40})
    assert view.allocated(2) == Allocated(ram=0, vram={1: 30})


def test_subordinate_claim_with_no_gpu_type_counts_against_every_gpu_type():
    # GGUF never sets gpu_type on its instances or their subordinate workers,
    # since llama-box places by raw VRAM rather than by a named GPU type. A
    # rpc-server's claim must still be visible when some other backend (which
    # does pass a concrete gpu_type, e.g. "cuda") asks what's free on that
    # worker — otherwise it schedules on top of memory the rpc-server holds.
    gguf = _instance(1)
    gguf.gpu_type = None
    gguf.distributed_servers = SimpleNamespace(
        subordinate_workers=[
            SimpleNamespace(
                worker_id=2,
                gpu_type=None,
                computed_resource_claim=ComputedResourceClaim(ram=0, vram={0: 30}),
            ),
        ]
    )
    view = ResourceView([gguf])

    assert view.allocated(2, "cuda") == Allocated(ram=0, vram={0: 30})


def test_subordinate_gpu_type_wins_over_unset_parent_type():
    # A retried placement clears the parent's gpu_type but leaves the typed
    # subordinate claim in place. It still belongs to that subordinate's type.
    instance = _instance(1)
    instance.gpu_type = None
    instance.worker_id = 9
    instance.gpu_indexes = None
    instance.distributed_servers = SimpleNamespace(
        subordinate_workers=[
            SimpleNamespace(
                worker_id=2,
                gpu_type="cuda",
                computed_resource_claim=ComputedResourceClaim(ram=0, vram={0: 30}),
            ),
        ]
    )
    view = ResourceView([instance])

    assert view.allocated(2, "cuda") == Allocated(ram=0, vram={0: 30})
    assert view.allocated(2, "rocm") == Allocated(ram=0, vram={})
    assert view.allocated(2) == Allocated(ram=0, vram={0: 30})


def test_subordinate_without_gpu_type_uses_the_parent_type():
    instance = _instance(1)
    instance.worker_id = 9
    instance.gpu_indexes = None
    instance.distributed_servers = SimpleNamespace(
        subordinate_workers=[
            SimpleNamespace(
                worker_id=2,
                gpu_type=None,
                computed_resource_claim=ComputedResourceClaim(ram=0, vram={0: 30}),
            ),
        ]
    )
    view = ResourceView([instance])

    assert view.allocated(2, "cuda") == Allocated(ram=0, vram={0: 30})
    assert view.allocated(2, "rocm") == Allocated(ram=0, vram={})


def test_simulated_bindings_share_reservations_without_mutating_the_base_view():
    models = [_instance(1)]
    reservations = {1: Allocated(ram=40, vram={})}
    view = ResourceView(models, reservations)
    simulated = view.with_model_instances([*models, _instance(2)])
    reservations[1].ram = 90
    assert len(models) == 1

    assert view.allocatable(_worker()).ram == 40
    assert simulated.allocatable(_worker()).ram == 30
    simulated.allocated(1).vram[0] = 999
    assert view.allocated(1).vram == {0: 20}
    assert simulated.allocated(1).vram == {0: 40}


@pytest.mark.asyncio
async def test_selector_and_scorer_use_the_same_resource_view():
    from gpustack.scheduler.scheduler import build_candidate_selector
    from gpustack.policies.scorers.placement_scorer import PlacementScorer

    model, worker = _model(), _worker()
    view = ResourceView([], {1: Allocated(ram=50, vram={})})
    selector = build_candidate_selector(
        SimpleNamespace(),
        model,
        [],
        cpu_only=True,
        ram_claim=20,
        resource_view=view,
    )
    candidates = await selector.select_candidates([worker])
    scored = await PlacementScorer(model, [], max_score=100, resource_view=view).score(
        candidates
    )

    assert len(scored) == 1
    assert scored[0].score == pytest.approx(50)
    assert selector.get_worker_allocatable_resource(worker).ram == 40

    full = build_candidate_selector(
        SimpleNamespace(),
        model,
        [],
        cpu_only=True,
        ram_claim=20,
        resource_view=ResourceView([], {1: Allocated(ram=80, vram={})}),
    )
    assert full.get_worker_allocatable_resource(worker).ram == 10
    assert await full.select_candidates([worker]) == []
    assert selector.get_worker_allocatable_resource(worker).ram == 40


@pytest.mark.asyncio
async def test_group_slot_simulation_retains_cache_reservations():
    from gpustack.scheduler.group_capacity import GroupCapacity
    from gpustack.scheduler.offer_slot import count_offer_slots

    model, worker = _model(), _worker()
    capacity = GroupCapacity(
        SimpleNamespace(),
        model,
        [worker],
        [],
        cache_instances=[
            SimpleNamespace(
                worker_id=1,
                computed_resource_claim={"ram": 40},
                deleted_at=None,
            )
        ],
        resource_view=ResourceView([], {1: Allocated(ram=40, vram={})}),
    )
    offer = await count_offer_slots(
        make_selector=lambda instances: capacity._selector(model, instances, True, 20),
        workers=[worker],
        model_instances=[],
        limit=5,
    )

    assert offer.slots == 2
    assert len(offer.placements) == 2
    assert capacity._resource_view.allocatable(worker).ram == 50


@pytest.mark.parametrize(
    "reserved,expected_ram,expected_vram",
    [
        (None, 90, 60),
        (SystemReserved(ram=5), 85, 60),
        (SystemReserved(vram=7), 90, 53),
        (SystemReserved(ram=5, vram=7), 85, 53),
    ],
)
def test_allocatable_with_optional_system_reservations(
    reserved, expected_ram, expected_vram, caplog
):
    worker = _worker()
    worker.system_reserved = reserved
    worker.status = WorkerStatus(
        memory=MemoryInfo(total=100),
        gpu_devices=[{"index": 0, "type": "cuda", "memory": {"total": 80}}],
    )
    view = ResourceView([_instance(1, ram=10, vram=20)])

    with caplog.at_level("DEBUG", logger="gpustack.policies.resource_view"):
        available = view.allocatable(worker, "cuda")

    assert available.ram == expected_ram
    assert available.vram == {0: expected_vram}
    assert worker.system_reserved == reserved
    assert f"allocatable memory: {expected_ram}," in caplog.text


def test_allocatable_skips_debug_formatting_when_disabled(caplog):
    class WorkerName(str):
        def __format__(self, spec):
            raise AssertionError("Worker name formatted with debug logging disabled")

    worker = _worker()
    worker.name = WorkerName("worker")
    worker.system_reserved = None

    with caplog.at_level("WARNING", logger="gpustack.policies.resource_view"):
        available = ResourceView([]).allocatable(worker)

    assert available.ram == 100
    assert worker.system_reserved is None


@pytest.mark.parametrize("ram_claim, expected_groups", [(40, 1), (50, 0)])
def test_gpu_grouping_uses_shared_memory_after_reservations(ram_claim, expected_groups):
    from gpustack.policies.utils import group_worker_gpu_by_memory

    worker = _worker()
    worker.status = WorkerStatus(
        memory=MemoryInfo(total=100, is_unified_memory=True),
        gpu_devices=[{"index": 0, "type": "mps", "memory": {"total": 100}}],
    )
    resources = ResourceView([], {1: Allocated(ram=45, vram={})})
    groups = group_worker_gpu_by_memory([worker], resources, ram_claim, "mps")

    assert len(groups) == expected_groups
    if groups:
        assert groups[0][0].allocatable_vram == 45


@pytest.mark.parametrize(
    "devices,gpu_type,rocm_vram,expected",
    [
        ([(0, "cuda", 80)], None, 0, {0: 60}),
        ([(1, "cuda", 80)], None, 0, {1: 60}),
        ([(0, "cuda", 80), (1, "cuda", 80)], None, 0, {0: 60, 1: 60}),
        ([(0, "rocm", 80), (1, "cuda", 80)], "cuda", 0, {1: 60}),
        # VRAM committed on a GPU of any type comes out of the shared memory.
        ([(0, "rocm", 80), (1, "cuda", 80)], "cuda", 20, {1: 40}),
        ([(0, "rocm", 80), (1, "cuda", 80)], None, 20, {0: 40, 1: 40}),
        # Per-GPU capacity still counts only claims of the requested type.
        ([(0, "rocm", 30), (0, "cuda", 30)], "cuda", 20, {0: 30}),
    ],
)
def test_unified_memory_caps_every_reported_gpu(devices, gpu_type, rocm_vram, expected):
    worker = _worker()
    worker.status = WorkerStatus(
        memory=MemoryInfo(total=100, is_unified_memory=True),
        gpu_devices=[
            {"index": index, "type": type_, "memory": {"total": total}}
            for index, type_, total in devices
        ],
    )
    rocm = _instance(1, ram=0, vram=rocm_vram)
    rocm.gpu_type = "rocm"
    resources = ResourceView(
        [rocm] if rocm_vram else [], {1: Allocated(ram=30, vram={})}
    )

    allocatable = resources.allocatable(worker, gpu_type)
    assert allocatable.vram == expected
    assert allocatable.ram == 60 - rocm_vram


def test_scheduling_policies_require_an_explicit_resource_view():
    from gpustack.scheduler.scheduler import build_candidate_selector
    from gpustack.policies.scorers.placement_scorer import PlacementScorer

    with pytest.raises(TypeError, match="resource_view"):
        build_candidate_selector(SimpleNamespace(), _model(), [])
    with pytest.raises(TypeError, match="resource_view"):
        PlacementScorer(_model(), [])


@pytest.mark.parametrize(
    "selector_type",
    [
        AscendMindIEResourceFitSelector,
        GGUFResourceFitSelector,
        SGLangResourceFitSelector,
        VGPUResourceFitSelector,
        VLLMResourceFitSelector,
        CustomBackendResourceFitSelector,
        InstanceTypeWholeCardSelector,
    ],
)
def test_every_backend_uses_reservations_from_its_constructor(selector_type):
    instances = [_instance(1)]
    resource_view = ResourceView(instances, {1: Allocated(ram=30, vram={})})
    if selector_type is GGUFResourceFitSelector:
        selector = selector_type(_model(), instances, resource_view=resource_view)
    else:
        selector = selector_type(
            SimpleNamespace(), _model(), instances, resource_view=resource_view
        )

    assert selector.get_worker_allocatable_resource(_worker()).ram == 50


@pytest.mark.parametrize("worker_id", [1, 2])
@pytest.mark.parametrize(
    "backend,existing_backend",
    [
        (BackendEnum.VLLM, BackendEnum.VLLM),
        (None, BackendEnum.VLLM),
        (BackendEnum.VLLM, ""),
        ("", None),
    ],
)
def test_distributed_deployment_limit_uses_model_bindings(
    worker_id, backend, existing_backend
):
    model = _model()
    model.backend = backend
    existing = _instance(1)
    existing.name = "distributed-model"
    existing.model = _model()
    existing.model.backend = existing_backend
    existing.distributed_servers = SimpleNamespace(
        subordinate_workers=[SimpleNamespace(worker_id=2)]
    )
    instances = [existing]
    selector = VLLMResourceFitSelector(
        SimpleNamespace(), model, instances, resource_view=ResourceView(instances)
    )
    worker = _worker()
    worker.id = worker_id

    assert not selector._validate_distributed_limit_per_worker(worker)
    assert "distributed-model" in selector.get_messages()[0]


@pytest.mark.parametrize("worker_id", [1, 2])
@pytest.mark.parametrize(
    "backend, allowed",
    [(BackendEnum.VLLM, True), (None, True), (BackendEnum.SGLANG, False)],
)
def test_managed_vllm_bindings_use_resource_and_port_admission(
    worker_id, backend, allowed
):
    model = _model()
    model.backend = backend
    existing = _instance(1)
    existing.name = "managed-model"
    existing.model = model
    existing.distributed_servers = SimpleNamespace(
        subordinate_workers=[SimpleNamespace(worker_id=2)], workloads=[]
    )
    instances = [existing]
    selector = VLLMResourceFitSelector(
        SimpleNamespace(), model, instances, resource_view=ResourceView(instances)
    )
    worker = _worker()
    worker.id = worker_id

    assert selector._validate_distributed_limit_per_worker(worker) is allowed
    assert ResourceView(instances).allocated(1).vram == {0: 20}


@pytest.mark.parametrize("task_state", ["unknown", "stopped"])
def test_managed_worker_loss_keeps_main_and_headless_claims(task_state):
    instance = _instance(1)
    instance.state = "unreachable"
    instance.distributed_servers = SimpleNamespace(
        workloads=[SimpleNamespace(worker_id=2, state=task_state)],
        subordinate_workers=[
            SimpleNamespace(
                worker_id=2,
                gpu_type=None,
                computed_resource_claim=ComputedResourceClaim(vram={1: 30}),
            )
        ],
    )
    view = ResourceView([instance])
    assert view.allocated(1) == Allocated(ram=10, vram={0: 20})
    assert view.allocated(2) == Allocated(ram=0, vram={1: 30})


@pytest.mark.parametrize("gpu_type", [None, "cuda", "rocm"])
@pytest.mark.parametrize(
    "roles,expected_ram,expected_vram",
    [("main", 30, 20), ("subordinate", 40, 10), ("both", 70, 30)],
)
def test_gpu_type_filter_preserves_host_ram(
    gpu_type, roles, expected_ram, expected_vram
):
    main = _instance(1, ram=30, vram=20)
    subordinate = _instance(2, ram=80, vram=90)
    subordinate.worker_id = 2
    subordinate.distributed_servers = SimpleNamespace(
        subordinate_workers=[
            SimpleNamespace(
                worker_id=1,
                gpu_type="cuda",
                computed_resource_claim=ComputedResourceClaim(ram=40, vram={0: 10}),
            )
        ]
    )
    instances = {
        "main": [main],
        "subordinate": [subordinate],
        "both": [main, subordinate],
    }
    view = ResourceView(instances[roles])

    allocated = view.allocated(1, gpu_type)
    assert allocated.ram == expected_ram
    assert allocated.vram == ({0: expected_vram} if gpu_type != "rocm" else {})
    assert view.allocatable(_worker(), gpu_type).ram == 90 - expected_ram


@pytest.mark.parametrize(
    "sleep, expected_ram",
    [
        (None, 10),
        (ModelInstanceSleepStatus(current_level="L2", locked_ram_bytes=0), 10),
        (ModelInstanceSleepStatus(current_level="L1", locked_ram_bytes=500), 510),
    ],
)
def test_a_sleeping_engine_keeps_its_devices_and_holds_its_weights(sleep, expected_ram):
    instance = _instance(1)
    instance.sleep_status = sleep
    allocated = ResourceView([instance]).allocated(1, "cuda")
    assert allocated.ram == expected_ram
    assert allocated.vram == {0: 20}


@pytest.mark.parametrize(
    "phase, residual, reason, expected",
    [
        (SleepPhaseEnum.ASLEEP, 3, SleepReasonEnum.POOL, 3),
        # Not measured yet, or about to use all of it.
        (SleepPhaseEnum.ASLEEP, None, SleepReasonEnum.POOL, 20),
        (SleepPhaseEnum.FALLING_ASLEEP, 3, SleepReasonEnum.POOL, 20),
        (SleepPhaseEnum.WAKING, 3, SleepReasonEnum.POOL, 20),
        # Its GPU stays its own.
        (SleepPhaseEnum.ASLEEP, 3, SleepReasonEnum.WARM_CACHE, 20),
    ],
)
def test_only_a_sleeper_of_a_pool_leaves_its_gpu_to_others(
    phase, residual, reason, expected
):
    instance = _instance(1)
    instance.sleep_status = ModelInstanceSleepStatus(
        phase=phase, reason=reason, residual_vram_bytes=residual
    )
    assert ResourceView([instance]).allocated(1, "cuda").vram == {0: expected}


@pytest.mark.parametrize(
    "claim, residual, expected",
    [
        ({0: 20}, 3, {0: 3}),
        ({0: 20}, 30, {0: 20}),
        ({2: 20, 0: 20}, 7, {0: 3, 2: 4}),
        ({0: 10, 1: 30}, 20, {0: 5, 1: 15}),
        ({0: 10, 1: 30}, 50, {0: 10, 1: 30}),
        ({0: 0, 1: 30}, 7, {0: 0, 1: 7}),
        ({0: 10, 1: 30}, 0, {0: 0, 1: 0}),
    ],
)
def test_a_pool_sleeper_accounts_for_its_total_residual_once(claim, residual, expected):
    instance = _instance(1)
    instance.gpu_indexes = list(claim)
    instance.computed_resource_claim.vram = claim
    instance.sleep_status = ModelInstanceSleepStatus(
        phase=SleepPhaseEnum.ASLEEP,
        reason=SleepReasonEnum.POOL,
        residual_vram_bytes=residual,
    )

    assert ResourceView([instance]).allocated(1, "cuda").vram == expected


def test_vram_holders_lists_every_instance_on_a_gpu():
    main = _instance(1, vram=20)
    subordinate = _instance(2, vram=90)
    subordinate.worker_id = 2
    subordinate.distributed_servers = SimpleNamespace(
        subordinate_workers=[
            SimpleNamespace(
                worker_id=1,
                gpu_type="cuda",
                computed_resource_claim=ComputedResourceClaim(vram={0: 10}),
            )
        ]
    )
    view = ResourceView([main, subordinate])

    assert view.vram_holders(1, "cuda") == {0: [(main, 20), (subordinate, 10)]}
    assert view.vram_holders(1, "rocm") == {}
    assert view.vram_holders(3) == {}
