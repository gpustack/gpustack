"""Regression tests for large-fleet PD group placement and port-probing scaling."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

from gpustack.policies import utils as policy_utils
from gpustack.policies.base import Allocated, ModelInstanceScheduleCandidate
from gpustack.policies.candidate_selectors.base_candidate_selector import (
    ScheduleCandidatesSelector,
)
from gpustack.policies.candidate_selectors.instance_type_whole_card_selector import (
    InstanceTypeWholeCardSelector,
)
from gpustack.policies.candidate_selectors.vgpu_resource_fit_selector import (
    VGPUResourceFitSelector,
)
from gpustack.policies.candidate_selectors.vllm_resource_fit_selector import (
    VLLMResourceFitSelector,
)
from gpustack.policies.resource_view import ResourceView
from gpustack.scheduler import (
    calculator,
    evaluator,
    group_capacity,
    group_schedule,
    group_solver,
    port_budget,
    scheduler,
)
from gpustack.scheduler.group_capacity import (
    GroupCapacity,
    _RoleProjection,
    _idle_worker_profile_key,
)
from gpustack.scheduler.group_schedule import schedule_group
from gpustack.scheduler.group_solver import (
    GatherRequest,
    GroupInfeasible,
    GroupPlacement,
    RoleDemand,
    solve_group_placement,
)
from gpustack.schemas.cache_services import CacheServiceInstanceBase
from gpustack.schemas.clusters import GatherStrategyEnum
from gpustack.schemas.models import (
    BackendEnum,
    ComputedResourceClaim,
    DisaggregationSpec,
    GPUSelector,
    GPUTypeSelector,
    GatherSpec,
    Model,
    ModelInstance,
    ModelInstanceStateEnum,
    RoleSpec,
    SourceEnum,
    role_effective_model,
)
from gpustack.schemas.port_reservations import WorkerPortAvailability
from gpustack.schemas.workers import CPUInfo, GPUMaintenance, GPUNetworkInfo
from gpustack.utils.gpu_config import update_gpu_device_configs
from gpustack.topology.view import build_view
from tests.fixtures.workers.fixtures import linux_nvidia_22_H100_80gx8

GIB = 1024**3

_LLAMA_8B_CONFIG = SimpleNamespace(
    num_hidden_layers=32,
    hidden_size=4096,
    num_attention_heads=32,
    num_key_value_heads=8,
    head_dim=128,
    max_position_embeddings=131072,
    torch_dtype="bfloat16",
    architectures=["LlamaForCausalLM"],
    quantization_config=None,
)


@pytest.fixture(autouse=True)
def launch_catalog(monkeypatch):
    monkeypatch.setattr(
        evaluator, "load_backend_definition", AsyncMock(return_value=None)
    )


def _read_only_session():
    session = MagicMock()
    result = MagicMock()
    result.all = MagicMock(return_value=[])
    result.first = MagicMock(return_value=None)
    session.exec = AsyncMock(return_value=result)
    session.in_transaction = MagicMock(return_value=False)
    return session


def _session_cm():
    cm = MagicMock()
    cm.__aenter__ = AsyncMock(return_value=_read_only_session())
    cm.__aexit__ = AsyncMock(return_value=False)
    return cm


def _clone_h100_worker(worker_id: int, cluster_id: int = 1):
    worker = linux_nvidia_22_H100_80gx8().model_copy(deep=True)
    worker.id = worker_id
    worker.name = f"h100-worker-{worker_id}"
    worker.ip = f"10.0.{worker_id // 250}.{(worker_id % 250) + 1}"
    worker.cluster_id = cluster_id
    worker.status.cpu = CPUInfo(total=16)
    return worker


def _pd_model(
    *,
    prefill: int = 1,
    decode: int = 1,
    router: int = 1,
    mode: str = "vllm-nixl",
    source: SourceEnum = SourceEnum.HUGGING_FACE,
    gpu_selector: GPUSelector = None,
) -> Model:
    roles = [
        RoleSpec(name="prefill", replicas=prefill),
        RoleSpec(name="decode", replicas=decode),
    ]
    if router:
        roles.append(RoleSpec(name="router", replicas=router))
    model = Model(
        id=1,
        name="pd-scale-test",
        cluster_id=1,
        source=source,
        huggingface_repo_id=(
            "meta-llama/Llama-3.1-8B-Instruct"
            if source == SourceEnum.HUGGING_FACE
            else None
        ),
        local_path="/models/llama" if source == SourceEnum.LOCAL_PATH else None,
        backend=BackendEnum.VLLM.value,
        disaggregation=DisaggregationSpec(mode=mode),
        gather=GatherSpec(strategy=GatherStrategyEnum.PREFER_GATHER),
        roles=roles,
        gpu_selector=gpu_selector,
    )
    return model


def _unplaced_group_instances(model: Model):
    rows = []
    next_id = 1
    for role in model.roles:
        if role.name == "router":
            continue
        for idx in range(role.replicas):
            rows.append(
                ModelInstance(
                    id=next_id,
                    name=f"{model.name}-{role.name}-{idx}",
                    model_id=model.id,
                    model_name=model.name,
                    cluster_id=model.cluster_id,
                    role=role.name,
                    group_id="g1",
                    state=ModelInstanceStateEnum.PENDING,
                )
            )
            next_id += 1
    return rows


def test_reserved_ports_by_worker_matches_reserved_ports_on():
    """O(I) port pre-indexing must match per-worker reserved_ports_on across all sources."""
    model_instances = [
        SimpleNamespace(
            worker_id=1,
            port=40000,
            ports=[40001, 40002],
            named_ports={"kv": SimpleNamespace(base=40010, count=3)},
            distributed_servers=SimpleNamespace(
                subordinate_workers=[
                    SimpleNamespace(worker_id=2, ports=[40020, 40021]),
                ]
            ),
        ),
        SimpleNamespace(
            worker_id=2,
            port=40030,
            ports=[],
            named_ports={},
            distributed_servers=None,
        ),
    ]
    cache_instances = [
        CacheServiceInstanceBase(
            name="cache-1",
            cache_service_id=1,
            worker_id=1,
            cluster_id=1,
            port=40040,
            ports={"metrics": 40041},
        ),
        CacheServiceInstanceBase(
            name="cache-3",
            cache_service_id=1,
            worker_id=3,
            cluster_id=1,
            port=40050,
            ports=None,
        ),
    ]

    indexed = port_budget.reserved_ports_by_worker(model_instances, cache_instances)

    for wid in (1, 2, 3, 4):
        expected = port_budget.reserved_ports_on(wid, model_instances, cache_instances)
        assert indexed.get(wid, set()) == expected


def test_idle_profile_key_distinguishes_gpu_network_inet_and_labels():
    """Workers differing in GPU network inet or GPU labels must not share a profile."""
    w_with_inet = _clone_h100_worker(1)
    w_without_inet = _clone_h100_worker(2)
    w_with_inet.status.gpu_devices[0].network = GPUNetworkInfo(
        status="up", inet="10.1.0.1"
    )
    w_without_inet.status.gpu_devices[0].network = GPUNetworkInfo(status="up", inet="")

    k1 = _idle_worker_profile_key(
        w_with_inet, include_cpu=False, include_gpu_labels=False
    )
    k2 = _idle_worker_profile_key(
        w_without_inet, include_cpu=False, include_gpu_labels=False
    )
    assert k1 is not None
    assert k2 is not None
    assert k1 != k2

    w_label_a = _clone_h100_worker(3)
    w_label_b = _clone_h100_worker(4)
    w_label_a.gpu_device_configs = update_gpu_device_configs(
        None, w_label_a.status.gpu_devices[0], labels={"tier": "gold"}, labels_set=True
    )
    w_label_b.gpu_device_configs = update_gpu_device_configs(
        None,
        w_label_b.status.gpu_devices[0],
        labels={"tier": "silver"},
        labels_set=True,
    )
    assert _idle_worker_profile_key(
        w_label_a, include_cpu=False, include_gpu_labels=True
    ) != _idle_worker_profile_key(w_label_b, include_cpu=False, include_gpu_labels=True)


@pytest.mark.asyncio
async def test_idle_profile_offer_reuse_on_large_fleet(monkeypatch, config):
    """Identical idle workers share a single selector evaluation while distinct,
    occupied, maintenance, and externally-reserved workers are evaluated separately."""
    monkeypatch.setattr(group_capacity, "_IDLE_PROFILE_CACHE_MIN_WORKERS", 4)

    # 8 identical idle workers (1..8) + 1 different VRAM (9) + 1 maintenance GPU (10)
    # + 1 with a running ModelInstance (11) + 1 with a ResourceView reservation (12).
    workers = [_clone_h100_worker(i) for i in range(1, 13)]
    workers[8].status.gpu_devices[0].memory.total = 40 * GIB
    workers[9].gpu_device_configs = update_gpu_device_configs(
        None,
        workers[9].status.gpu_devices[0],
        maintenance=GPUMaintenance(enabled=True, message="test"),
        maintenance_set=True,
    )

    existing_instance = ModelInstance(
        id=99,
        name="existing",
        model_id=99,
        model_name="existing",
        cluster_id=1,
        worker_id=11,
        gpu_indexes=[0],
        computed_resource_claim=ComputedResourceClaim(vram={0: 60 * GIB}, ram=4 * GIB),
        state=ModelInstanceStateEnum.RUNNING,
    )
    reservations = {12: Allocated(ram=0, vram={0: 70 * GIB})}

    model = _pd_model(prefill=1, decode=1, router=0)
    resource_view = ResourceView([existing_instance], reservations)

    selector_worker_ids = []
    real_select = VLLMResourceFitSelector.select_candidates

    async def spy_select(self, candidate_workers):
        selector_worker_ids.append([w.id for w in candidate_workers])
        return await real_select(self, candidate_workers)

    monkeypatch.setattr(VLLMResourceFitSelector, "select_candidates", spy_select)

    with (
        patch.object(
            calculator,
            "get_pretrained_config",
            return_value=_LLAMA_8B_CONFIG,
        ),
        patch.object(policy_utils, "get_model_weight_size", return_value=16 * GIB),
        patch(
            "gpustack.policies.worker_filters.backend_framework_filter.async_session",
            side_effect=_session_cm,
        ),
    ):
        cap = GroupCapacity(
            config,
            model,
            workers,
            [existing_instance],
            resource_view=resource_view,
        )
        slots = await cap.sizing("prefill", [w.id for w in workers])

    # All 12 workers fit at least one prefill member, and identical idle workers
    # 2..8 reuse worker 1's offer without re-running VLLMResourceFitSelector.
    assert set(slots.keys()) == {w.id for w in workers}
    first_pass_ids = [ids[0] for ids in selector_worker_ids]
    assert first_pass_ids.count(1) >= 1
    for reused_id in range(2, 9):
        assert reused_id not in first_pass_ids
    # Distinct hardware/state workers must each invoke the selector individually.
    for distinct_id in (9, 10, 11, 12):
        assert distinct_id in first_pass_ids

    # Rebound offers must reference the target worker and its own worker ID.
    offer_w5 = cap._offers[("prefill", 5)]
    assert offer_w5
    assert offer_w5[0].worker.id == 5
    if offer_w5[0].eligible_gpu_indexes_by_worker:
        assert set(offer_w5[0].eligible_gpu_indexes_by_worker.keys()) == {5}


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["local_path", "gpu_ids"])
async def test_idle_profile_offer_reuse_skips_local_path_and_gpu_ids(
    monkeypatch, config, case
):
    """LOCAL_PATH models and explicit gpu_ids selectors must never share idle offers."""
    monkeypatch.setattr(group_capacity, "_IDLE_PROFILE_CACHE_MIN_WORKERS", 2)
    workers = [_clone_h100_worker(i) for i in range(1, 5)]
    if case == "local_path":
        model = _pd_model(source=SourceEnum.LOCAL_PATH)
    else:
        model = _pd_model(gpu_selector=GPUSelector(gpu_ids=["h100-worker-1:cuda:0"]))

    cap = GroupCapacity(
        config,
        model,
        workers,
        [],
        resource_view=ResourceView([]),
    )
    projected = _RoleProjection(
        model=role_effective_model(model, "prefill"), cpu_only=False
    )
    key, rebound = cap._lookup_idle_profile_offer(
        "prefill", ("prefill",), projected, workers[0], 1
    )
    assert key is None
    assert rebound is None


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["first_full_rest_open", "first_open_rest_full"])
async def test_idle_profile_offer_reuse_disabled_for_gpu_type_selector(
    monkeypatch, config, scenario
):
    """Selectors reading external per-node Devices state (vGPU / whole-card
    InstanceType) must never share idle offers across workers."""
    assert ScheduleCandidatesSelector.supports_idle_profile_reuse is False
    assert VGPUResourceFitSelector.supports_idle_profile_reuse is False
    assert InstanceTypeWholeCardSelector.supports_idle_profile_reuse is False

    monkeypatch.setattr(group_capacity, "_IDLE_PROFILE_CACHE_MIN_WORKERS", 4)
    workers = [_clone_h100_worker(i) for i in range(1, 21)]
    model = _pd_model(prefill=1, decode=1, router=0)
    model.gpu_type_selector = GPUTypeSelector(type="h100-80g")

    available_ids = (
        {w.id for w in workers[1:]}
        if scenario == "first_full_rest_open"
        else {workers[0].id}
    )

    class _MockVGPUSelector(VGPUResourceFitSelector):
        async def select_candidates(self, candidate_workers):
            out = []
            for w in candidate_workers:
                if w.id in available_ids:
                    out.append(
                        ModelInstanceScheduleCandidate(
                            worker=w,
                            gpu_indexes=[0],
                            computed_resource_claim=ComputedResourceClaim(
                                vram={0: 16 * GIB}, ram=4 * GIB
                            ),
                        )
                    )
            return out

    cap = GroupCapacity(
        config,
        model,
        workers,
        [],
        resource_view=ResourceView([]),
    )
    monkeypatch.setattr(
        cap,
        "_selector",
        lambda *args, **kwargs: _MockVGPUSelector(
            config,
            model,
            [],
            resource_view=ResourceView([]),
        ),
    )
    cap._eligible["prefill"] = {w.id: w for w in workers}
    cap._projected["prefill"] = _RoleProjection(
        model=role_effective_model(model, "prefill"), cpu_only=False
    )

    slots = await cap.sizing("prefill", [w.id for w in workers])
    positive = {wid for wid, count in slots.items() if count > 0}
    assert positive == available_ids


@pytest.mark.asyncio
async def test_idle_profile_offer_reuse_defaults_off_for_custom_selector(
    monkeypatch, config
):
    """Any selector that does not opt in via supports_idle_profile_reuse stays
    unshared by default."""
    monkeypatch.setattr(group_capacity, "_IDLE_PROFILE_CACHE_MIN_WORKERS", 2)
    workers = [_clone_h100_worker(i) for i in range(1, 5)]
    model = _pd_model(prefill=1, decode=1, router=0)

    class _CustomSelector(ScheduleCandidatesSelector):
        async def select_candidates(self, candidate_workers):
            return []

    cap = GroupCapacity(
        config,
        model,
        workers,
        [],
        resource_view=ResourceView([]),
    )
    monkeypatch.setattr(
        cap,
        "_selector",
        lambda *args, **kwargs: _CustomSelector(
            config, model, [], resource_view=ResourceView([])
        ),
    )
    projected = _RoleProjection(
        model=role_effective_model(model, "prefill"), cpu_only=False
    )
    key, rebound = cap._lookup_idle_profile_offer(
        "prefill", ("prefill",), projected, workers[0], 1
    )
    assert key is None
    assert rebound is None


@pytest.mark.asyncio
async def test_chunked_attendant_check_stops_early_and_preserves_refusal_diagnostics():
    """Cluster-wide attendant checks stop after enough slots fit, yet scan all
    workers when infeasible so refusal unmeasured counts stay exact."""
    workers = [_clone_h100_worker(i) for i in range(1, 129)]
    view = build_view(None, workers)
    demands = [RoleDemand(role="prefill", replicas=1)]
    attendants = [RoleDemand(role="router", replicas=1, cluster_wide=True)]
    request = GatherRequest()

    probed_router_calls = []

    async def cap_feasible(role, worker_ids, placed):
        if role == "router":
            probed_router_calls.append(list(worker_ids))
        return {wid: 1 for wid in worker_ids}

    placement = await solve_group_placement(
        view.root,
        demands,
        cap_feasible,
        view.scopes(),
        request,
        attendants=attendants,
        limit=4,
    )
    assert isinstance(placement, GroupPlacement)
    assert probed_router_calls
    assert all(
        len(call) <= group_solver._ATTENDANT_PROBE_CHUNK for call in probed_router_calls
    )

    # When infeasible (5 workers unmeasured, rest have 0 slots), every worker
    # must still be checked so `unmeasured` reflects the whole cluster, and
    # the solver short-circuits instead of rescanning all 128 domains (O(N^2)).
    unmeasured_ids = {10, 50, 90, 120, 128}
    seen_infeasible = set()
    router_call_count = 0

    async def cap_infeasible(role, worker_ids, placed):
        nonlocal router_call_count
        if role == "prefill":
            return {wid: 1 for wid in worker_ids}
        router_call_count += 1
        seen_infeasible.update(worker_ids)
        return {wid: 0 for wid in worker_ids if wid not in unmeasured_ids}

    refusal = await solve_group_placement(
        view.root,
        demands,
        cap_infeasible,
        view.scopes(),
        request,
        attendants=attendants,
        limit=1,
    )
    assert isinstance(refusal, GroupInfeasible)
    assert seen_infeasible == {w.id for w in workers}
    assert refusal.unmeasured == len(unmeasured_ids)
    # 128 / 32 = 4 chunk calls on the first domain + 1 empty-cluster check = 5,
    # instead of 128 domains x 4 chunks = 512 calls.
    assert router_call_count <= 5

    # When router only collides with `placed` on domain 1 (empty cluster has
    # room on worker 1), the solver must NOT short-circuit and must find
    # prefill on worker 2 + router on worker 1.
    async def cap_only_worker_1_for_router(role, worker_ids, placed):
        if role == "prefill":
            return {wid: 1 for wid in worker_ids}
        placed_ids = {p.worker_id for p in placed}
        return {
            wid: (1 if wid == 1 and wid not in placed_ids else 0) for wid in worker_ids
        }

    placed_alt = await solve_group_placement(
        view.root,
        demands,
        cap_only_worker_1_for_router,
        view.scopes(),
        request,
        attendants=attendants,
        limit=1,
    )
    assert isinstance(placed_alt, GroupPlacement)
    assert placed_alt.assignments["prefill"] != [1]


@pytest.mark.asyncio
async def test_schedule_group_lazy_port_probing_retry_and_escalation(
    monkeypatch, config
):
    """Large PD fleets probe only chosen placement machines first, escalate in
    concurrent batches on failure (avoiding serial single-worker timeouts), and
    fall back to eager probing if batches exhaust."""
    monkeypatch.setattr(group_schedule, "_LAZY_PORT_PROBE_THRESHOLD", 4)
    monkeypatch.setattr(group_schedule, "_LAZY_PORT_PROBE_RETRY_BATCHES", (16, 32))

    workers = [_clone_h100_worker(i) for i in range(1, 41)]
    model = _pd_model(prefill=1, decode=1, router=1)

    def _ok_snap(wid: int) -> WorkerPortAvailability:
        return WorkerPortAvailability(
            worker_id=wid,
            port_range="40000-40063",
            unavailable_ports=[],
            generation=uuid4(),
        )

    async def _run_with_probe(probe_fn):
        group_rows = _unplaced_group_instances(model)
        session = MagicMock()
        session.in_transaction = MagicMock(return_value=False)
        with (
            patch.object(
                group_schedule.Cluster, "one_by_id", AsyncMock(return_value=None)
            ),
            patch.object(
                group_schedule, "cache_instances_in", AsyncMock(return_value=[])
            ),
            patch.object(
                group_schedule, "ready_worker_ids", AsyncMock(return_value=set())
            ),
            patch.object(group_schedule, "worker_port_snapshots", side_effect=probe_fn),
            patch.object(
                calculator,
                "get_pretrained_config",
                return_value=_LLAMA_8B_CONFIG,
            ),
            patch.object(policy_utils, "get_model_weight_size", return_value=16 * GIB),
            patch(
                "gpustack.policies.worker_filters.backend_framework_filter.async_session",
                side_effect=_session_cm,
            ),
        ):
            return await schedule_group(session, config, model, workers, [], group_rows)

    # Case 1: Happy path probes only the 1-2 chosen workers, not all 40.
    happy_calls = []

    async def probe_happy(target_workers):
        ids = [w.id for w in target_workers]
        happy_calls.append(ids)
        return {wid: _ok_snap(wid) for wid in ids}

    by_instance, messages = await _run_with_probe(probe_happy)
    assert messages == []
    assert by_instance is not None and len(by_instance) == 2
    assert len(happy_calls) == 1
    assert len(happy_calls[0]) <= 2

    # Case 2: First 12 workers are unreachable -> attempt 0 probes 1 machine,
    # retry expands concurrently by batch size 16 and succeeds on attempt 1
    # (2 total probe calls instead of 12 serial single-worker timeouts).
    retry_calls = []
    unreachable = set(range(1, 13))

    async def probe_first_twelve_unreachable(target_workers):
        ids = [w.id for w in target_workers]
        retry_calls.append(ids)
        return {wid: _ok_snap(wid) for wid in ids if wid not in unreachable}

    by_instance, messages = await _run_with_probe(probe_first_twelve_unreachable)
    assert messages == []
    assert by_instance is not None and len(by_instance) == 2
    assert len(retry_calls) == 2
    assert len(retry_calls[0]) <= 2
    assert len(retry_calls[1]) == 16
    chosen_after_retry = {c.worker.id for c in by_instance.values()}
    assert chosen_after_retry.isdisjoint(unreachable)

    # Case 3: Every probed worker is unreachable -> escalates in batches
    # (1 -> 16 -> 23 remaining) and refuses cleanly.
    escalation_calls = []

    async def probe_all_unreachable(target_workers):
        escalation_calls.append([w.id for w in target_workers])
        return {}

    by_instance, messages = await _run_with_probe(probe_all_unreachable)
    assert by_instance is None
    assert messages
    assert len(escalation_calls) <= 4
    probed_union = {wid for call in escalation_calls for wid in call}
    assert probed_union == {w.id for w in workers}


@pytest.mark.asyncio
async def test_pick_port_verified_candidate_probes_in_score_descending_chunks(
    monkeypatch,
):
    """Deferred port verification probes top-scoring chunks first, falls back to
    subsequent chunks when ports fail, and sorts score=None candidates last."""
    workers = [_clone_h100_worker(i) for i in range(1, 81)]
    candidates = [
        ModelInstanceScheduleCandidate(
            worker=w,
            gpu_indexes=[0],
            computed_resource_claim=ComputedResourceClaim(),
            score=float(w.id),
        )
        for w in workers
    ]
    # Include an unscored candidate at index 0 to ensure None sorts after scored items.
    candidates[0].score = None

    probed_chunks = []

    async def fake_filter(
        session,
        model,
        role,
        chunk,
        all_workers,
        model_instances,
        exclude_instance_id,
        *,
        backend_family=None,
        retiring_by_worker=None,
    ):
        ids = [c.worker.id for c in chunk]
        probed_chunks.append(ids)
        # Reject top 32 (80..49); accept worker 48 in chunk 2.
        accepted = [c for c in chunk if c.worker.id <= 48]
        msgs = [] if accepted else [f"rejected {len(chunk)}"]
        return accepted, msgs

    monkeypatch.setattr(port_budget, "filter_candidates", fake_filter)

    winner, messages = await scheduler._pick_port_verified_candidate(
        session=None,
        model=_pd_model(),
        role="router",
        scored_candidates=candidates,
        workers=workers,
        model_instances=[],
        exclude_instance_id=None,
        backend_family=BackendEnum.VLLM.value,
        retiring_by_worker=None,
        chunk_size=32,
    )

    assert winner is not None
    assert winner.worker.id == 48
    assert len(probed_chunks) == 2
    assert probed_chunks[0][0] == 80
    assert probed_chunks[0][-1] == 49
    assert probed_chunks[1][0] == 48
    # Unscored worker 1 was never probed ahead of scored candidates.
    assert 1 not in probed_chunks[0]
    assert 1 not in probed_chunks[1]
    assert messages == ["rejected 32"]
