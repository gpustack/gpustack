"""The admission lock rechecks what a bound member's launch will be judged by."""

from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy.dialects import mysql, postgresql

from gpustack.scheduler import group_schedule, scheduler
from gpustack.schemas.models import (
    ComputedResourceClaim,
    DisaggregationSpec,
    Model,
    ModelInstance,
    ModelInstanceStateEnum,
    PDModeEnum,
    PDRevisionState,
    RoleSpec,
    SourceEnum,
)
from gpustack.schemas.pd_mode_resolution import PD_EXECUTION_SCHEMA_VERSION
from gpustack.schemas.workers import (
    GPUDeviceStatus,
    MemoryInfo,
    SystemReserved,
    Worker,
    WorkerStateEnum,
    WorkerStatus,
)
from tests.utils.model import new_model, new_model_instance


def _worker(versions):
    return SimpleNamespace(
        id=3,
        name="w",
        ip="10.0.0.3",
        ifname="eth0",
        deleted_at=None,
        state=WorkerStateEnum.READY,
        cluster_id=None,
        status=SimpleNamespace(pd_execution_versions=versions, kernel=None),
    )


def _model(execution_id="e1", replicas=1):
    model = new_model(1, "pd", replicas=replicas, huggingface_repo_id="org/m")
    model.pd_revision_state = PDRevisionState(
        running_revision_id=23, execution_id=execution_id
    )
    return model


@pytest.fixture
def lock(monkeypatch):
    instance = new_model_instance(7, "prefill", 1, state=ModelInstanceStateEnum.PENDING)
    instance.pd_revision_id = 23
    instance.group_id = "1-e1"
    session = SimpleNamespace(rollback=AsyncMock())
    state = SimpleNamespace(
        worker=_worker([PD_EXECUTION_SCHEMA_VERSION]), model=_model()
    )
    monkeypatch.setattr(
        scheduler.ModelInstance,
        "all_by_field",
        AsyncMock(side_effect=lambda *a, **k: [instance]),
    )
    monkeypatch.setattr(
        scheduler.Worker,
        "all_by_ids",
        AsyncMock(side_effect=lambda *a, **k: [state.worker]),
    )
    monkeypatch.setattr(
        scheduler.Model,
        "one_by_id",
        AsyncMock(side_effect=lambda *a, **k: state.model),
    )

    async def run():
        candidate = SimpleNamespace(worker=state.worker, subordinate_workers=[])
        return await scheduler._lock_scheduling_admission(
            session, _model(), [instance], {instance.id: candidate}
        )

    return SimpleNamespace(run=run, state=state, session=session, instance=instance)


@pytest.mark.asyncio
async def test_a_current_bound_member_is_admitted(lock):
    assert await lock.run() == {lock.instance.id: lock.instance}


@pytest.mark.asyncio
async def test_a_worker_without_the_plan_schema_is_refused_under_lock(lock):
    lock.state.worker = _worker([])

    assert await lock.run() is None
    lock.session.rollback.assert_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "current", [_model(execution_id="e2"), _model(replicas=0), None]
)
async def test_a_member_the_launch_gate_would_refuse_is_not_placed(lock, current):
    lock.state.model = current

    assert await lock.run() is None
    lock.session.rollback.assert_awaited()


@pytest.mark.asyncio
async def test_unplaced_pending_to_analyzing_is_admitted(lock, monkeypatch):
    expected = lock.instance.model_copy(deep=True)
    current = lock.instance.model_copy(
        deep=True, update={"state": ModelInstanceStateEnum.ANALYZING}
    )
    monkeypatch.setattr(
        scheduler.ModelInstance,
        "all_by_field",
        AsyncMock(side_effect=[[expected], [current]]),
    )
    candidate = SimpleNamespace(worker=lock.state.worker, subordinate_workers=[])

    admission = await scheduler._lock_scheduling_admission(
        lock.session, _model(), [expected], {expected.id: candidate}
    )

    assert admission == {expected.id: current}
    lock.session.rollback.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "initial_state,current_state,current_worker_id",
    [
        (ModelInstanceStateEnum.PENDING, ModelInstanceStateEnum.ERROR, None),
        (ModelInstanceStateEnum.PENDING, ModelInstanceStateEnum.SCHEDULED, 9),
        (ModelInstanceStateEnum.ANALYZING, ModelInstanceStateEnum.PENDING, None),
        (ModelInstanceStateEnum.ANALYZING, ModelInstanceStateEnum.RUNNING, None),
        (ModelInstanceStateEnum.PENDING, ModelInstanceStateEnum.ANALYZING, 9),
    ],
)
async def test_conflicting_state_transitions_are_refused(
    lock, monkeypatch, initial_state, current_state, current_worker_id
):
    expected = lock.instance.model_copy(deep=True, update={"state": initial_state})
    current = expected.model_copy(
        deep=True,
        update={"state": current_state, "worker_id": current_worker_id},
    )
    monkeypatch.setattr(
        scheduler.ModelInstance,
        "all_by_field",
        AsyncMock(side_effect=[[expected], [current]]),
    )
    candidate = SimpleNamespace(worker=lock.state.worker, subordinate_workers=[])

    assert (
        await scheduler._lock_scheduling_admission(
            lock.session, _model(), [expected], {expected.id: candidate}
        )
        is None
    )
    lock.session.rollback.assert_awaited()


@pytest.mark.asyncio
async def test_group_admission_allows_sibling_pending_to_analyzing(lock, monkeypatch):
    first = lock.instance.model_copy(
        deep=True, update={"state": ModelInstanceStateEnum.ANALYZING}
    )
    second = new_model_instance(8, "decode", 1, state=ModelInstanceStateEnum.PENDING)
    second.pd_revision_id = 23
    second.group_id = "1-e1"
    first_current = first.model_copy(deep=True)
    second_current = second.model_copy(
        deep=True, update={"state": ModelInstanceStateEnum.ANALYZING}
    )
    monkeypatch.setattr(
        scheduler.ModelInstance,
        "all_by_field",
        AsyncMock(return_value=[first_current, second_current]),
    )
    worker2 = _worker([PD_EXECUTION_SCHEMA_VERSION])
    worker2.id = 4
    worker2.name = "w2"
    worker2.ip = "10.0.0.4"
    monkeypatch.setattr(
        scheduler.Worker,
        "all_by_ids",
        AsyncMock(return_value=[lock.state.worker, worker2]),
    )
    candidates = {
        first.id: SimpleNamespace(worker=lock.state.worker, subordinate_workers=[]),
        second.id: SimpleNamespace(worker=worker2, subordinate_workers=[]),
    }

    admission = await scheduler._lock_scheduling_admission(
        lock.session,
        _model(),
        [first, second],
        candidates,
        instances=[first, second],
    )

    assert admission == {first.id: first_current, second.id: second_current}
    lock.session.rollback.assert_not_awaited()


def _vram_worker(worker_id=3, vram_gib=288):
    return Worker(
        id=worker_id,
        name=f"b300-{worker_id}",
        ip=f"10.0.0.{worker_id}",
        ifname="eth0",
        cluster_id=1,
        state=WorkerStateEnum.READY,
        system_reserved=SystemReserved(ram=0, vram=0),
        status=WorkerStatus(
            memory=MemoryInfo(total=512 * 1024**3, is_unified_memory=False),
            gpu_devices=[
                GPUDeviceStatus(
                    index=0,
                    name="NVIDIA B300",
                    vendor="NVIDIA",
                    type="cuda",
                    memory=MemoryInfo(total=vram_gib * 1024**3),
                )
            ],
        ),
    )


@pytest.mark.asyncio
async def test_vram_capacity_verified_under_worker_lock(monkeypatch):
    worker = _vram_worker(worker_id=3, vram_gib=288)
    model = new_model(1, "pd", replicas=1, cluster_id=1, huggingface_repo_id="org/m")
    target = new_model_instance(7, "prefill", 1, state=ModelInstanceStateEnum.ANALYZING)
    target.cluster_id = 1
    competing = new_model_instance(
        99,
        "other",
        2,
        worker_id=3,
        state=ModelInstanceStateEnum.SCHEDULED,
        gpu_indexes=[0],
        computed_resource_claim=ComputedResourceClaim(vram={0: 150 * 1024**3}),
    )
    competing.gpu_type = "cuda"
    competing.cluster_id = 1
    candidate = SimpleNamespace(
        worker=worker,
        gpu_type="cuda",
        gpu_indexes=[0],
        overcommit=False,
        computed_resource_claim=ComputedResourceClaim(vram={0: 200 * 1024**3}),
        subordinate_workers=[],
    )

    events = []
    session = SimpleNamespace(rollback=AsyncMock())

    async def lock_workers(db, ids, *, for_update, refresh):
        events.append(("workers", sorted(ids)))
        return [worker]

    async def query_rows(statement):
        assert events[-1][0] == "workers"
        for dialect in (mysql.dialect(), postgresql.dialect()):
            sql = str(
                statement.compile(
                    dialect=dialect, compile_kwargs={"literal_binds": True}
                )
            )
            assert "FOR UPDATE" in sql and "worker_id IN (3)" in sql
        events.append("exec")
        return SimpleNamespace(all=lambda: [target, competing])

    session.exec = AsyncMock(side_effect=query_rows)
    monkeypatch.setattr(scheduler.Worker, "all_by_ids", lock_workers)
    monkeypatch.setattr(ModelInstance, "all_by_field", AsyncMock(return_value=[target]))

    reasons = []
    assert (
        await scheduler._lock_scheduling_admission(
            session,
            model,
            [target],
            {target.id: candidate},
            instances=[target, competing],
            reasons=reasons,
        )
        is None
    )
    session.rollback.assert_awaited_once()
    assert any("VRAM insufficient" in r for r in reasons)

    # Once the competing claim is deleted, admission passes under the same lock.
    competing.deleted_at = datetime.now(timezone.utc)
    reasons.clear()
    session.rollback.reset_mock()
    admission = await scheduler._lock_scheduling_admission(
        session,
        model,
        [target],
        {target.id: candidate},
        instances=[target, competing],
        reasons=reasons,
    )
    assert admission == {target.id: target}
    assert reasons == []
    session.rollback.assert_not_awaited()


@pytest.mark.asyncio
async def test_overcommit_candidate_skips_vram_capacity_rejection(monkeypatch):
    worker = _vram_worker(worker_id=3, vram_gib=288)
    model = new_model(1, "pd", replicas=1, cluster_id=1, huggingface_repo_id="org/m")
    target = new_model_instance(7, "prefill", 1, state=ModelInstanceStateEnum.PENDING)
    target.cluster_id = 1
    competing = new_model_instance(
        99,
        "other",
        2,
        worker_id=3,
        state=ModelInstanceStateEnum.SCHEDULED,
        gpu_indexes=[0],
        computed_resource_claim=ComputedResourceClaim(vram={0: 150 * 1024**3}),
    )
    competing.gpu_type = "cuda"
    competing.cluster_id = 1
    candidate = SimpleNamespace(
        worker=worker,
        gpu_type="cuda",
        gpu_indexes=[0],
        overcommit=True,
        computed_resource_claim=ComputedResourceClaim(vram={0: 200 * 1024**3}),
        subordinate_workers=[],
    )
    session = SimpleNamespace(rollback=AsyncMock())
    monkeypatch.setattr(
        scheduler.Worker, "all_by_ids", AsyncMock(return_value=[worker])
    )
    monkeypatch.setattr(ModelInstance, "all_by_field", AsyncMock(return_value=[target]))

    admission = await scheduler._lock_scheduling_admission(
        session,
        model,
        [target],
        {target.id: candidate},
        instances=[target, competing],
    )
    assert admission == {target.id: target}
    session.rollback.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "unified_memory,requested_gib,admitted",
    [(True, 20, False), (True, 8, True), (False, 20, True)],
)
async def test_vram_admission_counts_cache_reservations_on_unified_memory(
    monkeypatch, unified_memory, requested_gib, admitted
):
    from gpustack.schemas.cache_services import CacheServiceInstance

    gib = 1024**3
    worker = _vram_worker(worker_id=3, vram_gib=32)
    worker.status.memory = MemoryInfo(total=32 * gib, is_unified_memory=unified_memory)
    model = new_model(1, "m", replicas=1, cluster_id=1, huggingface_repo_id="org/m")
    target = new_model_instance(7, "m-0", 1, state=ModelInstanceStateEnum.PENDING)
    target.cluster_id = 1
    candidate = SimpleNamespace(
        worker=worker,
        gpu_type="cuda",
        gpu_indexes=[0],
        overcommit=False,
        computed_resource_claim=ComputedResourceClaim(vram={0: requested_gib * gib}),
        subordinate_workers=[],
    )
    # A cache service committed after candidate selection holds shared memory.
    cache = CacheServiceInstance(
        worker_id=3,
        cluster_id=1,
        cache_service_id=5,
        computed_resource_claim={"ram": 24 * gib},
    )
    read_cache = AsyncMock(return_value=[cache])
    monkeypatch.setattr(CacheServiceInstance, "all_by_fields", read_cache)
    monkeypatch.setattr(
        scheduler.Worker, "all_by_ids", AsyncMock(return_value=[worker])
    )
    monkeypatch.setattr(ModelInstance, "all_by_field", AsyncMock(return_value=[target]))
    session = SimpleNamespace(
        rollback=AsyncMock(),
        exec=AsyncMock(return_value=SimpleNamespace(all=lambda: [target])),
    )

    reasons = []
    admission = await scheduler._lock_scheduling_admission(
        session,
        model,
        [target],
        {target.id: candidate},
        instances=[target],
        reasons=reasons,
    )

    if admitted:
        assert admission == {target.id: target}
        session.rollback.assert_not_awaited()
    else:
        assert admission is None
        session.rollback.assert_awaited_once()
        assert any("gpu 0 VRAM insufficient" in r for r in reasons)
    if not unified_memory:
        # Cache RAM cannot limit discrete VRAM, so no reservation is read.
        read_cache.assert_not_awaited()
        return
    read_cache.assert_awaited_once()
    assert read_cache.await_args.args[1] == {"cluster_id": 1}
    (condition,) = read_cache.await_args.kwargs["extra_conditions"]
    assert "worker_id IN (3)" in str(
        condition.compile(
            dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True}
        )
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("requested_gib,admitted", [(16, False), (8, True)])
async def test_unified_memory_admission_counts_vram_of_every_gpu_type(
    monkeypatch, requested_gib, admitted
):
    from gpustack.schemas.cache_services import CacheServiceInstance

    gib = 1024**3
    worker = _vram_worker(worker_id=3)
    worker.status = WorkerStatus(
        memory=MemoryInfo(total=32 * gib, is_unified_memory=True),
        gpu_devices=[
            GPUDeviceStatus(
                index=index,
                name=type_,
                vendor=vendor,
                type=type_,
                memory=MemoryInfo(total=32 * gib),
            )
            for index, type_, vendor in [(0, "rocm", "AMD"), (1, "cuda", "NVIDIA")]
        ],
    )
    model = new_model(1, "m", replicas=1, cluster_id=1, huggingface_repo_id="org/m")
    target = new_model_instance(7, "m-0", 1, state=ModelInstanceStateEnum.PENDING)
    target.cluster_id = 1
    rocm = new_model_instance(
        99,
        "other",
        2,
        worker_id=3,
        state=ModelInstanceStateEnum.RUNNING,
        gpu_indexes=[0],
        computed_resource_claim=ComputedResourceClaim(vram={0: 20 * gib}),
    )
    rocm.gpu_type = "rocm"
    rocm.cluster_id = 1
    candidate = SimpleNamespace(
        worker=worker,
        gpu_type="cuda",
        gpu_indexes=[1],
        overcommit=False,
        computed_resource_claim=ComputedResourceClaim(vram={1: requested_gib * gib}),
        subordinate_workers=[],
    )
    cache = CacheServiceInstance(
        worker_id=3,
        cluster_id=1,
        cache_service_id=5,
        computed_resource_claim={"ram": 4 * gib},
    )
    monkeypatch.setattr(
        CacheServiceInstance, "all_by_fields", AsyncMock(return_value=[cache])
    )
    monkeypatch.setattr(
        scheduler.Worker, "all_by_ids", AsyncMock(return_value=[worker])
    )
    monkeypatch.setattr(ModelInstance, "all_by_field", AsyncMock(return_value=[target]))
    session = SimpleNamespace(
        rollback=AsyncMock(),
        exec=AsyncMock(return_value=SimpleNamespace(all=lambda: [target, rocm])),
    )

    reasons = []
    admission = await scheduler._lock_scheduling_admission(
        session,
        model,
        [target],
        {target.id: candidate},
        instances=[target],
        reasons=reasons,
    )

    # 32 GiB of shared memory less 20 GiB on the ROCm GPU and 4 GiB of cache
    # leaves 8 GiB for the CUDA GPU.
    if admitted:
        assert admission == {target.id: target}
        session.rollback.assert_not_awaited()
    else:
        assert admission is None
        session.rollback.assert_awaited_once()
        assert (
            f"gpu 1 VRAM insufficient (requested={requested_gib * gib}, "
            f"available={8 * gib})"
        ) in reasons[-1]


@pytest.mark.asyncio
async def test_try_schedule_group_logs_info_with_specific_field_diff(
    monkeypatch, caplog
):
    model = new_model(1, "pd", replicas=1, cluster_id=1, huggingface_repo_id="org/m")
    first = new_model_instance(1, "pd-p-1", 1, state=ModelInstanceStateEnum.ANALYZING)
    first.group_id = "g1"
    first.role = "prefill"
    second = new_model_instance(2, "pd-d-2", 1, state=ModelInstanceStateEnum.ANALYZING)
    second.group_id = "g1"
    second.role = "decode"
    current_second = second.model_copy(
        deep=True,
        update={"state": ModelInstanceStateEnum.SCHEDULED, "worker_id": 8},
    )

    worker1 = _worker([PD_EXECUTION_SCHEMA_VERSION])
    worker1.id = 7
    worker1.cluster_id = 1
    worker2 = _worker([PD_EXECUTION_SCHEMA_VERSION])
    worker2.id = 8
    worker2.cluster_id = 1
    candidates = {
        1: SimpleNamespace(worker=worker1, subordinate_workers=[]),
        2: SimpleNamespace(worker=worker2, subordinate_workers=[]),
    }

    session = MagicMock(commit=AsyncMock(), rollback=AsyncMock())
    monkeypatch.setattr(scheduler, "is_group_forming", lambda *a: True)
    monkeypatch.setattr(
        scheduler, "schedule_group", AsyncMock(return_value=(candidates, []))
    )
    monkeypatch.setattr(
        scheduler.Worker, "all_by_ids", AsyncMock(return_value=[worker1, worker2])
    )
    monkeypatch.setattr(
        ModelInstance,
        "all_by_field",
        AsyncMock(return_value=[first, current_second]),
    )
    sched = scheduler.Scheduler.__new__(scheduler.Scheduler)
    sched._config = SimpleNamespace()

    with caplog.at_level("INFO", logger=scheduler.__name__):
        assert (
            await sched._try_schedule_group(
                session, model, first, [worker1, worker2], [first, second]
            )
            is True
        )

    info_records = [r for r in caplog.records if r.levelname == "INFO"]
    assert info_records
    msg = info_records[-1].getMessage()
    assert "Group placement was fenced" in msg
    assert "pd-d-2" in msg
    assert "worker_id=None->8" in msg
    assert "state=" in msg


@pytest.mark.asyncio
async def test_end_read_transaction_commits_only_active_bool_tx():
    await group_schedule.end_read_transaction(None)
    mock_session = MagicMock(commit=AsyncMock())
    await group_schedule.end_read_transaction(mock_session)
    mock_session.commit.assert_not_awaited()

    inactive = SimpleNamespace(in_transaction=lambda: False, commit=AsyncMock())
    await group_schedule.end_read_transaction(inactive)
    inactive.commit.assert_not_awaited()

    active = SimpleNamespace(in_transaction=lambda: True, commit=AsyncMock())
    await group_schedule.end_read_transaction(active)
    active.commit.assert_awaited_once()


@pytest.mark.asyncio
async def test_enqueue_pending_instances_closes_session_before_evaluate(monkeypatch):
    events = []
    inst = new_model_instance(1, "m-0", 1, state=ModelInstanceStateEnum.PENDING)

    @asynccontextmanager
    async def fake_session_cm():
        events.append("enter")
        try:
            yield SimpleNamespace()
        finally:
            events.append("exit")

    async def fake_evaluate(row):
        assert "exit" in events
        events.append(f"evaluate:{row.id}")

    monkeypatch.setattr(scheduler, "async_session", fake_session_cm)
    monkeypatch.setattr(ModelInstance, "all", AsyncMock(return_value=[inst]))
    sched = scheduler.Scheduler.__new__(scheduler.Scheduler)
    sched._should_schedule = lambda row: True
    sched._evaluate = fake_evaluate

    await sched._enqueue_pending_instances()
    assert events == ["enter", "exit", "evaluate:1"]


@pytest.mark.asyncio
async def test_evaluate_and_schedule_group_end_read_tx_before_io(monkeypatch):
    events = []

    class TrackingSession:
        def __init__(self):
            self._in_tx = True

        def in_transaction(self):
            return self._in_tx

        async def commit(self):
            events.append("commit")
            self._in_tx = False

    session = TrackingSession()
    model = new_model(
        1,
        "pd",
        cluster_id=1,
        huggingface_repo_id="org/pd",
        disaggregation=DisaggregationSpec(mode=PDModeEnum.VLLM_NIXL),
        roles=[
            RoleSpec(name="prefill", replicas=1),
            RoleSpec(name="decode", replicas=1),
        ],
    )
    now = datetime.now(timezone.utc)
    inst = new_model_instance(1, "pd-p-1", 1, state=ModelInstanceStateEnum.PENDING)
    inst.role = "prefill"
    inst.group_id = "g1"
    inst.created_at = now
    inst.updated_at = now

    @asynccontextmanager
    async def fake_session_cm():
        yield session

    async def fake_prioritize(*a, **kw):
        session._in_tx = True
        return []

    monkeypatch.setattr(scheduler, "async_session", fake_session_cm)
    monkeypatch.setattr(ModelInstance, "one_by_id", AsyncMock(return_value=inst))
    monkeypatch.setattr(Model, "one_by_id", AsyncMock(return_value=model))
    monkeypatch.setattr(
        scheduler,
        "ModelInstanceService",
        lambda _s: SimpleNamespace(update=AsyncMock()),
    )
    monkeypatch.setattr(
        scheduler, "load_model_backend_families", AsyncMock(return_value={})
    )
    monkeypatch.setattr(scheduler.Worker, "all", AsyncMock(return_value=[]))
    monkeypatch.setattr(
        scheduler, "prioritize_workers_with_model_files", fake_prioritize
    )
    monkeypatch.setattr(scheduler, "is_gguf_model", lambda _m: False)

    async def fake_eval(*a, **kw):
        assert not session.in_transaction()
        events.append("eval_pretrained")
        return False

    monkeypatch.setattr(scheduler, "evaluate_pretrained_config", fake_eval)
    monkeypatch.setattr(scheduler, "_record_pd_connector_variant", lambda *a: False)
    monkeypatch.setattr(
        scheduler, "_claim_forming_group_siblings", AsyncMock(return_value=False)
    )

    sched = scheduler.Scheduler.__new__(scheduler.Scheduler)
    sched._config = SimpleNamespace()
    sched._queue = SimpleNamespace(put=AsyncMock())

    await sched._evaluate_instance(inst)
    assert events == ["commit", "eval_pretrained"]

    # Also verify schedule_group ends its read transaction before port snapshots / solve.
    events.clear()
    session._in_tx = True

    async def fake_ready(_s, _m):
        assert session.in_transaction()
        events.append("ready_worker_ids")
        return set()

    async def fake_ports(*a, **kw):
        assert not session.in_transaction()
        events.append("port_snapshots")
        return {}

    async def fake_solve(*a, **kw):
        assert not session.in_transaction()
        events.append("solve_group")
        return SimpleNamespace(reason="none")

    with (
        patch.object(group_schedule.Cluster, "one_by_id", AsyncMock(return_value=None)),
        patch.object(group_schedule, "cache_instances_in", AsyncMock(return_value=[])),
        patch.object(group_schedule, "ready_worker_ids", fake_ready),
        patch.object(group_schedule, "worker_port_snapshots", fake_ports),
        patch.object(group_schedule, "solve_group_placement", fake_solve),
    ):
        await group_schedule.schedule_group(
            session,
            SimpleNamespace(),
            model,
            [],
            [],
            [inst],
        )
    assert events == ["ready_worker_ids", "commit", "port_snapshots", "solve_group"]


@pytest.mark.asyncio
async def test_lock_scheduling_rows_matches_subordinate_vram_owners_in_sqlite():
    from sqlalchemy.dialects import sqlite
    from sqlalchemy.ext.asyncio import create_async_engine
    from sqlmodel import SQLModel
    from sqlmodel.ext.asyncio.session import AsyncSession
    from gpustack.schemas.models import (
        DistributedServers,
        ModelInstanceSubordinateWorker,
    )

    model = new_model(1, "pd", replicas=1, cluster_id=1, huggingface_repo_id="org/m")
    target = new_model_instance(7, "prefill", 1, state=ModelInstanceStateEnum.ANALYZING)
    target.cluster_id = 1
    target.source = SourceEnum.HUGGING_FACE
    target.huggingface_repo_id = "org/m"
    sub_owner = new_model_instance(
        99,
        "other-sub",
        2,
        worker_id=1,
        state=ModelInstanceStateEnum.RUNNING,
        gpu_indexes=[0],
        computed_resource_claim=ComputedResourceClaim(vram={0: 50 * 1024**3}),
    )
    sub_owner.cluster_id = 1
    sub_owner.source = SourceEnum.HUGGING_FACE
    sub_owner.huggingface_repo_id = "org/other"
    sub_owner.distributed_servers = DistributedServers(
        subordinate_workers=[
            ModelInstanceSubordinateWorker(
                worker_id=3,
                gpu_indexes=[0],
                computed_resource_claim=ComputedResourceClaim(vram={0: 150 * 1024**3}),
            )
        ]
    )
    workerless_sub_owner = new_model_instance(
        101,
        "other-workerless-sub",
        4,
        worker_id=None,
        state=ModelInstanceStateEnum.PENDING,
    )
    workerless_sub_owner.cluster_id = 1
    workerless_sub_owner.source = SourceEnum.HUGGING_FACE
    workerless_sub_owner.huggingface_repo_id = "org/retry"
    workerless_sub_owner.distributed_servers = DistributedServers(
        subordinate_workers=[
            ModelInstanceSubordinateWorker(
                worker_id=3,
                gpu_indexes=[1],
                computed_resource_claim=ComputedResourceClaim(vram={1: 150 * 1024**3}),
            )
        ]
    )
    unrelated = new_model_instance(
        100,
        "other-unrelated",
        3,
        worker_id=1,
        state=ModelInstanceStateEnum.RUNNING,
        gpu_indexes=[0],
        computed_resource_claim=ComputedResourceClaim(vram={0: 50 * 1024**3}),
    )
    unrelated.cluster_id = 1
    unrelated.source = SourceEnum.HUGGING_FACE
    unrelated.huggingface_repo_id = "org/unrelated"
    unrelated.distributed_servers = DistributedServers(
        subordinate_workers=[
            ModelInstanceSubordinateWorker(
                worker_id=39,
                gpu_indexes=[0],
                computed_resource_claim=ComputedResourceClaim(vram={0: 150 * 1024**3}),
            )
        ]
    )

    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)

    captured_sql = []
    async with AsyncSession(engine, expire_on_commit=False) as db_session:
        db_session.add_all([target, sub_owner, workerless_sub_owner, unrelated])
        await db_session.commit()

        real_exec = db_session.exec

        async def spying_exec(statement):
            for dialect in (mysql.dialect(), postgresql.dialect(), sqlite.dialect()):
                sql = str(
                    statement.compile(
                        dialect=dialect, compile_kwargs={"literal_binds": True}
                    )
                )
                if dialect.name in ("mysql", "postgresql"):
                    assert "FOR UPDATE" in sql
                assert "subordinate_workers" in sql
                captured_sql.append((dialect.name, sql))
            return await real_exec(statement)

        db_session.exec = spying_exec
        rows = await scheduler._lock_scheduling_rows(db_session, model, set(), {3})

    await engine.dispose()
    assert {r.id for r in rows} == {7, 99, 101}
    assert {name for name, _ in captured_sql} == {"mysql", "postgresql", "sqlite"}

    worker3 = Worker(
        id=3,
        name="b300-3",
        ip="10.0.0.3",
        ifname="eth0",
        cluster_id=1,
        state=WorkerStateEnum.READY,
        system_reserved=SystemReserved(ram=0, vram=0),
        status=WorkerStatus(
            memory=MemoryInfo(total=512 * 1024**3, is_unified_memory=False),
            gpu_devices=[
                GPUDeviceStatus(
                    index=idx,
                    name="NVIDIA B300",
                    vendor="NVIDIA",
                    type="cuda",
                    memory=MemoryInfo(total=200 * 1024**3),
                )
                for idx in (0, 1)
            ],
        ),
    )
    reasons = []
    assert not scheduler._vram_reservations_fit(
        {3: worker3},
        {3: {"cuda": {1: 100 * 1024**3}}},
        rows,
        {},
        reasons=reasons,
    )
    assert any("gpu 1 VRAM insufficient" in r for r in reasons)


@pytest.mark.asyncio
async def test_vram_admission_locks_and_rejects_subordinate_owner_without_extra_snapshot(
    monkeypatch,
):
    from gpustack.schemas.models import (
        DistributedServers,
        ModelInstanceSubordinateWorker,
    )

    worker = _vram_worker(worker_id=3, vram_gib=288)
    model = new_model(1, "pd", replicas=1, cluster_id=1, huggingface_repo_id="org/m")
    target = new_model_instance(7, "prefill", 1, state=ModelInstanceStateEnum.ANALYZING)
    target.cluster_id = 1
    competing_sub = new_model_instance(
        99,
        "other",
        2,
        worker_id=1,
        state=ModelInstanceStateEnum.SCHEDULED,
        gpu_indexes=[0],
        computed_resource_claim=ComputedResourceClaim(vram={0: 100 * 1024**3}),
    )
    competing_sub.cluster_id = 1
    competing_sub.distributed_servers = DistributedServers(
        subordinate_workers=[
            ModelInstanceSubordinateWorker(
                worker_id=3,
                gpu_type="cuda",
                gpu_indexes=[0],
                computed_resource_claim=ComputedResourceClaim(vram={0: 150 * 1024**3}),
            )
        ]
    )
    candidate = SimpleNamespace(
        worker=worker,
        gpu_type="cuda",
        gpu_indexes=[0],
        overcommit=False,
        computed_resource_claim=ComputedResourceClaim(vram={0: 200 * 1024**3}),
        subordinate_workers=[],
    )

    session = SimpleNamespace(
        rollback=AsyncMock(),
        exec=AsyncMock(
            return_value=SimpleNamespace(all=lambda: [target, competing_sub])
        ),
    )
    monkeypatch.setattr(
        scheduler.Worker, "all_by_ids", AsyncMock(return_value=[worker])
    )
    monkeypatch.setattr(ModelInstance, "all_by_field", AsyncMock(return_value=[target]))

    reasons = []
    # instances=None exercises the single-instance admission path without a pre-solve snapshot.
    assert (
        await scheduler._lock_scheduling_admission(
            session,
            model,
            [target],
            {target.id: candidate},
            instances=None,
            reasons=reasons,
        )
        is None
    )
    session.rollback.assert_awaited_once()
    assert any("VRAM insufficient" in r for r in reasons)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "release_read_tx,hold_tx,expected_released,expected_commits",
    [
        (None, False, True, 2),
        (True, False, True, 2),
        (False, False, False, 0),
        (True, True, False, 0),
    ],
)
async def test_find_candidate_releases_read_tx_by_default_and_honors_suppression(
    monkeypatch, release_read_tx, hold_tx, expected_released, expected_commits
):
    from contextlib import nullcontext
    from gpustack.policies.resource_view import ResourceView

    class TrackingSession:
        def __init__(self):
            self._in_tx = True
            self.commits = 0

        def in_transaction(self):
            return self._in_tx

        async def commit(self):
            self.commits += 1
            self._in_tx = False

    tx_events = []

    class TrackingFilterChain:
        def __init__(self, _filters):
            pass

        async def filter(self, workers):
            tx_events.append(("filter", session.in_transaction()))
            # Simulate an intermediate read before the second end_read_transaction site.
            session._in_tx = True
            return workers, []

    class DummyScoreChain:
        def __init__(self, _scorers):
            pass

        async def score(self, candidates):
            tx_events.append(("score", session.in_transaction()))
            return candidates

    session = TrackingSession()
    model = new_model(1, "m", replicas=1, huggingface_repo_id="org/m")
    worker = SimpleNamespace(
        id=1, name="w1", cluster_id=None, status=SimpleNamespace(kernel=None)
    )
    monkeypatch.setattr(scheduler, "WorkerFilterChain", TrackingFilterChain)
    monkeypatch.setattr(
        scheduler,
        "build_candidate_selector",
        lambda *a, **kw: SimpleNamespace(
            select_candidates=AsyncMock(return_value=[]),
            get_messages=lambda: [],
        ),
    )
    monkeypatch.setattr(scheduler, "CandidateScoreChain", DummyScoreChain)
    monkeypatch.setattr(scheduler, "pick_highest_score_candidate", lambda _c: None)
    monkeypatch.setattr(
        scheduler,
        "get_draft_model_source",
        AsyncMock(return_value=None),
    )

    kwargs = {}
    if release_read_tx is not None:
        kwargs["release_read_tx"] = release_read_tx
    scope = group_schedule.hold_read_transaction() if hold_tx else nullcontext()
    with scope:
        await scheduler.find_candidate(
            session,
            SimpleNamespace(cache_dir=None),
            model,
            [worker],
            [],
            resource_view=ResourceView([]),
            backend_families={},
            **kwargs,
        )

    assert tx_events == [
        ("filter", not expected_released),
        ("score", not expected_released),
    ]
    assert session.commits == expected_commits


@pytest.mark.asyncio
@pytest.mark.parametrize("spec_count", [1, 2])
async def test_evaluate_models_holds_shared_session_tx_only_for_concurrent_batch(
    monkeypatch, spec_count
):
    from gpustack.scheduler import evaluator
    from gpustack.schemas.model_evaluations import ModelSpec

    class TrackingSession:
        def __init__(self):
            self._in_tx = True
            self.commits = 0

        def in_transaction(self):
            return self._in_tx

        async def commit(self):
            self.commits += 1
            self._in_tx = False

    session = TrackingSession()
    specs = [
        ModelSpec(
            name=f"m-{i}",
            source="huggingface",
            huggingface_repo_id=f"org/m-{i}",
        )
        for i in range(spec_count)
    ]

    monkeypatch.setattr(evaluator.Worker, "all_by_fields", AsyncMock(return_value=[]))
    monkeypatch.setattr(
        evaluator.ModelInstance, "all_by_fields", AsyncMock(return_value=[])
    )
    monkeypatch.setattr(
        evaluator.scheduler,
        "resolve_scheduling_backend_families",
        AsyncMock(return_value={}),
    )
    monkeypatch.setattr(
        evaluator.scheduler,
        "prioritize_workers_with_model_files",
        AsyncMock(return_value=[]),
    )

    nested_commits = []

    async def fake_eval(*_a, **_kw):
        assert session.commits == (1 if spec_count == 1 else 0)
        nested_session = SimpleNamespace(
            in_transaction=lambda: True,
            commit=AsyncMock(),
        )
        await group_schedule.end_read_transaction(nested_session)
        nested_commits.append(nested_session.commit.await_count)
        return "ok"

    monkeypatch.setattr(evaluator, "evaluate_model_with_cache", fake_eval)

    results = await evaluator.evaluate_models(
        config=SimpleNamespace(cache_dir=None),
        session=session,
        model_specs=specs,
    )

    assert results == ["ok"] * spec_count
    assert session.commits == (1 if spec_count == 1 else 0)
    assert nested_commits == ([1] if spec_count == 1 else [0, 0])


@pytest.mark.asyncio
async def test_bound_non_router_retry_stays_eligible_after_vram_conflict(monkeypatch):
    def _gpu_worker(worker_id, total_gib):
        return Worker(
            id=worker_id,
            name=f"worker-{worker_id}",
            ip=f"10.0.0.{worker_id}",
            ifname="eth0",
            cluster_id=1,
            state=WorkerStateEnum.READY,
            system_principal_id=worker_id,
            system_reserved=SystemReserved(ram=0, vram=0),
            status=WorkerStatus(
                memory=MemoryInfo(total=256 * 1024**3, is_unified_memory=False),
                gpu_devices=[
                    GPUDeviceStatus(
                        index=0,
                        name="GPU",
                        type="cuda",
                        vendor="NVIDIA",
                        memory=MemoryInfo(total=total_gib * 1024**3),
                    )
                ],
            ),
        )

    w1 = _gpu_worker(1, 80)
    w2 = _gpu_worker(2, 80)
    now = datetime.now(timezone.utc)
    claim = ComputedResourceClaim(vram={0: 60 * 1024**3})
    target = new_model_instance(
        7,
        "pd-prefill-1",
        1,
        worker_id=1,
        state=ModelInstanceStateEnum.SCHEDULED,
        gpu_indexes=[0],
        computed_resource_claim=claim,
    )
    target.cluster_id = 1
    target.role = "prefill"
    target.group_id = "g1"
    target.created_at = now - timedelta(minutes=10)
    target.updated_at = now - timedelta(minutes=5)
    model = new_model(
        1,
        "pd",
        cluster_id=1,
        replicas=1,
        huggingface_repo_id="org/pd",
        system_principal_id=1,
    )

    competitor = None
    sessions = []

    class Session:
        def __init__(self):
            self._in_tx = True
            self.rollbacks = 0
            self.commits = 0
            sessions.append(self)

        def in_transaction(self):
            return self._in_tx

        async def rollback(self):
            self.rollbacks += 1
            self._in_tx = False

        async def commit(self):
            self.commits += 1
            self._in_tx = False

    @asynccontextmanager
    async def fake_session_cm():
        yield Session()

    updates = []

    async def fake_update(row):
        updates.append((row.id, row.worker_id, row.state))

    async def fake_one_by_id(_session, row_id, **_kw):
        return target if row_id == target.id else None

    async def fake_all_instances(_session, **_kw):
        return [target, competitor] if competitor is not None else [target]

    async def fake_all_by_field(_session, _field, model_id, **_kw):
        return [target] if model_id == model.id else []

    async def fake_lock_rows(_session, _model, _cpu_ids, vram_ids):
        rows = [target]
        if competitor is not None and competitor.worker_id in vram_ids:
            rows.append(competitor)
        return rows

    proposed_worker = [w1]

    async def fake_find_candidate(*_a, **_kw):
        chosen = proposed_worker[0]
        return (
            SimpleNamespace(
                worker=chosen,
                gpu_type="cuda",
                gpu_indexes=[0],
                gpu_addresses=None,
                computed_resource_claim=claim,
                subordinate_workers=None,
            ),
            [],
        )

    monkeypatch.setattr(scheduler, "async_session", fake_session_cm)
    monkeypatch.setattr(scheduler.Worker, "all", AsyncMock(return_value=[w1, w2]))
    monkeypatch.setattr(
        scheduler.Worker,
        "all_by_ids",
        AsyncMock(
            side_effect=lambda _s, ids, **_kw: [w for w in (w1, w2) if w.id in ids]
        ),
    )
    monkeypatch.setattr(scheduler.Model, "one_by_id", AsyncMock(return_value=model))
    monkeypatch.setattr(scheduler.ModelInstance, "one_by_id", fake_one_by_id)
    monkeypatch.setattr(scheduler.ModelInstance, "all", fake_all_instances)
    monkeypatch.setattr(scheduler.ModelInstance, "all_by_field", fake_all_by_field)
    monkeypatch.setattr(scheduler, "_lock_scheduling_rows", fake_lock_rows)
    monkeypatch.setattr(
        scheduler, "load_model_backend_families", AsyncMock(return_value={})
    )
    monkeypatch.setattr(
        scheduler, "resolve_scheduling_backend_families", AsyncMock(return_value={})
    )
    monkeypatch.setattr(
        scheduler,
        "prioritize_workers_with_model_files",
        AsyncMock(return_value=[w1, w2]),
    )
    monkeypatch.setattr(scheduler, "is_gguf_model", lambda _m: False)
    monkeypatch.setattr(
        scheduler, "evaluate_pretrained_config", AsyncMock(return_value=False)
    )
    monkeypatch.setattr(scheduler, "_record_pd_connector_variant", lambda *a: False)
    monkeypatch.setattr(scheduler, "find_candidate", fake_find_candidate)
    monkeypatch.setattr(
        scheduler,
        "ModelInstanceService",
        lambda _s: SimpleNamespace(update=fake_update),
    )

    sched = scheduler.Scheduler.__new__(scheduler.Scheduler)
    sched._config = SimpleNamespace(cache_dir=None)
    sched._queue = scheduler.AsyncUniqueQueue()

    # Step 1: evaluate the timed-out bound non-Router retry.
    await sched._evaluate_instance(target)
    assert target.state == ModelInstanceStateEnum.SCHEDULED
    assert target.worker_id == 1
    assert updates == []
    assert sched._should_schedule(target)

    # Step 2: a competing reservation claims w1's GPU before admission locks it.
    competitor = new_model_instance(
        99,
        "competing",
        2,
        worker_id=1,
        state=ModelInstanceStateEnum.SCHEDULED,
        gpu_indexes=[0],
        computed_resource_claim=ComputedResourceClaim(vram={0: 50 * 1024**3}),
    )
    competitor.cluster_id = 1
    queued = await sched._queue.get()
    await sched._schedule_one(queued)

    assert sessions[-1].rollbacks == 1
    assert updates == []
    assert target.state == ModelInstanceStateEnum.SCHEDULED
    assert target.worker_id == 1
    assert sched._should_schedule(target)

    # Step 3: periodic scan picks it back up and moves it to w2 once proposed.
    proposed_worker[0] = w2
    await sched._evaluate_instance(target)
    await sched._schedule_one(await sched._queue.get())
    assert target.state == ModelInstanceStateEnum.SCHEDULED
    assert target.worker_id == 2
    assert updates == [(target.id, 2, ModelInstanceStateEnum.SCHEDULED)]


@pytest.mark.asyncio
@pytest.mark.parametrize("hold_tx", [False, True])
async def test_evaluate_group_ends_read_transaction_before_port_snapshots_and_solve(
    monkeypatch, hold_tx
):
    from contextlib import nullcontext
    from gpustack.scheduler import evaluator
    from gpustack.schemas.model_evaluations import ModelSpec

    class TrackingSession:
        def __init__(self):
            self._in_tx = False
            self.commits = 0

        def in_transaction(self):
            return self._in_tx

        async def commit(self):
            self.commits += 1
            self._in_tx = False

    session = TrackingSession()
    tx_events = []

    async def fake_cluster(_s, _cid):
        session._in_tx = True
        return None

    async def fake_cache_instances(_s, _cid, **_kw):
        session._in_tx = True
        return []

    async def fake_port_snapshots(*_a, **_kw):
        tx_events.append(("ports", session.in_transaction()))
        return {}

    async def fake_solve(*_a, **_kw):
        tx_events.append(("solve", session.in_transaction()))
        return SimpleNamespace(reason="no room", role=None)

    monkeypatch.setattr(evaluator.Cluster, "one_by_id", fake_cluster)
    monkeypatch.setattr(evaluator, "cache_instances_in", fake_cache_instances)
    monkeypatch.setattr(
        evaluator,
        "role_demands",
        lambda _m: [{"role": "prefill", "replicas": 1, "weight": 1}],
    )
    monkeypatch.setattr(evaluator, "attendant_demands", lambda _m: [])
    monkeypatch.setattr(
        evaluator,
        "GroupCapacity",
        lambda *a, **kw: SimpleNamespace(notes_for=lambda _r: []),
    )
    monkeypatch.setattr(
        evaluator.port_budget, "worker_port_snapshots", fake_port_snapshots
    )
    monkeypatch.setattr(evaluator, "solve_group_placement", fake_solve)
    monkeypatch.setattr(evaluator, "_role_asks", AsyncMock(return_value=[]))

    spec = ModelSpec(
        name="pd",
        source="huggingface",
        huggingface_repo_id="org/pd",
        roles=[
            RoleSpec(name="prefill", replicas=1),
            RoleSpec(name="decode", replicas=1),
        ],
    )
    worker = SimpleNamespace(id=1, name="w1", cluster_id=1)

    scope = group_schedule.hold_read_transaction() if hold_tx else nullcontext()
    with scope:
        await evaluator.evaluate_group(
            config=SimpleNamespace(cache_dir=None),
            session=session,
            model=spec,
            workers=[worker],
            model_instances=[],
            cluster_id=1,
            check_ports=True,
            backend_families={},
            families_by_owner={},
        )

    assert tx_events == [("ports", hold_tx), ("solve", hold_tx)]
    assert session.commits == (0 if hold_tx else 1)

    # Pre-placement metadata evaluation must also end any active read transaction first.
    pre_tx_events = []

    async def fake_input(s, *_a, **_kw):
        s._in_tx = True
        pre_tx_events.append(("input", s.in_transaction()))
        return True, []

    async def fake_metadata(_cfg, _m, _w, **_kw):
        pre_tx_events.append(("metadata", session.in_transaction()))
        return False, ["stop"]

    monkeypatch.setattr(evaluator, "evaluate_model_input", fake_input)
    monkeypatch.setattr(evaluator, "evaluate_model_metadata", fake_metadata)
    session._in_tx = False
    session.commits = 0
    scope2 = group_schedule.hold_read_transaction() if hold_tx else nullcontext()
    with scope2:
        await evaluator._run_pre_placement_evaluations(
            config=SimpleNamespace(cache_dir=None),
            session=session,
            model=spec,
            workers=[worker],
            cluster_id=1,
            cache_services={},
            backend_families={},
            runner_overrides=None,
            private_worker_ids=frozenset(),
            result=SimpleNamespace(compatible=True, compatibility_messages=[]),
        )
    assert pre_tx_events == [("input", True), ("metadata", hold_tx)]
    assert session.commits == (0 if hold_tx else 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["gpu_indexes_changed", "fresh_timestamp_same_worker"])
async def test_duplicate_bound_retry_skipped_after_same_worker_commit(
    monkeypatch, case
):
    now = datetime.now(timezone.utc)
    claim = ComputedResourceClaim(vram={0: 60 * 1024**3})
    queued = new_model_instance(
        7,
        "pd-prefill-1",
        1,
        worker_id=1,
        state=ModelInstanceStateEnum.SCHEDULED,
        gpu_indexes=[0],
        computed_resource_claim=claim,
    )
    queued.created_at = now - timedelta(minutes=10)
    queued.updated_at = now - timedelta(minutes=5)

    current = queued.model_copy(deep=True)
    if case == "gpu_indexes_changed":
        current.gpu_indexes = [1]
        current.updated_at = now
    else:
        current.updated_at = now

    @asynccontextmanager
    async def fake_session_cm():
        yield SimpleNamespace(in_transaction=lambda: False, commit=AsyncMock())

    find = AsyncMock()
    update = AsyncMock()
    monkeypatch.setattr(scheduler, "async_session", fake_session_cm)
    monkeypatch.setattr(
        scheduler.Worker, "all", AsyncMock(return_value=[SimpleNamespace(id=1)])
    )
    monkeypatch.setattr(
        scheduler.Model,
        "one_by_id",
        AsyncMock(return_value=new_model(1, "pd", huggingface_repo_id="org/pd")),
    )
    monkeypatch.setattr(
        scheduler.ModelInstance, "one_by_id", AsyncMock(return_value=current)
    )
    monkeypatch.setattr(scheduler, "find_candidate", find)
    monkeypatch.setattr(
        scheduler,
        "ModelInstanceService",
        lambda _s: SimpleNamespace(update=update),
    )

    sched = scheduler.Scheduler.__new__(scheduler.Scheduler)
    sched._config = SimpleNamespace(cache_dir=None)
    await sched._schedule_one(queued)

    find.assert_not_awaited()
    update.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "requested_ram_gib,admitted",
    [(16, True), (40, False)],
)
async def test_ram_capacity_verified_under_worker_lock(
    monkeypatch, requested_ram_gib, admitted
):
    """A worker's free RAM can shrink between selection and admission; the
    locked recheck must see the competing claim."""
    gib = 1024**3
    worker = _vram_worker(worker_id=3)
    worker.status.memory = MemoryInfo(total=64 * gib, is_unified_memory=False)
    model = new_model(1, "pd", replicas=1, cluster_id=1, huggingface_repo_id="org/m")
    target = new_model_instance(7, "prefill", 1, state=ModelInstanceStateEnum.ANALYZING)
    target.cluster_id = 1
    competing = new_model_instance(
        99,
        "other",
        2,
        worker_id=3,
        state=ModelInstanceStateEnum.SCHEDULED,
        gpu_indexes=[0],
        computed_resource_claim=ComputedResourceClaim(vram={0: 10 * gib}, ram=32 * gib),
    )
    competing.gpu_type = "cuda"
    competing.cluster_id = 1
    candidate = SimpleNamespace(
        worker=worker,
        gpu_type="cuda",
        gpu_indexes=[0],
        overcommit=False,
        computed_resource_claim=ComputedResourceClaim(
            vram={0: 10 * gib}, ram=requested_ram_gib * gib
        ),
        subordinate_workers=[],
    )

    async def query_rows(statement):
        for dialect in (mysql.dialect(), postgresql.dialect()):
            sql = str(
                statement.compile(
                    dialect=dialect, compile_kwargs={"literal_binds": True}
                )
            )
            assert "FOR UPDATE" in sql and "worker_id IN (3)" in sql
        return SimpleNamespace(all=lambda: [target, competing])

    session = SimpleNamespace(
        rollback=AsyncMock(),
        exec=AsyncMock(side_effect=query_rows),
    )
    from gpustack.schemas.cache_services import CacheServiceInstance

    monkeypatch.setattr(
        CacheServiceInstance, "all_by_fields", AsyncMock(return_value=[])
    )
    monkeypatch.setattr(
        scheduler.Worker, "all_by_ids", AsyncMock(return_value=[worker])
    )
    monkeypatch.setattr(ModelInstance, "all_by_field", AsyncMock(return_value=[target]))

    reasons = []
    admission = await scheduler._lock_scheduling_admission(
        session,
        model,
        [target],
        {target.id: candidate},
        instances=[target, competing],
        reasons=reasons,
    )

    if admitted:
        assert admission == {target.id: target}
        session.rollback.assert_not_awaited()
    else:
        assert admission is None
        session.rollback.assert_awaited_once()
        assert any("RAM insufficient" in r for r in reasons)


@pytest.mark.asyncio
async def test_overcommit_candidate_skips_ram_capacity_rejection(monkeypatch):
    gib = 1024**3
    worker = _vram_worker(worker_id=3)
    worker.status.memory = MemoryInfo(total=64 * gib, is_unified_memory=False)
    model = new_model(1, "pd", replicas=1, cluster_id=1, huggingface_repo_id="org/m")
    target = new_model_instance(7, "prefill", 1, state=ModelInstanceStateEnum.PENDING)
    target.cluster_id = 1
    candidate = SimpleNamespace(
        worker=worker,
        gpu_type="cuda",
        gpu_indexes=[0],
        overcommit=True,
        computed_resource_claim=ComputedResourceClaim(
            vram={0: 10 * gib}, ram=1024 * gib
        ),
        subordinate_workers=[],
    )
    session = SimpleNamespace(
        rollback=AsyncMock(),
        exec=AsyncMock(return_value=SimpleNamespace(all=lambda: [target])),
    )
    from gpustack.schemas.cache_services import CacheServiceInstance

    monkeypatch.setattr(
        CacheServiceInstance, "all_by_fields", AsyncMock(return_value=[])
    )
    monkeypatch.setattr(
        scheduler.Worker, "all_by_ids", AsyncMock(return_value=[worker])
    )
    monkeypatch.setattr(ModelInstance, "all_by_field", AsyncMock(return_value=[target]))

    admission = await scheduler._lock_scheduling_admission(
        session,
        model,
        [target],
        {target.id: candidate},
        instances=[target],
    )

    assert admission == {target.id: target}
    session.rollback.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "requested_vram_gib,requested_ram_gib,admitted",
    [(8, 4, True), (12, 8, True), (16, 4, False)],
)
async def test_unified_memory_admission_counts_vram_and_ram_together(
    monkeypatch, requested_vram_gib, requested_ram_gib, admitted
):
    """On a unified-memory Worker the per-GPU VRAM check and the RAM check
    share one pool of 32 GiB: 2 x 16 GiB of VRAM fits on its own, 4 GiB of RAM
    fits on its own, but together they exceed the pool."""
    gib = 1024**3
    worker = _vram_worker(worker_id=3)
    worker.status = WorkerStatus(
        memory=MemoryInfo(total=32 * gib, is_unified_memory=True),
        gpu_devices=[
            GPUDeviceStatus(
                index=index,
                name="UMA",
                vendor="NVIDIA",
                type="cuda",
                memory=MemoryInfo(total=32 * gib),
            )
            for index in (0, 1)
        ],
    )
    model = new_model(1, "m", replicas=1, cluster_id=1, huggingface_repo_id="org/m")
    target = new_model_instance(7, "m-0", 1, state=ModelInstanceStateEnum.PENDING)
    target.cluster_id = 1
    candidate = SimpleNamespace(
        worker=worker,
        gpu_type="cuda",
        gpu_indexes=[0, 1],
        overcommit=False,
        computed_resource_claim=ComputedResourceClaim(
            vram={0: requested_vram_gib * gib, 1: requested_vram_gib * gib},
            ram=requested_ram_gib * gib,
        ),
        subordinate_workers=[],
    )
    session = SimpleNamespace(
        rollback=AsyncMock(),
        exec=AsyncMock(return_value=SimpleNamespace(all=lambda: [target])),
    )
    from gpustack.schemas.cache_services import CacheServiceInstance

    monkeypatch.setattr(
        CacheServiceInstance, "all_by_fields", AsyncMock(return_value=[])
    )
    monkeypatch.setattr(
        scheduler.Worker, "all_by_ids", AsyncMock(return_value=[worker])
    )
    monkeypatch.setattr(ModelInstance, "all_by_field", AsyncMock(return_value=[target]))

    reasons = []
    admission = await scheduler._lock_scheduling_admission(
        session,
        model,
        [target],
        {target.id: candidate},
        instances=[target],
        reasons=reasons,
    )

    if admitted:
        assert admission == {target.id: target}
        session.rollback.assert_not_awaited()
    else:
        assert admission is None
        session.rollback.assert_awaited_once()
        assert any("shared memory insufficient" in r for r in reasons)
