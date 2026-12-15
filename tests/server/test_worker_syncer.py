from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gpustack import envs
from gpustack.schemas.workers import Worker, WorkerStateEnum
from gpustack.server.services import WorkerService
from gpustack.server.worker_syncer import WorkerSyncer


def _make_worker(
    worker_id: int,
    *,
    state: WorkerStateEnum = WorkerStateEnum.READY,
    unreachable: bool = False,
    heartbeat_time=None,
    created_at=None,
) -> Worker:
    now = datetime.now(timezone.utc)
    return Worker(
        id=worker_id,
        name=f"worker-{worker_id}",
        hostname=f"host-{worker_id}",
        ip=f"10.0.0.{worker_id % 250 + 1}",
        ifname="eth0",
        port=10150,
        worker_uuid=f"uuid-{worker_id}",
        cluster_id=1,
        state=state,
        unreachable=unreachable,
        heartbeat_time=heartbeat_time,
        created_at=created_at if created_at is not None else now - timedelta(minutes=5),
    )


def _session_cm():
    @asynccontextmanager
    async def cm():
        yield AsyncMock()

    return cm


@pytest.mark.asyncio
async def test_auto_mode_above_threshold_recovers_previously_unreachable_workers(
    monkeypatch,
):
    """When auto mode pauses full sweeps above 50 workers, workers already marked
    unreachable are still probed so they recover once reachable, while healthy
    workers are not probed."""
    monkeypatch.setattr(envs, "WORKER_UNREACHABLE_CHECK_MODE", "auto")
    now = datetime.now(timezone.utc)
    recovering = _make_worker(
        1,
        state=WorkerStateEnum.UNREACHABLE,
        unreachable=True,
        heartbeat_time=now,
    )
    still_down = _make_worker(
        2,
        state=WorkerStateEnum.UNREACHABLE,
        unreachable=True,
        heartbeat_time=now,
    )
    still_down.compute_state()
    healthy = [
        _make_worker(
            i, state=WorkerStateEnum.READY, unreachable=False, heartbeat_time=now
        )
        for i in range(3, 60)
    ]
    all_workers = [recovering, still_down, *healthy]
    stored_by_id = {w.id: w.model_copy(deep=True) for w in all_workers}
    probed_ids = []

    async def probe(worker):
        probed_ids.append(worker.id)
        if worker.id == 1:
            worker.unreachable = False
        else:
            worker.unreachable = True

    syncer = WorkerSyncer(lambda: MagicMock(), lambda: MagicMock())
    with (
        patch("gpustack.server.worker_syncer.async_session", _session_cm()),
        patch.object(Worker, "all", AsyncMock(return_value=all_workers)),
        patch.object(
            Worker,
            "all_by_ids",
            AsyncMock(side_effect=lambda _s, ids, **kw: [stored_by_id[i] for i in ids]),
        ),
        patch.object(syncer, "_set_worker_unreachable", AsyncMock(side_effect=probe)),
        patch.object(WorkerService, "batch_update", AsyncMock()) as batch_update,
    ):
        await syncer._sync_workers_states()

    assert probed_ids == [1, 2]
    updated = batch_update.await_args.args[0]
    assert [w.id for w in updated] == [1]
    assert stored_by_id[1].unreachable is False
    assert stored_by_id[1].state == WorkerStateEnum.READY
    assert stored_by_id[2].unreachable is True
    assert stored_by_id[2].state == WorkerStateEnum.UNREACHABLE


@pytest.mark.asyncio
async def test_disabled_mode_does_not_probe_unreachable_workers(monkeypatch):
    """Disabled mode never executes reachability probes, even for workers marked
    unreachable."""
    monkeypatch.setattr(envs, "WORKER_UNREACHABLE_CHECK_MODE", "disabled")
    now = datetime.now(timezone.utc)
    worker = _make_worker(
        1,
        state=WorkerStateEnum.UNREACHABLE,
        unreachable=True,
        heartbeat_time=now,
    )
    probe = AsyncMock()
    syncer = WorkerSyncer(lambda: MagicMock(), lambda: MagicMock())
    with (
        patch("gpustack.server.worker_syncer.async_session", _session_cm()),
        patch.object(Worker, "all", AsyncMock(return_value=[worker])),
        patch.object(Worker, "all_by_ids", AsyncMock(return_value=[])),
        patch.object(syncer, "_set_worker_unreachable", probe),
        patch.object(WorkerService, "batch_update", AsyncMock()),
    ):
        await syncer._sync_workers_states()

    probe.assert_not_awaited()
    assert worker.unreachable is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "age_seconds,has_heartbeat,expect_probed",
    [
        (5, False, False),
        (5, True, True),
        (60, False, True),
    ],
)
async def test_startup_grace_defers_probing_brand_new_workers_without_heartbeat(
    monkeypatch, age_seconds, has_heartbeat, expect_probed
):
    """Brand-new workers without a heartbeat are skipped until the startup grace
    period elapses so their /healthz endpoint has time to start."""
    monkeypatch.setattr(envs, "WORKER_UNREACHABLE_CHECK_MODE", "enabled")
    monkeypatch.setattr(envs, "WORKER_UNREACHABLE_STARTUP_GRACE_PERIOD", 30)
    now = datetime.now(timezone.utc)
    worker = _make_worker(
        1,
        state=WorkerStateEnum.READY,
        unreachable=False,
        heartbeat_time=now if has_heartbeat else None,
        created_at=now - timedelta(seconds=age_seconds),
    )
    probe = AsyncMock()
    syncer = WorkerSyncer(lambda: MagicMock(), lambda: MagicMock())
    with (
        patch("gpustack.server.worker_syncer.async_session", _session_cm()),
        patch.object(Worker, "all", AsyncMock(return_value=[worker])),
        patch.object(Worker, "all_by_ids", AsyncMock(return_value=[])),
        patch.object(syncer, "_set_worker_unreachable", probe),
        patch.object(WorkerService, "batch_update", AsyncMock()),
    ):
        await syncer._sync_workers_states()

    assert probe.await_count == int(expect_probed)


@pytest.mark.asyncio
async def test_auto_mode_recovery_probes_are_capped_and_rotate_round_robin(monkeypatch):
    """During a large outage in auto mode, recovery probing is capped at 50
    workers per cycle and rotates across all unreachable workers."""
    monkeypatch.setattr(envs, "WORKER_UNREACHABLE_CHECK_MODE", "auto")
    now = datetime.now(timezone.utc)
    all_workers = []
    for i in range(1, 121):
        worker = _make_worker(
            i,
            state=WorkerStateEnum.UNREACHABLE,
            unreachable=True,
            heartbeat_time=now,
        )
        worker.compute_state()
        all_workers.append(worker)
    soft_deleted = _make_worker(
        999,
        state=WorkerStateEnum.UNREACHABLE,
        unreachable=True,
        heartbeat_time=now,
    )
    soft_deleted.deleted_at = now
    all_workers.append(soft_deleted)

    probed_per_cycle = []
    current_cycle = []

    async def probe(worker):
        current_cycle.append(worker.id)
        worker.unreachable = True

    syncer = WorkerSyncer(lambda: MagicMock(), lambda: MagicMock())
    with (
        patch("gpustack.server.worker_syncer.async_session", _session_cm()),
        patch.object(Worker, "all", AsyncMock(return_value=all_workers)),
        patch.object(Worker, "all_by_ids", AsyncMock(return_value=[])),
        patch.object(syncer, "_set_worker_unreachable", AsyncMock(side_effect=probe)),
        patch.object(WorkerService, "batch_update", AsyncMock()),
    ):
        for _ in range(3):
            current_cycle = []
            await syncer._sync_workers_states()
            probed_per_cycle.append(current_cycle)

    assert [len(batch) for batch in probed_per_cycle] == [50, 50, 50]
    assert probed_per_cycle[0] == list(range(1, 51))
    assert probed_per_cycle[1] == list(range(51, 101))
    assert probed_per_cycle[2] == list(range(101, 121)) + list(range(1, 31))
