import asyncio
import heapq
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gpustack import envs
from gpustack.schemas.config import ModelInstanceProxyModeEnum
from gpustack.schemas.workers import Maintenance, Worker, WorkerStateEnum
from gpustack.server.cache import cache
from gpustack.server.services import WorkerService
from gpustack.server.worker_syncer import WorkerSyncer
from gpustack.utils import network, observation
from gpustack.utils.model_instance_workers import maintenance_inference_path_unavailable
from tests.fixtures.workers.fixtures import linux_nvidia_1_4090_24gx1
from tests.utils.mock import mock_async_session


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "snapshot_stale, snapshot_state, snapshot_unreachable, "
    "fresh_state, state_message, maintenance, fresh_unreachable, reachable, "
    "expected_state, expected_unreachable, should_update, soft_deleted",
    [
        pytest.param(
            True,
            WorkerStateEnum.READY,
            False,
            WorkerStateEnum.READY,
            None,
            None,
            False,
            True,
            WorkerStateEnum.READY,
            False,
            False,
            False,
            id="heartbeat-recovered",
        ),
        pytest.param(
            True,
            WorkerStateEnum.READY,
            False,
            WorkerStateEnum.NOT_READY,
            "Worker reported a status error",
            None,
            False,
            True,
            WorkerStateEnum.NOT_READY,
            False,
            False,
            False,
            id="status-error",
        ),
        pytest.param(
            True,
            WorkerStateEnum.READY,
            False,
            WorkerStateEnum.MAINTENANCE,
            "Planned maintenance",
            Maintenance(enabled=True, message="Planned maintenance"),
            False,
            True,
            WorkerStateEnum.MAINTENANCE,
            False,
            False,
            False,
            id="maintenance-enabled",
        ),
        pytest.param(
            True,
            WorkerStateEnum.READY,
            False,
            WorkerStateEnum.PROVISIONING,
            "Worker is being reprovisioned",
            None,
            False,
            True,
            WorkerStateEnum.PROVISIONING,
            False,
            False,
            False,
            id="provisioning-started",
        ),
        pytest.param(
            False,
            WorkerStateEnum.READY,
            False,
            WorkerStateEnum.READY,
            None,
            None,
            False,
            False,
            WorkerStateEnum.UNREACHABLE,
            True,
            True,
            False,
            id="reachability-result-applied",
        ),
        pytest.param(
            False,
            WorkerStateEnum.UNREACHABLE,
            True,
            WorkerStateEnum.UNREACHABLE,
            "Worker is unreachable",
            None,
            True,
            True,
            WorkerStateEnum.READY,
            False,
            True,
            False,
            id="unreachable-recovered",
        ),
        pytest.param(
            False,
            WorkerStateEnum.READY,
            False,
            WorkerStateEnum.MAINTENANCE,
            "Planned maintenance",
            Maintenance(enabled=True, message="Planned maintenance"),
            False,
            False,
            WorkerStateEnum.MAINTENANCE,
            True,
            True,
            False,
            id="maintenance-reachability-changed",
        ),
        pytest.param(
            True,
            WorkerStateEnum.READY,
            False,
            None,
            None,
            None,
            False,
            True,
            None,
            False,
            False,
            False,
            id="worker-hard-deleted",
        ),
        pytest.param(
            False,
            WorkerStateEnum.READY,
            False,
            WorkerStateEnum.READY,
            None,
            None,
            False,
            False,
            WorkerStateEnum.READY,
            False,
            False,
            True,
            id="worker-soft-deleted",
        ),
    ],
)
async def test_sync_recomputes_state_on_the_fresh_row_before_writing(
    caplog,
    monkeypatch,
    snapshot_stale,
    snapshot_state,
    snapshot_unreachable,
    fresh_state,
    state_message,
    maintenance,
    fresh_unreachable,
    reachable,
    expected_state,
    expected_unreachable,
    should_update,
    soft_deleted,
):
    now = datetime.now(timezone.utc)
    monkeypatch.setattr(observation, "_observation_started_at", None)
    stale_snapshot = linux_nvidia_1_4090_24gx1()
    stale_snapshot.state = snapshot_state
    stale_snapshot.state_message = None
    stale_snapshot.maintenance = None
    stale_snapshot.heartbeat_time = (
        now - timedelta(seconds=600) if snapshot_stale else now
    )
    stale_snapshot.unreachable = snapshot_unreachable

    cached_row = stale_snapshot.model_copy(deep=True)
    fresh_row = None
    if fresh_state is not None:
        fresh_row = stale_snapshot.model_copy(deep=True)
        fresh_row.name = "renamed-worker"
        fresh_row.heartbeat_time = now
        fresh_row.state = fresh_state
        fresh_row.state_message = state_message
        fresh_row.maintenance = maintenance
        fresh_row.unreachable = fresh_unreachable
        if soft_deleted:
            fresh_row.deleted_at = now

    monkeypatch.setattr(envs, "WORKER_UNREACHABLE_CHECK_MODE", "enabled")
    monkeypatch.setattr(envs, "WORKER_HEARTBEAT_GRACE_PERIOD", 60)
    with (
        patch("gpustack.server.worker_syncer.async_session") as session_factory,
        patch(
            "gpustack.server.worker_syncer.Worker.all",
            AsyncMock(return_value=[stale_snapshot]),
        ),
        patch.object(
            Worker, "one_by_id", AsyncMock(return_value=cached_row)
        ) as load_row,
        patch(
            "gpustack.server.worker_syncer.Worker.all_by_ids",
            AsyncMock(return_value=[fresh_row] if fresh_row is not None else []),
        ) as load_fresh_rows,
        patch.object(Worker, "batch_update", AsyncMock(return_value=1)) as update_rows,
        patch(
            "gpustack.server.worker_syncer.is_worker_reachable",
            AsyncMock(return_value=reachable),
        ) as reachability_check,
    ):
        session_context = mock_async_session()
        session_factory.return_value = session_context
        session = session_context.__aenter__.return_value
        await cache.clear()
        try:
            assert (
                await WorkerService(session).get_by_id(stale_snapshot.id) is cached_row
            )
            assert (
                await WorkerService(session).get_by_id(stale_snapshot.id) is cached_row
            )
            load_row.assert_awaited_once_with(session, stale_snapshot.id)
            caplog.set_level("INFO", logger="gpustack.server.worker_syncer")
            await WorkerSyncer(lambda: None, lambda: None)._sync_workers_states()
            if should_update:
                load_row.return_value = fresh_row
                assert (
                    await WorkerService(session).get_by_id(stale_snapshot.id)
                    is fresh_row
                )
            else:
                assert (
                    await WorkerService(session).get_by_id(stale_snapshot.id)
                    is cached_row
                )
        finally:
            await cache.clear()

    if snapshot_stale:
        reachability_check.assert_not_awaited()
        assert stale_snapshot.state == WorkerStateEnum.NOT_READY
    else:
        reachability_check.assert_awaited_once()
    load_fresh_rows.assert_awaited_once_with(
        session, [stale_snapshot.id], for_update=True, refresh=True
    )
    if not should_update:
        load_row.assert_awaited_once_with(session, stale_snapshot.id)
        update_rows.assert_not_awaited()
        assert "Marked worker" not in caplog.text
        if fresh_row is not None:
            if soft_deleted:
                assert fresh_row.deleted_at is not None
            assert fresh_row.state == expected_state
            assert fresh_row.state_message == state_message
            assert fresh_row.unreachable is fresh_unreachable
        return

    assert load_row.await_count == 2
    update_rows.assert_awaited_once_with(session, [fresh_row])
    assert fresh_row.state == expected_state
    assert fresh_row.heartbeat_time == now
    assert fresh_row.unreachable is expected_unreachable
    if expected_state == WorkerStateEnum.MAINTENANCE:
        assert fresh_row.state_message == maintenance.message
    elif expected_state == WorkerStateEnum.UNREACHABLE:
        assert "/healthz" in fresh_row.state_message
    elif expected_state == WorkerStateEnum.READY:
        assert fresh_row.state_message is None
    else:
        assert fresh_row.state_message == state_message

    assert f"Marked worker {fresh_row.name} as {expected_state}" in caplog.text
    assert f"Marked worker {stale_snapshot.name} as" not in caplog.text


def test_worker_syncer_defaults_use_decoupled_heartbeat_and_shorter_probe():
    syncer = WorkerSyncer(lambda: None, lambda: None)
    assert syncer._interval == 15
    assert syncer._heartbeat_interval == 5
    assert syncer._worker_unreachable_timeout == 10


@pytest.mark.asyncio
async def test_stale_non_maintenance_worker_skips_reachability_probe(monkeypatch):
    now = datetime(2026, 12, 31, 12, 0, 35, tzinfo=timezone.utc)
    grace = 35
    monkeypatch.setattr(observation, "_observation_started_at", None)
    monkeypatch.setattr(envs, "WORKER_UNREACHABLE_CHECK_MODE", "enabled")
    monkeypatch.setattr(envs, "WORKER_HEARTBEAT_GRACE_PERIOD", grace)

    class FixedDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return now

    monkeypatch.setattr(network, "datetime", FixedDateTime)
    monkeypatch.setattr("gpustack.schemas.workers.datetime", FixedDateTime)

    worker = linux_nvidia_1_4090_24gx1()
    worker.state = WorkerStateEnum.READY
    worker.state_message = None
    worker.maintenance = None
    worker.unreachable = False
    worker.heartbeat_time = now - timedelta(seconds=grace)

    stored = worker.model_copy(deep=True)
    saved = AsyncMock()
    cm = mock_async_session()
    with (
        patch("gpustack.server.worker_syncer.async_session", return_value=cm),
        patch(
            "gpustack.server.worker_syncer.Worker.all", AsyncMock(return_value=[worker])
        ),
        patch(
            "gpustack.server.worker_syncer.Worker.all_by_ids",
            AsyncMock(return_value=[stored]),
        ),
        patch.object(WorkerService, "batch_update", saved),
        patch(
            "gpustack.server.worker_syncer.is_worker_reachable",
            AsyncMock(return_value=False),
        ) as reachability_check,
    ):
        await WorkerSyncer(
            lambda: MagicMock(), lambda: MagicMock()
        )._sync_workers_states()

    reachability_check.assert_not_awaited()
    saved.assert_awaited_once()
    assert stored.state == WorkerStateEnum.NOT_READY
    assert stored.unreachable is False


@pytest.mark.asyncio
async def test_maintenance_worker_with_stale_heartbeat_is_still_probed_for_tunnel(
    monkeypatch,
):
    now = datetime(2026, 12, 31, 12, 0, 35, tzinfo=timezone.utc)
    grace = 35
    monkeypatch.setattr(observation, "_observation_started_at", None)
    monkeypatch.setattr(envs, "WORKER_UNREACHABLE_CHECK_MODE", "enabled")
    monkeypatch.setattr(envs, "WORKER_HEARTBEAT_GRACE_PERIOD", grace)

    class FixedDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return now

    monkeypatch.setattr(network, "datetime", FixedDateTime)
    monkeypatch.setattr("gpustack.schemas.workers.datetime", FixedDateTime)

    worker = linux_nvidia_1_4090_24gx1()
    worker.state = WorkerStateEnum.MAINTENANCE
    worker.state_message = "Planned maintenance"
    worker.maintenance = Maintenance(enabled=True, message="Planned maintenance")
    worker.proxy_mode = ModelInstanceProxyModeEnum.TUNNEL
    worker.proxy_address = "http://127.0.0.1:30079"
    worker.unreachable = False
    worker.heartbeat_time = now - timedelta(seconds=grace + 60)

    stored = worker.model_copy(deep=True)
    saved = AsyncMock()
    cm = mock_async_session()
    with (
        patch("gpustack.server.worker_syncer.async_session", return_value=cm),
        patch(
            "gpustack.server.worker_syncer.Worker.all",
            AsyncMock(side_effect=lambda *a, **kw: [stored.model_copy(deep=True)]),
        ),
        patch(
            "gpustack.server.worker_syncer.Worker.all_by_ids",
            AsyncMock(return_value=[stored]),
        ),
        patch.object(WorkerService, "batch_update", saved),
        patch(
            "gpustack.server.worker_syncer.is_worker_reachable",
            AsyncMock(return_value=False),
        ) as reachability_check,
    ):
        syncer = WorkerSyncer(lambda: MagicMock(), lambda: MagicMock())
        # Heartbeat-only pass keeps MAINTENANCE and performs no network probe.
        await syncer._sync_workers_heartbeats()
        reachability_check.assert_not_awaited()
        assert stored.state == WorkerStateEnum.MAINTENANCE
        assert stored.unreachable is False

        # Reachability pass still probes maintenance workers so TUNNEL routing
        # observes unreachable=True and fails closed with 503.
        await syncer._sync_workers_states()

    reachability_check.assert_awaited_once()
    saved.assert_awaited_once()
    assert stored.state == WorkerStateEnum.MAINTENANCE
    assert stored.unreachable is True
    assert maintenance_inference_path_unavailable(stored) is True


@pytest.mark.asyncio
@pytest.mark.parametrize("suspend_at", [0, 1, 14])
async def test_fresh_heartbeat_sigstop_marks_not_ready_within_grace_plus_five_seconds(
    monkeypatch, suspend_at
):
    """Decoupled 5s heartbeat loop marks a suspended worker NOT_READY within
    grace + 5s even when a fresh heartbeat coincides with a hanging probe."""
    grace = 35
    base_time = datetime(2026, 12, 31, 12, 0, 0, tzinfo=timezone.utc)
    now_seconds = 0.0
    sleep_queue: list[tuple[float, int, asyncio.Future]] = []
    seq = 0
    real_sleep = asyncio.sleep

    class FakeDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return base_time + timedelta(seconds=now_seconds)

    async def fake_sleep(delay: float):
        nonlocal seq
        fut = asyncio.get_running_loop().create_future()
        seq += 1
        heapq.heappush(sleep_queue, (now_seconds + delay, seq, fut))
        await fut

    monkeypatch.setattr(observation, "_observation_started_at", None)
    monkeypatch.setattr(envs, "WORKER_UNREACHABLE_CHECK_MODE", "enabled")
    monkeypatch.setattr(envs, "WORKER_HEARTBEAT_GRACE_PERIOD", grace)
    monkeypatch.setattr(network, "datetime", FakeDateTime)
    monkeypatch.setattr("gpustack.schemas.workers.datetime", FakeDateTime)
    monkeypatch.setattr("gpustack.server.worker_syncer.datetime", FakeDateTime)
    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    worker = linux_nvidia_1_4090_24gx1()
    worker.state = WorkerStateEnum.READY
    worker.state_message = None
    worker.maintenance = None
    worker.proxy_mode = ModelInstanceProxyModeEnum.TUNNEL
    worker.proxy_address = "http://127.0.0.1:30079"
    worker.unreachable = False
    worker.heartbeat_time = base_time + timedelta(seconds=suspend_at)

    not_ready_at: float | None = None
    probe_started = asyncio.Event()

    async def hanging_probe(**_kwargs):
        probe_started.set()
        # Simulate a half-open tunnel probe staying stalled across the grace window.
        await fake_sleep(60)
        return False

    async def save(changed, **_kwargs):
        nonlocal not_ready_at
        if (
            changed
            and worker.state == WorkerStateEnum.NOT_READY
            and not_ready_at is None
        ):
            not_ready_at = now_seconds

    cm = mock_async_session()
    with (
        patch("gpustack.server.worker_syncer.async_session", return_value=cm),
        patch(
            "gpustack.server.worker_syncer.Worker.all",
            AsyncMock(side_effect=lambda *a, **kw: [worker.model_copy(deep=True)]),
        ),
        patch(
            "gpustack.server.worker_syncer.Worker.all_by_ids",
            AsyncMock(return_value=[worker]),
        ),
        patch.object(WorkerService, "batch_update", AsyncMock(side_effect=save)),
        patch(
            "gpustack.server.worker_syncer.is_worker_reachable",
            AsyncMock(side_effect=hanging_probe),
        ),
    ):
        syncer = WorkerSyncer(lambda: MagicMock(), lambda: MagicMock())
        task = asyncio.create_task(syncer.start())
        try:
            # Let both loops schedule their initial sleeps.
            await real_sleep(0)
            await real_sleep(0)
            while sleep_queue and now_seconds <= suspend_at + grace + 10:
                wake_time, _, fut = heapq.heappop(sleep_queue)
                now_seconds = wake_time
                if not fut.done():
                    fut.set_result(None)
                # Flush coroutines triggered at this timestamp.
                for _ in range(10):
                    await real_sleep(0)
                if not_ready_at is not None:
                    break
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    assert probe_started.is_set()
    assert not_ready_at is not None
    elapsed_after_suspend = not_ready_at - suspend_at
    assert grace <= elapsed_after_suspend <= grace + 5
    assert worker.state == WorkerStateEnum.NOT_READY
    assert worker.unreachable is False
