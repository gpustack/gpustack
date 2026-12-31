from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, patch

import pytest

from gpustack import envs
from gpustack.schemas.workers import Maintenance, Worker, WorkerStateEnum
from gpustack.server.cache import cache
from gpustack.server.services import WorkerService
from gpustack.server.worker_syncer import WorkerSyncer
from gpustack.utils import observation
from tests.fixtures.workers.fixtures import linux_nvidia_1_4090_24gx1
from tests.utils.mock import mock_async_session


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fresh_state, state_message, maintenance, fresh_unreachable, reachable, "
    "expected_state, expected_unreachable, should_update, soft_deleted",
    [
        pytest.param(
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
    stale_snapshot.state = WorkerStateEnum.READY
    stale_snapshot.state_message = None
    stale_snapshot.maintenance = None
    stale_snapshot.heartbeat_time = now - timedelta(seconds=600)
    stale_snapshot.unreachable = False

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

    reachability_check.assert_awaited_once()
    load_fresh_rows.assert_awaited_once_with(
        session, [stale_snapshot.id], for_update=True, refresh=True
    )
    assert stale_snapshot.state == WorkerStateEnum.NOT_READY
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


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode, maintenance, expected_probes, expected_state",
    [
        ("auto", None, ["marked-unreachable"], WorkerStateEnum.READY),
        (
            "auto",
            Maintenance(enabled=True, message="Planned maintenance"),
            ["marked-unreachable"],
            WorkerStateEnum.MAINTENANCE,
        ),
        ("disabled", None, [], WorkerStateEnum.UNREACHABLE),
    ],
)
async def test_only_unreachable_workers_are_probed_above_the_auto_threshold(
    monkeypatch, mode, maintenance, expected_probes, expected_state
):
    now = datetime.now(timezone.utc)
    monkeypatch.setattr(envs, "WORKER_UNREACHABLE_CHECK_MODE", mode)
    fleet = []
    for i in range(51):
        worker = linux_nvidia_1_4090_24gx1()
        worker.id = i + 1
        worker.name = f"worker-{i}"
        worker.state = WorkerStateEnum.READY
        worker.state_message = None
        worker.maintenance = None
        worker.unreachable = False
        worker.heartbeat_time = now
        fleet.append(worker)
    marked = fleet[0]
    marked.name = "marked-unreachable"
    marked.unreachable = True
    marked.maintenance = maintenance
    marked.compute_state()
    fresh = marked.model_copy(deep=True)

    with (
        patch("gpustack.server.worker_syncer.async_session") as session_factory,
        patch.object(Worker, "all", AsyncMock(return_value=fleet)),
        patch.object(Worker, "all_by_ids", AsyncMock(return_value=[fresh])),
        patch.object(Worker, "batch_update", AsyncMock(return_value=1)),
        patch(
            "gpustack.server.worker_syncer.is_worker_reachable",
            AsyncMock(return_value=True),
        ) as probe,
    ):
        session_factory.return_value = mock_async_session()
        await WorkerSyncer(lambda: None, lambda: None)._sync_workers_states()

    probed = [call.kwargs["worker"].name for call in probe.await_args_list]
    assert probed == expected_probes
    assert fresh.state == expected_state
    assert fresh.unreachable is not bool(expected_probes)
