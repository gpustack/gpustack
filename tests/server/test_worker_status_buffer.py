"""Buffered worker updates survive a failed flush without aging a worker.

Heartbeats and status reports are buffered and written in periodic batches.
A batch whose write fails is retried by the next flush: a heartbeat keeps
the time it was first stamped with, and a status report that arrives while
the write runs replaces the failed one for its worker. A status report never
moves a worker's heartbeat time back past a newer one already written.
"""

import datetime
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gpustack.schemas.workers import Worker, WorkerStateEnum, WorkerStatus
from gpustack.server import worker_status_buffer as buffer
from gpustack.server.services import WorkerService
from gpustack.utils import observation


@pytest.fixture(autouse=True)
def _empty_buffers():
    buffer.heartbeat_flush_buffer.clear()
    buffer.heartbeat_retry_buffer.clear()
    buffer.worker_status_flush_buffer.clear()
    yield
    buffer.heartbeat_flush_buffer.clear()
    buffer.heartbeat_retry_buffer.clear()
    buffer.worker_status_flush_buffer.clear()


def _session_factory(**methods):
    @asynccontextmanager
    async def session():
        yield SimpleNamespace(**methods)

    return session


def _clock(monkeypatch, *times: datetime.datetime):
    """Makes the flushes stamp heartbeats with ``times``, one per flush."""
    pending = list(times)
    clock = SimpleNamespace(now=lambda tz=None: pending.pop(0))
    monkeypatch.setattr(
        buffer,
        "datetime",
        SimpleNamespace(datetime=clock, timezone=datetime.timezone),
    )


@pytest.mark.asyncio
async def test_failed_heartbeat_flush_is_retried_with_its_heartbeat_time(
    monkeypatch,
):
    first = datetime.datetime(2026, 1, 1, 0, 0, 5, tzinfo=datetime.timezone.utc)
    second = first + datetime.timedelta(seconds=5)
    _clock(monkeypatch, first, second)
    buffer.heartbeat_flush_buffer.update({1, 2})

    async def failing_execute(statement):
        # Worker 2 heartbeats again while the batch is being written.
        buffer.heartbeat_flush_buffer.add(2)
        raise RuntimeError("database unavailable")

    monkeypatch.setattr(
        buffer,
        "async_session",
        _session_factory(execute=failing_execute, commit=AsyncMock()),
    )
    await buffer.flush_heartbeats()

    written = {}

    async def execute(statement):
        params = statement.compile().params
        written[params["heartbeat_time"]] = sorted(params["id_1"])

    monkeypatch.setattr(
        buffer,
        "async_session",
        _session_factory(execute=execute, commit=AsyncMock()),
    )
    await buffer.flush_heartbeats()

    assert written == {first: [1], second: [2]}
    assert not buffer.heartbeat_flush_buffer and not buffer.heartbeat_retry_buffer


@pytest.mark.asyncio
async def test_failed_status_flush_requeues_reports_not_superseded(monkeypatch):
    old_7 = {"state_message": "old report of 7"}
    old_8 = {"state_message": "old report of 8"}
    new_7 = {"state_message": "new report of 7"}
    buffer.worker_status_flush_buffer.update({7: old_7, 8: old_8})

    async def failing_all_by_ids(session, ids, **kwargs):
        # A newer report from worker 7 arrives while the batch is written.
        buffer.worker_status_flush_buffer[7] = new_7
        raise RuntimeError("database unavailable")

    monkeypatch.setattr(buffer, "async_session", _session_factory())
    monkeypatch.setattr(Worker, "all_by_ids", failing_all_by_ids)

    await buffer.flush_worker_status()

    assert buffer.worker_status_flush_buffer == {7: new_7, 8: old_8}


@pytest.mark.asyncio
@pytest.mark.parametrize("report_offset_seconds", [-3600, 5])
async def test_status_flush_never_moves_the_heartbeat_back(
    monkeypatch, report_offset_seconds
):
    flushed = datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0)
    reported = flushed + datetime.timedelta(seconds=report_offset_seconds)
    worker = Worker(
        id=7,
        name="worker",
        hostname="worker",
        ip="10.0.0.1",
        status=WorkerStatus(),
        state=WorkerStateEnum.READY,
        heartbeat_time=flushed,
    )
    buffer.worker_status_flush_buffer[7] = {
        "state_message": None,
        "heartbeat_time": reported,
    }
    monkeypatch.setattr(observation, "_observation_started_at", None)
    monkeypatch.setattr(buffer, "async_session", _session_factory())
    monkeypatch.setattr(Worker, "all_by_ids", AsyncMock(return_value=[worker]))
    monkeypatch.setattr(WorkerService, "batch_update", AsyncMock())

    await buffer.flush_worker_status()

    assert worker.heartbeat_time == max(flushed, reported)
    assert worker.state == WorkerStateEnum.READY
