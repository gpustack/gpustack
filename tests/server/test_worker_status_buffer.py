"""A failed flush keeps the buffered worker updates for the next flush.

Heartbeats and status reports are buffered and written in periodic batches.
A batch whose write fails stays buffered, and a report that arrives while
the write runs replaces the failed one for its worker.
"""

from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gpustack.schemas.workers import Worker
from gpustack.server import worker_status_buffer as buffer


@pytest.fixture(autouse=True)
def _empty_buffers():
    buffer.heartbeat_flush_buffer.clear()
    buffer.worker_status_flush_buffer.clear()
    yield
    buffer.heartbeat_flush_buffer.clear()
    buffer.worker_status_flush_buffer.clear()


def _session_factory(**methods):
    @asynccontextmanager
    async def session():
        yield SimpleNamespace(**methods)

    return session


@pytest.mark.asyncio
async def test_failed_heartbeat_flush_requeues_the_batch(monkeypatch):
    buffer.heartbeat_flush_buffer.update({1, 2})

    async def failing_execute(statement):
        # A heartbeat that arrives while the batch is being written.
        buffer.heartbeat_flush_buffer.add(3)
        raise RuntimeError("database unavailable")

    monkeypatch.setattr(
        buffer,
        "async_session",
        _session_factory(execute=failing_execute, commit=AsyncMock()),
    )

    await buffer.flush_heartbeats()

    assert buffer.heartbeat_flush_buffer == {1, 2, 3}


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
