"""Buffered worker updates survive a failed flush without aging a worker.

Heartbeats and status reports are buffered and written in periodic batches.
A batch whose write fails is retried by the next flush: a heartbeat keeps
the time it was first stamped with, and a status report that arrives while
the write runs replaces the failed one for its worker. Neither a heartbeat
nor a status report moves a worker's heartbeat time back past a newer one
already written.

A heartbeat batch written in several statements holds the row locks of each
until it commits, so it locks all its rows first in primary-key order, the
order of the other multi-worker writers. Heartbeats are written to an
in-memory SQLite database; SQLite has no row locks, so a locking read counts
as the locks it takes on PostgreSQL and MySQL.
"""

import datetime
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from sqlalchemy import Select, Update, event, update
from sqlalchemy.dialects import mysql, postgresql
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.schemas.workers import Worker, WorkerStateEnum, WorkerStatus
from gpustack.server import worker_status_buffer as buffer
from gpustack.server.services import WorkerService
from gpustack.utils import observation

T0 = datetime.datetime(2026, 1, 1, 0, 0, 5, tzinfo=datetime.timezone.utc)
T1 = T0 + datetime.timedelta(seconds=5)
T2 = T1 + datetime.timedelta(seconds=5)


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


@pytest_asyncio.fixture
async def engine():
    engine = create_async_engine("sqlite+aiosqlite://")
    async with engine.begin() as conn:
        await conn.run_sync(Worker.__table__.create)
    yield engine
    await engine.dispose()


def _flush_to(monkeypatch, engine):
    monkeypatch.setattr(
        buffer,
        "async_session",
        lambda: AsyncSession(engine, expire_on_commit=False),
    )


def _fail_flush(monkeypatch, while_writing=lambda: None):
    @asynccontextmanager
    async def unavailable_session():
        while_writing()
        raise RuntimeError("database unavailable")
        yield  # unreachable; makes this an async context manager

    monkeypatch.setattr(buffer, "async_session", unavailable_session)


async def _add_workers(engine, *worker_ids: int):
    async with AsyncSession(engine) as session:
        session.add_all(
            Worker(
                id=worker_id,
                name=f"worker-{worker_id}",
                hostname=f"worker-{worker_id}",
                ip=f"10.0.0.{worker_id}",
                ifname="eth0",
                port=10150,
                worker_uuid=f"uuid-{worker_id}",
                cluster_id=1,
                status=WorkerStatus(),
                state=WorkerStateEnum.READY,
            )
            for worker_id in worker_ids
        )
        await session.commit()


async def _write_heartbeat(engine, worker_id: int, heartbeat_time: datetime.datetime):
    async with AsyncSession(engine) as session:
        await session.exec(
            update(Worker)
            .where(Worker.id == worker_id)
            .values(heartbeat_time=heartbeat_time)
        )
        await session.commit()


async def _stored(engine) -> Dict[int, Optional[datetime.datetime]]:
    async with AsyncSession(engine) as session:
        rows = (await session.exec(select(Worker.id, Worker.heartbeat_time))).all()
    return dict(rows)


@pytest.mark.asyncio
async def test_failed_heartbeat_flush_is_retried_with_its_heartbeat_time(
    monkeypatch, engine
):
    await _add_workers(engine, 1, 2)
    _clock(monkeypatch, T0, T1)
    buffer.heartbeat_flush_buffer.update({1, 2})

    # Worker 2 heartbeats again while the batch is being written.
    _fail_flush(monkeypatch, lambda: buffer.heartbeat_flush_buffer.add(2))
    await buffer.flush_heartbeats()
    _flush_to(monkeypatch, engine)
    await buffer.flush_heartbeats()

    assert await _stored(engine) == {1: T0, 2: T1}
    assert not buffer.heartbeat_flush_buffer and not buffer.heartbeat_retry_buffer


@pytest.mark.asyncio
async def test_heartbeat_retry_never_moves_the_heartbeat_back(monkeypatch, engine):
    await _add_workers(engine, 1, 2)
    _clock(monkeypatch, T0, T2)
    buffer.heartbeat_flush_buffer.update({1, 2})

    _fail_flush(monkeypatch)
    await buffer.flush_heartbeats()
    # A status report of worker 1, received after the failed flush, is
    # flushed before the retry.
    await _write_heartbeat(engine, 1, T1)
    _flush_to(monkeypatch, engine)
    await buffer.flush_heartbeats()

    assert await _stored(engine) == {1: T1, 2: T0}


class _Statements:
    """Records the row locks and heartbeat writes sent to the database."""

    def __init__(self, engine):
        self.issued: List[Tuple[str, List[int]]] = []
        event.listen(engine.sync_engine, "before_execute", self._record)

    def _record(self, conn, clauseelement, multiparams, params, execution_options):
        if isinstance(clauseelement, Select):
            if clauseelement._for_update_arg is None:
                return
            for dialect in (postgresql.dialect(), mysql.dialect()):
                sql = str(clauseelement.compile(dialect=dialect))
                assert "FOR UPDATE" in sql and "ORDER BY workers.id" in sql
            kind = "lock"
        elif isinstance(clauseelement, Update):
            kind = "update"
        else:
            return
        ids = sorted(clauseelement.compile().params["id_1"])
        self.issued.append((kind, ids))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "retried, heartbeated, expected",
    [
        pytest.param({}, {1, 2}, [("update", [1, 2])], id="one-heartbeat-time"),
        pytest.param(
            {2: T0},
            {1},
            [("lock", [1, 2]), ("update", [1]), ("update", [2])],
            id="retried-batch",
        ),
    ],
)
async def test_heartbeat_batch_locks_its_rows_in_primary_key_order(
    monkeypatch, engine, retried, heartbeated, expected
):
    await _add_workers(engine, 1, 2)
    _clock(monkeypatch, T1)
    buffer.heartbeat_retry_buffer.update(retried)
    buffer.heartbeat_flush_buffer.update(heartbeated)
    statements = _Statements(engine)
    _flush_to(monkeypatch, engine)

    await buffer.flush_heartbeats()

    # The first statement takes every row lock of the batch: a single UPDATE,
    # or a read that locks all the batch's rows in primary-key order.
    assert statements.issued[0] == expected[0]
    assert sorted(statements.issued[1:]) == expected[1:]
    assert await _stored(engine) == {1: T1, 2: T0 if retried else T1}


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
