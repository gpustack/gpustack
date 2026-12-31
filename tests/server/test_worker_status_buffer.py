"""Buffered worker updates survive a failed flush without aging a worker.

Heartbeats and status reports are buffered and written in periodic batches.
A heartbeat batch whose write fails is retried by the next flush with the
time it was first stamped with. A status report that cannot be written is
dropped, since it could overwrite a newer report written meanwhile, and its
receive time is retried as a heartbeat. A status batch the database rejects
is written report by report, so one failing report does not hold back the
others. Neither a heartbeat nor a status report moves a worker's heartbeat
time back past a newer one already written.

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
from sqlalchemy.exc import DataError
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


@pytest_asyncio.fixture(autouse=True)
async def _empty_buffers():
    from gpustack.server.cache import cache

    buffer.heartbeat_flush_buffer.clear()
    buffer.heartbeat_retry_buffer.clear()
    buffer.worker_status_flush_buffer.clear()
    await cache.clear()
    yield
    buffer.heartbeat_flush_buffer.clear()
    buffer.heartbeat_retry_buffer.clear()
    buffer.worker_status_flush_buffer.clear()
    await cache.clear()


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


async def _write_status(engine, worker_id: int, ip: str, heartbeat_time):
    async with AsyncSession(engine) as session:
        await session.exec(
            update(Worker)
            .where(Worker.id == worker_id)
            .values(ip=ip, heartbeat_time=heartbeat_time)
        )
        await session.commit()


async def _stored_status(engine) -> Dict[int, Tuple[str, datetime.datetime]]:
    async with AsyncSession(engine) as session:
        rows = (
            await session.exec(select(Worker.id, Worker.ip, Worker.heartbeat_time))
        ).all()
    return {worker_id: (ip, time) for worker_id, ip, time in rows}


def _report(ip: str, heartbeat_time: datetime.datetime) -> dict:
    return {"ip": ip, "heartbeat_time": heartbeat_time}


def _recent_times(count: int) -> List[datetime.datetime]:
    """Receive times 5s apart, recent enough that a worker reporting them is
    not marked unreachable."""
    now = datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0)
    return [now - datetime.timedelta(seconds=5 * (count - i)) for i in range(count)]


@pytest.mark.asyncio
async def test_failed_status_flush_retries_only_the_heartbeat_time(monkeypatch, engine):
    """A failed status report is not written later: it could overwrite a
    newer report that another server replica wrote meanwhile. Its receive
    time is still written as a heartbeat."""
    received, newer, flushed = _recent_times(3)
    await _add_workers(engine, 1, 2)
    monkeypatch.setattr(observation, "_observation_started_at", None)
    buffer.worker_status_flush_buffer.update(
        {1: _report("10.0.1.1", received), 2: _report("10.0.1.2", received)}
    )
    attempts = []

    _fail_flush(monkeypatch, lambda: attempts.append(1))
    await buffer.flush_worker_status()
    # Another replica writes a newer report of worker 1.
    await _write_status(engine, 1, "10.0.2.1", newer)
    _flush_to(monkeypatch, engine)
    _clock(monkeypatch, flushed)
    await buffer.flush_heartbeats()
    await buffer.flush_worker_status()

    # The database was unavailable, so the reports were not retried one by one.
    assert len(attempts) == 1
    stored = await _stored_status(engine)
    assert stored[1] == ("10.0.2.1", newer)
    assert stored[2] == ("10.0.0.2", received)
    assert not buffer.worker_status_flush_buffer and not buffer.heartbeat_retry_buffer


class _RejectWorkerUpdates:
    """Makes the database reject every UPDATE of the given workers' rows."""

    def __init__(self, engine, *worker_ids: int):
        self.worker_ids = set(worker_ids)
        event.listen(engine.sync_engine, "before_cursor_execute", self._reject)

    def _reject(self, conn, cursor, statement, parameters, context, executemany):
        if not statement.startswith("UPDATE workers"):
            return
        rows = parameters if executemany else [parameters]
        if any(row[-1] in self.worker_ids for row in rows):
            raise DataError(statement, parameters, Exception("value rejected"))


@pytest.mark.asyncio
async def test_status_report_that_keeps_failing_does_not_hold_back_others(
    monkeypatch, engine, caplog
):
    first, second = _recent_times(2)
    await _add_workers(engine, 1, 2)
    monkeypatch.setattr(observation, "_observation_started_at", None)
    _RejectWorkerUpdates(engine, 1)
    _flush_to(monkeypatch, engine)

    buffer.worker_status_flush_buffer.update(
        {1: _report("10.0.1.1", first), 2: _report("10.0.1.2", first)}
    )
    await buffer.flush_worker_status()
    stored = await _stored_status(engine)
    assert stored[1] == ("10.0.0.1", None)
    assert stored[2] == ("10.0.1.2", first)
    # The rejected report is dropped; its receive time is retried as a
    # heartbeat, an UPDATE of the heartbeat time alone.
    assert not buffer.worker_status_flush_buffer
    assert buffer.heartbeat_retry_buffer == {1: first}
    assert "status report of worker 1" in caplog.text
    assert "10.0.1.1" not in caplog.text

    # Worker 1 sends no further report.
    buffer.worker_status_flush_buffer[2] = _report("10.0.2.2", second)
    await buffer.flush_worker_status()
    assert (await _stored_status(engine))[2] == ("10.0.2.2", second)


@pytest.mark.asyncio
async def test_rejected_status_batch_stops_writing_one_by_one_once_the_database_is_down(
    monkeypatch, engine
):
    (received,) = _recent_times(1)
    await _add_workers(engine, 1, 2, 3)
    monkeypatch.setattr(observation, "_observation_started_at", None)
    _RejectWorkerUpdates(engine, 2)
    sessions = []

    def session_until_the_database_goes_down():
        sessions.append(1)
        if len(sessions) > 1:
            raise RuntimeError("database unavailable")
        return AsyncSession(engine, expire_on_commit=False)

    monkeypatch.setattr(buffer, "async_session", session_until_the_database_goes_down)
    buffer.worker_status_flush_buffer.update(
        {worker_id: _report("10.0.1.1", received) for worker_id in (1, 2, 3)}
    )
    await buffer.flush_worker_status()

    # The rejected batch, then the first report on its own.
    assert len(sessions) == 2
    assert buffer.heartbeat_retry_buffer == dict.fromkeys((1, 2, 3), received)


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


@pytest.mark.asyncio
async def test_status_flush_defers_existing_status_column_when_overwritten(
    monkeypatch, engine
):
    from gpustack.schemas.workers import CPUInfo

    (received,) = _recent_times(1)
    await _add_workers(engine, 1, 2)
    monkeypatch.setattr(observation, "_observation_started_at", None)
    _flush_to(monkeypatch, engine)

    select_sqls: List[str] = []

    def _capture_select(conn, clauseelement, multiparams, params, execution_options):
        if isinstance(clauseelement, Select):
            select_sqls.append(str(clauseelement.compile(dialect=postgresql.dialect())))

    event.listen(engine.sync_engine, "before_execute", _capture_select)
    try:
        new_status = WorkerStatus(cpu=CPUInfo(total=16, utilization_rate=25.0))
        buffer.worker_status_flush_buffer.update(
            {
                1: {"status": new_status, "heartbeat_time": received},
                2: {"status": new_status, "heartbeat_time": received},
            }
        )
        await buffer.flush_worker_status()
    finally:
        event.remove(engine.sync_engine, "before_execute", _capture_select)

    assert len(select_sqls) == 1
    assert "workers.status" not in select_sqls[0]

    async with AsyncSession(engine) as session:
        rows = await Worker.all_by_ids(session, [1, 2])
    assert [w.status.cpu.total for w in rows] == [16, 16]


@pytest.mark.asyncio
async def test_status_flush_keeps_status_column_when_batch_lacks_status(
    monkeypatch, engine
):
    """A batch containing any report without ``status`` must load the existing
    ``workers.status`` column rather than deferring it."""
    (received,) = _recent_times(1)
    await _add_workers(engine, 1, 2)
    monkeypatch.setattr(observation, "_observation_started_at", None)
    _flush_to(monkeypatch, engine)

    select_sqls: List[str] = []

    def _capture_select(conn, clauseelement, multiparams, params, execution_options):
        if isinstance(clauseelement, Select):
            select_sqls.append(str(clauseelement.compile(dialect=postgresql.dialect())))

    event.listen(engine.sync_engine, "before_execute", _capture_select)
    try:
        buffer.worker_status_flush_buffer.update(
            {
                1: {"ip": "10.0.1.1", "heartbeat_time": received},
                2: {"status": WorkerStatus(), "heartbeat_time": received},
            }
        )
        await buffer.flush_worker_status()
    finally:
        event.remove(engine.sync_engine, "before_execute", _capture_select)

    assert len(select_sqls) == 1
    assert "workers.status" in select_sqls[0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "distributed,expected_ttl",
    [(False, 65), (True, 15)],
)
async def test_status_flush_write_through_preserves_utc_timestamps_and_ttl(
    monkeypatch, engine, distributed, expected_ttl
):
    import json
    from gpustack.schemas.workers import WorkerPublic
    from gpustack.server import cache as cache_module

    (received,) = _recent_times(1)
    await _add_workers(engine, 1)
    monkeypatch.setattr(observation, "_observation_started_at", None)
    monkeypatch.setattr(buffer, "is_distributed_cache_enabled", lambda: distributed)
    _flush_to(monkeypatch, engine)

    recorded_ttls = []
    real_set_sync = cache_module.set_cache_by_key_sync

    def spy_set_sync(*args, **kwargs):
        recorded_ttls.append(kwargs.get("ttl"))
        return real_set_sync(*args, **kwargs)

    monkeypatch.setattr(buffer, "set_cache_by_key_sync", spy_set_sync)
    await cache_module.cache.clear()
    try:
        buffer.worker_status_flush_buffer[1] = {
            "status": WorkerStatus(),
            "heartbeat_time": received,
        }
        await buffer.flush_worker_status()

        assert recorded_ttls == [expected_ttl]
        key = cache_module.build_cache_key(WorkerService.get_by_id, 1)
        cached = await cache_module.cache.get(key)
        assert isinstance(cached, Worker)
        from sqlalchemy import inspect as sa_inspect

        assert sa_inspect(cached).detached is True
        assert "attrs" not in sa_inspect(cached).__dict__
        assert cached.created_at.tzinfo == datetime.timezone.utc
        assert cached.updated_at.tzinfo == datetime.timezone.utc
        assert cached.heartbeat_time.tzinfo == datetime.timezone.utc

        wire = json.loads(
            WorkerPublic.model_validate(cached, from_attributes=True).model_dump_json(
                by_alias=True
            )
        )
        assert wire["updated_at"].endswith("Z")
        assert wire["created_at"].endswith("Z")
        assert wire["heartbeat_time"].endswith("Z")

        # Multi-worker batch flushes must write identical updated_at to DB and
        # in-memory cache so warm-cache comparisons hit 100%.
        await _add_workers(engine, 3)
        for wid in (1, 2, 3):
            buffer.worker_status_flush_buffer[wid] = {
                "status": WorkerStatus(),
                "heartbeat_time": received,
            }
        await buffer.flush_worker_status()
        from sqlalchemy.orm import defer

        from gpustack.server.cluster_load import _cached_ts_not_older

        async with AsyncSession(engine, expire_on_commit=False) as verify_session:
            lights = await Worker.all_by_fields(
                verify_session, fields={}, options=[defer(Worker.status)]
            )
        for light in lights:
            cached_row = cache_module.get_cache_by_key_sync(
                WorkerService.get_by_id, light.id
            )
            assert cached_row is not None
            assert _cached_ts_not_older(cached_row.updated_at, light.updated_at) is True
    finally:
        await cache_module.cache.clear()


@pytest.mark.asyncio
async def test_status_flush_write_through_detaches_without_deepcopying_status(
    monkeypatch, engine
):
    from gpustack.server import cache as cache_module

    (received,) = _recent_times(1)
    await _add_workers(engine, 1)
    monkeypatch.setattr(observation, "_observation_started_at", None)
    _flush_to(monkeypatch, engine)

    status_payload = WorkerStatus()
    deepcopy_calls = 0
    orig_deepcopy = WorkerStatus.__deepcopy__

    def counting_deepcopy(self, memo=None):
        nonlocal deepcopy_calls
        deepcopy_calls += 1
        return orig_deepcopy(self, memo)

    monkeypatch.setattr(WorkerStatus, "__deepcopy__", counting_deepcopy)
    await cache_module.cache.clear()
    try:
        buffer.worker_status_flush_buffer[1] = {
            "status": status_payload,
            "heartbeat_time": received,
        }
        await buffer.flush_worker_status()

        key = cache_module.build_cache_key(WorkerService.get_by_id, 1)
        cached = await cache_module.cache.get(key)
        assert cached is not None
        assert cached.status is status_payload
        # Status-only flushes skip CommitEvent snapshots and detach the row
        # directly, avoiding any deepcopy of WorkerStatus.
        assert deepcopy_calls == 0
    finally:
        await cache_module.cache.clear()


@pytest.mark.asyncio
async def test_status_flush_skips_write_through_on_concurrent_commit(
    monkeypatch, engine
):
    from gpustack.server import cache as cache_module
    from gpustack.server import services as services_module

    (received,) = _recent_times(1)
    await _add_workers(engine, 1)
    monkeypatch.setattr(observation, "_observation_started_at", None)
    _flush_to(monkeypatch, engine)

    real_batch_update = WorkerService.batch_update

    async def batch_update_with_concurrent_commit(self, workers, **kwargs):
        updated = await real_batch_update(self, workers, **kwargs)
        # Simulate another transaction committing on worker 1 before we write through.
        services_module._worker_commit_gen[1] = (
            services_module.get_worker_commit_gen(1) + 1
        )
        return updated

    monkeypatch.setattr(
        WorkerService, "batch_update", batch_update_with_concurrent_commit
    )
    await cache_module.cache.clear()
    try:
        buffer.worker_status_flush_buffer[1] = {
            "status": WorkerStatus(),
            "heartbeat_time": received,
        }
        await buffer.flush_worker_status()

        key = cache_module.build_cache_key(WorkerService.get_by_id, 1)
        assert await cache_module.cache.get(key) is None
    finally:
        await cache_module.cache.clear()


@pytest.mark.asyncio
async def test_status_only_flush_skips_control_plane_event_and_reaches_ui_watch(
    monkeypatch, engine
):
    import asyncio
    from gpustack.mixins import active_record as ar
    from gpustack.schemas.workers import CPUInfo
    from gpustack.server.bus import WORKER_STATUS_TOPIC, EventBus, EventType

    bus = EventBus()
    monkeypatch.setattr(ar, "event_bus", bus)
    monkeypatch.setattr(buffer, "event_bus", bus)

    (received,) = _recent_times(1)
    await _add_workers(engine, 1)
    monkeypatch.setattr(observation, "_observation_started_at", None)
    _flush_to(monkeypatch, engine)

    ctrl_sub = bus.subscribe("worker", source="worker_controller")
    ui_sub = bus.subscribe("worker", source="streaming")
    bus.attach_topic(WORKER_STATUS_TOPIC, ui_sub)

    new_status = WorkerStatus(cpu=CPUInfo(total=32, utilization_rate=55.0))
    buffer.worker_status_flush_buffer[1] = {
        "status": new_status,
        "heartbeat_time": received,
    }
    await buffer.flush_worker_status()
    await asyncio.sleep(0.05)

    assert ctrl_sub.queue.empty()
    ui_event = await asyncio.wait_for(ui_sub.receive(), timeout=1.0)
    assert ui_event.type == EventType.UPDATED
    assert ui_event.id == 1
    assert ui_event.data.status.cpu.total == 32

    bus.detach_topic(WORKER_STATUS_TOPIC, ui_sub)
    bus.unsubscribe("worker", ui_sub)
    bus.unsubscribe("worker", ctrl_sub)


@pytest.mark.asyncio
async def test_control_plane_change_during_status_flush_emits_worker_event(
    monkeypatch, engine
):
    import asyncio
    from gpustack.mixins import active_record as ar
    from gpustack.server.bus import WORKER_STATUS_TOPIC, EventBus, EventType

    bus = EventBus()
    monkeypatch.setattr(ar, "event_bus", bus)
    monkeypatch.setattr(buffer, "event_bus", bus)

    (received,) = _recent_times(1)
    await _add_workers(engine, 1)
    monkeypatch.setattr(observation, "_observation_started_at", None)
    _flush_to(monkeypatch, engine)

    ctrl_sub = bus.subscribe("worker", source="worker_controller")
    ui_sub = bus.subscribe("worker", source="streaming")
    bus.attach_topic(WORKER_STATUS_TOPIC, ui_sub)

    # Changing a control-plane field (ip) must emit a normal Worker event once
    # to both control-plane subscribers and UI subscribers without duplicating.
    buffer.worker_status_flush_buffer[1] = {
        "ip": "10.0.9.9",
        "status": WorkerStatus(),
        "heartbeat_time": received,
    }
    await buffer.flush_worker_status()
    await asyncio.sleep(0.05)

    ctrl_event = await asyncio.wait_for(ctrl_sub.receive(), timeout=1.0)
    ui_event = await asyncio.wait_for(ui_sub.receive(), timeout=1.0)
    assert ctrl_event.type == EventType.UPDATED and ctrl_event.data.ip == "10.0.9.9"
    assert ui_event.type == EventType.UPDATED and ui_event.data.ip == "10.0.9.9"
    assert ui_sub.queue.empty()

    bus.detach_topic(WORKER_STATUS_TOPIC, ui_sub)
    bus.unsubscribe("worker", ui_sub)
    bus.unsubscribe("worker", ctrl_sub)


@pytest.mark.asyncio
async def test_distributed_worker_status_topic_lazy_subscribe_and_metrics(
    monkeypatch, engine
):
    import asyncio
    from gpustack.exporter import bus_metrics
    from gpustack.schemas.workers import CPUInfo
    from gpustack.server.bus import WORKER_STATUS_TOPIC, Event, EventBus, EventType
    from gpustack.server.coordinator.base import Coordinator

    class _FakeDistributedCoordinator(Coordinator):
        def __init__(self):
            super().__init__(config=None)
            self.published = []

        async def start(self):
            pass

        async def stop(self):
            pass

        async def acquire_leadership(self, ttl: int) -> bool:
            return True

        async def renew_leadership(self, ttl: int) -> bool:
            return True

        async def release_leadership(self):
            pass

        async def publish(self, channel: str, event: Event):
            self.published.append((channel, event))
            self._notify_local_subscribers(channel, event)

    coord = _FakeDistributedCoordinator()
    bus = EventBus()
    bus.set_coordinator(coord)
    monkeypatch.setattr(buffer, "event_bus", bus)
    monkeypatch.setattr(bus_metrics, "event_bus", bus)
    monkeypatch.setattr(
        "gpustack.server.db.async_session",
        lambda: AsyncSession(engine, expire_on_commit=False),
    )

    (received,) = _recent_times(1)
    await _add_workers(engine, 1)
    monkeypatch.setattr(observation, "_observation_started_at", None)
    _flush_to(monkeypatch, engine)

    # No UI subscriber attached: coordinator has no worker_status subscription.
    assert WORKER_STATUS_TOPIC not in coord._subscribers

    # Attaching a UI watch subscribes worker_status on demand.
    ui_sub = bus.subscribe("worker", source="streaming")
    bus.attach_topic(WORKER_STATUS_TOPIC, ui_sub)
    await asyncio.sleep(0)
    assert WORKER_STATUS_TOPIC in coord._subscribers

    # Simulate a remote replica delivering an ID-only worker_status update.
    new_status = WorkerStatus(cpu=CPUInfo(total=64, utilization_rate=42.0))
    buffer.worker_status_flush_buffer[1] = {
        "status": new_status,
        "heartbeat_time": received,
    }
    await buffer.flush_worker_status()
    await asyncio.sleep(0.05)
    assert any(ch == WORKER_STATUS_TOPIC for ch, _ in coord.published)

    # Drain local event then test remote ID-only enrichment.
    local_ev = await asyncio.wait_for(ui_sub.receive(), timeout=1.0)
    assert local_ev.data.status.cpu.total == 64

    id_only = Event(type=EventType.UPDATED, data={"id": 1}, id=1)
    await bus._process_coordinator_event(id_only, WORKER_STATUS_TOPIC)
    remote_ev = await asyncio.wait_for(ui_sub.receive(), timeout=1.0)
    assert remote_ev.id == 1
    assert remote_ev.data.status.cpu.total == 64

    # BusMetricsCollector accounts the subscriber only under its primary topic.
    from gpustack.utils.name import metric_name

    families = {m.name: m for m in bus_metrics.BusMetricsCollector().collect()}
    sub_topics = {
        s.labels["topic"]
        for s in families[metric_name("bus_subscribers")].samples
        if s.value > 0
    }
    assert sub_topics == {"worker"}

    # Detaching the last UI subscriber unsubscribes worker_status from coordinator.
    bus.detach_topic(WORKER_STATUS_TOPIC, ui_sub)
    assert WORKER_STATUS_TOPIC not in coord._subscribers
    bus.unsubscribe("worker", ui_sub)


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["unreachable", "maintenance"])
async def test_non_ready_or_maintenance_worker_keeps_emitting_control_plane_events(
    monkeypatch, engine, case
):
    import asyncio
    from gpustack.mixins import active_record as ar
    from gpustack.schemas.workers import Maintenance
    from gpustack.server.bus import EventBus, EventType

    bus = EventBus()
    monkeypatch.setattr(ar, "event_bus", bus)
    monkeypatch.setattr(buffer, "event_bus", bus)

    (received,) = _recent_times(1)
    await _add_workers(engine, 1)
    async with AsyncSession(engine) as session:
        worker = await session.get(Worker, 1)
        if case == "unreachable":
            worker.unreachable = True
            worker.state = WorkerStateEnum.UNREACHABLE
        else:
            worker.maintenance = Maintenance(enabled=True, message="planned")
            worker.state = WorkerStateEnum.MAINTENANCE
        session.add(worker)
        await session.commit()

    monkeypatch.setattr(observation, "_observation_started_at", None)
    _flush_to(monkeypatch, engine)

    ctrl_sub = bus.subscribe("worker", source="worker_controller")
    buffer.worker_status_flush_buffer[1] = {
        "status": WorkerStatus(),
        "heartbeat_time": received,
    }
    await buffer.flush_worker_status()
    await asyncio.sleep(0.05)

    ctrl_event = await asyncio.wait_for(ctrl_sub.receive(), timeout=1.0)
    assert ctrl_event.type == EventType.UPDATED
    assert ctrl_event.id == 1
    bus.unsubscribe("worker", ctrl_sub)


@pytest.mark.asyncio
async def test_slow_distributed_coordinator_does_not_block_status_flush(
    monkeypatch, engine
):
    import asyncio
    from gpustack.server.bus import WORKER_STATUS_TOPIC, EventBus
    from gpustack.server.coordinator.base import Coordinator

    class _HangingCoordinator(Coordinator):
        def __init__(self):
            super().__init__(config=None)
            self.started = asyncio.Event()

        async def start(self):
            pass

        async def stop(self):
            pass

        async def acquire_leadership(self, ttl: int) -> bool:
            return True

        async def renew_leadership(self, ttl: int) -> bool:
            return True

        async def release_leadership(self):
            pass

        async def publish(self, channel: str, event):
            if channel == WORKER_STATUS_TOPIC:
                self.started.set()
                await asyncio.sleep(30)

    coord = _HangingCoordinator()
    bus = EventBus()
    bus.set_coordinator(coord)
    monkeypatch.setattr(buffer, "event_bus", bus)
    monkeypatch.setattr(buffer, "_HA_TELEMETRY_PUBLISH_TIMEOUT_SECONDS", 0.05)

    (received,) = _recent_times(1)
    await _add_workers(engine, 1)
    monkeypatch.setattr(observation, "_observation_started_at", None)
    _flush_to(monkeypatch, engine)

    buffer.worker_status_flush_buffer[1] = {
        "status": WorkerStatus(),
        "heartbeat_time": received,
    }
    # Flush must return promptly without waiting on the hanging coordinator.
    await asyncio.wait_for(buffer.flush_worker_status(), timeout=1.0)
    await asyncio.wait_for(coord.started.wait(), timeout=1.0)
    await asyncio.sleep(0.1)
    assert not buffer._telemetry_publish_tasks


@pytest.mark.asyncio
async def test_subscribe_use_cache_false_bypasses_cached_all(monkeypatch):
    from gpustack.mixins import active_record as ar
    from gpustack.server.bus import EventBus

    bus = EventBus()
    monkeypatch.setattr(ar, "event_bus", bus)

    cached_mock = AsyncMock(return_value=[])
    fresh_worker = Worker(
        id=9,
        name="fresh",
        hostname="fresh",
        ip="10.0.0.9",
        status=WorkerStatus(),
        state=WorkerStateEnum.READY,
    )
    direct_mock = AsyncMock(return_value=[fresh_worker])
    monkeypatch.setattr(Worker, "cached_all", cached_mock)
    monkeypatch.setattr(Worker, "_do_cached_all_query", direct_mock)

    stream = Worker.subscribe(source="streaming", use_cache=False)
    event = await stream.__anext__()
    await stream.aclose()

    assert event.data.id == 9
    cached_mock.assert_not_awaited()
    direct_mock.assert_awaited_once()


@pytest.mark.asyncio
async def test_maintenance_worker_status_flush_does_not_broadcast_cache_invalidation(
    monkeypatch, engine
):
    from gpustack.schemas.workers import Maintenance
    from gpustack.server import services as services_module

    (received,) = _recent_times(1)
    await _add_workers(engine, 1)
    async with AsyncSession(engine) as session:
        worker = await session.get(Worker, 1)
        worker.maintenance = Maintenance(enabled=True, message="planned")
        worker.state = WorkerStateEnum.MAINTENANCE
        session.add(worker)
        await session.commit()

    monkeypatch.setattr(observation, "_observation_started_at", None)
    _flush_to(monkeypatch, engine)

    sync_flags = []
    orig_delete = services_module.delete_cache_by_key

    async def _recording_delete(*args, **kwargs):
        sync_flags.append(kwargs.get("sync_coordinator"))
        return await orig_delete(*args, **kwargs)

    monkeypatch.setattr(services_module, "delete_cache_by_key", _recording_delete)

    buffer.worker_status_flush_buffer[1] = {
        "status": WorkerStatus(),
        "heartbeat_time": received,
    }
    await buffer.flush_worker_status()

    assert sync_flags
    assert all(flag is False for flag in sync_flags)
