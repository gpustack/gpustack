"""Tests for ResourceEventLogger dedup — only metering-relevant transitions are
recorded, not every reconciler status heartbeat."""

import asyncio
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime
from types import SimpleNamespace

import pytest
import pytest_asyncio
from sqlalchemy.exc import OperationalError
from sqlmodel import select
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel.ext.asyncio.session import AsyncSession
from unittest.mock import AsyncMock, patch

import gpustack.server.resource_event_logger as rel
from gpustack.server.bus import EventType
from gpustack.server.resource_event_logger import (
    ResourceEventLogger,
    _resolve_principals,
)
from gpustack.schemas.resource_events import (
    EVENT_TYPE_CREATED,
    EVENT_TYPE_DELETED,
    EVENT_TYPE_PHASE_LEFT_METERED,
    EVENT_TYPE_PHASE_TO_METERED,
    RESOURCE_TYPE_GPU_INSTANCE,
    RESOURCE_TYPE_PERSISTENT_VOLUME,
    PendingResourceSettlement,
    ResourceEvent,
    ResourceEventArchive,
)


def _evt(event_type, phase, rid=1):
    instance = SimpleNamespace(
        id=rid,
        name="g1",
        status={"phase": phase},
        spec={"resources": {"accelerator": "1", "cpu": "2", "ram": "2Gi"}},
        owner_principal_id=5,
        creator_id=None,
        cluster_id=None,
    )
    return SimpleNamespace(type=event_type, data=instance, id=rid, changed_fields={})


async def _drive(logger, events):
    types = []
    with patch.object(logger, "_write_event", new=AsyncMock()) as w:
        for e in events:
            await logger._handle_instance(e)
        for call in w.await_args_list:
            types.append(call.kwargs["event_type"])
    return types


@contextmanager
def _patch_services(principals: dict, clusters: dict):
    """Patch the cached ClusterService / PrincipalService the resolver uses,
    so tests exercise the resolution logic without a DB or the global cache.
    Yields the PrincipalService.get_by_id mock so call counts can be asserted."""
    cluster_get = AsyncMock(side_effect=lambda i: clusters.get(i))
    principal_get = AsyncMock(side_effect=lambda i: principals.get(i))
    with (
        patch("gpustack.server.resource_event_logger.ClusterService") as CS,
        patch("gpustack.server.resource_event_logger.PrincipalService") as PS,
    ):
        CS.return_value.get_by_id = cluster_get
        PS.return_value.get_by_id = principal_get
        yield principal_get


@pytest.mark.asyncio
async def test_resolve_principals_derives_owner_from_cluster():
    # consumer 5 created an instance on cluster 1, owned by provider 3.
    principals = {
        3: SimpleNamespace(name="provider-org", kind="org"),
        5: SimpleNamespace(name="acme-org", kind="org"),
        7: SimpleNamespace(name="bob", kind="user"),
    }
    clusters = {1: SimpleNamespace(name="default", owner_principal_id=3)}
    with _patch_services(principals, clusters):
        out = await _resolve_principals(None, 5, 7, 1)
    # (owner_principal_id, owner_name, consumer_name, creator_name,
    #  cluster_name, consumer_kind)
    assert out == (3, "provider-org", "acme-org", "bob", "default", "org")


@pytest.mark.asyncio
async def test_resolve_principals_no_cluster_owner_equals_consumer():
    # No cluster (e.g. PV) → provider == consumer; resolved once (per-call memo).
    principals = {9: SimpleNamespace(name="alice", kind="user")}
    with _patch_services(principals, clusters={}) as principal_get:
        out = await _resolve_principals(None, 9, 9, None)
    assert out == (9, "alice", "alice", "alice", None, "user")
    assert principal_get.await_count == 1  # owner==consumer==creator → one lookup


@pytest.mark.asyncio
async def test_resolve_principals_missing_entity_yields_none():
    with _patch_services(principals={}, clusters={}):  # nothing resolves
        out = await _resolve_principals(None, 404, 404, 404)
    # cluster 404 missing → owner falls back to consumer id (404), name None,
    # and the gone consumer principal yields a None kind.
    assert out == (404, None, None, None, None, None)


@pytest.mark.asyncio
async def test_metered_recorded_once_across_status_storm():
    logger = ResourceEventLogger()
    # reconciler storm: None → Pending → Starting → Starting → Ready
    types = await _drive(
        logger,
        [
            _evt(EventType.CREATED, None),
            _evt(EventType.UPDATED, "Pending"),
            _evt(EventType.UPDATED, "Starting"),
            _evt(EventType.UPDATED, "Starting"),
            _evt(EventType.UPDATED, "Ready"),
        ],
    )
    assert types.count(EVENT_TYPE_CREATED) == 1
    # exactly one open-window event despite four metered updates
    assert types.count(EVENT_TYPE_PHASE_TO_METERED) == 1
    assert EVENT_TYPE_PHASE_LEFT_METERED not in types


@pytest.mark.asyncio
async def test_stop_then_start_closes_and_reopens_metering():
    logger = ResourceEventLogger()
    # run → stop → start: Stopped releases the GPU (metering closes), Starting
    # reacquires it (metering reopens). Mirrors POST /gpu-instances/{id}/stop.
    types = await _drive(
        logger,
        [
            _evt(EventType.CREATED, None),
            _evt(EventType.UPDATED, "Ready"),  # metering starts
            _evt(EventType.UPDATED, "Stopped"),  # stopped → metering stops
            _evt(EventType.UPDATED, "Starting"),  # start → metering resumes
            _evt(EventType.UPDATED, "Ready"),
        ],
    )
    assert types == [
        EVENT_TYPE_CREATED,
        EVENT_TYPE_PHASE_TO_METERED,
        EVENT_TYPE_PHASE_LEFT_METERED,
        EVENT_TYPE_PHASE_TO_METERED,
    ]


@pytest.mark.asyncio
async def test_created_already_metered_opens_once():
    logger = ResourceEventLogger()
    types = await _drive(
        logger,
        [
            _evt(EventType.CREATED, "Pending"),  # created already metered
            _evt(EventType.UPDATED, "Ready"),
        ],
    )
    assert types.count(EVENT_TYPE_CREATED) == 1
    assert types.count(EVENT_TYPE_PHASE_TO_METERED) == 1


@pytest.mark.asyncio
async def test_leaving_metered_then_deleted():
    logger = ResourceEventLogger()
    types = await _drive(
        logger,
        [
            _evt(EventType.CREATED, "Ready"),
            _evt(EventType.UPDATED, "CreateFailed"),  # leaves metered
            _evt(EventType.DELETED, "CreateFailed"),  # already closed
        ],
    )
    assert types.count(EVENT_TYPE_PHASE_TO_METERED) == 1
    # one close on the failure transition; delete doesn't double-close
    assert types.count(EVENT_TYPE_PHASE_LEFT_METERED) == 1
    assert types.count(EVENT_TYPE_DELETED) == 1


# ---------------------------------------------------------------------------
# Restart warmup — rehydrate dedup guards from the event log so a restart
# doesn't re-emit a duplicate "Started".
# ---------------------------------------------------------------------------


@asynccontextmanager
async def _yield(session):
    yield session


@pytest_asyncio.fixture
async def events_session():
    engine = create_async_engine("sqlite+aiosqlite://")
    async with engine.begin() as conn:
        await conn.run_sync(ResourceEvent.__table__.create)
        await conn.run_sync(ResourceEventArchive.__table__.create)
        await conn.run_sync(PendingResourceSettlement.__table__.create)
    async with AsyncSession(engine) as s:
        yield s
    await engine.dispose()


def _row(occurred_at, event_type, rid=1, phase=None):
    return ResourceEvent(
        occurred_at=occurred_at,
        event_type=event_type,
        resource_type=RESOURCE_TYPE_GPU_INSTANCE,
        resource_id=rid,
        resource_name="g11",
        phase=phase,
    )


@pytest.mark.asyncio
async def test_warmup_no_duplicate_metered_after_restart(events_session):
    # Pre-restart history: instance became metered and never closed.
    events_session.add_all(
        [
            _row(datetime(2026, 5, 26, 10, 0, 0), EVENT_TYPE_CREATED),
            _row(
                datetime(2026, 5, 26, 10, 0, 5),
                EVENT_TYPE_PHASE_TO_METERED,
                phase="Ready",
            ),
        ]
    )
    await events_session.commit()

    logger_ = ResourceEventLogger()
    with patch.object(rel, "async_session", lambda: _yield(events_session)):
        await logger_._warmup_state()
    assert logger_._instance_metered.get(1) is True
    assert 1 in logger_._instance_created

    # First post-restart status update (still Ready) must NOT re-emit anything.
    types = await _drive(logger_, [_evt(EventType.UPDATED, "Ready", rid=1)])
    assert EVENT_TYPE_PHASE_TO_METERED not in types
    assert EVENT_TYPE_CREATED not in types


@pytest.mark.asyncio
async def test_warmup_skips_deleted_resource(events_session):
    # Latest event is a delete → the resource is gone, don't track it.
    events_session.add_all(
        [
            _row(
                datetime(2026, 5, 26, 10, 0, 5),
                EVENT_TYPE_PHASE_TO_METERED,
                phase="Ready",
            ),
            _row(datetime(2026, 5, 26, 11, 0, 0), EVENT_TYPE_DELETED),
        ]
    )
    await events_session.commit()

    logger_ = ResourceEventLogger()
    with patch.object(rel, "async_session", lambda: _yield(events_session)):
        await logger_._warmup_state()
    assert 1 not in logger_._instance_metered
    assert 1 not in logger_._instance_created


@pytest.mark.asyncio
async def test_id_only_delete_closes_metered_instance():
    logger_ = ResourceEventLogger()
    with patch.object(logger_, "_write_event", new=AsyncMock()) as write_event:
        created = _evt(EventType.CREATED, "Ready", rid=1)
        created.data.creator_id = 11
        created.data.cluster_id = 3
        await logger_._handle_instance(created)
        await logger_._handle_instance(
            SimpleNamespace(
                type=EventType.DELETED,
                data={"id": 1},
                id=1,
                changed_fields={},
            )
        )

    calls = [call.kwargs for call in write_event.await_args_list]
    assert [c["event_type"] for c in calls] == [
        EVENT_TYPE_CREATED,
        EVENT_TYPE_PHASE_TO_METERED,
        EVENT_TYPE_PHASE_LEFT_METERED,
        EVENT_TYPE_DELETED,
    ]
    for close_call in calls[2:]:
        assert close_call["resource_type"] == RESOURCE_TYPE_GPU_INSTANCE
        assert close_call["resource_id"] == 1
        assert close_call["resource_name"] == "g1"
        assert close_call["consumer_principal_id"] == 5
        assert close_call["creator_id"] == 11
        assert close_call["cluster_id"] == 3
        assert close_call["spec_snapshot"] is None
    assert 1 not in logger_._instance_metered
    assert 1 not in logger_._instance_created
    assert 1 not in logger_._instance_metadata


@pytest.mark.asyncio
async def test_warmup_rehydrates_metadata_for_id_only_delete(events_session):
    events_session.add_all(
        [
            ResourceEvent(
                occurred_at=datetime(2026, 5, 26, 10, 0, 5),
                event_type=EVENT_TYPE_PHASE_TO_METERED,
                resource_type=RESOURCE_TYPE_GPU_INSTANCE,
                resource_id=1,
                resource_name="g11",
                consumer_principal_id=5,
                creator_id=9,
                cluster_id=2,
                phase="Ready",
            ),
            ResourceEvent(
                occurred_at=datetime(2026, 5, 26, 10, 1, 0),
                event_type=EVENT_TYPE_CREATED,
                resource_type=RESOURCE_TYPE_PERSISTENT_VOLUME,
                resource_id=88,
                resource_name="pv-data",
                consumer_principal_id=6,
                creator_id=10,
            ),
        ]
    )
    await events_session.commit()

    logger_ = ResourceEventLogger()
    with patch.object(rel, "async_session", lambda: _yield(events_session)):
        await logger_._warmup_state()

    with patch.object(logger_, "_write_event", new=AsyncMock()) as write_event:
        await logger_._handle_instance(
            SimpleNamespace(
                type=EventType.DELETED, data={"id": 1}, id=1, changed_fields={}
            )
        )
        await logger_._handle_volume(
            SimpleNamespace(
                type=EventType.DELETED, data={"id": 88}, id=88, changed_fields={}
            )
        )

    calls = [call.kwargs for call in write_event.await_args_list]
    assert [c["event_type"] for c in calls] == [
        EVENT_TYPE_PHASE_LEFT_METERED,
        EVENT_TYPE_DELETED,
        EVENT_TYPE_DELETED,
    ]
    assert calls[1]["resource_type"] == RESOURCE_TYPE_GPU_INSTANCE
    assert calls[1]["resource_name"] == "g11"
    assert calls[1]["consumer_principal_id"] == 5
    assert calls[1]["creator_id"] == 9
    assert calls[1]["cluster_id"] == 2
    assert calls[2]["resource_type"] == RESOURCE_TYPE_PERSISTENT_VOLUME
    assert calls[2]["resource_name"] == "pv-data"
    assert calls[2]["consumer_principal_id"] == 6
    assert calls[2]["creator_id"] == 10


@pytest.mark.asyncio
async def test_id_only_delete_recovers_metadata_from_db_after_failed_warmup(
    events_session,
):
    """If startup warmup failed (empty in-memory caches), an id-only DELETED
    recovers the latest non-deleted row from resource_events so open metering
    windows still close with full attribution, while already-deleted or unseen
    resources remain skipped."""
    events_session.add_all(
        [
            ResourceEvent(
                occurred_at=datetime(2026, 5, 26, 10, 0, 5),
                event_type=EVENT_TYPE_PHASE_TO_METERED,
                resource_type=RESOURCE_TYPE_GPU_INSTANCE,
                resource_id=1,
                resource_name="g11",
                consumer_principal_id=5,
                creator_id=9,
                cluster_id=2,
                phase="Ready",
            ),
            ResourceEvent(
                occurred_at=datetime(2026, 5, 26, 10, 0, 10),
                event_type=EVENT_TYPE_DELETED,
                resource_type=RESOURCE_TYPE_GPU_INSTANCE,
                resource_id=2,
                resource_name="g-gone",
                consumer_principal_id=5,
            ),
            ResourceEvent(
                occurred_at=datetime(2026, 5, 26, 10, 1, 0),
                event_type=EVENT_TYPE_CREATED,
                resource_type=RESOURCE_TYPE_PERSISTENT_VOLUME,
                resource_id=88,
                resource_name="pv-data",
                consumer_principal_id=6,
                creator_id=10,
            ),
        ]
    )
    await events_session.commit()

    # Deliberately skip _warmup_state() to simulate a startup DB error.
    logger_ = ResourceEventLogger()
    with (
        patch.object(rel, "async_session", lambda: _yield(events_session)),
        patch.object(logger_, "_write_event", new=AsyncMock()) as write_event,
    ):
        for rid in (1, 2, 999):
            await logger_._handle_instance(
                SimpleNamespace(
                    type=EventType.DELETED, data={"id": rid}, id=rid, changed_fields={}
                )
            )
        for rid in (88, 999):
            await logger_._handle_volume(
                SimpleNamespace(
                    type=EventType.DELETED, data={"id": rid}, id=rid, changed_fields={}
                )
            )

    calls = [call.kwargs for call in write_event.await_args_list]
    assert [(c["resource_id"], c["event_type"]) for c in calls] == [
        (1, EVENT_TYPE_PHASE_LEFT_METERED),
        (1, EVENT_TYPE_DELETED),
        (88, EVENT_TYPE_DELETED),
    ]
    assert calls[1]["resource_type"] == RESOURCE_TYPE_GPU_INSTANCE
    assert calls[1]["resource_name"] == "g11"
    assert calls[1]["consumer_principal_id"] == 5
    assert calls[1]["creator_id"] == 9
    assert calls[1]["cluster_id"] == 2
    assert calls[2]["resource_type"] == RESOURCE_TYPE_PERSISTENT_VOLUME
    assert calls[2]["resource_name"] == "pv-data"
    assert calls[2]["consumer_principal_id"] == 6
    assert calls[2]["creator_id"] == 10


@pytest.mark.asyncio
async def test_unseen_id_only_delete_is_skipped(events_session):
    logger_ = ResourceEventLogger()
    with (
        patch.object(rel, "async_session", lambda: _yield(events_session)),
        patch.object(logger_, "_write_event", new=AsyncMock()) as write_event,
    ):
        await logger_._handle_instance(
            SimpleNamespace(
                type=EventType.DELETED, data={"id": 999}, id=999, changed_fields={}
            )
        )

    write_event.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("commit_before_error", [False, True])
async def test_close_registration_retries_with_original_boundary(
    events_session, commit_before_error
):
    start = datetime(2026, 5, 26, 10)
    stop = datetime(2026, 5, 26, 10, 15)
    events_session.add(_row(start, EVENT_TYPE_PHASE_TO_METERED))
    await events_session.commit()
    writer = ResourceEventLogger()
    commit = events_session.commit
    attempts = 0

    @asynccontextmanager
    async def session_scope():
        try:
            yield events_session
        except Exception:
            await events_session.rollback()
            raise

    async def fail_first_commit():
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            if commit_before_error:
                await commit()
            else:
                await events_session.flush()
            raise OperationalError(None, None, Exception("connection unavailable"))
        await commit()

    sleeper = AsyncMock()
    with (
        patch.object(rel, "async_session", session_scope),
        patch.object(rel, "_utc_now", return_value=stop) as clock,
        patch.object(rel.asyncio, "sleep", sleeper),
        patch.object(events_session, "commit", fail_first_commit),
    ):
        await writer._write_event(
            resource_type=RESOURCE_TYPE_GPU_INSTANCE,
            resource_id=1,
            resource_name="g11",
            consumer_principal_id=None,
            creator_id=None,
            cluster_id=None,
            event_type=EVENT_TYPE_PHASE_LEFT_METERED,
            phase="Stopped",
        )

    clock.assert_called_once()
    sleeper.assert_awaited_once_with(1)
    closed = (
        await events_session.exec(
            select(ResourceEvent).where(
                ResourceEvent.event_type == EVENT_TYPE_PHASE_LEFT_METERED
            )
        )
    ).one()
    pending = (await events_session.exec(select(PendingResourceSettlement))).one()
    assert pending.close_event_id == closed.id
    assert pending.ended_at == closed.occurred_at


@pytest.mark.asyncio
async def test_pv_created_write_failure_can_recover_on_full_update(events_session):
    writer = ResourceEventLogger()
    original_write = writer._write_event
    failed = False

    async def fail_once(**kwargs):
        nonlocal failed
        if not failed and kwargs["event_type"] == EVENT_TYPE_CREATED:
            failed = True
            raise OperationalError(None, None, Exception("transient failure"))
        await original_write(**kwargs)

    volume = SimpleNamespace(
        id=42,
        name="pv",
        spec={"type_": "type", "capacity": "1Gi"},
        owner_principal_id=None,
        creator_id=None,
        cluster_id=None,
    )
    updated = SimpleNamespace(type=EventType.UPDATED, data=vars(volume), id=42)
    with (
        patch.object(writer, "_write_event", new=fail_once),
        patch.object(rel, "async_session", lambda: _yield(events_session)),
    ):
        with pytest.raises(OperationalError):
            await writer._handle_volume(updated)
        await writer._handle_volume(updated)
    created = (
        await events_session.exec(
            select(ResourceEvent).where(ResourceEvent.event_type == EVENT_TYPE_CREATED)
        )
    ).all()
    assert len(created) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "is_volume,repeat_opening",
    [(False, True), (False, False), (True, True)],
    ids=["instance-heartbeat", "instance-stop", "volume-heartbeat"],
)
async def test_opening_after_lost_commit_ack_keeps_original_boundary(
    events_session, is_volume, repeat_opening, caplog
):
    writer = ResourceEventLogger()
    handler = writer._handle_volume if is_volume else writer._handle_instance
    opening = EVENT_TYPE_CREATED if is_volume else EVENT_TYPE_PHASE_TO_METERED
    start = datetime(2026, 5, 26, 10)
    later = datetime(2026, 5, 26, 10, 5)
    stop = datetime(2026, 5, 26, 10, 15)
    commit = events_session.commit

    async def lose_opening_ack():
        await commit()
        raise OperationalError(None, None, Exception("connection lost after commit"))

    def event(kind, phase):
        value = _evt(kind, phase)
        value.data = vars(value.data)
        return value

    with (
        patch.object(rel, "async_session", lambda: _yield(events_session)),
        _patch_services({}, {}),
    ):
        with patch.object(events_session, "commit", side_effect=lose_opening_ack):
            await handler(event(EventType.UPDATED, "Running"), occurred_at=start)
        if repeat_opening:
            await handler(event(EventType.UPDATED, "Running"), occurred_at=later)
        closing_kind = EventType.DELETED if is_volume else EventType.UPDATED
        await handler(event(closing_kind, "Stopped"), occurred_at=stop)

    opened = (
        await events_session.exec(
            select(ResourceEvent).where(ResourceEvent.event_type == opening)
        )
    ).one()
    warnings = [
        r for r in caplog.records if "confirmed after commit error" in r.message
    ]
    assert len(warnings) == 1
    assert warnings[0].args == (
        opened.id,
        opening,
        opened.resource_type,
        opened.resource_id,
    )
    assert warnings[0].exc_info is None
    assert opened.occurred_at.replace(tzinfo=None) == start
    pending = (await events_session.exec(select(PendingResourceSettlement))).one()
    snapshot = ResourceEvent.model_validate(pending.open_event_snapshot)
    assert snapshot.id == opened.id
    assert snapshot.occurred_at.replace(tzinfo=None) == start


@pytest.mark.asyncio
async def test_rolled_back_opening_does_not_match_an_older_opening(events_session):
    start = datetime(2026, 5, 26, 10)
    events_session.add(_row(start, EVENT_TYPE_PHASE_TO_METERED))
    await events_session.commit()
    writer = ResourceEventLogger()

    async def rollback_opening():
        await events_session.rollback()
        raise OperationalError(None, None, Exception("opening rolled back"))

    with (
        patch.object(rel, "async_session", lambda: _yield(events_session)),
        _patch_services({}, {}),
        patch.object(events_session, "commit", side_effect=rollback_opening),
        pytest.raises(OperationalError, match="opening rolled back"),
    ):
        event = _evt(EventType.UPDATED, "Running")
        event.data = vars(event.data)
        await writer._handle_instance(event, occurred_at=start.replace(minute=15))
    assert not writer._instance_metered.get(1)


@pytest.mark.asyncio
async def test_close_boundary_is_not_delayed_by_another_resources_retry(monkeypatch):
    writer = ResourceEventLogger()
    first_stop = datetime(2026, 5, 26, 10, 15)
    second_stop = datetime(2026, 5, 26, 10, 16)
    recovered = datetime(2026, 5, 26, 10, 20)
    now = first_stop
    backoff_started = asyncio.Event()
    db_recovered = asyncio.Event()
    second_received = asyncio.Event()
    persisted = {}

    async def persist(*args, occurred_at, closing, retrying):
        resource_id = args[1]
        assert closing
        if resource_id == 1 and not db_recovered.is_set():
            raise OperationalError(None, None, Exception("connection unavailable"))
        persisted[resource_id] = occurred_at

    async def backoff(_delay):
        backoff_started.set()
        await db_recovered.wait()

    async def close(resource_id):
        if resource_id == 2:
            second_received.set()
        await writer._write_event(
            resource_type=RESOURCE_TYPE_GPU_INSTANCE,
            resource_id=resource_id,
            resource_name=f"g{resource_id}",
            consumer_principal_id=None,
            creator_id=None,
            cluster_id=None,
            event_type=EVENT_TYPE_PHASE_LEFT_METERED,
            phase="Stopped",
        )

    monkeypatch.setattr(rel, "_utc_now", lambda: now)
    monkeypatch.setattr(rel.asyncio, "sleep", backoff)
    monkeypatch.setattr(writer, "_persist_event", persist)
    async with asyncio.TaskGroup() as group:
        group.create_task(close(1))
        await asyncio.wait_for(backoff_started.wait(), timeout=5)
        now = second_stop
        group.create_task(close(2))
        await asyncio.wait_for(second_received.wait(), timeout=5)
        now = recovered
        db_recovered.set()

    assert persisted == {1: first_stop, 2: second_stop}
