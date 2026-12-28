"""Tests for ResourceEventLogger dedup — only metering-relevant transitions are
recorded, not every reconciler status heartbeat."""

import asyncio
from contextlib import asynccontextmanager, contextmanager, nullcontext, suppress
from datetime import datetime
from itertools import pairwise
from types import SimpleNamespace

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession
from unittest.mock import AsyncMock, patch

import gpustack.server.resource_event_logger as rel
from gpustack.server.bus import Event, EventBus, EventType
from gpustack.server.resource_event_logger import (
    ResourceEventLogger,
    _resolve_principals,
)
from gpustack.schemas.resource_events import (
    EVENT_TYPE_CREATED,
    EVENT_TYPE_DELETED,
    EVENT_TYPE_PHASE_LEFT_METERED,
    EVENT_TYPE_PHASE_TO_METERED,
    RESOURCE_TYPE_CPU_INSTANCE,
    RESOURCE_TYPE_GPU_INSTANCE,
    RESOURCE_TYPE_PERSISTENT_VOLUME,
    ResourceEvent,
    ResourceEventArchive,
)
from gpustack.utils.task import run_supervised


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


async def _warmup(logger_):
    await logger_._warmup_instances()
    await logger_._warmup_volumes()


@pytest_asyncio.fixture
async def events_session():
    engine = create_async_engine("sqlite+aiosqlite://")
    async with engine.begin() as conn:
        await conn.run_sync(ResourceEvent.__table__.create)
        await conn.run_sync(ResourceEventArchive.__table__.create)
    async with AsyncSession(engine) as s:
        yield s
    await engine.dispose()


def _row(
    occurred_at,
    event_type,
    rid=1,
    phase=None,
    *,
    event_id=None,
    resource_type=RESOURCE_TYPE_GPU_INSTANCE,
    archived=False,
):
    table = ResourceEventArchive if archived else ResourceEvent
    return table(
        id=event_id,
        occurred_at=occurred_at,
        event_type=event_type,
        resource_type=resource_type,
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
        await _warmup(logger_)
    assert logger_._instance_metered.get(1) is True
    assert 1 in logger_._instance_created

    # First post-restart status update (still Ready) must NOT re-emit anything.
    types = await _drive(logger_, [_evt(EventType.UPDATED, "Ready", rid=1)])
    assert EVENT_TYPE_PHASE_TO_METERED not in types
    assert EVENT_TYPE_CREATED not in types


@pytest.mark.asyncio
async def test_warmup_recovers_archived_active_resources(events_session):
    opened_at = datetime(2026, 5, 26, 10)
    events_session.add_all(
        [
            _row(
                opened_at,
                EVENT_TYPE_PHASE_TO_METERED,
                event_id=1,
                phase="Ready",
                archived=True,
            ),
            _row(
                opened_at,
                EVENT_TYPE_CREATED,
                event_id=2,
                resource_type=RESOURCE_TYPE_PERSISTENT_VOLUME,
                archived=True,
            ),
        ]
    )
    await events_session.commit()

    logger_ = ResourceEventLogger()
    with patch.object(rel, "async_session", lambda: _yield(events_session)):
        await _warmup(logger_)

    assert logger_._instance_metered == {1: True}
    assert logger_._instance_created == {1}
    assert logger_._volume_created == {1}
    assert await _drive(logger_, [_evt(EventType.UPDATED, "Ready", rid=1)]) == []


@pytest.mark.asyncio
async def test_warmup_uses_latest_event_across_archive_and_instance_types(
    events_session,
):
    opened_at = datetime(2026, 5, 26, 10)
    closed_at = datetime(2026, 5, 26, 11)
    events_session.add_all(
        [
            _row(opened_at, EVENT_TYPE_PHASE_TO_METERED, event_id=1),
            _row(
                closed_at,
                EVENT_TYPE_PHASE_LEFT_METERED,
                event_id=2,
                resource_type=RESOURCE_TYPE_CPU_INSTANCE,
                archived=True,
            ),
        ]
    )
    await events_session.commit()

    logger_ = ResourceEventLogger()
    with patch.object(rel, "async_session", lambda: _yield(events_session)):
        await _warmup(logger_)

    assert logger_._instance_metered == {1: False}
    assert logger_._instance_metadata[1]["resource_type"] == RESOURCE_TYPE_CPU_INSTANCE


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
        await _warmup(logger_)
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
        await _warmup(logger_)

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
@pytest.mark.parametrize("archived", [False, True], ids=["live", "archived"])
async def test_id_only_delete_recovers_metadata_missing_from_memory(
    events_session,
    archived,
):
    """With no metadata in memory, an id-only DELETED recovers the latest
    non-deleted lifecycle row so open metering windows still close with full
    attribution, while already-deleted or unseen resources remain skipped."""
    table = ResourceEventArchive if archived else ResourceEvent
    events_session.add_all(
        [
            table(
                id=1,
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
            table(
                id=2,
                occurred_at=datetime(2026, 5, 26, 10, 0, 10),
                event_type=EVENT_TYPE_DELETED,
                resource_type=RESOURCE_TYPE_GPU_INSTANCE,
                resource_id=2,
                resource_name="g-gone",
                consumer_principal_id=5,
            ),
            table(
                id=3,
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
@pytest.mark.parametrize(
    "latest_type,latest_event,expected_events",
    [
        (
            RESOURCE_TYPE_CPU_INSTANCE,
            EVENT_TYPE_PHASE_TO_METERED,
            [EVENT_TYPE_PHASE_LEFT_METERED, EVENT_TYPE_DELETED],
        ),
        (
            RESOURCE_TYPE_CPU_INSTANCE,
            EVENT_TYPE_PHASE_LEFT_METERED,
            [EVENT_TYPE_DELETED],
        ),
        (RESOURCE_TYPE_CPU_INSTANCE, EVENT_TYPE_DELETED, []),
        (RESOURCE_TYPE_PERSISTENT_VOLUME, EVENT_TYPE_CREATED, [EVENT_TYPE_DELETED]),
        (RESOURCE_TYPE_PERSISTENT_VOLUME, EVENT_TYPE_DELETED, []),
    ],
)
@pytest.mark.parametrize("location", ["archive", "live", "both"])
async def test_id_only_delete_fallback_uses_latest_lifecycle_event(
    events_session, latest_type, latest_event, expected_events, location
):
    at = datetime(2026, 5, 26, 10)
    is_volume = latest_type == RESOURCE_TYPE_PERSISTENT_VOLUME
    old_type = (
        RESOURCE_TYPE_PERSISTENT_VOLUME if is_volume else RESOURCE_TYPE_GPU_INSTANCE
    )
    opening = EVENT_TYPE_CREATED if is_volume else EVENT_TYPE_PHASE_TO_METERED
    events_session.add(
        _row(
            at, opening, event_id=1, resource_type=old_type, archived=location == "live"
        )
    )

    for archived in (False, True):
        if location != "both" and archived != (location == "archive"):
            continue
        event = _row(
            at, latest_event, event_id=2, resource_type=latest_type, archived=archived
        )
        event.resource_name = (
            "archive-copy" if archived and location == "both" else "latest"
        )
        event.consumer_principal_id = 42
        event.creator_id = 9
        if not is_volume:
            event.cluster_id = 7
        events_session.add(event)

    # Same numeric resource ID in a different family and a different resource
    # within the same family must not obscure the requested resource's history.
    events_session.add_all(
        [
            _row(
                at,
                EVENT_TYPE_DELETED,
                event_id=3,
                resource_type=(
                    RESOURCE_TYPE_GPU_INSTANCE
                    if is_volume
                    else RESOURCE_TYPE_PERSISTENT_VOLUME
                ),
                archived=True,
            ),
            _row(at, EVENT_TYPE_DELETED, rid=2, event_id=4, resource_type=latest_type),
        ]
    )
    await events_session.commit()

    logger_ = ResourceEventLogger()
    with (
        patch.object(rel, "async_session", lambda: _yield(events_session)),
        patch.object(logger_, "_write_event", new=AsyncMock()) as write_event,
    ):
        handler = logger_._handle_volume if is_volume else logger_._handle_instance
        await handler(
            SimpleNamespace(
                type=EventType.DELETED, data={"id": 1}, id=1, changed_fields={}
            )
        )

    calls = [call.kwargs for call in write_event.await_args_list]
    assert [c["event_type"] for c in calls] == expected_events
    for c in calls:
        assert c["resource_type"] == latest_type
        assert c["resource_id"] == 1
        assert c["resource_name"] == "latest"
        assert c["consumer_principal_id"] == 42
        assert c["creator_id"] == 9
        assert c["cluster_id"] == (None if is_volume else 7)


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


def _volume_evt(event_type, rid=88):
    volume = SimpleNamespace(
        id=rid, name="pv-data", owner_principal_id=6, creator_id=10
    )
    return SimpleNamespace(type=event_type, data=volume, id=rid, changed_fields={})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "volume,events,failing,expected",
    [
        (
            False,
            [_evt(EventType.CREATED, None), _evt(EventType.CREATED, None)],
            EVENT_TYPE_CREATED,
            [EVENT_TYPE_CREATED],
        ),
        (
            False,
            [_evt(EventType.UPDATED, "Ready"), _evt(EventType.UPDATED, "Ready")],
            EVENT_TYPE_PHASE_TO_METERED,
            [EVENT_TYPE_PHASE_TO_METERED],
        ),
        (
            False,
            [
                _evt(EventType.UPDATED, "Ready"),
                _evt(EventType.UPDATED, "Stopped"),
                _evt(EventType.UPDATED, "Stopped"),
            ],
            EVENT_TYPE_PHASE_LEFT_METERED,
            [EVENT_TYPE_PHASE_TO_METERED, EVENT_TYPE_PHASE_LEFT_METERED],
        ),
        (
            True,
            [_volume_evt(EventType.CREATED), _volume_evt(EventType.UPDATED)],
            EVENT_TYPE_CREATED,
            [EVENT_TYPE_CREATED],
        ),
    ],
    ids=[
        "instance-created",
        "phase-to-metered",
        "phase-left-metered",
        "volume-created",
    ],
)
async def test_next_event_writes_a_transition_whose_write_failed(
    volume, events, failing, expected
):
    """A guard changes only once its row is written, so after a write that
    raised, the subscription's next event for the resource writes it."""
    logger_ = ResourceEventLogger()
    failed = []
    written = []

    async def write_event(**kwargs):
        if kwargs["event_type"] == failing and not failed:
            failed.append(failing)
            raise OSError("database unavailable")
        written.append(kwargs["event_type"])

    handle = logger_._handle_volume if volume else logger_._handle_instance
    with patch.object(logger_, "_write_event", side_effect=write_event):
        for event in events:
            # The subscription logs a failed event and handles the next one.
            with suppress(OSError):
                await handle(event)

    assert failed == [failing]
    assert written == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "volume,events,expected",
    [
        (False, [_evt(EventType.CREATED, None)] * 2, EVENT_TYPE_CREATED),
        (False, [_evt(EventType.UPDATED, "Ready")] * 2, EVENT_TYPE_PHASE_TO_METERED),
        (
            True,
            [_volume_evt(EventType.CREATED), _volume_evt(EventType.UPDATED)],
            EVENT_TYPE_CREATED,
        ),
    ],
    ids=["instance-created", "phase-to-metered", "volume-created"],
)
async def test_committed_transition_is_not_written_again_after_a_failed_refresh(
    events_session, volume, events, expected
):
    """A guard is set once the transition's row is committed, so a step that
    fails after the commit does not make the next event write it again."""
    logger_ = ResourceEventLogger()
    handle = logger_._handle_volume if volume else logger_._handle_instance
    with (
        patch.object(rel, "async_session", lambda: _yield(events_session)),
        patch.object(rel, "_model_dump_safe", lambda obj: None),
        patch.object(events_session, "refresh", side_effect=OSError("lost")),
        _patch_services({}, {}),
    ):
        for event in events:
            with suppress(OSError):
                await handle(event)

    rows = (await events_session.exec(select(ResourceEvent))).all()
    assert [row.event_type for row in rows] == [expected]


@pytest.mark.asyncio
@pytest.mark.parametrize("restarted", ["instances", "volumes"])
async def test_warmup_keeps_the_other_subscriptions_guards(events_session, restarted):
    """A subscription restarts while the other one keeps writing, so its warmup
    read can miss rows the other one has just written. Each warmup therefore
    rebuilds only its own guards: the empty event log here stands for such a
    read, and the other subscription does not write its transitions again."""
    logger_ = ResourceEventLogger()
    with patch.object(logger_, "_write_event", new=AsyncMock()) as write_event:
        await logger_._handle_instance(_evt(EventType.CREATED, "Ready"))
        await logger_._handle_volume(_volume_evt(EventType.CREATED))
        with patch.object(rel, "async_session", lambda: _yield(events_session)):
            await getattr(logger_, f"_warmup_{restarted}")()
        write_event.reset_mock()

        if restarted == "instances":
            await logger_._handle_volume(_volume_evt(EventType.UPDATED))
        else:
            await logger_._handle_instance(_evt(EventType.UPDATED, "Ready"))

    write_event.assert_not_awaited()


@pytest.mark.asyncio
async def test_failed_warmup_read_is_retried_before_the_replay(events_session):
    """A failed warmup read propagates, so supervision retries the
    subscription and the live rows are replayed only once the guards hold what
    the event log holds."""
    events_session.add(
        _row(
            datetime(2026, 5, 26, 10),
            EVENT_TYPE_CREATED,
            rid=88,
            resource_type=RESOURCE_TYPE_PERSISTENT_VOLUME,
        )
    )
    await events_session.commit()
    logger_ = ResourceEventLogger()
    replayed = asyncio.Event()
    sessions = 0

    def session():
        nonlocal sessions
        sessions += 1
        if sessions == 1:
            raise OSError("database unavailable")
        return _yield(events_session)

    async def handle_volume(event):
        await original(event)
        replayed.set()

    original = logger_._handle_volume
    live_rows = AsyncMock(return_value=[_volume_evt(EventType.CREATED).data])
    with (
        patch.object(rel, "event_bus", EventBus()),
        patch.object(rel, "async_session", session),
        patch.object(rel.GPUInstancePersistentVolume, "all", live_rows),
        patch.object(logger_, "_handle_volume", side_effect=handle_volume),
        patch.object(logger_, "_write_event", new=AsyncMock()) as write_event,
    ):
        task = asyncio.create_task(
            run_supervised(
                "ResourceEventLogger(volumes)", logger_.start_volumes, initial_delay=0
            )
        )
        try:
            await asyncio.wait_for(replayed.wait(), timeout=2)
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    write_event.assert_not_awaited()
    # The failed warmup read, the retried one and the live rows' read.
    assert sessions == 3
    live_rows.assert_awaited_once()


async def _until(predicate, timeout=1):
    async def poll():
        while not predicate():
            await asyncio.sleep(0)

    await asyncio.wait_for(poll(), timeout)


@pytest.mark.asyncio
@pytest.mark.parametrize("volume", [False, True], ids=["instance", "volume"])
@pytest.mark.parametrize(
    "missed",
    ["warmup-failed", "snapshot-failed", "queued-during-snapshot"],
)
async def test_deletion_missed_by_the_subscription_is_written_once(volume, missed):
    """A deletion the subscription did not record is written once its next
    attempt finds the lifecycle open in the event log and the row gone:
    published while no subscriber was registered, or dropped with the queue of
    an attempt that failed. One queued while the live rows are read is not
    written a second time."""
    model = rel.GPUInstancePersistentVolume if volume else rel.GPUInstance
    topic = model.__name__.lower()
    if volume:
        rid, new_rid = 88, 90
        live = _volume_evt(EventType.CREATED).data
        new = _volume_evt(EventType.CREATED, rid=new_rid).data
        opened = ResourceEvent(
            resource_type=RESOURCE_TYPE_PERSISTENT_VOLUME,
            resource_id=rid,
            event_type=EVENT_TYPE_CREATED,
            resource_name="pv-data",
            consumer_principal_id=6,
            creator_id=10,
        )
        expected = [(rid, EVENT_TYPE_DELETED), (new_rid, EVENT_TYPE_CREATED)]
    else:
        rid, new_rid = 1, 2
        live = _evt(EventType.CREATED, "Ready").data
        new = _evt(EventType.CREATED, None, rid=new_rid).data
        opened = ResourceEvent(
            resource_type=RESOURCE_TYPE_GPU_INSTANCE,
            resource_id=rid,
            event_type=EVENT_TYPE_PHASE_TO_METERED,
            phase="Ready",
            resource_name="g1",
            consumer_principal_id=5,
        )
        expected = [
            (rid, EVENT_TYPE_PHASE_LEFT_METERED),
            (rid, EVENT_TYPE_DELETED),
            (new_rid, EVENT_TYPE_CREATED),
        ]

    bus = EventBus()
    event_log = {rid: opened}
    written = []
    warmup_failures = [OSError("database unavailable")] * (missed == "warmup-failed")

    async def latest_lifecycle_events(*args, **kwargs):
        if warmup_failures:
            raise warmup_failures.pop()
        return list(event_log.values())

    async def write_event(**kwargs):
        written.append((kwargs["resource_id"], kwargs["event_type"]))
        event_log[kwargs["resource_id"]] = ResourceEvent(
            resource_type=kwargs["resource_type"],
            resource_id=kwargs["resource_id"],
            event_type=kwargs["event_type"],
            phase=kwargs["phase"],
            resource_name=kwargs["resource_name"],
            consumer_principal_id=kwargs["consumer_principal_id"],
            creator_id=kwargs["creator_id"],
            cluster_id=kwargs["cluster_id"],
        )

    async def publish(event_type, data):
        await bus.publish(topic, Event(type=event_type, data=data))

    async def read_after_create():
        await publish(EventType.CREATED, new)
        return []

    async def read_after_delete():
        await publish(EventType.DELETED, live)
        return await read_after_create()

    async def fail_after_delete():
        await publish(EventType.DELETED, live)
        raise OSError("database unavailable")

    reads = {
        "warmup-failed": [read_after_create],
        "snapshot-failed": [fail_after_delete, read_after_create],
        "queued-during-snapshot": [read_after_delete],
    }[missed]

    async def all_rows(*args, **kwargs):
        return await reads.pop(0)()

    logger_ = ResourceEventLogger()
    start = logger_.start_volumes if volume else logger_.start_instances
    with (
        patch.object(rel, "event_bus", bus),
        patch.object(rel, "async_session", nullcontext),
        patch.object(rel, "latest_lifecycle_events", latest_lifecycle_events),
        patch.object(model, "all", side_effect=all_rows),
        patch.object(logger_, "_write_event", side_effect=write_event),
    ):
        if missed != "queued-during-snapshot":
            with pytest.raises(OSError):
                await start()
            # Published while no attempt is subscribed.
            await publish(EventType.DELETED, live)

        task = asyncio.create_task(start())
        try:
            await _until(lambda: (new_rid, EVENT_TYPE_CREATED) in written)
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    assert written == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "volume,opened,phase,state,failing,expected",
    [
        (
            False,
            EVENT_TYPE_PHASE_TO_METERED,
            "Stopped",
            "live",
            EVENT_TYPE_PHASE_LEFT_METERED,
            [EVENT_TYPE_PHASE_LEFT_METERED],
        ),
        (True, None, None, "live", EVENT_TYPE_CREATED, [EVENT_TYPE_CREATED]),
        (
            False,
            EVENT_TYPE_PHASE_TO_METERED,
            None,
            "gone",
            EVENT_TYPE_PHASE_LEFT_METERED,
            [EVENT_TYPE_PHASE_LEFT_METERED, EVENT_TYPE_DELETED],
        ),
        (
            False,
            EVENT_TYPE_PHASE_TO_METERED,
            None,
            "gone",
            EVENT_TYPE_DELETED,
            [EVENT_TYPE_PHASE_LEFT_METERED, EVENT_TYPE_DELETED],
        ),
        (
            True,
            EVENT_TYPE_CREATED,
            None,
            "gone",
            EVENT_TYPE_DELETED,
            [EVENT_TYPE_DELETED],
        ),
        (
            False,
            EVENT_TYPE_PHASE_TO_METERED,
            "Ready",
            "deleted",
            EVENT_TYPE_DELETED,
            [EVENT_TYPE_PHASE_LEFT_METERED, EVENT_TYPE_DELETED],
        ),
        (
            True,
            EVENT_TYPE_CREATED,
            None,
            "deleted",
            EVENT_TYPE_DELETED,
            [EVENT_TYPE_DELETED],
        ),
    ],
    ids=[
        "replayed-stopped-instance",
        "replayed-new-volume",
        "closed-instance-left-metered-failed",
        "closed-instance-deleted-failed",
        "closed-volume",
        "deleted-instance",
        "deleted-volume",
    ],
)
async def test_failed_write_is_retried_without_another_event(
    volume, opened, phase, state, failing, expected
):
    """A resource whose write failed is handled again from its current row, so
    its transition is written exactly once although no other event for it is
    published: a live row replayed on startup, the closing rows of a row found
    gone on startup, and a deletion the bus delivered. The subscription keeps
    running meanwhile."""
    model = rel.GPUInstancePersistentVolume if volume else rel.GPUInstance
    row = (_volume_evt(EventType.CREATED) if volume else _evt(None, phase)).data
    table = {} if state == "gone" else {row.id: row}
    event_log = []
    if opened is not None:
        event_log.append(
            ResourceEvent(
                resource_type=(
                    RESOURCE_TYPE_PERSISTENT_VOLUME
                    if volume
                    else RESOURCE_TYPE_GPU_INSTANCE
                ),
                resource_id=row.id,
                event_type=opened,
                resource_name=row.name,
                consumer_principal_id=row.owner_principal_id,
            )
        )
    failures = [failing]
    written = []

    async def write_event(**kwargs):
        assert kwargs["resource_id"] == row.id
        if kwargs["event_type"] in failures:
            failures.remove(kwargs["event_type"])
            raise OSError("database unavailable")
        written.append(kwargs["event_type"])

    async def all_by_ids(session, ids):
        return [table[rid] for rid in ids if rid in table]

    bus = EventBus()
    logger_ = ResourceEventLogger()
    start = logger_.start_volumes if volume else logger_.start_instances
    with (
        patch.object(rel, "event_bus", bus),
        patch.object(rel, "async_session", nullcontext),
        patch.object(rel, "latest_lifecycle_events", AsyncMock(return_value=event_log)),
        patch.object(model, "all", AsyncMock(return_value=list(table.values()))),
        patch.object(model, "all_by_ids", side_effect=all_by_ids),
        patch.object(ResourceEventLogger, "RETRY_DELAY", 0.01),
        patch.object(logger_, "_write_event", side_effect=write_event),
    ):
        task = asyncio.create_task(start())
        try:
            if state == "deleted":
                await _until(lambda: model.all.await_count == 1)
                table.clear()
                await bus.publish(
                    model.__name__.lower(), Event(type=EventType.DELETED, data=row)
                )
            await _until(lambda: written == expected)
            # Further retries would write the transition again.
            await asyncio.sleep(0.05)
            assert not task.done()
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    assert failures == []
    assert written == expected


@pytest.mark.asyncio
async def test_update_for_an_instance_whose_created_write_failed_writes_it_first():
    """An update for an instance whose handling failed is handled as CREATED,
    so the ``created`` row precedes the first phase row instead of following
    it once a retry writes it."""
    bus = EventBus()
    failures = [EVENT_TYPE_CREATED]
    written = []

    async def write_event(**kwargs):
        if kwargs["event_type"] in failures:
            failures.remove(kwargs["event_type"])
            raise OSError("database unavailable")
        written.append(kwargs["event_type"])

    logger_ = ResourceEventLogger()
    with (
        patch.object(rel, "event_bus", bus),
        patch.object(rel, "async_session", nullcontext),
        patch.object(rel, "latest_lifecycle_events", AsyncMock(return_value=[])),
        patch.object(rel.GPUInstance, "all", AsyncMock(return_value=[])),
        patch.object(rel.GPUInstance, "all_by_ids", AsyncMock()) as reread,
        patch.object(ResourceEventLogger, "RETRY_DELAY", 60),
        patch.object(logger_, "_write_event", side_effect=write_event),
    ):
        task = asyncio.create_task(logger_.start_instances())
        try:
            await _until(lambda: rel.GPUInstance.all.await_count == 1)
            for event_type, phase in (
                (EventType.CREATED, None),
                (EventType.UPDATED, "Ready"),
            ):
                event = Event(type=event_type, data=_evt(None, phase, rid=2).data)
                await bus.publish("gpuinstance", event)
            await _until(lambda: len(written) == 2)
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    assert written == [EVENT_TYPE_CREATED, EVENT_TYPE_PHASE_TO_METERED]
    reread.assert_not_awaited()


@pytest.mark.asyncio
async def test_failed_reread_is_retried_after_a_doubled_delay():
    """A retry whose read of the current rows fails keeps the resources for the
    next retry, which waits twice as long, so an unreachable database is not
    polled in a tight loop."""
    loop = asyncio.get_running_loop()
    volume = _volume_evt(EventType.CREATED).data
    failures = [EVENT_TYPE_CREATED]
    read_failures = [OSError("database unavailable")] * 2
    written = []
    attempts = []

    async def write_event(**kwargs):
        if kwargs["event_type"] in failures:
            attempts.append(loop.time())
            failures.remove(kwargs["event_type"])
            raise OSError("database unavailable")
        written.append(kwargs["event_type"])

    async def all_by_ids(session, ids):
        attempts.append(loop.time())
        if read_failures:
            raise read_failures.pop()
        return [volume]

    logger_ = ResourceEventLogger()
    model = rel.GPUInstancePersistentVolume
    with (
        patch.object(rel, "event_bus", EventBus()),
        patch.object(rel, "async_session", nullcontext),
        patch.object(rel, "latest_lifecycle_events", AsyncMock(return_value=[])),
        patch.object(model, "all", AsyncMock(return_value=[volume])),
        patch.object(model, "all_by_ids", side_effect=all_by_ids),
        patch.object(ResourceEventLogger, "RETRY_DELAY", 0.01),
        patch.object(logger_, "_write_event", side_effect=write_event),
    ):
        task = asyncio.create_task(logger_.start_volumes())
        try:
            await _until(lambda: written == [EVENT_TYPE_CREATED])
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    # The failed write, then two failed reads and the one that succeeded.
    assert len(attempts) == 4
    gaps = [later - earlier for earlier, later in pairwise(attempts)]
    for gap, delay in zip(gaps, (0.01, 0.02, 0.04), strict=True):
        assert gap >= delay - 0.001


def _opened(volume, row):
    """The event-log row that opens ``row``'s lifecycle: a volume's
    ``created``, or a metered instance's ``phase_to_metered``."""
    return ResourceEvent(
        resource_type=(
            RESOURCE_TYPE_PERSISTENT_VOLUME if volume else RESOURCE_TYPE_GPU_INSTANCE
        ),
        resource_id=row.id,
        event_type=EVENT_TYPE_CREATED if volume else EVENT_TYPE_PHASE_TO_METERED,
        resource_name=row.name,
        consumer_principal_id=row.owner_principal_id,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "volume,gone,failing",
    [
        (False, "deleted", None),
        (False, "deleted", EVENT_TYPE_PHASE_LEFT_METERED),
        (False, "deleted", EVENT_TYPE_DELETED),
        (True, "deleted", None),
        (True, "deleted", EVENT_TYPE_DELETED),
        (False, "on-startup", EVENT_TYPE_PHASE_LEFT_METERED),
        (True, "on-startup", EVENT_TYPE_DELETED),
    ],
    ids=[
        "instance-written",
        "instance-left-metered-failed",
        "instance-deleted-failed",
        "volume-written",
        "volume-deleted-failed",
        "instance-closed-on-startup-failed",
        "volume-closed-on-startup-failed",
    ],
)
async def test_update_delivered_after_a_deletion_is_skipped(volume, gone, failing):
    """The bus can deliver an update it read before a deletion after that
    deletion. The update neither replaces the retry of a deletion whose write
    failed nor reopens the deleted resource, so the closing rows are the only
    rows written, exactly once. This holds for a deletion the bus delivered
    and for the closing rows of a row found gone on startup."""
    model = rel.GPUInstancePersistentVolume if volume else rel.GPUInstance
    topic = model.__name__.lower()
    row = (_volume_evt(EventType.CREATED) if volume else _evt(None, "Ready")).data
    table = {} if gone == "on-startup" else {row.id: row}
    expected = (
        [EVENT_TYPE_DELETED]
        if volume
        else [EVENT_TYPE_PHASE_LEFT_METERED, EVENT_TYPE_DELETED]
    )
    bus = EventBus()
    stale = [Event(type=EventType.UPDATED, data=row)]
    failures = [failing] if failing else []
    written = []

    async def write_event(**kwargs):
        # The replay writes nothing, so this is the first closing write: the
        # update is delivered while the deletion is being written.
        if stale:
            await bus.publish(topic, stale.pop())
        if kwargs["event_type"] in failures:
            failures.remove(kwargs["event_type"])
            raise OSError("database unavailable")
        written.append(kwargs["event_type"])

    async def all_by_ids(session, ids):
        return [table[rid] for rid in ids if rid in table]

    logger_ = ResourceEventLogger()
    start = logger_.start_volumes if volume else logger_.start_instances
    with (
        patch.object(rel, "event_bus", bus),
        patch.object(rel, "async_session", nullcontext),
        patch.object(
            rel,
            "latest_lifecycle_events",
            AsyncMock(return_value=[_opened(volume, row)]),
        ),
        patch.object(model, "all", AsyncMock(return_value=list(table.values()))),
        patch.object(model, "all_by_ids", side_effect=all_by_ids),
        patch.object(ResourceEventLogger, "RETRY_DELAY", 0.01),
        patch.object(logger_, "_write_event", side_effect=write_event),
    ):
        task = asyncio.create_task(start())
        try:
            if gone == "deleted":
                await _until(lambda: model.all.await_count == 1)
                table.clear()
                await bus.publish(topic, Event(type=EventType.DELETED, data=row))
            await _until(lambda: len(written) >= len(expected))
            # A handled update or a further retry would write another row.
            await asyncio.sleep(0.05)
            assert not task.done()
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    assert stale == []
    assert failures == []
    assert written == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("volume", [False, True], ids=["instance", "volume"])
async def test_failed_metadata_lookup_keeps_the_deletion_pending(volume):
    """An id-only deletion of a resource whose metadata is not in memory looks
    it up in the event log. When its first closing write fails and the lookup
    on the next retry fails too, the deletion stays pending instead of being
    skipped as one of an unseen resource, so a later retry writes the closing
    rows exactly once without another event."""
    model = rel.GPUInstancePersistentVolume if volume else rel.GPUInstance
    topic = model.__name__.lower()
    row = (_volume_evt(EventType.CREATED) if volume else _evt(None, "Ready")).data
    expected = (
        [EVENT_TYPE_DELETED]
        if volume
        else [EVENT_TYPE_PHASE_LEFT_METERED, EVENT_TYPE_DELETED]
    )
    event_log = [_opened(volume, row)]
    failures = [expected[0]]
    lookups = []
    written = []

    async def latest_lifecycle_events(*args, resource_id=None, **kwargs):
        if resource_id is None:
            # The warmup read the event log before the lifecycle was opened.
            return []
        lookups.append(resource_id)
        if len(lookups) == 2:
            raise OSError("database unavailable")
        return list(event_log)

    async def write_event(**kwargs):
        if kwargs["event_type"] in failures:
            failures.remove(kwargs["event_type"])
            raise OSError("database unavailable")
        written.append(kwargs["event_type"])
        event_log[:] = [
            ResourceEvent(
                resource_type=kwargs["resource_type"],
                resource_id=kwargs["resource_id"],
                event_type=kwargs["event_type"],
                resource_name=kwargs["resource_name"],
                consumer_principal_id=kwargs["consumer_principal_id"],
            )
        ]

    bus = EventBus()
    logger_ = ResourceEventLogger()
    start = logger_.start_volumes if volume else logger_.start_instances
    with (
        patch.object(rel, "event_bus", bus),
        patch.object(rel, "async_session", nullcontext),
        patch.object(rel, "latest_lifecycle_events", latest_lifecycle_events),
        patch.object(model, "all", AsyncMock(return_value=[])),
        patch.object(model, "all_by_ids", AsyncMock(return_value=[])),
        patch.object(ResourceEventLogger, "RETRY_DELAY", 0.01),
        patch.object(logger_, "_write_event", side_effect=write_event),
    ):
        task = asyncio.create_task(start())
        try:
            await _until(lambda: model.all.await_count == 1)
            await bus.publish(topic, Event(type=EventType.DELETED, data={"id": row.id}))
            await _until(lambda: written == expected)
            # A further retry would look the resource up again.
            await asyncio.sleep(0.05)
            assert not task.done()
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    assert failures == []
    assert written == expected
    # The lookup that found the lifecycle, the failed one, and the retry's.
    assert lookups == [row.id] * 3
