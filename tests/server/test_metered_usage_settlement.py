import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock

import pytest
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.schemas.metered_usage import MeteredUsage, MeteredUsageArchive
from gpustack.schemas.resource_events import (
    EVENT_TYPE_CREATED,
    EVENT_TYPE_DELETED,
    EVENT_TYPE_PHASE_LEFT_METERED,
    EVENT_TYPE_PHASE_TO_METERED,
    RESOURCE_TYPE_CPU_INSTANCE,
    RESOURCE_TYPE_GPU_INSTANCE,
    RESOURCE_TYPE_PERSISTENT_VOLUME,
    PendingResourceSettlement,
    ResourceEvent,
    ResourceEventArchive,
)
from gpustack.server import (
    resource_event_logger,
    resource_usage_collector,
    storage_usage_collector,
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "resource_type",
    [
        RESOURCE_TYPE_GPU_INSTANCE,
        RESOURCE_TYPE_CPU_INSTANCE,
        RESOURCE_TYPE_PERSISTENT_VOLUME,
    ],
)
@pytest.mark.parametrize(
    "retry",
    [
        "replay",
        "tick",
        "reopen",
        "seal",
        "restart",
        "restart_reopen",
        "archived",
        "legacy_archive",
    ],
)
async def test_close_recovers_unsettled_usage_after_commit_failure(  # noqa: C901
    monkeypatch, resource_type: str, retry: str
) -> None:
    start = datetime(2026, 5, 26, 10)
    checkpoint = start + timedelta(minutes=10)
    ended = start + timedelta(minutes=15)
    reopened_at = ended + timedelta(minutes=5)
    if retry in ("archived", "legacy_archive"):
        checkpoint = start + timedelta(hours=1)
        ended += timedelta(hours=1)
        reopened_at += timedelta(hours=1)
    if resource_type == RESOURCE_TYPE_PERSISTENT_VOLUME:
        module = storage_usage_collector
        collector = module.StorageUsageCollector()
        monkeypatch.setattr(
            module, "_resolve_storage_category", AsyncMock(return_value="nfs")
        )
        snapshot = {"spec": {"type_": "test-storage", "capacity": "1Gi"}}
        open_event, close_event = EVENT_TYPE_CREATED, EVENT_TYPE_DELETED
        units_per_second = 1024
    else:
        module = resource_usage_collector
        collector = module.ResourceUsageCollector()
        resources = {"cpu": "2", "ram": "4Gi"}
        if resource_type == RESOURCE_TYPE_GPU_INSTANCE:
            resources["accelerator"] = "1"
        snapshot = {"spec": {"type_": "test-instance", "resources": resources}}
        open_event, close_event = (
            EVENT_TYPE_PHASE_TO_METERED,
            EVENT_TYPE_PHASE_LEFT_METERED,
        )
        units_per_second = 1

    def event(kind: str, when: datetime) -> ResourceEvent:
        return ResourceEvent(
            resource_type=resource_type,
            resource_id=1,
            resource_name="test-resource",
            event_type=kind,
            occurred_at=when,
            spec_snapshot=snapshot,
        )

    engine = create_async_engine("sqlite+aiosqlite://")
    fail_next_commit = False
    commit_error = SQLAlchemyError("settlement commit failed")

    @asynccontextmanager
    async def metering_session():
        async with AsyncSession(engine) as session:
            commit = session.commit

            async def commit_with_failure() -> None:
                nonlocal fail_next_commit
                if fail_next_commit:
                    fail_next_commit = False
                    raise commit_error
                await commit()

            with monkeypatch.context() as patch:
                patch.setattr(session, "commit", commit_with_failure)
                yield session

    async def quantities() -> list[int]:
        async with AsyncSession(engine) as session:
            return list((await session.exec(select(MeteredUsage.quantity))).all())

    try:
        async with engine.begin() as connection:
            await connection.run_sync(MeteredUsage.__table__.create)
            await connection.run_sync(MeteredUsageArchive.__table__.create)
            await connection.run_sync(PendingResourceSettlement.__table__.create)
            await connection.run_sync(ResourceEvent.__table__.create)
            await connection.run_sync(ResourceEventArchive.__table__.create)
        monkeypatch.setattr(module, "async_session", metering_session)
        monkeypatch.setattr(module, "_utc_now", lambda: checkpoint)
        await collector._handle_event(event(open_event, start))
        await collector._tick_once()
        assert await quantities() == [
            int((checkpoint - start).total_seconds()) * units_per_second
        ]

        closing = event(close_event, ended)
        if retry in ("restart", "restart_reopen", "archived", "legacy_archive"):
            async with AsyncSession(engine) as session:
                session.add(event(open_event, start))
                await session.commit()
            close_registered = asyncio.Event()
            allow_commit = asyncio.Event()

            async def snapshot_for_close(session, opening):
                close_registered.set()
                await allow_commit.wait()
                return await snapshot_source.snapshot_for_close(session, opening)

            snapshot_source = collector
            if retry in ("archived", "legacy_archive"):
                # The new collector has no in-memory cursor for the archived hour.
                async with AsyncSession(engine) as session:
                    row = (await session.exec(select(MeteredUsage))).one()
                    archived = MeteredUsageArchive.model_validate(row)
                    archived.sealed_at = checkpoint if retry == "archived" else None
                    if retry == "legacy_archive":
                        archived.quantity = 600 * units_per_second
                        archived.settled_until = start + timedelta(minutes=10)
                    session.add(archived)
                    await session.delete(row)
                    await session.commit()
                snapshot_source = type(collector)()
                collector = snapshot_source

            writer = resource_event_logger.ResourceEventLogger(
                collector._lock,
                collector._lock,
                snapshot_instance=snapshot_for_close,
                snapshot_volume=snapshot_for_close,
            )
            monkeypatch.setattr(
                resource_event_logger, "async_session", metering_session
            )
            monkeypatch.setattr(resource_event_logger, "_utc_now", lambda: ended)
            closing_task = asyncio.create_task(
                writer._write_event(
                    resource_type=resource_type,
                    resource_id=1,
                    resource_name="test-resource",
                    consumer_principal_id=None,
                    creator_id=None,
                    cluster_id=None,
                    event_type=close_event,
                    phase=None,
                    spec_snapshot=snapshot,
                )
            )
            await asyncio.wait_for(close_registered.wait(), timeout=5)
            entered_tick = asyncio.Event()

            async def tick():
                entered_tick.set()
                await collector._tick_once()

            monkeypatch.setattr(module, "_utc_now", lambda: reopened_at)
            tick_task = asyncio.create_task(tick())
            try:
                await asyncio.wait_for(entered_tick.wait(), timeout=5)
                assert not tick_task.done()
            finally:
                allow_commit.set()
                await closing_task
                fail_next_commit = True
                await tick_task
            assert not fail_next_commit
            assert await quantities() == (
                []
                if retry in ("archived", "legacy_archive")
                else [600 * units_per_second]
            )
            async with AsyncSession(engine) as session:
                pending = (await session.exec(select(PendingResourceSettlement))).one()
                assert pending.window_snapshot is not None
                if retry == "restart_reopen":
                    session.add(event(open_event, reopened_at))
                    await session.commit()
            if resource_type == RESOURCE_TYPE_PERSISTENT_VOLUME and retry == "restart":
                monkeypatch.setattr(
                    module, "_resolve_storage_category", AsyncMock(return_value=None)
                )
        else:
            fail_next_commit = True
            with pytest.raises(SQLAlchemyError, match="settlement commit failed"):
                await collector._handle_event(closing)
            assert not fail_next_commit

        expected_seconds = 900
        if retry == "tick":
            monkeypatch.setattr(
                module, "_utc_now", lambda: ended + timedelta(minutes=5)
            )
            await collector._tick_once()
        elif retry in ("restart", "restart_reopen", "archived", "legacy_archive"):
            collector = type(collector)()
            if resource_type == RESOURCE_TYPE_PERSISTENT_VOLUME:
                await collector._reconcile_open_volumes()
            else:
                await collector._reconcile_open_windows()
            if retry == "restart_reopen":
                monkeypatch.setattr(
                    module, "_utc_now", lambda: reopened_at + timedelta(minutes=5)
                )
                expected_seconds += 300
            else:
                monkeypatch.setattr(module, "_utc_now", lambda: reopened_at)
            await collector._tick_once()
        elif retry == "reopen":
            reopened = ended + timedelta(minutes=5)
            await collector._handle_event(event(open_event, reopened))
            second_close = event(close_event, reopened + timedelta(minutes=5))
            fail_next_commit = True
            with pytest.raises(SQLAlchemyError, match="settlement commit failed"):
                await collector._handle_event(second_close)
            assert await quantities() == [900 * units_per_second]
            monkeypatch.setattr(
                module, "_utc_now", lambda: reopened + timedelta(minutes=10)
            )
            await collector._tick_once()
            expected_seconds += 300
        elif retry == "seal":
            monkeypatch.setattr(module, "_utc_now", lambda: ended + timedelta(days=1))
            fail_next_commit = True
            await collector._tick_once()
            async with AsyncSession(engine) as session:
                row = (await session.exec(select(MeteredUsage))).one()
                assert row.sealed_at is None
            await collector._tick_once()
        else:
            await collector._handle_event(closing)
        assert await quantities() == [expected_seconds * units_per_second]
        if retry in ("restart", "restart_reopen", "archived", "legacy_archive"):
            async with AsyncSession(engine) as session:
                assert not (await session.exec(select(PendingResourceSettlement))).all()
                if retry in ("archived", "legacy_archive"):
                    archived_row = (
                        await session.exec(select(MeteredUsageArchive))
                    ).one()
                    assert archived_row.quantity == 3600 * units_per_second
        else:
            await collector._handle_event(closing)
        await collector._tick_once()
        assert await quantities() == [expected_seconds * units_per_second]
    finally:
        await engine.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('module', 'collector_class', 'resource_type', 'opening', 'closing'),
    [
        (
            resource_usage_collector,
            'ResourceUsageCollector',
            RESOURCE_TYPE_CPU_INSTANCE,
            EVENT_TYPE_PHASE_TO_METERED,
            EVENT_TYPE_PHASE_LEFT_METERED,
        ),
        (
            storage_usage_collector,
            'StorageUsageCollector',
            RESOURCE_TYPE_PERSISTENT_VOLUME,
            EVENT_TYPE_CREATED,
            EVENT_TYPE_DELETED,
        ),
    ],
)
async def test_start_ignores_buffered_history_but_accepts_live_events(
    monkeypatch, module, collector_class, resource_type, opening, closing
):
    from types import SimpleNamespace
    from unittest.mock import Mock

    collector = getattr(module, collector_class)()
    engine = create_async_engine('sqlite+aiosqlite://')
    queue = asyncio.Queue()
    handled = asyncio.Event()
    snapshot = {
        'spec': {
            'type_': 'test-storage',
            'capacity': '1Gi',
            'resources': {'cpu': '2', 'ram': '4Gi'},
        }
    }

    def event(event_id, kind):
        return ResourceEvent(
            id=event_id,
            resource_id=1,
            resource_type=resource_type,
            resource_name='test',
            event_type=kind,
            occurred_at=datetime(2026, 5, 26, 10, event_id),
            spec_snapshot=snapshot,
        )

    old_open, old_close, new_open = (
        event(1, opening),
        event(2, closing),
        event(3, opening),
    )
    subscriber = SimpleNamespace(receive=queue.get)
    bus = SimpleNamespace(subscribe=Mock(return_value=subscriber), unsubscribe=Mock())
    handle = collector._handle_event

    async def record(evt):
        await handle(evt)
        handled.set()

    async def tick():
        assert bus.subscribe.called
        assert not collector._open
        queue.put_nowait(SimpleNamespace(data=old_open))
        async with AsyncSession(engine, expire_on_commit=False) as session:
            session.add(new_open)
            await session.commit()
        queue.put_nowait(SimpleNamespace(data=new_open))
        await asyncio.wait_for(handled.wait(), timeout=5)
        await asyncio.Future()

    try:
        async with engine.begin() as connection:
            await connection.run_sync(ResourceEvent.__table__.create)
            await connection.run_sync(ResourceEventArchive.__table__.create)
            await connection.run_sync(PendingResourceSettlement.__table__.create)
        async with AsyncSession(engine, expire_on_commit=False) as session:
            session.add_all([old_open, old_close])
            await session.commit()
        monkeypatch.setattr(module, 'async_session', lambda: AsyncSession(engine))
        monkeypatch.setattr(module, 'event_bus', bus)
        monkeypatch.setattr(collector, '_handle_event', AsyncMock(side_effect=record))
        monkeypatch.setattr(collector, '_run_tick', tick)
        task = asyncio.create_task(collector.start())
        try:
            await asyncio.wait_for(handled.wait(), timeout=5)
            collector._handle_event.assert_awaited_once_with(new_open)
            assert 1 in collector._open
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            bus.unsubscribe.assert_called_once_with('resourceevent', subscriber)
    finally:
        await engine.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('module', 'collector_class', 'resource_type', 'opening'),
    [
        (
            resource_usage_collector,
            'ResourceUsageCollector',
            RESOURCE_TYPE_CPU_INSTANCE,
            EVENT_TYPE_PHASE_TO_METERED,
        ),
        (
            storage_usage_collector,
            'StorageUsageCollector',
            RESOURCE_TYPE_PERSISTENT_VOLUME,
            EVENT_TYPE_CREATED,
        ),
    ],
)
async def test_opening_notification_retries_after_transient_validation_failure(
    monkeypatch, module, collector_class, resource_type, opening
):
    """A failed opening check remains queued until the next collector tick."""
    collector = getattr(module, collector_class)()
    event = ResourceEvent(
        id=1,
        resource_id=7,
        resource_type=resource_type,
        resource_name='retry-resource',
        event_type=opening,
        occurred_at=datetime(2026, 5, 26, 10),
        spec_snapshot={
            'spec': {
                'type_': 'test-storage',
                'capacity': '1Gi',
                'resources': {'cpu': '2', 'ram': '4Gi'},
            }
        },
    )
    validation = AsyncMock(side_effect=[RuntimeError('transient'), True])
    engine = create_async_engine('sqlite+aiosqlite://')
    async with engine.begin() as connection:
        await connection.run_sync(ResourceEvent.__table__.create)
        await connection.run_sync(ResourceEventArchive.__table__.create)
    monkeypatch.setattr(module, 'async_session', lambda: AsyncSession(engine))
    monkeypatch.setattr(module, '_is_current_opening', validation)
    monkeypatch.setattr(
        collector, '_drain_pending_locked', AsyncMock(return_value=set())
    )
    monkeypatch.setattr(collector, '_seal_due', AsyncMock())
    monkeypatch.setattr(collector, '_settle_locked', AsyncMock())
    monkeypatch.setattr(module, '_utc_now', lambda: event.occurred_at)

    with pytest.raises(RuntimeError, match='transient'):
        await collector._handle_event(event)
    assert collector._open_retries[7] is event
    await collector._tick_once()

    assert validation.await_count == 2
    assert 7 not in collector._open_retries
    assert 7 in collector._open
    collector._settle_locked.assert_awaited_once()
    await engine.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('module', 'collector_class', 'resource_type', 'opening'),
    [
        (
            resource_usage_collector,
            'ResourceUsageCollector',
            RESOURCE_TYPE_CPU_INSTANCE,
            EVENT_TYPE_PHASE_TO_METERED,
        ),
        (
            storage_usage_collector,
            'StorageUsageCollector',
            RESOURCE_TYPE_PERSISTENT_VOLUME,
            EVENT_TYPE_CREATED,
        ),
    ],
)
async def test_stale_opening_retry_does_not_reopen_after_close(
    monkeypatch, module, collector_class, resource_type, opening
):
    """A queued opening is discarded when persistence reports a later close."""
    collector = getattr(module, collector_class)()
    event = ResourceEvent(
        id=1,
        resource_id=8,
        resource_type=resource_type,
        resource_name='closed-resource',
        event_type=opening,
        occurred_at=datetime(2026, 5, 26, 10),
        spec_snapshot={
            'spec': {
                'type_': 'test-storage',
                'capacity': '1Gi',
                'resources': {'cpu': '2', 'ram': '4Gi'},
            }
        },
    )
    validation = AsyncMock(side_effect=[RuntimeError('transient'), False])
    engine = create_async_engine('sqlite+aiosqlite://')
    async with engine.begin() as connection:
        await connection.run_sync(ResourceEvent.__table__.create)
        await connection.run_sync(ResourceEventArchive.__table__.create)
    monkeypatch.setattr(module, 'async_session', lambda: AsyncSession(engine))
    monkeypatch.setattr(module, '_is_current_opening', validation)
    monkeypatch.setattr(
        collector, '_drain_pending_locked', AsyncMock(return_value=set())
    )
    monkeypatch.setattr(collector, '_seal_due', AsyncMock())
    monkeypatch.setattr(collector, '_settle_locked', AsyncMock())
    monkeypatch.setattr(module, '_utc_now', lambda: event.occurred_at)

    with pytest.raises(RuntimeError, match='transient'):
        await collector._handle_event(event)
    await collector._tick_once()

    assert validation.await_count == 2
    assert 8 not in collector._open_retries
    assert 8 not in collector._open
    collector._settle_locked.assert_not_awaited()
    await engine.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("category", [None, "nfs"])
async def test_close_snapshot_resolves_cached_volume_category(monkeypatch, category):
    module = storage_usage_collector
    collector = module.StorageUsageCollector()
    opening = ResourceEvent(
        id=1,
        resource_type=RESOURCE_TYPE_PERSISTENT_VOLUME,
        event_type=EVENT_TYPE_CREATED,
        resource_id=1,
        resource_name="volume",
        occurred_at=datetime(2026, 5, 26, 10),
        spec_snapshot={"spec": {"type_": "test-storage", "capacity": "1Gi"}},
    )
    collector._open[1] = module._open_volume_from_event(opening)
    resolve = AsyncMock(return_value=category)
    monkeypatch.setattr(module, "_resolve_storage_category", resolve)
    snapshot = await collector.snapshot_for_close(None, opening)
    assert snapshot["storage_category"] == category
    resolve.assert_awaited_once()


@pytest.mark.asyncio
async def test_volume_tail_waits_for_billing_category(monkeypatch):
    module = storage_usage_collector
    start = datetime(2026, 5, 26, 10)
    opening = ResourceEvent(
        id=1,
        resource_type=RESOURCE_TYPE_PERSISTENT_VOLUME,
        event_type=EVENT_TYPE_CREATED,
        resource_id=1,
        resource_name="volume",
        occurred_at=start,
        spec_snapshot={"spec": {"type_": "test-storage", "capacity": "1Gi"}},
    )
    closing = ResourceEvent(
        id=2,
        resource_type=opening.resource_type,
        resource_id=opening.resource_id,
        resource_name=opening.resource_name,
        event_type=EVENT_TYPE_DELETED,
        occurred_at=start + timedelta(minutes=15),
    )
    engine = create_async_engine("sqlite+aiosqlite://")
    resolve = AsyncMock(side_effect=[None, "nfs"])
    monkeypatch.setattr(module, "_resolve_storage_category", resolve)
    monkeypatch.setattr(module, "async_session", lambda: AsyncSession(engine))
    collector = module.StorageUsageCollector()
    try:
        async with engine.begin() as connection:
            for model in (MeteredUsage, MeteredUsageArchive, PendingResourceSettlement):
                await connection.run_sync(model.__table__.create)
        async with AsyncSession(engine) as session:
            session.add(
                PendingResourceSettlement(
                    close_event_id=closing.id,
                    meter_key=module.METER_STORAGE_CAPACITY,
                    resource_id=opening.resource_id,
                    ended_at=closing.occurred_at,
                    open_event_snapshot=opening.model_dump(mode="json"),
                )
            )
            await session.commit()
        await collector._handle_event(closing)
        async with AsyncSession(engine) as session:
            assert await session.get(PendingResourceSettlement, closing.id)
            assert not (await session.exec(select(MeteredUsage))).all()
        await collector._handle_event(closing)
        await collector._handle_event(closing)
        async with AsyncSession(engine) as session:
            assert await session.get(PendingResourceSettlement, closing.id) is None
            assert (await session.exec(select(MeteredUsage.quantity))).one() == 921600
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_pending_close_settles_hot_bucket_alongside_sealed_archive(monkeypatch):
    module = storage_usage_collector
    bucket_start = datetime(2026, 5, 26, 10)
    opened_at = bucket_start + timedelta(minutes=20)
    checkpoint = opened_at + timedelta(minutes=10)
    ended_at = checkpoint + timedelta(minutes=5)
    opening = ResourceEvent(
        id=2,
        resource_type=RESOURCE_TYPE_PERSISTENT_VOLUME,
        event_type=EVENT_TYPE_CREATED,
        resource_id=1,
        resource_name="volume",
        occurred_at=opened_at,
        spec_snapshot={"spec": {"type_": "test-storage", "capacity": "1Gi"}},
    )
    closing = ResourceEvent(
        id=3,
        resource_type=opening.resource_type,
        resource_id=opening.resource_id,
        resource_name=opening.resource_name,
        event_type=EVENT_TYPE_DELETED,
        occurred_at=ended_at,
    )
    engine = create_async_engine("sqlite+aiosqlite://")
    monkeypatch.setattr(module, "async_session", lambda: AsyncSession(engine))
    monkeypatch.setattr(
        module, "_resolve_storage_category", AsyncMock(return_value="nfs")
    )
    try:
        async with engine.begin() as connection:
            for model in (MeteredUsage, MeteredUsageArchive, PendingResourceSettlement):
                await connection.run_sync(model.__table__.create)
        collector = module.StorageUsageCollector()
        window = module._open_volume_from_event(opening)
        assert await collector._settle_locked(window, checkpoint)
        async with AsyncSession(engine) as session:
            hot = (await session.exec(select(MeteredUsage))).one()
            assert hot.quantity == 600 * 1024
            archive = MeteredUsageArchive.model_validate(hot)
            archive.id = 99
            archive.settled_until = bucket_start + timedelta(minutes=10)
            archive.sealed_at = bucket_start + timedelta(hours=1)
            session.add(archive)
            session.add(
                PendingResourceSettlement(
                    close_event_id=closing.id,
                    meter_key=module.METER_STORAGE_CAPACITY,
                    resource_id=opening.resource_id,
                    ended_at=ended_at,
                    open_event_snapshot=opening.model_dump(mode="json"),
                )
            )
            await session.commit()

        restarted = module.StorageUsageCollector()
        await restarted._handle_event(closing)
        await restarted._handle_event(closing)

        async with AsyncSession(engine) as session:
            assert await session.get(PendingResourceSettlement, closing.id) is None
            hot = (await session.exec(select(MeteredUsage))).one()
            assert hot.quantity == 900 * 1024
            assert hot.settled_until == ended_at.replace(tzinfo=timezone.utc)
            archive = (await session.exec(select(MeteredUsageArchive))).one()
            assert archive.quantity == 600 * 1024
            bucket_utc = bucket_start.replace(tzinfo=timezone.utc)
            assert archive.settled_until == bucket_utc + timedelta(minutes=10)
            assert archive.sealed_at == bucket_utc + timedelta(hours=1)
    finally:
        await engine.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("is_volume", [False, True], ids=["instance", "volume"])
async def test_startup_reconciles_latest_lifecycle_across_archive(
    monkeypatch, is_volume
):
    if is_volume:
        module = storage_usage_collector
        collector = module.StorageUsageCollector()
        reconcile = collector._reconcile_open_volumes
        resource_type, opened, closed = (
            RESOURCE_TYPE_PERSISTENT_VOLUME,
            EVENT_TYPE_CREATED,
            EVENT_TYPE_DELETED,
        )
    else:
        module = resource_usage_collector
        collector = module.ResourceUsageCollector()
        reconcile = collector._reconcile_open_windows
        resource_type, opened, closed = (
            RESOURCE_TYPE_CPU_INSTANCE,
            EVENT_TYPE_PHASE_TO_METERED,
            EVENT_TYPE_PHASE_LEFT_METERED,
        )
    start = datetime(2026, 5, 26, 10)

    def event(table, event_id, rid, kind):
        return table(
            id=event_id,
            resource_id=rid,
            resource_type=resource_type,
            resource_name="test",
            event_type=kind,
            occurred_at=start + timedelta(minutes=event_id),
            spec_snapshot={
                "spec": {
                    "type_": "test",
                    "capacity": "1Gi",
                    "resources": {"cpu": "2", "ram": "4Gi"},
                }
            },
        )

    engine = create_async_engine("sqlite+aiosqlite://")
    try:
        async with engine.begin() as conn:
            for model in (ResourceEvent, ResourceEventArchive, MeteredUsage):
                await conn.run_sync(model.__table__.create)
        async with AsyncSession(engine) as session:
            session.add_all(
                [
                    event(ResourceEventArchive, 1, 1, opened),
                    event(ResourceEventArchive, 2, 2, opened),
                    event(ResourceEvent, 3, 2, closed),
                    event(ResourceEventArchive, 4, 3, closed),
                    event(ResourceEvent, 5, 3, opened),
                    event(ResourceEvent, 6, 4, opened),
                    event(ResourceEventArchive, 7, 4, closed),
                ]
            )
            await session.commit()
        monkeypatch.setattr(module, "async_session", lambda: AsyncSession(engine))
        await reconcile(raise_on_error=True)
        assert {
            rid: window.window_start for rid, window in collector._open.items()
        } == {
            1: start + timedelta(minutes=1),
            3: start + timedelta(minutes=5),
        }
    finally:
        await engine.dispose()
