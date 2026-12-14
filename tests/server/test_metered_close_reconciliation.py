"""Restart recovery of committed resource lifecycle events."""

import asyncio
from contextlib import suppress
from datetime import datetime, timedelta, timezone

import pytest
import pytest_asyncio
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.schemas.gpu_instance_persistent_volume_types import (
    GPUInstancePersistentVolumeNFS,
    GPUInstancePersistentVolumeType,
    GPUInstancePersistentVolumeTypeSpec,
)
from gpustack.schemas.metered_usage import MeteredUsage, MeteredUsageArchive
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
from gpustack.server import resource_usage_collector as instances
from gpustack.server import storage_usage_collector as storage
from gpustack.server.bus import Event, EventBus, EventType

START = datetime(2026, 5, 26, 10)
CHECKPOINT = START + timedelta(minutes=10)
CLOSE = START + timedelta(minutes=15)
REOPEN = START + timedelta(minutes=20)
RESTART = START + timedelta(minutes=25)
VOLUME_TYPE_ID = 7


class Metering:
    def __init__(self, engine, module, resource_type):
        self.engine = engine
        self.module = module
        self.resource_type = resource_type
        self.is_volume = resource_type == RESOURCE_TYPE_PERSISTENT_VOLUME
        self.multiplier = 1024 if self.is_volume else 1
        self.open_type = (
            EVENT_TYPE_CREATED if self.is_volume else EVENT_TYPE_PHASE_TO_METERED
        )
        self.close_type = (
            EVENT_TYPE_DELETED if self.is_volume else EVENT_TYPE_PHASE_LEFT_METERED
        )
        self.now = RESTART
        self.next_event_id = 1

    def session(self):
        return AsyncSession(self.engine, expire_on_commit=False)

    def collector(self):
        if self.is_volume:
            return storage.StorageUsageCollector()
        return instances.ResourceUsageCollector()

    async def reconcile(self, collector):
        if self.is_volume:
            await collector._reconcile_open_volumes()
        else:
            await collector._reconcile_open_windows()

    async def event(self, kind, at, *, resource_id=1, archived=False):
        resources = {"cpu": "2", "ram": "4Gi"}
        if self.resource_type == RESOURCE_TYPE_GPU_INSTANCE:
            resources["accelerator"] = "1"
        event_type = ResourceEventArchive if archived else ResourceEvent
        event = event_type(
            id=self.next_event_id,
            resource_type=self.resource_type,
            resource_id=resource_id,
            resource_name=f"resource-{resource_id}",
            event_type=kind,
            occurred_at=at,
            spec_snapshot={
                "spec": {
                    "type_": "standard",
                    "capacity": "1Gi",
                    "resources": resources,
                },
                "persistent_volume_type_id": VOLUME_TYPE_ID if self.is_volume else None,
            },
        )
        self.next_event_id += 1
        async with self.session() as session:
            session.add(event)
            await session.commit()
        return event

    async def ledger(self, table=MeteredUsage):
        async with self.session() as session:
            rows = (await session.exec(select(table))).all()
            return [
                (
                    row.resource_id,
                    row.quantity,
                    row.settled_until.astimezone(timezone.utc).replace(tzinfo=None),
                )
                for row in rows
            ]

    async def settle_checkpoint(self):
        collector = self.collector()
        await collector._handle_event(await self.event(self.open_type, START))
        self.now = CHECKPOINT
        await collector._tick_once()
        assert await self.ledger() == [(1, 600 * self.multiplier, CHECKPOINT)]
        return collector


@pytest_asyncio.fixture(
    params=[
        RESOURCE_TYPE_CPU_INSTANCE,
        RESOURCE_TYPE_GPU_INSTANCE,
        RESOURCE_TYPE_PERSISTENT_VOLUME,
    ],
    ids=["cpu", "gpu", "pv"],
)
async def metering(request, monkeypatch):
    engine = create_async_engine("sqlite+aiosqlite://")
    try:
        resource_type = request.param
        is_volume = resource_type == RESOURCE_TYPE_PERSISTENT_VOLUME
        async with engine.begin() as conn:
            for table in (
                ResourceEvent,
                ResourceEventArchive,
                MeteredUsage,
                MeteredUsageArchive,
            ):
                await conn.run_sync(table.__table__.create)
            if is_volume:
                await conn.run_sync(GPUInstancePersistentVolumeType.__table__.create)
        module = storage if is_volume else instances
        metering = Metering(engine, module, resource_type)
        monkeypatch.setattr(module, "async_session", metering.session)
        monkeypatch.setattr(module, "_utc_now", lambda: metering.now)
        if is_volume:
            async with metering.session() as session:
                session.add(
                    GPUInstancePersistentVolumeType(
                        id=VOLUME_TYPE_ID,
                        name="standard",
                        owner_principal_id=1,
                        created_at=START - timedelta(days=1),
                        spec=GPUInstancePersistentVolumeTypeSpec(
                            nfs=GPUInstancePersistentVolumeNFS(
                                server="192.0.2.1", share="/test"
                            )
                        ),
                    )
                )
                await session.commit()
        yield metering
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_startup_recovers_failed_close_once(metering, monkeypatch):
    collector = await metering.settle_checkpoint()
    closing = await metering.event(metering.close_type, CLOSE)
    upsert = collector._upsert_bucket

    async def fail_after_upsert(session, *args):
        await upsert(session, *args)
        await session.flush()
        raise RuntimeError("tail transaction rolled back")

    monkeypatch.setattr(collector, "_upsert_bucket", fail_after_upsert)
    with pytest.raises(RuntimeError, match="tail transaction rolled back"):
        await collector._handle_event(closing)
    assert await metering.ledger() == [(1, 600 * metering.multiplier, CHECKPOINT)]

    metering.now = RESTART
    for _ in range(2):
        await metering.reconcile(metering.collector())
        assert await metering.ledger() == [(1, 900 * metering.multiplier, CLOSE)]


@pytest.mark.asyncio
async def test_startup_recovers_short_window_from_archived_opening(metering):
    await metering.event(metering.open_type, START, archived=True)
    first_close = START + timedelta(minutes=3)
    await metering.event(metering.close_type, first_close)
    await metering.event(EVENT_TYPE_DELETED, START + timedelta(minutes=6))
    assert await metering.ledger() == []

    await metering.reconcile(metering.collector())
    assert await metering.ledger() == [(1, 180 * metering.multiplier, first_close)]


@pytest.mark.asyncio
@pytest.mark.parametrize("archived", [False, True], ids=["sealed-hot", "cold"])
async def test_startup_preserves_finalized_usage(metering, archived):
    await metering.settle_checkpoint()
    await metering.event(metering.close_type, CLOSE)
    async with metering.session() as session:
        row = (await session.exec(select(MeteredUsage))).one()
        row.sealed_at = START + timedelta(hours=2)
        if archived:
            session.add(MeteredUsageArchive.model_validate(row))
            await session.delete(row)
        await session.commit()

    metering.now = START + timedelta(hours=3)
    table = MeteredUsageArchive if archived else MeteredUsage
    before = await metering.ledger(table)
    await metering.reconcile(metering.collector())
    assert await metering.ledger(table) == before
    if archived:
        assert await metering.ledger() == []


@pytest.mark.asyncio
@pytest.mark.parametrize("already_settled", [False, True], ids=["tail", "no-op"])
async def test_startup_preserves_fresher_bucket_metadata(metering, already_settled):
    await metering.settle_checkpoint()
    await metering.event(metering.close_type, CLOSE)
    async with metering.session() as session:
        row = (await session.exec(select(MeteredUsage))).one()
        row.resource_name = "renamed-after-open"
        row.consumer_name = "fresher-consumer"
        if already_settled:
            row.quantity = 900 * metering.multiplier
            row.settled_until = CLOSE
        await session.commit()

    metering.now = RESTART
    await metering.reconcile(metering.collector())

    async with metering.session() as session:
        row = (await session.exec(select(MeteredUsage))).one()
        assert row.resource_name == "renamed-after-open"
        assert row.consumer_name == "fresher-consumer"
    assert await metering.ledger() == [(1, 900 * metering.multiplier, CLOSE)]


@pytest.mark.asyncio
async def test_startup_ignores_closes_outside_recovery_horizon(metering):
    await metering.event(metering.open_type, START - timedelta(days=2, minutes=3))
    await metering.event(metering.close_type, START - timedelta(days=2))
    await metering.reconcile(metering.collector())
    assert await metering.ledger() == []


@pytest.mark.asyncio
async def test_startup_retries_older_tail_before_billing_reopened_resource(
    metering, monkeypatch
):
    await metering.settle_checkpoint()
    await metering.event(metering.close_type, CLOSE)
    await metering.event(metering.open_type, REOPEN)
    await metering.event(metering.open_type, CHECKPOINT, resource_id=2)
    collector = metering.collector()
    upsert = collector._upsert_bucket
    unavailable = True
    failed_attempts = []

    async def upsert_with_failure(session, window, bucket, start, end, *args, **kwargs):
        resource_id = window.volume_id if metering.is_volume else window.resource_id
        if resource_id == 1 and end == CLOSE and unavailable:
            failed_attempts.append(end)
            raise RuntimeError("close settlement unavailable")
        await upsert(session, window, bucket, start, end, *args, **kwargs)

    monkeypatch.setattr(collector, "_upsert_bucket", upsert_with_failure)
    metering.now = RESTART
    await metering.reconcile(collector)
    await collector._tick_once()
    assert failed_attempts == [CLOSE, CLOSE]
    assert sorted(await metering.ledger()) == [
        (1, 600 * metering.multiplier, CHECKPOINT),
        (2, 900 * metering.multiplier, RESTART),
    ]

    unavailable = False
    await collector._tick_once()
    await collector._tick_once()
    assert sorted(await metering.ledger()) == [
        (1, 1200 * metering.multiplier, RESTART),
        (2, 900 * metering.multiplier, RESTART),
    ]


@pytest.mark.asyncio
async def test_startup_retries_before_ticks_and_catches_live_close(
    metering, monkeypatch
):
    opening = await metering.event(metering.open_type, START)
    await metering.event(metering.open_type, START, resource_id=2)
    await metering.event(metering.close_type, CHECKPOINT, resource_id=2)
    other_family_is_volume = not metering.is_volume
    async with metering.session() as session:
        session.add(
            ResourceEvent(
                id=999,
                occurred_at=START,
                event_type=(
                    EVENT_TYPE_CREATED
                    if other_family_is_volume
                    else EVENT_TYPE_PHASE_TO_METERED
                ),
                resource_type=(
                    RESOURCE_TYPE_PERSISTENT_VOLUME
                    if other_family_is_volume
                    else RESOURCE_TYPE_CPU_INSTANCE
                ),
                resource_id=1,
                resource_name="other-family",
            )
        )
        await session.commit()

    bus = EventBus()
    topic = ResourceEvent.__name__.lower()
    monkeypatch.setattr(instances, "event_bus", bus)
    query = metering.module.latest_lifecycle_event_id
    query_failed = asyncio.Event()
    snapshot_started = asyncio.Event()
    resume_snapshot = asyncio.Event()

    async def watermark(*args):
        if not query_failed.is_set():
            query_failed.set()
            raise OperationalError(None, None, RuntimeError("not ready"))
        result = await query(*args)
        snapshot_started.set()
        await resume_snapshot.wait()
        return result

    sleep = asyncio.sleep

    async def skip_startup_backoff(delay):
        await sleep(0)

    monkeypatch.setattr(metering.module, "latest_lifecycle_event_id", watermark)
    monkeypatch.setattr(instances.asyncio, "sleep", skip_startup_backoff)

    collector = metering.collector()
    handle = collector._handle_event
    handled = []
    tick_started = asyncio.Event()
    tick_done = asyncio.Event()

    async def record_received(event):
        await handle(event)
        handled.append(event.id)

    async def run_tick():
        tick_started.set()
        await collector._tick_once()
        tick_done.set()

    monkeypatch.setattr(collector, "_handle_event", record_received)
    monkeypatch.setattr(collector, "_run_tick", run_tick)
    task = asyncio.create_task(collector.start())
    try:
        await asyncio.wait_for(snapshot_started.wait(), timeout=3)
        assert not tick_started.is_set()
        assert await metering.ledger() == []
        await bus.publish(topic, Event(type=EventType.CREATED, data=opening))
        closing = await metering.event(metering.close_type, CLOSE)
        await bus.publish(topic, Event(type=EventType.CREATED, data=closing))
        await sleep(0)
        assert bus.subscribers[topic][0].queue.qsize() == 2
        resume_snapshot.set()
        await asyncio.wait_for(tick_done.wait(), timeout=3)

        assert handled == [closing.id]
        assert sorted(await metering.ledger()) == [
            (1, 900 * metering.multiplier, CLOSE),
            (2, 600 * metering.multiplier, CHECKPOINT),
        ]
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
    assert not bus.subscribers
