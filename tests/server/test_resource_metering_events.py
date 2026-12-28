"""Lifecycle reads across the live and archived audit tables."""

from datetime import datetime, timedelta

import pytest
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.schemas.resource_events import (
    EVENT_TYPE_CREATED,
    EVENT_TYPE_DELETED,
    EVENT_TYPE_PHASE_LEFT_METERED,
    EVENT_TYPE_PHASE_TO_METERED,
    EVENT_TYPE_UPDATED,
    RESOURCE_TYPE_CPU_INSTANCE,
    RESOURCE_TYPE_GPU_INSTANCE,
    RESOURCE_TYPE_PERSISTENT_VOLUME,
    ResourceEvent,
    ResourceEventArchive,
)
from gpustack.server.resource_metering_events import recent_closed_windows


@pytest.mark.asyncio
@pytest.mark.parametrize("is_volume", [False, True], ids=["instance", "volume"])
async def test_recent_closed_windows_pairs_immediate_predecessors(is_volume):
    since = datetime(2026, 5, 26, 10)
    old = since - timedelta(hours=1)
    resource_type = (
        RESOURCE_TYPE_PERSISTENT_VOLUME if is_volume else RESOURCE_TYPE_GPU_INSTANCE
    )
    close_resource_type = (
        RESOURCE_TYPE_PERSISTENT_VOLUME if is_volume else RESOURCE_TYPE_CPU_INSTANCE
    )
    other_type = (
        RESOURCE_TYPE_GPU_INSTANCE if is_volume else RESOURCE_TYPE_PERSISTENT_VOLUME
    )
    resource_types = (
        (resource_type,) if is_volume else (resource_type, close_resource_type)
    )
    opening = EVENT_TYPE_CREATED if is_volume else EVENT_TYPE_PHASE_TO_METERED
    close = EVENT_TYPE_DELETED if is_volume else EVENT_TYPE_PHASE_LEFT_METERED
    close_types = (close,) if is_volume else (close, EVENT_TYPE_DELETED)

    def event(
        event_id, kind, *, rid=1, archived=False, occurred_at=since, rtype=resource_type
    ):
        table = ResourceEventArchive if archived else ResourceEvent
        return table(
            id=event_id,
            resource_id=rid,
            resource_type=rtype,
            resource_name="archive" if archived else "live",
            event_type=kind,
            occurred_at=occurred_at,
        )

    engine = create_async_engine("sqlite+aiosqlite://")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(ResourceEvent.__table__.create)
            await conn.run_sync(ResourceEventArchive.__table__.create)
        async with AsyncSession(engine) as session:
            session.add_all(
                [
                    # Archive-only opening preceding a live close. An event for
                    # another resource family may share the same numeric ID.
                    event(1, opening, archived=True, occurred_at=old),
                    event(2, close, rtype=other_type),
                    event(3, close, rtype=close_resource_type),
                    event(3, close, archived=True, rtype=close_resource_type),
                    event(4, EVENT_TYPE_DELETED, archived=True),
                    # A duplicate close has no preceding open. The next open
                    # matches the following close even across storage tiers.
                    event(5, opening),
                    event(5, opening, archived=True),
                    event(6, EVENT_TYPE_UPDATED, archived=True),
                    event(7, close, archived=True, rtype=close_resource_type),
                    event(8, opening, rid=2, occurred_at=old),
                    event(9, close, rid=2, occurred_at=old),
                    event(10, close, rid=3, archived=True),
                    event(11, opening, rid=4),
                    event(12, close, rid=4),
                ]
            )
            await session.commit()

            pairs = await recent_closed_windows(
                session, resource_types, opening, close_types, since, through=11
            )
            assert [
                (opened.id, closed.id, opened.resource_name, closed.resource_name)
                for opened, closed in pairs
            ] == [(1, 3, "archive", "live"), (5, 7, "live", "archive")]
    finally:
        await engine.dispose()
