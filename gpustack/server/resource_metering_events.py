"""Read metering lifecycle events from the live and archived audit tables."""

from datetime import datetime
from typing import Collection, Optional

from sqlalchemy import func, union, union_all
from sqlalchemy.orm import aliased
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.schemas.resource_events import ResourceEvent, ResourceEventArchive

_EVENT_TABLES = (ResourceEvent.__table__, ResourceEventArchive.__table__)


def _lifecycle_filter(table, resource_types, lifecycle_types):
    return (
        table.c.resource_id.is_not(None),
        table.c.resource_type.in_(resource_types),
        table.c.event_type.in_(lifecycle_types),
    )


def _events_with_ids(event_ids, name):
    live, archive = _EVENT_TABLES
    columns = tuple(live.c.keys())
    rows = union_all(
        select(*(live.c[key] for key in columns)).where(live.c.id.in_(event_ids)),
        select(*(archive.c[key] for key in columns)).where(
            archive.c.id.in_(event_ids),
            ~select(live.c.id).where(live.c.id == archive.c.id).exists(),
        ),
    ).subquery(name)
    return aliased(ResourceEvent, rows, adapt_on_names=True)


async def latest_lifecycle_event_id(
    session: AsyncSession,
    resource_types: Collection[str],
    lifecycle_types: Collection[str],
) -> int:
    """Get the high-water event ID for one resource family."""
    candidates = union_all(
        *(
            select(func.max(table.c.id).label("event_id")).where(
                *_lifecycle_filter(table, resource_types, lifecycle_types)
            )
            for table in _EVENT_TABLES
        )
    ).subquery()
    return (await session.exec(select(func.max(candidates.c.event_id)))).one() or 0


async def latest_lifecycle_events(
    session: AsyncSession,
    resource_types: Collection[str],
    lifecycle_types: Collection[str],
    through: Optional[int] = None,
    *,
    resource_id: Optional[int] = None,
) -> list[ResourceEvent]:
    """Get the latest event for each resource in one family across both tables."""
    candidates = []
    for table in _EVENT_TABLES:
        statement = (
            select(table.c.resource_id, func.max(table.c.id).label("event_id"))
            .where(*_lifecycle_filter(table, resource_types, lifecycle_types))
            .group_by(table.c.resource_id)
        )
        if through is not None:
            statement = statement.where(table.c.id <= through)
        if resource_id is not None:
            statement = statement.where(table.c.resource_id == resource_id)
        candidates.append(statement)
    candidate_ids = union_all(*candidates).subquery()
    ids = select(func.max(candidate_ids.c.event_id)).group_by(
        candidate_ids.c.resource_id
    )
    event = _events_with_ids(ids, "latest_lifecycle_events")
    return list((await session.exec(select(event))).all())


async def recent_closed_windows(
    session: AsyncSession,
    resource_types: Collection[str],
    opening_type: str,
    close_types: Collection[str],
    since: datetime,
    through: int,
) -> list[tuple[ResourceEvent, ResourceEvent]]:
    """Pair recent closes with their immediately preceding lifecycle openings."""
    # The archiver preserves event IDs. Only pair each close once if its live
    # row and archive copy are both present.
    closes = union(
        *(
            select(table.c.id, table.c.resource_id).where(
                *_lifecycle_filter(table, resource_types, close_types),
                table.c.occurred_at >= since,
                table.c.id <= through,
            )
            for table in _EVENT_TABLES
        )
    ).cte("recent_closes")
    lifecycle_types = (opening_type, *close_types)
    # Combine one predecessor lookup per table and take the greatest ID for
    # each close. Aggregating the candidates avoids repeating correlated
    # subqueries inside a CASE expression.
    previous_ids = union_all(
        *(
            select(
                closes.c.id.label("close_id"),
                select(func.max(table.c.id))
                .where(
                    *_lifecycle_filter(table, resource_types, lifecycle_types),
                    table.c.id < closes.c.id,
                    table.c.resource_id == closes.c.resource_id,
                )
                .correlate(closes)
                .scalar_subquery()
                .label("open_id"),
            )
            for table in _EVENT_TABLES
        )
    ).subquery("previous_lifecycle_ids")
    pairs = (
        select(
            previous_ids.c.close_id, func.max(previous_ids.c.open_id).label("open_id")
        )
        .group_by(previous_ids.c.close_id)
        .cte("closed_window_events")
    )
    opening = _events_with_ids(select(pairs.c.open_id), "opening_event")
    closing = _events_with_ids(select(pairs.c.close_id), "closing_event")
    rows = await session.exec(
        select(opening, closing)
        .select_from(pairs)
        .join(opening, opening.id == pairs.c.open_id)
        .join(closing, closing.id == pairs.c.close_id)
        .where(opening.event_type == opening_type)
        .order_by(pairs.c.close_id)
    )
    return [(opened, closed) for opened, closed in rows]
