"""Batched worker identity lookups for route response hydration."""

from typing import Dict, Iterable, Optional, Tuple

from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.schemas.workers import Worker


async def fetch_worker_names(
    session: AsyncSession,
    worker_ids: Iterable[Optional[int]],
) -> Dict[int, str]:
    """Return ``{worker_id: worker.name}`` for all existing workers in ``worker_ids``.

    Missing or soft-omitted IDs are simply absent from the returned mapping.
    Returns an empty mapping without issuing a query when no IDs are provided.
    """
    unique_ids = sorted({wid for wid in worker_ids if wid is not None})
    if not unique_ids:
        return {}
    stmt = select(Worker.id, Worker.name).where(
        Worker.id.in_(unique_ids), Worker.deleted_at.is_(None)
    )
    rows = (await session.exec(stmt)).all()
    return {worker_id: name for worker_id, name in rows}


async def fetch_worker_identities(
    session: AsyncSession,
    worker_ids: Iterable[Optional[int]],
) -> Dict[int, Tuple[Optional[str], Optional[str]]]:
    """Return ``{worker_id: (worker.name, worker.ip)}`` for all existing workers.

    Missing worker IDs are absent from the returned mapping.
    Returns an empty mapping without issuing a query when no IDs are provided.
    """
    unique_ids = sorted({wid for wid in worker_ids if wid is not None})
    if not unique_ids:
        return {}
    stmt = select(Worker.id, Worker.name, Worker.ip).where(
        Worker.id.in_(unique_ids), Worker.deleted_at.is_(None)
    )
    rows = (await session.exec(stmt)).all()
    return {worker_id: (name, ip) for worker_id, name, ip in rows}
