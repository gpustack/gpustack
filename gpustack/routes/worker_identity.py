"""Worker identity lookups for route response and watch stream hydration."""

from typing import Dict, Iterable, Optional, Tuple

from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.schemas.workers import Worker
from gpustack.server.services import WorkerService


async def fetch_worker_identities(
    session: AsyncSession,
    worker_ids: Iterable[Optional[int]],
) -> Dict[int, Tuple[Optional[str], Optional[str]]]:
    """Return ``{worker_id: (worker.name, worker.ip)}`` for all existing workers.

    Missing or soft-deleted worker IDs are absent from the returned mapping.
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


async def fetch_worker_names(
    session: AsyncSession,
    worker_ids: Iterable[Optional[int]],
) -> Dict[int, str]:
    """Return ``{worker_id: worker.name}`` for all existing workers in ``worker_ids``.

    Missing or soft-deleted IDs are simply absent from the returned mapping.
    Returns an empty mapping without issuing a query when no IDs are provided.
    """
    identities = await fetch_worker_identities(session, worker_ids)
    return {
        worker_id: name
        for worker_id, (name, _ip) in identities.items()
        if name is not None
    }


async def resolve_worker_identity(
    worker_id: Optional[int],
    session: Optional[AsyncSession] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """Resolve ``(worker.name, worker.ip)`` via ``WorkerService.get_by_id``.

    Uses the per-worker locked cache invalidated on worker writes so watch
    replays and concurrent subscribers share lookups without caching stale
    worker identity on event frames. Soft-deleted or missing workers return
    ``(None, None)``.
    """
    if worker_id is None:
        return None, None
    worker = await WorkerService(session).get_by_id(worker_id)
    if worker is None or worker.deleted_at is not None:
        return None, None
    return worker.name, worker.ip


async def resolve_worker_name(
    worker_id: Optional[int],
    session: Optional[AsyncSession] = None,
) -> Optional[str]:
    """Resolve ``worker.name`` via ``WorkerService.get_by_id``."""
    name, _ip = await resolve_worker_identity(worker_id, session=session)
    return name
