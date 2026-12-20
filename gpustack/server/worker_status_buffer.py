import asyncio
import datetime
import logging
from typing import Dict, List, Optional, Set

from sqlalchemy import or_, update
from sqlmodel import select

from gpustack.schemas.workers import Worker
from gpustack.server.db import async_session
from gpustack.server.services import WorkerService

logger = logging.getLogger(__name__)

FLUSH_INTERVAL_SECONDS = 5

# Buffer to store worker IDs that need heartbeat update
heartbeat_flush_buffer: Set[int] = set()
heartbeat_flush_buffer_lock = asyncio.Lock()
# Heartbeats of a failed flush, with the time that flush stamped them with:
# {worker_id: heartbeat_time}. Guarded by heartbeat_flush_buffer_lock.
heartbeat_retry_buffer: Dict[int, datetime.datetime] = {}

# Buffer to store worker status updates: {worker_id: input_dict}
worker_status_flush_buffer: Dict[int, dict] = {}
worker_status_flush_buffer_lock = asyncio.Lock()


async def flush_heartbeats():
    """
    Flush worker heartbeat updates to the database periodically.

    The heartbeats received since the last flush are stamped with the flush
    time and written with a single UPDATE. A batch whose write fails is
    retried with the time it was first stamped with, so a retry never makes
    a worker look more recently alive than it was. A write never moves a
    heartbeat time back, so a retry cannot undo a newer heartbeat time that
    a status report wrote meanwhile.
    """
    if not heartbeat_flush_buffer and not heartbeat_retry_buffer:
        return

    heartbeat_time = datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0)
    # Copy buffer and clear it atomically
    async with heartbeat_flush_buffer_lock:
        batch = dict(heartbeat_retry_buffer)
        batch.update(dict.fromkeys(heartbeat_flush_buffer, heartbeat_time))
        heartbeat_flush_buffer.clear()
        heartbeat_retry_buffer.clear()

    worker_ids_by_time: Dict[datetime.datetime, List[int]] = {}
    for worker_id, time in batch.items():
        worker_ids_by_time.setdefault(time, []).append(worker_id)

    try:
        async with async_session() as session:
            if len(worker_ids_by_time) > 1:
                # Each UPDATE holds its row locks until the commit, so lock
                # the whole batch first, in primary-key order like the other
                # multi-worker writers, before writing it group by group.
                await session.exec(
                    select(Worker.id)
                    .where(Worker.id.in_(list(batch)))
                    .order_by(Worker.id)
                    .with_for_update()
                )
            # One UPDATE per heartbeat time, a single one unless a failed
            # batch is retried:
            # UPDATE workers SET heartbeat_time = '2024-01-27 10:00:00'
            # WHERE id IN (1, 2, 3, ...)
            # AND (heartbeat_time IS NULL OR heartbeat_time < '2024-01-27 10:00:00')
            for time, worker_ids in worker_ids_by_time.items():
                stmt = (
                    update(Worker)
                    .where(
                        Worker.id.in_(worker_ids),
                        or_(
                            Worker.heartbeat_time.is_(None),
                            Worker.heartbeat_time < time,
                        ),
                    )
                    .values(heartbeat_time=time)
                )
                await session.exec(stmt)
            await session.commit()
    except Exception as e:
        logger.error(f"Error flushing heartbeats to DB: {e}")
        # Requeued so the next flush retries them, except for workers that
        # heartbeated meanwhile: the next flush stamps those with its time.
        async with heartbeat_flush_buffer_lock:
            for worker_id, time in batch.items():
                if worker_id not in heartbeat_flush_buffer:
                    heartbeat_retry_buffer[worker_id] = time


def _is_older(
    time: Optional[datetime.datetime], than: Optional[datetime.datetime]
) -> bool:
    return time is not None and than is not None and time < than


async def flush_worker_status():
    """
    Flush worker status updates to the database periodically.
    Uses batch_update to update multiple workers with different status data.
    """
    if not worker_status_flush_buffer:
        return

    async with worker_status_flush_buffer_lock:
        to_update_worker_ids = list(worker_status_flush_buffer.keys())
        to_update_worker_status = dict(worker_status_flush_buffer)
        worker_status_flush_buffer.clear()

    try:
        async with async_session() as session:
            # Query workers by ids
            workers = await Worker.all_by_ids(
                session, to_update_worker_ids, for_update=True, refresh=True
            )

            workers = [worker for worker in workers if worker.deleted_at is None]
            for worker in workers:
                for key, value in to_update_worker_status.get(worker.id, {}).items():
                    # A report carries the time it was received; a heartbeat
                    # flushed after that is newer and is kept.
                    if key == "heartbeat_time" and _is_older(
                        value, worker.heartbeat_time
                    ):
                        continue
                    setattr(worker, key, value)
                worker.compute_state()

            # Status flushes run every 5s across the fleet; skip cross-replica
            # broadcast and rely on WorkerService.get_by_id's 15s TTL in HA.
            await WorkerService(session).batch_update(workers, sync_coordinator=False)
    except Exception as e:
        logger.error(f"Error flushing worker status to DB: {e}")
        # Requeued so the next flush retries them, except where a newer
        # report from the same worker arrived meanwhile and replaces it.
        async with worker_status_flush_buffer_lock:
            for worker_id, status in to_update_worker_status.items():
                worker_status_flush_buffer.setdefault(worker_id, status)


async def flush_worker_status_to_db():
    """
    Flush both worker heartbeats and status updates to the database periodically.
    """
    while True:
        await asyncio.sleep(FLUSH_INTERVAL_SECONDS)

        await flush_heartbeats()
        await flush_worker_status()
