import asyncio
import datetime
import logging
from typing import Dict, List, Optional, Set

from sqlalchemy import inspect, or_, update
from sqlalchemy.exc import StatementError
from sqlalchemy.orm import defer
from sqlmodel import select

from gpustack.schemas.common import UTCDateTime
from gpustack.schemas.workers import Worker
from gpustack.server.cache import (
    is_distributed_cache_enabled,
    set_cache_by_key_sync,
)
from gpustack.server.db import async_session
from gpustack.server.services import WorkerService, get_worker_commit_gen

logger = logging.getLogger(__name__)

FLUSH_INTERVAL_SECONDS = 5
# On single-node servers, a 35s write-through TTL exceeds the 30s status sync
# interval so steady-state GET /v2/workers/{id} polls stay hot in memory.
# In HA mode, keep the 15s TTL to bound cross-replica staleness.
_SINGLE_NODE_STATUS_CACHE_TTL_SECONDS = 35
_HA_STATUS_CACHE_TTL_SECONDS = 15
_WORKER_COLUMN_KEYS = frozenset(col.key for col in Worker.__mapper__.column_attrs)
_WORKER_UTC_DATETIME_COLUMNS = tuple(
    col.name for col in Worker.__table__.columns if isinstance(col.type, UTCDateTime)
)

# Buffer to store worker IDs that need heartbeat update
heartbeat_flush_buffer: Set[int] = set()
heartbeat_flush_buffer_lock = asyncio.Lock()
# Heartbeats of a failed flush, with the time that flush stamped them with:
# {worker_id: heartbeat_time}. Guarded by heartbeat_flush_buffer_lock.
heartbeat_retry_buffer: Dict[int, datetime.datetime] = {}

# Buffer to store worker status updates: {worker_id: input_dict}
worker_status_flush_buffer: Dict[int, dict] = {}
worker_status_flush_buffer_lock = asyncio.Lock()
worker_status_flush_event = asyncio.Event()
pending_proxy_ready_workers: Set[int] = set()


def request_worker_status_flush() -> None:
    """Wake the periodic status flusher immediately for urgent transitions."""
    worker_status_flush_event.set()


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


class _ReportsRejected(Exception):
    """Writing status reports failed after their worker rows were locked.

    The failure may come from a report's values, such as one the database
    rejects, rather than from the database being unavailable.
    """


def _detach_worker_for_cache(session, worker: Worker) -> Optional[Worker]:
    """Detach a committed full-column ``Worker`` from ``session`` and normalize
    naive ``UTCDateTime`` attributes to UTC without deep-copying its JSON status."""
    if worker.deleted_at is not None or not _WORKER_COLUMN_KEYS.issubset(
        worker.__dict__
    ):
        return None
    state = inspect(worker, raiseerr=False)
    if state is not None and state.session is not None and hasattr(session, "expunge"):
        session.expunge(worker)
    for col_name in _WORKER_UTC_DATETIME_COLUMNS:
        value = worker.__dict__.get(col_name)
        if isinstance(value, datetime.datetime) and value.tzinfo is None:
            worker.__dict__[col_name] = value.replace(tzinfo=datetime.timezone.utc)
    return worker


def _write_through_flushed_workers(
    session, workers: List[Worker], commit_gens_before: Dict[int, int]
) -> None:
    """Populate ``WorkerService.get_by_id`` cache for rows just committed by the
    locked status flush, skipping any row touched by another local commit."""
    ttl = (
        _HA_STATUS_CACHE_TTL_SECONDS
        if is_distributed_cache_enabled()
        else _SINGLE_NODE_STATUS_CACHE_TTL_SECONDS
    )
    for worker in workers:
        if get_worker_commit_gen(worker.id) != commit_gens_before.get(worker.id, 0) + 1:
            continue
        cached = _detach_worker_for_cache(session, worker)
        if cached is not None:
            set_cache_by_key_sync(
                WorkerService.get_by_id, worker.id, value=cached, ttl=ttl
            )


async def _write_worker_status(reports: Dict[int, dict]) -> None:
    """Write status reports to their workers in one transaction.

    Args:
        reports: The reports to write, by worker id.

    Raises:
        _ReportsRejected: Applying or writing the reports failed after the
            worker rows were locked.
    """
    # When every report in the batch supplies a fresh status payload, skip
    # fetching and Pydantic-deserializing the overwritten status JSON column.
    load_options = (
        [defer(Worker.status)]
        if all("status" in report for report in reports.values())
        else None
    )
    async with async_session() as session:
        workers = await Worker.all_by_ids(
            session,
            list(reports),
            for_update=True,
            refresh=True,
            options=load_options,
        )
        try:
            workers = [worker for worker in workers if worker.deleted_at is None]
            for worker in workers:
                for key, value in reports[worker.id].items():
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
            commit_gens_before = {
                worker.id: get_worker_commit_gen(worker.id) for worker in workers
            }
            await WorkerService(session).batch_update(workers, sync_coordinator=False)
        except Exception as e:
            if isinstance(e, StatementError):
                # The bound parameters are whole status reports; keep them
                # out of the logs.
                e.hide_parameters = True
            raise _ReportsRejected(str(e)) from e
        _write_through_flushed_workers(session, workers, commit_gens_before)


async def _retry_heartbeats(reports: Dict[int, dict]) -> None:
    """Queue the receive times of unwritten status reports as heartbeats.

    The next heartbeat flush writes them, never moving a heartbeat back.
    """
    async with heartbeat_flush_buffer_lock:
        for worker_id, report in reports.items():
            time = report.get("heartbeat_time")
            retried = heartbeat_retry_buffer.get(worker_id)
            if time is not None and (retried is None or retried < time):
                heartbeat_retry_buffer[worker_id] = time


async def flush_worker_status():
    """
    Flush worker status updates to the database periodically.

    The reports received since the last flush are written in one batch. If
    the batch fails after its rows are locked, each report is written on its
    own, so a report that keeps failing does not hold back the other
    workers' reports. A report that cannot be written is dropped: it carries
    no version, so a later retry could overwrite a newer report that another
    server replica wrote meanwhile, and the worker's next report replaces
    it. Its receive time is retried as a heartbeat, which never moves a
    worker's heartbeat time back.
    """
    if not worker_status_flush_buffer:
        return

    async with worker_status_flush_buffer_lock:
        reports = dict(worker_status_flush_buffer)
        worker_status_flush_buffer.clear()

    try:
        await _write_worker_status(reports)
        return
    except _ReportsRejected as e:
        logger.error(f"Error flushing worker status to DB: {e}")
        failed = (
            reports
            if len(reports) == 1
            else await _write_worker_status_one_by_one(reports)
        )
    except Exception as e:
        # Raised before any report was applied, so writing the reports one
        # by one would fail the same way.
        logger.error(f"Error flushing worker status to DB: {e}")
        failed = reports
    if failed:
        logger.warning(
            f"Dropped the status reports of workers {sorted(failed)}; "
            "their next reports replace them"
        )
        await _retry_heartbeats(failed)


async def _write_worker_status_one_by_one(
    reports: Dict[int, dict],
) -> Dict[int, dict]:
    """Write status reports in a transaction each.

    Args:
        reports: The reports to write, by worker id.

    Returns:
        The reports that were not written, by worker id.
    """
    failed: Dict[int, dict] = {}
    items = list(reports.items())
    for index, (worker_id, report) in enumerate(items):
        try:
            await _write_worker_status({worker_id: report})
        except _ReportsRejected as e:
            logger.warning(
                f"Failed to write the status report of worker {worker_id}: {e}"
            )
            failed[worker_id] = report
        except Exception as e:
            # The rows could not be read and locked, so the remaining
            # reports would fail the same way.
            logger.error(f"Error flushing worker status to DB: {e}")
            failed.update(items[index:])
            break
    return failed


async def flush_worker_status_to_db():
    """
    Flush both worker heartbeats and status updates to the database periodically.
    """
    while True:
        try:
            await asyncio.wait_for(
                worker_status_flush_event.wait(),
                timeout=FLUSH_INTERVAL_SECONDS,
            )
        except asyncio.TimeoutError:
            pass
        worker_status_flush_event.clear()

        await flush_heartbeats()
        await flush_worker_status()
