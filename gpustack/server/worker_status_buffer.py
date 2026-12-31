import asyncio
import datetime
import logging
from types import SimpleNamespace
from typing import Dict, List, Optional, Set, Tuple

from sqlalchemy import bindparam, inspect, or_, update
from sqlalchemy.exc import StatementError
from sqlalchemy.orm import defer
from sqlmodel import select

from gpustack import envs
from gpustack.mixins.active_record import _clear_replay_index_for_class
from gpustack.schemas.common import (
    PreSerializedJSON,
    UTCDateTime,
    has_non_finite_float,
)
from gpustack.schemas.workers import (
    GPUDeviceStatus,
    Worker,
    WorkerStateEnum,
    WorkerStatus,
)
from gpustack.server.bus import WORKER_STATUS_TOPIC, Event, EventType, event_bus
from gpustack.server.cache import (
    class_key,
    get_cache_by_key_sync,
    invalidate_cache_by_key_sync,
    is_distributed_cache_enabled,
    set_cache_by_key_sync,
)
from gpustack.server.cluster_load import (
    parse_raw_maintenance,
    parse_raw_system_reserved,
    raw_worker_maintenance_text_column,
    raw_worker_system_reserved_text_column,
    record_worker_status_snapshot,
    session_dialect_name,
)
from gpustack.server.db import async_session
from gpustack.server.services import WorkerService, get_worker_commit_gen
from gpustack.utils.network import is_heartbeat_offline

logger = logging.getLogger(__name__)

FLUSH_INTERVAL_SECONDS = 5
# On single-node servers, a 65s write-through TTL comfortably exceeds the 30s
# status sync interval plus flush interval and transient burst jitter so
# steady-state GET /v2/workers/{id} and scheduler hydrations stay hot in memory.
# Local ORM commits still synchronously evict affected entries on after_commit.
# In HA mode, keep the 15s TTL to bound cross-replica staleness.
_SINGLE_NODE_STATUS_CACHE_TTL_SECONDS = 65
_HA_STATUS_CACHE_TTL_SECONDS = 15
_WORKER_COLUMN_KEYS = frozenset(col.key for col in Worker.__mapper__.column_attrs)
_WORKER_UTC_DATETIME_COLUMNS = tuple(
    col.name for col in Worker.__table__.columns if isinstance(col.type, UTCDateTime)
)
# Non-volatile WorkerStatus / GPUDeviceStatus fields inspected by evaluation
# cache digests (derived dynamically from the Pydantic schemas so newly added
# fields are automatically compared rather than silently carrying stale digests).
_STATUS_EVAL_STATIC_FIELDS = tuple(
    name
    for name in WorkerStatus.model_fields
    if name
    not in (
        "cpu",
        "memory",
        "swap",
        "filesystem",
        "os",
        "kernel",
        "uptime",
        "gpu_devices",
    )
)
_GPU_EVAL_STATIC_FIELDS = tuple(
    name
    for name in GPUDeviceStatus.model_fields
    if name not in ("temperature", "power_used", "core", "memory")
)


def _memory_eval_fields_equal(a, b) -> bool:
    if a is b:
        return True
    if a is None or b is None:
        return False
    a_dict = a.__dict__
    b_dict = b.__dict__
    return (
        a.total == b.total
        and a.is_unified_memory == b.is_unified_memory
        and a_dict.get("allocated") == b_dict.get("allocated")
        and a_dict.get("allocatable") == b_dict.get("allocatable")
    )


def _gpu_devices_eval_fields_equal(
    prev_gpus: Optional[List[GPUDeviceStatus]],
    curr_gpus: Optional[List[GPUDeviceStatus]],
) -> bool:
    if prev_gpus is curr_gpus:
        return True
    if not prev_gpus or not curr_gpus or len(prev_gpus) != len(curr_gpus):
        return (prev_gpus or None) == (curr_gpus or None)
    for g1, g2 in zip(prev_gpus, curr_gpus):
        for field in _GPU_EVAL_STATIC_FIELDS:
            if getattr(g1, field, None) != getattr(g2, field, None):
                return False
        if (g1.core.total if g1.core else None) != (g2.core.total if g2.core else None):
            return False
        if not _memory_eval_fields_equal(g1.memory, g2.memory):
            return False
    return True


def _worker_status_eval_fields_equal(
    prev: Optional[WorkerStatus], curr: Optional[WorkerStatus]
) -> bool:
    """Return True when every evaluation-relevant field on WorkerStatus matches."""
    if prev is curr:
        return True
    if prev is None or curr is None:
        return False
    if (prev.cpu.total if prev.cpu else None) != (curr.cpu.total if curr.cpu else None):
        return False
    if not _memory_eval_fields_equal(prev.memory, curr.memory):
        return False
    prev_kernel = (prev.kernel.name, prev.kernel.architecture) if prev.kernel else None
    curr_kernel = (curr.kernel.name, curr.kernel.architecture) if curr.kernel else None
    if prev_kernel != curr_kernel:
        return False
    for field in _STATUS_EVAL_STATIC_FIELDS:
        if getattr(prev, field, None) != getattr(curr, field, None):
            return False
    return _gpu_devices_eval_fields_equal(prev.gpu_devices, curr.gpu_devices)


def _carry_forward_eval_digests(prev: Optional[Worker], cached: Worker) -> None:
    """Preserve memoized evaluation digests and identity bytes across
    telemetry-only flushes when no evaluation-relevant status field changed.

    Callers invoke this only for non-control-plane flushes where every
    non-telemetry column on ``Worker`` matched its previous value.
    """
    if prev is None or not isinstance(prev, Worker):
        return
    prev_dict = prev.__dict__
    identity_bytes = prev_dict.get("_identity_json_bytes")
    if identity_bytes is not None:
        cached.__dict__["_identity_json_bytes"] = identity_bytes
    digest = prev_dict.get("_eval_key_digest")
    digest_router = prev_dict.get("_eval_key_digest_router")
    if digest is None and digest_router is None:
        return
    if not _worker_status_eval_fields_equal(prev.status, cached.status):
        return
    if digest is not None:
        cached.__dict__["_eval_key_digest"] = digest
    if digest_router is not None:
        cached.__dict__["_eval_key_digest_router"] = digest_router


# Non-telemetry columns that WorkerStatusStored may include on a status report.
_STATUS_REPORT_NON_TELEMETRY_FIELDS = frozenset(
    {
        "advertise_address",
        "hostname",
        "ip",
        "ifname",
        "port",
        "metrics_port",
        "system_reserved",
        "state_message",
        "machine_id",
        "proxy_mode",
        "proxy_ready",
    }
)
_CORE_STATUS_UPDATE_STMT = (
    update(Worker)
    .where(Worker.id == bindparam("b_id"))
    .values(
        status=bindparam("b_status"),
        heartbeat_time=bindparam("b_hb"),
        updated_at=bindparam("b_updated_at"),
    )
)


def _same_utc_timestamp(
    a: Optional[datetime.datetime], b: Optional[datetime.datetime]
) -> bool:
    if a is None or b is None:
        return a is b
    if a.tzinfo is None:
        a = a.replace(tzinfo=datetime.timezone.utc)
    if b.tzinfo is None:
        b = b.replace(tzinfo=datetime.timezone.utc)
    return a == b


def _clone_cached_worker_telemetry(
    prev: Worker,
    status: WorkerStatus,
    heartbeat_time: Optional[datetime.datetime],
    updated_at_utc: datetime.datetime,
) -> Worker:
    """Build a fresh detached cached Worker from a warm copy without ORM overhead."""
    copied = prev.model_copy(
        update={
            "status": status,
            "heartbeat_time": heartbeat_time,
            "updated_at": updated_at_utc,
        }
    )
    copied_dict = copied.__dict__
    copied_dict.pop("_public_view_cache", None)
    copied_dict.pop("_public_json_cache", None)
    copied_dict.pop("_eval_key_digest", None)
    copied_dict.pop("_eval_key_digest_router", None)
    copied_dict.pop("_identity_json_bytes", None)
    copied_dict["_eval_cache_immutable"] = True
    _carry_forward_eval_digests(prev, copied)
    return copied


def _row_matches_telemetry_fast_path(
    row,
    report: dict,
    prev_cached: Optional[Worker],
    now_utc: datetime.datetime,
) -> Tuple[bool, Optional[datetime.datetime]]:
    """Return ``(eligible, effective_heartbeat_time)`` for Core telemetry flush."""
    if (
        prev_cached is None
        or not isinstance(prev_cached, Worker)
        or prev_cached.deleted_at is not None
        or "status" not in report
    ):
        return False, None
    maint = parse_raw_maintenance(row.maintenance)
    if (
        row.state != WorkerStateEnum.READY
        or row.state_message is not None
        or bool(row.unreachable)
        or bool(maint and maint.enabled)
    ):
        return False, None
    if not _same_utc_timestamp(prev_cached.updated_at, row.updated_at):
        return False, None
    for key, value in report.items():
        if key in _TELEMETRY_ONLY_STATUS_FIELDS:
            continue
        if key not in _STATUS_REPORT_NON_TELEMETRY_FIELDS:
            return False, None
        row_val = (
            parse_raw_system_reserved(row.system_reserved)
            if key == "system_reserved"
            else getattr(row, key)
        )
        if row_val != value:
            return False, None
    incoming_hb = report.get("heartbeat_time")
    eff_hb = (
        row.heartbeat_time
        if incoming_hb is None or _is_older(incoming_hb, row.heartbeat_time)
        else incoming_hb
    )
    if is_heartbeat_offline(
        SimpleNamespace(heartbeat_time=eff_hb),
        envs.WORKER_HEARTBEAT_GRACE_PERIOD,
        now_utc,
    )[0]:
        return False, None
    return True, eff_hb


def _status_cache_ttl() -> int:
    return (
        _HA_STATUS_CACHE_TTL_SECONDS
        if is_distributed_cache_enabled()
        else _SINGLE_NODE_STATUS_CACHE_TTL_SECONDS
    )


# High-frequency telemetry fields written on every status sync. Changes limited
# to these fields are routed only to local UI subscribers (when present) rather
# than emitting control-plane Worker events or cross-replica coordinator noise.
_TELEMETRY_ONLY_STATUS_FIELDS = frozenset({"status", "heartbeat_time"})
_HA_TELEMETRY_PUBLISH_CONCURRENCY = 32
_HA_TELEMETRY_PUBLISH_TIMEOUT_SECONDS = 5.0
_MAX_PENDING_TELEMETRY_PUBLISH_TASKS = 2
_telemetry_publish_tasks: Set[asyncio.Task] = set()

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
    if (
        not isinstance(worker, Worker)
        or worker.deleted_at is not None
        or not _WORKER_COLUMN_KEYS.issubset(worker.__dict__)
    ):
        return None
    state = inspect(worker, raiseerr=False)
    if state is not None and state.session is not None and hasattr(session, "expunge"):
        session.expunge(worker)
    for col_name in _WORKER_UTC_DATETIME_COLUMNS:
        value = worker.__dict__.get(col_name)
        if isinstance(value, datetime.datetime) and value.tzinfo is None:
            worker.__dict__[col_name] = value.replace(tzinfo=datetime.timezone.utc)
    worker.__dict__["_eval_cache_immutable"] = True
    return worker


def _write_through_flushed_workers(
    session,
    workers: List[Worker],
    commit_gens_before: Dict[int, int],
    control_plane_ids: Set[int],
) -> List[Worker]:
    """Populate ``WorkerService.get_by_id`` cache for rows just committed by the
    locked status flush, skipping any row touched by another local commit, and
    return detached telemetry-only workers for UI watch delivery."""
    ttl = _status_cache_ttl()
    telemetry_workers: List[Worker] = []
    for worker in workers:
        is_control_plane = worker.id in control_plane_ids
        expected_gen = commit_gens_before.get(worker.id, 0) + (
            1 if is_control_plane else 0
        )
        if get_worker_commit_gen(worker.id) != expected_gen:
            continue
        prev_cached = (
            get_cache_by_key_sync(WorkerService.get_by_id, worker.id)
            if not is_control_plane
            else None
        )
        cached = _detach_worker_for_cache(session, worker)
        if cached is not None:
            if prev_cached is not None:
                _carry_forward_eval_digests(prev_cached, cached)
            set_cache_by_key_sync(
                WorkerService.get_by_id, worker.id, value=cached, ttl=ttl
            )
            record_worker_status_snapshot(worker.id, cached.updated_at, cached.status)
            if not is_control_plane:
                telemetry_workers.append(cached)
        else:
            invalidate_cache_by_key_sync(
                WorkerService.get_by_id, worker.id, sync_coordinator=False
            )
    return telemetry_workers


def _needs_control_plane_reconcile(worker: Worker) -> bool:
    """Keep publishing control-plane Worker events while a worker is not READY,
    unreachable, or in maintenance so transient WorkerController failures retry
    on subsequent status reports."""
    return (
        worker.state != WorkerStateEnum.READY
        or bool(worker.unreachable)
        or bool(worker.maintenance and worker.maintenance.enabled)
    )


async def _publish_distributed_telemetry(telemetry_workers: List[Worker]) -> None:
    """Publish telemetry-only worker updates to the distributed coordinator
    with bounded concurrency and timeout so coordinator slowness never stalls
    DB status or heartbeat flushes."""
    sem = asyncio.Semaphore(_HA_TELEMETRY_PUBLISH_CONCURRENCY)

    async def _publish_one(worker: Worker) -> None:
        async with sem:
            await event_bus.publish(
                WORKER_STATUS_TOPIC,
                Event(type=EventType.UPDATED, data=worker, id=worker.id),
            )

    try:
        await asyncio.wait_for(
            asyncio.gather(
                *(_publish_one(worker) for worker in telemetry_workers),
                return_exceptions=True,
            ),
            timeout=_HA_TELEMETRY_PUBLISH_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError:
        logger.warning(
            "Timed out publishing %d worker telemetry update(s) to coordinator",
            len(telemetry_workers),
        )


def _spawn_distributed_telemetry_publish(telemetry_workers: List[Worker]) -> None:
    if len(_telemetry_publish_tasks) >= _MAX_PENDING_TELEMETRY_PUBLISH_TASKS:
        logger.warning(
            "Skipping distributed publish of %d worker telemetry update(s): "
            "previous coordinator publish tasks are still in flight",
            len(telemetry_workers),
        )
        return
    task = asyncio.create_task(_publish_distributed_telemetry(telemetry_workers))
    _telemetry_publish_tasks.add(task)
    task.add_done_callback(_telemetry_publish_tasks.discard)


async def _load_locked_status_workers(
    session,
    reports: Dict[int, dict],
    worker_ids: List[int],
) -> List[Worker]:
    """Fetch and lock Worker rows in primary-key order for status updates."""
    load_options = (
        [defer(Worker.status)]
        if all("status" in reports[wid] for wid in worker_ids)
        else None
    )
    return await Worker.all_by_ids(
        session,
        worker_ids,
        for_update=True,
        refresh=True,
        options=load_options,
    )


async def _write_worker_status_orm(
    session,
    reports: Dict[int, dict],
    worker_ids: List[int],
    flush_updated_at: datetime.datetime,
    *,
    auto_commit: bool = True,
    locked_workers: Optional[List[Worker]] = None,
) -> Tuple[List[Worker], Dict[int, int], Set[int]]:
    """Apply status reports via locked Worker ORM rows (handles cache misses and
    control-plane state/metadata transitions)."""
    workers = (
        locked_workers
        if locked_workers is not None
        else await _load_locked_status_workers(session, reports, worker_ids)
    )
    control_plane_ids: Set[int] = set()
    workers = [worker for worker in workers if worker.deleted_at is None]
    for worker in workers:
        report = reports[worker.id]
        tracked_fields = (report.keys() - _TELEMETRY_ONLY_STATUS_FIELDS) | {
            "state",
            "state_message",
        }
        before = {field: getattr(worker, field, None) for field in tracked_fields}
        for key, value in report.items():
            # A report carries the time it was received; a heartbeat
            # flushed after that is newer and is kept.
            if key == "heartbeat_time" and _is_older(value, worker.heartbeat_time):
                continue
            setattr(worker, key, value)
        worker.updated_at = flush_updated_at
        worker.compute_state()
        if _needs_control_plane_reconcile(worker) or any(
            getattr(worker, field, None) != prev for field, prev in before.items()
        ):
            control_plane_ids.add(worker.id)

    commit_gens_before = {
        worker.id: get_worker_commit_gen(worker.id) for worker in workers
    }
    await WorkerService(session).batch_update(
        workers,
        auto_commit=auto_commit,
        sync_coordinator=False,
        publish_event_ids=control_plane_ids,
        evict_by_id_cache=False,
    )
    return workers, commit_gens_before, control_plane_ids


_PRE_SERIALIZE_STATUS_THRESHOLD = 50


def _serialize_worker_statuses(
    statuses: Dict[int, WorkerStatus],
) -> Dict[int, PreSerializedJSON]:
    result: Dict[int, PreSerializedJSON] = {}
    for wid, status in statuses.items():
        if has_non_finite_float(status):
            # Leave invalid reports for post-lock bind_processor rejection so
            # only the offending worker's report is dropped.
            continue
        result[wid] = PreSerializedJSON(status.model_dump_json(by_alias=True))
    return result


async def _write_worker_status(reports: Dict[int, dict]) -> None:  # noqa: C901
    """Write status reports to their workers in one transaction.

    Warm READY workers whose reports only update telemetry fields take a locked
    Core ``UPDATE`` fast path, bypassing SQLAlchemy ORM unit-of-work overhead;
    cache misses and control-plane transitions fall back to the ORM path in the
    same transaction.

    Args:
        reports: The reports to write, by worker id.

    Raises:
        _ReportsRejected: Applying or writing the reports failed after the
            worker rows were locked.
    """
    ordered_ids = sorted(reports)
    all_have_status = all("status" in reports[wid] for wid in ordered_ids)
    warm_cache: Dict[int, Worker] = {}
    if all_have_status:
        from gpustack.server.cache import fast_memory_cache_dict_and_affixes

        fast_dict, key_prefix, key_suffix = fast_memory_cache_dict_and_affixes(
            WorkerService.get_by_id
        )
        if fast_dict is not None:
            for wid in ordered_ids:
                cached = fast_dict.get(f"{key_prefix}{wid}{key_suffix}")
                if isinstance(cached, Worker):
                    warm_cache[wid] = cached
        else:
            for wid in ordered_ids:
                cached = get_cache_by_key_sync(WorkerService.get_by_id, wid)
                if isinstance(cached, Worker):
                    warm_cache[wid] = cached

    pre_serialized_statuses: Dict[int, PreSerializedJSON] = {}
    if len(warm_cache) > _PRE_SERIALIZE_STATUS_THRESHOLD:
        to_serialize = {
            wid: reports[wid]["status"]
            for wid in warm_cache
            if isinstance(reports[wid].get("status"), WorkerStatus)
        }
        if to_serialize:
            pre_serialized_statuses = await asyncio.to_thread(
                _serialize_worker_statuses, to_serialize
            )

    telemetry_workers: List[Worker] = []
    async with async_session() as session:
        now_utc = datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0)
        flush_updated_at = now_utc.replace(tzinfo=None)
        if not warm_cache or not session_dialect_name(session):
            locked_workers = await _load_locked_status_workers(
                session, reports, ordered_ids
            )
            try:
                workers, commit_gens_before, control_plane_ids = (
                    await _write_worker_status_orm(
                        session,
                        reports,
                        ordered_ids,
                        flush_updated_at,
                        auto_commit=True,
                        locked_workers=locked_workers,
                    )
                )
            except Exception as e:
                if isinstance(e, StatementError):
                    e.hide_parameters = True
                raise _ReportsRejected(str(e)) from e
            telemetry_workers = _write_through_flushed_workers(
                session, workers, commit_gens_before, control_plane_ids
            )
        else:
            lock_stmt = (
                select(
                    Worker.id,
                    Worker.state,
                    Worker.state_message,
                    Worker.unreachable,
                    raw_worker_maintenance_text_column().label("maintenance"),
                    Worker.deleted_at,
                    Worker.heartbeat_time,
                    Worker.updated_at,
                    Worker.advertise_address,
                    Worker.hostname,
                    Worker.ip,
                    Worker.ifname,
                    Worker.port,
                    Worker.metrics_port,
                    raw_worker_system_reserved_text_column().label("system_reserved"),
                    Worker.machine_id,
                    Worker.proxy_mode,
                    Worker.proxy_ready,
                )
                .where(Worker.id.in_(ordered_ids))
                .order_by(Worker.id)
                .with_for_update()
            )
            conn = await session.connection()
            locked_rows = (await conn.execute(lock_stmt)).fetchall()
            fast_updates: List[
                Tuple[int, Worker, WorkerStatus, Optional[datetime.datetime], int]
            ] = []
            bulk_params: List[dict] = []
            slow_ids: List[int] = []
            try:
                for row in locked_rows:
                    if row.deleted_at is not None:
                        continue
                    prev_cached = warm_cache.get(row.id)
                    eligible, eff_hb = _row_matches_telemetry_fast_path(
                        row, reports[row.id], prev_cached, now_utc
                    )
                    if eligible and prev_cached is not None:
                        status_val = reports[row.id]["status"]
                        bulk_params.append(
                            {
                                "b_id": row.id,
                                "b_status": pre_serialized_statuses.get(
                                    row.id, status_val
                                ),
                                "b_hb": eff_hb,
                                "b_updated_at": flush_updated_at,
                            }
                        )
                        fast_updates.append(
                            (
                                row.id,
                                prev_cached,
                                status_val,
                                eff_hb,
                                get_worker_commit_gen(row.id),
                            )
                        )
                    else:
                        slow_ids.append(row.id)

                if bulk_params:
                    conn = await session.connection()
                    await conn.execute(_CORE_STATUS_UPDATE_STMT, bulk_params)

                slow_workers: List[Worker] = []
                slow_gens: Dict[int, int] = {}
                slow_cp_ids: Set[int] = set()
                if slow_ids:
                    slow_workers, slow_gens, slow_cp_ids = (
                        await _write_worker_status_orm(
                            session,
                            reports,
                            slow_ids,
                            flush_updated_at,
                            auto_commit=True,
                        )
                    )
                elif bulk_params:
                    await session.commit()
            except Exception as e:
                if isinstance(e, StatementError):
                    e.hide_parameters = True
                raise _ReportsRejected(str(e)) from e

            ttl = _status_cache_ttl()
            if fast_updates:
                # Mirror ORM telemetry-only batch_update local cache evictions
                # so watch replays and name/cluster lookups do not serve stale
                # worker status after a Core UPDATE flush.
                _clear_replay_index_for_class(Worker)
                invalidate_cache_by_key_sync(
                    _key=class_key("cached_all")(None, Worker),
                    sync_coordinator=False,
                )
            for wid, prev_cached, status_val, eff_hb, gen_before in fast_updates:
                invalidate_cache_by_key_sync(
                    WorkerService.get_by_name,
                    prev_cached.name,
                    sync_coordinator=False,
                )
                invalidate_cache_by_key_sync(
                    WorkerService.get_by_cluster_id_name,
                    prev_cached.cluster_id,
                    prev_cached.name,
                    sync_coordinator=False,
                )
                if get_worker_commit_gen(wid) != gen_before:
                    continue
                cached = _clone_cached_worker_telemetry(
                    prev_cached, status_val, eff_hb, now_utc
                )
                set_cache_by_key_sync(
                    WorkerService.get_by_id, wid, value=cached, ttl=ttl
                )
                record_worker_status_snapshot(wid, now_utc, status_val)
                telemetry_workers.append(cached)
            if slow_workers:
                telemetry_workers.extend(
                    _write_through_flushed_workers(
                        session, slow_workers, slow_gens, slow_cp_ids
                    )
                )
    if telemetry_workers:
        if event_bus.has_distributed_coordinator():
            _spawn_distributed_telemetry_publish(telemetry_workers)
        elif event_bus.has_subscribers(WORKER_STATUS_TOPIC):
            for worker in telemetry_workers:
                event_bus.publish_local(
                    WORKER_STATUS_TOPIC,
                    Event(type=EventType.UPDATED, data=worker, id=worker.id),
                )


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
