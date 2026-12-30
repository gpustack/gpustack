"""Live cluster-level resource load aggregation over READY workers."""

import asyncio
import json
import logging
import math
from datetime import datetime, timezone
from time import monotonic
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from cachetools import LRUCache
from sqlalchemy import Text, case, cast, func
from sqlalchemy.orm import load_only
from sqlmodel import col, select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack import envs
from gpustack.policies.resource_view import compute_workers_allocated
from gpustack.schemas.clusters import Cluster, ClusterLoadSummary, WorkerPool
from gpustack.schemas.models import Model, ModelInstance
from gpustack.schemas.workers import (
    Maintenance,
    SystemReserved,
    Worker,
    WorkerStateEnum,
    WorkerStatus,
)
from gpustack.mixins.active_record import register_post_commit_hook
from gpustack.server.bus import event_bus, event_field
from gpustack.server.cache import (
    get_cache_by_key_sync,
    has_cached_instance_of,
    is_distributed_cache_enabled,
    register_cache_clear_hook,
)
from gpustack.utils.hardware_metrics import is_gpu_partition

logger = logging.getLogger(__name__)

_CLUSTER_LOAD_CACHE_TTL_SECONDS = 5.0
_CLUSTER_LOAD_LARGE_CACHE_TTL_SECONDS = 10.0
_CLUSTER_LOAD_LARGE_MIN_WORKERS = 500
_CLUSTER_LOAD_CACHE_MIN_WORKERS = 100
_CLUSTER_WORKER_BUCKET_CACHE: Dict[int, Tuple[float, Dict[str, Any]]] = {}
_CLUSTER_LOAD_LOCKS: Dict[Tuple[int, Tuple[int, ...]], asyncio.Lock] = {}
_worker_cache_version = 0


def worker_cache_version() -> int:
    """Return a monotonically increasing version bumped on worker ORM/remote events."""
    return _worker_cache_version


async def release_clean_read_transaction(session: Any) -> bool:
    """End an open clean read transaction on any dialect so its pooled DB
    connection is returned before waiting on a singleflight lock or invoking a
    helper that acquires its own session."""
    if not isinstance(session, AsyncSession):
        return False
    if session.new or session.dirty or session.deleted:
        return False
    if not session.in_transaction():
        return True
    sync_session = getattr(session, "sync_session", session)
    if not getattr(sync_session, "expire_on_commit", True) or not session.identity_map:
        await session.commit()
        return True
    return False


async def prepare_worker_cache_read(
    session: Any,
    *,
    allow_commit: bool = False,
) -> Optional[int]:
    """Return a ``worker_cache_version()`` safe to guard a TTL cache fill on
    ``session``, or ``None`` if the caller must skip writing to the cache.

    Always reuses ``session`` (never checking out a second connection from the
    shared DB pool, which would deadlock under concurrency when the pool is full):
    - PostgreSQL / openGauss run at READ COMMITTED by default, so a clean
      session observes committed worker rows without ending its transaction.
    - MySQL / OceanBase (REPEATABLE READ) and SQLite snapshot transactions keep
      the snapshot from an earlier query until that transaction ends. Clean
      read-only callers with ``allow_commit=True`` end the prior transaction via
      ``await session.commit()`` when ``expire_on_commit`` is False (or no ORM
      objects are loaded in ``identity_map``), then capture the version. Callers
      that cannot end their transaction (``allow_commit=False``, e.g.
      ``cluster_vendors``) read on ``session`` and skip caching.

    Ending the transaction returns the connection to the pool, so a caller that
    fills the cache under a singleflight lock must also call this before waiting
    on the lock. Otherwise the waiters can hold every pooled connection while the
    lock holder waits to check one out again.
    """
    if not isinstance(session, AsyncSession):
        return None
    if session.new or session.dirty or session.deleted:
        return None
    dialect = session_dialect_name(session)
    if dialect == "postgresql":
        return worker_cache_version()
    if dialect in ("mysql", "sqlite"):
        if not session.in_transaction():
            return worker_cache_version()
        sync_session = getattr(session, "sync_session", session)
        if allow_commit and (
            not getattr(sync_session, "expire_on_commit", True)
            or not session.identity_map
        ):
            await session.commit()
            return worker_cache_version()
        return None
    return None


def _cluster_load_lock(key: Tuple[int, ...]) -> asyncio.Lock:
    loop_key = (id(asyncio.get_running_loop()), key)
    lock = _CLUSTER_LOAD_LOCKS.get(loop_key)
    if lock is None:
        if len(_CLUSTER_LOAD_LOCKS) >= 64:
            for stale_key in [
                k
                for k, existing in _CLUSTER_LOAD_LOCKS.items()
                if not existing.locked()
            ]:
                _CLUSTER_LOAD_LOCKS.pop(stale_key, None)
        lock = asyncio.Lock()
        _CLUSTER_LOAD_LOCKS[loop_key] = lock
    return lock


def _cluster_bucket_ttl(bucket: Dict[str, Any]) -> float:
    if bucket.get("workers", 0) >= _CLUSTER_LOAD_LARGE_MIN_WORKERS:
        return _CLUSTER_LOAD_LARGE_CACHE_TTL_SECONDS
    return _CLUSTER_LOAD_CACHE_TTL_SECONDS


def invalidate_cluster_load_cache(cluster_id: Optional[int] = None) -> None:
    """Clear cached raw worker aggregations for one or all clusters."""
    if cluster_id is None:
        _CLUSTER_WORKER_BUCKET_CACHE.clear()
    else:
        _CLUSTER_WORKER_BUCKET_CACHE.pop(cluster_id, None)


def _invalidate_cluster_load_on_worker_event(event: Any) -> None:
    global _worker_cache_version
    _worker_cache_version += 1
    changed = getattr(event, "changed_fields", None)
    if isinstance(changed, dict) and "cluster_id" in changed:
        invalidate_cluster_load_cache(None)
        return
    cluster_id = event_field(getattr(event, "data", None), "cluster_id")
    invalidate_cluster_load_cache(cluster_id if isinstance(cluster_id, int) else None)


register_post_commit_hook("worker", _invalidate_cluster_load_on_worker_event)
event_bus.add_remote_event_listener("worker", _invalidate_cluster_load_on_worker_event)
register_cache_clear_hook(invalidate_cluster_load_cache)


def raw_worker_status_text_column():
    """Select ``workers.status`` as plain text so PostgreSQL/asyncpg skips
    decoding large JSON payloads synchronously on the main event loop."""
    return cast(Worker.status, Text)


def raw_worker_labels_text_column():
    """Select ``workers.labels`` as plain text for off-loop or fast-path parsing."""
    return cast(Worker.labels, Text)


def raw_worker_maintenance_text_column():
    """Select ``workers.maintenance`` as plain text to skip Pydantic validation
    for default inactive rows during large-fleet scans."""
    return cast(Worker.maintenance, Text)


def raw_worker_system_reserved_text_column():
    """Select ``workers.system_reserved`` as plain text to skip Pydantic
    validation when unchanged or null during status flushes."""
    return cast(Worker.system_reserved, Text)


_INACTIVE_MAINTENANCE_JSON = frozenset(
    {
        '{"enabled": false, "message": null, "worker_proxy_heartbeat_lost": null}',
        '{"enabled":false,"message":null,"worker_proxy_heartbeat_lost":null}',
        '{"enabled": false, "message": null}',
        '{"enabled":false,"message":null}',
        '{"enabled": false}',
        '{"enabled":false}',
    }
)
_EMPTY_SYSTEM_RESERVED_JSON = frozenset(
    {
        '{"ram": null, "vram": null}',
        '{"ram":null,"vram":null}',
        "{}",
    }
)


def parse_raw_maintenance(raw: Any) -> Optional[Maintenance]:
    """Parse ``workers.maintenance`` from raw JSON text or dict with a fast path
    for the common inactive default."""
    if raw is None:
        return None
    if isinstance(raw, Maintenance):
        return raw
    if isinstance(raw, (bytes, bytearray)):
        raw = raw.decode("utf-8", errors="ignore")
    if isinstance(raw, str):
        if not raw or raw == "null":
            return None
        if raw in _INACTIVE_MAINTENANCE_JSON:
            return Maintenance.model_construct(
                enabled=False, message=None, worker_proxy_heartbeat_lost=None
            )
        return Maintenance.model_validate_json(raw)
    if isinstance(raw, dict):
        if (
            not raw.get("enabled")
            and raw.get("message") is None
            and raw.get("worker_proxy_heartbeat_lost") is None
        ):
            return Maintenance.model_construct(
                enabled=False, message=None, worker_proxy_heartbeat_lost=None
            )
        return Maintenance.model_validate(raw)
    return None


def parse_raw_labels(raw: Any) -> Dict[str, str]:
    """Parse ``workers.labels`` from raw JSON text or dict."""
    if raw is None:
        return {}
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, (bytes, bytearray)):
        raw = raw.decode("utf-8", errors="ignore")
    if isinstance(raw, str):
        if not raw or raw == "{}" or raw == "null":
            return {}
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    return {}


def parse_raw_system_reserved(raw: Any) -> Optional[SystemReserved]:
    """Parse ``workers.system_reserved`` from raw JSON text or dict."""
    if raw is None:
        return None
    if isinstance(raw, SystemReserved):
        return raw
    if isinstance(raw, (bytes, bytearray)):
        raw = raw.decode("utf-8", errors="ignore")
    if isinstance(raw, str):
        if not raw or raw == "null":
            return None
        if raw in _EMPTY_SYSTEM_RESERVED_JSON:
            return SystemReserved.model_construct(ram=None, vram=None)
        return SystemReserved.model_validate_json(raw)
    if isinstance(raw, dict):
        return SystemReserved.model_validate(raw)
    return None


_WORKER_STATUS_FETCH_CHUNK_SIZE = 1000
# Bounded process-local cache of immutable WorkerStatus payloads validated
# against authoritative DB ``updated_at`` timestamps. Keeping this separate
# from ``WorkerService.get_by_id`` lets HA replicas retain a short 15s TTL for
# mutable worker metadata while still avoiding repeated full-fleet status JSON
# reads across 30s status report intervals.
_WORKER_STATUS_SNAPSHOT_TTL_SECONDS = 90.0
_WORKER_STATUS_SNAPSHOT_CACHE: LRUCache[int, Tuple[float, datetime, Any]] = LRUCache(
    maxsize=envs.SERVER_CACHE_LOCKS_MAX_SIZE
)


def _normalize_utc(ts: Optional[datetime]) -> Optional[datetime]:
    if ts is None:
        return None
    if ts.tzinfo is None:
        return ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(timezone.utc)


def _cached_ts_not_older(
    cached_ts: Optional[datetime], db_ts: Optional[datetime]
) -> bool:
    cached_utc = _normalize_utc(cached_ts)
    db_utc = _normalize_utc(db_ts)
    if cached_utc is None or db_utc is None:
        return False
    return cached_utc >= db_utc


def record_worker_status_snapshot(
    worker_id: Optional[int],
    updated_at: Optional[datetime],
    status: Any,
) -> None:
    """Record an immutable status payload for ``(worker_id, updated_at)``."""
    if worker_id is None or status is None:
        return
    utc_ts = _normalize_utc(updated_at)
    if utc_ts is None:
        return
    now = monotonic()
    existing = _WORKER_STATUS_SNAPSHOT_CACHE.get(worker_id)
    if existing is not None:
        existing_stored_at, existing_ts, existing_status = existing
        if (now - existing_stored_at) < _WORKER_STATUS_SNAPSHOT_TTL_SECONDS:
            if existing_ts > utc_ts:
                return
            # Prefer a parsed WorkerStatus model over raw JSON text for the same timestamp.
            if (
                existing_ts == utc_ts
                and isinstance(existing_status, WorkerStatus)
                and not isinstance(status, WorkerStatus)
            ):
                return
    _WORKER_STATUS_SNAPSHOT_CACHE[worker_id] = (now, utc_ts, status)


def get_worker_status_snapshot(
    worker_id: int,
    db_updated_at: Optional[datetime],
    *,
    require_model: bool = False,
) -> Optional[Tuple[datetime, Any]]:
    """Return ``(cached_utc_ts, status)`` when fresh and at least ``db_updated_at``."""
    entry = _WORKER_STATUS_SNAPSHOT_CACHE.get(worker_id)
    if entry is None:
        return None
    stored_at, cached_ts, status = entry
    if (monotonic() - stored_at) >= _WORKER_STATUS_SNAPSHOT_TTL_SECONDS:
        _WORKER_STATUS_SNAPSHOT_CACHE.pop(worker_id, None)
        return None
    if require_model and not isinstance(status, WorkerStatus):
        return None
    if not _cached_ts_not_older(cached_ts, db_updated_at):
        return None
    return cached_ts, status


def invalidate_worker_status_snapshot(worker_id: Optional[int] = None) -> None:
    """Evict one or all entries from the immutable worker status snapshot cache."""
    if worker_id is None:
        _WORKER_STATUS_SNAPSHOT_CACHE.clear()
    else:
        _WORKER_STATUS_SNAPSHOT_CACHE.pop(worker_id, None)


register_cache_clear_hook(invalidate_worker_status_snapshot)


def worker_status_snapshot_cache_size() -> int:
    """Return the current number of cached worker status snapshots."""
    return len(_WORKER_STATUS_SNAPSHOT_CACHE)


def has_warm_worker_cache() -> bool:
    """Return True when in-memory worker or HA status-snapshot caches are warm."""
    return has_cached_instance_of(Worker) or (
        is_distributed_cache_enabled() and bool(_WORKER_STATUS_SNAPSHOT_CACHE)
    )


async def resolve_worker_statuses(
    session: AsyncSession,
    id_and_updated_at: Sequence[Tuple[Optional[int], Optional[datetime]]],
) -> Dict[int, Any]:
    """Resolve worker statuses from warm ``WorkerService.get_by_id`` or
    immutable status-snapshot cache entries whose ``updated_at`` matches the
    authoritative DB row, falling back to a raw text status projection only for
    cache misses or stale entries.

    Callers supply IDs already filtered by their own SQL tenant/cluster/state
    predicates, so visibility and freshness remain authoritative against the DB.
    """
    from gpustack.server.cache import fast_memory_cache_dict_and_affixes
    from gpustack.server.services import WorkerService

    statuses: Dict[int, Any] = {}
    miss_ids: List[int] = []
    miss_db_ts: Dict[int, Optional[datetime]] = {}
    seen_misses: set[int] = set()
    get_by_id = WorkerService.get_by_id
    fast_dict, key_prefix, key_suffix = fast_memory_cache_dict_and_affixes(get_by_id)

    for worker_id, db_updated_at in id_and_updated_at:
        if worker_id is None:
            continue
        if worker_id in statuses or worker_id in seen_misses:
            continue
        if db_updated_at is None:
            cached = None
        elif fast_dict is not None:
            cached = fast_dict.get(f"{key_prefix}{worker_id}{key_suffix}")
        else:
            cached = get_cache_by_key_sync(get_by_id, worker_id)
        if (
            cached is not None
            and isinstance(cached, Worker)
            and "status" in cached.__dict__
            and _cached_ts_not_older(cached.__dict__.get("updated_at"), db_updated_at)
        ):
            statuses[worker_id] = cached.__dict__["status"]
            continue

        snap = (
            get_worker_status_snapshot(worker_id, db_updated_at)
            if db_updated_at is not None
            else None
        )
        if snap is not None:
            statuses[worker_id] = snap[1]
        else:
            seen_misses.add(worker_id)
            miss_ids.append(worker_id)
            miss_db_ts[worker_id] = db_updated_at

    if miss_ids:
        for start in range(0, len(miss_ids), _WORKER_STATUS_FETCH_CHUNK_SIZE):
            chunk = miss_ids[start : start + _WORKER_STATUS_FETCH_CHUNK_SIZE]
            res = await session.exec(
                select(Worker.id, raw_worker_status_text_column())
                .where(col(Worker.id).in_(chunk))
                .execution_options(autoflush=False)
            )
            rows = res.all() if res is not None else []
            for wid, raw_status in rows:
                if wid is not None:
                    statuses[wid] = raw_status
                    record_worker_status_snapshot(wid, miss_db_ts.get(wid), raw_status)

    return statuses


def session_dialect_name(session: Any) -> Optional[str]:
    """Return the SQLAlchemy dialect name for a real DB session, or None for mocks."""
    if session is None or not isinstance(session, AsyncSession):
        return None
    bind = getattr(session, "bind", None)
    if bind is None:
        get_bind = getattr(session, "get_bind", None)
        if callable(get_bind):
            try:
                bind = get_bind()
            except Exception:
                bind = None
    name = getattr(getattr(bind, "dialect", None), "name", None)
    if isinstance(name, str) and name in ("postgresql", "mysql", "sqlite"):
        return name
    return None


def raw_gpu_device_count(raw_status: Any) -> int:
    """Count gpu_devices entries from a raw JSON status column without
    hydrating ``WorkerStatus``."""
    if raw_status is None:
        return 0
    if isinstance(raw_status, (str, bytes, bytearray)):
        try:
            raw_status = json.loads(raw_status)
        except (TypeError, ValueError) as e:
            logger.warning("Failed to parse raw worker status JSON: %s", e)
            return 0
    if isinstance(raw_status, dict):
        devices = raw_status.get("gpu_devices")
        return len(devices) if isinstance(devices, list) else 0
    devices = getattr(raw_status, "gpu_devices", None)
    return len(devices) if devices else 0


async def load_worker_pool_counts(
    session: AsyncSession, worker_pool_id: int
) -> Tuple[int, int]:
    """Compute (workers, ready_workers) for a worker pool without hydrating Worker rows."""
    if session_dialect_name(session) is not None:
        ready_expr = func.coalesce(
            func.sum(case((Worker.state == WorkerStateEnum.READY, 1), else_=0)), 0
        )
        res = await session.exec(
            select(func.count(Worker.id), ready_expr)
            .where(Worker.worker_pool_id == worker_pool_id)
            .execution_options(autoflush=False)
        )
        row = res.one() if res is not None else (0, 0)
        return int(row[0] or 0), int(row[1] or 0)

    res = await session.exec(
        select(Worker.state)
        .where(Worker.worker_pool_id == worker_pool_id)
        .execution_options(autoflush=False)
    )
    states = res.all() if res is not None else []
    if not isinstance(states, list):
        return 0, 0
    total = len(states)
    ready = sum(
        1 for st in states if getattr(st, "value", st) == WorkerStateEnum.READY.value
    )
    return total, ready


async def load_cluster_summary_counts(
    session: AsyncSession,
    cluster_id: int,
    *,
    use_cache: bool = True,
) -> Tuple[int, int, int, int]:
    """Compute (workers, ready_workers, gpus, models) for a cluster using
    warm worker caches or lightweight column projections instead of eager-loading
    full Worker/Model ORM rows.
    """
    cached = _CLUSTER_WORKER_BUCKET_CACHE.get(cluster_id) if use_cache else None
    if cached is not None and (monotonic() - cached[0]) < _cluster_bucket_ttl(
        cached[1]
    ):
        bucket = cached[1]
        total_workers = bucket["workers"]
        ready_workers = bucket["ready_workers"]
        total_gpus = bucket["gpus"]
    elif session_dialect_name(session) is not None and has_warm_worker_cache():
        worker_res = await session.exec(
            select(Worker.id, Worker.updated_at, Worker.state)
            .where(Worker.cluster_id == cluster_id)
            .execution_options(autoflush=False)
        )
        light_rows = worker_res.all() if worker_res is not None else []
        if not isinstance(light_rows, list):
            light_rows = list(light_rows)
        statuses_by_id = await resolve_worker_statuses(
            session, [(row[0], row[1]) for row in light_rows]
        )
        total_workers = len(light_rows)
        ready_workers = 0
        total_gpus = 0
        for wid, _, st in light_rows:
            if getattr(st, "value", st) == WorkerStateEnum.READY.value:
                ready_workers += 1
            total_gpus += raw_gpu_device_count(statuses_by_id.get(wid))
    else:
        worker_res = await session.exec(
            select(Worker.state, raw_worker_status_text_column())
            .where(Worker.cluster_id == cluster_id)
            .execution_options(autoflush=False)
        )
        rows = worker_res.all() if worker_res is not None else []
        if not isinstance(rows, list):
            rows = []
        total_workers = len(rows)
        ready_workers = 0
        total_gpus = 0
        for st, raw_status in rows:
            if getattr(st, "value", st) == WorkerStateEnum.READY.value:
                ready_workers += 1
            total_gpus += raw_gpu_device_count(raw_status)

    model_res = await session.exec(
        select(func.count(Model.id))
        .where(Model.cluster_id == cluster_id)
        .execution_options(autoflush=False)
    )
    raw_models = model_res.one() if model_res is not None else 0
    total_models = raw_models if isinstance(raw_models, int) else 0
    return total_workers, ready_workers, total_gpus, total_models


async def populate_worker_pool_counts(
    session: AsyncSession, worker_pool: WorkerPool
) -> None:
    """Attach lightweight worker counts to a WorkerPool without eager-loading workers."""
    if worker_pool.id is None:
        return
    workers, ready_workers = await load_worker_pool_counts(session, worker_pool.id)
    worker_pool._workers = workers
    worker_pool._ready_workers = ready_workers


async def populate_cluster_summary_counts(
    session: AsyncSession,
    cluster: Cluster,
    *,
    use_cache: bool = True,
) -> None:
    """Attach lightweight summary counts to a Cluster without eager-loading workers or models."""
    if cluster.id is None:
        return
    workers, ready_workers, gpus, models = await load_cluster_summary_counts(
        session, cluster.id, use_cache=use_cache
    )
    cluster._workers = workers
    cluster._ready_workers = ready_workers
    cluster._gpus = gpus
    cluster._models = models


def _finite_number(value: object) -> Optional[float]:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _get_attr(obj: object, key: str) -> object:
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(key)
    return getattr(obj, key, None)


def _memory_utilization_rate(memory: object) -> Optional[float]:
    rate = _finite_number(_get_attr(memory, "utilization_rate"))
    if rate is not None:
        return rate
    used = _finite_number(_get_attr(memory, "used"))
    total = _finite_number(_get_attr(memory, "total"))
    if used is not None and total is not None and total > 0:
        return (used / total) * 100.0
    return None


def _avg_and_max(values: Sequence[float]) -> tuple[Optional[float], Optional[float]]:
    if not values:
        return None, None
    return round(sum(values) / len(values), 1), round(max(values), 1)


def _avg_and_max_from_stats(
    total: float, count: int, maximum: Optional[float]
) -> tuple[Optional[float], Optional[float]]:
    if count <= 0 or maximum is None:
        return None, None
    return round(total / count, 1), round(maximum, 1)


def _accumulate_rate_stat(
    rate: Optional[float], total: float, count: int, maximum: Optional[float]
) -> tuple[float, int, Optional[float]]:
    if rate is None:
        return total, count, maximum
    return (
        total + rate,
        count + 1,
        rate if maximum is None or rate > maximum else maximum,
    )


def _is_mig_partition(device: object) -> bool:
    if isinstance(device, dict):
        return str(device.get("uuid") or "").upper().startswith("MIG-")
    return is_gpu_partition(device)


def _accumulate_memory(
    memory: object,
    rates: List[float],
    total: int,
    used: int,
    has_used: bool,
) -> tuple[int, int, bool]:
    if memory is None:
        return total, used, has_used
    rate = _memory_utilization_rate(memory)
    if rate is not None:
        rates.append(rate)
    mem_total = _finite_number(_get_attr(memory, "total"))
    if mem_total is not None and mem_total > 0:
        total += int(mem_total)
    mem_used = _finite_number(_get_attr(memory, "used"))
    if mem_used is not None and mem_used >= 0:
        used += int(mem_used)
        has_used = True
    return total, used, has_used


def _accumulate_memory_stats(
    memory: object,
    rate_sum: float,
    rate_count: int,
    rate_max: Optional[float],
    total: int,
    used: int,
    has_used: bool,
) -> tuple[float, int, Optional[float], int, int, bool]:
    if memory is None:
        return rate_sum, rate_count, rate_max, total, used, has_used
    rate = _memory_utilization_rate(memory)
    rate_sum, rate_count, rate_max = _accumulate_rate_stat(
        rate, rate_sum, rate_count, rate_max
    )
    mem_total = _finite_number(_get_attr(memory, "total"))
    if mem_total is not None and mem_total > 0:
        total += int(mem_total)
    mem_used = _finite_number(_get_attr(memory, "used"))
    if mem_used is not None and mem_used >= 0:
        used += int(mem_used)
        has_used = True
    return rate_sum, rate_count, rate_max, total, used, has_used


def _instance_worker_ids(instances: Iterable[ModelInstance]) -> set[int]:
    referenced: set[int] = set()
    for mi in instances:
        wid = getattr(mi, "worker_id", None)
        if wid is not None:
            referenced.add(wid)
        dist = getattr(mi, "distributed_servers", None)
        subs = getattr(dist, "subordinate_workers", None) if dist is not None else None
        if subs:
            for sw in subs:
                sw_id = getattr(sw, "worker_id", None)
                if sw_id is not None:
                    referenced.add(sw_id)
    return referenced


def _compute_allocated_vram(
    instances: Iterable[ModelInstance],
    ready_worker_ids: Iterable[int],
    vram_total: Optional[int],
) -> tuple[Optional[int], Optional[float]]:
    if vram_total is None:
        return None, None
    active_instances = [
        mi for mi in instances if getattr(mi, "deleted_at", None) is None
    ]
    if not active_instances:
        return 0, 0.0
    referenced_ids = _instance_worker_ids(active_instances)
    if not referenced_ids:
        return 0, 0.0
    ready_set = (
        ready_worker_ids
        if isinstance(ready_worker_ids, (set, frozenset))
        else set(ready_worker_ids)
    )
    relevant_worker_ids = referenced_ids & ready_set
    if not relevant_worker_ids:
        return 0, 0.0
    allocated_by_worker = compute_workers_allocated(
        active_instances, relevant_worker_ids
    )
    vram_allocated = sum(
        int(vram)
        for allocated in allocated_by_worker.values()
        for vram in allocated.vram.values()
        if vram
    )
    return vram_allocated, round((vram_allocated / vram_total) * 100.0, 1)


def compute_cluster_load_summary(
    workers: Iterable[Worker],
    instances: Iterable[ModelInstance] = (),
) -> ClusterLoadSummary:
    """Summarize live GPU/VRAM/CPU/RAM load from READY workers only."""
    ready_workers: List[Worker] = [
        worker
        for worker in workers
        if getattr(worker, "deleted_at", None) is None
        and worker.state == WorkerStateEnum.READY
    ]
    if not ready_workers:
        return ClusterLoadSummary(ready_workers=0, online_gpus=0)

    ready_worker_ids: List[int] = []
    online_gpus = 0
    gpu_rates: List[float] = []
    vram_rates: List[float] = []
    cpu_rates: List[float] = []
    ram_rates: List[float] = []

    vram_total, vram_used, has_vram_used = 0, 0, False
    ram_total, ram_used, has_ram_used = 0, 0, False

    for worker in ready_workers:
        if worker.id is not None:
            ready_worker_ids.append(worker.id)
        status = worker.status
        if status is None:
            continue

        cpu_rate = _finite_number(
            _get_attr(getattr(status, "cpu", None), "utilization_rate")
        )
        if cpu_rate is not None:
            cpu_rates.append(cpu_rate)

        ram_total, ram_used, has_ram_used = _accumulate_memory(
            getattr(status, "memory", None),
            ram_rates,
            ram_total,
            ram_used,
            has_ram_used,
        )

        devices = getattr(status, "gpu_devices", None) or []
        online_gpus += len(devices)
        for device in devices:
            if not _is_mig_partition(device):
                gpu_rate = _finite_number(
                    _get_attr(_get_attr(device, "core"), "utilization_rate")
                )
                if gpu_rate is not None:
                    gpu_rates.append(gpu_rate)
            vram_total, vram_used, has_vram_used = _accumulate_memory(
                _get_attr(device, "memory"),
                vram_rates,
                vram_total,
                vram_used,
                has_vram_used,
            )

    gpu_avg, gpu_max = _avg_and_max(gpu_rates)
    vram_avg, vram_max = _avg_and_max(vram_rates)
    cpu_avg, cpu_max = _avg_and_max(cpu_rates)
    ram_avg, ram_max = _avg_and_max(ram_rates)

    vram_total_out: Optional[int] = vram_total if vram_total > 0 else None
    vram_used_out: Optional[int] = (
        vram_used if vram_total_out is not None and has_vram_used else None
    )
    vram_allocated_out, vram_allocation_rate = _compute_allocated_vram(
        instances, ready_worker_ids, vram_total_out
    )

    ram_total_out: Optional[int] = ram_total if ram_total > 0 else None
    ram_used_out: Optional[int] = (
        ram_used if ram_total_out is not None and has_ram_used else None
    )

    return ClusterLoadSummary(
        ready_workers=len(ready_workers),
        online_gpus=online_gpus,
        gpu_utilization=gpu_avg,
        gpu_utilization_max=gpu_max,
        vram_utilization=vram_avg,
        vram_utilization_max=vram_max,
        vram_used=vram_used_out,
        vram_allocated=vram_allocated_out,
        vram_total=vram_total_out,
        vram_allocation_rate=vram_allocation_rate,
        cpu_utilization=cpu_avg,
        cpu_utilization_max=cpu_max,
        ram_utilization=ram_avg,
        ram_utilization_max=ram_max,
        ram_used=ram_used_out,
        ram_total=ram_total_out,
    )


def _cluster_needs_vram_allocation(cluster: Cluster) -> bool:
    for worker in cluster.cluster_workers or []:
        if (
            getattr(worker, "deleted_at", None) is None
            and worker.state == WorkerStateEnum.READY
            and worker.status is not None
            and (getattr(worker.status, "gpu_devices", None) or [])
        ):
            return True
    return False


async def populate_clusters_load(
    session: AsyncSession,
    clusters: Sequence[Cluster],
) -> None:
    """Compute and attach live load summaries for a batch of clusters in one DB read."""
    if not clusters:
        return

    gpu_cluster_ids = [
        cluster.id
        for cluster in clusters
        if cluster.id is not None and _cluster_needs_vram_allocation(cluster)
    ]

    instances_by_cluster: Dict[int, List[ModelInstance]] = {}
    if gpu_cluster_ids:
        statement = (
            select(ModelInstance)
            .options(
                load_only(
                    ModelInstance.id,
                    ModelInstance.cluster_id,
                    ModelInstance.worker_id,
                    ModelInstance.gpu_indexes,
                    ModelInstance.gpu_type,
                    ModelInstance.role,
                    ModelInstance.computed_resource_claim,
                    ModelInstance.distributed_servers,
                    ModelInstance.deleted_at,
                )
            )
            .where(
                col(ModelInstance.cluster_id).in_(gpu_cluster_ids),
                ModelInstance.deleted_at.is_(None),
            )
        )
        all_instances = (await session.exec(statement)).all()
        for instance in all_instances:
            if instance.cluster_id is not None:
                instances_by_cluster.setdefault(instance.cluster_id, []).append(
                    instance
                )

    for cluster in clusters:
        cluster._load = compute_cluster_load_summary(
            cluster.cluster_workers or [],
            instances_by_cluster.get(cluster.id, ()),
        )


def _parse_raw_worker_status(raw_status: Any) -> Any:
    if raw_status is None:
        return None
    if isinstance(raw_status, (str, bytes, bytearray)):
        try:
            raw_status = json.loads(raw_status)
        except (TypeError, ValueError) as e:
            logger.warning("Failed to parse raw worker status JSON: %s", e)
            return None
        if not isinstance(raw_status, dict):
            return None
    return raw_status


def _aggregate_raw_cluster_workers(
    rows: Sequence[Tuple[Optional[int], Optional[int], Any, Any, Any]],
) -> Dict[int, Dict[str, Any]]:
    """Aggregate summary counts and live load metrics per cluster from raw rows."""
    by_cluster: Dict[int, Dict[str, Any]] = {}
    for worker_id, cluster_id, state, deleted_at, raw_status in rows:
        if cluster_id is None:
            continue
        bucket = by_cluster.get(cluster_id)
        if bucket is None:
            bucket = {
                "workers": 0,
                "ready_workers": 0,
                "gpus": 0,
                "live_ready_workers": 0,
                "ready_worker_ids": set(),
                "online_gpus": 0,
                "gpu_rate_sum": 0.0,
                "gpu_rate_count": 0,
                "gpu_rate_max": None,
                "vram_rate_sum": 0.0,
                "vram_rate_count": 0,
                "vram_rate_max": None,
                "cpu_rate_sum": 0.0,
                "cpu_rate_count": 0,
                "cpu_rate_max": None,
                "ram_rate_sum": 0.0,
                "ram_rate_count": 0,
                "ram_rate_max": None,
                "vram_total": 0,
                "vram_used": 0,
                "has_vram_used": False,
                "ram_total": 0,
                "ram_used": 0,
                "has_ram_used": False,
                "has_ready_gpu": False,
            }
            by_cluster[cluster_id] = bucket

        bucket["workers"] += 1
        is_ready = getattr(state, "value", state) == WorkerStateEnum.READY.value
        if is_ready:
            bucket["ready_workers"] += 1

        status = _parse_raw_worker_status(raw_status)
        devices = _get_attr(status, "gpu_devices") or []
        if not isinstance(devices, list):
            devices = []
        bucket["gpus"] += len(devices)

        if deleted_at is not None or not is_ready:
            continue

        bucket["live_ready_workers"] += 1
        if worker_id is not None:
            bucket["ready_worker_ids"].add(worker_id)
        if status is None:
            continue

        cpu_rate = _finite_number(
            _get_attr(_get_attr(status, "cpu"), "utilization_rate")
        )
        (
            bucket["cpu_rate_sum"],
            bucket["cpu_rate_count"],
            bucket["cpu_rate_max"],
        ) = _accumulate_rate_stat(
            cpu_rate,
            bucket["cpu_rate_sum"],
            bucket["cpu_rate_count"],
            bucket["cpu_rate_max"],
        )

        (
            bucket["ram_rate_sum"],
            bucket["ram_rate_count"],
            bucket["ram_rate_max"],
            bucket["ram_total"],
            bucket["ram_used"],
            bucket["has_ram_used"],
        ) = _accumulate_memory_stats(
            _get_attr(status, "memory"),
            bucket["ram_rate_sum"],
            bucket["ram_rate_count"],
            bucket["ram_rate_max"],
            bucket["ram_total"],
            bucket["ram_used"],
            bucket["has_ram_used"],
        )

        if devices:
            bucket["has_ready_gpu"] = True
            bucket["online_gpus"] += len(devices)
            for device in devices:
                if not _is_mig_partition(device):
                    gpu_rate = _finite_number(
                        _get_attr(_get_attr(device, "core"), "utilization_rate")
                    )
                    (
                        bucket["gpu_rate_sum"],
                        bucket["gpu_rate_count"],
                        bucket["gpu_rate_max"],
                    ) = _accumulate_rate_stat(
                        gpu_rate,
                        bucket["gpu_rate_sum"],
                        bucket["gpu_rate_count"],
                        bucket["gpu_rate_max"],
                    )
                (
                    bucket["vram_rate_sum"],
                    bucket["vram_rate_count"],
                    bucket["vram_rate_max"],
                    bucket["vram_total"],
                    bucket["vram_used"],
                    bucket["has_vram_used"],
                ) = _accumulate_memory_stats(
                    _get_attr(device, "memory"),
                    bucket["vram_rate_sum"],
                    bucket["vram_rate_count"],
                    bucket["vram_rate_max"],
                    bucket["vram_total"],
                    bucket["vram_used"],
                    bucket["has_vram_used"],
                )

    return by_cluster


def _build_cluster_load_from_bucket(
    bucket: Optional[Dict[str, Any]],
    instances: Iterable[ModelInstance],
) -> ClusterLoadSummary:
    if not bucket or bucket["live_ready_workers"] == 0:
        return ClusterLoadSummary(ready_workers=0, online_gpus=0)

    gpu_avg, gpu_max = _avg_and_max_from_stats(
        bucket["gpu_rate_sum"], bucket["gpu_rate_count"], bucket["gpu_rate_max"]
    )
    vram_avg, vram_max = _avg_and_max_from_stats(
        bucket["vram_rate_sum"], bucket["vram_rate_count"], bucket["vram_rate_max"]
    )
    cpu_avg, cpu_max = _avg_and_max_from_stats(
        bucket["cpu_rate_sum"], bucket["cpu_rate_count"], bucket["cpu_rate_max"]
    )
    ram_avg, ram_max = _avg_and_max_from_stats(
        bucket["ram_rate_sum"], bucket["ram_rate_count"], bucket["ram_rate_max"]
    )

    vram_total_out: Optional[int] = (
        bucket["vram_total"] if bucket["vram_total"] > 0 else None
    )
    vram_used_out: Optional[int] = (
        bucket["vram_used"]
        if vram_total_out is not None and bucket["has_vram_used"]
        else None
    )
    vram_allocated_out, vram_allocation_rate = _compute_allocated_vram(
        instances, bucket["ready_worker_ids"], vram_total_out
    )

    ram_total_out: Optional[int] = (
        bucket["ram_total"] if bucket["ram_total"] > 0 else None
    )
    ram_used_out: Optional[int] = (
        bucket["ram_used"]
        if ram_total_out is not None and bucket["has_ram_used"]
        else None
    )

    return ClusterLoadSummary(
        ready_workers=bucket["live_ready_workers"],
        online_gpus=bucket["online_gpus"],
        gpu_utilization=gpu_avg,
        gpu_utilization_max=gpu_max,
        vram_utilization=vram_avg,
        vram_utilization_max=vram_max,
        vram_used=vram_used_out,
        vram_allocated=vram_allocated_out,
        vram_total=vram_total_out,
        vram_allocation_rate=vram_allocation_rate,
        cpu_utilization=cpu_avg,
        cpu_utilization_max=cpu_max,
        ram_utilization=ram_avg,
        ram_utilization_max=ram_max,
        ram_used=ram_used_out,
        ram_total=ram_total_out,
    )


async def _fetch_uncached_cluster_buckets(
    session: AsyncSession, uncached_ids: List[int]
) -> Dict[int, Dict[str, Any]]:
    if session_dialect_name(session) is not None and has_warm_worker_cache():
        stmt = select(
            Worker.id,
            Worker.updated_at,
            Worker.cluster_id,
            Worker.state,
            Worker.deleted_at,
        ).where(col(Worker.cluster_id).in_(uncached_ids))
        worker_res = await session.exec(stmt.execution_options(autoflush=False))
        light_rows = worker_res.all() if worker_res is not None else []
        if not isinstance(light_rows, list):
            light_rows = list(light_rows)
        statuses_by_id = await resolve_worker_statuses(
            session, [(row[0], row[1]) for row in light_rows]
        )
        worker_rows = [
            (row[0], row[2], row[3], row[4], statuses_by_id.get(row[0]))
            for row in light_rows
        ]
    else:
        stmt = select(
            Worker.id,
            Worker.cluster_id,
            Worker.state,
            Worker.deleted_at,
            raw_worker_status_text_column(),
        ).where(col(Worker.cluster_id).in_(uncached_ids))
        worker_res = await session.exec(stmt.execution_options(autoflush=False))
        worker_rows = worker_res.all() if worker_res is not None else []
        if not isinstance(worker_rows, list):
            worker_rows = list(worker_rows)

    if len(worker_rows) > 100:
        return await asyncio.to_thread(_aggregate_raw_cluster_workers, worker_rows)
    return _aggregate_raw_cluster_workers(worker_rows)


async def _load_cluster_worker_buckets(
    session: AsyncSession, cluster_ids: Sequence[int]
) -> Dict[int, Dict[str, Any]]:
    now = monotonic()
    buckets: Dict[int, Dict[str, Any]] = {}
    uncached_ids: List[int] = []
    for cid in cluster_ids:
        cached = _CLUSTER_WORKER_BUCKET_CACHE.get(cid)
        if cached is not None and (now - cached[0]) < _cluster_bucket_ttl(cached[1]):
            buckets[cid] = cached[1]
        else:
            uncached_ids.append(cid)

    if not uncached_ids:
        return buckets

    lock_key = tuple(sorted(set(uncached_ids)))
    # Release the pooled connection before queueing on the lock: the lock holder
    # checks one out again after its own commit, so waiters must not pin the pool.
    await prepare_worker_cache_read(session, allow_commit=True)
    async with _cluster_load_lock(lock_key):
        now = monotonic()
        still_uncached: List[int] = []
        for cid in uncached_ids:
            cached = _CLUSTER_WORKER_BUCKET_CACHE.get(cid)
            if cached is not None and (now - cached[0]) < _cluster_bucket_ttl(
                cached[1]
            ):
                buckets[cid] = cached[1]
            else:
                still_uncached.append(cid)
        if not still_uncached:
            return buckets

        captured_version = await prepare_worker_cache_read(session, allow_commit=True)
        fetched = await _fetch_uncached_cluster_buckets(session, still_uncached)

        fill_ts = monotonic()
        can_store = (
            captured_version is not None and worker_cache_version() == captured_version
        )
        for cid in still_uncached:
            bucket = fetched.get(cid)
            if bucket is not None:
                buckets[cid] = bucket
                if can_store and bucket["workers"] > _CLUSTER_LOAD_CACHE_MIN_WORKERS:
                    _CLUSTER_WORKER_BUCKET_CACHE[cid] = (fill_ts, bucket)
                else:
                    _CLUSTER_WORKER_BUCKET_CACHE.pop(cid, None)
            else:
                _CLUSTER_WORKER_BUCKET_CACHE.pop(cid, None)
    return buckets


async def populate_clusters_summary_and_load(
    session: AsyncSession,
    clusters: Sequence[Cluster],
) -> None:
    """Populate summary counts and live load for clusters using raw projections,
    avoiding full Worker/Model ORM and Pydantic ``WorkerStatus`` hydration."""
    if not clusters:
        return

    cluster_ids = [cluster.id for cluster in clusters if cluster.id is not None]
    if not cluster_ids:
        return

    buckets = await _load_cluster_worker_buckets(session, cluster_ids)

    model_res = await session.exec(
        select(Model.cluster_id, func.count(Model.id))
        .where(col(Model.cluster_id).in_(cluster_ids))
        .group_by(Model.cluster_id)
        .execution_options(autoflush=False)
    )
    model_counts: Dict[int, int] = {}
    if model_res is not None:
        for cid, cnt in model_res.all():
            if cid is not None and isinstance(cnt, int):
                model_counts[cid] = cnt

    gpu_cluster_ids = [
        cid for cid in cluster_ids if buckets.get(cid, {}).get("has_ready_gpu")
    ]
    instances_by_cluster: Dict[int, List[ModelInstance]] = {}
    if gpu_cluster_ids:
        statement = (
            select(ModelInstance)
            .options(
                load_only(
                    ModelInstance.id,
                    ModelInstance.cluster_id,
                    ModelInstance.worker_id,
                    ModelInstance.gpu_indexes,
                    ModelInstance.gpu_type,
                    ModelInstance.role,
                    ModelInstance.computed_resource_claim,
                    ModelInstance.distributed_servers,
                    ModelInstance.deleted_at,
                )
            )
            .where(
                col(ModelInstance.cluster_id).in_(gpu_cluster_ids),
                ModelInstance.deleted_at.is_(None),
            )
        )
        all_instances = (await session.exec(statement)).all()
        for instance in all_instances:
            if instance.cluster_id is not None:
                instances_by_cluster.setdefault(instance.cluster_id, []).append(
                    instance
                )

    for cluster in clusters:
        cid = cluster.id
        bucket = buckets.get(cid) if cid is not None else None
        cluster._workers = bucket["workers"] if bucket else 0
        cluster._ready_workers = bucket["ready_workers"] if bucket else 0
        cluster._gpus = bucket["gpus"] if bucket else 0
        cluster._models = model_counts.get(cid, 0) if cid is not None else 0
        cluster._load = _build_cluster_load_from_bucket(
            bucket, instances_by_cluster.get(cid, ()) if cid is not None else ()
        )
