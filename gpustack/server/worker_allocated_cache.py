"""Server-side allocation caches for worker and GPU resource displays.

Cached at one key per worker (``WorkerAllocated.worker.{id}``) so that a
single ModelInstance write only invalidates the workers actually bound to
that instance — heartbeats from unrelated workers still hit cache without
triggering recompute. Lists load missing entries in batches, sharing
the same keys and invalidations as individual reads.

Invalidation point is ModelInstanceService's mutation methods — every
create / update / delete (and their batch variants) calls
``invalidate_workers_allocated`` with the affected worker_ids after
commit, so worker.status.allocated stays in sync with the ModelInstance
table.

Cache-service RAM uses a shared worker-indexed snapshot. CacheServiceInstanceService
and CacheServiceService invalidate it after committing instance mutations or
parent-service deletion, through the cross-server cache channel.
Scheduling reads cache reservations directly from its database session.

UPDATE caveat: when an UPDATE reassigns an instance to a different
worker (rare; rescheduling), only the NEW worker's cache is dropped
here — the previous worker's cache stays until the next read after TTL
expires, or until the next mutation that touches it. The bounded
staleness is acceptable for the rescheduling case; chasing strict
correctness would require capturing the pre-update state via SQLAlchemy
history hooks.

Mirrors the K8s scheduler NodeInfo cache: derive Allocated from current
workload→node bindings; recompute is driven by workload mutations, not
by node heartbeats.
"""

import asyncio
from contextlib import AsyncExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import logging
from typing import Dict, Iterable, Iterator, List, Optional, Set
from uuid import uuid4

from sqlalchemy.orm import load_only
from sqlmodel import select, or_
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.policies.base import Allocated
from gpustack.policies.resource_view import compute_workers_allocated
from gpustack.schemas.models import ModelInstance
from gpustack.server.cache import delete_cache_by_key, locked_cached
from gpustack.server.db import async_session

logger = logging.getLogger(__name__)

# Bound the number of parameters in each IN clause on large fleets.
_ALLOCATION_BATCH_SIZE = 1000
_model_cache = locked_cached()
_entry_lock = asyncio.Lock()

CACHE_RAM_KEY = "CacheServiceInstance.worker_ram"
_cache_ram_lock = asyncio.Lock()
_cache_ram_revision: Optional[str] = None
_cache_ram: Dict[int, int] = {}
_bound_session: ContextVar[Optional[AsyncSession]] = ContextVar(
    "_worker_allocated_bound_session", default=None
)


@contextmanager
def bind_allocation_session(session: Optional[AsyncSession]) -> Iterator[None]:
    """Bind a caller-owned AsyncSession for allocation cache misses in this task.

    Callers that already hold an open DB session wrap allocation lookups in this
    context manager so cache misses reuse that session instead of opening a
    nested pool connection, while preserving 1-argument lookup signatures for
    callers and test stubs.
    """
    if session is None:
        yield
        return
    token = _bound_session.set(session)
    try:
        yield
    finally:
        _bound_session.reset(token)


def _cache_key_for(worker_id: int) -> str:
    return f"WorkerAllocated.worker.{worker_id}"


@dataclass(slots=True)
class _AllocationEntry:
    value: Optional[Allocated] = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


async def _allocation_entries(worker_ids: Iterable[int]) -> Dict[int, _AllocationEntry]:
    keys = {wid: _cache_key_for(wid) for wid in worker_ids}
    if not keys:
        return {}

    # Publish empty entries together before any database I/O. Invalidation
    # detaches an entry, so an in-flight read cannot repopulate a stale key.
    # The in-process cache stores entries by reference and performs no I/O.
    # Avoid scheduling timeout tasks while the publication lock is held.
    async with _entry_lock:
        values = await _model_cache.cache.multi_get(list(keys.values()), timeout=0)
        entries = dict(zip(keys, values))
        new = []
        for wid, key in keys.items():
            if entries.get(wid) is None:
                entries[wid] = _AllocationEntry()
                new.append((key, entries[wid]))
        if new:
            await _model_cache.cache.multi_set(new, ttl=_model_cache.ttl, timeout=0)
        return entries


def model_bindings_statement(worker_ids: List[int], *columns):
    """Select every instance that may hold resources on the given workers.

    Args:
        worker_ids: The workers of interest.
        columns: ModelInstance columns to load besides those used for accounting.
    """
    # A subordinate can be on this page even if its primary is not. Its binding
    # lives in JSON, so match it in the portable aggregation step.
    return (
        select(ModelInstance)
        .where(
            or_(
                ModelInstance.worker_id.in_(worker_ids),
                ModelInstance.distributed_servers.is_not(None),
            )
        )
        .options(
            load_only(
                ModelInstance.worker_id,
                ModelInstance.computed_resource_claim,
                ModelInstance.gpu_type,
                ModelInstance.gpu_indexes,
                ModelInstance.role,
                ModelInstance.deleted_at,
                ModelInstance.distributed_servers,
                ModelInstance.sleep_status,
                *columns,
            )
        )
    )


async def _query_model_allocations(
    worker_ids: List[int], *, session: Optional[AsyncSession] = None
) -> Dict[int, Allocated]:
    if session is None:
        bound = _bound_session.get()
        if bound is not None:
            rows = (await bound.exec(model_bindings_statement(worker_ids))).all()
        else:
            async with async_session() as new_session:
                rows = (
                    await new_session.exec(model_bindings_statement(worker_ids))
                ).all()
    else:
        rows = (await session.exec(model_bindings_statement(worker_ids))).all()
    return compute_workers_allocated(rows, worker_ids)


async def _fill_model_allocations(
    entries: Dict[int, _AllocationEntry],
    worker_ids: List[int],
    *,
    session: Optional[AsyncSession] = None,
) -> None:
    async with AsyncExitStack() as stack:
        missing = []
        # Overlapping pages and single-worker reads share locks in ID order.
        for worker_id in sorted(worker_ids):
            entry = entries[worker_id]
            await stack.enter_async_context(entry.lock)
            if entry.value is None:
                missing.append(worker_id)
        if not missing:
            return

        values = await _query_model_allocations(missing, session=session)
        for worker_id, value in values.items():
            entries[worker_id].value = value


async def _get_model_workers_allocated(
    worker_ids: Iterable[int],
    *,
    allow_partial: bool = False,
    session: Optional[AsyncSession] = None,
) -> Dict[int, Allocated]:
    entries = await _allocation_entries(worker_ids)
    missing = [wid for wid, entry in entries.items() if entry.value is None]
    for start in range(0, len(missing), _ALLOCATION_BATCH_SIZE):
        batch = missing[start : start + _ALLOCATION_BATCH_SIZE]
        try:
            await _fill_model_allocations(entries, batch, session=session)
        except Exception:
            if not allow_partial:
                raise
            logger.exception("Could not read allocations for %d workers", len(batch))
    return {
        wid: entry.value for wid, entry in entries.items() if entry.value is not None
    }


async def _get_model_worker_allocated(
    worker_id: int, *, session: Optional[AsyncSession] = None
) -> Allocated:
    # Watch events only need one worker. Avoid a batch and its lock on a hit.
    entry = await _model_cache.get_from_cache(_cache_key_for(worker_id))
    if entry is not None:
        if entry.value is not None:
            return entry.value
        async with entry.lock:
            if entry.value is not None:
                return entry.value
    return (await _get_model_workers_allocated([worker_id], session=session))[worker_id]


@locked_cached(key=CACHE_RAM_KEY)
async def _get_cache_ram_revision() -> str:
    """Use the shared cache's expiry and invalidation to version the snapshot."""
    return uuid4().hex


async def _get_cache_workers_ram(
    *, session: Optional[AsyncSession] = None
) -> Dict[int, int]:
    """Share one reservation snapshot across worker lists and watch subscribers."""
    from gpustack.server.cache_service_resources import get_cache_ram_by_worker

    global _cache_ram_revision, _cache_ram
    revision = await _get_cache_ram_revision()
    if revision == _cache_ram_revision:
        return _cache_ram
    async with _cache_ram_lock:
        revision = await _get_cache_ram_revision()
        if revision != _cache_ram_revision:
            if session is None:
                bound = _bound_session.get()
                if bound is not None:
                    ram = await get_cache_ram_by_worker(bound)
                else:
                    async with async_session() as new_session:
                        ram = await get_cache_ram_by_worker(new_session)
            else:
                ram = await get_cache_ram_by_worker(session)
            # A commit can invalidate the revision while this read is in flight.
            # Keep its original revision so subsequent readers reload the snapshot.
            _cache_ram, _cache_ram_revision = ram, revision
        return _cache_ram


async def invalidate_cache_workers_ram() -> None:
    """Invalidate the reservation snapshot locally and on other servers."""
    await delete_cache_by_key(_key=CACHE_RAM_KEY)


def _with_ram(allocated: Allocated, ram: int = 0) -> Allocated:
    """Copy a shared cache entry, adding RAM held outside of model instances."""
    return Allocated(
        ram=allocated.ram + ram,
        vram=dict(allocated.vram),
        cpu_millicores=allocated.cpu_millicores,
        vram_by_type={
            gpu_type: dict(vram) for gpu_type, vram in allocated.vram_by_type.items()
        },
    )


async def get_worker_model_allocated(
    worker_id: int, *, session: Optional[AsyncSession] = None
) -> Allocated:
    """Read model allocations without loading cache-service RAM claims."""
    return _with_ram(await _get_model_worker_allocated(worker_id, session=session))


async def get_workers_model_allocated(
    worker_ids: Iterable[int],
    *,
    session: Optional[AsyncSession] = None,
) -> Dict[int, Allocated]:
    """Read model allocations by worker without loading cache-service RAM claims."""
    models = await _get_model_workers_allocated(worker_ids, session=session)
    return {wid: _with_ram(model) for wid, model in models.items()}


async def get_worker_allocated(
    worker_id: int, *, session: Optional[AsyncSession] = None
) -> Allocated:
    """Combine cached model allocations with committed cache reservations."""
    model_allocated = await _get_model_worker_allocated(worker_id, session=session)
    cache_ram = await _get_cache_workers_ram(session=session)
    return _with_ram(model_allocated, cache_ram.get(worker_id, 0))


async def get_workers_allocated(
    worker_ids: Iterable[int],
    *,
    session: Optional[AsyncSession] = None,
) -> Dict[int, Allocated]:
    """Share the reservation snapshot with single-worker and watch lookups.

    Workers whose model allocations cannot be read are omitted, so callers can
    conservatively report their capacity as unavailable.
    """
    models = await _get_model_workers_allocated(
        worker_ids, allow_partial=True, session=session
    )
    if not models:
        return {}
    cache_ram = await _get_cache_workers_ram(session=session)
    return {
        wid: _with_ram(model, cache_ram.get(wid, 0)) for wid, model in models.items()
    }


async def invalidate_workers_allocated(instances: Iterable[ModelInstance]) -> None:
    """Drop cached Allocated for every worker bound to any of the given
    instances — main worker plus distributed subordinates.

    Accepts an iterable so single-instance writes pass ``[instance]`` and
    batch writes pass the batch directly; deduplication across the union
    keeps the actual ``delete_cache_by_key`` calls minimal.
    """
    worker_ids: Set[int] = set()
    for inst in instances:
        if inst.worker_id is not None:
            worker_ids.add(inst.worker_id)
        dservers = inst.distributed_servers
        if dservers and dservers.subordinate_workers:
            for sw in dservers.subordinate_workers:
                if sw.worker_id is not None:
                    worker_ids.add(sw.worker_id)
    for wid in worker_ids:
        await delete_cache_by_key(_key=_cache_key_for(wid))


def worker_gpu_configs_cache_key(worker_id: int) -> str:
    return f"WorkerGPUConfigs.worker.{worker_id}"


async def invalidate_worker_gpu_configs(
    worker_ids: Iterable[int], *, sync_coordinator: bool = True
) -> None:
    """Drop cached per-worker GPU control configs locally and across servers."""
    for worker_id in sorted(set(worker_ids)):
        await delete_cache_by_key(
            _key=worker_gpu_configs_cache_key(worker_id),
            sync_coordinator=sync_coordinator,
        )
