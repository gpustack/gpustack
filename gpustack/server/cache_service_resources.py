"""Read cache reservations without depending on worker telemetry."""

from typing import Dict, Iterable, List, Optional, Set

from sqlalchemy import Text, cast, or_
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.schemas.cache_services import CacheServiceInstance
from gpustack.schemas.models import ModelInstance
from gpustack.schemas.workers import SystemReserved, Worker
from gpustack.utils.unit import byte_to_gib
from gpustack.policies.base import Allocated
from gpustack.policies.resource_view import ResourceView


def cache_ram_by_worker(instances: Iterable[CacheServiceInstance]) -> Dict[int, int]:
    ram: Dict[int, int] = {}
    for instance in instances:
        if getattr(instance, "deleted_at", None) is not None:
            continue
        claim = getattr(instance, "computed_resource_claim", None)
        if claim:
            ram[instance.worker_id] = ram.get(instance.worker_id, 0) + (
                claim.get("ram") or 0
            )
    return ram


async def get_cache_ram_by_worker(
    session: AsyncSession,
    cluster_id: Optional[int] = None,
    worker_id: Optional[int] = None,
    worker_ids: Optional[List[int]] = None,
) -> Dict[int, int]:
    """Load the reservations used by one scheduling pass or worker API read.

    No execution state filter: preparing and restarting instances keep their
    reservations. A failed read propagates rather than suggesting free RAM.
    """
    fields = {}
    if cluster_id is not None:
        fields["cluster_id"] = cluster_id
    if worker_id is not None:
        fields["worker_id"] = worker_id
    if worker_ids is not None:
        if not worker_ids:
            return {}
        instances = await CacheServiceInstance.all_by_fields(
            session,
            fields,
            extra_conditions=[CacheServiceInstance.worker_id.in_(worker_ids)],
        )
    else:
        instances = await CacheServiceInstance.all_by_fields(session, fields)
    return cache_ram_by_worker(instances)


def cache_resource_reservations(
    instances: Iterable[CacheServiceInstance],
) -> Dict[int, Allocated]:
    """Adapt cache instance declarations to the scheduler's resource accounting."""
    return {
        worker_id: Allocated(ram=ram, vram={})
        for worker_id, ram in cache_ram_by_worker(instances).items()
    }


async def load_resource_view(
    session: AsyncSession,
    model_instances: List[ModelInstance],
    cluster_id: Optional[int] = None,
    worker_ids: Optional[List[int]] = None,
) -> ResourceView:
    """Build one accounting view for selection, scoring, and evaluation.

    Args:
        session: Caller-owned session; reads run in its current transaction.
        model_instances: Model bindings the view accounts for.
        cluster_id: Limit cache reservations to one cluster.
        worker_ids: Limit cache reservations to these Workers; an empty list
            reads none.

    Returns:
        A view combining the model bindings with cache-service reservations.
    """
    ram = await get_cache_ram_by_worker(
        session, cluster_id=cluster_id, worker_ids=worker_ids
    )
    return ResourceView(
        model_instances,
        {worker_id: Allocated(ram=value, vram={}) for worker_id, value in ram.items()},
    )


def subordinate_owner_clause(cluster_id: int, worker_ids: Set[int]):
    """Match rows whose subordinate_workers JSON lists any locked Worker."""
    subordinate_json = cast(ModelInstance.distributed_servers, Text)
    worker_matches = [
        pattern
        for wid in sorted(worker_ids)
        for pattern in (
            subordinate_json.like(f'%"worker_id":{wid},%'),
            subordinate_json.like(f'%"worker_id":{wid}}}%'),
            subordinate_json.like(f'%"worker_id": {wid},%'),
            subordinate_json.like(f'%"worker_id": {wid}}}%'),
        )
    ]
    return (
        (ModelInstance.cluster_id == cluster_id)
        & ModelInstance.deleted_at.is_(None)
        & ModelInstance.distributed_servers.is_not(None)
        & (
            subordinate_json.like('%"subordinate_workers":[{%')
            | subordinate_json.like('%"subordinate_workers": [{%')
        )
        & or_(*worker_matches)
    )


async def locked_cache_reservations(
    session: AsyncSession, cluster_id: int, worker_ids: Set[int]
) -> Dict[int, Allocated]:
    """Read current cache rows after locking Workers and model instances."""
    if not worker_ids:
        return {}
    statement = (
        select(CacheServiceInstance)
        .where(
            CacheServiceInstance.cluster_id == cluster_id,
            CacheServiceInstance.worker_id.in_(sorted(worker_ids)),
            CacheServiceInstance.deleted_at.is_(None),
        )
        .order_by(CacheServiceInstance.id)
        .with_for_update()
        .execution_options(populate_existing=True, autoflush=False)
    )
    return cache_resource_reservations((await session.exec(statement)).all())


def available_ram(worker: Worker, resources: ResourceView) -> Optional[int]:
    memory = worker.status.memory if worker.status else None
    if memory is None or memory.total is None:
        return None
    reserved = worker.system_reserved or SystemReserved()
    # Match config defaults without changing the persisted worker snapshot.
    capacity_worker = worker.model_copy(
        update={
            "system_reserved": SystemReserved(
                ram=reserved.ram or 0, vram=reserved.vram or 0
            )
        }
    )
    return resources.allocatable(capacity_worker).ram


def cache_ram_error(
    worker: Worker, resources: ResourceView, required: int
) -> Optional[str]:
    available = available_ram(worker, resources)
    if available is None:
        return f"Memory capacity unavailable for worker '{worker.name}'"
    if required > available:
        return (
            f"Insufficient RAM on worker '{worker.name}': the cache service "
            f"requires {byte_to_gib(required)} GiB, but only "
            f"{byte_to_gib(available)} GiB is available for allocation."
        )
    return None


async def lock_cache_placement(
    session: AsyncSession,
    cluster_id: int,
    worker_id: int,
    claim: Optional[Dict[str, int]],
) -> Optional[str]:
    """Hold one Worker through the instance write, which commits the transaction."""
    ram = (claim or {}).get("ram", 0)
    if not ram:
        return None
    workers = await Worker.all_by_ids(
        session, [worker_id], for_update=True, refresh=True
    )
    if (
        not workers
        or workers[0].deleted_at is not None
        or workers[0].cluster_id != cluster_id
    ):
        return f"Worker {worker_id} is no longer available."
    statement = (
        select(ModelInstance)
        .where(
            ModelInstance.cluster_id == cluster_id,
            ModelInstance.deleted_at.is_(None),
            (ModelInstance.worker_id == worker_id)
            | subordinate_owner_clause(cluster_id, {worker_id}),
        )
        .order_by(ModelInstance.id)
        .with_for_update()
        .execution_options(populate_existing=True, autoflush=False)
    )
    models = (await session.exec(statement)).all()
    reservations = await locked_cache_reservations(session, cluster_id, {worker_id})
    return cache_ram_error(workers[0], ResourceView(models, reservations), ram)
