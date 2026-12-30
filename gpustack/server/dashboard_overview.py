"""Build the common usage dashboard for an authorized consumption scope."""

import asyncio
import json
import time
from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from cachetools import TTLCache
from sqlalchemy import and_, distinct, func, or_
from sqlalchemy.sql.selectable import Subquery
from sqlmodel import col, select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import ForbiddenException
from gpustack.api.tenant import (
    TenantContext,
    assert_cluster_visible,
    cluster_visibility_conditions,
)
from gpustack.policies.resource_view import compute_workers_allocated
from gpustack.routes.dashboard import (
    _resolve_dashboard_scope,
    aggregate_resource_claim,
)
from gpustack.schemas.clusters import Cluster, ClusterStateEnum
from gpustack.schemas.dashboard import ResourceClaim
from gpustack.schemas.dashboard_overview import (
    DashboardDeploymentSummary,
    DashboardMetrics,
    DashboardOption,
    DashboardOverview,
    DashboardResourceGroup,
    DashboardResourceItem,
    DashboardResourceSummary,
)
from gpustack.schemas.model_provider import ModelProvider
from gpustack.schemas.model_usage import ModelUsage
from gpustack.schemas.models import (
    Model,
    ModelInstance,
    ModelInstanceStateEnum,
    ModelStateEnum,
)
from gpustack.schemas.workers import Worker, WorkerStateEnum
from gpustack.mixins.active_record import register_post_commit_hook
from gpustack.server import dashboard_usage as usage
from gpustack.server.bus import event_bus
from gpustack.server.cache import register_cache_clear_hook
from gpustack.server.cluster_load import (
    _instance_worker_ids,
    prepare_worker_cache_read,
    resolve_worker_statuses,
    session_dialect_name,
    worker_cache_version,
)
from gpustack.utils.rollup_tz import resolve_rollup_tz

_overview_cache = TTLCache(maxsize=128, ttl=15)

_MAX_UNHEALTHY_ITEMS = 5
_UNHEALTHY_WORKER_STATES = {
    WorkerStateEnum.ERROR,
    WorkerStateEnum.UNREACHABLE,
    WorkerStateEnum.NOT_READY,
}
_WORKER_SEVERITY = {
    WorkerStateEnum.ERROR: 0,
    WorkerStateEnum.UNREACHABLE: 1,
    WorkerStateEnum.NOT_READY: 2,
}
_DEPLOYMENT_SEVERITY = {
    ModelStateEnum.ERROR: 0,
    ModelStateEnum.PARTIAL: 1,
}
_UNHEALTHY_REPLICA_STATES = {
    ModelInstanceStateEnum.ERROR,
    ModelInstanceStateEnum.UNREACHABLE,
}
_REPLICA_SEVERITY = {
    ModelInstanceStateEnum.ERROR: 0,
    ModelInstanceStateEnum.UNREACHABLE: 1,
}


def _state_value(state: object) -> str:
    value = getattr(state, 'value', state)
    return str(value).lower() if value is not None else 'unknown'


def _summarize_clusters(clusters: List[Cluster]) -> DashboardResourceGroup:
    states: Dict[str, int] = {}
    not_ready: List[Cluster] = []
    for cluster in clusters:
        key = _state_value(cluster.state)
        states[key] = states.get(key, 0) + 1
        if cluster.state != ClusterStateEnum.READY:
            not_ready.append(cluster)
    not_ready.sort(key=lambda item: (item.name or '', item.id or 0))
    items = [
        DashboardResourceItem(
            id=item.id or 0, name=item.name, state=_state_value(item.state)
        )
        for item in not_ready[:_MAX_UNHEALTHY_ITEMS]
    ]
    return DashboardResourceGroup(
        total=len(clusters),
        unhealthy=0,
        states=states,
        unhealthy_items=items,
    )


def _device_utilization_rate(device: object, section: str) -> Optional[float]:
    part = (
        device.get(section)
        if isinstance(device, dict)
        else getattr(device, section, None)
    )
    if part is None:
        return None
    rate = (
        part.get('utilization_rate')
        if isinstance(part, dict)
        else getattr(part, 'utilization_rate', None)
    )
    return float(rate) if rate is not None else None


def _summarize_gpu_utilization(
    workers: List[Worker],
) -> Tuple[Optional[float], Optional[float]]:
    """Average GPU and VRAM utilization across READY workers with reported values."""
    gpu_sum = 0.0
    gpu_count = 0
    vram_sum = 0.0
    vram_count = 0

    for worker in workers:
        if worker.state != WorkerStateEnum.READY:
            continue
        devices = (worker.status.gpu_devices if worker.status else None) or []
        for device in devices:
            gpu_rate = _device_utilization_rate(device, 'core')
            if gpu_rate is not None:
                gpu_sum += gpu_rate
                gpu_count += 1
            vram_rate = _device_utilization_rate(device, 'memory')
            if vram_rate is not None:
                vram_sum += vram_rate
                vram_count += 1

    gpu_utilization = round(gpu_sum / gpu_count, 1) if gpu_count > 0 else None
    vram_utilization = round(vram_sum / vram_count, 1) if vram_count > 0 else None
    return gpu_utilization, vram_utilization


def _summarize_vram_allocation(
    workers: List[Worker],
    instances: List[ModelInstance],
) -> Tuple[Optional[int], Optional[int]]:
    """Sum allocated and total VRAM in bytes across READY workers."""
    ready_worker_ids: List[int] = []
    vram_total = 0

    for worker in workers:
        if worker.state != WorkerStateEnum.READY or worker.id is None:
            continue
        ready_worker_ids.append(worker.id)
        devices = (worker.status.gpu_devices if worker.status else None) or []
        for device in devices:
            memory = (
                device.get('memory')
                if isinstance(device, dict)
                else getattr(device, 'memory', None)
            )
            if memory is None:
                continue
            total = (
                memory.get('total')
                if isinstance(memory, dict)
                else getattr(memory, 'total', None)
            )
            if total is not None and total > 0:
                vram_total += int(total)

    if vram_total <= 0:
        return None, None

    allocated_by_worker = compute_workers_allocated(instances, ready_worker_ids)
    vram_allocated = sum(
        int(vram)
        for allocated in allocated_by_worker.values()
        for vram in allocated.vram.values()
        if vram
    )
    return vram_allocated, vram_total


def _summarize_workers_and_gpus(
    workers: List[Worker],
) -> Tuple[DashboardResourceGroup, DashboardResourceGroup]:
    worker_states: Dict[str, int] = {}
    unhealthy_workers: List[Worker] = []
    gpu_states: Dict[str, int] = {}
    total_gpus = 0
    offline_gpus = 0

    for worker in workers:
        key = _state_value(worker.state)
        worker_states[key] = worker_states.get(key, 0) + 1
        is_unhealthy = worker.state in _UNHEALTHY_WORKER_STATES
        if is_unhealthy:
            unhealthy_workers.append(worker)

        devices = (worker.status.gpu_devices if worker.status else None) or []
        device_count = len(devices)
        if device_count > 0:
            total_gpus += device_count
            if is_unhealthy:
                offline_gpus += device_count
                gpu_key = 'offline'
            elif worker.state == WorkerStateEnum.MAINTENANCE:
                gpu_key = 'maintenance'
            elif worker.state == WorkerStateEnum.READY:
                gpu_key = 'online'
            else:
                gpu_key = 'initializing'
            gpu_states[gpu_key] = gpu_states.get(gpu_key, 0) + device_count

    unhealthy_workers.sort(
        key=lambda item: (
            _WORKER_SEVERITY.get(item.state, 99),
            item.name or '',
            item.id or 0,
        )
    )
    worker_group = DashboardResourceGroup(
        total=len(workers),
        unhealthy=len(unhealthy_workers),
        states=worker_states,
        unhealthy_items=[
            DashboardResourceItem(
                id=item.id or 0, name=item.name, state=_state_value(item.state)
            )
            for item in unhealthy_workers[:_MAX_UNHEALTHY_ITEMS]
        ],
    )
    gpu_group = DashboardResourceGroup(
        total=total_gpus,
        unhealthy=offline_gpus,
        states=gpu_states,
        unhealthy_items=[],
    )
    return worker_group, gpu_group


def _is_unhealthy_deployment(
    model: Model,
    unhealthy_model_ids: Optional[Set[int]] = None,
) -> bool:
    if model.state == ModelStateEnum.ERROR:
        return True
    if model.state == ModelStateEnum.PARTIAL:
        if getattr(model, 'degradations', None):
            return True
        if unhealthy_model_ids is None:
            return True
        return model.id in unhealthy_model_ids
    return False


def _summarize_deployments(
    models: List[Model],
    instances: Optional[List[ModelInstance]] = None,
) -> DashboardResourceGroup:
    unhealthy_model_ids: Optional[Set[int]] = None
    if instances is not None:
        unhealthy_model_ids = {
            instance.model_id
            for instance in instances
            if instance.state in _UNHEALTHY_REPLICA_STATES
            and instance.model_id is not None
        }
    states: Dict[str, int] = {}
    unhealthy: List[Model] = []
    for model in models:
        if (model.replicas or 0) == 0:
            states['stopped'] = states.get('stopped', 0) + 1
            continue
        if model.state is None:
            key = 'running' if (model.ready_replicas or 0) > 0 else 'pending'
        else:
            key = _state_value(model.state)
        states[key] = states.get(key, 0) + 1
        if _is_unhealthy_deployment(model, unhealthy_model_ids):
            unhealthy.append(model)
    unhealthy.sort(
        key=lambda item: (
            _DEPLOYMENT_SEVERITY.get(item.state, 99),
            item.name or '',
            item.id or 0,
        )
    )
    return DashboardResourceGroup(
        total=len(models),
        unhealthy=len(unhealthy),
        states=states,
        unhealthy_items=[
            DashboardResourceItem(
                id=item.id or 0, name=item.name, state=_state_value(item.state)
            )
            for item in unhealthy[:_MAX_UNHEALTHY_ITEMS]
        ],
    )


def _summarize_replicas(instances: List[ModelInstance]) -> DashboardResourceGroup:
    states: Dict[str, int] = {}
    unhealthy: List[ModelInstance] = []
    for instance in instances:
        key = _state_value(instance.state)
        states[key] = states.get(key, 0) + 1
        if instance.state in _UNHEALTHY_REPLICA_STATES:
            unhealthy.append(instance)
    unhealthy.sort(
        key=lambda item: (
            _REPLICA_SEVERITY.get(item.state, 99),
            item.name or '',
            item.id or 0,
        )
    )
    return DashboardResourceGroup(
        total=len(instances),
        unhealthy=len(unhealthy),
        states=states,
        unhealthy_items=[
            DashboardResourceItem(
                id=item.id or 0, name=item.name, state=_state_value(item.state)
            )
            for item in unhealthy[:_MAX_UNHEALTHY_ITEMS]
        ],
    )


_OVERVIEW_WORKER_STATS_CACHE_TTL_SECONDS = 5.0
_OVERVIEW_WORKER_STATS_LARGE_FLEET_TTL_SECONDS = 10.0
_OVERVIEW_WORKER_STATS_LARGE_FLEET_THRESHOLD = 500
_OVERVIEW_WORKER_STATS_CACHE_THRESHOLD = 100
_OVERVIEW_WORKER_STATS_TTL_CACHE: Dict[
    Optional[int], Tuple[float, "_OverviewWorkerStats"]
] = {}
_OVERVIEW_WORKER_STATS_LOCKS: Dict[Tuple[int, Optional[int]], asyncio.Lock] = {}


def _overview_stats_ttl(stats: "_OverviewWorkerStats") -> float:
    if stats.worker_group.total >= _OVERVIEW_WORKER_STATS_LARGE_FLEET_THRESHOLD:
        return _OVERVIEW_WORKER_STATS_LARGE_FLEET_TTL_SECONDS
    return _OVERVIEW_WORKER_STATS_CACHE_TTL_SECONDS


def _overview_stats_lock(owner_id: Optional[int]) -> asyncio.Lock:
    loop_key = (id(asyncio.get_running_loop()), owner_id)
    lock = _OVERVIEW_WORKER_STATS_LOCKS.get(loop_key)
    if lock is None:
        if len(_OVERVIEW_WORKER_STATS_LOCKS) >= 64:
            for stale_key in [
                k
                for k, existing in _OVERVIEW_WORKER_STATS_LOCKS.items()
                if not existing.locked()
            ]:
                _OVERVIEW_WORKER_STATS_LOCKS.pop(stale_key, None)
        lock = asyncio.Lock()
        _OVERVIEW_WORKER_STATS_LOCKS[loop_key] = lock
    return lock


@dataclass
class _OverviewWorkerStats:
    worker_group: DashboardResourceGroup
    gpu_group: DashboardResourceGroup
    gpu_utilization: Optional[float]
    vram_utilization: Optional[float]
    vram_total: int
    ready_worker_ids: List[int]
    ready_cluster_ids: Set[int]
    ready_worker_id_set: frozenset[int] = frozenset()


def invalidate_overview_worker_stats_cache(owner_id: Optional[int] = None) -> None:
    if owner_id is None:
        _OVERVIEW_WORKER_STATS_TTL_CACHE.clear()
    else:
        _OVERVIEW_WORKER_STATS_TTL_CACHE.pop(owner_id, None)


def _invalidate_overview_worker_stats_on_worker_event(_event: Any) -> None:
    invalidate_overview_worker_stats_cache()


register_post_commit_hook("worker", _invalidate_overview_worker_stats_on_worker_event)
event_bus.add_remote_event_listener(
    "worker", _invalidate_overview_worker_stats_on_worker_event
)
register_cache_clear_hook(invalidate_overview_worker_stats_cache)


def _decode_overview_gpu_devices(raw_status: Any) -> List[Any]:
    if not raw_status:
        return []
    if isinstance(raw_status, str):
        try:
            parsed = json.loads(raw_status)
        except Exception:
            return []
        if not isinstance(parsed, dict):
            return []
        raw_devs = parsed.get('gpu_devices')
        return raw_devs if isinstance(raw_devs, list) else []
    if isinstance(raw_status, dict):
        raw_devs = raw_status.get('gpu_devices')
        return raw_devs if isinstance(raw_devs, list) else []
    raw_devs = getattr(raw_status, 'gpu_devices', None)
    return raw_devs if isinstance(raw_devs, list) else []


def _gpu_state_bucket(wstate: Any, is_unhealthy: bool, is_ready: bool) -> str:
    if is_unhealthy:
        return 'offline'
    if wstate == WorkerStateEnum.MAINTENANCE:
        return 'maintenance'
    return 'online' if is_ready else 'initializing'


def _accumulate_ready_device_metrics(
    devices: Sequence[Any], include_vram_total: bool
) -> Tuple[float, int, float, int, int]:
    gpu_sum = 0.0
    gpu_count = 0
    vram_sum = 0.0
    vram_count = 0
    vram_total = 0
    for device in devices:
        if device is None:
            continue
        is_dict = isinstance(device, dict)
        gpu_rate = _device_utilization_rate(device, 'core')
        if gpu_rate is not None:
            gpu_sum += gpu_rate
            gpu_count += 1
        vram_rate = _device_utilization_rate(device, 'memory')
        if vram_rate is not None:
            vram_sum += vram_rate
            vram_count += 1
        if include_vram_total:
            memory = (
                device.get('memory') if is_dict else getattr(device, 'memory', None)
            )
            if memory is not None:
                total = (
                    memory.get('total')
                    if isinstance(memory, dict)
                    else getattr(memory, 'total', None)
                )
                if total is not None and total > 0:
                    vram_total += int(total)
    return gpu_sum, gpu_count, vram_sum, vram_count, vram_total


def _aggregate_raw_overview_workers(
    rows: Sequence[Tuple[Any, Any, Any, Any, Any]],
) -> _OverviewWorkerStats:
    worker_states: Dict[str, int] = {}
    unhealthy_workers: List[Tuple[int, str, Any]] = []
    gpu_states: Dict[str, int] = {}
    total_gpus = 0
    offline_gpus = 0
    gpu_sum = 0.0
    gpu_count = 0
    vram_sum = 0.0
    vram_count = 0
    vram_total = 0
    ready_worker_ids: List[int] = []
    ready_cluster_ids: Set[int] = set()

    for wid, wname, wcluster_id, wstate, raw_status in rows:
        key = _state_value(wstate)
        worker_states[key] = worker_states.get(key, 0) + 1
        is_unhealthy = wstate in _UNHEALTHY_WORKER_STATES
        if is_unhealthy:
            unhealthy_workers.append((wid or 0, wname or '', wstate))

        is_ready = wstate == WorkerStateEnum.READY
        if is_ready and wid is not None:
            ready_worker_ids.append(wid)
            if wcluster_id is not None:
                ready_cluster_ids.add(wcluster_id)

        devices = _decode_overview_gpu_devices(raw_status)
        device_count = len(devices)
        if device_count > 0:
            total_gpus += device_count
            if is_unhealthy:
                offline_gpus += device_count
            gpu_key = _gpu_state_bucket(wstate, is_unhealthy, is_ready)
            gpu_states[gpu_key] = gpu_states.get(gpu_key, 0) + device_count

        if is_ready and devices:
            gs, gc, vs, vc, vt = _accumulate_ready_device_metrics(
                devices, wid is not None
            )
            gpu_sum += gs
            gpu_count += gc
            vram_sum += vs
            vram_count += vc
            vram_total += vt

    unhealthy_workers.sort(
        key=lambda item: (
            _WORKER_SEVERITY.get(item[2], 99),
            item[1],
            item[0],
        )
    )
    worker_group = DashboardResourceGroup(
        total=len(rows),
        unhealthy=len(unhealthy_workers),
        states=worker_states,
        unhealthy_items=[
            DashboardResourceItem(id=item[0], name=item[1], state=_state_value(item[2]))
            for item in unhealthy_workers[:_MAX_UNHEALTHY_ITEMS]
        ],
    )
    gpu_group = DashboardResourceGroup(
        total=total_gpus,
        unhealthy=offline_gpus,
        states=gpu_states,
        unhealthy_items=[],
    )
    return _OverviewWorkerStats(
        worker_group=worker_group,
        gpu_group=gpu_group,
        gpu_utilization=round(gpu_sum / gpu_count, 1) if gpu_count > 0 else None,
        vram_utilization=round(vram_sum / vram_count, 1) if vram_count > 0 else None,
        vram_total=vram_total,
        ready_worker_ids=ready_worker_ids,
        ready_cluster_ids=ready_cluster_ids,
        ready_worker_id_set=frozenset(ready_worker_ids),
    )


async def _load_overview_worker_stats(
    session: AsyncSession,
    owner_id: Optional[int],
) -> _OverviewWorkerStats:
    now = time.monotonic()
    cached = _OVERVIEW_WORKER_STATS_TTL_CACHE.get(owner_id)
    if cached is not None and (now - cached[0]) < _overview_stats_ttl(cached[1]):
        return cached[1]

    # Release the pooled connection before queueing on the lock: the lock holder
    # checks one out again after its own commit, so waiters must not pin the pool.
    await prepare_worker_cache_read(session, allow_commit=True)
    async with _overview_stats_lock(owner_id):
        now = time.monotonic()
        cached = _OVERVIEW_WORKER_STATS_TTL_CACHE.get(owner_id)
        if cached is not None and (now - cached[0]) < _overview_stats_ttl(cached[1]):
            return cached[1]

        stmt = select(
            Worker.id,
            Worker.updated_at,
            Worker.name,
            Worker.cluster_id,
            Worker.state,
        ).where(Worker.deleted_at.is_(None))
        if owner_id is not None:
            stmt = stmt.where(Worker.owner_principal_id == owner_id)
        captured_version = await prepare_worker_cache_read(session, allow_commit=True)
        res = await session.exec(stmt.execution_options(autoflush=False))
        light_rows = list(res.all()) if res is not None else []
        statuses_by_id = await resolve_worker_statuses(
            session, [(row[0], row[1]) for row in light_rows]
        )
        rows = [
            (row[0], row[2], row[3], row[4], statuses_by_id.get(row[0]))
            for row in light_rows
        ]
        if len(rows) > _OVERVIEW_WORKER_STATS_CACHE_THRESHOLD:
            stats = await asyncio.to_thread(_aggregate_raw_overview_workers, rows)
            if (
                captured_version is not None
                and worker_cache_version() == captured_version
            ):
                _OVERVIEW_WORKER_STATS_TTL_CACHE[owner_id] = (time.monotonic(), stats)
            else:
                _OVERVIEW_WORKER_STATS_TTL_CACHE.pop(owner_id, None)
        else:
            stats = _aggregate_raw_overview_workers(rows)
            _OVERVIEW_WORKER_STATS_TTL_CACHE.pop(owner_id, None)
        return stats


async def get_resource_summary(
    session: AsyncSession,
    ctx: TenantContext,
    owner_id: Optional[int] = None,
) -> DashboardResourceSummary:
    """Summarize live system inventory in caller scope independent of usage filters."""
    statement = select(Cluster).where(
        Cluster.deleted_at.is_(None), *cluster_visibility_conditions(ctx, Cluster)
    )
    clusters = list((await session.exec(statement)).all())

    fields: Dict[str, object] = {'deleted_at': None}
    if owner_id is not None:
        fields['owner_principal_id'] = owner_id

    models = await Model.all_by_fields(session, fields=fields)
    instances = await ModelInstance.all_by_fields(session, fields=fields)

    if session_dialect_name(session):
        stats = await _load_overview_worker_stats(session, owner_id)
        worker_group = stats.worker_group
        gpu_group = stats.gpu_group
        gpu_utilization = stats.gpu_utilization
        vram_utilization = stats.vram_utilization
        vram_instances = instances
        if owner_id is not None:
            if stats.ready_cluster_ids:
                vram_instances = await ModelInstance.all_by_fields(
                    session,
                    fields={'deleted_at': None},
                    extra_conditions=[
                        col(ModelInstance.cluster_id).in_(stats.ready_cluster_ids)
                    ],
                )
            elif stats.ready_worker_ids:
                vram_instances = await ModelInstance.all_by_fields(
                    session,
                    fields={'deleted_at': None},
                    extra_conditions=[
                        col(ModelInstance.worker_id).in_(stats.ready_worker_ids)
                    ],
                )
            else:
                vram_instances = []
        if stats.vram_total <= 0:
            vram_allocated, vram_total = None, None
        elif not vram_instances:
            vram_allocated, vram_total = 0, stats.vram_total
        else:
            ready_set = stats.ready_worker_id_set or frozenset(stats.ready_worker_ids)
            relevant_worker_ids = _instance_worker_ids(vram_instances) & ready_set
            if not relevant_worker_ids:
                vram_allocated = 0
            else:
                allocated_by_worker = compute_workers_allocated(
                    vram_instances, relevant_worker_ids
                )
                vram_allocated = sum(
                    int(vram)
                    for allocated in allocated_by_worker.values()
                    for vram in allocated.vram.values()
                    if vram
                )
            vram_total = stats.vram_total
    else:
        workers = await Worker.all_by_fields(session, fields=fields)
        worker_group, gpu_group = _summarize_workers_and_gpus(workers)
        gpu_utilization, vram_utilization = _summarize_gpu_utilization(workers)
        vram_instances = instances
        if owner_id is not None:
            ready_workers = [
                worker
                for worker in workers
                if worker.state == WorkerStateEnum.READY and worker.id is not None
            ]
            ready_worker_ids = {worker.id for worker in ready_workers}
            ready_cluster_ids = {
                worker.cluster_id
                for worker in ready_workers
                if getattr(worker, 'cluster_id', None) is not None
            }
            if ready_cluster_ids:
                vram_instances = await ModelInstance.all_by_fields(
                    session,
                    fields={'deleted_at': None},
                    extra_conditions=[
                        col(ModelInstance.cluster_id).in_(ready_cluster_ids)
                    ],
                )
            elif ready_worker_ids:
                vram_instances = await ModelInstance.all_by_fields(
                    session,
                    fields={'deleted_at': None},
                    extra_conditions=[
                        col(ModelInstance.worker_id).in_(ready_worker_ids)
                    ],
                )
            else:
                vram_instances = []
        vram_allocated, vram_total = _summarize_vram_allocation(workers, vram_instances)

    return DashboardResourceSummary(
        clusters=_summarize_clusters(clusters),
        workers=worker_group,
        gpus=gpu_group,
        deployments=_summarize_deployments(models, instances),
        replicas=_summarize_replicas(instances),
        gpu_utilization=gpu_utilization,
        vram_utilization=vram_utilization,
        vram_allocated=vram_allocated,
        vram_total=vram_total,
    )


async def _list_local_active_models(
    session: AsyncSession,
    local_period_tokens: Dict[int, int],
    cluster_id: Optional[int] = None,
    owner_id: Optional[int] = None,
    consumer_id: Optional[int] = None,
    *,
    before_date: Optional[date] = None,
    local_today_tokens: Optional[Dict[int, int]] = None,
    local_period_requests: Optional[Dict[int, int]] = None,
    detail_days: Optional[Set[date]] = None,
) -> List[DashboardDeploymentSummary]:
    today_tokens_map = local_today_tokens or {}
    period_requests_map = local_period_requests or {}
    if detail_days:
        lifetime_src = usage.lifetime_source(
            consumer_id,
            cluster_id,
            before_date,
            detail_days=detail_days,
        )
        c = lifetime_src.c
        usage_sum_query = (
            select(
                c.model_id.label('model_id'),
                func.sum(c.input_tokens + c.output_tokens).label('total_token_count'),
            )
            .where(c.model_id.is_not(None), c.provider_id.is_(None))
            .group_by(c.model_id)
            .alias('usage_sum')
        )
    else:
        usage_sum_query = select(
            ModelUsage.model_id.label('model_id'),
            func.sum(
                ModelUsage.prompt_token_count + ModelUsage.completion_token_count
            ).label('total_token_count'),
        ).where(
            ModelUsage.model_id.is_not(None),
            ModelUsage.provider_id.is_(None),
        )
        if before_date is not None:
            usage_sum_query = usage_sum_query.where(ModelUsage.date < before_date)
        if consumer_id is not None:
            usage_sum_query = usage_sum_query.where(
                ModelUsage.consumer_principal_id == consumer_id
            )
        if cluster_id is not None:
            usage_sum_query = usage_sum_query.where(ModelUsage.cluster_id == cluster_id)
        usage_sum_query = usage_sum_query.group_by(ModelUsage.model_id).alias(
            'usage_sum'
        )

    statement = select(
        Model.id,
        Model.name,
        Model.categories,
        func.count(distinct(ModelInstance.id)).label('instance_count'),
        usage_sum_query.c.total_token_count,
    ).where(
        Model.deleted_at.is_(None),
    )
    if cluster_id is not None:
        statement = statement.where(Model.cluster_id == cluster_id)
    if owner_id is not None:
        statement = statement.where(Model.owner_principal_id == owner_id)

    statement = (
        statement.outerjoin(
            ModelInstance,
            and_(
                Model.id == ModelInstance.model_id,
                ModelInstance.deleted_at.is_(None),
            ),
        )
        .outerjoin(usage_sum_query, Model.id == usage_sum_query.c.model_id)
        .group_by(Model.id, usage_sum_query.c.total_token_count)
    )
    results = (await session.exec(statement)).all()

    summaries: List[DashboardDeploymentSummary] = []
    for row in results:
        period_tokens = local_period_tokens.get(row.id, 0)
        period_requests = period_requests_map.get(row.id, 0)
        if row.instance_count == 0 and period_tokens == 0 and period_requests == 0:
            continue
        lifetime_tokens = int(row.total_token_count or 0) + today_tokens_map.get(
            row.id, 0
        )
        summaries.append(
            DashboardDeploymentSummary(
                id=row.id,
                name=row.name,
                categories=row.categories,
                instance_count=row.instance_count,
                token_count=max(lifetime_tokens, period_tokens),
                period_token_count=period_tokens,
            )
        )
    return summaries


async def _list_external_active_models(
    session: AsyncSession,
    external_period_tokens: Dict[Tuple[int, str], int],
    owner_id: Optional[int] = None,
    consumer_id: Optional[int] = None,
    *,
    before_date: Optional[date] = None,
    external_today_tokens: Optional[Dict[Tuple[int, str], int]] = None,
    external_period_requests: Optional[Dict[Tuple[int, str], int]] = None,
) -> List[DashboardDeploymentSummary]:
    today_tokens_map = external_today_tokens or {}
    period_requests_map = external_period_requests or {}
    if owner_id is None:
        all_providers = await ModelProvider.all_by_fields(
            session, fields={'deleted_at': None}
        )
    else:
        stmt = select(ModelProvider).where(
            ModelProvider.deleted_at.is_(None),
            or_(
                ModelProvider.owner_principal_id == owner_id,
                ModelProvider.owner_principal_id.is_(None),
            ),
        )
        all_providers = list((await session.exec(stmt)).all())
    if not all_providers:
        return []

    provider_ids = [p.id for p in all_providers]
    provider_id_to_name = {p.id: p.name for p in all_providers}
    configured_models = {
        (p.id, m.name): m for p in all_providers for m in (p.models or [])
    }

    total_tokens = func.sum(
        ModelUsage.prompt_token_count + ModelUsage.completion_token_count
    )
    statement = (
        select(
            ModelUsage.provider_id,
            ModelUsage.model_name,
            total_tokens.label('total_token_count'),
        )
        .where(
            col(ModelUsage.provider_id).in_(provider_ids),
            ModelUsage.model_id.is_(None),
        )
        .group_by(ModelUsage.provider_id, ModelUsage.model_name)
    )
    if before_date is not None:
        statement = statement.where(ModelUsage.date < before_date)
    if consumer_id is not None:
        statement = statement.where(ModelUsage.consumer_principal_id == consumer_id)
    usage_rows = (await session.exec(statement)).all()

    lifetime_by_key = {
        (int(row.provider_id), str(row.model_name)): int(row.total_token_count or 0)
        for row in usage_rows
        if row.provider_id is not None and row.model_name
    }
    candidate_keys = {
        key
        for key in lifetime_by_key
        if key in configured_models
        or external_period_tokens.get(key, 0) > 0
        or period_requests_map.get(key, 0) > 0
    }
    for key, period_tokens in external_period_tokens.items():
        if period_tokens > 0 and key[0] in provider_id_to_name:
            candidate_keys.add(key)
    for key, period_requests in period_requests_map.items():
        if period_requests > 0 and key[0] in provider_id_to_name:
            candidate_keys.add(key)

    summaries: List[DashboardDeploymentSummary] = []
    for provider_id, model_name in candidate_keys:
        key = (provider_id, model_name)
        period_tokens = external_period_tokens.get(key, 0)
        lifetime_tokens = lifetime_by_key.get(key, 0) + today_tokens_map.get(key, 0)
        model = configured_models.get(key)
        summaries.append(
            DashboardDeploymentSummary(
                provider_id=provider_id,
                provider_name=provider_id_to_name.get(provider_id, 'Unknown Provider'),
                name=model_name,
                instance_count=0,
                token_count=max(lifetime_tokens, period_tokens),
                period_token_count=period_tokens,
                categories=([model.category] if model and model.category else None),
            )
        )
    return summaries


async def _hydrate_local_resource_claims(
    session: AsyncSession, summaries: List[DashboardDeploymentSummary]
) -> None:
    local_ids = [item.id for item in summaries if item.id is not None]
    if not local_ids:
        return
    instances: List[ModelInstance] = await ModelInstance.all_by_fields(
        session,
        fields={'deleted_at': None},
        extra_conditions=[col(ModelInstance.model_id).in_(local_ids)],
    )
    by_model_id: Dict[int, List[ModelInstance]] = {}
    for instance in instances:
        by_model_id.setdefault(instance.model_id, []).append(instance)
    for item in summaries:
        if item.id is None:
            continue
        claim = ResourceClaim(ram=0, vram=0)
        for instance in by_model_id.get(item.id, []):
            aggregate_resource_claim(claim, instance)
        item.resource_claim = claim


async def get_overview_active_models(
    session: AsyncSession,
    source: Subquery,
    cluster_id: Optional[int] = None,
    owner_id: Optional[int] = None,
    consumer_id: Optional[int] = None,
    *,
    before_date: Optional[date] = None,
    today_source: Optional[Subquery] = None,
    today_bucket: Optional[int] = None,
    detail_days: Optional[Set[date]] = None,
) -> List[DashboardDeploymentSummary]:
    """Rank active local and external deployments by period usage then lifetime usage."""
    if today_bucket is not None:
        period_usage = await usage.query_deployment_period_usage(
            session, source, today_bucket=today_bucket
        )
        local_period = period_usage.local_tokens
        external_period = period_usage.external_tokens
        local_today = period_usage.local_today_tokens
        external_today = period_usage.external_today_tokens
        local_requests = period_usage.local_requests
        external_requests = period_usage.external_requests
    else:
        period_usage = await usage.query_deployment_period_usage(session, source)
        local_period = period_usage.local_tokens
        external_period = period_usage.external_tokens
        local_requests = period_usage.local_requests
        external_requests = period_usage.external_requests
        if today_source is not None:
            today_usage = await usage.query_deployment_period_usage(
                session, today_source
            )
            local_today = today_usage.local_tokens
            external_today = today_usage.external_tokens
        else:
            local_today, external_today = {}, {}

    summaries = await _list_local_active_models(
        session,
        local_period,
        cluster_id,
        owner_id,
        consumer_id,
        before_date=before_date,
        local_today_tokens=local_today,
        local_period_requests=local_requests,
        detail_days=detail_days,
    )
    if cluster_id is None:
        external = await _list_external_active_models(
            session,
            external_period,
            owner_id,
            consumer_id,
            before_date=before_date,
            external_today_tokens=external_today,
            external_period_requests=external_requests,
        )
        summaries.extend(external)
    summaries.sort(
        key=lambda item: (-item.period_token_count, -item.token_count, item.name)
    )
    top_models = summaries[:10]
    await _hydrate_local_resource_claims(session, top_models)
    return top_models


async def cluster_options(session: AsyncSession, ctx: TenantContext):
    statement = select(Cluster.id, Cluster.name).where(
        Cluster.deleted_at.is_(None), *cluster_visibility_conditions(ctx, Cluster)
    )
    return [
        DashboardOption(id=id, name=name)
        for id, name in (await session.exec(statement.order_by(Cluster.name))).all()
    ]


async def validate_cluster(
    session: AsyncSession, ctx: TenantContext, cluster_id: Optional[int]
) -> None:
    if cluster_id is not None:
        cluster = await Cluster.one_by_id(session, cluster_id)
        if cluster is not None and cluster.deleted_at is not None:
            cluster = None
        assert_cluster_visible(ctx, cluster)


async def get_overview(
    session: AsyncSession,
    ctx: TenantContext,
    period: str = '7d',
    cluster_id: Optional[int] = None,
    consumer_id: Optional[int] = None,
) -> DashboardOverview:
    """Aggregate usage while preserving caller and deployment ownership scope."""
    owner_id = _resolve_dashboard_scope(ctx)
    if owner_id is not None:
        if consumer_id is not None and consumer_id != owner_id:
            raise ForbiddenException(message='Cannot widen dashboard scope')
        consumer_id = owner_id
    now = datetime.now(timezone.utc)
    window = usage.dashboard_window(period, now)
    key = (
        ctx.user.id,
        ctx.current_principal_id,
        consumer_id,
        cluster_id,
        period,
        window.end,
        tuple(sorted(ctx.accessible_cluster_ids)),
    )
    if cluster_id is None and key in _overview_cache:
        return _overview_cache[key].model_copy(deep=True)
    await usage.begin_snapshot(session)
    await validate_cluster(session, ctx, cluster_id)
    if key in _overview_cache:
        return _overview_cache[key].model_copy(deep=True)

    today_start = window.end.replace(hour=0, minute=0)
    fallback_days: Set[date] = set()
    if cluster_id is not None:
        fallback_days = await usage.resolve_cluster_fallback_days(
            session, consumer_id, today_start.date()
        )
    source = usage.window_source(
        window.start,
        window.end,
        window.buckets,
        consumer_id,
        cluster_id,
        detail_days=fallback_days,
    )
    previous_source = usage.window_source(
        window.previous_start,
        window.previous_end,
        [(window.previous_start, window.previous_end)],
        consumer_id,
        cluster_id,
        use_rollup=(period != '24h'),
        detail_days=fallback_days,
    )
    current = await usage.query_metrics(session, source)
    previous = await usage.query_metrics(session, previous_source)
    buckets = await usage.query_buckets(session, source, window.buckets)
    today_source = None
    today_bucket: Optional[int] = None
    if period == '24h' or not buckets:
        today_source = usage.window_source(
            today_start,
            window.end,
            [(today_start, window.end)],
            consumer_id,
            cluster_id,
        )
        today = await usage.query_metrics(session, today_source)
    else:
        today_bucket = len(buckets) - 1
        today = DashboardMetrics(
            **buckets[-1].model_dump(include=set(DashboardMetrics.model_fields))
        )
    lifetime, unassigned = await usage.query_lifetime(
        session,
        consumer_id,
        cluster_id,
        today_start,
        today,
        detail_days=fallback_days,
    )
    users_by_tokens = await usage.query_users(session, source, 'tokens')
    users_by_requests = await usage.query_users(session, source, 'requests')
    api_keys_by_tokens = await usage.query_api_keys(session, source, 'tokens')
    api_keys_by_requests = await usage.query_api_keys(session, source, 'requests')
    routes_by_tokens = await usage.query_routes(session, source, 'tokens')
    routes_by_requests = await usage.query_routes(session, source, 'requests')
    trend_route_keys = list(
        dict.fromkeys(
            [r.key for r in routes_by_tokens[:5]]
            + [r.key for r in routes_by_requests[:5]]
        )
    )
    route_trends = await usage.query_route_trends(
        session, source, len(window.buckets), trend_route_keys
    )
    route_count = await usage.query_route_count(session, source)
    clusters = await cluster_options(session, ctx)
    active_models = await get_overview_active_models(
        session,
        source,
        cluster_id,
        owner_id,
        consumer_id,
        before_date=today_start.date(),
        today_source=today_source,
        today_bucket=today_bucket,
        detail_days=fallback_days,
    )
    resources = await get_resource_summary(session, ctx, owner_id)
    zone = getattr(resolve_rollup_tz(), 'key', None)
    offset = window.end.strftime('%z')
    zone = zone or ('UTC' if offset == '+0000' else f'UTC{offset[:3]}:{offset[3:]}')
    result = DashboardOverview(
        period=period,
        timezone=zone,
        generated_at=now,
        start=window.start,
        end=window.end,
        previous_start=window.previous_start,
        previous_end=window.previous_end,
        current=current,
        previous=previous,
        today=today,
        lifetime=lifetime,
        buckets=buckets,
        routes_by_tokens=routes_by_tokens,
        routes_by_requests=routes_by_requests,
        route_trends=route_trends,
        route_count=route_count,
        users_by_tokens=users_by_tokens,
        users_by_requests=users_by_requests,
        api_keys_by_tokens=api_keys_by_tokens,
        api_keys_by_requests=api_keys_by_requests,
        active_models=active_models,
        clusters=clusters,
        unassigned_cluster_requests=unassigned,
        resources=resources,
    )
    _overview_cache[key] = result
    return result.model_copy(deep=True)
