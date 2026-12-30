import asyncio
import heapq
import json
import logging
import math
import time
from types import SimpleNamespace
from typing import (
    Annotated,
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Optional,
    Sequence,
    Set,
    Tuple,
)

from fastapi import APIRouter, Depends, Query, Response
from fastapi.responses import StreamingResponse
from pydantic import StringConstraints
from sqlalchemy.orm import load_only
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import (
    InternalServerErrorException,
    NotFoundException,
)
from gpustack.api.streaming import tenant_streaming
from gpustack.api.tenant import (
    TenantContext,
    assert_org_owned_writable,
    assert_resource_visible,
    bypass_tenant_filter,
    cluster_scoped_system,
    tenant_list_conditions,
    tenant_stream_filter,
)
from gpustack.policies.base import Allocated
from gpustack.policies.resource_view import GPUVram, gpu_vram_usage
from gpustack.schemas.common import DatabaseId, Pagination
from gpustack.schemas.gpu_devices import (
    GPUDevice,
    GPUDeviceAllocation,
    GPUDeviceAllocations,
    GPUDeviceLabelOption,
    GPUDeviceLabelsUpdate,
    GPUDeviceListParams,
    GPUDevicePublic,
    GPUDevicesPublic,
    GPUDeviceUpdate,
)
from gpustack.schemas.models import ModelInstance
from gpustack.schemas.principals import OrgRole
from gpustack.schemas.workers import GPUDeviceConfig, GPUDeviceStatus, Worker
from gpustack.mixins.active_record import register_post_commit_hook
from gpustack.server.bus import Event, EventType, event_bus, event_field
from gpustack.server.cache import locked_cached, register_cache_clear_hook
from gpustack.server.cache_service_resources import load_resource_view
from gpustack.server.cluster_load import (
    prepare_worker_cache_read,
    release_clean_read_transaction,
    resolve_worker_statuses,
    session_dialect_name,
    worker_cache_version,
    worker_status_snapshot_cache_size,
)
from gpustack.server.db import async_session
from gpustack.server.deps import SessionDep, TenantContextDep
from gpustack.server.services import WorkerService
from gpustack.server.worker_allocated_cache import (
    get_worker_allocated,
    get_worker_model_allocated,
    get_workers_allocated,
    get_workers_model_allocated,
    model_bindings_statement,
    worker_gpu_configs_cache_key,
)
from gpustack.utils.gpu_config import (
    get_gpu_device_config,
    get_gpu_labels,
    update_gpu_device_configs,
)
from gpustack.utils.labels import LabelFilter

logger = logging.getLogger(__name__)
router = APIRouter()


def _has_unified_memory(worker: Optional[Worker]) -> bool:
    """Whether host RAM claims limit the GPUs of a Worker (see
    compute_allocatable), whatever memory each GPU reports for itself."""
    memory = worker and worker.status and worker.status.memory
    return bool(memory and memory.is_unified_memory)


def _device_vram(
    device: GPUDevice, worker: Optional[Worker], allocated: Allocated
) -> GPUVram:
    """Account for one device, even if its Worker no longer reports it."""
    return gpu_vram_usage(worker, allocated).get(
        (device.type or "", device.index),
        GPUVram(allocated=allocated.vram_for(device.type).get(device.index, 0)),
    )


async def _lookup_device_vram(device: GPUDevice) -> GPUVram:
    """Cache-backed VRAM accounting of one device (see
    server.worker_allocated_cache)."""
    worker = await WorkerService().get_by_id(device.worker_id)
    # Only unified memory shares its capacity with host RAM claims.
    lookup = (
        get_worker_allocated
        if _has_unified_memory(worker)
        else get_worker_model_allocated
    )
    return _device_vram(device, worker, await lookup(device.worker_id))


async def _load_devices_vram(
    session: AsyncSession, devices: List[GPUDevice]
) -> Dict[str, GPUVram]:
    """Map device IDs to their VRAM accounting, reading each Worker once."""
    worker_ids = {device.worker_id for device in devices}
    if not worker_ids:
        return {}
    workers = await _load_worker_capacity(session, worker_ids)
    # Only unified memory shares its capacity with host RAM claims.
    unified = {wid for wid, worker in workers.items() if _has_unified_memory(worker)}
    allocations = await get_workers_model_allocated(worker_ids - unified)
    if unified:
        allocations.update(await get_workers_allocated(unified))
    usage = {
        worker_id: gpu_vram_usage(workers.get(worker_id), allocated)
        for worker_id, allocated in allocations.items()
    }
    return {
        device.id: usage[device.worker_id].get((device.type or "", device.index))
        or _device_vram(device, None, allocations[device.worker_id])
        for device in devices
    }


async def _load_worker_capacity(
    session: AsyncSession, worker_ids: Iterable[int]
) -> Dict[int, Worker]:
    """Load the fields that determine what can be allocated on each Worker."""
    stmt = (
        select(Worker)
        .where(Worker.id.in_(sorted(worker_ids)), Worker.deleted_at.is_(None))
        .options(load_only(Worker.id, Worker.system_reserved, Worker.status))
    )
    return {worker.id: worker for worker in (await session.exec(stmt)).all()}


async def _load_worker_gpu_configs(
    session: AsyncSession, worker_ids: Iterable[int]
) -> Dict[int, Optional[Dict[str, GPUDeviceConfig]]]:
    unique_ids = sorted(set(worker_ids))
    if not unique_ids:
        return {}
    stmt = select(Worker.id, Worker.gpu_device_configs).where(
        Worker.id.in_(unique_ids),
        Worker.deleted_at.is_(None),
    )
    rows = (await session.exec(stmt)).all()
    return {worker_id: configs for worker_id, configs in rows}


@locked_cached(key=lambda _f, worker_id: worker_gpu_configs_cache_key(worker_id))
async def _get_cached_worker_gpu_configs(
    worker_id: int,
) -> Dict[str, GPUDeviceConfig]:
    """Cache-backed per-worker GPU control config lookup for watch events."""
    async with async_session() as session:
        configs_by_worker = await _load_worker_gpu_configs(session, [worker_id])
    return configs_by_worker.get(worker_id) or {}


def _extract_device_config_fields(
    device: GPUDevice,
    worker_configs: Optional[Dict[str, GPUDeviceConfig]],
) -> tuple[Dict[str, str], Optional[dict]]:
    cfg = get_gpu_device_config(worker_configs, device)
    labels = dict(cfg.labels) if cfg and cfg.labels else {}
    maintenance = (
        cfg.maintenance.model_dump()
        if cfg and cfg.maintenance and cfg.maintenance.enabled
        else None
    )
    return labels, maintenance


def to_gpu_device_public(
    device: GPUDevice,
    vram: GPUVram,
    worker_configs: Optional[Dict[str, GPUDeviceConfig]] = None,
) -> GPUDevicePublic:
    """Override memory.allocated and memory.allocatable with the values computed
    server-side from current ModelInstance assignments, and merge control-plane
    GPU labels and maintenance state from the owning Worker."""
    data = device.model_dump()
    memory = data.get('memory')
    if memory is not None:
        memory['allocated'] = vram.allocated
        memory['allocatable'] = vram.allocatable
    labels, maintenance = _extract_device_config_fields(device, worker_configs)
    data['labels'] = labels
    data['maintenance'] = maintenance
    return GPUDevicePublic.model_validate(data)


async def _inject_allocated_into_event(event: Event):
    """Populate server-computed VRAM accounting on a GPUDevice watch event."""
    if event.type == EventType.DELETED:
        return
    device = event.data
    if not isinstance(device, GPUDevicePublic):
        return
    # Clone before mutating so concurrent watch subscribers never share a mutable instance.
    device = device.model_copy(deep=True)
    event.data = device
    if device.memory is not None:
        vram = await _lookup_device_vram(device)
        device.memory.allocated = vram.allocated
        device.memory.allocatable = vram.allocatable


async def _enrich_device_event(event: Event):
    """Populate server-computed VRAM accounting, labels, and maintenance on a
    GPUDevice watch event."""
    await _inject_allocated_into_event(event)
    if event.type == EventType.DELETED:
        return
    device = event.data
    if not isinstance(device, GPUDevicePublic):
        return
    configs = await _get_cached_worker_gpu_configs(device.worker_id)
    cfg = get_gpu_device_config(configs, device)
    device.labels = dict(cfg.labels) if cfg and cfg.labels else {}
    device.maintenance = (
        cfg.maintenance.model_copy()
        if cfg and cfg.maintenance and cfg.maintenance.enabled
        else None
    )


def _parse_label_filter_groups(
    label: Optional[List[str]],
) -> Dict[str, List[LabelFilter]]:
    groups: Dict[str, List[LabelFilter]] = {}
    for value in label or []:
        if value:
            label_filter = LabelFilter.parse(value)
            groups.setdefault(label_filter.key, []).append(label_filter)
    return groups


def _device_matches_gpu_control_filters(
    device: GPUDevice,
    worker_configs: Optional[Dict[str, GPUDeviceConfig]],
    label_filter_groups: Dict[str, List[LabelFilter]],
    maintenance: Optional[bool],
) -> bool:
    labels, maint_dict = _extract_device_config_fields(device, worker_configs)
    if maintenance is not None:
        in_maintenance = bool(maint_dict and maint_dict.get("enabled"))
        if in_maintenance != maintenance:
            return False
    if label_filter_groups:
        for group in label_filter_groups.values():
            if not any(lf.matches(labels) for lf in group):
                return False
    return True


def _matches_gpu_control_filters(
    device: GPUDevicePublic,
    label_filter_groups: Dict[str, List[LabelFilter]],
    maintenance: Optional[bool],
) -> bool:
    if maintenance is not None:
        in_maintenance = bool(device.maintenance and device.maintenance.enabled)
        if in_maintenance != maintenance:
            return False
    if label_filter_groups:
        labels = device.labels or {}
        for group in label_filter_groups.values():
            if not any(lf.matches(labels) for lf in group):
                return False
    return True


def _gpu_control_watch(
    label_filter_groups: Dict[str, List[LabelFilter]],
    maintenance: Optional[bool],
    fields: Dict[str, object],
    fuzzy_fields: Dict[str, str],
):
    """Track membership so label or maintenance edits add/remove GPUs in a watch."""
    matched_ids: Set[str] = set()

    def matches_base(device) -> bool:
        event = Event(type=EventType.UPDATED, data=device)
        return GPUDevice._match_fields(event, fields) and GPUDevice._match_fuzzy_fields(
            event, fuzzy_fields
        )

    def include(device) -> bool:
        return event_field(device, "id") in matched_ids or matches_base(device)

    async def transform(event: Event):
        device_id = event.id
        if event.type == EventType.DELETED:
            was_matched = device_id in matched_ids
            matched_ids.discard(device_id)
            if not was_matched:
                event.type = EventType.UPDATED
                event.data = {"id": device_id}
                event.changed_fields = {}
            return
        try:
            await _enrich_device_event(event)
        except Exception as e:
            logger.error(f"Failed to enrich GPUDevice watch event {device_id}: {e}")
            event.type = EventType.UPDATED
            event.data = {"id": device_id}
            event.changed_fields = {}
            return
        device = event.data
        if (
            not isinstance(device, GPUDevicePublic)
            or not matches_base(device)
            or not _matches_gpu_control_filters(
                device, label_filter_groups, maintenance
            )
        ):
            was_matched = device_id in matched_ids
            matched_ids.discard(device_id)
            event.type = EventType.DELETED if was_matched else EventType.UPDATED
            event.data = {"id": device_id}
            event.changed_fields = {}
            return
        if device_id not in matched_ids:
            event.type = EventType.CREATED
        matched_ids.add(device_id)

    return include, transform


def _find_worker_gpu(worker: Worker, device: GPUDevice) -> Optional[GPUDeviceStatus]:
    devices = (worker.status and worker.status.gpu_devices) or []
    target_uuid = (device.uuid or "").strip()
    if target_uuid:
        for gpu in devices:
            if (gpu.uuid or "").strip() == target_uuid:
                return gpu
        return None
    for gpu in devices:
        if gpu.index == device.index and (gpu.type or "") == (device.type or ""):
            return gpu
    return None


async def _publish_gpu_device_update(device: GPUDevice) -> None:
    await event_bus.publish(
        "gpudevice",
        Event(
            type=EventType.UPDATED,
            data=device,
            id=device.id,
        ),
    )


async def _load_filtered_gpu_page(
    session: AsyncSession,
    *,
    fields: Dict[str, object],
    fuzzy_fields: Dict[str, str],
    extra_conditions: List,
    params: GPUDeviceListParams,
    label_filter_groups: Dict[str, List[LabelFilter]],
    maintenance: Optional[bool],
) -> GPUDevicesPublic:
    paginated_all = await GPUDevice.paginated_by_query(
        session=session,
        fields=fields,
        fuzzy_fields=fuzzy_fields,
        extra_conditions=extra_conditions,
        page=-1,
        order_by=params.order_by,
    )
    all_devices = paginated_all.items
    worker_ids = {device.worker_id for device in all_devices}
    configs_by_worker = await _load_worker_gpu_configs(session, worker_ids)
    matched_devices = [
        device
        for device in all_devices
        if _device_matches_gpu_control_filters(
            device,
            configs_by_worker.get(device.worker_id),
            label_filter_groups,
            maintenance,
        )
    ]
    total = len(matched_devices)
    per_page = params.perPage if params.perPage > 0 else 100
    total_page = math.ceil(total / per_page) if total > 0 else 0
    if params.page is not None and params.page <= 0:
        page = params.page
        page_devices = matched_devices
    else:
        page = params.page if params.page is not None else 1
        start = (page - 1) * per_page
        end = start + per_page
        page_devices = matched_devices[start:end]

    vram_by_device = await _load_devices_vram(session, page_devices)
    page_items = [
        to_gpu_device_public(
            device,
            vram_by_device[device.id],
            configs_by_worker.get(device.worker_id),
        )
        for device in page_devices
    ]
    return GPUDevicesPublic(
        items=page_items,
        pagination=Pagination(
            page=page,
            perPage=per_page,
            total=total,
            totalPage=total_page,
        ),
    )


_GPU_DEVICES_LIST_CACHE_TTL_SECONDS = 10.0
_GPU_DEVICES_LIST_CACHE_THRESHOLD = 100
_GPU_DEVICES_OFFLOAD_MIN_ENTRIES = 2000
_GPU_DEVICES_TOPK_MAX_END = 500
_GPU_DEVICES_VIEW_CACHE_MAX_SIZE = 32
_EMPTY_GPU_LABELS: Dict[str, str] = {}
_GPU_DEVICES_LIST_TTL_CACHE: Dict[
    Tuple[Any, ...],
    Tuple[float, List[dict], Dict[Tuple[Any, ...], Tuple[List[dict], int, int]]],
] = {}
_GPU_LABEL_OPTIONS_TTL_CACHE: Dict[
    Tuple[Any, ...], Tuple[float, List[GPUDeviceLabelOption]]
] = {}
_GPU_DEVICES_LIST_LOCKS: Dict[Tuple[int, Tuple[Any, ...]], asyncio.Lock] = {}
_GPU_DEVICES_VIEW_LOCKS: Dict[Tuple[int, Tuple[Any, ...]], asyncio.Lock] = {}
_GPU_LABEL_OPTIONS_LOCKS: Dict[Tuple[int, Tuple[Any, ...]], asyncio.Lock] = {}


def _get_or_create_lock(
    locks: Dict[Tuple[int, Tuple[Any, ...]], asyncio.Lock],
    key: Tuple[Any, ...],
    max_entries: int,
) -> asyncio.Lock:
    loop_key = (id(asyncio.get_running_loop()), key)
    lock = locks.get(loop_key)
    if lock is None:
        if len(locks) >= max_entries:
            for stale_key in [
                k for k, existing in locks.items() if not existing.locked()
            ]:
                locks.pop(stale_key, None)
        lock = asyncio.Lock()
        locks[loop_key] = lock
    return lock


def _gpu_devices_view_key(
    *,
    search_needle: Optional[str],
    maintenance: Optional[bool],
    label_filter_groups: Dict[str, List[LabelFilter]],
    order_by: Optional[List[Tuple[str, str]]],
    page_param: Optional[int],
    per_page: int,
) -> Tuple[Any, ...]:
    label_key = (
        tuple(
            (k, tuple(repr(lf) for lf in group))
            for k, group in sorted(label_filter_groups.items())
        )
        if label_filter_groups
        else ()
    )
    order_key = tuple(order_by) if order_by else ()
    return (search_needle, maintenance, label_key, order_key, page_param, per_page)


def invalidate_gpu_devices_list_cache() -> None:
    _GPU_DEVICES_LIST_TTL_CACHE.clear()
    _GPU_LABEL_OPTIONS_TTL_CACHE.clear()


def _invalidate_gpu_devices_on_worker_event(_event: Any) -> None:
    invalidate_gpu_devices_list_cache()


register_post_commit_hook("worker", _invalidate_gpu_devices_on_worker_event)
event_bus.add_remote_event_listener("worker", _invalidate_gpu_devices_on_worker_event)
register_cache_clear_hook(invalidate_gpu_devices_list_cache)


def _is_large_cached_worker_fleet() -> bool:
    from gpustack.server.cache import fast_memory_cache_dict_and_affixes

    fast_dict, _, _ = fast_memory_cache_dict_and_affixes(WorkerService.get_by_id)
    cached_count = len(fast_dict) if fast_dict is not None else 0
    return (
        max(cached_count, worker_status_snapshot_cache_size())
        > _GPU_DEVICES_LIST_CACHE_THRESHOLD
    )


def _gpu_devices_cache_key(
    ctx: TenantContext, cluster_id: Optional[int]
) -> Tuple[Any, ...]:
    if ctx is None:
        return (cluster_id,)
    return (
        cluster_id,
        cluster_scoped_system(ctx),
        getattr(ctx, "scoped_cluster_id", None),
        getattr(ctx, "scoped_cluster_owner_id", None),
        bypass_tenant_filter(ctx),
        getattr(ctx, "current_principal_id", None),
    )


def _gpu_field(gpu: Any, field: str) -> Any:
    if isinstance(gpu, dict):
        return gpu.get(field)
    return getattr(gpu, field, None)


def _gpu_device_id(worker_name: str, raw_gpu: Any, ord_index: int) -> str:
    g_type = _gpu_field(raw_gpu, "type")
    g_index = _gpu_field(raw_gpu, "index")
    if g_type and g_index is not None and str(g_index) != "":
        return f"{worker_name}:{g_type}:{g_index}"
    return f"{worker_name}:{g_type or ''}:idx{ord_index}"


def _extract_status_gpu_devices(raw_status: Any) -> Optional[List[Any]]:
    if not raw_status:
        return None
    if isinstance(raw_status, str):
        try:
            status = json.loads(raw_status)
        except Exception:
            return None
        devices = status.get("gpu_devices") if isinstance(status, dict) else None
    elif isinstance(raw_status, dict):
        devices = raw_status.get("gpu_devices")
    else:
        devices = getattr(raw_status, "gpu_devices", None)
    return devices if isinstance(devices, list) and devices else None


def _sort_default_gpu_entries(entries: List[dict]) -> List[dict]:
    """Order GPU entries by ``created_at DESC`` (nulls last) with ``id ASC``
    tie-breaking, matching ``GPUDevice.paginated_by_query`` default order."""
    by_id = sorted(entries, key=lambda e: e["id"])
    with_ts = [e for e in by_id if e.get("created_at") is not None]
    without_ts = [e for e in by_id if e.get("created_at") is None]
    with_ts.sort(key=lambda e: e["created_at"], reverse=True)
    return with_ts + without_ts


def _extract_raw_gpu_entries(
    rows: Sequence[Tuple[Any, ...]],
) -> List[dict]:
    entries: List[dict] = []
    for (
        worker_id,
        worker_name,
        worker_ip,
        worker_ifname,
        w_cluster_id,
        owner_principal_id,
        gpu_device_configs,
        created_at,
        updated_at,
        raw_status,
    ) in rows:
        devices = _extract_status_gpu_devices(raw_status)
        if not devices:
            continue
        configs = (
            gpu_device_configs
            if isinstance(gpu_device_configs, dict) and gpu_device_configs
            else None
        )
        for ord_index, raw_gpu in enumerate(devices):
            if raw_gpu is None:
                continue
            cfg = get_gpu_device_config(configs, raw_gpu) if configs else None
            labels = dict(cfg.labels) if cfg and cfg.labels else _EMPTY_GPU_LABELS
            maint_enabled = bool(cfg and cfg.maintenance and cfg.maintenance.enabled)
            raw_name = _gpu_field(raw_gpu, "name")
            entries.append(
                {
                    "id": _gpu_device_id(worker_name, raw_gpu, ord_index),
                    "worker_id": worker_id,
                    "worker_name": worker_name,
                    "worker_ip": worker_ip,
                    "worker_ifname": worker_ifname,
                    "cluster_id": w_cluster_id,
                    "owner_principal_id": owner_principal_id,
                    "created_at": created_at,
                    "updated_at": updated_at,
                    "raw_gpu": raw_gpu,
                    "name_lower": str(raw_name).lower() if raw_name else "",
                    "gpu_device_configs": configs,
                    "labels": labels,
                    "maintenance_enabled": maint_enabled,
                }
            )
    return _sort_default_gpu_entries(entries)


def _gpu_entry_sort_value(entry: dict, field: str) -> Any:
    raw = entry["raw_gpu"]
    if field == "core.utilization_rate":
        core = _gpu_field(raw, "core")
        return _gpu_field(core, "utilization_rate") if core is not None else None
    if field == "memory.utilization_rate":
        mem = _gpu_field(raw, "memory")
        return _gpu_field(mem, "utilization_rate") if mem is not None else None
    if field in ("id", "worker_name", "cluster_id", "created_at", "updated_at"):
        return entry.get(field)
    return _gpu_field(raw, field)


def _sort_gpu_entries(
    entries: List[dict], order_by: Optional[List[Tuple[str, str]]]
) -> List[dict]:
    if not order_by:
        return _sort_default_gpu_entries(entries)
    result = list(entries)
    for field, direction in reversed(order_by):
        reverse = direction == "desc"
        non_null = []
        nulls = []
        for entry in result:
            val = _gpu_entry_sort_value(entry, field)
            if val is None:
                nulls.append(entry)
            else:
                non_null.append((val, entry))
        non_null.sort(key=lambda pair: pair[0], reverse=reverse)
        result = [pair[1] for pair in non_null] + nulls
    return result


def _entry_to_gpu_device(entry: dict) -> GPUDevice:
    raw = entry["raw_gpu"]
    raw_dict = raw if isinstance(raw, dict) else raw.model_dump()
    return GPUDevice.model_validate(
        {
            **raw_dict,
            "id": entry["id"],
            "worker_id": entry["worker_id"],
            "worker_name": entry["worker_name"],
            "worker_ip": entry["worker_ip"],
            "worker_ifname": entry["worker_ifname"],
            "cluster_id": entry["cluster_id"],
            "owner_principal_id": entry["owner_principal_id"],
        }
    )


def _topk_single_sort_gpu_entries(
    entries: List[dict],
    field: str,
    direction: str,
    start: int,
    end: int,
) -> List[dict]:
    """Select slice ``[start:end]`` for a single sort key without sorting all
    entries, matching ``_sort_gpu_entries`` null-last and stable tie order."""
    reverse = direction == "desc"
    non_null: List[Tuple[Any, int, dict]] = []
    nulls: List[dict] = []
    for idx, entry in enumerate(entries):
        val = _gpu_entry_sort_value(entry, field)
        if val is None:
            nulls.append(entry)
        else:
            non_null.append((val, -idx if reverse else idx, entry))

    if reverse:
        top = heapq.nlargest(end, non_null, key=lambda item: (item[0], item[1]))
    else:
        top = heapq.nsmallest(end, non_null, key=lambda item: (item[0], item[1]))

    result = [item[2] for item in top]
    if len(result) < end and nulls:
        result.extend(nulls[: end - len(result)])
    return result[start:end]


def _filter_sort_slice_gpu_entries(
    entries: List[dict],
    *,
    search_needle: Optional[str],
    maintenance: Optional[bool],
    label_filter_groups: Dict[str, List[LabelFilter]],
    order_by: Optional[List[Tuple[str, str]]],
    page_param: Optional[int],
    per_page: int,
) -> Tuple[List[dict], int, int]:
    """Filter, sort, and slice cached GPU entries off the event loop."""
    if search_needle is None and maintenance is None and not label_filter_groups:
        matched = entries
    else:
        matched = []
        for entry in entries:
            if search_needle is not None:
                name_lower = entry.get("name_lower")
                if name_lower is None:
                    name_lower = str(_gpu_field(entry["raw_gpu"], "name") or "").lower()
                if search_needle not in name_lower:
                    continue
            if maintenance is not None and entry["maintenance_enabled"] != maintenance:
                continue
            if label_filter_groups:
                labels = entry["labels"]
                if not all(
                    any(lf.matches(labels) for lf in group)
                    for group in label_filter_groups.values()
                ):
                    continue
            matched.append(entry)

    total = len(matched)
    sized = per_page is not None and per_page > 0
    if (page_param is not None and page_param <= 0) or not sized:
        sorted_entries = (
            matched if not order_by else _sort_gpu_entries(matched, order_by)
        )
        return sorted_entries, total, page_param if page_param is not None else 1

    page = page_param if page_param is not None else 1
    start = (page - 1) * per_page
    end = start + per_page
    if not order_by:
        return matched[start:end], total, page
    if (
        len(order_by) == 1
        and len(matched) > _GPU_DEVICES_OFFLOAD_MIN_ENTRIES
        and end <= _GPU_DEVICES_TOPK_MAX_END
    ):
        field, direction = order_by[0]
        return (
            _topk_single_sort_gpu_entries(matched, field, direction, start, end),
            total,
            page,
        )
    sorted_entries = _sort_gpu_entries(matched, order_by)
    return sorted_entries[start:end], total, page


async def _load_gpu_entries_for_scope(
    session: AsyncSession,
    *,
    ctx: TenantContext,
    cluster_id: Optional[int],
    cache_key: Tuple[Any, ...],
) -> Tuple[
    List[dict],
    Optional[Dict[Tuple[Any, ...], Tuple[List[dict], int, int]]],
]:
    now = time.monotonic()
    cached = _GPU_DEVICES_LIST_TTL_CACHE.get(cache_key)
    if cached is not None and (now - cached[0]) < _GPU_DEVICES_LIST_CACHE_TTL_SECONDS:
        return cached[1], cached[2]

    await release_clean_read_transaction(session)
    async with _get_or_create_lock(_GPU_DEVICES_LIST_LOCKS, cache_key, 64):
        now = time.monotonic()
        cached = _GPU_DEVICES_LIST_TTL_CACHE.get(cache_key)
        if (
            cached is not None
            and (now - cached[0]) < _GPU_DEVICES_LIST_CACHE_TTL_SECONDS
        ):
            return cached[1], cached[2]

        cache_version = await prepare_worker_cache_read(session, allow_commit=True)
        stmt = select(
            Worker.id,
            Worker.updated_at,
            Worker.name,
            Worker.ip,
            Worker.ifname,
            Worker.cluster_id,
            Worker.owner_principal_id,
            Worker.gpu_device_configs,
            Worker.created_at,
        ).where(
            Worker.deleted_at.is_(None),
            *tenant_list_conditions(ctx, Worker),
        )
        if cluster_id:
            stmt = stmt.where(Worker.cluster_id == cluster_id)
        light_rows = (await session.exec(stmt.execution_options(autoflush=False))).all()
        statuses_by_id = await resolve_worker_statuses(
            session, [(row[0], row[1]) for row in light_rows]
        )
        rows = [
            (
                row[0],
                row[2],
                row[3],
                row[4],
                row[5],
                row[6],
                row[7],
                row[8],
                row[1],
                statuses_by_id.get(row[0]),
            )
            for row in light_rows
        ]
        if len(rows) > _GPU_DEVICES_LIST_CACHE_THRESHOLD:
            entries = await asyncio.to_thread(_extract_raw_gpu_entries, rows)
            views: Optional[Dict[Tuple[Any, ...], Tuple[List[dict], int, int]]] = None
            if cache_version is not None and worker_cache_version() == cache_version:
                views = {}
                _GPU_DEVICES_LIST_TTL_CACHE[cache_key] = (
                    time.monotonic(),
                    entries,
                    views,
                )
            return entries, views
        _GPU_DEVICES_LIST_TTL_CACHE.pop(cache_key, None)
        return _extract_raw_gpu_entries(rows), None


async def _load_gpu_page_from_workers(
    session: AsyncSession,
    *,
    ctx: TenantContext,
    cluster_id: Optional[int],
    search: Optional[str],
    params: GPUDeviceListParams,
    label_filter_groups: Dict[str, List[LabelFilter]],
    maintenance: Optional[bool],
) -> GPUDevicesPublic:
    cache_key = _gpu_devices_cache_key(ctx, cluster_id)
    entries, views = await _load_gpu_entries_for_scope(
        session, ctx=ctx, cluster_id=cluster_id, cache_key=cache_key
    )

    search_needle = search.lower() if search else None
    per_page = params.perPage
    sized = per_page is not None and per_page > 0
    needs_work = bool(
        search_needle is not None
        or maintenance is not None
        or label_filter_groups
        or params.order_by
    )
    if needs_work and len(entries) > _GPU_DEVICES_OFFLOAD_MIN_ENTRIES:
        view_key = _gpu_devices_view_key(
            search_needle=search_needle,
            maintenance=maintenance,
            label_filter_groups=label_filter_groups,
            order_by=params.order_by,
            page_param=params.page,
            per_page=per_page,
        )
        view_hit = views.get(view_key) if views is not None else None
        if view_hit is not None:
            page_entries, total, page = view_hit
        else:
            async with _get_or_create_lock(
                _GPU_DEVICES_VIEW_LOCKS, (cache_key, view_key), 128
            ):
                view_hit = views.get(view_key) if views is not None else None
                if view_hit is not None:
                    page_entries, total, page = view_hit
                else:
                    page_entries, total, page = await asyncio.to_thread(
                        _filter_sort_slice_gpu_entries,
                        entries,
                        search_needle=search_needle,
                        maintenance=maintenance,
                        label_filter_groups=label_filter_groups,
                        order_by=params.order_by,
                        page_param=params.page,
                        per_page=per_page,
                    )
                    if views is not None:
                        if len(views) >= _GPU_DEVICES_VIEW_CACHE_MAX_SIZE:
                            views.clear()
                        views[view_key] = (page_entries, total, page)
    else:
        page_entries, total, page = _filter_sort_slice_gpu_entries(
            entries,
            search_needle=search_needle,
            maintenance=maintenance,
            label_filter_groups=label_filter_groups,
            order_by=params.order_by,
            page_param=params.page,
            per_page=per_page,
        )
    total_page = math.ceil(total / per_page) if sized else int(total > 0)

    page_devices = [_entry_to_gpu_device(entry) for entry in page_entries]
    configs_by_worker = {
        entry["worker_id"]: entry["gpu_device_configs"] for entry in page_entries
    }
    vram_by_device = await _load_devices_vram(session, page_devices)
    items = [
        to_gpu_device_public(
            device,
            vram_by_device[device.id],
            configs_by_worker.get(device.worker_id),
        )
        for device in page_devices
    ]
    return GPUDevicesPublic(
        items=items,
        pagination=Pagination(
            page=page,
            perPage=per_page,
            total=total,
            totalPage=total_page,
            pageSize=len(items),
        ),
    )


@router.get("", response_model=GPUDevicesPublic)
async def get_gpus(
    ctx: TenantContextDep,
    params: GPUDeviceListParams = Depends(),
    search: str = None,
    cluster_id: DatabaseId = None,
    label: Annotated[
        Optional[
            List[Annotated[str, StringConstraints(pattern=r"^$|^[^=]+=[\s\S]*$")]]
        ],
        Query(
            description="Filter by exact, case-sensitive key=value GPU label pairs. "
            "Repeat the label parameter to match any value for the same key (OR) "
            "and require every different key (AND). Any invalid non-empty entry "
            "returns HTTP 422.",
        ),
    ] = None,
    maintenance: Annotated[
        Optional[bool],
        Query(description="Filter GPU devices by maintenance status."),
    ] = None,
):
    fuzzy_fields = {"name": search} if search else {}
    fields = {"cluster_id": cluster_id} if cluster_id else {}
    label_filter_groups = _parse_label_filter_groups(label)
    extra_conditions = tenant_list_conditions(ctx, GPUDevice)

    if params.watch:
        watch_filter = None
        event_transform = _enrich_device_event
        stream_fields = fields
        stream_fuzzy_fields = fuzzy_fields
        if label_filter_groups or maintenance is not None:
            watch_filter, event_transform = _gpu_control_watch(
                label_filter_groups, maintenance, fields, fuzzy_fields
            )
            stream_fields, stream_fuzzy_fields = {}, {}
        return StreamingResponse(
            tenant_streaming(
                GPUDevice,
                ctx,
                fuzzy_fields=stream_fuzzy_fields,
                fields=stream_fields,
                filter_func=watch_filter,
                event_transform=event_transform,
            ),
            media_type="text/event-stream",
        )

    async with async_session() as session:
        if session_dialect_name(session):
            return await _load_gpu_page_from_workers(
                session,
                ctx=ctx,
                cluster_id=cluster_id,
                search=search,
                params=params,
                label_filter_groups=label_filter_groups,
                maintenance=maintenance,
            )

        if label_filter_groups or maintenance is not None:
            return await _load_filtered_gpu_page(
                session,
                fields=fields,
                fuzzy_fields=fuzzy_fields,
                extra_conditions=extra_conditions,
                params=params,
                label_filter_groups=label_filter_groups,
                maintenance=maintenance,
            )

        paginated = await GPUDevice.paginated_by_query(
            session=session,
            fuzzy_fields=fuzzy_fields,
            page=params.page,
            per_page=params.perPage,
            fields=fields,
            extra_conditions=extra_conditions,
            order_by=params.order_by,
        )
        worker_ids = {device.worker_id for device in paginated.items}
        configs_by_worker = await _load_worker_gpu_configs(session, worker_ids)
        vram_by_device = await _load_devices_vram(session, paginated.items)
        items = [
            to_gpu_device_public(
                device,
                vram_by_device[device.id],
                configs_by_worker.get(device.worker_id),
            )
            for device in paginated.items
        ]
        return GPUDevicesPublic(items=items, pagination=paginated.pagination)


def _collect_label_options_from_raw_rows(
    rows: Sequence[Tuple[Any, Any]],
) -> Dict[str, Set[str]]:
    values_by_key: Dict[str, Set[str]] = {}
    for configs, raw_status in rows:
        if not configs:
            continue
        devices = _extract_status_gpu_devices(raw_status)
        if not devices:
            continue
        worker_stub = SimpleNamespace(gpu_device_configs=configs)
        for gpu in devices:
            if gpu is None:
                continue
            for key, value in get_gpu_labels(worker_stub, gpu).items():
                if key and "=" not in key and isinstance(value, str):
                    values_by_key.setdefault(key, set()).add(value)
    return values_by_key


@router.get("/label-options", response_model=List[GPUDeviceLabelOption])
async def get_gpu_label_options(
    ctx: TenantContextDep,
    session: SessionDep,
    cluster_id: Optional[DatabaseId] = None,
) -> List[GPUDeviceLabelOption]:
    """Return existing GPU label keys and values for filter dropdowns."""
    cache_key = _gpu_devices_cache_key(ctx, cluster_id)
    if session_dialect_name(session):
        now = time.monotonic()
        cached = _GPU_LABEL_OPTIONS_TTL_CACHE.get(cache_key)
        if (
            cached is not None
            and (now - cached[0]) < _GPU_DEVICES_LIST_CACHE_TTL_SECONDS
        ):
            return cached[1]

        await release_clean_read_transaction(session)
        async with _get_or_create_lock(_GPU_LABEL_OPTIONS_LOCKS, cache_key, 64):
            now = time.monotonic()
            cached = _GPU_LABEL_OPTIONS_TTL_CACHE.get(cache_key)
            if (
                cached is not None
                and (now - cached[0]) < _GPU_DEVICES_LIST_CACHE_TTL_SECONDS
            ):
                return cached[1]

            cache_version = await prepare_worker_cache_read(session, allow_commit=True)
            statement = select(
                Worker.id, Worker.updated_at, Worker.gpu_device_configs
            ).where(
                Worker.deleted_at.is_(None),
                Worker.gpu_device_configs.is_not(None),
                *tenant_list_conditions(ctx, Worker),
            )
            if cluster_id is not None:
                statement = statement.where(Worker.cluster_id == cluster_id)
            light_rows = list(
                (await session.exec(statement.execution_options(autoflush=False))).all()
            )
            statuses_by_id = await resolve_worker_statuses(
                session, [(row[0], row[1]) for row in light_rows]
            )
            rows = [(row[2], statuses_by_id.get(row[0])) for row in light_rows]
            values_by_key = _collect_label_options_from_raw_rows(rows)
            result = [
                GPUDeviceLabelOption(key=key, values=sorted(values))
                for key, values in sorted(values_by_key.items())
            ]
            if (
                cache_version is not None
                and worker_cache_version() == cache_version
                and (
                    len(light_rows) > _GPU_DEVICES_LIST_CACHE_THRESHOLD
                    or _is_large_cached_worker_fleet()
                )
            ):
                _GPU_LABEL_OPTIONS_TTL_CACHE[cache_key] = (time.monotonic(), result)
            else:
                _GPU_LABEL_OPTIONS_TTL_CACHE.pop(cache_key, None)
            return result

    statement = select(Worker).where(
        Worker.deleted_at.is_(None), *tenant_list_conditions(ctx, Worker)
    )
    if cluster_id is not None:
        statement = statement.where(Worker.cluster_id == cluster_id)
    workers = (await session.exec(statement)).all()

    values_by_key = {}
    for worker in workers:
        devices = (worker.status and worker.status.gpu_devices) or []
        for gpu in devices:
            labels = get_gpu_labels(worker, gpu)
            for key, value in labels.items():
                if key and "=" not in key and isinstance(value, str):
                    values_by_key.setdefault(key, set()).add(value)
    return [
        GPUDeviceLabelOption(key=key, values=sorted(values))
        for key, values in sorted(values_by_key.items())
    ]


@router.post("/labels", status_code=204)
async def update_gpu_labels(
    ctx: TenantContextDep,
    session: SessionDep,
    body: GPUDeviceLabelsUpdate,
) -> Response:
    """Add or overwrite label keys on all selected GPU devices in one transaction."""
    unique_gpu_ids = sorted(set(body.gpu_ids))
    devices = await GPUDevice.all_by_fields(
        session,
        extra_conditions=[
            GPUDevice.id.in_(unique_gpu_ids),
            *tenant_list_conditions(ctx, GPUDevice),
        ],
    )
    by_gpu_id = {device.id: device for device in devices}
    target_devices: List[GPUDevice] = []
    for gpu_id in unique_gpu_ids:
        device = by_gpu_id.get(gpu_id)
        assert_resource_visible(ctx, device, not_found_message="GPU device not found")
        target_devices.append(device)

    worker_ids = sorted({device.worker_id for device in target_devices})
    service = WorkerService(session)
    workers = await service.get_workers_for_update(
        worker_ids, extra_conditions=tenant_list_conditions(ctx, Worker)
    )
    workers_by_id = {worker.id: worker for worker in workers}
    for worker_id in worker_ids:
        worker = workers_by_id.get(worker_id)
        assert_resource_visible(ctx, worker, not_found_message="GPU device not found")
        assert_org_owned_writable(ctx, worker, resource_label="worker")

    devices_by_worker: Dict[int, List[GPUDevice]] = {}
    for device in target_devices:
        devices_by_worker.setdefault(device.worker_id, []).append(device)

    changed_workers: List[Worker] = []
    updated_devices: List[GPUDevice] = []
    for worker in workers:
        configs = worker.gpu_device_configs
        worker_changed = False
        for device in devices_by_worker.get(worker.id, []):
            gpu = _find_worker_gpu(worker, device)
            if gpu is None:
                raise NotFoundException(message="GPU device not found")
            cfg = get_gpu_device_config(configs, gpu)
            current_labels = dict(cfg.labels) if cfg and cfg.labels else {}
            merged_labels = {**current_labels, **body.labels}
            if merged_labels != current_labels:
                configs = update_gpu_device_configs(
                    configs,
                    gpu,
                    labels=merged_labels,
                    labels_set=True,
                )
                worker_changed = True
                updated_devices.append(device)
        if worker_changed:
            worker.gpu_device_configs = configs or None
            changed_workers.append(worker)

    if changed_workers:
        try:
            await service.batch_update(changed_workers)
        except Exception as e:
            raise InternalServerErrorException(
                message="Failed to update GPU device labels"
            ) from e
        invalidate_gpu_devices_list_cache()
        for device in updated_devices:
            await _publish_gpu_device_update(device)

    return Response(status_code=204)


@router.get("/{id}", response_model=GPUDevicePublic)
async def get_gpu(session: SessionDep, ctx: TenantContextDep, id: str):
    device = await GPUDevice.one_by_id(session, id)
    assert_resource_visible(ctx, device, not_found_message="GPU device not found")
    configs_by_worker = await _load_worker_gpu_configs(session, [device.worker_id])
    vram_by_device = await _load_devices_vram(session, [device])
    return to_gpu_device_public(
        device,
        vram_by_device[device.id],
        configs_by_worker.get(device.worker_id),
    )


def _visible_holder_filter(ctx: TenantContext) -> Callable[[ModelInstance], bool]:
    """Admit only the instances the caller could read through the Model routes."""
    if not ctx.is_platform_admin and ctx.org_role != OrgRole.OWNER:
        return lambda _: False
    return tenant_stream_filter(ctx, ModelInstance)


@router.get("/{id}/allocations", response_model=GPUDeviceAllocations)
async def get_gpu_allocations(session: SessionDep, ctx: TenantContextDep, id: str):
    """Return who holds the VRAM of a GPU device, and what is left to allocate.

    Instances the caller may not view are only summed up in ``hidden_vram``.
    """
    device = await GPUDevice.one_by_id(session, id)
    assert_resource_visible(ctx, device, not_found_message="GPU device not found")
    worker = await Worker.one_by_id(session, device.worker_id)
    if worker is not None and worker.deleted_at is not None:
        worker = None
    assert_resource_visible(ctx, worker, not_found_message="GPU device not found")

    statement = model_bindings_statement(
        [worker.id],
        ModelInstance.id,
        ModelInstance.name,
        ModelInstance.state,
        ModelInstance.model_id,
        ModelInstance.model_name,
        ModelInstance.cluster_id,
        ModelInstance.owner_principal_id,
    )
    instances = (await session.exec(statement)).all()
    view = await load_resource_view(session, instances, worker_ids=[worker.id])
    vram = _device_vram(device, worker, view.allocated(worker.id))

    visible = _visible_holder_filter(ctx)
    holders = view.vram_holders(worker.id, device.type or None).get(device.index, [])
    items = [
        GPUDeviceAllocation(
            model_id=instance.model_id,
            model_name=instance.model_name,
            model_instance_id=instance.id,
            model_instance_name=instance.name,
            state=instance.state,
            vram=claim,
        )
        for instance, claim in holders
        if visible(instance)
    ]
    items.sort(key=lambda item: (-item.vram, item.model_instance_name))
    reserved = worker.system_reserved
    return GPUDeviceAllocations(
        total=device.memory.total if device.memory else None,
        system_reserved=(reserved.vram if reserved else None) or 0,
        allocated=vram.allocated,
        allocatable=vram.allocatable,
        items=items,
        hidden_vram=vram.allocated - sum(item.vram for item in items),
    )


@router.put("/{id}", response_model=GPUDevicePublic)
async def update_gpu(
    session: SessionDep,
    ctx: TenantContextDep,
    id: str,
    gpu_in: GPUDeviceUpdate,
) -> GPUDevicePublic:
    device = await GPUDevice.one_by_id(session, id)
    assert_resource_visible(ctx, device, not_found_message="GPU device not found")

    worker = await Worker.one_by_id(
        session, device.worker_id, for_update=True, refresh=True
    )
    if worker is not None and worker.deleted_at is not None:
        worker = None
    assert_resource_visible(ctx, worker, not_found_message="GPU device not found")
    assert_org_owned_writable(ctx, worker, resource_label="worker")

    gpu = _find_worker_gpu(worker, device)
    if gpu is None:
        raise NotFoundException(message="GPU device not found")

    next_configs = update_gpu_device_configs(
        worker.gpu_device_configs,
        gpu,
        labels=gpu_in.labels,
        labels_set="labels" in gpu_in.model_fields_set,
        maintenance=gpu_in.maintenance,
        maintenance_set="maintenance" in gpu_in.model_fields_set,
    )
    stored_configs = next_configs or None

    try:
        await WorkerService(session).update(
            worker, {"gpu_device_configs": stored_configs}
        )
    except Exception as e:
        raise InternalServerErrorException(message="Failed to update GPU device") from e

    invalidate_gpu_devices_list_cache()
    public_device = to_gpu_device_public(
        device,
        await _lookup_device_vram(device),
        stored_configs,
    )
    await _publish_gpu_device_update(device)
    return public_device
