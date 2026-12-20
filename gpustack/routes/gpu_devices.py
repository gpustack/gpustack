import asyncio
import logging
import math
from typing import Annotated, Dict, Iterable, List, Optional, Set

from fastapi import APIRouter, Depends, Query, Response
from fastapi.responses import StreamingResponse
from pydantic import StringConstraints
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import (
    InternalServerErrorException,
    NotFoundException,
)
from gpustack.api.streaming import tenant_streaming
from gpustack.api.tenant import (
    assert_org_owned_writable,
    assert_resource_visible,
    tenant_list_conditions,
)
from gpustack.schemas.common import DatabaseId, Pagination
from gpustack.schemas.gpu_devices import (
    GPUDevice,
    GPUDeviceLabelOption,
    GPUDeviceLabelsUpdate,
    GPUDeviceListParams,
    GPUDevicePublic,
    GPUDevicesPublic,
    GPUDeviceUpdate,
)
from gpustack.schemas.workers import GPUDeviceConfig, GPUDeviceStatus, Worker
from gpustack.server.bus import Event, EventType, event_bus, event_field
from gpustack.server.cache import locked_cached
from gpustack.server.db import async_session
from gpustack.server.deps import SessionDep, TenantContextDep
from gpustack.server.services import WorkerService
from gpustack.server.worker_allocated_cache import (
    get_worker_vram_allocated,
    vram_allocated_for_index,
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


async def _lookup_vram_allocated(worker_id: int) -> Dict[int, int]:
    """Cache-backed {gpu_index: vram} lookup for a worker (see
    server.worker_allocated_cache)."""
    return await get_worker_vram_allocated(worker_id)


async def _lookup_vram_allocated_batch(
    worker_ids: Iterable[int],
) -> Dict[int, Dict[int, int]]:
    unique_ids = sorted(set(worker_ids))
    if not unique_ids:
        return {}
    results = await asyncio.gather(
        *(_lookup_vram_allocated(worker_id) for worker_id in unique_ids)
    )
    return dict(zip(unique_ids, results))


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
    vram: Dict[int, int],
    worker_configs: Optional[Dict[str, GPUDeviceConfig]] = None,
) -> GPUDevicePublic:
    """Override memory.allocated with the value aggregated server-side from
    current ModelInstance assignments, and merge control-plane GPU labels and
    maintenance state from the owning Worker."""
    data = device.model_dump()
    memory = data.get('memory')
    if memory is not None:
        memory['allocated'] = vram_allocated_for_index(vram, data.get('index'))
    labels, maintenance = _extract_device_config_fields(device, worker_configs)
    data['labels'] = labels
    data['maintenance'] = maintenance
    return GPUDevicePublic.model_validate(data)


async def _inject_allocated_into_event(event: Event):
    """Populate server-computed allocated VRAM on a GPUDevice watch event."""
    if event.type == EventType.DELETED:
        return
    device = event.data
    if not isinstance(device, GPUDevicePublic):
        return
    # Clone before mutating so concurrent watch subscribers never share a mutable instance.
    device = device.model_copy(deep=True)
    event.data = device
    if device.memory is not None:
        vram = await _lookup_vram_allocated(device.worker_id)
        device.memory.allocated = vram_allocated_for_index(vram, device.index)


async def _enrich_device_event(event: Event):
    """Populate server-computed allocated VRAM, labels, and maintenance on a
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

    page_worker_ids = {device.worker_id for device in page_devices}
    vram_by_worker = (
        await _lookup_vram_allocated_batch(page_worker_ids) if page_worker_ids else {}
    )
    page_items = [
        to_gpu_device_public(
            device,
            vram_by_worker[device.worker_id],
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
        vram_by_worker = await _lookup_vram_allocated_batch(worker_ids)
        items = [
            to_gpu_device_public(
                device,
                vram_by_worker[device.worker_id],
                configs_by_worker.get(device.worker_id),
            )
            for device in paginated.items
        ]
        return GPUDevicesPublic(items=items, pagination=paginated.pagination)


@router.get("/label-options", response_model=List[GPUDeviceLabelOption])
async def get_gpu_label_options(
    ctx: TenantContextDep,
    session: SessionDep,
    cluster_id: Optional[DatabaseId] = None,
) -> List[GPUDeviceLabelOption]:
    """Return existing GPU label keys and values for filter dropdowns."""
    statement = select(Worker).where(
        Worker.deleted_at.is_(None), *tenant_list_conditions(ctx, Worker)
    )
    if cluster_id is not None:
        statement = statement.where(Worker.cluster_id == cluster_id)
    workers = (await session.exec(statement)).all()

    values_by_key: Dict[str, Set[str]] = {}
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
        for device in updated_devices:
            await _publish_gpu_device_update(device)

    return Response(status_code=204)


@router.get("/{id}", response_model=GPUDevicePublic)
async def get_gpu(session: SessionDep, ctx: TenantContextDep, id: str):
    device = await GPUDevice.one_by_id(session, id)
    assert_resource_visible(ctx, device, not_found_message="GPU device not found")
    configs_by_worker = await _load_worker_gpu_configs(session, [device.worker_id])
    return to_gpu_device_public(
        device,
        await _lookup_vram_allocated(device.worker_id),
        configs_by_worker.get(device.worker_id),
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

    public_device = to_gpu_device_public(
        device,
        await _lookup_vram_allocated(device.worker_id),
        stored_configs,
    )
    await _publish_gpu_device_update(device)
    return public_device
