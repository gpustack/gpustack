from typing import Dict

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from sqlalchemy import distinct, func, or_
from sqlmodel import select
from sqlalchemy.orm import load_only
from gpustack.api.streaming import tenant_streaming
from gpustack.api.tenant import (
    assert_resource_visible,
    tenant_list_conditions,
)
from gpustack.server.bus import Event, EventType
from gpustack.server.db import async_session
from gpustack.server.docker_gpu_claims import (
    physical_gpu_claim_matches,
    possible_worker_gpu_bindings,
)
from gpustack.server.deps import SessionDep, TenantContextDep
from gpustack.server.worker_allocated_cache import (
    get_worker_vram_allocated,
    vram_allocated_for_index,
)
from gpustack.schemas.gpu_devices import (
    DockerSliceCapacity,
    GPUDevice,
    GPUDeviceListParams,
    GPUDevicesPublic,
    GPUDevicePublic,
)
from gpustack.schemas.models import ModelInstance
from gpustack.schemas.workers import Worker
from gpustack.policies.docker_slice import allocations_on_gpu, devices, supports_slice
from gpustack.policies.resource_view import ResourceView

router = APIRouter()


async def _lookup_vram_allocated(worker_id: int) -> Dict[int, int]:
    """Cache-backed {gpu_index: vram} lookup for a worker (see
    server.worker_allocated_cache)."""
    return await get_worker_vram_allocated(worker_id)


def to_gpu_device_public(device: GPUDevice, vram: Dict[int, int]) -> GPUDevicePublic:
    """Override memory.allocated with the value aggregated server-side from
    current ModelInstance assignments, mirroring /v2/workers — the
    persisted view row carries only the worker-reported value, which is
    deprecated and no longer populated."""
    data = device.model_dump()
    memory = data.get('memory')
    if memory is not None:
        memory['allocated'] = vram_allocated_for_index(vram, data.get('index'))
    return GPUDevicePublic.model_validate(data)


async def _inject_allocated_into_event(event: Event):
    """Mutate a GPUDevice watch event so it carries the same
    server-computed allocated as the REST response."""
    # DELETED events arrive with data={"id": N} (ID-only) — nothing to mutate.
    if event.type == EventType.DELETED:
        return
    device = event.data
    if not isinstance(device, GPUDevicePublic) or device.memory is None:
        return
    vram = await _lookup_vram_allocated(device.worker_id)
    device.memory.allocated = vram_allocated_for_index(vram, device.index)


@router.get("", response_model=GPUDevicesPublic)
async def get_gpus(
    ctx: TenantContextDep,
    params: GPUDeviceListParams = Depends(),
    search: str = None,
    cluster_id: int = None,
    include_docker_slice_capacity: bool = False,
):
    fuzzy_fields = {}
    if search:
        fuzzy_fields = {"name": search}
    fields = {}
    if cluster_id:
        fields["cluster_id"] = cluster_id

    extra_conditions = tenant_list_conditions(ctx, GPUDevice)

    if params.watch:
        return StreamingResponse(
            tenant_streaming(
                GPUDevice,
                ctx,
                fuzzy_fields=fuzzy_fields,
                fields=fields,
                event_transform=_inject_allocated_into_event,
            ),
            media_type="text/event-stream",
        )

    async with async_session() as session:
        paginated = await GPUDevice.paginated_by_query(
            session=session,
            fuzzy_fields=fuzzy_fields,
            page=params.page,
            per_page=params.perPage,
            fields=fields,
            extra_conditions=extra_conditions,
            order_by=params.order_by,
        )
        vram_by_worker = {
            worker_id: await _lookup_vram_allocated(worker_id)
            for worker_id in {device.worker_id for device in paginated.items}
        }
        items = [
            to_gpu_device_public(device, vram_by_worker[device.worker_id])
            for device in paginated.items
        ]
        if include_docker_slice_capacity and items:
            await _add_docker_slice_capacity(session, items)
        return GPUDevicesPublic(items=items, pagination=paginated.pagination)


async def _add_docker_slice_capacity(session, items):
    # Only enrich devices already selected by the tenant-scoped page query.
    reported = await Worker.all_by_ids(session, {item.worker_id for item in items})
    supported = {
        (w.id, gpu.uuid): (w, gpu)
        for w in reported
        for gpu in devices(w)
        if supports_slice(w, gpu)
    }
    visible = {(item.worker_id, item.uuid) for item in items} & supported.keys()
    if not visible:
        return
    cluster_ids = {supported[key][0].cluster_id for key in visible}
    uuids = sorted({uuid for _, uuid in visible})
    # Remaining capacity is a property of a visible physical card: count all
    # holders, including other tenants. Only the aggregate is returned.
    worker_ids = {wid for wid, _ in visible}
    columns = load_only(
        ModelInstance.id,
        ModelInstance.worker_id,
        ModelInstance.gpu_type,
        ModelInstance.gpu_indexes,
        ModelInstance.computed_resource_claim,
        ModelInstance.distributed_servers,
    )
    found = {}
    duplicates = set()
    for start in range(0, len(uuids), 64):
        batch = uuids[start : start + 64]
        duplicates.update(await _duplicate_device_registrations(session, batch))
        condition = physical_gpu_claim_matches(batch)
        if start == 0:
            condition = or_(
                possible_worker_gpu_bindings(worker_ids, cluster_ids), condition
            )
        matches = await ModelInstance.all_by_fields(
            session, extra_conditions=[condition], options=[columns]
        )
        found.update((row.id, row) for row in matches)
    rows = list(found.values())
    view = ResourceView(rows)
    for item in items:
        pair = supported.get((item.worker_id, item.uuid))
        if pair is None:
            continue
        worker, gpu = pair
        whole, used, sm = allocations_on_gpu(rows, worker, gpu)
        allocatable = view.allocatable(worker, "cuda").vram.get(gpu.index, 0)
        item.docker_slice_capacity = DockerSliceCapacity(
            whole_card_busy=whole,
            duplicate_registration=gpu.uuid in duplicates,
            compute_percent=0 if whole or gpu.uuid in duplicates else max(0, 100 - sm),
            memory_bytes=(
                0
                if whole or gpu.uuid in duplicates
                else max(
                    0,
                    min(
                        allocatable,
                        gpu.memory.total - worker.system_reserved.vram - used,
                    ),
                )
            ),
        )


async def _duplicate_device_registrations(session, uuids):
    matches = await session.exec(
        select(GPUDevice.uuid)
        .where(GPUDevice.uuid.in_(uuids), GPUDevice.deleted_at.is_(None))
        .group_by(GPUDevice.uuid)
        .having(func.count(distinct(GPUDevice.worker_id)) > 1)
    )
    return matches.all()


@router.get("/{id}", response_model=GPUDevicePublic)
async def get_gpu(session: SessionDep, ctx: TenantContextDep, id: str):
    model = await GPUDevice.one_by_id(session, id)
    assert_resource_visible(ctx, model, not_found_message="GPU device not found")
    return to_gpu_device_public(model, await _lookup_vram_allocated(model.worker_id))
