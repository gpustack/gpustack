from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gpustack.policies.base import Allocated
from gpustack.policies.resource_view import GPUVram
from gpustack.routes import gpu_devices
from gpustack.routes.gpu_devices import (
    _inject_allocated_into_event,
    to_gpu_device_public,
)
from gpustack.schemas.common import Pagination
from gpustack.schemas.gpu_devices import GPUDevice, GPUDeviceListParams, GPUDevicePublic
from gpustack.schemas.workers import MemoryInfo
from gpustack.server.bus import Event, EventType
from gpustack.server.services import WorkerService

_DEFAULT_MEMORY = "default"


def make_gpu_device(memory=_DEFAULT_MEMORY, index=0):
    if memory is _DEFAULT_MEMORY:
        memory = {"total": 100, "used": 10}
    device = GPUDevice(
        id="w1:cuda:0",
        worker_id=1,
        worker_name="w1",
        worker_ip="10.0.0.1",
        worker_ifname="eth0",
        cluster_id=1,
        index=index,
        name="A100",
    )
    # Simulate a row loaded from gpu_devices_view: JSON columns arrive as
    # raw dicts on table models (no validation on load).
    object.__setattr__(device, "memory", memory)
    return device


def test_to_gpu_device_public_injects_the_vram_accounting():
    public = to_gpu_device_public(make_gpu_device(), GPUVram(123, 45))
    assert isinstance(public, GPUDevicePublic)
    assert public.memory.allocated == 123
    assert public.memory.allocatable == 45
    assert public.memory.total == 100


def test_to_gpu_device_public_memory_none():
    public = to_gpu_device_public(make_gpu_device(memory=None), GPUVram(123, 45))
    assert public.memory is None


def test_convert_to_public_class():
    """Covers the streaming conversion path: GPUDevicePublic needs
    from_attributes to validate the GPUDevice table model, otherwise the
    watch stream dies on the first replayed event."""
    public = GPUDevice._convert_to_public_class(make_gpu_device())
    assert isinstance(public, GPUDevicePublic)


@pytest.fixture
def claims(monkeypatch):
    """Claim VRAM on a worker that is no longer stored."""
    allocated = Allocated(ram=0, vram={0: 777})
    monkeypatch.setattr(
        gpu_devices, "get_worker_model_allocated", AsyncMock(return_value=allocated)
    )
    monkeypatch.setattr(WorkerService, "get_by_id", AsyncMock(return_value=None))


@pytest.mark.asyncio
async def test_inject_allocated_into_event(claims):
    device = GPUDevice._convert_to_public_class(make_gpu_device())
    event = Event(type=EventType.UPDATED, data=device, id=1)
    await _inject_allocated_into_event(event)
    assert event.data.memory.allocated == 777
    assert event.data.memory.allocatable is None


@pytest.mark.asyncio
async def test_inject_allocated_into_event_skips_deleted(claims):
    event = Event(type=EventType.DELETED, data={"id": 1}, id=1)
    await _inject_allocated_into_event(event)
    assert event.data == {"id": 1}


@pytest.mark.asyncio
async def test_inject_allocated_into_event_skips_non_public_data(claims):
    event = Event(type=EventType.UPDATED, data={"id": 1}, id=1)
    await _inject_allocated_into_event(event)
    assert event.data == {"id": 1}


@pytest.mark.asyncio
async def test_inject_allocated_into_event_skips_memory_none(claims):
    device = GPUDevice._convert_to_public_class(make_gpu_device(memory=None))
    event = Event(type=EventType.UPDATED, data=device, id=1)
    await _inject_allocated_into_event(event)
    assert event.data.memory is None


@pytest.mark.asyncio
async def test_list_batches_vram_for_workers_on_the_visible_page(monkeypatch):
    @asynccontextmanager
    async def session():
        yield object()

    memory = MemoryInfo(total=100, used=10)
    devices = [make_gpu_device(memory, index) for index in (0, 1, 0)]
    devices[1].id = "w1:cuda:1"
    devices[2].worker_id = 2
    devices[2].id = "w2:cuda:0"
    pagination = Pagination(page=2, perPage=3, total=6, totalPage=2)
    page = AsyncMock(return_value=SimpleNamespace(items=devices, pagination=pagination))
    conditions = [object()]
    lookup = AsyncMock(
        return_value={
            1: Allocated(ram=0, vram={0: 10, 1: 20}),
            2: Allocated(ram=0, vram={0: 30}),
        }
    )
    monkeypatch.setattr(gpu_devices, "async_session", session)
    monkeypatch.setattr(gpu_devices, "tenant_list_conditions", lambda *_: conditions)
    monkeypatch.setattr(GPUDevice, "paginated_by_query", page)
    monkeypatch.setattr(gpu_devices, "get_workers_model_allocated", lookup)
    monkeypatch.setattr(
        gpu_devices, "_load_worker_capacity", AsyncMock(return_value={})
    )
    monkeypatch.setattr(
        gpu_devices, "_load_worker_gpu_configs", AsyncMock(return_value={})
    )

    result = await gpu_devices.get_gpus(
        ctx=object(),
        params=GPUDeviceListParams(page=2, perPage=3, watch=False, sort_by=None),
        cluster_id=1,
    )

    page.assert_awaited_once()
    assert page.await_args.kwargs["extra_conditions"] is conditions
    assert page.await_args.kwargs["fields"] == {"cluster_id": 1}
    lookup.assert_awaited_once()
    assert set(lookup.await_args.args[0]) == {1, 2}
    assert [item["memory"]["allocated"] for item in result.model_dump()["items"]] == [
        10,
        20,
        30,
    ]
    assert result.pagination == pagination
