import json
import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel.ext.asyncio.session import AsyncSession
from unittest.mock import patch

from gpustack.routes.gpu_devices import (
    _inject_allocated_into_event,
    to_gpu_device_public,
)
from gpustack.schemas.gpu_devices import GPUDevice, GPUDevicePublic
from gpustack.schemas.stmt import (
    worker_after_create_view_stmt_mysql,
    worker_after_create_view_stmt_opengauss,
    worker_after_create_view_stmt_postgres,
    worker_after_create_view_stmt_sqlite,
)
from gpustack.server.bus import Event, EventType
from gpustack.server.worker_allocated_cache import vram_allocated_for_index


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


@pytest.mark.parametrize(
    "vram, index, expected",
    [
        ({0: 123, 1: 456}, 0, 123),
        ({0: 123}, 1, 0),  # device has no instance assigned
        ({0: 123}, None, 0),  # device index unknown
        ({}, 0, 0),
    ],
)
def test_vram_allocated_for_index(vram, index, expected):
    assert vram_allocated_for_index(vram, index) == expected


def test_to_gpu_device_public_injects_allocated():
    public = to_gpu_device_public(make_gpu_device(), {0: 123})
    assert isinstance(public, GPUDevicePublic)
    assert public.memory.allocated == 123
    assert public.memory.total == 100


def test_to_gpu_device_public_no_assignment_defaults_zero():
    public = to_gpu_device_public(make_gpu_device(), {1: 999})
    assert public.memory.allocated == 0


def test_to_gpu_device_public_index_none_defaults_zero():
    public = to_gpu_device_public(make_gpu_device(index=None), {0: 123})
    assert public.memory.allocated == 0


def test_to_gpu_device_public_memory_none():
    public = to_gpu_device_public(make_gpu_device(memory=None), {0: 123})
    assert public.memory is None


def test_convert_to_public_class():
    """Covers the streaming conversion path: GPUDevicePublic needs
    from_attributes to validate the GPUDevice table model, otherwise the
    watch stream dies on the first replayed event."""
    public = GPUDevice._convert_to_public_class(make_gpu_device())
    assert isinstance(public, GPUDevicePublic)


def _patched_allocated(vram):
    async def fake_get_worker_vram_allocated(worker_id):
        return vram

    return patch(
        "gpustack.routes.gpu_devices.get_worker_vram_allocated",
        fake_get_worker_vram_allocated,
    )


@pytest.mark.asyncio
async def test_inject_allocated_into_event():
    device = GPUDevice._convert_to_public_class(make_gpu_device())
    event = Event(type=EventType.UPDATED, data=device, id=1)
    with _patched_allocated({0: 777}):
        await _inject_allocated_into_event(event)
    assert event.data.memory.allocated == 777


@pytest.mark.asyncio
async def test_inject_allocated_into_event_skips_deleted():
    event = Event(type=EventType.DELETED, data={"id": 1}, id=1)
    with _patched_allocated({0: 777}):
        await _inject_allocated_into_event(event)
    assert event.data == {"id": 1}


@pytest.mark.asyncio
async def test_inject_allocated_into_event_skips_non_public_data():
    event = Event(type=EventType.UPDATED, data={"id": 1}, id=1)
    with _patched_allocated({0: 777}):
        await _inject_allocated_into_event(event)
    assert event.data == {"id": 1}


@pytest.mark.asyncio
async def test_inject_allocated_into_event_skips_memory_none():
    device = GPUDevice._convert_to_public_class(make_gpu_device(memory=None))
    event = Event(type=EventType.UPDATED, data=device, id=1)
    with _patched_allocated({0: 777}):
        await _inject_allocated_into_event(event)
    assert event.data.memory is None


@pytest.mark.asyncio
async def test_gpu_devices_view_unique_ids_when_type_or_index_missing():
    """Rows missing `type` and/or `index` must still produce non-null, unique
    view primary keys so the ORM does not collapse or drop GPUs (#7015).
    """
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        async with engine.begin() as conn:
            await conn.execute(
                text(
                    """
                    CREATE TABLE workers (
                        id INTEGER PRIMARY KEY,
                        name TEXT,
                        ip TEXT,
                        ifname TEXT,
                        cluster_id INTEGER,
                        owner_principal_id INTEGER,
                        created_at TEXT,
                        updated_at TEXT,
                        deleted_at TEXT,
                        status JSON
                    )
                    """
                )
            )
            await conn.execute(text(worker_after_create_view_stmt_sqlite))
            status = json.dumps(
                {
                    "gpu_devices": [
                        {
                            "vendor": "nvidia",
                            "name": "GPU missing type+index A",
                            "uuid": "fake-uuid-a",
                        },
                        {
                            "vendor": "nvidia",
                            "name": "GPU missing type+index B",
                            "uuid": "fake-uuid-b",
                        },
                        {
                            "vendor": "nvidia",
                            "type": "cuda",
                            "name": "GPU missing index only",
                            "uuid": "fake-uuid-c",
                        },
                        {
                            "vendor": "nvidia",
                            "type": "cuda",
                            "index": 0,
                            "name": "GPU normal",
                            "uuid": "fake-uuid-d",
                        },
                        {
                            "vendor": "nvidia",
                            "type": "",
                            "index": None,
                            "name": "GPU empty type + null index",
                            "uuid": "fake-uuid-e",
                        },
                        {
                            "vendor": "nvidia",
                            "type": "",
                            "index": 1,
                            "name": "GPU empty type + index 1",
                            "uuid": "fake-uuid-f",
                        },
                    ]
                }
            )
            await conn.execute(
                text(
                    """
                    INSERT INTO workers VALUES (
                        1, 'worker4', '192.0.2.99', 'eno1', 1, 1,
                        '2026-01-01', '2026-01-01', NULL, :status
                    )
                    """
                ),
                {"status": status},
            )

        async with AsyncSession(engine) as session:
            devices = await GPUDevice.all(session)
            assert [d.id for d in devices] == [
                "worker4:unknown:pos0",
                "worker4:unknown:pos1",
                "worker4:cuda:pos2",
                "worker4:cuda:0",
                "worker4:unknown:pos4",
                "worker4:unknown:1",
            ]
            assert [d.name for d in devices] == [
                "GPU missing type+index A",
                "GPU missing type+index B",
                "GPU missing index only",
                "GPU normal",
                "GPU empty type + null index",
                "GPU empty type + index 1",
            ]
            # Verify every row validates cleanly through the public API converter
            # and can be looked up individually by id.
            for device in devices:
                public = to_gpu_device_public(device, {0: 512})
                assert public.id == device.id
                fetched = await GPUDevice.one_by_id(session, device.id)
                assert fetched is not None
                assert fetched.name == device.name
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_gpu_devices_view_missing_index_does_not_collide_with_explicit_zero():
    """An entry missing `index` at array position 0 must not collide with an
    explicit `index=0` entry at another position.
    """
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        async with engine.begin() as conn:
            await conn.execute(
                text(
                    """
                    CREATE TABLE workers (
                        id INTEGER PRIMARY KEY,
                        name TEXT,
                        ip TEXT,
                        ifname TEXT,
                        cluster_id INTEGER,
                        owner_principal_id INTEGER,
                        created_at TEXT,
                        updated_at TEXT,
                        deleted_at TEXT,
                        status JSON
                    )
                    """
                )
            )
            await conn.execute(text(worker_after_create_view_stmt_sqlite))
            status = json.dumps(
                {
                    "gpu_devices": [
                        {"vendor": "nvidia", "type": "cuda", "name": "GPU unindexed"},
                        {
                            "vendor": "nvidia",
                            "type": "cuda",
                            "index": 0,
                            "name": "GPU indexed 0",
                        },
                    ]
                }
            )
            await conn.execute(
                text(
                    """
                    INSERT INTO workers VALUES (
                        1, 'worker4', '192.0.2.99', 'eno1', 1, 1,
                        '2026-01-01', '2026-01-01', NULL, :status
                    )
                    """
                ),
                {"status": status},
            )

        async with AsyncSession(engine) as session:
            devices = await GPUDevice.all(session)
            assert [d.id for d in devices] == [
                "worker4:cuda:pos0",
                "worker4:cuda:0",
            ]
    finally:
        await engine.dispose()


@pytest.mark.parametrize(
    "stmt",
    [
        worker_after_create_view_stmt_sqlite,
        worker_after_create_view_stmt_mysql,
        worker_after_create_view_stmt_postgres,
        worker_after_create_view_stmt_opengauss,
    ],
    ids=["sqlite", "mysql", "postgres", "opengauss"],
)
def test_gpu_devices_view_all_dialects_fallback_missing_type_and_index(stmt):
    assert "COALESCE(NULLIF(" in stmt
    assert "'unknown'" in stmt
    assert "'pos'" in stmt
