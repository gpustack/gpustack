import pytest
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


@pytest.mark.parametrize(
    "stmt, expected_fragments",
    [
        (
            worker_after_create_view_stmt_sqlite,
            [
                "WHEN NULLIF(CAST(json_extract(value, '$.type') AS TEXT), '') IS NOT NULL",
                "AND NULLIF(CAST(json_extract(value, '$.index') AS TEXT), '') IS NOT NULL",
                "THEN w.name || ':' || json_extract(value, '$.type') || ':' || json_extract(value, '$.index')",
                "COALESCE(NULLIF(CAST(json_extract(value, '$.type') AS TEXT), ''), 'unknown')",
                "|| ':pos' || key",
                "NULLIF(json_extract(value, '$.index'), '') AS 'index'",
                "json_each(w.status, '$.gpu_devices')",
            ],
        ),
        (
            worker_after_create_view_stmt_mysql,
            [
                "WHEN JSON_TYPE(JSON_EXTRACT(gpu_device, '$.type')) != 'NULL'",
                "AND NULLIF(JSON_UNQUOTE(JSON_EXTRACT(gpu_device, '$.type')), '') IS NOT NULL",
                "AND JSON_TYPE(JSON_EXTRACT(gpu_device, '$.index')) != 'NULL'",
                "AND NULLIF(JSON_UNQUOTE(JSON_EXTRACT(gpu_device, '$.index')), '') IS NOT NULL",
                "':pos',",
                "gpu_ord - 1",
                "gpu_ord FOR ORDINALITY",
                "END AS `id`",
            ],
        ),
        (
            worker_after_create_view_stmt_postgres,
            [
                "WHEN NULLIF(gpu_device::json->>'type', '') IS NOT NULL",
                "AND NULLIF(gpu_device::json->>'index', '') IS NOT NULL",
                "THEN w.name || ':' || (gpu_device::json->>'type') || ':' || (gpu_device::json->>'index')",
                "COALESCE(NULLIF(gpu_device::json->>'type', ''), 'unknown')",
                "|| ':pos' || (gpu_ord - 1)::TEXT",
                "NULLIF(gpu_device::json->>'index', '')::INTEGER AS \"index\"",
                "WITH ORDINALITY AS gpu_devices(gpu_device, gpu_ord)",
            ],
        ),
        (
            worker_after_create_view_stmt_opengauss,
            [
                "WHEN NULLIF(w.status::jsonb->'gpu_devices'->s.idx->>'type', '') IS NOT NULL",
                "AND NULLIF(w.status::jsonb->'gpu_devices'->s.idx->>'index', '') IS NOT NULL",
                "COALESCE(NULLIF(w.status::jsonb->'gpu_devices'->s.idx->>'type', ''), 'unknown')",
                "|| ':pos' || s.idx::TEXT",
                "NULLIF(w.status::jsonb->'gpu_devices'->s.idx->>'index', '')::INTEGER AS \"index\"",
                "generate_series(0, jsonb_array_length(w.status::jsonb->'gpu_devices') - 1) AS s(idx)",
            ],
        ),
    ],
    ids=["sqlite", "mysql", "postgres", "opengauss"],
)
def test_gpu_devices_view_id_disambiguates_missing_type_or_index(
    stmt, expected_fragments
):
    """Every dialect view preserves worker:type:index for complete rows and
    disambiguates any row missing type or index using its array ordinal."""
    for fragment in expected_fragments:
        assert fragment in stmt


def test_gpu_devices_view_mysql_avoids_json_value_for_type_and_index():
    """MySQL view stays compatible with servers older than 8.0.17 by using
    JSON_EXTRACT/JSON_UNQUOTE/JSON_TYPE instead of JSON_VALUE for type and index."""
    assert "JSON_VALUE(gpu_device, '$.type')" not in worker_after_create_view_stmt_mysql
    assert (
        "JSON_VALUE(gpu_device, '$.index')" not in worker_after_create_view_stmt_mysql
    )
