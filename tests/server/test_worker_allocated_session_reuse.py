"""Regression tests for session reuse and partial-read handling in worker allocation lookups."""

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import SQLModel
from sqlmodel.ext.asyncio.session import AsyncSession

import gpustack.schemas  # noqa: F401
from gpustack.api.tenant import TenantContext
from gpustack.policies.base import Allocated
from gpustack.routes import (
    cluster_topology,
    gpu_devices,
    workers as workers_route,
)
from gpustack.schemas.clusters import Cluster
from gpustack.schemas.gpu_devices import GPUDevice
from gpustack.schemas.models import (
    ComputedResourceClaim,
    Model,
    ModelInstance,
    ModelInstanceStateEnum,
    SourceEnum,
)
from gpustack.schemas.principals import OrgRole, PrincipalType
from gpustack.schemas.workers import (
    GPUDeviceStatus,
    MemoryInfo,
    Worker,
    WorkerListParams,
    WorkerStateEnum,
    WorkerStatus,
)
from gpustack.server import cache as server_cache
from gpustack.server import worker_allocated_cache as alloc_cache


def _admin_ctx() -> TenantContext:
    user = SimpleNamespace(id=1, is_admin=True, kind=PrincipalType.USER, worker=None)
    return TenantContext(
        user=user,
        current_principal_id=1,
        org_role=OrgRole.OWNER,
        is_platform_admin=True,
    )


@pytest_asyncio.fixture
async def seeded_engine():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)

    source = {"source": SourceEnum.HUGGING_FACE, "huggingface_repo_id": "org/model"}
    async with AsyncSession(engine, expire_on_commit=False) as s:
        s.add_all(
            [
                Cluster(id=1, name="c1", owner_principal_id=1, hashed_suffix="abc"),
                Worker(
                    id=1,
                    name="w1",
                    hostname="w1",
                    ip="192.0.2.1",
                    ifname="eth0",
                    port=10150,
                    worker_uuid="uuid-1",
                    cluster_id=1,
                    owner_principal_id=1,
                    state=WorkerStateEnum.READY,
                    status=WorkerStatus(
                        memory=MemoryInfo(total=1000, used=100),
                        gpu_devices=[
                            GPUDeviceStatus(
                                index=0,
                                uuid="gpu-1-0",
                                name="H100",
                                vendor="nvidia",
                                type="cuda",
                                memory=MemoryInfo(total=800, used=50),
                            )
                        ],
                    ),
                ),
                Worker(
                    id=2,
                    name="w2-uma",
                    hostname="w2",
                    ip="192.0.2.2",
                    ifname="eth0",
                    port=10150,
                    worker_uuid="uuid-2",
                    cluster_id=1,
                    owner_principal_id=1,
                    state=WorkerStateEnum.READY,
                    status=WorkerStatus(
                        memory=MemoryInfo(total=2000, used=200, is_unified_memory=True),
                        gpu_devices=[
                            GPUDeviceStatus(
                                index=0,
                                uuid="gpu-2-0",
                                name="Apple M4 Max",
                                vendor="apple",
                                type="mps",
                                memory=MemoryInfo(
                                    total=2000, used=200, is_unified_memory=True
                                ),
                            )
                        ],
                    ),
                ),
                Model(id=1, name="m1", cluster_id=1, **source),
                ModelInstance(
                    id=1,
                    name="m1-0",
                    model_id=1,
                    model_name="m1",
                    cluster_id=1,
                    worker_id=1,
                    worker_name="w1",
                    gpu_type="cuda",
                    gpu_indexes=[0],
                    state=ModelInstanceStateEnum.RUNNING,
                    computed_resource_claim=ComputedResourceClaim(
                        ram=100, vram={0: 300}
                    ),
                    **source,
                ),
            ]
        )
        await s.commit()

    await server_cache.cache.clear()
    alloc_cache._cache_ram_revision = None
    yield engine
    await server_cache.cache.clear()
    alloc_cache._cache_ram_revision = None
    await engine.dispose()


@pytest.mark.asyncio
async def test_get_workers_never_nests_sessions_and_handles_omitted_allocations(
    seeded_engine, monkeypatch
):
    active_sessions = 0
    peak_sessions = 0

    @asynccontextmanager
    async def tracked_session():
        nonlocal active_sessions, peak_sessions
        active_sessions += 1
        peak_sessions = max(peak_sessions, active_sessions)
        try:
            async with AsyncSession(seeded_engine, expire_on_commit=False) as s:
                yield s
        finally:
            active_sessions -= 1

    monkeypatch.setattr(workers_route, "async_session", tracked_session)
    monkeypatch.setattr(alloc_cache, "async_session", tracked_session)
    monkeypatch.setattr(alloc_cache, "_entry_lock", asyncio.Lock())
    monkeypatch.setattr(alloc_cache, "_cache_ram_lock", asyncio.Lock())

    ctx = _admin_ctx()
    res = await workers_route.get_workers(
        user=ctx.user,
        ctx=ctx,
        params=WorkerListParams(page=1, perPage=20, watch=False),
    )
    assert len(res.items) == 2
    assert (
        peak_sessions == 1
    ), f"Expected no nested DB sessions, got peak={peak_sessions}"

    # When get_workers_allocated omits a worker due to a partial DB read failure,
    # get_workers must not raise KeyError and must leave capacity unknown (None)
    # rather than falsely reporting 0 allocated / 100% free.
    monkeypatch.setattr(
        workers_route,
        "get_workers_allocated",
        AsyncMock(return_value={1: Allocated(ram=100, vram={0: 300})}),
    )
    partial_res = await workers_route.get_workers(
        user=ctx.user,
        ctx=ctx,
        params=WorkerListParams(page=1, perPage=20, watch=False),
    )
    by_id = {w.id: w for w in partial_res.items}
    assert by_id[1].status.memory.allocated == 100
    assert by_id[2].status.memory.allocated is None
    assert by_id[2].status.memory.allocatable is None
    assert by_id[2].status.gpu_devices[0].memory.allocated is None
    assert by_id[2].status.gpu_devices[0].memory.allocatable is None


@pytest.mark.asyncio
async def test_load_devices_vram_reuses_caller_session_and_handles_omitted_worker(
    seeded_engine, monkeypatch
):
    @asynccontextmanager
    async def forbidden_nested_session():
        raise AssertionError("worker_allocated_cache opened a nested async_session()")
        yield  # pragma: no cover

    monkeypatch.setattr(alloc_cache, "async_session", forbidden_nested_session)
    monkeypatch.setattr(alloc_cache, "_entry_lock", asyncio.Lock())
    monkeypatch.setattr(alloc_cache, "_cache_ram_lock", asyncio.Lock())

    devices = [
        GPUDevice(
            id="1:cuda:0",
            worker_id=1,
            worker_name="w1",
            worker_ip="192.0.2.1",
            worker_ifname="eth0",
            index=0,
            name="H100",
            uuid="gpu-1-0",
            vendor="nvidia",
            type="cuda",
            memory=MemoryInfo(total=800, used=50),
        ),
        GPUDevice(
            id="2:mps:0",
            worker_id=2,
            worker_name="w2-uma",
            worker_ip="192.0.2.2",
            worker_ifname="eth0",
            index=0,
            name="Apple M4 Max",
            uuid="gpu-2-0",
            vendor="apple",
            type="mps",
            memory=MemoryInfo(total=2000, used=200, is_unified_memory=True),
        ),
    ]

    async with AsyncSession(seeded_engine, expire_on_commit=False) as session:
        vram_map = await gpu_devices._load_devices_vram(session, devices)
        assert vram_map["1:cuda:0"].allocated == 300
        assert vram_map["1:cuda:0"].allocatable == 500
        assert vram_map["2:mps:0"].allocated == 0
        assert vram_map["2:mps:0"].allocatable == 2000

        # Simulate partial read failure omitting the unified-memory worker.
        monkeypatch.setattr(
            gpu_devices, "get_workers_allocated", AsyncMock(return_value={})
        )
        partial_map = await gpu_devices._load_devices_vram(session, devices)
        assert partial_map["2:mps:0"].allocated is None
        assert partial_map["2:mps:0"].allocatable is None


@pytest.mark.asyncio
async def test_cluster_topology_preview_reuses_caller_session_on_cache_miss(
    seeded_engine, monkeypatch
):
    @asynccontextmanager
    async def forbidden_nested_session():
        raise AssertionError("topology preview opened a nested async_session()")
        yield  # pragma: no cover

    monkeypatch.setattr(alloc_cache, "async_session", forbidden_nested_session)
    monkeypatch.setattr(alloc_cache, "_entry_lock", asyncio.Lock())
    monkeypatch.setattr(alloc_cache, "_cache_ram_lock", asyncio.Lock())

    ctx = _admin_ctx()
    async with AsyncSession(seeded_engine, expire_on_commit=False) as session:
        view = await cluster_topology.preview_cluster_topology(
            session=session,
            ctx=ctx,
            id=1,
            body=None,
        )
    assert view.total_workers == 2
    by_id = {w.id: w for w in view.workers}
    assert by_id[1].gpus == 1
    assert by_id[1].free_gpus == 0
    assert by_id[2].gpus == 1
    assert by_id[2].free_gpus == 1
