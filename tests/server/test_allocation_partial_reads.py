"""Allocations are computed from rows that were read with only some of their fields.

A field that the computation needs and the query leaves out would be loaded on
access, which an asynchronous session refuses. So these run against real rows.
"""

import asyncio
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import SQLModel, select
from sqlmodel.ext.asyncio.session import AsyncSession

import gpustack.schemas  # noqa: F401
from gpustack.schemas.clusters import Cluster
from gpustack.schemas.models import (
    ComputedResourceClaim,
    Model,
    ModelInstance,
    ModelInstanceSleepStatus,
    ModelInstanceStateEnum,
    SleepPhaseEnum,
    SleepReasonEnum,
    SourceEnum,
)
from gpustack.schemas.workers import (
    GPUDeviceStatus,
    MemoryInfo,
    Worker,
    WorkerStateEnum,
    WorkerStatus,
)
from gpustack.server import cache as server_cache
from gpustack.server import worker_allocated_cache as allocations
from gpustack.server.cluster_load import populate_clusters_load

CLAIMED, RESIDUAL, LOCKED = 40, 3, 7
ASLEEP = ModelInstanceSleepStatus(
    phase=SleepPhaseEnum.ASLEEP,
    reason=SleepReasonEnum.POOL,
    residual_vram_bytes=RESIDUAL,
    locked_ram_bytes=LOCKED,
)


@pytest_asyncio.fixture
async def new_session():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as connection:
        await connection.run_sync(SQLModel.metadata.create_all)

    @asynccontextmanager
    async def opened():
        async with AsyncSession(engine, expire_on_commit=False) as session:
            yield session

    yield opened
    await engine.dispose()


async def _run_a_replica(new_session, sleep_status):
    source = {"source": SourceEnum.HUGGING_FACE, "huggingface_repo_id": "org/m"}
    device = GPUDeviceStatus(
        index=0, uuid="g0", type="cuda", memory=MemoryInfo(total=100, used=0)
    )
    async with new_session() as session:
        session.add_all(
            [
                Cluster(id=1, name="c", owner_principal_id=1, hashed_suffix="x"),
                Worker(
                    id=1,
                    name="w",
                    hostname="w",
                    ip="192.0.2.1",
                    ifname="eth0",
                    port=1,
                    worker_uuid="w",
                    cluster_id=1,
                    state=WorkerStateEnum.READY,
                    status=WorkerStatus(
                        gpu_devices=[device], memory=MemoryInfo(total=100, used=0)
                    ),
                ),
                Model(id=1, name="m", cluster_id=1, **source),
                ModelInstance(
                    id=1,
                    name="m-1",
                    model_id=1,
                    model_name="m",
                    cluster_id=1,
                    worker_id=1,
                    worker_name="w",
                    gpu_type="cuda",
                    gpu_indexes=[0],
                    state=ModelInstanceStateEnum.RUNNING,
                    computed_resource_claim=ComputedResourceClaim(
                        ram=5, vram={0: CLAIMED}
                    ),
                    sleep_status=sleep_status,
                    **source,
                ),
            ]
        )
        await session.commit()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "sleep_status, ram, vram", [(None, 5, CLAIMED), (ASLEEP, 5 + LOCKED, RESIDUAL)]
)
async def test_workers_count_what_their_replicas_hold(
    new_session, monkeypatch, sleep_status, ram, vram
):
    await _run_a_replica(new_session, sleep_status)
    monkeypatch.setattr(allocations, "_entry_lock", asyncio.Lock())
    monkeypatch.setattr(allocations, "async_session", new_session)
    no_cache = AsyncMock(return_value={})
    monkeypatch.setattr(allocations, "_get_cache_workers_ram", no_cache)
    await server_cache.cache.clear()
    try:
        # The single read raises, where the one for a list leaves the Worker out.
        allocated = await allocations.get_worker_allocated(1)
        assert await allocations.get_workers_allocated([1]) == {1: allocated}
    finally:
        await server_cache.cache.clear()
    assert (allocated.ram, allocated.vram) == (ram, {0: vram})


@pytest.mark.asyncio
@pytest.mark.parametrize("sleep_status, vram", [(None, CLAIMED), (ASLEEP, RESIDUAL)])
async def test_clusters_count_what_their_replicas_hold(new_session, sleep_status, vram):
    await _run_a_replica(new_session, sleep_status)
    async with new_session() as session:
        cluster = (await session.exec(select(Cluster))).one()
        workers = (await session.exec(select(Worker))).all()
        # The relationship is never loaded on its own.
        cluster.__dict__["cluster_workers"] = list(workers)
        await populate_clusters_load(session, [cluster])
        load = cluster._load
    assert load is not None
    assert load.vram_allocated == vram
