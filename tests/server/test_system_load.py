from datetime import datetime, timezone

import pytest
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import SQLModel
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.schemas.clusters import Cluster, ClusterProvider, ClusterStateEnum
from gpustack.schemas.principals import Principal, PrincipalType
from gpustack.schemas.system_load import SystemLoad
from gpustack.schemas.workers import (
    CPUInfo,
    GPUCoreInfo,
    GPUDeviceStatus,
    MemoryInfo,
    Worker,
    WorkerStateEnum,
    WorkerStatus,
)
from gpustack.server import db as server_db
from gpustack.server.system_load import SystemLoadCollector, compute_system_load


def _worker_status(
    cpu_rate: float, mem_rate: float, gpu_rates: list[tuple[float, float]]
):
    return WorkerStatus(
        cpu=CPUInfo(total=16, utilization_rate=cpu_rate),
        memory=MemoryInfo(total=100, used=int(mem_rate), utilization_rate=mem_rate),
        gpu_devices=[
            GPUDeviceStatus(
                vendor="NVIDIA",
                type="cuda",
                index=idx,
                name="H100",
                core=GPUCoreInfo(total=132, utilization_rate=gpu_u),
                memory=MemoryInfo(
                    is_unified_memory=False,
                    total=100,
                    used=int(vram_u),
                    utilization_rate=vram_u,
                ),
            )
            for idx, (gpu_u, vram_u) in enumerate(gpu_rates)
        ],
    )


@pytest.mark.asyncio
async def test_system_load_collector_matches_compute_system_load(monkeypatch):
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)

    monkeypatch.setattr(server_db, "engine", engine)
    try:
        async with AsyncSession(engine, expire_on_commit=False) as session:
            owner = Principal(name="org", kind=PrincipalType.ORG)
            session.add(owner)
            await session.commit()
            await session.refresh(owner)

            c1 = Cluster(
                name="c1",
                provider=ClusterProvider.Docker,
                state=ClusterStateEnum.READY,
                owner_principal_id=owner.id,
            )
            c2 = Cluster(
                name="c2",
                provider=ClusterProvider.Docker,
                state=ClusterStateEnum.READY,
                owner_principal_id=owner.id,
            )
            session.add_all([c1, c2])
            await session.commit()
            await session.refresh(c1)
            await session.refresh(c2)

            workers = [
                Worker(
                    name="w1",
                    hostname="h1",
                    worker_uuid="u-1",
                    ip="10.0.0.1",
                    ifname="eth0",
                    port=10150,
                    cluster_id=c1.id,
                    owner_principal_id=owner.id,
                    state=WorkerStateEnum.READY,
                    status=_worker_status(20.0, 40.0, [(50.0, 60.0), (70.0, 80.0)]),
                ),
                Worker(
                    name="w2",
                    hostname="h2",
                    worker_uuid="u-2",
                    ip="10.0.0.2",
                    ifname="eth0",
                    port=10150,
                    cluster_id=c2.id,
                    owner_principal_id=owner.id,
                    state=WorkerStateEnum.READY,
                    status=_worker_status(80.0, 60.0, [(90.0, 100.0)]),
                ),
                # Provisioning and soft-deleted workers must be excluded.
                Worker(
                    name="w-prov",
                    hostname="h3",
                    worker_uuid="u-3",
                    ip="10.0.0.3",
                    ifname="eth0",
                    port=10150,
                    cluster_id=c1.id,
                    owner_principal_id=owner.id,
                    state=WorkerStateEnum.PROVISIONING,
                    status=_worker_status(100.0, 100.0, [(100.0, 100.0)]),
                ),
                Worker(
                    name="w-del",
                    hostname="h4",
                    worker_uuid="u-4",
                    ip="10.0.0.4",
                    ifname="eth0",
                    port=10150,
                    cluster_id=c1.id,
                    owner_principal_id=owner.id,
                    state=WorkerStateEnum.READY,
                    deleted_at=datetime.now(timezone.utc),
                    status=_worker_status(100.0, 100.0, [(100.0, 100.0)]),
                ),
            ]
            session.add_all(workers)
            await session.commit()

        expected = {
            sl.cluster_id: (sl.cpu, sl.ram, sl.gpu, sl.vram)
            for sl in compute_system_load([w for w in workers if w.deleted_at is None])
        }
        collected = await SystemLoadCollector()._collect_once()
        actual = {sl.cluster_id: (sl.cpu, sl.ram, sl.gpu, sl.vram) for sl in collected}
        assert actual == expected
        assert actual[c1.id] == pytest.approx((20.0, 40.0, 60.0, 70.0))
        assert actual[c2.id] == pytest.approx((80.0, 60.0, 90.0, 100.0))
        assert actual[None] == pytest.approx((50.0, 50.0, 70.0, 80.0))

        async with AsyncSession(engine, expire_on_commit=False) as session:
            persisted = await SystemLoad.all(session)
            assert len(persisted) == 3
    finally:
        await engine.dispose()


def test_empty_workers_cpu_memory_matches_gpu_default():
    from gpustack.server.system_load import (
        compute_avg_cpu_memory_utilization_rate,
        compute_avg_gpu_utilization_rate,
    )

    assert compute_avg_cpu_memory_utilization_rate([]) == {None: (0, 0)}
    assert compute_avg_gpu_utilization_rate([]) == {None: (0, 0)}


def test_extract_status_rates_handles_json_null_string():
    from gpustack.server.system_load import _extract_status_rates

    assert _extract_status_rates("null") == (0.0, 0.0, 0, 0.0, 0, 0.0)
    assert _extract_status_rates(b"null") == (0.0, 0.0, 0, 0.0, 0, 0.0)
    assert _extract_status_rates("[]") == (0.0, 0.0, 0, 0.0, 0, 0.0)


def test_unassigned_worker_does_not_overwrite_fleet_aggregate():
    from gpustack.server.system_load import _accumulate_cluster_loads

    rows = [
        (1, _worker_status(20.0, 40.0, [(60.0, 80.0)])),
        (None, _worker_status(80.0, 60.0, [(20.0, 40.0)])),
    ]
    cpu_mem, gpu_vram = _accumulate_cluster_loads(rows)
    assert set(cpu_mem.keys()) == {None, 1}
    assert cpu_mem[1] == pytest.approx((20.0, 40.0))
    assert gpu_vram[1] == pytest.approx((60.0, 80.0))
    # Fleet-wide aggregate under key None must include both workers.
    assert cpu_mem[None] == pytest.approx((50.0, 50.0))
    assert gpu_vram[None] == pytest.approx((40.0, 60.0))
