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


def test_system_load_table_declares_timestamp_indexes():
    index_columns = {
        ix.name: tuple(col.name for col in ix.columns)
        for ix in SystemLoad.__table__.indexes
    }
    assert index_columns.get("idx_system_loads_cluster_id_timestamp") == (
        "cluster_id",
        "timestamp",
    )
    assert index_columns.get("idx_system_loads_timestamp") == ("timestamp",)


@pytest.mark.asyncio
async def test_system_load_collector_purges_expired_rows_in_batches(monkeypatch):
    import gpustack.server.system_load as system_load_mod

    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)

    monkeypatch.setattr(server_db, "engine", engine)
    monkeypatch.setattr(system_load_mod, "SYSTEM_LOAD_RETENTION_DAYS", 7, raising=False)
    monkeypatch.setattr(system_load_mod, "_CLEANUP_BATCH_SIZE", 2, raising=False)

    now_ts = int(datetime.now(timezone.utc).timestamp())
    expired_base = now_ts - 8 * 86400
    recent_ts = now_ts - 3600

    try:
        async with AsyncSession(engine, expire_on_commit=False) as session:
            session.add_all(
                [SystemLoad(timestamp=expired_base + idx, cpu=10.0) for idx in range(5)]
                + [SystemLoad(timestamp=recent_ts, cpu=42.0)]
            )
            await session.commit()

        collector = SystemLoadCollector(cleanup_interval=3600)
        await collector._collect_once()

        async with AsyncSession(engine, expire_on_commit=False) as session:
            remaining = await SystemLoad.all(session)
            timestamps = [row.timestamp for row in remaining]
            assert all(ts >= recent_ts for ts in timestamps)
            assert recent_ts in timestamps

            # Inserting an old row before cleanup_interval elapses stays throttled,
            # and setting SYSTEM_LOAD_RETENTION_DAYS <= 0 disables cleanup altogether.
            session.add(SystemLoad(timestamp=expired_base, cpu=5.0))
            await session.commit()

        await collector._collect_once()
        async with AsyncSession(engine, expire_on_commit=False) as session:
            timestamps = [row.timestamp for row in await SystemLoad.all(session)]
            assert expired_base in timestamps

        collector._last_cleanup_monotonic = None
        monkeypatch.setattr(
            system_load_mod, "SYSTEM_LOAD_RETENTION_DAYS", 0, raising=False
        )
        await collector._collect_once()
        async with AsyncSession(engine, expire_on_commit=False) as session:
            timestamps = [row.timestamp for row in await SystemLoad.all(session)]
            assert expired_base in timestamps
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_cleanup_continues_a_backlog_without_waiting_for_the_interval(
    monkeypatch,
):
    """One pass is bounded, so a backlog larger than it must be worked off by the
    following collections rather than by one pass per cleanup interval."""
    import gpustack.server.system_load as system_load_mod

    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)

    monkeypatch.setattr(system_load_mod, "SYSTEM_LOAD_RETENTION_DAYS", 7)
    monkeypatch.setattr(system_load_mod, "_CLEANUP_BATCH_SIZE", 2)
    monkeypatch.setattr(system_load_mod, "_CLEANUP_MAX_BATCHES_PER_PASS", 2)
    expired_ts = int(datetime.now(timezone.utc).timestamp()) - 8 * 86400

    try:
        async with AsyncSession(engine, expire_on_commit=False) as session:
            session.add_all([SystemLoad(timestamp=expired_ts) for _ in range(9)])
            await session.commit()

            collector = SystemLoadCollector(cleanup_interval=3600)
            deleted = [await collector._cleanup_expired(session) for _ in range(3)]
            assert deleted == [4, 4, 1]

            # Caught up: the interval applies again.
            session.add(SystemLoad(timestamp=expired_ts))
            await session.commit()
            assert await collector._cleanup_expired(session) == 0
    finally:
        await engine.dispose()


def test_v2_4_0_migration_creates_and_drops_system_loads_indexes():
    import importlib.util
    from pathlib import Path

    import sqlalchemy as sa
    from alembic.migration import MigrationContext
    from alembic.operations import Operations

    mig_path = (
        Path(__file__).resolve().parents[2]
        / "gpustack/migrations/versions/2026_11_26_1000-b6e37a509d24_v2_4_0_database_changes.py"
    )
    spec = importlib.util.spec_from_file_location("v2_4_0_bundle", mig_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    sync_engine = sa.create_engine("sqlite:///:memory:")
    try:
        with sync_engine.begin() as conn:
            conn.execute(
                sa.text(
                    "CREATE TABLE system_loads ("
                    "id INTEGER PRIMARY KEY, "
                    "timestamp INTEGER NOT NULL, "
                    "cluster_id INTEGER)"
                )
            )
            ctx = MigrationContext.configure(conn)
            with Operations.context(ctx):
                mod._upgrade_system_loads_indexes()
                # Re-running upgrade must be idempotent.
                mod._upgrade_system_loads_indexes()
                names_after_up = {
                    ix["name"] for ix in sa.inspect(conn).get_indexes("system_loads")
                }
                assert "idx_system_loads_cluster_id_timestamp" in names_after_up
                assert "idx_system_loads_timestamp" in names_after_up

                mod._downgrade_system_loads_indexes()
                names_after_down = {
                    ix["name"] for ix in sa.inspect(conn).get_indexes("system_loads")
                }
                assert "idx_system_loads_cluster_id_timestamp" not in names_after_down
                assert "idx_system_loads_timestamp" not in names_after_down
    finally:
        sync_engine.dispose()
