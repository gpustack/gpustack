from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.tenant import TenantContext
from gpustack.routes import clusters as clusters_route
from gpustack.routes import dashboard as dashboard_route
from gpustack.schemas.clusters import (
    Cluster,
    ClusterProvider,
    ClusterPublic,
    ClusterStateEnum,
    WorkerPool,
)
from gpustack.schemas.models import (
    ComputedResourceClaim,
    DistributedServerCoordinateModeEnum,
    DistributedServers,
    Model,
    ModelInstance,
    ModelInstanceStateEnum,
    ModelInstanceSubordinateWorker,
    ModelStateEnum,
)
from gpustack.schemas.workers import (
    CPUInfo,
    GPUCoreInfo,
    GPUDeviceConfig,
    GPUDeviceStatus,
    GPUMaintenance,
    MemoryInfo,
    Worker,
    WorkerStateEnum,
    WorkerStatus,
)
from gpustack.server import cluster_accelerators
from gpustack.server import cluster_load
from gpustack.server import dashboard_overview
from gpustack.server.bus import Event, EventType
from gpustack.server.cache import cache
from gpustack.server.worker_derived_cache import bump_worker_cache_version


def _make_worker(
    wid: int,
    cluster_id: int = 1,
    state: WorkerStateEnum = WorkerStateEnum.READY,
    owner_principal_id: int = 1,
    vendor: str = "nvidia",
    vram_total: int = 80 * 1024**3,
    gpu_util: float = 50.0,
    vram_util: float = 25.0,
    gpu_device_configs=None,
    worker_pool_id=None,
) -> Worker:
    return Worker(
        id=wid,
        name=f"worker-{wid}",
        hostname=f"worker-{wid}",
        ip=f"10.0.{wid // 250}.{wid % 250 + 1}",
        advertise_address=f"10.0.{wid // 250}.{wid % 250 + 1}",
        ifname="eth0",
        port=10150,
        metrics_port=10151,
        worker_uuid=f"uuid-{wid}",
        cluster_id=cluster_id,
        worker_pool_id=worker_pool_id,
        owner_principal_id=owner_principal_id,
        state=state,
        gpu_device_configs=gpu_device_configs or {},
        status=WorkerStatus(
            cpu=CPUInfo(total=8, utilization_rate=20.0),
            memory=MemoryInfo(total=64 * 1024**3, used=16 * 1024**3),
            gpu_devices=[
                GPUDeviceStatus(
                    index=0,
                    name="H100",
                    vendor=vendor,
                    type="cuda",
                    uuid=f"GPU-{wid}-0",
                    core=GPUCoreInfo(total=100, utilization_rate=gpu_util),
                    memory=MemoryInfo(
                        total=vram_total,
                        used=vram_total // 4,
                        utilization_rate=vram_util,
                    ),
                )
            ],
        ),
    )


def test_compute_allocated_vram_restricts_to_referenced_ready_workers(monkeypatch):
    seen_worker_ids = []
    orig = cluster_load.compute_workers_allocated

    def _recording(instances, worker_ids):
        seen_worker_ids.append(set(worker_ids))
        return orig(instances, worker_ids)

    monkeypatch.setattr(cluster_load, "compute_workers_allocated", _recording)

    mi_primary = ModelInstance(
        id=1,
        name="mi-1",
        model_id=1,
        model_name="m1",
        cluster_id=1,
        worker_id=2,
        gpu_indexes=[0],
        state=ModelInstanceStateEnum.RUNNING,
        computed_resource_claim=ComputedResourceClaim(vram={0: 10 * 1024**3}),
        distributed_servers=DistributedServers(
            mode=DistributedServerCoordinateModeEnum.INITIALIZE_LATER,
            subordinate_workers=[
                ModelInstanceSubordinateWorker(
                    worker_id=5,
                    computed_resource_claim=ComputedResourceClaim(
                        vram={0: 6 * 1024**3}
                    ),
                )
            ],
        ),
    )
    ready_ids = set(range(1, 501))

    # Empty instances short-circuit without calling compute_workers_allocated.
    assert cluster_load._compute_allocated_vram([], ready_ids, 100 * 1024**3) == (
        0,
        0.0,
    )
    assert seen_worker_ids == []

    # Active instances only pass the intersection of referenced and ready worker IDs.
    allocated, rate = cluster_load._compute_allocated_vram(
        [mi_primary], ready_ids, 100 * 1024**3
    )
    assert seen_worker_ids == [{2, 5}]
    assert allocated == 16 * 1024**3
    assert rate == 16.0


@pytest.mark.asyncio
async def test_cluster_load_cache_invalidation_and_mid_query_version_guard(monkeypatch):
    await cache.clear()
    monkeypatch.setattr(cluster_load, "_CLUSTER_LOAD_CACHE_MIN_WORKERS", 0)

    engine = create_async_engine("sqlite+aiosqlite://")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(Cluster.__table__.create)
            await conn.run_sync(WorkerPool.__table__.create)
            await conn.run_sync(Worker.__table__.create)
            await conn.run_sync(Model.__table__.create)
            await conn.run_sync(ModelInstance.__table__.create)

        async with AsyncSession(engine) as session:
            session.add(
                Cluster(
                    id=1,
                    name="c1",
                    provider=ClusterProvider.Docker,
                    state=ClusterStateEnum.READY,
                    owner_principal_id=1,
                )
            )
            session.add(
                WorkerPool(
                    id=10,
                    name="pool-10",
                    cluster_id=1,
                    owner_principal_id=1,
                    instance_type="g1",
                    os_image="ubuntu",
                    image_name="img",
                    replicas=2,
                )
            )
            session.add(_make_worker(1, cluster_id=1, worker_pool_id=10))
            session.add(
                _make_worker(
                    2,
                    cluster_id=1,
                    state=WorkerStateEnum.NOT_READY,
                    worker_pool_id=10,
                )
            )
            await session.commit()

        # Verify SQL aggregate for worker pool counts.
        async with AsyncSession(engine) as session:
            assert await cluster_load.load_worker_pool_counts(session, 10) == (2, 1)

        # Populate cluster bucket cache and verify summary counts reuse it.
        async with AsyncSession(engine) as session:
            c1 = Cluster(
                id=1,
                name="c1",
                provider=ClusterProvider.Docker,
                state=ClusterStateEnum.READY,
                owner_principal_id=1,
            )
            await cluster_load.populate_clusters_summary_and_load(session, [c1])
            assert c1._workers == 2
            assert c1._ready_workers == 1
            assert c1._gpus == 2
            assert 1 in cluster_load._CLUSTER_WORKER_BUCKET_CACHE

            # load_cluster_summary_counts should hit the cached worker bucket.
            counts = await cluster_load.load_cluster_summary_counts(session, 1)
            assert counts == (2, 1, 2, 0)

        # Moving a worker across clusters invalidates all cluster buckets.
        move_event = Event(
            type=EventType.UPDATED,
            id=1,
            data=SimpleNamespace(cluster_id=2),
            changed_fields={"cluster_id": ([1], [2])},
        )
        bump_worker_cache_version(move_event)
        cluster_load._CLUSTER_WORKER_BUCKET_STORE.on_event(move_event)
        assert cluster_load._CLUSTER_WORKER_BUCKET_CACHE == {}

        # A worker commit mid-fetch must prevent writing the in-flight result to cache.
        orig_fetch = cluster_load._fetch_uncached_cluster_buckets

        async def _fetch_with_concurrent_commit(session, uncached_ids):
            result = await orig_fetch(session, uncached_ids)
            update_event = Event(
                type=EventType.UPDATED,
                id=1,
                data=SimpleNamespace(cluster_id=1),
                changed_fields={"state": (["ready"], ["not_ready"])},
            )
            bump_worker_cache_version(update_event)
            cluster_load._CLUSTER_WORKER_BUCKET_STORE.on_event(update_event)
            return result

        monkeypatch.setattr(
            cluster_load,
            "_fetch_uncached_cluster_buckets",
            _fetch_with_concurrent_commit,
        )
        async with AsyncSession(engine) as session:
            buckets = await cluster_load._load_cluster_worker_buckets(session, [1])
            assert buckets[1]["workers"] == 2
            assert 1 not in cluster_load._CLUSTER_WORKER_BUCKET_CACHE
    finally:
        await cache.clear()
        await engine.dispose()


@pytest.mark.asyncio
async def test_dashboard_overview_raw_projection_tenant_isolation_and_version_guard(
    monkeypatch,
):
    await cache.clear()
    monkeypatch.setattr(dashboard_overview, "_OVERVIEW_WORKER_STATS_CACHE_THRESHOLD", 0)

    engine = create_async_engine("sqlite+aiosqlite://")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(Cluster.__table__.create)
            await conn.run_sync(Worker.__table__.create)
            await conn.run_sync(Model.__table__.create)
            await conn.run_sync(ModelInstance.__table__.create)

        async with AsyncSession(engine) as session:
            session.add(
                Cluster(
                    id=1,
                    name="c-org1",
                    provider=ClusterProvider.Docker,
                    state=ClusterStateEnum.READY,
                    owner_principal_id=10,
                )
            )
            session.add(
                Cluster(
                    id=2,
                    name="c-org2",
                    provider=ClusterProvider.Docker,
                    state=ClusterStateEnum.READY,
                    owner_principal_id=20,
                )
            )
            session.add(
                _make_worker(1, cluster_id=1, owner_principal_id=10, gpu_util=60.0)
            )
            session.add(
                _make_worker(
                    2,
                    cluster_id=2,
                    owner_principal_id=20,
                    state=WorkerStateEnum.NOT_READY,
                )
            )
            session.add(
                Model(
                    id=1,
                    name="m1",
                    cluster_id=1,
                    owner_principal_id=10,
                    source="huggingface",
                    huggingface_repo_id="org/m1",
                    replicas=1,
                    ready_replicas=1,
                    state=ModelStateEnum.RUNNING,
                )
            )
            session.add(
                ModelInstance(
                    id=1,
                    name="mi-1",
                    source="huggingface",
                    huggingface_repo_id="org/m1",
                    model_id=1,
                    model_name="m1",
                    cluster_id=1,
                    worker_id=1,
                    gpu_indexes=[0],
                    owner_principal_id=10,
                    state=ModelInstanceStateEnum.RUNNING,
                    computed_resource_claim=ComputedResourceClaim(
                        vram={0: 20 * 1024**3}
                    ),
                )
            )
            await session.commit()

        from gpustack.schemas.principals import PrincipalType

        admin_ctx = TenantContext(
            user=SimpleNamespace(id=1, kind=PrincipalType.USER),
            is_platform_admin=True,
            current_principal_id=None,
            org_role=None,
        )
        org1_ctx = TenantContext(
            user=SimpleNamespace(id=10, kind=PrincipalType.USER),
            is_platform_admin=False,
            current_principal_id=10,
            org_role=None,
        )

        async with AsyncSession(engine, expire_on_commit=False) as session:
            summary_all = await dashboard_overview.get_resource_summary(
                session, admin_ctx, owner_id=None
            )
            assert summary_all.workers.total == 2
            assert summary_all.workers.unhealthy == 1
            assert summary_all.gpus.total == 2
            assert summary_all.gpu_utilization == 60.0
            assert summary_all.vram_allocated == 20 * 1024**3
            assert summary_all.vram_total == 80 * 1024**3

            # Scoped org summary must only see org 10's worker.
            summary_org1 = await dashboard_overview.get_resource_summary(
                session, org1_ctx, owner_id=10
            )
            assert summary_org1.workers.total == 1
            assert summary_org1.workers.unhealthy == 0
            assert summary_org1.vram_allocated == 20 * 1024**3
            assert 10 in dashboard_overview._OVERVIEW_WORKER_STATS_TTL_CACHE

        # Commit landing between Cluster query and Worker query must skip caching.
        dashboard_overview.invalidate_overview_worker_stats_cache()
        orig_resolve = dashboard_overview.resolve_worker_statuses

        async def _resolve_with_commit(session, pairs):
            res = await orig_resolve(session, pairs)
            bump_worker_cache_version(
                Event(
                    type=EventType.UPDATED,
                    id=1,
                    data=SimpleNamespace(cluster_id=1),
                    changed_fields={"state": (["ready"], ["not_ready"])},
                )
            )
            return res

        monkeypatch.setattr(
            dashboard_overview, "resolve_worker_statuses", _resolve_with_commit
        )
        async with AsyncSession(engine) as session:
            await dashboard_overview.get_resource_summary(
                session, org1_ctx, owner_id=10
            )
            assert 10 not in dashboard_overview._OVERVIEW_WORKER_STATS_TTL_CACHE
    finally:
        await cache.clear()
        await engine.dispose()


@pytest.mark.asyncio
async def test_cluster_vendors_raw_projection_respects_maintenance_and_cache(
    monkeypatch,
):
    await cache.clear()
    monkeypatch.setattr(cluster_accelerators, "_CLUSTER_VENDORS_CACHE_THRESHOLD", 0)

    engine = create_async_engine("sqlite+aiosqlite://")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(Cluster.__table__.create)
            await conn.run_sync(Worker.__table__.create)

        async with AsyncSession(engine) as session:
            session.add(
                Cluster(
                    id=1,
                    name="c1",
                    provider=ClusterProvider.Docker,
                    state=ClusterStateEnum.READY,
                    owner_principal_id=1,
                )
            )
            session.add(_make_worker(1, cluster_id=1, vendor="NVIDIA"))
            session.add(
                _make_worker(
                    2,
                    cluster_id=1,
                    vendor="AMD",
                    gpu_device_configs={
                        "uuid:GPU-2-0": GPUDeviceConfig(
                            uuid="GPU-2-0",
                            maintenance=GPUMaintenance(enabled=True),
                        ).model_dump()
                    },
                )
            )
            await session.commit()

        async with AsyncSession(engine) as session:
            vendors = await cluster_accelerators.cluster_vendors(session, 1)
            assert vendors == {"nvidia"}
            assert 1 in cluster_accelerators._CLUSTER_VENDORS_TTL_CACHE

        cluster_accelerators._CLUSTER_VENDORS_STORE.on_event(
            Event(
                type=EventType.UPDATED,
                id=1,
                data=SimpleNamespace(cluster_id=1),
                changed_fields={"state": (["ready"], ["not_ready"])},
            )
        )
        assert 1 not in cluster_accelerators._CLUSTER_VENDORS_TTL_CACHE
    finally:
        await cache.clear()
        await engine.dispose()


@pytest.mark.asyncio
async def test_dashboard_worker_summary_cache_isolated_by_tenant_and_version_guard(
    monkeypatch,
):
    await cache.clear()
    monkeypatch.setattr(
        dashboard_route, "_DASHBOARD_WORKER_SUMMARY_CACHE_MIN_WORKERS", 0
    )

    engine = create_async_engine("sqlite+aiosqlite://")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(Cluster.__table__.create)
            await conn.run_sync(Worker.__table__.create)

        async with AsyncSession(engine) as session:
            session.add(
                Cluster(
                    id=1,
                    name="c1",
                    provider=ClusterProvider.Docker,
                    state=ClusterStateEnum.READY,
                    owner_principal_id=10,
                )
            )
            session.add(_make_worker(1, cluster_id=1, owner_principal_id=10))
            session.add(_make_worker(2, cluster_id=1, owner_principal_id=20))
            await session.commit()

        async with AsyncSession(engine) as session:
            with dashboard_route._dashboard_worker_summary_scope():
                w10, g10, _ = await dashboard_route._load_dashboard_worker_summary(
                    session, cluster_id=1, owner_principal_id=10
                )
                w20, g20, _ = await dashboard_route._load_dashboard_worker_summary(
                    session, cluster_id=1, owner_principal_id=20
                )
                assert (w10, g10) == (1, 1)
                assert (w20, g20) == (1, 1)
                assert (1, 10) in dashboard_route._DASHBOARD_WORKER_SUMMARY_TTL_CACHE
                assert (1, 20) in dashboard_route._DASHBOARD_WORKER_SUMMARY_TTL_CACHE

        # Commit landing mid-query must prevent caching the stale snapshot.
        dashboard_route.invalidate_dashboard_worker_summary_cache()
        orig_summarize = dashboard_route.summarize_worker_rows

        def _summarize_with_commit(rows):
            bump_worker_cache_version(
                Event(
                    type=EventType.UPDATED,
                    id=1,
                    data=SimpleNamespace(cluster_id=1),
                    changed_fields={"state": (["ready"], ["not_ready"])},
                )
            )
            return orig_summarize(rows)

        monkeypatch.setattr(
            dashboard_route, "summarize_worker_rows", _summarize_with_commit
        )
        async with AsyncSession(engine) as session:
            with dashboard_route._dashboard_worker_summary_scope():
                await dashboard_route._load_dashboard_worker_summary(
                    session, cluster_id=1, owner_principal_id=10
                )
                assert (
                    1,
                    10,
                ) not in dashboard_route._DASHBOARD_WORKER_SUMMARY_TTL_CACHE
    finally:
        await cache.clear()
        await engine.dispose()


@pytest.mark.asyncio
async def test_redact_cluster_event_populates_counts_and_does_not_freeze_replay(
    monkeypatch,
):
    from gpustack.server import db as server_db

    monkeypatch.setattr(server_db, "engine", object())

    class _DummySessionCtx:
        async def __aenter__(self):
            return object()

        async def __aexit__(self, *_args):
            return False

    monkeypatch.setattr(clusters_route, "async_session", lambda: _DummySessionCtx())
    monkeypatch.setattr(
        clusters_route,
        "load_cluster_summary_counts",
        AsyncMock(return_value=(12, 10, 96, 3)),
    )

    now = datetime.now(timezone.utc)
    cluster_pub = ClusterPublic(
        id=7,
        name="c7",
        provider=ClusterProvider.Docker,
        state=ClusterStateEnum.READY,
        created_at=now,
        updated_at=now,
        workers=0,
        ready_workers=0,
        gpus=0,
        models=0,
    )
    event = Event(
        type=EventType.UPDATED,
        id=7,
        data=cluster_pub,
        changed_fields={"name": (["old"], ["c7"]), "k8s_options": (None, {})},
    )
    await clusters_route._redact_cluster_event(event)
    assert getattr(clusters_route._redact_cluster_event, "_cacheable", False) is False
    assert "k8s_options" not in event.changed_fields
    assert cluster_pub.workers == 12
    assert cluster_pub.ready_workers == 10
    assert cluster_pub.gpus == 96
    assert cluster_pub.models == 3


@pytest.mark.asyncio
async def test_cluster_streaming_replays_live_counts_and_recovers_after_count_failure(
    monkeypatch,
):
    import json
    from gpustack.server import db as server_db

    await cache.clear()
    engine = create_async_engine("sqlite+aiosqlite://")
    monkeypatch.setattr(server_db, "engine", engine)

    class _DummySessionCtx:
        async def __aenter__(self):
            return object()

        async def __aexit__(self, *_args):
            return False

    now = datetime.now(timezone.utc)
    async with engine.begin() as conn:
        await conn.run_sync(Cluster.__table__.create)
    async with AsyncSession(engine) as session:
        session.add(
            Cluster(
                id=7,
                name="c7",
                provider=ClusterProvider.Docker,
                state=ClusterStateEnum.READY,
                owner_principal_id=1,
                created_at=now,
                updated_at=now,
            )
        )
        await session.commit()
    monkeypatch.setattr(clusters_route, "async_session", lambda: _DummySessionCtx())

    counts_state = {"value": (2, 2, 16, 1), "fail": False}

    async def _dynamic_counts(_session, _cid):
        if counts_state["fail"]:
            raise RuntimeError("transient db error")
        return counts_state["value"]

    monkeypatch.setattr(clusters_route, "load_cluster_summary_counts", _dynamic_counts)

    async def _read_first_replay():
        gen = Cluster.streaming(
            fields={"deleted_at": None},
            event_transform=clusters_route._redact_cluster_event,
        )
        try:
            raw = await gen.__anext__()
            return json.loads(raw)["data"]["workers"]
        finally:
            await gen.aclose()

    try:
        # First watcher sees 2 workers.
        assert await _read_first_replay() == 2

        # After a third worker is added, a new watcher must see 3 (not frozen 2).
        counts_state["value"] = (3, 3, 24, 1)
        assert await _read_first_replay() == 3

        # Transient count query failure returns 0 without poisoning future watchers.
        counts_state["fail"] = True
        assert await _read_first_replay() == 0

        counts_state["fail"] = False
        assert await _read_first_replay() == 3
    finally:
        await cache.clear()
        await engine.dispose()


@pytest.mark.asyncio
async def test_caches_do_not_pin_repeatable_read_snapshot_and_controller_bypasses_cache(
    monkeypatch, tmp_path
):
    from sqlalchemy import event as sa_event, text
    from gpustack.schemas.principals import PrincipalType

    await cache.clear()
    monkeypatch.setattr(cluster_load, "_CLUSTER_LOAD_CACHE_MIN_WORKERS", 0)
    monkeypatch.setattr(
        dashboard_route, "_DASHBOARD_WORKER_SUMMARY_CACHE_MIN_WORKERS", 0
    )
    monkeypatch.setattr(dashboard_overview, "_OVERVIEW_WORKER_STATS_CACHE_THRESHOLD", 0)
    monkeypatch.setattr(cluster_accelerators, "_CLUSTER_VENDORS_CACHE_THRESHOLD", 0)

    db_path = tmp_path / "rr_snapshot.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}")

    # Enable WAL and emit explicit BEGIN on SQLAlchemy transaction start so
    # SELECT queries genuinely hold a REPEATABLE READ snapshot until commit().
    @sa_event.listens_for(engine.sync_engine, "connect")
    def _set_sqlite_wal(dbapi_conn, _record):
        dbapi_conn.isolation_level = None
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.close()

    @sa_event.listens_for(engine.sync_engine, "begin")
    def _emit_begin(conn):
        conn.exec_driver_sql("BEGIN")

    try:
        async with engine.begin() as conn:
            await conn.run_sync(Cluster.__table__.create)
            await conn.run_sync(Worker.__table__.create)
            await conn.run_sync(Model.__table__.create)
            await conn.run_sync(ModelInstance.__table__.create)

        async with AsyncSession(engine, expire_on_commit=False) as session:
            session.add(
                Cluster(
                    id=1,
                    name="c1",
                    provider=ClusterProvider.Docker,
                    state=ClusterStateEnum.READY,
                    owner_principal_id=1,
                )
            )
            session.add(_make_worker(1, cluster_id=1, vendor="NVIDIA"))
            session.add(_make_worker(2, cluster_id=1, vendor="NVIDIA"))
            await session.commit()

        admin_ctx = TenantContext(
            user=SimpleNamespace(id=1, kind=PrincipalType.USER),
            is_platform_admin=True,
            current_principal_id=None,
            org_role=None,
        )

        async def _pin_snapshot_and_commit_worker(wid: int, vendor: str):
            """Return an AsyncSession pinned to the pre-commit snapshot while
            another connection commits worker ``wid``."""
            caller = AsyncSession(engine, expire_on_commit=False)
            await caller.exec(text("SELECT id FROM clusters"))
            async with AsyncSession(engine, expire_on_commit=False) as writer:
                writer.add(_make_worker(wid, cluster_id=1, vendor=vendor))
                await writer.commit()
            created_event = Event(
                type=EventType.CREATED,
                id=wid,
                data=SimpleNamespace(cluster_id=1),
            )
            bump_worker_cache_version(created_event)
            cluster_load._CLUSTER_WORKER_BUCKET_STORE.on_event(created_event)
            # Prove the caller's open transaction really sees the old snapshot
            # before prepare_worker_cache_read runs.
            pre_count = (
                await caller.exec(text("SELECT COUNT(*) FROM workers"))
            ).scalar_one()
            return caller, pre_count

        # 1. cluster_load (allow_commit=True): ends old snapshot and caches 3.
        caller, pre_count = await _pin_snapshot_and_commit_worker(3, "NVIDIA")
        try:
            assert pre_count == 2
            c1 = Cluster(
                id=1,
                name="c1",
                provider=ClusterProvider.Docker,
                state=ClusterStateEnum.READY,
                owner_principal_id=1,
            )
            await cluster_load.populate_clusters_summary_and_load(caller, [c1])
            assert c1._workers == 3
            assert cluster_load._CLUSTER_WORKER_BUCKET_CACHE[1][1]["workers"] == 3
        finally:
            await caller.close()

        # 2. dashboard (allow_commit=True): ends old snapshot and caches 4.
        caller, pre_count = await _pin_snapshot_and_commit_worker(4, "NVIDIA")
        try:
            assert pre_count == 3
            with dashboard_route._dashboard_worker_summary_scope():
                w_cnt, g_cnt, _ = await dashboard_route._load_dashboard_worker_summary(
                    caller, cluster_id=1
                )
                assert (w_cnt, g_cnt) == (4, 4)
            assert (
                dashboard_route._DASHBOARD_WORKER_SUMMARY_TTL_CACHE[(1, None)][1][0]
                == 4
            )
        finally:
            await caller.close()

        # 3. dashboard_overview (allow_commit=True): ends old snapshot and caches 5.
        caller, pre_count = await _pin_snapshot_and_commit_worker(5, "NVIDIA")
        try:
            assert pre_count == 4
            overview = await dashboard_overview.get_resource_summary(
                caller, admin_ctx, owner_id=None
            )
            assert overview.workers.total == 5
            assert (
                dashboard_overview._OVERVIEW_WORKER_STATS_TTL_CACHE[None][
                    1
                ].worker_group.total
                == 5
            )
        finally:
            await caller.close()

        # 4. cluster_vendors (allow_commit=False): keeps caller's transaction
        # untouched and skips caching the old snapshot so fresh sessions see AMD.
        caller, pre_count = await _pin_snapshot_and_commit_worker(6, "AMD")
        try:
            assert pre_count == 5
            stale_vendors = await cluster_accelerators.cluster_vendors(caller, 1)
            assert stale_vendors == {"nvidia"}
            assert 1 not in cluster_accelerators._CLUSTER_VENDORS_TTL_CACHE
        finally:
            await caller.close()

        async with AsyncSession(engine, expire_on_commit=False) as fresh_session:
            fresh_vendors = await cluster_accelerators.cluster_vendors(fresh_session, 1)
            assert fresh_vendors == {"nvidia", "amd"}
            assert 1 in cluster_accelerators._CLUSTER_VENDORS_TTL_CACHE

        # 5. use_cache=False bypasses _CLUSTER_WORKER_BUCKET_CACHE
        # (used by WorkerController._publish_cluster_update).
        cluster_load._CLUSTER_WORKER_BUCKET_CACHE[1] = (
            cluster_load.monotonic(),
            {"workers": 99, "ready_workers": 99, "gpus": 999},
        )
        async with AsyncSession(engine, expire_on_commit=False) as session:
            assert await cluster_load.load_cluster_summary_counts(
                session, 1, use_cache=True
            ) == (99, 99, 999, 0)
            assert await cluster_load.load_cluster_summary_counts(
                session, 1, use_cache=False
            ) == (6, 6, 6, 0)
    finally:
        await cache.clear()
        await engine.dispose()


@pytest.mark.asyncio
async def test_concurrent_cache_fills_do_not_deadlock_small_connection_pool(
    monkeypatch, tmp_path
):
    import asyncio
    from sqlalchemy import text
    from sqlalchemy.pool import AsyncAdaptedQueuePool

    await cache.clear()
    monkeypatch.setattr(cluster_load, "_CLUSTER_LOAD_CACHE_MIN_WORKERS", 0)
    monkeypatch.setattr(
        dashboard_route, "_DASHBOARD_WORKER_SUMMARY_CACHE_MIN_WORKERS", 0
    )
    monkeypatch.setattr(dashboard_overview, "_OVERVIEW_WORKER_STATS_CACHE_THRESHOLD", 0)
    monkeypatch.setattr(cluster_accelerators, "_CLUSTER_VENDORS_CACHE_THRESHOLD", 0)

    db_path = tmp_path / "small_pool.db"
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{db_path}",
        poolclass=AsyncAdaptedQueuePool,
        pool_size=3,
        max_overflow=0,
        # A deadlock never resolves, so the exact value only bounds how long a failure
        # takes. Keep it well above event loop pauses (e.g. a full GC late in a large
        # test session), which also expire waiting checkouts.
        pool_timeout=10,
    )
    try:
        async with engine.begin() as conn:
            await conn.run_sync(Cluster.__table__.create)
            await conn.run_sync(Worker.__table__.create)
            await conn.run_sync(Model.__table__.create)
            await conn.run_sync(ModelInstance.__table__.create)

        async with AsyncSession(engine, expire_on_commit=False) as session:
            session.add(
                Cluster(
                    id=1,
                    name="c1",
                    provider=ClusterProvider.Docker,
                    state=ClusterStateEnum.READY,
                    owner_principal_id=1,
                )
            )
            session.add(_make_worker(1, cluster_id=1, vendor="NVIDIA"))
            await session.commit()

        # Run 5 concurrent callers over a 3-connection pool. Holding a second
        # connection per caller, or keeping one while queued on a cache-fill lock,
        # would deadlock and hit pool_timeout.
        async def _run_cluster_load():
            async with AsyncSession(engine, expire_on_commit=False) as session:
                await session.exec(text("SELECT 1"))
                c1 = Cluster(
                    id=1,
                    name="c1",
                    provider=ClusterProvider.Docker,
                    state=ClusterStateEnum.READY,
                    owner_principal_id=1,
                )
                await cluster_load.populate_clusters_summary_and_load(session, [c1])
                return c1._workers

        async def _run_dashboard_summary():
            async with AsyncSession(engine, expire_on_commit=False) as session:
                await session.exec(text("SELECT 1"))
                summary = await dashboard_route._load_dashboard_worker_summary(
                    session, cluster_id=1
                )
                return summary[0]

        async def _run_overview_stats():
            async with AsyncSession(engine, expire_on_commit=False) as session:
                await session.exec(text("SELECT 1"))
                stats = await dashboard_overview._load_overview_worker_stats(
                    session, None
                )
                return stats.ready_worker_ids

        async def _run_vendors():
            async with AsyncSession(engine, expire_on_commit=False) as session:
                await session.exec(text("SELECT 1"))
                return await cluster_accelerators.cluster_vendors(session, 1)

        counts = await asyncio.gather(*[_run_cluster_load() for _ in range(5)])
        assert counts == [1] * 5

        summaries = await asyncio.gather(*[_run_dashboard_summary() for _ in range(5)])
        assert summaries == [1] * 5

        ready_ids = await asyncio.gather(*[_run_overview_stats() for _ in range(5)])
        assert [list(ids) for ids in ready_ids] == [[1]] * 5

        cluster_accelerators.invalidate_cluster_vendors_cache()
        vendor_sets = await asyncio.gather(*[_run_vendors() for _ in range(5)])
        assert vendor_sets == [{"nvidia"}] * 5
    finally:
        await cache.clear()
        await engine.dispose()
