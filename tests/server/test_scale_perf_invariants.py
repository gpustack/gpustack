"""Deterministic control-plane scaling invariants.

Verifies machine-independent properties that prevent large-fleet regressions
without relying on wall-clock timing thresholds:
- O(1) SQL statement counts across fleet sizes (N=40 vs N=200 workers)
- Zero worker SQL queries on warm WorkerDerivedCache hits
- Column-projected / non-status queries on lightweight metadata paths
- Volatile GPU/CPU telemetry excluded from model evaluation cache digests
- Explicit allow_commit contract on WorkerDerivedCache.get_or_load
- Gateway upstream concurrency scaling defaults across config, s6, and Helm
"""

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import inspect
from pathlib import Path
import re
from types import SimpleNamespace
from typing import Any, AsyncIterator, List, Tuple

import pytest
from sqlalchemy import event as sa_event
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel.ext.asyncio.session import AsyncSession
import yaml

from gpustack import envs
from gpustack.api.tenant import TenantContext
from gpustack.exporter import exporter as metrics_exporter
from gpustack.routes import (
    cluster_topology,
    dashboard as dashboard_route,
    gpu_devices,
    inference_backend,
)
from gpustack.scheduler import evaluator, scheduler as scheduler_mod
from gpustack.schemas.cache_services import CacheService
from gpustack.schemas.clusters import (
    Cluster,
    ClusterProvider,
    ClusterStateEnum,
    WorkerPool,
)
from gpustack.schemas.models import Model, ModelInstance
from gpustack.schemas.principals import OrgRole, PrincipalType
from gpustack.schemas.workers import (
    CPUInfo,
    GPUCoreInfo,
    GPUDeviceStatus,
    MemoryInfo,
    Worker,
    WorkerStateEnum,
    WorkerStatus,
)
from gpustack.server import (
    cluster_accelerators,
    cluster_load,
    dashboard_overview,
    recipes as recipe_service,
)
from gpustack.server.cache import cache
from gpustack.server.worker_derived_cache import WorkerDerivedCache

REPO_ROOT = Path(__file__).resolve().parents[2]
_SMALL_N = 40
_LARGE_N = 200
_FULL_ORM_WORKER_MARKERS = ("workers.token", "workers.worker_uuid")


def _admin_ctx() -> TenantContext:
    user = SimpleNamespace(
        id=1,
        is_admin=True,
        kind=PrincipalType.USER,
    )
    return TenantContext(
        user=user,
        current_principal_id=1,
        org_role=OrgRole.OWNER,
        is_platform_admin=True,
    )


def _build_worker(wid: int, *, cluster_id: int = 1, worker_pool_id: int = 1) -> Worker:
    ip = f"10.10.{(wid // 250) % 250}.{(wid % 250) + 1}"
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    return Worker(
        id=wid,
        name=f"worker-{wid:04d}",
        hostname=f"host-{wid:04d}",
        ip=ip,
        advertise_address=ip,
        ifname="eth0",
        port=10150,
        metrics_port=10151,
        worker_uuid=f"uuid-{wid:04d}",
        token=f"tok-{wid:04d}",
        cluster_id=cluster_id,
        worker_pool_id=worker_pool_id,
        owner_principal_id=1,
        state=WorkerStateEnum.READY,
        created_at=now,
        updated_at=now,
        labels={"zone": f"az-{(wid % 2) + 1}", "rack": f"r-{wid % 4}"},
        status=WorkerStatus(
            cpu=CPUInfo(total=32, utilization_rate=15.0),
            memory=MemoryInfo(
                total=128 * 1024**3,
                used=32 * 1024**3,
                utilization_rate=25.0,
            ),
            gpu_devices=[
                GPUDeviceStatus(
                    index=0,
                    device_index=0,
                    name="NVIDIA H100 80GB HBM3",
                    vendor="nvidia",
                    type="cuda",
                    uuid=f"GPU-{wid:04d}-0",
                    core=GPUCoreInfo(total=132, utilization_rate=20.0),
                    memory=MemoryInfo(
                        total=80 * 1024**3,
                        used=20 * 1024**3,
                        utilization_rate=25.0,
                    ),
                    temperature=42.0,
                    power_used=180.0,
                )
            ],
        ),
    )


async def _seed_sqlite_db(db_path: Path, worker_count: int) -> None:
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(
                lambda sync_conn: Cluster.__table__.create(sync_conn, checkfirst=True)
            )
            await conn.run_sync(
                lambda sync_conn: WorkerPool.__table__.create(
                    sync_conn, checkfirst=True
                )
            )
            await conn.run_sync(
                lambda sync_conn: Worker.__table__.create(sync_conn, checkfirst=True)
            )
            await conn.run_sync(
                lambda sync_conn: Model.__table__.create(sync_conn, checkfirst=True)
            )
            await conn.run_sync(
                lambda sync_conn: ModelInstance.__table__.create(
                    sync_conn, checkfirst=True
                )
            )
            await conn.run_sync(
                lambda sync_conn: CacheService.__table__.create(
                    sync_conn, checkfirst=True
                )
            )
        async with AsyncSession(engine) as session:
            session.add(
                Cluster(
                    id=1,
                    name="scale-cluster",
                    provider=ClusterProvider.Docker,
                    state=ClusterStateEnum.READY,
                    owner_principal_id=1,
                )
            )
            session.add(
                WorkerPool(
                    id=1,
                    name="scale-pool",
                    instance_type="gpu-standard",
                    os_image="ubuntu-22.04",
                    image_name="gpustack/gpustack:latest",
                    cluster_id=1,
                    owner_principal_id=1,
                )
            )
            session.add_all([_build_worker(i) for i in range(1, worker_count + 1)])
            await session.commit()
    finally:
        await engine.dispose()


@pytest.fixture(scope="module")
def seeded_fleet_dbs(tmp_path_factory: pytest.TempPathFactory) -> Tuple[Path, Path]:
    base = tmp_path_factory.mktemp("scale_invariants")
    small_db = base / f"fleet_{_SMALL_N}.db"
    large_db = base / f"fleet_{_LARGE_N}.db"
    asyncio.run(_seed_sqlite_db(small_db, _SMALL_N))
    asyncio.run(_seed_sqlite_db(large_db, _LARGE_N))
    return small_db, large_db


@asynccontextmanager
async def _tracked_engine(
    db_path: Path,
) -> AsyncIterator[Tuple[Any, List[str]]]:
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}")
    queries: List[str] = []

    def _before_cursor_execute(
        conn, cursor, statement, parameters, context, executemany
    ):
        queries.append(" ".join(statement.split()))

    sa_event.listen(engine.sync_engine, "before_cursor_execute", _before_cursor_execute)
    try:
        yield engine, queries
    finally:
        sa_event.remove(
            engine.sync_engine, "before_cursor_execute", _before_cursor_execute
        )
        await engine.dispose()


def _select_queries(queries: List[str]) -> List[str]:
    return [q for q in queries if q.upper().startswith("SELECT ")]


def _worker_select_queries(queries: List[str]) -> List[str]:
    return [q for q in _select_queries(queries) if "FROM workers" in q]


def _assert_no_full_orm_worker_select(queries: List[str]) -> None:
    for q in _worker_select_queries(queries):
        for marker in _FULL_ORM_WORKER_MARKERS:
            assert marker not in q, f"Unexpected full Worker ORM projection: {q}"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "loader_name",
    [
        "cluster_load",
        "dashboard_summary",
        "dashboard_overview",
        "cluster_vendors",
        "gpu_devices",
        "inference_backend",
        "recipes_hardware_summary",
        "cluster_topology",
        "scheduler_light_summaries",
    ],
)
async def test_hot_worker_loaders_are_o1_queries_and_zero_sql_when_warm(
    seeded_fleet_dbs: Tuple[Path, Path],
    loader_name: str,
    monkeypatch: pytest.MonkeyPatch,
):
    """Hot worker-derived loaders execute O(1) SQL queries independent of fleet
    size, avoid full Worker ORM hydration, and hit 0 worker SQL queries when
    warm at large-fleet scale (N > 100)."""
    small_db, large_db = seeded_fleet_dbs
    ctx = _admin_ctx()

    if loader_name == "cluster_topology":

        async def _fake_capacity(_workers):
            return {}, True

        monkeypatch.setattr(
            cluster_topology, "_worker_capacity_with_status", _fake_capacity
        )

    async def _invoke(session: AsyncSession) -> None:
        if loader_name == "cluster_load":
            cluster = Cluster(
                id=1,
                name="scale-cluster",
                provider=ClusterProvider.Docker,
                state=ClusterStateEnum.READY,
                owner_principal_id=1,
            )
            await cluster_load.populate_clusters_summary_and_load(session, [cluster])
            assert cluster.workers in (_SMALL_N, _LARGE_N)
        elif loader_name == "dashboard_summary":
            w_cnt, gpu_cnt, _loads = (
                await dashboard_route._load_dashboard_worker_summary(session)
            )
            assert w_cnt in (_SMALL_N, _LARGE_N)
            assert gpu_cnt == w_cnt
        elif loader_name == "dashboard_overview":
            stats = await dashboard_overview._load_overview_worker_stats(session, None)
            assert stats.worker_group.total in (_SMALL_N, _LARGE_N)
        elif loader_name == "cluster_vendors":
            vendors = await cluster_accelerators.cluster_vendors(session, 1)
            assert vendors == {"nvidia"}
        elif loader_name == "gpu_devices":
            entries, _views = await gpu_devices._load_gpu_entries_for_scope(
                session,
                ctx=ctx,
                cluster_id=1,
                cache_key=gpu_devices._gpu_devices_cache_key(ctx, 1),
            )
            assert len(entries) in (_SMALL_N, _LARGE_N)
        elif loader_name == "inference_backend":
            inv = await inference_backend._load_worker_gpu_inventory(
                session,
                {"deleted_at": None},
                (),
                ("scale-invariant",),
            )
            assert inv is not None
            assert inv.worker_count in (_SMALL_N, _LARGE_N)
        elif loader_name == "recipes_hardware_summary":
            summary = await recipe_service.load_cluster_hardware_summary(session, 1)
            assert summary is not None
            assert "nvidia" in summary.present_vendors
        elif loader_name == "cluster_topology":
            resp = await cluster_topology.get_cluster_topology(session, ctx, 1)
            assert resp is not None
        elif loader_name == "scheduler_light_summaries":
            rows = await scheduler_mod._load_light_worker_summaries(
                session,
                fields={"cluster_id": 1, "deleted_at": None},
            )
            assert len(rows) in (_SMALL_N, _LARGE_N)

    # Cold run on N=40.
    await cache.clear()
    async with _tracked_engine(small_db) as (small_engine, small_queries):
        async with AsyncSession(small_engine, expire_on_commit=False) as session:
            await _invoke(session)
    small_selects = _select_queries(small_queries)
    _assert_no_full_orm_worker_select(small_queries)

    # Cold + warm runs on N=200 sharing the same engine (as in production).
    await cache.clear()
    async with _tracked_engine(large_db) as (large_engine, large_queries):
        async with AsyncSession(large_engine, expire_on_commit=False) as session:
            await _invoke(session)
        large_cold_queries = list(large_queries)
        large_queries.clear()

        async with AsyncSession(large_engine, expire_on_commit=False) as session:
            await _invoke(session)
        large_warm_queries = list(large_queries)

    large_cold_selects = _select_queries(large_cold_queries)
    _assert_no_full_orm_worker_select(large_cold_queries)
    assert len(large_cold_selects) == len(small_selects), (
        f"{loader_name}: SQL count grew with fleet size "
        f"(N={_SMALL_N}: {len(small_selects)}, N={_LARGE_N}: {len(large_cold_selects)})"
    )

    # Warm run on N=200 must issue 0 worker SQL queries.
    assert _worker_select_queries(large_warm_queries) == [], (
        f"{loader_name}: warm large-fleet cache still queried workers table: "
        f"{_worker_select_queries(large_warm_queries)}"
    )


@pytest.mark.asyncio
async def test_evaluator_load_workers_is_o1_and_zero_sql_when_warm(
    seeded_fleet_dbs: Tuple[Path, Path],
):
    """Evaluation worker loading must keep O(1) SQL count across fleet sizes
    and hit 0 workers SQL queries once light summaries and WorkerService caches
    are warm (catching regressions back to unbounded Worker.all_by_fields)."""
    small_db, large_db = seeded_fleet_dbs

    async def _run(session: AsyncSession) -> List[Worker]:
        return await evaluator._load_evaluation_workers(
            session,
            fields={"deleted_at": None},
            extra_conditions=[],
            worker_conditions=None,
            visible_clusters=None,
        )

    await cache.clear()
    async with _tracked_engine(small_db) as (small_engine, small_queries):
        async with AsyncSession(small_engine, expire_on_commit=False) as session:
            small_workers = await _run(session)
    assert len(small_workers) == _SMALL_N

    await cache.clear()
    async with _tracked_engine(large_db) as (large_engine, large_queries):
        async with AsyncSession(large_engine, expire_on_commit=False) as session:
            large_workers = await _run(session)
        assert len(large_workers) == _LARGE_N
        large_cold_queries = list(large_queries)
        large_queries.clear()

        # On SQLite/MySQL the first call's light-summary SELECT opens a
        # transaction so hydration skips writing to WorkerService's cache;
        # the second call hits the warm light-summary cache (no prior SELECT)
        # and populates WorkerService's cache cleanly.
        async with AsyncSession(large_engine, expire_on_commit=False) as session:
            hydrated_workers = await _run(session)
        assert len(hydrated_workers) == _LARGE_N
        large_queries.clear()

        # Once both light-summary and WorkerService caches are warm,
        # _load_evaluation_workers must issue zero SQL queries on workers.
        async with AsyncSession(large_engine, expire_on_commit=False) as session:
            warm_workers = await _run(session)
        assert len(warm_workers) == _LARGE_N
        large_warm_queries = list(large_queries)

    assert len(_select_queries(large_cold_queries)) == len(
        _select_queries(small_queries)
    )
    assert _worker_select_queries(large_warm_queries) == [], (
        "Warm _load_evaluation_workers still queried workers table: "
        f"{_worker_select_queries(large_warm_queries)}"
    )


@pytest.mark.asyncio
async def test_lightweight_metadata_queries_never_select_worker_status(
    seeded_fleet_dbs: Tuple[Path, Path],
):
    """Metadata-only queries must never project workers.status and must keep
    O(1) SQL statement counts from N=40 to N=200."""
    small_db, large_db = seeded_fleet_dbs
    ctx = _admin_ctx()

    async def _run_all(session: AsyncSession) -> None:
        workers_cnt, ready_cnt, gpus_cnt, _models_cnt = (
            await cluster_load.load_cluster_summary_counts(session, 1, use_cache=False)
        )
        assert workers_cnt in (_SMALL_N, _LARGE_N)
        assert ready_cnt == workers_cnt
        assert gpus_cnt == workers_cnt

        pool_workers, pool_ready = await cluster_load.load_worker_pool_counts(
            session, 1
        )
        assert pool_workers in (_SMALL_N, _LARGE_N)
        assert pool_ready == pool_workers

        summaries = await scheduler_mod._load_light_worker_summaries(
            session, fields={"cluster_id": 1, "deleted_at": None}
        )
        assert len(summaries) in (_SMALL_N, _LARGE_N)

        targets = await metrics_exporter._metrics_targets(session, is_proxy=False)
        target_count = sum(len(group["targets"]) for group in targets)
        assert target_count in (_SMALL_N, _LARGE_N)

        topo_workers = await cluster_topology._cluster_workers(session, ctx, 1)
        assert len(topo_workers) in (_SMALL_N, _LARGE_N)

    await cache.clear()
    async with _tracked_engine(small_db) as (small_engine, small_queries):
        async with AsyncSession(small_engine) as session:
            await _run_all(session)

    await cache.clear()
    async with _tracked_engine(large_db) as (large_engine, large_queries):
        async with AsyncSession(large_engine) as session:
            await _run_all(session)

    assert len(_select_queries(large_queries)) == len(_select_queries(small_queries))
    _assert_no_full_orm_worker_select(large_queries)

    # Specifically ensure metadata-only loaders (excluding topology's status
    # batch fetch) never touch workers.status.
    await cache.clear()
    async with _tracked_engine(large_db) as (large_engine, meta_queries):
        async with AsyncSession(large_engine) as session:
            await cluster_load.load_worker_pool_counts(session, 1)
            await scheduler_mod._load_light_worker_summaries(
                session, fields={"cluster_id": 1, "deleted_at": None}
            )
            await metrics_exporter._metrics_targets(session, is_proxy=False)

    for q in _worker_select_queries(meta_queries):
        assert (
            "workers.status" not in q
        ), f"Lightweight metadata query projected workers.status: {q}"


def test_eval_worker_digest_is_invariant_to_volatile_heartbeat_telemetry():
    """Volatile GPU/CPU heartbeat telemetry must never perturb model evaluation
    digests (which would defeat the evaluation cache on every heartbeat)."""
    worker = _build_worker(1)
    d_base_no_router = evaluator._worker_eval_digest(worker, has_router=False)
    d_base_router = evaluator._worker_eval_digest(worker, has_router=True)

    mutated = worker.model_copy(deep=True)
    mutated.status.cpu.utilization_rate = 98.5
    mutated.status.memory.used = 120 * 1024**3
    mutated.status.memory.utilization_rate = 93.75
    gpu = mutated.status.gpu_devices[0]
    gpu.power_used = 695.0
    gpu.temperature = 83.0
    gpu.core.utilization_rate = 99.0
    gpu.memory.used = 78 * 1024**3
    gpu.memory.utilization_rate = 97.5

    assert evaluator._worker_eval_digest(mutated, has_router=False) == d_base_no_router
    assert evaluator._worker_eval_digest(mutated, has_router=True) == d_base_router


def test_worker_derived_cache_get_or_load_requires_explicit_allow_commit():
    """allow_commit must stay a required keyword-only argument with no default
    so snapshot callers cannot silently commit an open read transaction."""
    sig = inspect.signature(WorkerDerivedCache.get_or_load)
    param = sig.parameters["allow_commit"]
    assert param.kind is inspect.Parameter.KEYWORD_ONLY
    assert param.default is inspect.Parameter.empty


def test_gateway_upstream_concurrency_scaling_defaults():
    """Embedded Higress, s6 scripts, and Helm chart defaults must keep
    upstream concurrency >= 100,000 so large fleets do not hit 503 overflow."""
    assert envs.GATEWAY_UPSTREAM_CONCURRENCY_THRESHOLD >= 100000

    defaults_sh = (
        REPO_ROOT / "pack/rootfs/etc/s6-overlay/scripts/default-variables.sh"
    ).read_text(encoding="utf-8")
    match = re.search(
        r'DEFAULT_UPSTREAM_CONCURRENCY_THRESHOLD="\$\{DEFAULT_UPSTREAM_CONCURRENCY_THRESHOLD:-(\d+)\}"',
        defaults_sh,
    )
    assert match is not None, "Missing DEFAULT_UPSTREAM_CONCURRENCY_THRESHOLD default"
    assert int(match.group(1)) >= 100000

    pilot_run = (REPO_ROOT / "pack/rootfs/etc/s6-overlay/s6-rc.d/pilot/run").read_text(
        encoding="utf-8"
    )
    assert 'DEFAULT_UPSTREAM_CONCURRENCY_THRESHOLD="10000"' not in pilot_run
    assert "export DEFAULT_UPSTREAM_CONCURRENCY_THRESHOLD" in pilot_run

    chart_values = yaml.safe_load(
        (REPO_ROOT / "charts/gpustack-chart/values.yaml").read_text(encoding="utf-8")
    )
    threshold = (
        chart_values.get("higress-core", {})
        .get("global", {})
        .get("defaultUpstreamConcurrencyThreshold")
    )
    assert isinstance(threshold, int) and threshold >= 100000
