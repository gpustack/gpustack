"""Regression tests for large-fleet scheduling hydration, burst admission,
candidate pre-sampling, PD placement, and bounded worker probing."""

import asyncio
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy import event as sa_event
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.orm import sessionmaker
from sqlmodel import SQLModel
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.policies.worker_filters.backend_framework_filter import (
    BackendFrameworkFilter,
)
from gpustack.policies.worker_filters.gpu_schedulability_filter import (
    GPUSchedulabilityFilter,
)
from gpustack.routes import models as models_route
from gpustack.scheduler import scheduler
from gpustack.schemas.clusters import Cluster, ClusterProvider
from gpustack.schemas.models import (
    Model,
    ModelCreate,
    PlacementStrategyEnum,
    RoleSpec,
    SourceEnum,
)
from gpustack.schemas.workers import (
    CPUInfo,
    GPUCoreInfo,
    GPUDeviceStatus,
    MemoryInfo,
    Worker,
    WorkerStateEnum,
    WorkerStatus,
)
from gpustack.server import cache as server_cache
from gpustack.server import cluster_load, worker_request
from gpustack.server.pd import router_membership
from gpustack.server.worker_selector import WorkerSelector
from gpustack.validation.pd import placement as pd_placement


@pytest.fixture(autouse=True)
def _reset_scheduler_perf_caches():
    scheduler.clear_light_worker_summary_cache()
    yield
    scheduler.clear_light_worker_summary_cache()


def _make_worker(
    worker_id: int,
    *,
    cluster_id: int = 1,
    state: WorkerStateEnum = WorkerStateEnum.READY,
    deleted_at: datetime | None = None,
    labels: dict | None = None,
    gpu_count: int = 2,
    gpu_type: str = "cuda",
    vendor: str = "nvidia",
) -> Worker:
    gpus = [
        GPUDeviceStatus(
            index=i,
            device_index=i,
            name="NVIDIA H100 80GB HBM3",
            vendor=vendor,
            type=gpu_type,
            uuid=f"GPU-{worker_id:04d}-{i}",
            core=GPUCoreInfo(total=132, utilization_rate=10.0),
            memory=MemoryInfo(total=80 * 1024**3, used=0, utilization_rate=0.0),
        )
        for i in range(gpu_count)
    ]
    return Worker(
        id=worker_id,
        name=f"w-{worker_id:04d}",
        hostname=f"h-{worker_id:04d}",
        ip=f"10.0.{(worker_id // 250) % 250}.{(worker_id % 250) + 1}",
        ifname="eth0",
        port=10150,
        worker_uuid=f"uuid-{worker_id:04d}",
        token=f"tok-{worker_id:04d}",
        cluster_id=cluster_id,
        state=state,
        deleted_at=deleted_at,
        labels=labels or {"rack": f"r-{worker_id % 4}"},
        status=WorkerStatus(
            cpu=CPUInfo(total=64, utilization_rate=5.0),
            memory=MemoryInfo(total=256 * 1024**3, used=16 * 1024**3),
            gpu_devices=gpus,
        ),
    )


async def _wal_sqlite_engine(tmp_path):
    db_file = tmp_path / "sched_perf.db"
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{db_file}",
        connect_args={"isolation_level": None},
    )

    @sa_event.listens_for(engine.sync_engine, "connect")
    def _on_connect(dbapi_conn, _rec):
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL")
        cur.close()

    @sa_event.listens_for(engine.sync_engine, "begin")
    def _on_begin(conn):
        conn.exec_driver_sql("BEGIN")

    async with engine.begin() as conn:
        await conn.run_sync(
            SQLModel.metadata.create_all,
            tables=[Cluster.__table__, Worker.__table__],
        )
    factory = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    return engine, factory


@pytest.mark.asyncio
async def test_light_worker_summary_cache_respects_wal_snapshot_and_invalidation(
    tmp_path,
):
    scheduler.clear_light_worker_summary_cache()
    engine, factory = await _wal_sqlite_engine(tmp_path)
    try:
        async with factory() as s:
            s.add(
                Cluster(
                    id=1,
                    name="c1",
                    provider=ClusterProvider.Docker,
                    owner_principal_id=10,
                )
            )
            s.add(_make_worker(1))
            s.add(_make_worker(2, deleted_at=datetime.now(timezone.utc)))
            await s.commit()

        # Open WAL snapshot on s1 (sees 1 active worker), commit worker 3 on s2.
        # Because s1 is in an open SQLite snapshot transaction and allow_commit=False,
        # _load_light_worker_summaries must not write the stale snapshot into cache.
        async with factory() as s1:
            await s1.get(Cluster, 1)
            async with factory() as s2:
                s2.add(_make_worker(3))
                await s2.commit()
            cluster_load._invalidate_cluster_load_on_worker_event(
                SimpleNamespace(data=SimpleNamespace(cluster_id=1))
            )
            stale_view = await scheduler._load_light_worker_summaries(
                s1, fields={"cluster_id": 1, "deleted_at": None}, extra_conditions=[]
            )
            assert [w.id for w in stale_view] == [1]
            assert not scheduler._LIGHT_WORKER_SUMMARY_CACHE

        # Fresh session sees both active workers (1 and 3) and caches cleanly.
        async with factory() as s3:
            fresh = await scheduler._load_light_worker_summaries(
                s3, fields={"cluster_id": 1, "deleted_at": None}, extra_conditions=[]
            )
            assert sorted(w.id for w in fresh) == [1, 3]
            assert scheduler._LIGHT_WORKER_SUMMARY_CACHE

        scheduler._invalidate_light_worker_summary_cache_on_commit(None)
        assert not scheduler._LIGHT_WORKER_SUMMARY_CACHE
    finally:
        await server_cache.cache.clear()
        await engine.dispose()


@pytest.mark.asyncio
async def test_load_remote_eval_workers_keeps_all_for_local_path_and_caps_hub(tmp_path):
    scheduler.clear_light_worker_summary_cache()
    engine, factory = await _wal_sqlite_engine(tmp_path)
    try:
        async with factory() as s:
            s.add(
                Cluster(
                    id=1,
                    name="c1",
                    provider=ClusterProvider.Docker,
                    owner_principal_id=10,
                )
            )
            for idx in range(1, 91):
                s.add(_make_worker(idx))
            await s.commit()

        local_model = SimpleNamespace(
            cluster_id=1,
            source=SourceEnum.LOCAL_PATH,
            worker_selector=None,
            model_source_index=None,
        )
        hf_model = SimpleNamespace(
            cluster_id=1,
            source=SourceEnum.HUGGING_FACE,
            worker_selector=None,
            model_source_index=None,
        )
        async with factory() as s:
            local_workers = await scheduler._load_remote_eval_workers(s, local_model)
            assert len(local_workers) == 90
            assert 80 in {w.id for w in local_workers}

            hf_workers = await scheduler._load_remote_eval_workers(s, hf_model)
            assert len(hf_workers) == scheduler._REMOTE_EVAL_WORKER_HYDRATE_LIMIT

            unscoped_model = SimpleNamespace(
                cluster_id=None,
                source=SourceEnum.LOCAL_PATH,
                worker_selector=None,
                model_source_index=None,
            )
            assert await scheduler._load_remote_eval_workers(s, unscoped_model) == []
            assert scheduler._utc_timestamp("2025-06-14T10:00:40Z") == datetime(
                2025, 6, 14, 10, 0, 40, tzinfo=timezone.utc
            )
    finally:
        await server_cache.cache.clear()
        await engine.dispose()


@pytest.mark.asyncio
async def test_presample_ranking_and_full_fleet_fallback():
    model_spread = SimpleNamespace(
        id=1, placement_strategy=PlacementStrategyEnum.SPREAD
    )
    model_binpack = SimpleNamespace(
        id=1, placement_strategy=PlacementStrategyEnum.BINPACK
    )
    instances = [
        SimpleNamespace(model_id=1, worker_id=1, distributed_servers=None),
        SimpleNamespace(model_id=2, worker_id=2, distributed_servers=None),
        SimpleNamespace(model_id=2, worker_id=2, distributed_servers=None),
    ]
    ids = list(range(1, 10))
    spread_top, spread_rest = scheduler._pre_rank_unscoped_worker_ids(
        model_spread, ids, instances, sample_size=3
    )
    assert spread_top == [3, 4, 5]
    assert set(spread_top + spread_rest) == set(ids)

    binpack_top, _ = scheduler._pre_rank_unscoped_worker_ids(
        model_binpack, ids, instances, sample_size=3
    )
    assert binpack_top[:2] == [2, 1]

    # Verify _find_and_validate_candidate hydrates remaining_hydrate_ids on None/overcommit.
    sched = scheduler.Scheduler.__new__(scheduler.Scheduler)
    sched._config = MagicMock()
    model = SimpleNamespace(id=1, owner_principal_id=None)
    mi = SimpleNamespace(id=10, role=None, group_id=None, distributed_servers=None)
    initial_workers = [_make_worker(1)]
    extra_workers = [_make_worker(2)]
    calls = []

    async def _fake_find_candidate(_session, _cfg, _m, fleet, *_a, **_kw):
        calls.append([w.id for w in fleet])
        if 2 not in {w.id for w in fleet}:
            return SimpleNamespace(worker=fleet[0], overcommit=True), ["overcommit"]
        return SimpleNamespace(worker=fleet[-1], overcommit=False), []

    with (
        patch.object(scheduler, "find_candidate", side_effect=_fake_find_candidate),
        patch.object(
            scheduler, "_validate_placements", new=AsyncMock(return_value=None)
        ),
        patch.object(
            scheduler,
            "_hydrate_workers_by_ids",
            new=AsyncMock(return_value=extra_workers),
        ),
        patch.object(scheduler, "end_read_transaction", new=AsyncMock()),
    ):
        cand, msgs = await sched._find_and_validate_candidate(
            MagicMock(),
            model,
            mi,
            initial_workers,
            [],
            families_by_owner={},
            extra_context={},
            remaining_hydrate_ids=[2],
        )
        assert calls == [[1], [1, 2]]
        assert cand.worker.id == 2
        assert cand.overcommit is False
        assert msgs == []


@pytest.mark.asyncio
async def test_backend_framework_filter_memoizes_and_gpu_filter_fast_path():
    model = Model(
        id=1,
        name="m1",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/m1",
        backend="vLLM",
        categories=["llm"],
        replicas=1,
        cluster_id=1,
    )
    workers = [_make_worker(i) for i in range(1, 21)]
    bf_filter = BackendFrameworkFilter(model)

    fake_session = MagicMock()
    fake_session.__aenter__ = AsyncMock(return_value=fake_session)
    fake_session.__aexit__ = AsyncMock(return_value=None)
    with (
        patch(
            "gpustack.policies.worker_filters.backend_framework_filter.async_session",
            return_value=fake_session,
        ),
        patch(
            "gpustack.policies.worker_filters.backend_framework_filter.InferenceBackend.all",
            new=AsyncMock(return_value=[]),
        ),
        patch(
            "gpustack.policies.worker_filters.backend_framework_filter.RunnerOverrideEntry.all",
            new=AsyncMock(return_value=[]),
        ),
        patch.object(
            bf_filter, "_has_supported_runners", new=AsyncMock(return_value=True)
        ) as mock_has,
    ):
        kept, _ = await bf_filter.filter(workers)
        assert len(kept) == 20
        assert mock_has.await_count == 1

    gpu_filter = GPUSchedulabilityFilter(model)
    kept_gpu, msgs = await gpu_filter.filter(workers)
    assert len(kept_gpu) == 20
    assert msgs == []


@pytest.mark.asyncio
async def test_pd_placement_router_ips_and_model_frameworks_exclude_deleted(tmp_path):
    engine, factory = await _wal_sqlite_engine(tmp_path)
    try:
        async with factory() as s:
            s.add(
                Cluster(
                    id=1,
                    name="c1",
                    provider=ClusterProvider.Docker,
                    owner_principal_id=10,
                )
            )
            s.add(_make_worker(1, gpu_count=2, gpu_type="cuda", vendor="nvidia"))
            s.add(
                _make_worker(
                    2,
                    gpu_count=8,
                    gpu_type="rocm",
                    vendor="amd",
                    deleted_at=datetime.now(timezone.utc),
                )
            )
            await s.commit()

        async with factory() as s:
            ips = await router_membership.router_worker_ips(s, 1)
            assert set(ips.keys()) == {1}

            frameworks = await models_route._cluster_accelerator_frameworks(s, 1)
            assert frameworks == {"cuda"}

            model_in = ModelCreate(
                name="pd-span",
                source=SourceEnum.HUGGING_FACE,
                huggingface_repo_id="org/m1",
                cluster_id=1,
                backend="vLLM",
                roles=[
                    RoleSpec(
                        name="prefill",
                        replicas=1,
                        backend_parameters=["--tensor-parallel-size=4"],
                    )
                ],
            )
            spanning, widest = await pd_placement.roles_that_must_span(s, model_in, 1)
            # Deleted 8-GPU worker must be excluded, so widest is 2 and width-4 role spans.
            assert widest == 2
            assert spanning == [("prefill", 4)]
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_worker_selector_sliding_window_bounds_concurrency_and_prioritizes_ready():
    workers = [
        SimpleNamespace(id=1, name="not-ready-1", state=WorkerStateEnum.NOT_READY),
        *[
            SimpleNamespace(id=i, name=f"ready-{i}", state=WorkerStateEnum.READY)
            for i in range(2, 25)
        ],
    ]
    active = 0
    peak = 0
    order = []

    class _FakeFS:
        async def path_exists(self, worker, _path):
            nonlocal active, peak
            order.append(worker.name)
            active += 1
            peak = max(peak, active)
            try:
                if worker.id == 2:
                    await asyncio.sleep(0.3)
                    return SimpleNamespace(exists=False)
                await asyncio.sleep(0.01)
                return SimpleNamespace(exists=(worker.id == 15))
            finally:
                active -= 1

    selector = WorkerSelector(_FakeFS())
    found = await selector.find_worker_with_path(workers, path="/models/test")
    assert found is not None
    assert found.id == 15
    assert peak <= 8
    # READY workers are probed before NOT_READY worker.
    assert order[0].startswith("ready-")


@pytest.mark.asyncio
async def test_resolve_env_proxy_skips_thread_when_no_proxy_env(monkeypatch):
    for key in worker_request._PROXY_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    with patch.object(
        worker_request.asyncio,
        "to_thread",
        side_effect=AssertionError("to_thread should not be called"),
    ):
        proxy, auth = await worker_request._resolve_env_proxy_async(
            "http://10.0.0.2:10150/healthz",
            worker_request.aiohttp.ClientTimeout(total=5),
        )
        assert (proxy, auth) == (None, None)
