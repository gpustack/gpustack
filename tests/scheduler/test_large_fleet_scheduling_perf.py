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

from gpustack.policies.base import ModelInstanceScheduleCandidate
from gpustack.policies.candidate_selectors.gguf_resource_fit_selector import (
    GGUFResourceFitSelector,
)
from gpustack.policies.worker_filters.backend_framework_filter import (
    BackendFrameworkFilter,
)
from gpustack.policies.worker_filters.gpu_schedulability_filter import (
    GPUSchedulabilityFilter,
)
from gpustack.routes import models as models_route
from gpustack.scheduler import evaluator, scheduler
from gpustack.schemas.clusters import Cluster, ClusterProvider
from gpustack.schemas.models import (
    ComputedResourceClaim,
    GPUSelector,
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
    Maintenance,
    MemoryInfo,
    Worker,
    WorkerStateEnum,
    WorkerStatus,
)
from gpustack.server import cache as server_cache
from gpustack.server import worker_request
from gpustack.server.worker_derived_cache import bump_worker_cache_version
from gpustack.server.pd import router_membership
from gpustack.server.services import WorkerService
from gpustack.server.worker_selector import WorkerPathCheckError, WorkerSelector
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
            bump_worker_cache_version(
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

        scheduler._LIGHT_WORKER_SUMMARY_STORE.on_event(None)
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
            worker_selector={"role": "decode"},
            model_source_index=None,
        )
        hf_model = SimpleNamespace(
            cluster_id=1,
            source=SourceEnum.HUGGING_FACE,
            worker_selector=None,
            model_source_index=None,
        )
        async with factory() as s:
            # Top-level worker_selector must not drop workers needed by role-level
            # selector overrides on LOCAL_PATH models.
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

    # BINPACK prefers higher allocated VRAM/RAM even with fewer instances.
    weighted_instances = [
        SimpleNamespace(
            model_id=2,
            worker_id=2,
            computed_resource_claim=ComputedResourceClaim(vram={0: 2 * 1024**3}),
            distributed_servers=None,
        ),
        SimpleNamespace(
            model_id=3,
            worker_id=2,
            computed_resource_claim=ComputedResourceClaim(vram={1: 2 * 1024**3}),
            distributed_servers=None,
        ),
        SimpleNamespace(
            model_id=4,
            worker_id=5,
            computed_resource_claim=ComputedResourceClaim(vram={0: 40 * 1024**3}),
            distributed_servers=None,
        ),
    ]
    weighted_ids, _ = scheduler._pre_rank_unscoped_worker_ids(
        model_binpack, ids, weighted_instances, sample_size=3
    )
    assert weighted_ids[:2] == [5, 2]

    weighted_workers = [_make_worker(i, gpu_count=2) for i in ids]
    sampled_weighted = scheduler._sample_unscoped_workers(
        model_binpack, weighted_workers, weighted_instances, sample_size=3
    )
    assert [w.id for w in sampled_weighted[:2]] == [5, 2]

    # Mixed-spec BINPACK ranks by highest per-GPU allocated VRAM rather than
    # total worker VRAM: 1x60 GiB single-GPU worker outranks 150x(8x10 GiB).
    mixed_ids = list(range(1, 152))
    mixed_instances = [
        SimpleNamespace(
            model_id=10,
            worker_id=wid,
            computed_resource_claim=ComputedResourceClaim(
                vram={g: 10 * 1024**3 for g in range(8)}
            ),
            distributed_servers=None,
        )
        for wid in range(1, 151)
    ] + [
        SimpleNamespace(
            model_id=11,
            worker_id=151,
            computed_resource_claim=ComputedResourceClaim(vram={0: 60 * 1024**3}),
            distributed_servers=None,
        )
    ]
    mixed_top, _ = scheduler._pre_rank_unscoped_worker_ids(
        model_binpack, mixed_ids, mixed_instances, sample_size=128
    )
    assert mixed_top[0] == 151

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
            return (
                ModelInstanceScheduleCandidate(
                    worker=fleet[0],
                    gpu_indexes=[0],
                    computed_resource_claim=ComputedResourceClaim(),
                    overcommit=True,
                ),
                ["overcommit"],
            )
        return (
            ModelInstanceScheduleCandidate(
                worker=fleet[-1],
                gpu_indexes=[0],
                computed_resource_claim=ComputedResourceClaim(),
                overcommit=False,
            ),
            [],
        )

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
async def test_pd_placement_router_ips_and_model_frameworks_exclude_deleted(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        evaluator, "load_backend_definition", AsyncMock(return_value=None)
    )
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
async def test_worker_selector_sliding_window_bounds_concurrency_and_prioritizes_ready(
    monkeypatch,
):
    workers = [
        SimpleNamespace(id=1, name="not-ready-1", state=WorkerStateEnum.NOT_READY),
        *[
            SimpleNamespace(id=i, name=f"ready-{i}", state=WorkerStateEnum.READY)
            for i in range(2, 55)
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
                return SimpleNamespace(exists=(worker.id == 45))
            finally:
                active -= 1

    selector = WorkerSelector(_FakeFS())
    found = await selector.find_worker_with_path(workers, path="/models/test")
    assert found is not None
    assert found.id == 45
    assert 8 < peak <= 32
    # READY workers are probed before NOT_READY worker.
    assert order[0].startswith("ready-")

    # Overall deadline bounds total wait when workers hang.
    monkeypatch.setattr(
        "gpustack.server.worker_selector._PATH_PROBE_DEADLINE_SECONDS", 0.05
    )

    class _HungFS:
        async def path_exists(self, _worker, _path):
            await asyncio.sleep(5)
            return SimpleNamespace(exists=False)

    with pytest.raises(WorkerPathCheckError, match="Timed out"):
        await WorkerSelector(_HungFS()).find_worker_with_path(
            workers[:10], path="/models/hung"
        )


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


def test_gguf_selected_gpu_filter_does_not_mutate_shared_cached_worker():
    cached_worker = _make_worker(1, gpu_count=8)
    model = Model(
        id=1,
        name="gguf-1",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/gguf",
        huggingface_filename="m.gguf",
        backend="llama-box",
        categories=["llm"],
        replicas=1,
        cluster_id=1,
        gpu_selector=GPUSelector(gpu_ids=[f"{cached_worker.name}:cuda:0"]),
    )
    selector = GGUFResourceFitSelector.__new__(GGUFResourceFitSelector)
    selector._model = model

    filtered = selector._filter_selected_gpus_in_workers([cached_worker])
    assert len(filtered) == 1
    assert len(filtered[0].status.gpu_devices) == 1
    assert filtered[0].status.gpu_devices[0].index == 0
    # Shared cached worker must retain all 8 GPU devices intact.
    assert len(cached_worker.status.gpu_devices) == 8


@pytest.mark.asyncio
async def test_unscoped_sample_falls_back_on_suboptimal_tier_candidates():
    # All 200 workers report 1 GPU, but only IDs 151..200 fit full offload while
    # IDs 1..150 only fit partial offload (e.g., smaller VRAM).
    fleet = [_make_worker(i, gpu_count=1) for i in range(1, 201)]
    model = Model(
        id=1,
        name="het-model",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/m1",
        backend="llama-box",
        categories=["llm"],
        replicas=1,
        cluster_id=1,
    )

    seen_batches = []

    class _TieredSelector:
        def __init__(self):
            self._messages = []
            self._event_messages = []

        async def select_candidates(self, workers):
            seen_batches.append(len(workers))
            full_match = [w for w in workers if w.id >= 151]
            if full_match:
                return [
                    ModelInstanceScheduleCandidate(
                        worker=full_match[0],
                        gpu_indexes=[0],
                        computed_resource_claim=ComputedResourceClaim(
                            offload_layers=32, total_layers=32
                        ),
                    )
                ]
            # Partial offload fallback tier when only smaller-VRAM workers are sampled.
            return [
                ModelInstanceScheduleCandidate(
                    worker=workers[0],
                    gpu_indexes=[0],
                    computed_resource_claim=ComputedResourceClaim(
                        offload_layers=16, total_layers=32
                    ),
                )
            ]

    messages = []
    with (
        patch.object(
            scheduler,
            "_load_ready_model_file_worker_ids",
            new=AsyncMock(return_value=set()),
        ),
        patch(
            "gpustack.scheduler.port_budget.filter_candidates",
            new=AsyncMock(
                side_effect=lambda _s, _m, _r, cands, *_a, **_kw: (cands, [])
            ),
        ),
    ):
        candidates = await scheduler._select_candidates_for_fleet(
            MagicMock(),
            _TieredSelector(),
            model,
            fleet,
            [],
            False,
            messages,
            allow_overcommit=False,
            placed_bands=[],
            all_workers=fleet,
            role=None,
            topology=None,
            proximity=None,
            exclude_instance_id=None,
            backend_family="llama-box",
            retiring_by_worker=None,
        )
    # Sample of 128 small-VRAM workers yields partial offload, triggering the full
    # 200-worker evaluation that finds the full-offload GPU worker.
    assert seen_batches == [128, 200]
    assert len(candidates) == 1
    assert candidates[0].worker.id == 151
    assert candidates[0].computed_resource_claim.offload_layers == 32

    # Outer fallback: 150 CPU-only workers (first 128 pre-sampled) + 50 GPU workers.
    # CPU-only candidate from the sample must trigger hydrating the remaining workers.
    cpu_initial = [_make_worker(i, gpu_count=0) for i in range(1, 129)]
    gpu_extra = [_make_worker(i, gpu_count=1) for i in range(151, 201)]
    sched = scheduler.Scheduler.__new__(scheduler.Scheduler)
    sched._config = MagicMock()
    mi = SimpleNamespace(id=10, role=None, group_id=None, distributed_servers=None)
    outer_calls = []

    async def _fake_outer_find(_s, _cfg, _m, workers_in, *_a, **_kw):
        outer_calls.append(len(workers_in))
        gpu_ws = [w for w in workers_in if w.status.gpu_devices]
        if gpu_ws:
            return (
                ModelInstanceScheduleCandidate(
                    worker=gpu_ws[0],
                    gpu_indexes=[0],
                    computed_resource_claim=ComputedResourceClaim(
                        offload_layers=32, total_layers=32
                    ),
                ),
                [],
            )
        return (
            ModelInstanceScheduleCandidate(
                worker=workers_in[0],
                gpu_indexes=[],
                computed_resource_claim=ComputedResourceClaim(
                    offload_layers=0, total_layers=32
                ),
            ),
            [],
        )

    with (
        patch.object(scheduler, "find_candidate", side_effect=_fake_outer_find),
        patch.object(
            scheduler, "_validate_placements", new=AsyncMock(return_value=None)
        ),
        patch.object(
            scheduler,
            "_hydrate_workers_by_ids",
            new=AsyncMock(return_value=gpu_extra),
        ),
        patch.object(scheduler, "end_read_transaction", new=AsyncMock()),
    ):
        cand, _ = await sched._find_and_validate_candidate(
            MagicMock(),
            model,
            mi,
            list(cpu_initial),
            [],
            families_by_owner={},
            extra_context={},
            remaining_hydrate_ids=[w.id for w in gpu_extra],
        )
    assert outer_calls == [128, 178]
    assert cand is not None
    assert cand.worker.id == 151
    assert cand.gpu_indexes == [0]


@pytest.mark.asyncio
async def test_find_and_validate_candidate_full_fleet_retry_disables_inner_sampling():
    workers_all = [_make_worker(i, gpu_count=1) for i in range(1, 501)]
    initial = workers_all[:128]
    remaining = workers_all[128:]
    remaining_ids = [w.id for w in remaining]

    model = Model(
        id=1,
        name="retry-model",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/m1",
        backend="vLLM",
        categories=["llm"],
        replicas=1,
        cluster_id=1,
    )
    mi = SimpleNamespace(
        id=10, role=None, group_id=None, distributed_servers=None, worker_id=None
    )

    selector_worker_id_sets = []

    class _StubSelector:
        def __init__(self):
            self._messages = []
            self._event_messages = []

        def get_messages(self):
            return list(self._messages)

        async def select_candidates(self, workers):
            selector_worker_id_sets.append({w.id for w in workers})
            return [
                ModelInstanceScheduleCandidate(
                    worker=w,
                    gpu_indexes=[0],
                    computed_resource_claim=ComputedResourceClaim(),
                )
                for w in workers
            ]

    async def _reject_first_128(_s, _m, _insts, cands_map, _fleet, _families):
        cand = next(iter(cands_map.values()))
        if cand.worker.id <= 128:
            return "placement validation rejected sampled worker"
        return None

    async def _score_prefer_high_id(self, cands):
        for c in cands:
            c.score = float(c.worker.id)
        return cands

    sched = scheduler.Scheduler.__new__(scheduler.Scheduler)
    sched._config = MagicMock()
    sched._config.gateway_mode = None
    sched._config.scheduler_validation = "strict"

    with (
        patch.object(
            scheduler,
            "_hydrate_workers_by_ids",
            new=AsyncMock(return_value=remaining),
        ),
        patch.object(scheduler, "end_read_transaction", new=AsyncMock()),
        patch.object(
            scheduler,
            "load_resource_view",
            new=AsyncMock(return_value=scheduler.ResourceView([])),
        ),
        patch.object(
            scheduler,
            "scheduling_backend_context",
            new=AsyncMock(return_value=({}, {"vLLM": "vLLM"})),
        ),
        patch.object(
            scheduler,
            "placement_worker_filters",
            return_value=[],
        ),
        patch.object(
            scheduler,
            "_placement_models",
            new=AsyncMock(return_value=(model, model, None, [])),
        ),
        patch.object(
            scheduler,
            "omni_whole_card_width",
            new=AsyncMock(return_value=None),
        ),
        patch.object(
            scheduler,
            "build_candidate_selector",
            return_value=_StubSelector(),
        ),
        patch.object(
            scheduler,
            "get_draft_model_source",
            new=AsyncMock(return_value=None),
        ),
        patch.object(
            scheduler,
            "_load_ready_model_file_worker_ids",
            new=AsyncMock(return_value=set()),
        ),
        patch(
            "gpustack.scheduler.port_budget.filter_candidates",
            new=AsyncMock(
                side_effect=lambda _s, _m, _r, cands, *_a, **_kw: (cands, [])
            ),
        ),
        patch.object(
            scheduler.CandidateScoreChain,
            "score",
            new=_score_prefer_high_id,
        ),
        patch.object(
            scheduler,
            "_validate_placements",
            side_effect=_reject_first_128,
        ),
    ):
        cand, msgs = await sched._find_and_validate_candidate(
            MagicMock(),
            model,
            mi,
            list(initial),
            [],
            families_by_owner={},
            extra_context={},
            remaining_hydrate_ids=remaining_ids,
        )

    assert len(selector_worker_id_sets) == 2
    assert selector_worker_id_sets[0] == set(range(1, 129))
    assert selector_worker_id_sets[1] == set(range(1, 501))
    assert cand is not None
    assert cand.worker.id == 500
    assert msgs == []


@pytest.mark.asyncio
async def test_unscoped_sampling_always_includes_ready_main_and_draft_file_workers():
    model = SimpleNamespace(
        id=1,
        placement_strategy=PlacementStrategyEnum.SPREAD,
        model_source_index="hf:org/main",
    )
    draft_source = SimpleNamespace(model_source_index="hf:org/draft")

    async def _fake_ready_worker_ids(_session, source):
        if source is model:
            return {300}
        if source is draft_source:
            return {400}
        return set()

    with (
        patch.object(scheduler, "ready_worker_ids", side_effect=_fake_ready_worker_ids),
        patch.object(
            scheduler,
            "get_draft_model_source",
            new=AsyncMock(return_value=draft_source),
        ),
    ):
        ready_ids = await scheduler._load_ready_model_file_worker_ids(
            MagicMock(), model
        )
    assert ready_ids == {300, 400}

    ids = list(range(1, 501))
    sampled_ids, overflow_ids = scheduler._pre_rank_unscoped_worker_ids(
        model, ids, [], sample_size=128, ready_file_worker_ids=ready_ids
    )
    assert len(sampled_ids) == 128
    assert 300 in sampled_ids and 400 in sampled_ids
    assert 300 not in overflow_ids and 400 not in overflow_ids

    workers = [_make_worker(i, gpu_count=1) for i in range(1, 501)]
    sampled_workers = scheduler._sample_unscoped_workers(
        model, workers, [], sample_size=128, ready_file_worker_ids=ready_ids
    )
    sampled_worker_ids = {w.id for w in sampled_workers}
    assert len(sampled_workers) == 128
    assert 300 in sampled_worker_ids and 400 in sampled_worker_ids

    # When many workers have READY files, cap warm workers at half of sample_size
    # so placement strategy (SPREAD / BINPACK) retains priority over locality.
    # Scenario 1: SPREAD with 200 occupied READY workers scaling to 201 across 500
    # must include idle worker 201 in the sample.
    ready_200 = set(range(1, 201))
    spread_200_instances = [
        SimpleNamespace(
            model_id=1,
            worker_id=wid,
            computed_resource_claim=ComputedResourceClaim(vram={0: 10 * 1024**3}),
            distributed_servers=None,
        )
        for wid in range(1, 201)
    ]
    spread_sampled_ids, spread_overflow = scheduler._pre_rank_unscoped_worker_ids(
        model,
        ids,
        spread_200_instances,
        sample_size=128,
        ready_file_worker_ids=ready_200,
    )
    assert len(spread_sampled_ids) == 128
    assert len(spread_overflow) == 500 - 128
    assert len([wid for wid in spread_sampled_ids if wid in ready_200]) == 64
    assert 201 in spread_sampled_ids

    spread_sampled_workers = scheduler._sample_unscoped_workers(
        model,
        workers,
        spread_200_instances,
        sample_size=128,
        ready_file_worker_ids=ready_200,
    )
    assert len(spread_sampled_workers) == 128
    assert 201 in {w.id for w in spread_sampled_workers}

    # Scenario 2: BINPACK with 200 idle READY workers and 100 busy non-READY
    # workers must include the busiest worker (301) in the sample.
    binpack_model = SimpleNamespace(
        id=2,
        placement_strategy=PlacementStrategyEnum.BINPACK,
        model_source_index="hf:org/main",
    )
    binpack_busy_instances = [
        SimpleNamespace(
            model_id=9,
            worker_id=wid,
            computed_resource_claim=ComputedResourceClaim(
                vram={0: (500 - wid) * 1024**3}
            ),
            distributed_servers=None,
        )
        for wid in range(301, 401)
    ]
    bp_sampled_ids, _ = scheduler._pre_rank_unscoped_worker_ids(
        binpack_model,
        ids,
        binpack_busy_instances,
        sample_size=128,
        ready_file_worker_ids=ready_200,
    )
    assert len(bp_sampled_ids) == 128
    assert len([wid for wid in bp_sampled_ids if wid in ready_200]) == 64
    assert 301 in bp_sampled_ids

    bp_sampled_workers = scheduler._sample_unscoped_workers(
        binpack_model,
        workers,
        binpack_busy_instances,
        sample_size=128,
        ready_file_worker_ids=ready_200,
    )
    assert len(bp_sampled_workers) == 128
    assert 301 in {w.id for w in bp_sampled_workers}


@pytest.mark.asyncio
async def test_unscoped_sample_accepts_fixed_multi_gpu_and_cpu_only_best_tiers():
    fleet = [_make_worker(i, gpu_count=2) for i in range(1, 201)]
    tp2_model = Model(
        id=1,
        name="tp2-model",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/tp2",
        backend="vLLM",
        backend_parameters=["--tensor-parallel-size=2"],
        categories=["llm"],
        replicas=1,
        cluster_id=1,
    )
    seen_tp2 = []

    class _TP2Selector:
        def __init__(self):
            self._messages = []
            self._event_messages = []

        async def select_candidates(self, workers):
            seen_tp2.append(len(workers))
            return [
                ModelInstanceScheduleCandidate(
                    worker=workers[0],
                    gpu_indexes=[0, 1],
                    computed_resource_claim=ComputedResourceClaim(),
                )
            ]

    with (
        patch.object(
            scheduler,
            "_load_ready_model_file_worker_ids",
            new=AsyncMock(return_value=set()),
        ),
        patch(
            "gpustack.scheduler.port_budget.filter_candidates",
            new=AsyncMock(
                side_effect=lambda _s, _m, _r, cands, *_a, **_kw: (cands, [])
            ),
        ),
    ):
        tp2_cands = await scheduler._select_candidates_for_fleet(
            MagicMock(),
            _TP2Selector(),
            tp2_model,
            fleet,
            [],
            False,
            [],
            allow_overcommit=False,
            placed_bands=[],
            all_workers=fleet,
            role=None,
            topology=None,
            proximity=None,
            exclude_instance_id=None,
            backend_family="vLLM",
            retiring_by_worker=None,
        )
    assert seen_tp2 == [128]
    assert len(tp2_cands) == 1
    assert tp2_cands[0].gpu_indexes == [0, 1]

    # CPU-only deployments (either cpu_only=True or GGUF --gpu-layers=0) accept
    # 0-GPU candidates on the initial sample without falling back to the full fleet.
    cpu_model = Model(
        id=2,
        name="cpu-gguf",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/gguf",
        huggingface_filename="m.gguf",
        backend="llama-box",
        backend_parameters=["--gpu-layers=0"],
        categories=["llm"],
        replicas=1,
        cluster_id=1,
    )
    assert (
        scheduler._expected_best_tier_gpu_count(cpu_model, backend_family="llama-box")
        == 0
    )
    assert scheduler._expected_best_tier_gpu_count(tp2_model, cpu_only=True) == 0

    seen_cpu = []

    class _CPUSelector:
        def __init__(self):
            self._messages = []
            self._event_messages = []

        async def select_candidates(self, workers):
            seen_cpu.append(len(workers))
            return [
                ModelInstanceScheduleCandidate(
                    worker=workers[0],
                    gpu_indexes=[],
                    computed_resource_claim=ComputedResourceClaim(
                        offload_layers=0, total_layers=32
                    ),
                )
            ]

    with (
        patch.object(
            scheduler,
            "_load_ready_model_file_worker_ids",
            new=AsyncMock(return_value=set()),
        ),
        patch(
            "gpustack.scheduler.port_budget.filter_candidates",
            new=AsyncMock(
                side_effect=lambda _s, _m, _r, cands, *_a, **_kw: (cands, [])
            ),
        ),
    ):
        cpu_cands = await scheduler._select_candidates_for_fleet(
            MagicMock(),
            _CPUSelector(),
            cpu_model,
            fleet,
            [],
            False,
            [],
            allow_overcommit=False,
            placed_bands=[],
            all_workers=fleet,
            role=None,
            topology=None,
            proximity=None,
            exclude_instance_id=None,
            backend_family="llama-box",
            retiring_by_worker=None,
        )
    assert seen_cpu == [128]
    assert len(cpu_cands) == 1
    assert cpu_cands[0].gpu_indexes == []


@pytest.mark.asyncio
async def test_hydrate_workers_by_ids_skips_cache_write_under_open_snapshot(tmp_path):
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
            await s.commit()

        # Open a snapshot transaction on s1 before s2 enables maintenance on worker 1.
        async with factory() as s1:
            await s1.get(Cluster, 1)
            async with factory() as s2:
                w = await s2.get(Worker, 1)
                w.maintenance = Maintenance(enabled=True, message="draining")
                await s2.commit()
            bump_worker_cache_version(
                SimpleNamespace(data=SimpleNamespace(cluster_id=1))
            )

            hydrated = await scheduler._hydrate_workers_by_ids(s1, [1])
            assert len(hydrated) == 1
            assert (
                hydrated[0].maintenance is None or not hydrated[0].maintenance.enabled
            )
            # Stale row from the open snapshot must not be written into
            # WorkerService.get_by_id cache.
            cached = server_cache.get_cache_by_key_sync(WorkerService.get_by_id, 1)
            assert cached is None
    finally:
        await server_cache.cache.clear()
        await engine.dispose()


@pytest.mark.asyncio
async def test_hydrate_workers_by_ids_preserves_requested_order_with_partial_cache(
    tmp_path,
):
    """Hydrated Workers stay in the caller's ID order when mixing cache hits and DB reads."""
    engine, factory = await _wal_sqlite_engine(tmp_path)
    try:
        await server_cache.cache.clear()
        async with factory() as s:
            s.add(
                Cluster(
                    id=1,
                    name="c1",
                    provider=ClusterProvider.Docker,
                    owner_principal_id=10,
                )
            )
            for wid in (1, 2, 3):
                s.add(_make_worker(wid))
            await s.commit()

        async with factory() as s:
            await scheduler._hydrate_workers_by_ids(s, [2])

        assert (
            server_cache.get_cache_by_key_sync(WorkerService.get_by_id, 2) is not None
        )
        assert server_cache.get_cache_by_key_sync(WorkerService.get_by_id, 1) is None
        assert server_cache.get_cache_by_key_sync(WorkerService.get_by_id, 3) is None

        fetched_chunks = []
        orig_all_by_ids = Worker.all_by_ids

        async def _spy_all_by_ids(session, ids, *args, **kwargs):
            fetched_chunks.append(list(ids))
            return await orig_all_by_ids(session, ids, *args, **kwargs)

        async with factory() as s:
            light_workers = await scheduler._load_light_worker_summaries(s)
            light_by_id = {w.id: w for w in light_workers}
            with patch.object(Worker, "all_by_ids", side_effect=_spy_all_by_ids):
                assert [
                    w.id
                    for w in await scheduler._hydrate_workers_by_ids(
                        s, [1, 2, 3], light_by_id=light_by_id
                    )
                ] == [1, 2, 3]
            assert fetched_chunks == [[1, 3]]
            assert [
                w.id
                for w in await scheduler._hydrate_workers_by_ids(
                    s, [3, 1, 2], light_by_id=light_by_id
                )
            ] == [3, 1, 2]

        # Duplicate requested IDs must not make unknown IDs tie with later IDs.
        unordered = [
            SimpleNamespace(id=99),
            SimpleNamespace(id=20),
            SimpleNamespace(id=10),
        ]
        assert [
            w.id for w in scheduler._order_workers_by_ids(unordered, [10, 10, 20])
        ] == [10, 20, 99]
    finally:
        await server_cache.cache.clear()
        await engine.dispose()


@pytest.mark.asyncio
async def test_ready_worker_fallback_when_overflow_has_better_strategy_rank():
    # Scenario 1 (SPREAD 1->2): 150 idle 24GB workers (1..150) + 50 80GB workers
    # (151..200). Worker 151 holds replica 1 and READY files; model needs 70GB so
    # only workers >= 151 fit. Both outer and inner sampling must fall back to the
    # full fleet and expose idle worker 152 instead of colocating on 151.
    spread_model = Model(
        id=1,
        name="spread-70g",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/m70",
        backend="vLLM",
        categories=["llm"],
        replicas=2,
        cluster_id=1,
        placement_strategy=PlacementStrategyEnum.SPREAD,
    )
    existing_spread = [
        SimpleNamespace(
            id=100,
            model_id=1,
            worker_id=151,
            computed_resource_claim=ComputedResourceClaim(vram={0: 70 * 1024**3}),
            distributed_servers=None,
        )
    ]
    fleet_spread = [_make_worker(i, gpu_count=1) for i in range(1, 201)]
    sampled_ids, overflow_ids = scheduler._pre_rank_unscoped_worker_ids(
        spread_model,
        [w.id for w in fleet_spread],
        existing_spread,
        sample_size=128,
        ready_file_worker_ids={151},
    )
    assert 151 in sampled_ids and 152 in overflow_ids

    # Outer path fallback check.
    by_id = {w.id: w for w in fleet_spread}
    sched = scheduler.Scheduler.__new__(scheduler.Scheduler)
    sched._config = MagicMock()
    mi = SimpleNamespace(id=101, role=None, group_id=None, distributed_servers=None)
    outer_seen = []

    async def _fake_spread_find(_s, _cfg, _m, workers_in, *_a, **_kw):
        outer_seen.append(len(workers_in))
        fit = [w for w in workers_in if w.id >= 151]
        # Prefer idle worker 152 over occupied worker 151 when both are present.
        chosen = next((w for w in fit if w.id != 151), fit[0])
        return (
            ModelInstanceScheduleCandidate(
                worker=chosen,
                gpu_indexes=[0],
                computed_resource_claim=ComputedResourceClaim(),
            ),
            [],
        )

    with (
        patch.object(scheduler, "find_candidate", side_effect=_fake_spread_find),
        patch.object(
            scheduler, "_validate_placements", new=AsyncMock(return_value=None)
        ),
        patch.object(
            scheduler,
            "_hydrate_workers_by_ids",
            new=AsyncMock(return_value=[by_id[i] for i in overflow_ids]),
        ),
        patch.object(scheduler, "end_read_transaction", new=AsyncMock()),
    ):
        cand, _ = await sched._find_and_validate_candidate(
            MagicMock(),
            spread_model,
            mi,
            [by_id[i] for i in sampled_ids],
            existing_spread,
            families_by_owner={},
            extra_context={},
            remaining_hydrate_ids=overflow_ids,
        )
    assert outer_seen == [128, 200]
    assert cand is not None
    assert cand.worker.id == 152

    # Inner path fallback check.
    inner_spread_batches = []

    class _LargeVramSelector:
        def __init__(self):
            self._messages = []
            self._event_messages = []

        async def select_candidates(self, workers):
            inner_spread_batches.append(len(workers))
            return [
                ModelInstanceScheduleCandidate(
                    worker=w,
                    gpu_indexes=[0],
                    computed_resource_claim=ComputedResourceClaim(),
                )
                for w in workers
                if w.id >= 151
            ]

    with (
        patch.object(
            scheduler,
            "_load_ready_model_file_worker_ids",
            new=AsyncMock(return_value={151}),
        ),
        patch(
            "gpustack.scheduler.port_budget.filter_candidates",
            new=AsyncMock(
                side_effect=lambda _s, _m, _r, cands, *_a, **_kw: (cands, [])
            ),
        ),
    ):
        inner_cands = await scheduler._select_candidates_for_fleet(
            MagicMock(),
            _LargeVramSelector(),
            spread_model,
            fleet_spread,
            existing_spread,
            False,
            [],
            allow_overcommit=False,
            placed_bands=[],
            all_workers=fleet_spread,
            role=None,
            topology=None,
            proximity=None,
            exclude_instance_id=None,
            backend_family="vLLM",
            retiring_by_worker=None,
        )
    assert inner_spread_batches == [128, 200]
    assert 152 in {c.worker.id for c in inner_cands}

    # Scenario 2 (BINPACK): 130 full workers (1..130) + 1 half-full worker (250) +
    # 1 idle READY worker (300). Only 250 and 300 have free room; sample contains
    # 300 + 127 full workers. Both outer and inner paths must fall back and include
    # half-full worker 250 instead of settling for idle READY worker 300.
    binpack_model = Model(
        id=2,
        name="bp-model",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/bp",
        backend="vLLM",
        categories=["llm"],
        replicas=1,
        cluster_id=1,
        placement_strategy=PlacementStrategyEnum.BINPACK,
    )
    bp_workers = (
        [_make_worker(i, gpu_count=1) for i in range(1, 131)]
        + [_make_worker(250, gpu_count=1)]
        + [_make_worker(300, gpu_count=1)]
    )
    bp_instances = [
        SimpleNamespace(
            id=i,
            model_id=9,
            worker_id=i,
            computed_resource_claim=ComputedResourceClaim(vram={0: 44 * 1024**3}),
            distributed_servers=None,
        )
        for i in range(1, 131)
    ] + [
        SimpleNamespace(
            id=250,
            model_id=9,
            worker_id=250,
            computed_resource_claim=ComputedResourceClaim(vram={0: 20 * 1024**3}),
            distributed_servers=None,
        )
    ]
    bp_sampled_ids, bp_overflow_ids = scheduler._pre_rank_unscoped_worker_ids(
        binpack_model,
        [w.id for w in bp_workers],
        bp_instances,
        sample_size=128,
        ready_file_worker_ids={300},
    )
    assert 300 in bp_sampled_ids and 250 in bp_overflow_ids

    bp_by_id = {w.id: w for w in bp_workers}
    bp_outer_seen = []

    async def _fake_bp_find(_s, _cfg, _m, workers_in, *_a, **_kw):
        bp_outer_seen.append(len(workers_in))
        fit = [w for w in workers_in if w.id in (250, 300)]
        chosen = next((w for w in fit if w.id == 250), fit[0])
        return (
            ModelInstanceScheduleCandidate(
                worker=chosen,
                gpu_indexes=[0],
                computed_resource_claim=ComputedResourceClaim(),
            ),
            [],
        )

    with (
        patch.object(scheduler, "find_candidate", side_effect=_fake_bp_find),
        patch.object(
            scheduler, "_validate_placements", new=AsyncMock(return_value=None)
        ),
        patch.object(
            scheduler,
            "_hydrate_workers_by_ids",
            new=AsyncMock(return_value=[bp_by_id[i] for i in bp_overflow_ids]),
        ),
        patch.object(scheduler, "end_read_transaction", new=AsyncMock()),
    ):
        bp_cand, _ = await sched._find_and_validate_candidate(
            MagicMock(),
            binpack_model,
            mi,
            [bp_by_id[i] for i in bp_sampled_ids],
            bp_instances,
            families_by_owner={},
            extra_context={},
            remaining_hydrate_ids=bp_overflow_ids,
        )
    assert bp_outer_seen == [128, 132]
    assert bp_cand is not None
    assert bp_cand.worker.id == 250

    bp_inner_batches = []

    class _BinpackSelector:
        def __init__(self):
            self._messages = []
            self._event_messages = []

        async def select_candidates(self, workers):
            bp_inner_batches.append(len(workers))
            return [
                ModelInstanceScheduleCandidate(
                    worker=w,
                    gpu_indexes=[0],
                    computed_resource_claim=ComputedResourceClaim(),
                )
                for w in workers
                if w.id in (250, 300)
            ]

    with (
        patch.object(
            scheduler,
            "_load_ready_model_file_worker_ids",
            new=AsyncMock(return_value={300}),
        ),
        patch(
            "gpustack.scheduler.port_budget.filter_candidates",
            new=AsyncMock(
                side_effect=lambda _s, _m, _r, cands, *_a, **_kw: (cands, [])
            ),
        ),
    ):
        bp_inner_cands = await scheduler._select_candidates_for_fleet(
            MagicMock(),
            _BinpackSelector(),
            binpack_model,
            bp_workers,
            bp_instances,
            False,
            [],
            allow_overcommit=False,
            placed_bands=[],
            all_workers=bp_workers,
            role=None,
            topology=None,
            proximity=None,
            exclude_instance_id=None,
            backend_family="vLLM",
            retiring_by_worker=None,
        )
    assert bp_inner_batches == [128, 132]
    assert 250 in {c.worker.id for c in bp_inner_cands}

    # Idle READY worker with higher worker ID (200) must NOT trigger fallback
    # against idle overflow workers (128..199) because worker ID is not compared.
    assert scheduler._sample_candidates_acceptable(
        spread_model,
        [],
        [
            ModelInstanceScheduleCandidate(
                worker=_make_worker(200, gpu_count=1),
                gpu_indexes=[0],
                computed_resource_claim=ComputedResourceClaim(),
            )
        ],
        list(range(128, 200)),
        expected_gpu_count=1,
    )
