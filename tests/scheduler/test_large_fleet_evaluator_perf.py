"""Regression tests for large-fleet model evaluation hashing, worker loading,
allocation keys, environment/catalog helpers, and cache-instance queries."""

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy import event as sa_event
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.orm import sessionmaker
from sqlmodel import SQLModel, select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.scheduler import evaluator, group_schedule, scheduler
from gpustack.schemas.clusters import Cluster, ClusterProvider
from gpustack.schemas.model_sets import ModelSpec
from gpustack.schemas.models import (
    ComputedResourceClaim,
    RoleSpec,
    SourceEnum,
)
from gpustack.schemas.workers import (
    CPUInfo,
    GPUCoreInfo,
    GPUDeviceConfig,
    GPUDeviceStatus,
    GPUMaintenance,
    KernelInfo,
    MemoryInfo,
    Worker,
    WorkerStateEnum,
    WorkerStatus,
)
from gpustack.server import cache as server_cache
from gpustack.server.worker_status_buffer import _carry_forward_eval_digests
from gpustack.utils.gpu_config import gpu_slot_key


@pytest.fixture(autouse=True)
def _reset_eval_caches():
    scheduler.clear_light_worker_summary_cache()
    evaluator.evaluate_cache.clear()
    yield
    scheduler.clear_light_worker_summary_cache()
    evaluator.evaluate_cache.clear()


def _make_worker(
    worker_id: int,
    *,
    cluster_id: int = 1,
    state: WorkerStateEnum = WorkerStateEnum.READY,
    deleted_at: datetime | None = None,
    gpu_count: int = 2,
    vendor: str = "nvidia",
    cc: str = "8.9",
    arch_family: str | None = None,
    power: float = 350.0,
    power_used: float = 120.0,
    temperature: float = 45.0,
    unified_memory: bool = False,
    gpu_device_configs: dict | None = None,
) -> Worker:
    gpus = [
        GPUDeviceStatus(
            index=i,
            device_index=i,
            device_chip_index=0,
            name="NVIDIA L40S",
            vendor=vendor,
            type="cuda",
            compute_capability=cc,
            arch_family=arch_family,
            power=power,
            power_used=power_used,
            temperature=temperature,
            core=GPUCoreInfo(total=100, utilization_rate=10.0),
            memory=MemoryInfo(
                total=46 * 1024**3,
                used=2 * 1024**3,
                utilization_rate=4.3,
                is_unified_memory=unified_memory,
            ),
        )
        for i in range(gpu_count)
    ]
    return Worker(
        id=worker_id,
        name=f"w-{worker_id:04d}",
        hostname=f"h-{worker_id:04d}",
        ip="10.0.0.2",
        port=10150,
        ifname="eth0",
        token=f"tok-{worker_id:04d}",
        worker_uuid=f"uuid-{worker_id:04d}",
        cluster_id=cluster_id,
        state=state,
        deleted_at=deleted_at,
        labels={"rack": f"r-{worker_id % 4}"},
        gpu_device_configs=gpu_device_configs,
        status=WorkerStatus(
            cpu=CPUInfo(total=64, utilization_rate=5.0),
            memory=MemoryInfo(
                total=256 * 1024**3,
                used=16 * 1024**3,
                utilization_rate=6.25,
                is_unified_memory=unified_memory,
            ),
            kernel=KernelInfo(
                name="Linux",
                release="6.8.0",
                version="#1",
                architecture="x86_64",
            ),
            gpu_devices=gpus,
        ),
    )


async def _wal_sqlite_engine(tmp_path):
    db_file = tmp_path / "eval_perf.db"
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


def test_worker_eval_digest_ignores_telemetry_and_memoizes_immutable_copies():
    w1 = _make_worker(1, power=350.0, power_used=100.0, temperature=40.0)
    w2 = _make_worker(1, power=350.0, power_used=275.0, temperature=78.0)
    w2.status.cpu.utilization_rate = 91.0
    w2.status.memory.used = 200 * 1024**3
    w2.status.memory.utilization_rate = 78.1
    w2.status.gpu_devices[0].core.utilization_rate = 99.0
    w2.status.gpu_devices[0].memory.used = 40 * 1024**3
    w2.status.gpu_devices[0].memory.utilization_rate = 87.0

    # Live telemetry churn (including power_used) must produce the exact same digest.
    assert evaluator._worker_eval_digest(
        w1, has_router=False
    ) == evaluator._worker_eval_digest(w2, has_router=False)
    assert evaluator._worker_eval_digest(
        w1, has_router=True
    ) == evaluator._worker_eval_digest(w2, has_router=True)

    # Static hardware / config changes must invalidate the digest.
    w_power_cap = _make_worker(1, power=300.0, power_used=100.0)
    assert evaluator._worker_eval_digest(
        w1, has_router=False
    ) != evaluator._worker_eval_digest(w_power_cap, has_router=False)

    # Non-immutable workers must not cache stale digests across mutations.
    d_before = evaluator._worker_eval_digest(w1, has_router=False)
    w1.labels = {"rack": "changed"}
    assert evaluator._worker_eval_digest(w1, has_router=False) != d_before

    # Immutable cached workers memoize separately for router vs non-router and
    # carry forward across telemetry-only flushes via _carry_forward_eval_digests.
    cached_prev = _make_worker(1, power_used=100.0, temperature=40.0)
    cached_prev.__dict__["_eval_cache_immutable"] = True
    d_no_router = evaluator._worker_eval_digest(cached_prev, has_router=False)
    d_router = evaluator._worker_eval_digest(cached_prev, has_router=True)
    assert cached_prev.__dict__["_eval_key_digest"] == d_no_router
    assert cached_prev.__dict__["_eval_key_digest_router"] == d_router

    cached_next = _make_worker(1, power_used=240.0, temperature=65.0)
    cached_next.__dict__["_eval_cache_immutable"] = True
    _carry_forward_eval_digests(cached_prev, cached_next)
    assert cached_next.__dict__.get("_eval_key_digest") == d_no_router
    assert cached_next.__dict__.get("_eval_key_digest_router") == d_router

    # Changing a non-volatile field prevents carry-forward.
    cached_changed = _make_worker(1, cc="9.0")
    cached_changed.__dict__["_eval_cache_immutable"] = True
    _carry_forward_eval_digests(cached_prev, cached_changed)
    assert "_eval_key_digest" not in cached_changed.__dict__
    assert evaluator._worker_eval_digest(cached_changed, has_router=False) != (
        d_no_router
    )


@pytest.mark.asyncio
async def test_load_evaluation_workers_filters_states_tenants_and_sorts_by_id(
    tmp_path,
):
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
            s.add(
                Cluster(
                    id=2,
                    name="c2",
                    provider=ClusterProvider.Docker,
                    owner_principal_id=20,
                )
            )
            s.add(_make_worker(5, cluster_id=1, state=WorkerStateEnum.READY))
            s.add(_make_worker(2, cluster_id=1, state=WorkerStateEnum.NOT_READY))
            s.add(_make_worker(3, cluster_id=1, state=WorkerStateEnum.ERROR))
            s.add(_make_worker(4, cluster_id=1, state=WorkerStateEnum.PROVISIONING))
            s.add(
                _make_worker(
                    6,
                    cluster_id=1,
                    state=WorkerStateEnum.READY,
                    deleted_at=datetime.now(timezone.utc),
                )
            )
            s.add(_make_worker(1, cluster_id=2, state=WorkerStateEnum.READY))
            await s.commit()

        # Pre-populate cache with worker 5 so hydration mixes cache hit (5) and
        # DB miss (2); output must still be deterministically sorted by worker.id.
        async with factory() as s:
            await scheduler._hydrate_workers_by_ids(s, [5])

        async with factory() as s:
            visible = select(Cluster.id).where(Cluster.owner_principal_id == 10)
            workers = await evaluator._load_evaluation_workers(
                s,
                fields={"deleted_at": None},
                extra_conditions=[
                    ~(
                        Worker.state.in_(
                            [
                                WorkerStateEnum.PROVISIONING,
                                WorkerStateEnum.DELETING,
                                WorkerStateEnum.ERROR,
                            ]
                        )
                    ),
                    Worker.cluster_id.in_(visible),
                ],
                worker_conditions=None,
                visible_clusters=visible,
            )
            assert [w.id for w in workers] == [2, 5]

            # Custom worker_conditions path applies SQL filters directly.
            scoped = await evaluator._load_evaluation_workers(
                s,
                fields={"deleted_at": None},
                extra_conditions=[
                    ~(
                        Worker.state.in_(
                            [
                                WorkerStateEnum.PROVISIONING,
                                WorkerStateEnum.DELETING,
                                WorkerStateEnum.ERROR,
                            ]
                        )
                    ),
                    Worker.id == 5,
                ],
                worker_conditions=[Worker.id == 5],
                visible_clusters=None,
            )
            assert [w.id for w in scoped] == [5]
    finally:
        await server_cache.cache.clear()
        await engine.dispose()


def test_model_allocations_key_omits_idle_workers_and_tracks_active_claims():
    workers = [
        _make_worker(1, unified_memory=False),
        _make_worker(2, unified_memory=True),
        _make_worker(3, unified_memory=False),
    ]
    assert evaluator._model_allocations_key(workers, [], include_cpu=True) == {}

    mi = SimpleNamespace(
        id=10,
        name="m-1",
        owner_principal_id=7,
        worker_id=2,
        gpu_type="cuda",
        gpu_indexes=[0],
        computed_resource_claim=ComputedResourceClaim(
            ram=4 * 1024**3,
            vram={0: 12 * 1024**3},
            cpu_millicores=2000,
        ),
        distributed_servers=None,
    )
    key = evaluator._model_allocations_key(workers, [mi], include_cpu=True)
    assert set(key.keys()) == {2}
    assert key[2]["ram"] == 4 * 1024**3
    assert key[2]["vram"] == {"cuda:0": 12 * 1024**3}
    assert key[2]["unified_vram"] == 12 * 1024**3
    assert key[2]["cpu_millicores"] == 2000


@pytest.mark.asyncio
async def test_evaluate_model_with_cache_skips_key_when_uncacheable_and_offloads_large(
    config,
):
    model = ModelSpec(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/m1",
        backend="vLLM",
        categories=["llm"],
        cluster_id=1,
    )
    workers = [_make_worker(i) for i in range(1, 106)]
    stub_result = evaluator.ModelEvaluationResult()

    with (
        patch.object(
            evaluator.scheduler,
            "resolve_scheduling_backend_families",
            new=AsyncMock(return_value={}),
        ),
        patch.object(
            evaluator.scheduler,
            "scheduling_backend_context",
            new=AsyncMock(return_value=({}, {"vLLM": "vLLM"})),
        ),
        patch.object(
            evaluator,
            "_visible_cache_services",
            new=AsyncMock(return_value={}),
        ),
        patch.object(
            evaluator,
            "cache_instances_in",
            new=AsyncMock(return_value=[]),
        ),
        patch.object(
            evaluator,
            "evaluation_defaults_revision",
            new=AsyncMock(return_value="rev-1"),
        ),
        patch.object(
            evaluator,
            "set_default_spec",
            new=AsyncMock(return_value=False),
        ),
        patch.object(
            evaluator,
            "evaluate_model",
            new=AsyncMock(return_value=stub_result),
        ),
    ):
        # Uncacheable placement preview must not call make_hashable_key at all.
        with patch.object(
            evaluator,
            "make_hashable_key",
            side_effect=AssertionError("must skip hashing when uncacheable"),
        ):
            res = await evaluator.evaluate_model_with_cache(
                config,
                MagicMock(),
                model,
                workers,
                [],
                cluster_id=1,
                include_placement=True,
            )
            assert res is stub_result

        # Large cacheable fleet (> 100 workers) offloads make_hashable_key via to_thread.
        with patch.object(
            evaluator.asyncio,
            "to_thread",
            new=AsyncMock(return_value="hashed-key"),
        ) as mock_to_thread:
            res = await evaluator.evaluate_model_with_cache(
                config,
                MagicMock(),
                model,
                workers,
                [],
                cluster_id=1,
                include_placement=False,
            )
            assert res is stub_result
            mock_to_thread.assert_awaited_once()
            assert mock_to_thread.call_args.args[0] is evaluator.make_hashable_key


@pytest.mark.asyncio
async def test_evaluate_environment_skips_schedulable_filter_for_vllm_and_batches_roles():
    workers = [_make_worker(i) for i in range(1, 21)]
    vllm_model = ModelSpec(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/m1",
        backend="vLLM",
        categories=["llm"],
        cluster_id=1,
    )
    with patch.object(
        evaluator,
        "_schedulable_environment_workers",
        side_effect=AssertionError("vLLM should not run schedulable env filter"),
    ):
        ok, msgs = await evaluator.evaluate_environment(
            vllm_model, workers, backend_families={"vLLM": "vLLM"}
        )
        assert ok is True
        assert msgs == []

    # Multi-role SGLang model batches GPUSchedulabilityFilter once per GPU role
    # rather than once per worker.
    pd_sglang = ModelSpec(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/m1",
        backend="SGLang",
        categories=["llm"],
        cluster_id=1,
        roles=[
            RoleSpec(name="prefill", replicas=1),
            RoleSpec(name="decode", replicas=1),
        ],
    )
    call_sizes = []
    orig_filter = evaluator.GPUSchedulabilityFilter.filter

    async def _recording_filter(self, ws):
        call_sizes.append(len(ws))
        return await orig_filter(self, ws)

    with patch.object(
        evaluator.GPUSchedulabilityFilter, "filter", new=_recording_filter
    ):
        result = await evaluator._schedulable_environment_workers(pd_sglang, workers)
        assert len(result) == 20
        assert call_sizes == [20, 20]


def test_catalog_candidate_gpus_deduplicates_and_excludes_maintenance():
    workers = [
        _make_worker(i, gpu_count=4, vendor="nvidia", cc="8.9") for i in range(1, 51)
    ]
    # Add a worker whose distinct GPU (Hopper 9.0) is in maintenance: must be skipped.
    maint_worker = _make_worker(
        51,
        gpu_count=1,
        vendor="nvidia",
        cc="9.0",
        gpu_device_configs={
            gpu_slot_key("cuda", 0): GPUDeviceConfig(
                maintenance=GPUMaintenance(enabled=True, message="bad gpu")
            )
        },
    )
    # Add a worker with a healthy Hopper 9.0 GPU: must appear once.
    hopper_worker = _make_worker(52, gpu_count=2, vendor="nvidia", cc="9.0")
    model = ModelSpec(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/m1",
        backend="vLLM",
        categories=["llm"],
        cluster_id=1,
    )

    gpus_without_healthy_hopper = evaluator._catalog_candidate_gpus(
        model, [*workers, maint_worker]
    )
    assert [(g.vendor, g.compute_capability) for g in gpus_without_healthy_hopper] == [
        ("nvidia", "8.9")
    ]

    gpus_with_hopper = evaluator._catalog_candidate_gpus(
        model, [*workers, maint_worker, hopper_worker]
    )
    assert [(g.vendor, g.compute_capability) for g in gpus_with_hopper] == [
        ("nvidia", "8.9"),
        ("nvidia", "9.0"),
    ]


@pytest.mark.asyncio
async def test_cache_instances_in_avoids_large_in_clause():
    rows = [
        SimpleNamespace(id=1, worker_id=10, cluster_id=1),
        SimpleNamespace(id=2, worker_id=999, cluster_id=1),
    ]
    worker_ids = list(range(1, 601))
    with (
        patch(
            "gpustack.schemas.cache_services.CacheServiceInstance.all_by_field",
            new=AsyncMock(return_value=rows),
        ) as mock_by_field,
        patch(
            "gpustack.schemas.cache_services.CacheServiceInstance.all_by_fields",
            side_effect=AssertionError("should not build >500 IN clause"),
        ),
    ):
        matched = await group_schedule.cache_instances_in(
            MagicMock(), cluster_id=1, worker_ids=worker_ids
        )
        mock_by_field.assert_awaited_once()
        assert [r.id for r in matched] == [1]
