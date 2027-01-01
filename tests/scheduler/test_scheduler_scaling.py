"""Regression tests for scheduler and scorer scaling optimizations."""

from contextlib import asynccontextmanager
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import SQLModel
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.policies.resource_view import ResourceView
from gpustack.policies.scorers.placement_scorer import PlacementScorer
from gpustack.policies.scorers.status_scorer import StatusScorer
from gpustack.scheduler.group_schedule import _eligible_port_probe_workers
from gpustack.scheduler.scheduler import (
    _load_scheduling_workers,
    _needs_remote_worker_evaluation,
    clear_light_worker_summary_cache,
)
from gpustack.schemas.clusters import Cluster, ClusterProvider, ClusterStateEnum
from gpustack.schemas.models import (
    ComputedResourceClaim,
    DistributedServers,
    GPUSelector,
    Model,
    ModelInstance,
    ModelInstanceStateEnum,
    ModelInstanceSubordinateWorker,
    PlacementStrategyEnum,
    RoleSpec,
    SourceEnum,
)
from gpustack.schemas.principals import Principal, PrincipalType
from gpustack.schemas.workers import (
    CPUInfo,
    GPUCoreInfo,
    GPUDeviceStatus,
    MemoryInfo,
    SystemReserved,
    Worker,
    WorkerStateEnum,
    WorkerStatus,
)


@pytest.fixture(autouse=True)
def _reset_light_worker_summary_cache():
    # Cache entries are keyed by engine id(), which Python may reuse once an earlier
    # test's engine is freed, and rows added with session.add() do not invalidate them.
    clear_light_worker_summary_cache()
    yield
    clear_light_worker_summary_cache()


def _gpu_status() -> WorkerStatus:
    return WorkerStatus(
        cpu=CPUInfo(total=16, utilization_rate=10.0),
        memory=MemoryInfo(total=64 * 1024**3, used=8 * 1024**3, utilization_rate=12.5),
        gpu_devices=[
            GPUDeviceStatus(
                vendor="NVIDIA",
                type="cuda",
                index=0,
                name="H100",
                core=GPUCoreInfo(total=132, utilization_rate=5.0),
                memory=MemoryInfo(
                    is_unified_memory=False,
                    total=80 * 1024**3,
                    used=0,
                    utilization_rate=0.0,
                ),
            )
        ],
    )


def test_needs_remote_worker_evaluation_skips_non_local_and_server_local(tmp_path):
    existing_dir = tmp_path / "model"
    existing_dir.mkdir()

    hf_model = Model(
        name="hf",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/repo",
        replicas=1,
    )
    assert not _needs_remote_worker_evaluation(hf_model)

    # An empty server directory lacks config.json and model_index.json -> must fall back.
    incomplete_dir_model = Model(
        name="incomplete-dir",
        source=SourceEnum.LOCAL_PATH,
        local_path=str(existing_dir),
        replicas=1,
    )
    assert _needs_remote_worker_evaluation(incomplete_dir_model)

    (existing_dir / "config.json").write_text("{}")

    # Classified LLM with config.json present on server skips worker lookup.
    complete_llm = Model(
        name="local-llm",
        source=SourceEnum.LOCAL_PATH,
        local_path=str(existing_dir),
        categories=["llm"],
        replicas=1,
    )
    assert not _needs_remote_worker_evaluation(complete_llm)

    # Unclassified directory without model_index.json still loads workers for Diffusers fallback.
    unclassified_dir = Model(
        name="maybe-diffusers",
        source=SourceEnum.LOCAL_PATH,
        local_path=str(existing_dir),
        replicas=1,
    )
    assert _needs_remote_worker_evaluation(unclassified_dir)

    (existing_dir / "model_index.json").write_text("{}")
    assert not _needs_remote_worker_evaluation(unclassified_dir)

    worker_only = Model(
        name="local-on-worker",
        source=SourceEnum.LOCAL_PATH,
        local_path=str(tmp_path / "missing"),
        replicas=1,
    )
    assert _needs_remote_worker_evaluation(worker_only)


@pytest.mark.asyncio
async def test_load_scheduling_workers_defers_non_matching_and_hydrates_candidates():
    """Two-phase worker loading scopes to the cluster, hydrates ``Worker.status``
    only for READY selector-matching candidates (plus cohort workers), and reports
    metadata filter diagnostics when zero candidates match."""
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)

    try:
        async with AsyncSession(engine, expire_on_commit=False) as session:
            org = Principal(name="org", kind=PrincipalType.ORG)
            session.add(org)
            await session.commit()
            await session.refresh(org)

            c1 = Cluster(
                name="c1",
                provider=ClusterProvider.Docker,
                state=ClusterStateEnum.READY,
                owner_principal_id=org.id,
            )
            c2 = Cluster(
                name="c2",
                provider=ClusterProvider.Docker,
                state=ClusterStateEnum.READY,
                owner_principal_id=org.id,
            )
            session.add_all([c1, c2])
            await session.commit()
            await session.refresh(c1)
            await session.refresh(c2)

            workers = [
                Worker(
                    name="w-match",
                    hostname="h1",
                    worker_uuid="u-1",
                    ip="10.0.0.1",
                    ifname="eth0",
                    port=10150,
                    cluster_id=c1.id,
                    owner_principal_id=org.id,
                    state=WorkerStateEnum.READY,
                    labels={"rack": "rack-01"},
                    status=_gpu_status(),
                ),
                Worker(
                    name="w-other-rack",
                    hostname="h2",
                    worker_uuid="u-2",
                    ip="10.0.0.2",
                    ifname="eth0",
                    port=10150,
                    cluster_id=c1.id,
                    owner_principal_id=org.id,
                    state=WorkerStateEnum.READY,
                    labels={"rack": "rack-02"},
                    status=_gpu_status(),
                ),
                Worker(
                    name="w-not-ready",
                    hostname="h3",
                    worker_uuid="u-3",
                    ip="10.0.0.3",
                    ifname="eth0",
                    port=10150,
                    cluster_id=c1.id,
                    owner_principal_id=org.id,
                    state=WorkerStateEnum.NOT_READY,
                    labels={"rack": "rack-01"},
                    status=_gpu_status(),
                ),
                Worker(
                    name="w-deleted",
                    hostname="h4",
                    worker_uuid="u-4",
                    ip="10.0.0.4",
                    ifname="eth0",
                    port=10150,
                    cluster_id=c1.id,
                    owner_principal_id=org.id,
                    state=WorkerStateEnum.READY,
                    labels={"rack": "rack-01"},
                    deleted_at=datetime.now(timezone.utc),
                    status=_gpu_status(),
                ),
                Worker(
                    name="w-other-cluster",
                    hostname="h5",
                    worker_uuid="u-5",
                    ip="10.0.0.5",
                    ifname="eth0",
                    port=10150,
                    cluster_id=c2.id,
                    owner_principal_id=org.id,
                    state=WorkerStateEnum.READY,
                    labels={"rack": "rack-01"},
                    status=_gpu_status(),
                ),
            ]
            session.add_all(workers)
            await session.commit()

        async with AsyncSession(engine, expire_on_commit=False) as session:
            model = Model(
                id=1,
                name="scoped",
                source=SourceEnum.HUGGING_FACE,
                huggingface_repo_id="org/m",
                cluster_id=c1.id,
                backend="vLLM",
                worker_selector={"rack": "rack-01"},
                replicas=1,
            )
            instance = ModelInstance(
                id=10,
                name="scoped-1",
                model_id=1,
                model_name="scoped",
                cluster_id=c1.id,
                state=ModelInstanceStateEnum.ANALYZING,
            )

            loaded = await _load_scheduling_workers(
                session, model, instance, [instance]
            )
            assert loaded.state_message == ""
            assert loaded.prefilter_messages == []
            assert [w.name for w in loaded.workers] == ["w-match"]
            assert loaded.metadata_workers is not None
            assert len(loaded.metadata_workers) == 3
            # Full status must be hydrated on the returned worker without lazy loading.
            assert loaded.workers[0].status is not None
            assert len(loaded.workers[0].status.gpu_devices) == 1

        # Zero matching workers must skip Worker.all_by_ids and still return diagnostics,
        # even when the model already has an existing replica on another worker.
        async with AsyncSession(engine, expire_on_commit=False) as session:
            unmatched_model = Model(
                id=2,
                name="unmatched",
                source=SourceEnum.HUGGING_FACE,
                huggingface_repo_id="org/m",
                cluster_id=c1.id,
                backend="vLLM",
                worker_selector={"rack": "rack-99"},
                replicas=2,
            )
            existing_replica = ModelInstance(
                id=10,
                name="unmatched-0",
                source=SourceEnum.HUGGING_FACE,
                model_id=2,
                model_name="unmatched",
                cluster_id=c1.id,
                worker_id=workers[0].id,
                state=ModelInstanceStateEnum.RUNNING,
            )
            instance = ModelInstance(
                id=11,
                name="unmatched-1",
                source=SourceEnum.HUGGING_FACE,
                model_id=2,
                model_name="unmatched",
                cluster_id=c1.id,
                state=ModelInstanceStateEnum.ANALYZING,
            )
            with patch.object(Worker, "all_by_ids", AsyncMock()) as hydrate_mock:
                loaded = await _load_scheduling_workers(
                    session,
                    unmatched_model,
                    instance,
                    [existing_replica, instance],
                )
            hydrate_mock.assert_not_awaited()
            assert loaded.workers == []
            assert loaded.state_message == ""
            assert any("label selector" in m for m in loaded.prefilter_messages)
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_must_gather_topology_preserves_layers_from_non_matching_workers():
    """Topology resolution must include non-matching/non-READY cluster workers so
    a MustGather tier present elsewhere in the cluster is not silently dropped."""
    from gpustack.scheduler.group_schedule import schedule_group
    from gpustack.schemas.clusters import GatherStrategyEnum
    from gpustack.schemas.models import DisaggregationSpec, GatherSpec

    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)

    try:
        async with AsyncSession(engine, expire_on_commit=False) as session:
            org = Principal(name="org", kind=PrincipalType.ORG)
            session.add(org)
            await session.commit()
            await session.refresh(org)

            cluster = Cluster(
                name="c-topo",
                provider=ClusterProvider.Docker,
                state=ClusterStateEnum.READY,
                owner_principal_id=org.id,
            )
            session.add(cluster)
            await session.commit()
            await session.refresh(cluster)

            # w1 and w2 match the selector but have NO rack label; w3 does NOT match
            # the selector and carries a rack fact in status.topology_facts.
            w3_status = _gpu_status()
            w3_status.topology_facts = {"topology.gpustack.ai/rack": "rack-a"}
            session.add_all(
                [
                    Worker(
                        name="w1",
                        hostname="h1",
                        worker_uuid="u-1",
                        ip="10.0.0.1",
                        ifname="eth0",
                        port=10150,
                        cluster_id=cluster.id,
                        owner_principal_id=org.id,
                        state=WorkerStateEnum.READY,
                        labels={"pool": "target"},
                        status=_gpu_status(),
                    ),
                    Worker(
                        name="w2",
                        hostname="h2",
                        worker_uuid="u-2",
                        ip="10.0.0.2",
                        ifname="eth0",
                        port=10150,
                        cluster_id=cluster.id,
                        owner_principal_id=org.id,
                        state=WorkerStateEnum.READY,
                        labels={"pool": "target"},
                        status=_gpu_status(),
                    ),
                    Worker(
                        name="w3-other",
                        hostname="h3",
                        worker_uuid="u-3",
                        ip="10.0.0.3",
                        ifname="eth0",
                        port=10150,
                        cluster_id=cluster.id,
                        owner_principal_id=org.id,
                        state=WorkerStateEnum.READY,
                        labels={"pool": "other"},
                        status=w3_status,
                    ),
                ]
            )
            await session.commit()

        async with AsyncSession(engine, expire_on_commit=False) as session:
            model = Model(
                id=1,
                name="pd-must-gather",
                source=SourceEnum.HUGGING_FACE,
                huggingface_repo_id="org/pd",
                cluster_id=cluster.id,
                backend="vLLM",
                worker_selector={"pool": "target"},
                gather=GatherSpec(
                    layer="builtin-000003", strategy=GatherStrategyEnum.MUST_GATHER
                ),
                disaggregation=DisaggregationSpec(mode="vllm-nixl"),
                roles=[
                    RoleSpec(name="prefill", replicas=1),
                    RoleSpec(name="decode", replicas=1),
                ],
                replicas=1,
            )
            mi_p = ModelInstance(
                id=1,
                name="pd-p",
                source=SourceEnum.HUGGING_FACE,
                model_id=1,
                model_name="pd-must-gather",
                cluster_id=cluster.id,
                role="prefill",
                group_id="g1",
                state=ModelInstanceStateEnum.ANALYZING,
            )
            mi_d = ModelInstance(
                id=2,
                name="pd-d",
                source=SourceEnum.HUGGING_FACE,
                model_id=1,
                model_name="pd-must-gather",
                cluster_id=cluster.id,
                role="decode",
                group_id="g1",
                state=ModelInstanceStateEnum.ANALYZING,
            )

            loaded = await _load_scheduling_workers(session, model, mi_p, [mi_p, mi_d])
            assert sorted(w.name for w in loaded.workers) == ["w1", "w2"]
            assert loaded.topology_workers is not None
            assert len(loaded.topology_workers) == 3

            # Capture the TopologyView built inside schedule_group: rack (builtin-000003)
            # must be present when built from topology_workers so MustGather refuses
            # placing unclassified w1+w2 together, whereas filtered workers drop it.
            from gpustack.topology.view import build_view

            filtered_view = build_view(None, loaded.workers)
            assert "builtin-000003" not in filtered_view.tiers()
            view = build_view(None, loaded.topology_workers)
            assert "builtin-000003" in view.tiers()

            # Simulate capacity where each worker fits at most 1 role (forces cross-host):
            # MustGather(rack) must refuse since w1 and w2 are unclassified on rack.
            class OneSlotPerWorkerCapacity:
                async def sizing(self, role, worker_ids):
                    return {
                        wid: (1 if wid in {w.id for w in loaded.workers} else 0)
                        for wid in worker_ids
                    }

                async def __call__(self, role, worker_ids, already_placed):
                    used = {p.worker_id for p in already_placed}
                    return {
                        wid: (
                            1
                            if wid in {w.id for w in loaded.workers} and wid not in used
                            else 0
                        )
                        for wid in worker_ids
                    }

                async def commit(self, role, worker_ids, already_placed):
                    return [SimpleNamespace(worker_id=wid) for wid in worker_ids]

                def notes_for(self, role):
                    return []

            with (
                patch(
                    "gpustack.scheduler.group_schedule.worker_port_snapshots",
                    AsyncMock(return_value={}),
                ),
                patch(
                    "gpustack.scheduler.group_schedule.GroupCapacity",
                    return_value=OneSlotPerWorkerCapacity(),
                ),
            ):
                placement, messages = await schedule_group(
                    session,
                    SimpleNamespace(),
                    model,
                    loaded.workers,
                    [mi_p, mi_d],
                    [mi_p, mi_d],
                    topology_workers=loaded.topology_workers,
                )
            assert placement is None
            assert messages
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_load_topology_workers_strict_raises_and_non_strict_warns(caplog):
    """MustGather topology loading must fail closed on DB query errors instead of
    dropping discovered topology_facts, while non-strict callers degrade with a warning.
    """
    from gpustack.scheduler.scheduler import _load_topology_workers

    light_workers = [
        SimpleNamespace(id=1, name="w1", cluster_id=1, labels={"pool": "target"}),
        SimpleNamespace(
            id=2,
            name="w2",
            cluster_id=1,
            labels={"pool": "other", "topology.gpustack.ai/zone": "z1"},
        ),
    ]
    hydrated_by_id = {1: light_workers[0]}
    failing_session = SimpleNamespace(
        exec=AsyncMock(side_effect=RuntimeError("db err"))
    )

    with pytest.raises(RuntimeError, match="db err"):
        await _load_topology_workers(
            failing_session, light_workers, hydrated_by_id, strict=True
        )

    with caplog.at_level("WARNING", logger="gpustack.scheduler.scheduler"):
        result = await _load_topology_workers(
            failing_session, light_workers, hydrated_by_id, strict=False
        )
    assert len(result) == 2
    assert result[1].labels == {"pool": "other", "topology.gpustack.ai/zone": "z1"}
    assert "Falling back to worker labels for cluster topology view" in caplog.text


@pytest.mark.asyncio
async def test_find_candidate_metadata_workers_preserve_not_ready_diagnostics(config):
    """When NOT_READY workers are pre-filtered out before status hydration,
    find_candidate still reports full-cluster READY/GPU diagnostics."""
    from gpustack.scheduler.scheduler import find_candidate

    w_ready = Worker(
        id=1,
        name="w1",
        hostname="h1",
        worker_uuid="u-1",
        ip="10.0.0.1",
        ifname="eth0",
        port=10150,
        cluster_id=1,
        state=WorkerStateEnum.READY,
        labels={"os": "linux"},
        status=_gpu_status(),
    )
    w_offline = Worker(
        id=2,
        name="w2",
        hostname="h2",
        worker_uuid="u-2",
        ip="10.0.0.2",
        ifname="eth0",
        port=10150,
        cluster_id=1,
        state=WorkerStateEnum.NOT_READY,
        labels={"os": "linux"},
        status=_gpu_status(),
    )
    model = Model(
        id=1,
        name="m-gpu",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/m",
        cluster_id=1,
        backend="vLLM",
        gpu_selector=GPUSelector(gpu_ids=["w1:cuda:0", "w2:cuda:0"]),
        replicas=1,
    )

    with (
        patch(
            "gpustack.scheduler.scheduler.load_resource_view",
            AsyncMock(return_value=ResourceView([])),
        ),
        patch(
            "gpustack.scheduler.scheduler.BackendFrameworkFilter.filter",
            AsyncMock(return_value=([], ["no runner"])),
        ),
    ):
        candidate, messages = await find_candidate(
            SimpleNamespace(),
            config,
            model,
            [w_ready],
            [],
            metadata_workers=[w_ready, w_offline],
            backend_families={},
            families_by_owner={},
            release_read_tx=False,
        )

    assert candidate is None
    joined = "\n".join(messages)
    assert "Missing workers: w2" not in joined
    assert "Matched 2 workers by gpu selector." in joined
    assert "Matched 1/2 workers by READY status." in joined


def test_eligible_port_probe_workers_narrows_to_ready_matching_roles():
    model = Model(
        name="pd",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/pd",
        worker_selector={"rack": "rack-02"},
        roles=[
            RoleSpec(name="prefill", worker_selector={"rack": "rack-02"}),
            RoleSpec(
                name="decode",
                gpu_selector=GPUSelector(gpu_ids=["w-decode:cuda:0"]),
            ),
        ],
    )
    workers = [
        SimpleNamespace(
            id=1,
            name="w-prefill",
            state=WorkerStateEnum.READY,
            labels={"rack": "rack-02"},
        ),
        SimpleNamespace(
            id=2,
            name="w-decode",
            state=WorkerStateEnum.READY,
            labels={"rack": "rack-02"},
        ),
        SimpleNamespace(
            id=3,
            name="w-offline",
            state=WorkerStateEnum.NOT_READY,
            labels={"rack": "rack-02"},
        ),
        SimpleNamespace(
            id=4,
            name="w-other-rack",
            state=WorkerStateEnum.READY,
            labels={"rack": "rack-01"},
        ),
    ]
    eligible = _eligible_port_probe_workers(model, workers)
    assert [w.name for w in eligible] == ["w-prefill", "w-decode"]


@pytest.mark.asyncio
async def test_status_and_placement_scorers_fetch_only_referenced_worker_ids():
    model = Model(
        id=1,
        name="m",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/m",
        placement_strategy=PlacementStrategyEnum.BINPACK,
    )
    inst = ModelInstance(
        id=10,
        name="m-1",
        model_id=1,
        model_name="m",
        worker_id=5,
        gpu_indexes=[0],
        computed_resource_claim=ComputedResourceClaim(ram=1024, vram={0: 1024}),
        state=ModelInstanceStateEnum.RUNNING,
        distributed_servers=DistributedServers(
            subordinate_workers=[
                ModelInstanceSubordinateWorker(
                    worker_id=8,
                    gpu_indexes=[0],
                    computed_resource_claim=ComputedResourceClaim(
                        ram=1024, vram={0: 1024}
                    ),
                )
            ]
        ),
    )
    w5 = SimpleNamespace(
        id=5,
        name="w5",
        state=WorkerStateEnum.READY,
        status=_gpu_status(),
        system_reserved=SystemReserved(),
    )
    w8 = SimpleNamespace(
        id=8,
        name="w8",
        state=WorkerStateEnum.READY,
        status=_gpu_status(),
        system_reserved=SystemReserved(),
    )

    @asynccontextmanager
    async def session_ctx():
        yield SimpleNamespace()

    status_fetch = AsyncMock(return_value=[w5])
    with (
        patch(
            "gpustack.policies.scorers.status_scorer.async_session",
            session_ctx,
        ),
        patch(
            "gpustack.policies.scorers.status_scorer.Worker.all_by_ids",
            status_fetch,
        ),
    ):
        scores = await StatusScorer(model).score_instances([inst])
    assert len(scores) == 1
    assert scores[0].score == 100.0
    assert status_fetch.await_args.args[1] == [5]

    # Unassigned instances must not open a session or query workers at all.
    unassigned = ModelInstance(
        id=11,
        name="m-2",
        model_id=1,
        model_name="m",
        worker_id=None,
        state=ModelInstanceStateEnum.PENDING,
    )
    status_fetch.reset_mock()
    with patch(
        "gpustack.policies.scorers.status_scorer.Worker.all_by_ids", status_fetch
    ):
        scores = await StatusScorer(model).score_instances([unassigned])
    assert scores[0].score == 0
    status_fetch.assert_not_awaited()

    placement_fetch = AsyncMock(return_value=[w5, w8])
    with (
        patch(
            "gpustack.policies.scorers.placement_scorer.async_session",
            session_ctx,
        ),
        patch(
            "gpustack.policies.scorers.placement_scorer.Worker.all_by_ids",
            placement_fetch,
        ),
    ):
        scorer = PlacementScorer(model, [inst], resource_view=ResourceView([inst]))
        await scorer.score_instances([inst])
    placement_fetch.assert_awaited_once()
    assert placement_fetch.await_args.args[1] == [5, 8]
