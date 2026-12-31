"""Unit tests for cluster live load aggregation and sorting."""

from types import SimpleNamespace

import pytest

from gpustack.schemas.clusters import Cluster, ClusterLoadSummary, ClusterPublic
from gpustack.schemas.workers import WorkerStateEnum
from gpustack.server.cluster_load import compute_cluster_load_summary


def _make_worker(
    worker_id: int,
    state: WorkerStateEnum = WorkerStateEnum.READY,
    *,
    cpu_rate=None,
    ram_used=None,
    ram_total=None,
    ram_rate=None,
    gpus=None,
    deleted_at=None,
):
    gpu_devices = []
    for index, gpu in enumerate(gpus or []):
        gpu_devices.append(
            SimpleNamespace(
                index=gpu.get("index", index),
                uuid=gpu.get("uuid", ""),
                core=SimpleNamespace(utilization_rate=gpu.get("util")),
                memory=SimpleNamespace(
                    used=gpu.get("vram_used"),
                    total=gpu.get("vram_total"),
                    utilization_rate=gpu.get("vram_rate"),
                ),
            )
        )
    return SimpleNamespace(
        id=worker_id,
        state=state,
        deleted_at=deleted_at,
        status=SimpleNamespace(
            cpu=SimpleNamespace(utilization_rate=cpu_rate),
            memory=SimpleNamespace(
                used=ram_used,
                total=ram_total,
                utilization_rate=ram_rate,
            ),
            gpu_devices=gpu_devices,
        ),
    )


def _make_instance(worker_id: int, vram_by_gpu: dict, subordinates=None):
    return SimpleNamespace(
        deleted_at=None,
        worker_id=worker_id,
        gpu_indexes=list(vram_by_gpu.keys()),
        gpu_type=None,
        role=None,
        computed_resource_claim=SimpleNamespace(
            ram=0,
            cpu_millicores=0,
            vram=vram_by_gpu,
        ),
        distributed_servers=(
            SimpleNamespace(
                subordinate_workers=[
                    SimpleNamespace(
                        worker_id=sub_id,
                        gpu_type=None,
                        computed_resource_claim=SimpleNamespace(ram=0, vram=sub_vram),
                    )
                    for sub_id, sub_vram in subordinates
                ]
            )
            if subordinates
            else None
        ),
    )


def test_compute_cluster_load_only_includes_ready_workers():
    gib = 1024**3
    w1 = _make_worker(
        1,
        WorkerStateEnum.READY,
        cpu_rate=20.0,
        ram_used=40 * gib,
        ram_total=100 * gib,
        gpus=[
            {"index": 0, "util": 30.0, "vram_used": 20 * gib, "vram_total": 80 * gib},
            {"index": 1, "util": 90.0, "vram_used": 72 * gib, "vram_total": 80 * gib},
        ],
    )
    w2 = _make_worker(
        2,
        WorkerStateEnum.READY,
        cpu_rate=80.0,
        ram_used=80 * gib,
        ram_total=100 * gib,
        gpus=[
            {"index": 0, "util": 60.0, "vram_used": 40 * gib, "vram_total": 80 * gib},
        ],
    )
    # Offline and maintenance workers must be excluded from live load.
    w_offline = _make_worker(
        3,
        WorkerStateEnum.NOT_READY,
        cpu_rate=99.0,
        ram_used=99 * gib,
        ram_total=100 * gib,
        gpus=[
            {"index": 0, "util": 100.0, "vram_used": 80 * gib, "vram_total": 80 * gib}
        ],
    )
    w_maint = _make_worker(
        4,
        WorkerStateEnum.MAINTENANCE,
        cpu_rate=99.0,
        ram_used=99 * gib,
        ram_total=100 * gib,
        gpus=[
            {"index": 0, "util": 100.0, "vram_used": 80 * gib, "vram_total": 80 * gib}
        ],
    )
    instances = [
        _make_instance(
            1,
            {0: 30 * gib, 1: 60 * gib},
            subordinates=[(2, {0: 50 * gib}), (3, {0: 80 * gib})],
        )
    ]

    summary = compute_cluster_load_summary([w1, w2, w_offline, w_maint], instances)

    assert summary.ready_workers == 2
    assert summary.online_gpus == 3
    assert summary.gpu_utilization == 60.0
    assert summary.gpu_utilization_max == 90.0
    # Per-GPU VRAM rates: 25%, 90%, 50% -> avg 55.0%, max 90.0%
    assert summary.vram_utilization == 55.0
    assert summary.vram_utilization_max == 90.0
    assert summary.vram_used == 132 * gib
    assert summary.vram_total == 240 * gib
    # Allocated excludes offline worker 3: 30 + 60 + 50 = 140 GiB / 240 GiB = 58.3%
    assert summary.vram_allocated == 140 * gib
    assert summary.vram_allocation_rate == 58.3
    assert summary.cpu_utilization == 50.0
    assert summary.cpu_utilization_max == 80.0
    assert summary.ram_utilization == 60.0
    assert summary.ram_utilization_max == 80.0
    assert summary.ram_used == 120 * gib
    assert summary.ram_total == 200 * gib


def test_compute_cluster_load_cpu_only_and_empty():
    gib = 1024**3
    cpu_worker = _make_worker(
        10,
        WorkerStateEnum.READY,
        cpu_rate=42.5,
        ram_used=16 * gib,
        ram_total=64 * gib,
        gpus=[],
    )
    cpu_summary = compute_cluster_load_summary([cpu_worker])
    assert cpu_summary.ready_workers == 1
    assert cpu_summary.online_gpus == 0
    assert cpu_summary.gpu_utilization is None
    assert cpu_summary.vram_utilization is None
    assert cpu_summary.vram_allocated is None
    assert cpu_summary.vram_total is None
    assert cpu_summary.cpu_utilization == 42.5
    assert cpu_summary.ram_utilization == 25.0

    empty_summary = compute_cluster_load_summary([])
    assert empty_summary.ready_workers == 0
    assert empty_summary.online_gpus == 0
    assert empty_summary.cpu_utilization is None
    assert empty_summary.gpu_utilization is None


def test_cluster_public_serializes_load_summary():
    from datetime import datetime, timezone

    now = datetime.now(timezone.utc)
    c1 = Cluster(
        id=1,
        name="a",
        workers=2,
        ready_workers=2,
        gpus=4,
        models=1,
        created_at=now,
        updated_at=now,
    )
    c1._load = ClusterLoadSummary(
        ready_workers=2,
        online_gpus=4,
        gpu_utilization=20.0,
        gpu_utilization_max=45.0,
        vram_utilization=50.0,
        vram_utilization_max=70.0,
    )
    pub = ClusterPublic.model_validate(c1)
    assert pub.load is not None
    assert pub.load.gpu_utilization == 20.0
    assert pub.load.gpu_utilization_max == 45.0
    assert pub.load.vram_utilization == 50.0


def test_cluster_public_preserves_counts_on_orm_hydrated_instance():
    from datetime import datetime, timezone

    now = datetime.now(timezone.utc)
    c = Cluster(
        id=1,
        name="orm-cluster",
        created_at=now,
        updated_at=now,
    )
    # Simulate SQLAlchemy ORM hydration where __pydantic_private__ is None before
    # _load is assigned.
    object.__setattr__(c, "__pydantic_private__", None)
    w1 = _make_worker(
        1,
        WorkerStateEnum.READY,
        gpus=[{"index": 0, "util": 50.0, "vram_used": 10, "vram_total": 20}],
    )
    w2 = _make_worker(2, WorkerStateEnum.NOT_READY, gpus=[])
    c.__dict__["cluster_workers"] = [w1, w2]
    c.__dict__["cluster_models"] = [SimpleNamespace(id=1)]

    # Before _load is assigned, load must safely return None (not ModelPrivateAttr).
    assert c.load is None
    assert c.workers == 2
    assert c.ready_workers == 1
    assert c.gpus == 1
    assert c.models == 1

    # After _load is assigned, __pydantic_private__ contains only _load; counts must
    # still resolve.
    c._load = compute_cluster_load_summary([w1, w2])
    pub = ClusterPublic.model_validate(c)
    assert pub.workers == 2
    assert pub.ready_workers == 1
    assert pub.gpus == 1
    assert pub.models == 1
    assert pub.load is not None
    assert pub.load.ready_workers == 1
    assert pub.load.online_gpus == 1
    assert pub.load.gpu_utilization == 50.0


def test_compute_cluster_load_excludes_mig_from_gpu_core_utilization():
    gib = 1024**3
    w_mixed = _make_worker(
        1,
        WorkerStateEnum.READY,
        gpus=[
            {
                "index": 0,
                "uuid": "GPU-phys-0",
                "util": 80.0,
                "vram_used": 40 * gib,
                "vram_total": 80 * gib,
            },
            {
                "index": 1,
                "uuid": "MIG-part-1",
                "util": 0.0,
                "vram_used": 10 * gib,
                "vram_total": 20 * gib,
            },
            {
                "index": 2,
                "uuid": "MIG-part-2",
                "util": 0.0,
                "vram_used": 10 * gib,
                "vram_total": 20 * gib,
            },
        ],
    )
    mixed = compute_cluster_load_summary([w_mixed])
    assert mixed.online_gpus == 3
    assert mixed.gpu_utilization == 80.0
    assert mixed.gpu_utilization_max == 80.0
    assert mixed.vram_used == 60 * gib
    assert mixed.vram_total == 120 * gib
    assert mixed.vram_utilization == 50.0

    w_mig_only = _make_worker(
        2,
        WorkerStateEnum.READY,
        gpus=[
            {
                "index": 0,
                "uuid": "MIG-only-0",
                "util": 0.0,
                "vram_used": 10 * gib,
                "vram_total": 20 * gib,
            }
        ],
    )
    mig_only = compute_cluster_load_summary([w_mig_only])
    assert mig_only.online_gpus == 1
    assert mig_only.gpu_utilization is None
    assert mig_only.gpu_utilization_max is None
    assert mig_only.vram_utilization == 50.0


def test_sort_clusters_by_load_places_nulls_last_and_supports_multi_key():
    from gpustack.routes.clusters import _sort_clusters

    c_high = SimpleNamespace(
        name="high",
        load=ClusterLoadSummary(gpu_utilization=80.0, vram_utilization=40.0),
    )
    c_mid_b = SimpleNamespace(
        name="mid-b",
        load=ClusterLoadSummary(gpu_utilization=50.0, vram_utilization=70.0),
    )
    c_mid_a = SimpleNamespace(
        name="mid-a",
        load=ClusterLoadSummary(gpu_utilization=50.0, vram_utilization=20.0),
    )
    c_null_metric = SimpleNamespace(
        name="cpu-only",
        load=ClusterLoadSummary(gpu_utilization=None, vram_utilization=None),
    )
    c_no_load = SimpleNamespace(name="no-load", load=None)

    items = [c_null_metric, c_mid_b, c_high, c_no_load, c_mid_a]

    asc = _sort_clusters(items, [("load.gpu_utilization", "asc")])
    assert [c.name for c in asc[:3]] == ["mid-b", "mid-a", "high"]
    assert set(c.name for c in asc[3:]) == {"cpu-only", "no-load"}

    desc = _sort_clusters(items, [("load.gpu_utilization", "desc")])
    assert [c.name for c in desc[:3]] == ["high", "mid-b", "mid-a"]
    assert set(c.name for c in desc[3:]) == {"cpu-only", "no-load"}

    # Multi-key: primary gpu_utilization desc, secondary vram_utilization asc.
    multi = _sort_clusters(
        items,
        [("load.gpu_utilization", "desc"), ("load.vram_utilization", "asc")],
    )
    assert [c.name for c in multi[:3]] == ["high", "mid-a", "mid-b"]
    assert set(c.name for c in multi[3:]) == {"cpu-only", "no-load"}


@pytest.mark.asyncio
async def test_populate_clusters_load_uses_load_only_and_computes_allocation():
    from datetime import datetime, timezone
    from unittest.mock import AsyncMock

    from sqlalchemy.dialects import postgresql

    from gpustack.schemas.models import (
        ComputedResourceClaim,
        DistributedServers,
        ModelInstance,
        ModelInstanceSubordinateWorker,
    )
    from gpustack.server.cluster_load import populate_clusters_load

    gib = 1024**3
    now = datetime.now(timezone.utc)

    # Cluster 1: READY GPU workers -> triggers single load_only ModelInstance query.
    gpu_cluster = Cluster(id=1, name="gpu-cluster", created_at=now, updated_at=now)
    gpu_cluster.__dict__["cluster_workers"] = [
        _make_worker(
            10,
            WorkerStateEnum.READY,
            gpus=[
                {
                    "index": 0,
                    "util": 60.0,
                    "vram_used": 40 * gib,
                    "vram_total": 80 * gib,
                }
            ],
        ),
        _make_worker(
            11,
            WorkerStateEnum.READY,
            gpus=[
                {
                    "index": 0,
                    "util": 40.0,
                    "vram_used": 20 * gib,
                    "vram_total": 80 * gib,
                }
            ],
        ),
    ]
    # Cluster 2: CPU-only READY worker -> excluded from ModelInstance query.
    cpu_cluster = Cluster(id=2, name="cpu-cluster", created_at=now, updated_at=now)
    cpu_cluster.__dict__["cluster_workers"] = [
        _make_worker(20, WorkerStateEnum.READY, cpu_rate=30.0, gpus=[])
    ]

    mi = ModelInstance(
        id=100,
        name="llama-inst",
        model_id=1,
        model_name="llama",
        cluster_id=1,
        worker_id=10,
        gpu_indexes=[0],
        computed_resource_claim=ComputedResourceClaim(
            ram=0, cpu_millicores=0, vram={0: 48 * gib}
        ),
        distributed_servers=DistributedServers(
            subordinate_workers=[
                ModelInstanceSubordinateWorker(
                    worker_id=11,
                    computed_resource_claim=ComputedResourceClaim(
                        ram=0, vram={0: 32 * gib}
                    ),
                )
            ]
        ),
    )

    captured_sql = []

    async def fake_exec(statement):
        compiled = str(
            statement.compile(
                dialect=postgresql.dialect(),
                compile_kwargs={"literal_binds": True},
            )
        )
        captured_sql.append(compiled)
        return SimpleNamespace(all=lambda: [mi])

    session = SimpleNamespace(exec=AsyncMock(side_effect=fake_exec))
    await populate_clusters_load(session, [gpu_cluster, cpu_cluster])

    assert session.exec.await_count == 1
    sql = captured_sql[0]
    assert "computed_resource_claim" in sql
    assert "distributed_servers" in sql
    # Heavy ModelInstance fields outside load_only must not be selected.
    assert "state_message" not in sql
    assert "resolved_path" not in sql

    assert gpu_cluster.load is not None
    assert gpu_cluster.load.online_gpus == 2
    assert gpu_cluster.load.vram_total == 160 * gib
    assert gpu_cluster.load.vram_allocated == 80 * gib
    assert gpu_cluster.load.vram_allocation_rate == 50.0

    assert cpu_cluster.load is not None
    assert cpu_cluster.load.cpu_utilization == 30.0
    assert cpu_cluster.load.vram_allocated is None

    # When no cluster has READY GPU workers, session.exec must not be called.
    idle_session = SimpleNamespace(exec=AsyncMock())
    await populate_clusters_load(idle_session, [cpu_cluster])
    idle_session.exec.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("asleep, allocated_gib", [(False, 50), (True, 4)])
async def test_populate_clusters_summary_and_load_matches_orm_path(
    asleep, allocated_gib
):
    """Raw projection populates exact counts and live load without hydrating
    ``cluster_workers`` or ``cluster_models`` relationships."""
    from datetime import datetime, timezone

    from sqlalchemy.ext.asyncio import create_async_engine
    from sqlmodel import SQLModel
    from sqlmodel.ext.asyncio.session import AsyncSession

    from gpustack.schemas.autoscaling import (
        ModelInstanceSleepStatus,
        SleepPhaseEnum,
        SleepReasonEnum,
    )
    from gpustack.schemas.clusters import ClusterProvider, ClusterStateEnum
    from gpustack.schemas.models import (
        ComputedResourceClaim,
        Model,
        ModelInstance,
        ModelInstanceStateEnum,
        SourceEnum,
    )
    from gpustack.schemas.principals import Principal, PrincipalType
    from gpustack.schemas.workers import (
        CPUInfo,
        GPUCoreInfo,
        GPUDeviceStatus,
        MemoryInfo,
        Worker,
        WorkerStatus,
    )
    from gpustack.server.cluster_load import populate_clusters_summary_and_load

    gib = 1024**3
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)

    try:
        async with AsyncSession(engine, expire_on_commit=False) as session:
            org = Principal(name="org", kind=PrincipalType.ORG)
            session.add(org)
            await session.commit()
            await session.refresh(org)

            c_gpu = Cluster(
                name="gpu-c",
                provider=ClusterProvider.Docker,
                state=ClusterStateEnum.READY,
                owner_principal_id=org.id,
            )
            c_cpu = Cluster(
                name="cpu-c",
                provider=ClusterProvider.Docker,
                state=ClusterStateEnum.READY,
                owner_principal_id=org.id,
            )
            session.add_all([c_gpu, c_cpu])
            await session.commit()
            await session.refresh(c_gpu)
            await session.refresh(c_cpu)

            w1 = Worker(
                name="w1",
                hostname="h1",
                worker_uuid="u-1",
                ip="10.0.0.1",
                ifname="eth0",
                port=10150,
                cluster_id=c_gpu.id,
                owner_principal_id=org.id,
                state=WorkerStateEnum.READY,
                status=WorkerStatus(
                    cpu=CPUInfo(total=16, utilization_rate=30.0),
                    memory=MemoryInfo(
                        total=100 * gib, used=50 * gib, utilization_rate=50.0
                    ),
                    gpu_devices=[
                        GPUDeviceStatus(
                            vendor="NVIDIA",
                            type="cuda",
                            index=0,
                            name="H100",
                            uuid="GPU-0",
                            core=GPUCoreInfo(total=132, utilization_rate=80.0),
                            memory=MemoryInfo(
                                is_unified_memory=False,
                                total=80 * gib,
                                used=40 * gib,
                                utilization_rate=50.0,
                            ),
                        ),
                        GPUDeviceStatus(
                            vendor="NVIDIA",
                            type="cuda",
                            index=1,
                            name="H100-MIG",
                            uuid="MIG-part-1",
                            core=GPUCoreInfo(total=16, utilization_rate=0.0),
                            memory=MemoryInfo(
                                is_unified_memory=False,
                                total=20 * gib,
                                used=10 * gib,
                                utilization_rate=50.0,
                            ),
                        ),
                    ],
                ),
            )
            w2 = Worker(
                name="w2-offline",
                hostname="h2",
                worker_uuid="u-2",
                ip="10.0.0.2",
                ifname="eth0",
                port=10150,
                cluster_id=c_gpu.id,
                owner_principal_id=org.id,
                state=WorkerStateEnum.NOT_READY,
                status=WorkerStatus(
                    cpu=CPUInfo(total=16, utilization_rate=99.0),
                    memory=MemoryInfo(
                        total=100 * gib, used=99 * gib, utilization_rate=99.0
                    ),
                    gpu_devices=[
                        GPUDeviceStatus(
                            vendor="NVIDIA",
                            type="cuda",
                            index=0,
                            name="H100",
                            uuid="GPU-off",
                            core=GPUCoreInfo(total=132, utilization_rate=100.0),
                            memory=MemoryInfo(
                                is_unified_memory=False,
                                total=80 * gib,
                                used=80 * gib,
                                utilization_rate=100.0,
                            ),
                        )
                    ],
                ),
            )
            w3 = Worker(
                name="w3-cpu",
                hostname="h3",
                worker_uuid="u-3",
                ip="10.0.0.3",
                ifname="eth0",
                port=10150,
                cluster_id=c_cpu.id,
                owner_principal_id=org.id,
                state=WorkerStateEnum.READY,
                status=WorkerStatus(
                    cpu=CPUInfo(total=8, utilization_rate=25.0),
                    memory=MemoryInfo(
                        total=64 * gib, used=16 * gib, utilization_rate=25.0
                    ),
                    gpu_devices=[],
                ),
            )
            w4_deleted = Worker(
                name="w4-del",
                hostname="h4",
                worker_uuid="u-4",
                ip="10.0.0.4",
                ifname="eth0",
                port=10150,
                cluster_id=c_cpu.id,
                owner_principal_id=org.id,
                state=WorkerStateEnum.READY,
                deleted_at=datetime.now(timezone.utc),
                status=WorkerStatus(
                    cpu=CPUInfo(total=8, utilization_rate=99.0),
                    memory=MemoryInfo(
                        total=64 * gib, used=64 * gib, utilization_rate=100.0
                    ),
                    gpu_devices=[],
                ),
            )
            session.add_all([w1, w2, w3, w4_deleted])
            model = Model(
                name="m1",
                source=SourceEnum.HUGGING_FACE,
                huggingface_repo_id="org/m1",
                cluster_id=c_gpu.id,
                owner_principal_id=org.id,
                replicas=1,
            )
            session.add(model)
            await session.commit()
            await session.refresh(w1)
            await session.refresh(model)

            sleep_status = (
                ModelInstanceSleepStatus(
                    phase=SleepPhaseEnum.ASLEEP,
                    reason=SleepReasonEnum.POOL,
                    residual_vram_bytes=allocated_gib * gib,
                )
                if asleep
                else None
            )
            session.add(
                ModelInstance(
                    name="mi1",
                    state=(
                        ModelInstanceStateEnum.SLEEPING
                        if asleep
                        else ModelInstanceStateEnum.RUNNING
                    ),
                    sleep_status=sleep_status,
                    source=SourceEnum.HUGGING_FACE,
                    model_id=model.id,
                    model_name=model.name,
                    cluster_id=c_gpu.id,
                    owner_principal_id=org.id,
                    worker_id=w1.id,
                    gpu_indexes=[0],
                    computed_resource_claim=ComputedResourceClaim(
                        ram=0, cpu_millicores=0, vram={0: 50 * gib}
                    ),
                )
            )
            await session.commit()

        # Re-read clusters without eager relationship loading.
        async with AsyncSession(engine, expire_on_commit=False) as session:
            clusters = await Cluster.all_by_fields(session, fields={"deleted_at": None})
            await populate_clusters_summary_and_load(session, clusters)
            by_name = {c.name: c for c in clusters}

            gpu_c = by_name["gpu-c"]
            cpu_c = by_name["cpu-c"]

            # Relationships were never hydrated (noload leaves empty lists).
            assert gpu_c.cluster_workers == []
            assert gpu_c.cluster_models == []

            assert gpu_c.workers == 2
            assert gpu_c.ready_workers == 1
            assert gpu_c.gpus == 3
            assert gpu_c.models == 1
            assert gpu_c.load is not None
            assert gpu_c.load.ready_workers == 1
            assert gpu_c.load.online_gpus == 2
            assert gpu_c.load.gpu_utilization == 80.0
            assert gpu_c.load.vram_utilization == 50.0
            assert gpu_c.load.vram_total == 100 * gib
            assert gpu_c.load.vram_allocated == allocated_gib * gib
            assert gpu_c.load.vram_allocation_rate == float(allocated_gib)

            assert cpu_c.workers == 2
            assert cpu_c.ready_workers == 2
            assert cpu_c.gpus == 0
            assert cpu_c.models == 0
            assert cpu_c.load is not None
            assert cpu_c.load.ready_workers == 1
            assert cpu_c.load.cpu_utilization == 25.0
            assert cpu_c.load.vram_allocated is None
    finally:
        await engine.dispose()
