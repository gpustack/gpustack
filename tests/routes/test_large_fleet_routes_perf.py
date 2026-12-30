"""Regression tests for large-fleet GPU devices, backend inventory, cluster
topology, and recipe evaluation paths."""

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from sqlalchemy import event as sa_event
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.orm import sessionmaker
from sqlmodel import SQLModel
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.tenant import TenantContext
from gpustack.routes import cluster_topology, gpu_devices, inference_backend
from gpustack.schemas.clusters import Cluster, ClusterProvider
from gpustack.schemas.gpu_devices import GPUDeviceListParams
from gpustack.schemas.principals import OrgRole, PrincipalType
from gpustack.schemas.recipes import (
    RecipeHardware,
    RecipeOrigin,
    RecipeVariant,
)
from gpustack.schemas.workers import (
    CPUInfo,
    GPUCoreInfo,
    GPUDeviceConfig,
    GPUDeviceStatus,
    MemoryInfo,
    Worker,
    WorkerStateEnum,
    WorkerStatus,
)
from gpustack.server import cluster_load, recipes as recipe_service
from gpustack.topology.tree import TopologyLayerSpec, build_topology


def _make_worker(
    worker_id: int,
    *,
    cluster_id: int = 1,
    owner_principal_id: int | None = 10,
    state: WorkerStateEnum = WorkerStateEnum.READY,
    deleted_at: datetime | None = None,
    labels: dict | None = None,
    gpu_name: str = "NVIDIA H100 80GB HBM3",
    gpu_type: str = "cuda",
    vendor: str = "nvidia",
    mem_total: int = 80 * 1024**3,
    mem_util: float = 25.0,
    gpu_configs: dict | None = None,
    gpu_count: int = 2,
) -> Worker:
    gpus = [
        GPUDeviceStatus(
            index=i,
            device_index=i,
            name=gpu_name,
            vendor=vendor,
            type=gpu_type,
            uuid=f"GPU-{worker_id:04d}-{i}",
            core=GPUCoreInfo(total=132, utilization_rate=float(10 + i)),
            memory=MemoryInfo(
                total=mem_total,
                used=int(mem_total * mem_util / 100.0),
                utilization_rate=mem_util,
            ),
            temperature=40.0 + i,
        )
        for i in range(gpu_count)
    ]
    return Worker(
        id=worker_id,
        name=f"worker-{worker_id:04d}",
        hostname=f"host-{worker_id:04d}",
        ip=f"10.0.{(worker_id // 250) % 250}.{(worker_id % 250) + 1}",
        ifname="eth0",
        port=10150,
        worker_uuid=f"uuid-{worker_id:04d}",
        token=f"tok-{worker_id:04d}",
        cluster_id=cluster_id,
        owner_principal_id=owner_principal_id,
        state=state,
        deleted_at=deleted_at,
        labels=labels
        or {"zone": f"az-{(worker_id % 2) + 1}", "rack": f"r-{worker_id % 4}"},
        gpu_device_configs=gpu_configs,
        status=WorkerStatus(
            cpu=CPUInfo(total=64, utilization_rate=10.0),
            memory=MemoryInfo(total=256 * 1024**3, used=32 * 1024**3),
            gpu_devices=gpus,
        ),
    )


def _org_ctx(principal_id: int) -> TenantContext:
    user = SimpleNamespace(
        id=principal_id + 1000,
        is_admin=False,
        kind=PrincipalType.USER,
    )
    return TenantContext(
        user=user,
        current_principal_id=principal_id,
        org_role=OrgRole.OWNER,
        is_platform_admin=False,
    )


async def _wal_sqlite_engine(tmp_path):
    """Create a WAL-mode SQLite engine with explicit BEGIN so open read
    transactions hold a real snapshot across commits on a second session."""
    db_file = tmp_path / "wal_snapshot.db"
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


def test_build_topology_large_fleet_hierarchy():
    specs = [
        TopologyLayerSpec(layer="zone", label_keys=("zone",)),
        TopologyLayerSpec(layer="rack", label_keys=("rack",), parent_layer="zone"),
    ]
    workers = [
        SimpleNamespace(
            id=i,
            name=f"w-{i}",
            labels={"zone": f"z-{i % 4}", "rack": f"r-{i % 20}"},
            status=None,
        )
        for i in range(1, 501)
    ]
    root = build_topology(specs, workers)
    assert len(root.children) == 4
    leaf_ids = []
    for z in root.children:
        for r in z.children:
            for leaf in r.children:
                leaf_ids.extend(leaf.worker_ids)
    assert sorted(leaf_ids) == list(range(1, 501))


def test_topk_single_sort_matches_full_sort():
    entries = []
    for idx in range(2500):
        util = None if idx % 17 == 0 else float((idx * 37) % 100)
        entries.append(
            {
                "id": f"w-{idx:04d}:cuda:0",
                "worker_name": f"w-{idx:04d}",
                "raw_gpu": {
                    "name": "NVIDIA H100",
                    "memory": {"utilization_rate": util},
                },
            }
        )
    for direction in ("asc", "desc"):
        order_by = [("memory.utilization_rate", direction)]
        full = gpu_devices._sort_gpu_entries(entries, order_by)
        for start, end in ((0, 20), (20, 40), (100, 125)):
            topk = gpu_devices._topk_single_sort_gpu_entries(
                entries, "memory.utilization_rate", direction, start, end
            )
            assert [e["id"] for e in topk] == [e["id"] for e in full[start:end]]


@pytest.mark.asyncio
async def test_gpu_devices_fast_path_excludes_deleted_and_isolates_tenants(
    tmp_path, monkeypatch
):
    gpu_devices.invalidate_gpu_devices_list_cache()
    cluster_load.invalidate_cluster_load_cache()
    monkeypatch.setattr(gpu_devices, "_GPU_DEVICES_LIST_CACHE_THRESHOLD", 0)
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
                _make_worker(
                    1,
                    owner_principal_id=10,
                    gpu_configs={
                        "uuid:GPU-0001-0": GPUDeviceConfig(
                            labels={"tier": "a"}
                        ).model_dump()
                    },
                )
            )
            s.add(
                _make_worker(
                    2, owner_principal_id=10, deleted_at=datetime.now(timezone.utc)
                )
            )
            s.add(
                _make_worker(
                    3,
                    owner_principal_id=20,
                    gpu_configs={
                        "uuid:GPU-0003-0": GPUDeviceConfig(
                            labels={"tier": "b"}
                        ).model_dump()
                    },
                )
            )
            await s.commit()

        with patch.object(
            gpu_devices,
            "_load_devices_vram",
            new=AsyncMock(
                side_effect=lambda _s, devs: {
                    d.id: gpu_devices.GPUVram(allocated=0) for d in devs
                }
            ),
        ):
            async with factory() as s:
                page_a = await gpu_devices._load_gpu_page_from_workers(
                    s,
                    ctx=_org_ctx(10),
                    cluster_id=1,
                    search=None,
                    params=GPUDeviceListParams(page=1, perPage=20),
                    label_filter_groups={},
                    maintenance=None,
                )
                assert page_a.pagination.total == 2
                assert {item.worker_id for item in page_a.items} == {1}

                page_b = await gpu_devices._load_gpu_page_from_workers(
                    s,
                    ctx=_org_ctx(20),
                    cluster_id=1,
                    search=None,
                    params=GPUDeviceListParams(page=1, perPage=20),
                    label_filter_groups={},
                    maintenance=None,
                )
                assert page_b.pagination.total == 2
                assert {item.worker_id for item in page_b.items} == {3}

                opts_a = await gpu_devices.get_gpu_label_options(
                    ctx=_org_ctx(10), session=s, cluster_id=1
                )
                opts_b = await gpu_devices.get_gpu_label_options(
                    ctx=_org_ctx(20), session=s, cluster_id=1
                )
                assert [(o.key, o.values) for o in opts_a] == [("tier", ["a"])]
                assert [(o.key, o.values) for o in opts_b] == [("tier", ["b"])]
    finally:
        gpu_devices.invalidate_gpu_devices_list_cache()
        await engine.dispose()


@pytest.mark.asyncio
async def test_cluster_topology_cache_isolates_tenants_and_respects_wal_snapshot(
    tmp_path, monkeypatch
):
    cluster_topology._invalidate_topology_view_cache()
    cluster_load.invalidate_cluster_load_cache()
    monkeypatch.setattr(cluster_topology, "_TOPOLOGY_VIEW_CACHE_MIN_WORKERS", 0)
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
            s.add(_make_worker(1, owner_principal_id=10))
            s.add(_make_worker(2, owner_principal_id=10))
            await s.commit()

        with (
            patch.object(cluster_topology, "assert_cluster_visible"),
            patch.object(
                cluster_topology, "_gather_references", new=AsyncMock(return_value={})
            ),
            patch.object(
                cluster_topology,
                "_worker_capacity",
                new=AsyncMock(return_value={}),
            ),
        ):
            # Owner Org populates cache with 2 workers; grantee Org must not hit it.
            async with factory() as s:
                owner_resp = await cluster_topology.get_cluster_topology(
                    session=s, ctx=_org_ctx(10), id=1
                )
                owner_body = owner_resp.body.decode("utf-8")
                assert '"total_workers":2' in owner_body

                grantee_resp = await cluster_topology.get_cluster_topology(
                    session=s, ctx=_org_ctx(20), id=1
                )
                assert grantee_resp.total_workers == 0

            # Open read snapshot on s1, commit worker 3 on s2, verify s1 sees 3 workers
            # and does not cache the stale snapshot count of 2.
            cluster_topology._invalidate_topology_view_cache()
            async with factory() as s1:
                await s1.get(Cluster, 1)  # opens WAL snapshot seeing 2 workers
                async with factory() as s2:
                    s2.add(_make_worker(3, owner_principal_id=10))
                    await s2.commit()
                cluster_load._invalidate_cluster_load_on_worker_event(
                    SimpleNamespace(data=SimpleNamespace(cluster_id=1))
                )
                resp = await cluster_topology.get_cluster_topology(
                    session=s1, ctx=_org_ctx(10), id=1
                )
                assert '"total_workers":3' in resp.body.decode("utf-8")
    finally:
        cluster_topology._invalidate_topology_view_cache()
        await engine.dispose()


@pytest.mark.asyncio
async def test_inference_backend_inventory_excludes_deleted_and_respects_wal_snapshot(
    tmp_path, monkeypatch
):
    inference_backend.invalidate_worker_gpu_inventory_cache()
    cluster_load.invalidate_cluster_load_cache()
    monkeypatch.setattr(inference_backend, "_WORKER_GPU_INVENTORY_CACHE_THRESHOLD", 0)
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
            s.add(_make_worker(1, owner_principal_id=10, gpu_type="cuda"))
            s.add(
                _make_worker(
                    2,
                    owner_principal_id=10,
                    gpu_type="rocm",
                    deleted_at=datetime.now(timezone.utc),
                )
            )
            await s.commit()

        async with factory() as s:
            inv = await inference_backend._load_worker_gpu_inventory(
                s, {"deleted_at": None}, (), ("all",)
            )
            assert inv is not None
            assert inv.gpu_types == {"cuda"}
            assert inv.raw_gpu_types == {"cuda"}

        # WAL snapshot regression: commit a new rocm worker while s1 holds a snapshot.
        inference_backend.invalidate_worker_gpu_inventory_cache()
        async with factory() as s1:
            await s1.get(Cluster, 1)
            async with factory() as s2:
                s2.add(_make_worker(3, owner_principal_id=10, gpu_type="rocm"))
                await s2.commit()
            cluster_load._invalidate_cluster_load_on_worker_event(
                SimpleNamespace(data=SimpleNamespace(cluster_id=1))
            )
            inv2 = await inference_backend._load_worker_gpu_inventory(
                s1, {"deleted_at": None}, (), ("all",)
            )
            assert inv2 is not None
            assert inv2.gpu_types == {"cuda", "rocm"}
    finally:
        inference_backend.invalidate_worker_gpu_inventory_cache()
        await engine.dispose()


@pytest.mark.asyncio
async def test_recipe_hardware_summary_loader_and_static_fit_parity(
    tmp_path, monkeypatch
):
    recipe_service.invalidate_recipe_hardware_cache()
    cluster_load.invalidate_cluster_load_cache()
    monkeypatch.setattr(recipe_service, "_RECIPE_SUMMARY_CACHE_MIN_WORKERS", 0)
    engine, factory = await _wal_sqlite_engine(tmp_path)
    try:
        workers = [
            _make_worker(
                1, gpu_name="NVIDIA H100 80GB HBM3", mem_total=80 * 1024**3, gpu_count=4
            ),
            _make_worker(
                2, gpu_name="NVIDIA H100 80GB HBM3", mem_total=80 * 1024**3, gpu_count=4
            ),
            _make_worker(
                3,
                state=WorkerStateEnum.PROVISIONING,
                gpu_name="NVIDIA H200 141GB",
                mem_total=141 * 1024**3,
                gpu_count=8,
            ),
            _make_worker(
                4,
                deleted_at=datetime.now(timezone.utc),
                gpu_name="NVIDIA B200",
                mem_total=180 * 1024**3,
                gpu_count=8,
            ),
        ]
        async with factory() as s:
            s.add(
                Cluster(
                    id=1,
                    name="c1",
                    provider=ClusterProvider.Docker,
                    owner_principal_id=10,
                )
            )
            for w in workers:
                s.add(w)
            await s.commit()

        async with factory() as s:
            summary = await recipe_service.load_cluster_hardware_summary(s, 1)
            assert summary is not None
            assert summary.present_vendors == frozenset({"nvidia"})
            assert sum(cnt for _, cnt in summary.worker_profiles) == 2

        active_workers = workers[:2]
        catalog = recipe_service.BackendCatalog(
            inference_backends=[], overrides=[], owner_principal_id=None
        )
        origin = RecipeOrigin(source="test")
        variants = [
            RecipeVariant(
                name="h100-match",
                repo_id="org/model",
                origin=origin,
                backend="vLLM",
                deployment={"image_name": "custom/vllm:latest"},
                vram_gb=200,
                hardware=RecipeHardware(
                    id="h100-4x",
                    label="4x H100",
                    vendor="nvidia",
                    gpu_names=["*H100*"],
                    gpu_count=4,
                    worker_count=1,
                ),
            ),
            RecipeVariant(
                name="too-many-workers",
                repo_id="org/model",
                origin=origin,
                backend="vLLM",
                deployment={"image_name": "custom/vllm:latest"},
                vram_gb=100,
                hardware=RecipeHardware(
                    id="h100-4w",
                    label="4x4 H100",
                    vendor="nvidia",
                    gpu_names=["*H100*"],
                    gpu_count=4,
                    worker_count=4,
                ),
            ),
            RecipeVariant(
                name="wrong-vendor",
                repo_id="org/model",
                origin=origin,
                backend="vLLM",
                deployment={"image_name": "custom/vllm:latest"},
                hardware=RecipeHardware(
                    id="amd-1x",
                    label="1x AMD",
                    vendor="amd",
                    gpu_count=1,
                    worker_count=1,
                ),
            ),
        ]
        for variant in variants:
            direct = recipe_service.static_fit(variant, active_workers, catalog)
            via_summary = recipe_service.static_fit(
                variant, [], catalog, summary=summary
            )
            assert via_summary == direct
    finally:
        recipe_service.invalidate_recipe_hardware_cache()
        await engine.dispose()


def test_representative_recipe_workers_preserves_distinct_profiles():
    fleet = [
        _make_worker(i, gpu_name="NVIDIA H100 80GB HBM3", mem_total=80 * 1024**3)
        for i in range(1, 101)
    ] + [
        _make_worker(i, gpu_name="NVIDIA H200 141GB", mem_total=141 * 1024**3)
        for i in range(101, 106)
    ]
    sampled = recipe_service._representative_recipe_workers(fleet, max_per_profile=4)
    h100 = [
        w for w in sampled if w.status.gpu_devices[0].name == "NVIDIA H100 80GB HBM3"
    ]
    h200 = [w for w in sampled if w.status.gpu_devices[0].name == "NVIDIA H200 141GB"]
    assert len(h100) == 16
    assert len(h200) == 5
