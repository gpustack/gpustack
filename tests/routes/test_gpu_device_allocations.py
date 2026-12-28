"""VRAM accounting of GPU devices, as the API reports it to each caller."""

from contextlib import asynccontextmanager
from types import SimpleNamespace

from fastapi import FastAPI
import httpx
import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import register_handlers
from gpustack.api.tenant import TenantContext, get_tenant_context
from gpustack.routes import gpu_devices, workers
from gpustack.schemas.cache_services import CacheServiceInstance
from gpustack.schemas.gpu_devices import GPUDevice
from gpustack.schemas.models import (
    ComputedResourceClaim,
    DistributedServers,
    ModelInstance,
    ModelInstanceStateEnum,
    ModelInstanceSubordinateWorker,
)
from gpustack.schemas.principals import OrgRole, PrincipalType
from gpustack.schemas.stmt import worker_after_create_view_stmt_sqlite
from gpustack.schemas.workers import Worker, WorkerPublic
from gpustack.server import cache as server_cache
from gpustack.server import services, worker_allocated_cache
from gpustack.server.bus import Event, EventType
from gpustack.server.cache_service_resources import load_resource_view
from gpustack.server.db import get_session

GIB = 1024**3
ORG, OTHER_ORG = 10, 20


def _worker(
    id=1, owner=ORG, types=("cuda", "cuda"), unified=False, discrete=(), **kwargs
):
    """``discrete`` lists the positions of GPUs with their own memory."""
    counts = {}
    devices = []
    for position, gpu_type in enumerate(types):
        index = counts.get(gpu_type, 0)
        counts[gpu_type] = index + 1
        devices.append(
            {
                "name": "GPU",
                "vendor": "vendor",
                "type": gpu_type,
                "index": index,
                "uuid": f"{id}-{gpu_type}-{index}",
                "memory": {
                    "total": 80 * GIB,
                    "is_unified_memory": unified and position not in discrete,
                },
            }
        )
    return Worker.model_validate(
        {
            "id": id,
            "name": f"w{id}",
            "worker_uuid": f"uuid-{id}",
            "hostname": f"w{id}",
            "ip": "192.0.2.1",
            "ifname": "eth0",
            "port": 10150,
            "cluster_id": 1,
            "owner_principal_id": owner,
            "system_reserved": {"ram": 0, "vram": 2 * GIB},
            "status": {
                "memory": {"total": 100 * GIB, "is_unified_memory": unified},
                "gpu_devices": devices,
            },
            **kwargs,
        }
    )


def _instance(id, name, vram, owner=ORG, worker_id=1, ram=0, **kwargs):
    """``vram`` maps GPU indexes to GiB."""
    values = {
        "gpu_type": "cuda",
        "gpu_indexes": list(vram),
        "state": ModelInstanceStateEnum.RUNNING,
        **kwargs,
    }
    return ModelInstance(
        id=id,
        name=name,
        model_id=id * 100,
        model_name=f"model-of-{name}",
        cluster_id=1,
        owner_principal_id=owner,
        worker_id=worker_id,
        source="huggingface",
        huggingface_repo_id="org/model",
        computed_resource_claim=ComputedResourceClaim(
            ram=ram * GIB, vram={index: gib * GIB for index, gib in vram.items()}
        ),
        **values,
    )


def _caller(org=ORG, role=OrgRole.OWNER, admin=False):
    return TenantContext(
        user=SimpleNamespace(kind=PrincipalType.USER, worker=None),
        is_platform_admin=admin,
        current_principal_id=org,
        org_role=role,
    )


ADMIN = _caller(org=None, role=None, admin=True)


@pytest_asyncio.fixture
async def api(monkeypatch):
    engine = create_async_engine("sqlite+aiosqlite://")
    async with engine.begin() as connection:
        for table in (Worker, ModelInstance, CacheServiceInstance):
            await connection.run_sync(table.__table__.create)
        await connection.exec_driver_sql(worker_after_create_view_stmt_sqlite)

    @asynccontextmanager
    async def session_factory():
        async with AsyncSession(engine, expire_on_commit=False) as session:
            yield session

    for module in (gpu_devices, workers, services, worker_allocated_cache):
        monkeypatch.setattr(module, "async_session", session_factory)
    await server_cache.cache.clear()

    async def get_test_session():
        async with session_factory() as session:
            yield session

    state = SimpleNamespace(ctx=_caller(), session=session_factory)

    async def add(*rows):
        async with session_factory() as session:
            session.add_all(rows)
            await session.commit()

    async def get(path, ctx=None):
        app.dependency_overrides[get_tenant_context] = lambda: ctx or state.ctx
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as http:
            return await http.get(path)

    app = FastAPI()
    register_handlers(app)
    app.include_router(gpu_devices.router, prefix="/gpu-devices")
    app.dependency_overrides[get_session] = get_test_session
    state.add, state.get = add, get
    yield state
    await server_cache.cache.clear()
    await engine.dispose()


@pytest.mark.asyncio
async def test_allocations_list_every_holder_whatever_its_state(api):
    follower = ModelInstanceSubordinateWorker(
        worker_id=1,
        gpu_type="cuda",
        gpu_indexes=[0],
        computed_resource_claim=ComputedResourceClaim(ram=0, vram={0: 5 * GIB}),
    )
    await api.add(
        _worker(),
        _instance(1, "failed", {0: 30, 1: 7}, state=ModelInstanceStateEnum.ERROR),
        _instance(2, "waiting", {0: 10}, state=ModelInstanceStateEnum.SCHEDULED),
        _instance(
            3,
            "distributed",
            {0: 60},
            worker_id=2,
            distributed_servers=DistributedServers(subordinate_workers=[follower]),
        ),
        _instance(4, "elsewhere", {0: 60}, worker_id=2),
    )

    response = await api.get("/gpu-devices/w1:cuda:0/allocations")

    assert response.status_code == 200, response.text
    body = response.json()
    items = body.pop("items")
    assert body == {
        "total": 80 * GIB,
        "system_reserved": 2 * GIB,
        "allocated": 45 * GIB,
        "allocatable": 33 * GIB,
        "hidden_vram": 0,
    }
    assert items[0] == {
        "model_id": 100,
        "model_name": "model-of-failed",
        "model_instance_id": 1,
        "model_instance_name": "failed",
        "state": "error",
        "vram": 30 * GIB,
    }
    assert [(i["model_instance_name"], i["vram"] // GIB) for i in items] == [
        ("failed", 30),
        ("waiting", 10),
        ("distributed", 5),
    ]


@pytest.mark.parametrize(
    "ctx, names, hidden",
    [
        (_caller(), ["ours"], 20),
        # Members cannot read deployments through the Model routes either.
        (_caller(role=OrgRole.MEMBER), [], 50),
        (ADMIN, ["ours", "theirs"], 0),
    ],
    ids=["owner", "member", "admin"],
)
@pytest.mark.asyncio
async def test_allocations_hide_instances_the_caller_may_not_view(
    api, ctx, names, hidden
):
    await api.add(
        _worker(),
        _instance(1, "ours", {0: 30}),
        _instance(2, "theirs", {0: 20}, owner=OTHER_ORG),
    )

    response = await api.get("/gpu-devices/w1:cuda:0/allocations", ctx)

    body = response.json()
    assert [item["model_instance_name"] for item in body["items"]] == names
    assert body["hidden_vram"] == hidden * GIB
    assert body["allocated"] == 50 * GIB
    assert ("theirs" in response.text) == ("theirs" in names)


@pytest.mark.parametrize("gpu", ["w1:cuda:0", "w1:cuda:9"])
@pytest.mark.asyncio
async def test_allocations_of_an_invisible_or_missing_gpu_are_not_found(api, gpu):
    await api.add(_worker(owner=OTHER_ORG), _instance(1, "theirs", {0: 20}))

    response = await api.get(f"/gpu-devices/{gpu}/allocations")

    assert response.status_code == 404
    assert "theirs" not in response.text


def _cache_instance(ram):
    return CacheServiceInstance(
        id=1,
        name="cache",
        cache_service_id=1,
        cluster_id=1,
        worker_id=1,
        computed_resource_claim={"ram": ram * GIB},
    )


@pytest.mark.parametrize(
    "worker, rows, expected",
    [
        (_worker(), [], {"cuda:0": 78, "cuda:1": 78}),
        (
            _worker(),
            [_instance(1, "a", {0: 30}, ram=50), _cache_instance(40)],
            {"cuda:0": 48, "cuda:1": 78},
        ),
        # More is claimed than the GPU has.
        (_worker(), [_instance(1, "a", {0: 90})], {"cuda:0": 0, "cuda:1": 78}),
        # GPUs of different types share an index.
        (
            _worker(types=("cuda", "rocm")),
            [_instance(1, "a", {0: 30}), _instance(2, "b", {0: 10}, gpu_type="rocm")],
            {"cuda:0": 48, "rocm:0": 68},
        ),
        # A claim without a GPU type counts against every type.
        (
            _worker(types=("cuda", "rocm")),
            [_instance(1, "a", {0: 30}, gpu_type=None)],
            {"cuda:0": 48, "rocm:0": 48},
        ),
        # Host RAM claims and other GPUs draw from the same unified memory:
        # 100 - 10 - 15 - 2 - 30 = 43.
        (
            _worker(unified=True),
            [_instance(1, "a", {0: 30}, ram=10), _cache_instance(15)],
            {"cuda:0": 43, "cuda:1": 43},
        ),
        # The Worker's memory mode caps all of its GPUs, including one that has
        # its own memory: 100 - 40 - 2 = 58.
        (
            _worker(unified=True, discrete=(1,)),
            [_cache_instance(40)],
            {"cuda:0": 58, "cuda:1": 58},
        ),
    ],
    ids=[
        "idle",
        "shared",
        "overcommitted",
        "mixed-types",
        "untyped",
        "unified",
        "partly-unified",
    ],
)
@pytest.mark.asyncio
async def test_every_response_reports_what_the_scheduler_may_allocate(
    api, worker, rows, expected
):
    # Parametrized rows are shared, while a session takes ownership of its rows.
    worker = Worker.model_validate(worker.model_dump())
    rows = [type(row).model_validate(row.model_dump()) for row in rows]
    await api.add(worker, *rows)
    async with api.session() as session:
        view = await load_resource_view(
            session, [row for row in rows if isinstance(row, ModelInstance)]
        )
        stored = await Worker.one_by_id(session, 1)
        rows = await GPUDevice.all(session)
    scheduler = {
        f"{gpu.type}:{gpu.index}": view.allocatable(stored, gpu.type).vram[gpu.index]
        for gpu in stored.status.gpu_devices
    }
    assert scheduler == {gpu: gib * GIB for gpu, gib in expected.items()}

    def by_gpu(devices):
        return {
            f"{gpu['type']}:{gpu['index']}": (
                gpu["memory"]["allocated"],
                gpu["memory"]["allocatable"],
            )
            for gpu in devices
        }

    listed = by_gpu((await api.get("/gpu-devices")).json()["items"])
    filtered = await api.get("/gpu-devices?maintenance=false")
    # The accounting of a GPU must not depend on which others share its page.
    paged = []
    for page in range(1, len(rows) + 1):
        response = await api.get(f"/gpu-devices?page={page}&perPage=1")
        paged.extend(response.json()["items"])
    single, watched, details = [], [], {}
    for row in rows:
        single.append((await api.get(f"/gpu-devices/{row.id}")).json())
        event = Event(
            type=EventType.UPDATED,
            id=row.id,
            data=GPUDevice._convert_to_public_class(row),
        )
        await gpu_devices._enrich_device_event(event)
        watched.append(event.data.model_dump())
        body = (await api.get(f"/gpu-devices/{row.id}/allocations")).json()
        details[f"{row.type}:{row.index}"] = (body["allocated"], body["allocatable"])
        assert body["allocated"] == sum(item["vram"] for item in body["items"])

    allocated = await workers._lookup_allocated(1)
    public = workers.to_worker_public(stored, False, allocated)
    event = Event(
        type=EventType.UPDATED, id=1, data=WorkerPublic.model_validate(stored)
    )
    await workers._inject_allocated_into_event(event)

    assert {gpu: free for gpu, (_, free) in listed.items()} == scheduler
    assert listed == details
    assert listed == by_gpu(filtered.json()["items"])
    assert listed == by_gpu(paged)
    assert listed == by_gpu(single)
    assert listed == by_gpu(watched)
    for response in (public, event.data):
        assert listed == by_gpu(response.model_dump()["status"]["gpu_devices"])
        assert response.status.memory.allocatable == view.allocatable(stored).ram


@pytest.mark.asyncio
async def test_worker_response_follows_claims_moving_between_gpu_types(api):
    """The projection of a cached worker is reused only for the same claims."""
    worker = _worker(types=("cuda", "rocm"))

    def allocatable(gpu_type):
        instance = _instance(1, "a", {0: 30}, gpu_type=gpu_type)
        allocated = worker_allocated_cache.compute_workers_allocated([instance], [1])[1]
        public = workers._cached_worker_public(worker, False, allocated)
        return [gpu.memory.allocatable // GIB for gpu in public.status.gpu_devices]

    worker.created_at = worker.updated_at = "2026-01-01T00:00:00"
    assert allocatable("cuda") == [48, 78]
    assert allocatable("rocm") == [78, 48]
