from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.auth import get_current_user
from gpustack.api.exceptions import register_handlers
from gpustack.client.worker_manager_clients import REGISTRATION_IDEMPOTENCY_HEADER
from gpustack.mixins import active_record
from gpustack.routes import workers
from gpustack.schemas.api_keys import ApiKey
from gpustack.schemas.clusters import Cluster, ClusterProvider, ClusterStateEnum
from gpustack.schemas.models import Model, ModelInstance
from gpustack.schemas.principals import Principal, PrincipalType
from gpustack.schemas.workers import Worker, WorkerCreate, WorkerStatus
from gpustack.server import services


def _payload(name, cluster_id=100, hostname="node-1"):
    return WorkerCreate(
        name=name,
        cluster_id=cluster_id,
        hostname=hostname,
        ip="192.0.2.10",
        ifname="eth0",
        port=10150,
        worker_uuid="",
        labels={},
        status=WorkerStatus.get_default_status(),
    ).model_dump(mode="json")


@pytest_asyncio.fixture
async def registration(monkeypatch, tmp_path):
    """The registration route on a real SQLite database."""
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'reg.db'}")
    async with engine.begin() as conn:
        for model in (Principal, ApiKey, Cluster, Worker, Model, ModelInstance):
            await conn.run_sync(model.__table__.create)

    @asynccontextmanager
    async def session_context():
        async with AsyncSession(engine, expire_on_commit=False) as session:
            yield session

    async with session_context() as session:
        for cluster_id in (100, 200):
            session.add(
                Cluster(
                    id=cluster_id,
                    name=f"cluster-{cluster_id}",
                    provider=ClusterProvider.Docker,
                    state=ClusterStateEnum.READY,
                    owner_principal_id=1,
                )
            )
        await session.commit()

    monkeypatch.setattr(workers, "async_session", session_context)
    monkeypatch.setattr(workers, "_build_worker_config_dict", lambda cluster: {})
    monkeypatch.setattr(workers, "get_secret_hash", lambda secret: f"hashed-{secret}")
    monkeypatch.setattr(workers, "get_global_config", lambda: None)
    monkeypatch.setattr(services, "delete_cache_by_key", AsyncMock())
    monkeypatch.setattr(active_record.event_bus, "publish", AsyncMock())

    app = FastAPI()
    register_handlers(app)
    app.include_router(workers.router, prefix="/v2/workers")
    app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(
        id=1,
        name="admin",
        kind=PrincipalType.USER,
        is_admin=True,
        worker=None,
        cluster=None,
    )

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://server"
    ) as client:

        async def register(payload, key=None):
            headers = {} if key is None else {REGISTRATION_IDEMPOTENCY_HEADER: key}
            return await client.post("/v2/workers", json=payload, headers=headers)

        async def worker_names():
            async with session_context() as session:
                return sorted(worker.name for worker in await Worker.all(session))

        yield SimpleNamespace(register=register, worker_names=worker_names)
    await engine.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "name, expected_name",
    [("worker-1", "worker-1"), ("", "node-1")],
    ids=["explicit-name", "auto-name"],
)
async def test_retry_with_same_key_returns_the_created_worker(
    registration, name, expected_name
):
    first = await registration.register(_payload(name), "key-1")
    retried = await registration.register(_payload(name), "key-1")

    assert first.status_code == 200, first.text
    assert retried.status_code == 200, retried.text
    for field in ("id", "name", "worker_uuid", "token"):
        assert retried.json()[field] == first.json()[field]
    assert first.json()["name"] == expected_name
    assert await registration.worker_names() == [expected_name]


@pytest.mark.asyncio
@pytest.mark.parametrize("key", [None, "key-2"], ids=["no-key", "other-key"])
async def test_name_conflict_is_rejected_without_the_original_key(registration, key):
    assert (await registration.register(_payload("worker-1"), "key-1")).is_success

    response = await registration.register(_payload("worker-1"), key)

    assert response.status_code == 409
    assert await registration.worker_names() == ["worker-1"]


@pytest.mark.asyncio
async def test_key_does_not_resolve_to_a_worker_in_another_cluster(registration):
    first = await registration.register(_payload("worker-1"), "key-1")
    other = await registration.register(_payload("worker-2", 200), "key-1")

    assert other.status_code == 200, other.text
    assert other.json()["id"] != first.json()["id"]
    assert other.json()["worker_uuid"] != first.json()["worker_uuid"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "name, hostname",
    [("worker-1", "node-1"), ("", "node-1"), ("", "node-2")],
    ids=["explicit-name", "auto-name", "auto-name-hostname-changed"],
)
async def test_overlapping_attempts_do_not_create_a_renamed_duplicate(
    registration, monkeypatch, name, hostname
):
    """An attempt that looked up workers before the first one committed is told to
    retry, and the retry returns the committed worker. This holds without a name
    collision, as when the container was recreated with another hostname."""
    first = await registration.register(_payload(name), "key-1")
    load_candidates = workers._load_registration_candidate_workers
    monkeypatch.setattr(
        workers, "_load_registration_candidate_workers", AsyncMock(return_value=[])
    )
    overlapping = await registration.register(
        _payload(name, hostname=hostname), "key-1"
    )
    monkeypatch.setattr(
        workers, "_load_registration_candidate_workers", load_candidates
    )
    retried = await registration.register(_payload(name, hostname=hostname), "key-1")

    assert overlapping.status_code == 409, overlapping.text
    assert retried.json()["id"] == first.json()["id"]
    assert await registration.worker_names() == [first.json()["name"]]


@pytest.mark.asyncio
async def test_retry_with_the_uuid_of_a_deleted_worker_returns_the_new_worker(
    registration,
):
    """A worker deleted on the server keeps reporting its old uuid until a
    registration response reaches it."""
    payload = {**_payload("worker-1"), "worker_uuid": "deleted-worker-uuid"}
    first = await registration.register(payload, "key-1")
    retried = await registration.register(payload, "key-1")

    assert first.status_code == 200, first.text
    assert retried.status_code == 200, retried.text
    assert retried.json()["id"] == first.json()["id"]
    assert await registration.worker_names() == ["worker-1"]


@pytest.mark.asyncio
async def test_registered_worker_keeps_its_uuid_with_a_new_key(registration):
    first = (await registration.register(_payload("worker-1"), "key-1")).json()
    payload = {**_payload("worker-1"), "worker_uuid": first["worker_uuid"]}
    restarted = await registration.register(payload, "key-2")

    assert restarted.status_code == 200, restarted.text
    for field in ("id", "worker_uuid", "token"):
        assert restarted.json()[field] == first[field]


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["", "k" * 129], ids=["empty", "too-long"])
async def test_invalid_key_is_rejected(registration, key):
    response = await registration.register(_payload("worker-1"), key)

    assert response.status_code == 422
    assert await registration.worker_names() == []
