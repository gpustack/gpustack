import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
import pytest
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.auth import get_current_user
from gpustack.api.exceptions import AlreadyExistsException, register_handlers
from gpustack.routes import workers
from gpustack.schemas.api_keys import ApiKey
from gpustack.schemas.clusters import Cluster, ClusterProvider
from gpustack.schemas.principals import Principal, PrincipalType
from gpustack.schemas.workers import Worker, WorkerCreate, WorkerStatus


def _principal(kind="cluster", principal_id=10, cluster_id=100):
    return SimpleNamespace(
        id=None if kind == "server" else principal_id,
        name="system/cluster/test",
        kind=PrincipalType.USER if kind == "admin" else PrincipalType.SYSTEM,
        is_admin=kind == "admin",
        worker=None,
        cluster=SimpleNamespace(id=cluster_id) if kind == "cluster" else None,
    )


def _payload(name="perf-worker-1", cluster_id=100, hostname="node-1"):
    return WorkerCreate(
        name=name,
        cluster_id=cluster_id,
        hostname=hostname,
        ip="192.0.2.10",
        ifname="eth0",
        port=10150,
        worker_uuid="",
        status=WorkerStatus.get_default_status(),
    ).model_dump(mode="json")


@pytest.fixture
def reg_env(monkeypatch):
    session = AsyncMock()
    exec_result = MagicMock()
    exec_result.first.return_value = None
    exec_result.all.return_value = []
    session.exec = AsyncMock(return_value=exec_result)

    @asynccontextmanager
    async def session_context():
        yield session

    counter = {"id": 0}

    async def persist(_session, **kwargs):
        counter["id"] += 1
        worker = kwargs["new_worker"]
        worker.id = counter["id"]
        worker.created_at = worker.updated_at = datetime.now(timezone.utc)
        return worker

    mocks = SimpleNamespace(
        session=session,
        open_session=MagicMock(side_effect=session_context),
        persist=AsyncMock(side_effect=persist),
        principal=_principal(),
    )
    monkeypatch.setattr(workers, "async_session", mocks.open_session)
    monkeypatch.setattr(Worker, "one_by_fields", AsyncMock(return_value=None))
    monkeypatch.setattr(
        Cluster,
        "one_by_id",
        AsyncMock(
            return_value=Cluster(
                id=100, name="cluster-100", provider=ClusterProvider.Docker
            )
        ),
    )
    monkeypatch.setattr(
        workers, "_resolve_existing_worker_principal", AsyncMock(return_value=None)
    )
    monkeypatch.setattr(
        workers, "_hash_secret_key", AsyncMock(return_value="hashed-secret")
    )
    monkeypatch.setattr(workers, "_persist_worker_registration", mocks.persist)
    workers._registration_idempotency_cache.clear()
    workers._registration_inflight.clear()

    app = FastAPI()
    register_handlers(app)
    app.include_router(workers.router, prefix="/v2/workers")
    app.dependency_overrides[get_current_user] = lambda: mocks.principal
    mocks.app = app
    return mocks


@pytest.mark.asyncio
async def test_idempotency_key_replays_completed_registration(reg_env):
    """A retry carrying the same idempotency key receives the original registration
    response without attempting a duplicate insert."""
    headers = {workers.REGISTRATION_IDEMPOTENCY_HEADER: "key-1"}
    async with AsyncClient(
        transport=ASGITransport(app=reg_env.app), base_url="http://test"
    ) as client:
        first = await client.post("/v2/workers", json=_payload(), headers=headers)
        second = await client.post("/v2/workers", json=_payload(), headers=headers)

    assert first.status_code == 200, first.text
    assert second.status_code == 200, second.text
    assert first.json()["id"] == second.json()["id"]
    assert first.json()["worker_uuid"] == second.json()["worker_uuid"]
    assert first.json()["token"] == second.json()["token"]
    reg_env.persist.assert_awaited_once()


@pytest.mark.asyncio
async def test_idempotency_key_coalesces_inflight_requests(reg_env):
    """Concurrent retries with the same idempotency key coalesce onto a single
    in-flight registration and share its result."""
    gate = asyncio.Event()
    entered = asyncio.Event()
    original_persist = reg_env.persist.side_effect

    async def slow_persist(session, **kwargs):
        entered.set()
        await gate.wait()
        return await original_persist(session, **kwargs)

    reg_env.persist.side_effect = slow_persist
    headers = {workers.REGISTRATION_IDEMPOTENCY_HEADER: "key-inflight"}

    async with AsyncClient(
        transport=ASGITransport(app=reg_env.app), base_url="http://test"
    ) as client:
        first_task = asyncio.create_task(
            client.post("/v2/workers", json=_payload(), headers=headers)
        )
        await entered.wait()
        second_task = asyncio.create_task(
            client.post("/v2/workers", json=_payload(), headers=headers)
        )
        await asyncio.sleep(0.05)
        gate.set()
        first, second = await asyncio.gather(first_task, second_task)

    assert first.status_code == 200, first.text
    assert second.status_code == 200, second.text
    assert first.json()["token"] == second.json()["token"]
    assert first.json()["worker_uuid"] == second.json()["worker_uuid"]
    reg_env.persist.assert_awaited_once()


@pytest.mark.asyncio
async def test_idempotency_follower_takes_over_when_leader_cancels(reg_env):
    """If the leading registration request is cancelled before commit, a waiting
    retry with the same idempotency key becomes leader and succeeds."""
    gate = asyncio.Event()
    entered = asyncio.Event()
    calls = {"count": 0}
    original_persist = reg_env.persist.side_effect

    async def persist_once_cancelled(session, **kwargs):
        calls["count"] += 1
        if calls["count"] == 1:
            entered.set()
            await gate.wait()
        return await original_persist(session, **kwargs)

    reg_env.persist.side_effect = persist_once_cancelled
    payload = WorkerCreate.model_validate(_payload())
    req = SimpleNamespace(
        headers={workers.REGISTRATION_IDEMPOTENCY_HEADER: "key-cancel"},
        is_disconnected=AsyncMock(return_value=False),
    )

    leader = asyncio.create_task(workers.create_worker(reg_env.principal, payload, req))
    await entered.wait()
    follower = asyncio.create_task(
        workers.create_worker(reg_env.principal, payload, req)
    )
    await asyncio.sleep(0.02)
    leader.cancel()
    with pytest.raises(asyncio.CancelledError):
        await leader

    result = await follower
    assert result.id == 1
    assert calls["count"] == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("scope_change", ["key", "principal", "name"])
async def test_idempotency_cache_is_scoped_by_key_principal_and_name(
    reg_env, scope_change
):
    """Cached registration responses are never replayed across a different key,
    caller principal, or worker name."""
    headers = {workers.REGISTRATION_IDEMPOTENCY_HEADER: "key-scoped"}
    async with AsyncClient(
        transport=ASGITransport(app=reg_env.app), base_url="http://test"
    ) as client:
        first = await client.post("/v2/workers", json=_payload(), headers=headers)
        assert first.status_code == 200

        second_headers = dict(headers)
        second_payload = _payload()
        if scope_change == "key":
            second_headers[workers.REGISTRATION_IDEMPOTENCY_HEADER] = "key-other"
        elif scope_change == "principal":
            reg_env.principal = _principal(principal_id=99)
        elif scope_change == "name":
            second_payload = _payload(name="perf-worker-2")

        second = await client.post(
            "/v2/workers", json=second_payload, headers=second_headers
        )

    assert second.status_code == 200
    assert second.json()["id"] != first.json()["id"]
    assert reg_env.persist.await_count == 2


@pytest.mark.asyncio
async def test_disconnected_request_aborts_before_db_access(reg_env):
    """A registration request whose client already disconnected while queued
    exits before opening a database session."""
    payload = WorkerCreate.model_validate(_payload())
    req = SimpleNamespace(
        headers={},
        is_disconnected=AsyncMock(return_value=True),
    )

    with pytest.raises(asyncio.CancelledError):
        await workers.create_worker(reg_env.principal, payload, req)

    reg_env.open_session.assert_not_called()
    reg_env.persist.assert_not_awaited()


@pytest.mark.asyncio
async def test_explicit_name_integrity_error_raises_already_exists_without_rename():
    """Concurrent creation of an explicit worker name raises AlreadyExists rather
    than silently renaming the duplicate to '<name>-1'."""
    engine = create_async_engine("sqlite+aiosqlite://")
    async with engine.begin() as conn:
        for table in (
            Principal.__table__,
            ApiKey.__table__,
            Cluster.__table__,
            Worker.__table__,
        ):
            await conn.run_sync(table.create)

    try:
        async with AsyncSession(engine, expire_on_commit=False) as session:
            cluster = Cluster(
                id=1, name="c1", provider=ClusterProvider.Docker, owner_principal_id=1
            )
            existing = Worker(
                name="perf-worker-295",
                hostname="host-1",
                ip="192.0.2.1",
                ifname="eth0",
                port=10150,
                worker_uuid="uuid-existing",
                cluster_id=1,
                status=WorkerStatus.get_default_status(),
            )
            session.add_all([cluster, existing])
            await session.commit()

        async with AsyncSession(engine, expire_on_commit=False) as session:
            duplicate = Worker(
                name="perf-worker-295",
                hostname="host-1",
                ip="192.0.2.2",
                ifname="eth0",
                port=10151,
                worker_uuid="uuid-dup",
                cluster_id=1,
                labels={"worker-name": "perf-worker-295"},
                status=WorkerStatus.get_default_status(),
            )
            with pytest.raises(AlreadyExistsException):
                await workers.retry_create_worker(
                    session, duplicate, allow_rename=False
                )

            auto_named = Worker(
                name="perf-worker-295",
                hostname="perf-worker-295",
                ip="192.0.2.3",
                ifname="eth0",
                port=10152,
                worker_uuid="uuid-auto",
                cluster_id=1,
                labels={"worker-name": "perf-worker-295"},
                status=WorkerStatus.get_default_status(),
            )
            created = await workers.retry_create_worker(
                session, auto_named, related_names=set(), allow_rename=True
            )
            await session.commit()
            assert created.name == "perf-worker-295-1"
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_retry_create_worker_recovers_from_integrity_error_with_savepoint():
    """Auto-named worker collisions roll back only the nested savepoint and
    succeed with the next suffix."""
    session = AsyncMock()
    nested_cm = AsyncMock()
    session.begin_nested = MagicMock(return_value=nested_cm)

    attempts = {"n": 0}

    async def flaky_create(_session, source, auto_commit=False):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise IntegrityError("INSERT", {}, Exception("duplicate key"))
        return source

    original_create = Worker.create
    Worker.create = flaky_create
    try:
        worker = Worker(
            name="node",
            hostname="node",
            ip="192.0.2.1",
            ifname="eth0",
            port=10150,
            worker_uuid="uuid-1",
            labels={"worker-name": "node"},
            status=WorkerStatus.get_default_status(),
        )
        created = await workers.retry_create_worker(
            session, worker, related_names=set(), allow_rename=True
        )
    finally:
        Worker.create = original_create

    assert created.name == "node-1"
    assert session.begin_nested.call_count == 2
