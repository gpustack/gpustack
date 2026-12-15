import asyncio
from contextlib import asynccontextmanager
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
import pytest
import pytest_asyncio
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.auth import get_current_user
from gpustack.api.exceptions import AlreadyExistsException, register_handlers
from gpustack.api.middlewares import (
    ModelUsageMiddleware,
    RefreshTokenMiddleware,
    RequestTimeMiddleware,
)
from gpustack.mixins import active_record
from gpustack.routes import workers
from gpustack.schemas.api_keys import ApiKey
from gpustack.schemas.clusters import Cluster, ClusterProvider
from gpustack.schemas.principals import Principal, PrincipalType
from gpustack.schemas.workers import Worker, WorkerCreate, WorkerStatus
from gpustack.server import services


def _principal(kind="cluster", principal_id=10, cluster_id=100):
    return SimpleNamespace(
        id=None if kind == "server" else principal_id,
        name="system/cluster/test",
        kind=PrincipalType.USER if kind == "admin" else PrincipalType.SYSTEM,
        is_admin=kind == "admin",
        worker=None,
        cluster=SimpleNamespace(id=cluster_id) if kind == "cluster" else None,
    )


def _payload(name="perf-worker-1", cluster_id=100, hostname="node-1", labels=None):
    return WorkerCreate(
        name=name,
        cluster_id=cluster_id,
        hostname=hostname,
        ip="192.0.2.10",
        ifname="eth0",
        port=10150,
        worker_uuid="",
        labels=labels if labels is not None else {},
        status=WorkerStatus.get_default_status(),
    ).model_dump(mode="json")


@pytest_asyncio.fixture
async def db_reg_env(monkeypatch):
    """Real SQLite-backed registration environment for testing cross-replica
    durable idempotency, savepoints, and conflict semantics."""
    engine = create_async_engine("sqlite+aiosqlite://")
    async with engine.begin() as conn:
        for table in (
            Principal.__table__,
            ApiKey.__table__,
            Cluster.__table__,
            Worker.__table__,
        ):
            await conn.run_sync(table.create)

    async with AsyncSession(engine, expire_on_commit=False) as session:
        session.add(
            Cluster(
                id=100,
                name="cluster-100",
                provider=ClusterProvider.Docker,
                owner_principal_id=1,
            )
        )
        await session.commit()

    @asynccontextmanager
    async def session_context():
        async with AsyncSession(engine, expire_on_commit=False) as session:
            yield session

    monkeypatch.setattr(workers, "async_session", session_context)
    monkeypatch.setattr(workers, "_build_worker_config_dict", lambda cluster: {})
    monkeypatch.setattr(
        workers, "_hash_secret_key", AsyncMock(return_value="hashed-secret")
    )
    monkeypatch.setattr(workers, "get_global_config", lambda: None)
    monkeypatch.setattr(services, "delete_cache_by_key", AsyncMock())
    monkeypatch.setattr(active_record, "delete_cache_by_key", AsyncMock())
    monkeypatch.setattr(active_record.event_bus, "publish", AsyncMock())
    workers._registration_inflight.clear()

    env = SimpleNamespace(
        engine=engine,
        principal=_principal(),
    )
    app = FastAPI()
    register_handlers(app)
    app.include_router(workers.router, prefix="/v2/workers")
    app.dependency_overrides[get_current_user] = lambda: env.principal
    env.app = app
    try:
        yield env
    finally:
        workers._registration_inflight.clear()
        await engine.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "worker_name,expected_name",
    [("perf-worker-1", "perf-worker-1"), ("", "node-1")],
    ids=["explicit-name", "auto-name"],
)
async def test_idempotency_key_replays_across_replicas_and_restarts(
    db_reg_env, worker_name, expected_name
):
    """A retry reaching a different server replica (or after a restart) with the
    same X-Idempotency-Key recovers the committed worker without 409 or
    creating a suffixed duplicate."""
    headers = {workers.REGISTRATION_IDEMPOTENCY_HEADER: "cross-replica-key"}
    payload = _payload(name=worker_name, hostname="node-1")

    async with AsyncClient(
        transport=ASGITransport(app=db_reg_env.app), base_url="http://replica-a"
    ) as client_a:
        first = await client_a.post("/v2/workers", json=payload, headers=headers)

    # Clear process-local singleflight state to simulate routing to replica B
    # or a server restart.
    workers._registration_inflight.clear()

    async with AsyncClient(
        transport=ASGITransport(app=db_reg_env.app), base_url="http://replica-b"
    ) as client_b:
        second = await client_b.post("/v2/workers", json=payload, headers=headers)

    assert first.status_code == 200, first.text
    assert second.status_code == 200, second.text
    assert first.json()["name"] == expected_name
    assert second.json()["id"] == first.json()["id"]
    assert second.json()["name"] == first.json()["name"]
    assert second.json()["worker_uuid"] == first.json()["worker_uuid"]
    assert second.json()["token"] == first.json()["token"]
    assert "registration_idempotency_key" not in second.json()

    async with AsyncSession(db_reg_env.engine) as session:
        all_rows = await Worker.all(session)
        assert len(all_rows) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "worker_name,expected_name",
    [("perf-worker-race", "perf-worker-race"), ("", "node-race")],
    ids=["explicit-name", "auto-name"],
)
async def test_concurrent_replicas_racing_same_idempotency_key_return_single_worker(
    db_reg_env, worker_name, expected_name
):
    """When two server replicas concurrently execute registration for the same
    X-Idempotency-Key without sharing in-memory state, the loser catches the
    unique constraint collision and replays the winner's committed worker."""
    payload = WorkerCreate.model_validate(
        _payload(name=worker_name, hostname="node-race")
    )
    req = SimpleNamespace(
        headers={workers.REGISTRATION_IDEMPOTENCY_HEADER: "multi-replica-race"},
        receive=None,
    )
    idempotency_key = workers._extract_registration_idempotency_key(
        req, 100, db_reg_env.principal, payload
    )

    first = await workers._execute_create_worker(
        db_reg_env.principal, payload, 100, req, idempotency_key=idempotency_key
    )

    # Drive _execute_create_worker while hiding the first row from discovery
    # once so the commit path itself hits IntegrityError and recovers from DB.
    real_find = workers._find_idempotent_worker_registration
    calls = {"n": 0}

    async def hide_once(session, cluster_id, key, user=None):
        calls["n"] += 1
        if calls["n"] == 1:
            return None
        return await real_find(session, cluster_id, key, user=user)

    real_conflict = workers._check_worker_name_conflict_in_db

    async def skip_conflict_once(session, name, existing_id=None):
        if calls["n"] == 1:
            return None
        return await real_conflict(session, name, existing_id=existing_id)

    orig_find = workers._find_idempotent_worker_registration
    orig_conflict = workers._check_worker_name_conflict_in_db
    workers._find_idempotent_worker_registration = hide_once
    workers._check_worker_name_conflict_in_db = skip_conflict_once
    try:
        replayed = await workers._execute_create_worker(
            db_reg_env.principal, payload, 100, req, idempotency_key=idempotency_key
        )
    finally:
        workers._find_idempotent_worker_registration = orig_find
        workers._check_worker_name_conflict_in_db = orig_conflict

    assert first.name == expected_name
    assert replayed.id == first.id
    assert replayed.name == first.name
    assert replayed.worker_uuid == first.worker_uuid
    assert replayed.token == first.token

    async with AsyncSession(db_reg_env.engine) as session:
        all_rows = await Worker.all(session)
        assert len(all_rows) == 1


@pytest.mark.asyncio
async def test_idempotency_coalesces_inflight_and_recovers_after_post_commit_cancel(
    db_reg_env, monkeypatch
):
    """If a leader is cancelled after committing to the DB but before replying,
    a coalesced follower wakes up and recovers the committed row from the DB
    instead of creating a duplicate worker."""
    committed = asyncio.Event()
    release_after_commit = asyncio.Event()
    real_commit = workers._commit_worker_registration
    commit_calls = {"n": 0}

    async def slow_after_commit(**kwargs):
        commit_calls["n"] += 1
        result = await real_commit(**kwargs)
        if commit_calls["n"] == 1:
            committed.set()
            await release_after_commit.wait()
        return result

    monkeypatch.setattr(workers, "_commit_worker_registration", slow_after_commit)
    payload = WorkerCreate.model_validate(_payload(name="", hostname="node-cancel"))
    req = SimpleNamespace(
        headers={workers.REGISTRATION_IDEMPOTENCY_HEADER: "post-commit-cancel"},
        receive=None,
    )

    leader = asyncio.create_task(
        workers.create_worker(db_reg_env.principal, payload, req)
    )
    await committed.wait()
    follower = asyncio.create_task(
        workers.create_worker(db_reg_env.principal, payload, req)
    )
    await asyncio.sleep(0.02)
    leader.cancel()
    with pytest.raises(asyncio.CancelledError):
        await leader

    recovered = await follower
    assert recovered.name == "node-cancel"
    assert commit_calls["n"] == 1

    async with AsyncSession(db_reg_env.engine) as session:
        all_rows = await Worker.all(session)
        assert len(all_rows) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("scope_change", ["key", "principal", "name"])
async def test_idempotency_is_scoped_by_key_principal_and_name(
    db_reg_env, scope_change
):
    """Persisted registration idempotency entries are never replayed across a
    different key, caller principal, or worker name."""
    headers = {workers.REGISTRATION_IDEMPOTENCY_HEADER: "key-scoped"}
    async with AsyncClient(
        transport=ASGITransport(app=db_reg_env.app), base_url="http://test"
    ) as client:
        first = await client.post(
            "/v2/workers", json=_payload(name="perf-worker-1"), headers=headers
        )
        assert first.status_code == 200

        second_headers = dict(headers)
        second_payload = _payload(name="perf-worker-2")
        if scope_change == "key":
            second_headers[workers.REGISTRATION_IDEMPOTENCY_HEADER] = "key-other"
        elif scope_change == "principal":
            db_reg_env.principal = _principal(principal_id=99)
        elif scope_change == "name":
            second_payload = _payload(name="perf-worker-2")

        second = await client.post(
            "/v2/workers", json=second_payload, headers=second_headers
        )

    assert second.status_code == 200
    assert second.json()["id"] != first.json()["id"]


@pytest.mark.asyncio
async def test_deleted_worker_is_not_replayed_by_idempotency_key(db_reg_env):
    """Deleting (or soft-deleting) a worker invalidates idempotency replay across
    all replicas."""
    headers = {workers.REGISTRATION_IDEMPOTENCY_HEADER: "key-delete"}
    async with AsyncClient(
        transport=ASGITransport(app=db_reg_env.app), base_url="http://test"
    ) as client:
        first = await client.post(
            "/v2/workers", json=_payload(name="perf-worker-del"), headers=headers
        )
        assert first.status_code == 200
        first_id = first.json()["id"]

        async with AsyncSession(db_reg_env.engine, expire_on_commit=False) as session:
            row = await Worker.one_by_id(session, first_id)
            await session.delete(row)
            await session.commit()

        second = await client.post(
            "/v2/workers", json=_payload(name="perf-worker-del"), headers=headers
        )

    assert second.status_code == 200
    assert second.json()["worker_uuid"] != first.json()["worker_uuid"]


@pytest.mark.asyncio
async def test_queued_disconnect_aborts_through_production_middlewares(monkeypatch):
    """A client disconnecting while queued behind create_worker_semaphore aborts
    before opening a database session even when wrapped by the production
    BaseHTTPMiddleware stack."""
    open_session = MagicMock()
    monkeypatch.setattr(workers, "async_session", open_session)
    semaphore = asyncio.Semaphore(0)
    monkeypatch.setattr(workers, "create_worker_semaphore", semaphore)

    app = FastAPI()
    register_handlers(app)
    app.add_middleware(RefreshTokenMiddleware)
    app.add_middleware(ModelUsageMiddleware)
    app.add_middleware(RequestTimeMiddleware)
    app.state.jwt_manager = None
    app.include_router(workers.router, prefix="/v2/workers")
    app.dependency_overrides[get_current_user] = lambda: _principal()

    body = json.dumps(_payload(name="queued-worker")).encode("utf-8")
    body_sent = False
    disconnect = asyncio.Event()
    messages = []

    async def receive():
        nonlocal body_sent
        if not body_sent:
            body_sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        await disconnect.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        messages.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v2/workers",
        "query_string": b"",
        "headers": [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode("ascii")),
        ],
    }

    task = asyncio.create_task(app(scope, receive, send))
    await asyncio.sleep(0.05)
    disconnect.set()
    await asyncio.wait_for(task, 2)

    open_session.assert_not_called()
    assert semaphore._value == 0
    response_start = next(
        (m for m in messages if m["type"] == "http.response.start"), None
    )
    assert response_start is not None
    assert response_start["status"] == 499


@pytest.mark.asyncio
async def test_explicit_name_sets_worker_name_label_and_rejects_duplicates():
    """Explicitly named workers always receive the built-in worker-name label
    and raise AlreadyExists on unique-name collisions rather than renaming to
    '<name>-1'."""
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
            session.add(cluster)
            await session.commit()

        async with AsyncSession(engine, expire_on_commit=False) as session:
            explicit = Worker(
                name="perf-worker-295",
                hostname="host-1",
                ip="192.0.2.1",
                ifname="eth0",
                port=10150,
                worker_uuid="uuid-existing",
                cluster_id=1,
                labels={},
                status=WorkerStatus.get_default_status(),
            )
            created = await workers.retry_create_worker(
                session, explicit, allow_rename=False
            )
            await session.commit()
            assert created.labels["worker-name"] == "perf-worker-295"

        async with AsyncSession(engine, expire_on_commit=False) as session:
            duplicate = Worker(
                name="perf-worker-295",
                hostname="host-1",
                ip="192.0.2.2",
                ifname="eth0",
                port=10151,
                worker_uuid="uuid-dup",
                cluster_id=1,
                labels={},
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
                labels={},
                status=WorkerStatus.get_default_status(),
            )
            created_auto = await workers.retry_create_worker(
                session, auto_named, related_names=set(), allow_rename=True
            )
            await session.commit()
            assert created_auto.name == "perf-worker-295-1"
            assert created_auto.labels["worker-name"] == "perf-worker-295-1"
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


@pytest.mark.asyncio
async def test_singleflight_cleans_up_inflight_entry_on_base_exception(
    db_reg_env, monkeypatch
):
    """Even a BaseException that is neither Exception nor CancelledError cleans
    up the inflight singleflight entry so waiting retries do not hang."""

    class _AbortBaseError(BaseException):
        pass

    entered = asyncio.Event()
    fail_now = asyncio.Event()
    real_exec = workers._execute_create_worker
    calls = {"n": 0}

    async def fail_first_with_base_exc(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            entered.set()
            await fail_now.wait()
            raise _AbortBaseError()
        return await real_exec(*args, **kwargs)

    monkeypatch.setattr(workers, "_execute_create_worker", fail_first_with_base_exc)
    payload = WorkerCreate.model_validate(_payload(name="base-exc-worker"))
    req = SimpleNamespace(
        headers={workers.REGISTRATION_IDEMPOTENCY_HEADER: "key-base-exc"},
        receive=None,
    )

    leader = asyncio.create_task(
        workers.create_worker(db_reg_env.principal, payload, req)
    )
    await entered.wait()
    follower = asyncio.create_task(
        workers.create_worker(db_reg_env.principal, payload, req)
    )
    await asyncio.sleep(0.02)
    fail_now.set()

    with pytest.raises(_AbortBaseError):
        await leader

    recovered = await asyncio.wait_for(follower, 2)
    assert recovered.name == "base-exc-worker"
    assert not workers._registration_inflight
