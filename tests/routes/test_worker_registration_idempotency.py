import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
import pytest
import pytest_asyncio
from sqlalchemy import event
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import AsyncAdaptedQueuePool
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.auth import get_current_user
from gpustack.api.exceptions import AlreadyExistsException, register_handlers
from gpustack.mixins import active_record
from gpustack.routes import workers
from gpustack.schemas.api_keys import ApiKey
from gpustack.schemas.clusters import Cluster, ClusterProvider
from gpustack.schemas.models import Model, ModelInstance
from gpustack.schemas.principals import Principal, PrincipalType
from gpustack.schemas.workers import Worker, WorkerCreate, WorkerStatus
from gpustack.server import services


def _principal(kind="cluster", principal_id=10, cluster_id=100, worker_row_id=20):
    return SimpleNamespace(
        id=None if kind == "server" else principal_id,
        name="system/cluster/test",
        kind=PrincipalType.USER if kind == "admin" else PrincipalType.SYSTEM,
        is_admin=kind == "admin",
        worker=(
            SimpleNamespace(cluster_id=cluster_id, id=worker_row_id)
            if kind == "worker"
            else None
        ),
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


def _create_sqlite_engine(db_path=None):
    url = f"sqlite+aiosqlite:///{db_path}" if db_path else "sqlite+aiosqlite://"
    engine = create_async_engine(url)

    @event.listens_for(engine.sync_engine, "connect")
    def _set_sqlite_isolation_level(dbapi_connection, _connection_record):
        dbapi_connection.isolation_level = None

    @event.listens_for(engine.sync_engine, "begin")
    def _emit_sqlite_begin(conn):
        conn.exec_driver_sql("BEGIN")

    return engine


@pytest_asyncio.fixture
async def db_reg_env(monkeypatch, tmp_path):
    """Real SQLite-backed registration environment for testing cross-replica
    durable idempotency, savepoints, soft-deletes, and conflict semantics."""
    engine = _create_sqlite_engine(tmp_path / "reg.db")
    async with engine.begin() as conn:
        for table in (
            Principal.__table__,
            ApiKey.__table__,
            Cluster.__table__,
            Worker.__table__,
            Model.__table__,
            ModelInstance.__table__,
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
        workers,
        "_hash_secret_key",
        AsyncMock(side_effect=lambda secret: f"hashed-{secret}"),
    )
    monkeypatch.setattr(workers, "get_global_config", lambda: None)
    monkeypatch.setattr(services, "delete_cache_by_key", AsyncMock())
    monkeypatch.setattr(services, "invalidate_worker_gpu_configs", AsyncMock())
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
@pytest.mark.parametrize("principal_kind", ["cluster", "worker"])
@pytest.mark.parametrize(
    "worker_name,expected_name",
    [("perf-worker-1", "perf-worker-1"), ("", "node-1")],
    ids=["explicit-name", "auto-name"],
)
async def test_idempotency_key_replays_across_replicas_and_restarts(
    db_reg_env, principal_kind, worker_name, expected_name
):
    """A retry reaching a different server replica (or after a restart) with the
    same X-Idempotency-Key recovers the committed worker without 403, 409, or
    creating a suffixed duplicate — including for worker credentials creating a
    new worker in their cluster."""
    db_reg_env.principal = _principal(kind=principal_kind, worker_row_id=999)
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
async def test_read_committed_discovery_name_conflict_recovers_idempotent_worker(
    db_reg_env, monkeypatch
):
    """Under READ COMMITTED, if replica B misses the initial idempotency lookup,
    replica A commits before replica B runs the name-conflict check, and replica
    B raises AlreadyExists in discovery, replica B recovers and replays replica
    A's committed worker instead of returning 409."""
    payload = WorkerCreate.model_validate(_payload(name="perf-worker-rc"))
    req = SimpleNamespace(
        headers={workers.REGISTRATION_IDEMPOTENCY_HEADER: "rc-discovery-race"}
    )
    idempotency_key = workers._extract_registration_idempotency_key(
        req, 100, db_reg_env.principal, payload
    )

    first = await workers._execute_create_worker(
        db_reg_env.principal, payload, 100, idempotency_key=idempotency_key
    )

    # Simulate replica B missing the initial idempotency lookup in discovery,
    # then hitting the real _check_worker_name_conflict_in_db (409).
    real_find = workers._find_idempotent_worker_registration
    calls = {"n": 0}

    async def miss_first_then_find(session, cluster_id, key):
        calls["n"] += 1
        if calls["n"] == 1:
            return None
        return await real_find(session, cluster_id, key)

    monkeypatch.setattr(
        workers, "_find_idempotent_worker_registration", miss_first_then_find
    )

    replayed = await workers._execute_create_worker(
        db_reg_env.principal, payload, 100, idempotency_key=idempotency_key
    )

    assert calls["n"] == 2
    assert replayed.id == first.id
    assert replayed.worker_uuid == first.worker_uuid
    assert replayed.token == first.token


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "worker_name,expected_name",
    [("perf-worker-race", "perf-worker-race"), ("", "node-race")],
    ids=["explicit-name", "auto-name"],
)
async def test_concurrent_replicas_racing_commit_return_single_worker(
    db_reg_env, monkeypatch, worker_name, expected_name
):
    """When two server replicas concurrently pass discovery and race at commit
    for the same X-Idempotency-Key, the loser catches the unique constraint
    collision and replays the winner's committed worker."""
    payload = WorkerCreate.model_validate(
        _payload(name=worker_name, hostname="node-race")
    )
    req = SimpleNamespace(
        headers={workers.REGISTRATION_IDEMPOTENCY_HEADER: "multi-replica-race"}
    )
    idempotency_key = workers._extract_registration_idempotency_key(
        req, 100, db_reg_env.principal, payload
    )

    first = await workers._execute_create_worker(
        db_reg_env.principal, payload, 100, idempotency_key=idempotency_key
    )

    real_find = workers._find_idempotent_worker_registration
    real_conflict = workers._check_worker_name_conflict_in_db
    calls = {"n": 0}

    async def hide_once(session, cluster_id, key):
        calls["n"] += 1
        if calls["n"] == 1:
            return None
        return await real_find(session, cluster_id, key)

    async def skip_conflict_once(session, name, existing_id=None):
        if calls["n"] == 1:
            return None
        return await real_conflict(session, name, existing_id=existing_id)

    monkeypatch.setattr(workers, "_find_idempotent_worker_registration", hide_once)
    monkeypatch.setattr(
        workers, "_check_worker_name_conflict_in_db", skip_conflict_once
    )

    replayed = await workers._execute_create_worker(
        db_reg_env.principal, payload, 100, idempotency_key=idempotency_key
    )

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
        headers={workers.REGISTRATION_IDEMPOTENCY_HEADER: "post-commit-cancel"}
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
    different key, caller principal, or worker name: changing only key or
    principal with the same worker name produces 409 AlreadyExists, while
    changing only worker name creates a distinct worker."""
    headers = {workers.REGISTRATION_IDEMPOTENCY_HEADER: "key-scoped"}
    async with AsyncClient(
        transport=ASGITransport(app=db_reg_env.app), base_url="http://test"
    ) as client:
        first = await client.post(
            "/v2/workers", json=_payload(name="perf-worker-1"), headers=headers
        )
        assert first.status_code == 200

        second_headers = dict(headers)
        second_payload = _payload(name="perf-worker-1")
        if scope_change == "key":
            second_headers[workers.REGISTRATION_IDEMPOTENCY_HEADER] = "key-other"
        elif scope_change == "principal":
            db_reg_env.principal = _principal(principal_id=99)
        elif scope_change == "name":
            second_payload = _payload(name="perf-worker-2")

        second = await client.post(
            "/v2/workers", json=second_payload, headers=second_headers
        )

    if scope_change in ("key", "principal"):
        assert second.status_code == 409, second.text
    else:
        assert second.status_code == 200, second.text
        assert second.json()["id"] != first.json()["id"]
        async with AsyncSession(db_reg_env.engine) as session:
            worker_rows = await Worker.all(session)
            principal_rows = await Principal.all(session)
            apikey_rows = await ApiKey.all(session)
            assert len(worker_rows) == 2
            assert all(w.system_principal_id is not None for w in worker_rows)
            assert len({w.system_principal_id for w in worker_rows}) == 2
            assert {w.system_principal_id for w in worker_rows} == {
                p.id for p in principal_rows
            }
            assert {k.user_id for k in apikey_rows} == {p.id for p in principal_rows}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "worker_name,expected_name",
    [("", "node-1"), ("perf-worker-1", "perf-worker-1")],
    ids=["auto-name", "explicit-name"],
)
async def test_reregistration_with_new_key_preserves_initial_idempotency_key(
    db_reg_env, worker_name, expected_name
):
    """A UUID-based re-registration with a new X-Idempotency-Key (K2) preserves
    the worker's original creation idempotency key (K1), so a delayed initial
    request carrying K1 still replays the existing worker instead of creating a
    duplicate or returning 409."""
    initial_payload = _payload(name=worker_name, hostname="node-1")
    k1_headers = {workers.REGISTRATION_IDEMPOTENCY_HEADER: "key-initial-k1"}
    k2_headers = {workers.REGISTRATION_IDEMPOTENCY_HEADER: "key-rereg-k2"}

    async with AsyncClient(
        transport=ASGITransport(app=db_reg_env.app), base_url="http://test"
    ) as client:
        first = await client.post(
            "/v2/workers", json=initial_payload, headers=k1_headers
        )
        assert first.status_code == 200, first.text
        first_body = first.json()
        assert first_body["name"] == expected_name

        # Worker persists worker_uuid and later re-registers with a fresh key K2.
        rereg_payload = _payload(name=first_body["name"], hostname="node-1")
        rereg_payload["worker_uuid"] = first_body["worker_uuid"]
        rereg = await client.post("/v2/workers", json=rereg_payload, headers=k2_headers)
        assert rereg.status_code == 200, rereg.text
        assert rereg.json()["id"] == first_body["id"]

        # Delayed initial request carrying K1 arrives on another replica.
        workers._registration_inflight.clear()
        delayed = await client.post(
            "/v2/workers", json=initial_payload, headers=k1_headers
        )

    assert delayed.status_code == 200, delayed.text
    delayed_body = delayed.json()
    assert delayed_body["id"] == first_body["id"]
    assert delayed_body["name"] == expected_name
    assert delayed_body["worker_uuid"] == first_body["worker_uuid"]
    assert delayed_body["token"] == first_body["token"]

    async with AsyncSession(db_reg_env.engine) as session:
        worker_rows = await Worker.all(session)
        principal_rows = await Principal.all(session)
        apikey_rows = await ApiKey.all(session)
        assert len(worker_rows) == 1
        assert worker_rows[0].system_principal_id == principal_rows[0].id
        assert len(principal_rows) == 1
        assert len(apikey_rows) == 1
        assert apikey_rows[0].user_id == principal_rows[0].id


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "worker_name,expected_name",
    [("perf-worker-rot", "perf-worker-rot"), ("", "node-rot")],
    ids=["explicit-name", "auto-name"],
)
async def test_revoked_and_reissued_credentials_cannot_be_replayed_via_initial_key(
    db_reg_env, worker_name, expected_name
):
    """Revoking a worker's API key blocks replay of its initial idempotency key
    with 403 (never returning the revoked token or creating a duplicate), and
    re-issuing credentials via cluster re-registration clears the creation
    idempotency key so the original worker caller cannot obtain the new token."""
    creator_principal = _principal(kind="worker", principal_id=10, worker_row_id=999)
    cluster_principal = _principal(kind="cluster", principal_id=11)
    initial_payload = _payload(name=worker_name, hostname="node-rot")
    k1_headers = {workers.REGISTRATION_IDEMPOTENCY_HEADER: "key-initial-rot"}

    db_reg_env.principal = creator_principal
    async with AsyncClient(
        transport=ASGITransport(app=db_reg_env.app), base_url="http://test"
    ) as client:
        first = await client.post(
            "/v2/workers", json=initial_payload, headers=k1_headers
        )
        assert first.status_code == 200, first.text
        first_body = first.json()
        assert first_body["name"] == expected_name

        # Soft-deleting the worker's API key also invalidates K1 replay.
        async with AsyncSession(db_reg_env.engine, expire_on_commit=False) as session:
            worker_row = await Worker.one_by_id(session, first_body["id"])
            keys = await ApiKey.all_by_field(
                session, "user_id", worker_row.system_principal_id
            )
            assert len(keys) == 1
            keys[0].deleted_at = datetime.now(timezone.utc)
            session.add(keys[0])
            await session.commit()

        workers._registration_inflight.clear()
        soft_deleted_replay = await client.post(
            "/v2/workers", json=initial_payload, headers=k1_headers
        )
        assert soft_deleted_replay.status_code == 403, soft_deleted_replay.text

        # Hard-revoke the worker's API key without re-registering yet.
        async with AsyncSession(db_reg_env.engine, expire_on_commit=False) as session:
            worker_row = await Worker.one_by_id(session, first_body["id"])
            keys = await ApiKey.all_by_field(
                session, "user_id", worker_row.system_principal_id
            )
            assert len(keys) == 1
            await session.delete(keys[0])
            await session.commit()

        # Replaying K1 while revoked must fail with 403 (no dead token, no dup).
        workers._registration_inflight.clear()
        revoked_replay = await client.post(
            "/v2/workers", json=initial_payload, headers=k1_headers
        )
        assert revoked_replay.status_code == 403, revoked_replay.text
        async with AsyncSession(db_reg_env.engine) as session:
            assert len(await Worker.all(session)) == 1

        # Cluster credential re-registers the worker and mints a fresh token.
        db_reg_env.principal = cluster_principal
        rereg_payload = _payload(name=first_body["name"], hostname="node-rot")
        rereg_payload["worker_uuid"] = first_body["worker_uuid"]
        reissued = await client.post(
            "/v2/workers",
            json=rereg_payload,
            headers={workers.REGISTRATION_IDEMPOTENCY_HEADER: "key-reissue"},
        )
        assert reissued.status_code == 200, reissued.text
        reissued_body = reissued.json()
        assert reissued_body["id"] == first_body["id"]
        assert reissued_body["token"] != first_body["token"]

        async with AsyncSession(db_reg_env.engine) as session:
            rotated_row = await Worker.one_by_id(session, first_body["id"])
            assert rotated_row.registration_idempotency_key is None

        # Original worker caller still has no re-registration authority on this
        # worker and cannot replay K1 to retrieve the newly rotated token.
        db_reg_env.principal = creator_principal
        direct_rereg = await client.post("/v2/workers", json=rereg_payload)
        assert direct_rereg.status_code == 403, direct_rereg.text

        workers._registration_inflight.clear()
        post_rotation_replay = await client.post(
            "/v2/workers", json=initial_payload, headers=k1_headers
        )

    if worker_name:
        assert post_rotation_replay.status_code == 409, post_rotation_replay.text
    else:
        assert post_rotation_replay.status_code == 200, post_rotation_replay.text
        body = post_rotation_replay.json()
        assert body["id"] != first_body["id"]
        assert body["token"] != reissued_body["token"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "soft_delete", [False, True], ids=["hard-delete", "soft-delete"]
)
async def test_deleted_worker_releases_idempotency_key_and_is_not_replayed(
    db_reg_env, soft_delete
):
    """Both hard-deleting and soft-deleting a worker release the unique
    registration_idempotency_key so a subsequent registration with the same key
    creates a fresh worker without colliding on the unique index."""
    headers = {workers.REGISTRATION_IDEMPOTENCY_HEADER: "key-delete"}
    # Soft-deleted rows still hold their unique worker name until the cloud
    # controller finishes deleting them, so auto-naming isolates the
    # registration_idempotency_key unique index from the name unique constraint.
    payload = _payload(
        name="" if soft_delete else "perf-worker-del",
        hostname="node-del",
    )
    async with AsyncClient(
        transport=ASGITransport(app=db_reg_env.app), base_url="http://test"
    ) as client:
        first = await client.post("/v2/workers", json=payload, headers=headers)
        assert first.status_code == 200
        first_id = first.json()["id"]

        async with AsyncSession(db_reg_env.engine, expire_on_commit=False) as session:
            row = await Worker.one_by_id(session, first_id)
            await services.WorkerService(session).delete(row, soft=soft_delete)

        if soft_delete:
            async with AsyncSession(db_reg_env.engine) as session:
                deleted_row = await Worker.one_by_id(session, first_id)
                assert deleted_row.deleted_at is not None
                assert deleted_row.registration_idempotency_key is None

        second = await client.post("/v2/workers", json=payload, headers=headers)

    assert second.status_code == 200, second.text
    assert second.json()["worker_uuid"] != first.json()["worker_uuid"]
    second_access_key = second.json()["token"].split("_", 2)[1]
    async with AsyncSession(db_reg_env.engine) as session:
        second_row = await Worker.one_by_id(session, second.json()["id"])
        assert second_row is not None
        assert second_row.system_principal_id is not None
        principal = await Principal.one_by_id(session, second_row.system_principal_id)
        assert principal is not None
        apikeys = await ApiKey.all_by_field(session, "user_id", principal.id)
        assert any(k.access_key == second_access_key for k in apikeys)


@pytest.mark.asyncio
async def test_explicit_name_sets_worker_name_label_and_rejects_duplicates():
    """Explicitly named workers always receive the built-in worker-name label
    (without mutating the caller's labels dict) and raise AlreadyExists on
    unique-name collisions rather than renaming to '<name>-1'."""
    engine = _create_sqlite_engine()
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

        caller_labels = {"env": "prod"}
        async with AsyncSession(engine, expire_on_commit=False) as session:
            explicit = Worker(
                name="perf-worker-295",
                hostname="host-1",
                ip="192.0.2.1",
                ifname="eth0",
                port=10150,
                worker_uuid="uuid-existing",
                cluster_id=1,
                labels=caller_labels,
                status=WorkerStatus.get_default_status(),
            )
            created = await workers.retry_create_worker(
                session, explicit, allow_rename=False
            )
            await session.commit()
            assert created.labels["worker-name"] == "perf-worker-295"
            assert created.labels["env"] == "prod"
            assert "worker-name" not in caller_labels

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
async def test_retry_create_worker_recovers_from_integrity_error_with_savepoint(
    db_reg_env,
):
    """Auto-named worker collisions roll back only the nested savepoint without
    discarding earlier writes or expiring loaded ORM state in the outer
    transaction, then succeed with the next suffix."""
    async with AsyncSession(db_reg_env.engine, expire_on_commit=False) as session:
        session.add(
            Worker(
                name="node",
                hostname="node",
                ip="192.0.2.1",
                ifname="eth0",
                port=10150,
                worker_uuid="uuid-existing",
                cluster_id=100,
                labels={"worker-name": "node"},
                status=WorkerStatus.get_default_status(),
            )
        )
        await session.commit()

    async with AsyncSession(db_reg_env.engine, expire_on_commit=False) as session:
        cluster = await Cluster.one_by_id(session, 100)
        outer_marker = Principal(name="outer-tx-marker", kind=PrincipalType.SYSTEM)
        session.add(outer_marker)
        await session.flush()

        colliding = Worker(
            name="node",
            hostname="node",
            ip="192.0.2.2",
            ifname="eth0",
            port=10151,
            worker_uuid="uuid-new",
            cluster_id=100,
            labels={},
            status=WorkerStatus.get_default_status(),
        )
        created = await workers.retry_create_worker(
            session, colliding, related_names=set(), allow_rename=True
        )
        # Outer ORM state and earlier writes remain intact after savepoint rollback.
        assert cluster.name == "cluster-100"
        assert created.name == "node-1"
        await session.commit()

    async with AsyncSession(db_reg_env.engine) as session:
        marker = await Principal.one_by_field(session, "name", "outer-tx-marker")
        worker_row = await Worker.one_by_field(session, "name", "node-1")
        assert marker is not None
        assert worker_row is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["inactive", "soft-deleted"])
async def test_inactive_or_deleted_principal_rejects_idempotent_replay(
    db_reg_env, reason
):
    """Idempotent replay rejects workers whose system principal has been
    deactivated or soft-deleted, matching API authentication semantics."""
    payload = _payload(name="perf-worker-principal", hostname="node-principal")
    headers = {workers.REGISTRATION_IDEMPOTENCY_HEADER: f"key-principal-{reason}"}
    async with AsyncClient(
        transport=ASGITransport(app=db_reg_env.app), base_url="http://test"
    ) as client:
        first = await client.post("/v2/workers", json=payload, headers=headers)
        assert first.status_code == 200, first.text

        async with AsyncSession(db_reg_env.engine, expire_on_commit=False) as session:
            worker_row = await Worker.one_by_id(session, first.json()["id"])
            principal = await Principal.one_by_id(
                session, worker_row.system_principal_id
            )
            if reason == "inactive":
                principal.is_active = False
            else:
                principal.deleted_at = datetime.now(timezone.utc)
            session.add(principal)
            await session.commit()

        workers._registration_inflight.clear()
        replayed = await client.post("/v2/workers", json=payload, headers=headers)

    assert replayed.status_code == 403, replayed.text


@pytest.mark.asyncio
async def test_name_collision_recovery_does_not_open_nested_db_connection(
    monkeypatch, tmp_path
):
    """Auto-named worker collision recovery uses the active session rather than
    acquiring a second connection from the pool, so even a single-connection
    pool (pool_size=1, max_overflow=0) recovers without deadlocking."""
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{tmp_path / 'pool1.db'}",
        poolclass=AsyncAdaptedQueuePool,
        pool_size=1,
        max_overflow=0,
        pool_timeout=1,
    )

    @event.listens_for(engine.sync_engine, "connect")
    def _set_sqlite_isolation_level(dbapi_connection, _connection_record):
        dbapi_connection.isolation_level = None

    @event.listens_for(engine.sync_engine, "begin")
    def _emit_sqlite_begin(conn):
        conn.exec_driver_sql("BEGIN")

    try:
        async with engine.begin() as conn:
            for table in (
                Principal.__table__,
                ApiKey.__table__,
                Cluster.__table__,
                Worker.__table__,
                Model.__table__,
                ModelInstance.__table__,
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
            session.add(
                Worker(
                    name="node-pool",
                    hostname="node-pool",
                    ip="192.0.2.1",
                    ifname="eth0",
                    port=10150,
                    worker_uuid="uuid-existing",
                    cluster_id=100,
                    labels={"worker-name": "node-pool"},
                    status=WorkerStatus.get_default_status(),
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
            workers,
            "_hash_secret_key",
            AsyncMock(side_effect=lambda secret: f"hashed-{secret}"),
        )
        monkeypatch.setattr(workers, "get_global_config", lambda: None)
        monkeypatch.setattr(services, "delete_cache_by_key", AsyncMock())
        monkeypatch.setattr(services, "invalidate_worker_gpu_configs", AsyncMock())
        monkeypatch.setattr(active_record, "delete_cache_by_key", AsyncMock())
        monkeypatch.setattr(active_record.event_bus, "publish", AsyncMock())

        async with AsyncSession(engine, expire_on_commit=False) as session:
            colliding = Worker(
                name="node-pool",
                hostname="node-pool",
                ip="192.0.2.2",
                ifname="eth0",
                port=10151,
                worker_uuid="uuid-new",
                cluster_id=100,
                registration_idempotency_key="a" * 64,
                labels={},
                status=WorkerStatus.get_default_status(),
            )
            created = await workers.retry_create_worker(
                session, colliding, related_names=set(), allow_rename=True
            )
            await session.commit()
            assert created.name == "node-pool-1"
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_existence_check_ownership_race_replays_idempotent_worker_and_preserves_403(
    db_reg_env, monkeypatch
):
    """When a worker credential registers a new worker with
    gpustack.existence-check and a concurrent replica misses the initial
    idempotency lookup before discovering the committed worker by name, it
    replays the committed worker instead of returning 403 — while a different
    idempotency key still receives 403."""
    db_reg_env.principal = _principal(kind="worker", principal_id=10, worker_row_id=999)
    payload = WorkerCreate.model_validate(
        _payload(
            name="perf-worker-ec",
            labels={"gpustack.existence-check": "true"},
        )
    )
    req_k1 = SimpleNamespace(
        headers={workers.REGISTRATION_IDEMPOTENCY_HEADER: "key-ec-1"}
    )
    k1 = workers._extract_registration_idempotency_key(
        req_k1, 100, db_reg_env.principal, payload
    )

    first = await workers._execute_create_worker(
        db_reg_env.principal, payload, 100, idempotency_key=k1
    )

    real_find = workers._find_idempotent_worker_registration
    calls = {"n": 0}

    async def miss_first_then_find(session, cluster_id, key):
        calls["n"] += 1
        if calls["n"] == 1:
            return None
        return await real_find(session, cluster_id, key)

    monkeypatch.setattr(
        workers, "_find_idempotent_worker_registration", miss_first_then_find
    )

    replayed = await workers._execute_create_worker(
        db_reg_env.principal, payload, 100, idempotency_key=k1
    )
    assert calls["n"] == 2
    assert replayed.id == first.id
    assert replayed.worker_uuid == first.worker_uuid
    assert replayed.token == first.token

    # A different idempotency key must still be rejected with 403 Forbidden.
    req_k2 = SimpleNamespace(
        headers={workers.REGISTRATION_IDEMPOTENCY_HEADER: "key-ec-2"}
    )
    k2 = workers._extract_registration_idempotency_key(
        req_k2, 100, db_reg_env.principal, payload
    )
    from gpustack.api.exceptions import ForbiddenException

    with pytest.raises(ForbiddenException):
        await workers._execute_create_worker(
            db_reg_env.principal, payload, 100, idempotency_key=k2
        )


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
        headers={workers.REGISTRATION_IDEMPOTENCY_HEADER: "key-base-exc"}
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
