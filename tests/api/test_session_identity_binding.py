"""Tests for session JWT user-ID binding and renewal user-state verification."""

from datetime import datetime, timedelta, timezone
import logging
import time

import jwt as pyjwt
import pytest
import pytest_asyncio
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import SQLModel
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api import exceptions, middlewares
from gpustack.api.auth import (
    SESSION_COOKIE_NAME,
    get_admin_user,
    get_current_user,
)
from gpustack.cmd.local_auth import mint_admin_jwt
from gpustack.config.config import Config
from gpustack.routes import auth as auth_route
from gpustack.routes import users as users_route
from gpustack.schemas.principals import (
    PLATFORM_PRINCIPAL_NAME,
    Principal,
    PrincipalType,
)
from gpustack.security import JWTManager, LOCAL_ADMIN_JWT_PURPOSE
from gpustack.server import cache as cache_module
from gpustack.server import db as db_module
from gpustack.server.db import get_session
from gpustack.server.passwords import set_password
from gpustack.server.services import UserService


@pytest_asyncio.fixture
async def identity_db(monkeypatch):
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)

    monkeypatch.setattr(db_module, "engine", engine)
    await cache_module.cache.clear()
    try:
        yield engine
    finally:
        await cache_module.cache.clear()
        await engine.dispose()


async def _seed_user(
    engine,
    *,
    username: str,
    password: str = "Passw0rd!",
    is_admin: bool = False,
    is_active: bool = True,
    kind: PrincipalType = PrincipalType.USER,
    deleted_at: datetime | None = None,
) -> Principal:
    async with AsyncSession(engine, expire_on_commit=False) as session:
        principal = Principal(
            name=username,
            display_name=username,
            kind=kind,
            is_admin=is_admin,
            is_active=is_active,
            deleted_at=deleted_at,
        )
        session.add(principal)
        await session.commit()
        await session.refresh(principal)
        if kind == PrincipalType.USER:
            await set_password(session, principal.id, password)
        return principal


def _build_app(tmp_path, engine, *, expire_minutes: int = 120) -> FastAPI:
    cfg = Config(
        data_dir=str(tmp_path),
        advertise_address="127.0.0.1",
        gateway_mode="disabled",
        jwt_token_expire_minutes=expire_minutes,
    )
    app = FastAPI()
    app.state.server_config = cfg
    app.state.jwt_manager = JWTManager(
        cfg.jwt_secret_key,
        expires_delta=timedelta(minutes=expire_minutes),
    )
    app.state.plugin_contexts = {}
    app.add_middleware(middlewares.RefreshTokenMiddleware)
    exceptions.register_handlers(app)
    app.include_router(auth_route.router, prefix="/auth")
    app.include_router(
        users_route.me_router,
        prefix="/v2/users",
        dependencies=[Depends(get_current_user)],
    )
    app.include_router(
        users_route.router,
        prefix="/v2/users",
        dependencies=[Depends(get_admin_user)],
    )

    async def override_session():
        async with AsyncSession(engine, expire_on_commit=False) as session:
            yield session

    app.dependency_overrides[get_session] = override_session
    return app


def _cookie_header(token: str) -> dict[str, str]:
    return {"Cookie": f"{SESSION_COOKIE_NAME}={token}"}


def _session_set_cookies(response) -> list[str]:
    return [
        header
        for header in response.headers.get_list("set-cookie")
        if header.lstrip().startswith(f"{SESSION_COOKIE_NAME}=")
    ]


@pytest.mark.asyncio
async def test_deleted_user_session_cannot_take_over_recreated_user(
    monkeypatch, tmp_path, identity_db
):
    await _seed_user(
        identity_db, username=PLATFORM_PRINCIPAL_NAME, kind=PrincipalType.ORG
    )
    admin = await _seed_user(identity_db, username="admin", is_admin=True)
    alice = await _seed_user(identity_db, username="alice", is_admin=False)
    await _seed_user(identity_db, username="bob", is_admin=False)
    app = _build_app(tmp_path, identity_db, expire_minutes=120)

    with TestClient(app, base_url="https://localhost") as client:
        alice_login = client.post(
            "/auth/login", data={"username": "alice", "password": "Passw0rd!"}
        )
        assert alice_login.status_code == 200
        alice_token = alice_login.cookies[SESSION_COOKIE_NAME]
        alice_payload = app.state.jwt_manager.decode_jwt_token(alice_token)
        assert alice_payload["sub"] == "alice"
        assert alice_payload["uid"] == alice.id

        me_resp = client.get("/v2/users/me", headers=_cookie_header(alice_token))
        assert me_resp.status_code == 200
        assert me_resp.json()["id"] == alice.id
        assert me_resp.json()["is_admin"] is False

        admin_login = client.post(
            "/auth/login", data={"username": "admin", "password": "Passw0rd!"}
        )
        assert admin_login.status_code == 200
        admin_token = admin_login.cookies[SESSION_COOKIE_NAME]
        assert app.state.jwt_manager.decode_jwt_token(admin_token)["uid"] == admin.id

        delete_resp = client.delete(
            f"/v2/users/{alice.id}", headers=_cookie_header(admin_token)
        )
        assert delete_resp.status_code == 200

        # Deleted user's cookie is rejected and never renewed even inside the
        # sliding-renewal window.
        monkeypatch.setattr(middlewares.time, "time", lambda: alice_payload["exp"] - 60)
        deleted_resp = client.get("/v2/users/me", headers=_cookie_header(alice_token))
        assert deleted_resp.status_code == 401
        assert _session_set_cookies(deleted_resp) == []

        # Recreating the same username as an admin produces a new user ID.
        recreate_resp = client.post(
            "/v2/users",
            headers=_cookie_header(admin_token),
            json={
                "username": "alice",
                "password": "NewPassw0rd!",
                "is_admin": True,
                "is_active": True,
            },
        )
        assert recreate_resp.status_code == 200
        recreated_id = recreate_resp.json()["id"]
        assert recreated_id != alice.id

        # Replaying the deleted account's session cookie must stay rejected.
        for path in ("/v2/users/me", "/v2/users"):
            replay = client.get(path, headers=_cookie_header(alice_token))
            assert replay.status_code == 401
            assert _session_set_cookies(replay) == []

        # A fresh login for the recreated account binds to the new user ID.
        new_login = client.post(
            "/auth/login", data={"username": "alice", "password": "NewPassw0rd!"}
        )
        assert new_login.status_code == 200
        new_token = new_login.cookies[SESSION_COOKIE_NAME]
        assert app.state.jwt_manager.decode_jwt_token(new_token)["uid"] == recreated_id
        assert (
            client.get("/v2/users/me", headers=_cookie_header(new_token)).json()["id"]
            == recreated_id
        )
        assert (
            client.get("/v2/users", headers=_cookie_header(new_token)).status_code
            == 200
        )


@pytest.mark.asyncio
async def test_renamed_user_session_cannot_authenticate_as_reassigned_username(
    tmp_path, identity_db
):
    await _seed_user(identity_db, username="admin", is_admin=True)
    alice = await _seed_user(identity_db, username="alice", is_admin=False)
    bob = await _seed_user(identity_db, username="bob", is_admin=True)
    app = _build_app(tmp_path, identity_db)

    with TestClient(app, base_url="https://localhost") as client:
        alice_token = client.post(
            "/auth/login", data={"username": "alice", "password": "Passw0rd!"}
        ).cookies[SESSION_COOKIE_NAME]
        admin_token = client.post(
            "/auth/login", data={"username": "admin", "password": "Passw0rd!"}
        ).cookies[SESSION_COOKIE_NAME]

        # Rename alice away and assign the username "alice" to admin bob.
        assert (
            client.put(
                f"/v2/users/{alice.id}",
                headers=_cookie_header(admin_token),
                json={"username": "alice_old"},
            ).status_code
            == 200
        )
        assert (
            client.put(
                f"/v2/users/{bob.id}",
                headers=_cookie_header(admin_token),
                json={"username": "alice"},
            ).status_code
            == 200
        )

        # Old token must neither match renamed alice nor the admin now named alice.
        assert (
            client.get("/v2/users/me", headers=_cookie_header(alice_token)).status_code
            == 401
        )
        assert (
            client.get("/v2/users", headers=_cookie_header(alice_token)).status_code
            == 401
        )


@pytest.mark.asyncio
async def test_session_jwt_rejects_missing_uid_non_user_and_soft_deleted_principals(
    tmp_path, identity_db
):
    alice = await _seed_user(identity_db, username="alice", is_admin=False)
    org = await _seed_user(identity_db, username="acme", kind=PrincipalType.ORG)
    soft_deleted = await _seed_user(
        identity_db,
        username="ghost",
        deleted_at=datetime.now(timezone.utc).replace(tzinfo=None),
    )
    app = _build_app(tmp_path, identity_db)
    jwt_manager = app.state.jwt_manager
    exp = int(time.time()) + 3600

    invalid_payloads = [
        {"sub": "alice", "exp": exp},
        {"sub": "alice", "uid": True, "exp": exp},
        {"sub": "alice", "uid": 0, "exp": exp},
        {"sub": "alice", "uid": str(alice.id), "exp": exp},
        {"sub": "alice", "uid": alice.id, "purpose": "other", "exp": exp},
        {"sub": org.name, "uid": org.id, "exp": exp},
        {"sub": soft_deleted.name, "uid": soft_deleted.id, "exp": exp},
    ]

    with TestClient(app, base_url="https://localhost") as client:
        for payload in invalid_payloads:
            token = pyjwt.encode(
                payload, jwt_manager.secret_key, algorithm=jwt_manager.algorithm
            )
            resp = client.get("/v2/users/me", headers=_cookie_header(token))
            assert resp.status_code == 401, payload
            assert _session_set_cookies(resp) == []


@pytest.mark.asyncio
async def test_local_admin_cli_jwt_requires_admin_and_never_refreshes(
    monkeypatch, tmp_path, identity_db
):
    admin = await _seed_user(identity_db, username="admin", is_admin=True)
    await _seed_user(identity_db, username="alice", is_admin=False)
    app = _build_app(tmp_path, identity_db, expire_minutes=120)
    secret = app.state.jwt_manager.secret_key

    admin_cli_token = mint_admin_jwt(secret, "admin")
    admin_payload = app.state.jwt_manager.decode_jwt_token(admin_cli_token)
    assert admin_payload["purpose"] == LOCAL_ADMIN_JWT_PURPOSE
    assert "uid" not in admin_payload

    non_admin_cli_token = mint_admin_jwt(secret, "alice")

    # Place current time inside the renewal window to confirm local CLI tokens
    # are never re-signed as browser session cookies.
    monkeypatch.setattr(middlewares.time, "time", lambda: admin_payload["exp"] - 30)

    with TestClient(app, base_url="https://localhost") as client:
        admin_resp = client.get("/v2/users/me", headers=_cookie_header(admin_cli_token))
        assert admin_resp.status_code == 200
        assert admin_resp.json()["id"] == admin.id
        assert _session_set_cookies(admin_resp) == []

        non_admin_resp = client.get(
            "/v2/users/me", headers=_cookie_header(non_admin_cli_token)
        )
        assert non_admin_resp.status_code == 401
        assert _session_set_cookies(non_admin_resp) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("mutation", ["delete", "deactivate", "rename"])
async def test_inflight_user_mutation_skips_cookie_renewal(
    tmp_path, identity_db, mutation
):
    alice = await _seed_user(identity_db, username="alice", is_admin=False)
    app = _build_app(tmp_path, identity_db, expire_minutes=120)

    @app.get("/v2/mutate-during-request")
    async def mutate_during_request(current_user=Depends(get_current_user)):
        async with AsyncSession(identity_db, expire_on_commit=False) as session:
            service = UserService(session)
            db_user = await service.get_by_id(current_user.id)
            if mutation == "delete":
                await service.delete(db_user)
            elif mutation == "deactivate":
                await service.update(db_user, {"is_active": False})
            elif mutation == "rename":
                await service.update(db_user, {"name": "alice_renamed"})
        return {"ok": True}

    expiring_token = app.state.jwt_manager.create_jwt_token(
        "alice",
        expires_delta=timedelta(minutes=5),
        user_id=alice.id,
    )

    with TestClient(app, base_url="https://localhost") as client:
        resp = client.get(
            "/v2/mutate-during-request", headers=_cookie_header(expiring_token)
        )
        assert resp.status_code == 200
        assert _session_set_cookies(resp) == []


@pytest.mark.asyncio
async def test_refresh_skips_renewal_on_user_lookup_error(
    monkeypatch, tmp_path, identity_db, caplog
):
    alice = await _seed_user(identity_db, username="alice", is_admin=False)
    app = _build_app(tmp_path, identity_db, expire_minutes=120)
    expiring_token = app.state.jwt_manager.create_jwt_token(
        "alice",
        expires_delta=timedelta(minutes=5),
        user_id=alice.id,
    )

    real_get_by_id = UserService.get_by_id
    calls = {"n": 0}

    async def flaky_get_by_id(self, user_id):
        calls["n"] += 1
        if calls["n"] == 1:
            return await real_get_by_id(self, user_id)
        raise RuntimeError("transient db error")

    monkeypatch.setattr(UserService, "get_by_id", flaky_get_by_id)

    with (
        caplog.at_level(logging.WARNING, logger="gpustack.api.middlewares"),
        TestClient(app, base_url="https://localhost") as client,
    ):
        resp = client.get("/v2/users/me", headers=_cookie_header(expiring_token))

    assert resp.status_code == 200
    assert _session_set_cookies(resp) == []
    assert "skipping renewal" in caplog.text
