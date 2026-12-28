"""Tests for session logout invalidation, cookie refresh gating, and cleanup."""

from datetime import datetime, timedelta, timezone
import logging
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import jwt as pyjwt
import pytest
import pytest_asyncio
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import SQLModel, select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack import envs
from gpustack.api import exceptions, middlewares
from gpustack.api.auth import (
    OIDC_ID_TOKEN_COOKIE_NAME,
    SESSION_COOKIE_NAME,
    SSO_LOGIN_COOKIE_NAME,
    get_current_user,
)
from gpustack.cmd.local_auth import mint_admin_jwt
from gpustack.config.config import Config
from gpustack.routes import auth as auth_route
from gpustack.schemas.principals import PrincipalType
from gpustack.schemas.revoked_sessions import RevokedSession
from gpustack.schemas.system_settings import SystemSetting
from gpustack.security import JWTManager, session_revocation_key
from gpustack.server import cache as cache_module
from gpustack.server import db as db_module
from gpustack.server.coordinator.base import EventType
from gpustack.server.db import get_session
from gpustack.server.revoked_session_cleaner import RevokedSessionCleaner
from gpustack.server.services import (
    RevokedSessionService,
    UserService,
    _HA_REVOKED_SESSION_CACHE_TTL_SECONDS,
    _revoked_session_cache_ttl,
    _upsert_revoked_session,
)


@pytest_asyncio.fixture
async def revoked_session_db(monkeypatch):
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(
            SQLModel.metadata.create_all,
            tables=[RevokedSession.__table__, SystemSetting.__table__],
        )

    monkeypatch.setattr(db_module, "engine", engine)
    await cache_module.cache.clear()
    try:
        yield engine
    finally:
        await cache_module.cache.clear()
        await engine.dispose()


def _make_test_app(monkeypatch, tmp_path, engine, *, expire_minutes: int = 120):
    user = SimpleNamespace(
        id=1,
        name="admin",
        username="admin",
        kind=PrincipalType.USER,
        deleted_at=None,
        is_admin=True,
        is_active=True,
    )
    api_key = SimpleNamespace(id=10, access_key="ak_test", scope=["*"], user_id=1)

    async def fake_authenticate_user(session, username, password):
        if username == "admin" and password == "secret":
            return user
        raise exceptions.UnauthorizedException(message="Invalid credentials")

    async def fake_get_by_username(self, username):
        return user if username == "admin" else None

    async def fake_get_by_id(self, user_id):
        return user if user_id == 1 else None

    async def fake_get_user_from_api_token(session, token):
        if token == "gpustack_ak_test_secret":
            return user, api_key
        return None, None

    monkeypatch.setattr(auth_route, "authenticate_user", fake_authenticate_user)
    monkeypatch.setattr(UserService, "get_by_username", fake_get_by_username)
    monkeypatch.setattr(UserService, "get_by_id", fake_get_by_id)
    monkeypatch.setattr(
        "gpustack.api.auth.get_user_from_api_token", fake_get_user_from_api_token
    )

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

    async def override_session():
        async with AsyncSession(engine, expire_on_commit=False) as session:
            yield session

    app.dependency_overrides[get_session] = override_session

    @app.get("/v2/users/me")
    async def users_me(current_user=Depends(get_current_user)):
        return {"id": current_user.id, "username": current_user.name}

    @app.get("/healthz")
    async def healthz():
        return {"status": "ok"}

    return app


def _cookie_header(token: str) -> dict[str, str]:
    return {"Cookie": f"{SESSION_COOKIE_NAME}={token}"}


def _session_set_cookies(response):
    return [
        header
        for header in response.headers.get_list("set-cookie")
        if header.lstrip().startswith(f"{SESSION_COOKIE_NAME}=")
    ]


@pytest.mark.asyncio
async def test_logout_invalidates_session_cookie_after_logout(
    monkeypatch, tmp_path, revoked_session_db
):
    app = _make_test_app(monkeypatch, tmp_path, revoked_session_db)

    with TestClient(app, base_url="https://localhost") as client:
        login_resp = client.post(
            "/auth/login", data={"username": "admin", "password": "secret"}
        )
        assert login_resp.status_code == 200
        cookie_value = login_resp.cookies[SESSION_COOKIE_NAME]
        payload = app.state.jwt_manager.decode_jwt_token(cookie_value)
        assert payload["sub"] == "admin"
        assert payload["sid"]

        me_before = client.get("/v2/users/me")
        assert me_before.status_code == 200

        logout_resp = client.post("/auth/logout")
        assert logout_resp.status_code == 200
        session_cookies = _session_set_cookies(logout_resp)
        assert len(session_cookies) == 1
        assert "Max-Age=0" in session_cookies[0]
        assert "HttpOnly" in session_cookies[0]
        assert "SameSite=lax" in session_cookies[0]
        assert "Secure" in session_cookies[0]

        reused_resp = client.get("/v2/users/me", headers=_cookie_header(cookie_value))
        assert reused_resp.status_code == 401
        assert _session_set_cookies(reused_resp) == []


@pytest.mark.asyncio
async def test_logout_near_expiry_does_not_reissue_cookie_and_rejects_reuse(
    monkeypatch, tmp_path, revoked_session_db
):
    app = _make_test_app(monkeypatch, tmp_path, revoked_session_db, expire_minutes=120)
    expiring_token = app.state.jwt_manager.create_jwt_token(
        "admin", expires_delta=timedelta(minutes=5), user_id=1
    )

    with TestClient(app, base_url="https://localhost") as client:
        assert (
            client.get(
                "/v2/users/me", headers=_cookie_header(expiring_token)
            ).status_code
            == 200
        )

        logout_resp = client.post(
            "/auth/logout", headers=_cookie_header(expiring_token)
        )
        assert logout_resp.status_code == 200
        session_cookies = _session_set_cookies(logout_resp)
        assert len(session_cookies) == 1
        assert "Max-Age=0" in session_cookies[0]

        reused_resp = client.get("/v2/users/me", headers=_cookie_header(expiring_token))
        assert reused_resp.status_code == 401
        assert _session_set_cookies(reused_resp) == []


@pytest.mark.asyncio
async def test_logout_revokes_only_target_session(
    monkeypatch, tmp_path, revoked_session_db
):
    app = _make_test_app(monkeypatch, tmp_path, revoked_session_db)

    with (
        TestClient(app, base_url="https://localhost") as client_a,
        TestClient(app, base_url="https://localhost") as client_b,
    ):
        login_a = client_a.post(
            "/auth/login", data={"username": "admin", "password": "secret"}
        )
        login_b = client_b.post(
            "/auth/login", data={"username": "admin", "password": "secret"}
        )
        token_a = login_a.cookies[SESSION_COOKIE_NAME]
        token_b = login_b.cookies[SESSION_COOKIE_NAME]
        assert (
            app.state.jwt_manager.decode_jwt_token(token_a)["sid"]
            != app.state.jwt_manager.decode_jwt_token(token_b)["sid"]
        )

        assert client_a.post("/auth/logout").status_code == 200

        assert (
            client_a.get("/v2/users/me", headers=_cookie_header(token_a)).status_code
            == 401
        )
        assert client_b.get("/v2/users/me").status_code == 200


@pytest.mark.asyncio
async def test_refresh_preserves_sid_and_concurrent_refresh_is_revoked_after_logout(
    monkeypatch, tmp_path, revoked_session_db
):
    app = _make_test_app(monkeypatch, tmp_path, revoked_session_db, expire_minutes=120)
    original_token = app.state.jwt_manager.create_jwt_token(
        "admin", expires_delta=timedelta(minutes=5), sid="shared-sid-1", user_id=1
    )

    with TestClient(app, base_url="https://localhost") as client:
        refreshed_resp = client.get(
            "/v2/users/me", headers=_cookie_header(original_token)
        )
        assert refreshed_resp.status_code == 200
        refreshed_token = refreshed_resp.cookies[SESSION_COOKIE_NAME]
        refreshed_payload = app.state.jwt_manager.decode_jwt_token(refreshed_token)
        assert refreshed_payload["sid"] == "shared-sid-1"
        assert refreshed_token != original_token

        # Logging out with the original token invalidates the shared sid,
        # so the refreshed sibling token is also rejected.
        logout_resp = client.post(
            "/auth/logout", headers=_cookie_header(original_token)
        )
        assert logout_resp.status_code == 200

        assert (
            client.get(
                "/v2/users/me", headers=_cookie_header(refreshed_token)
            ).status_code
            == 401
        )
        # Hitting an unauthenticated route with the revoked expiring token must
        # not issue a renewed cookie.
        health_resp = client.get("/healthz", headers=_cookie_header(original_token))
        assert health_resp.status_code == 200
        assert _session_set_cookies(health_resp) == []


@pytest.mark.asyncio
async def test_api_key_request_with_ambient_expiring_cookie_does_not_refresh_cookie(
    monkeypatch, tmp_path, revoked_session_db
):
    app = _make_test_app(monkeypatch, tmp_path, revoked_session_db, expire_minutes=120)
    expiring_token = app.state.jwt_manager.create_jwt_token(
        "admin", expires_delta=timedelta(minutes=5), user_id=1
    )

    with TestClient(app, base_url="https://localhost") as client:
        resp = client.get(
            "/v2/users/me",
            headers={
                "Authorization": "Bearer gpustack_ak_test_secret",
                **_cookie_header(expiring_token),
            },
        )
        assert resp.status_code == 200
        assert _session_set_cookies(resp) == []


@pytest.mark.asyncio
async def test_legacy_token_without_sid_revoked_on_logout_and_cli_jwt_works(
    monkeypatch, tmp_path, revoked_session_db
):
    app = _make_test_app(monkeypatch, tmp_path, revoked_session_db)
    jwt_manager = app.state.jwt_manager

    legacy_token = pyjwt.encode(
        {"sub": "admin", "uid": 1, "exp": int(time.time()) + 3600},
        jwt_manager.secret_key,
        algorithm=jwt_manager.algorithm,
    )

    with TestClient(app, base_url="https://localhost") as client:
        assert (
            client.get("/v2/users/me", headers=_cookie_header(legacy_token)).status_code
            == 200
        )
        assert (
            client.post(
                "/auth/logout", headers=_cookie_header(legacy_token)
            ).status_code
            == 200
        )
        assert (
            client.get("/v2/users/me", headers=_cookie_header(legacy_token)).status_code
            == 401
        )

        # Offline CLI admin token continues to authenticate without prior DB writes.
        cli_token = mint_admin_jwt(jwt_manager.secret_key, "admin")
        cli_resp = client.get("/v2/users/me", headers=_cookie_header(cli_token))
        assert cli_resp.status_code == 200


@pytest.mark.asyncio
@pytest.mark.parametrize("logout_with", ["legacy", "refreshed"])
async def test_legacy_token_refresh_shares_revocation_key_both_directions(
    monkeypatch, tmp_path, revoked_session_db, logout_with
):
    app = _make_test_app(monkeypatch, tmp_path, revoked_session_db, expire_minutes=120)
    jwt_manager = app.state.jwt_manager

    legacy_token = pyjwt.encode(
        {"sub": "admin", "uid": 1, "exp": int(time.time()) + 5 * 60},
        jwt_manager.secret_key,
        algorithm=jwt_manager.algorithm,
    )
    expected_key = session_revocation_key({"sub": "admin", "uid": 1}, legacy_token)

    with TestClient(app, base_url="https://localhost") as client:
        refreshed_resp = client.get(
            "/v2/users/me", headers=_cookie_header(legacy_token)
        )
        assert refreshed_resp.status_code == 200
        refreshed_token = refreshed_resp.cookies[SESSION_COOKIE_NAME]
        refreshed_payload = jwt_manager.decode_jwt_token(refreshed_token)
        assert refreshed_payload["sid"] == expected_key

        logout_token = legacy_token if logout_with == "legacy" else refreshed_token
        assert (
            client.post(
                "/auth/logout", headers=_cookie_header(logout_token)
            ).status_code
            == 200
        )

        assert (
            client.get("/v2/users/me", headers=_cookie_header(legacy_token)).status_code
            == 401
        )
        assert (
            client.get(
                "/v2/users/me", headers=_cookie_header(refreshed_token)
            ).status_code
            == 401
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "cookie_case",
    [
        "missing",
        "invalid",
        "expired",
        "missing_sub",
        "missing_uid",
        "malformed_uid",
        "unknown_purpose",
    ],
)
async def test_logout_ignores_unusable_cookies_without_db_writes(
    monkeypatch, tmp_path, revoked_session_db, cookie_case
):
    app = _make_test_app(monkeypatch, tmp_path, revoked_session_db)
    jwt_manager = app.state.jwt_manager

    headers = {}
    if cookie_case == "invalid":
        headers = _cookie_header("not-a-valid-jwt")
    elif cookie_case == "expired":
        expired = jwt_manager.create_jwt_token(
            "admin", expires_delta=timedelta(seconds=-30), user_id=1
        )
        headers = _cookie_header(expired)
    elif cookie_case == "missing_sub":
        non_session = jwt_manager.create_token({"consumer": "gpustack-1"})
        headers = _cookie_header(non_session)
    elif cookie_case == "missing_uid":
        missing_uid = pyjwt.encode(
            {"sub": "admin", "sid": "no-uid-sid", "exp": int(time.time()) + 3600},
            jwt_manager.secret_key,
            algorithm=jwt_manager.algorithm,
        )
        headers = _cookie_header(missing_uid)
    elif cookie_case == "malformed_uid":
        malformed_uid = pyjwt.encode(
            {
                "sub": "admin",
                "uid": True,
                "sid": "bad-uid-sid",
                "exp": int(time.time()) + 3600,
            },
            jwt_manager.secret_key,
            algorithm=jwt_manager.algorithm,
        )
        headers = _cookie_header(malformed_uid)
    elif cookie_case == "unknown_purpose":
        unknown_purpose = pyjwt.encode(
            {
                "sub": "admin",
                "uid": 1,
                "purpose": "other",
                "sid": "bad-purpose-sid",
                "exp": int(time.time()) + 3600,
            },
            jwt_manager.secret_key,
            algorithm=jwt_manager.algorithm,
        )
        headers = _cookie_header(unknown_purpose)

    with TestClient(app, base_url="https://localhost") as client:
        resp = client.post("/auth/logout", headers=headers)
        assert resp.status_code == 200
        for name in (
            SESSION_COOKIE_NAME,
            OIDC_ID_TOKEN_COOKIE_NAME,
            SSO_LOGIN_COOKIE_NAME,
        ):
            assert any(
                h.lstrip().startswith(f"{name}=")
                for h in resp.headers.get_list("set-cookie")
            )

    async with AsyncSession(revoked_session_db) as session:
        rows = (await session.exec(select(RevokedSession))).all()
        assert rows == []


@pytest.mark.asyncio
async def test_logout_revokes_session_when_sso_settings_are_unavailable(
    monkeypatch, tmp_path, revoked_session_db
):
    app = _make_test_app(monkeypatch, tmp_path, revoked_session_db)
    token = app.state.jwt_manager.create_jwt_token("admin", user_id=1)
    lookup = AsyncMock(side_effect=RuntimeError("settings unavailable"))
    monkeypatch.setattr(auth_route, "resolve_authentication", lookup)

    with TestClient(app, base_url="https://localhost") as client:
        response = client.post(
            "/auth/logout",
            headers={
                "Cookie": f"{SESSION_COOKIE_NAME}={token}; {SSO_LOGIN_COOKIE_NAME}=settings.1"
            },
        )
        lookup.assert_awaited_once()
        assert response.status_code == 200
        assert response.json() == {"logout_url": None}
        assert "Max-Age=0" in _session_set_cookies(response)[0]
        assert (
            client.get("/v2/users/me", headers=_cookie_header(token)).status_code == 401
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["GET", "POST"])
async def test_saml_logout_callback_revokes_session(
    monkeypatch, tmp_path, revoked_session_db, method
):
    app = _make_test_app(monkeypatch, tmp_path, revoked_session_db)
    app.state.server_config.external_auth_type = "SAML"
    saml_auth = MagicMock()
    monkeypatch.setattr(auth_route, "init_saml_auth", AsyncMock(return_value=saml_auth))

    token = app.state.jwt_manager.create_jwt_token(
        "admin", sid=f"saml-sid-{method}", user_id=1
    )

    with TestClient(
        app, base_url="https://localhost", follow_redirects=False
    ) as client:
        assert (
            client.get("/v2/users/me", headers=_cookie_header(token)).status_code == 200
        )

        resp = client.request(
            method,
            "/auth/saml/logout/callback",
            headers=_cookie_header(token),
        )
        assert resp.status_code == 307
        session_cookies = _session_set_cookies(resp)
        assert len(session_cookies) == 1
        assert "Max-Age=0" in session_cookies[0]
        assert "HttpOnly" in session_cookies[0]
        assert "Secure" in session_cookies[0]

        assert (
            client.get("/v2/users/me", headers=_cookie_header(token)).status_code == 401
        )


@pytest.mark.asyncio
async def test_revoked_session_service_cache_invalidation_and_ha_ttl(
    monkeypatch, revoked_session_db
):
    published = []

    class FakeCoordinator:
        is_distributed = True

        def subscribe(self, topic, handler):
            pass

        async def publish(self, topic, event):
            published.append((topic, event))

    service = RevokedSessionService()
    sid = "cached-session-1"

    # Prime negative cache entry.
    assert await service.is_revoked(sid) is False

    # Confirm HA TTL switches dynamically when a distributed coordinator is set.
    monkeypatch.setattr(cache_module, "_coordinator", None)
    assert _revoked_session_cache_ttl() != _HA_REVOKED_SESSION_CACHE_TTL_SECONDS
    monkeypatch.setattr(cache_module, "_coordinator", FakeCoordinator())
    assert _revoked_session_cache_ttl() == _HA_REVOKED_SESSION_CACHE_TTL_SECONDS

    now = datetime.now(timezone.utc)
    await service.revoke(sid, now + timedelta(minutes=10))
    # Idempotent repeat with longer expiration must succeed and extend expires_at.
    await service.revoke(sid, now + timedelta(minutes=30))

    assert await service.is_revoked(sid) is True
    assert any(
        topic == "cache" and event.type == EventType.DELETED
        for topic, event in published
    )

    async with AsyncSession(revoked_session_db) as session:
        row = await session.get(RevokedSession, sid)
        assert row is not None
        assert row.expires_at >= now + timedelta(minutes=29)


@pytest.mark.asyncio
async def test_revoked_session_cleanup_prunes_only_expired_rows(revoked_session_db):
    service = RevokedSessionService()
    now = datetime.now(timezone.utc)

    await service.revoke("expired-sid-1", now - timedelta(minutes=5))
    await service.revoke("expired-sid-2", now - timedelta(seconds=1))
    await service.revoke("active-sid-1", now + timedelta(minutes=30))

    deleted = await RevokedSessionCleaner().cleanup_once()
    assert deleted == 2

    async with AsyncSession(revoked_session_db) as session:
        remaining = [r.sid for r in (await session.exec(select(RevokedSession))).all()]
        assert remaining == ["active-sid-1"]
    assert await service.is_revoked("active-sid-1") is True
    assert session_revocation_key({"sid": "active-sid-1"}, "tok") == "active-sid-1"


@pytest.mark.asyncio
@pytest.mark.parametrize("existing_after_rollback", [True, False])
async def test_upsert_revoked_session_recovers_from_integrity_error(
    existing_after_rollback,
):
    now = datetime.now(timezone.utc)
    earlier = now + timedelta(minutes=5)
    later = now + timedelta(minutes=30)
    existing_row = (
        RevokedSession(sid="race-sid", expires_at=earlier)
        if existing_after_rollback
        else None
    )

    session = MagicMock()
    session.get = AsyncMock(side_effect=[None, existing_row])
    session.add = MagicMock()
    session.rollback = AsyncMock()
    session.commit = AsyncMock(
        side_effect=[
            IntegrityError("INSERT", {}, Exception("duplicate key")),
            None,
        ]
    )

    await _upsert_revoked_session(session, "race-sid", later)

    session.rollback.assert_awaited_once()
    assert session.commit.await_count == 2
    if existing_after_rollback:
        assert existing_row.expires_at == later
    else:
        assert session.add.call_count == 2
        reinserted = session.add.call_args_list[-1].args[0]
        assert isinstance(reinserted, RevokedSession)
        assert reinserted.sid == "race-sid"
        assert reinserted.expires_at == later


@pytest.mark.asyncio
async def test_upsert_revoked_session_rolls_back_on_retry_commit_failure():
    now = datetime.now(timezone.utc)
    session = MagicMock()
    session.get = AsyncMock(side_effect=[None, None])
    session.add = MagicMock()
    session.rollback = AsyncMock()
    session.commit = AsyncMock(
        side_effect=[
            IntegrityError("INSERT", {}, Exception("duplicate key")),
            RuntimeError("database unavailable"),
        ]
    )

    with pytest.raises(RuntimeError, match="database unavailable"):
        await _upsert_revoked_session(session, "fail-sid", now + timedelta(minutes=10))

    assert session.rollback.await_count == 2


@pytest.mark.asyncio
async def test_logout_clears_cookies_and_returns_500_on_revocation_failure(
    monkeypatch, tmp_path, revoked_session_db, caplog
):
    app = _make_test_app(monkeypatch, tmp_path, revoked_session_db)
    token = app.state.jwt_manager.create_jwt_token(
        "admin", sid="logout-err-sid", user_id=1
    )
    monkeypatch.setattr(
        RevokedSessionService,
        "revoke",
        AsyncMock(side_effect=RuntimeError("database unavailable")),
    )

    with (
        caplog.at_level(logging.ERROR, logger="gpustack.routes.auth"),
        TestClient(app, base_url="https://localhost") as client,
    ):
        resp = client.post(
            "/auth/logout",
            headers={
                "Cookie": (
                    f"{SESSION_COOKIE_NAME}={token}; "
                    f"{OIDC_ID_TOKEN_COOKIE_NAME}=id-tok; "
                    f"{SSO_LOGIN_COOKIE_NAME}=true"
                )
            },
        )

    assert resp.status_code == 500
    body = resp.json()
    assert body["code"] == 500
    assert body["reason"] == "InternalServerError"
    set_cookies = resp.headers.get_list("set-cookie")
    for name in (
        SESSION_COOKIE_NAME,
        OIDC_ID_TOKEN_COOKIE_NAME,
        SSO_LOGIN_COOKIE_NAME,
    ):
        matching = [h for h in set_cookies if h.lstrip().startswith(f"{name}=")]
        assert len(matching) == 1
        assert "Max-Age=0" in matching[0]
        assert "HttpOnly" in matching[0]
        assert "SameSite=lax" in matching[0]
        assert "Secure" in matching[0]
    assert "Failed to revoke session on logout" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["GET", "POST"])
async def test_saml_logout_callback_clears_cookies_and_redirects_on_revocation_failure(
    monkeypatch, tmp_path, revoked_session_db, caplog, method
):
    app = _make_test_app(monkeypatch, tmp_path, revoked_session_db)
    app.state.server_config.external_auth_type = "SAML"
    saml_auth = MagicMock()
    monkeypatch.setattr(auth_route, "init_saml_auth", AsyncMock(return_value=saml_auth))
    monkeypatch.setattr(
        RevokedSessionService,
        "revoke",
        AsyncMock(side_effect=RuntimeError("database unavailable")),
    )
    token = app.state.jwt_manager.create_jwt_token(
        "admin", sid=f"saml-err-{method}", user_id=1
    )

    with (
        caplog.at_level(logging.ERROR, logger="gpustack.routes.auth"),
        TestClient(app, base_url="https://localhost", follow_redirects=False) as client,
    ):
        resp = client.request(
            method,
            "/auth/saml/logout/callback",
            headers={
                "Cookie": (
                    f"{SESSION_COOKIE_NAME}={token}; {SSO_LOGIN_COOKIE_NAME}=true"
                )
            },
        )

    assert resp.status_code == 307
    assert resp.headers["location"] == "/"
    set_cookies = resp.headers.get_list("set-cookie")
    for name in (SESSION_COOKIE_NAME, SSO_LOGIN_COOKIE_NAME):
        matching = [h for h in set_cookies if h.lstrip().startswith(f"{name}=")]
        assert len(matching) == 1
        assert "Max-Age=0" in matching[0]
        assert "HttpOnly" in matching[0]
        assert "SameSite=lax" in matching[0]
        assert "Secure" in matching[0]
    assert "Failed to revoke session during SAML logout callback" in caplog.text


@pytest.mark.asyncio
async def test_inflight_refresh_skips_cookies_when_session_logged_out_mid_request(
    monkeypatch, tmp_path, revoked_session_db
):
    app = _make_test_app(monkeypatch, tmp_path, revoked_session_db, expire_minutes=120)
    expiring_token = app.state.jwt_manager.create_jwt_token(
        "admin", expires_delta=timedelta(minutes=5), sid="inflight-sid-1", user_id=1
    )

    @app.get("/v2/slow-auth")
    async def slow_auth(current_user=Depends(get_current_user)):
        # Simulate a concurrent logout completing before response headers are sent.
        await RevokedSessionService().revoke(
            "inflight-sid-1", datetime.now(timezone.utc) + timedelta(hours=2)
        )
        return {"id": current_user.id}

    with TestClient(app, base_url="https://localhost") as client:
        resp = client.get(
            "/v2/slow-auth",
            headers={
                "Cookie": (
                    f"{SESSION_COOKIE_NAME}={expiring_token}; "
                    f"{OIDC_ID_TOKEN_COOKIE_NAME}=id-tok; "
                    f"{SSO_LOGIN_COOKIE_NAME}=true"
                )
            },
        )

    assert resp.status_code == 200
    assert resp.headers.get_list("set-cookie") == []


@pytest.mark.asyncio
async def test_refresh_middleware_skips_renewal_on_revocation_lookup_error(
    monkeypatch, tmp_path, revoked_session_db, caplog
):
    app = _make_test_app(monkeypatch, tmp_path, revoked_session_db, expire_minutes=120)
    expiring_token = app.state.jwt_manager.create_jwt_token(
        "admin", expires_delta=timedelta(minutes=5), sid="lookup-err-sid", user_id=1
    )

    # Allow authentication to succeed, then fail during middleware renewal check.
    calls = {"n": 0}

    async def flaky_is_revoked(self, sid):
        calls["n"] += 1
        if calls["n"] == 1:
            return False
        raise RuntimeError("transient db error")

    monkeypatch.setattr(RevokedSessionService, "is_revoked", flaky_is_revoked)

    with (
        caplog.at_level(logging.WARNING, logger="gpustack.api.middlewares"),
        TestClient(app, base_url="https://localhost") as client,
    ):
        resp = client.get(
            "/v2/users/me",
            headers={
                "Cookie": (
                    f"{SESSION_COOKIE_NAME}={expiring_token}; "
                    f"{SSO_LOGIN_COOKIE_NAME}=true"
                )
            },
        )

    assert resp.status_code == 200
    assert resp.headers.get_list("set-cookie") == []
    assert "skipping renewal" in caplog.text


@pytest.mark.asyncio
async def test_logout_records_revocation_expiry_with_margin(
    monkeypatch, tmp_path, revoked_session_db
):
    app = _make_test_app(monkeypatch, tmp_path, revoked_session_db, expire_minutes=10)
    token = app.state.jwt_manager.create_jwt_token(
        "admin", expires_delta=timedelta(minutes=5), sid="margin-sid-1", user_id=1
    )
    before = datetime.now(timezone.utc)

    with TestClient(app, base_url="https://localhost") as client:
        resp = client.post("/auth/logout", headers=_cookie_header(token))
        assert resp.status_code == 200

    async with AsyncSession(revoked_session_db) as session:
        row = await session.get(RevokedSession, "margin-sid-1")
        assert row is not None
        expected_min = (
            before
            + app.state.jwt_manager.expires_delta
            + auth_route._REVOCATION_EXPIRY_MARGIN
            - timedelta(seconds=2)
        )
        assert row.expires_at >= expected_min


@pytest.mark.asyncio
async def test_external_session_rolls_back_on_non_integrity_commit_failure():
    now = datetime.now(timezone.utc)
    session = MagicMock()
    session.get = AsyncMock(return_value=None)
    session.add = MagicMock()
    session.commit = AsyncMock(side_effect=RuntimeError("connection lost"))
    session.rollback = AsyncMock()

    with pytest.raises(RuntimeError, match="connection lost"):
        await RevokedSessionService(session).revoke(
            "ext-err-sid", now + timedelta(minutes=10)
        )

    session.rollback.assert_awaited_once()

    cleanup_session = MagicMock()
    cleanup_session.exec = AsyncMock(return_value=SimpleNamespace(rowcount=0))
    cleanup_session.commit = AsyncMock(side_effect=RuntimeError("connection lost"))
    cleanup_session.rollback = AsyncMock()

    with pytest.raises(RuntimeError, match="connection lost"):
        await RevokedSessionService(cleanup_session).cleanup_expired(now=now)

    cleanup_session.rollback.assert_awaited_once()


@pytest.mark.parametrize(
    ("configured_ttl", "expected_ha_ttl"),
    [
        (5, 5),
        (600, _HA_REVOKED_SESSION_CACHE_TTL_SECONDS),
        (0, _HA_REVOKED_SESSION_CACHE_TTL_SECONDS),
        (-1, _HA_REVOKED_SESSION_CACHE_TTL_SECONDS),
    ],
)
def test_revoked_session_ha_cache_ttl_caps_to_configured_ttl(
    monkeypatch, configured_ttl, expected_ha_ttl
):
    class FakeCoordinator:
        is_distributed = True

    monkeypatch.setattr(cache_module, "_coordinator", FakeCoordinator())
    monkeypatch.setattr(envs, "SERVER_CACHE_TTL_SECONDS", configured_ttl)

    assert _revoked_session_cache_ttl() == expected_ha_ttl
