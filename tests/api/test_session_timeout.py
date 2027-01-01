import time
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

from fastapi import Request, Response
from fastapi.testclient import TestClient

from gpustack.api.auth import (
    OIDC_ID_TOKEN_COOKIE_NAME,
    SESSION_COOKIE_NAME,
    SSO_LOGIN_COOKIE_NAME,
)
from gpustack.api import middlewares
from gpustack.config.config import Config
from gpustack.routes import auth
from gpustack.schemas.principals import PrincipalType
from gpustack.server import app as server_app
from gpustack.server.db import get_session


def _build_session_app(monkeypatch, tmp_path, expire_minutes: int = 5):
    monkeypatch.setattr(server_app.ui, "register", lambda _: None)
    monkeypatch.setattr(server_app, "patch_docs", lambda *_: None)
    users = {
        1: SimpleNamespace(
            id=1,
            name="admin",
            kind=PrincipalType.USER,
            is_active=True,
            deleted_at=None,
        ),
        2: SimpleNamespace(
            id=2,
            name="sso-user",
            kind=PrincipalType.USER,
            is_active=True,
            deleted_at=None,
        ),
    }
    monkeypatch.setattr(auth, "authenticate_user", AsyncMock(return_value=users[1]))
    monkeypatch.setattr(
        auth.RevokedSessionService,
        "revoke",
        AsyncMock(return_value=None),
    )
    monkeypatch.setattr(
        middlewares.RevokedSessionService,
        "is_revoked",
        AsyncMock(return_value=False),
    )
    monkeypatch.setattr(
        middlewares.UserService,
        "get_by_id",
        AsyncMock(side_effect=lambda user_id: users.get(user_id)),
    )
    cfg = Config(
        data_dir=str(tmp_path),
        advertise_address="127.0.0.1",
        gateway_mode="disabled",
        jwt_token_expire_minutes=expire_minutes,
    )
    app = server_app.create_app(cfg)
    app.dependency_overrides[get_session] = lambda: None

    @app.get("/test-session")
    def session_probe(request: Request):
        request.state.session_authenticated = True
        return Response()

    return app


def _cookies_named(response, name: str):
    return [
        cookie
        for cookie in response.headers.get_list("set-cookie")
        if cookie.startswith(f"{name}=")
    ]


def test_session_timeout_applies_to_login_and_refresh_without_undoing_logout(
    monkeypatch, tmp_path
):
    app = _build_session_app(monkeypatch, tmp_path, expire_minutes=5)

    def assert_session_lifetime(response, started_at):
        assert response.status_code == 200
        session_cookies = _cookies_named(response, SESSION_COOKIE_NAME)
        assert len(session_cookies) == 1
        assert "Max-Age=300" in session_cookies[0]
        assert "SameSite=lax" in session_cookies[0]
        assert "Secure" in session_cookies[0]
        token = response.cookies[SESSION_COOKIE_NAME]
        payload = app.state.jwt_manager.decode_jwt_token(token)
        assert payload["sub"] == "admin"
        assert payload["uid"] == 1
        assert started_at + 300 <= payload["exp"] <= int(time.time()) + 300

    with TestClient(app, base_url="https://localhost") as client:
        started_at = int(time.time())
        login = client.post(
            "/auth/login", data={"username": "admin", "password": "test"}
        )
        assert_session_lifetime(login, started_at)

        # Fresh short-lived sessions stay outside the scaled renewal window
        # (half of 300s = 150s) and are not re-signed on every request.
        fresh_probe = client.get("/test-session")
        assert fresh_probe.status_code == 200
        assert _cookies_named(fresh_probe, SESSION_COOKIE_NAME) == []

        # Once remaining lifetime drops into the renewal window, the middleware
        # re-signs the session token with the configured lifetime.
        real_time = time.time
        monkeypatch.setattr(middlewares.time, "time", lambda: real_time() + 160)
        started_at = int(real_time())
        assert_session_lifetime(client.get("/test-session"), started_at)

        logout = client.post("/auth/logout")
        assert logout.status_code == 200
        session_cookies = _cookies_named(logout, SESSION_COOKIE_NAME)
        assert len(session_cookies) == 1
        assert "Max-Age=0" in session_cookies[0]
        assert "HttpOnly" in session_cookies[0]
        assert "SameSite=lax" in session_cookies[0]
        assert "Secure" in session_cookies[0]
        assert SESSION_COOKIE_NAME not in client.cookies


def test_session_refresh_slides_companion_sso_cookies_and_respects_logout(
    monkeypatch, tmp_path
):
    app = _build_session_app(monkeypatch, tmp_path, expire_minutes=5)
    # Issue a token already inside the 150-second renewal window.
    expiring_token = app.state.jwt_manager.create_jwt_token("sso-user", user_id=2)
    payload = app.state.jwt_manager.decode_jwt_token(expiring_token)
    real_time = time.time
    monkeypatch.setattr(middlewares.time, "time", lambda: payload["exp"] - 60)

    with TestClient(app, base_url="https://localhost") as client:
        client.cookies.set(SESSION_COOKIE_NAME, expiring_token)
        client.cookies.set(SSO_LOGIN_COOKIE_NAME, "true")
        client.cookies.set(OIDC_ID_TOKEN_COOKIE_NAME, "oidc-id-token-value")

        refreshed = client.get("/test-session")
        assert refreshed.status_code == 200
        for name in (
            SESSION_COOKIE_NAME,
            SSO_LOGIN_COOKIE_NAME,
            OIDC_ID_TOKEN_COOKIE_NAME,
        ):
            cookies = _cookies_named(refreshed, name)
            assert len(cookies) == 1
            assert "Max-Age=300" in cookies[0]
            assert "HttpOnly" in cookies[0]
            assert "SameSite=lax" in cookies[0]
            assert "Secure" in cookies[0]
        assert refreshed.cookies[SSO_LOGIN_COOKIE_NAME] == "true"
        assert refreshed.cookies[OIDC_ID_TOKEN_COOKIE_NAME] == "oidc-id-token-value"

        # Logout clears all three cookies and the middleware must not restore them.
        monkeypatch.setattr(middlewares.time, "time", lambda: real_time() + 200)
        logout = client.post("/auth/logout")
        assert logout.status_code == 200
        for name in (
            SESSION_COOKIE_NAME,
            SSO_LOGIN_COOKIE_NAME,
            OIDC_ID_TOKEN_COOKIE_NAME,
        ):
            cookies = _cookies_named(logout, name)
            assert len(cookies) == 1
            assert "Max-Age=0" in cookies[0]
            assert "HttpOnly" in cookies[0]
            assert "SameSite=lax" in cookies[0]
            assert "Secure" in cookies[0]

    # Verify default JWTManager lifetime matches Config without reading env directly.
    assert app.state.jwt_manager.expires_delta == timedelta(minutes=5)
