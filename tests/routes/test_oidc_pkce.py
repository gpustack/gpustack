"""Exercise the OIDC front channel and token exchange with a mock provider."""

import base64
import hashlib
import re
from http.cookies import SimpleCookie
from types import SimpleNamespace
from unittest.mock import AsyncMock
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest

from gpustack.config.config import Config
from gpustack.routes import auth


def _request(**options):
    config = Config.model_construct(
        jwt_secret_key="shared-test-key",
        oidc_client_id="client-id",
        oidc_client_secret="client-secret",
        oidc_redirect_uri="https://server.example/auth/oidc/callback",
        openid_configuration={
            "authorization_endpoint": "https://issuer.example/authorize",
            "token_endpoint": "https://issuer.example/token",
        },
        **options,
    )
    state = SimpleNamespace(
        server_config=config,
        jwt_manager=SimpleNamespace(
            create_jwt_token=lambda username, user_id=None: "session",
            expires_in_seconds=60,
        ),
    )
    return SimpleNamespace(
        app=SimpleNamespace(state=state), url=SimpleNamespace(scheme="https")
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("options", [{}, {"oidc_pkce": True}])
async def test_oidc_login_and_callback_across_replicas(monkeypatch, options):
    exchange = AsyncMock(return_value=httpx.Response(200, json={"access_token": "t"}))
    monkeypatch.setattr(httpx.AsyncClient, "request", exchange)
    monkeypatch.setattr(
        auth, "get_oidc_user_data", AsyncMock(return_value={"sub": "alice"})
    )
    monkeypatch.setattr(
        auth,
        "_resolve_or_provision_external_user",
        AsyncMock(return_value=SimpleNamespace(id=1, name="alice", is_active=True)),
    )

    login = await auth.oidc_login(_request(**options))
    params = parse_qs(urlsplit(login.headers["location"]).query)
    cookie = SimpleCookie(login.headers["set-cookie"])[auth.OIDC_STATE_COOKIE_NAME]
    assert cookie.value == params["state"][0]
    assert cookie["httponly"] and cookie["secure"]
    assert "client_secret" not in params
    assert "code_verifier" not in params

    request = _request(**options)
    request.cookies = {auth.OIDC_STATE_COOKIE_NAME: cookie.value}
    request.query_params = {"state": cookie.value, "code": "authorization-code"}
    response = await auth.oidc_callback(request, session=object())

    assert response.headers["location"] == "/"
    exchange.assert_awaited_once()
    assert exchange.await_args.args == ("POST", "https://issuer.example/token")
    data = exchange.await_args.kwargs["data"]
    assert data["client_secret"] == "client-secret"
    if not options:
        assert "code_verifier" not in data
        assert "code_challenge" not in params
        assert "code_challenge_method" not in params
        return

    verifier = data["code_verifier"]
    assert re.fullmatch(r"[A-Za-z0-9._~-]{43,128}", verifier)
    assert verifier not in str(login.headers)
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")
    assert params["code_challenge"] == [challenge]
    assert params["code_challenge_method"] == ["S256"]
    other = await auth.oidc_login(_request(**options))
    assert challenge not in other.headers["location"]


@pytest.mark.asyncio
async def test_pkce_rejects_mismatched_state_before_token_exchange(monkeypatch):
    exchange = AsyncMock()
    monkeypatch.setattr(httpx.AsyncClient, "request", exchange)
    request = _request(oidc_pkce=True)
    request.cookies = {auth.OIDC_STATE_COOKIE_NAME: "expected"}
    request.query_params = {"state": "mismatch", "code": "authorization-code"}

    response = await auth.oidc_callback(request, session=object())

    assert response.headers["location"] == auth.AUTH_FAILED_LOGIN_URL
    exchange.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("transport_error", [True, False])
async def test_token_exchange_logs_no_credentials(monkeypatch, caplog, transport_error):
    async def fail_exchange(self, method, url, data):
        message = (
            f"Invalid credentials: {data['code_verifier']} {data['client_secret']}"
        )
        if transport_error:
            raise httpx.RequestError(message)
        return httpx.Response(400, json={"error_description": message})

    monkeypatch.setattr(httpx.AsyncClient, "request", fail_exchange)
    request = _request(oidc_pkce=True)
    request.cookies = {auth.OIDC_STATE_COOKIE_NAME: "state"}
    request.query_params = {"state": "state", "code": "code"}

    response = await auth.oidc_callback(request, session=object())

    assert response.headers["location"] == auth.AUTH_FAILED_LOGIN_URL
    assert "OIDC token exchange failed" in caplog.text
    assert "Invalid credentials" not in caplog.text
    assert "client-secret" not in caplog.text
