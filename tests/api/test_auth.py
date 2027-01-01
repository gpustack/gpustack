import asyncio
import base64
import re
import ssl
import zlib
from datetime import datetime, timedelta, timezone
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from fastapi.security import HTTPAuthorizationCredentials
from fastapi.testclient import TestClient
from starlette.datastructures import QueryParams
from gpustack.api.exceptions import register_handlers
from gpustack.api.auth import (
    GATEWAY_AUTH_TOKEN_HEADER,
    OIDC_ID_TOKEN_COOKIE_NAME,
    ProxyAuthContext,
    SESSION_COOKIE_NAME,
    SSO_LOGIN_COOKIE_NAME,
    authenticate_proxy_request_headers,
    authenticate_request,
    authorize_login,
    client_ip_getter,
    get_current_user,
    resolve_proxy_request_auth,
    worker_auth,
)
from gpustack.api.exceptions import (
    BadRequestException,
    ConflictException,
    ForbiddenException,
    InternalServerErrorException,
    UnauthorizedException,
)
from gpustack.extension import Plugin, PluginContext
from gpustack.schemas.config import GatewayModeEnum
from gpustack.schemas.principals import PrincipalType
from gpustack.security import JWTManager, LEGACY_TOKEN_ACCESS_KEY, generate_secret_key
from gpustack.schemas.users import AuthProviderEnum
from gpustack.routes import auth as auth_route
from gpustack.routes.auth import oidc_callback
from gpustack.websocket_proxy.proxy_server import _filter_headers


class DummyWorkerConfig:
    token = "registration-token"

    def get_server_url(self):
        return "http://example.com"


@pytest.mark.asyncio
async def test_get_current_user_accepts_x_api_key(monkeypatch):
    session = object()
    request = type("Request", (), {})()
    request.state = type("State", (), {})()
    request.headers = {}
    request.client = type("Client", (), {"host": "10.0.0.1"})()
    request.app = type("App", (), {})()
    request.app.state = type("State", (), {})()
    request.app.state.server_config = type("Config", (), {"gateway_mode": None})()

    expected_user = type("User", (), {"is_active": True})()
    expected_key = object()

    auth_mock = AsyncMock(return_value=(expected_user, expected_key))
    monkeypatch.setattr("gpustack.api.auth.get_user_from_api_token", auth_mock)

    @asynccontextmanager
    async def fake_async_session():
        yield session

    monkeypatch.setattr("gpustack.api.auth.async_session", fake_async_session)

    user = await get_current_user(
        request=request,
        x_api_key="sk_test_value",
    )

    auth_mock.assert_awaited_once_with(None, "sk_test_value")
    assert user is expected_user
    assert request.state.user is expected_user
    assert request.state.api_key is expected_key


@pytest.mark.asyncio
async def test_authenticate_request_reuses_provided_session(monkeypatch):
    """``authenticate_request(..., session=<provided>)`` must reuse the
    caller's session (not open a fresh one) and still populate
    ``request.state.user`` / ``request.state.api_key``. Covers the
    session-reuse path used by ``/token-auth``."""
    from gpustack.api.auth import authenticate_request

    provided_session = object()
    request = _make_request()

    expected_user = type("User", (), {"is_active": True})()
    expected_key = object()

    captured = {}

    async def fake_get_user_from_api_token(session, token):
        captured["session"] = session
        captured["token"] = token
        return expected_user, expected_key

    monkeypatch.setattr(
        "gpustack.api.auth.get_user_from_api_token", fake_get_user_from_api_token
    )

    # If a fresh session were opened, this fires — proving the provided one
    # is reused instead. (A plain object() as the session also means any
    # attempt to close it would AttributeError, so this doubles as a
    # "caller's session is not closed" assertion.)
    def _no_fresh_session(*args, **kwargs):
        raise AssertionError(
            "async_session() must not be called when a session is provided"
        )

    monkeypatch.setattr("gpustack.api.auth.async_session", _no_fresh_session)

    user = await authenticate_request(
        request, x_api_key="sk_test_value", session=provided_session
    )

    assert user is expected_user
    assert captured["session"] is provided_session
    assert captured["token"] == "sk_test_value"
    assert request.state.user is expected_user
    assert request.state.api_key is expected_key


def _principal_double(**overrides):
    from gpustack.schemas.principals import PrincipalType

    fields = {"id": 7, "is_active": True, "kind": PrincipalType.USER}
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _api_token_double(**overrides):
    fields = {
        "id": 11,
        "hashed_secret_key": "stored-hash",
        "secret_key_digest": None,
        "is_custom": False,
        "expires_at": None,
        "user_id": 7,
        "access_key": "abcd1234",
    }
    fields.update(overrides)
    return type("ApiKey", (), fields)()


class _RollbackRecordingSession:
    def __init__(self, events):
        self._events = events

    async def rollback(self):
        self._events.append("rollback")


@pytest.mark.asyncio
async def test_get_user_from_api_token_skips_verify_for_expired_key(monkeypatch):
    """An expired key must be rejected *before* the argon2 verify runs."""
    from datetime import datetime, timedelta, timezone

    from gpustack.api.auth import get_user_from_api_token

    expired = _api_token_double(
        expires_at=datetime.now(timezone.utc) - timedelta(seconds=1)
    )

    async def fake_get_by_access_key(self, candidate):
        return expired

    verify_calls = {"n": 0}

    def fake_verify(hashed, secret):
        verify_calls["n"] += 1
        return True

    monkeypatch.setattr(
        "gpustack.api.auth.APIKeyService.get_by_access_key", fake_get_by_access_key
    )
    monkeypatch.setattr("gpustack.api.auth.verify_hashed_secret", fake_verify)

    session = _RollbackRecordingSession([])
    user, api_key = await get_user_from_api_token(
        session, "gpustack_abcd1234_c11c75ed6334ea9505da4ad9"
    )

    assert user is None and api_key is None
    assert verify_calls["n"] == 0  # argon2 skipped for expired key


@pytest.mark.asyncio
async def test_get_user_from_api_token_rollback_before_verify_via_thread(monkeypatch):
    """Valid key: the pooled connection is released (``rollback``) *before*
    the argon2 verify, and the verify runs off the event loop via
    ``asyncio.to_thread``."""
    import gpustack.api.auth as auth_module
    from gpustack.api.auth import get_user_from_api_token

    events = []
    valid = _api_token_double()
    expected_user = type("User", (), {"is_active": True, "id": 7})()

    async def fake_get_by_access_key(self, candidate):
        return valid

    async def fake_get_by_id(self, user_id):
        assert user_id == 7
        return expected_user

    def fake_verify(hashed, secret):
        events.append("verify")
        assert hashed == "stored-hash"
        return True

    monkeypatch.setattr(
        "gpustack.api.auth.APIKeyService.get_by_access_key", fake_get_by_access_key
    )
    monkeypatch.setattr("gpustack.api.auth.UserService.get_by_id", fake_get_by_id)
    monkeypatch.setattr("gpustack.api.auth.verify_hashed_secret", fake_verify)

    real_to_thread = auth_module.asyncio.to_thread
    used_thread = {"n": 0}

    async def spy_to_thread(fn, *args, **kwargs):
        used_thread["n"] += 1
        return await real_to_thread(fn, *args, **kwargs)

    monkeypatch.setattr(auth_module.asyncio, "to_thread", spy_to_thread)

    session = _RollbackRecordingSession(events)
    user, api_key = await get_user_from_api_token(
        session, "gpustack_abcd1234_c11c75ed6334ea9505da4ad9"
    )

    assert user is expected_user
    assert api_key is valid
    assert events == ["rollback", "verify"]  # connection released before argon2
    assert used_thread["n"] == 1  # argon2 ran via asyncio.to_thread


@pytest.mark.asyncio
async def test_get_user_from_api_token_prefers_the_digest(monkeypatch):
    """A key that has a digest must not touch argon2 at all — that is the whole
    point of the column — and must not need a worker thread either.
    """
    import gpustack.api.auth as auth_module
    from gpustack.api.auth import get_user_from_api_token
    from gpustack.security import generate_access_key, new_secret_key_digest

    access_key = generate_access_key()
    secret_key = "c11c75ed6334ea9505da4ad9c11c75ed"
    key = _api_token_double(
        access_key=access_key,
        secret_key_digest=new_secret_key_digest(
            secret_key=secret_key, is_custom=False, access_key=access_key
        ),
    )
    expected_user = type("User", (), {"is_active": True, "id": 7})()

    async def fake_get_by_access_key(self, candidate):
        return key

    async def fake_get_by_id(self, user_id):
        return expected_user

    def fail_verify(hashed, secret):  # pragma: no cover - must never run
        raise AssertionError("argon2 must not run for a key that has a digest")

    monkeypatch.setattr(
        "gpustack.api.auth.APIKeyService.get_by_access_key", fake_get_by_access_key
    )
    monkeypatch.setattr("gpustack.api.auth.UserService.get_by_id", fake_get_by_id)
    monkeypatch.setattr("gpustack.api.auth.verify_hashed_secret", fail_verify)

    thread_calls = {"n": 0}

    async def spy_to_thread(fn, *args, **kwargs):  # pragma: no cover
        thread_calls["n"] += 1
        raise AssertionError("no thread offload needed for a fast hash")

    monkeypatch.setattr(auth_module.asyncio, "to_thread", spy_to_thread)

    user, api_key = await get_user_from_api_token(
        _RollbackRecordingSession([]), f"gpustack_{access_key}_{secret_key}"
    )

    assert user is expected_user
    assert api_key is key
    assert thread_calls["n"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("stored_access", ["", LEGACY_TOKEN_ACCESS_KEY])
async def test_standard_format_token_falls_back_to_the_legacy_cluster_row(
    monkeypatch, stored_access
):
    """A whole-token hash remains reachable through either legacy marker when
    a standard-shaped token has no row under its parsed access key."""
    from gpustack.api.auth import get_user_from_api_token
    from gpustack.security import generate_access_key, generate_secret_key

    access_key = generate_access_key()
    secret_key = generate_secret_key()
    token = f"gpustack_{access_key}_{secret_key}"
    legacy_row = _api_token_double(
        access_key=stored_access, hashed_secret_key="stored-hash"
    )
    expected_user = type("User", (), {"is_active": True, "id": 7})()

    lookups = []

    async def fake_get_by_access_key(self, candidate):
        lookups.append(candidate)
        return legacy_row if candidate == stored_access else None

    async def fake_get_by_id(self, user_id):
        return expected_user

    def fake_verify(hashed, secret):
        # The row was built from the whole token; only that plaintext matches.
        return secret == token

    monkeypatch.setattr(
        "gpustack.api.auth.APIKeyService.get_by_access_key", fake_get_by_access_key
    )
    monkeypatch.setattr("gpustack.api.auth.UserService.get_by_id", fake_get_by_id)
    monkeypatch.setattr("gpustack.api.auth.verify_hashed_secret", fake_verify)

    user, api_key = await get_user_from_api_token(_RollbackRecordingSession([]), token)

    assert user is expected_user
    assert api_key is legacy_row
    assert lookups == [access_key, LEGACY_TOKEN_ACCESS_KEY, ""]


@pytest.mark.asyncio
@pytest.mark.parametrize("stored_access", ["", LEGACY_TOKEN_ACCESS_KEY])
async def test_legacy_row_still_accepts_the_secret_portion(monkeypatch, stored_access):
    """A UUID-wrapped worker token verifies its secret against either legacy
    access-key representation."""
    from gpustack.api.auth import get_user_from_api_token

    wrapped = "gpustack_3192253c-c11c-75ed-6334-ea9505da4ad9_raw-secret"
    row = _api_token_double(access_key=stored_access, hashed_secret_key="stored-hash")
    expected_user = type("User", (), {"is_active": True, "id": 7})()

    async def fake_get_by_access_key(self, candidate):
        assert candidate in (LEGACY_TOKEN_ACCESS_KEY, "")
        return row if candidate == stored_access else None

    async def fake_get_by_id(self, user_id):
        return expected_user

    verified_plaintexts = []

    def fake_verify(hashed, secret):
        verified_plaintexts.append(secret)
        return secret == "raw-secret"

    monkeypatch.setattr(
        "gpustack.api.auth.APIKeyService.get_by_access_key", fake_get_by_access_key
    )
    monkeypatch.setattr("gpustack.api.auth.UserService.get_by_id", fake_get_by_id)
    monkeypatch.setattr("gpustack.api.auth.verify_hashed_secret", fake_verify)

    user, api_key = await get_user_from_api_token(
        _RollbackRecordingSession([]), wrapped
    )

    assert user is expected_user
    assert api_key is row
    # The secret portion matched first; the whole token was never needed.
    assert verified_plaintexts == ["raw-secret"]


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", ["opaque", "uuid-secret", "uuid-whole", "standard"])
@pytest.mark.parametrize(
    "marker_matches, marker_expired, empty_matches, empty_expired, expected_access",
    [
        (False, False, True, False, ""),
        (True, True, True, False, ""),
        (True, False, True, False, LEGACY_TOKEN_ACCESS_KEY),
        (False, False, False, False, None),
        (False, False, True, True, None),
    ],
)
async def test_coexisting_legacy_rows_verify_each_live_candidate(
    monkeypatch,
    shape,
    marker_matches,
    marker_expired,
    empty_matches,
    empty_expired,
    expected_access,
):
    """A legacy marker must not shadow another live deployment credential."""
    from gpustack.api.auth import get_user_from_api_token

    secret = "deployment-secret"
    if shape.startswith("uuid"):
        token = f"gpustack_3192253c-c11c-75ed-6334-ea9505da4ad9_{secret}"
    elif shape == "standard":
        token = f"gpustack_3192253c1f4a9b7e_{secret}"
    else:
        token = secret
    plaintext = secret if shape in ("opaque", "uuid-secret") else token
    expired_at = datetime(2000, 1, 1, tzinfo=timezone.utc)
    rows = {
        LEGACY_TOKEN_ACCESS_KEY: _api_token_double(
            id=11,
            user_id=7,
            access_key=LEGACY_TOKEN_ACCESS_KEY,
            hashed_secret_key="marker-hash",
            expires_at=expired_at if marker_expired else None,
        ),
        "": _api_token_double(
            id=12,
            user_id=8,
            access_key="",
            hashed_secret_key="empty-hash",
            expires_at=expired_at if empty_expired else None,
        ),
    }
    expected_plaintexts = {
        "marker-hash": plaintext if marker_matches else "different-secret",
        "empty-hash": plaintext if empty_matches else "different-secret",
    }
    events = []

    async def lookup(self, access_key):
        assert "rollback" not in events
        events.append(("lookup", access_key))
        return rows.get(access_key)

    def verify(hashed, presented):
        assert "rollback" in events
        assert not (hashed == "marker-hash" and marker_expired)
        assert not (hashed == "empty-hash" and empty_expired)
        events.append(("verify", hashed))
        return expected_plaintexts[hashed] == presented

    get_user = AsyncMock(side_effect=lambda user_id: _principal_double(id=user_id))
    monkeypatch.setattr("gpustack.api.auth.APIKeyService.get_by_access_key", lookup)
    monkeypatch.setattr("gpustack.api.auth.UserService.get_by_id", get_user)
    monkeypatch.setattr("gpustack.api.auth.verify_hashed_secret", verify)

    user, key = await get_user_from_api_token(_RollbackRecordingSession(events), token)

    if expected_access is None:
        assert user is None and key is None
        get_user.assert_not_awaited()
    else:
        assert key is rows[expected_access]
        assert user.id == key.user_id
        get_user.assert_awaited_once_with(user_id=key.user_id)
        if expected_access == LEGACY_TOKEN_ACCESS_KEY:
            assert ("verify", "empty-hash") not in events


@pytest.mark.asyncio
@pytest.mark.parametrize("valid", [True, False])
async def test_existing_standard_row_skips_the_empty_key_fallback(monkeypatch, valid):
    """A token whose parsed access key resolves pays no extra lookup: the
    fallback exists for misses only."""
    from gpustack.api.auth import get_user_from_api_token
    from gpustack.security import generate_access_key, generate_secret_key

    access_key = generate_access_key()
    secret_key = generate_secret_key()
    row = _api_token_double(access_key=access_key, hashed_secret_key="stored-hash")
    expected_user = type("User", (), {"is_active": True, "id": 7})()

    lookups = []

    async def fake_get_by_access_key(self, candidate):
        lookups.append(candidate)
        return row

    async def fake_get_by_id(self, user_id):
        return expected_user

    def fake_verify(hashed, secret):
        return valid and secret == secret_key

    monkeypatch.setattr(
        "gpustack.api.auth.APIKeyService.get_by_access_key", fake_get_by_access_key
    )
    monkeypatch.setattr("gpustack.api.auth.UserService.get_by_id", fake_get_by_id)
    monkeypatch.setattr("gpustack.api.auth.verify_hashed_secret", fake_verify)

    user, api_key = await get_user_from_api_token(
        _RollbackRecordingSession([]), f"gpustack_{access_key}_{secret_key}"
    )

    if valid:
        assert user is expected_user
        assert api_key is row
    else:
        assert user is None and api_key is None
    assert lookups == [access_key]


@pytest.mark.asyncio
@pytest.mark.parametrize("stored_access", ["", LEGACY_TOKEN_ACCESS_KEY])
async def test_standard_format_guess_pays_a_single_verify(monkeypatch, stored_access):
    """An invalid standard-format token reaching a deployment-token row pays
    only one argon2 verify, against the whole string."""
    from gpustack.api.auth import get_user_from_api_token
    from gpustack.security import generate_access_key, generate_secret_key

    token = f"gpustack_{generate_access_key()}_{generate_secret_key()}"
    row = _api_token_double(access_key=stored_access, hashed_secret_key="stored-hash")

    async def fake_get_by_access_key(self, candidate):
        return row if candidate == stored_access else None

    verified_plaintexts = []

    def fake_verify(hashed, secret):
        verified_plaintexts.append(secret)
        return False

    monkeypatch.setattr(
        "gpustack.api.auth.APIKeyService.get_by_access_key", fake_get_by_access_key
    )
    monkeypatch.setattr("gpustack.api.auth.verify_hashed_secret", fake_verify)

    user, api_key = await get_user_from_api_token(_RollbackRecordingSession([]), token)

    assert user is None and api_key is None
    assert verified_plaintexts == [token]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "shape", ["standard", "uuid-wrapped", "opaque", "opaque-raw", "empty-access"]
)
@pytest.mark.parametrize("valid", [True, False])
async def test_migrated_row_authenticates_the_presentation_workers_send(
    monkeypatch, shape, valid
):
    """Reader/writer agreement: the row ``_migrate_legacy_token`` builds
    (security.migrated_token_key_pair) authenticates the presentation the
    worker client actually sends for that token shape."""
    from gpustack.api.auth import get_user_from_api_token
    from gpustack.security import (
        generate_access_key,
        generate_secret_key,
        get_secret_hash,
        migrated_token_key_pair,
        new_secret_key_digest,
    )

    uuid_form = "3192253c-c11c-75ed-6334-ea9505da4ad9"
    if shape == "standard":
        config_token = f"gpustack_{generate_access_key()}_{generate_secret_key()}"
        presented = config_token
    elif shape == "uuid-wrapped":
        config_token = f"gpustack_{uuid_form}_{generate_secret_key()}"
        presented = config_token
    elif shape == "empty-access":
        config_token = "gpustack__secret"
        presented = config_token
    elif shape == "opaque-raw":
        config_token = "123456"
        presented = config_token
    else:
        config_token = "deployment-supplied-secret"
        # The worker client wraps an unprefixed token before sending it
        # (config.registration.registration_client).
        presented = f"gpustack_{uuid_form}_{config_token}"

    if not valid:
        presented += "-wrong"
    stored_access, stored_secret = migrated_token_key_pair(config_token)
    assert stored_access
    row = _api_token_double(
        access_key=stored_access,
        hashed_secret_key=get_secret_hash(stored_secret),
        secret_key_digest=new_secret_key_digest(
            secret_key=stored_secret, is_custom=False, access_key=stored_access
        ),
    )
    expected_user = type("User", (), {"is_active": True, "id": 7})()

    async def fake_get_by_access_key(self, candidate):
        return row if candidate == stored_access else None

    async def fake_get_by_id(self, user_id):
        return expected_user

    monkeypatch.setattr(
        "gpustack.api.auth.APIKeyService.get_by_access_key", fake_get_by_access_key
    )
    monkeypatch.setattr("gpustack.api.auth.UserService.get_by_id", fake_get_by_id)

    user, api_key = await get_user_from_api_token(
        _RollbackRecordingSession([]), presented
    )

    if valid:
        assert user is expected_user
        assert api_key is row
    else:
        assert user is None and api_key is None


@pytest.mark.asyncio
async def test_digest_mismatch_is_rejected_without_falling_back_to_argon2(monkeypatch):
    """Both columns derive from the same plaintext, so a digest mismatch means the
    secret is simply wrong — falling back to argon2 would only pay 30 ms to reach
    the same answer.
    """
    from gpustack.api.auth import get_user_from_api_token
    from gpustack.security import generate_access_key, new_secret_key_digest

    access_key = generate_access_key()
    key = _api_token_double(
        access_key=access_key,
        secret_key_digest=new_secret_key_digest(
            secret_key="c11c75ed6334ea9505da4ad9c11c75ed",
            is_custom=False,
            access_key=access_key,
        ),
    )

    async def fake_get_by_access_key(self, candidate):
        return key

    monkeypatch.setattr(
        "gpustack.api.auth.APIKeyService.get_by_access_key", fake_get_by_access_key
    )
    monkeypatch.setattr(
        "gpustack.api.auth.verify_hashed_secret",
        lambda hashed, secret: (_ for _ in ()).throw(
            AssertionError("no argon2 fallback on digest mismatch")
        ),
    )

    user, api_key = await get_user_from_api_token(
        _RollbackRecordingSession([]),
        f"gpustack_{access_key}_ffffffffffffffffffffffffffffffff",
    )

    assert user is None and api_key is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stored_digest",
    [
        "garbage",
        "sha256$truncated",
        "sha256$deadbeef$",
        "blake3$deadbeef$abc",  # e.g. written by a newer server
    ],
)
async def test_unusable_digest_falls_back_to_argon2(monkeypatch, stored_digest):
    """A digest this build cannot check says nothing about the secret. argon2 is
    the permanent fallback verifier, so bad column data must cost the slow path
    rather than lock a valid key out.
    """
    from gpustack.api.auth import get_user_from_api_token
    from gpustack.security import generate_access_key

    access_key = generate_access_key()
    key = _api_token_double(access_key=access_key, secret_key_digest=stored_digest)
    expected_user = type("User", (), {"is_active": True, "id": 7})()

    async def fake_get_by_access_key(self, candidate):
        return key

    async def fake_get_by_id(self, user_id):
        return expected_user

    argon2_calls = {"n": 0}

    def fake_verify(hashed, secret):
        argon2_calls["n"] += 1
        return True

    monkeypatch.setattr(
        "gpustack.api.auth.APIKeyService.get_by_access_key", fake_get_by_access_key
    )
    monkeypatch.setattr("gpustack.api.auth.UserService.get_by_id", fake_get_by_id)
    monkeypatch.setattr("gpustack.api.auth.verify_hashed_secret", fake_verify)
    # An unusable digest is non-NULL, so the ``WHERE secret_key_digest IS NULL``
    # backfill would not repair it -- assert we do not silently rewrite it either.
    scheduled = {"n": 0}
    monkeypatch.setattr(
        "gpustack.api.auth._schedule_secret_key_digest_backfill",
        lambda api_key, secret: scheduled.__setitem__("n", scheduled["n"] + 1),
    )

    user, api_key = await get_user_from_api_token(
        _RollbackRecordingSession([]),
        f"gpustack_{access_key}_c11c75ed6334ea9505da4ad9c11c75ed",
    )

    assert user is expected_user
    assert api_key is key
    assert argon2_calls["n"] == 1


@pytest.mark.asyncio
async def test_successful_argon2_verify_backfills_the_digest(monkeypatch):
    """A key created before the column converges on first use, and the write stays
    off the request path.
    """
    import gpustack.api.auth as auth_module
    from gpustack.api.auth import get_user_from_api_token
    from gpustack.security import generate_access_key

    access_key = generate_access_key()
    secret_key = "c11c75ed6334ea9505da4ad9c11c75ed"
    key = _api_token_double(access_key=access_key, secret_key_digest=None)

    async def fake_get_by_access_key(self, candidate):
        return key

    async def fake_get_by_id(self, user_id):
        return type("User", (), {"is_active": True, "id": 7})()

    monkeypatch.setattr(
        "gpustack.api.auth.APIKeyService.get_by_access_key", fake_get_by_access_key
    )
    monkeypatch.setattr("gpustack.api.auth.UserService.get_by_id", fake_get_by_id)
    monkeypatch.setattr(
        "gpustack.api.auth.verify_hashed_secret", lambda hashed, secret: True
    )

    written = []

    async def fake_backfill(api_key_id, key_access_key, digest, expected_current=None):
        written.append((api_key_id, key_access_key, digest, expected_current))
        auth_module._backfill_in_flight.discard(api_key_id)

    monkeypatch.setattr(auth_module, "_backfill_secret_key_digest", fake_backfill)
    auth_module._backfill_in_flight.clear()

    user, _ = await get_user_from_api_token(
        _RollbackRecordingSession([]), f"gpustack_{access_key}_{secret_key}"
    )
    await asyncio.sleep(0)  # let the background task run

    assert user is not None
    assert len(written) == 1
    written_id, written_access_key, written_digest, expected_current = written[0]
    assert (written_id, written_access_key) == (11, access_key)
    # NULL guard: this row predates the column, so the write must not clobber a
    # value another process may have set in the meantime.
    assert expected_current is None
    from gpustack.security import verify_secret_key_digest

    assert verify_secret_key_digest(written_digest, secret_key)


@pytest.mark.asyncio
async def test_custom_key_is_never_backfilled(monkeypatch):
    """Custom keys stay on argon2 permanently — a fast hash over a user-chosen
    secret is the one outcome this design must not produce.
    """
    import gpustack.api.auth as auth_module
    from gpustack.api.auth import get_user_from_api_token

    key = _api_token_double(
        is_custom=True,
        secret_key_digest=None,
        access_key="0123456789abcdef0123456789abcdef",
    )

    async def fake_get_by_access_key(self, candidate):
        return key

    async def fake_get_by_id(self, user_id):
        return type("User", (), {"is_active": True, "id": 7})()

    monkeypatch.setattr(
        "gpustack.api.auth.APIKeyService.get_by_access_key", fake_get_by_access_key
    )
    monkeypatch.setattr("gpustack.api.auth.UserService.get_by_id", fake_get_by_id)
    monkeypatch.setattr(
        "gpustack.api.auth.verify_hashed_secret", lambda hashed, secret: True
    )

    scheduled = []
    monkeypatch.setattr(
        auth_module,
        "_backfill_secret_key_digest",
        lambda *args: scheduled.append(args),
    )
    auth_module._backfill_in_flight.clear()

    user, _ = await get_user_from_api_token(
        _RollbackRecordingSession([]), "a-user-chosen-custom-key"
    )
    await asyncio.sleep(0)

    assert user is not None
    assert scheduled == []


def test_concurrent_verifications_schedule_one_backfill(monkeypatch):
    """The first wave after an upgrade hits the same keys repeatedly; only one
    write should be in flight per key.
    """
    import gpustack.api.auth as auth_module
    from gpustack.security import generate_access_key

    access_key = generate_access_key()
    key = _api_token_double(access_key=access_key, secret_key_digest=None)

    created = []

    class _FakeTask:
        def add_done_callback(self, _cb):
            pass

    def fake_create_task(coro):
        coro.close()  # nothing awaits it here; this test only counts schedulings
        created.append(coro)
        return _FakeTask()

    monkeypatch.setattr(auth_module.asyncio, "create_task", fake_create_task)
    auth_module._backfill_in_flight.clear()

    auth_module._schedule_secret_key_digest_backfill(
        key, "c11c75ed6334ea9505da4ad9c11c75ed"
    )
    auth_module._schedule_secret_key_digest_backfill(
        key, "c11c75ed6334ea9505da4ad9c11c75ed"
    )

    assert len(created) == 1
    auth_module._backfill_in_flight.clear()
    auth_module._backfill_tasks.clear()


def _mock_backfill_session(execute=None):
    """An ``async_session()`` stand-in whose ``execute`` is awaitable."""
    session = MagicMock()
    session.execute = execute or AsyncMock()
    session.commit = AsyncMock()
    cm = MagicMock()
    cm.__aenter__ = AsyncMock(return_value=session)
    cm.__aexit__ = AsyncMock(return_value=False)
    return cm, session


def _compiled(stmt) -> str:
    return str(stmt.compile(compile_kwargs={"literal_binds": True}))


@pytest.mark.asyncio
async def test_backfill_writes_only_the_digest_column(monkeypatch):
    """The argon2 hash must survive untouched — it is what an older version falls
    back to after a downgrade, and the two columns must keep describing the same
    plaintext. ``updated_at`` must not move either: it carries ``onupdate``, which
    fires on bulk UPDATEs, and the API sorts on it.
    """
    import gpustack.api.auth as auth_module

    cm, session = _mock_backfill_session()
    monkeypatch.setattr(auth_module, "async_session", lambda: cm)
    monkeypatch.setattr(auth_module, "delete_cache_by_key", AsyncMock())
    auth_module._backfill_in_flight.add(11)

    await auth_module._backfill_secret_key_digest(11, "abcd1234", "sha256$aa$bb")

    sql = _compiled(session.execute.await_args.args[0])
    assert "secret_key_digest='sha256$aa$bb'" in sql
    assert "hashed_secret_key" not in sql
    assert "api_keys.id = 11" in sql
    # Self-assignment, which is what keeps ``onupdate`` from restamping the row.
    assert "updated_at=api_keys.updated_at" in sql
    session.commit.assert_awaited_once()
    assert 11 not in auth_module._backfill_in_flight


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "expected_current, guard",
    [
        (None, "api_keys.secret_key_digest IS NULL"),
        ("garbage", "api_keys.secret_key_digest = 'garbage'"),
    ],
)
async def test_backfill_is_a_compare_and_set(monkeypatch, expected_current, guard):
    """Concurrent authentications of one key collapse into a single effective
    write, and a value another process wrote meanwhile is never clobbered.
    """
    import gpustack.api.auth as auth_module

    cm, session = _mock_backfill_session()
    monkeypatch.setattr(auth_module, "async_session", lambda: cm)
    monkeypatch.setattr(auth_module, "delete_cache_by_key", AsyncMock())

    await auth_module._backfill_secret_key_digest(
        11, "abcd1234", "sha256$aa$bb", expected_current=expected_current
    )

    assert guard in _compiled(session.execute.await_args.args[0])


@pytest.mark.asyncio
async def test_backfill_invalidates_the_key_the_read_path_reads(monkeypatch):
    """The one assertion that keeps the backfill from becoming a silent no-op.

    ``locked_cached`` stores under ``build_cache_key(unbound_f, *args[1:])`` while
    the invalidation passes a *bound* method. The two only agree because
    ``build_cache_key`` skips its self-stripping branch for bound methods — if
    that ever changes, every request keeps paying argon2 and rescheduling this
    backfill, with correct behaviour and no warning anywhere.
    """
    import gpustack.api.auth as auth_module
    from gpustack.server.cache import build_cache_key
    from gpustack.server.services import APIKeyService

    cm, _ = _mock_backfill_session()
    monkeypatch.setattr(auth_module, "async_session", lambda: cm)

    invalidated = []

    async def fake_delete(func, *args, **kwargs):
        invalidated.append(build_cache_key(func, *args, **kwargs))

    monkeypatch.setattr(auth_module, "delete_cache_by_key", fake_delete)

    await auth_module._backfill_secret_key_digest(11, "abcd1234", "sha256$aa$bb")

    # What ``locked_cached.decorator`` would have stored the row under.
    read_path_key = build_cache_key(APIKeyService.get_by_access_key, "abcd1234")
    assert invalidated == [read_path_key]


@pytest.mark.asyncio
async def test_backfill_failure_is_swallowed_and_releases_the_marker(monkeypatch):
    """A failed optimization must not surface anywhere, and must not cost the key
    its next attempt.
    """
    import gpustack.api.auth as auth_module

    cm, _ = _mock_backfill_session(execute=AsyncMock(side_effect=RuntimeError("no db")))
    monkeypatch.setattr(auth_module, "async_session", lambda: cm)
    monkeypatch.setattr(auth_module, "delete_cache_by_key", AsyncMock())
    auth_module._backfill_in_flight.add(11)

    await auth_module._backfill_secret_key_digest(11, "abcd1234", "sha256$aa$bb")

    assert 11 not in auth_module._backfill_in_flight


@pytest.mark.asyncio
async def test_scheduling_failure_never_reaches_the_caller(monkeypatch):
    """``get_user_from_api_token`` wraps its body in a try that raises 500, so a
    throw from scheduling would turn an already-authenticated request into an
    error over a missed optimization.
    """
    import gpustack.api.auth as auth_module
    from gpustack.security import generate_access_key

    key = _api_token_double(access_key=generate_access_key(), secret_key_digest=None)

    def boom(**kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(auth_module, "new_secret_key_digest", boom)
    auth_module._backfill_in_flight.clear()

    auth_module._schedule_secret_key_digest_backfill(
        key, "c11c75ed6334ea9505da4ad9c11c75ed"
    )

    assert auth_module._backfill_in_flight == set()


@pytest.mark.asyncio
async def test_failed_create_task_does_not_strand_the_marker(monkeypatch):
    """A stranded id would cost that key its backfill for the process's lifetime,
    since nothing else ever clears the set.
    """
    import gpustack.api.auth as auth_module
    from gpustack.security import generate_access_key

    key = _api_token_double(access_key=generate_access_key(), secret_key_digest=None)

    def failing_create_task(coro):
        coro.close()
        raise RuntimeError("no loop")

    monkeypatch.setattr(auth_module.asyncio, "create_task", failing_create_task)
    auth_module._backfill_in_flight.clear()

    auth_module._schedule_secret_key_digest_backfill(
        key, "c11c75ed6334ea9505da4ad9c11c75ed"
    )

    assert auth_module._backfill_in_flight == set()


@pytest.mark.asyncio
async def test_unusable_digest_warns_once_per_key(monkeypatch, caplog):
    """A polling worker key would otherwise repeat the same warning every request
    until the value is repaired.
    """
    import logging

    import gpustack.api.auth as auth_module
    from gpustack.api.auth import get_user_from_api_token
    from gpustack.security import generate_access_key

    access_key = generate_access_key()
    key = _api_token_double(access_key=access_key, secret_key_digest="garbage")

    async def fake_get_by_access_key(self, candidate):
        return key

    async def fake_get_by_id(self, user_id):
        return type("User", (), {"is_active": True, "id": 7})()

    monkeypatch.setattr(
        "gpustack.api.auth.APIKeyService.get_by_access_key", fake_get_by_access_key
    )
    monkeypatch.setattr("gpustack.api.auth.UserService.get_by_id", fake_get_by_id)
    monkeypatch.setattr(
        "gpustack.api.auth.verify_hashed_secret", lambda hashed, secret: True
    )
    monkeypatch.setattr(
        auth_module,
        "_schedule_secret_key_digest_backfill",
        lambda api_key, secret: None,
    )
    auth_module._warned_unusable_digest.clear()

    with caplog.at_level(logging.WARNING, logger="gpustack.api.auth"):
        for _ in range(3):
            await get_user_from_api_token(
                _RollbackRecordingSession([]),
                f"gpustack_{access_key}_c11c75ed6334ea9505da4ad9c11c75ed",
            )

    warnings = [r for r in caplog.records if "unusable secret_key_digest" in r.message]
    assert len(warnings) == 1
    auth_module._warned_unusable_digest.clear()


@pytest.mark.asyncio
async def test_get_user_from_api_token_rejects_wrong_secret(monkeypatch):
    """A key whose secret fails argon2 verification yields no user."""
    from gpustack.api.auth import get_user_from_api_token

    valid = _api_token_double()

    async def fake_get_by_access_key(self, candidate):
        return valid

    get_by_id_calls = {"n": 0}

    async def fake_get_by_id(self, user_id):
        get_by_id_calls["n"] += 1
        return type("User", (), {"is_active": True, "id": 7})()

    monkeypatch.setattr(
        "gpustack.api.auth.APIKeyService.get_by_access_key", fake_get_by_access_key
    )
    monkeypatch.setattr("gpustack.api.auth.UserService.get_by_id", fake_get_by_id)
    monkeypatch.setattr(
        "gpustack.api.auth.verify_hashed_secret", lambda hashed, secret: False
    )

    session = _RollbackRecordingSession([])
    user, api_key = await get_user_from_api_token(
        session, "gpustack_abcd1234_c11c75ed6334ea9505da4ad9"
    )

    assert user is None and api_key is None
    assert get_by_id_calls["n"] == 0  # never resolve a user for a bad secret


@pytest.mark.asyncio
async def test_worker_auth_accepts_x_api_key():
    request = type("Request", (), {})()
    request.headers = {"X-Higress-Llm-Model": "claude-sonnet"}
    request.app = type("App", (), {})()
    request.app.state = type("State", (), {})()
    request.app.state.token = "worker-token"
    request.app.state.config = DummyWorkerConfig()
    request.app.state.http_client_no_proxy = object()

    assert await worker_auth(request=request, x_api_key="worker-token") is None


@pytest.mark.asyncio
async def test_worker_auth_rejects_registration_token_and_empty_expected_token():
    request = type("Request", (), {})()
    request.headers = {}
    request.app = type("App", (), {})()
    request.app.state = type("State", (), {})()
    request.app.state.token = "worker-token"
    request.app.state.config = DummyWorkerConfig()

    with pytest.raises(UnauthorizedException):
        await worker_auth(
            request=request,
            bearer_token=HTTPAuthorizationCredentials(
                scheme="Bearer", credentials="registration-token"
            ),
        )

    with pytest.raises(UnauthorizedException):
        await worker_auth(request=request, x_api_key="registration-token")

    request.app.state.token = ""
    with pytest.raises(UnauthorizedException):
        await worker_auth(request=request, x_api_key="worker-token")


@pytest.mark.asyncio
async def test_worker_auth_rejects_missing_credentials():
    request = type("Request", (), {})()
    request.headers = {"X-Higress-Llm-Model": "claude-sonnet"}
    request.app = type("App", (), {})()
    request.app.state = type("State", (), {})()
    request.app.state.token = "worker-token"
    request.app.state.config = DummyWorkerConfig()
    request.app.state.http_client_no_proxy = object()

    with pytest.raises(UnauthorizedException):
        await worker_auth(request=request)


@pytest.mark.asyncio
async def test_get_current_user_falls_back_to_x_api_key_when_bearer_empty(
    monkeypatch,
):
    session = object()
    request = type("Request", (), {})()
    request.state = type("State", (), {})()
    request.headers = {}
    request.client = type("Client", (), {"host": "10.0.0.1"})()
    request.app = type("App", (), {})()
    request.app.state = type("State", (), {})()
    request.app.state.server_config = type("Config", (), {"gateway_mode": None})()

    expected_user = type("User", (), {"is_active": True})()
    expected_key = object()

    auth_mock = AsyncMock(return_value=(expected_user, expected_key))
    monkeypatch.setattr("gpustack.api.auth.get_user_from_api_token", auth_mock)

    @asynccontextmanager
    async def fake_async_session():
        yield session

    monkeypatch.setattr("gpustack.api.auth.async_session", fake_async_session)

    user = await get_current_user(
        request=request,
        bearer_token=HTTPAuthorizationCredentials(scheme="Bearer", credentials=""),
        x_api_key="sk_test_value",
    )

    auth_mock.assert_awaited_once_with(None, "sk_test_value")
    assert user is expected_user


@pytest.mark.asyncio
async def test_worker_auth_falls_back_to_x_api_key_when_bearer_empty():
    request = type("Request", (), {})()
    request.headers = {"X-Higress-Llm-Model": "claude-sonnet"}
    request.app = type("App", (), {})()
    request.app.state = type("State", (), {})()
    request.app.state.token = "worker-token"
    request.app.state.config = DummyWorkerConfig()
    request.app.state.http_client_no_proxy = object()

    assert (
        await worker_auth(
            request=request,
            bearer_token=HTTPAuthorizationCredentials(scheme="Bearer", credentials=""),
            x_api_key="worker-token",
        )
        is None
    )


def _make_request(headers=None, client_host="127.0.0.1"):
    request = type("Request", (), {})()
    request.state = type("State", (), {})()
    request.headers = headers or {}
    request.client = type("Client", (), {"host": client_host})()
    request.app = type("App", (), {})()
    request.app.state = type("State", (), {})()
    request.app.state.server_config = type("Config", (), {"gateway_mode": None})()
    return request


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "client_host,headers",
    [
        # Genuine local request — no longer auto-trusted.
        ("127.0.0.1", {"host": "127.0.0.1:30080"}),
        # Reverse-proxy-fronted remote attacker arriving with TCP peer 127.0.0.1.
        (
            "127.0.0.1",
            {"host": "gpustack.example.com", "x-forwarded-for": "8.8.8.8"},
        ),
        # IPv6 loopback.
        ("::1", {"host": "[::1]:30080"}),
        # External IP.
        ("10.0.0.1", {"host": "gpustack.example.com"}),
    ],
)
async def test_get_current_user_requires_credentials(monkeypatch, client_host, headers):
    # The auto-admin localhost shortcut has been removed entirely.
    # Every unauthenticated request — local, proxied, or remote — must be
    # rejected.
    request = _make_request(headers=headers, client_host=client_host)

    first_by_field = AsyncMock()
    get_by_username = AsyncMock()
    monkeypatch.setattr("gpustack.api.auth.User.first_by_field", first_by_field)
    monkeypatch.setattr(
        "gpustack.api.auth.UserService.get_by_username", get_by_username
    )

    with pytest.raises(UnauthorizedException):
        await get_current_user(request=request)
    # No DB lookup path may fire when there are no credentials.
    first_by_field.assert_not_awaited()
    get_by_username.assert_not_awaited()


@pytest.mark.asyncio
async def test_oidc_callback_uses_system_trust_store(monkeypatch):
    captured = {}

    class FakeAsyncClient:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return None

        async def request(self, method, url, data=None):
            return type(
                "Resp",
                (),
                {
                    "status_code": 200,
                    "text": '{"access_token":"token","id_token":"id"}',
                },
            )()

    request = type("Request", (), {})()
    request.app = type("App", (), {})()
    request.app.state = type("State", (), {})()
    request.app.state.server_config = type(
        "Config",
        (),
        {
            "oidc_client_id": "client-id",
            "oidc_client_secret": "client-secret",
            "oidc_pkce": False,
            "oidc_redirect_uri": "https://gpustack.example.com/auth/oidc/callback",
            "openid_configuration": {
                "token_endpoint": "https://issuer.example.com/token"
            },
            "external_auth_name": None,
            "external_auth_full_name": None,
            "external_auth_avatar_url": None,
            "external_auth_default_inactive": False,
            "external_auth_insecure_skip_tls_verify": False,
            # Group sync defaults to False; this test exercises the
            # trust-store path, not group sync.
            "external_auth_group_sync": False,
            "external_auth_groups": None,
        },
    )()
    request.app.state.jwt_manager = JWTManager(
        secret_key=generate_secret_key(), expires_delta=timedelta(minutes=7)
    )
    request.query_params = {"code": "auth-code", "state": "test-state"}
    request.cookies = {"gpustack_oidc_state": "test-state"}
    # Read by the session-cookie hardening (``secure=request.url.scheme
    # == "https"``). Pretend the inbound request was HTTPS so the
    # ``secure`` flag would have flipped on in production.
    request.url = type("URL", (), {"scheme": "https"})()

    monkeypatch.setattr("gpustack.routes.auth.httpx.AsyncClient", FakeAsyncClient)
    monkeypatch.setattr("gpustack.routes.auth.use_proxy_env_for_url", lambda url: False)
    monkeypatch.setattr(
        "gpustack.routes.auth.get_oidc_user_data",
        AsyncMock(return_value={"email": "user@example.com", "name": "Test User"}),
    )
    # Return an existing user already tagged as the OIDC source so the
    # cross-provider-takeover guard treats this as a legitimate repeat
    # login rather than a username collision from a different IdP.
    from gpustack.schemas.users import AuthProviderEnum

    existing_oidc_user = type(
        "User",
        (),
        {
            "id": 1,
            "name": "user@example.com",
            "is_active": True,
            "source": AuthProviderEnum.OIDC,
        },
    )()
    monkeypatch.setattr(
        "gpustack.routes.auth.User.first_by_fields",
        AsyncMock(return_value=existing_oidc_user),
    )

    response = await oidc_callback(request=request, session=object())

    assert response.status_code in (302, 307)
    cookies = response.headers.getlist("set-cookie")
    for name in (SESSION_COOKIE_NAME, OIDC_ID_TOKEN_COOKIE_NAME, SSO_LOGIN_COOKIE_NAME):
        cookie = next(cookie for cookie in cookies if cookie.startswith(f"{name}="))
        assert "Max-Age=420" in cookie
    assert captured["trust_env"] is False
    assert captured["timeout"] is not None
    assert isinstance(captured["verify"], ssl.SSLContext)


@pytest.mark.asyncio
async def test_legacy_server_token_principal_authenticates():
    """Pre-2.0 workers authenticate every request with Basic
    ``system/worker/<uuid>:<server-token>``. The minted in-memory
    principal must construct without tripping the schema's
    is_admin-on-non-USER guard and pass the worker / cluster gates."""
    from fastapi.security import HTTPBasicCredentials

    from gpustack.api.auth import (
        authenticate_system_principal,
        get_cluster_principal,
        get_worker_principal,
        is_server_token_principal,
    )
    from gpustack.schemas.principals import PrincipalType

    config = type("Config", (), {"token": "server-token"})()
    principal = await authenticate_system_principal(
        config,
        HTTPBasicCredentials(username="system/worker/abc", password="server-token"),
    )

    assert principal is not None
    assert principal.kind == PrincipalType.SYSTEM
    assert principal.is_admin is False
    assert principal.id is None
    assert is_server_token_principal(principal)
    assert (await get_cluster_principal(principal)) is principal
    assert (await get_worker_principal(principal)) is principal

    # Wrong password mints nothing.
    rejected = await authenticate_system_principal(
        config,
        HTTPBasicCredentials(username="system/worker/abc", password="wrong"),
    )
    assert rejected is None


@pytest.mark.asyncio
async def test_persisted_system_principal_without_links_hits_admin_gate():
    """A persisted SYSTEM principal (id set) with neither worker nor
    cluster back-reference is NOT the server-token principal and must
    fall through to the admin gate."""
    from gpustack.api.auth import get_worker_principal, is_server_token_principal
    from gpustack.api.exceptions import ForbiddenException
    from gpustack.schemas.principals import Principal, PrincipalType

    principal = Principal(name="system/worker-orphan", kind=PrincipalType.SYSTEM)
    principal.id = 123

    assert not is_server_token_principal(principal)
    with pytest.raises(ForbiddenException):
        await get_worker_principal(principal)


def test_saml_settings_signature_floor():
    """Signature floor: at least one of ``wantAssertionsSigned`` /
    ``wantMessagesSigned`` must be True after the helper resolves the
    operator's ``--saml-security``. Both defaulting to False (the
    OneLogin ship state) would let ``process_response`` admit forged
    (unsigned) assertions — the vulnerability this fix exists to
    close. Operators who already opted in to either — some IdPs sign
    only the Response, others only the Assertion — keep their choice.
    """
    config = MagicMock()

    # Operator passed no security config → toolkit ships with both
    # off; helper defaults ``wantAssertionsSigned`` on to enforce the
    # floor.
    config.saml_security = "{}"
    security = auth_route._saml_settings(config)["security"]
    assert security.get("wantAssertionsSigned") is True

    # Operator signs only the outer ``<Response>`` (some IdPs do this,
    # not the Assertion). Respect that — don't force both.
    config.saml_security = '{"wantAssertionsSigned": false, "wantMessagesSigned": true}'
    security = auth_route._saml_settings(config)["security"]
    assert security.get("wantAssertionsSigned") is False
    assert security.get("wantMessagesSigned") is True

    # Operator signs only the ``<Assertion>`` (typical Keycloak
    # setup). Respect that too.
    config.saml_security = '{"wantAssertionsSigned": true, "wantMessagesSigned": false}'
    security = auth_route._saml_settings(config)["security"]
    assert security.get("wantAssertionsSigned") is True
    assert security.get("wantMessagesSigned") is False


def test_provider_gate_allows_only_matching_active_provider():
    """The SSO routes parse attacker-supplied IdP payloads, so each must
    stay closed unless its provider is the configured active one.
    ``external_auth_type`` resolves to at most one provider, so the gate
    passes only for its own provider and rejects every other value
    (including ``None``)."""
    all_providers = (
        AuthProviderEnum.OIDC,
        AuthProviderEnum.SAML,
        AuthProviderEnum.CAS,
    )
    for guarded in all_providers:
        gate = auth_route._provider_gate(guarded)
        request = MagicMock()
        # The matching provider passes.
        request.app.state.server_config.external_auth_type = guarded
        assert gate(request, (None, request.app.state.server_config)) is None
        # Every other provider (and the unconfigured None) is rejected.
        for other in (None, *all_providers):
            if other == guarded:
                continue
            request.app.state.server_config.external_auth_type = other
            with pytest.raises(BadRequestException):
                gate(request, (None, request.app.state.server_config))


def _sso_test_client(external_auth_type) -> TestClient:
    """Mount the real auth router (prefix ``/auth``, matching production)
    on a bare app so the sub-router ``dependencies`` and ``include_router``
    wiring is exercised end-to-end over HTTP."""
    app = FastAPI()
    register_handlers(app)
    app.include_router(auth_route.router, prefix="/auth")
    app.state.server_config = SimpleNamespace(external_auth_type=external_auth_type)
    app.dependency_overrides[auth_route._auth_snapshot] = lambda: (
        None,
        app.state.server_config,
    )
    return TestClient(app)


@pytest.mark.parametrize(
    "login_path, provider",
    [
        ("/auth/oidc/login", AuthProviderEnum.OIDC),
        ("/auth/saml/login", AuthProviderEnum.SAML),
        ("/auth/cas/login", AuthProviderEnum.CAS),
    ],
)
def test_sso_login_route_gated_by_active_provider(login_path, provider):
    """Structural gating over real HTTP: each SSO route must return 400
    when ``external_auth_type`` names a different provider (or nothing).
    Asserting 400 rather than merely non-200 also catches a dropped
    ``include_router`` — an unmounted route would surface as 404."""
    for active in (
        None,
        AuthProviderEnum.OIDC,
        AuthProviderEnum.SAML,
        AuthProviderEnum.CAS,
    ):
        if active == provider:
            continue
        client = _sso_test_client(active)
        resp = client.get(login_path, follow_redirects=False)
        assert resp.status_code == 400, (login_path, active, resp.status_code)
        assert "is not configured" in resp.json()["message"]


def test_saml_unsigned_escape_hatch_detects_both_false():
    """The unsigned escape hatch flags only when *both*
    ``wantAssertionsSigned`` and ``wantMessagesSigned`` are the
    literal ``False`` from operator input — a missing key, or a
    half-opt-out, must not turn the hatch on. The callback branches
    on this to decide whether to skip signature verification, so
    correctness of the detection is security-load-bearing."""
    config = MagicMock()

    # Both explicitly False → hatch on
    config.saml_security = (
        '{"wantAssertionsSigned": false, "wantMessagesSigned": false}'
    )
    assert auth_route._saml_unsigned_escape_hatch(config) is True

    # Only one explicit False → hatch off (still hits the floor)
    config.saml_security = '{"wantAssertionsSigned": false}'
    assert auth_route._saml_unsigned_escape_hatch(config) is False

    # Missing keys → hatch off
    config.saml_security = "{}"
    assert auth_route._saml_unsigned_escape_hatch(config) is False

    # Explicit True somewhere → hatch off
    config.saml_security = '{"wantAssertionsSigned": true, "wantMessagesSigned": false}'
    assert auth_route._saml_unsigned_escape_hatch(config) is False


def test_extract_saml_attributes_unsigned_returns_nameid_and_attributes():
    """The unsigned parser must extract the same downstream shape the
    toolkit path produces (single-valued as bare string, multi-valued
    as list, plus a ``name_id`` key) so the rest of the callback runs
    unchanged."""
    xml = (
        '<samlp:Response xmlns:samlp="urn:oasis:names:tc:SAML:2.0:protocol"'
        ' xmlns:saml="urn:oasis:names:tc:SAML:2.0:assertion">'
        "<saml:Assertion><saml:Subject><saml:NameID>alice@example.com"
        "</saml:NameID></saml:Subject><saml:AttributeStatement>"
        '<saml:Attribute Name="email"><saml:AttributeValue>alice@example.com'
        "</saml:AttributeValue></saml:Attribute>"
        '<saml:Attribute Name="Role"><saml:AttributeValue>engineer'
        "</saml:AttributeValue></saml:Attribute>"
        '<saml:Attribute Name="Role"><saml:AttributeValue>admin'
        "</saml:AttributeValue></saml:Attribute>"
        "</saml:AttributeStatement></saml:Assertion></samlp:Response>"
    ).encode()
    attrs = auth_route._extract_saml_attributes_unsigned(xml)
    assert attrs["name_id"] == "alice@example.com"
    assert attrs["email"] == "alice@example.com"
    # Repeated ``<Attribute Name="Role">`` should be merged into a
    # list, matching ``allowRepeatAttributeName=True`` in the toolkit
    # path.
    assert attrs["Role"] == ["engineer", "admin"]


def test_extract_saml_attributes_unsigned_rejects_xxe():
    """Even in the unsigned escape-hatch path, the parser must not
    resolve external entities — otherwise turning signature
    verification off for local IdP tests would also open an XXE
    file-read vector."""
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        "<!DOCTYPE samlp:Response ["
        '  <!ENTITY xxe SYSTEM "file:///etc/passwd">'
        "]>"
        '<samlp:Response xmlns:samlp="urn:oasis:names:tc:SAML:2.0:protocol"'
        ' xmlns:saml="urn:oasis:names:tc:SAML:2.0:assertion">'
        "<saml:Assertion><saml:Subject><saml:NameID>&xxe;</saml:NameID>"
        "</saml:Subject></saml:Assertion></samlp:Response>"
    ).encode()
    attrs = auth_route._extract_saml_attributes_unsigned(xml)
    # No expansion happened — the parser didn't fetch /etc/passwd.
    assert "root:" not in (attrs.get("name_id") or "")
    assert "/etc/passwd" not in (attrs.get("name_id") or "")


_SAML_ENV_WRAPPER = (
    '<samlp:Response xmlns:samlp="urn:oasis:names:tc:SAML:2.0:protocol" '
    'xmlns:saml="urn:oasis:names:tc:SAML:2.0:assertion" '
    'xmlns:ds="http://www.w3.org/2000/09/xmldsig#">'
    "{signatures}"
    "<saml:Assertion>{assertion_signature}<saml:Subject>"
    "<saml:NameID>alice@example.com</saml:NameID>"
    "</saml:Subject></saml:Assertion></samlp:Response>"
)
_FAKE_SIG = "<ds:Signature><ds:SignatureValue>dummy</ds:SignatureValue></ds:Signature>"


def _saml_response_xml(*, response_signed: bool, assertion_signed: bool) -> bytes:
    return _SAML_ENV_WRAPPER.format(
        signatures=_FAKE_SIG if response_signed else "",
        assertion_signature=_FAKE_SIG if assertion_signed else "",
    ).encode()


def test_saml_settings_adapts_to_response_only_signature():
    """When Keycloak / ADFS is configured to sign the outer
    ``<Response>`` but not the inner ``<Assertion>`` (Keycloak's own
    docs describe this as valid: ``Sign Documents=On, Sign
    Assertions=Off``), the callback must ask the toolkit to require
    the message signature rather than reject with "Assertion not
    signed". Adaptive detection sets ``wantMessagesSigned`` based on
    the DOM shape of what actually arrived — no ``--saml-security``
    tweaking needed for this common config."""

    config = MagicMock()
    config.saml_security = "{}"
    xml = _saml_response_xml(response_signed=True, assertion_signed=False)
    security = auth_route._saml_settings(config, xml_bytes=xml)["security"]
    assert security.get("wantMessagesSigned") is True
    # Assertion-signed floor NOT forced in — the response *is* signed,
    # just at the outer level.
    assert security.get("wantAssertionsSigned") is not True


def test_saml_settings_adapts_to_assertion_only_signature():
    """Symmetric case: only the inner ``<Assertion>`` is signed
    (Keycloak default when ``Sign Assertions=On, Sign Documents=Off``)."""

    config = MagicMock()
    config.saml_security = "{}"
    xml = _saml_response_xml(response_signed=False, assertion_signed=True)
    security = auth_route._saml_settings(config, xml_bytes=xml)["security"]
    assert security.get("wantAssertionsSigned") is True
    assert security.get("wantMessagesSigned") is not True


def test_saml_settings_operator_explicit_wins_over_adaptive():
    """Operator strictness must not be dialled *down* by adaptive
    detection: a deployment that mandates Assertion signing (via
    ``--saml-security``) keeps that requirement even if the incoming
    response only signs the outer ``<Response>``. Better to reject a
    non-compliant IdP than silently lower the bar."""

    config = MagicMock()
    config.saml_security = '{"wantAssertionsSigned": true}'
    xml = _saml_response_xml(response_signed=True, assertion_signed=False)
    security = auth_route._saml_settings(config, xml_bytes=xml)["security"]
    assert security.get("wantAssertionsSigned") is True
    # Adaptive still added the ``wantMessagesSigned`` since the
    # Response *is* signed and the operator didn't explicitly refuse.
    assert security.get("wantMessagesSigned") is True


def test_saml_settings_unsigned_response_still_hits_floor():
    """If the DOM has neither signature and the operator didn't
    opt in either way, the floor kicks in with
    ``wantAssertionsSigned=True`` so the toolkit refuses the
    (attacker-forgeable) unsigned response."""

    config = MagicMock()
    config.saml_security = "{}"
    xml = _saml_response_xml(response_signed=False, assertion_signed=False)
    security = auth_route._saml_settings(config, xml_bytes=xml)["security"]
    assert security.get("wantAssertionsSigned") is True


def test_saml_settings_defaults_allow_repeat_attribute_name():
    """SAML allows multi-valued attributes as either repeated
    ``<AttributeValue>`` inside one ``<Attribute>`` or as multiple
    ``<Attribute Name="X">`` elements. Keycloak's default mappers
    emit the latter (role_list + role_name both write ``Role``);
    the toolkit's out-of-box strict mode rejects that. Default the
    knob on so real IdPs work without extra config; operators who
    want strict mode can opt in via ``--saml-security``."""

    config = MagicMock()

    config.saml_security = "{}"
    assert (
        auth_route._saml_settings(config)["security"]["allowRepeatAttributeName"]
        is True
    )

    # Operator explicit opt-out is respected — strict-mode
    # deployments can still catch mis-configured IdPs.
    config.saml_security = '{"allowRepeatAttributeName": false}'
    assert (
        auth_route._saml_settings(config)["security"]["allowRepeatAttributeName"]
        is False
    )


def _saml_callback_request(saml_response_b64: str, **config_overrides) -> object:
    """Build a request double for the SAML callback tests. The
    callback derives OneLogin's ``current_url`` from ``saml_sp_acs_url``,
    not from ``request.url``, so the URL fields on the request are
    only used for the ``get_data`` payload."""

    request = MagicMock()
    request.method = "POST"

    async def _form():
        return {"SAMLResponse": saml_response_b64}

    request.form = _form
    request.query_params = {}

    cfg = request.app.state.server_config
    cfg.external_auth_type = AuthProviderEnum.SAML
    cfg.saml_security = "{}"
    cfg.saml_sp_acs_url = "http://localhost:9000/auth/saml/callback"
    cfg.external_auth_name = None
    cfg.external_auth_full_name = None
    cfg.external_auth_avatar_url = None
    cfg.external_auth_default_inactive = False
    for k, v in config_overrides.items():
        setattr(cfg, k, v)
    return request


def _patch_saml_auth(monkeypatch, **auth_overrides):
    """Replace ``OneLogin_Saml2_Auth`` with a scripted fake so tests
    can exercise the callback's flow around signature validation
    without producing real signed XML. The fake returns the caller's
    scripted ``get_errors`` / ``is_authenticated`` / ``get_nameid`` /
    ``get_attributes`` values from ``process_response`` onwards."""

    fake = MagicMock()
    fake.process_response = MagicMock()
    fake.get_errors = MagicMock(return_value=auth_overrides.get("errors", []))
    fake.get_last_error_reason = MagicMock(
        return_value=auth_overrides.get("error_reason", "")
    )
    fake.is_authenticated = MagicMock(
        return_value=auth_overrides.get("authenticated", True)
    )
    fake.get_nameid = MagicMock(return_value=auth_overrides.get("nameid", ""))
    fake.get_attributes = MagicMock(return_value=auth_overrides.get("attributes", {}))
    monkeypatch.setattr(auth_route, "OneLogin_Saml2_Auth", MagicMock(return_value=fake))
    return fake


@pytest.mark.asyncio
async def test_saml_callback_rejects_when_toolkit_reports_errors(monkeypatch):
    """Signature failure surfaces via ``auth.get_errors()``. The
    callback must raise so the decorator produces an ``auth_failed``
    redirect — never mint a JWT for an unverified assertion."""

    _patch_saml_auth(
        monkeypatch,
        errors=["invalid_response"],
        error_reason="Signature validation failed",
    )
    request = _saml_callback_request("dummy-b64")

    with pytest.raises(UnauthorizedException) as exc:
        await auth_route.saml_callback.__wrapped__(request=request, session=MagicMock())
    assert "Signature validation failed" in str(exc.value.message)


@pytest.mark.asyncio
async def test_saml_callback_rejects_when_not_authenticated(monkeypatch):
    """The toolkit can complete ``process_response`` with an empty
    error list but ``is_authenticated`` still False (e.g. status
    element carries a non-Success code). Treat that the same as a
    signature failure — refuse to trust NameID / attributes."""

    _patch_saml_auth(monkeypatch, errors=[], authenticated=False)
    request = _saml_callback_request("dummy-b64")

    with pytest.raises(UnauthorizedException) as exc:
        await auth_route.saml_callback.__wrapped__(request=request, session=MagicMock())
    assert "not authenticated" in str(exc.value.message).lower()


@pytest.mark.asyncio
async def test_saml_callback_missing_configured_username_attribute_rejects(
    monkeypatch,
):
    """When the operator pins ``external_auth_name`` to a specific
    attribute and the (verified) assertion doesn't carry it, fail
    loudly at the source rather than letting ``None`` flow into the
    user resolve/create path."""

    _patch_saml_auth(
        monkeypatch,
        authenticated=True,
        nameid="alice@example.com",
        attributes={"email": ["alice@example.com"]},
    )
    # Operator pointed at ``employeeId`` — the (mocked-verified)
    # assertion above only carries ``email`` and ``name_id``.
    request = _saml_callback_request("dummy-b64", external_auth_name="employeeId")

    with pytest.raises(UnauthorizedException) as exc:
        await auth_route.saml_callback.__wrapped__(request=request, session=MagicMock())
    assert "employeeId" in str(exc.value.message)


@pytest.mark.asyncio
async def test_saml_callback_derives_current_url_from_configured_acs(monkeypatch):
    """Reverse-proxy / UI-dev-server setups routinely land the callback
    request on an internal host:port that doesn't match what Keycloak
    signed the assertion for. The toolkit's Destination check would
    then reject valid assertions — the fix is to anchor
    ``current_url`` on the operator's configured ACS URL rather than
    on ``request.url``. This test pins that behaviour: even though
    the request's ``url`` claims a different host / port / scheme,
    ``OneLogin_Saml2_Auth`` is constructed with the ACS-derived
    request_data."""

    _patch_saml_auth(
        monkeypatch,
        authenticated=True,
        nameid="alice@example.com",
        attributes={"email": ["alice@example.com"]},
    )
    captured = {}

    def _capture(req, settings):
        captured["req"] = req
        captured["settings"] = settings
        fake = MagicMock()
        fake.process_response = MagicMock()
        fake.get_errors = MagicMock(return_value=[])
        fake.is_authenticated = MagicMock(return_value=True)
        fake.get_nameid = MagicMock(return_value="alice@example.com")
        fake.get_attributes = MagicMock(return_value={"email": ["alice@example.com"]})
        return fake

    monkeypatch.setattr(auth_route, "OneLogin_Saml2_Auth", _capture)
    monkeypatch.setattr(
        auth_route,
        "_resolve_or_provision_external_user",
        AsyncMock(return_value=MagicMock()),
    )
    monkeypatch.setattr(
        auth_route, "_sync_saml_groups_if_enabled", AsyncMock(return_value=None)
    )

    request = _saml_callback_request(
        "dummy-b64",
        saml_sp_acs_url="https://gpustack.example.com:8443/auth/saml/callback",
    )
    # Whatever the *request* URL looks like (a UI dev server on 9000
    # proxying to a backend on some other port, TLS termination
    # elsewhere, ...) — the toolkit still gets the config-anchored
    # values.
    request.url.scheme = "http"
    request.url.hostname = "localhost"
    request.url.port = None
    request.url.path = "/proxied/path"

    request.app.state.jwt_manager.create_jwt_token = MagicMock(return_value="fake-jwt")

    await auth_route.saml_callback.__wrapped__(request=request, session=MagicMock())

    assert captured["req"]["http_host"] == "gpustack.example.com"
    assert captured["req"]["server_port"] == "8443"
    assert captured["req"]["https"] == "on"
    assert captured["req"]["script_name"] == "/auth/saml/callback"
    assert captured["req"]["post_data"] == {"SAMLResponse": "dummy-b64"}


@pytest.mark.asyncio
async def test_saml_callback_unsigned_escape_hatch_skips_toolkit(monkeypatch, caplog):
    """With the operator's explicit both-False opt-out, the callback
    must **not** call ``OneLogin_Saml2_Auth`` at all (its hard-coded
    "No Signature found" check would reject the unsigned response
    regardless of the ``wantX`` flags). It must instead extract
    NameID / attributes via the manual parser, log the loud warning
    on that path, and continue to JWT minting."""
    import base64
    import logging

    unsigned_xml = (
        '<samlp:Response xmlns:samlp="urn:oasis:names:tc:SAML:2.0:protocol"'
        ' xmlns:saml="urn:oasis:names:tc:SAML:2.0:assertion">'
        "<saml:Assertion><saml:Subject><saml:NameID>alice@example.com"
        "</saml:NameID></saml:Subject><saml:AttributeStatement>"
        '<saml:Attribute Name="email"><saml:AttributeValue>alice@example.com'
        "</saml:AttributeValue></saml:Attribute></saml:AttributeStatement>"
        "</saml:Assertion></samlp:Response>"
    ).encode()
    encoded = base64.b64encode(unsigned_xml).decode("ascii")

    # Make the toolkit blow up loudly if it *is* invoked — proves the
    # escape hatch path really bypassed it.
    def _fail_if_called(*args, **kwargs):
        raise AssertionError(
            "OneLogin_Saml2_Auth must not be invoked on escape-hatch path"
        )

    monkeypatch.setattr(auth_route, "OneLogin_Saml2_Auth", _fail_if_called)
    monkeypatch.setattr(
        auth_route,
        "_resolve_or_provision_external_user",
        AsyncMock(return_value=MagicMock()),
    )
    monkeypatch.setattr(
        auth_route, "_sync_saml_groups_if_enabled", AsyncMock(return_value=None)
    )

    request = _saml_callback_request(
        encoded,
        saml_security='{"wantAssertionsSigned": false, "wantMessagesSigned": false}',
    )
    request.app.state.jwt_manager.create_jwt_token = MagicMock(return_value="fake-jwt")

    with caplog.at_level(logging.WARNING, logger="gpustack.routes.auth"):
        await auth_route.saml_callback.__wrapped__(request=request, session=MagicMock())

    # Loud, unmissable warning fired on the request that took this path.
    assert any(
        "signature verification is disabled" in rec.message.lower()
        and "production" in rec.message.lower()
        for rec in caplog.records
    )


def _redirect_binding(xml: bytes, level: int = 9) -> str:
    """Encode a SAML message the HTTP-Redirect binding way: raw DEFLATE,
    then base64."""
    compressor = zlib.compressobj(level, zlib.DEFLATED, -zlib.MAX_WBITS)
    return base64.b64encode(compressor.compress(xml) + compressor.flush()).decode()


_SAML_LIMIT = auth_route.SAML_REDIRECT_MESSAGE_MAX_BYTES
# A few KiB on the wire that inflates past the limit.
_SAML_DEFLATE_BOMB = _redirect_binding(b"A" * (_SAML_LIMIT + 1))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "saml_response",
    [
        _SAML_DEFLATE_BOMB,
        # Stored (level 0) blocks inflate within the limit, but the encoded
        # message itself exceeds it.
        _redirect_binding(b"A" * (_SAML_LIMIT * 3 // 4 + 1), level=0),
    ],
    ids=["inflated-too-large", "encoded-too-large"],
)
async def test_saml_callback_get_rejects_oversized_message(monkeypatch, saml_response):
    """An oversized HTTP-Redirect SAMLResponse is refused before the
    toolkit (and any signature check) sees it, through the same
    ``auth_failed`` redirect as any other invalid response."""
    toolkit = MagicMock()
    monkeypatch.setattr(auth_route, "OneLogin_Saml2_Auth", toolkit)
    request = _saml_callback_request("")
    request.method = "GET"
    request.query_params = QueryParams({"SAMLResponse": saml_response})

    response = await auth_route.saml_callback(request=request, session=MagicMock())

    assert response.status_code == 303
    assert response.headers["location"] == auth_route.AUTH_FAILED_LOGIN_URL
    toolkit.assert_not_called()


@pytest.mark.asyncio
async def test_saml_callback_get_passes_inflated_response_to_toolkit(monkeypatch):
    xml = _saml_response_xml(response_signed=True, assertion_signed=False)
    _patch_saml_auth(monkeypatch, errors=["invalid_response"])
    request = _saml_callback_request("")
    request.method = "GET"
    request.query_params = QueryParams({"SAMLResponse": _redirect_binding(xml)})

    with pytest.raises(UnauthorizedException):
        await auth_route.saml_callback.__wrapped__(request=request, session=MagicMock())

    req = auth_route.OneLogin_Saml2_Auth.call_args.args[0]
    assert req["post_data"] == {"SAMLResponse": base64.b64encode(xml).decode()}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query,processed",
    [
        ({"SAMLResponse": _SAML_DEFLATE_BOMB}, False),
        ({"SAMLRequest": _SAML_DEFLATE_BOMB}, False),
        ({"SAMLResponse": _redirect_binding(b"<samlp:LogoutResponse/>")}, True),
        # Not DEFLATE-compressed: the toolkit falls back to the raw bytes.
        ({"SAMLResponse": base64.b64encode(b"<samlp:LogoutResponse/>").decode()}, True),
    ],
    ids=["response-bomb", "request-bomb", "deflated", "not-deflated"],
)
async def test_saml_logout_callback_bounds_redirect_message(
    monkeypatch, query, processed
):
    """python3-saml inflates SLO messages without a size limit, so an
    oversized one must never reach ``process_slo``; the local session is
    still cleared either way."""
    saml_auth = MagicMock()
    monkeypatch.setattr(auth_route, "init_saml_auth", AsyncMock(return_value=saml_auth))
    request = MagicMock()
    request.query_params = QueryParams(query)

    response = await auth_route.saml_logout_callback(request)

    assert saml_auth.process_slo.called is processed
    assert any(
        cookie.startswith(f"{SESSION_COOKIE_NAME}=")
        for cookie in response.headers.getlist("set-cookie")
    )


_SAML_LOGOUT_RESPONSE = _redirect_binding(b"<samlp:LogoutResponse/>")
_SAML_LOGOUT_REQUEST = _redirect_binding(b"<samlp:LogoutRequest/>")
_DUPLICATE_SLO_QUERIES = [
    [("SAMLResponse", _SAML_LOGOUT_RESPONSE), ("SAMLResponse", _SAML_LOGOUT_RESPONSE)],
    [("SAMLRequest", _SAML_LOGOUT_REQUEST), ("SAMLRequest", _SAML_LOGOUT_REQUEST)],
    # A single SAMLRequest is not inflated while SAMLResponse is repeated.
    [
        ("SAMLRequest", _SAML_LOGOUT_REQUEST),
        ("SAMLResponse", _SAML_LOGOUT_RESPONSE),
        ("SAMLResponse", _SAML_LOGOUT_RESPONSE),
    ],
]


@pytest.mark.parametrize(
    "query",
    _DUPLICATE_SLO_QUERIES,
    ids=["response-twice", "request-twice", "request-and-response-twice"],
)
def test_check_saml_slo_message_size_rejects_repeated_parameter(monkeypatch, query):
    """The toolkit reads only the last value of each SLO parameter, so a
    repeated one is refused before any value is inflated."""
    inflate = MagicMock()
    monkeypatch.setattr(auth_route, "inflate_data", inflate)

    with pytest.raises(BadRequestException):
        auth_route._check_saml_slo_message_size(QueryParams(query))

    inflate.assert_not_called()


@pytest.mark.asyncio
async def test_saml_logout_callback_repeated_parameter_clears_session(monkeypatch):
    init_saml_auth = AsyncMock()
    monkeypatch.setattr(auth_route, "init_saml_auth", init_saml_auth)
    request = MagicMock()
    request.query_params = QueryParams(_DUPLICATE_SLO_QUERIES[0])

    response = await auth_route.saml_logout_callback(request)

    init_saml_auth.assert_not_awaited()
    assert response.status_code == 307
    cookies = response.headers.getlist("set-cookie")
    for name in (SESSION_COOKIE_NAME, SSO_LOGIN_COOKIE_NAME):
        cookie = next(cookie for cookie in cookies if cookie.startswith(f"{name}="))
        assert "Max-Age=0" in cookie


def _build_client_ip_request(
    headers, *, gateway_mode, gateway_token="tok", trusted_proxy_cidrs=None
):
    request = type("Request", (), {})()
    request.headers = headers
    request.client = type("Client", (), {"host": "10.0.0.1"})()
    request.app = type("App", (), {})()
    request.app.state = type("State", (), {})()
    request.app.state.server_config = type(
        "Config",
        (),
        {
            "gateway_mode": gateway_mode,
            "get_derived_gateway_token": lambda self: gateway_token,
            "trusted_proxy_cidrs": trusted_proxy_cidrs,
        },
    )()
    return request


def test_client_ip_getter_ignores_x_real_ip():
    # X-Real-IP is client-forgeable end to end (nothing overwrites it at the
    # edge), so it must never win over X-Forwarded-For — the entry the edge
    # proxy appended is the only address assertion worth believing.
    request = _build_client_ip_request(
        {
            GATEWAY_AUTH_TOKEN_HEADER: "tok",
            "X-Real-IP": "1.2.3.4",
            "X-Forwarded-For": "9.9.9.9, 5.6.7.8",
        },
        gateway_mode=GatewayModeEnum.embedded,
    )

    assert client_ip_getter(request) == "5.6.7.8"


def test_client_ip_getter_ignores_spoofed_leftmost_xff():
    # Without trusted proxies the rightmost entry — the address the edge
    # proxy observed — is the answer, not the client-supplied leftmost one.
    request = _build_client_ip_request(
        {
            GATEWAY_AUTH_TOKEN_HEADER: "tok",
            "X-Forwarded-For": "192.0.2.10, 198.51.100.7",
        },
        gateway_mode=GatewayModeEnum.embedded,
    )

    assert client_ip_getter(request) == "198.51.100.7"


def test_client_ip_getter_walks_xff_through_trusted_proxies():
    # A declared trusted proxy (10.0.0.5 in 10.0.0.0/8) appended the
    # rightmost entry, so the walk continues left to the client behind it.
    request = _build_client_ip_request(
        {
            GATEWAY_AUTH_TOKEN_HEADER: "tok",
            "X-Forwarded-For": "192.0.2.10, 10.0.0.5",
        },
        gateway_mode=GatewayModeEnum.embedded,
        trusted_proxy_cidrs=["10.0.0.0/8"],
    )

    assert client_ip_getter(request) == "192.0.2.10"


def test_client_ip_getter_all_trusted_chain_falls_back_to_connection():
    # Every entry is a trusted proxy: the chain never reaches the client, so
    # the unverifiable headers are discarded in favor of the peer address.
    request = _build_client_ip_request(
        {
            GATEWAY_AUTH_TOKEN_HEADER: "tok",
            "X-Forwarded-For": "10.0.0.5, 10.0.0.6",
        },
        gateway_mode=GatewayModeEnum.embedded,
        trusted_proxy_cidrs=["10.0.0.0/8"],
    )

    assert client_ip_getter(request) == "10.0.0.1"


def test_client_ip_getter_unparseable_xff_falls_back_to_connection():
    request = _build_client_ip_request(
        {
            GATEWAY_AUTH_TOKEN_HEADER: "tok",
            "X-Forwarded-For": "garbage",
        },
        gateway_mode=GatewayModeEnum.embedded,
    )

    assert client_ip_getter(request) == "10.0.0.1"


def test_client_ip_getter_ignores_headers_without_valid_gateway_token():
    # Invalid gateway token: the forwarded IP headers must not be trusted;
    # fall back to the peer connection address.
    request = _build_client_ip_request(
        {
            GATEWAY_AUTH_TOKEN_HEADER: "wrong",
            "X-Real-IP": "1.2.3.4",
            "X-Forwarded-For": "1.1.1.1, 5.6.7.8",
        },
        gateway_mode=GatewayModeEnum.embedded,
    )

    assert client_ip_getter(request) == "10.0.0.1"


def test_client_ip_getter_ignores_headers_when_gateway_disabled():
    request = _build_client_ip_request(
        {
            GATEWAY_AUTH_TOKEN_HEADER: "tok",
            "X-Real-IP": "1.2.3.4",
        },
        gateway_mode=GatewayModeEnum.disabled,
    )

    assert client_ip_getter(request) == "10.0.0.1"


# --- Gateway-asserted identity (form B of /token-auth) ---------------------
#
# The gateway plugin verifies a generated key's secret locally and then calls
# /token-auth with the identity in a header and no credential at all. These
# cover the one thing that makes that safe: the assertion is worth nothing
# without a valid gateway token.

_GATEWAY_TOKEN = "derived-gateway-token"


def _asserted_request(headers):
    request = _make_request(headers=headers)
    request.app.state.server_config = SimpleNamespace(
        gateway_mode=GatewayModeEnum.embedded,
        get_derived_gateway_token=lambda: _GATEWAY_TOKEN,
    )
    return request


class _SessionDouble:
    """Enough of a session for the asserted-identity lookups: they only ever
    detach what they read."""

    def __init__(self):
        self.expunged = []

    def expunge(self, obj):
        self.expunged.append(obj)


def _install_key_lookups(monkeypatch, api_key=None, user=None):
    """Point both service lookups at fixed doubles, and record the calls."""
    calls = {"by_access_key": [], "by_id": [], "user": []}

    class _APIKeyService:
        def __init__(self, session):
            pass

        async def get_by_access_key(self, access_key):
            calls["by_access_key"].append(access_key)
            return api_key

    class _UserService:
        def __init__(self, session):
            pass

        async def get_by_id(self, user_id):
            calls["user"].append(user_id)
            return user

    async def _one_by_id(session, key_id):
        calls["by_id"].append(key_id)
        return api_key

    monkeypatch.setattr("gpustack.api.auth.APIKeyService", _APIKeyService)
    monkeypatch.setattr("gpustack.api.auth.UserService", _UserService)
    monkeypatch.setattr("gpustack.api.auth.ApiKey.one_by_id", _one_by_id)
    return calls


@pytest.mark.asyncio
async def test_asserted_access_key_resolves_identity(monkeypatch):
    from gpustack.api.auth import (
        GATEWAY_ASSERTED_ACCESS_KEY_HEADER,
        authenticate_gateway_asserted_identity,
    )

    api_key = _api_token_double(access_key="3192253c1f4a9b7e", deleted_at=None)
    expected_user = _principal_double()
    calls = _install_key_lookups(monkeypatch, api_key=api_key, user=expected_user)

    request = _asserted_request(
        {
            GATEWAY_AUTH_TOKEN_HEADER: _GATEWAY_TOKEN,
            GATEWAY_ASSERTED_ACCESS_KEY_HEADER: "3192253c1f4a9b7e",
        }
    )

    user, key = await authenticate_gateway_asserted_identity(request, _SessionDouble())

    assert user is expected_user
    assert key is api_key
    assert calls["by_access_key"] == ["3192253c1f4a9b7e"]
    # Downstream authorization (inference_scope, model_allowed_for_user) reads
    # the key off request.state, exactly as the credential path leaves it.
    assert request.state.user is expected_user
    assert request.state.api_key is api_key


@pytest.mark.asyncio
async def test_a_system_principal_is_never_accepted_as_asserted(monkeypatch):
    """The gateway keeps SYSTEM keys out of its tables because one of them --
    the cluster registration token -- is what ai-proxy puts into Authorization
    on every fallback trip. If one leaked in, the plugin would authenticate
    that credential as the system identity and assert it here. Refusing it on
    this side means a lapse over there cannot escalate to the platform's own
    subject."""
    from gpustack.api.auth import (
        GATEWAY_ASSERTED_ACCESS_KEY_HEADER,
        authenticate_gateway_asserted_identity,
    )
    from gpustack.schemas.principals import PrincipalType

    api_key = _api_token_double(access_key="3192253c1f4a9b7e", deleted_at=None)
    _install_key_lookups(
        monkeypatch,
        api_key=api_key,
        user=_principal_double(kind=PrincipalType.SYSTEM),
    )

    request = _asserted_request(
        {
            GATEWAY_AUTH_TOKEN_HEADER: _GATEWAY_TOKEN,
            GATEWAY_ASSERTED_ACCESS_KEY_HEADER: "3192253c1f4a9b7e",
        }
    )

    assert await authenticate_gateway_asserted_identity(request, _SessionDouble()) == (
        None,
        None,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "key_ref", ["not-an-id", "99999999999999999999", "0", "-1", ""]
)
async def test_an_unusable_key_ref_is_ignored_rather_than_queried(monkeypatch, key_ref):
    """api_keys.id is a 32-bit serial, so an oversized value parses fine as a
    Python int and only fails at the driver -- as a DataError this endpoint
    would surface as a 500. Range is part of "is this a key ref"."""
    from gpustack.api.auth import (
        GATEWAY_ASSERTED_KEY_REF_HEADER,
        authenticate_gateway_asserted_identity,
    )

    calls = _install_key_lookups(monkeypatch, api_key=None, user=None)

    request = _asserted_request(
        {
            GATEWAY_AUTH_TOKEN_HEADER: _GATEWAY_TOKEN,
            GATEWAY_ASSERTED_KEY_REF_HEADER: key_ref,
        }
    )

    assert await authenticate_gateway_asserted_identity(request, _SessionDouble()) == (
        None,
        None,
    )
    assert not calls["by_id"], "an unusable ref must not reach the database"


@pytest.mark.asyncio
async def test_asserted_key_ref_resolves_identity(monkeypatch):
    from gpustack.api.auth import (
        GATEWAY_ASSERTED_KEY_REF_HEADER,
        authenticate_gateway_asserted_identity,
    )

    api_key = _api_token_double(id=58, is_custom=True, deleted_at=None)
    expected_user = _principal_double()
    calls = _install_key_lookups(monkeypatch, api_key=api_key, user=expected_user)

    request = _asserted_request(
        {
            GATEWAY_AUTH_TOKEN_HEADER: _GATEWAY_TOKEN,
            GATEWAY_ASSERTED_KEY_REF_HEADER: "58",
        }
    )

    user, key = await authenticate_gateway_asserted_identity(request, _SessionDouble())

    assert (user, key) == (expected_user, api_key)
    assert calls["by_id"] == [58]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "gateway_token",
    [None, "not-the-derived-token"],
    ids=["missing", "wrong"],
)
async def test_asserted_identity_needs_a_valid_gateway_token(
    monkeypatch, gateway_token
):
    """A client naming an access_key gets nothing -- the request falls through
    to ordinary credential authentication. Without this the assertion would be
    a self-service identity header, and authentication no longer happens
    anywhere behind it."""
    from gpustack.api.auth import (
        GATEWAY_ASSERTED_ACCESS_KEY_HEADER,
        authenticate_gateway_asserted_identity,
    )

    api_key = _api_token_double(deleted_at=None)
    calls = _install_key_lookups(
        monkeypatch, api_key=api_key, user=SimpleNamespace(id=7, is_active=True)
    )

    headers = {GATEWAY_ASSERTED_ACCESS_KEY_HEADER: "3192253c1f4a9b7e"}
    if gateway_token is not None:
        headers[GATEWAY_AUTH_TOKEN_HEADER] = gateway_token
    request = _asserted_request(headers)

    assert await authenticate_gateway_asserted_identity(request, _SessionDouble()) == (
        None,
        None,
    )
    # The key is never even looked up, and nothing is published to the request.
    assert calls["by_access_key"] == []
    assert not hasattr(request.state, "user")
    assert not hasattr(request.state, "api_key")


@pytest.mark.asyncio
async def test_no_assertion_headers_is_a_no_op(monkeypatch):
    from gpustack.api.auth import authenticate_gateway_asserted_identity

    calls = _install_key_lookups(
        monkeypatch,
        api_key=_api_token_double(deleted_at=None),
        user=SimpleNamespace(id=7, is_active=True),
    )
    request = _asserted_request({GATEWAY_AUTH_TOKEN_HEADER: _GATEWAY_TOKEN})

    assert await authenticate_gateway_asserted_identity(request, _SessionDouble()) == (
        None,
        None,
    )
    assert calls["by_access_key"] == [] and calls["by_id"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "key_overrides,user,reason",
    [
        (
            {"expires_at": datetime(2000, 1, 1, tzinfo=timezone.utc)},
            SimpleNamespace(id=7, is_active=True),
            "expired",
        ),
        (
            {"deleted_at": datetime(2000, 1, 1, tzinfo=timezone.utc)},
            SimpleNamespace(id=7, is_active=True),
            "soft-deleted",
        ),
        ({}, SimpleNamespace(id=7, is_active=False), "deactivated principal"),
        ({}, None, "principal gone"),
    ],
)
async def test_asserted_identity_is_rejected_when_the_key_is_not_usable(
    monkeypatch, key_overrides, user, reason
):
    """The gateway's key table can be stale (a push has not landed yet), so the
    server stays the authority: a revoked, expired or deactivated key is
    unauthenticated here, which on a non-PUBLIC route is a 401 and on a PUBLIC
    route is the 'none' consumer -- the same outcome the credential path
    produces."""
    from gpustack.api.auth import (
        GATEWAY_ASSERTED_ACCESS_KEY_HEADER,
        authenticate_gateway_asserted_identity,
    )

    fields = {"deleted_at": None}
    fields.update(key_overrides)
    _install_key_lookups(monkeypatch, api_key=_api_token_double(**fields), user=user)

    request = _asserted_request(
        {
            GATEWAY_AUTH_TOKEN_HEADER: _GATEWAY_TOKEN,
            GATEWAY_ASSERTED_ACCESS_KEY_HEADER: "3192253c1f4a9b7e",
        }
    )

    assert await authenticate_gateway_asserted_identity(request, _SessionDouble()) == (
        None,
        None,
    ), reason
    assert not hasattr(request.state, "user")


@pytest.mark.asyncio
async def test_asserted_key_ref_must_be_an_id(monkeypatch):
    from gpustack.api.auth import (
        GATEWAY_ASSERTED_KEY_REF_HEADER,
        authenticate_gateway_asserted_identity,
    )

    calls = _install_key_lookups(
        monkeypatch,
        api_key=_api_token_double(deleted_at=None),
        user=SimpleNamespace(id=7, is_active=True),
    )
    request = _asserted_request(
        {
            GATEWAY_AUTH_TOKEN_HEADER: _GATEWAY_TOKEN,
            GATEWAY_ASSERTED_KEY_REF_HEADER: "not-an-id",
        }
    )

    assert await authenticate_gateway_asserted_identity(request, _SessionDouble()) == (
        None,
        None,
    )
    assert calls["by_id"] == []


@pytest.mark.asyncio
async def test_no_gateway_means_no_gateway_assertions(monkeypatch):
    """Defence in depth rather than the boundary itself -- the gateway token is
    that. But with the gateway disabled these headers can only have come from a
    client, so there is no reason for the branch to be reachable at all."""
    from gpustack.api.auth import (
        GATEWAY_ASSERTED_ACCESS_KEY_HEADER,
        authenticate_gateway_asserted_identity,
    )

    calls = _install_key_lookups(
        monkeypatch, api_key=_api_token_double(), user=_principal_double()
    )
    request = _make_request(
        headers={
            GATEWAY_AUTH_TOKEN_HEADER: _GATEWAY_TOKEN,
            GATEWAY_ASSERTED_ACCESS_KEY_HEADER: "3192253c1f4a9b7e",
        }
    )
    request.app.state.server_config = SimpleNamespace(
        gateway_mode=GatewayModeEnum.disabled,
        get_derived_gateway_token=lambda: _GATEWAY_TOKEN,
    )

    assert await authenticate_gateway_asserted_identity(request, _SessionDouble()) == (
        None,
        None,
    )
    assert not calls["by_access_key"], "the lookup must not even be attempted"


# ---- Plugin.on_authenticated dispatch ----


class _RecordingPlugin(Plugin):
    seen = None

    @classmethod
    async def on_authenticated(cls, ctx, request, session, error):
        cls.seen.append(
            {
                "error": error,
                "user": getattr(request.state, "user", None),
                "api_key": getattr(request.state, "api_key", None),
                "session": session,
            }
        )


def _auth_hook_request(contexts):
    request = type("Request", (), {})()
    request.state = type("State", (), {})()
    request.app = type("App", (), {})()
    request.app.state = type("State", (), {})()
    request.app.state.server_config = type("Config", (), {"gateway_mode": None})()
    request.app.state.plugin_contexts = contexts
    return request


def _auth_hook_session(monkeypatch):
    session = object()

    @asynccontextmanager
    async def fake_async_session():
        yield session

    monkeypatch.setattr("gpustack.api.auth.async_session", fake_async_session)
    return session


@pytest.mark.parametrize(
    "outcome, status", [("allow", 200), ("deny", 403), ("crash", 500), ("invalid", 401)]
)
def test_local_login_checks_policy_before_issuing_session(monkeypatch, outcome, status):
    from gpustack.server.db import get_session

    user = SimpleNamespace(id=1, name="alice", is_active=True)
    session = object()
    calls = []

    class Policy(Plugin):
        @classmethod
        async def on_authenticated(cls, ctx, request, session, error):
            calls.append((request.state.user, session, error))
            if outcome == "deny":
                raise ForbiddenException()
            if outcome == "crash":
                raise RuntimeError("policy unavailable")

    app = FastAPI()
    register_handlers(app)
    app.include_router(auth_route.router, prefix="/auth")
    app.dependency_overrides[get_session] = lambda: session
    app.state.plugin_contexts = {
        "policy": PluginContext(name="policy", app=app, cfg=None, plugin_cls=Policy)
    }
    issue = MagicMock(return_value="test-session")
    app.state.jwt_manager = SimpleNamespace(
        create_jwt_token=issue, expires_in_seconds=60
    )
    authenticate = AsyncMock(return_value=user)
    if outcome == "invalid":
        authenticate.side_effect = UnauthorizedException()
    monkeypatch.setattr(auth_route, "authenticate_user", authenticate)

    with TestClient(app) as client:
        response = client.post("/auth/login", data={"username": user.name})

    assert response.status_code == status
    authenticate.assert_awaited_once()
    assert calls == ([] if outcome == "invalid" else [(user, session, None)])
    assert issue.call_count == int(status == 200)
    assert (SESSION_COOKIE_NAME in response.cookies) == (status == 200)


@pytest.mark.asyncio
async def test_inactive_login_does_not_report_authenticated_user(monkeypatch):
    monkeypatch.setattr(_RecordingPlugin, "seen", [])
    ctx = PluginContext(name="hooked", app=None, cfg=None, plugin_cls=_RecordingPlugin)
    request = _auth_hook_request({"hooked": ctx})

    await authorize_login(request, object(), SimpleNamespace(is_active=False))

    assert _RecordingPlugin.seen == []
    assert not hasattr(request.state, "user")


@pytest.mark.asyncio
async def test_login_skips_policy_without_app():
    request = SimpleNamespace(state=SimpleNamespace())

    await authorize_login(request, object(), SimpleNamespace(is_active=True))

    assert not hasattr(request.state, "user")


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["saml", "oidc", "cas"])
@pytest.mark.parametrize(
    "policy_error",
    [None, ForbiddenException, ConflictException, RuntimeError],
    ids=["allow", "deny", "conflict", "crash"],
)
async def test_sso_checks_policy_before_group_sync_and_session(
    monkeypatch, caplog, provider, policy_error
):
    user = SimpleNamespace(id=1, name="alice", is_active=True)
    session = object()
    seen = []

    class Policy(Plugin):
        @classmethod
        async def on_authenticated(cls, ctx, request, session, error):
            seen.append((request.state.user, session, error))
            if policy_error:
                raise policy_error()

    if provider == "saml":
        request = _saml_callback_request("dummy-b64")
        _patch_saml_auth(monkeypatch, nameid=user.name)
    else:
        request = MagicMock()
        monkeypatch.setattr(auth_route, "use_proxy_env_for_url", lambda url: False)
        client = MagicMock()
        monkeypatch.setattr(auth_route.httpx, "AsyncClient", client)
        config = request.app.state.server_config
        config.external_auth_type = AuthProviderEnum(provider.upper())
    if provider == "oidc":
        config.oidc_pkce = False
        config.external_auth_name = None
        config.external_auth_full_name = None
        config.external_auth_avatar_url = None
        request.cookies = {auth_route.OIDC_STATE_COOKIE_NAME: "state"}
        request.query_params = {"state": "state", "code": "code"}
        client.return_value.__aenter__.return_value.request = AsyncMock(
            return_value=SimpleNamespace(status_code=200, text="{}")
        )
        monkeypatch.setattr(
            auth_route, "get_oidc_user_data", AsyncMock(return_value={"sub": user.name})
        )
    elif provider == "cas":
        request.query_params = {"ticket": "ticket"}
        config.cas_username_attribute = None
        monkeypatch.setattr(
            auth_route,
            "validate_cas_ticket",
            AsyncMock(return_value={"username": user.name}),
        )

    request.state = SimpleNamespace()
    issue = request.app.state.jwt_manager.create_jwt_token
    issue.return_value = "test-session"
    request.app.state.jwt_manager.expires_in_seconds = 60
    request.app.state.plugin_contexts = {
        "policy": PluginContext(
            name="policy", app=request.app, cfg=None, plugin_cls=Policy
        )
    }
    monkeypatch.setattr(
        auth_route, "_resolve_or_provision_external_user", AsyncMock(return_value=user)
    )
    sync = AsyncMock()
    monkeypatch.setattr(auth_route, "_sync_saml_groups_if_enabled", sync)
    monkeypatch.setattr(auth_route, "_sync_oidc_groups_if_enabled", sync)

    callback = getattr(auth_route, f"{provider}_callback")
    response = await callback(request=request, session=session)

    assert seen == [(user, session, None)]
    if policy_error is None:
        assert sync.await_count == (0 if provider == "cas" else 1)
        issue.assert_called_once_with(username=user.name, user_id=user.id)
        assert response.headers["location"] == "/"
        assert any(
            cookie.startswith(f"{SESSION_COOKIE_NAME}=test-session;")
            for cookie in response.headers.getlist("set-cookie")
        )
        return

    assert not hasattr(request.state, "user")
    sync.assert_not_awaited()
    issue.assert_not_called()
    assert response.status_code == 303
    assert response.headers["location"] == auth_route.AUTH_FAILED_LOGIN_URL
    assert "set-cookie" not in response.headers
    assert f"SSO callback {provider}_callback failed" in caplog.text


@pytest.mark.asyncio
async def test_on_authenticated_observes_successful_api_key_auth(monkeypatch):
    session = _auth_hook_session(monkeypatch)
    plugin_cls = _RecordingPlugin
    plugin_cls.seen = []
    request = _auth_hook_request(
        {
            "hooked": PluginContext(
                name="hooked", app=None, cfg=SimpleNamespace(), plugin_cls=plugin_cls
            )
        }
    )

    user = type("User", (), {"is_active": True})()
    api_key = object()
    monkeypatch.setattr(
        "gpustack.api.auth.get_user_from_api_token",
        AsyncMock(return_value=(user, api_key)),
    )

    returned = await authenticate_request(request, x_api_key="sk_hook")

    assert returned is user
    assert len(plugin_cls.seen) == 1
    seen = plugin_cls.seen[0]
    assert seen["error"] is None
    assert seen["user"] is user
    assert seen["api_key"] is api_key
    assert seen["session"] is session


@pytest.mark.asyncio
async def test_on_authenticated_observes_basic_auth_without_api_key(monkeypatch):
    _auth_hook_session(monkeypatch)
    plugin_cls = _RecordingPlugin
    plugin_cls.seen = []
    request = _auth_hook_request(
        {
            "hooked": PluginContext(
                name="hooked", app=None, cfg=SimpleNamespace(), plugin_cls=plugin_cls
            )
        }
    )

    user = type("User", (), {"is_active": True})()
    monkeypatch.setattr(
        "gpustack.api.auth.authenticate_basic_user",
        AsyncMock(return_value=user),
    )

    await authenticate_request(
        request, basic_credentials=SimpleNamespace(username="u", password="p")
    )

    assert len(plugin_cls.seen) == 1
    assert plugin_cls.seen[0]["error"] is None
    assert plugin_cls.seen[0]["user"] is user
    assert plugin_cls.seen[0]["api_key"] is None


@pytest.mark.asyncio
async def test_on_authenticated_observes_failed_resolution(monkeypatch):
    _auth_hook_session(monkeypatch)
    plugin_cls = _RecordingPlugin
    plugin_cls.seen = []
    request = _auth_hook_request(
        {
            "hooked": PluginContext(
                name="hooked", app=None, cfg=SimpleNamespace(), plugin_cls=plugin_cls
            )
        }
    )

    monkeypatch.setattr(
        "gpustack.api.auth.get_user_from_api_token",
        AsyncMock(return_value=(None, None)),
    )

    with pytest.raises(UnauthorizedException):
        await authenticate_request(request, x_api_key="no-such-key")

    # The hook sees the same 401 outcome the client gets, with nothing attached.
    assert len(plugin_cls.seen) == 1
    assert isinstance(plugin_cls.seen[0]["error"], UnauthorizedException)
    assert plugin_cls.seen[0]["user"] is None


@pytest.mark.asyncio
async def test_on_authenticated_observes_deactivated_user(monkeypatch):
    _auth_hook_session(monkeypatch)
    plugin_cls = _RecordingPlugin
    plugin_cls.seen = []
    request = _auth_hook_request(
        {
            "hooked": PluginContext(
                name="hooked", app=None, cfg=SimpleNamespace(), plugin_cls=plugin_cls
            )
        }
    )

    user = type("User", (), {"is_active": False})()
    monkeypatch.setattr(
        "gpustack.api.auth.authenticate_basic_user",
        AsyncMock(return_value=user),
    )

    with pytest.raises(UnauthorizedException):
        await authenticate_request(
            request, basic_credentials=SimpleNamespace(username="u", password="p")
        )

    assert isinstance(plugin_cls.seen[0]["error"], UnauthorizedException)
    assert plugin_cls.seen[0]["user"] is None


@pytest.mark.asyncio
async def test_on_authenticated_rejection_refuses_the_request(monkeypatch):
    _auth_hook_session(monkeypatch)

    class RejectingPlugin(Plugin):
        @classmethod
        async def on_authenticated(cls, ctx, request, session, error):
            raise ForbiddenException(message="blocked by policy")

    request = _auth_hook_request(
        {
            "reject": PluginContext(
                name="reject",
                app=None,
                cfg=SimpleNamespace(),
                plugin_cls=RejectingPlugin,
            )
        }
    )

    monkeypatch.setattr(
        "gpustack.api.auth.get_user_from_api_token",
        AsyncMock(return_value=(type("User", (), {"is_active": True})(), object())),
    )

    with pytest.raises(ForbiddenException):
        await authenticate_request(request, x_api_key="sk_hook")


@pytest.mark.asyncio
async def test_on_authenticated_crash_fails_closed(monkeypatch, caplog):
    _auth_hook_session(monkeypatch)

    class CrashingPlugin(Plugin):
        @classmethod
        async def on_authenticated(cls, ctx, request, session, error):
            raise RuntimeError("policy engine exploded")

    request = _auth_hook_request(
        {
            "crash": PluginContext(
                name="crash", app=None, cfg=SimpleNamespace(), plugin_cls=CrashingPlugin
            )
        }
    )

    monkeypatch.setattr(
        "gpustack.api.auth.get_user_from_api_token",
        AsyncMock(return_value=(type("User", (), {"is_active": True})(), object())),
    )

    with pytest.raises(InternalServerErrorException):
        await authenticate_request(request, x_api_key="sk_hook")
    assert re.search(r"RuntimeError.*test_auth\.py:\d+", caplog.text)
    assert "policy engine exploded" not in caplog.text


@pytest.mark.asyncio
async def test_on_authenticated_crash_never_masks_auth_error(monkeypatch):
    _auth_hook_session(monkeypatch)

    class CrashingPlugin(Plugin):
        @classmethod
        async def on_authenticated(cls, ctx, request, session, error):
            raise RuntimeError("policy engine exploded")

    request = _auth_hook_request(
        {
            "crash": PluginContext(
                name="crash", app=None, cfg=SimpleNamespace(), plugin_cls=CrashingPlugin
            )
        }
    )

    monkeypatch.setattr(
        "gpustack.api.auth.get_user_from_api_token",
        AsyncMock(return_value=(None, None)),
    )

    with pytest.raises(UnauthorizedException):
        await authenticate_request(request, x_api_key="no-such-key")


@pytest.mark.asyncio
async def test_on_authenticated_skipped_without_override_or_for_legacy(monkeypatch):
    _auth_hook_session(monkeypatch)
    dispatched = []

    class BarePlugin(Plugin):
        pass

    class LegacyHookPlugin(Plugin):
        def __init__(self, app, cfg):
            pass

        async def on_authenticated(self, request, session, error):
            dispatched.append("legacy")

    request = _auth_hook_request(
        {
            "bare": PluginContext(
                name="bare", app=None, cfg=SimpleNamespace(), plugin_cls=BarePlugin
            ),
            "legacy": PluginContext(
                name="legacy",
                app=None,
                cfg=SimpleNamespace(),
                plugin_cls=LegacyHookPlugin,
            ),
        }
    )

    user = type("User", (), {"is_active": True})()
    monkeypatch.setattr(
        "gpustack.api.auth.get_user_from_api_token",
        AsyncMock(return_value=(user, None)),
    )

    assert await authenticate_request(request, x_api_key="sk_hook") is user
    # Neither a plugin that does not override the hook nor a legacy
    # instance's same-named method is dispatched.
    assert dispatched == []


@pytest.mark.asyncio
async def test_on_authenticated_not_called_without_credentials(monkeypatch):
    _auth_hook_session(monkeypatch)
    plugin_cls = _RecordingPlugin
    plugin_cls.seen = []
    request = _auth_hook_request(
        {
            "hooked": PluginContext(
                name="hooked", app=None, cfg=SimpleNamespace(), plugin_cls=plugin_cls
            )
        }
    )

    with pytest.raises(UnauthorizedException):
        await authenticate_request(request)

    assert plugin_cls.seen == []


@pytest.mark.asyncio
async def test_on_authenticated_runs_for_gateway_asserted_identity(monkeypatch):
    """The gateway verified the credential, not the policy: an asserted
    identity settles through the same funnel as a presented one, so the
    hooks observe it with the identity already attached."""
    from gpustack.api.auth import (
        GATEWAY_ASSERTED_ACCESS_KEY_HEADER,
        authenticate_gateway_asserted_identity,
    )

    api_key = _api_token_double(access_key="3192253c1f4a9b7e", deleted_at=None)
    expected_user = _principal_double()
    _install_key_lookups(monkeypatch, api_key=api_key, user=expected_user)

    plugin_cls = _RecordingPlugin
    plugin_cls.seen = []
    session = _SessionDouble()
    request = _asserted_request(
        {
            GATEWAY_AUTH_TOKEN_HEADER: _GATEWAY_TOKEN,
            GATEWAY_ASSERTED_ACCESS_KEY_HEADER: "3192253c1f4a9b7e",
        }
    )
    request.app.state.plugin_contexts = {
        "hooked": PluginContext(
            name="hooked", app=None, cfg=SimpleNamespace(), plugin_cls=plugin_cls
        )
    }

    user, key = await authenticate_gateway_asserted_identity(request, session)

    assert user is expected_user
    assert key is api_key
    assert len(plugin_cls.seen) == 1
    seen = plugin_cls.seen[0]
    assert seen["error"] is None
    assert seen["user"] is expected_user
    assert seen["api_key"] is api_key
    assert seen["session"] is session


@pytest.mark.asyncio
async def test_on_authenticated_rejection_refuses_an_asserted_identity(monkeypatch):
    from gpustack.api.auth import (
        GATEWAY_ASSERTED_ACCESS_KEY_HEADER,
        authenticate_gateway_asserted_identity,
    )

    class RejectingPlugin(Plugin):
        @classmethod
        async def on_authenticated(cls, ctx, request, session, error):
            raise ForbiddenException(message="blocked by policy")

    _install_key_lookups(
        monkeypatch,
        api_key=_api_token_double(access_key="3192253c1f4a9b7e", deleted_at=None),
        user=_principal_double(),
    )
    request = _asserted_request(
        {
            GATEWAY_AUTH_TOKEN_HEADER: _GATEWAY_TOKEN,
            GATEWAY_ASSERTED_ACCESS_KEY_HEADER: "3192253c1f4a9b7e",
        }
    )
    request.app.state.plugin_contexts = {
        "reject": PluginContext(
            name="reject", app=None, cfg=SimpleNamespace(), plugin_cls=RejectingPlugin
        )
    }

    with pytest.raises(ForbiddenException):
        await authenticate_gateway_asserted_identity(request, _SessionDouble())


@pytest.mark.asyncio
async def test_a_401_from_a_hook_is_marked_as_a_policy_rejection(monkeypatch):
    """``/token-auth`` maps a plain 401 onto anonymous access, so a 401 a
    hook *chose* carries a marker telling it apart from the 401 of a missing
    or invalid credential."""
    from gpustack.api.auth import authenticate_request, is_policy_rejection

    class RejectingWith401Plugin(Plugin):
        @classmethod
        async def on_authenticated(cls, ctx, request, session, error):
            raise UnauthorizedException(message="blocked by policy")

    _auth_hook_session(monkeypatch)
    request = _auth_hook_request(
        {
            "reject": PluginContext(
                name="reject",
                app=None,
                cfg=SimpleNamespace(),
                plugin_cls=RejectingWith401Plugin,
            )
        }
    )
    monkeypatch.setattr(
        "gpustack.api.auth.get_user_from_api_token",
        AsyncMock(return_value=(type("User", (), {"is_active": True})(), object())),
    )

    with pytest.raises(UnauthorizedException) as raised:
        await authenticate_request(request, x_api_key="sk_hook")

    assert is_policy_rejection(raised.value)


@pytest.mark.asyncio
async def test_a_credential_failure_401_is_not_a_policy_rejection(monkeypatch):
    from gpustack.api.auth import authenticate_request, is_policy_rejection

    _auth_hook_session(monkeypatch)
    request = _auth_hook_request({})
    monkeypatch.setattr(
        "gpustack.api.auth.get_user_from_api_token",
        AsyncMock(return_value=(None, None)),
    )

    with pytest.raises(UnauthorizedException) as raised:
        await authenticate_request(request, x_api_key="no-such-key")

    assert not is_policy_rejection(raised.value)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'token,allowed',
    [('worker-token', True), ('registration-token', True), ('user-token', False)],
)
async def test_rank_proxy_requires_internal_credentials(monkeypatch, token, allowed):
    from gpustack.api.auth import worker_proxy_auth

    request = SimpleNamespace(
        headers={
            'X-GPUStack-Model-Instance': 'model-1-7-dp1.static',
            'X-Higress-Llm-Model': 'my-model',
        },
        app=SimpleNamespace(
            state=SimpleNamespace(token='worker-token', config=DummyWorkerConfig())
        ),
    )
    bearer = HTTPAuthorizationCredentials(scheme='Bearer', credentials=token)
    if allowed:
        await worker_proxy_auth(request, bearer)
    else:
        with pytest.raises(UnauthorizedException):
            await worker_proxy_auth(request, bearer)


@pytest.mark.asyncio
@pytest.mark.parametrize('target', ['model-1-7.static', 'model-2-8.static'])
@pytest.mark.parametrize('header', ['Authorization', 'X-API-Key'])
async def test_legacy_proxy_rejects_user_credentials_for_any_target(target, header):
    from gpustack.api.auth import worker_proxy_auth

    http_client = MagicMock()
    request = SimpleNamespace(
        state=SimpleNamespace(
            model_instance_endpoint=SimpleNamespace(restart_count=None)
        ),
        headers={
            'X-GPUStack-Model-Instance': target,
            'X-Higress-Llm-Model': 'model-a',
        },
        app=SimpleNamespace(
            state=SimpleNamespace(
                token='worker-token',
                config=DummyWorkerConfig(),
                http_client_no_proxy=http_client,
            )
        ),
    )
    bearer = (
        HTTPAuthorizationCredentials(scheme='Bearer', credentials='user-token')
        if header == 'Authorization'
        else None
    )
    with pytest.raises(UnauthorizedException):
        await worker_proxy_auth(
            request, bearer, 'user-token' if header == 'X-API-Key' else None
        )
    http_client.get.assert_not_called()


# --- Forward-proxy request authentication (tunnel mode) ----------------------
#
# The server's forward proxy authenticates every request it relays. The
# accepted credentials are the derived gateway token (what the built-in
# Prometheus scrape job presents) and a SYSTEM principal's API key (what
# pd_membership hops and gateway-forwarded clients present).


_PROXY_GATEWAY_TOKEN = "derived-gateway-token"


def _proxy_token_config(monkeypatch):
    monkeypatch.setattr(
        "gpustack.api.auth.get_global_config",
        lambda: SimpleNamespace(get_derived_gateway_token=lambda: _PROXY_GATEWAY_TOKEN),
    )


def _proxy_api_key_lookup(monkeypatch, principal):
    monkeypatch.setattr(
        "gpustack.api.auth.authenticate_worker_by_request_headers",
        AsyncMock(return_value=principal),
    )


@pytest.mark.asyncio
async def test_proxy_auth_accepts_gateway_token_in_authorization(monkeypatch):
    _proxy_token_config(monkeypatch)
    _proxy_api_key_lookup(monkeypatch, None)

    headers = {"Authorization": f"Bearer {_PROXY_GATEWAY_TOKEN}"}
    assert await authenticate_proxy_request_headers(headers)
    # Authorization is end-to-end, so the proxy would forward it; the hop
    # credential is consumed instead of travelling on to the target.
    assert "authorization" not in {k.lower() for k in headers}


@pytest.mark.asyncio
async def test_proxy_auth_accepts_gateway_token_in_proxy_authorization(monkeypatch):
    _proxy_token_config(monkeypatch)
    _proxy_api_key_lookup(monkeypatch, None)

    headers = {"Proxy-Authorization": f"Bearer {_PROXY_GATEWAY_TOKEN}"}
    assert await authenticate_proxy_request_headers(headers)
    # Proxy-Authorization is hop-by-hop and stripped by the proxy before
    # forwarding; the authenticator leaves it alone.
    assert headers == {"Proxy-Authorization": f"Bearer {_PROXY_GATEWAY_TOKEN}"}


@pytest.mark.asyncio
async def test_proxy_auth_reads_the_hop_credential_first(monkeypatch):
    # Proxy-Authorization is the credential for the proxy hop; when it is
    # present it is the only token considered, even if Authorization holds
    # a valid gateway token.
    _proxy_token_config(monkeypatch)
    _proxy_api_key_lookup(monkeypatch, None)

    assert await authenticate_proxy_request_headers(
        {
            "Proxy-Authorization": f"Bearer {_PROXY_GATEWAY_TOKEN}",
            "Authorization": "Bearer something-else",
        }
    )
    headers = {
        "Proxy-Authorization": "Bearer not-the-gateway-token",
        "Authorization": f"Bearer {_PROXY_GATEWAY_TOKEN}",
    }
    assert not await authenticate_proxy_request_headers(headers)
    # The gateway token never travels on to a target, even when the
    # request itself is being rejected on the other credential.
    assert not any(k.lower() == "authorization" for k in headers)


@pytest.mark.asyncio
async def test_proxy_auth_consumes_gateway_token_even_on_api_key_hop(monkeypatch):
    # The API key in Proxy-Authorization authenticates the hop, but a
    # gateway token sitting in Authorization must still be consumed
    # before the proxy forwards the request to the target.
    _proxy_token_config(monkeypatch)
    principal = SimpleNamespace(id=1, kind=PrincipalType.SYSTEM)
    _proxy_api_key_lookup(monkeypatch, principal)

    headers = {
        "Proxy-Authorization": "Bearer access:secret",
        "Authorization": f"Bearer {_PROXY_GATEWAY_TOKEN}",
    }
    assert await authenticate_proxy_request_headers(headers)
    assert not any(k.lower() == "authorization" for k in headers)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", list(PrincipalType))
@pytest.mark.parametrize("header", ["Proxy-Authorization", "Authorization"])
async def test_proxy_auth_requires_system_api_keys(monkeypatch, kind, header):
    _proxy_token_config(monkeypatch)
    principal = SimpleNamespace(id=1, kind=kind)
    _proxy_api_key_lookup(monkeypatch, principal)

    # An API key in Authorization is the target's own credential
    # (gateway-forwarded requests rely on it reaching the instance), so
    # it is not consumed by the hop check.
    headers = {header: "Bearer access:secret"}
    assert (await authenticate_proxy_request_headers(headers)) is (
        kind == PrincipalType.SYSTEM
    )
    assert headers == {header: "Bearer access:secret"}


@pytest.mark.asyncio
async def test_proxy_auth_rejects_non_ascii_token_without_raising(monkeypatch):
    # compare_digest rejects str arguments with non-ASCII characters, and
    # a client-supplied header can carry them; the outcome must be a
    # plain rejection, not a TypeError surfacing as a 500.
    _proxy_token_config(monkeypatch)
    _proxy_api_key_lookup(monkeypatch, None)

    assert not await authenticate_proxy_request_headers(
        {"Authorization": "Bearer fälschung-nicht-ascii"}
    )


@pytest.mark.asyncio
async def test_gateway_token_never_reaches_the_proxied_target(monkeypatch):
    # End to end over the proxy's own header filter: after a successful
    # gateway-token authentication nothing credential-shaped survives in
    # the headers the proxy would forward.
    _proxy_token_config(monkeypatch)
    _proxy_api_key_lookup(monkeypatch, None)

    headers = {
        "authorization": f"Bearer {_PROXY_GATEWAY_TOKEN}",
        "accept": "text/plain",
    }
    assert await authenticate_proxy_request_headers(headers)
    forwarded = _filter_headers(headers)
    assert forwarded == [("accept", "text/plain")]


@pytest.mark.asyncio
async def test_proxy_auth_rejects_unknown_bearer_token(monkeypatch):
    _proxy_token_config(monkeypatch)
    _proxy_api_key_lookup(monkeypatch, None)

    assert not await authenticate_proxy_request_headers(
        {"Proxy-Authorization": "Bearer not-the-gateway-token"}
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Proxy-Authorization": "Basic dXNlcjpwYXNz"},
        {"Authorization": ""},
    ],
)
async def test_proxy_auth_rejects_missing_or_non_bearer_credentials(
    monkeypatch, headers
):
    _proxy_token_config(monkeypatch)
    lookup = AsyncMock(return_value=object())
    monkeypatch.setattr(
        "gpustack.api.auth.authenticate_worker_by_request_headers", lookup
    )

    assert not await authenticate_proxy_request_headers(headers)
    lookup.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", list(PrincipalType))
async def test_resolve_proxy_request_auth_returns_structured_identity(
    monkeypatch, kind
):
    _proxy_token_config(monkeypatch)
    principal = SimpleNamespace(id=7, kind=kind)
    _proxy_api_key_lookup(monkeypatch, principal)

    gateway_ctx = await resolve_proxy_request_auth(
        {"Authorization": f"Bearer {_PROXY_GATEWAY_TOKEN}"}
    )
    assert gateway_ctx == ProxyAuthContext(is_gateway=True, principal=None)

    principal_ctx = await resolve_proxy_request_auth(
        {"Proxy-Authorization": "Bearer access:secret"}
    )
    if kind == PrincipalType.SYSTEM:
        assert principal_ctx == ProxyAuthContext(is_gateway=False, principal=principal)
    else:
        assert principal_ctx is None


@pytest.mark.asyncio
async def test_api_key_auth_skips_session_when_cached_and_no_hooks(monkeypatch):
    from gpustack.schemas.api_keys import ApiKey
    from gpustack.schemas.users import User
    from gpustack.security import new_secret_key_digest
    from gpustack.server.cache import cache as global_cache, delete_cache_by_key
    from gpustack.server.services import APIKeyService, UserService

    access_key = "0123456789abcdef"
    secret_key = "0123456789abcdef0123456789abcdef"
    token = f"gpustack_{access_key}_{secret_key}"
    digest = new_secret_key_digest(
        secret_key=secret_key, is_custom=False, access_key=access_key
    )
    api_key = ApiKey(
        id=9001,
        name="worker-key",
        access_key=access_key,
        hashed_secret_key="unused",
        secret_key_digest=digest,
        user_id=9002,
    )
    user = User(id=9002, name="worker-user", is_active=True)

    await global_cache.set(
        f"{APIKeyService.get_by_access_key.__qualname__}{(access_key,)}",
        api_key,
        ttl=60,
    )
    await global_cache.set(
        f"{UserService.get_by_id.__qualname__}{(9002,)}",
        user,
        ttl=60,
    )

    session_opened = False

    def _fail_session():
        nonlocal session_opened
        session_opened = True
        raise AssertionError("cached API-key auth should not open a DB session")

    monkeypatch.setattr("gpustack.api.auth.async_session", _fail_session)
    monkeypatch.setattr("gpustack.server.services.async_session", _fail_session)

    request = _make_request()
    try:
        authed = await authenticate_request(
            request,
            bearer_token=HTTPAuthorizationCredentials(
                scheme="Bearer", credentials=token
            ),
        )
        assert authed is user
        assert not session_opened
        assert request.state.api_key is api_key
    finally:
        await delete_cache_by_key(APIKeyService.get_by_access_key, access_key)
        await delete_cache_by_key(UserService.get_by_id, 9002)


@pytest.mark.asyncio
async def test_api_key_auth_opens_session_when_authenticated_hook_registered(
    monkeypatch,
):
    hook_calls = []

    class HookPlugin(Plugin):
        @classmethod
        async def on_authenticated(cls, ctx, request, session, error):
            hook_calls.append((session, error))

    provided_session = object()

    @asynccontextmanager
    async def fake_async_session():
        yield provided_session

    expected_user = type("User", (), {"is_active": True})()
    expected_key = object()
    auth_mock = AsyncMock(return_value=(expected_user, expected_key))
    monkeypatch.setattr("gpustack.api.auth.get_user_from_api_token", auth_mock)
    monkeypatch.setattr("gpustack.api.auth.async_session", fake_async_session)

    request = _make_request()
    request.app.state.plugin_contexts = {
        "hook": PluginContext(
            name="hook",
            app=request.app,
            cfg=request.app.state.server_config,
            plugin_cls=HookPlugin,
        )
    }

    authed = await authenticate_request(
        request,
        bearer_token=HTTPAuthorizationCredentials(
            scheme="Bearer", credentials="sk_test_value"
        ),
    )
    assert authed is expected_user
    auth_mock.assert_awaited_once_with(provided_session, "sk_test_value")
    assert hook_calls == [(provided_session, None)]


@pytest.mark.asyncio
async def test_api_key_auth_cache_miss_opens_lazy_sessions(monkeypatch):
    """When API-key auth misses in-memory caches with ``session=None``, each
    service lookup opens its own short-lived DB session and succeeds."""
    from gpustack.schemas.api_keys import ApiKey
    from gpustack.schemas.users import User
    from gpustack.security import new_secret_key_digest
    from gpustack.server.cache import delete_cache_by_key
    from gpustack.server.services import APIKeyService, UserService

    access_key = "miss0123456789ab"
    secret = "0123456789abcdef0123456789abcdef"
    token = f"gpustack_{access_key}_{secret}"
    api_key = ApiKey(
        id=9101,
        name="miss-key",
        access_key=access_key,
        hashed_secret_key="unused",
        secret_key_digest=new_secret_key_digest(
            secret_key=secret, is_custom=False, access_key=access_key
        ),
        user_id=9102,
    )
    user = User(id=9102, name="miss-user", is_active=True)

    sessions_opened = []

    @asynccontextmanager
    async def fake_service_session():
        s = SimpleNamespace(expunge=lambda obj: None)
        sessions_opened.append(s)
        yield s

    monkeypatch.setattr("gpustack.server.services.async_session", fake_service_session)
    monkeypatch.setattr(ApiKey, "one_by_fields", AsyncMock(return_value=api_key))
    monkeypatch.setattr(User, "one_by_id", AsyncMock(return_value=user))

    await delete_cache_by_key(APIKeyService.get_by_access_key, access_key)
    await delete_cache_by_key(UserService.get_by_id, 9102)
    request = _make_request()
    try:
        authed = await authenticate_request(
            request,
            bearer_token=HTTPAuthorizationCredentials(
                scheme="Bearer", credentials=token
            ),
        )
        assert authed is user
        assert request.state.api_key is api_key
        assert len(sessions_opened) == 2
    finally:
        await delete_cache_by_key(APIKeyService.get_by_access_key, access_key)
        await delete_cache_by_key(UserService.get_by_id, 9102)


@pytest.mark.asyncio
async def test_system_principal_basic_auth_wrong_password_returns_401_without_session(
    monkeypatch,
):
    """System-principal Basic auth rejects a wrong password with 401 on the
    session-free fast path without opening a DB session."""
    from fastapi.security import HTTPBasicCredentials

    def _no_session():
        raise AssertionError("system-principal Basic auth should not open a DB session")

    monkeypatch.setattr("gpustack.api.auth.async_session", _no_session)
    request = _make_request()
    request.app.state.server_config.token = "expected-token"

    with pytest.raises(UnauthorizedException):
        await authenticate_request(
            request,
            basic_credentials=HTTPBasicCredentials(
                username="system/worker/1", password="wrong-password"
            ),
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("header_mode", ["bearer", "x_api_key"])
async def test_explicit_api_key_takes_precedence_over_session_cookie(
    monkeypatch, header_mode
):
    """Explicit Bearer or X-API-Key credentials override an ambient session cookie."""
    key_user = _principal_double(id=42)
    api_key = _api_token_double(id=99, user_id=42)
    cookie_spy = AsyncMock(
        side_effect=AssertionError("cookie auth must not override an explicit API key")
    )
    api_token_mock = AsyncMock(return_value=(key_user, api_key))

    monkeypatch.setattr("gpustack.api.auth.get_user_from_jwt_token", cookie_spy)
    monkeypatch.setattr("gpustack.api.auth.get_user_from_api_token", api_token_mock)

    request = _make_request()
    kwargs = {"cookie_token": "valid-session-jwt", "session": object()}
    if header_mode == "bearer":
        kwargs["bearer_token"] = HTTPAuthorizationCredentials(
            scheme="Bearer", credentials="gpustack_abcd1234_secret"
        )
    else:
        kwargs["x_api_key"] = "gpustack_abcd1234_secret"

    user = await authenticate_request(request, **kwargs)

    assert user is key_user
    assert request.state.user is key_user
    assert request.state.api_key is api_key
    api_token_mock.assert_awaited_once()
    cookie_spy.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("header_mode", ["bearer", "x_api_key"])
async def test_invalid_explicit_api_key_does_not_fall_back_to_session_cookie(
    monkeypatch, header_mode
):
    """An invalid explicit API key returns 401 rather than falling back to the cookie."""
    cookie_spy = AsyncMock(
        side_effect=AssertionError("cookie auth must not serve as fallback for bad key")
    )
    api_token_mock = AsyncMock(return_value=(None, None))

    monkeypatch.setattr("gpustack.api.auth.get_user_from_jwt_token", cookie_spy)
    monkeypatch.setattr("gpustack.api.auth.get_user_from_api_token", api_token_mock)

    request = _make_request()
    kwargs = {"cookie_token": "valid-session-jwt", "session": object()}
    if header_mode == "bearer":
        kwargs["bearer_token"] = HTTPAuthorizationCredentials(
            scheme="Bearer", credentials="gpustack_invalid_secret"
        )
    else:
        kwargs["x_api_key"] = "gpustack_invalid_secret"

    with pytest.raises(UnauthorizedException):
        await authenticate_request(request, **kwargs)

    api_token_mock.assert_awaited_once()
    cookie_spy.assert_not_awaited()


@pytest.mark.asyncio
async def test_api_key_with_session_cookie_uses_session_free_fast_path(monkeypatch):
    """When an explicit API key is paired with a cookie and no hooks are
    registered, authenticate_request stays on the session-free fast path."""
    key_user = _principal_double(id=42)
    api_key = _api_token_double(id=99, user_id=42)

    def _no_session():
        raise AssertionError(
            "async_session() must not be opened on the session-free API key fast path"
        )

    cookie_spy = AsyncMock(
        side_effect=AssertionError("cookie auth must not run when Bearer is present")
    )
    api_token_mock = AsyncMock(return_value=(key_user, api_key))

    monkeypatch.setattr("gpustack.api.auth.async_session", _no_session)
    monkeypatch.setattr("gpustack.api.auth.get_user_from_jwt_token", cookie_spy)
    monkeypatch.setattr("gpustack.api.auth.get_user_from_api_token", api_token_mock)

    request = _make_request()
    user = await authenticate_request(
        request,
        bearer_token=HTTPAuthorizationCredentials(
            scheme="Bearer", credentials="gpustack_abcd1234_secret"
        ),
        cookie_token="valid-session-jwt",
    )

    assert user is key_user
    assert request.state.api_key is api_key
    api_token_mock.assert_awaited_once_with(None, "gpustack_abcd1234_secret")
    cookie_spy.assert_not_awaited()
