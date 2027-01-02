"""``/token-auth`` with authentication moved to the gateway.

Two request shapes reach this endpoint now:

* **form A** — the credential is forwarded as-is, the server authenticates and
  authorizes. Unchanged, and still the path for anything the gateway cannot
  verify locally.
* **form B** — the gateway asserts an identity it already verified and sends no
  credential at all; the server only evaluates policy.

Both must produce the same ``X-Mse-Consumer``, because the plugin also rebuilds
that string locally for PUBLIC routes and a drift there silently corrupts
access-log attribution and the rate-limit consumer dimension.
"""

import logging
from datetime import datetime, timedelta, timezone
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gpustack.security import LEGACY_TOKEN_ACCESS_KEY
from starlette.datastructures import Headers

from gpustack import envs
from gpustack.api.auth import (
    GATEWAY_API_KEY_ID_HEADER,
    GATEWAY_ASSERTED_ACCESS_KEY_HEADER,
    GATEWAY_ASSERTED_KEY_REF_HEADER,
    GATEWAY_AUTH_TOKEN_HEADER,
    GATEWAY_DOWNSTREAM_CONN_HEADER,
    GATEWAY_REQUEST_PRIORITY_HEADER,
    GATEWAY_ROUTE_NAME_HEADER,
)
from gpustack.api.exceptions import (
    ForbiddenException,
    NotFoundException,
    UnauthorizedException,
)
from gpustack.extension import Plugin, PluginContext
from gpustack.gateway.utils import model_route_ingress_prefix
from gpustack.routes import token as token_module
from gpustack.routes.token import (
    MODEL_ROUTE_INGRESS_PREFIX,
    _caller_priority,
    parse_model_route_resource,
    server_auth,
)
from gpustack.schemas.api_keys import PermissionScope
from gpustack.schemas.model_routes import AccessPolicyEnum
from gpustack.schemas.principals import PrincipalType
from gpustack.security import AUTH_CACHE_HEADER, JWTManager
from gpustack.server.edge_auth import (
    Decision,
    EdgeAuthFamily,
    PathMatch,
    ResourceRef,
    RouteMatch,
)

GATEWAY_TOKEN = "derived-gateway-token"
ACCESS_KEY = "3192253c1f4a9b7e"
MODEL = "my-org/qwen3-8b"

# The request-priority classes under test, by id: a user's and a key's. The
# values stand in for the classes table; a key or user names one by id.
_classes = {1: 10, 2: 50, 3: 0, 4: -20}


@pytest.fixture(autouse=True)
def stub_classes(monkeypatch):
    """Stand in for the classes table with the values above.

    The tests hold the answer instead of a database.
    """

    async def values(session, class_ids):
        return {c: _classes[c] for c in class_ids if c in _classes}

    monkeypatch.setattr("gpustack.routes.token.request_priority_class_values", values)
    yield


# The live rows of the users and api_keys tables. A verified marker's cache
# hit re-reads the caller from them rather than trusting the minted snapshot,
# and what the tests put here -- or take away -- is what the hit answers.
# Keys are indexed both ways: the marker names its row by id, and a marker
# from before that binding is matched by access key.
_live = {"users": {}, "keys": {}, "keys_by_id": {}}


@pytest.fixture(autouse=True)
def stub_rows(monkeypatch):
    """Stand in for the two tables the marker hit reads the caller from."""

    class _APIKeyService:
        def __init__(self, session):
            pass

        async def get_by_id(self, key_id):
            return _live["keys_by_id"].get(key_id)

        async def get_by_access_key(self, access_key):
            return _live["keys"].get(access_key)

    async def user_by_id(self, user_id):
        return _live["users"].get(user_id)

    monkeypatch.setattr("gpustack.routes.token.APIKeyService", _APIKeyService)
    monkeypatch.setattr("gpustack.routes.token.UserService.get_by_id", user_by_id)
    for table in _live.values():
        table.clear()
    yield


def _request(headers):
    request = SimpleNamespace()
    request.state = SimpleNamespace()
    # Case-insensitive, like the real thing: the security dependencies read
    # "Authorization" while the gateway sends it lower-cased.
    request.headers = Headers(headers)
    request.cookies = {}
    request.app = SimpleNamespace(
        state=SimpleNamespace(
            jwt_manager=JWTManager(secret_key="jwt-secret"),
            server_config=SimpleNamespace(
                gateway_mode=None,
                get_derived_gateway_token=lambda: GATEWAY_TOKEN,
            ),
        )
    )
    return request


def _principal(**overrides):
    fields = {
        "id": 7,
        "is_active": True,
        "kind": PrincipalType.USER,
        "request_priority_class_id": None,
        "request_priority_policy": None,
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _api_key(**overrides):
    fields = {
        "id": 58,
        "access_key": ACCESS_KEY,
        "user_id": 7,
        "expires_at": None,
        "deleted_at": None,
        "scope": [PermissionScope.ALL],
        "is_custom": False,
        "secret_key_digest": None,
        "request_priority_class_id": None,
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


@pytest.fixture
def route_policy(monkeypatch):
    """Stub the route lookup; the returned setter picks the access policy."""
    state = {"policy": AccessPolicyEnum.AUTHED}

    class _ModelRouteService:
        def __init__(self, session):
            pass

        async def get_model_auth_info_by_name(self, name):
            return state["policy"], "registration-token"

    class _UserService:
        def __init__(self, session):
            pass

        async def model_allowed_for_user(self, model_name, user_id, api_key):
            return True

        async def get_by_id(self, user_id):
            return _live["users"].get(user_id)

    monkeypatch.setattr("gpustack.routes.token.ModelRouteService", _ModelRouteService)
    monkeypatch.setattr("gpustack.routes.token.UserService", _UserService)
    return state


def _install_asserted_lookups(monkeypatch, api_key, user):
    class _APIKeyService:
        def __init__(self, session):
            pass

        async def get_by_access_key(self, access_key):
            return api_key

        async def get_by_id(self, key_id):
            return api_key

    class _AuthUserService:
        def __init__(self, session):
            pass

        async def get_by_id(self, user_id):
            return user

    monkeypatch.setattr("gpustack.api.auth.APIKeyService", _APIKeyService)
    monkeypatch.setattr("gpustack.api.auth.UserService", _AuthUserService)


def _forbid_credential_auth(monkeypatch):
    async def _fail(*args, **kwargs):
        raise AssertionError("form B must not re-authenticate the credential")

    monkeypatch.setattr("gpustack.routes.token.authenticate_request", _fail)


@pytest.mark.asyncio
async def test_form_b_skips_authentication_and_keeps_the_consumer(
    monkeypatch, route_policy
):
    api_key = _api_key()
    _install_asserted_lookups(monkeypatch, api_key, _principal())
    _forbid_credential_auth(monkeypatch)

    response = await server_auth(
        _request(
            {
                GATEWAY_AUTH_TOKEN_HEADER: GATEWAY_TOKEN,
                GATEWAY_ASSERTED_ACCESS_KEY_HEADER: ACCESS_KEY,
                "x-higress-llm-model": MODEL,
            }
        ),
        session=object(),
    )

    assert response.status_code == 200
    assert response.headers["X-Mse-Consumer"] == f"{ACCESS_KEY}.gpustack-7"
    # The gateway already holds the identity it asserted; handing it a ref back
    # would be noise, and the header must never travel further than the plugin.
    assert GATEWAY_ASSERTED_KEY_REF_HEADER not in response.headers


@pytest.mark.asyncio
@pytest.mark.parametrize("form", ["credential", "asserted"])
async def test_a_key_caller_is_answered_with_its_key_id(
    monkeypatch, route_policy, form
):
    """The header names the key row the caller was authenticated as, for the
    token-usage plugin to copy onto its report -- whichever way the gateway
    authenticated it: a credential the server verified, or an identity the
    plugin verified locally and asserted."""
    api_key = _api_key(id=58)
    user = _principal()
    headers = {GATEWAY_AUTH_TOKEN_HEADER: GATEWAY_TOKEN, "x-higress-llm-model": MODEL}
    if form == "asserted":
        _install_asserted_lookups(monkeypatch, api_key, user)
        _forbid_credential_auth(monkeypatch)
        headers[GATEWAY_ASSERTED_ACCESS_KEY_HEADER] = ACCESS_KEY
    else:

        async def _authenticate(request, **kwargs):
            request.state.api_key = api_key
            request.state.user = user
            return user

        monkeypatch.setattr("gpustack.routes.token.authenticate_request", _authenticate)
        headers["authorization"] = f"Bearer gpustack_{ACCESS_KEY}_secret"

    response = await server_auth(_request(headers), session=object())

    assert response.status_code == 200
    assert response.headers[GATEWAY_API_KEY_ID_HEADER] == "58"


@pytest.mark.asyncio
async def test_form_a_returns_a_key_ref_and_the_same_consumer(
    monkeypatch, route_policy
):
    # The one shape that gets a ref: a custom key in a deployment that publishes
    # none of them, so ``refs`` is the only plugin table it can ever appear in.
    # With the switch on it is bound for ``keys`` instead and gets no ref -- see
    # ``test_key_ref_is_withheld_from_a_key_the_gateway_cannot_index``.
    monkeypatch.setattr(envs, "GATEWAY_AUTH_ALLOW_CUSTOM_KEYS", False)
    api_key = _api_key(id=58, is_custom=True)
    user = _principal()

    async def _authenticate(request, **kwargs):
        request.state.api_key = api_key
        request.state.user = user
        return user

    monkeypatch.setattr("gpustack.routes.token.authenticate_request", _authenticate)

    response = await server_auth(
        _request(
            {
                GATEWAY_AUTH_TOKEN_HEADER: GATEWAY_TOKEN,
                "authorization": f"Bearer gpustack_{ACCESS_KEY}_secret",
                "x-higress-llm-model": MODEL,
            }
        ),
        session=object(),
    )

    assert response.status_code == 200
    # Byte-identical to form B above.
    assert response.headers["X-Mse-Consumer"] == f"{ACCESS_KEY}.gpustack-7"
    assert response.headers[GATEWAY_ASSERTED_KEY_REF_HEADER] == "58"


@pytest.mark.asyncio
async def test_assertion_without_a_gateway_token_is_inert(monkeypatch, route_policy):
    """An identity header that did not come from the gateway buys nothing: the
    request is authenticated the ordinary way, which for a caller holding no
    credential is a rejection on a non-PUBLIC route.

    Client-supplied copies of this header should never get this far in the
    first place -- the transformer plugin strips them at priority 810, ahead of
    ext-auth at 360; see ``test_gateway_plugins``. This is the second half of
    that pair, and the reason the two must ship together.
    """
    _install_asserted_lookups(monkeypatch, _api_key(), _principal())
    attempted = []

    async def _authenticate(request, **kwargs):
        attempted.append(True)
        raise UnauthorizedException(message="Invalid authentication credentials")

    monkeypatch.setattr("gpustack.routes.token.authenticate_request", _authenticate)

    with pytest.raises(UnauthorizedException):
        await server_auth(
            _request(
                {
                    GATEWAY_ASSERTED_ACCESS_KEY_HEADER: ACCESS_KEY,
                    "x-higress-llm-model": MODEL,
                }
            ),
            session=object(),
        )

    assert attempted, "the assertion must not short-circuit credential auth"


@pytest.mark.asyncio
async def test_anonymous_request_on_a_public_route_stays_anonymous(
    monkeypatch, route_policy
):
    """The consumer the plugin must reproduce for callers it cannot identify."""
    route_policy["policy"] = AccessPolicyEnum.PUBLIC

    async def _authenticate(request, **kwargs):
        raise UnauthorizedException(message="Invalid authentication credentials")

    monkeypatch.setattr("gpustack.routes.token.authenticate_request", _authenticate)

    response = await server_auth(
        _request(
            {
                GATEWAY_AUTH_TOKEN_HEADER: GATEWAY_TOKEN,
                "x-higress-llm-model": MODEL,
            }
        ),
        session=object(),
    )

    assert response.status_code == 200
    assert response.headers["X-Mse-Consumer"] == "none"
    assert GATEWAY_ASSERTED_KEY_REF_HEADER not in response.headers
    # No caller, so nobody's priority to publish.
    assert GATEWAY_REQUEST_PRIORITY_HEADER not in response.headers
    # Nor anybody's key to name.
    assert GATEWAY_API_KEY_ID_HEADER not in response.headers


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "policy, key_class, user_class, expected",
    [
        # (DECREASE_ONLY) a key without a class runs at the user's.
        ("DECREASE_ONLY", None, 1, "10"),
        # A key above its owner's class -- left there by an earlier grant --
        # runs at the owner's: the bound holds when the request is answered.
        ("DECREASE_ONLY", 2, 1, "10"),
        ("DECREASE_ONLY", 3, 1, "0"),
        # A key still naming a class that no longer exists -- deleted under a
        # grant that validated before it -- has no class of its own, and runs
        # at the user's rather than failing the request.
        ("DECREASE_ONLY", 999, 1, "10"),
        # Fixed ignores the key; ceiling starts a key at the baseline.
        ("FIXED", 2, 1, "10"),
        ("CEILING", None, 1, "0"),
        ("CEILING", 4, 1, "-20"),
        # No policy stated is the default.
        (None, 2, 1, "10"),
        # A user without a class has no priority, key or not.
        ("DECREASE_ONLY", 2, None, None),
        ("DECREASE_ONLY", None, None, None),
    ],
)
async def test_the_priority_is_answered_resolved_under_the_users_policy(
    monkeypatch, route_policy, policy, key_class, user_class, expected
):
    """The same number the gateway tables carry for this caller, resolved the
    same way -- and on the marker too, since a cache hit answers from it."""
    api_key = _api_key(request_priority_class_id=key_class)
    user = _principal(
        request_priority_class_id=user_class, request_priority_policy=policy
    )

    async def _authenticate(request, **kwargs):
        request.state.api_key = api_key
        request.state.user = user
        return user

    monkeypatch.setattr("gpustack.routes.token.authenticate_request", _authenticate)

    response = await server_auth(
        _request(
            {
                GATEWAY_AUTH_TOKEN_HEADER: GATEWAY_TOKEN,
                "authorization": f"Bearer gpustack_{ACCESS_KEY}_secret",
                "x-higress-llm-model": MODEL,
            }
        ),
        session=object(),
    )

    # Absent, not "0", for a caller with no priority.
    assert response.headers.get(GATEWAY_REQUEST_PRIORITY_HEADER) == expected
    marker = response.headers[AUTH_CACHE_HEADER]
    decoded = JWTManager(secret_key="jwt-secret").decode_jwt_data(marker)
    assert ("priority" in decoded) == (expected is not None)
    assert decoded.get("priority") == (int(expected) if expected else None)


def _with_plugin_contexts(request, plugin_cls):
    request.app.state.plugin_contexts = {
        plugin_cls.__name__: PluginContext(
            name=plugin_cls.__name__,
            app=None,
            cfg=SimpleNamespace(),
            plugin_cls=plugin_cls,
        )
    }
    return request


@pytest.mark.asyncio
async def test_form_b_policy_hook_can_deny_the_inference_path(
    monkeypatch, route_policy
):
    """The gateway verified the credential, not the policy: a denying hook
    must refuse an asserted identity too, instead of the endpoint answering
    200 without a single hook call."""
    _install_asserted_lookups(monkeypatch, _api_key(), _principal())
    _forbid_credential_auth(monkeypatch)

    class DenyingPlugin(Plugin):
        @classmethod
        async def on_authenticated(cls, ctx, request, session, error):
            raise ForbiddenException(message="blocked by policy")

    request = _with_plugin_contexts(
        _request(
            {
                GATEWAY_AUTH_TOKEN_HEADER: GATEWAY_TOKEN,
                GATEWAY_ASSERTED_ACCESS_KEY_HEADER: ACCESS_KEY,
                "x-higress-llm-model": MODEL,
            }
        ),
        DenyingPlugin,
    )

    with pytest.raises(ForbiddenException):
        await server_auth(request, session=object())


@pytest.mark.asyncio
async def test_a_401_policy_rejection_is_not_downgraded_to_anonymous(
    monkeypatch, route_policy
):
    """A hook may reject through any project HTTPException, a 401 included.
    Swallowing it like a missing-credential 401 would serve a PUBLIC model to
    the very request the policy denied, so it propagates instead."""
    route_policy["policy"] = AccessPolicyEnum.PUBLIC

    class RejectingWith401Plugin(Plugin):
        @classmethod
        async def on_authenticated(cls, ctx, request, session, error):
            raise UnauthorizedException(message="blocked by policy")

    @asynccontextmanager
    async def fake_async_session():
        yield object()

    monkeypatch.setattr("gpustack.api.auth.async_session", fake_async_session)
    monkeypatch.setattr(
        "gpustack.api.auth.get_user_from_api_token",
        AsyncMock(return_value=(_principal(), _api_key())),
    )

    request = _with_plugin_contexts(
        _request(
            {
                GATEWAY_AUTH_TOKEN_HEADER: GATEWAY_TOKEN,
                "authorization": f"Bearer gpustack_{ACCESS_KEY}_secret",
                "x-higress-llm-model": MODEL,
            }
        ),
        RejectingWith401Plugin,
    )

    with pytest.raises(UnauthorizedException):
        await server_auth(request, session=object())


@pytest.mark.asyncio
@pytest.mark.parametrize("is_custom", [False, True])
async def test_key_ref_is_withheld_from_a_key_the_gateway_cannot_index(
    monkeypatch, route_policy, is_custom
):
    """A key still awaiting its digest is in neither plugin table, so a ref for
    it names nothing the gateway can validate. Handing one over is not merely
    useless: the plugin mints a marker for that ref, overwrites the server's,
    then refuses its own marker on the fallback pass and falls back to a
    credential ai-proxy has already replaced -- which the server then resolves
    as the SYSTEM principal.

    Custom or generated makes no difference while the switch is on: both are
    bound for ``keys`` and get there on this very authentication, which is what
    backfills the digest."""
    monkeypatch.setattr(envs, "GATEWAY_AUTH_ALLOW_CUSTOM_KEYS", True)
    api_key = _api_key(id=58, is_custom=is_custom, secret_key_digest=None)
    user = _principal()

    async def _authenticate(request, **kwargs):
        request.state.api_key = api_key
        request.state.user = user
        return user

    monkeypatch.setattr("gpustack.routes.token.authenticate_request", _authenticate)

    response = await server_auth(
        _request(
            {
                GATEWAY_AUTH_TOKEN_HEADER: GATEWAY_TOKEN,
                "authorization": f"Bearer gpustack_{ACCESS_KEY}_secret",
                "x-higress-llm-model": MODEL,
            }
        ),
        session=object(),
    )

    assert response.status_code == 200
    assert GATEWAY_ASSERTED_KEY_REF_HEADER not in response.headers


@pytest.mark.asyncio
async def test_the_response_carries_no_upstream_credential(monkeypatch, route_policy):
    """ai-proxy holds the upstream credential statically in ``apiTokens`` since
    the provider config moved there, and the gateway plugin relays no response
    header it was not told to -- so an Authorization here would be a
    cluster-wide credential emitted on every authorization only to be dropped.
    The cookie override is dead for the same reason: the plugin removes client
    cookies itself on the way upstream."""
    api_key = _api_key(id=58, is_custom=True)
    user = _principal()

    async def _authenticate(request, **kwargs):
        request.state.api_key = api_key
        request.state.user = user
        return user

    monkeypatch.setattr("gpustack.routes.token.authenticate_request", _authenticate)

    response = await server_auth(
        _request(
            {
                GATEWAY_AUTH_TOKEN_HEADER: GATEWAY_TOKEN,
                "authorization": f"Bearer gpustack_{ACCESS_KEY}_secret",
                "x-higress-llm-model": MODEL,
            }
        ),
        session=object(),
    )

    assert response.status_code == 200
    assert "authorization" not in {k.lower() for k in response.headers}
    assert "cookie" not in {k.lower() for k in response.headers}


@pytest.mark.asyncio
async def test_the_marker_carries_no_upstream_credential(monkeypatch, route_policy):
    """Same reason, one indirection further: the marker used to carry the
    credential so a fallback pass could replay it."""
    api_key = _api_key()
    user = _principal()

    async def _authenticate(request, **kwargs):
        request.state.api_key = api_key
        request.state.user = user
        return user

    monkeypatch.setattr("gpustack.routes.token.authenticate_request", _authenticate)

    request = _request(
        {
            GATEWAY_AUTH_TOKEN_HEADER: GATEWAY_TOKEN,
            "authorization": f"Bearer gpustack_{ACCESS_KEY}_secret",
            "x-higress-llm-model": MODEL,
            GATEWAY_DOWNSTREAM_CONN_HEADER: "10.42.0.1:64586",
        }
    )
    response = await server_auth(request, session=object())

    claims = request.app.state.jwt_manager.decode_jwt_data(
        response.headers[AUTH_CACHE_HEADER]
    )
    # ``key`` names the key row the caller authenticated as -- an identifier
    # for the cache-hit re-read, not a credential.
    assert set(claims) == {"consumer", "model", "conn", "key"}


CONN = "10.42.0.1:64586"


def _mint_marker(monkeypatch, route_policy, conn=CONN, priority=None, with_key=True):
    """Drive a legitimate authed call and return the server-signed marker it
    emits -- the same value the plugin puts on the upstream request -- along
    with the live rows it was minted from, which the cache hit re-reads.

    Without a key the caller is a cookie session or a Basic credential: the
    consumer names the user alone."""
    api_key = _api_key()
    user = _principal()
    if priority is not None:
        # A class of that value for the user to hold: with no class there is
        # no priority to mint.
        _classes[99] = priority
        user.request_priority_class_id = 99
    _live["users"][user.id] = user
    if with_key:
        _live["keys"][api_key.access_key] = api_key
        _live["keys_by_id"][api_key.id] = api_key

    async def _authenticate(request, **kwargs):
        if with_key:
            request.state.api_key = api_key
        request.state.user = user
        return user

    monkeypatch.setattr("gpustack.routes.token.authenticate_request", _authenticate)

    async def run():
        headers = {
            GATEWAY_AUTH_TOKEN_HEADER: GATEWAY_TOKEN,
            "x-higress-llm-model": MODEL,
            GATEWAY_DOWNSTREAM_CONN_HEADER: conn,
        }
        if with_key:
            headers["authorization"] = f"Bearer gpustack_{ACCESS_KEY}_secret"
        else:
            headers["cookie"] = "session=cookie-token"
        response = await server_auth(_request(headers), session=object())
        return response.headers[AUTH_CACHE_HEADER], response.headers["X-Mse-Consumer"]

    return run


@pytest.mark.asyncio
async def test_a_marker_short_circuits_on_the_connection_it_was_minted_on(
    monkeypatch, route_policy
):
    """The legitimate fallback: an internal redirect on the same client
    connection. It carries no credential and no gateway token -- the marker and
    the matching connection are the whole of what authorises it."""
    marker, consumer = await _mint_marker(monkeypatch, route_policy)()

    # A fresh authenticate that would reject anything reaching it, to prove the
    # short-circuit returns before credential auth is even attempted.
    async def _reject(request, **kwargs):
        raise AssertionError("short-circuit must return before authentication")

    monkeypatch.setattr("gpustack.routes.token.authenticate_request", _reject)

    response = await server_auth(
        _request(
            {
                AUTH_CACHE_HEADER: marker,
                "x-higress-llm-model": MODEL,
                GATEWAY_DOWNSTREAM_CONN_HEADER: CONN,
            }
        ),
        session=object(),
    )

    assert response.status_code == 200
    assert response.headers["X-Mse-Consumer"] == consumer


@pytest.mark.asyncio
async def test_a_cache_hit_reads_the_callers_current_class(monkeypatch, route_policy):
    """The priority a marker carries is a snapshot of the mint, while the
    bound holds when each request runs: a cache hit reads the caller's rows
    again, so whatever the administrator did to the class or the key after
    the mint -- re-value, lower, revoke -- reaches the next request rather
    than the marker's expiry, and nothing stale rides on."""
    marker, _ = await _mint_marker(monkeypatch, route_policy, priority=30)()

    async def _reject(request, **kwargs):
        raise AssertionError("short-circuit must return before authentication")

    monkeypatch.setattr("gpustack.routes.token.authenticate_request", _reject)

    async def hit():
        return await server_auth(
            _request(
                {
                    AUTH_CACHE_HEADER: marker,
                    "x-higress-llm-model": MODEL,
                    GATEWAY_DOWNSTREAM_CONN_HEADER: CONN,
                }
            ),
            session=object(),
        )

    response = await hit()
    assert response.headers[GATEWAY_REQUEST_PRIORITY_HEADER] == "30"

    # The class is re-valued: the hit follows the table, not the marker.
    _classes[99] = -20
    response = await hit()
    assert response.headers[GATEWAY_REQUEST_PRIORITY_HEADER] == "-20"

    # The user is lowered to no class: the hit answers nothing.
    _live["users"][7].request_priority_class_id = None
    response = await hit()
    assert GATEWAY_REQUEST_PRIORITY_HEADER not in response.headers

    # The key is revoked: nothing is answered, not the minted snapshot --
    # even with the user holding a class again.
    _live["users"][7].request_priority_class_id = 99
    _live["keys"][ACCESS_KEY].deleted_at = datetime.now(timezone.utc).replace(
        tzinfo=None
    )
    response = await hit()
    assert GATEWAY_REQUEST_PRIORITY_HEADER not in response.headers

    # The key is expired, the same judgment the asserted identity makes.
    _live["keys"][ACCESS_KEY].deleted_at = None
    _live["keys"][ACCESS_KEY].expires_at = datetime(2020, 1, 1, tzinfo=timezone.utc)
    response = await hit()
    assert GATEWAY_REQUEST_PRIORITY_HEADER not in response.headers

    # A deleted user answers nothing either.
    _live["keys"][ACCESS_KEY].expires_at = None
    response = await hit()
    assert response.headers[GATEWAY_REQUEST_PRIORITY_HEADER] == "-20"
    del _live["users"][7]
    response = await hit()
    assert GATEWAY_REQUEST_PRIORITY_HEADER not in response.headers


@pytest.mark.asyncio
async def test_a_marker_names_the_key_it_was_minted_for(monkeypatch, route_policy):
    """The hit follows the key row the marker carries, not merely its access
    key: a key deleted and recreated under the same access key belongs to a
    different caller, and that replacement's class must not answer for the
    old marker."""
    marker, _ = await _mint_marker(monkeypatch, route_policy, priority=30)()

    # The original row is gone and a replacement carries its access key,
    # under another owner and holding a class of its own.
    del _live["keys"][ACCESS_KEY]
    del _live["keys_by_id"][58]
    replacement = _api_key(id=88, user_id=8, request_priority_class_id=99)
    _live["keys"][ACCESS_KEY] = replacement
    _live["keys_by_id"][replacement.id] = replacement
    _live["users"][8] = _principal(id=8, request_priority_class_id=99)

    response = await server_auth(
        _request(
            {
                AUTH_CACHE_HEADER: marker,
                "x-higress-llm-model": MODEL,
                GATEWAY_DOWNSTREAM_CONN_HEADER: CONN,
            }
        ),
        session=object(),
    )

    assert response.status_code == 200
    assert GATEWAY_REQUEST_PRIORITY_HEADER not in response.headers
    # Nor the replacement's id: the marker named a key that is gone.
    assert GATEWAY_API_KEY_ID_HEADER not in response.headers


@pytest.mark.asyncio
async def test_a_pre_binding_marker_is_matched_by_access_key(monkeypatch, route_policy):
    """A marker minted before the row binding names no key id: the hit falls
    back to the access key, but only to the marker's own user's key. A
    replacement recreated under that name, belonging to someone else, does
    not ride on."""
    _classes[99] = 30
    user = _principal(id=7, request_priority_class_id=99)
    original = _api_key()
    _live["users"][user.id] = user
    _live["keys"][original.access_key] = original
    marker = JWTManager(secret_key="jwt-secret").create_token(
        {
            "consumer": f"{ACCESS_KEY}.gpustack-7",
            "model": MODEL,
            "conn": CONN,
            "priority": 30,
        },
        expires_delta=timedelta(minutes=5),
    )

    async def hit():
        return await server_auth(
            _request(
                {
                    AUTH_CACHE_HEADER: marker,
                    "x-higress-llm-model": MODEL,
                    GATEWAY_DOWNSTREAM_CONN_HEADER: CONN,
                }
            ),
            session=object(),
        )

    assert (await hit()).headers[GATEWAY_REQUEST_PRIORITY_HEADER] == "30"

    replacement = _api_key(id=88, user_id=8)
    _live["keys"][ACCESS_KEY] = replacement
    assert GATEWAY_REQUEST_PRIORITY_HEADER not in (await hit()).headers


@pytest.mark.asyncio
async def test_a_marker_hit_names_the_same_key_as_the_mint_did(
    monkeypatch, route_policy
):
    """A replay is indistinguishable from a fresh authentication: the hit
    re-reads the row the marker names and answers with its id. Once that row
    is gone -- the one thing the re-read exists to catch -- the hit still
    answers the consumer but names no key."""
    marker, _ = await _mint_marker(monkeypatch, route_policy, priority=30)()
    hit = _request(
        {
            AUTH_CACHE_HEADER: marker,
            "x-higress-llm-model": MODEL,
            GATEWAY_DOWNSTREAM_CONN_HEADER: CONN,
        }
    )

    response = await server_auth(hit, session=object())

    assert response.status_code == 200
    assert response.headers[GATEWAY_REQUEST_PRIORITY_HEADER] == "30"
    assert response.headers[GATEWAY_API_KEY_ID_HEADER] == "58"

    del _live["keys_by_id"][58]
    response = await server_auth(hit, session=object())
    assert response.status_code == 200
    assert response.headers["X-Mse-Consumer"] == f"{ACCESS_KEY}.gpustack-7"
    assert GATEWAY_REQUEST_PRIORITY_HEADER not in response.headers
    assert GATEWAY_API_KEY_ID_HEADER not in response.headers


@pytest.mark.asyncio
async def test_a_pre_binding_marker_names_the_key_by_its_access_key(
    monkeypatch, route_policy
):
    """A marker minted before the row binding carries no key id, so the hit
    resolves the key the way that marker always has -- by access key, checked
    to be the marker's own user's -- and names that row."""
    _classes[99] = 30
    user = _principal(id=7, request_priority_class_id=99)
    original = _api_key()
    _live["users"][user.id] = user
    _live["keys"][ACCESS_KEY] = original
    marker = JWTManager(secret_key="jwt-secret").create_token(
        {"consumer": f"{ACCESS_KEY}.gpustack-7", "model": MODEL, "conn": CONN},
        expires_delta=timedelta(minutes=5),
    )

    response = await server_auth(
        _request(
            {
                AUTH_CACHE_HEADER: marker,
                "x-higress-llm-model": MODEL,
                GATEWAY_DOWNSTREAM_CONN_HEADER: CONN,
            }
        ),
        session=object(),
    )

    assert response.headers[GATEWAY_API_KEY_ID_HEADER] == "58"


@pytest.mark.asyncio
async def test_a_cookie_caller_is_never_answered_with_a_key_id(
    monkeypatch, route_policy
):
    """A cookie session has no key on the mint or on the hit."""
    marker, _ = await _mint_marker(monkeypatch, route_policy, with_key=False)()

    response = await server_auth(
        _request(
            {
                AUTH_CACHE_HEADER: marker,
                "x-higress-llm-model": MODEL,
                GATEWAY_DOWNSTREAM_CONN_HEADER: CONN,
            }
        ),
        session=object(),
    )

    assert response.status_code == 200
    assert response.headers["X-Mse-Consumer"] == "gpustack-7"
    assert GATEWAY_API_KEY_ID_HEADER not in response.headers


@pytest.mark.asyncio
async def test_a_cache_hit_applies_a_class_granted_after_the_mint(
    monkeypatch, route_policy
):
    """The re-read runs whether or not the marker names a priority: a caller
    minted with no class and granted one afterwards is answered at it on the
    next request, the same way a lowered class is caught. A hit never
    invents a priority, though -- a caller still without a class is
    answered with none."""
    marker, _ = await _mint_marker(monkeypatch, route_policy)()

    async def hit():
        return await server_auth(
            _request(
                {
                    AUTH_CACHE_HEADER: marker,
                    "x-higress-llm-model": MODEL,
                    GATEWAY_DOWNSTREAM_CONN_HEADER: CONN,
                }
            ),
            session=object(),
        )

    assert GATEWAY_REQUEST_PRIORITY_HEADER not in (await hit()).headers

    _classes[99] = 20
    _live["users"][7].request_priority_class_id = 99
    assert (await hit()).headers[GATEWAY_REQUEST_PRIORITY_HEADER] == "20"


@pytest.mark.asyncio
async def test_a_cache_hit_of_a_keyless_caller_runs_at_the_users_class(
    monkeypatch, route_policy
):
    """A cookie session or a Basic credential carries no key: its consumer
    names the user alone, and the hit resolves the user's class as the full
    authentication path does -- no key is invented from the name, and none
    has to exist for the caller to keep its priority."""
    marker, consumer = await _mint_marker(
        monkeypatch, route_policy, priority=40, with_key=False
    )()
    assert consumer == "gpustack-7"

    response = await server_auth(
        _request(
            {
                AUTH_CACHE_HEADER: marker,
                "x-higress-llm-model": MODEL,
                GATEWAY_DOWNSTREAM_CONN_HEADER: CONN,
            }
        ),
        session=object(),
    )

    assert response.status_code == 200
    assert response.headers[GATEWAY_REQUEST_PRIORITY_HEADER] == "40"

    # Revalued class, caught the same way.
    _classes[99] = 0
    response = await server_auth(
        _request(
            {
                AUTH_CACHE_HEADER: marker,
                "x-higress-llm-model": MODEL,
                GATEWAY_DOWNSTREAM_CONN_HEADER: CONN,
            }
        ),
        session=object(),
    )
    assert response.headers[GATEWAY_REQUEST_PRIORITY_HEADER] == "0"


@pytest.mark.asyncio
async def test_a_marker_minted_without_a_priority_carries_none(
    monkeypatch, route_policy
):
    """A caller with no priority must not come back from a cache hit with
    one: the claim is left out of the marker rather than set to 0."""
    marker, _ = await _mint_marker(monkeypatch, route_policy)()

    claims = JWTManager(secret_key="jwt-secret").decode_jwt_data(marker)

    assert "priority" not in claims


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "replay_conn",
    ["10.42.0.1:51999", "", None],
    ids=["other-connection", "empty-conn", "no-conn-header"],
)
async def test_a_marker_is_refused_off_its_connection(
    monkeypatch, route_policy, replay_conn, caplog
):
    """A worker or third-party provider that captured the marker upstream and
    replays it here is on a connection of its own. Without the matching
    connection the short-circuit does not fire, and the request -- carrying no
    real credential -- is rejected. An empty or absent connection is unbindable
    and refused rather than matched, so a marker minted where no address was
    available cannot be replayed either.

    The marker here carries the victim's connection, so presenting it on any
    other -- a different address, or none at all -- is a binding that is present
    but does not match, which surfaces at INFO as the replay signal. (The benign
    case, a marker minted with no binding, is
    ``test_a_marker_minted_without_a_connection_never_short_circuits``.)"""
    marker, _ = await _mint_marker(monkeypatch, route_policy)()

    async def _reject(request, **kwargs):
        raise UnauthorizedException(message="no credential")

    monkeypatch.setattr("gpustack.routes.token.authenticate_request", _reject)

    headers = {AUTH_CACHE_HEADER: marker, "x-higress-llm-model": MODEL}
    if replay_conn is not None:
        headers[GATEWAY_DOWNSTREAM_CONN_HEADER] = replay_conn

    with caplog.at_level(logging.INFO, logger="gpustack.routes.token"):
        with pytest.raises(UnauthorizedException):
            await server_auth(_request(headers), session=object())

    info = [r for r in caplog.records if r.levelno >= logging.INFO]
    assert any("different connection" in r.message for r in info)


@pytest.mark.asyncio
async def test_a_marker_minted_without_a_connection_never_short_circuits(
    monkeypatch, route_policy, caplog
):
    """When the plugin has no source.address it sends an empty connection, so
    the marker it forwards carries an empty binding. That marker must not
    short-circuit even when replayed with the same empty connection -- an empty
    binding binds nothing, matching the plugin's own 'no address, no marker'
    posture."""
    marker, _ = await _mint_marker(monkeypatch, route_policy, conn="")()

    async def _reject(request, **kwargs):
        raise UnauthorizedException(message="no credential")

    monkeypatch.setattr("gpustack.routes.token.authenticate_request", _reject)

    with caplog.at_level(logging.DEBUG, logger="gpustack.routes.token"):
        with pytest.raises(UnauthorizedException):
            await server_auth(
                _request(
                    {
                        AUTH_CACHE_HEADER: marker,
                        "x-higress-llm-model": MODEL,
                        GATEWAY_DOWNSTREAM_CONN_HEADER: "",
                    }
                ),
                session=object(),
            )

    # Benign: an absent binding is DEBUG, never the INFO replay signal.
    assert any(
        "no connection binding" in r.message and r.levelno == logging.DEBUG
        for r in caplog.records
    )
    assert not [r for r in caplog.records if r.levelno >= logging.INFO]


@pytest.mark.asyncio
@pytest.mark.parametrize("access_key", ["", LEGACY_TOKEN_ACCESS_KEY])
async def test_deployment_token_consumer_uses_only_the_user_identity(
    monkeypatch, route_policy, access_key
):
    """Internal token markers must not change log or rate-limit identities."""
    api_key = _api_key(access_key=access_key)
    user = _principal()

    async def _authenticate(request, **kwargs):
        request.state.api_key = api_key
        request.state.user = user
        return user

    monkeypatch.setattr("gpustack.routes.token.authenticate_request", _authenticate)

    response = await server_auth(
        _request(
            {
                GATEWAY_AUTH_TOKEN_HEADER: GATEWAY_TOKEN,
                "authorization": "Bearer legacy-token",
                "x-higress-llm-model": MODEL,
            }
        ),
        session=object(),
    )

    assert response.headers["X-Mse-Consumer"] == "gpustack-7"
    # A deployment token is a key row, but its id names nothing a usage
    # report can attribute; it answers without the header, as without a ref.
    assert GATEWAY_API_KEY_ID_HEADER not in response.headers


def test_consumer_golden_value():
    """Shared with the plugin's TestFailOpenStillDerivesTheConsumer, in
    extensions/gpustack-ext-auth/failure_test.go.

    The plugin rebuilds this string itself on public routes -- where the server
    never sees the request -- so the two are the same value produced twice, with
    no failure signal if they drift. A change here is a change there.
    """
    from gpustack.routes.token import _build_consumer

    assert (
        _build_consumer("3192253c1f4a9b7e", _principal())
        == "3192253c1f4a9b7e.gpustack-7"
    )


@pytest.mark.asyncio
async def test_a_request_without_a_key_runs_at_the_users_class():
    """A cookie session carries no key, so no key policy applies: under
    CEILING the user still runs at their own class, not at the baseline a
    key of theirs would start from."""
    user = _principal(request_priority_class_id=1, request_priority_policy="CEILING")

    assert await _caller_priority(object(), user, None) == 10
    with_key = _api_key(request_priority_class_id=None)
    assert await _caller_priority(object(), user, with_key) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "credential_header",
    [
        ("authorization", f"Bearer gpustack_{ACCESS_KEY}_secret"),
        ("x-api-key", f"gpustack_{ACCESS_KEY}_secret"),
    ],
    ids=["bearer-with-cookie", "x-api-key-with-cookie"],
)
async def test_form_a_api_key_overrides_session_cookie_in_consumer(
    monkeypatch, route_policy, credential_header
):
    """When both a session cookie and an explicit API key reach /token-auth,
    the API key determines X-Mse-Consumer."""
    key_user = _principal(id=7)
    api_key = _api_key(id=58, user_id=7, access_key=ACCESS_KEY)
    cookie_spy = AsyncMock(
        side_effect=AssertionError("cookie auth must not override an explicit API key")
    )
    monkeypatch.setattr("gpustack.api.auth.get_user_from_jwt_token", cookie_spy)
    monkeypatch.setattr(
        "gpustack.api.auth.get_user_from_api_token",
        AsyncMock(return_value=(key_user, api_key)),
    )

    header_name, header_val = credential_header
    req = _request(
        {
            GATEWAY_AUTH_TOKEN_HEADER: GATEWAY_TOKEN,
            header_name: header_val,
            "x-higress-llm-model": MODEL,
        }
    )
    req.cookies = {"gpustack_session": "valid-admin-session-jwt"}

    response = await server_auth(req, session=object())

    assert response.status_code == 200
    assert response.headers["X-Mse-Consumer"] == f"{ACCESS_KEY}.gpustack-7"
    cookie_spy.assert_not_awaited()


@pytest.mark.asyncio
async def test_form_a_invalid_bearer_with_session_cookie_is_rejected(
    monkeypatch, route_policy
):
    """An invalid Bearer key alongside a valid session cookie must fail 401 on
    non-PUBLIC routes instead of admitting the request under the cookie."""
    cookie_spy = AsyncMock(
        side_effect=AssertionError("cookie auth must not mask an invalid Bearer key")
    )
    monkeypatch.setattr("gpustack.api.auth.get_user_from_jwt_token", cookie_spy)
    monkeypatch.setattr(
        "gpustack.api.auth.get_user_from_api_token",
        AsyncMock(return_value=(None, None)),
    )

    req = _request(
        {
            GATEWAY_AUTH_TOKEN_HEADER: GATEWAY_TOKEN,
            "authorization": "Bearer gpustack_bad_secret",
            "x-higress-llm-model": MODEL,
        }
    )
    req.cookies = {"gpustack_session": "valid-admin-session-jwt"}

    with pytest.raises(UnauthorizedException):
        await server_auth(req, session=object())

    cookie_spy.assert_not_awaited()


# ---------------------------------------------------------------------------
# EdgeAuthFamily: route-name resolution, fallbacks, resource cache, plugins
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "route_name, expected",
    [
        ("ai-route-route-42.internal", ResourceRef(kind="model_route", id=42)),
        (
            "gpustack-system/ai-route-route-42.internal",
            ResourceRef(kind="model_route", id=42),
        ),
        (
            "gpustack-system/ai-route-route-42.fallback.internal",
            ResourceRef(kind="model_route", id=42),
        ),
        (
            "ai-route-route-7.fallback.internal",
            ResourceRef(kind="model_route", id=7),
        ),
        (
            "tenant/sub/ai-route-route-99.internal",
            ResourceRef(kind="model_route", id=99),
        ),
        ("", None),
        ("gpustack-system/other-route-42.internal", None),
        ("ai-route-route-.internal", None),
        ("ai-route-route-abc.internal", None),
        ("ai-route-route-42", None),
        ("ai-route-route-42.other", None),
        ("ai-route-route-0.internal", None),
        ("ai-route-route--5.internal", None),
        ("ai-route-route-2147483648.internal", None),
        ("ai-route-route-42.fallback.internal.internal", None),
    ],
)
def test_parse_model_route_resource(route_name, expected):
    assert parse_model_route_resource(route_name) == expected


def test_model_route_prefix_matches_gateway_utils_constant():
    assert MODEL_ROUTE_INGRESS_PREFIX == model_route_ingress_prefix


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "route_name",
    [
        "ai-route-route-42.internal",
        "gpustack-system/ai-route-route-42.internal",
        "gpustack-system/ai-route-route-42.fallback.internal",
    ],
)
async def test_route_name_path_authorizes_by_id_without_name_lookup(
    monkeypatch, route_name
):
    by_name_mock = AsyncMock(
        side_effect=AssertionError("get_model_auth_info_by_name must not be called")
    )
    by_id_mock = AsyncMock(return_value=(AccessPolicyEnum.AUTHED, MODEL))
    allowed_calls = []

    class _ModelRouteService:
        def __init__(self, session):
            pass

        async def get_model_auth_info_by_name(self, name):
            return await by_name_mock(name)

        async def get_model_auth_info_by_id(self, route_id):
            return await by_id_mock(route_id)

    class _UserService:
        def __init__(self, session):
            pass

        async def model_allowed_for_user(self, model_name, user_id, api_key):
            allowed_calls.append((model_name, user_id, api_key.id))
            return True

    monkeypatch.setattr("gpustack.routes.token.ModelRouteService", _ModelRouteService)
    monkeypatch.setattr("gpustack.routes.token.UserService", _UserService)

    api_key = _api_key(id=58)
    user = _principal(id=7)
    _install_asserted_lookups(monkeypatch, api_key, user)
    _forbid_credential_auth(monkeypatch)

    # Works even without x-higress-llm-model because the route id resolves the
    # route record and its effective model name.
    response = await server_auth(
        _request(
            {
                GATEWAY_AUTH_TOKEN_HEADER: GATEWAY_TOKEN,
                GATEWAY_ASSERTED_ACCESS_KEY_HEADER: ACCESS_KEY,
                GATEWAY_ROUTE_NAME_HEADER: route_name,
                GATEWAY_DOWNSTREAM_CONN_HEADER: CONN,
            }
        ),
        session=object(),
    )

    assert response.status_code == 200
    assert response.headers["X-Mse-Consumer"] == f"{ACCESS_KEY}.gpustack-7"
    assert response.headers[GATEWAY_API_KEY_ID_HEADER] == "58"
    by_id_mock.assert_awaited_once_with(42)
    by_name_mock.assert_not_awaited()
    assert allowed_calls == [(MODEL, 7, 58)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "policy, caller_kind",
    [
        (AccessPolicyEnum.AUTHED, "form_a_ref"),
        (AccessPolicyEnum.AUTHED, "form_b"),
        (AccessPolicyEnum.PUBLIC, "anonymous"),
    ],
)
async def test_route_name_and_legacy_paths_emit_identical_headers(
    monkeypatch, policy, caller_kind
):
    """Both paths share the single response builder so every non-cache header
    is byte-identical for the same route and caller."""
    monkeypatch.setattr(envs, "GATEWAY_AUTH_ALLOW_CUSTOM_KEYS", False)

    class _ModelRouteService:
        def __init__(self, session):
            pass

        async def get_model_auth_info_by_name(self, name):
            return policy, "registration-token"

        async def get_model_auth_info_by_id(self, route_id):
            return policy, MODEL

    class _UserService:
        def __init__(self, session):
            pass

        async def model_allowed_for_user(self, model_name, user_id, api_key):
            return True

    monkeypatch.setattr("gpustack.routes.token.ModelRouteService", _ModelRouteService)
    monkeypatch.setattr("gpustack.routes.token.UserService", _UserService)

    user = _principal(id=7, request_priority_class_id=1)
    api_key = _api_key(id=58, is_custom=(caller_kind == "form_a_ref"))
    base_headers = {
        GATEWAY_AUTH_TOKEN_HEADER: GATEWAY_TOKEN,
        GATEWAY_DOWNSTREAM_CONN_HEADER: CONN,
    }
    if caller_kind == "form_b":
        _install_asserted_lookups(monkeypatch, api_key, user)
        _forbid_credential_auth(monkeypatch)
        base_headers[GATEWAY_ASSERTED_ACCESS_KEY_HEADER] = ACCESS_KEY
    elif caller_kind == "form_a_ref":

        async def _authenticate(request, **kwargs):
            request.state.api_key = api_key
            request.state.user = user
            return user

        monkeypatch.setattr("gpustack.routes.token.authenticate_request", _authenticate)
        base_headers["authorization"] = f"Bearer gpustack_{ACCESS_KEY}_secret"
    else:

        async def _unauthed(request, **kwargs):
            raise UnauthorizedException(message="Invalid authentication credentials")

        monkeypatch.setattr("gpustack.routes.token.authenticate_request", _unauthed)

    legacy_resp = await server_auth(
        _request({**base_headers, "x-higress-llm-model": MODEL}),
        session=object(),
    )
    route_resp = await server_auth(
        _request(
            {
                **base_headers,
                "x-higress-llm-model": MODEL,
                GATEWAY_ROUTE_NAME_HEADER: "gpustack-system/ai-route-route-42.internal",
            }
        ),
        session=object(),
    )

    assert route_resp.status_code == legacy_resp.status_code == 200
    assert set(route_resp.headers.keys()) == set(legacy_resp.headers.keys())
    assert AUTH_CACHE_HEADER in route_resp.headers
    for header in route_resp.headers:
        if header.lower() == AUTH_CACHE_HEADER.lower():
            continue
        assert route_resp.headers[header] == legacy_resp.headers[header]


@pytest.mark.asyncio
async def test_route_name_path_enforces_scope_not_found_and_forbidden(monkeypatch):
    state = {"by_id": (AccessPolicyEnum.AUTHED, MODEL), "allowed": True}

    class _ModelRouteService:
        def __init__(self, session):
            pass

        async def get_model_auth_info_by_id(self, route_id):
            return state["by_id"]

    class _UserService:
        def __init__(self, session):
            pass

        async def model_allowed_for_user(self, model_name, user_id, api_key):
            return state["allowed"]

    monkeypatch.setattr("gpustack.routes.token.ModelRouteService", _ModelRouteService)
    monkeypatch.setattr("gpustack.routes.token.UserService", _UserService)

    user = _principal(id=7)
    bad_scope_key = _api_key(id=58, scope=[PermissionScope.MANAGEMENT])
    _install_asserted_lookups(monkeypatch, bad_scope_key, user)
    _forbid_credential_auth(monkeypatch)

    headers = {
        GATEWAY_AUTH_TOKEN_HEADER: GATEWAY_TOKEN,
        GATEWAY_ASSERTED_ACCESS_KEY_HEADER: ACCESS_KEY,
        GATEWAY_ROUTE_NAME_HEADER: "gpustack-system/ai-route-route-42.internal",
    }

    # Missing inference scope -> 403.
    with pytest.raises(ForbiddenException):
        await server_auth(_request(headers), session=object())

    # Valid scope, denied by UserService -> 403.
    _install_asserted_lookups(
        monkeypatch, _api_key(id=58, scope=[PermissionScope.INFERENCE]), user
    )
    state["allowed"] = False
    with pytest.raises(ForbiddenException):
        await server_auth(_request(headers), session=object())

    # Missing route by id -> 404 for authenticated caller.
    state["by_id"] = None
    with pytest.raises(NotFoundException):
        await server_auth(_request(headers), session=object())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "route_name",
    [
        None,
        "gpustack-system/unknown-prefix-42.internal",
        "gpustack-system/ai-route-route-notanint.internal",
    ],
    ids=["header-absent", "unknown-prefix", "unparsable-id"],
)
async def test_fallbacks_to_legacy_model_name_path(monkeypatch, route_name):
    by_name_mock = AsyncMock(return_value=(AccessPolicyEnum.AUTHED, "reg-token"))
    by_id_mock = AsyncMock(
        side_effect=AssertionError("by-id lookup must not run on fallback")
    )

    class _ModelRouteService:
        def __init__(self, session):
            pass

        async def get_model_auth_info_by_name(self, name):
            return await by_name_mock(name)

        async def get_model_auth_info_by_id(self, route_id):
            return await by_id_mock(route_id)

    class _UserService:
        def __init__(self, session):
            pass

        async def model_allowed_for_user(self, model_name, user_id, api_key):
            return True

    monkeypatch.setattr("gpustack.routes.token.ModelRouteService", _ModelRouteService)
    monkeypatch.setattr("gpustack.routes.token.UserService", _UserService)

    _install_asserted_lookups(monkeypatch, _api_key(), _principal())
    _forbid_credential_auth(monkeypatch)

    headers = {
        GATEWAY_AUTH_TOKEN_HEADER: GATEWAY_TOKEN,
        GATEWAY_ASSERTED_ACCESS_KEY_HEADER: ACCESS_KEY,
        "x-higress-llm-model": MODEL,
    }
    if route_name is not None:
        headers[GATEWAY_ROUTE_NAME_HEADER] = route_name

    response = await server_auth(_request(headers), session=object())

    assert response.status_code == 200
    by_name_mock.assert_awaited_once_with(MODEL)
    by_id_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_unparsable_route_name_logs_once_per_route_name_at_debug(
    monkeypatch, route_policy, caplog
):
    token_module._logged_unparsable_route_names.clear()
    _install_asserted_lookups(monkeypatch, _api_key(), _principal())
    _forbid_credential_auth(monkeypatch)

    bad_a = "gpustack-system/ai-route-route-badA.internal"
    bad_b = "gpustack-system/ai-route-route-badB.internal"

    with caplog.at_level(logging.DEBUG, logger="gpustack.routes.token"):
        for route_name in (bad_a, bad_a, bad_b):
            response = await server_auth(
                _request(
                    {
                        GATEWAY_AUTH_TOKEN_HEADER: GATEWAY_TOKEN,
                        GATEWAY_ASSERTED_ACCESS_KEY_HEADER: ACCESS_KEY,
                        GATEWAY_ROUTE_NAME_HEADER: route_name,
                        "x-higress-llm-model": MODEL,
                    }
                ),
                session=object(),
            )
            assert response.status_code == 200

    debug_msgs = [
        r.message
        for r in caplog.records
        if r.levelno == logging.DEBUG and "Unparsable route name" in r.message
    ]
    assert len(debug_msgs) == 2
    assert sum(bad_a in m for m in debug_msgs) == 1
    assert sum(bad_b in m for m in debug_msgs) == 1


@pytest.mark.asyncio
async def test_resource_cache_hit_miss_and_legacy_marker(monkeypatch):
    class _ModelRouteService:
        def __init__(self, session):
            pass

        async def get_model_auth_info_by_id(self, route_id):
            return AccessPolicyEnum.AUTHED, f"model-{route_id}"

    class _UserService:
        def __init__(self, session):
            pass

        async def model_allowed_for_user(self, model_name, user_id, api_key):
            return True

        async def get_by_id(self, user_id):
            return _live["users"].get(user_id)

    monkeypatch.setattr("gpustack.routes.token.ModelRouteService", _ModelRouteService)
    monkeypatch.setattr("gpustack.routes.token.UserService", _UserService)

    user = _principal(id=7, request_priority_class_id=1)
    api_key = _api_key(id=58, access_key=ACCESS_KEY, user_id=7)
    _live["users"][user.id] = user
    _live["keys"][api_key.access_key] = api_key
    _live["keys_by_id"][api_key.id] = api_key

    _install_asserted_lookups(monkeypatch, api_key, user)
    _forbid_credential_auth(monkeypatch)

    mint_resp = await server_auth(
        _request(
            {
                GATEWAY_AUTH_TOKEN_HEADER: GATEWAY_TOKEN,
                GATEWAY_ASSERTED_ACCESS_KEY_HEADER: ACCESS_KEY,
                GATEWAY_ROUTE_NAME_HEADER: "gpustack-system/ai-route-route-42.internal",
                GATEWAY_DOWNSTREAM_CONN_HEADER: CONN,
            }
        ),
        session=object(),
    )
    marker = mint_resp.headers[AUTH_CACHE_HEADER]
    claims = JWTManager(secret_key="jwt-secret").decode_jwt_data(marker)
    assert claims["family"] == "model_route"
    assert claims["resource"] == {"kind": "model_route", "id": 42}
    assert "model" not in claims

    # Same key and same route (including fallback twin) -> cache hit before auth.
    hit_resp = await server_auth(
        _request(
            {
                AUTH_CACHE_HEADER: marker,
                GATEWAY_ROUTE_NAME_HEADER: (
                    "gpustack-system/ai-route-route-42.fallback.internal"
                ),
                GATEWAY_DOWNSTREAM_CONN_HEADER: CONN,
            }
        ),
        session=object(),
    )
    assert hit_resp.status_code == 200
    assert hit_resp.headers["X-Mse-Consumer"] == f"{ACCESS_KEY}.gpustack-7"
    assert hit_resp.headers[GATEWAY_REQUEST_PRIORITY_HEADER] == "10"
    assert hit_resp.headers[GATEWAY_API_KEY_ID_HEADER] == "58"

    # Different route -> cache miss (falls through to auth; no credentials -> 401).
    async def _unauthed(request, **kwargs):
        raise UnauthorizedException(message="no credential")

    monkeypatch.setattr("gpustack.routes.token.authenticate_request", _unauthed)
    with pytest.raises(UnauthorizedException):
        await server_auth(
            _request(
                {
                    AUTH_CACHE_HEADER: marker,
                    GATEWAY_ROUTE_NAME_HEADER: (
                        "gpustack-system/ai-route-route-99.internal"
                    ),
                    GATEWAY_DOWNSTREAM_CONN_HEADER: CONN,
                }
            ),
            session=object(),
        )

    # Different asserted key on the same route & connection -> cache miss,
    # authenticates the new key instead of returning the cached caller.
    other_user = _principal(id=8)
    other_key = _api_key(id=99, access_key="aaaaaaaaaaaaaaaa", user_id=8)
    _install_asserted_lookups(monkeypatch, other_key, other_user)
    diff_key_resp = await server_auth(
        _request(
            {
                GATEWAY_AUTH_TOKEN_HEADER: GATEWAY_TOKEN,
                GATEWAY_ASSERTED_ACCESS_KEY_HEADER: other_key.access_key,
                AUTH_CACHE_HEADER: marker,
                GATEWAY_ROUTE_NAME_HEADER: "gpustack-system/ai-route-route-42.internal",
                GATEWAY_DOWNSTREAM_CONN_HEADER: CONN,
            }
        ),
        session=object(),
    )
    assert diff_key_resp.status_code == 200
    assert diff_key_resp.headers["X-Mse-Consumer"] == "aaaaaaaaaaaaaaaa.gpustack-8"

    # Legacy marker (no resource claim) on the route-name path -> clean miss,
    # never an error.
    legacy_marker = JWTManager(secret_key="jwt-secret").create_token(
        {"consumer": f"{ACCESS_KEY}.gpustack-7", "model": MODEL, "conn": CONN},
        expires_delta=timedelta(minutes=5),
    )
    with pytest.raises(UnauthorizedException):
        await server_auth(
            _request(
                {
                    AUTH_CACHE_HEADER: legacy_marker,
                    GATEWAY_ROUTE_NAME_HEADER: (
                        "gpustack-system/ai-route-route-42.internal"
                    ),
                    GATEWAY_DOWNSTREAM_CONN_HEADER: CONN,
                }
            ),
            session=object(),
        )


@pytest.mark.asyncio
async def test_plugin_family_dispatch_and_decision_controls_response(
    monkeypatch, caplog
):
    captured = []
    decision_box = {"value": Decision(allowed=True, priority=25, cacheable=True)}

    def _parse_mcp(route_name: str):
        leaf = route_name.rsplit("/", 1)[-1]
        if not leaf.startswith("mcp-route-") or not leaf.endswith(".internal"):
            return None
        raw = leaf[len("mcp-route-") : -len(".internal")]
        return ResourceRef(kind="mcp_server", id=int(raw)) if raw.isdigit() else None

    async def _authorize_mcp(ctx):
        captured.append(ctx)
        decision = decision_box["value"]
        # Even if a plugin attaches an extra attribute, core ignores it.
        decision.headers = {"X-Injected-By-Plugin": "should-never-appear"}
        return decision

    mcp_family = EdgeAuthFamily(
        name="mcp_server",
        route_match=RouteMatch(regexes=(r"^mcp-route-",), prefixes=("mcp-route-",)),
        path_match=PathMatch(),
        parse_resource=_parse_mcp,
        authorize=_authorize_mcp,
    )

    class McpTestPlugin(Plugin):
        @classmethod
        def edge_auth_families(cls, ctx):
            return [mcp_family]

    user = _principal(id=7)
    api_key = _api_key(id=58)
    _install_asserted_lookups(monkeypatch, api_key, user)
    _forbid_credential_auth(monkeypatch)

    req = _with_plugin_contexts(
        _request(
            {
                GATEWAY_AUTH_TOKEN_HEADER: GATEWAY_TOKEN,
                GATEWAY_ASSERTED_ACCESS_KEY_HEADER: ACCESS_KEY,
                GATEWAY_ROUTE_NAME_HEADER: "gpustack-system/mcp-route-11.internal",
                GATEWAY_DOWNSTREAM_CONN_HEADER: CONN,
                "x-envoy-original-path": "/mcp/server-11/sse",
            }
        ),
        McpTestPlugin,
    )
    resp = await server_auth(req, session=object())

    assert resp.status_code == 200
    assert len(captured) == 1
    ctx = captured[0]
    assert ctx.resource == ResourceRef(kind="mcp_server", id=11)
    assert ctx.user is user
    assert ctx.api_key is api_key
    assert ctx.auth_method == "gateway_asserted"
    assert ctx.raw_path == "/mcp/server-11/sse"
    assert resp.headers["X-Mse-Consumer"] == f"{ACCESS_KEY}.gpustack-7"
    assert resp.headers[GATEWAY_REQUEST_PRIORITY_HEADER] == "25"
    assert resp.headers[GATEWAY_API_KEY_ID_HEADER] == "58"
    assert AUTH_CACHE_HEADER in resp.headers
    assert "x-injected-by-plugin" not in {k.lower() for k in resp.headers}

    claims = JWTManager(secret_key="jwt-secret").decode_jwt_data(
        resp.headers[AUTH_CACHE_HEADER]
    )
    assert claims["family"] == "mcp_server"
    assert claims["resource"] == {"kind": "mcp_server", "id": 11}

    # cacheable=False omits the cache marker header.
    decision_box["value"] = Decision(allowed=True, cacheable=False)
    no_cache_resp = await server_auth(req, session=object())
    assert no_cache_resp.status_code == 200
    assert AUTH_CACHE_HEADER not in no_cache_resp.headers

    # allowed=False logs reason and raises 403.
    decision_box["value"] = Decision(allowed=False, reason="mcp policy denied")
    with caplog.at_level(logging.INFO, logger="gpustack.routes.token"):
        with pytest.raises(ForbiddenException) as exc_info:
            await server_auth(req, session=object())
    assert exc_info.value.message == "mcp policy denied"
    assert any("mcp policy denied" in r.message for r in caplog.records)


@pytest.mark.asyncio
async def test_plugin_family_anonymous_requires_explicit_anonymous_decision(
    monkeypatch,
):
    decision_box = {"value": Decision(allowed=True, anonymous=False)}

    async def _authorize(ctx):
        return decision_box["value"]

    family = EdgeAuthFamily(
        name="custom",
        route_match=RouteMatch(prefixes=("custom-",)),
        path_match=PathMatch(),
        parse_resource=lambda r: ResourceRef(kind="custom", id=r.rsplit("/", 1)[-1]),
        authorize=_authorize,
    )

    class CustomPlugin(Plugin):
        @classmethod
        def edge_auth_families(cls, ctx):
            return [family]

    async def _unauthed(request, **kwargs):
        raise UnauthorizedException(message="Invalid authentication credentials")

    monkeypatch.setattr("gpustack.routes.token.authenticate_request", _unauthed)

    req = _with_plugin_contexts(
        _request(
            {
                GATEWAY_AUTH_TOKEN_HEADER: GATEWAY_TOKEN,
                GATEWAY_ROUTE_NAME_HEADER: "gpustack-system/custom-1.internal",
            }
        ),
        CustomPlugin,
    )

    # Even with allowed=True, anonymous=False rejects an anonymous caller with 401.
    with pytest.raises(UnauthorizedException):
        await server_auth(req, session=object())

    # Explicitly setting anonymous=True admits the anonymous caller.
    decision_box["value"] = Decision(allowed=True, anonymous=True)
    resp = await server_auth(req, session=object())
    assert resp.status_code == 200
    assert resp.headers["X-Mse-Consumer"] == "none"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path_header",
    [
        "x-envoy-original-path",
        "x-original-uri",
        "x-forwarded-uri",
        "x-gpustack-original-path",
    ],
)
async def test_path_fallback_strips_query_string_before_matching(
    monkeypatch, path_header
):
    """Forwarded URI headers can include a query string; path-fallback matching
    and ``parse_resource`` must see only the path component."""
    seen_paths = []

    def _parse_path(raw: str):
        seen_paths.append(raw)
        if raw == "/custom/exact":
            return ResourceRef(kind="custom", id="exact")
        return None

    async def _authorize(ctx):
        assert ctx.raw_path == "/custom/exact"
        assert ctx.resource == ResourceRef(kind="custom", id="exact")
        return Decision(allowed=True, cacheable=False)

    family = EdgeAuthFamily(
        name="custom_path",
        route_match=RouteMatch(),
        path_match=PathMatch(exact=("/custom/exact",)),
        parse_resource=_parse_path,
        authorize=_authorize,
    )

    class PathFallbackPlugin(Plugin):
        @classmethod
        def edge_auth_families(cls, ctx):
            return [family]

    _install_asserted_lookups(monkeypatch, _api_key(), _principal())
    _forbid_credential_auth(monkeypatch)

    req = _with_plugin_contexts(
        _request(
            {
                GATEWAY_AUTH_TOKEN_HEADER: GATEWAY_TOKEN,
                GATEWAY_ASSERTED_ACCESS_KEY_HEADER: ACCESS_KEY,
                path_header: "/custom/exact?foo=bar&baz=1",
            }
        ),
        PathFallbackPlugin,
    )
    resp = await server_auth(req, session=object())

    assert resp.status_code == 200
    assert seen_paths == ["/custom/exact"]


@pytest.mark.asyncio
async def test_family_marker_with_unparsable_route_and_no_model_header_misses(
    monkeypatch,
):
    """A family-scoped marker without a ``model`` claim must never satisfy the
    legacy cache branch when route-name parsing fails and ``x-higress-llm-model``
    is absent."""
    token_module._logged_unparsable_route_names.clear()
    family_marker = JWTManager(secret_key="jwt-secret").create_token(
        {
            "consumer": f"{ACCESS_KEY}.gpustack-7",
            "family": "model_route",
            "resource": {"kind": "model_route", "id": 42},
            "conn": CONN,
            "key": 58,
        },
        expires_delta=timedelta(minutes=5),
    )

    async def _unauthed(request, **kwargs):
        raise UnauthorizedException(message="no credential")

    monkeypatch.setattr("gpustack.routes.token.authenticate_request", _unauthed)

    with pytest.raises(UnauthorizedException):
        await server_auth(
            _request(
                {
                    AUTH_CACHE_HEADER: family_marker,
                    GATEWAY_ROUTE_NAME_HEADER: (
                        "gpustack-system/ai-route-route-unparsable.internal"
                    ),
                    GATEWAY_DOWNSTREAM_CONN_HEADER: CONN,
                }
            ),
            session=object(),
        )
