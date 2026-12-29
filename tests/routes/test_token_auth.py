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
from typing import Dict
from unittest.mock import AsyncMock

import pytest

from gpustack.security import LEGACY_TOKEN_ACCESS_KEY
from starlette.datastructures import Headers

from gpustack import envs
from gpustack.api.auth import (
    GATEWAY_ASSERTED_ACCESS_KEY_HEADER,
    GATEWAY_ASSERTED_KEY_REF_HEADER,
    GATEWAY_AUTH_TOKEN_HEADER,
    GATEWAY_DOWNSTREAM_CONN_HEADER,
    GATEWAY_REQUEST_PRIORITY_HEADER,
)
from gpustack.api.exceptions import (
    ForbiddenException,
    NotFoundException,
    UnauthorizedException,
)
from gpustack.extension import Plugin, PluginContext
from gpustack.gateway.utils import MCP_HUB_PATH
from gpustack.routes.token import (
    _authorize_mcp_server,
    _caller_priority,
    server_auth,
)
from gpustack.schemas.api_keys import PermissionScope
from gpustack.schemas.model_routes import AccessPolicyEnum
from gpustack.schemas.mcp_servers import McpServerStateEnum
from gpustack.schemas.principals import PrincipalType
from gpustack.security import AUTH_CACHE_HEADER, JWTManager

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

    async def user_one_by_id(session, user_id, *args, **kwargs):
        return _live["users"].get(user_id)

    async def key_one_by_id(session, key_id, *args, **kwargs):
        return _live["keys_by_id"].get(key_id)

    async def key_one_by_fields(session, fields, *args, **kwargs):
        return _live["keys"].get(fields.get("access_key"))

    monkeypatch.setattr("gpustack.routes.token.User.one_by_id", user_one_by_id)
    monkeypatch.setattr("gpustack.routes.token.ApiKey.one_by_id", key_one_by_id)
    monkeypatch.setattr("gpustack.routes.token.ApiKey.one_by_fields", key_one_by_fields)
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

    monkeypatch.setattr("gpustack.routes.token.ModelRouteService", _ModelRouteService)
    monkeypatch.setattr("gpustack.routes.token.UserService", _UserService)
    return state


def _install_asserted_lookups(monkeypatch, api_key, user):
    class _APIKeyService:
        def __init__(self, session):
            pass

        async def get_by_access_key(self, access_key):
            return api_key

    class _AuthUserService:
        def __init__(self, session):
            pass

        async def get_by_id(self, user_id):
            return user

    async def _one_by_id(session, key_id):
        return api_key

    monkeypatch.setattr("gpustack.api.auth.APIKeyService", _APIKeyService)
    monkeypatch.setattr("gpustack.api.auth.UserService", _AuthUserService)
    monkeypatch.setattr("gpustack.api.auth.ApiKey.one_by_id", _one_by_id)


def _mcp_server(**overrides):
    fields = {
        "id": 7,
        "slug": "docs",
        "state": McpServerStateEnum.ENABLED,
        "deleted_at": None,
        "access_policy": AccessPolicyEnum.PUBLIC,
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _install_mcp_path_lookup(monkeypatch, servers):
    """Stand in for the two lookups a public path resolves through.

    ``servers`` maps ``(owner_name, slug)`` to the row the path names. The
    owner segment must resolve to a live Org -- the stub answers nothing for
    another kind -- and a row the lookup does not return is no server.
    """
    owner_ids = {}
    for owner_name, _ in servers:
        owner_ids.setdefault(owner_name, len(owner_ids) + 1)

    async def principal_one_by_fields(session, fields, *args, **kwargs):
        assert fields["kind"] is PrincipalType.ORG and fields["deleted_at"] is None
        owner_id = owner_ids.get(fields["name"])
        return None if owner_id is None else SimpleNamespace(id=owner_id)

    async def server_one_by_fields(session, fields, *args, **kwargs):
        if fields["deleted_at"] is not None:
            return None
        for (owner_name, slug), server in servers.items():
            if (
                owner_ids[owner_name] == fields["owner_principal_id"]
                and slug == fields["slug"]
            ):
                return server
        return None

    monkeypatch.setattr(
        "gpustack.routes.token.Principal.one_by_fields", principal_one_by_fields
    )
    monkeypatch.setattr(
        "gpustack.routes.token.McpServer.one_by_fields", server_one_by_fields
    )


def _forbid_mcp_lookup(monkeypatch):
    async def _fail(*args, **kwargs):
        raise AssertionError("the MCP lookup must not run for a model route")

    monkeypatch.setattr("gpustack.routes.token._live_mcp_server_by_path", _fail)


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
async def test_a_model_restricted_key_is_denied_on_the_mcp_branch(monkeypatch):
    """An MCP request has no model, so a key narrowed to a model list can
    never satisfy the restriction. It must be denied with the same 403 shape
    as a model denial, not silently treated as an unrestricted key."""
    monkeypatch.setattr(
        "gpustack.routes.token.mcp_server_allowed_for_user",
        AsyncMock(return_value=True),
    )
    _install_mcp_path_lookup(monkeypatch, {("default", "docs"): _mcp_server()})
    _install_asserted_lookups(
        monkeypatch,
        _api_key(allowed_model_names=["other/model"]),
        _principal(),
    )
    _forbid_credential_auth(monkeypatch)

    with pytest.raises(ForbiddenException) as raised:
        await server_auth(
            _request(
                {
                    GATEWAY_AUTH_TOKEN_HEADER: GATEWAY_TOKEN,
                    GATEWAY_ASSERTED_ACCESS_KEY_HEADER: ACCESS_KEY,
                    "x-original-uri": "/mcp/default/docs",
                }
            ),
            session=object(),
        )

    assert raised.value.message == "Not allowed to access MCP server docs"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path",
    [
        "/mcp/default/docs",
        "/mcp/default/docs/",
        "/mcp/default/docs?protocolVersion=2025-06-18",
        "/mcp/default/docs?x=1#fragment",
    ],
)
async def test_the_mcp_branch_authorizes_the_server_the_path_names(monkeypatch, path):
    """The path is what the router matched on, so it is the server the branch
    authorizes. A header naming some other server -- a public one, say -- is
    not read: at ext-auth time it is still the client's own copy."""
    checked = []

    async def _allowed(session, server, user):
        checked.append(server.slug)
        return True

    monkeypatch.setattr("gpustack.routes.token.mcp_server_allowed_for_user", _allowed)
    _install_mcp_path_lookup(monkeypatch, {("default", "docs"): _mcp_server()})
    _install_asserted_lookups(monkeypatch, _api_key(), _principal())
    _forbid_credential_auth(monkeypatch)

    response = await server_auth(
        _request(
            {
                GATEWAY_AUTH_TOKEN_HEADER: GATEWAY_TOKEN,
                GATEWAY_ASSERTED_ACCESS_KEY_HEADER: ACCESS_KEY,
                "x-original-uri": path,
                # Some public server's id. Must not matter.
                "x-gpustack-mcp-server": "99",
            }
        ),
        session=object(),
    )

    assert response.status_code == 200
    assert checked == ["docs"]


@pytest.mark.asyncio
async def test_the_mcp_branch_falls_back_to_the_forwarded_uri(monkeypatch):
    """The plugin sets both headers from the same path; either may be the one
    that reaches the server."""
    monkeypatch.setattr(
        "gpustack.routes.token.mcp_server_allowed_for_user",
        AsyncMock(return_value=True),
    )
    _install_mcp_path_lookup(monkeypatch, {("default", "docs"): _mcp_server()})
    _install_asserted_lookups(monkeypatch, _api_key(), _principal())
    _forbid_credential_auth(monkeypatch)

    response = await server_auth(
        _request(
            {
                GATEWAY_AUTH_TOKEN_HEADER: GATEWAY_TOKEN,
                GATEWAY_ASSERTED_ACCESS_KEY_HEADER: ACCESS_KEY,
                "x-forwarded-uri": "/mcp/default/docs",
            }
        ),
        session=object(),
    )

    assert response.status_code == 200


@pytest.mark.asyncio
async def test_a_restricted_server_stays_denied_with_a_public_id_in_the_header(
    monkeypatch,
):
    """The exploit the path closes: ask for a server the caller holds no grant
    on, and name a public one in the header, hoping the branch authorizes the
    latter while the router serves the former."""

    async def _allowed(session, server, user):
        return server.slug == "public"

    monkeypatch.setattr("gpustack.routes.token.mcp_server_allowed_for_user", _allowed)
    _install_mcp_path_lookup(
        monkeypatch,
        {
            ("default", "public"): _mcp_server(id=99, slug="public"),
            ("default", "restricted"): _mcp_server(
                id=8,
                slug="restricted",
                access_policy=AccessPolicyEnum.ALLOWED_PRINCIPALS,
            ),
        },
    )
    _install_asserted_lookups(monkeypatch, _api_key(), _principal())
    _forbid_credential_auth(monkeypatch)

    with pytest.raises(ForbiddenException) as raised:
        await server_auth(
            _request(
                {
                    GATEWAY_AUTH_TOKEN_HEADER: GATEWAY_TOKEN,
                    GATEWAY_ASSERTED_ACCESS_KEY_HEADER: ACCESS_KEY,
                    "x-original-uri": "/mcp/default/restricted",
                    "x-gpustack-mcp-server": "99",
                }
            ),
            session=object(),
        )

    assert raised.value.message == "Not allowed to access MCP server restricted"


def _hub_call_headers(server_header: str) -> Dict[str, str]:
    """A hub tools/call as the gateway hands it to /token-auth: the path is
    still the hub's, and the router has asserted the server namespace."""
    return {
        GATEWAY_AUTH_TOKEN_HEADER: GATEWAY_TOKEN,
        GATEWAY_ASSERTED_ACCESS_KEY_HEADER: ACCESS_KEY,
        "x-original-uri": MCP_HUB_PATH,
        "x-gpustack-mcp-server": server_header,
    }


@pytest.mark.asyncio
async def test_a_dispatched_hub_call_is_authorized_by_the_asserted_namespace(
    monkeypatch,
):
    """A hub tools/call reaches the provider route with ``:path`` still the
    hub path: the generic-proxy-router dispatched it by asserting the hub's
    namespace for the server, which is the gateway's own value by the time
    ext-auth runs (the router drops any client copy first). The branch splits
    it into (owner, slug) and resolves that through the very lookup a direct
    call's path uses, so the provider's policy holds on the hub path too."""
    checked = []

    async def _allowed(session, server, user):
        checked.append(server.slug)
        return True

    monkeypatch.setattr("gpustack.routes.token.mcp_server_allowed_for_user", _allowed)
    _install_mcp_path_lookup(monkeypatch, {("default", "docs"): _mcp_server()})
    _install_asserted_lookups(monkeypatch, _api_key(), _principal())
    _forbid_credential_auth(monkeypatch)

    response = await server_auth(_request(_hub_call_headers("docs")), session=object())

    assert response.status_code == 200
    assert checked == ["docs"]


@pytest.mark.asyncio
async def test_a_hub_call_to_another_orgs_server_is_authorized_against_that_org(
    monkeypatch,
):
    """The namespace is owner-qualified outside the default Org precisely so
    that two Orgs with one slug stay apart: a call naming ``org-a_docs`` must
    be held to org-a's server, never to the default Org's same-slug one."""
    checked = []

    async def _allowed(session, server, user):
        checked.append(server.id)
        return True

    monkeypatch.setattr("gpustack.routes.token.mcp_server_allowed_for_user", _allowed)
    _install_mcp_path_lookup(
        monkeypatch,
        {
            ("default", "docs"): _mcp_server(id=7),
            ("org-a", "docs"): _mcp_server(id=9),
        },
    )
    _install_asserted_lookups(monkeypatch, _api_key(), _principal())
    _forbid_credential_auth(monkeypatch)

    response = await server_auth(
        _request(_hub_call_headers("org-a_docs")), session=object()
    )

    assert response.status_code == 200
    assert checked == [9]


@pytest.mark.asyncio
async def test_a_hub_call_to_a_server_the_caller_may_not_use_is_denied(monkeypatch):
    """The hub admits a caller on scope alone; the provider the call is for
    may still be closed to them, and the edge is where that is decided."""

    async def _allowed(session, server, user):
        return server.slug == "public"

    monkeypatch.setattr("gpustack.routes.token.mcp_server_allowed_for_user", _allowed)
    _install_mcp_path_lookup(
        monkeypatch,
        {
            ("default", "restricted"): _mcp_server(
                id=8,
                slug="restricted",
                access_policy=AccessPolicyEnum.ALLOWED_PRINCIPALS,
            )
        },
    )
    _install_asserted_lookups(monkeypatch, _api_key(), _principal())
    _forbid_credential_auth(monkeypatch)

    with pytest.raises(ForbiddenException) as raised:
        await server_auth(_request(_hub_call_headers("restricted")), session=object())

    assert raised.value.message == "Not allowed to access MCP server restricted"


@pytest.mark.asyncio
async def test_a_hub_call_asserting_a_dead_server_is_not_found(monkeypatch):
    """The namespace the router asserted is the gateway's, and the route it
    selected must be authorized before anything reaches it: a server that is
    gone is refused, not sent on under the hub's scope-only admission."""
    _install_mcp_path_lookup(monkeypatch, {})
    _install_asserted_lookups(monkeypatch, _api_key(), _principal())
    _forbid_credential_auth(monkeypatch)

    with pytest.raises(NotFoundException):
        await server_auth(_request(_hub_call_headers("docs")), session=object())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "header",
    [
        "",
        "  ",
        "docs tool",
        "/mcp/default/docs",
        "docs?x=1",
        "docs___lookup",
        "x" * 256,
    ],
)
async def test_only_a_plausible_namespace_in_the_header_names_a_server(
    monkeypatch, header
):
    """Discovery methods carry no header, and a value that is not a namespace
    -- whitespace, a path, a query, a whole tool name -- names no server:
    either way the hub branch authorizes the request on scope alone and the
    hub's own per-caller gate answers it."""

    async def _no_path_lookup(*args, **kwargs):
        raise AssertionError("a malformed header must not be resolved as a server")

    monkeypatch.setattr(
        "gpustack.routes.token._live_mcp_server_by_path", _no_path_lookup
    )
    _install_asserted_lookups(
        monkeypatch, _api_key(scope=[PermissionScope.MCP]), _principal()
    )
    _forbid_credential_auth(monkeypatch)

    response = await server_auth(_request(_hub_call_headers(header)), session=object())

    assert response.status_code == 200
    assert response.headers["X-Mse-Consumer"] == f"{ACCESS_KEY}.gpustack-7"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path",
    [
        # A slug no server has, and an owner no Org has.
        "/mcp/default/missing",
        "/mcp/nosuchorg/docs",
        # Org names and slugs are lowercase; nothing else answers to them.
        "/mcp/Default/docs",
        "/mcp/default/Docs",
        # Not the public form: the parser refuses it before any lookup.
        "/mcp/default/docs/extra",
        "/mcp/default/../docs",
        "/mcp/default/./docs",
        "/mcp/default//docs",
        "/mcp//docs",
        "/mcp/default/docs//",
        "/mcp/default/%64ocs",
        "/mcp/default/doc%2Fs",
    ],
)
async def test_a_path_that_names_no_live_server_is_denied(monkeypatch, path):
    """Under ``/mcp/`` a path is either a live server or a denial -- never a
    fall-through to the model branch, which would authorize whatever
    ``x-higress-llm-model`` happens to name."""
    _install_mcp_path_lookup(monkeypatch, {("default", "docs"): _mcp_server()})
    _install_asserted_lookups(monkeypatch, _api_key(), _principal())
    _forbid_credential_auth(monkeypatch)

    with pytest.raises(NotFoundException) as raised:
        await server_auth(
            _request(
                {
                    GATEWAY_AUTH_TOKEN_HEADER: GATEWAY_TOKEN,
                    GATEWAY_ASSERTED_ACCESS_KEY_HEADER: ACCESS_KEY,
                    "x-original-uri": path,
                    "x-gpustack-mcp-server": "7",
                }
            ),
            session=object(),
        )

    assert raised.value.message == "MCP server not found"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "dead",
    [
        {"state": McpServerStateEnum.DISABLED},
        {"deleted_at": datetime(2026, 1, 1, tzinfo=timezone.utc)},
    ],
)
async def test_a_disabled_or_deleted_server_is_no_server(monkeypatch, dead):
    """The path of a row that is not being served must not authorize: the
    lookup answers for live rows only, and the row is checked again on the
    way out."""
    _install_mcp_path_lookup(monkeypatch, {("default", "docs"): _mcp_server(**dead)})
    _install_asserted_lookups(monkeypatch, _api_key(), _principal())
    _forbid_credential_auth(monkeypatch)

    with pytest.raises(NotFoundException) as raised:
        await server_auth(
            _request(
                {
                    GATEWAY_AUTH_TOKEN_HEADER: GATEWAY_TOKEN,
                    GATEWAY_ASSERTED_ACCESS_KEY_HEADER: ACCESS_KEY,
                    "x-original-uri": "/mcp/default/docs",
                }
            ),
            session=object(),
        )

    assert raised.value.message == "MCP server not found"


@pytest.mark.asyncio
async def test_an_unmatched_path_challenges_an_anonymous_caller(monkeypatch):
    """Same shape as an unknown model route: no credential challenge is an
    existence oracle, so an anonymous caller gets the ordinary 401 rather
    than a 404 naming what is not there."""
    _install_mcp_path_lookup(monkeypatch, {})

    async def _anonymous(request, **kwargs):
        raise UnauthorizedException(message="Invalid authentication credentials")

    monkeypatch.setattr("gpustack.routes.token.authenticate_request", _anonymous)

    with pytest.raises(UnauthorizedException):
        await server_auth(
            _request(
                {
                    GATEWAY_AUTH_TOKEN_HEADER: GATEWAY_TOKEN,
                    "x-original-uri": "/mcp/default/docs",
                }
            ),
            session=object(),
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path_headers",
    [
        {"x-original-uri": "/v1/chat/completions"},
        {"x-original-uri": "/model/proxy/default/qwen3-8b/v1/chat/completions"},
        {"x-forwarded-uri": "/v1/messages"},
        # An older plugin that forwards no path at all.
        {},
    ],
)
async def test_without_an_mcp_path_the_model_branch_runs_unchanged(
    monkeypatch, route_policy, path_headers
):
    """A model route reaches /token-auth on a path outside ``/mcp/`` -- or,
    from a plugin predating the path headers, with no path at all. Either way
    the MCP branch returns None and the model branch runs as before, so a
    header naming an MCP server on a model route buys nothing."""
    _forbid_mcp_lookup(monkeypatch)
    _install_asserted_lookups(monkeypatch, _api_key(), _principal())
    _forbid_credential_auth(monkeypatch)

    response = await server_auth(
        _request(
            {
                GATEWAY_AUTH_TOKEN_HEADER: GATEWAY_TOKEN,
                GATEWAY_ASSERTED_ACCESS_KEY_HEADER: ACCESS_KEY,
                "x-higress-llm-model": MODEL,
                "x-gpustack-mcp-server": "7",
                **path_headers,
            }
        ),
        session=object(),
    )

    assert response.status_code == 200
    assert response.headers["X-Mse-Consumer"] == f"{ACCESS_KEY}.gpustack-7"


@pytest.mark.asyncio
async def test_the_mcp_prefix_is_matched_case_sensitively(monkeypatch):
    """The ingress matches ``/mcp/`` case-sensitively
    (``ignore-path-case: "false"``), so a request the router would not send
    to an MCP server must not be authorized as one either."""
    _forbid_mcp_lookup(monkeypatch)
    _install_asserted_lookups(monkeypatch, _api_key(), _principal())
    _forbid_credential_auth(monkeypatch)

    assert (
        await _authorize_mcp_server(
            request=_request({"x-original-uri": "/MCP/default/docs"}),
            session=object(),
            user=_principal(),
            api_key=_api_key(),
            consumer="c",
            request_conn="",
            jwt_manager=JWTManager(secret_key="jwt-secret"),
            identity_asserted=True,
        )
        is None
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path",
    [
        MCP_HUB_PATH,
        MCP_HUB_PATH + "/",
        MCP_HUB_PATH + "?protocolVersion=2025-06-18",
        MCP_HUB_PATH + "/?x=1#fragment",
    ],
)
async def test_the_hub_branch_matches_the_exact_mcp_path(monkeypatch, path):
    """The hub is its configured path and nothing else: a query string and one
    trailing slash are ignored, and every path under ``/mcp/`` is a server
    path. The hub branch has no server row to look up, so it must not even
    try."""

    async def _no_server(*args, **kwargs):
        raise AssertionError("the hub branch must not look up a server")

    monkeypatch.setattr("gpustack.routes.token._live_mcp_server_by_path", _no_server)
    _install_asserted_lookups(
        monkeypatch, _api_key(scope=[PermissionScope.MCP]), _principal()
    )
    _forbid_credential_auth(monkeypatch)

    response = await server_auth(
        _request(
            {
                GATEWAY_AUTH_TOKEN_HEADER: GATEWAY_TOKEN,
                GATEWAY_ASSERTED_ACCESS_KEY_HEADER: ACCESS_KEY,
                "x-original-uri": path,
            }
        ),
        session=object(),
    )

    assert response.status_code == 200
    assert response.headers["X-Mse-Consumer"] == f"{ACCESS_KEY}.gpustack-7"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scope,allowed",
    [
        ([PermissionScope.MCP], True),
        ([PermissionScope.ALL], True),
        ([PermissionScope.INFERENCE], False),
        ([PermissionScope.MANAGEMENT], False),
        ([], False),
    ],
)
async def test_the_hub_branch_admits_the_mcp_scope_only(monkeypatch, scope, allowed):
    """The hub has no server grants to consult, so the scope is the whole
    verdict. An inference-only key is refused here even though the same key
    would pass the model branch."""

    async def _no_server(*args, **kwargs):
        raise AssertionError("the hub branch must not look up a server")

    monkeypatch.setattr("gpustack.routes.token._live_mcp_server_by_path", _no_server)
    _install_asserted_lookups(monkeypatch, _api_key(scope=scope), _principal())
    _forbid_credential_auth(monkeypatch)

    request = _request(
        {
            GATEWAY_AUTH_TOKEN_HEADER: GATEWAY_TOKEN,
            GATEWAY_ASSERTED_ACCESS_KEY_HEADER: ACCESS_KEY,
            "x-original-uri": MCP_HUB_PATH,
        }
    )
    if allowed:
        response = await server_auth(request, session=object())
        assert response.status_code == 200
    else:
        with pytest.raises(ForbiddenException) as raised:
            await server_auth(request, session=object())
        assert raised.value.message == (
            "API key does not have permission to access MCP features"
        )


@pytest.mark.asyncio
async def test_a_model_restricted_key_is_denied_on_the_hub(monkeypatch):
    """The hub has no model either, so a key narrowed to a model list can
    never satisfy the restriction."""

    async def _no_server(*args, **kwargs):
        raise AssertionError("the hub branch must not look up a server")

    monkeypatch.setattr("gpustack.routes.token._live_mcp_server_by_path", _no_server)
    _install_asserted_lookups(
        monkeypatch, _api_key(allowed_model_names=["other/model"]), _principal()
    )
    _forbid_credential_auth(monkeypatch)

    with pytest.raises(ForbiddenException) as raised:
        await server_auth(
            _request(
                {
                    GATEWAY_AUTH_TOKEN_HEADER: GATEWAY_TOKEN,
                    GATEWAY_ASSERTED_ACCESS_KEY_HEADER: ACCESS_KEY,
                    "x-original-uri": MCP_HUB_PATH,
                }
            ),
            session=object(),
        )

    assert raised.value.message == "Not allowed to access the MCP hub"


@pytest.mark.asyncio
async def test_an_anonymous_caller_is_denied_on_the_hub(monkeypatch):
    """The hub endpoint is authenticated. A caller the gateway could
    not identify is refused even when the request carries the gateway token,
    so the keyless ALL default in ``get_scopes`` never admits it."""

    async def _anonymous(request, **kwargs):
        raise UnauthorizedException(message="Invalid authentication credentials")

    monkeypatch.setattr("gpustack.routes.token.authenticate_request", _anonymous)

    with pytest.raises(UnauthorizedException):
        await server_auth(
            _request(
                {
                    GATEWAY_AUTH_TOKEN_HEADER: GATEWAY_TOKEN,
                    "x-original-uri": MCP_HUB_PATH,
                }
            ),
            session=object(),
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scope,allowed",
    [
        ([PermissionScope.MCP], True),
        ([PermissionScope.ALL], True),
        ([PermissionScope.INFERENCE], False),
        ([PermissionScope.MANAGEMENT], False),
    ],
)
async def test_a_non_public_server_requires_the_mcp_scope(monkeypatch, scope, allowed):
    """A non-public MCP server takes the MCP side of the scope split: an
    inference-only key used to pass here and must not any more."""
    _install_mcp_path_lookup(
        monkeypatch,
        {("default", "docs"): _mcp_server(access_policy=AccessPolicyEnum.AUTHED)},
    )
    monkeypatch.setattr(
        "gpustack.routes.token.mcp_server_allowed_for_user",
        AsyncMock(return_value=True),
    )
    _install_asserted_lookups(monkeypatch, _api_key(scope=scope), _principal())
    _forbid_credential_auth(monkeypatch)

    request = _request(
        {
            GATEWAY_AUTH_TOKEN_HEADER: GATEWAY_TOKEN,
            GATEWAY_ASSERTED_ACCESS_KEY_HEADER: ACCESS_KEY,
            "x-original-uri": "/mcp/default/docs",
        }
    )
    if allowed:
        response = await server_auth(request, session=object())
        assert response.status_code == 200
    else:
        with pytest.raises(ForbiddenException) as raised:
            await server_auth(request, session=object())
        assert raised.value.message == (
            "API key does not have permission to access MCP features"
        )


@pytest.mark.asyncio
async def test_a_public_server_still_admits_an_anonymous_caller(monkeypatch):
    """The scope split is for non-public servers only: a public MCP server
    keeps the anonymous access a public model route has."""
    _install_mcp_path_lookup(
        monkeypatch,
        {("default", "docs"): _mcp_server(access_policy=AccessPolicyEnum.PUBLIC)},
    )
    monkeypatch.setattr(
        "gpustack.routes.token.mcp_server_allowed_for_user",
        AsyncMock(return_value=True),
    )

    async def _anonymous(request, **kwargs):
        raise UnauthorizedException(message="Invalid authentication credentials")

    monkeypatch.setattr("gpustack.routes.token.authenticate_request", _anonymous)

    response = await server_auth(
        _request(
            {
                GATEWAY_AUTH_TOKEN_HEADER: GATEWAY_TOKEN,
                "x-original-uri": "/mcp/default/docs",
            }
        ),
        session=object(),
    )

    assert response.status_code == 200
    assert response.headers["X-Mse-Consumer"] == "none"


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
