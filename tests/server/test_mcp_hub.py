"""The aggregate hub: namespacing, catalog discovery and call routing.

The handlers read the caller from a ContextVar the transport sets; the tests
set it directly and mock the catalog so the aggregation rules are exercised
without a network or a database. External providers are never proxied by the
hub process: the gateway router rewrites their calls to the provider route,
the built-in assistant's included (it is a delegated provider like any
other). Its seeded rows are listed under the caller's role and API-key scope.
The hub is stateless and serves POST only: a non-POST request is refused
before the transport, and a client-supplied session id is dropped.
"""

import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.routing import Route

from gpustack.api.exceptions import ForbiddenException, register_handlers
from gpustack.schemas.api_keys import PermissionScope
from gpustack.schemas.config import GatewayModeEnum
from gpustack.schemas.mcp_servers import (
    McpServerAuthzEnum,
    McpServerStateEnum,
)
from gpustack.schemas.principals import OrgRole, PrincipalType
from gpustack.server import mcp_hub
from gpustack.server.mcp_client import McpClientError


def _server(
    slug,
    builtin=False,
    authz=McpServerAuthzEnum.GOVERNED,
    session_required=False,
    state=McpServerStateEnum.ENABLED,
):
    return SimpleNamespace(
        id=1,
        slug=slug,
        builtin=builtin,
        authz=authz,
        session_required=session_required,
        state=state,
        owner_principal_id=1,
        endpoint_url="https://mcp.example.com/mcp",
        transport=SimpleNamespace(value="streamable_http"),
    )


def _helper(**overrides):
    fields = {
        "slug": "gpustack-helper",
        "builtin": True,
        "authz": McpServerAuthzEnum.DELEGATED,
    }
    fields.update(overrides)
    return _server(**fields)


def _ctx(*, admin=False, org_role=OrgRole.MEMBER):
    return SimpleNamespace(
        user=SimpleNamespace(kind=PrincipalType.USER),
        is_platform_admin=admin,
        org_role=org_role,
    )


def _request(api_key=None):
    return SimpleNamespace(state=SimpleNamespace(api_key=api_key))


def _row(name, policy=None, annotations=None, enabled=True):
    return SimpleNamespace(
        name=name,
        description=f"d-{name}",
        input_schema={"type": "object"},
        annotations=annotations,
        access_policy=policy,
        enabled=enabled,
    )


_ANNOTATIONS = {"read_only_hint": True, "destructive_hint": False}


def _helper_pairs():
    return [
        (_row("search_docs", annotations=_ANNOTATIONS), _helper()),
        (_row("get_deployments", policy="owner", annotations=_ANNOTATIONS), _helper()),
        (
            _row("query_system_logs", policy="admin", annotations=_ANNOTATIONS),
            _helper(),
        ),
    ]


def _mock_pairs(monkeypatch, pairs):
    """The hub reads the catalog through the service module's function."""
    monkeypatch.setattr(
        "gpustack.server.mcp_tool_service.hub_listed_tools",
        AsyncMock(return_value=pairs),
    )


def _hub():
    cfg = SimpleNamespace(
        get_trusted_hosts=lambda: ["*"],
        server_external_url=None,
        enable_cors=False,
        allow_origins=None,
    )
    return mcp_hub.McpHub(cfg)


def _scope(method="POST", headers=None):
    base = [
        (b"host", b"localhost"),
        (b"accept", b"application/json, text/event-stream"),
        (b"content-type", b"application/json"),
    ]
    if headers:
        base.extend(headers)
    return {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": "/mcp-hub",
        "raw_path": b"/mcp-hub",
        "query_string": b"",
        "root_path": "",
        "headers": base,
        "client": ("127.0.0.1", 1),
        "server": ("localhost", 80),
    }


def _auth(monkeypatch, api_key=None):
    async def _current_user(request, **kwargs):
        if api_key is not None:
            request.state.api_key = api_key
        return object()

    monkeypatch.setattr(mcp_hub, "get_current_user", _current_user)
    monkeypatch.setattr(mcp_hub, "_system_route_access", AsyncMock())
    monkeypatch.setattr(mcp_hub, "mcp_scope", lambda request, user: None)
    monkeypatch.setattr(
        mcp_hub, "get_tenant_context", AsyncMock(return_value=SimpleNamespace())
    )


async def _receive(body=b""):
    return {"type": "http.request", "body": body, "more_body": False}


def _collector():
    sent = []

    async def send(message):
        sent.append(message)

    return sent, send


def _response(sent):
    start = next(
        message for message in sent if message["type"] == "http.response.start"
    )
    body = b"".join(
        message.get("body", b"")
        for message in sent
        if message["type"] == "http.response.body"
    )
    return start["status"], start.get("headers", []), body


@asynccontextmanager
async def _fake_session():
    yield SimpleNamespace()


@pytest.fixture
def no_db(monkeypatch):
    """Replace the session factory so handlers open a no-op session."""
    monkeypatch.setattr("gpustack.server.db.async_session", lambda: _fake_session())


@pytest.fixture(autouse=True)
def _owner_names_stub(monkeypatch):
    """Owning Org names without a database: principal 1 is the default Org and
    every other owner is ``org-<id>``, so a namespace outside the default Org
    is predictable in a test. The session factory is a no-op for the same
    reason: resolving a namespace opens one to read the names."""

    async def _owner_names(session, owner_ids):
        return {i: ("default" if i == 1 else f"org-{i}") for i in owner_ids}

    monkeypatch.setattr(mcp_hub, "_owner_names", _owner_names)
    monkeypatch.setattr("gpustack.server.db.async_session", lambda: _fake_session())


def test_split_tool_name():
    assert mcp_hub._split_tool_name("context7___resolve-library-id") == (
        "context7",
        "resolve-library-id",
    )
    # A tool name may itself contain underscores; only the first triple splits.
    assert mcp_hub._split_tool_name("gpustack-helper___get_model_config") == (
        "gpustack-helper",
        "get_model_config",
    )
    assert mcp_hub._split_tool_name("no_namespace") == (None, "no_namespace")


@pytest.mark.asyncio
async def test_discovery_refuses_while_the_gateway_is_disabled(monkeypatch):
    """The route is not mounted in that mode; a direct call still answers
    with the reason instead of listing tools nothing can reach."""
    monkeypatch.setattr(
        mcp_hub,
        "get_global_config",
        lambda: SimpleNamespace(gateway_mode=GatewayModeEnum.disabled),
    )
    token = mcp_hub._caller.set((SimpleNamespace(), SimpleNamespace()))
    try:
        with pytest.raises(McpClientError, match="gateway_mode is disabled"):
            await mcp_hub._list_tools(None, None)
    finally:
        mcp_hub._caller.reset(token)


@pytest.mark.asyncio
async def test_list_tools_namespaces_the_delegated_helper_and_the_catalog(
    monkeypatch, no_db
):
    """A session caller holding an Org owner role sees the helper's plain and
    owner tools beside a governed provider's rows, each namespaced once, with
    the stored annotations on the helper's."""
    external = _server("context7")
    tool = _row("resolve-library-id")
    _mock_pairs(monkeypatch, [(tool, external), *_helper_pairs()])
    token = mcp_hub._caller.set((_request(), _ctx(org_role=OrgRole.OWNER)))
    try:
        result = await mcp_hub._list_tools(None, None)
    finally:
        mcp_hub._caller.reset(token)
    names = [t.name for t in result.tools]
    assert names == [
        "context7___resolve-library-id",
        "gpustack-helper___search_docs",
        "gpustack-helper___get_deployments",
    ]
    helper_tool = result.tools[1]
    assert helper_tool.annotations.read_only_hint is True
    assert helper_tool.annotations.destructive_hint is False
    assert result.tools[0].annotations is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "ctx,api_key,expected",
    [
        (_ctx(), None, ["search_docs"]),
        (_ctx(org_role=OrgRole.OWNER), None, ["search_docs", "get_deployments"]),
        (
            _ctx(admin=True),
            None,
            ["search_docs", "get_deployments", "query_system_logs"],
        ),
        # An MCP-only key could not reach /mcp, so it is shown nothing.
        (_ctx(admin=True), SimpleNamespace(scope=[PermissionScope.MCP]), []),
        (
            _ctx(admin=True),
            SimpleNamespace(scope=[PermissionScope.MANAGEMENT]),
            ["search_docs", "get_deployments", "query_system_logs"],
        ),
        (
            _ctx(admin=True),
            SimpleNamespace(scope=[PermissionScope.ALL]),
            ["search_docs", "get_deployments", "query_system_logs"],
        ),
    ],
    ids=[
        "member",
        "org-owner",
        "admin",
        "mcp-only-key",
        "management-key",
        "all-scope-key",
    ],
)
async def test_the_delegated_section_follows_role_and_scope(
    monkeypatch, no_db, ctx, api_key, expected
):
    _mock_pairs(monkeypatch, _helper_pairs())
    token = mcp_hub._caller.set((_request(api_key), ctx))
    try:
        result = await mcp_hub._list_tools(None, None)
    finally:
        mcp_hub._caller.reset(token)
    assert [t.name for t in result.tools] == [
        f"gpustack-helper___{name}" for name in expected
    ]


@pytest.mark.asyncio
async def test_a_platform_admin_sees_the_helper_once(monkeypatch, no_db):
    """The admin's consumption predicate admits every server, so the catalog
    already carries the helper's rows; the hub must not add a second copy."""
    _mock_pairs(monkeypatch, _helper_pairs())
    token = mcp_hub._caller.set((_request(), _ctx(admin=True)))
    try:
        result = await mcp_hub._list_tools(None, None)
    finally:
        mcp_hub._caller.reset(token)
    names = [t.name for t in result.tools]
    assert len(names) == len(set(names)) == 3


@pytest.mark.asyncio
async def test_list_tools_omits_a_delegated_server_that_is_not_enabled(
    monkeypatch, no_db
):
    """The helper follows the same server-level opt-in as an external
    provider: its rows are not listed while the spec says direct or
    disabled."""
    _mock_pairs(
        monkeypatch, [(_row("search_docs"), _helper(state=McpServerStateEnum.DIRECT))]
    )
    token = mcp_hub._caller.set((_request(), _ctx(admin=True)))
    try:
        result = await mcp_hub._list_tools(None, None)
    finally:
        mcp_hub._caller.reset(token)
    assert result.tools == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "state", [McpServerStateEnum.DIRECT, McpServerStateEnum.DISABLED]
)
async def test_list_tools_excludes_direct_and_disabled_servers(
    monkeypatch, no_db, state
):
    """Only the ``enabled`` spec state is aggregated. A direct server is
    served on its own path and a disabled one nowhere, so neither may appear
    in the hub's flat catalog."""
    external = _server("context7", state=state)
    tool = _row("resolve-library-id")
    _mock_pairs(monkeypatch, [(tool, external)])
    token = mcp_hub._caller.set((_request(), _ctx()))
    try:
        result = await mcp_hub._list_tools(None, None)
    finally:
        mcp_hub._caller.reset(token)
    assert result.tools == []


@pytest.mark.asyncio
async def test_list_tools_excludes_a_session_bound_provider(monkeypatch, no_db):
    """A session-bound upstream cannot be aggregated: the stateless hub would
    send calls without the session the upstream requires."""
    external = _server("context7", session_required=True)
    tool = _row("resolve-library-id")
    _mock_pairs(monkeypatch, [(tool, external)])
    token = mcp_hub._caller.set((_request(), _ctx()))
    try:
        result = await mcp_hub._list_tools(None, None)
    finally:
        mcp_hub._caller.reset(token)
    assert result.tools == []


@pytest.mark.asyncio
async def test_list_tools_carries_a_private_cache_hint(monkeypatch, no_db):
    """The transport serializes with exclude_unset=True, so the hint must be
    set on the model explicitly to reach the wire."""
    _mock_pairs(monkeypatch, [])
    token = mcp_hub._caller.set((_request(), _ctx()))
    try:
        result = await mcp_hub._list_tools(None, None)
    finally:
        mcp_hub._caller.reset(token)

    wire = result.model_dump(mode="json", by_alias=True, exclude_unset=True)
    assert wire["cacheScope"] == "private"
    assert wire["ttlMs"] == mcp_hub.HUB_TOOLS_CACHE_TTL_MS
    assert wire["ttlMs"] > 0


@pytest.mark.asyncio
async def test_call_tool_refuses_a_delegated_member_that_reached_the_hub(monkeypatch):
    """The helper's calls are rewritten to its provider path by the gateway
    router. One that reaches the hub anyway is refused like any other
    provider's: the hub is not a second, unguarded path to ``/mcp``."""
    server = _helper()
    monkeypatch.setattr(mcp_hub, "_callable_servers", AsyncMock(return_value=[server]))
    monkeypatch.setattr(
        mcp_hub,
        "_direct_connect_path",
        AsyncMock(return_value="/mcp/default/gpustack-helper"),
    )
    token = mcp_hub._caller.set((_request(), _ctx()))
    try:
        params = SimpleNamespace(
            name="gpustack-helper___search_docs", arguments={"q": "x"}
        )
        with pytest.raises(McpClientError, match="routed by the gateway"):
            await mcp_hub._call_tool(None, params)
    finally:
        mcp_hub._caller.reset(token)


@pytest.mark.asyncio
async def test_a_delegated_call_keeps_the_state_and_session_checks(monkeypatch):
    """The rewrite never happens for a server the hub would not aggregate, so
    the caller gets the reason rather than a route to a dead path."""
    direct = _helper(state=McpServerStateEnum.DIRECT)
    session_bound = _helper(session_required=True)
    for server, message in ((direct, "not aggregated"), (session_bound, "session")):
        monkeypatch.setattr(
            mcp_hub, "_callable_servers", AsyncMock(return_value=[server])
        )
        monkeypatch.setattr(
            mcp_hub, "_direct_connect_path", AsyncMock(return_value="/mcp/default/x")
        )
        token = mcp_hub._caller.set((_request(), _ctx()))
        try:
            params = SimpleNamespace(name="gpustack-helper___search_docs", arguments={})
            with pytest.raises(McpClientError, match=message):
                await mcp_hub._call_tool(None, params)
        finally:
            mcp_hub._caller.reset(token)


@pytest.mark.asyncio
async def test_call_tool_refuses_a_session_bound_provider(monkeypatch):
    server = _server("context7", session_required=True)
    monkeypatch.setattr(mcp_hub, "_callable_servers", AsyncMock(return_value=[server]))
    monkeypatch.setattr(
        mcp_hub, "_direct_connect_path", AsyncMock(return_value="/mcp/org-a/context7")
    )
    token = mcp_hub._caller.set((SimpleNamespace(), SimpleNamespace()))
    try:
        params = SimpleNamespace(name="context7___resolve-library-id", arguments={})
        with pytest.raises(McpClientError, match="requires a session"):
            await mcp_hub._call_tool(None, params)
    finally:
        mcp_hub._caller.reset(token)


@pytest.mark.asyncio
async def test_call_tool_does_not_proxy_external_providers(monkeypatch):
    """The gateway router owns external provider calls. If one reaches the
    hub anyway, the hub refuses rather than becoming a second forwarding path
    that bypasses the edge policy."""
    server = _server("context7")
    monkeypatch.setattr(mcp_hub, "_callable_servers", AsyncMock(return_value=[server]))
    monkeypatch.setattr(
        mcp_hub, "_direct_connect_path", AsyncMock(return_value="/mcp/org-a/context7")
    )
    token = mcp_hub._caller.set((SimpleNamespace(), SimpleNamespace()))
    try:
        params = SimpleNamespace(name="context7___resolve-library-id", arguments={})
        with pytest.raises(McpClientError, match="routed by the gateway"):
            await mcp_hub._call_tool(None, params)
    finally:
        mcp_hub._caller.reset(token)


@pytest.mark.asyncio
async def test_list_tools_qualifies_a_namespace_outside_the_default_org(
    monkeypatch, no_db
):
    """``(owner, slug)`` is the unique key, so the hub spells a server outside
    the default Org as ``{owner}_{slug}``: two Orgs with one slug advertise
    two namespaces, and the gateway router asserts the same segment."""
    default_docs = _server("docs")
    org_a_docs = _server("docs")
    org_a_docs.owner_principal_id = 42
    row = _row("lookup", policy="authed")
    _mock_pairs(
        monkeypatch,
        [(row, default_docs), (_row("time", policy="authed"), org_a_docs)],
    )
    token = mcp_hub._caller.set((_request(), _ctx()))
    try:
        result = await mcp_hub._list_tools(None, None)
    finally:
        mcp_hub._caller.reset(token)

    assert [tool.name for tool in result.tools] == [
        "docs___lookup",
        "org-42_docs___time",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "namespace,path",
    [("docs", "/mcp/default/docs"), ("org-42_docs", "/mcp/org-42/docs")],
)
async def test_call_tool_resolves_the_namespace_against_the_owning_org(
    monkeypatch, no_db, namespace, path
):
    """A call names its provider by the hub's namespace, and the hub resolves
    that against each candidate's owning Org: the same slug in two Orgs is two
    providers, never one collapsed into the other."""
    default_docs = _server("docs")
    org_a_docs = _server("docs")
    org_a_docs.owner_principal_id = 42
    monkeypatch.setattr(
        mcp_hub,
        "_callable_servers",
        AsyncMock(return_value=[default_docs, org_a_docs]),
    )

    async def _direct_path(server):
        return (
            "/mcp/default/docs"
            if server.owner_principal_id == 1
            else "/mcp/org-42/docs"
        )

    monkeypatch.setattr(mcp_hub, "_direct_connect_path", _direct_path)
    token = mcp_hub._caller.set((SimpleNamespace(), SimpleNamespace()))
    try:
        params = SimpleNamespace(name=f"{namespace}___lookup", arguments={})
        with pytest.raises(McpClientError, match="routed by the gateway") as raised:
            await mcp_hub._call_tool(None, params)
    finally:
        mcp_hub._caller.reset(token)

    assert path in str(raised.value)


@pytest.mark.asyncio
async def test_direct_connect_path_uses_the_owner_name(monkeypatch, no_db):
    from gpustack.schemas.principals import Principal

    server = _server("context7")
    server.owner_principal_id = 42
    monkeypatch.setattr(
        Principal,
        "one_by_id",
        AsyncMock(return_value=SimpleNamespace(name="org-a")),
    )
    assert await mcp_hub._direct_connect_path(server) == "/mcp/org-a/context7"


@pytest.mark.asyncio
async def test_direct_connect_path_for_the_helper_is_its_provider_path(
    monkeypatch, no_db
):
    """The helper's direct path is its provider path, the one the router
    rewrites to; ``/mcp`` stays the assistant's own endpoint."""
    server = _helper()
    server.owner_principal_id = 42
    monkeypatch.setattr(
        "gpustack.schemas.principals.Principal.one_by_id",
        AsyncMock(return_value=SimpleNamespace(name="default")),
    )
    assert await mcp_hub._direct_connect_path(server) == "/mcp/default/gpustack-helper"


@pytest.mark.asyncio
async def test_call_tool_rejects_an_unknown_provider(monkeypatch):
    monkeypatch.setattr(mcp_hub, "_callable_servers", AsyncMock(return_value=[]))
    token = mcp_hub._caller.set((SimpleNamespace(), SimpleNamespace()))
    try:
        params = SimpleNamespace(name="ghost___tool", arguments={})
        with pytest.raises(McpClientError):
            await mcp_hub._call_tool(None, params)
    finally:
        mcp_hub._caller.reset(token)


@pytest.mark.asyncio
async def test_a_non_post_request_is_refused_with_405(monkeypatch):
    """The hub has no GET stream or DELETE session. Answering 405 keeps it
    stateless instead of opening an SSE stream the caller could hold open."""
    hub = _hub()
    _auth(monkeypatch)
    sent, send = _collector()

    await hub(_scope(method="GET"), _receive, send)

    status, headers, body = _response(sent)
    assert status == 405
    assert (b"allow", b"POST") in headers
    assert json.loads(body) == {
        "error": "method not allowed",
        "allowed_methods": ["POST"],
        "received": "GET",
    }


@pytest.mark.asyncio
async def test_options_is_refused_like_any_other_non_post(monkeypatch):
    """CORS preflight is answered by the app's CORSMiddleware when CORS is
    enabled; a bare OPTIONS reaching the hub is still not an MCP method."""
    hub = _hub()
    _auth(monkeypatch)
    sent, send = _collector()

    await hub(_scope(method="OPTIONS"), _receive, send)

    status, _, body = _response(sent)
    assert status == 405
    assert json.loads(body)["received"] == "OPTIONS"


def test_cors_preflight_is_answered_before_the_hub(config):
    """With CORS enabled the app's middleware answers the preflight, so the
    hub never sees OPTIONS and never has to implement CORS itself."""
    from gpustack.server import app as server_app

    origin = "https://client.example.com"
    cfg = config.model_copy(
        update={
            "gateway_mode": GatewayModeEnum.auto,
            "enable_cors": True,
            "allow_origins": [origin],
        }
    )
    with (
        patch.object(server_app, "patch_docs"),
        patch.object(server_app, "_load_extension_plugins"),
    ):
        app = server_app.create_app(cfg)

    response = TestClient(app).options(
        "/mcp-hub",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
        },
    )

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == origin


@pytest.mark.asyncio
async def test_authentication_runs_before_the_method_check(monkeypatch):
    """A caller the gateway would have refused still gets the authentication
    failure, not a 405 that reveals the endpoint's method contract."""
    hub = _hub()
    monkeypatch.setattr(
        mcp_hub, "get_current_user", AsyncMock(side_effect=RuntimeError("401"))
    )
    sent, send = _collector()

    with pytest.raises(RuntimeError, match="401"):
        await hub(_scope(method="GET"), _receive, send)

    assert sent == []


@pytest.mark.asyncio
async def test_a_client_session_id_is_dropped_before_the_transport(monkeypatch):
    """The hub is stateless, so a client-supplied session id names nothing and
    must not reach the transport."""
    hub = _hub()
    _auth(monkeypatch)
    hub.session_manager = SimpleNamespace(handle_request=AsyncMock())
    sent, send = _collector()
    scope = _scope(headers=[(b"mcp-session-id", b"not-a-session")])

    await hub(scope, _receive, send)

    passed_scope = hub.session_manager.handle_request.await_args.args[0]
    assert b"mcp-session-id" not in {name for name, _ in passed_scope["headers"]}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method",
    ["initialize", "server/discover", "tools/list", "tools/call", "ping"],
)
async def test_allowed_request_methods_reach_the_transport(monkeypatch, method):
    """The allowlist is the gateway MCP gate's old one. Everything on it
    reaches the transport; the transport owns the JSON-RPC response."""
    hub = _hub()
    _auth(monkeypatch)
    hub.session_manager = SimpleNamespace(handle_request=AsyncMock())
    sent, send = _collector()
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method}).encode()

    await hub(_scope(), lambda: _receive(body), send)

    hub.session_manager.handle_request.assert_awaited_once()
    assert sent == []


@pytest.mark.asyncio
async def test_a_notification_reaches_the_transport(monkeypatch):
    """``notifications/initialized`` is fire-and-forget and has no id. It is
    not on the request allowlist, but refusing it would break the handshake."""
    hub = _hub()
    _auth(monkeypatch)
    hub.session_manager = SimpleNamespace(handle_request=AsyncMock())
    sent, send = _collector()
    body = json.dumps(
        {"jsonrpc": "2.0", "method": "notifications/initialized"}
    ).encode()

    await hub(_scope(), lambda: _receive(body), send)

    hub.session_manager.handle_request.assert_awaited_once()
    assert sent == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method",
    ["resources/list", "resources/read", "prompts/list", "prompts/get"],
)
async def test_resources_and_prompts_are_refused(monkeypatch, method):
    """The hub only aggregates tools. A resource or prompt request gets the
    gateway's old 403 + JSON-RPC Method-not-found contract, with the denied
    method and the allowlist in the message."""
    hub = _hub()
    _auth(monkeypatch)
    sent, send = _collector()
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method}).encode()

    await hub(_scope(), lambda: _receive(body), send)

    status, _, response_body = _response(sent)
    assert status == 403
    payload = json.loads(response_body)
    assert payload["id"] is None
    assert payload["error"]["code"] == -32601
    assert f'method "{method}"' in payload["error"]["message"]
    for allowed in mcp_hub._ALLOWED_JSONRPC_METHODS:
        assert allowed in payload["error"]["message"]


@pytest.mark.asyncio
async def test_a_model_restricted_api_key_is_denied(monkeypatch):
    """A key narrowed to specific models can never satisfy the restriction on
    MCP, so the hub refuses it before the scope check."""
    hub = _hub()
    _auth(
        monkeypatch,
        api_key=SimpleNamespace(allowed_model_names=["other/model"]),
    )
    sent, send = _collector()

    with pytest.raises(ForbiddenException) as raised:
        await hub(_scope(), _receive, send)

    assert raised.value.status_code == 403
    assert raised.value.message == "Not allowed to access the MCP hub"
    assert sent == []


def test_a_model_restricted_api_key_gets_the_old_403_body(monkeypatch):
    """The rendered body is the one /token-auth's hub branch used to return."""
    hub = _hub()
    _auth(
        monkeypatch,
        api_key=SimpleNamespace(allowed_model_names=["other/model"]),
    )
    app = FastAPI()
    register_handlers(app)
    app.router.routes.append(Route("/mcp-hub", endpoint=hub))

    response = TestClient(app).post(
        "/mcp-hub", json={"jsonrpc": "2.0", "id": 1, "method": "ping"}
    )

    assert response.status_code == 403
    assert response.json() == {
        "code": 403,
        "reason": "Forbidden",
        "message": "Not allowed to access the MCP hub",
    }


@pytest.mark.asyncio
async def test_an_unrestricted_api_key_reaches_the_transport(monkeypatch):
    hub = _hub()
    _auth(monkeypatch, api_key=SimpleNamespace(allowed_model_names=None))
    hub.session_manager = SimpleNamespace(handle_request=AsyncMock())
    sent, send = _collector()

    await hub(_scope(), _receive, send)

    hub.session_manager.handle_request.assert_awaited_once()
    assert sent == []


@pytest.mark.asyncio
async def test_a_session_user_reaches_the_transport(monkeypatch):
    hub = _hub()
    _auth(monkeypatch)
    hub.session_manager = SimpleNamespace(handle_request=AsyncMock())
    sent, send = _collector()

    await hub(_scope(), _receive, send)

    hub.session_manager.handle_request.assert_awaited_once()
    assert sent == []


@pytest.mark.asyncio
async def test_a_body_over_the_transport_cap_is_refused(monkeypatch):
    hub = _hub()
    _auth(monkeypatch)
    sent, send = _collector()

    async def _oversized():
        return {
            "type": "http.request",
            "body": b"x" * (mcp_hub._MAX_REQUEST_BODY_BYTES + 1),
            "more_body": False,
        }

    await hub(_scope(), _oversized, send)

    status, _, body = _response(sent)
    assert status == 413
    assert body == b"Request body too large"
