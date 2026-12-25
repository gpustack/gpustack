"""The aggregate hub: namespacing, catalog discovery and call routing.

The handlers read the caller from a ContextVar the transport sets; the tests
set it directly and mock the catalog so the aggregation rules are exercised
without a network or a database. External providers are never proxied by the
hub process: the gateway router rewrites their calls to the provider route.
The built-in assistant is executed in-process because its catalog slug is not
a valid public server slug, so the router leaves it on the hub.
"""

from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gpustack.schemas.config import GatewayModeEnum
from gpustack.server import mcp_hub
from gpustack.server.mcp_client import McpClientError


def _server(slug, builtin=False, session_required=False, hub_enabled=True):
    return SimpleNamespace(
        id=1,
        slug=slug,
        builtin=builtin,
        session_required=session_required,
        hub_enabled=hub_enabled,
        endpoint_url="https://mcp.example.com/mcp",
        transport=SimpleNamespace(value="streamable_http"),
        upstream_path=None,
    )


@asynccontextmanager
async def _fake_session():
    yield SimpleNamespace()


@pytest.fixture
def no_db(monkeypatch):
    """Replace the session factory so handlers open a no-op session."""
    monkeypatch.setattr("gpustack.server.db.async_session", lambda: _fake_session())


def test_split_tool_name():
    assert mcp_hub._split_tool_name("context7___resolve-library-id") == (
        "context7",
        "resolve-library-id",
    )
    # A tool name may itself contain underscores; only the first triple splits.
    assert mcp_hub._split_tool_name("gpustack_helper___get_model_config") == (
        "gpustack_helper",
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
async def test_list_tools_namespaces_builtin_and_catalog(monkeypatch, no_db):
    builtin = _server("gpustack_helper", True)
    external = _server("context7")
    monkeypatch.setattr(
        mcp_hub, "_callable_servers", AsyncMock(return_value=[builtin, external])
    )
    monkeypatch.setattr(
        "gpustack.routes.mcp_servers._builtin_discover",
        AsyncMock(
            return_value=[
                SimpleNamespace(name="search_docs", description="d", input_schema={})
            ]
        ),
    )
    # The governed catalog contributes the hub-enabled provider's tools.
    tool = SimpleNamespace(name="resolve-library-id", description="d", input_schema={})
    monkeypatch.setattr(
        "gpustack.server.mcp_tool_service.hub_listed_tools",
        AsyncMock(return_value=[(tool, external)]),
    )
    token = mcp_hub._caller.set((SimpleNamespace(), SimpleNamespace()))
    try:
        result = await mcp_hub._list_tools(None, None)
    finally:
        mcp_hub._caller.reset(token)
    names = {t.name for t in result.tools}
    assert names == {"context7___resolve-library-id", "gpustack_helper___search_docs"}


@pytest.mark.asyncio
async def test_list_tools_omits_a_builtin_server_that_is_not_hub_enabled(
    monkeypatch, no_db
):
    """The built-in assistant follows the same server-level opt-in as an
    external provider: its code-defined tools are not listed while the row
    says the hub is off."""
    builtin = _server("gpustack_helper", True, hub_enabled=False)
    monkeypatch.setattr(mcp_hub, "_callable_servers", AsyncMock(return_value=[builtin]))
    monkeypatch.setattr(
        "gpustack.routes.mcp_servers._builtin_discover",
        AsyncMock(
            return_value=[
                SimpleNamespace(name="search_docs", description="d", input_schema={})
            ]
        ),
    )
    monkeypatch.setattr(
        "gpustack.server.mcp_tool_service.hub_listed_tools",
        AsyncMock(return_value=[]),
    )
    token = mcp_hub._caller.set((SimpleNamespace(), SimpleNamespace()))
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
    monkeypatch.setattr(
        mcp_hub, "_callable_servers", AsyncMock(return_value=[external])
    )
    tool = SimpleNamespace(name="resolve-library-id", description="d", input_schema={})
    monkeypatch.setattr(
        "gpustack.server.mcp_tool_service.hub_listed_tools",
        AsyncMock(return_value=[(tool, external)]),
    )
    token = mcp_hub._caller.set((SimpleNamespace(), SimpleNamespace()))
    try:
        result = await mcp_hub._list_tools(None, None)
    finally:
        mcp_hub._caller.reset(token)
    assert result.tools == []


@pytest.mark.asyncio
async def test_list_tools_carries_a_private_cache_hint(monkeypatch, no_db):
    """The transport serializes with exclude_unset=True, so the hint must be
    set on the model explicitly to reach the wire."""
    monkeypatch.setattr(mcp_hub, "_callable_servers", AsyncMock(return_value=[]))
    monkeypatch.setattr(
        "gpustack.server.mcp_tool_service.hub_listed_tools",
        AsyncMock(return_value=[]),
    )
    token = mcp_hub._caller.set((SimpleNamespace(), SimpleNamespace()))
    try:
        result = await mcp_hub._list_tools(None, None)
    finally:
        mcp_hub._caller.reset(token)

    wire = result.model_dump(mode="json", by_alias=True, exclude_unset=True)
    assert wire["cacheScope"] == "private"
    assert wire["ttlMs"] == mcp_hub.HUB_TOOLS_CACHE_TTL_MS
    assert wire["ttlMs"] > 0


@pytest.mark.asyncio
async def test_call_tool_routes_builtin_in_process(monkeypatch):
    server = _server("gpustack_helper", builtin=True)
    monkeypatch.setattr(mcp_hub, "_callable_servers", AsyncMock(return_value=[server]))
    builtin = AsyncMock(return_value={"content": [{"type": "text", "text": "ok"}]})
    monkeypatch.setattr("gpustack.routes.mcp_servers._builtin_call", builtin)
    request = SimpleNamespace()
    token = mcp_hub._caller.set((request, SimpleNamespace()))
    try:
        params = SimpleNamespace(
            name="gpustack_helper___search_docs", arguments={"q": "x"}
        )
        result = await mcp_hub._call_tool(None, params)
    finally:
        mcp_hub._caller.reset(token)
    builtin.assert_awaited_once()
    assert result.content[0].text == "ok"


@pytest.mark.asyncio
async def test_call_tool_refuses_a_session_bound_provider(monkeypatch):
    server = _server("context7", session_required=True)
    monkeypatch.setattr(mcp_hub, "_callable_servers", AsyncMock(return_value=[server]))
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
    token = mcp_hub._caller.set((SimpleNamespace(), SimpleNamespace()))
    try:
        params = SimpleNamespace(name="context7___resolve-library-id", arguments={})
        with pytest.raises(McpClientError, match="routed by the gateway"):
            await mcp_hub._call_tool(None, params)
    finally:
        mcp_hub._caller.reset(token)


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
