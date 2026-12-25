"""The aggregate hub: namespacing, catalog discovery and prefix-routed calls.

The handlers read the caller from a ContextVar the transport sets; the tests
set it directly and mock the catalog / upstream client so the routing and
aggregation rules are exercised without a network or a database. External
discovery reads the governed catalog; a call is gated on the tool's enabled
flag and policy before it is forwarded.
"""

from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gpustack.server import mcp_hub
from gpustack.server.mcp_client import McpClientError


def _server(slug, builtin=False):
    return SimpleNamespace(
        id=1,
        slug=slug,
        builtin=builtin,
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


def test_parse_rpc_payload_json_and_sse():
    assert mcp_hub._parse_rpc_payload('{"result": {"x": 1}}', "application/json") == {
        "result": {"x": 1}
    }
    sse = 'event: message\ndata: {"result": {"x": 2}}\n\n'
    assert mcp_hub._parse_rpc_payload(sse, "text/event-stream") == {"result": {"x": 2}}
    # A keep-alive line before the answer is skipped.
    sse2 = ': ping\ndata: {"error": {"message": "boom"}}\n'
    assert (
        mcp_hub._parse_rpc_payload(sse2, "text/event-stream")["error"]["message"]
        == "boom"
    )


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
    # The governed catalog contributes the external provider's published tools.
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
async def test_call_tool_routes_external_to_the_data_plane(monkeypatch, no_db):
    server = _server("context7")
    monkeypatch.setattr(mcp_hub, "_callable_servers", AsyncMock(return_value=[server]))
    monkeypatch.setattr(
        "gpustack.server.mcp_tool_service.get_server_tool",
        AsyncMock(return_value=SimpleNamespace(id=1, enabled=True)),
    )
    monkeypatch.setattr(
        "gpustack.server.mcp_tool_service.tool_allowed_for_user",
        AsyncMock(return_value=True),
    )
    forward = AsyncMock(
        return_value={"content": [{"type": "text", "text": "libs"}], "isError": False}
    )
    monkeypatch.setattr(mcp_hub, "_forward_call", forward)
    ctx = SimpleNamespace(user=SimpleNamespace(id=1, is_admin=False))
    token = mcp_hub._caller.set((SimpleNamespace(), ctx))
    try:
        params = SimpleNamespace(
            name="context7___resolve-library-id", arguments={"q": "x"}
        )
        result = await mcp_hub._call_tool(None, params)
    finally:
        mcp_hub._caller.reset(token)
    forward.assert_awaited_once()
    # The upstream tool name is un-prefixed.
    assert forward.await_args.args[2] == "resolve-library-id"
    assert result.content[0].text == "libs"


@pytest.mark.asyncio
async def test_call_tool_rejects_a_denied_tool(monkeypatch, no_db):
    server = _server("context7")
    monkeypatch.setattr(mcp_hub, "_callable_servers", AsyncMock(return_value=[server]))
    monkeypatch.setattr(
        "gpustack.server.mcp_tool_service.get_server_tool",
        AsyncMock(return_value=SimpleNamespace(id=1, enabled=True)),
    )
    monkeypatch.setattr(
        "gpustack.server.mcp_tool_service.tool_allowed_for_user",
        AsyncMock(return_value=False),
    )
    forward = AsyncMock()
    monkeypatch.setattr(mcp_hub, "_forward_call", forward)
    ctx = SimpleNamespace(user=SimpleNamespace(id=1, is_admin=False))
    token = mcp_hub._caller.set((SimpleNamespace(), ctx))
    try:
        params = SimpleNamespace(name="context7___secret-tool", arguments={})
        with pytest.raises(McpClientError):
            await mcp_hub._call_tool(None, params)
    finally:
        mcp_hub._caller.reset(token)
    forward.assert_not_awaited()


@pytest.mark.asyncio
async def test_call_tool_rejects_an_unknown_tool(monkeypatch, no_db):
    server = _server("context7")
    monkeypatch.setattr(mcp_hub, "_callable_servers", AsyncMock(return_value=[server]))
    monkeypatch.setattr(
        "gpustack.server.mcp_tool_service.get_server_tool",
        AsyncMock(return_value=None),
    )
    forward = AsyncMock()
    monkeypatch.setattr(mcp_hub, "_forward_call", forward)
    token = mcp_hub._caller.set((SimpleNamespace(), SimpleNamespace()))
    try:
        params = SimpleNamespace(name="context7___ghost", arguments={})
        with pytest.raises(McpClientError):
            await mcp_hub._call_tool(None, params)
    finally:
        mcp_hub._caller.reset(token)
    forward.assert_not_awaited()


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
