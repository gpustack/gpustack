"""The aggregate MCP hub served at ``/mcp``.

One endpoint discovers and calls every tool the caller may use across the
registered providers and the built-in assistant. Discovery is answered here
from a live, cached fan-out over the callable servers; tools are namespaced
``{slug}___{tool}`` so a single flat list stays unambiguous. A ``tools/call``
is routed by that prefix: the built-in assistant runs in-process, an external
provider is forwarded to its gateway data-plane path with the caller's own
credential, so the call is authenticated, tool-policy checked and metered exactly
as a direct client call would be.

The gateway's mirror route forwards ``/mcp`` here; the hub authenticates each
request itself (an API key needs the ``mcp`` scope, a session cookie carries
all scopes), the same self-authenticating shape the assistant uses.
"""

import json
import logging
from contextlib import asynccontextmanager
from contextvars import ContextVar
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

import aiohttp
from mcp import types
from mcp.server.lowlevel import Server
from mcp.server.lowlevel.server import ServerRequestContext
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp.server.transport_security import (
    TransportSecurityMiddleware,
    TransportSecuritySettings,
)
from sqlmodel import select
from starlette.requests import Request
from starlette.types import Receive, Scope, Send

from gpustack.api.auth import (
    api_key_header_auth,
    basic_auth,
    bearer_auth,
    cookie_auth,
    get_current_user,
    mcp_scope,
    require_system_route_access,
)
from gpustack.api.tenant import TenantContext, get_tenant_context
from gpustack.config.config import Config
from gpustack.schemas.mcp_servers import McpServer
from gpustack.server.mcp_client import McpClientError
from gpustack.utils.forwarded import _bare_host

logger = logging.getLogger(__name__)

_caller: ContextVar[Tuple[Request, TenantContext]] = ContextVar("mcp_hub_caller")
_system_route_access = require_system_route_access(())

# The namespace separator between a provider slug and its tool name. Three
# underscores are vanishingly unlikely inside a real tool name, so the split
# on the first occurrence is unambiguous.
NAMESPACE_SEP = "___"


def _split_tool_name(name: str) -> Tuple[Optional[str], str]:
    slug, sep, tool = name.partition(NAMESPACE_SEP)
    if not sep:
        return None, name
    return slug, tool


async def _callable_servers(ctx: TenantContext) -> List[McpServer]:
    """The servers the caller may use, under the consumption predicate.

    Imported lazily: the route module imports the control-plane client, and a
    top-level import here would close a cycle.
    """
    from gpustack.routes.mcp_servers import _consumption_conditions
    from gpustack.server.db import async_session

    async with async_session() as session:
        conditions = await _consumption_conditions(session, ctx)
        rows = (await session.exec(select(McpServer).where(*conditions))).all()
        return list(rows)


async def _list_tools(
    _context: ServerRequestContext, _params: types.PaginatedRequestParams | None
) -> types.ListToolsResult:
    """Discover the caller's tools: built-in in-process, external from the catalog.

    External providers advertise their governed, published tools from the
    database rather than a live upstream pull, so discovery reflects what an
    admin approved and never dials a provider that may be down. The built-in
    assistant keeps its tools in code and lists them in-process.
    """
    from gpustack.routes.mcp_servers import _builtin_discover
    from gpustack.server.db import async_session
    from gpustack.server.mcp_tool_service import hub_listed_tools

    _, ctx = _caller.get()
    servers = await _callable_servers(ctx)
    tools: List[types.Tool] = []

    for server in servers:
        if not server.builtin:
            continue
        try:
            infos = await _builtin_discover(ctx)
        except Exception as e:
            logger.warning("MCP hub: skipping built-in %s: %s", server.slug, e)
            continue
        tools.extend(
            types.Tool(
                name=f"{server.slug}{NAMESPACE_SEP}{info.name}",
                description=info.description,
                input_schema=info.input_schema or {},
            )
            for info in infos
        )

    async with async_session() as session:
        pairs = await hub_listed_tools(session, ctx)
    for tool, server in pairs:
        tools.append(
            types.Tool(
                name=f"{server.slug}{NAMESPACE_SEP}{tool.name}",
                description=tool.description,
                input_schema=tool.input_schema or {},
            )
        )
    return types.ListToolsResult(tools=tools)


def _parse_rpc_payload(text: str, content_type: Optional[str]) -> Dict[str, Any]:
    """The JSON-RPC payload from a JSON or SSE Streamable HTTP response."""
    if content_type and "text/event-stream" in content_type:
        data_lines = [
            line[5:].strip() for line in text.splitlines() if line.startswith("data:")
        ]
        for line in reversed(data_lines):
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict) and ("result" in parsed or "error" in parsed):
                return parsed
        raise McpClientError("empty MCP response from the provider")
    return json.loads(text)


async def _forward_call(
    request: Request, server: McpServer, tool: str, arguments: Optional[Dict[str, Any]]
) -> Dict[str, Any]:
    """Call an external provider through its gateway data-plane path.

    The caller's own credential is forwarded so the gateway authenticates and
    meters the call as that caller, not as the platform. The path is the
    server's public gateway path; the tool name is the un-prefixed upstream one.
    """
    base = (request.app.state.server_config.server_external_url or "").rstrip("/")
    if not base:
        raise McpClientError("server_external_url is not configured for the hub")
    url = f"{base}/mcp/default/{server.slug}"
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }
    # Forward whichever credential the caller presented, untouched.
    for header in ("authorization", "cookie", "x-api-key"):
        value = request.headers.get(header)
        if value:
            headers[header] = value
    org = request.headers.get("x-organization-id")
    if org:
        headers["x-organization-id"] = org
    body = {
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {"name": tool, "arguments": arguments or {}},
    }
    timeout = aiohttp.ClientTimeout(total=35)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.post(url, headers=headers, json=body) as resp:
            text = await resp.text()
            if resp.status != 200:
                raise McpClientError(
                    f"provider {server.slug} returned HTTP {resp.status}"
                )
            payload = _parse_rpc_payload(text, resp.headers.get("Content-Type"))
    if "error" in payload:
        raise McpClientError(payload["error"].get("message", "provider error"))
    result = payload.get("result")
    if not isinstance(result, dict):
        raise McpClientError("malformed tools/call response from the provider")
    return result


async def _call_tool(
    _context: ServerRequestContext, params: types.CallToolRequestParams
) -> types.CallToolResult:
    from gpustack.routes.mcp_servers import _builtin_call
    from gpustack.server.db import async_session
    from gpustack.server.mcp_tool_service import get_server_tool, tool_allowed_for_user

    request, ctx = _caller.get()
    slug, tool = _split_tool_name(params.name)
    if slug is None:
        raise McpClientError(
            f"unknown tool {params.name!r}: expected '{{provider}}{NAMESPACE_SEP}{{tool}}'"
        )
    servers = await _callable_servers(ctx)
    server = next((s for s in servers if s.slug == slug), None)
    if server is None:
        raise McpClientError(f"unknown provider {slug!r} for tool {params.name!r}")
    if server.builtin:
        result = await _builtin_call(request, ctx, tool, params.arguments)
    else:
        # Enforce the tool-level gate here, before forwarding: the provider gate
        # already admitted the caller to the server, but the tool must also be
        # enabled and its policy must allow this caller.
        async with async_session() as session:
            row = await get_server_tool(session, server.id, tool)
            if row is None or not await tool_allowed_for_user(
                session, row, server, ctx.user
            ):
                raise McpClientError(f"tool {params.name!r} is not available")
        result = await _forward_call(request, server, tool, params.arguments)
    if result.get("content"):
        # Let the SDK parse the content blocks (text / image / resource ...) and
        # the camelCase structuredContent / isError fields by their aliases.
        return types.CallToolResult.model_validate(result)
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=json.dumps(result))],
        is_error=bool(result.get("isError")),
    )


class McpHub:
    """Authenticate each HTTP request before handing it to the MCP transport."""

    def __init__(self, cfg: Config):
        trusted_hosts = cfg.get_trusted_hosts()
        self.allow_custom_hosts = "*" in trusted_hosts
        hosts = {_bare_host(value) for value in trusted_hosts} - {"*"}
        authorities = [f"[{host}]" if ":" in host else host for host in sorted(hosts)]
        self.allowed_hosts = [
            value for host in authorities for value in (host, f"{host}:*")
        ]
        self.allowed_origins = [
            f"{scheme}://{host}"
            for scheme in ("http", "https")
            for host in self.allowed_hosts
        ]
        if self.allow_custom_hosts:
            for host in ("localhost", "127.0.0.1", "[::1]"):
                self.allowed_origins.extend((f"http://{host}", f"http://{host}:*"))
        if cfg.server_external_url:
            from urllib.parse import urlsplit

            url = urlsplit(cfg.server_external_url)
            self.allowed_origins.append(f"{url.scheme}://{url.netloc}")
        if cfg.enable_cors:
            self.allowed_origins.extend(
                origin for origin in cfg.allow_origins or [] if origin != "*"
            )

    @asynccontextmanager
    async def run(self) -> AsyncIterator[None]:
        server = Server(
            "GPUStack Hub", on_list_tools=_list_tools, on_call_tool=_call_tool
        )
        self.session_manager = StreamableHTTPSessionManager(
            server, stateless=True, json_response=True
        )
        async with self.session_manager.run():
            yield

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if not self.allow_custom_hosts:
            scope = dict(
                scope,
                headers=[
                    (name, value.lower() if name == b"host" else value)
                    for name, value in scope["headers"]
                ],
            )
        request = Request(scope, receive, send)
        security = TransportSecurityMiddleware(
            TransportSecuritySettings(
                allowed_hosts=(
                    [request.headers.get("host", "")]
                    if self.allow_custom_hosts
                    else self.allowed_hosts
                ),
                allowed_origins=self.allowed_origins,
            )
        )
        rejected = await security.validate_request(request)
        if rejected is not None:
            await rejected(scope, receive, send)
            return

        user = await get_current_user(
            request,
            basic_credentials=await basic_auth(request),
            bearer_token=await bearer_auth(request),
            x_api_key=await api_key_header_auth(request),
            cookie_token=await cookie_auth(request),
        )
        await _system_route_access(request, user)
        mcp_scope(request, user)

        ctx = await get_tenant_context(
            request, user, request.headers.get("x-organization-id")
        )
        token = _caller.set((request, ctx))
        try:
            await self.session_manager.handle_request(scope, receive, send)
        finally:
            _caller.reset(token)
