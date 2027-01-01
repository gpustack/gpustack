"""Authenticate read-only MCP requests and expose the shared Assistant tools.

Register tools and implement their permission checks in assistant_tools.
"""

import json
from contextlib import asynccontextmanager
from contextvars import ContextVar
from typing import AsyncIterator
from urllib.parse import urlsplit

from mcp import types
from mcp.server.lowlevel import Server
from mcp.server.lowlevel.server import ServerRequestContext
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp.server.transport_security import (
    TransportSecurityMiddleware,
    TransportSecuritySettings,
)
from starlette.requests import Request
from starlette.types import Receive, Scope, Send

from gpustack.api.auth import (
    api_key_header_auth,
    basic_auth,
    bearer_auth,
    cookie_auth,
    get_current_user,
    management_scope,
    require_system_route_access,
)
from gpustack.api.tenant import TenantContext, get_tenant_context
from gpustack.config.config import Config
from gpustack.server.assistant_tools import (
    OPEN_WORLD_TOOLS,
    UI_ONLY_TOOLS,
    AssistantTools,
    _tool_permission_error,
    _tool_schema,
    _TOOLS,
)
from gpustack.utils.forwarded import _bare_host

_caller: ContextVar[tuple[Request, TenantContext]] = ContextVar("mcp_caller")
_system_route_access = require_system_route_access(())


async def _list_tools(
    _context: ServerRequestContext, _params: types.PaginatedRequestParams | None
) -> types.ListToolsResult:
    _, ctx = _caller.get()
    return types.ListToolsResult(
        tools=[
            types.Tool(
                name=name,
                description=description,
                input_schema=_tool_schema(arguments),
                annotations=types.ToolAnnotations(
                    read_only_hint=True,
                    destructive_hint=False,
                    open_world_hint=name in OPEN_WORLD_TOOLS,
                ),
            )
            for name, (description, arguments) in _TOOLS.items()
            if name not in UI_ONLY_TOOLS and _tool_permission_error(ctx, name) is None
        ]
    )


async def _call_tool(
    _context: ServerRequestContext, params: types.CallToolRequestParams
) -> types.CallToolResult:
    request, ctx = _caller.get()
    tools = AssistantTools(request, ctx)
    async with tools._platform_api() as api:
        result = await tools.call_stateless_tool(
            api, params.name, params.arguments or {}, doc_max_bytes=6144
        )
    return types.CallToolResult(
        content=[
            types.TextContent(type="text", text=json.dumps(result, ensure_ascii=False))
        ],
        structured_content=result,
        is_error="error" in result,
    )


class AssistantMCP:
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
            url = urlsplit(cfg.server_external_url)
            self.allowed_origins.append(f"{url.scheme}://{url.netloc}")
        if cfg.enable_cors:
            self.allowed_origins.extend(
                origin for origin in cfg.allow_origins or [] if origin != "*"
            )

    @asynccontextmanager
    async def run(self) -> AsyncIterator[None]:
        server = Server("GPUStack", on_list_tools=_list_tools, on_call_tool=_call_tool)
        self.session_manager = StreamableHTTPSessionManager(
            server, stateless=True, json_response=True
        )
        async with self.session_manager.run():
            yield

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        # The MCP transport compares Host literally. Normalize only Host, keeping
        # the browser Origin and its explicit allowlist unchanged.
        if not self.allow_custom_hosts:
            scope = dict(
                scope,
                headers=[
                    (name, value.lower() if name == b"host" else value)
                    for name, value in scope["headers"]
                ],
            )
        request = Request(scope, receive, send)
        # Native clients can use custom hosts when GPUStack has no host allowlist.
        # Browser origins still need an explicit or loopback allowlist entry.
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
        await management_scope(request, user)

        ctx = await get_tenant_context(
            request, user, request.headers.get("x-organization-id")
        )
        token = _caller.set((request, ctx))
        try:
            await self.session_manager.handle_request(scope, receive, send)
        finally:
            _caller.reset(token)
