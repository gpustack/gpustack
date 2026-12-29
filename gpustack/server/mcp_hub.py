"""The aggregate MCP hub served by the control plane.

One endpoint discovers every tool the caller may use across the registered
providers and the built-in assistant. Discovery is answered from the catalog
in the database; tools are namespaced ``{slug}___{tool}`` so a single flat
list stays unambiguous.

The hub does not proxy ``tools/call`` for external providers: the gateway's
generic-proxy-router rewrites such a call to the provider's own route
(``/mcp/default/{slug}``), where ext-auth and mcp-provider enforce the
provider and tool policy. The built-in assistant is a delegated provider on
the same path: the router rewrites its calls too, the gateway passes the
caller's credential through, and ``/mcp`` authorizes the call itself. Its
catalog rows are listed here under the caller's role; a call that reaches
the hub anyway is refused like any other provider's.

A stateful upstream (``session_required``) cannot be aggregated: it is
excluded from ``tools/list`` and a call is refused with an instruction to
connect directly.

The control-plane mirror ingress forwards it here; the hub authenticates each
request itself (an API key needs the ``mcp`` scope, a session cookie carries
all scopes), the same self-authenticating shape the assistant uses.
"""

import json
import logging
from contextlib import asynccontextmanager
from contextvars import ContextVar
from typing import AsyncIterator, Dict, List, Optional, Set, Tuple

from mcp import types
from mcp.server.lowlevel import Server
from mcp.server.lowlevel.server import ServerRequestContext
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp.server.transport_security import (
    TransportSecurityMiddleware,
    TransportSecuritySettings,
)
from sqlmodel import col, select
from sqlmodel.ext.asyncio.session import AsyncSession
from starlette.requests import Request
from starlette.types import Receive, Scope, Send

from gpustack.api.auth import (
    api_key_header_auth,
    basic_auth,
    bearer_auth,
    cookie_auth,
    get_current_user,
    get_scopes,
    mcp_scope,
    require_system_route_access,
)
from gpustack.api.exceptions import ForbiddenException
from gpustack.api.tenant import TenantContext, get_tenant_context
from gpustack.config.config import Config, get_global_config
from gpustack.gateway.utils import (
    DEFAULT_ORG_NAME,
    MCP_TOOL_NAMESPACE_SEP,
    mcp_hub_owner_and_slug,
    mcp_hub_tool_namespace,
)
from gpustack.schemas.principals import Principal
from gpustack.schemas.config import GatewayModeEnum
from gpustack.schemas.api_keys import PermissionScope
from gpustack.schemas.mcp_servers import (
    McpServer,
    McpServerAuthzEnum,
    McpServerStateEnum,
)
from gpustack.server.assistant_tools import _tool_permission_error
from gpustack.server.mcp_client import McpClientError
from gpustack.utils.forwarded import _bare_host

logger = logging.getLogger(__name__)

_caller: ContextVar[Tuple[Request, TenantContext]] = ContextVar("mcp_hub_caller")
_system_route_access = require_system_route_access(())

# The hub is stateless: a client-supplied session id names nothing here and
# is dropped before the transport sees it, so the endpoint never appears to
# join or resume a session.
_MCP_SESSION_ID_HEADER = b"mcp-session-id"

# The only HTTP method the Streamable HTTP JSON-response transport serves.
# A GET would open an SSE stream and a DELETE would terminate a session, and
# the hub has neither; refusing them here keeps the endpoint stateless.
_ALLOWED_METHOD = "POST"

# The JSON-RPC methods the hub serves. The gateway's MCP gate used to enforce
# this list at the edge; the hub now owns it because the mirror ingress is
# outside that gate.
_ALLOWED_JSONRPC_METHODS = (
    "initialize",
    "server/discover",
    "tools/list",
    "tools/call",
    "ping",
)
_ALLOWED_JSONRPC_METHODS_TEXT = ", ".join(_ALLOWED_JSONRPC_METHODS)

# The transport's own request-body ceiling. The hub buffers a POST body to
# inspect its JSON-RPC method, so it has to enforce the same bound rather than
# reading an unbounded body the transport would have refused.
_MAX_REQUEST_BODY_BYTES = 4 * 1024 * 1024

# The namespace separator between a provider slug and its tool name. Three
# underscores are vanishingly unlikely inside a real tool name, so the split
# on the first occurrence is unambiguous. The gateway router and /token-auth
# split a tool name the same way, from the one shared definition.
NAMESPACE_SEP = MCP_TOOL_NAMESPACE_SEP

# How long a client may reuse a hub tools/list answer. Discovery is already
# per caller and answered from the governed catalog, so the list changes only
# when an admin publishes a change; 30 seconds keeps a client from listing on
# every turn without serving a stale catalog for long.
HUB_TOOLS_CACHE_TTL_MS = 30_000


def _split_tool_name(name: str) -> Tuple[Optional[str], str]:
    namespace, sep, tool = name.partition(NAMESPACE_SEP)
    if not sep:
        return None, name
    return namespace, tool


async def _owner_names(session: AsyncSession, owner_ids: Set[int]) -> Dict[int, str]:
    """The owning Orgs' names, for spelling a server's hub namespace."""
    if not owner_ids:
        return {}
    rows = (
        await session.exec(select(Principal).where(col(Principal.id).in_(owner_ids)))
    ).all()
    return {p.id: (p.name or DEFAULT_ORG_NAME) for p in rows}


def _without_mcp_session_id(scope: Scope) -> Scope:
    """The request scope with ``Mcp-Session-Id`` removed."""
    return dict(
        scope,
        headers=[
            (name, value)
            for name, value in scope["headers"]
            if name.lower() != _MCP_SESSION_ID_HEADER
        ],
    )


def _method_not_allowed_body(method: str) -> bytes:
    return json.dumps(
        {
            "error": "method not allowed",
            "allowed_methods": [_ALLOWED_METHOD],
            "received": method,
        },
        separators=(",", ":"),
    ).encode()


async def _reject_method(send: Send, method: str) -> None:
    """Answer a non-POST request the way the gateway's MCP gate does."""
    body = _method_not_allowed_body(method)
    await send(
        {
            "type": "http.response.start",
            "status": 405,
            "headers": [
                (b"content-type", b"application/json"),
                (b"allow", _ALLOWED_METHOD.encode()),
                (b"content-length", str(len(body)).encode()),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


def _denied_jsonrpc_method(body: bytes) -> Optional[str]:
    """The first disallowed request method in a JSON-RPC body, if any.

    Notifications carry no ``id`` and are fire-and-forget; the handshake's
    ``notifications/initialized`` must pass or a client cannot complete the
    session. Everything else is a request and has to be on the allowlist.
    """
    try:
        payload = json.loads(body)
    except ValueError:
        return None
    messages = payload if isinstance(payload, list) else [payload]
    for message in messages:
        if not isinstance(message, dict):
            continue
        method = message.get("method")
        if not isinstance(method, str):
            continue
        if "id" not in message or method.startswith("notifications/"):
            continue
        if method not in _ALLOWED_JSONRPC_METHODS:
            return method
    return None


def _jsonrpc_method_forbidden_body(method: str) -> bytes:
    message = (
        f'method "{method}" is not allowed; allowed methods: '
        f"{_ALLOWED_JSONRPC_METHODS_TEXT}"
    )
    return json.dumps(
        {
            "jsonrpc": "2.0",
            "id": None,
            "error": {"code": -32601, "message": message},
        },
        separators=(",", ":"),
    ).encode()


async def _reject_jsonrpc_method(send: Send, method: str) -> None:
    body = _jsonrpc_method_forbidden_body(method)
    await send(
        {
            "type": "http.response.start",
            "status": 403,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


async def _reject_body_too_large(send: Send) -> None:
    body = b"Request body too large"
    await send(
        {
            "type": "http.response.start",
            "status": 413,
            "headers": [
                (b"content-type", b"text/plain; charset=utf-8"),
                (b"content-length", str(len(body)).encode()),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


async def _read_request_body(receive: Receive) -> Optional[bytes]:
    """The whole request body, or ``None`` once it exceeds the transport cap."""
    chunks: List[bytes] = []
    total = 0
    while True:
        message = await receive()
        if message["type"] == "http.request":
            chunk = message.get("body", b"")
            total += len(chunk)
            if total > _MAX_REQUEST_BODY_BYTES:
                return None
            chunks.append(chunk)
            if not message.get("more_body", False):
                break
        elif message["type"] == "http.disconnect":
            break
    return b"".join(chunks)


def _replay_request_body(body: bytes) -> Receive:
    """A receive callable that yields the buffered body once."""
    delivered = False

    async def receive() -> dict:
        nonlocal delivered
        if not delivered:
            delivered = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}

    return receive


def _management_scope_held(request: Request) -> bool:
    """Whether the caller's credential may reach ``/mcp``.

    The helper's provider path ends at ``/mcp``, which requires the
    MANAGEMENT scope, so an MCP-only API key could list its tools but fail
    every one of them; such a key is shown no delegated section at all. A
    session carries every scope.
    """
    scopes = get_scopes(request, None)
    return PermissionScope.ALL in scopes or PermissionScope.MANAGEMENT in scopes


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
    """Discover the caller's tools from the catalog.

    External providers advertise their governed tools from the database rather
    than a live upstream pull, so discovery reflects what an admin approved and
    never dials a provider that may be down. Only a server that opted into the
    hub is listed. A ``direct`` or ``disabled`` server is omitted, and a
    session-bound ``enabled`` server is omitted because the stateless hub
    cannot join its session.

    A delegated provider's seeded rows are listed under the caller's role
    (the assistant's own gate, by tool name) and, for an API key, only when
    the key holds the scope its endpoint requires. A governed provider's rows
    arrive already filtered by the consumption catalog.
    """
    cfg = get_global_config()
    if cfg is not None and cfg.gateway_mode == GatewayModeEnum.disabled:
        raise McpClientError(
            "the MCP hub is unavailable while gateway_mode is disabled"
        )
    from gpustack.server.db import async_session
    from gpustack.server.mcp_tool_service import hub_listed_tools

    request, ctx = _caller.get()
    tools: List[types.Tool] = []
    async with async_session() as session:
        pairs = await hub_listed_tools(session, ctx)
        owner_names = await _owner_names(
            session, {server.owner_principal_id for _, server in pairs}
        )
    delegated_listed = _management_scope_held(request)
    for tool, server in pairs:
        if server.state != McpServerStateEnum.ENABLED or getattr(
            server, "session_required", False
        ):
            continue
        delegated = server.authz == McpServerAuthzEnum.DELEGATED
        if delegated and (
            not delegated_listed or _tool_permission_error(ctx, tool.name) is not None
        ):
            continue
        tools.append(
            types.Tool(
                # The gateway router asserts this same segment as the server
                # routing header, so the spelling here is what routes a call.
                name=f"{mcp_hub_tool_namespace(owner_names.get(server.owner_principal_id), server.slug)}{NAMESPACE_SEP}{tool.name}",
                description=tool.description,
                input_schema=tool.input_schema or {},
                annotations=tool.annotations,
            )
        )
    # The SDK serializes with exclude_unset=True, so the defaults alone would
    # leave both keys off the wire; set them explicitly.
    return types.ListToolsResult(
        tools=tools,
        cache_scope="private",
        ttl_ms=HUB_TOOLS_CACHE_TTL_MS,
    )


async def _direct_connect_path(server: McpServer) -> str:
    """The public path a client connects to for this provider.

    Mirrors the REST projection, ``/mcp/{owner_name}/{slug}`` for every
    provider. The owner is the server's Org, which is tenant-set and not
    necessarily the platform principal whose name is ``default``.
    """
    from gpustack.schemas.principals import Principal
    from gpustack.server.db import async_session

    async with async_session() as session:
        owner = await Principal.one_by_id(session, server.owner_principal_id)
    owner_name = getattr(owner, "name", None) or "default"
    return f"/mcp/{owner_name}/{server.slug}"


async def _callable_server_for(
    ctx: TenantContext, namespace: str, slug: str
) -> Optional[McpServer]:
    """The server a hub namespace names, among the caller's callable servers.

    The namespace is split the way it was spelled -- the bare slug for the
    default Org, ``{owner}_{slug}`` otherwise -- and matched against each
    candidate's owning Org by name, so two Orgs with one slug never collapse
    into each other here.
    """
    from gpustack.server.db import async_session

    candidates = [s for s in await _callable_servers(ctx) if s.slug == slug]
    if not candidates:
        return None
    async with async_session() as session:
        owner_names = await _owner_names(
            session, {s.owner_principal_id for s in candidates}
        )
    return next(
        (
            s
            for s in candidates
            if mcp_hub_tool_namespace(owner_names.get(s.owner_principal_id), s.slug)
            == namespace
        ),
        None,
    )


async def _call_tool(
    _context: ServerRequestContext, params: types.CallToolRequestParams
) -> types.CallToolResult:
    request, ctx = _caller.get()
    namespace, tool = _split_tool_name(params.name)
    if namespace is None:
        raise McpClientError(
            f"unknown tool {params.name!r}: expected '{{provider}}{NAMESPACE_SEP}{{tool}}'"
        )
    # The slug is what the candidates are picked by; the namespace as a whole
    # (owner-qualified outside the default Org) is what identifies the server.
    _, slug = mcp_hub_owner_and_slug(namespace)
    server = await _callable_server_for(ctx, namespace, slug)
    if server is None:
        raise McpClientError(f"unknown provider {namespace!r} for tool {params.name!r}")
    if server.state != McpServerStateEnum.ENABLED:
        raise McpClientError(
            f"provider {namespace!r} is not aggregated in the hub; "
            f"connect directly to {await _direct_connect_path(server)}"
        )
    if getattr(server, "session_required", False):
        raise McpClientError(
            f"upstream requires a session; hub call unsupported, "
            f"connect directly to {await _direct_connect_path(server)}"
        )
    # The gateway router dispatches a provider's hub call to its provider
    # route by asserting the server routing header the Ingress matches on,
    # where the edge enforces the provider and tool policy (for a delegated
    # server, passes the caller's credential through to the server that
    # authorizes it). Reaching this point means the dispatch did not happen;
    # the hub must not become a second, unguarded forwarding path.
    raise McpClientError(
        "hub tools/call is routed by the gateway to the provider path; "
        f"connect directly to {await _direct_connect_path(server)}"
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
        scope = _without_mcp_session_id(scope)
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
        api_key = getattr(request.state, "api_key", None)
        if api_key is not None and getattr(api_key, "allowed_model_names", None):
            logger.info("Denied the MCP hub to a key restricted to specific models")
            raise ForbiddenException(message="Not allowed to access the MCP hub")
        mcp_scope(request, user)
        if scope["method"] != _ALLOWED_METHOD:
            await _reject_method(send, scope["method"])
            return

        body = await _read_request_body(receive)
        if body is None:
            await _reject_body_too_large(send)
            return
        denied = _denied_jsonrpc_method(body)
        if denied is not None:
            await _reject_jsonrpc_method(send, denied)
            return

        ctx = await get_tenant_context(
            request, user, request.headers.get("x-organization-id")
        )
        token = _caller.set((request, ctx))
        try:
            await self.session_manager.handle_request(
                scope, _replay_request_body(body), send
            )
        finally:
            _caller.reset(token)
