"""Control-plane client for external MCP servers.

Only two things are needed from an upstream MCP server: ``initialize`` and
``tools/list``, to show a user what a server offers. Both run over Streamable
HTTP, the transport v1 registers. Nothing here speaks to the gateway: the
gateway forwards the caller's MCP traffic itself, and this module is the
control plane talking to the upstream directly, with the credentials the
platform stores.

Every address comes from an operator, so the module treats it as untrusted
input. :func:`validate_mcp_endpoint_url` refuses anything that is not
``http(s)``, anything carrying credentials in the URL, and anything with a
fragment. Whether the host may be connected to is the shared
``gpustack.utils.url_security`` policy, the one the worker dialer uses: the
cloud metadata ranges, loopback, unspecified and multicast space are refused,
and private networks are reachable. It is applied once before a pass starts,
so a refused destination is reported precisely, and again by the session
connector's resolver on the exact address it connects to, so a hostname
cannot resolve to a safe address during the check and a different one during
the request.
"""

import asyncio
import base64
import json
import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlsplit

import aiohttp

from gpustack import envs
from gpustack.utils.url_security import (
    URLSecurityError,
    async_resolve_host_addresses,
    create_worker_tcp_connector,
)

logger = logging.getLogger(__name__)

# The protocol version this client speaks. A server answers ``initialize``
# with the version it selected, and that value is echoed on every later
# request as ``MCP-Protocol-Version``.
MCP_PROTOCOL_VERSION = "2025-03-26"


class McpClientError(Exception):
    """A discovery or probe failure whose message is safe to show a caller."""


def _basic_credentials(auth: "McpUpstreamAuth") -> str:
    """The ``Authorization`` value a Basic login sends, exactly as encoded.

    Shared by the request path and by redaction: an upstream that echoes the
    header carries the base64 text, not the raw password, so the wire form is
    the one both have to agree on.
    """
    raw = f"{auth.username}:{auth.password or ''}".encode()
    return "Basic " + base64.b64encode(raw).decode()


@dataclass
class McpUpstreamAuth:
    """The upstream credentials to attach, as stored on the server row."""

    type: str = "none"
    token: Optional[str] = None
    username: Optional[str] = None
    password: Optional[str] = None
    headers: Optional[Dict[str, str]] = None

    def apply(self, headers: Dict[str, str]) -> None:
        if self.type == "bearer" and self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        elif self.type == "basic" and self.username is not None:
            headers["Authorization"] = _basic_credentials(self)
        elif self.type == "headers" and self.headers:
            for name, value in self.headers.items():
                headers[name] = value


@dataclass
class DiscoveredTool:
    name: str
    description: Optional[str] = None
    input_schema: Optional[Dict[str, Any]] = None


@dataclass
class McpDiscoveryResult:
    tools: List[DiscoveredTool] = field(default_factory=list)
    message: Optional[str] = None
    # Whether the upstream's initialize response carried ``Mcp-Session-Id``.
    # The hub is stateless, so a session-bound upstream cannot be aggregated.
    session_required: bool = False
    # The protocol version the upstream selected, echoed on later requests.
    protocol_version: Optional[str] = None


def validate_mcp_endpoint_url(url: str) -> str:
    """Validate an upstream MCP endpoint URL.

    Only the URL's shape is checked here; whether its host resolves somewhere
    this process may connect to is :func:`_resolve_target`'s job, run at
    request time so DNS cannot change between the check and the connection.
    """
    if not isinstance(url, str):
        raise ValueError("endpoint_url must be a string")
    url = url.strip()
    if not url:
        raise ValueError("endpoint_url must not be empty")
    parsed = urlsplit(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError("endpoint_url must use http or https")
    if not parsed.hostname:
        raise ValueError("endpoint_url must include a host")
    # Credentials in the URL would end up in logs and in the gateway's
    # annotation; the credential belongs in the server's ``auth`` block.
    if parsed.username is not None or parsed.password is not None:
        raise ValueError(
            "endpoint_url must not embed credentials; set them in auth instead"
        )
    if parsed.fragment:
        raise ValueError("endpoint_url must not contain a fragment")
    try:
        parsed.port
    except ValueError as e:
        raise ValueError(f"endpoint_url has an invalid port: {e}") from e
    return url


# The destination policy, shared with the worker dialer: the cloud metadata
# ranges, loopback, unspecified and multicast space are refused, and private
# networks are reachable, so an in-cluster MCP server needs no extra
# configuration. The session connector's resolver applies the same set at
# connect time; the pre-dial checks below pass it explicitly so the two
# cannot drift from each other.
_DESTINATION_POLICY: Dict[str, Any] = {
    "block_metadata": True,
    "block_private": False,
    "block_loopback": True,
    "block_unspecified": True,
    "block_multicast": True,
}


async def _resolve_target(url: str) -> None:
    """Resolve ``url``'s host and refuse a destination the policy blocks.

    Raises :class:`McpClientError` naming the refused address. The session's
    connector resolves again through ``SafeWorkerResolver`` on the exact
    address it connects to; this pass runs first so a refusal is a precise
    error rather than a bare connector failure.
    """
    try:
        await async_resolve_host_addresses(
            urlsplit(url).hostname,
            **_DESTINATION_POLICY,
            fail_closed_on_dns_error=True,
        )
    except URLSecurityError as e:
        raise McpClientError(str(e)) from e


async def registration_refusal(url: str) -> Optional[str]:
    """Why ``url`` may not be registered as an upstream, or ``None``.

    Registration applies the destination policy the control plane enforces
    before it dials, so an operator cannot point the gateway at loopback or
    the cloud metadata address. A name that does not resolve right now is
    not refused: the gateway resolves it on its own, and the first probe
    reports the failure. That independence also bounds the check -- a name
    that resolves to a refused address only later is beyond what
    registration can see.
    """
    try:
        await async_resolve_host_addresses(
            urlsplit(url).hostname,
            **_DESTINATION_POLICY,
            fail_closed_on_dns_error=False,
        )
    except URLSecurityError as e:
        return str(e)
    return None


async def _read_limited(response: aiohttp.ClientResponse, limit: int) -> bytes:
    """Read a response body, refusing one larger than ``limit``.

    Checked while streaming rather than after ``read()``: the point is to
    bound what this process buffers, and a body it has already buffered is
    the thing being bounded.
    """
    chunks: List[bytes] = []
    total = 0
    async for chunk in response.content.iter_chunked(64 * 1024):
        total += len(chunk)
        if total > limit:
            raise McpClientError(f"response exceeded {limit} bytes")
        chunks.append(chunk)
    return b"".join(chunks)


# A JSON-RPC error text is persisted in status_message and shown in the UI,
# so it is bounded and stripped of every credential this client itself sent.
_UPSTREAM_ERROR_MAX_CHARS = 512


def _secret_values(auth: Optional[McpUpstreamAuth]) -> List[str]:
    values: List[str] = []
    if auth is None:
        return values
    for value in (auth.token, auth.password):
        if value:
            values.append(value)
    if auth.type == "basic" and auth.username is not None:
        # The wire form: an upstream error that echoes the Authorization
        # header carries the encoded pair, which contains neither the raw
        # password nor a substring match for it.
        values.append(_basic_credentials(auth).removeprefix("Basic "))
    if auth.headers:
        values.extend(value for value in auth.headers.values() if value)
    return values


def _safe_upstream_error(detail: Any, auth: Optional[McpUpstreamAuth]) -> str:
    text = detail if isinstance(detail, str) else json.dumps(detail, default=str)
    for secret in _secret_values(auth):
        if secret:
            text = text.replace(secret, "[redacted]")
    if len(text) > _UPSTREAM_ERROR_MAX_CHARS:
        text = text[:_UPSTREAM_ERROR_MAX_CHARS] + "..."
    return f"upstream MCP error: {text}"


def _extract_result(message: Any, auth: Optional[McpUpstreamAuth] = None) -> Any:
    if not isinstance(message, dict):
        raise McpClientError("malformed JSON-RPC response")
    if message.get("error") is not None:
        error = message["error"]
        detail = error.get("message") if isinstance(error, dict) else error
        raise McpClientError(_safe_upstream_error(detail, auth))
    return message.get("result")


def _is_oauth_challenge(value: Optional[str]) -> bool:
    """Whether a ``WWW-Authenticate`` value names an OAuth flow.

    Protected Resource Metadata and an explicit ``oauth`` parameter are
    unambiguous. A bare ``Bearer`` only asks for a token the stored auth block
    can supply; parameters such as ``error`` or ``realm`` make it a flow this
    control plane cannot perform.
    """
    if not value:
        return False
    lowered = value.lower()
    if "resource_metadata" in lowered or "oauth" in lowered:
        return True
    scheme, _, parameters = lowered.partition(" ")
    return scheme == "bearer" and "=" in parameters


def _response_error(response: aiohttp.ClientResponse) -> McpClientError:
    """The error for a non-2xx upstream response, safe to show a caller."""
    if response.status == 401 and _is_oauth_challenge(
        response.headers.get("WWW-Authenticate")
    ):
        return McpClientError(
            "the MCP server requires OAuth, which GPUStack does not support yet"
        )
    return McpClientError(f"upstream answered {response.status}")


class _Session:
    """One pass against an upstream: a connector plus the negotiated protocol."""

    def __init__(self, endpoint_url: str, timeout: float, max_bytes: int):
        self._endpoint_url = endpoint_url
        self._timeout = aiohttp.ClientTimeout(total=timeout)
        self._max_bytes = max_bytes
        self.protocol_version = MCP_PROTOCOL_VERSION
        self.session_required = False

    async def __aenter__(self) -> "_Session":
        # Checked here rather than in __init__ so it runs on the caller's
        # loop, immediately before the connector that dials it is built.
        await _resolve_target(self._endpoint_url)
        self._session = aiohttp.ClientSession(
            # The worker dialer's connector: its resolver validates the exact
            # address it connects to, so a name that changes between the check
            # above and the connection is still refused.
            connector=create_worker_tcp_connector(),
            timeout=self._timeout,
        )
        return self

    async def __aexit__(self, *exc_info) -> None:
        await self._session.close()

    def _headers(self, auth: McpUpstreamAuth) -> Dict[str, str]:
        headers = {"MCP-Protocol-Version": self.protocol_version}
        auth.apply(headers)
        return headers


async def _post_json(
    session: "_Session",
    url: str,
    payload: Dict[str, Any],
    auth: McpUpstreamAuth,
) -> Tuple[Any, Optional[str]]:
    """POST one JSON-RPC message to a Streamable HTTP endpoint."""
    headers = session._headers(auth)
    headers["Content-Type"] = "application/json"
    headers["Accept"] = "application/json, text/event-stream"
    async with session._session.post(
        url, json=payload, headers=headers, allow_redirects=False
    ) as response:
        if response.status >= 400:
            raise _response_error(response)
        session_id = response.headers.get("Mcp-Session-Id")
        content_type = response.headers.get("Content-Type", "")
        body = await _read_limited(response, session._max_bytes)
        if not body:
            return None, session_id
        if "text/event-stream" in content_type:
            return _event_stream_message_by_id(body, payload["id"]), session_id
        try:
            return json.loads(body), session_id
        except ValueError as e:
            raise McpClientError(f"malformed upstream response: {e}") from e


def _event_stream_messages(body: bytes) -> List[Any]:
    """Every JSON-RPC message in an event-stream body, in arrival order."""
    messages: List[Any] = []
    data_lines: List[str] = []
    for raw in body.splitlines():
        line = raw.decode("utf-8", "replace").rstrip("\r")
        if not line:
            if data_lines:
                try:
                    messages.append(json.loads("\n".join(data_lines)))
                except ValueError:
                    pass
            data_lines = []
            continue
        if line.startswith("data:"):
            data_lines.append(line[len("data:") :].strip())
    if data_lines:
        try:
            messages.append(json.loads("\n".join(data_lines)))
        except ValueError:
            pass
    return [message for message in messages if isinstance(message, dict)]


def _event_stream_message_by_id(body: bytes, message_id: int) -> Any:
    """The JSON-RPC message carrying ``message_id``, or None.

    A Streamable HTTP server may answer a POST with a single event-stream
    body. The response is complete by the time it is read, but it can still
    carry more than one message: a notification or log event may sit beside
    the reply, and tools/list pages share the stream with initialize. Matching
    by id binds each reply to the request it answers instead of to its
    position.
    """
    for message in _event_stream_messages(body):
        if message.get("id") == message_id:
            return message
    return None


def _initialize_payload(request_id: int) -> Dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "method": "initialize",
        "params": {
            "protocolVersion": MCP_PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "gpustack", "version": "1.0"},
        },
    }


def _notification(method: str) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "method": method}


def _request(request_id: int, method: str, params: Optional[Dict[str, Any]] = None):
    message: Dict[str, Any] = {
        "jsonrpc": "2.0",
        "id": request_id,
        "method": method,
    }
    if params is not None:
        message["params"] = params
    return message


def _tools_from_result(result: Any) -> List[DiscoveredTool]:
    if not isinstance(result, dict):
        return []
    raw_tools = result.get("tools")
    if not isinstance(raw_tools, list):
        return []
    tools: List[DiscoveredTool] = []
    for raw in raw_tools:
        if not isinstance(raw, dict):
            continue
        name = raw.get("name")
        if not isinstance(name, str) or not name:
            continue
        description = raw.get("description")
        input_schema = raw.get("inputSchema")
        tools.append(
            DiscoveredTool(
                name=name,
                description=description if isinstance(description, str) else None,
                input_schema=input_schema if isinstance(input_schema, dict) else None,
            )
        )
    return tools


async def _list_tools(
    call, request_id: int, max_tools: int, auth: McpUpstreamAuth
) -> List[DiscoveredTool]:
    """Page through ``tools/list`` until the server stops offering a cursor."""
    tools: List[DiscoveredTool] = []
    cursor: Optional[str] = None
    # A page cap rather than a tool cap alone: a server that keeps returning
    # the same cursor would otherwise be followed forever, and the tool cap
    # only stops the result from growing, not the loop.
    for _ in range(20):
        params: Optional[Dict[str, Any]] = (
            None if cursor is None else {"cursor": cursor}
        )
        result = _extract_result(
            await call(_request(request_id, "tools/list", params)), auth
        )
        tools.extend(_tools_from_result(result))
        if len(tools) >= max_tools:
            return tools[:max_tools]
        next_cursor = result.get("nextCursor") if isinstance(result, dict) else None
        if not next_cursor:
            break
        cursor = next_cursor
        request_id += 1
    return tools[:max_tools]


async def _discover_streamable(
    session: "_Session",
    url: str,
    auth: McpUpstreamAuth,
    max_tools: int,
) -> List[DiscoveredTool]:
    async with _streamable_rpc(session, url, auth) as call:
        return await _list_tools(call, 2, max_tools, auth)


@asynccontextmanager
async def _streamable_rpc(session: "_Session", url: str, auth: McpUpstreamAuth):
    """An initialized Streamable HTTP session yielding a ``call(payload)``.

    Each use is a fresh ``initialize``: nothing is kept open between
    requests, so one caller's tool call never rides a session another caller
    opened.
    """
    message, session_id = await _post_json(session, url, _initialize_payload(1), auth)
    result = _extract_result(message, auth)
    negotiated = result.get("protocolVersion") if isinstance(result, dict) else None
    if isinstance(negotiated, str) and negotiated:
        session.protocol_version = negotiated
    session.session_required = bool(session_id)
    if session_id:
        # ``notifications/initialized`` has no id and no body to act on. It is
        # still bounded and still must not follow a redirect: a 307 here would
        # send the caller's credential to whatever the upstream named.
        headers = session._headers(auth)
        headers["Content-Type"] = "application/json"
        headers["Accept"] = "application/json, text/event-stream"
        headers["Mcp-Session-Id"] = session_id
        async with session._session.post(
            url,
            json=_notification("notifications/initialized"),
            headers=headers,
            allow_redirects=False,
        ) as response:
            await _read_limited(response, session._max_bytes)

    async def call(payload: Dict[str, Any]) -> Any:
        headers = session._headers(auth)
        headers["Content-Type"] = "application/json"
        headers["Accept"] = "application/json, text/event-stream"
        if session_id:
            headers["Mcp-Session-Id"] = session_id
        async with session._session.post(
            url, json=payload, headers=headers, allow_redirects=False
        ) as response:
            if response.status >= 400:
                raise _response_error(response)
            content_type = response.headers.get("Content-Type", "")
            body = await _read_limited(response, session._max_bytes)
            if not body:
                return None
            if "text/event-stream" in content_type:
                return _event_stream_message_by_id(body, payload["id"])
            try:
                return json.loads(body)
            except ValueError as e:
                raise McpClientError(f"malformed upstream response: {e}") from e

    yield call


async def discover_tools(
    endpoint_url: str,
    transport: str,
    auth: McpUpstreamAuth,
) -> McpDiscoveryResult:
    """Run ``initialize`` + ``tools/list`` against an upstream MCP server.

    Every call dials the upstream: the two callers are an operator's probe
    (which must answer for the configuration in front of them, not a stale
    one) and a sync, and neither benefits from a cached answer. ``transport``
    names the transport the caller registered; Streamable HTTP is the only one
    this client speaks.
    """
    return await _discover(endpoint_url, auth)


async def _discover(
    endpoint_url: str,
    auth: McpUpstreamAuth,
) -> McpDiscoveryResult:
    timeout = envs.MCP_TOOLS_DISCOVER_TIMEOUT_SECONDS
    max_bytes = envs.MCP_TOOLS_DISCOVER_MAX_RESPONSE_BYTES
    max_tools = envs.MCP_TOOLS_DISCOVER_MAX_TOOLS
    try:
        # One deadline for the whole pass, DNS included. ClientTimeout is per
        # request, so a server that answered each request just inside the
        # timeout could otherwise stretch initialize, the notification and
        # every tools/list page to a multiple of it.
        async with asyncio.timeout(timeout):
            async with _Session(endpoint_url, timeout, max_bytes) as session:
                tools = await _discover_streamable(
                    session,
                    endpoint_url,
                    auth,
                    max_tools,
                )
                session_required = session.session_required
                protocol_version = session.protocol_version
    except McpClientError:
        raise
    except asyncio.TimeoutError:
        raise McpClientError(
            f"timed out after {timeout}s connecting to the MCP server"
        ) from None
    except aiohttp.ClientError as e:
        raise McpClientError(f"could not connect to the MCP server: {e}") from e
    return McpDiscoveryResult(
        tools=tools,
        session_required=session_required,
        protocol_version=protocol_version,
    )


# One tool call may legitimately take longer than a tools/list, so it gets
# its own deadline rather than the discovery one.
TOOL_CALL_TIMEOUT_SECONDS = 30


async def call_tool(
    endpoint_url: str,
    transport: str,
    auth: McpUpstreamAuth,
    tool_name: str,
    arguments: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run ``initialize`` + ``tools/call`` against an upstream MCP server.

    Returns the JSON-RPC ``result`` object as-is; ``isError`` inside it is
    the tool's own failure report and is left for the caller to interpret.
    Never cached: a call has side effects upstream and must run every time.
    """
    params: Dict[str, Any] = {"name": tool_name}
    if arguments is not None:
        params["arguments"] = arguments
    timeout = TOOL_CALL_TIMEOUT_SECONDS
    max_bytes = envs.MCP_TOOLS_DISCOVER_MAX_RESPONSE_BYTES
    try:
        async with asyncio.timeout(timeout):
            async with _Session(endpoint_url, timeout, max_bytes) as session:
                async with _streamable_rpc(session, endpoint_url, auth) as call:
                    message = await call(_request(2, "tools/call", params))
    except McpClientError:
        raise
    except asyncio.TimeoutError:
        raise McpClientError(
            f"timed out after {timeout}s calling the MCP tool"
        ) from None
    except aiohttp.ClientError as e:
        raise McpClientError(f"could not connect to the MCP server: {e}") from e
    result = _extract_result(message, auth)
    if not isinstance(result, dict):
        raise McpClientError("malformed tools/call response")
    return result
