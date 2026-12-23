"""Control-plane client for external MCP servers.

Only two things are needed from an upstream MCP server: ``initialize`` and
``tools/list``, to show a user what a server offers. Both run over SSE or
Streamable HTTP, the two transports v1 registers. Nothing here speaks to the
gateway: the gateway forwards the caller's MCP traffic itself, and this
module is the control plane talking to the upstream directly, with the
credentials the platform stores.

Every address comes from an operator, so the module treats it as untrusted
input. :func:`validate_mcp_endpoint_url` refuses anything that is not
``http(s)``, anything carrying credentials in the URL, and any host that
resolves to loopback, link-local, multicast, reserved or unlisted private
space. The address is resolved once, validated, and the connection is then
pinned to exactly those addresses, so a hostname cannot resolve to a safe
address during validation and a different one during the request.
"""

import asyncio
import base64
import hashlib
import ipaddress
import json
import logging
import socket
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urljoin, urlsplit, urlunsplit

import aiohttp
from aiohttp.abc import AbstractResolver, ResolveResult

from gpustack import envs

logger = logging.getLogger(__name__)

# The protocol version this client speaks. A server answers ``initialize``
# with the version it selected, and that value is echoed on every later
# request as ``MCP-Protocol-Version``.
MCP_PROTOCOL_VERSION = "2025-03-26"


class McpClientError(Exception):
    """A discovery or probe failure whose message is safe to show a caller."""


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
            raw = f"{self.username}:{self.password or ''}".encode()
            headers["Authorization"] = "Basic " + base64.b64encode(raw).decode()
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


def _allowed_private_networks() -> List[ipaddress.IPv4Network | ipaddress.IPv6Network]:
    raw = (envs.MCP_ALLOW_PRIVATE_CIDRS or "").strip()
    if not raw:
        return []
    networks = []
    for entry in raw.split(","):
        entry = entry.strip()
        if not entry:
            continue
        try:
            networks.append(ipaddress.ip_network(entry, strict=False))
        except ValueError as e:
            raise ValueError(
                f"GPUSTACK_MCP_ALLOW_PRIVATE_CIDRS entry {entry!r} is not a " "CIDR"
            ) from e
    return networks


def _refuse_address(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> Optional[str]:
    """Why this resolved address may not be connected to, or None.

    Loopback, link-local (which covers the cloud metadata address), multicast,
    reserved and unspecified space are refused outright -- no allowlist makes
    them safe to reach from a control plane. Other private space is refused
    unless an operator listed its CIDR, which is how a cluster-internal MCP
    server is opted in.
    """
    if ip.is_loopback:
        return "loopback address"
    if ip.is_link_local:
        return "link-local address"
    if ip.is_multicast:
        return "multicast address"
    if ip.is_reserved:
        return "reserved address"
    if ip.is_unspecified:
        return "unspecified address"
    if ip.is_private:
        for network in _allowed_private_networks():
            if ip in network:
                return None
        return "private address"
    return None


async def _resolve_target(url: str) -> Dict[Tuple[str, int], List[ResolveResult]]:
    """Resolve ``url``'s host and return the validated addresses, pinned.

    Raises :class:`McpClientError` when any resolved address is refused. The
    whole set is refused rather than the safe subset used: a hostname with one
    safe and one refused address is a DNS rebinding away from reaching the
    refused one, and aiohttp would happily try the next address on failure.
    """
    parsed = urlsplit(url)
    host = parsed.hostname
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    loop = asyncio.get_running_loop()
    try:
        infos = await loop.getaddrinfo(
            host, port, family=socket.AF_UNSPEC, type=socket.SOCK_STREAM
        )
    except OSError as e:
        raise McpClientError(f"could not resolve {host!r}: {e}") from e
    results: Dict[str, ResolveResult] = {}
    for family, _socktype, proto, _canonname, sockaddr in infos:
        address = sockaddr[0]
        try:
            ip = ipaddress.ip_address(address)
        except ValueError:
            raise McpClientError(f"{host!r} resolved to an unusable address")
        reason = _refuse_address(ip)
        if reason is not None:
            raise McpClientError(
                f"refusing to connect to {host!r}: it resolves to a {reason}"
            )
        results[address] = ResolveResult(
            hostname=host,
            host=address,
            port=port,
            family=family,
            proto=proto,
            flags=socket.AI_NUMERICHOST,
        )
    if not results:
        raise McpClientError(f"could not resolve {host!r}")
    return {(host, port): list(results.values())}


class _PinnedResolver(AbstractResolver):
    """Answers only the addresses :func:`_resolve_target` approved.

    The URL keeps its hostname, so the Host header and TLS SNI are unchanged,
    while the connection goes to an address that was actually checked.
    """

    def __init__(self, addresses: Dict[Tuple[str, int], List[ResolveResult]]):
        self._addresses = addresses

    async def resolve(self, host, port=0, family=socket.AF_INET):
        results = self._addresses.get((host, port)) or self._addresses.get((host, 0))
        if not results:
            # aiohttp may ask for port 0 or for a port other than the one the
            # URL named; the validated set is still the one for this host.
            for (candidate_host, _port), candidate in self._addresses.items():
                if candidate_host == host:
                    results = candidate
                    break
        if not results:
            raise OSError(f"no validated address for {host!r}")
        return results

    async def close(self) -> None:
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


# A JSON-RPC error text is persisted in state_message and shown in the UI, so
# it is bounded and stripped of every credential this client itself sent.
_UPSTREAM_ERROR_MAX_CHARS = 512


def _secret_values(auth: Optional[McpUpstreamAuth]) -> List[str]:
    values: List[str] = []
    if auth is None:
        return values
    for value in (auth.token, auth.password):
        if value:
            values.append(value)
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


class _SseReader:
    """Reads one SSE stream: the endpoint announcement and JSON-RPC replies."""

    def __init__(self, response: aiohttp.ClientResponse, max_bytes: int):
        self._response = response
        self._max_bytes = max_bytes
        self._endpoint: asyncio.Future[str] = asyncio.get_running_loop().create_future()
        self._pending: Dict[int, asyncio.Future] = {}
        self._task = asyncio.create_task(self._read())

    async def _read(self) -> None:
        event: Optional[str] = None
        data_lines: List[str] = []
        received = 0
        try:
            async for raw in self._response.content:
                received += len(raw)
                if received > self._max_bytes:
                    self._fail(
                        McpClientError(
                            f"upstream SSE stream exceeded {self._max_bytes} bytes"
                        )
                    )
                    return
                line = raw.decode("utf-8", "replace").rstrip("\r\n")
                if not line:
                    if data_lines:
                        self._dispatch(event, "\n".join(data_lines))
                    event, data_lines = None, []
                    continue
                if line.startswith(":"):
                    continue
                if line.startswith("event:"):
                    event = line[len("event:") :].strip()
                elif line.startswith("data:"):
                    data_lines.append(line[len("data:") :].strip())
        except asyncio.CancelledError:
            raise
        except Exception as e:
            self._fail(McpClientError(f"upstream SSE stream failed: {e}"))
        finally:
            self._fail(McpClientError("upstream SSE stream closed"))

    def _fail(self, error: Exception) -> None:
        if not self._endpoint.done():
            self._endpoint.set_exception(error)
        for future in self._pending.values():
            if not future.done():
                future.set_exception(error)

    def _dispatch(self, event: Optional[str], data: str) -> None:
        if event == "endpoint":
            if not self._endpoint.done():
                self._endpoint.set_result(data)
            return
        try:
            message = json.loads(data)
        except ValueError:
            return
        if not isinstance(message, dict):
            return
        message_id = message.get("id")
        if isinstance(message_id, int):
            future = self._pending.get(message_id)
            if future is not None and not future.done():
                future.set_result(message)

    async def endpoint(self, timeout: float) -> str:
        try:
            return await asyncio.wait_for(self._endpoint, timeout)
        except asyncio.TimeoutError:
            raise McpClientError(
                "upstream did not announce its message endpoint"
            ) from None

    def expect(self, message_id: int) -> asyncio.Future:
        future: asyncio.Future = asyncio.get_running_loop().create_future()
        self._pending[message_id] = future
        return future

    async def wait(self, future: asyncio.Future, timeout: float) -> Any:
        try:
            return await asyncio.wait_for(future, timeout)
        except asyncio.TimeoutError:
            raise McpClientError(
                "timed out waiting for the upstream response"
            ) from None
        finally:
            for message_id, pending in list(self._pending.items()):
                if pending is future:
                    self._pending.pop(message_id, None)

    def close(self) -> None:
        self._task.cancel()
        self._response.close()


def _apply_upstream_path(url: str, upstream_path: Optional[str]) -> str:
    if not upstream_path:
        return url
    parsed = urlsplit(url)
    return urlunsplit((parsed.scheme, parsed.netloc, upstream_path, parsed.query, ""))


def _sse_url(endpoint_url: str, upstream_path: Optional[str]) -> str:
    return _apply_upstream_path(endpoint_url, upstream_path or "/sse")


def _streamable_url(endpoint_url: str, upstream_path: Optional[str]) -> str:
    return _apply_upstream_path(endpoint_url, upstream_path)


class _Session:
    """One discovery pass: a pinned connector plus the negotiated protocol."""

    def __init__(self, endpoint_url: str, timeout: float, max_bytes: int):
        self._endpoint_url = endpoint_url
        self._timeout = aiohttp.ClientTimeout(total=timeout)
        self._max_bytes = max_bytes
        self.protocol_version = MCP_PROTOCOL_VERSION

    async def __aenter__(self) -> "_Session":
        # Resolved here rather than in __init__ so it runs on the caller's
        # loop, and immediately before the connector that pins it is built.
        addresses = await _resolve_target(self._endpoint_url)
        self._session = aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(resolver=_PinnedResolver(addresses)),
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
            raise McpClientError(f"upstream answered {response.status}")
        session_id = response.headers.get("Mcp-Session-Id")
        content_type = response.headers.get("Content-Type", "")
        body = await _read_limited(response, session._max_bytes)
        if not body:
            return None, session_id
        if "text/event-stream" in content_type:
            return _sse_message_by_id(body, payload["id"]), session_id
        try:
            return json.loads(body), session_id
        except ValueError as e:
            raise McpClientError(f"malformed upstream response: {e}") from e


def _sse_messages(body: bytes) -> List[Any]:
    """Every JSON-RPC message in an SSE body, in arrival order."""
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


def _sse_message_by_id(body: bytes, message_id: int) -> Any:
    """The JSON-RPC message carrying ``message_id``, or None.

    A Streamable HTTP server may answer a POST with a single SSE event. The
    response is complete by the time it is read, but it can still carry more
    than one message: a notification or log event may sit beside the reply, and
    tools/list pages share the stream with initialize. Matching by id binds
    each reply to the request it answers instead of to its position.
    """
    for message in _sse_messages(body):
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
    message, session_id = await _post_json(session, url, _initialize_payload(1), auth)
    result = _extract_result(message, auth)
    negotiated = result.get("protocolVersion") if isinstance(result, dict) else None
    if isinstance(negotiated, str) and negotiated:
        session.protocol_version = negotiated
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
                raise McpClientError(f"upstream answered {response.status}")
            content_type = response.headers.get("Content-Type", "")
            body = await _read_limited(response, session._max_bytes)
            if not body:
                return None
            if "text/event-stream" in content_type:
                return _sse_message_by_id(body, payload["id"])
            try:
                return json.loads(body)
            except ValueError as e:
                raise McpClientError(f"malformed upstream response: {e}") from e

    return await _list_tools(call, 2, max_tools, auth)


async def _discover_sse(
    session: "_Session",
    sse_url: str,
    auth: McpUpstreamAuth,
    max_tools: int,
) -> List[DiscoveredTool]:
    headers = session._headers(auth)
    headers["Accept"] = "text/event-stream"
    timeout = session._timeout.total or envs.MCP_TOOLS_DISCOVER_TIMEOUT_SECONDS
    async with session._session.get(
        sse_url, headers=headers, allow_redirects=False
    ) as response:
        if response.status >= 400:
            raise McpClientError(f"upstream answered {response.status}")
        reader = _SseReader(response, session._max_bytes)
        try:
            post_url = urljoin(sse_url, await reader.endpoint(timeout))
            validate_mcp_endpoint_url(post_url)
            # A relative endpoint resolves against the SSE URL, so this is a
            # same-origin redirect in all but name; an absolute one naming
            # another host is not followed.
            if urlsplit(post_url).netloc != urlsplit(sse_url).netloc:
                raise McpClientError("upstream SSE endpoint is on a different host")

            async def post(payload: Dict[str, Any]) -> None:
                post_headers = session._headers(auth)
                post_headers["Content-Type"] = "application/json"
                post_headers["Accept"] = "application/json, text/event-stream"
                async with session._session.post(
                    post_url, json=payload, headers=post_headers, allow_redirects=False
                ) as post_response:
                    body = await _read_limited(post_response, session._max_bytes)
                    if post_response.status >= 400:
                        raise McpClientError(
                            f"upstream answered {post_response.status}"
                        )
                    # A response may arrive inline rather than on the stream.
                    if body:
                        content_type = post_response.headers.get("Content-Type", "")
                        inline = (
                            _sse_message_by_id(body, payload["id"])
                            if "text/event-stream" in content_type
                            else _parse_json(body)
                        )
                        if (
                            isinstance(inline, dict)
                            and inline.get("id") == payload["id"]
                        ):
                            future = reader._pending.get(payload["id"])
                            if future is not None and not future.done():
                                future.set_result(inline)

            async def call(payload: Dict[str, Any]) -> Any:
                future = reader.expect(payload["id"])
                await post(payload)
                return await reader.wait(future, timeout)

            message = await call(_initialize_payload(1))
            result = _extract_result(message, auth)
            negotiated = (
                result.get("protocolVersion") if isinstance(result, dict) else None
            )
            if isinstance(negotiated, str) and negotiated:
                session.protocol_version = negotiated
            await post(_notification("notifications/initialized"))
            return await _list_tools(call, 2, max_tools, auth)
        finally:
            reader.close()


def _parse_json(body: bytes) -> Any:
    try:
        return json.loads(body)
    except ValueError:
        return None


async def discover_tools(
    endpoint_url: str,
    transport: str,
    upstream_path: Optional[str],
    auth: McpUpstreamAuth,
    *,
    use_cache: bool = True,
) -> McpDiscoveryResult:
    """Run ``initialize`` + ``tools/list`` against an upstream MCP server.

    Results are cached for ``GPUSTACK_MCP_TOOLS_DISCOVER_CACHE_TTL_SECONDS``
    so repeatedly opening a detail page does not become a probe loop. The
    cache key hashes the whole configuration, credentials included, so
    changing a token invalidates it without the key carrying the token.
    """
    key = _cache_key(endpoint_url, transport, upstream_path, auth)
    if use_cache:
        cached = await _cache_get(key)
        if cached is not None:
            return cached
    async with _cache_lock(key):
        if use_cache:
            cached = await _cache_get(key)
            if cached is not None:
                return cached
        result = await _discover(endpoint_url, transport, upstream_path, auth)
        if use_cache:
            _cache_set(key, result)
        return result


async def _discover(
    endpoint_url: str,
    transport: str,
    upstream_path: Optional[str],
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
                if transport == "sse":
                    tools = await _discover_sse(
                        session, _sse_url(endpoint_url, upstream_path), auth, max_tools
                    )
                else:
                    tools = await _discover_streamable(
                        session,
                        _streamable_url(endpoint_url, upstream_path),
                        auth,
                        max_tools,
                    )
    except McpClientError:
        raise
    except asyncio.TimeoutError:
        raise McpClientError(
            f"timed out after {timeout}s connecting to the MCP server"
        ) from None
    except aiohttp.ClientError as e:
        raise McpClientError(f"could not connect to the MCP server: {e}") from e
    return McpDiscoveryResult(tools=tools)


_cache: Dict[str, Tuple[float, McpDiscoveryResult]] = {}
_cache_locks: Dict[str, "_CacheLock"] = {}
_cache_guard = asyncio.Lock()


@dataclass
class _CacheLock:
    """A per-key lock with a count of the callers holding or waiting on it.

    The count is what makes retiring the entry safe: an entry is removed only
    when nobody references it, so a waiter can never be handed a lock that
    another caller has just replaced.
    """

    lock: asyncio.Lock
    users: int = 0


def _cache_key(
    endpoint_url: str,
    transport: str,
    upstream_path: Optional[str],
    auth: McpUpstreamAuth,
) -> str:
    material = json.dumps(
        {
            "endpoint_url": endpoint_url,
            "transport": transport,
            "upstream_path": upstream_path,
            "auth": {
                "type": auth.type,
                "token": auth.token,
                "username": auth.username,
                "password": auth.password,
                "headers": auth.headers,
            },
        },
        sort_keys=True,
    )
    return hashlib.sha256(material.encode()).hexdigest()


async def _cache_get(key: str) -> Optional[McpDiscoveryResult]:
    async with _cache_guard:
        entry = _cache.get(key)
        if entry is not None:
            stored_at, result = entry
            if (
                time.monotonic() - stored_at
                >= envs.MCP_TOOLS_DISCOVER_CACHE_TTL_SECONDS
            ):
                _cache.pop(key, None)
                entry = None
    if entry is None:
        return None
    return entry[1]


def _cache_set(key: str, result: McpDiscoveryResult) -> None:
    """Store one entry, dropping expired and least-recently-used ones first.

    Size and age are bounded together: an entry past its TTL is retired on the
    next write even if nobody reads its key again, and the entry count is held
    at the configured maximum by evicting the oldest ``stored_at``.
    """
    now = time.monotonic()
    ttl = envs.MCP_TOOLS_DISCOVER_CACHE_TTL_SECONDS
    for cached_key, (stored_at, _) in list(_cache.items()):
        if now - stored_at >= ttl:
            _cache.pop(cached_key, None)
    _cache[key] = (now, result)
    max_entries = max(0, envs.MCP_TOOLS_DISCOVER_CACHE_MAX_ENTRIES)
    while len(_cache) > max_entries:
        oldest = min(_cache, key=lambda cached_key: _cache[cached_key][0])
        _cache.pop(oldest, None)


@asynccontextmanager
async def _cache_lock(key: str):
    """Serialize discovery for one key, and retire the lock when unused."""
    async with _cache_guard:
        entry = _cache_locks.get(key)
        if entry is None:
            entry = _CacheLock(asyncio.Lock())
            _cache_locks[key] = entry
        entry.users += 1
        lock = entry.lock
    try:
        async with lock:
            yield
    finally:
        async with _cache_guard:
            entry.users -= 1
            if entry.users == 0 and _cache_locks.get(key) is entry:
                _cache_locks.pop(key, None)
