#!/usr/bin/env python3
"""
HTTP Proxy Server based on asyncio

Supports HTTP/1.1 proxy protocol:
- HTTP requests: Client sends full URI (http://host:port/path)
- HTTPS requests: CONNECT method to establish tunnel

Run:
    python -m gpustack.websocket_proxy.main --host 0.0.0.0 --port 8080

Test:
    curl --proxy http://localhost:8080 http://example.com
    curl --proxy http://localhost:8080 https://example.com
"""

import ipaddress
import logging
import asyncio
import re
from dataclasses import dataclass
from functools import partial
from fastapi import HTTPException
from typing import Optional, Dict, Callable, Coroutine, Any, Tuple, TypeAlias
from urllib.parse import urlparse

from .connection_manager import BaseConnectionManager
from .connection import AsyncIOConnection, tunnel, IOConnection

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class StallPolicy:
    """Segmented budget for bounding an upstream that stops responding.

    Silence means different things before and after the first response body
    byte, so a single idle value cannot express both: before it, silence is
    indistinguishable from queueing or the prefill of a long prompt; after it, a
    healthy streaming upstream usually emits data continuously and a long gap
    often means it is wedged -- unless it is busy generating a tool-call
    argument, which is why ``idle_timeout`` can be turned off.

    The error payloads are supplied by the caller so this package stays free of
    ``gpustack`` imports.
    """

    # Backstop on the wait for the first body byte of a streaming response.
    ttft_timeout: float
    # Inter-chunk budget, applied only once a streaming response has started.
    # 0 disables it: an engine may emit nothing while it generates a long
    # tool-call argument, and only the absolute ceiling then applies.
    idle_timeout: float
    # Absolute ceiling on the whole response, and the only bound that applies
    # while the response head has not arrived yet.
    total_timeout: float
    # Body of the synthesized 504 returned when the stall predates the head.
    error_body: bytes = b'{"error":{"message":"upstream stalled"}}'
    # Terminal frames appended when the stall happens mid-stream.
    error_sse: bytes = (
        b'\n\ndata: {"error":{"message":"upstream stalled"}}\n\ndata: [DONE]\n\n'
    )


@dataclass(frozen=True)
class ProxyTarget:
    """Resolved target metadata passed to a target authorizer."""

    method: str
    host: str
    port: int
    client_id: Optional[Any] = None
    routed_by_header: bool = False
    has_tunnel: bool = False


# ==================== Handler Functions ====================
ConnectionManagerGetter: TypeAlias = Callable[[str], Optional[BaseConnectionManager]]
ConnectionManagerResolver: TypeAlias = Callable[
    [str], Tuple[Optional[Any], Optional[BaseConnectionManager]]
]
HeaderAuthenticator: TypeAlias = Callable[[Dict[str, str]], Coroutine[Any, Any, Any]]
# Takes the request headers, method and URI.
HeaderRouter: TypeAlias = Callable[
    [Dict[str, str], str, str], Coroutine[Any, Any, Tuple[Optional[str], int]]
]
TargetAuthorizer: TypeAlias = Callable[
    [Any, ProxyTarget], Coroutine[Any, Any, Optional[bool]]
]


# A CONNECT target: a host and an optional port, with an IPv6 host in brackets.
# User info, a path, a query or a fragment do not match.
_CONNECT_AUTHORITY = re.compile(
    r"(?:\[(?P<ipv6>[0-9A-Fa-f:.]+)\]|(?P<host>[A-Za-z0-9._~%!$&'()*+,;=-]+))"
    r"(?::(?P<port>[0-9]{1,5}))?"
)


def _url_host(host: str) -> str:
    """Bracket an IPv6 literal so it can be followed by ``:port``.

    This is the rule of ``gpustack.utils.network.format_url_host``, kept here
    so this module does not import gpustack utilities.
    """
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return host
    return f"[{host}]" if address.version == 6 else host


def _split_authority(authority: str) -> Tuple[str, Optional[int]]:
    """Split a CONNECT ``host[:port]`` target, where an IPv6 host is bracketed.

    The port is ``None`` when absent.

    Raises:
        ValueError: If the target holds anything besides a host and a port,
            a bracketed host is not an IPv6 address, or the port is out of
            range.
    """
    match = _CONNECT_AUTHORITY.fullmatch(authority)
    if match is None:
        raise ValueError(f"Invalid CONNECT target: {authority!r}")
    host = match["ipv6"] or match["host"]
    if match["ipv6"] is not None:
        # Raises ValueError unless the bracketed host is an IPv6 address.
        ipaddress.IPv6Address(host)
    port = None if match["port"] is None else int(match["port"])
    if port is not None and port > 65535:
        raise ValueError(f"Invalid CONNECT port: {port}")
    return host, port


async def _read_line(reader: asyncio.StreamReader) -> Optional[str]:
    """Read a line from the client"""
    try:
        line = await reader.readline()
        if not line:
            return None
        return line.decode('utf-8').strip()
    except Exception:
        return None


async def _read_headers(reader: asyncio.StreamReader) -> Dict[str, str]:
    """Read all headers from the client"""
    headers = {}
    while True:
        line = await _read_line(reader)
        if not line:
            break
        if line == "":
            break
        if ":" in line:
            key, value = line.split(":", 1)
            name = key.strip().lower()
            headers[name] = value.strip()
    return headers


async def _handle_connect(
    client_connection: AsyncIOConnection,
    target: str,
    connection_manager: BaseConnectionManager,
) -> None:
    """Handle CONNECT request for HTTPS tunnel"""
    try:
        host, port = _split_authority(target)
    except ValueError:
        await client_connection.send_error(400, "Invalid CONNECT target")
        return
    if port is None:
        port = 443

    try:
        target_url = f"tcp://{_url_host(host)}:{port}"
        logger.debug(
            f"[Proxy] Connecting to {target_url} with manager: {connection_manager}"
        )
        connection = await asyncio.wait_for(
            connection_manager.connect(target_url), timeout=30
        )
        logger.debug(f"[Proxy] Connection established: {connection}")
    except Exception as e:
        logger.exception(
            f"[Proxy] Error connecting to target {host}:{port}, error: {e}"
        )
        await client_connection.send_error(502, str(e))
        return

    # Send 200 Connection Established
    await client_connection.write_connect_established()
    await tunnel(client_connection, connection)


# Hop-by-hop headers that should not be forwarded
# Per RFC 7230 Section 6.1, these headers are hop-by-hop:
# connection, keep-alive, proxy-authenticate, proxy-authorization,
# proxy-connection, te, trailer, transfer-encoding, upgrade
# Note: Upgrade is NOT in this list - it's an end-to-end header
# that should be forwarded to the backend server (needed for WebSocket)
HOP_BY_HOP_HEADERS = {
    'connection',
    'keep-alive',
    'proxy-authenticate',
    'proxy-authorization',
    'proxy-connection',
    'te',
    'trailer',
    # Do not filter 'transfer-encoding' as it may be needed for chunked encoding, and the backend server should handle it correctly.
    # 'transfer-encoding',
    'host',
}


def _filter_headers(headers) -> list[tuple[str, str]]:
    """Filter out hop-by-hop headers that should not be forwarded.
    Supports list of tuples (for response headers) or dict (for request headers).
    """
    filtered: list[tuple[str, str]] = []
    connection_values: set[str] = set()
    conn_header = None
    # Extract values from Connection header
    if isinstance(headers, dict):
        conn_header = headers.get('connection', '')
    elif isinstance(headers, list):
        conn_header = _header_get(headers, 'connection')
    if conn_header:
        for v in conn_header.split(','):
            connection_values.add(v.strip().lower())

    # Iterate over headers (supports both dict and list of tuples)
    if isinstance(headers, dict):
        items = headers.items()
    else:
        items = headers
    for key, value in items:
        # Skip hop-by-hop headers
        if key.lower() in HOP_BY_HOP_HEADERS:
            continue
        # Skip headers listed in Connection header
        if key.lower() in connection_values:
            continue
        filtered.append((key, value))

    return filtered


def _get_request(
    method: str,
    path: str,
    headers: Dict[str, str],
) -> str:
    """Construct HTTP request line and headers for forwarding"""
    request = f"{method} {path} HTTP/1.1\r\n"
    for key, value in headers:
        request += f"{key}: {value}\r\n"
    request += "\r\n"
    return request


async def _handle_http(
    client_connection: AsyncIOConnection,
    method: str,
    uri: str,
    headers: Dict[str, str],
    connection_manager: BaseConnectionManager,
    header_router: Optional[HeaderRouter] = None,
    stall_policy: Optional[StallPolicy] = None,
    resolved_target: Optional[Tuple[Optional[str], int]] = None,
    *,
    target_host_port: Optional[Tuple[str, int]] = None,
) -> None:
    """Handle HTTP request with full URI"""
    parsed = urlparse(uri)
    if target_host_port is not None:
        host, port = target_host_port
        # Only requests the header router claimed are inference requests. The
        # same proxy port also carries internal worker APIs -- log following,
        # for one -- where a multi-minute silence is normal and a tight
        # inter-chunk budget would cut the stream off.
        routed_by_header = (
            resolved_target is not None and resolved_target[0] is not None
        )
    else:
        host, port = (
            resolved_target
            if resolved_target is not None
            else (
                await header_router(headers, method, uri)
                if header_router
                else (None, 0)
            )
        )
        routed_by_header = host is not None
        if host is None:
            host = parsed.hostname
            port = (
                (80 if parsed.scheme == "http" else 443)
                if parsed.port is None
                else parsed.port
            )

    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"

    if not host:
        await client_connection.send_error(400, "Invalid URI")
        return

    logger.debug("[Proxy] %s -> %s:%s", method, host, port)

    # Filter hop-by-hop headers
    filtered_headers: list[tuple[str, str]] = _filter_headers(headers)
    url_host = _url_host(host)
    host_value = f"{url_host}:{port}" if port != 80 else url_host
    filtered_headers.append(('host', host_value))

    # Model-routed inference traffic returns 503 on tunnel unavailability so
    # the gateway LB can re-select a healthy peer; generic proxy traffic keeps
    # 502 Bad Gateway semantics.
    upstream_error_status = 503 if routed_by_header else 502

    try:
        target_url = f"tcp://{url_host}:{port}"
        connection = await asyncio.wait_for(
            connection_manager.connect(target_url), timeout=30
        )
    except Exception as e:
        logger.exception(
            f"[Proxy] Error connecting to target {host}:{port}, error: {e}"
        )
        await client_connection.send_error(upstream_error_status, str(e))
        return

    try:
        await tunnel(
            client_connection,
            connection,
            request=_get_request(method, path, filtered_headers),
            response_relay=partial(
                wait_for_complete_response,
                stall_policy=stall_policy if routed_by_header else None,
                expect_body=method != "HEAD",
                empty_response_status=503 if routed_by_header else None,
                close_connection=True,
            ),
            initial_send_error_status=upstream_error_status,
        )

    except HTTPException as e:
        await client_connection.send_error(e.status_code, e.detail)
    finally:
        if connection:
            await connection.close()


def _header_get(headers: list[tuple[str, str]], key: str) -> str:
    """Get header value from headers list. Returns empty string if not found."""
    for k, v in headers:
        if k == key.lower():
            return v
    return ""


_EVENT_STREAM_CONTENT_TYPE = 'text/event-stream'


def _parse_response_head(head: bytes) -> Tuple[Optional[int], bool, int, bool]:
    """Extract ``(content_length, is_event_stream, status_code, is_chunked)`` from
    a response head."""
    content_length: Optional[int] = None
    is_event_stream = False
    is_chunked = False
    status_code = 0

    lines = head.decode('utf-8', errors='ignore').split('\r\n')
    status_line = lines[0].split()
    if len(status_line) >= 2 and status_line[1].isdigit():
        status_code = int(status_line[1])

    for line in lines[1:]:
        lowered = line.lower()
        if lowered.startswith('content-length:'):
            try:
                content_length = int(line.split(':', 1)[1].strip())
            except ValueError:
                pass  # malformed value — fall through to chunked streaming
        elif lowered.startswith('content-type:'):
            is_event_stream = _EVENT_STREAM_CONTENT_TYPE in lowered
        elif lowered.startswith('transfer-encoding:'):
            is_chunked = 'chunked' in line.split(':', 1)[1].lower()
    return content_length, is_event_stream, status_code, is_chunked


async def _read_from_remote(
    remote_reader: IOConnection, timeout: Optional[float]
) -> bytes:
    # Passing no timeout keeps the connection's own default bound, which is what
    # unsegmented traffic has always used.
    if timeout is None:
        return await remote_reader.read()
    return await remote_reader.read(timeout=timeout)


class _ChunkedBoundaryTracker:
    """Follows the chunked framing of the body being relayed.

    Raw forwarding leaves the client mid-chunked-decode, so whether an error
    chunk may be appended on a stall depends on the relay position sitting
    exactly at a chunk boundary -- which can only be known by parsing the
    framing as the bytes pass through.

    Malformed framing stops tracking (``at_boundary`` stays false) but does
    not stop relaying: the client will reject the body either way, and the
    upstream bytes still belong downstream.
    """

    def __init__(self) -> None:
        # Set once the terminating 0-chunk (and its trailer section) arrived.
        self.finished = False
        # True only when the relay position is right before a chunk-size line.
        self.at_boundary = True
        self._pending = b''
        self._state = 'size'  # 'size' | 'data' | 'data_crlf' | 'trailer'
        self._remaining = 0
        self._dead = False

    def feed(self, data: bytes) -> None:
        """Consume body bytes as they are forwarded to the client."""
        if self._dead:
            return
        self._pending += data
        while self._pending and not self.finished:
            if self._state == 'data':
                take = min(len(self._pending), self._remaining)
                self._pending = self._pending[take:]
                self._remaining -= take
                if self._remaining == 0:
                    self._state = 'data_crlf'
                self.at_boundary = False
            elif self._state == 'data_crlf':
                if len(self._pending) < 2:
                    self.at_boundary = False
                    return
                self._pending = self._pending[2:]
                self._state = 'size'
                self.at_boundary = True
            else:
                # 'size' and 'trailer' both parse one CRLF-delimited line.
                line_end = self._pending.find(b'\r\n')
                if line_end < 0:
                    self.at_boundary = False
                    return
                line = self._pending[:line_end]
                self._pending = self._pending[line_end + 2 :]
                if self._state == 'trailer':
                    if not line:
                        self.finished = True
                        self.at_boundary = False
                    continue
                size_field = line.split(b';', 1)[0]
                try:
                    size = int(size_field.strip() or b'x', 16)
                except ValueError:
                    # Unparseable framing: give up tracking, keep relaying.
                    self._dead = True
                    self.at_boundary = False
                    self._pending = b''
                    return
                if size == 0:
                    self._state = 'trailer'
                    self.at_boundary = False
                else:
                    self._remaining = size
                    self._state = 'data'
                    self.at_boundary = False


async def _report_stall(
    client_writer: IOConnection,
    stall_policy: Optional[StallPolicy],
    headers_sent: bool,
    is_event_stream: bool,
    is_chunked: bool = False,
    at_chunk_boundary: bool = True,
) -> None:
    """Tell the client the upstream stopped responding.

    While the head is still held back the stall can become a real status code,
    which SDKs retry. Once it is committed the status code is fixed and the only
    honest ending for a stream is a terminal error event -- just dropping the
    connection is indistinguishable from a finished generation, which is the
    symptom this exists to remove.

    A chunked response carries the error event inside a final data chunk
    followed by the terminating ``0\\r\\n\\r\\n``: the relay forwards upstream
    bytes raw, so the client is mid-chunked-decode and bare SSE text would be
    read as a malformed chunk size line. And that chunk is only valid at a
    chunk boundary -- mid-chunk, nothing can be appended, so the response ends
    without the error event rather than with a corrupt one.
    """
    if stall_policy is None:
        logger.debug("[Proxy] Timeout waiting for response")
        return

    try:
        if not headers_sent:
            logger.error(
                "[Proxy] Upstream sent no response data in time, returning 504"
            )
            body = stall_policy.error_body
            await client_writer.write(
                b"HTTP/1.1 504 Gateway Timeout\r\n"
                b"Content-Type: application/json\r\n"
                b"Content-Length: " + str(len(body)).encode() + b"\r\n"
                b"Connection: close\r\n"
                b"\r\n" + body
            )
        elif is_event_stream:
            if is_chunked and not at_chunk_boundary:
                logger.error(
                    "[Proxy] Upstream stalled mid-chunk, closing without an "
                    "error event"
                )
                return
            logger.error(
                "[Proxy] Upstream stalled mid-stream, terminating the response "
                "with an error event"
            )
            payload = stall_policy.error_sse
            if is_chunked:
                payload = b"%x\r\n%s\r\n0\r\n\r\n" % (len(payload), payload)
            await client_writer.write(payload)
        else:
            # Nothing meaningful can be appended to a half-delivered body.
            logger.error("[Proxy] Upstream stalled mid-response, closing")
    except Exception as e:
        logger.debug(f"[Proxy] Failed to report stall to client: {e}")


async def _report_empty_response(
    client_writer: IOConnection, status_code: int, expect_body: bool = True
) -> None:
    """Send an error status when the tunnel closes before upstream headers arrive."""
    reason = "Service Unavailable" if status_code == 503 else "Bad Gateway"
    body = f"{reason}: Upstream closed before response".encode()
    head = (
        f"HTTP/1.1 {status_code} {reason}\r\n"
        f"Content-Type: text/plain\r\n"
        f"Content-Length: {len(body)}\r\n"
        f"Connection: close\r\n"
        f"\r\n"
    ).encode()
    await client_writer.write(head + body if expect_body else head)


async def _send_missing_connection_manager_error(
    client_connection: AsyncIOConnection, routed_by_header: bool
) -> None:
    if routed_by_header:
        await client_connection.send_error(
            503, "Service Unavailable: No connection manager available"
        )
    else:
        await client_connection.send_error(
            502, "Bad Gateway: No connection manager available"
        )


def _ensure_connection_close(head: bytes, status_code: int) -> bytes:
    """Advertise ``Connection: close`` on final HTTP/1.x responses relayed by
    the proxy so downstream connection pools do not reuse single-request sockets."""
    if status_code == 101 or (100 <= status_code < 200):
        return head
    if head[:7].upper() != b'HTTP/1.' or not head.endswith(b'\r\n\r\n'):
        return head
    lines = head[:-4].split(b'\r\n')
    status_line = lines[0]
    filtered = [
        line
        for line in lines[1:]
        if not line.lower().startswith((b'connection:', b'keep-alive:'))
    ]
    filtered.append(b'Connection: close')
    return b'\r\n'.join([status_line, *filtered]) + b'\r\n\r\n'


async def wait_for_complete_response(  # noqa: C901
    remote_reader: IOConnection,
    client_writer: IOConnection,
    stall_policy: Optional[StallPolicy] = None,
    expect_body: bool = True,
    empty_response_status: Optional[int] = None,
    close_connection: bool = False,
) -> None:
    """Wait for complete HTTP response from WebSocket tunnel and forward to client.

    For WebSocket tunnel responses, we forward the raw response data directly without
    header filtering, as the response comes from a trusted internal source and may use
    chunked transfer encoding that would be broken by header parsing/reconstruction.

    With a ``stall_policy`` the wait is segmented at the first body byte and the
    response head is held until that byte arrives, so a stall before it becomes a
    504 rather than a 200 that never produces data. Without one, the behavior is
    unchanged.

    """
    if client_writer is None:
        logger.debug("[Proxy] Client writer is None")
        return

    loop = asyncio.get_running_loop()
    deadline = loop.time() + stall_policy.total_timeout if stall_policy else None

    pending_data = b''
    # Response head, buffered rather than forwarded until the first body byte.
    head: Optional[bytes] = None
    headers_sent = False
    content_length: Optional[int] = None
    body_remaining: Optional[int] = None
    is_event_stream = False
    is_chunked = False
    chunk_tracker = _ChunkedBoundaryTracker()

    def read_timeout() -> Optional[float]:
        if stall_policy is None:
            return None
        if head is None or not is_event_stream:
            # Either waiting for the response head, or relaying a non-streaming
            # response: both only complete once generation does, so the absolute
            # ceiling is the only bound that can apply without killing a
            # legitimate long completion.
            budget = None
        elif not headers_sent:
            budget = stall_policy.ttft_timeout
        elif stall_policy.idle_timeout > 0:
            budget = stall_policy.idle_timeout
        else:
            # Disabled: the absolute ceiling is the only bound left.
            budget = None
        remaining = deadline - loop.time()
        if remaining <= 0:
            # A zero or negative budget must not be handed to the reader: some
            # readers treat it as "no timeout" and block indefinitely.
            raise asyncio.TimeoutError("Proxy total timeout exceeded")
        return remaining if budget is None else min(budget, remaining)

    try:
        while True:
            chunk = await _read_from_remote(remote_reader, read_timeout())
            if not chunk:
                logger.debug(
                    "[Proxy] Remote connection closed while waiting for response"
                )
                # Flush a head that never got a body, so a response consisting of
                # headers alone still reaches the client.
                if head is not None and not headers_sent:
                    await client_writer.write(head)
                    headers_sent = True
                elif (
                    head is None
                    and not headers_sent
                    and empty_response_status is not None
                ):
                    await _report_empty_response(
                        client_writer, empty_response_status, expect_body=expect_body
                    )
                    headers_sent = True
                break
            pending_data += chunk

            # Parse the head once it is complete, and hold it back.
            while head is None and b'\r\n\r\n' in pending_data:
                header_end = pending_data.find(b'\r\n\r\n') + 4
                candidate_head = pending_data[:header_end]
                pending_data = pending_data[header_end:]
                (
                    content_length,
                    is_event_stream,
                    status_code,
                    is_chunked,
                ) = _parse_response_head(candidate_head)
                if 100 <= status_code < 200 and status_code != 101:
                    # Interim 1xx responses (e.g. 100 Continue, 103 Early Hints)
                    # carry no body and precede the final response head. Forward
                    # immediately without committing headers_sent, then continue
                    # parsing the final response head.
                    await client_writer.write(candidate_head)
                    content_length = None
                    body_remaining = None
                    is_event_stream = False
                    is_chunked = False
                    continue

                head = (
                    _ensure_connection_close(candidate_head, status_code)
                    if close_connection
                    else candidate_head
                )
                body_remaining = content_length
                logger.trace(
                    f"[Proxy] Head parsed, content_length={content_length}, "
                    f"event_stream={is_event_stream}, status={status_code}"
                )
                if status_code == 101:
                    # Protocol-upgrade handshakes have no standard HTTP body;
                    # flush 101 immediately so the client can transmit upgraded
                    # frames, then continue relaying until the stream closes.
                    await client_writer.write(head)
                    headers_sent = True
                    continue
                # A response that carries no body would otherwise wait out the
                # first-byte budget and be misreported as a stall.
                if not expect_body or content_length == 0 or status_code in (204, 304):
                    await client_writer.write(head)
                    headers_sent = True
                    return

            if head is None or not pending_data:
                # Head incomplete, or complete with no body byte yet: keep it
                # buffered so a stall is still reportable as a status code.
                continue

            if not headers_sent:
                await client_writer.write(head)
                headers_sent = True
                logger.trace(
                    f"[Proxy] Headers sent, content_length={content_length}, "
                    f"body_remaining={body_remaining}"
                )

            if body_remaining is not None:
                to_write = min(len(pending_data), body_remaining)
                if to_write > 0:
                    await client_writer.write(pending_data[:to_write])
                    pending_data = pending_data[to_write:]
                    body_remaining -= to_write
                    logger.trace(
                        f"[Proxy] Forwarded {to_write} bytes, body_remaining={body_remaining}"
                    )
                if body_remaining <= 0:
                    return
            else:
                # No Content-Length: stream until source closes (chunked encoding)
                if is_chunked:
                    chunk_tracker.feed(pending_data)
                await client_writer.write(pending_data)
                pending_data = b''
                if chunk_tracker.finished:
                    # The terminating chunk arrived: the response is complete
                    # even though a keep-alive upstream keeps the connection
                    # open, and waiting further would read the next response.
                    return
    except (asyncio.TimeoutError, TimeoutError):
        await _report_stall(
            client_writer,
            stall_policy,
            headers_sent,
            is_event_stream,
            is_chunked,
            chunk_tracker.at_boundary,
        )
        return
    except Exception as e:
        logger.debug(f"[Proxy] Error waiting for complete response: {e}")
        return
    finally:
        await client_writer.close()


# ==================== Server Class ====================


class HTTPSProxyServer:
    """Async HTTP/HTTPS Proxy Server"""

    def __init__(
        self,
        host: str,
        port: int,
        connection_manager_getter: Optional[ConnectionManagerGetter] = None,
        authenticator: Optional[HeaderAuthenticator] = None,
        header_router: Optional[HeaderRouter] = None,
        stall_policy: Optional[StallPolicy] = None,
        connection_manager_resolver: Optional[ConnectionManagerResolver] = None,
        target_authorizer: Optional[TargetAuthorizer] = None,
        allow_connect: bool = True,
    ) -> None:
        self.host = host
        self.port = port
        self.server: Optional[asyncio.Server] = None
        self.connection_manager_getter = connection_manager_getter
        self.connection_manager_resolver = connection_manager_resolver
        self.authenticator = authenticator
        self.header_router = header_router
        self.target_authorizer = target_authorizer
        self.allow_connect = allow_connect
        self.stall_policy = stall_policy

    async def start(self) -> None:
        """Start the proxy server"""
        self.server = await asyncio.start_server(
            self._handle_client, self.host, self.port
        )
        logger.debug(f"[Proxy] Server started on {self.host}:{self.port}")

        async with self.server:
            await self.server.serve_forever()

    async def stop(self) -> None:
        """Stop the proxy server"""
        if self.server:
            self.server.close()
            await self.server.wait_closed()

    def _resolve_target_host_port(
        self,
        method: str,
        uri: str,
        resolved_target: Optional[Tuple[Optional[str], int]] = None,
    ) -> Optional[Tuple[str, int]]:
        """Extract the target ``(host, port)`` that will actually be dialed."""
        if method == "CONNECT":
            try:
                host, port = _split_authority(uri)
            except ValueError:
                return None
            resolved_port = 443 if port is None else port
            if resolved_port < 1 or resolved_port > 65535:
                return None
            return host, resolved_port

        if resolved_target is not None and resolved_target[0] is not None:
            return resolved_target[0], resolved_target[1]

        parsed = urlparse(uri)
        if not parsed.hostname:
            return None
        try:
            port = parsed.port
        except ValueError:
            return None
        resolved_port = (
            (80 if parsed.scheme == "http" else 443) if port is None else port
        )
        if resolved_port < 1 or resolved_port > 65535:
            return None
        return parsed.hostname, resolved_port

    def _resolve_connection_manager(
        self, target_ip: str
    ) -> Tuple[Optional[Any], Optional[BaseConnectionManager]]:
        """Resolve the tunnel client identifier and connection manager for ``target_ip``."""
        if self.connection_manager_resolver is not None:
            return self.connection_manager_resolver(target_ip)
        if self.connection_manager_getter is not None:
            return None, self.connection_manager_getter(target_ip)
        return None, None

    async def _authorize_target(
        self,
        client_connection: AsyncIOConnection,
        auth_context: Any,
        target: ProxyTarget,
    ) -> bool:
        """Run ``target_authorizer`` if configured; returns True when allowed."""
        if self.target_authorizer is None:
            return True
        allowed = await self.target_authorizer(auth_context, target)
        if allowed is False:
            await client_connection.send_error(403, "Forbidden")
            return False
        return True

    async def _handle_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        """Handle incoming client connection"""
        client_connection = AsyncIOConnection(reader=reader, writer=writer)
        client_addr = writer.get_extra_info('peername')

        try:
            request_line = await _read_line(reader)
            if not request_line:
                return

            parts = request_line.split()
            if len(parts) < 3:
                await client_connection.send_error(400, "Bad Request")
                return

            method, uri, _ = parts[0], parts[1], parts[2]

            headers = await _read_headers(reader)
            # The URI and arbitrary header values can contain credentials.
            logger.debug("[Proxy] Received request: %s from %s", method, client_addr)
            logger.trace("[Proxy] Header names: %s", list(headers))

            # Authenticate before any other processing. No method or path is
            # exempt: an exemption derived from the client-controlled URI
            # would let an unauthenticated caller reach any host behind a
            # registered tunnel.
            auth_context: Any = None
            if self.authenticator:
                auth_context = await self.authenticator(headers)
                if not auth_context:
                    await client_connection.send_error(401, "Unauthorized")
                    return

            if method == "CONNECT" and not self.allow_connect:
                await client_connection.send_error(
                    405, "Method Not Allowed: CONNECT is disabled"
                )
                return

            # Extract target address from request
            resolved_target = (
                await self.header_router(headers, method, uri)
                if self.header_router
                else None
            )
            routed_by_header = (
                resolved_target is not None and resolved_target[0] is not None
            )
            if method == "CONNECT" and routed_by_header:
                await client_connection.send_error(
                    400, "Model destinations require an HTTP request"
                )
                return

            target_host_port = self._resolve_target_host_port(
                method, uri, resolved_target
            )
            if target_host_port is None:
                await client_connection.send_error(
                    400, "Bad Request: No target address"
                )
                return
            target_ip, target_port = target_host_port

            # Resolve connection manager before authorizing so the authorizer
            # inspects the exact tunnel client that will carry the request,
            # while still running authorization before returning 502 so an
            # unauthorized caller cannot probe which IPs have active tunnels.
            target_client_id, connection_manager = self._resolve_connection_manager(
                target_ip
            )
            proxy_target = ProxyTarget(
                method=method,
                host=target_ip,
                port=target_port,
                client_id=target_client_id,
                routed_by_header=routed_by_header,
                has_tunnel=connection_manager is not None,
            )
            if not await self._authorize_target(
                client_connection, auth_context, proxy_target
            ):
                return

            if connection_manager is None:
                # failed to get connection manager, return error.
                logger.debug(
                    f"[Proxy] No connection manager available for target: {target_ip}"
                )
                await _send_missing_connection_manager_error(
                    client_connection, routed_by_header
                )
                return

            if method == "CONNECT":
                await _handle_connect(client_connection, uri, connection_manager)
            else:
                await _handle_http(
                    client_connection,
                    method,
                    uri,
                    headers,
                    connection_manager,
                    self.header_router,
                    self.stall_policy,
                    resolved_target,
                    target_host_port=(target_ip, target_port),
                )

        except HTTPException as exc:
            await client_connection.send_error(exc.status_code, str(exc.detail))
        except Exception as e:
            logger.debug(f"[Proxy] Error handling {client_addr}: {e}")
        finally:
            await client_connection.close()
