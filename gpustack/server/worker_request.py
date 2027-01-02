import asyncio
from contextlib import asynccontextmanager
import logging
import math
import os
import time
from typing import (
    AsyncGenerator,
    AsyncIterator,
    Callable,
    Dict,
    Literal,
    Optional,
    Tuple,
    Union,
)

import aiohttp
from aiohttp.http_exceptions import ContentLengthError, TransferEncodingError
from fastapi import status
from yarl import URL

from gpustack import envs
from gpustack.api.exceptions import ErrorResponse
from gpustack.api.responses import StreamInterrupted
from gpustack.gateway.utils import router_header_key
from gpustack.gateway.client.networking_istio_io_v1alpha3_api import (
    RETRY_ELSEWHERE_HEADER,
)
from gpustack.observability.tracing import (
    set_http_status,
    worker_request_span,
)
from gpustack.schemas.config import ModelInstanceProxyModeEnum
from gpustack.schemas.workers import Worker
from gpustack.utils.http_headers import filter_proxy_request_headers
from gpustack.utils.network import format_url_host, use_proxy_env_for_url
from gpustack.utils.url_security import (
    URLSecurityError,
    allow_proxy_target,
    async_resolve_host_addresses,
    uses_safe_worker_resolver,
    validate_host_address,
    validate_port,
)

logger = logging.getLogger(__name__)

_TIMEOUT = 15
_HEALTHZ_ATTEMPT_TIMEOUT = 5
_LOG_READ_IDLE_TIMEOUT = 120
_DEFAULT_LOG_STREAM_IDLE_TIMEOUT = 1800

# Only these X-GPUStack-* internal headers are legitimately sent from the
# server to a worker host; all other X-GPUStack-* headers are stripped.
_ALLOWED_WORKER_INTERNAL_HEADERS = (router_header_key, "x-gpustack-request-id")


# For whoever may send a request again, which is not the client.
GATE_HEADERS = frozenset({RETRY_ELSEWHERE_HEADER.lower()})


def filter_headers(headers, *, internal_inference: bool = False):
    """What a Worker may see of the headers of an inference request."""
    excluded = ["content-length", "host", "content-type", *GATE_HEADERS]
    allowed_internal = ("x-gpustack-request-id",) if internal_inference else None
    if not internal_inference:
        excluded.extend(("traceparent", "tracestate"))
    return filter_proxy_request_headers(
        headers,
        extra_excluded=excluded,
        strip_internal_prefix=True,
        allowed_internal_headers=allowed_internal,
    )


def _format_exception(exc: Exception) -> str:
    message = str(exc)
    return f"{type(exc).__name__}: {message}" if message else type(exc).__name__


def log_stream_idle_timeout_seconds() -> int:
    """Idle read bound in seconds for a live log stream with no total deadline."""
    return (
        envs.PROXY_TIMEOUT
        if envs.PROXY_TIMEOUT > 0
        else _DEFAULT_LOG_STREAM_IDLE_TIMEOUT
    )


def build_log_stream_timeout(
    follow: bool, timeout_seconds: Optional[int] = None
) -> aiohttp.ClientTimeout:
    """Build the worker-request timeout for a log endpoint.

    Non-follow reads transfer a finite snapshot (possibly gigabytes over a slow
    link), so they avoid a total deadline and bound only connect and read
    stalls.

    Follow reads with a positive ``timeout_seconds`` enforce that total
    deadline. When ``timeout_seconds`` is ``0`` or omitted, a ``sock_read``
    idle bound still reaps hung or silently partitioned workers instead of
    holding the upstream connection indefinitely.
    """
    if not follow:
        return aiohttp.ClientTimeout(
            total=None,
            sock_connect=5,
            sock_read=_LOG_READ_IDLE_TIMEOUT,
        )
    if timeout_seconds and timeout_seconds > 0:
        return aiohttp.ClientTimeout(total=timeout_seconds, sock_connect=5)
    return aiohttp.ClientTimeout(
        total=None,
        sock_connect=5,
        sock_read=log_stream_idle_timeout_seconds(),
    )


def format_log_stream_exception(
    e: Exception, timeout: Optional[aiohttp.ClientTimeout]
) -> Tuple[str, int]:
    """Format a safe client-facing error message for a failed log stream."""
    if not isinstance(e, TimeoutError):
        msg = f"Unable to read logs: {type(e).__name__}"
    else:
        duration = ""
        if timeout is not None:
            if timeout.total is not None:
                duration = f" ({timeout.total} seconds)"
            elif timeout.sock_read is not None:
                duration = f" (idle for {timeout.sock_read} seconds)"
        msg = f"Log stream timed out{duration}. Please reopen the log page."
    return f"\x1b[999;1H{msg}\n", status.HTTP_500_INTERNAL_SERVER_ERROR


class WorkerTunnelDisconnected(aiohttp.ClientConnectionError):
    """A tunnel-mode worker whose tunnel is not connected right now."""


def raise_for_log_tunnel_disconnect(
    worker: Worker, resp: aiohttp.ClientResponse
) -> None:
    """Recognize the tunnel proxy's plain 502 without masking Worker JSON errors."""
    if (
        resp.status == status.HTTP_502_BAD_GATEWAY
        and worker.get_proxy_address()
        and resp.content_type == "text/plain"
    ):
        raise WorkerTunnelDisconnected("Worker tunnel request failed")


def classify_log_connection_error(exc: Exception) -> Optional[ErrorResponse]:
    """Map worker transport failures to safe model log errors before streaming."""
    # aiohttp's connect and read timeouts are also ClientConnectionError.
    if isinstance(exc, TimeoutError):
        return ErrorResponse(
            code=status.HTTP_504_GATEWAY_TIMEOUT,
            reason="GatewayTimeout",
            message="The worker timed out while serving logs. Please retry.",
            details={"code": "worker_timeout"},
        )
    # A disconnect after the worker sent headers can surface as an incomplete
    # body. Other payload failures (such as decompression) are not disconnects.
    if isinstance(exc, (aiohttp.ClientConnectionError, ConnectionError)) or (
        isinstance(exc, aiohttp.ClientPayloadError)
        and isinstance(exc.__cause__, (ContentLengthError, TransferEncodingError))
    ):
        return ErrorResponse(
            code=status.HTTP_502_BAD_GATEWAY,
            reason="BadGateway",
            message="Unable to reach the worker to read logs. Please retry.",
            details={"code": "worker_unreachable"},
        )
    return None


def _ensure_dialable(worker: Worker) -> None:
    """Refuse a request a tunnel-mode worker cannot receive.

    A tunnel-mode worker is reached only through its tunnel; it sits where the
    server cannot route to it. Without a connected tunnel, dialing its address
    directly does not fail fast -- the connection attempt hangs until the TCP
    stack gives up, minutes later -- so the request fails here instead.
    """
    if (
        getattr(worker, "proxy_mode", None) == ModelInstanceProxyModeEnum.TUNNEL
        and not worker.get_proxy_address()
    ):
        raise WorkerTunnelDisconnected(
            f"Worker {worker.id} is in tunnel mode and its tunnel is not connected"
        )


async def is_worker_reachable(
    worker: Worker,
    proxy_client: Optional[aiohttp.ClientSession] = None,
    no_proxy_client: Optional[aiohttp.ClientSession] = None,
    timeout_in_second: int = 10,
    retry_interval_in_second: int = 3,
) -> bool:
    """
    Check if a worker is reachable via a lightweight health check.

    Args:
        worker: Target worker.
        proxy_client: HTTP client with proxy.
        no_proxy_client: HTTP client without proxy.
        timeout_in_second: Timeout in seconds. Defaults to 10.
        retry_interval_in_second: Retry interval in seconds. Defaults to 3.

    Returns:
        True if worker responds with status < 500, False otherwise.
    """
    end_time = time.monotonic() + timeout_in_second
    while True:
        remaining = end_time - time.monotonic()
        if remaining <= 0:
            return False
        attempt_timeout = min(_HEALTHZ_ATTEMPT_TIMEOUT, remaining)
        try:
            async with _request_to_worker(
                worker=worker,
                method="GET",
                path="healthz",
                proxy_client=proxy_client,
                no_proxy_client=no_proxy_client,
                # Disable aiohttp's 5s whole-second ceiling rounding so an
                # attempt at _HEALTHZ_ATTEMPT_TIMEOUT cannot overshoot the
                # total reachability deadline.
                timeout=aiohttp.ClientTimeout(
                    total=attempt_timeout,
                    ceil_threshold=float("inf"),
                ),
                raise_on_error=False,
            ) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            pass
        retry_delay = max(retry_interval_in_second, 0)
        if end_time - time.monotonic() <= retry_delay:
            return False
        await asyncio.sleep(retry_delay)


def is_event_stream(content_type: Optional[str]) -> bool:
    """Whether a streamed response is SSE.

    A response without a content type counts as SSE. Anything else, such as the
    PCM audio of a streamed speech request, has no line structure to rely on.
    """
    return not content_type or "text/event-stream" in content_type.lower()


def _resolve_worker_target(worker: Worker) -> Tuple[str, int]:
    """Resolve and validate the host and port used to dial a worker."""
    hostname = (
        worker.advertise_address
        if worker.advertise_address and not worker.get_proxy_address()
        else worker.ip
    )
    validate_host_address(
        hostname,
        field_name="worker address",
        block_metadata=True,
        block_private=False,
        block_loopback=True,
        block_unspecified=True,
        block_multicast=True,
    )
    validate_port(worker.port, field_name="worker port")
    return hostname, worker.port


def _build_url(worker: Worker, path: str) -> str:
    """Build URL for a worker request."""
    hostname, port = _resolve_worker_target(worker)
    return f"http://{format_url_host(hostname)}:{port}/{path.lstrip('/')}"


def _convert_params(params: Optional[Dict]) -> Optional[Dict]:
    """Convert bool params to str for aiohttp compatibility."""
    if params:
        return {
            k: str(v).lower() if isinstance(v, bool) else v for k, v in params.items()
        }
    return params


def _state_attr(app_state: object, name: str):
    """Read an explicitly configured attribute without triggering MagicMock auto-creation."""
    state_dict = (
        app_state.__dict__.get("_state") if hasattr(app_state, "__dict__") else None
    )
    if isinstance(state_dict, dict) and name in state_dict:
        return state_dict[name]
    if hasattr(app_state, "__dict__"):
        if name in app_state.__dict__:
            return app_state.__dict__[name]
        mock_children = app_state.__dict__.get("_mock_children")
        if isinstance(mock_children, dict) and name in mock_children:
            return mock_children[name]
    return None


def get_worker_http_clients(
    app_state: object,
) -> Tuple[Optional[aiohttp.ClientSession], Optional[aiohttp.ClientSession]]:
    """Return the dedicated worker HTTP sessions, falling back to shared sessions."""
    proxy_client = _state_attr(app_state, "worker_http_client") or _state_attr(
        app_state, "http_client"
    )
    no_proxy_client = _state_attr(
        app_state, "worker_http_client_no_proxy"
    ) or _state_attr(app_state, "http_client_no_proxy")
    return proxy_client, no_proxy_client


def _dns_check_timeout(timeout: Optional[aiohttp.ClientTimeout]) -> Optional[float]:
    if timeout is None:
        return None
    candidates = [
        value
        for value in (timeout.sock_connect, timeout.connect, timeout.total)
        if value is not None and value > 0
    ]
    return min(candidates) if candidates else None


async def _check_direct_worker_host(
    hostname: str,
    timeout: Optional[aiohttp.ClientTimeout],
) -> Tuple[str, ...]:
    """Validate direct worker DNS resolution within the request timeout budget.

    Translates resolution and policy errors to ``aiohttp.ClientConnectionError``
    so callers preserve standard 502/503 transport error classification.
    """
    coro = async_resolve_host_addresses(
        hostname,
        block_metadata=True,
        block_private=False,
        block_loopback=True,
        block_unspecified=True,
        block_multicast=True,
        fail_closed_on_dns_error=True,
    )
    budget = _dns_check_timeout(timeout)
    try:
        if budget is not None:
            return await asyncio.wait_for(coro, timeout=budget)
        return await coro
    except URLSecurityError as exc:
        raise aiohttp.ClientConnectionError(str(exc)) from exc


def _remaining_timeout(
    timeout: aiohttp.ClientTimeout,
    elapsed: float,
) -> aiohttp.ClientTimeout:
    """Subtract pre-request elapsed time while preserving disabled (None/0) timeouts."""
    if elapsed <= 0:
        return timeout
    remaining_total = timeout.total
    if remaining_total is not None and remaining_total > 0:
        remaining_total = remaining_total - elapsed
        if remaining_total <= 0:
            raise TimeoutError("Worker request timed out before connecting")
    remaining_connect = timeout.connect
    if remaining_connect is not None and remaining_connect > 0:
        remaining_connect = remaining_connect - elapsed
        if remaining_connect <= 0:
            raise TimeoutError("Worker request timed out before connecting")
    remaining_sock_connect = timeout.sock_connect
    if (
        remaining_sock_connect is not None
        and remaining_sock_connect > 0
        and remaining_total is not None
        and remaining_total > 0
    ):
        remaining_sock_connect = min(remaining_sock_connect, remaining_total)
    return aiohttp.ClientTimeout(
        total=remaining_total,
        connect=remaining_connect,
        sock_connect=remaining_sock_connect,
        sock_read=timeout.sock_read,
        ceil_threshold=timeout.ceil_threshold,
    )


_PROXY_ENV_KEYS = (
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
)

_DEFAULT_GET_ENV_PROXY = aiohttp.helpers.get_env_proxy_for_url


def _has_proxy_env_vars() -> bool:
    return any(os.environ.get(key) for key in _PROXY_ENV_KEYS)


def _resolve_env_proxy(
    url: str,
) -> Tuple[Optional[str], Optional[aiohttp.BasicAuth]]:
    try:
        proxy_url, proxy_auth = aiohttp.helpers.get_env_proxy_for_url(URL(url))
    except LookupError:
        return None, None
    return str(proxy_url), proxy_auth


async def _resolve_env_proxy_async(
    url: str,
    timeout: aiohttp.ClientTimeout,
) -> Tuple[Optional[str], Optional[aiohttp.BasicAuth]]:
    """Resolve environment proxy config off the event loop within the timeout budget."""
    if (
        aiohttp.helpers.get_env_proxy_for_url is _DEFAULT_GET_ENV_PROXY
        and not _has_proxy_env_vars()
    ):
        return None, None
    coro = asyncio.to_thread(_resolve_env_proxy, url)
    budget = _dns_check_timeout(timeout)
    if budget is not None:
        return await asyncio.wait_for(coro, timeout=budget)
    return await coro


async def _prepare_direct_worker_request(
    *,
    client: aiohttp.ClientSession,
    no_proxy_client: Optional[aiohttp.ClientSession],
    hostname: str,
    port: int,
    path: str,
    url: str,
    use_env_proxy: bool,
    req_headers: Dict[str, str],
    timeout: aiohttp.ClientTimeout,
) -> Tuple[
    aiohttp.ClientSession,
    str,
    Optional[str],
    Optional[aiohttp.BasicAuth],
    aiohttp.ClientTimeout,
]:
    """Resolve optional env proxy and direct DNS checks within one shared deadline."""
    env_proxy: Optional[str] = None
    env_proxy_auth: Optional[aiohttp.BasicAuth] = None
    request_client = client
    request_url = url
    request_proxy: Optional[str] = None
    effective_timeout = timeout

    if use_env_proxy and getattr(client, "trust_env", False):
        started = time.monotonic()
        env_proxy, env_proxy_auth = await _resolve_env_proxy_async(
            url, effective_timeout
        )
        effective_timeout = _remaining_timeout(
            effective_timeout, time.monotonic() - started
        )
        if env_proxy is None and no_proxy_client is not None:
            request_client = no_proxy_client

    if env_proxy is not None or not uses_safe_worker_resolver(request_client):
        started = time.monotonic()
        resolved_ips = await _check_direct_worker_host(hostname, effective_timeout)
        effective_timeout = _remaining_timeout(
            effective_timeout, time.monotonic() - started
        )
        if env_proxy is not None and resolved_ips:
            pinned_ip = resolved_ips[0]
            if pinned_ip != hostname:
                request_url = (
                    f"http://{format_url_host(pinned_ip)}:{port}/{path.lstrip('/')}"
                )
                if not any(k.lower() == "host" for k in req_headers):
                    req_headers["Host"] = f"{format_url_host(hostname)}:{port}"
            request_proxy = env_proxy

    return (
        request_client,
        request_url,
        request_proxy,
        env_proxy_auth,
        effective_timeout,
    )


@asynccontextmanager
async def _request_to_worker(
    worker: Worker,
    method: Literal["GET", "POST", "PUT", "DELETE", "PATCH", "HEAD", "OPTIONS"],
    path: str,
    proxy_client: Optional[aiohttp.ClientSession] = None,
    no_proxy_client: Optional[aiohttp.ClientSession] = None,
    params: Optional[Dict] = None,
    data: Optional[Union[bytes, AsyncIterator[bytes], aiohttp.FormData]] = None,
    headers: Optional[Dict[str, str]] = None,
    timeout: Optional[aiohttp.ClientTimeout] = None,
    raise_on_error: bool = True,
):
    """
    Async context manager for worker requests. Yields resp and auto-closes on exit.

    Raises:
        aiohttp.ClientError: If raise_on_error=True and response is non-2xx.
    """
    _ensure_dialable(worker)
    try:
        hostname, port = _resolve_worker_target(worker)
    except URLSecurityError as exc:
        raise aiohttp.ClientConnectionError(str(exc)) from exc
    url = f"http://{format_url_host(hostname)}:{port}/{path.lstrip('/')}"
    params = _convert_params(params)

    proxy_address = worker.get_proxy_address()
    use_env_proxy = use_proxy_env_for_url(url)
    client = (
        proxy_client if use_env_proxy and proxy_address is None else no_proxy_client
    )

    if client is None:
        raise ValueError(
            "No http client available: "
            f"proxy_client={proxy_client}, no_proxy_client={no_proxy_client}"
        )

    req_headers: Dict[str, str] = (
        filter_proxy_request_headers(
            headers,
            strip_internal_prefix=True,
            allowed_internal_headers=_ALLOWED_WORKER_INTERNAL_HEADERS,
        )
        if headers
        else {}
    )
    req_headers["Authorization"] = f"Bearer {worker.token}"

    if timeout is None:
        timeout = aiohttp.ClientTimeout(total=_TIMEOUT, sock_connect=5)

    request_url = url
    request_proxy = proxy_address
    env_proxy_auth: Optional[aiohttp.BasicAuth] = None
    effective_timeout = timeout
    if proxy_address is None:
        (
            client,
            request_url,
            request_proxy,
            env_proxy_auth,
            effective_timeout,
        ) = await _prepare_direct_worker_request(
            client=client,
            no_proxy_client=no_proxy_client,
            hostname=hostname,
            port=port,
            path=path,
            url=url,
            use_env_proxy=use_env_proxy,
            req_headers=req_headers,
            timeout=timeout,
        )

    allowed_proxy = proxy_address or request_proxy
    request_kwargs = {
        "method": method,
        "url": request_url,
        "params": params,
        "data": data,
        "headers": req_headers,
        "timeout": effective_timeout,
        "proxy": request_proxy,
        "allow_redirects": False,
    }
    if request_proxy is not None and env_proxy_auth is not None:
        request_kwargs["proxy_auth"] = env_proxy_auth

    with worker_request_span(
        req_headers, method, worker.id, proxy_address is not None
    ) as span:
        resp = None
        try:
            with allow_proxy_target(allowed_proxy):
                resp = await client.request(**request_kwargs)
            set_http_status(span, resp.status, client=True)
            if not (200 <= resp.status < 300) and raise_on_error:
                error_text = await resp.text()
                raise aiohttp.ClientError(
                    f"Worker request failed: {worker.id} {method} {url} "
                    f"status={resp.status}, error={error_text}"
                )
            yield resp
        except aiohttp.ClientError:
            raise
        except Exception as e:
            logger.error(
                f"Worker request failed: {worker.id} {method} {url}: "
                f"{_format_exception(e)}"
            )
            raise
        finally:
            if resp is not None:
                resp.close()


async def request_to_worker(
    worker: Worker,
    method: Literal["GET", "POST", "PUT", "DELETE", "PATCH", "HEAD", "OPTIONS"],
    path: str,
    proxy_client: Optional[aiohttp.ClientSession] = None,
    no_proxy_client: Optional[aiohttp.ClientSession] = None,
    params: Optional[Dict] = None,
    data: Optional[Union[bytes, AsyncIterator[bytes], aiohttp.FormData]] = None,
    headers: Optional[Dict[str, str]] = None,
    timeout: Optional[aiohttp.ClientTimeout] = None,
    raise_on_error: bool = True,
) -> Tuple[aiohttp.ClientResponse, Optional[bytes]]:
    """
    Send a request to a worker.

    Returns:
        Tuple of (response, body_bytes). Body is None if no content.

    Raises:
        aiohttp.ClientError: If raise_on_error=True and response is non-2xx, or on other errors.
    """
    async with _request_to_worker(
        worker=worker,
        method=method,
        path=path,
        proxy_client=proxy_client,
        no_proxy_client=no_proxy_client,
        params=params,
        data=data,
        headers=headers,
        timeout=timeout,
        raise_on_error=raise_on_error,
    ) as resp:
        body = await resp.read()
        return resp, body if body else None


# SSE fields that describe the event whose ``data:`` line follows. A blank line
# ends an event, so terminating one of these on its own would dispatch an event
# without data and drop its name from the data that comes next. A comment line
# (``:``) can sit between them and the data, so it gets the same treatment.
_SSE_EVENT_PREFIX_FIELDS = ("event:", "id:", "retry:", ":")


def _process_stream_line(line_bytes: bytes) -> str:
    """Process a line of bytes to ensure it is properly formatted for streaming."""
    line = line_bytes.decode("utf-8").strip()
    if not line:
        return ""
    if line.startswith(_SSE_EVENT_PREFIX_FIELDS):
        return line + "\n"
    return line + "\n\n"


async def _stream_response_chunks(
    resp: aiohttp.ClientResponse,
) -> AsyncGenerator[str, None]:
    """Stream the response content in chunks, processing each line for SSE format."""
    chunk_size = 4096  # 4KB
    pending = bytearray()
    async for data in resp.content.iter_chunked(chunk_size):
        # Split only the new bytes so long SSE lines are not rescanned per chunk.
        lines = data.split(b'\n')
        tail = lines.pop()
        if lines and pending:
            pending.extend(lines[0])
            lines[0] = bytes(pending)
            pending.clear()
        pending.extend(tail)
        for line_bytes in lines:
            if line_bytes:
                yield _process_stream_line(line_bytes)

    if pending:
        line_bytes = bytes(pending)
        pending.clear()
        yield _process_stream_line(line_bytes)


async def stream_to_worker(
    worker: Worker,
    method: Literal["GET", "POST", "PUT", "DELETE", "PATCH", "HEAD", "OPTIONS"],
    path: str,
    proxy_client: Optional[aiohttp.ClientSession] = None,
    no_proxy_client: Optional[aiohttp.ClientSession] = None,
    params: Optional[Dict] = None,
    data: Optional[Union[bytes, AsyncIterator[bytes], aiohttp.FormData]] = None,
    headers: Optional[Dict[str, str]] = None,
    timeout: Optional[aiohttp.ClientTimeout] = None,
    on_exception: Optional[
        Callable[[Exception, aiohttp.ClientTimeout], Tuple[str, int]]
    ] = None,
    raw: bool = False,
    *,
    classify_log_connection_errors: bool = False,
) -> AsyncGenerator[Tuple[Union[bytes, str], dict, int], None]:
    """
    Stream a request to a worker and yield response chunks.

    Yields tuples of (chunk, headers, status).

    Automatically handles:
    - URL construction (advertise_address or ip + port)
    - Proxy selection (based on use_proxy_env_for_url)
    - Authorization header

    Args:
        worker: Target worker
        method: HTTP method
        path: API path
        proxy_client: HTTP client with proxy
        no_proxy_client: HTTP client without proxy
        params: Query parameters
        data: Bytes, async iterator of bytes, or FormData
        headers: Additional headers
        timeout: Request timeout
        on_exception: Optional callback(exception, timeout) -> (error_msg, status_code).
            Called when an exception occurs during streaming. If not provided,
            the exception is raised.
        raw: If True, yield raw bytes without SSE line formatting (use for log streams).
            If False (default), format each line of an SSE response and yield any
            other response as raw bytes (use for OpenAI-compatible streams).
        classify_log_connection_errors: Return model log connection failures as JSON
            before the first chunk and interrupt the response on a later disconnect.
            A configured follow deadline still ends with the normal timeout hint.
    """
    follow_deadline = None
    if (
        classify_log_connection_errors
        and params
        and params.get("follow") is True
        and timeout is not None
        and timeout.total is not None
        and timeout.total > 0
    ):
        # Match aiohttp's total timer, including whole-second rounding.
        follow_deadline = asyncio.get_running_loop().time() + timeout.total
        if timeout.total >= timeout.ceil_threshold:
            follow_deadline = math.ceil(follow_deadline)
    produced = False
    try:
        async with _request_to_worker(
            worker=worker,
            method=method,
            path=path,
            proxy_client=proxy_client,
            no_proxy_client=no_proxy_client,
            params=params,
            data=data,
            headers=headers,
            timeout=timeout,
            raise_on_error=False,
        ) as resp:
            if resp.status >= 400:
                if classify_log_connection_errors:
                    raise_for_log_tunnel_disconnect(worker, resp)
                body = await resp.read()
                produced = True
                yield body, dict(resp.headers), resp.status
                return

            chunks = (
                resp.content.iter_any()
                if raw or not is_event_stream(resp.headers.get("content-type"))
                else _stream_response_chunks(resp)
            )
            async for chunk in chunks:
                produced = True
                yield chunk, dict(resp.headers), resp.status
            if raw and not produced:
                # An empty log is valid. An empty SSE stream still reaches
                # StreamingResponseWithStatusCode as a 503.
                produced = True
                yield b"", dict(resp.headers), resp.status
    except Exception as e:
        logger.error(
            f"Worker stream failed: {worker.id} {method} {path}: "
            f"{_format_exception(e)}",
            exc_info=True,
        )
        if classify_log_connection_errors and not produced:
            error = classify_log_connection_error(e)
            if error is not None:
                yield (
                    error.model_dump_json(),
                    {"content-type": "application/json"},
                    error.code,
                )
                return
        elif classify_log_connection_errors and isinstance(
            e,
            (
                aiohttp.ClientConnectionError,
                aiohttp.ClientPayloadError,
                ConnectionError,
                TimeoutError,
            ),
        ):
            # aiohttp's total timer raises a bare TimeoutError. Socket timeouts
            # are subclasses and still indicate an incomplete response.
            expired = (
                follow_deadline is not None
                and type(e) is TimeoutError
                and not e.args
                and asyncio.get_running_loop().time() >= follow_deadline
            )
            if not expired:
                raise StreamInterrupted("Worker log stream interrupted") from e
        if on_exception is not None:
            error_msg, status_code = on_exception(e, timeout)
            yield error_msg, {}, status_code
        else:
            raise
