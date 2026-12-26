import asyncio
from contextlib import asynccontextmanager
import logging
import math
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

from gpustack import envs
from gpustack.api.auth import GATEWAY_ENTRY_TOKEN_HEADER
from gpustack.api.exceptions import ErrorResponse
from gpustack.api.responses import StreamInterrupted
from gpustack.gateway.client.networking_istio_io_v1alpha3_api import (
    RETRY_ELSEWHERE_HEADER,
)
from gpustack.observability.tracing import (
    set_http_status,
    worker_request_span,
)
from gpustack.schemas.config import ModelInstanceProxyModeEnum
from gpustack.schemas.workers import Worker
from gpustack.utils.engine_sleep import (
    REFUSAL_NONCE_HEADER,
    REQUEST_UNTOUCHED_HEADER,
)
from gpustack.utils.network import format_url_host, use_proxy_env_for_url

logger = logging.getLogger(__name__)

_TIMEOUT = 15
_HEALTHZ_ATTEMPT_TIMEOUT = 5
_LOG_READ_IDLE_TIMEOUT = 120
_DEFAULT_LOG_STREAM_IDLE_TIMEOUT = 1800


# For whoever may send a request again, which is not the client.
GATE_HEADERS = frozenset(
    {
        REQUEST_UNTOUCHED_HEADER.lower(),
        REFUSAL_NONCE_HEADER.lower(),
        RETRY_ELSEWHERE_HEADER,
    }
)


def filter_headers(headers, *, internal_inference: bool = False):
    """What a Worker may see of the headers of an inference request."""
    excluded = {
        "content-length",
        "host",
        "content-type",
        "transfer-encoding",
        "authorization",
        "x-api-key",
        "cookie",
        "x-gpustack-gateway-hop",
        GATEWAY_ENTRY_TOKEN_HEADER.lower(),
        *GATE_HEADERS,
    }
    if not internal_inference:
        # The Worker leg gets its trace context from the platform.
        excluded.update(("traceparent", "tracestate", "x-gpustack-request-id"))
    return {key: value for key, value in headers.items() if key.lower() not in excluded}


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


def _build_url(worker: Worker, path: str) -> str:
    """Build URL for a worker request."""
    hostname = (
        worker.advertise_address
        if worker.advertise_address and not worker.get_proxy_address()
        else worker.ip
    )
    return f"http://{format_url_host(hostname)}:{worker.port}/{path.lstrip('/')}"


def _convert_params(params: Optional[Dict]) -> Optional[Dict]:
    """Convert bool params to str for aiohttp compatibility."""
    if params:
        return {
            k: str(v).lower() if isinstance(v, bool) else v for k, v in params.items()
        }
    return params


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
    url = _build_url(worker, path)
    params = _convert_params(params)

    proxy_address = worker.get_proxy_address()
    use_env_proxy = use_proxy_env_for_url(url)
    client = (
        proxy_client if use_env_proxy and proxy_address is None else no_proxy_client
    )

    if client is None:
        raise ValueError(
            f"No http client available: proxy_client={proxy_client}, no_proxy_client={no_proxy_client}"
        )

    req_headers = {"Authorization": f"Bearer {worker.token}"}
    if headers:
        req_headers.update(headers)

    if timeout is None:
        timeout = aiohttp.ClientTimeout(total=_TIMEOUT, sock_connect=5)
    with worker_request_span(
        req_headers, method, worker.id, proxy_address is not None
    ) as span:
        resp = None
        try:
            resp = await client.request(
                method=method,
                url=url,
                params=params,
                data=data,
                headers=req_headers,
                timeout=timeout,
                proxy=proxy_address,
            )
            set_http_status(span, resp.status, client=True)
            if resp.status >= 400 and raise_on_error:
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


def _process_stream_line(line_bytes: bytes) -> str:
    """Process a line of bytes to ensure it is properly formatted for streaming."""
    line = line_bytes.decode("utf-8").strip()
    return line + "\n\n" if line else ""


async def _stream_response_chunks(
    resp: aiohttp.ClientResponse,
) -> AsyncGenerator[str, None]:
    """Stream the response content in chunks, processing each line for SSE format."""
    chunk_size = 4096  # 4KB
    chunk_buffer = b""
    async for data in resp.content.iter_chunked(chunk_size):
        lines = (chunk_buffer + data).split(b'\n')
        chunk_buffer = lines.pop(-1)

        for line_bytes in lines:
            if line_bytes:
                yield _process_stream_line(line_bytes)

    if chunk_buffer:
        yield _process_stream_line(chunk_buffer)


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
            If False (default), format each line as SSE (use for OpenAI-compatible streams).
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

            chunks = resp.content.iter_any() if raw else _stream_response_chunks(resp)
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
