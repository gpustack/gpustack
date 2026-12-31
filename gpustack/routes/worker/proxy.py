import asyncio
import logging
import aiohttp
from typing import (
    Any,
    AsyncIterator,
    Callable,
    Coroutine,
    List,
    Optional,
    Tuple,
    TypeVar,
)
from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import Response, StreamingResponse, JSONResponse
from starlette.datastructures import Headers
from starlette.types import ASGIApp, Receive, Scope, Send

from gpustack.api.auth import api_key_header_auth, bearer_auth, worker_proxy_auth
from gpustack.api.exceptions import (
    GatewayTimeoutException,
    ServiceUnavailableException,
    NotFoundException,
    UnauthorizedException,
    ErrorResponse,
    http_exception_factory,
)
from gpustack import envs
from gpustack.observability.tracing import (
    PUBLIC_INFERENCE_PATHS,
    current_inference_span,
    inject_trace_context,
    set_span_error,
    trace_inference_http,
    trace_log_fields,
)
from gpustack.utils.engine_endpoints import (
    is_engine_private_path,
    is_public_engine_path,
)
from gpustack.utils.engine_sleep import is_engine_sleep_management_path
from gpustack.utils.asgi import get_route_path
from gpustack.utils.http_headers import filter_proxy_request_headers
from gpustack.utils.network import format_url_host, use_proxy_env_for_url
from gpustack.utils.stall import stall_error_sse
from gpustack.gateway.utils import router_header_key, unavailable_instance_status
from gpustack.utils.model_instance_workers import parse_model_instance_target

router = APIRouter(dependencies=[Depends(worker_proxy_auth)])

logger = logging.getLogger(__name__)

T = TypeVar("T")

# Whoever holds requests for a deployment knows the reason, and asks again.
EngineAsleepException = http_exception_factory(
    503, "TryAgainLater", "The model is asleep or about to wake. Try again shortly."
)
_ASLEEP_RETRY_AFTER_SECONDS = 1

# Strip hop-by-hop and server-regenerated headers before forwarding the upstream
# response; otherwise the ASGI server appends its own Server/Date/Content-Length
# and clients (e.g. aiohttp) reject the response with "Duplicate 'Server' header".
# Content-Encoding is dropped because the aiohttp ClientSession auto-decompresses
# the body, so the bytes we stream out are already decoded.
_EXCLUDED_RESPONSE_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "server",
        "date",
        "content-length",
        "content-encoding",
    }
)


_EVENT_STREAM_CONTENT_TYPE = "text/event-stream"


def _is_event_stream(content_type: Optional[str]) -> bool:
    return _EVENT_STREAM_CONTENT_TYPE in (content_type or "").lower()


class WorkerProxyTracingMiddleware:
    """Trace authenticated inference through the Worker response relay."""

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] != "http"
            or scope["method"] != "POST"
            or scope["path"].removeprefix("/proxy") not in PUBLIC_INFERENCE_PATHS
        ):
            await self.app(scope, receive, send)
            return
        tracer = getattr(scope["app"].state, "inference_tracer", None)
        state = scope.get("state", {})
        endpoint = state.get("model_instance_endpoint")
        if tracer is None or endpoint is None:
            await self.app(scope, receive, send)
            return
        request = Request(scope, receive)
        try:
            await worker_proxy_auth(
                request,
                bearer_token=await bearer_auth(request),
                x_api_key=await api_key_header_auth(request),
            )
        except UnauthorizedException:
            # Let the router return its authentication error without a span.
            await self.app(scope, receive, send)
            return
        await trace_inference_http(
            self.app,
            scope,
            receive,
            send,
            tracer,
            "POST inference proxy",
            {
                "http.request.method": "POST",
                "gpustack.model_id": endpoint.model_id,
                "gpustack.model_instance_id": endpoint.instance_id,
            },
        )


async def _read_first_chunk(
    body_iter: AsyncIterator[bytes], timeout: Optional[float]
) -> Optional[bytes]:
    """Wait for the first body chunk, or None when the body is empty.

    ``timeout`` is None for a non-streaming response: it is only sent once
    generation has finished, so its first chunk *is* the end of generation and
    a tight budget here would kill a legitimate long completion. The absolute
    ceiling (``PROXY_TIMEOUT``) still applies via the aiohttp client timeout.

    An empty body (204/304, HEAD, ``content-length: 0``) reaches EOF right
    away, so it never waits out the budget.
    """
    try:
        if timeout is None:
            return await body_iter.__anext__()
        return await asyncio.wait_for(body_iter.__anext__(), timeout)
    except StopAsyncIteration:
        return None


async def _stream_body(
    body_iter: AsyncIterator[bytes],
    first_chunk: Optional[bytes],
    idle_timeout: Optional[float],
    *,
    log_context: Optional[dict] = None,
) -> AsyncIterator[bytes]:
    """Stream the response body, bounding the gap between chunks.

    ``idle_timeout`` is only set for a streaming response, where a gap of tens
    of seconds means the upstream is wedged: a healthy engine emits tokens
    continuously. When the gap is exceeded the headers are long committed, so
    the stall is reported as a terminal in-stream error rather than by dropping
    the connection, which would look exactly like a truncated generation. A
    value of ``0`` or less disables the budget: an engine may stay silent for
    the whole time it spends generating a long tool-call argument, leaving the
    request-wide ``PROXY_TIMEOUT`` as the only bound. ``None`` is a non-streaming
    response, where no idle bound exists in the first place and nothing
    meaningful can be appended to a half-delivered body, so the connection
    breaks instead.

    Anything other than a timeout (upstream reset, for one) propagates as
    before.
    """
    # ``None`` and a non-positive value both leave the read unbounded, but only
    # the latter is a stream that can carry a terminal error event.
    streaming = idle_timeout is not None
    budget = idle_timeout if idle_timeout is not None and idle_timeout > 0 else None
    loop = asyncio.get_running_loop()
    if first_chunk is not None:
        yield first_chunk
    while True:
        started = loop.time()
        try:
            if budget is None:
                yield await body_iter.__anext__()
            else:
                yield await asyncio.wait_for(body_iter.__anext__(), budget)
        except StopAsyncIteration:
            return
        except (asyncio.TimeoutError, TimeoutError):
            set_span_error(current_inference_span(), "timeout")
            extra = {**(log_context or {}), **trace_log_fields()}
            # The request-wide ceiling surfaces as the same plain TimeoutError
            # as this budget does, so the elapsed wait is what distinguishes an
            # upstream that stopped sending from one that merely ran long.
            if budget is not None and loop.time() - started >= budget:
                cause = f"stopped sending data for {budget}s"
            else:
                cause = f"exceeded the {envs.PROXY_TIMEOUT}s request timeout"
            if not streaming:
                logger.error(
                    "Upstream %s mid-response, aborting it", cause, extra=extra
                )
                raise
            logger.error(
                "Upstream %s mid-stream, terminating the response with an "
                "error event",
                cause,
                extra=extra,
            )
            yield stall_error_sse()
            return


class _ClientDisconnected(Exception):
    """The client went away before the upstream response started."""


async def _wait_for_client_disconnect(
    request: Request, body_consumed: asyncio.Event
) -> None:
    """Return once the ASGI server reports that the client has disconnected.

    Waits for ``body_consumed`` first: until the request body has been fully
    read, receiving here would steal body messages from the upstream request.
    """
    await body_consumed.wait()
    while True:
        message = await request.receive()
        if message["type"] == "http.disconnect":
            return


async def _cancel_on_client_disconnect(
    request: Request,
    coro: Coroutine[Any, Any, T],
    body_consumed: asyncio.Event,
    discard: Callable[[T], None],
) -> T:
    """Await ``coro``, cancelling it if the client disconnects first.

    Until the downstream response starts, nothing else notices a disconnect:
    the ASGI server does not cancel the handler, and Starlette only watches for
    it once a StreamingResponse is running. A non-streaming upstream sends
    nothing until generation has finished, so without this the whole
    generation would run for a client that is gone. Cancelling ``coro`` closes
    the upstream connection, which is what makes the engine (e.g. vLLM) abort
    the request and free the GPU.

    ``discard`` releases a result that completed but can no longer be used.
    """

    def discard_if_completed(task: asyncio.Task[T]) -> None:
        if not task.cancelled() and task.exception() is None:
            discard(task.result())

    work = asyncio.create_task(coro)
    watcher = asyncio.create_task(_wait_for_client_disconnect(request, body_consumed))
    try:
        await asyncio.wait({work, watcher}, return_when=asyncio.FIRST_COMPLETED)
        if not watcher.done():
            watcher.cancel()
            # An outer cancellation must propagate even while the watcher stops.
            await asyncio.gather(watcher, return_exceptions=True)
            if watcher.cancelled():
                return work.result()

        # A successful watcher consumed the disconnect, including when it raced
        # cancellation. If listening failed, propagate that error instead.
        watcher.result()
        raise _ClientDisconnected()
    except BaseException:
        work.cancel()
        watcher.cancel()
        if work.done():
            discard_if_completed(work)
        else:
            # A second cancellation can interrupt the wait, but not result cleanup.
            work.add_done_callback(discard_if_completed)
        await asyncio.gather(work, watcher, return_exceptions=True)
        raise


def _filter_request_headers(request_headers) -> dict[str, str]:
    """Drop hop-by-hop, credential, and internal GPUStack headers before
    forwarding to the local inference backend."""
    return filter_proxy_request_headers(
        request_headers,
        extra_excluded=("host",),
        strip_internal_prefix=True,
    )


def _filter_response_headers(resp_headers) -> List[Tuple[str, str]]:
    # Return a list of tuples (not a dict) so multi-value headers such as
    # Set-Cookie are preserved; aiohttp's CIMultiDictProxy emits one item per
    # occurrence.
    return [
        (k, v)
        for k, v in resp_headers.items()
        if k.lower() not in _EXCLUDED_RESPONSE_HEADERS
    ]


class _ProxyStreamingResponse(StreamingResponse):
    def __init__(
        self, upstream: aiohttp.ClientResponse, content: AsyncIterator[bytes]
    ) -> None:
        super().__init__(content, status_code=upstream.status)
        self._upstream = upstream
        # Append each occurrence to preserve duplicate headers such as Set-Cookie.
        for k, v in _filter_response_headers(upstream.headers):
            self.headers.append(k, v)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            # close() touches the transport and must run on its event loop.
            # A disconnect can interrupt send() before the body iterator starts.
            self._upstream.close()


@router.api_route(
    "/proxy/{path:path}",
    methods=["GET", "POST", "DELETE", "OPTIONS", "HEAD"],
)
async def proxy(path: str, request: Request):  # noqa: C901
    if is_engine_sleep_management_path(path) or is_engine_private_path(path):
        await _discard_request_body(request.receive)
        raise HTTPException(status_code=404, detail="Not found")
    endpoint = getattr(request.state, "model_instance_endpoint", None)
    if getattr(endpoint, "restrict_paths", False) and not is_public_engine_path(path):
        await _discard_request_body(request.receive)
        raise HTTPException(status_code=404, detail="Not found")
    worker_ip_getter: Callable[[], str] = request.app.state.worker_ip_getter
    if worker_ip_getter is None:
        worker_ip_getter = localhost_fallback
    target_service_port = getattr(request.state, "x_target_port", None)
    if not target_service_port:
        await _discard_request_body(request.receive)
        raise HTTPException(
            status_code=400,
            detail="Missing target port; ensure the request includes the routing header",
        )

    try:
        logger.debug(
            f"Proxying request to worker at port {target_service_port} for path: {path}"
        )
        host = getattr(endpoint, "local_host", None) or worker_ip_getter()
        url = f"http://{format_url_host(host)}:{target_service_port}/{path}"
        if request.url.query:
            url = f"{url}?{request.url.query}"
        headers = _filter_request_headers(request.headers)
        span = current_inference_span()
        inject_trace_context(headers, span)
        target_instance_id = getattr(request.state, "x_target_instance_id", None)
        request_id = request.headers.get("x-request-id") or None
        if request_id:
            span.set_attribute("gpustack.request_id", request_id)
        log_context = {
            "request_id": request_id,
            "model_instance_id": target_instance_id,
        }
        if span.is_recording() and target_instance_id:
            span.set_attribute("gpustack.model_instance_id", int(target_instance_id))
            endpoint = getattr(request.state, "model_instance_endpoint", None)
            if endpoint is not None:
                span.set_attribute("gpustack.model_id", endpoint.model_id)
                if endpoint.instance_name:
                    span.set_attribute(
                        "gpustack.model_instance_name", endpoint.instance_name
                    )
            if f"/{path}" in PUBLIC_INFERENCE_PATHS:
                span.set_attribute("http.route", f"/{path}")
        # Read Transfer-Encoding from the inbound request: _filter_request_headers
        # strips hop-by-hop framing so aiohttp sets its own.
        transfer_encoding = request.headers.get("transfer-encoding", "")
        body_consumed = asyncio.Event()
        if transfer_encoding.lower() == "chunked":

            async def body_generator():
                async for chunk in request.stream():
                    yield chunk
                body_consumed.set()

            content = body_generator()
        else:
            content = await request.body()
            body_consumed.set()

        use_proxy_env = use_proxy_env_for_url(url)
        http_client: aiohttp.ClientSession = (
            request.app.state.http_client
            if use_proxy_env
            else request.app.state.http_client_no_proxy
        )
        # ``total`` remains the absolute ceiling. It is a bad failure detector on
        # its own, so what actually bounds a stalled upstream is the segmented
        # budget below. Note that ``sock_read`` cannot be used for it: it starts
        # counting when the request is sent and covers the wait for response
        # headers, which has to stay generous.
        timeout = aiohttp.ClientTimeout(total=envs.PROXY_TIMEOUT)

        async def open_upstream():
            options = (
                {"allow_redirects": False}
                if getattr(endpoint, "restrict_paths", False)
                else {}
            )
            resp = await http_client.request(
                method=request.method,
                url=url,
                headers=headers,
                data=content,
                timeout=timeout,
                **options,
            )

            streaming = _is_event_stream(resp.headers.get("content-type"))
            # iter_chunked caps each read without waiting for a full chunk.
            # Reduce ASGI sends for large non-SSE bodies such as base64 images.
            body_iter = resp.content.iter_chunked(1024 if streaming else 16 * 1024)

            # Hold the downstream headers until the first body chunk arrives. vLLM
            # answers an SSE request with 200 + text/event-stream *before* prefill,
            # so committing headers on arrival would fix the status code before we
            # can tell whether a first token is ever coming, leaving a pre-first-
            # token stall reportable only in-stream. Deferring turns it into a real
            # 504 that SDKs retry; for an SSE client the delay is invisible, since
            # it is already waiting for the first event.
            try:
                first_chunk = await _read_first_chunk(
                    body_iter, envs.PROXY_TTFT_TIMEOUT if streaming else None
                )
            except (asyncio.TimeoutError, TimeoutError):
                # close(), not release(): data may still be in flight, so the
                # connection must not go back to the pool.
                resp.close()
                raise GatewayTimeoutException(
                    message=(
                        f"Upstream {url} sent no response data within "
                        f"{envs.PROXY_TTFT_TIMEOUT}s"
                    ),
                    is_openai_exception=True,
                )
            except Exception:
                # The streaming response only takes ownership after the first read.
                resp.close()
                raise
            except asyncio.CancelledError:
                # Cancellation (a client disconnect caught by
                # _cancel_on_client_disconnect, or a server shutdown) bypasses
                # ``except Exception``, and would leak the connection for the
                # same reason.
                resp.close()
                raise
            return resp, streaming, body_iter, first_chunk

        try:
            upstream = await _cancel_on_client_disconnect(
                request,
                open_upstream(),
                body_consumed,
                discard=lambda upstream: upstream[0].close(),
            )
        except _ClientDisconnected:
            logger.debug(
                f"Client disconnected before {url} responded; "
                "cancelled the upstream request"
            )
            # Nobody is listening; 499 is the conventional "client closed" code.
            return Response(status_code=499)
        resp, streaming, body_iter, first_chunk = upstream

        try:
            # SSE headers can arrive before prefill finishes. Wait for the first
            # read before letting the health checker skip this instance.
            if resp.status < 400 and target_instance_id:
                record_fn = getattr(
                    request.app.state, "record_successful_inference", None
                )
                if record_fn:
                    record_fn(int(target_instance_id))

            return _ProxyStreamingResponse(
                resp,
                _stream_body(
                    body_iter,
                    first_chunk,
                    envs.PROXY_STREAM_IDLE_TIMEOUT if streaming else None,
                    log_context=log_context,
                ),
            )
        except BaseException:
            # Until construction succeeds, the route owns the open connection.
            resp.close()
            raise

    except GatewayTimeoutException:
        # Already carries the right status code and message; keep the catch-all
        # below from downgrading a detected stall to a 503.
        raise
    except asyncio.TimeoutError as e:
        error_message = f"Request to {url} timed out"
        if str(e):
            error_message += f": {e}"
        raise GatewayTimeoutException(
            message=error_message,
            is_openai_exception=True,
        )
    except HTTPException:
        raise
    except Exception as e:
        error_message = "An unexpected error occurred"
        if str(e):
            error_message += f": {e}"
        raise ServiceUnavailableException(
            message=error_message,
            is_openai_exception=True,
        )


def localhost_fallback() -> str:
    return "127.0.0.1"


def _resolve_model_instance_endpoint(
    app: Any,
    raw_target: str,
    method: str = "POST",
    path: str = "",
):
    try:
        target = parse_model_instance_target(raw_target)
    except ValueError as exc:
        raise NotFoundException(message="Invalid model destination") from exc
    model_instance_id = target.instance_id
    endpoint = app.state.get_instance_endpoint_by_model_instance_id(
        model_instance_id,
        model_id=target.model_id,
        dp_rank=target.dp_rank,
        worker_id=target.worker_id,
    )
    if endpoint is None:
        is_asleep = getattr(app.state, "is_instance_asleep", None)
        if is_asleep is not None and is_asleep(model_instance_id, target.model_id):
            raise EngineAsleepException()
        message = f"No running model instance found for model name: {model_instance_id}"
        if (
            unavailable_instance_status(method, path)
            == status.HTTP_503_SERVICE_UNAVAILABLE
        ):
            raise ServiceUnavailableException(message=message)
        raise NotFoundException(message=message)
    logger.debug(
        f"Found port {endpoint.port} from model instance id {model_instance_id}"
    )
    return endpoint, model_instance_id


# The most of an unread request body the Worker takes in before it answers an
# error. Larger bodies are left unread, and the connection may be reset.
_ERROR_BODY_DISCARD_LIMIT = 64 * 1024 * 1024


async def _discard_request_body(receive: Receive) -> None:
    """Read what is left of the request before answering without it.

    A connection closed with request bytes still unread in its socket is
    reset, not closed, and a reset can overtake the response on its way out:
    the caller sees the status line and then a reset instead of the error
    body, which tells it nothing about why.
    """
    read = 0
    while read <= _ERROR_BODY_DISCARD_LIMIT:
        message = await receive()
        if message["type"] != "http.request":
            return
        read += len(message.get("body", b""))
        if not message.get("more_body", False):
            return


class WorkerProxyRoutingMiddleware:
    """Resolve the local model-instance target port from the routing header."""

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        model_name = Headers(scope=scope).get(router_header_key)
        if model_name is None:
            await self.app(scope, receive, send)
            return
        route_path = get_route_path(scope)
        try:
            endpoint, model_instance_id = _resolve_model_instance_endpoint(
                scope["app"],
                model_name,
                method=scope["method"],
                path=route_path,
            )
            state = scope.setdefault("state", {})
            state["model_instance_endpoint"] = endpoint
            state["x_target_port"] = str(endpoint.port)
            state["x_target_instance_id"] = model_instance_id
            scope["path"] = f"/proxy{route_path}"
        except (
            NotFoundException,
            ServiceUnavailableException,
            EngineAsleepException,
        ) as e:
            logger.debug("failed to find model instance for proxying: %s", e.message)
            response = JSONResponse(
                status_code=e.status_code,
                content=ErrorResponse(
                    code=e.status_code,
                    reason=e.reason,
                    message=e.message,
                ).model_dump(),
                headers=(
                    {"Retry-After": str(_ASLEEP_RETRY_AFTER_SECONDS)}
                    if isinstance(e, EngineAsleepException)
                    else None
                ),
            )
            await _discard_request_body(receive)
            await response(scope, receive, send)
            return
        except HTTPException as e:
            logger.debug("failed to find model instance for proxying: %s", e.detail)
        await self.app(scope, receive, send)
