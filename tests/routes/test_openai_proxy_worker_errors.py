"""The non-streaming inference proxy must return the engine's answer as-is.

A request the engine rejects -- an unsupported sampling parameter, a malformed
body -- is a client error, and its status is what tells the caller whether
retrying can ever help. The streaming branch forwards those statuses; the
non-streaming one raised on them instead and let the catch-all report 503, so a
4xx lost both its status and the only useful part of its message.

Only the aiohttp session is faked here, so `_request_to_worker` -- the place
that decides whether a non-2xx raises -- runs for real.
"""

import asyncio
import json
import logging
from types import SimpleNamespace
from typing import Optional
from unittest.mock import AsyncMock, MagicMock
from urllib.parse import urlparse

import aiohttp
import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind
from starlette.datastructures import State

from gpustack.api import middlewares
from gpustack.api.auth import GATEWAY_HOP_HEADER, get_current_user
from gpustack.api.exceptions import (
    GatewayTimeoutException,
    ServiceUnavailableException,
)
from gpustack.api.middlewares import (
    ModelUsageMiddleware,
    RefreshTokenMiddleware,
    RequestTimeMiddleware,
)
from gpustack.routes import openai as openai_route
from gpustack.server import app as server_app, worker_request
from gpustack.server.app import create_app
from gpustack.schemas.config import GatewayModeEnum, ModelInstanceProxyModeEnum
from gpustack.server.services import RouteTargetResolution
from tests.utils.mock import mock_async_session


@pytest.fixture(autouse=True)
def skip_bundled_ui(monkeypatch):
    monkeypatch.setattr(server_app.ui, "register", lambda app: None)
    monkeypatch.setattr(server_app, "patch_docs", lambda *args: None)


class _FakeWorkerResponse:
    """Stand-in for the worker's aiohttp response."""

    def __init__(self, status_code: int, body: bytes, headers: Optional[dict] = None):
        self.status = status_code
        self.headers = headers or {"content-type": "application/json"}
        self._body = body
        self.content = SimpleNamespace(iter_chunked=self._iter_chunked)

    async def _iter_chunked(self, _size):
        yield self._body

    async def read(self) -> bytes:
        return self._body

    async def text(self) -> str:
        return self._body.decode()

    def close(self):
        pass


def _request():
    request = MagicMock()
    request.state = State()
    request.url.path = "/v1/chat/completions"
    request.method = "POST"
    request.headers = {"content-type": "application/json"}
    request.json = AsyncMock(return_value={"model": "qwen3", "stream": False})
    request.receive = AsyncMock(side_effect=asyncio.Event().wait)
    return request


def test_gateway_hop_header_is_never_forwarded():
    headers = {
        "X-GPUStack-Gateway-Hop": "gateway-hop-marker",
        "Accept": "application/json",
    }

    assert openai_route.filter_headers(headers) == {"Accept": "application/json"}
    assert openai_route.filter_headers(headers, internal_inference=True) == {
        "Accept": "application/json"
    }


def _stub_pipeline(monkeypatch):
    """Stub every lookup that precedes the worker call, so only it remains."""
    instance = SimpleNamespace(
        id=11,
        name="qwen3-instance",
        model_id=1,
        model_name="qwen3",
        worker_id=1,
        port=9000,
        worker_ip="10.0.0.1",
        distributed_servers=None,
    )
    worker = SimpleNamespace(
        id=1,
        name="worker-a",
        ip="10.0.0.1",
        port=8080,
        advertise_address=None,
        token="worker-token",
        proxy_mode=ModelInstanceProxyModeEnum.WORKER,
        proxy_address=None,
        get_proxy_address=lambda: None,
    )
    monkeypatch.setattr(openai_route, "async_session", lambda: mock_async_session())
    monkeypatch.setattr(
        openai_route.UserService,
        "model_allowed_for_user",
        AsyncMock(return_value=True),
    )
    monkeypatch.setattr(openai_route, "mutate_request", MagicMock())
    monkeypatch.setattr(
        openai_route, "get_running_instance", AsyncMock(return_value=instance)
    )
    monkeypatch.setattr(
        openai_route.ModelRouteService,
        "resolve_route_targets",
        AsyncMock(
            return_value=[
                RouteTargetResolution(model_id=1, overridden_model_name=None, weight=1)
            ]
        ),
    )
    monkeypatch.setattr(
        openai_route.ModelRouteService,
        "get_by_name",
        AsyncMock(return_value=SimpleNamespace(id=3)),
    )
    monkeypatch.setattr(
        openai_route.ModelService,
        "get_by_id",
        AsyncMock(return_value=SimpleNamespace(id=1, name="qwen3")),
    )
    monkeypatch.setattr(
        openai_route.WorkerService, "get_by_id", AsyncMock(return_value=worker)
    )
    return worker


def _patch_http_session(request, monkeypatch, *, response=None, error=None):
    """Make the worker answer with ``response``, or fail with ``error``."""
    monkeypatch.setattr(worker_request, "use_proxy_env_for_url", lambda _url: False)
    session = MagicMock()
    session.request = (
        AsyncMock(side_effect=error)
        if error is not None
        else AsyncMock(return_value=response)
    )
    monkeypatch.setattr(request.app.state, "http_client", session, raising=False)
    monkeypatch.setattr(
        request.app.state, "http_client_no_proxy", session, raising=False
    )


@pytest.fixture(scope="module")
def _native_proxy_apps(config):
    cache = {}

    def get_app(*, trace_otlp_endpoint, log_otlp_endpoint):
        key = (trace_otlp_endpoint, log_otlp_endpoint)
        app = cache.get(key)
        if app is None:
            app = create_app(
                config.model_copy(
                    update={
                        "gateway_mode": GatewayModeEnum.disabled,
                        "trace_otlp_endpoint": trace_otlp_endpoint,
                        "log_otlp_endpoint": log_otlp_endpoint,
                    }
                )
            )
            cache[key] = app
        return app

    return get_app


@pytest.mark.parametrize("status_code", [200, 400, None])
@pytest.mark.parametrize("stream", [False, True])
def test_native_request_id_matches_worker_and_access_log(
    _native_proxy_apps, monkeypatch, caplog, status_code, stream
):
    app = _native_proxy_apps(
        trace_otlp_endpoint="collector:4317",
        log_otlp_endpoint="http://collector:4318/v1/logs",
    )
    monkeypatch.setattr(app, "dependency_overrides", {})
    app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(id=1)
    _stub_pipeline(monkeypatch)
    returned_headers = {"x-gpustack-request-id": "upstream-id"}
    body = b'data: [DONE]\n\n' if stream and status_code == 200 else b'{"id":"engine"}'
    outbound = {}
    error = (
        aiohttp.ClientConnectionError("connection refused")
        if status_code is None
        else None
    )
    _patch_http_session(
        SimpleNamespace(app=app),
        monkeypatch,
        response=_FakeWorkerResponse(status_code, body, headers=returned_headers),
        error=error,
    )

    if stream:

        async def stream_to_worker(**kwargs):
            outbound.update(kwargs["headers"])
            if error is not None:
                raise error
            yield body, returned_headers, status_code

        monkeypatch.setattr(openai_route, "stream_to_worker", stream_to_worker)

    with caplog.at_level(logging.INFO, logger="gpustack.inference.access"):
        response = TestClient(app).post(
            "/v1/chat/completions",
            json={"model": "qwen3", "stream": stream},
            headers={
                "X-Request-Id": "client-id",
                "X-GPUStack-Request-Id": "client-platform-id",
            },
        )
    if not stream:
        outbound.update(app.state.http_client.request.await_args.kwargs["headers"])

    expected_status = status_code if status_code is not None else 503
    assert response.status_code == expected_status
    if error is None:
        assert response.content == body
    else:
        assert response.json()["error"]["code"] == expected_status
    (request_id,) = response.headers.get_list("X-GPUStack-Request-Id")
    assert request_id not in {"client-id", "client-platform-id", "upstream-id"}
    assert outbound["x-request-id"] == request_id
    assert "x-gpustack-request-id" not in outbound
    (record,) = (
        record
        for record in caplog.records
        if record.name == "gpustack.inference.access"
    )
    assert record.request_id == request_id
    assert record.model_route_id == 3
    assert record.model_instance_id == 11
    assert record.worker_id == 1
    assert record.response_code == expected_status


@pytest.mark.parametrize("trace_enabled", [False, True])
@pytest.mark.parametrize("stream", [False, True])
def test_public_worker_proxy_context_and_model_usage(
    _native_proxy_apps, monkeypatch, trace_enabled, stream
):
    monkeypatch.delenv("GPUSTACK_RUN_DIR", raising=False)
    app = _native_proxy_apps(
        trace_otlp_endpoint="collector:4317" if trace_enabled else None,
        log_otlp_endpoint=None,
    )
    monkeypatch.setattr(app, "dependency_overrides", {})
    exporter = InMemorySpanExporter()
    provider = TracerProvider(shutdown_on_exit=False)
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(
        app.state,
        "inference_tracer",
        provider.get_tracer(__name__) if trace_enabled else None,
        raising=False,
    )

    async def authenticate(request: Request):
        user = SimpleNamespace(id=1)
        request.state.user = user
        return user

    app.dependency_overrides[get_current_user] = authenticate
    collect = AsyncMock()
    monkeypatch.setattr(middlewares, "accumulate_gateway_metrics", collect)
    _stub_pipeline(monkeypatch)
    payload = {
        "id": "engine",
        "created": 0,
        "model": "qwen3",
        "object": "chat.completion.chunk" if stream else "chat.completion",
        "choices": [],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }
    body = json.dumps(payload)
    if stream:
        body = f"data: {body}\n\ndata: [DONE]\n\n"
    content_type = "text/event-stream" if stream else "application/json"
    _patch_http_session(
        SimpleNamespace(app=app),
        monkeypatch,
        response=_FakeWorkerResponse(
            200, body.encode(), {"content-type": content_type}
        ),
    )

    caller_trace_id = "a" * 32
    response = TestClient(app).post(
        "/v1/chat/completions",
        json={"model": "qwen3", "stream": stream},
        headers={
            "X-Request-Id": "client-id",
            "X-GPUStack-Request-Id": "client-platform-id",
            "traceparent": f"00-{caller_trace_id}-{'b' * 16}-01",
            "tracestate": "vendor=client",
        },
    )
    provider.shutdown()

    assert response.status_code == 200
    outbound = app.state.http_client.request.await_args.kwargs["headers"]
    assert "x-gpustack-request-id" not in outbound
    assert "tracestate" not in outbound
    collect.assert_awaited_once()
    (metric,) = collect.await_args.args[0]
    assert (metric.input_token, metric.output_token) == (10, 5)
    request_id = response.headers.get("X-GPUStack-Request-Id")
    assert request_id is not None
    assert request_id != "client-id"
    assert metric.request_id == request_id
    if not trace_enabled:
        assert outbound["x-request-id"] == "client-id"
        assert "traceparent" not in outbound
        assert not exporter.get_finished_spans()
        return
    assert outbound["x-request-id"] == request_id

    spans = {span.kind: span for span in exporter.get_finished_spans()}
    entry, upstream = spans[SpanKind.SERVER], spans[SpanKind.CLIENT]
    assert entry.parent is None
    assert upstream.parent.span_id == entry.context.span_id
    trace_id = f"{entry.context.trace_id:032x}"
    assert trace_id != caller_trace_id
    assert outbound["traceparent"].split("-")[1:3] == [
        trace_id,
        f"{upstream.context.span_id:016x}",
    ]


def test_internal_benchmark_proxy_keeps_trace_context():
    request = _request()
    request.state.internal_inference = True
    request.headers = {
        "Traceparent": "internal-parent",
        "Tracestate": "vendor=internal",
    }

    headers, _ = openai_route._prepare_proxy_request(request, None, None)

    assert headers == request.headers


def test_native_unavailable_route_span_uses_create_app_wiring(config, monkeypatch):
    app = create_app(
        config.model_copy(
            update={
                "gateway_mode": GatewayModeEnum.disabled,
                "trace_otlp_endpoint": "collector:4317",
                "log_otlp_endpoint": None,
            }
        )
    )
    exporter = InMemorySpanExporter()
    provider = TracerProvider(shutdown_on_exit=False)
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    app.state.inference_tracer = provider.get_tracer(__name__)
    app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(id=1)
    monkeypatch.setattr(openai_route, "async_session", lambda: mock_async_session())
    monkeypatch.setattr(
        openai_route.UserService,
        "model_allowed_for_user",
        AsyncMock(return_value=True),
    )
    monkeypatch.setattr(
        openai_route.ModelRouteService,
        "resolve_route_targets",
        AsyncMock(return_value=[]),
    )
    monkeypatch.setattr(
        openai_route.ModelRouteService,
        "get_by_name",
        AsyncMock(return_value=SimpleNamespace(id=7, deleted_at=None)),
    )
    monkeypatch.setattr(
        openai_route.ModelRouteService,
        "get_live_target_model_ids",
        AsyncMock(return_value=[42]),
    )

    response = TestClient(app).post(
        "/v1/chat/completions", json={"model": "qwen3", "stream": False}
    )
    provider.shutdown()

    assert response.status_code == 503
    spans = {span.kind: span for span in exporter.get_finished_spans()}
    assert spans[SpanKind.SERVER].attributes["gpustack.model_id"] == 42


def _stub_unavailable_route(monkeypatch):
    monkeypatch.setattr(openai_route, "async_session", lambda: mock_async_session())
    monkeypatch.setattr(
        openai_route.UserService,
        "model_allowed_for_user",
        AsyncMock(return_value=True),
    )
    monkeypatch.setattr(
        openai_route.ModelRouteService,
        "resolve_route_targets",
        AsyncMock(return_value=[]),
    )
    monkeypatch.setattr(
        openai_route.ModelRouteService,
        "get_by_name",
        AsyncMock(return_value=SimpleNamespace(id=7, deleted_at=None)),
    )
    monkeypatch.setattr(
        openai_route.ModelRouteService,
        "get_live_target_model_ids",
        AsyncMock(return_value=[42]),
    )


@pytest.mark.parametrize(
    "gateway_mode",
    [
        GatewayModeEnum.embedded,
        GatewayModeEnum.incluster,
        GatewayModeEnum.external,
    ],
)
@pytest.mark.parametrize("marker", ["valid", "wrong", None])
def test_gateway_unavailable_route_trusts_only_the_hop_marker(
    config, monkeypatch, gateway_mode, marker
):
    cfg = config.model_copy(
        update={
            "gateway_mode": gateway_mode,
            "trace_otlp_endpoint": "collector:4317",
            "log_otlp_endpoint": None,
        }
    )
    app = create_app(cfg)
    exporter = InMemorySpanExporter()
    provider = TracerProvider(shutdown_on_exit=False)
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    app.state.server_config = cfg
    app.state.inference_tracer = provider.get_tracer(__name__)
    app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(id=1)
    _stub_unavailable_route(monkeypatch)
    trace_id = "a" * 32
    parent_span_id = "b" * 16
    headers = {
        "X-Request-Id": "gateway-request-id",
        "traceparent": f"00-{trace_id}-{parent_span_id}-01",
        "tracestate": "vendor=untrusted",
        "baggage": "private=value",
    }
    if marker == "valid":
        headers[GATEWAY_HOP_HEADER] = cfg.get_derived_gateway_hop_marker()
    elif marker == "wrong":
        headers[GATEWAY_HOP_HEADER] = "wrong-marker"

    response = TestClient(app).post(
        "/v1/chat/completions",
        json={"model": "qwen3", "stream": False},
        headers=headers,
    )
    provider.shutdown()

    assert response.status_code == 503
    (span,) = exporter.get_finished_spans()
    assert span.attributes["gpustack.model_id"] == 42
    assert not span.context.trace_state
    assert (
        response.headers["X-GPUStack-Request-Id"]
        == span.attributes["gpustack.request_id"]
    )
    if marker == "valid":
        assert span.attributes["gpustack.request_id"] == "gateway-request-id"
        assert f"{span.context.trace_id:032x}" == trace_id
        assert f"{span.parent.span_id:016x}" == parent_span_id
    else:
        assert span.attributes["gpustack.request_id"] != "gateway-request-id"
        assert f"{span.context.trace_id:032x}" != trace_id
        assert span.parent is None


async def _proxy(
    monkeypatch,
    *,
    status_code=None,
    body=b"",
    error=None,
    headers=None,
    worker_overrides=None,
    request_path="/v1/chat/completions",
):
    request = _request()
    request.url.path = request_path
    worker = _stub_pipeline(monkeypatch)
    for key, value in (worker_overrides or {}).items():
        setattr(worker, key, value)
    _patch_http_session(
        request,
        monkeypatch,
        response=(
            None
            if error is not None
            else _FakeWorkerResponse(status_code, body, headers=headers)
        ),
        error=error,
    )
    _proxy.session = request.app.state.http_client
    return await openai_route.proxy_request_by_model(
        request=request, user=SimpleNamespace(id=1)
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_path",
    ["/v1/tokenize", "/tokenize", "/v1/detokenize", "/detokenize"],
)
async def test_tokenize_requests_are_proxied_to_the_worker_root(
    monkeypatch, request_path
):
    await _proxy(
        monkeypatch,
        status_code=200,
        body=b"{}",
        request_path=request_path,
    )

    url = _proxy.session.request.await_args.kwargs["url"]
    assert urlparse(url).path == request_path.replace("/v1", "", 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [400, 401, 404, 422])
async def test_rejected_request_reaches_the_client_unchanged(monkeypatch, status_code):
    """Every 4xx the engine sends is an answer about the request, not an outage."""
    body = b'{"error":{"message":"temperature must be a number"}}'

    response = await _proxy(monkeypatch, status_code=status_code, body=body)

    assert response.status_code == status_code
    assert response.body == body


@pytest.mark.asyncio
async def test_successful_answer_is_unchanged(monkeypatch):
    body = b'{"id":"chatcmpl-1","object":"chat.completion","choices":[]}'

    response = await _proxy(monkeypatch, status_code=200, body=body)

    assert response.status_code == 200
    assert response.body == body


@pytest.mark.asyncio
async def test_body_descriptor_headers_are_not_forwarded_verbatim(monkeypatch):
    """aiohttp hands over an already-decoded body, so the headers that
    described the worker-to-server transfer describe a body the caller never
    receives. Content-Length is recomputed for the bytes actually sent; the
    rest of the answer's headers pass through."""
    body = b'{"error":{"message":"bad"}}'

    response = await _proxy(
        monkeypatch,
        status_code=400,
        body=body,
        headers={
            "content-type": "application/json",
            "content-length": "9999",
            "content-encoding": "gzip",
            "transfer-encoding": "chunked",
            "connection": "keep-alive",
            "x-request-id": "req-1",
        },
    )

    assert "content-encoding" not in response.headers
    assert "transfer-encoding" not in response.headers
    assert "connection" not in response.headers
    assert response.headers["content-length"] == str(len(body))
    assert response.headers["content-type"] == "application/json"
    assert response.headers["x-request-id"] == "req-1"


@pytest.mark.asyncio
async def test_unreachable_worker_is_still_service_unavailable(monkeypatch):
    """An unreachable worker never answered, so it stays a 503."""
    with pytest.raises(ServiceUnavailableException) as exc:
        await _proxy(
            monkeypatch, error=aiohttp.ClientConnectionError("connection refused")
        )

    assert exc.value.status_code == 503


@pytest.mark.asyncio
async def test_worker_timeout_is_gateway_timeout(monkeypatch):
    with pytest.raises(GatewayTimeoutException) as exc:
        await _proxy(monkeypatch, error=asyncio.TimeoutError())

    assert exc.value.status_code == 504


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["headers", "body"])
async def test_disconnect_cancels_non_streaming_worker_request(monkeypatch, phase):
    _stub_pipeline(monkeypatch)
    app = FastAPI()
    app.include_router(openai_route.get_api_router(), prefix="/v1")
    app.add_middleware(RequestTimeMiddleware)
    app.add_middleware(ModelUsageMiddleware)
    app.add_middleware(RefreshTokenMiddleware)
    app.state.jwt_manager = None
    app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(id=1)
    started = asyncio.Event()
    cancelled = asyncio.Event()
    disconnect = asyncio.Event()
    closed = asyncio.Event()

    async def wait_for_worker():
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    async def request_worker(**kwargs):
        if phase == "headers":
            await wait_for_worker()
        return SimpleNamespace(status=200, read=wait_for_worker, close=closed.set)

    session = SimpleNamespace(request=request_worker)
    app.state.http_client = app.state.http_client_no_proxy = session
    sent = []
    body_pending = True

    async def receive():
        nonlocal body_pending
        if body_pending:
            body_pending = False
            return {"type": "http.request", "body": b'{"model":"qwen3"}'}
        await disconnect.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/chat/completions",
        "query_string": b"",
        "headers": [(b"content-type", b"application/json")],
    }
    task = asyncio.create_task(app(scope, receive, send))
    try:
        await asyncio.wait_for(started.wait(), 1)
        disconnect.set()
        await asyncio.wait_for(asyncio.shield(task), 1)
        assert cancelled.is_set()
        assert closed.is_set() == (phase == "body")
        assert (
            next(m["status"] for m in sent if m["type"] == "http.response.start") == 499
        )
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


_TUNNEL = ModelInstanceProxyModeEnum.TUNNEL
_PROXY_URL = "http://127.0.0.1:30079"


def _tunnel_worker(address):
    return SimpleNamespace(
        id=1,
        name="worker-a",
        ip="10.0.0.1",
        port=8080,
        advertise_address=None,
        token="worker-token",
        proxy_mode=_TUNNEL,
        proxy_address=address,
        get_proxy_address=lambda: address,
    )


@pytest.mark.asyncio
async def test_tunnel_worker_without_tunnel_fails_fast(monkeypatch):
    """A tunnel-mode worker is unroutable from the server, so with no tunnel
    the request is refused at once instead of dialing its address."""
    monkeypatch.setattr(
        openai_route.Worker, "one_by_id", AsyncMock(return_value=_tunnel_worker(None))
    )
    with pytest.raises(ServiceUnavailableException):
        await _proxy(
            monkeypatch,
            status_code=200,
            worker_overrides={"proxy_mode": _TUNNEL, "proxy_address": None},
        )

    _proxy.session.request.assert_not_called()


@pytest.mark.asyncio
async def test_stale_cached_tunnel_worker_uses_current_tunnel(monkeypatch):
    """A cached worker row from before the tunnel reconnected must not stop
    the request: the current address is read back and the request goes
    through the tunnel."""
    monkeypatch.setattr(
        openai_route.Worker,
        "one_by_id",
        AsyncMock(return_value=_tunnel_worker(_PROXY_URL)),
    )
    dropped = AsyncMock()
    monkeypatch.setattr(openai_route, "delete_cache_by_key", dropped)

    response = await _proxy(
        monkeypatch,
        status_code=200,
        body=b"{}",
        worker_overrides={"proxy_mode": _TUNNEL, "proxy_address": None},
    )

    assert response.status_code == 200
    assert _proxy.session.request.call_args.kwargs["proxy"] == _PROXY_URL
    dropped.assert_awaited_once()


@pytest.mark.asyncio
async def test_worker_connect_is_bounded(monkeypatch):
    """Generation may run long, but reaching the worker may not."""
    await _proxy(monkeypatch, status_code=200, body=b"{}")

    timeout = _proxy.session.request.call_args.kwargs["timeout"]
    assert timeout.sock_connect is not None
    assert timeout.sock_connect < timeout.total


def test_filter_headers_strips_credentials_internal_and_hop_by_hop_headers():
    headers = {
        "Authorization": "Bearer user-key",
        "Proxy-Authorization": "Basic cHJveHk=",
        "Cookie": "gpustack_session=admin-jwt",
        "X-API-Key": "gpustack_abc_secret",
        "X-Hi-Original-Auth": "Bearer copied-key",
        "X-GPUStack-Auth-Token": "gateway-secret",
        "X-GPUStack-Auth-Cache": "signed-marker",
        "X-GPUStack-Access-Key": "access-key",
        "X-GPUStack-Key-Ref": "key-ref",
        "X-GPUStack-Gateway-Hop": "hop-marker",
        "X-GPUStack-Model-Instance": "spoofed.static",
        "X-GPUStack-Request-Id": "req-123",
        "Connection": "X-Hop-Only",
        "X-Hop-Only": "hop-value",
        "Accept": "application/json",
        "X-SMG-Routing-Key": "conv-42",
        "X-Data-Parallel-Rank": "3",
        "OpenAI-Beta": "assistants=v2",
    }

    assert openai_route.filter_headers(headers) == {
        "Accept": "application/json",
        "X-SMG-Routing-Key": "conv-42",
        "X-Data-Parallel-Rank": "3",
        "OpenAI-Beta": "assistants=v2",
    }
    assert openai_route.filter_headers(headers, internal_inference=True) == {
        "X-GPUStack-Request-Id": "req-123",
        "Accept": "application/json",
        "X-SMG-Routing-Key": "conv-42",
        "X-Data-Parallel-Rank": "3",
        "OpenAI-Beta": "assistants=v2",
    }


@pytest.mark.parametrize(
    "path", ["/v1/chat/completions", "/v1-openai/chat/completions"]
)
@pytest.mark.parametrize("stream", [False, True])
def test_native_inference_proxy_does_not_forward_caller_credentials_to_worker(
    _native_proxy_apps, monkeypatch, path, stream
):
    """Caller session cookies, API keys, and gateway auth headers must never
    reach the worker host on the native (--gateway-mode disabled) proxy path."""
    monkeypatch.delenv("GPUSTACK_RUN_DIR", raising=False)
    app = _native_proxy_apps(trace_otlp_endpoint=None, log_otlp_endpoint=None)
    monkeypatch.setattr(app, "dependency_overrides", {})

    async def authenticate(request: Request):
        user = SimpleNamespace(id=1)
        request.state.user = user
        return user

    app.dependency_overrides[get_current_user] = authenticate
    monkeypatch.setattr(middlewares, "accumulate_gateway_metrics", AsyncMock())
    _stub_pipeline(monkeypatch)
    body = (
        b'data: {"id":"1","choices":[]}\n\ndata: [DONE]\n\n'
        if stream
        else b'{"id":"1","choices":[]}'
    )
    content_type = "text/event-stream" if stream else "application/json"
    _patch_http_session(
        SimpleNamespace(app=app),
        monkeypatch,
        response=_FakeWorkerResponse(200, body, {"content-type": content_type}),
    )

    response = TestClient(app).post(
        path,
        json={"model": "qwen3", "stream": stream},
        headers={
            "Cookie": "gpustack_session=admin-jwt-secret",
            "X-API-Key": "gpustack_user_api_key",
            "Proxy-Authorization": "Basic cHJveHk=",
            "X-GPUStack-Auth-Token": "derived-gateway-token",
            "X-GPUStack-Gateway-Hop": "derived-hop-marker",
            "Connection": "X-Hop-Only",
            "X-Hop-Only": "drop-me",
            "X-SMG-Routing-Key": "session-1",
            "Accept": "application/json",
        },
    )

    assert response.status_code == 200
    outbound = app.state.http_client.request.await_args.kwargs["headers"]
    outbound_lower = {k.lower(): v for k, v in outbound.items()}
    assert outbound_lower["authorization"] == "Bearer worker-token"
    assert outbound_lower["x-gpustack-model-instance"] == "model-1-11.static"
    assert outbound_lower["x-smg-routing-key"] == "session-1"
    for forbidden in (
        "cookie",
        "x-api-key",
        "proxy-authorization",
        "x-gpustack-auth-token",
        "x-gpustack-gateway-hop",
        "x-hop-only",
    ):
        assert forbidden not in outbound_lower


def test_connection_header_cannot_strip_server_assigned_request_id(
    _native_proxy_apps, monkeypatch
):
    """A client-supplied ``Connection: X-Request-Id`` header must not strip the
    server-assigned X-Request-Id needed to correlate server and worker spans."""
    monkeypatch.delenv("GPUSTACK_RUN_DIR", raising=False)
    app = _native_proxy_apps(
        trace_otlp_endpoint="collector:4317",
        log_otlp_endpoint="http://collector:4318/v1/logs",
    )
    monkeypatch.setattr(app, "dependency_overrides", {})

    async def authenticate(request: Request):
        user = SimpleNamespace(id=1)
        request.state.user = user
        return user

    app.dependency_overrides[get_current_user] = authenticate
    monkeypatch.setattr(middlewares, "accumulate_gateway_metrics", AsyncMock())
    _stub_pipeline(monkeypatch)
    _patch_http_session(
        SimpleNamespace(app=app),
        monkeypatch,
        response=_FakeWorkerResponse(
            200, b'{"id":"1","choices":[]}', {"content-type": "application/json"}
        ),
    )

    response = TestClient(app).post(
        "/v1/chat/completions",
        json={"model": "qwen3", "stream": False},
        headers={
            "X-Request-Id": "client-spoofed-id",
            "Connection": "X-Request-Id, X-Hop-Only",
            "X-Hop-Only": "drop-me",
        },
    )

    assert response.status_code == 200
    request_id = response.headers["X-GPUStack-Request-Id"]
    assert request_id != "client-spoofed-id"
    outbound = app.state.http_client.request.await_args.kwargs["headers"]
    outbound_lower = {k.lower(): v for k, v in outbound.items()}
    assert outbound_lower["x-request-id"] == request_id
    assert "connection" not in outbound_lower
    assert "x-hop-only" not in outbound_lower
