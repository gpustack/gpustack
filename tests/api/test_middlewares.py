"""Unit tests for usage-attribution helpers in ``api/middlewares.py``.

Focus: the direct (cookie-authed) path's ``X-Organization-Id`` validation,
which guards ``consumer_principal_id`` against a spoofed / non-existent
principal id that would otherwise violate the FK and roll back the whole
usage flush batch.
"""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import UUID

import pytest
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.sampling import ALWAYS_ON
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from gpustack.api import middlewares
from gpustack.api.auth import get_current_user
from gpustack.api.exceptions import ForbiddenException, NotFoundException
from gpustack.logging import _ApplicationLogFormatter
from gpustack.schemas.config import GatewayModeEnum
from gpustack.server.app import create_app


class _FakeSessionCtx:
    """Minimal ``async with async_session() as session`` stand-in — the real
    session is never touched because ``resolve_tenant_context`` is stubbed."""

    async def __aenter__(self):
        return SimpleNamespace()

    async def __aexit__(self, *exc):
        return False


@pytest.fixture(autouse=True)
def _stub_async_session(monkeypatch):
    monkeypatch.setattr("gpustack.server.db.async_session", lambda: _FakeSessionCtx())


def _stub_tenant_context(monkeypatch, *, result=None, exc=None):
    async def _fake(request, user, x_organization_id=None, session=None):
        if exc is not None:
            raise exc
        return result

    monkeypatch.setattr("gpustack.api.tenant.resolve_tenant_context", _fake)


_REQUEST = SimpleNamespace(state=SimpleNamespace())
_USER = SimpleNamespace(id=5, is_admin=False)
_TRACE_ENDPOINT = "collector:4317"


@pytest.mark.parametrize("stream", [False, True])
def test_model_usage_errors_do_not_log_response_values(caplog, stream):
    app = FastAPI()
    app.add_middleware(middlewares.ModelUsageMiddleware)
    payload = {"id": "completion", "choices": "private-response-value", "usage": {}}
    sse = f"data: {json.dumps(payload)}\n\n"

    @app.post("/v1/chat/completions")
    async def infer(request: Request):
        request.state.stream = stream
        if stream:
            return StreamingResponse(iter([sse]), media_type="text/event-stream")
        return JSONResponse(payload)

    response = TestClient(app).post("/v1/chat/completions")

    assert response.status_code == 200
    if stream:
        assert response.text == sse
    else:
        assert response.json() == payload
    (record,) = (r for r in caplog.records if r.name == middlewares.__name__)
    exported = _ApplicationLogFormatter("server").format(record)
    assert "ValidationError" in exported
    assert "private-response-value" not in exported


@pytest.mark.parametrize("stream", [False, True])
def test_native_inference_usage_links_to_the_request_id(monkeypatch, stream):
    collect = AsyncMock()
    monkeypatch.setattr(middlewares, "accumulate_gateway_metrics", collect)
    app = FastAPI()
    path = "/v1/chat/completions"
    app.add_middleware(middlewares.RequestTimeMiddleware)
    app.add_middleware(middlewares.ModelUsageMiddleware)
    app.add_middleware(middlewares.InferenceAccessMiddleware, paths={path})
    payload = {
        "id": "completion",
        "created": 0,
        "model": "test",
        "object": "chat.completion.chunk" if stream else "chat.completion",
        "choices": [],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }

    @app.post(path)
    async def infer(request: Request):
        request.state.stream = stream
        request.state.user = _USER
        request.state.model = SimpleNamespace(id=42, name="test")
        if stream:
            sse = f"data: {json.dumps(payload)}\n\ndata: [DONE]\n\n"
            return StreamingResponse(iter([sse]), media_type="text/event-stream")
        return JSONResponse(payload)

    response = TestClient(app).post(path, headers={"x-request-id": "client-value"})

    assert response.status_code == 200
    collect.assert_awaited_once()
    (metric,) = collect.await_args.args[0]
    assert metric.request_id == response.headers["X-GPUStack-Request-Id"]
    assert metric.request_id != "client-value"
    assert (metric.input_token, metric.output_token) == (10, 5)
    if stream:
        assert metric.ttft_ms >= 0
    else:
        assert metric.ttft_ms is None


@pytest.mark.parametrize(
    ("stream", "status_code", "log_export", "valid_id", "first_chunk", "loads_count"),
    [
        (False, 200, True, True, None, 1),
        (True, 200, True, True, None, 1),
        (False, 502, True, True, None, 0),
        (True, 200, False, True, None, 0),
        (True, 200, True, False, None, 1),
        (True, 200, True, True, '{"content":"___prefill_addr_"}', 2),
        (True, 200, True, True, '{"id":"","content":"___prefill_addr_"}', 2),
        (True, 200, True, True, "___prefill_addr_", 2),
    ],
)
def test_native_vllm_pd_log_links_response_id(
    monkeypatch,
    caplog,
    stream,
    status_code,
    log_export,
    valid_id,
    first_chunk,
    loads_count,
):
    async def record_usage(*args):
        pass

    monkeypatch.setattr(middlewares, "record_model_usage", record_usage)
    app = FastAPI()
    path = "/v1/chat/completions"
    app.add_middleware(middlewares.ModelUsageMiddleware)
    app.add_middleware(
        middlewares.InferenceAccessMiddleware, paths={path}, log_access=log_export
    )
    coordination_id = (
        "___prefill_addr_127.0.0.1:8000___decode_addr_[::1]:9000_"
        "78651a8e19a445a3a3ce157e1578f1d7"
    )
    response_id = f"chatcmpl-{coordination_id}"
    if not valid_id:
        response_id += "?token=private"
    payload = {
        "id": response_id,
        "created": 0,
        "model": "test",
        "object": "chat.completion.chunk" if stream else "chat.completion",
        "choices": [],
    }
    chunks = [f"data: {json.dumps(payload)}\n\n"] * 3 + ["data: [DONE]\n\n"]
    if first_chunk is not None:
        chunks.insert(0, f"data: {first_chunk}\n\n")
    parser = Mock(wraps=json)
    monkeypatch.setattr(middlewares, "json", parser)

    @app.post(path)
    async def infer(request: Request):
        request.state.stream = stream
        if stream:
            return StreamingResponse(iter(chunks), media_type="text/event-stream")
        return JSONResponse(payload, status_code=status_code)

    with caplog.at_level("INFO", logger="gpustack.inference.access"):
        response = TestClient(app).post(path)
    assert response.status_code == status_code
    assert parser.loads.call_count == loads_count
    if stream:
        assert response.text == "".join(chunks)
    else:
        assert response.json() == payload

    records = [r for r in caplog.records if r.name == "gpustack.inference.access"]
    if not log_export:
        assert not records
        assert response.headers["X-GPUStack-Request-Id"]
        return
    (record,) = records
    exported = json.loads(_ApplicationLogFormatter("server").format(record))
    assert not hasattr(record, "pd_coordinator_id_checked")
    assert exported["request_id"] == response.headers["X-GPUStack-Request-Id"]
    expect_link = log_export and valid_id and status_code == 200
    assert exported.get("pd_coordinator_id") == (
        coordination_id if expect_link else None
    )


@pytest.fixture(scope="module")
def _native_middleware_apps(config):
    cache = {}

    def get_app(*, log_otlp_endpoint=None):
        app = cache.get(log_otlp_endpoint)
        if app is None:
            app = create_app(
                config.model_copy(
                    update={
                        "gateway_mode": GatewayModeEnum.disabled,
                        "trace_otlp_endpoint": _TRACE_ENDPOINT,
                        "log_otlp_endpoint": log_otlp_endpoint,
                    }
                )
            )
            cache[log_otlp_endpoint] = app
        return app

    return get_app


@pytest.mark.parametrize(
    ("method", "path", "has_request_id"),
    [
        ("POST", "/v1/chat/completions", True),
        ("POST", "/v1-openai/chat/completions", True),
        ("POST", "/v1/rerank", True),
        ("GET", "/v1/models", False),
        ("GET", "/v2/models", False),
        ("POST", "/v1/not-an-inference-route", False),
    ],
)
def test_native_inference_request_id_on_entry(
    _native_middleware_apps, monkeypatch, method, path, has_request_id
):
    app = _native_middleware_apps()
    monkeypatch.setattr(app, "dependency_overrides", {})

    async def reject():
        raise HTTPException(status_code=401, detail="Authentication required")

    app.dependency_overrides[get_current_user] = reject
    response = TestClient(app).request(method, path, headers={"X-Request-Id": "client"})

    request_ids = response.headers.get_list("X-GPUStack-Request-Id")
    if has_request_id:
        assert response.status_code == 401
        assert len(request_ids) == 1
        assert UUID(request_ids[0]).version == 4
    else:
        assert request_ids == []


@pytest.mark.parametrize(
    "traceparent", [None, "invalid", "00-" + "a" * 32 + "-" + "b" * 16 + "-00"]
)
@pytest.mark.parametrize("log_export", [False, True])
def test_native_rejection_has_trace_and_access_log(
    _native_middleware_apps, monkeypatch, caplog, traceparent, log_export
):
    app = _native_middleware_apps(
        log_otlp_endpoint="http://collector/v1/logs" if log_export else None,
    )
    monkeypatch.setattr(app, "dependency_overrides", {})
    exporter = InMemorySpanExporter()
    provider = TracerProvider(shutdown_on_exit=False, sampler=ALWAYS_ON)
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(
        app.state, "inference_tracer", provider.get_tracer(__name__), raising=False
    )

    async def reject():
        raise HTTPException(status_code=401, detail="sensitive error message")

    app.dependency_overrides[get_current_user] = reject
    headers = {"Authorization": "sensitive credential", "tracestate": "vendor=secret"}
    if traceparent is not None:
        headers["traceparent"] = traceparent
    with caplog.at_level("INFO", logger="gpustack.inference.access"):
        response = TestClient(app).post(
            "/v1/chat/completions?secret=query",
            headers=headers,
            json={"secret": "body"},
        )
    assert response.status_code == 401
    (span,) = exporter.get_finished_spans()
    assert span.attributes["http.response.status_code"] == 401
    assert (
        span.attributes["gpustack.request_id"]
        == response.headers["X-GPUStack-Request-Id"]
    )
    if traceparent is not None and traceparent.startswith("00-"):
        assert span.context.trace_id != int("a" * 32, 16)
    assert span.parent is None
    assert span.context.trace_flags.sampled
    assert not span.context.trace_state
    assert not span.events
    assert "secret" not in str(dict(span.attributes))
    records = [r for r in caplog.records if r.name == "gpustack.inference.access"]
    assert len(records) == int(log_export)
    if log_export:
        (record,) = records
        assert record.trace_id == f"{span.context.trace_id:032x}"
        assert record.span_id == f"{span.context.span_id:016x}"
        assert record.trace_flags & 1
    provider.shutdown()


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v2/models"])
def test_unhandled_inference_error_correlates_response_log_and_trace(
    config, caplog, monkeypatch, path
):
    app = create_app(
        config.model_copy(
            update={
                "gateway_mode": GatewayModeEnum.disabled,
                "trace_otlp_endpoint": _TRACE_ENDPOINT,
                "log_otlp_endpoint": "http://collector/v1/logs",
            }
        )
    )
    assert Exception not in app.exception_handlers

    async def plugin_error(request, exc):
        return JSONResponse({"handled_by": "plugin"}, status_code=500)

    app.add_exception_handler(Exception, plugin_error)
    exporter = InMemorySpanExporter()
    provider = TracerProvider(shutdown_on_exit=False)
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    app.state.inference_tracer = provider.get_tracer(__name__)

    async def fail(self, request, call_next):
        raise RuntimeError("private details")

    monkeypatch.setattr(middlewares.ModelUsageMiddleware, "dispatch", fail)
    with caplog.at_level("INFO", logger="gpustack.inference.access"):
        response = TestClient(app, raise_server_exceptions=False).post(path)

    assert response.status_code == 500
    if path == "/v2/models":
        assert response.json() == {"handled_by": "plugin"}
        assert "X-GPUStack-Request-Id" not in response.headers
        assert not exporter.get_finished_spans()
        assert not [r for r in caplog.records if r.name == "gpustack.inference.access"]
        provider.shutdown()
        return
    assert response.text == "Internal Server Error"
    request_id = response.headers["X-GPUStack-Request-Id"]
    (record,) = [r for r in caplog.records if r.name == "gpustack.inference.access"]
    assert record.request_id == request_id
    assert record.response_code == 500
    (span,) = exporter.get_finished_spans()
    assert span.attributes["gpustack.request_id"] == request_id
    assert span.attributes["http.response.status_code"] == 500
    assert span.attributes["error.type"] == "RuntimeError"
    provider.shutdown()


@pytest.mark.parametrize(
    "gateway_mode", [GatewayModeEnum.disabled, GatewayModeEnum.embedded]
)
@pytest.mark.parametrize("trace_endpoint", [None, _TRACE_ENDPOINT])
@pytest.mark.parametrize(
    "log_endpoint", [None, "http://collector/v1/logs", "http://collector:4318"]
)
def test_inference_access_requires_native_observability(
    config, gateway_mode, trace_endpoint, log_endpoint, monkeypatch, caplog
):
    monkeypatch.delenv("GPUSTACK_RUN_DIR", raising=False)
    origin = "https://client.example.com"
    app = create_app(
        config.model_copy(
            update={
                "gateway_mode": gateway_mode,
                "enable_cors": True,
                "allow_origins": [origin],
                "trace_otlp_endpoint": trace_endpoint,
                "log_otlp_endpoint": log_endpoint,
            }
        )
    )

    async def reject():
        raise HTTPException(status_code=401, detail="Authentication required")

    app.dependency_overrides[get_current_user] = reject
    with caplog.at_level("INFO", logger="gpustack.inference.access"):
        response = TestClient(app).post(
            "/v1/chat/completions", headers={"Origin": origin}
        )

    assert response.status_code == 401
    assert response.headers["access-control-allow-origin"] == origin
    valid_logs = log_endpoint == "http://collector/v1/logs"
    enabled = gateway_mode == GatewayModeEnum.disabled and bool(
        trace_endpoint or valid_logs
    )
    exposed_headers = response.headers.get("access-control-expose-headers", "")
    assert ("x-gpustack-request-id" in exposed_headers.lower()) is enabled
    assert ("x-gpustack-request-id" in response.headers) is enabled
    assert Exception not in app.exception_handlers
    assert sum(r.name == "gpustack.inference.access" for r in caplog.records) == (
        gateway_mode == GatewayModeEnum.disabled and valid_logs
    )


@pytest.mark.asyncio
async def test_resolve_direct_consumer_org_returns_validated_id(monkeypatch):
    # A member acting in org 7 → validated current_principal_id → carried.
    _stub_tenant_context(monkeypatch, result=SimpleNamespace(current_principal_id=7))
    assert await middlewares._resolve_direct_consumer_org(_REQUEST, _USER, "7") == "7"


@pytest.mark.asyncio
async def test_resolve_direct_consumer_org_none_when_no_context(monkeypatch):
    # Admin with no effective org context → None → collector fallback applies.
    _stub_tenant_context(monkeypatch, result=SimpleNamespace(current_principal_id=None))
    assert await middlewares._resolve_direct_consumer_org(_REQUEST, _USER, "7") is None


@pytest.mark.asyncio
async def test_resolve_direct_consumer_org_nonexistent_id_dropped(monkeypatch):
    # A stale / spoofed id that doesn't resolve to a principal must NOT be
    # trusted — resolve_tenant_context raises NotFound, we swallow it and return
    # None so the FK can't be violated.
    _stub_tenant_context(
        monkeypatch, exc=NotFoundException(message="Organization 999999999 not found")
    )
    assert (
        await middlewares._resolve_direct_consumer_org(_REQUEST, _USER, "999999999")
        is None
    )


@pytest.mark.asyncio
async def test_resolve_direct_consumer_org_non_member_dropped(monkeypatch):
    # A real org the caller isn't a member of → Forbidden → dropped (no
    # mis-donation), falls back to the caller.
    _stub_tenant_context(
        monkeypatch, exc=ForbiddenException(message="Not a member of organization 7")
    )
    assert await middlewares._resolve_direct_consumer_org(_REQUEST, _USER, "7") is None


def test_native_requests_do_not_share_a_caller_selected_trace_id(
    _native_middleware_apps, monkeypatch
):
    app = _native_middleware_apps()
    monkeypatch.setattr(app, "dependency_overrides", {})
    exporter = InMemorySpanExporter()
    provider = TracerProvider(sampler=ALWAYS_ON, shutdown_on_exit=False)
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(
        app.state, "inference_tracer", provider.get_tracer("test"), raising=False
    )

    async def reject():
        raise HTTPException(status_code=401, detail="Unauthorized")

    app.dependency_overrides[get_current_user] = reject
    client = TestClient(app)
    for _ in range(2):
        assert (
            client.post(
                "/v1/chat/completions",
                json={},
                headers={
                    "traceparent": "00-" + "a" * 32 + "-" + "b" * 16 + "-00",
                },
            ).status_code
            == 401
        )
    spans = exporter.get_finished_spans()
    assert len(spans) == 2
    assert len({span.context.trace_id for span in spans}) == 2
    assert all(
        span.parent is None and span.context.trace_flags.sampled for span in spans
    )
    provider.shutdown()


def test_public_inference_keeps_baggage_while_restarting_trace_context():
    from gpustack.api.middlewares import InferenceAccessMiddleware

    app = FastAPI()
    app.add_middleware(InferenceAccessMiddleware, paths={"/v1/chat/completions"})

    @app.post("/v1/chat/completions")
    async def headers(request: Request):
        return {
            name: request.headers.get(name)
            for name in ("traceparent", "tracestate", "baggage")
        }

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            headers={
                "traceparent": "00-" + "a" * 32 + "-" + "b" * 16 + "-01",
                "tracestate": "vendor=value",
                "baggage": "region=test",
            },
        )
    assert response.json() == {
        "traceparent": None,
        "tracestate": None,
        "baggage": "region=test",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "started,error",
    [
        (True, RuntimeError),
        (True, OSError),
        (False, middlewares.ClientDisconnect),
        (False, asyncio.CancelledError),
    ],
)
async def test_inference_errors_do_not_send_another_response(started, error):
    messages = []

    async def fail(scope, receive, send):
        if started:
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send(
                {
                    "type": "http.response.body",
                    "body": b"data: token\n\n",
                    "more_body": True,
                }
            )
        raise error()

    async def send(message):
        messages.append(message)

    app = middlewares.InferenceAccessMiddleware(fail, paths={"/v1/chat/completions"})
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/v1/chat/completions",
        "headers": [],
        "app": SimpleNamespace(state=SimpleNamespace(inference_tracer=None)),
    }
    with pytest.raises(error):
        await app(scope, AsyncMock(), send)
    if started:
        assert [m["type"] for m in messages] == [
            "http.response.start",
            "http.response.body",
        ]
        assert messages[0]["status"] == 200
        assert messages[1]["more_body"] is True
    else:
        assert messages == []


@pytest.mark.asyncio
async def test_record_model_usage_supports_provider_route_without_local_model(
    monkeypatch,
):
    """External ModelProvider routes set request.state.model = None and populate
    provider metadata; record_model_usage must record provider metrics without
    dereferencing a missing Model instance."""
    from datetime import datetime, timezone
    from openai.types import CompletionUsage
    from gpustack.schemas.model_usage import OperationEnum

    captured = []

    async def _capture_metrics(metrics):
        captured.extend(metrics)

    monkeypatch.setattr(middlewares, "accumulate_gateway_metrics", _capture_metrics)

    req = SimpleNamespace(
        headers={},
        state=SimpleNamespace(
            user=SimpleNamespace(id=5),
            model=None,
            model_name="gemini-2.5-flash",
            model_route_id=42,
            provider_id=11,
            provider_name="gemini-gateway",
            provider_type="gemini",
            api_key=SimpleNamespace(access_key="ak_test"),
            start_time=datetime(2026, 11, 26, 0, 0, 0, tzinfo=timezone.utc),
        ),
    )
    usage = CompletionUsage(prompt_tokens=12, completion_tokens=8, total_tokens=20)

    await middlewares.record_model_usage(req, usage, OperationEnum.CHAT_COMPLETION)

    assert len(captured) == 1
    metric = captured[0]
    assert metric.model == "gemini-2.5-flash"
    assert metric.model_id is None
    assert metric.cluster_id is None
    assert metric.model_route_id == 42
    assert metric.provider_id == 11
    assert metric.provider_name == "gemini-gateway"
    assert metric.provider_type == "gemini"
    assert metric.input_token == 12
    assert metric.output_token == 8
    assert metric.total_token == 20


def test_extract_response_usage_falls_back_when_envelope_omits_id():
    """Third-party OpenAI-compatible providers that omit strict ChatCompletion
    fields (e.g. id) still have their usage object extracted."""
    from openai.types.chat import ChatCompletion

    usage = middlewares._extract_response_usage(
        ChatCompletion,
        {
            "choices": [],
            "usage": {"prompt_tokens": 4, "completion_tokens": 6, "total_tokens": 10},
        },
    )
    assert usage is not None
    assert usage.prompt_tokens == 4
    assert usage.completion_tokens == 6
    assert usage.total_tokens == 10


def test_extract_response_usage_returns_none_on_invalid_usage_dict(caplog):
    """Malformed or partial usage dicts log only the error class and return None."""
    from openai.types.chat import ChatCompletion

    usage = middlewares._extract_response_usage(
        ChatCompletion,
        {"choices": ["private-response-value"], "usage": {"prompt_tokens": 4}},
    )
    assert usage is None
    (record,) = (r for r in caplog.records if r.name == middlewares.__name__)
    assert "ValidationError" in record.getMessage()
    assert "private-response-value" not in record.getMessage()


def test_extract_response_usage_falls_back_when_schema_lacks_usage_attr():
    """Response models without a typed usage attribute still extract a valid
    provider usage block from the raw response dictionary."""
    from pydantic import BaseModel

    class _NoUsageResponse(BaseModel):
        text: str

    usage = middlewares._extract_response_usage(
        _NoUsageResponse,
        {
            "text": "hello",
            "usage": {"prompt_tokens": 3, "completion_tokens": 7, "total_tokens": 10},
        },
    )
    assert usage is not None
    assert usage.total_tokens == 10
