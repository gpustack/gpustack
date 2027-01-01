"""Unit tests for usage-attribution helpers in ``api/middlewares.py``.

Focus: the direct (cookie-authed) path's ``X-Organization-Id`` validation,
which guards ``consumer_principal_id`` against a spoofed / non-existent
principal id that would otherwise violate the FK and roll back the whole
usage flush batch.
"""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch
from uuid import UUID

import pytest
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.testclient import TestClient
from starlette.routing import request_response
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.sampling import ALWAYS_ON
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from gpustack.api import middlewares
from gpustack.api import auth
from gpustack.api.auth import GATEWAY_HOP_HEADER, get_current_user
from gpustack.api.exceptions import ForbiddenException, NotFoundException
from gpustack.logging import _ApplicationLogFormatter
from gpustack.schemas.config import GatewayModeEnum
from gpustack.server import app as server_app
from gpustack.server.app import create_app


@pytest.fixture(scope="module", autouse=True)
def _skip_bundled_ui():
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(server_app.ui, "register", lambda app: None)
        mp.setattr(server_app, "patch_docs", lambda *args: None)
        yield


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
    assert metric.upstream_response_id == "completion"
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

    async def fail(self, scope, receive, send):
        raise RuntimeError("private details")

    monkeypatch.setattr(middlewares.ModelUsageMiddleware, "__call__", fail)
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
    "gateway_mode",
    [
        GatewayModeEnum.disabled,
        GatewayModeEnum.embedded,
        GatewayModeEnum.incluster,
        GatewayModeEnum.external,
    ],
)
@pytest.mark.parametrize("trace_endpoint", [None, _TRACE_ENDPOINT])
@pytest.mark.parametrize(
    "log_endpoint", [None, "http://collector/v1/logs", "http://collector:4318"]
)
def test_inference_access_matches_observability_mode(
    config, gateway_mode, trace_endpoint, log_endpoint, monkeypatch, caplog
):
    monkeypatch.delenv("GPUSTACK_RUN_DIR", raising=False)
    origin = "https://client.example.com"
    cfg = config.model_copy(
        update={
            "gateway_mode": gateway_mode,
            "enable_cors": True,
            "allow_origins": [origin],
            "trace_otlp_endpoint": trace_endpoint,
            "log_otlp_endpoint": log_endpoint,
        }
    )
    app = create_app(cfg)
    app.state.server_config = cfg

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
    exposed_headers = response.headers.get("access-control-expose-headers", "")
    assert "x-gpustack-request-id" in exposed_headers.lower()
    assert response.headers.get("x-gpustack-request-id")
    assert Exception not in app.exception_handlers
    assert sum(r.name == "gpustack.inference.access" for r in caplog.records) == (
        gateway_mode == GatewayModeEnum.disabled and valid_logs
    )


@pytest.mark.parametrize(
    "gateway_mode",
    [
        GatewayModeEnum.embedded,
        GatewayModeEnum.incluster,
        GatewayModeEnum.external,
    ],
)
def test_gateway_fallthrough_records_request_id_without_tracing(
    config, gateway_mode, monkeypatch
):
    """Requests that fall through the gateway mirror ingress to the server API
    must carry X-GPUStack-Request-Id and persist the matching request_id on
    usage rows even when tracing and log export are disabled."""
    monkeypatch.delenv("GPUSTACK_RUN_DIR", raising=False)
    cfg = config.model_copy(
        update={
            "gateway_mode": gateway_mode,
            "disable_tracing": True,
            "trace_otlp_endpoint": None,
            "log_otlp_endpoint": None,
        }
    )
    app = create_app(cfg)
    app.state.server_config = cfg
    captured = []

    async def fake_accumulate(metrics):
        captured.extend(metrics)

    monkeypatch.setattr(middlewares, "accumulate_gateway_metrics", fake_accumulate)

    async def fake_proxy(request: Request):
        request.state.user = SimpleNamespace(id=7)
        request.state.model = SimpleNamespace(id=11, name="lab-qwen", cluster_id=1)
        request.state.model_route_id = 3
        request.state.stream = False
        return JSONResponse(
            {
                "id": "chatcmpl-test-123",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "lab-qwen",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "42"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 21,
                    "completion_tokens": 3,
                    "total_tokens": 24,
                },
            }
        )

    for route in app.router.routes:
        if getattr(route, "path", None) == "/v1/chat/completions":
            route.app = request_response(fake_proxy)
            break

    response = TestClient(app).post(
        "/v1/chat/completions",
        json={"model": "lab-qwen", "messages": [{"role": "user", "content": "hi"}]},
        headers={
            GATEWAY_HOP_HEADER: cfg.get_derived_gateway_hop_marker(),
            "X-Request-Id": "envoy-req-7348",
        },
    )

    assert response.status_code == 200
    assert response.headers["X-GPUStack-Request-Id"] == "envoy-req-7348"
    assert len(captured) == 1
    assert captured[0].request_id == "envoy-req-7348"
    assert captured[0].upstream_response_id == "chatcmpl-test-123"


def test_native_mode_preserves_client_request_id_when_observability_disabled(
    config, monkeypatch
):
    """In native mode with tracing and log export disabled, client X-Request-Id
    passes downstream untouched while each request still receives a unique
    server UUID in X-GPUStack-Request-Id and on its usage record."""
    monkeypatch.delenv("GPUSTACK_RUN_DIR", raising=False)
    cfg = config.model_copy(
        update={
            "gateway_mode": GatewayModeEnum.disabled,
            "disable_tracing": True,
            "trace_otlp_endpoint": None,
            "log_otlp_endpoint": None,
        }
    )
    app = create_app(cfg)
    app.state.server_config = cfg
    captured = []
    seen_headers = []

    async def fake_accumulate(metrics):
        captured.extend(metrics)

    monkeypatch.setattr(middlewares, "accumulate_gateway_metrics", fake_accumulate)

    async def fake_proxy(request: Request):
        seen_headers.append(
            (
                request.headers.get("x-request-id"),
                request.headers.get("x-gpustack-request-id"),
            )
        )
        request.state.user = SimpleNamespace(id=7)
        request.state.model = SimpleNamespace(id=11, name="lab-qwen", cluster_id=1)
        request.state.model_route_id = 3
        request.state.stream = False
        return JSONResponse(
            {
                "id": "chatcmpl-native",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "lab-qwen",
                "choices": [],
                "usage": {
                    "prompt_tokens": 5,
                    "completion_tokens": 2,
                    "total_tokens": 7,
                },
            }
        )

    for route in app.router.routes:
        if getattr(route, "path", None) == "/v1/chat/completions":
            route.app = request_response(fake_proxy)
            break

    client = TestClient(app)
    first = client.post(
        "/v1/chat/completions",
        json={"model": "lab-qwen", "messages": [{"role": "user", "content": "a"}]},
        headers={
            "X-Request-Id": "reused-client-id",
            "X-GPUStack-Request-Id": "spoofed-id",
        },
    )
    second = client.post(
        "/v1/chat/completions",
        json={"model": "lab-qwen", "messages": [{"role": "user", "content": "b"}]},
        headers={"X-Request-Id": "reused-client-id"},
    )

    assert first.status_code == 200
    assert second.status_code == 200
    assert seen_headers == [("reused-client-id", None), ("reused-client-id", None)]
    first_id = first.headers["X-GPUStack-Request-Id"]
    second_id = second.headers["X-GPUStack-Request-Id"]
    assert UUID(first_id).version == 4
    assert UUID(second_id).version == 4
    assert first_id != second_id
    assert [m.request_id for m in captured] == [first_id, second_id]


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        (["valid-marker"], True),
        (["wrong-marker"], False),
        ([""], False),
        ([], False),
        (["valid-marker", "valid-marker"], False),
    ],
)
def test_gateway_hop_marker_verifier(values, expected):
    cfg = SimpleNamespace(get_derived_gateway_hop_marker=lambda: "valid-marker")
    scope = {
        "type": "http",
        "headers": [
            (GATEWAY_HOP_HEADER.lower().encode(), value.encode()) for value in values
        ],
    }

    with patch.object(
        auth.hmac, "compare_digest", wraps=auth.hmac.compare_digest
    ) as compare:
        assert auth.is_trusted_gateway_hop(scope, cfg) is expected

    if len(values) == 1 and values[0]:
        compare.assert_called_once_with(values[0].encode("utf-8"), b"valid-marker")
    else:
        compare.assert_not_called()


@pytest.mark.parametrize("trusted", [False, True])
def test_gateway_hop_marker_is_stripped_before_handler(trusted):
    cfg = SimpleNamespace(get_derived_gateway_hop_marker=lambda: "valid-marker")
    app = FastAPI()
    app.state.server_config = cfg
    app.add_middleware(
        middlewares.InferenceAccessMiddleware,
        paths={"/v1/chat/completions"},
        gateway_downstream=True,
    )
    app.add_middleware(middlewares.GatewayHopMiddleware, cfg=cfg)

    @app.post("/v1/chat/completions")
    async def infer(request: Request):
        return JSONResponse(
            {
                "hop": request.headers.get(GATEWAY_HOP_HEADER),
                "traceparent": request.headers.get("traceparent"),
                "request_id": request.headers.get("X-Request-Id"),
            }
        )

    supplied_trace = f"00-{'a' * 32}-{'b' * 16}-01"
    response = TestClient(app).post(
        "/v1/chat/completions",
        headers={
            GATEWAY_HOP_HEADER: "valid-marker" if trusted else "wrong-marker",
            "traceparent": supplied_trace,
            "tracestate": "vendor=value",
            "baggage": "private=value",
            "X-Request-Id": "gateway-request-id",
        },
    )

    assert response.status_code == 200
    assert response.json()["hop"] is None
    assert response.json()["traceparent"] == (supplied_trace if trusted else None)
    if trusted:
        assert response.json()["request_id"] == "gateway-request-id"
        assert response.headers["X-GPUStack-Request-Id"] == "gateway-request-id"
    if not trusted:
        assert response.json()["request_id"] != "gateway-request-id"
        assert UUID(response.json()["request_id"]).version == 4
        assert (
            response.headers["X-GPUStack-Request-Id"] == response.json()["request_id"]
        )


def test_inference_gateway_trust_defaults_false_without_boundary_state():
    app = FastAPI()
    app.add_middleware(
        middlewares.InferenceAccessMiddleware,
        paths={"/v1/chat/completions"},
        gateway_downstream=True,
    )

    @app.post("/v1/chat/completions")
    async def infer(request: Request):
        return {
            "traceparent": request.headers.get("traceparent"),
            "request_id": request.headers.get("X-Request-Id"),
        }

    supplied_trace = f"00-{'a' * 32}-{'b' * 16}-01"
    response = TestClient(app).post(
        "/v1/chat/completions",
        headers={
            GATEWAY_HOP_HEADER: "valid-marker",
            "traceparent": supplied_trace,
            "X-Request-Id": "gateway-request-id",
        },
    )

    assert response.json()["traceparent"] is None
    assert response.json()["request_id"] != "gateway-request-id"
    assert UUID(response.json()["request_id"]).version == 4


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("values", "trusted"),
    [
        (["valid-marker"], True),
        (["wrong-marker"], False),
        ([""], False),
        ([], False),
        (["valid-marker", "valid-marker"], False),
    ],
)
async def test_gateway_hop_middleware_sets_trust_and_removes_all_markers(
    values, trusted
):
    observed = {}

    async def handler(scope, receive, send):
        observed.update(scope)

    cfg = SimpleNamespace(get_derived_gateway_hop_marker=lambda: "valid-marker")
    app = middlewares.GatewayHopMiddleware(handler, cfg=cfg)
    scope = {
        "type": "http",
        "headers": [
            (GATEWAY_HOP_HEADER.lower().encode(), value.encode()) for value in values
        ],
    }

    await app(scope, AsyncMock(), AsyncMock())

    assert observed["state"][middlewares.GATEWAY_HOP_TRUSTED_STATE] is trusted
    assert GATEWAY_HOP_HEADER.lower().encode() not in {
        name for name, _ in observed["headers"]
    }


@pytest.mark.asyncio
async def test_gateway_hop_middleware_strips_websocket_scope():
    observed = {}

    async def handler(scope, receive, send):
        observed.update(scope)

    cfg = SimpleNamespace(get_derived_gateway_hop_marker=lambda: "valid-marker")
    app = middlewares.GatewayHopMiddleware(handler, cfg=cfg)
    scope = {
        "type": "websocket",
        "headers": [(GATEWAY_HOP_HEADER.lower().encode(), b"valid-marker")],
    }

    await app(scope, AsyncMock(), AsyncMock())

    assert observed["state"][middlewares.GATEWAY_HOP_TRUSTED_STATE] is True
    assert observed["headers"] == []


@pytest.mark.parametrize(
    "gateway_mode",
    [
        GatewayModeEnum.embedded,
        GatewayModeEnum.incluster,
        GatewayModeEnum.external,
    ],
)
def test_gateway_hop_is_stripped_without_trace_export(config, gateway_mode):
    cfg = config.model_copy(
        update={"gateway_mode": gateway_mode, "trace_otlp_endpoint": None}
    )
    app = create_app(cfg)

    async def echo(request: Request):
        return {
            "hop": request.headers.get(GATEWAY_HOP_HEADER),
            "trusted": getattr(request.state, "gateway_hop_trusted", None),
        }

    app.add_api_route("/_test/gateway-hop", echo, methods=["GET"])
    app.add_api_route("/v1/chat/completions", echo, methods=["POST"])
    # Put the test inference handler before the product route with the same path.
    app.router.routes.insert(0, app.router.routes.pop())

    client = TestClient(app)
    headers = {GATEWAY_HOP_HEADER: cfg.get_derived_gateway_hop_marker()}
    get_response = client.get("/_test/gateway-hop", headers=headers)
    post_response = client.post("/v1/chat/completions", headers=headers)

    assert get_response.json() == {"hop": None, "trusted": True}
    assert post_response.json() == {"hop": None, "trusted": True}


def test_native_mode_leaves_gateway_hop_untouched(config):
    cfg = config.model_copy(
        update={
            "gateway_mode": GatewayModeEnum.disabled,
            "trace_otlp_endpoint": None,
        }
    )
    app = create_app(cfg)

    @app.get("/_test/gateway-hop")
    async def echo(request: Request):
        return {
            "hop": request.headers.get(GATEWAY_HOP_HEADER),
            "trusted": getattr(request.state, "gateway_hop_trusted", None),
        }

    response = TestClient(app).get(
        "/_test/gateway-hop", headers={GATEWAY_HOP_HEADER: "client-value"}
    )

    assert response.json() == {"hop": "client-value", "trusted": None}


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
async def test_gateway_inference_error_after_response_start(caplog):
    messages = []

    async def fail_mid_stream(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        raise RuntimeError("stream interrupted")

    async def send(message):
        messages.append(message)

    app = middlewares.InferenceAccessMiddleware(
        fail_mid_stream,
        paths={"/v1/chat/completions"},
        log_access=True,
        gateway_downstream=True,
    )
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/v1/chat/completions",
        "headers": [],
        "app": SimpleNamespace(state=SimpleNamespace(inference_tracer=None)),
    }
    with caplog.at_level("INFO", logger="gpustack.inference.access"):
        with pytest.raises(RuntimeError, match="stream interrupted"):
            await app(scope, AsyncMock(), send)

    assert [message["type"] for message in messages] == ["http.response.start"]
    assert messages[0]["status"] == 200
    assert middlewares.GPUSTACK_REQUEST_ID_HEADER.lower().encode() in {
        name.lower() for name, _ in messages[0]["headers"]
    }
    (record,) = [
        record
        for record in caplog.records
        if record.name == "gpustack.inference.access"
    ]
    assert record.response_code == 200


@pytest.mark.asyncio
async def test_request_time_middleware_reraises_after_response_started(caplog):
    messages = []

    async def fail_mid_stream(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        raise RuntimeError("stream interrupted")

    async def send(message):
        messages.append(message)

    app = middlewares.RequestTimeMiddleware(fail_mid_stream)
    scope = {"type": "http", "method": "GET", "path": "/v2/models", "headers": []}
    with caplog.at_level("ERROR", logger=middlewares.__name__):
        with pytest.raises(RuntimeError, match="stream interrupted"):
            await app(scope, AsyncMock(), send)

    assert len(messages) == 1
    assert messages[0]["type"] == "http.response.start"
    assert "start_time" in scope["state"]
    assert not [r for r in caplog.records if r.name == middlewares.__name__]


@pytest.mark.asyncio
async def test_model_usage_middleware_passes_through_non_inference_paths():
    observed_send = None

    async def inner(scope, receive, send):
        nonlocal observed_send
        observed_send = send

    async def send(message):
        pass

    app = middlewares.ModelUsageMiddleware(inner)
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/v2/usage/gateway-metrics",
        "headers": [],
    }
    await app(scope, AsyncMock(), send)

    assert observed_send is send


@pytest.fixture
def refresh_jwt_manager():
    from gpustack.security import JWTManager

    return JWTManager("test-secret-key-for-refresh-middleware-" + "x" * 32)


@pytest.fixture
def refresh_app(refresh_jwt_manager, monkeypatch):
    from fastapi import Response
    from gpustack.api.auth import SESSION_COOKIE_NAME
    from gpustack.schemas.principals import PrincipalType

    users = {
        1: SimpleNamespace(
            id=1,
            name="alice",
            kind=PrincipalType.USER,
            deleted_at=None,
            is_active=True,
        ),
        2: SimpleNamespace(
            id=2,
            name="bob",
            kind=PrincipalType.USER,
            deleted_at=None,
            is_active=True,
        ),
    }

    monkeypatch.setattr(
        middlewares.RevokedSessionService,
        "is_revoked",
        AsyncMock(return_value=False),
    )
    monkeypatch.setattr(
        middlewares.UserService,
        "get_by_id",
        AsyncMock(side_effect=lambda user_id: users.get(user_id)),
    )

    app = FastAPI()
    app.state.jwt_manager = refresh_jwt_manager
    app.add_middleware(middlewares.RefreshTokenMiddleware)

    @app.get("/ping")
    async def ping(request: Request):
        request.state.session_authenticated = True
        return {"ok": True}

    @app.get("/public")
    async def public_ping():
        return {"ok": True}

    @app.get("/status/{code}")
    async def status_endpoint(code: int, request: Request):
        request.state.session_authenticated = True
        return Response(status_code=code)

    @app.post("/auth/logout")
    async def auth_logout_without_cookie(request: Request):
        request.state.session_authenticated = True
        return {"ok": True}

    @app.post("/action/{action}")
    async def do_action(action: str, request: Request, response: Response):
        request.state.session_authenticated = True
        if action == "logout":
            response.delete_cookie(key=SESSION_COOKIE_NAME)
        elif action == "login_other_user":
            new_token = refresh_jwt_manager.create_jwt_token(username="bob", user_id=2)
            response.set_cookie(key=SESSION_COOKIE_NAME, value=new_token, httponly=True)
        else:
            response.set_cookie(key="theme", value="dark")
        return {"ok": True}

    return app


def _encode_jwt(jwt_manager, payload, *, algorithm=None):
    import jwt as pyjwt

    return pyjwt.encode(
        payload,
        jwt_manager.secret_key,
        algorithm=algorithm or jwt_manager.algorithm,
    )


@pytest.mark.parametrize(
    ("cookie_case", "expect_refresh"),
    [
        ("none", False),
        ("other_cookie", False),
        ("fresh", False),
        ("expiring", True),
        ("missing_uid", False),
        ("local_admin", False),
        ("expired", False),
        ("invalid", False),
        ("wrong_algorithm", False),
        ("missing_exp", False),
        ("missing_sub", False),
    ],
)
def test_refresh_token_middleware_refreshes_only_expiring_session_cookie(
    refresh_app, refresh_jwt_manager, cookie_case, expect_refresh
):
    import time as time_mod
    from gpustack.api.auth import SESSION_COOKIE_NAME
    from gpustack.security import LOCAL_ADMIN_JWT_PURPOSE

    now = int(time_mod.time())
    cookies = {}
    if cookie_case == "other_cookie":
        cookies["other"] = "value"
    elif cookie_case == "fresh":
        cookies[SESSION_COOKIE_NAME] = refresh_jwt_manager.create_jwt_token(
            username="alice", user_id=1
        )
    elif cookie_case == "expiring":
        cookies[SESSION_COOKIE_NAME] = _encode_jwt(
            refresh_jwt_manager, {"sub": "alice", "uid": 1, "exp": now + 5 * 60}
        )
    elif cookie_case == "missing_uid":
        cookies[SESSION_COOKIE_NAME] = _encode_jwt(
            refresh_jwt_manager, {"sub": "alice", "exp": now + 5 * 60}
        )
    elif cookie_case == "local_admin":
        cookies[SESSION_COOKIE_NAME] = _encode_jwt(
            refresh_jwt_manager,
            {
                "sub": "alice",
                "purpose": LOCAL_ADMIN_JWT_PURPOSE,
                "exp": now + 5 * 60,
            },
        )
    elif cookie_case == "expired":
        cookies[SESSION_COOKIE_NAME] = _encode_jwt(
            refresh_jwt_manager, {"sub": "alice", "uid": 1, "exp": now - 60}
        )
    elif cookie_case == "invalid":
        cookies[SESSION_COOKIE_NAME] = "not-a-jwt"
    elif cookie_case == "wrong_algorithm":
        cookies[SESSION_COOKIE_NAME] = _encode_jwt(
            refresh_jwt_manager,
            {"sub": "alice", "uid": 1, "exp": now + 5 * 60},
            algorithm="HS512",
        )
    elif cookie_case == "missing_exp":
        cookies[SESSION_COOKIE_NAME] = _encode_jwt(
            refresh_jwt_manager, {"sub": "alice", "uid": 1}
        )
    elif cookie_case == "missing_sub":
        cookies[SESSION_COOKIE_NAME] = _encode_jwt(
            refresh_jwt_manager, {"uid": 1, "exp": now + 5 * 60}
        )

    client = TestClient(refresh_app, cookies=cookies)
    response = client.get("/ping")
    assert response.status_code == 200
    set_cookie = response.headers.get("set-cookie", "")
    if expect_refresh:
        assert f"{SESSION_COOKIE_NAME}=" in set_cookie
        assert "httponly" in set_cookie.lower()
        assert "path=/" in set_cookie.lower()
    else:
        assert set_cookie == ""


@pytest.mark.parametrize("scheme", ["http", "https"])
def test_refresh_token_middleware_sets_secure_only_on_https(
    refresh_app, refresh_jwt_manager, scheme
):
    import time as time_mod
    from gpustack.api.auth import SESSION_COOKIE_NAME

    token = _encode_jwt(
        refresh_jwt_manager,
        {"sub": "alice", "uid": 1, "exp": int(time_mod.time()) + 5 * 60},
    )
    client = TestClient(
        refresh_app,
        base_url=f"{scheme}://testserver",
        cookies={SESSION_COOKIE_NAME: token},
    )
    response = client.get("/ping")
    assert response.status_code == 200
    set_cookie = response.headers.get("set-cookie", "").lower()
    assert f"{SESSION_COOKIE_NAME}=" in set_cookie
    assert ("; secure" in set_cookie) is (scheme == "https")


@pytest.mark.parametrize("action", ["logout", "login_other_user", "other_cookie"])
def test_refresh_token_middleware_does_not_override_endpoint_session_cookie(
    refresh_app, refresh_jwt_manager, action
):
    import time as time_mod
    from gpustack.api.auth import SESSION_COOKIE_NAME

    alice_expiring = _encode_jwt(
        refresh_jwt_manager,
        {"sub": "alice", "uid": 1, "exp": int(time_mod.time()) + 5 * 60},
    )
    client = TestClient(refresh_app, cookies={SESSION_COOKIE_NAME: alice_expiring})
    response = client.post(f"/action/{action}")
    assert response.status_code == 200

    session_cookies = [
        header
        for header in response.headers.get_list("set-cookie")
        if header.lstrip().startswith(f"{SESSION_COOKIE_NAME}=")
    ]
    assert len(session_cookies) == 1
    if action == "logout":
        assert "max-age=0" in session_cookies[0].lower()
    elif action == "login_other_user":
        token_val = session_cookies[0].split("=", 1)[1].split(";", 1)[0]
        assert refresh_jwt_manager.decode_jwt_token(token_val)["sub"] == "bob"
    else:
        token_val = session_cookies[0].split("=", 1)[1].split(";", 1)[0]
        assert refresh_jwt_manager.decode_jwt_token(token_val)["sub"] == "alice"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("remaining_at_entry", "expect_refresh"),
    [
        (10, False),
        (40, True),
    ],
)
async def test_refresh_token_middleware_evaluates_renewal_at_response_time(
    monkeypatch, remaining_at_entry, expect_refresh
):
    """Renewal eligibility must be evaluated when response headers are emitted,
    not at request entry, so long-running requests neither renew expired tokens
    nor miss renewal after entering the renewal window."""
    from datetime import timedelta
    from gpustack.api.auth import SESSION_COOKIE_NAME
    from gpustack.security import JWTManager

    jwt_manager = JWTManager(
        "test-secret-key-for-refresh-middleware-" + "x" * 32,
        expires_delta=timedelta(seconds=60),
    )
    now = 1_800_000_000.0
    token = _encode_jwt(
        jwt_manager,
        {"sub": "alice", "uid": 1, "exp": int(now + remaining_at_entry)},
    )

    real_decode = jwt_manager.decode_jwt_token

    def fake_decode(raw_token):
        import jwt as pyjwt

        payload = pyjwt.decode(
            raw_token,
            jwt_manager.secret_key,
            algorithms=[jwt_manager.algorithm],
            options={"verify_exp": False},
        )
        if payload["exp"] < now:
            raise pyjwt.ExpiredSignatureError("Token expired")
        return payload

    assert real_decode is not None
    monkeypatch.setattr(jwt_manager, "decode_jwt_token", fake_decode)
    monkeypatch.setattr(middlewares.time, "time", lambda: now)
    monkeypatch.setattr(
        middlewares.RevokedSessionService,
        "is_revoked",
        AsyncMock(return_value=False),
    )
    from gpustack.schemas.principals import PrincipalType

    monkeypatch.setattr(
        middlewares.UserService,
        "get_by_id",
        AsyncMock(
            return_value=SimpleNamespace(
                id=1,
                name="alice",
                kind=PrincipalType.USER,
                deleted_at=None,
                is_active=True,
            )
        ),
    )

    async def slow_endpoint(scope, receive, send):
        nonlocal now
        # Simulate a 25-second request before emitting response headers.
        now += 25.0
        scope.setdefault("state", {})["session_authenticated"] = True
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok", "more_body": False})

    sent = []

    async def send(message):
        sent.append(message)

    app = middlewares.RefreshTokenMiddleware(slow_endpoint)
    scope = {
        "type": "http",
        "method": "GET",
        "path": "/slow",
        "scheme": "https",
        "headers": [(b"cookie", f"{SESSION_COOKIE_NAME}={token}".encode("latin-1"))],
        "app": SimpleNamespace(state=SimpleNamespace(jwt_manager=jwt_manager)),
    }
    await app(scope, AsyncMock(), send)

    set_cookies = [
        value.decode("latin-1")
        for key, value in sent[0]["headers"]
        if key == b"set-cookie"
    ]
    assert bool(set_cookies) is expect_refresh


def test_refresh_token_middleware_preserves_sid(refresh_app, refresh_jwt_manager):
    import time as time_mod
    from gpustack.api.auth import SESSION_COOKIE_NAME

    expiring = _encode_jwt(
        refresh_jwt_manager,
        {
            "sub": "alice",
            "uid": 1,
            "sid": "session-id-preserve-123",
            "exp": int(time_mod.time()) + 5 * 60,
        },
    )
    client = TestClient(refresh_app, cookies={SESSION_COOKIE_NAME: expiring})
    response = client.get("/ping")
    assert response.status_code == 200
    refreshed_token = response.cookies[SESSION_COOKIE_NAME]
    decoded = refresh_jwt_manager.decode_jwt_token(refreshed_token)
    assert decoded["sub"] == "alice"
    assert decoded["uid"] == 1
    assert decoded["sid"] == "session-id-preserve-123"


@pytest.mark.parametrize("status_code", [401, 403, 500])
def test_refresh_token_middleware_skips_error_responses(
    refresh_app, refresh_jwt_manager, status_code
):
    import time as time_mod
    from gpustack.api.auth import SESSION_COOKIE_NAME

    expiring = _encode_jwt(
        refresh_jwt_manager,
        {
            "sub": "alice",
            "uid": 1,
            "sid": "sid-err",
            "exp": int(time_mod.time()) + 5 * 60,
        },
    )
    client = TestClient(refresh_app, cookies={SESSION_COOKIE_NAME: expiring})
    response = client.get(f"/status/{status_code}")
    assert response.status_code == status_code
    assert response.headers.get("set-cookie", "") == ""


def test_refresh_token_middleware_skips_unauthenticated_and_logout_paths(
    refresh_app, refresh_jwt_manager
):
    import time as time_mod
    from gpustack.api.auth import SESSION_COOKIE_NAME

    expiring = _encode_jwt(
        refresh_jwt_manager,
        {
            "sub": "alice",
            "uid": 1,
            "sid": "sid-pub",
            "exp": int(time_mod.time()) + 5 * 60,
        },
    )
    client = TestClient(refresh_app, cookies={SESSION_COOKIE_NAME: expiring})

    public_resp = client.get("/public")
    assert public_resp.status_code == 200
    assert public_resp.headers.get("set-cookie", "") == ""

    logout_resp = client.post("/auth/logout")
    assert logout_resp.status_code == 200
    assert logout_resp.headers.get("set-cookie", "") == ""


@pytest.mark.asyncio
async def test_model_usage_middleware_holds_non_streaming_response_until_recorded(
    monkeypatch,
):
    events = []

    async def fake_collect(metrics):
        events.append(("recorded", metrics[0].input_token, metrics[0].output_token))

    monkeypatch.setattr(middlewares, "accumulate_gateway_metrics", fake_collect)
    payload = {
        "id": "chatcmpl-1",
        "created": 0,
        "model": "qwen3",
        "object": "chat.completion",
        "choices": [],
        "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
    }
    raw = json.dumps(payload).encode()

    async def inner(scope, receive, send):
        scope["state"]["user"] = _USER
        scope["state"]["model"] = SimpleNamespace(id=1, name="qwen3")
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-type", b"application/json")],
            }
        )
        await send({"type": "http.response.body", "body": raw[:15], "more_body": True})
        await send({"type": "http.response.body", "body": raw[15:], "more_body": False})

    sent = []

    async def send(message):
        events.append((message["type"],))
        sent.append(message)

    app = middlewares.RequestTimeMiddleware(middlewares.ModelUsageMiddleware(inner))
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/v1/chat/completions",
        "headers": [],
    }
    await app(scope, AsyncMock(), send)

    assert events == [
        ("recorded", 12, 8),
        ("http.response.start",),
        ("http.response.body",),
    ]
    assert sent[0]["status"] == 200
    assert sent[1]["body"] == raw
    assert sent[1]["more_body"] is False


def test_model_usage_middleware_rewrites_sse_usage_chunk_with_rate_metrics(monkeypatch):
    collect = AsyncMock()
    monkeypatch.setattr(middlewares, "accumulate_gateway_metrics", collect)
    app = FastAPI()
    app.add_middleware(middlewares.ModelUsageMiddleware)
    app.add_middleware(middlewares.RequestTimeMiddleware)

    usage_chunk = {
        "id": "chatcmpl-stream",
        "created": 0,
        "model": "qwen3",
        "object": "chat.completion.chunk",
        "choices": [],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }
    sse = f"data: {json.dumps(usage_chunk)}\n\ndata: [DONE]\n\n"

    @app.post("/v1/chat/completions")
    async def infer(request: Request):
        request.state.stream = True
        request.state.user = _USER
        request.state.model = SimpleNamespace(id=42, name="qwen3")
        return StreamingResponse(iter([sse]), media_type="text/event-stream")

    response = TestClient(app).post("/v1/chat/completions")
    assert response.status_code == 200
    data_line = response.text.split("\n\n")[0].removeprefix("data: ")
    parsed = json.loads(data_line)
    assert "time_to_first_token_ms" in parsed["usage"]
    assert "time_per_output_token_ms" in parsed["usage"]
    assert "tokens_per_second" in parsed["usage"]
    collect.assert_awaited_once()


@pytest.mark.parametrize("status_code", [400, 502])
def test_model_usage_middleware_passes_non_200_through_without_recording(
    monkeypatch, status_code
):
    collect = AsyncMock()
    monkeypatch.setattr(middlewares, "accumulate_gateway_metrics", collect)
    app = FastAPI()
    app.add_middleware(middlewares.ModelUsageMiddleware)

    @app.post("/v1/chat/completions")
    async def fail():
        return JSONResponse({"error": "upstream failed"}, status_code=status_code)

    response = TestClient(app).post("/v1/chat/completions")
    assert response.status_code == status_code
    assert response.json() == {"error": "upstream failed"}
    collect.assert_not_awaited()


def test_model_usage_middleware_records_non_json_audio_speech_response(monkeypatch):
    from gpustack.schemas.model_usage import OperationEnum
    from fastapi.responses import Response

    collect = AsyncMock()
    monkeypatch.setattr(middlewares, "accumulate_gateway_metrics", collect)
    app = FastAPI()
    app.add_middleware(middlewares.ModelUsageMiddleware)
    app.add_middleware(middlewares.RequestTimeMiddleware)

    @app.post("/v1/audio/speech")
    async def tts(request: Request):
        request.state.user = _USER
        request.state.model = SimpleNamespace(id=9, name="tts-model")
        return Response(content=b"ID3-audio-bytes", media_type="audio/mpeg")

    response = TestClient(app).post("/v1/audio/speech")
    assert response.status_code == 200
    assert response.content == b"ID3-audio-bytes"
    collect.assert_awaited_once()
    (metric,) = collect.await_args.args[0]
    assert metric.operation == OperationEnum.AUDIO_SPEECH
    assert (metric.input_token, metric.output_token) == (0, 0)


@pytest.mark.parametrize(
    "first_token_logprob, first_top_logprobs",
    [
        pytest.param(-1.0, {"Hello": -1.0}, id="without-echo"),
        # The first prompt token has no preceding token to be scored against.
        pytest.param(None, None, id="with-echo"),
    ],
)
def test_model_usage_middleware_records_completion_with_logprobs(
    monkeypatch, first_token_logprob, first_top_logprobs
):
    from fastapi.responses import Response

    collect = AsyncMock()
    monkeypatch.setattr(middlewares, "accumulate_gateway_metrics", collect)
    app = FastAPI()
    app.add_middleware(middlewares.ModelUsageMiddleware)
    app.add_middleware(middlewares.RequestTimeMiddleware)
    payload = {
        "id": "cmpl-1",
        "created": 0,
        "model": "qwen3",
        "object": "text_completion",
        "choices": [
            {
                "index": 0,
                "text": "Hello world",
                "finish_reason": "length",
                "logprobs": {
                    "text_offset": [0, 5],
                    "tokens": ["Hello", " world"],
                    "token_logprobs": [first_token_logprob, -0.5],
                    "top_logprobs": [first_top_logprobs, {" world": -0.5}],
                },
            }
        ],
        "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
    }
    raw = json.dumps(payload).encode()

    @app.post("/v1/completions")
    async def complete(request: Request):
        request.state.user = _USER
        request.state.model = SimpleNamespace(id=1, name="qwen3")
        return Response(content=raw, media_type="application/json")

    response = TestClient(app).post("/v1/completions")
    assert response.status_code == 200
    assert response.content == raw
    collect.assert_awaited_once()
    (metric,) = collect.await_args.args[0]
    assert (metric.input_token, metric.output_token) == (2, 1)


@pytest.mark.parametrize(
    "document",
    [
        pytest.param({"document": {"text": "a", "multi_modal": None}}, id="text"),
        pytest.param(
            {
                "document": {
                    "text": None,
                    "multi_modal": [
                        {
                            "type": "image_url",
                            "image_url": {"url": "https://example.com/doc-1.png"},
                        }
                    ],
                }
            },
            id="multimodal",
        ),
        pytest.param({}, id="without-return-documents"),
    ],
)
def test_model_usage_middleware_records_rerank_documents(monkeypatch, document):
    from fastapi.responses import Response
    from gpustack.schemas.model_usage import OperationEnum

    collect = AsyncMock()
    monkeypatch.setattr(middlewares, "accumulate_gateway_metrics", collect)
    app = FastAPI()
    app.add_middleware(middlewares.ModelUsageMiddleware)
    app.add_middleware(middlewares.RequestTimeMiddleware)
    payload = {
        "id": "rerank-1",
        "model": "jina-reranker-m0",
        "usage": {"prompt_tokens": 7, "total_tokens": 7},
        "results": [{"index": 0, "relevance_score": 0.9, **document}],
    }
    raw = json.dumps(payload).encode()

    @app.post("/v1/rerank")
    async def rerank(request: Request):
        request.state.user = _USER
        request.state.model = SimpleNamespace(id=1, name="jina-reranker-m0")
        return Response(content=raw, media_type="application/json")

    response = TestClient(app).post("/v1/rerank")
    assert response.status_code == 200
    assert response.content == raw
    collect.assert_awaited_once()
    (metric,) = collect.await_args.args[0]
    assert metric.operation == OperationEnum.RERANK
    assert (metric.input_token, metric.output_token) == (7, 0)


@pytest.mark.asyncio
async def test_model_usage_middleware_skips_usage_when_content_type_missing(
    monkeypatch,
):
    collect = AsyncMock()
    monkeypatch.setattr(middlewares, "accumulate_gateway_metrics", collect)

    async def inner(scope, receive, send):
        scope["state"]["user"] = _USER
        scope["state"]["model"] = SimpleNamespace(id=9, name="tts-model")
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"raw", "more_body": False})

    sent = []

    async def send(message):
        sent.append(message)

    app = middlewares.RequestTimeMiddleware(middlewares.ModelUsageMiddleware(inner))
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/v1/audio/speech",
        "headers": [],
    }
    await app(scope, AsyncMock(), send)

    assert [m["type"] for m in sent] == ["http.response.start", "http.response.body"]
    assert sent[1]["body"] == b"raw"
    collect.assert_not_awaited()


@pytest.mark.asyncio
async def test_non_streaming_body_error_returns_structured_500_when_headers_buffered(
    caplog,
):
    """When ModelUsageMiddleware wraps RequestTimeMiddleware (as in app.py) and
    holds a non-streaming 200 start message, an error during body production
    must still produce RequestTimeMiddleware's structured JSON 500 and error log."""

    async def failing_body(scope, receive, send):
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-type", b"application/json")],
            }
        )
        await send({"type": "http.response.body", "body": b'{"par', "more_body": True})
        raise RuntimeError("backend failed mid-body")

    sent = []

    async def send(message):
        sent.append(message)

    # Same nesting as gpustack/server/app.py: ModelUsageMiddleware outer,
    # RequestTimeMiddleware inner.
    app = middlewares.ModelUsageMiddleware(
        middlewares.RequestTimeMiddleware(failing_body)
    )
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/v1/chat/completions",
        "headers": [],
    }
    with caplog.at_level("ERROR", logger=middlewares.__name__):
        await app(scope, AsyncMock(), send)

    assert [m["type"] for m in sent] == ["http.response.start", "http.response.body"]
    assert sent[0]["status"] == 500
    body = json.loads(sent[1]["body"])
    assert body["code"] == 500
    assert "backend failed mid-body" in body["message"]
    assert "POST /v1/chat/completions" in caplog.text


@pytest.mark.asyncio
async def test_model_usage_middleware_flushes_start_before_pathsend(monkeypatch):
    collect = AsyncMock()
    monkeypatch.setattr(middlewares, "accumulate_gateway_metrics", collect)

    async def send_file(scope, receive, send):
        scope["state"]["user"] = _USER
        scope["state"]["model"] = SimpleNamespace(id=9, name="tts-model")
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-type", b"audio/mpeg")],
            }
        )
        await send({"type": "http.response.pathsend", "path": "/tmp/audio.mp3"})

    sent = []

    async def send(message):
        sent.append(message)

    app = middlewares.RequestTimeMiddleware(middlewares.ModelUsageMiddleware(send_file))
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/v1/audio/speech",
        "headers": [],
    }
    await app(scope, AsyncMock(), send)

    assert [m["type"] for m in sent] == [
        "http.response.start",
        "http.response.pathsend",
    ]
    collect.assert_awaited_once()


def _chat_chunk_line(content, *, finish_reason=None, usage=None):
    chunk = {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "m",
        "choices": [
            {
                "index": 0,
                "delta": {"content": content},
                "finish_reason": finish_reason,
            }
        ],
    }
    if usage is not None:
        chunk["usage"] = usage
    return f"data: {json.dumps(chunk)}\n\n".encode()


async def _process_chat_chunk(raw):
    from datetime import datetime, timezone

    from openai.types.chat import ChatCompletionChunk

    from gpustack.schemas.model_usage import OperationEnum

    request = SimpleNamespace(
        state=SimpleNamespace(start_time=datetime.now(timezone.utc))
    )
    out = b"".join(
        [
            part
            async for part in middlewares.process_chunk(
                raw, request, ChatCompletionChunk, OperationEnum.CHAT_COMPLETION
            )
        ]
    )
    return request, out


@pytest.mark.asyncio
async def test_stream_chunk_quoting_done_sentinel_is_forwarded():
    raw = _chat_chunk_line("The stream ends with `data: [DONE]`.")

    request, out = await _process_chat_chunk(raw)

    assert out == raw
    assert not getattr(request.state, "stream_done", False)


@pytest.mark.asyncio
async def test_stream_usage_chunk_quoting_data_field_is_recorded(monkeypatch):
    record = AsyncMock()
    monkeypatch.setattr(middlewares, "record_model_usage", record)
    usage = {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
    raw = _chat_chunk_line("prefix data: suffix", finish_reason="stop", usage=usage)

    _, out = await _process_chat_chunk(raw)

    record.assert_awaited_once()
    assert record.await_args.args[1].total_tokens == 5
    payload = json.loads(out.decode().removeprefix("data: "))
    assert payload["choices"][0]["delta"]["content"] == "prefix data: suffix"
