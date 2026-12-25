"""OTLP forwarding over the authenticated Worker and Server paths."""

import asyncio
import gzip
from threading import Lock
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import aiohttp
import grpc
from fastapi import FastAPI
from fastapi.testclient import TestClient
import httpx
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceRequest,
    ExportTraceServiceResponse,
)
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
import pytest

from gpustack.api import exceptions
from gpustack.api.auth import get_current_user
from gpustack.observability import trace_proxy, trace_search
from gpustack.observability.trace_proxy import (
    _OTLP_EXPORT_METHOD,
    LocalOTLPTraceProxy,
    TRACE_TOKEN_HEADER,
    trace_token,
    authorize_local_traces,
)

from gpustack.routes import request_traces as trace_routes
from gpustack.schemas.principals import PrincipalType
from tests.observability.test_trace_search import _otlp_batch

_WORKER_HEADERS = {"Authorization": "Bearer worker-secret"}
_PLATFORM_HEADERS = {TRACE_TOKEN_HEADER: trace_token(_WORKER_HEADERS)}


@pytest.fixture
def trace_db_session(monkeypatch):
    session = MagicMock()
    session.__aenter__.return_value = session
    monkeypatch.setattr(trace_routes, "async_session", MagicMock(return_value=session))
    return session


def _make_ingest_app(monkeypatch, ingest_url, tempo_response):
    monkeypatch.setattr(
        trace_routes,
        "get_global_config",
        lambda: SimpleNamespace(get_trace_ingest_url=lambda: ingest_url),
    )
    app = FastAPI()
    app.add_api_route(
        "/v2/traces/otlp", trace_routes.ingest_worker_traces, methods=["POST"]
    )
    worker = SimpleNamespace(id=1, cluster_id=3)
    app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(
        worker=worker, kind=PrincipalType.SYSTEM
    )
    exceptions.register_handlers(app)
    session = MagicMock()
    session.post.return_value.__aenter__.return_value = tempo_response
    app.state.tempo_ingest_client = session
    return app, session


def _tempo_response(status=200, body=b"", content_type="application/x-protobuf"):
    async def read():
        return body

    return SimpleNamespace(
        status=status,
        read=read,
        headers={"Content-Type": content_type},
    )


def test_local_otlp_trace_proxy_forwards_grpc_spans_to_authenticated_server(
    monkeypatch, trace_db_session
):
    forwarded = []
    app, session = _make_ingest_app(
        monkeypatch,
        "http://127.0.0.1:4318/v1/traces",
        _tempo_response(status=200, body=b""),
    )

    instance = SimpleNamespace(
        id=7, worker_id=1, cluster_id=3, model_id=42, deleted_at=None
    )
    monkeypatch.setattr(
        trace_routes.ModelInstance, "all_by_ids", AsyncMock(return_value=[instance])
    )
    with TestClient(app) as server_client:
        real_post = server_client.post

        def capture_post(url, **kwargs):
            forwarded.append((url, kwargs.get("headers", {})))
            return real_post(url, **kwargs)

        transport_client = SimpleNamespace(post=capture_post)
        proxy = LocalOTLPTraceProxy(
            server_url="http://testserver",
            headers={"Authorization": "Bearer worker-secret"},
            client=transport_client,
        )
        endpoint = proxy.start()
        try:
            provider = TracerProvider(
                resource=Resource.create(
                    {
                        "service.name": "vllm",
                        "gpustack.model_id": "42",
                        "gpustack.engine_instance_id": "7",
                    }
                )
            )
            provider.add_span_processor(
                SimpleSpanProcessor(
                    OTLPSpanExporter(
                        endpoint=endpoint,
                        insecure=True,
                        headers={
                            TRACE_TOKEN_HEADER: trace_token(_WORKER_HEADERS, 42, 7)
                        },
                    )
                )
            )
            tracer = provider.get_tracer(__name__)
            with tracer.start_as_current_span("llm_request"):
                pass
            provider.force_flush()
            provider.shutdown()
        finally:
            proxy.stop()

    assert len(forwarded) == 1
    assert forwarded[0][0] == "http://testserver/v2/traces/otlp"
    assert forwarded[0][1]["Authorization"] == "Bearer worker-secret"
    assert forwarded[0][1]["Content-Type"] == "application/x-protobuf"
    session.post.assert_called_once()
    call_args, call_kwargs = session.post.call_args
    assert call_args == ("http://127.0.0.1:4318/v1/traces",)
    assert call_kwargs["headers"] == {"Content-Type": "application/x-protobuf"}
    assert b"llm_request" in call_kwargs["data"]


@pytest.mark.parametrize(
    "content_type, encoding, body, expected_status",
    [
        ("application/x-protobuf", "", b"invalid", 400),
        ("application/x-protobuf", "gzip", b"invalid", 400),
        (
            "application/x-protobuf",
            "gzip",
            gzip.compress(bytes(4 * 1024 * 1024 + 1)),
            413,
        ),
        ("application/json", "", b"{}", 415),
        ("application/x-protobuf", "br", b"abc", 415),
        ("application/x-protobuf", "", b"x" * (4 * 1024 * 1024 + 1), 413),
    ],
    ids=[
        "invalid_proto",
        "invalid_gzip",
        "inflated_size",
        "non_protobuf",
        "unsupported_encoding",
        "too_large",
    ],
)
def test_ingest_worker_traces_validates_headers_and_size(
    monkeypatch, content_type, encoding, body, expected_status
):
    app, session = _make_ingest_app(
        monkeypatch, "http://127.0.0.1:4318/v1/traces", _tempo_response()
    )
    headers = {"Content-Type": content_type}
    if encoding:
        headers["Content-Encoding"] = encoding

    with TestClient(app) as client:
        response = client.post("/v2/traces/otlp", content=body, headers=headers)

    assert response.status_code == expected_status
    session.post.assert_not_called()


@pytest.mark.parametrize(
    "service,model_id,instance_ids,status,rejected",
    [
        ("gpustack.worker", 42, [8], 200, 0),  # Subordinate Worker.
        ("sglang", 42, [8], 200, 0),
        ("gpustack.worker", 43, [9], 403, 0),  # Another cluster's Worker.
        ("vllm", 43, [9], 403, 0),
        ("gpustack.worker", 43, [7], 403, 0),  # Wrong model.
        ("vllm", 42, [10], 403, 0),  # Stale assignment from another cluster.
        ("vllm", 42, [11], 200, 1),  # Soft-deleted.
        ("sglang", 42, [999], 200, 1),  # Missing from the database.
        ("gpustack.worker", 42, [12], 200, 1),  # Reassigned within the cluster.
        ("vllm", 42, [12], 200, 1),
        ("vllm", 42, [11, 12, 12, 999], 200, 4),  # Count spans, not instances.
        ("gpustack.worker", 42, [None], 403, 0),
        ("gpustack.worker", None, [None], 403, 0),
        ("vllm", None, [7], 403, 0),
        ("gpustack.server", 42, [7], 403, 0),
        ("gpustack.higress", 42, [7], 403, 0),
    ],
)
@pytest.mark.parametrize("with_assigned", [False, True], ids=["alone", "mixed"])
def test_ingest_authorizes_every_workload_before_forwarding(
    monkeypatch,
    trace_db_session,
    service,
    model_id,
    instance_ids,
    status,
    rejected,
    with_assigned,
):
    app, tempo = _make_ingest_app(monkeypatch, "http://tempo", _tempo_response())
    instances = [
        SimpleNamespace(id=7, worker_id=1, cluster_id=3, model_id=42, deleted_at=None),
        SimpleNamespace(
            deleted_at=None,
            id=8,
            worker_id=2,
            cluster_id=3,
            model_id=42,
            distributed_servers=SimpleNamespace(
                subordinate_workers=[SimpleNamespace(worker_id=1)]
            ),
        ),
        SimpleNamespace(
            id=9,
            worker_id=2,
            cluster_id=4,
            model_id=43,
            deleted_at=None,
            owner_principal_id=99,
        ),
        SimpleNamespace(id=10, worker_id=1, cluster_id=4, model_id=42, deleted_at=None),
        SimpleNamespace(
            id=11, worker_id=1, cluster_id=3, model_id=42, deleted_at=object()
        ),
        SimpleNamespace(id=12, worker_id=2, cluster_id=3, model_id=42, deleted_at=None),
    ]
    lookup = AsyncMock(
        side_effect=lambda session, ids: [i for i in instances if i.id in ids]
    )
    monkeypatch.setattr(trace_routes.ModelInstance, "all_by_ids", lookup)
    batch = ExportTraceServiceRequest()
    spans = [(service, model_id, instance_id) for instance_id in instance_ids]
    if with_assigned:
        spans.insert(0, ("gpustack.worker", 42, 7))
    for name, model, instance in spans:
        group = batch.resource_spans.add()
        resource = group.resource.attributes
        resource.add(key="service.name").value.string_value = name
        span = group.scope_spans.add().spans.add()
        if name == "gpustack.worker":
            if model is not None:
                span.attributes.add(key="gpustack.model_id").value.int_value = model
            if instance is not None:
                span.attributes.add(
                    key="gpustack.model_instance_id"
                ).value.int_value = instance
        else:
            if model is not None:
                resource.add(key="gpustack.model_id").value.string_value = str(model)
            if instance is not None:
                resource.add(key="gpustack.engine_instance_id").value.string_value = (
                    str(instance)
                )
    body = gzip.compress(batch.SerializeToString())
    index = app.state.trace_index = AsyncMock()
    with TestClient(app) as client:
        response = client.post(
            "/v2/traces/otlp",
            content=body,
            headers={
                "Content-Type": "application/x-protobuf",
                "Content-Encoding": "gzip",
            },
        )
    assert response.status_code == status
    if status != 200:
        tempo.post.assert_not_called()
        index.accept.assert_not_awaited()
        return

    lookup.assert_awaited_once_with(trace_db_session, sorted({i for _, _, i in spans}))
    assert response.headers["content-type"] == "application/x-protobuf"
    result = ExportTraceServiceResponse.FromString(response.content)
    assert result.partial_success.rejected_spans == rejected
    if not rejected:
        assert tempo.post.call_args.kwargs["data"] == body
        index.accept.assert_awaited_once()
        assert index.accept.await_args.args[0] == batch
    elif with_assigned:
        accepted = ExportTraceServiceRequest.FromString(
            tempo.post.call_args.kwargs["data"]
        )
        assert index.accept.await_args.args[0] == accepted
        assert list(accepted.resource_spans) == [batch.resource_spans[0]]
        assert "Content-Encoding" not in tempo.post.call_args.kwargs["headers"]
    else:
        assert result.partial_success.error_message
        tempo.post.assert_not_called()
        index.accept.assert_not_awaited()


def _engine_trace_batch(*instance_ids):
    batch = ExportTraceServiceRequest()
    for instance_id in instance_ids:
        group = batch.resource_spans.add()
        attributes = group.resource.attributes
        attributes.add(key="service.name").value.string_value = "vllm"
        attributes.add(key="gpustack.model_id").value.string_value = "42"
        attributes.add(key="gpustack.engine_instance_id").value.string_value = str(
            instance_id
        )
        group.scope_spans.add().spans.add()
    return batch.SerializeToString()


@pytest.mark.asyncio
async def test_ingest_keeps_session_open_only_for_assignment_lookup(
    monkeypatch, trace_db_session
):
    app, tempo = _make_ingest_app(monkeypatch, "http://tempo", _tempo_response())
    waiting = asyncio.Queue()
    resume = asyncio.Event()

    async def pause(stage):
        waiting.put_nowait(stage)
        await resume.wait()
        resume.clear()

    async def request_body():
        await pause("body")
        yield _engine_trace_batch(7, 8)

    async def wait_for_cpu():
        await pause("cpu")

    async def tempo_read():
        await pause("tempo")
        return b""

    async def lookup(session, ids):
        trace_db_session.__aenter__.assert_awaited_once()
        trace_db_session.__aexit__.assert_not_awaited()
        assert session is trace_db_session
        assert ids == [7, 8]
        return [
            SimpleNamespace(
                id=7, worker_id=1, cluster_id=3, model_id=42, deleted_at=None
            )
        ]

    monkeypatch.setattr(trace_routes.ModelInstance, "all_by_ids", lookup)
    app.state.trace_ingest_limiter = MagicMock()
    app.state.trace_ingest_limiter.__aenter__.side_effect = wait_for_cpu
    tempo.post.return_value.__aenter__.return_value.read = tempo_read
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        request = asyncio.create_task(
            client.post(
                "/v2/traces/otlp",
                content=request_body(),
                headers={"Content-Type": "application/x-protobuf"},
            )
        )
        try:
            for stage, sessions in [("body", 0), ("cpu", 0), ("cpu", 1), ("tempo", 1)]:
                assert await asyncio.wait_for(waiting.get(), timeout=2) == stage
                assert trace_db_session.__aenter__.await_count == sessions
                assert trace_db_session.__aexit__.await_count == sessions
                resume.set()
            response = await asyncio.wait_for(request, timeout=2)
        finally:
            if not request.done():
                request.cancel()
            await asyncio.gather(request, return_exceptions=True)

    assert response.status_code == 200
    assert tempo.post.call_args.kwargs["data"] == _engine_trace_batch(7)


@pytest.mark.asyncio
async def test_ingest_closes_assignment_session_if_lookup_fails(
    monkeypatch, trace_db_session
):
    lookup_error = RuntimeError("lookup failed")
    monkeypatch.setattr(
        trace_routes.ModelInstance, "all_by_ids", AsyncMock(side_effect=lookup_error)
    )
    app, tempo = _make_ingest_app(monkeypatch, "http://tempo", _tempo_response())
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        with pytest.raises(RuntimeError, match="lookup failed"):
            await client.post(
                "/v2/traces/otlp",
                content=_engine_trace_batch(7),
                headers={"Content-Type": "application/x-protobuf"},
            )

    trace_db_session.__aenter__.assert_awaited_once()
    trace_db_session.__aexit__.assert_awaited_once()
    assert trace_db_session.__aexit__.await_args.args[1] is lookup_error
    tempo.post.assert_not_called()


def test_ingest_requires_a_bound_worker(monkeypatch):
    app, tempo = _make_ingest_app(monkeypatch, "http://tempo", _tempo_response())
    app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(
        worker=None, is_admin=True, kind=PrincipalType.USER
    )
    with TestClient(app) as client:
        response = client.post(
            "/v2/traces/otlp",
            content=b"",
            headers={"Content-Type": "application/x-protobuf"},
        )
    assert response.status_code == 403
    tempo.post.assert_not_called()


def test_ingest_worker_traces_returns_503_when_disabled_or_tempo_unreachable(
    monkeypatch,
):
    app, session = _make_ingest_app(monkeypatch, None, _tempo_response())
    with TestClient(app) as client:
        response = client.post(
            "/v2/traces/otlp",
            content=b"",
            headers={"Content-Type": "application/x-protobuf"},
        )
    assert response.status_code == 503

    monkeypatch.setattr(
        trace_routes,
        "get_global_config",
        lambda: SimpleNamespace(
            get_trace_ingest_url=lambda: "http://127.0.0.1:4318/v1/traces"
        ),
    )
    session.post.return_value.__aenter__.side_effect = aiohttp.ClientError("down")
    with TestClient(app) as client:
        response = client.post(
            "/v2/traces/otlp",
            content=b"",
            headers={"Content-Type": "application/x-protobuf"},
        )
    assert response.status_code == 503


def test_local_otlp_trace_proxy_propagates_server_errors_without_crashing():
    def failing_post(_url, **_kwargs):
        raise httpx.ConnectError("server down")

    proxy = LocalOTLPTraceProxy(
        server_url="http://testserver",
        headers={"Authorization": "Bearer worker-secret"},
        client=SimpleNamespace(post=failing_post),
    )
    endpoint = proxy.start()
    try:
        exporter = OTLPSpanExporter(
            endpoint=endpoint, insecure=True, headers=_PLATFORM_HEADERS
        )
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        with provider.get_tracer(__name__).start_as_current_span("failed_span"):
            pass
        provider.shutdown()
    finally:
        proxy.stop()


def test_trace_ingest_route_is_restricted_to_worker_principal():
    from gpustack.routes import routes

    assert ("POST", trace_routes.ingest_worker_traces) in routes.SYSTEM_ROUTES
    worker_routes = {
        (tuple(sorted(route.methods)), route.path, route.endpoint)
        for route in routes.worker_client_router.routes
    }
    assert (
        ("POST",),
        "/traces/otlp",
        trace_routes.ingest_worker_traces,
    ) in worker_routes


@pytest.mark.parametrize(
    "http_status, expected_grpc_status",
    [
        (400, "INVALID_ARGUMENT"),
        (401, "PERMISSION_DENIED"),
        (403, "PERMISSION_DENIED"),
        (413, "RESOURCE_EXHAUSTED"),
        (415, "INVALID_ARGUMENT"),
        (503, "UNAVAILABLE"),
    ],
)
def test_local_otlp_trace_proxy_maps_http_errors_to_grpc_status(
    http_status, expected_grpc_status
):
    aborted = []

    class _Context:
        def invocation_metadata(self):
            return list(_PLATFORM_HEADERS.items())

        def abort(self, code, details):
            aborted.append((code, details))
            raise grpc.RpcError()

    proxy = LocalOTLPTraceProxy(
        server_url="http://testserver",
        headers={"Authorization": "Bearer worker-secret"},
        client=SimpleNamespace(
            post=lambda _url, **_kwargs: SimpleNamespace(
                status_code=http_status, content=b""
            )
        ),
    )
    with pytest.raises(grpc.RpcError):
        proxy._export(b"proto", _Context())

    assert len(aborted) == 1
    assert aborted[0][0] == getattr(grpc.StatusCode, expected_grpc_status)


def test_local_otlp_trace_proxy_drains_exports_before_closing_client(monkeypatch):
    events = []
    fake_event = SimpleNamespace(wait=lambda: events.append("server_waited"))
    fake_server = SimpleNamespace(
        add_generic_rpc_handlers=lambda _handlers: None,
        add_insecure_port=lambda _addr: 49152,
        start=lambda: events.append("server_started"),
        stop=lambda grace=1: (events.append("server_stopping"), fake_event)[1],
    )
    fake_client = SimpleNamespace(close=lambda: events.append("client_closed"))
    executor = SimpleNamespace(
        shutdown=lambda *, wait, cancel_futures: events.append(
            ("exports_drained", wait, cancel_futures)
        )
    )
    monkeypatch.setattr(
        "gpustack.observability.trace_proxy.futures.ThreadPoolExecutor",
        lambda *a, **kw: executor,
    )
    monkeypatch.setattr(
        "gpustack.observability.trace_proxy.grpc.server", lambda *a, **kw: fake_server
    )
    monkeypatch.setattr(
        "gpustack.observability.trace_proxy.httpx.Client", lambda *a, **kw: fake_client
    )

    proxy = LocalOTLPTraceProxy(
        server_url="http://testserver",
        headers={"Authorization": "Bearer worker-secret"},
    )
    assert proxy.start() == "127.0.0.1:49152"
    proxy.stop()

    assert events == [
        "server_started",
        "server_stopping",
        "server_waited",
        ("exports_drained", True, True),
        "client_closed",
    ]


def test_local_otlp_trace_proxy_does_not_create_client_when_bind_fails(monkeypatch):
    created = []
    fake_server = SimpleNamespace(
        add_generic_rpc_handlers=lambda _handlers: None,
        add_insecure_port=lambda _addr: 0,
        stop=MagicMock(),
    )
    monkeypatch.setattr(
        "gpustack.observability.trace_proxy.grpc.server", lambda *a, **kw: fake_server
    )
    monkeypatch.setattr(
        "gpustack.observability.trace_proxy.httpx.Client",
        lambda *a, **kw: created.append(True),
    )

    proxy = LocalOTLPTraceProxy(
        server_url="http://testserver",
        headers={"Authorization": "Bearer worker-secret"},
    )
    with pytest.raises(RuntimeError, match="Failed to bind"):
        proxy.start()
    assert not created


@pytest.mark.parametrize("owns_client", [True, False])
def test_local_otlp_trace_proxy_cleans_up_after_start_failure(monkeypatch, owns_client):
    server = MagicMock()
    server.add_insecure_port.return_value = 49152
    server.start.side_effect = RuntimeError("gRPC startup failed")
    client = MagicMock()
    monkeypatch.setattr(
        "gpustack.observability.trace_proxy.grpc.server", lambda *a, **kw: server
    )
    monkeypatch.setattr(
        "gpustack.observability.trace_proxy.httpx.Client", lambda *a, **kw: client
    )
    proxy = LocalOTLPTraceProxy(
        server_url="http://testserver",
        headers={"Authorization": "Bearer worker-secret"},
        client=None if owns_client else client,
    )

    with pytest.raises(RuntimeError, match="gRPC startup failed"):
        proxy.start()

    assert proxy.endpoint is None
    server.stop.assert_called_once()
    assert client.close.call_count == int(owns_client)


def test_worker_reuses_trace_proxy_port_after_restart(monkeypatch, tmp_path):
    from gpustack.worker.worker import Worker

    server = MagicMock()
    monkeypatch.setattr(
        "gpustack.observability.trace_proxy.grpc.server", lambda *a, **kw: server
    )
    monkeypatch.setattr("gpustack.observability.trace_proxy.httpx.Client", MagicMock())

    for configured, port in [(None, 0), (None, 49152), (45123, 45123)]:
        server.add_insecure_port.return_value = port or 49152
        worker = Worker.__new__(Worker)
        worker._trace_proxy_lock = Lock()
        worker._config = SimpleNamespace(
            data_dir=str(tmp_path),
            disable_tracing=False,
            trace_otlp_endpoint=None,
            use_builtin_tempo=lambda: False,
            get_server_url=lambda: "http://testserver",
            get_trace_tls_dir=lambda: None,
            _local_trace_proxy_endpoint=None,
            worker_trace_proxy_port=configured,
        )
        worker._clientset = SimpleNamespace(headers={})
        worker._worker_manager = SimpleNamespace(trace_proxy_enabled=True)
        worker._trace_proxy = None

        try:
            worker._start_trace_proxy_if_needed()
            server.add_insecure_port.assert_called_with(f"127.0.0.1:{port}")
            assert (
                worker._config._local_trace_proxy_endpoint
                == f"127.0.0.1:{port or 49152}"
            )
        finally:
            worker._stop_trace_proxy()


@pytest.mark.asyncio
async def test_ingest_decodes_off_event_loop(monkeypatch):
    import threading

    loop_thread = threading.get_ident()
    decode = trace_routes._decode_trace_batch
    decoded = []

    def checked_decode(*args):
        decoded.append(threading.get_ident())
        return decode(*args)

    monkeypatch.setattr(trace_routes, "_decode_trace_batch", checked_decode)
    assert await trace_routes._authorize_trace_batch(
        b"", "", SimpleNamespace(id=1, cluster_id=3)
    ) == (b"", "", 0, ExportTraceServiceRequest())
    assert decoded and decoded[0] != loop_thread


@pytest.mark.parametrize(
    "attack",
    [
        "anonymous",
        "other_instance",
        "other_worker",
        "server",
        "worker",
        "higress",
        "span_identity",
        "duplicate_identity",
    ],
)
def test_local_proxy_capabilities_cannot_claim_another_workload(attack):
    batch = ExportTraceServiceRequest()
    group = batch.resource_spans.add()
    attrs = group.resource.attributes
    service = (
        f"gpustack.{attack}" if attack in {"server", "worker", "higress"} else "vllm"
    )
    attrs.add(key="service.name").value.string_value = service
    attrs.add(key="gpustack.model_id").value.string_value = "42"
    attrs.add(key="gpustack.engine_instance_id").value.string_value = "7"
    span = group.scope_spans.add().spans.add(name="llm_request")
    if attack == "span_identity":
        span.attributes.add(key="gpustack.model_id").value.int_value = 43
        span.attributes.add(key="gpustack.model_instance_id").value.int_value = 8
    if attack == "duplicate_identity":
        attrs.add(key="gpustack.model_id").value.string_value = "43"
    token = trace_token(_WORKER_HEADERS, 42, 8 if attack == "other_instance" else 7)
    if attack == "anonymous":
        token = ""
    if attack == "other_worker":
        token = trace_token({"Authorization": "Bearer another-worker"}, 42, 7)
    with pytest.raises(ValueError):
        authorize_local_traces(batch.SerializeToString(), token, _WORKER_HEADERS)


def test_instance_trace_capability_survives_worker_restart_without_exposing_api_key():
    from gpustack.observability.trace_proxy import configure_engine_trace_proxy_env
    from gpustack.utils.envs import sanitize_env

    env = {}
    configure_engine_trace_proxy_env(env, _WORKER_HEADERS, 42, 7)
    assert "worker-secret" not in str(env)
    assert sanitize_env(env) == {"OTEL_EXPORTER_OTLP_TRACES_INSECURE": "true"}
    assert trace_token(dict(_WORKER_HEADERS), 42, 7) == trace_token(
        _WORKER_HEADERS, 42, 7
    )
    assert trace_token(_WORKER_HEADERS, 42, 7) != trace_token(_WORKER_HEADERS, 43, 8)


@pytest.mark.parametrize("saved", ["45000", "invalid", "70000"])
def test_unused_automatic_proxy_port_recovers_and_persists(
    monkeypatch, tmp_path, saved
):
    port_file = tmp_path / "port"
    port_file.write_text(saved)
    server = MagicMock()
    server.add_insecure_port.side_effect = (
        [RuntimeError("occupied"), 45001] if saved == "45000" else [45001]
    )
    monkeypatch.setattr(
        "gpustack.observability.trace_proxy.grpc.server", lambda *a, **kw: server
    )
    proxy = LocalOTLPTraceProxy(
        "http://server",
        _WORKER_HEADERS,
        port_file=port_file,
        client=MagicMock(),
        can_reallocate=lambda: True,
    )
    try:
        assert proxy.start() == "127.0.0.1:45001"
        assert port_file.read_text() == "45001\n"
    finally:
        proxy.stop()


@pytest.mark.parametrize("explicit", [False, True])
def test_proxy_keeps_fixed_or_live_workload_port(monkeypatch, tmp_path, explicit):
    port_file = tmp_path / "port"
    port_file.write_text("45000")
    server = MagicMock()
    server.add_insecure_port.side_effect = RuntimeError("occupied")
    monkeypatch.setattr(
        "gpustack.observability.trace_proxy.grpc.server", lambda *a, **kw: server
    )
    proxy = LocalOTLPTraceProxy(
        "http://server",
        _WORKER_HEADERS,
        port=45000 if explicit else 0,
        port_file=port_file,
        client=MagicMock(),
        can_reallocate=lambda: explicit,
    )
    with pytest.raises(RuntimeError, match="occupied"):
        proxy.start()
    server.add_insecure_port.assert_called_once_with("127.0.0.1:45000")
    assert port_file.read_text() == "45000"


def test_local_proxy_rejects_anonymous_export_before_forwarding():
    class Context:
        def invocation_metadata(self):
            return []

        def abort(self, code, _details):
            assert code == grpc.StatusCode.PERMISSION_DENIED
            raise grpc.RpcError()

    client = MagicMock()
    proxy = LocalOTLPTraceProxy("http://server", _WORKER_HEADERS, client=client)
    with pytest.raises(grpc.RpcError):
        proxy._export(b"", Context())
    client.post.assert_not_called()


@pytest.mark.parametrize("explicit", [False, True])
def test_worker_retries_the_stable_proxy_endpoint_after_port_release(
    monkeypatch, tmp_path, explicit
):
    from gpustack.worker.worker import Worker

    port_file = tmp_path / "otlp-trace-proxy-port"
    port_file.write_text("45123")
    proxy = MagicMock()
    proxy.start.side_effect = [RuntimeError("occupied"), "127.0.0.1:45123"]
    ports = []
    monkeypatch.setattr(
        "gpustack.worker.worker.LocalOTLPTraceProxy",
        lambda **kwargs: (ports.append(kwargs["port"]), proxy)[1],
    )
    worker = Worker.__new__(Worker)
    worker._trace_proxy_lock = Lock()
    worker._trace_proxy = None
    worker._config = SimpleNamespace(
        data_dir=str(tmp_path),
        disable_tracing=False,
        trace_otlp_endpoint=None,
        use_builtin_tempo=lambda: False,
        get_trace_tls_dir=lambda: None,
        get_server_url=lambda: "http://server",
        worker_trace_proxy_port=45123 if explicit else None,
        _local_trace_proxy_endpoint=None,
    )
    worker._clientset = SimpleNamespace(headers=_WORKER_HEADERS)
    worker._worker_manager = SimpleNamespace(trace_proxy_enabled=True)
    worker._start_trace_proxy_if_needed()
    assert worker._trace_proxy is None
    assert worker._config._local_trace_proxy_endpoint is None
    assert port_file.read_text() == "45123"
    worker._start_trace_proxy_if_needed()
    assert worker._trace_proxy is proxy
    assert worker._config._local_trace_proxy_endpoint == "127.0.0.1:45123"
    worker._stop_trace_proxy()
    worker._start_trace_proxy_if_needed()
    assert proxy.start.call_count == 2
    assert ports == ([45123, 45123] if explicit else [0, 0])


@pytest.mark.asyncio
async def test_worker_trace_proxy_lifecycle_runs_off_event_loop(monkeypatch):
    from threading import get_ident

    from gpustack.worker import worker as worker_module

    worker = worker_module.Worker.__new__(worker_module.Worker)
    worker._worker_manager = SimpleNamespace(check_server_version=AsyncMock())
    worker._register = AsyncMock()
    worker._config = SimpleNamespace(reload_worker_config=MagicMock())
    worker._default_config = None
    worker.log_worker_config = MagicMock(side_effect=RuntimeError("startup failed"))
    monkeypatch.setattr(worker_module, "add_signal_handlers_in_loop", lambda: None)
    monkeypatch.setattr(worker_module, "run_periodically_in_thread", MagicMock())
    loop_thread = get_ident()
    calls = []
    worker._start_trace_proxy_if_needed = lambda: calls.append(("start", get_ident()))
    worker._stop_trace_proxy = lambda: calls.append(("stop", get_ident()))

    with pytest.raises(RuntimeError, match="startup failed"):
        await worker.start_async()

    assert [stage for stage, _ in calls] == ["start", "stop"]
    assert all(thread != loop_thread for _, thread in calls)


@pytest.mark.asyncio
@pytest.mark.parametrize("fallback", [None, "mtls", "missing-certificate"])
@pytest.mark.parametrize("saved_port", [False, True])
async def test_worker_api_tracing_recovers_after_proxy_retry(
    monkeypatch, tmp_path, fallback, saved_port
):
    import asyncio
    from contextlib import asynccontextmanager

    from gpustack.config.config import Config
    from gpustack.worker import worker as worker_module

    class WorkerConfig(SimpleNamespace):
        effective_trace_otlp_endpoint = Config.effective_trace_otlp_endpoint

    endpoint = "127.0.0.1:45123"
    if saved_port:
        (tmp_path / "otlp-trace-proxy-port").write_text("45123")
    external_endpoint = "tempo:4317" if fallback else None
    certificates = str(tmp_path / "tls") if fallback else None
    worker = worker_module.Worker.__new__(worker_module.Worker)
    worker._trace_proxy_lock = Lock()
    worker._trace_proxy = None
    worker._worker_manager = SimpleNamespace(trace_proxy_enabled=not fallback)
    worker._clientset = SimpleNamespace(headers=_WORKER_HEADERS)
    worker._is_embedded = True
    worker._address = "127.0.0.1"
    worker._serve_manager = MagicMock()
    worker._config = WorkerConfig(
        data_dir=str(tmp_path),
        disable_tracing=False,
        disable_openapi_docs=False,
        trace_otlp_endpoint=external_endpoint,
        _local_trace_proxy_endpoint=None,
        worker_trace_proxy_port=None,
        use_builtin_tempo=lambda: False,
        get_trace_tls_dir=lambda: certificates,
        get_server_url=lambda: "http://server",
        get_api_port=lambda _: 10150,
    )
    local_proxy = MagicMock()
    local_proxy.start.side_effect = [RuntimeError("bind failed"), endpoint]
    monkeypatch.setattr(
        worker_module, "LocalOTLPTraceProxy", MagicMock(return_value=local_proxy)
    )
    monkeypatch.setattr(worker_module, "_TRACE_PROXY_RETRY_SECONDS", 0)
    server = MagicMock()
    server.return_value.serve = AsyncMock()
    monkeypatch.setattr(worker_module.uvicorn, "Server", server)
    monkeypatch.setattr(worker_module, "setup_logging", lambda: None)
    recovered = asyncio.Event()
    calls = []
    closed = []
    local_tracer = object()
    direct_tracer = object()

    @asynccontextmanager
    async def inference_tracing(target, role, *, headers, tls_dir):
        calls.append((target, role, headers, tls_dir))
        if target == external_endpoint and fallback == "missing-certificate":
            raise FileNotFoundError("test client certificate")
        if target == endpoint:
            recovered.set()
        try:
            yield (
                local_tracer
                if target == endpoint
                else direct_tracer if target else None
            )
        finally:
            closed.append(target)

    monkeypatch.setattr(worker_module, "inference_tracing", inference_tracing)
    worker._start_trace_proxy_if_needed()
    assert worker._config._local_trace_proxy_endpoint is None
    await worker._serve_apis()
    app = server.call_args.args[0].app
    assert any(
        middleware.cls is worker_module.proxy.WorkerProxyTracingMiddleware
        for middleware in app.user_middleware
    )
    async with app.router.lifespan_context(app):
        expected = direct_tracer if fallback == "mtls" else None
        assert app.state.inference_tracer is expected
        await asyncio.wait_for(recovered.wait(), timeout=2)
        assert app.state.inference_tracer is local_tracer

    assert calls == [
        (external_endpoint, "worker", None, certificates),
        (endpoint, "worker", _PLATFORM_HEADERS, None),
    ]
    assert closed == (
        [endpoint]
        if fallback == "missing-certificate"
        else [endpoint, external_endpoint]
    )
    assert app.state.inference_tracer is None


@pytest.mark.asyncio
async def test_cancelled_ingest_drains_its_cpu_work():
    import asyncio
    import threading

    started, release = threading.Event(), threading.Event()

    def decode():
        started.set()
        assert release.wait(timeout=5)

    task = asyncio.create_task(trace_routes._trace_cpu_work(decode))
    try:
        assert await asyncio.to_thread(started.wait, 2)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
@pytest.mark.parametrize("slow_stage", ["database", "receiver"])
async def test_slow_ingest_io_does_not_hold_cpu_slots(
    monkeypatch, trace_db_session, slow_stage
):
    import asyncio
    from contextlib import asynccontextmanager

    app, tempo = _make_ingest_app(monkeypatch, "http://tempo", _tempo_response())
    arrived, release = asyncio.Event(), asyncio.Event()
    count = 0

    async def wait_for_peers():
        nonlocal count
        count += 1
        if count == 8:
            arrived.set()
        await release.wait()

    instance = SimpleNamespace(
        id=7, model_id=42, cluster_id=3, worker_id=1, deleted_at=None
    )

    async def lookup(*args):
        if slow_stage == "database":
            await wait_for_peers()
        return [instance]

    @asynccontextmanager
    async def post(*args, **kwargs):
        if slow_stage == "receiver":
            await wait_for_peers()
        yield _tempo_response()

    monkeypatch.setattr(trace_routes.ModelInstance, "all_by_ids", lookup)
    tempo.post = post
    batch = ExportTraceServiceRequest()
    group = batch.resource_spans.add()
    group.resource.attributes.add(key="service.name").value.string_value = (
        "gpustack.worker"
    )
    span = group.scope_spans.add().spans.add()
    span.attributes.add(key="gpustack.model_id").value.int_value = 42
    span.attributes.add(key="gpustack.model_instance_id").value.int_value = 7
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://server"
    ) as client:
        tasks = [
            asyncio.create_task(
                client.post(
                    "/v2/traces/otlp",
                    content=batch.SerializeToString(),
                    headers={"Content-Type": "application/x-protobuf"},
                )
            )
            for _ in range(8)
        ]
        try:
            await asyncio.wait_for(arrived.wait(), timeout=3)
        finally:
            release.set()
            responses = await asyncio.gather(*tasks)
    assert [response.status_code for response in responses] == [200] * 8


def test_invalid_successful_otlp_response_returns_503(monkeypatch):
    app, _ = _make_ingest_app(
        monkeypatch, "http://tempo", _tempo_response(body=b"not protobuf")
    )
    with TestClient(app) as client:
        response = client.post(
            "/v2/traces/otlp",
            content=b"",
            headers={"Content-Type": "application/x-protobuf"},
        )
    assert response.status_code == 503


@pytest.mark.asyncio
async def test_trace_cpu_slots_bound_threads_without_rejecting_waiters():
    import asyncio
    import threading

    limit = asyncio.Semaphore(2)
    gate, entered = threading.Event(), threading.Event()
    guard = threading.Lock()
    active = peak = 0

    def decode():
        nonlocal active, peak
        with guard:
            active += 1
            peak = max(peak, active)
            if active == 2:
                entered.set()
        assert gate.wait(timeout=5)
        with guard:
            active -= 1

    tasks = [
        asyncio.create_task(trace_routes._trace_cpu_work(decode, limiter=limit))
        for _ in range(8)
    ]
    try:
        assert await asyncio.to_thread(entered.wait, 2)
        assert peak == 2
    finally:
        gate.set()
        await asyncio.gather(*tasks)
    assert peak == 2


def test_trace_proxy_start_and_stop_are_serialized(monkeypatch, tmp_path):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from gpustack.worker.worker import Worker

    starting, release, stopping = (
        threading.Event(),
        threading.Event(),
        threading.Event(),
    )
    proxy = MagicMock()

    def start():
        starting.set()
        assert release.wait(timeout=5)
        return "127.0.0.1:45123"

    proxy.start.side_effect = start
    monkeypatch.setattr(
        "gpustack.worker.worker.LocalOTLPTraceProxy", lambda **kwargs: proxy
    )
    worker = Worker.__new__(Worker)
    worker._trace_proxy_lock = Lock()
    worker._trace_proxy = None
    worker._config = SimpleNamespace(
        data_dir=str(tmp_path),
        disable_tracing=False,
        trace_otlp_endpoint=None,
        use_builtin_tempo=lambda: False,
        get_trace_tls_dir=lambda: None,
        get_server_url=lambda: "http://server",
        worker_trace_proxy_port=None,
        _local_trace_proxy_endpoint=None,
    )
    worker._clientset = SimpleNamespace(headers=_WORKER_HEADERS)
    worker._worker_manager = SimpleNamespace(trace_proxy_enabled=True)

    def stop():
        stopping.set()
        worker._stop_trace_proxy()

    with ThreadPoolExecutor(max_workers=2) as pool:
        starter = pool.submit(worker._start_trace_proxy_if_needed)
        try:
            assert starting.wait(timeout=2)
            stopper = pool.submit(stop)
            assert stopping.wait(timeout=2)
        finally:
            release.set()
        starter.result(timeout=3)
        stopper.result(timeout=3)
    assert worker._trace_proxy is None
    assert worker._config._local_trace_proxy_endpoint is None
    proxy.stop.assert_called_once()


@pytest.mark.parametrize("client_missing", [False, True])
def test_ingest_does_not_fall_back_to_shared_http_client(monkeypatch, client_missing):
    app, shared = _make_ingest_app(
        monkeypatch, "https://tempo/v1/traces", _tempo_response()
    )
    app.state.http_client_no_proxy = shared
    app.state.tempo_ingest_client = None
    if client_missing:
        del app.state.tempo_ingest_client
    with TestClient(app) as client:
        response = client.post(
            "/v2/traces/otlp",
            content=b"",
            headers={"Content-Type": "application/x-protobuf"},
        )
    assert response.status_code == 503
    assert response.json()["message"] == "Trace ingest client is unavailable"
    shared.post.assert_not_called()


@pytest.fixture
def receiver(tmp_path, monkeypatch):
    for name in ("server.key", "server.crt", "ca.crt"):
        (tmp_path / name).write_bytes(name.encode())
    cfg = SimpleNamespace(
        use_trace_index=lambda: True,
        use_builtin_tempo=lambda: True,
        get_trace_receiver_tls_dir=lambda: tmp_path,
        get_trace_tls_dir=lambda: tmp_path,
        builtin_tempo_otlp_listen_address="127.0.0.1",
        trace_receiver_port=4317,
        get_trace_ingest_url=lambda: "https://localhost:4318/v1/traces",
    )
    server = MagicMock(start=AsyncMock(), stop=AsyncMock())
    server.add_secure_port.return_value = cfg.trace_receiver_port
    factory = MagicMock(return_value=server)
    creds = MagicMock()
    monkeypatch.setattr(grpc.aio, "server", factory)
    monkeypatch.setattr(grpc, "ssl_server_credentials", creds)
    monkeypatch.setattr(trace_search.TraceIndex, "cleanup", AsyncMock())
    client = MagicMock()
    app = SimpleNamespace(state=SimpleNamespace(tempo_ingest_client=client))
    response = client.post.return_value.__aenter__.return_value
    response.status = 200
    response.headers = {}
    response.read = AsyncMock(return_value=b"")
    return SimpleNamespace(
        app=app,
        cfg=cfg,
        server=server,
        factory=factory,
        client=client,
        credentials=creds,
        response=response,
        lifespan=trace_proxy.trace_receiver(app.state, cfg),
    )


async def _send(receiver, context):
    handler = receiver.server.add_generic_rpc_handlers.call_args.args[0][0]
    rpc = handler.service(SimpleNamespace(method=_OTLP_EXPORT_METHOD))
    return await rpc.unary_unary(_otlp_batch().SerializeToString(), context)


@pytest.mark.asyncio
@pytest.mark.parametrize("bind_result", [0, RuntimeError("address in use")])
async def test_busy_receiver_leaves_worker_index_and_server_running(
    receiver, caplog, bind_result
):
    receiver.server.add_secure_port.side_effect = [bind_result]
    async with receiver.lifespan:
        assert receiver.app.state.trace_index is not None
        assert "4317" in caplog.text
        receiver.server.start.assert_not_awaited()
    assert receiver.app.state.trace_index is None


@pytest.mark.asyncio
async def test_receiver_forwards_mtls_and_drains_on_shutdown(receiver, monkeypatch):
    insert = AsyncMock()
    monkeypatch.setattr(trace_search, "_insert_entries", insert)
    async with receiver.lifespan:
        assert await _send(receiver, None) == b""
        assert receiver.factory.call_args.kwargs["maximum_concurrent_rpcs"] == 64
        assert ("grpc.so_reuseport", 0) in receiver.factory.call_args.kwargs["options"]
        receiver.credentials.assert_called_once_with(
            [(b"server.key", b"server.crt")],
            root_certificates=b"ca.crt",
            require_client_auth=True,
        )
        receiver.server.add_secure_port.assert_called_once_with(
            "127.0.0.1:4317", receiver.credentials.return_value
        )
        assert (
            receiver.client.post.call_args.kwargs["data"]
            == _otlp_batch().SerializeToString()
        )
    receiver.server.stop.assert_awaited_once()
    assert len(insert.await_args.args[0]) == 4


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status, expected",
    [
        (400, grpc.StatusCode.INVALID_ARGUMENT),
        (413, grpc.StatusCode.INVALID_ARGUMENT),
        (415, grpc.StatusCode.INVALID_ARGUMENT),
        (403, grpc.StatusCode.PERMISSION_DENIED),
        (503, grpc.StatusCode.UNAVAILABLE),
        (None, grpc.StatusCode.UNAVAILABLE),
    ],
)
async def test_receiver_propagates_tempo_errors(receiver, status, expected):
    if status is None:
        receiver.client.post.side_effect = aiohttp.ClientError()
    else:
        receiver.response.status = status
    context = SimpleNamespace(abort=AsyncMock(side_effect=grpc.RpcError))
    async with receiver.lifespan:
        with pytest.raises(grpc.RpcError):
            await _send(receiver, context)
        assert context.abort.await_args.args[0] == expected
        assert not receiver.app.state.trace_index.pending


@pytest.mark.asyncio
async def test_projection_error_keeps_tempo_ack(receiver, monkeypatch, caplog):
    monkeypatch.setattr(
        trace_search,
        "_project",
        MagicMock(side_effect=ValueError("private span")),
    )
    async with receiver.lifespan:
        assert await _send(receiver, None) == b""
        assert "Failed to project trace entries" in caplog.text
        assert "private span" not in caplog.text


@pytest.mark.asyncio
async def test_stuck_writer_is_cancelled_on_shutdown(receiver, monkeypatch):
    entered = asyncio.Event()
    cancelled = asyncio.Event()

    async def hang(rows):
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    monkeypatch.setattr(trace_search, "_insert_entries", hang)
    monkeypatch.setattr(trace_proxy, "_DRAIN_TIMEOUT", 0.01)
    async with asyncio.timeout(2):
        async with receiver.lifespan:
            await _send(receiver, None)
            await entered.wait()
    assert cancelled.is_set()


@pytest.mark.asyncio
@pytest.mark.parametrize("secure", [True, False])
async def test_external_collector_uses_its_own_channel_and_credentials(
    receiver, monkeypatch, secure
):
    cfg = receiver.cfg
    cfg.use_builtin_tempo = lambda: False
    cfg.get_trace_ingest_url = lambda: None
    cfg.trace_receiver_tls_dir = "/receiver"
    cfg.trace_otlp_endpoint = "external:4317"
    cfg.get_trace_tls_dir = lambda: "/external" if secure else None
    cfg.trace_receiver_port = 14317
    creds = MagicMock()
    monkeypatch.setattr(trace_proxy, "trace_channel_credentials", creds)
    channel = MagicMock(close=AsyncMock())
    send = channel.unary_unary.return_value = AsyncMock(return_value=b"")
    connect = MagicMock(return_value=channel)
    monkeypatch.setattr(
        grpc.aio, "secure_channel" if secure else "insecure_channel", connect
    )
    insert = AsyncMock()
    monkeypatch.setattr(trace_search, "_insert_entries", insert)
    async with receiver.lifespan:
        receiver.server.add_secure_port.assert_called_once_with(
            "0.0.0.0:14317", receiver.credentials.return_value
        )
        if secure:
            creds.assert_called_once_with("/external")
            connect.assert_called_once_with("external:4317", creds.return_value)
        else:
            creds.assert_not_called()
            connect.assert_called_once_with("external:4317")
        channel.unary_unary.assert_called_once_with(_OTLP_EXPORT_METHOD)
        assert await _send(receiver, None) == b""
        send.assert_awaited_once_with(_otlp_batch().SerializeToString(), timeout=5)
        receiver.client.post.assert_not_called()
        send.side_effect = grpc.aio.AioRpcError(
            grpc.StatusCode.INVALID_ARGUMENT, None, None
        )
        context = SimpleNamespace(abort=AsyncMock(side_effect=grpc.RpcError))
        with pytest.raises(grpc.RpcError):
            await _send(receiver, context)
        assert context.abort.await_args.args[0] == grpc.StatusCode.INVALID_ARGUMENT
    assert sum(len(call.args[0]) for call in insert.await_args_list) == 4
    channel.close.assert_awaited_once()


@pytest.mark.parametrize("ids", [(7,), (7, 8)])
def test_worker_grpc_forwarding_uses_only_authorized_uncompressed_spans(
    ids, monkeypatch, trace_db_session
):
    app, http = _make_ingest_app(monkeypatch, None, _tempo_response())
    app.state.trace_grpc_export = send = AsyncMock(return_value=b"")
    app.state.trace_index = index = AsyncMock()
    instance = SimpleNamespace(
        id=7, worker_id=1, cluster_id=3, model_id=42, deleted_at=None
    )
    monkeypatch.setattr(
        trace_routes.ModelInstance, "all_by_ids", AsyncMock(return_value=[instance])
    )
    with TestClient(app) as client:
        response = client.post(
            "/v2/traces/otlp",
            content=gzip.compress(_engine_trace_batch(*ids)),
            headers={
                "Content-Type": "application/x-protobuf",
                "Content-Encoding": "gzip",
            },
        )
    assert response.status_code == 200
    result = ExportTraceServiceResponse.FromString(response.content)
    assert result.partial_success.rejected_spans == len(ids) - 1
    http.post.assert_not_called()
    send.assert_awaited_once_with(_engine_trace_batch(7), timeout=5)
    assert index.accept.await_args.args[0].SerializeToString() == _engine_trace_batch(7)


@pytest.mark.parametrize("encoding", ["", "gzip"])
def test_worker_ingest_returns_503_if_grpc_stops_during_forwarding(
    monkeypatch, encoding
):
    app, http = _make_ingest_app(monkeypatch, None, _tempo_response())
    app.state.trace_grpc_export = send = AsyncMock(return_value=b"")

    def stop_export():
        app.state.trace_grpc_export = None
        return b""

    async def authorize(body, encoding, worker, *, limiter):
        # Shutdown can happen during authorization or gzip reserialization.
        if not encoding:
            stop_export()
        return body, encoding, 0, SimpleNamespace(SerializeToString=stop_export)

    monkeypatch.setattr(trace_routes, "_authorize_trace_batch", authorize)
    with TestClient(app) as client:
        response = client.post(
            "/v2/traces/otlp",
            content=gzip.compress(b"") if encoding else b"",
            headers={
                "Content-Type": "application/x-protobuf",
                "Content-Encoding": encoding,
            },
        )
    assert response.status_code == 503
    assert response.json()["message"] == "Trace ingest client is unavailable"
    send.assert_not_awaited()
    http.post.assert_not_called()


@pytest.mark.asyncio
async def test_direct_worker_api_uses_the_sibling_receiver_once(monkeypatch):
    app = FastAPI()
    cfg = SimpleNamespace(
        use_trace_ingest_service=lambda: True,
        server_trace_endpoint="127.0.0.1:4317",
        get_trace_receiver_tls_dir=lambda: "/tls",
    )
    channel = MagicMock()
    channel.__aenter__.return_value = channel
    export = channel.unary_unary.return_value = AsyncMock(return_value=b"")
    connect = MagicMock(return_value=channel)
    monkeypatch.setattr(grpc.aio, "secure_channel", connect)
    monkeypatch.setattr(trace_proxy, "trace_channel_credentials", lambda _: "mtls")
    async with trace_proxy.trace_ingestion(app.state, cfg):
        connect.assert_called_once_with(cfg.server_trace_endpoint, "mtls")
        assert not hasattr(app.state, "trace_index")
        batch = ExportTraceServiceRequest()
        status, _, _ = await trace_proxy.forward_trace_batch(
            app.state,
            "https://tempo/v1/traces",
            gzip.compress(b""),
            batch=batch,
            encoding="gzip",
        )
        assert status == 200
        export.assert_awaited_once_with(b"", timeout=5)
    assert app.state.trace_grpc_export is None
    channel.__aexit__.assert_awaited_once()


@pytest.mark.asyncio
async def test_standalone_receiver_retries_a_busy_port_without_running_a_writer(
    receiver,
):
    receiver.server.add_secure_port.return_value = 0
    async with receiver.lifespan:
        assert receiver.app.state.trace_index is not None
    with pytest.raises(RuntimeError, match="Cannot start the trace receiver"):
        async with trace_proxy.trace_receiver(
            receiver.app.state, receiver.cfg, standalone=True
        ):
            pytest.fail("A receiver without a listener must not report ready")
    assert receiver.app.state.trace_index is None


@pytest.mark.asyncio
async def test_standalone_receiver_closes_its_own_tempo_client(receiver, monkeypatch):
    import signal

    loop = asyncio.get_running_loop()
    receiver.cfg.get_database_url = lambda: "postgresql://db/gpustack"
    connect = AsyncMock()
    monkeypatch.setattr("gpustack.server.init_db.connect_db", connect)
    monkeypatch.setattr(trace_proxy, "_tempo_http_client", lambda _: receiver.client)
    receiver.client.close = AsyncMock()
    install = MagicMock(side_effect=lambda sig, stop: loop.call_soon(stop))
    remove = MagicMock()
    monkeypatch.setattr(loop, "add_signal_handler", install)
    monkeypatch.setattr(loop, "remove_signal_handler", remove)
    await asyncio.wait_for(trace_proxy.serve_trace_ingest(receiver.cfg), timeout=2)
    connect.assert_awaited_once_with(receiver.cfg.get_database_url())
    receiver.server.start.assert_awaited_once()
    receiver.server.stop.assert_awaited_once()
    receiver.client.close.assert_awaited_once()
    assert install.call_args.args[0] == signal.SIGTERM
    remove.assert_called_once_with(signal.SIGTERM)
