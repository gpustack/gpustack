"""Tests for the authenticated Worker-to-Server OTLP trace proxy."""

import asyncio
import gzip
from threading import Lock
from types import SimpleNamespace
from unittest.mock import ANY, AsyncMock, MagicMock

import aiohttp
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
from gpustack.observability.trace_proxy import (
    LocalOTLPTraceProxy,
    TRACE_TOKEN_HEADER,
    trace_token,
    authorize_local_traces,
)

from gpustack.routes import request_traces as trace_routes
from gpustack.schemas.principals import PrincipalType

_WORKER_HEADERS = {"Authorization": "Bearer worker-secret"}
_PLATFORM_HEADERS = {TRACE_TOKEN_HEADER: trace_token(_WORKER_HEADERS)}


@pytest.fixture
def trace_db_session(monkeypatch):
    session = MagicMock()
    session.__aenter__.return_value = session
    monkeypatch.setattr(trace_routes, "async_session", MagicMock(return_value=session))
    return session


def _make_ingest_app(monkeypatch, ingest_url, tempo_response):
    from gpustack.routes.routes import worker_client_router

    monkeypatch.setattr(
        trace_routes,
        "get_global_config",
        lambda: SimpleNamespace(get_trace_ingest_url=lambda: ingest_url),
    )
    app = FastAPI()
    app.include_router(worker_client_router, prefix="/v2")
    worker = SimpleNamespace(id=1, cluster_id=3)
    app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(
        id=123, worker=worker, kind=PrincipalType.SYSTEM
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
        side_effect=lambda session, ids, **kwargs: [i for i in instances if i.id in ids]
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
        return

    lookup.assert_awaited_once_with(
        trace_db_session, sorted({i for _, _, i in spans}), options=ANY
    )
    assert response.headers["content-type"] == "application/x-protobuf"
    result = ExportTraceServiceResponse.FromString(response.content)
    assert result.partial_success.rejected_spans == rejected
    if not rejected:
        assert tempo.post.call_args.kwargs["data"] == body
    elif with_assigned:
        accepted = ExportTraceServiceRequest.FromString(
            tempo.post.call_args.kwargs["data"]
        )
        assert list(accepted.resource_spans) == [batch.resource_spans[0]]
        assert "Content-Encoding" not in tempo.post.call_args.kwargs["headers"]
    else:
        assert result.partial_success.error_message
        tempo.post.assert_not_called()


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
async def test_main_api_rejects_uploads_when_all_slots_are_busy(monkeypatch):
    app, tempo = _make_ingest_app(monkeypatch, "http://tempo", _tempo_response())
    path = "/v2/traces/otlp"
    headers = {"Content-Type": "application/x-protobuf"}
    started = asyncio.Queue()
    release = asyncio.Event()

    async def waiting_body():
        started.put_nowait(True)
        await release.wait()
        yield b""

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://server"
    ) as client:
        uploads = [
            asyncio.create_task(
                client.post(path, headers=headers, content=waiting_body())
            )
            for _ in range(16)
        ]
        try:
            for _ in uploads:
                await asyncio.wait_for(started.get(), timeout=2)
            response = await client.post(path, headers=headers, content=b"")
            assert response.status_code == 503
            assert response.json()["message"] == "Trace ingest is busy"
            tempo.post.assert_not_called()
        finally:
            release.set()
            results = await asyncio.gather(*uploads)
        assert all(r.status_code == 200 for r in results)
        assert (
            await client.post(path, headers=headers, content=b"")
        ).status_code == 200


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["auth", "body", "assignment"])
async def test_main_trace_upload_times_out_and_releases_slot(
    monkeypatch, trace_db_session, stage
):
    app, tempo = _make_ingest_app(monkeypatch, "http://tempo", _tempo_response())
    app.state.trace_upload_slots = asyncio.Semaphore(1)
    monkeypatch.setattr(trace_routes, "_TRACE_INGEST_TIMEOUT", 0.1)
    stall = asyncio.Event()
    reached = asyncio.Event()
    closed = asyncio.Event()
    trace_db_session.__aexit__.side_effect = lambda *args: closed.set()

    async def pause(*args, **kwargs):
        reached.set()
        await stall.wait()

    async def body():
        yield _engine_trace_batch(7)
        if stage == "body":
            await pause()

    if stage == "auth":

        async def authenticate():
            await pause()

        monkeypatch.setitem(app.dependency_overrides, get_current_user, authenticate)
    lookup = AsyncMock(side_effect=pause if stage == "assignment" else None)
    monkeypatch.setattr(trace_routes.ModelInstance, "all_by_ids", lookup)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://server"
    ) as client:
        response = await asyncio.wait_for(
            client.post(
                "/v2/traces/otlp",
                headers={"Content-Type": "application/x-protobuf"},
                content=body(),
            ),
            timeout=2,
        )
    assert reached.is_set()
    assert response.status_code == 503
    assert not app.state.trace_upload_slots.locked()
    if stage == "assignment":
        await asyncio.wait_for(closed.wait(), timeout=1)
        trace_db_session.__aexit__.assert_awaited_once()
    else:
        lookup.assert_not_awaited()
    tempo.post.assert_not_called()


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

    async def lookup(session, ids, **kwargs):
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
    import grpc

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
            get_worker_trace_url=lambda: "http://testserver",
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
    ) == (b"", "", 0)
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
    import grpc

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
        get_worker_trace_url=lambda: "http://server",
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
    monkeypatch.setattr(
        worker_module, "add_signal_handlers_in_loop", lambda *args, **kwargs: None
    )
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
        get_worker_trace_url=lambda: "http://server",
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

    limit = asyncio.Semaphore(1)
    task = asyncio.create_task(trace_routes._trace_cpu_work(decode, limiter=limit))
    try:
        assert await asyncio.to_thread(started.wait, 2)
        task.cancel()
        await asyncio.sleep(0)
        task.cancel()
        await asyncio.sleep(0.02)
        assert not task.done()
        assert limit.locked()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not limit.locked()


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

    async def lookup(*args, **kwargs):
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
        get_worker_trace_url=lambda: "http://server",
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


@pytest.mark.asyncio
async def test_dedicated_ingest_checks_worker_and_instance_before_forwarding(
    monkeypatch, trace_db_session
):
    from gpustack import trace_ingest
    from gpustack.api import auth
    from gpustack.config.config import Config

    cfg = MagicMock(spec=Config)
    cfg.get_trace_ingest_url.return_value = "https://tempo:4318/v1/traces"
    monkeypatch.setattr(trace_routes, "get_global_config", lambda: cfg)
    connect = AsyncMock()
    monkeypatch.setattr(trace_ingest, "connect_db", connect)
    tempo = MagicMock()
    tempo.__aenter__.return_value = tempo
    tempo.post.return_value.__aenter__.return_value = _tempo_response()
    monkeypatch.setattr(trace_ingest, "tempo_http_client", lambda *_: tempo)
    worker = SimpleNamespace(id=1, cluster_id=3)
    principal = SimpleNamespace(
        worker=worker, kind=PrincipalType.SYSTEM, is_active=True, is_admin=False, id=123
    )
    key = SimpleNamespace(scope=[auth.PermissionScope.MANAGEMENT], expires_at=None)
    identity = MagicMock()
    identity.__aenter__.return_value = identity
    identity.exec = AsyncMock(return_value=MagicMock())
    identity.exec.return_value.first.return_value = (key, principal)
    monkeypatch.setattr(trace_ingest, "async_session", lambda: identity)
    verify = AsyncMock(return_value=True)
    monkeypatch.setattr(auth, "_verify_secret_against_key", verify)
    lookup = AsyncMock(
        return_value=[
            SimpleNamespace(
                id=7,
                model_id=42,
                worker_id=1,
                cluster_id=3,
                deleted_at=None,
                distributed_servers=None,
            )
        ]
    )
    monkeypatch.setattr(trace_routes.ModelInstance, "all_by_ids", lookup)
    app = trace_ingest.create_trace_ingest_app(cfg)
    path = "/v2/traces/otlp"
    assert {r.path for r in app.routes} == {path, "/healthz"}
    headers = {"Content-Type": "application/x-protobuf", **_WORKER_HEADERS}
    body = _engine_trace_batch(7)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://localhost"
        ) as client:
            assert (await client.get("/healthz")).status_code == 200
            assert (await client.post(path, content=body)).status_code == 401
            app.state.trace_upload_slots = asyncio.Semaphore(1)
            async with app.state.trace_upload_slots:
                verify.return_value = False
                assert (
                    await client.post(path, headers=headers, content=body)
                ).status_code == 401
                verify.return_value = True
                assert (
                    await client.post(path, headers=headers, content=body)
                ).status_code == 503
                lookup.assert_not_awaited()
                tempo.post.assert_not_called()
            result = await client.post(path, headers=headers, content=body)
            assert result.status_code == 200
            statement = identity.exec.await_args.args[0]
            where = str(statement.whereclause)
            assert "api_keys.deleted_at IS NULL" in where
            assert "principals.deleted_at IS NULL" in where
            assert "workers.deleted_at IS NULL" in where
            assert "workers.name" not in str(statement)
            lookup.assert_awaited_once_with(trace_db_session, [7], options=ANY)
            assert tempo.post.call_args.args[0] == cfg.get_trace_ingest_url()
            assert tempo.post.call_args.kwargs["data"] == body
            assert "Authorization" not in tempo.post.call_args.kwargs["headers"]
            key.scope = []
            assert (
                await client.post(path, headers=headers, content=body)
            ).status_code == 403
            key.scope = [auth.PermissionScope.MANAGEMENT]
            worker.cluster_id = 9
            assert (
                await client.post(path, headers=headers, content=body)
            ).status_code == 403
            principal.worker = None
            assert (
                await client.post(path, headers=headers, content=body)
            ).status_code == 403
            identity.exec.return_value.first.return_value = None
            assert (
                await client.post(path, headers=headers, content=body)
            ).status_code == 401
            assert tempo.post.call_count == 1
    connect.assert_awaited_once_with(cfg.get_database_url(), pool_limit=4)
    connect.return_value.dispose.assert_awaited_once()
    tempo.__aexit__.assert_awaited_once()


@pytest.mark.asyncio
async def test_ingest_runs_authentication_policies_without_serving_plugin_routes(
    monkeypatch,
):
    from contextlib import asynccontextmanager

    from fastapi.dependencies.utils import get_dependant
    from fastapi.routing import APIRoute

    from gpustack import trace_ingest
    from gpustack.api import auth
    from gpustack.extension import Plugin

    events = []
    api_events = []

    async def api_dependency():
        api_events.append("route dependency")

    class Audit(Plugin):
        @classmethod
        def migrate(cls, ctx):
            pytest.fail("Only the API runs migrations")

        @classmethod
        def setup(cls, ctx):
            ctx.set("policy", "active")
            ctx.app.get("/plugin-route")(lambda: "private")
            for route in ctx.app.routes:
                if isinstance(route, APIRoute):
                    route.dependant.dependencies.append(
                        get_dependant(path=route.path_format, call=api_dependency)
                    )

            lifespan = ctx.app.router.lifespan_context

            @asynccontextmanager
            async def plugin_lifespan(app):
                async with lifespan(app):
                    api_events.append("startup")
                    yield

            ctx.app.router.lifespan_context = plugin_lifespan

            @ctx.app.middleware("http")
            async def identify(request, call_next):
                request.state.policy_app = ctx.app
                return await call_next(request)

        @classmethod
        async def on_authenticated(cls, ctx, request, session, error):
            assert ctx.get("policy") == "active"
            assert request.state.policy_app is request.app
            events.append((getattr(request.state, "user", None), error))
            if error:
                raise exceptions.ForbiddenException("Preserve the credential failure")
            assert request.state.user.worker.name == "worker-a"
            if len(events) == 2:
                raise exceptions.ForbiddenException("Denied by upload policy")

    class Unrelated(Plugin):
        @classmethod
        def setup(cls, ctx):
            pytest.fail("Unrelated setup should not run")

    class Legacy(Plugin):
        def __init__(self, app, cfg):
            pytest.fail("The receiver does not install legacy API extensions")

    monkeypatch.setattr(
        "gpustack.server.app.iter_plugin_classes",
        lambda: [("unused", Unrelated), ("legacy", Legacy), ("audit", Audit)],
    )
    monkeypatch.setattr(auth, "async_session", MagicMock())
    principal = SimpleNamespace(
        worker=SimpleNamespace(id=1, name="worker-a"),
        kind=PrincipalType.SYSTEM,
        is_active=True,
        is_admin=False,
        id=7,
    )
    key = SimpleNamespace(scope=[auth.PermissionScope.MANAGEMENT], expires_at=None)
    identity = MagicMock()
    identity.__aenter__.return_value = identity
    identity.exec = AsyncMock(return_value=MagicMock())
    identity.exec.return_value.first.return_value = (key, principal)
    monkeypatch.setattr(trace_ingest, "async_session", lambda: identity)
    monkeypatch.setattr(
        auth, "_verify_secret_against_key", AsyncMock(side_effect=[True, True, False])
    )
    monkeypatch.setattr(trace_ingest, "connect_db", AsyncMock())
    monkeypatch.setattr(trace_ingest, "tempo_http_client", MagicMock())
    upload = AsyncMock(return_value=trace_routes.Response(status_code=200))
    monkeypatch.setattr(trace_routes, "_ingest_worker_trace_batch", upload)
    app = trace_ingest.create_trace_ingest_app(MagicMock())
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://local"
        ) as client,
    ):
        assert (await client.get("/plugin-route")).status_code == 404
        assert (await client.get("/healthz")).status_code == 200
        statuses = [
            (await client.post("/v2/traces/otlp", headers=_WORKER_HEADERS)).status_code
            for _ in range(3)
        ]
    assert statuses == [200, 403, 401]
    assert api_events == []
    assert "workers.name" in str(identity.exec.await_args.args[0])
    assert events[:2] == [(principal, None), (principal, None)]
    assert events[2][0] is None
    assert isinstance(events[2][1], exceptions.UnauthorizedException)
    upload.assert_awaited_once()


@pytest.mark.asyncio
async def test_receiver_checks_live_policy_without_changing_api_cache(monkeypatch):
    from aiocache import Cache

    from gpustack import trace_ingest
    from gpustack.api import auth
    from gpustack.extension import Plugin
    from gpustack.server.cache import locked_cached

    class Rules:
        @locked_cached(cache=Cache(Cache.MEMORY))
        async def allowed(self, key_id):
            return await read_rule(key_id)

    class Policy(Plugin):
        @classmethod
        async def on_authenticated(cls, ctx, request, session, error):
            if not error and not await Rules().allowed(request.state.api_key.id):
                raise exceptions.ForbiddenException("Blocked by IP policy")

    read_rule = AsyncMock(return_value=True)
    key = SimpleNamespace(
        id=45, scope=[auth.PermissionScope.MANAGEMENT], expires_at=None
    )
    principal = SimpleNamespace(
        id=7, worker=SimpleNamespace(id=1), is_active=True, kind=PrincipalType.SYSTEM
    )
    monkeypatch.setattr(
        "gpustack.server.app.iter_plugin_classes", lambda: [("policy", Policy)]
    )
    monkeypatch.setattr(auth, "async_session", MagicMock())
    monkeypatch.setattr(auth, "verify_api_key", AsyncMock(return_value=True))
    monkeypatch.setattr(
        trace_ingest, "_worker_binding", AsyncMock(return_value=(key, principal))
    )
    upload = AsyncMock(return_value=trace_routes.Response(status_code=200))
    monkeypatch.setattr(trace_routes, "_ingest_worker_trace_batch", upload)
    app = trace_ingest.create_trace_ingest_app(MagicMock())
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://local"
    ) as client:
        # The API has an invalidation subscriber. The receiver does not.
        assert await Rules().allowed(key.id)
        for allowed, expected in [(True, 200), (False, 403), (True, 200)]:
            read_rule.return_value = allowed
            response = await client.post("/v2/traces/otlp", headers=_WORKER_HEADERS)
            assert response.status_code == expected
            assert await Rules().allowed(key.id)
    assert read_rule.await_count == 4
    assert upload.await_count == 2


@pytest.mark.asyncio
async def test_worker_policy_and_identity_share_the_auth_deadline(monkeypatch):
    from gpustack import trace_ingest
    from gpustack.api import auth
    from gpustack.extension import Plugin

    started = asyncio.Event()
    finished = asyncio.Event()

    class Policy(Plugin):
        @classmethod
        async def on_authenticated(cls, ctx, request, session, error):
            if not started.is_set():
                started.set()
                try:
                    await session.exec("policy")
                finally:
                    finished.set()

    monkeypatch.setattr(
        "gpustack.server.app.iter_plugin_classes", lambda: [("policy", Policy)]
    )
    session = MagicMock()
    session.__aenter__.return_value = session

    async def hung(*args):
        await asyncio.Event().wait()

    session.exec = AsyncMock(side_effect=hung)
    monkeypatch.setattr(auth, "async_session", lambda: session)
    monkeypatch.setattr(trace_ingest, "_WORKER_LOOKUP_TIMEOUT", 0.05)
    key = SimpleNamespace(expires_at=None, scope=[auth.PermissionScope.MANAGEMENT])
    principal = SimpleNamespace(
        id=7, worker=SimpleNamespace(id=1), is_active=True, kind=PrincipalType.SYSTEM
    )
    lookup = AsyncMock(side_effect=[(key, principal), (key, principal), None])
    monkeypatch.setattr(trace_ingest, "_worker_binding", lookup)
    monkeypatch.setattr(
        auth, "_verify_secret_against_key", AsyncMock(return_value=True)
    )
    upload = AsyncMock(return_value=trace_routes.Response(status_code=200))
    monkeypatch.setattr(trace_routes, "_ingest_worker_trace_batch", upload)
    app = trace_ingest.create_trace_ingest_app(MagicMock())
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://local"
    ) as client:

        async def post():
            return await client.post("/v2/traces/otlp", headers=_WORKER_HEADERS)

        assert (await asyncio.wait_for(post(), 1)).status_code == 503
        await asyncio.wait_for(finished.wait(), 1)
        assert (await post()).status_code == 200
        assert (await post()).status_code == 401
    upload.assert_awaited_once()
    assert lookup.await_count == 3


@pytest.mark.asyncio
async def test_dedicated_ingest_rejects_expired_and_disabled_worker_credentials(
    monkeypatch,
):
    from datetime import datetime, timezone

    from gpustack import trace_ingest
    from gpustack.api import auth

    app = SimpleNamespace(state=SimpleNamespace())
    request = SimpleNamespace(app=app, state=SimpleNamespace())
    bearer = SimpleNamespace(credentials="worker-secret")
    key = SimpleNamespace(expires_at=datetime.now(timezone.utc))
    principal = SimpleNamespace(is_active=True)
    monkeypatch.setattr(
        trace_ingest, "_worker_binding", AsyncMock(return_value=(key, principal))
    )
    verify = AsyncMock(return_value=True)
    monkeypatch.setattr(auth, "_verify_secret_against_key", verify)
    with pytest.raises(exceptions.UnauthorizedException):
        await trace_ingest._authenticate_worker(request, bearer)
    verify.assert_not_awaited()
    key.expires_at = None
    principal.is_active = False
    with pytest.raises(exceptions.UnauthorizedException):
        await trace_ingest._authenticate_worker(request, bearer)
    assert not hasattr(request.state, "user")


@pytest.mark.asyncio
@pytest.mark.parametrize("access", ["", "689f2fb6-98a5-4096-945f-c52711bf35be"])
async def test_trace_ingest_rejects_unbound_worker_tokens(monkeypatch, access):
    from gpustack import trace_ingest
    from gpustack.security import API_KEY_PREFIX

    lookup = AsyncMock()
    monkeypatch.setattr(trace_ingest, "_worker_binding", lookup)
    bearer = SimpleNamespace(credentials=f"{API_KEY_PREFIX}_{access}_secret")
    with pytest.raises(exceptions.UnauthorizedException):
        await trace_ingest._authenticate_worker(MagicMock(), bearer)
    lookup.assert_not_awaited()


@pytest.fixture(scope="module")
def trace_management_app():
    from gpustack.routes.routes import management_router

    app = FastAPI()
    app.include_router(management_router)
    exceptions.register_handlers(app)
    app.state.server_config = MagicMock()
    return app


@pytest.mark.asyncio
async def test_direct_api_trace_upload_bounds_uncached_credential_lookup(
    monkeypatch, trace_management_app
):
    from gpustack.api import auth

    monkeypatch.setattr(trace_routes, "_TRACE_INGEST_TIMEOUT", 0.1)
    release, finished = asyncio.Event(), asyncio.Event()

    async def lookup(session, token):
        try:
            await asyncio.Event().wait()
        finally:
            await release.wait()
            finished.set()

    monkeypatch.setattr(auth, "get_user_from_api_token", lookup)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=trace_management_app), base_url="http://local"
    ) as client:
        upload = asyncio.create_task(
            client.post("/v2/traces/otlp", headers=_WORKER_HEADERS)
        )
        try:
            done, _ = await asyncio.wait([upload], timeout=0.5)
            assert done and upload.result().status_code == 503
            assert not hasattr(trace_management_app.state, "trace_upload_slots")
        finally:
            release.set()
            await asyncio.gather(upload, return_exceptions=True)
            await asyncio.wait_for(finished.wait(), 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("dedicated", [True, False])
async def test_upload_policy_database_errors_are_redacted_and_throttled(
    monkeypatch, caplog, trace_management_app, dedicated
):
    from sqlalchemy.exc import OperationalError

    from gpustack import trace_ingest
    from gpustack.api import auth
    from gpustack.extension import Plugin, PluginContext
    from gpustack.server import trace_db

    class Policy(Plugin):
        @classmethod
        async def on_authenticated(cls, ctx, request, session, error):
            raise OperationalError(
                "private_sql",
                ("private_bind",),
                ConnectionRefusedError(111, "private_driver"),
            )

    monkeypatch.setattr(trace_db, "_logged", {})
    monkeypatch.setattr(auth, "async_session", MagicMock())
    key = SimpleNamespace(expires_at=None)
    principal = SimpleNamespace(is_active=True)
    if dedicated:
        monkeypatch.setattr(
            "gpustack.server.app.iter_plugin_classes", lambda: [("policy", Policy)]
        )
        monkeypatch.setattr(auth, "verify_api_key", AsyncMock(return_value=True))
        lookup = AsyncMock(return_value=(key, principal))
        monkeypatch.setattr(trace_ingest, "_worker_binding", lookup)
        app = trace_ingest.create_trace_ingest_app(MagicMock())
    else:
        app = trace_management_app
        ctx = PluginContext(
            name="policy", app=app, cfg=app.state.server_config, plugin_cls=Policy
        )
        monkeypatch.setattr(
            app.state, "plugin_contexts", {"policy": ctx}, raising=False
        )
        lookup = AsyncMock(return_value=(principal, key))
        monkeypatch.setattr(auth, "get_user_from_api_token", lookup)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://local"
    ) as client:
        for expected in (503, 503, 401):
            if expected == 401:
                lookup.return_value = (None, None)
            response = await client.post("/v2/traces/otlp", headers=_WORKER_HEADERS)
            assert response.status_code == expected
            assert "private_" not in response.text
    assert "private_" not in caplog.text
    assert (
        caplog.text.count("stage=worker_auth cause=ConnectionRefusedError errno=111")
        == 1
    )
    assert not any(record.exc_info for record in caplog.records)


@pytest.mark.asyncio
async def test_trace_upload_redacts_wrapped_api_credential_errors(
    monkeypatch, caplog, trace_management_app
):
    from sqlalchemy.exc import OperationalError

    from gpustack.api import auth

    failure = OperationalError(
        "select sensitive_column",
        ("sensitive_parameter",),
        ConnectionRefusedError(111, "sensitive_text"),
    )
    monkeypatch.setattr(
        auth, "_get_api_token_candidates", AsyncMock(side_effect=failure)
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=trace_management_app), base_url="http://local"
    ) as client:
        result = await client.post("/v2/traces/otlp", headers=_WORKER_HEADERS)
    assert result.status_code == 503
    assert "sensitive" not in result.text
    assert "sensitive" not in caplog.text
    assert "stage=worker_auth cause=ConnectionRefusedError errno=111" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["worker_auth", "instance_lookup"])
@pytest.mark.parametrize("stall", ["cancel", "close"])
async def test_trace_lookup_deadline_does_not_wait_for_database_cleanup(
    monkeypatch, trace_db_session, caplog, stage, stall
):
    from gpustack import trace_ingest
    from gpustack.server import trace_db

    monkeypatch.setattr(trace_db, "_logged", {})
    release = asyncio.Event()
    cleaning = asyncio.Event()
    finished = asyncio.Event()
    session = trace_db_session

    async def stuck(*args, **kwargs):
        if stall == "close":
            return [] if stage == "instance_lookup" else MagicMock()
        try:
            await asyncio.Event().wait()
        finally:
            cleaning.set()
            await release.wait()

    async def close(*args):
        if stall == "close":
            cleaning.set()
            try:
                await release.wait()
            except asyncio.CancelledError:
                await release.wait()
        finished.set()

    session.__aexit__.side_effect = close
    if stage == "worker_auth":
        monkeypatch.setattr(trace_ingest, "async_session", lambda: session)
        monkeypatch.setattr(trace_ingest, "_WORKER_LOOKUP_TIMEOUT", 0.1)
        session.exec = AsyncMock(side_effect=stuck)
        app = trace_ingest.create_trace_ingest_app(MagicMock())
    else:
        monkeypatch.setattr(trace_routes, "_TRACE_INGEST_TIMEOUT", 0.1)
        monkeypatch.setattr(trace_routes.ModelInstance, "all_by_ids", stuck)
        app, tempo = _make_ingest_app(monkeypatch, "http://tempo", _tempo_response())
    app.state.trace_upload_slots = asyncio.Semaphore(1)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://local"
    ) as client:
        upload = asyncio.create_task(
            client.post(
                "/v2/traces/otlp",
                headers={"Content-Type": "application/x-protobuf", **_WORKER_HEADERS},
                content=_engine_trace_batch(7),
            )
        )
        try:
            await asyncio.wait_for(cleaning.wait(), 1)
            done, _ = await asyncio.wait([upload], timeout=0.4)
            assert done and upload.result().status_code == 503
            assert f"stage={stage} cause=TimeoutError" in caplog.text
            assert not app.state.trace_upload_slots.locked()
        finally:
            release.set()
            await asyncio.gather(upload, return_exceptions=True)
            await asyncio.wait_for(finished.wait(), 1)
        if stage == "instance_lookup":
            tempo.post.assert_not_called()


@pytest.mark.asyncio
async def test_trace_database_log_is_actionable_redacted_and_throttled(
    monkeypatch, trace_db_session, caplog
):
    from sqlalchemy.exc import OperationalError

    class DatabaseFailure(Exception):
        sqlstate = "42P01"

    app, _ = _make_ingest_app(monkeypatch, "http://tempo", _tempo_response())
    failed = OperationalError(
        "select sensitive_column",
        ("sensitive_parameter",),
        DatabaseFailure("sensitive_text"),
    )
    monkeypatch.setattr(
        trace_routes.ModelInstance, "all_by_ids", AsyncMock(side_effect=failed)
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://local"
    ) as client:
        for _ in range(2):
            response = await client.post(
                "/v2/traces/otlp",
                headers={"Content-Type": "application/x-protobuf"},
                content=_engine_trace_batch(7),
            )
            assert response.status_code == 503
            assert response.json()["message"] == "Trace ingest is unavailable"
            assert "sensitive" not in response.text and "42P01" not in response.text
    assert caplog.text.count("42P01") == 1
    assert "instance_lookup" in caplog.text
    assert "DatabaseFailure" in caplog.text
    assert "sensitive" not in caplog.text


@pytest.mark.asyncio
async def test_stalled_worker_lookup_expires_and_can_be_retried(monkeypatch):
    from gpustack import trace_ingest

    session = MagicMock()
    session.__aenter__.return_value = session
    session.exec = AsyncMock()
    cancelled = asyncio.Event()

    async def stalled(statement):
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    session.exec.side_effect = stalled
    monkeypatch.setattr(trace_ingest, "async_session", lambda: session)
    monkeypatch.setattr(trace_ingest, "_WORKER_LOOKUP_TIMEOUT", 0.05)
    app = trace_ingest.create_trace_ingest_app(MagicMock())
    path = "/v2/traces/otlp"
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://local"
    ) as client:
        response = await asyncio.wait_for(
            client.post(path, headers=_WORKER_HEADERS), timeout=2
        )
        assert response.status_code == 503
        await asyncio.wait_for(cancelled.wait(), timeout=1)
        session.__aexit__.assert_awaited_once()
        session.exec.side_effect = None
        session.exec.return_value = MagicMock()
        session.exec.return_value.first.return_value = None
        assert (await client.post(path, headers=_WORKER_HEADERS)).status_code == 401
        assert session.exec.await_count == 2


@pytest.mark.asyncio
async def test_worker_auth_does_not_hold_upload_slot_and_database_errors_return_503(
    monkeypatch,
):
    from sqlalchemy.exc import OperationalError

    from gpustack import trace_ingest

    entered = asyncio.Event()
    release = asyncio.Event()

    async def lookup(access, *, with_policy):
        entered.set()
        await release.wait()
        raise OperationalError("lookup", {}, Exception("offline"))

    read = AsyncMock(side_effect=lookup)
    monkeypatch.setattr(trace_ingest, "_worker_binding", read)
    app = trace_ingest.create_trace_ingest_app(MagicMock())
    app.state.trace_upload_slots = asyncio.Semaphore(1)
    path = "/v2/traces/otlp"
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://localhost"
    ) as client:
        first = asyncio.create_task(client.post(path, headers=_WORKER_HEADERS))
        await asyncio.wait_for(entered.wait(), timeout=2)
        try:
            assert not app.state.trace_upload_slots.locked()
            response = await asyncio.wait_for(client.post(path), timeout=2)
            assert response.status_code == 401
            assert (await client.get("/healthz")).status_code == 200
        finally:
            release.set()
        assert (await first).status_code == 503
        read.assert_awaited_once()
        assert (await client.post(path)).status_code == 401


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode,host", [("embedded", "127.0.0.1"), ("incluster", "0.0.0.0")]
)
async def test_serve_trace_ingest_listens_separately_and_reports_start_failure(
    mode, host, monkeypatch
):
    from gpustack import trace_ingest

    cfg = SimpleNamespace(
        gateway_mode=mode,
        trace_ingest_port=31082,
        use_trace_ingest_service=lambda: True,
    )
    server = MagicMock(started=False, serve=AsyncMock())
    factory = MagicMock(return_value=server)
    monkeypatch.setattr(trace_ingest.uvicorn, "Server", factory)
    with pytest.raises(SystemExit) as failure:
        await trace_ingest.serve_trace_ingest(cfg)
    assert failure.value.code == 1
    config = factory.call_args.args[0]
    assert (config.host, config.port) == (host, 31082)
    cfg.use_trace_ingest_service = lambda: False
    with pytest.raises(RuntimeError, match="not configured"):
        await trace_ingest.serve_trace_ingest(cfg)
    factory.assert_called_once()
