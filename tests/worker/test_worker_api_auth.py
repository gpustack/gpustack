from types import SimpleNamespace
from unittest.mock import ANY, AsyncMock, MagicMock

import httpx
import pytest
import pytest_asyncio

from gpustack.worker import worker as worker_module


@pytest_asyncio.fixture
async def worker_app(monkeypatch, tmp_path, request):
    worker = worker_module.Worker.__new__(worker_module.Worker)
    worker._config = SimpleNamespace(
        data_dir=tmp_path,
        disable_openapi_docs=False,
        effective_trace_otlp_endpoint=getattr(request, "param", None),
        token="registration-token",
        get_server_url=lambda: "http://server",
        get_api_port=lambda embedded: 10150,
    )
    worker._address = "127.0.0.1"
    worker._is_embedded = True
    worker._serve_manager = MagicMock()
    worker._serve_manager.is_instance_asleep.return_value = False
    server = MagicMock()
    server.return_value.serve = AsyncMock()
    monkeypatch.setattr(worker_module.uvicorn, "Server", server)
    monkeypatch.setattr(worker_module, "read_worker_token", lambda _: "worker-token")
    monkeypatch.setattr(worker_module, "setup_logging", lambda: None)

    await worker._serve_apis()
    app = server.call_args.args[0].app
    http_client = MagicMock()
    http_client.get.return_value.__aenter__ = AsyncMock(
        return_value=SimpleNamespace(status=200)
    )
    app.state.http_client_no_proxy = http_client
    return app


@pytest.mark.asyncio
@pytest.mark.parametrize("header", ["Authorization", "X-API-Key"])
async def test_inference_key_cannot_read_worker_files(worker_app, tmp_path, header):
    target = tmp_path / "private-file"
    target.write_text("private")
    credential = "inference-only-key"
    headers = {
        header: f"Bearer {credential}" if header == "Authorization" else credential,
        "X-Higress-Llm-Model": "allowed-model",
    }
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=worker_app), base_url="http://worker"
    ) as client:
        response = await client.get(
            "/files/file-exists", params={"path": str(target)}, headers=headers
        )

    assert response.status_code == 401
    worker_app.state.http_client_no_proxy.get.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("header", ["Authorization", "X-API-Key"])
@pytest.mark.parametrize(
    "method, path",
    [
        ("GET", "/v2/config"),
        ("PUT", "/v2/config"),
        ("GET", "/debug/log_level"),
        ("PUT", "/debug/log_level"),
        ("GET", "/debug/memory"),
        ("GET", "/serveLogs/8"),
        ("GET", "/serveLogOptions/8"),
        ("GET", "/cacheServiceInstanceLogs/8"),
        ("GET", "/benchmark_logs/8"),
        ("GET", "/files/model-config?path=/private/config.json"),
        ("GET", "/files/model-weight-size?path=/private"),
        ("GET", "/files/safetensors-tensors?path=/private&marker=.engram."),
        ("POST", "/files/parse-gguf"),
        ("GET", "/cluster-proxy/api/v1/secrets"),
        ("POST", "/cluster-proxy/api/v1/namespaces"),
        ("PUT", "/cluster-proxy/api/v1/namespaces/example"),
        ("PATCH", "/cluster-proxy/api/v1/namespaces/example"),
        ("DELETE", "/cluster-proxy/api/v1/namespaces/example"),
    ],
)
async def test_management_routes_reject_inference_key(worker_app, method, path, header):
    credential = "inference-only-key"
    headers = {
        header: f"Bearer {credential}" if header == "Authorization" else credential,
        "X-Higress-Llm-Model": "allowed-model",
    }
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=worker_app), base_url="http://worker"
    ) as client:
        response = await client.request(method, path, headers=headers)

    assert response.status_code == 401
    worker_app.state.http_client_no_proxy.get.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("header", ["Authorization", "X-API-Key"])
@pytest.mark.parametrize(
    "method, path",
    [
        ("GET", "/v2/config"),
        ("PUT", "/v2/config"),
        ("GET", "/debug/log_level"),
        ("PUT", "/debug/log_level"),
        ("GET", "/debug/memory"),
        ("GET", "/serveLogs/8"),
        ("GET", "/serveLogOptions/8"),
        ("GET", "/cacheServiceInstanceLogs/8"),
        ("GET", "/benchmark_logs/8"),
        ("GET", "/files/file-exists?path=/private"),
        ("GET", "/files/model-config?path=/private/config.json"),
        ("GET", "/files/model-weight-size?path=/private"),
        ("GET", "/files/safetensors-tensors?path=/private&marker=.engram."),
        ("POST", "/files/parse-gguf"),
        ("GET", "/cluster-proxy/api/v1/secrets"),
        ("POST", "/cluster-proxy/api/v1/namespaces"),
        ("PUT", "/cluster-proxy/api/v1/namespaces/example"),
        ("PATCH", "/cluster-proxy/api/v1/namespaces/example"),
        ("DELETE", "/cluster-proxy/api/v1/namespaces/example"),
        ("GET", "/port-reservations"),
    ],
)
async def test_management_routes_reject_registration_token(
    worker_app, method, path, header
):
    credential = "registration-token"
    headers = {
        header: f"Bearer {credential}" if header == "Authorization" else credential,
        "X-Higress-Llm-Model": "allowed-model",
    }
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=worker_app), base_url="http://worker"
    ) as client:
        response = await client.request(method, path, headers=headers)

    assert response.status_code == 401
    worker_app.state.http_client_no_proxy.get.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "credential, path, expected_status",
    [
        ("worker-token", "/debug/log_level", 200),
        ("registration-token", "/debug/log_level", 401),
        ("worker-token", "/proxy/v1/models", 400),
        ("registration-token", "/proxy/v1/models", 400),
    ],
)
@pytest.mark.parametrize("header", ["Authorization", "X-API-Key"])
async def test_control_plane_tokens_remain_authorized(
    worker_app, credential, header, path, expected_status
):
    headers = {
        header: f"Bearer {credential}" if header == "Authorization" else credential,
        "X-Higress-Llm-Model": "allowed-model",
    }
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=worker_app), base_url="http://worker"
    ) as client:
        response = await client.get(path, headers=headers)

    assert response.status_code == expected_status
    if expected_status == 400:
        # An authorized proxy request reaches the proxy's target-port validation.
        assert "Missing target port" in response.text
    worker_app.state.http_client_no_proxy.get.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("header", ["Authorization", "X-API-Key"])
@pytest.mark.parametrize("server_status", [200, 401, 403, 500])
async def test_proxy_rejects_user_credentials_without_server_auth(
    worker_app, header, server_status
):
    http_client = worker_app.state.http_client_no_proxy
    http_client.get.return_value.__aenter__.return_value.status = server_status
    credential = "inference-only-key"
    headers = {
        header: f"Bearer {credential}" if header == "Authorization" else credential,
        "X-Higress-Llm-Model": "allowed-model",
    }
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=worker_app), base_url="http://worker"
    ) as client:
        response = await client.get("/proxy/v1/models", headers=headers)

    assert response.status_code == 401
    http_client.get.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/debug/log_level", "/proxy/v1/models"])
@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"X-Higress-Llm-Model": "allowed-model"},
        {"Authorization": "Bearer inference-only-key"},
        {"X-API-Key": "inference-only-key"},
    ],
)
async def test_missing_credentials_or_model_header_are_rejected(
    worker_app, path, headers
):
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=worker_app), base_url="http://worker"
    ) as client:
        response = await client.get(path, headers=headers)

    assert response.status_code == 401
    worker_app.state.http_client_no_proxy.get.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("worker_app", ["collector:4317"], indirect=True)
@pytest.mark.parametrize("credential", ["worker-token", "registration-token"])
@pytest.mark.parametrize("header", ["Authorization", "X-API-Key"])
@pytest.mark.parametrize(
    "path",
    [
        "/v1/chat/completions",
        "/v1-openai/chat/completions",
        "/v2/rerank",
        "/v1/complete",
        "/v1/messages/count_tokens",
    ],
)
async def test_failed_worker_routes_cannot_poison_trace_batch(
    worker_app, monkeypatch, credential, header, path
):
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )
    from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
    from gpustack.api.exceptions import ServiceUnavailableException
    from gpustack.routes import request_traces
    from gpustack.utils.model_instance_workers import ModelInstanceEndpoint

    exporter = InMemorySpanExporter()
    provider = TracerProvider(
        resource=Resource.create({"service.name": "gpustack.worker"})
    )
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    worker_app.state.inference_tracer = provider.get_tracer(__name__)
    endpoint = ModelInstanceEndpoint(42, 7, 1, 9900)
    lookup = worker_app.state.get_instance_endpoint_by_model_instance_id
    lookup.side_effect = [None, ServiceUnavailableException()] + [endpoint] * 5
    auth_headers = {
        header: f"Bearer {credential}" if header == "Authorization" else credential
    }

    async def chunks(_size):
        yield b'{"ok":true}'

    upstream = worker_app.state.http_client_no_proxy
    upstream.request = AsyncMock(
        return_value=SimpleNamespace(
            status=200,
            headers={"content-type": "application/json"},
            content=SimpleNamespace(iter_chunked=chunks),
            close=MagicMock(),
        )
    )
    worker_app.state.http_client = upstream
    worker_app.state.worker_ip_getter = lambda: "127.0.0.1"
    worker_app.state.record_successful_inference = MagicMock()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=worker_app), base_url="http://worker"
    ) as client:
        for target, credentials, expected in [
            (None, auth_headers, 404),
            ("invalid", auth_headers, 404),
            ("model-42-7.static", auth_headers, 503),
            ("model-42-7.static", auth_headers, 503),
            ("model-42-7.static", {}, 401),
            ("model-42-7.static", {"Authorization": "Bearer wrong-token"}, 401),
            ("model-42-7.static", {"X-API-Key": "wrong-token"}, 401),
            (
                "model-42-7.static",
                {"Authorization": "Bearer wrong-token", "X-API-Key": "worker-token"},
                401,
            ),
        ]:
            headers = {
                **credentials,
                "traceparent": f"00-{'a' * 32}-{'b' * 16}-01",
            }
            if target:
                headers["X-GPUStack-Model-Instance"] = target
            response = await client.post(path, headers=headers)
            assert response.status_code == expected
            assert not exporter.get_finished_spans()
        upstream.request.assert_not_awaited()

        trace_id, parent_id = "c" * 32, "d" * 16
        response = await client.post(
            path,
            headers={
                **auth_headers,
                "X-GPUStack-Model-Instance": "model-42-7.static",
                "traceparent": f"00-{trace_id}-{parent_id}-01",
            },
        )
        assert response.status_code == 200
    (span,) = exporter.get_finished_spans()
    assert span.attributes["http.response.status_code"] == 200
    assert span.context.trace_id == int(trace_id, 16)
    assert span.parent.span_id == int(parent_id, 16)
    batch = encode_spans((span,))
    lookup_instance = AsyncMock(
        return_value=[
            SimpleNamespace(
                id=7, model_id=42, cluster_id=3, worker_id=1, deleted_at=None
            )
        ]
    )
    monkeypatch.setattr(request_traces.ModelInstance, "all_by_ids", lookup_instance)
    session = object()
    session_factory = MagicMock()
    session_factory.return_value.__aenter__.return_value = session
    monkeypatch.setattr(request_traces, "async_session", session_factory)
    await request_traces._authorize_trace_batch(
        batch.SerializeToString(), "", SimpleNamespace(id=1, cluster_id=3)
    )
    lookup_instance.assert_awaited_once_with(session, [7], options=ANY)
    provider.shutdown()
