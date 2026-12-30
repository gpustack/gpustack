import asyncio
import ssl
from unittest.mock import AsyncMock, Mock

import grpc
import httpx
import pytest
from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import (
    ExportLogsServiceRequest,
    ExportLogsServiceResponse,
)
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceResponse,
)

from gpustack.observability import otlp_export as otlp
from gpustack.utils import url_security
from tests.worker import test_tls

tls_material = test_tls.tls_material

TRACE = {"endpoint": "collector:4317", "tls": True, "authorization": "Bearer test"}
LOG = {"endpoint": "https://host/custom/logs", "authorization": "Bearer test"}


@pytest.mark.asyncio
async def test_log_export_verifies_with_private_ca(monkeypatch, tmp_path, tls_material):
    ca, _, server = tls_material
    bundle = tmp_path / "ca.pem"
    bundle.write_bytes(ca)
    monkeypatch.setenv("SSL_CERT_FILE", str(bundle))
    monkeypatch.setattr(
        otlp, "_resolve_addresses", AsyncMock(return_value=["10.0.0.3"])
    )
    client = httpx.AsyncClient
    contexts = []

    def connect(**options):
        assert options["trust_env"] is False
        context = options["verify"]
        contexts.append(context)
        assert context.verify_mode == ssl.CERT_REQUIRED and context.check_hostname
        test_tls._handshake(context, server)
        return client(transport=httpx.MockTransport(accept), **options)

    def accept(request):
        return httpx.Response(
            200, stream=httpx.ByteStream(b""), headers={"Content-Type": otlp._PROTOBUF}
        )

    monkeypatch.setattr(httpx, "AsyncClient", connect)
    for _ in range(2):
        await otlp.send_batch(
            "log_export", {"endpoint": "https://server.example/logs"}, b""
        )
    assert contexts[0] is contexts[1]


@pytest.mark.asyncio
async def test_standard_trace_call_with_checked_address_and_auth(monkeypatch):
    resolve = AsyncMock(return_value=[(None, None, None, None, ("10.0.0.2", 4317))])
    monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", resolve)
    channel = AsyncMock()
    secure = Mock(return_value=channel)
    monkeypatch.setattr(otlp.grpc.aio, "secure_channel", secure)
    response = ExportTraceServiceResponse()
    export = AsyncMock(return_value=response)
    channel.unary_unary = Mock(return_value=export)
    payload, correlation_id = otlp.synthetic_batch("trace_export")
    await otlp.send_batch("trace_export", TRACE, payload)
    assert secure.call_args.args[0] == "10.0.0.2:4317"
    assert ("grpc.ssl_target_name_override", "collector") in secure.call_args.kwargs[
        "options"
    ]
    assert channel.unary_unary.call_args.args[0] == (
        "/opentelemetry.proto.collector.trace.v1.TraceService/Export"
    )
    assert export.await_args.kwargs["metadata"] == (("authorization", "Bearer test"),)
    assert export.await_args.args[0] is payload
    group = otlp.ExportTraceServiceRequest.FromString(payload).resource_spans[0]
    assert group.scope_spans[0].spans[0].trace_id.hex() == correlation_id
    response.partial_success.rejected_spans = 1
    with pytest.raises(ValueError):
        await otlp.send_batch("trace_export", TRACE, payload)
    resolve.return_value.append((None, None, None, None, ("169.254.169.254", 4317)))
    with pytest.raises(url_security.URLSecurityError):
        await otlp.send_batch("trace_export", TRACE, payload)
    assert export.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("override", [False, True])
async def test_trace_uses_custom_roots_and_falls_back_before_export_only(
    monkeypatch, tmp_path, tls_material, override
):
    ca, _, _ = tls_material
    bundle = tmp_path / "roots.pem"
    bundle.write_bytes(ca)
    monkeypatch.setenv("SSL_CERT_FILE", str(bundle))
    monkeypatch.delenv("GRPC_DEFAULT_SSL_ROOTS_FILE_PATH", raising=False)
    if override:
        monkeypatch.setenv("GRPC_DEFAULT_SSL_ROOTS_FILE_PATH", str(bundle))
        monkeypatch.delenv("SSL_CERT_FILE")
    credentials = Mock(wraps=grpc.ssl_channel_credentials)
    monkeypatch.setattr(otlp.grpc, "ssl_channel_credentials", credentials)
    ips = ["2001:db8::2", "2001:db8::2", "10.0.0.2"]
    resolve = AsyncMock(
        return_value=[(None, None, None, None, (ip, 4317)) for ip in ips]
    )
    monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", resolve)
    unreachable, ready = AsyncMock(), AsyncMock()
    unreachable.get_state = Mock(
        return_value=grpc.ChannelConnectivity.TRANSIENT_FAILURE
    )
    ready.get_state = Mock(return_value=grpc.ChannelConnectivity.READY)
    export = AsyncMock(return_value=ExportTraceServiceResponse())
    ready.unary_unary = Mock(return_value=export)
    secure = Mock(side_effect=[unreachable, ready, ready])
    monkeypatch.setattr(otlp.grpc.aio, "secure_channel", secure)
    payload, _ = otlp.synthetic_batch("trace_export")
    await otlp.send_batch("trace_export", TRACE, payload)
    assert [c.args[0] for c in secure.call_args_list] == [
        "[2001:db8::2]:4317",
        "10.0.0.2:4317",
    ]
    unreachable.unary_unary.assert_not_called()
    export.assert_awaited_once()
    export.side_effect = grpc.aio.AioRpcError(grpc.StatusCode.UNAVAILABLE, None, None)
    with pytest.raises(grpc.aio.AioRpcError):
        await otlp.send_batch("trace_export", TRACE, payload)
    assert secure.call_count == 3 and export.await_count == 2
    credentials.assert_called_once_with(root_certificates=ca)


@pytest.mark.asyncio
async def test_empty_dns_result_is_rejected(monkeypatch):
    monkeypatch.setattr(
        asyncio.get_running_loop(), "getaddrinfo", AsyncMock(return_value=[])
    )
    with pytest.raises(url_security.URLSecurityError):
        await otlp.send_batch("log_export", LOG, b"")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure", [httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadTimeout]
)
async def test_http_fallback_does_not_replay_a_sent_batch(monkeypatch, failure):
    ips = ["2001:db8::2", "10.0.0.2"]
    resolve = AsyncMock(
        return_value=[(None, None, None, None, (ip, 443)) for ip in ips]
    )
    monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", resolve)
    attempts = []

    def handler(request):
        attempts.append(request.url.host)
        assert request.headers["Host"] == request.extensions["sni_hostname"] == "host"
        if len(attempts) == 1:
            raise failure("offline")
        return httpx.Response(
            200, stream=httpx.ByteStream(b""), headers={"Content-Type": otlp._PROTOBUF}
        )

    client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: client(transport=httpx.MockTransport(handler), **kw),
    )
    if failure is httpx.ReadTimeout:
        with pytest.raises(failure):
            await otlp.send_batch("log_export", LOG, b"")
        assert attempts == ips[:1]
    else:
        await otlp.send_batch("log_export", LOG, b"")
        assert attempts == ips
    resolve.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "result", ["ok", "redirect", "rejected", "oversized", "html", "blocked"]
)
async def test_http_logs_exact_url_bounded_response(monkeypatch, result):
    resolve = AsyncMock(return_value=[(None, None, None, None, ("10.0.0.3", 443))])
    monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", resolve)
    check = AsyncMock()
    if result == "blocked":
        check.side_effect = url_security.URLSecurityError("blocked")
    monkeypatch.setattr(url_security, "async_check_host_addresses", check)
    payload, correlation_id = otlp.synthetic_batch("log_export")
    calls = []

    def handler(request):
        calls.append(request)
        assert request.method == "POST"
        assert str(request.url) == "https://10.0.0.3/custom/logs"
        assert request.headers["Host"] == request.extensions["sni_hostname"] == "host"
        assert request.headers["Authorization"] == LOG["authorization"]
        batch = ExportLogsServiceRequest.FromString(request.content)
        record = batch.resource_logs[0].scope_logs[0].log_records[0]
        assert correlation_id in record.body.string_value
        response = ExportLogsServiceResponse()
        if result == "rejected":
            response.partial_success.rejected_log_records = 1
        data = response.SerializeToString()
        if result == "oversized":
            data = b"x" * (otlp._MAX_RESPONSE + 1)
        return httpx.Response(
            307 if result == "redirect" else 200,
            stream=httpx.ByteStream(data),
            headers={
                "Content-Type": (
                    "text/html" if result == "html" else "application/x-protobuf"
                ),
                "Location": "https://other/secret",
            },
        )

    client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: client(transport=httpx.MockTransport(handler), **kw),
    )
    if result == "ok":
        await otlp.send_batch("log_export", LOG, payload)
    else:
        with pytest.raises(ValueError):
            await otlp.send_batch("log_export", LOG, payload)
    assert len(calls) == (0 if result == "blocked" else 1)
    check.assert_awaited_once()
