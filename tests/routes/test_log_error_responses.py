"""Log endpoints keep worker exception details out of client-visible streams."""

import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import aiohttp
import pytest
from aiohttp.http_exceptions import ContentLengthError, TransferEncodingError
from fastapi import HTTPException

from gpustack import envs
from gpustack.api.exceptions import HTTPException as APIHTTPException
from gpustack.api.responses import StreamInterrupted, StreamingResponseWithStatusCode
from gpustack.routes import benchmarks, cache_services, model_instances
from gpustack.schemas.benchmark import BenchmarkStateEnum
from gpustack.schemas.config import ModelInstanceProxyModeEnum
from gpustack.schemas.models import BackendEnum, ModelInstanceStateEnum
from gpustack.server import worker_request
from gpustack.worker.logs import LogOptions


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["model", "cache", "benchmark"])
@pytest.mark.parametrize("error_type", [RuntimeError, TimeoutError])
@pytest.mark.parametrize("after_chunk", [False, True])
@pytest.mark.parametrize("timeout_seconds", [3600, 0])
async def test_log_errors_keep_safe_hints_and_status(
    monkeypatch, caplog, route, error_type, after_chunk, timeout_seconds
):
    sentinel = "credential=private-test-value; /internal/config.yaml"
    monkeypatch.setattr(envs, "PROXY_TIMEOUT", 1800)
    worker = SimpleNamespace(id=1, cluster_id=1)
    request = MagicMock()
    request.app.state.server_config.log_stream_timeout_seconds = timeout_seconds

    class FailedResponse:
        status = 200
        headers = {}

        @property
        def content(self):
            return self

        async def iter_any(self):
            if after_chunk:
                yield b"model output\n"
            raise error_type(sentinel)

    @asynccontextmanager
    async def failed_request(**kwargs):
        assert kwargs["timeout"].total == (timeout_seconds or None)
        assert kwargs["timeout"].sock_connect == 5
        assert kwargs["timeout"].sock_read == (None if timeout_seconds else 1800)
        yield FailedResponse()

    @asynccontextmanager
    async def session():
        yield MagicMock()

    monkeypatch.setattr(worker_request, "_request_to_worker", failed_request)
    options = LogOptions(follow=True)
    if route == "cache":
        response = await cache_services._proxy_instance_logs(
            request, SimpleNamespace(id=7, cache_service_id=2), worker, options
        )
    elif route == "benchmark":
        benchmark = SimpleNamespace(
            id=7, name="benchmark", worker_id=1, state=BenchmarkStateEnum.RUNNING
        )
        monkeypatch.setattr(benchmarks, "async_session", session)
        monkeypatch.setattr(benchmarks, "assert_resource_visible", MagicMock())
        monkeypatch.setattr(
            benchmarks.Benchmark, "one_by_id", AsyncMock(return_value=benchmark)
        )
        monkeypatch.setattr(
            benchmarks.Worker, "one_by_id", AsyncMock(return_value=worker)
        )
        response = await benchmarks.get_benchmark_logs(request, MagicMock(), 7, options)
    else:
        monkeypatch.setattr(model_instances, "async_session", session)
        monkeypatch.setattr(
            model_instances,
            "fetch_model_instance",
            AsyncMock(
                return_value=SimpleNamespace(
                    id=7,
                    name="model",
                    restart_count=0,
                    worker_id=1,
                    cluster_id=1,
                    state=ModelInstanceStateEnum.RUNNING,
                    backend=BackendEnum.VLLM,
                    model_files=[],
                    model=None,
                    distributed_servers=None,
                )
            ),
        )
        monkeypatch.setattr(
            model_instances, "fetch_worker", AsyncMock(return_value=worker)
        )
        response = await model_instances.get_serving_logs(
            request, MagicMock(), 7, options
        )

    sent = []

    async def send(message):
        sent.append(message)

    model_timeout = route == "model" and error_type is TimeoutError
    if model_timeout and after_chunk:
        with pytest.raises(StreamInterrupted) as exc:
            await response.stream_response(send)
        assert isinstance(exc.value.__cause__, TimeoutError)
        assert sent[0]["status"] == 200
        assert sent[1:] == [
            {"type": "http.response.body", "body": b"model output\n", "more_body": True}
        ]
    else:
        await response.stream_response(send)
    body = b"".join(message.get("body", b"") for message in sent)
    if model_timeout and not after_chunk:
        assert sent[0]["status"] == 504
        assert json.loads(body)["details"]["code"] == "worker_timeout"
    else:
        assert sent[0]["status"] == (200 if after_chunk else 500)
    assert sentinel.encode() not in body
    if error_type is RuntimeError:
        assert b"Unable to read logs: RuntimeError" in body
    if error_type is TimeoutError and not model_timeout:
        assert b"timed out" in body
        expected_duration = (
            f"({timeout_seconds} seconds)".encode()
            if timeout_seconds
            else b"(idle for 1800 seconds)"
        )
        assert expected_duration in body
    assert (b"model output" in body) is after_chunk
    assert b"None seconds" not in body
    records = [r for r in caplog.records if r.exc_info]
    assert len(records) == 1
    assert records[0].name == worker_request.logger.name
    assert isinstance(records[0].exc_info[1], error_type)
    assert records[0].exc_info[2] is not None
    assert sentinel in caplog.text


def _log_response(worker, client, **kwargs):
    stream = worker_request.stream_to_worker(
        worker=worker,
        method="GET",
        path="serveLogs/7",
        proxy_client=client,
        no_proxy_client=client,
        raw=True,
        on_exception=worker_request.format_log_stream_exception,
        **kwargs,
    )
    return StreamingResponseWithStatusCode(stream)


async def _proxy_log(worker, client, **kwargs):
    sent = []

    async def send(message):
        sent.append(message)

    await _log_response(worker, client, **kwargs).stream_response(send)
    start, *chunks = sent
    assert start["type"] == "http.response.start"
    assert all(chunk["type"] == "http.response.body" for chunk in chunks)
    return start["status"], start["headers"], b"".join(c["body"] for c in chunks)


@pytest.fixture
def log_worker():
    return SimpleNamespace(
        id=1,
        cluster_id=1,
        ip="10.0.0.1",
        port=10150,
        advertise_address=None,
        token="test",
        proxy_mode=ModelInstanceProxyModeEnum.WORKER,
        get_proxy_address=lambda: None,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error, status, code",
    [
        (aiohttp.ServerDisconnectedError, 502, "worker_unreachable"),
        (ConnectionRefusedError, 502, "worker_unreachable"),
        (aiohttp.ConnectionTimeoutError, 504, "worker_timeout"),
        (aiohttp.SocketTimeoutError, 504, "worker_timeout"),
        (TimeoutError, 504, "worker_timeout"),
    ],
)
async def test_log_connection_error_before_response(log_worker, error, status, code):
    client = MagicMock(request=AsyncMock(side_effect=error("private-address")))
    actual, headers, body = await _proxy_log(
        log_worker, client, classify_log_connection_errors=True
    )
    assert actual == status
    assert headers == [(b"content-type", b"application/json")]
    assert b"private-address" not in body
    payload = json.loads(body)
    assert payload["code"] == status
    assert payload["details"] == {"code": code}


@pytest.mark.asyncio
@pytest.mark.parametrize("proxy", [None, "http://proxy:1234"])
async def test_log_tunnel_disconnected(log_worker, proxy):
    log_worker.proxy_mode = ModelInstanceProxyModeEnum.TUNNEL
    log_worker.get_proxy_address = lambda: proxy
    response = MagicMock(status=502, content_type="text/plain")
    response.read = AsyncMock(return_value=b"private tunnel failure")
    client = MagicMock(request=AsyncMock(return_value=response))
    status, headers, body = await _proxy_log(
        log_worker, client, classify_log_connection_errors=True
    )
    if proxy is None:
        client.request.assert_not_awaited()
    else:
        assert client.request.await_args.kwargs["proxy"] == proxy
    assert status == 502
    assert headers == [(b"content-type", b"application/json")]
    assert json.loads(body)["details"]["code"] == "worker_unreachable"
    assert b"private" not in body


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "for_view, content_type, tunnel_failure",
    [
        (True, "text/plain", True),
        (True, "application/json", False),
        (False, "text/plain", False),
    ],
)
async def test_source_discovery_tunnel_error(
    log_worker, for_view, content_type, tunnel_failure
):
    log_worker.proxy_mode = ModelInstanceProxyModeEnum.TUNNEL
    log_worker.get_proxy_address = lambda: "http://proxy:1234"
    instance = SimpleNamespace(
        id=7, worker_id=1, cluster_id=1, restart_count=1, distributed_servers=None
    )
    request = MagicMock()
    response = MagicMock(
        status=502,
        content_type=content_type,
        read=AsyncMock(return_value=b"private"),
        text=AsyncMock(return_value="private"),
    )
    client = request.app.state.http_client_no_proxy
    client.request = AsyncMock(return_value=response)
    with pytest.raises(APIHTTPException if tunnel_failure else HTTPException) as exc:
        await model_instances._resolve_visible_log_source(
            request, instance, log_worker, "opaque", for_view=for_view
        )
    assert exc.value.status_code == 502
    assert client.request.await_args.kwargs["proxy"] == log_worker.get_proxy_address()
    response.close.assert_called_once()
    if tunnel_failure:
        assert exc.value.details == {"code": "worker_unreachable"}
        assert "private" not in exc.value.message
    else:
        assert exc.value.detail == "Log sources are unavailable on this Worker"


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [404, 502])
async def test_log_worker_json_error_passes_through(log_worker, status):
    log_worker.proxy_mode = ModelInstanceProxyModeEnum.TUNNEL
    log_worker.get_proxy_address = lambda: "http://proxy:1234"
    body = json.dumps({"code": status, "details": {"code": "log_missing"}}).encode()
    response = MagicMock(
        status=status,
        content_type="application/json",
        headers={"content-type": "application/json"},
        read=AsyncMock(return_value=body),
    )
    client = MagicMock(request=AsyncMock(return_value=response))
    assert await _proxy_log(
        log_worker, client, classify_log_connection_errors=True
    ) == (
        status,
        [(b"content-type", b"application/json")],
        body,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("cause", [ContentLengthError, TransferEncodingError])
@pytest.mark.parametrize("after_chunk", [False, True])
async def test_log_incomplete_worker_body(log_worker, cause, after_chunk):
    async def chunks():
        if after_chunk:
            yield b"line\n"
        raise aiohttp.ClientPayloadError("private") from cause("truncated")

    response = MagicMock(status=200, headers={"content-type": "text/plain"})
    response.content.iter_any.return_value = chunks()
    client = MagicMock(request=AsyncMock(return_value=response))
    if after_chunk:
        # Clients without model log classification retain the in-band hint.
        status, headers, body = await _proxy_log(log_worker, client)
        assert status == 200
        assert headers == [(b"content-type", b"text/plain")]
        assert body == b"line\n\x1b[999;1HUnable to read logs: ClientPayloadError\n"
    else:
        status, _, body = await _proxy_log(
            log_worker, client, classify_log_connection_errors=True
        )
        assert status == 502
        assert json.loads(body)["details"]["code"] == "worker_unreachable"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error, elapsed, follow, graceful",
    [
        (TimeoutError(), 30.5, True, True),
        (TimeoutError(), 30, True, False),
        (TimeoutError("other timeout"), 31, True, False),
        (aiohttp.SocketTimeoutError(), 31, True, False),
        (aiohttp.ClientPayloadError(), 31, True, False),
        (aiohttp.ServerDisconnectedError(), 31, True, False),
        (TimeoutError(), 31, False, False),
    ],
)
async def test_only_elapsed_model_follow_deadline_ends_with_reopen_hint(
    log_worker, monkeypatch, error, elapsed, follow, graceful
):
    # aiohttp rounds the 30-second deadline from 130.5 up to 131.
    now = 100.5
    monkeypatch.setattr(asyncio.get_running_loop(), "time", lambda: now)

    async def chunks():
        nonlocal now
        yield b"first\n"
        now += elapsed - 1
        yield b"still streaming\n"
        now += 1
        raise error

    response = MagicMock(
        status=200, headers={"content-type": "application/octet-stream"}
    )
    response.content.iter_any.return_value = chunks()
    client = MagicMock(request=AsyncMock(return_value=response))
    proxy = _log_response(
        log_worker,
        client,
        params={"follow": follow},
        timeout=worker_request.build_log_stream_timeout(True, 30),
        classify_log_connection_errors=True,
    )
    send = AsyncMock()
    if graceful:
        await proxy.stream_response(send)
    else:
        with pytest.raises(StreamInterrupted):
            await proxy.stream_response(send)
    start, *messages = [call.args[0] for call in send.await_args_list]
    assert start["status"] == 200
    assert [msg["body"] for msg in messages[:2]] == [b"first\n", b"still streaming\n"]
    if graceful:
        assert messages[2]["body"] == (
            b"\x1b[999;1HLog stream timed out (30 seconds). Please reopen the log page.\n"
        )
        assert messages[3] == {
            "type": "http.response.body",
            "body": b"",
            "more_body": False,
        }
    else:
        assert len(messages) == 2 and messages[-1]["more_body"]
    response.close.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        aiohttp.ClientPayloadError,
        aiohttp.ServerDisconnectedError,
        worker_request.WorkerTunnelDisconnected,
        ConnectionResetError,
        aiohttp.SocketTimeoutError,
    ],
)
async def test_model_log_disconnect_leaves_body_incomplete(log_worker, error):
    async def chunks():
        yield b"line\n"
        raise error("private")

    response = MagicMock(status=200, headers={"content-type": "text/plain"})
    response.content.iter_any.return_value = chunks()
    client = MagicMock(request=AsyncMock(return_value=response))
    proxy = _log_response(log_worker, client, classify_log_connection_errors=True)
    send = AsyncMock()
    with pytest.raises(StreamInterrupted) as exc:
        await proxy.stream_response(send)
    assert isinstance(exc.value.__cause__, error)
    assert [call.args[0] for call in send.await_args_list] == [
        {
            "type": "http.response.start",
            "status": 200,
            "headers": [(b"content-type", b"text/plain")],
        },
        {"type": "http.response.body", "body": b"line\n", "more_body": True},
    ]
    response.close.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error, options",
    [
        (aiohttp.ServerDisconnectedError, {}),
        (aiohttp.ClientError, {"classify_log_connection_errors": True}),
        (aiohttp.ClientPayloadError, {"classify_log_connection_errors": True}),
    ],
)
async def test_unclassified_log_errors_keep_stream_format(log_worker, error, options):
    client = MagicMock(request=AsyncMock(side_effect=error("private")))
    assert await _proxy_log(log_worker, client, **options) == (
        500,
        [],
        f"\x1b[999;1HUnable to read logs: {error.__name__}\n".encode(),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["model", "cache", "benchmark"])
async def test_non_follow_log_reads_use_idle_timeout_without_total_deadline(
    monkeypatch, route
):
    worker = SimpleNamespace(id=1, cluster_id=1)
    request = MagicMock()
    request.app.state.server_config.log_stream_timeout_seconds = 3600
    captured = {}

    class OKResponse:
        status = 200
        headers = {}

        @property
        def content(self):
            return self

        async def iter_any(self):
            yield b"line 1\n"

        async def read(self):
            return b"line 1\n"

    @asynccontextmanager
    async def ok_request(**kwargs):
        captured["timeout"] = kwargs["timeout"]
        yield OKResponse()

    @asynccontextmanager
    async def session():
        yield MagicMock()

    monkeypatch.setattr(worker_request, "_request_to_worker", ok_request)
    options = LogOptions(tail=-1, follow=False)
    if route == "cache":
        response = await cache_services._proxy_instance_logs(
            request, SimpleNamespace(id=7, cache_service_id=2), worker, options
        )
    elif route == "benchmark":
        benchmark = SimpleNamespace(
            id=7, name="benchmark", worker_id=1, state=BenchmarkStateEnum.COMPLETED
        )
        monkeypatch.setattr(benchmarks, "async_session", session)
        monkeypatch.setattr(benchmarks, "assert_resource_visible", MagicMock())
        monkeypatch.setattr(
            benchmarks.Benchmark, "one_by_id", AsyncMock(return_value=benchmark)
        )
        monkeypatch.setattr(
            benchmarks.Worker, "one_by_id", AsyncMock(return_value=worker)
        )
        response = await benchmarks.get_benchmark_logs(request, MagicMock(), 7, options)
    else:
        monkeypatch.setattr(model_instances, "async_session", session)
        monkeypatch.setattr(
            model_instances,
            "fetch_model_instance",
            AsyncMock(
                return_value=SimpleNamespace(
                    id=7,
                    name="model",
                    restart_count=0,
                    worker_id=1,
                    cluster_id=1,
                    state=ModelInstanceStateEnum.RUNNING,
                    backend=BackendEnum.VLLM,
                    model_files=[],
                    model=None,
                    distributed_servers=None,
                )
            ),
        )
        monkeypatch.setattr(
            model_instances, "fetch_worker", AsyncMock(return_value=worker)
        )
        response = await model_instances.get_serving_logs(
            request, MagicMock(), 7, options
        )

    if hasattr(response, "stream_response"):
        sent = []

        async def send(message):
            sent.append(message)

        await response.stream_response(send)
        assert sent[0]["status"] == 200
    else:
        assert response.status_code == 200

    assert captured["timeout"].total is None
    assert captured["timeout"].sock_connect == 5
    assert captured["timeout"].sock_read == 120
