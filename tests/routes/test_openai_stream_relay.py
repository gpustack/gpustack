"""Streaming requests whose answer is not SSE, such as streamed speech."""

import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import aiohttp
import pytest
from aiohttp import web
from fastapi import FastAPI, Request
from httpx import ASGITransport, AsyncClient

from gpustack.api import middlewares
from gpustack.api.responses import StreamingResponseWithStatusCode, StreamInterrupted
from gpustack.routes.openai import _stream_response
from gpustack.schemas.model_usage import OperationEnum

_SPEECH = "/v1/audio/speech"
_CHAT = "/v1/chat/completions"


@asynccontextmanager
async def _engine(chunks, content_type, *, interrupt=False, release=None):
    """A local engine and the arguments that relay a streaming request to it."""

    async def answer(request):
        response = web.StreamResponse(headers={"Content-Type": content_type})
        await response.prepare(request)
        for index, chunk in enumerate(chunks):
            if index and release is not None:
                await release.wait()
            await response.write(chunk)
        if interrupt:
            request.transport.close()
        return response

    engine = web.Application()
    engine.router.add_post("/{path:.*}", answer)
    runner = web.AppRunner(engine)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    worker = SimpleNamespace(
        id=1,
        ip="10.0.0.5",
        port=10150,
        advertise_address=None,
        token="token",
        get_proxy_address=lambda: f"http://127.0.0.1:{port}",
    )
    try:
        async with aiohttp.ClientSession() as client:
            yield lambda path: _stream_response(
                worker, "POST", path.lstrip("/"), {}, b"{}", client, client
            )
    finally:
        await runner.cleanup()


def _app(relay, path):
    app = FastAPI()
    app.add_middleware(middlewares.RequestTimeMiddleware)
    app.add_middleware(middlewares.ModelUsageMiddleware)

    @app.post(path)
    async def infer(request: Request):
        request.state.stream = True
        request.state.user = SimpleNamespace(id=7)
        request.state.model = SimpleNamespace(id=42, name="test")
        return StreamingResponseWithStatusCode(
            relay(path), media_type="text/event-stream"
        )

    return app


@pytest.fixture
def usage(monkeypatch):
    collect = AsyncMock()
    monkeypatch.setattr(middlewares, "accumulate_gateway_metrics", collect)
    return collect


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "chunks",
    [
        pytest.param([b"\xff\xfe\x00\x80" * 500, b"\x81\r\n\n\xc3"], id="not utf-8"),
        pytest.param([b"\x00\x00" * 1000] * 2, id="silence"),
        pytest.param([b" ab \n\n cd\n", b"\nef "], id="line breaks"),
    ],
)
async def test_streamed_audio_reaches_the_client_unchanged(usage, chunks):
    async with _engine(chunks, "audio/pcm") as relay:
        transport = ASGITransport(app=_app(relay, _SPEECH))
        async with AsyncClient(transport=transport, base_url="http://server") as client:
            response = await client.post(_SPEECH)

    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/pcm"
    assert response.content == b"".join(chunks)
    usage.assert_awaited_once()
    (metric,) = usage.await_args.args[0]
    assert metric.operation == OperationEnum.AUDIO_SPEECH
    assert metric.request_count == 1
    assert metric.ttft_ms >= 0


@pytest.mark.asyncio
async def test_streamed_audio_is_not_held_until_the_engine_finishes(usage):
    release = asyncio.Event()
    received = []
    requests = [{"type": "http.request", "body": b"", "more_body": False}]

    async def receive():
        if requests:
            return requests.pop()
        await asyncio.Event().wait()

    async def send(message):
        received.append(message)
        if message.get("body"):
            release.set()

    scope = {
        "type": "http",
        "http_version": "1.1",
        "method": "POST",
        "path": _SPEECH,
        "query_string": b"",
        "headers": [],
        "state": {},
    }
    async with _engine([b"\x01\x80", b"\x02\x80"], "audio/pcm", release=release) as r:
        try:
            await asyncio.wait_for(_app(r, _SPEECH)(scope, receive, send), 10)
        finally:
            release.set()

    body = b"".join(message.get("body", b"") for message in received)
    assert body == b"\x01\x80\x02\x80"


@pytest.mark.asyncio
async def test_json_answer_to_a_streaming_request_is_metered_and_unchanged(usage):
    answer = {
        "id": "completion",
        "created": 0,
        "model": "test",
        "object": "chat.completion",
        "choices": [],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }
    body = json.dumps(answer, indent=2).encode()
    async with _engine([body], "application/json") as relay:
        transport = ASGITransport(app=_app(relay, _CHAT))
        async with AsyncClient(transport=transport, base_url="http://server") as client:
            response = await client.post(_CHAT)

    assert response.content == body
    usage.assert_awaited_once()
    (metric,) = usage.await_args.args[0]
    assert (metric.input_token, metric.output_token) == (10, 5)


@pytest.mark.asyncio
@pytest.mark.parametrize("content_type", ["audio/pcm", "text/event-stream"])
async def test_only_an_event_stream_can_end_with_an_error_event(content_type):
    chunks = []
    async with _engine([b"data: {}\n\n"], content_type, interrupt=True) as relay:
        stream = relay(_SPEECH)
        if content_type == "audio/pcm":
            with pytest.raises(StreamInterrupted):
                async for chunk, _, _ in stream:
                    chunks.append(chunk)
            assert chunks == [b"data: {}\n\n"]
        else:
            async for chunk, _, _ in stream:
                chunks.append(chunk)
            assert chunks[0] == "data: {}\n\n"
            assert "ServiceUnavailable" in chunks[-1]
