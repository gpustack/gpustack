"""Regression tests for ``StreamingResponseWithStatusCode``.

The response only learns its status code from the first chunk of the content
iterator, so nothing has been sent yet while it waits for that chunk. When the
client disconnects during that wait, Starlette cancels the streaming task and
returns without sending a single ASGI message; a ``BaseHTTPMiddleware`` that
buffers the response then has nothing to forward and reports "No response
returned." as a server error. The response must close itself with 499 instead.
"""

import asyncio
import logging
from types import SimpleNamespace

import pytest
from anyio import BrokenResourceError, ClosedResourceError

from gpustack.api.middlewares import (
    ModelUsageMiddleware,
    RefreshTokenMiddleware,
    RequestTimeMiddleware,
)
from gpustack.api.responses import StreamingResponseWithStatusCode
from starlette.requests import ClientDisconnect

_PATH = "/v2/model-instances/1/logs"


class _JwtManager:
    def decode_jwt_token(self, token):
        return None


def _scope():
    return {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": _PATH,
        "raw_path": _PATH.encode(),
        "query_string": b"",
        "root_path": "",
        "headers": [],
        "client": ("127.0.0.1", 1234),
        "server": ("testserver", 80),
        "app": SimpleNamespace(state=SimpleNamespace(jwt_manager=_JwtManager())),
    }


def _receiver(disconnect):
    """Deliver the request body first, then disconnect (or stay silent).

    A real GET request delivers ``http.request`` with ``more_body=False``
    before ``http.disconnect``, so the disconnect arrives while the response is
    still waiting for its first chunk.
    """
    calls = {"n": 0}
    idle = asyncio.Event()

    async def receive():
        calls["n"] += 1
        if calls["n"] == 1:
            return {"type": "http.request", "body": b"", "more_body": False}
        if disconnect:
            return {"type": "http.disconnect"}
        await idle.wait()

    return receive


def _collector():
    messages = []

    async def send(message):
        messages.append(message)

    return messages, send


def _status_stream_app(body):
    """Mirror the middleware order from ``gpustack/server/app.py``."""

    class Handler:
        def __init__(self):
            self.closed = False

        async def __call__(self, scope, receive, send):
            async def content():
                try:
                    async for chunk in body():
                        yield chunk
                finally:
                    self.closed = True

            await StreamingResponseWithStatusCode(content())(scope, receive, send)

    handler = Handler()
    app = RequestTimeMiddleware(handler)
    app = ModelUsageMiddleware(app)
    app = RefreshTokenMiddleware(app)
    return app, handler


def _starts(messages):
    return [m["status"] for m in messages if m["type"] == "http.response.start"]


async def _chunks(*items):
    for item in items:
        yield item


@pytest.mark.asyncio
async def test_a_disconnect_before_the_first_chunk_returns_499(caplog):
    """A pre-response disconnect is a client condition, not a server error."""

    async def body():
        await asyncio.sleep(3600)
        yield (b"first", {}, 200)

    app, handler = _status_stream_app(body)
    messages, send = _collector()

    with caplog.at_level(logging.ERROR):
        await asyncio.wait_for(app(_scope(), _receiver(disconnect=True), send), 5)

    assert _starts(messages) == [499]
    assert handler.closed is True
    assert [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR] == []


@pytest.mark.asyncio
async def test_a_disconnect_before_the_first_chunk_closes_the_iterator():
    """The upstream generator must be closed, not left dangling."""

    async def body():
        try:
            await asyncio.sleep(3600)
            yield (b"first", {}, 200)
        finally:
            handler_closed.set()

    handler_closed = asyncio.Event()
    app, _ = _status_stream_app(body)
    messages, send = _collector()

    await asyncio.wait_for(app(_scope(), _receiver(disconnect=True), send), 5)

    assert handler_closed.is_set()
    assert _starts(messages) == [499]


@pytest.mark.asyncio
async def test_a_stream_with_content_still_starts_once_with_its_status():
    """The 499 fallback must not fire for a normal response."""
    app, _ = _status_stream_app(
        lambda: _chunks((b"first", {}, 200), (b"second", {}, 200))
    )
    messages, send = _collector()

    await asyncio.wait_for(app(_scope(), _receiver(disconnect=False), send), 5)

    assert _starts(messages) == [200]
    bodies = [m["body"] for m in messages if m["type"] == "http.response.body"]
    assert bodies == [b"first", b"second", b""]


@pytest.mark.asyncio
async def test_an_empty_iterator_still_returns_503_once():
    """The 503 fallback sends its own start; no extra 499 must follow."""
    app, _ = _status_stream_app(lambda: _chunks())
    messages, send = _collector()

    await asyncio.wait_for(app(_scope(), _receiver(disconnect=False), send), 5)

    assert _starts(messages) == [503]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        OSError(32, "Broken pipe"),
        ClientDisconnect(),
        ClosedResourceError(),
        BrokenResourceError(),
    ],
)
async def test_a_transport_that_closed_does_not_raise_again(caplog, error):
    """A peer that is gone cannot be told about the 499, and that is fine."""

    async def body():
        await asyncio.sleep(3600)
        yield (b"first", {}, 200)

    async def send(message):
        raise error

    with caplog.at_level(logging.DEBUG):
        await asyncio.wait_for(
            StreamingResponseWithStatusCode(body())(_scope(), _receiver(True), send), 5
        )

    assert [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR] == []


@pytest.mark.asyncio
async def test_a_streaming_error_keeps_the_traceback(caplog):
    """A real failure while streaming keeps its 500 body and its traceback."""

    async def body():
        yield (b"first", {}, 200)
        raise RuntimeError("upstream broke")

    app, _ = _status_stream_app(body)
    messages, send = _collector()

    with caplog.at_level(logging.ERROR):
        await asyncio.wait_for(app(_scope(), _receiver(disconnect=False), send), 5)

    assert _starts(messages) == [200]
    assert any(
        r.levelno >= logging.ERROR and "upstream broke" in r.getMessage()
        for r in caplog.records
    )
