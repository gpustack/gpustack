"""Tests for the shared websocket_proxy uvicorn server helper."""

import asyncio
import socket
import pytest
import uvicorn

from gpustack.websocket_proxy.message_server import MessageServerHandler
from tests.websocket_proxy.server_helper import (
    start_websocket_server,
    stop_websocket_server,
)


@pytest.mark.asyncio
async def test_start_websocket_server_waits_until_listening(monkeypatch):
    """`start_websocket_server` must not return until uvicorn finishes startup."""
    original_serve = uvicorn.Server.serve

    async def delayed_serve(self, sockets=None):
        await asyncio.sleep(0.05)
        await original_serve(self, sockets=sockets)

    monkeypatch.setattr(uvicorn.Server, "serve", delayed_serve)

    handler = MessageServerHandler(
        listen_address="127.0.0.1",
        listen_port=0,
        proxy_port=0,
    )
    server, task, port = await start_websocket_server(handler, "127.0.0.1", 0)
    try:
        assert server.started is True
        # Connection succeeds immediately with no extra sleep.
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        writer.close()
        await writer.wait_closed()
        assert reader is not None
    finally:
        await stop_websocket_server(server, task)


@pytest.mark.asyncio
async def test_start_websocket_server_fails_fast_and_closes_socket(monkeypatch):
    """Startup errors must surface immediately and close the pre-bound socket."""
    bound_sockets = []

    async def failing_serve(self, sockets=None):
        if sockets:
            bound_sockets.extend(sockets)
        raise SystemExit(1)

    monkeypatch.setattr(uvicorn.Server, "serve", failing_serve)

    handler = MessageServerHandler(
        listen_address="127.0.0.1",
        listen_port=0,
        proxy_port=0,
    )
    with pytest.raises(RuntimeError, match="failed to start"):
        await start_websocket_server(handler, "127.0.0.1", 0)

    assert len(bound_sockets) == 1
    assert isinstance(bound_sockets[0], socket.socket)
    assert bound_sockets[0].fileno() == -1


@pytest.mark.asyncio
async def test_stop_websocket_server_propagates_caller_cancellation():
    """Cancelling the caller of `stop_websocket_server` must propagate CancelledError."""

    class DummyServer:
        should_exit = False

    started = asyncio.Event()

    async def slow_server():
        started.set()
        await asyncio.sleep(10)

    server = DummyServer()
    server_task = asyncio.create_task(slow_server())
    await started.wait()

    stopper_task = asyncio.create_task(
        stop_websocket_server(server, server_task, timeout=5.0)
    )
    await asyncio.sleep(0)
    stopper_task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await stopper_task

    assert server.should_exit is True
    assert server_task.cancelled() is True


@pytest.mark.asyncio
async def test_stop_websocket_server_ignores_already_cancelled_server_task():
    """Suppress CancelledError when only `server_task` itself was cancelled."""

    class DummyServer:
        should_exit = False

    server_task = asyncio.create_task(asyncio.sleep(10))
    server_task.cancel()

    await stop_websocket_server(DummyServer(), server_task, timeout=5.0)
    assert server_task.cancelled() is True
