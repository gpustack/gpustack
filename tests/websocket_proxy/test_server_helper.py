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
