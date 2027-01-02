"""Verify server-side proxy session cleanup and TunnelConnection response buffer cap."""

import asyncio
import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest

from gpustack.websocket_proxy.connection import AsyncIOConnection, TunnelConnection
from gpustack.websocket_proxy.connection_manager import ConnectionManager
from gpustack.websocket_proxy.proxy_server import _handle_connect, _handle_http


@pytest.mark.asyncio
async def test_handle_http_pops_session_from_connection_manager_after_completion():
    async def echo_handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        await reader.read(1024)
        writer.write(
            b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok"
        )
        await writer.drain()
        writer.close()
        await writer.wait_closed()

    upstream = await asyncio.start_server(echo_handler, "127.0.0.1", 0)
    port = upstream.sockets[0].getsockname()[1]
    manager = ConnectionManager(websocket=None)

    client_reader = asyncio.StreamReader()
    client_reader.feed_eof()
    written = bytearray()
    mock_writer = MagicMock()
    mock_writer.write.side_effect = written.extend
    mock_writer.drain = AsyncMock()
    mock_writer.close = MagicMock()
    mock_writer.wait_closed = AsyncMock()
    client_conn = AsyncIOConnection(reader=client_reader, writer=mock_writer)

    try:
        await _handle_http(
            client_conn,
            "GET",
            f"http://127.0.0.1:{port}/health",
            {},
            manager,
        )
        assert manager.connections() == {}
    finally:
        upstream.close()
        await upstream.wait_closed()


@pytest.mark.asyncio
async def test_handle_connect_cleans_up_session_when_write_connect_established_fails():
    ws = MagicMock()
    ws.send_bytes = AsyncMock()
    manager = ConnectionManager(websocket=ws)

    session_id = uuid.uuid4()
    tunnel_conn = TunnelConnection(session_id=session_id, websocket=ws)
    tunnel_conn.set_connected()
    manager._connections[session_id] = tunnel_conn

    async def fake_connect(_target_url: str):
        return tunnel_conn

    manager.connect = fake_connect  # type: ignore[method-assign]

    client_conn = MagicMock()
    client_conn.write_connect_established = AsyncMock(
        side_effect=ConnectionResetError("client dropped before 200")
    )

    with pytest.raises(ConnectionResetError):
        await _handle_connect(client_conn, "127.0.0.1:443", manager)

    assert manager.connections() == {}
    assert tunnel_conn._closed is True


@pytest.mark.asyncio
async def test_tunnel_connection_aborts_session_when_response_buffer_exceeds_limit():
    ws = MagicMock()
    ws.send_bytes = AsyncMock()
    conn = TunnelConnection(
        session_id=uuid.uuid4(),
        websocket=ws,
        max_buffered_bytes=16,
    )
    conn.set_connected()

    await conn.handle_data(b"0123456789")
    # Second chunk crosses the 16-byte per-session limit without blocking handle_data.
    await asyncio.wait_for(conn.handle_data(b"abcdefghij"), timeout=0.5)

    with pytest.raises(BufferError):
        await conn.read(timeout=0.5)
    assert conn._closed is True


@pytest.mark.asyncio
async def test_slow_reader_gets_every_byte_by_default():
    """The tunnel has no flow control, so a reader slower than the sender must
    not lose its session to the buffer limit unless one is configured."""
    conn = TunnelConnection(session_id=uuid.uuid4(), websocket=MagicMock())
    conn.set_connected()

    chunk = b"x" * (16 * 1024 * 1024)
    for _ in range(5):
        await conn.handle_data(chunk)

    received = 0
    for _ in range(5):
        received += len(await conn.read(timeout=0.5))
    assert received == 5 * len(chunk)
    assert conn._closed is False


@pytest.mark.asyncio
async def test_overflow_notification_is_referenced_until_it_is_sent():
    """The event loop keeps only weak references to tasks."""
    ws = MagicMock()
    ws.send_bytes = AsyncMock()
    conn = TunnelConnection(session_id=uuid.uuid4(), websocket=ws, max_buffered_bytes=4)
    conn.set_connected()

    await conn.handle_data(b"too long")
    assert conn._disconnect_task is not None
    await conn._disconnect_task
    ws.send_bytes.assert_awaited_once()
