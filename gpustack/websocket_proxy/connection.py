#!/usr/bin/env python3
"""
TunnelConnection - Represents a tunnel connection to target server
"""

from abc import ABC, abstractmethod
import asyncio
import logging
import uuid
from functools import partial
from typing import Optional, Union, TYPE_CHECKING, Callable, Coroutine, Any
from fastapi import HTTPException

from gpustack import envs

if TYPE_CHECKING:
    from websockets.client import ClientConnection
    from websockets.server import ServerConnection
    from starlette.websockets import WebSocket as StarletteWebSocket

from .message import DataMessage, DisconnectMessage, pack_message

logger = logging.getLogger(__name__)

_OVERFLOW_DISCONNECT_TIMEOUT_SECONDS = 5.0


class IOConnection(ABC):
    @abstractmethod
    async def read(self, n: int = -1, timeout: Optional[float] = None) -> bytes:
        pass

    @abstractmethod
    async def write(self, data: bytes) -> None:
        pass

    @abstractmethod
    async def close(self) -> None:
        pass


class AsyncIOConnection(IOConnection):
    writer: asyncio.StreamWriter
    reader: asyncio.StreamReader
    session_id: Optional[uuid.UUID]

    def __init__(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        session_id: Optional[uuid.UUID] = None,
    ):
        self.reader = reader
        self.writer = writer
        self.session_id = session_id

    async def read(self, n: int = -1, timeout: Optional[float] = None) -> bytes:
        if timeout is not None:
            return await asyncio.wait_for(self.reader.read(n), timeout)
        return await self.reader.read(n)

    async def write(self, data: bytes) -> None:
        self.writer.write(data)
        await self.writer.drain()

    async def close(self) -> None:
        self.writer.close()
        await self.writer.wait_closed()

    async def send_error(self, code: int, message: str) -> None:
        """Send error response to client with message in body"""
        reason_phrases = {
            400: "Bad Request",
            502: "Bad Gateway",
            503: "Service Unavailable",
        }
        reason = reason_phrases.get(code, "Error")
        response = f"HTTP/1.1 {code} {reason}\r\n"
        response += "Content-Type: text/plain\r\n"
        response += f"Content-Length: {len(message)}\r\n"
        response += "Connection: close\r\n"
        response += "\r\n"
        response += message
        await self.write(response.encode())

    async def write_connect_established(self) -> None:
        """Send 200 Connection Established response to client"""
        response = b"HTTP/1.1 200 Connection Established\r\n\r\n"
        await self.write(response)


class TunnelConnection(IOConnection):
    """Represents a tunnel connection to target server"""

    def __init__(
        self,
        session_id: uuid.UUID,
        websocket: Union[
            "ClientConnection", "ServerConnection", "StarletteWebSocket", None
        ],
        *,
        max_buffered_bytes: Optional[int] = None,
    ) -> None:
        self.session_id = session_id
        self.websocket = websocket
        # Connection state
        self._pending_future: Optional[asyncio.Future[bool]] = (
            asyncio.get_running_loop().create_future()
        )
        # Response tracking queue for WebSocket tunnel mode
        self._response_queue: asyncio.Queue[bytes] = asyncio.Queue()
        self._max_buffered_bytes: int = (
            envs.TUNNEL_MAX_SESSION_BUFFER_BYTES
            if max_buffered_bytes is None
            else max_buffered_bytes
        )
        self._queued_bytes: int = 0
        self._read_error: Optional[Exception] = None
        # Keeps the overflow notification alive: the event loop holds only a
        # weak reference to its tasks.
        self._disconnect_task: Optional[asyncio.Task] = None
        self._connection_error: Optional[Exception] = None
        self._closed: bool = False
        self._eof_sent: bool = False

    @property
    def is_pending(self) -> bool:
        """Check if connection is in pending state (waiting for response)"""
        return self._pending_future is not None and not self._pending_future.done()

    @property
    def is_connected(self) -> bool:
        """Check if connection is established"""
        return self._pending_future is None and self._connection_error is None

    @property
    def connect_result(self) -> asyncio.Future[bool]:
        """Get the future representing the connection state"""
        return self._pending_future

    def set_connected(self) -> None:
        """Mark connection as connected"""
        if self._pending_future is None:
            logger.warning(
                f"set_connected called but no pending future, session_id={self.session_id}"
            )
            return
        if self._pending_future and not self._pending_future.done():
            self._pending_future.set_result(True)
        self._pending_future = None

    def connect_error(self, error: Exception) -> None:
        """Mark connection as failed with error"""
        if self._pending_future is None:
            logger.warning(
                f"connect_error called but no pending future, session_id={self.session_id}, error={error}"
            )
            return
        if self._pending_future and not self._pending_future.done():
            self._pending_future.set_exception(error)
        self._connection_error = error
        self._pending_future = None

    async def _send_to_websocket(self, data: bytes) -> None:
        """Send data to WebSocket, compatible with Starlette and websockets library"""
        if hasattr(self.websocket, 'send_bytes'):
            await self.websocket.send_bytes(data)
        else:
            await self.websocket.send(data)

    async def handle_data(self, data: bytes) -> None:
        """Handle data received from WebSocket, forward to target"""
        logger.trace(
            f"[Tunnel] handle_data: session_id={self.session_id}, {len(data)} bytes"
        )
        if not self.is_connected or self._closed:
            if not self.is_connected:
                logger.warning(
                    f"[Tunnel] Connection is pending or failed, ignoring data until connected, session_id={self.session_id}"
                )
            return

        if not data:
            logger.trace("[Tunnel] Empty data received, signaling EOF")
        else:
            if (
                self._max_buffered_bytes > 0
                and (self._queued_bytes + len(data)) > self._max_buffered_bytes
            ):
                logger.error(
                    f"[Tunnel] Session {self.session_id} exceeded max response buffer "
                    f"({self._max_buffered_bytes} bytes), aborting session"
                )
                self._read_error = BufferError(
                    f"Tunnel session {self.session_id} exceeded response buffer limit "
                    f"({self._max_buffered_bytes} bytes)"
                )
                self._drain_response_queue()
                await self.close(notify_peer=False)
                self._disconnect_task = asyncio.create_task(
                    self._send_bounded_disconnect()
                )
                return
            logger.trace(f"[Tunnel] Queuing {len(data)} bytes for response tracking")
            self._queued_bytes += len(data)
        await self._response_queue.put(data)
        return

    async def _send_bounded_disconnect(self) -> None:
        try:
            msg = DisconnectMessage(session_id=self.session_id)
            await asyncio.wait_for(
                self._send_to_websocket(pack_message(msg)),
                timeout=_OVERFLOW_DISCONNECT_TIMEOUT_SECONDS,
            )
        except Exception as e:
            logger.trace(
                f"[Tunnel] Failed to send overflow DisconnectMessage: {e}, "
                f"session_id={self.session_id}"
            )

    def _drain_response_queue(self) -> None:
        while not self._response_queue.empty():
            try:
                self._response_queue.get_nowait()
            except asyncio.QueueEmpty:
                break
        self._queued_bytes = 0

    def _signal_eof(self) -> None:
        if not self._eof_sent:
            self._eof_sent = True
            self._response_queue.put_nowait(b"")

    # Followings methods are for compatibility with IOConnection interface, used in tunnel function
    async def close(self, *, notify_peer: bool = True) -> None:
        """Close connection"""
        if not notify_peer:
            self._closed = True
            self._signal_eof()
            return
        if self._closed:
            self._signal_eof()
            return
        self._closed = True
        # Send disconnect message to WebSocket
        logger.trace(
            f"[Tunnel] Closing connection, sending DisconnectMessage, session_id={self.session_id}"
        )
        try:
            msg = DisconnectMessage(session_id=self.session_id)
            await self._send_to_websocket(pack_message(msg))
        except Exception as e:
            logger.trace(
                f"[Tunnel] Failed to send DisconnectMessage (websocket may already be closed): {e}, session_id={self.session_id}"
            )
        finally:
            # Unblock pending reads even if the send above did not finish: a
            # send cancelled by a bounded close raises CancelledError, which
            # the clause above does not catch.
            self._signal_eof()

    async def read(self, _n: int = -1, timeout: float = 3000.0) -> bytes:
        if self._read_error is not None:
            raise self._read_error
        chunk = await asyncio.wait_for(self._response_queue.get(), timeout=timeout)
        if chunk:
            self._queued_bytes = max(0, self._queued_bytes - len(chunk))
        elif self._read_error is not None:
            raise self._read_error
        return chunk

    async def write(self, data: bytes) -> None:
        """Send data to WebSocket"""
        logger.trace(
            f"[Tunnel] Sending {len(data)} bytes to WebSocket, session_id={self.session_id}"
        )
        msg = DataMessage(session_id=self.session_id, data=data)
        await self._send_to_websocket(pack_message(msg))


async def relay(
    reader: IOConnection,
    writer: IOConnection,
    name: str,
    coalesce_seconds: float = 0,
) -> None:
    """Relay data from ``reader`` to ``writer`` until EOF or error.

    Reads in 8 KiB chunks and writes each to the writer. Closes the writer
    when the reader signals EOF (empty bytes) or raises an exception.

    With ``coalesce_seconds``, each write is followed by that pause before the
    next read, which then takes up to 64 KiB: what arrived during the pause
    is forwarded as one write. A read that finds nothing still returns as soon
    as data arrives, so the first chunk after a quiet spell is never delayed,
    and a full read skips the pause, since more is likely already buffered.
    """
    read_size = 65536 if coalesce_seconds > 0 else 8192
    try:
        while True:
            data = await reader.read(read_size)
            if not data:
                logger.trace(f"{name}: read EOF")
                break
            logger.trace(f"{name}: forwarding {len(data)} bytes")
            await writer.write(data)
            if coalesce_seconds > 0 and len(data) < read_size:
                await asyncio.sleep(coalesce_seconds)
    except Exception as e:
        logger.error(f"{name}: error {e}")
    finally:
        logger.trace(f"{name}: closing {type(writer).__name__} writer")
        await writer.close()


async def tunnel(
    client_connection: IOConnection,
    remote_connection: IOConnection,
    name: str = "Tunnel",
    request: Optional[str] = None,
    response_relay: Optional[
        Callable[[IOConnection, IOConnection], Coroutine[Any, Any, None]]
    ] = None,
    response_coalesce_seconds: float = 0,
    initial_send_error_status: int = 502,
) -> None:
    """Tunnel data between client and remote connections.

    ``response_coalesce_seconds`` batches the remote-to-client direction of the
    default relay; see ``relay``.
    """
    if request is not None:
        try:
            data = request.encode()
            logger.trace(
                "[%s] client->remote: initial request, %d bytes", name, len(data)
            )
            await remote_connection.write(data)
        except Exception as e:
            logger.error(f"[{name}] Error sending initial request data: {e}")
            await remote_connection.close()
            raise HTTPException(
                status_code=initial_send_error_status,
                detail="Failed to send initial request data",
            )
    if response_relay is None:
        response_relay = partial(
            relay,
            name=f"[{name}] remote->client",
            coalesce_seconds=response_coalesce_seconds,
        )
    await asyncio.gather(
        response_relay(remote_connection, client_connection),
        relay(client_connection, remote_connection, f"[{name}] client->remote"),
        return_exceptions=True,
    )
    logger.trace(f"[{name}] Tunnel closed")
