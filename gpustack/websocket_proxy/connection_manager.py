#!/usr/bin/env python3
"""
Connection Managers - Handle tunnel connections lifecycle
"""

import asyncio
import logging
import re
import urllib.parse
import uuid
from typing import Optional, Dict, TYPE_CHECKING, Union, Protocol

from gpustack import envs

if TYPE_CHECKING:
    from websockets.client import ClientConnection
    from websockets.server import ServerConnection
    from starlette.websockets import WebSocket as StarletteWebSocket

from .connection import TunnelConnection, IOConnection, AsyncIOConnection, tunnel
from .message import (
    SessionBaseMessage,
    ConnectRequestMessage,
    ConnectResponseMessage,
    DataMessage,
    DisconnectMessage,
    pack_message,
)

logger = logging.getLogger(__name__)

# Bound on closing one session when the WebSocket under it is gone.
SESSION_CLOSE_TIMEOUT = 10.0


def _close_connection_on_teardown(connection: IOConnection):
    """Close a session during WebSocket teardown without writing to a dead socket."""
    if isinstance(connection, TunnelConnection):
        return connection.close(notify_peer=False)
    return connection.close()


# ==================== Independent Handlers ====================


class ConnectionManager:
    """Manages all tunnel connections lifecycle (server-side)"""

    def __init__(
        self,
        websocket: Optional[
            Union["ClientConnection", "ServerConnection", "StarletteWebSocket"]
        ] = None,
    ) -> None:
        self.websocket = websocket
        self._connections: Dict[uuid.UUID, TunnelConnection] = {}

    async def _send_to_websocket(self, data: bytes) -> None:
        """Send data to WebSocket, compatible with Starlette and websockets library"""
        if self.websocket is None:
            return
        if hasattr(self.websocket, 'send_bytes'):
            await self.websocket.send_bytes(data)
        else:
            await self.websocket.send(data)

    async def _direct_connect(
        self, session_id: uuid.UUID, target_url: str
    ) -> IOConnection:
        parsed = urllib.parse.urlparse(target_url)
        if parsed.scheme == "unix":
            reader, writer = await asyncio.open_unix_connection(parsed.path)
        else:
            reader, writer = await asyncio.open_connection(parsed.hostname, parsed.port)
        connection = AsyncIOConnection(reader=reader, writer=writer)
        self._connections[session_id] = connection
        return connection

    async def _websocket_connect(
        self, session_id: uuid.UUID, target_url: str
    ) -> TunnelConnection:
        connection = TunnelConnection(session_id, self.websocket)
        # Taken before the send: the session can be settled while the send is
        # suspended, and the connection drops its future once it is.
        connect_result = connection.connect_result
        self._connections[session_id] = connection

        message = ConnectRequestMessage(session_id=session_id, target_url=target_url)
        try:
            await self._send_to_websocket(pack_message(message))
            logger.trace(
                f"[ConnectionManager] Sent CONNECT_REQUEST for {target_url} (session={session_id})"
            )
            await asyncio.wait_for(connect_result, timeout=30)
        except (asyncio.TimeoutError, TimeoutError):
            self._connections.pop(session_id, None)
            raise TimeoutError(f"Connection to {target_url} timed out")
        except BaseException:
            self._connections.pop(session_id, None)
            if connect_result.done() and not connect_result.cancelled():
                # Mark it retrieved: when the send is what failed, nobody
                # awaits the error close_all() may have set meanwhile.
                connect_result.exception()
            raise

        return connection

    async def connect(
        self,
        target_url: str,
    ) -> IOConnection:
        """Create new connection: use WebSocket tunnel or direct TCP/Unix

        URL format: tcp://host:port or unix:///path/to/socket
        """
        session_id = uuid.uuid4()
        if self.websocket is None:
            connection = await self._direct_connect(session_id, target_url)
        else:
            connection = await self._websocket_connect(session_id, target_url)
        return connection

    def get_connection(self, session_id: uuid.UUID) -> Optional[TunnelConnection]:
        """Get connection by session_id"""
        return self._connections.get(session_id)

    def pop_connection(self, session_id: uuid.UUID) -> Optional[TunnelConnection]:
        """Remove and return connection by session_id"""
        return self._connections.pop(session_id, None)

    def connections(self) -> Dict[uuid.UUID, TunnelConnection]:
        """Get all connections"""
        return self._connections

    async def close_all(self) -> None:
        """Close every open session, for when the WebSocket under them is gone.

        No more data can arrive for them, so their readers get EOF now rather
        than blocking until a read timeout, and a session still waiting for its
        CONNECT_RESPONSE fails instead of waiting out the connect timeout.
        """
        closers = []
        for session_id in list(self._connections):
            connection = self._connections.pop(session_id, None)
            if connection is None:
                continue
            if isinstance(connection, TunnelConnection) and connection.is_pending:
                connection.connect_error(ConnectionError("WebSocket closed"))
            closers.append(self._close_session(session_id, connection))
        # Concurrently, each bounded on its own: tunnel sessions skip sending
        # DisconnectMessage over the dead WebSocket so readers receive EOF
        # immediately, while direct connections close with a per-session bound.
        await asyncio.gather(*closers)

    async def _close_session(self, session_id, connection) -> None:
        try:
            await asyncio.wait_for(
                _close_connection_on_teardown(connection),
                timeout=SESSION_CLOSE_TIMEOUT,
            )
        except Exception as e:
            logger.debug(
                f"[ConnectionManager] Failed to close session {session_id}: {e}"
            )

    async def dispatch(self, msg: SessionBaseMessage) -> None:
        """Dispatch message to appropriate handler based on message type"""
        connection = self.get_connection(msg.session_id)
        if connection is None and not isinstance(msg, DisconnectMessage):
            logger.error(
                f"[ConnectionManager] WARNING: No connection found for session_id={msg.session_id}, message type={type(msg).__name__}"
            )
            return

        if isinstance(msg, ConnectResponseMessage):
            if msg.success:
                connection.set_connected()
            else:
                connection.connect_error(Exception(f"Connection failed: {msg.error}"))
        elif isinstance(msg, DataMessage):
            await connection.handle_data(msg.data)
        elif isinstance(msg, DisconnectMessage):
            connection = self.pop_connection(msg.session_id)
            if connection:
                await connection.close()


class BaseConnectionManager(Protocol):
    """Abstract base class for connection managers"""

    def connections(self) -> Dict:
        """Get all connections"""
        ...

    async def connect(self, target_url: str) -> IOConnection:
        """Establish connection and return IOConnection

        URL format: tcp://host:port or unix:///path/to/socket
        """
        ...


class ClientConnectionManager:
    """Client-side ConnectionManager, handles CONNECT_REQUEST and forwards data"""

    def __init__(
        self,
        websocket: Union["ClientConnection", "ServerConnection", "StarletteWebSocket"],
    ) -> None:
        self.websocket = websocket
        self._connections: Dict[uuid.UUID, TunnelConnection] = {}
        self._tasks: set[asyncio.Task] = set()
        # Sessions whose CONNECT_REQUEST is still being handled, and those of
        # them the server ended meanwhile: the late connect closes its target
        # instead of serving it.
        self._connecting: set[uuid.UUID] = set()
        self._ended_early: set[uuid.UUID] = set()

    async def _send_to_websocket(self, data: bytes) -> None:
        """Send data to WebSocket, compatible with Starlette and websockets library"""
        logger.trace(
            f"[ClientConnectionManager] Sending {len(data)} bytes to WebSocket"
        )
        if hasattr(self.websocket, 'send_bytes'):
            await self.websocket.send_bytes(data)
        else:
            await self.websocket.send(data)

    def get_connection(self, session_id: uuid.UUID) -> Optional[TunnelConnection]:
        """Get connection by session_id"""
        return self._connections.get(session_id)

    def pop_connection(self, session_id: uuid.UUID) -> Optional[TunnelConnection]:
        """Remove and return connection by session_id"""
        return self._connections.pop(session_id, None)

    def connections(self) -> Dict[uuid.UUID, TunnelConnection]:
        """Get all connections"""
        return self._connections

    async def dispatch(self, msg: SessionBaseMessage) -> None:
        """Dispatch message to appropriate handler based on message type"""
        connection = self.get_connection(msg.session_id)

        if isinstance(msg, ConnectRequestMessage):
            # Dialing the target can take up to its timeout; handled inline it
            # would hold up every other session on this WebSocket meanwhile.
            self._connecting.add(msg.session_id)
            self._spawn(self.handle_client_connect_request(msg))
        elif isinstance(msg, DataMessage):
            if connection:
                await connection.handle_data(msg.data)
            else:
                # Expected when the target closed first: what the server sent
                # before it saw the DISCONNECT still arrives.
                logger.debug(
                    f"[ClientConnectionManager] Dropping {len(msg.data)} bytes for "
                    f"unknown session_id={msg.session_id}"
                )
        elif isinstance(msg, DisconnectMessage):
            connection = self.pop_connection(msg.session_id)
            if connection:
                await connection.close()
            elif msg.session_id in self._connecting:
                self._ended_early.add(msg.session_id)

    def _spawn(self, coro) -> None:
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._task_done)

    def _task_done(self, task: asyncio.Task) -> None:
        self._tasks.discard(task)
        if not task.cancelled() and task.exception() is not None:
            logger.error(
                f"[ClientConnectionManager] Session task failed: {task.exception()}"
            )

    async def close_all(self) -> None:
        """Close every session once the WebSocket under them is gone.

        Each one closes its local target, so a backend still generating for a
        request nobody can receive any more stops instead of running on. A
        session still being dialed is marked ended, so its dial closes the
        target as soon as it completes instead of serving it.
        """
        self._ended_early.update(self._connecting)
        # Concurrently, each bounded on its own: tunnel sessions skip sending
        # DisconnectMessage over the dead WebSocket so readers receive EOF
        # immediately and stop local backends without waiting on a dead socket.
        closers = []
        for session_id in list(self._connections):
            connection = self._connections.pop(session_id, None)
            if connection is not None:
                if isinstance(connection, TunnelConnection) and connection.is_pending:
                    connection.connect_error(ConnectionError("WebSocket closed"))
                closers.append(self._close_session(session_id, connection))
        await asyncio.gather(*closers)

    async def _close_session(self, session_id, connection) -> None:
        try:
            # Bounded per session: one target that will not finish closing
            # must not hold back EOF for the sessions after it.
            await asyncio.wait_for(
                _close_connection_on_teardown(connection),
                timeout=SESSION_CLOSE_TIMEOUT,
            )
        except Exception as e:
            logger.debug(
                f"[ConnectionManager] Failed to close session {session_id}: {e}"
            )

    async def handle_client_connect_request(self, msg: ConnectRequestMessage) -> None:
        """Handle CONNECT_REQUEST: establish connection and respond"""
        logger.trace(
            f"[ClientConnectionManager] Handling CONNECT_REQUEST for {msg.target_url} (session_id={msg.session_id})"
        )
        target_connection = None
        try:
            parsed = urllib.parse.urlparse(msg.target_url)
            if parsed.scheme == "unix":
                reader, writer = await asyncio.wait_for(
                    asyncio.open_unix_connection(parsed.path), timeout=5.0
                )
            else:
                reader, writer = await asyncio.wait_for(
                    asyncio.open_connection(parsed.hostname, parsed.port),
                    timeout=5.0,
                )
            target_connection = AsyncIOConnection(reader=reader, writer=writer)
            self._connecting.discard(msg.session_id)
            if msg.session_id in self._ended_early:
                self._ended_early.discard(msg.session_id)
                await target_connection.close()
                return
            connection = TunnelConnection(
                session_id=msg.session_id,
                websocket=self.websocket,
            )
            connection.set_connected()
            self._connections[msg.session_id] = connection

            response = ConnectResponseMessage(session_id=msg.session_id, success=True)
            await self._send_to_websocket(pack_message(response))
            logger.trace(f"[ClientConnectionManager] Connected to {msg.target_url}")

            async def tunnel_and_close(session_id: uuid.UUID = msg.session_id):
                try:
                    await tunnel(
                        connection,
                        target_connection,
                        name="ClientConnectionManager Tunnel",
                        response_coalesce_seconds=envs.TUNNEL_COALESCE_MS / 1000,
                    )
                except Exception as e:
                    logger.error(f"[ClientConnectionManager] Tunnel error: {e}")
                finally:
                    conn = self.pop_connection(session_id)
                    if conn:
                        await conn.close()

            self._spawn(tunnel_and_close())

        except Exception as e:
            self._connecting.discard(msg.session_id)
            self._ended_early.discard(msg.session_id)
            logger.error(f"[ClientConnectionManager] Failed to connect: {e}")
            # The failure can come after the target was dialed (the WebSocket
            # closed before CONNECT_RESPONSE went out): release both ends.
            connection = self.pop_connection(msg.session_id)
            if connection is not None:
                await connection.close()
            if target_connection is not None:
                await target_connection.close()
            response = ConnectResponseMessage(
                session_id=msg.session_id, success=False, error=str(e)
            )
            try:
                await self._send_to_websocket(pack_message(response))
            except Exception as send_error:
                logger.debug(
                    f"[ClientConnectionManager] Could not report the failure: "
                    f"{send_error}"
                )


class RemoteConnectionManager:
    """Connection manager that forwards requests to a remote peer's HTTP proxy

    Only supports TCP connections. Unix socket targets will raise an error.
    """

    def __init__(
        self, peer_address: str, proxy_port: int, *, proxy_token: Optional[str] = None
    ):
        # Allow visible ASCII, including the colon in a SYSTEM API key.
        if proxy_token is not None and not re.fullmatch(r"[!-~]+", proxy_token):
            raise ValueError("Invalid peer proxy token")
        self.peer_address = peer_address
        self.proxy_port = proxy_port
        self._proxy_token = proxy_token

    async def connect(
        self,
        target_url: str,
    ) -> IOConnection:
        """Forward HTTP request to remote peer's proxy

        URL format: tcp://host:port
        Note: Unix socket URLs are not supported and will raise an error.
        """
        parsed = urllib.parse.urlparse(target_url)

        if parsed.scheme == "unix":
            raise ValueError(
                "RemoteConnectionManager does not support Unix socket connections"
            )

        # TCP connection. The netloc keeps an IPv6 host bracketed, which the
        # CONNECT authority needs to tell the address apart from the port.
        target = parsed.netloc

        logger.trace(
            f"[RemoteConnectionManager] Forwarding to {self.peer_address}:{self.proxy_port} -> {target}"
        )

        # Connect to the remote proxy
        reader, writer = await asyncio.open_connection(
            self.peer_address, self.proxy_port
        )

        try:
            request = f"CONNECT {target} HTTP/1.1\r\nHost: {target}\r\n"
            if self._proxy_token is not None:
                request += f"Proxy-Authorization: Bearer {self._proxy_token}\r\n"
            writer.write((request + "\r\n").encode())
            await writer.drain()

            # Leave any tunnel data buffered. Only expose the status code:
            # the peer's error response could reflect the credential.
            response = await reader.readuntil(b"\r\n\r\n")
            status = re.match(rb"HTTP/1\.[01] ([0-9]{3})(?=[ \t]|\r\n)", response)
            if not status:
                raise ConnectionError("Invalid peer proxy response")
            if status[1] != b"200":
                raise ConnectionError(f"Proxy connection failed: {status[0].decode()}")
        except BaseException:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception as err:
                # Preserve the handshake failure or cancellation without
                # exposing any peer response in the cleanup diagnostic.
                logger.debug("Peer proxy cleanup failed: %s", type(err).__name__)
            raise

        logger.trace(
            f"[RemoteConnectionManager] Connected to {target} via remote proxy"
        )

        # Create a tunnel connection for this forward
        connection = AsyncIOConnection(reader=reader, writer=writer)

        return connection

    def connections(self) -> Dict:
        """RemoteConnectionManager does not track active connections, so return empty dict"""
        return {}
