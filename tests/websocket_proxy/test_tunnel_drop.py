"""Behavior of the worker tunnel when its WebSocket drops or is replaced.

Verified here:
- When a worker reconnects before the server notices its old WebSocket is
  gone, the late cleanup of the old connection leaves the new registration
  in place.
- Sessions open on a WebSocket that ends fail at once, on both sides,
  instead of waiting out a read or connect timeout.
- On the worker, a slow dial to a local target does not hold up the other
  sessions, and a session the server ends while it is still dialing is not
  served.
- A worker whose CIDRs change while its tunnel is being dialed replaces that
  connection, so the server never keeps the stale routes.
"""

import asyncio
import contextlib
import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest

from gpustack.websocket_proxy import message_client, message_server
from gpustack.websocket_proxy.connection import TunnelConnection
from gpustack.websocket_proxy.connection_manager import (
    ClientConnectionManager,
    ConnectionManager,
)
from gpustack.websocket_proxy.message import (
    ConnectRequestMessage,
    ConnectResponseMessage,
    DisconnectMessage,
    RegisteredClientInfo,
)
from gpustack.websocket_proxy.message_server import MessageServerHandler


def _handler() -> MessageServerHandler:
    return MessageServerHandler(listen_address="127.0.0.1", listen_port=0, proxy_port=0)


def _websocket() -> MagicMock:
    websocket = MagicMock()
    websocket.headers = {}
    websocket.scope = {}
    websocket.accept = AsyncMock()
    websocket.close = AsyncMock()
    websocket.send_bytes = AsyncMock()
    websocket.app.state = MagicMock(
        message_server_handler=None,
        websocket_authenticator=message_server.NoOpAuthenticator(),
    )
    return websocket


async def _until(predicate, attempts: int = 200):
    for _ in range(attempts):
        if predicate():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("condition not reached")


class TestReconnectBeforeTheOldSocketIsNoticed:
    @pytest.mark.asyncio
    async def test_late_cleanup_keeps_the_new_registration(self):
        handler = _handler()
        worker_id = uuid.uuid4()
        old_gone = asyncio.Event()

        async def old_receive():
            await old_gone.wait()
            return {"type": "websocket.disconnect"}

        old_ws = _websocket()
        old_ws.receive = old_receive
        old_task = asyncio.create_task(
            handler.handle_client_connection(
                old_ws,
                RegisteredClientInfo(
                    client_id=worker_id, cidrs=["10.0.0.5/32"], unix_sockets=[]
                ),
            )
        )
        await _until(lambda: worker_id in handler.connection_managers)
        old_manager = handler.connection_managers[worker_id]

        new_ws = _websocket()
        new_ws.receive = AsyncMock(side_effect=asyncio.Event().wait)
        new_task = asyncio.create_task(
            handler.handle_client_connection(
                new_ws,
                RegisteredClientInfo(
                    client_id=worker_id, cidrs=["10.0.0.5/32"], unix_sockets=[]
                ),
            )
        )
        await _until(
            lambda: handler.connection_managers.get(worker_id) is not old_manager
        )
        new_manager = handler.connection_managers[worker_id]

        old_gone.set()
        await old_task

        assert handler.connection_managers.get(worker_id) is new_manager
        assert worker_id in handler.client_registry
        assert handler._cidr_registry.find_exact("10.0.0.5/32") == worker_id

        new_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await new_task

    @pytest.mark.asyncio
    async def test_cleanup_of_the_current_connection_unregisters_it(self):
        handler = _handler()
        worker_id = uuid.uuid4()
        websocket = _websocket()
        websocket.receive = AsyncMock(side_effect=[{"type": "websocket.disconnect"}])

        await handler.handle_client_connection(
            websocket,
            RegisteredClientInfo(
                client_id=worker_id, cidrs=["10.0.0.5/32"], unix_sockets=[]
            ),
        )

        assert worker_id not in handler.connection_managers
        assert worker_id not in handler.client_registry
        assert handler._cidr_registry.find_exact("10.0.0.5/32") is None


class TestServerSessionsEndWithTheirSocket:
    @pytest.mark.asyncio
    async def test_a_reader_sees_eof_at_once(self):
        manager = ConnectionManager(_websocket())
        session = TunnelConnection(uuid.uuid4(), manager.websocket)
        session.set_connected()
        manager._connections[session.session_id] = session
        reader = asyncio.create_task(session.read())

        await manager.close_all()

        assert await asyncio.wait_for(reader, timeout=1) == b""
        assert manager.connections() == {}

    @pytest.mark.asyncio
    async def test_a_session_waiting_to_connect_fails_at_once(self):
        manager = ConnectionManager(_websocket())
        connecting = asyncio.create_task(manager.connect("tcp://10.0.0.5:8080"))
        await _until(lambda: manager.connections())

        await manager.close_all()

        with pytest.raises(ConnectionError):
            await asyncio.wait_for(connecting, timeout=1)

    @staticmethod
    def _suspended_send(manager):
        """Make the CONNECT_REQUEST send hang until the event is set."""
        sent = asyncio.Event()

        async def send_bytes(_data):
            await sent.wait()

        manager.websocket.send_bytes = send_bytes
        return sent

    @pytest.mark.asyncio
    @pytest.mark.parametrize("success", [True, False])
    async def test_a_response_during_the_connect_send_is_honored(self, success):
        manager = ConnectionManager(_websocket())
        sent = self._suspended_send(manager)
        connecting = asyncio.create_task(manager.connect("tcp://10.0.0.5:8080"))
        await _until(lambda: manager.connections())
        session_id = next(iter(manager.connections()))

        await manager.dispatch(
            ConnectResponseMessage(
                session_id=session_id, success=success, error="refused"
            )
        )
        sent.set()

        if success:
            connection = await asyncio.wait_for(connecting, timeout=1)
            assert manager.get_connection(session_id) is connection
        else:
            with pytest.raises(Exception, match="refused"):
                await asyncio.wait_for(connecting, timeout=1)
            assert manager.connections() == {}

    @pytest.mark.asyncio
    async def test_a_failed_connect_send_leaves_no_session(self):
        manager = ConnectionManager(_websocket())
        manager.websocket.send_bytes = AsyncMock(side_effect=RuntimeError("gone"))

        with pytest.raises(RuntimeError, match="gone"):
            await manager.connect("tcp://10.0.0.5:8080")

        assert manager.connections() == {}

    @pytest.mark.asyncio
    async def test_the_handler_closes_sessions_when_the_worker_leaves(self):
        handler = _handler()
        worker_id = uuid.uuid4()
        gone = asyncio.Event()

        async def receive():
            await gone.wait()
            return {"type": "websocket.disconnect"}

        websocket = _websocket()
        websocket.receive = receive
        task = asyncio.create_task(
            handler.handle_client_connection(
                websocket,
                RegisteredClientInfo(
                    client_id=worker_id, cidrs=["10.0.0.5/32"], unix_sockets=[]
                ),
            )
        )
        await _until(lambda: worker_id in handler.connection_managers)
        manager = handler.connection_managers[worker_id]
        session = TunnelConnection(uuid.uuid4(), websocket)
        session.set_connected()
        manager._connections[session.session_id] = session
        reader = asyncio.create_task(session.read())

        gone.set()
        await task

        assert await asyncio.wait_for(reader, timeout=1) == b""


class TestWorkerSessions:
    @staticmethod
    def _slow_dial(monkeypatch):
        """Make dials hang until the returned event is set."""
        release = asyncio.Event()
        writer = MagicMock()
        writer.close = MagicMock()
        writer.wait_closed = AsyncMock()

        async def open_connection(_host, _port):
            await release.wait()
            return MagicMock(), writer

        monkeypatch.setattr(asyncio, "open_connection", open_connection)
        return release, writer

    @pytest.mark.asyncio
    async def test_a_slow_dial_does_not_block_dispatch(self, monkeypatch):
        release, _ = self._slow_dial(monkeypatch)
        manager = ClientConnectionManager(_websocket())

        await asyncio.wait_for(
            manager.dispatch(
                ConnectRequestMessage(
                    session_id=uuid.uuid4(), target_url="tcp://127.0.0.1:1"
                )
            ),
            timeout=0.5,
        )

        release.set()
        await asyncio.sleep(0)

    @pytest.mark.asyncio
    async def test_a_session_ended_while_dialing_is_not_served(self, monkeypatch):
        release, writer = self._slow_dial(monkeypatch)
        websocket = _websocket()
        manager = ClientConnectionManager(websocket)
        session_id = uuid.uuid4()

        await manager.dispatch(
            ConnectRequestMessage(session_id=session_id, target_url="tcp://127.0.0.1:1")
        )
        await manager.dispatch(DisconnectMessage(session_id=session_id))
        release.set()
        await _until(lambda: writer.close.called)

        assert manager.connections() == {}
        websocket.send_bytes.assert_not_awaited()
        assert manager._ended_early == set()

    @pytest.mark.asyncio
    async def test_a_session_dialing_when_the_socket_closes_is_not_served(
        self, monkeypatch
    ):
        release, writer = self._slow_dial(monkeypatch)
        websocket = _websocket()
        manager = ClientConnectionManager(websocket)
        session_id = uuid.uuid4()

        await manager.dispatch(
            ConnectRequestMessage(session_id=session_id, target_url="tcp://127.0.0.1:1")
        )
        await manager.close_all()
        release.set()
        await _until(lambda: writer.close.called)

        assert manager.connections() == {}
        websocket.send_bytes.assert_not_awaited()
        assert manager._ended_early == set()

    @pytest.mark.asyncio
    async def test_a_failed_connect_response_releases_both_ends(self, monkeypatch):
        release, writer = self._slow_dial(monkeypatch)
        websocket = _websocket()
        websocket.send_bytes.side_effect = RuntimeError("socket closed")
        manager = ClientConnectionManager(websocket)

        await manager.dispatch(
            ConnectRequestMessage(
                session_id=uuid.uuid4(), target_url="tcp://127.0.0.1:1"
            )
        )
        release.set()
        await _until(lambda: writer.close.called)
        await _until(lambda: not manager._tasks)

        assert manager.connections() == {}

    @pytest.mark.asyncio
    async def test_a_disconnect_for_a_finished_session_is_not_remembered(self):
        manager = ClientConnectionManager(_websocket())

        await manager.dispatch(DisconnectMessage(session_id=uuid.uuid4()))

        assert manager._ended_early == set()

    @pytest.mark.asyncio
    async def test_close_all_ends_every_session(self):
        manager = ClientConnectionManager(_websocket())
        session = TunnelConnection(uuid.uuid4(), manager.websocket)
        session.set_connected()
        manager._connections[session.session_id] = session
        reader = asyncio.create_task(session.read())

        await manager.close_all()

        assert await asyncio.wait_for(reader, timeout=1) == b""
        assert manager.connections() == {}


class _OpenSocket:
    """A connected WebSocket that never delivers a message."""

    def __aiter__(self):
        return self

    async def __anext__(self):
        await asyncio.Event().wait()


@pytest.mark.asyncio
async def test_cancelling_the_client_closes_its_sessions(monkeypatch):
    """A cancelled client still ends its sessions and pending dials."""
    closed = asyncio.Event()

    async def fake_connect(*_args, **_kwargs):
        return _OpenSocket()

    async def close_all(_self):
        closed.set()

    monkeypatch.setattr(message_client, "connect", fake_connect)
    monkeypatch.setattr(ClientConnectionManager, "close_all", close_all)
    client = message_client.MessageClient("http://127.0.0.1:1", uuid.uuid4())

    task = asyncio.create_task(client.run())
    await _until(lambda: client._websocket is not None)
    task.cancel()
    await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 1)

    assert closed.is_set()


class _ClosableSocket:
    """A connected WebSocket that delivers nothing until it is closed."""

    def __init__(self):
        self.close_code = None
        self.send = AsyncMock()
        self._closed = asyncio.Event()

    async def close(self, code=1000, reason=""):
        self.close_code = code
        self._closed.set()

    def __aiter__(self):
        return self

    async def __anext__(self):
        await self._closed.wait()
        raise StopAsyncIteration


@pytest.mark.asyncio
async def test_cidr_update_during_dial_reconnects_with_new_cidrs(monkeypatch):
    """A connection dialed with CIDRs that changed meanwhile is replaced at
    once, without serving it or waiting for the reconnect backoff."""
    dialing, finish_dial = asyncio.Event(), asyncio.Event()
    stale = _ClosableSocket()
    dialed_cidrs = []

    async def fake_connect(*_args, additional_headers, **_kwargs):
        dialed_cidrs.append(additional_headers["x-cidrs"])
        if len(dialed_cidrs) == 1:
            dialing.set()
            await finish_dial.wait()
            return stale
        raise asyncio.CancelledError

    monkeypatch.setattr(message_client, "connect", fake_connect)
    monkeypatch.setattr(message_client, "INITIAL_RECONNECT_DELAY", 60.0)
    client = message_client.MessageClient(
        "http://127.0.0.1:1", uuid.uuid4(), cidrs=["10.0.0.4/32"]
    )

    task = asyncio.create_task(client.run())
    await asyncio.wait_for(dialing.wait(), 1)
    await client.update_cidrs(["10.0.0.5/32"])
    finish_dial.set()
    await asyncio.wait_for(task, 1)

    assert stale.close_code == 1008
    stale.send.assert_not_awaited()
    assert dialed_cidrs == ["10.0.0.4/32", "10.0.0.5/32"]


@pytest.mark.asyncio
async def test_cancelling_the_client_closes_its_websocket(monkeypatch):
    """Cancelling the client closes the active WebSocket cleanly."""
    socket = _ClosableSocket()

    async def fake_connect(*_args, **_kwargs):
        return socket

    monkeypatch.setattr(message_client, "connect", fake_connect)
    client = message_client.MessageClient("http://127.0.0.1:1", uuid.uuid4())

    task = asyncio.create_task(client.run())
    await _until(lambda: client._websocket is socket)
    task.cancel()
    await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 1)

    assert socket.close_code == 1000
    assert client._websocket is None


@pytest.mark.asyncio
async def test_cancelling_the_client_bounds_a_hanging_websocket_close(monkeypatch):
    """A half-open WebSocket whose close handshake hangs cannot stall shutdown."""
    stuck = asyncio.Event()
    close_called = asyncio.Event()

    class _HangingCloseSocket(_OpenSocket):
        async def close(self):
            close_called.set()
            await stuck.wait()

    async def fake_connect(*_args, **_kwargs):
        return _HangingCloseSocket()

    monkeypatch.setattr(message_client, "connect", fake_connect)
    monkeypatch.setattr(message_client, "CLOSE_TIMEOUT", 0.05)
    client = message_client.MessageClient("http://127.0.0.1:1", uuid.uuid4())

    task = asyncio.create_task(client.run())
    await _until(lambda: client._websocket is not None)
    task.cancel()
    await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 1)

    assert close_called.is_set()
    assert client._websocket is None


@pytest.mark.asyncio
@pytest.mark.parametrize("manager_cls", [ConnectionManager, ClientConnectionManager])
async def test_close_all_delivers_eof_without_sending_over_dead_socket(
    monkeypatch, manager_cls
):
    """Tearing down a dead tunnel delivers EOF immediately without waiting on
    DisconnectMessage sends, and later session closes remain no-ops."""
    from gpustack.websocket_proxy import connection_manager as cm_module

    stuck = asyncio.Event()

    async def never(_data):
        await stuck.wait()

    websocket = _websocket()
    websocket.send_bytes = AsyncMock(side_effect=never)
    manager = manager_cls(websocket)
    session = TunnelConnection(uuid.uuid4(), websocket)
    session.set_connected()
    manager._connections[session.session_id] = session

    monkeypatch.setattr(cm_module, "SESSION_CLOSE_TIMEOUT", 5.0)
    reader = asyncio.create_task(session.read(timeout=5))
    await asyncio.sleep(0)

    await asyncio.wait_for(manager.close_all(), timeout=0.5)
    assert await asyncio.wait_for(reader, timeout=0.5) == b""
    # A subsequent close (e.g. from relay/handler finally) must not block on
    # the dead WebSocket either.
    await asyncio.wait_for(session.close(), timeout=0.5)
    websocket.send_bytes.assert_not_awaited()
