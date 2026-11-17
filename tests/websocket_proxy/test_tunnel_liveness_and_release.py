"""Tunnel liveness, release, and peer-update ordering invariants.

Verified here:
- A released client's own socket close does not fire the disconnect callback
  (generation advanced by the release), so a deleted worker's proxy_address
  is not resurrected.
- A tunnel that has proven liveness (heartbeat) and then goes silent is
  reaped once the read timeout has fully elapsed; a client that never
  heartbeats is never reaped. A close handshake that never completes (a
  half-open socket) abandons the receive loop instead of blocking the reap.
- The worker's tunnel client sends its first heartbeat right away, so the
  server learns the tunnel is heartbeat-capable before it can go half-open.
- ``force_release`` reaches the owning server through the ``force_remove``
  peer update when the local replica holds nothing, and the owning server
  closes the live tunnel.
- A reconnect's registration waits for an in-flight ``remove`` broadcast, so
  peers observe ``remove`` before ``add`` for the same client.
- Peer-update delivery survives a peer set changing mid-send, is bounded per
  peer so a wedged peer does not stall the others, logs a failed chain, and
  a new peer's announcement is not re-sent to peers that already hold it.
- A peer's "add" or "remove" never replaces or drops the registration of a
  tunnel this server holds, and a "remove" only drops a route that was
  announced by the sending server.
- A release never waits on a close handshake that does not complete, and
  only the server holding a tunnel announces its removal; a mirror dropping
  a mirrored route does not echo it to the federation.
"""

import asyncio
import contextlib
import logging
import time
import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest

from gpustack.websocket_proxy import message_client, message_server
from gpustack.websocket_proxy.authenticator import Authenticator, NoOpAuthenticator
from gpustack.websocket_proxy.message import (
    ClientUpdateInfo,
    ClientUpdateMessage,
    DisconnectMessage,
    HeartbeatMessage,
    RegisteredClientInfo,
    ServerPeer,
    pack_message,
    parse_message,
)
from gpustack.websocket_proxy.message_server import MessageServerHandler


def _handler(**kwargs) -> MessageServerHandler:
    # A handler without an authenticator does not act on force_remove, so the
    # tests of that path run with one; pass NoOpAuthenticator to opt out.
    kwargs.setdefault("authenticator", MagicMock(spec=Authenticator))
    return MessageServerHandler(
        listen_address="127.0.0.1",
        listen_port=0,
        proxy_port=0,
        **kwargs,
    )


def _websocket() -> MagicMock:
    websocket = MagicMock()
    websocket.accept = AsyncMock()
    websocket.close = AsyncMock()
    websocket.send_bytes = AsyncMock()
    return websocket


def _scripted_websocket(messages):
    """A websocket whose receive() yields the scripted messages, then idles.

    ``receive`` returns a disconnect once the socket is closed, so the reap
    watchdog's ``close()`` unwinds the receive loop.
    """
    inbox = asyncio.Queue()
    for message in messages:
        inbox.put_nowait(message)
    websocket = _websocket()
    websocket.closed = False

    async def close(**kwargs):
        websocket.closed = True

    async def receive():
        while True:
            if websocket.closed:
                return {"type": "websocket.disconnect"}
            try:
                return await asyncio.wait_for(inbox.get(), timeout=0.005)
            except asyncio.TimeoutError:
                continue

    websocket.close = AsyncMock(side_effect=close)
    websocket.receive = receive
    return websocket


def _disconnecting_websocket():
    """A websocket whose receive() blocks until ``disconnect`` is called."""
    inbox = asyncio.Queue()
    websocket = _websocket()
    websocket.receive = inbox.get
    websocket.disconnect = lambda: inbox.put_nowait({"type": "websocket.disconnect"})
    return websocket


async def _wait_for_registration(handler, client_id, websocket):
    for _ in range(100):
        manager = handler.connection_managers.get(client_id)
        if manager is not None and manager.websocket is websocket:
            return
        await asyncio.sleep(0.01)
    pytest.fail(f"client {client_id} did not register")


def _heartbeat_frame() -> dict:
    return {"bytes": pack_message(HeartbeatMessage(timestamp=1))}


def _peer(websocket) -> ServerPeer:
    """A connected peer server reachable through ``websocket``."""
    return ServerPeer(
        server_id=uuid.uuid4(),
        listen_address="127.0.0.1",
        listen_port=1,
        proxy_port=1,
        websocket=websocket,
        connected=True,
    )


def _peer_websocket(receiver: MessageServerHandler) -> MagicMock:
    """A peer websocket whose sends arrive at ``receiver`` as peer updates."""
    websocket = _websocket()

    async def send_bytes(data):
        await receiver.handle_peer_client_update(parse_message(data))

    websocket.send_bytes = AsyncMock(side_effect=send_bytes)
    return websocket


async def _drain_peer_updates(*handlers):
    """Wait until every queued peer-update send of ``handlers`` has finished."""
    for _ in range(500):
        pending = [
            task
            for handler in handlers
            for task in handler._client_broadcast_chains.values()
        ]
        if not pending:
            return
        with contextlib.suppress(Exception):
            await asyncio.gather(*pending)
        await asyncio.sleep(0)
    pytest.fail("peer updates were not drained")


class TestReleasedClientCallbackSuppressed:
    @pytest.mark.asyncio
    async def test_socket_close_after_release_does_not_fire_disconnect_callback(
        self,
    ):
        handler = _handler()
        events = []

        async def on_disconnect(server, client):
            events.append("disconnect")

        handler._callback_on_disconnect = on_disconnect
        client_id = uuid.uuid4()
        websocket = _disconnecting_websocket()

        task = asyncio.create_task(
            handler.handle_client_connection(
                websocket,
                RegisteredClientInfo(client_id=client_id, cidrs=["10.0.0.1/32"]),
            )
        )
        await _wait_for_registration(handler, client_id, websocket)

        await handler.release_client(client_id)
        websocket.disconnect()
        await asyncio.wait_for(task, timeout=5)

        assert events == []
        assert handler.get_connection_manager("10.0.0.1") is None


class TestStaleTunnelReaping:
    @pytest.mark.asyncio
    async def test_silent_tunnel_with_heartbeat_is_reaped(self):
        handler = _handler(client_read_timeout=0.05)
        websocket = _scripted_websocket([_heartbeat_frame()])
        client_id = uuid.uuid4()

        await asyncio.wait_for(
            handler.handle_client_connection(
                websocket,
                RegisteredClientInfo(client_id=client_id, cidrs=["10.0.0.2/32"]),
            ),
            timeout=5,
        )

        assert handler.get_connection_manager("10.0.0.2") is None
        assert client_id not in handler.client_registry

    @pytest.mark.asyncio
    async def test_claims_are_released_before_session_teardown(self):
        # Tearing a tunnel's sessions down sends a disconnect over the same
        # half-open websocket, which may never complete. The claims are
        # released first, so they are not held for as long as that takes.
        handler = _handler(client_read_timeout=0.05)
        websocket = _scripted_websocket([_heartbeat_frame()])
        client_id = uuid.uuid4()
        teardown, finish_teardown = asyncio.Event(), asyncio.Event()

        async def hang():
            teardown.set()
            await finish_teardown.wait()

        task = asyncio.create_task(
            handler.handle_client_connection(
                websocket,
                RegisteredClientInfo(client_id=client_id, cidrs=["10.0.2.4/32"]),
            )
        )
        await _wait_for_registration(handler, client_id, websocket)
        handler.connection_managers[client_id].close_all = AsyncMock(side_effect=hang)

        await asyncio.wait_for(teardown.wait(), timeout=5)
        assert client_id not in handler.client_registry
        assert handler.get_connection_manager("10.0.2.4") is None
        assert not task.done()

        finish_teardown.set()
        await asyncio.wait_for(task, timeout=5)

    @pytest.mark.asyncio
    async def test_tunnel_without_heartbeat_is_not_reaped(self):
        handler = _handler(client_read_timeout=0.05)
        websocket = _scripted_websocket([])
        client_id = uuid.uuid4()

        task = asyncio.create_task(
            handler.handle_client_connection(
                websocket,
                RegisteredClientInfo(client_id=client_id, cidrs=["10.0.0.3/32"]),
            )
        )
        await _wait_for_registration(handler, client_id, websocket)

        # Several read timeouts pass; the silent old-version client stays.
        await asyncio.sleep(0.2)
        assert not task.done()
        assert handler.get_connection_manager("10.0.0.3") is not None

        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

    def test_reap_check_sleeps_until_the_deadline(self):
        # A heartbeat-capable tunnel is re-checked exactly when its silence
        # reaches the read timeout, not a whole timeout later. A legacy
        # client is only re-checked: it is never reaped.
        handler = _handler(client_read_timeout=10.0)
        now = time.monotonic()

        legacy = {"heartbeat_seen": False, "last_activity": now - 100}
        assert handler._idle_before_next_reap_check(legacy) == 10.0

        live = {"heartbeat_seen": True, "last_activity": now - 3}
        assert 6.0 <= handler._idle_before_next_reap_check(live) <= 7.0

        stale = {"heartbeat_seen": True, "last_activity": now - 11}
        assert handler._idle_before_next_reap_check(stale) == 0.0

    @pytest.mark.asyncio
    async def test_hanging_close_abandons_the_receive_loop(self, monkeypatch, caplog):
        # A half-open socket never completes the close handshake. The reap
        # must still unwind the receive loop and release the tunnel, instead
        # of blocking on close() for as long as the socket stays half-open.
        monkeypatch.setattr(message_server, "CLOSE_HANDSHAKE_TIMEOUT", 0.05)
        handler = _handler(client_read_timeout=0.05)
        websocket = _scripted_websocket([_heartbeat_frame()])
        never = asyncio.Event()

        async def hang(**kwargs):
            await never.wait()

        websocket.close = AsyncMock(side_effect=hang)
        client_id = uuid.uuid4()

        with caplog.at_level(logging.WARNING):
            await asyncio.wait_for(
                handler.handle_client_connection(
                    websocket,
                    RegisteredClientInfo(client_id=client_id, cidrs=["10.0.2.2/32"]),
                ),
                timeout=5,
            )

        websocket.close.assert_awaited_once()
        assert handler.get_connection_manager("10.0.2.2") is None
        assert client_id not in handler.client_registry
        assert any("abandoning the connection" in r.message for r in caplog.records)

    @pytest.mark.asyncio
    async def test_reaped_tunnel_is_released_when_receive_never_returns(self):
        # Starlette's close() only hands the close event to the ASGI server;
        # on a half-open socket receive() never yields a disconnect. The reap
        # must still end the receive loop so the tunnel's claims are freed.
        handler = _handler(client_read_timeout=0.05)
        websocket = _websocket()
        never = asyncio.Event()
        frames = [_heartbeat_frame()]

        async def receive():
            if frames:
                return frames.pop()
            # Half-open: no disconnect is ever reported, close() or not.
            await never.wait()

        websocket.receive = receive
        client_id = uuid.uuid4()

        # The reap, not this timeout, must end the connection: the receive
        # loop swallows cancellation, so a timeout here would also "release"
        # the tunnel and hide a reap that never takes effect.
        started = time.monotonic()
        await asyncio.wait_for(
            handler.handle_client_connection(
                websocket,
                RegisteredClientInfo(client_id=client_id, cidrs=["10.0.2.3/32"]),
            ),
            timeout=3,
        )
        assert time.monotonic() - started < 2

        websocket.close.assert_awaited_once()
        assert handler.get_connection_manager("10.0.2.3") is None
        assert client_id not in handler.client_registry


class TestForcedRelease:
    @pytest.mark.asyncio
    async def test_release_ends_the_receive_loop_and_closes_the_sessions(self):
        # close() only sends the ASGI close event; a half-open socket's
        # receive() never returns. The release must still end the receive
        # loop, so that its cleanup closes the tunnel's open sessions instead
        # of leaking them along with the loop.
        handler = _handler()
        websocket = _websocket()
        never = asyncio.Event()

        async def receive():
            await never.wait()

        websocket.receive = receive
        client_id = uuid.uuid4()
        task = asyncio.create_task(
            handler.handle_client_connection(
                websocket,
                RegisteredClientInfo(client_id=client_id, cidrs=["10.0.4.8/32"]),
            )
        )
        await _wait_for_registration(handler, client_id, websocket)
        manager = handler.connection_managers[client_id]
        manager.close_all = AsyncMock()

        started = time.monotonic()
        await asyncio.wait_for(handler.release_client(client_id), timeout=3)
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(task, timeout=3)
        assert time.monotonic() - started < 2

        websocket.close.assert_awaited_once()
        manager.close_all.assert_awaited_once()
        assert client_id not in handler.connection_managers
        assert client_id not in handler._client_receive_tasks

    @pytest.mark.asyncio
    async def test_release_ends_the_receive_loop_before_waiting_on_close(self):
        # Until the old receive loop ends it still runs under the client id, so
        # a worker reconnecting while the release waits on the close handshake
        # would share it. The loop is ended first; the handshake waits after.
        handler = _handler()
        client_id = uuid.uuid4()
        websocket = _websocket()
        stuck = asyncio.Event()
        handshake = asyncio.Event()

        async def receive():
            await stuck.wait()

        async def hang(**kwargs):
            await handshake.wait()

        websocket.receive = receive
        websocket.close = AsyncMock(side_effect=hang)
        task = asyncio.create_task(
            handler.handle_client_connection(
                websocket,
                RegisteredClientInfo(client_id=client_id, cidrs=["10.0.4.9/32"]),
            )
        )
        await _wait_for_registration(handler, client_id, websocket)
        manager = handler.connection_managers[client_id]
        manager.close_all = AsyncMock()

        release = asyncio.create_task(handler.release_client(client_id))
        for _ in range(200):
            if websocket.close.await_count:
                break
            await asyncio.sleep(0.01)
        # The release is parked on the handshake, which has not completed...
        websocket.close.assert_awaited_once()
        assert not release.done()
        # ...and the receive loop has ended already.
        for _ in range(200):
            if manager.close_all.await_count:
                break
            await asyncio.sleep(0.01)
        manager.close_all.assert_awaited_once()

        handshake.set()
        assert await asyncio.wait_for(release, timeout=5) is True
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(task, timeout=5)

    @pytest.mark.asyncio
    async def test_frames_from_a_replaced_socket_do_not_reach_the_new_tunnel(self):
        # The previous socket has not been closed when the worker reconnects
        # under the same client id. Frames it still delivers must not be
        # dispatched through the reconnect's connection manager.
        handler = _handler()
        handler._enqueue_client_update = MagicMock()
        client_id = uuid.uuid4()
        inbox = asyncio.Queue()
        old_ws = _websocket()
        old_ws.receive = inbox.get
        old_task = asyncio.create_task(
            handler.handle_client_connection(
                old_ws,
                RegisteredClientInfo(client_id=client_id, cidrs=["10.0.4.10/32"]),
            )
        )
        await _wait_for_registration(handler, client_id, old_ws)
        old_manager = handler.connection_managers[client_id]
        old_manager.dispatch = AsyncMock()

        new_ws = _disconnecting_websocket()
        new_task = asyncio.create_task(
            handler.handle_client_connection(
                new_ws,
                RegisteredClientInfo(client_id=client_id, cidrs=["10.0.4.10/32"]),
            )
        )
        for _ in range(100):
            manager = handler.connection_managers.get(client_id)
            if manager is not None and manager.websocket is new_ws:
                break
            await asyncio.sleep(0.01)
        new_manager = handler.connection_managers[client_id]
        assert new_manager is not old_manager
        new_manager.dispatch = AsyncMock()

        inbox.put_nowait(
            {"bytes": pack_message(DisconnectMessage(session_id=uuid.uuid4()))}
        )
        for _ in range(20):
            await asyncio.sleep(0.01)

        old_manager.dispatch.assert_not_awaited()
        new_manager.dispatch.assert_not_awaited()

        inbox.put_nowait({"type": "websocket.disconnect"})
        new_ws.disconnect()
        for pending in (old_task, new_task):
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(pending, timeout=5)

    @pytest.mark.asyncio
    async def test_worker_reconnecting_around_a_forced_remove_converges(self):
        # A worker that reconnects while, or right after, it is force-released
        # ends up registered again. Whichever side of the release a reconnect
        # lands on, and however late the peer's force_remove arrives, the
        # worker is never rejected for good.
        handler = _handler()
        client_id = uuid.uuid4()
        connections = []

        async def reconnect():
            websocket = _disconnecting_websocket()
            task = asyncio.create_task(
                handler.handle_client_connection(
                    websocket,
                    RegisteredClientInfo(client_id=client_id, cidrs=["10.0.9.1/32"]),
                )
            )
            connections.append((websocket, task))
            await _wait_for_registration(handler, client_id, websocket)
            websocket.close.assert_not_awaited()
            route = handler.get_connection_manager("10.0.9.1")
            assert route is not None and route.websocket is websocket

        await reconnect()
        # The worker is deleted: released here and announced to the peers.
        assert await handler.force_release(client_id) is True
        assert handler.get_connection_manager("10.0.9.1") is None

        # It reconnects before the peers hear of the release...
        await reconnect()
        # ...and a delayed force_remove from a peer lands after that.
        await handler.handle_peer_client_update(
            ClientUpdateMessage(
                server_id=uuid.uuid4(),
                updates=[ClientUpdateInfo(client_id=client_id, action="force_remove")],
            )
        )
        assert handler.get_connection_manager("10.0.9.1") is None

        await reconnect()

        for websocket, task in connections:
            websocket.disconnect()
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(task, timeout=5)

    @pytest.mark.asyncio
    async def test_force_remove_releases_tunnel_on_owning_server(self):
        handler = _handler()
        handler._enqueue_client_update = MagicMock()
        client_id = uuid.uuid4()
        websocket = _disconnecting_websocket()

        task = asyncio.create_task(
            handler.handle_client_connection(
                websocket,
                RegisteredClientInfo(client_id=client_id, cidrs=["10.0.0.4/32"]),
            )
        )
        await _wait_for_registration(handler, client_id, websocket)

        update = ClientUpdateMessage(
            server_id=uuid.uuid4(),
            updates=[
                ClientUpdateInfo(
                    client_id=client_id, action="force_remove", cidrs=["10.0.0.4/32"]
                )
            ],
        )
        await handler.handle_peer_client_update(update)

        assert handler.get_connection_manager("10.0.0.4") is None
        assert client_id not in handler.client_registry
        # The owning server announces the ordinary remove to its peers.
        handler._enqueue_client_update.assert_called_with(
            "remove", client_id, ["10.0.0.4/32"], []
        )
        websocket.close.assert_awaited()

        # The closed socket's receive loop unwinds; its cleanup must be a
        # no-op (the release already dropped the registration and advanced
        # the generation).
        websocket.disconnect()
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(task, timeout=0.5)

    @pytest.mark.asyncio
    async def test_force_release_without_local_registration_broadcasts_force_remove(
        self,
    ):
        handler = _handler()
        handler._enqueue_client_update = MagicMock()

        released = await handler.force_release(uuid.uuid4())

        assert released is False
        handler._enqueue_client_update.assert_called_once()
        action = handler._enqueue_client_update.call_args.args[0]
        assert action == "force_remove"

    @pytest.mark.asyncio
    async def test_force_release_with_only_a_mirror_sends_just_force_remove(
        self,
    ):
        # A non-owning replica holds the peer's mirrored registry entry but no
        # tunnel websocket. The mirror is dropped locally without echoing a
        # "remove" to the federation (its owner announced it already); only a
        # force_remove makes the owning replica close the live socket.
        handler = _handler()
        handler._enqueue_client_update = MagicMock()
        client_id = uuid.uuid4()
        handler.client_registry[client_id] = RegisteredClientInfo(
            client_id=client_id,
            cidrs=["10.0.0.9/32"],
            unix_sockets=[],
            server_id=uuid.uuid4(),
        )
        handler._cidr_registry.insert("10.0.0.9/32", client_id)

        released = await handler.force_release(client_id)

        assert released is True
        assert client_id not in handler.client_registry
        handler._enqueue_client_update.assert_called_once()
        handler._enqueue_client_update.assert_called_with(
            "force_remove", client_id, [], []
        )

    @pytest.mark.asyncio
    async def test_force_release_on_the_owner_also_tells_the_peers(self):
        # The worker may have reconnected to another replica while this one
        # still held its previous socket. Releasing locally is not enough: the
        # peers are told to release as well, and the worker's retry loop
        # re-registers afterwards.
        handler = _handler()
        handler._enqueue_client_update = MagicMock()
        client_id = uuid.uuid4()
        websocket = _disconnecting_websocket()
        task = asyncio.create_task(
            handler.handle_client_connection(
                websocket,
                RegisteredClientInfo(client_id=client_id, cidrs=["10.0.4.5/32"]),
            )
        )
        await _wait_for_registration(handler, client_id, websocket)

        assert await handler.force_release(client_id) is True

        actions = [
            call.args[0] for call in handler._enqueue_client_update.call_args_list
        ]
        assert actions == ["add", "remove", "force_remove"]
        assert client_id not in handler.connection_managers
        websocket.close.assert_awaited()
        websocket.disconnect()
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(task, timeout=5)

    @pytest.mark.asyncio
    async def test_release_returns_despite_a_hanging_close(self, monkeypatch, caplog):
        # A half-open socket never completes the close handshake. The caller
        # of release (the worker delete route, the peer receive loop) must
        # still get control back once the registration is released.
        monkeypatch.setattr(message_server, "CLOSE_HANDSHAKE_TIMEOUT", 0.05)
        handler = _handler()
        client_id = uuid.uuid4()
        websocket = _disconnecting_websocket()
        never = asyncio.Event()

        async def hang(**kwargs):
            await never.wait()

        websocket.close = AsyncMock(side_effect=hang)
        task = asyncio.create_task(
            handler.handle_client_connection(
                websocket,
                RegisteredClientInfo(client_id=client_id, cidrs=["10.0.4.6/32"]),
            )
        )
        await _wait_for_registration(handler, client_id, websocket)

        with caplog.at_level(logging.WARNING):
            released = await asyncio.wait_for(
                handler.release_client(client_id), timeout=5
            )

        assert released is True
        websocket.close.assert_awaited_once()
        assert handler.get_connection_manager("10.0.4.6") is None
        assert any("did not" in r.message for r in caplog.records)
        websocket.disconnect()
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(task, timeout=5)

    @pytest.mark.asyncio
    async def test_release_survives_cancellation_of_its_caller(self):
        # A release dropped midway would leave the socket running under a
        # stale generation, so its disconnect callback could still write
        # state for a deleted worker. Cancelling the caller must not stop it.
        handler = _handler()
        client_id = uuid.uuid4()
        websocket = _disconnecting_websocket()
        task = asyncio.create_task(
            handler.handle_client_connection(
                websocket,
                RegisteredClientInfo(client_id=client_id, cidrs=["10.0.4.7/32"]),
            )
        )
        await _wait_for_registration(handler, client_id, websocket)
        generation = handler._client_generations[client_id]

        bump_started = asyncio.Event()
        resume_bump = asyncio.Event()
        real_bump = handler._get_next_generation

        async def slow_bump(bumped_id):
            bump_started.set()
            await resume_bump.wait()
            return await real_bump(bumped_id)

        handler._get_next_generation = slow_bump
        release = asyncio.create_task(handler.release_client(client_id))
        await asyncio.wait_for(bump_started.wait(), timeout=5)
        release.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await release
        resume_bump.set()

        for _ in range(200):
            if (
                websocket.close.await_count
                and handler._client_generations.get(client_id, 0) > generation
            ):
                break
            await asyncio.sleep(0.01)
        assert handler._client_generations[client_id] > generation
        websocket.close.assert_awaited_once()
        assert client_id not in handler.connection_managers
        websocket.disconnect()
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(task, timeout=5)

    @pytest.mark.asyncio
    async def test_force_remove_drops_mirrored_registry_entry(self):
        handler = _handler()
        client_id = uuid.uuid4()
        handler.client_registry[client_id] = RegisteredClientInfo(
            client_id=client_id,
            cidrs=["10.0.0.5/32"],
            unix_sockets=[],
            server_id=uuid.uuid4(),
        )
        handler._cidr_registry.insert("10.0.0.5/32", client_id)

        update = ClientUpdateMessage(
            server_id=uuid.uuid4(),
            updates=[
                ClientUpdateInfo(
                    client_id=client_id, action="force_remove", cidrs=["10.0.0.5/32"]
                )
            ],
        )
        await handler.handle_peer_client_update(update)

        assert client_id not in handler.client_registry
        assert handler.get_connection_manager("10.0.0.5") is None

    @pytest.mark.asyncio
    async def test_force_remove_update_round_trips_through_the_protocol(self):
        client_id = uuid.uuid4()
        msg = ClientUpdateMessage(
            server_id=uuid.uuid4(),
            updates=[
                ClientUpdateInfo(
                    client_id=client_id, action="force_remove", cidrs=["10.0.0.6/32"]
                )
            ],
        )
        parsed = parse_message(pack_message(msg))
        assert parsed.updates[0].action == "force_remove"
        assert parsed.updates[0].client_id == client_id


def _mirror(handler, cidr="10.0.6.1/32"):
    """Register a mirrored route on ``handler``; returns (client_id, owner_id)."""
    client_id = uuid.uuid4()
    owner_id = uuid.uuid4()
    handler.client_registry[client_id] = RegisteredClientInfo(
        client_id=client_id,
        cidrs=[cidr],
        unix_sockets=[],
        server_id=owner_id,
    )
    handler._cidr_registry.insert(cidr, client_id)
    return client_id, owner_id


class TestPeerUpdateOwnership:
    @pytest.mark.asyncio
    async def test_remove_from_a_peer_keeps_a_locally_owned_tunnel(self):
        # A "remove" echoed by a mirror, or sent late by the worker's previous
        # server, must not wipe the registration of the tunnel this server
        # holds while its websocket is still open.
        handler = _handler()
        handler._enqueue_client_update = MagicMock()
        client_id = uuid.uuid4()
        websocket = _disconnecting_websocket()
        task = asyncio.create_task(
            handler.handle_client_connection(
                websocket,
                RegisteredClientInfo(client_id=client_id, cidrs=["10.0.6.2/32"]),
            )
        )
        await _wait_for_registration(handler, client_id, websocket)

        await handler.handle_peer_client_update(
            ClientUpdateMessage(
                server_id=uuid.uuid4(),
                updates=[ClientUpdateInfo(client_id=client_id, action="remove")],
            )
        )

        assert client_id in handler.client_registry
        assert handler.get_connection_manager("10.0.6.2").websocket is websocket
        websocket.disconnect()
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(task, timeout=5)

    @pytest.mark.parametrize("from_owner", [True, False])
    @pytest.mark.asyncio
    async def test_remove_drops_only_the_route_of_the_announcing_server(
        self, from_owner
    ):
        # A mirror honours the "remove" of the server that announced the
        # route. The same client id owned by another server (the worker moved,
        # and its previous server's "remove" arrives late) is left alone.
        handler = _handler()
        client_id, owner_id = _mirror(handler)
        await handler.handle_peer_client_update(
            ClientUpdateMessage(
                server_id=owner_id if from_owner else uuid.uuid4(),
                updates=[ClientUpdateInfo(client_id=client_id, action="remove")],
            )
        )

        if from_owner:
            assert client_id not in handler.client_registry
            assert handler._cidr_registry.find_exact("10.0.6.1/32") is None
        else:
            assert client_id in handler.client_registry
            assert handler._cidr_registry.find_exact("10.0.6.1/32") == client_id

    @pytest.mark.asyncio
    async def test_add_from_a_peer_does_not_replace_a_locally_owned_tunnel(self):
        handler = _handler()
        handler._enqueue_client_update = MagicMock()
        client_id = uuid.uuid4()
        websocket = _disconnecting_websocket()
        task = asyncio.create_task(
            handler.handle_client_connection(
                websocket,
                RegisteredClientInfo(client_id=client_id, cidrs=["10.0.6.3/32"]),
            )
        )
        await _wait_for_registration(handler, client_id, websocket)

        await handler.handle_peer_client_update(
            ClientUpdateMessage(
                server_id=uuid.uuid4(),
                updates=[ClientUpdateInfo(client_id=client_id, action="add", cidrs=[])],
            )
        )

        registered = handler.client_registry[client_id]
        assert registered.server_id == handler._server_info.server_id
        assert registered.cidrs == ["10.0.6.3/32"]
        assert handler.get_connection_manager("10.0.6.3").websocket is websocket
        websocket.disconnect()
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(task, timeout=5)

    @pytest.mark.asyncio
    async def test_force_remove_on_a_mirror_is_not_echoed(self):
        # Every replica receives the originating server's force_remove. A
        # mirror that answered it with its own "remove" would amplify one
        # update into one per replica.
        handler = _handler()
        handler._enqueue_client_update = MagicMock()
        client_id, _ = _mirror(handler)

        await handler.handle_peer_client_update(
            ClientUpdateMessage(
                server_id=uuid.uuid4(),
                updates=[ClientUpdateInfo(client_id=client_id, action="force_remove")],
            )
        )

        assert client_id not in handler.client_registry
        handler._enqueue_client_update.assert_not_called()

    @pytest.mark.asyncio
    async def test_force_remove_from_an_unauthenticated_peer_is_ignored(self, caplog):
        # Without an authenticator a federation peer is whatever it claims
        # to be, so it is not trusted with an update that closes tunnels.
        handler = _handler(authenticator=NoOpAuthenticator())
        handler._enqueue_client_update = MagicMock()
        client_id = uuid.uuid4()
        websocket = _disconnecting_websocket()
        task = asyncio.create_task(
            handler.handle_client_connection(
                websocket,
                RegisteredClientInfo(client_id=client_id, cidrs=["10.0.7.1/32"]),
            )
        )
        await _wait_for_registration(handler, client_id, websocket)

        with caplog.at_level(logging.WARNING):
            await handler.handle_peer_client_update(
                ClientUpdateMessage(
                    server_id=uuid.uuid4(),
                    updates=[
                        ClientUpdateInfo(client_id=client_id, action="force_remove")
                    ],
                )
            )

        assert handler.get_connection_manager("10.0.7.1").websocket is websocket
        websocket.close.assert_not_awaited()
        # Only the registration's own announcement was sent.
        handler._enqueue_client_update.assert_called_once()
        assert any("unauthenticated peer" in r.message for r in caplog.records)
        websocket.disconnect()
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(task, timeout=5)

    @pytest.mark.asyncio
    async def test_one_direction_disconnecting_keeps_the_peer_routes(self):
        # Both directions of a peer are connected and one socket reports a
        # disconnect. The other direction still serves the peer's routes, so
        # the disconnect cleanup leaves them alone.
        handler = _handler()
        client_id, owner_id = _mirror(handler, "10.0.7.13/32")
        incoming_ws, outgoing_ws = _websocket(), _websocket()
        inbox = asyncio.Queue()
        incoming_ws.receive = inbox.get
        handler.serving_peers[owner_id] = _peer(incoming_ws)
        handler.peers[owner_id] = _peer(outgoing_ws)
        handler._serving_peer_tasks[owner_id] = asyncio.create_task(
            handler.handle_peer(incoming_ws, owner_id)
        )
        await asyncio.sleep(0)

        inbox.put_nowait({"type": "websocket.disconnect"})
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.wait_for(handler._serving_peer_tasks.get(owner_id), timeout=5)

        assert owner_id not in handler.serving_peers
        assert owner_id not in handler._serving_peer_tasks
        assert handler.peers[owner_id].websocket is outgoing_ws
        assert client_id in handler.client_registry

    @pytest.mark.asyncio
    async def test_peer_disconnect_drops_the_routes_it_announced(self):
        handler = _handler()
        client_id, owner_id = _mirror(handler, "10.0.7.2/32")
        other_id, _ = _mirror(handler, "10.0.7.3/32")

        await handler._remove_clients_from_peer(owner_id)

        assert client_id not in handler.client_registry
        assert other_id in handler.client_registry

    @pytest.mark.asyncio
    async def test_disconnect_of_a_replaced_peer_connection_keeps_the_new_routes(
        self,
    ):
        # The peer reconnected under the same server id before its old
        # socket's disconnect was handled. That disconnect must not drop the
        # routes the new connection announced.
        handler = _handler()
        client_id, owner_id = _mirror(handler, "10.0.7.4/32")
        old_ws, new_ws = _websocket(), _websocket()
        handler.peers[owner_id] = _peer(new_ws)

        await handler._remove_clients_from_peer(owner_id, old_ws)
        assert client_id in handler.client_registry

        await handler._remove_clients_from_peer(owner_id, new_ws)
        assert client_id not in handler.client_registry

    @pytest.mark.parametrize("action", ["add", "remove"])
    @pytest.mark.asyncio
    async def test_updates_from_a_replaced_peer_connection_are_ignored(self, action):
        # A peer that reconnects keeps its server id. An update still queued on
        # its previous websocket arrives after the replacement announced its
        # routes; applying it would overwrite or remove them. Updates are tied
        # to the connection they arrived on, and that one is no longer current.
        handler = _handler()
        client_id, owner_id = _mirror(handler, "10.0.7.6/32")
        old_ws, new_ws = _websocket(), _websocket()
        handler.peers[owner_id] = _peer(new_ws)
        update = ClientUpdateMessage(
            server_id=owner_id,
            updates=[ClientUpdateInfo(client_id=client_id, action=action, cidrs=[])],
        )

        await handler.handle_peer_client_update(update, websocket=old_ws)

        registered = handler.client_registry[client_id]
        assert registered.cidrs == ["10.0.7.6/32"]
        assert handler._cidr_registry.find_exact("10.0.7.6/32") == client_id

        # The same update on the current connection is applied.
        await handler.handle_peer_client_update(update, websocket=new_ws)
        if action == "add":
            assert handler.client_registry[client_id].cidrs == []
        else:
            assert client_id not in handler.client_registry

    @pytest.mark.asyncio
    async def test_peer_cleanup_stops_when_the_peer_reconnects_midway(self):
        # The peer replaces its connection after the disconnect cleanup took
        # its snapshot but before it reached every client. The clients not yet
        # removed were announced by the new connection and stay; the one the
        # cleanup already handled is what the old connection had announced.
        handler = _handler()
        owner_id = uuid.uuid4()
        first, second = uuid.uuid4(), uuid.uuid4()
        for client_id, address in ((first, "10.0.7.7"), (second, "10.0.7.8")):
            handler.client_registry[client_id] = RegisteredClientInfo(
                client_id=client_id,
                cidrs=[f"{address}/32"],
                unix_sockets=[],
                server_id=owner_id,
            )
            handler._cidr_registry.insert(f"{address}/32", client_id)
        old_ws, new_ws = _websocket(), _websocket()
        real_remove = handler._cidr_registry.remove_client
        reconnected = {"done": False}

        def remove_then_reconnect(client_id):
            real_remove(client_id)
            if not reconnected["done"]:
                # The peer's new connection is registered right after the
                # first client of the old one was removed.
                reconnected["done"] = True
                handler.peers[owner_id] = _peer(new_ws)

        handler._cidr_registry.remove_client = remove_then_reconnect

        await handler._remove_clients_from_peer(owner_id, old_ws)

        assert first not in handler.client_registry
        assert second in handler.client_registry
        assert handler._cidr_registry.find_exact("10.0.7.8/32") == second

    @pytest.mark.asyncio
    async def test_update_on_an_unregistered_socket_is_stale(self):
        # Every peer connection is registered before its updates are handled,
        # so an update on a socket with no entry belongs to no current peer.
        handler = _handler()
        client_id, owner_id = _mirror(handler, "10.0.7.9/32")

        await handler.handle_peer_client_update(
            ClientUpdateMessage(
                server_id=owner_id,
                updates=[ClientUpdateInfo(client_id=client_id, action="remove")],
            ),
            websocket=_websocket(),
        )

        assert client_id in handler.client_registry

    @pytest.mark.asyncio
    async def test_update_on_the_incoming_socket_of_a_bidirectional_peer(self):
        # Two servers may be connected in both directions. An update on the
        # incoming socket must be honoured even though the outgoing entry for
        # the same server id is a different socket; otherwise each side stops
        # learning the other's routes.
        handler = _handler()
        client_id, owner_id = _mirror(handler, "10.0.7.10/32")
        handler.peers[owner_id] = _peer(_websocket())
        incoming_ws = _websocket()
        handler.serving_peers[owner_id] = _peer(incoming_ws)

        await handler.handle_peer_client_update(
            ClientUpdateMessage(
                server_id=owner_id,
                updates=[ClientUpdateInfo(client_id=client_id, action="remove")],
            ),
            websocket=incoming_ws,
        )

        assert client_id not in handler.client_registry

    @pytest.mark.parametrize("action", ["remove", "force_remove"])
    @pytest.mark.asyncio
    async def test_connection_replaced_while_waiting_for_the_lock(self, action):
        # The connection is current when the update is checked, and replaced
        # while the handler waits for the client's section. A route update is
        # state: the decision is re-taken under the section, so nothing of the
        # replacement's is removed. force_remove is a command keyed by the
        # client id, and the replacement's snapshot does not replay it, so it
        # is carried out whichever connection it arrived on.
        handler = _handler()
        client_id, owner_id = _mirror(handler, "10.0.7.11/32")
        old_ws = _websocket()
        handler.peers[owner_id] = _peer(old_ws)
        real_section = handler._client_update_section
        replaced = {"done": False}

        @contextlib.asynccontextmanager
        async def section_with_a_replacement_racing_in(client_id):
            if not replaced["done"]:
                replaced["done"] = True
                handler.peers[owner_id] = _peer(_websocket())
            async with real_section(client_id):
                yield

        handler._client_update_section = section_with_a_replacement_racing_in

        await handler.handle_peer_client_update(
            ClientUpdateMessage(
                server_id=owner_id,
                updates=[ClientUpdateInfo(client_id=client_id, action=action)],
            ),
            websocket=old_ws,
        )

        if action == "remove":
            assert client_id in handler.client_registry
            assert handler._cidr_registry.find_exact("10.0.7.11/32") == client_id
        else:
            assert client_id not in handler.client_registry
            assert handler._cidr_registry.find_exact("10.0.7.11/32") is None

    @pytest.mark.parametrize("action", ["add", "remove", "force_remove"])
    @pytest.mark.asyncio
    async def test_update_naming_another_server_is_dropped(self, action):
        # The server id in an update is payload, not identity. A peer speaks
        # only for itself (updates are never relayed), so an update naming a
        # different server is dropped whatever it asks for, including a
        # forced release of somebody else's tunnel.
        handler = _handler()
        client_id, owner_id = _mirror(handler, "10.0.7.12/32")
        incoming = _websocket()
        handler.serving_peers[owner_id] = _peer(incoming)

        await handler.handle_peer_client_update(
            ClientUpdateMessage(
                server_id=owner_id,
                updates=[ClientUpdateInfo(client_id=client_id, action=action)],
            ),
            websocket=incoming,
            sender_id=uuid.uuid4(),
        )

        assert handler.client_registry[client_id].cidrs == ["10.0.7.12/32"]
        assert handler._cidr_registry.find_exact("10.0.7.12/32") == client_id

    @pytest.mark.asyncio
    async def test_late_disconnect_of_a_replaced_peer_keeps_the_new_peer(self):
        # The peer reconnected under the same server id, and only then does
        # its old socket report a disconnect. That disconnect must not drop
        # the new connection from the peer table, nor the clients the new
        # connection announced.
        handler = _handler()
        client_id, owner_id = _mirror(handler, "10.0.7.5/32")
        old_ws = _websocket()
        inbox = asyncio.Queue()
        old_ws.receive = inbox.get
        handler.peers[owner_id] = _peer(old_ws)
        old_task = asyncio.create_task(handler.handle_peer(old_ws, owner_id))

        new_ws = _websocket()
        handler.peers[owner_id] = _peer(new_ws)
        inbox.put_nowait({"type": "websocket.disconnect"})
        await asyncio.wait_for(old_task, timeout=5)

        assert handler.peers[owner_id].websocket is new_ws
        assert owner_id not in handler.peer_tasks
        assert client_id in handler.client_registry
        assert handler._cidr_registry.find_exact("10.0.7.5/32") == client_id


class TestForcedReleaseAcrossReplicas:
    @pytest.mark.asyncio
    async def test_release_on_mirror_replica_closes_the_tunnel_on_the_owner(self):
        # Two federated replicas: the owner holds the worker's tunnel
        # websocket, the mirror only holds a mirrored route. A delete request
        # landing on the mirror must make the owner close the live tunnel and
        # drop the route on both replicas, without the worker being stopped.
        owner = _handler()
        mirror = _handler()
        owner.serving_peers[mirror._server_info.server_id] = _peer(
            _peer_websocket(mirror)
        )
        mirror.peers[owner._server_info.server_id] = _peer(_peer_websocket(owner))
        client_id = uuid.uuid4()
        cidr = "10.0.4.4/32"

        tunnel_ws = _disconnecting_websocket()
        tunnel = asyncio.create_task(
            owner.handle_client_connection(
                tunnel_ws,
                RegisteredClientInfo(client_id=client_id, cidrs=[cidr]),
            )
        )
        await _wait_for_registration(owner, client_id, tunnel_ws)
        await _drain_peer_updates(owner, mirror)
        assert client_id in mirror.client_registry
        assert mirror.get_connection_manager("10.0.4.4") is not None

        # The delete request reaches the replica that does not hold the
        # tunnel: its own release succeeds, and the owner is told to release.
        assert await mirror.force_release(client_id) is True
        await _drain_peer_updates(owner, mirror)

        assert client_id not in owner.connection_managers
        assert client_id not in owner.client_registry
        assert owner.get_connection_manager("10.0.4.4") is None
        tunnel_ws.close.assert_awaited()
        assert client_id not in mirror.client_registry
        assert mirror.get_connection_manager("10.0.4.4") is None

        # The closed socket's receive loop unwinds; its own cleanup must be
        # a no-op rather than a second release.
        tunnel_ws.disconnect()
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(tunnel, timeout=5)


class TestPeerUpdateDelivery:
    @pytest.mark.asyncio
    async def test_peer_set_change_during_send_does_not_skip_remaining_peers(
        self,
    ):
        # A peer connects while an update is being sent. Every peer that was
        # present when the send started still receives the update; the late
        # peer is announced to by its own connect handler instead.
        handler = _handler()
        mutating_ws = _websocket()
        healthy_ws = _websocket()
        arriving_ws = _websocket()
        handler.peers[uuid.uuid4()] = _peer(mutating_ws)
        handler.peers[uuid.uuid4()] = _peer(healthy_ws)
        late_peer = _peer(arriving_ws)
        late_key = uuid.uuid4()

        async def send_bytes(data):
            handler.serving_peers[late_key] = late_peer
            handler.peers.clear()

        mutating_ws.send_bytes = AsyncMock(side_effect=send_bytes)

        await handler._send_client_update_to_peers(b"")

        mutating_ws.send_bytes.assert_awaited_once_with(b"")
        healthy_ws.send_bytes.assert_awaited_once_with(b"")
        arriving_ws.send_bytes.assert_not_awaited()

        # The next update reaches the peer that connected meanwhile.
        await handler._send_client_update_to_peers(b"later")
        arriving_ws.send_bytes.assert_awaited_once_with(b"later")

    @pytest.mark.asyncio
    async def test_wedged_peer_is_dropped_and_does_not_block_the_others(
        self, monkeypatch, caplog
    ):
        # One peer stops reading (its write buffer stays full) and, being
        # half-open, does not complete the close either. It is dropped from
        # the peer maps and its handler is cancelled, so no later update pays
        # the wait again, and the routes announced through it are removed.
        monkeypatch.setattr(message_server, "PEER_SEND_TIMEOUT", 0.05)
        handler = _handler()
        wedged_ws, healthy_ws = _websocket(), _websocket()
        wedged_id = uuid.uuid4()
        handler.peers[wedged_id] = _peer(wedged_ws)
        handler.peers[uuid.uuid4()] = _peer(healthy_ws)
        mirrored, _ = _mirror(handler, "10.0.8.1/32")
        handler.client_registry[mirrored].server_id = wedged_id
        stuck = asyncio.Event()

        async def never_delivered(data):
            await stuck.wait()

        wedged_ws.send_bytes = AsyncMock(side_effect=never_delivered)
        wedged_ws.receive = stuck.wait
        wedged_task = asyncio.create_task(handler.handle_peer(wedged_ws, wedged_id))
        handler.peer_tasks[wedged_id] = wedged_task
        await asyncio.sleep(0)

        with caplog.at_level(logging.WARNING):
            await asyncio.wait_for(handler._send_client_update_to_peers(b""), timeout=5)

        healthy_ws.send_bytes.assert_awaited_once_with(b"")
        wedged_ws.close.assert_awaited_once()
        assert any("wedged" in record.message for record in caplog.records)

        # Dropped: no entry, no live handler, no routes left behind.
        assert wedged_id not in handler.peers
        assert wedged_id not in handler.peer_tasks
        assert mirrored not in handler.client_registry
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.wait_for(wedged_task, timeout=1)
        assert wedged_task.cancelled()

        # The next update goes to the healthy peer without waiting again.
        await asyncio.wait_for(
            handler._send_client_update_to_peers(b"later"), timeout=5
        )
        wedged_ws.send_bytes.assert_awaited_once()
        healthy_ws.send_bytes.assert_awaited_with(b"later")

    @pytest.mark.asyncio
    async def test_wedged_incoming_socket_does_not_cancel_the_outgoing_handler(
        self, monkeypatch
    ):
        # Both directions of a peer are connected; only the outgoing one owns
        # a handler task. The incoming socket stalls and is dropped; the
        # healthy outgoing connection and its task are left alone.
        monkeypatch.setattr(message_server, "PEER_SEND_TIMEOUT", 0.05)
        handler = _handler()
        wedged_ws, outgoing_ws = _websocket(), _websocket()
        stuck = asyncio.Event()
        peer_id = uuid.uuid4()
        handler.serving_peers[peer_id] = _peer(wedged_ws)
        handler.peers[peer_id] = _peer(outgoing_ws)
        outgoing_ws.receive = stuck.wait
        outgoing_task = asyncio.create_task(handler.handle_peer(outgoing_ws, peer_id))
        handler.peer_tasks[peer_id] = outgoing_task
        await asyncio.sleep(0)

        async def never_delivered(data):
            await stuck.wait()

        wedged_ws.send_bytes = AsyncMock(side_effect=never_delivered)
        await asyncio.wait_for(handler._send_client_update_to_peers(b""), timeout=5)

        assert peer_id not in handler.serving_peers
        assert handler.peers[peer_id].websocket is outgoing_ws
        assert handler.peer_tasks[peer_id] is outgoing_task
        assert not outgoing_task.done()

        outgoing_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await outgoing_task

    @pytest.mark.asyncio
    async def test_wedged_incoming_peer_is_dropped_with_its_routes(self, monkeypatch):
        # An incoming peer's socket is half-open: it never reports the
        # disconnect itself. Dropping it ends its handler too, so the routes
        # announced through it are removed instead of staying pinned to a
        # dead peer.
        monkeypatch.setattr(message_server, "PEER_SEND_TIMEOUT", 0.05)
        handler = _handler()
        wedged_ws = _websocket()
        stuck = asyncio.Event()
        peer_id = uuid.uuid4()
        handler.serving_peers[peer_id] = _peer(wedged_ws)
        wedged_ws.receive = stuck.wait
        incoming_task = asyncio.create_task(handler.handle_peer(wedged_ws, peer_id))
        handler._serving_peer_tasks[peer_id] = incoming_task
        mirrored, _ = _mirror(handler, "10.0.8.2/32")
        handler.client_registry[mirrored].server_id = peer_id
        await asyncio.sleep(0)

        async def never_delivered(data):
            await stuck.wait()

        wedged_ws.send_bytes = AsyncMock(side_effect=never_delivered)
        await asyncio.wait_for(handler._send_client_update_to_peers(b""), timeout=5)
        # Awaited first: the removals below happen in the handler's finally.
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.wait_for(incoming_task, timeout=5)

        assert peer_id not in handler.serving_peers
        assert peer_id not in handler._serving_peer_tasks
        assert mirrored not in handler.client_registry

        assert peer_id not in handler.serving_peers
        assert peer_id not in handler._serving_peer_tasks
        assert mirrored not in handler.client_registry
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.wait_for(incoming_task, timeout=5)

    @pytest.mark.asyncio
    async def test_failed_broadcast_is_logged(self, caplog):
        # The chain task is not awaited by anyone. An unexpected failure in
        # it must be logged, not only surface at garbage collection.
        handler = _handler()
        client_id = uuid.uuid4()

        async def fail(msg_data):
            raise RuntimeError("peer registry is gone")

        handler._send_client_update_to_peers = fail

        with caplog.at_level(logging.ERROR):
            handler._enqueue_client_update("remove", client_id, [], [])
            await _drain_peer_updates(handler)

        assert any(
            "Client update broadcast failed" in record.message
            and str(client_id) in record.message
            for record in caplog.records
        )

    @pytest.mark.asyncio
    async def test_announcement_reaches_only_the_new_peer(self):
        # Peers already holding a client's route must not re-process it each
        # time another server connects.
        handler = _handler()
        client_id = uuid.uuid4()
        handler.client_registry[client_id] = RegisteredClientInfo(
            client_id=client_id,
            cidrs=["10.0.5.1/32"],
            unix_sockets=[],
            server_id=handler._server_info.server_id,
        )
        held_ws = _websocket()
        new_ws = _websocket()
        handler.peers[uuid.uuid4()] = _peer(held_ws)

        await handler.send_client_update_to_peer(new_ws, "add")
        await _drain_peer_updates(handler)

        new_ws.send_bytes.assert_awaited_once()
        held_ws.send_bytes.assert_not_awaited()
        announced = parse_message(new_ws.send_bytes.await_args.args[0])
        assert announced.updates[0].action == "add"
        assert announced.updates[0].client_id == client_id

    @pytest.mark.asyncio
    async def test_client_released_during_the_announcement_is_not_announced(self):
        # The new peer already receives this server's broadcasts. A client
        # released after the registry snapshot but before its turn must not
        # get a stale "add" behind its own "remove".
        handler = _handler()
        handler._enqueue_client_update = MagicMock()
        kept, released = uuid.uuid4(), uuid.uuid4()
        for client_id, address in ((kept, "10.0.5.2"), (released, "10.0.5.3")):
            handler.client_registry[client_id] = RegisteredClientInfo(
                client_id=client_id,
                cidrs=[f"{address}/32"],
                unix_sockets=[],
                server_id=handler._server_info.server_id,
            )
        real_section = handler._client_update_section
        raced = {"done": False}

        @contextlib.asynccontextmanager
        async def section_with_a_release_racing_in(client_id):
            if not raced["done"]:
                # Runs once the snapshot is taken, before the first client's
                # section is entered.
                raced["done"] = True
                await handler.release_client(released)
            async with real_section(client_id):
                yield

        handler._client_update_section = section_with_a_release_racing_in

        await handler.send_client_update_to_peer(_websocket(), "add")

        announced = [
            call.args[1] for call in handler._enqueue_client_update.call_args_list
        ]
        assert announced == [kept]


class TestPeerUpdateOrdering:
    @pytest.mark.asyncio
    async def test_peer_updates_are_chained_remove_before_add(self):
        # A reconnect enqueues its add while the previous socket's remove is
        # still being sent. Sends are chained per client, so peers observe
        # remove before add even though the reconnection itself registered
        # without waiting on the in-flight send.
        handler = _handler()
        first_send = asyncio.Event()
        release_first = asyncio.Event()
        sent = []

        real_send = MessageServerHandler._send_client_update_to_peers

        async def slow_first_send(self, msg_data):
            if not first_send.is_set():
                first_send.set()
                await release_first.wait()
            sent.append(msg_data)
            await real_send(self, msg_data)

        handler._send_client_update_to_peers = slow_first_send.__get__(handler)
        client_id = uuid.uuid4()

        old_ws = _disconnecting_websocket()
        old_task = asyncio.create_task(
            handler.handle_client_connection(
                old_ws,
                RegisteredClientInfo(client_id=client_id, cidrs=["10.0.0.7/32"]),
            )
        )
        await _wait_for_registration(handler, client_id, old_ws)
        await first_send.wait()  # the add send is now wedged

        old_ws.disconnect()
        await old_task

        new_ws = _disconnecting_websocket()
        new_task = asyncio.create_task(
            handler.handle_client_connection(
                new_ws,
                RegisteredClientInfo(client_id=client_id, cidrs=["10.0.0.7/32"]),
            )
        )
        await _wait_for_registration(handler, client_id, new_ws)

        # The reconnection registered while the first send was still wedged,
        # and its update is queued behind it.
        assert sent == []
        release_first.set()
        for _ in range(200):
            if len(sent) >= 3:
                break
            await asyncio.sleep(0.01)

        # add (from registration), then remove, then add — peers observe the
        # client's updates strictly in the order the server produced them.
        actions = [parse_message(data).updates[0].action for data in sent]
        assert actions == ["add", "remove", "add"]

        new_ws.disconnect()
        await asyncio.wait_for(new_task, timeout=5)


class TestReconnectReplacesClaimSet:
    @pytest.mark.asyncio
    async def test_reconnect_with_changed_cidr_drops_the_old_route(self):
        # A worker that re-registers with a different address must not keep
        # its previous CIDR claimed: the old address could then be routed to
        # the new tunnel, and another worker claiming it would be rejected
        # as a foreign claim.
        handler = _handler()
        handler._enqueue_client_update = MagicMock()
        client_id = uuid.uuid4()

        old_ws = _scripted_websocket([])
        old_task = asyncio.create_task(
            handler.handle_client_connection(
                old_ws,
                RegisteredClientInfo(client_id=client_id, cidrs=["10.0.1.1/32"]),
            )
        )
        await _wait_for_registration(handler, client_id, old_ws)

        new_ws = _disconnecting_websocket()
        new_task = asyncio.create_task(
            handler.handle_client_connection(
                new_ws,
                RegisteredClientInfo(client_id=client_id, cidrs=["10.0.1.2/32"]),
            )
        )
        await _wait_for_registration(handler, client_id, new_ws)

        assert handler.get_connection_manager("10.0.1.1") is None
        assert handler.get_connection_manager("10.0.1.2").websocket is new_ws

        new_ws.disconnect()
        await asyncio.wait_for(new_task, timeout=5)
        old_ws.closed = True
        await asyncio.wait_for(old_task, timeout=5)


class TestConcurrentClaims:
    @pytest.mark.asyncio
    async def test_two_clients_claiming_one_cidr_concurrently_one_wins(self):
        # The ownership check and the claim write must be one atomic critical
        # section across clients: if both registrations could observe "no
        # owner", the later write would silently steal the other's route.
        handler = _handler()
        handler._enqueue_client_update = MagicMock()
        cidr = ["10.0.2.7/32"]

        ws_a = _disconnecting_websocket()
        ws_b = _disconnecting_websocket()
        tasks = [
            asyncio.create_task(
                handler.handle_client_connection(
                    ws,
                    RegisteredClientInfo(client_id=client_id, cidrs=cidr),
                )
            )
            for ws, client_id in (
                (ws_a, uuid.uuid4()),
                (ws_b, uuid.uuid4()),
            )
        ]

        # Let both registrations run to completion; exactly one registered.
        await asyncio.sleep(0.1)
        registered = [
            client_id
            for client_id in handler.client_registry
            if cidr[0] in handler.client_registry[client_id].cidrs
        ]
        rejected = [ws for ws in (ws_a, ws_b) if ws.close.await_count > 0]
        assert len(registered) == 1
        assert len(rejected) == 1

        for ws in (ws_a, ws_b):
            ws.disconnect()
        for task in tasks:
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(task, timeout=2)


class TestClientHeartbeatSender:
    @pytest.mark.asyncio
    async def test_first_heartbeat_is_sent_without_waiting_for_the_interval(
        self, monkeypatch
    ):
        # The server reaps only a tunnel that has heartbeated at least once.
        # Waiting a full interval before the first heartbeat would leave the
        # connection treated as a legacy client if it goes half-open in between.
        monkeypatch.setattr(message_client, "HEARTBEAT_INTERVAL", 3600)
        websocket = MagicMock()
        websocket.send = AsyncMock()
        websocket.close = AsyncMock()
        client = message_client.MessageClient(
            server_endpoint="http://127.0.0.1:1", client_id=uuid.uuid4()
        )

        task = asyncio.create_task(client._send_heartbeats(websocket))
        for _ in range(100):
            if websocket.send.await_count >= 1:
                break
            await asyncio.sleep(0.01)
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

        websocket.send.assert_awaited_once()
        assert isinstance(
            parse_message(websocket.send.await_args.args[0]), HeartbeatMessage
        )
        websocket.close.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_failed_heartbeat_send_closes_the_tunnel(self, monkeypatch):
        # The server reaps a tunnel whose heartbeat has gone silent. If a
        # heartbeat send fails, the client must close the connection so its
        # retry loop reconnects immediately, rather than staying open in
        # one-way silence until the server's reaper fires.
        from gpustack.websocket_proxy import message_client

        monkeypatch.setattr(message_client, "HEARTBEAT_INTERVAL", 0.01)
        websocket = MagicMock()
        websocket.send = AsyncMock(side_effect=RuntimeError("write buffer full"))
        websocket.close = AsyncMock()
        client = message_client.MessageClient(
            server_endpoint="http://127.0.0.1:1", client_id=uuid.uuid4()
        )

        task = asyncio.create_task(client._send_heartbeats(websocket))
        await asyncio.wait_for(task, timeout=5)

        websocket.send.assert_awaited()
        websocket.close.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_healthy_heartbeat_sender_keeps_sending(self, monkeypatch):
        from gpustack.websocket_proxy import message_client

        monkeypatch.setattr(message_client, "HEARTBEAT_INTERVAL", 0.01)
        websocket = MagicMock()
        websocket.send = AsyncMock()
        websocket.close = AsyncMock()
        client = message_client.MessageClient(
            server_endpoint="http://127.0.0.1:1", client_id=uuid.uuid4()
        )

        task = asyncio.create_task(client._send_heartbeats(websocket))
        for _ in range(100):
            if websocket.send.await_count >= 3:
                break
            await asyncio.sleep(0.01)
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

        assert websocket.send.await_count >= 3
        websocket.close.assert_not_awaited()


class TestRegistrationCancelled:
    @pytest.mark.asyncio
    async def test_cancellation_during_registration_releases_claims(self):
        # The claims are written before the first await after them (the
        # generation bump). A task cancelled at that await must still release
        # the registration via the shielded fallback, or the CIDR stays
        # claimed until a server restart.
        handler = _handler()
        handler._enqueue_client_update = MagicMock()

        async def cancel_at_generation(client_id):
            raise asyncio.CancelledError()

        handler._get_next_generation = cancel_at_generation
        client_id = uuid.uuid4()

        task = asyncio.create_task(
            handler.handle_client_connection(
                _disconnecting_websocket(),
                RegisteredClientInfo(client_id=client_id, cidrs=["10.0.3.1/32"]),
            )
        )
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=5)

        # The shielded fallback releases asynchronously after cancellation.
        for _ in range(100):
            if handler.get_connection_manager("10.0.3.1") is None:
                break
            await asyncio.sleep(0.01)
        assert handler.get_connection_manager("10.0.3.1") is None
        assert client_id not in handler.client_registry


class TestRejectionLogs:
    @pytest.mark.asyncio
    async def test_foreign_claim_rejection_names_the_owner(self, caplog):
        handler = _handler()
        owner = uuid.uuid4()
        handler.client_registry[owner] = RegisteredClientInfo(
            client_id=owner, cidrs=["10.0.0.8/32"]
        )
        handler._cidr_registry.insert("10.0.0.8/32", owner)
        websocket = _websocket()

        with caplog.at_level(logging.WARNING):
            await handler.handle_client_connection(
                websocket,
                RegisteredClientInfo(client_id=uuid.uuid4(), cidrs=["10.0.0.8/32"]),
            )

        assert any(
            "owned by another client" in record.message and str(owner) in record.message
            for record in caplog.records
        )
        websocket.close.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_rejected_registration_close_is_bounded(self, monkeypatch, caplog):
        # A rejected client is the least likely to complete a close handshake;
        # refusing it must not park the connection handler on that handshake.
        monkeypatch.setattr(message_server, "CLOSE_HANDSHAKE_TIMEOUT", 0.05)
        handler = _handler()
        owner = uuid.uuid4()
        handler.client_registry[owner] = RegisteredClientInfo(
            client_id=owner, cidrs=["10.0.0.8/32"]
        )
        handler._cidr_registry.insert("10.0.0.8/32", owner)
        websocket = _websocket()
        never = asyncio.Event()

        async def hang(**kwargs):
            await never.wait()

        websocket.close = AsyncMock(side_effect=hang)

        with caplog.at_level(logging.WARNING):
            await asyncio.wait_for(
                handler.handle_client_connection(
                    websocket,
                    RegisteredClientInfo(client_id=uuid.uuid4(), cidrs=["10.0.0.8/32"]),
                ),
                timeout=3,
            )

        websocket.close.assert_awaited_once()
        assert any("rejected client" in r.message for r in caplog.records)


class TestDisconnectCleanup:
    """What runs, and in which order, once a tunnel's receive loop ended."""

    @pytest.mark.asyncio
    async def test_reconnect_supersedes_the_still_registered_socket(self):
        # The previous socket has not reported a disconnect when the worker
        # reconnects. Its receive loop is ended at registration and its
        # sessions torn down; its socket is closed in the background, since a
        # half-open one would otherwise hold the new tunnel back for the whole
        # close timeout. A later release of the client id reaches the loop that
        # is actually current.
        handler = _handler()
        handler._enqueue_client_update = MagicMock()
        client_id = uuid.uuid4()
        inbox = asyncio.Queue()
        old_ws = _websocket()
        old_ws.receive = inbox.get
        handshake = asyncio.Event()

        async def hang(**kwargs):
            await handshake.wait()

        old_ws.close = AsyncMock(side_effect=hang)
        old_task = asyncio.create_task(
            handler.handle_client_connection(
                old_ws,
                RegisteredClientInfo(client_id=client_id, cidrs=["10.0.10.1/32"]),
            )
        )
        await _wait_for_registration(handler, client_id, old_ws)
        old_manager = handler.connection_managers[client_id]
        old_manager.close_all = AsyncMock()

        new_ws = _disconnecting_websocket()
        new_task = asyncio.create_task(
            handler.handle_client_connection(
                new_ws,
                RegisteredClientInfo(client_id=client_id, cidrs=["10.0.10.1/32"]),
            )
        )
        # Registered and serving while the old socket's close is still pending.
        await _wait_for_registration(handler, client_id, new_ws)
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.wait_for(old_task, timeout=5)

        old_ws.close.assert_awaited_once()
        assert not handshake.is_set()
        assert not new_task.done()
        old_manager.close_all.assert_awaited_once()
        assert handler._client_receive_tasks[client_id] is new_task
        assert handler.get_connection_manager("10.0.10.1").websocket is new_ws

        new_ws.disconnect()
        with contextlib.suppress(asyncio.CancelledError, asyncio.TimeoutError):
            await asyncio.wait_for(new_task, timeout=5)
        handshake.set()
        await asyncio.gather(*handler._background_tasks)

    @pytest.mark.asyncio
    async def test_session_reader_gets_eof_even_when_its_close_send_is_cancelled(
        self, monkeypatch
    ):
        # Closing a session sends a disconnect over the tunnel, bounded by a
        # timeout. On a dead tunnel that send is cancelled, and the reader
        # must still get its EOF instead of waiting out its read timeout.
        from gpustack.websocket_proxy.connection_manager import ConnectionManager
        from gpustack.websocket_proxy.connection import TunnelConnection

        manager = ConnectionManager(_websocket())
        stuck = asyncio.Event()

        async def never(data):
            await stuck.wait()

        websocket = _websocket()
        websocket.send_bytes = AsyncMock(side_effect=never)
        connection = TunnelConnection(session_id=uuid.uuid4(), websocket=websocket)
        connection.set_connected()
        manager._connections[connection.session_id] = connection

        import gpustack.websocket_proxy.connection_manager as cm_module

        monkeypatch.setattr(cm_module, "SESSION_CLOSE_TIMEOUT", 0.05)
        reader = asyncio.create_task(connection.read(timeout=5))
        await asyncio.sleep(0)
        await asyncio.wait_for(manager.close_all(), timeout=5)
        assert await asyncio.wait_for(reader, timeout=5) == b""

    @pytest.mark.asyncio
    async def test_blocked_sessions_are_closed_concurrently(self, monkeypatch):
        # Each stalled session close costs one timeout, not one each in turn.
        from gpustack.websocket_proxy.connection_manager import ConnectionManager
        from gpustack.websocket_proxy.connection import TunnelConnection
        import gpustack.websocket_proxy.connection_manager as cm_module

        manager = ConnectionManager(_websocket())
        stuck = asyncio.Event()

        async def never(data):
            await stuck.wait()

        for _ in range(4):
            websocket = _websocket()
            websocket.send_bytes = AsyncMock(side_effect=never)
            connection = TunnelConnection(session_id=uuid.uuid4(), websocket=websocket)
            connection.set_connected()
            manager._connections[connection.session_id] = connection

        monkeypatch.setattr(cm_module, "SESSION_CLOSE_TIMEOUT", 0.1)
        started = time.monotonic()
        await asyncio.wait_for(manager.close_all(), timeout=5)
        elapsed = time.monotonic() - started
        # One timeout for all of them, with margin for scheduling.
        assert elapsed < 0.3

    @pytest.mark.asyncio
    async def test_release_during_the_cleanup_still_closes_the_sessions(self):
        # The socket reported a disconnect and its cleanup is waiting for the
        # client's section when a release, holding the section, cancels the
        # receive loop. The cancellation must not cut the cleanup short: the
        # sessions are still closed and the loop is still forgotten.
        handler = _handler()
        client_id = uuid.uuid4()
        websocket = _disconnecting_websocket()
        task = asyncio.create_task(
            handler.handle_client_connection(
                websocket,
                RegisteredClientInfo(client_id=client_id, cidrs=["10.0.10.2/32"]),
            )
        )
        await _wait_for_registration(handler, client_id, websocket)
        manager = handler.connection_managers[client_id]
        manager.close_all = AsyncMock()
        held, let_go = asyncio.Event(), asyncio.Event()

        async def hold_the_section():
            async with handler._client_update_section(client_id):
                held.set()
                await let_go.wait()

        holder = asyncio.create_task(hold_the_section())
        await asyncio.wait_for(held.wait(), timeout=5)
        # Queued on the section first, so it runs before the cleanup does.
        release = asyncio.create_task(handler.force_release(client_id))
        await asyncio.sleep(0.01)
        websocket.disconnect()
        await asyncio.sleep(0.01)
        let_go.set()

        assert await asyncio.wait_for(release, timeout=5) is True
        with contextlib.suppress(asyncio.CancelledError, asyncio.TimeoutError):
            await asyncio.wait_for(task, timeout=5)
        await asyncio.wait_for(holder, timeout=5)

        manager.close_all.assert_awaited_once()
        assert client_id not in handler._client_receive_tasks
        assert client_id not in handler.connection_managers

    @pytest.mark.asyncio
    async def test_disconnect_callback_runs_before_the_session_teardown(self):
        # Clearing the worker's proxy address must not wait for session
        # teardown, which can be slow on a dead tunnel.
        events = []

        async def on_disconnect(server, client):
            events.append("callback")

        handler = _handler(callback_on_disconnect=on_disconnect)
        handler._enqueue_client_update = MagicMock()
        client_id = uuid.uuid4()
        websocket = _disconnecting_websocket()
        task = asyncio.create_task(
            handler.handle_client_connection(
                websocket,
                RegisteredClientInfo(client_id=client_id, cidrs=["10.0.10.3/32"]),
            )
        )
        await _wait_for_registration(handler, client_id, websocket)
        tearing_down, finish_teardown = asyncio.Event(), asyncio.Event()

        async def hang():
            events.append("teardown")
            tearing_down.set()
            await finish_teardown.wait()

        handler.connection_managers[client_id].close_all = AsyncMock(side_effect=hang)
        websocket.disconnect()
        await asyncio.wait_for(tearing_down.wait(), timeout=5)

        assert events == ["callback", "teardown"]

        finish_teardown.set()
        await asyncio.wait_for(task, timeout=5)
