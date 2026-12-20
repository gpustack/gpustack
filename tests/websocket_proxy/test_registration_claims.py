"""Security invariants of the worker-proxy registration plane.

Verified here:
- The production wiring never routes a connection into the server
  federation branch, which admits caller-supplied x-server-* identity.
- A client may not claim the whole address space or sockets outside the
  runtime-path allowlist, on either the direct registration path or the
  peer-broadcast path.
- An authenticated worker may only claim CIDRs covering one of its own
  addresses, and a registration never replaces a route already owned by
  another client.
"""

import asyncio
import contextlib
import logging
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock


import pytest

from gpustack.utils.network import host_cidr
from gpustack.websocket_proxy import message_server
from gpustack.websocket_proxy.message import (
    ClientUpdateInfo,
    ClientUpdateMessage,
    RegisteredClientInfo,
    parse_message,
)
from gpustack.websocket_proxy.message_server import (
    MessageServerHandler,
    websocket_endpoint,
)


def _handler(**kwargs) -> MessageServerHandler:
    return MessageServerHandler(
        listen_address="127.0.0.1",
        listen_port=0,
        proxy_port=0,
        **kwargs,
    )


def _websocket(headers: dict) -> MagicMock:
    websocket = MagicMock()
    websocket.headers = headers
    websocket.scope = {}
    websocket.accept = AsyncMock()
    websocket.close = AsyncMock()
    websocket.app.state = MagicMock(
        message_server_handler=None,
        websocket_authenticator=message_server.NoOpAuthenticator(),
    )
    return websocket


class TestFederationDisabledInProduction:
    """The production endpoint must not admit federation connections."""

    @pytest.mark.asyncio
    async def test_bearer_connection_with_server_headers_is_not_routed_to_federation(
        self,
    ):
        # A worker-style connection that also carries x-server-* headers
        # must be treated as a plain client connection: the federation
        # branch trusts caller-supplied identity and is not part of the
        # product deployment.
        handler = _handler()
        handler._server_info_getter = lambda websocket: None
        handler.handle_server_federation = AsyncMock()

        websocket = _websocket(
            {
                "x-server-id": str(uuid.uuid4()),
                "x-server-listen-address": "10.9.8.7",
                "x-server-proxy-port": "8080",
            }
        )

        await websocket_endpoint(websocket, handler, message_server.NoOpAuthenticator())

        handler.handle_server_federation.assert_not_awaited()
        assert handler.serving_peers == {}
        # No client info either, so the endpoint simply rejects the frame.
        websocket.close.assert_awaited()

    @pytest.mark.asyncio
    async def test_default_wiring_still_routes_server_headers_to_federation(self):
        # Guard the guard: the generic handler keeps federation for the
        # standalone deployment (websocket_proxy.main), so the production
        # fix must live in the app wiring, not in the protocol module.
        handler = _handler()
        server_id = uuid.uuid4()
        handler.handle_server_federation = AsyncMock()

        websocket = _websocket({"x-server-id": str(server_id)})

        await websocket_endpoint(websocket, handler, message_server.NoOpAuthenticator())

        handler.handle_server_federation.assert_awaited_once()


class TestClientClaimValidation:
    """A client's CIDR / unix-socket claims are policy-checked."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "cidrs",
        [
            ["0.0.0.0/0"],
            ["::/0"],
            ["10.0.0.0/7"],
            ["not-a-cidr"],
        ],
    )
    async def test_connection_with_broad_cidr_claim_is_rejected(self, cidrs):
        handler = _handler()
        client_info = RegisteredClientInfo(
            client_id=uuid.uuid4(), cidrs=cidrs, unix_sockets=[]
        )

        await handler.handle_client_connection(_websocket({}), client_info)

        assert handler.client_registry == {}
        assert handler._cidr_registry.find_best_match("10.1.2.3") is None

    @pytest.mark.asyncio
    async def test_connection_with_out_of_allowlist_socket_is_rejected(self):
        handler = _handler()
        client_info = RegisteredClientInfo(
            client_id=uuid.uuid4(),
            cidrs=["10.0.0.5/32"],
            unix_sockets=["/home/user/.docker/run/docker.sock"],
        )

        await handler.handle_client_connection(_websocket({}), client_info)

        assert handler.client_registry == {}

    @pytest.mark.asyncio
    async def test_connection_with_worker_style_claims_is_accepted(self):
        handler = _handler()
        client_id = uuid.uuid4()
        client_info = RegisteredClientInfo(
            client_id=client_id,
            cidrs=["10.0.0.5/32"],
            unix_sockets=["/var/run/docker.sock"],
        )
        websocket = _websocket({})
        # Keep handle_client from looping on a mocked receive.
        websocket.receive = AsyncMock(side_effect=[{"type": "websocket.disconnect"}])

        await handler.handle_client_connection(websocket, client_info)

        # Registration passed the claim checks: the connection was accepted
        # and never closed with a policy violation.
        websocket.accept.assert_awaited_once()
        websocket.close.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_peer_update_with_broad_cidr_claim_is_dropped(self):
        handler = _handler()
        client_id = uuid.uuid4()

        msg = ClientUpdateMessage(
            server_id=uuid.uuid4(),
            updates=[
                ClientUpdateInfo(client_id=client_id, action="add", cidrs=["0.0.0.0/0"])
            ],
        )
        await handler.handle_peer_client_update(msg)

        assert client_id not in handler.client_registry

    @pytest.mark.asyncio
    async def test_peer_update_with_valid_claims_is_applied(self):
        handler = _handler()
        client_id = uuid.uuid4()

        msg = ClientUpdateMessage(
            server_id=uuid.uuid4(),
            updates=[
                ClientUpdateInfo(
                    client_id=client_id, action="add", cidrs=["10.0.0.9/32"]
                )
            ],
        )
        await handler.handle_peer_client_update(msg)

        assert client_id in handler.client_registry


class _WorkerAuthenticator:
    """Authenticator that binds a worker identity to the connection.

    Mirrors what ``BearerTokenAuthenticator`` does in production: the
    authenticated worker is stored on the websocket scope and is the
    identity every claim is validated against. ``ip=None`` models a
    worker that reported no address.
    """

    def __init__(self, ip=None, advertise_address=None):
        self.worker = SimpleNamespace(ip=ip or "", advertise_address=advertise_address)

    async def authenticate(self, websocket) -> bool:
        websocket.scope["worker"] = self.worker
        return True


async def _register_through_endpoint(handler, authenticator, headers) -> MagicMock:
    """Run a client registration through ``websocket_endpoint``."""
    websocket = _websocket(headers)
    websocket.receive = AsyncMock(side_effect=[{"type": "websocket.disconnect"}])
    await websocket_endpoint(websocket, handler, authenticator)
    return websocket


async def _wait_for_registration(handler, client_id: uuid.UUID) -> None:
    for _ in range(100):
        if client_id in handler.client_registry:
            return
        await asyncio.sleep(0.01)
    assert client_id in handler.client_registry


class TestRouteOwnership:
    """A registration may never capture another worker's route."""

    @pytest.mark.asyncio
    async def test_worker_cannot_hijack_another_workers_route(self):
        # Two workers: the victim registers 10.0.0.5/32 and stays
        # connected; the attacker, authenticated as its own worker with
        # its own x-client-id, then claims the victim's exact /32. The
        # registration must be rejected and the victim's IP must keep
        # resolving to the victim's connection manager.
        handler = _handler()
        handler._server_info_getter = lambda websocket: None

        victim_id = uuid.uuid4()
        victim_ws = _websocket(
            {"x-client-id": str(victim_id), "x-cidrs": "10.0.0.5/32"}
        )
        # Block in the receive loop so the victim stays registered.
        victim_ws.receive = AsyncMock(side_effect=asyncio.Event().wait)

        victim_task = asyncio.create_task(
            websocket_endpoint(victim_ws, handler, _WorkerAuthenticator(ip="10.0.0.5"))
        )
        await _wait_for_registration(handler, victim_id)

        attacker_id = uuid.uuid4()
        attacker_ws = await _register_through_endpoint(
            handler,
            _WorkerAuthenticator(ip="10.0.0.9"),
            {"x-client-id": str(attacker_id), "x-cidrs": "10.0.0.5/32"},
        )

        assert attacker_id not in handler.client_registry
        attacker_ws.close.assert_awaited()
        assert (
            handler.get_connection_manager_by_ip_in_cidr("10.0.0.5")
            is handler.connection_managers[victim_id]
        )

        victim_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await victim_task

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("ip", "cidr"),
        [
            ("10.0.0.9", "10.0.0.99/32"),
            ("FD00::10", "fd00::11/128"),
            ("FD00::10", "fd00::10/127"),
            # The IPv4-mapped IPv6 address is a different route.
            ("10.0.0.9", "::ffff:10.0.0.9/128"),
        ],
    )
    async def test_worker_claim_outside_its_addresses_is_rejected(self, ip, cidr):
        handler = _handler()
        handler._server_info_getter = lambda websocket: None

        attacker_id = uuid.uuid4()
        attacker_ws = await _register_through_endpoint(
            handler,
            _WorkerAuthenticator(ip=ip),
            {"x-client-id": str(attacker_id), "x-cidrs": cidr},
        )

        assert handler.client_registry == {}
        attacker_ws.close.assert_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "cidrs",
        [
            ["10.0.0.0/25"],
            ["10.0.0.0/24"],
            ["10.0.0.8/31"],
        ],
    )
    async def test_worker_subnet_claim_is_rejected_in_production_wiring(self, cidrs):
        # Even a subnet that covers the worker's own address is rejected:
        # a more specific claim inside another worker's subnet would win
        # longest-prefix match and steal the overlapped traffic. Subnet
        # claims are only legal in the generic protocol module.
        handler = _handler()
        handler._server_info_getter = lambda websocket: None

        worker_id = uuid.uuid4()
        worker_ws = await _register_through_endpoint(
            handler,
            _WorkerAuthenticator(ip="10.0.0.9"),
            {"x-client-id": str(worker_id), "x-cidrs": ",".join(cidrs)},
        )

        assert handler.client_registry == {}
        worker_ws.close.assert_awaited()

    @pytest.mark.asyncio
    async def test_subnet_claim_stays_legal_in_generic_module(self):
        # The standalone protocol module keeps subnet registration: no
        # authorized addresses are passed, so only the generic policy
        # (prefix length / socket allowlist) applies.
        handler = _handler()
        client_id = uuid.uuid4()
        websocket = _websocket({})
        websocket.receive = AsyncMock(side_effect=[{"type": "websocket.disconnect"}])

        await handler.handle_client_connection(
            websocket,
            RegisteredClientInfo(
                client_id=client_id, cidrs=["10.0.0.0/24"], unix_sockets=[]
            ),
        )

        websocket.accept.assert_awaited_once()
        websocket.close.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "cidrs",
        [
            ["10.0.0.0/8"],
            ["10.0.0.9/32"],
            ["10.0.0.0/25", "10.0.0.9/32"],
        ],
    )
    async def test_addressless_worker_may_not_claim_any_route(self, cidrs):
        # An authenticated worker that reported no address must not fall
        # back to the generic protocol policy (which permits subnets): an
        # empty authorized list rejects every CIDR claim instead.
        handler = _handler()
        handler._server_info_getter = lambda websocket: None

        worker_id = uuid.uuid4()
        worker_ws = await _register_through_endpoint(
            handler,
            _WorkerAuthenticator(ip=None),
            {"x-client-id": str(worker_id), "x-cidrs": ",".join(cidrs)},
        )

        assert handler.client_registry == {}
        worker_ws.close.assert_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "ip", ["10.0.0.9", "fd00::10", "FD00::10", "fd00:0:0:0:0:0:0:10"]
    )
    async def test_worker_own_address_claim_is_accepted(self, ip):
        # The worker claims its address with host_cidr; the claim must be the
        # host route the server authorizes for either address family and for
        # any spelling of an IPv6 address.
        handler = _handler()
        handler._server_info_getter = lambda websocket: None

        worker_id = uuid.uuid4()
        worker_ws = await _register_through_endpoint(
            handler,
            _WorkerAuthenticator(ip=ip),
            {"x-client-id": str(worker_id), "x-cidrs": host_cidr(ip)},
        )

        # The registration passed every claim check: the connection was
        # accepted and never closed with a policy violation. (The mocked
        # receive then disconnects, so the registry cannot be asserted.)
        worker_ws.accept.assert_awaited_once()
        worker_ws.close.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_claim_is_checked_past_an_address_that_is_not_an_ip(self):
        # A worker address that is not an IP, such as a hostname, matches no
        # claim; the claim is still checked against the worker's other
        # addresses, here an expanded spelling of the claimed address.
        handler = _handler()
        handler._server_info_getter = lambda websocket: None

        worker_id = uuid.uuid4()
        worker_ws = await _register_through_endpoint(
            handler,
            _WorkerAuthenticator(
                ip="worker-1.example", advertise_address="fd00:0:0:0:0:0:0:10"
            ),
            {"x-client-id": str(worker_id), "x-cidrs": "fd00::10/128"},
        )

        worker_ws.accept.assert_awaited_once()
        worker_ws.close.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_same_client_may_re_register_its_own_route(self):
        # A worker reconnects (same client_id) while its previous
        # connection is still registered: re-claiming and extending its
        # own routes must stay possible.
        handler = _handler()

        worker_id = uuid.uuid4()
        first_ws = _websocket({})
        first_ws.receive = AsyncMock(side_effect=asyncio.Event().wait)
        first_task = asyncio.create_task(
            handler.handle_client_connection(
                first_ws,
                RegisteredClientInfo(
                    client_id=worker_id, cidrs=["10.0.0.5/32"], unix_sockets=[]
                ),
            )
        )
        await _wait_for_registration(handler, worker_id)

        reconnected_ws = _websocket({})
        reconnected_ws.receive = AsyncMock(side_effect=asyncio.Event().wait)
        reconnected_task = asyncio.create_task(
            handler.handle_client_connection(
                reconnected_ws,
                RegisteredClientInfo(
                    client_id=worker_id,
                    cidrs=["10.0.0.5/32", "10.0.0.7/32"],
                    unix_sockets=[],
                ),
            )
        )
        for _ in range(100):
            if handler._cidr_registry.find_exact("10.0.0.7/32") == worker_id:
                break
            await asyncio.sleep(0.01)

        # The re-claim of its own /32 was not treated as a foreign claim.
        assert handler._cidr_registry.find_exact("10.0.0.5/32") == worker_id
        assert handler._cidr_registry.find_exact("10.0.0.7/32") == worker_id

        for task in (first_task, reconnected_task):
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    @pytest.mark.asyncio
    async def test_peer_update_cannot_replace_another_clients_route(self):
        handler = _handler()

        victim_id = uuid.uuid4()
        attacker_id = uuid.uuid4()
        server_id = uuid.uuid4()

        await handler.handle_peer_client_update(
            ClientUpdateMessage(
                server_id=server_id,
                updates=[
                    ClientUpdateInfo(
                        client_id=victim_id, action="add", cidrs=["10.0.0.5/32"]
                    )
                ],
            )
        )
        await handler.handle_peer_client_update(
            ClientUpdateMessage(
                server_id=server_id,
                updates=[
                    ClientUpdateInfo(
                        client_id=attacker_id, action="add", cidrs=["10.0.0.5/32"]
                    )
                ],
            )
        )

        assert attacker_id not in handler.client_registry
        assert handler._cidr_registry.find_exact("10.0.0.5/32") == victim_id


class TestClientRelease:
    """A released registration must stop reserving its routes."""

    @pytest.mark.asyncio
    async def test_release_frees_claims_for_a_re_registered_worker(self):
        # The reported failure: a deleted worker's half-open tunnel keeps its
        # CIDR reserved, and the next worker that claims the same address is
        # rejected as a foreign claim until the server restarts.
        handler = _handler()

        stale_id = uuid.uuid4()
        stale_ws = _websocket({})
        stale_ws.receive = AsyncMock(side_effect=asyncio.Event().wait)
        stale_task = asyncio.create_task(
            handler.handle_client_connection(
                stale_ws,
                RegisteredClientInfo(
                    client_id=stale_id,
                    cidrs=["192.168.132.151/32"],
                    unix_sockets=[],
                ),
            )
        )
        await _wait_for_registration(handler, stale_id)
        assert handler._cidr_registry.find_exact("192.168.132.151/32") == stale_id

        released = await handler.release_client(stale_id)

        assert released is True
        assert handler._cidr_registry.find_exact("192.168.132.151/32") is None
        assert stale_id not in handler.client_registry
        stale_ws.close.assert_awaited()

        # A different client id claiming the same address (the re-registered
        # worker) must be accepted now that the stale claim is gone.
        new_id = uuid.uuid4()
        new_ws = _websocket({})
        new_ws.receive = AsyncMock(side_effect=[{"type": "websocket.disconnect"}])
        await handler.handle_client_connection(
            new_ws,
            RegisteredClientInfo(
                client_id=new_id,
                cidrs=["192.168.132.151/32"],
                unix_sockets=[],
            ),
        )

        new_ws.accept.assert_awaited_once()
        new_ws.close.assert_not_awaited()

        stale_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await stale_task

    @pytest.mark.asyncio
    async def test_release_of_unknown_client_is_a_no_op(self):
        handler = _handler()

        assert await handler.release_client(uuid.uuid4()) is False
        assert handler.client_registry == {}


def _closable_websocket():
    """A websocket whose receive loop blocks until ``disconnect`` is called."""
    inbox = asyncio.Queue()
    websocket = _websocket({})
    websocket.receive = AsyncMock(side_effect=inbox.get)

    def disconnect():
        inbox.put_nowait({"type": "websocket.disconnect"})

    return websocket, disconnect


async def _drain_peer_updates(handler):
    """Wait until every queued peer-update send of ``handler`` has finished."""
    for _ in range(500):
        pending = list(handler._client_broadcast_chains.values())
        if not pending:
            return
        with contextlib.suppress(Exception):
            await asyncio.gather(*pending)
        await asyncio.sleep(0)
    pytest.fail("peer updates were not drained")


class TestReconnect:
    """A worker that reconnects keeps its route until its current socket closes."""

    async def _connect(self, handler, client_id, websocket):
        task = asyncio.create_task(
            handler.handle_client_connection(
                websocket,
                RegisteredClientInfo(
                    client_id=client_id, cidrs=["10.0.0.5/32"], unix_sockets=[]
                ),
            )
        )
        for _ in range(100):
            manager = handler.connection_managers.get(client_id)
            if manager is not None and manager.websocket is websocket:
                break
            await asyncio.sleep(0.01)
        else:
            pytest.fail(f"client {client_id} did not register {websocket!r}")
        return task

    @pytest.mark.asyncio
    async def test_late_close_of_replaced_socket_keeps_the_new_route(self):
        # The worker reconnects with the same client_id before the server
        # notices its previous socket closed. Closing the previous socket must
        # not release the route, or tell peers to drop it, while the new
        # socket is still open.
        handler = _handler()
        handler._enqueue_client_update = MagicMock()
        worker_id = uuid.uuid4()

        old_ws, close_old = _closable_websocket()
        old_task = await self._connect(handler, worker_id, old_ws)
        new_ws, close_new = _closable_websocket()
        new_task = await self._connect(handler, worker_id, new_ws)
        handler._enqueue_client_update.reset_mock()

        close_old()
        await old_task

        route = handler.get_connection_manager("10.0.0.5")
        assert route is not None and route.websocket is new_ws
        assert worker_id in handler.client_registry
        handler._enqueue_client_update.assert_not_called()

        close_new()
        await new_task

    @pytest.mark.asyncio
    async def test_reconnect_while_old_socket_is_closing_keeps_the_new_route(self):
        # The previous socket has already released the registration and its
        # remove update is still in flight to a slow peer when the worker
        # reconnects. The reconnection registers without waiting on that send
        # (a wedged peer must not stall it), and its add update is chained
        # behind the remove, so peers observe remove then add.
        handler = _handler()
        worker_id = uuid.uuid4()
        delivered = []
        remove_in_flight = asyncio.Event()
        resume_remove = asyncio.Event()

        async def send_to_peers(msg_data):
            action = parse_message(msg_data).updates[0].action
            if action == "remove" and not resume_remove.is_set():
                remove_in_flight.set()
                await resume_remove.wait()
            delivered.append(action)

        handler._send_client_update_to_peers = send_to_peers

        old_ws, close_old = _closable_websocket()
        old_task = await self._connect(handler, worker_id, old_ws)
        close_old()
        await old_task
        await asyncio.wait_for(remove_in_flight.wait(), timeout=5)

        new_ws, close_new = _closable_websocket()
        new_task = await self._connect(handler, worker_id, new_ws)

        # Registered while the remove is still in flight, and nothing has
        # overtaken it.
        route = handler.get_connection_manager("10.0.0.5")
        assert route is not None and route.websocket is new_ws
        assert worker_id in handler.client_registry
        assert delivered == ["add"]

        resume_remove.set()
        await _drain_peer_updates(handler)
        assert delivered == ["add", "remove", "add"]

        close_new()
        await new_task
        await _drain_peer_updates(handler)

    @pytest.mark.asyncio
    async def test_replaced_socket_still_announcing_skips_disconnect_callback(self):
        # The previous socket's add update is still in flight to a slow peer
        # when the worker reconnects and the new socket registers. Closing the
        # previous socket must not run the disconnect callback, which would
        # clear the proxy address of the live connection.
        disconnected = []

        async def on_disconnect(server_info, client_info):
            disconnected.append(client_info.client_id)

        handler = MessageServerHandler(
            listen_address="127.0.0.1",
            listen_port=0,
            proxy_port=0,
            callback_on_disconnect=on_disconnect,
        )
        worker_id = uuid.uuid4()
        add_in_flight = asyncio.Event()
        resume_add = asyncio.Event()

        async def send_to_peers(msg_data):
            # Only the previous socket's first announcement is held back.
            if not add_in_flight.is_set():
                add_in_flight.set()
                await resume_add.wait()

        handler._send_client_update_to_peers = send_to_peers

        old_ws, close_old = _closable_websocket()
        old_task = await self._connect(handler, worker_id, old_ws)
        await asyncio.wait_for(add_in_flight.wait(), timeout=5)

        new_ws, close_new = _closable_websocket()
        new_task = await self._connect(handler, worker_id, new_ws)

        close_old()
        await old_task

        route = handler.get_connection_manager("10.0.0.5")
        assert route is not None and route.websocket is new_ws
        assert disconnected == []

        resume_add.set()
        await _drain_peer_updates(handler)

        close_new()
        await new_task
        await _drain_peer_updates(handler)
        assert disconnected == [worker_id]

    @pytest.mark.asyncio
    async def test_close_of_current_socket_releases_route_and_notifies(self):
        # After a reconnect, closing the socket that owns the registration
        # releases the route, tells peers, and runs the disconnect callback
        # that clears the worker's proxy address.
        disconnected = []

        async def on_disconnect(server_info, client_info):
            disconnected.append(client_info.client_id)

        handler = MessageServerHandler(
            listen_address="127.0.0.1",
            listen_port=0,
            proxy_port=0,
            callback_on_disconnect=on_disconnect,
        )
        handler._enqueue_client_update = MagicMock()
        worker_id = uuid.uuid4()

        old_ws, close_old = _closable_websocket()
        old_task = await self._connect(handler, worker_id, old_ws)
        new_ws, close_new = _closable_websocket()
        new_task = await self._connect(handler, worker_id, new_ws)
        close_old()
        await old_task
        assert disconnected == []

        close_new()
        await new_task

        assert handler.get_connection_manager("10.0.0.5") is None
        assert worker_id not in handler.client_registry
        handler._enqueue_client_update.assert_called_with(
            "remove", worker_id, ["10.0.0.5/32"], []
        )
        assert disconnected == [worker_id]


class TestRegistrationGuard:
    """A client the deployment no longer knows is refused before it claims anything."""

    def _handler(self, guard):
        return _handler(
            server_info_getter=lambda websocket: None, registration_guard=guard
        )

    async def _register(self, handler, websocket=None):
        websocket = websocket or _websocket({})
        websocket.accept = AsyncMock()
        websocket.close = AsyncMock()
        websocket.receive = asyncio.Event().wait
        client_id = uuid.uuid4()
        task = asyncio.create_task(
            handler.handle_client_connection(
                websocket,
                RegisteredClientInfo(client_id=client_id, cidrs=["10.0.0.5/32"]),
            )
        )
        return websocket, client_id, task

    @pytest.mark.asyncio
    async def test_client_refused_by_the_guard_claims_nothing(self):
        # A deleted worker's process reconnects; its row is gone, so it must
        # not take back the address a replacement worker needs.
        handler = self._handler(AsyncMock(return_value=False))

        websocket, client_id, task = await self._register(handler)
        await asyncio.wait_for(task, timeout=5)

        handler._registration_guard.assert_awaited_once()
        assert client_id not in handler.client_registry
        assert handler.get_connection_manager("10.0.0.5") is None
        websocket.close.assert_awaited_once()
        assert websocket.close.await_args.kwargs["code"] == 1008
        assert websocket.close.await_args.kwargs["reason"] == "worker is not registered"

    @pytest.mark.asyncio
    async def test_client_accepted_by_the_guard_registers(self):
        handler = self._handler(AsyncMock(return_value=True))

        websocket, client_id, task = await self._register(handler)
        for _ in range(100):
            if client_id in handler.client_registry:
                break
            await asyncio.sleep(0.01)

        assert client_id in handler.client_registry
        websocket.close.assert_not_awaited()
        task.cancel()

    @pytest.mark.asyncio
    async def test_failing_guard_refuses_the_client(self, caplog):
        # A failing lookup refuses rather than admits: the client reconnects
        # on its own, while a deleted worker admitted during the outage would
        # hold its address for as long as the outage lasts.
        handler = self._handler(AsyncMock(side_effect=RuntimeError("database is down")))

        websocket, client_id, task = await self._register(handler)
        with caplog.at_level(logging.ERROR):
            await asyncio.wait_for(task, timeout=5)

        assert client_id not in handler.client_registry
        websocket.close.assert_awaited_once()
        assert any("Registration check failed" in r.message for r in caplog.records)

    @pytest.mark.asyncio
    async def test_guard_is_consulted_under_the_registration_section(self):
        # The delete path releases under the client's section once the row is
        # gone. A registration that passed the guard is therefore followed by
        # that release, and one that comes after it is refused, instead of
        # the two interleaving around a lookup made outside the section.
        order = []

        async def guard(client_info):
            order.append("guard")
            return True

        handler = self._handler(guard)
        real_section = handler._client_update_section

        @contextlib.asynccontextmanager
        async def recording_section(client_id):
            order.append("section")
            async with real_section(client_id):
                yield

        handler._client_update_section = recording_section
        websocket, client_id, task = await self._register(handler)
        for _ in range(100):
            if client_id in handler.client_registry:
                break
            await asyncio.sleep(0.01)

        assert order[:2] == ["section", "guard"]
        task.cancel()

    @pytest.mark.asyncio
    async def test_endpoint_leaves_the_decision_to_the_registration(self):
        # One lookup per connection: the endpoint no longer checks the guard
        # itself, so the check cannot run outside the section.
        handler = self._handler(AsyncMock(return_value=False))
        handler.handle_client_connection = AsyncMock()
        websocket = _websocket(
            {"x-client-id": str(uuid.uuid4()), "x-cidrs": "10.0.0.5/32"}
        )

        await websocket_endpoint(websocket, handler, message_server.NoOpAuthenticator())

        handler.handle_client_connection.assert_awaited_once()
        handler._registration_guard.assert_not_awaited()


class TestWorkerAddressChange:
    """A worker that changed its IP may claim the address the server stored,
    while the principal it authenticates as is still cached with the old one."""

    OLD_IP, NEW_IP = "192.0.2.4", "192.0.2.5"

    @pytest.fixture
    def worker_rows(self, monkeypatch):
        from gpustack.api import auth
        from gpustack.schemas.workers import Worker
        from gpustack.server.services import UserService

        client_id = uuid.uuid4()
        principal_id = 4242

        def row():
            return Worker(
                id=7,
                name="w",
                cluster_id=1,
                worker_uuid=str(client_id),
                ip=self.OLD_IP,
                ifname="eth0",
                system_principal_id=principal_id,
            )

        stored = row()
        user = SimpleNamespace(id=principal_id, worker=row(), cluster=None)

        @contextlib.asynccontextmanager
        async def session():
            yield MagicMock()

        async def user_from_token(session, token):
            return await UserService(session).get_by_id(principal_id), None

        async def worker_by_field(session, field, value):
            bound = field == "system_principal_id" and value == principal_id
            return stored if bound else None

        user_lookup = AsyncMock(return_value=user)
        monkeypatch.setattr(auth, "async_session", session)
        monkeypatch.setattr(auth, "get_user_from_api_token", user_from_token)
        monkeypatch.setattr(auth.User, "one_by_id", user_lookup)
        monkeypatch.setattr(Worker, "one_by_field", worker_by_field)
        monkeypatch.setattr(Worker, "batch_update", AsyncMock(return_value=1))
        return SimpleNamespace(
            client_id=client_id,
            principal_id=principal_id,
            stored=stored,
            user_lookup=user_lookup,
        )

    async def _connect(self, handler, rows, ip):
        from gpustack.api.auth import BearerTokenAuthenticator

        return await _register_through_endpoint(
            handler,
            BearerTokenAuthenticator(),
            {
                "authorization": "Bearer worker-token",
                "x-client-id": str(rows.client_id),
                "x-cidrs": f"{ip}/32",
            },
        )

    @pytest.mark.asyncio
    async def test_reconnect_claims_the_stored_address_before_cache_expiry(
        self, worker_rows
    ):
        from gpustack.server.cache import delete_cache_by_key
        from gpustack.server.services import UserService, WorkerService

        handler = _handler()
        handler._server_info_getter = lambda websocket: None
        try:
            # The first connection caches the principal with the old address.
            connected = await self._connect(handler, worker_rows, self.OLD_IP)
            connected.close.assert_not_awaited()

            # The buffered status flush stores the new address.
            worker_rows.stored.ip = self.NEW_IP
            await WorkerService(MagicMock()).batch_update([worker_rows.stored])
            cached = await UserService(MagicMock()).get_by_id(worker_rows.principal_id)
            assert cached.worker.ip == self.OLD_IP

            accepted = await self._connect(handler, worker_rows, self.NEW_IP)
            rejected = await self._connect(handler, worker_rows, self.OLD_IP)
        finally:
            await delete_cache_by_key(
                UserService.get_by_id,
                worker_rows.principal_id,
                sync_coordinator=False,
            )

        accepted.accept.assert_awaited_once()
        accepted.close.assert_not_awaited()
        rejected.close.assert_awaited_once()
        assert rejected.close.await_args.kwargs["code"] == 1008
        # Every connection authenticated against the cached principal.
        worker_rows.user_lookup.assert_awaited_once()
