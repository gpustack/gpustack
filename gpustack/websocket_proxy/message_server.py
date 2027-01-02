#!/usr/bin/env python3
"""
Message Server - Handles WebSocket connections and message protocol
"""

import uuid
import asyncio
import contextlib
import ipaddress
import logging
import time
from typing import Optional, Dict, List, Set, Tuple, Callable, Coroutine, Any, TypeAlias
from contextlib import asynccontextmanager

from .patricia_trie import CIDRRegistry
from cachetools import TTLCache
from fastapi import WebSocket, Depends, APIRouter
from websockets.asyncio.client import connect as ws_connect
from .connection_manager import (
    BaseConnectionManager,
    ConnectionManager,
    RemoteConnectionManager,
)
from .message import (
    SessionBaseMessage,
    HeartbeatMessage,
    ClientUpdateMessage,
    ClientUpdateInfo,
    RegisteredClientInfo,
    ServerInfo,
    ServerPeer,
    parse_message,
    pack_message,
)
from .authenticator import Authenticator, NoOpAuthenticator
from .constants import default_connect_path

logger = logging.getLogger(__name__)


VERSION = "0.1.0"


# ==================== Type Aliases ====================

ServerInfoGetter: TypeAlias = Callable[[WebSocket], Optional['ServerInfo']]
PeerEndpoint: TypeAlias = Tuple[str, int]
RegisteredClientInfoGetter: TypeAlias = Callable[
    [WebSocket], Optional['RegisteredClientInfo']
]
# Decides whether a client may register at all, before any claim is looked at.
RegistrationGuard: TypeAlias = Callable[
    ['RegisteredClientInfo'], Coroutine[Any, Any, bool]
]
WSCallback: TypeAlias = Callable[
    [Optional['ServerInfo'], Optional['RegisteredClientInfo']],
    Coroutine[Any, Any, None],
]


# ==================== Helper Functions ====================


def _peer_proxy_host(host: str) -> Optional[str]:
    """Match equivalent peer hosts without resolving names or folding zone IDs."""
    bracketed = host.startswith("[") and host.endswith("]")
    if bracketed:
        host = host[1:-1]
    if not host or "[" in host or "]" in host:
        return None
    if not bracketed and ":" not in host:
        return host.lower() if host.isascii() else host
    try:
        return str(ipaddress.IPv6Address(host))
    except ValueError:
        return None


def default_server_info_getter(websocket: WebSocket) -> Optional['ServerInfo']:
    """Extract server info from headers if this is a server connection"""
    return ServerInfo.from_headers(websocket.headers)


def default_client_info_getter(
    websocket: WebSocket,
) -> Optional['RegisteredClientInfo']:
    """Extract client info from headers if this is a client connection"""
    return RegisteredClientInfo.from_headers(websocket.headers)


# ==================== Registration Claim Validation ====================

# A worker registers the CIDRs and unix-socket paths it serves so the proxy
# can route traffic to it. Neither claim may be trusted verbatim: a client
# claiming the whole address space (0.0.0.0/0, ::/0) or another worker's
# socket path would receive traffic meant for someone else. Workers
# register their own address (/32, /128) or at most the subnet they serve,
# so anything shorter than a /8 is not a legitimate claim.
MIN_CIDR_PREFIXLEN = 8

# Runtime paths a client may proxy unix sockets from. Kept to well-known
# locations so one client cannot claim another's socket by path.
UNIX_SOCKET_PREFIXES = ("/var/run/", "/run/", "/tmp/")

# A client that has sent at least one heartbeat is expected to keep the
# signal flowing; a websocket silent for this long is a half-open tunnel and
# is reaped. Clients on older versions never heartbeat and are never reaped.
DEFAULT_CLIENT_READ_TIMEOUT = 45.0

# Bound on the close handshake when the server closes a tunnel websocket
# itself (a reap or a release). A half-open socket never completes the
# handshake, so no caller may wait on it for longer than this.
CLOSE_HANDSHAKE_TIMEOUT = 10.0

# Bound on delivering one client update to one peer. A peer whose write buffer
# stays full this long is treated as wedged, so it cannot stall the updates
# queued behind it for the same client on every other peer.
PEER_SEND_TIMEOUT = 30.0


def _valid_cidr_claim(cidr: str) -> bool:
    try:
        network = ipaddress.ip_network(cidr, strict=False)
    except ValueError:
        return False
    return network.prefixlen >= MIN_CIDR_PREFIXLEN


def _valid_socket_claim(path: str) -> bool:
    return path.startswith(UNIX_SOCKET_PREFIXES)


def _authorized_host_route(cidr: str, authorized_addresses: List[str]) -> bool:
    """Whether ``cidr`` is the host route of one of the client's authorized addresses.

    Workers only ever register their own address as a /32 (or /128).
    Restricting authorized claims to exactly that keeps one worker from
    registering a subnet that overlaps another worker's routes — under
    longest-prefix match the more specific claim would then receive the
    overlapped traffic. Subnet claims stay legal in the generic protocol
    module (no authorized addresses); only the production wiring passes
    them in.

    Addresses are compared as parsed IPs, so any spelling of the worker's
    address (``FD00::10``, ``fd00:0:0:0:0:0:0:10``) matches its host route.
    An authorized entry that is not an IP address, such as a hostname
    advertise address, matches nothing.
    """
    try:
        network = ipaddress.ip_network(cidr, strict=False)
    except ValueError:
        return False
    if network.prefixlen != network.max_prefixlen:
        return False
    for address in authorized_addresses:
        try:
            if ipaddress.ip_address(address) == network.network_address:
                return True
        except ValueError:
            continue
    return False


def _invalid_client_claims(client_info: 'RegisteredClientInfo') -> List[str]:
    """Return the claims in ``client_info`` a client is not allowed to make."""
    invalid = [c for c in client_info.cidrs if not _valid_cidr_claim(c)]
    invalid += [s for s in client_info.unix_sockets if not _valid_socket_claim(s)]
    return invalid


# ==================== Dataclasses ====================


class MessageServerHandler:
    """Handle the message protocol and CONNECT proxy.

    Set peer_proxy_tokens only on a protected network. Peer CONNECT uses
    plain TCP. When configured, only the listed (host, proxy port) pairs
    may receive traffic, each with its own bearer token.
    """

    _server_info: ServerInfo

    def __init__(
        self,
        listen_address: str,
        listen_port: int,
        proxy_port: int,
        server_id: Optional[uuid.UUID] = None,
        client_info_getter: RegisteredClientInfoGetter = default_client_info_getter,
        server_info_getter: ServerInfoGetter = default_server_info_getter,
        authenticator: Authenticator = None,
        callback_on_connect: Optional[WSCallback] = None,
        callback_on_disconnect: Optional[WSCallback] = None,
        client_read_timeout: float = DEFAULT_CLIENT_READ_TIMEOUT,
        registration_guard: Optional[RegistrationGuard] = None,
        peer_proxy_tokens: Optional[Dict[PeerEndpoint, str]] = None,
    ):
        self._server_info = ServerInfo(
            server_id=server_id or uuid.uuid4(),
            listen_address=listen_address,
            listen_port=listen_port,
            proxy_port=proxy_port,
        )
        self._callback_on_connect = callback_on_connect
        self._callback_on_disconnect = callback_on_disconnect
        self._registration_guard = registration_guard
        self._peer_proxies: Optional[Dict[PeerEndpoint, RemoteConnectionManager]] = None
        if peer_proxy_tokens is not None:
            self._peer_proxies = {}
            self._peer_proxy_warnings = TTLCache(maxsize=128, ttl=60)
            for (host, port), token in peer_proxy_tokens.items():
                if not token:
                    raise ValueError("Missing peer proxy token")
                normalized = _peer_proxy_host(host)
                if normalized is None:
                    raise ValueError("Invalid peer proxy host")
                endpoint = (normalized, port)
                if endpoint in self._peer_proxies:
                    raise ValueError("Duplicate peer proxy endpoint")
                self._peer_proxies[endpoint] = RemoteConnectionManager(
                    *endpoint, proxy_token=token
                )

        # Info extractors - can be overridden for customization
        self._client_info_getter = client_info_getter
        self._server_info_getter = server_info_getter
        self._authenticator = authenticator or NoOpAuthenticator()

        # Client management
        self.client_registry: Dict[uuid.UUID, RegisteredClientInfo] = (
            {}
        )  # client_id -> client_info
        self.connection_managers: Dict[uuid.UUID, ConnectionManager] = {}
        self._cidr_registry = CIDRRegistry()

        # Generation tracking for disconnect callbacks
        self._client_generations: Dict[uuid.UUID, int] = {}  # client_id -> generation
        self._generation_lock = asyncio.Lock()
        self._client_read_timeout = client_read_timeout

        # Serializes a client's registration/release together with the peer
        # broadcast that announces it, so a reconnecting websocket cannot
        # interleave its "add" with the previous websocket's "remove" in
        # flight and leave peers with a stale (missing) route. Entries are
        # reference-counted and dropped once the last user leaves, so worker
        # churn does not accumulate locks forever.
        self._client_update_locks: Dict[uuid.UUID, list] = {}
        self._update_locks_guard = asyncio.Lock()

        # Serializes CIDR ownership checks against claim writes across ALL
        # clients. The per-client sections cannot do this: two different
        # clients claiming the same CIDR race through their own locks, and
        # the later write would silently steal the other's route.
        self._cidr_claims_lock = asyncio.Lock()

        # Per-client chain of queued peer-update sends. Sends never run under
        # the per-client section lock (a wedged peer's full write buffer
        # would then stall registration/release); chaining keeps each
        # client's updates ordered as produced.
        self._client_broadcast_chains: Dict[uuid.UUID, asyncio.Task] = {}

        # Receive loop task of each locally owned tunnel, client_id -> task.
        self._client_receive_tasks: Dict[uuid.UUID, asyncio.Task] = {}

        # Fire-and-forget work started by the handler, kept alive until done.
        self._background_tasks: Set[asyncio.Task] = set()

        # Server federation
        self.peers: Dict[uuid.UUID, ServerPeer] = {}  # Outgoing: servers I connected to
        self.serving_peers: Dict[uuid.UUID, ServerPeer] = (
            {}
        )  # Incoming: servers that connected to me
        self.peer_tasks: Dict[uuid.UUID, asyncio.Task] = {}  # server_id -> task
        # The task serving each incoming peer connection, server_id -> task.
        # Incoming peers have no task of their own: their handler runs in the
        # websocket endpoint's task, which is what is recorded here.
        self._serving_peer_tasks: Dict[uuid.UUID, asyncio.Task] = {}

    @asynccontextmanager
    async def _client_update_section(self, client_id: uuid.UUID):
        """Run a critical section serialized against every other
        registration/release/peer-update for this client.

        The keyed lock is dropped once the last user (including waiters)
        leaves, so a long-lived server does not accumulate one lock per
        client id it has ever served.
        """
        async with self._update_locks_guard:
            entry = self._client_update_locks.get(client_id)
            if entry is None:
                entry = [asyncio.Lock(), 0]
                self._client_update_locks[client_id] = entry
            entry[1] += 1
            lock = entry[0]
        try:
            async with lock:
                yield
        finally:
            async with self._update_locks_guard:
                entry[1] -= 1
                if entry[1] == 0 and self._client_update_locks.get(client_id) is entry:
                    del self._client_update_locks[client_id]

    async def _get_next_generation(self, client_id: uuid.UUID) -> int:
        """Get the next generation number for a client (thread-safe)."""
        async with self._generation_lock:
            gen = self._client_generations.get(client_id, 0) + 1
            self._client_generations[client_id] = gen
            return gen

    async def _safe_callback(
        self,
        callback: WSCallback,
        server_info: Optional[ServerInfo],
        client_info: Optional[RegisteredClientInfo],
    ) -> None:
        """Execute callback with error handling, does not raise exceptions."""
        try:
            await callback(server_info, client_info)
        except Exception as e:
            logger.error(f"[Server] callback_on_connect error: {e}", exc_info=True)

    async def _safe_disconnect_callback(
        self,
        callback: WSCallback,
        client_info: Optional[RegisteredClientInfo],
        generation: int,
    ) -> None:
        """Execute disconnect callback with error handling and stale callback filtering."""
        if client_info is None:
            return
        async with self._generation_lock:
            current_gen = self._client_generations.get(client_info.client_id, 0)
            if generation < current_gen:
                logger.debug(
                    f"[Server] Stale disconnect callback ignored: "
                    f"client={client_info.client_id}, callback_gen={generation}, "
                    f"current_gen={current_gen}"
                )
                return
        try:
            await callback(None, client_info)
        except Exception as e:
            logger.error(f"[Server] callback_on_disconnect error: {e}", exc_info=True)

    def _find_peer_by_server_id(self, server_id: uuid.UUID) -> Optional[ServerPeer]:
        """Find a peer by server_id, checking both outgoing and incoming peers"""
        peer = self.peers.get(server_id)
        if peer:
            return peer
        return self.serving_peers.get(server_id)

    def _warn_peer_proxy_rejection(self, server_id: uuid.UUID, reason: str) -> None:
        # Route lookups happen on every request. Never log the advertised address.
        key = (server_id, reason)
        if key not in self._peer_proxy_warnings:
            self._peer_proxy_warnings[key] = True
            logger.warning(
                "[Server] Rejected proxy route to peer %s: %s", server_id, reason
            )

    def resolve_connection_manager_by_ip_in_cidr(
        self, target_ip: str
    ) -> Tuple[Optional[uuid.UUID], Optional[BaseConnectionManager]]:
        """Find the owning client_id and ConnectionManager by matching IP against registered CIDRs.

        Returns the matched ``(client_id, ConnectionManager)`` for local clients
        or ``(client_id, RemoteConnectionManager)`` for peer clients.
        """
        client_id = self._cidr_registry.find_best_match(target_ip)
        if not client_id:
            return None, None

        client_info = self.client_registry.get(client_id)
        if not client_info:
            return None, None

        # Check if this is a local client (registered on this server)
        if client_info.server_id == self._server_info.server_id:
            manager = self.connection_managers.get(client_id)
            return (client_id, manager) if manager is not None else (None, None)

        # Peer client - find the peer and return RemoteConnectionManager
        peer = self._find_peer_by_server_id(client_info.server_id)
        if not peer or not peer.listen_address or not peer.proxy_port:
            return None, None

        # The handshake advertises the address and port. A peer ID alone
        # must never authorize sending a credential to that destination.
        if self._peer_proxies is not None:
            host = _peer_proxy_host(peer.listen_address)
            if host is None:
                self._warn_peer_proxy_rejection(
                    peer.server_id, "invalid peer proxy host"
                )
                return None, None
            proxy = self._peer_proxies.get((host, peer.proxy_port))
            if proxy is None:
                self._warn_peer_proxy_rejection(
                    peer.server_id, "endpoint not listed in peer_proxy_tokens"
                )
                return None, None
            return client_id, proxy
        return client_id, RemoteConnectionManager(peer.listen_address, peer.proxy_port)

    def get_connection_manager_by_ip_in_cidr(
        self, target_ip: str
    ) -> Optional[BaseConnectionManager]:
        """Find a ConnectionManager by matching IP against registered CIDRs using Patricia Trie.

        Returns local ConnectionManager for local clients, or RemoteConnectionManager
        for peer clients.
        """
        return self.resolve_connection_manager_by_ip_in_cidr(target_ip)[1]

    def resolve_connection_manager(
        self, target_ip: str
    ) -> Tuple[Optional[uuid.UUID], Optional[BaseConnectionManager]]:
        """Get owning client_id and connection manager for target IP (local or remote)."""
        return self.resolve_connection_manager_by_ip_in_cidr(target_ip)

    def get_connection_manager(self, target_ip: str) -> Optional[BaseConnectionManager]:
        """Get connection manager for target IP (local or remote)."""
        return self.get_connection_manager_by_ip_in_cidr(target_ip)

    async def add_peer(self, address: str, port: int) -> Optional[uuid.UUID]:
        """Add a peer server and connect to it. Returns the peer_id when connected."""
        # Create a future that will be resolved when the peer connects
        future = asyncio.Future()

        asyncio.create_task(self.connect_to_peer(address, port, future))

        # Wait for the peer to connect (with timeout)
        try:
            peer_id = await asyncio.wait_for(future, timeout=10.0)
            return peer_id
        except asyncio.TimeoutError:
            logger.debug(
                f"[Server] Timeout waiting for peer to connect: {address}:{port}"
            )
            return None

    async def remove_peer(self, peer_id: uuid.UUID):
        """Remove a peer server by UUID"""
        logger.debug(f"[Server] Attempting to remove peer by UUID: {peer_id}")
        return await self._remove_peer_impl(peer_id)

    async def remove_peer_by_address(self, address: str):
        """Remove a peer server by address (host:port)"""
        logger.debug(f"[Server] Attempting to remove peer by address: {address}")
        target_peer_id = self._get_peer_id_by_address(address)
        if not target_peer_id:
            return False
        return await self._remove_peer_impl(target_peer_id)

    def _get_peer_id_by_address(self, address: str) -> Optional[uuid.UUID]:
        """Helper to find peer_id by address (host:port)"""
        for peer_id, peer in self.peers.items():
            peer_addr = f"{peer.listen_address}:{peer.listen_port}"
            if peer_addr == address:
                return peer_id
        for peer_id, peer in self.serving_peers.items():
            peer_addr = f"{peer.listen_address}:{peer.listen_port}"
            if peer_addr == address:
                return peer_id
        logger.debug(f"[Server] No peer found with address: {address}")
        return None

    async def _remove_peer_impl(self, peer_id: uuid.UUID) -> bool:
        """Internal implementation for removing a peer (checks both peers and serving_peers)"""
        # Check outgoing peers first
        peer = self.peers.pop(peer_id, None)
        if not peer:
            # Check incoming serving_peers
            peer = self.serving_peers.pop(peer_id, None)

        if peer:
            logger.debug(f"[Server] Found peer to remove: {peer.server_id}")
            if peer.websocket:
                await peer.websocket.close()
                logger.debug(f"[Server] Closed websocket for peer: {peer_id}")
        else:
            logger.debug(f"[Server] Peer not found: {peer_id}")
            return False

        task = self.peer_tasks.pop(peer_id, None)
        if task:
            task.cancel()
            logger.debug(f"[Server] Cancelled task for peer: {peer_id}")

        logger.debug(f"[Server] Removed peer: {peer_id}")
        return True

    async def connect_to_peer(self, host: str, port: int, future: asyncio.Future):
        """Connect to a peer server"""
        peer_key = f"{host}:{port}"
        try:
            ws_uri = f"ws://{host}:{port}{default_connect_path}"
            logger.debug(f"[Server] Connecting to peer: {ws_uri}")

            # Connect with server info in headers (header-based registration)
            headers = self._server_info.to_headers()
            self._authenticator.inject_headers(headers)
            websocket = await ws_connect(ws_uri, additional_headers=headers)

            # websockets handshake responses can carry duplicate `Date` headers;
            # `dict(Headers)` uses the mapping protocol and raises
            # MultipleValuesError on any repeated key. ServerInfo.from_headers
            # accepts any object with a `.get(key)` method, so pass the raw
            # Headers through.
            peer_info = ServerInfo.from_headers(websocket.response.headers)
            if not peer_info:
                logger.debug("[Server] Peer did not provide valid registration headers")
                await websocket.close()
                if not future.done():
                    future.set_result(None)
                return

            peer_server_id = peer_info.server_id
            peer = ServerPeer(
                server_id=peer_info.server_id,
                listen_address=peer_info.listen_address,
                listen_port=peer_info.listen_port,
                proxy_port=peer_info.proxy_port,
                websocket=websocket,
                connected=True,
            )
            self.peers[peer_server_id] = peer
            logger.debug(f"[Server] Registered with peer: {peer_server_id}")

            # Resolve the future to notify add_peer that connection is complete
            if not future.done():
                future.set_result(peer_server_id)

            # Start handling messages from peer
            task = asyncio.create_task(self.handle_peer(websocket, peer_server_id))
            self.peer_tasks[peer_server_id] = task

        except Exception as e:
            # Connection failed - peer may not be running or rejected connection
            logger.debug(f"[Server] Failed to connect to peer {peer_key}: {e}")
            if not future.done():
                future.set_exception(e)

    async def handle_peer(self, websocket, peer_server_id: uuid.UUID):
        """Handle messages from a peer server"""
        try:
            # Check if this is a Starlette WebSocket or websockets WebSocket
            if hasattr(websocket, 'receive'):
                # Starlette WebSocket
                while True:
                    message = await websocket.receive()
                    if message.get("type") == "websocket.disconnect":
                        break
                    raw_data = message.get("bytes") or message.get("text", "").encode()
                    msg = parse_message(raw_data)
                    logger.trace(f"[Server] Received from peer: {msg.get_type()}")

                    if isinstance(msg, ClientUpdateMessage):
                        await self.handle_peer_client_update(
                            msg, websocket, sender_id=peer_server_id
                        )
            else:
                # websockets library WebSocket
                while True:
                    raw_data = await websocket.recv()
                    msg = parse_message(raw_data)
                    logger.trace(f"[Server] Received from peer: {msg.get_type()}")

                    if isinstance(msg, ClientUpdateMessage):
                        await self.handle_peer_client_update(
                            msg, websocket, sender_id=peer_server_id
                        )

        except Exception as e:
            logger.debug(f"[Server] Peer connection error: {e}")
        finally:
            # Drop only what still belongs to this connection. A peer that
            # reconnected under the same server id has replaced these
            # entries, and its connection and its clients must survive the
            # disconnect of the socket it replaced.
            for peers in (self.peers, self.serving_peers):
                peer = peers.get(peer_server_id)
                if peer is not None and peer.websocket is websocket:
                    del peers[peer_server_id]
            if self.peer_tasks.get(peer_server_id) is asyncio.current_task():
                del self.peer_tasks[peer_server_id]
            if self._serving_peer_tasks.get(peer_server_id) is asyncio.current_task():
                del self._serving_peer_tasks[peer_server_id]

            # Clean up clients registered through this peer. Skipped when the
            # peer has reconnected: its current entry is still registered.
            await self._remove_clients_from_peer(peer_server_id, websocket)

            logger.debug(f"[Server] Peer disconnected: {peer_server_id}")

    def _cidr_claim_owners(
        self, client_id: uuid.UUID, cidrs: List[str]
    ) -> List[Tuple[str, uuid.UUID]]:
        """Return ``(cidr, owner)`` pairs for claims owned by another client.

        ``CIDRRegistry.insert`` overwrites an existing mapping, so accepting
        such a claim would silently redirect the owning client's tunneled
        traffic to the caller.
        """
        owned = []
        for cidr in cidrs:
            owner = self._cidr_registry.find_exact(cidr)
            if owner is not None and owner != client_id:
                owned.append((cidr, owner))
        return owned

    async def release_client(
        self, client_id: uuid.UUID, only_if_websocket: Optional[WebSocket] = None
    ) -> bool:
        """Drop a client's registration and route claims without waiting for its socket.

        ``handle_client`` releases these in its ``finally`` block, which only
        runs once the websocket reports a disconnect. A tunnel that is
        half-open — NAT keepalives never reach the server, or the socket was
        never detected as closed — keeps its claims reserved indefinitely, and
        the claim-owner check then rejects the next worker that claims the
        same CIDR. Callers use this when the client is known to be gone for
        another reason (its worker row was deleted) so the claims are freed
        immediately instead of after an unbounded wait.

        When ``only_if_websocket`` is given, the release is skipped (under the
        same lock) unless the registration still belongs to that websocket, so
        a caller's earlier ownership check cannot be invalidated by a
        reconnect registering in between.

        Returns whether anything was registered for ``client_id``.
        """
        # Shielded: the release is one transaction. A caller cancelled at the
        # generation bump would otherwise stop between dropping the
        # registration and closing the socket, leaving the websocket running
        # under a stale generation, so its disconnect callback could still
        # write state for a deleted worker.
        return await asyncio.shield(self._release(client_id, only_if_websocket))

    async def _release(
        self, client_id: uuid.UUID, only_if_websocket: Optional[WebSocket]
    ) -> bool:
        async with self._client_update_section(client_id):
            released, websocket = await self._release_in_section(
                client_id, only_if_websocket
            )
        # Close outside the section: a hung close handshake on a half-open
        # socket must not stall the registrations, releases, and peer updates
        # serialized on this client.
        if websocket is not None:
            await self._close_released_socket(client_id, websocket)
        return released

    @staticmethod
    def _end_receive_loop(receive_task: Optional[asyncio.Task]) -> None:
        """End a tunnel's receive loop once its socket was closed.

        ``close()`` only hands the close event to the ASGI server. Whether
        ``receive()`` then returns a disconnect is up to the server's own
        close handshake, which a half-open socket never completes, so the
        loop is ended here and its ``finally`` does the cleanup. A loop
        releasing its own registration in that ``finally`` is left alone.
        """
        if receive_task is not None and receive_task is not asyncio.current_task():
            receive_task.cancel()

    async def _release_in_section(
        self, client_id: uuid.UUID, only_if_websocket: Optional[WebSocket] = None
    ) -> Tuple[bool, Optional[WebSocket]]:
        """Drop ``client_id``'s local registration; the caller holds its section.

        Returns whether anything was registered, and the websocket of the
        tunnel this server owned (to close once the section is released).
        Its receive loop is ended before returning.

        When ``only_if_websocket`` is given, nothing is dropped unless the
        registration still belongs to that websocket, so a caller's earlier
        ownership check cannot be invalidated by a reconnect registering in
        between.
        """
        connection_manager = self.connection_managers.get(client_id)
        if only_if_websocket is not None and (
            connection_manager is None
            or connection_manager.websocket is not only_if_websocket
        ):
            return False, None
        client_info = self.client_registry.pop(client_id, None)
        connection_manager = self.connection_managers.pop(client_id, None)
        if client_info is None and connection_manager is None:
            return False, None

        self._cidr_registry.remove_client(client_id)
        receive_task = (
            self._client_receive_tasks.pop(client_id, None)
            if connection_manager is not None
            else None
        )
        # End the receive loop before the first await. Until it ends, the old
        # loop is still running under this client id, and a reconnect that
        # registers meanwhile would have frames from the released socket
        # dispatched through its connection manager.
        self._end_receive_loop(receive_task)
        if connection_manager is not None:
            # Only the server holding the tunnel announces the removal. A
            # mirrored entry dropped here was already announced by its owner;
            # re-announcing it would echo a "remove" through the whole
            # federation for a route the owner may have since re-registered.
            cidr_list = client_info.cidrs if client_info else []
            socket_list = client_info.unix_sockets if client_info else []
            # Enqueue before the next await: a task cancelled at the
            # generation bump must not leave peers holding a stale mirrored
            # entry for an already-released client.
            self._enqueue_client_update("remove", client_id, cidr_list, socket_list)
        logger.debug(f"[Server] Released client: {client_id}")

        # Advance the generation so the socket's own disconnect path treats
        # its callback as stale: the client is gone on purpose, and writing
        # its state back to the database would resurrect a deleted worker.
        await self._get_next_generation(client_id)
        websocket = connection_manager.websocket if connection_manager else None
        return True, websocket

    def _close_socket_in_background(self, client_id: uuid.UUID, websocket) -> None:
        """Close a released tunnel's socket without making the caller wait for it."""
        task = asyncio.create_task(self._close_released_socket(client_id, websocket))
        # Kept until it finishes: nothing else holds a reference to it.
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    async def _close_released_socket(self, client_id: uuid.UUID, websocket) -> None:
        """Close a released tunnel's websocket without waiting on it.

        A half-open socket never completes the close handshake, and the
        callers (the worker delete route, the peer receive loop) must not
        wait on it. The registration is already released, so a socket left
        open here only lingers until its receive loop notices.
        """
        try:
            await asyncio.wait_for(websocket.close(), timeout=CLOSE_HANDSHAKE_TIMEOUT)
        except asyncio.CancelledError:
            raise
        except asyncio.TimeoutError:
            logger.warning(
                f"[Server] Closing released tunnel for client {client_id} did not "
                f"complete within {CLOSE_HANDSHAKE_TIMEOUT:.0f}s; leaving it to "
                "its receive loop"
            )
        except Exception as e:
            logger.debug(f"[Server] Error closing released client {client_id}: {e}")

    async def force_release(self, client_id: uuid.UUID) -> bool:
        """Release a client's tunnel on whatever server replica holds it.

        ``release_client`` only frees state this process knows about. A
        delete request may land on a replica that is not the tunnel's owner,
        in which case the local release (at most a mirrored registry entry)
        must be followed by a ``force_remove`` update so the owning server
        releases and closes the socket; an ordinary ``remove`` would leave
        the owner's live websocket and generation untouched.

        The ownership decision, the local release, and the ``force_remove``
        enqueue run in one per-client section, so a worker reconnecting
        around the release cannot slip in between them. ``force_remove`` is
        sent even when this replica held a tunnel: the worker may already
        have reconnected to another replica, and only that replica holds the
        live socket. The worker's retry loop re-registers afterwards.

        ``force_remove`` requires every server replica to run this version:
        an older peer decodes it as ``remove`` and only drops its mirror,
        leaving the owning replica's live tunnel untouched. A peer running
        without an authenticator is not trusted with it and ignores it.
        """
        # Shielded for the same reason as ``release_client``: a cancelled
        # caller must not leave the release half done, nor skip the
        # ``force_remove`` that tells the other replicas.
        return await asyncio.shield(self._force_release(client_id))

    async def _force_release(self, client_id: uuid.UUID) -> bool:
        async with self._client_update_section(client_id):
            released, websocket = await self._release_in_section(client_id)
            self._enqueue_client_update("force_remove", client_id, [], [])
        if websocket is not None:
            await self._close_released_socket(client_id, websocket)
        return released

    def _peer_connection_is_current(
        self, server_id: uuid.UUID, websocket, missing_is_current: bool = False
    ) -> bool:
        """Whether ``websocket`` is still a connection of peer ``server_id``.

        A peer that reconnects keeps its server id, so an update still queued
        on its previous websocket is indistinguishable from one sent by the
        new connection. Delivered late, such an update would overwrite the
        routes the replacement announced, or remove them.

        Both peer maps are consulted: two servers may be connected in both
        directions, and an update legitimately arrives on either socket. With
        no connection registered at all, the answer is
        ``missing_is_current``: an inbound update on an unregistered socket is
        stale, while a disconnect cleanup runs after its own entry is gone.
        """
        if websocket is None:
            return True
        entries = [
            peers[server_id]
            for peers in (self.peers, self.serving_peers)
            if server_id in peers
        ]
        if not entries:
            return missing_is_current
        return any(entry.websocket is websocket for entry in entries)

    async def handle_peer_client_update(
        self, msg: ClientUpdateMessage, websocket=None, sender_id=None
    ):
        """Handle client update from peer

        ``websocket`` is the connection the update arrived on; an update from
        a connection the peer has since replaced is dropped. ``sender_id`` is
        the server id that connection is registered under: a peer speaks only
        for itself, since updates are never relayed, so an update naming
        another server id is dropped whatever its action.
        """
        if sender_id is not None and msg.server_id != sender_id:
            logger.warning(
                f"[Server] Ignoring client update claiming to be from server "
                f"{msg.server_id} on the connection of peer {sender_id}"
            )
            return
        for update in msg.updates:
            # Route updates are state: a late one from a replaced connection
            # may be older than what the replacement announced, and is
            # dropped. force_remove is a command keyed by the client id; its
            # validity does not depend on which connection carried it, and
            # the replacement's snapshot does not replay it, so dropping it
            # would lose the release. A late one tears down a tunnel that a
            # deleted worker re-registered, which is intended.
            if (
                update.action != "force_remove"
                and not self._peer_connection_is_current(msg.server_id, websocket)
            ):
                logger.debug(
                    f"[Server] Ignoring {update.action} for client "
                    f"{update.client_id} from a replaced connection of peer "
                    f"{msg.server_id}"
                )
                continue
            if update.action == "add":
                client_info = RegisteredClientInfo(
                    client_id=update.client_id,
                    cidrs=update.cidrs,
                    unix_sockets=update.unix_sockets,
                    server_id=msg.server_id,
                )
                invalid = _invalid_client_claims(client_info)
                if invalid:
                    logger.warning(
                        f"[Server] Dropping client update from peer {msg.server_id}"
                        f" for client {update.client_id} with invalid claims: {invalid}"
                    )
                    continue
                foreign: List[Tuple[str, uuid.UUID]] = []
                async with self._client_update_section(update.client_id):
                    if update.client_id in self.connection_managers:
                        # This server holds the worker's live tunnel. A peer's
                        # announcement for the same client is stale (left over
                        # from before the worker reconnected here) and must
                        # not replace the local registration with a mirror.
                        logger.debug(
                            f"[Server] Ignoring peer update from {msg.server_id} for "
                            f"locally connected client {update.client_id}"
                        )
                        continue
                    # Check and write in one await-free, registry-wide
                    # critical section, so a concurrent registration for a
                    # different client cannot slip a claim in between.
                    async with self._cidr_claims_lock:
                        # Re-checked under the lock: the peer may have
                        # replaced this connection while the locks were waited
                        # for, and a stale connection must not write.
                        if not self._peer_connection_is_current(
                            msg.server_id, websocket
                        ):
                            continue
                        foreign = self._cidr_claim_owners(
                            update.client_id, update.cidrs
                        )
                        if not foreign:
                            self.client_registry[update.client_id] = client_info
                            # The update's claim set is authoritative: a
                            # re-registered client whose address changed must
                            # not keep its old CIDRs.
                            self._cidr_registry.update_client(
                                update.client_id, update.cidrs
                            )
                if foreign:
                    logger.warning(
                        f"[Server] Dropping client update from peer {msg.server_id}"
                        f" for client {update.client_id} claiming CIDRs owned by"
                        " another client: "
                        + ", ".join(
                            f"{cidr} (owner {owner})" for cidr, owner in foreign
                        )
                    )
                    continue
                logger.debug(f"[Server] Added client from peer: {update.client_id}")
            elif update.action == "force_remove":
                if isinstance(self._authenticator, NoOpAuthenticator):
                    # A forced update closes a live tunnel. Without an
                    # authenticator every federation connection is whatever
                    # the caller claims to be, so it is not trusted with it.
                    logger.warning(
                        f"[Server] Ignoring force_remove from unauthenticated peer "
                        f"{msg.server_id} for client {update.client_id}"
                    )
                    continue
                # One path covers both cases, entirely under the per-client
                # lock: on the owning replica this closes the socket, drops
                # the route, and announces the removal; on a mirror-only
                # replica it drops the mirrored entry without echoing the
                # update back to the federation.
                await self.release_client(update.client_id)
            elif update.action == "remove":
                async with self._client_update_section(update.client_id):
                    # Re-checked under the section; see the add branch.
                    if not self._peer_connection_is_current(msg.server_id, websocket):
                        continue
                    existing = self.client_registry.get(update.client_id)
                    # Only drop a route the announcing server owns. A delayed
                    # "remove" from the worker's previous server, or one echoed
                    # by a mirror, must not wipe the registration of a tunnel
                    # this server holds or that another server now owns.
                    if (
                        existing is None
                        or existing.server_id != msg.server_id
                        or update.client_id in self.connection_managers
                    ):
                        continue
                    self._cidr_registry.remove_client(update.client_id)
                    del self.client_registry[update.client_id]
                    logger.debug(
                        f"[Server] Removed client from peer: {update.client_id}"
                    )

    async def _remove_clients_from_peer(
        self, peer_server_id: uuid.UUID, websocket=None
    ) -> None:
        """Remove all clients that were registered through a peer server.

        Each removal runs under the client's section, like every other
        registry write. When the peer has already reconnected under the same
        server id, the disconnect being handled belongs to its replaced
        socket, and the routes the new connection announced are left alone.
        """
        if not self._peer_connection_is_current(
            peer_server_id, websocket, missing_is_current=True
        ):
            logger.debug(
                f"[Server] Peer {peer_server_id} reconnected; keeping its "
                "clients from the new connection"
            )
            return

        clients_to_remove = [
            client_id
            for client_id, client_info in list(self.client_registry.items())
            if client_info.server_id == peer_server_id
        ]

        for client_id in clients_to_remove:
            async with self._client_update_section(client_id):
                if not self._peer_connection_is_current(
                    peer_server_id, websocket, missing_is_current=True
                ):
                    # The peer reconnected while this cleanup was running; the
                    # entries that are left were announced by its new
                    # connection and stay.
                    logger.debug(
                        f"[Server] Peer {peer_server_id} reconnected during its "
                        "disconnect cleanup; keeping its remaining clients"
                    )
                    return
                existing = self.client_registry.get(client_id)
                if existing is None or existing.server_id != peer_server_id:
                    continue
                self._cidr_registry.remove_client(client_id)
                del self.client_registry[client_id]
                logger.debug(
                    f"[Server] Removed client {client_id} from disconnected peer "
                    f"{peer_server_id}"
                )

    async def send_client_update_to_peer(self, websocket, action: str) -> None:
        """Announce this server's clients to a newly connected peer.

        Each client's update is enqueued on its per-client chain instead of
        being packed into one snapshot send: a release racing the
        announcement could otherwise deliver a stale snapshot ``add`` after
        its queued ``remove`` and resurrect an already-released route on the
        new peer. The announcement targets ``websocket`` only, so the peers
        that already hold these routes do not re-process them.
        """
        for client_id in list(self.client_registry):
            # Announce under the client's section, re-reading the entry: the
            # peer already receives this server's broadcasts, so a client
            # released between the snapshot and its announcement would get a
            # "remove" here followed by a stale "add".
            async with self._client_update_section(client_id):
                client_info = self.client_registry.get(client_id)
                # Only send clients owned by this server
                if (
                    client_info is None
                    or client_info.server_id != self._server_info.server_id
                ):
                    continue
                self._enqueue_client_update(
                    action,
                    client_id,
                    client_info.cidrs,
                    client_info.unix_sockets,
                    target=websocket,
                )

    def _enqueue_client_update(
        self,
        action: str,
        client_id: uuid.UUID,
        cidrs: List[str],
        unix_sockets: List[str],
        target: Optional[Any] = None,
    ) -> None:
        """Queue a client update to peers without awaiting the sends.

        Registration and release paths call this while holding the client's
        per-client section. Awaiting the sends there would let one wedged
        peer websocket (a full write buffer) stall every other operation
        serialized on that client. The sends run outside the section,
        chained per client so peers observe a client's updates in the order
        the server produced them.

        The update goes to every connected peer, or to ``target`` alone when
        it is given. A targeted update still joins the same chain, so its
        ordering against the client's other updates is preserved.
        """
        update = ClientUpdateInfo(
            client_id=client_id,
            action=action,
            cidrs=cidrs,
            unix_sockets=unix_sockets,
        )
        msg_data = pack_message(
            ClientUpdateMessage(server_id=self._server_info.server_id, updates=[update])
        )
        prior = self._client_broadcast_chains.get(client_id)

        async def _send_in_order() -> None:
            if prior is not None and not prior.done():
                with contextlib.suppress(Exception):
                    await prior
            if target is None:
                await self._send_client_update_to_peers(msg_data)
            else:
                await self._send_client_update_to_websocket(
                    target,
                    msg_data,
                    "newly connected peer",
                    on_wedged=lambda: self._drop_wedged_peer(target),
                )

        task = asyncio.create_task(_send_in_order())
        self._client_broadcast_chains[client_id] = task

        def _forget(done: asyncio.Task) -> None:
            # Retrieving the exception also marks it retrieved, so a failed
            # send is logged here instead of surfacing only as an
            # "exception was never retrieved" warning at garbage collection.
            if not done.cancelled() and done.exception() is not None:
                logger.error(
                    f"[Server] Client update broadcast failed for "
                    f"{client_id}: {done.exception()}"
                )
            if self._client_broadcast_chains.get(client_id) is done:
                del self._client_broadcast_chains[client_id]

        task.add_done_callback(_forget)

    async def _send_client_update_to_websocket(
        self, websocket, msg_data: bytes, peer_desc: str, on_wedged=None
    ) -> None:
        """Send a packed client update to one peer websocket.

        A peer that does not accept the update within ``PEER_SEND_TIMEOUT``
        is wedged: its socket is closed, bounded, and ``on_wedged`` is told so
        the peer is dropped rather than paid the same wait on every later
        update. On a half-open socket the close does not complete either,
        which is exactly why dropping it may not depend on the close.
        """
        try:
            if hasattr(websocket, 'send_bytes'):
                send = websocket.send_bytes(msg_data)
            else:
                send = websocket.send(msg_data)
            await asyncio.wait_for(send, timeout=PEER_SEND_TIMEOUT)
        except asyncio.TimeoutError:
            logger.warning(
                f"[Server] {peer_desc} did not accept a client update within "
                f"{PEER_SEND_TIMEOUT:.0f}s, dropping it as wedged"
            )
            # A send cancelled mid-frame leaves the websocket in an undefined
            # state, so it is closed; a reconnecting peer gets a fresh socket.
            await self._close_socket_quietly(websocket)
            if on_wedged is not None:
                on_wedged()
        except Exception as e:
            logger.debug(f"[Server] Error sending update to {peer_desc}: {e}")

    def _drop_wedged_peer(self, websocket) -> None:
        """Forget a peer whose websocket stopped accepting updates.

        Its entries leave both peer maps, so no later update is sent to it,
        and its handler task is cancelled: the task's own disconnect cleanup
        removes the routes that were announced through the peer, which its
        reconnect announces again. The task is the handler of that direction:
        the endpoint task for an incoming peer, whose socket may be half-open
        and never report the disconnect on its own.
        """
        # Each direction has its own handler task under the server id, so a
        # stalled socket cancels the task of its own direction only.
        for peers, tasks in (
            (self.peers, self.peer_tasks),
            (self.serving_peers, self._serving_peer_tasks),
        ):
            for server_id, peer in list(peers.items()):
                if peer.websocket is websocket:
                    peer.connected = False
                    del peers[server_id]
                    task = tasks.get(server_id)
                    if (
                        task is not None
                        and task is not asyncio.current_task()
                        and not task.done()
                    ):
                        task.cancel()

    async def registration_allowed(self, client_info) -> bool:
        """Whether ``client_info`` may register a tunnel on this server.

        The guard is the deployment's say on the client itself, before any
        claim is examined: the product wiring checks that the worker row
        still exists. A deleted worker's process may keep running and
        reconnect, and without that check it takes its address back and the
        worker that replaced it stays rejected.

        A guard that raises refuses the registration, with an error log. The
        client reconnects on its own with backoff, so a failing lookup costs
        a delay; letting the client through would let a deleted worker take
        its address back for as long as the outage lasts.
        """
        if self._registration_guard is None:
            return True
        try:
            return bool(await self._registration_guard(client_info))
        except Exception as e:
            logger.error(
                f"[Server] Registration check failed for client "
                f"{client_info.client_id}, refusing: {e}",
                exc_info=True,
            )
            return False

    async def _reject_client(
        self,
        websocket,
        client_id: uuid.UUID,
        reason: str = "invalid client registration claims",
    ) -> None:
        """Refuse a registration and close its websocket without waiting on it.

        A rejected client is the one least likely to complete a close
        handshake, so the same bound applies as everywhere else the server
        closes a tunnel.
        """
        try:
            await asyncio.wait_for(
                websocket.close(code=1008, reason=reason),
                timeout=CLOSE_HANDSHAKE_TIMEOUT,
            )
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.warning(
                f"[Server] Closing rejected client {client_id} did not complete "
                f"within {CLOSE_HANDSHAKE_TIMEOUT:.0f}s ({e})"
            )

    async def _close_socket_quietly(self, websocket) -> None:
        """Close a peer websocket, bounded, ignoring how it fails."""
        with contextlib.suppress(Exception):
            await asyncio.wait_for(websocket.close(), timeout=CLOSE_HANDSHAKE_TIMEOUT)

    async def _send_client_update_to_peers(self, msg_data: bytes) -> None:
        """Send a packed client update to every peer (outgoing and incoming)."""
        # Snapshot the peer sets: a peer connecting or disconnecting while a
        # send is suspended must not abort the loop with "dictionary changed
        # size during iteration" and skip the remaining peers.
        targets = [
            (peer.websocket, f"peer {peer_id}")
            for peer_id, peer in list(self.peers.items())
            if peer.connected and peer.websocket
        ]
        targets += [
            (peer.websocket, f"serving_peer {peer_id}")
            for peer_id, peer in list(self.serving_peers.items())
            if peer.connected and peer.websocket
        ]
        # Concurrently: one peer that stalls until PEER_SEND_TIMEOUT must not
        # hold the same update back from every peer after it.
        await asyncio.gather(
            *(
                self._send_client_update_to_websocket(
                    websocket,
                    msg_data,
                    desc,
                    on_wedged=lambda ws=websocket: self._drop_wedged_peer(ws),
                )
                for websocket, desc in targets
            )
        )

    async def handle_client_connection(
        self,
        websocket: WebSocket,
        client_info: RegisteredClientInfo,
        authorized_addresses: Optional[List[str]] = None,
    ):
        """Handle a client WebSocket connection.

        ``authorized_addresses`` are the addresses the authenticated client is
        allowed to register routes for (a worker's own ``ip`` /
        ``advertise_address``). When provided, every claimed CIDR must be the
        host route of one of them. It is ``None`` for unauthenticated
        deployments, where only the generic claim policy (which also permits
        subnet claims) applies.
        """
        # Accept first — if the handshake fails nothing needs cleanup.
        await websocket.accept()

        client_id = client_info.client_id
        invalid = _invalid_client_claims(client_info)
        if invalid:
            logger.warning(
                f"[Server] Rejecting client {client_id} with invalid claims: {invalid}"
            )
            await self._reject_client(websocket, client_id)
            return
        if authorized_addresses is not None:
            unauthorized = [
                cidr
                for cidr in client_info.cidrs
                if not _authorized_host_route(cidr, authorized_addresses)
            ]
            if unauthorized:
                logger.warning(
                    f"[Server] Rejecting client {client_id} claiming CIDRs outside "
                    f"its addresses: {unauthorized}"
                )
                await self._reject_client(websocket, client_id)
                return
        cidr_list = client_info.cidrs
        socket_list = client_info.unix_sockets

        # Set server_id so send_client_update_to_peer can filter correctly
        client_info.server_id = self._server_info.server_id

        # Registration and its "add" broadcast are serialized against the
        # release path (and its "remove" broadcast) by the per-client lock, so
        # a reconnecting websocket cannot interleave the two on peers. The
        # generation is taken under the same lock so generations follow
        # registration order.
        registered = False
        rejected = False
        reject_reason = "invalid client registration claims"
        generation: Optional[int] = None
        superseded_websocket = None
        foreign: List[Tuple[str, uuid.UUID]] = []
        try:
            async with self._client_update_section(client_id):
                # Inside the section: a delete releases under the same
                # section once its row is gone, so a registration that passed
                # this check is followed by that release, and one that comes
                # after it is refused. Checked before anything is written.
                if not await self.registration_allowed(client_info):
                    logger.warning(
                        f"[Server] Rejecting client {client_id}: "
                        "its worker is no longer registered"
                    )
                    reject_reason = "worker is not registered"
                    rejected = True
                # The ownership check and the claim write run in one
                # await-free critical section guarded registry-wide, so two
                # different clients claiming the same CIDR cannot both pass
                # the check and have the later write steal the other's route.
                async with self._cidr_claims_lock:
                    foreign = (
                        []
                        if rejected
                        else self._cidr_claim_owners(client_id, cidr_list)
                    )
                    if not rejected and not foreign:
                        # This registration supersedes whatever the client had
                        # registered before. The previous receive loop is ended
                        # here, under the section, so it cannot keep running
                        # with sessions of its own, and a later release of this
                        # client id reaches the loop that is actually current.
                        previous = self.connection_managers.get(client_id)
                        if previous is not None and previous.websocket is not websocket:
                            superseded_websocket = previous.websocket
                            self._end_receive_loop(
                                self._client_receive_tasks.get(client_id)
                            )
                        connection_manager = ConnectionManager(websocket)
                        self.connection_managers[client_id] = connection_manager
                        # Recorded with the registration so a later release can
                        # end this receive loop itself: close() only sends the
                        # ASGI close event, and a half-open socket's receive()
                        # never returns.
                        self._client_receive_tasks[client_id] = asyncio.current_task()
                        self.client_registry[client_id] = client_info

                        # The registration's claim set is authoritative: a
                        # re-registered client whose address changed must not
                        # keep its old CIDRs.
                        self._cidr_registry.update_client(client_id, cidr_list)
                        registered = True

                if not registered and not rejected:
                    # Refused for its claims; a refusal by the guard was
                    # already logged above.
                    logger.warning(
                        f"[Server] Rejecting client {client_id} claiming CIDRs "
                        "owned by another client: "
                        + ", ".join(
                            f"{cidr} (owner {owner})" for cidr, owner in foreign
                        )
                    )
                    rejected = True
                if registered:
                    # Get generation for this connection (used to filter
                    # stale disconnect callbacks).
                    generation = await self._get_next_generation(client_id)

                    logger.debug(
                        f"[Server] Client registered via WS: {client_id}, "
                        f"CIDRs: {cidr_list}"
                    )

                    # Broadcast new client to peers
                    self._enqueue_client_update(
                        "add", client_id, cidr_list, socket_list
                    )

            if rejected:
                # Close outside the per-client section, like release_client:
                # a hung close handshake must not stall the operations
                # serialized on this client.
                await self._reject_client(websocket, client_id, reject_reason)
                return

            if superseded_websocket is not None:
                # The new tunnel is already registered and receiving traffic,
                # so the socket it replaced is closed in the background: on a
                # half-open one the handshake takes the whole timeout, which
                # must not delay the new tunnel's receive loop.
                self._close_socket_in_background(client_id, superseded_websocket)

            if self._callback_on_connect:
                await self._safe_callback(self._callback_on_connect, None, client_info)
            await self.handle_client(
                websocket, client_id, generation, connection_manager
            )
        finally:
            # Safety net for anything between registration and handle_client
            # that raises or is cancelled. On the normal disconnect path this
            # runs AFTER handle_client's own finally (which releases the
            # registration and fires the disconnect callback), so the
            # ownership check below simply fails and the generation is left
            # untouched. Deregistration only happens when this websocket still
            # owns the registration, checked under the release lock so a
            # reconnect registering in between cannot be released by mistake.
            # Shielded so a cancellation of this task cannot abort the cleanup
            # mid-way.
            # ``release_client`` shields its own release, so a cancellation
            # arriving here stops neither it nor the bookkeeping after it.
            try:
                await self.release_client(client_id, only_if_websocket=websocket)
            finally:
                # Forget this receive loop once it is done, unless a reconnect
                # has already recorded its own under the same client id.
                if self._client_receive_tasks.get(client_id) is asyncio.current_task():
                    del self._client_receive_tasks[client_id]

    async def handle_server_federation(
        self,
        websocket: WebSocket,
        server_info: ServerInfo,
    ):
        """Handle incoming server-to-server federation connection"""
        our_server_id = self._server_info.server_id
        logger.debug(
            f"[Server] handle_server_federation: incoming={server_info.server_id}, self={our_server_id}"
        )
        # Prevent adding self as peer
        if server_info.server_id == our_server_id:
            logger.debug("[Server] Ignoring self-connection attempt")
            await websocket.close()
            return

        # Accept with our server info in response headers
        await websocket.accept(headers=self._server_info.to_bytes_headers())

        # Add to serving_peers (incoming connections)
        peer = ServerPeer(
            server_id=server_info.server_id,
            listen_address=server_info.listen_address,
            listen_port=server_info.listen_port,
            proxy_port=server_info.proxy_port,
            websocket=websocket,
            connected=True,
        )
        self.serving_peers[server_info.server_id] = peer
        self._serving_peer_tasks[server_info.server_id] = asyncio.current_task()

        logger.debug(f"[Server] Serving peer connected: {server_info.server_id}")

        if self._callback_on_connect:
            await self._safe_callback(self._callback_on_connect, server_info, None)

        # Send existing clients to new peer
        await self.send_client_update_to_peer(websocket, "add")

        await self.handle_peer(websocket, server_info.server_id)

    def _idle_before_next_reap_check(self, liveness: dict) -> float:
        """Seconds to sleep before the staleness check runs again.

        For a client that has proven liveness this is the time left until it
        has been silent for the whole read timeout, so a stale tunnel is
        reaped as soon as it crosses the deadline rather than a full timeout
        later. A client that has never heartbeated is never reaped; it is
        only re-checked, in case a first heartbeat arrives later.
        """
        if not liveness["heartbeat_seen"]:
            return self._client_read_timeout
        idle = time.monotonic() - liveness["last_activity"]
        return max(self._client_read_timeout - idle, 0.0)

    async def _reap_when_stale(
        self,
        websocket: WebSocket,
        client_id: uuid.UUID,
        liveness: dict,
        receive_task: Optional[asyncio.Task],
    ) -> None:
        """Close the websocket when a heartbeating client has gone silent.

        Only clients that have proven liveness (sent at least one heartbeat)
        are subject to the idle timeout; clients on older versions never
        heartbeat and cannot be told from a live silent connection. Reaping
        closes the socket instead of cancelling ``receive()`` with a timeout:
        a cancelled receive can discard a frame already being delivered.

        The close handshake is bounded by ``CLOSE_HANDSHAKE_TIMEOUT``. Once
        the close attempt is over, the receive loop is ended directly:
        ``close()`` only hands the close event to the ASGI server, and a
        half-open socket never answers it. Past the idle deadline there is no
        in-flight frame left to preserve, and otherwise ``handle_client``
        would stay blocked in ``receive()`` with the tunnel never released.
        """
        while True:
            await asyncio.sleep(self._idle_before_next_reap_check(liveness))
            if self._idle_before_next_reap_check(liveness) > 0:
                continue
            idle = time.monotonic() - liveness["last_activity"]
            logger.info(
                f"[Server] Reaping stale tunnel for client {client_id}: "
                f"no traffic for {idle:.0f}s"
            )
            try:
                await asyncio.wait_for(
                    websocket.close(), timeout=CLOSE_HANDSHAKE_TIMEOUT
                )
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.warning(
                    f"[Server] Closing stale tunnel for client {client_id} did not "
                    f"complete within {CLOSE_HANDSHAKE_TIMEOUT:.0f}s ({e}); "
                    "abandoning the connection"
                )
            # ``close()`` only hands the close event to the ASGI server, and a
            # half-open socket never answers it, so the receive loop is ended
            # here and its own cleanup releases the registration.
            self._end_receive_loop(receive_task)
            return

    async def handle_client(
        self,
        websocket: WebSocket,
        client_id: uuid.UUID,
        generation: int,
        connection_manager: Optional[ConnectionManager] = None,
    ):
        """Handle a client connection.

        ``connection_manager`` is the manager registered for this connection.
        When the connection ends, its open sessions are closed so their readers
        fail at once instead of waiting out a read timeout.
        """
        liveness = {"heartbeat_seen": False, "last_activity": time.monotonic()}
        watchdog = asyncio.create_task(
            self._reap_when_stale(
                websocket, client_id, liveness, asyncio.current_task()
            )
        )
        try:
            while True:
                try:
                    message = await websocket.receive()
                    liveness["last_activity"] = time.monotonic()
                    if message.get("type") == "websocket.disconnect":
                        break

                    if "text" in message:
                        raw_data = (
                            message["text"].encode()
                            if isinstance(message["text"], str)
                            else message["text"]
                        )
                    elif "bytes" in message:
                        raw_data = message["bytes"]
                    else:
                        continue

                    msg = parse_message(raw_data)
                    logger.trace(f"[Server] Received: {msg.get_type()}")

                    if isinstance(msg, SessionBaseMessage):
                        # Dispatch only through the manager this connection
                        # registered, and only while it is still the current
                        # one: a released socket must not feed frames into the
                        # connection manager of the worker's reconnect.
                        manager = connection_manager or self.connection_managers.get(
                            client_id
                        )
                        if manager is not None and (
                            self.connection_managers.get(client_id) is manager
                        ):
                            await manager.dispatch(msg)
                    elif isinstance(msg, HeartbeatMessage):
                        liveness["heartbeat_seen"] = True
                        response = HeartbeatMessage(timestamp=msg.timestamp)
                        await websocket.send_bytes(pack_message(response))

                except asyncio.CancelledError:
                    # Client is being closed, exit gracefully
                    break
                except Exception as e:
                    logger.debug(f"[Server] Error processing message: {e}")

        except Exception as e:
            logger.debug(f"[Server] Client error: {e}")
        finally:
            watchdog.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await watchdog

            # The cleanup is not optional, and a release may end this loop
            # while it is already running (it cancels the receive task from
            # under the section). It therefore runs as its own task, awaited
            # shielded; a cancellation received meanwhile is honoured only
            # once the cleanup has finished.
            cleanup = asyncio.create_task(
                self._finish_client_connection(
                    websocket,
                    client_id,
                    generation,
                    connection_manager,
                    receive_task=asyncio.current_task(),
                )
            )
            try:
                await asyncio.shield(cleanup)
            except asyncio.CancelledError:
                logger.debug(
                    f"[Server] Client {client_id} ended by a release during cleanup"
                )
                with contextlib.suppress(asyncio.CancelledError):
                    await cleanup
                raise

    async def _finish_client_connection(
        self,
        websocket: WebSocket,
        client_id: uuid.UUID,
        generation: int,
        connection_manager: Optional[ConnectionManager],
        receive_task: Optional[asyncio.Task],
    ) -> None:
        """Release a client's registration after its receive loop ended, then tear it down.

        The release and its "remove" broadcast are serialized against
        registrations (and their "add" broadcast) by the per-client section,
        and the sends themselves are chained per client, so peers never
        observe a reconnect's "add" before an in-flight "remove" for the
        same client.
        """
        client_info = None
        async with self._client_update_section(client_id):
            # A reconnecting client can register a new websocket under the
            # same client_id before this one's close is noticed. Release the
            # registration only while it still belongs to this websocket.
            current = self.connection_managers.get(client_id)
            if current is not None and current.websocket is websocket:
                client_info = self.client_registry.pop(client_id, None)
                cidr_list = client_info.cidrs if client_info else []
                socket_list = client_info.unix_sockets if client_info else []
                self._cidr_registry.remove_client(client_id)
                del self.connection_managers[client_id]

                # Broadcast client disconnection to peers
                self._enqueue_client_update("remove", client_id, cidr_list, socket_list)
            # Forget this receive loop once it is done, unless a reconnect
            # has already recorded its own under the same client id.
            if self._client_receive_tasks.get(client_id) is receive_task:
                del self._client_receive_tasks[client_id]

        # The disconnect callback clears the worker's proxy address. It runs
        # before the session teardown, which can be slow on a dead tunnel.
        if self._callback_on_disconnect:
            await self._safe_disconnect_callback(
                self._callback_on_disconnect, client_info, generation
            )

        if connection_manager is not None:
            await connection_manager.close_all()

        logger.debug(f"[Server] Client disconnected: {client_id}")


def handler_getter(websocket: WebSocket) -> MessageServerHandler:
    """FastAPI dependency: return the ``MessageServerHandler`` from ``app.state``."""
    return getattr(websocket.app.state, "message_server_handler", None)


def authenticator_getter(websocket: WebSocket) -> Authenticator:
    """FastAPI dependency: return the ``Authenticator`` from ``app.state``.

    Falls back to ``NoOpAuthenticator`` (accepts all connections) when no
    authenticator has been configured on the application.
    """
    authenticator: Authenticator = getattr(
        websocket.app.state, "websocket_authenticator", NoOpAuthenticator()
    )
    return authenticator


def _authenticated_worker_addresses(websocket: WebSocket) -> Optional[List[str]]:
    """Addresses the authenticated worker may register routes for.

    ``BearerTokenAuthenticator`` stores the worker the bearer token is bound
    to on the websocket scope, read from the database when the connection
    is authenticated, so its current addresses are the only routes it may
    claim.

    Returns ``None`` only when the connection carries no authenticated
    worker (standalone deployment). An authenticated worker with no
    reported addresses gets an empty list instead: falling back to
    ``None`` would disable the address check entirely and re-open the
    generic protocol policy (subnet claims) to it.
    """
    worker = websocket.scope.get("worker")
    if worker is None:
        return None
    return [
        address
        for address in (
            getattr(worker, "ip", None),
            getattr(worker, "advertise_address", None),
        )
        if address
    ]


router = APIRouter()


@router.websocket(default_connect_path)
async def websocket_endpoint(
    websocket: WebSocket,
    handler: MessageServerHandler = Depends(handler_getter),
    authenticator: Authenticator = Depends(authenticator_getter),
):
    """WebSocket endpoint - handles both client and server connections"""
    try:
        if not await authenticator.authenticate(websocket):
            logger.debug("[Server] Authentication failed for connection")
            await websocket.close(code=4001, reason="Authentication failed")
            return
    except Exception as e:
        logger.debug(f"Server failed with: {e}")
        await websocket.close(code=1008, reason="Server Error")
        return

    # Check if this is a server federation connection
    server_info = handler._server_info_getter(websocket)
    if server_info:
        logger.debug(
            f"[Server] Detected server federation connection: {server_info.server_id}"
        )
        await handler.handle_server_federation(websocket, server_info)
        return

    client_info = handler._client_info_getter(websocket)
    if client_info:
        logger.debug(f"[Server] Detected client connection: {client_info.client_id}")
        await handler.handle_client_connection(
            websocket,
            client_info,
            authorized_addresses=_authenticated_worker_addresses(websocket),
        )
        return

    logger.debug(
        "[Server] No valid server or client info found in headers, rejecting connection"
    )
    await websocket.close(code=1008, reason="not a valid client or server connection")
