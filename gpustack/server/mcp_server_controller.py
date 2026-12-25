"""Keeps the gateway's MCP resources in step with ``mcp_servers``.

Event-driven like every other gateway controller: a write to a server row
reconciles that server's Ingress, McpBridge registry and mcp-provider rule,
and a periodic pass repairs whatever a lost event or an unreachable gateway
left behind. Each artifact is compared against its live form before it is
written, so a healthy fleet reads and writes nothing on the periodic pass.

The McpBridge and the mcp-provider CR are shared objects, so a per-server
pass edits only that server's entry: the registry by exact name (a prefix
would also match ``mcp-server-7`` against ``mcp-server-70``), and the
provider rule by ingress name.
"""

import asyncio
import logging
from typing import Any, Dict, List, Optional

from kubernetes_asyncio import client as k8s_client

from gpustack import envs
from gpustack.config.config import Config
from gpustack.gateway import (
    get_gpustack_higress_registry,
    mcp_provider_name,
    mcp_provider_plugin,
)
from gpustack.gateway.client.extensions_higress_io_v1_api import (
    ExtensionsHigressIoV1Api,
    WasmPluginSpec,
)
from gpustack.gateway.client.networking_higress_io_v1_api import (
    NetworkingHigressIoV1Api,
)
from gpustack.gateway.utils import (
    cleanup_mcp_server_ingresses,
    default_mcp_bridge_name,
    ensure_mcp_bridge,
    ensure_mcp_hub_ingress,
    ensure_mcp_server_registries,
    ensure_mcp_server_ingress,
    ensure_wasm_plugin,
    mcp_server_ingress_name,
    mcp_server_ingress_names_for_plugins,
    mcp_server_hub_ingress_name,
    mcp_server_public_path,
    mcp_server_registry,
    mcp_server_registry_name,
)
from gpustack.schemas.config import GatewayModeEnum
from gpustack.schemas.mcp_servers import (
    McpServer,
    McpServerStateEnum,
)
from gpustack.schemas.principals import Principal
from gpustack.server.bus import Event, EventType, resolve_event_id
from gpustack.server.db import async_session

logger = logging.getLogger(__name__)


def _mcp_provider_auth(auth: Any) -> Dict[str, Any]:
    """The server's upstream credential as the mcp-provider CR renders it.

    ``none`` is explicit: the plugin strips the caller's GPUStack credential in
    every mode, so a server with no upstream credential must not forward the
    caller's key.
    """
    return auth if isinstance(auth, dict) else {"type": "none"}


class McpServerController:
    def __init__(self, cfg: Config):
        self._config = cfg
        self._gateway_namespace = cfg.gateway_namespace
        self._k8s_config = None
        self._disable_gateway = cfg.gateway_mode == GatewayModeEnum.disabled
        self._networking_api: Optional[k8s_client.NetworkingV1Api] = None
        self._extensions_api: Optional[ExtensionsHigressIoV1Api] = None
        self._higress_api: Optional[NetworkingHigressIoV1Api] = None
        self._resync_task: Optional[asyncio.Task] = None
        # One reconcile at a time: the resync task and the subscription loop
        # both drive ``_reconcile``, whose writes are read-compare-write on
        # shared gateway objects.
        self._reconcile_lock = asyncio.Lock()

    async def start(self):
        if not self._disable_gateway:
            if self._networking_api is None:
                from gpustack.gateway import get_async_k8s_config

                self._k8s_config = get_async_k8s_config(cfg=self._config)
                base_client = k8s_client.ApiClient(configuration=self._k8s_config)
                self._networking_api = k8s_client.NetworkingV1Api(base_client)
                self._extensions_api = ExtensionsHigressIoV1Api(base_client)
                self._higress_api = NetworkingHigressIoV1Api(base_client)
            self._resync_task = asyncio.create_task(self._resync_loop())
        await self._ensure_hub_ingress()

        try:
            async for event in McpServer.subscribe(source="mcp_server_controller"):
                try:
                    async with self._reconcile_lock:
                        await self._reconcile(event)
                except Exception as e:
                    logger.exception(f"Failed to reconcile MCP server: {e}")
        finally:
            if self._resync_task is not None:
                self._resync_task.cancel()
                await asyncio.gather(self._resync_task, return_exceptions=True)

    async def _resync_loop(self):
        interval = envs.GATEWAY_ROUTE_RESYNC_INTERVAL_SECONDS
        if interval <= 0:
            return
        while True:
            await asyncio.sleep(interval)
            try:
                await self._resync_all_servers()
            except Exception as e:
                logger.warning("Periodic MCP server gateway resync failed: %s", e)

    async def _resync_all_servers(self):
        """Reconcile every live server once, then retire orphaned artifacts."""
        try:
            async with async_session() as session:
                server_ids = [
                    server.id
                    for server in await McpServer.all_by_fields(
                        session, fields={"deleted_at": None}
                    )
                ]
            for server_id in server_ids:
                try:
                    async with self._reconcile_lock:
                        async with async_session() as session:
                            server = await McpServer.one_by_id(session, server_id)
                        if server is None or server.deleted_at is not None:
                            continue
                        await self._reconcile(
                            Event(type=EventType.UPDATED, data=server)
                        )
                except Exception as e:
                    logger.error(
                        "MCP server gateway resync failed for server %s: %s",
                        server_id,
                        e,
                    )
            await self._cleanup_orphan_gateway_artifacts()
            await self._ensure_hub_ingress()
        except Exception as e:
            # Never fatal: the event-driven path keeps working regardless.
            logger.warning("MCP server gateway resync failed: %s", e)

    async def _cleanup_orphan_gateway_artifacts(self) -> None:
        """Retire gateway artifacts whose server row no longer exists."""
        if self._disable_gateway:
            return
        try:
            async with self._reconcile_lock:
                async with async_session() as session:
                    servers = await McpServer.all_by_fields(
                        session, fields={"deleted_at": None}
                    )
                live_ids = {server.id for server in servers}
                await cleanup_mcp_server_ingresses(
                    namespace=self._config.get_namespace(),
                    expected_names=[
                        *[mcp_server_ingress_name(i) for i in live_ids],
                        mcp_server_hub_ingress_name(),
                    ],
                    networking_api=self._networking_api,
                )
                await self._ensure_registries()
                # A disabled server has no ingress, so it gets no credential
                # rule either -- the same rule the per-server path applies.
                await self._ensure_mcp_provider_rules(
                    [server for server in servers if server.enabled]
                )
        except Exception as e:
            logger.warning("MCP server orphan cleanup failed: %s", e)

    async def _ensure_hub_ingress(self) -> None:
        """Keep the singleton ``/mcp-hub`` route pointing at the control plane.

        The hub is not a server row, so it has no per-server reconcile; it is
        ensured once at startup and repaired on every periodic resync. Its
        ingress name keeps the ``mcp-server-`` prefix so the gateway plugins'
        route gates cover it.
        """
        if self._disable_gateway:
            return
        try:
            registry = get_gpustack_higress_registry(cfg=self._config)
            await ensure_mcp_hub_ingress(
                ingress_name=mcp_server_hub_ingress_name(),
                ingress_class_name=self._config.gateway_ingress_class,
                namespace=self._config.get_namespace(),
                destination=registry.get_service_name_with_port(),
                networking_api=self._networking_api,
            )
        except Exception as e:
            logger.warning("MCP hub ingress ensure failed: %s", e)

    def _qualified_ingress_name(self, server_id: int) -> str:
        return mcp_server_ingress_names_for_plugins(
            server_id=server_id,
            resource_namespace=self._config.get_namespace(),
            gateway_namespace=self._gateway_namespace,
        )

    async def _reconcile(self, event: Event) -> None:
        server_id = self._server_id(event)
        if server_id is None:
            return
        async with async_session() as session:
            server = await McpServer.one_by_id(session, server_id)
        deleted = server is None or server.deleted_at is not None
        live = server is not None and not deleted and server.enabled
        if live:
            await self._reconcile_live_server(server)
        else:
            await self._reconcile_deleted_server(server_id)

    @staticmethod
    def _server_id(event: Event) -> Optional[int]:
        data = event.data
        if isinstance(data, McpServer):
            return data.id
        resolved = resolve_event_id(event)
        return resolved if isinstance(resolved, int) else None

    async def _owner_name(self, owner_principal_id: int) -> str:
        async with async_session() as session:
            owner = await Principal.one_by_id(session, owner_principal_id)
        return getattr(owner, "name", None) or "default"

    async def _reconcile_live_server(self, server: McpServer) -> None:
        if self._disable_gateway:
            return
        # A built-in server is the in-process assistant, reached through the
        # gateway's mirror route. It has no external upstream, so rendering a
        # registry / provider rule / ingress for it would point the gateway at
        # a loopback address it cannot reach. Leave its gateway path alone.
        if getattr(server, "builtin", False):
            return
        try:
            owner_name = await self._owner_name(server.owner_principal_id)
            public_path = mcp_server_public_path(owner_name, server.slug)
            registry = mcp_server_registry(server)
            await self._ensure_registries_for_servers([server])
            # The provider rule has to exist before the route does: an
            # ingress whose rule write failed would forward the caller's
            # GPUStack key to the external MCP server. A failure here is
            # recorded as ERROR and retried on the next reconcile, leaving
            # the ingress untouched.
            await self._ensure_mcp_provider_rules_for_server(server)
            await ensure_mcp_server_ingress(
                ingress_name=mcp_server_ingress_name(server.id),
                ingress_class_name=self._config.gateway_ingress_class,
                namespace=self._config.get_namespace(),
                server=server,
                public_path=public_path,
                registry=registry,
                event_type=EventType.UPDATED,
                networking_api=self._networking_api,
            )
            # A discovery pass may have marked the server UNREACHABLE. That is
            # a statement about the upstream, which a gateway write neither
            # confirms nor cures, so it is left alone here and only
            # PENDING/ERROR move to READY.
            if server.state in (
                McpServerStateEnum.PENDING,
                McpServerStateEnum.ERROR,
            ):
                await self._mark_state(server, McpServerStateEnum.READY, None)
        except Exception as e:
            logger.exception(
                "Failed to write gateway resources for MCP server %s: %s",
                server.id,
                e,
            )
            await self._mark_state(
                server, McpServerStateEnum.ERROR, f"gateway reconcile failed: {e}"
            )

    async def _reconcile_deleted_server(self, server_id: int) -> None:
        if self._disable_gateway:
            return
        try:
            # An empty desired set with an exact delete name removes only this
            # server's registry and leaves every other entry alone.
            await ensure_mcp_bridge(
                client=self._higress_api,
                namespace=self._gateway_namespace,
                mcp_bridge_name=default_mcp_bridge_name,
                desired_registries=[],
                to_delete_names=[mcp_server_registry_name(server_id)],
            )
            try:
                await self._networking_api.delete_namespaced_ingress(
                    name=mcp_server_ingress_name(server_id),
                    namespace=self._config.get_namespace(),
                )
                logger.info("Deleted MCP server ingress for server %s", server_id)
            except k8s_client.ApiException as e:
                if e.status != 404:
                    raise
            await self._prune_mcp_provider_rule(server_id)
        except Exception as e:
            logger.exception(
                "Failed to clean gateway resources for MCP server %s: %s",
                server_id,
                e,
            )

    async def _ensure_registries_for_servers(self, servers: List[McpServer]) -> None:
        desired = [mcp_server_registry(server) for server in servers]
        await ensure_mcp_bridge(
            client=self._higress_api,
            namespace=self._gateway_namespace,
            mcp_bridge_name=default_mcp_bridge_name,
            desired_registries=desired,
            to_delete_names=[mcp_server_registry_name(s.id) for s in servers],
        )

    async def _ensure_registries(self) -> None:
        """Remove registries whose server row is gone, keeping everything else."""
        async with async_session() as session:
            servers = await McpServer.all_by_fields(
                session, fields={"deleted_at": None}
            )
        await ensure_mcp_server_registries(
            servers=servers,
            namespace=self._gateway_namespace,
            higress_api=self._higress_api,
        )

    async def _ensure_mcp_provider_rules_for_server(self, server: McpServer) -> None:
        """Rewrite the whole mcp-provider CR from every live server.

        The CR is one object, so a per-server diff would have to read the
        live rules and splice one in; recomputing the full rule set from the
        database is the same read-modify-write with nothing to get wrong on
        the splice. ``ensure_wasm_plugin`` diffs the result, so an unchanged
        set costs no write.
        """
        async with async_session() as session:
            servers = await McpServer.all_by_fields(
                session, fields={"deleted_at": None}
            )
        servers = [s for s in servers if s.enabled]
        await self._ensure_mcp_provider_rules(servers)

    async def _prune_mcp_provider_rule(self, server_id: int) -> None:
        async with async_session() as session:
            servers = await McpServer.all_by_fields(
                session, fields={"deleted_at": None}
            )
        servers = [s for s in servers if s.enabled and s.id != server_id]
        await self._ensure_mcp_provider_rules(servers)

    async def _ensure_mcp_provider_rules(self, servers: List[McpServer]) -> None:
        rules = []
        for server in sorted(servers, key=lambda s: s.id or 0):
            rules.append(
                (
                    self._qualified_ingress_name(server.id),
                    _mcp_provider_auth(server.auth),
                    await self._mcp_provider_tools(server),
                )
            )
        expected = mcp_provider_plugin(self._config, rules)

        def spec_diff(current_spec: Optional[WasmPluginSpec]) -> WasmPluginSpec:
            # An absent CR is created from the full expected spec; a present
            # one is replaced wholesale because every rule here is derived
            # from the database.
            return expected

        await ensure_wasm_plugin(
            api=self._extensions_api,
            name=mcp_provider_name,
            namespace=self._gateway_namespace,
            spec_diff=spec_diff,
        )

    async def _mcp_provider_tools(self, server: McpServer) -> List[Dict[str, Any]]:
        """The server's governed tool table as the mcp-provider CR renders it.

        Each entry carries name, enabled, effective policy and the granted user
        ids; the plugin denies a tool that is absent or disabled. Tool edits
        reach the CR on the next reconcile (the periodic resync covers them,
        since a tool write does not itself emit a server event).
        """
        from gpustack.server.mcp_tool_service import provider_tool_table

        async with async_session() as session:
            return await provider_tool_table(session, server)

    async def _mark_state(
        self,
        server: McpServer,
        state: McpServerStateEnum,
        message: Optional[str],
    ) -> None:
        """Record the reconcile outcome, writing only when it changed."""
        if server.state == state and (server.state_message or None) == (
            message or None
        ):
            return
        try:
            async with async_session() as session:
                fresh = await McpServer.one_by_id(session, server.id)
                if fresh is None or fresh.deleted_at is not None:
                    return
                if fresh.state == state and (fresh.state_message or None) == (
                    message or None
                ):
                    return
                fresh.state = state
                fresh.state_message = message
                await session.commit()
        except Exception as e:
            logger.warning(
                "Could not record state %s for MCP server %s: %s",
                state.value,
                server.id,
                e,
            )
