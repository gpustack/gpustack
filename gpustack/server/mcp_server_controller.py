"""Keeps the gateway's MCP resources in step with ``mcp_servers``.

One level-based reconcile, driven by server events and by a periodic timer.
Every round reads the actual state of the artifact families -- the server
rows, the ``mcp-server-*`` Ingresses, the mcp-provider WasmPlugin CR and the
McpBridge registries -- computes the desired state from it, and applies that
in ordered phases under one lock. Nothing is reconciled per event: an event
only marks the fleet dirty, and any number of events coalesce into one round.

The order is the whole point. The mcp-provider CR is written first, so a
server's rule exists before any route that needs it. A server that lost its
row, disabled or deleted, keeps a strip-and-deny placeholder rule for as long
as its Ingress is still listed and for one round after, so the route is never
live without a rule while Envoy removes it. Only then are the registries
ensured, the live Ingresses written and the orphan Ingresses deleted. A round
that cannot read the actual state writes nothing; a failure in one phase
records the affected servers' error and leaves the rest to the next round.
"""

import asyncio
import logging
from typing import Any, Dict, List, NamedTuple, Optional, Set

from kubernetes_asyncio import client as k8s_client

from gpustack import envs
from gpustack.config.config import Config
from gpustack.gateway import (
    delegated_mcp_provider_rule,
    get_gpustack_higress_registry,
    mcp_provider_name,
    mcp_provider_plugin,
)
from gpustack.gateway.client.extensions_higress_io_v1_api import (
    ExtensionsHigressIoV1Api,
    WasmPlugin,
    WasmPluginSpec,
)
from gpustack.gateway.client.networking_higress_io_v1_api import (
    NetworkingHigressIoV1Api,
)
from gpustack.gateway.plugins import warn_delegated_mcp_unsupported
from gpustack.gateway.utils import (
    cleanup_mcp_server_ingresses,
    ensure_mcp_server_ingress,
    ensure_mcp_server_registries,
    ensure_wasm_plugin,
    list_mcp_server_ingresses,
    mcp_hub_tool_namespace,
    mcp_server_ingress_name,
    mcp_server_public_path,
    mcp_server_registry,
    mcp_server_upstream_path,
)
from gpustack.schemas.config import GatewayModeEnum
from gpustack.schemas.mcp_servers import (
    McpServer,
    McpServerAuthzEnum,
    McpServerStateEnum,
    McpServerStatusEnum,
    McpServerStatusReasonEnum,
    mcp_status_after_gateway,
)
from gpustack.schemas.principals import Principal
from gpustack.server.bus import EventType
from gpustack.server.db import async_session

logger = logging.getLogger(__name__)


def _mcp_provider_auth(auth: Any) -> Dict[str, Any]:
    """The server's upstream credential as the mcp-provider CR renders it.

    ``none`` is explicit: the plugin strips the caller's GPUStack credential in
    every mode, so a server with no upstream credential must not forward the
    caller's key.
    """
    return auth if isinstance(auth, dict) else {"type": "none"}


# The rule an orphan Ingress keeps until its deletion is confirmed: no
# upstream credential, the caller's credential stripped by the plugin's
# default header removal, and no tools table, so the plugin denies every
# tool. The route may still be landing in Envoy, but it forwards nothing of
# the caller's to the upstream.
_RETIRED_SERVER_RULE: Dict[str, Any] = {"auth": {"type": "none"}}

# Rounds a placeholder outlives the Ingress it guarded. The round that sees the
# Ingress gone keeps the rule; the one after drops it, so Envoy has applied
# the route removal before the rule leaves the CR.
_PLACEHOLDER_GRACE_ROUNDS = 1


class _Actual(NamedTuple):
    """What the gateway holds at the start of a round."""

    ingress_names: List[str]
    rule_names: List[str]


class McpServerController:
    def __init__(self, cfg: Config):
        self._config = cfg
        self._gateway_namespace = cfg.gateway_namespace
        self._k8s_config = None
        self._disable_gateway = cfg.gateway_mode == GatewayModeEnum.disabled
        self._networking_api: Optional[k8s_client.NetworkingV1Api] = None
        self._extensions_api: Optional[ExtensionsHigressIoV1Api] = None
        self._higress_api: Optional[NetworkingHigressIoV1Api] = None
        # Set by any server event and by the timer; a round clears it before
        # it starts, so whatever arrives while it runs earns exactly one more.
        self._dirty = asyncio.Event()
        # Orphan Ingress names still owed a placeholder rule, each with the
        # rounds it has left after the current one. Memory only: a restart
        # between an Ingress delete and its grace rounds drops the placeholder
        # on the first round, by which time the restart itself has outlasted
        # Envoy's route removal.
        self._placeholders: Dict[str, int] = {}
        # One round at a time: the event path and the timer both drive
        # ``_reconcile_all``, whose phases write shared gateway objects.
        self._reconcile_lock = asyncio.Lock()

    async def start(self):
        if not self._disable_gateway and self._networking_api is None:
            from gpustack.gateway import get_async_k8s_config

            self._k8s_config = get_async_k8s_config(cfg=self._config)
            base_client = k8s_client.ApiClient(configuration=self._k8s_config)
            self._networking_api = k8s_client.NetworkingV1Api(base_client)
            self._extensions_api = ExtensionsHigressIoV1Api(base_client)
            self._higress_api = NetworkingHigressIoV1Api(base_client)
        # One round up front rather than waiting out the interval: a server
        # that just restarted may be the one that missed a deletion. The
        # subscription's replay of the existing rows coalesces into it.
        self._dirty.set()
        # A task group, so a child that raises stops the other instead of
        # leaving it running beside the one a restart creates.
        async with asyncio.TaskGroup() as group:
            group.create_task(self._watch_events())
            group.create_task(self._round_loop())

    async def _watch_events(self) -> None:
        async for _event in McpServer.subscribe(source="mcp_server_controller"):
            # The payload is not consulted: a round recomputes from the rows
            # and the gateway, so every event means the same thing here.
            self._dirty.set()

    async def _round_loop(self) -> None:
        """Run a round when the fleet is dirty, and at most one per interval otherwise."""
        interval = envs.GATEWAY_ROUTE_RESYNC_INTERVAL_SECONDS
        timeout = interval if interval > 0 else None
        while True:
            try:
                await asyncio.wait_for(self._dirty.wait(), timeout=timeout)
            except asyncio.TimeoutError:
                pass
            # Cleared before the work, not after: anything that arrives while
            # this round runs sets it again and gets a round of its own, while
            # a hundred events during one round still earn only that one.
            self._dirty.clear()
            async with self._reconcile_lock:
                try:
                    await self._reconcile_all()
                except Exception as e:
                    logger.warning("MCP server gateway reconcile failed: %s", e)

    async def _reconcile_all(self) -> None:
        """One round: read actual state, then apply the desired state in order."""
        async with async_session() as session:
            rows = await McpServer.all_by_fields(session, fields={"deleted_at": None})
        if self._disable_gateway:
            # There is no route to wait for, so a completed sync is the whole
            # projection of a live row.
            await self._mark_statuses(rows, errors={})
            return
        try:
            actual = await self._read_actual()
        except Exception as e:
            # No write may follow a read that failed: the round would be
            # computing from a state it does not know. The placeholder memory
            # is left as it was, since nothing was written either.
            logger.warning(
                "MCP server gateway round skipped, could not read the gateway: %s", e
            )
            return
        live = [row for row in rows if row.state != McpServerStateEnum.DISABLED]
        live_names = {mcp_server_ingress_name(row.id) for row in live}
        orphans = [name for name in actual.ingress_names if name not in live_names]
        placeholders = self._placeholder_names(orphans, live_names)
        errors: Dict[int, str] = {}
        if not await self._phase_rules(live, placeholders, errors):
            # No rule, no route change: an Ingress written or removed ahead of
            # its rule is the one ordering this controller exists to keep.
            await self._mark_statuses(rows, errors)
            return
        self._remember_placeholders(orphans, live_names, placeholders)
        await self._phase_registries(live, errors)
        await self._phase_ingresses(live, live_names, errors)
        await self._mark_statuses(rows, errors)

    async def _read_actual(self) -> _Actual:
        """The Ingresses and the provider rules the gateway holds right now."""
        ingress_names = await list_mcp_server_ingresses(
            namespace=self._config.get_namespace(),
            networking_api=self._networking_api,
        )
        rule_names: List[str] = []
        spec = await self._read_provider_plugin()
        if spec is not None:
            for rule in spec.matchRules or []:
                for ingress in rule.ingress or []:
                    # The rule key is qualified with the resource namespace
                    # when it differs from the gateway's; the Ingress list is
                    # not, so compare on the bare name.
                    rule_names.append(ingress.rsplit("/", 1)[-1])
        logger.debug(
            "MCP server gateway round: %d ingresses listed, %d rules in the CR",
            len(ingress_names),
            len(rule_names),
        )
        return _Actual(ingress_names=ingress_names, rule_names=rule_names)

    async def _read_provider_plugin(self) -> Optional[WasmPluginSpec]:
        try:
            data = await self._extensions_api.get_wasmplugin(
                namespace=self._gateway_namespace, name=mcp_provider_name
            )
        except k8s_client.ApiException as e:
            if e.status == 404:
                return None
            raise
        return WasmPlugin.model_validate(data).spec

    def _placeholder_names(self, orphans: List[str], live_names: Set[str]) -> List[str]:
        """The Ingress names that get a placeholder rule this round.

        An orphan always does: its Ingress is still listed and no live row
        explains it. A name remembered from an earlier round keeps its turn
        while its grace lasts and its row has not come back. Sorted, so the
        rendered CR is stable from one round to the next.
        """
        names = set(orphans)
        for name, remaining in self._placeholders.items():
            if name not in live_names and remaining > 0:
                names.add(name)
        return sorted(names)

    def _remember_placeholders(
        self, orphans: List[str], live_names: Set[str], written: List[str]
    ) -> None:
        """Record what the next round owes, once the CR write has succeeded.

        An orphan's Ingress is deleted this round, so its placeholder is owed
        its grace from here. A name that has just used its grace is forgotten.
        A row that is live again owes nothing.
        """
        for name in written:
            if name in orphans:
                self._placeholders[name] = _PLACEHOLDER_GRACE_ROUNDS
            else:
                remaining = self._placeholders.get(name, 0) - 1
                if remaining > 0:
                    self._placeholders[name] = remaining
                else:
                    self._placeholders.pop(name, None)
        for name in list(self._placeholders):
            if name in live_names:
                del self._placeholders[name]

    async def _phase_rules(
        self, live: List[McpServer], placeholders: List[str], errors: Dict[int, str]
    ) -> bool:
        """Write the mcp-provider CR: every live rule and every placeholder.

        The one shared object every route depends on, so it goes first and a
        failure here stops the round: every live server is recorded as failed
        and no route is touched until a round writes the rules again.
        """
        try:
            await self._ensure_mcp_provider_rules(live, placeholders)
            return True
        except Exception as e:
            logger.exception("Failed to write the MCP provider rules: %s", e)
            for server in live:
                errors[server.id] = f"gateway reconcile failed: {e}"
            return False

    async def _phase_registries(
        self, live: List[McpServer], errors: Dict[int, str]
    ) -> None:
        """Make the bridge's ``mcp-server-*`` entries match the live servers.

        A failure leaves every governed server without the backend its
        Ingress would route to, so those are recorded and their Ingresses wait;
        a delegated server is reached on the control plane's own registry and
        is not affected.
        """
        try:
            await ensure_mcp_server_registries(
                servers=live,
                namespace=self._gateway_namespace,
                higress_api=self._higress_api,
            )
        except Exception as e:
            logger.exception("Failed to write the MCP server registries: %s", e)
            for server in live:
                if server.authz != McpServerAuthzEnum.DELEGATED:
                    errors.setdefault(server.id, f"gateway reconcile failed: {e}")

    async def _phase_ingresses(
        self, live: List[McpServer], live_names: Set[str], errors: Dict[int, str]
    ) -> None:
        """Write the live Ingresses, then delete the orphan ones.

        A server whose rule or registry failed this round keeps whatever
        Ingress it had: a route to a missing backend or without its rule is
        worse than a stale route, and the next round writes it once the
        earlier phase succeeds. One server's failure is that server's alone.
        The orphans go last, with their placeholders already in the CR.
        """
        for server in sorted(live, key=lambda s: s.id or 0):
            if server.id in errors:
                continue
            try:
                await self._ensure_ingress(server)
            except Exception as e:
                logger.exception(
                    "Failed to write the Ingress for MCP server %s: %s", server.id, e
                )
                errors[server.id] = f"gateway reconcile failed: {e}"
        deleted = await cleanup_mcp_server_ingresses(
            namespace=self._config.get_namespace(),
            expected_names=sorted(live_names),
            networking_api=self._networking_api,
        )
        if deleted:
            logger.info("Retired orphaned MCP server ingresses: %s", ", ".join(deleted))

    async def _mark_statuses(
        self, rows: List[McpServer], errors: Dict[int, str]
    ) -> None:
        """Project the round onto every row, writing only what changed.

        A disabled row is Disabled whatever the gateway did: it has no route
        and no hub entry. A live row is Ready or NotReady per its sync once
        its route is in place, and Error naming the failure when a phase
        failed for it.
        """
        for server in sorted(rows, key=lambda s: s.id or 0):
            if server.state == McpServerStateEnum.DISABLED:
                await self._mark_status(
                    server, McpServerStatusEnum.DISABLED, None, None
                )
                continue
            message = errors.get(server.id)
            await self._mark_status(
                server,
                *mcp_status_after_gateway(
                    state=server.state,
                    status=server.status,
                    status_reason=server.status_reason,
                    status_message=server.status_message,
                    last_synced_at=server.last_synced_at,
                    gateway_ok=message is None,
                    message=message,
                ),
            )

    async def _owner_name(self, owner_principal_id: int) -> str:
        async with async_session() as session:
            owner = await Principal.one_by_id(session, owner_principal_id)
        return getattr(owner, "name", None) or "default"

    def _qualified_name(self, ingress_name: str) -> str:
        """The Ingress name as a WasmPlugin match rule stores it.

        Higress qualifies the name with the resource namespace when the
        Ingresses live outside the gateway's own; an unqualified key would
        match nothing there.
        """
        namespace = self._config.get_namespace()
        prefix = "" if namespace == self._gateway_namespace else f"{namespace}/"
        return f"{prefix}{ingress_name}"

    async def _ensure_ingress(self, server: McpServer) -> None:
        """Write one live server's Ingress; its rule and registry already exist."""
        delegated = server.authz == McpServerAuthzEnum.DELEGATED
        owner_name = await self._owner_name(server.owner_principal_id)
        if delegated:
            # The server is the control plane, reached on the same backend the
            # mirror ingress uses; its endpoint_url is the public URL and
            # would loop back through the gateway. That backend is already
            # registered, so there is no registry of its own.
            registry = get_gpustack_higress_registry(self._config)
        else:
            registry = mcp_server_registry(server)
        await ensure_mcp_server_ingress(
            ingress_name=mcp_server_ingress_name(server.id),
            ingress_class_name=self._config.gateway_ingress_class,
            namespace=self._config.get_namespace(),
            server=server,
            public_path=mcp_server_public_path(owner_name, server.slug),
            # The hub's spelling of this server is what its Ingress matches the
            # router's asserted header on: from a hub call's tool name, or
            # derived by the router from the public path above.
            hub_namespace=mcp_hub_tool_namespace(owner_name, server.slug),
            registry=registry,
            event_type=EventType.UPDATED,
            networking_api=self._networking_api,
            # The control plane checks Host against its trusted hosts, so a
            # registry name rewritten in would fail that check.
            preserve_downstream_host=delegated,
        )

    async def _ensure_mcp_provider_rules(
        self, servers: List[McpServer], placeholders: List[str]
    ) -> None:
        """Rewrite the whole mcp-provider CR from the live rows and the orphans.

        The CR is one object, so a per-server diff would have to read the live
        rules and splice one in; recomputing the full rule set is the same
        read-modify-write with nothing to get wrong on the splice, and it is
        what lets a rule disappear exactly when its Ingress does.
        ``ensure_wasm_plugin`` diffs the result, so an unchanged set costs no
        write.
        """
        warn_delegated_mcp_unsupported(
            any(s.authz == McpServerAuthzEnum.DELEGATED for s in servers)
        )
        rules = []
        for server in sorted(servers, key=lambda s: s.id or 0):
            if server.authz == McpServerAuthzEnum.DELEGATED:
                config = delegated_mcp_provider_rule()
            else:
                config = {
                    "auth": _mcp_provider_auth(server.auth),
                    "tools": await self._mcp_provider_tools(server),
                }
            # The server's own endpoint path is the plugin's to apply once
            # its route is matched; a root endpoint has none and the key is
            # left out rather than rendered as null.
            upstream_path = mcp_server_upstream_path(server.endpoint_url)
            if upstream_path:
                config["upstream_path"] = upstream_path
            rules.append(
                (self._qualified_name(mcp_server_ingress_name(server.id)), config)
            )
        for name in placeholders:
            rules.append((self._qualified_name(name), dict(_RETIRED_SERVER_RULE)))
        expected = mcp_provider_plugin(self._config, rules)

        def spec_diff(current_spec: Optional[WasmPluginSpec]) -> WasmPluginSpec:
            # An absent CR is created from the full expected spec; a present
            # one is replaced wholesale because every rule here is derived
            # from the rows and the Ingress list of this round.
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
        reach the CR on the next round, since a tool write does not itself
        emit a server event.
        """
        from gpustack.server.mcp_tool_service import provider_tool_table

        async with async_session() as session:
            return await provider_tool_table(session, server)

    async def _mark_status(
        self,
        server: McpServer,
        status: McpServerStatusEnum,
        reason: Optional[McpServerStatusReasonEnum],
        message: Optional[str],
    ) -> None:
        """Record the reconcile outcome, writing only when it changed."""
        if (
            server.status == status
            and server.status_reason == reason
            and (server.status_message or None) == (message or None)
        ):
            return
        try:
            async with async_session() as session:
                fresh = await McpServer.one_by_id(session, server.id)
                if fresh is None or fresh.deleted_at is not None:
                    return
                if (
                    fresh.status == status
                    and fresh.status_reason == reason
                    and (fresh.status_message or None) == (message or None)
                ):
                    return
                fresh.status = status
                fresh.status_reason = reason
                fresh.status_message = message
                # Through ActiveRecord so the commit publishes the change to
                # watchers; the write is diffed above, so the resulting event
                # marks the fleet dirty and the round it earns finds nothing
                # left to do.
                await fresh.update(session, auto_commit=True)
        except Exception as e:
            logger.warning(
                "Could not record status %s for MCP server %s: %s",
                status.value,
                server.id,
                e,
            )
