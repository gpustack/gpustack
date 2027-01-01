"""The fallback route plugin: everything that puts failed traffic onto the
fallback path.

Three artifacts, all owned here:

1. the mapper CR's fallback ``modelMapping`` rules (declared on the shared
   rule collector under the ``mapper`` owner — the legacy inference in the
   collector recycles the pre-plugin rules of the same shape);
2. the fallback ingress (``<name>.fallback``), selected by the
   ``x-higress-fallback-from`` header matcher;
3. the fallback EnvoyFilter that rewrites a failed response onto the
   fallback path.

The destination computation itself is the framework's (``sync_gateway``
runs one ``calculate_destinations`` pass for everyone) and arrives via
``ctx.fallback_destinations``; what to do with it is this plugin's.
"""

from typing import Any, Dict, List, Optional

import logging

from gpustack.routes.plugins import (
    RoutePlugin,
    RouteReconcileContext,
    register_route_plugin,
)

# gpustack.gateway's package init imports this package, so anything under
# it (and gpustack.server, which reaches back here through controllers)
# is imported lazily at call time rather than at module import.
from gpustack.schemas.model_routes import ModelRouteTarget
from gpustack.server.route_observations.assignment import ASSIGNMENT_KEY

MAPPER_RULE_OWNER = "mapper"

logger = logging.getLogger(__name__)


async def _fallback_targets(ctx: RouteReconcileContext) -> List[ModelRouteTarget]:
    targets = await ModelRouteTarget.all_by_field(
        ctx.session, "route_id", ctx.model_route.id
    )
    return [
        target
        for target in targets
        if target.deleted_at is None and bool(target.fallback_status_codes)
    ]


def _ingress_prefix(ctx: RouteReconcileContext) -> str:
    """Higress qualifies an ingress name with ``<namespace>/`` when the
    ingress lives outside the gateway's own namespace."""
    if ctx.cfg.get_namespace() == ctx.cfg.gateway_namespace:
        return ""
    return f"{ctx.cfg.get_namespace()}/"


class FallbackPlugin(RoutePlugin):
    name = "fallback"
    # Only target writers can establish the boundary for attributing
    # metered reports. Preserve it across model sync and route meta edits.
    route_meta_keys = (ASSIGNMENT_KEY,)

    async def reconcile_route(self, ctx: RouteReconcileContext) -> None:
        from gpustack.routes.plugins.artifacts import RouteArtifactCollector

        collector = ctx.collector or RouteArtifactCollector()
        # Decided once per pass: the mapper rules and the fallback path
        # have to agree on which mode the route is in.
        lb_enabled = await self._lb_enabled(ctx)
        await self._declare_mapper_rules(ctx, collector, lb_enabled)
        await self._ensure_fallback_path(ctx, lb_enabled)
        if ctx.collector is None:
            await collector.flush(ctx.cfg, ctx.extensions_api)

    @staticmethod
    async def _lb_enabled(ctx: RouteReconcileContext) -> bool:
        from gpustack.routes.plugins.lb.gateway import lb_module_available
        from gpustack.routes.plugins.lb.reconciler import route_lb_enabled

        if ctx.event_is_delete or not lb_module_available(ctx.cfg):
            return False
        return await route_lb_enabled(ctx.cfg, ctx.session, ctx.model_route)

    async def _declare_mapper_rules(
        self,
        ctx: RouteReconcileContext,
        collector: Any,
        lb_enabled: Optional[bool] = None,
    ) -> None:
        """The mapper CR's fallback rules: on a fallback pass the model name
        must still resolve via modelMapping, and the rules dual-attach the
        main ingress (the main ingress may not exist when only a fallback
        model is set). Declared under the ``mapper`` owner so the collector
        recycles exactly the previous mapper rules. A delete event declares
        the strip instead — the main ingress is being removed, and nothing
        else would retire its rules before the startup cleanup pass."""
        from gpustack.gateway import utils as mcp_handler

        prefix = _ingress_prefix(ctx)
        full_ingress_name = f"{prefix}{ctx.ingress_name}"
        if ctx.event_is_delete:
            collector.set_rules(
                cr_name=mcp_handler.gpustack_model_mapper_name,
                owner=MAPPER_RULE_OWNER,
                ingresses=[full_ingress_name],
                rules=[],
            )
            return
        if lb_enabled is None:
            lb_enabled = await self._lb_enabled(ctx)
        if lb_enabled:
            # LB re-selection mode: fallback targets render as fallback-tier
            # candidates carrying their own modelMappers entries in the LB
            # rule, and the fallback ingress is reclaimed below -- so the
            # mapper's fallback rules would address an ingress that no
            # longer exists. Strip what an earlier pass declared.
            collector.set_rules(
                cr_name=mcp_handler.gpustack_model_mapper_name,
                owner=MAPPER_RULE_OWNER,
                ingresses=[full_ingress_name],
                rules=[],
            )
            return
        fallback_destinations = ctx.fallback_destinations or []
        fallback_model_name_to_registries: Dict[str, List[str]] = {}
        for _, model_name, registry in fallback_destinations:
            registries = fallback_model_name_to_registries.setdefault(model_name, [])
            registries.append(registry.get_service_name())

        main_model_name_to_registries: Dict[str, List[str]] = {}
        # No LB rule is active for this route (either the LB module is
        # unavailable or the route opted out), so the legacy main-path
        # modelMapping rule is the only rewrite — without it the upstream
        # sees the route name instead of the model name.
        for _, model_name, registry in ctx.destinations or []:
            registries = main_model_name_to_registries.setdefault(model_name, [])
            registries.append(registry.get_service_name())

        expected_rules = mcp_handler.get_expected_match_list(
            route_name=ctx.effective_name or ctx.model_route.name,
            ingress_prefix=prefix,
            ingress_name=ctx.ingress_name,
            fallback_model_name_to_registries=fallback_model_name_to_registries,
            model_name_to_registries=main_model_name_to_registries,
        )
        collector.set_rules(
            cr_name=mcp_handler.gpustack_model_mapper_name,
            owner=MAPPER_RULE_OWNER,
            # Everything the mapper attaches to this route hangs off the main
            # ingress (the fallback rules dual-attach it).
            ingresses=[full_ingress_name],
            rules=expected_rules,
        )

    async def _ensure_fallback_path(
        self, ctx: RouteReconcileContext, lb_enabled: Optional[bool] = None
    ) -> None:
        from gpustack.gateway import utils as mcp_handler
        from gpustack.server.replicas import cold_start
        from gpustack.server.bus import EventType

        # LB re-selection mode: with LB active on this route the redirected
        # request re-enters the route itself and gpustack-lb re-selects
        # within its candidate pool (fallback-declared targets render as a
        # fallback tier there). The fallback ingress is reclaimed — it
        # would otherwise still match x-higress-fallback-from and steal the
        # redirect. The redirect policy itself rides the LB reconciler's
        # per-route EnvoyFilter (gpustack-lb-<route>, together with the
        # cluster_header patch), so this plugin's legacy filter under the
        # bare route name is removed: two filters patching one route would
        # leave which custom_response wins undefined.
        if lb_enabled is None:
            lb_enabled = await self._lb_enabled(ctx)
        if lb_enabled:
            await mcp_handler.ensure_model_ingress(
                ingress_class_name=ctx.cfg.gateway_ingress_class,
                event_type=EventType.DELETED,
                ingress_name=mcp_handler.fallback_ingress_name(ctx.ingress_name),
                route_name=ctx.effective_name or ctx.model_route.name,
                namespace=ctx.cfg.get_namespace(),
                destinations=[],
                networking_api=ctx.networking_api,
                included_generic_route=False,
                included_proxy_route=ctx.model_route.generic_proxy,
            )
            # The DELETED path clears every managed filter named after
            # this route, which is exactly the legacy redirect filter; the
            # LB filter is prefixed gpustack-lb- and does not match.
            await mcp_handler.ensure_fallback_filter(
                event_type=EventType.DELETED,
                ingress_name=ctx.ingress_name,
                namespace=ctx.cfg.gateway_namespace,
                networking_istio_api=ctx.istio_networking_api,
            )
            return

        # The redirect must exist only when the fallback actually has a
        # place to go. A declared fallback target whose model is stopped
        # (or otherwise not ACTIVE) yields no fallback destination; with
        # the filter installed anyway, the redirected request has no
        # cluster to route to, fails with cluster_not_found (an empty
        # 503) and matches the redirect's own 5xx branch, looping until
        # max_internal_redirects while the route's retry policy replays
        # the body. The declaration lingers as a warning instead — one
        # per reconcile pass, and a pass only runs on a route/target/
        # model row change, so a parked fallback model does not spam it.
        declared_targets = [] if ctx.event_is_delete else await _fallback_targets(ctx)
        has_fallback = bool(declared_targets) and bool(ctx.fallback_destinations)
        if declared_targets and not has_fallback:
            logger.warning(
                "ModelRoute %s declares fallback status codes on %s but has no "
                "active fallback destination; the fallback path stays disabled "
                "until its target becomes ready",
                ctx.model_route.name,
                ", ".join(target.name for target in declared_targets),
            )
        fallback_status_codes = (
            sorted(
                {
                    code
                    for target in declared_targets
                    for code in (target.fallback_status_codes or [])
                }
            )
            if has_fallback
            else None
        )
        fallback_event_type = EventType.UPDATED if has_fallback else EventType.DELETED
        fallback_name = mcp_handler.fallback_ingress_name(ctx.ingress_name)
        await mcp_handler.ensure_model_ingress(
            ingress_class_name=ctx.cfg.gateway_ingress_class,
            event_type=fallback_event_type,
            ingress_name=fallback_name,
            route_name=ctx.effective_name or ctx.model_route.name,
            namespace=ctx.cfg.get_namespace(),
            destinations=ctx.fallback_destinations or [],
            networking_api=ctx.networking_api,
            included_generic_route=False,
            included_proxy_route=ctx.model_route.generic_proxy,
            extra_annotations=mcp_handler.higress_http_header_matcher(
                "exact", "x-higress-fallback-from", ctx.ingress_name
            ),
            retry_elsewhere=cold_start.may_ask_another_server(
                ctx.cfg, ctx.fallback_destinations or []
            ),
        )
        await mcp_handler.ensure_fallback_filter(
            event_type=fallback_event_type,
            ingress_name=ctx.ingress_name,
            namespace=ctx.cfg.gateway_namespace,
            networking_istio_api=ctx.istio_networking_api,
            fallback_status_codes=fallback_status_codes,
            route_name=f"{_ingress_prefix(ctx)}{ctx.ingress_name}",
        )


fallback_plugin = register_route_plugin(FallbackPlugin())
