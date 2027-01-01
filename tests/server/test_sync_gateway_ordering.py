"""The ingress write's position in the per-route gateway reconcile.

The route must never serve weighted_clusters while the LB finisher
rewrites the body: on teardown the ingress goes FIRST (traffic then
falls through to the server's retryable 503 for a route with no ACTIVE
target), ahead of the plugins stripping the LB rule and deleting the
cluster_header EnvoyFilter; on create/update the ingress goes LAST,
after the rule and the filter are written.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from gpustack.schemas.config import GatewayModeEnum
from gpustack.schemas.model_routes import ModelRoute
from gpustack.server.bus import Event, EventType
from gpustack.server.controllers import sync_gateway


def _route():
    return ModelRoute(
        id=7,
        name="r",
        owner_principal_id=1,
        generic_proxy=False,
        categories=[],
    )


def _destinations():
    return [(100, "m", SimpleNamespace())]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "event_type, fresh_route, destinations, fallback_destinations, expected_order",
    [
        # Route deleted: the ingress is removed before the plugins strip
        # the rule and delete the filter.
        (EventType.DELETED, None, [], [], ["ingress", "dispatch"]),
        # A delete that fired after the event was queued reads as DELETED.
        (EventType.UPDATED, None, [], [], ["ingress", "dispatch"]),
        # No usable destination left (e.g. targets revalidating): same
        # teardown order even though the route row survives.
        (EventType.UPDATED, _route(), [], [], ["ingress", "dispatch"]),
        # Serving route: the rule and filter are written before the
        # ingress can serve.
        (
            EventType.UPDATED,
            _route(),
            _destinations(),
            [],
            ["dispatch", "ingress"],
        ),
        # Only fallback destinations: the main ingress survives on the
        # fallback copy, so this is an update, not a teardown.
        (
            EventType.UPDATED,
            _route(),
            [],
            _destinations(),
            ["dispatch", "ingress"],
        ),
    ],
)
async def test_ingress_write_order_by_direction(
    event_type, fresh_route, destinations, fallback_destinations, expected_order
):
    cfg = SimpleNamespace(
        gateway_namespace="higress-system",
        gateway_ingress_class="higress",
        gateway_mode=GatewayModeEnum.embedded,
        get_namespace=lambda: "gpustack",
    )
    route = _route()
    calls = []

    def _record(name):
        async def _side_effect(*args, **kwargs):
            calls.append(name)

        return _side_effect

    with (
        patch(
            "gpustack.server.controllers.ModelRoute.one_by_id",
            AsyncMock(return_value=fresh_route),
        ),
        patch(
            "gpustack.server.controllers.calculate_destinations",
            AsyncMock(return_value=(destinations, fallback_destinations)),
        ),
        patch(
            "gpustack.server.controllers.Principal.one_by_id",
            AsyncMock(return_value=None),
        ),
        patch(
            "gpustack.server.controllers.effective_route_name",
            return_value="org/r",
        ),
        patch(
            "gpustack.server.controllers.refresh_decision_image_input",
            AsyncMock(),
        ),
        patch(
            "gpustack.server.controllers.dispatch_route_reconcile",
            AsyncMock(side_effect=_record("dispatch")),
        ),
        patch(
            "gpustack.server.controllers.mcp_handler.ensure_model_ingress",
            AsyncMock(side_effect=_record("ingress")),
        ) as ensure_ingress,
        patch(
            "gpustack.server.controllers.mcp_handler.add_model_ingress_destinations",
            AsyncMock(),
        ),
        patch(
            "gpustack.server.controllers.ensure_route_generic_proxy_router_config",
            AsyncMock(),
        ),
    ):
        await sync_gateway(
            session=None,
            event=Event(type=event_type, data=route),
            cfg=cfg,
            model_route=route,
            networking_api=None,
            extensions_api=None,
            istio_networking_api=None,
        )

    assert calls == expected_order
    # Exactly one ingress write per pass, carrying the effective
    # destinations (the fallback copy when the main list is empty).
    assert ensure_ingress.await_count == 1
    kwargs = ensure_ingress.await_args.kwargs
    assert kwargs["destinations"] == (
        destinations if len(destinations) > 0 else fallback_destinations
    )
    expected_event_type = EventType.DELETED if fresh_route is None else event_type
    assert kwargs["event_type"] == expected_event_type


class _NamespaceAwareGatewayStore:
    """In-memory K8s API double keyed by ``(namespace, name)`` across
    Ingress, WasmPlugin, and EnvoyFilter resources."""

    def __init__(self, *, with_mapper_cr: bool = True):
        from gpustack.gateway.client.extensions_higress_io_v1_api import WasmPluginSpec
        from gpustack.gateway.labels_annotations import managed_labels

        self.ingresses = {}
        self.envoy_filters = {}
        self.wasm_plugins = {}
        self.ingress_creates = []
        self.ingress_replaces = []
        self.filter_events = []
        if with_mapper_cr:
            self.wasm_plugins[("higress-system", "gpustack-model-mapper")] = {
                "metadata": {
                    "name": "gpustack-model-mapper",
                    "namespace": "higress-system",
                    "labels": dict(managed_labels),
                    "resourceVersion": "1",
                },
                "spec": WasmPluginSpec(matchRules=[]).model_dump(exclude_none=True),
            }

    async def read_namespaced_ingress(self, name, namespace):
        from kubernetes_asyncio.client import ApiException

        key = (namespace, name)
        if key not in self.ingresses:
            raise ApiException(status=404, reason="not found")
        return self.ingresses[key]

    async def create_namespaced_ingress(self, namespace, body):
        key = (namespace, body.metadata.name)
        self.ingresses[key] = body
        # Snapshot WasmPlugin and EnvoyFilter state at the exact instant the
        # model Ingress is created.
        mapper = self.wasm_plugins.get(("higress-system", "gpustack-model-mapper"))
        mapper_rules = list((mapper or {}).get("spec", {}).get("matchRules") or [])
        self.ingress_creates.append(
            {
                "key": key,
                "mapper_rules": mapper_rules,
                "envoy_filters": set(self.envoy_filters.keys()),
            }
        )
        return body

    async def replace_namespaced_ingress(self, name, namespace, body):
        key = (namespace, name)
        self.ingresses[key] = body
        self.ingress_replaces.append(key)
        return body

    async def delete_namespaced_ingress(self, name, namespace):
        from kubernetes_asyncio.client import ApiException

        key = (namespace, name)
        if key not in self.ingresses:
            raise ApiException(status=404, reason="not found")
        self.ingresses.pop(key, None)

    async def get_wasmplugin(self, namespace, name):
        from kubernetes_asyncio.client import ApiException

        key = (namespace, name)
        if key not in self.wasm_plugins:
            raise ApiException(status=404, reason="not found")
        return self.wasm_plugins[key]

    async def create_wasmplugin(self, namespace, body):
        dumped = body.model_dump(exclude_none=True)
        self.wasm_plugins[(namespace, dumped["metadata"]["name"])] = dumped
        return dumped

    async def edit_wasmplugin(self, namespace, name, body):
        dumped = body.model_dump(exclude_none=True)
        self.wasm_plugins[(namespace, name)] = dumped
        return dumped

    async def get_envoyfilter(self, namespace, name):
        from kubernetes_asyncio.client import ApiException

        key = (namespace, name)
        if key not in self.envoy_filters:
            raise ApiException(status=404, reason="not found")
        return self.envoy_filters[key]

    async def create_envoyfilter(self, namespace, body):
        from kubernetes_asyncio.client import ApiException

        dumped = body.model_dump(exclude_none=True)
        key = (namespace, dumped["metadata"]["name"])
        if key in self.envoy_filters:
            raise ApiException(status=409, reason="already exists")
        self.envoy_filters[key] = dumped
        self.filter_events.append(("create", key))
        return dumped

    async def edit_envoyfilter(self, namespace, name, body):
        dumped = body.model_dump(exclude_none=True)
        key = (namespace, name)
        self.envoy_filters[key] = dumped
        self.filter_events.append(("edit", key))
        return dumped

    async def delete_envoyfilter(self, namespace, name):
        from kubernetes_asyncio.client import ApiException

        key = (namespace, name)
        if key not in self.envoy_filters:
            raise ApiException(status=404, reason="not found")
        self.envoy_filters.pop(key, None)
        self.filter_events.append(("delete", key))


def _make_gateway_cfg():
    return SimpleNamespace(
        gateway_namespace="higress-system",
        gateway_ingress_class="higress",
        gateway_mode=GatewayModeEnum.external,
        gateway_plugin={},
        gateway_plugin_server_url=None,
        get_namespace=lambda: "gpustack",
    )


def _make_registry(service_name: str = "model-1-1.static"):
    return SimpleNamespace(
        get_service_name=lambda: service_name,
        get_service_name_with_port=lambda: f"{service_name}:80",
    )


async def _run_two_pass_sync(store, route, cfg, destinations, scheduled):
    await sync_gateway(
        session=None,
        event=Event(type=EventType.UPDATED, data=route),
        cfg=cfg,
        model_route=route,
        networking_api=store,
        extensions_api=store,
        istio_networking_api=store,
        schedule_reconcile=lambda rid, delay: scheduled.append((rid, delay)),
    )


@pytest.mark.asyncio
async def test_sync_gateway_two_pass_creates_ingress_before_deferred_envoy_filter(
    monkeypatch,
):
    # End-to-end 0 -> 1 single-replica restoration across distinct resource
    # ("gpustack") and gateway ("higress-system") namespaces using real
    # RouteArtifactCollector, ensure_wasm_plugin, add_model_ingress_destinations,
    # ensure_model_ingress, LBPlugin, and FallbackPlugin:
    # - Pass 1 flushes the WasmPlugin candidate rule, keeps EnvoyFilter absent,
    #   and creates the model Ingress immediately (so weighted_clusters serves
    #   traffic with zero 503 NC even if RDS beats ECDS).
    # - Pass 2 after the 3s settle window installs the cluster_header
    #   EnvoyFilter without rewriting the already-equal model Ingress.
    from gpustack.gateway import utils as gateway_utils
    from gpustack.routes.plugins.fallback.plugin import FallbackPlugin
    from gpustack.routes.plugins.lb import reconciler as rec
    from gpustack.routes.plugins.lb.plugin import LBPlugin

    monkeypatch.setattr(rec, "_PENDING_ENVOY_FILTER_DEADLINES", {})
    mono = {"t": 2000.0}
    monkeypatch.setattr(rec.time, "monotonic", lambda: mono["t"])

    store = _NamespaceAwareGatewayStore(with_mapper_cr=True)
    route = _route()
    cfg = _make_gateway_cfg()
    scheduled = []
    destinations = [(100, "qwen", _make_registry("model-1-1.static"))]
    ingress_key = ("gpustack", "ai-route-route-7.internal")
    filter_key = ("higress-system", rec.envoy_filter_name("ai-route-route-7.internal"))
    anchor = SimpleNamespace(hostname="", tls=None, tls_protocol_annotations={})

    async def fake_dispatch(ctx):
        for plugin in (LBPlugin(), FallbackPlugin()):
            await plugin.reconcile_route(ctx)
        await ctx.collector.flush(ctx.cfg, ctx.extensions_api)

    async def fake_render(session, r):
        return rec.RenderedRoute(
            [
                {
                    "cluster": "outbound|80||model-1-1.static",
                    "targetId": "1",
                    "kind": "instance",
                    "modelName": "qwen",
                }
            ],
            {"1": {"*": "qwen"}},
            [],
        )

    with (
        patch(
            "gpustack.server.controllers.ModelRoute.one_by_id",
            AsyncMock(return_value=route),
        ),
        patch(
            "gpustack.server.controllers.calculate_destinations",
            AsyncMock(return_value=(destinations, [])),
        ),
        patch(
            "gpustack.server.controllers.Principal.one_by_id",
            AsyncMock(return_value=None),
        ),
        patch(
            "gpustack.server.controllers.effective_route_name",
            return_value="qwen",
        ),
        patch(
            "gpustack.server.controllers.refresh_decision_image_input",
            AsyncMock(),
        ),
        patch(
            "gpustack.server.controllers.dispatch_route_reconcile",
            side_effect=fake_dispatch,
        ),
        patch(
            "gpustack.server.controllers.ensure_route_generic_proxy_router_config",
            AsyncMock(),
        ),
        patch.object(LBPlugin, "refresh_lb_mode", AsyncMock()),
        patch.object(
            gateway_utils, "mirror_from_anchor_ingress", AsyncMock(return_value=anchor)
        ),
        patch.object(rec.ModelRoute, "one_by_id", AsyncMock(return_value=route)),
        patch.object(rec.ModelRouteTarget, "all_by_field", AsyncMock(return_value=[])),
        patch.object(rec, "render_route", side_effect=fake_render),
    ):
        # Pass 1: Ingress is created immediately with WasmPlugin rule already
        # flushed and EnvoyFilter intentionally absent.
        await _run_two_pass_sync(store, route, cfg, destinations, scheduled)
        assert len(store.ingress_creates) == 1
        snap = store.ingress_creates[0]
        assert snap["key"] == ingress_key
        assert snap["envoy_filters"] == set()
        assert len(snap["mapper_rules"]) == 1
        assert snap["mapper_rules"][0]["ingress"] == [
            "gpustack/ai-route-route-7.internal"
        ]
        assert filter_key not in store.envoy_filters
        assert scheduled == [(7, pytest.approx(3.0))]

        # Pass 2: after settle window, EnvoyFilter is created in
        # higress-system and the already-equal Ingress is not rewritten.
        mono["t"] = 2003.0
        scheduled.clear()
        await _run_two_pass_sync(store, route, cfg, destinations, scheduled)
        assert filter_key in store.envoy_filters
        assert store.ingress_replaces == []
        assert scheduled == []


@pytest.mark.asyncio
async def test_sync_gateway_handles_missing_mapper_cr_and_stale_envoy_filter(
    monkeypatch,
):
    # Two failure-mode integration checks through real sync_gateway +
    # ensure_wasm_plugin + add_model_ingress_destinations + ensure_model_ingress:
    # 1. Missing gpustack-model-mapper CR: Ingress serves via weighted_clusters
    #    and cluster_header EnvoyFilter is never created.
    # 2. Stale EnvoyFilter left behind by partial 1 -> 0 teardown (Ingress 404):
    #    Pass 1 removes the stale filter before creating the Ingress, and Pass 2
    #    re-installs it after the 3s settle window.
    from gpustack.gateway import utils as gateway_utils
    from gpustack.routes.plugins.fallback.plugin import FallbackPlugin
    from gpustack.routes.plugins.lb import reconciler as rec
    from gpustack.routes.plugins.lb.plugin import LBPlugin

    monkeypatch.setattr(rec, "_PENDING_ENVOY_FILTER_DEADLINES", {})
    mono = {"t": 3000.0}
    monkeypatch.setattr(rec.time, "monotonic", lambda: mono["t"])

    route = _route()
    cfg = _make_gateway_cfg()
    destinations = [(100, "qwen", _make_registry("model-1-1.static"))]
    filter_key = ("higress-system", rec.envoy_filter_name("ai-route-route-7.internal"))
    anchor = SimpleNamespace(hostname="", tls=None, tls_protocol_annotations={})

    async def fake_dispatch(ctx):
        for plugin in (LBPlugin(), FallbackPlugin()):
            await plugin.reconcile_route(ctx)
        await ctx.collector.flush(ctx.cfg, ctx.extensions_api)

    async def fake_render(session, r):
        return rec.RenderedRoute(
            [
                {
                    "cluster": "outbound|80||model-1-1.static",
                    "targetId": "1",
                    "kind": "instance",
                    "modelName": "qwen",
                }
            ],
            {"1": {"*": "qwen"}},
            [],
        )

    with (
        patch(
            "gpustack.server.controllers.ModelRoute.one_by_id",
            AsyncMock(return_value=route),
        ),
        patch(
            "gpustack.server.controllers.calculate_destinations",
            AsyncMock(return_value=(destinations, [])),
        ),
        patch(
            "gpustack.server.controllers.Principal.one_by_id",
            AsyncMock(return_value=None),
        ),
        patch(
            "gpustack.server.controllers.effective_route_name",
            return_value="qwen",
        ),
        patch(
            "gpustack.server.controllers.refresh_decision_image_input",
            AsyncMock(),
        ),
        patch(
            "gpustack.server.controllers.dispatch_route_reconcile",
            side_effect=fake_dispatch,
        ),
        patch(
            "gpustack.server.controllers.ensure_route_generic_proxy_router_config",
            AsyncMock(),
        ),
        patch.object(LBPlugin, "refresh_lb_mode", AsyncMock()),
        patch.object(
            gateway_utils, "mirror_from_anchor_ingress", AsyncMock(return_value=anchor)
        ),
        patch.object(rec.ModelRoute, "one_by_id", AsyncMock(return_value=route)),
        patch.object(rec.ModelRouteTarget, "all_by_field", AsyncMock(return_value=[])),
        patch.object(rec, "render_route", side_effect=fake_render),
    ):
        # Case 1: missing gpustack-model-mapper CR.
        missing_store = _NamespaceAwareGatewayStore(with_mapper_cr=False)
        scheduled = []
        await _run_two_pass_sync(missing_store, route, cfg, destinations, scheduled)
        assert ("gpustack", "ai-route-route-7.internal") in missing_store.ingresses
        assert filter_key not in missing_store.envoy_filters
        assert scheduled == []

        # Case 2: stale EnvoyFilter survives partial teardown while Ingress is 404.
        stale_store = _NamespaceAwareGatewayStore(with_mapper_cr=True)
        stale_store.envoy_filters[filter_key] = rec.lb_route_envoy_filter(
            name=filter_key[1],
            namespace=filter_key[0],
            route_name="gpustack/ai-route-route-7.internal",
            ingress_name="ai-route-route-7.internal",
            reselect=False,
        ).model_dump(exclude_none=True)
        scheduled = []
        await _run_two_pass_sync(stale_store, route, cfg, destinations, scheduled)
        assert stale_store.ingress_creates[0]["envoy_filters"] == set()
        assert stale_store.filter_events == [("delete", filter_key)]
        assert scheduled == [(7, pytest.approx(3.0))]

        mono["t"] = 3003.0
        scheduled.clear()
        await _run_two_pass_sync(stale_store, route, cfg, destinations, scheduled)
        assert filter_key in stale_store.envoy_filters
        assert stale_store.filter_events[-1] == ("create", filter_key)
        assert scheduled == []


@pytest.mark.asyncio
async def test_sync_gateway_skips_even_weight_prewrite_while_envoy_filter_deferred(
    monkeypatch,
):
    # During the 3s settle window while cluster_header EnvoyFilter is absent,
    # a mid-window route change (adding a provider target or replacing the
    # single instance A -> B) must NOT let add_model_ingress_destinations
    # overwrite the live Ingress with 50/50 even weights ahead of dispatch.
    from gpustack.gateway import utils as gateway_utils
    from gpustack.routes.plugins.fallback.plugin import FallbackPlugin
    from gpustack.routes.plugins.lb import reconciler as rec
    from gpustack.routes.plugins.lb.plugin import LBPlugin

    monkeypatch.setattr(rec, "_PENDING_ENVOY_FILTER_DEADLINES", {})
    mono = {"t": 4000.0}
    monkeypatch.setattr(rec.time, "monotonic", lambda: mono["t"])

    store = _NamespaceAwareGatewayStore(with_mapper_cr=True)
    route = _route()
    cfg = _make_gateway_cfg()
    scheduled = []
    ingress_key = ("gpustack", "ai-route-route-7.internal")
    filter_key = ("higress-system", rec.envoy_filter_name("ai-route-route-7.internal"))
    anchor = SimpleNamespace(hostname="", tls=None, tls_protocol_annotations={})

    state = {
        "destinations": [(100, "qwen", _make_registry("model-1-1.static"))],
        "candidates": [
            {
                "cluster": "outbound|80||model-1-1.static",
                "targetId": "1",
                "kind": "instance",
                "modelName": "qwen",
            }
        ],
    }

    async def fake_dispatch(ctx):
        for plugin in (LBPlugin(), FallbackPlugin()):
            await plugin.reconcile_route(ctx)
        await ctx.collector.flush(ctx.cfg, ctx.extensions_api)

    async def fake_render(session, r):
        return rec.RenderedRoute(
            list(state["candidates"]),
            {"1": {"*": "qwen"}},
            [],
        )

    async def fake_calc(*args, **kwargs):
        return (list(state["destinations"]), [])

    with (
        patch(
            "gpustack.server.controllers.ModelRoute.one_by_id",
            AsyncMock(return_value=route),
        ),
        patch(
            "gpustack.server.controllers.calculate_destinations",
            side_effect=fake_calc,
        ),
        patch(
            "gpustack.server.controllers.Principal.one_by_id",
            AsyncMock(return_value=None),
        ),
        patch(
            "gpustack.server.controllers.effective_route_name",
            return_value="qwen",
        ),
        patch(
            "gpustack.server.controllers.refresh_decision_image_input",
            AsyncMock(),
        ),
        patch(
            "gpustack.server.controllers.dispatch_route_reconcile",
            side_effect=fake_dispatch,
        ),
        patch(
            "gpustack.server.controllers.ensure_route_generic_proxy_router_config",
            AsyncMock(),
        ),
        patch.object(LBPlugin, "refresh_lb_mode", AsyncMock()),
        patch.object(
            gateway_utils, "mirror_from_anchor_ingress", AsyncMock(return_value=anchor)
        ),
        patch.object(rec.ModelRoute, "one_by_id", AsyncMock(return_value=route)),
        patch.object(rec.ModelRouteTarget, "all_by_field", AsyncMock(return_value=[])),
        patch.object(rec, "render_route", side_effect=fake_render),
    ):
        # Pass 1: 0 -> 1 creates Ingress (100% model-1-1) with deferred filter.
        await _run_two_pass_sync(store, route, cfg, state["destinations"], scheduled)
        assert filter_key not in store.envoy_filters
        assert rec.has_pending_deferred_envoy_filter(7)

        # Mid-window A -> B replacement at t=4001.0: add_model_ingress_destinations
        # must NOT write 50/50 dead-A / live-B; only ensure_model_ingress replaces
        # the Ingress directly to 100% model-1-2.
        mono["t"] = 4001.0
        state["destinations"] = [(100, "qwen", _make_registry("model-1-2.static"))]
        state["candidates"] = [
            {
                "cluster": "outbound|80||model-1-2.static",
                "targetId": "1",
                "kind": "instance",
                "modelName": "qwen",
            }
        ]
        replaces_written = []
        orig_replace = store.replace_namespaced_ingress

        async def track_replace(name, namespace, body):
            replaces_written.append(body.metadata.annotations["higress.io/destination"])
            return await orig_replace(name, namespace, body)

        store.replace_namespaced_ingress = track_replace
        await _run_two_pass_sync(store, route, cfg, state["destinations"], scheduled)
        assert replaces_written == ["100% model-1-2.static:80"]
        assert filter_key not in store.envoy_filters

        # Mid-window scale-up adding a provider target at t=4002.0:
        # add_model_ingress_destinations must NOT prewrite 50/50 before
        # EnvoyFilter is installed; dispatch installs the EnvoyFilter first,
        # and then ensure_model_ingress settles the exact 99/1 weights.
        mono["t"] = 4002.0
        state["destinations"] = [
            (99, "qwen", _make_registry("model-1-2.static")),
            (1, "gpt-4o", _make_registry("provider-2.dns")),
        ]
        state["candidates"] = [
            {
                "cluster": "outbound|80||model-1-2.static",
                "targetId": "1",
                "kind": "instance",
                "modelName": "qwen",
            },
            {
                "cluster": "outbound|443||provider-2.dns",
                "targetId": "2",
                "kind": "provider",
                "modelName": "gpt-4o",
            },
        ]
        replaces_written.clear()
        filter_present_at_replace = []

        async def track_replace_with_filter(name, namespace, body):
            filter_present_at_replace.append(filter_key in store.envoy_filters)
            replaces_written.append(body.metadata.annotations["higress.io/destination"])
            return await orig_replace(name, namespace, body)

        store.replace_namespaced_ingress = track_replace_with_filter
        await _run_two_pass_sync(store, route, cfg, state["destinations"], scheduled)
        assert filter_present_at_replace == [True]
        assert replaces_written == ["99% model-1-2.static:80\n1% provider-2.dns:80"]
        assert ingress_key in store.ingresses
        assert not rec.has_pending_deferred_envoy_filter(7)
