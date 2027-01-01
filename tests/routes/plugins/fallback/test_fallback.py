"""The fallback plugin owns the whole fallback path: the mapper CR's
fallback rules (declared on the collector under the ``mapper`` owner, so
the LB rules on the same CR survive), the fallback ingress, and the
fallback EnvoyFilter."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from kubernetes_asyncio.client import ApiException

from gpustack.routes.plugins.fallback.plugin import fallback_plugin


class _Registry:
    def __init__(self, name):
        self.name = name

    def get_service_name(self):
        return self.name


class _Cfg:
    gateway_namespace = "higress-system"
    gateway_ingress_class = "higress"
    # the shape lb_module_available() reads; these tests run with the
    # bundled manifest, which resolves the module, so degraded-mode
    # tests monkeypatch lb_module_available directly
    gateway_plugin = {}
    gateway_plugin_server_url = None
    gateway_mode = "external"

    def get_namespace(self):
        return "gpustack"


class _Ctx:
    def __init__(
        self, route, fallback_destinations=None, delete=False, destinations=None
    ):
        self.cfg = _Cfg()
        self.session = None
        self.model_route = route
        self.ingress_name = "ai-route-route-1.internal"
        self.event_is_delete = delete
        self.extensions_api = object()
        self.istio_networking_api = object()
        self.collector = MagicMock()
        self.networking_api = object()
        self.effective_name = "org1/route"
        self.fallback_destinations = fallback_destinations or []
        self.destinations = destinations


def _route(fallback_codes=None):
    from gpustack.schemas.model_routes import (
        ModelRoute,
        ModelRouteTarget,
        TargetStateEnum,
    )

    target = ModelRouteTarget(
        id=1,
        name="t",
        route_id=1,
        route_name="r",
        state=TargetStateEnum.ACTIVE,
        fallback_status_codes=fallback_codes,
    )
    return ModelRoute(id=1, name="r", targets=0, ready_targets=0), target


async def _run(monkeypatch, targets, ctx, lb_enabled=False):
    ingress_calls = []
    filter_calls = []

    async def fake_ingress(**kwargs):
        ingress_calls.append(kwargs)

    async def fake_filter(**kwargs):
        filter_calls.append(kwargs)

    import gpustack.routes.plugins.fallback.plugin as plugin_mod
    import gpustack.routes.plugins.lb.reconciler as lb_rec

    monkeypatch.setattr(plugin_mod, "_fallback_targets", _has_targets(targets))

    async def fake_lb_enabled(cfg, session, model_route):
        return lb_enabled

    monkeypatch.setattr(lb_rec, "route_lb_enabled", fake_lb_enabled)
    with (
        patch(
            "gpustack.gateway.utils.ensure_model_ingress",
            side_effect=fake_ingress,
        ),
        patch(
            "gpustack.gateway.utils.ensure_fallback_filter",
            side_effect=fake_filter,
        ),
    ):
        await fallback_plugin.reconcile_route(ctx)
    return ingress_calls, filter_calls


def _has_targets(targets):
    async def inner(ctx):
        return [
            t
            for t in targets
            if t.fallback_status_codes and len(t.fallback_status_codes) > 0
        ]

    return inner


def _declarations(ctx):
    return ctx.collector.set_rules.call_args.kwargs


class TestMapperRuleDeclaration:
    @pytest.mark.asyncio
    async def test_fallback_rules_declared_under_mapper_owner(self, monkeypatch):
        route, target = _route(fallback_codes=["5xx"])
        ctx = _Ctx(
            route,
            fallback_destinations=[(1, "m1", _Registry("svc-a.static"))],
        )
        ingress_calls, _ = await _run(monkeypatch, [target], ctx)

        kwargs = _declarations(ctx)
        assert kwargs["cr_name"] == "gpustack-model-mapper"
        assert kwargs["owner"] == "mapper"
        assert kwargs["ingresses"] == ["gpustack/ai-route-route-1.internal"]
        # The expected fallback rule itself is delegated to
        # get_expected_match_list; what the plugin owns is the declaration.
        assert kwargs["rules"]  # non-empty when fallback destinations exist

    @pytest.mark.asyncio
    async def test_no_fallback_destinations_declares_strip(self, monkeypatch):
        route, target = _route()  # no fallback codes
        ctx = _Ctx(route, fallback_destinations=[])
        await _run(monkeypatch, [target], ctx)

        kwargs = _declarations(ctx)
        assert kwargs["rules"] == []

    @pytest.mark.asyncio
    async def test_degraded_mode_declares_main_path_mapping(self, monkeypatch):
        # With the LB module unavailable, the legacy per-route main-path
        # modelMapping rule is the only rewrite left — the mapper CR
        # must carry it or the upstream sees the route name.
        monkeypatch.setattr(
            "gpustack.routes.plugins.lb.gateway.lb_module_available",
            lambda cfg: False,
        )
        route, target = _route()
        ctx = _Ctx(
            route,
            fallback_destinations=[],
            destinations=[(1, "real-model", _Registry("svc-a.static"))],
        )
        await fallback_plugin._declare_mapper_rules(ctx, ctx.collector)

        kwargs = _declarations(ctx)
        rules = kwargs["rules"]
        assert len(rules) == 1
        assert rules[0].config == {"modelMapping": {"org1/route": "real-model"}}
        assert rules[0].ingress == ["gpustack/ai-route-route-1.internal"]
        assert rules[0].service == ["svc-a.static"]

    @pytest.mark.asyncio
    async def test_lb_disabled_route_declares_main_path_mapping(self, monkeypatch):
        # Opting a route out of LB while the LB module is available still
        # needs the legacy main-path modelMapping rule: no LB rule/rewrite
        # is active, so without it the upstream sees the route name.
        route, target = _route()
        ctx = _Ctx(
            route,
            fallback_destinations=[],
            destinations=[(1, "real-model", _Registry("svc-a.static"))],
        )
        await _run(monkeypatch, [target], ctx, lb_enabled=False)

        kwargs = _declarations(ctx)
        rules = kwargs["rules"]
        assert len(rules) == 1
        assert rules[0].config == {"modelMapping": {"org1/route": "real-model"}}
        assert rules[0].ingress == ["gpustack/ai-route-route-1.internal"]
        assert rules[0].service == ["svc-a.static"]

    @pytest.mark.asyncio
    async def test_lb_disabled_route_declares_rules_for_multiple_targets(
        self, monkeypatch
    ):
        route, target = _route()
        ctx = _Ctx(
            route,
            fallback_destinations=[],
            destinations=[
                (1, "model-a", _Registry("svc-a.static")),
                (2, "model-b", _Registry("svc-b.static")),
            ],
        )
        await _run(monkeypatch, [target], ctx, lb_enabled=False)

        rules = _declarations(ctx)["rules"]
        assert [rule.config for rule in rules] == [
            {"modelMapping": {"org1/route": "model-a"}},
            {"modelMapping": {"org1/route": "model-b"}},
        ]
        assert [rule.service for rule in rules] == [
            ["svc-a.static"],
            ["svc-b.static"],
        ]

    @pytest.mark.asyncio
    async def test_lb_disabled_route_declares_main_and_fallback_rules(
        self, monkeypatch
    ):
        route, target = _route(fallback_codes=["5xx"])
        ctx = _Ctx(
            route,
            fallback_destinations=[(1, "fallback-model", _Registry("svc-fb.static"))],
            destinations=[(1, "main-model", _Registry("svc-main.static"))],
        )
        await _run(monkeypatch, [target], ctx, lb_enabled=False)

        rules = _declarations(ctx)["rules"]
        by_model = {
            list(rule.config["modelMapping"].values())[0]: rule for rule in rules
        }
        assert by_model["main-model"].ingress == ["gpustack/ai-route-route-1.internal"]
        assert by_model["fallback-model"].ingress == [
            "gpustack/ai-route-route-1.internal",
            "gpustack/ai-route-route-1.fallback.internal",
        ]

    @pytest.mark.asyncio
    async def test_lb_toggle_on_off_on_strips_and_restores_mapper_rules(
        self, monkeypatch
    ):
        route, target = _route()
        destinations = [(1, "real-model", _Registry("svc-a.static"))]

        for lb_enabled, expect_rules in (
            (True, False),
            (False, True),
            (True, False),
        ):
            ctx = _Ctx(route, fallback_destinations=[], destinations=destinations)
            await _run(monkeypatch, [target], ctx, lb_enabled=lb_enabled)
            rules = _declarations(ctx)["rules"]
            assert bool(rules) is expect_rules
            if expect_rules:
                assert rules[0].config == {"modelMapping": {"org1/route": "real-model"}}

    @pytest.mark.asyncio
    async def test_degraded_mode_skips_self_mapping(self, monkeypatch):
        # A route whose model already answers to the route name needs no
        # rewrite rule even in degraded mode.
        monkeypatch.setattr(
            "gpustack.routes.plugins.lb.gateway.lb_module_available",
            lambda cfg: False,
        )
        route, target = _route()
        ctx = _Ctx(
            route,
            fallback_destinations=[],
            destinations=[(1, "org1/route", _Registry("svc-a.static"))],
        )
        await fallback_plugin._declare_mapper_rules(ctx, ctx.collector)

        kwargs = _declarations(ctx)
        assert kwargs["rules"] == []

    @pytest.mark.asyncio
    async def test_delete_event_strips_mapper_rules_even_with_fallback(self):
        # The main ingress is being removed with the route; re-declaring
        # its mapper rules would leave them stale on the CR until the
        # startup cleanup pass.
        route, target = _route(fallback_codes=["5xx"])
        ctx = _Ctx(
            route,
            fallback_destinations=[(1, "m1", _Registry("svc-a.static"))],
            delete=True,
        )
        await fallback_plugin._declare_mapper_rules(ctx, ctx.collector)

        kwargs = _declarations(ctx)
        assert kwargs["cr_name"] == "gpustack-model-mapper"
        assert kwargs["owner"] == "mapper"
        assert kwargs["ingresses"] == ["gpustack/ai-route-route-1.internal"]
        assert kwargs["rules"] == []


class TestFallbackIngressAndFilter:
    @pytest.mark.asyncio
    async def test_fallback_target_creates_ingress_and_filter(self, monkeypatch):
        route, target = _route(fallback_codes=["5xx"])
        ctx = _Ctx(route, fallback_destinations=[(1, "m1", _Registry("s.static"))])
        ingress_calls, filter_calls = await _run(monkeypatch, [target], ctx)

        (fallback_ingress,) = ingress_calls
        assert fallback_ingress["ingress_name"] == (
            "ai-route-route-1.fallback.internal"
        )
        assert fallback_ingress["route_name"] == "org1/route"
        assert fallback_ingress["extra_annotations"]
        (filter_call,) = filter_calls
        assert filter_call["ingress_name"] == "ai-route-route-1.internal"
        assert filter_call["fallback_status_codes"] == ["5xx"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("gateway_namespace", "expected_route"),
        [
            ("higress-system", "gpustack/ai-route-route-1.internal"),
            ("gpustack", "ai-route-route-1.internal"),
        ],
    )
    async def test_filter_addresses_the_route_the_gateway_serves(
        self, monkeypatch, gateway_namespace, expected_route
    ):
        # An EnvoyFilter only applies to workloads in its own namespace, and
        # Higress qualifies the Istio route name of an ingress that lives
        # outside the gateway namespace. The CR name and the
        # x-higress-fallback-from value stay bare: the fallback ingress
        # matches the header against the bare name.
        monkeypatch.setattr(_Cfg, "gateway_namespace", gateway_namespace)
        api = MagicMock()
        api.get_envoyfilter = AsyncMock(side_effect=ApiException(status=404))
        api.create_envoyfilter = AsyncMock()
        route, target = _route(fallback_codes=["4xx"])
        ctx = _Ctx(route, fallback_destinations=[(1, "m1", _Registry("s.static"))])
        ctx.istio_networking_api = api

        monkeypatch.setattr(
            "gpustack.routes.plugins.fallback.plugin._fallback_targets",
            _has_targets([target]),
        )
        with patch("gpustack.gateway.utils.ensure_model_ingress", AsyncMock()) as ing:
            await fallback_plugin._ensure_fallback_path(ctx, lb_enabled=False)

        created = api.create_envoyfilter.await_args.kwargs
        body = created["body"]
        assert created["namespace"] == gateway_namespace
        assert body.metadata["namespace"] == gateway_namespace
        assert body.metadata["name"] == "ai-route-route-1.internal"
        (config_patch,) = body.spec.configPatches
        route_match = config_patch.match.routeConfiguration.vhost.route
        assert route_match.name == expected_route
        custom_response = config_patch.patch.value["typed_per_filter_config"][
            "envoy.filters.http.custom_response"
        ]["value"]["custom_response_matcher"]
        (matcher,) = custom_response["matcher_list"]["matchers"]
        redirect = matcher["on_match"]["action"]["typed_config"]["value"]
        marker = redirect["request_headers_to_add"][0]["header"]
        assert marker == {
            "key": "x-higress-fallback-from",
            "value": "ai-route-route-1.internal",
        }
        assert ing.await_args.kwargs["namespace"] == "gpustack"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("fallback_codes", "expected_codes"),
        [
            (["4xx"], ["4xx"]),
            (["5xx"], ["5xx"]),
            (["5xx", "4xx"], ["4xx", "5xx"]),
        ],
    )
    async def test_fallback_target_forwards_configured_status_codes(
        self, monkeypatch, fallback_codes, expected_codes
    ):
        route, target = _route(fallback_codes=fallback_codes)
        ctx = _Ctx(route, fallback_destinations=[(1, "m1", _Registry("s.static"))])
        _, filter_calls = await _run(monkeypatch, [target], ctx)

        (filter_call,) = filter_calls
        assert filter_call["fallback_status_codes"] == expected_codes

    @pytest.mark.asyncio
    async def test_lb_enabled_reclaims_ingress_and_legacy_filter(self, monkeypatch):
        # With LB active the redirected request re-enters the route and the
        # LB plugin re-selects; the fallback ingress is torn down, and so
        # is this plugin's redirect filter under the bare route name -- the
        # redirect policy rides the LB reconciler's per-route filter, and a
        # second filter patching the same route would be ambiguous.
        from gpustack.server.bus import EventType

        route, target = _route(fallback_codes=["5xx"])
        ctx = _Ctx(route)
        ingress_calls, filter_calls = await _run(
            monkeypatch, [target], ctx, lb_enabled=True
        )

        (ingress,) = ingress_calls
        assert ingress["event_type"] == EventType.DELETED
        assert ingress["ingress_name"] == "ai-route-route-1.fallback.internal"
        (filter_call,) = filter_calls
        assert filter_call["event_type"] == EventType.DELETED
        assert filter_call["ingress_name"] == "ai-route-route-1.internal"
        assert filter_call["namespace"] == "higress-system"

    @pytest.mark.asyncio
    async def test_lb_enabled_strips_mapper_rules(self, monkeypatch):
        # In LB mode the fallback targets ride the LB rule with their own
        # modelMappers entries and the fallback ingress is reclaimed, so the
        # mapper's fallback rules -- which dual-attach that ingress -- must
        # not be declared; an earlier pass's declaration is stripped.
        route, target = _route(fallback_codes=["5xx"])
        ctx = _Ctx(route, fallback_destinations=[(1, "m1", _Registry("svc-a.static"))])
        await _run(monkeypatch, [target], ctx, lb_enabled=True)

        kwargs = _declarations(ctx)
        assert kwargs["owner"] == "mapper"
        assert kwargs["rules"] == []

    @pytest.mark.asyncio
    async def test_lb_enabled_reclaims_legacy_artifacts_for_capped_fallback_target(
        self, monkeypatch
    ):
        # Using the real route_lb_enabled decision: a route whose primary target
        # is weighted and whose fallback target carries max_running_requests=1
        # renders cleanly under LB, so the fallback plugin must tear down the
        # legacy .fallback ingress, legacy filter, and legacy mapper rules so
        # redirected traffic cannot bypass gpustack-lb concurrency enforcement.
        from types import SimpleNamespace

        from gpustack.routes.plugins.lb import reconciler as lb_rec
        from gpustack.schemas.model_routes import (
            ModelRoute,
            ModelRouteTarget,
            TargetStateEnum,
        )
        from gpustack.server.bus import EventType

        route = ModelRoute(id=1, name="r", targets=2, ready_targets=2)
        primary = ModelRouteTarget(
            id=1,
            name="primary",
            route_id=1,
            route_name="r",
            provider_id=1,
            overridden_model_name="mock-503",
            weight=100,
            state=TargetStateEnum.ACTIVE,
        )
        fallback_target = ModelRouteTarget(
            id=2,
            name="fb",
            route_id=1,
            route_name="r",
            model_id=2,
            weight=0,
            max_running_requests=1,
            fallback_status_codes=["5xx"],
            state=TargetStateEnum.ACTIVE,
        )
        targets = [primary, fallback_target]

        async def fake_route_one_by_id(cls, session, id, **kw):
            return route

        async def fake_all_by_field(cls, session, field, value, **kw):
            return targets

        async def fake_destinations(session, target):
            name = "provider-1.static" if target.provider_id else "model-2-10.static"
            reg = SimpleNamespace(port=80, get_service_name=lambda _n=name: _n)
            return [(1, "m", reg)]

        monkeypatch.setattr(ModelRoute, "one_by_id", classmethod(fake_route_one_by_id))
        monkeypatch.setattr(
            ModelRouteTarget, "all_by_field", classmethod(fake_all_by_field)
        )
        monkeypatch.setattr(lb_rec, "_destinations_for_target", fake_destinations)

        ingress_calls = []
        filter_calls = []

        async def fake_ingress(**kwargs):
            ingress_calls.append(kwargs)

        async def fake_filter(**kwargs):
            filter_calls.append(kwargs)

        ctx = _Ctx(
            route,
            fallback_destinations=[(1, "m", _Registry("model-2-10.static"))],
            destinations=[(1, "mock-503", _Registry("provider-1.static"))],
        )
        with (
            patch(
                "gpustack.gateway.utils.ensure_model_ingress",
                side_effect=fake_ingress,
            ),
            patch(
                "gpustack.gateway.utils.ensure_fallback_filter",
                side_effect=fake_filter,
            ),
        ):
            await fallback_plugin.reconcile_route(ctx)

        assert _declarations(ctx)["owner"] == "mapper"
        assert _declarations(ctx)["rules"] == []
        (ingress,) = ingress_calls
        assert ingress["event_type"] == EventType.DELETED
        assert ingress["ingress_name"] == "ai-route-route-1.fallback.internal"
        (filter_call,) = filter_calls
        assert filter_call["event_type"] == EventType.DELETED
        assert filter_call["ingress_name"] == "ai-route-route-1.internal"

    @pytest.mark.asyncio
    async def test_no_fallback_target_tears_down(self, monkeypatch):
        from gpustack.server.bus import EventType

        route, target = _route()  # no fallback codes
        ctx = _Ctx(route)
        ingress_calls, filter_calls = await _run(monkeypatch, [target], ctx)

        assert ingress_calls[0]["event_type"] == EventType.DELETED
        assert filter_calls[0]["event_type"] == EventType.DELETED

    @pytest.mark.asyncio
    async def test_declared_fallback_without_destinations_tears_down(self, monkeypatch):
        # A fallback target with no active destination (e.g. its model is
        # stopped) must not install the 4xx/5xx redirect: the redirected
        # request would have no cluster to go to and loop on
        # cluster_not_found instead of passing the upstream response
        # through.
        from gpustack.server.bus import EventType

        route, target = _route(fallback_codes=["5xx"])
        ctx = _Ctx(route, fallback_destinations=[])
        ingress_calls, filter_calls = await _run(monkeypatch, [target], ctx)

        assert ingress_calls[0]["event_type"] == EventType.DELETED
        assert filter_calls[0]["event_type"] == EventType.DELETED

    @pytest.mark.asyncio
    async def test_delete_event_tears_down_even_with_targets(self, monkeypatch):
        from gpustack.server.bus import EventType

        route, target = _route(fallback_codes=["5xx"])
        ctx = _Ctx(route, fallback_destinations=[], delete=True)
        ingress_calls, filter_calls = await _run(monkeypatch, [target], ctx)

        assert ingress_calls[0]["event_type"] == EventType.DELETED
        assert filter_calls[0]["event_type"] == EventType.DELETED


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "names, expected",
    [
        (["model-1-0.static"], True),
        (["provider-9.dns"], False),
        (["model-1-0.static", "provider-9.dns"], False),
    ],
)
async def test_a_backup_that_is_no_server_is_not_asked_again(
    monkeypatch, names, expected
):
    route, target = _route(fallback_codes=["5xx"])
    ctx = _Ctx(route, fallback_destinations=[(1, "m", _Registry(n)) for n in names])
    (call,), _ = await _run(monkeypatch, [target], ctx)
    assert call["retry_elsewhere"] is expected
