import logging

from pydantic import ValidationError

from gpustack.gateway.client.extensions_higress_io_v1_api import (
    WasmPluginMatchRule,
    WasmPluginSpec,
)
import pytest

from gpustack.routes.plugins.artifacts import apply_rule_updates
from gpustack.routes.plugins.lb.config import LBPolicyConfig
from gpustack.routes.plugins.lb.reconciler import (
    CONTEXT_CR_NAME,
    _build_candidate,
    lb_route_envoy_filter,
    envoy_filter_name,
    sync_model_route_lb,
)
from gpustack.schemas.model_routes import (
    ModelRoute,
    ModelRouteTarget,
    TargetStateEnum,
)


class TestLBPolicyConfig:
    def test_defaults(self):
        config = LBPolicyConfig.model_validate({})
        assert config.enabled is True

    def test_gateway_rule_config(self):
        config = LBPolicyConfig.model_validate(
            {
                "health": {"fail_open": False, "unhealthy_threshold": 3},
                "reject": {"status": 503, "message": "busy"},
                "max_body_bytes": 4096,
            }
        )
        rule = config.to_gateway_rule()
        # mode is role-level and never rides a per-route rule
        assert "mode" not in rule
        # unset health knobs are omitted, not sent as explicit nulls:
        # an absent key keeps the plugin's compiled-in default
        assert rule["health"] == {"failOpen": False, "unhealthyThreshold": 3}
        assert rule["reject"] == {"status": 503, "message": "busy"}
        assert rule["maxBodyBytes"] == 4096
        # an all-defaults policy contributes the reject response and the
        # two re-selection budgets (written even at their default of 0)
        assert LBPolicyConfig.model_validate({}).to_gateway_rule() == {
            "reject": {
                "status": 503,
                "message": "no healthy model instance available",
            },
            "maxReselections": 0,
            "fallbackMaxReselections": 0,
        }


class TestBuildCandidate:
    @pytest.mark.parametrize(
        "bad_name", ["Vip", "1vip", "-vip", "vip_", "vi p", "a" * 64, ""]
    )
    def test_group_name_shape_enforced(self, bad_name):
        # The name is the selector targets list, so both sides validate
        # against one DNS-label style pattern.
        with pytest.raises(ValidationError):
            LBPolicyConfig.model_validate({"groups": [{"name": bad_name}]})

    def test_duplicate_group_names_rejected(self):
        # The plugin treats a duplicate as a silent in-place override; the
        # API refuses it instead so the writer sees the conflict.
        with pytest.raises(ValidationError):
            LBPolicyConfig.model_validate(
                {"groups": [{"name": "vip"}, {"name": "vip"}]}
            )

    @pytest.mark.parametrize(
        "match",
        [
            {"headers": [{"name": "x"}]},
            {"headers": [{"name": "x", "exact": "a", "prefix": "b"}]},
            {"context_length": {"min": 10, "max": 5}},
            {"context_length": {"min": -1}},
            {"context_tokens": {"min": 10, "max": 5}},
            {"context_tokens": {"max": -1}},
            # The plugin contract carries a request-model condition, but a
            # route serves one model name; the API refuses the key by name.
            {"model": "deepseek-r1*"},
            # A non-bool is refused rather than coerced: False is a real
            # condition ("no vision"), so "yes" -> False would silently
            # move every image request off the group.
            {"has_image": "yes"},
            # Bytes and tokens in one group: the plugin keeps bytes only.
            {
                "context_length": {"min": 65536},
                "context_tokens": {"min": 32000},
            },
            # An unknown key is refused, not dropped: a misspelled condition
            # left behind would render an empty match -- a catch-all that
            # narrows every request to the group.
            {"contextTokens": {"min": 4096}},
            {"context_tokens": {"minimum": 4096}},
            {"headers": [{"name": "x", "regex": "a.*"}]},
            # An empty pair is refused too: it renders no condition, and the
            # group left behind would be an empty match.
            {"context_length": {}},
            {"context_tokens": {}},
            # A key misplaced one level up is refused the same way: dropped,
            # it would leave the group with an empty match.
            {"name": "g", "matches": {"headers": [{"name": "x", "exact": "a"}]}},
        ],
    )
    def test_group_match_rejects_malformed_conditions(self, match):
        with pytest.raises(ValidationError):
            LBPolicyConfig.model_validate({"groups": [{"name": "g", "match": match}]})

    def test_group_level_unknown_key_refused(self):
        with pytest.raises(ValidationError):
            LBPolicyConfig.model_validate(
                {"groups": [{"name": "g", "headers": [{"name": "x", "exact": "a"}]}]}
            )

    def test_groups_render_in_gateway_shape(self):
        config = LBPolicyConfig.model_validate(
            {
                "groups": [
                    {
                        "name": "vip",
                        "match": {
                            "headers": [{"name": "x-api-key", "prefix": "sk-vip-*"}],
                            "context_length": {"min": 65536},
                        },
                    },
                    {
                        "name": "long-prompt",
                        "match": {"context_tokens": {"min": 32000}},
                    },
                    {"name": "vision", "match": {"has_image": True}},
                    {"name": "text-only", "match": {"has_image": False}},
                    {"name": "catch-all"},
                ]
            }
        )
        # contextLength / contextTokens are lowerCamel on the wire; hasImage
        # is a bool whose False is rendered, not dropped; an empty match
        # renders as {} (the plugin's catch-all); order is preserved (first
        # match wins).
        assert config.to_gateway_rule()["groups"] == [
            {
                "name": "vip",
                "match": {
                    "headers": [{"name": "x-api-key", "prefix": "sk-vip-*"}],
                    "contextLength": {"min": 65536},
                },
            },
            {"name": "long-prompt", "match": {"contextTokens": {"min": 32000}}},
            {"name": "vision", "match": {"hasImage": True}},
            {"name": "text-only", "match": {"hasImage": False}},
            {"name": "catch-all", "match": {}},
        ]

    def test_no_groups_renders_no_key(self):
        assert "groups" not in LBPolicyConfig.model_validate({}).to_gateway_rule()

    # stored policy key -> the matchRule key the wasm plugin reads
    KEYS = {
        "max_reselections": "maxReselections",
        "fallback_max_reselections": "fallbackMaxReselections",
    }

    @pytest.mark.parametrize("key", ["max_reselections", "fallback_max_reselections"])
    @pytest.mark.parametrize("bad", [-1, 101, 2.5, "three"])
    def test_reselection_bounds(self, key, bad):
        with pytest.raises(ValidationError):
            LBPolicyConfig.model_validate({key: bad})

    @pytest.mark.parametrize("key", ["max_reselections", "fallback_max_reselections"])
    def test_reselection_zero_is_a_configured_value(self, key):
        # 0 is legal and means "do not re-select this tier"; the plugin
        # reads it from the matchRule, so it must be rendered, not dropped.
        config = LBPolicyConfig.model_validate({key: 0})
        assert getattr(config, key) == 0
        assert config.to_gateway_rule()[self.KEYS[key]] == 0

    def test_reselection_unset_takes_the_callers_default(self):
        # Unset is not 0: the reconciler passes the adaptive default it
        # computed from the route's candidates, and the rendered rule says
        # exactly that -- a route's numbers must be readable off its rule,
        # never left to the plugin's compiled-in value. A plain call has no
        # route to compute from and states 0; explicit 0 outranks any
        # default; the fallback tier has no adaptive default at all.
        rule = LBPolicyConfig.model_validate({}).to_gateway_rule(
            default_max_reselections=3
        )
        assert rule["maxReselections"] == 3
        assert rule["fallbackMaxReselections"] == 0
        assert (
            LBPolicyConfig.model_validate({}).to_gateway_rule()["maxReselections"] == 0
        )
        off = LBPolicyConfig.model_validate({"max_reselections": 0})
        assert off.to_gateway_rule(default_max_reselections=3)["maxReselections"] == 0

    def test_reselection_reaches_the_wasm_rule(self):
        config = LBPolicyConfig.model_validate(
            {"max_reselections": 3, "fallback_max_reselections": 1}
        )
        rule = config.to_gateway_rule()
        assert rule["maxReselections"] == 3
        assert rule["fallbackMaxReselections"] == 1
        assert "max_retries" not in rule

    def test_safety_valve_covers_the_plugin_budgets(self):
        # The valve is 2 + both budgets: the hop into the fallback tier and
        # the pass on which the plugin answers an exhausted request itself,
        # plus one per re-selection. A default route gets the deployment
        # default, not 2.
        from gpustack.routes.plugins.lb.reconciler import _ensure_envoy_filter

        written = {}

        class _Api:
            async def create_envoyfilter(self, namespace, body):
                written["body"] = body

        import asyncio

        asyncio.run(
            _ensure_envoy_filter(
                namespace="ns",
                ingress_name="ai-route-route-2.internal",
                istio_networking_api=_Api(),
                present=True,
                max_internal_redirects=2 + 3 + 1,
            )
        )
        action = (
            written["body"]
            .spec.configPatches[1]
            .patch.value["typed_per_filter_config"][
                "envoy.filters.http.custom_response"
            ]["value"]["custom_response_matcher"]["matcher_list"]["matchers"][0][
                "on_match"
            ][
                "action"
            ][
                "typed_config"
            ][
                "value"
            ]
        )
        assert action["max_internal_redirects"] == 6

    def test_keep_groups_narrows_definitions(self):
        # A definition no target lists is left out so the plugin config
        # says exactly what is in force; None keeps every definition.
        config = LBPolicyConfig.model_validate(
            {"groups": [{"name": "vip"}, {"name": "ghost"}]}
        )
        rendered = config.to_gateway_rule(keep_groups={"vip"})["groups"]
        assert [group["name"] for group in rendered] == ["vip"]
        assert "groups" not in config.to_gateway_rule(keep_groups=set())
        assert len(config.to_gateway_rule()["groups"]) == 2
        assert config.group_names() == {"vip", "ghost"}

    def test_weight_omitted_when_unset_or_zero(self):
        # weight presence is the weighted-dice vs capability-scoring
        # switch; 0 means "unset" here, matching the column default.
        for weight in (None, 0):
            candidate = _build_candidate(
                "outbound|80||model-1-1.static", 1, "instance", "m", weight, None
            )
            assert "weight" not in candidate
        assert (
            _build_candidate(
                "outbound|80||model-1-1.static", 1, "instance", "m", 70, None
            )["weight"]
            == 70
        )

    def test_cluster_is_carried_verbatim(self):
        candidate = _build_candidate(
            "outbound|80||model-1-1.static", 2, "instance", "m", None, 8
        )
        assert candidate["cluster"] == "outbound|80||model-1-1.static"
        assert candidate["targetId"] == "2"
        assert candidate["maxRunningRequests"] == 8

    def test_the_deployment_is_named_only_for_model_targets(self):
        cluster = "outbound|80||model-7-1.static"
        named = _build_candidate(cluster, 2, "instance", "m", None, None, model_id=7)
        assert named["modelId"] == "7"
        provider = _build_candidate(cluster, 2, "provider", "m", None, None)
        assert "modelId" not in provider

    def test_cluster_name_uses_the_registrys_real_port(self):
        from types import SimpleNamespace

        from gpustack.routes.plugins.lb.reconciler import candidate_cluster_name

        # A DNS-typed instance registry (worker hostname, real port) or
        # an https provider registry (443) must carry its port into the
        # cluster name; only a portless registry falls back to 80.
        dns = SimpleNamespace(port=8080, get_service_name=lambda: "worker-a.dns")
        assert candidate_cluster_name(dns) == "outbound|8080||worker-a.dns"
        https = SimpleNamespace(port=443, get_service_name=lambda: "p.dns")
        assert candidate_cluster_name(https) == "outbound|443||p.dns"
        portless = SimpleNamespace(port=None, get_service_name=lambda: "s.static")
        assert candidate_cluster_name(portless) == "outbound|80||s.static"


class TestRenderRoute:
    def test_mixed_weights_refused_state_independently(self):
        # The verdict set is the same as _derive_lb_mode's and the API's
        # write-time check: all non-deleted candidate targets, whatever
        # their state. A mix where the unweighted target happens to be
        # UNAVAILABLE must still be refused — classifying it by the
        # ACTIVE subset would make the reported mode and the render
        # decision disagree as states flap.
        import asyncio

        from gpustack.routes.plugins.lb.reconciler import render_route
        from gpustack.schemas.model_routes import (
            ModelRoute,
            ModelRouteTarget,
            TargetStateEnum,
        )

        route = ModelRoute(id=1, name="r", targets=0, ready_targets=0)
        targets = [
            ModelRouteTarget(
                id=1,
                name="t1",
                route_name="r",
                route_id=1,
                weight=70,
                state=TargetStateEnum.ACTIVE,
            ),
            ModelRouteTarget(
                id=2,
                name="t2",
                route_name="r",
                route_id=1,
                weight=0,
                state=TargetStateEnum.UNAVAILABLE,
            ),
        ]

        from unittest.mock import patch

        async def shim(cls, session, field=None, value=None, **kw):
            return targets

        with patch.object(ModelRouteTarget, "all_by_field", classmethod(shim)):
            assert asyncio.run(render_route(None, route)) is None

    def test_target_weight_is_split_across_instances(self):
        # A target's weight is its models' total share, so each instance
        # carries weight * lcm(counts) / count: 1 replica at 100 against 2
        # replicas at 100 must draw 2:1:1, and lowering the 2-replica weight
        # to 50 must draw 4:1:1 — not 1:1:1 / 2:1:1 from handing the raw
        # target weight to every candidate.
        import asyncio
        from types import SimpleNamespace
        from unittest.mock import patch

        from gpustack.routes.plugins.lb import reconciler
        from gpustack.routes.plugins.lb.reconciler import render_route
        from gpustack.schemas.model_routes import (
            ModelRoute,
            ModelRouteTarget,
            TargetStateEnum,
        )

        def _registry(name):
            return SimpleNamespace(port=80, get_service_name=lambda: name)

        async def destinations(session, target):
            # target 1 -> 1 instance, target 2 -> 2 instances
            count = 1 if target.id == 1 else 2
            return [
                (1, f"m{target.id}-{i}", _registry(f"model-{target.id}-{i}.static"))
                for i in range(count)
            ]

        def _route(weight_b):
            return ModelRoute(id=1, name="r", targets=0, ready_targets=0), [
                ModelRouteTarget(
                    id=1,
                    name="t1",
                    route_name="r",
                    route_id=1,
                    weight=100,
                    state=TargetStateEnum.ACTIVE,
                ),
                ModelRouteTarget(
                    id=2,
                    name="t2",
                    route_name="r",
                    route_id=1,
                    weight=weight_b,
                    state=TargetStateEnum.ACTIVE,
                ),
            ]

        for weight_b, expected in ((100, [200, 100, 100]), (50, [200, 50, 50])):
            route, targets = _route(weight_b)

            async def shim(cls, session, field=None, value=None, _targets=targets):
                return _targets

            with (
                patch.object(ModelRouteTarget, "all_by_field", classmethod(shim)),
                patch.object(reconciler, "_destinations_for_target", destinations),
            ):
                candidates, _, _ = asyncio.run(render_route(None, route))
            assert [c["weight"] for c in candidates] == expected

    def test_fallback_target_renders_as_fallback_tier(self):
        # A fallback-declared target renders as a candidate carrying
        # fallback: true and NO weight (the tier is ordinal, after the
        # main pool), so the gateway plugin keeps it out of normal
        # selection entirely; a mixed weighted main pool plus an
        # unweighted fallback target stays legal.
        import asyncio
        from types import SimpleNamespace
        from unittest.mock import patch

        from gpustack.routes.plugins.lb import reconciler
        from gpustack.routes.plugins.lb.reconciler import render_route
        from gpustack.schemas.model_routes import (
            ModelRoute,
            ModelRouteTarget,
            TargetStateEnum,
        )

        def _registry(name):
            return SimpleNamespace(port=80, get_service_name=lambda: name)

        async def destinations(session, target):
            return [(1, f"m{target.id}", _registry(f"model-{target.id}.static"))]

        route = ModelRoute(id=1, name="r", targets=0, ready_targets=0)
        targets = [
            ModelRouteTarget(
                id=1,
                name="main",
                route_name="r",
                route_id=1,
                weight=100,
                state=TargetStateEnum.ACTIVE,
            ),
            ModelRouteTarget(
                id=2,
                name="fb",
                route_name="r",
                route_id=1,
                weight=None,
                state=TargetStateEnum.ACTIVE,
                fallback_status_codes=["5xx"],
            ),
        ]

        async def shim(cls, session, field=None, value=None, _targets=targets):
            return _targets

        with (
            patch.object(ModelRouteTarget, "all_by_field", classmethod(shim)),
            patch.object(reconciler, "_destinations_for_target", destinations),
        ):
            candidates, mappers, _ = asyncio.run(render_route(None, route))

        assert len(candidates) == 2
        fb = [c for c in candidates if c["targetId"] == "2"]
        assert len(fb) == 1
        assert fb[0]["fallback"] is True
        assert "weight" not in fb[0]
        main = [c for c in candidates if c["targetId"] == "1"]
        assert "fallback" not in main[0]
        assert main[0]["weight"] == 100
        # The fallback target still gets its model rewrite group.
        assert "2" in mappers

    @pytest.mark.parametrize(
        "codes,expected",
        [
            (["5xx"], ["5xx"]),
            (["4xx"], ["4xx"]),
            (["4xx", "5xx"], ["4xx", "5xx"]),
            (["5xx", "4xx", "5xx"], ["4xx", "5xx"]),
        ],
    )
    def test_fallback_codes_ride_the_render(self, codes, expected):
        # The classes the fallback target declares ride the render as the
        # tier's re-entry trigger, sorted and deduped, so the sync threads
        # them into the filter without a second read of the target rows.
        import asyncio
        from types import SimpleNamespace
        from unittest.mock import patch

        from gpustack.routes.plugins.lb import reconciler
        from gpustack.routes.plugins.lb.reconciler import render_route

        def _registry(name):
            return SimpleNamespace(port=80, get_service_name=lambda: name)

        async def destinations(session, target):
            return [(1, f"m{target.id}", _registry(f"model-{target.id}.static"))]

        route = ModelRoute(id=1, name="r", targets=0, ready_targets=0)
        targets = [
            ModelRouteTarget(
                id=1,
                name="main",
                route_name="r",
                route_id=1,
                weight=100,
                state=TargetStateEnum.ACTIVE,
            ),
            ModelRouteTarget(
                id=2,
                name="fb",
                route_name="r",
                route_id=1,
                weight=None,
                state=TargetStateEnum.ACTIVE,
                fallback_status_codes=codes,
            ),
        ]

        async def shim(cls, session, field=None, value=None, _targets=targets):
            return _targets

        with (
            patch.object(ModelRouteTarget, "all_by_field", classmethod(shim)),
            patch.object(reconciler, "_destinations_for_target", destinations),
        ):
            rendered = asyncio.run(render_route(None, route))

        assert rendered.fallback_status_codes == expected
        assert [c["fallback"] for c in rendered.candidates if c.get("fallback")] == [
            True
        ]

    @pytest.mark.parametrize(
        ("proxy_mode", "worker_ip", "advertise_address", "proxy_address", "expected"),
        [
            (
                "direct",
                "10.0.0.2",
                None,
                None,
                "outbound|80||model-2-10.static",
            ),
            (
                "direct",
                "10.0.0.2",
                "worker-direct.internal",
                None,
                "outbound|40001||model-2-10.dns",
            ),
            (
                "tunnel",
                "10.0.0.2",
                None,
                "http://10.0.0.1:10161",
                "outbound|80||model-2-10.static",
            ),
        ],
    )
    def test_fallback_target_preserves_max_running_requests_across_worker_modes(
        self, proxy_mode, worker_ip, advertise_address, proxy_address, expected
    ):
        # A fallback model target carrying max_running_requests must render in
        # the fallback tier with maxRunningRequests intact and no weight across
        # both Direct and Tunnel worker proxy modes.
        import asyncio
        from types import SimpleNamespace
        from unittest.mock import patch

        from gpustack.gateway.utils import model_instances_registry_list
        from gpustack.routes.plugins.lb import reconciler
        from gpustack.routes.plugins.lb.reconciler import render_route
        from gpustack.schemas.config import ModelInstanceProxyModeEnum
        from gpustack.schemas.models import ModelInstance
        from gpustack.schemas.workers import Worker

        worker = Worker(
            id=5,
            ip=worker_ip,
            port=10150,
            advertise_address=advertise_address,
            proxy_mode=ModelInstanceProxyModeEnum(proxy_mode),
            proxy_address=proxy_address,
        )
        instance = ModelInstance(
            id=10,
            model_id=2,
            model_name="qwen3-0.6b",
            worker_id=worker.id,
            worker_ip=worker_ip,
            worker_advertise_address=advertise_address,
            port=40001,
        )
        provider_reg = SimpleNamespace(
            port=80, get_service_name=lambda: "provider-1.static"
        )

        async def destinations(session, target):
            if target.provider_id is not None:
                return [(1, "mock-503", provider_reg)]
            return model_instances_registry_list(
                [instance],
                {worker.id: worker},
                downstream_model_name="qwen3-0.6b",
            )

        route = ModelRoute(id=1, name="r", targets=0, ready_targets=0)
        targets = [
            ModelRouteTarget(
                id=1,
                name="primary-provider",
                route_name="r",
                route_id=1,
                provider_id=1,
                overridden_model_name="mock-503",
                weight=100,
                state=TargetStateEnum.ACTIVE,
            ),
            ModelRouteTarget(
                id=2,
                name="fallback-model",
                route_name="r",
                route_id=1,
                model_id=2,
                weight=0,
                max_running_requests=1,
                fallback_status_codes=["5xx"],
                state=TargetStateEnum.ACTIVE,
            ),
        ]

        async def shim(cls, session, field=None, value=None, _targets=targets):
            return _targets

        with (
            patch.object(ModelRouteTarget, "all_by_field", classmethod(shim)),
            patch.object(reconciler, "_destinations_for_target", destinations),
        ):
            rendered = asyncio.run(render_route(None, route))

        assert rendered is not None
        assert rendered.fallback_status_codes == ["5xx"]
        assert rendered.model_mappers == {
            "1": {"*": "mock-503"},
            "2": {"*": "qwen3-0.6b"},
        }
        by_id = {c["targetId"]: c for c in rendered.candidates}
        assert by_id["1"] == {
            "cluster": "outbound|80||provider-1.static",
            "targetId": "1",
            "kind": "provider",
            "modelName": "mock-503",
            "weight": 100,
        }
        assert by_id["2"] == {
            "cluster": expected,
            "targetId": "2",
            "kind": "instance",
            "modelId": "2",
            "modelName": "qwen3-0.6b",
            "maxRunningRequests": 1,
            "fallback": True,
        }

    def test_no_rendered_fallback_leaves_the_codes_empty(self):
        # A fallback target that renders no candidate (UNAVAILABLE, or no
        # destination) is not in the tier, so its classes must not reach
        # the trigger; a route without a fallback target renders none.
        import asyncio
        from types import SimpleNamespace
        from unittest.mock import patch

        from gpustack.routes.plugins.lb import reconciler
        from gpustack.routes.plugins.lb.reconciler import render_route

        def _registry(name):
            return SimpleNamespace(port=80, get_service_name=lambda: name)

        async def destinations(session, target):
            return [(1, f"m{target.id}", _registry(f"model-{target.id}.static"))]

        def _target(id, **kw):
            fields = dict(weight=100, state=TargetStateEnum.ACTIVE)
            fields.update(kw)
            return ModelRouteTarget(
                id=id,
                name=f"t{id}",
                route_name="r",
                route_id=1,
                **fields,
            )

        route = ModelRoute(id=1, name="r", targets=0, ready_targets=0)
        cases = [
            [_target(1)],
            [
                _target(1),
                _target(
                    2,
                    weight=None,
                    state=TargetStateEnum.UNAVAILABLE,
                    fallback_status_codes=["5xx"],
                ),
            ],
        ]
        for targets in cases:

            async def shim(cls, session, field=None, value=None, _targets=targets):
                return _targets

            with (
                patch.object(ModelRouteTarget, "all_by_field", classmethod(shim)),
                patch.object(reconciler, "_destinations_for_target", destinations),
            ):
                rendered = asyncio.run(render_route(None, route))
            assert rendered.fallback_status_codes == []
            assert not any(c.get("fallback") for c in rendered.candidates)


class TestRenderTargetGroups:
    """A target's ``groups`` ride its candidates. Only names the route
    defines reach the plugin — it rejects the whole matchRule on an
    unknown name — so a dangling membership is dropped with a warning
    instead of taking the route's LB down."""

    def _render(self, route, targets):
        import asyncio
        from types import SimpleNamespace
        from unittest.mock import patch

        from gpustack.routes.plugins.lb import reconciler
        from gpustack.routes.plugins.lb.reconciler import render_route

        def _registry(name):
            return SimpleNamespace(port=80, get_service_name=lambda: name)

        async def destinations(session, target):
            return [(1, f"m{target.id}", _registry(f"model-{target.id}.static"))]

        async def shim(cls, session, field=None, value=None, _targets=targets):
            return _targets

        with (
            patch.object(ModelRouteTarget, "all_by_field", classmethod(shim)),
            patch.object(reconciler, "_destinations_for_target", destinations),
        ):
            return asyncio.run(render_route(None, route))

    @staticmethod
    def _target(id, weight=100, groups=None, fallback=False):
        return ModelRouteTarget(
            id=id,
            name=f"t{id}",
            route_name="r",
            route_id=1,
            weight=weight,
            state=TargetStateEnum.ACTIVE,
            groups=groups,
            fallback_status_codes=["429"] if fallback else None,
        )

    def test_fallback_target_takes_part_in_no_group(self, caplog):
        # The fallback tier is entered whatever group matched, so a fallback
        # candidate carries no membership: a group narrows the main tier,
        # and one listed by a fallback candidate would exclude it from a
        # matched request's pool before the tier is reached. The
        # configuration is ignored and named in the log.
        route = ModelRoute(
            id=1,
            name="r",
            targets=0,
            ready_targets=0,
            meta={"lb": {"groups": [{"name": "vip"}]}},
        )
        targets = [
            self._target(1, groups=["vip"]),
            self._target(2, groups=["vip"], fallback=True),
        ]
        with caplog.at_level(
            logging.WARNING, logger="gpustack.routes.plugins.lb.reconciler"
        ):
            candidates, _, _ = self._render(route, targets)
        by_id = {candidate["targetId"]: candidate for candidate in candidates}
        assert by_id["1"]["groups"] == ["vip"]
        assert by_id["2"]["fallback"] is True
        assert "groups" not in by_id["2"]
        assert "fallback target 2 lists LB group(s) 'vip'" in caplog.text

    def test_fallback_replicas_do_not_rescale_main_weights(self):
        # Fallback targets take no share of the weights, so their endpoint
        # count stays out of the LCM: a fallback model scaled 1 -> 3
        # replicas must leave every main-tier candidate's rendered weight
        # alone, rather than churning the rule on each replica change.
        import asyncio
        from types import SimpleNamespace
        from unittest.mock import patch

        from gpustack.routes.plugins.lb import reconciler
        from gpustack.routes.plugins.lb.reconciler import render_route

        def _registry(name):
            return SimpleNamespace(port=80, get_service_name=lambda: name)

        async def destinations(session, target):
            if target.fallback_status_codes:
                return [(i, "mf", _registry(f"model-f-{i}.static")) for i in range(3)]
            return [(1, f"m{target.id}", _registry(f"model-{target.id}.static"))]

        targets = [
            self._target(1, weight=1),
            self._target(2, weight=2),
            self._target(3, fallback=True),
        ]

        async def shim(cls, session, field=None, value=None):
            return targets

        route = ModelRoute(id=1, name="r", targets=0, ready_targets=0)
        with (
            patch.object(ModelRouteTarget, "all_by_field", classmethod(shim)),
            patch.object(reconciler, "_destinations_for_target", destinations),
        ):
            candidates, _, _ = asyncio.run(render_route(None, route))
        weights = {c["targetId"]: c.get("weight") for c in candidates}
        assert weights == {"1": 1, "2": 2, "3": None}

    def test_target_groups_ride_the_candidate(self):
        route = ModelRoute(
            id=1,
            name="r",
            targets=0,
            ready_targets=0,
            meta={"lb": {"groups": [{"name": "vip"}, {"name": "long"}]}},
        )
        targets = [
            self._target(1, 50, groups=["vip", "long"]),
            self._target(2, 50),
        ]
        candidates, _, _ = self._render(route, targets)
        by_id = {candidate["targetId"]: candidate for candidate in candidates}
        assert by_id["1"]["groups"] == ["vip", "long"]
        # Absent means "in no group"; an empty list is not rendered.
        assert "groups" not in by_id["2"]

    def test_dangling_target_group_dropped_with_warning(self, caplog):
        route = ModelRoute(
            id=1,
            name="r",
            targets=0,
            ready_targets=0,
            meta={"lb": {"groups": [{"name": "vip"}]}},
        )
        targets = [self._target(1, groups=["vip", "ghost"])]
        with caplog.at_level(
            logging.WARNING, logger="gpustack.routes.plugins.lb.reconciler"
        ):
            candidates, _, _ = self._render(route, targets)
        assert candidates[0]["groups"] == ["vip"]
        assert "ghost" in caplog.text

    def test_memberships_without_definitions_are_all_dropped(self):
        # A route that defines no groups keeps serving: the memberships
        # are ignored (with a warning), never rendered for the plugin to
        # reject.
        route = ModelRoute(id=1, name="r", targets=0, ready_targets=0)
        candidates, _, _ = self._render(route, [self._target(1, groups=["vip"])])
        assert "groups" not in candidates[0]


def _status_predicate(body):
    # The status half of an LB EnvoyFilter's redirect matcher: the first
    # predicate under its and_matcher, before the plugin-rejection
    # exclusion. One entry is a single_predicate; two ride an or_matcher.
    _, redirect_patch = body.spec.configPatches
    matcher = redirect_patch.patch.value["typed_per_filter_config"][
        "envoy.filters.http.custom_response"
    ]["value"]["custom_response_matcher"]["matcher_list"]["matchers"][0]
    return matcher["predicate"]["and_matcher"]["predicate"][0]


class _InMemoryIstioApi:
    """In-memory Istio EnvoyFilter store backing multi-pass reconcile tests."""

    def __init__(self):
        self.filters = {}

    async def create_envoyfilter(self, namespace, body):
        from kubernetes_asyncio.client import ApiException

        name = body.metadata["name"]
        if name in self.filters:
            raise ApiException(status=409, reason="exists")
        self.filters[name] = body.model_dump(by_alias=True, exclude_none=True)

    async def get_envoyfilter(self, namespace, name):
        from kubernetes_asyncio.client import ApiException

        if name not in self.filters:
            raise ApiException(status=404, reason="not found")
        return self.filters[name]

    async def edit_envoyfilter(self, name, namespace, body):
        self.filters[name] = body.model_dump(by_alias=True, exclude_none=True)


def _simulate_gateway_dispatch(envoy_filter_obj, active_rule, first_cluster):
    """Simulate Envoy + gpustack-lb routing a request whose first dispatch
    targets ``first_cluster`` (inst-b returns 503, inst-a returns 200)."""
    from gpustack.routes.plugins.lb import reconciler as rec

    live_filter = rec._probe_live_filter(envoy_filter_obj)
    cands = [c["cluster"] for c in active_rule["candidates"]]
    max_reselections = active_rule["maxReselections"]
    tried = []
    attempts = []
    cluster = first_cluster
    for _ in range(max(live_filter.valve, 1) + 1):
        status = 503 if cluster.endswith("inst-b.static") else 200
        attempts.append((cluster, status))
        if status == 200 or live_filter.trigger != rec.LIVE_503:
            return status, attempts
        tried.append(cluster)
        # Mirrors gpustack-lb's reselectionBudgetFor: tried clusters no
        # longer in the active pool are not charged against the budget.
        main_attempts = sum(1 for t in tried if t in cands)
        if main_attempts > 0 and main_attempts - 1 >= max_reselections:
            return 503, attempts
        remaining = [c for c in cands if c not in tried]
        if not remaining:
            return 503, attempts
        cluster = remaining[0]
    return 503, attempts


class _LiveFilterApi:
    """istio networking API answering the staging probe with a filter in
    the given shape: absent (404), plain, or a redirect typed by its
    predicate input, carrying the published valve and pool annotation."""

    def __init__(self, state, valve=0, provider=None, withdraw_after=None):
        self.state = state
        self.valve = valve
        # provider=None leaves the pool annotation off entirely: the
        # pre-annotation reading of an upgraded cluster.
        self.provider = provider
        self.withdraw_after = withdraw_after

    async def get_envoyfilter(self, namespace, name):
        from kubernetes_asyncio.client import ApiException

        if self.state == "absent":
            raise ApiException(status=404, reason="gone")
        metadata = {}
        annotations = {}
        if self.provider is not None:
            annotations["gpustack.ai/lb-pool"] = (
                "provider" if self.provider else "instances"
            )
        if self.withdraw_after is not None:
            annotations["gpustack.ai/lb-redirect-withdraw-after"] = str(
                self.withdraw_after
            )
        if annotations:
            metadata["annotations"] = annotations
        if self.state == "plain":
            # cluster_header patch only: no custom_response yet.
            return {
                "metadata": metadata,
                "spec": {
                    "configPatches": [
                        {"patch": {"value": {"route": {"cluster_header": "x"}}}}
                    ]
                },
            }
        # A live redirect patch, typed by its trigger: the exact code
        # rides HttpResponseStatusCodeMatchInput, the classes ride the
        # Class input -- the probe classifies on these, and reads the
        # published valve off the redirect policy.
        input_type = (
            "HttpResponseStatusCodeMatchInput"
            if self.state == "redirect503"
            else "HttpResponseStatusCodeClassMatchInput"
        )
        return {
            "metadata": metadata,
            "spec": {
                "configPatches": [
                    {"patch": {"value": {"route": {"cluster_header": "x"}}}},
                    {
                        "patch": {
                            "value": {
                                "typed_per_filter_config": {
                                    "envoy.filters.http.custom_response": {
                                        "@type": input_type,
                                        "value": {
                                            "custom_response_matcher": {
                                                "on_match": {
                                                    "action": {
                                                        "value": {
                                                            "max_internal_redirects": (
                                                                self.valve
                                                            )
                                                        }
                                                    }
                                                }
                                            }
                                        },
                                    }
                                }
                            }
                        }
                    },
                ]
            },
        }


class TestSyncModelRouteLb:
    """The LB matchRule is declared on the collector, not written
    directly: one declaration for the shared CR (upsert when candidates
    render, strip otherwise), the EnvoyFilter written directly."""

    def _run(
        self,
        monkeypatch,
        rendered,
        meta=None,
        delete=False,
        candidates=None,
        fallback_codes=None,
        targets=None,
        fresh=None,
        filter_state="absent",
        filter_valve=0,
        filter_provider=None,
        filter_withdraw_after=None,
        api=None,
        namespace="ns",
        gateway_namespace="ns",
        now=None,
        with_scheduler=True,
        ingress_absent=None,
        effective_name=None,
        flush_action=None,
        on_flush=None,
        session=None,
        categories=None,
    ) -> None:
        import asyncio

        from datetime import datetime

        from types import SimpleNamespace

        from gpustack.routes.plugins.artifacts import RouteArtifactCollector
        from gpustack.routes.plugins.lb import reconciler as rec
        from gpustack.schemas.model_routes import ModelRoute

        rendered_candidates = (
            candidates
            if candidates is not None
            else ([{"cluster": "c"}] if rendered else [])
        )

        class _Cfg:
            gateway_plugin = {}
            gateway_plugin_server_url = None
            # non-embedded keeps use_local_plugin_modules() off the
            # filesystem, so plugin_spec_overrides resolves purely from
            # the (empty) operator overrides.
            gateway_mode = "external"

            def get_namespace(self):
                return namespace

        _Cfg.gateway_namespace = gateway_namespace

        route = ModelRoute(
            id=1,
            name="r",
            targets=0,
            ready_targets=0,
            meta=meta,
            categories=list(categories or []),
        )
        envoy_filter_present = []
        filter_names = []
        filter_bodies = []

        async def fake_one_by_id(cls, session, id, **kw):
            # What a fresh read finds once the row is gone: nothing at all,
            # or the soft-deleted row.
            if fresh == "missing":
                return None
            if fresh == "deleted":
                gone = ModelRoute(id=1, name="r", targets=0, ready_targets=0, meta=meta)
                gone.deleted_at = datetime(2026, 12, 14)
                return gone
            return route

        async def fake_render(session, route):
            if not rendered:
                return None
            return (
                candidates if candidates is not None else [{"cluster": "c"}],
                {"10": {"*": "m"}},
                # A fallback candidate the test gave no codes for stands
                # for a target the UI declared with both classes.
                (
                    list(fallback_codes)
                    if fallback_codes is not None
                    else (
                        ["4xx", "5xx"]
                        if any(c.get("fallback") for c in (candidates or []))
                        else []
                    )
                ),
            )

        async def fake_targets(cls, session, field, value, **kw):
            # The group definitions are narrowed to the names the target
            # rows list; absent explicit rows, every candidate stands for
            # one live target with the same membership.
            if targets is not None:
                return targets
            return [
                SimpleNamespace(
                    id=i,
                    deleted_at=None,
                    groups=c.get("groups"),
                    fallback_status_codes=None,
                )
                for i, c in enumerate(rendered_candidates)
            ]

        async def fake_filter(
            namespace,
            ingress_name,
            istio_networking_api,
            present,
            route_name=None,
            max_internal_redirects=None,
            reselect=True,
            reentry_status_codes=None,
            pool_has_provider=False,
            redirect_withdraw_after=None,
        ):
            write_order.append("filter")
            filter_names.append((ingress_name, route_name))
            filter_withdraw_after_written.append(redirect_withdraw_after)
            envoy_filter_present.append(
                (
                    present,
                    max_internal_redirects,
                    reselect,
                    reentry_status_codes,
                )
            )
            # The body the real write would render, so a test can read
            # the predicate the codes produced rather than trust the
            # argument alone.
            filter_bodies.append(
                lb_route_envoy_filter(
                    name=envoy_filter_name(ingress_name),
                    namespace=namespace,
                    route_name=route_name or ingress_name,
                    ingress_name=ingress_name,
                    max_internal_redirects=max_internal_redirects,
                    reselect=reselect,
                    reentry_status_codes=reentry_status_codes,
                    pool_has_provider=pool_has_provider,
                    redirect_withdraw_after=redirect_withdraw_after,
                )
                if present
                else None
            )

        monkeypatch.setattr(rec.ModelRoute, "one_by_id", classmethod(fake_one_by_id))
        monkeypatch.setattr(
            rec.ModelRouteTarget, "all_by_field", classmethod(fake_targets)
        )
        monkeypatch.setattr(rec, "render_route", fake_render)
        monkeypatch.setattr(rec, "_ensure_envoy_filter", fake_filter)
        if now is not None:
            monkeypatch.setattr(rec.time, "time", lambda: now)

        collector = RouteArtifactCollector()
        # Shared with the fakes so an aborting pass (a raised probe)
        # leaves the partial order visible to the test, not the prior one.
        self.write_order = []
        self.filter_names = []
        self.flush_crs = []
        self.filter_bodies = []
        self.filter_withdraw_after = []
        self.scheduled = []
        write_order = self.write_order
        filter_names = self.filter_names
        flush_crs = self.flush_crs
        filter_bodies = self.filter_bodies
        filter_withdraw_after_written = self.filter_withdraw_after
        scheduled = self.scheduled

        # The restricted flush inside sync_model_route_lb runs for a
        # local collector too (the ordering guarantee); these tests
        # assert the declarations, so the k8s write is stubbed.
        async def fake_flush(self, cfg, extensions_api, only_cr=None):
            write_order.append("flush")
            flush_crs.append(only_cr)
            if on_flush is not None:
                on_flush()
            if flush_action is None:
                return None
            return {only_cr or CONTEXT_CR_NAME: flush_action}

        monkeypatch.setattr(RouteArtifactCollector, "flush", fake_flush)
        asyncio.run(
            sync_model_route_lb(
                cfg=_Cfg(),
                session=session,
                collector=collector,
                istio_networking_api=api
                or _LiveFilterApi(
                    filter_state,
                    filter_valve,
                    filter_provider,
                    filter_withdraw_after,
                ),
                model_route=route,
                ingress_name="ai-route-route-1.internal",
                event_is_delete=delete,
                schedule_reconcile=(
                    (lambda rid, delay: scheduled.append((rid, delay)))
                    if with_scheduler
                    else None
                ),
                ingress_absent=ingress_absent,
                effective_name=effective_name,
            )
        )
        self.write_order = list(write_order)
        self.filter_names = list(filter_names)
        self.filter_bodies = list(filter_bodies)
        return collector, envoy_filter_present

    def _updates(self, collector):
        # the declarations, exactly as flush would receive them
        return collector._updates[CONTEXT_CR_NAME]

    def test_rendered_route_declares_upsert(self, monkeypatch):
        collector, filters = self._run(monkeypatch, rendered=True)
        updates = self._updates(collector)
        assert len(updates) == 1
        assert updates[0].owner == "lb"
        assert updates[0].ingresses == ["ai-route-route-1.internal"]
        assert updates[0].rules[0].config["candidates"] == [{"cluster": "c"}]
        assert updates[0].create_base is None  # missing CR is not recreated
        # No policy section and one cluster: the adaptive default is 0
        # (nothing to move to), so no redirect policy -- and the budgets
        # are still stated.
        assert filters == [(True, None, False, ["503"])]
        config = updates[0].rules[0].config
        assert config["maxReselections"] == 0
        assert config["fallbackMaxReselections"] == 0

    @pytest.mark.parametrize(
        "namespace,gateway_namespace,route_name",
        [
            ("ns", "ns", "ai-route-route-1.internal"),
            ("qa42", "higress-system", "qa42/ai-route-route-1.internal"),
        ],
    )
    def test_envoy_filter_matches_the_istio_route_name(
        self, monkeypatch, namespace, gateway_namespace, route_name
    ):
        # Higress qualifies a route name with <namespace>/ when the
        # ingress lives outside the gateway namespace, so the matchRule
        # and the EnvoyFilter must address the same namespaced route
        # while the filter CR and its re-entry marker keep the bare name.
        collector, filters = self._run(
            monkeypatch,
            rendered=True,
            namespace=namespace,
            gateway_namespace=gateway_namespace,
        )
        assert filters == [(True, None, False, ["503"])]
        assert self.filter_names == [("ai-route-route-1.internal", route_name)]
        assert self._updates(collector)[0].ingresses == [route_name]

    def test_safety_valve_is_sized_from_the_budgets(self, monkeypatch):
        # With a policy on the route the valve is 2 + both budgets (the
        # fallback-entry hop and the terminal pass, plus one per
        # re-selection), and the budgets themselves ride the rendered rule
        # for the wasm plugin. Two main-tier clusters: the budget has a
        # cluster to move to.
        collector, filters = self._run(
            monkeypatch,
            rendered=True,
            meta={"lb": {"max_reselections": 2, "fallback_max_reselections": 4}},
            candidates=[
                {"cluster": "c", "targetId": "1"},
                {"cluster": "d", "targetId": "2"},
            ],
        )
        updates = self._updates(collector)
        config = updates[0].rules[0].config
        assert config["maxReselections"] == 2
        assert config["fallbackMaxReselections"] == 4
        assert filters == [(True, 8, True, ["503"])]

    def test_redirect_policy_only_where_there_is_reselection(self, monkeypatch):
        # A re-entry with nowhere to move the request ends in the plugin's
        # no_candidate 503, so the redirect policy must stay off there:
        # the upstream's own 4xx/5xx (an over-long prompt's 400, a
        # provider's 401, a 429) has to reach the client. It goes on for a
        # route with a fallback-tier candidate, or with an effective
        # main-tier budget and a second main CLUSTER to move to -- the
        # plugin dispatches per cluster, so one target's instances are a
        # re-selection pool among themselves. Without a fallback tier the
        # trigger is the connectivity code 503; with one the tier's
        # configured classes stand, since entering the tier is those
        # failures' answer. The valve follows the effective budgets.
        one = [{"cluster": "c", "targetId": "1"}]
        two = one + [{"cluster": "d", "targetId": "2"}]
        same_target = one + [{"cluster": "e", "targetId": "1"}]
        with_fallback = one + [{"cluster": "f", "targetId": "3", "fallback": True}]
        budget = {"lb": {"max_reselections": 1}}
        cases = [
            (dict(rendered=True), (True, None, False, ["503"])),
            (dict(rendered=True, meta={"lb": {}}), (True, None, False, ["503"])),
            (
                dict(rendered=True, meta=budget, candidates=one),
                (True, None, False, ["503"]),
            ),
            (
                dict(rendered=True, meta=budget, candidates=two),
                (True, 3, True, ["503"]),
            ),
            (
                dict(rendered=True, candidates=with_fallback),
                (True, 2, True, ["4xx", "5xx"]),
            ),
        ]
        for kwargs, expected in cases:
            _, filters = self._run(monkeypatch, **kwargs)
            assert filters == [expected], kwargs

        # The same-target pair re-selects too: the gate is a second
        # CLUSTER, not a second target -- one model route target with two
        # instance clusters is a drainable pool.
        _, filters = self._run(monkeypatch, rendered=True, candidates=same_target)
        assert filters == [(True, 3, True, ["503"])]

    def test_multi_cluster_route_defaults_to_reselection(self, monkeypatch):
        # The scale-up race: a route whose instances are clusters of ONE
        # model target, no policy section. The adaptive budget drains the
        # main pool (clusters - 1) so a connectivity failure re-enters and
        # a healthy peer answers, and the redirect rides the 503 trigger
        # alone -- a deterministic 400/500 must still reach the client.
        four = [{"cluster": f"c{i}", "targetId": "1"} for i in range(1, 5)]
        collector, filters = self._run(monkeypatch, rendered=True, candidates=four)
        config = self._updates(collector)[0].rules[0].config
        assert config["maxReselections"] == 3
        assert config["fallbackMaxReselections"] == 0
        # valve: 2 + 3 + 0
        assert filters == [(True, 5, True, ["503"])]

    def test_narrow_trigger_installs_before_the_pool(self, monkeypatch):
        # The exact-503 trigger can never mask an application error, so
        # installing it may run ahead of the rule: plain -> 503 is the
        # first scale-up (dispatches into not-yet-created clusters get
        # their re-entry before the pool appears), and class -> 503 is a
        # fallback tier being removed (the wide trigger must be withdrawn
        # before the tier-less pool is published, or a deterministic 400
        # drains and answers as no_candidate).
        four = [{"cluster": f"c{i}", "targetId": "1"} for i in range(1, 5)]
        self._run(monkeypatch, rendered=True, candidates=four, filter_state="plain")
        assert self.write_order == ["filter", "flush"]

        self._run(
            monkeypatch,
            rendered=True,
            candidates=four,
            filter_state="redirectclass",
        )
        assert self.write_order == ["filter", "flush"]

    def test_wide_and_withdrawing_transitions_follow_the_pool(self, monkeypatch):
        # Initial switch (no filter): candidates must precede the
        # cluster_header. A class trigger never runs ahead of the pool
        # that answers it: adding a first fallback to a PLAIN route (the
        # 400 would mask on a tier-less pool) and widening an existing
        # 503 redirect to classes both flush first. Scale-down keeps
        # rule-first too: the pool contracts while dispatches into the
        # retiring cluster still have their (503-only) re-entry.
        one = [{"cluster": "c", "targetId": "1"}]
        two = one + [{"cluster": "d", "targetId": "1"}]
        with_fallback = two + [{"cluster": "f", "targetId": "3", "fallback": True}]
        cases = [
            dict(candidates=two, filter_state="absent"),
            dict(candidates=with_fallback, filter_state="plain"),
            # live 503 with valve 3: the class install's new valve is
            # 2+0+0=2 (fallback routes keep the drain default off), so
            # nothing grows and the widening stays rule-first.
            dict(
                candidates=with_fallback,
                filter_state="redirect503",
                filter_valve=3,
            ),
            dict(
                candidates=one,
                meta={"lb": {"max_reselections": 0}},
                filter_state="redirect503",
            ),
        ]
        for kwargs in cases:
            self._run(monkeypatch, rendered=True, **kwargs)
            assert self.write_order == ["flush", "filter"], kwargs

    def test_withdrawing_a_wide_trigger_runs_ahead_of_the_rule(self, monkeypatch):
        # Coverage removal from a class redirect splits by what remains:
        # a route that keeps no re-selection at all must lose the wide
        # trigger before the no-fallback rule publishes (400 masking),
        # while the 503-only withdrawal path of the narrow tests covers
        # the rest.
        one = [{"cluster": "c", "targetId": "1"}]
        self._run(
            monkeypatch,
            rendered=True,
            candidates=one,
            filter_state="redirectclass",
        )
        assert self.write_order == ["filter", "flush"]

    def test_published_provider_pool_blocks_the_plain_staging(self, monkeypatch):
        # A route whose LIVE rule still carries a provider (its filter
        # annotation says so) must not get the narrow trigger staged: the
        # old zero-budget rule would answer the provider's genuine 503s
        # (load-sheds with Retry-After) with no_candidate until the new
        # rule lands. Rule-first, the window costs only the transient
        # visible 503 that predated this change.
        four = [{"cluster": f"c{i}", "targetId": "1"} for i in range(1, 5)]
        self._run(
            monkeypatch,
            rendered=True,
            candidates=four,
            filter_state="plain",
            filter_provider=True,
        )
        assert self.write_order == ["flush", "filter"]
        # The same live state with the instances annotation -- or with no
        # annotation at all (a pre-upgrade cluster, read instances-only) --
        # stages.
        self._run(
            monkeypatch,
            rendered=True,
            candidates=four,
            filter_state="plain",
            filter_provider=False,
        )
        assert self.write_order == ["filter", "flush"]
        self._run(monkeypatch, rendered=True, candidates=four, filter_state="plain")
        assert self.write_order == ["filter", "flush"]

    def test_valve_growth_runs_ahead_of_the_larger_pool(self, monkeypatch):
        # 2 -> 6 clusters on a draining route: publishing maxReselections=5
        # while the live valve still caps at 3 surfaces 503s before the
        # chain can reach the healthy fifth or sixth candidate, so the
        # bigger valve lands first. An equal valve keeps rule-first.
        six = [{"cluster": f"c{i}", "targetId": "1"} for i in range(1, 7)]
        two = six[:2]
        self._run(
            monkeypatch,
            rendered=True,
            candidates=six,
            filter_state="redirect503",
            filter_valve=3,
        )
        assert self.write_order == ["filter", "flush"]
        self._run(
            monkeypatch,
            rendered=True,
            candidates=two,
            filter_state="redirect503",
            filter_valve=7,
        )
        assert self.write_order == ["flush", "filter"]

    def test_unanswerable_probe_aborts_the_pass(self, monkeypatch):
        # A probe that times out or 5xxs must not guess: guessing absent
        # flushes a tier-less rule under a possibly-live wide matcher
        # (application errors drain into no_candidate), and the failed
        # filter write would leave that mismatch until a later event.
        # The raise propagates -- dispatch_route_reconcile aborts the
        # pass, so NEITHER resource is written and the retry starts from
        # a fresh probe. A confirmed 404 still reads as absent above.
        from kubernetes_asyncio.client import ApiException

        class _TimeoutApi:
            async def get_envoyfilter(self, namespace, name):
                raise ApiException(status=504, reason="gateway timeout")

        four = [{"cluster": f"c{i}", "targetId": "1"} for i in range(1, 5)]
        with pytest.raises(ApiException):
            self._run(
                monkeypatch,
                rendered=True,
                candidates=four,
                api=_TimeoutApi(),
            )
        assert self.write_order == []

    def test_ceiling_prewrite_widens_the_predicate_only_after_the_rule(
        self, monkeypatch
    ):
        # Fallback added to a draining 503 route with a growing ceiling:
        # the ceiling must accommodate the new budgets before the rule
        # takes effect, but the class widening must trail the tier
        # candidates the flush publishes -- so the pass writes twice,
        # 503-armed first, classes last, with the flush between.
        two = [{"cluster": "c", "targetId": "1"}, {"cluster": "d", "targetId": "1"}]
        with_fb = two + [
            {"cluster": "f", "targetId": "3", "fallback": True},
            {"cluster": "g", "targetId": "4", "fallback": True},
        ]
        _, filters = self._run(
            monkeypatch,
            rendered=True,
            candidates=with_fb,
            meta={"lb": {"fallback_max_reselections": 3}},
            filter_state="redirect503",
            filter_valve=3,
        )
        assert self.write_order == ["filter", "flush", "filter"]
        # first write: narrow predicate, grown valve (2 + main budget 0
        # (fallback route keeps the drain default off) + 3 fb = 5 > 3);
        # second write: the tier's class trigger, same ceiling.
        assert filters[0] == (True, 5, True, ["503"])
        assert filters[1] == (True, 5, True, ["4xx", "5xx"])

    def test_staged_narrowing_keeps_the_larger_valve(self, monkeypatch):
        # Fallback tier removed while the new main budget is smaller: the
        # staged write runs ahead of the rule, and a ceiling below the
        # live one would truncate the chains the PUBLISHED budgets still
        # walk (a 503 chain that should reach the fourth fallback
        # candidate surfaces instead). The staged valve takes the max;
        # the rule-first write of a later event shrinks it back.
        two = [{"cluster": "c", "targetId": "1"}, {"cluster": "d", "targetId": "1"}]
        _, filters = self._run(
            monkeypatch,
            rendered=True,
            candidates=two,
            filter_state="redirectclass",
            filter_valve=5,
        )
        # new_valve would be 2 + 1 = 3; staged keeps the live 5.
        assert filters == [(True, 5, True, ["503"])]
        assert self.write_order == ["filter", "flush"]

    def test_provider_joining_a_draining_pool_withdraws_the_trigger_first(
        self, monkeypatch
    ):
        # Adding a provider to an already-draining pool: the new rule
        # turns re-selection off (provider pools keep the opt-in), and
        # while it sits under the live 503 trigger the provider's genuine
        # load-shed would drain into no_candidate. The redirect goes
        # first; the window costs one transient visible 503 (the old
        # behavior), never a masked one.
        with_provider = [{"cluster": "c", "targetId": "1"}] + [
            {"cluster": "p", "targetId": "2", "kind": "provider"}
        ]
        self._run(
            monkeypatch,
            rendered=True,
            candidates=with_provider,
            filter_state="redirect503",
            filter_valve=3,
        )
        assert self.write_order == ["filter", "flush"]

    def test_contraction_defers_503_redirect_withdrawal_until_deadline(
        self, monkeypatch
    ):
        # Contracting a managed-instance route from two clusters to one
        # flushes the contracted candidate rule first, keeps the narrow
        # 503 redirect armed with a deadline annotation so RDS cannot
        # outpace ECDS, preserves the same deadline on repeat passes
        # inside the window, and removes the redirect once the deadline
        # elapses.
        one = [{"cluster": "a", "targetId": "1"}]

        collector, filters = self._run(
            monkeypatch,
            rendered=True,
            candidates=one,
            filter_state="redirect503",
            filter_valve=3,
            now=1000.0,
        )
        assert self.write_order == ["flush", "filter"]
        assert self._updates(collector)[0].rules[0].config["candidates"] == one
        assert self._updates(collector)[0].rules[0].config["maxReselections"] == 0
        assert filters == [(True, 3, True, ["503"])]
        assert self.filter_withdraw_after == ["1010.000"]
        assert self.scheduled == [(1, pytest.approx(10.0))]

        # A repeat reconcile inside the window keeps the original deadline
        # instead of pushing it out.
        _, filters = self._run(
            monkeypatch,
            rendered=True,
            candidates=one,
            filter_state="redirect503",
            filter_valve=3,
            filter_withdraw_after="1010.000",
            now=1002.5,
        )
        assert self.write_order == ["flush", "filter"]
        assert filters == [(True, 3, True, ["503"])]
        assert self.filter_withdraw_after == ["1010.000"]
        assert self.scheduled == [(1, pytest.approx(7.5))]

        # Once the settle window elapses, the redirect and its deadline
        # annotation are removed.
        _, filters = self._run(
            monkeypatch,
            rendered=True,
            candidates=one,
            filter_state="redirect503",
            filter_valve=3,
            filter_withdraw_after="1010.000",
            now=1010.0,
        )
        assert self.write_order == ["flush", "filter"]
        assert filters == [(True, None, False, ["503"])]
        assert self.filter_withdraw_after == [None]
        assert self.scheduled == []

    def test_contraction_clamps_future_withdraw_deadline(self, monkeypatch):
        # A recorded deadline further ahead than now + delay (e.g. after a
        # backward wall-clock step) is clamped so withdrawal still completes
        # within one settle window.
        one = [{"cluster": "a", "targetId": "1"}]
        _, filters = self._run(
            monkeypatch,
            rendered=True,
            candidates=one,
            filter_state="redirect503",
            filter_valve=3,
            filter_withdraw_after="2000.000",
            now=1000.0,
        )
        assert filters == [(True, 3, True, ["503"])]
        assert self.filter_withdraw_after == ["1010.000"]
        assert self.scheduled == [(1, pytest.approx(10.0))]

    def test_explicit_zero_reselection_withdraws_without_deferral(self, monkeypatch):
        # An explicit max_reselections: 0 opts out of re-selection
        # immediately after the rule flush without scheduling a deferral.
        one = [{"cluster": "a", "targetId": "1"}]
        _, filters = self._run(
            monkeypatch,
            rendered=True,
            candidates=one,
            meta={"lb": {"max_reselections": 0}},
            filter_state="redirect503",
            filter_valve=3,
            now=1000.0,
        )
        assert self.write_order == ["flush", "filter"]
        assert filters == [(True, None, False, ["503"])]
        assert self.filter_withdraw_after == [None]
        assert self.scheduled == []

    def test_without_scheduler_contraction_does_not_defer(self, monkeypatch):
        # Deferring withdrawal requires a follow-up scheduler; without one,
        # contraction withdraws after the rule flush instead of stranding
        # an unscheduled deadline annotation on the EnvoyFilter.
        one = [{"cluster": "a", "targetId": "1"}]
        _, filters = self._run(
            monkeypatch,
            rendered=True,
            candidates=one,
            filter_state="redirect503",
            filter_valve=3,
            now=1000.0,
            with_scheduler=False,
        )
        assert self.write_order == ["flush", "filter"]
        assert filters == [(True, None, False, ["503"])]
        assert self.filter_withdraw_after == [None]

    @pytest.mark.parametrize(
        "live_valve,expected_valve",
        [
            (4, 4),
            (0, 3),
        ],
    )
    def test_deferred_withdrawal_preserves_live_valve_and_floors_zero(
        self, monkeypatch, live_valve, expected_valve
    ):
        # Contracting 3 -> 1 keeps the live valve (4) intact so multi-hop
        # drain chains stay valid; a valveless legacy filter defaults to 3.
        one = [{"cluster": "a", "targetId": "1"}]
        _, filters = self._run(
            monkeypatch,
            rendered=True,
            candidates=one,
            filter_state="redirect503",
            filter_valve=live_valve,
            now=1000.0,
        )
        assert filters == [(True, expected_valve, True, ["503"])]
        assert self.filter_withdraw_after == ["1010.000"]

    def test_explicit_nonzero_budget_defers_for_instances_not_providers(
        self, monkeypatch
    ):
        # An explicit non-zero max_reselections contracting to a single
        # managed instance still defers withdrawal; contracting to a
        # provider withdraws the 503 trigger ahead of the rule instead.
        one_instance = [{"cluster": "a", "targetId": "1"}]
        _, filters = self._run(
            monkeypatch,
            rendered=True,
            candidates=one_instance,
            meta={"lb": {"max_reselections": 1}},
            filter_state="redirect503",
            filter_valve=3,
            now=1000.0,
        )
        assert self.write_order == ["flush", "filter"]
        assert filters == [(True, 3, True, ["503"])]
        assert self.filter_withdraw_after == ["1010.000"]

        one_provider = [{"cluster": "p", "targetId": "2", "kind": "provider"}]
        _, filters = self._run(
            monkeypatch,
            rendered=True,
            candidates=one_provider,
            meta={"lb": {"max_reselections": 1}},
            filter_state="redirect503",
            filter_valve=3,
            now=1000.0,
        )
        assert self.write_order == ["filter", "flush"]
        assert filters == [(True, None, False, ["503"])]
        assert self.filter_withdraw_after == [None]

    @pytest.mark.parametrize("raw", [None, "not-a-number", "nan", "inf", "-inf"])
    def test_parse_withdraw_after_ignores_invalid_values(self, raw):
        from gpustack.routes.plugins.lb.reconciler import (
            LB_REDIRECT_WITHDRAW_AFTER_ANNOTATION,
            _parse_withdraw_after,
        )

        annotations = (
            {LB_REDIRECT_WITHDRAW_AFTER_ANNOTATION: raw} if raw is not None else {}
        )
        assert _parse_withdraw_after(annotations) is None

    def test_provider_or_scale_up_clears_deferred_withdrawal(self, monkeypatch):
        # Joining a provider withdraws the 503 trigger ahead of the rule
        # and drops the deadline; scaling back to two managed clusters
        # keeps the 503 trigger active and clears the deadline.
        with_provider = [
            {"cluster": "a", "targetId": "1"},
            {"cluster": "p", "targetId": "2", "kind": "provider"},
        ]
        _, filters = self._run(
            monkeypatch,
            rendered=True,
            candidates=with_provider,
            filter_state="redirect503",
            filter_valve=3,
            filter_withdraw_after="1010.000",
            now=1001.0,
        )
        assert self.write_order == ["filter", "flush"]
        assert filters == [(True, None, False, ["503"])]
        assert self.filter_withdraw_after == [None]
        assert self.scheduled == []

        two = [
            {"cluster": "a", "targetId": "1"},
            {"cluster": "b", "targetId": "1"},
        ]
        _, filters = self._run(
            monkeypatch,
            rendered=True,
            candidates=two,
            filter_state="redirect503",
            filter_valve=3,
            filter_withdraw_after="1010.000",
            now=1001.0,
        )
        assert self.write_order == ["flush", "filter"]
        assert filters == [(True, 3, True, ["503"])]
        assert self.filter_withdraw_after == [None]
        assert self.scheduled == []

    def test_two_to_one_contraction_preserves_reselection_across_stale_wasm_window(
        self, monkeypatch
    ):
        # End-to-end 2 -> 1 contraction under continuous traffic where the
        # EnvoyFilter RDS update reaches Envoy ahead of the WasmPlugin ECDS
        # candidate update. While Envoy still runs the two-cluster Wasm
        # rule (and for any in-flight dispatch to the withdrawn worker B),
        # the retained 503 redirect re-enters the route and reaches healthy
        # replica A; once the settle window elapses, the follow-up pass
        # withdraws the redirect cleanly.
        import asyncio
        from types import SimpleNamespace

        from gpustack.gateway import utils as gateway_utils
        from gpustack.routes.plugins.artifacts import RouteArtifactCollector
        from gpustack.routes.plugins.lb import reconciler as rec

        clock = {"now": 1000.0}
        monkeypatch.setattr(rec.time, "time", lambda: clock["now"])

        wasm_spec = WasmPluginSpec(matchRules=[])
        istio_api = _InMemoryIstioApi()

        async def fake_ensure_wasm_plugin(api, name, namespace, spec_diff, **kw):
            nonlocal wasm_spec
            wasm_spec = spec_diff(wasm_spec)

        monkeypatch.setattr(
            gateway_utils, "ensure_wasm_plugin", fake_ensure_wasm_plugin
        )

        route = ModelRoute(id=1, name="r", targets=0, ready_targets=0)
        pool = [
            {"cluster": "outbound|80||inst-a.static", "targetId": "1"},
            {"cluster": "outbound|80||inst-b.static", "targetId": "1"},
        ]
        scheduled = []

        async def fake_one_by_id(cls, session, id, **kw):
            return route

        async def fake_render(session, r):
            return rec.RenderedRoute(list(pool), {"1": {"*": "qwen"}}, [])

        async def fake_targets(cls, session, field, value, **kw):
            return [
                SimpleNamespace(
                    id=1, deleted_at=None, groups=[], fallback_status_codes=None
                )
            ]

        monkeypatch.setattr(rec.ModelRoute, "one_by_id", classmethod(fake_one_by_id))
        monkeypatch.setattr(
            rec.ModelRouteTarget, "all_by_field", classmethod(fake_targets)
        )
        monkeypatch.setattr(rec, "render_route", fake_render)

        cfg = SimpleNamespace(
            gateway_plugin={},
            gateway_plugin_server_url=None,
            gateway_mode="external",
            gateway_namespace="ns",
            get_namespace=lambda: "ns",
        )
        filter_key = envoy_filter_name("ai-route-route-1.internal")

        async def reconcile_once():
            await sync_model_route_lb(
                cfg=cfg,
                session=None,
                collector=RouteArtifactCollector(),
                istio_networking_api=istio_api,
                model_route=route,
                ingress_name="ai-route-route-1.internal",
                event_is_delete=False,
                schedule_reconcile=lambda rid, delay: scheduled.append((rid, delay)),
            )

        # 1. Steady two-cluster route.
        asyncio.run(reconcile_once())
        stale_wasm_rule = dict(wasm_spec.matchRules[0].config)
        assert [c["cluster"] for c in stale_wasm_rule["candidates"]] == [
            "outbound|80||inst-a.static",
            "outbound|80||inst-b.static",
        ]
        assert (
            rec._probe_live_filter(istio_api.filters[filter_key]).trigger
            == rec.LIVE_503
        )

        # 2. Worker B is marked unreachable; pool contracts to [A].
        pool = [pool[0]]
        asyncio.run(reconcile_once())
        fresh_wasm_rule = dict(wasm_spec.matchRules[0].config)
        assert [c["cluster"] for c in fresh_wasm_rule["candidates"]] == [
            "outbound|80||inst-a.static"
        ]
        assert scheduled == [(1, pytest.approx(10.0))]

        # 3. RDS has applied the EnvoyFilter update, while Envoy still
        # runs the stale [A, B] Wasm rule: a dispatch to B recovers on A.
        status, attempts = _simulate_gateway_dispatch(
            istio_api.filters[filter_key],
            stale_wasm_rule,
            "outbound|80||inst-b.static",
        )
        assert status == 200
        assert attempts == [
            ("outbound|80||inst-b.static", 503),
            ("outbound|80||inst-a.static", 200),
        ]

        # 4. Envoy loads the contracted [A] Wasm rule; an in-flight call
        # that started on B still re-enters onto A, and new calls hit A.
        status, attempts = _simulate_gateway_dispatch(
            istio_api.filters[filter_key],
            fresh_wasm_rule,
            "outbound|80||inst-b.static",
        )
        assert status == 200
        assert attempts == [
            ("outbound|80||inst-b.static", 503),
            ("outbound|80||inst-a.static", 200),
        ]
        status, attempts = _simulate_gateway_dispatch(
            istio_api.filters[filter_key],
            fresh_wasm_rule,
            "outbound|80||inst-a.static",
        )
        assert status == 200
        assert attempts == [("outbound|80||inst-a.static", 200)]

        # 5. Settle window elapses; the scheduled follow-up removes the
        # 503 redirect and its deadline annotation.
        clock["now"] = 1010.0
        scheduled.clear()
        asyncio.run(reconcile_once())
        final_live = rec._probe_live_filter(istio_api.filters[filter_key])
        assert final_live.trigger == rec.LIVE_PLAIN
        assert final_live.withdraw_after is None
        assert scheduled == []
        status, attempts = _simulate_gateway_dispatch(
            istio_api.filters[filter_key],
            fresh_wasm_rule,
            "outbound|80||inst-a.static",
        )
        assert status == 200
        assert attempts == [("outbound|80||inst-a.static", 200)]

    def test_single_cluster_defers_envoy_filter_with_post_flush_monotonic_window(
        self, monkeypatch
    ):
        # Single-cluster 0 -> 1 recovery flushes the WasmPlugin rule and
        # defers installing cluster_header for a full settle window measured
        # AFTER collector.flush completes (using monotonic time so slow
        # flushes and wall-clock jumps cannot compress or stretch the window).
        from gpustack.routes.plugins.lb import reconciler as rec

        monkeypatch.setattr(rec, "_PENDING_ENVOY_FILTER_DEADLINES", {})
        mono = {"t": 1000.0}
        wall = {"t": 5000.0}
        monkeypatch.setattr(rec.time, "monotonic", lambda: mono["t"])
        monkeypatch.setattr(rec.time, "time", lambda: wall["t"])

        one = [
            {
                "cluster": "outbound|80||model-1-1.static",
                "targetId": "1",
                "kind": "instance",
                "modelName": "qwen",
            }
        ]

        # Pass 1: flush takes 4.0s (e.g. two 409 retries) and wall clock
        # jumps backward by 100s mid-flush; deadline is stamped post-flush
        # at 1004.0 + 3.0 = 1007.0, so Envoy gets the full 3.0s window.
        def slow_flush():
            mono["t"] += 4.0
            wall["t"] -= 100.0

        _, filters = self._run(
            monkeypatch,
            rendered=True,
            candidates=one,
            filter_state="absent",
            ingress_absent=True,
            flush_action="edit",
            on_flush=slow_flush,
        )
        assert self.write_order == ["flush"]
        assert filters == []
        assert self.scheduled == [(1, pytest.approx(3.0))]

        # Repeat reconcile inside the window (same config, noop flush)
        # keeps the original deadline without extending it.
        mono["t"] = 1005.0
        _, filters = self._run(
            monkeypatch,
            rendered=True,
            candidates=one,
            filter_state="absent",
            ingress_absent=False,
            flush_action="noop",
        )
        assert self.write_order == ["flush"]
        assert filters == []
        assert self.scheduled == [(1, pytest.approx(2.0))]

        # Pass 2 once the monotonic deadline elapses installs the filter
        # and clears the pending deadline.
        mono["t"] = 1007.0
        _, filters = self._run(
            monkeypatch,
            rendered=True,
            candidates=one,
            filter_state="absent",
            ingress_absent=False,
            flush_action="noop",
        )
        assert self.write_order == ["flush", "filter"]
        assert filters == [(True, None, False, ["503"])]
        assert self.scheduled == []
        assert 1 not in rec._PENDING_ENVOY_FILTER_DEADLINES

        # Steady state (filter live, Ingress present) skips deferral.
        mono["t"] = 1008.0
        _, filters = self._run(
            monkeypatch,
            rendered=True,
            candidates=one,
            filter_state="plain",
            ingress_absent=False,
            flush_action="noop",
        )
        assert self.write_order == ["flush", "filter"]
        assert self.scheduled == []

    def test_config_change_at_expiry_refreshes_deadline_and_write_error_preserves_it(
        self, monkeypatch
    ):
        # Replacing the single instance A -> B right at expiry mints a fresh
        # post-flush settle window for B instead of installing cluster_header
        # with zero settle time. If installing the filter on Pass 2 fails
        # transiently, the expired deadline is preserved so retry installs
        # immediately rather than waiting another 3s.
        from gpustack.routes.plugins.lb import reconciler as rec

        monkeypatch.setattr(rec, "_PENDING_ENVOY_FILTER_DEADLINES", {})
        mono = {"t": 2000.0}
        monkeypatch.setattr(rec.time, "monotonic", lambda: mono["t"])

        inst_a = [
            {
                "cluster": "outbound|80||model-1-1.static",
                "targetId": "1",
                "kind": "instance",
                "modelName": "qwen",
            }
        ]
        inst_b = [
            {
                "cluster": "outbound|80||model-1-2.static",
                "targetId": "1",
                "kind": "instance",
                "modelName": "qwen",
            }
        ]

        # Pass 1 for A.
        _, filters = self._run(
            monkeypatch,
            rendered=True,
            candidates=inst_a,
            filter_state="absent",
            ingress_absent=True,
            flush_action="edit",
        )
        assert filters == []
        assert self.scheduled == [(1, pytest.approx(3.0))]

        # Right at A's expiry (t=2003.0), instance A is replaced by B.
        mono["t"] = 2003.0
        _, filters = self._run(
            monkeypatch,
            rendered=True,
            candidates=inst_b,
            filter_state="absent",
            ingress_absent=False,
            flush_action="edit",
        )
        assert filters == []
        assert self.scheduled == [(1, pytest.approx(3.0))]

        # At B's expiry (t=2006.0), a transient filter write error preserves
        # the expired pending entry so the next retry installs immediately.
        mono["t"] = 2006.0

        async def failing_filter(*args, **kwargs):
            raise RuntimeError("transient 503")

        # Install the failing filter inside a direct call after arming B.
        saved_pending = rec._PENDING_ENVOY_FILTER_DEADLINES[1]
        assert saved_pending[0] == pytest.approx(2006.0)
        with pytest.raises(RuntimeError, match="transient 503"):
            import asyncio

            monkeypatch.setattr(rec, "_ensure_envoy_filter", failing_filter)
            asyncio.run(
                rec._apply_deferred_envoy_filter(
                    route_id=1,
                    filter_kwargs={"present": True},
                    live=rec._LiveFilter(rec.LIVE_ABSENT, 0, False),
                    ingress_absent=False,
                    mapper_action="noop",
                    digest=saved_pending[1],
                    schedule_reconcile=lambda rid, d: None,
                )
            )
        assert rec._PENDING_ENVOY_FILTER_DEADLINES[1] == saved_pending

        # Retry at t=2006.5 installs immediately and clears pending state.
        mono["t"] = 2006.5
        _, filters = self._run(
            monkeypatch,
            rendered=True,
            candidates=inst_b,
            filter_state="absent",
            ingress_absent=False,
            flush_action="noop",
        )
        assert filters == [(True, None, False, ["503"])]
        assert self.scheduled == []
        assert 1 not in rec._PENDING_ENVOY_FILTER_DEADLINES

    def test_stale_envoy_filter_with_absent_ingress_is_deleted_and_deferred(
        self, monkeypatch
    ):
        # Partial 1 -> 0 teardown can delete the Ingress and strip the Wasm
        # rule while leaving a stale EnvoyFilter behind. On 0 -> 1 recovery
        # with ingress_absent=True, the stale filter is deleted ahead of
        # recreating the Ingress and re-installed only after the settle window.
        from gpustack.routes.plugins.lb import reconciler as rec

        monkeypatch.setattr(rec, "_PENDING_ENVOY_FILTER_DEADLINES", {})
        mono = {"t": 3000.0}
        monkeypatch.setattr(rec.time, "monotonic", lambda: mono["t"])
        one = [
            {
                "cluster": "outbound|80||model-1-1.static",
                "targetId": "1",
                "kind": "instance",
                "modelName": "qwen",
            }
        ]

        _, filters = self._run(
            monkeypatch,
            rendered=True,
            candidates=one,
            filter_state="plain",
            ingress_absent=True,
            flush_action="edit",
        )
        assert self.write_order == ["flush", "filter"]
        assert filters == [(False, None, False, ["503"])]
        assert self.scheduled == [(1, pytest.approx(3.0))]

        mono["t"] = 3003.0
        _, filters = self._run(
            monkeypatch,
            rendered=True,
            candidates=one,
            filter_state="absent",
            ingress_absent=False,
            flush_action="noop",
        )
        assert filters == [(True, None, False, ["503"])]
        assert self.scheduled == []

    def test_skipped_mapper_flush_refuses_to_install_envoy_filter(self, monkeypatch):
        # When gpustack-model-mapper CR is missing or unmanaged, flush reports
        # "skipped". Installing cluster_header without published candidates
        # would guarantee 503 NC, so the filter stays absent (and any stale
        # filter over an absent Ingress is removed).
        from gpustack.routes.plugins.lb import reconciler as rec

        monkeypatch.setattr(rec, "_PENDING_ENVOY_FILTER_DEADLINES", {})
        one = [
            {
                "cluster": "outbound|80||model-1-1.static",
                "targetId": "1",
                "kind": "instance",
                "modelName": "qwen",
            }
        ]

        _, filters = self._run(
            monkeypatch,
            rendered=True,
            candidates=one,
            filter_state="absent",
            ingress_absent=True,
            flush_action="skipped",
        )
        assert filters == []
        assert self.scheduled == []
        assert 1 not in rec._PENDING_ENVOY_FILTER_DEADLINES

        # Stale filter left over an absent Ingress is deleted when skipped.
        _, filters = self._run(
            monkeypatch,
            rendered=True,
            candidates=one,
            filter_state="plain",
            ingress_absent=True,
            flush_action="skipped",
        )
        assert filters == [(False, None, False, ["503"])]
        assert self.scheduled == []

    @pytest.mark.parametrize(
        "kwargs",
        [
            # Multi-cluster route installs EnvoyFilter immediately.
            dict(
                candidates=[
                    {"cluster": "outbound|80||model-1-1.static", "targetId": "1"},
                    {"cluster": "outbound|80||model-1-2.static", "targetId": "1"},
                ]
            ),
            # External provider relies on ai-proxy deny sentinel.
            dict(
                candidates=[
                    {
                        "cluster": "outbound|80||provider-1.static",
                        "targetId": "1",
                        "kind": "provider",
                    }
                ]
            ),
            # Cold-start Activator entries (static and dns).
            dict(
                candidates=[
                    {"cluster": "outbound|80||model-1-0.static", "targetId": "1"}
                ]
            ),
            dict(
                candidates=[
                    {"cluster": "outbound|8000||model-1-0.dns", "targetId": "1"}
                ]
            ),
            # Fallback tier.
            dict(
                candidates=[
                    {"cluster": "outbound|80||model-1-1.static", "targetId": "1"},
                    {
                        "cluster": "outbound|80||model-2-1.static",
                        "targetId": "2",
                        "fallback": True,
                    },
                ]
            ),
            # Active target groups.
            dict(
                candidates=[
                    {
                        "cluster": "outbound|80||model-1-1.static",
                        "targetId": "1",
                        "groups": ["long"],
                    }
                ],
                meta={
                    "lb": {"groups": [{"name": "long", "match": {"has_image": True}}]}
                },
            ),
            # No scheduler wired.
            dict(
                candidates=[
                    {"cluster": "outbound|80||model-1-1.static", "targetId": "1"}
                ],
                with_scheduler=False,
            ),
        ],
    )
    def test_ineligible_routes_install_envoy_filter_immediately(
        self, monkeypatch, kwargs
    ):
        from gpustack.routes.plugins.lb import reconciler as rec

        monkeypatch.setattr(rec, "_PENDING_ENVOY_FILTER_DEADLINES", {})
        _, filters = self._run(
            monkeypatch,
            rendered=True,
            filter_state="absent",
            ingress_absent=True,
            flush_action="edit",
            **kwargs,
        )
        assert len(filters) == 1
        assert filters[0][0] is True
        assert self.scheduled == []

    def test_lora_override_mismatch_is_excluded_while_matching_and_plain_aliases_defer(
        self, monkeypatch
    ):
        # A LoRA target whose overridden_model_name differs from both the
        # route alias and the deployment's base model name needs the LB
        # finisher rewrite before serving, whereas a standard deployment
        # alias (overridden_model_name=None) or an exact-name LoRA route
        # qualifies for deferred EnvoyFilter installation.
        from types import SimpleNamespace

        from gpustack.routes.plugins.lb import reconciler as rec

        monkeypatch.setattr(rec, "_PENDING_ENVOY_FILTER_DEADLINES", {})
        mono = {"t": 4000.0}
        monkeypatch.setattr(rec.time, "monotonic", lambda: mono["t"])

        target_row = SimpleNamespace(
            id=1, model_id=10, overridden_model_name="qwen:lora-a"
        )
        model_row = SimpleNamespace(id=10, name="qwen")

        async def fake_target_one(cls, session, id, **kw):
            return target_row

        async def fake_model_one(cls, session, id, **kw):
            return model_row

        monkeypatch.setattr(
            rec.ModelRouteTarget, "one_by_id", classmethod(fake_target_one)
        )
        monkeypatch.setattr(rec.Model, "one_by_id", classmethod(fake_model_one))

        lora_candidate = [
            {
                "cluster": "outbound|80||model-10-1.static",
                "targetId": "1",
                "kind": "instance",
                "modelName": "qwen:lora-a",
            }
        ]

        # Renamed route alias -> LoRA adapter: excluded (installs immediately).
        _, filters = self._run(
            monkeypatch,
            rendered=True,
            candidates=lora_candidate,
            filter_state="absent",
            ingress_absent=True,
            effective_name="team-a/custom-alias",
            flush_action="edit",
            session=object(),
        )
        assert filters == [(True, None, False, ["503"])]
        assert self.scheduled == []

        # Route name matches the LoRA adapter name directly: qualifies.
        _, filters = self._run(
            monkeypatch,
            rendered=True,
            candidates=lora_candidate,
            filter_state="absent",
            ingress_absent=True,
            effective_name="qwen:lora-a",
            flush_action="edit",
            session=object(),
        )
        assert filters == []
        assert self.scheduled == [(1, pytest.approx(3.0))]
        rec.clear_deferred_envoy_filter_deadline(1)

        # Standard deployment target (overridden_model_name=None) behind an
        # Org-prefixed alias: ai-proxy wildcard maps "*" -> "qwen", so it
        # qualifies.
        target_row = SimpleNamespace(id=1, model_id=10, overridden_model_name=None)
        _, filters = self._run(
            monkeypatch,
            rendered=True,
            candidates=[
                {
                    "cluster": "outbound|80||model-10-1.static",
                    "targetId": "1",
                    "kind": "instance",
                    "modelName": "qwen",
                }
            ],
            filter_state="absent",
            ingress_absent=True,
            effective_name="team-a/qwen",
            flush_action="edit",
            session=object(),
        )
        assert filters == []
        assert self.scheduled == [(1, pytest.approx(3.0))]
        rec.clear_deferred_envoy_filter_deadline(1)

    def test_mid_window_teardown_and_scale_up_clear_pending_filter_deadline(
        self, monkeypatch
    ):
        from gpustack.routes.plugins.lb import reconciler as rec

        monkeypatch.setattr(rec, "_PENDING_ENVOY_FILTER_DEADLINES", {})
        mono = {"t": 5000.0}
        monkeypatch.setattr(rec.time, "monotonic", lambda: mono["t"])
        one = [
            {
                "cluster": "outbound|80||model-1-1.static",
                "targetId": "1",
                "kind": "instance",
                "modelName": "qwen",
            }
        ]
        two = one + [
            {
                "cluster": "outbound|80||model-1-2.static",
                "targetId": "1",
                "kind": "instance",
                "modelName": "qwen",
            }
        ]

        # Arm deferral on 0 -> 1.
        _, filters = self._run(
            monkeypatch,
            rendered=True,
            candidates=one,
            filter_state="absent",
            ingress_absent=True,
            flush_action="edit",
        )
        assert filters == []
        assert 1 in rec._PENDING_ENVOY_FILTER_DEADLINES

        # Mid-window teardown (0 -> 1 -> 0) clears deadline and deletes cleanly.
        _, filters = self._run(
            monkeypatch,
            rendered=False,
            filter_state="absent",
            ingress_absent=True,
        )
        assert filters == [(False, None, False, None)]
        assert 1 not in rec._PENDING_ENVOY_FILTER_DEADLINES

        # Re-arm 0 -> 1, then scale up 1 -> 2 mid-window: installs EnvoyFilter
        # with 503 re-selection and clears pending deadline.
        self._run(
            monkeypatch,
            rendered=True,
            candidates=one,
            filter_state="absent",
            ingress_absent=True,
            flush_action="edit",
        )
        assert 1 in rec._PENDING_ENVOY_FILTER_DEADLINES
        _, filters = self._run(
            monkeypatch,
            rendered=True,
            candidates=two,
            filter_state="absent",
            ingress_absent=False,
            flush_action="edit",
        )
        assert filters == [(True, 3, True, ["503"])]
        assert 1 not in rec._PENDING_ENVOY_FILTER_DEADLINES

    def test_expired_deadline_with_still_absent_ingress_does_not_oscillate_filter(
        self, monkeypatch
    ):
        # If Pass 1's Ingress creation failed so Pass 2 still sees
        # ingress_absent=True after the settle window elapsed, do NOT create
        # the EnvoyFilter until the Ingress actually exists (avoiding a
        # create/delete loop across retries).
        from gpustack.routes.plugins.lb import reconciler as rec

        monkeypatch.setattr(rec, "_PENDING_ENVOY_FILTER_DEADLINES", {})
        mono = {"t": 6000.0}
        monkeypatch.setattr(rec.time, "monotonic", lambda: mono["t"])
        one = [
            {
                "cluster": "outbound|80||model-1-1.static",
                "targetId": "1",
                "kind": "instance",
                "modelName": "qwen",
            }
        ]

        # Pass 1 arms 3s deadline.
        _, filters = self._run(
            monkeypatch,
            rendered=True,
            candidates=one,
            filter_state="absent",
            ingress_absent=True,
            flush_action="edit",
        )
        assert filters == []
        assert self.scheduled == [(1, pytest.approx(3.0))]

        # Pass 2 at expiry with Ingress still absent keeps filter absent and
        # schedules a prompt follow-up once the Ingress lands.
        mono["t"] = 6003.0
        _, filters = self._run(
            monkeypatch,
            rendered=True,
            candidates=one,
            filter_state="absent",
            ingress_absent=True,
            flush_action="noop",
        )
        assert filters == []
        assert 1 in rec._PENDING_ENVOY_FILTER_DEADLINES
        assert self.scheduled == [(1, pytest.approx(0.05))]

        # Pass 3 once Ingress exists installs EnvoyFilter immediately.
        mono["t"] = 6003.05
        _, filters = self._run(
            monkeypatch,
            rendered=True,
            candidates=one,
            filter_state="absent",
            ingress_absent=False,
            flush_action="noop",
        )
        assert filters == [(True, None, False, ["503"])]
        assert 1 not in rec._PENDING_ENVOY_FILTER_DEADLINES

    def test_aliased_video_and_decision_routes_do_not_defer_while_matching_names_do(
        self, monkeypatch
    ):
        # /v1/videos/sync and /v1/systemone pass through ai-proxy without
        # modelMapping rewrites, so aliased video/decision routes must not
        # defer EnvoyFilter installation; matching-name routes need no
        # rewrite and still qualify.
        from gpustack.routes.plugins.lb import reconciler as rec

        monkeypatch.setattr(rec, "_PENDING_ENVOY_FILTER_DEADLINES", {})
        mono = {"t": 7000.0}
        monkeypatch.setattr(rec.time, "monotonic", lambda: mono["t"])
        one = [
            {
                "cluster": "outbound|80||model-1-1.static",
                "targetId": "1",
                "kind": "instance",
                "modelName": "wan2",
            }
        ]

        for category in ("video", "decision"):
            _, filters = self._run(
                monkeypatch,
                rendered=True,
                candidates=one,
                categories=[category],
                effective_name="team-a/wan2",
                filter_state="absent",
                ingress_absent=True,
                flush_action="edit",
            )
            assert filters == [(True, None, False, ["503"])]
            assert self.scheduled == []

            _, filters = self._run(
                monkeypatch,
                rendered=True,
                candidates=one,
                categories=[category],
                effective_name="wan2",
                filter_state="absent",
                ingress_absent=True,
                flush_action="edit",
            )
            assert filters == []
            assert self.scheduled == [(1, pytest.approx(3.0))]
            rec.clear_deferred_envoy_filter_deadline(1)

            # Custom aliased route with empty route.categories pointing to a
            # video/decision Model must also be excluded via Model.categories.
            from types import SimpleNamespace

            target_row = SimpleNamespace(id=1, model_id=10, overridden_model_name=None)
            model_row = SimpleNamespace(id=10, name="wan2", categories=[category])

            async def fake_target_one(cls, session, id, _row=target_row, **kw):
                return _row

            async def fake_model_one(cls, session, id, _row=model_row, **kw):
                return _row

            monkeypatch.setattr(
                rec.ModelRouteTarget, "one_by_id", classmethod(fake_target_one)
            )
            monkeypatch.setattr(rec.Model, "one_by_id", classmethod(fake_model_one))
            _, filters = self._run(
                monkeypatch,
                rendered=True,
                candidates=one,
                categories=[],
                effective_name="prod-alias",
                filter_state="absent",
                ingress_absent=True,
                flush_action="edit",
                session=object(),
            )
            assert filters == [(True, None, False, ["503"])]
            assert self.scheduled == []

    def test_ineligible_stale_filter_with_absent_ingress_skips_prewrite_on_skipped_mapper(
        self, monkeypatch
    ):
        # When ingress_absent=True on an ineligible (two-cluster) route with
        # a stale plain EnvoyFilter and a skipped mapper flush, no prewrite
        # runs ahead of the flush; the stale filter is deleted cleanly once.
        from gpustack.routes.plugins.lb import reconciler as rec

        monkeypatch.setattr(rec, "_PENDING_ENVOY_FILTER_DEADLINES", {})
        two = [
            {"cluster": "outbound|80||model-1-1.static", "targetId": "1"},
            {"cluster": "outbound|80||model-1-2.static", "targetId": "1"},
        ]
        _, filters = self._run(
            monkeypatch,
            rendered=True,
            candidates=two,
            filter_state="plain",
            ingress_absent=True,
            flush_action="skipped",
        )
        assert self.write_order == ["flush", "filter"]
        assert filters == [(False, 3, True, ["503"])]

        # When the mapper flush succeeds, the stale filter is still updated
        # post-flush to the exact target spec before the Ingress is created.
        for stale_state in ("plain", "redirectclass"):
            _, filters = self._run(
                monkeypatch,
                rendered=True,
                candidates=two,
                filter_state=stale_state,
                ingress_absent=True,
                flush_action="edit",
            )
            assert self.write_order == ["flush", "filter"]
            assert filters == [(True, 3, True, ["503"])]

    def test_provider_pool_keeps_the_drain_default_off(self, monkeypatch):
        # A provider candidate answers with real application 503s (a
        # load-shed with a backoff hint), and the predicate cannot tell
        # them from Envoy's connectivity 503s on the bundled Envoy -- so
        # the drain default stays with managed-instance pools, and a pool
        # touching a provider behaves exactly as before: budgets 0, no
        # redirect, an explicit budget still installs the chain.
        provider = [{"cluster": "p", "targetId": "1", "kind": "provider"}]
        mixed = [{"cluster": "c", "targetId": "1"}] + provider
        collector, filters = self._run(monkeypatch, rendered=True, candidates=mixed)
        config = self._updates(collector)[0].rules[0].config
        assert config["maxReselections"] == 0
        assert filters == [(True, None, False, ["503"])]

        collector, filters = self._run(
            monkeypatch,
            rendered=True,
            meta={"lb": {"max_reselections": 1}},
            candidates=mixed,
        )
        assert filters == [(True, 3, True, ["503"])]

    def test_fallback_tier_route_keeps_failover_default(self, monkeypatch):
        # Configuring a fallback tier says the first failure belongs there:
        # the adaptive budget stays off, the tier's class trigger stands,
        # and an explicit budget still overrides.
        one = [{"cluster": "c", "targetId": "1"}]
        with_fallback = (
            one
            + [{"cluster": "d", "targetId": "1"}]
            + [{"cluster": "f", "targetId": "3", "fallback": True}]
        )
        collector, filters = self._run(
            monkeypatch, rendered=True, candidates=with_fallback
        )
        config = self._updates(collector)[0].rules[0].config
        assert config["maxReselections"] == 0
        assert filters == [(True, 2, True, ["4xx", "5xx"])]

        collector, filters = self._run(
            monkeypatch,
            rendered=True,
            meta={"lb": {"max_reselections": 2}},
            candidates=with_fallback,
        )
        config = self._updates(collector)[0].rules[0].config
        assert config["maxReselections"] == 2
        assert filters == [(True, 4, True, ["4xx", "5xx"])]

    @pytest.mark.parametrize(
        "codes,expected_names",
        [
            (["5xx"], ["5xx_response"]),
            (["4xx"], ["4xx_response"]),
            (["4xx", "5xx"], ["4xx_response", "5xx_response"]),
        ],
    )
    def test_fallback_codes_shape_the_rendered_status_predicate(
        self, monkeypatch, codes, expected_names
    ):
        # The tier is entered on the classes its target configured, not on
        # the builder's 4xx/5xx default: one class renders a single class
        # predicate (no or_matcher -- Envoy's PredicateList needs two), and
        # both render the or_matcher in sorted order. The codes reach the
        # filter as the render returned them.
        with_fallback = [
            {"cluster": "c", "targetId": "1"},
            {"cluster": "f", "targetId": "3", "fallback": True},
        ]
        _, filters = self._run(
            monkeypatch,
            rendered=True,
            candidates=with_fallback,
            fallback_codes=codes,
        )
        assert filters == [(True, 2, True, sorted(codes))]
        status = _status_predicate(self.filter_bodies[0])
        predicates = status.get("or_matcher", {}).get("predicate") or [status]
        assert [
            p["single_predicate"]["input"]["name"] for p in predicates
        ] == expected_names
        for p in predicates:
            assert p["single_predicate"]["input"]["typed_config"]["@type"].endswith(
                "HttpResponseStatusCodeClassMatchInput"
            )
            assert p["single_predicate"]["value_match"] == {
                "exact": p["single_predicate"]["input"]["name"].split("_")[0]
            }

    def test_both_classes_render_the_former_default_predicate(self, monkeypatch):
        # A fallback target set from the UI declares both classes, and the
        # predicate that renders is the one the builder's default always
        # produced -- those routes see no change in the filter.
        with_fallback = [
            {"cluster": "c", "targetId": "1"},
            {"cluster": "f", "targetId": "3", "fallback": True},
        ]
        self._run(
            monkeypatch,
            rendered=True,
            candidates=with_fallback,
            fallback_codes=["4xx", "5xx"],
        )
        former_default = lb_route_envoy_filter(
            name="gpustack-lb-ai-route-route-1.internal",
            namespace="ns",
            route_name="ai-route-route-1.internal",
            ingress_name="ai-route-route-1.internal",
            max_internal_redirects=2,
            reentry_status_codes=None,
        )
        assert self.filter_bodies[0].spec == former_default.spec

    def test_fallback_target_with_max_running_requests_syncs_candidate_and_5xx_filter(
        self, monkeypatch
    ):
        # A route with a provider primary and a capped fallback model publishes
        # the fallback candidate with fallback=True and maxRunningRequests=1
        # and installs a 5xx re-entry filter that excludes x-gpustack-lb-reject.
        from gpustack.gateway.client.networking_istio_io_v1alpha3_api import (
            LB_REJECTION_HEADER,
            LB_REJECTION_REASONS,
        )

        candidates = [
            {
                "cluster": "outbound|80||provider-1.static",
                "targetId": "1",
                "kind": "provider",
                "modelName": "mock-503",
                "weight": 100,
            },
            {
                "cluster": "outbound|80||model-2-10.static",
                "targetId": "2",
                "kind": "instance",
                "modelId": "2",
                "modelName": "qwen3-0.6b",
                "maxRunningRequests": 1,
                "fallback": True,
            },
        ]
        collector, filters = self._run(
            monkeypatch,
            rendered=True,
            candidates=candidates,
            fallback_codes=["5xx"],
        )
        config = self._updates(collector)[0].rules[0].config
        assert config["maxReselections"] == 0
        assert config["fallbackMaxReselections"] == 0
        assert config["candidates"] == candidates
        assert filters == [(True, 2, True, ["5xx"])]

        cluster_patch, redirect_patch = self.filter_bodies[0].spec.configPatches
        assert cluster_patch.patch.value == {
            "route": {"cluster_header": "x-higress-target-cluster"},
            "response_headers_to_remove": ["x-envoy-ratelimited"],
        }
        matcher = redirect_patch.patch.value["typed_per_filter_config"][
            "envoy.filters.http.custom_response"
        ]["value"]["custom_response_matcher"]["matcher_list"]["matchers"][0]
        status_pred, not_lb = matcher["predicate"]["and_matcher"]["predicate"]
        assert "or_matcher" not in status_pred
        assert status_pred["single_predicate"]["value_match"] == {"exact": "5xx"}
        assert status_pred["single_predicate"]["input"]["typed_config"][
            "@type"
        ].endswith("HttpResponseStatusCodeClassMatchInput")
        excluded = sorted(
            p["single_predicate"]["value_match"]["exact"]
            for p in not_lb["not_matcher"]["or_matcher"]["predicate"]
        )
        assert excluded == sorted(LB_REJECTION_REASONS)
        assert "max_inflight" in excluded
        for p in not_lb["not_matcher"]["or_matcher"]["predicate"]:
            assert (
                p["single_predicate"]["input"]["typed_config"]["header_name"]
                == LB_REJECTION_HEADER
            )

    def test_codes_without_a_rendered_tier_keep_the_connectivity_code(
        self, monkeypatch
    ):
        # The codes are the tier's trigger and nothing else: a route whose
        # fallback target did not render stays on the exact 503, and a
        # stripped route has no redirect to carry them.
        one = [{"cluster": "c", "targetId": "1"}]
        _, filters = self._run(
            monkeypatch, rendered=True, candidates=one, fallback_codes=["5xx"]
        )
        assert filters == [(True, None, False, ["503"])]
        _, filters = self._run(monkeypatch, rendered=False, fallback_codes=["5xx"])
        assert filters == [(False, None, False, None)]

    def test_narrowing_the_codes_over_a_live_class_filter_follows_the_rule(
        self, monkeypatch
    ):
        # Both classes -> 5xx on a filter that already carries a class
        # predicate: the live matcher means the published rule already has
        # the tier, so nothing has to run ahead; the rule lands first and
        # the narrowed predicate follows. Over the window a 4xx still
        # drains to the tier for one more moment -- the former behaviour,
        # never a masked error.
        with_fallback = [
            {"cluster": "c", "targetId": "1"},
            {"cluster": "f", "targetId": "3", "fallback": True},
        ]
        _, filters = self._run(
            monkeypatch,
            rendered=True,
            candidates=with_fallback,
            fallback_codes=["5xx"],
            filter_state="redirectclass",
            filter_valve=2,
        )
        assert self.write_order == ["flush", "filter"]
        assert filters == [(True, 2, True, ["5xx"])]
        status = _status_predicate(self.filter_bodies[0])
        assert "or_matcher" not in status
        assert status["single_predicate"]["input"]["name"] == "5xx_response"

    def test_narrowing_the_codes_with_a_growing_valve_runs_ahead(self, monkeypatch):
        # The same narrowing over a live class filter whose valve grows:
        # the bigger ceiling must land before the budgets take effect, and
        # the narrowed predicate may ride with it -- the published rule
        # carries the tier either way, so a 4xx reaching the client early
        # is the new configuration arriving, not a coverage hole.
        with_fallback = [
            {"cluster": "c", "targetId": "1"},
            {"cluster": "f", "targetId": "3", "fallback": True},
        ]
        _, filters = self._run(
            monkeypatch,
            rendered=True,
            candidates=with_fallback,
            meta={"lb": {"fallback_max_reselections": 2}},
            fallback_codes=["5xx"],
            filter_state="redirectclass",
            filter_valve=1,
        )
        assert self.write_order == ["filter", "flush"]
        assert filters == [(True, 4, True, ["5xx"])]

    def test_widening_the_codes_over_a_live_class_filter(self, monkeypatch):
        # 5xx -> both over a live class filter: widening follows the rule
        # unless the ceiling grows, exactly like the narrowing -- both
        # sides of the change sit on a rule that already carries the tier.
        with_fallback = [
            {"cluster": "c", "targetId": "1"},
            {"cluster": "f", "targetId": "3", "fallback": True},
        ]
        _, filters = self._run(
            monkeypatch,
            rendered=True,
            candidates=with_fallback,
            fallback_codes=["4xx", "5xx"],
            filter_state="redirectclass",
            filter_valve=2,
        )
        assert self.write_order == ["flush", "filter"]
        assert filters == [(True, 2, True, ["4xx", "5xx"])]

        _, filters = self._run(
            monkeypatch,
            rendered=True,
            candidates=with_fallback,
            meta={"lb": {"fallback_max_reselections": 2}},
            fallback_codes=["4xx", "5xx"],
            filter_state="redirectclass",
            filter_valve=1,
        )
        assert self.write_order == ["filter", "flush"]
        assert filters == [(True, 4, True, ["4xx", "5xx"])]

    def test_503_to_a_tier_with_codes_prewrites_under_the_narrow_code(
        self, monkeypatch
    ):
        # A fallback tier added to a draining 503 route with a growing
        # ceiling: the prewrite keeps the exact 503 (inert against the
        # tier-less rule) and only the post-flush write carries the
        # configured classes, once the tier's candidates are published.
        two = [{"cluster": "c", "targetId": "1"}, {"cluster": "d", "targetId": "1"}]
        with_fb = two + [{"cluster": "f", "targetId": "3", "fallback": True}]
        _, filters = self._run(
            monkeypatch,
            rendered=True,
            candidates=with_fb,
            meta={"lb": {"fallback_max_reselections": 3}},
            fallback_codes=["5xx"],
            filter_state="redirect503",
            filter_valve=3,
        )
        assert self.write_order == ["filter", "flush", "filter"]
        assert filters[0] == (True, 5, True, ["503"])
        assert filters[1] == (True, 5, True, ["5xx"])
        prewrite = _status_predicate(self.filter_bodies[0])
        assert prewrite["single_predicate"]["input"]["name"] == "response_503"
        target = _status_predicate(self.filter_bodies[1])
        assert target["single_predicate"]["input"]["name"] == "5xx_response"

    def test_explicit_zero_reselection_overrides_the_default(self, monkeypatch):
        # 0 is a decision, not an absence: a four-cluster route that sets
        # it explicitly runs with no redirect policy at all.
        four = [{"cluster": f"c{i}", "targetId": "1"} for i in range(1, 5)]
        collector, filters = self._run(
            monkeypatch,
            rendered=True,
            meta={"lb": {"max_reselections": 0}},
            candidates=four,
        )
        config = self._updates(collector)[0].rules[0].config
        assert config["maxReselections"] == 0
        assert filters == [(True, None, False, ["503"])]

    def test_policy_knobs_ride_the_rendered_rule(self, monkeypatch):
        # health/reject/maxBodyBytes reach the gateway through the same
        # matchRule as the candidates — a Higress rule config overrides
        # the CR defaultConfig, so the knobs take effect per route.
        collector, _ = self._run(
            monkeypatch,
            rendered=True,
            meta={
                "lb": {
                    "health": {"unhealthy_threshold": 3},
                    "reject": {"status": 503, "message": "busy"},
                }
            },
        )
        config = self._updates(collector)[0].rules[0].config
        assert config["candidates"] == [{"cluster": "c"}]
        assert config["health"] == {"unhealthyThreshold": 3}
        assert config["reject"] == {"status": 503, "message": "busy"}

    def test_unreferenced_group_definition_not_rendered(self, monkeypatch, caplog):
        # The reconciler sees which names the rendered candidates list; a
        # definition nothing joins is dropped so the plugin config says
        # exactly what is in force, and the log names it.
        collector, _ = self._run(
            monkeypatch,
            rendered=True,
            meta={"lb": {"groups": [{"name": "vip"}, {"name": "ghost"}]}},
            candidates=[{"cluster": "c", "groups": ["vip"]}],
        )
        config = self._updates(collector)[0].rules[0].config
        assert [group["name"] for group in config["groups"]] == ["vip"]
        assert "ghost" in caplog.text

    def test_no_referenced_group_renders_no_groups_key(self, monkeypatch):
        collector, _ = self._run(
            monkeypatch,
            rendered=True,
            meta={"lb": {"groups": [{"name": "vip"}]}},
            candidates=[{"cluster": "c"}],
        )
        assert "groups" not in self._updates(collector)[0].rules[0].config

    def test_group_stays_rendered_while_all_its_members_are_down(self, monkeypatch):
        # Membership is a routing constraint, so it is read from the target
        # rows, not from the rendered candidates: a target without a usable
        # destination renders no candidate, and a group dropped with it
        # would let the requests it narrows fall through to the rest of the
        # pool. Kept, it selects nothing and the plugin answers no_candidate
        # until a member is back. A deleted target's rows do not count.
        from types import SimpleNamespace

        collector, _ = self._run(
            monkeypatch,
            rendered=True,
            meta={
                "lb": {
                    "groups": [
                        {"name": "private"},
                        {"name": "ghost"},
                        {"name": "spare"},
                    ]
                }
            },
            candidates=[{"cluster": "c"}],
            targets=[
                SimpleNamespace(
                    id=1, deleted_at=None, groups=[], fallback_status_codes=None
                ),
                SimpleNamespace(
                    id=2,
                    deleted_at=None,
                    groups=["private"],
                    fallback_status_codes=None,
                ),
                SimpleNamespace(
                    id=3,
                    deleted_at="2026-12-14",
                    groups=["ghost"],
                    fallback_status_codes=None,
                ),
                # Fallback targets never take part in groups: a name only
                # they list selects nothing and is not rendered.
                SimpleNamespace(
                    id=4,
                    deleted_at=None,
                    groups=["spare"],
                    fallback_status_codes=["429"],
                ),
            ],
        )
        config = self._updates(collector)[0].rules[0].config
        assert [group["name"] for group in config["groups"]] == ["private"]

    def test_unusable_route_declares_strip(self, monkeypatch):
        collector, filters = self._run(monkeypatch, rendered=False)
        assert self._updates(collector)[0].rules == []
        assert filters == [(False, None, False, None)]

    def test_delete_event_declares_strip(self, monkeypatch):
        collector, filters = self._run(monkeypatch, rendered=True, delete=True)
        assert self._updates(collector)[0].rules == []
        assert filters == [(False, None, False, None)]

    def test_route_gone_since_the_event_declares_strip(self, monkeypatch):
        # The event object outlives its row when a delete fires after the
        # event was queued. The render reads the fresh row only, so no
        # candidates, matchRule or EnvoyFilter are published for a route
        # that no longer exists.
        for fresh in ("missing", "deleted"):
            collector, filters = self._run(monkeypatch, rendered=True, fresh=fresh)
            assert self._updates(collector)[0].rules == [], fresh
            assert filters == [(False, None, False, None)], fresh

    def test_disabled_policy_declares_strip(self, monkeypatch):
        collector, _ = self._run(
            monkeypatch, rendered=True, meta={"lb": {"enabled": False}}
        )
        assert self._updates(collector)[0].rules == []

    def test_strip_flushes_the_rule_before_the_filter_delete(self, monkeypatch):
        # The rewrite coverage comes down while the cluster_header patch
        # is still in force: a route still serving while the teardown
        # propagates answers the candidate-less window with the plugin's
        # no-header 503 (retryable), never with the finisher's rewrite
        # paired against Envoy's independent weighted roll (a wrong-model
        # 404). Every strip shape takes the same order, restricted to the
        # LB CR so other plugins' pending declarations stay untouched.
        cases = [
            dict(rendered=False),
            dict(rendered=True, delete=True),
            dict(rendered=True, fresh="missing"),
            dict(rendered=True, fresh="deleted"),
            dict(rendered=True, meta={"lb": {"enabled": False}}),
        ]
        for kwargs in cases:
            collector, filters = self._run(monkeypatch, **kwargs)
            assert self._updates(collector)[0].rules == [], kwargs
            assert filters == [(False, None, False, None)], kwargs
            assert self.write_order == ["flush", "filter"], kwargs
            assert self.flush_crs == [CONTEXT_CR_NAME], kwargs

    def test_declaration_preserves_mapper_rules(self, monkeypatch):
        # The mapper sync writes dual-attached fallback modelMapping
        # rules onto the same CR — they list the main ingress as well.
        # Folding the LB declaration must never recycle them, or the
        # two writers keep deleting each other's rules.
        collector, _ = self._run(monkeypatch, rendered=True)
        live = WasmPluginSpec(
            matchRules=[
                WasmPluginMatchRule(
                    config={"candidates": ["stale"]},
                    ingress=["ai-route-route-1.internal"],
                ),
                WasmPluginMatchRule(
                    config={"modelMapping": {"a": "c"}},
                    ingress=["ai-route-route-1.internal", "ns/x.fallback"],
                    service=["svc-c"],
                ),
            ]
        )
        merged = apply_rule_updates(live, self._updates(collector))
        configs = [r.config for r in merged.matchRules]
        assert {"modelMapping": {"a": "c"}} in configs
        assert any("candidates" in c for c in configs)
        assert {"candidates": ["stale"]} not in configs


class TestEnvoyFilter:
    # One filter per LB route, both patches addressed to that route: the
    # cluster_header the plugin selects through, and the re-selection
    # custom_response (the fallback plugin's legacy filter is removed, see
    # its own tests).
    def test_names_and_shape(self):
        assert envoy_filter_name("ai-route-route-2.internal") == (
            "gpustack-lb-ai-route-route-2.internal"
        )
        body = lb_route_envoy_filter("n", "ns", "ai-route-route-2.internal")
        cluster_patch, redirect_patch = body.spec.configPatches
        for patch in (cluster_patch, redirect_patch):
            route_match = patch.match.routeConfiguration.vhost.route
            assert route_match.name == "ai-route-route-2.internal"
        assert cluster_patch.patch.value == {
            "route": {"cluster_header": "x-higress-target-cluster"},
            "response_headers_to_remove": ["x-envoy-ratelimited"],
        }
        policy = redirect_patch.patch.value["typed_per_filter_config"][
            "envoy.filters.http.custom_response"
        ]["value"]["custom_response_matcher"]["matcher_list"]["matchers"][0]
        action = policy["on_match"]["action"]["typed_config"]["value"]
        # The LB variant: no response-side marker, the re-entry marker and
        # fallback-path restore header on the request side, and the deployment
        # default budget when unset.
        assert action["max_internal_redirects"] == 10
        assert "response_headers_to_add" not in action
        assert action["request_headers_to_add"] == [
            {
                "append": False,
                "header": {
                    "key": "x-higress-fallback-from",
                    "value": "ai-route-route-2.internal",
                },
            },
            {
                "append": False,
                "header": {
                    "key": "x-gpustack-fallback-path",
                    "value": "%REQ(X-GPUSTACK-ORIGINAL-PATH)%",
                },
            },
        ]
        assert action["only_redirect_upstream_code"] is False
        # A cross-namespace deployment addresses the namespaced Istio
        # route while the re-entry marker keeps the bare ingress name:
        # the legacy fallback matcher compares the bare value.
        namespaced = lb_route_envoy_filter(
            "n",
            "ns",
            "qa42/ai-route-route-2.internal",
            ingress_name="ai-route-route-2.internal",
        )
        for patch in namespaced.spec.configPatches:
            route_match = patch.match.routeConfiguration.vhost.route
            assert route_match.name == "qa42/ai-route-route-2.internal"
        _, namespaced_redirect = namespaced.spec.configPatches
        namespaced_policy = namespaced_redirect.patch.value["typed_per_filter_config"][
            "envoy.filters.http.custom_response"
        ]["value"]["custom_response_matcher"]["matcher_list"]["matchers"][0]
        namespaced_action = namespaced_policy["on_match"]["action"]["typed_config"][
            "value"
        ]
        assert namespaced_action["request_headers_to_add"] == [
            {
                "append": False,
                "header": {
                    "key": "x-higress-fallback-from",
                    "value": "ai-route-route-2.internal",
                },
            },
            {
                "append": False,
                "header": {
                    "key": "x-gpustack-fallback-path",
                    "value": "%REQ(X-GPUSTACK-ORIGINAL-PATH)%",
                },
            },
        ]

    def test_reentry_codes_shape_the_status_predicate(self):
        # The LB re-entry trigger for a route without a fallback tier is
        # the exact connectivity code: a plain status-code predicate (the
        # bundled Envoy is 1.36, which predates the local-reply matcher
        # input, so upstream replies share the code and provider pools are
        # kept out of the drain default by pool composition instead -- see
        # test_provider_pool_keeps_the_drain_default_off). A class keeps
        # the class input, and either way the plugin's own rejections are
        # excluded by header so a rejection is never re-entered.
        def _predicate(codes):
            body = lb_route_envoy_filter(
                "n", "ns", "r.internal", reentry_status_codes=codes
            )
            _, redirect_patch = body.spec.configPatches
            matcher = redirect_patch.patch.value["typed_per_filter_config"][
                "envoy.filters.http.custom_response"
            ]["value"]["custom_response_matcher"]["matcher_list"]["matchers"][0]
            return matcher["predicate"]["and_matcher"]["predicate"]

        status, rejection_exclusion = _predicate(["503"])
        assert "and_matcher" not in status
        assert status["single_predicate"]["input"]["typed_config"]["@type"].endswith(
            "HttpResponseStatusCodeMatchInput"
        )
        assert status["single_predicate"]["value_match"] == {"exact": "503"}
        assert "not_matcher" in rejection_exclusion

        status, _ = _predicate(None)
        assert status["or_matcher"]["predicate"][0]["single_predicate"]["input"][
            "typed_config"
        ]["@type"].endswith("HttpResponseStatusCodeClassMatchInput")
        assert status["or_matcher"]["predicate"][0]["single_predicate"][
            "value_match"
        ] == {"exact": "4xx"}

        status, _ = _predicate(["400", "503"])
        exacts = [
            p["single_predicate"]["value_match"]["exact"]
            for p in status["or_matcher"]["predicate"]
        ]
        assert exacts == ["400", "503"]

    def test_budget_reaches_the_redirect_policy(self):
        from gpustack.routes.plugins.lb.reconciler import _ensure_envoy_filter

        written = {}

        class _Api:
            async def create_envoyfilter(self, namespace, body):
                written["body"] = body

        import asyncio

        asyncio.run(
            _ensure_envoy_filter(
                namespace="ns",
                ingress_name="ai-route-route-2.internal",
                istio_networking_api=_Api(),
                present=True,
                max_internal_redirects=3,
            )
        )
        redirect_patch = written["body"].spec.configPatches[1]
        action = redirect_patch.patch.value["typed_per_filter_config"][
            "envoy.filters.http.custom_response"
        ]["value"]["custom_response_matcher"]["matcher_list"]["matchers"][0][
            "on_match"
        ][
            "action"
        ][
            "typed_config"
        ][
            "value"
        ]
        assert action["max_internal_redirects"] == 3

    def test_without_reselection_only_the_cluster_patch(self):
        # Nothing to re-select to: the redirect policy stays off so the
        # upstream's own 4xx/5xx reaches the client, and the filter carries
        # the cluster_header patch alone.
        body = lb_route_envoy_filter(
            "n", "ns", "ai-route-route-2.internal", reselect=False
        )
        (cluster_patch,) = body.spec.configPatches
        assert cluster_patch.patch.value == {
            "route": {"cluster_header": "x-higress-target-cluster"},
            "response_headers_to_remove": ["x-envoy-ratelimited"],
        }


class TestFilterUpdate:
    def test_annotation_only_change_is_reconciled(self):
        # The pool moved (a provider joined or left) while the redirect
        # stayed identical: comparing only the spec would skip the write
        # and leave the staging probe reading a stale composition forever
        # -- the exact misreading that makes a later transition stage a
        # 503 matcher over a still-published provider pool.
        import asyncio

        from kubernetes_asyncio.client import ApiException

        from gpustack.routes.plugins.lb.reconciler import _ensure_envoy_filter

        desired = lb_route_envoy_filter(
            "n",
            "ns",
            "r.internal",
            max_internal_redirects=3,
            reselect=True,
            reentry_status_codes=["503"],
            pool_has_provider=True,
        )
        stale = lb_route_envoy_filter(
            "n",
            "ns",
            "r.internal",
            max_internal_redirects=3,
            reselect=True,
            reentry_status_codes=["503"],
            pool_has_provider=False,
        )
        assert desired.spec == stale.spec  # only the annotation moved
        edited = {}

        class _Api:
            async def create_envoyfilter(self, namespace, body):
                raise ApiException(status=409, reason="exists")

            async def get_envoyfilter(self, namespace, name):
                return stale.model_dump(by_alias=True, exclude_none=True)

            async def edit_envoyfilter(self, name, namespace, body):
                edited["body"] = body

        asyncio.run(
            _ensure_envoy_filter(
                namespace="ns",
                ingress_name="r.internal",
                istio_networking_api=_Api(),
                present=True,
                reselect=True,
                max_internal_redirects=3,
                reentry_status_codes=["503"],
                pool_has_provider=True,
            )
        )
        assert (
            edited["body"].metadata["annotations"]["gpustack.ai/lb-pool"] == "provider"
        )

    def test_identical_filter_is_not_edited(self):
        # Nothing moved (spec and annotation both current): the update
        # stays a no-op, so steady-state reconciles write nothing.
        import asyncio

        from kubernetes_asyncio.client import ApiException

        from gpustack.routes.plugins.lb.reconciler import _ensure_envoy_filter

        body = lb_route_envoy_filter(
            "n",
            "ns",
            "r.internal",
            max_internal_redirects=3,
            reselect=True,
            reentry_status_codes=["503"],
            pool_has_provider=True,
        )
        calls = []

        class _Api:
            async def create_envoyfilter(self, namespace, body):
                raise ApiException(status=409, reason="exists")

            async def get_envoyfilter(self, namespace, name):
                return body.model_dump(by_alias=True, exclude_none=True)

            async def edit_envoyfilter(self, name, namespace, body):
                calls.append(body)

        asyncio.run(
            _ensure_envoy_filter(
                namespace="ns",
                ingress_name="r.internal",
                istio_networking_api=_Api(),
                present=True,
                reselect=True,
                max_internal_redirects=3,
                reentry_status_codes=["503"],
                pool_has_provider=True,
            )
        )
        assert calls == []

    def test_codes_change_edits_the_live_filter_with_the_narrowed_predicate(
        self,
    ):
        # The live filter carries both classes and the target's codes
        # narrowed to 5xx: the spec differs, so the filter is edited, and
        # the body that lands carries the single 5xx class predicate with
        # no 4xx left anywhere in it.
        import asyncio
        import json

        from kubernetes_asyncio.client import ApiException

        from gpustack.routes.plugins.lb.reconciler import _ensure_envoy_filter

        live = lb_route_envoy_filter(
            "n",
            "ns",
            "r.internal",
            max_internal_redirects=3,
            reselect=True,
            reentry_status_codes=["4xx", "5xx"],
        )
        narrowed = lb_route_envoy_filter(
            "n",
            "ns",
            "r.internal",
            max_internal_redirects=3,
            reselect=True,
            reentry_status_codes=["5xx"],
        )
        assert live.spec != narrowed.spec
        edited = {}

        class _Api:
            async def create_envoyfilter(self, namespace, body):
                raise ApiException(status=409, reason="exists")

            async def get_envoyfilter(self, namespace, name):
                return live.model_dump(by_alias=True, exclude_none=True)

            async def edit_envoyfilter(self, name, namespace, body):
                edited["body"] = body

        asyncio.run(
            _ensure_envoy_filter(
                namespace="ns",
                ingress_name="r.internal",
                istio_networking_api=_Api(),
                present=True,
                max_internal_redirects=3,
                reselect=True,
                reentry_status_codes=["5xx"],
            )
        )
        assert edited["body"].spec == narrowed.spec
        status = _status_predicate(edited["body"])
        assert "or_matcher" not in status
        assert status["single_predicate"]["input"]["name"] == "5xx_response"
        assert "4xx_response" not in json.dumps(
            edited["body"].model_dump(by_alias=True, mode="json")
        )

    def test_withdraw_after_annotation_added_and_cleared_without_spec_change(self):
        # Recording or clearing the deferred withdrawal deadline must
        # reconcile even when the filter spec is unchanged, while leaving
        # unrelated metadata annotations intact.
        import asyncio

        from kubernetes_asyncio.client import ApiException

        from gpustack.routes.plugins.lb.reconciler import (
            LB_REDIRECT_WITHDRAW_AFTER_ANNOTATION,
            _ensure_envoy_filter,
        )

        stored = lb_route_envoy_filter(
            "n",
            "ns",
            "r.internal",
            max_internal_redirects=3,
            reselect=True,
            reentry_status_codes=["503"],
        ).model_dump(by_alias=True, exclude_none=True)
        stored["metadata"]["annotations"]["custom.example/keep"] = "yes"
        edits = []

        class _Api:
            async def create_envoyfilter(self, namespace, body):
                raise ApiException(status=409, reason="exists")

            async def get_envoyfilter(self, namespace, name):
                return stored

            async def edit_envoyfilter(self, name, namespace, body):
                nonlocal stored
                stored = body.model_dump(by_alias=True, exclude_none=True)
                edits.append(stored)

        api = _Api()
        # Stamp the deadline: metadata updates, unrelated key survives.
        asyncio.run(
            _ensure_envoy_filter(
                namespace="ns",
                ingress_name="r.internal",
                istio_networking_api=api,
                present=True,
                reselect=True,
                max_internal_redirects=3,
                reentry_status_codes=["503"],
                redirect_withdraw_after="1010.000",
            )
        )
        assert len(edits) == 1
        assert (
            stored["metadata"]["annotations"][LB_REDIRECT_WITHDRAW_AFTER_ANNOTATION]
            == "1010.000"
        )
        assert stored["metadata"]["annotations"]["custom.example/keep"] == "yes"

        # Repeating the same deadline is a no-op.
        asyncio.run(
            _ensure_envoy_filter(
                namespace="ns",
                ingress_name="r.internal",
                istio_networking_api=api,
                present=True,
                reselect=True,
                max_internal_redirects=3,
                reentry_status_codes=["503"],
                redirect_withdraw_after="1010.000",
            )
        )
        assert len(edits) == 1

        # Clearing the deadline (e.g. scaling back up) removes only the
        # withdrawal annotation.
        asyncio.run(
            _ensure_envoy_filter(
                namespace="ns",
                ingress_name="r.internal",
                istio_networking_api=api,
                present=True,
                reselect=True,
                max_internal_redirects=3,
                reentry_status_codes=["503"],
                redirect_withdraw_after=None,
            )
        )
        assert len(edits) == 2
        assert (
            LB_REDIRECT_WITHDRAW_AFTER_ANNOTATION
            not in stored["metadata"]["annotations"]
        )
        assert stored["metadata"]["annotations"]["custom.example/keep"] == "yes"


class TestStagingDecisionMatrix:
    """The ordering matrix as a pure function: the live filter's trigger,
    published valve and published pool composition against the new
    state's trigger, valve and composition. Outcomes: none (rule-first),
    target (this filter first), ceiling (valve prewrite under the live
    narrow predicate, target after the flush), defer (rule-first, keep
    live 503 redirect armed until the settle deadline elapses)."""

    def _live(self, trigger, valve=0, provider=False):
        from gpustack.routes.plugins.lb.reconciler import _LiveFilter

        return _LiveFilter(trigger, valve, provider)

    def _decision(
        self,
        live,
        new_trigger,
        new_valve=0,
        new_has_provider=False,
        defer_withdrawal=False,
    ):
        from gpustack.routes.plugins.lb.reconciler import _staging_decision

        return _staging_decision(
            live,
            new_trigger,
            new_valve,
            new_has_provider,
            defer_withdrawal=defer_withdrawal,
        )

    def test_absent_never_stages(self):
        # The initial switch: candidates must precede cluster_header.
        live = self._live("absent")
        for trigger in ("none", "503", "class"):
            assert self._decision(live, trigger, new_valve=9) == "none"

    def test_wide_install_relaxes_ceiling_only_ahead(self):
        # A class install over an equal/smaller valve is a widening, and
        # widenings follow the pool. Over an equal-state class matcher or
        # a growing ceiling it is only a relaxation and runs ahead.
        assert self._decision(self._live("plain"), "class", 9) == "none"
        assert (
            self._decision(self._live("redirectclass", valve=9), "class", 9) == "none"
        )
        assert (
            self._decision(self._live("redirectclass", valve=3), "class", 9) == "target"
        )
        # Over a live 503 the predicate widening must trail: only the
        # ceiling may prewrite.
        assert (
            self._decision(self._live("redirect503", valve=3), "class", 9) == "ceiling"
        )
        assert self._decision(self._live("redirect503", valve=9), "class", 3) == "none"

    def test_narrow_install_matrix(self):
        # plain: stage unless the published pool carried a provider.
        assert self._decision(self._live("plain"), "503", 9) == "target"
        assert self._decision(self._live("plain", provider=True), "503", 9) == "none"
        # class -> 503: withdraw the wide trigger before the rule.
        assert self._decision(self._live("redirectclass"), "503", 5) == "target"
        # 503 -> 503: only valve growth runs ahead.
        assert self._decision(self._live("redirect503", valve=3), "503", 5) == "target"
        assert self._decision(self._live("redirect503", valve=5), "503", 5) == "none"
        assert self._decision(self._live("redirect503", valve=7), "503", 5) == "none"

    def test_withdrawal_matrix(self):
        # Wide coverage is withdrawn before the rule whatever the new pool.
        assert self._decision(self._live("redirectclass"), "none") == "target"
        assert (
            self._decision(self._live("redirectclass"), "none", new_has_provider=True)
            == "target"
        )
        # Narrow coverage stays up while the pool contracts -- deferred
        # when the settle window is active, withdrawn once it elapses --
        # unless the new rule is provider-bearing, where the trigger goes
        # down and the provider annotation goes up conservatively first.
        assert self._decision(self._live("redirect503"), "none") == "none"
        assert (
            self._decision(self._live("redirect503"), "none", defer_withdrawal=True)
            == "defer"
        )
        assert (
            self._decision(
                self._live("redirect503"),
                "none",
                new_has_provider=True,
                defer_withdrawal=True,
            )
            == "target"
        )
        assert (
            self._decision(self._live("redirectclass"), "none", defer_withdrawal=True)
            == "target"
        )
        assert (
            self._decision(self._live("plain"), "none", new_has_provider=True)
            == "target"
        )
        assert (
            self._decision(self._live("plain"), "none", defer_withdrawal=True) == "none"
        )


class TestGatewayEntriesDegrade:
    def test_unknown_module_degrades_to_plain_mapper(self, monkeypatch):
        # A manifest that does not know gpustack-lb (dependency older
        # than the version packaging it) must not crash server startup,
        # and the plain model-mapper CR must still be published so
        # model-name rewrite keeps working on non-LB routes.
        from gpustack.routes.plugins.lb.gateway import (
            LB_CONTEXT_CR_NAME,
            lb_gateway_entries,
            mapper_enable_on_path_suffixes,
        )
        import gpustack.gateway.plugins as plugins_module

        monkeypatch.setattr(plugins_module, "supported_plugins", [])
        assert lb_gateway_entries(None) == []

        mapper_only = [
            plugins_module.HigressPlugin(name="gpustack-model-mapper", version="1.0.0")
        ]
        monkeypatch.setattr(plugins_module, "supported_plugins", mapper_only)
        entries = lb_gateway_entries(None)
        assert [e.name for e in entries] == [LB_CONTEXT_CR_NAME]
        assert entries[0].create_only is True
        assert entries[0].spec.defaultConfig["modelMapping"] == {}
        # Degraded or not, the plain mapper entry carries the same explicit
        # path-suffix list, so the model rewrite follows the routed paths.
        assert (
            entries[0].spec.defaultConfig["enableOnPathSuffix"]
            == mapper_enable_on_path_suffixes
        )


class TestMapperPathSuffixes:
    def test_sync_video_route_is_mapped(self):
        # The synchronous video path is a routed OpenAI-style model path:
        # it must appear in the mapper's enableOnPathSuffix, or the body's
        # ``model`` field is left as the route name.
        from gpustack.routes.plugins.lb.gateway import mapper_enable_on_path_suffixes

        assert "/v1/videos/sync" in mapper_enable_on_path_suffixes

    @pytest.mark.parametrize("path", ["/tokenize", "/detokenize"])
    def test_tokenize_routes_are_mapped(self, path):
        # The bare worker-root spelling reaches the mapper too, so an alias
        # in body.model is rewritten before the request is forwarded.
        from gpustack.routes.plugins.lb.gateway import mapper_enable_on_path_suffixes

        assert path in mapper_enable_on_path_suffixes

    def test_context_role_carries_the_suffix_list(self, monkeypatch):
        from gpustack.routes.plugins.lb.gateway import (
            _lb_gateway_entries,
            mapper_enable_on_path_suffixes,
        )

        entries = _lb_gateway_entries(None)
        context = next(e for e in entries if e.name == "gpustack-model-mapper")
        assert context.spec.defaultConfig["enableOnPathSuffix"] == (
            mapper_enable_on_path_suffixes
        )

    def test_suffix_list_covers_every_routed_model_path(self):
        # The explicit list replaces the plugin defaults, so it must be a
        # superset of every path the gateway actually routes for models.
        from gpustack.gateway import (
            supported_anthropic_routes,
            supported_openai_routes,
        )
        from gpustack.routes.plugins.lb.gateway import mapper_enable_on_path_suffixes

        for route in supported_openai_routes + supported_anthropic_routes:
            assert route in mapper_enable_on_path_suffixes


class TestRedisFromUrl:
    def test_ip_host_builds_static_registry_and_config(self):
        from gpustack.routes.plugins.lb.gateway import (
            _redis_config_from_url,
            redis_registry_from_url,
        )

        # An IP host becomes a static registry (address carried in the
        # domain as host:port) and the plugin config points at the
        # registry's service name, never the raw host.
        registry = redis_registry_from_url("redis://192.168.32.199:30379/2")
        assert registry.name == "gpustack-redis"
        assert registry.type == "static"
        assert registry.domain == "192.168.32.199:30379"
        # The static cluster listens on 80 whatever the backend port is;
        # 6379 here would name a cluster Envoy never creates.
        assert registry.port == 80
        assert _redis_config_from_url("redis://192.168.32.199:30379/2") == {
            "service_name": "gpustack-redis.static",
            "service_port": 80,
            "database": 2,
        }

    def test_ip_host_without_port_defaults_domain_to_6379(self):
        from gpustack.routes.plugins.lb.gateway import redis_registry_from_url

        # A static registry encodes the real backend port in the
        # domain; an omitted port is Redis's own default, never 80.
        registry = redis_registry_from_url("redis://10.0.0.1")
        assert registry.domain == "10.0.0.1:6379"
        assert registry.port == 80

    def test_credentialed_url_is_refused(self):
        from gpustack.routes.plugins.lb.gateway import _redis_config_from_url

        # Credentials would be materialized verbatim in the WasmPlugin
        # CR spec; until a secret-backed mechanism exists they are
        # refused rather than leaked, and the deployment stays on
        # per-process shared data.
        assert _redis_config_from_url("redis://u:p@192.168.32.199:30379/2") is None
        assert _redis_config_from_url("redis://:p@192.168.32.199:30379/2") is None
        assert _redis_config_from_url("redis://u@192.168.32.199:30379/2") is None

    def test_malformed_port_is_refused_not_degraded(self):
        from gpustack.routes.plugins.lb.gateway import redis_registry_from_url

        # urlparse raises ValueError on a non-numeric or out-of-range
        # port; the refusal must read as an unusable redis_url, not
        # escape as the misleading "plugin module missing" degrade.
        assert redis_registry_from_url("redis://192.168.32.199:notaport/") is None
        assert redis_registry_from_url("redis://192.168.32.199:99999/") is None

    def test_ipv6_host_is_bracketed_in_the_static_domain(self):
        from gpustack.routes.plugins.lb.gateway import redis_registry_from_url

        # urlparse strips the brackets off an IPv6 literal; the
        # host:port domain must carry them again or Envoy reads the
        # colons as the port separator.
        registry = redis_registry_from_url("redis://[2001:db8::1]:6379")
        assert registry.type == "static"
        assert registry.domain == "[2001:db8::1]:6379"
        assert redis_registry_from_url("redis://[2001:db8::1]").domain == (
            "[2001:db8::1]:6379"
        )

    def test_bare_service_name_is_qualified_for_dns(self):
        from gpustack.routes.plugins.lb.gateway import (
            _redis_config_from_url,
            redis_registry_from_url,
        )

        # A single-label host cannot resolve under Envoy STRICT_DNS, so
        # it is qualified to <host>.<namespace>.svc.
        registry = redis_registry_from_url(
            "redis://gpustack-redis/0", namespace="higress-system"
        )
        assert registry.type == "dns"
        assert registry.domain == "gpustack-redis.higress-system.svc"
        assert registry.port == 6379
        assert (
            _redis_config_from_url(
                "redis://gpustack-redis/0", namespace="higress-system"
            )["service_name"]
            == "gpustack-redis.dns"
        )

    def test_rediss_and_garbage_are_refused(self):
        # The plugin's redis block has no TLS knob and no way to report
        # a bad host at config time; both stay on shared data rather
        # than half-configuring the CRs.
        from gpustack.routes.plugins.lb.gateway import (
            _redis_config_from_url,
            redis_registry_from_url,
        )

        assert _redis_config_from_url("rediss://redis.example") is None
        assert redis_registry_from_url("not-a-url") is None


class TestRedisOnBothCRs:
    def _entries(self, monkeypatch, redis_url):
        import gpustack.routes.plugins.lb.gateway as lb_gateway
        from gpustack.routes.plugins.lb.gateway import lb_gateway_entries

        # Bypass module resolution: these tests pin the defaultConfig
        # shape, not where the wasm image comes from.
        monkeypatch.setattr(
            lb_gateway,
            "plugin_spec_overrides",
            lambda name, version=None, cfg=None: {"url": "file://wasm"},
        )
        cfg = type(
            "Cfg", (), {"redis_url": redis_url, "gateway_namespace": "higress-system"}
        )
        return {e.name: e.spec.defaultConfig for e in lb_gateway_entries(cfg)}

    def test_redis_url_lands_on_both_default_configs(self, monkeypatch):
        by_name = self._entries(monkeypatch, "redis://192.168.32.199:30379/0")
        # The one knob that must never appear on a single role only:
        # one-sided redis fails silently in the data plane. The service
        # name is the McpBridge registry's, never the raw host.
        assert by_name["gpustack-model-mapper"]["redis"] == {
            "service_name": "gpustack-redis.static",
            "service_port": 80,
            "database": 0,
        }
        assert (
            by_name["gpustack-lb"]["redis"] == by_name["gpustack-model-mapper"]["redis"]
        )

    def test_no_redis_url_means_no_block(self, monkeypatch):
        by_name = self._entries(monkeypatch, None)
        for default_config in by_name.values():
            assert "redis" not in (default_config or {})


class TestFinisherPathSuffixes:
    def _finisher_default(self, monkeypatch):
        import gpustack.routes.plugins.lb.gateway as lb_gateway
        from gpustack.routes.plugins.lb.gateway import lb_gateway_entries

        monkeypatch.setattr(
            lb_gateway,
            "plugin_spec_overrides",
            lambda name, version=None, cfg=None: {"url": "file://wasm"},
        )
        cfg = type(
            "Cfg", (), {"redis_url": None, "gateway_namespace": "higress-system"}
        )
        by_name = {e.name: e.spec.defaultConfig for e in lb_gateway_entries(cfg)}
        return by_name["gpustack-lb"], by_name["gpustack-model-mapper"]

    def test_finisher_gates_rewrite_on_the_full_suffix_list(self, monkeypatch):
        # The finisher's body rewrite is gated by enableOnPathSuffix; without
        # the key the plugin's built-in default list applies and endpoints
        # like /v1/messages/count_tokens are routed correctly but never have
        # their model name rewritten.
        finisher, context = self._finisher_default(monkeypatch)
        assert finisher["mode"] == "finisher"
        assert finisher["enableOnPathSuffix"] == context["enableOnPathSuffix"]
        assert "/v1/messages/count_tokens" in finisher["enableOnPathSuffix"]


class TestHooks:
    def test_route_section_lands_in_meta(self):
        import asyncio

        from gpustack.routes.plugins.lb.plugin import lb_plugin
        from gpustack.schemas.model_routes import ModelRoute

        route = ModelRoute(id=1, name="r", targets=0, ready_targets=0, meta={"x": 1})
        asyncio.run(
            lb_plugin.on_route_write("update", route, {"enabled": True}, session=None)
        )
        assert route.meta["x"] == 1  # other meta keys are preserved
        assert route.meta["lb"]["enabled"] is True


class TestLbMode:
    """The derived lb mode is the explicit answer to "what selection
    behaviour do this route's targets add up to right now" — a client
    never infers it from weight conventions. The derivation runs on
    the reconcile path and is persisted to ``meta["lb_mode"]``; read
    paths serve the stored copy."""

    def _mode(self, weights, capability_on=False, active=True, fallback_idx=()):
        import asyncio

        import gpustack.routes.plugins as plugins_pkg
        from gpustack.routes.plugins.lb.plugin import LBPlugin
        from gpustack.schemas.model_routes import (
            ModelRoute,
            ModelRouteTarget,
            TargetStateEnum,
        )

        route = ModelRoute(id=1, name="r", targets=0, ready_targets=0)
        targets = [
            ModelRouteTarget(
                id=10 + i,
                name=f"t{i}",
                route_name="r",
                route_id=1,
                weight=w,
                state=(
                    TargetStateEnum.ACTIVE if active else TargetStateEnum.UNAVAILABLE
                ),
                fallback_status_codes=(["4xx"] if i in fallback_idx else None),
            )
            for i, w in enumerate(weights)
        ]

        original_all = ModelRouteTarget.all_by_fields
        original_plugins = plugins_pkg.route_plugins

        async def fake_all(cls, session, fields, extra_conditions=None, **kw):
            return targets

        def fake_plugins():
            class Cap:
                name = "cap"
                RouteExtension = dict

                async def is_effective_on(self, route, session):
                    return capability_on

            class Lb:
                name = "lb"
                RouteExtension = dict

            return [Lb(), Cap()]

        ModelRouteTarget.all_by_fields = classmethod(fake_all)
        plugins_pkg.route_plugins = fake_plugins
        try:
            mode = asyncio.run(LBPlugin()._derive_lb_mode(route, session=None))
        finally:
            ModelRouteTarget.all_by_fields = original_all
            plugins_pkg.route_plugins = original_plugins
        return mode

    def test_no_section_when_plain_rr(self):
        # no weights and no capability policies: nothing to describe,
        # even though LB still routes the request round-robin
        assert self._mode([0, 0]) is None

    def test_scoring_when_capability_configured(self):
        assert self._mode([0, 0], capability_on=True) == "scoring"

    def test_weighted(self):
        assert self._mode([70, 30]) == "weighted"

    def test_invalid_mixed(self):
        assert self._mode([70, 0]) == "invalid"

    def test_probe_failure_propagates(self):
        # A mode derived from "the capability plugin happened to fail"
        # would misdescribe live gateway behaviour (the wasm rule stays
        # on the CR regardless) — the derivation aborts and the reconcile
        # retries instead of recording a wrong mode.
        import asyncio

        import gpustack.routes.plugins as plugins_pkg
        from gpustack.routes.plugins.lb.plugin import LBPlugin
        from gpustack.schemas.model_routes import ModelRoute, ModelRouteTarget

        route = ModelRoute(id=1, name="r", targets=0, ready_targets=0)

        class Failing:
            name = "cap"
            RouteExtension = dict

            async def is_effective_on(self, route, session):
                raise RuntimeError("storage hiccup")

        async def fake_all(cls, session, fields, extra_conditions=None, **kw):
            # one active zero-weight target: the derivation must reach the
            # capability probe instead of answering early
            return [
                ModelRouteTarget(
                    id=10,
                    name="t0",
                    route_name="r",
                    route_id=1,
                    weight=0,
                    state="active",
                )
            ]

        original_plugins = plugins_pkg.route_plugins
        original_all = ModelRouteTarget.all_by_fields
        ModelRouteTarget.all_by_fields = classmethod(fake_all)
        plugins_pkg.route_plugins = lambda: [Failing()]
        try:
            with pytest.raises(RuntimeError):
                asyncio.run(LBPlugin()._derive_lb_mode(route, session=None))
        finally:
            plugins_pkg.route_plugins = original_plugins
            ModelRouteTarget.all_by_fields = original_all

    def test_fallback_target_excluded_from_mode(self):
        # a weighted route plus a weight-0 fallback target is still
        # weighted: fallback targets are not candidates, so their weight
        # column never enters the mixed-weights verdict
        assert self._mode([70, 30, 0], fallback_idx=(2,)) == "weighted"
        # only-fallback routes have no candidates to describe
        assert self._mode([0], fallback_idx=(0,)) is None

    def test_unavailable_targets_keep_the_configured_mode(self):
        # The mode describes the configuration's shape, not the live
        # render: an all-weighted route stays weighted while its
        # instances are down (it renders nothing, but it is still
        # configured as weighted), and instance-health flaps never
        # rewrite the classification.
        assert self._mode([70], active=False) == "weighted"
        assert self._mode([0], capability_on=True, active=False) == "scoring"

    def test_state_transitions_never_flip_the_verdict(self):
        # [70, 0] is mixed whether or not the zero-weight target is
        # serving — the invalid verdict is a property of the weights,
        # not of which instances happen to be up.
        assert self._mode([70, 0]) == "invalid"
        assert self._mode([70, 0], active=False) == "invalid"


class TestRefreshLbMode:
    """refresh_lb_mode is the only writer of ``meta["lb_mode"]``: it
    persists the derived value through ``update()`` (so the UPDATED
    event reaches the watch stream), removes the key when there is
    nothing to derive, and skips the write entirely when nothing
    moved — which is also what terminates the reconcile round the
    update event costs."""

    def _patch_reload(self, monkeypatch, route):
        # refresh_lb_mode re-loads the row: the event-carried instance is
        # detached and mutating it raises ObjectDereferencedError, so the
        # write must go through the session-loaded copy.
        from gpustack.schemas.model_routes import ModelRoute

        async def fake_one_by_id(cls, session, id):
            return route

        monkeypatch.setattr(ModelRoute, "one_by_id", classmethod(fake_one_by_id))

    def _patch_update(self, monkeypatch, updates):
        from gpustack.schemas.model_routes import ModelRoute

        async def fake_update(self, session, source, auto_commit=True):
            updates.append(source)

        monkeypatch.setattr(ModelRoute, "update", fake_update)

    def test_persists_derived_mode(self, monkeypatch):
        import asyncio

        from gpustack.routes.plugins.lb.plugin import LBPlugin
        from gpustack.schemas.model_routes import ModelRoute

        route = ModelRoute(id=1, name="r", targets=0, ready_targets=0)
        updates = []

        async def derive(self, route, session):
            return "weighted"

        monkeypatch.setattr(LBPlugin, "_derive_lb_mode", derive)
        self._patch_update(monkeypatch, updates)
        self._patch_reload(monkeypatch, route)
        asyncio.run(LBPlugin().refresh_lb_mode(route, session=None))
        assert updates == [{"meta": {"lb_mode": "weighted"}}]

    def test_stale_key_is_removed_when_no_mode(self, monkeypatch):
        import asyncio

        from gpustack.routes.plugins.lb.plugin import LBPlugin
        from gpustack.schemas.model_routes import ModelRoute

        route = ModelRoute(
            id=1, name="r", targets=0, ready_targets=0, meta={"lb_mode": "weighted"}
        )
        updates = []

        async def derive(self, route, session):
            return None

        monkeypatch.setattr(LBPlugin, "_derive_lb_mode", derive)
        self._patch_update(monkeypatch, updates)
        self._patch_reload(monkeypatch, route)
        asyncio.run(LBPlugin().refresh_lb_mode(route, session=None))
        # a mode-less route carries no key at all, and other keys ride along
        assert updates == [{"meta": {}}]

    def test_no_write_when_unchanged(self, monkeypatch):
        import asyncio

        from gpustack.routes.plugins.lb.plugin import LBPlugin
        from gpustack.schemas.model_routes import ModelRoute

        route = ModelRoute(
            id=1,
            name="r",
            targets=0,
            ready_targets=0,
            meta={"lb_mode": "scoring", "x": 1},
        )
        updates = []

        async def derive(self, route, session):
            return "scoring"

        monkeypatch.setattr(LBPlugin, "_derive_lb_mode", derive)
        self._patch_update(monkeypatch, updates)
        self._patch_reload(monkeypatch, route)
        asyncio.run(LBPlugin().refresh_lb_mode(route, session=None))
        assert updates == []


class TestEnrichFromMeta:
    def test_section_reads_stored_mode(self):
        import asyncio

        from gpustack.routes.plugins.lb.plugin import LBPlugin
        from gpustack.schemas.model_routes import ModelRoute

        route = ModelRoute(
            id=1,
            name="r",
            targets=0,
            ready_targets=0,
            meta={"lb_mode": "invalid", "lb": {"enabled": False}},
        )
        sections = asyncio.run(LBPlugin().enrich_routes([route], session=None))
        assert sections == {1: {"mode": "invalid", "config": {"enabled": False}}}

    def test_groups_are_reported_without_a_mode(self):
        # All targets at weight 0 and no capability plugin derive no mode,
        # yet the reconciler routes such a route by its target groups: the
        # stored policy must still be reported, or a client sees nothing
        # to edit.
        import asyncio

        from gpustack.routes.plugins.lb.plugin import LBPlugin
        from gpustack.schemas.model_routes import ModelRoute

        config = {"groups": [{"name": "vip", "match": {}}]}
        route = ModelRoute(
            id=1,
            name="r",
            targets=0,
            ready_targets=0,
            meta={"lb": config},
        )
        sections = asyncio.run(LBPlugin().enrich_routes([route], session=None))
        assert sections == {1: {"mode": None, "config": config}}

    def test_no_section_without_stored_mode(self):
        import asyncio

        from gpustack.routes.plugins.lb.plugin import LBPlugin
        from gpustack.schemas.model_routes import ModelRoute

        route = ModelRoute(id=1, name="r", targets=0, ready_targets=0)
        assert asyncio.run(LBPlugin().enrich_routes([route], session=None)) == {}


@pytest.mark.asyncio
@pytest.mark.parametrize('hybrid', [False, True])
async def test_rank_candidates_keep_deployment_weight_and_counter_identity(
    monkeypatch, hybrid
):
    from gpustack.gateway.utils import model_instances_registry_list
    from gpustack.routes.plugins.lb import reconciler
    from gpustack.schemas.model_routes import (
        ModelRoute,
        ModelRouteTarget,
        TargetStateEnum,
    )
    from gpustack.schemas.models import ModelInstance
    from gpustack.schemas.workers import Worker
    from tests.routes.test_worker_proxy import rank_instance
    from unittest.mock import AsyncMock

    managed = rank_instance.__wrapped__()
    if hybrid:
        from tests.routes.test_worker_proxy import hybrid_instance

        managed = hybrid_instance.__wrapped__(managed)
    worker = Worker(id=1, ip='10.0.0.1', port=10150, proxy_mode='worker')
    legacy = ModelInstance(id=1, model_id=2, worker_ip='10.0.0.1', port=8000)
    targets = [
        ModelRouteTarget(
            id=target_id,
            name=f't{target_id}',
            route_name='moe',
            route_id=1,
            weight=50,
            max_running_requests=8,
            state=TargetStateEnum.ACTIVE,
        )
        for target_id in (1, 2)
    ]
    monkeypatch.setattr(
        ModelRouteTarget, 'all_by_field', AsyncMock(return_value=targets)
    )

    async def destinations(session, target):
        if target.id == 1:
            return model_instances_registry_list(
                [legacy], downstream_model_name='other'
            )
        return model_instances_registry_list(
            [managed],
            {1: worker, 2: worker.model_copy(update={'id': 2})},
            downstream_model_name='moe:adapter',
        )

    monkeypatch.setattr(reconciler, '_destinations_for_target', destinations)
    route = ModelRoute(id=1, name='moe')
    candidates, _, _ = await reconciler.render_route(None, route)
    assert [candidate['weight'] for candidate in candidates] == [100, 50, 50]
    ranks = candidates[1:]
    assert len({candidate['cluster'] for candidate in ranks}) == 2
    assert all(
        candidate['targetId'] == '2' and candidate['maxRunningRequests'] == 8
        for candidate in ranks
    )
    assert all(candidate['modelName'] == 'moe:adapter' for candidate in ranks)
    old_keys = {(candidate['cluster'], candidate['targetId']) for candidate in ranks}
    targets[1].id = 3
    candidates, _, _ = await reconciler.render_route(None, route)
    alias_keys = {
        (candidate['cluster'], candidate['targetId']) for candidate in candidates[1:]
    }
    assert old_keys.isdisjoint(alias_keys)
    assert {key[0] for key in old_keys} == {key[0] for key in alias_keys}
    managed.restart_count += 1
    candidates, _, _ = await reconciler.render_route(None, route)
    new_keys = {
        (candidate['cluster'], candidate['targetId']) for candidate in candidates[1:]
    }
    assert alias_keys == new_keys
    identity = '-w' if hybrid else '-dp'
    assert all(identity in candidate['cluster'] for candidate in candidates[1:])
