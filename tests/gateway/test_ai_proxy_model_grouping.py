from typing import Any, Dict, List, Optional
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gpustack.config.config import Config, GatewayPluginEntry
from gpustack.gateway.client.extensions_higress_io_v1_api import (
    WasmPluginMatchRule,
    WasmPluginSpec,
)
from gpustack.gateway.utils import (
    ModelAIProxyGroup,
    _ai_proxy_anthropic_capabilities,
    ai_proxy_diff_spec,
    ai_proxy_model_provider_config,
    ai_proxy_override,
    apply_ai_proxy_override,
    cleanup_ai_proxy_config,
    model_ai_proxy_plugin_spec,
    model_ai_proxy_provider_id,
    provider_id_prefix,
    request_priority_target,
)

from gpustack.schemas.model_provider import ModelProvider
from gpustack.schemas.models import Model, RoleSpec

ROUTE_A = "default/ai-route-route-1.internal"
ROUTE_A_FALLBACK = "default/ai-route-route-1.fallback.internal"
ROUTE_B = "default/ai-route-route-2.internal"
ROUTE_B_FALLBACK = "default/ai-route-route-2.fallback.internal"

LEGACY_A = "ai-route-route-1"


def _spec(
    providers: Optional[List[Dict[str, Any]]] = None,
    match_rules: Optional[List[WasmPluginMatchRule]] = None,
) -> WasmPluginSpec:
    return WasmPluginSpec(
        defaultConfig={"providers": providers or []},
        matchRules=match_rules or [],
    )


def _rule(provider_id: str, ingress: str, services: List[str]) -> WasmPluginMatchRule:
    # The legacy per-route rule form: ingress-keyed. Fresh rules are built by
    # model_ai_proxy_plugin_spec and carry no ingress.
    return WasmPluginMatchRule(
        config={"activeProviderId": provider_id},
        configDisable=False,
        service=services,
        ingress=[ingress],
    )


def _service_rule(provider_id: str, services: List[str]) -> WasmPluginMatchRule:
    """The current rule form: service-only, no ingress."""
    return WasmPluginMatchRule(
        config={"activeProviderId": provider_id},
        configDisable=False,
        service=services,
    )


def _provider_ids(spec: WasmPluginSpec) -> List[str]:
    return [p["id"] for p in spec.defaultConfig["providers"]]


def _rule_keys(spec: WasmPluginSpec) -> List[tuple]:
    return [
        (
            (r.config or {}).get("activeProviderId"),
            tuple(r.ingress or []),
            tuple(r.service or []),
        )
        for r in spec.matchRules or []
    ]


def test_provider_id_is_per_deployment():
    assert model_ai_proxy_provider_id(7) == "gpustack-model-7"


def test_api_tokens_only_present_when_supplied():
    with_token = ai_proxy_model_provider_config("gpustack-model-7", ["gpustack_ak_sk"])
    assert with_token["apiTokens"] == ["gpustack_ak_sk"]
    # Absent rather than empty: an empty list would be a CR change with no
    # meaning, and ai-proxy's fallback to the inbound header is what we want.
    assert "apiTokens" not in ai_proxy_model_provider_config("gpustack-model-7")


def test_capabilities_only_present_when_anthropic_is_native():
    plain = ai_proxy_model_provider_config("gpustack-model-7")
    # The openai provider's own defaults already cover the OpenAI surface, so
    # the common case must not write a capabilities map at all -- an empty one
    # would be a CR change with no meaning.
    assert "capabilities" not in plain
    assert plain["type"] == "openai"

    native = ai_proxy_model_provider_config(
        "gpustack-model-7", native_anthropic_api=True
    )
    # Still an openai provider: capabilities merge over its defaults, so this is
    # the OpenAI surface *plus* Anthropic rather than a swap.
    assert native["type"] == "openai"
    assert native["capabilities"] == {
        "anthropic/v1/messages": "/v1/messages",
        "anthropic/v1/messages/count_tokens": "/v1/messages/count_tokens",
    }


def test_plain_group_keeps_openai_provider_type():
    providers, _rules = model_ai_proxy_plugin_spec(
        groups=[
            ModelAIProxyGroup(
                model_id=9,
                service_names={"model-9-1.static"},
            )
        ]
    )
    assert providers[0]["type"] == "openai"


def test_capabilities_do_not_alias_the_module_level_map():
    """Every provider entry owns its capabilities dict.

    Nothing in the builder copies ``_ai_proxy_anthropic_capabilities``
    explicitly -- pydantic validation and ``model_dump`` each construct a fresh
    dict on the way through. That makes the isolation an implementation detail
    of pydantic rather than something the code states, so assert it: a provider
    entry mutated by a later reconcile step must not reach the shared map or
    another deployment's entry.
    """
    before = dict(_ai_proxy_anthropic_capabilities)
    first = ai_proxy_model_provider_config(
        "gpustack-model-1", native_anthropic_api=True
    )
    second = ai_proxy_model_provider_config(
        "gpustack-model-2", native_anthropic_api=True
    )

    assert first["capabilities"] is not _ai_proxy_anthropic_capabilities
    assert first["capabilities"] is not second["capabilities"]

    first["capabilities"]["anthropic/v1/messages"] = "/mutated"
    assert _ai_proxy_anthropic_capabilities == before
    assert second["capabilities"] == before


def test_native_anthropic_api_reaches_the_provider_entry():
    providers, _ = model_ai_proxy_plugin_spec(
        [
            ModelAIProxyGroup(
                model_id=5,
                api_tokens=["t"],
                service_names={"model-5-1.static"},
                native_anthropic_api=True,
            )
        ],
    )
    (provider,) = providers
    assert "anthropic/v1/messages" in provider["capabilities"]


def test_plugin_spec_groups_by_deployment():
    groups = [
        ModelAIProxyGroup(
            model_id=9,
            api_tokens=["token-cluster-2"],
            service_names={"model-9-2.static", "model-9-1.static"},
        ),
        ModelAIProxyGroup(
            model_id=5,
            api_tokens=["token-cluster-1"],
            service_names={"model-5-1.static"},
        ),
    ]

    providers, rules = model_ai_proxy_plugin_spec(groups)

    # One provider per deployment, each holding its own cluster's token.
    assert [p["id"] for p in providers] == ["gpustack-model-5", "gpustack-model-9"]
    assert providers[0]["apiTokens"] == ["token-cluster-1"]
    assert providers[1]["apiTokens"] == ["token-cluster-2"]
    # One service-only rule per deployment: service names are globally unique,
    # so the rule selects the provider on the main ingress, the fallback
    # ingress and the LB-selected cluster alike. Services are sorted so an
    # unchanged deployment yields a byte-identical CR.
    assert [(r.config["activeProviderId"], r.ingress, r.service) for r in rules] == [
        ("gpustack-model-5", [], ["model-5-1.static"]),
        ("gpustack-model-9", [], ["model-9-1.static", "model-9-2.static"]),
    ]


def test_plugin_spec_skips_deployment_without_services():
    providers, rules = model_ai_proxy_plugin_spec(
        [ModelAIProxyGroup(model_id=5, api_tokens=["t"])]
    )
    assert providers == []
    assert rules == []


def _cfg_with_plugin_config(config: Optional[Dict[str, Any]]) -> Config:
    cfg = Config(data_dir="/tmp/gpustack-test-data")
    cfg.gateway_plugin = (
        {"gpustack-ai-proxy": GatewayPluginEntry(config=config)}
        if config is not None
        else None
    )
    return cfg


def test_tool_call_validation_strict_lands_in_default_config():
    cfg = _cfg_with_plugin_config({"toolCallValidation": "strict"})
    assert apply_ai_proxy_override({"providers": []}, cfg) == {
        "providers": [],
        "toolCallValidation": "strict",
    }


def test_tool_call_validation_absent_when_unconfigured():
    # Absent rather than "off": the plugin's own default governs, and the
    # reconciler's diff stays quiet for deployments that never set it.
    # cfg=None (a caller that cannot see the server config) is also a no-op;
    # the stripping hazard it would pose is pinned by the test below.
    assert apply_ai_proxy_override({"providers": []}, None) == {"providers": []}
    assert apply_ai_proxy_override(
        {"providers": []}, _cfg_with_plugin_config(None)
    ) == {"providers": []}


def test_tool_call_validation_preserved_when_cfg_unavailable():
    # Several reconcilers write this CR; one invoked without the server
    # config must leave the keys a sibling wrote alone, or a provider event
    # would flap the setting against the model reconciler's writes.
    live = {"providers": [], "toolCallValidation": "strict"}
    assert apply_ai_proxy_override(live, None) == {
        "providers": [],
        "toolCallValidation": "strict",
    }


def test_tool_call_validation_removed_after_config_deleted():
    live = {"providers": [], "toolCallValidation": "strict"}
    assert "toolCallValidation" not in apply_ai_proxy_override(
        live, _cfg_with_plugin_config(None)
    )
    # Unconfigured config (entry present, config empty) recycles the same way.
    assert "toolCallValidation" not in apply_ai_proxy_override(
        {"toolCallValidation": "strict"}, _cfg_with_plugin_config(None)
    )


def test_tool_call_validation_rejects_fields_outside_the_whitelist():
    # ai-proxy's defaultConfig carries providers with apiTokens; accepting
    # them here would be a path to hand the plugin upstream credentials
    # around the management plane. The rejection names field locations only:
    # the validation error's own text embeds the rejected input values, and
    # credentials have no business in a startup or controller log.
    with pytest.raises(ValueError, match="gpustack-ai-proxy") as excinfo:
        ai_proxy_override(_cfg_with_plugin_config({"apiTokens": ["gpustack_ak_sk"]}))
    assert "apiTokens" in str(excinfo.value)
    assert "gpustack_ak_sk" not in str(excinfo.value)
    with pytest.raises(ValueError, match="gpustack-ai-proxy"):
        ai_proxy_override(_cfg_with_plugin_config({"providers": []}))


def test_tool_call_validation_rejects_unknown_mode():
    # The plugin would silently fall back to off on an unknown value; the
    # server refuses it instead so a typo surfaces at startup.
    with pytest.raises(ValueError):
        ai_proxy_override(_cfg_with_plugin_config({"toolCallValidation": "lazy"}))


def test_reconcile_applies_override_only_to_default_config():
    cfg = _cfg_with_plugin_config({"toolCallValidation": "strict"})
    live = WasmPluginSpec(
        defaultConfig={
            "providers": [],
            "toolCallValidation": "off",
        },
        matchRules=[
            WasmPluginMatchRule(
                config={"activeProviderId": "gpustack-model-5"},
                configDisable=False,
                service=["model-5-1.static"],
            )
        ],
    )

    result = ai_proxy_diff_spec(
        live,
        expected_providers=[],
        expected_match_rules=[],
        cfg=cfg,
    )

    assert result.defaultConfig["toolCallValidation"] == "strict"
    # The rule inherits the global config inside the plugin; GPUStack never
    # writes the field per rule.
    assert all("toolCallValidation" not in (r.config or {}) for r in result.matchRules)


def test_reconcile_replaces_stale_rules_of_the_same_provider():
    """A deployment's rules have exactly one owner form: reconciling a route
    that points at the deployment replaces every rule of that provider with
    the fresh service-only one -- a stale ingress-keyed rule another route
    wrote retires in the same write, whatever ingress it carries."""
    live = _spec(
        providers=[ai_proxy_model_provider_config("gpustack-model-5", ["token"])],
        match_rules=[_rule("gpustack-model-5", ROUTE_B, ["model-5-1.static"])],
    )
    providers, rules = model_ai_proxy_plugin_spec(
        [
            ModelAIProxyGroup(
                model_id=5, api_tokens=["token"], service_names={"model-5-1.static"}
            )
        ]
    )

    result = ai_proxy_diff_spec(
        live,
        expected_providers=providers,
        expected_match_rules=rules,
        owned_provider_ids={"gpustack-model-5", LEGACY_A},
    )

    assert _provider_ids(result) == ["gpustack-model-5"], "provider must not duplicate"
    assert _rule_keys(result) == [("gpustack-model-5", (), ("model-5-1.static",))]


def test_route_removal_retires_only_the_legacy_per_route_entry():
    live = _spec(
        providers=[
            ai_proxy_model_provider_config("gpustack-model-5", ["token"]),
            {"id": LEGACY_A, "type": "openai"},
        ],
        match_rules=[
            _service_rule("gpustack-model-5", ["model-5-1.static"]),
            _rule(LEGACY_A, ROUTE_A, ["model-5-1.static"]),
        ],
    )

    result = ai_proxy_diff_spec(
        live,
        expected_providers=[],
        expected_match_rules=[],
        owned_provider_ids={LEGACY_A},
    )

    # Deployment entries are model-scoped: deleting the route keeps them until
    # the deployment goes; only the route's own legacy entry retires.
    assert _rule_keys(result) == [("gpustack-model-5", (), ("model-5-1.static",))]
    assert _provider_ids(result) == ["gpustack-model-5"]


def test_deployment_provider_survives_last_route_removal():
    """Deployment entries are garbage collected with the deployment, not with
    the last route pointing at it: a rule a deleted route leaves behind on a
    live deployment is inert (no route leads traffic to those services) and
    retires when the deployment does."""
    live = _spec(
        providers=[ai_proxy_model_provider_config("gpustack-model-5", ["token"])],
        match_rules=[_service_rule("gpustack-model-5", ["model-5-1.static"])],
    )

    result = ai_proxy_diff_spec(
        live,
        expected_providers=[],
        expected_match_rules=[],
        owned_provider_ids=set(),
    )

    assert _rule_keys(result) == [("gpustack-model-5", (), ("model-5-1.static",))]
    assert _provider_ids(result) == ["gpustack-model-5"]


def test_token_change_updates_the_existing_provider_entry():
    live = _spec(
        providers=[ai_proxy_model_provider_config("gpustack-model-5", ["old-token"])],
        match_rules=[_service_rule("gpustack-model-5", ["model-5-1.static"])],
    )
    providers, rules = model_ai_proxy_plugin_spec(
        [
            ModelAIProxyGroup(
                model_id=5, api_tokens=["new-token"], service_names={"model-5-1.static"}
            )
        ]
    )

    result = ai_proxy_diff_spec(
        live,
        expected_providers=providers,
        expected_match_rules=rules,
        owned_provider_ids={"gpustack-model-5"},
    )

    assert _provider_ids(result) == ["gpustack-model-5"]
    assert result.defaultConfig["providers"][0]["apiTokens"] == ["new-token"]


def test_external_provider_reconcile_leaves_deployment_entries_alone():
    """``ModelProviderController`` owns ``provider-<id>`` entries and reconciles
    them by id prefix; its rules match on service only, so they carry no ingress.
    """
    live = _spec(
        providers=[
            ai_proxy_model_provider_config("gpustack-model-5", ["token"]),
            {"id": "provider-3", "type": "openai", "apiTokens": ["stale"]},
        ],
        match_rules=[
            _service_rule("gpustack-model-5", ["model-5-1.static"]),
            WasmPluginMatchRule(
                config={"activeProviderId": "provider-3"},
                configDisable=False,
                service=["provider-3.dns"],
            ),
        ],
    )

    result = ai_proxy_diff_spec(
        live,
        expected_providers=[
            {"id": "provider-3", "type": "openai", "apiTokens": ["ok"]}
        ],
        expected_match_rules=[
            WasmPluginMatchRule(
                config={"activeProviderId": "provider-3"},
                configDisable=False,
                service=["provider-3.dns"],
            )
        ],
        operating_id_prefix=provider_id_prefix,
    )

    assert _provider_ids(result) == ["gpustack-model-5", "provider-3"]
    assert [p for p in result.defaultConfig["providers"] if p["id"] == "provider-3"][0][
        "apiTokens"
    ] == ["ok"]
    assert _rule_keys(result) == [
        ("gpustack-model-5", (), ("model-5-1.static",)),
        ("provider-3", (), ("provider-3.dns",)),
    ]


def test_diff_is_idempotent():
    groups = [
        ModelAIProxyGroup(
            model_id=5,
            api_tokens=["token"],
            service_names={"model-5-2.static", "model-5-1.static"},
        )
    ]
    providers, rules = model_ai_proxy_plugin_spec(groups)

    first = ai_proxy_diff_spec(
        _spec(),
        expected_providers=providers,
        expected_match_rules=rules,
        owned_provider_ids={"gpustack-model-5", LEGACY_A},
    )
    providers, rules = model_ai_proxy_plugin_spec(groups)
    second = ai_proxy_diff_spec(
        first,
        expected_providers=providers,
        expected_match_rules=rules,
        owned_provider_ids={"gpustack-model-5", LEGACY_A},
    )

    assert second.model_dump(exclude_none=True) == first.model_dump(exclude_none=True)


def test_diff_returns_none_when_plugin_absent():
    assert (
        ai_proxy_diff_spec(None, expected_providers=[], expected_match_rules=[]) is None
    )


def test_legacy_route_entry_migrates_in_one_write():
    """A route retires its own legacy entry in the same write that adds the
    deployment entry replacing it, so it is never left without a provider.
    Ownership is the provider id -- the legacy one derives from the route id
    -- so the legacy rules drop whatever ingress they carry.
    """
    live = _spec(
        providers=[{"id": LEGACY_A, "type": "openai"}],
        match_rules=[
            _rule(LEGACY_A, ROUTE_A, ["model-5-1.static"]),
            _rule(LEGACY_A, ROUTE_A_FALLBACK, ["model-5-1.static"]),
        ],
    )
    providers, rules = model_ai_proxy_plugin_spec(
        [
            ModelAIProxyGroup(
                model_id=5,
                api_tokens=["token"],
                service_names={"model-5-1.static"},
            )
        ]
    )

    result = ai_proxy_diff_spec(
        live,
        expected_providers=providers,
        expected_match_rules=rules,
        owned_provider_ids={"gpustack-model-5", LEGACY_A},
    )

    assert _provider_ids(result) == ["gpustack-model-5"]
    assert _rule_keys(result) == [("gpustack-model-5", (), ("model-5-1.static",))]


def test_another_routes_legacy_entry_is_left_alone():
    """Ownership is by provider id, so reconciling one route must not retire
    the legacy entry of a route that has not reconciled yet.
    """
    live = _spec(
        providers=[{"id": "ai-route-route-2", "type": "openai"}],
        match_rules=[_rule("ai-route-route-2", ROUTE_B, ["model-9-1.static"])],
    )

    result = ai_proxy_diff_spec(
        live,
        expected_providers=[],
        expected_match_rules=[],
        owned_provider_ids={LEGACY_A},
    )

    assert _provider_ids(result) == ["ai-route-route-2"]
    assert _rule_keys(result) == [
        ("ai-route-route-2", (ROUTE_B,), ("model-9-1.static",))
    ]


@pytest.mark.asyncio
async def test_startup_cleanup_drops_only_entries_nothing_will_reconcile():
    """The startup pass keeps live providers and live deployments, and
    retires every legacy per-route entry wholesale — running this pass
    means control is already on this server version, so the per-route
    entries are dropped in one deterministic write instead of racing
    per-route retirements against sibling reconciles; the replay
    rewrites each deployment's own entry moments later."""
    live_plugin = {
        "metadata": {"name": "gpustack-ai-proxy"},
        "spec": {
            "defaultConfig": {
                "providers": [
                    {"id": LEGACY_A, "type": "openai"},
                    {"id": "ai-route-route-404", "type": "openai"},
                    {"id": "gpustack-model-5", "type": "openai"},
                    {"id": "gpustack-model-404", "type": "openai"},
                    {"id": "provider-3", "type": "openai"},
                    {"id": "provider-404", "type": "openai"},
                ]
            },
            "matchRules": [
                # legacy entry of a LIVE route — retired here too
                _rule(LEGACY_A, ROUTE_A, ["model-5-1.static"]).model_dump(),
                _service_rule("gpustack-model-5", ["model-5-1.static"]).model_dump(),
                _service_rule(
                    "gpustack-model-404", ["model-404-1.static"]
                ).model_dump(),
            ],
        },
    }
    api = MagicMock()
    api.get_wasmplugin = AsyncMock(return_value=live_plugin)
    api.edit_wasmplugin = AsyncMock()

    with (
        patch("gpustack.gateway.utils.ExtensionsHigressIoV1Api", return_value=api),
        patch("gpustack.gateway.utils.k8s_client.ApiClient"),
    ):
        await cleanup_ai_proxy_config(
            providers=[ModelProvider(id=3, name="p3")],
            models=[Model(id=5, name="m5")],
            k8s_config=MagicMock(),
            namespace="higress-system",
        )

    body = api.edit_wasmplugin.await_args.kwargs["body"]
    assert _provider_ids(body.spec) == [
        "gpustack-model-5",
        "provider-3",
    ]
    assert _rule_keys(body.spec) == [
        ("gpustack-model-5", (), ("model-5-1.static",)),
    ]


@pytest.mark.asyncio
async def test_startup_cleanup_drops_only_dead_providers():
    """Retention is judged by provider id: entries of a deployment or provider
    that no longer exists are dropped, a rule a deleted route left behind on a
    live deployment is kept (inert — no route leads traffic to those services
    — and retired with the deployment), and the legacy per-route entry of a
    route that no longer exists is dropped.
    """
    live_plugin = {
        "metadata": {"name": "gpustack-ai-proxy"},
        "spec": {
            "defaultConfig": {
                "providers": [
                    {"id": "gpustack-model-5", "type": "openai"},
                    {"id": "provider-3", "type": "openai"},
                ]
            },
            "matchRules": [
                _service_rule("gpustack-model-5", ["model-5-1.static"]).model_dump(),
                # Route 2 is gone, but the deployment provider is alive.
                _rule("ai-route-route-2", ROUTE_B, ["model-5-1.static"]).model_dump(),
                _service_rule("provider-3", ["provider-3.dns"]).model_dump(),
            ],
        },
    }
    api = MagicMock()
    api.get_wasmplugin = AsyncMock(return_value=live_plugin)
    api.edit_wasmplugin = AsyncMock()

    with (
        patch("gpustack.gateway.utils.ExtensionsHigressIoV1Api", return_value=api),
        patch("gpustack.gateway.utils.k8s_client.ApiClient"),
    ):
        await cleanup_ai_proxy_config(
            providers=[ModelProvider(id=3, name="p3")],
            models=[Model(id=5, name="m5")],
            k8s_config=MagicMock(),
            namespace="higress-system",
        )

    body = api.edit_wasmplugin.await_args.kwargs["body"]
    assert _rule_keys(body.spec) == [
        ("gpustack-model-5", (), ("model-5-1.static",)),
        ("provider-3", (), ("provider-3.dns",)),
    ]
    assert _provider_ids(body.spec) == ["gpustack-model-5", "provider-3"]


def test_none_config_and_default_config_are_tolerated():
    """``config`` and ``defaultConfig`` are Optional on the CR models, so a
    hand-edited ``null`` must not crash the reconcile.
    """
    live = WasmPluginSpec(
        defaultConfig=None,
        matchRules=[WasmPluginMatchRule(config=None, ingress=[ROUTE_B])],
    )

    result = ai_proxy_diff_spec(
        live,
        expected_providers=[ai_proxy_model_provider_config("gpustack-model-5", ["t"])],
        expected_match_rules=[_service_rule("gpustack-model-5", ["model-5-1.static"])],
        owned_provider_ids={"gpustack-model-5"},
    )

    assert _provider_ids(result) == ["gpustack-model-5"]
    assert _rule_keys(result) == [
        (None, (ROUTE_B,), ()),
        ("gpustack-model-5", (), ("model-5-1.static",)),
    ]


def test_request_priority_target_is_only_written_when_the_engine_takes_one():
    targeted = ai_proxy_model_provider_config(
        "gpustack-model-7", request_priority_target="vllm"
    )

    assert targeted["requestPriorityTarget"] == "vllm"
    # Absent rather than empty: an empty value is not one ai-proxy recognises,
    # and it would log the provider up as misconfigured on every parse.
    assert "requestPriorityTarget" not in ai_proxy_model_provider_config(
        "gpustack-model-7"
    )


def test_a_group_carries_its_request_priority_target():
    providers, _rules = model_ai_proxy_plugin_spec(
        groups=[
            ModelAIProxyGroup(
                model_id=9,
                service_names={"model-9-1.static"},
                request_priority_target="sglang",
            )
        ]
    )

    assert providers[0]["requestPriorityTarget"] == "sglang"


def _model(backend, roles=None, **overrides):
    fields = dict(
        id=7,
        name="llama",
        source="local_path",
        local_path="/models/llama",
        backend=backend,
        backend_version="0.11.0",
        backend_parameters=[],
        replicas=1,
        cluster_id=3,
        roles=roles,
    )
    fields.update(overrides)
    return Model(**fields)


# The parameters that turn priority scheduling on in each engine family.
def _turned_on(backend):
    if backend == "vLLM":
        return ["--scheduling-policy", "priority"]
    if backend == "SGLang":
        return ["--enable-priority-scheduling"]
    return []


@pytest.mark.parametrize(
    "backend, backend_families, expected",
    [
        # Left on the engine's default: no priority is carried in.
        ("vLLM", None, None),
        ("SGLang", None, None),
        ("MindIE", None, None),
        ("llama-box", None, None),
        # An independent backend is known by the family it declares, but the
        # form ai-proxy translates into is the built-in engine's, so none is
        # delivered.
        ("vendor-vllm", {"vendor-vllm": "vLLM"}, None),
        ("vendor-engine", {"vendor-engine": "MindIE"}, None),
    ],
)
def test_an_ordinary_deployment_is_scheduled_by_its_own_engine(
    backend, backend_families, expected
):
    """ai-proxy can only translate a priority for an engine whose form it
    knows; anything else must get no target, or the request would carry a
    member that engine may reject."""
    assert request_priority_target(_model(backend), backend_families) == expected


@pytest.mark.parametrize(
    "overrides, expected",
    [
        # GPUStack does not turn the policy on: a deployment that names none
        # runs the engine's default, which refuses a non-zero priority.
        ({}, None),
        # Turned on by the operator, in either spelling, or by the run command
        # the engine is started with.
        ({"backend_parameters": ["--scheduling-policy", "priority"]}, "vllm"),
        ({"backend_parameters": ["--scheduling_policy=priority"]}, "vllm"),
        ({"run_command": "vllm serve --scheduling-policy priority"}, "vllm"),
        # Pinned to another policy: vLLM rejects a non-zero priority there, so
        # none may be carried into the request.
        ({"backend_parameters": ["--scheduling-policy", "fcfs"]}, None),
        ({"backend_parameters": ["--scheduling-policy=fcfs"]}, None),
        ({"backend_parameters": ["--scheduling_policy", "fcfs"]}, None),
        ({"run_command": "vllm serve --scheduling_policy fcfs"}, None),
        # The deployment's own flags come after its run command, so they are
        # the ones the engine runs with.
        (
            {
                "run_command": "vllm serve --scheduling-policy priority",
                "backend_parameters": ["--scheduling-policy", "fcfs"],
            },
            None,
        ),
        # Not known to take a priority.
        ({"backend_parameters": ["--scheduling-policy", "priority", "--omni"]}, None),
    ],
)
def test_a_vllm_engine_gets_a_target_only_if_priority_scheduling_is_turned_on(
    overrides, expected
):
    """The gateway must not deliver a priority the engine will refuse, and
    does not switch the policy on for the operator: the engine is asked only
    when its own deployment did."""
    assert request_priority_target(_model("vLLM", **overrides)) == expected


@pytest.mark.parametrize(
    "backend_parameters, expected",
    [
        ([], None),
        (["--enable-priority-scheduling"], "sglang"),
        (["--enable_priority_scheduling"], "sglang"),
        (["--enable-priority-scheduling=true"], "sglang"),
        (["--enable-priority-scheduling", "false"], None),
        (
            ["--enable-priority-scheduling=false", "--enable-priority-scheduling"],
            "sglang",
        ),
        (["--enable-priority-scheduling", "--enable-priority-scheduling=0"], None),
    ],
)
def test_an_sglang_engine_gets_a_target_only_if_priority_scheduling_is_turned_on(
    backend_parameters, expected
):
    """SGLang drops a priority unless the deployment turned scheduling by it
    on; the last value of the flag is the one the engine runs with."""
    assert (
        request_priority_target(_model("SGLang", backend_parameters=backend_parameters))
        == expected
    )


def test_an_sglang_engine_reads_the_flag_from_its_run_command():
    assert (
        request_priority_target(
            _model(
                "SGLang",
                run_command="python -m sglang.launch_server --enable-priority-scheduling",
            )
        )
        == "sglang"
    )


def test_an_sglang_engines_own_flag_beats_its_run_commands():
    """The deployment's flags are passed after its run command, so they are
    the ones the engine runs with: turned off there, a run command that
    happens to carry the flag does not make the engine priority-scheduled."""
    assert (
        request_priority_target(
            _model(
                "SGLang",
                backend_parameters=["--enable-priority-scheduling", "false"],
                run_command="python -m sglang.launch_server --enable-priority-scheduling",
            )
        )
        is None
    )


def test_an_engine_roles_own_parameters_decide_for_it():
    """A role's overrides are the engine's: prefill left on the engine's
    default inside an otherwise priority-scheduled group leaves that group
    untranslated."""

    def engine(name, parameters):
        return RoleSpec(
            name=name,
            backend="vLLM",
            backend_version="0.11.0",
            backend_parameters=parameters,
        )

    on = ["--scheduling-policy", "priority"]

    both_on = _model(
        "vLLM Router",
        roles=[RoleSpec(name="router"), engine("prefill", on), engine("decode", on)],
    )
    assert request_priority_target(both_on) == "vllm"

    for name, parameters in (
        ("prefill", ["--scheduling-policy", "fcfs"]),
        ("decode", None),
    ):
        engines = {"prefill": engine("prefill", on), "decode": engine("decode", on)}
        engines[name] = engine(name, parameters)
        model = _model(
            "vLLM Router", roles=[RoleSpec(name="router"), *engines.values()]
        )
        assert request_priority_target(model) is None


@pytest.mark.parametrize(
    "router, prefill, decode, expected",
    [
        ("vLLM Router", "vLLM", "vLLM", "vllm"),
        ("SGLang Router", "SGLang", "SGLang", "sglang"),
        # A router of a priority-aware family forwards to engines that are
        # not: it does not schedule, so it gets no say.
        ("vLLM", "MindIE", "MindIE", None),
        # Mixed engines: right for some members of the group is wrong for
        # the others, so neither is told.
        ("vLLM Router", "vLLM", "SGLang", None),
        ("vLLM Router", "vLLM", "MindIE", None),
        # A role with no backend of its own inherits the deployment's.
        ("SGLang", None, None, "sglang"),
    ],
)
def test_a_disaggregated_deployment_is_scheduled_by_its_engines(
    router, prefill, decode, expected
):
    def role(name, backend):
        # A role that names a backend owns its parameters too, so each engine
        # is the one that turned the policy on for itself.
        return RoleSpec(
            name=name,
            backend=backend,
            backend_version="0.11.0" if backend == "vLLM" else None,
            backend_parameters=_turned_on(backend) or None,
        )

    model = _model(
        router,
        backend_parameters=(
            ["--enable-priority-scheduling"] if (prefill or decode) is None else []
        ),
        roles=[
            RoleSpec(name="router"),
            role("prefill", prefill) if prefill else RoleSpec(name="prefill"),
            role("decode", decode) if decode else RoleSpec(name="decode"),
        ],
    )

    assert request_priority_target(model) == expected
