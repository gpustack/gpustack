from types import SimpleNamespace
from typing import Any, Dict, List, Optional
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gpustack.config.config import Config, GatewayPluginEntry
from gpustack.gateway.client.extensions_higress_io_v1_api import (
    WasmPluginMatchRule,
    WasmPluginSpec,
)
from gpustack.gateway.labels_annotations import managed_labels
from gpustack.gateway.utils import (
    ModelAIProxyGroup,
    _ai_proxy_resolved_names,
    ai_proxy_deployment_model_mapping,
    ai_proxy_diff_spec,
    ai_proxy_model_deny_sentinel,
    ai_proxy_model_provider_config,
    ai_proxy_model_provider_type,
    ai_proxy_override,
    ai_proxy_provider_model_mapping,
    apply_ai_proxy_override,
    cleanup_ai_proxy_config,
    log_request_priority_warnings,
    model_ai_proxy_engine,
    model_ai_proxy_plugin_spec,
    model_ai_proxy_provider_id,
    provider_id_prefix,
    request_priority_problems,
    request_priority_target,
    request_priority_warnings,
)

from gpustack.schemas.model_provider import ModelProvider
from gpustack.schemas.models import (
    Model,
    RequestPriorityModeEnum,
    RoleDefaultSuppressions,
    RoleSpec,
)
from gpustack.utils.command import BackendSeed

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


def test_entry_is_the_gpustack_model_provider():
    # The plugin's own type for a self-hosted deployment, which the package
    # pin guarantees is in the shipped wasm module.
    assert ai_proxy_model_provider_type == "gpustack-model"
    assert ai_proxy_model_provider_config("gpustack-model-7")["type"] == (
        ai_proxy_model_provider_type
    )


def test_upstream_protocols_list_the_families_the_engine_serves():
    # Always written: with the field absent the plugin loads both families,
    # and an engine without a /v1/messages route would get Claude requests
    # passed through to it.
    plain = ai_proxy_model_provider_config("gpustack-model-7")
    assert plain["upstreamProtocols"] == ["openai"]

    native = ai_proxy_model_provider_config(
        "gpustack-model-7", native_anthropic_api=True
    )
    assert native["upstreamProtocols"] == ["openai", "anthropic"]


def test_capabilities_are_not_written():
    # The families' capability sets are the plugin's own, keyed on
    # upstreamProtocols; a capabilities map on top would only restate them,
    # and an empty one would be a CR change with no meaning.
    assert "capabilities" not in ai_proxy_model_provider_config("gpustack-model-7")
    assert "capabilities" not in ai_proxy_model_provider_config(
        "gpustack-model-7", native_anthropic_api=True
    )


def test_engine_only_present_when_supplied():
    # Absent rather than null: the plugin reads an unset engine as "nothing
    # that needs the engine applies".
    assert "engine" not in ai_proxy_model_provider_config("gpustack-model-7")
    assert (
        ai_proxy_model_provider_config("gpustack-model-7", engine="sglang")["engine"]
        == "sglang"
    )


def test_plain_group_renders_gpustack_model_provider_type():
    providers, _rules = model_ai_proxy_plugin_spec(
        groups=[
            ModelAIProxyGroup(
                model_id=9,
                service_names={"model-9-1.static"},
            )
        ]
    )
    assert providers[0]["type"] == "gpustack-model"
    assert providers[0]["upstreamProtocols"] == ["openai"]
    assert "engine" not in providers[0]


@pytest.mark.parametrize(
    "backend, roles, backend_families, engine",
    [
        ("vLLM", [], {}, "vllm"),
        ("SGLang", [], {}, "sglang"),
        # Unset is the vLLM default the scheduler places the deployment with.
        (None, [], {}, "vllm"),
        # An independent backend is known by the family it declares, and is
        # translated for like the built-in engine it declares itself to be.
        ("vllm-ascend", [], {"vllm-ascend": "vLLM"}, "vllm"),
        ("vendor-sglang", [], {"vendor-sglang": "SGLang"}, "sglang"),
        # One that declares nothing the plugin knows is no engine at all,
        # whatever its name suggests.
        ("vllm-ascend", [], {}, None),
        ("VoxBox", [], {}, None),
        # A PD group: each member's *effective* backend counts. A role naming
        # no backend inherits the deployment's; one backend in two spellings
        # is one engine; the fronting roles do not count.
        (
            None,
            [
                RoleSpec(name="prefill"),
                RoleSpec(name="decode", backend="sglang"),
                RoleSpec(name="router", backend="sglang-router"),
            ],
            {},
            None,
        ),
        (
            "SGLang",
            [
                RoleSpec(name="prefill"),
                RoleSpec(name="decode", backend=" SGLang "),
                RoleSpec(name="router", backend="sglang-router"),
            ],
            {},
            "sglang",
        ),
        ("vLLM", [RoleSpec(name="decode", backend=" vllm ")], {}, "vllm"),
        # Every member overrides the deployment backend: the deployment's own
        # value names no engine that runs.
        (
            "vLLM",
            [
                RoleSpec(name="prefill", backend="SGLang"),
                RoleSpec(name="decode", backend="SGLang"),
            ],
            {},
            "sglang",
        ),
        ("vLLM", [RoleSpec(name="decode", backend="SGLang")], {}, "sglang"),
        ("SGLang", [RoleSpec(name="decode", backend="VoxBox")], {}, None),
        # Members on different families render no single engine.
        (
            "vLLM",
            [
                RoleSpec(name="prefill"),
                RoleSpec(name="decode", backend="vendor-sglang"),
            ],
            {"vendor-sglang": "SGLang"},
            None,
        ),
    ],
)
def test_engine_follows_the_deployment_backend(
    backend, roles, backend_families, engine
):
    model = Model(id=5, name="m5", huggingface_repo_id="repo/m5", backend=backend)
    model.roles = roles or None
    assert model_ai_proxy_engine(model, backend_families) == engine


def test_engine_reaches_the_provider_entry():
    providers, _rules = model_ai_proxy_plugin_spec(
        groups=[
            ModelAIProxyGroup(
                model_id=9,
                service_names={"model-9-1.static"},
                engine="sglang",
            )
        ]
    )
    assert providers[0]["engine"] == "sglang"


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
    assert provider["upstreamProtocols"] == ["openai", "anthropic"]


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
        "metadata": {"name": "gpustack-ai-proxy", "labels": dict(managed_labels)},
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
        "metadata": {"name": "gpustack-ai-proxy", "labels": dict(managed_labels)},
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


AUTO = RequestPriorityModeEnum.AUTO
INCREASE = RequestPriorityModeEnum.INCREASE
DECREASE = RequestPriorityModeEnum.DECREASE
OFF = RequestPriorityModeEnum.OFF


def _model(backend, roles=None, **overrides):
    fields = dict(
        id=7,
        name="llama",
        source="local_path",
        local_path="/models/llama",
        backend=backend,
        backend_version="0.11.0",
        # On priority scheduling by default: what a deployment looks like
        # once the operator has turned it on. A test about an engine that
        # was not passes its own, empty or otherwise.
        backend_parameters=_turned_on(backend),
        replicas=1,
        cluster_id=3,
        roles=roles,
    )
    fields.update(overrides)
    return Model(**fields)


# The parameters that turn priority scheduling on in each engine family.
# A router is named after the engines it fronts.
def _turned_on(backend):
    if backend.startswith("vLLM"):
        return ["--scheduling-policy", "priority"]
    if backend.startswith("SGLang"):
        return ["--enable-priority-scheduling"]
    return []


def _managed(backend, mode=AUTO, roles=None, **overrides):
    """A deployment whose gateway takes charge of the request priority."""
    return _model(backend, roles=roles, request_priority_mode=mode, **overrides)


@pytest.mark.parametrize(
    "backend, turned_on",
    [("vLLM", True), ("vLLM", False), ("SGLang", True), ("SGLang", False)],
)
def test_off_leaves_the_priority_to_the_engine(backend, turned_on):
    """The default has the gateway translate nothing and judge nothing, even
    where the operator started the engine on priority scheduling: a priority
    in the request is then the engine's to read, as it was before."""
    parameters = _turned_on(backend) if turned_on else []
    model = _model(backend, backend_parameters=parameters)

    assert request_priority_target(model) is None
    assert request_priority_problems(model) == []
    assert request_priority_warnings(model) == []


@pytest.mark.parametrize(
    "backend, mode, expected",
    [
        # auto is the family's own direction: the lower value is the more
        # urgent one on vLLM, the higher one on SGLang.
        ("vLLM", AUTO, "vllm"),
        ("vLLM", DECREASE, "vllm"),
        ("SGLang", AUTO, "sglang"),
        ("SGLang", INCREASE, "sglang"),
    ],
)
def test_the_mode_names_a_direction_and_the_engines_name_the_target(
    backend, mode, expected
):
    model = _managed(backend, mode, backend_parameters=_turned_on(backend))

    assert request_priority_target(model) == expected
    assert request_priority_problems(model) == []
    assert request_priority_warnings(model) == []


@pytest.mark.parametrize(
    "backend, mode, mode_to_use",
    [("vLLM", INCREASE, "DECREASE"), ("SGLang", DECREASE, "INCREASE")],
)
def test_a_direction_the_engine_does_not_read_is_refused(backend, mode, mode_to_use):
    model = _managed(backend, mode, backend_parameters=_turned_on(backend))

    assert request_priority_target(model) is None
    (problem,) = request_priority_problems(model)
    assert f'"{mode_to_use}"' in problem


@pytest.mark.parametrize(
    "backend, backend_families",
    [
        ("MindIE", None),
        ("llama-box", None),
        # An independent backend is known by the family it declares, and this
        # one declares one the gateway has no translation for.
        ("vendor-engine", {"vendor-engine": "MindIE"}),
    ],
)
def test_an_engine_the_gateway_cannot_translate_for_takes_no_priority(
    backend, backend_families
):
    """ai-proxy can only translate a priority for an engine whose form it
    knows; anything else must get no target, or the request would carry a
    member that engine may reject."""
    model = _managed(backend)

    assert request_priority_target(model, backend_families) is None
    (problem,) = request_priority_problems(model, backend_families)
    assert "vLLM or SGLang" in problem
    assert request_priority_warnings(model, backend_families) == []


def test_an_independent_backend_is_translated_for_by_the_family_it_declares():
    model = _managed("vendor-vllm", backend_parameters=_turned_on("vLLM"))

    assert request_priority_target(model, {"vendor-vllm": "vLLM"}) == "vllm"
    assert request_priority_problems(model, {"vendor-vllm": "vLLM"}) == []


def test_a_vllm_omni_deployment_is_not_known_to_take_a_priority():
    model = _managed(
        "vLLM", backend_parameters=["--scheduling-policy", "priority", "--omni"]
    )

    assert request_priority_target(model) is None
    assert request_priority_problems(model)


INVERTED = [
    {"backend_parameters": ["--schedule-low-priority-values-first"]},
    {"backend_parameters": ["--schedule_low_priority_values_first=true"]},
    {
        "run_command": (
            "python -m sglang.launch_server --schedule-low-priority-values-first"
        )
    },
]


@pytest.mark.parametrize("inverted", INVERTED)
def test_an_inverted_sglang_is_followed_by_auto_and_refuses_the_opposite(inverted):
    """ai-proxy writes a priority in SGLang's default direction, the larger
    value the more urgent. Started inverted, the engine reads it the other
    way: AUTO follows the engine and is written the low-value-first way, the
    direction the deployment did choose is refused, and OFF always fits."""
    auto = _managed("SGLang", AUTO, **inverted)
    assert request_priority_target(auto) == "vllm"
    assert request_priority_problems(auto) == []
    assert request_priority_warnings(auto) == []

    stated = _managed("SGLang", INCREASE, **inverted)
    assert request_priority_target(stated) is None
    (problem,) = request_priority_problems(stated)
    assert "--schedule-low-priority-values-first" in problem
    assert '"AUTO"' in problem

    left_alone = _managed("SGLang", OFF, **inverted)
    assert request_priority_target(left_alone) is None
    assert request_priority_problems(left_alone) == []


@pytest.mark.parametrize("inverted", INVERTED)
def test_a_decrease_on_an_inverted_sglang_is_written_the_low_value_first_way(inverted):
    """An inverted SGLang schedules the lower value first, which is what the
    ``vllm`` target is ai-proxy's form for: the priority negated, plus a
    header only vLLM reads and SGLang leaves alone."""
    model = _managed("SGLang", DECREASE, **inverted)

    assert request_priority_target(model) == "vllm"
    assert request_priority_problems(model) == []


def test_a_decrease_on_an_upright_sglang_is_refused():
    """Without the parameter SGLang reads the larger value as the more urgent
    one, so a DECREASE priority would put the least urgent caller first."""
    model = _managed("SGLang", DECREASE)

    assert request_priority_target(model) is None
    (problem,) = request_priority_problems(model)
    assert "not started with --schedule-low-priority-values-first" in problem


def test_a_pd_group_has_to_be_inverted_whole():
    """One direction has to hold for every engine: handed a priority read the
    other way by one member of the group, the least urgent caller would go
    first there."""

    def engine(name, inverted):
        return RoleSpec(
            name=name,
            backend="SGLang",
            backend_parameters=(
                ["--enable-priority-scheduling"]
                + (["--schedule-low-priority-values-first"] if inverted else [])
            ),
        )

    split = [
        RoleSpec(name="router"),
        engine("prefill", True),
        engine("decode", False),
    ]
    (problem,) = request_priority_problems(
        _managed("SGLang Router", DECREASE, roles=split)
    )
    assert problem.startswith("Role decode is not started")

    # AUTO follows whichever way the engines read a priority, but one way
    # for the whole group: half and half is refused too.
    (problem,) = request_priority_problems(_managed("SGLang Router", AUTO, roles=split))
    assert "--schedule-low-priority-values-first" in problem
    assert "Role prefill" in problem and "Role decode" in problem

    whole_auto = [
        RoleSpec(name="router"),
        engine("prefill", True),
        engine("decode", True),
    ]
    assert request_priority_target(
        _managed("SGLang Router", AUTO, roles=whole_auto)
    ) == ("vllm")

    whole = [RoleSpec(name="router"), engine("prefill", True), engine("decode", True)]
    assert request_priority_target(
        _managed("SGLang Router", DECREASE, roles=whole)
    ) == ("vllm")


def test_an_sglang_engines_own_flag_beats_its_run_command():
    """The deployment's parameters are passed after its run command, so they
    are the ones the engine runs with: turned off there, a run command that
    happens to invert the direction does not make the engine inverted."""
    model = _managed(
        "SGLang",
        INCREASE,
        backend_parameters=["--schedule-low-priority-values-first", "false"],
        run_command=(
            "python -m sglang.launch_server --schedule-low-priority-values-first"
        ),
    )

    assert request_priority_target(model) == "sglang"
    assert request_priority_problems(model) == []


@pytest.mark.parametrize(
    "backend, parameter",
    [
        ("vLLM", "--scheduling-policy priority"),
        ("SGLang", "--enable-priority-scheduling"),
    ],
)
def test_auto_hands_over_a_priority_where_nothing_turns_scheduling_off(
    backend, parameter
):
    """With the mode on, GPUStack starts the engine with the parameter itself
    where the deployment did not: nothing said is on, and AUTO hands the
    priority over without a word."""
    model = _managed(backend, backend_parameters=[])

    assert request_priority_target(model) == backend.lower()
    assert request_priority_problems(model) == []
    assert request_priority_warnings(model) == []


@pytest.mark.parametrize(
    "backend, own_mode, pinned",
    [
        ("vLLM", DECREASE, ["--scheduling-policy", "fcfs"]),
        ("SGLang", INCREASE, ["--enable-priority-scheduling", "false"]),
    ],
)
def test_an_engine_the_deployment_pinned_off_is_not_overridden(
    backend, own_mode, pinned
):
    """A policy the deployment set itself is what the engine runs with:
    GPUStack does not replace it. The gateway then keeps AUTO's priority to
    itself, a stated direction still hands it over, and both say why."""
    auto = _managed(backend, backend_parameters=pinned)
    assert request_priority_target(auto) is None
    assert request_priority_problems(auto) == []
    (warning,) = request_priority_warnings(auto)
    assert "does not override" in warning
    assert (
        "--scheduling-policy priority" in warning
        or "--enable-priority-scheduling" in warning
    )

    stated = _managed(backend, own_mode, backend_parameters=pinned)
    assert request_priority_target(stated) == backend.lower()
    assert len(request_priority_warnings(stated)) == 1


def test_a_vllm_pinned_to_another_policy_counts_as_not_seen_on():
    pinned = _managed("vLLM", backend_parameters=["--scheduling-policy", "fcfs"])

    assert request_priority_target(pinned) is None
    (warning,) = request_priority_warnings(pinned)
    assert "--scheduling-policy priority" in warning

    stated = _managed(
        "vLLM", DECREASE, backend_parameters=["--scheduling-policy", "fcfs"]
    )
    assert request_priority_target(stated) == "vllm"


@pytest.mark.parametrize(
    "backend, run_command",
    [
        ("vLLM", "vllm serve --scheduling-policy priority"),
        ("SGLang", "python -m sglang.launch_server --enable-priority-scheduling"),
    ],
)
def test_an_engine_may_be_seen_on_priority_scheduling_by_its_run_command(
    backend, run_command
):
    model = _managed(backend, backend_parameters=[], run_command=run_command)

    assert request_priority_target(model) == backend.lower()
    assert request_priority_warnings(model) == []


def test_an_engine_roles_own_parameters_decide_for_it():
    """A role's overrides are the engine's: inside an otherwise
    priority-scheduled group, the role left on the engine's default is the
    one reported, by name."""

    def engine(name, parameters):
        return RoleSpec(
            name=name,
            backend="vLLM",
            backend_version="0.11.0",
            backend_parameters=parameters,
        )

    on = ["--scheduling-policy", "priority"]

    both_on = [RoleSpec(name="router"), engine("prefill", on), engine("decode", on)]
    assert request_priority_target(_managed("vLLM Router", roles=both_on)) == "vllm"
    assert request_priority_warnings(_managed("vLLM Router", roles=both_on)) == []

    # A role that says nothing is started on priority scheduling by GPUStack
    # like any other: taken over, and nothing to report.
    decode_quiet = [
        RoleSpec(name="router"),
        engine("prefill", on),
        engine("decode", []),
    ]
    assert (
        request_priority_target(_managed("vLLM Router", roles=decode_quiet)) == "vllm"
    )
    assert request_priority_warnings(_managed("vLLM Router", roles=decode_quiet)) == []

    # A role pinned to another policy is the one engine off, and is named.
    decode_pinned = [
        RoleSpec(name="router"),
        engine("prefill", on),
        engine("decode", ["--scheduling-policy", "fcfs"]),
    ]
    assert request_priority_target(_managed("vLLM Router", roles=decode_pinned)) is None
    model = _managed("vLLM Router", DECREASE, roles=decode_pinned)
    assert request_priority_target(model) == "vllm"
    (warning,) = request_priority_warnings(model)
    assert warning.startswith("Role decode is")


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
        return RoleSpec(
            name=name,
            backend=backend,
            backend_version="0.11.0" if backend == "vLLM" else None,
        )

    model = _managed(
        router,
        roles=[
            RoleSpec(name="router"),
            role("prefill", prefill) if prefill else RoleSpec(name="prefill"),
            role("decode", decode) if decode else RoleSpec(name="decode"),
        ],
    )

    assert request_priority_target(model) == expected
    assert bool(request_priority_problems(model)) is (expected is None)


def test_an_engine_is_reported_once_per_deployment_and_message(monkeypatch):
    """The gateway configuration is rebuilt from the model on every event
    that touches it, and the same engine would otherwise be reported on each."""
    from gpustack.gateway import utils as gateway_utils

    warning = MagicMock()
    monkeypatch.setattr(gateway_utils, "logger", SimpleNamespace(warning=warning))
    model = _managed("vLLM", backend_parameters=["--scheduling-policy", "fcfs"])

    log_request_priority_warnings(model)
    log_request_priority_warnings(model)

    assert warning.call_count == 1
    assert model.name in warning.call_args.args
    assert "--scheduling-policy priority" in warning.call_args.args[-1]


@pytest.mark.parametrize("backend, version", [("vLLM", "0.8.5"), ("SGLang", "0.5.2")])
def test_an_engine_version_before_the_flag_takes_no_priority(backend, version):
    """The worker starts no such engine on the flag, whatever the mode, so
    no priority can be carried into it: the same answer the worker reads,
    and one no mode can override, a stated direction included."""
    for mode in (AUTO, DECREASE, INCREASE):
        # Left to GPUStack to start: no flag of the deployment's own.
        model = _managed(backend, mode, backend_version=version, backend_parameters=[])
        assert request_priority_target(model) is None
        (problem,) = request_priority_problems(model)
        assert f"{backend.lower()} {version}" in problem
        assert 'request_priority_mode to "OFF"' in problem


def test_an_independent_backend_is_started_by_the_family_launcher():
    """ServeManager starts an independent backend through its declared
    family's launcher, so GPUStack adds the scheduling flag as it does for a
    built-in one: with nothing said, under AUTO the flag will be there. The
    version key is the backend's own, never an engine release, so it is not
    read against the flag's floor. The deployment's own flag is read too."""
    families = {"vendor-vllm": "vLLM"}
    bare = _managed("vendor-vllm", backend_parameters=[])

    assert request_priority_target(bare, families) == "vllm"
    assert request_priority_warnings(bare, families) == []

    passed = _managed(
        "vendor-vllm",
        backend_parameters=_turned_on("vLLM"),
        backend_version="0.8.5",
    )
    assert request_priority_target(passed, families) == "vllm"
    assert request_priority_problems(passed, families) == []


def test_an_sglang_diffusion_deployment_takes_no_priority():
    """An image or video deployment is started on another command path, one
    that takes no scheduling flag; a priority translated into it is dropped."""
    model = _managed("SGLang", categories=["image"])

    assert request_priority_target(model) is None
    assert request_priority_warnings(model) == []


@pytest.mark.parametrize(
    "backend, run_command, parameter",
    [
        (
            "vLLM",
            "vllm serve {{model_path}} --scheduling-policy {{policy}}",
            "--scheduling-policy priority",
        ),
        (
            "SGLang",
            "python -m sglang.launch_server --enable-priority-scheduling {{on}}",
            "--enable-priority-scheduling",
        ),
    ],
)
def test_a_policy_hidden_in_a_run_command_template_is_not_assumed(
    backend, run_command, parameter
):
    """The worker renders the command before it decides whether to add the
    flag, and a placeholder may stand for a policy that turns priority
    scheduling off. Read as written, the command says nothing, so under AUTO
    the gateway carries no priority in, and says where to put the flag."""
    hidden = _managed(backend, backend_parameters=[], run_command=run_command)

    assert request_priority_target(hidden) is None
    assert request_priority_problems(hidden) == []
    (warning,) = request_priority_warnings(hidden)
    assert "template placeholder" in warning
    assert parameter in warning

    # The parameter in the deployment's own parameters is read as written.
    # vLLM reads one direction whatever the command says, so the target is
    # named; SGLang's direction is read off the command, which may still
    # hide the parameter that inverts it, so under AUTO none is named.
    passed = _managed(backend, run_command=run_command)
    expected = "vllm" if backend == "vLLM" else None
    assert request_priority_target(passed) == expected


@pytest.mark.parametrize(
    "backend, seed, parameter",
    [
        (
            "vLLM",
            BackendSeed(run_command="vllm serve --scheduling-policy fcfs"),
            "--scheduling-policy priority",
        ),
        (
            "SGLang",
            BackendSeed(
                run_command="python -m sglang.launch_server "
                "--enable-priority-scheduling false"
            ),
            "--enable-priority-scheduling",
        ),
    ],
)
def test_what_the_backend_version_seeds_is_read_as_the_worker_reads_it(
    backend, seed, parameter
):
    """The worker starts the engine with the run command its backend version
    seeds where the deployment has none, and keeps the policy it names.
    Given the seeds, the gateway reads the same words: under AUTO no priority
    goes into an engine the version started on FCFS, and the warning says so.
    The deployment's own words come last and win, as they do for the engine."""
    model = _managed(backend, backend_parameters=[])
    seeds = {(backend, model.backend_version): seed}

    assert request_priority_target(model, None, seeds) is None
    (warning,) = request_priority_warnings(model, None, seeds)
    assert parameter in warning

    # The deployment's own flag is after the version's, and wins.
    own = _managed(backend, backend_parameters=_turned_on(backend))
    assert request_priority_target(own, None, seeds) == backend.lower()
    assert request_priority_warnings(own, None, seeds) == []

    # Without the seeds, as where they could not be loaded, only the
    # deployment's own words are read.
    assert request_priority_target(model) == backend.lower()


@pytest.mark.parametrize(
    "backend, seed, parameter",
    [
        (
            "vLLM",
            BackendSeed(parameters=["--scheduling-policy", "fcfs"]),
            "--scheduling-policy priority",
        ),
        (
            "SGLang",
            BackendSeed(parameters=["--enable-priority-scheduling", "false"]),
            "--enable-priority-scheduling",
        ),
    ],
)
def test_a_pd_plan_resolves_the_versions_default_parameters_per_role(
    backend, seed, parameter
):
    """What a backend version's defaults add is the PD plan's to apply: it
    resolves them into each role's own parameters, the defaults first, and
    the worker starts the role with the plan's words. The gateway reads the
    same: a `fcfs` default is not read as priority scheduling, and the role's
    own flag, coming after it, wins."""
    model = _model(
        backend,
        backend_parameters=[],
        request_priority_mode=AUTO,
        roles=[RoleSpec(name="prefill"), RoleSpec(name="decode")],
    )
    seeds = {(backend, model.backend_version): seed}

    assert request_priority_target(model, None, seeds) is None
    for warning in request_priority_warnings(model, None, seeds):
        assert parameter in warning

    own = _model(
        backend,
        backend_parameters=[],
        request_priority_mode=AUTO,
        roles=[
            RoleSpec(name="prefill", backend_parameters=_turned_on(backend)),
            RoleSpec(name="decode", backend_parameters=_turned_on(backend)),
        ],
    )
    assert request_priority_target(own, None, seeds) == backend.lower()


def test_a_plain_deployment_starts_on_its_own_words_alone():
    """The plain launcher applies no backend-version defaults: it starts the
    engine on its own base arguments, the run command where the deployment
    has none, and the deployment's own parameters -- `default_backend_param`
    reaches no plain deployment's command line. The gateway reads only what
    the launcher applies: a version default of `priority` beside a run
    command of `fcfs` leaves the engine on FCFS and AUTO with no target, and
    one of `fcfs` beside no words of the deployment's own leaves the engine
    on GPUStack's injection and AUTO with a target."""
    deployment = _managed("vLLM", backend_parameters=[])
    versioned = ("vLLM", deployment.backend_version)
    fcfs_seeds = {
        versioned: BackendSeed(
            run_command="vllm serve --scheduling-policy fcfs",
            parameters=["--scheduling-policy", "priority"],
        )
    }
    assert request_priority_target(deployment, None, fcfs_seeds) is None

    priority_seeds = {
        versioned: BackendSeed(parameters=["--scheduling-policy", "priority"])
    }
    assert request_priority_target(deployment, None, priority_seeds) == "vllm"
    assert request_priority_warnings(deployment, None, priority_seeds) == []


def test_an_independent_backends_version_key_is_not_read_as_an_engine_release():
    """An independent backend's version key names its own image, not vLLM's
    release: it is never from before the flag, and the flag the deployment
    passes is read as passed."""
    families = {"vendor-vllm": "vLLM"}
    model = _managed(
        "vendor-vllm",
        backend_version="0.1.0",
        backend_parameters=_turned_on("vLLM"),
    )

    assert request_priority_problems(model, families) == []
    assert request_priority_target(model, families) == "vllm"


@pytest.mark.parametrize(
    "parameters",
    [
        # A boolean scheduling flag takes no value, so a placeholder written
        # after one is really a bare token that can expand to a later,
        # overriding flag: an explicit ``priority`` before it is not the last
        # word.
        ["--scheduling-policy", "priority", "--enable-prefix-caching", "{{flags}}"],
        ["--scheduling-policy", "priority", "--trust-remote-code", "{{flags}}"],
        # Without an explicit policy, the same placeholder leaves the policy
        # unknown rather than assuming GPUStack's injection stands.
        ["--trust-remote-code", "{{policy_flags}}"],
    ],
)
def test_a_boolean_flag_does_not_swallow_a_following_placeholder(parameters):
    """Engine boolean flags consume no value, so the placeholder after one is
    bare and can render to a scheduling flag that argparse wins with. AUTO
    carries no priority in, whether a concrete policy precedes it or not."""
    model = _managed("vLLM", backend_parameters=parameters)
    assert request_priority_target(model) is None


def test_a_scalar_placeholder_after_a_boolean_flag_stays_safe():
    """The counter-case: a placeholder that only ever renders to a scalar --
    an address -- cannot introduce a flag even after a boolean option, so it
    must not suppress the read policy."""
    model = _managed(
        "vLLM",
        backend_parameters=[
            "--scheduling-policy",
            "priority",
            "--enable-prefix-caching",
            "--host",
            "{{worker_ip}}",
        ],
    )
    assert request_priority_target(model) == "vllm"


def test_a_placeholder_in_a_single_string_parameter_is_unknown():
    """``backend_parameters`` is a token stream, and a single pasted element
    carries more than one token -- as the worker's ``_flatten_backend_param``
    recovers them before the engine sees anything. A reader of the elements
    alone misses the placeholder in ``--scheduling-policy {{model_name}}``,
    and a model named ``fcfs`` renders to the policy that turns priority
    scheduling off while AUTO names the target."""
    one = _managed("vLLM", backend_parameters=["--scheduling-policy {{model_name}}"])
    two = _managed("vLLM", backend_parameters=["--scheduling-policy", "{{model_name}}"])

    assert request_priority_target(one) is None
    assert request_priority_target(two) is None

    # Written out, the single element is read as the words it is.
    passed = _managed("vLLM", backend_parameters=["--scheduling-policy priority"])
    assert request_priority_target(passed) == "vllm"


def test_a_policy_hidden_in_a_backend_parameter_template_is_not_assumed():
    """The worker renders backend parameters as it renders the run command.
    A placeholder standing where the policy would be read is not a value:
    under AUTO no priority goes in, and the warning says where to put one."""
    hidden = _managed("vLLM", backend_parameters=["--scheduling-policy", "{{policy}}"])

    assert request_priority_target(hidden) is None
    (warning,) = request_priority_warnings(hidden)
    assert "template placeholder" in warning
    assert "--scheduling-policy priority" in warning

    # A parameter written out is read as written.
    passed = _managed("vLLM", backend_parameters=_turned_on("vLLM"))
    assert request_priority_target(passed) == "vllm"


@pytest.mark.parametrize(
    "run_command, expected",
    [
        # An address is not a policy: the placeholder names nothing about
        # scheduling, and the flag beside it is read as written.
        (
            "python -m sglang.launch_server --host {{worker_ip}} "
            "--enable-priority-scheduling",
            "sglang",
        ),
        # A bare placeholder may expand to flags, among them the one that
        # inverts the direction; the flag beside it does not settle that.
        (
            "python -m sglang.launch_server {{extra_flags}} "
            "--enable-priority-scheduling",
            None,
        ),
        (
            "python -m sglang.launch_server --host {{worker_ip}}",
            "sglang",
        ),
    ],
)
def test_only_a_placeholder_that_could_name_a_policy_is_unknown(run_command, expected):
    model = _managed("SGLang", run_command=run_command)

    assert request_priority_target(model) == expected


@pytest.mark.parametrize("pd", [False, True], ids=["ordinary", "pd"])
@pytest.mark.parametrize(
    "backend,parameters",
    [
        ("SGLang", ['--chat-template="it\'s"']),
        ("vLLM", ['--chat-template="it\'s"']),
        ("SGLang", ['--chat-template="some --schedule-low-priority-values-first"']),
        ("SGLang", ['--chat-template="some --enable-priority-scheduling=false"']),
        ("vLLM", ['--chat-template="some --scheduling-policy=fcfs"']),
        ("SGLang", ["--chat-template", "it's"]),
        ("vLLM", ["--chat-template", "it's"]),
    ],
)
def test_request_priority_respects_quoted_engine_values(pd, backend, parameters):
    roles = None
    if pd:
        roles = [
            RoleSpec(name=name, backend_parameters=parameters)
            for name in ("prefill", "decode")
        ]
    model = _managed(backend, roles=roles, backend_parameters=[] if pd else parameters)

    assert request_priority_problems(model) == []
    assert request_priority_target(model) == backend.lower()
    assert request_priority_warnings(model) == []


@pytest.mark.parametrize(
    "backend,command,parameters,target",
    [
        (
            "SGLang",
            "--schedule-low-priority-values-first",
            ['--chat-template="some --schedule-low-priority-values-first=false"'],
            "vllm",
        ),
        (
            "vLLM",
            "--scheduling-policy=fcfs",
            [
                '--scheduling-policy priority --chat-template="some --scheduling-policy=fcfs"'
            ],
            "vllm",
        ),
        (
            "SGLang",
            "--enable-priority-scheduling=false",
            [
                "--enable-priority-scheduling",
                '--chat-template="some --enable-priority-scheduling=false"',
            ],
            "sglang",
        ),
    ],
)
def test_request_priority_respects_quoted_values_after_real_flags(
    backend, command, parameters, target
):
    model = _managed(backend, run_command=command, backend_parameters=parameters)
    assert request_priority_target(model) == target
    assert not request_priority_warnings(model)


def test_a_pd_deployment_reads_the_seeds_of_each_of_its_engines():
    """A PD plan resolves each role with its backend version's defaults
    before the role's own parameters, and the worker starts the role with
    the plan's words. Given the same seeds, the gateway reads the same:
    `default_backend_param=['--scheduling-policy', 'fcfs']` on the vLLM
    backend leaves both prefill and decode on FCFS, so AUTO carries no
    priority in, where the roles' own words alone would have said nothing."""
    model = _model(
        "vLLM",
        backend_parameters=[],
        request_priority_mode=AUTO,
        roles=[
            RoleSpec(name="prefill"),
            RoleSpec(name="decode"),
            RoleSpec(name="router", backend="vllm-router"),
        ],
    )
    seeds = {
        ("vLLM", model.backend_version): BackendSeed(
            parameters=["--scheduling-policy", "fcfs"]
        )
    }

    assert request_priority_target(model, None, seeds) is None
    warnings = request_priority_warnings(model, None, seeds)
    assert [w.split(" is ")[0] for w in warnings] == ["Role prefill", "Role decode"]

    # The roles' own flag comes after the version's and wins.
    own = _model(
        "vLLM",
        backend_parameters=[],
        request_priority_mode=AUTO,
        roles=[
            RoleSpec(name="prefill", backend_parameters=_turned_on("vLLM")),
            RoleSpec(name="decode", backend_parameters=_turned_on("vLLM")),
        ],
    )
    assert request_priority_target(own, None, seeds) == "vllm"


def test_an_entrypoint_scheduling_flag_is_read_before_the_command():
    """The worker prepends the container entrypoint to the arguments
    (``_get_configured_entrypoint``), so a scheduling flag written there sets
    the engine's reading even when the run command and parameters say nothing.
    Missing it would read the default direction and reverse the callers."""
    inverted = [
        "python",
        "-m",
        "sglang.launch_server",
        "--enable-priority-scheduling",
        "--schedule-low-priority-values-first",
    ]
    seeds = {("SGLang", "0.11.0"): BackendSeed(entrypoint=list(inverted))}
    model = _managed("SGLang", backend_parameters=[])

    # The entrypoint inverts the direction: the low-value-first target.
    assert request_priority_target(model, None, seeds) == "vllm"

    # Without it, nothing inverts and the default target stands.
    assert request_priority_target(model, None, {}) == "sglang"


def test_a_pd_role_suppressing_the_versions_direction_flag_reaches_higher_first():
    """The PD plan drops a backend default the role suppresses rather than
    stacking it, and the worker starts the role on the plan's words. So a
    SGLang whose backend defaults to `--schedule-low-priority-values-first`,
    with both engine roles suppressing just that flag, runs higher-value-first
    and gets the `sglang` target -- not the negated `vllm` one the naive
    prepend would have read off the leftover default."""
    on = ["--enable-priority-scheduling", "--schedule-low-priority-values-first"]
    suppress = RoleDefaultSuppressions(
        backend_parameters=["--schedule-low-priority-values-first"]
    )
    seeds = {("SGLang", None): BackendSeed(parameters=list(on))}

    def model(roles):
        return Model(
            id=7,
            name="llama",
            source="local_path",
            local_path="/models/llama",
            backend="SGLang",
            backend_parameters=[],
            request_priority_mode=AUTO,
            replicas=1,
            cluster_id=3,
            roles=roles,
        )

    suppressed = model(
        [
            RoleSpec(name="prefill", default_suppressions=suppress),
            RoleSpec(name="decode", default_suppressions=suppress),
        ]
    )
    assert request_priority_target(suppressed, None, seeds) == "sglang"

    # Without the suppression the default stands, and the direction flips.
    kept = model([RoleSpec(name="prefill"), RoleSpec(name="decode")])
    assert request_priority_target(kept, None, seeds) == "vllm"


def test_a_templated_option_name_is_not_read_as_a_known_flag():
    """``--{{POLICY_FLAG}} fcfs`` renders to a real flag only on the worker,
    where ``POLICY_FLAG`` is substituted: the option name is unknown here, so
    it could be a scheduling flag and the policy it sets is not knowable. AUTO
    carries no priority in rather than assume the command turned it on."""
    model = _managed(
        "vLLM",
        backend_parameters=[],
        run_command="vllm serve /models/foo --{{POLICY_FLAG}} fcfs",
    )

    assert request_priority_target(model) is None
    (warning,) = request_priority_warnings(model)
    assert "template placeholder" in warning


def test_a_trailing_placeholder_cannot_be_assumed_away_from_a_read_flag():
    """``--scheduling-policy priority {{flags}}`` reads as turned on, but the
    trailing bare placeholder can expand to a later ``--scheduling-policy
    fcfs`` that argparse wins with -- the parameters are assembled last, so a
    placeholder among them always threatens a turned-on read. AUTO names no
    target; a placeholder that cannot be a scheduling flag (an address) does
    not."""
    risky = _managed(
        "vLLM",
        backend_parameters=["--scheduling-policy", "priority", "{{flags}}"],
    )
    assert request_priority_target(risky) is None

    safe = _managed(
        "vLLM",
        run_command="vllm serve {{model_path}} --scheduling-policy priority",
        backend_parameters=["--host", "{{worker_ip}}"],
    )
    assert request_priority_target(safe) == "vllm"


# --- modelMapping ---------------------------------------------------------


def test_the_deployment_mapping_is_identity_plus_a_base_backstop():
    # ai-proxy picks the entry by the cluster the request was delivered to, so
    # the names the gateway already wrote for the selected candidate have to
    # survive untouched, and anything else has to become a name this
    # deployment serves.
    mapping = ai_proxy_deployment_model_mapping(
        "qwen3", ["qwen3", "qwen3:adapter-a", "qwen3:adapter-b"]
    )

    assert mapping == {
        "qwen3": "qwen3",
        "qwen3:adapter-a": "qwen3:adapter-a",
        "qwen3:adapter-b": "qwen3:adapter-b",
        "*": "qwen3",
    }


def test_the_deployment_entry_carries_the_mapping_and_no_sentinel():
    entry = ai_proxy_model_provider_config(
        "gpustack-model-7",
        base_model_name="qwen3",
        served_names=["qwen3", "qwen3:adapter-a"],
    )

    assert entry["modelMapping"] == {
        "qwen3": "qwen3",
        "qwen3:adapter-a": "qwen3:adapter-a",
        "*": "qwen3",
    }
    # A self-hosted deployment serves its base name whatever the caller asked
    # for, so there is nothing to deny.
    assert "modelDenySentinel" not in entry


def test_an_entry_without_names_carries_no_mapping():
    # Omitted rather than an empty map: an entry written before the
    # deployment's names were read must not claim a mapping it does not have.
    assert "modelMapping" not in ai_proxy_model_provider_config("gpustack-model-7")


def test_the_group_renders_its_served_names():
    providers, _rules = model_ai_proxy_plugin_spec(
        groups=[
            ModelAIProxyGroup(
                model_id=9,
                service_names={"model-9-1.static"},
                base_model_name="qwen3",
                served_names={"qwen3", "qwen3:adapter-a"},
            )
        ]
    )

    assert providers[0]["modelMapping"] == {
        "qwen3": "qwen3",
        "qwen3:adapter-a": "qwen3:adapter-a",
        "*": "qwen3",
    }


def test_the_provider_mapping_denies_everything_undeclared():
    sentinel = ai_proxy_model_deny_sentinel(7)
    mapping = ai_proxy_provider_model_mapping(["gpt-4o", "gpt-4o-mini"], sentinel)

    assert mapping == {
        "gpt-4o": "gpt-4o",
        "gpt-4o-mini": "gpt-4o-mini",
        "*": sentinel,
    }


def test_the_sentinel_is_per_provider():
    # One shared value would let a single provider that declares a model by
    # that name cost every other provider its entry, because the entries are
    # rendered in one pass.
    assert ai_proxy_model_deny_sentinel(7) != ai_proxy_model_deny_sentinel(8)
    # Implausible as a real model id either way: a client that guessed it
    # would be denied by name rather than by the mapping.
    assert ai_proxy_model_deny_sentinel(7) == "__gpustack_model_not_found_7__"


def test_a_provider_without_declared_models_denies_everything():
    # No route can target such a provider (a provider target's name must be
    # declared), so refusing every name is the closed answer, not a gap.
    sentinel = ai_proxy_model_deny_sentinel(7)
    assert ai_proxy_provider_model_mapping([], sentinel) == {"*": sentinel}


@pytest.mark.parametrize(
    "declared",
    [
        [ai_proxy_model_deny_sentinel(7)],
        ["gpt-4o", ai_proxy_model_deny_sentinel(7)],
    ],
)
def test_a_declared_model_that_resolves_to_the_sentinel_is_refused(declared):
    # Exact entries beat the wildcard, so such a model would map to itself and
    # the plugin would then deny it: a false 404 for a model the provider
    # declares. Refused at write time instead.
    with pytest.raises(ValueError):
        ai_proxy_provider_model_mapping(declared, ai_proxy_model_deny_sentinel(7))


def test_another_providers_sentinel_is_an_ordinary_name():
    # The collision check is scoped to the provider's own sentinel, so the
    # value that gates provider 8 is a plain declared name for provider 7.
    mapping = ai_proxy_provider_model_mapping(
        [ai_proxy_model_deny_sentinel(8)], ai_proxy_model_deny_sentinel(7)
    )

    assert mapping[ai_proxy_model_deny_sentinel(8)] == ai_proxy_model_deny_sentinel(8)


@pytest.mark.parametrize("name", ["qwen*", "~qwen", "~qwen.*", "a$b*", "x*${y}"])
def test_a_name_the_plugin_could_not_read_as_a_key_is_still_expressed(name):
    # Dropping such a name would hand a model the administrator declared to
    # the backstop -- a local 404 for a model that exists. The anchored regex
    # form matches that name and nothing else, and maps it to itself.
    for mapping, backstop in (
        (ai_proxy_deployment_model_mapping("qwen3", ["qwen3", name]), "qwen3"),
        (
            ai_proxy_provider_model_mapping(
                ["gpt-4o", name], ai_proxy_model_deny_sentinel(7)
            ),
            ai_proxy_model_deny_sentinel(7),
        ),
    ):
        assert mapping["*"] == backstop
        resolved = _ai_proxy_resolved_names(mapping)
        # Every rendered entry resolves a request for the name it declares to
        # that same name -- no key is a prefix rule, and every regex key is
        # anchored with a literal replacement.
        assert name in resolved.values()
        assert all(not key.endswith("*") for key in resolved)


def test_a_name_that_is_the_wildcard_itself_is_skipped():
    # ``*`` is the backstop slot: the plugin's exact lookup answers it before
    # any rule is consulted, so no key can express it. Skipped with a warning
    # rather than failing the entry -- the rest of the mapping still gates.
    for mapping in (
        ai_proxy_deployment_model_mapping("qwen3", ["qwen3", "*"]),
        ai_proxy_provider_model_mapping(
            ["gpt-4o", "*"], ai_proxy_model_deny_sentinel(7)
        ),
    ):
        assert "*" not in _ai_proxy_resolved_names(mapping)
        assert "gpt-4o" in mapping.values() or "qwen3" in mapping.values()


@pytest.mark.parametrize(
    "mapping",
    [
        # A prefix rule maps a whole family of names onto one value.
        {"qwen*": "qwen*", "*": "sentinel"},
        # An unanchored regex matches names other than the one it declares.
        {"~qwen": "qwen", "*": "sentinel"},
        # A replacement the plugin expands as a template can resolve to a
        # name the entry never declared.
        {"~^qwen$": "qwen$1", "*": "sentinel"},
    ],
)
def test_an_entry_shape_that_could_manufacture_a_name_is_refused(mapping):
    # The generators never produce these; the check is what keeps a later
    # change from shipping one that resolves a request to the deny sentinel.
    with pytest.raises(ValueError):
        _ai_proxy_resolved_names(mapping)


def test_additive_diff_preserves_existing_services_across_switch_and_scale_down():
    """Pre-route additive writes union existing owned service names onto the
    expected rule so a .static <-> .dns switch or scale-down never strips
    credentials while routes still target the old service."""
    live = _spec(
        providers=[
            ai_proxy_model_provider_config("gpustack-model-5", ["token"]),
            ai_proxy_model_provider_config("gpustack-model-9", ["other"]),
        ],
        match_rules=[
            _service_rule("gpustack-model-5", ["model-5-1.static", "model-5-2.static"]),
            _service_rule("gpustack-model-9", ["model-9-1.static"]),
        ],
    )
    providers, rules = model_ai_proxy_plugin_spec(
        [
            ModelAIProxyGroup(
                model_id=5,
                api_tokens=["token"],
                service_names={"model-5-1.dns"},
            )
        ]
    )

    additive = ai_proxy_diff_spec(
        live.model_copy(deep=True),
        expected_providers=providers,
        expected_match_rules=rules,
        owned_provider_ids={"gpustack-model-5"},
        preserve_existing_services=True,
    )

    # Caller's expected rules must not be mutated by the union.
    assert rules[0].service == ["model-5-1.dns"]
    assert _rule_keys(additive) == [
        (
            "gpustack-model-5",
            (),
            ("model-5-1.dns", "model-5-1.static", "model-5-2.static"),
        ),
        ("gpustack-model-9", (), ("model-9-1.static",)),
    ]

    exact = ai_proxy_diff_spec(
        additive.model_copy(deep=True),
        expected_providers=providers,
        expected_match_rules=rules,
        owned_provider_ids={"gpustack-model-5"},
        preserve_existing_services=False,
    )
    assert _rule_keys(exact) == [
        ("gpustack-model-5", (), ("model-5-1.dns",)),
        ("gpustack-model-9", (), ("model-9-1.static",)),
    ]


def test_additive_diff_retains_owned_rule_when_expected_is_empty():
    """An additive pre-route pass with no expected rules keeps the deployment's
    existing rule and provider entry until the post-route exact pass prunes them."""
    live = _spec(
        providers=[ai_proxy_model_provider_config("gpustack-model-5", ["token"])],
        match_rules=[_service_rule("gpustack-model-5", ["model-5-1.static"])],
    )

    additive = ai_proxy_diff_spec(
        live.model_copy(deep=True),
        expected_providers=[],
        expected_match_rules=[],
        owned_provider_ids={"gpustack-model-5"},
        preserve_existing_services=True,
    )
    assert _provider_ids(additive) == ["gpustack-model-5"]
    assert _rule_keys(additive) == [("gpustack-model-5", (), ("model-5-1.static",))]

    exact = ai_proxy_diff_spec(
        additive.model_copy(deep=True),
        expected_providers=[],
        expected_match_rules=[],
        owned_provider_ids={"gpustack-model-5"},
        preserve_existing_services=False,
    )
    assert _provider_ids(exact) == []
    assert _rule_keys(exact) == []
