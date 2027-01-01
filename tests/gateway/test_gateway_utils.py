from gpustack.gateway import generic_proxy_router_spec_diff, supported_openai_routes
import asyncio
import copy
import re
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest
from kubernetes_asyncio import client as k8s_client
from kubernetes_asyncio.client import ApiException

from gpustack import envs, gateway
from gpustack.gateway import utils as gateway_utils
from gpustack.gateway.labels_annotations import managed_labels
from gpustack.gateway.utils import (
    RoutePrefix,
    ai_proxy_model_deny_sentinel,
    async_video_regexes,
    cleanup_generic_proxy_router,
    cleanup_generic_proxy_router_spec_diff,
    cleanup_model_mapper,
    diff_proxies,
    diff_registries,
    ensure_fallback_filter,
    ensure_model_ingress,
    gateway_tls_annotations,
    generate_model_ingress,
    generic_proxy_router_diff_spec,
    get_expected_match_list,
    higress_metadata_equal,
    ingress_rule_for_model,
    is_video_route,
    mirror_from_anchor_ingress,
    model_instance_registry,
    model_instances_registry_list,
    provider_proxy,
    provider_proxy_plugin_spec,
    provider_registry,
    route_alias_enabled,
    route_rule_ingress_names,
    video_category,
)
from gpustack.schemas.config import GatewayModeEnum
from gpustack.schemas.models import ModelInstance
from gpustack.schemas.model_routes import ModelRoute
from gpustack.server.controllers import provider_destinations
from gpustack.gateway.client.extensions_higress_io_v1_api import (
    WasmPluginMatchRule,
    WasmPluginSpec,
)
from gpustack.schemas.model_provider import (
    ClaudeConfig,
    ModelProvider,
    ModelProviderTypeEnum,
    OpenAIConfig,
    OllamaConfig,
    ProviderModel,
)
from gpustack.gateway.client.networking_higress_io_v1_api import (
    McpBridge,
    McpBridgeProxy,
    McpBridgeRegistry,
    McpBridgeSpec,
)
from gpustack.routes.plugins.lb.gateway import REDIS_REGISTRY_NAME
from gpustack.server.bus import EventType


def test_flattened_prefixes():
    assert RoutePrefix(
        ["/chat/completions", "/completions", "/responses"],
        support_legacy=True,
    ).flattened_prefixes() == [
        "/v1/chat/completions",
        "/v1/completions",
        "/v1/responses",
        "/v1-openai/chat/completions",
        "/v1-openai/completions",
        "/v1-openai/responses",
    ]
    assert RoutePrefix(
        ["/chat/completions", "/completions", "/responses"]
    ).flattened_prefixes() == [
        "/v1/chat/completions",
        "/v1/completions",
        "/v1/responses",
    ]
    assert RoutePrefix(
        ["/tokenize", "/detokenize"],
        strip_version=True,
    ).flattened_prefixes() == [
        "/v1/tokenize",
        "/v1/detokenize",
        "/tokenize",
        "/detokenize",
    ]


def test_regex_prefixes():
    assert RoutePrefix(
        ["/chat/completions", "/completions", "/responses"],
        support_legacy=True,
    ).regex_prefixes() == [
        r"/(v1)(-openai)?(/chat/completions.*)",
        r"/(v1)(-openai)?(/completions.*)",
        r"/(v1)(-openai)?(/responses.*)",
    ]
    assert RoutePrefix(["/chat/completions", "/completions"]).regex_prefixes() == [
        r"/(v1)()(/chat/completions.*)",
        r"/(v1)()(/completions.*)",
    ]
    assert RoutePrefix(
        ["/tokenize", "/detokenize"],
        strip_version=True,
    ).regex_prefixes() == [
        r"/()(?:v1)?(/)?(tokenize.*)",
        r"/()(?:v1)?(/)?(detokenize.*)",
    ]


def test_regex_prefixes_without_strip_version_stay_versioned():
    assert RoutePrefix(["/tokenize"]).regex_prefixes() == [
        r"/(v1)()(/tokenize.*)",
    ]


def test_supported_openai_routes_include_both_tokenize_spellings():
    assert {
        "/v1/tokenize",
        "/v1/detokenize",
        "/tokenize",
        "/detokenize",
    } <= set(supported_openai_routes)


def test_v2_prefixes():
    rerank = RoutePrefix(
        ["/rerank"],
        support_legacy=False,
        additional_versions=["/v2"],
    )
    assert rerank.regex_prefixes() == [
        r"/(v1)()(/rerank.*)",
        r"/(v2)()(/rerank.*)",
    ]
    assert rerank.flattened_prefixes() == [
        "/v1/rerank",
        "/v2/rerank",
    ]


def regex_rewrite(pattern: str, path: str) -> str:
    # Envoy regex_rewrite is a global replace of every match with the
    # shared substitution /$1$3.
    return re.sub(pattern, r"/\1\3", path)


@pytest.mark.parametrize(
    "route_prefix,path,expected",
    [
        (
            RoutePrefix(["/rerank"], additional_versions=["/v2"]),
            "/v1/rerank",
            "/v1/rerank",
        ),
        (
            RoutePrefix(["/rerank"], additional_versions=["/v2"]),
            "/v2/rerank",
            "/v2/rerank",
        ),
        # Paths the wasm capability plugins rewrite must reach the upstream
        # with every character intact.
        (
            RoutePrefix(["/rerank"], additional_versions=["/v2"]),
            "/compatible-api/v1/reranks",
            "/compatible-api/v1/reranks",
        ),
        (
            RoutePrefix(["/chat/completions"], support_legacy=True),
            "/compatible-mode/v1/chat/completions",
            "/compatible-mode/v1/chat/completions",
        ),
        # The legacy -openai version prefix is normalized away.
        (
            RoutePrefix(["/chat/completions"], support_legacy=True),
            "/v1-openai/chat/completions",
            "/v1/chat/completions",
        ),
        (
            RoutePrefix(["/tokenize"], strip_version=True),
            "/v1/tokenize",
            "/tokenize",
        ),
        (
            RoutePrefix(["/tokenize"], strip_version=True),
            "/tokenize",
            "/tokenize",
        ),
    ],
)
def test_regex_rewrite_is_lossless(route_prefix, path, expected):
    # Higress appends a group-external .* when converting the ingress path
    # to an Envoy regex, so the rewrite must be lossless in both forms.
    for pattern in route_prefix.regex_prefixes():
        assert regex_rewrite(pattern, path) == expected
        assert regex_rewrite(pattern + ".*", path) == expected


def test_regex_rewrite_ignores_capability_native_paths():
    rerank = RoutePrefix(["/rerank"], additional_versions=["/v2"])
    native = "/api/v1/services/rerank/text-rerank/text-rerank"
    for pattern in rerank.regex_prefixes():
        assert re.search(pattern, native) is None


@pytest.mark.parametrize(
    "path,expected",
    [
        ("/v1/tokenize", "/tokenize"),
        ("/tokenize", "/tokenize"),
        ("/v1/detokenize", "/detokenize"),
        ("/detokenize", "/detokenize"),
    ],
)
def test_model_ingress_rewrites_tokenize_to_the_worker_root(path, expected):
    ingress = generate_model_ingress(
        ingress_name="ai-route-route-42.internal",
        namespace="default",
        route_name="my-route",
        destinations="100% svc.default.svc.cluster.local:80",
    )
    patterns = [item.path for item in ingress.spec.rules[0].http.paths]

    assert r"/()(?:v1)?(/)?(tokenize.*)" in patterns
    assert r"/()(?:v1)?(/)?(detokenize.*)" in patterns
    assert any(regex_rewrite(pattern, path) == expected for pattern in patterns)


def test_provider_registry_static_ip():
    provider = ModelProvider(
        id=1,
        name="provider-1",
        config=OpenAIConfig(
            type=ModelProviderTypeEnum.OPENAI, openaiCustomUrl="http://1.2.3.4/v1"
        ),
        proxy_url="http://proxy.example.com:8080",
    )
    reg = provider_registry(provider)
    assert isinstance(reg, McpBridgeRegistry)
    assert reg.domain == "1.2.3.4:80"
    assert reg.port == 80
    assert reg.protocol == "http"
    assert reg.type == "static"
    assert reg.name == "provider-1"
    assert reg.proxyName is not None
    assert reg.proxyName == "provider-1-proxy"


def test_provider_registry_dns():
    provider = ModelProvider(
        id=2,
        name="provider-2",
        config=OpenAIConfig(
            type=ModelProviderTypeEnum.OPENAI,
            openaiCustomUrl="https://provider.example.com:8443/v1",
        ),
    )
    reg = provider_registry(provider)
    assert reg.domain == "provider.example.com"
    assert reg.port == 8443
    assert reg.protocol == "https"
    assert reg.type == "dns"
    assert reg.name == "provider-2"
    assert reg.proxyName is None


@pytest.mark.parametrize(
    "url",
    [
        # Parses, but the port is outside 0-65535: reading it raises.
        "http://1.2.3.4:99999/v1",
        # Parses as a path with no host: the registry would have no domain.
        "192.168.50.14/v1",
    ],
)
def test_provider_registry_skips_unusable_endpoint(caplog, url):
    provider = ModelProvider(
        id=9,
        name="provider-bad-endpoint",
        config=OpenAIConfig(type=ModelProviderTypeEnum.OPENAI, openaiCustomUrl=url),
    )

    with caplog.at_level("WARNING"):
        reg = provider_registry(provider)

    assert reg is None
    assert "provider-bad-endpoint" in caplog.text
    # The warning is logged on every reconcile pass, so it must not echo the
    # stored URL back.
    assert url not in caplog.text


def test_provider_proxy_skips_unusable_endpoint(caplog):
    provider = ModelProvider(
        id=10,
        name="provider-bad-proxy",
        config=OpenAIConfig(type=ModelProviderTypeEnum.OPENAI),
        proxy_url="http://proxy.example.com:99999",
    )

    with caplog.at_level("WARNING"):
        proxy = provider_proxy(provider)

    assert proxy is None
    assert "provider-bad-proxy" in caplog.text
    assert "go direct" in caplog.text


def test_provider_proxy_brackets_ipv6_address():
    provider = ModelProvider(
        id=21,
        name="provider-ipv6-proxy",
        config=OpenAIConfig(type=ModelProviderTypeEnum.OPENAI),
        proxy_url="socks5h://[2001:db8::1]:1080",
    )

    proxy = provider_proxy(provider)

    assert proxy is not None
    assert proxy.serverAddress == "[2001:db8::1]"
    assert proxy.serverPort == 1080
    assert proxy.type == "SOCKS5"


def test_provider_proxy_accepts_credentials():
    # httpx honours userinfo on an outbound proxy; the gateway entry renders
    # only the host, so the proxy URL may keep its credentials.
    provider = ModelProvider(
        id=22,
        name="provider-auth-proxy",
        config=OpenAIConfig(
            type=ModelProviderTypeEnum.OPENAI,
            openaiCustomUrl="https://provider.example.com/v1",
        ),
        proxy_url="http://user:pass@proxy.example.com:8080",
    )

    proxy = provider_proxy(provider)

    assert proxy is not None
    assert proxy.serverAddress == "proxy.example.com"
    assert proxy.serverPort == 8080
    assert provider_registry(provider).proxyName == "provider-22-proxy"


def test_unusable_provider_does_not_drop_the_pass(caplog):
    # One provider the pass cannot render must not abort the pass: the good
    # provider's config and match rule still come out.
    good = ModelProvider(
        id=23,
        name="provider-good",
        api_tokens=["sk-test"],
        config=OpenAIConfig(
            type=ModelProviderTypeEnum.OPENAI,
            openaiCustomUrl="https://good.example.com/v1",
        ),
        models=[ProviderModel(name="gpt-4o", category="llm")],
    )
    bad = ModelProvider(
        id=24,
        name="provider-bad",
        api_tokens=["sk-test"],
        config=OpenAIConfig(
            type=ModelProviderTypeEnum.OPENAI,
            openaiCustomUrl="http://1.2.3.4:99999/v1",
        ),
        models=[ProviderModel(name="gpt-4o", category="llm")],
    )

    with caplog.at_level("WARNING"):
        configs, rules = provider_proxy_plugin_spec(good, bad)

    assert [c["id"] for c in configs] == ["provider-23"]
    assert len(rules) == 1
    assert "provider-bad" in caplog.text


def test_provider_proxy_socks5():
    # socks5 is a working outbound proxy scheme: provider_proxy must keep
    # rendering it as SOCKS5 instead of skipping the provider's proxy, and the
    # registry must name that proxy.
    provider = ModelProvider(
        id=11,
        name="provider-socks5-proxy",
        config=OpenAIConfig(
            type=ModelProviderTypeEnum.OPENAI,
            openaiCustomUrl="https://provider.example.com/v1",
        ),
        proxy_url="socks5://127.0.0.1:1080",
    )

    proxy = provider_proxy(provider)

    assert proxy is not None
    assert proxy.serverAddress == "127.0.0.1"
    assert proxy.serverPort == 1080
    assert proxy.type == "SOCKS5"
    assert provider_registry(provider).proxyName == "provider-11-proxy"


@pytest.mark.parametrize(
    "proxy_url,expected_type",
    [
        # Higress parses http/https/socks4/socks5 only, so socks5h must render
        # as SOCKS5 rather than as a type it would treat as unknown.
        pytest.param("socks5h://proxy.example.com", "SOCKS5", id="socks5h"),
        pytest.param("socks5://proxy.example.com", "SOCKS5", id="socks5"),
    ],
)
def test_provider_proxy_portless_socks_defaults_to_1080(proxy_url, expected_type):
    provider = ModelProvider(
        id=14,
        name="provider-portless-socks",
        config=OpenAIConfig(type=ModelProviderTypeEnum.OPENAI),
        proxy_url=proxy_url,
    )

    proxy = provider_proxy(provider)

    assert proxy is not None
    assert proxy.serverAddress == "proxy.example.com"
    assert proxy.serverPort == 1080
    assert proxy.type == expected_type


def test_provider_registry_does_not_duplicate_proxy_warning(caplog):
    # cleanup_mcpbridge_registry renders the registry and the proxy in the same
    # pass; the registry must not add a second warning of its own.
    provider = ModelProvider(
        id=15,
        name="provider-bad-proxy",
        config=OpenAIConfig(
            type=ModelProviderTypeEnum.OPENAI,
            openaiCustomUrl="https://provider.example.com/v1",
        ),
        proxy_url="http://proxy.example.com:99999",
    )

    with caplog.at_level("WARNING"):
        provider_registry(provider)
    assert "Skipping proxy" not in caplog.text

    with caplog.at_level("WARNING"):
        provider_proxy(provider)
    assert caplog.text.count("Skipping proxy") == 1


def test_provider_proxy_treats_empty_url_as_unset(caplog):
    # The write path stores "no proxy" as an empty string for some clients; it
    # must not warn on every reconcile pass.
    provider = ModelProvider(
        id=16,
        name="provider-empty-proxy",
        config=OpenAIConfig(type=ModelProviderTypeEnum.OPENAI),
        proxy_url="",
    )

    with caplog.at_level("WARNING"):
        assert provider_proxy(provider) is None

    assert caplog.text == ""


def test_provider_registry_skips_legacy_credentials_endpoint(caplog):
    # A row persisted before the write path rejected credentials has userinfo
    # in its URL. It cannot be rendered into a registry domain, so it is
    # skipped, and the warning must not echo the credentials.
    provider = ModelProvider(
        id=17,
        name="provider-legacy-credentials",
        config=OpenAIConfig(
            type=ModelProviderTypeEnum.OPENAI,
            openaiCustomUrl="http://user:pass@1.2.3.4/v1",
        ),
    )

    with caplog.at_level("WARNING"):
        assert provider_registry(provider) is None

    assert "must not embed credentials" in caplog.text
    assert "user:pass" not in caplog.text


def test_provider_registry_skips_malformed_ipv6_endpoint(caplog):
    # get_base_url() parses the endpoint itself, so this raises before
    # parse_provider_url() sees it; it must skip the provider, not the pass.
    provider = ModelProvider(
        id=18,
        name="provider-malformed",
        config=OpenAIConfig(
            type=ModelProviderTypeEnum.OPENAI,
            openaiCustomUrl="http://[::1/v1",
        ),
    )

    with caplog.at_level("WARNING"):
        assert provider_registry(provider) is None

    assert "provider-malformed" in caplog.text


def test_provider_registry_trailing_colon_ip():
    # netloc would render "1.2.3.4::80"; the authority is built from the parsed
    # host and the default port instead.
    provider = ModelProvider(
        id=19,
        name="provider-trailing-colon",
        config=OpenAIConfig(
            type=ModelProviderTypeEnum.OPENAI,
            openaiCustomUrl="http://1.2.3.4:/v1",
        ),
    )

    reg = provider_registry(provider)

    assert reg is not None
    assert reg.domain == "1.2.3.4:80"


def test_provider_registry_brackets_ipv6_domain():
    provider = ModelProvider(
        id=20,
        name="provider-ipv6",
        config=OpenAIConfig(
            type=ModelProviderTypeEnum.OPENAI,
            openaiCustomUrl="http://[::1]:8080/v1",
        ),
    )

    reg = provider_registry(provider)

    assert reg is not None
    assert reg.type == "static"
    assert reg.domain == "[::1]:8080"


def test_provider_registry_omits_unrenderable_proxy_name(caplog):
    # A proxy_url this pass refuses to render stays unrendered, so the registry
    # must not name a proxy that nobody creates.
    provider = ModelProvider(
        id=12,
        name="provider-bad-proxy",
        config=OpenAIConfig(
            type=ModelProviderTypeEnum.OPENAI,
            openaiCustomUrl="https://provider.example.com/v1",
        ),
        proxy_url="http://proxy.example.com:99999",
    )

    with caplog.at_level("WARNING"):
        reg = provider_registry(provider)

    assert reg is not None
    assert reg.proxyName is None


@pytest.mark.asyncio
async def test_provider_destinations_drops_unrenderable_endpoint():
    # A provider-backed route must be skipped, not crash the ingress builder by
    # packing a None registry into the destination tuple.
    provider = ModelProvider(
        id=13,
        name="provider-bad-endpoint",
        config=OpenAIConfig(
            type=ModelProviderTypeEnum.OPENAI,
            openaiCustomUrl="http://1.2.3.4:99999/v1",
        ),
    )

    with patch.object(ModelProvider, "one_by_id", AsyncMock(return_value=provider)):
        destinations = await provider_destinations(None, provider.id, "gpt-4o")

    assert destinations == []


def test_ollama_registry():
    provider = ModelProvider(
        id=3,
        name="provider-3",
        config=OllamaConfig(
            type=ModelProviderTypeEnum.OLLAMA,
            ollamaServerHost="localhost",
            ollamaServerPort=8080,
        ),
    )
    reg = provider_registry(provider)
    assert reg.domain == "localhost"
    assert reg.port == 8080
    assert reg.protocol == "http"
    assert reg.type == "dns"
    assert reg.name == "provider-3"

    provider = ModelProvider(
        id=3,
        name="provider-3",
        config=OllamaConfig(
            type=ModelProviderTypeEnum.OLLAMA,
            ollamaServerHost="1.2.3.4",
            ollamaServerPort=8080,
        ),
    )
    reg = provider_registry(provider)
    assert reg.domain == "1.2.3.4:8080"
    assert reg.port == 80
    assert reg.type == "static"
    assert reg.protocol == "http"


class TestClaudeCustomUrlRouting:
    """A custom Anthropic endpoint has to reach Envoy twice over.

    ``provider_registry`` decides where the connection goes; the ai-proxy
    provider config decides the authority and path on it. Only one of the two
    coming from ``claudeCustomUrl`` is the failure worth a test: the request
    lands on the custom host carrying ``Host: api.anthropic.com``, or on
    Anthropic carrying the custom one.
    """

    def _provider(self, url: str) -> ModelProvider:
        return ModelProvider(
            id=7,
            name="claude-1",
            api_tokens=["sk-test"],
            config=ClaudeConfig(type=ModelProviderTypeEnum.CLAUDE, claudeCustomUrl=url),
        )

    def test_the_registry_points_at_the_custom_host(self):
        reg = provider_registry(self._provider("http://192.168.50.14:8080"))

        assert reg.domain == "192.168.50.14:8080"
        assert reg.protocol == "http"
        assert reg.type == "static"
        # A static registry carries the port in the domain, and Higress ignores
        # the field -- same shape openaiCustomUrl already produces.
        assert reg.port == 80

    def test_a_hostname_registry_stays_dns(self):
        reg = provider_registry(self._provider("https://claude.example.com/anthropic"))

        assert reg.domain == "claude.example.com"
        assert reg.port == 443
        assert reg.protocol == "https"
        assert reg.type == "dns"

    def test_without_a_custom_url_the_registry_is_anthropic(self):
        provider = ModelProvider(
            id=7,
            name="claude-1",
            api_tokens=["sk-test"],
            config=ClaudeConfig(type=ModelProviderTypeEnum.CLAUDE),
        )

        reg = provider_registry(provider)

        assert reg.domain == "api.anthropic.com"
        assert reg.type == "dns"
        assert reg.port == 443

    def test_the_plugin_config_carries_the_endpoint(self):
        configs, rules = provider_proxy_plugin_spec(
            self._provider("http://192.168.50.14:8080/anthropic")
        )

        assert len(configs) == 1
        assert configs[0]["providerDomain"] == "192.168.50.14:8080"
        assert configs[0]["providerBasePath"] == "/anthropic"
        # claudeCustomUrl is ours, not the plugin's: it is translated into the
        # two knobs above and must not also be emitted raw.
        assert "claudeCustomUrl" not in configs[0]
        assert len(rules) == 1

    def test_passthrough_is_opt_in(self):
        # The endpoint alone says nothing about which protocol to expose it as,
        # so protocol is left to the config. Deriving it from claudeCustomUrl
        # would flip every existing custom provider to passthrough on reconcile.
        default = self._provider("http://192.168.50.14:8080")
        passthrough = ModelProvider(
            id=7,
            name="claude-1",
            api_tokens=["sk-test"],
            config=ClaudeConfig(
                type=ModelProviderTypeEnum.CLAUDE,
                claudeCustomUrl="http://192.168.50.14:8080",
                protocol="original",
            ),
        )

        assert "protocol" not in provider_proxy_plugin_spec(default)[0][0]
        assert provider_proxy_plugin_spec(passthrough)[0][0]["protocol"] == "original"

    def test_an_anthropic_provider_gets_no_protocol_override(self):
        provider = ModelProvider(
            id=7,
            name="claude-1",
            api_tokens=["sk-test"],
            config=ClaudeConfig(type=ModelProviderTypeEnum.CLAUDE),
        )

        configs, _ = provider_proxy_plugin_spec(provider)

        # Absent, not "openai": ai-proxy already defaults to openai, and writing
        # it would rewrite the deployed config of every existing provider.
        assert "protocol" not in configs[0]
        assert "providerDomain" not in configs[0]


# --- Generic proxy router -------------------------------------------------


def _empty_router_spec() -> WasmPluginSpec:
    """Match the shape produced by generic_proxy_router_plugin(cfg)."""
    return WasmPluginSpec(
        defaultConfig={
            "prefix": "/model/proxy/",
            "targetHeader": "x-higress-llm-model",
            "aliasNameMapping": {},
        },
        defaultConfigDisable=False,
    )


def _alias_mapping(spec: WasmPluginSpec):
    return spec.defaultConfig.get("aliasNameMapping") or {}


def test_diff_spec_add_first_route():
    spec = _empty_router_spec()

    spec = generic_proxy_router_diff_spec(spec, route_id=1, route_name="route-one")

    assert spec.defaultConfigDisable is False
    assert _alias_mapping(spec) == {"1": "route-one"}


def test_diff_spec_preserves_other_routes():
    spec = _empty_router_spec()

    spec = generic_proxy_router_diff_spec(spec, 1, "route-one")
    spec = generic_proxy_router_diff_spec(spec, 2, "route-two")

    assert _alias_mapping(spec) == {"1": "route-one", "2": "route-two"}


def test_diff_spec_update_in_place():
    """Changing a route's name replaces its entry, not appends a duplicate."""
    spec = _empty_router_spec()
    spec = generic_proxy_router_diff_spec(spec, 1, "route-one")
    spec = generic_proxy_router_diff_spec(spec, 1, "route-one-renamed")

    assert _alias_mapping(spec) == {"1": "route-one-renamed"}


def test_diff_spec_remove_route_keeps_siblings():
    spec = _empty_router_spec()
    spec = generic_proxy_router_diff_spec(spec, 1, "route-one")
    spec = generic_proxy_router_diff_spec(spec, 2, "route-two")
    # route 1's generic_proxy turned off → route_name=None
    spec = generic_proxy_router_diff_spec(spec, 1, None)

    assert _alias_mapping(spec) == {"2": "route-two"}


def test_diff_spec_remove_missing_route_is_noop():
    """Removing a route that isn't in the mapping must not raise or affect others."""
    spec = _empty_router_spec()
    spec = generic_proxy_router_diff_spec(spec, 1, "route-one")
    spec = generic_proxy_router_diff_spec(spec, 99, None)

    assert _alias_mapping(spec) == {"1": "route-one"}


def test_diff_spec_does_not_flip_default_config_disable():
    """
    Toggling defaultConfigDisable rewrites Envoy's filter chain and tears down
    in-flight connections, so the diff must leave the flag alone regardless of
    whether any entries remain.
    """
    spec = _empty_router_spec()
    spec = generic_proxy_router_diff_spec(spec, 1, "route-one")
    assert spec.defaultConfigDisable is False
    spec = generic_proxy_router_diff_spec(spec, 1, None)
    assert spec.defaultConfigDisable is False
    assert _alias_mapping(spec) == {}


def test_diff_spec_passes_through_none():
    """Plugin doesn't exist yet → diff returns None so ensure_wasm_plugin can skip."""
    assert generic_proxy_router_diff_spec(None, 1, "route-one") is None
    assert generic_proxy_router_diff_spec(None, 1, None) is None


def test_diff_spec_preserves_unrelated_default_config_keys():
    """
    Diff must coexist with other defaultConfig keys (prefix, targetHeader, and
    any future config a contributor adds). Only aliasNameMapping is mutated.
    """
    spec = _empty_router_spec()
    spec.defaultConfig["customKey"] = "preserve-me"

    spec = generic_proxy_router_diff_spec(spec, 1, "route-one")

    assert spec.defaultConfig["prefix"] == "/model/proxy/"
    assert spec.defaultConfig["targetHeader"] == "x-higress-llm-model"
    assert spec.defaultConfig["customKey"] == "preserve-me"
    assert _alias_mapping(spec) == {"1": "route-one"}


def test_cleanup_spec_diff_prunes_orphans():
    spec = _empty_router_spec()
    spec = generic_proxy_router_diff_spec(spec, 1, "route-one")
    spec = generic_proxy_router_diff_spec(spec, 2, "route-two")

    spec = cleanup_generic_proxy_router_spec_diff(spec, expected_route_ids={2})

    assert _alias_mapping(spec) == {"2": "route-two"}
    assert spec.defaultConfigDisable is False


def test_cleanup_spec_diff_empties_when_no_routes_remain():
    spec = _empty_router_spec()
    spec = generic_proxy_router_diff_spec(spec, 1, "route-one")

    spec = cleanup_generic_proxy_router_spec_diff(spec, expected_route_ids=set())

    assert _alias_mapping(spec) == {}
    assert spec.defaultConfig["prefix"] == "/model/proxy/"
    assert spec.defaultConfigDisable is False


# --- Generic proxy router init-time spec diff -----------------------------


def _expected_router_spec() -> WasmPluginSpec:
    """Match the shape produced by generic_proxy_router_plugin(cfg)."""
    return WasmPluginSpec(
        defaultConfig={
            "prefix": "/model/proxy/",
            "targetHeader": "x-higress-llm-model",
            "enableOnPathSuffix": ["/v1/chat/completions", "/v1/messages"],
            "aliasNameMapping": {},
        },
        defaultConfigDisable=False,
        phase="AUTHN",
        priority=900,
        url="http://plugin-server/gpustack-generic-proxy-router/1.0.0/plugin.wasm",
    )


def test_init_diff_passes_through_when_plugin_missing():
    """No live spec → factory expected_spec is returned untouched (no live state to merge)."""
    expected = _expected_router_spec()
    result = generic_proxy_router_spec_diff(None, expected)
    assert result is expected


def test_init_diff_preserves_live_alias_name_mapping():
    """Controller-managed mapping must survive a restart even though every other field is refreshed."""
    expected = _expected_router_spec()
    live = _expected_router_spec()
    live.defaultConfig = {
        # stale defaultConfig as if an older release wrote it
        "prefix": "/old/prefix/",
        "targetHeader": "x-old-header",
        "aliasNameMapping": {"1": "route-one", "2": "route-two"},
    }

    result = generic_proxy_router_spec_diff(live, expected)

    # refreshed from expected
    assert result.defaultConfig["prefix"] == "/model/proxy/"
    assert result.defaultConfig["targetHeader"] == "x-higress-llm-model"
    assert result.defaultConfig["enableOnPathSuffix"] == [
        "/v1/chat/completions",
        "/v1/messages",
    ]
    # preserved from live
    assert result.defaultConfig["aliasNameMapping"] == {
        "1": "route-one",
        "2": "route-two",
    }


def test_init_diff_preserves_operator_max_body_bytes():
    """``maxBodyBytes`` isn't set by the factory; if the operator set it on the live spec, keep it."""
    expected = _expected_router_spec()
    live = _expected_router_spec()
    live.defaultConfig = {
        "aliasNameMapping": {"1": "route-one"},
        "maxBodyBytes": 10 * 1024 * 1024,
    }

    result = generic_proxy_router_spec_diff(live, expected)

    assert result.defaultConfig["maxBodyBytes"] == 10 * 1024 * 1024
    assert result.defaultConfig["aliasNameMapping"] == {"1": "route-one"}


def test_init_diff_drops_live_default_config_keys_outside_preserve_list():
    """
    Anything in the live defaultConfig that isn't on the preserve list (e.g. an
    operator's ad-hoc ``enableOnPathSuffix`` override) gets overwritten by the
    factory's value on restart.
    """
    expected = _expected_router_spec()
    live = _expected_router_spec()
    live.defaultConfig = {
        "enableOnPathSuffix": ["/operator-tweaked"],
        "autoRouting": {"enable": True},
        "aliasNameMapping": {"1": "route-one"},
    }

    result = generic_proxy_router_spec_diff(live, expected)

    assert result.defaultConfig["enableOnPathSuffix"] == [
        "/v1/chat/completions",
        "/v1/messages",
    ]
    assert "autoRouting" not in result.defaultConfig
    assert result.defaultConfig["aliasNameMapping"] == {"1": "route-one"}


def test_init_diff_treats_none_values_as_unset():
    """A live key explicitly set to None falls through to the factory's value."""
    expected = _expected_router_spec()
    live = _expected_router_spec()
    live.defaultConfig = {
        "aliasNameMapping": None,
        "maxBodyBytes": None,
    }

    result = generic_proxy_router_spec_diff(live, expected)

    # factory's {} wins because live value was None
    assert result.defaultConfig["aliasNameMapping"] == {}
    # maxBodyBytes wasn't in the factory either → stays unset
    assert "maxBodyBytes" not in result.defaultConfig


def test_init_diff_does_not_mutate_expected_spec():
    """
    The diff is built with ``partial(spec_diff, expected_spec=plugin_spec)`` —
    if it mutated ``expected_spec.defaultConfig`` in place, state would leak
    across hypothetical re-invocations.
    """
    expected = _expected_router_spec()
    expected_config_before = dict(expected.defaultConfig)
    live = _expected_router_spec()
    live.defaultConfig = {"aliasNameMapping": {"1": "route-one"}}

    generic_proxy_router_spec_diff(live, expected)

    assert expected.defaultConfig == expected_config_before
    assert expected.defaultConfig["aliasNameMapping"] == {}


# --- Main ingress path rules ----------------------------------------------


def test_included_proxy_route_adds_id_variant_before_legacy():
    """
    When generic_proxy is enabled, the ingress must carry both a /model/proxy/<id>/*
    rule (for URL-based routing) and the legacy /model/proxy/* rule (header-based).
    The id-based rule must list first so Higress tries the more specific match.
    """
    ingress = generate_model_ingress(
        ingress_name="ai-route-route-42.internal",
        namespace="default",
        route_name="my-route",
        destinations="100% svc.default.svc.cluster.local:80",
        included_proxy_route=True,
    )
    paths = [p.path for p in ingress.spec.rules[0].http.paths]

    id_rule = r"/()model/proxy/\d+(/|$)(.*)"
    legacy_rule = r"/()model/proxy(/|$)(.*)"
    assert id_rule in paths
    assert legacy_rule in paths
    assert paths.index(id_rule) < paths.index(
        legacy_rule
    ), "id-based rule must precede legacy rule for specificity-first matching"


def _envoy_retry_on(annotation):
    """What Higress and its Istio make of ``proxy-next-upstream``.

    Follows ``annotations/retry.go`` of Higress and ``retry.go`` of its Istio.
    Returns Envoy's conditions, the status codes, and whether a POST counts.
    """
    words = [word.strip() for word in annotation.split(",")]
    raw = ["5xx"] if {"error", "timeout", "invalid_header"} & set(words) else []
    codes = [word[len("http_") :] for word in words if word.startswith("http_")]
    raw += (["retriable-status-codes"] if codes else []) + codes
    statuses = {part for part in raw if part.isdigit()}
    return set(raw) - statuses, statuses, "non_idempotent" in words


def test_a_request_the_engine_may_have_is_not_sent_again():
    ingress = generate_model_ingress(
        ingress_name="ai-route-route-42.internal",
        namespace="default",
        route_name="my-route",
        destinations="100% svc.default.svc.cluster.local:80",
    )
    conditions, statuses, posts = _envoy_retry_on(
        ingress.metadata.annotations["higress.io/proxy-next-upstream"]
    )
    # Before anything was sent, another try is safe and wanted, also for a POST.
    assert posts and {"connect-failure", "refused-stream"} <= conditions
    # Without a status code to look for, "retriable-status-codes" is idle.
    assert conditions <= {
        "connect-failure",
        "refused-stream",
        "retriable-status-codes",
    }
    assert statuses == set()


def test_a_client_does_not_see_what_an_upstream_says_about_retries():
    """On every model route, not only on those with a backup."""
    ingress = generate_model_ingress(
        ingress_name="ai-route-route-42.internal",
        namespace="default",
        route_name="my-route",
        destinations="100% svc.default.svc.cluster.local:80",
    )
    removed = ingress.metadata.annotations["higress.io/response-header-control-remove"]
    assert removed == ("x-envoy-ratelimited,x-gpustack-retry-elsewhere")


@pytest.mark.parametrize("expected", [False, True])
def test_only_a_marked_refusal_goes_to_another_server(expected):
    ingress = generate_model_ingress(
        ingress_name="ai-route-route-42.internal",
        namespace="default",
        route_name="my-route",
        destinations="100% gpustack.dns:80",
        retry_elsewhere=expected,
    )
    annotations = ingress.metadata.annotations
    conditions = annotations["higress.io/proxy-next-upstream"].split(",")
    assert ("http_retriable-headers" in conditions) is expected
    named = annotations.get("higress.io/request-header-control-add")
    wanted = "x-envoy-retriable-header-names x-gpustack-retry-elsewhere"
    assert named == (wanted if expected else None)
    tries = annotations["higress.io/proxy-next-upstream-tries"]
    assert tries == ("5" if expected else "2")
    # Never by a status, which an engine that broke off answers as well.
    assert not [
        c for c in conditions if c.removeprefix("http_").isdigit() or "5xx" in c
    ]


def test_included_proxy_route_off_has_no_proxy_paths():
    ingress = generate_model_ingress(
        ingress_name="ai-route-route-42.internal",
        namespace="default",
        route_name="my-route",
        destinations="100% svc.default.svc.cluster.local:80",
        included_proxy_route=False,
    )
    paths = [p.path for p in ingress.spec.rules[0].http.paths]
    assert not any("model/proxy" in p for p in paths)


# --- Asynchronous video ----------------------------------------------------


def _ingress_regexes():
    return [path.path for path in ingress_rule_for_model().http.paths]


def _ingress_matches(path: str) -> bool:
    # Envoy matches a route regex against the whole path.
    return any(re.fullmatch(pattern, path) for pattern in _ingress_regexes())


@pytest.mark.parametrize(
    "path",
    [
        "/v1/videos",  # async create
        "/v1/videos/gpustack_2-7_video_abc",  # status / cancel, as the client sends it
        "/v1/videos/video_abc",  # status / cancel, as the router rewrites it
        "/v1/videos/gpustack_2-provider-5_video_abc/content",
        "/v1/videos/video_abc/content",
        "/v1/videos/sync",  # synchronous generation
    ],
)
def test_model_ingress_routes_every_video_path(path):
    """The whole video family rides the model ingress, so a create's body
    resolves the model and a follow-up stays on the route the router picked."""
    assert _ingress_matches(path)


@pytest.mark.parametrize(
    "path, target, origin, upstream",
    [
        (
            "/v1/videos/gpustack_2-7_video_abc",
            "2-7",
            "video_abc",
            "/v1/videos/video_abc",
        ),
        (
            "/v1/videos/gpustack_2-provider-5_video_abc/content",
            "2-provider-5",
            "video_abc",
            "/v1/videos/video_abc/content",
        ),
    ],
)
def test_video_regexes_split_the_id_and_render_the_native_path(
    path, target, origin, upstream
):
    """``target`` is the route id plus the instance, as ``targetPatterns``
    spell it; ``origin`` is the engine's own id, and ``path`` is what the
    upstream must receive in its place."""
    matched = [rule for rule in async_video_regexes if re.match(rule["regex"], path)]
    assert len(matched) == 1
    match = re.match(matched[0]["regex"], path)
    assert (match["target"], match["origin"]) == (target, origin)
    assert re.sub(r"\{([a-z]+)\}", lambda m: match[m[1]], matched[0]["path"]) == (
        upstream
    )


@pytest.mark.parametrize(
    "path",
    [
        "/v1/videos",  # the create: body-driven, never a follow-up
        "/v1/videos/sync",
        "/v1/videos/gpustack_2-7_video_abc/extra",  # no operation this shape names
        "/v1/videos/gpustack_2-7_",  # no native id
        "/model/proxy/2/v1/videos/gpustack_2-7_video_abc",  # the alias spelling
    ],
)
def test_video_regexes_leave_everything_else_alone(path):
    assert not any(re.match(rule["regex"], path) for rule in async_video_regexes)


def test_every_video_upstream_path_stays_on_the_model_ingress():
    """The router rewrites ``:path`` before the route match, so the path it
    writes has to be one the model ingress routes -- or the follow-up falls
    through to the Server with an id the Server cannot read."""
    for rule in async_video_regexes:
        assert _ingress_matches(rule["path"].replace("{origin}", "video_abc"))


@pytest.mark.parametrize(
    "generic_proxy, categories, expected",
    [
        (True, [], True),
        (False, [video_category], True),
        (True, ["llm", video_category], True),
        (False, ["llm"], False),
        # the row is gone by the time the reconcile reads it
        (None, None, False),
    ],
)
def test_alias_entry_follows_generic_proxy_or_video_category(
    generic_proxy, categories, expected
):
    """Generic proxy addresses a route by id; a video route's follow-ups
    name it by id inside the job id. Either needs the mapping, and nothing
    else does."""
    route = (
        None
        if generic_proxy is None
        else ModelRoute(
            id=7, name="r", generic_proxy=generic_proxy, categories=categories
        )
    )

    assert route_alias_enabled(route) is expected
    assert is_video_route(route) is (bool(categories) and video_category in categories)


@pytest.mark.asyncio
async def test_cleanup_keeps_a_video_route_alias_without_generic_proxy():
    """The startup prune must not retire the entry a video route's
    follow-ups resolve through just because generic proxy is off."""
    live = _empty_router_spec()
    live = generic_proxy_router_diff_spec(live, 1, "plain-route")
    live = generic_proxy_router_diff_spec(live, 2, "video-route")
    live = generic_proxy_router_diff_spec(live, 3, "gone-route")
    routes = [
        ModelRoute(id=1, name="plain-route", generic_proxy=False, categories=[]),
        ModelRoute(id=2, name="video-route", generic_proxy=False, categories=["video"]),
    ]

    ensure = AsyncMock()
    with patch("gpustack.gateway.utils.ensure_wasm_plugin", ensure):
        await cleanup_generic_proxy_router(routes, api=object(), namespace="gpustack")

    assert ensure.await_count == 1
    spec_diff = ensure.await_args.kwargs["spec_diff"]
    assert _alias_mapping(spec_diff(live)) == {"2": "video-route"}


def test_lora_destinations_reuse_instance_registries():
    instances = [
        ModelInstance(id=1, model_id=5, worker_ip="1.2.3.4", port=8000),
        ModelInstance(id=2, model_id=5, worker_ip="1.2.3.5", port=8000),
    ]
    dests = model_instances_registry_list(
        instances,
        downstream_model_name="qwen3-0.6b:french",
    )
    assert [model_name for _, model_name, _ in dests] == [
        "qwen3-0.6b:french",
        "qwen3-0.6b:french",
    ]
    assert [registry.name for _, _, registry in dests] == [
        "model-5-1",
        "model-5-2",
    ]


def _reg(name: str) -> McpBridgeRegistry:
    return McpBridgeRegistry(name=name, domain="127.0.0.1", type="dns", port=80)


def test_diff_registries_prefix_deletes_matching_prefix():
    existing = [_reg("provider-1"), _reg("provider-10"), _reg("model-5-1")]
    need_update, result = diff_registries(
        existing, desired=[], to_delete_prefix="provider-"
    )
    assert need_update is True
    assert {r.name for r in result} == {"model-5-1"}


def test_diff_registries_exact_name_avoids_prefix_collision():
    # Deleting provider id "1" must NOT drop "provider-10"/"provider-11".
    existing = [
        _reg("provider-1"),
        _reg("provider-10"),
        _reg("provider-11"),
        _reg("model-5-1"),
    ]
    need_update, result = diff_registries(
        existing, desired=[], to_delete_names=["provider-1"]
    )
    assert need_update is True
    assert {r.name for r in result} == {"provider-10", "provider-11", "model-5-1"}


def test_diff_registries_no_delete_targets_keeps_all():
    existing = [_reg("provider-1"), _reg("provider-10")]
    need_update, result = diff_registries(existing, desired=[])
    assert need_update is False
    assert {r.name for r in result} == {"provider-1", "provider-10"}


def test_diff_registries_nameless_entry_is_kept_not_crashed():
    # name is Optional[str]; a nameless existing entry must not raise on the
    # prefix check and should be preserved as unrelated.
    nameless = McpBridgeRegistry(domain="127.0.0.1", type="dns", port=80)
    existing = [nameless, _reg("provider-1")]
    need_update, result = diff_registries(
        existing, desired=[], to_delete_prefix="provider-"
    )
    assert need_update is True
    assert result == [nameless]


def _proxy(name: str) -> McpBridgeProxy:
    return McpBridgeProxy(
        name=name, serverAddress="127.0.0.1", serverPort=80, type="HTTP"
    )


def test_diff_proxies_exact_name_deletes_only_target():
    existing = [_proxy("provider-1-proxy"), _proxy("provider-10-proxy")]
    need_update, result = diff_proxies(
        existing, desired=[], to_delete_names=["provider-1-proxy"]
    )
    assert need_update is True
    assert {p.name for p in result} == {"provider-10-proxy"}


def test_diff_proxies_nameless_entry_is_kept_not_crashed():
    nameless = McpBridgeProxy(serverAddress="127.0.0.1", serverPort=80, type="HTTP")
    existing = [nameless, _proxy("provider-1-proxy")]
    need_update, result = diff_proxies(
        existing, desired=[], to_delete_prefix="provider-"
    )
    assert need_update is True
    assert result == [nameless]


def _model_ingress_api(existing_ingress=None, existing_status=404):
    api = MagicMock()
    if existing_ingress is not None:
        api.read_namespaced_ingress = AsyncMock(return_value=existing_ingress)
    else:
        api.read_namespaced_ingress = AsyncMock(
            side_effect=ApiException(status=existing_status)
        )
    api.create_namespaced_ingress = AsyncMock()
    api.replace_namespaced_ingress = AsyncMock()
    api.delete_namespaced_ingress = AsyncMock()
    return api


@pytest.mark.asyncio
async def test_ensure_model_ingress_with_no_destinations_and_no_existing_ingress_is_noop():
    api = _model_ingress_api(existing_status=404)
    await ensure_model_ingress(
        ingress_name="model-route-1",
        ingress_class_name="higress",
        route_name="route-1",
        namespace="gpustack",
        destinations=[],
        event_type=EventType.CREATED,
        networking_api=api,
    )
    api.delete_namespaced_ingress.assert_awaited_once_with(
        name="model-route-1", namespace="gpustack"
    )
    api.create_namespaced_ingress.assert_not_awaited()
    api.replace_namespaced_ingress.assert_not_awaited()


@pytest.mark.asyncio
async def test_ensure_model_ingress_with_no_destinations_deletes_existing():
    api = _model_ingress_api()
    await ensure_model_ingress(
        ingress_name="model-route-1",
        ingress_class_name="higress",
        route_name="route-1",
        namespace="gpustack",
        destinations=[],
        event_type=EventType.UPDATED,
        networking_api=api,
    )
    api.delete_namespaced_ingress.assert_awaited_once_with(
        name="model-route-1", namespace="gpustack"
    )
    api.create_namespaced_ingress.assert_not_awaited()
    api.replace_namespaced_ingress.assert_not_awaited()


@pytest.mark.asyncio
async def test_ensure_model_ingress_with_destinations_still_creates():
    api = _model_ingress_api(existing_status=404)
    registry = MagicMock()
    registry.get_service_name_with_port.return_value = (
        "svc.gpustack.svc.cluster.local:80"
    )
    await ensure_model_ingress(
        ingress_name="model-route-1",
        ingress_class_name="higress",
        route_name="route-1",
        namespace="gpustack",
        destinations=[(100, "downstream-model", registry)],
        event_type=EventType.CREATED,
        networking_api=api,
    )
    api.create_namespaced_ingress.assert_awaited_once()
    body = api.create_namespaced_ingress.await_args.kwargs["body"]
    assert (
        body.metadata.annotations["higress.io/destination"]
        == "100% svc.gpustack.svc.cluster.local:80"
    )


# --- Gateway TLS protocol version bounds -----------------------------------
#
# The failure these guard is silent: Higress refuses an annotation value it
# cannot parse by keeping its own TLS 1.0 floor, logging one line in a container
# nobody watches, and applying the Ingress anyway. So a wrong spelling here does
# not break a deployment loudly -- it leaves a security scan's finding in place
# while the operator believes it is fixed.


@pytest.fixture
def tls_versions(monkeypatch):
    """Set the two TLS environment variables as the server reads them."""

    def _set(minimum: str = "", maximum: str = ""):
        monkeypatch.setattr(envs, "GATEWAY_TLS_MIN_PROTOCOL_VERSION", minimum)
        monkeypatch.setattr(envs, "GATEWAY_TLS_MAX_PROTOCOL_VERSION", maximum)

    return _set


def test_tls_annotations_are_absent_by_default(tls_versions):
    # Unset must stay unset: stamping a floor on upgrade would drop clients an
    # existing deployment still serves.
    tls_versions()
    assert gateway_tls_annotations() == {}


def test_tls_annotations_use_higress_spelling(tls_versions):
    tls_versions(minimum="TLSv1.2", maximum="TLSv1.3")
    assert gateway_tls_annotations() == {
        "higress.io/tls-min-protocol-version": "TLSv1.2",
        "higress.io/tls-max-protocol-version": "TLSv1.3",
    }


def test_tls_annotations_normalize_the_envoy_spelling(tls_versions):
    # TLSv1_2 is Envoy's own spelling and the likeliest thing to reach for, but
    # Higress rejects it. Normalized rather than passed through and ignored.
    tls_versions(minimum="tlsv1_2")
    assert gateway_tls_annotations() == {
        "higress.io/tls-min-protocol-version": "TLSv1.2"
    }


@pytest.mark.parametrize("value", ["1.2", "TLS1.2", "TLSv1.4", "yes"])
def test_tls_annotations_reject_an_unusable_version(tls_versions, value):
    tls_versions(minimum=value)
    with pytest.raises(ValueError, match="Valid values are"):
        gateway_tls_annotations()


def test_tls_annotations_reject_an_inverted_range(tls_versions):
    tls_versions(minimum="TLSv1.3", maximum="TLSv1.2")
    with pytest.raises(ValueError, match="no TLS version would be accepted"):
        gateway_tls_annotations()


def test_model_ingress_carries_the_mirrored_bounds(tls_versions):
    # Mirrored off the anchor, never read from the environment here: in-cluster
    # the anchor belongs to the helm chart and this server's environment has
    # nothing to say about it.
    tls_versions(minimum="TLSv1.3")
    ingress = generate_model_ingress(
        ingress_name="ai-route-route-42.internal",
        namespace="default",
        route_name="my-route",
        destinations="100% svc.default.svc.cluster.local:80",
        tls_protocol_annotations={"higress.io/tls-min-protocol-version": "TLSv1.2"},
    )
    assert (
        ingress.metadata.annotations["higress.io/tls-min-protocol-version"] == "TLSv1.2"
    )
    assert "higress.io/tls-max-protocol-version" not in ingress.metadata.annotations


def test_model_ingress_without_an_anchor_bound_carries_none(tls_versions):
    tls_versions(minimum="TLSv1.2")
    ingress = generate_model_ingress(
        ingress_name="ai-route-route-42.internal",
        namespace="default",
        route_name="my-route",
        destinations="100% svc.default.svc.cluster.local:80",
    )
    assert not [
        k for k in ingress.metadata.annotations if "tls-m" in k
    ], "the environment must not reach a generated route directly"


@pytest.mark.asyncio
async def test_anchor_mirroring_reads_hostname_tls_and_bounds():
    anchor = k8s_client.V1Ingress(
        metadata=k8s_client.V1ObjectMeta(
            annotations={
                "higress.io/tls-min-protocol-version": "TLSv1.2",
                "higress.io/destination": "svc:80",
            }
        ),
        spec=k8s_client.V1IngressSpec(
            rules=[k8s_client.V1IngressRule(host="gpustack.example.com")],
            tls=[
                k8s_client.V1IngressTLS(
                    hosts=["gpustack.example.com"], secret_name="tls-x"
                )
            ],
        ),
    )
    api = MagicMock()
    api.read_namespaced_ingress = AsyncMock(return_value=anchor)

    settings = await mirror_from_anchor_ingress(
        network_v1_client=api,
        gateway_namespace="higress-system",
        target_ingress_name="gpustack",
    )

    assert settings.hostname == "gpustack.example.com"
    assert settings.tls[0].secret_name == "tls-x"
    assert settings.hosts == ["gpustack.example.com"]
    # Only the TLS bounds are mirrored; the anchor's own routing annotations
    # would send every generated route to the control plane.
    assert settings.tls_protocol_annotations == {
        "higress.io/tls-min-protocol-version": "TLSv1.2"
    }


@pytest.mark.asyncio
async def test_anchor_mirroring_keeps_every_rule_host_in_order():
    # The server-written anchor serves a host-less rule and a named host; a
    # sibling Ingress on one path has to serve exactly the same set, or it
    # either widens what the anchor exposes or fails to shadow it for a host.
    anchor = k8s_client.V1Ingress(
        spec=k8s_client.V1IngressSpec(
            rules=[
                k8s_client.V1IngressRule(host=None),
                k8s_client.V1IngressRule(host="gpustack.example.com"),
            ],
        ),
    )
    api = MagicMock()
    api.read_namespaced_ingress = AsyncMock(return_value=anchor)

    settings = await mirror_from_anchor_ingress(
        network_v1_client=api,
        gateway_namespace="higress-system",
        target_ingress_name="gpustack",
    )

    assert settings.hosts == [None, "gpustack.example.com"]
    assert settings.hostname == "gpustack.example.com"


@pytest.mark.asyncio
async def test_an_anchor_without_metadata_or_spec_mirrors_nothing():
    # Both are optional on V1Ingress. Nothing the API server returns looks like
    # this, but the anchor is re-read on every model-route reconcile, so raising
    # here would take the whole loop down rather than mirror nothing.
    api = MagicMock()
    api.read_namespaced_ingress = AsyncMock(return_value=k8s_client.V1Ingress())

    settings = await mirror_from_anchor_ingress(
        network_v1_client=api,
        gateway_namespace="higress-system",
        target_ingress_name="gpustack",
    )

    assert settings.hostname is None
    assert settings.tls is None
    assert settings.tls_protocol_annotations == {}
    assert settings.hosts == []


@pytest.mark.asyncio
async def test_a_missing_anchor_mirrors_nothing():
    api = MagicMock()
    api.read_namespaced_ingress = AsyncMock(
        side_effect=ApiException(status=404, reason="Not Found")
    )

    settings = await mirror_from_anchor_ingress(
        network_v1_client=api,
        gateway_namespace="higress-system",
        target_ingress_name="gpustack",
    )

    assert settings.hostname is None
    assert settings.tls is None
    assert settings.tls_protocol_annotations == {}
    assert settings.hosts == []


def test_clearing_the_tls_bound_makes_a_live_ingress_unequal():
    # Dropping a bound from the expected set has to read as a difference. If it
    # did not, the object would be judged equal, never rewritten, and the floor
    # would stay in force after it was turned off.
    existing = k8s_client.V1ObjectMeta(
        annotations={
            "higress.io/destination": "svc:80",
            "higress.io/tls-min-protocol-version": "TLSv1.2",
        }
    )
    expected = k8s_client.V1ObjectMeta(annotations={"higress.io/destination": "svc:80"})
    assert not higress_metadata_equal(existing, expected)
    # Other higress.io annotations stay compared one-way, so an unmanaged one
    # does not on its own provoke a rewrite. Whether it survives a rewrite
    # provoked by something else is the caller's call, not this function's.
    existing.annotations = {
        "higress.io/destination": "svc:80",
        "higress.io/ignore-path-case": "true",
    }
    assert higress_metadata_equal(existing, expected)


class TestGetExpectedMatchList:
    def test_fallback_rules_are_dual_attached(self):
        rules = get_expected_match_list(
            route_name="tmp1",
            ingress_prefix="higress-system/",
            ingress_name="ai-route-route-6.internal",
            fallback_model_name_to_registries={"qwen3-0.6b": ["model-1-1.static"]},
        )
        assert len(rules) == 1
        rule = rules[0]
        # The fallback rule lists the main ingress too: when only fallback
        # targets exist the main ingress may be the only one carrying the
        # traffic.
        assert rule.ingress == [
            "higress-system/ai-route-route-6.internal",
            "higress-system/ai-route-route-6.fallback.internal",
        ]
        assert rule.config == {"modelMapping": {"tmp1": "qwen3-0.6b"}}
        assert rule.service == ["model-1-1.static"]

    def test_no_main_path_rules_are_emitted(self):
        # The main-path model rewrite is owned by the LB rule — candidates
        # carry one model name per cluster — so the mapper emits nothing
        # for non-fallback destinations.
        rules = get_expected_match_list(
            route_name="tmp1",
            ingress_prefix="higress-system/",
            ingress_name="ai-route-route-6.internal",
            fallback_model_name_to_registries={},
        )
        assert rules == []

    def test_self_mapping_is_skipped(self):
        rules = get_expected_match_list(
            route_name="tmp1",
            ingress_prefix="",
            ingress_name="ai-route-route-6.internal",
            fallback_model_name_to_registries={"tmp1": ["svc"]},
        )
        assert rules == []


class TestRouteRuleIngressNames:
    """The prune's expected set for mapper-CR rules, in the spelling the
    rules themselves store: namespace-qualified when the route ingress lives
    outside the gateway namespace, bare otherwise — and never the plain
    object names alone, which no rule of a cross-namespace deployment would
    match."""

    @pytest.mark.parametrize(
        ("resource_ns", "gateway_ns", "prefix"),
        [
            ("gpustack-system", "higress-system", "gpustack-system/"),
            ("higress-system", "higress-system", ""),
        ],
    )
    def test_spells_main_and_fallback_like_the_rules(
        self, resource_ns, gateway_ns, prefix
    ):
        assert route_rule_ingress_names([6], resource_ns, gateway_ns) == [
            f"{prefix}ai-route-route-6.internal",
            f"{prefix}ai-route-route-6.fallback.internal",
        ]

    @pytest.mark.parametrize(
        ("resource_ns", "gateway_ns", "prefix"),
        [
            ("gpustack-system", "higress-system", "gpustack-system/"),
            ("higress-system", "higress-system", ""),
        ],
    )
    def test_written_rules_stay_inside_the_expected_set(
        self, resource_ns, gateway_ns, prefix
    ):
        # The write side of the contract: every ingress a mapper rule can
        # list must be one the prune expects, or the rule is dropped as an
        # orphan the moment the server restarts.
        rules = get_expected_match_list(
            route_name="tmp1",
            ingress_prefix=prefix,
            ingress_name="ai-route-route-6.internal",
            model_name_to_registries={"deepseek-v4": ["model-1-1.static"]},
            fallback_model_name_to_registries={"qwen3-0.6b": ["model-1-1.static"]},
        )
        expected = set(route_rule_ingress_names([6], resource_ns, gateway_ns))
        assert rules
        for rule in rules:
            assert set(rule.ingress) <= expected


@pytest.mark.asyncio
async def test_startup_prune_keeps_cross_namespace_rules():
    """The startup prune must not strip the mapper rules of a deployment
    whose namespace differs from the gateway's: their ingresses are
    namespace-qualified, so the expected set is built by the same spelling
    (route_rule_ingress_names). A rule of a route gone from the database is
    still retired."""
    live_spec = WasmPluginSpec(
        defaultConfig={},
        matchRules=[
            rule.model_dump()
            for rule in get_expected_match_list(
                route_name="tmp1",
                ingress_prefix="gpustack-system/",
                ingress_name="ai-route-route-6.internal",
                fallback_model_name_to_registries={"qwen3-0.6b": ["model-1-1.static"]},
            )
        ]
        + [
            WasmPluginMatchRule(
                config={"modelMapping": {"gone": "x"}},
                ingress=["gpustack-system/ai-route-route-404.internal"],
                configDisable=False,
            ).model_dump()
        ],
    )
    api = MagicMock()
    api.get_wasmplugin = AsyncMock(
        return_value={
            "metadata": {
                "name": "gpustack-model-mapper",
                # ensure_wasm_plugin only rewrites a CR it manages
                "labels": dict(managed_labels),
            },
            "spec": live_spec.model_dump(),
        }
    )
    api.edit_wasmplugin = AsyncMock()

    with (
        patch("gpustack.gateway.utils.ExtensionsHigressIoV1Api", return_value=api),
        patch("gpustack.gateway.utils.k8s_client.ApiClient"),
    ):
        await cleanup_model_mapper(
            namespace="higress-system",
            expected_ingresses=route_rule_ingress_names(
                [6], "gpustack-system", "higress-system"
            ),
            config=MagicMock(),
        )

    body = api.edit_wasmplugin.await_args.kwargs["body"]
    assert [rule.ingress for rule in body.spec.matchRules] == [
        [
            "gpustack-system/ai-route-route-6.internal",
            "gpustack-system/ai-route-route-6.fallback.internal",
        ]
    ]


@pytest.fixture
def managed_rank_instance():
    from tests.routes.test_worker_proxy import rank_instance

    return rank_instance.__wrapped__()


@pytest.fixture
def rank_workers():
    from gpustack.schemas.workers import Worker

    return {
        worker_id: Worker(
            id=worker_id,
            cluster_id=11,
            ip=f'10.0.0.{worker_id}',
            port=10150,
            proxy_mode='direct',
        )
        for worker_id in (1, 2)
    }


@pytest.fixture(params=['rank', 'hybrid'])
def independent_api_instance(managed_rank_instance, request):
    from tests.routes.test_worker_proxy import hybrid_instance
    from gpustack.schemas.models import ModelInstanceSubordinateWorker

    if request.param == 'hybrid':
        return hybrid_instance.__wrapped__(managed_rank_instance)
    instance = managed_rank_instance
    first = instance.distributed_servers.workloads[0]
    second = first.model_copy(deep=True)
    second.worker_id, second.name = 2, 'second-worker'
    second.dp_rank_placements = second.dp_rank_placements[1:]
    first.dp_rank_placements = first.dp_rank_placements[:1]
    instance.distributed_servers.workloads.append(second)
    instance.distributed_servers.subordinate_workers = [
        ModelInstanceSubordinateWorker(worker_id=2)
    ]
    return instance


@pytest.mark.parametrize(
    'mode,unreachable,address,count',
    [
        ('direct', True, None, 2),
        ('worker', True, None, 1),
        ('tunnel', False, None, 1),
        ('tunnel', True, 'http://127.0.0.1:30079', 1),
        ('tunnel', False, 'http://127.0.0.1:30079', 2),
    ],
)
def test_maintenance_withdraws_only_unavailable_api_owner(
    independent_api_instance, rank_workers, mode, unreachable, address, count
):
    from gpustack.schemas.workers import WorkerStateEnum

    worker = rank_workers[2]
    worker.state = WorkerStateEnum.MAINTENANCE
    worker.proxy_mode, worker.unreachable, worker.proxy_address = (
        mode,
        unreachable,
        address,
    )
    destinations = model_instances_registry_list(
        [independent_api_instance], rank_workers, downstream_model_name='moe:adapter'
    )
    assert len(destinations) == count
    assert all(name == 'moe:adapter' for _, name, _ in destinations)
    assert destinations[0][2].domain.startswith('10.0.0.1:')


def test_hybrid_without_serving_apis_has_no_endpoints(
    managed_rank_instance, rank_workers
):
    from gpustack.utils.model_instance_workers import model_instance_endpoints
    from tests.routes.test_worker_proxy import hybrid_instance

    instance = hybrid_instance.__wrapped__(managed_rank_instance)
    for workload in instance.distributed_servers.workloads:
        workload.component.api_port = None
        workload.component.dp_size = None
        workload.component.ready = None

    assert model_instance_endpoints(instance) == []
    assert model_instances_registry_list([instance], rank_workers) == []


@pytest.mark.parametrize('failure', ['runtime', 'readiness', 'deleted', 'foreign'])
def test_maintenance_does_not_bypass_generation_readiness(
    independent_api_instance, rank_workers, failure
):
    from datetime import datetime, timezone
    from gpustack.schemas.models import ModelInstanceWorkloadStateEnum
    from gpustack.schemas.workers import WorkerStateEnum

    worker = rank_workers[2]
    worker.state, worker.proxy_mode = WorkerStateEnum.MAINTENANCE, 'tunnel'
    if failure == 'deleted':
        worker.deleted_at = datetime.now(timezone.utc)
    elif failure == 'foreign':
        independent_api_instance.cluster_id = 11
        worker.cluster_id = 12
    else:
        task = independent_api_instance.distributed_servers.workloads[1]
        if failure == 'runtime':
            task.state = ModelInstanceWorkloadStateEnum.FAILED
        elif task.component:
            task.component.ready = False
        else:
            task.dp_rank_placements[0].ready = False
    assert model_instances_registry_list([independent_api_instance], rank_workers) == []


@pytest.mark.parametrize('mode,count', [('direct', 1), ('worker', 0), ('tunnel', 0)])
def test_legacy_registry_uses_only_its_inference_owner(rank_workers, mode, count):
    from gpustack.schemas.models import (
        DistributedServers,
        ModelInstanceSubordinateWorker,
    )
    from gpustack.schemas.workers import WorkerStateEnum

    rank_workers[2].state = WorkerStateEnum.MAINTENANCE
    rank_workers[2].proxy_mode = 'tunnel'
    rank_workers[1].state = WorkerStateEnum.MAINTENANCE
    rank_workers[1].proxy_mode = mode
    rank_workers[1].unreachable = True
    instance = ModelInstance(
        id=7,
        model_id=1,
        worker_id=1,
        worker_ip='10.0.0.1',
        port=41000,
        distributed_servers=DistributedServers(
            subordinate_workers=[ModelInstanceSubordinateWorker(worker_id=2)]
        ),
    )
    assert len(model_instances_registry_list([instance], rank_workers)) == count


@pytest.mark.asyncio
@pytest.mark.parametrize('connected', [False, True])
async def test_tunnel_resolver_rechecks_maintenance_path(
    managed_rank_instance, rank_workers, monkeypatch, connected
):
    from types import SimpleNamespace
    from fastapi import HTTPException
    from gpustack.gateway import utils
    from gpustack.schemas.principals import PrincipalType
    from gpustack.schemas.workers import Worker, WorkerStateEnum
    from tests.utils.mock import mock_async_session

    worker = rank_workers[1]
    worker.state, worker.proxy_mode = WorkerStateEnum.MAINTENANCE, 'tunnel'
    worker.proxy_address = 'http://127.0.0.1:30079' if connected else None
    principal = SimpleNamespace(kind=PrincipalType.SYSTEM)
    monkeypatch.setattr(utils, 'async_session', lambda: mock_async_session())
    monkeypatch.setattr(
        'gpustack.api.auth.authenticate_worker_by_request_headers',
        AsyncMock(return_value=principal),
    )
    monkeypatch.setattr(utils, '_assert_rank_destination_visible', AsyncMock())
    monkeypatch.setattr(utils, '_assert_rank_destination_binding', AsyncMock())
    monkeypatch.setattr(
        ModelInstance, 'one_by_id', AsyncMock(return_value=managed_rank_instance)
    )
    monkeypatch.setattr(Worker, 'one_by_id', AsyncMock(return_value=worker))
    headers = {utils.router_header_key: 'model-1-7-dp0.static'}
    if connected:
        assert await utils.resolve_instance_address_from_model_header(headers) == (
            worker.ip,
            41000,
        )
    else:
        with pytest.raises(HTTPException) as error:
            await utils.resolve_instance_address_from_model_header(headers)
        assert error.value.status_code == 503


def test_registry_list_expands_ranks_and_keeps_lora_identity(
    managed_rank_instance, rank_workers
):
    instance = managed_rank_instance
    destinations = model_instances_registry_list(
        [instance],
        rank_workers,
        downstream_model_name='moe:adapter',
    )
    assert [registry.name for _, _, registry in destinations] == [
        f'model-1-7-dp{rank}' for rank in (0, 1)
    ]
    assert [registry.domain for _, _, registry in destinations] == [
        '10.0.0.1:41000',
        '10.0.0.1:41001',
    ]
    assert [model_name for _, model_name, _ in destinations] == ['moe:adapter'] * 2


@pytest.mark.asyncio
@pytest.mark.parametrize('operation', ['created', 'updated', 'deleted', 'startup'])
async def test_managed_registry_reconciliation_uses_same_rank_set(
    managed_rank_instance, rank_workers, monkeypatch, operation
):
    from gpustack.gateway import utils
    from gpustack.server.bus import EventType

    ensure = AsyncMock()
    monkeypatch.setattr(utils, 'ensure_mcp_bridge', ensure)
    if operation == 'startup':
        monkeypatch.setattr(utils.k8s_client, 'ApiClient', MagicMock())
        await utils.cleanup_mcpbridge_registry(
            [],
            [managed_rank_instance],
            list(rank_workers.values()),
            'default',
            k8s_client.Configuration(),
        )
    else:
        await utils.ensure_model_mcp_bridge(
            EventType[operation.upper()],
            1,
            [managed_rank_instance],
            MagicMock(),
            'default',
            11,
            workers=rank_workers,
        )
    registries = ensure.call_args.kwargs['desired_registries']
    assert [registry.name for registry in registries] == (
        [] if operation == 'deleted' else ['model-1-7-dp0', 'model-1-7-dp1']
    )
    assert ensure.call_args.kwargs['to_delete_prefix'] == (
        'model-' if operation == 'startup' else 'model-1-'
    )


@pytest.mark.asyncio
async def test_model_destinations_collects_all_rank_owners_without_primary_api(
    managed_rank_instance, rank_workers, monkeypatch
):
    from gpustack.server import controllers
    from gpustack.schemas.models import (
        DistributedServers,
        ModelInstanceSubordinateWorker,
    )
    from gpustack.schemas.workers import Worker
    from tests.utils.model import new_model

    instance = managed_rank_instance
    instance.cluster_id = 11
    instance.port, instance.ports, instance.worker_ip = None, [], None
    first, second = instance.distributed_servers.workloads[0].model_copy(
        deep=True
    ), instance.distributed_servers.workloads[0].model_copy(deep=True)
    first.dp_rank_placements = first.dp_rank_placements[:1]
    second.name, second.worker_id = 'second-worker', 2
    second.dp_rank_placements = second.dp_rank_placements[1:]
    instance.distributed_servers = DistributedServers(
        subordinate_workers=[ModelInstanceSubordinateWorker(worker_id=2)],
        workloads=[first, second],
    )
    model = new_model(1, 'moe', huggingface_repo_id='org/model', cluster_id=11)
    monkeypatch.setattr(
        controllers, 'get_cluster_registry', AsyncMock(return_value=None)
    )
    monkeypatch.setattr(
        ModelInstance, 'all_by_field', AsyncMock(return_value=[instance])
    )
    worker_query = AsyncMock(return_value=list(rank_workers.values()))
    monkeypatch.setattr(Worker, 'all_by_fields', worker_query)
    destinations = await controllers.calculate_model_destinations(None, model)
    assert [registry.domain for _, _, registry in destinations] == [
        '10.0.0.1:41000',
        '10.0.0.2:41001',
    ]
    expression = worker_query.call_args.kwargs['extra_conditions'][0]
    assert set(expression.right.value) == {1, 2}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'field',
    [
        'distributed_servers',
        'ports',
        'restart_count',
        'draining_since',
        'state_message',
    ],
)
async def test_managed_instance_endpoint_change_refreshes_route_targets(
    managed_rank_instance, monkeypatch, field
):
    import asyncio
    from gpustack.server import controllers
    from gpustack.server.bus import Event, EventType
    from tests.utils.mock import mock_async_session
    from tests.utils.model import new_model

    model = new_model(1, 'moe', huggingface_repo_id='org/model')
    monkeypatch.setattr(controllers, 'async_session', lambda: mock_async_session())
    monkeypatch.setattr(controllers.Model, 'one_by_id', AsyncMock(return_value=model))
    monkeypatch.setattr(controllers.Model, 'refresh', AsyncMock())
    monkeypatch.setattr(controllers, 'sync_model_status', AsyncMock(return_value=False))
    publish = AsyncMock()
    monkeypatch.setattr(controllers.event_bus, 'publish', publish)
    notify = AsyncMock()
    monkeypatch.setattr(controllers, 'notify_model_route_target', notify)
    await controllers.ModelInstanceController(MagicMock())._reconcile(
        Event(
            type=EventType.UPDATED,
            data=managed_rank_instance,
            changed_fields={field: (None, 'changed')},
        )
    )
    await asyncio.sleep(0)
    notify.assert_not_awaited()
    endpoint_events = [
        call.args[1]
        for call in publish.await_args_list
        if call.args[0] == 'model_reconcile'
        and 'instance_endpoints' in (call.args[1].changed_fields or {})
    ]
    if field == 'state_message':
        assert endpoint_events == []
    else:
        assert len(endpoint_events) == 1
        assert endpoint_events[0].data.id == model.id


@pytest.mark.asyncio
@pytest.mark.parametrize('field', ['proxy_address', 'ip', 'advertise_address', 'port'])
async def test_rank_owner_proxy_change_notifies_primary_model(
    managed_rank_instance, rank_workers, monkeypatch, field
):
    from gpustack.server import controllers
    from gpustack.server.bus import Event, EventType
    from gpustack.schemas.models import ModelInstanceSubordinateWorker
    from tests.utils.mock import mock_async_session
    from tests.utils.model import new_model

    instance = managed_rank_instance
    instance.distributed_servers.subordinate_workers = [
        ModelInstanceSubordinateWorker(worker_id=2)
    ]
    instance.distributed_servers.workloads[0].worker_id = 2
    model = new_model(1, 'moe', huggingface_repo_id='org/model')
    monkeypatch.setattr(controllers, 'async_session', lambda: mock_async_session())
    monkeypatch.setattr(
        ModelInstance, 'all_by_fields', AsyncMock(return_value=[instance])
    )
    model_lookup = AsyncMock(return_value=[model])
    monkeypatch.setattr(controllers.Model, 'all_by_fields', model_lookup)
    publish = AsyncMock()
    monkeypatch.setattr(controllers.event_bus, 'publish', publish)
    notify = AsyncMock()
    monkeypatch.setattr(controllers, 'notify_model_route_target', notify)
    await controllers.WorkerController.__new__(
        controllers.WorkerController
    )._notify_relatives(
        Event(
            type=EventType.UPDATED,
            data=rank_workers[2],
            changed_fields={field: (None, 'changed')},
        )
    )
    notify.assert_not_awaited()
    model_lookup.assert_awaited_once()
    condition = model_lookup.await_args.kwargs['extra_conditions'][0]
    assert list(condition.compile().params.values()) == [[model.id]]
    publish.assert_awaited_once()
    topic, event = publish.await_args.args
    assert topic == 'model_reconcile'
    assert event.data.id == model.id
    expected_field = (
        'worker_proxy_address' if field == 'proxy_address' else 'worker_address'
    )
    assert expected_field in event.changed_fields


@pytest.mark.parametrize(
    'change',
    [
        'empty',
        'unready',
        'draining',
        'missing_owner',
        'tunnel_offline',
        'deleted_owner',
        'foreign_cluster',
    ],
)
def test_rank_registry_withdraws_complete_instance(
    managed_rank_instance, rank_workers, change
):
    from datetime import datetime, timezone

    instance = managed_rank_instance
    if change == 'empty':
        instance.distributed_servers.workloads = []
        instance.distributed_servers.orchestration_mode = "managed"
    elif change == 'unready':
        instance.distributed_servers.workloads[0].dp_rank_placements[0].ready = False
    elif change == 'draining':
        instance.draining_since = datetime.now(timezone.utc)
    elif change in ('missing_owner', 'tunnel_offline'):
        from gpustack.schemas.models import ModelInstanceSubordinateWorker

        first = instance.distributed_servers.workloads[0]
        second = first.model_copy(deep=True)
        second.worker_id, second.name = 2, 'second-worker'
        second.dp_rank_placements = second.dp_rank_placements[1:]
        first.dp_rank_placements = first.dp_rank_placements[:1]
        instance.distributed_servers.subordinate_workers = [
            ModelInstanceSubordinateWorker(worker_id=2)
        ]
        instance.distributed_servers.workloads.append(second)
        if change == 'missing_owner':
            rank_workers.pop(2)
        else:
            rank_workers[2].proxy_mode = 'tunnel'
    elif change == 'deleted_owner':
        rank_workers[1].deleted_at = datetime.now(timezone.utc)
    else:
        instance.cluster_id = 12
    assert model_instances_registry_list([instance], rank_workers) == []


@pytest.mark.parametrize('stop_requested', [False, True])
def test_managed_upstreams_stay_until_a_draining_instance_is_stopped(
    managed_rank_instance, rank_workers, stop_requested
):
    from datetime import datetime, timezone

    instance = managed_rank_instance
    serving = model_instances_registry_list([instance], rank_workers)
    instance.draining_since = datetime.now(timezone.utc)
    instance.distributed_servers.stop_requested = stop_requested
    kept = model_instances_registry_list(
        [instance], rank_workers, include_draining=True
    )
    assert kept == ([] if stop_requested else serving)
    assert model_instances_registry_list([instance], rank_workers) == []


def test_registry_reconcile_removes_generation_and_lora_aliases(
    managed_rank_instance, rank_workers
):
    desired = [
        registry
        for _, _, registry in model_instances_registry_list(
            [managed_rank_instance], rank_workers
        )
    ]
    existing = [
        desired[0].model_copy(update={'name': name})
        for name in ('model-1-7-r3-dp0', 'model-1-7-r3-dp0-labcd', 'model-2-8')
    ]
    changed, current = diff_registries(existing, desired, to_delete_prefix='model-1-')
    assert changed
    assert {registry.name for registry in current} == {
        'model-1-7-dp0',
        'model-1-7-dp1',
        'model-2-8',
    }


def test_rank_generation_preserves_registry_names(managed_rank_instance, rank_workers):
    instance = managed_rank_instance
    old = [
        registry
        for _, _, registry in model_instances_registry_list([instance], rank_workers)
    ]
    unrelated = model_instance_registry(
        ModelInstance(id=7, model_id=2, worker_ip='10.0.0.1', port=8000)
    )
    instance.restart_count = 4
    desired = [
        registry
        for _, _, registry in model_instances_registry_list([instance], rank_workers)
    ]
    changed, current = diff_registries(
        old + [unrelated], desired, to_delete_prefix='model-1-'
    )
    assert not changed
    assert {registry.name for registry in current} == {
        'model-1-7-dp0',
        'model-1-7-dp1',
        'model-2-7',
    }
    instance.distributed_servers.workloads = []
    instance.distributed_servers.orchestration_mode = "managed"
    desired = [
        registry
        for _, _, registry in model_instances_registry_list([instance], rank_workers)
    ]
    _, current = diff_registries(current, desired, to_delete_prefix='model-1-')
    assert current == [unrelated]


@pytest.mark.asyncio
async def test_model_registry_controller_collects_secondary_workers(
    managed_rank_instance, rank_workers, monkeypatch
):
    from types import SimpleNamespace
    from gpustack.server import controllers
    from gpustack.server.bus import EventType
    from gpustack.schemas.models import ModelInstanceSubordinateWorker
    from gpustack.schemas.workers import Worker
    from tests.utils.model import new_model

    instance = managed_rank_instance
    instance.distributed_servers.subordinate_workers = [
        ModelInstanceSubordinateWorker(worker_id=2)
    ]
    model = new_model(1, 'moe', huggingface_repo_id='org/model', cluster_id=11)
    monkeypatch.setattr(
        ModelInstance, 'all_by_fields', AsyncMock(return_value=[instance])
    )
    workers = AsyncMock(return_value=list(rank_workers.values()))
    monkeypatch.setattr(Worker, 'all_by_fields', workers)
    ensure = AsyncMock()
    monkeypatch.setattr(controllers.mcp_handler, 'ensure_model_mcp_bridge', ensure)
    controller = controllers.ModelController.__new__(controllers.ModelController)
    controller._disable_gateway = False
    controller._config = SimpleNamespace(gateway_namespace='default')
    controller._higress_network_api = MagicMock()
    controller._higress_extension_api = MagicMock()
    await controller._ensure_model_mcp_bridge(None, EventType.UPDATED, model)
    assert set(workers.call_args.kwargs['extra_conditions'][0].right.value) == {1, 2}
    assert set(ensure.call_args.kwargs['workers']) == {1, 2}


@pytest.mark.asyncio
async def test_remote_cluster_gateway_is_selected_before_rank_expansion(monkeypatch):
    from gpustack.server import controllers
    from tests.utils.model import new_model

    gateway = model_instance_registry(
        ModelInstance(id=1, model_id=1, worker_ip='gateway.remote', port=80)
    )
    monkeypatch.setattr(
        controllers, 'get_cluster_registry', AsyncMock(return_value=gateway)
    )
    instances = AsyncMock()
    monkeypatch.setattr(ModelInstance, 'all_by_field', instances)
    model = new_model(1, 'moe', huggingface_repo_id='org/model', cluster_id=11)
    assert await controllers.calculate_model_destinations(
        None, model, 'moe:adapter'
    ) == [(1, 'moe:adapter', gateway)]
    instances.assert_not_awaited()


@pytest.mark.parametrize('mode', ['direct', 'worker', 'tunnel'])
def test_hybrid_registries_keep_owners_and_lora_mapping_across_restart(
    rank_workers, mode
):
    from tests.routes.test_worker_proxy import hybrid_instance, rank_instance
    from gpustack.schemas.workers import ModelInstanceProxyModeEnum
    from gpustack.utils.model_instance_workers import model_instance_endpoints

    instance = hybrid_instance.__wrapped__(rank_instance.__wrapped__())
    for worker in rank_workers.values():
        worker.proxy_mode = ModelInstanceProxyModeEnum(mode)
        worker.proxy_address = f'http://127.0.0.1:{10160 + worker.id}'
    destinations = model_instances_registry_list(
        [instance],
        rank_workers,
        downstream_model_name='moe:adapter',
    )
    assert [registry.name for _, _, registry in destinations] == [
        f'model-1-7-w{worker_id}' for worker_id in (1, 2)
    ]
    assert [name for _, name, _ in destinations] == ['moe:adapter'] * 2
    if mode == 'direct':
        assert [registry.domain for _, _, registry in destinations] == [
            '10.0.0.1:41001',
            '10.0.0.2:41002',
        ]
    for endpoint in model_instance_endpoints(instance):
        assert (
            model_instance_registry(
                instance, worker=rank_workers[3 - endpoint.worker_id], endpoint=endpoint
            )
            is None
        )
    old_names = {registry.name for _, _, registry in destinations}
    instance.restart_count += 1
    current = model_instances_registry_list([instance], rank_workers)
    assert len(current) == 2
    assert old_names == {registry.name for _, _, registry in current}
    del rank_workers[2]
    assert model_instances_registry_list([instance], rank_workers) == []


def test_smg_endpoint_rejects_a_missing_component(managed_rank_instance):
    from gpustack.schemas.models import DistributedServers
    from gpustack.utils.model_instance_workers import model_instance_endpoints
    from tests.routes.test_model_instance_progress import _sg_component

    instance = managed_rank_instance
    engine = _sg_component(api_port=41000, dp_size=2)
    smg = _sg_component('sglang_smg', api_port=42000, metrics_port=42001)
    for workload in (engine, smg):
        workload.state = 'running'
        workload.component.ready = True
    instance.distributed_servers = DistributedServers(workloads=[engine, smg])
    assert len(model_instance_endpoints(instance)) == 1
    instance.distributed_servers.workloads[-1].component = None
    assert model_instance_endpoints(instance) == []


@pytest.mark.parametrize("api_port, expected", [(40000, 40000), (None, 30000)])
def test_unmanaged_instance_uses_api_port_before_reserved_ports(api_port, expected):
    from gpustack.schemas.models import ModelInstanceStateEnum
    from gpustack.utils.model_instance_workers import model_instance_endpoints

    instance = ModelInstance(
        id=7,
        model_id=1,
        worker_id=1,
        state=ModelInstanceStateEnum.RUNNING,
        port=api_port,
        ports=[30000, 40000],
    )

    (endpoint,) = model_instance_endpoints(instance)

    assert endpoint.port == expected


class _Ingresses:
    """The ingresses of one namespace. A write of an old revision is refused."""

    def __init__(self):
        self.stored = {}
        self.before_write = None

    async def read_namespaced_ingress(self, name, namespace):
        await asyncio.sleep(0)
        if name not in self.stored:
            raise ApiException(status=404)
        return copy.deepcopy(self.stored[name])

    async def create_namespaced_ingress(self, namespace, body):
        await self._store(body, None)

    async def replace_namespaced_ingress(self, name, namespace, body):
        await self._store(body, body.metadata.resource_version)

    async def _store(self, body, revision):
        await asyncio.sleep(0)
        if self.before_write is not None:
            interfere, self.before_write = self.before_write, None
            interfere()
        name = body.metadata.name
        was = self.stored.get(name)
        if (was.metadata.resource_version if was else None) != revision:
            raise ApiException(status=409)
        body = copy.deepcopy(body)
        body.metadata.resource_version = str(int(revision or 0) + 1)
        self.stored[name] = body

    def add_name(self, name):
        """What another Server does."""
        metadata = self.stored[gateway_utils.upstreams_ingress_name].metadata
        metadata.annotations["higress.io/destination"] += f"\n0% {name}"
        metadata.resource_version = str(int(metadata.resource_version) + 1)

    @property
    def shares(self):
        """The share of each upstream that the permanent route names."""
        ingress = self.stored[gateway_utils.upstreams_ingress_name]
        lines = ingress.metadata.annotations["higress.io/destination"].splitlines()
        return {name: share for share, name in (line.split() for line in lines)}


class _SharedBridge:
    """A bridge behind an API that accepts several writes of one revision."""

    def __init__(self, names):
        self.ingress_api = _Ingresses()
        self.named_at_write = []
        self.body = McpBridge(
            metadata={'name': 'default', 'namespace': 'gateway'},
            spec=McpBridgeSpec(registries=[_reg(name) for name in names]),
        ).model_dump(by_alias=True, exclude_none=True)

    async def get_mcpbridge(self, namespace, name):
        await asyncio.sleep(0)
        return copy.deepcopy(self.body)

    async def edit_mcpbridge(self, namespace, name, body):
        await asyncio.sleep(0)
        self.named_at_write.append(set(self.ingress_api.shares))
        self.body = body.model_dump(by_alias=True, exclude_none=True)

    @property
    def names(self):
        return [registry['name'] for registry in self.body['spec']['registries']]


@pytest.mark.asyncio
async def test_concurrent_bridge_updates_keep_each_others_upstreams():
    bridge = _SharedBridge(['gpustack'])

    await asyncio.gather(
        *[
            gateway_utils.ensure_mcp_bridge(
                client=bridge,
                namespace='gateway',
                mcp_bridge_name='default',
                desired_registries=[_reg(f'model-{model_id}-0')],
                to_delete_prefix=f'model-{model_id}-',
            )
            for model_id in range(1, 6)
        ]
    )

    assert bridge.names == ['gpustack'] + [f'model-{i}-0' for i in range(1, 6)]


@pytest.mark.asyncio
async def test_startup_cleanup_keeps_the_waiting_entries_of_existing_models(
    monkeypatch,
):
    bridge = _SharedBridge(
        ['gpustack', 'model-1-0', 'model-1-9', 'model-2-0', 'model-12-0']
    )
    monkeypatch.setattr(gateway_utils.k8s_client, 'ApiClient', MagicMock())
    monkeypatch.setattr(gateway_utils, 'NetworkingHigressIoV1Api', lambda _: bridge)

    await gateway_utils.cleanup_mcpbridge_registry(
        [], [], [], 'gateway', k8s_client.Configuration(), model_ids=[1, 12]
    )

    assert bridge.names == ['gpustack', 'model-1-0', 'model-12-0']


@pytest.mark.asyncio
@pytest.mark.parametrize("rules", [[], None])
async def test_a_plugin_without_route_rules_is_not_rewritten_unchanged(rules):
    """The gateway stores no ``matchRules`` for an empty list, so a spec
    rendered with none must still compare equal to the one read back."""
    from gpustack.gateway.client.extensions_higress_io_v1_api import WasmPluginSpec
    from gpustack.gateway.labels_annotations import managed_labels
    from gpustack.gateway.utils import ensure_wasm_plugin

    stored = {"defaultConfig": {"a": 1}, "url": "oci://plugin:1"}
    api = MagicMock()
    api.get_wasmplugin = AsyncMock(
        return_value={
            "metadata": {"name": "gpustack-rate-limit", "labels": dict(managed_labels)},
            "spec": stored,
        }
    )
    api.edit_wasmplugin = AsyncMock()

    def rendered(current):
        return WasmPluginSpec.model_validate({**stored, "matchRules": rules})

    await ensure_wasm_plugin(
        api=api, name="gpustack-rate-limit", namespace="ns", spec_diff=rendered
    )
    api.edit_wasmplugin.assert_not_awaited()

    def changed(current):
        return WasmPluginSpec.model_validate(
            {**stored, "matchRules": [{"ingress": ["r"], "config": {}}]}
        )

    await ensure_wasm_plugin(
        api=api, name="gpustack-rate-limit", namespace="ns", spec_diff=changed
    )
    api.edit_wasmplugin.assert_awaited_once()


@pytest.mark.asyncio
async def test_an_ingress_gains_the_upstreams_its_route_is_about_to_name():
    from kubernetes_asyncio import client as k8s_client
    from kubernetes_asyncio.client import ApiException
    from gpustack.gateway.utils import add_model_ingress_destinations

    def ingress():
        return k8s_client.V1Ingress(
            metadata=k8s_client.V1ObjectMeta(
                name="ai-route-route-7.internal",
                annotations={
                    "higress.io/destination": "100% model-1-1.static:80",
                    "higress.io/rewrite-target": "/$1",
                },
            )
        )

    api = MagicMock()
    api.read_namespaced_ingress = AsyncMock(return_value=ingress())
    api.replace_namespaced_ingress = AsyncMock()
    two = [
        (
            50,
            "m",
            McpBridgeRegistry(name=n, domain="10.0.0.1:1", port=80, type="static"),
        )
        for n in ("model-1-2", "model-1-3")
    ]

    assert await add_model_ingress_destinations("i", "ns", two, api)
    body = api.replace_namespaced_ingress.await_args.kwargs["body"]
    assert body.metadata.annotations["higress.io/destination"].splitlines() == [
        "34% model-1-1.static:80",
        "33% model-1-2.static:80",
        "33% model-1-3.static:80",
    ]
    assert body.metadata.annotations["higress.io/rewrite-target"] == "/$1"

    api.replace_namespaced_ingress.reset_mock()
    api.read_namespaced_ingress = AsyncMock(return_value=body)
    assert not await add_model_ingress_destinations("i", "ns", two[:1], api)
    api.read_namespaced_ingress = AsyncMock(return_value=ingress())
    assert not await add_model_ingress_destinations(
        "i", "ns", two, api, only_if=AsyncMock(return_value=False)
    )
    api.read_namespaced_ingress = AsyncMock(side_effect=ApiException(status=404))
    assert not await add_model_ingress_destinations("i", "ns", two, api)
    api.replace_namespaced_ingress.assert_not_awaited()


def _model_ingress(destination, retry_elsewhere):
    return generate_model_ingress(
        ingress_name="i",
        namespace="ns",
        route_name="r",
        destinations=f"100% {destination}",
        retry_elsewhere=retry_elsewhere,
    )


def _asks_another_server(ingress):
    annotations = ingress.metadata.annotations
    named = "higress.io/request-header-control-add" in annotations
    assert named == ("retriable" in annotations["higress.io/proxy-next-upstream"])
    return named


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "upstream, retry_elsewhere, written, asks",
    [
        ("model-7-5", False, True, False),
        # The rule may name a backup that the ingress does not have.
        ("model-7-0", False, True, False),
        ("model-7-0", True, False, None),
        ("model-8-0", True, True, True),
    ],
)
async def test_a_route_stops_asking_other_servers_when_it_gains_an_engine(
    upstream, retry_elsewhere, written, asks
):
    """In the same write, as an engine could have the request sent again."""
    from gpustack.gateway.utils import add_model_ingress_destinations

    api = MagicMock()
    api.read_namespaced_ingress = AsyncMock(
        return_value=_model_ingress("model-7-0.static:80", True)
    )
    api.replace_namespaced_ingress = AsyncMock()
    registry = McpBridgeRegistry(
        name=upstream, domain="10.0.0.1:1", port=80, type="static"
    )

    changed = await add_model_ingress_destinations(
        "i", "ns", [(100, "m", registry)], api, retry_elsewhere=retry_elsewhere
    )

    assert changed is written
    assert api.replace_namespaced_ingress.await_count == int(written)
    if written:
        body = api.replace_namespaced_ingress.await_args.kwargs["body"]
        assert _asks_another_server(body) is asks
        named = body.metadata.annotations["higress.io/destination"]
        assert f"{upstream}.static:80" in named


@pytest.mark.asyncio
async def test_a_route_that_is_about_to_wait_does_not_ask_other_servers_yet():
    """It still names the engine that is about to go."""
    from gpustack.gateway.utils import add_model_ingress_destinations

    api = MagicMock()
    api.read_namespaced_ingress = AsyncMock(
        return_value=_model_ingress("model-7-5.static:80", False)
    )
    api.replace_namespaced_ingress = AsyncMock()
    entry = McpBridgeRegistry(
        name="model-7-0", domain="10.0.0.1:1", port=80, type="static"
    )
    assert await add_model_ingress_destinations(
        "i", "ns", [(100, "m", entry)], api, retry_elsewhere=True
    )
    body = api.replace_namespaced_ingress.await_args.kwargs["body"]
    assert not _asks_another_server(body)


@pytest.mark.asyncio
@pytest.mark.parametrize("retry_elsewhere", [False, True])
async def test_the_retry_changes_together_with_the_destinations(retry_elsewhere):
    was, now = ("model-7-5", "model-7-0")
    if not retry_elsewhere:
        was, now = now, was
    api = MagicMock()
    api.read_namespaced_ingress = AsyncMock(
        return_value=_model_ingress(f"{was}.static:80", not retry_elsewhere)
    )
    api.replace_namespaced_ingress = AsyncMock()
    registry = McpBridgeRegistry(name=now, domain="10.0.0.1:1", port=80, type="static")
    with patch(
        "gpustack.gateway.utils.mirror_from_anchor_ingress",
        AsyncMock(
            return_value=SimpleNamespace(
                hostname=None, tls=None, tls_protocol_annotations={}
            )
        ),
    ):
        await gateway_utils.ensure_model_ingress(
            ingress_name="i",
            ingress_class_name="higress",
            route_name="r",
            namespace="ns",
            destinations=[(100, "m", registry)],
            event_type=EventType.UPDATED,
            networking_api=api,
            retry_elsewhere=retry_elsewhere,
        )
    api.replace_namespaced_ingress.assert_awaited_once()
    body = api.replace_namespaced_ingress.await_args.kwargs["body"]
    assert _asks_another_server(body) is retry_elsewhere
    assert body.metadata.annotations["higress.io/destination"] == (
        f"100% {now}.static:80"
    )


@pytest.mark.asyncio
async def test_ensure_mcp_bridge_reads_once_before_writing():
    """One read under the lock is enough for one write."""
    from gpustack.gateway.utils import ensure_mcp_bridge

    stored = {
        "apiVersion": "networking.higress.io/v1",
        "kind": "McpBridge",
        "metadata": {"name": "default", "namespace": "ns"},
        "spec": {"registries": []},
    }
    api = MagicMock(ingress_api=_Ingresses())
    api.get_mcpbridge = AsyncMock(return_value=stored)
    reads = []

    async def edit_bridge(**_):
        reads.append(api.get_mcpbridge.await_count)

    api.edit_mcpbridge = AsyncMock(side_effect=edit_bridge)

    reg = McpBridgeRegistry(
        name="model-1-1", domain="10.0.0.1:8000", port=80, type="static"
    )
    await ensure_mcp_bridge(
        client=api,
        namespace="ns",
        mcp_bridge_name="default",
        desired_registries=[reg],
    )

    assert reads == [1]


@pytest.mark.asyncio
async def test_ensure_mcp_bridge_reads_after_the_writer_ahead_of_it():
    """A writer that waits behind another one reads what that one wrote."""
    import asyncio
    from gpustack.gateway.utils import ensure_mcp_bridge

    stored = {
        "apiVersion": "networking.higress.io/v1",
        "kind": "McpBridge",
        "metadata": {"name": "default", "namespace": "ns"},
        "spec": {"registries": []},
    }
    first_entered = asyncio.Event()
    release_first = asyncio.Event()

    async def get_bridge(namespace, name):
        return copy.deepcopy(stored)

    async def edit_bridge(name, namespace, body):
        if len(body.spec.registries) == 1 and not first_entered.is_set():
            first_entered.set()
            await release_first.wait()
        stored["spec"]["registries"] = [
            r.model_dump(exclude_none=True) for r in body.spec.registries
        ]

    api = MagicMock(ingress_api=_Ingresses())
    api.get_mcpbridge = AsyncMock(side_effect=get_bridge)
    api.edit_mcpbridge = AsyncMock(side_effect=edit_bridge)

    reg1 = McpBridgeRegistry(
        name="model-1-1", domain="10.0.0.1:8000", port=80, type="static"
    )
    reg2 = McpBridgeRegistry(
        name="model-2-1", domain="10.0.0.2:8000", port=80, type="static"
    )

    t1 = asyncio.create_task(
        ensure_mcp_bridge(api, "ns", "default", desired_registries=[reg1])
    )
    await first_entered.wait()
    t2 = asyncio.create_task(
        ensure_mcp_bridge(api, "ns", "default", desired_registries=[reg2])
    )
    await asyncio.sleep(0.05)
    release_first.set()
    await asyncio.gather(t1, t2)

    names = sorted(r["name"] for r in stored["spec"]["registries"])
    assert names == ["model-1-1", "model-2-1"]
    assert api.get_mcpbridge.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "labels, deleted",
    [({**managed_labels, "a": "b"}, True), ({"a": "b"}, False), (None, False)],
)
async def test_only_a_fallback_filter_of_gpustack_is_deleted(labels, deleted):
    """By its exact name, which may be a prefix of another route's."""
    name = "ai-route-route-9.internal"
    api = MagicMock()
    api.get_envoyfilter = AsyncMock(
        return_value={"metadata": {"name": name, "labels": labels}, "spec": {}}
    )
    api.delete_envoyfilter = AsyncMock()
    api.list_envoyfilters = AsyncMock()

    await ensure_fallback_filter(EventType.DELETED, name, "ns", api)

    calls = [call(name=name, namespace="ns")] if deleted else []
    assert api.delete_envoyfilter.await_args_list == calls
    api.list_envoyfilters.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("gone_at", ["get_envoyfilter", "delete_envoyfilter"])
async def test_a_fallback_filter_that_is_gone_is_no_error(gone_at):
    api = MagicMock()
    api.get_envoyfilter = AsyncMock(
        return_value={"metadata": {"labels": {**managed_labels}}, "spec": {}}
    )
    api.delete_envoyfilter = AsyncMock()
    getattr(api, gone_at).side_effect = ApiException(status=404)

    await ensure_fallback_filter(EventType.DELETED, "i", "ns", api)


class _SharedPlugin:
    """A WasmPlugin behind the API server of the embedded gateway.

    A write of an old revision is refused, but writes that arrive in the same
    moment all pass, get the same new revision, and the last one stays.
    """

    def __init__(self):
        self.body = {
            "metadata": {
                "name": "gpustack-ai-proxy",
                "labels": dict(managed_labels),
                "resourceVersion": "1",
            },
            "spec": {"defaultConfig": {"providers": []}},
        }
        self.overwrite_next = None

    async def get_wasmplugin(self, namespace, name):
        await asyncio.sleep(0)
        return copy.deepcopy(self.body)

    async def edit_wasmplugin(self, namespace, name, body):
        body = body.model_dump(by_alias=True, exclude_none=True)
        revision = int(body["metadata"]["resourceVersion"])
        if revision != int(self.body["metadata"]["resourceVersion"]):
            raise ApiException(status=409)
        await asyncio.sleep(0)
        body["metadata"]["resourceVersion"] = str(revision + 1)
        self.body = body
        answer = copy.deepcopy(body)
        if self.overwrite_next is not None:
            self.body["spec"]["defaultConfig"]["providers"] = self.overwrite_next
            self.overwrite_next = None
        return answer

    @property
    def providers(self):
        return self.body["spec"]["defaultConfig"]["providers"]


def _add_provider(api, provider):
    def spec_diff(spec):
        if provider not in spec.defaultConfig["providers"]:
            spec.defaultConfig["providers"].append(provider)
        return spec

    return gateway_utils.ensure_wasm_plugin(
        api=api, name="gpustack-ai-proxy", namespace="gateway", spec_diff=spec_diff
    )


@pytest.fixture
def no_retry_wait(monkeypatch):
    monkeypatch.setattr(
        gateway_utils.ensure_wasm_plugin.retry, "sleep", AsyncMock(return_value=None)
    )


@pytest.mark.asyncio
async def test_concurrent_plugin_updates_keep_each_others_entries(no_retry_wait):
    api = _SharedPlugin()

    await asyncio.gather(*(_add_provider(api, f"model-{i}") for i in range(8)))

    assert sorted(api.providers) == [f"model-{i}" for i in range(8)]


@pytest.mark.asyncio
async def test_a_write_that_another_process_replaced_is_repeated(no_retry_wait):
    api = _SharedPlugin()
    api.overwrite_next = ["of-another-server"]

    await _add_provider(api, "model-1")

    assert api.providers == ["of-another-server", "model-1"]


@pytest.mark.asyncio
async def test_a_refused_write_starts_over_from_what_is_stored(no_retry_wait):
    api = _SharedPlugin()
    edit = api.edit_wasmplugin

    async def edit_after_another_server(namespace, name, body):
        if api.body["metadata"]["resourceVersion"] == "1":
            api.body["metadata"]["resourceVersion"] = "2"
            api.providers.append("of-another-server")
        return await edit(namespace, name, body)

    api.edit_wasmplugin = edit_after_another_server

    await _add_provider(api, "model-1")

    assert api.providers == ["of-another-server", "model-1"]


def _entry(address, name="model-1-0", type="static"):
    return McpBridgeRegistry(
        name=name, domain=address, port=80, protocol="http", type=type
    )


def _write(bridge, *registries, prefix="model-1-"):
    return gateway_utils.ensure_mcp_bridge(
        client=bridge,
        namespace="gateway",
        mcp_bridge_name="default",
        desired_registries=list(registries),
        to_delete_prefix=prefix,
    )


@pytest.mark.asyncio
async def test_an_upstream_is_in_use_before_it_is_written_and_until_it_is_gone():
    """The gateway drops a new address, and the end, of an upstream no route names."""
    bridge = _SharedBridge(["gpustack", "model-1-7"])

    await _write(bridge, _entry("10.0.0.1:30080"))

    assert bridge.names == ["gpustack", "model-1-0"]
    assert bridge.named_at_write == [
        {"gpustack.dns:80", "model-1-7.dns:80", "model-1-0.static:80"}
    ]


@pytest.mark.asyncio
async def test_upstreams_written_by_an_older_version_are_put_in_use():
    bridge = _SharedBridge(["gpustack", "model-1-0"])
    registry = McpBridgeRegistry.model_validate(bridge.body["spec"]["registries"][1])

    await _write(bridge, registry)

    assert bridge.named_at_write == []
    assert set(bridge.ingress_api.shares) == {
        "gpustack.dns:80",
        "model-1-0.dns:80",
    }


@pytest.mark.asyncio
async def test_no_request_can_take_the_route_that_names_all_upstreams():
    bridge = _SharedBridge(["cluster-gateway", "gpustack", "provider-3"])

    await _write(bridge, _entry("gpustack-activator.ns.svc", type="dns"))

    assert bridge.ingress_api.shares == {
        "gpustack.dns:80": "100%",
        "cluster-gateway.dns:80": "0%",
        "model-1-0.dns:80": "0%",
        "provider-3.dns:80": "0%",
    }
    ingress = bridge.ingress_api.stored[gateway_utils.upstreams_ingress_name]
    condition = ingress.metadata.annotations[
        "higress.io/regex-match-header-x-gpustack-upstreams"
    ]
    for value in ("", "a", "$", "$a", "\n", "\na", "a\na"):
        assert re.fullmatch(condition, value) is None
    assert not ingress.metadata.name.startswith(
        (gateway_utils.model_route_ingress_prefix, gateway_utils.model_ingress_prefix)
    )


@pytest.mark.asyncio
async def test_nothing_is_written_while_all_upstreams_are_named():
    bridge = _SharedBridge(["gpustack"])
    await _write(bridge, _entry("10.0.0.1:30080"))
    ingress = bridge.ingress_api.stored[gateway_utils.upstreams_ingress_name]
    revision = ingress.metadata.resource_version

    await _write(bridge, _entry("10.0.0.1:10165"))
    await _write(bridge, _entry("10.0.0.1:10165"))

    ingress = bridge.ingress_api.stored[gateway_utils.upstreams_ingress_name]
    assert ingress.metadata.resource_version == revision
    assert len(bridge.named_at_write) == 2


@pytest.mark.asyncio
async def test_a_refused_write_of_the_names_is_repeated_at_once():
    bridge = _SharedBridge(["gpustack"])
    await _write(bridge, _entry("10.0.0.1:30080"))
    ingresses = bridge.ingress_api
    ingresses.before_write = lambda: ingresses.add_name("model-2-0.static:80")

    await _write(bridge, _entry("10.0.0.3:80", name="model-3-0"), prefix="model-3-")

    assert {"model-1-0.static:80", "model-2-0.static:80", "model-3-0.static:80"} <= set(
        ingresses.shares
    )


@pytest.mark.asyncio
async def test_a_writer_that_waited_for_its_turn_keeps_the_names_of_the_others():
    """What it wants is there by then, and what it read before is out of date."""
    bridge = _SharedBridge(["gpustack", "model-1-7"])

    await asyncio.gather(
        _write(bridge, _entry("10.0.0.1:30080")),
        _write(bridge, _entry("10.0.0.2:30080", name="model-2-0"), prefix="model-2-"),
        _write(bridge, _entry("10.0.0.1:30080")),
    )

    assert bridge.names == ["gpustack", "model-1-0", "model-2-0"]
    assert {"model-1-0.static:80", "model-2-0.static:80"} <= set(
        bridge.ingress_api.shares
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [401, 403])
async def test_upstreams_are_written_without_the_permission_for_the_route(
    monkeypatch, caplog, status
):
    monkeypatch.setattr(gateway_utils, "_refused_upstreams", set())
    bridge = _SharedBridge(["gpustack"])
    write = bridge.edit_mcpbridge = AsyncMock()
    bridge.ingress_api = MagicMock(
        read_namespaced_ingress=AsyncMock(side_effect=ApiException(status=status))
    )

    await _write(bridge, _entry("10.0.0.1:30080"))
    await _write(bridge, _entry("10.0.0.1:10165"))

    await _tidy(bridge)
    assert write.await_count == 2
    assert caplog.text.count("No permission for ingress gpustack-upstreams") == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [429, 500, 503])
async def test_an_upstream_waits_for_its_name_if_the_gateway_has_trouble(
    monkeypatch, status
):
    monkeypatch.setattr(
        gateway_utils.ensure_mcp_bridge.retry, "sleep", AsyncMock(return_value=None)
    )
    bridge = _SharedBridge(["gpustack"])
    read, failures = bridge.ingress_api.read_namespaced_ingress, [status] * 2

    async def read_later(**arguments):
        if failures:
            raise ApiException(status=failures.pop())
        return await read(**arguments)

    bridge.ingress_api.read_namespaced_ingress = read_later
    await _write(bridge, _entry("10.0.0.1:30080"))

    assert "model-1-0.static:80" in bridge.named_at_write[0]
    assert len(bridge.named_at_write) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("gateway_starts_too", [True, False])
async def test_a_start_leads_waiting_entries_to_the_server_if_the_gateway_starts_too(
    monkeypatch, gateway_starts_too
):
    """Nothing answers at the address of an activator that ended with the last start."""
    bridge = _SharedBridge(["gpustack"])
    await _write(bridge, _entry("127.0.0.1:10165"))
    monkeypatch.setattr(gateway_utils.k8s_client, "ApiClient", MagicMock())
    monkeypatch.setattr(gateway_utils, "NetworkingHigressIoV1Api", lambda _: bridge)
    server = _entry("127.0.0.1:30080", name="gpustack")

    await gateway_utils.cleanup_mcpbridge_registry(
        [],
        [],
        [],
        "gateway",
        k8s_client.Configuration(),
        model_ids=[1, 2],
        entry_upstream=server if gateway_starts_too else None,
    )

    assert bridge.names == ["gpustack", "model-1-0"]
    assert bridge.body["spec"]["registries"][1]["domain"] == (
        "127.0.0.1:30080" if gateway_starts_too else "127.0.0.1:10165"
    )


def _permanent_route(bridge):
    return bridge.ingress_api.stored[gateway_utils.upstreams_ingress_name]


def _tidy(bridge, unused=frozenset()):
    return gateway_utils.tidy_upstream_names(bridge, "gateway", set(unused))


@pytest.mark.asyncio
async def test_names_without_an_upstream_go_after_two_looks_in_a_row():
    bridge = _SharedBridge(["gpustack", "model-1-7"])
    await _write(bridge, _entry("10.0.0.1:30080"))
    everything = {"gpustack.dns:80", "model-1-0.static:80", "model-1-7.dns:80"}
    assert set(bridge.ingress_api.shares) == everything

    unused = await _tidy(bridge)
    assert unused == {"model-1-7.dns:80"}
    assert set(bridge.ingress_api.shares) == everything

    await _tidy(bridge, unused)
    assert set(bridge.ingress_api.shares) == everything - {"model-1-7.dns:80"}


@pytest.mark.asyncio
async def test_an_upstream_that_came_back_has_two_looks_again():
    bridge = _SharedBridge(["gpustack", "model-1-7"])
    await _write(bridge, _entry("10.0.0.1:30080"))
    unused = await _tidy(bridge)

    await _write(bridge, _reg("model-1-7"))
    unused = await _tidy(bridge, unused)
    assert "model-1-7.dns:80" not in unused

    await _write(bridge)
    await _tidy(bridge, unused)
    assert "model-1-7.dns:80" in bridge.ingress_api.shares


@pytest.mark.asyncio
@pytest.mark.parametrize("is_written", [True, False])
async def test_the_name_of_a_server_that_died_goes(is_written):
    """It ended before or after it wrote the bridge, and nobody else knows of it."""
    bridge = _SharedBridge(["gpustack", "model-1-7"])
    write = bridge.edit_mcpbridge

    async def write_and_die(namespace, name, body):
        if is_written:
            await write(namespace, name, body)
        raise asyncio.CancelledError

    bridge.edit_mcpbridge = write_and_die
    with pytest.raises(asyncio.CancelledError):
        await _write(bridge, _entry("10.0.0.1:30080"))
    assert len(bridge.ingress_api.shares) == 3

    await _tidy(bridge, await _tidy(bridge))

    of_the_model = "model-1-0.static:80" if is_written else "model-1-7.dns:80"
    assert set(bridge.ingress_api.shares) == {"gpustack.dns:80", of_the_model}


@pytest.mark.asyncio
async def test_an_upstream_removed_twice_by_two_servers_leaves_no_name():
    """One adds it again while the other has not finished removing it."""
    bridge = _SharedBridge(["gpustack", "model-1-7"])
    write = bridge.edit_mcpbridge

    async def write_and_meet_another_server(namespace, name, body):
        await write(namespace, name, body)
        bridge.edit_mcpbridge = write
        bridge.body["spec"]["registries"].append(
            _reg("model-1-7").model_dump(exclude_none=True)
        )

    bridge.edit_mcpbridge = write_and_meet_another_server
    await _write(bridge)
    assert bridge.names == ["gpustack", "model-1-7"]
    await _write(bridge)

    await _tidy(bridge, await _tidy(bridge))

    assert set(bridge.ingress_api.shares) == {"gpustack.dns:80"}


@pytest.mark.asyncio
async def test_a_removal_is_decided_anew_after_a_conflict():
    """The other writer may just have added one of the names."""
    bridge = _SharedBridge(["gpustack", "model-1-7", "model-1-8"])
    await _write(bridge)
    unused = await _tidy(bridge)

    def add_again():
        bridge.body["spec"]["registries"].append(
            _reg("model-1-7").model_dump(exclude_none=True)
        )
        bridge.ingress_api.add_name("model-2-0.static:80")

    bridge.ingress_api.before_write = add_again
    unused = await _tidy(bridge, unused)

    assert unused == {"model-1-8.dns:80", "model-2-0.static:80"}
    assert set(bridge.ingress_api.shares) == {
        "gpustack.dns:80",
        "model-1-7.dns:80",
        "model-2-0.static:80",
    }


@pytest.mark.asyncio
async def test_an_upstream_that_comes_back_during_the_removal_keeps_its_name():
    """Its writer found the name in place both times, so there is no conflict."""
    bridge = _SharedBridge(["gpustack", "model-1-7"])
    await _write(bridge)
    unused = await _tidy(bridge)
    bridge.ingress_api.before_write = lambda: bridge.body["spec"]["registries"].append(
        _reg("model-1-7").model_dump(exclude_none=True)
    )

    await _tidy(bridge, unused)

    assert "model-1-7.dns:80" in bridge.ingress_api.shares


@pytest.mark.asyncio
async def test_a_writer_looks_for_the_name_again_after_writing_the_bridge():
    bridge = _SharedBridge(["gpustack"])
    write = bridge.edit_mcpbridge

    async def lose_the_name_and_write(namespace, name, body):
        ingress = gateway_utils._upstreams_ingress(namespace, {"gpustack.dns:80"})
        ingress.metadata.resource_version = "7"
        bridge.ingress_api.stored[ingress.metadata.name] = ingress
        await write(namespace, name, body)

    bridge.edit_mcpbridge = lose_the_name_and_write
    await _write(bridge, _entry("10.0.0.1:30080"))

    assert "model-1-0.static:80" in bridge.ingress_api.shares


@pytest.mark.asyncio
async def test_a_look_names_every_upstream_of_the_bridge():
    bridge = _SharedBridge(["gpustack", "model-1-7"])

    await _tidy(bridge)

    assert set(bridge.ingress_api.shares) == {"gpustack.dns:80", "model-1-7.dns:80"}


@pytest.mark.asyncio
async def test_the_stand_in_for_the_server_goes_once_the_server_is_there():
    bridge = _SharedBridge([])
    await _write(bridge, _entry("10.0.0.1:30080"))
    assert bridge.ingress_api.shares["gpustack.static:80"] == "100%"

    await _write(bridge, _reg("gpustack"), prefix=None)
    await _tidy(bridge, await _tidy(bridge))

    assert bridge.ingress_api.shares == {
        "gpustack.dns:80": "100%",
        "model-1-0.static:80": "0%",
    }


@pytest.mark.asyncio
async def test_a_leader_knows_nothing_from_before_its_start_or_a_failed_look(
    monkeypatch,
):
    """No name may go on one look: what an earlier leader saw is too old."""
    looks, results = [], [{"a"}, {"a", "b"}, ApiException(status=500), {"b"}]

    async def look(client, namespace, unused):
        looks.append(unused)
        result = results[(len(looks) - 1) % len(results)]
        if isinstance(result, Exception):
            raise result
        return result

    async def run(rounds):
        end = asyncio.CancelledError
        monkeypatch.setattr(
            gateway_utils.asyncio,
            "sleep",
            AsyncMock(side_effect=[None] * rounds + [end]),
        )
        with pytest.raises(end):
            await gateway_utils.keep_upstream_names_tidy(MagicMock())

    monkeypatch.setattr(gateway_utils, "tidy_upstream_names", look)
    monkeypatch.setattr(gateway, "get_async_k8s_config", lambda cfg: None)

    await run(4)
    assert looks == [set(), {"a"}, {"a", "b"}, set()]
    await run(1)
    assert looks[4:] == [set()]


@pytest.mark.asyncio
async def test_the_permanent_route_is_where_the_server_has_its_routes(monkeypatch):
    """The Server may not write ingresses next to a gateway in another namespace."""
    cfg = SimpleNamespace(get_namespace=lambda: "own", gateway_ingress_class="higress")
    monkeypatch.setattr(gateway_utils, "get_global_config", lambda: cfg)
    bridge = _SharedBridge(["gpustack"])
    ingresses, seen = bridge.ingress_api, set()
    for method in ("read_namespaced_ingress", "create_namespaced_ingress"):
        call = getattr(ingresses, method)

        def record(call=call, **arguments):
            seen.add(arguments["namespace"])
            return call(**arguments)

        setattr(ingresses, method, record)

    await _write(bridge, _entry("10.0.0.1:30080"))

    assert seen == {"own"}
    # Higress drops one of two routes that are the same.
    path = _permanent_route(bridge).spec.rules[0].http.paths[0].path
    assert path == "/gpustack-upstreams/own"


@pytest.mark.asyncio
@pytest.mark.parametrize("redis_url", [None, "redis://10.0.0.9:6379"])
async def test_a_start_writes_the_server_and_only_a_redis_that_is_configured(
    monkeypatch, redis_url
):
    bridge = _SharedBridge(["cluster-gateway", "gpustack", REDIS_REGISTRY_NAME])
    monkeypatch.setattr(gateway.gw_client, "NetworkingHigressIoV1Api", lambda _: bridge)
    server = _entry("10.0.0.1:30080", name="gpustack")
    monkeypatch.setattr(gateway, "get_gpustack_higress_registry", lambda cfg: server)
    cfg = SimpleNamespace(
        gateway_namespace="gateway",
        gateway_mode=GatewayModeEnum.embedded,
        redis_url=redis_url,
        usage_ingest_enabled=lambda: False,
        use_trace_ingest_service=lambda: False,
    )

    await gateway.ensure_mcp_resources(cfg, MagicMock())

    redis = [REDIS_REGISTRY_NAME] if redis_url else []
    assert bridge.names == ["cluster-gateway", "gpustack", *redis]
    assert "gpustack.static:80" in bridge.ingress_api.shares


@pytest.mark.asyncio
async def test_a_bridge_without_content_is_filled():
    bridge = _SharedBridge([])
    bridge.body["spec"] = None

    await _write(bridge, _entry("10.0.0.1:30080"))

    assert bridge.names == ["model-1-0"]


# --- provider entry modelMapping ------------------------------------------


def _model_provider(*model_names: str, provider_id: int = 7, **config_kwargs):
    return ModelProvider(
        id=provider_id,
        name=f"openai-{provider_id}",
        api_tokens=["sk-test"],
        config=OpenAIConfig(type=ModelProviderTypeEnum.OPENAI, **config_kwargs),
        models=[ProviderModel(name=name, category="llm") for name in model_names],
    )


def test_the_provider_entry_maps_every_declared_model_to_itself():
    sentinel = ai_proxy_model_deny_sentinel(7)
    (config,) = provider_proxy_plugin_spec(_model_provider("gpt-4o", "gpt-4o-mini"))[0]

    assert config["modelMapping"] == {
        "gpt-4o": "gpt-4o",
        "gpt-4o-mini": "gpt-4o-mini",
        "*": sentinel,
    }
    # The plugin answers a local 404 naming the model the client asked for
    # when the mapped name is this one.
    assert config["modelDenySentinel"] == sentinel


def test_the_provider_entry_follows_the_declared_models():
    # The entry is re-rendered on every provider event, so adding or removing
    # a declared model moves the gate with it.
    before = provider_proxy_plugin_spec(_model_provider("gpt-4o"))[0][0]
    after = provider_proxy_plugin_spec(_model_provider("gpt-4o", "gpt-4.1"))[0][0]

    assert "gpt-4.1" not in before["modelMapping"]
    assert after["modelMapping"]["gpt-4.1"] == "gpt-4.1"


def test_a_declared_name_the_plugin_would_read_as_a_rule_is_still_gated():
    # Dropping such a name would hand a model the administrator declared to
    # the wildcard, i.e. a local 404 for a model that exists.
    (config,) = provider_proxy_plugin_spec(_model_provider("gpt-4o", "weird*", "~odd"))[
        0
    ]

    mapping = config["modelMapping"]
    assert mapping["~^weird\\*$"] == "weird*"
    assert mapping["~^\\~odd$"] == "~odd"
    assert mapping["*"] == ai_proxy_model_deny_sentinel(7)


def test_a_provider_config_cannot_override_the_gating():
    # ``BaseProviderConfig`` allows extra fields, so a config could carry the
    # plugin's own keys; the server owns them, and a provider that declares no
    # model at all still gets the generated backstop.
    provider = _model_provider()
    provider.config = OpenAIConfig(
        type=ModelProviderTypeEnum.OPENAI,
        modelMapping={"*": "gpt-4o"},
        modelDenySentinel="anything",
    )

    (config,) = provider_proxy_plugin_spec(provider)[0]

    assert config["modelMapping"] == {"*": ai_proxy_model_deny_sentinel(7)}
    assert config["modelDenySentinel"] == ai_proxy_model_deny_sentinel(7)


def test_a_passthrough_provider_entry_is_left_alone():
    # The plugin skips the whole body transform on a ``protocol: original``
    # entry, so neither a mapping nor a deny could fire there; whatever the
    # config carries for those keys stays as the operator wrote it.
    (config,) = provider_proxy_plugin_spec(
        _model_provider("gpt-4o", protocol="original", modelMapping={"a": "b"})
    )[0]

    assert config["modelMapping"] == {"a": "b"}
    assert "modelDenySentinel" not in config


def test_one_providers_refusal_does_not_cost_the_others_their_gate():
    # The entries of every provider are rendered in one pass, so a declared
    # model that resolves to one provider's own sentinel must not abort the
    # whole catalogue: that provider loses its gate, the rest keep theirs.
    offending = _model_provider(ai_proxy_model_deny_sentinel(8), provider_id=8)
    healthy = _model_provider("gpt-4o", provider_id=7)

    configs, _rules = provider_proxy_plugin_spec(offending, healthy)

    by_id = {config["id"]: config for config in configs}
    assert "modelMapping" not in by_id["provider-8"]
    assert "modelDenySentinel" not in by_id["provider-8"]
    assert by_id["provider-7"]["modelMapping"] == {
        "gpt-4o": "gpt-4o",
        "*": ai_proxy_model_deny_sentinel(7),
    }


@pytest.mark.parametrize(
    ("address", "port"),
    [
        ("127.0.0.1", 15000),
        ("127.0.0.1:15000/config_dump#", 10150),
        ("169.254.169.254", 80),
        ("::1", 15000),
        ("localhost", 15000),
        ("10.0.0.5", 70000),
    ],
)
def test_worker_registry_skips_disallowed_addresses(address, port):
    from gpustack.gateway.utils import _worker_reserve_proxy_registry
    from gpustack.schemas.config import ModelInstanceProxyModeEnum
    from gpustack.schemas.workers import Worker

    worker = Worker(
        id=1,
        cluster_id=1,
        name="worker-1",
        hostname="worker-1",
        ip="10.0.0.5",
        advertise_address=address,
        ifname="eth0",
        port=port,
        worker_uuid="uuid-1",
        proxy_mode=ModelInstanceProxyModeEnum.WORKER,
    )
    assert _worker_reserve_proxy_registry(worker) is None
