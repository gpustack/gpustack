import pytest
import logging
import re
import copy
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import url2pathname
from unittest.mock import MagicMock, patch
from packaging.version import Version

from gpustack.gateway.plugins import (
    DELEGATED_MCP_PLUGIN_RELEASE,
    HigressPlugin,
    delegated_mcp_pass_through_supported,
    get_plugin_url_prefix,
    get_plugin_url_with_name_and_version,
    plugin_release,
    supported_plugins,
    http_path_prefix,
    plugin_spec_overrides,
    get_local_plugin_url,
    published_plugin_urls,
    verify_published_plugin_modules,
    warn_delegated_mcp_unsupported,
)
from gpustack.config.config import GatewayPluginEntry
from gpustack.schemas.config import GatewayModeEnum
from gpustack.api.auth import (
    GATEWAY_ASSERTED_ACCESS_KEY_HEADER,
    GATEWAY_ASSERTED_KEY_REF_HEADER,
    GATEWAY_AUTH_TOKEN_HEADER,
    GATEWAY_HOP_HEADER,
    GATEWAY_REQUEST_PRIORITY_HEADER,
)
from gpustack.gateway import (
    ai_statistics_override,
    ai_statistics_plugin,
    ext_auth_plugin,
    generic_proxy_router_plugin,
    generic_proxy_router_spec_diff,
    generic_proxy_router_override,
    model_pre_route_plugin,
    token_estimation_config,
    transformer_plugin,
)
from gpustack.gateway.ext_auth import ext_auth_override
from gpustack.gateway.utils import (
    MCP_HUB_PATH,
    async_video_regexes,
    fallback_ingress_name,
    model_route_ingress_name,
    model_route_ingress_prefix,
)


def _manifest_suffix(name: str) -> str:
    """The tail of a module URL for the version the plugin package ships, so a
    bump does not need this file edited."""
    version = next(p.version for p in supported_plugins if p.name == name)
    return f"/{name}/{version}/plugin.wasm"


def make_cfg(
    plugin_server_url: str,
    gateway_plugin=None,
    gateway_mode=GatewayModeEnum.external,
):
    cfg = MagicMock()
    cfg.gateway_plugin_server_url = plugin_server_url
    # Explicit, because the mode decides whether modules are fetched over HTTP
    # or read off Envoy's own filesystem. A MagicMock here would compare
    # unequal to every mode and silently pick HTTP.
    cfg.gateway_mode = gateway_mode
    # Real entries, not raw dicts: a live Config validates this section into
    # GatewayPluginEntry, so a dict here would exercise a shape production
    # never sees -- and would skip the extra="forbid" on url / sha256.
    cfg.gateway_plugin = {
        name: GatewayPluginEntry.model_validate(entry)
        for name, entry in (gateway_plugin or {}).items()
    }
    cfg.get_namespace.return_value = "higress-system"
    cfg.gateway_namespace = "higress-system"
    cfg.get_derived_gateway_hop_marker.return_value = "gateway-hop-marker"
    return cfg


class TestGetPluginUrlPrefix:
    def test_no_cfg_returns_localhost(self):
        assert get_plugin_url_prefix() == f"http://127.0.0.1/{http_path_prefix}"

    def test_cfg_none_returns_localhost(self):
        assert get_plugin_url_prefix(None) == f"http://127.0.0.1/{http_path_prefix}"

    def test_cfg_with_url(self):
        cfg = make_cfg("http://192.168.1.1:8080")
        assert (
            get_plugin_url_prefix(cfg) == f"http://192.168.1.1:8080/{http_path_prefix}"
        )

    def test_cfg_with_https_url(self):
        cfg = make_cfg("https://example.com")
        assert get_plugin_url_prefix(cfg) == f"https://example.com/{http_path_prefix}"


class TestLocalPluginModules:
    """Embedded reads modules off Envoy's own filesystem instead of fetching
    them from this server -- the one mode where the two share one."""

    def test_embedded_publishes_file_urls(self):
        cfg = make_cfg("http://127.0.0.1:30080", gateway_mode=GatewayModeEnum.embedded)
        url = plugin_spec_overrides("transformer", cfg=cfg)["url"]
        assert url.startswith("file:///")
        assert url.endswith(_manifest_suffix("transformer"))

    def test_the_file_url_points_at_a_real_module(self):
        cfg = make_cfg("http://127.0.0.1:30080", gateway_mode=GatewayModeEnum.embedded)
        for plugin in supported_plugins:
            url = plugin_spec_overrides(plugin.name, cfg=cfg)["url"]
            assert Path(url2pathname(urlparse(url).path)).is_file()

    @pytest.mark.parametrize(
        "mode",
        [GatewayModeEnum.external, GatewayModeEnum.incluster],
    )
    def test_other_modes_keep_fetching_over_http(self, mode):
        # Envoy is a different pod there, so a local path would resolve to
        # nothing on its side.
        cfg = make_cfg("http://192.168.1.1:8080", gateway_mode=mode)
        url = plugin_spec_overrides("transformer", cfg=cfg)["url"]
        assert url.startswith("http://192.168.1.1:8080/")

    def test_no_cfg_keeps_fetching_over_http(self):
        assert plugin_spec_overrides("transformer")["url"].startswith("http://")

    def test_an_operator_url_still_wins_over_the_local_module(self):
        cfg = make_cfg(
            "http://127.0.0.1:30080",
            {"transformer": {"url": "oci://registry.example/transformer:2.0.0"}},
            gateway_mode=GatewayModeEnum.embedded,
        )
        assert (
            plugin_spec_overrides("transformer", cfg=cfg)["url"]
            == "oci://registry.example/transformer:2.0.0"
        )

    def test_missing_module_falls_back_to_http_rather_than_publishing_a_dead_path(self):
        cfg = make_cfg("http://127.0.0.1:30080", gateway_mode=GatewayModeEnum.embedded)
        with patch(
            "gpustack.gateway.plugins.get_local_plugin_url", return_value=None
        ) as _:
            url = plugin_spec_overrides("transformer", cfg=cfg)["url"]
        assert url.startswith("http://127.0.0.1:30080/")

    def test_unknown_plugin_still_raises(self):
        with pytest.raises(ValueError, match="not supported"):
            get_local_plugin_url("nonexistent-plugin")


class TestPublishedPluginUrls:
    def test_pairs_every_manifest_plugin_with_the_url_in_its_cr(self):
        cfg = make_cfg("http://127.0.0.1:30080")
        pairs = published_plugin_urls(cfg)
        assert len(pairs) == len(supported_plugins)
        for name, url in pairs:
            assert url == plugin_spec_overrides(name, cfg=cfg)["url"]


class TestVerifyPublishedPluginModules:
    """A module Envoy cannot load takes the listener down silently, so the
    check has to distinguish "broken" from "cannot be checked from here"."""

    @pytest.mark.asyncio
    async def test_local_modules_pass_without_any_fetch(self, caplog):
        # The embedded default. aiohttp cannot open a file:// URL, so treating
        # these as HTTP would report every module broken on every start.
        cfg = make_cfg("http://127.0.0.1:30080", gateway_mode=GatewayModeEnum.embedded)
        with caplog.at_level(logging.INFO, logger="gpustack.gateway.plugins"):
            assert await verify_published_plugin_modules(cfg) is True
        assert "transformer=local" in caplog.text

    @pytest.mark.asyncio
    async def test_a_missing_local_module_is_reported_broken(self, caplog):
        cfg = make_cfg(
            "http://127.0.0.1:30080",
            {"transformer": {"url": "file:///nonexistent/plugin.wasm"}},
            gateway_mode=GatewayModeEnum.embedded,
        )
        with caplog.at_level(logging.INFO, logger="gpustack.gateway.plugins"):
            assert await verify_published_plugin_modules(cfg) is False
        assert "transformer=UNREADABLE" in caplog.text
        assert "will not be bound" in caplog.text

    @pytest.mark.asyncio
    async def test_a_registry_reference_is_unverified_not_broken(self, caplog):
        # Nothing here can reach a registry, and a registry does not depend on
        # this server -- reporting it broken would be a standing false alarm.
        cfg = make_cfg(
            "http://127.0.0.1:30080",
            {"transformer": {"url": "oci://registry.example/transformer:2.0.0"}},
            gateway_mode=GatewayModeEnum.embedded,
        )
        with caplog.at_level(logging.INFO, logger="gpustack.gateway.plugins"):
            assert await verify_published_plugin_modules(cfg) is True
        assert "transformer=unverified (oci scheme)" in caplog.text

    @pytest.mark.asyncio
    async def test_an_unreachable_http_module_is_reported_broken(self, caplog):
        # Port 1 on loopback: refused fast, no network needed.
        cfg = make_cfg(
            "http://127.0.0.1:30080",
            {"transformer": {"url": "http://127.0.0.1:1/plugin.wasm"}},
            gateway_mode=GatewayModeEnum.embedded,
        )
        with caplog.at_level(logging.INFO, logger="gpustack.gateway.plugins"):
            assert await verify_published_plugin_modules(cfg) is False
        assert "transformer=FAILED" in caplog.text


class TestHigressPluginGetPath:
    def test_path_without_cfg(self):
        plugin = HigressPlugin(name="ai-proxy", version="2.0.0")
        assert (
            plugin.get_path()
            == f"http://127.0.0.1/{http_path_prefix}/ai-proxy/2.0.0/plugin.wasm"
        )

    def test_path_with_cfg(self):
        plugin = HigressPlugin(name="ai-proxy", version="2.0.0")
        cfg = make_cfg("http://10.0.0.1:9000")
        assert (
            plugin.get_path(cfg)
            == f"http://10.0.0.1:9000/{http_path_prefix}/ai-proxy/2.0.0/plugin.wasm"
        )

    def test_path_uses_forward_slash(self):
        plugin = HigressPlugin(name="model-router", version="2.0.0")
        path = plugin.get_path()
        assert "\\" not in path

    def test_name_with_special_chars_is_encoded(self):
        plugin = HigressPlugin(name="plugin name", version="1.0.0")
        path = plugin.get_path()
        assert "plugin%20name" in path
        assert " " not in path

    def test_version_with_special_chars_is_encoded(self):
        plugin = HigressPlugin(name="my-plugin", version="1.0.0+build")
        path = plugin.get_path()
        assert "1.0.0%2Bbuild" in path


class TestGetPluginUrlWithNameAndVersion:
    def test_known_plugin(self):
        # Resolve from the manifest so version bumps don't break this test.
        known = supported_plugins[0]
        cfg = make_cfg("http://127.0.0.1:8080")
        url = get_plugin_url_with_name_and_version(known.name, known.version, cfg)
        assert (
            url
            == f"http://127.0.0.1:8080/{http_path_prefix}/{known.name}/{known.version}/plugin.wasm"
        )

    def test_the_version_is_optional_and_resolves_to_the_shipped_one(self):
        """What every caller in gpustack.gateway does. The manifest carries one
        version per plugin, so a pinned version could only assert what the
        package already shipped -- and pinning meant editing every call site on
        a gpustack-higress-plugins bump."""
        known = supported_plugins[0]
        cfg = make_cfg("http://127.0.0.1:8080")

        assert get_plugin_url_with_name_and_version(
            known.name, cfg=cfg
        ) == get_plugin_url_with_name_and_version(known.name, known.version, cfg)

    def test_unknown_plugin_raises(self):
        with pytest.raises(ValueError, match="not supported"):
            get_plugin_url_with_name_and_version("nonexistent-plugin", "1.0.0")

    def test_unknown_plugin_raises_without_a_version_too(self):
        # The name is still checked when the version is left out; a plugin the
        # package does not carry must not resolve to some other plugin's module.
        with pytest.raises(ValueError, match="not supported"):
            get_plugin_url_with_name_and_version("nonexistent-plugin")

    def test_wrong_version_raises(self):
        with pytest.raises(ValueError, match="not supported"):
            get_plugin_url_with_name_and_version(supported_plugins[0].name, "9.9.9")


class TestSupportedPlugins:
    def test_plugins_loaded(self):
        assert len(supported_plugins) > 0

    def test_all_plugins_have_name_and_version(self):
        for plugin in supported_plugins:
            assert plugin.name
            assert plugin.version

    def test_known_plugins_present(self):
        names = {p.name for p in supported_plugins}
        for expected in [
            "gpustack-ai-proxy",
            "ai-statistics",
            "gpustack-ext-auth",
            "gpustack-generic-proxy-router",
            "gpustack-mcp-provider",
            # the standalone model-mapper module was folded into gpustack-lb
            # (the context role reuses its CR name and behaviour), and the lb
            # capability band ships as separate modules.
            "gpustack-lb",
            "gpustack-lb-session-affinity",
            "gpustack-lb-least-load",
            "transformer",
            "gpustack-token-usage",
            "gpustack-set-header-pre-route",
        ]:
            assert expected in names, f"{expected} not found in supported_plugins"


class TestPluginRelease:
    def test_the_bundled_release_carries_the_delegated_pass_through(self):
        """The manifest names one release beside its per-plugin numbers, and
        that is the number the pass-through is gated on. The package pyproject
        pins must carry it: below it the helper's route renders inert."""
        assert isinstance(plugin_release, Version)
        assert delegated_mcp_pass_through_supported() is True

    @pytest.mark.parametrize(
        "release, supported",
        [
            (Version(DELEGATED_MCP_PLUGIN_RELEASE), True),
            (Version("0.7.1"), False),
            (None, False),
        ],
    )
    def test_the_delegated_pass_through_follows_the_release(
        self, monkeypatch, release, supported
    ):
        """Read at call time, so the rendering follows the package loaded
        rather than a number pinned here; an unparseable release is too old."""
        monkeypatch.setattr("gpustack.gateway.plugins.plugin_release", release)

        assert delegated_mcp_pass_through_supported() is supported

    def test_the_warning_is_one_line_and_only_while_a_route_is_inert(
        self, monkeypatch, caplog
    ):
        monkeypatch.setattr("gpustack.gateway.plugins.plugin_release", Version("0.7.1"))
        with caplog.at_level(logging.WARNING, logger="gpustack.gateway.plugins"):
            warn_delegated_mcp_unsupported(False)
            warn_delegated_mcp_unsupported(True)
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert "predates 0.7.2" in warnings[0].getMessage()
        assert "0.7.1" in warnings[0].getMessage()

        caplog.clear()
        monkeypatch.setattr("gpustack.gateway.plugins.plugin_release", Version("0.7.2"))
        with caplog.at_level(logging.WARNING, logger="gpustack.gateway.plugins"):
            warn_delegated_mcp_unsupported(True)
        assert not [r for r in caplog.records if r.levelno == logging.WARNING]


class TestExtAuthPlugin:
    def _build(self, namespace, gateway_namespace):
        registry = MagicMock()
        registry.get_service_name.return_value = "gpustack.static"
        registry.port = 80
        cfg = MagicMock()
        # The plugin package carries no entry for this plugin, so its URL can
        # only come from config -- see test_a_missing_module_url_is_refused.
        cfg.gateway_plugin = {
            "gpustack-ext-auth": GatewayPluginEntry.model_validate(
                {"url": "oci://example.com/ext-auth:1", "sha256": "ab"}
            )
        }
        cfg.get_derived_gateway_token.return_value = "token"
        cfg.get_derived_auth_cache_key.return_value = "auth-cache-key"
        cfg.get_namespace.return_value = namespace
        cfg.gateway_namespace = gateway_namespace
        with patch(
            "gpustack.gateway.get_gpustack_higress_registry", return_value=registry
        ):
            return ext_auth_plugin(cfg=cfg)

    def test_scopes_to_model_route_names(self):
        """The plugin's own gate, not a rule. The SDK's matcher falls back to
        the global config when nothing matches, so "no rule matched" cannot
        mean "not ours" -- without this every route of every other tenant on a
        shared gateway would have this plugin calling gpustack's /token-auth.

        Anchored explicitly: the plugin does not anchor for you, and an
        unanchored prefix matches a route that merely contains it."""
        _, spec = self._build(namespace="default", gateway_namespace="higress-system")
        assert spec.defaultConfigDisable is False
        assert spec.defaultConfig["route_match_regexes"] == [
            r"^default/ai\-route\-route\-",
            r"^default/mcp\-server\-",
        ]
        # No hand-written _rules_ anywhere: it cannot coexist with matchRules,
        # which the controller overwrites it with as soon as they are non-empty.
        assert "_rules_" not in spec.defaultConfig

    def test_no_namespace_prefix_when_same_namespace(self):
        _, spec = self._build(
            namespace="higress-system", gateway_namespace="higress-system"
        )
        assert spec.defaultConfig["route_match_regexes"] == [
            r"^ai\-route\-route\-",
            r"^mcp\-server\-",
        ]

    def test_access_policy_never_appears_globally(self):
        """In defaultConfig it would declare every route public -- the exact
        opposite of a per-route grant."""
        _, spec = self._build(namespace="default", gateway_namespace="higress-system")
        assert "access_policy" not in spec.defaultConfig

    def test_ships_the_dedicated_signing_key_not_the_jwt_secret(self):
        _, spec = self._build(namespace="default", gateway_namespace="higress-system")
        auth_cache = spec.defaultConfig["auth_cache"]
        assert auth_cache["signing_key"] == "auth-cache-key"
        assert auth_cache["header"] == "x-gpustack-auth-cache"

    def test_local_auth_starts_empty_and_enabled(self):
        # The tables are the reconciler's to fill; the static base only
        # declares the switch.
        _, spec = self._build(namespace="default", gateway_namespace="higress-system")
        assert spec.defaultConfig["local_auth"] == {
            "enabled": True,
            "keys": {},
            "refs": {},
        }

    def test_the_module_source_comes_from_config(self):
        _, spec = self._build(namespace="default", gateway_namespace="higress-system")
        assert spec.url == "oci://example.com/ext-auth:1"
        assert spec.sha256 == "ab"

    def test_a_module_the_package_does_not_carry_is_refused(self, monkeypatch):
        """Nothing is defaulted when the plugin package carries no ext-auth
        module. The alternative failure is Envoy unable to pull the module: the
        filter then does not load, and under FAIL_OPEN every inference route is
        served unauthenticated, silently. Refusing to start is the loud version
        of the same problem, and the message names the config key that
        overrides it."""
        monkeypatch.setattr(
            "gpustack.gateway.plugins.supported_plugins",
            [p for p in supported_plugins if p.name != "gpustack-ext-auth"],
        )
        registry = MagicMock()
        registry.get_service_name.return_value = "gpustack.static"
        registry.port = 80
        cfg = make_cfg("http://127.0.0.1")
        cfg.get_namespace.return_value = "default"
        cfg.gateway_namespace = "higress-system"

        with patch(
            "gpustack.gateway.get_gpustack_higress_registry", return_value=registry
        ):
            with pytest.raises(
                ValueError, match="gateway_plugin.gpustack-ext-auth.url"
            ):
                ext_auth_plugin(cfg=cfg)


class TestTransformerPlugin:
    """The transformer is the only thing standing between a client and a
    self-asserted identity: it strips the gateway-only headers at priority 810,
    ahead of ext-auth's injection at 360 in the same AUTHN phase. With
    authentication moved to the edge there is no second gate behind it, so the
    remove rule is load-bearing rather than hygienic."""

    def _rules(self):
        cfg = MagicMock()
        cfg.gateway_plugin = {}
        cfg.gateway_plugin_server_url = "http://127.0.0.1"
        cfg.get_namespace.return_value = "higress-system"
        cfg.gateway_namespace = "higress-system"
        cfg.get_derived_gateway_hop_marker.return_value = "gateway-hop-marker"
        _, spec = transformer_plugin(cfg=cfg)
        return spec

    def test_strips_a_client_supplied_consumer(self):
        """ext-auth removes this too, but only on routes it owns -- its route
        gate returns first for everything else. This plugin has no gate, so it
        covers what ext-auth declines: the control-plane mirror ingress, and
        other tenants on a shared gateway. ai-statistics and token-usage read
        the header globally and write it into the access log and the usage
        records, so leaving it there lets a client name itself on those routes
        and be believed."""
        spec = self._rules()

        removed = {
            header["key"]
            for rule in spec.defaultConfig["reqRules"]
            if rule["operate"] == "remove"
            for header in rule["headers"]
        }

        assert "x-mse-consumer" in removed

    def test_strips_the_gateway_only_headers(self):
        spec = self._rules()
        removed = {
            header["key"]
            for rule in spec.defaultConfig["reqRules"]
            if rule["operate"] == "remove"
            for header in rule["headers"]
        }
        assert {
            GATEWAY_AUTH_TOKEN_HEADER,
            GATEWAY_ASSERTED_ACCESS_KEY_HEADER,
            GATEWAY_ASSERTED_KEY_REF_HEADER,
            GATEWAY_REQUEST_PRIORITY_HEADER,
            GATEWAY_HOP_HEADER,
        } <= removed

    @pytest.mark.parametrize(
        ("gateway_mode", "namespace", "gateway_namespace", "expected_ingress"),
        [
            (
                GatewayModeEnum.embedded,
                "higress-system",
                "higress-system",
                "gpustack",
            ),
            (
                GatewayModeEnum.external,
                "higress-system",
                "higress-system",
                "gpustack",
            ),
            (
                GatewayModeEnum.incluster,
                "gpustack-system",
                "higress-system",
                "gpustack-system/gpustack",
            ),
        ],
    )
    def test_adds_hop_marker_only_on_the_mirror_ingress(
        self, gateway_mode, namespace, gateway_namespace, expected_ingress
    ):
        cfg = make_cfg("http://127.0.0.1", gateway_mode=gateway_mode)
        cfg.get_namespace.return_value = namespace
        cfg.gateway_namespace = gateway_namespace

        _, spec = transformer_plugin(cfg=cfg)

        default_rules = spec.defaultConfig["reqRules"]
        assert not any(
            rule["operate"] == "add"
            and any(
                header.get("key") == GATEWAY_HOP_HEADER for header in rule["headers"]
            )
            for rule in default_rules
        )
        (mirror_rule,) = spec.matchRules
        assert mirror_rule.ingress == [expected_ingress]
        assert mirror_rule.configDisable is False
        scoped_rules = mirror_rule.config["reqRules"]
        assert scoped_rules[:-1] == default_rules
        assert scoped_rules[:-1] is not default_rules
        assert scoped_rules[-1] == {
            "operate": "add",
            "headers": [{"key": GATEWAY_HOP_HEADER, "value": "gateway-hop-marker"}],
        }
        assert copy.deepcopy(default_rules) == spec.defaultConfig["reqRules"]

    def test_runs_before_ext_auth(self):
        # Higress runs higher priority first within a phase, so removal must
        # outrank ext-auth's injection.
        spec = self._rules()
        assert spec.phase == "AUTHN"
        assert spec.priority > 360


class TestGatewayPluginOverrides:
    """``gateway_plugin.<manifest name>`` in config.yaml.

    Two properties matter. The key is the plugin's *manifest* name, not the
    WasmPlugin resource name it is deployed as -- five of the eight differ, and
    keying by the wrong one matches nothing at all, silently. And ``config`` is
    validated against a model the plugin module owns, so a field that plugin
    does not declare is a startup error rather than a value quietly ignored.
    """

    def test_module_source_is_overridable(self):
        cfg = make_cfg(
            "http://127.0.0.1",
            {"transformer": {"url": "oci://example.com/transformer:9", "sha256": "ab"}},
        )

        _, spec = transformer_plugin(cfg=cfg)

        assert spec.url == "oci://example.com/transformer:9"
        assert spec.sha256 == "ab"

    def test_the_manifest_url_is_used_when_nothing_is_overridden(self):
        cfg = make_cfg("http://127.0.0.1")

        _, spec = transformer_plugin(cfg=cfg)

        assert spec.url.endswith(_manifest_suffix("transformer"))
        assert spec.sha256 is None

    def test_the_key_is_the_manifest_name_not_the_resource_name(self):
        # transformer is deployed as gpustack-header-transformer; keying by the
        # latter must not take effect, or an operator would silently get the
        # manifest URL while believing otherwise.
        cfg = make_cfg(
            "http://127.0.0.1",
            {"gpustack-header-transformer": {"url": "oci://example.com/nope:1"}},
        )

        _, spec = transformer_plugin(cfg=cfg)

        assert spec.url.endswith(_manifest_suffix("transformer"))

    def test_plugin_config_reaches_the_default_config(self):
        cfg = make_cfg(
            "http://127.0.0.1",
            {
                "ai-statistics": {
                    "config": {"enable_content_types": ["application/json"]}
                }
            },
        )

        _, spec = ai_statistics_plugin(cfg=cfg)

        assert spec.defaultConfig["enable_content_types"] == ["application/json"]

    def test_plugin_config_defaults_apply_when_absent(self):
        _, spec = ai_statistics_plugin(cfg=make_cfg("http://127.0.0.1"))

        assert spec.defaultConfig["enable_content_types"] == [
            "application/json",
            "text/event-stream",
        ]

    def test_a_field_the_plugin_does_not_declare_is_refused(self):
        # Silently ignoring it would leave the plugin on a default the operator
        # believes they changed. ``attributes`` in particular carries the
        # consumer identity into the access log.
        cfg = make_cfg(
            "http://127.0.0.1", {"ai-statistics": {"config": {"attributes": []}}}
        )

        with pytest.raises(ValueError, match="Invalid gateway_plugin"):
            ai_statistics_plugin(cfg=cfg)


class TestExtAuthPluginOverrides:
    """``gateway_plugin.<manifest name>`` in config.yaml.

    Two properties matter here. The key is the *manifest* name, not the
    WasmPlugin resource name -- five of the eight differ, and keying by the
    wrong one matches nothing silently. And ``config`` is a whitelist: the
    fields that would let a config file grant access rather than configure a
    plugin are absent from the model, so writing one is a startup error.
    """

    def _cfg(self, gateway_plugin):
        # Real entries, not raw dicts: a live Config validates this section into
        # GatewayPluginEntry, so a dict here would test a shape production
        # never sees -- and would skip the extra="forbid" on url / sha256.
        entries = {
            "url": "oci://example.com/ext-auth:1",
            **gateway_plugin.pop("gpustack-ext-auth", {}),
        }
        cfg = MagicMock()
        cfg.gateway_plugin = {
            "gpustack-ext-auth": GatewayPluginEntry.model_validate(entries),
            **{
                name: GatewayPluginEntry.model_validate(entry)
                for name, entry in gateway_plugin.items()
            },
        }
        cfg.gateway_plugin_server_url = "http://127.0.0.1"
        cfg.get_derived_gateway_token.return_value = "token"
        cfg.get_derived_auth_cache_key.return_value = "auth-cache-key"
        cfg.get_namespace.return_value = "default"
        cfg.gateway_namespace = "higress-system"
        return cfg

    def _ext_auth(self, gateway_plugin):
        registry = MagicMock()
        registry.get_service_name.return_value = "gpustack.static"
        registry.port = 80
        with patch(
            "gpustack.gateway.get_gpustack_higress_registry", return_value=registry
        ):
            return ext_auth_plugin(cfg=self._cfg(gateway_plugin))[1]

    def test_config_knobs_reach_the_default_config(self):
        spec = self._ext_auth(
            {
                "gpustack-ext-auth": {
                    "config": {
                        "local_auth": {"enabled": False},
                        "authz": {"timeout": 5000},
                        "failure_mode_allow_authenticated": False,
                    }
                }
            }
        )

        assert spec.defaultConfig["local_auth"]["enabled"] is False
        assert spec.defaultConfig["authz"]["timeout"] == 5000
        assert spec.defaultConfig["failure_mode_allow_authenticated"] is False

    def test_defaults_apply_when_the_section_is_absent(self):
        spec = self._ext_auth({})

        assert spec.defaultConfig["local_auth"]["enabled"] is True
        # Empirical, and deliberately generous: 1s shipped once and was
        # reverted, 3s was no better. A saturated Python server routinely takes
        # seconds to answer, and treating that as an outage would skip
        # authorization for every caller the gateway can name.
        assert spec.defaultConfig["authz"]["timeout"] == 30000
        assert spec.defaultConfig["failure_mode_allow_authenticated"] is True

    @pytest.mark.parametrize(
        "config,why",
        [
            (
                {"access_policy": "public"},
                "globally it would make every route locally allowed",
            ),
            (
                {"local_auth": {"keys": {"ak": {"digest": "x", "user_id": 1}}}},
                "keys is the authentication table",
            ),
            (
                {"route_match_regexes": ["^"]},
                "the gate that scopes this plugin to gpustack's own routes",
            ),
            (
                {"auth_cache": {"signing_key": "attacker-chosen"}},
                "the marker signing key is derived from jwt_secret_key",
            ),
            (
                {"upstream_request": {"headers_to_remove": []}},
                "not stripping cookie leaks the session to the model",
            ),
            (
                {"failure_mode_allow": True},
                "admits requests carrying no credential at all",
            ),
            (
                {"authz": {"endpoint": {"path": "/elsewhere"}}},
                "the endpoint is gpustack's own /token-auth",
            ),
        ],
    )
    def test_fields_that_would_grant_access_are_refused(self, config, why):
        with pytest.raises(ValueError, match="Invalid gateway_plugin"):
            self._ext_auth({"gpustack-ext-auth": {"config": config}})

    def test_a_typo_in_a_knob_is_refused_too(self):
        # Silently ignoring it would leave the plugin on a default the operator
        # believes they changed.
        with pytest.raises(ValueError, match="Invalid gateway_plugin"):
            self._ext_auth(
                {"gpustack-ext-auth": {"config": {"local_auth": {"enable": False}}}}
            )


class TestSetHeaderPreRouteVideo:
    """The pre-route plugin writes X-GPUStack-Model-Instance only on paths
    its suffix or prefix list matches; a Worker in WORKER/TUNNEL proxy mode
    needs that header to pick the local inference port. Mirror the plugin's
    match (``HasSuffix`` over ``enableOnPathSuffix``, ``HasPrefix`` over
    ``enableOnPathPrefix``) so every video request reaches the engine."""

    def _spec(self):
        return model_pre_route_plugin(cfg=make_cfg("http://127.0.0.1:30080"))[1]

    def _enabled(self, path):
        config = self._spec().defaultConfig
        return path.endswith(tuple(config["enableOnPathSuffix"])) or path.startswith(
            tuple(config["enableOnPathPrefix"])
        )

    @pytest.mark.parametrize(
        "path",
        [
            "/v1/videos",
            "/model/proxy/2/v1/videos",
            "/v1/videos/gpustack_2-7_video_abc",
            "/v1/videos/video_abc",
            "/v1/videos/video_abc/content",
        ],
    )
    def test_every_video_request_carries_the_instance_header(self, path):
        assert self._enabled(path)

    def test_the_follow_ups_are_a_prefix_not_a_suffix(self):
        # "/v1/videos" as a suffix stops at the endpoint; the job id follows it.
        assert not "/v1/videos/video_abc".endswith("/v1/videos")
        assert "/v1/videos/" in self._spec().defaultConfig["enableOnPathPrefix"]


class TestGenericProxyRouterVideo:
    """Self-routing asynchronous video job IDs. The router wraps a create's
    response ``id`` with the route and the serving instance and resolves a
    follow-up's id back into a model, a native path and an instance pin; the
    Server cannot do either for traffic that rides the model ingress, since
    the follow-ups carry no model name."""

    def _spec(self):
        cfg = make_cfg("http://127.0.0.1:30080")
        return generic_proxy_router_plugin(cfg=cfg)[1]

    def test_renders_the_video_regexes_with_their_route_name_prefix(self):
        # The plugin rejects one key without the other; both come from here.
        spec = self._spec()
        assert spec.defaultConfig["videoRegexes"] == async_video_regexes
        assert spec.defaultConfig["videoIdRewriteOnRouteNamePrefix"] == [
            model_route_ingress_prefix
        ]

    def test_route_name_prefix_is_the_model_route_ingress_prefix(self):
        # Envoy names a route after its ingress; the digits after the prefix
        # are the route id the wrapped id carries and the plugin looks up in
        # aliasNameMapping.
        assert model_route_ingress_prefix == "ai-route-route-"
        assert re.fullmatch(
            re.escape(model_route_ingress_prefix) + r"[0-9]+(\.fallback)?\.internal",
            model_route_ingress_name(12),
        )
        assert re.fullmatch(
            re.escape(model_route_ingress_prefix) + r"[0-9]+(\.fallback)?\.internal",
            fallback_ingress_name(model_route_ingress_name(12)),
        )

    def test_the_mcp_block_is_deployment_level_and_hub_path_only(self):
        # The router parses one deployment-level config, so a match rule
        # would not inherit aliasNameMapping / videoRegexes / tokenEstimation.
        # Keeping mcp in defaultConfig leaves those keys intact, and its exact
        # hub path is what keeps it off every other route. The block carries
        # only static shape -- the header name, where public paths live, which
        # Org is spelled without a prefix -- because the router keeps no table:
        # every value here is one this module defines, rendered so the plugin
        # never carries a second copy of the convention.
        spec = self._spec()
        assert spec.matchRules == []
        assert spec.defaultConfig["mcp"] == {
            "enabled": True,
            "hubPath": MCP_HUB_PATH,
            "serverHeader": "x-gpustack-mcp-server",
            "publicPathPrefix": "/mcp/",
            "defaultOwner": "default",
        }
        assert spec.defaultConfig["aliasNameMapping"] == {}
        assert spec.defaultConfig["videoRegexes"] == async_video_regexes
        assert spec.defaultConfig["videoIdRewriteOnRouteNamePrefix"] == [
            model_route_ingress_prefix
        ]

    def test_video_paths_are_body_driven_too(self):
        # The create has no regex: it is an ordinary model request whose
        # body names the route, which is what ``enableOnPathSuffix`` gates.
        suffixes = self._spec().defaultConfig["enableOnPathSuffix"]
        assert "/v1/videos" in suffixes
        assert "/v1/videos/sync" in suffixes

    def test_init_diff_refreshes_the_video_keys_from_the_factory(self):
        # Not on the preserve list: a stale or hand-edited value on the live
        # CR is replaced on the next start, unlike aliasNameMapping.
        live = self._spec()
        live.defaultConfig = {
            **live.defaultConfig,
            "videoRegexes": [{"regex": "stale", "path": "stale"}],
            "videoIdRewriteOnRouteNamePrefix": ["stale-"],
        }
        result = generic_proxy_router_spec_diff(live, self._spec())
        assert result.defaultConfig["videoRegexes"] == async_video_regexes
        assert result.defaultConfig["videoIdRewriteOnRouteNamePrefix"] == [
            model_route_ingress_prefix
        ]


class TestGenericProxyRouterOverride:
    """``gateway_plugin.gpustack-generic-proxy-router.config``: the one block
    an operator may set on the router's deployment-level defaultConfig, the
    token measurement behind the LB plugin's contextTokens / hasImage group
    conditions."""

    ROUTER = "gpustack-generic-proxy-router"

    def _default_config(self, config):
        cfg = make_cfg("http://127.0.0.1:30080", {self.ROUTER: {"config": config}})
        return generic_proxy_router_plugin(cfg=cfg)[1].defaultConfig

    def test_no_config_renders_no_block(self):
        # Absent leaves the plugin's defaults, which is measurement ON: a
        # route's contextTokens / hasImage group works with nothing set here.
        # The block is only for tuning or turning it off.
        assert "tokenEstimation" not in self._default_config({})

    def test_the_mcp_block_keeps_the_operator_token_estimation(self):
        # Both keys live in the one deployment-level config, so a match rule
        # cannot drop one while carrying the other.
        cfg = make_cfg(
            "http://127.0.0.1:30080",
            {self.ROUTER: {"config": {"tokenEstimation": {"encoding": "o200k_base"}}}},
        )

        spec = generic_proxy_router_plugin(cfg=cfg)[1]

        assert spec.matchRules == []
        assert spec.defaultConfig["mcp"]["hubPath"] == MCP_HUB_PATH
        assert spec.defaultConfig["tokenEstimation"] == {"encoding": "o200k_base"}

    def test_an_empty_block_is_the_plugin_default_spelt_out(self):
        # Renders as {}, which the plugin reads the same as absent: on with
        # its defaults. Kept distinct from "not configured" so a reconcile
        # never flips an operator's explicit block.
        block = self._default_config({"tokenEstimation": {}})["tokenEstimation"]
        assert block == {}

    @pytest.mark.parametrize(
        "config, rendered",
        [
            ({"tokenEstimation": None}, None),
            ({"tokenEstimation": {"encoding": None}}, {"encoding": None}),
        ],
    )
    def test_the_off_switch_reaches_the_plugin_as_a_null(self, config, rendered):
        # Both spellings are the plugin's off switch. A null must survive the
        # render: dropped, it would read as "unset", which is measurement on.
        assert self._default_config(config)["tokenEstimation"] == rendered

    def test_encoding_set_leaves_no_null_behind(self):
        # Unset keys stay out of the block; only an explicit null is one.
        block = self._default_config({"tokenEstimation": {"ratio": 1.2}})[
            "tokenEstimation"
        ]
        assert block == {"ratio": 1.2}

    def test_the_block_rides_into_default_config_under_the_plugin_key(self):
        # Operator YAML writes the plugin's own camelCase names; the snake_case
        # aliases are accepted too. None keys stay out so the plugin default
        # governs rather than an explicit null.
        default_config = self._default_config(
            {
                "tokenEstimation": {
                    "bufferPathDriven": True,
                    "ratio": 1.1,
                    "maxBodyBytes": 2097152,
                }
            }
        )
        assert default_config["tokenEstimation"] == {
            "bufferPathDriven": True,
            "ratio": 1.1,
            "maxBodyBytes": 2097152,
        }

    @pytest.mark.parametrize(
        "bad",
        [
            {"enableOnPathSuffix": ["/v1/x"]},
            {"tokenEstimation": {"ratio": 0}},
            {"tokenEstimation": {"ratio": -1}},
            # YAML's ``.inf`` parses as a float; a non-finite ratio must not
            # reach the CR.
            {"tokenEstimation": {"ratio": float("inf")}},
            {"tokenEstimation": {"encoding": "cl100k_base"}},
            {"tokenEstimation": {"maxBodyBytes": 0}},
            {"tokenEstimation": {"bufferPathDriven": "yes"}},
            {"tokenEstimation": {"unknownKnob": 1}},
        ],
    )
    def test_unknown_or_invalid_fields_fail_loudly(self, bad):
        # Mirrors the plugin's own parse errors; a typo'd knob must not be
        # ignored into "measurement off".
        with pytest.raises(ValueError):
            self._default_config(bad)

    def test_invalid_fields_error_carries_no_rejected_values(self):
        # Startup logs the exception with its chain, and the pydantic error
        # embeds the rejected input: only the field locations survive into
        # the raised error, and the pydantic error is not its cause.
        with pytest.raises(ValueError) as excinfo:
            generic_proxy_router_override(
                make_cfg(
                    "http://127.0.0.1:30080",
                    {
                        self.ROUTER: {
                            "config": {"tokenEstimation": {"encoding": "cl100k_base"}}
                        }
                    },
                )
            )
        assert excinfo.value.__cause__ is None
        assert "cl100k_base" not in str(excinfo.value)
        assert "tokenEstimation.encoding" in str(excinfo.value)

    def test_a_none_cfg_and_a_cfg_without_the_entry_agree(self):
        # Both are "unset": nothing rendered, and the plugin's default (on)
        # governs -- not an explicit null, which would turn it off.
        assert token_estimation_config(None) == {}
        assert token_estimation_config(make_cfg("http://127.0.0.1:30080")) == {}
        assert generic_proxy_router_override(None).token_estimation is None
        assert token_estimation_config(
            make_cfg(
                "http://127.0.0.1:30080",
                {self.ROUTER: {"config": {"tokenEstimation": None}}},
            )
        ) == {"tokenEstimation": None}


class TestDeprecatedGatewayEnvs:
    """The two settings that predate ``gateway_plugin`` still work.

    Dropping them outright would have failed silently rather than loudly: a
    deployment that had raised the ext-auth timeout would quietly get the stock
    one, and one that had added a content type would quietly stop metering it --
    which surfaces as a wrong bill, not an error.
    """

    def test_the_old_env_supplies_the_default(self, monkeypatch):
        monkeypatch.setenv("GPUSTACK_HIGRESS_EXT_AUTH_TIMEOUT_MS", "60000")
        monkeypatch.setenv(
            "GPUSTACK_GATEWAY_AI_STATISTICS_PLUGIN_CONTENT_TYPES",
            "application/json, text/plain",
        )

        cfg = make_cfg("http://127.0.0.1")

        assert ext_auth_override(cfg).authz.timeout == 60000
        assert ai_statistics_override(cfg).enable_content_types == [
            "application/json",
            "text/plain",
        ]

    def test_the_config_file_wins_over_the_old_env(self, monkeypatch):
        monkeypatch.setenv("GPUSTACK_HIGRESS_EXT_AUTH_TIMEOUT_MS", "60000")

        cfg = make_cfg(
            "http://127.0.0.1",
            {"gpustack-ext-auth": {"config": {"authz": {"timeout": 5000}}}},
        )

        assert ext_auth_override(cfg).authz.timeout == 5000

    def test_an_unparseable_old_env_falls_back_rather_than_failing(self, monkeypatch):
        """It governs a running gateway, so a bad value is worth a log line and
        the stock default -- not a server that refuses to start."""
        monkeypatch.setenv("GPUSTACK_HIGRESS_EXT_AUTH_TIMEOUT_MS", "not-a-number")

        assert ext_auth_override(make_cfg("http://127.0.0.1")).authz.timeout == 30000

    def test_the_deprecation_is_warned_once_not_per_render(self, monkeypatch, caplog):
        """It is read from a pydantic ``default_factory``, so it runs every time
        the plugin config is rendered -- which the reconciler does on a timer."""
        from gpustack import envs

        monkeypatch.setattr(envs, "_warned_deprecated_envs", set())
        monkeypatch.setenv("GPUSTACK_HIGRESS_EXT_AUTH_TIMEOUT_MS", "60000")
        cfg = make_cfg("http://127.0.0.1")

        with caplog.at_level(logging.WARNING, logger="gpustack.envs"):
            for _ in range(3):
                ext_auth_override(cfg)

        assert caplog.text.count("is deprecated") == 1
