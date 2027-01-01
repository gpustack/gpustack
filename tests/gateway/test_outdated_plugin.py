"""The server says at its start when the gateway's plugins are too old for it."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gpustack import gateway
from gpustack.config.config import Config, GatewayPluginEntry
from gpustack.gateway import plugins
from gpustack.gateway.plugins import HigressPlugin
from gpustack.schemas.config import GatewayModeEnum

TOKEN_USAGE = "gpustack-token-usage"
LB = "gpustack-lb"


def _start(monkeypatch, bundled, published=None, entries=None):
    """Start with the plugins of ``bundled``, name to version, of which the server
    publishes ``published``, or all."""
    monkeypatch.setattr(
        plugins, "supported_plugins", [HigressPlugin(*item) for item in bundled.items()]
    )
    cfg = SimpleNamespace(
        gateway_mode=GatewayModeEnum.external,
        gateway_namespace="higress-system",
        gateway_plugin=entries or {},
        server_role=lambda: Config.ServerRole.WORKER,
    )
    specs = [
        (name, SimpleNamespace(**plugins.plugin_spec_overrides(name, cfg=cfg)))
        for name in (bundled if published is None else published)
    ]
    for name in (
        "init_async_k8s_config",
        "wait_for_apiserver_ready",
        "validate_ai_statistics_plugin_content_types",
        "get_async_k8s_config",
        "ext_auth_plugin",
        "ai_statistics_plugin",
        "generic_proxy_router_plugin",
        "ai_proxy_plugin",
        "model_pre_route_plugin",
    ):
        monkeypatch.setattr(gateway, name, MagicMock(return_value=("p", MagicMock())))
    # Plugins of routes, like the one for load balancing, join the list here.
    monkeypatch.setattr(
        gateway,
        "_append_route_plugin_entries",
        lambda _, plugin_list: plugin_list.extend(specs) or {},
    )
    monkeypatch.setattr(gateway.k8s_client, "ApiClient", MagicMock())
    for name in (
        "ensure_tls_secret",
        "ensure_mcp_resources",
        "ensure_gateway_timeout",
        "ensure_ingress_resources",
        "ensure_wasm_plugin",
        "ensure_internal_headers_filter",
    ):
        monkeypatch.setattr(gateway, name, AsyncMock())
    gateway.initialize_gateway(cfg)


def _errors(caplog):
    return [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]


@pytest.mark.parametrize(
    "plugin, bundled, minimum, effect",
    [
        (TOKEN_USAGE, "1.6.0", "1.9.0", "503 (gateway_not_ready)"),
        (TOKEN_USAGE, "1.8.0", "1.9.0", "API key attribution"),
        (LB, "0.4.1", "0.5.0", "cannot scale"),
        ("ai-data-masking", "2.0.3-patched1", "2.0.3-patched2", "hang"),
    ],
)
def test_a_plugin_that_is_too_old_is_named_with_all_versions(
    monkeypatch, caplog, plugin, bundled, minimum, effect
):
    monkeypatch.setattr("gpustack.__version__", "v2.4.0")
    monkeypatch.setattr(plugins, "package_version", lambda _: "0.6.1")
    _start(monkeypatch, {plugin: bundled})
    (message,) = _errors(caplog)
    for part in (f"{plugin} {bundled}", "0.6.1", "GPUStack v2.4.0", minimum, effect):
        assert part in message


def test_every_plugin_that_is_too_old_is_named(monkeypatch, caplog):
    monkeypatch.setattr(plugins, "package_version", lambda _: "0.7.0")
    _start(monkeypatch, {TOKEN_USAGE: "1.6.0", LB: "0.4.1", "transformer": "2.0.0"})
    assert len(_errors(caplog)) == 2


@pytest.mark.parametrize(
    "bundled, settings",
    [
        ({TOKEN_USAGE: "1.9.0", LB: "0.5.0"}, {}),
        ({TOKEN_USAGE: "1.10.0"}, {}),
        ({"ai-data-masking": "2.0.3-patched10"}, {}),
        ({"ai-data-masking": "2.0.4"}, {}),
        # This server does not use it, like one that is only a Worker's gateway.
        ({TOKEN_USAGE: "1.6.0"}, {"published": []}),
        (
            {TOKEN_USAGE: "1.6.0"},
            {"entries": {TOKEN_USAGE: GatewayPluginEntry(url="file:///own.wasm")}},
        ),
    ],
)
def test_nothing_is_said_when_it_fits_or_is_not_known(
    monkeypatch, caplog, bundled, settings
):
    _start(monkeypatch, bundled, **settings)
    assert _errors(caplog) == []


def test_the_lowest_versions_are_of_plugins_that_exist():
    # A name that is spelled differently would never be compared.
    assert set(plugins.MIN_PLUGIN_VERSIONS) <= {
        p.name for p in plugins.supported_plugins
    }
