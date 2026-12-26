"""The MCP server controller's gateway write ordering.

Two properties matter more than the writes themselves. A live server's
credential-injecting mcp-provider rule must exist before its Ingress does,
because the Ingress is what exposes the route and the provider rule is what
stops the caller's GPUStack key from reaching the external MCP server. And a
disabled or deleted server loses its Ingress before it loses the rule, for the
same reason in reverse: while the route is still landing, the rule is still
guarding it.
"""

from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gpustack.schemas.config import GatewayModeEnum
from gpustack.schemas.mcp_servers import McpServerStateEnum
from gpustack.server.mcp_server_controller import McpServerController


def _server(**overrides):
    fields = {
        "id": 7,
        "owner_principal_id": 1,
        "slug": "docs",
        "endpoint_url": "https://mcp.example.com/mcp",
        "transport": "streamable_http",
        "upstream_path": None,
        "auth": None,
        "enabled": True,
        "state": McpServerStateEnum.READY,
        "state_message": None,
        "deleted_at": None,
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _controller():
    cfg = MagicMock()
    cfg.gateway_mode = GatewayModeEnum.external
    cfg.gateway_namespace = "higress-system"
    cfg.gateway_plugin = {}
    cfg.gateway_plugin_server_url = None
    cfg.get_namespace.return_value = "default"
    controller = McpServerController(cfg)
    controller._networking_api = MagicMock()
    controller._extensions_api = MagicMock()
    controller._higress_api = MagicMock()
    return controller


@pytest.mark.asyncio
async def test_a_live_server_writes_its_provider_rule_before_its_ingress(
    monkeypatch,
):
    calls = []
    controller = _controller()

    async def _ingress(**kwargs):
        calls.append("ingress")

    async def _registries(servers):
        calls.append("registries")

    async def _provider(server):
        calls.append("provider")

    monkeypatch.setattr(
        "gpustack.server.mcp_server_controller.ensure_mcp_server_ingress", _ingress
    )
    controller._ensure_registries_for_servers = _registries
    controller._ensure_mcp_provider_rules_for_server = _provider
    controller._owner_name = AsyncMock(return_value="default")

    await controller._reconcile_live_server(_server())

    assert calls == ["registries", "provider", "ingress"]


@pytest.mark.asyncio
async def test_a_provider_failure_never_exposes_the_ingress(monkeypatch):
    calls = []
    controller = _controller()

    async def _ingress(**kwargs):
        calls.append("ingress")

    async def _registries(servers):
        calls.append("registries")

    async def _provider(server):
        raise RuntimeError("wasm unavailable")

    async def _mark_state(server, state, message):
        calls.append(("state", state))

    monkeypatch.setattr(
        "gpustack.server.mcp_server_controller.ensure_mcp_server_ingress", _ingress
    )
    controller._ensure_registries_for_servers = _registries
    controller._ensure_mcp_provider_rules_for_server = _provider
    controller._mark_state = _mark_state
    controller._owner_name = AsyncMock(return_value="default")

    await controller._reconcile_live_server(_server())

    assert "ingress" not in calls
    assert calls[-1] == ("state", McpServerStateEnum.ERROR)


@pytest.mark.asyncio
async def test_a_deleted_server_loses_its_ingress_before_its_rule(monkeypatch):
    calls = []
    controller = _controller()

    async def _bridge(**kwargs):
        calls.append("registry")

    async def _prune(server_id):
        calls.append("provider")

    monkeypatch.setattr(
        "gpustack.server.mcp_server_controller.ensure_mcp_bridge", _bridge
    )
    controller._prune_mcp_provider_rule = _prune
    controller._networking_api.delete_namespaced_ingress = AsyncMock(
        side_effect=lambda **kwargs: calls.append("ingress")
    )

    await controller._reconcile_deleted_server(7)

    assert calls.index("ingress") < calls.index("provider")


@pytest.mark.asyncio
async def test_the_provider_rules_carry_auth_and_tools(monkeypatch):
    controller = _controller()
    captured = {}

    async def _ensure_wasm_plugin(**kwargs):
        captured["name"] = kwargs["name"]
        captured["spec"] = kwargs["spec_diff"](None)

    monkeypatch.setattr(
        "gpustack.server.mcp_server_controller.ensure_wasm_plugin",
        _ensure_wasm_plugin,
    )
    controller._mcp_provider_tools = AsyncMock(
        return_value=[{"name": "weather", "enabled": True, "policy": "authed"}]
    )

    await controller._ensure_mcp_provider_rules(
        [_server(auth={"type": "bearer", "token": "upstream"})]
    )

    assert captured["name"] == "gpustack-mcp-provider"
    rule = captured["spec"].matchRules[0]
    assert rule.ingress == ["default/mcp-server-7"]
    assert rule.config["auth"] == {"type": "bearer", "token": "upstream"}
    assert rule.config["tools"] == [
        {"name": "weather", "enabled": True, "policy": "authed"}
    ]


@pytest.mark.asyncio
async def test_a_server_without_a_credential_renders_an_explicit_none(
    monkeypatch,
):
    controller = _controller()
    captured = {}

    async def _ensure_wasm_plugin(**kwargs):
        captured["spec"] = kwargs["spec_diff"](None)

    monkeypatch.setattr(
        "gpustack.server.mcp_server_controller.ensure_wasm_plugin",
        _ensure_wasm_plugin,
    )
    controller._mcp_provider_tools = AsyncMock(return_value=[])

    await controller._ensure_mcp_provider_rules([_server()])

    assert captured["spec"].matchRules[0].config["auth"] == {"type": "none"}


@pytest.mark.asyncio
async def test_the_hub_ingress_is_ensured_with_the_control_plane_destination(
    monkeypatch,
):
    controller = _controller()
    controller._config.gateway_ingress_class = "higress"
    captured = {}

    async def _ensure_hub_ingress(**kwargs):
        captured.update(kwargs)

    registry = SimpleNamespace(get_service_name_with_port=lambda: "gpustack.static:80")
    monkeypatch.setattr(
        "gpustack.server.mcp_server_controller.ensure_mcp_hub_ingress",
        _ensure_hub_ingress,
    )
    monkeypatch.setattr(
        "gpustack.server.mcp_server_controller.get_gpustack_higress_registry",
        lambda cfg: registry,
    )

    await controller._ensure_hub_ingress()

    assert captured == {
        "ingress_name": "mcp-server-hub-mcp",
        "ingress_class_name": "higress",
        "namespace": "default",
        "destination": "gpustack.static:80",
        "networking_api": controller._networking_api,
    }


@pytest.mark.asyncio
async def test_orphan_cleanup_keeps_the_hub_ingress(monkeypatch):
    """The hub ingress shares the ``mcp-server-`` cleanup prefix but has no
    server row, so it must be named in the expected set or every resync
    deletes it."""
    controller = _controller()
    captured = {}

    async def _cleanup(**kwargs):
        captured.update(kwargs)

    async def _no_registries():
        return None

    @asynccontextmanager
    async def _fake_session():
        yield SimpleNamespace()

    monkeypatch.setattr(
        "gpustack.server.mcp_server_controller.async_session",
        lambda: _fake_session(),
    )
    monkeypatch.setattr(
        "gpustack.server.mcp_server_controller.cleanup_mcp_server_ingresses",
        _cleanup,
    )
    monkeypatch.setattr(
        "gpustack.server.mcp_server_controller.McpServer.all_by_fields",
        AsyncMock(return_value=[]),
    )
    controller._ensure_registries = _no_registries
    controller._ensure_mcp_provider_rules = AsyncMock()

    await controller._cleanup_orphan_gateway_artifacts()

    assert captured["expected_names"] == ["mcp-server-hub-mcp"]
