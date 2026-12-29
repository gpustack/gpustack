"""The MCP server controller's level-based reconcile.

Two properties matter more than the writes themselves. A live server's
credential-injecting mcp-provider rule must exist before its Ingress does,
because the Ingress is what exposes the route and the provider rule is what
stops the caller's GPUStack key from reaching the external MCP server. And a
retired server's Ingress must be gone before its rule is: while the route is
still landing, a strip-and-deny placeholder stands in for the rule. Every
round reads the gateway first and writes in that order, so a disabled row
rebuilt by another server's round never loses its rule while its Ingress is
still listed.
"""

import asyncio
import copy
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from packaging.version import Version

from gpustack.gateway import delegated_mcp_provider_rule, get_gpustack_higress_registry
from gpustack.schemas.config import GatewayModeEnum
from gpustack.schemas.mcp_servers import (
    McpServerAuthzEnum,
    McpServerStateEnum,
    McpServerStatusEnum,
    McpServerStatusReasonEnum,
)
from gpustack.server import mcp_server_controller
from gpustack.server.mcp_server_controller import McpServerController


def _bare(qualified):
    """The Ingress name out of a CR rule key, which may carry a namespace."""
    return qualified.rsplit("/", 1)[-1]


def _server(**overrides):
    fields = {
        "id": 7,
        "owner_principal_id": 1,
        "slug": "docs",
        "endpoint_url": "https://mcp.example.com/mcp",
        "transport": "streamable_http",
        "auth": None,
        "authz": McpServerAuthzEnum.GOVERNED,
        "state": McpServerStateEnum.ENABLED,
        "status": McpServerStatusEnum.PROGRESSING,
        "status_reason": McpServerStatusReasonEnum.ROUTE_PENDING,
        "status_message": None,
        "last_synced_at": datetime.now(timezone.utc).replace(tzinfo=None),
        "deleted_at": None,
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _helper():
    return _server(
        id=8,
        slug="gpustack-helper",
        endpoint_url="https://gpustack.example.com/mcp",
        builtin=True,
        authz=McpServerAuthzEnum.DELEGATED,
    )


def _disabled(server_id=9, **overrides):
    fields = {
        "state": McpServerStateEnum.DISABLED,
        "status": McpServerStatusEnum.DISABLED,
    }
    fields.update(overrides)
    return _server(id=server_id, **fields)


def _controller():
    cfg = MagicMock()
    cfg.gateway_mode = GatewayModeEnum.external
    cfg.gateway_namespace = "higress-system"
    cfg.gateway_plugin = {}
    cfg.gateway_plugin_server_url = None
    cfg.service_discovery_name = "gpustack"
    cfg.get_api_port.return_value = 8080
    cfg.get_advertise_address.return_value = "10.0.0.1"
    cfg.get_namespace.return_value = "default"
    controller = McpServerController(cfg)
    controller._networking_api = MagicMock()
    controller._extensions_api = MagicMock()
    controller._higress_api = MagicMock()
    # Owner names come from the database; the tests only need a stable one.
    controller._owner_name = AsyncMock(return_value="default")
    controller._mcp_provider_tools = AsyncMock(return_value=[])
    controller._mark_status = AsyncMock()
    return controller


class _FakeGateway:
    """The gateway as the controller's primitives see it.

    Stands in for the API server behind the five primitives the phases call,
    which are patched to call into it, so the phases run through their real
    control flow with every write recorded in order. ``fail`` names the
    primitive whose call raises instead.
    """

    def __init__(self, ingresses=()):
        self.ingresses = list(ingresses)
        self.spec = None
        self.registries = None
        self.calls = []
        self.fail = set()

    def _maybe_fail(self, step):
        if step in self.fail or step.split(":")[0] in self.fail:
            raise RuntimeError(f"{step} unavailable")

    def _write(self, call, step):
        """Record a write that went through; a refused one is not a write."""
        self._maybe_fail(step)
        self.calls.append(call)

    def install(self, monkeypatch, controller):
        gateway = self

        async def _list(namespace, networking_api):
            gateway.calls.append(("list",))
            gateway._maybe_fail("list")
            return sorted(gateway.ingresses)

        async def _ensure_plugin(api, name, namespace, spec_diff):
            gateway._write(("cr",), "cr")
            gateway.spec = spec_diff(copy.deepcopy(gateway.spec))

        async def _registries(servers, namespace, higress_api):
            gateway._write(("registries",), "registries")
            gateway.registries = sorted(server.id for server in servers)

        async def _ingress(**kwargs):
            name = kwargs["ingress_name"]
            gateway._write(("ingress", name), "ingress:" + name)
            if name not in gateway.ingresses:
                gateway.ingresses.append(name)

        async def _cleanup(namespace, expected_names, networking_api):
            deleted = [name for name in gateway.ingresses if name not in expected_names]
            for name in deleted:
                gateway.calls.append(("delete", name))
            gateway.ingresses = [
                name for name in gateway.ingresses if name in expected_names
            ]
            return deleted

        monkeypatch.setattr(mcp_server_controller, "list_mcp_server_ingresses", _list)
        monkeypatch.setattr(mcp_server_controller, "ensure_wasm_plugin", _ensure_plugin)
        monkeypatch.setattr(
            mcp_server_controller, "ensure_mcp_server_registries", _registries
        )
        monkeypatch.setattr(
            mcp_server_controller, "ensure_mcp_server_ingress", _ingress
        )
        monkeypatch.setattr(
            mcp_server_controller, "cleanup_mcp_server_ingresses", _cleanup
        )
        controller._read_provider_plugin = AsyncMock(side_effect=lambda: gateway.spec)
        return self

    def writes(self):
        """The writes that went through, in order; reads left out."""
        return [call for call in self.calls if call[0] != "list"]

    def rules(self):
        """The CR's rules by bare Ingress name."""
        if self.spec is None:
            return {}
        return {
            _bare(rule.ingress[0]): dict(rule.config) for rule in self.spec.matchRules
        }


async def _round(monkeypatch, controller, gateway, rows):
    @asynccontextmanager
    async def _fake_session():
        yield SimpleNamespace()

    monkeypatch.setattr(mcp_server_controller, "async_session", lambda: _fake_session())
    monkeypatch.setattr(
        mcp_server_controller.McpServer, "all_by_fields", AsyncMock(return_value=rows)
    )
    await controller._reconcile_all()


def _statuses(controller):
    return [
        (call.args[0].id, call.args[1], call.args[3])
        for call in controller._mark_status.await_args_list
    ]


def _live_rule():
    """A governed server's rule for the default ``_server`` fixture."""
    return {"auth": {"type": "none"}, "tools": [], "upstream_path": "/mcp"}


def _capture_specs_by_name(captured):
    """Record each plugin CR's spec under its resource name."""

    async def _ensure_wasm_plugin(**kwargs):
        current = captured.get(("current", kwargs["name"]))
        captured[kwargs["name"]] = kwargs["spec_diff"](current)

    return _ensure_wasm_plugin


@pytest.mark.asyncio
async def test_a_round_writes_the_rules_before_any_ingress(monkeypatch):
    """The provider CR is the first write and the Ingress the last: an Ingress
    whose rule is not yet in place would forward the caller's GPUStack key to
    the external MCP server. The registry sits between them, as the backend
    the Ingress routes to."""
    controller = _controller()
    gateway = _FakeGateway().install(monkeypatch, controller)

    await _round(monkeypatch, controller, gateway, [_server()])

    assert gateway.writes() == [
        ("cr",),
        ("registries",),
        ("ingress", "mcp-server-7"),
    ]
    assert gateway.rules() == {"mcp-server-7": _live_rule()}
    assert gateway.registries == [7]


@pytest.mark.asyncio
async def test_the_race_a_disabled_row_rebuilt_by_another_round_keeps_its_rule(
    monkeypatch,
):
    """Server 9 was disabled and its event is still queued; server 7's round
    reads the rows and sees 9 disabled. Its Ingress is still listed, so the
    CR written this round carries a strip-and-deny placeholder for 9 -- and it
    is written before 9's Ingress is deleted, so no request reaches the route
    while the plugin would be inert on it."""
    controller = _controller()
    gateway = _FakeGateway(ingresses=["mcp-server-9"]).install(monkeypatch, controller)

    await _round(monkeypatch, controller, gateway, [_server(), _disabled()])

    assert gateway.writes() == [
        ("cr",),
        ("registries",),
        ("ingress", "mcp-server-7"),
        ("delete", "mcp-server-9"),
    ]
    assert gateway.rules() == {
        "mcp-server-7": _live_rule(),
        # No upstream credential, the caller's stripped by default, and no
        # tools table: the route may still land, but it serves nothing.
        "mcp-server-9": {"auth": {"type": "none"}},
    }
    assert gateway.ingresses == ["mcp-server-7"]


@pytest.mark.asyncio
async def test_a_placeholder_outlives_its_ingress_by_one_round(monkeypatch):
    """Envoy applies a route removal asynchronously, so the round that sees
    the Ingress gone keeps the placeholder and the one after drops it."""
    controller = _controller()
    gateway = _FakeGateway(ingresses=["mcp-server-9"]).install(monkeypatch, controller)
    rows = [_server(), _disabled()]

    await _round(monkeypatch, controller, gateway, rows)
    assert "mcp-server-9" in gateway.rules()
    assert controller._placeholders == {"mcp-server-9": 1}

    # The Ingress is gone: the placeholder is kept for its grace round.
    await _round(monkeypatch, controller, gateway, rows)
    assert "mcp-server-9" in gateway.rules()
    assert controller._placeholders == {}

    # The round after drops it.
    await _round(monkeypatch, controller, gateway, rows)
    assert "mcp-server-9" not in gateway.rules()


@pytest.mark.asyncio
async def test_a_failed_delete_keeps_the_placeholder(monkeypatch):
    controller = _controller()
    gateway = _FakeGateway(ingresses=["mcp-server-9"]).install(monkeypatch, controller)
    rows = [_server(), _disabled()]
    await _round(monkeypatch, controller, gateway, rows)
    # The delete did not take: the Ingress is still listed next round.
    gateway.ingresses.append("mcp-server-9")

    await _round(monkeypatch, controller, gateway, rows)

    assert "mcp-server-9" in gateway.rules()
    assert controller._placeholders == {"mcp-server-9": 1}
    assert gateway.writes().count(("delete", "mcp-server-9")) == 2


@pytest.mark.asyncio
async def test_a_row_that_is_live_again_owes_no_placeholder(monkeypatch):
    controller = _controller()
    gateway = _FakeGateway(ingresses=["mcp-server-9"]).install(monkeypatch, controller)
    await _round(monkeypatch, controller, gateway, [_server(), _disabled()])
    assert controller._placeholders == {"mcp-server-9": 1}

    # The server is enabled again before its grace runs out: the live rule
    # replaces the placeholder and the memory is cleared.
    await _round(
        monkeypatch, controller, gateway, [_server(), _server(id=9, slug="nine")]
    )

    assert gateway.rules()["mcp-server-9"] == _live_rule()
    assert controller._placeholders == {}


@pytest.mark.asyncio
async def test_a_round_that_cannot_read_the_gateway_writes_nothing(monkeypatch):
    """Every write follows from what the round read. A failed read therefore
    means no CR write, no registry, no Ingress created or deleted, and no
    status change; the placeholder memory is left as it was."""
    controller = _controller()
    gateway = _FakeGateway(ingresses=["mcp-server-9"]).install(monkeypatch, controller)
    controller._placeholders = {"mcp-server-9": 1}
    gateway.fail.add("list")

    await _round(monkeypatch, controller, gateway, [_server(), _disabled()])

    assert gateway.calls == [("list",)]
    assert gateway.spec is None
    assert gateway.registries is None
    assert gateway.ingresses == ["mcp-server-9"]
    assert controller._placeholders == {"mcp-server-9": 1}
    controller._mark_status.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_failed_rule_write_touches_no_route(monkeypatch):
    """Without its rule an Ingress must neither appear nor disappear, so a
    failed CR write ends the round: every live row is recorded as failed and
    the next round, from actual state, tries again."""
    controller = _controller()
    gateway = _FakeGateway(ingresses=["mcp-server-9"]).install(monkeypatch, controller)
    gateway.fail.add("cr")

    await _round(monkeypatch, controller, gateway, [_server(), _disabled()])

    assert gateway.writes() == []
    assert gateway.ingresses == ["mcp-server-9"]
    assert controller._placeholders == {}
    assert _statuses(controller) == [
        (7, McpServerStatusEnum.ERROR, "gateway reconcile failed: cr unavailable"),
        (9, McpServerStatusEnum.DISABLED, None),
    ]


@pytest.mark.asyncio
async def test_a_failed_ingress_write_is_one_servers_alone(monkeypatch):
    """The CR was written for the whole fleet, so it stays consistent; the
    failed server keeps no route and is recorded as failed while the other's
    Ingress is written. The next round reads the actual Ingresses and writes
    the one that is still missing."""
    controller = _controller()
    gateway = _FakeGateway().install(monkeypatch, controller)
    rows = [_server(), _server(id=8, slug="eight")]
    gateway.fail.add("ingress:mcp-server-8")

    await _round(monkeypatch, controller, gateway, rows)

    assert gateway.writes() == [
        ("cr",),
        ("registries",),
        ("ingress", "mcp-server-7"),
    ]
    assert set(gateway.rules()) == {"mcp-server-7", "mcp-server-8"}
    assert _statuses(controller) == [
        (7, McpServerStatusEnum.READY, None),
        (
            8,
            McpServerStatusEnum.ERROR,
            "gateway reconcile failed: ingress:mcp-server-8 unavailable",
        ),
    ]

    gateway.fail.clear()
    controller._mark_status.reset_mock()
    await _round(monkeypatch, controller, gateway, rows)

    assert gateway.writes()[-1] == ("ingress", "mcp-server-8")
    assert gateway.ingresses == ["mcp-server-7", "mcp-server-8"]
    assert _statuses(controller) == [
        (7, McpServerStatusEnum.READY, None),
        (8, McpServerStatusEnum.READY, None),
    ]


@pytest.mark.asyncio
async def test_a_failed_registry_write_holds_the_ingresses_it_backs(monkeypatch):
    """A governed server's Ingress routes to its registry; with the bridge
    unwritable the Ingress waits and the server is recorded as failed. A
    delegated server is reached on the control plane's own registry, so its
    Ingress is still written."""
    controller = _controller()
    gateway = _FakeGateway().install(monkeypatch, controller)
    gateway.fail.add("registries")

    await _round(monkeypatch, controller, gateway, [_server(), _helper()])

    assert gateway.writes() == [
        ("cr",),
        ("ingress", "mcp-server-8"),
    ]
    assert _statuses(controller) == [
        (
            7,
            McpServerStatusEnum.ERROR,
            "gateway reconcile failed: registries unavailable",
        ),
        (8, McpServerStatusEnum.READY, None),
    ]


@pytest.mark.asyncio
async def test_an_orphan_ingress_with_no_row_is_retired_after_its_placeholder(
    monkeypatch,
):
    """A hard delete whose event was lost leaves the Ingress with no row at
    all. It is an orphan like a disabled one's: placeholder, then delete."""
    controller = _controller()
    gateway = _FakeGateway(ingresses=["mcp-server-70"]).install(monkeypatch, controller)

    await _round(monkeypatch, controller, gateway, [_server()])

    assert gateway.writes() == [
        ("cr",),
        ("registries",),
        ("ingress", "mcp-server-7"),
        ("delete", "mcp-server-70"),
    ]
    assert gateway.rules()["mcp-server-70"] == {"auth": {"type": "none"}}


@pytest.mark.asyncio
async def test_a_disabled_row_is_marked_disabled_and_its_ingress_retired(
    monkeypatch,
):
    controller = _controller()
    gateway = _FakeGateway(ingresses=["mcp-server-9"]).install(monkeypatch, controller)

    await _round(monkeypatch, controller, gateway, [_server(), _disabled()])

    assert gateway.ingresses == ["mcp-server-7"]
    assert _statuses(controller) == [
        (7, McpServerStatusEnum.READY, None),
        (9, McpServerStatusEnum.DISABLED, None),
    ]


@pytest.mark.asyncio
async def test_a_synced_server_becomes_ready_once_the_route_lands(monkeypatch):
    controller = _controller()
    gateway = _FakeGateway().install(monkeypatch, controller)

    await _round(monkeypatch, controller, gateway, [_server()])

    assert _statuses(controller) == [(7, McpServerStatusEnum.READY, None)]


@pytest.mark.asyncio
async def test_a_failed_sync_stays_an_error_after_the_route_lands(monkeypatch):
    controller = _controller()
    gateway = _FakeGateway().install(monkeypatch, controller)

    await _round(
        monkeypatch,
        controller,
        gateway,
        [
            _server(
                status=McpServerStatusEnum.ERROR,
                status_reason=McpServerStatusReasonEnum.SYNC_FAILED,
                status_message="down",
            )
        ],
    )

    assert _statuses(controller) == [(7, McpServerStatusEnum.ERROR, "down")]


@pytest.mark.asyncio
async def test_a_disabled_gateway_still_projects_the_sync_result(monkeypatch):
    """With no gateway there is no route to wait for, so a completed sync is
    the whole projection, and the gateway is not read at all."""
    controller = _controller()
    controller._disable_gateway = True
    gateway = _FakeGateway().install(monkeypatch, controller)

    await _round(monkeypatch, controller, gateway, [_server(), _disabled()])

    assert gateway.calls == []
    assert _statuses(controller) == [
        (7, McpServerStatusEnum.READY, None),
        (9, McpServerStatusEnum.DISABLED, None),
    ]


@pytest.mark.asyncio
async def test_many_events_run_one_round(monkeypatch):
    """Events only mark the fleet dirty. A burst before the round runs, or
    during it, is one round more, never one per event."""
    controller = _controller()
    rounds = []

    async def _reconcile_all():
        rounds.append("round")
        # One event landing during the first round, as a server write would;
        # it must earn exactly one more round, which then finds nothing.
        if len(rounds) == 1:
            controller._dirty.set()
        await asyncio.sleep(0)

    controller._reconcile_all = _reconcile_all

    async def _events():
        for _ in range(50):
            controller._dirty.set()
            yield
        await asyncio.sleep(3600)

    monkeypatch.setattr(
        mcp_server_controller.McpServer,
        "subscribe",
        classmethod(lambda cls, source: _events()),
    )
    monkeypatch.setattr(
        mcp_server_controller.envs, "GATEWAY_ROUTE_RESYNC_INTERVAL_SECONDS", 3600
    )

    task = asyncio.create_task(controller.start())
    for _ in range(20):
        await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    # The round up front, plus the one earned by the event set mid-round: the
    # other forty-nine coalesced into those.
    assert rounds == ["round", "round"]


@pytest.mark.asyncio
async def test_the_provider_rules_carry_auth_tools_and_upstream_path(monkeypatch):
    controller = _controller()
    captured = {}
    monkeypatch.setattr(
        "gpustack.server.mcp_server_controller.ensure_wasm_plugin",
        _capture_specs_by_name(captured),
    )
    controller._mcp_provider_tools = AsyncMock(
        return_value=[{"name": "weather", "enabled": True, "policy": "authed"}]
    )

    await controller._ensure_mcp_provider_rules(
        [_server(auth={"type": "bearer", "token": "upstream"})], []
    )

    rule = captured["gpustack-mcp-provider"].matchRules[0]
    assert rule.ingress == ["default/mcp-server-7"]
    assert rule.config["auth"] == {"type": "bearer", "token": "upstream"}
    assert rule.config["tools"] == [
        {"name": "weather", "enabled": True, "policy": "authed"}
    ]
    # The server's own endpoint path is the plugin's to apply once the route
    # is matched; the Ingress no longer carries a rewrite-target.
    assert rule.config["upstream_path"] == "/mcp"


@pytest.mark.asyncio
async def test_a_root_endpoint_rule_carries_no_upstream_path(monkeypatch):
    controller = _controller()
    captured = {}
    monkeypatch.setattr(
        "gpustack.server.mcp_server_controller.ensure_wasm_plugin",
        _capture_specs_by_name(captured),
    )
    controller._mcp_provider_tools = AsyncMock(return_value=[])

    await controller._ensure_mcp_provider_rules(
        [_server(endpoint_url="https://mcp.example.com")], []
    )

    assert "upstream_path" not in captured["gpustack-mcp-provider"].matchRules[0].config


@pytest.mark.asyncio
async def test_a_server_without_a_credential_renders_an_explicit_none(
    monkeypatch,
):
    controller = _controller()
    captured = {}
    monkeypatch.setattr(
        "gpustack.server.mcp_server_controller.ensure_wasm_plugin",
        _capture_specs_by_name(captured),
    )
    controller._mcp_provider_tools = AsyncMock(return_value=[])

    await controller._ensure_mcp_provider_rules([_server()], [])

    rule = captured["gpustack-mcp-provider"].matchRules[0]
    assert rule.config["auth"] == {"type": "none"}


@pytest.mark.asyncio
async def test_the_rule_keys_are_qualified_with_the_resource_namespace(monkeypatch):
    """Higress qualifies an Ingress name with its namespace when the Ingresses
    live outside the gateway's own; a rule keyed otherwise matches nothing,
    and a live rule and its placeholder spell the key the same way."""
    controller = _controller()
    captured = {}
    monkeypatch.setattr(
        "gpustack.server.mcp_server_controller.ensure_wasm_plugin",
        _capture_specs_by_name(captured),
    )
    controller._mcp_provider_tools = AsyncMock(return_value=[])

    await controller._ensure_mcp_provider_rules([_server()], ["mcp-server-9"])

    assert [rule.ingress for rule in captured["gpustack-mcp-provider"].matchRules] == [
        ["default/mcp-server-7"],
        ["default/mcp-server-9"],
    ]


@pytest.mark.asyncio
async def test_a_delegated_server_renders_against_the_control_plane(
    monkeypatch,
):
    """The helper is routed on its provider path to the control plane's
    internal address, the backend the mirror ingress already uses; its
    endpoint_url is the public URL and would loop back through the gateway.
    No registry of its own is written, and the Host header is left as the
    client sent it because the control plane checks it against its trusted
    hosts."""
    controller = _controller()
    captured = {}

    async def _ingress(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(
        "gpustack.server.mcp_server_controller.ensure_mcp_server_ingress", _ingress
    )
    controller._owner_name = AsyncMock(return_value="default")

    await controller._ensure_ingress(_helper())

    assert captured["public_path"] == "/mcp/default/gpustack-helper"
    assert captured["preserve_downstream_host"] is True
    assert captured["registry"] == get_gpustack_higress_registry(controller._config)
    assert "gpustack.example.com" not in captured["registry"].domain


@pytest.mark.asyncio
async def test_a_governed_server_keeps_its_own_registry_and_upstream_host(
    monkeypatch,
):
    controller = _controller()
    captured = {}

    async def _ingress(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(
        "gpustack.server.mcp_server_controller.ensure_mcp_server_ingress", _ingress
    )
    controller._owner_name = AsyncMock(return_value="default")

    await controller._ensure_ingress(_server())

    assert captured["registry"].domain == "mcp.example.com"
    assert captured["preserve_downstream_host"] is False
    assert captured["public_path"] == "/mcp/default/docs"


@pytest.mark.asyncio
async def test_a_delegated_rule_passes_the_credential_through_and_renders_no_tools(
    monkeypatch,
):
    controller = _controller()
    captured = {}
    monkeypatch.setattr(
        "gpustack.server.mcp_server_controller.ensure_wasm_plugin",
        _capture_specs_by_name(captured),
    )
    controller._mcp_provider_tools = AsyncMock()

    await controller._ensure_mcp_provider_rules([_helper()], [])

    rule = captured["gpustack-mcp-provider"].matchRules[0]
    assert rule.ingress == ["default/mcp-server-8"]
    # The delegated form plus the server's own endpoint path, which the
    # plugin applies the same way for a delegated server as for a governed one.
    assert rule.config == {
        **delegated_mcp_provider_rule(),
        "upstream_path": "/mcp",
    }
    assert "tools" not in rule.config
    controller._mcp_provider_tools.assert_not_awaited()


@pytest.mark.asyncio
async def test_an_older_release_leaves_the_helper_inert_and_warns_once(
    monkeypatch, caplog
):
    """The two pass-through fields name a plugin behaviour the bundled release
    may not carry. On a release that predates it the helper's rule is the bare
    form -- the credential stripped, every tool denied -- with the endpoint
    path still applied, and the reconcile says so once, not once per server."""
    controller = _controller()
    captured = {}
    monkeypatch.setattr(
        "gpustack.server.mcp_server_controller.ensure_wasm_plugin",
        _capture_specs_by_name(captured),
    )
    monkeypatch.setattr("gpustack.gateway.plugins.plugin_release", Version("0.7.1"))
    controller._mcp_provider_tools = AsyncMock(return_value=[])

    with caplog.at_level(logging.WARNING, logger="gpustack.gateway.plugins"):
        await controller._ensure_mcp_provider_rules([_helper(), _server()], [])

    by_ingress = {
        rule.ingress[0]: rule.config
        for rule in captured["gpustack-mcp-provider"].matchRules
    }
    assert by_ingress["default/mcp-server-8"] == {
        "auth": {"type": "none"},
        "upstream_path": "/mcp",
    }
    # The gate is the delegated form's alone; a governed rule is untouched.
    assert "tools" in by_ingress["default/mcp-server-7"]
    warnings = [
        r.getMessage()
        for r in caplog.records
        if r.levelno == logging.WARNING
        and "delegated MCP pass-through" in r.getMessage()
    ]
    assert len(warnings) == 1
