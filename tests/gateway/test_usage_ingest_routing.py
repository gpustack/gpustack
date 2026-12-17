import pytest
from kubernetes.client.rest import ApiException
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from gpustack.config.config import Config
from gpustack.gateway import (
    USAGE_INGEST_REGISTRY_NAME,
    ensure_mcp_resources,
    get_usage_ingest_registry,
    mcp_registry_port,
    token_usage_plugin,
)
from gpustack.gateway.client.networking_higress_io_v1_api import (
    McpBridge,
    McpBridgeRegistry,
    McpBridgeSpec,
)
from gpustack.schemas.config import GatewayModeEnum


def _cfg(tmp_path, **overrides):
    values = {
        "data_dir": str(tmp_path / "data"),
        "gateway_mode": GatewayModeEnum.embedded,
        "disable_builtin_observability": True,
        "usage_ingest_port": 30081,
    }
    values.update(overrides)
    return Config(**values)


def _role_cfg(gateway_mode, disable_usage_ingest, role=Config.ServerRole.SERVER):
    """``Config`` refuses to construct for gateway modes that need a cluster,
    so the predicate is exercised on an object with just its inputs."""
    return SimpleNamespace(
        gateway_mode=gateway_mode,
        disable_usage_ingest=disable_usage_ingest,
        usage_ingest_address=None,
        usage_ingest_port=30081,
        server_role=lambda: role,
    )


def test_usage_ingest_enabled_for_embedded_loopback_or_a_named_remote(tmp_path):
    assert _cfg(tmp_path).usage_ingest_enabled() is True
    assert _cfg(tmp_path, disable_usage_ingest=True).usage_ingest_enabled() is False
    assert (
        Config.usage_ingest_enabled(_role_cfg(GatewayModeEnum.external, False)) is False
    )
    remote = _role_cfg(GatewayModeEnum.incluster, False)
    remote.usage_ingest_address = "gpustack-usage-ingest.ns.svc:30081"
    assert Config.usage_ingest_enabled(remote) is True
    assert Config.usage_ingest_endpoint(remote) == "gpustack-usage-ingest.ns.svc:30081"
    assert Config.usage_ingest_endpoint(_cfg(tmp_path)) == "127.0.0.1:30081"
    assert (
        Config.usage_ingest_enabled(_role_cfg(GatewayModeEnum.disabled, False)) is False
    )
    worker = _role_cfg(GatewayModeEnum.embedded, False, Config.ServerRole.WORKER)
    assert Config.usage_ingest_enabled(worker) is False


@pytest.mark.parametrize(
    ("gateway_mode", "disable_usage_ingest", "expect_ingest"),
    [
        (GatewayModeEnum.embedded, False, True),
        (GatewayModeEnum.embedded, True, False),
        (GatewayModeEnum.external, False, False),
    ],
)
def test_token_usage_plugin_targets_ingest_service_only_when_enabled(
    monkeypatch, gateway_mode, disable_usage_ingest, expect_ingest
):
    api_registry = McpBridgeRegistry(
        type="static",
        name="gpustack",
        port=80,
        protocol="http",
        domain="127.0.0.1:30080",
    )
    monkeypatch.setattr(
        "gpustack.gateway.get_gpustack_higress_registry", lambda cfg: api_registry
    )
    cfg = MagicMock()
    cfg.gateway_mode = gateway_mode
    cfg.disable_usage_ingest = disable_usage_ingest
    cfg.usage_ingest_port = 30081
    cfg.usage_ingest_address = None
    cfg.gateway_plugin = {}
    # The real predicate and endpoint, bound to a stand-in that only carries
    # their inputs.
    for name in ("usage_ingest_enabled", "usage_ingest_endpoint"):
        setattr(
            cfg,
            name,
            getattr(Config, name).__get__(
                _role_cfg(gateway_mode, disable_usage_ingest)
            ),
        )

    _, spec = token_usage_plugin(cfg)

    endpoint = spec.defaultConfig["endpoint"]
    assert endpoint["path"] == "/v2/usage/gateway-metrics"
    if expect_ingest:
        assert endpoint["service_name"] == f"{USAGE_INGEST_REGISTRY_NAME}.static"
        assert endpoint["service_port"] == mcp_registry_port
        registry = get_usage_ingest_registry(cfg)
        assert registry.name == USAGE_INGEST_REGISTRY_NAME
        assert registry.type == "static"
        assert registry.domain == "127.0.0.1:30081"
    else:
        assert endpoint["service_name"] == api_registry.get_service_name()
        assert endpoint["service_port"] == api_registry.port


def test_token_usage_plugin_targets_a_named_remote_ingest_service(monkeypatch):
    """Outside the embedded gateway the ingest service is a deployment the
    operator names with ``host:port``. A static registry only accepts an
    ``ip:port`` domain -- Higress refuses a hostname and every report then
    fails to dispatch -- so the service is a dns registry: the host in
    ``domain`` and the real port as the registry's, and the plugin's,
    port."""
    api_registry = McpBridgeRegistry(
        type="dns",
        name="gpustack",
        port=30080,
        protocol="http",
        domain="gpustack.ns.svc",
    )
    monkeypatch.setattr(
        "gpustack.gateway.get_gpustack_higress_registry", lambda cfg: api_registry
    )
    remote = _role_cfg(GatewayModeEnum.incluster, False)
    remote.usage_ingest_address = "gpustack-usage-ingest.ns.svc:30081"
    cfg = MagicMock()
    cfg.gateway_mode = remote.gateway_mode
    cfg.disable_usage_ingest = False
    cfg.usage_ingest_address = remote.usage_ingest_address
    cfg.usage_ingest_port = 30081
    cfg.gateway_plugin = {}
    for name in ("usage_ingest_enabled", "usage_ingest_endpoint"):
        setattr(cfg, name, getattr(Config, name).__get__(remote))

    _, spec = token_usage_plugin(cfg)

    assert spec.defaultConfig["endpoint"]["service_name"] == (
        f"{USAGE_INGEST_REGISTRY_NAME}.dns"
    )
    assert spec.defaultConfig["endpoint"]["service_port"] == 30081
    registry = get_usage_ingest_registry(cfg)
    assert (registry.type, registry.domain, registry.port) == (
        "dns",
        "gpustack-usage-ingest.ns.svc",
        30081,
    )


@pytest.mark.parametrize(
    "mode, address, expected",
    [
        # An IP literal resolves without DNS: static, port 80, real address in
        # the domain -- whatever the gateway mode.
        (
            GatewayModeEnum.external,
            "10.0.0.5:30081",
            ("static", "10.0.0.5:30081", 80),
        ),
        (GatewayModeEnum.incluster, "10.0.0.5:30081", ("static", "10.0.0.5:30081", 80)),
        # A hostname must be dns: Higress rejects it in a static registry and
        # every report then fails to dispatch.
        (
            GatewayModeEnum.external,
            "ingest.example.com:30081",
            ("dns", "ingest.example.com", 30081),
        ),
        (
            GatewayModeEnum.embedded,
            "127.0.0.1:30081",
            ("static", "127.0.0.1:30081", 80),
        ),
    ],
)
def test_usage_ingest_registry_types_the_address_not_the_mode(mode, address, expected):
    ns = _role_cfg(mode, False)
    ns.usage_ingest_address = address
    registry = get_usage_ingest_registry(
        SimpleNamespace(
            usage_ingest_endpoint=Config.usage_ingest_endpoint.__get__(ns),
            usage_ingest_port=30081,
        )
    )
    assert (registry.type, registry.domain, registry.port) == expected


@pytest.mark.asyncio
async def test_mcp_bridge_keeps_the_ingest_registry_when_reconciled_by_a_worker(
    tmp_path, monkeypatch
):
    """Workers with a shared gateway reconcile the same bridge, and on a worker
    the ingest feature is off by definition; that must not read as "stale" and
    remove the registry the server's token-usage plugin points at."""
    cfg = Config(
        data_dir=str(tmp_path / "data"),
        server_url="http://server:30080",
        token="worker-token",
        gateway_mode="disabled",
        disable_builtin_observability=True,
    )
    cfg.gateway_mode = GatewayModeEnum.incluster
    assert cfg.usage_ingest_enabled() is False
    stale = McpBridgeRegistry(
        type="dns", name=USAGE_INGEST_REGISTRY_NAME, port=30081, protocol="http"
    )
    existing = McpBridge(
        metadata={"name": "default", "namespace": "higress-system"},
        spec=McpBridgeSpec(
            registries=[
                McpBridgeRegistry(
                    type="static", name="gpustack", port=80, protocol="http"
                ),
                stale,
            ]
        ),
    )
    api = _bridge_api(existing)
    monkeypatch.setattr(
        "gpustack.gateway.gw_client.NetworkingHigressIoV1Api", lambda _: api
    )

    await ensure_mcp_resources(cfg, api_client=MagicMock())

    # The worker may still upsert its own registry; what it must not do is
    # drop the server's ingest one.
    api.edit_mcpbridge.assert_awaited_once()
    registries = api.edit_mcpbridge.await_args.kwargs["body"].spec.registries
    assert USAGE_INGEST_REGISTRY_NAME in [r.name for r in registries]


def _bridge_api(existing: McpBridge):
    api = MagicMock()
    api.create_mcpbridge = AsyncMock()
    api.edit_mcpbridge = AsyncMock()
    if existing is None:
        api.get_mcpbridge = AsyncMock(side_effect=ApiException(status=404, reason="NF"))
    else:
        api.get_mcpbridge = AsyncMock(return_value=existing.model_dump())
    return api


@pytest.mark.asyncio
@pytest.mark.parametrize("disable_usage_ingest", [False, True])
async def test_mcp_bridge_registers_ingest_service_and_prunes_it_when_disabled(
    tmp_path, monkeypatch, disable_usage_ingest
):
    cfg = _cfg(tmp_path, disable_usage_ingest=disable_usage_ingest)
    stale = McpBridgeRegistry(
        type="static", name=USAGE_INGEST_REGISTRY_NAME, port=80, protocol="http"
    )
    existing = McpBridge(
        metadata={"name": "default", "namespace": "higress-system"},
        spec=McpBridgeSpec(
            registries=[
                McpBridgeRegistry(
                    type="static", name="gpustack", port=80, protocol="http"
                ),
                stale,
            ]
        ),
    )
    api = _bridge_api(existing)
    monkeypatch.setattr(
        "gpustack.gateway.gw_client.NetworkingHigressIoV1Api", lambda _: api
    )

    await ensure_mcp_resources(cfg, api_client=MagicMock())

    api.create_mcpbridge.assert_not_awaited()
    api.edit_mcpbridge.assert_awaited_once()
    registries = api.edit_mcpbridge.await_args.kwargs["body"].spec.registries
    names = [r.name for r in registries]
    if disable_usage_ingest:
        assert USAGE_INGEST_REGISTRY_NAME not in names
    else:
        ingest = next(r for r in registries if r.name == USAGE_INGEST_REGISTRY_NAME)
        assert ingest.domain == "127.0.0.1:30081"


@pytest.mark.parametrize(
    "address",
    [
        "http://ingest.example.com:30081",
        "ingest.example.com",
        "ingest.example.com:notaport",
        "ingest.example.com:70000",
        "[::1]",
        "::1:30081",
        "ingest .example.com:30081",
        "",
    ],
)
def test_usage_ingest_address_must_be_a_host_port(tmp_path, address):
    """A malformed address would build a registry every report fails to
    dispatch against, with nothing pointing at the setting; it is rejected
    where the setting is read instead."""
    with pytest.raises(Exception, match="usage_ingest_address must be"):
        Config(
            data_dir=str(tmp_path / "data"),
            gateway_mode="disabled",
            disable_builtin_observability=True,
            usage_ingest_address=address,
        )


@pytest.mark.parametrize(
    "address", ["ingest.example.com:30081", "[fd00::1]:30081", "10.0.0.5:30081"]
)
def test_usage_ingest_address_accepts_host_port_shapes(tmp_path, address):
    cfg = Config(
        data_dir=str(tmp_path / "data"),
        gateway_mode="disabled",
        disable_builtin_observability=True,
        usage_ingest_address=address,
    )
    assert cfg.usage_ingest_address == address
