import pytest
from kubernetes_asyncio.client.rest import ApiException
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


@pytest.mark.asyncio
async def test_worker_trace_route_is_exact_and_removed_when_ingest_is_disabled(
    tmp_path, monkeypatch
):
    from gpustack import gateway

    monkeypatch.setenv("GPUSTACK_RUN_DIR", str(tmp_path))
    monkeypatch.delenv("KUBERNETES_SERVICE_HOST", raising=False)
    cfg = _cfg(tmp_path)
    bridge = _bridge_api(None)
    monkeypatch.setattr(gateway.gw_client, "NetworkingHigressIoV1Api", lambda _: bridge)
    await gateway.ensure_mcp_resources(cfg, api_client=MagicMock())
    registries = bridge.create_mcpbridge.await_args.kwargs["body"].spec.registries
    assert {(r.name, r.domain) for r in registries} >= {
        ("gpustack-usage", "127.0.0.1:30081"),
        ("gpustack-trace", "127.0.0.1:30082"),
    }
    api = AsyncMock()
    api.read_namespaced_ingress.side_effect = gateway.ApiException(status=404)
    monkeypatch.setattr(gateway.k8s_client, "NetworkingV1Api", lambda **kw: api)
    await gateway.ensure_ingress_resources(cfg, None)
    ingresses = [
        c.kwargs["body"] for c in api.create_namespaced_ingress.await_args_list
    ]
    assert len(ingresses) == 2
    root, trace = ingresses
    root_paths = [p.path for p in root.spec.rules[0].http.paths]
    # The mirror Ingress carries the exact MCP hub paths beside its root
    # catch-all, and the catch-all stays last so it cannot shadow them.
    assert root_paths == [gateway.MCP_HUB_PATH, f"{gateway.MCP_HUB_PATH}/", "/"]
    assert (
        trace.metadata.annotations["higress.io/destination"]
        == "gpustack-trace.static:80"
    )
    route = trace.spec.rules[0].http.paths[0]
    assert (route.path, route.path_type) == ("/v2/traces/otlp", "Exact")
    api.read_namespaced_ingress.side_effect = [root, trace]
    cfg.disable_tracing = True
    await gateway.ensure_ingress_resources(cfg, None)
    api.delete_namespaced_ingress.assert_awaited_once_with(
        name=trace.metadata.name, namespace=cfg.gateway_namespace
    )
