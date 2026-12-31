"""The server-managed /v2 API route and the EnvoyFilter that keeps the
inference Wasm filters off it.

Envoy builds a context per request in every Wasm plugin of a route's filter
chain, and a context pins the VM generation it was created in. A Worker watch
stream on the anchor's ``/`` route therefore held old generations open for as
long as it stayed open. The /v2 route exists so that stream has a chain without
the inference plugins at all -- and the gate has to keep a gateway that cannot
honor ``FilterConfig.disabled`` from rejecting its whole route configuration.
"""

import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from kubernetes_asyncio import client as k8s_client
from kubernetes_asyncio.client import ApiException

from gpustack import gateway
from gpustack.config.config import Config
from gpustack.gateway import transformer_plugin
from gpustack.gateway.client.networking_higress_io_v1_api import McpBridgeRegistry
from gpustack.gateway.client.networking_istio_io_v1alpha3_api import (
    get_route_wasm_disable_envoyfilter,
)
from gpustack.gateway.ext_auth import ext_auth_resource_name
from gpustack.gateway.labels_annotations import managed_labels
from gpustack.gateway.utils import (
    HIGRESS_VERSION_LABEL,
    WATCH_ISOLATION_RETAINED_PLUGINS,
    AnchorIngressSettings,
    api_envoyfilter_name,
    api_ingress_name,
    api_route_name,
    disableable_watch_isolation_plugins,
    generate_api_ingress,
    higress_supports_watch_isolation,
    parse_higress_version,
)
from gpustack.schemas.config import GatewayModeEnum, GatewayWatchIsolationEnum

PUBLISHED_PLUGINS = [
    "gpustack-llm-ext-auth",
    "gpustack-ai-statistics",
    "gpustack-model-router",
    "gpustack-ai-proxy",
    "gpustack-set-model-pre-route",
    "gpustack-header-transformer",
    "gpustack-token-usage",
    "gpustack-model-mapper",
    "gpustack-lb",
    "gpustack-lb-session-affinity",
    "gpustack-lb-least-load",
    "gpustack-lb-decision-service",
]

DISABLED_PLUGINS = sorted(set(PUBLISHED_PLUGINS) - WATCH_ISOLATION_RETAINED_PLUGINS)


def _registry():
    return McpBridgeRegistry(
        type="static",
        name="gpustack",
        port=30080,
        protocol="http",
        domain="1.2.3.4:30080",
    )


def _anchor():
    return AnchorIngressSettings(
        hostname="api.example.com",
        tls=[k8s_client.V1IngressTLS(hosts=["api.example.com"], secret_name="tls-x")],
        tls_protocol_annotations={"higress.io/tls-min-protocol-version": "TLSv1.2"},
        hosts=[None, "api.example.com"],
    )


class TestNames:
    def test_resources_are_named_after_the_anchor(self):
        assert api_ingress_name() == "gpustack-api"
        assert api_envoyfilter_name() == "gpustack-api-disable-wasm"

    @pytest.mark.parametrize(
        ("namespace", "expected"),
        [
            ("higress-system", "gpustack-api"),
            ("gpustack-system", "gpustack-system/gpustack-api"),
        ],
    )
    def test_route_name_is_qualified_only_outside_the_gateway_namespace(
        self, namespace, expected
    ):
        cfg = SimpleNamespace(
            get_namespace=lambda: namespace, gateway_namespace="higress-system"
        )
        assert api_route_name(cfg) == expected


class TestPluginSet:
    def test_everything_published_but_the_retained_list_is_disabled(self):
        disabled = disableable_watch_isolation_plugins(PUBLISHED_PLUGINS)
        assert disabled == DISABLED_PLUGINS
        assert "gpustack-llm-ext-auth" not in disabled
        assert "gpustack-header-transformer" not in disabled
        # The mapped names, not the manifest names: these are what Higress
        # names the filters after.
        assert "gpustack-model-router" in disabled
        assert "gpustack-set-model-pre-route" in disabled

    def test_the_retained_list_names_the_plugins_the_server_publishes(self):
        cfg = MagicMock()
        cfg.gateway_plugin = {}
        cfg.get_namespace.return_value = "gpustack-system"
        cfg.gateway_namespace = "higress-system"
        cfg.get_derived_gateway_hop_marker.return_value = "marker"
        assert transformer_plugin(cfg)[0] in WATCH_ISOLATION_RETAINED_PLUGINS
        assert ext_auth_resource_name in WATCH_ISOLATION_RETAINED_PLUGINS

    def test_duplicates_collapse_and_the_order_is_stable(self):
        assert disableable_watch_isolation_plugins(
            ["gpustack-lb", "gpustack-ai-proxy", "gpustack-lb"]
        ) == ["gpustack-ai-proxy", "gpustack-lb"]


class TestApiIngress:
    def test_mirrors_the_anchor_and_the_anchor_backend(self):
        anchor = _anchor()
        ingress = generate_api_ingress(
            name=api_ingress_name(),
            namespace="gpustack-system",
            registry=_registry(),
            ingress_class_name="higress",
            hosts=anchor.hosts,
            tls=anchor.tls,
            tls_protocol_annotations=anchor.tls_protocol_annotations,
        )

        assert ingress.metadata.name == "gpustack-api"
        assert ingress.metadata.namespace == "gpustack-system"
        assert ingress.metadata.labels == managed_labels
        assert ingress.metadata.annotations == {
            "higress.io/destination": "gpustack.static:30080",
            "higress.io/ignore-path-case": "false",
            "higress.io/tls-min-protocol-version": "TLSv1.2",
        }
        assert ingress.spec.ingress_class_name == "higress"
        assert ingress.spec.tls == anchor.tls

        # One rule per rule of the anchor, hosts in the anchor's order: the
        # /v2 route serves exactly what the anchor serves, on a longer path.
        assert [rule.host for rule in ingress.spec.rules] == [
            None,
            "api.example.com",
        ]
        for rule in ingress.spec.rules:
            (path,) = rule.http.paths
            assert path.path == "/v2"
            assert path.path_type == "Prefix"
            assert path.backend.resource.to_dict() == {
                "api_group": "networking.higress.io",
                "kind": "McpBridge",
                "name": "default",
            }
            assert path.backend.service is None

    def test_a_hostless_anchor_is_mirrored_as_a_hostless_rule(self):
        ingress = generate_api_ingress(
            name=api_ingress_name(),
            namespace="higress-system",
            registry=_registry(),
            ingress_class_name="higress",
            hosts=[None],
            tls=None,
            tls_protocol_annotations={},
        )
        assert [rule.host for rule in ingress.spec.rules] == [None]
        assert ingress.spec.tls is None
        assert "higress.io/tls-min-protocol-version" not in (
            ingress.metadata.annotations
        )

    def test_no_host_is_refused(self):
        with pytest.raises(ValueError, match="hosts must not be empty"):
            generate_api_ingress(
                name=api_ingress_name(),
                namespace="higress-system",
                registry=_registry(),
                ingress_class_name="higress",
                hosts=[],
                tls=None,
                tls_protocol_annotations={},
            )


class TestEnvoyFilterBuilder:
    def test_disables_each_plugin_by_its_namespaced_filter_name(self):
        envoyfilter = get_route_wasm_disable_envoyfilter(
            name=api_envoyfilter_name(),
            namespace="higress-system",
            route_name="gpustack-system/gpustack-api",
            plugin_names=["gpustack-ai-proxy", "gpustack-model-router"],
            gateway_namespace="higress-system",
            labels=dict(managed_labels),
        )

        assert envoyfilter.metadata == {
            "name": "gpustack-api-disable-wasm",
            "namespace": "higress-system",
            "labels": managed_labels,
        }
        (patch,) = envoyfilter.spec.configPatches
        assert patch.applyTo == "HTTP_ROUTE"
        assert patch.match.context == "GATEWAY"
        assert patch.match.routeConfiguration.vhost.route.name == (
            "gpustack-system/gpustack-api"
        )
        assert patch.patch.operation == "MERGE"
        assert patch.patch.value == {
            "typed_per_filter_config": {
                "extensions.istio.io/wasmplugin/higress-system.gpustack-ai-proxy": {
                    "@type": "type.googleapis.com/envoy.config.route.v3.FilterConfig",
                    "disabled": True,
                },
                "extensions.istio.io/wasmplugin/higress-system.gpustack-model-router": {
                    "@type": "type.googleapis.com/envoy.config.route.v3.FilterConfig",
                    "disabled": True,
                },
            }
        }
        # A workload selector would tie the patch to one Deployment's labels;
        # the GATEWAY context already scopes it to the gateway proxies.
        assert envoyfilter.spec.workloadSelector is None

    def test_an_empty_plugin_set_is_refused(self):
        with pytest.raises(ValueError, match="plugin_names must not be empty"):
            get_route_wasm_disable_envoyfilter(
                name=api_envoyfilter_name(),
                namespace="higress-system",
                route_name="gpustack-api",
                plugin_names=[],
                gateway_namespace="higress-system",
            )


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("2.2.8", (2, 2, 8)),
        ("v2.2.8", (2, 2, 8)),
        (" 2.2.8-rc.1 ", (2, 2, 8)),
        ("2.2", None),
        ("latest", None),
        ("", None),
        (None, None),
    ],
)
def test_parse_higress_version(value, expected):
    assert parse_higress_version(value) == expected


@pytest.mark.parametrize(
    ("version", "expected"),
    [
        ("2.2.8", True),
        ("2.3.0", True),
        ("2.2.7", False),
        ("2.2.3", False),
        ("1.0.0", False),
        ("unknown", False),
    ],
)
def test_higress_supports_watch_isolation(version, expected):
    assert higress_supports_watch_isolation(version) is expected


def _cfg(
    mode=GatewayModeEnum.incluster,
    setting=GatewayWatchIsolationEnum.auto,
    role=Config.ServerRole.SERVER,
    namespace="gpustack-system",
):
    """The inputs of the gate, on an object: ``Config`` refuses to construct
    for the modes that need a cluster."""
    return SimpleNamespace(
        gateway_mode=mode,
        gateway_watch_isolation=setting,
        gateway_namespace="higress-system",
        gateway_ingress_class="higress",
        service_discovery_name="gpustack-server-cluster-ip",
        get_namespace=lambda: namespace,
        get_api_port=lambda: 30080,
        server_role=lambda: role,
    )


def _labeled(labels):
    return SimpleNamespace(metadata=SimpleNamespace(labels=labels))


def _read(result):
    """A k8s read: raises ``result`` when it is an ApiException, returns it
    otherwise."""
    if isinstance(result, ApiException):
        return AsyncMock(side_effect=result)
    return AsyncMock(return_value=result)


def _version_apis(monkeypatch, configmap, deployment):
    """ConfigMap and Deployment reads as the gate sees them; None for a read
    the test expects never to happen."""
    core = SimpleNamespace()
    apps = SimpleNamespace()
    if configmap is not None:
        core.read_namespaced_config_map = _read(configmap)
    if deployment is not None:
        apps.read_namespaced_deployment = _read(deployment)
    monkeypatch.setattr(gateway.k8s_client, "CoreV1Api", lambda _: core)
    monkeypatch.setattr(gateway.k8s_client, "AppsV1Api", lambda _: apps)
    return core, apps


class TestGate:
    @pytest.mark.asyncio
    async def test_on_forces_the_route_without_reading_the_cluster(self, monkeypatch):
        core, apps = _version_apis(monkeypatch, None, None)
        enabled = await gateway.watch_isolation_enabled(
            _cfg(setting=GatewayWatchIsolationEnum.on), MagicMock()
        )
        assert enabled is True
        assert not hasattr(core, "read_namespaced_config_map")
        assert not hasattr(apps, "read_namespaced_deployment")

    @pytest.mark.asyncio
    async def test_off_forces_the_route_off_without_reading_the_cluster(
        self, monkeypatch
    ):
        _version_apis(monkeypatch, None, None)
        enabled = await gateway.watch_isolation_enabled(
            _cfg(setting=GatewayWatchIsolationEnum.off), MagicMock()
        )
        assert enabled is False

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("version", "expected"),
        [("2.2.8", True), ("2.3.1", True), ("2.2.3", False), ("unknown", False)],
    )
    async def test_auto_follows_the_configmap_label(
        self, monkeypatch, version, expected
    ):
        _version_apis(monkeypatch, _labeled({HIGRESS_VERSION_LABEL: version}), None)
        enabled = await gateway.watch_isolation_enabled(_cfg(), MagicMock())
        assert enabled is expected

    @pytest.mark.asyncio
    async def test_auto_falls_back_to_the_gateway_deployment_label(self, monkeypatch):
        core, apps = _version_apis(
            monkeypatch, _labeled({}), _labeled({HIGRESS_VERSION_LABEL: "2.2.8"})
        )
        enabled = await gateway.watch_isolation_enabled(_cfg(), MagicMock())
        assert enabled is True
        core.read_namespaced_config_map.assert_awaited_once_with(
            name="higress-config", namespace="higress-system"
        )
        apps.read_namespaced_deployment.assert_awaited_once_with(
            name="higress-gateway", namespace="higress-system"
        )

    @pytest.mark.asyncio
    async def test_auto_is_off_when_the_version_cannot_be_read(
        self, monkeypatch, caplog
    ):
        _version_apis(
            monkeypatch,
            ApiException(status=403, reason="Forbidden"),
            ApiException(status=403, reason="Forbidden"),
        )
        with caplog.at_level(logging.WARNING):
            enabled = await gateway.watch_isolation_enabled(_cfg(), MagicMock())
        assert enabled is False
        # The operator is told why, and which knob overrides it.
        assert "ConfigMap higress-config: Forbidden" in caplog.text
        assert "Deployment higress-gateway: Forbidden" in caplog.text
        assert "gateway_watch_isolation=on" in caplog.text

    @pytest.mark.asyncio
    async def test_auto_is_off_when_nothing_carries_the_label(self, monkeypatch):
        _version_apis(
            monkeypatch,
            _labeled({}),
            ApiException(status=404, reason="Not Found"),
        )
        enabled = await gateway.watch_isolation_enabled(_cfg(), MagicMock())
        assert enabled is False

    @pytest.mark.asyncio
    async def test_auto_reads_the_bundled_version_in_embedded_mode(self, monkeypatch):
        _version_apis(monkeypatch, None, None)
        version, detail = await gateway.detect_higress_version(
            _cfg(mode=GatewayModeEnum.embedded), MagicMock()
        )
        assert version == gateway.__higress_version__
        assert "bundled" in detail
        enabled = await gateway.watch_isolation_enabled(
            _cfg(mode=GatewayModeEnum.embedded), MagicMock()
        )
        assert enabled is True

    @pytest.mark.asyncio
    async def test_an_older_bundled_higress_keeps_auto_off(self, monkeypatch):
        monkeypatch.setattr(gateway, "__higress_version__", "2.2.3")
        enabled = await gateway.watch_isolation_enabled(
            _cfg(mode=GatewayModeEnum.embedded), MagicMock()
        )
        assert enabled is False

    @pytest.mark.asyncio
    async def test_an_unexpected_api_error_is_not_swallowed(self, monkeypatch):
        _version_apis(
            monkeypatch,
            ApiException(status=500, reason="Internal Server Error"),
            None,
        )
        with pytest.raises(ApiException):
            await gateway.watch_isolation_enabled(_cfg(), MagicMock())


def _anchor_ingress():
    return k8s_client.V1Ingress(
        metadata=k8s_client.V1ObjectMeta(
            annotations={"higress.io/tls-min-protocol-version": "TLSv1.2"}
        ),
        spec=k8s_client.V1IngressSpec(
            rules=[
                k8s_client.V1IngressRule(host=None),
                k8s_client.V1IngressRule(host="api.example.com"),
            ],
            tls=[
                k8s_client.V1IngressTLS(hosts=["api.example.com"], secret_name="tls-x")
            ],
        ),
    )


def _managed_ingress(name):
    return k8s_client.V1Ingress(
        metadata=k8s_client.V1ObjectMeta(name=name, labels=dict(managed_labels)),
        spec=k8s_client.V1IngressSpec(),
    )


def _managed_envoyfilter(name):
    return {
        "metadata": {
            "name": name,
            "namespace": "higress-system",
            "labels": dict(managed_labels),
        },
        "spec": {"configPatches": []},
    }


@pytest.fixture
def apis(monkeypatch):
    """Networking, Istio and version APIs as ``ensure_watch_isolation_resources``
    uses them, all recording; nothing exists unless a test says so."""
    network = SimpleNamespace()
    network.read_namespaced_ingress = AsyncMock(
        side_effect=ApiException(status=404, reason="Not Found")
    )
    network.create_namespaced_ingress = AsyncMock()
    network.replace_namespaced_ingress = AsyncMock()
    network.delete_namespaced_ingress = AsyncMock()
    network.list_namespaced_ingress = AsyncMock(return_value=SimpleNamespace(items=[]))
    istio = SimpleNamespace()
    istio.get_envoyfilter = AsyncMock(
        side_effect=ApiException(status=404, reason="Not Found")
    )
    istio.create_envoyfilter = AsyncMock()
    istio.edit_envoyfilter = AsyncMock()
    istio.delete_envoyfilter = AsyncMock()
    istio.list_envoyfilters = AsyncMock(return_value={"items": []})
    monkeypatch.setattr(gateway.k8s_client, "NetworkingV1Api", lambda **kw: network)
    monkeypatch.setattr(gateway, "NetworkingIstioIoV1Alpha3Api", lambda *a, **kw: istio)
    _version_apis(monkeypatch, _labeled({HIGRESS_VERSION_LABEL: "2.2.8"}), None)
    return SimpleNamespace(network=network, istio=istio)


async def _run(cfg=None, plugins=PUBLISHED_PLUGINS):
    await gateway.ensure_watch_isolation_resources(cfg or _cfg(), MagicMock(), plugins)


class TestEnsure:
    def test_initialize_gateway_hands_over_the_published_resource_names(
        self, tmp_path, monkeypatch
    ):
        """The plugin set is derived from what this server publishes, after the
        manifest-to-resource rename, not from a list kept beside it. Sync on
        purpose: ``initialize_gateway`` runs its own event loop."""
        cfg = Config(
            data_dir=str(tmp_path / "data"),
            gateway_mode=GatewayModeEnum.embedded,
            disable_builtin_observability=True,
        )
        monkeypatch.setattr(gateway, "init_async_k8s_config", MagicMock())
        monkeypatch.setattr(gateway, "wait_for_apiserver_ready", MagicMock())
        for name in (
            "ensure_tls_secret",
            "ensure_mcp_resources",
            "ensure_gateway_timeout",
            "ensure_ingress_resources",
            "ensure_wasm_plugin",
            "ensure_watch_isolation_resources",
            "ensure_api_cluster_buffer_envoyfilter",
        ):
            monkeypatch.setattr(gateway, name, AsyncMock())
        monkeypatch.setattr(gateway, "get_async_k8s_config", lambda cfg: None)
        monkeypatch.setattr(gateway.k8s_client, "ApiClient", lambda **kw: MagicMock())

        gateway.initialize_gateway(cfg)

        published = gateway.ensure_watch_isolation_resources.await_args.kwargs[
            "plugin_names"
        ]
        assert set(published) >= {
            "gpustack-llm-ext-auth",
            "gpustack-ai-statistics",
            "gpustack-model-router",
            "gpustack-ai-proxy",
            "gpustack-set-model-pre-route",
            "gpustack-header-transformer",
            "gpustack-token-usage",
        }
        # The route plugins' CRs ride the same publication pass.
        assert "gpustack-model-mapper" in published or "gpustack-lb" in published
        assert "transformer" not in published and "ai-statistics" not in published
        assert gateway.ensure_watch_isolation_resources.await_args.kwargs["cfg"] is cfg
        assert (
            gateway.ensure_api_cluster_buffer_envoyfilter.await_args.kwargs["cfg"]
            is cfg
        )

    @pytest.mark.asyncio
    async def test_creates_the_ingress_and_the_filter_next_to_the_anchor(self, apis):
        apis.network.read_namespaced_ingress.side_effect = [
            _anchor_ingress(),
            ApiException(status=404, reason="Not Found"),
        ]

        # The Ingress lives in the gateway's own namespace: the route name is
        # the bare Ingress name.
        await _run(_cfg(namespace="higress-system"))

        # The anchor is read from the namespace the Ingresses live in, which is
        # the gateway's own here; the next test covers a separate one.
        reads = apis.network.read_namespaced_ingress.await_args_list
        assert [c.kwargs for c in reads] == [
            {"name": "gpustack", "namespace": "higress-system"},
            {"name": "gpustack-api", "namespace": "higress-system"},
        ]
        created = apis.network.create_namespaced_ingress.await_args.kwargs
        assert created["namespace"] == "higress-system"
        ingress = created["body"]
        assert ingress.metadata.name == "gpustack-api"
        assert ingress.metadata.labels == managed_labels
        assert ingress.metadata.annotations["higress.io/destination"] == (
            "gpustack.dns:30080"
        )
        assert ingress.spec.ingress_class_name == "higress"
        assert [rule.host for rule in ingress.spec.rules] == [None, "api.example.com"]
        assert all(
            rule.http.paths[0].path == "/v2"
            and rule.http.paths[0].path_type == "Prefix"
            for rule in ingress.spec.rules
        )
        assert ingress.spec.tls[0].secret_name == "tls-x"

        created_filter = apis.istio.create_envoyfilter.await_args.kwargs
        assert created_filter["namespace"] == "higress-system"
        envoyfilter = created_filter["body"]
        assert envoyfilter.metadata["name"] == "gpustack-api-disable-wasm"
        assert envoyfilter.metadata["labels"] == managed_labels
        patch = envoyfilter.spec.configPatches[0]
        assert patch.match.routeConfiguration.vhost.route.name == "gpustack-api"
        typed = patch.patch.value["typed_per_filter_config"]
        assert set(typed) == {
            f"extensions.istio.io/wasmplugin/higress-system.{name}"
            for name in DISABLED_PLUGINS
        }
        assert not set(typed) & {
            "extensions.istio.io/wasmplugin/higress-system.gpustack-llm-ext-auth",
            "extensions.istio.io/wasmplugin/higress-system.gpustack-header-transformer",
        }
        assert all(
            value
            == {
                "@type": "type.googleapis.com/envoy.config.route.v3.FilterConfig",
                "disabled": True,
            }
            for value in typed.values()
        )

    @pytest.mark.asyncio
    async def test_the_route_name_is_qualified_when_the_ingress_lives_elsewhere(
        self, apis
    ):
        apis.network.read_namespaced_ingress.side_effect = [
            _anchor_ingress(),
            ApiException(status=404, reason="Not Found"),
        ]
        await _run(_cfg(namespace="gpustack-system"))
        # The Ingress goes next to the anchor in the release namespace; the
        # EnvoyFilter goes where the gateway workload lives, and names the
        # route the way Higress does for an Ingress outside that namespace.
        assert (
            apis.network.create_namespaced_ingress.await_args.kwargs["namespace"]
            == "gpustack-system"
        )
        envoyfilter = apis.istio.create_envoyfilter.await_args.kwargs["body"]
        assert (
            envoyfilter.spec.configPatches[0].match.routeConfiguration.vhost.route.name
            == "gpustack-system/gpustack-api"
        )
        assert (
            apis.istio.create_envoyfilter.await_args.kwargs["namespace"]
            == "higress-system"
        )

    @pytest.mark.asyncio
    async def test_a_managed_ingress_is_replaced_only_when_it_drifted(self, apis):
        apis.network.read_namespaced_ingress.side_effect = [
            _anchor_ingress(),
            _managed_ingress("gpustack-api"),
        ]
        await _run()
        apis.network.create_namespaced_ingress.assert_not_awaited()
        apis.network.replace_namespaced_ingress.assert_awaited_once()
        replaced = apis.network.replace_namespaced_ingress.await_args.kwargs["body"]
        assert replaced.spec.rules[0].http.paths[0].path == "/v2"

    @pytest.mark.asyncio
    async def test_an_unmanaged_ingress_of_the_same_name_is_left_alone(self, apis):
        foreign = _managed_ingress("gpustack-api")
        foreign.metadata.labels = {"someone-else": "true"}
        apis.network.read_namespaced_ingress.side_effect = [_anchor_ingress(), foreign]
        await _run()
        apis.network.create_namespaced_ingress.assert_not_awaited()
        apis.network.replace_namespaced_ingress.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_managed_filter_is_updated_in_place(self, apis):
        apis.network.read_namespaced_ingress.side_effect = [
            _anchor_ingress(),
            ApiException(status=404, reason="Not Found"),
        ]
        stale = get_route_wasm_disable_envoyfilter(
            name=api_envoyfilter_name(),
            namespace="higress-system",
            route_name="gpustack-api",
            plugin_names=["gpustack-ai-proxy"],
            gateway_namespace="higress-system",
            labels=dict(managed_labels),
        )
        apis.istio.get_envoyfilter.side_effect = None
        apis.istio.get_envoyfilter.return_value = stale.model_dump(mode="json")
        await _run()
        apis.istio.create_envoyfilter.assert_not_awaited()
        edited = apis.istio.edit_envoyfilter.await_args.kwargs
        assert edited["name"] == "gpustack-api-disable-wasm"
        assert edited["namespace"] == "higress-system"
        typed = (
            edited["body"].spec.configPatches[0].patch.value["typed_per_filter_config"]
        )
        assert len(typed) == len(DISABLED_PLUGINS)

    @pytest.mark.asyncio
    async def test_an_unchanged_filter_is_not_rewritten(self, apis):
        apis.network.read_namespaced_ingress.side_effect = [
            _anchor_ingress(),
            ApiException(status=404, reason="Not Found"),
        ]
        current = get_route_wasm_disable_envoyfilter(
            name=api_envoyfilter_name(),
            namespace="higress-system",
            route_name="gpustack-system/gpustack-api",
            plugin_names=DISABLED_PLUGINS,
            gateway_namespace="higress-system",
            labels=dict(managed_labels),
        )
        apis.istio.get_envoyfilter.side_effect = None
        apis.istio.get_envoyfilter.return_value = current.model_dump(mode="json")
        await _run()
        apis.istio.create_envoyfilter.assert_not_awaited()
        apis.istio.edit_envoyfilter.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_an_unmanaged_filter_of_the_same_name_is_left_alone(self, apis):
        apis.network.read_namespaced_ingress.side_effect = [
            _anchor_ingress(),
            ApiException(status=404, reason="Not Found"),
        ]
        foreign = _managed_envoyfilter(api_envoyfilter_name())
        foreign["metadata"]["labels"] = {"someone-else": "true"}
        apis.istio.get_envoyfilter.side_effect = None
        apis.istio.get_envoyfilter.return_value = foreign
        await _run()
        apis.istio.create_envoyfilter.assert_not_awaited()
        apis.istio.edit_envoyfilter.assert_not_awaited()
        apis.istio.delete_envoyfilter.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_off_deletes_what_an_earlier_start_created(self, apis):
        apis.network.list_namespaced_ingress.return_value = SimpleNamespace(
            items=[
                _managed_ingress("gpustack-api"),
                _managed_ingress("gpustack"),
                _managed_ingress("gpustack-model-7"),
            ]
        )
        apis.istio.list_envoyfilters.return_value = {
            "items": [
                _managed_envoyfilter(api_envoyfilter_name()),
                _managed_envoyfilter("gpustack-lb-ai-route-route-3.internal"),
            ]
        }

        await _run(_cfg(setting=GatewayWatchIsolationEnum.off))

        # Only the two resources of this feature, by label and by name prefix.
        apis.network.delete_namespaced_ingress.assert_awaited_once_with(
            name="gpustack-api", namespace="gpustack-system"
        )
        apis.istio.delete_envoyfilter.assert_awaited_once_with(
            name="gpustack-api-disable-wasm", namespace="higress-system"
        )
        apis.network.create_namespaced_ingress.assert_not_awaited()
        apis.istio.create_envoyfilter.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_auto_on_an_older_gateway_cleans_up_too(self, apis, monkeypatch):
        monkeypatch.setattr(
            gateway, "detect_higress_version", AsyncMock(return_value=("2.2.3", "old"))
        )
        apis.network.list_namespaced_ingress.return_value = SimpleNamespace(
            items=[_managed_ingress("gpustack-api")]
        )
        apis.istio.list_envoyfilters.return_value = {
            "items": [_managed_envoyfilter(api_envoyfilter_name())]
        }
        await _run()
        apis.network.delete_namespaced_ingress.assert_awaited_once()
        apis.istio.delete_envoyfilter.assert_awaited_once()
        apis.istio.create_envoyfilter.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_missing_anchor_skips_the_route(self, apis):
        # The anchor read and the /v2 read both 404 (the fixture default).
        await _run()
        apis.network.create_namespaced_ingress.assert_not_awaited()
        apis.istio.create_envoyfilter.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_worker_gateway_touches_nothing(self, apis):
        await _run(_cfg(role=Config.ServerRole.WORKER))
        apis.network.read_namespaced_ingress.assert_not_awaited()
        apis.istio.get_envoyfilter.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_every_plugin_retained_deletes_the_filter_but_keeps_the_route(
        self, apis
    ):
        apis.network.read_namespaced_ingress.side_effect = [
            _anchor_ingress(),
            ApiException(status=404, reason="Not Found"),
        ]
        apis.istio.get_envoyfilter.side_effect = None
        apis.istio.get_envoyfilter.return_value = _managed_envoyfilter(
            api_envoyfilter_name()
        )
        await _run(plugins=sorted(WATCH_ISOLATION_RETAINED_PLUGINS))
        apis.network.create_namespaced_ingress.assert_awaited_once()
        apis.istio.create_envoyfilter.assert_not_awaited()
        apis.istio.delete_envoyfilter.assert_awaited_once_with(
            name="gpustack-api-disable-wasm", namespace="higress-system"
        )
