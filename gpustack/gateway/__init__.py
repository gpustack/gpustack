import time
import asyncio
import base64
import os
import logging
import re
import yaml
import copy
from functools import partial
from typing import Any, Dict, Tuple, List, Optional, Literal
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from kubernetes_asyncio import client as k8s_client
from kubernetes_asyncio.client import Configuration
from kubernetes_asyncio.config.kube_config import KubeConfigLoader, KubeConfigMerger
from kubernetes_asyncio.config.incluster_config import (
    InClusterConfigLoader,
    SERVICE_TOKEN_FILENAME,
    SERVICE_CERT_FILENAME,
)
from kubernetes_asyncio.client.rest import ApiException
from gpustack.api.auth import (
    GATEWAY_ASSERTED_ACCESS_KEY_HEADER,
    GATEWAY_ASSERTED_KEY_REF_HEADER,
    GATEWAY_AUTH_TOKEN_HEADER,
    GATEWAY_HOP_HEADER,
    GATEWAY_REQUEST_PRIORITY_HEADER,
)
from gpustack.config.config import Config
from gpustack.schemas.config import GatewayModeEnum
from gpustack.utils.network import is_ipaddress
from urllib.parse import urlsplit
from gpustack import envs
from gpustack.gateway import client as gw_client
from gpustack.gateway.client import (
    McpBridge,
    McpBridgeSpec,
    McpBridgeRegistry,
    WasmPluginMatchRule,
    WasmPluginSpec,
)
from gpustack.gateway.labels_annotations import managed_labels, match_labels
from gpustack.gateway.utils import (
    async_video_regexes,
    default_mcp_bridge_name,
    DEFAULT_ORG_NAME,
    GATEWAY_MCP_SERVER_HEADER,
    MCP_BRIDGE_KIND,
    MCP_HUB_PATH,
    MCP_PUBLIC_PATH_PREFIX,
    model_route_ingress_prefix,
    openai_model_prefixes,
    anthropic_model_exact,
    apply_ai_proxy_override,
    attribution_headers,
    gpustack_ai_proxy_name,
    gpustack_generic_proxy_router_name,
    mcp_ingress_equal,
    get_default_mcpbridge_ref,
    hold_shared_object_lock,
    ensure_wasm_plugin,
    mcp_registry_port,
    router_header_key,
    gpustack_original_path_header,
    gpustack_fallback_path_header,
    gateway_tls_annotations,
)
from gpustack.gateway.ext_auth import (
    ext_auth_init_spec_diff,
    ext_auth_resource_name,
    ext_auth_spec,
    mcp_server_prefix,
)
from gpustack.gateway.plugins import (
    delegated_mcp_pass_through_supported,
    plugin_entry,
    plugin_spec_overrides,
)
from gpustack.routes.plugins import route_plugins

logger = logging.getLogger(__name__)

# The caller identity every Higress plugin agrees on by constant, ext-auth
# included. Named here because two plugins below have to spell it identically:
# one strips whatever the client sent, the other reads whatever survives.
consumer_header = "x-mse-consumer"

supported_openai_routes = [
    route for v in openai_model_prefixes for route in v.flattened_prefixes()
]

supported_anthropic_routes = [
    route for v in anthropic_model_exact for route in v.flattened_prefixes()
]

async_gateway_config: Configuration = None


def init_async_k8s_config(cfg: Config):
    if cfg.gateway_mode == GatewayModeEnum.disabled:
        return
    global async_gateway_config
    if async_gateway_config is not None:
        return
    configuration = Configuration()
    if cfg.gateway_mode == GatewayModeEnum.incluster:
        cfg_loader = InClusterConfigLoader(
            token_filename=SERVICE_TOKEN_FILENAME,
            cert_filename=SERVICE_CERT_FILENAME,
        )
        cfg_loader.load_and_set(configuration)
    else:
        cfg_loader = KubeConfigLoader(
            config_dict=KubeConfigMerger(cfg.gateway_kubeconfig).config
        )
        if not cfg_loader._load_user_token():
            cfg_loader._load_user_pass_token()
        cfg_loader._load_cluster_info()
        cfg_loader._set_config(configuration)
    async_gateway_config = configuration


def get_async_k8s_config(cfg: Config) -> Optional[Configuration]:
    if cfg.gateway_mode == GatewayModeEnum.disabled:
        return None
    global async_gateway_config
    if async_gateway_config is None:
        init_async_k8s_config(cfg=cfg)
    return async_gateway_config


def wait_for_apiserver_ready(cfg: Config, timeout: int = 60, interval: int = 5):
    async def get_api_resources():
        config = get_async_k8s_config(cfg)
        start = time.time()
        v1 = k8s_client.CoreV1Api(k8s_client.ApiClient(configuration=config))
        while True:
            try:
                await v1.get_api_resources()
                break
            except Exception:
                if time.time() - start > timeout:
                    raise
                await asyncio.sleep(interval)

    try:
        asyncio.run(get_api_resources())
    except asyncio.CancelledError:
        raise


def get_gpustack_higress_registry(cfg: Config) -> McpBridgeRegistry:
    registry_type = "dns"
    domain = f"{cfg.service_discovery_name}.{cfg.get_namespace()}.svc"
    mcp_port = cfg.get_api_port()
    if cfg.gateway_mode != GatewayModeEnum.incluster:
        registry_type = "static"
        mcp_port = mcp_registry_port
        port = cfg.get_api_port()
        if cfg.gateway_mode == GatewayModeEnum.external:
            address = cfg.get_advertise_address()
        elif cfg.gateway_mode == GatewayModeEnum.embedded:
            address = "127.0.0.1"
        domain = f"{address}:{port}"

    mcp_registry_name = (
        "gpustack"
        if cfg.server_role() != Config.ServerRole.WORKER
        else "gpustack-worker"
    )
    registry = McpBridgeRegistry(
        type=registry_type,
        name=mcp_registry_name,
        port=mcp_port,
        protocol="http",
        domain=domain,
    )
    return registry


USAGE_INGEST_REGISTRY_NAME = "gpustack-usage"
TRACE_INGEST_REGISTRY_NAME = "gpustack-trace"


def _trace_ingest_registry(cfg: Config) -> Optional[McpBridgeRegistry]:
    if (
        cfg.gateway_mode != GatewayModeEnum.embedded
        or not cfg.use_trace_ingest_service()
    ):
        return None
    return McpBridgeRegistry(
        type="static",
        name=TRACE_INGEST_REGISTRY_NAME,
        port=mcp_registry_port,
        protocol="http",
        domain=f"127.0.0.1:{cfg.trace_ingest_port}",
    )


def get_usage_ingest_registry(cfg: Config) -> McpBridgeRegistry:
    """The usage-ingest service as an Higress registry.

    Typed by the shape of the address, the same rule as the redis registry
    (:func:`_redis_registry_from_parsed`) and the ``gpustack`` one: an IP
    host is ``static`` -- Higress resolves it without DNS and the cluster
    listens on 80, the real address being the domain's ``host:port`` -- and
    a hostname is ``dns``, with the real port as the registry's port. A
    hostname in a static registry is rejected and every report fails to
    dispatch, so the mode is not what decides this.
    """
    endpoint = cfg.usage_ingest_endpoint()
    parsed = urlsplit("//" + endpoint)
    host = parsed.hostname or endpoint
    port = parsed.port or cfg.usage_ingest_port
    if is_ipaddress(host):
        if ":" in host:
            # An IPv6 literal: urlsplit strips the brackets, but the
            # host:port domain needs them back to tell the literal apart
            # from the port.
            host = f"[{host}]"
        return McpBridgeRegistry(
            type="static",
            name=USAGE_INGEST_REGISTRY_NAME,
            port=mcp_registry_port,
            protocol="http",
            domain=f"{host}:{port}",
        )
    return McpBridgeRegistry(
        type="dns",
        name=USAGE_INGEST_REGISTRY_NAME,
        port=port,
        protocol="http",
        domain=host,
    )


def _redis_registry_from_config(
    cfg: Config, gateway_namespace: Optional[str]
) -> Optional[McpBridgeRegistry]:
    """The redis registry to register for ``--redis-url``, or None.

    Gated on the same validation the plugin config path applies
    (_redis_config_from_url): a credentialed or TLS url publishes
    neither the redis block nor the registry, so the two writers never
    disagree about whether the url is usable. None also covers an unset
    url, which the caller reads as "prune any registry left behind"."""
    from gpustack.routes.plugins.lb.gateway import (
        _redis_config_from_url,
        redis_registry_from_url,
    )

    redis_url = getattr(cfg, "redis_url", None)
    if not redis_url:
        return None
    if _redis_config_from_url(redis_url, namespace=gateway_namespace) is None:
        return None
    return redis_registry_from_url(redis_url, namespace=gateway_namespace)


async def ensure_mcp_resources(cfg: Config, api_client: k8s_client.ApiClient):
    # use default name for embedded mode
    gateway_namespace = cfg.gateway_namespace
    # Serialize with ensure_mcp_bridge on the same loop. Normal startup runs
    # on a separate loop and finishes before the reconcilers start.
    async with hold_shared_object_lock(
        MCP_BRIDGE_KIND, gateway_namespace, default_mcp_bridge_name
    ):
        api = gw_client.NetworkingHigressIoV1Api(api_client)
        try:
            data: Dict[str, Any] = await api.get_mcpbridge(
                namespace=gateway_namespace, name=default_mcp_bridge_name
            )
            default_bridge = McpBridge.model_validate(data)
        except ApiException as e:
            if e.status == 404:
                default_bridge = None
            else:
                raise
        target_registry = get_gpustack_higress_registry(cfg=cfg)
        # The redis service the LB plugin's redis block points at, from
        # --redis-url. Registered alongside the higress registry so the
        # WasmPlugin config (a service name, not a raw host) always has a
        # cluster behind it.
        redis_registry = _redis_registry_from_config(cfg, gateway_namespace)
        # Registered alongside the higress registry so the
        # WasmPlugin config (a service name, not a raw host) always has a
        # cluster behind it.
        usage_ingest_registry = (
            get_usage_ingest_registry(cfg) if cfg.usage_ingest_enabled() else None
        )
        trace_registry = _trace_ingest_registry(cfg)
        registries_to_upsert = [
            r
            for r in (
                target_registry,
                redis_registry,
                usage_ingest_registry,
                trace_registry,
            )
            if r
        ]
        try:
            if not default_bridge:
                bridge = McpBridge(
                    metadata={
                        "name": default_mcp_bridge_name,
                        "namespace": gateway_namespace,
                    },
                    spec=McpBridgeSpec(registries=registries_to_upsert),
                )
                await api.create_mcpbridge(namespace=gateway_namespace, body=bridge)
            else:
                should_update = False
                registries = (
                    default_bridge.spec.registries
                    if default_bridge.spec and default_bridge.spec.registries
                    else []
                )
                for upsert in registries_to_upsert:
                    existing = next(
                        (r for r in registries if r.name == upsert.name), None
                    )
                    if existing is None:
                        if default_bridge.spec is None:
                            default_bridge.spec = McpBridgeSpec()
                        registries.append(upsert)
                        default_bridge.spec.registries = registries
                        should_update = True
                    elif (
                        existing.type != upsert.type
                        or existing.domain != upsert.domain
                        or existing.port != upsert.port
                        or existing.protocol != upsert.protocol
                    ):
                        existing.type = upsert.type
                        existing.domain = upsert.domain
                        existing.port = upsert.port
                        existing.protocol = upsert.protocol
                        should_update = True
                # A registry whose feature was unset or became unusable must not
                # stay behind: nothing references it, and the stale gateway
                # config outlives the feature.
                stale_names = [
                    name
                    for name, registry in (
                        (USAGE_INGEST_REGISTRY_NAME, usage_ingest_registry),
                        (TRACE_INGEST_REGISTRY_NAME, trace_registry),
                    )
                    if registry is None
                ]
                if redis_registry is None:
                    from gpustack.routes.plugins.lb.gateway import REDIS_REGISTRY_NAME

                    stale_names.append(REDIS_REGISTRY_NAME)
                remaining = _without_registries(registries, stale_names)
                if len(remaining) != len(registries):
                    default_bridge.spec.registries = remaining
                    should_update = True
                if should_update:
                    await api.edit_mcpbridge(
                        namespace=gateway_namespace,
                        name=default_mcp_bridge_name,
                        body=default_bridge,
                    )
        except ApiException as e:
            raise RuntimeError("Failed to ensure ingress resources") from e


def _without_registries(
    registries: List[McpBridgeRegistry], names: List[str]
) -> List[McpBridgeRegistry]:
    return [r for r in registries if r.name not in names]


def generate_mirror_ingress(
    cfg: Config,
    registry: McpBridgeRegistry,
    hostname: Optional[str],
    tls_secret_name: Optional[str],
) -> k8s_client.V1Ingress:
    """The control-plane mirror Ingress.

    The root path is the control-plane catch-all. The exact MCP hub path sits
    beside it and points at the same server destination, so the hub route
    carries the mirror Ingress's name rather than an MCP server's.
    """
    gateway_namespace = cfg.gateway_namespace
    ingress_name = envs.GATEWAY_MIRROR_INGRESS_NAME
    mirror_backend = k8s_client.V1IngressBackend(resource=get_default_mcpbridge_ref())
    expected_rule = k8s_client.V1IngressRule(
        http=k8s_client.V1HTTPIngressRuleValue(
            paths=[
                # The aggregate MCP hub is served by the control plane at an
                # exact path on the same mirror Ingress. Both spellings are
                # exact so the control-plane catch-all below keeps everything
                # else.
                k8s_client.V1HTTPIngressPath(
                    path=MCP_HUB_PATH,
                    path_type="Exact",
                    backend=mirror_backend,
                ),
                k8s_client.V1HTTPIngressPath(
                    path=f"{MCP_HUB_PATH}/",
                    path_type="Exact",
                    backend=mirror_backend,
                ),
                k8s_client.V1HTTPIngressPath(
                    path="/",
                    path_type="Prefix",
                    backend=mirror_backend,
                ),
            ]
        ),
    )

    expected_ingress = k8s_client.V1Ingress(
        metadata=k8s_client.V1ObjectMeta(
            name=ingress_name,
            namespace=gateway_namespace,
            annotations={
                "higress.io/destination": f"{registry.get_service_name_with_port()}",
                "higress.io/ignore-path-case": "false",
                **gateway_tls_annotations(),
            },
            labels=managed_labels,
        ),
        spec=k8s_client.V1IngressSpec(
            ingress_class_name=cfg.gateway_ingress_class,
            rules=[expected_rule],
        ),
    )
    if tls_secret_name is not None:
        expected_ingress.spec.tls = [
            k8s_client.V1IngressTLS(
                hosts=[hostname] if hostname is not None else None,
                secret_name=tls_secret_name,
            )
        ]
    if hostname is not None:
        host_rule = copy.deepcopy(expected_rule)
        host_rule.host = hostname
        expected_ingress.spec.rules.append(host_rule)
    return expected_ingress


async def ensure_ingress_resources(cfg: Config, api_client: k8s_client.ApiClient):
    """
    Ensure the ingress resources to route traffic to mcpbridge are created.
    """
    ingress_name = envs.GATEWAY_MIRROR_INGRESS_NAME
    network_v1_client = k8s_client.NetworkingV1Api(api_client=api_client)
    await _ensure_gateway_ingress(
        cfg, network_v1_client, ingress_name, get_gpustack_higress_registry(cfg=cfg)
    )
    await _ensure_gateway_ingress(
        cfg,
        network_v1_client,
        f"{ingress_name}-trace-ingest",
        _trace_ingest_registry(cfg),
        path="/v2/traces/otlp",
    )


async def _ensure_gateway_ingress(
    cfg: Config,
    network_v1_client: k8s_client.NetworkingV1Api,
    ingress_name: str,
    registry: Optional[McpBridgeRegistry],
    path: str = "/",
):
    gateway_namespace = cfg.gateway_namespace
    hostname = cfg.get_external_hostname()
    tls_secret_name = cfg.get_tls_secret_name()
    try:
        ingress: k8s_client.V1Ingress = await network_v1_client.read_namespaced_ingress(
            name=ingress_name, namespace=gateway_namespace
        )
    except ApiException as e:
        if e.status == 404:
            ingress = None
        else:
            raise
    if registry is None:
        if ingress and match_labels(ingress.metadata.labels, managed_labels):
            await network_v1_client.delete_namespaced_ingress(
                name=ingress_name, namespace=gateway_namespace
            )
        return
    if path == "/":
        # The mirror Ingress is the one that also carries the exact MCP hub
        # paths beside its root catch-all; the trace-ingest sibling keeps a
        # single exact path.
        expected_ingress = generate_mirror_ingress(
            cfg=cfg,
            registry=registry,
            hostname=hostname,
            tls_secret_name=tls_secret_name,
        )
    else:
        expected_rule = k8s_client.V1IngressRule(
            http=k8s_client.V1HTTPIngressRuleValue(
                paths=[
                    k8s_client.V1HTTPIngressPath(
                        path=path,
                        path_type="Exact",
                        backend=k8s_client.V1IngressBackend(
                            resource=get_default_mcpbridge_ref()
                        ),
                    )
                ]
            ),
        )
        expected_ingress = k8s_client.V1Ingress(
            metadata=k8s_client.V1ObjectMeta(
                name=ingress_name,
                namespace=gateway_namespace,
                annotations={
                    "higress.io/destination": f"{registry.get_service_name_with_port()}",
                    "higress.io/ignore-path-case": "false",
                    **gateway_tls_annotations(),
                },
                labels=managed_labels,
            ),
            spec=k8s_client.V1IngressSpec(
                ingress_class_name=cfg.gateway_ingress_class,
                rules=[expected_rule],
            ),
        )
        if tls_secret_name is not None:
            expected_ingress.spec.tls = [
                k8s_client.V1IngressTLS(
                    hosts=[hostname] if hostname is not None else None,
                    secret_name=tls_secret_name,
                )
            ]
        if hostname is not None:
            host_rule = copy.deepcopy(expected_rule)
            host_rule.host = hostname
            expected_ingress.spec.rules.append(host_rule)

    if not ingress:
        await network_v1_client.create_namespaced_ingress(
            namespace=gateway_namespace, body=expected_ingress
        )
    elif match_labels(getattr(ingress.metadata, 'labels', {}), managed_labels):
        # only update ingress managed by gpustack
        if not mcp_ingress_equal(ingress, expected_ingress):
            await network_v1_client.replace_namespaced_ingress(
                name=ingress_name, namespace=gateway_namespace, body=expected_ingress
            )


def ext_auth_plugin(cfg: Config) -> Tuple[str, WasmPluginSpec]:
    """The static base of the ext-auth CR.

    Scoped to gpustack's own inference routes by route-name prefix, so
    unrelated traffic on a shared Higress gateway is never authenticated:
    model-route ingresses are named ``ai-route-route-<id>.internal`` (plus
    ``.fallback.``), nothing else matches, and non-matching routes pass
    through untouched.

    The key tables and the per-route rules are absent here and filled in by
    :class:`~gpustack.server.gateway_auth_reconciler.GatewayAuthReconciler`;
    see :func:`gpustack.gateway.ext_auth.ext_auth_init_spec_diff` for how they
    survive this rewrite on restart.
    """
    return ext_auth_resource_name, ext_auth_spec(
        cfg=cfg, registry=get_gpustack_higress_registry(cfg=cfg)
    )


# Manifest name, which is also the ``gateway_plugin`` key -- distinct from the
# ``gpustack-ai-statistics`` resource it is deployed as. Kept beside the model
# that consumes it, as ext_auth.py does with its own.
ai_statistics_plugin_name = "ai-statistics"


class AiStatisticsOverride(BaseModel):
    """``gateway_plugin["ai-statistics"].config``.

    ``attributes`` is not settable: the ``consumer`` attribute is what carries
    caller identity into the access log, and this plugin is the only thing that
    writes it there.
    """

    model_config = ConfigDict(extra="forbid")

    # Bodies of these content types are parsed for token usage. ``audio/pcm`` is
    # rejected below rather than declared away, so the error names the value.
    #
    # Defaults to the deprecated GPUSTACK_GATEWAY_AI_STATISTICS_PLUGIN_CONTENT_TYPES
    # when that is set: dropping it silently would stop metering a content type
    # somebody had added, which surfaces as a wrong bill rather than an error.
    enable_content_types: List[str] = Field(
        default_factory=envs.deprecated_ai_statistics_content_types
    )


def ai_statistics_override(cfg: Config) -> AiStatisticsOverride:
    entry = plugin_entry(ai_statistics_plugin_name, cfg)
    if entry is None or not entry.config:
        return AiStatisticsOverride()
    try:
        return AiStatisticsOverride.model_validate(entry.config)
    except ValidationError as e:
        raise ValueError(
            f"Invalid gateway_plugin.{ai_statistics_plugin_name}.config: {e}"
        ) from e


def ai_statistics_plugin(cfg: Config) -> Tuple[str, WasmPluginSpec]:
    resource_name = "gpustack-ai-statistics"
    expected_spec = WasmPluginSpec(
        defaultConfig={
            "enable_content_types": ai_statistics_override(cfg).enable_content_types,
            "attributes": [
                {
                    "apply_to_log": True,
                    "apply_to_span": False,
                    "key": "consumer",
                    "value": consumer_header,
                    "value_source": "request_header",
                }
            ],
        },
        defaultConfigDisable=False,
        failStrategy="FAIL_OPEN",
        imagePullPolicy="UNSPECIFIED_POLICY",
        matchRules=[],
        phase="UNSPECIFIED_PHASE",
        priority=900,
        **plugin_spec_overrides(ai_statistics_plugin_name, cfg=cfg),
    )
    return resource_name, expected_spec


def model_pre_route_plugin(cfg: Config) -> Tuple[str, WasmPluginSpec]:
    resource_name = "gpustack-set-model-pre-route"
    enabled_path_suffixes = supported_openai_routes + supported_anthropic_routes
    # Suffixes cover every body-driven request (the path ends in the
    # endpoint). The async video follow-ups do not: /v1/videos/{id} and
    # /v1/videos/{id}/content carry the job id after the endpoint, so they
    # need a prefix. Without the header this plugin writes, a Worker in
    # WORKER/TUNNEL proxy mode has no port to serve the request on and
    # answers 404 -- the job can be created but never polled, downloaded or
    # cancelled.
    enabled_path_prefixes = ["/model/proxy", "/v1/videos/"]
    expected_spec = WasmPluginSpec(
        defaultConfig={
            'clusterNameHeader': router_header_key,
            'routeNameHeader': 'X-GPUStack-Route-Name',
            'enableOnPathSuffix': enabled_path_suffixes,
            'enableOnPathPrefix': enabled_path_prefixes,
        },
        defaultConfigDisable=False,
        failStrategy="FAIL_OPEN",
        imagePullPolicy="UNSPECIFIED_POLICY",
        matchRules=[],
        phase="AUTHN",
        priority=90,
        **plugin_spec_overrides("gpustack-set-header-pre-route", cfg=cfg),
    )
    return resource_name, expected_spec


class HeaderRule(BaseModel):
    key: Optional[str] = None
    newKey: Optional[str] = None
    oldKey: Optional[str] = None
    fromKey: Optional[str] = None
    toKey: Optional[str] = None
    value: Optional[str] = None
    newValue: Optional[str] = None
    appendValue: Optional[str] = None
    value_type: Optional[Literal["object", "bool", "number", "string"]] = None
    strategy: Optional[Literal["RETAIN_FIRST", "RETAIN_LAST", "RETAIN_UNIQUE"]] = None
    host_pattern: Optional[str] = None
    path_pattern: Optional[str] = None


def transform_header(
    operate: Literal["remove", "rename", "replace", "add", "append", "map", "dedupe"],
    *rules: HeaderRule,
) -> Dict[str, Any]:
    # TODO: add validation in the future
    return {
        "headers": [rule.model_dump(exclude_none=True) for rule in rules],
        "operate": operate,
    }


def _transformer_base_req_rules() -> List[Dict[str, Any]]:
    return [
        # Strip everything a client must not be able to say about
        # itself. Runs at priority 810, ahead of ext-auth at 360 in the
        # same AUTHN phase, so removal always precedes injection of the
        # trusted values.
        #
        # The two identity headers are as load-bearing as the gateway
        # token: the server skips authentication entirely when it sees
        # them behind a valid gateway token, so a client that could set
        # one would be able to name any access_key -- and with
        # authentication moved to the edge there is no second gate
        # behind this one.
        #
        # ``x-mse-consumer`` is stripped here rather than left to
        # ext-auth because ext-auth only reaches its own removal on
        # routes it owns -- its route gate returns first for everything
        # else. This plugin has no such gate, so it covers the routes
        # ext-auth declines: the control-plane mirror ingress, and any
        # other tenant on a shared gateway. Without it a client could
        # name itself on those routes and be believed, because
        # ai-statistics and token-usage read this header globally and
        # write it into the access log and the usage records. Stripping
        # it globally is safe precisely because ext-auth runs later and
        # replaces it with an authoritative value where it applies.
        transform_header(
            "remove",
            HeaderRule(
                key=GATEWAY_AUTH_TOKEN_HEADER,
            ),
            # A caller must not be able to continue an arbitrary trace;
            # the mirror-ingress rule adds the server-derived value.
            HeaderRule(
                key=GATEWAY_HOP_HEADER,
            ),
            HeaderRule(
                key=router_header_key,
            ),
            HeaderRule(
                key=GATEWAY_ASSERTED_ACCESS_KEY_HEADER,
            ),
            HeaderRule(
                key=GATEWAY_ASSERTED_KEY_REF_HEADER,
            ),
            # The request priority is the server's to publish, on
            # ``/token-auth``, and the gateway's to turn into the
            # engine's scheduling input: a client-supplied copy would
            # let a caller schedule itself ahead of everyone.
            HeaderRule(
                key=GATEWAY_REQUEST_PRIORITY_HEADER,
            ),
            HeaderRule(
                key=consumer_header,
            ),
        ),
        transform_header(
            "rename",
            HeaderRule(
                oldKey="x-gpustack-model",
                newKey="x-higress-llm-model",
            ),
            HeaderRule(
                oldKey=gpustack_fallback_path_header,
                newKey=":path",
            ),
        ),
        transform_header(
            "dedupe",
            HeaderRule(
                key="x-gpustack-model",
                strategy="RETAIN_FIRST",
            ),
            HeaderRule(
                key="x-higress-llm-model",
                strategy="RETAIN_FIRST",
            ),
            HeaderRule(
                key=":path",
                strategy="RETAIN_LAST",
            ),
        ),
        transform_header(
            "map",
            HeaderRule(
                fromKey=':path',
                toKey=gpustack_original_path_header,
            ),
        ),
        transform_header(
            "remove",
            HeaderRule(
                key=gpustack_fallback_path_header,
            ),
        ),
    ]


def mirror_ingress_name_for_plugins(cfg: Config) -> str:
    """The control-plane mirror Ingress as a WasmPlugin match rule names it.

    Higress qualifies an Ingress name with ``<namespace>/`` when it lives
    outside the gateway's own namespace, the same rule the per-server plugin
    rules follow.
    """
    namespace = cfg.get_namespace()
    prefix = "" if namespace == cfg.gateway_namespace else f"{namespace}/"
    return f"{prefix}{envs.GATEWAY_MIRROR_INGRESS_NAME}"


def transformer_plugin(cfg: Config) -> Tuple[str, WasmPluginSpec]:
    resource_name = "gpustack-header-transformer"
    base_req_rules = _transformer_base_req_rules()
    mirror_ingress = mirror_ingress_name_for_plugins(cfg)
    expected_spec = WasmPluginSpec(
        defaultConfig={"reqRules": base_req_rules},
        defaultConfigDisable=False,
        failStrategy="FAIL_OPEN",
        imagePullPolicy="UNSPECIFIED_POLICY",
        matchRules=[
            WasmPluginMatchRule(
                ingress=[mirror_ingress],
                configDisable=False,
                config={
                    "reqRules": base_req_rules
                    + [
                        transform_header(
                            "add",
                            HeaderRule(
                                key=GATEWAY_HOP_HEADER,
                                value=cfg.get_derived_gateway_hop_marker(),
                            ),
                        )
                    ]
                },
            )
        ],
        phase="AUTHN",
        priority=810,
        **plugin_spec_overrides("transformer", cfg=cfg),
    )
    return resource_name, expected_spec


mcp_provider_name = "gpustack-mcp-provider"


def delegated_mcp_provider_rule() -> Dict[str, Any]:
    """The rule a delegated server renders: no credential of its own, none
    stripped, and the caller authorized by the server itself.

    ``delegate_authorization`` tells the plugin to leave the caller's
    GPUStack credential in place and to skip the tool verdict, which is why
    the rule carries no ``tools``: the server behind the route lists and
    authorizes its own tools per caller. The two fields are rendered only
    when the bundled plugin release honours them
    (:func:`~gpustack.gateway.plugins.delegated_mcp_pass_through_supported`);
    on an older release the bare rule is left -- the plugin strips the
    credential and, with no ``tools``, denies every tool, so the route stays
    inert until the package is upgraded.
    """
    rule: Dict[str, Any] = {"auth": {"type": "none"}}
    if not delegated_mcp_pass_through_supported():
        return rule
    rule["headers_to_remove"] = []
    rule["delegate_authorization"] = True
    return rule


def mcp_provider_plugin(
    cfg: Config,
    rules: List[Tuple[str, Dict[str, Any]]],
) -> WasmPluginSpec:
    """The CR that lets the mcp-provider plugin execute MCP policy at the edge.

    One WasmPlugin per gateway. The plugin is loaded on every route
    (``defaultConfigDisable=False``) and scopes itself through the per-ingress
    rules, which Higress renders into the plugin's own ``_match_route_`` table:
    it injects credentials and enforces tool policy only on the listed
    ``mcp-server-<id>`` routes and is inert everywhere else, so a model route
    is never touched. Keeping the plugin resident rather than gating it behind
    ``defaultConfigDisable`` is what makes the rules take effect — a disabled
    plugin is not invoked at all, and the ingress match alone does not wake it.
    ``route_match_regexes`` stays as a defence-in-depth gate covering the
    per-server ingresses.

    Each rule carries one server's config: its upstream auth, endpoint path
    and tool table layered over the gate, or the delegated pass-through form
    (:func:`delegated_mcp_provider_rule`). ``tools`` is always rendered for a
    governed server, even when empty: the plugin denies a tool it cannot find,
    and absence is how a not-yet-approved tool reaches the gateway.
    """
    return WasmPluginSpec(
        defaultConfigDisable=False,
        defaultConfig={
            "route_match_regexes": [f"^{re.escape(mcp_server_prefix(cfg))}"],
        },
        failStrategy="FAIL_CLOSE",
        matchRules=[
            WasmPluginMatchRule(
                ingress=[ingress_name],
                configDisable=False,
                config=config,
            )
            for ingress_name, config in rules
        ],
        phase="UNSPECIFIED_PHASE",
        priority=115,
        **plugin_spec_overrides(mcp_provider_name, cfg=cfg),
    )


class TokenEstimationOverride(BaseModel):
    """The router's ``tokenEstimation`` block as an operator may set it.

    Shaped like the plugin's own key (``extensions/gpustack-generic-proxy-router``,
    ``parseTokenEstimation``), field for field; an unknown key fails
    validation here rather than being ignored by the plugin. ``None`` leaves
    a key out of the CR so the plugin's default governs -- except an explicit
    ``encoding: null``, which the plugin reads as its off switch and which
    ``token_estimation_config`` therefore renders as a null rather than
    dropping.
    """

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    # The only vocabulary the plugin ships; anything else is a startup
    # error in the wasm VM rather than a fallback.
    encoding: Optional[Literal["o200k_base"]] = None
    # Calibration against the served model's own tokenizer: a positive
    # multiplier on the o200k_base count. Finite only: YAML's ``.inf`` is a
    # float to pydantic, and a non-finite number has no place in the CR.
    ratio: Optional[float] = Field(default=None, gt=0, allow_inf_nan=False)
    # Bodies above this size are not examined at all. Unset = no gate.
    max_body_bytes: Optional[int] = Field(default=None, ge=1, alias="maxBodyBytes")
    # Path-driven requests are not read by default; on, they are buffered
    # so the ``contextTokens`` / ``hasImage`` group conditions can match
    # them. Model routes are body-driven, so they are measured either way.
    # Strict: lax mode reads "yes" / "on" as True, and the plugin would reject
    # the same text at startup.
    buffer_path_driven: Optional[bool] = Field(
        default=None, alias="bufferPathDriven", strict=True
    )


class GenericProxyRouterOverride(BaseModel):
    """``gateway_plugin.gpustack-generic-proxy-router.config``: the keys an
    operator may set on the router's deployment-level ``defaultConfig``."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    token_estimation: Optional[TokenEstimationOverride] = Field(
        default=None, alias="tokenEstimation"
    )


def generic_proxy_router_override(cfg: Optional[Config]) -> GenericProxyRouterOverride:
    entry = plugin_entry("gpustack-generic-proxy-router", cfg)
    if entry is None or not entry.config:
        return GenericProxyRouterOverride()
    try:
        return GenericProxyRouterOverride.model_validate(entry.config)
    except ValidationError as e:
        # Field locations only: the error text embeds the rejected values,
        # and startup logs the exception with its chain -- so the pydantic
        # error is not attached as the cause either.
        locations = ", ".join(
            ".".join(str(part) for part in error["loc"]) for error in e.errors()
        )
        raise ValueError(
            "Invalid gateway_plugin.gpustack-generic-proxy-router.config: "
            f"unsupported or misspelled field(s): {locations}"
        ) from None


def token_estimation_config(cfg: Optional[Config]) -> Dict[str, Any]:
    """The ``tokenEstimation`` defaultConfig keys, or nothing when unset.

    The plugin measures by default (on, o200k_base, ratio 1.0), so a route
    with a ``contextTokens`` / ``hasImage`` group needs nothing here; this
    block is how an operator tunes the estimate or turns measurement off.
    Its shape must reach the plugin exactly: ``tokenEstimation: null`` and
    ``encoding: null`` are the plugin's off switch and are rendered as
    explicit nulls rather than dropped, while an unset key stays out so the
    plugin's default governs. Rendered when the router CR is written
    (``generic_proxy_router_plugin``, at startup): the reconcile path only
    touches ``aliasNameMapping``, so a change to config.yaml applies after
    a restart.
    """
    override = generic_proxy_router_override(cfg)
    if "token_estimation" not in override.model_fields_set:
        return {}
    token_estimation = override.token_estimation
    if token_estimation is None:
        return {"tokenEstimation": None}
    block = token_estimation.model_dump(exclude_none=True, by_alias=True)
    if (
        "encoding" in token_estimation.model_fields_set
        and token_estimation.encoding is None
    ):
        block["encoding"] = None
    return {"tokenEstimation": block}


def generic_proxy_router_plugin(cfg: Config) -> Tuple[str, WasmPluginSpec]:
    """
    Generic-proxy router. Operates in two complementary modes per request and
    fully replaces Higress's built-in ``model-router`` — that plugin must be
    disabled wherever this one is active, otherwise both will write
    ``x-higress-llm-model`` and the winner becomes priority-dependent.

    1. **Path-driven**: when ``:path`` matches ``prefix`` (``/model/proxy/``),
       the first segment after the prefix is the alias id; it is looked up in
       ``aliasNameMapping`` and the resolved model name is written into
       ``targetHeader`` and back into the body's ``model`` field (JSON or
       multipart). Used by gpustack's generic-proxy routes.
    2. **Body-driven** (model-router parity): when the path doesn't match
       ``prefix`` but does match ``enableOnPathSuffix``, the ``model`` field
       is read from the JSON / multipart body and projected into
       ``targetHeader``. Used by the standard OpenAI / Anthropic AI routes.
    3. **Self-routing video job IDs**: an asynchronous video job's id only
       exists on the instance that created it, and the follow-ups carry
       nothing but the id. ``videoRegexes`` match a follow-up's path, the
       route id inside the id is resolved through ``aliasNameMapping`` and
       the target is published for gpustack-lb as a pin; a create's response
       ``id`` is wrapped only on routes whose Envoy name starts with
       ``videoIdRewriteOnRouteNamePrefix`` (GPUStack's model-route ingresses,
       the digits after the prefix being the route id). Deployment-level
       config; which routes take part is ``aliasNameMapping`` (see
       ``route_alias_enabled``). See ``async_video_regexes`` for the id shape.

    Priority 900 matches model-router's original slot, so downstream plugins
    (ext-auth at 360, rate-limit ~600) keep observing the resolved model name
    without any other ordering change. Phase ``AUTHN`` ensures the header is
    set before ext-auth runs.

    ``defaultConfig.aliasNameMapping`` is maintained per-route by
    [[generic_proxy_router_diff_spec]] — each entry maps ``str(route_id)`` to
    the route's effective model name (with owner-name prefix for
    non-platform Orgs). The reconciler only mutates ``aliasNameMapping``;
    it never touches
    ``defaultConfigDisable``, since flipping that rewrites Envoy's filter
    chain and tears down every live connection.

    The ``mcp`` block names the hub and provider paths for MCP method
    routing. It lives in ``defaultConfig`` beside the router's other keys, so
    a match rule never has to carry a second copy of the deployment-level
    config; the block itself is gated on the exact hub path, so discovery
    methods stay on the mirror route and a namespaced ``tools/call`` is
    rewritten to its provider route.

    Runtime shape after two generic routes (id=1 "route-one", id=2 "route-two")
    have been reconciled:

        apiVersion: extensions.higress.io/v1alpha1
        kind: WasmPlugin
        metadata:
          name: gpustack-model-router
        spec:
          phase: AUTHN
          priority: 900
          defaultConfigDisable: false
          defaultConfig:
            prefix: "/model/proxy/"
            targetHeader: "x-higress-llm-model"
            enableOnPathSuffix:
              - /v1/chat/completions
              - /v1/messages
              - /v1/videos
              - ...
            videoRegexes:
              - regex: '^/v1/videos/gpustack_(?P<target>[^_]+)_(?P<origin>[^/]+)$'
                path: "/v1/videos/{origin}"
              - regex: '^/v1/videos/gpustack_(?P<target>[^_]+)_(?P<origin>[^/]+)/content$'
                path: "/v1/videos/{origin}/content"
            videoIdRewriteOnRouteNamePrefix:
              - ai-route-route-
            aliasNameMapping:
              "1": "route-one"
              "2": "route-two"
    """
    # K8s WasmPlugin resource name — intentionally reuses the legacy
    # ``gpustack-model-router`` slot previously occupied by Higress's built-in
    # model-router so the upgrade is an in-place swap. The plugin image name
    # passed to ``get_plugin_url_with_name_and_version`` below stays
    # ``gpustack-generic-proxy-router`` (its identity in the plugin manifest).
    resource_name = gpustack_generic_proxy_router_name
    enabled_path_suffixes = supported_openai_routes + supported_anthropic_routes
    expected_spec = WasmPluginSpec(
        defaultConfig={
            "prefix": "/model/proxy/",
            "targetHeader": "x-higress-llm-model",
            "enableOnPathSuffix": enabled_path_suffixes,
            # The two video keys go together: a router that predates them
            # ignores both and the video branch never runs; a router that
            # knows them rejects one without the other. Both are refreshed
            # from here on every start (``generic_proxy_router_spec_diff``).
            "videoRegexes": [dict(rule) for rule in async_video_regexes],
            "videoIdRewriteOnRouteNamePrefix": [model_route_ingress_prefix],
            "aliasNameMapping": {},
            # The MCP hub method router. It stays in the deployment-level
            # config, where the router's other keys are, so a match rule
            # never has to carry a second copy; the block's exact hub path is
            # what keeps it off every other route. The router keeps no table:
            # the header it asserts is the hub's namespace for the server,
            # which the request itself carries (a hub call's tool name, or a
            # direct request's public path under this prefix, spelled the
            # hub's way with the default Org unprefixed). Every key here is
            # one this module defines, rendered so the plugin never carries a
            # second copy of the convention.
            "mcp": {
                "enabled": True,
                "hubPath": MCP_HUB_PATH,
                "serverHeader": GATEWAY_MCP_SERVER_HEADER,
                "publicPathPrefix": MCP_PUBLIC_PATH_PREFIX,
                "defaultOwner": DEFAULT_ORG_NAME,
            },
            # The measurement behind the LB plugin's contextTokens / hasImage
            # group conditions; absent when the operator set nothing, which
            # leaves the plugin's defaults (and path-driven requests
            # unmeasured).
            **token_estimation_config(cfg),
        },
        defaultConfigDisable=False,
        failStrategy="FAIL_OPEN",
        imagePullPolicy="UNSPECIFIED_POLICY",
        matchRules=[],
        phase="AUTHN",
        priority=900,
        **plugin_spec_overrides("gpustack-generic-proxy-router", cfg=cfg),
    )
    return resource_name, expected_spec


def token_usage_plugin(cfg: Config) -> Tuple[str, WasmPluginSpec]:
    registry = get_gpustack_higress_registry(cfg=cfg)
    if cfg.usage_ingest_enabled():
        # Reports go to the usage-ingest process, off the server's event
        # loop; the registry carries both the suffix the service name takes
        # (static or dns) and the port the plugin must send to.
        ingest_registry = get_usage_ingest_registry(cfg)
        service_name = ingest_registry.get_service_name()
        service_port = ingest_registry.port
    else:
        service_name, service_port = registry.get_service_name(), registry.port
    resource_name = "gpustack-token-usage"
    expected_spec = WasmPluginSpec(
        defaultConfig={
            'endpoint': {
                "path": "/v2/usage/gateway-metrics",
                "service_name": service_name,
                "service_port": service_port,
            },
            'header_add': {
                GATEWAY_AUTH_TOKEN_HEADER: cfg.get_derived_gateway_token(),
            },
            # Which request headers land on each usage-detail row as tags.
            # The operator's list when configured, else the client's user
            # agent — see ``attribution_headers``.
            'attributionHeaders': attribution_headers(cfg),
            # The paths metered as MCP tool calls, from the same constants the
            # hub endpoint and the provider Ingresses are rendered from. The
            # plugin's own default predates the hub moving off /mcp and leaves
            # every hub-dispatched tools/call unmetered; it adds the segment
            # boundary itself, so a prefix carries no trailing slash.
            'mcp': {
                "enabled": True,
                "pathPrefixes": [
                    MCP_PUBLIC_PATH_PREFIX.rstrip("/"),
                    MCP_HUB_PATH,
                ],
            },
        },
        defaultConfigDisable=False,
        failStrategy="FAIL_OPEN",
        imagePullPolicy="UNSPECIFIED_POLICY",
        matchRules=[],
        phase="UNSPECIFIED_PHASE",
        priority=400,
        **plugin_spec_overrides("gpustack-token-usage", cfg=cfg),
    )
    return resource_name, expected_spec


def ai_proxy_plugin(cfg: Config) -> Tuple[str, WasmPluginSpec]:
    """The create-only foundation of the ai-proxy CR.

    ``defaultConfig`` starts as just the operator's whitelisted settings (see
    ``AiProxyOverride``): the runtime reconciler owns ``providers`` and the
    match rules, and ``spec_replace(create_only=True)`` keeps this startup
    pass from ever overwriting them.
    """
    resource_name = gpustack_ai_proxy_name
    default_config = apply_ai_proxy_override({}, cfg)
    expected_spec = WasmPluginSpec(
        defaultConfig=default_config,
        defaultConfigDisable=False,
        failStrategy="FAIL_OPEN",
        imagePullPolicy="UNSPECIFIED_POLICY",
        matchRules=[],
        priority=100,
        phase="UNSPECIFIED_PHASE",
        **plugin_spec_overrides("gpustack-ai-proxy", cfg=cfg),
    )
    return resource_name, expected_spec


async def ensure_tls_secret(cfg: Config, api_client: k8s_client.ApiClient):
    """
    Ensure the TLS secret if ssl key pair is provided.
    """
    ssl_keyfile = cfg.ssl_keyfile
    ssl_certfile = cfg.ssl_certfile
    if not ssl_keyfile or not ssl_certfile:
        return
    if not (os.path.isfile(ssl_keyfile) and os.path.isfile(ssl_certfile)):
        raise RuntimeError(
            f"SSL keyfile {ssl_keyfile} or certfile {ssl_certfile} does not exist"
        )

    # read key and cert files and encode into base64
    with open(ssl_keyfile, 'rb') as f:
        ssl_key_bytes = f.read()
    with open(ssl_certfile, 'rb') as f:
        ssl_cert_bytes = f.read()
    ssl_key_data = base64.b64encode(ssl_key_bytes).decode()
    ssl_cert_data = base64.b64encode(ssl_cert_bytes).decode()

    gateway_namespace = cfg.gateway_namespace
    core_v1_client = k8s_client.CoreV1Api(api_client=api_client)
    secret_name = cfg.get_tls_secret_name()
    to_create_tls_secret = k8s_client.V1Secret(
        metadata=k8s_client.V1ObjectMeta(
            name=secret_name,
            namespace=gateway_namespace,
            labels=managed_labels,
        ),
        type="kubernetes.io/tls",
        data={
            "tls.key": ssl_key_data,
            "tls.crt": ssl_cert_data,
        },
    )
    try:
        existing_secret: k8s_client.V1Secret = (
            await core_v1_client.read_namespaced_secret(
                name=secret_name, namespace=gateway_namespace
            )
        )
    except ApiException as e:
        if e.status == 404:
            existing_secret = None
        else:
            raise
    if not existing_secret:
        await core_v1_client.create_namespaced_secret(
            namespace=gateway_namespace, body=to_create_tls_secret
        )
    elif match_labels(getattr(existing_secret.metadata, 'labels', {}), managed_labels):
        if existing_secret.data != to_create_tls_secret.data:
            await core_v1_client.replace_namespaced_secret(
                name=secret_name, namespace=gateway_namespace, body=to_create_tls_secret
            )


_DEFAULT_DOWNSTREAM_IDLE_TIMEOUT = 1800


def desired_downstream_idle_timeout(cfg: Config) -> int:
    """Compute Higress ``downstream.idleTimeout`` in seconds.

    Keep the larger of ``PROXY_TIMEOUT`` (falling back to 1800 seconds if
    non-positive) and ``log_stream_timeout_seconds`` so a live log stream
    configured above ``PROXY_TIMEOUT`` is not closed early by the gateway
    while idle. When ``log_stream_timeout_seconds == 0``, this matches the
    server's idle read bound without disabling idle connection reaping
    globally.
    """
    base = (
        envs.PROXY_TIMEOUT
        if envs.PROXY_TIMEOUT > 0
        else _DEFAULT_DOWNSTREAM_IDLE_TIMEOUT
    )
    return max(base, cfg.log_stream_timeout_seconds)


async def ensure_gateway_timeout(cfg: Config, api_client: k8s_client.ApiClient):
    namespace = cfg.gateway_namespace
    higress_config_name = "higress-config"
    core_v1_client = k8s_client.CoreV1Api(api_client=api_client)
    try:
        higress_config: k8s_client.V1ConfigMap = (
            await core_v1_client.read_namespaced_config_map(
                name=higress_config_name, namespace=namespace
            )
        )
        should_update = False
        config_data: str = higress_config.data["higress"]
        config = yaml.safe_load(config_data)
        if not isinstance(config, dict):
            config = {}
        desired_idle_timeout = desired_downstream_idle_timeout(cfg)
        idle_timeout = config.get("downstream", {}).get("idleTimeout")
        if idle_timeout is None or str(idle_timeout) != f"{desired_idle_timeout}":
            config.setdefault("downstream", {})["idleTimeout"] = desired_idle_timeout
            higress_config.data["higress"] = yaml.safe_dump(config)
            should_update = True
        upstream_idle_timeout = config.get("upstream", {}).get("idleTimeout")
        if (
            upstream_idle_timeout is None
            or str(upstream_idle_timeout) != f"{envs.PROXY_UPSTREAM_IDLE_TIMEOUT}"
        ):
            config.setdefault("upstream", {})[
                "idleTimeout"
            ] = envs.PROXY_UPSTREAM_IDLE_TIMEOUT
            higress_config.data["higress"] = yaml.safe_dump(config)
            should_update = True
        if should_update:
            await core_v1_client.replace_namespaced_config_map(
                name=higress_config_name,
                namespace=namespace,
                body=higress_config,
            )
    except Exception as e:
        logger.error(f"Failed to read or parse Higress config map: {e}")
        raise


def spec_replace(
    current_spec: Optional[WasmPluginSpec],
    expected_spec: WasmPluginSpec,
    create_only: bool = False,
) -> WasmPluginSpec:
    if current_spec is None:
        return expected_spec
    if create_only:
        if current_spec.url != expected_spec.url:
            current_spec.url = expected_spec.url
        if current_spec.sha256 != expected_spec.sha256:
            current_spec.sha256 = expected_spec.sha256
        return current_spec
    return expected_spec


# Keys in the generic-proxy router's defaultConfig that survive init-time
# diffs: when a key is non-None on the live spec, the diff carries it over
# instead of letting the factory's defaults overwrite it. Add a key here when
# you introduce a new field that should be either controller-managed (like
# ``aliasNameMapping``) or operator-tunable (like ``maxBodyBytes``).
_GENERIC_PROXY_ROUTER_PRESERVED_KEYS = [
    "aliasNameMapping",
    "maxBodyBytes",
]


def generic_proxy_router_spec_diff(
    current_spec: Optional[WasmPluginSpec],
    expected_spec: WasmPluginSpec,
) -> WasmPluginSpec:
    """
    Init-time diff for the generic-proxy router. Returns a fresh spec based on
    ``expected_spec`` so every ``defaultConfig`` key (prefix, targetHeader,
    enableOnPathSuffix, ...) is refreshed on each startup, except for keys
    listed in ``_GENERIC_PROXY_ROUTER_PRESERVED_KEYS`` — those are carried
    over from the live spec whenever the live value is non-None.

    The input ``expected_spec`` is not mutated, so the caller can reuse it
    across invocations.
    """
    if current_spec is None:
        return expected_spec
    merged_default_config = dict(expected_spec.defaultConfig or {})
    current_default_config = current_spec.defaultConfig or {}
    for key in _GENERIC_PROXY_ROUTER_PRESERVED_KEYS:
        value = current_default_config.get(key)
        if value is not None:
            merged_default_config[key] = value
    return expected_spec.model_copy(update={"defaultConfig": merged_default_config})


def validate_ai_statistics_plugin_content_types(cfg: Config):
    for content_type in ai_statistics_override(cfg).enable_content_types:
        if content_type == "audio/pcm":
            raise ValueError(
                "audio/pcm content type is not supported in ai statistics plugin"
            )


def _spec_diff_for(
    plugin_name: str,
    plugin_spec: WasmPluginSpec,
    route_plugin_diffs: Dict[str, Any],
) -> Any:
    """Pick the diff policy for one WasmPlugin publication. Route
    plugins carry their own; the built-ins are keyed by resource name."""
    if plugin_name == gpustack_generic_proxy_router_name:
        return partial(generic_proxy_router_spec_diff, expected_spec=plugin_spec)
    if plugin_name == ext_auth_resource_name:
        # Hybrid resource: the static base is rewritten from cfg on
        # every start, the key tables and route rules are carried
        # over from the live CR because the database owns them.
        return partial(ext_auth_init_spec_diff, expected_spec=plugin_spec)
    if plugin_name in route_plugin_diffs:
        entry = route_plugin_diffs[plugin_name]
        if entry.spec_diff is not None:
            if entry.create_only:
                logger.warning(
                    "Route gateway entry '%s' carries both spec_diff and "
                    "create_only; create_only is ignored",
                    plugin_name,
                )
            return entry.spec_diff
        return partial(
            spec_replace,
            expected_spec=plugin_spec,
            create_only=entry.create_only,
        )
    create_only = plugin_name in [
        gpustack_ai_proxy_name,
        mcp_provider_name,
    ]
    return partial(spec_replace, expected_spec=plugin_spec, create_only=create_only)


def _append_route_plugin_entries(
    cfg: Config, plugin_list: List[Tuple[str, WasmPluginSpec]]
) -> Dict[str, Any]:
    """Route plugins append their own WasmPlugin CRs to the same
    publication pass. They carry their own diff policy (an init pass
    that leaves the route-driven sections of the live CR alone is what
    keeps this static pass and the plugin's reconciler from fighting
    over one resource); only when a plugin provides none does the
    default replace apply. Returns the name-to-entry map the diff
    selection in ``initialize_gateway`` consults.

    A route plugin may take over a CR name the built-in list already
    carries — the LB context role keeps ``gpustack-model-mapper`` for
    its in-place upgrade. The route plugin's entry wins and the
    built-in's is dropped, so one name is published exactly once and
    ownership is unambiguous."""
    route_plugin_diffs: Dict[str, Any] = {}
    entry_owners: Dict[str, str] = {}
    for route_plugin in route_plugins():
        for entry in route_plugin.gateway_entries(cfg):
            owner = entry_owners.get(entry.name)
            if owner is not None:
                # Same conflict policy as register_route_plugin's
                # duplicate-name check: two plugins writing one CR is a
                # packaging bug, and last-registered-wins would hide it.
                raise ValueError(
                    f"Route plugins '{owner}' and '{route_plugin.name}' both "
                    f"declare the gateway entry '{entry.name}'"
                )
            entry_owners[entry.name] = route_plugin.name
            route_plugin_diffs[entry.name] = entry
    if route_plugin_diffs:
        plugin_list[:] = [
            (name, spec) for name, spec in plugin_list if name not in route_plugin_diffs
        ]
        for entry in route_plugin_diffs.values():
            plugin_list.append((entry.name, entry.spec))
    return route_plugin_diffs


def initialize_gateway(cfg: Config, timeout: int = 60, interval: int = 5):
    if cfg.gateway_mode == GatewayModeEnum.disabled:
        return
    init_async_k8s_config(cfg=cfg)
    wait_for_apiserver_ready(cfg=cfg, timeout=timeout, interval=interval)
    if cfg.gateway_mode in [
        GatewayModeEnum.embedded,
        GatewayModeEnum.external,
        GatewayModeEnum.incluster,
    ]:
        validate_ai_statistics_plugin_content_types(cfg=cfg)
        if cfg.gateway_mode == GatewayModeEnum.incluster:
            # In-cluster the anchor Ingress belongs to the helm chart, so this
            # server never writes the annotations and the generated routes
            # mirror whatever the chart set. Honoring the variables here would
            # fight the chart for ownership; ignoring them quietly would leave a
            # floor that was asked for and never applied. Not validated either,
            # for the same reason they are not used -- refusing to start over a
            # value this mode has no use for helps nobody. The chart validates
            # its own keys as it renders them.
            ignored = {
                name: value
                for name, value in (
                    (
                        "GPUSTACK_GATEWAY_TLS_MIN_PROTOCOL_VERSION",
                        envs.GATEWAY_TLS_MIN_PROTOCOL_VERSION,
                    ),
                    (
                        "GPUSTACK_GATEWAY_TLS_MAX_PROTOCOL_VERSION",
                        envs.GATEWAY_TLS_MAX_PROTOCOL_VERSION,
                    ),
                )
                if value
            }
            if ignored:
                logger.warning(
                    "Ignoring %s: in-cluster mode takes the gateway's TLS "
                    "protocol bounds from the %s ingress, which the helm chart "
                    "owns. Set server.ingress.tls.minProtocolVersion / "
                    "maxProtocolVersion in the chart instead.",
                    ", ".join(f"{k}={v}" for k, v in sorted(ignored.items())),
                    envs.GATEWAY_MIRROR_INGRESS_NAME,
                )
        else:
            # Raises here, before a single Ingress is written, on a TLS version
            # Higress would reject -- which it would do by keeping its own TLS
            # 1.0 floor and logging one line in a container nobody is watching.
            # Logged when set for the same reason: an enforced floor should be
            # visible in the server's own log, not only inferable from a
            # handshake failure.
            tls_annotations = gateway_tls_annotations()
            if tls_annotations:
                logger.info(
                    "Gateway ingresses will be annotated with %s",
                    ", ".join(f"{k}={v}" for k, v in sorted(tls_annotations.items())),
                )
        plugin_list: List[Tuple[str, WasmPluginSpec]] = [
            ext_auth_plugin(cfg=cfg),
            ai_statistics_plugin(cfg=cfg),
            generic_proxy_router_plugin(cfg=cfg),
            ai_proxy_plugin(cfg=cfg),
            model_pre_route_plugin(cfg=cfg),
        ]
        if cfg.server_role() != Config.ServerRole.WORKER:
            plugin_list.append(
                (mcp_provider_name, mcp_provider_plugin(cfg=cfg, rules=[]))
            )
            plugin_list.append(transformer_plugin(cfg=cfg))
            plugin_list.append(token_usage_plugin(cfg=cfg))
        route_plugin_diffs = _append_route_plugin_entries(cfg, plugin_list)

        async def prepare():
            api_client = k8s_client.ApiClient(
                configuration=get_async_k8s_config(cfg=cfg)
            )
            await ensure_tls_secret(cfg=cfg, api_client=api_client)
            await ensure_mcp_resources(cfg=cfg, api_client=api_client)
            if cfg.gateway_mode != GatewayModeEnum.incluster:
                await ensure_gateway_timeout(cfg=cfg, api_client=api_client)
                await ensure_ingress_resources(cfg=cfg, api_client=api_client)
            for plugin_name, plugin_spec in plugin_list:
                spec_diff_func = _spec_diff_for(
                    plugin_name, plugin_spec, route_plugin_diffs
                )
                await ensure_wasm_plugin(
                    api=gw_client.ExtensionsHigressIoV1Api(api_client),
                    name=plugin_name,
                    namespace=cfg.gateway_namespace,
                    spec_diff=spec_diff_func,
                )
            # Envoy starts loading these the moment Higress pushes the ECDS
            # resource, which is now -- and where a module is fetched over
            # HTTP, that is while the server serving it is still several
            # startup steps from binding its port. Logging the URLs is what
            # makes that visible at all; verify_published_plugin_modules
            # checks them once the API is up.
            logger.info(
                "Published %d WasmPlugin resources in namespace %s: %s",
                len(plugin_list),
                cfg.gateway_namespace,
                ", ".join(
                    f"{name}={spec.url}" for name, spec in plugin_list if spec.url
                ),
            )

        try:
            asyncio.run(prepare())
        except asyncio.CancelledError:
            raise
        except Exception as e:
            raise RuntimeError("Failed to initialize gateway resources") from e
