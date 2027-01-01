import re
from copy import deepcopy
from enum import Enum
from pathlib import Path
from urllib.parse import urlsplit
from kubernetes_asyncio import client
from kubernetes_asyncio.client import V1ObjectMeta
from typing import List, Optional, Dict, Any, Tuple
from pydantic import BaseModel, Field

from gpustack.utils.engine_endpoints import ENGINE_PRIVATE_SEGMENTS
from gpustack.utils.engine_sleep import ENGINE_SLEEP_MANAGEMENT_PATHS
from gpustack.utils.network import is_ipaddress

# --- McpBridge Data Structures (Pydantic) ---

GROUP = "networking.istio.io"
VERSION = "v1alpha3"
PLURAL = "envoyfilters"
HIGRESS_DEFAULT_CONFIG = Path("/etc/gpustack/data/defaultConfig")
HIGRESS_CONFIGMAP = "configmaps/higress-config.yaml"

_HCM = "envoy.filters.network.http_connection_manager"
_HCM_TYPE = (
    "type.googleapis.com/envoy.extensions.filters.network."
    "http_connection_manager.v3.HttpConnectionManager"
)
_ROUTER = "envoy.filters.http.router"
_CLUSTER = "gpustack-otlp-traces"


class ApplyToStringEnum(str, Enum):
    INVALID = "INVALID"
    LISTENER = "LISTENER"
    FILTER_CHAIN = "FILTER_CHAIN"
    NETWORK_FILTER = "NETWORK_FILTER"
    HTTP_FILTER = "HTTP_FILTER"
    ROUTE_CONFIGURATION = "ROUTE_CONFIGURATION"
    VIRTUAL_HOST = "VIRTUAL_HOST"
    HTTP_ROUTE = "HTTP_ROUTE"
    CLUSTER = "CLUSTER"
    EXTENSION_CONFIG = "EXTENSION_CONFIG"
    BOOTSTRAP = "BOOTSTRAP"
    LISTENER_FILTER = "LISTENER_FILTER"


class MatchContextEnum(str, Enum):
    ANY = "ANY"
    SIDECAR_INBOUND = "SIDECAR_INBOUND"
    SIDECAR_OUTBOUND = "SIDECAR_OUTBOUND"
    GATEWAY = "GATEWAY"


class OperationStringEnum(str, Enum):
    INVALID = "INVALID"
    MERGE = "MERGE"
    ADD = "ADD"
    REMOVE = "REMOVE"
    INSERT_BEFORE = "INSERT_BEFORE"
    INSERT_AFTER = "INSERT_AFTER"
    INSERT_FIRST = "INSERT_FIRST"
    REPLACE = "REPLACE"


class PatchFilterClassEnum(str, Enum):
    UNSPECIFIED = "UNSPECIFIED"
    AUTHN = "AUTHN"
    AUTHZ = "AUTHZ"
    STATS = "STATS"


class RouteActionEnum(str, Enum):
    ANY = "ANY"
    ROUTE = "ROUTE"
    REDIRECT = "REDIRECT"
    DIRECT_RESPONSE = "DIRECT_RESPONSE"


class WorkloadSelector(BaseModel):
    labels: Optional[Dict[str, str]] = Field(default_factory=dict)


class PolicyTargetReference(BaseModel):
    group: str
    kind: str
    name: str
    namespace: str = ""


class ProxyMatch(BaseModel):
    proxyVersion: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None


class ListenerMatch(BaseModel):
    portNumber: Optional[int] = None
    portName: Optional[str] = None
    filterChain: Optional[Dict[str, Any]] = None
    listenerFilter: Optional[str] = None
    name: Optional[str] = None


class VirtualHostMatchRoute(BaseModel):
    name: Optional[str] = None
    action: Optional[RouteActionEnum] = None


class VirtualHostMatch(BaseModel):
    name: Optional[str] = None
    domainName: Optional[str] = None
    route: Optional[VirtualHostMatchRoute] = None


class RouteConfigurationMatch(BaseModel):
    portNumber: Optional[int] = None
    portName: Optional[str] = None
    gateway: Optional[str] = None
    vhost: Optional[VirtualHostMatch] = None
    name: Optional[str] = None


class ClusterMatch(BaseModel):
    portNumber: Optional[int] = None
    service: Optional[str] = None
    subset: Optional[str] = None
    name: Optional[str] = None


class MatchObjectType(BaseModel):
    listener: Optional[ListenerMatch] = None
    routeConfiguration: Optional[RouteConfigurationMatch] = None
    cluster: Optional[ClusterMatch] = None


class EnvoyConfigObjectMatch(MatchObjectType):
    context: MatchContextEnum
    proxy: Optional[ProxyMatch] = None


class Patch(BaseModel):
    operation: OperationStringEnum
    value: Optional[Dict[str, Any]] = None
    filterClass: Optional[PatchFilterClassEnum] = None


class EnvoyConfigPatchObject(BaseModel):
    applyTo: ApplyToStringEnum
    match: Optional[EnvoyConfigObjectMatch] = None
    patch: Optional[Patch] = None


class EnvoyFilterSpec(BaseModel):
    workloadSelector: Optional[WorkloadSelector] = None
    targetRefs: Optional[List[PolicyTargetReference]] = None
    configPatches: Optional[List[EnvoyConfigPatchObject]] = None
    priority: Optional[int] = None


class EnvoyFilter(BaseModel):
    apiVersion: str = f"{GROUP}/{VERSION}"
    kind: str = "EnvoyFilter"
    metadata: Optional[Dict[str, Any]] = Field(default_factory=dict)
    spec: Optional[EnvoyFilterSpec] = None

    def parse_metadata(self) -> V1ObjectMeta:
        """
        Parse the metadata dictionary into a V1ObjectMeta object.
        """
        return V1ObjectMeta(**self.metadata) if self.metadata else V1ObjectMeta()


class NetworkingIstioIoV1Alpha3Api:
    def __init__(self, api_client: client.ApiClient):
        self.custom_api = client.CustomObjectsApi(api_client)

    async def edit_envoyfilter(
        self, namespace: str, name: str, body: EnvoyFilter
    ) -> Dict[str, Any]:
        """Edit (replace) a EnvoyFilter resource."""
        return await self.custom_api.replace_namespaced_custom_object(
            GROUP,
            VERSION,
            namespace,
            PLURAL,
            name,
            (
                body.model_dump(by_alias=True, exclude_none=True)
                if isinstance(body, EnvoyFilter)
                else body
            ),
        )

    async def create_envoyfilter(
        self, namespace: str, body: EnvoyFilter
    ) -> Dict[str, Any]:
        """Create a EnvoyFilter resource in the given namespace."""
        return await self.custom_api.create_namespaced_custom_object(
            GROUP,
            VERSION,
            namespace,
            PLURAL,
            (
                body.model_dump(by_alias=True, exclude_none=True)
                if isinstance(body, EnvoyFilter)
                else body
            ),
        )

    async def get_envoyfilter(self, namespace: str, name: str) -> Dict[str, Any]:
        """Get a EnvoyFilter resource by name."""
        return await self.custom_api.get_namespaced_custom_object(
            GROUP, VERSION, namespace, PLURAL, name
        )

    async def list_envoyfilters(
        self, namespace: str, label_selector: Optional[str] = None
    ) -> Dict[str, Any]:
        """List all EnvoyFilter resources in the given namespace."""
        return await self.custom_api.list_namespaced_custom_object(
            GROUP, VERSION, namespace, PLURAL, label_selector=label_selector
        )

    async def patch_envoyfilter(
        self, namespace: str, name: str, body: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Patch a EnvoyFilter resource."""
        return await self.custom_api.patch_namespaced_custom_object(
            GROUP, VERSION, namespace, PLURAL, name, body
        )

    async def delete_envoyfilter(
        self, namespace: str, name: str, body: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Delete a EnvoyFilter resource."""
        return await self.custom_api.delete_namespaced_custom_object(
            GROUP, VERSION, namespace, PLURAL, name, body=body
        )


# Request headers that scaling relies on and only the gateway itself writes, for the
# next pass of a request. A later pass is a redirect inside the gateway, so a client
# has no business sending them.
INTERNAL_REQUEST_HEADERS = (
    # Set by gpustack-lb: the deployment the request counts for.
    "x-gpustack-lb-origin",
    "x-higress-fallback-from",
    # Names the upstream, which can be the entry of a deployment.
    "x-higress-target-cluster",
    # Belongs to the route that names all upstreams, which no request may take.
    "x-gpustack-upstreams",
)

# Envoy puts this on the requests it creates itself by a redirect, and takes it
# off what clients send, except those from an address it trusts.
_REDIRECT_MARK = "x-envoy-internal-route"


def _no_internal_addresses() -> Dict[str, Any]:
    """The ``internal_address_config`` of a listener that trusts no client.

    Envoy also trusts private addresses if the list of trusted ones is empty,
    and older versions if there is none. So the list names an address nobody
    has: 192.0.2.1 is reserved for documentation. Every filter that sets this
    field of the listener sets the same value, so the order in which the gateway
    applies them does not matter.
    """
    return {"cidr_ranges": [{"address_prefix": "192.0.2.1", "prefix_len": 32}]}


def get_internal_headers_envoyfilter(
    name: str, namespace: str, labels: Optional[Dict[str, str]] = None
) -> EnvoyFilter:
    """Protect the public model-proxy boundary before plugin and route selection.

    It is the first HTTP filter, so no plugin and no route match sees them. The
    filter chain runs again for a redirect, whose headers have to stay; only the
    mark tells the two apart. ``internal_only_headers`` of the route
    configuration would be the obvious place, but Higress selects routes by
    scope, and Envoy cleans the headers without knowing the scope yet.

    Envoy keeps the mark on what an address it trusts sends, see
    ``_no_internal_addresses``.
    """
    removals = "\n".join(
        f'    headers:remove("{header}")' for header in INTERNAL_REQUEST_HEADERS
    )
    management_paths = ", ".join(
        f'["{name}"] = true'
        for name in sorted(ENGINE_SLEEP_MANAGEMENT_PATHS | ENGINE_PRIVATE_SEGMENTS)
    )
    script = (
        f"local engine_management_paths = {{ {management_paths} }}\n"
        "local function is_engine_management_path(raw)\n"
        '  local path = (raw or ""):match("^[^?]*")\n'
        '  path = path:gsub("%%(%x%x)", function(hex)\n'
        "    return string.char(tonumber(hex, 16))\n"
        "  end):lower()\n"
        "  local parts = {}\n"
        '  for part in path:gmatch("[^/]+") do\n'
        '    if part == ".." then\n'
        "      if #parts > 0 then table.remove(parts) end\n"
        '    elseif part ~= "." then\n'
        "      table.insert(parts, part)\n"
        "    end\n"
        "  end\n"
        '  if parts[1] ~= "model" or parts[2] ~= "proxy" then\n'
        "    return false\n"
        "  end\n"
        '  local index = (parts[3] or ""):match("^%d+$") and 4 or 3\n'
        "  return engine_management_paths[parts[index]] == true\n"
        "end\n"
        "function envoy_on_request(handle)\n"
        "  local headers = handle:headers()\n"
        '  if is_engine_management_path(headers:get(":path")) then\n'
        '    handle:respond({[":status"] = "404"}, "Not found")\n'
        "    return\n"
        "  end\n"
        f'  if headers:get("{_REDIRECT_MARK}") ~= "true" then\n'
        f"{removals}\n"
        "  end\n"
        "end\n"
    )
    return EnvoyFilter.model_validate(
        {
            "metadata": {"name": name, "namespace": namespace, "labels": labels or {}},
            "spec": {
                "configPatches": [
                    _merge_http_filter(
                        "NETWORK_FILTER",
                        {"name": _HCM},
                        {
                            "name": _HCM,
                            "typed_config": {
                                "@type": _HCM_TYPE,
                                "internal_address_config": _no_internal_addresses(),
                            },
                        },
                    ),
                    {
                        "applyTo": "HTTP_FILTER",
                        "match": {
                            "context": "GATEWAY",
                            "listener": {"filterChain": {"filter": {"name": _HCM}}},
                        },
                        "patch": {
                            "operation": "INSERT_FIRST",
                            "value": {
                                "name": name,
                                "typed_config": {
                                    "@type": (
                                        "type.googleapis.com/envoy.extensions."
                                        "filters.http.lua.v3.Lua"
                                    ),
                                    "default_source_code": {"inline_string": script},
                                },
                            },
                        },
                    },
                ]
            },
        }
    )


# The redirect budget a route gets when it carries no LB policy section.
# A backstop only: the LB plugin ends an exhausted request itself (its
# budgets ride the matchRule), and this bounds the loop when upstreams keep
# answering with redirectable statuses.
DEFAULT_MAX_INTERNAL_REDIRECTS = 10

# Response header telling Envoy not to retry the request on another upstream host.
# Stripped on the route before returning the response to downstream clients.
ENVOY_RATELIMITED_HEADER = "x-envoy-ratelimited"

# Response header by which a Server asks for the opposite: it stops, and the
# request it held was not sent to an engine, so another Server may take it.
RETRY_ELSEWHERE_HEADER = "x-gpustack-retry-elsewhere"

# Response header the LB plugin sets on its OWN rejection: "this request is
# final, do not re-enter". The value is the verdict; gpustack-lb's reject.go
# and this tuple must agree -- the redirect predicate below enumerates the
# values rather than matching "header present", because the TypedStruct path
# this config travels drops the empty google_re2 message a presence regex
# needs (the gateway NACKs it: "engine_type is required").
# All three of the plugin's verdicts: "pin_miss" answers a video follow-up
# whose pinned instance is gone, and a model route of the video category
# does carry such pins -- its self-routing id resolves through the route's
# alias and its ingress name matches videoIdRewriteOnRouteNamePrefix.
# Re-entering would only miss the pin again.
#
# "model_denied" is not gpustack-lb's but ai-proxy's: the model the request
# named is not one the delivered entry declares, and re-entering the route
# would only re-select and be denied again. Listed here before the plugin
# that emits it ships, so the predicate already excludes it when that plugin
# is pinned; with the plugin this server ships against the reason never
# appears and the entry is inert.
LB_REJECTION_HEADER = "x-gpustack-lb-reject"
LB_REJECTION_REASONS = (
    "no_candidate",
    "max_inflight",
    "pin_miss",
    "model_denied",
)

# Response predicates take a status class ("4xx") or an exact code ("503").
# Exact codes exist because the LB re-selection trigger is one connectivity
# code: a whole 5xx class would also re-enter deterministic application
# errors (an over-long prompt's 400, an engine's 500) and let the pool-drain
# chain end in the plugin's no_candidate 503, masking the real error. The
# matcher runs on the bundled gateway (Envoy 1.36), so it stays within the
# inputs that release ships: a local-reply discriminator exists in Envoy
# but only from 1.38, and rendering it would NACK the whole route patch.
_STATUS_CLASS_RE = re.compile(r"^[1-5]xx$")
_STATUS_CODE_RE = re.compile(r"^[1-5][0-9]{2}$")


def get_4xx_5xx_fallback_value(
    ingress_name: str,
    fallback_header: str = "x-higress-fallback-from",
    extra_req_headers: Optional[Dict[str, str]] = None,
    include_response_headers: bool = True,
    max_internal_redirects: Optional[int] = None,
    fallback_status_codes: Optional[List[str]] = None,
) -> Dict[str, Any]:
    response_headers = [
        {
            "append": False,
            "header": {"key": fallback_header, "value": ingress_name},
        }
    ]
    request_headers = response_headers.copy()
    if extra_req_headers:
        for key, value in extra_req_headers.items():
            request_headers.append(
                {
                    "append": False,
                    "header": {"key": key, "value": value},
                }
            )

    redirect_policy = {
        "keep_original_response_code": False,
        # A backstop against loops, not the mechanism: a dead end
        # terminates on the plugin's first rejection and the number of
        # passes is bounded by the plugin's re-selection budgets. The LB
        # reconciler sizes it per route as 2 + the two budgets: the hop
        # into the fallback tier and the terminal pass, plus one per
        # re-selection.
        "max_internal_redirects": (
            DEFAULT_MAX_INTERNAL_REDIRECTS
            if max_internal_redirects is None
            else max_internal_redirects
        ),
        # Deliberately false. Only_redirect_upstream_code sounds like the
        # right switch for "leave the LB plugin's own rejection alone", but a
        # candidate whose endpoint is down (UC/UF) or times out (UT) yields an
        # Envoy-synthesised 503/504 as well -- and those MUST still re-select.
        # Measured with it true: a route pinned to a dead port with a healthy
        # fallback returned Envoy's bare 503 to the client, no redirect at
        # all. The plugin's rejection is singled out by header instead, in
        # the predicate below.
        "only_redirect_upstream_code": False,
        "request_headers_to_add": request_headers,
        "use_original_request_body": True,
        "use_original_request_uri": True,
    }
    # The marker on the RESPONSE side leaks the internal-redirect state to
    # the client (it lands on the final response whenever a redirect fired).
    # Consumers (the fallback ingress matcher, gpustack-lb's re-selection)
    # only ever read the REQUEST-side header, so callers driving the LB
    # re-selection path pass include_response_headers=False.
    if include_response_headers:
        redirect_policy["response_headers_to_add"] = response_headers

    action = {
        "name": "action",
        "typed_config": {
            "@type": "type.googleapis.com/udpa.type.v1.TypedStruct",
            "type_url": "type.googleapis.com/envoy.extensions.http.custom_response.redirect_policy.v3.RedirectPolicy",
            "value": redirect_policy,
        },
    }

    def predicate_response_code(code: str) -> Dict[str, Any]:
        if _STATUS_CLASS_RE.match(code):
            return {
                "single_predicate": {
                    "input": {
                        "name": f"{code}_response",
                        "typed_config": {
                            "@type": "type.googleapis.com/envoy.type.matcher.v3.HttpResponseStatusCodeClassMatchInput"
                        },
                    },
                    "value_match": {"exact": code},
                }
            }
        return {
            "single_predicate": {
                "input": {
                    "name": f"response_{code}",
                    "typed_config": {
                        "@type": "type.googleapis.com/envoy.type.matcher.v3.HttpResponseStatusCodeMatchInput"
                    },
                },
                # The code input serializes the status as a string, so the
                # StringMatcher has to compare against one.
                "value_match": {"exact": code},
            }
        }

    # The LB plugin's own rejection carries LB_REJECTION_HEADER with one of
    # LB_REJECTION_REASONS; every other response matching the configured
    # codes -- upstream errors, connection failures, timeouts -- re-enters
    # the route so re-selection can find a healthy peer.
    def predicate_lb_rejection(reason: str) -> Dict[str, Any]:
        return {
            "single_predicate": {
                "input": {
                    "name": f"lb_{reason}",
                    "typed_config": {
                        "@type": "type.googleapis.com/envoy.type.matcher.v3.HttpResponseHeaderMatchInput",
                        "header_name": LB_REJECTION_HEADER,
                    },
                },
                "value_match": {"exact": reason},
            }
        }

    codes = (
        sorted(
            {
                code.value if isinstance(code, Enum) else str(code)
                for code in fallback_status_codes
            }
        )
        if fallback_status_codes is not None
        else ["4xx", "5xx"]
    )
    if not codes:
        raise ValueError("fallback_status_codes must not be empty")
    invalid = [
        code
        for code in codes
        if not (_STATUS_CLASS_RE.match(code) or _STATUS_CODE_RE.match(code))
    ]
    if invalid:
        raise ValueError(f"Invalid fallback status codes: {invalid}")

    # Envoy's PredicateList (or_matcher) requires min_items: 2, so a single
    # status class must use single_predicate directly.
    predicates = [predicate_response_code(code) for code in codes]
    status_predicate = (
        predicates[0]
        if len(predicates) == 1
        else {"or_matcher": {"predicate": predicates}}
    )

    # matcher
    matcher = {
        "on_match": {"action": action},
        "predicate": {
            "and_matcher": {
                "predicate": [
                    status_predicate,
                    {
                        "not_matcher": {
                            "or_matcher": {
                                "predicate": [
                                    predicate_lb_rejection(reason)
                                    for reason in LB_REJECTION_REASONS
                                ]
                            }
                        }
                    },
                ]
            }
        },
    }

    # custom_response_matcher
    custom_response_matcher = {"matcher_list": {"matchers": [matcher]}}

    typed_per_filter_config = {
        "typed_per_filter_config": {
            "envoy.filters.http.custom_response": {
                "@type": "type.googleapis.com/udpa.type.v1.TypedStruct",
                "type_url": "type.googleapis.com/envoy.extensions.filters.http.custom_response.v3.CustomResponse",
                "value": {"custom_response_matcher": custom_response_matcher},
            }
        }
    }
    return typed_per_filter_config


def get_ingress_fallback_envoyfilter(
    ingress_name: str,
    namespace: str,
    fallback_header: str = "x-higress-fallback-from",
    labels: Optional[Dict[str, str]] = None,
    extra_req_headers: Optional[Dict[str, str]] = None,
    include_response_headers: bool = True,
    max_internal_redirects: Optional[int] = None,
    fallback_status_codes: Optional[List[str]] = None,
    route_name: Optional[str] = None,
) -> EnvoyFilter:
    """Build the per-route fallback redirect EnvoyFilter.

    ``route_name`` is the Istio route name the patch matches: the
    namespace-qualified ingress name when the ingress lives outside the
    gateway namespace. It defaults to ``ingress_name``, the bare name that
    also names the CR and is the ``fallback_header`` value.
    """
    object_match = EnvoyConfigObjectMatch(
        context=MatchContextEnum.GATEWAY,
        routeConfiguration=RouteConfigurationMatch(
            vhost=VirtualHostMatch(
                route=VirtualHostMatchRoute(
                    name=route_name or ingress_name,
                ),
            ),
        ),
    )
    envoyfilter = EnvoyFilter(
        metadata={
            "name": ingress_name,
            "namespace": namespace,
            "labels": labels or {},
        },
        spec=EnvoyFilterSpec(
            configPatches=[
                EnvoyConfigPatchObject(
                    applyTo=ApplyToStringEnum.HTTP_ROUTE,
                    match=object_match,
                    patch=Patch(
                        operation=OperationStringEnum.MERGE,
                        value={
                            **get_4xx_5xx_fallback_value(
                                ingress_name,
                                fallback_header,
                                extra_req_headers,
                                include_response_headers=include_response_headers,
                                max_internal_redirects=max_internal_redirects,
                                fallback_status_codes=fallback_status_codes,
                            ),
                            "response_headers_to_remove": [ENVOY_RATELIMITED_HEADER],
                        },
                    ),
                )
            ]
        ),
    )
    return envoyfilter


def wasm_plugin_filter_name(namespace: str, resource_name: str) -> str:
    """The HTTP filter name Envoy gives one WasmPlugin resource.

    Higress names the filter after the CR: ``<namespace>.<resource name>``
    under the ``extensions.istio.io/wasmplugin/`` prefix. This is the key a
    route's ``typed_per_filter_config`` has to use to address it.
    """
    return f"extensions.istio.io/wasmplugin/{namespace}.{resource_name}"


def get_route_wasm_disable_envoyfilter(
    name: str,
    namespace: str,
    route_name: str,
    plugin_names: List[str],
    gateway_namespace: str,
    labels: Optional[Dict[str, str]] = None,
) -> EnvoyFilter:
    """Build the EnvoyFilter that turns Wasm filters off on one route.

    ``route_name`` is the Istio route name the patch matches: the
    namespace-qualified ingress name when the ingress lives outside the
    gateway namespace, as in :func:`get_ingress_fallback_envoyfilter`.
    ``plugin_names`` are WasmPlugin resource names published in
    ``gateway_namespace``; the caller decides which ones to spare. Each gets
    an ``envoy.config.route.v3.FilterConfig`` with ``disabled: true``, which
    makes Envoy skip the filter when it builds the chain for a request on
    that route -- no filter context is created at all, so the request holds
    no Wasm VM generation open.
    """
    if not plugin_names:
        raise ValueError("plugin_names must not be empty")
    typed_per_filter_config = {
        wasm_plugin_filter_name(gateway_namespace, plugin): {
            "@type": "type.googleapis.com/envoy.config.route.v3.FilterConfig",
            "disabled": True,
        }
        for plugin in plugin_names
    }
    return EnvoyFilter(
        metadata={
            "name": name,
            "namespace": namespace,
            "labels": labels or {},
        },
        spec=EnvoyFilterSpec(
            configPatches=[
                EnvoyConfigPatchObject(
                    applyTo=ApplyToStringEnum.HTTP_ROUTE,
                    match=EnvoyConfigObjectMatch(
                        context=MatchContextEnum.GATEWAY,
                        routeConfiguration=RouteConfigurationMatch(
                            vhost=VirtualHostMatch(
                                route=VirtualHostMatchRoute(name=route_name),
                            ),
                        ),
                    ),
                    patch=Patch(
                        operation=OperationStringEnum.MERGE,
                        value={"typed_per_filter_config": typed_per_filter_config},
                    ),
                )
            ]
        ),
    )


def configure_higress_access_log_context(
    mesh: dict,
    defaults: dict,
    *,
    trace_enabled: bool,
    log_enabled: bool,
) -> bool:
    """Switch the bundled access-log format while preserving user formats."""
    default_format = defaults["accessLogFormat"]
    trace_format = default_format.replace(
        '"trace_id":"%REQ(X-B3-TRACEID)%"',
        '"traceparent":"%REQ(TRACEPARENT):55%"',
    )
    original = (defaults["accessLogEncoding"], default_format.strip())
    json_default = ("JSON", default_format.strip())
    traced = ("JSON", trace_format.strip())
    if not isinstance(mesh, dict) or not isinstance(mesh.get("accessLogFormat"), str):
        return False
    current = (mesh.get("accessLogEncoding"), mesh["accessLogFormat"].strip())
    if current not in (original, json_default, traced):
        return False
    encoding = "JSON" if trace_enabled or log_enabled else original[0]
    access_format = trace_format if trace_enabled else default_format
    if current == (encoding, access_format.strip()):
        return False
    mesh.update(accessLogEncoding=encoding, accessLogFormat=access_format)
    return True


def get_ingress_tracing_envoyfilter(
    name: str,
    namespace: str,
    endpoint: Optional[str],
    *,
    tls_dir: Optional[str] = None,
) -> EnvoyFilter:
    request_id_header = {
        "header": {"key": "x-gpustack-request-id", "value": "%REQ(X-REQUEST-ID)%"},
        "append_action": "ADD_IF_ABSENT",
    }
    hcm = {
        "@type": _HCM_TYPE,
        # No client is internal, not even one with a private IP, so
        # Envoy always assigns a fresh X-Request-Id (avoiding duplicate client
        # IDs collapsing usage records) and strips internal-only headers before
        # extracting trace context.
        "internal_address_config": _no_internal_addresses(),
        # Local replies can leave the filter chain before the gateway plugin runs.
        "local_reply_config": {
            "mappers": [
                {
                    "filter": {"not_health_check_filter": {}},
                    "headers_to_add": [deepcopy(request_id_header)],
                }
            ]
        },
    }
    patches = []
    if endpoint:
        cluster, tracing = _ingress_trace_config(endpoint)
        if tls_dir:
            host = urlsplit(f"//{endpoint}").hostname
            context = {
                "tls_certificates": [
                    {
                        "certificate_chain": {"filename": f"{tls_dir}/client.crt"},
                        "private_key": {"filename": f"{tls_dir}/client.key"},
                    }
                ],
                "validation_context": {
                    "trusted_ca": {"filename": f"{tls_dir}/ca.crt"},
                    "match_typed_subject_alt_names": [
                        {
                            "san_type": ("IP_ADDRESS" if is_ipaddress(host) else "DNS"),
                            "matcher": {"exact": host},
                        }
                    ],
                },
            }
            cluster["transport_socket"] = {
                "name": "envoy.transport_sockets.tls",
                "typed_config": {
                    "@type": (
                        "type.googleapis.com/envoy.extensions.transport_sockets.tls.v3."
                        "UpstreamTlsContext"
                    ),
                    **({"sni": host} if not is_ipaddress(host) else {}),
                    "common_tls_context": context,
                },
            }
        patches.append(
            {
                "applyTo": "CLUSTER",
                "match": {"context": "GATEWAY"},
                "patch": {"operation": "ADD", "value": cluster},
            }
        )
        hcm["tracing"] = tracing

    patches.append(
        _merge_http_filter(
            "NETWORK_FILTER", {"name": _HCM}, {"name": _HCM, "typed_config": hcm}
        )
    )
    if endpoint:
        patches.append(
            _merge_http_filter(
                "HTTP_FILTER",
                {"name": _HCM, "subFilter": {"name": _ROUTER}},
                {
                    "name": _ROUTER,
                    "typed_config": {
                        "@type": (
                            "type.googleapis.com/envoy.extensions.filters.http."
                            "router.v3.Router"
                        ),
                        "start_child_span": True,
                    },
                },
            )
        )
    patches.append(
        {
            "applyTo": "ROUTE_CONFIGURATION",
            "match": {"context": "GATEWAY"},
            "patch": {
                "operation": "MERGE",
                "value": {
                    "response_headers_to_add": [request_id_header],
                    **(
                        {
                            "internal_only_headers": [
                                "traceparent",
                                "tracestate",
                            ]
                        }
                        if endpoint
                        else {}
                    ),
                },
            },
        }
    )
    return EnvoyFilter.model_validate(
        {
            "metadata": {"name": name, "namespace": namespace, "resourceVersion": "1"},
            "spec": {"configPatches": patches},
        }
    )


def _ingress_trace_config(endpoint: str) -> Tuple[dict, dict]:
    address = urlsplit(f"//{endpoint}")
    host = address.hostname
    if is_ipaddress(host):
        discovery = {"type": "STATIC"}
    else:
        discovery = {"type": "STRICT_DNS", "dns_lookup_family": "V4_PREFERRED"}

    cluster = {
        "name": _CLUSTER,
        **discovery,
        "connect_timeout": "1s",
        "load_assignment": {
            "cluster_name": _CLUSTER,
            "endpoints": [
                {
                    "lb_endpoints": [
                        {
                            "endpoint": {
                                "address": {
                                    "socket_address": {
                                        "address": host,
                                        "port_value": address.port,
                                    }
                                }
                            }
                        }
                    ]
                }
            ],
        },
        "typed_extension_protocol_options": {
            "envoy.extensions.upstreams.http.v3.HttpProtocolOptions": {
                "@type": (
                    "type.googleapis.com/envoy.extensions.upstreams.http.v3."
                    "HttpProtocolOptions"
                ),
                "explicit_http_config": {"http2_protocol_options": {}},
            }
        },
    }
    tracing = {
        "random_sampling": {"value": 100},
        # Envoy's default http.url tag includes the original path and query.
        "max_path_tag_length": 0,
        "custom_tags": [
            {"tag": "gpustack.request_id", "request_header": {"name": "x-request-id"}}
        ],
        "provider": {
            "name": "envoy.tracers.opentelemetry",
            "typed_config": {
                "@type": "type.googleapis.com/envoy.config.trace.v3.OpenTelemetryConfig",
                "service_name": "gpustack.higress",
                "grpc_service": {
                    "envoy_grpc": {"cluster_name": _CLUSTER},
                    "timeout": "3s",
                },
            },
        },
    }
    return cluster, tracing


def _merge_http_filter(apply_to: str, match: dict, value: dict) -> dict:
    return {
        "applyTo": apply_to,
        "match": {
            "context": "GATEWAY",
            "listener": {"filterChain": {"filter": match}},
        },
        "patch": {"operation": "MERGE", "value": value},
    }
