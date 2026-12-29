from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from kubernetes.client.rest import ApiException
from packaging.version import Version

from gpustack.config.config import GatewayPluginEntry
from gpustack.gateway import (
    delegated_mcp_provider_rule,
    generate_mirror_ingress,
    mcp_provider_plugin,
)
from gpustack.gateway.ext_auth import (
    mcp_server_prefix,
    model_route_prefix,
    route_match_regexes,
    route_policy_lists,
)
from gpustack.gateway.utils import (
    MCP_HUB_PATH,
    _is_higress_annotation,
    default_mcp_bridge_name,
    ensure_mcp_server_ingress,
    generate_mcp_server_ingress,
    mcp_hub_owner_and_slug,
    mcp_hub_tool_namespace,
    mcp_server_ingress_names_for_plugins,
    mcp_server_public_path,
    mcp_server_registry,
    mcp_server_registry_name,
    mcp_server_upstream_path,
)
from gpustack.schemas.mcp_servers import (
    McpServerAuthzEnum,
    McpServerStateEnum,
)
from gpustack.schemas.model_routes import AccessPolicyEnum
from gpustack.server.bus import EventType
from gpustack.server.gateway_auth_reconciler import (
    RouteRule,
    build_skippable_routes,
)


def _cfg(namespace="default", gateway_namespace="higress-system"):
    cfg = MagicMock()
    cfg.get_namespace.return_value = namespace
    cfg.gateway_namespace = gateway_namespace
    cfg.gateway_plugin = {
        "gpustack-ext-auth": GatewayPluginEntry(url="oci://example.com/ext-auth:1"),
        "transformer": GatewayPluginEntry(url="oci://example.com/transformer:1"),
    }
    return cfg


def _server(**overrides):
    fields = {
        "id": 7,
        "slug": "docs",
        "endpoint_url": "https://mcp.example.com/mcp",
        "transport": "streamable_http",
        "auth": None,
        "state": "enabled",
        "access_policy": AccessPolicyEnum.AUTHED,
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


@pytest.mark.parametrize(
    "owner,slug,expected",
    [
        ("default", "docs", "/mcp/default/docs"),
        ("org1", "docs", "/mcp/org1/docs"),
        (None, "docs", "/mcp/default/docs"),
    ],
)
def test_the_public_path_is_owner_and_slug(owner, slug, expected):
    assert mcp_server_public_path(owner, slug) == expected


def test_a_hostname_registry_is_dns_with_the_real_port():
    registry = mcp_server_registry(_server())
    assert registry.name == "mcp-server-7"
    assert registry.type == "dns"
    assert registry.domain == "mcp.example.com"
    assert registry.port == 443
    assert registry.protocol == "https"


def test_an_ip_registry_is_static_and_carries_the_port_in_the_domain():
    server = _server(endpoint_url="http://10.1.2.3:8080/mcp")
    registry = mcp_server_registry(server)
    assert registry.type == "static"
    assert registry.domain == "10.1.2.3:8080"
    # Higress reaches a static service on 80 and reads the real port out of
    # the domain; the registry's port is the cluster's, not the upstream's.
    assert registry.port == 80


def _ingress(server, public_path="/mcp/default/docs", hub_namespace="docs"):
    return generate_mcp_server_ingress(
        ingress_name="mcp-server-7",
        namespace="default",
        server=server,
        public_path=public_path,
        hub_namespace=hub_namespace,
        registry=mcp_server_registry(server),
    )


def _path_matches(path, request_path):
    """Whether one Ingress path claims a request path, by Kubernetes semantics."""
    if path.path_type == "Exact" and request_path == path.path:
        return True
    if path.path_type == "Prefix" and (
        request_path == path.path
        or request_path.startswith(path.path.rstrip("/") + "/")
    ):
        return True
    return False


def _matches(rule, request_path):
    """Whether an Ingress rule claims a request path."""
    return any(_path_matches(path, request_path) for path in rule.http.paths)


def _selected_path(rule, request_path):
    """The path a request selects, by Kubernetes precedence: Exact first,
    then the longest Prefix."""
    matches = [path for path in rule.http.paths if _path_matches(path, request_path)]
    exact = [path for path in matches if path.path_type == "Exact"]
    if exact:
        return exact[0]
    return max(matches, key=lambda path: len(path.path.rstrip("/")))


def test_the_ingress_is_selected_by_the_asserted_server_header_and_its_paths():
    ingress = _ingress(_server())
    annotations = ingress.metadata.annotations
    assert annotations["higress.io/destination"] == "mcp-server-7.dns:443"
    # The route is keyed on the server routing header the generic-proxy-router
    # asserts (from a direct request's public path, or a hub tools/call's tool
    # namespace) after dropping any client copy -- the MCP counterpart of the
    # x-higress-llm-model a model route is matched on. Its value is the hub's
    # spelling of the server, which the default Org spells as the bare slug.
    assert annotations["higress.io/exact-match-header-x-gpustack-mcp-server"] == "docs"
    assert "higress.io/request-header-control-update" not in annotations
    assert annotations["higress.io/upstream-vhost"] == "mcp.example.com"
    # The server's own endpoint path is the mcp-provider plugin's to apply
    # once the route is matched; the Ingress never rewrites the path, so
    # ext-auth and the usage meter see the path the client sent.
    assert "higress.io/rewrite-target" not in annotations
    paths = ingress.spec.rules[0].http.paths
    assert [(path.path, path.path_type) for path in paths] == [
        ("/mcp/default/docs", "Exact"),
        ("/mcp/default/docs/", "Exact"),
        ("/mcp-hub", "Exact"),
        ("/mcp-hub/", "Exact"),
    ]
    rule = ingress.spec.rules[0]
    assert _matches(rule, "/mcp/default/docs")
    assert _matches(rule, "/mcp/default/docs/")
    # A hub tools/call arrives on the hub path, dispatched here by the header.
    assert _matches(rule, "/mcp-hub")
    # A longer path names no server in the router's table, so no header is
    # asserted and the request falls through to the mirror route, where the
    # gateway answers 404 rather than proxying upstream.
    assert not _matches(rule, "/mcp/default/docs/xxx")


def test_the_ingress_asks_higress_for_no_mcp_server_handling():
    """v1 serves Streamable HTTP only, so the route is an ordinary prefix
    route: none of Higress' MCP server annotations, which would turn on its
    own session handling and the SSE message endpoint, may appear."""
    annotations = _ingress(_server()).metadata.annotations
    assert not [key for key in annotations if key.startswith("higress.io/mcp-server")]


def test_an_ip_endpoint_carries_no_upstream_vhost():
    ingress = _ingress(_server(endpoint_url="http://10.1.2.3:8080/mcp"))
    # The registry address is already the upstream host; a vhost would be
    # wrong for an IP-routed service.
    assert "higress.io/upstream-vhost" not in ingress.metadata.annotations


def test_a_root_streamable_endpoint_needs_no_upstream_path():
    ingress = _ingress(_server(endpoint_url="https://mcp.example.com"))
    assert "higress.io/rewrite-target" not in ingress.metadata.annotations


@pytest.mark.parametrize(
    "key,expected",
    [
        ("higress.io/rewrite-target", True),
        ("higress.io", True),
        ("higress.io.evil.example/rewrite-target", False),
        ("x-higress.io/rewrite-target", False),
        ("kubectl.kubernetes.io/last-applied-configuration", False),
    ],
)
def test_higress_annotations_are_matched_by_domain(key, expected):
    """The rewrite keeps and removes only Higress' own annotations, matched by
    the exact domain before the first ``/`` -- a plain prefix test would also
    treat ``higress.io.evil.example`` as Higress'."""
    assert _is_higress_annotation(key) is expected


@pytest.mark.parametrize(
    "endpoint_url,expected",
    [
        ("https://mcp.example.com/mcp", "/mcp"),
        ("https://mcp.example.com/mcp/", "/mcp/"),
        ("https://mcp.example.com/mcp?api-key=secret", "/mcp"),
        ("https://mcp.example.com/mcp#fragment", "/mcp"),
    ],
    ids=["path", "trailing-slash", "query", "fragment"],
)
def test_the_upstream_path_is_parsed_from_the_endpoint_url(endpoint_url, expected):
    """The server's endpoint path is what the mcp-provider plugin forwards to;
    it is derived from the endpoint URL alone -- query and fragment are not
    part of the path -- and carried in the plugin's rule as upstream_path."""
    assert mcp_server_upstream_path(endpoint_url) == expected


def test_an_endpoint_without_a_path_has_no_upstream_path():
    assert mcp_server_upstream_path("https://mcp.example.com") is None
    assert mcp_server_upstream_path("https://mcp.example.com/") is None


def test_a_server_outside_the_default_org_is_matched_by_its_owner_qualified_namespace():
    """Two Orgs may each own a server with one slug, so outside the default
    Org the hub -- and with it the Ingress's routing header -- spells the
    server as owner and slug; the default Org keeps the bare slug."""
    ingress = _ingress(
        _server(), public_path="/mcp/org-a/docs", hub_namespace="org-a_docs"
    )
    annotations = ingress.metadata.annotations
    assert (
        annotations["higress.io/exact-match-header-x-gpustack-mcp-server"]
        == "org-a_docs"
    )


@pytest.mark.parametrize(
    "owner_name,slug,want",
    [
        ("default", "docs", "docs"),
        (None, "docs", "docs"),
        ("org-a", "docs", "org-a_docs"),
        # An owner name may contain the separator; the slug never does.
        ("team_a", "docs", "team_a_docs"),
    ],
)
def test_the_hub_namespace_is_the_bare_slug_in_the_default_org_only(
    owner_name, slug, want
):
    assert mcp_hub_tool_namespace(owner_name, slug) == want


@pytest.mark.parametrize(
    "namespace,owner_name,slug",
    [
        ("docs", "default", "docs"),
        ("org-a_docs", "org-a", "docs"),
        ("team_a_docs", "team_a", "docs"),
        ("gpustack-helper", "default", "gpustack-helper"),
    ],
)
def test_the_hub_namespace_splits_back_on_the_last_separator(
    namespace, owner_name, slug
):
    """/token-auth resolves a dispatched hub call through this split, so it has
    to be the exact inverse of the spelling above whatever the owner name."""
    assert mcp_hub_owner_and_slug(namespace) == (owner_name, slug)


def test_the_plugin_rule_name_is_namespace_qualified_only_across_namespaces():
    assert (
        mcp_server_ingress_names_for_plugins(7, "default", "higress-system")
        == "default/mcp-server-7"
    )
    assert (
        mcp_server_ingress_names_for_plugins(7, "higress-system", "higress-system")
        == "mcp-server-7"
    )


def test_the_provider_cr_is_resident_and_at_the_forwarding_stage():
    spec = mcp_provider_plugin(
        _cfg(),
        [
            (
                "default/mcp-server-7",
                {
                    "auth": {"type": "bearer", "token": "upstream"},
                    "tools": [
                        {"name": "weather", "enabled": True, "policy": "authed"},
                        {
                            "name": "admin",
                            "enabled": True,
                            "policy": "allowed_principals",
                            "users": [7, 9],
                        },
                    ],
                },
            ),
            ("default/mcp-server-8", delegated_mcp_provider_rule()),
        ],
    )
    # The plugin stays resident so its per-route rules are actually evaluated;
    # a disabled plugin is never invoked and the ingress match cannot wake it.
    assert spec.defaultConfigDisable is False
    # A filter fault must not turn into an unauthenticated passthrough: the
    # plugin strips the caller's credential before adding the upstream one.
    assert spec.failStrategy == "FAIL_CLOSE"
    assert spec.phase == "UNSPECIFIED_PHASE"
    # After AUTHN/AUTHZ, and ahead of ai-proxy (100) so the upstream
    # credential is in place before the forwarding plugin runs.
    assert spec.priority == 115
    # The gate is the only thing in defaultConfig; per-server auth and tools
    # live in the match rules.
    assert spec.defaultConfig == {"route_match_regexes": [r"^default/mcp\-server\-"]}
    rule = spec.matchRules[0]
    assert rule.ingress == ["default/mcp-server-7"]
    assert rule.config["auth"] == {"type": "bearer", "token": "upstream"}
    assert rule.config["tools"] == [
        {"name": "weather", "enabled": True, "policy": "authed"},
        {
            "name": "admin",
            "enabled": True,
            "policy": "allowed_principals",
            "users": [7, 9],
        },
    ]
    # A delegated server's rule: no credential of its own, the caller's left
    # in place, authorization delegated to the server, and no tool table.
    delegated = spec.matchRules[1]
    assert delegated.ingress == ["default/mcp-server-8"]
    assert delegated.config == {
        "auth": {"type": "none"},
        "headers_to_remove": [],
        "delegate_authorization": True,
    }
    assert "tools" not in delegated.config


def test_the_delegated_rule_config_is_a_fresh_dict_per_call():
    """Each rule's config is handed to the CR builder and then serialised;
    two delegated servers must never share one mutable dict."""
    assert delegated_mcp_provider_rule() is not delegated_mcp_provider_rule()


def test_the_provider_route_gate_covers_the_mcp_family():
    """The gate has to cover the same routes the id lists name, or the plugin
    never reaches them at all."""
    spec = mcp_provider_plugin(_cfg(), [])

    assert spec.defaultConfig["route_match_regexes"] == [r"^default/mcp\-server\-"]


def _mirror_ingress(hostname=None, tls_secret_name=None):
    cfg = MagicMock()
    cfg.gateway_namespace = "higress-system"
    cfg.gateway_ingress_class = "higress"
    registry = SimpleNamespace(get_service_name_with_port=lambda: "gpustack.static:80")
    return generate_mirror_ingress(
        cfg=cfg,
        registry=registry,
        hostname=hostname,
        tls_secret_name=tls_secret_name,
    )


def test_the_mirror_ingress_routes_the_hub_exactly_to_the_control_plane():
    ingress = _mirror_ingress()

    annotations = ingress.metadata.annotations
    assert annotations["higress.io/destination"] == "gpustack.static:80"
    # The server already serves the hub at MCP_HUB_PATH; no rewrite is needed.
    assert "higress.io/rewrite-target" not in annotations
    rule = ingress.spec.rules[0]
    assert [(path.path, path.path_type) for path in rule.http.paths] == [
        (MCP_HUB_PATH, "Exact"),
        (f"{MCP_HUB_PATH}/", "Exact"),
        ("/", "Prefix"),
    ]
    assert _matches(rule, MCP_HUB_PATH)
    assert _selected_path(rule, MCP_HUB_PATH).path == MCP_HUB_PATH
    assert _selected_path(rule, f"{MCP_HUB_PATH}/").path == f"{MCP_HUB_PATH}/"
    # A longer path is not the hub's exact route: it falls to the
    # control-plane catch-all, where the server answers 404.
    assert _selected_path(rule, f"{MCP_HUB_PATH}/xxx").path == "/"
    backend = rule.http.paths[0].backend
    assert backend.resource.kind == "McpBridge"
    assert backend.resource.name == default_mcp_bridge_name


@pytest.mark.parametrize("namespace", ["higress-system", "default"])
def test_the_hub_route_is_outside_the_ext_auth_gate(namespace):
    """The hub lives on the control-plane mirror Ingress, whose name the
    ext-auth ``^mcp-server-`` gate does not claim. That is what leaves the
    session cookie intact for the hub's own authentication."""
    import re

    from gpustack import envs

    cfg = _cfg(namespace=namespace, gateway_namespace="higress-system")
    prefix = "" if namespace == "higress-system" else f"{namespace}/"
    route_name = f"{prefix}{envs.GATEWAY_MIRROR_INGRESS_NAME}"

    assert not any(
        re.match(pattern, route_name) for pattern in route_match_regexes(cfg)
    )
    provider = mcp_provider_plugin(cfg, [])
    assert not any(
        re.match(pattern, route_name)
        for pattern in provider.defaultConfig["route_match_regexes"]
    )


def test_a_server_with_no_credential_renders_an_explicit_none_auth():
    spec = mcp_provider_plugin(
        _cfg(), [("default/mcp-server-7", {"auth": {"type": "none"}, "tools": []})]
    )

    assert spec.matchRules[0].config == {
        "auth": {"type": "none"},
        "tools": [],
    }


def test_an_empty_rule_set_leaves_the_plugin_inert():
    spec = mcp_provider_plugin(_cfg(), [])

    # Resident but with no per-route rules: the plugin matches no route and so
    # injects nothing and enforces nothing.
    assert spec.defaultConfigDisable is False
    assert spec.matchRules == []


def test_the_gate_covers_the_mcp_family():
    """The gate has to cover the same routes the id lists name, or the plugin
    never reaches them at all."""
    assert route_match_regexes(_cfg()) == [
        r"^default/ai\-route\-route\-",
        r"^default/mcp\-server\-",
    ]


class _FakeSession:
    def __init__(self, model_rows, mcp_rows):
        self._model_rows = model_rows
        self._mcp_rows = mcp_rows

    async def exec(self, statement):
        rows = self._mcp_rows if "mcp_servers" in str(statement) else self._model_rows
        return SimpleNamespace(all=lambda: rows)


@pytest.mark.asyncio
async def test_mcp_servers_render_public_and_authed_but_not_allowed_principals():
    """``authed`` renders into ``authed_mcp_servers``, so it is not free: the
    plugin only skips locally for ids it is given. ``allowed_principals``
    renders nowhere -- its grants live on the server."""
    session = _FakeSession(
        model_rows=[],
        mcp_rows=[
            (7, AccessPolicyEnum.AUTHED),
            (8, AccessPolicyEnum.PUBLIC),
            (9, AccessPolicyEnum.ALLOWED_PRINCIPALS),
        ],
    )

    rules = await build_skippable_routes(session)

    assert rules == [
        RouteRule("mcp_server", 8, "public"),
        RouteRule("mcp_server", 7, "authed_mcp"),
    ]


@pytest.mark.parametrize("namespace", ["default", "higress-system", "other"])
def test_the_mcp_family_names_servers_by_id(namespace):
    """The MCP entry carries its own prefix and its own id lists. The prefix is
    namespace-qualified exactly like the model-route one, and the ids are
    strings because that is what the plugin parses back out of
    ``mcp-server-<id>``."""
    cfg = _cfg(namespace=namespace)

    lists = route_policy_lists(cfg, mcp_authed_ids=[7], mcp_public_ids=[8])

    assert lists == [
        {
            "_match_route_prefix_": [mcp_server_prefix(cfg)],
            "authed_mcp_servers": ["7"],
            "public_mcp_servers": ["8"],
        }
    ]
    assert all(
        isinstance(server_id, str) for server_id in lists[0]["authed_mcp_servers"]
    )
    assert all(
        isinstance(server_id, str) for server_id in lists[0]["public_mcp_servers"]
    )


def test_an_empty_mcp_family_is_not_rendered():
    """A family with no ids at all is omitted rather than left as a
    prefix-only entry, so an MCP-free deployment does not write a rule that
    matches every MCP route and says nothing."""
    assert route_policy_lists(_cfg(), [], [], [], []) is None
    assert route_policy_lists(_cfg(), [42], [], [], []) == [
        {
            "_match_route_prefix_": [model_route_prefix(_cfg())],
            "public_routes": ["42"],
        }
    ]


def test_the_registry_name_is_the_ingress_name():
    assert mcp_server_registry_name(7) == "mcp-server-7"


@pytest.mark.asyncio
async def test_an_ingress_read_failure_is_surfaced_not_swallowed():
    """A non-404 read failure (RBAC, an unavailable API server) leaves the
    route's real state unknown. Returning normally would let the reconcile
    mark the server Ready over an Ingress that was never written, so the error
    has to reach the controller, which records it and retries."""
    api = MagicMock()
    api.read_namespaced_ingress = AsyncMock(
        side_effect=ApiException(status=403, reason="Forbidden")
    )
    server = _server()

    # The retry wrapper is bypassed so the raise reaches the caller at once
    # instead of after its backoff; what is under test is that it raises.
    with pytest.raises(ApiException):
        await ensure_mcp_server_ingress.__wrapped__(
            ingress_name="mcp-server-7",
            ingress_class_name="higress",
            namespace="default",
            server=server,
            public_path="/mcp/default/docs",
            hub_namespace="docs",
            registry=mcp_server_registry(server),
            event_type=EventType.UPDATED,
            networking_api=api,
        )

    assert not api.create_namespaced_ingress.called
    assert not api.replace_namespaced_ingress.called


@pytest.mark.asyncio
async def test_registries_skip_builtin_and_disabled_servers(monkeypatch):
    """A delegated server is the control plane, reached on the backend the
    mirror ingress already registers, so a registry rendered from its endpoint
    would point the bridge at the control plane's public URL; a disabled
    server has no ingress to send traffic to its registry. Neither belongs in
    the bridge, matching the controller."""
    from gpustack.gateway import utils as gateway_utils

    captured = {}

    async def _ensure(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(gateway_utils, "ensure_mcp_bridge", _ensure)
    servers = [
        _server(id=7),
        _server(id=8, builtin=True),
        _server(id=9, state=McpServerStateEnum.DISABLED),
        _server(
            id=10,
            authz=McpServerAuthzEnum.DELEGATED,
            endpoint_url="https://gpustack.example.com/mcp",
        ),
    ]

    await gateway_utils.ensure_mcp_server_registries(
        servers=servers, namespace="higress-system", higress_api=MagicMock()
    )

    assert captured["desired_registries"] == [mcp_server_registry(servers[0])]


def test_a_delegated_ingress_keeps_the_downstream_host():
    """The control plane checks Host against its trusted hosts, so a route to
    it must not rewrite in the registry's name the way a name-virtualized
    external upstream needs."""
    from gpustack.gateway.client.networking_higress_io_v1_api import McpBridgeRegistry

    server = _server(
        id=8,
        slug="gpustack-helper",
        endpoint_url="https://gpustack.example.com/mcp",
        authz=McpServerAuthzEnum.DELEGATED,
    )
    registry = McpBridgeRegistry(
        type="dns",
        name="gpustack",
        port=8080,
        protocol="http",
        domain="gpustack.default.svc",
    )

    ingress = generate_mcp_server_ingress(
        ingress_name="mcp-server-8",
        namespace="default",
        server=server,
        public_path="/mcp/default/gpustack-helper",
        hub_namespace="gpustack-helper",
        registry=registry,
        preserve_downstream_host=True,
    )

    annotations = ingress.metadata.annotations
    assert (
        annotations["higress.io/destination"] == registry.get_service_name_with_port()
    )
    # The endpoint's path is where the request lands on the control plane,
    # and the mcp-provider rule is what applies it; the Ingress itself never
    # rewrites the path.
    assert "higress.io/rewrite-target" not in annotations
    assert "higress.io/upstream-vhost" not in annotations
    paths = [(path.path, path.path_type) for path in ingress.spec.rules[0].http.paths]
    assert paths == [
        ("/mcp/default/gpustack-helper", "Exact"),
        ("/mcp/default/gpustack-helper/", "Exact"),
        ("/mcp-hub", "Exact"),
        ("/mcp-hub/", "Exact"),
    ]
    # A governed server on a dns registry still gets the vhost rewrite.
    governed = generate_mcp_server_ingress(
        ingress_name="mcp-server-7",
        namespace="default",
        server=_server(),
        public_path="/mcp/default/docs",
        hub_namespace="docs",
        registry=registry,
    )
    assert (
        governed.metadata.annotations["higress.io/upstream-vhost"]
        == "gpustack.default.svc"
    )


def test_the_delegated_servers_get_their_own_ext_auth_entry():
    """The credential pass-through is a flattened entry keyed on the server
    ids: the ext-auth CR cannot carry a match rule without losing its policy
    lists, so the override rides ``_rules_`` instead."""
    cfg = _cfg()

    lists = route_policy_lists(cfg, mcp_authed_ids=[7, 8], mcp_delegated_ids=[8])

    assert lists == [
        {
            "_match_route_prefix_": [mcp_server_prefix(cfg)],
            "authed_mcp_servers": ["7", "8"],
        },
        {
            "_match_route_prefix_": [mcp_server_prefix(cfg)],
            "delegated_mcp_servers": ["8"],
            "upstream_request": {"headers_to_remove": []},
        },
    ]
    assert route_policy_lists(cfg, mcp_delegated_ids=[8]) == [
        {
            "_match_route_prefix_": [mcp_server_prefix(cfg)],
            "delegated_mcp_servers": ["8"],
            "upstream_request": {"headers_to_remove": []},
        }
    ]


def test_an_older_release_leaves_the_delegated_config_unrendered(monkeypatch):
    """The pass-through names a plugin behaviour the bundled release may not
    carry: ext-auth 0.6.0 applies the entry's empty removal list to every MCP
    route its prefix matches, and an older mcp-provider ignores the two fields.
    On such a release none of it is rendered -- no ext-auth entry, and the bare
    provider rule, which strips the credential and denies every tool."""
    monkeypatch.setattr("gpustack.gateway.plugins.plugin_release", Version("0.7.1"))
    cfg = _cfg()

    assert delegated_mcp_provider_rule() == {"auth": {"type": "none"}}
    assert route_policy_lists(cfg, mcp_delegated_ids=[8]) is None
    assert route_policy_lists(cfg, mcp_authed_ids=[7, 8], mcp_delegated_ids=[8]) == [
        {
            "_match_route_prefix_": [mcp_server_prefix(cfg)],
            "authed_mcp_servers": ["7", "8"],
        }
    ]
