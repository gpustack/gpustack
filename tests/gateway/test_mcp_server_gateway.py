from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import yaml

from gpustack import gateway
from gpustack.config.config import GatewayPluginEntry
from gpustack.gateway import (
    ensure_mcp_server_enabled,
    mcp_header_transformer_plugin,
    mcp_server_credential_req_rules,
)
from gpustack.gateway.ext_auth import (
    mcp_server_prefix,
    model_route_prefix,
    route_match_regexes,
    route_policy_lists,
)
from gpustack.gateway.utils import (
    _is_higress_annotation,
    generate_mcp_server_ingress,
    mcp_server_ingress_names_for_plugins,
    mcp_server_public_path,
    mcp_server_registry,
    mcp_server_registry_name,
)
from gpustack.schemas.model_routes import AccessPolicyEnum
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
        "upstream_path": None,
        "auth": None,
        "enabled": True,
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


def _ingress(server, public_path="/mcp/default/docs"):
    return generate_mcp_server_ingress(
        ingress_name="mcp-server-7",
        namespace="default",
        server=server,
        public_path=public_path,
        registry=mcp_server_registry(server),
    )


def test_the_ingress_routes_the_public_path_by_prefix():
    ingress = _ingress(_server())
    annotations = ingress.metadata.annotations
    assert annotations["higress.io/mcp-server"] == "enable"
    assert annotations["higress.io/mcp-server-match-rule-type"] == "prefix"
    assert annotations["higress.io/mcp-server-match-rule-value"] == "/mcp/default/docs"
    assert annotations["higress.io/mcp-server-upstream-type"] == "streamable"
    assert annotations["higress.io/destination"] == "mcp-server-7.dns:443"
    # /token-auth authorizes the path the plugin derives, so the server id
    # does not travel in a header -- and never reaches the external upstream.
    assert "higress.io/request-header-control-update" not in annotations
    assert annotations["higress.io/upstream-vhost"] == "mcp.example.com"
    # A Streamable server's own path is whatever its endpoint URL names.
    assert annotations["higress.io/rewrite-target"] == "/mcp"
    path = ingress.spec.rules[0].http.paths[0]
    assert path.path == "/mcp/default/docs"
    assert path.path_type == "Prefix"


def test_an_ip_endpoint_carries_no_upstream_vhost():
    ingress = _ingress(_server(endpoint_url="http://10.1.2.3:8080/mcp"))
    # The registry address is already the upstream host; a vhost would be
    # wrong for an IP-routed service.
    assert "higress.io/upstream-vhost" not in ingress.metadata.annotations


def test_an_sse_server_rewrites_to_the_upstream_sse_path():
    ingress = _ingress(_server(transport="sse"))
    assert ingress.metadata.annotations["higress.io/mcp-server-upstream-type"] == "sse"
    assert ingress.metadata.annotations["higress.io/rewrite-target"] == "/sse"


def test_a_root_streamable_endpoint_needs_no_rewrite():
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


def test_an_explicit_upstream_path_wins():
    ingress = _ingress(_server(transport="sse", upstream_path="/custom/sse"))
    assert ingress.metadata.annotations["higress.io/rewrite-target"] == "/custom/sse"


def test_the_plugin_rule_name_is_namespace_qualified_only_across_namespaces():
    assert (
        mcp_server_ingress_names_for_plugins(7, "default", "higress-system")
        == "default/mcp-server-7"
    )
    assert (
        mcp_server_ingress_names_for_plugins(7, "higress-system", "higress-system")
        == "mcp-server-7"
    )


def test_credential_rules_strip_the_caller_key_before_adding_the_upstream_one():
    rules = mcp_server_credential_req_rules({"type": "bearer", "token": "upstream"})
    assert rules[0]["operate"] == "remove"
    assert {rule["key"] for rule in rules[0]["headers"]} == {
        "authorization",
        "x-api-key",
        "cookie",
    }
    assert rules[1]["operate"] == "add"
    assert rules[1]["headers"] == [{"key": "authorization", "value": "Bearer upstream"}]


def test_a_server_with_no_credential_still_strips_the_caller_key():
    rules = mcp_server_credential_req_rules({"type": "none"})
    assert len(rules) == 1
    assert rules[0]["operate"] == "remove"


def test_basic_auth_is_base64_of_user_and_password():
    rules = mcp_server_credential_req_rules(
        {"type": "basic", "username": "u", "password": "p"}
    )
    # base64("u:p")
    assert rules[1]["headers"][0]["value"] == "Basic dTpw"


def test_header_auth_adds_every_configured_header():
    rules = mcp_server_credential_req_rules(
        {"type": "headers", "headers": {"x-api-key": "k", "x-tenant": "t"}}
    )
    assert rules[1]["headers"] == [
        {"key": "x-api-key", "value": "k"},
        {"key": "x-tenant", "value": "t"},
    ]


def test_the_transformer_cr_is_off_by_default_and_at_the_forwarding_stage():
    spec = mcp_header_transformer_plugin(
        _cfg(), [("default/mcp-server-7", mcp_server_credential_req_rules(None))]
    )
    assert spec.defaultConfigDisable is True
    # This filter replaces the caller's credential with the upstream one. A
    # failure that let the request continue would forward the caller's key.
    assert spec.failStrategy == "FAIL_CLOSE"
    assert spec.phase == "UNSPECIFIED_PHASE"
    # Higress applies same-phase plugins by descending priority, and this
    # phase runs after AUTHN/AUTHZ; 110 is one step ahead of ai-proxy (100).
    assert spec.priority == 110
    assert "descending" in mcp_header_transformer_plugin.__doc__
    assert spec.matchRules[0].ingress == ["default/mcp-server-7"]
    assert spec.matchRules[0].config["reqRules"][0]["operate"] == "remove"


def _mcp_config_map(mcp_server=None, **extra):
    higress = dict(extra)
    if mcp_server is not None:
        higress["mcpServer"] = mcp_server
    return SimpleNamespace(data={"higress": yaml.safe_dump(higress)})


def _fake_core_v1(config_map):
    return SimpleNamespace(
        read_namespaced_config_map=AsyncMock(return_value=config_map),
        replace_namespaced_config_map=AsyncMock(),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mcp_server,expected_suffix,should_replace",
    [
        (None, "/sse", True),
        ({"enable": False}, "/sse", True),
        ({"enable": False, "sse_path_suffix": "/custom/sse"}, "/custom/sse", True),
        ({"enable": True}, "/sse", True),
        ({"enable": True, "sse_path_suffix": ""}, "/sse", True),
        ({"enable": True, "sse_path_suffix": "/custom/sse"}, "/custom/sse", False),
    ],
)
async def test_mcp_server_config_sets_the_sse_suffix_only_when_empty(
    monkeypatch, mcp_server, expected_suffix, should_replace
):
    config_map = _mcp_config_map(mcp_server)
    fake_core_v1 = _fake_core_v1(config_map)
    monkeypatch.setattr(
        gateway.k8s_client, "CoreV1Api", lambda api_client: fake_core_v1
    )

    await ensure_mcp_server_enabled(_cfg(), api_client=object())

    updated = yaml.safe_load(config_map.data["higress"])
    assert updated["mcpServer"]["enable"] is True
    assert updated["mcpServer"]["sse_path_suffix"] == expected_suffix
    if should_replace:
        fake_core_v1.replace_namespaced_config_map.assert_awaited_once()
    else:
        fake_core_v1.replace_namespaced_config_map.assert_not_awaited()


@pytest.mark.asyncio
async def test_mcp_server_config_is_written_only_until_complete(monkeypatch):
    config_map = _mcp_config_map({"enable": True})
    fake_core_v1 = _fake_core_v1(config_map)
    monkeypatch.setattr(
        gateway.k8s_client, "CoreV1Api", lambda api_client: fake_core_v1
    )

    await ensure_mcp_server_enabled(_cfg(), api_client=object())
    await ensure_mcp_server_enabled(_cfg(), api_client=object())

    assert fake_core_v1.replace_namespaced_config_map.await_count == 1


@pytest.mark.asyncio
async def test_mcp_server_config_preserves_unrelated_settings(monkeypatch):
    config_map = _mcp_config_map(
        {"enable": True, "sse_path_suffix": "/custom/sse", "keep": "me"},
        upstream={"idleTimeout": 3},
    )
    fake_core_v1 = _fake_core_v1(config_map)
    monkeypatch.setattr(
        gateway.k8s_client, "CoreV1Api", lambda api_client: fake_core_v1
    )

    await ensure_mcp_server_enabled(_cfg(), api_client=object())

    updated = yaml.safe_load(config_map.data["higress"])
    assert updated["mcpServer"]["sse_path_suffix"] == "/custom/sse"
    assert updated["mcpServer"]["keep"] == "me"
    assert updated["upstream"] == {"idleTimeout": 3}
    fake_core_v1.replace_namespaced_config_map.assert_not_awaited()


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
