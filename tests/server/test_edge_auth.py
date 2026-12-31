"""Contract and selection tests for ``gpustack.server.edge_auth``."""

from types import SimpleNamespace

from gpustack.extension import Plugin, PluginContext
from gpustack.server.edge_auth import (
    Decision,
    EdgeAuthContext,
    EdgeAuthFamily,
    PathMatch,
    ResourceRef,
    RouteMatch,
    RuleGroup,
    WatchSpec,
    collect_plugin_edge_auth_families,
    route_name_leaf,
    select_family_by_path,
    select_family_by_route_name,
)


def _dummy_family(
    name: str,
    *,
    route_prefixes=(),
    path_prefixes=(),
    path_exact=(),
) -> EdgeAuthFamily:
    async def _allow(ctx: EdgeAuthContext) -> Decision:
        return Decision(allowed=True)

    return EdgeAuthFamily(
        name=name,
        route_match=RouteMatch(regexes=(), prefixes=route_prefixes),
        path_match=PathMatch(prefixes=path_prefixes, exact=path_exact),
        parse_resource=lambda raw: ResourceRef(kind=name, id=raw),
        authorize=_allow,
    )


def _request_with_plugins(*plugin_classes):
    contexts = {
        cls.__name__: PluginContext(
            name=cls.__name__,
            app=None,
            cfg=SimpleNamespace(),
            plugin_cls=cls,
        )
        for cls in plugin_classes
    }
    return SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(plugin_contexts=contexts))
    )


def test_contract_dataclasses_and_defaults():
    async def _ids(session):
        return [1, 2]

    rg = RuleGroup(
        tier="public",
        match_route_prefix="ai-route-route-",
        list_field="public_routes",
        ids=_ids,
    )
    ws = WatchSpec(model=object, label="dummy")
    fam = _dummy_family("demo", route_prefixes=("demo-",))
    decision = Decision(allowed=True)
    ref = ResourceRef(kind="model_route", id=42)

    assert rg.extra_rule_fields == {}
    assert ws.relevant is None
    assert fam.rule_groups == ()
    assert fam.key_flag_evaluators == {}
    assert fam.watches == ()
    assert decision.consumer is None
    assert decision.priority is None
    assert decision.anonymous is False
    assert decision.cacheable is True
    assert decision.reason is None
    assert ref == ResourceRef(kind="model_route", id=42)


def test_route_name_leaf_strips_namespace():
    assert route_name_leaf("ai-route-route-42.internal") == "ai-route-route-42.internal"
    assert (
        route_name_leaf("gpustack-system/ai-route-route-42.internal")
        == "ai-route-route-42.internal"
    )
    assert (
        route_name_leaf("a/b/ai-route-route-42.fallback.internal")
        == "ai-route-route-42.fallback.internal"
    )


def test_select_family_by_route_name_uses_longest_leaf_prefix():
    short = _dummy_family("short", route_prefixes=("ai-route-route-",))
    longer = _dummy_family("longer", route_prefixes=("ai-route-route-special-",))
    other = _dummy_family("other", route_prefixes=("mcp-route-",))

    families = [short, longer, other]

    assert (
        select_family_by_route_name(
            families, "gpustack-system/ai-route-route-special-5.internal"
        )
        is longer
    )
    assert (
        select_family_by_route_name(
            families, "gpustack-system/ai-route-route-5.internal"
        )
        is short
    )
    assert select_family_by_route_name(families, "mcp-route-9.internal") is other
    assert (
        select_family_by_route_name(families, "gpustack-system/unknown-1.internal")
        is None
    )


def test_select_family_by_path_prefers_exact_then_longest_prefix():
    broad = _dummy_family("broad", path_prefixes=("/mcp/",))
    narrow = _dummy_family("narrow", path_prefixes=("/mcp/admin/",))
    exact = _dummy_family("exact", path_exact=("/mcp/admin/health",))

    families = [broad, narrow, exact]

    assert select_family_by_path(families, "/mcp/admin/health") is exact
    assert select_family_by_path(families, "/mcp/admin/tools") is narrow
    assert select_family_by_path(families, "/mcp/v1") is broad
    assert select_family_by_path(families, "/v1/chat/completions") is None
    assert select_family_by_path(families, "") is None


def test_collect_plugin_edge_auth_families_static_only():
    fam_a = _dummy_family("fam-a", route_prefixes=("a-",))
    fam_b = _dummy_family("fam-b", route_prefixes=("b-",))

    class StaticPluginA(Plugin):
        @classmethod
        def edge_auth_families(cls, ctx):
            return [fam_a]

    class SilentPlugin(Plugin):
        pass

    class LegacyInstancePlugin(Plugin):
        def __init__(self, app, cfg):
            super().__init__(app, cfg)

        @classmethod
        def edge_auth_families(cls, ctx):
            return [_dummy_family("legacy", route_prefixes=("legacy-",))]

    class StaticPluginB(Plugin):
        @classmethod
        def edge_auth_families(cls, ctx):
            return [fam_b]

    request = _request_with_plugins(
        StaticPluginA, SilentPlugin, LegacyInstancePlugin, StaticPluginB
    )
    collected = collect_plugin_edge_auth_families(request)
    assert collected == [fam_a, fam_b]


def test_plugin_default_edge_auth_families_is_empty():
    ctx = PluginContext(name="base", app=None, cfg=SimpleNamespace(), plugin_cls=Plugin)
    assert Plugin.edge_auth_families(ctx) == []
