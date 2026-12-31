from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gpustack.api.exceptions import InvalidException
from gpustack.gateway import plugins
from gpustack.routes import model_routes
from gpustack.routes.plugins import context_length, get_route_plugin
from gpustack.routes.plugins.capability_policy import CapabilityPolicy
from gpustack.routes.plugins.lb import lb_plugin, reconciler
from gpustack.schemas.model_routes import ModelRouteTarget, TargetStateEnum

CONFIG = {
    "prompt_tokens_threshold": 3,
    "short_target": {"provider_id": 5, "model_name": "small"},
    "long_target": {"provider_id": 5, "model_name": "large"},
}


def target(row_id, name):
    return ModelRouteTarget(
        id=row_id,
        route_id=1,
        name=f"target-{row_id}",
        route_name="client",
        provider_id=5,
        overridden_model_name=name,
        weight=0,
        max_running_requests=4,
    )


@pytest.fixture
def rows(monkeypatch):
    targets = [target(22, "large"), target(21, "small")]
    monkeypatch.setattr(
        ModelRouteTarget, "all_by_field", AsyncMock(return_value=targets)
    )
    monkeypatch.setattr(CapabilityPolicy, "one_by_fields", AsyncMock(return_value=None))
    monkeypatch.setattr(
        plugins, "resolve_plugin", lambda name: SimpleNamespace(version="0.1.3")
    )
    return targets


@pytest.mark.asyncio
async def test_create_read_update_remove_and_render(rows, monkeypatch):
    route = SimpleNamespace(id=1, name="client", meta={"other": 1})
    session = AsyncMock()
    plugin = get_route_plugin("context-length")
    sections = {"context-length": CONFIG}
    await model_routes._dispatch_route_hooks_or_400(session, "create", route, sections)
    assert await plugin.enrich_routes([route], session) == {1: CONFIG}
    assert await lb_plugin._derive_lb_mode(route, session) == "context_length"
    await model_routes._dispatch_route_hooks_or_400(session, "update", route, {})
    assert route.meta == {"other": 1, **sections}
    with pytest.raises(InvalidException):
        model_routes._check_target_edit(route)

    async def destinations(session, target):
        registry = SimpleNamespace(port=80, get_service_name=lambda: "shared")
        return [(None, target.overridden_model_name, registry)]

    monkeypatch.setattr(reconciler, "_destinations_for_target", destinations)
    rule = await reconciler._render_rule(session, route)
    assert rule["contextLengthRouting"] == {
        "promptTokensThreshold": 3,
        "shortTargetId": "21",
        "longTargetId": "22",
    }
    assert rule["modelMappers"] == {"21": {"*": "small"}, "22": {"*": "large"}}
    assert all("weight" not in c for c in rule["candidates"])
    assert all(c["maxRunningRequests"] == 4 for c in rule["candidates"])
    rows[0].state = TargetStateEnum.UNAVAILABLE
    degraded = await reconciler._render_rule(session, route)
    assert [c["targetId"] for c in degraded["candidates"]] == ["21"]
    assert degraded["contextLengthRouting"] == rule["contextLengthRouting"]
    rows.clear()
    empty = await reconciler._render_rule(session, route)
    assert empty["candidates"] == []
    assert (
        empty["contextLengthRouting"]["shortTargetId"]
        != empty["contextLengthRouting"]["longTargetId"]
    )
    await model_routes._dispatch_route_hooks_or_400(
        session, "update", route, {"context-length": None}
    )
    assert route.meta == {"other": 1}
    model_routes._check_target_edit(route)


@pytest.mark.parametrize(
    "invalid",
    [
        {"prompt_tokens_threshold": threshold}
        for threshold in (0, -1, 1.5, "1", True, 2**53)
    ]
    + [
        {"long_target": CONFIG["short_target"]},
        {"short_target": {"provider_id": 5, "model_name": " "}},
        {"short_target": {"model_id": 0}},
        {"short_target": {"model_id": True}},
        {"short_target": {"model_id": 1, "overridden_model_name": " "}},
        {"short_target": {"model_id": 1, **CONFIG["short_target"]}},
        {"short_target": {"model_id": 1}, "long_target": {"model_id": 1}},
    ],
)
def test_invalid_section(invalid):
    with pytest.raises(ValueError):
        context_length.ContextLengthConfig.model_validate({**CONFIG, **invalid})


@pytest.mark.asyncio
@pytest.mark.parametrize("conflict", ["weight", "fallback", "target", "policy", "lb"])
async def test_invalid_combination_rolls_back(rows, monkeypatch, conflict):
    route = SimpleNamespace(id=1, name="client", meta={"context-length": CONFIG})
    session = AsyncMock()
    if conflict == "weight":
        rows[0].weight = 10
    elif conflict == "fallback":
        rows[0].fallback_status_codes = ["5xx"]
    elif conflict == "target":
        rows[0].provider_id = 99
    elif conflict == "policy":
        monkeypatch.setattr(
            get_route_plugin("least-load"),
            "is_effective_on",
            AsyncMock(return_value=True),
        )
    else:
        route.meta["lb"] = {"enabled": False}
    with pytest.raises(InvalidException):
        await model_routes._dispatch_route_hooks_or_400(session, "update", route, {})
    session.rollback.assert_awaited_once()


def test_requires_compatible_module_or_explicit_url(monkeypatch):
    monkeypatch.setattr(plugins, "plugin_entry", lambda name, cfg: None)
    monkeypatch.setattr(
        plugins, "resolve_plugin", lambda name: SimpleNamespace(version="0.1.2")
    )
    with pytest.raises(ValueError, match="gpustack-lb"):
        context_length.check_gateway_support()
    monkeypatch.setattr(
        plugins,
        "plugin_entry",
        lambda name, cfg: SimpleNamespace(url="file:///lb.wasm"),
    )
    context_length.check_gateway_support()


@pytest.mark.asyncio
async def test_swap_and_switch_to_weighted(rows, monkeypatch):
    route = SimpleNamespace(id=1, name="client", meta={"context-length": CONFIG})
    swapped = {
        "prompt_tokens_threshold": 4096,
        "short_target": CONFIG["long_target"],
        "long_target": CONFIG["short_target"],
    }
    session = AsyncMock()
    await model_routes._dispatch_route_hooks_or_400(
        session, "update", route, {"context-length": swapped}
    )
    config = context_length.ContextLengthConfig.model_validate(
        route.meta["context-length"]
    )
    assert config.gateway_rule(rows) == {
        "shortTargetId": "22",
        "longTargetId": "21",
        "promptTokensThreshold": 4096,
    }
    for row in rows:
        row.weight = 50
    monkeypatch.setattr(ModelRouteTarget, "all_by_fields", AsyncMock(return_value=rows))
    await model_routes._dispatch_route_hooks_or_400(
        session, "update", route, {"context-length": None}
    )
    assert await lb_plugin._derive_lb_mode(route, session) == "weighted"


@pytest.mark.asyncio
@pytest.mark.parametrize("local", [True, False])
async def test_fallback_is_routed_separately(rows, monkeypatch, local):
    from gpustack.server import controllers
    from gpustack.routes.plugins.fallback.plugin import fallback_plugin

    route = SimpleNamespace(id=1, name="client", meta={})
    session = AsyncMock()
    fallback = target(23, "reserve")
    fallback.fallback_status_codes = ["4xx", "5xx"]
    if local:
        fallback.provider_id = None
        fallback.model_id = 10
        fallback.overridden_model_name = None
    rows.insert(0, fallback)
    await model_routes._dispatch_route_hooks_or_400(
        session, "create", route, {"context-length": CONFIG}
    )
    assert await lb_plugin._derive_lb_mode(route, session) == "context_length"

    registry = SimpleNamespace(port=80, get_service_name=lambda: "shared")

    async def provider(session, provider_id, provider_model_name):
        return [(1, provider_model_name, registry)]

    monkeypatch.setattr(controllers, "provider_destinations", provider)
    monkeypatch.setattr(
        controllers.Model, "one_by_id", AsyncMock(return_value=object())
    )
    monkeypatch.setattr(
        controllers,
        "calculate_model_destinations",
        AsyncMock(return_value=[(1, "reserve", registry)]),
    )
    rule = await reconciler._render_rule(session, route)
    assert {c["targetId"] for c in rule["candidates"]} == {"21", "22"}
    assert set(rule["modelMappers"]) == {"21", "22"}
    main, backup = await controllers.calculate_destinations(session, route)
    assert [name for _, name, _ in backup] == ["reserve"]
    ctx = SimpleNamespace(
        model_route=route,
        cfg=SimpleNamespace(get_namespace=lambda: "test", gateway_namespace="test"),
        ingress_name="route.internal",
        event_is_delete=False,
        effective_name="client",
        fallback_destinations=backup,
        destinations=main,
    )
    collector = MagicMock()
    monkeypatch.setattr(
        "gpustack.routes.plugins.lb.gateway.lb_module_available", lambda cfg: True
    )
    await fallback_plugin._declare_mapper_rules(ctx, collector)
    [mapping] = collector.set_rules.call_args.kwargs["rules"]
    assert mapping.config["modelMapping"] == {"client": "reserve"}
    assert "route.fallback.internal" in mapping.ingress

    rows.remove(fallback)
    await model_routes._dispatch_route_hooks_or_400(session, "update", route, {})
    assert (await controllers.calculate_destinations(session, route))[1] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("names", [["small"], ["large"], ["backup", "another"]])
async def test_duplicate_fallback_rejected(rows, names):
    for i, name in enumerate(names):
        fallback = target(30 + i, name)
        fallback.fallback_status_codes = ["4xx", "5xx"]
        rows.append(fallback)
    route = SimpleNamespace(id=1, name="client", meta={"context-length": CONFIG})
    with pytest.raises(InvalidException):
        await model_routes._dispatch_route_hooks_or_400(
            AsyncMock(), "update", route, {}
        )
    assert context_length.ContextLengthConfig(**CONFIG).gateway_rule(rows) == {
        "shortTargetId": "21",
        "longTargetId": "22",
        "promptTokensThreshold": 3,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "long_branch",
    [
        CONFIG["long_target"],
        {"model_id": 6},
        {"model_id": 5, "overridden_model_name": "local:adapter"},
    ],
)
async def test_deployment_branches_create_edit_and_render(
    rows, monkeypatch, long_branch
):
    from gpustack.server import controllers

    route = SimpleNamespace(id=1, name="client", meta={})
    session = AsyncMock()
    registry = SimpleNamespace(port=80, get_service_name=lambda: "shared")

    async def local(session, model, alias):
        return [(1, alias or model.name, registry)]

    monkeypatch.setattr(
        reconciler.Model,
        "one_by_id",
        AsyncMock(
            side_effect=lambda session, model_id: SimpleNamespace(
                name=f"local-{model_id}", deleted_at=None
            )
        ),
    )
    monkeypatch.setattr(controllers, "calculate_model_destinations", local)
    monkeypatch.setattr(
        controllers,
        "provider_destinations",
        AsyncMock(return_value=[(1, "large", registry)]),
    )

    rows[1].provider_id = None
    rows[1].model_id = 5
    rows[1].overridden_model_name = None
    if "model_id" in long_branch:
        rows[0].provider_id = None
        rows[0].model_id = long_branch["model_id"]
        rows[0].overridden_model_name = long_branch.get("overridden_model_name")

    short = {"model_id": 5}
    for action, first, second, ids in [
        ("create", short, long_branch, ("21", "22")),
        ("update", long_branch, short, ("22", "21")),
    ]:
        config = {**CONFIG, "short_target": first, "long_target": second}
        await model_routes._dispatch_route_hooks_or_400(
            session, action, route, {"context-length": config}
        )
        assert route.meta["context-length"] == config
        rule = await reconciler._render_rule(session, route)
        assert rule["contextLengthRouting"] == {
            "promptTokensThreshold": 3,
            "shortTargetId": ids[0],
            "longTargetId": ids[1],
        }
        assert rule["modelMappers"]["21"] == {"*": "local-5"}
        assert rule["modelMappers"]["22"] == {
            "*": rows[0].overridden_model_name or "local-6"
        }
        assert {c["targetId"]: c["kind"] for c in rule["candidates"]} == {
            "21": "instance",
            "22": "instance" if "model_id" in long_branch else "provider",
        }


@pytest.mark.asyncio
async def test_deployment_mismatch_and_duplicate_fallback_rejected(rows):
    config = {**CONFIG, "long_target": {"model_id": 10}}
    route = SimpleNamespace(id=1, name="client", meta={"context-length": config})
    rows[0].provider_id = None
    rows[0].model_id = 11
    rows[0].overridden_model_name = None
    with pytest.raises(InvalidException):
        await model_routes._dispatch_route_hooks_or_400(
            AsyncMock(), "update", route, {}
        )
    rows[0].model_id = 10
    fallback = rows[0].model_copy(update={"id": 23, "fallback_status_codes": ["5xx"]})
    rows.append(fallback)
    with pytest.raises(InvalidException):
        await model_routes._dispatch_route_hooks_or_400(
            AsyncMock(), "update", route, {}
        )
