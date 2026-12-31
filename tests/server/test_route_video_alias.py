"""The generic-proxy router's ``aliasNameMapping`` entry per route.

Generic proxy addresses a route by id (``/model/proxy/{id}``). A video
route's job follow-ups name the route by id as well, inside the self-routing
id the gateway wrote into the create response, and carry no model of their
own -- without the entry the follow-up resolves no model, matches no route
and is answered by the Server with an id it cannot read. The decision is
re-read off the fresh row: the category sync that turns a route into a video
route lands as a route update the event payload may predate.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from gpustack.schemas.model_routes import ModelRoute
from gpustack.schemas.config import GatewayModeEnum
from gpustack.server.bus import Event, EventType
from gpustack.server.controllers import sync_gateway


def _route(**changes):
    fields = {
        "id": 7,
        "name": "r",
        "owner_principal_id": 1,
        "generic_proxy": False,
        "categories": [],
        **changes,
    }
    return ModelRoute(**fields)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "event_route, fresh_route, expected",
    [
        (_route(), _route(), False),
        (_route(generic_proxy=True), _route(generic_proxy=True), True),
        (_route(categories=["video"]), _route(categories=["video"]), True),
        # the payload predates the category sync
        (_route(), _route(categories=["llm", "video"]), True),
        (_route(categories=["video"]), _route(), False),
        # the route was deleted between the event and the reconcile
        (_route(categories=["video"]), None, False),
    ],
)
async def test_alias_entry_is_written_for_generic_proxy_or_video_routes(
    event_route, fresh_route, expected
):
    cfg = SimpleNamespace(
        gateway_namespace="higress-system",
        gateway_ingress_class="higress",
        gateway_mode=GatewayModeEnum.external,
        get_namespace=lambda: "gpustack",
    )

    with (
        patch(
            "gpustack.server.controllers.ModelRoute.one_by_id",
            AsyncMock(return_value=fresh_route),
        ),
        patch(
            "gpustack.server.controllers.calculate_destinations",
            AsyncMock(return_value=([], [])),
        ),
        patch(
            "gpustack.server.controllers.Principal.one_by_id",
            AsyncMock(return_value=None),
        ),
        patch(
            "gpustack.server.controllers.effective_route_name",
            return_value="org/r",
        ),
        # The decision image refresh is this reconcile's other derived-meta
        # writer; not what the alias decision under test depends on.
        patch(
            "gpustack.server.controllers.refresh_decision_image_input",
            AsyncMock(),
        ),
        patch(
            "gpustack.server.controllers.dispatch_route_reconcile", AsyncMock()
        ) as dispatch,
        patch(
            "gpustack.server.controllers.mcp_handler.ensure_model_ingress",
            AsyncMock(),
        ),
        patch(
            "gpustack.server.controllers.ensure_route_generic_proxy_router_config",
            AsyncMock(),
        ) as ensure_alias,
    ):
        await sync_gateway(
            session=None,
            event=Event(type=EventType.UPDATED, data=event_route),
            cfg=cfg,
            model_route=event_route,
            networking_api=None,
            extensions_api=None,
            istio_networking_api=None,
        )

    assert dispatch.await_count == 1
    assert ensure_alias.await_count == 1
    kwargs = ensure_alias.await_args.kwargs
    assert kwargs["alias_enabled"] is expected
    assert kwargs["effective_name"] == "org/r"
    assert kwargs["model_route"].id == 7


@pytest.mark.asyncio
async def test_the_ingress_names_a_new_replica_before_the_lb_rule_does():
    """The gateway builds a replica's cluster only for an ingress that names
    it, so the ingress learns of it before the LB rule that picks it, and
    lets go of a leaving one only after."""
    from gpustack.gateway.utils import McpBridgeRegistry

    cfg = SimpleNamespace(
        gateway_namespace="higress-system",
        gateway_ingress_class="higress",
        gateway_mode=GatewayModeEnum.external,
        get_namespace=lambda: "gpustack",
    )
    route = _route()
    registry = McpBridgeRegistry(
        name="model-1-2", domain="10.0.0.1:40002", port=80, type="static"
    )
    order = []

    def step(name):
        return AsyncMock(side_effect=lambda *a, **k: order.append(name))

    with (
        patch(
            "gpustack.server.controllers.ModelRoute.one_by_id",
            AsyncMock(return_value=route),
        ),
        patch(
            "gpustack.server.controllers.calculate_destinations",
            AsyncMock(return_value=([(100, "m", registry)], [])),
        ),
        patch(
            "gpustack.server.controllers.Principal.one_by_id",
            AsyncMock(return_value=None),
        ),
        patch("gpustack.server.controllers.effective_route_name", return_value="r"),
        patch("gpustack.server.controllers.refresh_decision_image_input", AsyncMock()),
        patch(
            "gpustack.server.controllers.mcp_handler.add_model_ingress_destinations",
            step("ingress names it"),
        ) as added,
        patch(
            "gpustack.server.controllers.dispatch_route_reconcile",
            step("lb rule"),
        ),
        patch(
            "gpustack.server.controllers.mcp_handler.ensure_model_ingress",
            step("ingress settles"),
        ),
        patch(
            "gpustack.server.controllers.ensure_route_generic_proxy_router_config",
            AsyncMock(),
        ),
    ):
        await sync_gateway(
            session=None,
            event=Event(type=EventType.UPDATED, data=route),
            cfg=cfg,
            model_route=route,
            networking_api=None,
            extensions_api=None,
            istio_networking_api=None,
        )

    assert order == ["ingress names it", "lb rule", "ingress settles"]
    assert added.await_args.kwargs["destinations"] == [(100, "m", registry)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "main, backup, expected",
    [
        (["model-1-0"], [], True),
        (["model-1-2"], [], False),
        (["provider-9"], [], False),
        (["model-1-0", "provider-9"], [], False),
        # A backup without a weight is left out of the main destinations.
        (["model-1-0"], ["provider-9"], False),
        (["model-1-0"], ["model-2-0"], True),
        ([], ["provider-9"], False),
    ],
)
async def test_only_a_route_that_leads_to_servers_may_ask_another(
    main, backup, expected
):
    from gpustack.gateway.utils import McpBridgeRegistry

    def destinations(names):
        return [
            (1, "m", McpBridgeRegistry(name=n, domain="h:1", port=80, type="static"))
            for n in names
        ]

    cfg = SimpleNamespace(
        gateway_namespace="higress-system",
        gateway_ingress_class="higress",
        gateway_mode=GatewayModeEnum.external,
        get_namespace=lambda: "gpustack",
    )
    route = _route()
    prefix = "gpustack.server.controllers."
    with (
        patch(prefix + "ModelRoute.one_by_id", AsyncMock(return_value=route)),
        patch(
            prefix + "calculate_destinations",
            AsyncMock(return_value=(destinations(main), destinations(backup))),
        ),
        patch(prefix + "Principal.one_by_id", AsyncMock(return_value=None)),
        patch(prefix + "effective_route_name", return_value="r"),
        patch(prefix + "refresh_decision_image_input", AsyncMock()),
        patch(prefix + "dispatch_route_reconcile", AsyncMock()),
        patch(prefix + "ensure_route_generic_proxy_router_config", AsyncMock()),
        patch(
            prefix + "mcp_handler.add_model_ingress_destinations", AsyncMock()
        ) as added,
        patch(prefix + "mcp_handler.ensure_model_ingress", AsyncMock()) as settled,
    ):
        await sync_gateway(
            session=None,
            event=Event(type=EventType.UPDATED, data=route),
            cfg=cfg,
            model_route=route,
            networking_api=None,
            extensions_api=None,
            istio_networking_api=None,
        )
    calls = [settled] + ([added] if main else [])
    assert [c.await_args.kwargs["retry_elsewhere"] for c in calls] == (
        [expected] * len(calls)
    )
