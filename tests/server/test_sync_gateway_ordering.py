"""The ingress write's position in the per-route gateway reconcile.

The route must never serve weighted_clusters while the LB finisher
rewrites the body: on teardown the ingress goes FIRST (traffic then
falls through to the server's retryable 503 for a route with no ACTIVE
target), ahead of the plugins stripping the LB rule and deleting the
cluster_header EnvoyFilter; on create/update the ingress goes LAST,
after the rule and the filter are written.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from gpustack.schemas.config import GatewayModeEnum
from gpustack.schemas.model_routes import ModelRoute
from gpustack.server.bus import Event, EventType
from gpustack.server.controllers import sync_gateway


def _route():
    return ModelRoute(
        id=7,
        name="r",
        owner_principal_id=1,
        generic_proxy=False,
        categories=[],
    )


def _destinations():
    return [(100, "m", SimpleNamespace())]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "event_type, fresh_route, destinations, fallback_destinations, expected_order",
    [
        # Route deleted: the ingress is removed before the plugins strip
        # the rule and delete the filter.
        (EventType.DELETED, None, [], [], ["ingress", "dispatch"]),
        # A delete that fired after the event was queued reads as DELETED.
        (EventType.UPDATED, None, [], [], ["ingress", "dispatch"]),
        # No usable destination left (e.g. targets revalidating): same
        # teardown order even though the route row survives.
        (EventType.UPDATED, _route(), [], [], ["ingress", "dispatch"]),
        # Serving route: the rule and filter are written before the
        # ingress can serve.
        (
            EventType.UPDATED,
            _route(),
            _destinations(),
            [],
            ["dispatch", "ingress"],
        ),
        # Only fallback destinations: the main ingress survives on the
        # fallback copy, so this is an update, not a teardown.
        (
            EventType.UPDATED,
            _route(),
            [],
            _destinations(),
            ["dispatch", "ingress"],
        ),
    ],
)
async def test_ingress_write_order_by_direction(
    event_type, fresh_route, destinations, fallback_destinations, expected_order
):
    cfg = SimpleNamespace(
        gateway_namespace="higress-system",
        gateway_ingress_class="higress",
        gateway_mode=GatewayModeEnum.embedded,
        get_namespace=lambda: "gpustack",
    )
    route = _route()
    calls = []

    def _record(name):
        async def _side_effect(*args, **kwargs):
            calls.append(name)

        return _side_effect

    with (
        patch(
            "gpustack.server.controllers.ModelRoute.one_by_id",
            AsyncMock(return_value=fresh_route),
        ),
        patch(
            "gpustack.server.controllers.calculate_destinations",
            AsyncMock(return_value=(destinations, fallback_destinations)),
        ),
        patch(
            "gpustack.server.controllers.Principal.one_by_id",
            AsyncMock(return_value=None),
        ),
        patch(
            "gpustack.server.controllers.effective_route_name",
            return_value="org/r",
        ),
        patch(
            "gpustack.server.controllers.refresh_decision_image_input",
            AsyncMock(),
        ),
        patch(
            "gpustack.server.controllers.dispatch_route_reconcile",
            AsyncMock(side_effect=_record("dispatch")),
        ),
        patch(
            "gpustack.server.controllers.mcp_handler.ensure_model_ingress",
            AsyncMock(side_effect=_record("ingress")),
        ) as ensure_ingress,
        patch(
            "gpustack.server.controllers.mcp_handler.add_model_ingress_destinations",
            AsyncMock(),
        ),
        patch(
            "gpustack.server.controllers.ensure_route_generic_proxy_router_config",
            AsyncMock(),
        ),
    ):
        await sync_gateway(
            session=None,
            event=Event(type=event_type, data=route),
            cfg=cfg,
            model_route=route,
            networking_api=None,
            extensions_api=None,
            istio_networking_api=None,
        )

    assert calls == expected_order
    # Exactly one ingress write per pass, carrying the effective
    # destinations (the fallback copy when the main list is empty).
    assert ensure_ingress.await_count == 1
    kwargs = ensure_ingress.await_args.kwargs
    assert kwargs["destinations"] == (
        destinations if len(destinations) > 0 else fallback_destinations
    )
    expected_event_type = EventType.DELETED if fresh_route is None else event_type
    assert kwargs["event_type"] == expected_event_type
