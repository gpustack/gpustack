import asyncio
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from gpustack.gateway import utils as mcp_handler
from gpustack.schemas.model_routes import ModelRoute, ModelRouteTarget, TargetStateEnum
from gpustack.schemas.models import ModelInstanceStateEnum
from gpustack.server.bus import Event, EventType
from gpustack.server.controllers import (
    ModelRouteController,
    _notify_model_instance_endpoints,
    notify_model_route_target,
)
from tests.utils.model import new_model, new_model_instance

MODEL_ID = 5
CLUSTER_ID = 3


def _target(id: int, model_id: int = MODEL_ID):
    return ModelRouteTarget(
        id=id,
        route_id=id,
        name=f"t-{id}",
        route_name=f"r-{id}",
        model_id=model_id,
        weight=1,
        state=TargetStateEnum.ACTIVE,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "changed_fields, changes_unknown, should_notify",
    [
        # The coordinator drops ``changed_fields`` on the wire and
        # ``Event`` defaults it to an empty dict, and the status
        # change-gate has already absorbed the diff by the time the Model
        # controller sees the event -- a bare event (None or empty) must
        # still wake the route or the destination stays pinned to the old
        # member set.
        (None, False, True),
        ({}, False, True),
        # ``changes_unknown`` is what the bus leaves once it has coalesced
        # such a bare event with a later fielded one: the surviving delta
        # is complete for its own fields and says nothing about the rest.
        ({"description": (None, "x")}, True, True),
        ({"description": (None, "x")}, False, False),
        ({"ready_replicas": (1, 2)}, False, True),
    ],
)
async def test_bare_model_event_still_notifies_route_targets(
    changed_fields, changes_unknown, should_notify
):
    model = new_model(MODEL_ID, "base", huggingface_repo_id="repo/base")

    publish = AsyncMock()
    with (
        patch(
            "gpustack.server.controllers.Model.one_by_id",
            AsyncMock(return_value=model),
        ),
        patch(
            "gpustack.server.controllers.ModelRouteTarget.all_by_fields",
            AsyncMock(return_value=[_target(1)]),
        ),
        patch("gpustack.server.controllers.event_bus.publish", publish),
    ):
        await notify_model_route_target(
            session=None,
            model=model,
            event=Event(
                type=EventType.UPDATED,
                data=model,
                changed_fields=changed_fields,
                changes_unknown=changes_unknown,
            ),
        )

    assert publish.await_count == (1 if should_notify else 0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "changed_fields, should_notify",
    [
        # A rolling replacement swaps the member address while
        # ``ready_replicas`` stays constant; plain TP replicas carry no
        # workloads and must not be skipped on that account.
        ({"worker_ip": ("10.0.0.1", "10.0.0.2")}, True),
        (
            {
                "state": (
                    ModelInstanceStateEnum.STARTING,
                    ModelInstanceStateEnum.RUNNING,
                )
            },
            True,
        ),
        (None, True),
        ({"name": ("old", "new")}, False),
    ],
)
async def test_plain_replica_endpoint_notify(changed_fields, should_notify):
    model = new_model(MODEL_ID, "base", huggingface_repo_id="repo/base")
    instance = new_model_instance(
        1,
        "instance-1",
        MODEL_ID,
        state=ModelInstanceStateEnum.RUNNING,
    )

    notify = AsyncMock()
    notify_ai_proxy = AsyncMock()
    with (
        patch("gpustack.server.controllers.notify_model_route_target", notify),
        patch(
            "gpustack.server.controllers.notify_model_ai_proxy_change",
            notify_ai_proxy,
        ),
    ):
        await _notify_model_instance_endpoints(
            session=None,
            model=model,
            event=Event(
                type=EventType.UPDATED,
                data=instance,
                changed_fields=changed_fields,
            ),
        )

    assert notify.await_count == (1 if should_notify else 0)
    assert notify_ai_proxy.await_count == (1 if should_notify else 0)
    if should_notify:
        assert "instance_endpoints" in notify.await_args.kwargs["event"].changed_fields
        assert notify_ai_proxy.await_args.args[1] == {MODEL_ID}


@pytest.mark.asyncio
async def test_route_ai_proxy_sync_covers_live_target_models():
    controller = ModelRouteController.__new__(ModelRouteController)
    controller._config = object()
    controller._higress_extension_api = object()
    deleted = _target(3, model_id=7)
    deleted.deleted_at = "2026-01-01"
    sync = AsyncMock()

    with (
        patch(
            "gpustack.server.controllers.ModelRouteTarget.all_by_field",
            AsyncMock(
                return_value=[
                    _target(1, model_id=5),
                    _target(2, model_id=6),
                    deleted,
                ]
            ),
        ),
        patch("gpustack.server.controllers.sync_model_ai_proxy", sync),
    ):
        await controller._sync_route_ai_proxy(
            None, ModelRoute(id=1, name="r"), additive=True
        )

    assert [call.kwargs["model_id"] for call in sync.await_args_list] == [5, 6]
    assert all(call.kwargs["additive"] is True for call in sync.await_args_list)


@pytest.mark.asyncio
async def test_route_reconcile_writes_then_prunes_ai_proxy():
    """The route controller owns the ingress that exposes a service, so it
    awaits the additive provider rule before calling the gateway writer, then
    prunes services the new ingress no longer names."""
    controller = ModelRouteController.__new__(ModelRouteController)
    controller._disable_gateway = False
    controller._config = object()
    controller._higress_extension_api = object()
    controller._networking_api = object()
    controller._networking_istio_api = object()
    order = []

    class _Session:
        async def __aenter__(self):
            return None

        async def __aexit__(self, *args):
            return False

    async def fake_sync_targets(session, event):
        return False

    async def fake_ai_proxy(session, route, *, additive):
        order.append(("ai_proxy", additive))

    async def fake_gateway(**kwargs):
        order.append("gateway")

    with (
        patch(
            "gpustack.server.controllers.async_session",
            return_value=_Session(),
        ),
        patch.object(
            controller, "_sync_targets", AsyncMock(side_effect=fake_sync_targets)
        ),
        patch.object(
            controller,
            "_sync_route_ai_proxy",
            AsyncMock(side_effect=fake_ai_proxy),
        ),
        patch(
            "gpustack.server.controllers.sync_gateway",
            AsyncMock(side_effect=fake_gateway),
        ),
        patch(
            "gpustack.server.controllers.distribute_models_to_user",
            AsyncMock(),
        ),
    ):
        await controller._reconcile(
            Event(type=EventType.UPDATED, data=ModelRoute(id=1, name="r"))
        )

    assert order == [("ai_proxy", True), "gateway", ("ai_proxy", False)]


class _NullSession:
    async def __aenter__(self):
        return None

    async def __aexit__(self, *args):
        return False


@pytest.mark.asyncio
async def test_resync_reconciles_every_live_route():
    live = ModelRoute(id=1, name="live-route")
    deleted = ModelRoute(id=2, name="gone-route", deleted_at="2026-01-01")
    # A route created after the sweep snapshot but before the orphan
    # cleanup: its ingress was already written by the event path, so the
    # cleanup must see its name in the expected list.
    created_mid_sweep = ModelRoute(id=3, name="mid-sweep-route")

    reconcile = AsyncMock()
    cleanups = {
        name: AsyncMock()
        for name in (
            "cleanup_ingresses",
            "cleanup_fallback_filters",
            "cleanup_model_mapper",
            "cleanup_generic_proxy_router",
        )
    }
    controller = ModelRouteController.__new__(ModelRouteController)
    controller._reconcile = reconcile
    controller._reconcile_lock = asyncio.Lock()
    controller._config = SimpleNamespace(
        get_namespace=lambda: "gpustack",
        gateway_namespace="higress-system",
    )
    controller._k8s_config = object()
    controller._networking_api = object()
    controller._networking_istio_api = object()
    controller._higress_extension_api = object()

    sweep_calls = 0

    async def all_by_fields(session, fields=None, options=None):
        nonlocal sweep_calls
        sweep_calls += 1
        if sweep_calls == 1:
            # Id snapshot that seeds the sweep.
            return [live, deleted]
        # The orphan cleanup's own fresh query.
        return [live, deleted, created_mid_sweep]

    async def one_by_id(session, route_id, options=None):
        # The soft-deleted row reads back gone; the live one is re-read
        # under the lock so a mid-sweep edit would be written with its
        # new values, not the snapshot's.
        return live if route_id == live.id else None

    with ExitStack() as stack:
        stack.enter_context(
            patch(
                "gpustack.server.controllers.async_session",
                return_value=_NullSession(),
            )
        )
        stack.enter_context(
            patch(
                "gpustack.server.controllers.ModelRoute.all_by_fields",
                all_by_fields,
            )
        )
        stack.enter_context(
            patch(
                "gpustack.server.controllers.ModelRoute.one_by_id",
                one_by_id,
            )
        )
        for name, mock in cleanups.items():
            stack.enter_context(
                patch(f"gpustack.server.controllers.mcp_handler.{name}", mock)
            )
        await controller._resync_all_routes()

    # Only the route whose fresh read still resolves is reconciled, and
    # through the ordinary path so the diff-gated writes apply.
    assert reconcile.await_count == 1
    event = reconcile.await_args.args[0]
    assert event.type == EventType.UPDATED and event.data.id == live.id

    # The soft-deleted route's artifacts are retired, and the route
    # created mid-sweep is spared: the expected names come from a fresh
    # query, not the pre-sweep snapshot. Every live route contributes its
    # fallback companion name too, so a configured fallback ingress is
    # not swept away as an orphan.
    def _expected(*route_ids):
        names = [mcp_handler.model_route_ingress_name(i) for i in route_ids]
        return names + [mcp_handler.fallback_ingress_name(n) for n in names]

    assert cleanups["cleanup_ingresses"].await_count == 1
    assert cleanups["cleanup_ingresses"].await_args.kwargs[
        "expected_names"
    ] == _expected(live.id, created_mid_sweep.id)
    # Fallback filters live in the gateway namespace; none is expected in
    # GPUStack's own.
    assert {
        call.kwargs["namespace"]: call.kwargs["expected_names"]
        for call in cleanups["cleanup_fallback_filters"].await_args_list
    } == {
        "higress-system": _expected(live.id, created_mid_sweep.id),
        "gpustack": [],
    }
    assert cleanups["cleanup_model_mapper"].await_count == 1
    assert cleanups["cleanup_generic_proxy_router"].await_count == 1
