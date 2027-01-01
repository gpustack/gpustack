import asyncio
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from gpustack.config.config import GatewayModeEnum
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


def _target(id: int):
    return ModelRouteTarget(
        id=id,
        route_id=id,
        name=f"t-{id}",
        route_name=f"r-{id}",
        model_id=MODEL_ID,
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

    assert notify.await_count == 0
    assert notify_ai_proxy.await_count == (1 if should_notify else 0)
    if should_notify:
        assert notify_ai_proxy.await_args.args[1] == {MODEL_ID}
        assert (
            "instance_endpoints" in notify_ai_proxy.await_args.kwargs["changed_fields"]
        )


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
    # Fallback and LB filters live in the gateway namespace; no fallback
    # filter is expected in GPUStack's own.
    assert {
        (call.kwargs["namespace"], call.kwargs["cleanup_prefix"]): call.kwargs[
            "expected_names"
        ]
        for call in cleanups["cleanup_fallback_filters"].await_args_list
    } == {
        ("higress-system", "ai-route-route-"): _expected(live.id, created_mid_sweep.id),
        ("gpustack", "ai-route-route-"): [],
        ("higress-system", "gpustack-lb-ai-route-route-"): [
            f"gpustack-lb-{name}" for name in _expected(live.id, created_mid_sweep.id)
        ],
    }
    assert cleanups["cleanup_model_mapper"].await_count == 1
    assert cleanups["cleanup_generic_proxy_router"].await_count == 1


@pytest.mark.asyncio
async def test_delayed_route_reconcile_fires_deduplicates_and_reschedules():
    live = ModelRoute(id=7, name="live-route")
    reconciled = []
    done = asyncio.Event()

    controller = ModelRouteController.__new__(ModelRouteController)
    controller._reconcile_lock = asyncio.Lock()
    controller._delayed_reconcile_tasks = {}
    controller._active_delayed_reconcile_tasks = set()

    async def fake_reconcile(event):
        reconciled.append((event.type, event.data.id))
        if len(reconciled) == 1:
            # Rescheduling from inside the delayed pass (e.g. timer jitter
            # waking slightly before the wall-clock deadline) must arm a
            # fresh timer instead of colliding with the running task.
            controller._schedule_route_reconcile(live.id, 0.01)
        else:
            done.set()

    controller._reconcile = fake_reconcile

    async def one_by_id(session, route_id, options=None):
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
                "gpustack.server.controllers.ModelRoute.one_by_id",
                one_by_id,
            )
        )
        # A later deadline keeps the earlier pending task; an earlier
        # deadline replaces it so there is at most one pending task per
        # route.
        controller._schedule_route_reconcile(live.id, 0.5)
        first_task = controller._delayed_reconcile_tasks[live.id][1]
        controller._schedule_route_reconcile(live.id, 1.0)
        assert controller._delayed_reconcile_tasks[live.id][1] is first_task

        controller._schedule_route_reconcile(live.id, 0.01)
        second_task = controller._delayed_reconcile_tasks[live.id][1]
        assert second_task is not first_task

        await asyncio.wait_for(done.wait(), timeout=2.0)
        # Allow the second task's finally block to settle.
        await asyncio.sleep(0)

    assert reconciled == [(EventType.UPDATED, live.id), (EventType.UPDATED, live.id)]
    assert controller._delayed_reconcile_tasks == {}


@pytest.mark.asyncio
async def test_delayed_route_reconcile_cancelled_on_shutdown():
    controller = ModelRouteController.__new__(ModelRouteController)
    controller._reconcile_lock = asyncio.Lock()
    controller._delayed_reconcile_tasks = {}
    controller._active_delayed_reconcile_tasks = set()
    controller._reconcile = AsyncMock()

    controller._schedule_route_reconcile(1, 60.0)
    controller._schedule_route_reconcile(2, 60.0)
    tasks = [task for _, task in controller._delayed_reconcile_tasks.values()]
    assert len(tasks) == 2

    await controller._cancel_all_delayed_reconciles()
    assert controller._delayed_reconcile_tasks == {}
    assert controller._active_delayed_reconcile_tasks == set()
    assert all(task.cancelled() for task in tasks)
    assert controller._reconcile.await_count == 0


@pytest.mark.asyncio
async def test_delayed_route_reconcile_cancels_inflight_task_on_shutdown():
    controller = ModelRouteController.__new__(ModelRouteController)
    controller._reconcile_lock = asyncio.Lock()
    controller._delayed_reconcile_tasks = {}
    controller._active_delayed_reconcile_tasks = set()
    entered = asyncio.Event()
    release = asyncio.Event()

    async def blocking_reconcile(event):
        entered.set()
        await release.wait()

    controller._reconcile = AsyncMock(side_effect=blocking_reconcile)
    live = ModelRoute(id=1, name="live")

    # Wait until the delayed task acquires _reconcile_lock, pops its pending
    # slot, and is running _reconcile when shutdown arrives.
    with ExitStack() as stack:
        stack.enter_context(
            patch(
                "gpustack.server.controllers.async_session",
                return_value=_NullSession(),
            )
        )
        stack.enter_context(
            patch(
                "gpustack.server.controllers.ModelRoute.one_by_id",
                AsyncMock(return_value=live),
            )
        )
        controller._schedule_route_reconcile(1, 0.0)
        task = controller._delayed_reconcile_tasks[1][1]
        await entered.wait()
        assert 1 not in controller._delayed_reconcile_tasks
        assert task in controller._active_delayed_reconcile_tasks

        await controller._cancel_all_delayed_reconciles()

    assert task.cancelled()
    assert controller._active_delayed_reconcile_tasks == set()
    assert controller._reconcile.await_count == 1


@pytest.mark.asyncio
async def test_delayed_route_reconcile_handles_deleted_route_and_errors():
    controller = ModelRouteController.__new__(ModelRouteController)
    controller._reconcile_lock = asyncio.Lock()
    controller._delayed_reconcile_tasks = {}
    controller._active_delayed_reconcile_tasks = set()
    controller._reconcile = AsyncMock(side_effect=RuntimeError("boom"))

    # Deleted route skips _reconcile cleanly and releases active tracking.
    deleted = ModelRoute(id=9, name="gone", deleted_at="2026-01-01")
    with ExitStack() as stack:
        stack.enter_context(
            patch(
                "gpustack.server.controllers.async_session",
                return_value=_NullSession(),
            )
        )
        stack.enter_context(
            patch(
                "gpustack.server.controllers.ModelRoute.one_by_id",
                AsyncMock(return_value=deleted),
            )
        )
        controller._schedule_route_reconcile(deleted.id, 0.0)
        task = controller._delayed_reconcile_tasks[deleted.id][1]
        await task
    assert controller._reconcile.await_count == 0
    assert controller._active_delayed_reconcile_tasks == set()

    # A failing _reconcile retries with bounded backoff and cleans up tracking
    # once retries recover or are exhausted.
    live = ModelRoute(id=10, name="live")
    controller._DELAYED_RECONCILE_MAX_RETRIES = 2
    controller._DELAYED_RECONCILE_RETRY_BASE_SECONDS = 0.0
    controller._reconcile = AsyncMock(side_effect=[RuntimeError("boom"), None])
    with ExitStack() as stack:
        stack.enter_context(
            patch(
                "gpustack.server.controllers.async_session",
                return_value=_NullSession(),
            )
        )
        stack.enter_context(
            patch(
                "gpustack.server.controllers.ModelRoute.one_by_id",
                AsyncMock(return_value=live),
            )
        )
        controller._schedule_route_reconcile(live.id, 0.0)
        first_task = controller._delayed_reconcile_tasks[live.id][1]
        await first_task
        retry_task = controller._delayed_reconcile_tasks[live.id][1]
        await retry_task
    assert controller._reconcile.await_count == 2
    assert controller._delayed_reconcile_tasks == {}
    assert controller._active_delayed_reconcile_tasks == set()

    # Persistent errors stop after MAX_RETRIES and release all task tracking,
    # even when the failing pass arms a shorter inner timer that wakes up and
    # queues on _reconcile_lock before the failing pass raises.
    controller._DELAYED_RECONCILE_RETRY_BASE_SECONDS = 0.02

    async def fail_after_inner_schedule(event):
        controller._schedule_route_reconcile(event.data.id, 0.005)
        await asyncio.sleep(0.02)
        raise RuntimeError("still broken")

    controller._reconcile = AsyncMock(side_effect=fail_after_inner_schedule)
    with ExitStack() as stack:
        stack.enter_context(
            patch(
                "gpustack.server.controllers.async_session",
                return_value=_NullSession(),
            )
        )
        stack.enter_context(
            patch(
                "gpustack.server.controllers.ModelRoute.one_by_id",
                AsyncMock(return_value=live),
            )
        )
        controller._schedule_route_reconcile(live.id, 0.0)
        while live.id in controller._delayed_reconcile_tasks:
            await controller._delayed_reconcile_tasks[live.id][1]
        if controller._active_delayed_reconcile_tasks:
            await asyncio.gather(
                *list(controller._active_delayed_reconcile_tasks),
                return_exceptions=True,
            )
            await asyncio.sleep(0)
    assert controller._reconcile.await_count == 3
    assert controller._delayed_reconcile_tasks == {}
    assert controller._active_delayed_reconcile_tasks == set()
    assert controller._delayed_reconcile_failures == {}


@pytest.mark.asyncio
async def test_controller_wires_schedule_reconcile_to_lb_and_cancels_on_delete():
    from gpustack.routes.plugins.lb.plugin import LBPlugin

    route = ModelRoute(id=42, name="wired", owner_principal_id=1)
    controller = ModelRouteController.__new__(ModelRouteController)
    controller._config = SimpleNamespace(
        get_namespace=lambda: "gpustack",
        gateway_mode=GatewayModeEnum.embedded,
        gateway_namespace="higress-system",
        gateway_ingress_class="higress",
    )
    controller._disable_gateway = False
    controller._networking_api = object()
    controller._higress_extension_api = object()
    controller._networking_istio_api = object()
    controller._reconcile_lock = asyncio.Lock()
    controller._delayed_reconcile_tasks = {}
    controller._active_delayed_reconcile_tasks = set()
    controller._sync_targets = AsyncMock(return_value=False)

    captured = {}

    async def fake_sync_model_route_lb(**kwargs):
        captured["schedule_reconcile"] = kwargs["schedule_reconcile"]
        kwargs["schedule_reconcile"](route.id, 60.0)

    async def fake_dispatch(ctx):
        await LBPlugin().reconcile_route(ctx)

    with ExitStack() as stack:
        stack.enter_context(
            patch(
                "gpustack.server.controllers.async_session",
                return_value=_NullSession(),
            )
        )
        stack.enter_context(
            patch(
                "gpustack.server.controllers.ModelRoute.one_by_id",
                AsyncMock(return_value=route),
            )
        )
        stack.enter_context(
            patch(
                "gpustack.server.controllers.refresh_decision_image_input",
                AsyncMock(),
            )
        )
        stack.enter_context(
            patch(
                "gpustack.server.controllers.calculate_destinations",
                AsyncMock(return_value=([(100, "m", SimpleNamespace())], [])),
            )
        )
        stack.enter_context(
            patch(
                "gpustack.server.controllers.Principal.one_by_id",
                AsyncMock(return_value=None),
            )
        )
        stack.enter_context(
            patch(
                "gpustack.server.controllers.effective_route_name",
                return_value="wired",
            )
        )
        stack.enter_context(
            patch(
                "gpustack.server.controllers.mcp_handler.ensure_model_ingress",
                AsyncMock(),
            )
        )
        stack.enter_context(
            patch.object(mcp_handler, "add_model_ingress_destinations", AsyncMock())
        )
        stack.enter_context(
            patch(
                "gpustack.server.controllers.ensure_route_generic_proxy_router_config",
                AsyncMock(),
            )
        )
        stack.enter_context(
            patch(
                "gpustack.server.controllers.distribute_models_to_user",
                AsyncMock(),
            )
        )
        stack.enter_context(
            patch(
                "gpustack.server.controllers.dispatch_route_reconcile",
                side_effect=fake_dispatch,
            )
        )
        stack.enter_context(patch.object(LBPlugin, "refresh_lb_mode", AsyncMock()))
        stack.enter_context(
            patch(
                "gpustack.routes.plugins.lb.reconciler.sync_model_route_lb",
                side_effect=fake_sync_model_route_lb,
            )
        )
        await controller._reconcile(Event(type=EventType.UPDATED, data=route))

    assert captured["schedule_reconcile"] == controller._schedule_route_reconcile
    pending_task = controller._delayed_reconcile_tasks[route.id][1]
    assert not pending_task.done()

    # An unhydrated DELETED event still cancels the pending delayed reconcile
    # before returning early.
    await controller._reconcile(Event(type=EventType.DELETED, data={"id": route.id}))
    await asyncio.gather(pending_task, return_exceptions=True)
    assert pending_task.cancelled()
    assert controller._delayed_reconcile_tasks == {}
    assert controller._active_delayed_reconcile_tasks == set()


@pytest.mark.asyncio
async def test_controller_start_cancels_resync_before_delayed_reconciles():
    controller = ModelRouteController.__new__(ModelRouteController)
    controller._disable_gateway = False
    controller._networking_api = object()
    controller._higress_extension_api = object()
    controller._networking_istio_api = object()
    controller._resync_task = None
    controller._reconcile_lock = asyncio.Lock()
    controller._delayed_reconcile_tasks = {}
    controller._active_delayed_reconcile_tasks = set()

    order = []

    async def fake_resync_loop():
        try:
            await asyncio.sleep(60.0)
        except asyncio.CancelledError:
            # A resync pass that schedules a delayed reconcile while shutting
            # down must still have that task cleaned up before start() exits.
            controller._schedule_route_reconcile(7, 60.0)
            order.append("resync_stopped")
            raise

    orig_cancel_all = controller._cancel_all_delayed_reconciles

    async def tracked_cancel_all():
        order.append("delayed_cancelled")
        await orig_cancel_all()

    async def empty_subscribe(**kwargs):
        # Yield once so fake_resync_loop starts and enters its try block before
        # subscribe exits.
        await asyncio.sleep(0)
        if False:
            yield None

    controller._resync_loop = fake_resync_loop
    controller._cancel_all_delayed_reconciles = tracked_cancel_all

    with patch(
        "gpustack.server.controllers.ModelRoute.subscribe",
        side_effect=empty_subscribe,
    ):
        await controller.start()

    assert order == ["resync_stopped", "delayed_cancelled"]
    assert controller._resync_task is None
    assert controller._delayed_reconcile_tasks == {}
    assert controller._active_delayed_reconcile_tasks == set()
