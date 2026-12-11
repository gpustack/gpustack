"""A TUNNEL worker reconnecting has to rebuild its deployments' routes.

When the tunnel drops, ``worker_websocket_connect_callback`` clears
``Worker.proxy_address``; the deployment's instances then resolve to no
destination and the gateway route is torn down. When the tunnel comes back the
address is repopulated -- and that is the *only* thing that moves. The
instances may well have gone back to RUNNING while the tunnel was still down,
so ``ready_replicas`` is already 1 and never changes again.

The handoff below is what turns that worker-level recovery back into a gateway
route: ``WorkerController._notify_relatives`` has to say why it is notifying,
and ``notify_model_route_target`` has to accept that reason. Break either half
and the deployment keeps a destination-less (or deleted) ingress indefinitely,
even though the database says everything is healthy.
"""

from unittest.mock import AsyncMock, patch

import pytest

from gpustack.schemas.models import ModelInstanceStateEnum
from gpustack.schemas.model_routes import ModelRouteTarget, TargetStateEnum
from gpustack.schemas.workers import WorkerStateEnum
from gpustack.server.bus import Event, EventType
from gpustack.server.controllers import (
    WORKER_PROXY_ADDRESS_CHANGED_FIELD,
    WORKER_PROXY_MODE_CHANGED_FIELD,
    WorkerController,
    notify_model_route_target,
)
from tests.fixtures.workers.fixtures import linux_nvidia_1_4090_24gx1
from tests.utils.mock import mock_async_session
from tests.utils.model import new_model, new_model_instance

MODEL_ID = 5
PROXY_ADDRESS = "http://10.0.0.1:30079"


def _tunnel_worker():
    worker = linux_nvidia_1_4090_24gx1()
    worker.state = WorkerStateEnum.READY
    worker.worker_pool_id = None
    worker.cluster_id = None
    return worker


def _model_with_instance_on(worker):
    # ``ready_replicas`` is already at its final value: the instance recovered
    # while the tunnel was still down, which is the ordering that makes the
    # replica-count trigger useless.
    model = new_model(MODEL_ID, "base", huggingface_repo_id="repo/base")
    model.ready_replicas = 1
    instance = new_model_instance(
        1,
        "instance-1",
        MODEL_ID,
        worker_id=worker.id,
        state=ModelInstanceStateEnum.RUNNING,
    )
    instance.model = model
    return model, instance


async def _notify_relatives_for(event, instances):
    """Run ``_notify_relatives`` off the event bus and collect what it emits."""
    publish = AsyncMock()
    # ``_notify_relatives`` is pure event fan-out; skipping __init__ keeps the
    # provisioning controller (and its config) out of the test.
    controller = object.__new__(WorkerController)
    with (
        patch(
            "gpustack.server.controllers.async_session",
            return_value=mock_async_session(),
        ),
        patch(
            "gpustack.server.controllers.ModelInstance.all_by_fields",
            AsyncMock(return_value=instances),
        ),
        patch("gpustack.server.controllers.event_bus.publish", publish),
    ):
        await controller._notify_relatives(event)
    return publish


@pytest.mark.asyncio
async def test_tunnel_reconnect_reaches_the_route_target():
    """The whole handoff, end to end, with no replica count moving."""
    worker = _tunnel_worker()
    model, instance = _model_with_instance_on(worker)

    publish = await _notify_relatives_for(
        Event(
            type=EventType.UPDATED,
            data=worker,
            changed_fields={"proxy_address": (None, PROXY_ADDRESS)},
        ),
        [instance],
    )

    publish.assert_awaited_once()
    model_event: Event = publish.await_args.args[1]
    # Presence only: this dict reaches the public model watch stream.
    assert model_event.changed_fields == {
        WORKER_PROXY_ADDRESS_CHANGED_FIELD: (False, True)
    }

    hydrated = new_model(MODEL_ID, "base", huggingface_repo_id="repo/base")
    hydrated.ready_replicas = 1
    hydrated.model_route_targets = [
        ModelRouteTarget(
            id=1,
            route_id=1,
            model_id=MODEL_ID,
            weight=1,
            state=TargetStateEnum.ACTIVE,
        )
    ]

    target_publish = AsyncMock()
    with (
        patch(
            "gpustack.server.controllers.Model.one_by_id",
            AsyncMock(return_value=hydrated),
        ),
        patch("gpustack.server.controllers.event_bus.publish", target_publish),
    ):
        await notify_model_route_target(session=None, model=model, event=model_event)

    # Without this the route target -- and so the ingress -- is never rebuilt.
    target_publish.assert_awaited_once()


@pytest.mark.asyncio
async def test_tunnel_disconnect_also_reaches_the_route_target():
    """The teardown direction goes through the same key, so a worker dropping
    off tears its destination down instead of leaving a stale upstream."""
    worker = _tunnel_worker()
    _, instance = _model_with_instance_on(worker)

    publish = await _notify_relatives_for(
        Event(
            type=EventType.UPDATED,
            data=worker,
            changed_fields={"proxy_address": (PROXY_ADDRESS, None)},
        ),
        [instance],
    )

    publish.assert_awaited_once()
    assert publish.await_args.args[1].changed_fields == {
        WORKER_PROXY_ADDRESS_CHANGED_FIELD: (True, False)
    }


@pytest.mark.asyncio
async def test_proxy_mode_switch_reaches_the_route_target():
    worker = _tunnel_worker()
    _, instance = _model_with_instance_on(worker)

    publish = await _notify_relatives_for(
        Event(
            type=EventType.UPDATED,
            data=worker,
            changed_fields={"proxy_mode": ("direct", "tunnel")},
        ),
        [instance],
    )

    publish.assert_awaited_once()
    assert publish.await_args.args[1].changed_fields == {
        WORKER_PROXY_MODE_CHANGED_FIELD: ("direct", "tunnel")
    }


@pytest.mark.asyncio
async def test_state_only_change_does_not_notify_models():
    """The fan-out stays narrow: a worker flipping state is not by itself a
    reason to rebuild every route it hosts."""
    worker = _tunnel_worker()
    _, instance = _model_with_instance_on(worker)

    publish = await _notify_relatives_for(
        Event(
            type=EventType.UPDATED,
            data=worker,
            changed_fields={
                "state": (WorkerStateEnum.UNREACHABLE, WorkerStateEnum.READY)
            },
        ),
        [instance],
    )

    assert publish.await_count == 0


@pytest.mark.asyncio
async def test_one_event_per_model_when_a_worker_hosts_several_instances():
    worker = _tunnel_worker()
    model, instance = _model_with_instance_on(worker)
    sibling = new_model_instance(
        2,
        "instance-2",
        MODEL_ID,
        worker_id=worker.id,
        state=ModelInstanceStateEnum.RUNNING,
    )
    sibling.model = model

    publish = await _notify_relatives_for(
        Event(
            type=EventType.UPDATED,
            data=worker,
            changed_fields={"proxy_address": (None, PROXY_ADDRESS)},
        ),
        [instance, sibling],
    )

    assert publish.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "changed_field",
    [WORKER_PROXY_ADDRESS_CHANGED_FIELD, WORKER_PROXY_MODE_CHANGED_FIELD],
)
async def test_notify_model_route_target_accepts_the_worker_proxy_keys(changed_field):
    """Pins the consumer half on its own: these keys are not Model columns, so
    nothing else in the schema would catch them being dropped from the list."""
    model = new_model(MODEL_ID, "base", huggingface_repo_id="repo/base")
    hydrated = new_model(MODEL_ID, "base", huggingface_repo_id="repo/base")
    hydrated.model_route_targets = [
        ModelRouteTarget(
            id=1,
            route_id=1,
            model_id=MODEL_ID,
            weight=1,
            state=TargetStateEnum.ACTIVE,
        )
    ]

    publish = AsyncMock()
    with (
        patch(
            "gpustack.server.controllers.Model.one_by_id",
            AsyncMock(return_value=hydrated),
        ),
        patch("gpustack.server.controllers.event_bus.publish", publish),
    ):
        await notify_model_route_target(
            session=None,
            model=model,
            event=Event(
                type=EventType.UPDATED,
                data=model,
                changed_fields={changed_field: (None, PROXY_ADDRESS)},
            ),
        )

    publish.assert_awaited_once()
