from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from datetime import datetime, timedelta, timezone

import pytest

from gpustack.schemas.cache_services import CacheServiceStateEnum
from gpustack.schemas.config import ModelInstanceProxyModeEnum
from gpustack.schemas.models import (
    DistributedServerCoordinateModeEnum,
    DistributedServers,
    ModelInstanceSubordinateWorker,
    ModelInstanceStateEnum,
    ModelInstance,
    Model,
    ModelInstanceWorkloadStateEnum,
    ModelInstanceWorkload,
    ModelInstanceComponent,
    ComputedResourceClaim,
)
from gpustack.schemas.workers import Maintenance, Worker, WorkerStateEnum
from gpustack.server.bus import Event, EventType, Subscriber
from gpustack.server.controllers import WorkerController
from gpustack.server.worker_syncer import WorkerSyncer
from gpustack.server.services import WorkerService, ModelInstanceService
from gpustack.api.exceptions import ConflictException
from gpustack.utils.model_instance_workers import (
    get_model_instance_worker_match,
    model_instance_endpoints,
)
from tests.fixtures.workers.fixtures import (
    linux_nvidia_1_4090_24gx1,
    linux_nvidia_2_4080_16gx2,
)
from tests.utils.mock import mock_async_session
from tests.utils.model import new_model, new_model_instance, new_model_instance_workload


@pytest.fixture
def managed_worker():
    main, sub = linux_nvidia_1_4090_24gx1(), linux_nvidia_2_4080_16gx2()
    for worker in (main, sub):
        worker.cluster_id = 1
        worker.state = WorkerStateEnum.READY
        worker.unreachable = False
        worker.heartbeat_time = datetime.now(timezone.utc)
    instance = new_model_instance(
        1,
        "managed",
        1,
        worker_id=main.id,
        state=ModelInstanceStateEnum.RUNNING,
        gpu_indexes=[0],
        computed_resource_claim=ComputedResourceClaim(vram={0: 100}),
    )
    instance.cluster_id = 1
    instance.worker_name = main.name
    instance.restart_count = 3
    instance.distributed_servers = DistributedServers(
        workloads=[
            new_model_instance_workload(
                worker_id=worker.id, node_rank=index, state="running"
            )
            for index, worker in enumerate((main, sub))
        ],
        subordinate_workers=[
            ModelInstanceSubordinateWorker(
                worker_id=sub.id,
                worker_name=sub.name,
                gpu_indexes=[0],
                computed_resource_claim=ComputedResourceClaim(vram={0: 200}),
            )
        ],
    )
    instance.distributed_servers.workloads[0].dp_rank_placements[0].ready = True
    cm = mock_async_session()
    session = cm.__aenter__.return_value
    session.get.side_effect = lambda cls, key, **kwargs: (
        instance
        if cls is ModelInstance
        else (main if key == main.id else sub if key == sub.id else None)
    )
    return SimpleNamespace(
        main=main, sub=sub, instance=instance, cm=cm, session=session
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("components", [False, True])
@pytest.mark.parametrize("headless", [False, True])
@pytest.mark.parametrize(
    "event_type", [EventType.CREATED, EventType.UPDATED, EventType.DELETED]
)
async def test_managed_worker_loss_retains_the_complete_instance(
    managed_worker, headless, event_type, components
):
    state = managed_worker
    worker = state.sub if headless else state.main
    if components:
        state.instance.distributed_servers.workloads = [
            ModelInstanceWorkload(
                name='engine',
                worker_id=state.main.id,
                state='running',
                component=dict(
                    kind='sglang_engine', api_port=41000, dp_size=2, ready=True
                ),
            ),
            ModelInstanceWorkload(
                name='smg',
                worker_id=state.main.id,
                state='running',
                component=dict(
                    kind='sglang_smg', api_port=41002, metrics_port=41003, ready=True
                ),
            ),
            ModelInstanceWorkload(
                name='headless',
                worker_id=state.sub.id,
                state='running',
                component=dict(kind='sglang_engine'),
            ),
        ]
        state.instance.distributed_servers.orchestration_mode = "managed"
    worker.unreachable = True
    worker.state = WorkerStateEnum.UNREACHABLE
    unaffected = [
        item.model_copy(deep=True)
        for item in state.instance.distributed_servers.workloads
        if item.worker_id != worker.id
    ]
    if event_type == EventType.DELETED:
        state.session.get.side_effect = lambda cls, key, **kwargs: (
            state.instance if cls is ModelInstance else None
        )
    with (
        patch("gpustack.server.controllers.async_session", return_value=state.cm),
        patch.object(
            ModelInstance, "all_by_field", AsyncMock(return_value=[state.instance])
        ),
        patch(
            "gpustack.server.controllers.ModelInstanceService.update", AsyncMock()
        ) as update,
        patch(
            "gpustack.server.controllers.ModelInstanceService.batch_delete", AsyncMock()
        ) as delete,
    ):
        await WorkerController(MagicMock())._reconcile(
            Event(
                type=event_type,
                data=worker,
                changed_fields={"labels": ({}, {"a": "b"})},
            )
        )
    delete.assert_not_awaited()
    update.assert_awaited_once()
    patch_dict = update.await_args.args[1]
    assert patch_dict["state"] == ModelInstanceStateEnum.UNREACHABLE
    assert patch_dict["state_message"] == f"Worker {worker.id} is unavailable."
    local = [
        item
        for item in patch_dict["distributed_servers"].workloads
        if item.worker_id == worker.id
    ]
    assert all(item.state == ModelInstanceWorkloadStateEnum.UNKNOWN for item in local)
    assert all(
        not placement.ready for item in local for placement in item.dp_rank_placements
    )
    assert [
        item
        for item in patch_dict["distributed_servers"].workloads
        if item.worker_id != worker.id
    ] == unaffected
    for item in local:
        if item.component is not None:
            assert item.component.ready is (False if item.component.api_port else None)
    DistributedServers.model_validate_json(
        patch_dict["distributed_servers"].model_dump_json()
    )
    assert state.instance.worker_id == state.main.id
    assert state.instance.restart_count == 3
    assert state.instance.draining_since is None
    assert state.instance.computed_resource_claim.vram == {0: 100}


@pytest.mark.parametrize("managed", [False, True])
def test_managed_worker_membership_uses_id_instead_of_reused_name(
    managed_worker, managed
):
    state = managed_worker
    if not managed:
        state.instance.distributed_servers.workloads = None
        state.instance.distributed_servers.orchestration_mode = "legacy"
    match = get_model_instance_worker_match(
        state.instance, worker_id=999, worker_name=state.sub.name
    )
    assert match.matched is (not managed)


@pytest.mark.asyncio
@pytest.mark.parametrize("original", [False, True])
async def test_worker_sync_persists_reachability_changes_during_maintenance(
    managed_worker, original
):
    state = managed_worker
    worker = state.main
    worker.state = WorkerStateEnum.MAINTENANCE
    worker.state_message = "planned"
    worker.maintenance = Maintenance(enabled=True, message="planned")
    worker.unreachable = original
    stored = worker.model_copy(deep=True)

    async def probe(current):
        current.unreachable = not original

    syncer = WorkerSyncer(lambda: MagicMock(), lambda: MagicMock())
    with (
        patch("gpustack.server.worker_syncer.async_session", return_value=state.cm),
        patch.object(Worker, "all", AsyncMock(return_value=[worker])),
        patch.object(syncer, "_should_check_unreachable", return_value=True),
        patch.object(syncer, "_set_worker_unreachable", AsyncMock(side_effect=probe)),
        patch.object(Worker, "all_by_ids", AsyncMock(return_value=[stored])),
        patch.object(WorkerService, "batch_update", AsyncMock()) as update,
    ):
        await syncer._sync_workers_states()
    update.assert_awaited_once()
    assert stored.unreachable is (not original)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "manifest", [None, [], [new_model_instance_workload(state="unknown")]]
)
@pytest.mark.parametrize("location", ["main", "headless", "unrelated"])
async def test_worker_identity_is_kept_until_managed_tasks_stop(
    managed_worker, manifest, location
):
    state = managed_worker
    target = state.main if location == "main" else state.sub
    if location == "unrelated":
        target = state.main.model_copy(deep=True)
        target.id = 999
    state.session.get.side_effect = lambda cls, key, **kwargs: (
        target if cls is Worker else state.instance
    )
    state.instance.distributed_servers = DistributedServers(
        workloads=manifest,
        subordinate_workers=state.instance.distributed_servers.subordinate_workers,
    )
    state.session.exec.return_value.all.return_value = [state.instance]
    with (
        patch.object(Worker, "delete", AsyncMock()) as delete,
        patch("gpustack.server.services.delete_cache_by_key", AsyncMock()),
    ):
        if manifest and location != "unrelated":
            with pytest.raises(ConflictException):
                await WorkerService(state.session).delete(target)
            delete.assert_not_awaited()
        else:
            await WorkerService(state.session).delete(target)
            delete.assert_awaited_once()


@pytest.fixture(autouse=True)
def cache_instances(monkeypatch):
    lookup = AsyncMock(return_value=[])
    monkeypatch.setattr(
        "gpustack.server.controllers.CacheServiceInstance.all_by_field", lookup
    )
    return lookup


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "worker_state, unreachable, changed_fields",
    [
        (
            WorkerStateEnum.NOT_READY,
            False,
            {"state": (WorkerStateEnum.READY, WorkerStateEnum.NOT_READY)},
        ),
        (
            WorkerStateEnum.UNREACHABLE,
            True,
            {"state": (WorkerStateEnum.READY, WorkerStateEnum.UNREACHABLE)},
        ),
        (WorkerStateEnum.READY, True, {"unreachable": (False, True)}),
    ],
)
@pytest.mark.parametrize("model_location", ["none", "other_worker", "same_worker"])
async def test_worker_offline_marks_cache_instances_without_model_dependency(
    cache_instances, worker_state, unreachable, changed_fields, model_location
):
    worker = linux_nvidia_1_4090_24gx1()
    worker.state = worker_state
    worker.unreachable = unreachable
    cache_instance = SimpleNamespace(
        name="cache-instance",
        worker_id=worker.id,
        state=CacheServiceStateEnum.RUNNING,
        update=AsyncMock(),
    )
    cache_instances.return_value = [cache_instance]
    models = []
    if model_location != "none":
        model = new_model_instance(
            1,
            "model-instance",
            1,
            worker_id=worker.id if model_location == "same_worker" else worker.id + 1,
            state=ModelInstanceStateEnum.RUNNING,
        )
        models.append(model)

    event = Event(type=EventType.UPDATED, data=worker, changed_fields=changed_fields)
    with (
        patch(
            "gpustack.server.controllers.async_session",
            return_value=mock_async_session(),
        ),
        patch(
            "gpustack.server.controllers.ModelInstance.all_by_field",
            AsyncMock(return_value=models),
        ),
        patch(
            "gpustack.server.controllers.ModelInstanceService.update",
            new_callable=AsyncMock,
        ) as update_model,
    ):
        await WorkerController(MagicMock())._reconcile(event)

    cache_instances.assert_awaited_once()
    assert cache_instances.await_args.args[1:] == ("worker_id", worker.id)
    cache_instance.update.assert_awaited_once()
    assert cache_instance.update.await_args.args[1] == {
        "state": CacheServiceStateEnum.UNREACHABLE,
        "healthy": False,
        "state_message": "Worker is unreachable from the server",
    }
    if model_location == "same_worker":
        update_model.assert_awaited_once()
        assert (
            update_model.await_args.args[1]["state"]
            == ModelInstanceStateEnum.UNREACHABLE
        )
    else:
        update_model.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "state",
    [
        CacheServiceStateEnum.PENDING,
        CacheServiceStateEnum.STARTING,
        CacheServiceStateEnum.ERROR,
        CacheServiceStateEnum.UNREACHABLE,
    ],
)
async def test_worker_offline_preserves_non_running_cache_instances(
    cache_instances, state
):
    worker = linux_nvidia_1_4090_24gx1()
    worker.state = WorkerStateEnum.NOT_READY
    instance = SimpleNamespace(worker_id=worker.id, state=state, update=AsyncMock())
    cache_instances.return_value = [instance]
    event = Event(
        type=EventType.UPDATED,
        data=worker,
        changed_fields={"state": (WorkerStateEnum.READY, worker.state)},
    )
    with (
        patch(
            "gpustack.server.controllers.async_session",
            return_value=mock_async_session(),
        ),
        patch(
            "gpustack.server.controllers.ModelInstance.all_by_field",
            AsyncMock(return_value=[]),
        ),
    ):
        await WorkerController(MagicMock())._reconcile(event)

    cache_instances.assert_awaited_once()
    instance.update.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "event_type, worker_state, changed_fields",
    [
        (
            EventType.UPDATED,
            WorkerStateEnum.READY,
            {"state": (WorkerStateEnum.NOT_READY, WorkerStateEnum.READY)},
        ),
        (
            EventType.UPDATED,
            WorkerStateEnum.MAINTENANCE,
            {"state": (WorkerStateEnum.READY, WorkerStateEnum.MAINTENANCE)},
        ),
        (EventType.DELETED, WorkerStateEnum.NOT_READY, None),
        (EventType.UPDATED, WorkerStateEnum.READY, {"labels": ({}, {"a": "b"})}),
    ],
)
async def test_worker_events_leave_cache_lifecycle_to_its_controllers(
    cache_instances, event_type, worker_state, changed_fields
):
    worker = linux_nvidia_1_4090_24gx1()
    worker.state = worker_state
    worker.unreachable = False
    event = Event(type=event_type, data=worker, changed_fields=changed_fields)
    with (
        patch(
            "gpustack.server.controllers.async_session",
            return_value=mock_async_session(),
        ),
        patch(
            "gpustack.server.controllers.ModelInstance.all_by_field",
            AsyncMock(return_value=[]),
        ),
    ):
        await WorkerController(MagicMock())._reconcile(event)

    cache_instances.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "final_state",
    [WorkerStateEnum.NOT_READY, WorkerStateEnum.UNREACHABLE, WorkerStateEnum.READY],
)
@pytest.mark.parametrize("changed_fields", [{"labels": ({}, {"zone": "a"})}, {}])
async def test_cache_availability_uses_latest_coalesced_worker_snapshot(
    cache_instances, final_state, changed_fields
):
    worker = linux_nvidia_1_4090_24gx1()
    worker.state = (
        final_state
        if final_state != WorkerStateEnum.READY
        else WorkerStateEnum.NOT_READY
    )
    worker.unreachable = False
    subscriber = Subscriber(topic="worker", source="worker_controller")
    await subscriber.enqueue(
        Event(
            type=EventType.UPDATED,
            data=worker.model_copy(deep=True),
            changed_fields={"state": (WorkerStateEnum.READY, worker.state)},
        )
    )
    if final_state == WorkerStateEnum.READY:
        previous_state = worker.state
        worker.state = final_state
        await subscriber.enqueue(
            Event(
                type=EventType.UPDATED,
                data=worker.model_copy(deep=True),
                changed_fields={"state": (previous_state, final_state)},
            )
        )
    if "labels" in changed_fields:
        worker.labels = changed_fields["labels"][1]
    await subscriber.enqueue(
        Event(type=EventType.UPDATED, data=worker, changed_fields=changed_fields)
    )
    event = await subscriber.receive()
    if changed_fields:
        state_diff = (
            ([WorkerStateEnum.READY], [final_state])
            if final_state == WorkerStateEnum.READY
            else (WorkerStateEnum.READY, final_state)
        )
        assert event.changed_fields == {**changed_fields, "state": state_diff}
    else:
        assert event.changed_fields == {}
        assert event.changes_unknown
    assert subscriber.queue.empty()

    instance = SimpleNamespace(
        worker_id=worker.id,
        name="cache-instance",
        state=CacheServiceStateEnum.RUNNING,
        update=AsyncMock(),
    )
    cache_instances.return_value = [instance]
    with (
        patch(
            "gpustack.server.controllers.async_session",
            return_value=mock_async_session(),
        ),
        patch(
            "gpustack.server.controllers.ModelInstance.all_by_field",
            AsyncMock(return_value=[]),
        ),
    ):
        await WorkerController(MagicMock())._reconcile(event)

    if final_state == WorkerStateEnum.READY:
        instance.update.assert_not_awaited()
    else:
        instance.update.assert_awaited_once()
        assert instance.update.await_args.args[1] == {
            "state": CacheServiceStateEnum.UNREACHABLE,
            "healthy": False,
            "state_message": "Worker is unreachable from the server",
        }


@pytest.mark.asyncio
async def test_worker_controller_marks_distributed_subordinate_unreachable_when_worker_unreachable():
    main_worker = linux_nvidia_1_4090_24gx1()
    subordinate_worker = linux_nvidia_2_4080_16gx2()
    subordinate_worker.state = WorkerStateEnum.UNREACHABLE
    subordinate_worker.unreachable = True

    instance = new_model_instance(
        1,
        "distributed-instance",
        1,
        worker_id=main_worker.id,
        state=ModelInstanceStateEnum.RUNNING,
    )
    instance.worker_name = main_worker.name
    instance.distributed_servers = DistributedServers(
        mode=DistributedServerCoordinateModeEnum.RUN_FIRST,
        subordinate_workers=[
            ModelInstanceSubordinateWorker(
                worker_id=subordinate_worker.id,
                worker_name=subordinate_worker.name,
                worker_ip=subordinate_worker.ip,
                state=ModelInstanceStateEnum.RUNNING,
            )
        ],
    )

    update = AsyncMock(return_value=instance.name)
    event = Event(
        type=EventType.UPDATED,
        data=subordinate_worker,
        changed_fields={"state": (WorkerStateEnum.READY, WorkerStateEnum.UNREACHABLE)},
    )

    with (
        patch(
            "gpustack.server.controllers.async_session",
            return_value=mock_async_session(),
        ),
        patch(
            "gpustack.server.controllers.ModelInstance.all_by_field",
            AsyncMock(return_value=[instance]),
        ),
        patch(
            "gpustack.server.controllers.ModelInstanceService.update",
            update,
        ),
    ):
        controller = WorkerController(MagicMock())
        await controller._reconcile(event)

    update.assert_awaited_once()
    updated_instance = update.await_args.args[-2]
    patch_dict = update.await_args.args[-1]
    assert updated_instance.name == instance.name
    assert "state" not in patch_dict
    assert "state_message" not in patch_dict
    subordinate_patch = patch_dict["distributed_servers"].subordinate_workers[0]
    assert subordinate_patch.state == ModelInstanceStateEnum.UNREACHABLE
    assert subordinate_patch.state_message == "Worker is unreachable from the server"


@pytest.fixture
def legacy_worker(managed_worker, monkeypatch):
    state = managed_worker
    state.instance.distributed_servers.workloads = None
    state.instance.distributed_servers.orchestration_mode = "legacy"
    state.instance.distributed_servers.subordinate_workers[0].state = (
        ModelInstanceStateEnum.RUNNING
    )
    monkeypatch.setattr("gpustack.server.controllers.async_session", lambda: state.cm)
    monkeypatch.setattr(
        ModelInstance, "all_by_field", AsyncMock(return_value=[state.instance])
    )
    state.update = AsyncMock()
    monkeypatch.setattr(ModelInstanceService, "update", state.update)
    return state


@pytest.mark.asyncio
@pytest.mark.parametrize("headless", [False, True], ids=["main", "subordinate"])
@pytest.mark.parametrize(
    "change, unreachable, heartbeat_expired, expected_worker_state",
    [
        ("probe_failed", True, False, WorkerStateEnum.MAINTENANCE),
        ("probe_recovered", False, False, WorkerStateEnum.MAINTENANCE),
        ("enabled", True, False, WorkerStateEnum.MAINTENANCE),
        ("disabled_healthy", False, False, WorkerStateEnum.READY),
        ("disabled_heartbeat_lost", False, True, WorkerStateEnum.NOT_READY),
        ("disabled_healthz_failed", True, False, WorkerStateEnum.UNREACHABLE),
    ],
)
async def test_legacy_instance_availability_respects_maintenance(
    legacy_worker,
    headless,
    change,
    unreachable,
    heartbeat_expired,
    expected_worker_state,
):
    state = legacy_worker
    subordinate = state.instance.distributed_servers.subordinate_workers[0]
    worker = state.sub if headless else state.main
    worker.proxy_mode = ModelInstanceProxyModeEnum.DIRECT
    worker.state = WorkerStateEnum.MAINTENANCE
    worker.state_message = "planned"
    worker.maintenance = Maintenance(enabled=not change.startswith("disabled"))
    worker.unreachable = unreachable
    if heartbeat_expired:
        worker.heartbeat_time -= timedelta(days=1)
    worker.compute_state()
    assert worker.state == expected_worker_state
    if change.startswith("probe"):
        changed_fields = {"unreachable": (not unreachable, unreachable)}
    else:
        previous = (
            WorkerStateEnum.UNREACHABLE
            if change == "enabled"
            else WorkerStateEnum.MAINTENANCE
        )
        changed_fields = {"state": (previous, worker.state)}

    await WorkerController(MagicMock())._reconcile(
        Event(type=EventType.UPDATED, data=worker, changed_fields=changed_fields)
    )

    if expected_worker_state in (
        WorkerStateEnum.MAINTENANCE,
        WorkerStateEnum.READY,
    ):
        state.update.assert_not_awaited()
        assert state.instance.state == ModelInstanceStateEnum.RUNNING
        assert subordinate.state == ModelInstanceStateEnum.RUNNING
    else:
        state.update.assert_awaited_once()
        changes = state.update.await_args.args[1]
        if headless:
            assert "state" not in changes
            assert (
                changes["distributed_servers"].subordinate_workers[0].state
                == ModelInstanceStateEnum.UNREACHABLE
            )
        else:
            assert changes["state"] == ModelInstanceStateEnum.UNREACHABLE
            assert subordinate.state == ModelInstanceStateEnum.RUNNING


@pytest.mark.asyncio
@pytest.mark.parametrize("headless", [False, True], ids=["main", "subordinate"])
@pytest.mark.parametrize(
    "proxy_mode, unreachable, changed_field",
    [
        (ModelInstanceProxyModeEnum.WORKER, True, "unreachable"),
        (ModelInstanceProxyModeEnum.TUNNEL, True, "unreachable"),
        (ModelInstanceProxyModeEnum.TUNNEL, False, "proxy_address"),
        (ModelInstanceProxyModeEnum.TUNNEL, False, "labels"),
    ],
)
async def test_legacy_proxy_loss_marks_instances_unreachable(
    legacy_worker, headless, proxy_mode, unreachable, changed_field
):
    state = legacy_worker
    worker = state.sub if headless else state.main
    worker.proxy_mode = proxy_mode
    worker.unreachable = unreachable
    worker.maintenance = Maintenance(enabled=True)
    address = "http://127.0.0.1:30079"
    worker.proxy_address = address if unreachable else None
    worker.compute_state()
    changes = {
        "unreachable": (False, True),
        "proxy_address": (address, None),
        "labels": ({}, {"planned": "true"}),
    }

    await WorkerController(MagicMock())._reconcile(
        Event(
            type=EventType.UPDATED,
            data=worker,
            changed_fields={changed_field: changes[changed_field]},
        )
    )

    if headless:
        state.update.assert_not_awaited()
    else:
        state.update.assert_awaited_once()
        assert (
            state.update.await_args.args[1]["state"]
            == ModelInstanceStateEnum.UNREACHABLE
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("changed", ["engine_error", "reassigned"])
async def test_maintenance_path_loss_rechecks_current_legacy_instance(
    legacy_worker, changed
):
    s = legacy_worker
    s.main.state = WorkerStateEnum.MAINTENANCE
    s.main.proxy_mode = ModelInstanceProxyModeEnum.TUNNEL
    s.main.proxy_address = None
    current = s.instance.model_copy(deep=True)
    if changed == "engine_error":
        current.state = ModelInstanceStateEnum.ERROR
        current.state_message = "engine failed"
    else:
        current.worker_id, current.worker_name = s.sub.id, s.sub.name
    s.session.get.side_effect = lambda cls, key, **kwargs: (
        current if cls is ModelInstance else s.main
    )
    await WorkerController(MagicMock())._reconcile(
        Event(
            type=EventType.UPDATED,
            data=s.main,
            changed_fields={"proxy_address": ("http://proxy", None)},
        )
    )
    s.update.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("headless", [False, True], ids=["main", "subordinate"])
@pytest.mark.parametrize("stale_disconnect", [False, True])
async def test_tunnel_reconnect_does_not_change_legacy_instance_state(
    legacy_worker, headless, stale_disconnect
):
    state = legacy_worker
    worker = state.sub if headless else state.main
    worker.proxy_mode = ModelInstanceProxyModeEnum.TUNNEL
    worker.proxy_address = "http://127.0.0.1:30079"
    worker.maintenance = Maintenance(enabled=True)
    worker.compute_state()
    hint = worker.model_copy(deep=True)
    if stale_disconnect:
        hint.proxy_address = None
        changed_fields = {"proxy_address": (worker.proxy_address, None)}
    else:
        state.instance.state = ModelInstanceStateEnum.UNREACHABLE
        state.instance.distributed_servers.subordinate_workers[0].state = (
            ModelInstanceStateEnum.UNREACHABLE
        )
        changed_fields = {"proxy_address": (None, worker.proxy_address)}
    before = state.instance.model_dump()

    await WorkerController(MagicMock())._reconcile(
        Event(type=EventType.UPDATED, data=hint, changed_fields=changed_fields)
    )

    state.update.assert_not_awaited()
    assert state.instance.model_dump() == before


@pytest.mark.asyncio
@pytest.mark.parametrize("maintenance", [False, True])
async def test_worker_controller_deletes_distributed_instance_when_subordinate_worker_deleted(
    maintenance,
):
    main_worker = linux_nvidia_1_4090_24gx1()
    subordinate_worker = linux_nvidia_2_4080_16gx2()
    subordinate_worker.state = (
        WorkerStateEnum.MAINTENANCE if maintenance else WorkerStateEnum.READY
    )
    subordinate_worker.maintenance = Maintenance(enabled=maintenance)

    instance = new_model_instance(
        1,
        "distributed-instance",
        1,
        worker_id=main_worker.id,
        state=ModelInstanceStateEnum.RUNNING,
    )
    instance.worker_name = main_worker.name
    instance.distributed_servers = DistributedServers(
        mode=DistributedServerCoordinateModeEnum.RUN_FIRST,
        subordinate_workers=[
            ModelInstanceSubordinateWorker(
                worker_id=subordinate_worker.id,
                worker_name=subordinate_worker.name,
                worker_ip=subordinate_worker.ip,
                state=ModelInstanceStateEnum.RUNNING,
            )
        ],
    )

    batch_delete = AsyncMock(return_value=[instance.name])
    event = Event(type=EventType.DELETED, data=subordinate_worker)

    with (
        patch(
            "gpustack.server.controllers.async_session",
            return_value=mock_async_session(),
        ),
        patch(
            "gpustack.server.controllers.ModelInstance.all_by_field",
            AsyncMock(return_value=[instance]),
        ),
        patch(
            "gpustack.server.controllers.ModelInstanceService.batch_delete",
            batch_delete,
        ),
    ):
        controller = WorkerController(MagicMock())
        await controller._reconcile(event)

    batch_delete.assert_awaited_once()
    deleted_instances = batch_delete.await_args.args[-1]
    assert [item.name for item in deleted_instances] == [instance.name]


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["new_generation", "worker_recovered", "stale_delete"])
async def test_managed_loss_uses_current_generation_and_worker_state(
    managed_worker, case
):
    state = managed_worker
    hint = state.instance.model_copy(deep=True)
    old_worker = state.main.model_copy(deep=True)
    old_worker.state = WorkerStateEnum.UNREACHABLE
    old_worker.unreachable = True
    if case == "new_generation":
        state.instance.restart_count += 1
    with patch(
        "gpustack.server.controllers.ModelInstanceService.update", AsyncMock()
    ) as update:
        await WorkerController(MagicMock())._mark_managed_instance_unreachable(
            state.session, hint, old_worker, deleted=case == "stale_delete"
        )
    update.assert_not_awaited()
    state.session.commit.assert_awaited_once()
    assert state.instance.state == ModelInstanceStateEnum.RUNNING
    assert state.session.get.call_args_list[0].kwargs == {
        "with_for_update": True,
        "populate_existing": True,
    }


@pytest.mark.parametrize("components", [False, True])
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "task_state",
    [ModelInstanceWorkloadStateEnum.FAILED, ModelInstanceWorkloadStateEnum.STOPPED],
)
async def test_worker_loss_preserves_known_failure_and_stop_confirmation(
    managed_worker, task_state, components
):
    state = managed_worker
    state.main.unreachable = True
    state.instance.state = ModelInstanceStateEnum.ERROR
    state.instance.state_message = "first rank failure"
    task = state.instance.distributed_servers.workloads[0]
    if components:
        task.dp_rank_placements = []
        task.component = ModelInstanceComponent(
            kind='sglang_engine', api_port=41000, dp_size=1, ready=True
        )
        other = state.instance.distributed_servers.workloads[1]
        other.dp_rank_placements = []
        other.component = ModelInstanceComponent(kind='sglang_engine')
    task.state = task_state
    if task.dp_rank_placements:
        task.dp_rank_placements[0].ready = False
    with patch(
        "gpustack.server.controllers.ModelInstanceService.update", AsyncMock()
    ) as update:
        await WorkerController(MagicMock())._mark_managed_instance_unreachable(
            state.session, state.instance, state.main
        )
    if components:
        update.assert_awaited_once()
        servers = update.await_args.args[1]['distributed_servers']
        assert servers.workloads[0].component.ready is False
        DistributedServers.model_validate_json(servers.model_dump_json())
    else:
        update.assert_not_awaited()
    assert task.state == task_state
    assert state.instance.state_message == "first rank failure"


@pytest.mark.asyncio
async def test_worker_ready_does_not_promote_unknown_managed_tasks(managed_worker):
    state = managed_worker
    state.instance.state = ModelInstanceStateEnum.UNREACHABLE
    state.instance.distributed_servers.workloads[1].state = (
        ModelInstanceWorkloadStateEnum.UNKNOWN
    )
    with (
        patch("gpustack.server.controllers.async_session", return_value=state.cm),
        patch.object(
            ModelInstance, "all_by_field", AsyncMock(return_value=[state.instance])
        ),
        patch(
            "gpustack.server.controllers.ModelInstanceService.update", AsyncMock()
        ) as update,
    ):
        await WorkerController(MagicMock())._reconcile(
            Event(
                type=EventType.UPDATED,
                data=state.sub,
                changed_fields={
                    "state": (WorkerStateEnum.UNREACHABLE, WorkerStateEnum.READY)
                },
            )
        )
    update.assert_not_awaited()
    assert state.instance.state == ModelInstanceStateEnum.UNREACHABLE
    assert state.instance.restart_count == 3


@pytest.mark.asyncio
async def test_repeated_worker_loss_does_not_republish_unchanged_state(managed_worker):
    state = managed_worker
    state.sub.unreachable = True

    async def apply(row, patch):
        for key, value in patch.items():
            setattr(row, key, value)

    with patch(
        "gpustack.server.controllers.ModelInstanceService.update",
        AsyncMock(side_effect=apply),
    ) as update:
        controller = WorkerController(MagicMock())
        await controller._mark_managed_instance_unreachable(
            state.session, state.instance, state.sub
        )
        await controller._mark_managed_instance_unreachable(
            state.session, state.instance, state.sub
        )
    update.assert_awaited_once()
    assert state.instance.restart_count == 3


@pytest.mark.asyncio
async def test_stale_ready_event_still_observes_current_worker_loss(managed_worker):
    state = managed_worker
    hint = state.main.model_copy(deep=True)
    state.main.unreachable = True
    with (
        patch("gpustack.server.controllers.async_session", return_value=state.cm),
        patch.object(
            ModelInstance, "all_by_field", AsyncMock(return_value=[state.instance])
        ),
        patch(
            "gpustack.server.controllers.ModelInstanceService.update", AsyncMock()
        ) as update,
    ):
        await WorkerController(MagicMock())._reconcile(
            Event(
                type=EventType.UPDATED,
                data=hint,
                changed_fields={
                    "state": (WorkerStateEnum.UNREACHABLE, WorkerStateEnum.READY)
                },
            )
        )
    update.assert_awaited_once()
    assert update.await_args.args[1]["state"] == ModelInstanceStateEnum.UNREACHABLE


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "headless", [True, False], ids=["compute-only", "direct-entry"]
)
async def test_maintenance_keeps_observed_running_workloads(managed_worker, headless):
    state = managed_worker
    worker = state.sub if headless else state.main
    worker.proxy_mode = (
        ModelInstanceProxyModeEnum.TUNNEL
        if headless
        else ModelInstanceProxyModeEnum.DIRECT
    )
    worker.state = WorkerStateEnum.MAINTENANCE
    worker.heartbeat_time -= timedelta(days=1)
    worker.unreachable = True
    before = state.instance.model_dump()
    with (
        patch("gpustack.server.controllers.async_session", return_value=state.cm),
        patch.object(
            ModelInstance, "all_by_field", AsyncMock(return_value=[state.instance])
        ),
        patch.object(
            Worker, "all_by_ids", AsyncMock(return_value=[state.main, state.sub])
        ),
        patch.object(ModelInstanceService, "update", AsyncMock()) as update,
    ):
        await WorkerController(MagicMock())._reconcile(
            Event(
                type=EventType.UPDATED,
                data=worker,
                changed_fields={"unreachable": (False, True)},
            )
        )
    update.assert_not_awaited()
    assert state.instance.model_dump() == before


@pytest.mark.asyncio
@pytest.mark.parametrize("report_first", [True, False])
async def test_managed_maintenance_partial_loss_then_last_path_disconnects(
    managed_worker,
    report_first,
):
    s = managed_worker
    first, second = s.main, s.sub
    for worker in (first, second):
        worker.state = WorkerStateEnum.MAINTENANCE
        worker.proxy_mode = ModelInstanceProxyModeEnum.TUNNEL
        worker.proxy_address = "http://proxy:30079"
    placement = s.instance.distributed_servers.workloads[1].dp_rank_placements[0]
    placement.node_rank, placement.dp_rank, placement.api_port, placement.ready = (
        0,
        1,
        40001,
        True,
    )
    controller = WorkerController(MagicMock())

    async def apply(instance, source):
        for key, value in source.items():
            setattr(instance, key, value)

    async def disconnect(worker):
        worker.proxy_address = None
        await controller._reconcile(
            Event(
                type=EventType.UPDATED,
                data=worker,
                changed_fields={"labels": ({}, {"zone": "a"})},
            )
        )

    with (
        patch("gpustack.server.controllers.async_session", return_value=s.cm),
        patch.object(
            ModelInstance, "all_by_field", AsyncMock(return_value=[s.instance])
        ),
        patch.object(Worker, "all_by_ids", AsyncMock(return_value=[first, second])),
        patch.object(ModelInstanceService, "update", AsyncMock(side_effect=apply)),
    ):
        await disconnect(first)
        assert s.instance.state == ModelInstanceStateEnum.RUNNING
        assert [e.worker_id for e in model_instance_endpoints(s.instance)] == [
            second.id
        ]
        first.proxy_address = "http://proxy:30079"
        assert [e.worker_id for e in model_instance_endpoints(s.instance)] == [
            second.id
        ]
        first.proxy_address = None
        await disconnect(second)
        assert s.instance.state == ModelInstanceStateEnum.UNREACHABLE
        servers = s.instance.distributed_servers
        assert set(servers.maintenance_pending_worker_ids) == {first.id, second.id}
        assert all(
            task.state == ModelInstanceWorkloadStateEnum.RUNNING
            for task in servers.workloads
        )
        assert not any(p.ready for w in servers.workloads for p in w.dp_rank_placements)

        async def reconnect():
            first.proxy_address = "http://proxy:30079"
            await controller._reconcile(
                Event(
                    type=EventType.UPDATED,
                    data=first,
                    changed_fields={"proxy_address": (None, first.proxy_address)},
                )
            )

        if not report_first:
            await reconnect()
            assert s.instance.state == ModelInstanceStateEnum.UNREACHABLE

        from gpustack.gateway.utils import model_instances_registry_list
        from gpustack.routes.model_instances import _merge_workload_report
        from gpustack.schemas.principals import PrincipalType
        from gpustack.utils.model_instance_workers import worker_workload_report

        observed = servers.workloads[0].model_copy(deep=True)
        observed.dp_rank_placements[0].ready = True
        report = worker_workload_report(s.instance, first.id, [observed])
        ctx = SimpleNamespace(
            user=SimpleNamespace(kind=PrincipalType.SYSTEM, worker=first)
        )
        s.instance.distributed_servers = _merge_workload_report(
            s.instance, ctx, report, current_worker=first
        )
        second.heartbeat_time -= timedelta(days=1)
        await ModelInstanceService(s.session).reconcile_managed_instance(
            s.instance.id, s.instance.restart_count, allow_restart=False
        )
        if report_first:
            assert s.instance.state == ModelInstanceStateEnum.UNREACHABLE
            await reconnect()
        assert s.instance.state == ModelInstanceStateEnum.RUNNING
        assert [e.worker_id for e in model_instance_endpoints(s.instance)] == [first.id]
        destinations = model_instances_registry_list(
            [s.instance], {w.id: w for w in (first, second)}
        )
        assert len(destinations) == 1
        assert destinations[0][2].name.endswith("-dp0")


@pytest.mark.asyncio
@pytest.mark.parametrize('event_type', [EventType.UPDATED, EventType.DELETED])
@pytest.mark.parametrize('recovering', [False, True])
async def test_guarded_legacy_worker_loss_cannot_retire_the_stop_barrier(
    managed_worker, event_type, recovering
):
    from uuid import uuid4
    from gpustack.schemas.models import ModelInstanceLegacyStop

    s = managed_worker
    s.instance.distributed_servers.workloads = None
    s.instance.distributed_servers.orchestration_mode = "legacy"
    if recovering:
        s.instance.state = ModelInstanceStateEnum.ERROR
        s.instance.state_message = 'engine failed'
    s.instance.distributed_servers.legacy_stop = ModelInstanceLegacyStop(
        token=uuid4(),
        restart_count=3,
        worker_ids=[s.main.id, s.sub.id],
        worker_principal_ids={s.main.id: 10, s.sub.id: 20},
    )
    before = s.instance.model_dump()
    s.main.state, s.main.unreachable = WorkerStateEnum.UNREACHABLE, True
    with (
        patch('gpustack.server.controllers.async_session', return_value=s.cm),
        patch.object(
            ModelInstance, 'all_by_field', AsyncMock(return_value=[s.instance])
        ),
        patch.object(ModelInstanceService, 'batch_delete', AsyncMock()) as remove,
        patch.object(ModelInstanceService, 'update', AsyncMock()) as update,
    ):
        await WorkerController(MagicMock())._reconcile(
            Event(
                type=event_type,
                data=s.main,
                changed_fields={'state': (None, s.main.state)},
            )
        )
    remove.assert_not_awaited()
    update.assert_not_awaited()
    assert s.instance.model_dump() == before
    s.session.exec.return_value.all.return_value = [s.instance]
    with patch.object(Worker, 'delete', AsyncMock()) as delete:
        with pytest.raises(ConflictException):
            await WorkerService(s.session).delete(s.main)
        delete.assert_not_awaited()


def test_worker_status_does_not_expose_orchestration_admission_fields():
    from gpustack.schemas.workers import WorkerStatus

    status = WorkerStatus.model_validate(
        {'orchestration': {'protocol_version': 1, 'admission_blocked': True}}
    )
    assert 'orchestration' not in status.model_dump()
    assert 'orchestration' not in WorkerStatus.model_json_schema()['properties']


@pytest.mark.parametrize('version', [None, 'unknown', '2.3.0', '2.3.1', '2.3.1-ent2'])
@pytest.mark.parametrize('maintenance', [False, True])
def test_version_mismatch_keeps_normal_state_rules(version, maintenance, monkeypatch):
    monkeypatch.setattr(
        'gpustack.extension.resolve_version_info', lambda: ('2.3.1-ent1', 'test')
    )
    worker = linux_nvidia_1_4090_24gx1()
    worker.worker_version = version
    worker.heartbeat_time = datetime.now(timezone.utc)
    worker.unreachable = False
    worker.maintenance = Maintenance(enabled=maintenance, message='planned')
    worker.state, worker.state_message = WorkerStateEnum.READY, None
    worker.compute_state()
    assert worker.state == (
        WorkerStateEnum.MAINTENANCE if maintenance else WorkerStateEnum.READY
    )
    assert worker.state_message == ('planned' if maintenance else None)


@pytest.mark.parametrize('version', [None, 'unknown', '2.3.0', '2.3.1', '2.3.1-ent2'])
@pytest.mark.parametrize('bound', [None, 11])
def test_managed_worker_requires_identity_regardless_of_version(version, bound):
    from gpustack.utils.model_instance_workers import (
        worker_supports_model_instance_workloads,
    )

    worker = linux_nvidia_1_4090_24gx1()
    worker.system_principal_id = bound
    worker.worker_version = version
    assert worker_supports_model_instance_workloads(worker) is bool(bound)


def test_managed_protocol_cohort_distinguishes_unassigned_pending_and_assigned_router():
    from gpustack.utils.model_instance_workers import (
        model_requires_managed_worker_binding,
        assigned_managed_workload_worker_ids,
    )

    pending = new_model_instance(1, 'engine', model_id=1)
    pending.worker_id = None
    pending.distributed_servers = DistributedServers(workloads=[])
    router = new_model_instance(2, 'router', model_id=1, worker_id=7)
    legacy = new_model_instance(3, 'legacy', model_id=2, worker_id=8)
    assert model_requires_managed_worker_binding([pending, router, legacy], 1)
    assert not model_requires_managed_worker_binding([pending, router, legacy], 2)
    assert assigned_managed_workload_worker_ids([pending, router, legacy]) == set()
    pending.worker_id = 9
    pending.distributed_servers.subordinate_workers = [
        ModelInstanceSubordinateWorker(worker_id=10)
    ]
    assert assigned_managed_workload_worker_ids([pending, router, legacy]) == {7, 9, 10}


@pytest.mark.parametrize('maintenance', [False, True])
def test_matching_worker_version_keeps_normal_state_rules(maintenance, monkeypatch):
    monkeypatch.setattr(
        'gpustack.extension.resolve_version_info', lambda: ('2.3.1', 'test')
    )
    worker = linux_nvidia_1_4090_24gx1()
    worker.worker_version = '2.3.1'
    worker.state, worker.state_message = WorkerStateEnum.READY, None
    worker.heartbeat_time = datetime.now(timezone.utc)
    worker.unreachable = False
    worker.maintenance = Maintenance(enabled=maintenance, message='planned')
    worker.compute_state()
    assert worker.state == (
        WorkerStateEnum.MAINTENANCE if maintenance else WorkerStateEnum.READY
    )


@pytest.mark.parametrize(
    'state', [state for state in WorkerStateEnum if state.is_provisioning]
)
def test_worker_provisioning_states_ignore_version(state, monkeypatch):
    monkeypatch.setattr(
        'gpustack.extension.resolve_version_info', lambda: ('2.3.1', 'test')
    )
    worker = linux_nvidia_1_4090_24gx1()
    worker.worker_version = None
    worker.state, worker.state_message = state, 'provisioning'
    worker.compute_state()
    assert worker.state == state
    assert worker.state_message == 'provisioning'


def test_assigned_legacy_stop_requires_the_complete_model_cohort():
    from uuid import uuid4
    from gpustack.schemas.models import ModelInstanceLegacyStop
    from gpustack.utils.model_instance_workers import (
        assigned_managed_workload_worker_ids,
        model_requires_managed_worker_binding,
    )

    engine = new_model_instance(1, 'engine', model_id=1, worker_id=7)
    engine.distributed_servers = DistributedServers(
        legacy_stop=ModelInstanceLegacyStop(
            token=uuid4(), restart_count=0, worker_ids=[7], worker_principal_ids={7: 11}
        )
    )
    router = new_model_instance(2, 'router', model_id=1, worker_id=8)
    unrelated = new_model_instance(3, 'legacy', model_id=2, worker_id=9)
    assert model_requires_managed_worker_binding([engine, router], 1)
    assert assigned_managed_workload_worker_ids([engine, router, unrelated]) == {7, 8}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'changed_identity',
    [None, 'ip', 'cluster_id', 'system_principal_id', 'token', 'proxy_address'],
)
async def test_worker_sync_ignores_late_identity_and_preserves_registered_version(
    managed_worker, changed_identity, monkeypatch
):
    monkeypatch.setattr(
        'gpustack.extension.resolve_version_info', lambda: ('2.3.1', 'test')
    )

    s = managed_worker
    probed = s.main
    probed.unreachable = True
    probed.state = WorkerStateEnum.UNREACHABLE
    stored = probed.model_copy(deep=True)
    stored.worker_version = '2.3.0'
    stored.state = WorkerStateEnum.NOT_READY
    stored.state_message = None
    if changed_identity is not None:
        value = getattr(stored, changed_identity)
        setattr(
            stored,
            changed_identity,
            (
                (value or 0) + 1
                if changed_identity in ('cluster_id', 'system_principal_id')
                else (
                    'http://new-registration'
                    if changed_identity == 'proxy_address'
                    else 'new-registration'
                )
            ),
        )

    async def probe(worker):
        worker.unreachable = False

    syncer = WorkerSyncer(lambda: MagicMock(), lambda: MagicMock())
    with (
        patch('gpustack.server.worker_syncer.async_session', return_value=s.cm),
        patch.object(Worker, 'all', AsyncMock(return_value=[probed])),
        patch.object(Worker, 'all_by_ids', AsyncMock(return_value=[stored])) as locked,
        patch.object(
            WorkerService,
            'get_by_id',
            AsyncMock(side_effect=AssertionError('cache is not authority')),
        ),
        patch.object(
            WorkerService,
            'update',
            AsyncMock(side_effect=AssertionError('must not commit per Worker')),
        ),
        patch.object(WorkerService, 'batch_update', AsyncMock()) as persist,
        patch.object(syncer, '_should_check_unreachable', return_value=True),
        patch.object(syncer, '_set_worker_unreachable', AsyncMock(side_effect=probe)),
    ):
        await syncer._sync_workers_states()
    locked.assert_awaited_once()
    if changed_identity is None:
        assert persist.await_args.args[0] == [stored]
        assert not stored.unreachable
        assert stored.state == WorkerStateEnum.READY
        assert stored.worker_version == '2.3.0'
    else:
        assert persist.await_args.args[0] == []
        assert stored.unreachable


@pytest.mark.asyncio
async def test_worker_sync_locks_and_changes_whole_batch_before_single_save(
    managed_worker,
):
    s = managed_worker
    probed = [s.main, s.sub]
    for worker in probed:
        worker.state = WorkerStateEnum.UNREACHABLE
        worker.unreachable = True
    current = [w.model_copy(deep=True) for w in probed]

    async def probe(worker):
        worker.unreachable = False

    async def save(service_workers, **_kwargs):
        assert service_workers == current
        assert all(
            not w.unreachable and w.state == WorkerStateEnum.READY for w in current
        )

    syncer = WorkerSyncer(lambda: MagicMock(), lambda: MagicMock())
    with (
        patch('gpustack.server.worker_syncer.async_session', return_value=s.cm),
        patch.object(Worker, 'all', AsyncMock(return_value=probed)),
        patch.object(Worker, 'all_by_ids', AsyncMock(return_value=current)) as locked,
        patch.object(
            WorkerService,
            'update',
            AsyncMock(side_effect=AssertionError('per-row save releases batch locks')),
        ),
        patch.object(
            WorkerService, 'batch_update', AsyncMock(side_effect=save)
        ) as saved,
        patch.object(syncer, '_should_check_unreachable', return_value=True),
        patch.object(syncer, '_set_worker_unreachable', AsyncMock(side_effect=probe)),
    ):
        await syncer._sync_workers_states()
    locked.assert_awaited_once()
    assert locked.await_args.kwargs['for_update']
    saved.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'current_state',
    [state for state in WorkerStateEnum if state.is_provisioning],
)
async def test_worker_sync_preserves_concurrent_provisioning_states(
    managed_worker, current_state
):
    s = managed_worker
    probed = [s.main, s.sub]
    for worker in probed:
        worker.state = WorkerStateEnum.UNREACHABLE
        worker.unreachable = True
    current = [worker.model_copy(deep=True) for worker in probed]
    current[0].state = current_state
    current[0].state_message = 'Provisioning controller owns this state'

    async def probe(worker):
        worker.unreachable = False

    syncer = WorkerSyncer(lambda: MagicMock(), lambda: MagicMock())
    with (
        patch('gpustack.server.worker_syncer.async_session', return_value=s.cm),
        patch.object(Worker, 'all', AsyncMock(return_value=probed)),
        patch.object(Worker, 'all_by_ids', AsyncMock(return_value=current)) as locked,
        patch.object(WorkerService, 'batch_update', AsyncMock()) as saved,
        patch.object(syncer, '_should_check_unreachable', return_value=True),
        patch.object(syncer, '_set_worker_unreachable', AsyncMock(side_effect=probe)),
    ):
        await syncer._sync_workers_states()
    assert locked.await_args.kwargs['for_update']
    assert current[0].state == current_state
    assert current[0].state_message == 'Provisioning controller owns this state'
    assert saved.await_args.args[0] == [current[1]]
    assert current[0].unreachable
    assert current[1].state == WorkerStateEnum.READY
    assert not current[1].unreachable


@pytest.mark.asyncio
@pytest.mark.parametrize('stopped', [False, True])
async def test_mixed_router_worker_deletion_requires_its_own_stop_proof(
    managed_worker, stopped
):
    from uuid import uuid4
    from gpustack.schemas.models import ModelInstanceLegacyStop

    s = managed_worker
    engine = s.instance
    engine.distributed_servers.subordinate_workers = []
    engine.distributed_servers.workloads = [engine.distributed_servers.workloads[0]]
    engine.distributed_servers.orchestration_mode = "managed"
    router = new_model_instance(
        2, 'router', model_id=engine.model_id, worker_id=s.sub.id
    )
    if stopped:
        router.distributed_servers = DistributedServers(
            legacy_stop=ModelInstanceLegacyStop(
                token=uuid4(),
                restart_count=0,
                worker_ids=[s.sub.id],
                worker_principal_ids={s.sub.id: 30},
                confirmed_worker_ids=[s.sub.id],
            )
        )
    with (
        patch.object(
            ModelInstance,
            'all_by_field',
            AsyncMock(return_value=[engine, router]),
        ),
        patch.object(Worker, 'delete', AsyncMock()) as deleted,
        patch('gpustack.server.services.delete_cache_by_key', AsyncMock()),
    ):
        if stopped:
            await WorkerService(s.session).delete(s.sub)
            deleted.assert_awaited_once()
        else:
            with pytest.raises(ConflictException):
                await WorkerService(s.session).delete(s.sub)
            deleted.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('batch', [False, True])
async def test_worker_cache_keys_invalidate_old_and_new_cluster_name(batch):
    from sqlalchemy.orm.attributes import set_committed_value
    from gpustack.schemas.workers import WorkerStatus

    worker = Worker(
        id=7,
        name='old',
        hostname='host',
        ip='10.0.0.1',
        cluster_id=1,
        status=WorkerStatus(),
    )
    set_committed_value(worker, 'name', 'old')
    set_committed_value(worker, 'cluster_id', 1)
    service = WorkerService(MagicMock())

    async def update(_session, source, **kwargs):
        for key, value in source.items():
            setattr(worker, key, value)

    with patch(
        'gpustack.server.services.delete_cache_by_key', AsyncMock()
    ) as invalidated:
        if batch:
            worker.name, worker.cluster_id = 'new', 2
            with patch.object(Worker, 'batch_update', AsyncMock(return_value=1)):
                await service.batch_update([worker])
        else:
            with patch.object(Worker, 'update', AsyncMock(side_effect=update)):
                await service.update(worker, {'name': 'new', 'cluster_id': 2})
    keys = {
        call.args[1:]
        for call in invalidated.await_args_list
        if call.args[0].__name__ == 'get_by_cluster_id_name'
    }
    assert keys == {(1, 'old'), (2, 'new')}


@pytest.mark.asyncio
@pytest.mark.parametrize('soft', [False, True])
async def test_worker_delete_locks_worker_before_instances_and_invalidates_after_delete(
    managed_worker,
    soft,
):
    s = managed_worker
    order = []

    async def lock_worker(session, worker_id, **kwargs):
        assert session is s.session and worker_id == s.main.id
        assert kwargs['for_update'] is True
        assert kwargs['options'][0].path[1].key == 'system_principal'
        order.append('worker')
        return s.main

    async def lock_instances(session, field, value, **kwargs):
        assert order == ['worker']
        assert (session, field, value) == (s.session, 'cluster_id', s.main.cluster_id)
        assert kwargs == {'for_update': True, 'refresh': True}
        order.append('instances')
        return []

    async def delete(*args, **kwargs):
        order.append('delete')

    async def invalidate(*args, **kwargs):
        assert 'delete' in order
        order.append('cache')

    with (
        patch.object(Worker, 'one_by_id', side_effect=lock_worker),
        patch.object(ModelInstance, 'all_by_field', side_effect=lock_instances),
        patch.object(Worker, 'delete', side_effect=delete),
        patch(
            'gpustack.server.services.delete_cache_by_key', side_effect=invalidate
        ) as invalidated,
    ):
        await WorkerService(s.session).delete(s.main, soft=soft)
    assert order == ['worker', 'instances', 'delete', 'cache', 'cache', 'cache']
    key_calls = [
        call
        for call in invalidated.await_args_list
        if call.args[0].__name__ == 'get_by_cluster_id_name'
    ]
    assert len(key_calls) == 1
    assert key_calls[0].args[1:] == (s.main.cluster_id, s.main.name)
    assert key_calls[0].kwargs == {'sync_coordinator': False}


@pytest.mark.asyncio
async def test_worker_state_after_bare_update_notifies_relatives(managed_worker):
    from gpustack.schemas.clusters import Cluster, WorkerPool

    s = managed_worker
    s.sub.worker_pool_id = 13
    model = new_model(s.instance.model_id, "affected", huggingface_repo_id="org/model")
    subscriber = Subscriber()
    await subscriber.enqueue(
        Event(type=EventType.UPDATED, data=s.sub, changes_unknown=True)
    )
    await subscriber.enqueue(
        Event(
            type=EventType.UPDATED,
            data=s.sub,
            changed_fields={
                "state": (WorkerStateEnum.NOT_READY, WorkerStateEnum.READY)
            },
        )
    )
    assert subscriber.queue.qsize() == 1
    with (
        patch("gpustack.server.controllers.async_session", return_value=s.cm),
        patch.object(
            WorkerPool, "one_by_id", AsyncMock(return_value=WorkerPool(id=13))
        ),
        patch.object(
            Cluster, "one_by_id", AsyncMock(return_value=Cluster(id=s.sub.cluster_id))
        ),
        patch.object(
            ModelInstance, "all_by_fields", AsyncMock(return_value=[s.instance])
        ),
        patch.object(Model, "all_by_fields", AsyncMock(return_value=[model])),
        patch("gpustack.server.controllers.event_bus.publish", AsyncMock()) as publish,
    ):
        await WorkerController(MagicMock())._notify_relatives(
            await subscriber.receive()
        )

    assert [(c.args[0], c.args[1].id) for c in publish.await_args_list] == [
        ("workerpool", 13),
        ("cluster", s.sub.cluster_id),
        ("model_reconcile", model.id),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize('field', ['ip', 'unreachable', 'proxy_address'])
@pytest.mark.parametrize('matched', [False, True])
async def test_worker_notifications_load_models_only_for_matched_instances(
    managed_worker, field, matched
):
    s = managed_worker
    instance = s.instance
    model = new_model(instance.model_id, 'affected', huggingface_repo_id='org/model')
    unrelated = new_model_instance(99, 'unrelated', 999, worker_id=99)
    duplicate = new_model_instance(2, 'same-model', model.id, worker_id=s.sub.id)
    instances = [unrelated] + ([instance, duplicate] if matched else [])
    with (
        patch('gpustack.server.controllers.async_session', return_value=s.cm),
        patch.object(
            ModelInstance, 'all_by_fields', AsyncMock(return_value=instances)
        ) as rows,
        patch.object(Model, 'all_by_fields', AsyncMock(return_value=[model])) as models,
        patch('gpustack.server.controllers.event_bus.publish', AsyncMock()) as publish,
        patch(
            'gpustack.server.controllers.notify_model_route_target', AsyncMock()
        ) as notify,
    ):
        await WorkerController(MagicMock())._notify_relatives(
            Event(
                type=EventType.UPDATED,
                data=s.sub,
                changed_fields={field: (None, 'changed')},
            )
        )
    assert not rows.await_args.kwargs.get('options')
    assert models.await_count == int(matched)
    if matched:
        condition = models.await_args.kwargs['extra_conditions'][0]
        assert list(condition.compile().params.values()) == [[model.id]]
    assert publish.await_count == int(matched)
    # Route updates flow through ModelController via MODEL_RECONCILE_TOPIC so
    # additive ai-proxy credentials and McpBridge upstreams reconcile first.
    assert notify.await_count == 0
    if matched:
        topic, event = publish.await_args.args
        assert topic == 'model_reconcile'
        assert event.data.id == model.id
        if field == 'proxy_address':
            assert 'worker_proxy_address' in event.changed_fields
        elif field == 'ip':
            assert 'worker_address' in event.changed_fields
        else:
            assert event.changed_fields == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("changes", [{"labels": ({}, {"zone": "a"})}, {}])
async def test_maintenance_path_refreshes_routes_after_coalesced_update(
    managed_worker, changes
):
    s = managed_worker
    s.main.state = WorkerStateEnum.MAINTENANCE
    s.main.proxy_mode = ModelInstanceProxyModeEnum.TUNNEL
    model = new_model(s.instance.model_id, "model", huggingface_repo_id="org/model")
    with (
        patch("gpustack.server.controllers.async_session", return_value=s.cm),
        patch.object(
            ModelInstance, "all_by_fields", AsyncMock(return_value=[s.instance])
        ),
        patch.object(Model, "all_by_fields", AsyncMock(return_value=[model])),
        patch("gpustack.server.controllers.event_bus.publish", AsyncMock()) as publish,
        patch(
            "gpustack.server.controllers.notify_model_route_target", AsyncMock()
        ) as notify,
    ):
        await WorkerController(MagicMock())._notify_relatives(
            Event(type=EventType.UPDATED, data=s.main, changed_fields=changes)
        )
    notify.assert_not_awaited()
    publish.assert_awaited_once()
    topic, event = publish.await_args.args
    assert topic == "model_reconcile"
    assert "worker_inference_path" in event.changed_fields


@pytest.mark.asyncio
async def test_worker_delete_failure_does_not_invalidate_name_caches(managed_worker):
    s = managed_worker
    with (
        patch.object(ModelInstance, 'all_by_field', AsyncMock(return_value=[])),
        patch.object(
            Worker, 'delete', AsyncMock(side_effect=RuntimeError('commit failed'))
        ),
        patch(
            'gpustack.server.services.delete_cache_by_key', AsyncMock()
        ) as invalidated,
    ):
        with pytest.raises(RuntimeError, match='commit failed'):
            await WorkerService(s.session).delete(s.main)
    invalidated.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('components', [False, True])
async def test_worker_ready_rechecks_tasks_that_reported_before_the_worker(
    managed_worker, components
):
    state = managed_worker
    state.instance.state = ModelInstanceStateEnum.UNREACHABLE
    if components:
        state.instance.distributed_servers.workloads = [
            ModelInstanceWorkload(
                name=f'engine-{worker.id}',
                worker_id=worker.id,
                state='running',
                component=dict(
                    kind='sglang_engine',
                    **(
                        dict(api_port=41000, dp_size=2, ready=True)
                        if worker.id == state.main.id
                        else {}
                    ),
                ),
            )
            for worker in (state.main, state.sub)
        ] + [
            ModelInstanceWorkload(
                name='smg',
                worker_id=state.main.id,
                state='running',
                component=dict(
                    kind='sglang_smg', api_port=41002, metrics_port=41003, ready=True
                ),
            )
        ]
        state.instance.distributed_servers.orchestration_mode = (
            "managed"
            if state.instance.distributed_servers.workloads is not None
            else "legacy"
        )
    state.sub.state = WorkerStateEnum.UNREACHABLE
    state.sub.unreachable = True

    async def apply(instance, source):
        for key, value in source.items():
            setattr(instance, key, value)

    with (
        patch('gpustack.server.controllers.async_session', return_value=state.cm),
        patch.object(
            Worker,
            'all_by_ids',
            AsyncMock(return_value=[state.main, state.sub]),
        ),
        patch.object(
            ModelInstance, 'all_by_field', AsyncMock(return_value=[state.instance])
        ),
        patch.object(ModelInstanceService, 'update', AsyncMock(side_effect=apply)),
    ):
        await ModelInstanceService(state.session).reconcile_managed_instance(
            state.instance.id, 3, allow_restart=False
        )
        assert state.instance.state == ModelInstanceStateEnum.UNREACHABLE
        state.sub.state, state.sub.unreachable = WorkerStateEnum.READY, False
        await WorkerController(MagicMock())._reconcile(
            Event(
                type=EventType.UPDATED,
                data=state.sub,
                changed_fields={
                    'state': (WorkerStateEnum.UNREACHABLE, WorkerStateEnum.READY)
                },
            )
        )
    assert state.instance.state == ModelInstanceStateEnum.RUNNING
    assert state.instance.restart_count == 3


@pytest.mark.asyncio
@pytest.mark.parametrize('worker_id', [1, 2, 3, 4])
async def test_hybrid_worker_loss_withdraws_four_node_group_without_confirming_stop(
    managed_worker, worker_id
):
    from gpustack.utils.model_instance_workers import model_instance_endpoints
    from tests.utils.model import new_hybrid_workload

    state = managed_worker
    instance = state.instance
    instance.worker_id = 1
    instance.worker_ip = '10.0.0.1'
    instance.distributed_servers.subordinate_workers = [
        ModelInstanceSubordinateWorker(
            worker_id=w, worker_ip=f'10.0.0.{w}', gpu_indexes=[0]
        )
        for w in (2, 3, 4)
    ]
    instance.distributed_servers.workloads = [
        ModelInstanceWorkload.model_validate(
            new_hybrid_workload(w, headless=w in (2, 4), state='running')
        )
        for w in (1, 2, 3, 4)
    ]
    instance.distributed_servers.orchestration_mode = "managed"
    for task in instance.distributed_servers.workloads:
        if task.component.api_port:
            task.component.dp_size, task.component.ready = 1, True
    assert len(model_instance_endpoints(instance)) == 2
    lost = SimpleNamespace(
        id=worker_id,
        cluster_id=instance.cluster_id,
        deleted_at=None,
        unreachable=True,
        state=WorkerStateEnum.UNREACHABLE,
    )
    other = [
        w.model_dump()
        for w in instance.distributed_servers.workloads
        if w.worker_id != worker_id
    ]
    with (
        patch.object(Worker, 'one_by_id', AsyncMock(return_value=lost)),
        patch.object(ModelInstance, 'one_by_id', AsyncMock(return_value=instance)),
        patch.object(ModelInstanceService, 'update', AsyncMock()) as update,
    ):
        await WorkerController(MagicMock())._mark_managed_instance_unreachable(
            state.session, instance, lost
        )
    patch_dict = update.await_args.args[1]
    updated = instance.model_copy(deep=True, update=patch_dict)
    assert updated.state == ModelInstanceStateEnum.UNREACHABLE
    assert updated.restart_count == 3
    assert model_instance_endpoints(updated) == []
    local = next(
        w for w in updated.distributed_servers.workloads if w.worker_id == worker_id
    )
    assert local.state == ModelInstanceWorkloadStateEnum.UNKNOWN
    assert local.component.ready is (False if local.component.api_port else None)
    assert [
        w.model_dump()
        for w in updated.distributed_servers.workloads
        if w.worker_id != worker_id
    ] == other
    assert updated.computed_resource_claim == instance.computed_resource_claim


def test_managed_worker_unavailable_ignores_the_servers_own_downtime(monkeypatch):
    """A stale heartbeat from before the server started is not a worker outage."""
    from gpustack.utils import observation

    worker = linux_nvidia_1_4090_24gx1()
    worker.state = WorkerStateEnum.READY
    worker.unreachable = False
    worker.heartbeat_time = datetime.now(timezone.utc) - timedelta(seconds=600)
    monkeypatch.setattr(
        observation,
        "_observation_started_at",
        datetime.now(timezone.utc) - timedelta(seconds=30),
    )

    assert WorkerController._managed_worker_unavailable(worker) is False

    monkeypatch.setattr(
        observation,
        "_observation_started_at",
        datetime.now(timezone.utc) - timedelta(seconds=600),
    )

    assert WorkerController._managed_worker_unavailable(worker) is True


@pytest.mark.asyncio
async def test_a_replica_coming_up_on_a_lost_worker_says_so_until_it_returns(
    cache_instances,
):
    """A starting replica keeps the state its Worker reported last, and its
    message tells why it does not move; the note goes when the Worker is back."""
    worker = linux_nvidia_1_4090_24gx1()
    starting = new_model_instance(
        1, "starting", 1, worker_id=worker.id, state=ModelInstanceStateEnum.STARTING
    )
    starting.state_message = ""

    async def reconcile(state, unreachable, changed_fields):
        worker.state, worker.unreachable = state, unreachable
        worker.heartbeat_time = datetime.now(timezone.utc)
        event = Event(
            type=EventType.UPDATED, data=worker, changed_fields=changed_fields
        )
        with (
            patch(
                "gpustack.server.controllers.async_session",
                return_value=mock_async_session(),
            ),
            patch(
                "gpustack.server.controllers.ModelInstance.all_by_field",
                AsyncMock(return_value=[starting]),
            ),
            patch(
                "gpustack.server.controllers.ModelInstanceService.update",
                new_callable=AsyncMock,
            ) as update,
        ):
            await WorkerController(MagicMock())._reconcile(event)
        return update

    lost = await reconcile(
        WorkerStateEnum.UNREACHABLE,
        True,
        {"state": (WorkerStateEnum.READY, WorkerStateEnum.UNREACHABLE)},
    )
    lost.assert_awaited_once()
    assert lost.await_args.args[1] == {
        "state_message": "Worker is unreachable from the server"
    }

    starting.state_message = "Worker is unreachable from the server"
    back = await reconcile(
        WorkerStateEnum.READY,
        False,
        {"state": (WorkerStateEnum.UNREACHABLE, WorkerStateEnum.READY)},
    )
    back.assert_awaited_once()
    assert back.await_args.args[1] == {"state_message": ""}


@pytest.mark.asyncio
@pytest.mark.parametrize("back", [True, False], ids=["reconnected", "still_lost"])
async def test_an_unreachable_event_handled_after_its_worker_returned_marks_nothing(
    legacy_worker, back
):
    """Worker events queue up behind a busy controller. The one saying the
    Worker was lost may be handled after it reconnected; the replicas it serves
    again must not be marked unreachable, or traffic to them stops."""
    state = legacy_worker
    lost = state.main.model_copy(deep=True)
    lost.unreachable = True
    lost.state = WorkerStateEnum.UNREACHABLE
    if not back:
        state.main.unreachable = True
        state.main.state = WorkerStateEnum.UNREACHABLE

    await WorkerController(MagicMock())._reconcile(
        Event(
            type=EventType.UPDATED,
            data=lost,
            changed_fields={
                "state": (WorkerStateEnum.READY, WorkerStateEnum.UNREACHABLE)
            },
        )
    )

    if back:
        state.update.assert_not_awaited()
    else:
        state.update.assert_awaited_once()
        assert (
            state.update.await_args.args[1]["state"]
            == ModelInstanceStateEnum.UNREACHABLE
        )


@pytest.mark.parametrize(
    "raw_status,expected",
    [
        (None, 0),
        ("null", 0),
        ("{bad json", 0),
        ('{"gpu_devices": [{"index": 0}, {"index": 1}]}', 2),
        ({"gpu_devices": [{"index": 0}]}, 1),
        (SimpleNamespace(gpu_devices=[object(), object(), object()]), 3),
    ],
)
def test_raw_gpu_device_count(raw_status, expected):
    from gpustack.server.controllers import _raw_gpu_device_count

    assert _raw_gpu_device_count(raw_status) == expected


@pytest.mark.asyncio
async def test_load_worker_pool_and_cluster_summary_counts():
    from gpustack.server.controllers import (
        _load_cluster_summary_counts,
        _load_worker_pool_counts,
    )

    pool_res = MagicMock()
    pool_res.all.return_value = [
        WorkerStateEnum.READY,
        WorkerStateEnum.NOT_READY,
        WorkerStateEnum.READY,
    ]
    pool_session = AsyncMock()
    pool_session.exec.return_value = pool_res
    assert await _load_worker_pool_counts(pool_session, 1) == (3, 2)

    worker_res = MagicMock()
    worker_res.all.return_value = [
        (WorkerStateEnum.READY, '{"gpu_devices": [{}, {}]}'),
        (WorkerStateEnum.DELETING, "null"),
    ]
    model_res = MagicMock()
    model_res.one.return_value = 4
    cluster_session = AsyncMock()
    cluster_session.exec.side_effect = [worker_res, model_res]
    assert await _load_cluster_summary_counts(cluster_session, 1) == (2, 1, 2, 4)


@pytest.mark.asyncio
async def test_cluster_controller_sync_cluster_state_skips_docker_and_counts_cloud():
    from gpustack.schemas.clusters import Cluster, ClusterProvider, ClusterStateEnum
    from gpustack.server.controllers import ClusterController

    controller = ClusterController.__new__(ClusterController)

    # Docker / Kubernetes clusters return immediately without opening a DB session.
    docker_cluster = Cluster(
        id=1, name="d", provider=ClusterProvider.Docker, state=ClusterStateEnum.READY
    )
    with patch("gpustack.server.controllers.async_session") as mock_session:
        await controller._sync_cluster_state(
            Event(type=EventType.UPDATED, data=docker_cluster)
        )
        mock_session.assert_not_called()

    # Cloud cluster with zero workers transitions to PENDING via COUNT(*).
    cloud_cluster = Cluster(
        id=2,
        name="c",
        provider=ClusterProvider.DigitalOcean,
        state=ClusterStateEnum.READY,
    )
    count_res = MagicMock()
    count_res.one.return_value = 0
    session = AsyncMock()
    session.exec.return_value = count_res
    cm = AsyncMock()
    cm.__aenter__.return_value = session
    cm.__aexit__.return_value = False
    update_mock = AsyncMock()

    with (
        patch("gpustack.server.controllers.async_session", return_value=cm),
        patch.object(Cluster, "one_by_id", AsyncMock(return_value=cloud_cluster)),
        patch.object(Cluster, "update", update_mock),
    ):
        await controller._sync_cluster_state(
            Event(type=EventType.UPDATED, data=cloud_cluster)
        )
    assert cloud_cluster.state == ClusterStateEnum.PENDING
    update_mock.assert_awaited_once_with(session=session, auto_commit=True)


@pytest.mark.asyncio
async def test_worker_controller_reconcile_skips_session_on_healthy_status_update():
    worker = linux_nvidia_1_4090_24gx1()
    worker.cluster_id = 1
    worker.state = WorkerStateEnum.READY
    worker.unreachable = False
    worker.heartbeat_time = datetime.now(timezone.utc)

    controller = WorkerController.__new__(WorkerController)
    event = Event(
        type=EventType.UPDATED,
        data=worker,
        changed_fields={"status": ([], [worker.status])},
    )
    with patch("gpustack.server.controllers.async_session") as mock_session:
        await controller._reconcile(event)
        mock_session.assert_not_called()


@pytest.mark.asyncio
async def test_worker_controller_debounces_parent_notifications_across_burst():
    """Rapid Worker state changes for the same cluster/pool coalesce into one
    parent summary refresh and event publish instead of scanning per worker."""
    from gpustack.schemas.clusters import Cluster, WorkerPool

    controller = WorkerController(MagicMock())
    controller._parent_notify_debounce_seconds = 0.02

    cm = AsyncMock()
    cm.__aenter__.return_value = AsyncMock()
    cm.__aexit__.return_value = False
    cluster_counts = AsyncMock(return_value=(10, 8, 80, 2))
    pool_counts = AsyncMock(return_value=(10, 8))
    publish = AsyncMock()

    with (
        patch("gpustack.server.controllers.async_session", return_value=cm),
        patch.object(WorkerPool, "one_by_id", AsyncMock(return_value=WorkerPool(id=5))),
        patch.object(Cluster, "one_by_id", AsyncMock(return_value=Cluster(id=1))),
        patch(
            "gpustack.server.controllers._load_worker_pool_counts",
            pool_counts,
        ),
        patch(
            "gpustack.server.controllers._load_cluster_summary_counts",
            cluster_counts,
        ),
        patch("gpustack.server.controllers.event_bus.publish", publish),
        patch.object(ModelInstance, "all_by_fields", AsyncMock(return_value=[])),
    ):
        for idx in range(10):
            w = linux_nvidia_1_4090_24gx1()
            w.id = idx + 1
            w.cluster_id = 1
            w.worker_pool_id = 5
            w.state = WorkerStateEnum.READY
            await controller._notify_relatives(
                Event(
                    type=EventType.UPDATED,
                    data=w,
                    changed_fields={
                        "state": ([WorkerStateEnum.NOT_READY], [WorkerStateEnum.READY])
                    },
                ),
                defer_parents=True,
            )
        task = controller._parent_notify_task
        assert task is not None
        await task

    assert cluster_counts.await_count == 1
    assert pool_counts.await_count == 1
    assert [(c.args[0], c.args[1].id) for c in publish.await_args_list] == [
        ("workerpool", 5),
        ("cluster", 1),
    ]


@pytest.mark.asyncio
async def test_cluster_controller_mcp_bridge_skips_updated_events():
    from gpustack.config.config import GatewayModeEnum
    from gpustack.schemas.clusters import Cluster
    from gpustack.server.controllers import ClusterController

    controller = ClusterController.__new__(ClusterController)
    controller._cfg = SimpleNamespace(
        gateway_mode=GatewayModeEnum.embedded, gateway_namespace="higress-system"
    )
    controller._higress_network_api = MagicMock()
    ensure = AsyncMock()
    cluster = Cluster(id=1, name="default")

    with patch("gpustack.server.controllers.mcp_handler.ensure_mcp_bridge", ensure):
        await controller._ensure_worker_mcp_bridge(
            Event(type=EventType.UPDATED, data=cluster)
        )
        ensure.assert_not_awaited()

        await controller._ensure_worker_mcp_bridge(
            Event(type=EventType.CREATED, data=cluster)
        )
        await controller._ensure_worker_mcp_bridge(
            Event(type=EventType.DELETED, data=cluster)
        )
        assert ensure.await_count == 2


@pytest.mark.asyncio
async def test_worker_controller_parent_notify_failure_isolates_siblings_and_retries():
    """A failure publishing one pool must not drop sibling pools/clusters in
    the same batch, and the failed pool is re-queued until it succeeds."""
    from gpustack.schemas.clusters import Cluster, WorkerPool

    controller = WorkerController(MagicMock())
    controller._parent_notify_debounce_seconds = 0.005

    cm = AsyncMock()
    cm.__aenter__.return_value = AsyncMock()
    cm.__aexit__.return_value = False

    pool1_attempts = 0
    published = []

    async def fake_pool_counts(_session, pool_id):
        nonlocal pool1_attempts
        if pool_id == 1:
            pool1_attempts += 1
            if pool1_attempts == 1:
                raise RuntimeError("transient db error")
        return (4, 4)

    async def fake_publish(topic, ev):
        published.append((topic, ev.id))

    with (
        patch("gpustack.server.controllers.async_session", return_value=cm),
        patch.object(
            WorkerPool,
            "one_by_id",
            AsyncMock(side_effect=lambda _s, pid: WorkerPool(id=pid)),
        ),
        patch.object(
            Cluster,
            "one_by_id",
            AsyncMock(side_effect=lambda _s, cid: Cluster(id=cid)),
        ),
        patch(
            "gpustack.server.controllers._load_worker_pool_counts",
            side_effect=fake_pool_counts,
        ),
        patch(
            "gpustack.server.controllers._load_cluster_summary_counts",
            AsyncMock(return_value=(10, 8, 80, 2)),
        ),
        patch(
            "gpustack.server.controllers.event_bus.publish", side_effect=fake_publish
        ),
    ):
        controller._schedule_parent_notify(1, 10)
        controller._schedule_parent_notify(2, None)
        controller._schedule_parent_notify(3, None)
        task = controller._parent_notify_task
        assert task is not None
        await task

    assert pool1_attempts == 2
    assert published == [
        ("workerpool", 2),
        ("workerpool", 3),
        ("cluster", 10),
        ("workerpool", 1),
    ]
    assert not controller._parent_notify_failures


@pytest.mark.asyncio
async def test_worker_controller_parent_notify_stops_after_max_retries():
    """A persistently failing parent notification retries up to the bounded
    limit and then exits cleanly instead of looping forever."""
    from gpustack.schemas.clusters import WorkerPool

    controller = WorkerController(MagicMock())
    controller._parent_notify_debounce_seconds = 0.005

    cm = AsyncMock()
    cm.__aenter__.return_value = AsyncMock()
    cm.__aexit__.return_value = False

    pool_counts = AsyncMock(side_effect=RuntimeError("persistent db error"))

    with (
        patch("gpustack.server.controllers.async_session", return_value=cm),
        patch.object(
            WorkerPool,
            "one_by_id",
            AsyncMock(side_effect=lambda _s, pid: WorkerPool(id=pid)),
        ),
        patch(
            "gpustack.server.controllers._load_worker_pool_counts",
            pool_counts,
        ),
    ):
        controller._schedule_parent_notify(9, None)
        task = controller._parent_notify_task
        assert task is not None
        await task

    assert pool_counts.await_count == controller._PARENT_NOTIFY_MAX_RETRIES + 1
    assert not controller._pending_pool_ids
    assert not controller._parent_notify_failures
