from types import SimpleNamespace
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock
import asyncio

import httpx
import pytest

from gpustack.api.exceptions import HTTPException, NotFoundException
from gpustack.schemas.models import (
    BackendEnum,
    DistributedServerCoordinateModeEnum,
    DistributedServers,
    ModelInstance,
    ModelInstanceLegacyStop,
    ModelInstancePublic,
    ModelInstanceStateEnum,
    ModelInstanceSubordinateWorker,
    Model,
    ModelPublic,
    PDRevisionStatus,
)
from gpustack.schemas.principals import PrincipalType
from gpustack.server.services import ModelInstanceService
from gpustack.schemas.workers import WorkerStateEnum
from gpustack.server.bus import Event, EventType
from gpustack.utils.model_instance_workers import model_instance_metrics_sources
from gpustack.worker import serve_manager
from gpustack_runtime.deployer import WorkloadStatusStateEnum
from tests.utils.engine_requests import engine_request
from tests.utils.model import (
    new_model,
    new_model_instance,
    new_model_instance_workload,
)


@pytest.fixture
def recovery(monkeypatch, config):
    model = new_model(
        1,
        "test-model",
        huggingface_repo_id="Qwen/Qwen2.5-0.5B-Instruct",
        backend=BackendEnum.VLLM,
        backend_version="0.8.0",
    )
    instance = new_model_instance(
        1,
        "distributed-instance",
        model.id,
        worker_id=1,
        state=ModelInstanceStateEnum.UNREACHABLE,
    )
    instance.source = model.source
    instance.huggingface_repo_id = model.huggingface_repo_id
    instance.worker_ip = "10.0.0.1"
    instance.created_at = instance.updated_at = datetime.now(timezone.utc)
    instance.port = 8000
    instance.state_message = "Distributed serving unreachable"
    instance.distributed_servers = DistributedServers(
        mode=DistributedServerCoordinateModeEnum.INITIALIZE_LATER,
        subordinate_workers=[
            ModelInstanceSubordinateWorker(
                worker_id=2,
                worker_name="worker-2",
                worker_ip="10.0.0.2",
                state=ModelInstanceStateEnum.UNREACHABLE,
                state_message="Worker is unreachable from the server",
            ),
        ],
    )
    state = SimpleNamespace(
        instance=ModelInstance.model_validate(instance),
        worker=SimpleNamespace(state=WorkerStateEnum.READY, unreachable=False),
        workload=SimpleNamespace(state=WorkloadStatusStateEnum.RUNNING),
        managers=[],
        clients=[],
    )

    def update_instance(*, id, model_update):
        assert id == state.instance.id
        state.instance = ModelInstance.model_validate(
            state.instance.model_dump() | model_update.model_dump()
        )
        return state.instance.model_copy(deep=True)

    for worker_id in (1, 2):
        client = MagicMock()
        # Each API read is a separate snapshot, not a shared mutable record.
        client.model_instances.list.side_effect = lambda **kwargs: SimpleNamespace(
            items=[ModelInstancePublic.model_validate(state.instance.model_dump())]
        )
        client.model_instances.get.side_effect = (
            lambda **kwargs: ModelInstancePublic.model_validate(
                state.instance.model_dump()
            )
        )
        client.model_instances.update.side_effect = update_instance
        client.models.get.return_value = model
        client.workers.get.side_effect = lambda *args, **kwargs: state.worker
        manager = serve_manager.ServeManager(
            lambda worker_id=worker_id: worker_id, lambda client=client: client, config
        )
        manager._inference_backend_manager = MagicMock()
        manager._inference_backend_manager.get_backend_by_name.return_value = (
            SimpleNamespace(health_check_path="/health", backend_family=None)
        )
        monkeypatch.setattr(manager, "_ensure_container_log_persistence", MagicMock())
        state.managers.append(manager)
        state.clients.append(client)

    state.get_workload = MagicMock(side_effect=lambda *args: state.workload)
    state.health = MagicMock(return_value=SimpleNamespace(status_code=200))
    monkeypatch.setattr(serve_manager, "get_workload", state.get_workload)
    monkeypatch.setattr('requests.Session.request', engine_request('GET', state.health))
    monkeypatch.setattr(
        serve_manager, "get_meta_from_running_instance", lambda *args, **kwargs: {}
    )
    return state


@pytest.mark.parametrize("versioned", [False, True])
def test_started_instance_reports_running_when_model_metadata_changes(
    recovery, monkeypatch, versioned
):
    from gpustack.schemas.models import DisaggregationSpec, PDModeEnum

    instance = recovery.instance
    instance.state = ModelInstanceStateEnum.STARTING
    instance.distributed_servers = None
    client = recovery.clients[0]
    original = client.models.get.return_value
    base = {
        **original.model_dump(),
        "created_at": instance.created_at,
        "updated_at": instance.updated_at,
        "meta": {"input_modalities": ["text"]},
        "disaggregation": (
            DisaggregationSpec(mode=PDModeEnum.VLLM_NIXL) if versioned else None
        ),
    }
    cached = ModelPublic.model_validate({**base, "pd_revision_status": None})
    fresh = ModelPublic.model_validate(
        {
            **base,
            "pd_revision_status": (
                PDRevisionStatus(saved_revision=1) if versioned else None
            ),
        }
    )
    client.models.get.side_effect = lambda id, use_cache=True: (
        cached if use_cache else fresh
    )
    observed = {"max_model_len": 32768}
    monkeypatch.setattr(serve_manager, "is_ready", lambda *args, **kwargs: True)
    monkeypatch.setattr(
        serve_manager,
        "get_meta_from_running_instance",
        lambda *args, **kwargs: observed,
    )

    recovery.managers[0].sync_model_instances_state()

    assert recovery.instance.state == ModelInstanceStateEnum.RUNNING
    client.models.update.assert_called_once()
    expected = observed if versioned else {"input_modalities": ["text"], **observed}
    assert client.models.update.call_args.kwargs["model_update"].meta == expected
    uncached_gets = [
        call
        for call in client.models.get.call_args_list
        if call.kwargs.get("use_cache") is False
    ]
    assert len(uncached_gets) == (1 if versioned else 0)


def test_cached_role_resolves_family_without_changing_current_recovery_round(
    recovery, monkeypatch
):
    from gpustack.schemas.models import RoleSpec

    instance = recovery.instance
    instance.role = 'decode'
    instance.backend = 'decode-nightly'
    instance.distributed_servers.group_recovery = True
    manager = recovery.managers[0]
    model = recovery.clients[0].models.get.return_value
    model.owner_principal_id = 21
    model.roles = [RoleSpec(name='decode', backend=instance.backend)]
    backend = manager._inference_backend_manager.get_backend_by_name
    stop = MagicMock()
    start = MagicMock()
    monkeypatch.setattr(manager, '_stop_model_instance', stop)
    monkeypatch.setattr(manager, '_start_model_instance', start)

    projected = manager._get_model(instance)
    snapshot = dict(projected.__dict__)
    backend.assert_not_called()
    for family in (BackendEnum.VLLM, BackendEnum.SGLANG, None):
        backend.return_value = SimpleNamespace(
            backend_name=instance.backend, backend_family=family
        )
        assert manager._get_model(instance) is projected
        assert manager._get_engine_family(instance, projected) == (
            family or instance.backend
        )
        assert projected.__dict__ == snapshot
        assert projected.backend == instance.backend
    backend.assert_called_with(instance.backend, 21)
    recovery.clients[0].models.get.assert_called_once_with(instance.model_id)
    assert manager._uses_group_recovery(instance)
    stop.assert_not_called()
    start.assert_not_called()


@pytest.mark.parametrize("index", [0, 9, 99, 100])
def test_existing_follower_lookup_and_delete_keep_runtime_identity(
    recovery, monkeypatch, index
):
    instance = recovery.instance
    suffix = f"-f{index}"
    instance.name = "m" * (63 - len(suffix) - 6) + "-abc12"
    instance.distributed_servers.subordinate_workers = [
        ModelInstanceSubordinateWorker(worker_id=i + 10) for i in range(index)
    ] + [ModelInstanceSubordinateWorker(worker_id=2)]
    follower = recovery.managers[1]
    old_workload_name = instance.name + suffix
    follower._start_or_restart_subordinate(instance)
    recovery.get_workload.assert_called_once_with(old_workload_name)

    delete = MagicMock()
    monkeypatch.setattr(serve_manager, "delete_workload", delete)
    monkeypatch.setattr(follower, "_stop_container_log_persistence", MagicMock())
    monkeypatch.setattr(follower, "_forget_stopped_model_instance", MagicMock())
    follower._stop_assigned_model_instance(
        instance, clear_restart_backoff=False, delete_logs=False
    )
    delete.assert_called_once_with(old_workload_name)


@pytest.mark.parametrize('failed_worker', [1, 2])
@pytest.mark.parametrize('starting', [False, True])
def test_legacy_group_failure_waits_for_real_stops_then_starts_one_round(
    recovery, monkeypatch, failed_worker, starting
):
    from gpustack.routes.model_instances import (
        _legacy_runtime_fields,
        _merge_legacy_stop_report,
    )
    from gpustack.schemas.workers import Worker
    from gpustack.server.bus import Event, EventType

    s = recovery
    s.instance.backend = BackendEnum.VLLM
    s.instance.distributed_servers.group_recovery = True
    s.instance.cluster_id = 1
    s.instance.state = (
        ModelInstanceStateEnum.STARTING if starting else ModelInstanceStateEnum.RUNNING
    )
    s.instance.state_message = ''
    s.instance.distributed_servers.subordinate_workers[0].state = (
        ModelInstanceStateEnum.RUNNING
    )
    model = s.clients[0].models.get.return_value
    model.restart_on_error = True
    monkeypatch.setattr(Model, 'one_by_id', AsyncMock(return_value=model))
    monkeypatch.setattr(
        ModelInstance, 'one_by_id', AsyncMock(side_effect=lambda *a, **k: s.instance)
    )
    workers = {
        id: SimpleNamespace(
            id=id,
            cluster_id=1,
            system_principal_id=id * 10,
            deleted_at=None,
            state='ready',
            unreachable=False,
        )
        for id in (1, 2)
    }
    monkeypatch.setattr(
        Worker,
        'one_by_id',
        AsyncMock(side_effect=lambda session, id, **kw: workers[id]),
    )
    session = AsyncMock()
    service = ModelInstanceService(session)

    async def persist(instance, source):
        for name, value in source.items():
            setattr(instance, name, value)

    service.update = AsyncMock(side_effect=persist)
    names = {id: s.instance.get_deployment_metadata(id).name for id in (1, 2)}
    runtime = {
        name: SimpleNamespace(name=name, state=WorkloadStatusStateEnum.RUNNING)
        for name in names.values()
    }
    runtime.pop(names[failed_worker])
    active = {'worker': failed_worker, 'blocked': 3 - failed_worker}
    deletions, creations = [], []

    def delete(name):
        deletions.append(name)
        if active['worker'] != active['blocked']:
            runtime.pop(name, None)

    monkeypatch.setattr(serve_manager, 'get_workload', lambda name: runtime.get(name))
    monkeypatch.setattr(serve_manager, 'delete_workload', delete)
    monkeypatch.setattr(
        serve_manager,
        'list_workloads',
        lambda: [
            item for name, item in runtime.items() if name == names[active['worker']]
        ],
    )
    monkeypatch.setattr(serve_manager.psutil, 'process_iter', lambda *a, **k: [])
    for id, (manager, client) in enumerate(zip(s.managers, s.clients), 1):
        ctx = SimpleNamespace(
            user=SimpleNamespace(
                kind=PrincipalType.SYSTEM, id=id * 10, worker=workers[id]
            )
        )

        def report(*, id, report, ctx=ctx):
            source = asyncio.run(
                _legacy_runtime_fields(
                    session, s.instance, ctx, report, ctx.user.worker
                )
            )
            asyncio.run(persist(s.instance, source))
            return s.instance.model_copy(deep=True)

        def confirm(*, id, report, ctx=ctx):
            s.instance.distributed_servers = _merge_legacy_stop_report(
                s.instance, ctx, report, workers[ctx.user.worker.id]
            )
            return s.instance.model_copy(deep=True)

        client.model_instances.report_workloads.side_effect = report
        client.model_instances.confirm_stop.side_effect = confirm
        manager._model_instance_by_instance_id[s.instance.id] = s.instance.model_copy(
            deep=True
        )
        monkeypatch.setattr(manager, '_stop_container_log_persistence', MagicMock())
        monkeypatch.setattr(manager, '_release_distributed_ports', MagicMock())

        def launch(mi, manager=manager, id=id):
            creations.append((id, mi.restart_count))
            runtime[names[id]] = SimpleNamespace(
                name=names[id], state=WorkloadStatusStateEnum.RUNNING
            )
            manager._report_model_instance(
                mi,
                state=(
                    ModelInstanceStateEnum.STARTING
                    if id == 1
                    else ModelInstanceStateEnum.RUNNING
                ),
                state_message='',
            )

        monkeypatch.setattr(manager, '_launch_model_instance', launch)

    s.managers[failed_worker - 1].sync_model_instances_state()
    asyncio.run(service.reconcile_managed_instance(s.instance.id, 0))
    assert s.instance.state == ModelInstanceStateEnum.ERROR
    old = s.instance.model_copy(deep=True)
    for id, manager in enumerate(s.managers, 1):
        active['worker'] = id
        manager._stop_model_instance(old)
    asyncio.run(service.reconcile_managed_instance(s.instance.id, 0))
    assert s.instance.restart_count == 0
    assert not creations
    active['worker'] = active['blocked']
    active['blocked'] = None
    s.managers[active['worker'] - 1]._stop_model_instance(old)
    assert not runtime
    asyncio.run(service.reconcile_managed_instance(s.instance.id, 0))
    assert s.instance.restart_count == 1
    assert s.instance.state == ModelInstanceStateEnum.SCHEDULED
    for manager in s.managers:
        manager._stop_model_instance(old)
    before = list(deletions)
    for id, manager in enumerate(s.managers, 1):
        active['worker'] = id
        manager._dispatch_model_instance_event(
            Event(type=EventType.UPDATED, data=s.instance.model_copy(deep=True))
        )
    assert creations == [(1, 1), (2, 1)]
    assert deletions == before
    active['worker'] = 1
    s.managers[0].sync_model_instances_state()
    assert s.instance.state == ModelInstanceStateEnum.RUNNING
    assert s.instance.restart_count == 1


@pytest.mark.parametrize(
    "subordinate_state",
    [
        ModelInstanceStateEnum.PENDING,
        ModelInstanceStateEnum.SCHEDULED,
        ModelInstanceStateEnum.DOWNLOADING,
        ModelInstanceStateEnum.INITIALIZING,
    ],
)
def test_unlaunched_follower_absence_is_not_reported_as_a_failure(
    recovery, monkeypatch, subordinate_state
):
    """A follower waiting for its turn has no workload by design.

    INITIALIZE_LATER launches followers one at a time behind the main worker,
    so while the instance is already STARTING the followers further down the
    list have not been launched and own no container yet. INITIALIZING is one of
    those pre-launch states: the start path has recorded no pid for it yet.
    Its absence is neither reported as a failure nor left unlaunched.
    """
    instance = recovery.instance
    instance.state = ModelInstanceStateEnum.STARTING
    member = instance.distributed_servers.subordinate_workers[0]
    member.state = subordinate_state
    assert member.pid is None
    recovery.workload = None
    follower = recovery.managers[1]
    start = MagicMock()
    monkeypatch.setattr(follower, "_start_model_instance", start)

    follower.sync_model_instances_state()

    recovery.clients[1].model_instances.update.assert_not_called()
    start.assert_called_once()


def test_launched_follower_with_missing_workload_still_fails(recovery):
    """Once a launch is recorded, a missing workload is a real failure.

    The pid is that record: the start path writes it as the process is spawned,
    so a member that has one is past the window where absence is expected.
    """
    instance = recovery.instance
    instance.state = ModelInstanceStateEnum.STARTING
    member = instance.distributed_servers.subordinate_workers[0]
    member.state = ModelInstanceStateEnum.INITIALIZING
    member.pid = 4242
    recovery.workload = None

    recovery.managers[1].sync_model_instances_state()

    recovery.clients[1].model_instances.update.assert_called_once()
    member = recovery.instance.distributed_servers.subordinate_workers[0]
    assert member.state == ModelInstanceStateEnum.ERROR
    assert member.state_message.startswith(serve_manager._WORKLOAD_FAILED_MESSAGE)


@pytest.mark.parametrize(
    "member_state",
    [
        ModelInstanceStateEnum.ERROR,
        ModelInstanceStateEnum.RUNNING,
        ModelInstanceStateEnum.UNREACHABLE,
    ],
)
def test_absent_follower_in_a_post_launch_state_is_still_a_failure(
    recovery, member_state
):
    """Only a pre-launch state explains a missing workload.

    A member that already ran, or already failed, is not excused by a missing
    pid: the workload really is gone and the reconciler reports it.
    """
    instance = recovery.instance
    instance.state = ModelInstanceStateEnum.STARTING
    member = instance.distributed_servers.subordinate_workers[0]
    member.state = member_state
    member.pid = None
    recovery.workload = None

    recovery.managers[1].sync_model_instances_state()

    recovery.clients[1].model_instances.update.assert_called_once()
    assert (
        recovery.instance.distributed_servers.subordinate_workers[0].state
        == ModelInstanceStateEnum.ERROR
    )


def test_running_instance_does_not_excuse_an_unlaunched_follower(recovery):
    """A RUNNING instance has every member RUNNING.

    A member that never launched under it is an inconsistency, and skipping it
    would leave the row PENDING forever with nothing reporting the problem.
    """
    instance = recovery.instance
    instance.state = ModelInstanceStateEnum.RUNNING
    instance.distributed_servers.subordinate_workers[0].state = (
        ModelInstanceStateEnum.INITIALIZING
    )
    recovery.workload = None

    recovery.managers[1].sync_model_instances_state()

    recovery.clients[1].model_instances.update.assert_called_once()
    assert (
        recovery.instance.distributed_servers.subordinate_workers[0].state
        == ModelInstanceStateEnum.ERROR
    )


def test_absent_follower_reports_the_absence_instead_of_the_instance(recovery):
    """A follower that lost its container names itself, not the whole group.

    Writing the shared instance row hides which node owns the problem, and it is
    that row which then drives every other member to ERROR.
    """
    instance = recovery.instance
    instance.state = ModelInstanceStateEnum.STARTING
    member = instance.distributed_servers.subordinate_workers[0]
    member.state = ModelInstanceStateEnum.INITIALIZING
    member.pid = 4242
    recovery.workload = None

    recovery.managers[1].sync_model_instances_state()

    update = recovery.clients[1].model_instances.update.call_args.kwargs['model_update']
    assert update.state == ModelInstanceStateEnum.STARTING
    member = update.distributed_servers.subordinate_workers[0]
    assert member.state == ModelInstanceStateEnum.ERROR
    assert member.state_message


@pytest.mark.parametrize(
    "subordinate_state",
    [
        ModelInstanceStateEnum.PENDING,
        ModelInstanceStateEnum.SCHEDULED,
        ModelInstanceStateEnum.DOWNLOADING,
        ModelInstanceStateEnum.INITIALIZING,
    ],
)
def test_created_replay_starts_a_member_with_no_recorded_launch(
    recovery, monkeypatch, subordinate_state
):
    """A replay adopts a member that has never recorded a launch.

    The member is launched, not reported as failed, in every pre-launch state,
    including under the group recovery policy that turns a recovery into an
    ERROR report.
    """
    instance = recovery.instance
    instance.state = ModelInstanceStateEnum.STARTING
    # Group recovery applies to a built-in engine only, and it is that policy
    # which turns a recovery into a member ERROR report.
    instance.backend = BackendEnum.VLLM
    instance.distributed_servers.group_recovery = True
    member = instance.distributed_servers.subordinate_workers[0]
    member.state = subordinate_state
    member.pid = None
    recovery.workload = None
    follower = recovery.managers[1]
    start = MagicMock()
    monkeypatch.setattr(follower, "_start_model_instance", start)

    follower._dispatch_model_instance_event(
        Event(type=EventType.CREATED, data=instance)
    )

    start.assert_called_once()
    assert (
        recovery.instance.distributed_servers.subordinate_workers[0].state
        == subordinate_state
    )


def test_created_replay_waits_for_the_member_ahead_of_it(recovery, monkeypatch):
    """Followers launch in list order, so a replay keeps that order too."""
    instance = recovery.instance
    instance.state = ModelInstanceStateEnum.STARTING
    ahead = ModelInstanceSubordinateWorker(
        worker_id=3,
        worker_name="worker-3",
        worker_ip="10.0.0.3",
        state=ModelInstanceStateEnum.INITIALIZING,
    )
    instance.distributed_servers.subordinate_workers.insert(0, ahead)
    instance.distributed_servers.subordinate_workers[1].state = (
        ModelInstanceStateEnum.PENDING
    )
    recovery.workload = None
    follower = recovery.managers[1]
    start = MagicMock()
    monkeypatch.setattr(follower, "_start_model_instance", start)

    follower._dispatch_model_instance_event(
        Event(type=EventType.CREATED, data=instance)
    )

    start.assert_not_called()


def test_created_replay_leaves_a_launched_follower_alone(recovery, monkeypatch):
    """The replay only adopts a member that has not recorded a launch."""
    instance = recovery.instance
    instance.state = ModelInstanceStateEnum.STARTING
    member = instance.distributed_servers.subordinate_workers[0]
    member.state = ModelInstanceStateEnum.INITIALIZING
    member.pid = 4242
    recovery.workload = None
    follower = recovery.managers[1]
    start = MagicMock()
    monkeypatch.setattr(follower, "_start_model_instance", start)

    follower._dispatch_model_instance_event(
        Event(type=EventType.CREATED, data=instance)
    )

    start.assert_not_called()


def test_created_replay_leaves_a_failed_instance_to_the_error_path(
    recovery, monkeypatch
):
    """A replay must not start a follower whose instance has already failed."""
    instance = recovery.instance
    instance.state = ModelInstanceStateEnum.ERROR
    instance.distributed_servers.subordinate_workers[0].state = (
        ModelInstanceStateEnum.PENDING
    )
    recovery.workload = None
    follower = recovery.managers[1]
    start = MagicMock()
    monkeypatch.setattr(follower, "_start_model_instance", start)

    follower._dispatch_model_instance_event(
        Event(type=EventType.CREATED, data=instance)
    )

    start.assert_not_called()
    assert instance.id in follower._error_model_instances


def test_sync_starts_an_unlaunched_follower_whose_turn_has_come(recovery, monkeypatch):
    """The reconciler cannot rely on a replay to launch the member.

    A member can miss the UPDATED event announcing its turn while the stream
    stays up, so an unlaunched member whose predecessors are done is started
    here instead of being skipped for as long as the instance lives.

    The group-recovery launch gate sits below ``_start_model_instance``, so the
    start path is left intact here: stubbing it would let a gate that rejects a
    state ``_awaits_first_launch`` accepts keep the member unlaunched.
    """
    instance = recovery.instance
    instance.state = ModelInstanceStateEnum.STARTING
    instance.backend = BackendEnum.VLLM
    instance.distributed_servers.group_recovery = True
    instance.distributed_servers.subordinate_workers[0].state = (
        ModelInstanceStateEnum.INITIALIZING
    )
    recovery.workload = None
    follower = recovery.managers[1]
    launch = MagicMock()
    monkeypatch.setattr(follower, "_launch_model_instance", launch)

    follower.sync_model_instances_state()

    launch.assert_called_once()


def test_sync_keeps_waiting_while_a_member_ahead_is_not_ready(recovery, monkeypatch):
    """A member is not launched ahead of the member before it."""
    instance = recovery.instance
    instance.state = ModelInstanceStateEnum.STARTING
    ahead = ModelInstanceSubordinateWorker(
        worker_id=3,
        worker_name="worker-3",
        worker_ip="10.0.0.3",
        state=ModelInstanceStateEnum.INITIALIZING,
    )
    instance.distributed_servers.subordinate_workers.insert(0, ahead)
    instance.distributed_servers.subordinate_workers[1].state = (
        ModelInstanceStateEnum.PENDING
    )
    recovery.workload = None
    follower = recovery.managers[1]
    start = MagicMock()
    monkeypatch.setattr(follower, "_start_model_instance", start)

    follower.sync_model_instances_state()

    start.assert_not_called()
    recovery.clients[1].model_instances.update.assert_not_called()


@pytest.mark.parametrize(
    "mode",
    [
        DistributedServerCoordinateModeEnum.INITIALIZE_LATER,
        DistributedServerCoordinateModeEnum.RUN_FIRST,
    ],
)
def test_recovered_subordinate_unblocks_main_health_check(recovery, mode):
    recovery.instance.distributed_servers.mode = mode
    main, subordinate = recovery.managers
    main.sync_model_instances_state()
    recovery.health.assert_not_called()
    assert recovery.instance.state == ModelInstanceStateEnum.UNREACHABLE

    subordinate.sync_model_instances_state()
    sw = recovery.instance.distributed_servers.subordinate_workers[0]
    assert sw.state == ModelInstanceStateEnum.RUNNING
    assert sw.state_message == ""
    assert recovery.instance.state == ModelInstanceStateEnum.UNREACHABLE
    recovery.health.assert_not_called()

    main.sync_model_instances_state()
    recovery.health.assert_called_once()
    assert recovery.instance.state == ModelInstanceStateEnum.RUNNING
    assert recovery.instance.state_message == ""

    if mode == DistributedServerCoordinateModeEnum.INITIALIZE_LATER:
        recovery.clients[1].workers.get.assert_called_once_with(2, use_cache=False)
    for client in recovery.clients:
        client.reset_mock()
    subordinate.sync_model_instances_state()
    main.sync_model_instances_state()
    for client in recovery.clients:
        client.model_instances.update.assert_not_called()
        client.workers.get.assert_not_called()


@pytest.mark.parametrize("change", ["restart", "reassign"])
def test_legacy_readiness_conflict_reobserves_assignment_without_blocking_peers(
    recovery, monkeypatch, change
):
    manager = recovery.managers[0]
    client = recovery.clients[0].model_instances
    old = recovery.instance.model_copy(deep=True)
    old.distributed_servers = None
    old.worker_id = 1
    old.restart_count = 0
    second = old.model_copy(deep=True, update={"id": 9, "name": "peer"})
    rows = {old.id: old, second.id: second}
    stale = old.model_copy(deep=True)
    changed_on_server = False
    events = []
    manager._model_instance_by_instance_id[old.id] = old
    stop = MagicMock()
    monkeypatch.setattr(manager, "_stop_model_instance", stop)

    def listing(params=None, use_cache=True):
        if not use_cache:
            events.append("refresh")
        return SimpleNamespace(
            items=[
                item.model_copy(deep=True)
                for item in ([stale, rows[second.id]] if use_cache else rows.values())
            ]
        )

    def get(id, use_cache=True):
        if id == old.id and not use_cache:
            events.append("refresh")
        row = stale if id == old.id and use_cache else rows[id]
        return row.model_copy(deep=True)

    def ready(backend, mi, *args, **kwargs):
        events.append(("probe", mi.id, mi.restart_count, mi.port))
        return True

    def update(id, model_update):
        nonlocal changed_on_server
        events.append(("put", id, model_update.restart_count, model_update.port))
        if id == old.id and not changed_on_server:
            changed_on_server = True
            rows[id] = old.model_copy(
                deep=True,
                update={
                    "worker_id": 2 if change == "reassign" else 1,
                    "restart_count": 1,
                    "port": 8001,
                },
            )
        if (model_update.restart_count, model_update.worker_id) != (
            rows[id].restart_count,
            rows[id].worker_id,
        ):
            raise HTTPException(
                409, "Conflict", "Readiness report does not match the active assignment"
            )
        rows[id].state = model_update.state
        return rows[id]

    client.list.side_effect = listing
    client.get.side_effect = get
    client.update.side_effect = update
    monkeypatch.setattr(serve_manager, "is_ready", ready)
    manager.sync_model_instances_state()
    assert events == [
        ("probe", old.id, 0, 8000),
        ("put", old.id, 0, 8000),
        ("probe", second.id, 0, 8000),
        ("put", second.id, 0, 8000),
    ]
    events.clear()
    manager.sync_model_instances_state()
    assert events[0] == "refresh"
    if change == "reassign":
        stop.assert_called_once_with(old, delete_logs=True)
    else:
        stop.assert_not_called()
    requests = [event for event in events if event != "refresh"]
    assert requests == (
        []
        if change == "reassign"
        else [("probe", old.id, 1, 8001), ("put", old.id, 1, 8001)]
    )


@pytest.mark.parametrize("follower", [False, True])
def test_legacy_readiness_cannot_cross_a_reassignment_during_probe(
    recovery, monkeypatch, follower
):
    old = recovery.instance.model_copy(deep=True)
    if not follower:
        old.distributed_servers = None
    old.restart_count = 0
    current = old.model_copy(
        deep=True,
        update={
            "restart_count": 1,
            "port": 8001,
            "state": ModelInstanceStateEnum.RUNNING,
        },
    )
    worker_index = int(follower)
    client = recovery.clients[worker_index].model_instances
    client.list.side_effect = lambda **kwargs: SimpleNamespace(items=[old])
    client.get.side_effect = lambda **kwargs: current
    probes = []

    def ready(backend, mi, *args, **kwargs):
        probes.append((mi.id, mi.restart_count, mi.port))
        return True

    monkeypatch.setattr(serve_manager, "is_ready", ready)
    recovery.managers[worker_index].sync_model_instances_state()

    if follower:
        recovery.get_workload.assert_called_once_with(old.name + "-f0")
        recovery.clients[worker_index].workers.get.assert_called_once_with(
            2, use_cache=False
        )
    else:
        assert probes == [(old.id, 0, 8000)]
    client.update.assert_not_called()


@pytest.mark.parametrize("status", [409, 503])
def test_only_readiness_conflicts_force_refresh_and_failed_refresh_is_retried(
    recovery, status
):
    manager = recovery.managers[0]
    client = recovery.clients[0].model_instances
    mi = recovery.instance
    mi.distributed_servers = None
    error = HTTPException(
        status, "Conflict" if status == 409 else "Unavailable", "rejected"
    )
    client.update.side_effect = error
    with pytest.raises(HTTPException) as raised:
        manager._report_model_instance(mi, state=ModelInstanceStateEnum.RUNNING)
    assert raised.value is error

    reads = []

    def listing(params=None, use_cache=True):
        reads.append(use_cache)
        if not use_cache and reads.count(False) == 1:
            raise httpx.ReadTimeout("server unavailable")
        return SimpleNamespace(items=[])

    client.list.side_effect = listing
    if status == 409:
        with pytest.raises(httpx.ReadTimeout):
            manager.sync_model_instances_state()
    manager.sync_model_instances_state()
    manager.sync_model_instances_state()
    assert reads == (
        [True, False, True, False, True] if status == 409 else [True, True]
    )


@pytest.mark.parametrize("initially_ready", [True, False])
def test_recovery_shares_worker_read_only_within_one_sync(recovery, initially_ready):
    client = recovery.clients[1]
    instances = {}
    client.model_instances.list.side_effect = lambda **kwargs: SimpleNamespace(
        items=[instance.model_copy(deep=True) for instance in instances.values()]
    )
    client.model_instances.get.side_effect = lambda id: instances[id].model_copy(
        deep=True
    )

    def update_instance(*, id, model_update):
        instances[id] = ModelInstance.model_validate(
            instances[id].model_dump() | model_update.model_dump()
        )
        return instances[id].model_copy(deep=True)

    client.model_instances.update.side_effect = update_instance
    for ready in (initially_ready, not initially_ready):
        instances = {
            id: recovery.instance.model_copy(
                deep=True, update={"id": id, "name": f"distributed-instance-{id}"}
            )
            for id in (1, 2)
        }
        # Replace the API snapshot so a previous pass cannot observe the change.
        recovery.worker = SimpleNamespace(
            state=WorkerStateEnum.READY if ready else WorkerStateEnum.NOT_READY,
            unreachable=False,
        )
        client.reset_mock()

        recovery.managers[1].sync_model_instances_state()

        client.workers.get.assert_called_once_with(2, use_cache=False)
        assert client.model_instances.update.call_count == (2 if ready else 0)
        expected = (
            ModelInstanceStateEnum.RUNNING
            if ready
            else ModelInstanceStateEnum.UNREACHABLE
        )
        for instance in instances.values():
            assert instance.distributed_servers.subordinate_workers[0].state == expected
            assert instance.state == ModelInstanceStateEnum.UNREACHABLE
        recovery.health.assert_not_called()


@pytest.mark.parametrize(
    "subordinate_state",
    [
        ModelInstanceStateEnum.UNREACHABLE,
        ModelInstanceStateEnum.PENDING,
        ModelInstanceStateEnum.ERROR,
    ],
)
@pytest.mark.parametrize(
    "worker_state, unreachable",
    [
        (WorkerStateEnum.UNREACHABLE, True),
        (WorkerStateEnum.NOT_READY, False),
        (WorkerStateEnum.READY, True),
    ],
)
def test_subordinate_waits_for_server_confirmed_recovery(
    recovery, worker_state, unreachable, subordinate_state
):
    sw = recovery.instance.distributed_servers.subordinate_workers[0]
    sw.state = subordinate_state
    sw.state_message = "Inference server exited or unhealthy."
    recovery.worker.state = worker_state
    recovery.worker.unreachable = unreachable
    recovery.managers[1].sync_model_instances_state()
    recovery.clients[1].model_instances.update.assert_not_called()

    recovery.worker.state = WorkerStateEnum.READY
    recovery.worker.unreachable = False
    recovery.managers[1].sync_model_instances_state()
    assert (
        recovery.instance.distributed_servers.subordinate_workers[0].state
        == ModelInstanceStateEnum.RUNNING
    )


@pytest.mark.parametrize("unreachable", [False, True])
def test_maintenance_follower_can_report_local_runtime_recovery(recovery, unreachable):
    recovery.worker.state = WorkerStateEnum.MAINTENANCE
    recovery.worker.unreachable = unreachable
    member = recovery.instance.distributed_servers.subordinate_workers[0]
    member.state = ModelInstanceStateEnum.UNREACHABLE
    recovery.managers[1].sync_model_instances_state()
    assert recovery.instance.distributed_servers.subordinate_workers[0].state == (
        ModelInstanceStateEnum.RUNNING
    )
    assert recovery.instance.state == ModelInstanceStateEnum.UNREACHABLE


@pytest.mark.parametrize(
    "subordinate_state, message",
    [
        (ModelInstanceStateEnum.RUNNING, ""),
        (ModelInstanceStateEnum.ERROR, "Failed to run vLLM: invalid configuration"),
        (ModelInstanceStateEnum.ERROR, "Inference health check failed."),
    ],
)
def test_initialize_later_recovery_preserves_running_and_explicit_errors(
    recovery, subordinate_state, message
):
    sw = recovery.instance.distributed_servers.subordinate_workers[0]
    sw.state = subordinate_state
    sw.state_message = message
    recovery.managers[1].sync_model_instances_state()
    assert recovery.instance.distributed_servers.subordinate_workers[0] == sw
    recovery.clients[1].model_instances.update.assert_not_called()
    recovery.clients[1].workers.get.assert_not_called()


@pytest.mark.parametrize("role", [None, "prefill", "decode"])
@pytest.mark.parametrize("restart_on_error", [False, True])
@pytest.mark.parametrize(
    "subordinate_state",
    [
        ModelInstanceStateEnum.PENDING,
        ModelInstanceStateEnum.SCHEDULED,
        ModelInstanceStateEnum.INITIALIZING,
        ModelInstanceStateEnum.DOWNLOADING,
        ModelInstanceStateEnum.STARTING,
        ModelInstanceStateEnum.ERROR,
    ],
)
def test_running_follower_converges_without_restarting(
    recovery, monkeypatch, role, restart_on_error, subordinate_state
):
    instance = recovery.instance
    instance.role = role
    instance.state = ModelInstanceStateEnum.STARTING
    instance.restart_count = 0
    sw = instance.distributed_servers.subordinate_workers[0]
    sw.state = subordinate_state
    sw.state_message = "Inference server exited or unhealthy."
    if subordinate_state == ModelInstanceStateEnum.ERROR:
        instance.state = ModelInstanceStateEnum.ERROR
        instance.state_message = (
            "Distributed serving error in subordinate worker 10.0.0.2: "
            "Inference server exited or unhealthy.."
        )
    for client in recovery.clients:
        client.models.get.return_value.restart_on_error = restart_on_error
    main, follower = recovery.managers
    for manager in (main, follower):
        monkeypatch.setattr(manager, "_start_model_instance", MagicMock())
        monkeypatch.setattr(manager, "_stop_model_instance", MagicMock())
        if instance.state == ModelInstanceStateEnum.ERROR:
            manager._error_model_instances[instance.id] = instance.model_copy(deep=True)

    follower.sync_model_instances_state()
    recovery.get_workload.assert_called_with(instance.name + "-f0")
    assert recovery.instance.distributed_servers.subordinate_workers[0].state == (
        ModelInstanceStateEnum.RUNNING
    )
    recovery.health.assert_not_called()
    main.sync_model_instances_state()
    recovery.health.assert_called_once()
    assert recovery.instance.state == ModelInstanceStateEnum.RUNNING
    assert recovery.instance.state_message == ""
    assert recovery.instance.restart_count == 0
    for manager in (main, follower):
        manager._start_model_instance.assert_not_called()
        manager._stop_model_instance.assert_not_called()
        assert instance.id not in manager._error_model_instances


@pytest.mark.parametrize("status", [503, None])
def test_distributed_error_recovery_still_requires_main_health(recovery, status):
    instance = recovery.instance
    instance.state = ModelInstanceStateEnum.ERROR
    instance.state_message = "Distributed serving error in subordinate worker 10.0.0.2"
    if status is None:
        recovery.health.side_effect = httpx.ConnectError("engine is starting")
    else:
        recovery.health.return_value.status_code = status
    recovery.managers[1].sync_model_instances_state()
    recovery.managers[0].sync_model_instances_state()
    recovery.health.assert_called_once()
    assert recovery.instance.state == ModelInstanceStateEnum.ERROR


@pytest.mark.parametrize(
    "message, reason, exit_code, diagnosis",
    [
        ("CrashLoopBackOff", "Error", 1, ""),
        ("OOMKilled", "OOMKilled", 137, "CUDA out of memory"),
        ("", "OOMKilled", 137, ""),
        ("ImagePullBackOff", "", None, ""),
        ("", "", None, ""),
    ],
)
def test_subordinate_recovers_after_diagnosed_workload_failure(
    recovery, monkeypatch, message, reason, exit_code, diagnosis
):
    main, follower = recovery.managers
    recovery.workload = SimpleNamespace(
        state=WorkloadStatusStateEnum.FAILED,
        state_message=message,
        exits=[SimpleNamespace(name="default", reason=reason, exit_code=exit_code)],
    )
    failure_message = serve_manager._describe_workload_failure(recovery.workload)
    if diagnosis:
        failure_message += f"\n{diagnosis}"
    monkeypatch.setattr(
        follower, "_append_log_diagnosis", lambda *args: failure_message
    )

    follower.sync_model_instances_state()
    sw = recovery.instance.distributed_servers.subordinate_workers[0]
    assert sw.state == ModelInstanceStateEnum.ERROR
    assert failure_message in sw.state_message

    # The main workload survives while the follower's failure is propagated.
    recovery.workload = SimpleNamespace(state=WorkloadStatusStateEnum.RUNNING)
    main.sync_model_instances_state()
    assert recovery.instance.state == ModelInstanceStateEnum.ERROR
    recovery.health.assert_not_called()

    follower.sync_model_instances_state()
    sw = recovery.instance.distributed_servers.subordinate_workers[0]
    assert sw.state == ModelInstanceStateEnum.RUNNING
    assert sw.state_message == ""
    main.sync_model_instances_state()
    recovery.health.assert_called_once()
    assert recovery.instance.state == ModelInstanceStateEnum.RUNNING
    assert recovery.instance.state_message == ""


@pytest.mark.parametrize(
    "subordinate_state",
    [
        ModelInstanceStateEnum.UNREACHABLE,
        ModelInstanceStateEnum.PENDING,
        ModelInstanceStateEnum.ERROR,
    ],
)
@pytest.mark.parametrize(
    "workload_state, expected",
    [
        (WorkloadStatusStateEnum.PENDING, ModelInstanceStateEnum.UNREACHABLE),
        (WorkloadStatusStateEnum.INITIALIZING, ModelInstanceStateEnum.UNREACHABLE),
        (WorkloadStatusStateEnum.UNHEALTHY, ModelInstanceStateEnum.ERROR),
        (WorkloadStatusStateEnum.FAILED, ModelInstanceStateEnum.ERROR),
        (None, ModelInstanceStateEnum.ERROR),
    ],
)
def test_subordinate_does_not_recover_without_running_workload(
    recovery, workload_state, expected, subordinate_state
):
    sw = recovery.instance.distributed_servers.subordinate_workers[0]
    sw.state = subordinate_state
    sw.state_message = "Inference server exited or unhealthy."
    recovery.workload = (
        SimpleNamespace(state=workload_state, state_message="", exits=[])
        if workload_state is not None
        else None
    )
    recovery.managers[1].sync_model_instances_state()
    if expected == ModelInstanceStateEnum.UNREACHABLE:
        expected = subordinate_state
    assert (
        recovery.instance.distributed_servers.subordinate_workers[0].state == expected
    )
    recovery.clients[1].workers.get.assert_not_called()


def test_recovered_subordinate_does_not_bypass_main_health_check(recovery):
    recovery.health.return_value.status_code = 503
    recovery.managers[1].sync_model_instances_state()
    assert (
        recovery.instance.distributed_servers.subordinate_workers[0].state
        == ModelInstanceStateEnum.RUNNING
    )
    recovery.managers[0].sync_model_instances_state()
    recovery.health.assert_called_once()
    assert recovery.instance.state == ModelInstanceStateEnum.UNREACHABLE


@pytest.mark.parametrize(
    "peer_state",
    [
        ModelInstanceStateEnum.UNREACHABLE,
        ModelInstanceStateEnum.ERROR,
    ],
)
def test_recovery_does_not_override_another_subordinate(recovery, peer_state):
    peer = ModelInstanceSubordinateWorker(
        worker_id=3,
        worker_name="worker-3",
        worker_ip="10.0.0.3",
        state=peer_state,
        state_message="peer unavailable",
    )
    recovery.instance.distributed_servers.subordinate_workers.insert(0, peer)
    recovery.managers[1].sync_model_instances_state()
    subordinates = recovery.instance.distributed_servers.subordinate_workers
    assert subordinates[0] == peer
    assert subordinates[1].state == ModelInstanceStateEnum.RUNNING
    recovery.managers[0].sync_model_instances_state()
    assert recovery.instance.state == peer_state
    recovery.health.assert_not_called()


def test_recovery_does_not_clear_main_error(recovery):
    recovery.instance.state = ModelInstanceStateEnum.ERROR
    recovery.instance.state_message = "Inference health check failed."
    recovery.managers[1].sync_model_instances_state()
    recovery.managers[0].sync_model_instances_state()
    assert recovery.instance.state == ModelInstanceStateEnum.ERROR
    assert recovery.instance.state_message == "Inference health check failed."
    recovery.health.assert_not_called()


@pytest.mark.parametrize("recovery_source", ["event", "sync", "restart"])
def test_recovery_watch_events_do_not_restart_healthy_follower(
    recovery, recovery_source
):
    main, follower = recovery.managers
    recovery.clients[1].models.get.return_value.restart_on_error = True
    recovery.instance.state = ModelInstanceStateEnum.ERROR
    recovery.instance.state_message = (
        "Distributed serving error in subordinate worker 10.0.0.2"
    )
    follower.sync_model_instances_state()
    follower._dispatch_model_instance_event(
        Event(type=EventType.UPDATED, data=recovery.instance.model_copy(deep=True))
    )
    queued_error = follower._error_model_instances[recovery.instance.id]

    main.sync_model_instances_state()
    assert recovery.instance.state == ModelInstanceStateEnum.RUNNING
    recovery.clients[1].reset_mock()
    if recovery_source == "event":
        follower._dispatch_model_instance_event(
            Event(type=EventType.UPDATED, data=recovery.instance.model_copy(deep=True))
        )
    elif recovery_source == "sync":
        follower.sync_model_instances_state()
    if recovery_source != "restart":
        assert recovery.instance.id not in follower._error_model_instances

    # The restart loop may already have copied the error queue before recovery.
    follower._restart_error_model_instance(queued_error)

    assert recovery.instance.state == ModelInstanceStateEnum.RUNNING
    recovery.clients[1].model_instances.update.assert_not_called()
    recovery.clients[1].model_instances.get.assert_called_with(
        id=recovery.instance.id, use_cache=False
    )
    assert recovery.instance.id not in follower._error_model_instances


@pytest.mark.parametrize("worker_index", [0, 1])
@pytest.mark.parametrize("deleted", [False, True])
def test_restart_requires_successful_live_instance_read(
    recovery, worker_index, deleted
):
    manager = recovery.managers[worker_index]
    client = recovery.clients[worker_index]
    recovery.instance.state = ModelInstanceStateEnum.ERROR
    client.models.get.return_value.restart_on_error = True
    queued_error = recovery.instance.model_copy(deep=True)
    manager._error_model_instances[queued_error.id] = queued_error
    client.model_instances.get.side_effect = (
        NotFoundException() if deleted else httpx.ConnectError("API unavailable")
    )

    if deleted:
        manager._restart_error_model_instance(queued_error)
        assert queued_error.id not in manager._error_model_instances
    else:
        with pytest.raises(httpx.ConnectError, match="API unavailable"):
            manager._restart_error_model_instance(queued_error)
        assert queued_error.id in manager._error_model_instances
    client.model_instances.update.assert_not_called()
    assert queued_error.id not in manager._restart_backoff_counts


@pytest.mark.parametrize("membership", ["absent", "unknown", "empty", "other-worker"])
def test_removed_follower_discards_queued_recovery(recovery, membership):
    follower = recovery.managers[1]
    client = recovery.clients[1]
    recovery.instance.state = ModelInstanceStateEnum.ERROR
    recovery.instance.group_id = "1-old"
    queued = recovery.instance.model_copy(deep=True)
    follower._error_model_instances[queued.id] = queued
    client.models.get.return_value.restart_on_error = True
    if membership == "absent":
        recovery.instance.distributed_servers = None
    elif membership == "unknown":
        recovery.instance.distributed_servers.subordinate_workers = None
    elif membership == "empty":
        recovery.instance.distributed_servers.subordinate_workers = []
    else:
        recovery.instance.distributed_servers.subordinate_workers[0].worker_id = 3

    follower._restart_error_model_instance(queued)

    assert queued.id not in follower._error_model_instances
    assert queued.id not in follower._pending_model_instance_errors
    assert queued.id not in follower._restart_backoff_counts
    client.models.get.assert_not_called()
    client.model_instances.update.assert_not_called()


@pytest.mark.parametrize("worker_index", [0, 1])
def test_restart_uses_live_error_and_restart_count(recovery, worker_index):
    manager = recovery.managers[worker_index]
    client = recovery.clients[worker_index]
    client.models.get.return_value.restart_on_error = True
    recovery.instance.state = ModelInstanceStateEnum.ERROR
    recovery.instance.restart_count = 1
    queued_error = recovery.instance.model_copy(deep=True)
    manager._error_model_instances[queued_error.id] = queued_error
    recovery.instance.restart_count = 3
    if worker_index == 1:
        recovery.instance.state = ModelInstanceStateEnum.STARTING
        recovery.instance.distributed_servers.subordinate_workers[0].state = (
            ModelInstanceStateEnum.ERROR
        )

    manager._restart_error_model_instance(queued_error)

    assert recovery.instance.state == ModelInstanceStateEnum.SCHEDULED
    assert recovery.instance.restart_count == 4
    assert queued_error.id not in manager._error_model_instances


@pytest.mark.parametrize("worker_index", [0, 1])
def test_restart_rechecks_backoff_against_live_instance(recovery, worker_index):
    manager = recovery.managers[worker_index]
    client = recovery.clients[worker_index]
    recovery.instance.state = ModelInstanceStateEnum.ERROR
    queued_error = recovery.instance.model_copy(deep=True)
    queued_error.last_restart_time = datetime.now(timezone.utc) - timedelta(minutes=6)
    manager._error_model_instances[queued_error.id] = queued_error
    manager._restart_backoff_counts[queued_error.id] = 6
    recovery.instance.last_restart_time = datetime.now(timezone.utc)

    manager._restart_error_model_instance(queued_error)

    client.model_instances.get.assert_called_once_with(
        id=queued_error.id, use_cache=False
    )
    client.models.get.assert_not_called()
    client.model_instances.update.assert_not_called()
    assert manager._restart_backoff_counts[queued_error.id] == 6
    assert queued_error.id in manager._error_model_instances


@pytest.mark.parametrize("worker_index", [0, 1])
@pytest.mark.parametrize("role", ["prefill", "decode"])
def test_pd_blocked_recovery_preserves_error_without_status_write(
    recovery, worker_index, role
):
    manager = recovery.managers[worker_index]
    client = recovery.clients[worker_index]
    recovery.instance.state = ModelInstanceStateEnum.ERROR
    recovery.instance.role = role
    recovery.instance.group_id = "1-old"
    local = (
        recovery.instance
        if worker_index == 0
        else recovery.instance.distributed_servers.subordinate_workers[0]
    )
    local.state = ModelInstanceStateEnum.ERROR
    local.state_message = "Inference server exited or unhealthy. Exit code 137."
    client.models.get.return_value.stale = True
    client.models.get.return_value.restart_on_error = True
    queued = recovery.instance.model_copy(deep=True)
    manager._error_model_instances[queued.id] = queued
    original = recovery.instance.model_dump()

    manager._restart_error_model_instance(queued)

    assert recovery.instance.model_dump() == original
    assert queued.id not in manager._error_model_instances
    assert queued.id not in manager._restart_backoff_counts
    client.model_instances.get.assert_called_once_with(id=queued.id, use_cache=False)
    client.model_instances.update.assert_not_called()


@pytest.mark.parametrize("worker_index", [0, 1])
def test_pd_recovery_polling_uses_watch_cache(recovery, worker_index):
    manager = recovery.managers[worker_index]
    client = recovery.clients[worker_index]
    recovery.instance.group_id = "1-old"
    client.models.get.return_value.stale = True
    client.models.get.return_value.restart_on_error = True

    assert not manager._auto_restart_enabled(recovery.instance)

    client.models.get.assert_called_with(recovery.instance.model_id, use_cache=True)
    client.model_instances.get.assert_not_called()
    client.model_instances.update.assert_not_called()


@pytest.mark.parametrize("deleted", [False, True])
def test_recovery_requires_successful_worker_read(recovery, deleted):
    client = recovery.clients[1]
    original = recovery.instance.model_dump()
    client.workers.get.side_effect = (
        NotFoundException() if deleted else httpx.ConnectError("API unavailable")
    )
    recovery.managers[1].sync_model_instances_state()
    assert recovery.instance.model_dump() == original
    client.model_instances.update.assert_not_called()
    client.workers.get.side_effect = lambda *args, **kwargs: recovery.worker
    recovery.managers[1].sync_model_instances_state()
    assert (
        recovery.instance.distributed_servers.subordinate_workers[0].state
        == ModelInstanceStateEnum.RUNNING
    )


@pytest.mark.parametrize(
    "subordinate_state",
    [
        ModelInstanceStateEnum.UNREACHABLE,
        ModelInstanceStateEnum.PENDING,
        ModelInstanceStateEnum.ERROR,
    ],
)
def test_failed_recovery_write_does_not_mutate_watch_cache(recovery, subordinate_state):
    client = recovery.clients[1]
    sw = recovery.instance.distributed_servers.subordinate_workers[0]
    sw.state = subordinate_state
    sw.state_message = "Inference server exited or unhealthy."
    cached = recovery.instance.model_copy(deep=True)
    client.model_instances.list.side_effect = lambda **kwargs: SimpleNamespace(
        items=[cached]
    )
    persist_update = client.model_instances.update.side_effect
    client.model_instances.update.side_effect = httpx.ConnectError("API unavailable")
    recovery.managers[1].sync_model_instances_state()
    assert cached.distributed_servers.subordinate_workers[0].state == subordinate_state
    assert (
        recovery.instance.distributed_servers.subordinate_workers[0].state
        == subordinate_state
    )

    client.model_instances.update.side_effect = persist_update
    recovery.managers[1].sync_model_instances_state()
    assert (
        recovery.instance.distributed_servers.subordinate_workers[0].state
        == ModelInstanceStateEnum.RUNNING
    )


@pytest.fixture
def legacy_external_recovery(recovery, monkeypatch):
    """An externally restarted workload using legacy instance reconciliation."""
    recovery.instance.distributed_servers = None
    recovery.instance.state = ModelInstanceStateEnum.ERROR
    recovery.instance.state_message = (
        "Inference workload stopped serving. (exit code 0)"
    )
    recovery.clients[0].models.get.return_value.restart_on_error = False
    manager = recovery.managers[0]
    monkeypatch.setattr(manager, "_start_model_instance", MagicMock())
    monkeypatch.setattr(manager, "_stop_model_instance", MagicMock())
    yield recovery
    manager._start_model_instance.assert_not_called()
    manager._stop_model_instance.assert_not_called()


@pytest.mark.parametrize("registered", [False, True], ids=["empty", "registered"])
def test_managed_workload_error_bypasses_legacy_recovery(
    recovery, monkeypatch, registered
):
    state = recovery
    state.instance.state = ModelInstanceStateEnum.ERROR
    state.instance.state_message = "Inference workload stopped serving. (exit code 0)"
    state.instance.distributed_servers = DistributedServers(
        workloads=[new_model_instance_workload(state="running")] if registered else []
    )
    state.clients[0].models.get.return_value.restart_on_error = False
    before = state.instance.model_copy(deep=True)
    manager = state.managers[0]
    managed_sync = MagicMock()
    monkeypatch.setattr(manager, "_sync_managed_model_instance", managed_sync)

    manager.sync_model_instances_state()

    managed_sync.assert_called_once_with(
        ModelInstancePublic.model_validate(before.model_dump())
    )
    state.get_workload.assert_not_called()
    state.health.assert_not_called()
    state.clients[0].model_instances.update.assert_not_called()
    assert state.instance == before


def test_legacy_stop_barrier_takes_priority_over_error_recovery(recovery, monkeypatch):
    state = recovery
    state.instance.state = ModelInstanceStateEnum.ERROR
    state.instance.state_message = "Inference workload stopped serving. (exit code 0)"
    state.instance.draining_since = datetime.now(timezone.utc)
    state.instance.distributed_servers = DistributedServers(
        legacy_stop=ModelInstanceLegacyStop(
            token="11111111-1111-1111-1111-111111111111",
            restart_count=state.instance.restart_count or 0,
            worker_ids=[1],
            worker_principal_ids={1: None},
        )
    )
    before = state.instance.model_copy(deep=True)
    manager = state.managers[0]
    stop = MagicMock()
    monkeypatch.setattr(manager, "_stop_model_instance", stop)

    manager.sync_model_instances_state()

    stop.assert_called_once_with(
        ModelInstancePublic.model_validate(before.model_dump())
    )
    state.get_workload.assert_not_called()
    state.health.assert_not_called()
    state.clients[0].model_instances.update.assert_not_called()
    assert state.instance == before


@pytest.mark.parametrize("backend", list(BackendEnum) + ["community-engine"])
@pytest.mark.parametrize("restart_on_error", [False, True])
def test_legacy_external_start_uses_backend_readiness(
    legacy_external_recovery, backend, restart_on_error
):
    state = legacy_external_recovery
    manager = state.managers[0]
    model = state.clients[0].models.get.return_value
    model.backend = backend
    manager._inference_backend_manager.get_backend_by_name.return_value.backend_name = (
        backend
    )
    model.restart_on_error = restart_on_error
    queued = state.instance.model_copy(deep=True)
    manager._error_model_instances[queued.id] = queued
    manager._restart_backoff_counts[queued.id] = 2

    manager.sync_model_instances_state()

    assert state.instance.state == ModelInstanceStateEnum.RUNNING
    assert state.instance.state_message == ""
    assert state.instance.restart_count == queued.restart_count
    assert queued.id not in manager._error_model_instances
    assert queued.id not in manager._restart_backoff_counts
    state.health.assert_called_once()

    # A queued restart must observe that recovery has already completed.
    state.clients[0].model_instances.update.reset_mock()
    manager._restart_error_model_instance(queued)
    state.clients[0].model_instances.update.assert_not_called()


@pytest.mark.parametrize("status", [503, None])
def test_external_start_waits_for_readiness(legacy_external_recovery, status):
    state = legacy_external_recovery
    if status is None:
        state.health.side_effect = httpx.ConnectError("not ready")
    else:
        state.health.return_value.status_code = status
    state.managers[0].sync_model_instances_state()
    state.health.assert_called_once()
    assert state.instance.state == ModelInstanceStateEnum.ERROR
    state.clients[0].model_instances.update.assert_not_called()

    state.health.side_effect = None
    state.health.return_value.status_code = 200
    state.managers[0].sync_model_instances_state()
    assert state.instance.state == ModelInstanceStateEnum.RUNNING


@pytest.mark.parametrize(
    "message",
    [
        "Inference health check failed.",
        "Invalid configuration",
        "Inference server exited or unhealthy.",
        "Inference server exited or unhealthy. ImagePullBackOff",
        "OOMKilled",
        "",
        None,
    ],
)
def test_external_start_preserves_unclassified_errors(
    legacy_external_recovery, message
):
    state = legacy_external_recovery
    state.instance.state_message = message
    state.managers[0].sync_model_instances_state()
    state.health.assert_not_called()
    state.clients[0].model_instances.update.assert_not_called()


@pytest.mark.parametrize("status", list(WorkloadStatusStateEnum) + [None])
def test_external_recovery_requires_running_workload(legacy_external_recovery, status):
    state = legacy_external_recovery
    state.workload = SimpleNamespace(state=status) if status else None
    state.managers[0].sync_model_instances_state()
    assert (state.instance.state == ModelInstanceStateEnum.RUNNING) == (
        status == WorkloadStatusStateEnum.RUNNING
    )
    if status != WorkloadStatusStateEnum.RUNNING:
        state.health.assert_not_called()
        state.clients[0].model_instances.update.assert_not_called()


def test_external_recovery_retries_after_failed_write(
    legacy_external_recovery, monkeypatch
):
    state = legacy_external_recovery
    manager = state.managers[0]
    client = state.clients[0]
    client.models.get.return_value.restart_on_error = True
    state.instance.last_restart_time = datetime.now(timezone.utc)
    queued = state.instance.model_copy(deep=True)
    manager._error_model_instances[queued.id] = queued
    manager._restart_backoff_counts[queued.id] = 6
    observe_running = MagicMock(wraps=manager._restart_tracker.observe_running)
    monkeypatch.setattr(manager._restart_tracker, "observe_running", observe_running)
    persist = client.model_instances.update.side_effect
    client.model_instances.update.side_effect = httpx.ConnectError("write unavailable")

    manager.sync_model_instances_state()
    client.model_instances.update.assert_called_once()
    assert manager._restart_backoff_counts[queued.id] == 6
    assert manager._error_model_instances[queued.id] is queued
    observe_running.assert_not_called()

    client.model_instances.update.side_effect = persist
    manager._restart_error_model_instance(queued)
    assert state.instance.state == ModelInstanceStateEnum.ERROR
    client.model_instances.update.assert_called_once()

    manager.sync_model_instances_state()
    assert state.instance.state == ModelInstanceStateEnum.RUNNING
    assert queued.id not in manager._error_model_instances
    assert queued.id not in manager._restart_backoff_counts
    observe_running.assert_called_once_with(queued.id)


def test_custom_recovery_without_probe_matches_initial_readiness(
    legacy_external_recovery,
):
    state = legacy_external_recovery
    state.clients[0].models.get.return_value.backend = BackendEnum.CUSTOM
    state.managers[0]._inference_backend_manager.get_backend_by_name.return_value = None
    state.managers[0].sync_model_instances_state()
    assert state.instance.state == ModelInstanceStateEnum.RUNNING
    state.health.assert_not_called()


@pytest.mark.parametrize(
    "status, message, reason, exit_code, diagnosis, expected_message",
    [
        pytest.param(
            WorkloadStatusStateEnum.INACTIVE,
            "",
            "",
            0,
            "",
            "Inference workload stopped serving. (exit code 0)",
            id="clean-exit",
        ),
        pytest.param(
            WorkloadStatusStateEnum.UNHEALTHY,
            "",
            "",
            None,
            "",
            "Inference workload stopped serving.",
            id="unhealthy-without-exit",
        ),
        pytest.param(
            WorkloadStatusStateEnum.FAILED,
            "",
            "OOMKilled",
            137,
            "",
            "Inference workload stopped serving. OOMKilled (exit code 137)",
            id="exit-reason",
        ),
        pytest.param(
            WorkloadStatusStateEnum.FAILED,
            "Inference server exited or unhealthy. Engine stopped",
            "",
            1,
            "",
            "Inference workload stopped serving. Engine stopped (exit code 1)",
            id="existing-prefix",
        ),
        pytest.param(
            WorkloadStatusStateEnum.FAILED,
            "CrashLoopBackOff",
            "Error",
            1,
            "\nCUDA out of memory",
            "Inference workload stopped serving. CrashLoopBackOff (exit code 1)"
            "\nCUDA out of memory",
            id="runtime-message-with-log-diagnosis",
        ),
    ],
)
def test_external_stop_start_round_trip(
    legacy_external_recovery,
    monkeypatch,
    status,
    message,
    reason,
    exit_code,
    diagnosis,
    expected_message,
):
    state = legacy_external_recovery
    manager = state.managers[0]
    state.instance.state = ModelInstanceStateEnum.RUNNING
    state.instance.state_message = ""
    state.instance.ports = [8000]
    monkeypatch.setattr(
        manager, "_append_log_diagnosis", lambda mi, message: message + diagnosis
    )
    state.workload = SimpleNamespace(
        state=status,
        state_message=message,
        exits=(
            [
                SimpleNamespace(
                    name="default",
                    exit_code=exit_code,
                    reason=reason,
                    started_at="2026-01-01T00:00:01Z",
                )
            ]
            if exit_code is not None
            else []
        ),
    )

    manager.sync_model_instances_state()
    assert state.instance.state == ModelInstanceStateEnum.ERROR
    assert state.instance.state_message == expected_message
    state.health.assert_not_called()
    assert not model_instance_metrics_sources(state.instance)

    state.workload = SimpleNamespace(state=WorkloadStatusStateEnum.RUNNING)
    state.health.return_value.status_code = 503
    manager.sync_model_instances_state()
    assert state.instance.state == ModelInstanceStateEnum.ERROR
    assert state.instance.state_message == expected_message
    state.health.assert_called_once()
    assert not model_instance_metrics_sources(state.instance)

    state.health.return_value.status_code = 200
    manager.sync_model_instances_state()
    assert state.instance.state == ModelInstanceStateEnum.RUNNING
    assert state.instance.state_message == ""
    assert state.health.call_count == 2
    assert [
        (source.kind, source.metrics_port)
        for source in model_instance_metrics_sources(state.instance)
    ] == [("legacy", 8000)]


@pytest.mark.parametrize(
    "status, message, exit_, expected_message",
    [
        (None, "", None, "Inference server exited or unhealthy."),
        ("Failed", "", None, "Inference server exited or unhealthy."),
        (
            "Failed",
            "ImagePullBackOff",
            SimpleNamespace(
                name="default", reason="ImagePullBackOff", exit_code=None, started_at=""
            ),
            "ImagePullBackOff",
        ),
        (
            "Failed",
            "Allocate failed due to no enough sliced units",
            None,
            "Allocate failed due to no enough sliced units",
        ),
        (
            "Inactive",
            "",
            SimpleNamespace(
                name="sidecar",
                reason="",
                exit_code=0,
                started_at="2026-01-01T00:00:01Z",
            ),
            "Inference server exited or unhealthy. (exit code 0)",
        ),
        pytest.param(
            "Failed",
            "",
            SimpleNamespace(
                name="default",
                reason="StartError",
                exit_code=128,
                started_at="1970-01-01T00:00:00.000000Z",
            ),
            "StartError (exit code 128)",
            id="containerd-start-error",
        ),
        pytest.param(
            "Unhealthy",
            "OCI runtime create failed",
            SimpleNamespace(
                name="default", reason="Error", exit_code=128, started_at=""
            ),
            "OCI runtime create failed (exit code 128)",
            id="docker-start-failed-with-restart-policy",
        ),
        pytest.param(
            "Failed",
            "ImagePullBackOff: Back-off pulling image; manifest unknown",
            SimpleNamespace(
                name="default",
                reason="OOMKilled",
                exit_code=137,
                started_at="2026-01-01T00:00:01Z",
            ),
            "ImagePullBackOff: Back-off pulling image; manifest unknown (exit code 137)",
            id="image-pull-with-previous-exit",
        ),
    ],
)
def test_external_start_requires_evidence_of_inference_failure(
    legacy_external_recovery, status, message, exit_, expected_message
):
    state = legacy_external_recovery
    manager = state.managers[0]
    state.instance.state = ModelInstanceStateEnum.STARTING
    state.instance.state_message = ""
    exits = [exit_] if exit_ else []
    state.workload = (
        SimpleNamespace(state=status, state_message=message, exits=exits)
        if status
        else None
    )
    manager.sync_model_instances_state()
    assert state.instance.state == ModelInstanceStateEnum.ERROR
    assert state.instance.state_message == expected_message

    state.clients[0].model_instances.update.reset_mock()
    state.workload = SimpleNamespace(state=WorkloadStatusStateEnum.RUNNING)
    manager.sync_model_instances_state()
    state.health.assert_not_called()
    state.clients[0].model_instances.update.assert_not_called()
    assert state.instance.state == ModelInstanceStateEnum.ERROR
    assert state.instance.state_message == expected_message


def test_role_recovery_uses_effective_probe(legacy_external_recovery):
    from gpustack.schemas.models import RoleSpec

    state = legacy_external_recovery
    model = state.clients[0].models.get.return_value
    state.instance.role = "prefill"
    model.roles = [
        RoleSpec(
            name="prefill",
            backend=BackendEnum.SGLANG,
            replicas=2,
            env={"GPUSTACK_MODEL_HEALTH_CHECK_PATH": "/prefill-ready"},
        )
    ]
    state.managers[0].sync_model_instances_state()
    assert state.health.call_args.args[0].endswith("/prefill-ready")
    assert state.instance.state == ModelInstanceStateEnum.RUNNING


def test_managed_router_recovery_keeps_router_probe(legacy_external_recovery):
    from tests.worker.test_serve_manager import _group_model

    state = legacy_external_recovery
    state.instance.role = "router"
    state.clients[0].models.get.return_value = _group_model()
    manager = state.managers[0]
    manager._inference_backend_manager.get_backend_by_name.return_value = None
    state.health.return_value.status_code = 503
    manager.sync_model_instances_state()
    state.health.assert_called_once()
    assert state.instance.state == ModelInstanceStateEnum.ERROR
    state.health.return_value.status_code = 200
    manager.sync_model_instances_state()
    assert state.instance.state == ModelInstanceStateEnum.RUNNING


@pytest.fixture(
    params=[
        DistributedServerCoordinateModeEnum.INITIALIZE_LATER,
        DistributedServerCoordinateModeEnum.RUN_FIRST,
    ],
    ids=lambda mode: mode.value,
)
def legacy_distributed_external_recovery(recovery, request, monkeypatch):
    """Legacy distributed coordination without a managed workload manifest."""
    state = recovery
    state.instance.distributed_servers.mode = request.param
    state.instance.state = ModelInstanceStateEnum.ERROR
    state.instance.state_message = "Inference workload stopped serving. (exit code 0)"
    state.clients[0].models.get.return_value.restart_on_error = False
    for manager in state.managers:
        monkeypatch.setattr(manager, "_start_model_instance", MagicMock())
        monkeypatch.setattr(manager, "_stop_model_instance", MagicMock())
    yield state
    for manager in state.managers:
        manager._start_model_instance.assert_not_called()
        manager._stop_model_instance.assert_not_called()


def test_propagated_error_recovery_respects_coordinate_mode(
    legacy_distributed_external_recovery,
):
    state = legacy_distributed_external_recovery
    state.instance.state_message = (
        "Distributed serving error in subordinate worker 10.0.0.2: "
        "Inference server exited or unhealthy."
    )
    sw = state.instance.distributed_servers.subordinate_workers[0]
    sw.state = ModelInstanceStateEnum.RUNNING
    sw.state_message = ""
    before = state.instance.model_copy(deep=True)

    state.managers[0].sync_model_instances_state()

    if (
        before.distributed_servers.mode
        == DistributedServerCoordinateModeEnum.INITIALIZE_LATER
    ):
        state.health.assert_called_once()
        state.clients[0].model_instances.update.assert_called_once()
        assert state.instance.state == ModelInstanceStateEnum.RUNNING
        assert state.instance.state_message == ""
        assert state.instance.distributed_servers == before.distributed_servers
    else:
        state.health.assert_not_called()
        state.clients[0].model_instances.update.assert_not_called()
        assert state.instance == before


def test_errored_legacy_group_waits_for_server_recovery(recovery):
    instance = recovery.instance
    instance.backend = BackendEnum.VLLM
    instance.state = ModelInstanceStateEnum.ERROR
    instance.state_message = "Inference workload stopped serving. (exit code 0)"
    servers = instance.distributed_servers
    servers.group_recovery = True
    servers.subordinate_workers[0].state = ModelInstanceStateEnum.RUNNING
    assert servers.legacy_stop is None

    recovery.managers[0].sync_model_instances_state()

    recovery.health.assert_not_called()
    recovery.clients[0].model_instances.report_workloads.assert_not_called()
    recovery.clients[0].model_instances.update.assert_not_called()


@pytest.mark.parametrize(
    "subordinate_state",
    [
        ModelInstanceStateEnum.ERROR,
        ModelInstanceStateEnum.UNREACHABLE,
        ModelInstanceStateEnum.PENDING,
        ModelInstanceStateEnum.STARTING,
    ],
)
def test_external_recovery_waits_for_distributed_dependencies(
    legacy_distributed_external_recovery, subordinate_state
):
    state = legacy_distributed_external_recovery
    sw = state.instance.distributed_servers.subordinate_workers[0]
    sw.state = subordinate_state
    sw.state_message = "subordinate unavailable"
    before = state.instance.model_copy(deep=True)

    state.managers[0].sync_model_instances_state()

    state.health.assert_not_called()
    assert state.instance.distributed_servers == before.distributed_servers
    if subordinate_state == ModelInstanceStateEnum.UNREACHABLE:
        # Connectivity failure still propagates through the distributed path.
        assert state.instance.state == ModelInstanceStateEnum.UNREACHABLE
        assert state.instance.state_message == (
            "Distributed serving unreachable in subordinate worker "
            "10.0.0.2: subordinate unavailable."
        )
        state.clients[0].model_instances.update.assert_called_once()
    else:
        assert state.instance == before
        state.clients[0].model_instances.update.assert_not_called()


@pytest.mark.parametrize("status", [503, None])
def test_external_error_after_subordinate_recovery_requires_main_readiness(
    legacy_distributed_external_recovery, status
):
    state = legacy_distributed_external_recovery
    main, subordinate = state.managers
    error_message = state.instance.state_message
    restart_count = state.instance.restart_count
    queued = state.instance.model_copy(deep=True)
    main._error_model_instances[queued.id] = queued

    # Recover the subordinate before the main sync propagates its old state.
    subordinate.sync_model_instances_state()
    assert state.instance.distributed_servers.subordinate_workers[0].state == (
        ModelInstanceStateEnum.RUNNING
    )
    assert state.instance.state == ModelInstanceStateEnum.ERROR
    assert state.instance.state_message == error_message
    state.health.assert_not_called()
    recovered_peers = state.instance.distributed_servers.model_copy(deep=True)

    if status is None:
        state.health.side_effect = httpx.ConnectError("engine not ready")
    else:
        state.health.return_value.status_code = status
    main.sync_model_instances_state()
    state.health.assert_called_once()
    state.clients[0].model_instances.update.assert_not_called()
    assert state.instance.state == ModelInstanceStateEnum.ERROR
    assert main._error_model_instances[queued.id] is queued

    state.health.side_effect = None
    state.health.return_value.status_code = 200
    main.sync_model_instances_state()
    assert state.health.call_count == 2
    state.clients[0].model_instances.update.assert_called_once()
    assert state.instance.state == ModelInstanceStateEnum.RUNNING
    assert state.instance.state_message == ""
    assert state.instance.restart_count == restart_count
    assert state.instance.distributed_servers == recovered_peers
    assert queued.id not in main._error_model_instances


@pytest.mark.parametrize(
    "message", ["Inference health check failed.", "Invalid configuration"]
)
def test_external_subordinate_recovery_preserves_unrelated_main_error(
    legacy_distributed_external_recovery, message
):
    state = legacy_distributed_external_recovery
    state.instance.state_message = message

    state.managers[1].sync_model_instances_state()
    assert state.instance.distributed_servers.subordinate_workers[0].state == (
        ModelInstanceStateEnum.RUNNING
    )
    state.managers[0].sync_model_instances_state()

    assert state.instance.state == ModelInstanceStateEnum.ERROR
    assert state.instance.state_message == message
    state.health.assert_not_called()
    state.clients[0].model_instances.update.assert_not_called()


@pytest.mark.parametrize(
    "initial_state", [ModelInstanceStateEnum.UNREACHABLE, ModelInstanceStateEnum.ERROR]
)
def test_external_recovery_leaves_unreachable_recovery_on_existing_path(
    legacy_distributed_external_recovery, initial_state
):
    state = legacy_distributed_external_recovery
    state.instance.state = initial_state
    main, subordinate = state.managers

    # Main-first ordering propagates UNREACHABLE before the follower recovers.
    main.sync_model_instances_state()
    assert state.instance.state == ModelInstanceStateEnum.UNREACHABLE
    state.health.assert_not_called()
    subordinate.sync_model_instances_state()
    assert state.instance.distributed_servers.subordinate_workers[0].state == (
        ModelInstanceStateEnum.RUNNING
    )
    assert state.instance.state == ModelInstanceStateEnum.UNREACHABLE

    state.health.return_value.status_code = 503
    main.sync_model_instances_state()
    state.health.assert_called_once()
    assert state.instance.state == ModelInstanceStateEnum.UNREACHABLE
    state.health.return_value.status_code = 200
    main.sync_model_instances_state()
    assert state.health.call_count == 2
    assert state.instance.state == ModelInstanceStateEnum.RUNNING
    assert state.instance.state_message == ""


def test_a_running_report_never_writes_an_empty_port_list_from_a_lagging_cache():
    """The RUNNING report writes back the whole instance; a watch cache that
    has not yet seen the Worker's own port report must not clear the port the
    readiness probe just reached."""
    import threading

    from gpustack.schemas.models import ModelInstancePublic

    now = datetime.now(timezone.utc)

    def replica(**fields):
        return ModelInstancePublic(
            id=121,
            name='b2-67qes',
            model_id=28,
            model_name='b2',
            source='huggingface',
            huggingface_repo_id='org/m',
            cluster_id=1,
            worker_id=1,
            restart_count=0,
            state=ModelInstanceStateEnum.STARTING,
            created_at=now,
            updated_at=now,
            **fields,
        )

    probed = replica(port=51008, ports=[51008])
    lagging = replica(port=None, ports=[])
    client = MagicMock()
    client.get.side_effect = lambda id, use_cache=True: (
        lagging if use_cache else probed
    )
    client.update.side_effect = lambda id, model_update: model_update
    manager = SimpleNamespace(
        _clientset=SimpleNamespace(model_instances=client),
        _model_instance_by_instance_id={},
        _refresh_after_readiness_conflict=threading.Event(),
    )

    written = serve_manager.ServeManager._update_model_instance(
        manager,
        121,
        readiness_observation=probed,
        state=ModelInstanceStateEnum.RUNNING,
        state_message="",
    )

    assert written.state == ModelInstanceStateEnum.RUNNING
    assert written.port == 51008
    assert written.ports == [51008]
