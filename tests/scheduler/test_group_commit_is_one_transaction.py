"""A group's members land together or not at all.

`solve_then_commit` exists so a group is never half-placed: the search proves
every member fits before anything is written. That guarantee ends at the write
if the rows go in one commit each — a failure partway through leaves some
members on workers and the rest PENDING, which the next reconcile reads as a
scale-out against a stale picture rather than as a group still forming.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from gpustack.schemas.models import (
    ComputedResourceClaim,
    DisaggregationSpec,
    DistributedServers,
    Model,
    ModelInstance,
    ModelInstanceStateEnum,
    ModelInstanceWorkload,
    PDModeEnum,
    RoleSpec,
    SourceEnum,
)
from gpustack.scheduler.policy import ScheduleHolds
from gpustack.scheduler.scheduler import Scheduler, apply_candidate_to_instance
from tests.utils.model import new_model_instance_workload


@pytest.fixture(autouse=True)
def server_version(monkeypatch):
    monkeypatch.setattr(
        'gpustack.extension.resolve_version_info', lambda: ('2.3.1', 'test')
    )


def _model():
    model = Model(
        name="llm", source=SourceEnum.HUGGING_FACE, huggingface_repo_id="org/repo"
    )
    model.id = 1
    model.cluster_id = 1
    return model


def _instance():
    return ModelInstance(
        id=1,
        cluster_id=1,
        name="llm-0",
        model_id=1,
        model_name="llm",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/repo",
    )


def _candidate():
    return SimpleNamespace(
        worker=_registered_worker(),
        gpu_indexes=[0],
        gpu_addresses=None,
        gpu_type="cuda",
        computed_resource_claim=ComputedResourceClaim(vram={0: 1024}, ram=0),
        subordinate_workers=None,
    )


@pytest.mark.asyncio
async def test_the_single_instance_path_still_commits_its_own_row():
    """Unchanged: one instance is its own transaction, and nothing waits on it."""
    instance = _instance()
    with (
        patch("gpustack.scheduler.scheduler.ModelInstanceService") as service,
        patch.object(
            ModelInstance,
            "all_by_field",
            AsyncMock(return_value=[instance]),
        ),
        patch(
            'gpustack.scheduler.scheduler.Worker.all_by_ids',
            AsyncMock(return_value=[_registered_worker()]),
        ),
    ):
        service.return_value.update = AsyncMock()
        await apply_candidate_to_instance(None, _model(), instance, _candidate())

    service.return_value.update.assert_awaited_once()
    assert instance.worker_id == 7


@pytest.mark.asyncio
async def test_a_group_member_is_written_but_not_committed_on_its_own():
    """The row is filled in exactly as before — only the commit is deferred, so
    the caller can put the whole group in one transaction."""
    instance = _instance()
    with patch("gpustack.scheduler.scheduler.ModelInstanceService") as service:
        service.return_value.update = AsyncMock()
        await apply_candidate_to_instance(
            None,
            _model(),
            instance,
            _candidate(),
            commit=False,
            admission={instance.id: instance},
        )

    service.return_value.update.assert_not_awaited()
    # Everything the committing caller needs is already on the row.
    assert instance.worker_id == 7
    assert instance.gpu_indexes == [0]
    assert instance.computed_resource_claim.vram == {0: 1024}


@pytest.mark.asyncio
@pytest.mark.parametrize("workloads", [None, []])
async def test_candidate_writeback_preserves_manifest(workloads):
    instance = _instance()
    instance.distributed_servers = DistributedServers(workloads=workloads)
    expected = instance.distributed_servers.workloads
    await apply_candidate_to_instance(
        None,
        _model(),
        instance,
        _candidate(),
        commit=False,
        admission={instance.id: instance},
    )
    assert instance.distributed_servers.workloads == expected


@pytest.mark.asyncio
@pytest.mark.parametrize('state', ['pending', 'running', 'unknown', 'stopped'])
async def test_candidate_cannot_replace_a_registered_workload_allocation(state):
    instance = _instance()
    instance.worker_id = 99
    instance.gpu_indexes = [1]
    instance.distributed_servers = DistributedServers(
        workloads=[new_model_instance_workload(worker_id=99, state=state)]
    )
    before = instance.model_dump()
    accepted = await apply_candidate_to_instance(
        None,
        _model(),
        instance,
        _candidate(),
        commit=False,
        admission={instance.id: instance},
    )
    assert not accepted
    assert instance.model_dump() == before


@pytest.mark.asyncio
async def test_scheduling_does_not_enable_managed_workloads():
    instance = _instance()
    await apply_candidate_to_instance(
        None,
        _model(),
        instance,
        _candidate(),
        commit=False,
        admission={instance.id: instance},
    )
    assert instance.distributed_servers.workloads is None


@pytest.mark.asyncio
@pytest.mark.parametrize('changed', ['deleted', 'draining', 'generation'])
async def test_rejected_instance_fence_rolls_back_without_committing(changed):
    from datetime import datetime, timezone
    from unittest.mock import MagicMock
    from gpustack.scheduler.scheduler import _lock_scheduling_instances

    expected = _instance()
    current = expected.model_copy(deep=True)
    if changed == 'deleted':
        current.deleted_at = datetime.now(timezone.utc)
    elif changed == 'draining':
        current.draining_since = datetime.now(timezone.utc)
    else:
        current.restart_count = 1
    session = MagicMock(commit=AsyncMock(), rollback=AsyncMock())
    with patch.object(ModelInstance, 'one_by_id', AsyncMock(return_value=current)):
        assert await _lock_scheduling_instances(session, [expected]) is None
    session.rollback.assert_awaited_once()
    session.commit.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('change', ['guard', 'epoch', 'draining'])
async def test_candidate_commit_rechecks_stop_and_epoch_under_lock(change):
    from uuid import uuid4
    from datetime import datetime, timezone
    from unittest.mock import MagicMock
    from gpustack.schemas.models import ModelInstanceLegacyStop

    stale = _instance()
    current = stale.model_copy(deep=True)
    if change == 'guard':
        current.distributed_servers = DistributedServers(
            legacy_stop=ModelInstanceLegacyStop(
                token=uuid4(), restart_count=0, worker_ids=[], worker_principal_ids={}
            )
        )
    elif change == 'epoch':
        current.restart_count = 1
    else:
        current.draining_since = datetime.now(timezone.utc)
    session = MagicMock()
    session.commit = AsyncMock()
    session.rollback = AsyncMock()
    with (
        patch.object(
            ModelInstance,
            'all_by_field',
            AsyncMock(
                side_effect=lambda *a, **kw: (
                    [current] if kw.get('for_update') else [stale]
                )
            ),
        ) as lookup,
        patch(
            'gpustack.scheduler.scheduler.Worker.all_by_ids',
            AsyncMock(return_value=[_registered_worker()]),
        ),
        patch('gpustack.scheduler.scheduler.ModelInstanceService') as service,
    ):
        service.return_value.update = AsyncMock()
        await apply_candidate_to_instance(session, _model(), stale, _candidate())
    lookup.assert_awaited_with(session, 'model_id', 1, for_update=True, refresh=True)
    assert current.worker_id is None
    service.return_value.update.assert_not_awaited()


@pytest.mark.asyncio
async def test_group_rechecks_every_member_before_assigning_any_candidate():
    from uuid import uuid4
    from unittest.mock import MagicMock
    from gpustack.scheduler.scheduler import Scheduler
    from gpustack.schemas.models import ModelInstanceLegacyStop

    first = _instance()
    second = first.model_copy(update={'id': 2})
    first.group_id = second.group_id = 'g1'
    current_second = second.model_copy(deep=True)
    current_second.distributed_servers = DistributedServers(
        legacy_stop=ModelInstanceLegacyStop(
            token=uuid4(), restart_count=0, worker_ids=[], worker_principal_ids={}
        )
    )
    rows = {1: first, 2: current_second}
    scheduler = Scheduler.__new__(Scheduler)
    scheduler._config = SimpleNamespace()
    session = MagicMock()
    session.commit = AsyncMock()
    session.rollback = AsyncMock()
    with (
        patch('gpustack.scheduler.scheduler.is_group_forming', return_value=True),
        patch(
            'gpustack.scheduler.scheduler.schedule_group',
            AsyncMock(return_value=({1: _candidate(), 2: _candidate()}, [])),
        ),
        patch.object(
            ModelInstance,
            'all_by_field',
            AsyncMock(return_value=list(rows.values())),
        ),
        patch(
            'gpustack.scheduler.scheduler.Worker.all_by_ids',
            AsyncMock(return_value=[_registered_worker()]),
        ),
        patch('gpustack.scheduler.scheduler.ModelInstanceService') as service,
    ):
        service.return_value.batch_update = AsyncMock()
        assert (
            await scheduler._try_schedule_group(
                session, _model(), first, [], [first, second]
            )
            is True
        )
    assert first.worker_id is None
    assert second.worker_id is None
    service.return_value.batch_update.assert_not_awaited()


class _Holds(ScheduleHolds):
    """Refuses a candidate, or marks the claims of those it lets through."""

    def __init__(self, reason=None):
        self.reason = reason

    def refusal(self, candidate):
        return self.reason

    def bind(self, candidate, claim):
        return claim.model_copy(update={"pool_sleep": True})


async def _schedule_group_with(holds, service):
    members = [_instance(), _instance()]
    members[1].id = 2
    for member in members:
        member.group_id = 'g1'
    rows = {member.id: member for member in members}
    scheduler = Scheduler.__new__(Scheduler)
    scheduler._config = SimpleNamespace()
    candidates = {id: _candidate() for id in rows}
    lock = AsyncMock(return_value=rows)
    module = 'gpustack.scheduler.scheduler.'
    with (
        patch(module + 'is_group_forming', return_value=True),
        patch(module + 'schedule_group', AsyncMock(return_value=(candidates, []))),
        patch(module + '_validate_placements', AsyncMock(return_value=None)),
        patch(module + '_lock_scheduling_admission', lock),
        patch(
            module + '_lock_scheduling_instances',
            AsyncMock(return_value=members),
        ),
        patch(module + 'ModelInstanceService', return_value=service),
    ):
        assert await scheduler._try_schedule_group(
            AsyncMock(), _model(), members[0], [], members, holds=holds
        )
    return members


@pytest.mark.asyncio
async def test_a_group_is_not_placed_where_the_policy_refuses_a_member():
    service = SimpleNamespace(update=AsyncMock(), batch_update=AsyncMock())
    members = await _schedule_group_with(_Holds("kept for others"), service)
    assert [member.worker_id for member in members] == [None, None]
    assert [member.state for member in members] == [
        ModelInstanceStateEnum.PENDING,
        ModelInstanceStateEnum.PENDING,
    ]
    assert all("kept for others" in member.state_message for member in members)
    service.batch_update.assert_awaited_once_with(members)
    service.update.assert_not_awaited()


@pytest.mark.asyncio
async def test_the_claims_of_a_group_are_stored_as_the_policy_binds_them():
    service = SimpleNamespace(update=AsyncMock(), batch_update=AsyncMock())
    members = await _schedule_group_with(_Holds(), service)
    service.batch_update.assert_awaited_once_with(members)
    assert all(member.computed_resource_claim.pool_sleep for member in members)


def _registered_worker(identity=7, supported=True):
    return SimpleNamespace(
        id=identity,
        name=f'w{identity}',
        ip=f'10.0.0.{identity}',
        advertise_address=None,
        ifname='eth0',
        cluster_id=1,
        deleted_at=None,
        state='ready',
        system_principal_id=identity + 100 if supported else None,
        worker_version='2.3.0',
    )


@pytest.fixture
def managed_admission(monkeypatch):
    from unittest.mock import MagicMock
    from gpustack.scheduler import scheduler
    from gpustack.schemas.workers import Worker

    target = _instance()
    target.cluster_id = 1
    target.distributed_servers = DistributedServers(workloads=[])
    model = _model()
    model.cluster_id = 1
    candidate = _candidate()
    candidate.worker = _registered_worker()
    session = MagicMock()
    session.rollback = AsyncMock()
    session.commit = AsyncMock()
    state = SimpleNamespace(
        target=target,
        model=model,
        candidate=candidate,
        session=session,
        discovery=[target],
        current=[target],
        workers={7: candidate.worker},
        events=[],
    )

    async def lock_workers(session, ids, **kwargs):
        state.events.append(('workers', sorted(ids), kwargs))
        return [state.workers[i] for i in sorted(ids) if i in state.workers]

    async def lock_instances(session, field, value, **kwargs):
        if not kwargs.get('for_update'):
            return state.discovery
        state.events.append(('instances', [r.id for r in state.current], kwargs))
        return state.current

    monkeypatch.setattr(Worker, 'all_by_ids', AsyncMock(side_effect=lock_workers))
    monkeypatch.setattr(
        ModelInstance,
        'all_by_field',
        AsyncMock(side_effect=lock_instances),
    )
    state.write = AsyncMock()
    state.batch = AsyncMock()
    monkeypatch.setattr(
        scheduler,
        'ModelInstanceService',
        lambda session: SimpleNamespace(update=state.write, batch_update=state.batch),
    )
    return state


@pytest.mark.asyncio
async def test_registration_after_solve_prevents_candidate_writeback(
    managed_admission,
):
    s = managed_admission
    current = s.target.model_copy(deep=True)
    current.distributed_servers.workloads = [
        ModelInstanceWorkload.model_validate(
            new_model_instance_workload(worker_id=7, state='pending')
        )
    ]
    current.distributed_servers.orchestration_mode = "managed"
    s.current = [current]
    before = current.model_dump()
    assert not await apply_candidate_to_instance(
        s.session, s.model, s.target, s.candidate
    )
    assert current.model_dump() == before
    s.session.rollback.assert_awaited_once()
    s.write.assert_not_awaited()
    s.session.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_managed_admission_locks_workers_before_current_instance_cohort(
    managed_admission,
):
    s = managed_admission
    assert await apply_candidate_to_instance(s.session, s.model, s.target, s.candidate)
    assert [e[0] for e in s.events] == ['workers', 'instances']
    assert all(e[2] == {'for_update': True, 'refresh': True} for e in s.events)
    assert s.target.worker_id == 7
    s.write.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'fault',
    [
        'unbound',
        'deleted',
        'cluster',
        'not_ready',
        'missing',
    ],
)
async def test_managed_candidate_changed_after_solve_is_refused(
    managed_admission, fault
):
    s = managed_admission
    worker = s.workers[7]
    if fault == 'unbound':
        worker.system_principal_id = None
    elif fault == 'deleted':
        worker.deleted_at = object()
    elif fault == 'cluster':
        worker.cluster_id = 2
    elif fault == 'not_ready':
        worker.state = 'not_ready'
    else:
        s.workers.clear()
    assert not await apply_candidate_to_instance(
        s.session, s.model, s.target, s.candidate
    )
    assert s.target.worker_id is None
    s.write.assert_not_awaited()


@pytest.mark.asyncio
async def test_managed_subordinate_and_existing_legacy_router_require_identity(
    managed_admission,
):
    from gpustack.schemas.models import ModelInstanceSubordinateWorker

    s = managed_admission
    s.candidate.subordinate_workers = [ModelInstanceSubordinateWorker(worker_id=8)]
    s.workers[8] = _registered_worker(8, False)
    assert not await apply_candidate_to_instance(
        s.session, s.model, s.target, s.candidate
    )
    assert s.target.worker_id is None
    s.candidate.subordinate_workers = None
    router = _instance().model_copy(update={'id': 2, 'worker_id': 9, 'role': 'router'})
    router.cluster_id = 1
    s.discovery.append(router)
    s.current.append(router)
    s.workers[9] = _registered_worker(9, False)
    assert not await apply_candidate_to_instance(
        s.session, s.model, s.target, s.candidate
    )
    assert s.target.worker_id is None
    s.write.assert_not_awaited()


@pytest.mark.asyncio
async def test_new_cohort_worker_after_discovery_aborts_without_reverse_worker_lock(
    managed_admission,
):
    s = managed_admission
    newcomer = _instance().model_copy(update={'id': 2, 'worker_id': 9})
    newcomer.cluster_id = 1
    s.current = s.current + [newcomer]
    assert not await apply_candidate_to_instance(
        s.session, s.model, s.target, s.candidate
    )
    assert [event[0] for event in s.events] == ['workers', 'instances']
    s.session.rollback.assert_awaited()
    s.write.assert_not_awaited()
    assert s.target.worker_id is None


@pytest.mark.asyncio
async def test_managed_commit_false_acquires_admission_before_write(managed_admission):
    s = managed_admission
    assert await apply_candidate_to_instance(
        s.session, s.model, s.target, s.candidate, commit=False
    )
    assert [event[0] for event in s.events] == ['workers', 'instances']
    assert s.target.worker_id == 7
    s.write.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('change', ['spec', 'marker', 'owner', 'epoch', 'drain'])
async def test_managed_writeback_compares_preparation_snapshot(
    managed_admission, change
):
    from datetime import datetime, timezone

    s = managed_admission
    current = s.target.model_copy(deep=True)
    if change == 'spec':
        current.spec_digest = 'changed'
    elif change == 'marker':
        current.distributed_servers = DistributedServers(workloads=None)
    elif change == 'owner':
        current.worker_id = 7
    elif change == 'epoch':
        current.restart_count = 1
    else:
        current.draining_since = datetime.now(timezone.utc)
    s.current = [current]
    assert not await apply_candidate_to_instance(
        s.session, s.model, s.target, s.candidate
    )
    assert s.target.worker_id is None
    s.write.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('failure', ['identity', 'drain'])
async def test_group_last_member_failure_has_zero_assignment_writes(
    managed_admission, monkeypatch, caplog, failure
):
    from datetime import datetime, timezone
    from gpustack.scheduler import scheduler
    from gpustack.schemas.workers import Worker

    s = managed_admission
    second = s.target.model_copy(deep=True, update={'id': 2})
    s.target.group_id = second.group_id = 'g1'
    current_second = second.model_copy(deep=True)
    if failure == 'drain':
        current_second.draining_since = datetime.now(timezone.utc)
    s.discovery = [s.target, second]
    s.current = [s.target, current_second]
    candidate2 = _candidate()
    candidate2.worker = _registered_worker(8)
    s.workers[8] = candidate2.worker
    original = Worker.all_by_ids.side_effect

    async def lock(*args, **kwargs):
        if failure == 'identity':
            s.workers[8].system_principal_id = None
        return await original(*args, **kwargs)

    monkeypatch.setattr(Worker, 'all_by_ids', AsyncMock(side_effect=lock))
    monkeypatch.setattr(scheduler, 'is_group_forming', lambda *a: True)
    monkeypatch.setattr(
        scheduler,
        'schedule_group',
        AsyncMock(return_value=({1: s.candidate, 2: candidate2}, [])),
    )
    scheduler_instance = scheduler.Scheduler.__new__(scheduler.Scheduler)
    scheduler_instance._config = SimpleNamespace()
    placement_identity = (s.model.name, s.target.group_id)

    def discard_identity():
        s.model.name = s.target.group_id = None

    s.session.rollback.side_effect = discard_identity
    with caplog.at_level('DEBUG', logger=scheduler.__name__):
        assert await scheduler_instance._try_schedule_group(
            s.session, s.model, s.target, list(s.workers.values()), s.discovery
        )
    assert s.target.worker_id is None and second.worker_id is None
    s.write.assert_not_awaited()
    s.batch.assert_not_awaited()
    s.session.rollback.assert_awaited()
    assert (
        'Group placement was fenced by a concurrent lifecycle or Worker change'
        in caplog.text
    )
    assert caplog.records[-1].levelname == 'INFO'
    assert caplog.records[-1].args[:2] == placement_identity
    if failure == 'drain':
        assert 'draining' in caplog.records[-1].args[2]
    else:
        assert 'w8' in caplog.records[-1].args[2]


@pytest.mark.asyncio
async def test_complete_group_admission_locks_once_then_writes_one_batch(
    managed_admission, monkeypatch
):
    from gpustack.scheduler import scheduler

    s = managed_admission
    second = s.target.model_copy(deep=True, update={'id': 2})
    s.target.group_id = second.group_id = 'g1'
    s.discovery = [s.target, second]
    s.current = [s.target, second]
    candidate2 = _candidate()
    candidate2.worker = _registered_worker(8)
    s.workers[8] = candidate2.worker
    monkeypatch.setattr(scheduler, 'is_group_forming', lambda *a: True)
    monkeypatch.setattr(
        scheduler,
        'schedule_group',
        AsyncMock(return_value=({1: s.candidate, 2: candidate2}, [])),
    )
    scheduler_instance = scheduler.Scheduler.__new__(scheduler.Scheduler)
    scheduler_instance._config = SimpleNamespace()
    assert await scheduler_instance._try_schedule_group(
        s.session, s.model, s.target, list(s.workers.values()), s.discovery
    )
    assert s.events == [
        ('workers', [7, 8], {'for_update': True, 'refresh': True}),
        ('instances', [1, 2], {'for_update': True, 'refresh': True}),
    ]
    assert [s.target.worker_id, second.worker_id] == [7, 8]
    s.write.assert_not_awaited()
    s.batch.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize('version', ['2.3.1', '2.3.0', '2.3.1-ent1', None, 'unknown'])
@pytest.mark.parametrize('managed', [False, True])
async def test_candidate_version_does_not_block_assignment(
    managed_admission, version, managed
):
    s = managed_admission
    if not managed:
        s.target.distributed_servers = DistributedServers(workloads=None)
        s.workers[7].system_principal_id = None
    s.workers[7].worker_version = version
    assert await apply_candidate_to_instance(s.session, s.model, s.target, s.candidate)
    assert s.target.worker_id == 7
    s.write.assert_awaited_once()


@pytest.mark.asyncio
async def test_legacy_offline_sibling_does_not_block_new_legacy_candidate(
    managed_admission,
):
    s = managed_admission
    s.target.distributed_servers = DistributedServers(workloads=None)
    offline = _instance().model_copy(update={'id': 2, 'worker_id': 9})
    s.discovery = [s.target, offline]
    s.current = [s.target, offline]
    s.workers[9] = _registered_worker(9, False)
    s.workers[9].state = 'unreachable'
    s.workers[7].system_principal_id = None
    s.workers[7].worker_version = '2.3.1'
    assert await apply_candidate_to_instance(s.session, s.model, s.target, s.candidate)
    assert s.events[0][1] == [7]
    assert s.target.worker_id == 7
    assert offline.worker_id == 9
    s.write.assert_awaited_once()


@pytest.mark.asyncio
async def test_legacy_becoming_managed_cohort_requires_retry_before_assignment(
    managed_admission,
):
    s = managed_admission
    s.target.distributed_servers = DistributedServers(workloads=None)
    old_member = _instance().model_copy(update={'id': 2, 'worker_id': 9})
    pending = _instance().model_copy(update={'id': 3})
    pending.distributed_servers = DistributedServers(workloads=[])
    s.discovery = [s.target, old_member]
    s.current = [s.target, old_member, pending]
    assert not await apply_candidate_to_instance(
        s.session, s.model, s.target, s.candidate
    )
    assert [event[0] for event in s.events] == ['workers', 'instances']
    assert s.events[0][1] == [7]
    s.session.rollback.assert_awaited_once()
    assert s.target.worker_id is None
    s.write.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('state', ['maintenance', 'unreachable'])
async def test_bound_existing_sibling_does_not_require_candidate_ready_state(
    managed_admission, state
):
    s = managed_admission
    sibling = _instance().model_copy(update={'id': 2, 'worker_id': 9})
    s.discovery.append(sibling)
    s.current = s.discovery
    s.workers[9] = _registered_worker(9)
    s.workers[9].state = state
    assert await apply_candidate_to_instance(s.session, s.model, s.target, s.candidate)
    assert s.events[0][1] == [7, 9]
    assert s.target.worker_id == 7
    assert sibling.worker_id == 9
    s.write.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize('has_resource_view', [False, True])
async def test_unbound_cohort_returns_before_resource_and_filter_work(
    managed_admission, monkeypatch, has_resource_view
):
    from unittest.mock import MagicMock
    from gpustack.scheduler import scheduler

    s = managed_admission
    s.target.worker_id = 7
    s.workers[7].system_principal_id = None
    load = AsyncMock(side_effect=AssertionError('resource loading is unnecessary'))
    topology = AsyncMock(side_effect=AssertionError('topology is unnecessary'))
    filters = MagicMock(side_effect=AssertionError('filters are unnecessary'))
    selector = MagicMock(side_effect=AssertionError('selector is unnecessary'))
    monkeypatch.setattr(scheduler, 'load_resource_view', load)
    monkeypatch.setattr(scheduler, '_group_topology', topology)
    monkeypatch.setattr(scheduler, 'WorkerFilterChain', filters)
    monkeypatch.setattr(scheduler, 'build_candidate_selector', selector)
    view = MagicMock() if has_resource_view else None
    candidate, messages = await scheduler.find_candidate(
        s.session,
        MagicMock(),
        s.model,
        [s.workers[7]],
        [s.target],
        resource_view=view,
    )
    assert candidate is None
    assert messages == [scheduler._MANAGED_WORKER_MESSAGE]
    load.assert_not_awaited()
    topology.assert_not_awaited()
    filters.assert_not_called()
    selector.assert_not_called()
    if view is not None:
        view.with_model_instances.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "new_state,new_worker_id",
    [
        (ModelInstanceStateEnum.SCHEDULED, 8),
        (ModelInstanceStateEnum.DOWNLOADING, 8),
        (ModelInstanceStateEnum.STARTING, 8),
        (ModelInstanceStateEnum.ERROR, None),
    ],
)
async def test_schedule_one_drops_stale_queued_non_router_instance(
    monkeypatch, new_state, new_worker_id
):
    from unittest.mock import MagicMock
    from gpustack.scheduler import scheduler

    queued = _instance().model_copy(
        update={
            "role": "prefill",
            "group_id": "g1",
            "state": ModelInstanceStateEnum.ANALYZING,
            "worker_id": None,
        }
    )
    persisted = queued.model_copy(
        deep=True, update={"state": new_state, "worker_id": new_worker_id}
    )
    runner = scheduler.Scheduler.__new__(scheduler.Scheduler)
    runner._config = SimpleNamespace()
    runner._try_schedule_group = AsyncMock(
        side_effect=AssertionError("stale queue item must not schedule group")
    )
    find = AsyncMock(
        side_effect=AssertionError("stale queue item must not call find_candidate")
    )
    apply_mock = AsyncMock(
        side_effect=AssertionError("stale queue item must not apply candidate")
    )
    monkeypatch.setattr(scheduler, "async_session", MagicMock())
    monkeypatch.setattr(scheduler.Worker, "all", AsyncMock(return_value=[object()]))
    monkeypatch.setattr(Model, "one_by_id", AsyncMock(return_value=_model()))
    monkeypatch.setattr(ModelInstance, "one_by_id", AsyncMock(return_value=persisted))
    monkeypatch.setattr(scheduler, "find_candidate", find)
    monkeypatch.setattr(scheduler, "apply_candidate_to_instance", apply_mock)

    await runner._schedule_one(queued)

    assert persisted.worker_id == new_worker_id
    assert persisted.state == new_state
    runner._try_schedule_group.assert_not_awaited()
    find.assert_not_awaited()
    apply_mock.assert_not_awaited()


def _setup_group_evaluation(
    monkeypatch,
    *,
    states=None,
    worker_ids=None,
    updated_at=None,
    pd_revision_id=None,
    eval_side_effect=None,
):
    from contextlib import asynccontextmanager
    from datetime import datetime, timezone
    from unittest.mock import MagicMock
    from weakref import WeakValueDictionary
    from gpustack.scheduler import scheduler

    now = datetime.now(timezone.utc)
    roles = ["prefill", "prefill", "decode"]
    states = states or [ModelInstanceStateEnum.PENDING] * len(roles)
    worker_ids = worker_ids or [None] * len(roles)
    updated_at = updated_at or [now] * len(roles)
    model = _model().model_copy(
        update={
            "disaggregation": DisaggregationSpec(mode=PDModeEnum.VLLM_NIXL),
            "roles": [
                RoleSpec(name="prefill", replicas=2),
                RoleSpec(name="decode", replicas=1),
            ],
        }
    )
    rows = {
        idx: ModelInstance(
            id=idx,
            cluster_id=1,
            name=f"pd-{role}-{idx}",
            model_id=model.id,
            model_name=model.name,
            role=role,
            group_id="g1",
            pd_revision_id=pd_revision_id,
            worker_id=wid,
            source=SourceEnum.HUGGING_FACE,
            huggingface_repo_id="org/repo",
            state=state,
            created_at=now,
            updated_at=ts,
        )
        for idx, (role, state, wid, ts) in enumerate(
            zip(roles, states, worker_ids, updated_at), 1
        )
    }
    session = MagicMock()
    session.commit = AsyncMock()
    session.rollback = AsyncMock()

    @asynccontextmanager
    async def session_cm():
        yield session

    async def persist_one(row):
        rows[row.id] = row.model_copy(deep=True)

    async def persist_batch(batch):
        for row in batch:
            rows[row.id] = row.model_copy(deep=True)

    monkeypatch.setattr(scheduler, "async_session", session_cm)
    monkeypatch.setattr(
        ModelInstance,
        "one_by_id",
        AsyncMock(
            side_effect=lambda _s, row_id, **k: rows[row_id].model_copy(deep=True)
        ),
    )
    monkeypatch.setattr(
        ModelInstance,
        "all_by_field",
        AsyncMock(
            side_effect=lambda _s, _f, _v, **k: [
                rows[k_id].model_copy(deep=True) for k_id in sorted(rows)
            ]
        ),
    )
    monkeypatch.setattr(
        Model, "one_by_id", AsyncMock(return_value=model.model_copy(deep=True))
    )
    monkeypatch.setattr(
        scheduler, "load_model_backend_families", AsyncMock(return_value={})
    )
    monkeypatch.setattr(scheduler.Worker, "all", AsyncMock(return_value=[]))
    monkeypatch.setattr(
        scheduler, "prioritize_workers_with_model_files", AsyncMock(return_value=[])
    )
    monkeypatch.setattr(scheduler, "is_gguf_model", lambda _m: False)
    eval_mock = AsyncMock(return_value=False, side_effect=eval_side_effect)
    monkeypatch.setattr(scheduler, "evaluate_pretrained_config", eval_mock)
    monkeypatch.setattr(scheduler, "_record_pd_connector_variant", lambda *a: False)
    update_mock = AsyncMock(side_effect=persist_one)
    batch_mock = AsyncMock(side_effect=persist_batch)
    monkeypatch.setattr(
        scheduler,
        "ModelInstanceService",
        lambda _s: SimpleNamespace(update=update_mock, batch_update=batch_mock),
    )

    enqueued = []
    runner = scheduler.Scheduler.__new__(scheduler.Scheduler)
    runner._config = SimpleNamespace()
    runner._evaluation_locks = WeakValueDictionary()
    runner._queue = SimpleNamespace(
        put=AsyncMock(side_effect=lambda item: enqueued.append(item))
    )
    return runner, rows, enqueued, eval_mock, batch_mock


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["concurrent", "sequential"])
async def test_forming_group_evaluation_coalesces_siblings_and_enqueues_once(
    monkeypatch, mode
):
    import asyncio

    runner, rows, enqueued, eval_mock, batch_mock = _setup_group_evaluation(monkeypatch)
    snapshots = [rows[idx].model_copy(deep=True) for idx in sorted(rows)]
    if mode == "concurrent":
        await asyncio.gather(*(runner._evaluate(snap) for snap in snapshots))
    else:
        for snap in snapshots:
            await runner._evaluate(snap)

    eval_mock.assert_awaited_once()
    batch_mock.assert_awaited_once()
    assert len(enqueued) == 1
    assert enqueued[0].id == 1
    assert all(row.state == ModelInstanceStateEnum.ANALYZING for row in rows.values())
    assert all(
        row.state_message == "Evaluating resource requirements" for row in rows.values()
    )


@pytest.mark.asyncio
async def test_forming_group_evaluation_failure_leaves_siblings_pending(monkeypatch):
    from gpustack.validation.pd.environment import PDPairingError

    runner, rows, enqueued, eval_mock, batch_mock = _setup_group_evaluation(
        monkeypatch, eval_side_effect=PDPairingError("incompatible pairing")
    )

    await runner._evaluate(rows[1].model_copy(deep=True))

    eval_mock.assert_awaited_once()
    batch_mock.assert_not_awaited()
    assert enqueued == []
    assert rows[1].state == ModelInstanceStateEnum.ERROR
    assert rows[2].state == ModelInstanceStateEnum.PENDING
    assert rows[3].state == ModelInstanceStateEnum.PENDING


@pytest.mark.asyncio
async def test_scale_out_does_not_claim_pending_group_siblings(monkeypatch):
    import asyncio

    runner, rows, enqueued, eval_mock, batch_mock = _setup_group_evaluation(
        monkeypatch,
        states=[
            ModelInstanceStateEnum.RUNNING,
            ModelInstanceStateEnum.PENDING,
            ModelInstanceStateEnum.PENDING,
        ],
        worker_ids=[7, None, None],
    )
    new_members = [rows[2].model_copy(deep=True), rows[3].model_copy(deep=True)]

    await asyncio.gather(*(runner._evaluate(snap) for snap in new_members))

    assert eval_mock.await_count == 2
    batch_mock.assert_not_awaited()
    assert [item.id for item in enqueued] == [2, 3]


@pytest.mark.asyncio
async def test_stale_analyzing_group_retry_coalesces_siblings(monkeypatch):
    import asyncio
    from datetime import datetime, timedelta, timezone

    stale_ts = datetime.now(timezone.utc) - timedelta(minutes=4)
    runner, rows, enqueued, eval_mock, batch_mock = _setup_group_evaluation(
        monkeypatch,
        states=[ModelInstanceStateEnum.ANALYZING] * 3,
        updated_at=[stale_ts] * 3,
    )
    snapshots = [rows[idx].model_copy(deep=True) for idx in sorted(rows)]

    await asyncio.gather(*(runner._evaluate(snap) for snap in snapshots))

    eval_mock.assert_awaited_once()
    batch_mock.assert_awaited_once()
    assert [item.id for item in enqueued] == [1]
    assert rows[2].updated_at > stale_ts
    assert rows[3].updated_at > stale_ts


@pytest.mark.asyncio
async def test_bound_pd_revision_coalesces_forming_group_siblings(monkeypatch):
    import asyncio

    runner, rows, enqueued, eval_mock, batch_mock = _setup_group_evaluation(
        monkeypatch, pd_revision_id=23
    )
    snapshots = [rows[idx].model_copy(deep=True) for idx in sorted(rows)]

    await asyncio.gather(*(runner._evaluate(snap) for snap in snapshots))

    eval_mock.assert_not_awaited()
    batch_mock.assert_awaited_once()
    assert [item.id for item in enqueued] == [1]
    assert all(row.state == ModelInstanceStateEnum.ANALYZING for row in rows.values())


@pytest.mark.asyncio
async def test_forming_group_failure_resets_all_gpu_siblings_and_logs_info(caplog):
    from gpustack.scheduler import scheduler as scheduler_mod

    model = _model()
    model.disaggregation = DisaggregationSpec(mode=PDModeEnum.VLLM_NIXL, topology="epd")
    model.roles = [
        RoleSpec(name="encoder", replicas=1),
        RoleSpec(name="prefill", replicas=1),
        RoleSpec(name="decode", replicas=1),
        RoleSpec(name="router", replicas=1),
    ]
    encoder = _instance().model_copy(
        update={
            "id": 1,
            "name": "llm-encoder-0",
            "group_id": "g1",
            "role": "encoder",
            "state": ModelInstanceStateEnum.ANALYZING,
            "state_message": "Evaluating resource requirements",
        }
    )
    prefill = encoder.model_copy(
        update={"id": 2, "name": "llm-prefill-0", "role": "prefill"}
    )
    decode = encoder.model_copy(
        update={"id": 3, "name": "llm-decode-0", "role": "decode"}
    )
    router = encoder.model_copy(
        update={
            "id": 4,
            "name": "llm-router-0",
            "role": "router",
            "worker_id": 7,
            "state": ModelInstanceStateEnum.RUNNING,
            "state_message": "Serving",
        }
    )
    members = [encoder, prefill, decode, router]
    service = SimpleNamespace(update=AsyncMock(), batch_update=AsyncMock())
    runner = Scheduler.__new__(Scheduler)
    runner._config = SimpleNamespace()
    module = "gpustack.scheduler.scheduler."
    with (
        patch(module + "is_group_forming", return_value=True),
        patch(
            module + "schedule_group",
            AsyncMock(return_value=(None, ["Insufficient VRAM for encoder"])),
        ),
        patch(
            module + "_lock_scheduling_instances",
            AsyncMock(return_value=members),
        ),
        patch(module + "ModelInstanceService", return_value=service),
        caplog.at_level("INFO", logger=scheduler_mod.__name__),
    ):
        assert await runner._try_schedule_group(
            AsyncMock(), model, encoder, [], members
        )

    gpu_members = [encoder, prefill, decode]
    service.batch_update.assert_awaited_once_with(gpu_members)
    service.update.assert_not_awaited()
    assert [m.state for m in gpu_members] == [ModelInstanceStateEnum.PENDING] * 3
    assert [m.worker_id for m in gpu_members] == [None, None, None]
    expected_msg = (
        "The group could not be placed.\nDetails:\nInsufficient VRAM for encoder"
    )
    assert [m.state_message for m in gpu_members] == [expected_msg] * 3
    assert router.state == ModelInstanceStateEnum.RUNNING
    assert router.worker_id == 7
    assert router.state_message == "Serving"
    info_records = [
        rec for rec in caplog.records if "Group llm not placeable:" in rec.getMessage()
    ]
    assert len(info_records) == 1
    assert info_records[0].levelname == "INFO"


@pytest.mark.asyncio
async def test_evaluate_in_turn_serializes_encoder_prefill_and_decode():
    import asyncio
    from weakref import WeakValueDictionary

    runner = Scheduler.__new__(Scheduler)
    runner._evaluation_locks = WeakValueDictionary()
    active = 0
    max_active = 0
    order = []

    async def fake_eval(instance, retry_now=False, taking_over=False):
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        order.append(instance.role)
        await asyncio.sleep(0.01)
        active -= 1

    runner._evaluate_instance = AsyncMock(side_effect=fake_eval)
    instances = [
        _instance().model_copy(update={"id": idx, "role": role})
        for idx, role in enumerate(("encoder", "prefill", "decode"), start=1)
    ]

    await asyncio.gather(*(runner._evaluate_in_turn(inst, False) for inst in instances))

    assert max_active == 1
    assert set(order) == {"encoder", "prefill", "decode"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "states,expected_call",
    [
        (
            [
                ModelInstanceStateEnum.ANALYZING,
                ModelInstanceStateEnum.ERROR,
                ModelInstanceStateEnum.ERROR,
            ],
            "update",
        ),
        ([ModelInstanceStateEnum.ERROR] * 3, "rollback"),
    ],
)
async def test_fail_forming_group_preserves_non_retryable_siblings(
    states, expected_call
):
    from gpustack.scheduler.scheduler import _fail_forming_group

    model = _model()
    model.roles = [
        RoleSpec(name="encoder", replicas=1),
        RoleSpec(name="prefill", replicas=1),
        RoleSpec(name="decode", replicas=1),
    ]
    rows = [
        _instance().model_copy(
            update={
                "id": idx,
                "name": f"llm-{role}-0",
                "group_id": "g1",
                "role": role,
                "state": state,
                "state_message": f"initial-{role}",
            }
        )
        for idx, (role, state) in enumerate(
            zip(("encoder", "prefill", "decode"), states), start=1
        )
    ]
    service = SimpleNamespace(update=AsyncMock(), batch_update=AsyncMock())
    session = SimpleNamespace(rollback=AsyncMock())
    with patch(
        "gpustack.scheduler.scheduler.ModelInstanceService", return_value=service
    ):
        await _fail_forming_group(session, model, rows[0], rows, [], ["no capacity"])

    if expected_call == "update":
        service.update.assert_awaited_once_with(rows[0])
        service.batch_update.assert_not_awaited()
        session.rollback.assert_not_awaited()
        assert rows[0].state == ModelInstanceStateEnum.PENDING
        assert rows[1].state == ModelInstanceStateEnum.ERROR
        assert rows[1].state_message == "initial-prefill"
        assert rows[2].state == ModelInstanceStateEnum.ERROR
        assert rows[2].state_message == "initial-decode"
    else:
        service.update.assert_not_awaited()
        service.batch_update.assert_not_awaited()
        session.rollback.assert_awaited_once()
        assert [row.state for row in rows] == [ModelInstanceStateEnum.ERROR] * 3


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "worker_id,state",
    [
        (None, ModelInstanceStateEnum.SCHEDULED),
        (7, ModelInstanceStateEnum.ANALYZING),
    ],
)
async def test_fail_forming_group_preserves_placed_or_scheduled_sibling(
    worker_id, state
):
    from gpustack.scheduler.scheduler import _fail_forming_group

    model = _model()
    model.roles = [
        RoleSpec(name="encoder", replicas=1),
        RoleSpec(name="prefill", replicas=1),
        RoleSpec(name="decode", replicas=1),
    ]
    encoder = _instance().model_copy(
        update={
            "id": 1,
            "name": "llm-encoder-0",
            "group_id": "g1",
            "role": "encoder",
            "state": ModelInstanceStateEnum.ANALYZING,
            "state_message": "Evaluating resource requirements",
        }
    )
    prefill = encoder.model_copy(
        update={
            "id": 2,
            "name": "llm-prefill-0",
            "role": "prefill",
            "worker_id": worker_id,
            "state": state,
            "state_message": "Kept",
        }
    )
    decode = encoder.model_copy(
        update={
            "id": 3,
            "name": "llm-decode-0",
            "role": "decode",
            "state": ModelInstanceStateEnum.PENDING,
            "state_message": "Waiting",
        }
    )
    rows = [encoder, prefill, decode]
    service = SimpleNamespace(update=AsyncMock(), batch_update=AsyncMock())
    session = SimpleNamespace(rollback=AsyncMock())
    with patch(
        "gpustack.scheduler.scheduler.ModelInstanceService", return_value=service
    ):
        await _fail_forming_group(session, model, encoder, rows, [], ["no capacity"])

    service.batch_update.assert_awaited_once_with([encoder, decode])
    service.update.assert_not_awaited()
    session.rollback.assert_not_awaited()
    assert encoder.state == ModelInstanceStateEnum.PENDING
    assert decode.state == ModelInstanceStateEnum.PENDING
    assert prefill.state == state
    assert prefill.worker_id == worker_id
    assert prefill.state_message == "Kept"
