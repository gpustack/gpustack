"""The admission lock rechecks what a bound member's launch will be judged by."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gpustack.scheduler import scheduler
from gpustack.schemas.models import ModelInstanceStateEnum, PDRevisionState
from gpustack.schemas.pd_mode_resolution import PD_EXECUTION_SCHEMA_VERSION
from gpustack.schemas.workers import WorkerStateEnum
from tests.utils.model import new_model, new_model_instance


def _worker(versions):
    return SimpleNamespace(
        id=3,
        name="w",
        ip="10.0.0.3",
        ifname="eth0",
        deleted_at=None,
        state=WorkerStateEnum.READY,
        cluster_id=None,
        status=SimpleNamespace(pd_execution_versions=versions, kernel=None),
    )


def _model(execution_id="e1", replicas=1):
    model = new_model(1, "pd", replicas=replicas, huggingface_repo_id="org/m")
    model.pd_revision_state = PDRevisionState(
        running_revision_id=23, execution_id=execution_id
    )
    return model


@pytest.fixture
def lock(monkeypatch):
    instance = new_model_instance(7, "prefill", 1, state=ModelInstanceStateEnum.PENDING)
    instance.pd_revision_id = 23
    instance.group_id = "1-e1"
    session = SimpleNamespace(rollback=AsyncMock())
    state = SimpleNamespace(
        worker=_worker([PD_EXECUTION_SCHEMA_VERSION]), model=_model()
    )
    monkeypatch.setattr(
        scheduler.ModelInstance,
        "all_by_field",
        AsyncMock(side_effect=lambda *a, **k: [instance]),
    )
    monkeypatch.setattr(
        scheduler.Worker,
        "all_by_ids",
        AsyncMock(side_effect=lambda *a, **k: [state.worker]),
    )
    monkeypatch.setattr(
        scheduler.Model,
        "one_by_id",
        AsyncMock(side_effect=lambda *a, **k: state.model),
    )

    async def run():
        candidate = SimpleNamespace(worker=state.worker, subordinate_workers=[])
        return await scheduler._lock_scheduling_admission(
            session, _model(), [instance], {instance.id: candidate}
        )

    return SimpleNamespace(run=run, state=state, session=session, instance=instance)


@pytest.mark.asyncio
async def test_a_current_bound_member_is_admitted(lock):
    assert await lock.run() == {lock.instance.id: lock.instance}


@pytest.mark.asyncio
async def test_a_worker_without_the_plan_schema_is_refused_under_lock(lock):
    lock.state.worker = _worker([])

    assert await lock.run() is None
    lock.session.rollback.assert_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "current", [_model(execution_id="e2"), _model(replicas=0), None]
)
async def test_a_member_the_launch_gate_would_refuse_is_not_placed(lock, current):
    lock.state.model = current

    assert await lock.run() is None
    lock.session.rollback.assert_awaited()


@pytest.mark.asyncio
async def test_unplaced_pending_to_analyzing_is_admitted(lock, monkeypatch):
    expected = lock.instance.model_copy(deep=True)
    current = lock.instance.model_copy(
        deep=True, update={"state": ModelInstanceStateEnum.ANALYZING}
    )
    monkeypatch.setattr(
        scheduler.ModelInstance,
        "all_by_field",
        AsyncMock(side_effect=[[expected], [current]]),
    )
    candidate = SimpleNamespace(worker=lock.state.worker, subordinate_workers=[])

    admission = await scheduler._lock_scheduling_admission(
        lock.session, _model(), [expected], {expected.id: candidate}
    )

    assert admission == {expected.id: current}
    lock.session.rollback.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "initial_state,current_state,current_worker_id",
    [
        (ModelInstanceStateEnum.PENDING, ModelInstanceStateEnum.ERROR, None),
        (ModelInstanceStateEnum.PENDING, ModelInstanceStateEnum.SCHEDULED, 9),
        (ModelInstanceStateEnum.ANALYZING, ModelInstanceStateEnum.PENDING, None),
        (ModelInstanceStateEnum.ANALYZING, ModelInstanceStateEnum.RUNNING, None),
        (ModelInstanceStateEnum.PENDING, ModelInstanceStateEnum.ANALYZING, 9),
    ],
)
async def test_conflicting_state_transitions_are_refused(
    lock, monkeypatch, initial_state, current_state, current_worker_id
):
    expected = lock.instance.model_copy(deep=True, update={"state": initial_state})
    current = expected.model_copy(
        deep=True,
        update={"state": current_state, "worker_id": current_worker_id},
    )
    monkeypatch.setattr(
        scheduler.ModelInstance,
        "all_by_field",
        AsyncMock(side_effect=[[expected], [current]]),
    )
    candidate = SimpleNamespace(worker=lock.state.worker, subordinate_workers=[])

    assert (
        await scheduler._lock_scheduling_admission(
            lock.session, _model(), [expected], {expected.id: candidate}
        )
        is None
    )
    lock.session.rollback.assert_awaited()


@pytest.mark.asyncio
async def test_group_admission_allows_sibling_pending_to_analyzing(lock, monkeypatch):
    first = lock.instance.model_copy(
        deep=True, update={"state": ModelInstanceStateEnum.ANALYZING}
    )
    second = new_model_instance(8, "decode", 1, state=ModelInstanceStateEnum.PENDING)
    second.pd_revision_id = 23
    second.group_id = "1-e1"
    first_current = first.model_copy(deep=True)
    second_current = second.model_copy(
        deep=True, update={"state": ModelInstanceStateEnum.ANALYZING}
    )
    monkeypatch.setattr(
        scheduler.ModelInstance,
        "all_by_field",
        AsyncMock(return_value=[first_current, second_current]),
    )
    worker2 = _worker([PD_EXECUTION_SCHEMA_VERSION])
    worker2.id = 4
    worker2.name = "w2"
    worker2.ip = "10.0.0.4"
    monkeypatch.setattr(
        scheduler.Worker,
        "all_by_ids",
        AsyncMock(return_value=[lock.state.worker, worker2]),
    )
    candidates = {
        first.id: SimpleNamespace(worker=lock.state.worker, subordinate_workers=[]),
        second.id: SimpleNamespace(worker=worker2, subordinate_workers=[]),
    }

    admission = await scheduler._lock_scheduling_admission(
        lock.session,
        _model(),
        [first, second],
        candidates,
        instances=[first, second],
    )

    assert admission == {first.id: first_current, second.id: second_current}
    lock.session.rollback.assert_not_awaited()
