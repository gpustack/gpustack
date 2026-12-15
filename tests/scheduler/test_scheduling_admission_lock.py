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
