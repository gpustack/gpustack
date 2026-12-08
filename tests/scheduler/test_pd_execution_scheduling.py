from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gpustack.scheduler import scheduler
from gpustack.schemas.model_revisions import ModelRevision
from gpustack.schemas.models import ModelInstanceStateEnum
from gpustack.server.pd import runtime as pd_runtime
from tests.utils.model import new_model, new_model_instance


@pytest.fixture
def bound_instance(monkeypatch):
    instance = new_model_instance(
        7, 'prefill', 1, state=ModelInstanceStateEnum.ANALYZING
    )
    instance.pd_revision_id = 23
    instance.state_message = 'Evaluating resource requirements'
    instance.updated_at = instance.created_at = datetime.now(timezone.utc) - timedelta(
        minutes=4
    )
    instance.group_id = '1-execution'
    model = new_model(1, 'pd', huggingface_repo_id='org/model')
    session = SimpleNamespace(rollback=AsyncMock())

    @asynccontextmanager
    async def session_context():
        yield session

    read_instance = AsyncMock(return_value=instance)
    read_revision = AsyncMock()
    update = AsyncMock()
    monkeypatch.setattr(scheduler, 'async_session', session_context)
    monkeypatch.setattr(scheduler.Worker, 'all', AsyncMock(return_value=[]))
    monkeypatch.setattr(scheduler.Model, 'one_by_id', AsyncMock(return_value=model))
    monkeypatch.setattr(scheduler.ModelInstance, 'one_by_id', read_instance)
    monkeypatch.setattr(pd_runtime, 'model_revision_by_id', read_revision)
    monkeypatch.setattr(scheduler.ModelInstanceService, 'update', update)
    subject = scheduler.Scheduler(SimpleNamespace(cache_dir=None))
    return subject, instance, read_instance, read_revision, update


@pytest.mark.asyncio
@pytest.mark.parametrize('missing', [True, False])
@pytest.mark.parametrize(
    'initial_state',
    [ModelInstanceStateEnum.ANALYZING, ModelInstanceStateEnum.SCHEDULED],
)
async def test_scheduler_surfaces_unexecutable_bound_plan(
    bound_instance, missing, initial_state
):
    subject, instance, _, read_revision, update = bound_instance
    instance.state = initial_state
    read_revision.return_value = (
        None
        if missing
        else ModelRevision(id=23, model_id=1, revision=2, spec={}, plan={})
    )

    await subject._schedule_one(instance)

    assert instance.state == ModelInstanceStateEnum.ERROR
    assert instance.state_message == (
        'The bound PD plan is unavailable'
        if missing
        else 'The bound PD plan cannot be executed'
    )
    assert not subject._should_schedule(instance)
    update.assert_awaited_once_with(instance)


@pytest.mark.asyncio
async def test_scheduler_does_not_overwrite_a_new_execution(bound_instance):
    subject, instance, read_instance, read_revision, update = bound_instance
    current = instance.model_copy(update={'pd_revision_id': 24})
    read_instance.side_effect = [instance, current]
    read_revision.return_value = None

    await subject._schedule_one(instance)

    assert current.state == ModelInstanceStateEnum.ANALYZING
    update.assert_not_awaited()


@pytest.mark.asyncio
async def test_scheduler_preserves_retry_on_transient_plan_read_failure(bound_instance):
    subject, instance, _, read_revision, update = bound_instance
    read_revision.side_effect = ConnectionError('Database connection unavailable')

    with pytest.raises(ConnectionError, match='Database connection unavailable'):
        await subject._schedule_one(instance)

    assert subject._should_schedule(instance)
    update.assert_not_awaited()
