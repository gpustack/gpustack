"""Reports about an instance cannot change whether its engine sleeps."""

import pytest

from gpustack.api.exceptions import ConflictException
from gpustack.routes.model_instances import _guard_sleep
from gpustack.schemas.models import (
    ModelInstanceSleepStatus,
    ModelInstanceStateEnum,
    ModelInstanceUpdate,
    SleepPhaseEnum,
    SourceEnum,
)
from tests.utils.model import new_model_instance

State = ModelInstanceStateEnum
ASLEEP = ModelInstanceSleepStatus(phase=SleepPhaseEnum.ASLEEP, current_level="L1")


def _stored(state, sleep=None):
    instance = new_model_instance(1, "m-1", 1, worker_id=1, state=state)
    instance.source = SourceEnum.HUGGING_FACE
    instance.huggingface_repo_id = "org/m"
    instance.sleep_status = sleep
    return instance


def _report(state, sleep=None, as_dict=False):
    if as_dict:
        return {"state": state, "sleep_status": sleep}
    update = ModelInstanceUpdate.model_validate(
        _stored(state).model_dump(exclude={"sleep_status"})
    )
    update.sleep_status = sleep
    return update


@pytest.mark.parametrize("as_dict", [False, True])
@pytest.mark.parametrize(
    "stored, reported, allowed",
    [
        (State.SLEEPING, State.SLEEPING, True),
        (State.SLEEPING, State.ERROR, True),
        (State.SLEEPING, State.RUNNING, False),
        (State.SLEEPING, State.STARTING, False),
        (State.RUNNING, State.SLEEPING, False),
        (State.RUNNING, State.ERROR, True),
        (State.STARTING, State.RUNNING, True),
    ],
)
def test_only_a_failure_is_reported_about_a_sleeping_engine(
    stored, reported, allowed, as_dict
):
    instance = _stored(stored, ASLEEP if stored == State.SLEEPING else None)
    report = _report(reported, as_dict=as_dict)
    if allowed:
        _guard_sleep(instance, report)
    else:
        with pytest.raises(ConflictException):
            _guard_sleep(instance, report)


@pytest.mark.parametrize("stored", [None, ASLEEP])
def test_the_sleep_status_is_kept_whatever_a_report_says(stored):
    instance = _stored(State.SLEEPING if stored else State.RUNNING, stored)
    report = _report(instance.state, sleep=ModelInstanceSleepStatus())
    _guard_sleep(instance, report)
    assert report.sleep_status == stored

    report = _report(instance.state, sleep=ModelInstanceSleepStatus(), as_dict=True)
    _guard_sleep(instance, report)
    assert "sleep_status" not in report


@pytest.mark.parametrize("as_dict", [False, True])
def test_sparse_metadata_preserves_sleep_state(as_dict):
    instance = _stored(State.SLEEPING, ASLEEP)
    fields = instance.model_dump(exclude={"state", "sleep_status"})
    report = fields if as_dict else ModelInstanceUpdate.model_validate(fields)

    _guard_sleep(instance, report)

    if as_dict:
        assert "state" not in report
        assert "sleep_status" not in report
    else:
        assert "state" not in report.model_fields_set
        assert report.sleep_status == ASLEEP
