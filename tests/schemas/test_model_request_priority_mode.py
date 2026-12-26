"""``Model.request_priority_mode``: what the gateway does with a priority.

Three things are worth pinning. The default has to be the mode that touches
nothing, so a deployment that never names the field keeps the behaviour it
had. The column must not be nullable, or a NULL would be a second spelling of
that default. And the mode is an execution input: with it on, the worker starts the
engine on priority scheduling, so it is in the revision's execution spec
and in the spec digest -- except at OFF, which every model before v2.4 is
on, so that those digests hold on upgrade and no instance restarts for the
field's arrival.
"""

from types import SimpleNamespace

import pytest
from pydantic import ValidationError
from sqlalchemy.schema import CreateColumn
from sqlalchemy.dialects import mysql, postgresql

from gpustack.schemas.models import (
    Model,
    ModelCreate,
    ModelSpecBase,
    ModelUpdate,
    RequestPriorityModeEnum,
    RoleSpec,
)
from gpustack.server.controllers import _DIGEST_EXCLUDED_SPEC_FIELDS
from gpustack.server.model_revisions import REVISION_FIELDS, _NON_EXECUTION_FIELDS


def _column():
    return Model.__table__.c.request_priority_mode


_SPEC = {"name": "m1", "source": "local_path", "local_path": "/m", "backend": "vLLM"}


def test_the_modes_are_the_four_the_gateway_can_act_on():
    assert [mode.value for mode in RequestPriorityModeEnum] == [
        "OFF",
        "AUTO",
        "INCREASE",
        "DECREASE",
    ]


def test_a_deployment_that_names_no_mode_is_left_alone():
    assert Model(name="m1").request_priority_mode is RequestPriorityModeEnum.OFF
    created = ModelCreate(**_SPEC)
    assert created.request_priority_mode is RequestPriorityModeEnum.OFF


@pytest.mark.parametrize("mode", list(RequestPriorityModeEnum))
def test_every_mode_is_accepted_by_the_create_and_update_surfaces(mode):
    created = ModelCreate.model_validate({**_SPEC, "request_priority_mode": mode.value})
    assert created.request_priority_mode is mode
    updated = ModelUpdate.model_validate({**_SPEC, "request_priority_mode": mode.value})
    assert updated.request_priority_mode is mode


def test_a_spelling_outside_the_four_is_refused():
    with pytest.raises(ValidationError):
        ModelCreate.model_validate({**_SPEC, "request_priority_mode": "force"})


@pytest.mark.parametrize("dialect", [postgresql.dialect(), mysql.dialect()])
def test_the_column_is_not_null_and_defaults_to_off_on_every_dialect(dialect):
    column = _column()

    assert column.nullable is False
    assert (
        str(CreateColumn(column).compile(dialect=dialect)).upper().count("NOT NULL")
        == 1
    )
    assert "DEFAULT 'OFF'" in str(CreateColumn(column).compile(dialect=dialect)).upper()


def test_the_mode_belongs_to_the_deployment_and_not_to_a_role():
    """One ai-proxy provider entry covers the whole deployment, so the
    direction is answered once for all of its engines."""
    assert "request_priority_mode" in ModelSpecBase.model_fields
    assert "request_priority_mode" not in RoleSpec.model_fields


def test_the_mode_is_in_the_spec_digest():
    """`model_spec_digest` walks every field of `ModelSpecBase` minus the
    exclusion set. With the mode on, the worker starts the engine on priority
    scheduling, so the mode is part of the container: left out of the digest,
    a change would leave every instance on its previous scheduling policy
    while the gateway began translating a priority into it. OFF, the default
    every pre-v2.4 model carries, is left out so those digests hold on
    upgrade; the golden digest test covers that side."""
    assert "request_priority_mode" not in _DIGEST_EXCLUDED_SPEC_FIELDS


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "before, after, changes",
    [
        (RequestPriorityModeEnum.OFF, RequestPriorityModeEnum.AUTO, True),
        (RequestPriorityModeEnum.AUTO, RequestPriorityModeEnum.DECREASE, True),
        (RequestPriorityModeEnum.AUTO, RequestPriorityModeEnum.OFF, True),
        (None, RequestPriorityModeEnum.OFF, False),
    ],
)
async def test_the_spec_digest_follows_the_mode_unless_it_stays_off(
    before, after, changes
):
    from gpustack.server.controllers import model_spec_digest

    async def digest(mode):
        # One memo per pass, as in the server: `session.info` is the memo.
        session = SimpleNamespace(info={})
        model = Model(id=1, name="m", request_priority_mode=mode)
        return await model_spec_digest(session, model)

    assert (await digest(before) != await digest(after)) is changes


def test_the_mode_is_recorded_and_is_a_launch_input():
    assert "request_priority_mode" in REVISION_FIELDS
    assert "request_priority_mode" not in _NON_EXECUTION_FIELDS
