"""Only the owner of a stop may lift it."""

from contextlib import asynccontextmanager
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.tenant import TenantContext
from gpustack.routes import models as routes
from gpustack.routes.plugins.capability_policy import CapabilityPolicy
from gpustack.schemas.clusters import Cluster
from gpustack.schemas.deployment_document import DeploymentImportRequest
from gpustack.schemas.links import ModelRoutePrincipalLink
from gpustack.schemas.model_revisions import ModelRevision
from gpustack.schemas.model_routes import ModelRoute, ModelRouteTarget
from gpustack.schemas.models import (
    AutoscalingPolicy,
    Model,
    ModelCreate,
    ModelInstance,
    ModelPublic,
    ModelUpdate,
    RoleScalingStatus,
    RoleSpec,
    ScalingRunIntentEnum,
    ScalingSchedule,
    ScalingScheduleRule,
    ScalingStatus,
    ScalingStoppedByEnum,
)
from gpustack.schemas.principals import (
    Principal,
    PrincipalType,
    platform_principal_id,
)
from gpustack.server import model_write_hooks, scaling_scheduler
from gpustack.server.replicas.cold_start import stop_code
from gpustack.server.model_revisions import deployment_spec
from gpustack.server.replicas.scaling_intent import (
    status_after_scheduled_scale,
    status_after_user_write,
    with_reached_within,
)

ORG_ID = platform_principal_id()
ACTIVE = (ScalingRunIntentEnum.ACTIVE, None)
USER_STOP = (ScalingRunIntentEnum.STOPPED, ScalingStoppedByEnum.USER)
SCHEDULE_STOP = (ScalingRunIntentEnum.STOPPED, ScalingStoppedByEnum.SCHEDULE)
SPEC = {
    "name": "qwen",
    "source": "huggingface",
    "huggingface_repo_id": "org/qwen",
    "backend": "custom",
    "cluster_id": 1,
}


def _schedule(now_replicas, **fields):
    """A schedule whose effective count is ``now_replicas`` at any time."""
    rule = ScalingScheduleRule(
        start_cron="* * * * *", duration_seconds=3600, replicas=now_replicas
    )
    return ScalingSchedule(
        **{"enabled": True, "baseline_replicas": 1, "rules": [rule], **fields}
    )


def _ctx(kind=PrincipalType.USER):
    return TenantContext(
        user=SimpleNamespace(
            id=9,
            kind=kind,
            is_admin=True,
            name="user",
            worker=SimpleNamespace(id=7, cluster_id=1),
        ),
        is_platform_admin=True,
        current_principal_id=ORG_ID,
        org_role=None,
        accessible_cluster_ids=None,
    )


@pytest_asyncio.fixture
async def session(monkeypatch):
    monkeypatch.setattr(routes, "revoke_model_access_cache", AsyncMock())
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as connection:
        for table in (
            Principal,
            Cluster,
            Model,
            ModelInstance,
            ModelRevision,
            ModelRoute,
            ModelRouteTarget,
            ModelRoutePrincipalLink,
            CapabilityPolicy,
        ):
            await connection.run_sync(table.__table__.create)

    @asynccontextmanager
    async def scheduler_session():
        async with AsyncSession(engine, expire_on_commit=False) as opened:
            yield opened

    monkeypatch.setattr(scaling_scheduler, "async_session", scheduler_session)
    async with AsyncSession(engine, expire_on_commit=False) as opened:
        opened.add(Cluster(id=1, name="c1", owner_principal_id=ORG_ID))
        await opened.commit()
        yield opened
    await engine.dispose()


async def _stored(session, **values):
    session.add(Model(id=1, owner_principal_id=ORG_ID, **{**SPEC, **values}))
    await session.commit()


async def _state(session):
    statement = select(Model).execution_options(populate_existing=True)
    row = (await session.exec(statement)).one()
    status = row.scaling_status
    await session.commit()
    return row.replicas, (status.run_intent, status.stopped_by) if status else None


async def _update(session, kind=PrincipalType.USER, **fields):
    await routes.update_model(session, _ctx(kind), 1, ModelUpdate(**fields), None)


async def _tick():
    await scaling_scheduler.ScalingScheduler()._sync_scheduled_replicas()


@pytest.mark.asyncio
async def test_a_user_stop_survives_schedule_windows(session):
    await _stored(session, replicas=2, scaling_schedule=_schedule(2))
    await _update(session, **SPEC, scaling_schedule=_schedule(2, paused=True))
    assert await _state(session) == (0, USER_STOP)
    await _tick()
    assert await _state(session) == (0, USER_STOP)

    # Even where the schedule itself no longer says it is paused.
    row = (await session.exec(select(Model))).one()
    row.scaling_schedule = _schedule(2)
    session.add(row)
    await session.commit()
    await _tick()
    assert await _state(session) == (0, USER_STOP)

    await _update(session, **SPEC, scaling_schedule=_schedule(3, paused=False))
    assert await _state(session) == (3, ACTIVE)


@pytest.mark.asyncio
async def test_a_schedule_lifts_the_stop_it_made(session):
    await _stored(session, replicas=2, scaling_schedule=_schedule(0))
    await _tick()
    assert await _state(session) == (0, SCHEDULE_STOP)
    row = (await session.exec(select(Model))).one()
    row.scaling_schedule = _schedule(2)
    session.add(row)
    await session.commit()
    await _tick()
    assert await _state(session) == (2, ACTIVE)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "schedule, expected",
    [
        (None, (0, None)),
        (_schedule(2, enabled=False), (0, None)),
        (_schedule(2), (2, ACTIVE)),
    ],
)
async def test_rows_without_a_status_follow_their_schedule(session, schedule, expected):
    await _stored(session, replicas=0, scaling_schedule=schedule)
    await _tick()
    assert await _state(session) == expected


@pytest.mark.asyncio
async def test_manual_stop_and_start_record_the_user(session):
    await _stored(session, replicas=2)
    await _update(session, **SPEC, replicas=3)
    assert await _state(session) == (3, None)
    await _update(session, **SPEC, replicas=0)
    assert await _state(session) == (0, USER_STOP)
    await _update(session, **SPEC, description="edited")
    assert await _state(session) == (0, USER_STOP)
    await _update(session, **SPEC, replicas=1)
    assert await _state(session) == (1, ACTIVE)


@pytest.mark.asyncio
async def test_a_worker_write_expresses_no_intent(session):
    await _stored(session, replicas=0, scaling_schedule=_schedule(0))
    ctx = _ctx(PrincipalType.SYSTEM)
    session.add(
        ModelInstance(
            name="qwen-1",
            model_id=1,
            model_name=SPEC["name"],
            source=SPEC["source"],
            huggingface_repo_id=SPEC["huggingface_repo_id"],
            cluster_id=SPEC["cluster_id"],
            worker_id=ctx.user.worker.id,
        )
    )
    await session.commit()
    row = (await session.exec(select(Model))).one()
    echo = ModelPublic.model_validate(row).model_dump()
    update = ModelUpdate.model_validate({**echo, "backend_version": "1.0"})
    await routes.update_model(session, ctx, 1, update, None)
    assert await _state(session) == (0, None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fields, expected",
    [
        ({"replicas": 0}, (0, USER_STOP)),
        ({"replicas": 1}, (1, None)),
        ({"scaling_schedule": _schedule(0)}, (0, SCHEDULE_STOP)),
        ({"scaling_schedule": _schedule(2, paused=True)}, (0, USER_STOP)),
    ],
)
async def test_create_records_who_stopped_it(session, fields, expected):
    await routes.create_model(session, _ctx(), ModelCreate(**SPEC, **fields), None)
    assert await _state(session) == expected


@pytest.mark.parametrize(
    "status, previous, replicas, schedule, expected",
    [
        # Repeating a stored zero is not a stop, so an idle deployment that
        # scaled itself to zero stays wakeable.
        (ScalingStatus(), 0, 0, None, ACTIVE),
        (None, 0, 0, None, None),
        # Dropping the schedule leaves its stop to the user.
        (
            ScalingStatus(
                run_intent=SCHEDULE_STOP[0],
                stopped_by=SCHEDULE_STOP[1],
            ),
            0,
            0,
            None,
            USER_STOP,
        ),
        (
            ScalingStatus(run_intent=USER_STOP[0], stopped_by=USER_STOP[1]),
            0,
            0,
            _schedule(0),
            SCHEDULE_STOP,
        ),
    ],
)
def test_status_after_user_write(status, previous, replicas, schedule, expected):
    result = status_after_user_write(
        status, previous_replicas=previous, replicas=replicas, schedule=schedule
    )
    assert (result and (result.run_intent, result.stopped_by)) == expected


@pytest.mark.parametrize("replicas", [0, 1])
def test_saving_a_deployment_lets_it_start_again_at_once(replicas):
    """The edit may have repaired what kept it from starting."""
    status = ScalingStatus(
        wake_backoff_until=datetime.now(timezone.utc),
        wake_failures=3,
        scaled_to_zero_at=datetime.now(timezone.utc),
    )
    result = status_after_user_write(
        status, previous_replicas=replicas, replicas=replicas, schedule=None
    )
    assert (result.wake_backoff_until, result.wake_failures) == (None, 0)
    assert result.scaled_to_zero_at == status.scaled_to_zero_at


def test_a_user_stop_ends_the_wait_for_requests():
    result = status_after_user_write(
        ScalingStatus(wake_deadline_at=datetime.now(timezone.utc)),
        previous_replicas=1,
        replicas=0,
        schedule=None,
    )
    assert (result.run_intent, result.stopped_by) == USER_STOP
    assert result.wake_deadline_at is None


def test_a_deployment_that_is_stopped_or_started_counts_in_full():
    """Places kept empty belong to the target autoscaling had set."""
    status = ScalingStatus(
        displaced=2, roles={"decode": RoleScalingStatus(displaced=1)}
    )
    for after in (
        status_after_scheduled_scale(status, 3),
        status_after_user_write(status, previous_replicas=3, replicas=0, schedule=None),
    ):
        assert (after.displaced, after.roles["decode"].displaced) == (0, 0)


# --- a schedule beside autoscaling is only a floor ---

SCALED = AutoscalingPolicy(enabled=True, min_replicas=0, max_replicas=4)


@pytest.fixture
def with_plugin(monkeypatch):
    monkeypatch.setattr(model_write_hooks, "_is_provided", lambda *_: True)


@pytest.mark.asyncio
@pytest.mark.parametrize("replicas", [0, 1, 4])
@pytest.mark.parametrize("window", [0, 2])
async def test_the_schedule_does_not_set_the_count_of_what_is_autoscaled(
    session, replicas, window
):
    await _stored(
        session,
        replicas=replicas,
        scaling_schedule=_schedule(window),
        autoscaling_policy=SCALED,
    )
    await _tick()
    assert await _state(session) == (replicas, None)


@pytest.mark.asyncio
@pytest.mark.parametrize("policy_paused", [False, True])
@pytest.mark.parametrize("paused", [False, True])
@pytest.mark.parametrize("baseline", [0, 9])
async def test_a_user_stops_and_starts_what_has_a_floor(
    session, with_plugin, baseline, paused, policy_paused
):
    """Neither the baseline nor a pause takes over the count."""
    schedule = _schedule(2, baseline_replicas=baseline, paused=paused)
    fields = {
        "scaling_schedule": schedule,
        "autoscaling_policy": SCALED.model_copy(update={"paused": policy_paused}),
    }
    await _stored(session, replicas=3, **fields)
    await _update(session, **SPEC, **fields, description="edited", replicas=3)
    assert await _state(session) == (3, None)
    await _update(session, **SPEC, replicas=0)
    assert await _state(session) == (0, USER_STOP)
    await _update(session, **SPEC, **fields, replicas=0)
    assert await _state(session) == (0, USER_STOP)
    await _update(session, **SPEC, replicas=1)
    assert await _state(session) == (1, ACTIVE)
    row = (await session.exec(select(Model))).one()
    assert row.scaling_schedule == schedule


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stored, submitted, expected",
    [
        ({"dry_run": True}, {"dry_run": True}, 1),
        ({"dry_run": True}, {}, 1),
        # The form was opened with another count than autoscaling has set since.
        ({}, {"dry_run": True}, 3),
        ({}, {}, 3),
    ],
)
async def test_the_count_is_the_users_while_a_policy_with_a_schedule_is_observed(
    session, with_plugin, stored, submitted, expected
):
    """An open window of 2 and a baseline of 9 have no say in it."""
    schedule = _schedule(2, baseline_replicas=9)
    await _stored(
        session,
        replicas=3,
        scaling_schedule=schedule,
        autoscaling_policy=SCALED.model_copy(update=stored),
    )
    await _update(
        session,
        **SPEC,
        replicas=1,
        scaling_schedule=schedule,
        autoscaling_policy=SCALED.model_copy(update=submitted),
    )
    await _tick()
    assert (await _state(session))[0] == expected


@pytest.mark.asyncio
async def test_a_schedule_hands_what_it_stopped_to_autoscaling(session, with_plugin):
    """So that a window or a request starts it, as nobody stopped it by hand."""
    schedule = _schedule(0)
    await _stored(session, replicas=1, scaling_schedule=schedule)
    await _tick()
    assert await _state(session) == (0, SCHEDULE_STOP)
    await _update(
        session,
        **SPEC,
        replicas=0,
        scaling_schedule=schedule,
        autoscaling_policy=SCALED,
    )
    assert await _state(session) == (0, ACTIVE)
    row = (await session.exec(select(Model))).one()
    assert row.scaling_status.scaled_to_zero_at is not None
    assert stop_code(row) is None


@pytest.mark.asyncio
async def test_a_schedule_takes_over_when_autoscaling_ends(session, with_plugin):
    schedule = _schedule(2)
    await _stored(
        session, replicas=4, scaling_schedule=schedule, autoscaling_policy=SCALED
    )
    off = SCALED.model_copy(update={"enabled": False})
    await _update(
        session,
        **SPEC,
        replicas=4,
        scaling_schedule=schedule,
        autoscaling_policy=off,
    )
    assert await _state(session) == (2, ACTIVE)


@pytest.mark.parametrize("policy, replicas", [(None, 0), (SCALED, 3)])
def test_a_revision_keeps_the_count_the_schedule_does_not_own(policy, replicas):
    """Going back to it would stop the deployment otherwise."""
    row = Model(
        **SPEC,
        replicas=3,
        autoscaling_policy=policy,
        scaling_schedule=_schedule(2, baseline_replicas=0),
    )
    assert deployment_spec(row)["replicas"] == replicas


# --- what was reached ---


@pytest.mark.parametrize(
    "replicas, prefill, decode, expected",
    [
        (1, 2, 4, {"prefill": 2, "decode": 4}),
        (1, 3, 1, {"prefill": 2, "decode": 1}),
        (1, 2, None, {"prefill": 2}),
        (0, 2, 4, None),
    ],
)
def test_what_was_reached_is_lowered_for_each_role(replicas, prefill, decode, expected):
    counts = {"prefill": prefill, "decode": decode}
    roles = [RoleSpec(name=n, replicas=c) for n, c in counts.items() if c]
    status = ScalingStatus(reached_replicas={"prefill": 2, "decode": 4})
    after = with_reached_within(status, replicas, roles)
    assert after.reached_replicas == expected
    assert (after is status) == (expected == status.reached_replicas)


def test_nothing_is_recorded_where_nothing_was():
    assert with_reached_within(None, 0, None) is None
    status = ScalingStatus()
    assert with_reached_within(status, 0, None) is status


async def _reached(session):
    statement = select(Model).execution_options(populate_existing=True)
    status = (await session.exec(statement)).one().scaling_status
    await session.commit()
    return status.reached_replicas


@pytest.mark.asyncio
@pytest.mark.parametrize("lower, left", [(0, None), (1, {"*": 1})])
async def test_a_number_that_was_lower_for_a_moment_was_not_reached(
    session, lower, left
):
    """Nobody but the write itself sees it, if it is raised again right away."""
    await _stored(
        session, replicas=3, scaling_status=ScalingStatus(reached_replicas={"*": 3})
    )
    await _update(session, **SPEC, description="edited")
    await _update(session, **SPEC, replicas=3)
    assert await _reached(session) == {"*": 3}
    await _update(session, **SPEC, replicas=lower)
    assert await _reached(session) == left
    await _update(session, **SPEC, replicas=3)
    assert await _reached(session) == left


@pytest.mark.asyncio
async def test_a_schedule_that_lowers_the_number_lowers_what_was_reached(session):
    await _stored(
        session,
        replicas=3,
        scaling_schedule=_schedule(1),
        scaling_status=ScalingStatus(reached_replicas={"*": 3}),
    )
    await _tick()
    assert await _reached(session) == {"*": 1}
    await _update(session, **SPEC, scaling_schedule=_schedule(3))
    assert (await _state(session))[0] == 3
    assert await _reached(session) == {"*": 1}
    await _update(session, **SPEC, scaling_schedule=_schedule(3, paused=True))
    assert await _reached(session) is None


@pytest.mark.asyncio
async def test_fewer_replicas_of_a_role_lower_what_it_reached(session, monkeypatch):
    """Whether the deployment is to run is not decided by it."""
    monkeypatch.setattr(routes, "validate_model_in", AsyncMock(return_value={}))

    def roles(decode):
        return [
            RoleSpec(name="prefill", replicas=2),
            RoleSpec(name="decode", replicas=decode),
        ]

    reached = {"prefill": 2, "decode": 4}
    await _stored(
        session,
        roles=roles(4),
        scaling_status=ScalingStatus(
            run_intent=USER_STOP[0],
            stopped_by=USER_STOP[1],
            reached_replicas=reached,
        ),
    )
    await _update(session, **SPEC, roles=roles(4))
    assert await _reached(session) == reached
    await _update(session, **SPEC, roles=roles(1))
    await _update(session, **SPEC, roles=roles(4))
    assert await _reached(session) == {"prefill": 2, "decode": 1}
    assert await _state(session) == (1, USER_STOP)


@pytest.mark.asyncio
async def test_the_count_a_user_sets_lowers_what_was_reached_while_only_observed(
    session, with_plugin
):
    await _stored(
        session,
        replicas=3,
        autoscaling_policy=SCALED.model_copy(update={"dry_run": True}),
        scaling_status=ScalingStatus(reached_replicas={"*": 3}),
    )
    await _update(session, **SPEC, replicas=1)
    assert await _reached(session) == {"*": 1}


@pytest.mark.asyncio
async def test_an_import_over_a_stopped_deployment_has_reached_nothing(session):
    """Whatever the row still says: it is stopped, so nothing runs."""
    await _stored(
        session,
        replicas=0,
        scaling_status=ScalingStatus(
            run_intent=USER_STOP[0],
            stopped_by=USER_STOP[1],
            reached_replicas={"*": 3},
        ),
    )
    content = (
        "- name: qwen\n  source: huggingface\n  huggingface_repo_id: org/qwen\n"
        "  backend: custom\n  replicas: 3\n"
    )
    result = await routes.import_models(
        session,
        _ctx(),
        DeploymentImportRequest(content=content, cluster_id=1, overwrite=["qwen"]),
        SimpleNamespace(
            app=SimpleNamespace(state=SimpleNamespace(plugin_contexts={})), headers={}
        ),
    )
    assert result.valid
    assert (await _state(session))[0] == 3
    assert await _reached(session) is None
