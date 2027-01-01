"""Who may change a replica count, and against what."""

import ast
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

import gpustack
from gpustack.schemas.models import (
    AutoscalingPolicy,
    Model,
    ModelUpdate,
    RoleSpec,
    ScalingRunIntentEnum,
    ScalingSchedule,
    ScalingScheduleRule,
    ScalingStatus,
    ScalingStoppedByEnum,
)
from gpustack.server.replicas.replica_writer import (
    ReplicaSource,
    effective_min_replicas,
    outranked_by,
    schedule_floor,
    write_replicas,
)

NOW = datetime(2026, 7, 16, 10, tzinfo=timezone.utc)
ZERO, LOAD, START, GUARANTEE, USER = ReplicaSource
STOPPED = ScalingStatus(
    run_intent=ScalingRunIntentEnum.STOPPED, stopped_by=ScalingStoppedByEnum.USER
)
ASLEEP = ScalingStatus(
    run_intent=ScalingRunIntentEnum.SLEEP_HELD, stopped_by=ScalingStoppedByEnum.USER
)
SCHEDULED_OFF = ScalingStatus(
    run_intent=ScalingRunIntentEnum.STOPPED, stopped_by=ScalingStoppedByEnum.SCHEDULE
)
STARTING = ScalingStatus(wake_deadline_at=NOW + timedelta(minutes=5))


def _policy(minimum=0, **fields):
    return AutoscalingPolicy(
        **{"enabled": True, "min_replicas": minimum, "max_replicas": 8, **fields}
    )


def _edit(values):
    return ModelUpdate(
        name="m", source="huggingface", huggingface_repo_id="org/m", **values
    )


def _model(replicas, policy=None, status=None, **fields):
    return Model(
        id=1,
        name="m",
        source="huggingface",
        huggingface_repo_id="org/m",
        replicas=replicas,
        autoscaling_policy=policy,
        scaling_status=status,
        **fields,
    )


def _group(prefill, decode, **fields):
    policy = _policy(
        None,
        role_policies={"prefill": {"min_replicas": 2}, "decode": {}},
        **fields,
    )
    return _model(1, policy, roles=_roles(prefill, decode))


def _roles(prefill, decode, router=1):
    counts = {"prefill": prefill, "decode": decode, "router": router}
    return [RoleSpec(name=name, replicas=count) for name, count in counts.items()]


@pytest.mark.parametrize(
    "model, source, replicas, winner",
    [
        # Only a user lifts what a user stopped or put to sleep.
        *[
            (_model(0, _policy(1), status), source, 1, USER)
            for status in (STOPPED, ASLEEP)
            for source in (LOAD, START, GUARANTEE)
        ],
        (_model(0, _policy(1), STOPPED), USER, 1, None),
        (_model(0, None, SCHEDULED_OFF), GUARANTEE, 1, None),
        # The minimum holds against the load and against idleness, not against a
        # user, a start that failed or a schedule that owns the count.
        (_model(3, _policy(2)), LOAD, 1, GUARANTEE),
        (_model(3, _policy(2)), LOAD, 2, None),
        (_model(1, _policy(1)), ZERO, 0, GUARANTEE),
        (_model(1, _policy(None)), ZERO, 0, GUARANTEE),
        (_model(1, _policy(1)), START, 0, None),
        (_model(1, _policy(1)), USER, 0, None),
        (_model(3), GUARANTEE, 0, None),
        # What is below its minimum may come closer, and not go further away.
        (_model(1, _policy(4)), LOAD, 2, None),
        (_model(3, _policy(4)), LOAD, 2, GUARANTEE),
        # Load alone starts nothing, and what is being started is not idle.
        (_model(0, _policy(0)), LOAD, 1, START),
        (_model(0, _policy(0)), START, 1, None),
        (_model(1, _policy(0), STARTING), ZERO, 0, START),
        (_model(1, _policy(0), STARTING), START, 0, None),
        (_model(1, _policy(0)), ZERO, 0, None),
    ],
)
def test_what_counts_for_more_wins(model, source, replicas, winner):
    assert outranked_by(model, source, {"replicas": replicas}, NOW) == winner


@pytest.mark.parametrize(
    "roles, winner",
    [((2, 3), None), ((1, 3), GUARANTEE), ((3, 1), None), ((1, 1), GUARANTEE)],
)
def test_each_role_keeps_its_own_minimum(roles, winner):
    changes = {"roles": _roles(*roles)}
    assert outranked_by(_group(3, 3), LOAD, changes, NOW) == winner


@pytest.mark.parametrize("whole, winner", [(True, None), (False, GUARANTEE)])
def test_a_group_goes_to_zero_only_as_a_whole(whole, winner):
    group = _group(2, 1, allow_group_scale_to_zero=whole)
    assert outranked_by(group, ZERO, {"replicas": 0}, NOW) == winner


def test_a_policy_that_is_off_guarantees_nothing():
    model = _model(2, _policy(2, enabled=False))
    assert effective_min_replicas(model, None, NOW) == 0


def _window(replicas, baseline=0, **fields):
    """A window from 9 to 18 o'clock."""
    rule = ScalingScheduleRule(
        start_cron="0 9 * * *", duration_seconds=9 * 3600, replicas=replicas
    )
    return ScalingSchedule(
        **{"enabled": True, "baseline_replicas": baseline, "rules": [rule], **fields}
    )


@pytest.mark.parametrize(
    "minimum, schedule, hour, policy, floor, least",
    [
        (0, _window(2), 10, {}, 2, 2),
        (0, _window(2), 8, {}, None, 0),
        (0, _window(2), 18, {}, None, 0),
        (3, _window(2), 10, {}, 2, 3),
        (1, _window(0), 10, {}, None, 1),
        # The baseline is what the schedule would do on its own.
        (0, _window(2, baseline=5), 8, {}, None, 0),
        (1, _window(2, baseline=5), 10, {}, 2, 2),
        # Rows are only checked when they are saved.
        (0, _window(9), 10, {}, 8, 8),
        (0, _window(2, paused=True), 10, {}, None, 0),
        (0, _window(2, enabled=False), 10, {}, None, 0),
        (0, _window(2), 10, {"paused": True}, None, 0),
        # On its own a schedule sets the count and is no floor.
        (0, _window(2), 10, {"enabled": False}, None, 0),
        (0, None, 10, {}, None, 0),
    ],
)
def test_a_schedule_beside_autoscaling_is_a_floor(
    monkeypatch, minimum, schedule, hour, policy, floor, least
):
    monkeypatch.setattr("gpustack.envs.TIMEZONE", "UTC")
    model = _model(1, _policy(minimum, **policy), scaling_schedule=schedule)
    now = NOW.replace(hour=hour)
    assert schedule_floor(model, now) == floor
    assert effective_min_replicas(model, None, now) == least


def test_a_floor_that_is_only_observed_is_not_carried_out(monkeypatch):
    monkeypatch.setattr("gpustack.envs.TIMEZONE", "UTC")
    model = _model(2, _policy(1, dry_run=True), scaling_schedule=_window(2))
    assert schedule_floor(model, NOW) is None
    assert schedule_floor(model, NOW, observed=True) == 2
    assert effective_min_replicas(model, None, NOW) == 0


@pytest.mark.parametrize("source", list(ReplicaSource))
def test_only_a_user_sets_the_count_of_what_is_only_observed(source):
    model = _model(2, _policy(0, dry_run=True))
    winner = None if source == USER else USER
    assert outranked_by(model, source, {"replicas": 3}, NOW) == winner
    assert outranked_by(model, source, {"scaling_status": None}, NOW) is None


@pytest.mark.parametrize("status", [STOPPED, ASLEEP])
def test_what_a_user_stopped_has_no_floor(monkeypatch, status):
    monkeypatch.setattr("gpustack.envs.TIMEZONE", "UTC")
    model = _model(0, _policy(0), status, scaling_schedule=_window(2))
    assert schedule_floor(model, NOW) is None


@pytest.mark.parametrize(
    "status, floor",
    [
        (None, None),
        (ScalingStatus(), None),
        (SCHEDULED_OFF, None),
        (ScalingStatus(scaled_to_zero_at=NOW), 2),
    ],
)
def test_at_zero_only_what_rests_there_has_a_floor(monkeypatch, status, floor):
    monkeypatch.setattr("gpustack.envs.TIMEZONE", "UTC")
    model = _model(0, _policy(0), status, scaling_schedule=_window(2))
    assert schedule_floor(model, NOW) == floor
    assert effective_min_replicas(model, None, NOW) == (floor or 0)


@pytest.mark.parametrize(
    "status, source, before, after, winner",
    [
        (None, LOAD, 3, 2, None),
        (None, LOAD, 2, 1, GUARANTEE),
        (None, ZERO, 1, 0, GUARANTEE),
        (None, USER, 2, 0, None),
        (STOPPED, GUARANTEE, 0, 2, USER),
        (ASLEEP, GUARANTEE, 0, 2, USER),
        (None, GUARANTEE, 0, 2, None),
    ],
)
def test_the_floor_holds_against_all_but_a_user(
    monkeypatch, status, source, before, after, winner
):
    monkeypatch.setattr("gpustack.envs.TIMEZONE", "UTC")
    model = _model(before, _policy(0), status, scaling_schedule=_window(2))
    assert outranked_by(model, source, {"replicas": after}, NOW) == winner


@pytest.mark.asyncio
async def test_counts_and_status_are_one_write_or_none():
    service = MagicMock(update=AsyncMock())
    changes = {"replicas": 0, "scaling_status": ScalingStatus(scaled_to_zero_at=NOW)}
    model = _model(1, _policy(1))
    assert not await write_replicas(service, model, ZERO, changes, NOW)
    service.update.assert_not_awaited()
    model = _model(1, _policy(0))
    assert await write_replicas(service, model, ZERO, changes, NOW)
    service.update.assert_awaited_once_with(model, changes, auto_commit=False)


@pytest.mark.asyncio
async def test_a_status_alone_is_not_held_against_anybody():
    service = MagicMock(update=AsyncMock())
    changes = {"scaling_status": STOPPED}
    assert await write_replicas(service, _model(0, None, STOPPED), LOAD, changes, NOW)


@pytest.mark.asyncio
@pytest.mark.parametrize("after, allowed", [(1, False), (2, True)])
async def test_automatic_writer_checks_the_floor_for_a_model_edit(after, allowed):
    service = MagicMock(update=AsyncMock())
    model = _model(3, _policy(2))
    changes = _edit({"replicas": after})
    assert await write_replicas(service, model, LOAD, changes, NOW) is allowed
    if allowed:
        service.update.assert_awaited_once_with(model, changes, auto_commit=False)
    else:
        service.update.assert_not_awaited()


def test_no_other_code_writes_a_stored_count():
    """Neither ``x.update(row, {"replicas": …})`` nor ``model.replicas = …``."""
    package = Path(gpustack.__file__).parent
    found = []
    for folder in ("server", "scheduler", "routes"):
        for path in (package / folder).rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text())):
                if (
                    isinstance(node, ast.Call)
                    and getattr(node.func, "attr", None) == "update"
                    and len(node.args) > 1
                    and isinstance(node.args[1], ast.Dict)
                    and {getattr(key, "value", None) for key in node.args[1].keys}
                    & {"replicas", "roles"}
                ):
                    found.append(f"{path.name}:{node.lineno}")
                if isinstance(node, ast.Assign) and any(
                    ast.unparse(target) == "model.replicas" for target in node.targets
                ):
                    found.append(f"{path.name}:{node.lineno}")
    assert found == []


@pytest.mark.asyncio
@pytest.mark.parametrize("submitted", [dict, _edit])
@pytest.mark.parametrize(
    "before, after, expected",
    [
        (3, 3, {"*": 3}),
        (3, 4, {"*": 3}),
        (3, 1, {"*": 1}),
        (3, 0, None),
        # It cannot have run what it was not asked for.
        (0, 3, None),
        (1, 3, {"*": 1}),
    ],
)
async def test_what_was_reached_is_never_more_than_what_is_asked_for(
    submitted, before, after, expected
):
    service = MagicMock(update=AsyncMock())
    model = _model(before, status=ScalingStatus(reached_replicas={"*": 3}))
    await write_replicas(service, model, USER, submitted({"replicas": after}), NOW)
    written = service.update.await_args.args[1]
    status = written.get("scaling_status") if isinstance(written, dict) else None
    assert (status or model.scaling_status).reached_replicas == expected


@pytest.mark.asyncio
async def test_a_role_that_autoscaling_lowers_has_reached_less():
    roles = [RoleSpec(name=n, replicas=c) for n, c in (("prefill", 2), ("decode", 4))]
    status = ScalingStatus(reached_replicas={"prefill": 2, "decode": 4})
    policy = _policy(role_policies={"decode": {"min_replicas": 1, "max_replicas": 4}})
    model = _model(1, policy, status, roles=roles)
    lower = [roles[0], roles[1].model_copy(update={"replicas": 1})]
    recorded = status.model_copy(update={"last_reason_code": "LOW_LOAD"})
    service = MagicMock(update=AsyncMock())
    changes = {"roles": lower, "scaling_status": recorded}
    assert await write_replicas(service, model, LOAD, changes, NOW)
    written = service.update.await_args.args[1]["scaling_status"]
    assert written.reached_replicas == {"prefill": 2, "decode": 1}
    assert written.last_reason_code == "LOW_LOAD"
