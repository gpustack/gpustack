"""Idle replicas that sleep in their containers instead of stopping, on real rows."""

import asyncio
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, create_autospec

import aiohttp
import pytest
from sqlmodel import select

from gpustack.monitoring.gateway_load import (
    UNAVAILABLE,
    GatewayLoad,
    GatewayLoadStatus,
)
from gpustack.routes import models as model_routes
from gpustack.schemas.models import (
    AutoscalingPolicy,
    AutoscalingSleep,
    ComputedResourceClaim,
    Model,
    ModelInstance,
    ModelInstanceLifecycleRequest,
    ModelInstanceLifecycleResult,
    ModelInstanceSleepStatus,
    ModelUpdate,
    RoleSpec,
    ScalingRunIntentEnum,
    ScalingSchedule,
    ScalingScheduleRule,
    ScalingStatus,
    ScalingStoppedByEnum,
    SleepPhaseEnum,
    SleepReasonEnum,
)
from gpustack.schemas.principals import PrincipalType
from gpustack.server import (
    controllers,
    engine_sleep,
    leadership,
    replica_drain_ops,
    scaling_scheduler,
    sleep_reconcile,
)
from gpustack.server.coordinator.base import Coordinator
from gpustack.server.replica_drain import ReplicaLoad
from gpustack.server.services import ModelInstanceService, ModelService
from gpustack.utils.engine_sleep import (
    POOL_OBSTACLE_ADAPTERS,
    POOL_OBSTACLE_POD_MEMORY,
    POOL_OBSTACLE_START,
    POOL_OBSTACLE_WAKING,
    POOL_SLEEP_ADAPTER,
    SLEEP_CONTROL_MIDDLEWARE,
    pool_sleep_failed,
    pool_sleep_refused,
)
from gpustack.utils.model_instance_workers import model_instance_endpoints
from tests.server.test_replica_drain import (  # noqa: F401
    BUSY,
    IDLE,
    State,
    _backdate,
    _deploy,
    _idle_zero,
    _instances,
    every_reading_counts,
    loads,
    session,
)

SLEEPY = AutoscalingPolicy(
    enabled=True,
    min_replicas=0,
    max_replicas=4,
    sleep=AutoscalingSleep(enabled=True, max_warm_cache_replicas=2),
)
STARTED_FOR_SLEEP = [
    "--enable-sleep-mode",
    "--middleware",
    SLEEP_CONTROL_MIDDLEWARE,
]


class Keeper:
    """Keeps every idle replica except those promised to someone."""

    def __init__(self):
        self.promised = set()

    async def may_keep(self, session, model, instance_ids):  # noqa: F811
        return [i for i in instance_ids if i not in self.promised]

    async def may_return(self, session, instance_ids):  # noqa: F811
        return [i for i in instance_ids if i not in self.promised]


@pytest.fixture
def keeper():
    installed = Keeper()
    engine_sleep.install_keeper(installed)
    yield installed
    engine_sleep.install_keeper(None)


@pytest.fixture
def driven(monkeypatch):
    """The instances the driver was asked to see to, without asking Workers."""
    seen = []
    monkeypatch.setattr(
        engine_sleep.driver, "ensure", lambda rows: seen.extend(r.id for r in rows)
    )
    return seen


async def _sleepy(
    session, states, *, replicas, policy=SLEEPY, recorded=True  # noqa: F811
):
    model = await _deploy(
        session,
        states,
        replicas=replicas,
        policy=policy,
        injected_backend_parameters=STARTED_FOR_SLEEP,
    )
    if recorded:
        await sleep_reconcile._record_launch_spec(
            session, model, list((await _instances(session)).values())
        )
    return model


async def _asleep(
    session, ids, *, minutes_ago=0, phase=SleepPhaseEnum.ASLEEP, **kw  # noqa: F811
):
    rows = await _instances(session)
    for index, instance_id in enumerate(ids):
        slept = datetime.now(timezone.utc) - timedelta(minutes=minutes_ago + index)
        row = rows[instance_id]
        row.state = State.SLEEPING
        row.sleep_status = ModelInstanceSleepStatus(
            phase=phase, current_level="L1", last_slept_at=slept, **kw
        )
        session.add(row)
    await session.commit()


async def _scale_down_to_one(session, loads):  # noqa: F811
    """Two replicas, the second drained and found idle."""
    model = await _sleepy(session, [State.RUNNING, State.RUNNING], replicas=1)
    loads.update({1: BUSY, 2: IDLE})
    await controllers.sync_replicas(session, model)
    await _backdate(session, 60)
    for _ in range(3):
        await controllers.sync_replicas(session, model)
    return model


async def _set(session, *, replicas, status):  # noqa: F811
    model = await controllers.Model.one_by_id(session, 1)
    model.replicas = replicas
    model.scaling_status = status
    session.add(model)
    await session.commit()
    return model


HELD = ScalingStatus(
    run_intent=ScalingRunIntentEnum.SLEEP_HELD,
    stopped_by=ScalingStoppedByEnum.USER,
    pre_sleep_desired=4,
)


@pytest.mark.asyncio
async def test_an_idle_replica_sleeps_instead_of_stopping(
    session, loads, every_reading_counts, keeper, driven  # noqa: F811
):
    await _scale_down_to_one(session, loads)
    instances = await _instances(session)
    assert set(instances) == {1, 2}
    resting = instances[2]
    assert resting.state == State.SLEEPING and resting.draining_since is None
    assert resting.sleep_status.phase == SleepPhaseEnum.FALLING_ASLEEP
    assert resting.sleep_status.reason == SleepReasonEnum.WARM_CACHE
    assert resting.sleep_status.max_level == "L1"
    assert 2 in driven
    # It no longer takes requests.
    assert controllers._gateway_registrable_instances(
        await controllers.Model.one_by_id(session, 1), list(instances.values())
    ) == [instances[1]]


@pytest.mark.asyncio
@pytest.mark.parametrize("why", ["no keeper", "sleep off", "not started for it"])
async def test_without_everything_it_needs_a_replica_stops_as_before(
    session, loads, every_reading_counts, driven, monkeypatch, why  # noqa: F811
):
    if why != "no keeper":
        engine_sleep.install_keeper(Keeper())
    policy = SLEEPY
    if why == "sleep off":
        policy = AutoscalingPolicy(enabled=True, min_replicas=0, max_replicas=4)
    model = await _deploy(
        session,
        [State.RUNNING, State.RUNNING],
        replicas=1,
        policy=policy,
        injected_backend_parameters=(
            [] if why == "not started for it" else STARTED_FOR_SLEEP
        ),
    )
    await sleep_reconcile._record_launch_spec(
        session, model, list((await _instances(session)).values())
    )
    loads.update({1: BUSY, 2: IDLE})
    try:
        await controllers.sync_replicas(session, model)
        await _backdate(session, 60)
        for _ in range(3):
            await controllers.sync_replicas(session, model)
    finally:
        engine_sleep.install_keeper(None)
    assert set(await _instances(session)) == {1}
    assert driven == []


@pytest.mark.asyncio
async def test_a_replica_promised_to_another_deployment_stops(
    session, loads, every_reading_counts, keeper, driven  # noqa: F811
):
    keeper.promised.add(2)
    await _scale_down_to_one(session, loads)
    assert set(await _instances(session)) == {1}


@pytest.mark.asyncio
async def test_a_replica_that_drained_until_its_timeout_stops(
    session, loads, keeper, driven  # noqa: F811
):
    """Its requests may have been cut; only one proven idle may sleep."""
    model = await _sleepy(session, [State.RUNNING, State.RUNNING], replicas=1)
    loads.update({1: BUSY, 2: None})
    await controllers.sync_replicas(session, model)
    await _backdate(session, 3600)
    await controllers.sync_replicas(session, model)
    instances = await _instances(session)
    assert len(instances) == 1
    assert all(i.state == State.RUNNING for i in instances.values())


@pytest.mark.asyncio
async def test_a_sleeper_is_woken_before_anything_is_created(
    session, loads, keeper, driven  # noqa: F811
):
    model = await _sleepy(
        session, [State.RUNNING, State.RUNNING, State.RUNNING], replicas=1
    )
    await _asleep(session, [2, 3], minutes_ago=5)
    model.replicas = 2
    session.add(model)
    await session.commit()
    await controllers.sync_replicas(session, model)

    instances = await _instances(session)
    assert set(instances) == {1, 2, 3}, "nothing new is created"
    waking = [
        i
        for i in instances.values()
        if i.sleep_status and i.sleep_status.phase == SleepPhaseEnum.WAKING
    ]
    assert len(waking) == 1, "only as many as are missing"
    # The one back the fastest: L1 and most recently asleep.
    assert waking[0].id == 2
    assert instances[3].sleep_status.phase == SleepPhaseEnum.ASLEEP

    # A waking replica fills its place: the next pass changes nothing.
    await controllers.sync_replicas(session, model)
    assert set(await _instances(session)) == {1, 2, 3}


@pytest.mark.asyncio
async def test_held_sleepers_are_woken_first(
    session, loads, keeper, driven  # noqa: F811
):  # noqa: F811
    model = await _sleepy(
        session, [State.RUNNING, State.RUNNING, State.RUNNING], replicas=1
    )
    await _asleep(session, [2])
    await _asleep(session, [3], minutes_ago=60, reason=SleepReasonEnum.HELD)
    model.replicas = 2
    session.add(model)
    await session.commit()
    await controllers.sync_replicas(session, model)
    instances = await _instances(session)
    assert instances[3].sleep_status.phase == SleepPhaseEnum.WAKING
    assert instances[2].sleep_status.phase == SleepPhaseEnum.ASLEEP


@pytest.mark.asyncio
async def test_a_sleeper_on_a_worker_that_is_away_is_not_counted_on(
    session, loads, keeper, driven  # noqa: F811
):
    model = await _sleepy(session, [State.RUNNING, State.RUNNING], replicas=1)
    await _asleep(session, [2])
    worker = await controllers.Worker.one_by_id(session, 1)
    worker.state = "not_ready"
    session.add(worker)
    model.replicas = 2
    session.add(model)
    await session.commit()
    await controllers.sync_replicas(session, model)
    instances = await _instances(session)
    assert instances[2].sleep_status.phase == SleepPhaseEnum.ASLEEP
    assert len(instances) == 3 and instances[3].state == State.PENDING


@pytest.fixture
def clock(monkeypatch):
    """The time engine_sleep goes by, moved by hand."""
    now = SimpleNamespace(seconds=1000.0)
    monkeypatch.setattr(engine_sleep, "_unreachable_since", {})
    monkeypatch.setattr(
        engine_sleep, "time", SimpleNamespace(monotonic=lambda: now.seconds)
    )
    return now


async def _worker_becomes(session, state):  # noqa: F811
    """The Worker's state changes, as the round that probes Workers sees it."""
    worker = await controllers.Worker.one_by_id(session, 1)
    worker.state = state
    session.add(worker)
    await session.commit()
    engine_sleep.note_workers([worker])


async def _needs_its_sleeper(session):  # noqa: F811
    """A deployment that rested at zero and gets a request."""
    model = await _sleepy(session, [State.RUNNING], replicas=1)
    await _asleep(session, [1])
    return model


@pytest.mark.asyncio
async def test_a_sleeper_is_waited_for_while_its_worker_restarts(
    session, loads, keeper, driven, clock  # noqa: F811
):
    model = await _needs_its_sleeper(session)
    await _worker_becomes(session, "unreachable")
    for _ in range(3):
        clock.seconds += 15
        assert await controllers.sync_replicas(session, model) == 3
        instances = await _instances(session)
        assert set(instances) == {1}, "no replica is created meanwhile"
        assert instances[1].sleep_status.phase == SleepPhaseEnum.ASLEEP

    await _worker_becomes(session, "ready")
    assert await controllers.sync_replicas(session, model) is None
    instances = await _instances(session)
    assert set(instances) == {1}
    assert instances[1].sleep_status.phase == SleepPhaseEnum.WAKING


@pytest.mark.asyncio
async def test_a_worker_that_stays_away_is_not_waited_for(
    session, loads, keeper, driven, clock  # noqa: F811
):
    model = await _needs_its_sleeper(session)
    await _worker_becomes(session, "unreachable")
    clock.seconds += 59
    await controllers.sync_replicas(session, model)
    assert set(await _instances(session)) == {1}

    clock.seconds += 1
    assert await controllers.sync_replicas(session, model) is None
    instances = await _instances(session)
    assert len(instances) == 2 and instances[2].state == State.PENDING


@pytest.mark.asyncio
async def test_only_the_places_of_sleepers_are_kept_for_them(
    session, loads, keeper, driven, clock  # noqa: F811
):
    model = await _needs_its_sleeper(session)
    model.replicas = 3
    session.add(model)
    await session.commit()
    await _worker_becomes(session, "unreachable")
    for _ in range(2):
        await controllers.sync_replicas(session, model)
    assert set(await _instances(session)) == {1, 2, 3}


@pytest.mark.asyncio
async def test_a_resting_deployment_does_not_look_out_for_its_worker(
    session, loads, keeper, driven, clock  # noqa: F811
):
    model = await _sleepy(session, [State.RUNNING, State.RUNNING], replicas=1)
    await _asleep(session, [2])
    await _worker_becomes(session, "unreachable")
    assert await controllers.sync_replicas(session, model) is None
    assert set(await _instances(session)) == {1, 2}


def test_each_outage_of_a_worker_is_timed_by_itself(clock):
    away, back = (
        SimpleNamespace(id=1, state=state) for state in ("unreachable", "ready")
    )
    engine_sleep.note_workers([away])
    clock.seconds += 100
    engine_sleep.note_workers([away])
    assert engine_sleep._unreachable_since == {1: 1000.0}
    engine_sleep.note_workers([back])
    engine_sleep.note_workers([away])
    assert engine_sleep._unreachable_since == {1: 1100.0}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    ["backend_parameters", "backend_version", "restart", "sleep off", "user stop"],
)
async def test_sleepers_go_when_they_could_not_be_used_again(
    session, loads, keeper, driven, change  # noqa: F811
):
    model = await _sleepy(session, [State.RUNNING, State.RUNNING], replicas=1)
    await _asleep(session, [2])
    if change == "backend_parameters":
        model.backend_parameters = ["--max-model-len=4096"]
    elif change == "backend_version":
        for row in (await _instances(session)).values():
            row.backend_version = "0.20.0"
            session.add(row)
        model.backend_version = "0.30.0"
    elif change == "restart":
        model.restarting_since = datetime.now(timezone.utc)
    elif change == "sleep off":
        model.autoscaling_policy = AutoscalingPolicy(
            enabled=True, min_replicas=0, max_replicas=4
        )
    else:
        model.replicas = 0
        model.scaling_status = ScalingStatus(
            run_intent=ScalingRunIntentEnum.STOPPED,
            stopped_by=ScalingStoppedByEnum.USER,
        )
    session.add(model)
    await session.commit()
    await controllers.sync_replicas(session, model)
    assert 2 not in await _instances(session)


@pytest.mark.asyncio
async def test_an_unpinned_version_that_was_recorded_changes_nothing(
    session, loads, keeper, driven  # noqa: F811
):
    model = await _sleepy(session, [State.RUNNING, State.RUNNING], replicas=1)
    await _asleep(session, [2])
    model.backend_version = "0.30.0"
    session.add(model)
    rows = await _instances(session)
    for row in rows.values():
        row.backend_version = "0.30.0"
        session.add(row)
    await session.commit()
    await controllers.sync_replicas(session, model)
    assert 2 in await _instances(session)


@pytest.mark.asyncio
async def test_a_sleeper_whose_container_is_gone_is_removed(
    session, loads, keeper, driven  # noqa: F811
):
    model = await _sleepy(session, [State.RUNNING, State.RUNNING], replicas=1)
    await _asleep(session, [2])
    row = (await _instances(session))[2]
    row.state = State.ERROR
    session.add(row)
    await session.commit()
    await controllers.sync_replicas(session, model)
    assert 2 not in await _instances(session)


@pytest.mark.asyncio
async def test_only_so_many_sleep_and_the_oldest_go_first(
    session, loads, keeper, driven  # noqa: F811
):
    model = await _sleepy(session, [State.RUNNING] * 5, replicas=1)
    await _asleep(session, [2, 3, 4], minutes_ago=1)
    await _asleep(session, [5], minutes_ago=0, reason=SleepReasonEnum.HELD)
    await controllers.sync_replicas(session, model)
    # Slept 0, 1, 2 and 3 minutes ago; a deployment nobody holds keeps two.
    assert set(await _instances(session)) == {1, 2, 5}


@pytest.mark.asyncio
async def test_an_idle_deployment_at_zero_keeps_its_engines_asleep(
    session, loads, every_reading_counts, keeper, driven  # noqa: F811
):
    model = await _sleepy(session, [State.RUNNING], replicas=1)
    _idle_zero(model)
    await session.commit()
    loads[1] = IDLE
    assert await controllers.sync_replicas(session, model) > 0
    await _backdate(session, 60)
    for _ in range(3):
        await controllers.sync_replicas(session, model)
    instances = await _instances(session)
    assert set(instances) == {1}
    assert instances[1].state == State.SLEEPING
    assert instances[1].draining_since is None
    assert await controllers.sync_replicas(session, model) is None
    assert set(await _instances(session)) == {1}


@pytest.mark.asyncio
async def test_a_schedule_stop_lets_engines_sleep(
    session, loads, every_reading_counts, keeper, driven  # noqa: F811
):
    model = await _sleepy(session, [State.RUNNING], replicas=0)
    model.scaling_status = ScalingStatus(
        run_intent=ScalingRunIntentEnum.STOPPED,
        stopped_by=ScalingStoppedByEnum.SCHEDULE,
    )
    await session.commit()
    loads[1] = IDLE
    for _ in range(3):
        await controllers.sync_replicas(session, model)
    await _backdate(session, 60)
    for _ in range(3):
        await controllers.sync_replicas(session, model)
    assert (await _instances(session))[1].state == State.SLEEPING


@pytest.mark.asyncio
async def test_a_sleeper_being_woken_is_not_taken_for_its_devices(
    session, loads, keeper, driven  # noqa: F811
):
    model = await _sleepy(session, [State.RUNNING] * 3, replicas=1)
    await _asleep(session, [2])
    await _asleep(session, [3], phase=SleepPhaseEnum.WAKING)
    removed = await engine_sleep.remove_resting(session, [2, 3], "test")
    assert removed == [2]
    instances = await _instances(session)
    assert 2 not in instances
    assert instances[3].sleep_status.phase == SleepPhaseEnum.WAKING
    del model


@pytest.mark.asyncio
async def test_a_sleeper_taken_for_its_devices_cannot_be_woken(
    session, loads, keeper, driven  # noqa: F811
):
    model = await _sleepy(session, [State.RUNNING] * 2, replicas=1)
    await _asleep(session, [2])
    stale = list((await _instances(session)).values())
    row = stale[1]
    row.draining_since = datetime.now(timezone.utc)
    session.add(row)
    await session.commit()
    woken = await engine_sleep.wake(session, model, stale, 1)
    assert woken == []


def _request(action):
    return ModelInstanceLifecycleRequest(action=action, sleep_level="L1")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "phase, result, state, kept",
    [
        (
            SleepPhaseEnum.FALLING_ASLEEP,
            ModelInstanceLifecycleResult(
                outcome="asleep",
                sleep_level="L2",
                residual_vram_bytes=3,
                locked_ram_bytes=0,
            ),
            State.SLEEPING,
            True,
        ),
        (
            SleepPhaseEnum.WAKING,
            ModelInstanceLifecycleResult(outcome="awake"),
            State.RUNNING,
            True,
        ),
        (
            SleepPhaseEnum.WAKING,
            ModelInstanceLifecycleResult(outcome="failed", detail="wrong answer"),
            None,
            False,
        ),
        (
            SleepPhaseEnum.FALLING_ASLEEP,
            ModelInstanceLifecycleResult(outcome="refused", detail="no memory"),
            None,
            False,
        ),
    ],
)
async def test_what_the_worker_answers_is_recorded(
    session,  # noqa: F811
    loads,  # noqa: F811
    keeper,
    driven,
    monkeypatch,
    phase,
    result,
    state,
    kept,  # noqa: F811
):
    monkeypatch.setattr(engine_sleep, "async_session", controllers.async_session)
    await _sleepy(session, [State.RUNNING] * 2, replicas=1)
    await _asleep(session, [2], phase=phase)
    action = "WAKE" if phase == SleepPhaseEnum.WAKING else "SLEEP"
    await engine_sleep.driver._record(2, _request(action), phase, result)
    instances = await _instances(session)
    assert (2 in instances) is kept
    if kept:
        row = instances[2]
        assert row.state == state
        if state == State.RUNNING:
            assert row.sleep_status is None
        else:
            assert row.sleep_status.phase == SleepPhaseEnum.ASLEEP
            assert row.sleep_status.current_level == "L2"
            assert row.sleep_status.residual_vram_bytes == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("asked", [True, False])
async def test_a_wake_for_a_request_is_noted_on_the_deployment(
    session, loads, keeper, driven, monkeypatch, asked  # noqa: F811
):
    """The row of the replica no longer tells that it slept."""
    monkeypatch.setattr(engine_sleep, "async_session", controllers.async_session)
    await _sleepy(session, [State.RUNNING] * 2, replicas=1)
    await _asleep(session, [2], phase=SleepPhaseEnum.WAKING)
    now = datetime.now(timezone.utc)
    status = ScalingStatus(wake_deadline_at=now if asked else None)
    await _set(session, replicas=1, status=status)
    awake = ModelInstanceLifecycleResult(outcome="awake")
    await engine_sleep.driver._record(2, _request("WAKE"), SleepPhaseEnum.WAKING, awake)
    model = await Model.one_by_id(session, 1, refresh=True)
    noted = model.scaling_status.resumed_replicas
    if asked:
        assert list(noted) == ["2"] and noted["2"] >= now
    else:
        assert noted is None


@pytest.fixture
def stops(monkeypatch):
    """The replicas that were ordered to stop. Their rows stay, as long as it takes."""
    ordered = []

    async def stop(self, ids):
        ordered.extend(ids)
        return []

    monkeypatch.setattr(engine_sleep.ModelInstanceService, "stop_drained", stop)
    monkeypatch.setattr(engine_sleep, "async_session", controllers.async_session)
    return ordered


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "phase", [SleepPhaseEnum.WAKING, SleepPhaseEnum.FALLING_ASLEEP]
)
async def test_an_engine_given_up_is_told_from_one_that_is_only_stopped(
    session, loads, keeper, driven, stops, monkeypatch, phase  # noqa: F811
):
    """Its Worker never answered, so nobody removed what may hang on the GPU."""
    await _sleepy(session, [State.RUNNING] * 3, replicas=1)
    await _asleep(session, [2, 3], phase=phase)
    driver = engine_sleep._SleepDriver()

    async def silent(*_):
        return None, True

    monkeypatch.setattr(driver, "_ask", silent)
    monkeypatch.setitem(engine_sleep._DEADLINE_SECONDS, phase, 0)
    await asyncio.wait_for(driver._pursue(2), 10)
    # Nobody removes one that is waking this way.
    others = [3] if phase == SleepPhaseEnum.FALLING_ASLEEP else []
    assert await engine_sleep.remove_resting(session, [3], "no room") == others
    rows = await _instances(session)
    assert stops == [2, *others]
    assert rows[2].draining_since is not None
    assert {id: rows[id].sleep_status.failed for id in (2, 3)} == {2: True, 3: False}
    assert rows[2].sleep_status.phase == rows[3].sleep_status.phase == phase


@pytest.mark.asyncio
async def test_an_answer_to_an_old_question_is_ignored(
    session, loads, keeper, driven, monkeypatch  # noqa: F811
):
    monkeypatch.setattr(engine_sleep, "async_session", controllers.async_session)
    await _sleepy(session, [State.RUNNING] * 2, replicas=1)
    await _asleep(session, [2], phase=SleepPhaseEnum.WAKING)
    await engine_sleep.driver._record(
        2,
        _request("SLEEP"),
        SleepPhaseEnum.FALLING_ASLEEP,
        ModelInstanceLifecycleResult(outcome="failed"),
    )
    assert (await _instances(session))[2].sleep_status.phase == SleepPhaseEnum.WAKING


async def _idle_group(session):  # noqa: F811
    model = await _sleepy(session, [State.RUNNING] * 3, replicas=1)
    roles = ["router", "prefill", "decode"]
    for instance, role in zip((await _instances(session)).values(), roles):
        instance.role, instance.group_id = role, "g"
        session.add(instance)
    model.roles = [RoleSpec(name=role, replicas=1) for role in roles]
    _idle_zero(model)
    await session.commit()
    await sleep_reconcile._record_launch_spec(
        session, model, list((await _instances(session)).values())
    )
    return model


@pytest.mark.asyncio
async def test_an_idle_group_sleeps_once_its_kv_handoffs_are_over(
    session, loads, every_reading_counts, keeper, driven, monkeypatch  # noqa: F811
):
    """Its router goes; the engines sleep only when no Decode reads a Prefill."""
    monkeypatch.setattr(replica_drain_ops, "handoff_window_seconds", lambda model: 3600)
    model = await _idle_group(session)
    holding = ReplicaLoad(in_flight=0, kv_usage=0.4)
    loads.update({2: holding, 3: IDLE})
    await controllers.sync_replicas(session, model)
    await _backdate(session, 60)
    for _ in range(4):
        await controllers.sync_replicas(session, model)
    instances = await _instances(session)
    assert [i.state for i in instances.values()] == [State.RUNNING] * 3

    loads[2] = ReplicaLoad(in_flight=0, kv_usage=0.0)
    for _ in range(3):
        await controllers.sync_replicas(session, model)
    instances = await _instances(session)
    assert set(instances) == {2, 3}, "the router goes"
    assert all(i.state == State.SLEEPING for i in instances.values())


@pytest.mark.asyncio
async def test_a_group_wakes_as_it_was(
    session, loads, every_reading_counts, keeper, driven, monkeypatch  # noqa: F811
):
    model = await _idle_group(session)
    loads.update({2: ReplicaLoad(in_flight=0, kv_usage=0.0), 3: IDLE})
    await controllers.sync_replicas(session, model)
    await _backdate(session, 60)
    for _ in range(3):
        await controllers.sync_replicas(session, model)
    await _asleep(session, [2, 3])

    model = await controllers.Model.one_by_id(session, 1)
    model.replicas = 1
    model.scaling_status = ScalingStatus()
    session.add(model)
    await session.commit()
    await controllers.sync_replicas(session, model)
    instances = await _instances(session)
    assert {i.role: i.sleep_status.phase for i in instances.values()} == {
        "prefill": SleepPhaseEnum.WAKING,
        "decode": SleepPhaseEnum.WAKING,
    }
    assert {i.group_id for i in instances.values()} == {"g"}


@pytest.mark.asyncio
async def test_a_group_waits_for_the_worker_of_its_sleepers(
    session, loads, every_reading_counts, keeper, driven, clock  # noqa: F811
):
    model = await _idle_group(session)
    loads.update({2: ReplicaLoad(in_flight=0, kv_usage=0.0), 3: IDLE})
    await controllers.sync_replicas(session, model)
    await _backdate(session, 60)
    for _ in range(3):
        await controllers.sync_replicas(session, model)
    await _asleep(session, [2, 3])
    model = await _set(session, replicas=1, status=ScalingStatus())
    await _worker_becomes(session, "unreachable")

    assert await controllers.sync_replicas(session, model) == 3
    instances = await _instances(session)
    assert set(instances) == {2, 3}
    await _worker_becomes(session, "ready")
    await controllers.sync_replicas(session, model)
    instances = await _instances(session)
    assert set(instances) == {2, 3}
    assert all(
        i.sleep_status.phase == SleepPhaseEnum.WAKING for i in instances.values()
    )


@pytest.mark.asyncio
async def test_sleepers_a_user_held_count_once_the_hold_is_lifted(
    session, loads, keeper, driven  # noqa: F811
):
    await _sleepy(session, [State.RUNNING] * 4, replicas=1)
    await _asleep(session, [1, 2, 3, 4], reason=SleepReasonEnum.HELD)
    model = await _set(session, replicas=0, status=HELD)
    await controllers.sync_replicas(session, model)
    assert set(await _instances(session)) == {1, 2, 3, 4}, "a hold is not limited"

    model = await _set(session, replicas=1, status=ScalingStatus())
    await controllers.sync_replicas(session, model)
    instances = await _instances(session)
    # One is woken; of the others the limit of 2 keeps the newest.
    assert set(instances) == {1, 2, 3}
    assert instances[1].sleep_status.phase == SleepPhaseEnum.WAKING


async def _settle(session, model):  # noqa: F811
    for _ in range(3):
        await controllers.sync_replicas(session, model)
    await _backdate(session, 60)
    for _ in range(3):
        await controllers.sync_replicas(session, model)


def _phases(instances):
    return sorted(
        i.sleep_status.phase.value if i.sleep_status else i.state.value
        for i in instances.values()
    )


@pytest.mark.asyncio
async def test_two_of_four_held_and_woken_are_two_of_four_again(
    session, loads, every_reading_counts, keeper, driven  # noqa: F811
):
    """Two run and two wait for GPUs; after a hold and a wake it is the same."""
    await _sleepy(
        session,
        [State.RUNNING, State.RUNNING, State.PENDING, State.PENDING],
        replicas=4,
    )
    loads.update({1: IDLE, 2: IDLE})
    model = await _set(session, replicas=0, status=HELD)
    await _settle(session, model)
    instances = await _instances(session)
    assert set(instances) == {1, 2}, "replicas that never ran do not sleep"
    assert {i.sleep_status.reason for i in instances.values()} == {SleepReasonEnum.HELD}
    # Asleep for good: nothing more happens while it is held.
    await _asleep(session, [1, 2], reason=SleepReasonEnum.HELD)
    await _settle(session, model)
    assert set(await _instances(session)) == {1, 2}

    model = await _set(session, replicas=4, status=ScalingStatus())
    await controllers.sync_replicas(session, model)
    instances = await _instances(session)
    assert _phases(instances) == ["pending", "pending", "waking", "waking"]


@pytest.mark.asyncio
async def test_two_running_and_two_warm_come_back_as_they_were(
    session, loads, every_reading_counts, keeper, driven  # noqa: F811
):
    """Two run and two sleep as a warm cache; waking does not run all four."""
    await _sleepy(session, [State.RUNNING] * 4, replicas=2)
    await _asleep(session, [3, 4], minutes_ago=30, reason=SleepReasonEnum.WARM_CACHE)
    loads.update({1: IDLE, 2: IDLE})
    model = await _set(
        session, replicas=0, status=HELD.model_copy(update={"pre_sleep_desired": 2})
    )
    await _settle(session, model)
    instances = await _instances(session)
    assert set(instances) == {1, 2, 3, 4}, "a hold is not limited to two"
    assert [instances[i].sleep_status.reason for i in (1, 2, 3, 4)] == [
        SleepReasonEnum.HELD,
        SleepReasonEnum.HELD,
        SleepReasonEnum.WARM_CACHE,
        SleepReasonEnum.WARM_CACHE,
    ]
    await _asleep(session, [1, 2], reason=SleepReasonEnum.HELD)

    model = await _set(session, replicas=2, status=ScalingStatus())
    await controllers.sync_replicas(session, model)
    instances = await _instances(session)
    assert set(instances) == {1, 2, 3, 4}
    assert [instances[i].sleep_status.phase for i in (1, 2, 3, 4)] == [
        SleepPhaseEnum.WAKING,
        SleepPhaseEnum.WAKING,
        SleepPhaseEnum.ASLEEP,
        SleepPhaseEnum.ASLEEP,
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error, reached",
    [
        (lambda: __import__("aiohttp").ConnectionTimeoutError(), False),
        (lambda: __import__("aiohttp").ClientConnectorError(None, OSError()), False),
        (lambda: __import__("asyncio").TimeoutError(), True),
        (lambda: __import__("aiohttp").SocketTimeoutError(), True),
    ],
)
async def test_a_worker_that_cannot_be_connected_to_is_not_a_slow_one(
    monkeypatch, error, reached
):
    """Only a Worker that got the request is given the time a slow one gets."""

    async def fail(**kwargs):
        raise error()

    monkeypatch.setattr(engine_sleep, "request_to_worker", fail)
    driver = engine_sleep._SleepDriver.__new__(engine_sleep._SleepDriver)
    driver._client = SimpleNamespace(closed=False)
    result, reachable = await driver._ask(
        SimpleNamespace(name="w14"),
        1,
        ModelInstanceLifecycleRequest(action="WAKE"),
    )
    assert result is None and reachable is reached


def _coordinator(held, asked=None):
    """One of a server that believes it leads, whether its lease still runs or not.

    It has only what a real one has, so nothing can be asked that is not there.
    """

    async def leader_epoch(_session, for_write=True):
        coordinator.locked.append(for_write)
        if asked is not None:
            asked.set()
        return 7 if held else None

    coordinator = create_autospec(Coordinator, instance=True)
    coordinator.is_leader.return_value = True
    coordinator.leader_epoch.side_effect = leader_epoch
    coordinator.locked = []
    return coordinator


@pytest.mark.asyncio
@pytest.mark.parametrize("held", [True, False])
async def test_only_the_leader_records_and_asks(
    session, loads, keeper, monkeypatch, held  # noqa: F811
):
    monkeypatch.setattr(engine_sleep, "async_session", controllers.async_session)
    await _sleepy(session, [State.RUNNING] * 2, replicas=1)
    await _asleep(session, [2], phase=SleepPhaseEnum.WAKING)
    driver, asked, looked = engine_sleep._SleepDriver(), [], asyncio.Event()
    coordinator = _coordinator(held, looked)
    driver.start(coordinator)
    awake = ModelInstanceLifecycleResult(outcome="awake")

    async def ask(worker, instance_id, request):
        asked.append(instance_id)
        return awake, True

    monkeypatch.setattr(driver, "_ask", ask)
    driver.ensure((await _instances(session)).values())
    await asyncio.wait_for(looked.wait(), 10)
    if held:
        await asyncio.wait_for(asyncio.gather(*driver._tasks.values()), 10)
    else:
        # It pauses before it looks again.
        await asyncio.sleep(0.1)
    assert asked == ([2] if held else [])
    if not held:
        # Nor is an answer written that comes in after the lease was lost.
        await driver._record(2, _request("WAKE"), SleepPhaseEnum.WAKING, awake)
    await driver.close()
    # The lease is locked for the answer only: looking comes every few seconds,
    # and the leader could not renew it meanwhile.
    assert coordinator.locked[0] is False and coordinator.locked[-1] is True
    state = (await _instances(session))[2].state
    assert state == (State.RUNNING if held else State.SLEEPING)


@pytest.mark.asyncio
async def test_closing_ends_every_task_and_connection(monkeypatch):
    driver, ended = engine_sleep._SleepDriver(), []

    async def pursue(instance_id):
        try:
            await asyncio.sleep(60)
        finally:
            ended.append(instance_id)

    monkeypatch.setattr(driver, "_pursue", pursue)
    driver.ensure(
        SimpleNamespace(
            id=id,
            state=State.SLEEPING,
            draining_since=None,
            sleep_status=ModelInstanceSleepStatus(phase=SleepPhaseEnum.WAKING),
        )
        for id in (1, 2)
    )
    client = driver._client = aiohttp.ClientSession()
    await asyncio.sleep(0)
    await driver.close()
    assert sorted(ended) == [1, 2] and driver._tasks == {}
    assert client.closed
    await driver.close()


@pytest.mark.asyncio
async def test_sleepers_stay_when_the_lease_is_lost(
    session, loads, keeper, driven  # noqa: F811
):
    await _sleepy(session, [State.RUNNING] * 2, replicas=1)
    await _asleep(session, [2])
    driver = engine_sleep._SleepDriver()
    driver.start(_coordinator(False))
    refuse = driver._leads
    assert await engine_sleep.remove_resting(session, [2], "test", refuse) == []
    assert (await _instances(session))[2].draining_since is None


@pytest.mark.asyncio
async def test_a_reconcile_removes_no_sleeper_when_the_lease_is_lost(
    session, loads, keeper, driven, monkeypatch  # noqa: F811
):
    model = await _sleepy(session, [State.RUNNING] * 2, replicas=1)
    await _asleep(session, [2])
    model.backend_parameters = ["--max-model-len=4096"]
    session.add(model)
    await session.commit()
    monkeypatch.setattr(leadership, "_coordinator", _coordinator(False))
    await controllers.sync_replicas(session, model)
    assert (await _instances(session))[2].draining_since is None
    monkeypatch.setattr(leadership, "_coordinator", _coordinator(True))
    model = await controllers.Model.one_by_id(session, 1)
    await controllers.sync_replicas(session, model)
    rows = await _instances(session)
    assert 2 not in rows or rows[2].draining_since is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("roles", [False, True])
async def test_a_drain_that_is_over_stops_nothing_when_the_lease_is_lost(
    session, loads, keeper, driven, monkeypatch, roles  # noqa: F811
):
    if roles:
        model = await _idle_group(session)
        model.replicas, model.scaling_status = 1, ScalingStatus()
        session.add(model)
    else:
        model = await _sleepy(session, [State.RUNNING] * 2, replicas=1)
    leaving = (await _instances(session))[2]
    leaving.draining_since = datetime.now(timezone.utc) - timedelta(days=1)
    session.add(leaving)
    await session.commit()
    monkeypatch.setattr(leadership, "_coordinator", _coordinator(False))
    await controllers.sync_replicas(session, model)
    servers = (await _instances(session))[2].distributed_servers
    assert servers is None or not servers.stop_requested


class Pool(Keeper):
    """The pool of the deployment, which gives out turns on its GPU."""

    def __init__(self, sleeps=True, turn=None):
        super().__init__()
        self.sleeps = sleeps
        self.turn = turn
        self.room = []

    async def pool_sleeps(self, session, model):  # noqa: F811
        return self.sleeps

    async def pool_turn(self, session, model):  # noqa: F811
        return self.turn

    async def make_room(self, session, instance, may_write):  # noqa: F811
        assert await may_write(session)
        return self.room.pop(0)


@pytest.fixture
def pool():
    installed = Pool()
    engine_sleep.install_keeper(installed)
    yield installed
    engine_sleep.install_keeper(None)


@pytest.fixture
def gateway(monkeypatch):
    """What the gateway counts, by instance."""
    counts = {}

    async def read(model_id, instances):
        return dict(counts)

    monkeypatch.setattr(replica_drain_ops, "read_gateway_loads", read)
    return counts


async def _pooled(session, states, *, replicas):  # noqa: F811
    model = await _deploy(
        session,
        states,
        replicas=replicas,
        injected_backend_parameters=STARTED_FOR_SLEEP,
    )
    model.resource_pool_id = "p"
    session.add(model)
    rows = await _instances(session)
    for row in rows.values():
        row.computed_resource_claim = ComputedResourceClaim(
            vram={0: 1}, gpu_uuids={0: f"GPU-{row.id}"}
        )
        session.add(row)
    await session.commit()
    await sleep_reconcile._record_launch_spec(session, model, list(rows.values()))
    return model


def _counted(in_flight):
    return GatewayLoad(status=GatewayLoadStatus.KNOWN, in_flight=in_flight)


@pytest.mark.asyncio
@pytest.mark.parametrize("sleeps", [True, False])
async def test_new_replicas_are_marked_if_their_pool_sleeps(
    session, loads, pool, driven, sleeps  # noqa: F811
):
    pool.sleeps = sleeps
    await _pooled(session, [State.RUNNING], replicas=1)
    state = (await _instances(session))[1].adapter_state or {}
    assert (POOL_SLEEP_ADAPTER in state) is sleeps


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "counts, sleeps",
    [
        (_counted(0), True),
        # The engine's count alone is not enough to give the GPU away.
        (UNAVAILABLE, False),
        (None, False),
    ],
)
async def test_an_engine_of_a_pool_sleeps_only_if_both_sides_count_nothing(
    session,  # noqa: F811
    loads,  # noqa: F811
    every_reading_counts,  # noqa: F811
    pool,
    gateway,
    driven,
    engines,
    counts,
    sleeps,
):
    model = await _pooled(session, [State.RUNNING], replicas=1)
    _idle_zero(model)
    await session.commit()
    loads[1] = IDLE
    if counts is not None:
        gateway[1] = counts
    await controllers.sync_replicas(session, model)
    await _backdate(session, 60)
    for _ in range(4):
        await controllers.sync_replicas(session, model)
    instances = await _instances(session)
    assert (1 in instances) is sleeps
    if sleeps:
        status = instances[1].sleep_status
        assert status.reason == SleepReasonEnum.POOL and status.max_level == "L1"


@pytest.mark.asyncio
@pytest.mark.parametrize("turn, woken", [(None, set()), ("GPU-2", {2})])
async def test_a_sleeper_of_a_pool_wakes_when_it_is_its_turn(
    session, loads, pool, driven, turn, woken  # noqa: F811
):
    pool.turn = turn
    model = await _pooled(session, [State.RUNNING] * 2, replicas=1)
    await _asleep(session, [1, 2], reason=SleepReasonEnum.POOL)
    await controllers.sync_replicas(session, model)
    instances = await _instances(session)
    assert set(instances) == {1, 2}, "nothing is created beside a sleeper"
    phases = {i: row.sleep_status.phase for i, row in instances.items()}
    assert {i for i, p in phases.items() if p == SleepPhaseEnum.WAKING} == woken


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reason, guarded",
    [(SleepReasonEnum.POOL, True), (SleepReasonEnum.WARM_CACHE, False)],
)
async def test_the_worker_is_told_whether_others_use_the_gpu(
    session, loads, keeper, monkeypatch, reason, guarded  # noqa: F811
):
    monkeypatch.setattr(engine_sleep, "async_session", controllers.async_session)
    await _sleepy(session, [State.RUNNING] * 2, replicas=1)
    await _asleep(session, [2], phase=SleepPhaseEnum.WAKING, reason=reason)
    driver, requests = engine_sleep._SleepDriver(), []
    driver.start(_coordinator(True))

    async def ask(worker, instance_id, request):
        requests.append(request)
        return ModelInstanceLifecycleResult(outcome="awake"), True

    monkeypatch.setattr(driver, "_ask", ask)
    driver.ensure((await _instances(session)).values())
    await asyncio.wait_for(asyncio.gather(*driver._tasks.values()), 10)
    await driver.close()
    (request,) = requests
    assert request.guarded is guarded
    waits = engine_sleep._attempt_seconds(request)
    assert waits == (120 if guarded else engine_sleep._ATTEMPT_SECONDS)


def test_a_worker_with_ascend_gets_time_for_the_first_answer_of_an_engine():
    def worker(kind):
        devices = [SimpleNamespace(type=kind)]
        return SimpleNamespace(status=SimpleNamespace(gpu_devices=devices))

    def waits(action, kind):
        request = ModelInstanceLifecycleRequest(action=action, guarded=True)
        return engine_sleep._attempt_seconds(request, worker(kind))

    assert (waits("SLEEP", "cuda"), waits("WAKE", "cuda")) == (90, 120)
    # One that wakes has answered before it slept.
    assert (waits("SLEEP", "cann"), waits("WAKE", "cann")) == (210, 120)


@pytest.fixture
def engines(monkeypatch):
    """What each engine says when it is asked to finish, and who was asked."""
    answers, asked = {}, []

    async def ask(worker, instance_id, request):
        assert request.action == "HOLD" and request.guarded
        asked.append(instance_id)
        outcome = answers.get(instance_id)
        if outcome is None:
            return None, True
        return ModelInstanceLifecycleResult(outcome=outcome), True

    monkeypatch.setattr(engine_sleep.driver, "_ask", ask)
    return SimpleNamespace(answers=answers, asked=asked)


@pytest.fixture
def held_at_once(monkeypatch):
    """Engines are asked to refuse requests in the pass that withdraws them."""
    monkeypatch.setattr(controllers.envs, "SLEEP_HOLD_DELAY_SECONDS", 0)


async def _idle_in_pool(session):  # noqa: F811
    model = await _pooled(session, [State.RUNNING], replicas=1)
    _idle_zero(model)
    await session.commit()
    return model


@pytest.mark.asyncio
async def test_a_held_engine_sleeps_as_soon_as_it_is_done(
    session, loads, pool, gateway, driven, engines, held_at_once  # noqa: F811
):
    model = await _idle_in_pool(session)
    engines.answers[1] = "busy"
    for _ in range(3):
        assert await controllers.sync_replicas(session, model) == 1
    row = (await _instances(session))[1]
    assert row.draining_since is not None and row.sleep_status is None
    engines.answers[1] = "quiet"
    assert await controllers.sync_replicas(session, model) is None
    row = (await _instances(session))[1]
    assert row.sleep_status.phase == SleepPhaseEnum.FALLING_ASLEEP
    assert driven == [1]


@pytest.mark.asyncio
async def test_an_idle_engine_sleeps_in_the_pass_that_withdraws_it(
    session, loads, pool, gateway, driven, engines, held_at_once  # noqa: F811
):
    model = await _idle_in_pool(session)
    engines.answers[1] = "quiet"
    assert await controllers.sync_replicas(session, model) is None
    assert (await _instances(session))[1].state == State.SLEEPING


@pytest.mark.asyncio
async def test_a_held_engine_that_is_not_done_in_time_stops(
    session, loads, pool, gateway, driven, engines, held_at_once  # noqa: F811
):
    model = await _idle_in_pool(session)
    engines.answers[1] = "busy"
    await controllers.sync_replicas(session, model)
    await _backdate(session, replica_drain_ops.drain_timeout_seconds(model) + 1)
    assert await controllers.sync_replicas(session, model) is None
    assert await _instances(session) == {} and driven == []


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", [None, "refused", "failed"])
async def test_without_a_confirmation_the_replica_is_waited_for_as_any_other(
    session,  # noqa: F811
    loads,  # noqa: F811
    every_reading_counts,  # noqa: F811
    pool,
    gateway,
    driven,
    engines,
    held_at_once,
    answer,
):
    model = await _idle_in_pool(session)
    engines.answers[1] = answer
    loads[1], gateway[1] = IDLE, _counted(0)
    assert await controllers.sync_replicas(session, model) == 0
    engines.answers[1] = "quiet"
    assert await controllers.sync_replicas(session, model) > 1
    assert engines.asked == [1], "it is not asked again in this drain"
    await _backdate(session, 60)
    assert await controllers.sync_replicas(session, model) == 3
    assert await controllers.sync_replicas(session, model) is None
    assert (await _instances(session))[1].state == State.SLEEPING


@pytest.mark.asyncio
async def test_the_engines_of_a_pool_that_stops_them_are_not_held(
    session, loads, pool, gateway, driven, engines  # noqa: F811
):
    model = await _idle_in_pool(session)
    pool.sleeps = False
    due = await controllers.sync_replicas(session, model)
    assert due == replica_drain_ops.DRAIN_PROPAGATION_GRACE_SECONDS
    assert engines.asked == []


@pytest.mark.asyncio
async def test_a_deployment_started_while_its_engine_was_asked_goes_on(
    session, loads, pool, gateway, driven, held_at_once, monkeypatch  # noqa: F811
):
    model = await _idle_in_pool(session)

    async def ask(worker, instance_id, request):
        async with controllers.async_session() as other:
            row = await other.get(type(model), model.id)
            row.replicas = 1
            other.add(row)
            await ModelInstanceService(other).resume_drained([1])
        return ModelInstanceLifecycleResult(outcome="quiet"), True

    monkeypatch.setattr(engine_sleep.driver, "_ask", ask)
    assert await controllers.sync_replicas(session, model) == 0
    row = await ModelInstance.one_by_id(session, 1, refresh=True)
    assert row.state == State.RUNNING and row.draining_since is None
    assert driven == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "room, answers, state",
    [
        # Another sleeper leaves, then another, and it fits.
        ([True, True], ["no_room", "no_room", "awake"], State.RUNNING),
        # Nobody is left to leave.
        ([True, False], ["no_room", "no_room"], None),
    ],
)
async def test_other_sleepers_make_room_until_one_can_wake(
    session, loads, pool, monkeypatch, room, answers, state  # noqa: F811
):
    monkeypatch.setattr(engine_sleep, "async_session", controllers.async_session)
    monkeypatch.setattr(engine_sleep, "_RETRY_SECONDS", 0)
    await _pooled(session, [State.RUNNING] * 2, replicas=1)
    await _asleep(
        session, [2], phase=SleepPhaseEnum.WAKING, reason=SleepReasonEnum.POOL
    )
    pool.room = room
    driver = engine_sleep._SleepDriver()
    driver.start(_coordinator(True))

    async def ask(worker, instance_id, request):
        return ModelInstanceLifecycleResult(outcome=answers.pop(0)), True

    monkeypatch.setattr(driver, "_ask", ask)
    driver.ensure((await _instances(session)).values())
    await asyncio.wait_for(asyncio.gather(*driver._tasks.values()), 10)
    await driver.close()
    row = (await _instances(session)).get(2)
    assert (row and row.state) == state
    assert (pool.room, answers) == ([], [])


async def _model_row(session):  # noqa: F811
    return (
        await session.exec(select(Model).execution_options(populate_existing=True))
    ).one()


@pytest.mark.asyncio
@pytest.mark.parametrize("sleeps", [True, False])
async def test_an_image_that_only_ran_without_sleep_is_remembered(
    session, loads, pool, driven, sleeps  # noqa: F811
):
    """Its Worker has started the replica again without the options."""
    model = await _pooled(session, [State.RUNNING], replicas=1)
    (row,) = (await _instances(session)).values()
    row.computed_resource_claim = ComputedResourceClaim(
        vram={0: 1}, gpu_uuids={0: "GPU-1"}, pool_sleep=sleeps
    )
    session.add(row)
    await session.commit()
    await controllers.sync_replicas(session, model)
    await session.commit()
    model = await _model_row(session)
    refused = pool_sleep_refused(model)
    assert refused == (None if sleeps else POOL_OBSTACLE_START)

    row.adapter_state = None
    session.add(row)
    await sleep_reconcile._record_launch_spec(session, model, [row])
    assert (POOL_SLEEP_ADAPTER in (row.adapter_state or {})) is sleeps
    # With another image it is tried again.
    model.image_name = "mine:2"
    await sleep_reconcile._record_launch_spec(session, model, [row])
    assert POOL_SLEEP_ADAPTER in row.adapter_state


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "edit",
    [
        {"backend_version": None},
        {"resource_pool_id": "q"},
        {"speculative_config": {"enabled": True, "algorithm": "ngram"}},
    ],
)
async def test_an_edit_makes_a_deployment_try_to_sleep_again(
    session, loads, pool, driven, edit  # noqa: F811
):
    """Although the replica that did not start with sleep still runs."""
    model = await _pooled(session, [State.RUNNING], replicas=1)
    model.backend_version = "0.34.0"
    (row,) = (await _instances(session)).values()
    row.backend_version = "0.34.0"
    row.computed_resource_claim = ComputedResourceClaim(
        vram={0: 1}, gpu_uuids={0: "GPU-1"}, pool_sleep=False
    )
    session.add_all([model, row])
    await session.commit()
    await controllers.sync_replicas(session, model)
    await session.commit()
    model = await _model_row(session)
    assert pool_sleep_refused(model) == POOL_OBSTACLE_START
    before = {name: getattr(model, name) for name in edit}

    for values in (edit, before):
        # The version that runs is also filled in when none is chosen.
        for name, value in values.items():
            setattr(model, name, value)
        if values is before:
            row = (await _instances(session))[1]
            row.computed_resource_claim = None
            session.add(row)
        session.add(model)
        await session.commit()
        await controllers.sync_replicas(session, model)
        await session.commit()
        model = await _model_row(session)
        assert model.scaling_status.pool_sleep_refusal is None
        assert await engine_sleep.pool_sleeps(session, model)


@pytest.mark.asyncio
@pytest.mark.parametrize("code", [None, POOL_OBSTACLE_ADAPTERS])
async def test_a_reason_that_holds_for_every_engine_is_remembered(
    session, loads, pool, driven, monkeypatch, code  # noqa: F811
):
    monkeypatch.setattr(engine_sleep, "async_session", controllers.async_session)
    await _pooled(session, [State.RUNNING] * 2, replicas=1)
    phase = SleepPhaseEnum.FALLING_ASLEEP
    await _asleep(session, [2], phase=phase, reason=SleepReasonEnum.POOL)
    await engine_sleep.driver._record(
        2,
        _request("SLEEP"),
        phase,
        ModelInstanceLifecycleResult(outcome="failed", detail="x", code=code),
    )
    assert 2 not in await _instances(session)
    model = await _model_row(session)
    assert pool_sleep_refused(model) == code
    assert await engine_sleep.pool_sleeps(session, model) is (code is None)
    put = await engine_sleep.put_to_sleep(session, model, [1])
    assert (put == [1]) is (code is None)


@pytest.mark.asyncio
async def test_what_the_memory_of_a_pod_did_not_allow_is_tried_again(
    session, loads, pool, driven, monkeypatch  # noqa: F811
):
    """Users see why it stopped, until an engine sleeps."""
    monkeypatch.setattr(engine_sleep, "async_session", controllers.async_session)
    await _pooled(session, [State.RUNNING] * 3, replicas=1)
    phase, code = SleepPhaseEnum.FALLING_ASLEEP, POOL_OBSTACLE_POD_MEMORY
    await _asleep(session, [2, 3], phase=phase, reason=SleepReasonEnum.POOL)

    async def answer(instance_id, **result):
        await engine_sleep.driver._record(
            instance_id,
            _request("SLEEP"),
            phase,
            ModelInstanceLifecycleResult(**result),
        )
        return await _model_row(session)

    model = await answer(2, outcome="failed", detail="x", code=code)
    assert 2 not in await _instances(session)
    assert (pool_sleep_failed(model), pool_sleep_refused(model)) == (code, None)
    assert await engine_sleep.pool_sleeps(session, model)

    model = await answer(3, outcome="asleep", sleep_level="L1")
    assert pool_sleep_failed(model) is None
    assert await engine_sleep.put_to_sleep(session, model, [1]) == [1]


DIFFERENT = {"outcome": "failed", "detail": "x", "code": POOL_OBSTACLE_WAKING}
CRASHED = {"outcome": "failed", "detail": "x"}
AWAKE = {"outcome": "awake"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answers, code",
    [
        ([DIFFERENT], None),
        ([DIFFERENT, DIFFERENT], POOL_OBSTACLE_WAKING),
        ([DIFFERENT, AWAKE, DIFFERENT], None),
        ([DIFFERENT, AWAKE, DIFFERENT, DIFFERENT], POOL_OBSTACLE_WAKING),
        # A timeout or a crash counts for nothing.
        ([CRASHED, CRASHED, DIFFERENT], None),
        ([DIFFERENT, CRASHED, DIFFERENT], POOL_OBSTACLE_WAKING),
    ],
)
async def test_two_different_answers_in_a_row_end_the_sleep(
    session, loads, pool, driven, monkeypatch, answers, code  # noqa: F811
):
    """One can be chance, and a healthy model is to go on sleeping."""
    monkeypatch.setattr(engine_sleep, "async_session", controllers.async_session)
    ids = list(range(2, len(answers) + 2))
    await _pooled(session, [State.RUNNING] * (len(answers) + 1), replicas=1)
    phase = SleepPhaseEnum.WAKING
    await _asleep(session, ids, phase=phase, reason=SleepReasonEnum.POOL)
    for id, answer in zip(ids, answers):
        await engine_sleep.driver._record(
            id, _request("WAKE"), phase, ModelInstanceLifecycleResult(**answer)
        )
        assert (id in await _instances(session)) is (answer is AWAKE)
    model = await _model_row(session)
    assert pool_sleep_refused(model) == code
    assert await engine_sleep.pool_sleeps(session, model) is (code is None)


@pytest.mark.asyncio
async def test_a_different_answer_of_other_parameters_does_not_count(
    session, loads, pool, driven, monkeypatch  # noqa: F811
):
    monkeypatch.setattr(engine_sleep, "async_session", controllers.async_session)
    model = await _pooled(session, [State.RUNNING] * 3, replicas=1)
    phase = SleepPhaseEnum.WAKING
    await _asleep(session, [2, 3], phase=phase, reason=SleepReasonEnum.POOL)
    for id in (2, 3):
        model = await _model_row(session)
        model.backend_parameters = [f"--max-model-len={id}"]
        session.add(model)
        # Both were started with what the deployment says by then.
        await sleep_reconcile._record_launch_spec(
            session, model, [(await _instances(session))[id]]
        )
        await session.commit()
        await engine_sleep.driver._record(
            id, _request("WAKE"), phase, ModelInstanceLifecycleResult(**DIFFERENT)
        )
    assert pool_sleep_refused(await _model_row(session)) is None


def test_pool_sleep_spec_tracks_env_without_exposing_values():
    from gpustack.utils.engine_sleep import _pool_sleep_spec

    secret = "super-secret-api-token-99999"
    base = Model(
        name="qwen",
        source="huggingface",
        huggingface_repo_id="org/qwen",
        backend="vLLM",
        cluster_id=1,
        resource_pool_id="pool-1",
    )
    empty_env = base.model_copy(update={"env": {}})
    first_order = base.model_copy(
        update={"env": {"HF_TOKEN": secret, "VLLM_LOGGING_LEVEL": "INFO"}}
    )
    second_order = base.model_copy(
        update={"env": {"VLLM_LOGGING_LEVEL": "INFO", "HF_TOKEN": secret}}
    )
    changed_env = base.model_copy(
        update={"env": {"HF_TOKEN": "other", "VLLM_LOGGING_LEVEL": "INFO"}}
    )

    spec_none = _pool_sleep_spec(base)
    spec_empty = _pool_sleep_spec(empty_env)
    spec_first = _pool_sleep_spec(first_order)
    spec_second = _pool_sleep_spec(second_order)
    spec_changed = _pool_sleep_spec(changed_env)

    assert spec_none == spec_empty
    assert spec_first == spec_second
    assert spec_first != spec_none
    assert spec_first != spec_changed
    assert secret not in spec_first
    assert len(spec_first) == 16


@pytest.mark.asyncio
async def test_changing_only_env_clears_remembered_pool_sleep_refusal(
    session, loads, pool, driven, monkeypatch  # noqa: F811
):
    monkeypatch.setattr(engine_sleep, "async_session", controllers.async_session)
    await _pooled(session, [State.RUNNING] * 3, replicas=1)
    phase = SleepPhaseEnum.WAKING
    await _asleep(session, [2, 3], phase=phase, reason=SleepReasonEnum.POOL)
    for id in (2, 3):
        await engine_sleep.driver._record(
            id, _request("WAKE"), phase, ModelInstanceLifecycleResult(**DIFFERENT)
        )
    model = await _model_row(session)
    assert pool_sleep_refused(model) == POOL_OBSTACLE_WAKING
    assert await engine_sleep.pool_sleeps(session, model) is False

    model.env = {"VLLM_SLEEP_FIX": "1"}
    assert pool_sleep_refused(model) is None
    assert await engine_sleep.pool_sleeps(session, model) is True


async def _take_back(session, *, replicas=1, **changes):  # noqa: F811
    """Raise a deployment from zero while its replicas may still be leaving."""
    model = await controllers.Model.one_by_id(session, 1)
    rested = sleep_reconcile.is_at_rest(model)
    changes = {"replicas": replicas, "scaling_status": ScalingStatus(), **changes}
    await ModelService(session).update(model, changes, auto_commit=False)
    resumed = await sleep_reconcile.take_back_withdrawn(session, model, rested)
    await session.commit()
    await controllers.sync_replicas(session, model)
    return [i.id for i in resumed]


RESTED = {
    "held": HELD,
    "idle": ScalingStatus(scaled_to_zero_at=datetime.now(timezone.utc)),
    "schedule": ScalingStatus(
        run_intent=ScalingRunIntentEnum.STOPPED,
        stopped_by=ScalingStoppedByEnum.SCHEDULE,
    ),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("status", RESTED.values(), ids=RESTED)
async def test_replicas_that_were_leaving_for_a_rest_are_taken_back(
    session, loads, keeper, driven, status  # noqa: F811
):
    """Nothing is made anew, so however often that happens no sleeper is left over."""
    await _sleepy(session, [State.RUNNING, State.RUNNING], replicas=2)
    loads.update({1: BUSY, 2: BUSY})
    for _ in range(3):
        model = await _set(session, replicas=0, status=status)
        await controllers.sync_replicas(session, model)
        leaving = await _instances(session)
        assert all(i.draining_since is not None for i in leaving.values())
        assert await _take_back(session, replicas=2) == [1, 2]
        instances = await _instances(session)
        assert set(instances) == {1, 2}
        assert all(i.draining_since is None for i in instances.values())


@pytest.mark.asyncio
async def test_a_group_takes_its_router_back(
    session, loads, keeper, driven, monkeypatch  # noqa: F811
):
    model = await _idle_group(session)
    await controllers.sync_replicas(session, model)
    before = await _instances(session)
    leaving = [i.id for i in before.values() if i.draining_since is not None]
    assert leaving
    assert await _take_back(session) == leaving
    after = await _instances(session)
    assert set(after) == set(before)
    assert all(i.draining_since is None for i in after.values())


@pytest.mark.asyncio
async def test_one_replica_leaving_and_one_falling_asleep_both_come_back(
    session, loads, keeper, driven  # noqa: F811
):
    await _sleepy(session, [State.RUNNING, State.RUNNING], replicas=2)
    loads.update({1: BUSY, 2: BUSY})
    model = await _set(session, replicas=0, status=HELD)
    await controllers.sync_replicas(session, model)
    await _asleep(session, [2], phase=SleepPhaseEnum.FALLING_ASLEEP)
    (await _instances(session))[2].draining_since = None
    await session.commit()
    assert await _take_back(session, replicas=2) == [1]
    instances = await _instances(session)
    assert set(instances) == {1, 2}
    assert instances[1].draining_since is None
    assert instances[2].sleep_status.phase == SleepPhaseEnum.WAKING


@pytest.mark.asyncio
@pytest.mark.parametrize("recorded", [True, False])
async def test_an_engine_with_another_configuration_goes_on_leaving(
    session, loads, keeper, driven, recorded  # noqa: F811
):
    await _sleepy(session, [State.RUNNING], replicas=1, recorded=recorded)
    loads[1] = BUSY
    model = await _set(session, replicas=0, status=RESTED["idle"])
    await controllers.sync_replicas(session, model)
    assert await _take_back(session, backend_parameters=["--seed=1"]) == []
    instances = await _instances(session)
    assert set(instances) == {1, 2}
    assert instances[1].draining_since is not None


@pytest.mark.asyncio
async def test_a_start_after_a_stop_by_the_user_takes_nothing_back(
    session, loads, keeper, driven  # noqa: F811
):
    """Whoever stops a deployment and starts it wants new engines."""
    await _sleepy(session, [State.RUNNING, State.RUNNING], replicas=1)
    loads.update({1: BUSY, 2: BUSY})
    await controllers.sync_replicas(
        session, await _set(session, replicas=1, status=None)
    )
    leaving = [i.id for i in (await _instances(session)).values() if i.draining_since]
    assert len(leaving) == 1
    stopped = ScalingStatus(
        run_intent=ScalingRunIntentEnum.STOPPED, stopped_by=ScalingStoppedByEnum.USER
    )
    model = await _set(session, replicas=0, status=stopped)
    assert not sleep_reconcile.is_at_rest(model)
    assert await _take_back(session) == []
    assert (await _instances(session))[leaving[0]].draining_since is not None


async def _leaving_for_a_rest(session, loads, status, **fields):  # noqa: F811
    await _sleepy(session, [State.RUNNING], replicas=1)
    loads[1] = BUSY
    model = await _set(session, replicas=0, status=status)
    await controllers.sync_replicas(
        session, await _change(session, model, fields) if fields else model
    )
    assert (await _instances(session))[1].draining_since is not None


async def _change(session, model, fields):  # noqa: F811
    for name, value in fields.items():
        setattr(model, name, value)
    session.add(model)
    await session.commit()
    return model


async def _keeps_its_replica(session):  # noqa: F811
    model = await controllers.Model.one_by_id(session, 1, refresh=True)
    assert model.replicas == 1
    await controllers.sync_replicas(session, model)
    instances = await _instances(session)
    return set(instances) == {1} and instances[1].draining_since is None


ALWAYS = ScalingSchedule(
    enabled=True,
    baseline_replicas=0,
    rules=[
        ScalingScheduleRule(start_cron="* * * * *", duration_seconds=3600, replicas=1)
    ],
)


@pytest.mark.asyncio
async def test_a_window_that_opens_keeps_the_replica_that_was_leaving(
    session, loads, keeper, driven, monkeypatch  # noqa: F811
):
    await _leaving_for_a_rest(
        session,
        loads,
        RESTED["schedule"],
        autoscaling_policy=SLEEPY.model_copy(update={"enabled": False}),
        scaling_schedule=ALWAYS,
    )
    monkeypatch.setattr(scaling_scheduler, "async_session", controllers.async_session)
    await scaling_scheduler.ScalingScheduler()._sync_scheduled_replicas()
    assert await _keeps_its_replica(session)


@pytest.mark.asyncio
async def test_a_count_a_user_sets_keeps_the_replica_that_was_leaving(
    session, loads, keeper, driven, monkeypatch  # noqa: F811
):
    await _leaving_for_a_rest(session, loads, RESTED["idle"])
    model = await controllers.Model.one_by_id(session, 1, refresh=True)

    async def apply(session, ctx, model, model_in, **options):
        changes = {"replicas": model_in.replicas, "scaling_status": ScalingStatus()}
        await ModelService(session).update(model, changes, auto_commit=False)

    monkeypatch.setattr(model_routes, "_apply_model_update", apply)
    for name in ("ensure_baseline", "revoke_model_access_cache"):
        monkeypatch.setattr(model_routes, name, AsyncMock(return_value=None))
    monkeypatch.setattr(
        model_routes, "_confirm_pd_model_update", AsyncMock(return_value=None)
    )
    submitted = ModelUpdate.model_validate({**model.model_dump(), "replicas": 1})
    ctx = SimpleNamespace(user=SimpleNamespace(id=9, kind=PrincipalType.USER))
    await model_routes.save_model_update(session, ctx, model, submitted)
    assert await _keeps_its_replica(session)


@pytest.mark.asyncio
@pytest.mark.parametrize("turn, resumed", [(None, []), ("GPU-9", []), ("GPU-1", [1])])
async def test_a_replica_of_a_pool_comes_back_only_on_the_gpu_it_has_a_permit_for(
    session, loads, pool, driven, turn, resumed  # noqa: F811
):
    """Its GPU may be another deployment's by now, or have left the pool."""
    await _pooled(session, [State.RUNNING], replicas=1)
    loads[1] = BUSY
    model = await _set(session, replicas=0, status=RESTED["idle"])
    await controllers.sync_replicas(session, model)
    pool.turn = turn
    assert await _take_back(session) == resumed
    assert ((await _instances(session))[1].draining_since is None) is bool(resumed)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "policy", [AutoscalingPolicy(enabled=True, min_replicas=0), SLEEPY]
)
async def test_only_a_replica_known_to_run_the_present_configuration_comes_back(
    session, loads, driven, policy  # noqa: F811
):
    """An edit does not restart it, and one from before starts were recorded may
    have missed such an edit."""
    model = await _sleepy(
        session, [State.RUNNING] * 3, replicas=3, policy=policy, recorded=False
    )
    rows = await _instances(session)
    await sleep_reconcile._record_launch_spec(session, model, [rows[1]])
    await _change(session, model, {"backend_parameters": ["--seed=1"]})
    await sleep_reconcile._record_launch_spec(session, model, [rows[2]])
    loads.update({1: BUSY, 2: BUSY, 3: BUSY})
    model = await _set(session, replicas=0, status=RESTED["idle"])
    await controllers.sync_replicas(session, model)
    assert await _take_back(session, replicas=3) == [2]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fields",
    [
        {"autoscaling_policy": AutoscalingPolicy(enabled=True, min_replicas=0)},
        {"scaling_schedule": ALWAYS},
    ],
    ids=["autoscaling", "schedule"],
)
async def test_a_deployment_that_may_rest_records_what_replicas_are_started_with(
    session, loads, driven, fields  # noqa: F811
):
    """Also where none ever sleeps: one can be leaving when it starts again."""
    model = await _change(session, await _deploy(session, [], replicas=1), fields)
    await controllers.sync_replicas(session, model)
    (created,) = (await _instances(session)).values()
    assert await sleep_reconcile._runs_current_spec(session, model, created)


async def _leaves(session, times):  # noqa: F811
    """Have replicas leave since that many seconds ago, by id."""
    rows = await _instances(session)
    for instance_id, seconds in times.items():
        since = datetime.now(timezone.utc) - timedelta(seconds=seconds)
        rows[instance_id].draining_since = since
        session.add(rows[instance_id])
    await session.commit()


@pytest.mark.asyncio
async def test_no_more_replicas_come_back_than_are_wanted_the_last_to_leave_first(
    session, loads, keeper, driven  # noqa: F811
):
    await _sleepy(session, [State.RUNNING] * 3, replicas=3)
    await _set(session, replicas=0, status=HELD)
    await _leaves(session, {1: 9, 2: 3, 3: 6})
    assert await _take_back(session, replicas=2) == [2, 3]
    instances = await _instances(session)
    assert set(instances) == {1, 2, 3}
    assert instances[1].draining_since is not None


@pytest.mark.asyncio
async def test_a_replica_that_serves_already_leaves_less_room(
    session, loads, keeper, driven  # noqa: F811
):
    await _sleepy(session, [State.RUNNING] * 3, replicas=3)
    await _set(session, replicas=0, status=HELD)
    await _leaves(session, {1: 9, 2: 3})
    assert await _take_back(session, replicas=2) == [2]


@pytest.mark.asyncio
async def test_a_group_takes_back_only_what_its_roles_want(
    session, loads, keeper, driven  # noqa: F811
):
    """A Prefill that left when its role shrank is not part of the rest."""
    await _idle_group(session)
    rows = await _instances(session)
    surplus = ModelInstance(
        **{
            **rows[2].model_dump(exclude={"id", "created_at", "updated_at"}),
            "id": 4,
            "name": "m-4",
            "adapter_state": rows[2].adapter_state,
        }
    )
    session.add(surplus)
    await session.commit()
    await _leaves(session, {1: 3, 4: 9})
    assert await _take_back(session) == [1]
    assert (await _instances(session))[4].draining_since is not None


@pytest.mark.asyncio
async def test_a_replica_whose_devices_are_promised_goes_on_leaving(
    session, loads, keeper, driven  # noqa: F811
):
    """Another that is leaving takes its place."""
    await _sleepy(session, [State.RUNNING] * 2, replicas=2)
    await _set(session, replicas=0, status=HELD)
    await _leaves(session, {1: 9, 2: 3})
    keeper.promised.add(2)
    assert await _take_back(session, replicas=1) == [1]
    assert (await _instances(session))[2].draining_since is not None


async def _until_no_pass_is_due(session, model):  # noqa: F811
    while (due := await controllers.sync_replicas(session, model)) is not None:
        await session.commit()
        await asyncio.sleep(due)


@pytest.mark.asyncio
@pytest.mark.parametrize("delay, all_served", [(None, True), (0, False)])
async def test_requests_of_a_gateway_that_is_late_are_answered(
    session,  # noqa: F811
    loads,  # noqa: F811
    pool,
    gateway,
    driven,
    monkeypatch,
    delay,
    all_served,
):
    """One every 0.1 s, to a gateway that follows a withdrawal one second later."""
    if delay is not None:
        monkeypatch.setattr(controllers.envs, "SLEEP_HOLD_DELAY_SECONDS", delay)
    model = await _idle_in_pool(session)
    held, answers = [], []

    async def ask(worker, instance_id, request):
        held.append(instance_id)
        return ModelInstanceLifecycleResult(outcome="quiet"), True

    async def send_requests():
        withdrawn_at = None
        while withdrawn_at is None or time.monotonic() < withdrawn_at + 1:
            async with controllers.async_session() as other:
                row = await other.get(ModelInstance, 1)
            if withdrawn_at is None and (row.draining_since or row.sleep_status):
                withdrawn_at = time.monotonic()
            takes_it = not held and model_instance_endpoints(row, include_draining=True)
            answers.append(200 if takes_it else 503)
            await asyncio.sleep(0.1)

    monkeypatch.setattr(engine_sleep.driver, "_ask", ask)
    requests = asyncio.create_task(send_requests())
    await asyncio.wait_for(_until_no_pass_is_due(session, model), 10)
    await asyncio.wait_for(requests, 10)
    assert len(answers) > 5
    assert (set(answers) == {200}) is all_served
    assert (await _instances(session))[1].state == State.SLEEPING


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "out_for, whole_seconds, due",
    [
        (0.5, False, 1.0),
        (1.6, False, None),
        # A database without fractions may have rounded it to an earlier time.
        (1.6, True, 0.4),
        (60, True, None),
    ],
)
async def test_an_engine_is_held_once_the_gateway_had_time_to_follow(
    session,  # noqa: F811
    loads,  # noqa: F811
    pool,
    gateway,
    driven,
    engines,
    monkeypatch,
    out_for,
    whole_seconds,
    due,
):
    model = await _idle_in_pool(session)
    engines.answers[1] = "quiet"
    assert await controllers.sync_replicas(session, model) == 1.5
    assert engines.asked == []
    row = (await _instances(session))[1]
    row.draining_since = datetime.now(timezone.utc).replace(
        microsecond=0 if whole_seconds else 1
    )
    now = row.draining_since + timedelta(seconds=out_for)
    session.add(row)
    await session.commit()
    monkeypatch.setattr(
        replica_drain_ops, "datetime", SimpleNamespace(now=lambda tz=None: now)
    )
    assert await controllers.sync_replicas(session, model) == (
        due if due is None else pytest.approx(due, abs=0.01)
    )
    assert engines.asked == ([] if due else [1])


@pytest.mark.asyncio
async def test_a_deployment_wanted_again_before_its_engine_is_held_keeps_it(
    session, loads, pool, gateway, driven, engines  # noqa: F811
):
    model = await _idle_in_pool(session)
    assert await controllers.sync_replicas(session, model) == 1.5
    rested = controllers.is_at_rest(model)
    model.replicas, pool.turn = 1, "GPU-1"
    taken_back = await controllers.take_back_withdrawn(session, model, rested)
    assert [i.id for i in taken_back] == [1]
    await session.commit()
    row = (await _instances(session))[1]
    assert row.state == State.RUNNING and row.draining_since is None
    assert engines.asked == [] and driven == []


@pytest.mark.asyncio
async def test_a_short_time_to_finish_does_not_cost_an_idle_engine_its_sleep(
    session, loads, pool, gateway, driven, engines  # noqa: F811
):
    model = await _idle_in_pool(session)
    policy = model.autoscaling_policy or SLEEPY
    model.autoscaling_policy = policy.model_copy(update={"drain_timeout_sec": 0})
    engines.answers[1] = "quiet"
    await session.commit()
    assert await controllers.sync_replicas(session, model) == 1.5
    await _backdate(session, 2)
    assert await controllers.sync_replicas(session, model) is None
    assert (await _instances(session))[1].state == State.SLEEPING
