"""Scaling one role of an autoscaled PD group down, on real rows.

A Prefill may have answered every request and still hold KV its Decodes are
fetching; stopping it then fails their requests.
"""

from datetime import datetime, timedelta, timezone

import pytest

from gpustack import envs
from gpustack.schemas.models import (
    AutoscalingPolicy,
    DisaggregationSpec,
    Model,
    ModelInstance,
    ModelInstanceStateEnum,
    RoleScalingStatus,
    RoleSpec,
    ScalingStatus,
    SourceEnum,
)
from gpustack.server import controllers
from gpustack.server.replicas import replica_drain
from gpustack.server.replicas.replica_drain import (
    DrainTracker,
    ReplicaLoad,
    handoff_window_seconds,
    handoffs_are_over,
)
from tests.server.test_replica_drain import (  # noqa: F401
    _instances,
    autoscaling,
    every_reading_counts,
    loads,
    session,
)

State = ModelInstanceStateEnum
ROLE_POLICIES = {
    name: {"min_replicas": 1, "max_replicas": 4} for name in ("prefill", "decode")
}
POLICY = AutoscalingPolicy(
    enabled=True, role_policies=ROLE_POLICIES, drain_timeout_sec=600
)
IDLE = ReplicaLoad(in_flight=0, kv_usage=0.0)
HOLDING = ReplicaLoad(in_flight=0, kv_usage=0.2)
WINDOW = 60


@pytest.fixture(autouse=True)
def reconcile(monkeypatch):
    async def no_gap(db, model, instances):
        return False

    async def legacy(db, model):
        return None

    async def no_routers(*args):
        return None

    monkeypatch.setattr(envs, "SCHEDULER_DRAIN_WINDOW_SECONDS", WINDOW)
    monkeypatch.setattr(controllers, "model_members_stale", no_gap)
    monkeypatch.setattr(controllers, "pd_revision_status", legacy)
    monkeypatch.setattr(controllers, "_refresh_static_routers", no_routers)

    async def families(*args):
        return {}

    async def digest(*args, **kwargs):
        return "sha1:d"

    monkeypatch.setattr(controllers, "load_model_backend_families", families)
    monkeypatch.setattr(controllers, "model_spec_digest", digest)


async def _deploy(db, members, *, prefill, decode, policy=POLICY, backend="vLLM"):
    """``members`` maps a role to the states of its instances, ids from 1 up."""
    model = Model(
        id=1,
        name="m",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/m",
        backend=backend,
        cluster_id=1,
        replicas=1,
        autoscaling_policy=policy,
        disaggregation=DisaggregationSpec(mode="vllm-nixl"),
        roles=[
            RoleSpec(name="prefill", replicas=prefill),
            RoleSpec(name="decode", replicas=decode),
            RoleSpec(name="router", replicas=1),
        ],
    )
    db.add(model)
    number = 0
    for role, states in {**members, "router": [State.RUNNING]}.items():
        for state in states:
            number += 1
            db.add(
                ModelInstance(
                    id=number,
                    name=f"m-{role}-{number}",
                    model_id=1,
                    model_name="m",
                    source=SourceEnum.HUGGING_FACE,
                    huggingface_repo_id="org/m",
                    cluster_id=1,
                    state=state,
                    backend=backend,
                    role=role,
                    group_id="1-d",
                    spec_digest="sha1:d",
                )
            )
    await db.commit()
    return model


async def _age(db, seconds):
    for instance in (await _instances(db)).values():
        if instance.draining_since is not None:
            instance.draining_since = datetime.now(timezone.utc) - timedelta(
                seconds=seconds
            )
            db.add(instance)
    await db.commit()


def _roles(instances):
    return sorted(i.role for i in instances.values() if i.draining_since is None)


TWO_AND_TWO = {"prefill": [State.RUNNING] * 2, "decode": [State.RUNNING] * 2}


@pytest.mark.asyncio
async def test_a_role_scales_down_by_itself(
    session, loads, every_reading_counts  # noqa: F811
):
    """The idle Prefill is marked; the other roles keep every member."""
    model = await _deploy(session, TWO_AND_TWO, prefill=1, decode=2)
    loads.update({1: ReplicaLoad(3), 2: IDLE, 3: IDLE, 4: IDLE})
    await controllers.sync_replicas(session, model)
    instances = await _instances(session)
    assert [i for i, row in instances.items() if row.draining_since] == [2]
    assert _roles(instances) == ["decode", "decode", "prefill", "router"]
    status = (await session.get(Model, 1)).scaling_status
    assert status.last_scale_down_at is None
    assert status.roles["prefill"].last_scale_down_at is not None
    assert "decode" not in status.roles


@pytest.mark.asyncio
@pytest.mark.parametrize("role, spared", [("prefill", 1), ("decode", 3)])
async def test_members_that_never_served_go_before_a_ready_one(
    session, loads, role, spared  # noqa: F811
):
    """What is left of the role is ready, so it stays at its lower bound."""
    members = {**TWO_AND_TWO, role: [State.RUNNING, State.STARTING]}
    counts = {"prefill": 2, "decode": 2, role: 1}
    model = await _deploy(session, members, **counts)
    await controllers.sync_replicas(session, model)
    instances = await _instances(session)
    assert spared in instances and spared + 1 not in instances
    assert all(row.draining_since is None for row in instances.values())


@pytest.mark.asyncio
async def test_a_prefill_stays_while_a_decode_fetches_its_kv(
    session, loads, every_reading_counts  # noqa: F811
):
    model = await _deploy(session, TWO_AND_TWO, prefill=1, decode=2)
    loads.update({1: ReplicaLoad(3), 2: HOLDING, 3: IDLE, 4: IDLE})
    await controllers.sync_replicas(session, model)
    await _age(session, WINDOW + 10)
    for _ in range(4):
        await controllers.sync_replicas(session, model)
    assert 2 in await _instances(session)

    loads[2] = IDLE
    for _ in range(2):
        await controllers.sync_replicas(session, model)
    instances = await _instances(session)
    assert 2 not in instances
    assert _roles(instances) == ["decode", "decode", "prefill", "router"]


@pytest.mark.asyncio
@pytest.mark.parametrize("role", ["prefill", "decode"])
async def test_an_idle_member_waits_for_requests_already_routed_to_it(
    session, loads, every_reading_counts, role  # noqa: F811
):
    """The router picked the pair before the mark; the request may still be on
    its way, so being idle does not count before the window has passed."""
    counts = {"prefill": 2, "decode": 2, role: 1}
    model = await _deploy(session, TWO_AND_TWO, **counts)
    loads.update({i: IDLE for i in range(1, 5)})
    await controllers.sync_replicas(session, model)
    await _age(session, WINDOW - 10)
    for _ in range(4):
        await controllers.sync_replicas(session, model)
    assert len(await _instances(session)) == 5
    await _age(session, WINDOW + 1)
    for _ in range(2):
        await controllers.sync_replicas(session, model)
    assert len(await _instances(session)) == 4


@pytest.mark.asyncio
async def test_an_unreadable_prefill_leaves_only_at_the_timeout(
    session, loads, every_reading_counts  # noqa: F811
):
    model = await _deploy(session, TWO_AND_TWO, prefill=1, decode=2)
    loads.update({1: ReplicaLoad(3), 3: IDLE, 4: IDLE})
    (await _instances(session))[2].draining_since = datetime.now(timezone.utc)
    await session.commit()
    await _age(session, 590)
    for _ in range(4):
        await controllers.sync_replicas(session, model)
    assert 2 in await _instances(session)
    await _age(session, 601)
    await controllers.sync_replicas(session, model)
    assert 2 not in await _instances(session)


@pytest.mark.asyncio
async def test_a_group_that_is_not_autoscaled_keeps_the_fixed_window(
    session, loads  # noqa: F811
):
    """Busy or not, its members leave once the window is over."""
    model = await _deploy(session, TWO_AND_TWO, prefill=1, decode=2, policy=None)
    loads.update({i: ReplicaLoad(5) for i in range(1, 5)})
    await controllers.sync_replicas(session, model)
    draining = [i for i, r in (await _instances(session)).items() if r.draining_since]
    assert len(draining) == 1
    await _age(session, WINDOW + 1)
    await controllers.sync_replicas(session, model)
    assert draining[0] not in await _instances(session)


BUSY_DECODE = ReplicaLoad(in_flight=4, kv_usage=0.5)
QUEUEING_DECODE = ReplicaLoad(in_flight=4, kv_usage=0.5, waiting=1)


@pytest.mark.parametrize(
    "backend, load, quiet, decodes, over",
    [
        # vLLM counts the blocks it holds for a Decode as used KV.
        ("vLLM", IDLE, 0, [None], True),
        ("vLLM", HOLDING, 59, [BUSY_DECODE], False),
        # The lease has run out, and only a queued request would renew it.
        ("vLLM", HOLDING, 60, [BUSY_DECODE], True),
        ("vLLM", HOLDING, 60, [BUSY_DECODE, QUEUEING_DECODE], False),
        ("vLLM", HOLDING, 60, [BUSY_DECODE, None], False),
        ("vLLM", ReplicaLoad(0), 59, [BUSY_DECODE], False),
        # SGLang has a queue, whose gauge may be stale until the window is over.
        ("SGLang", ReplicaLoad(0, 0.0, handoffs=0), 59, [], False),
        ("SGLang", ReplicaLoad(0, 0.4, handoffs=0), 60, [QUEUEING_DECODE], True),
        # Without it nothing is known, however empty the cache is.
        ("SGLang", ReplicaLoad(0, 0.0), 1000, [], False),
    ],
)
def test_when_hand_offs_are_over(backend, load, quiet, decodes, over):
    assert (
        handoffs_are_over(backend, load, quiet=quiet, window=60, decodes=decodes)
        is over
    )


def test_the_window_covers_the_connector_lease(monkeypatch):
    model = Model(
        id=1,
        name="m",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/m",
        disaggregation=DisaggregationSpec(mode="vllm-nixl"),
    )
    monkeypatch.setattr(envs, "SCHEDULER_DRAIN_WINDOW_SECONDS", 5)
    assert handoff_window_seconds(model) == 60
    monkeypatch.setattr(envs, "SCHEDULER_DRAIN_WINDOW_SECONDS", 90)
    assert handoff_window_seconds(model) == 90


def test_quiet_time_starts_over_with_every_sign_of_work(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(replica_drain.time, "monotonic", lambda: clock[0])
    tracker = DrainTracker()

    def after(seconds, load):
        clock[0] += seconds
        return tracker.quiet_seconds(1, load)

    quiet = ReplicaLoad(0, finished=(7.0,))
    assert after(0, quiet) == 0
    assert after(30, quiet) == 30
    # A request came and went between two readings.
    assert after(10, ReplicaLoad(0, finished=(8.0,))) == 0
    assert after(20, ReplicaLoad(0, finished=(8.0,))) == 20
    assert after(1, ReplicaLoad(1, finished=(8.0,))) == 0
    assert after(1, ReplicaLoad(0, finished=(8.0,))) == 0
    assert after(5, None) == 0
    assert after(5, ReplicaLoad(0, finished=(8.0,))) == 0


@pytest.mark.asyncio
async def test_only_the_role_that_made_room_keeps_a_place_empty(
    session, loads  # noqa: F811
):
    model = await _deploy(
        session,
        {"prefill": [State.RUNNING], "decode": [State.RUNNING]},
        prefill=2,
        decode=2,
    )
    model.scaling_status = ScalingStatus(
        roles={"decode": RoleScalingStatus(displaced=1)}
    )
    session.add(model)
    await session.commit()
    await controllers.sync_replicas(session, model)
    assert _roles(await _instances(session)) == [
        "decode",
        "prefill",
        "prefill",
        "router",
    ]
