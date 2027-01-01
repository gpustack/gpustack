"""A static router replaced while it serves, for a policy that allows it."""

import asyncio
import os
import subprocess
import sys
import time
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
import pytest_asyncio

from gpustack import envs
from gpustack.monitoring.gateway_load import GatewayLoad, GatewayLoadStatus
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
from gpustack.schemas.workers import Worker, WorkerStateEnum
from gpustack.server import controllers
from gpustack.server.replicas import replica_drain_ops
from gpustack.server.bus import MODEL_RECONCILE_TOPIC, Event, EventType
from gpustack.server.pd import router_handover
from gpustack.server.pd.router_handover import RouterRetries
from gpustack.server.replicas.replica_drain import ReplicaLoad
from gpustack.utils.pd_router_membership import router_peer_snapshot
from tests.server.test_replica_drain import (  # noqa: F401
    State,
    _instances,
    every_reading_counts,
    loads,
    session,
)
from tests.server.test_sync_replicas_roles import (
    CURRENT,
    _instance,
    _run,
    _static_group,
)

ROUTER_START_TIMEOUT = "GPUSTACK_PD_ROUTER_START_TIMEOUT_SECONDS"
IDLE = ReplicaLoad(in_flight=0, kv_usage=0.0)


async def _handover_group(prefill=1):
    model, members = await _static_group(prefill=prefill)
    model.autoscaling_policy = AutoscalingPolicy(
        enabled=True, allow_router_restart=True
    )
    return model, members


def _router(id, peers, state=ModelInstanceStateEnum.RUNNING):
    router = _instance(id, "router", "g", CURRENT, state=state)
    router.worker_id, router.worker_ip, router.port = 1, "10.0.0.1", 8000 + id
    router.router_peer_snapshot = peers
    router.created_at = datetime.now(timezone.utc)
    return router


@pytest.mark.asyncio
async def test_a_router_with_outdated_peers_serves_until_its_successor_runs():
    model, members = await _handover_group()
    old = members[-1]
    members[0].restart_count = 1
    peers = router_peer_snapshot(members[:-1], "g", {1: "10.0.0.1"})

    started = await _run(model, members)
    assert not started.deleted
    assert old.draining_since is None
    [successor] = started.created
    assert successor.role == "router"
    assert successor.router_peer_snapshot == peers

    starting = _router(10, peers, ModelInstanceStateEnum.STARTING)
    waiting = await _run(model, [*members, starting])
    assert not waiting.created and not waiting.deleted
    assert old.draining_since is None

    running = _router(10, peers)
    handed = await _run(model, [*members, running])
    assert not handed.created and not handed.deleted
    assert old.draining_since is not None
    assert running.draining_since is None


@pytest.mark.asyncio
async def test_scale_out_starts_a_router_for_the_new_peers_before_the_old_leaves():
    model, members = await _handover_group(prefill=2)
    added = _instance(4, "prefill", "g", CURRENT)
    added.worker_id, added.port = 1, 8004
    result = await _run(model, [*members, added])
    assert not result.deleted
    assert [i.role for i in result.created] == ["router"]
    assert members[-1].draining_since is None


@pytest.mark.asyncio
async def test_surplus_routers_leave_only_once_the_declared_count_serves():
    model, members = await _handover_group()
    peers = members[-1].router_peer_snapshot
    starting = _router(10, peers, ModelInstanceStateEnum.STARTING)
    result = await _run(model, [*members, starting])
    assert not result.created and not result.deleted
    assert members[-1].draining_since is None and starting.draining_since is None

    running = _router(10, peers)
    result = await _run(model, [*members, running])
    assert not result.created and not result.deleted
    assert members[-1].draining_since is not None
    assert running.draining_since is None


@pytest.mark.asyncio
async def test_without_the_policy_switch_a_router_is_rebuilt_in_place():
    model, members = await _static_group()
    model.autoscaling_policy = AutoscalingPolicy(enabled=True)
    members[0].restart_count = 1
    result = await _run(model, members)
    assert [i.role for i in result.deleted] == ["router"]
    assert not result.created


@pytest.mark.asyncio
async def test_static_router_handover_keeps_model_servable_while_successor_starts(
    monkeypatch,
):
    from gpustack.server.pd import membership as pd_membership

    async def fake_ips(*args, **kwargs):
        return {1: "10.0.0.1"}

    async def not_stale(*args, **kwargs):
        return False

    monkeypatch.setattr(
        "gpustack.server.pd.router_membership.router_worker_ips", fake_ips
    )
    monkeypatch.setattr(controllers, "model_members_stale", not_stale)

    # Scale-out: new prefill is running and successor router is starting.
    model, members = await _handover_group(prefill=2)
    added = _instance(4, "prefill", "g", CURRENT)
    added.worker_id, added.worker_ip, added.port = 1, "10.0.0.1", 8004
    new_peers = router_peer_snapshot([*members[:-1], added], "g", {1: "10.0.0.1"})
    successor = _router(10, new_peers, ModelInstanceStateEnum.STARTING)
    await controllers._record_static_router_membership(
        None, model, [*members, added, successor]
    )
    assert pd_membership.outcome_for(model.id).ok is True

    # Scale-in: leaving member is draining (still RUNNING) while successor starts.
    added.draining_since = datetime.now(timezone.utc)
    members[-1].router_peer_snapshot = new_peers
    shrink_peers = router_peer_snapshot(members[:-1], "g", {1: "10.0.0.1"})
    shrink_router = _router(11, shrink_peers, ModelInstanceStateEnum.STARTING)
    await controllers._record_static_router_membership(
        None, model, [*members, added, shrink_router]
    )
    assert pd_membership.outcome_for(model.id).ok is True

    # Live model policy wins over a bound revision snapshot that had the switch off.
    runtime_model = model.model_copy(
        update={"autoscaling_policy": AutoscalingPolicy(enabled=True)}
    )
    await controllers._record_static_router_membership(
        None,
        runtime_model,
        [*members, added, shrink_router],
        policy_model=model,
    )
    assert pd_membership.outcome_for(model.id).ok is True

    # Dead peer: router points at an instance that failed, so group is not servable.
    members[0].state = ModelInstanceStateEnum.ERROR
    await controllers._record_static_router_membership(None, model, members)
    assert pd_membership.outcome_for(model.id).ok is False
    pd_membership.forget(model.id)


# --- on real rows ---


class Group:
    """A static group of an autoscaled deployment, and what its gateway counts."""

    def __init__(self, db, loads):  # noqa: F811
        self.db, self.loads = db, loads
        self.streams = {}

    async def deploy(self, *, prefill=2, target=None):
        self.db.add(
            Worker(
                id=1,
                name="w1",
                hostname="w1",
                ip="10.0.0.1",
                ifname="eth0",
                port=10150,
                worker_uuid="w1",
                cluster_id=1,
                state=WorkerStateEnum.READY,
                labels={},
            )
        )
        self.db.add(
            Model(
                id=1,
                name="m",
                source=SourceEnum.HUGGING_FACE,
                huggingface_repo_id="org/m",
                backend="vLLM",
                cluster_id=1,
                replicas=1,
                autoscaling_policy=AutoscalingPolicy(
                    enabled=True, allow_router_restart=True, drain_timeout_sec=600
                ),
                disaggregation=DisaggregationSpec(mode="vllm-mooncake"),
                roles=[
                    RoleSpec(name="prefill", replicas=target or prefill),
                    RoleSpec(name="decode", replicas=1),
                    RoleSpec(name="router", replicas=1),
                ],
            )
        )
        await self.db.commit()
        members = [
            self._row(id, "prefill" if id <= prefill else "decode")
            for id in range(1, prefill + 2)
        ]
        self.db.add_all([*members, self.router(9, members)])
        await self.db.commit()
        self.loads.update({i.id: IDLE for i in members})

    def _row(self, id, role, state=State.RUNNING, **fields):
        return ModelInstance(
            id=id,
            name=f"m-{role}-{id}",
            model_id=1,
            model_name="m",
            source=SourceEnum.HUGGING_FACE,
            huggingface_repo_id="org/m",
            backend="vLLM",
            cluster_id=1,
            worker_id=1,
            worker_ip="10.0.0.1",
            port=40000 + id,
            ports=[40000 + id],
            state=state,
            role=role,
            group_id="1-d",
            spec_digest="sha1:d",
            **fields,
        )

    def router(self, id, members, state=State.RUNNING):
        peers = router_peer_snapshot(members, "1-d", {1: "10.0.0.1"})
        return self._row(id, "router", state, router_peer_snapshot=peers)

    async def sync(self, times=1):
        for _ in range(times):
            model = await controllers.Model.one_by_id(self.db, 1)
            due = await controllers.sync_replicas(self.db, model)
        return due

    async def rows(self):
        return await _instances(self.db)

    async def routers(self):
        return {i.id: i for i in (await self.rows()).values() if i.role == "router"}

    async def change(self, id, **fields):
        row = (await self.rows())[id]
        for name, value in fields.items():
            setattr(row, name, value)
        self.db.add(row)
        await self.db.commit()

    async def age(self, id, seconds):
        since = datetime.now(timezone.utc) - timedelta(seconds=seconds)
        await self.change(id, draining_since=since)

    async def successor(self):
        """The router that was started to replace the first one."""
        (id,) = set(await self.routers()) - {9}
        return id

    async def comes_up(self, id):
        await self.change(
            id,
            state=State.RUNNING,
            worker_id=1,
            worker_ip="10.0.0.1",
            port=40000 + id,
            ports=[40000 + id],
        )


@pytest_asyncio.fixture
async def group(session, loads, every_reading_counts, monkeypatch):  # noqa: F811
    group = Group(session, loads)

    async def no_gap(*args):
        return False

    async def nothing(*args):
        return None

    async def families(*args):
        return {}

    async def digest(*args, **kwargs):
        return "sha1:d"

    async def gateway(model_id, instance_ids):
        now = datetime.now(timezone.utc).timestamp()
        return {
            id: GatewayLoad(
                GatewayLoadStatus.KNOWN, group.streams.get(id, 0.0), now - 50, now
            )
            for id in instance_ids
        }

    for name, fake in {
        "model_members_stale": no_gap,
        "pd_revision_status": nothing,
        "load_model_backend_families": families,
        "model_spec_digest": digest,
        "get_cluster_registry": nothing,
    }.items():
        monkeypatch.setattr(controllers, name, fake)
    monkeypatch.setattr(replica_drain_ops, "read_gateway_loads", gateway)
    monkeypatch.setattr(router_handover, "_router_retries", RouterRetries())
    monkeypatch.setattr(envs, "SCHEDULER_DRAIN_WINDOW_SECONDS", 60)
    return group


@pytest.mark.asyncio
async def test_a_replaced_router_leaves_only_when_its_streams_have_ended(group):
    await group.deploy()
    await group.change(1, restart_count=1)
    await group.sync()
    await group.comes_up(await group.successor())
    group.streams[9] = 1.0
    await group.sync()
    assert (await group.routers())[9].draining_since is not None

    # Far longer than the fixed window of a group that is not autoscaled.
    await group.age(9, 300)
    assert await group.sync(4) is not None
    assert 9 in await group.routers()

    group.streams[9] = 0.0
    await group.sync(2)
    assert 9 not in await group.routers()


@pytest.mark.asyncio
async def test_a_stream_without_end_holds_a_router_until_the_drain_timeout(group):
    await group.deploy()
    await group.change(1, restart_count=1)
    await group.sync()
    await group.comes_up(await group.successor())
    group.streams[9] = 1.0
    await group.sync()
    await group.age(9, 601)
    await group.sync()
    assert 9 not in await group.routers()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["error", "never starts"])
async def test_a_successor_that_fails_is_given_up_and_tried_again_later(
    group, monkeypatch, failure
):
    await group.deploy()
    await group.change(1, restart_count=1)
    due = await group.sync()
    first = await group.successor()
    assert due <= envs.PD_ROUTER_START_TIMEOUT_SECONDS
    if failure == "error":
        await group.change(first, state=State.ERROR)
    else:
        overdue = timedelta(seconds=envs.PD_ROUTER_START_TIMEOUT_SECONDS + 1)
        await group.change(first, created_at=datetime.now(timezone.utc) - overdue)

    due = await group.sync()
    # One router again, as declared, so nothing waits for a replacement.
    assert set(await group.routers()) == {9}
    assert (await group.routers())[9].draining_since is None
    assert 0 < due <= router_handover.ROUTER_RETRY_SECONDS
    await group.sync(3)
    assert set(await group.routers()) == {9}

    later = time.monotonic() + router_handover.ROUTER_RETRY_SECONDS + 1
    monkeypatch.setattr(
        router_handover, "time", SimpleNamespace(monotonic=lambda: later)
    )
    await group.sync()
    await group.comes_up(await group.successor())
    await group.sync()
    assert (await group.routers())[9].draining_since is not None


async def _published(group, monkeypatch, instance_id, changed_fields):
    """The Model events that a change of an instance brings about."""

    async def nothing(*args, **kwargs):
        return None

    @asynccontextmanager
    async def same_session():
        yield group.db

    published = []

    async def publish(topic, event):
        published.append((topic, event.type, event.data.id))

    for name in (
        "cleanup_orphan_lora_routes",
        "sync_model_status",
        "_notify_model_instance_endpoints",
    ):
        monkeypatch.setattr(controllers, name, nothing)
    monkeypatch.setattr(controllers, "async_session", same_session)
    monkeypatch.setattr(controllers.event_bus, "publish", publish)
    instance = await ModelInstance.one_by_id(group.db, instance_id)
    await controllers.ModelInstanceController(None)._reconcile(
        Event(type=EventType.UPDATED, data=instance, changed_fields=changed_fields)
    )
    await asyncio.sleep(0)
    return published


@pytest.mark.asyncio
async def test_a_successor_that_fails_is_given_up_without_waiting_for_its_timeout(
    group, monkeypatch
):
    await group.deploy()
    await group.change(1, restart_count=1)
    await group.sync()
    failed = await group.successor()
    changed = {"state": (State.STARTING, State.ERROR)}

    await group.change(failed, state=State.STARTING)
    assert await _published(group, monkeypatch, failed, changed) == []
    await group.change(failed, state=State.ERROR)
    assert await _published(group, monkeypatch, failed, changed) == [
        (MODEL_RECONCILE_TOPIC, EventType.UPDATED, 1)
    ]
    # The pass that event leads to.
    await group.sync()
    assert set(await group.routers()) == {9}


@pytest.mark.asyncio
async def test_a_failed_router_that_replaces_none_is_left_to_its_worker(
    group, monkeypatch
):
    await group.deploy()
    model = await Model.one_by_id(group.db, 1)
    model.autoscaling_policy = AutoscalingPolicy(enabled=True)
    group.db.add(model)
    await group.change(9, state=State.ERROR)
    changed = {"state": (State.RUNNING, State.ERROR)}
    assert await _published(group, monkeypatch, 9, changed) == []


@pytest.mark.asyncio
async def test_one_router_is_left_to_recover_when_none_serves(group):
    """Its Worker keeps trying to start it, with the peers of that time."""
    await group.deploy()
    await group.change(1, restart_count=1)
    await group.sync()
    successor = await group.successor()
    await group.change(9, state=State.ERROR)
    await group.change(successor, state=State.ERROR)
    await group.sync()
    routers = await group.routers()
    assert len(routers) == 1
    assert all(router.draining_since is None for router in routers.values())


@pytest.mark.asyncio
async def test_a_router_out_of_reach_leaves_once_its_successor_serves(group):
    await group.deploy()
    await group.change(1, restart_count=1)
    await group.sync()
    successor = await group.successor()
    await group.change(9, state=State.UNREACHABLE)
    await group.sync()
    assert (await group.routers())[9].draining_since is None
    await group.comes_up(successor)
    await group.sync()
    routers = await group.routers()
    assert routers[9].draining_since is not None
    assert routers[successor].draining_since is None


@pytest.mark.asyncio
async def test_a_member_drains_only_once_no_router_sends_it_requests(group):
    await group.deploy(prefill=2, target=1)
    group.loads[1] = ReplicaLoad(in_flight=2, kv_usage=0.1)
    await group.sync()
    assert (await group.rows())[2].draining_since is not None
    successor = await group.successor()
    peers = (await group.routers())[successor].router_peer_snapshot
    assert {peer["id"] for peer in peers} == {1, 3}

    # Longer than any drain may take, but the first router still knows it.
    await group.age(2, 3600)
    await group.sync(4)
    assert 2 in await group.rows()
    assert (await group.routers())[9].draining_since is None

    await group.comes_up(successor)
    await group.sync()
    assert (await group.routers())[9].draining_since is not None
    # Requests the first router had accepted may still be on their way.
    await group.sync(4)
    assert 2 in await group.rows()

    group.streams[9] = 1.0
    await group.age(9, 61)
    await group.sync(2)
    assert 2 not in await group.rows()
    assert 9 in await group.routers()


@pytest.mark.asyncio
async def test_a_member_stays_while_no_other_router_comes_up(group):
    await group.deploy(prefill=2, target=1)
    await group.sync()
    leaving = next(i.id for i in (await group.rows()).values() if i.draining_since)
    await group.change(await group.successor(), state=State.ERROR)
    await group.age(leaving, 3600)
    await group.sync(4)
    assert leaving in await group.rows()
    assert set(await group.routers()) == {9}


async def _scaled_in(group):
    """A group that is to lose member 2 but got no router to replace router 9."""
    await group.deploy(prefill=2, target=1)
    group.loads[1] = ReplicaLoad(in_flight=2, kv_usage=0.1)
    await group.sync()
    assert (await group.rows())[2].draining_since is not None
    await group.change(await group.successor(), state=State.ERROR)
    await group.sync()
    assert set(await group.routers()) == {9}


async def _scale_out(group, prefill=2, **fields):
    model = await controllers.Model.one_by_id(group.db, 1)
    model.roles = [
        (
            role.model_copy(update={"replicas": prefill})
            if role.name == "prefill"
            else role
        )
        for role in model.roles
    ]
    for name, value in fields.items():
        setattr(model, name, value)
    group.db.add(model)
    await group.db.commit()


async def _prefills(group):
    return {i.id: i for i in (await group.rows()).values() if i.role == "prefill"}


@pytest.mark.asyncio
async def test_scale_out_takes_back_a_member_its_router_still_chooses(group):
    """It holds its GPUs in any case; another one would wait for more."""
    await _scaled_in(group)
    await _scale_out(group)
    await group.sync(3)
    prefills = await _prefills(group)
    assert set(prefills) == {1, 2}
    assert all(i.draining_since is None for i in prefills.values())
    assert set(await group.routers()) == {9}


@pytest.mark.asyncio
async def test_scale_out_creates_only_what_leaving_members_do_not_fill(group):
    await _scaled_in(group)
    await _scale_out(group, prefill=3)
    await group.sync()
    prefills = await _prefills(group)
    assert len(prefills) == 3 and {1, 2} < set(prefills)
    assert prefills[2].draining_since is None


@pytest.mark.asyncio
async def test_a_router_without_a_member_that_is_taken_back_replaces_none(group):
    await group.deploy(prefill=2, target=1)
    group.loads[1] = ReplicaLoad(in_flight=2, kv_usage=0.1)
    await group.sync()
    successor = await group.successor()
    await _scale_out(group)
    await group.sync(2)
    await group.comes_up(successor)
    await group.sync()
    assert set(await _prefills(group)) == {1, 2}
    routers = await group.routers()
    assert routers[9].draining_since is None
    assert routers[successor].draining_since is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["preempted", "unknown to the router", "failed"])
async def test_a_member_that_cannot_fill_a_place_goes_on_leaving(group, reason):
    await _scaled_in(group)
    fields = {}
    if reason == "preempted":
        now = datetime.now(timezone.utc)
        fields["scaling_status"] = ScalingStatus(
            roles={"prefill": RoleScalingStatus(preempted_at=now)}
        )
    elif reason == "failed":
        await group.change(2, state=State.ERROR)
    else:
        rows = await group.rows()
        peers = router_peer_snapshot([rows[1], rows[3]], "1-d", {1: "10.0.0.1"})
        await group.change(9, router_peer_snapshot=peers)
    await _scale_out(group, **fields)
    await group.sync()
    prefills = await _prefills(group)
    assert len(set(prefills) - {1, 2}) == 1
    assert 2 not in prefills or prefills[2].draining_since is not None


@pytest.mark.parametrize("value, seconds", [(None, 600), ("900", 900), ("1", 30)])
def test_the_time_a_router_has_to_start_is_configurable(value, seconds):
    code = "from gpustack import envs; print(envs.PD_ROUTER_START_TIMEOUT_SECONDS)"
    env = {k: v for k, v in os.environ.items() if k != ROUTER_START_TIMEOUT}
    if value is not None:
        env[ROUTER_START_TIMEOUT] = value
    run = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True)
    assert int(run.stdout) == seconds


def test_a_router_is_given_up_after_the_configured_time(monkeypatch):
    monkeypatch.setattr(envs, "PD_ROUTER_START_TIMEOUT_SECONDS", 90)
    router = _router(10, [], ModelInstanceStateEnum.STARTING)
    now = router.created_at
    assert router_handover.start_time_left(router, now) == 90
    later = now + timedelta(seconds=91)
    assert router_handover.start_time_left(router, later) == 0


@pytest.mark.parametrize(
    "state, expected",
    [
        (ModelInstanceStateEnum.STARTING, 90),
        (ModelInstanceStateEnum.ERROR, 0),
        (ModelInstanceStateEnum.RUNNING, None),
    ],
)
def test_router_start_deadline_without_creation_timestamp(monkeypatch, state, expected):
    monkeypatch.setattr(envs, "PD_ROUTER_START_TIMEOUT_SECONDS", 90)
    router = _router(10, [], state)
    router.created_at = None
    assert (
        router_handover.start_time_left(router, datetime.now(timezone.utc)) == expected
    )


def test_retries_pause_longer_each_time_and_not_for_other_peers(monkeypatch):
    clock = SimpleNamespace(monotonic=lambda: 100.0)
    monkeypatch.setattr(router_handover, "time", clock)
    retries, peers, others = RouterRetries(), [{"id": 1}], [{"id": 2}]
    assert retries.pause(1, peers) == 0
    pauses = []
    for _ in range(6):
        retries.failed(1, peers)
        pauses.append(retries.pause(1, peers))
    assert pauses == [60, 120, 240, 480, 600, 600]
    assert retries.pause(1, others) == 0
    retries.forget(1)
    assert retries.pause(1, peers) == 0
