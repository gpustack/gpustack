"""Replica supply and one-way drains of interchangeable replicas, on real rows."""

import asyncio
import re
import time
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from aiohttp import web
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import SQLModel, select
from sqlmodel.ext.asyncio.session import AsyncSession

import gpustack.schemas  # noqa: F401
from gpustack.monitoring import gateway_load
from gpustack.monitoring.gateway_load import UNAVAILABLE, UNKNOWN, GatewayLoad
from gpustack.monitoring.gateway_load import GatewayLoadStatus
from gpustack.schemas.models import (
    AutoscalingPolicy,
    DistributedServers,
    DPRankPlacement,
    Model,
    ModelInstance,
    ModelInstanceStateEnum,
    ModelInstanceSubordinateWorker,
    ModelInstanceWorkload,
    ModelInstanceWorkloadStateEnum,
    RoleSpec,
    ScalingRunIntentEnum,
    ScalingStatus,
    ScalingStoppedByEnum,
    SourceEnum,
)
from gpustack.schemas.workers import Worker, WorkerStateEnum
from gpustack.server import controllers
from gpustack.server.coordinator import leadership
from gpustack.server.replicas import replica_drain, replica_drain_ops
from gpustack.server.coordinator import LocalCoordinator
from gpustack.server.replicas import scaling_intent
from gpustack.server.services import ModelInstanceService
from gpustack.server.replicas.replica_drain import (
    DrainTracker,
    ReplicaLoad,
    parse_replica_load,
    removal_cost,
    replica_is_idle,
)

State = ModelInstanceStateEnum
IDLE = ReplicaLoad(in_flight=0)
BUSY = ReplicaLoad(in_flight=1)

VLLM_METRICS = """\
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{{engine="0"}} {running}
# TYPE vllm:num_requests_waiting gauge
vllm:num_requests_waiting{{engine="0"}} {waiting}
# TYPE vllm:kv_cache_usage_perc gauge
vllm:kv_cache_usage_perc{{engine="0"}} {kv}
"""


@pytest.fixture(autouse=True)
def autoscaling(monkeypatch):
    """A plugin carries out the policies unless a test says otherwise."""
    monkeypatch.setattr(scaling_intent, "_autoscaling_provided", True)


@pytest_asyncio.fixture
async def session(monkeypatch):
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as connection:
        await connection.run_sync(
            lambda c: SQLModel.metadata.create_all(
                c,
                tables=[
                    table
                    for name, table in SQLModel.metadata.tables.items()
                    if name
                    in (
                        "models",
                        "model_instances",
                        "workers",
                        "model_files",
                        "modelinstancemodelfilelink",
                        "modelinstancedraftmodelfilelink",
                        "model_route_targets",
                        "model_routes",
                        "principals",
                    )
                ],
            )
        )

    @asynccontextmanager
    async def other_session():
        async with AsyncSession(engine, expire_on_commit=False) as opened:
            yield opened

    async def rank(instances, model, **kwargs):
        return [
            controllers.ModelInstanceScore(model_instance=i, score=0) for i in instances
        ]

    monkeypatch.setattr(controllers, "async_session", other_session)
    monkeypatch.setattr(controllers, "find_scale_down_candidates", rank)

    async def no_gateway(model_id, instance_ids):
        return {}

    async def local_cluster(session, cluster_id):
        return None

    monkeypatch.setattr(replica_drain_ops, "_replica_drains", DrainTracker())
    monkeypatch.setattr(replica_drain_ops, "read_gateway_loads", no_gateway)
    monkeypatch.setattr(controllers, "get_cluster_registry", local_cluster)
    async with AsyncSession(engine, expire_on_commit=False) as opened:
        yield opened
    await engine.dispose()


@pytest.fixture
def loads(monkeypatch):
    """Per-instance load; a missing entry is one that cannot be read."""
    values = {}

    async def targets(session, instances):
        return {instance.id: [] for instance in instances}

    async def sample(requested, problems=None):
        return {instance_id: values.get(instance_id) for instance_id in requested}

    monkeypatch.setattr(replica_drain_ops, "load_scrape_targets", targets)
    monkeypatch.setattr(replica_drain_ops, "sample_replica_loads", sample)
    return values


async def _deploy(session, states, *, replicas, policy=None, **instance_fields):
    worker = Worker(
        id=1,
        name="w1",
        hostname="w1",
        ip="10.0.0.1",
        ifname="eth0",
        port=10150,
        worker_uuid="w1",
        cluster_id=1,
        state=WorkerStateEnum.READY,
        heartbeat_time=datetime.now(timezone.utc),
        labels={},
    )
    model = Model(
        id=1,
        name="m",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/m",
        backend="vLLM",
        cluster_id=1,
        replicas=replicas,
        autoscaling_policy=policy,
    )
    session.add_all([worker, model])
    for index, state in enumerate(states, start=1):
        session.add(
            ModelInstance(
                id=index,
                name=f"m-{index}",
                model_id=1,
                model_name="m",
                source=SourceEnum.HUGGING_FACE,
                huggingface_repo_id="org/m",
                cluster_id=1,
                state=state,
                worker_id=None if state == State.PENDING else 1,
                worker_ip="10.0.0.1",
                ports=[40000 + index],
                port=40000 + index,
                **instance_fields,
            )
        )
    await session.commit()
    return model


async def _instances(session):
    rows = await session.exec(
        select(ModelInstance)
        .order_by(ModelInstance.id)
        .execution_options(populate_existing=True)
    )
    return {row.id: row for row in rows.all()}


async def _backdate(session, seconds):
    """Move every drain ``seconds`` into its past, with a fresh reading due."""
    for instance in (await _instances(session)).values():
        if instance.draining_since is not None:
            instance.draining_since = datetime.now(timezone.utc) - timedelta(
                seconds=seconds
            )
            session.add(instance)
    await session.commit()


@pytest.fixture
def every_reading_counts(monkeypatch):
    monkeypatch.setattr(replica_drain, "DRAIN_SAMPLE_INTERVAL_SECONDS", 0)


POLICY = AutoscalingPolicy(enabled=True, min_replicas=1, max_replicas=4)


@pytest.mark.asyncio
@pytest.mark.parametrize("policy", [None, POLICY])
@pytest.mark.parametrize(
    "state", [State.ERROR, State.UNREACHABLE, State.PENDING, State.STARTING]
)
async def test_an_unhealthy_replica_keeps_its_place(session, loads, state, policy):
    model = await _deploy(session, [State.RUNNING, state], replicas=2, policy=policy)
    for _ in range(3):
        await controllers.sync_replicas(session, model)
    instances = await _instances(session)
    assert set(instances) == {1, 2}
    assert all(i.draining_since is None for i in instances.values())


@pytest.mark.asyncio
async def test_a_draining_replica_is_replaced_and_never_revived(session, loads):
    model = await _deploy(
        session, [State.RUNNING, State.RUNNING], replicas=1, policy=POLICY
    )
    loads.update({1: IDLE, 2: BUSY})
    await controllers.sync_replicas(session, model)
    marked = (await _instances(session))[1].draining_since
    assert marked is not None

    model.replicas = 2
    session.add(model)
    await session.commit()
    await controllers.sync_replicas(session, model)
    await controllers.sync_replicas(session, model)

    instances = await _instances(session)
    assert len(instances) == 3
    assert instances[1].draining_since == marked
    assert instances[3].state == State.PENDING


@pytest.mark.asyncio
async def test_a_long_stream_holds_its_replica_until_it_ends(
    session, loads, every_reading_counts
):
    model = await _deploy(
        session, [State.RUNNING, State.RUNNING], replicas=1, policy=POLICY
    )
    loads.update({1: BUSY, 2: ReplicaLoad(in_flight=5)})
    assert await controllers.sync_replicas(session, model) > 0
    await _backdate(session, 60)
    for _ in range(4):
        assert await controllers.sync_replicas(session, model) is not None
        instances = await _instances(session)
        assert instances[1].state == State.RUNNING
        assert instances[1].distributed_servers is None
        assert controllers._gateway_registrable_instances(
            model, list(instances.values())
        ) == [instances[2]]

    loads[1] = IDLE
    await controllers.sync_replicas(session, model)
    assert 1 in await _instances(session), "one idle reading is not enough"
    await controllers.sync_replicas(session, model)
    assert set(await _instances(session)) == {2}


@pytest.mark.asyncio
async def test_the_upstream_of_a_draining_replica_outlives_its_route(
    session, loads, monkeypatch
):
    """A route that still names a removed upstream fails its requests."""
    monkeypatch.setattr(
        controllers, "get_cluster_registry", AsyncMock(return_value=None)
    )

    async def names():
        upstreams, workers = await controllers._model_gateway_registry_inputs(
            session, model
        )
        registries = controllers.mcp_handler.model_instances_registry_list(
            upstreams, workers, include_draining=True
        )
        routed = await controllers.calculate_model_destinations(session, model)
        return (
            {registry.name for _, _, registry in registries},
            {registry.name for _, _, registry in routed},
            await controllers.calculate_model_ai_proxy_services(session, model),
        )

    model = await _deploy(
        session, [State.RUNNING, State.RUNNING], replicas=1, policy=POLICY
    )
    loads.update({1: BUSY, 2: ReplicaLoad(in_flight=5)})
    await controllers.sync_replicas(session, model)

    upstreams, routed, credentials = await names()
    assert len(upstreams) == len(credentials) == 2
    assert len(routed) == 1 and routed < upstreams

    draining = (await _instances(session))[1]
    draining.distributed_servers = DistributedServers(workloads=[], stop_requested=True)
    await session.commit()
    upstreams, routed, credentials = await names()
    assert upstreams == routed and len(credentials) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("state", [State.STARTING, State.SLEEPING, State.UNREACHABLE])
async def test_a_replica_has_its_upstream_and_credential_before_a_route_names_it(
    session, loads, monkeypatch, state
):
    """The gateway applies the route, the upstream and the credential in no
    fixed order, so the last two exist before the replica can be routed to."""
    monkeypatch.setattr(
        controllers, "get_cluster_registry", AsyncMock(return_value=None)
    )
    model = await _deploy(session, [State.RUNNING, state], replicas=2)
    upstreams, workers = await controllers._model_gateway_registry_inputs(
        session, model
    )
    upstream_names = {
        registry.get_service_name()
        for _, _, registry in controllers.mcp_handler.model_instances_registry_list(
            upstreams, workers, include_draining=True
        )
    }
    routed = await controllers.calculate_model_destinations(session, model)
    credentials = await controllers.calculate_model_ai_proxy_services(session, model)

    assert [registry.name for _, _, registry in routed] == ["model-1-1"]
    assert credentials == upstream_names == {"model-1-1.static", "model-1-2.static"}


def test_a_new_address_brings_the_model_pass_that_registers_it():
    """Its upstream and credential are written while the replica starts."""
    instance = ModelInstance(
        id=2,
        name="m-2",
        model_id=1,
        model_name="m",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/m",
        cluster_id=1,
        state=State.STARTING,
        worker_id=1,
        worker_ip="10.0.0.1",
        port=40002,
    )
    changed = controllers.Event(
        type=controllers.EventType.UPDATED,
        data=instance,
        changed_fields={"port": (None, 40002), "state": ("initializing", "starting")},
    )
    unchanged = controllers.Event(
        type=controllers.EventType.UPDATED,
        data=instance,
        changed_fields={"state_message": ("", "loading")},
    )
    assert controllers._replica_address_changed(changed)
    assert not controllers._replica_address_changed(unchanged)


@pytest.mark.asyncio
async def test_an_unreadable_load_is_not_an_idle_one(
    session, loads, every_reading_counts
):
    model = await _deploy(
        session, [State.RUNNING, State.RUNNING], replicas=1, policy=POLICY
    )
    loads.update({1: IDLE, 2: BUSY})
    await controllers.sync_replicas(session, model)
    await _backdate(session, 60)
    for load in (IDLE, None, IDLE, None, None):
        loads[1] = load
        await controllers.sync_replicas(session, model)
        assert 1 in await _instances(session)


@pytest.mark.asyncio
@pytest.mark.parametrize("moved", [(8.0,), (0.0,), ()])
async def test_requests_between_two_readings_start_the_count_over(
    session, loads, every_reading_counts, moved
):
    """A withdrawal that did not take effect shows only in the finished count."""
    model = await _deploy(
        session, [State.RUNNING, State.RUNNING], replicas=1, policy=POLICY
    )
    loads.update({1: ReplicaLoad(0, finished=(7.0,)), 2: BUSY})
    await controllers.sync_replicas(session, model)
    await _backdate(session, 60)
    await controllers.sync_replicas(session, model)
    loads[1] = ReplicaLoad(0, finished=moved)
    for _ in range(2):
        await controllers.sync_replicas(session, model)
        assert 1 in await _instances(session)
    await controllers.sync_replicas(session, model)
    assert set(await _instances(session)) == {2}


def _gateway(in_flight=0.0, quiet=100.0):
    """A gateway reading taken at 1000, of a replica withdrawn at 900."""
    return GatewayLoad(GatewayLoadStatus.KNOWN, in_flight, 1000 - quiet, 1000)


@pytest.mark.parametrize(
    "load, gateway, engine_reports, idle",
    [
        (IDLE, _gateway(), True, True),
        (IDLE, _gateway(in_flight=1), True, False),
        (BUSY, _gateway(), True, False),
        # A count that cannot be read is not zero; one that does not exist
        # leaves the decision to the engine.
        (IDLE, UNKNOWN, True, False),
        (IDLE, UNAVAILABLE, True, True),
        (None, UNAVAILABLE, False, False),
        # An engine that should answer and does not may be busy.
        (None, _gateway(), True, False),
        (None, _gateway(), False, True),
        (None, _gateway(quiet=19), False, False),
        (None, _gateway(in_flight=1), False, False),
        (None, UNKNOWN, False, False),
    ],
)
def test_the_gateway_has_a_say_in_what_is_idle(load, gateway, engine_reports, idle):
    assert (
        replica_is_idle(load, gateway, engine_reports=engine_reports, withdrawn_at=900)
        is idle
    )


def test_quiet_time_before_the_withdrawal_does_not_count():
    assert not replica_is_idle(
        None, _gateway(quiet=500), engine_reports=False, withdrawn_at=985
    )


@pytest.mark.asyncio
async def test_a_backend_without_metrics_leaves_once_the_gateway_is_quiet(
    session, loads, every_reading_counts, monkeypatch
):
    model = await _deploy(
        session, [State.RUNNING, State.RUNNING], replicas=1, policy=POLICY
    )
    model.backend = "Custom"
    session.add(model)
    await session.commit()
    in_flight = 1.0

    async def gateway(model_id, instance_ids):
        now = datetime.now(timezone.utc).timestamp()
        load = GatewayLoad(GatewayLoadStatus.KNOWN, in_flight, now - 50, now)
        return {instance_id: load for instance_id in instance_ids}

    monkeypatch.setattr(replica_drain_ops, "read_gateway_loads", gateway)
    await controllers.sync_replicas(session, model)
    await _backdate(session, 60)
    for _ in range(3):
        await controllers.sync_replicas(session, model)
    assert len(await _instances(session)) == 2
    in_flight = 0.0
    for _ in range(2):
        await controllers.sync_replicas(session, model)
    assert len(await _instances(session)) == 1


@pytest.mark.asyncio
async def test_a_drain_ends_at_its_timeout(session, loads, every_reading_counts):
    policy = POLICY.model_copy(update={"drain_timeout_sec": 120})
    model = await _deploy(
        session, [State.RUNNING, State.RUNNING], replicas=1, policy=policy
    )
    loads.update({1: BUSY, 2: ReplicaLoad(in_flight=5)})
    await controllers.sync_replicas(session, model)
    await _backdate(session, 119)
    due = await controllers.sync_replicas(session, model)
    assert due <= 1 and 1 in await _instances(session)
    await _backdate(session, 121)
    await controllers.sync_replicas(session, model)
    assert set(await _instances(session)) == {2}


@pytest.mark.asyncio
async def test_nothing_is_measured_before_the_endpoint_is_withdrawn(session, loads):
    model = await _deploy(
        session, [State.RUNNING, State.RUNNING], replicas=1, policy=POLICY
    )
    loads.update({1: IDLE, 2: BUSY})
    due = await controllers.sync_replicas(session, model)
    assert 4 < due <= replica_drain.DRAIN_PROPAGATION_GRACE_SECONDS
    assert replica_drain_ops._replica_drains._idle == {}


@pytest.mark.asyncio
async def test_removing_the_policy_does_not_cut_a_drain(
    session, loads, every_reading_counts
):
    model = await _deploy(
        session,
        [State.RUNNING, State.RUNNING],
        replicas=1,
        policy=POLICY,
        distributed_servers=DistributedServers(workloads=[]),
    )
    loads.update({1: BUSY, 2: ReplicaLoad(in_flight=5)})
    await controllers.sync_replicas(session, model)
    model.autoscaling_policy = None
    session.add(model)
    await session.commit()
    await _backdate(session, 120)
    await controllers.sync_replicas(session, model)
    assert 1 in await _instances(session)


@pytest.mark.asyncio
async def test_a_deployment_without_a_policy_deletes_its_surplus_at_once(
    session, loads
):
    model = await _deploy(session, [State.RUNNING, State.RUNNING], replicas=1)
    assert await controllers.sync_replicas(session, model) is None
    assert len(await _instances(session)) == 1


@pytest.mark.asyncio
async def test_replicas_that_never_served_go_first_and_at_once(session, loads):
    model = await _deploy(
        session,
        [State.RUNNING, State.STARTING, State.PENDING, State.RUNNING],
        replicas=2,
        policy=POLICY,
    )
    await controllers.sync_replicas(session, model)
    instances = await _instances(session)
    assert set(instances) == {1, 4}
    assert all(i.draining_since is None for i in instances.values())


@pytest.mark.asyncio
async def test_the_row_stays_until_the_worker_confirms_the_runtime_is_gone(
    session, loads, every_reading_counts
):
    model = await _deploy(
        session, [State.RUNNING, State.RUNNING], replicas=1, policy=POLICY
    )
    worker = await Worker.one_by_id(session, 1)
    worker.system_principal_id = 7
    session.add(worker)
    await session.commit()
    loads.update({1: IDLE, 2: BUSY})
    await controllers.sync_replicas(session, model)
    await _backdate(session, 60)
    await controllers.sync_replicas(session, model)
    due = await controllers.sync_replicas(session, model)

    leaving = (await _instances(session))[1]
    guard = leaving.distributed_servers.legacy_stop
    assert guard.worker_principal_ids == {1: 7}
    assert due == replica_drain_ops._STOP_CONFIRMATION_RECHECK_SECONDS

    servers = leaving.distributed_servers.model_copy(deep=True)
    servers.legacy_stop.confirmed_worker_ids = [1]
    await leaving.update(session, {"distributed_servers": servers})
    await controllers.sync_replicas(session, model)
    assert set(await _instances(session)) == {2}


@pytest.mark.asyncio
async def test_a_drain_that_is_called_off_keeps_the_replica_and_not_its_stand_in(
    session, loads, every_reading_counts
):
    model = await _deploy(
        session, [State.RUNNING, State.RUNNING], replicas=2, policy=POLICY
    )
    loads.update({1: IDLE, 2: BUSY})
    first = (await _instances(session))[1]
    await first.update(
        session, {"draining_since": datetime.now(timezone.utc) - timedelta(seconds=30)}
    )
    await controllers.sync_replicas(session, model)
    assert (await _instances(session))[3].state == State.PENDING

    (resumed,) = await ModelInstanceService(session).resume_drained([1, 2, 99])
    assert resumed.id == 1
    await controllers.sync_replicas(session, model)
    instances = await _instances(session)
    assert set(instances) == {1, 2}
    assert all(i.draining_since is None for i in instances.values())
    # A later drain is measured from the start.
    assert replica_drain_ops._replica_drains.observe(1, IDLE, True) is False


@pytest.mark.asyncio
async def test_a_replica_that_was_told_to_stop_is_not_resumed(session, loads):
    await _deploy(
        session,
        [State.RUNNING, State.RUNNING],
        replicas=1,
        policy=POLICY,
        draining_since=datetime.now(timezone.utc),
    )
    worker = await Worker.one_by_id(session, 1)
    worker.system_principal_id = 7
    session.add(worker)
    await session.commit()
    service = ModelInstanceService(session)
    assert await service.stop_drained([1]) == []
    assert [i.id for i in await service.resume_drained([1, 2])] == [2]
    assert (await _instances(session))[1].draining_since is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("confirms", [True, False])
async def test_only_the_leader_ends_a_drain_and_says_in_which_epoch(
    session, loads, monkeypatch, confirms
):
    await _deploy(
        session,
        [State.RUNNING, State.RUNNING],
        replicas=1,
        policy=POLICY,
        draining_since=datetime.now(timezone.utc),
    )
    worker = await Worker.one_by_id(session, 1)
    worker.system_principal_id = 7 if confirms else None
    session.add(worker)
    await session.commit()
    coordinator = LocalCoordinator()
    monkeypatch.setattr(leadership, "_coordinator", coordinator)
    epochs = {"now": None}

    async def leader_epoch(session, for_write=True):
        return epochs["now"]

    monkeypatch.setattr(coordinator, "leader_epoch", leader_epoch)
    service = ModelInstanceService(session)
    assert await service.stop_drained([1, 99]) == [99]
    session.expire_all()
    assert (await _instances(session))[1].distributed_servers is None

    epochs["now"] = 5
    absent = await service.stop_drained([1])
    if not confirms:
        assert absent == [1]
        return
    row = (await _instances(session))[1]
    assert row.distributed_servers.stop_epoch == 5
    # A teardown that somebody asks for is not the leader's to hold up.
    await service.request_stop([row])
    session.expire_all()
    servers = (await _instances(session))[1].distributed_servers
    assert (servers.stop_epoch, servers.legacy_stop is None) == (None, False)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "told, removed",
    [("no source", 2), ({}, 2), (None, 2), ({2: 1}, 1), ({1: 1}, 2)],
)
async def test_requests_on_their_way_decide_between_idle_replicas(
    session, loads, told, removed
):
    async def tell(model_id):
        return told

    forget = None
    if told != "no source":
        forget = gateway_load.add_request_source(tell)
    try:
        model = await _deploy(
            session, [State.RUNNING, State.RUNNING], replicas=1, policy=POLICY
        )
        loads.update({1: IDLE, 2: IDLE})
        await controllers.sync_replicas(session, model)
    finally:
        if forget:
            forget()
    instances = await _instances(session)
    draining = [i for i, row in instances.items() if row.draining_since is not None]
    assert draining == [removed]


@pytest.mark.asyncio
async def test_a_user_stop_of_managed_workloads_carries_no_epoch(session, loads):
    await _deploy(session, [State.RUNNING], replicas=1, policy=POLICY)
    row = (await _instances(session))[1]
    await row.update(
        session,
        {
            "distributed_servers": DistributedServers(
                workloads=[
                    ModelInstanceWorkload(
                        name="engine",
                        worker_id=1,
                        dp_rank_placements=[
                            DPRankPlacement(
                                dp_rank=0, node_rank=0, api_port=40000, gpu_indexes=[0]
                            )
                        ],
                        state=ModelInstanceWorkloadStateEnum.RUNNING,
                    )
                ],
                stop_epoch=5,
            )
        },
    )
    await ModelInstanceService(session).request_stop([row])
    session.expire_all()
    servers = (await _instances(session))[1].distributed_servers
    assert (servers.stop_requested, servers.stop_epoch) == (True, None)


@pytest.mark.asyncio
async def test_a_single_server_leads_in_epoch_zero(monkeypatch):
    monkeypatch.setattr(leadership, "_coordinator", None)
    assert await leadership.leader_epoch(None) == 0
    coordinator = LocalCoordinator()
    leadership.set_coordinator(coordinator)
    assert await leadership.leader_epoch(None) is None
    await coordinator.acquire_leadership(30)
    assert await leadership.leader_epoch(None) == 0


@pytest.mark.asyncio
async def test_a_lost_worker_does_not_hold_a_finished_drain(session, loads):
    model = await _deploy(
        session, [State.RUNNING, State.UNREACHABLE], replicas=1, policy=POLICY
    )
    worker = await Worker.one_by_id(session, 1)
    worker.system_principal_id = 7
    worker.state = WorkerStateEnum.UNREACHABLE
    session.add(worker)
    await session.commit()
    await controllers.sync_replicas(session, model)
    assert (await _instances(session))[2].draining_since is not None
    await _backdate(session, 400)
    await controllers.sync_replicas(session, model)
    assert set(await _instances(session)) == {1}


@pytest.mark.asyncio
async def test_a_restart_in_progress_does_not_take_the_other_replicas(session, loads):
    """``restarting_since`` can outlive the restart that set it."""
    model = await _deploy(
        session,
        [State.RUNNING, State.RUNNING],
        replicas=1,
        policy=POLICY,
        distributed_servers=DistributedServers(workloads=[]),
    )
    model.restarting_since = datetime.now(timezone.utc)
    session.add(model)
    await session.commit()
    loads.update({1: IDLE, 2: BUSY})
    await controllers.sync_replicas(session, model)
    await controllers.sync_replicas(session, model)
    instances = await _instances(session)
    assert instances[1].draining_since is not None
    assert instances[2].draining_since is None


def _candidate(id, state=State.RUNNING, worker_id=1):
    return ModelInstance(
        id=id,
        name=str(id),
        model_id=1,
        model_name="m",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/m",
        state=state,
        worker_id=worker_id,
    )


def test_a_replica_that_requests_are_on_their_way_to_is_removed_last():
    """Whether its engine does not count them yet or reports nothing at all."""
    for load in (ReplicaLoad(0, 0.0), None):
        busy = removal_cost(_candidate(1), load, 0, 1)
        assert busy > removal_cost(_candidate(2), load, 9)
    # What the engine has counted by now is not counted twice.
    load = ReplicaLoad(2, 0.0)
    assert removal_cost(_candidate(1), load, 0, 2) == removal_cost(
        _candidate(1), load, 0
    )


def test_removal_order():
    expected = [
        (_candidate(1, State.PENDING, worker_id=None), None, 9),
        (_candidate(2, State.STARTING), None, 9),
        (_candidate(3, State.UNREACHABLE), None, 9),
        (_candidate(4), ReplicaLoad(0, 0.1), 9),
        (_candidate(5), ReplicaLoad(0, 0.6), 0),
        (_candidate(6), ReplicaLoad(2, 0.0), 1),
        (_candidate(7), ReplicaLoad(2, 0.0), 2),
        (_candidate(8), None, 0),
    ]
    ranked = sorted(reversed(expected), key=lambda item: removal_cost(*item))
    assert [item[0].id for item in ranked] == [1, 2, 3, 4, 5, 6, 7, 8]


@pytest.mark.parametrize(
    "text, expected",
    [
        (
            VLLM_METRICS.format(running=2, waiting=1, kv=0.5),
            ReplicaLoad(3, 0.5, waiting=1),
        ),
        (VLLM_METRICS.format(running=0, waiting=0, kv=0), ReplicaLoad(0, 0)),
        (VLLM_METRICS.format(running="NaN", waiting=0, kv=0), None),
        ("vllm:num_requests_running 0\n", None),
        (
            "sglang:num_running_reqs 0\nsglang:num_queue_reqs 0\n"
            "sglang:num_grammar_queue_reqs 2\n",
            ReplicaLoad(2),
        ),
        (
            "sglang:num_running_reqs 0\nsglang:num_queue_reqs 0\n"
            "sglang:num_prefill_inflight_queue_reqs 3\n"
            "sglang:num_prefill_bootstrap_queue_reqs 1\n",
            ReplicaLoad(4, handoffs=3),
        ),
        (
            "sglang:num_running_reqs 0\nsglang:num_queue_reqs 0\n"
            "sglang:num_decode_prealloc_queue_reqs 1\n"
            "sglang:num_decode_transfer_queue_reqs 1\n",
            ReplicaLoad(2),
        ),
        (
            VLLM_METRICS.format(running=0, waiting=0, kv=0)
            + "# TYPE vllm:request_success_total counter\n"
            'vllm:request_success_total{finished_reason="stop"} 5\n'
            'vllm:request_success_total{finished_reason="abort"} 2\n'
            'vllm:request_success_created{finished_reason="stop"} 1.7e9\n',
            ReplicaLoad(0, 0, finished=(7.0,)),
        ),
        (
            "sglang:num_running_reqs 0\nsglang:num_queue_reqs 0\n"
            "# TYPE sglang:num_requests_total counter\nsglang:num_requests_total 3\n",
            ReplicaLoad(0, finished=(3.0,)),
        ),
        ("", None),
        ("not metrics {{{", None),
    ],
)
def test_parse_replica_load(text, expected):
    assert parse_replica_load(text) == expected


@pytest.mark.asyncio
async def test_scrapes_bound_concurrent_connections_and_reuse_them(monkeypatch):
    monkeypatch.setattr(replica_drain, "_SCRAPE_CONCURRENCY", 2)
    active = peak = 0
    transports = set()

    async def metrics(request):
        nonlocal active, peak
        transports.add(request.transport)
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.01)
        active -= 1
        return web.Response(text=VLLM_METRICS.format(running=0, waiting=0, kv=0.0))

    app = web.Application()
    app.router.add_get("/metrics", metrics)
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1").start()
        (address,) = runner.addresses
        target = replica_drain._ScrapeTarget(f"http://127.0.0.1:{address[1]}/metrics")
        readings = await replica_drain.sample_replica_loads(
            {instance_id: [target] for instance_id in range(8)}
        )
    finally:
        await runner.cleanup()
    assert list(readings.values()) == [ReplicaLoad(0, 0.0)] * 8
    assert peak == 2
    assert len(transports) == 2


@pytest.mark.asyncio
async def test_loads_are_read_from_the_engine(unused_tcp_port):
    async def metrics(request):
        return web.Response(text=VLLM_METRICS.format(running=1, waiting=0, kv=0.2))

    async def metrics_without_counts():
        return web.Response(text="")

    app = web.Application()
    app.router.add_get("/metrics", metrics)
    app.router.add_get("/empty", lambda request: metrics_without_counts())
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", unused_tcp_port).start()
    up = replica_drain._ScrapeTarget(f"http://127.0.0.1:{unused_tcp_port}/metrics")
    down = replica_drain._ScrapeTarget("http://127.0.0.1:1/metrics")
    broken = replica_drain._ScrapeTarget(f"http://127.0.0.1:{unused_tcp_port}/none")
    empty = replica_drain._ScrapeTarget(f"http://127.0.0.1:{unused_tcp_port}/empty")
    problems = {}
    try:
        assert await asyncio.wait_for(
            replica_drain.sample_replica_loads(
                {
                    1: [up],
                    2: [down],
                    3: [],
                    4: [up, up],
                    5: [up, down],
                    6: [broken],
                    7: [empty],
                },
                problems,
            ),
            10,
        ) == {
            1: ReplicaLoad(1, 0.2),
            2: None,
            3: None,
            4: ReplicaLoad(2, 0.2),
            5: None,
            6: None,
            7: None,
        }
    finally:
        await runner.cleanup()

    # Whoever waits for the replica can say why it is not known.
    address = f"http://127.0.0.1:{unused_tcp_port}"
    unread = "http://127.0.0.1:1/metrics could not be read (ClientConnectorError)"
    assert problems == {
        2: unread,
        3: "no address to read its metrics from",
        5: unread,
        6: f"{address}/none answered 404",
        7: f"{address}/empty shows no counts of requests",
    }


def _idle_zero(model):
    model.replicas = 0
    model.scaling_status = ScalingStatus(scaled_to_zero_at=datetime.now(timezone.utc))


@pytest.mark.asyncio
async def test_an_idle_deployment_finishes_its_requests_before_it_stops(
    session, loads, every_reading_counts
):
    model = await _deploy(session, [State.RUNNING], replicas=1, policy=POLICY)
    _idle_zero(model)
    await session.commit()
    loads[1] = BUSY

    assert await controllers.sync_replicas(session, model) > 0
    assert (await _instances(session))[1].draining_since is not None
    await _backdate(session, 60)
    for _ in range(3):
        assert await controllers.sync_replicas(session, model) > 0
    loads[1] = IDLE
    assert await controllers.sync_replicas(session, model) > 0
    assert 1 in await _instances(session), "one idle reading is not enough"
    assert await controllers.sync_replicas(session, model) is None
    assert await _instances(session) == {}


async def _with_confirming_worker(session, **fields):
    worker = await Worker.one_by_id(session, 1)
    worker.system_principal_id = 7
    for name, value in fields.items():
        setattr(worker, name, value)
    session.add(worker)
    await session.commit()


async def _confirm_stop(session, instance_id):
    row = (await _instances(session))[instance_id]
    servers = row.distributed_servers.model_copy(deep=True)
    servers.legacy_stop.confirmed_worker_ids = [1]
    await row.update(session, {"distributed_servers": servers})


async def _told_to_stop_at_zero(session, loads):
    model = await _deploy(session, [State.RUNNING], replicas=1, policy=POLICY)
    _idle_zero(model)
    await _with_confirming_worker(session)
    loads[1] = IDLE
    await controllers.sync_replicas(session, model)
    await _backdate(session, 60)
    for _ in range(replica_drain.DRAIN_IDLE_SAMPLES):
        due = await controllers.sync_replicas(session, model)
    assert due == replica_drain_ops._STOP_CONFIRMATION_RECHECK_SECONDS
    row = (await _instances(session))[1]
    assert row.distributed_servers.legacy_stop is not None
    return model


@pytest.mark.asyncio
@pytest.mark.parametrize("server_restarts", [False, True])
async def test_an_idle_deployment_keeps_its_gpus_until_the_worker_confirms(
    session, loads, every_reading_counts, monkeypatch, server_restarts
):
    model = await _told_to_stop_at_zero(session, loads)
    token = (await _instances(session))[1].distributed_servers.legacy_stop.token
    if server_restarts:
        monkeypatch.setattr(replica_drain_ops, "_replica_drains", DrainTracker())
    # An engine that is ending answers nothing any more.
    loads.clear()
    for _ in range(3):
        due = await controllers.sync_replicas(session, model)
        assert due == replica_drain_ops._STOP_CONFIRMATION_RECHECK_SECONDS
    row = (await _instances(session))[1]
    assert row.distributed_servers.legacy_stop.token == token, "it is told once"

    await _confirm_stop(session, 1)
    assert await controllers.sync_replicas(session, model) is None
    assert await _instances(session) == {}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "lost",
    [
        {"state": WorkerStateEnum.UNREACHABLE},
        {"heartbeat_time": datetime(2020, 1, 1, tzinfo=timezone.utc)},
    ],
)
async def test_a_lost_worker_does_not_hold_an_idle_deployment(
    session, loads, every_reading_counts, lost
):
    model = await _told_to_stop_at_zero(session, loads)
    await _with_confirming_worker(session, **lost)
    assert await controllers.sync_replicas(session, model) is None
    assert await _instances(session) == {}


@pytest.mark.asyncio
async def test_a_deployment_started_again_while_it_stops_gets_a_new_replica(
    session, loads, every_reading_counts
):
    model = await _told_to_stop_at_zero(session, loads)
    model = await session.get(Model, 1)
    model.replicas, model.scaling_status = 1, None
    session.add(model)
    await session.commit()
    await controllers.sync_replicas(session, model)
    instances = await _instances(session)
    assert {i: row.state for i, row in instances.items()} == {
        1: State.RUNNING,
        2: State.PENDING,
    }
    await _confirm_stop(session, 1)
    await controllers.sync_replicas(session, model)
    assert set(await _instances(session)) == {2}


@pytest.mark.asyncio
@pytest.mark.parametrize("to_zero", [True, False])
async def test_a_replica_that_does_not_serve_yet_holds_its_gpus_too(
    session, loads, to_zero
):
    """One without a Worker holds nothing. The Worker of one that has no
    container yet confirms at once that there is none."""
    states = [State.PENDING, State.SCHEDULED, State.STARTING]
    if not to_zero:
        states.append(State.RUNNING)
    model = await _deploy(session, states, replicas=1, policy=POLICY)
    if to_zero:
        _idle_zero(model)
    await _with_confirming_worker(session)
    due = await controllers.sync_replicas(session, model)
    assert due == replica_drain_ops._STOP_CONFIRMATION_RECHECK_SECONDS
    instances = await _instances(session)
    assert set(instances) == ({2, 3} if to_zero else {2, 3, 4})
    for instance_id in (2, 3):
        assert instances[instance_id].distributed_servers.legacy_stop is not None
        await _confirm_stop(session, instance_id)
    await controllers.sync_replicas(session, model)
    assert set(await _instances(session)) == (set() if to_zero else {4})


@pytest.mark.asyncio
@pytest.mark.parametrize("busy_peer", [False, True])
async def test_scale_to_zero_reaps_a_failed_legacy_replica_after_both_workers_confirm(
    session, loads, busy_peer
):
    states = [State.ERROR, State.RUNNING] if busy_peer else [State.ERROR]
    model = await _deploy(session, states, replicas=0, policy=POLICY)
    if busy_peer:
        _idle_zero(model)
        loads[2] = BUSY
    session.add(
        Worker(
            id=2,
            name="w2",
            hostname="w2",
            ip="10.0.0.2",
            ifname="eth0",
            port=10150,
            worker_uuid="w2",
            cluster_id=1,
            state=WorkerStateEnum.READY,
            heartbeat_time=datetime.now(timezone.utc),
            system_principal_id=8,
        )
    )
    await _with_confirming_worker(session)

    row = (await _instances(session))[1]
    row.distributed_servers = DistributedServers(
        subordinate_workers=[ModelInstanceSubordinateWorker(worker_id=2)]
    )
    # Recovery orders every member to stop before deciding on a restart.
    servers = await ModelInstanceService(session)._legacy_stop_servers(row)
    await row.update(session, {"distributed_servers": servers})
    token = servers.legacy_stop.token
    assert row.draining_since is None

    assert await controllers.sync_replicas(session, model) > 0
    row = (await _instances(session))[1]
    assert row.draining_since is not None
    assert row.distributed_servers.legacy_stop.token == token

    await _confirm_stop(session, 1)
    assert await controllers.sync_replicas(session, model) > 0
    row = (await _instances(session))[1]
    servers = row.distributed_servers.model_copy(deep=True)
    servers.legacy_stop.confirmed_worker_ids.append(2)
    await row.update(session, {"distributed_servers": servers})

    await controllers.sync_replicas(session, model)
    assert set(await _instances(session)) == ({2} if busy_peer else set())


@pytest.mark.asyncio
@pytest.mark.parametrize("surplus", [State.STARTING, State.RUNNING])
async def test_a_busy_replica_drains_while_a_surplus_one_is_stopping(
    session, loads, every_reading_counts, surplus
):
    model = await _deploy(session, [State.RUNNING, surplus], replicas=1, policy=POLICY)
    await _with_confirming_worker(session)
    loads.update({1: BUSY, 2: IDLE})
    await controllers.sync_replicas(session, model)
    await _backdate(session, 60)
    for _ in range(replica_drain.DRAIN_IDLE_SAMPLES):
        await controllers.sync_replicas(session, model)
    rows = await _instances(session)
    assert rows[1].draining_since is None
    assert rows[2].distributed_servers.legacy_stop is not None

    _idle_zero(model)
    await session.commit()
    for _ in range(3):
        due = await controllers.sync_replicas(session, model)
        assert 0 < due <= replica_drain_ops._STOP_CONFIRMATION_RECHECK_SECONDS
        row = (await _instances(session))[1]
        assert row.draining_since is not None
        assert row.distributed_servers is None, "its request is not cut off"
        await _backdate(session, 60)

    # The other one goes as soon as it is confirmed, whatever this one does.
    await _confirm_stop(session, 2)
    await controllers.sync_replicas(session, model)
    assert set(await _instances(session)) == {1}
    loads[1] = IDLE
    for _ in range(replica_drain.DRAIN_IDLE_SAMPLES):
        await controllers.sync_replicas(session, model)
    assert (await _instances(session))[1].distributed_servers.legacy_stop is not None


@pytest.mark.asyncio
async def test_a_new_replica_drains_while_the_one_before_it_still_stops(
    session, loads, every_reading_counts
):
    model = await _told_to_stop_at_zero(session, loads)
    model = await session.get(Model, 1)
    model.replicas, model.scaling_status = 1, None
    session.add(model)
    await session.commit()
    await controllers.sync_replicas(session, model)
    new = (await _instances(session))[2]
    await new.update(
        session,
        {
            "state": State.RUNNING,
            "worker_id": 1,
            "worker_ip": "10.0.0.1",
            "ports": [40009],
            "port": 40009,
        },
    )
    loads[2] = BUSY
    _idle_zero(model)
    await session.commit()
    for _ in range(3):
        assert await controllers.sync_replicas(session, model) > 0
        row = (await _instances(session))[2]
        assert row.draining_since is not None
        assert row.distributed_servers is None, "its request is not cut off"
        await _backdate(session, 60)


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["stays at zero", "starts again", "deleted"])
async def test_a_stop_is_seen_through_without_the_policy(
    session, loads, every_reading_counts, change
):
    """Nothing but the next look notices a Worker that is lost before it confirms."""
    model = await _told_to_stop_at_zero(session, loads)
    model = await session.get(Model, 1)
    model.autoscaling_policy = None
    if change == "starts again":
        model.replicas, model.scaling_status = 1, None
    elif change == "deleted":
        model.deleted_at = datetime.now(timezone.utc)
    session.add(model)
    await session.commit()
    for _ in range(2):
        due = await controllers.sync_replicas(session, model)
        assert due == replica_drain_ops._STOP_CONFIRMATION_RECHECK_SECONDS
        assert 1 in await _instances(session)

    await _with_confirming_worker(session, state=WorkerStateEnum.UNREACHABLE)
    assert await controllers.sync_replicas(session, model) is None
    assert 1 not in await _instances(session)


@pytest.mark.asyncio
@pytest.mark.parametrize("passed_on", ["nothing", "to one gateway"])
async def test_a_gateway_without_traffic_does_not_keep_an_idle_deployment(
    session, loads, every_reading_counts, monkeypatch, passed_on
):
    """Kubernetes runs several gateways, and clients may reach one of them, or the
    Server itself. The others count no cluster then."""

    def series(name, reporter, value=1, **labels):
        now = time.time()
        return {
            "metric": {"__name__": name, "job": "j", "instance": reporter, **labels},
            "values": [[now - age, str(value)] for age in range(55, 0, -5)],
        }

    published = [
        series(gateway_load.SERVER_TRACKING, "server"),
        *(
            series(gateway_load.GATEWAY_TRACKING, gateway, ai_cluster="all")
            for gateway in ("gateway-1", "gateway-2")
        ),
        *(series("up", gateway, higress="g") for gateway in ("gateway-1", "gateway-2")),
    ]
    if passed_on != "nothing":
        cluster = "outbound|80||model-1-1.static"
        published += [
            series(gateway_load.ENVOY_STARTED, "gateway-1", 3, cluster_name=cluster),
            series(gateway_load.ENVOY_ACTIVE, "gateway-1", 0, cluster_name=cluster),
        ]

    async def query(client, base_url, promql, at):
        names = re.split("[^a-z_:]+", promql)
        found = [s for s in published if s["metric"]["__name__"] in names]
        if promql.startswith("count by"):
            return [{"metric": s["metric"], "value": [at, "1"]} for s in found]
        return found

    monkeypatch.setattr(gateway_load, "prometheus_url", lambda: "http://prometheus")
    monkeypatch.setattr(gateway_load, "gateway_enabled", lambda: True)
    monkeypatch.setattr(gateway_load, "query_instant", query)
    monkeypatch.setattr(
        replica_drain_ops, "read_gateway_loads", gateway_load.read_gateway_loads
    )
    model = await _deploy(session, [State.RUNNING], replicas=1, policy=POLICY)
    _idle_zero(model)
    await session.commit()
    loads[1] = IDLE

    await controllers.sync_replicas(session, model)
    await _backdate(session, 60)
    for _ in range(replica_drain.DRAIN_IDLE_SAMPLES):
        await controllers.sync_replicas(session, model)
    assert await _instances(session) == {}


def _waits(caplog):
    return [r.message for r in caplog.records if "does not stop yet" in r.message]


@pytest.fixture
def clock(monkeypatch):
    """What drains take for the time; a reading counts at any time."""
    now = [100.0]
    monkeypatch.setattr(
        replica_drain, "time", SimpleNamespace(monotonic=lambda: now[0])
    )
    return now


@pytest.mark.asyncio
@pytest.mark.parametrize("whole", [True, False], ids=["deployment", "replica"])
async def test_the_log_says_now_and_then_what_a_drain_waits_for(
    session, loads, every_reading_counts, monkeypatch, caplog, clock, whole
):
    async def gateway(model_id, instance_ids):
        missing = GatewayLoad(GatewayLoadStatus.UNKNOWN, reason="gateway-2 is away")
        return {instance_id: missing for instance_id in instance_ids}

    async def unread(targets, problems):
        problems.update({id: "engine-1 answered 500" for id in targets})
        return {id: None for id in targets}

    monkeypatch.setattr(replica_drain_ops, "read_gateway_loads", gateway)
    caplog.set_level("INFO")
    states = [State.RUNNING] * (1 if whole else 2)
    loads.update({1: IDLE, 2: BUSY})
    model = await _deploy(session, states, replicas=1, policy=POLICY)
    if whole:
        _idle_zero(model)
        await session.commit()
    who = "Model m" if whole else "Replica m-1 of model m"

    await controllers.sync_replicas(session, model)
    await _backdate(session, 60)
    for _ in range(5):
        await controllers.sync_replicas(session, model)
    known = "how many requests the gateways sent it is not known: gateway-2 is away"
    assert _waits(caplog) == [f"{who} does not stop yet: {known}"]

    monkeypatch.setattr(replica_drain_ops, "sample_replica_loads", unread)
    clock[0] += replica_drain.DRAIN_REPORT_INTERVAL_SECONDS - 1
    await controllers.sync_replicas(session, model)
    assert len(_waits(caplog)) == 1
    clock[0] += 1
    await controllers.sync_replicas(session, model)
    engine = "m-1: engine-1 answered 500" if whole else "engine-1 answered 500"
    assert _waits(caplog)[1:] == [
        f"{who} does not stop yet: the load of its engine is not known: {engine}; "
        f"{known}"
    ]

    await _backdate(session, POLICY.drain_timeout_sec + 1)
    await controllers.sync_replicas(session, model)
    assert caplog.records[-1].levelname != "ERROR"
    assert any(
        "stopping it now" in r.message and "gateway-2 is away" in r.message
        for r in caplog.records
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "replicas, named",
    [
        (3, "m-1: no answer, m-2: no answer, m-3: no answer"),
        (5, "m-1: no answer, m-2: no answer, m-3: no answer and 2 more"),
    ],
)
async def test_the_log_names_only_a_few_engines_that_cannot_be_read(
    session, loads, every_reading_counts, monkeypatch, caplog, clock, replicas, named
):
    async def unread(targets, problems):
        problems.update({id: "no answer" for id in targets})
        return {id: None for id in targets}

    monkeypatch.setattr(replica_drain_ops, "sample_replica_loads", unread)
    caplog.set_level("INFO")
    model = await _deploy(
        session, [State.RUNNING] * replicas, replicas=replicas, policy=POLICY
    )
    _idle_zero(model)
    await session.commit()
    for _ in range(3):
        await controllers.sync_replicas(session, model)
        await _backdate(session, 60)
    (line,) = _waits(caplog)
    assert line.endswith(f"the load of its engine is not known: {named}")


@pytest.mark.asyncio
async def test_a_drain_without_requests_is_not_worth_a_line(
    session, loads, every_reading_counts, caplog
):
    caplog.set_level("INFO")
    model = await _deploy(session, [State.RUNNING], replicas=1, policy=POLICY)
    _idle_zero(model)
    await session.commit()
    loads[1] = IDLE
    await controllers.sync_replicas(session, model)
    await _backdate(session, 60)
    for _ in range(replica_drain.DRAIN_IDLE_SAMPLES):
        await controllers.sync_replicas(session, model)
    assert await _instances(session) == {}
    assert _waits(caplog) == []


@pytest.mark.asyncio
async def test_the_log_counts_the_requests_a_drain_waits_for(
    session, loads, every_reading_counts, monkeypatch, caplog, clock
):
    async def gateway(model_id, instance_ids):
        return {id: GatewayLoad(GatewayLoadStatus.KNOWN, 3) for id in instance_ids}

    monkeypatch.setattr(replica_drain_ops, "read_gateway_loads", gateway)
    caplog.set_level("INFO")
    model = await _deploy(session, [State.RUNNING], replicas=1, policy=POLICY)
    _idle_zero(model)
    await session.commit()
    loads[1] = ReplicaLoad(2)
    await controllers.sync_replicas(session, model)
    await _backdate(session, 60)
    await controllers.sync_replicas(session, model)
    assert _waits(caplog) == [
        "Model m does not stop yet: its engine has 2 unfinished requests; "
        "the gateways and Servers count 3 unfinished requests"
    ]


@pytest.mark.asyncio
async def test_the_log_names_requests_that_come_and_go(
    session, loads, every_reading_counts, caplog, clock
):
    caplog.set_level("INFO")
    model = await _deploy(session, [State.RUNNING], replicas=1, policy=POLICY)
    _idle_zero(model)
    await session.commit()
    await controllers.sync_replicas(session, model)
    await _backdate(session, 60)
    for finished in (1.0, 2.0):
        loads[1] = ReplicaLoad(0, finished=(finished,))
        await controllers.sync_replicas(session, model)
    assert _waits(caplog) == [
        "Model m does not stop yet: its engine finished requests since the last "
        "reading"
    ]


@pytest.mark.asyncio
async def test_a_deployment_started_again_keeps_its_replica(session, loads):
    model = await _deploy(session, [State.RUNNING], replicas=1, policy=POLICY)
    _idle_zero(model)
    await session.commit()
    await controllers.sync_replicas(session, model)

    model.replicas = 1
    session.add(model)
    await ModelInstanceService(session).resume_drained([1])
    await controllers.sync_replicas(session, model)
    instances = await _instances(session)
    assert set(instances) == {1} and instances[1].draining_since is None


@pytest.mark.asyncio
async def test_a_user_stop_does_not_wait_for_requests(session, loads):
    model = await _deploy(session, [State.RUNNING], replicas=0, policy=POLICY)
    model.scaling_status = ScalingStatus(
        run_intent=ScalingRunIntentEnum.STOPPED, stopped_by=ScalingStoppedByEnum.USER
    )
    await session.commit()
    loads[1] = BUSY
    assert await controllers.sync_replicas(session, model) is None
    assert await _instances(session) == {}


@pytest.mark.asyncio
async def test_an_idle_group_stops_as_a_whole(
    session, loads, every_reading_counts, monkeypatch
):
    """Only its router is withdrawn, and no member goes before the others."""
    model = await _deploy(session, [State.RUNNING] * 3, replicas=1, policy=POLICY)
    roles = ["router", "prefill", "decode"]
    for instance, role in zip((await _instances(session)).values(), roles):
        instance.role, instance.group_id = role, "g"
    model.roles = [RoleSpec(name=role, replicas=1) for role in roles]
    _idle_zero(model)
    await session.commit()
    loads.update({2: IDLE, 3: BUSY})

    await controllers.sync_replicas(session, model)
    instances = await _instances(session)
    assert [i.draining_since is not None for i in instances.values()] == [
        True,
        False,
        False,
    ]
    await _backdate(session, 60)
    for _ in range(3):
        await controllers.sync_replicas(session, model)
        assert len(await _instances(session)) == 3
    loads[3] = IDLE
    for _ in range(2):
        assert len(await _instances(session)) == 3
        await controllers.sync_replicas(session, model)
    assert await _instances(session) == {}


# --- places of replicas that made room for another deployment ---


@pytest.mark.asyncio
async def test_a_displaced_place_stays_empty_until_it_is_released(session, loads):
    """The target stands, but nothing waits for GPUs that are promised away."""
    model = await _deploy(session, [State.RUNNING], replicas=4, policy=POLICY)
    model.scaling_status = ScalingStatus(displaced=3)
    session.add(model)
    await session.commit()
    await controllers.sync_replicas(session, model)
    assert set(await _instances(session)) == {1}

    model = await session.get(Model, 1)
    model.scaling_status = ScalingStatus(displaced=2)
    session.add(model)
    await session.commit()
    await controllers.sync_replicas(session, model)
    await controllers.sync_replicas(session, model)
    states = [i.state for i in (await _instances(session)).values()]
    assert states == [State.RUNNING, State.PENDING]
    assert (await session.get(Model, 1)).replicas == 4


@pytest.mark.asyncio
@pytest.mark.parametrize("policy", [None, AutoscalingPolicy(enabled=False)])
async def test_a_fixed_number_of_replicas_is_restored_in_full(session, loads, policy):
    model = await _deploy(session, [State.RUNNING], replicas=3, policy=policy)
    model.scaling_status = ScalingStatus(displaced=2)
    session.add(model)
    await session.commit()
    await controllers.sync_replicas(session, model)
    assert len(await _instances(session)) == 3


@pytest.mark.asyncio
async def test_places_nobody_can_release_are_filled(session, loads, monkeypatch):
    """Whoever counted them is not installed any more."""
    monkeypatch.setattr(scaling_intent, "_autoscaling_provided", False)
    model = await _deploy(session, [State.RUNNING], replicas=3, policy=POLICY)
    model.scaling_status = ScalingStatus(displaced=2)
    session.add(model)
    await session.commit()
    await controllers.sync_replicas(session, model)
    assert len(await _instances(session)) == 3


@pytest.mark.asyncio
async def test_replicas_above_the_target_are_counted_against_all_of_it(session, loads):
    """Displaced places hold no replica, so having them removes none."""
    model = await _deploy(session, [State.RUNNING] * 2, replicas=2, policy=POLICY)
    model.scaling_status = ScalingStatus(displaced=1)
    session.add(model)
    await session.commit()
    await controllers.sync_replicas(session, model)
    rows = (await _instances(session)).values()
    assert [i.draining_since for i in rows] == [None, None]


@pytest.mark.asyncio
async def test_a_replica_leaving_during_a_pass_is_not_replaced_by_it(session, loads):
    """The pass counted before the loss was recorded, so it has to start over."""
    model = await _deploy(session, [State.RUNNING] * 2, replicas=2, policy=POLICY)
    intent = controllers._replica_sync_intent(model)
    model.scaling_status = ScalingStatus(displaced=1)
    session.add(model)
    await session.commit()
    assert not await controllers._lock_replica_sync_intent(session, model, intent)


def test_nothing_is_remembered_of_a_replica_that_is_gone():
    tracker = DrainTracker()
    tracker.observe(1, IDLE, True)
    tracker.quiet_seconds(1, IDLE)
    tracker.vouch(1, True)
    tracker.waits_for(1, ["work still in flight"])
    tracker.gone(1)
    assert not any(vars(tracker).values())
