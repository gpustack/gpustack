"""A policy ranks and withholds; without one scheduling serves in arrival order."""

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import SQLModel
from sqlmodel.ext.asyncio.session import AsyncSession

import gpustack.schemas  # noqa: F401
from gpustack.extension import Plugin, PluginContext
from gpustack.policies.base import Allocated
from gpustack.policies.resource_view import ResourceView
from gpustack.policies.scorers import (
    model_file_locality_scorer,
    placement_scorer,
    status_scorer,
)
from gpustack.policies.worker_filters import backend_framework_filter
from gpustack.scheduler import policy as policy_module
from gpustack.scheduler import scheduler as module
from gpustack.scheduler.policy import (
    DispatchPriority,
    RankedQueue,
    ScheduleHolds,
    SchedulingPolicy,
)
from gpustack.scheduler.queue import AsyncUniqueQueue
from gpustack.scheduler.scheduler import Scheduler, _pinned_claim
from gpustack.schemas.models import (
    ComputedResourceClaim,
    DevicePoolClaim,
    GPUSelector,
    Model,
    ModelInstance,
    ModelInstanceStateEnum,
    SourceEnum,
)
from gpustack.schemas.workers import (
    GPUDeviceStatus,
    Worker,
    WorkerStateEnum,
    WorkerStatus,
)
from gpustack.server.server import Server
from gpustack.utils.engine_sleep import POOL_SLEEP_ADAPTER
from tests.fixtures.workers.fixtures import linux_nvidia_19_4090_24gx2

State = ModelInstanceStateEnum
CARD = 24 * 1024**3


def item(id):
    return SimpleNamespace(id=id)


def ranked(ranks, grace=15):
    async def prioritize(instances):
        return {i.id: ranks[i.id] for i in instances if i.id in ranks}

    return RankedQueue(prioritize, grace)


async def take(queue, count):
    return [(await asyncio.wait_for(queue.get(), 1)).id for _ in range(count)]


# --- order ---


@pytest.mark.asyncio
async def test_without_a_policy_the_arrival_queue_is_used():
    queue = Scheduler(SimpleNamespace(cache_dir=None))._queue
    assert type(queue) is AsyncUniqueQueue


@pytest.mark.asyncio
async def test_the_highest_score_is_served_first():
    queue = ranked(
        {
            1: DispatchPriority(200, 200_250),
            2: DispatchPriority(900, 900_000),
            3: DispatchPriority(500, 500_010),
            4: DispatchPriority(500, 500_020),
        }
    )
    for id in (1, 2, 3, 4, 2):
        await queue.put(item(id))
    assert await take(queue, 4) == [2, 4, 3, 1]


@pytest.mark.asyncio
async def test_arrival_order_holds_among_the_instances_that_ask_for_it():
    queue = ranked(
        {
            1: DispatchPriority(500, 500_000, arrival_order=True),
            2: DispatchPriority(500, 500_250, arrival_order=True),
            3: DispatchPriority(500, 500_100),
        }
    )
    for id in (1, 2, 3):
        await queue.put(item(id))
    # The second one's score earns a turn, which the first in line takes.
    assert await take(queue, 3) == [1, 2, 3]


@pytest.mark.asyncio
async def test_a_failing_ranking_falls_back_to_arrival_order():
    async def broken(instances):
        raise RuntimeError("no database")

    queue = RankedQueue(broken)
    for id in (3, 1, 2):
        await queue.put(item(id))
    assert await take(queue, 3) == [3, 1, 2]


@pytest.mark.asyncio
async def test_a_stalled_ranking_falls_back_to_arrival_order(monkeypatch):
    ended = False

    async def stalled(instances):
        nonlocal ended
        try:
            await asyncio.Event().wait()
        finally:
            ended = True

    monkeypatch.setattr(policy_module, "PRIORITIZE_TIMEOUT_SECONDS", 0.01)
    queue = RankedQueue(stalled)
    await queue.put(item(3))
    await queue.put(item(1))
    assert await take(queue, 2) == [3, 1]
    assert ended


@pytest.mark.asyncio
async def test_repeated_admission_refusals_back_off_without_delaying_other_items(
    monkeypatch,
):
    now = 0
    waits = []

    async def advance(waiting, timeout):
        nonlocal now
        waiting.close()
        waits.append(timeout)
        now += timeout
        raise TimeoutError

    queue = ranked({1: DispatchPriority(900, 900_000)})
    monkeypatch.setattr(
        policy_module,
        "asyncio",
        SimpleNamespace(
            get_running_loop=lambda: SimpleNamespace(time=lambda: now),
            wait_for=advance,
            TimeoutError=TimeoutError,
        ),
    )
    await queue.put(item(1))
    first = await queue.get()
    await queue.retry_admission(first)
    queue.task_done()
    assert await queue.get() is first
    assert waits == []

    for _ in range(7):
        await queue.retry_admission(first)
        queue.task_done()
        await queue.put(item(2))
        assert (await queue.get()).id == 2
        queue.task_done()
        assert await queue.get() is first
    assert waits == [1, 2, 4, 8, 16, 30, 30]

    queue.task_done()
    await queue.put(item(1))
    fresh = await queue.get()
    await queue.retry_admission(fresh)
    queue.task_done()
    assert await queue.get() is fresh
    assert len(waits) == 7


@pytest.mark.asyncio
async def test_policy_wake_clears_admission_delay_but_periodic_scan_preserves_it():
    queue = ranked({})
    replica = item(1)
    await queue.put(replica)
    assert await queue.get() is replica
    await queue.retry_admission(replica)
    queue.task_done()
    assert await queue.get() is replica
    await queue.retry_admission(replica)
    queue.task_done()

    assert queue.announce([replica], reset_retry=False) == []
    assert queue._retries[replica.id].delay > 0
    assert queue.announce([replica]) == []
    assert await asyncio.wait_for(queue.get(), 0.25) is replica


@pytest.mark.asyncio
async def test_a_more_important_instance_under_evaluation_is_waited_for():
    queue = ranked(
        {1: DispatchPriority(200, 200_000), 2: DispatchPriority(900, 900_000)}
    )
    assert queue.announce([item(1), item(2)])
    assert queue.announce([item(1)]) == []
    await queue.put(item(1))
    queue.evaluated(1)
    first = asyncio.create_task(queue.get())
    await asyncio.sleep(0.01)
    assert not first.done()
    await queue.put(item(2))
    queue.evaluated(2)
    assert (await asyncio.wait_for(first, 1)).id == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("coming_level, grace", [(200, 15), (900, 0.02)])
async def test_waiting_for_an_evaluation_is_bounded(coming_level, grace):
    # An equal one is not waited for at all.
    queue = ranked(
        {
            1: DispatchPriority(200, 200_000),
            2: DispatchPriority(coming_level, coming_level * 1000),
        },
        grace,
    )
    queue.announce([item(1), item(2)])
    await queue.put(item(1))
    assert await take(queue, 1) == [1]


# --- placement ---


def test_reservations_add_up_per_worker_and_card():
    view = ResourceView([], {1: Allocated(ram=5, vram={0: 3})})
    combined = view.with_reservations(
        {1: Allocated(ram=2, vram={0: 1, 1: 4}), 2: Allocated(ram=1, vram={})}
    )
    assert combined.allocated(1) == Allocated(ram=7, vram={0: 4, 1: 4})
    assert combined.allocated(2).ram == 1
    assert view.allocated(1) == Allocated(ram=5, vram={0: 3})
    assert combined.with_model_instances([]).allocated(1).ram == 7


class Holds(ScheduleHolds):
    def __init__(self, resources, admitted=True, refused=None):
        self._resources, self._admitted = resources, admitted
        self._refused, self.seen = refused, []

    @property
    def resources(self):
        return self._resources

    def refusal(self, candidate):
        return self._refused

    async def admit(self, session, instances, workers):
        self.seen.append((sorted(instances), sorted(workers)))
        return self._admitted


class Policy(SchedulingPolicy):
    def __init__(self, holds=None):
        self.holds, self.placed, self.wake = holds or ScheduleHolds(), [], None

    def attach(self, wake):
        self.wake = wake

    async def hold(self, session, instances, model_instances):
        self.placed.append([i.id for i in instances])
        return self.holds


@pytest_asyncio.fixture
async def session(monkeypatch):
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as connection:
        await connection.run_sync(SQLModel.metadata.create_all)

    @asynccontextmanager
    async def other_session():
        async with AsyncSession(engine, expire_on_commit=False) as opened:
            yield opened

    for place in (
        module,
        model_file_locality_scorer,
        placement_scorer,
        status_scorer,
        backend_framework_filter,
    ):
        monkeypatch.setattr(place, "async_session", other_session)
    async with AsyncSession(engine, expire_on_commit=False) as opened:
        hardware = linux_nvidia_19_4090_24gx2()
        worker = Worker(
            id=1,
            name="w1",
            hostname="w1",
            ip="10.0.0.1",
            ifname="eth0",
            port=10150,
            worker_uuid="w1",
            cluster_id=1,
            labels={},
            state=WorkerStateEnum.READY,
            heartbeat_time=datetime.now(timezone.utc),
            status=hardware.status,
            system_reserved=hardware.system_reserved,
        )
        opened.add(worker)
        await opened.commit()
        yield opened
    await engine.dispose()


async def deploy(session, id, cards=1, **fields):
    """A deployment whose one pending replica claims most of each card."""
    long_ago = datetime.now(timezone.utc) - timedelta(minutes=10)
    session.add(
        Model(
            id=id,
            name=f"m{id}",
            source=SourceEnum.HUGGING_FACE,
            huggingface_repo_id="org/m",
            backend="Custom",
            run_command="serve",
            image_name="example/serve",
            cluster_id=1,
            replicas=1,
            cpu_offloading=False,
            env={
                "GPUSTACK_MODEL_VRAM_CLAIM": str(int(CARD * 0.8) * cards),
                "GPUSTACK_SKIP_MODEL_EVALUATION": "true",
            },
            gpu_selector=GPUSelector(gpus_per_replica=cards),
            **fields,
        )
    )
    instance = ModelInstance(
        id=id,
        name=f"m{id}-1",
        model_id=id,
        model_name=f"m{id}",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/m",
        cluster_id=1,
        state=State.PENDING,
        created_at=long_ago,
        updated_at=long_ago,
    )
    session.add(instance)
    await session.commit()
    return instance


async def reload(session, id):
    return await ModelInstance.one_by_id(session, id, refresh=True)


def build(policy=None):
    scheduler = Scheduler(SimpleNamespace(cache_dir=None), policy=policy)
    scheduler._config.huggingface_token = None
    return scheduler


@pytest.mark.asyncio
async def test_a_policy_that_does_nothing_places_like_no_policy(session):
    placed = []
    for id, policy in ((1, None), (2, Policy())):
        await build(policy)._schedule_one(await deploy(session, id))
        instance = await reload(session, id)
        assert instance.state == State.SCHEDULED
        placed.append((instance.gpu_indexes, instance.computed_resource_claim.vram))
    (first, claim), (second, _) = placed
    assert len(first) == len(second) == 1 and first != second
    assert list(claim.values()) == [int(CARD * 0.8)]


@pytest.mark.asyncio
async def test_withheld_cards_are_not_handed_out(session):
    policy = Policy(Holds({1: Allocated(ram=0, vram={0: CARD})}))
    await build(policy)._schedule_one(await deploy(session, 1))
    assert (await reload(session, 1)).gpu_indexes == [1]
    await build(policy)._schedule_one(await deploy(session, 2))
    blocked = await reload(session, 2)
    assert blocked.worker_id is None and blocked.state == State.PENDING
    # Once nothing is withheld any more, it fits.
    await build(Policy())._schedule_one(blocked)
    assert (await reload(session, 2)).gpu_indexes == [0]


@pytest.mark.asyncio
async def test_a_refused_candidate_leaves_the_instance_pending(session):
    policy = Policy(Holds({}, refused="These GPUs are being freed."))
    instance = await deploy(session, 1)
    instance.state = State.ANALYZING
    session.add(instance)
    await session.commit()
    await build(policy)._schedule_one(instance)
    instance = await reload(session, 1)
    assert instance.state == State.PENDING and instance.worker_id is None
    assert "These GPUs are being freed." in instance.state_message
    assert policy.holds.seen == []


@pytest.mark.asyncio
@pytest.mark.parametrize("closed", [{1: "It is set aside."}, {2: "Another one."}])
async def test_a_closed_worker_takes_nothing_and_says_why(session, closed):
    class Closed(Holds):
        closed_workers = closed

    instance = await deploy(session, 1)
    instance.state = State.ANALYZING
    session.add(instance)
    await session.commit()
    await build(Policy(Closed({})))._schedule_one(instance)
    instance = await reload(session, 1)
    if 1 in closed:
        assert instance.worker_id is None and instance.state == State.PENDING
        assert "It is set aside." in instance.state_message
    else:
        assert instance.worker_id == 1


@pytest.mark.asyncio
async def test_only_a_pool_deployment_is_bound_to_the_very_gpus(session):
    await build()._schedule_one(await deploy(session, 1))
    assert (await reload(session, 1)).computed_resource_claim.gpu_uuids is None
    await build()._schedule_one(await deploy(session, 2, resource_pool_id="p"))
    placed = await reload(session, 2)
    worker = await Worker.one_by_id(session, 1)
    uuids = {device.index: device.uuid for device in worker.status.gpu_devices}
    (index,) = placed.gpu_indexes
    assert placed.computed_resource_claim.gpu_uuids == {index: uuids[index]}
    assert placed.computed_resource_claim.pool_sleep is None


@pytest.mark.parametrize("status", [None, WorkerStatus(), "other"])
def test_a_gpu_of_a_pool_deployment_without_a_uuid_is_named_so(status):
    """The Worker refuses an empty uuid, but takes a claim without one."""
    if status == "other":
        status = WorkerStatus(gpu_devices=[GPUDeviceStatus(index=0, uuid="GPU-0")])
    candidate = SimpleNamespace(
        worker=SimpleNamespace(status=status),
        gpu_indexes=[0, 1],
        computed_resource_claim=ComputedResourceClaim(vram={0: 1, 1: 1}),
    )
    claim = _pinned_claim(
        SimpleNamespace(resource_pool_id="p"),
        candidate,
        SimpleNamespace(adapter_state=None),
    )
    known = {0: "GPU-0"} if status and status.gpu_devices else {0: ""}
    assert claim.gpu_uuids == {**known, 1: ""}


@pytest.mark.asyncio
async def test_the_worker_learns_from_the_claim_that_a_pool_sleeps(session):
    instance = await deploy(session, 1, resource_pool_id="p")
    instance.adapter_state = {POOL_SLEEP_ADAPTER: {}}
    session.add(instance)
    await session.commit()
    await build()._schedule_one(instance)
    assert (await reload(session, 1)).computed_resource_claim.pool_sleep is True


@pytest.mark.asyncio
async def test_the_policy_completes_the_claim_that_is_stored(session):
    class Bound(Holds):
        def bind(self, candidate, claim):
            own = DevicePoolClaim(shared=True)
            return claim.model_copy(update={"device_pool": own})

    await build(Policy(Bound({})))._schedule_one(await deploy(session, 1))
    claim = (await reload(session, 1)).computed_resource_claim
    assert claim.device_pool == DevicePoolClaim(shared=True)
    assert list(claim.vram.values()) == [int(CARD * 0.8)]


@pytest.mark.asyncio
async def test_a_placement_the_policy_refuses_at_commit_is_decided_again(session):
    policy = Policy(Holds({}, admitted=False))
    scheduler = build(policy)
    await scheduler._schedule_one(await deploy(session, 1))
    assert (await reload(session, 1)).worker_id is None
    assert policy.holds.seen == [([1], [1])]
    assert scheduler._queue.qsize() == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("hook_name", ["hold", "admit"])
async def test_a_stalled_scheduling_hook_rolls_back_and_leaves_the_replica_pending(
    session, monkeypatch, hook_name
):
    ended = False

    async def stalled(session, instance):
        nonlocal ended
        instance.state_message = "uncommitted change"
        session.add(instance)
        await session.flush()
        try:
            await asyncio.Event().wait()
        finally:
            ended = True

    class SlowHolds(ScheduleHolds):
        async def admit(self, session, instances, workers):
            await stalled(session, instances[1])

    class SlowPolicy(Policy):
        async def hold(self, session, instances, model_instances):
            await stalled(session, instances[0])

    policy = SlowPolicy() if hook_name == "hold" else Policy(SlowHolds())
    monkeypatch.setattr(module, "SCHEDULING_POLICY_TIMEOUT_SECONDS", 0.15)
    scheduler = build(policy)
    first = await deploy(session, 1)
    original_message = first.state_message
    await scheduler._schedule_one(first)
    row = await reload(session, first.id)
    assert ended
    assert (row.state, row.worker_id, row.state_message) == (
        State.PENDING,
        None,
        original_message,
    )
    assert scheduler._queue.qsize() == (1 if hook_name == "admit" else 0)

    await build(Policy())._schedule_one(await deploy(session, 2))
    assert (await reload(session, 2)).state == State.SCHEDULED


@pytest.mark.asyncio
@pytest.mark.parametrize("state", [State.PENDING, State.ANALYZING])
async def test_waking_skips_the_retry_delay_of_unplaced_instances(session, state):
    scheduler = build(Policy())
    recent = await deploy(session, 1)
    running = await deploy(session, 2)
    recent.state = state
    recent.updated_at = datetime.now(timezone.utc)
    running.state, running.worker_id = State.RUNNING, 1
    session.add_all([recent, running])
    await session.commit()
    assert not scheduler._should_schedule(recent)
    evaluated = []

    async def evaluate(instance, retry_now):
        evaluated.append((instance.id, retry_now))

    scheduler._evaluate_instance = evaluate
    await scheduler._schedule_now([1, 2, 99])
    assert evaluated == [(1, True)]
    # One that is already on its way is not evaluated a second time.
    scheduler._queue.announce([recent])
    await scheduler._schedule_now([1])
    assert evaluated == [(1, True)]


@pytest.mark.asyncio
async def test_waking_retries_an_evaluated_instance_already_in_the_queue(session):
    scheduler = build(Policy())
    replica = await deploy(session, 1)
    replica.state = State.ANALYZING
    replica.updated_at = datetime.now(timezone.utc)
    session.add(replica)
    await session.commit()
    queue = scheduler._queue
    await queue.put(replica)
    assert await queue.get() is replica
    await queue.retry_admission(replica)
    queue.task_done()
    assert await queue.get() is replica
    await queue.retry_admission(replica)
    queue.task_done()
    assert queue._retries[replica.id].delay > 0

    await scheduler._schedule_now([replica.id])

    assert queue.qsize() == 1
    assert replica.id not in queue._retries
    ready = await asyncio.wait_for(queue.get(), 0.25)
    await scheduler._schedule_one(ready)
    assert (await reload(session, replica.id)).state == State.SCHEDULED


@pytest.mark.asyncio
async def test_waking_an_instance_waits_for_siblings_after_a_failure(
    session, monkeypatch, caplog
):
    scheduler = build(Policy())
    await deploy(session, 1)
    await deploy(session, 2)
    evaluated = []

    async def evaluate(instance, retry_now):
        assert retry_now
        if instance.id == 1:
            raise RuntimeError("database disconnected")
        await asyncio.sleep(0)
        evaluated.append(instance.id)

    monkeypatch.setattr(scheduler, "_evaluate_instance", evaluate)
    await scheduler._schedule_now([1, 2])

    assert evaluated == [2]
    assert (
        "Failed to evaluate instance 1 from wake: database disconnected" in caplog.text
    )


# --- registration ---


def test_the_first_policy_offered_is_used():
    offered = Policy()

    class Silent(Plugin):
        pass

    class Offering(Plugin):
        @classmethod
        def scheduling_policy(cls, ctx):
            return offered

    def server(*plugins):
        subject = object.__new__(Server)
        contexts = {
            plugin.__name__: PluginContext(
                name=plugin.__name__, app=None, cfg=None, plugin_cls=plugin
            )
            for plugin in plugins
        }
        state = SimpleNamespace(plugin_contexts=contexts)
        subject._app = SimpleNamespace(state=state)
        return subject

    assert server()._scheduling_policy() is None
    assert server(Silent)._scheduling_policy() is None
    assert server(Silent, Offering)._scheduling_policy() is offered


@pytest.mark.asyncio
async def test_a_new_best_waiter_gets_its_own_evaluation_grace(monkeypatch):
    from gpustack.scheduler import policy

    low, middle, high = [item(i) for i in (1, 2, 3)]
    queue = ranked(
        {i: DispatchPriority(i * 100, i * 100_000) for i in (1, 2, 3)}, grace=1
    )
    queue.announce([high])
    await queue.put(low)
    timeouts = []
    now = 0

    async def advance(waiting, timeout):
        nonlocal now
        waiting.close()
        timeouts.append(timeout)
        now += timeout
        if len(timeouts) == 1:
            await queue.put(middle)
        else:
            await queue.put(high)
            queue.evaluated(high.id)
        raise asyncio.TimeoutError

    monkeypatch.setattr(
        policy,
        "asyncio",
        SimpleNamespace(
            get_running_loop=lambda: SimpleNamespace(time=lambda: now),
            wait_for=advance,
            TimeoutError=asyncio.TimeoutError,
        ),
    )

    assert (await queue.get()).id == high.id
    assert timeouts == [1, 1]
