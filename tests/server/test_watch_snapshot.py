"""A watch opens with the cached rows and goes on with the live events. Between
the two no change may be lost, whoever commits it and whenever."""

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
import pytest_asyncio
from sqlalchemy import update
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.schemas.benchmark import Benchmark, BenchmarkStateEnum
from gpustack.schemas.cache_services import CacheServiceInstance, CacheServiceStateEnum
from gpustack.schemas.inference_backend import InferenceBackend
from gpustack.schemas.model_files import ModelFile, ModelFileStateEnum
from gpustack.schemas.models import (
    DistributedServers,
    Model,
    ModelInstance,
    ModelInstanceLegacyStop,
    ModelInstanceStateEnum,
    ModelInstanceSubordinateWorker,
    SourceEnum,
)
from gpustack.schemas.workers import WorkerStateEnum
from gpustack.server import cache as cache_module
from gpustack.server.bus import Event, EventBus, EventType, event_bus
from gpustack.server.controllers import WorkerController
from tests.fixtures.workers.fixtures import (
    linux_nvidia_1_4090_24gx1,
    linux_nvidia_2_4080_16gx2,
)
from tests.utils.model import new_model, new_model_instance, new_model_instance_workload

RUNNING = ModelInstanceStateEnum.RUNNING
UNREACHABLE = ModelInstanceStateEnum.UNREACHABLE

FOLLOWED = (
    ModelInstance,
    Model,
    ModelFile,
    Benchmark,
    CacheServiceInstance,
    InferenceBackend,
)


@pytest_asyncio.fixture
async def sessions(tmp_path, monkeypatch):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path}/rows.db")
    async with engine.begin() as conn:
        for model_class in FOLLOWED:
            await conn.run_sync(model_class.__table__.create)

    def session():
        return AsyncSession(engine, expire_on_commit=False)

    monkeypatch.setattr("gpustack.mixins.active_record.async_session", session)
    monkeypatch.setattr("gpustack.server.controllers.async_session", session)
    await cache_module.cache.clear()
    yield session
    await cache_module.cache.clear()
    await engine.dispose()


async def _add(sessions, row):
    async with sessions() as session:
        session.add(row)
        await session.commit()
        return row.id


def _instance(state=RUNNING, **changes):
    instance = new_model_instance(1, "replica", 1, worker_id=1, state=state)
    instance.cluster_id = 1
    instance.source = SourceEnum.HUGGING_FACE
    for key, value in changes.items():
        setattr(instance, key, value)
    return instance


@asynccontextmanager
async def _following(model_class, route_key=None):
    """What a watch that starts now has been told of each row, by id."""
    seen, opened = {}, asyncio.Event()

    async def follow():
        async for event in model_class.subscribe(source="test", route_key=route_key):
            if event.type == EventType.DELETED:
                seen.pop(event.id, None)
            else:
                seen[event.data.id] = event.data
            opened.set()

    task = asyncio.create_task(follow())
    try:
        # A snapshot without rows opens nothing.
        try:
            await asyncio.wait_for(opened.wait(), 0.3)
        except asyncio.TimeoutError:
            pass
        yield seen
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


ROWS = [
    (lambda: _instance(), "state", UNREACHABLE),
    (lambda: new_model(1, "model", 1, huggingface_repo_id="a/b"), "replicas", 2),
    (
        lambda: ModelFile(id=1, source="huggingface", huggingface_repo_id="a/b"),
        "state",
        ModelFileStateEnum.READY,
    ),
    (
        lambda: Benchmark(id=1, name="b", cluster_id=1, model_instance_name="m"),
        "state",
        BenchmarkStateEnum.STOPPED,
    ),
    (
        lambda: CacheServiceInstance(
            id=1, name="c", cache_service_id=1, worker_id=1, cluster_id=1
        ),
        "state",
        CacheServiceStateEnum.UNREACHABLE,
    ),
    (lambda: InferenceBackend(id=1, backend_name="b"), "description", "new"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "build, field, value", ROWS, ids=[kind.__name__ for kind in FOLLOWED]
)
async def test_a_watch_opened_while_a_write_finishes_learns_of_it(
    sessions, monkeypatch, build, field, value
):
    """The event goes out as soon as the row is committed, while the writer
    still has reads to do. A watch that starts then came too late for the event
    and has to find the change in its snapshot."""
    row_id = await _add(sessions, build())
    model_class = type(build())
    assert len(await model_class.cached_all()) == 1

    learned = []

    async def related(self, session):
        await asyncio.sleep(0.05)
        async with _following(model_class) as seen:
            learned.append(getattr(seen[row_id], field))

    monkeypatch.setattr(model_class, "_refresh_related_objects", related)
    async with sessions() as session:
        row = await model_class.one_by_id(session, row_id)
        await row.update(session, {field: value})

    assert learned == [value]


@pytest.mark.asyncio
async def test_a_watch_opened_after_a_deletion_does_not_see_the_replica(
    sessions, monkeypatch
):
    """A replica that was given up while its Worker was away must not be
    started again by the Worker that comes back."""
    await _add(sessions, _instance(state=UNREACHABLE))
    assert await ModelInstance.cached_all()

    learned = []
    invalidate = ModelInstance._invalidate_cached_all

    async def late():
        await asyncio.sleep(0.05)
        async with _following(ModelInstance) as seen:
            learned.append(dict(seen))
        await invalidate()

    monkeypatch.setattr(ModelInstance, "_invalidate_cached_all", late)
    async with sessions() as session:
        row = await ModelInstance.one_by_id(session, 1)
        await row.delete(session)

    assert learned == [{}]


@pytest.mark.asyncio
async def test_a_read_from_before_a_commit_is_not_kept(sessions, monkeypatch):
    """The rows are read, then another task commits, and only then does the
    reader store what it has. The next watch must not open with that."""
    await _add(sessions, _instance())
    store = cache_module.cache.set
    stored = asyncio.Event()

    async def slow_set(*args, **kwargs):
        stored.set()
        await asyncio.sleep(0.05)
        return await store(*args, **kwargs)

    monkeypatch.setattr(cache_module.cache, "set", slow_set)
    query = ModelInstance._do_cached_all_query.__func__

    async def queried(cls, options=None):
        rows = await query(cls, options)
        asyncio.get_running_loop().call_soon(commit.set)
        return rows

    commit = asyncio.Event()
    monkeypatch.setattr(ModelInstance, "_do_cached_all_query", classmethod(queried))

    async def write():
        await commit.wait()
        async with sessions() as session:
            row = await ModelInstance.one_by_id(session, 1)
            await row.update(session, {"state": UNREACHABLE})

    writer = asyncio.create_task(write())
    await ModelInstance.cached_all()
    await writer
    await asyncio.sleep(0.1)

    async with _following(ModelInstance) as seen:
        assert seen[1].state == UNREACHABLE


async def _commit_elsewhere(sessions, state):
    """A write of another server: no event and no eviction happen here."""
    async with sessions() as session:
        await session.exec(update(ModelInstance).values(state=state))
        await session.commit()


# Everything, and like a Worker, which only follows what is assigned to it.
WATCHES = pytest.mark.parametrize(
    "route_key", [None, ("assigned_worker_id", 1)], ids=["all", "worker"]
)


@pytest.mark.asyncio
@WATCHES
async def test_a_watch_learns_of_a_change_made_on_another_server(
    sessions, monkeypatch, route_key
):
    """The invalidation that server sends is a message of its own and may come
    after the event. A watch that starts between the two follows this server."""
    monkeypatch.setattr("gpustack.server.db.async_session", sessions)
    await _add(sessions, _instance())
    async with _following(ModelInstance, route_key) as seen:
        assert seen[1].state == RUNNING
    await _commit_elsewhere(sessions, UNREACHABLE)

    event_bus._on_coordinator_event(
        Event(type=EventType.UPDATED, data={"id": 1}, id=1), "modelinstance"
    )
    await asyncio.sleep(0.05)

    async with _following(ModelInstance, route_key) as seen:
        assert seen[1].state == UNREACHABLE


@pytest.mark.asyncio
@WATCHES
@pytest.mark.parametrize("distributed", [True, False])
async def test_the_first_watch_refreshes_older_rows_only_for_a_distributed_coordinator(
    sessions, monkeypatch, route_key, distributed
):
    bus = EventBus()
    coordinator = MagicMock(is_distributed=distributed)
    bus.set_coordinator(coordinator)
    monkeypatch.setattr("gpustack.mixins.active_record.event_bus", bus)
    await _add(sessions, _instance())
    assert (await ModelInstance.cached_all())[0].state == RUNNING
    await _commit_elsewhere(sessions, UNREACHABLE)

    async with _following(ModelInstance, route_key) as seen:
        coordinator.subscribe.assert_called_once()
        assert seen[1].state == (UNREACHABLE if distributed else RUNNING)


# ---------------------------------------------------------------------------
# A Worker that is back is told of the replicas that still are unreachable
# ---------------------------------------------------------------------------


def _worker(fixture=linux_nvidia_1_4090_24gx1, **changes):
    worker = fixture()
    worker.cluster_id = 1
    worker.state = WorkerStateEnum.READY
    worker.unreachable = False
    for key, value in changes.items():
        setattr(worker, key, value)
    return worker


def _back(worker, event_type=EventType.UPDATED, **event):
    if event_type == EventType.UPDATED and not event:
        event = {
            "changed_fields": {
                "state": ([WorkerStateEnum.UNREACHABLE], [WorkerStateEnum.READY])
            }
        }
    return Event(type=event_type, data=worker, **event)


async def _announced(sessions, event):
    """The states sent out for ``event`` to those that follow the replicas."""
    subscriber = event_bus.subscribe("modelinstance", source="test")
    try:
        await WorkerController._announce_unreachable_instances(event)
        await asyncio.sleep(0.05)
        sent = []
        while not subscriber.queue.empty():
            sent.append(await subscriber.receive())
        return [(e.type, e.data.state, e.data.draining_since) for e in sent]
    finally:
        event_bus.unsubscribe("modelinstance", subscriber)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "event",
    [
        _back(_worker()),
        _back(_worker(), changed_fields={"unreachable": ([True], [False])}),
        _back(_worker(state=WorkerStateEnum.MAINTENANCE)),
        # What a new leader starts with.
        _back(_worker(), EventType.CREATED),
        # Of a server that cannot tell what another one changed.
        _back(_worker(), changes_unknown=True),
    ],
    ids=["ready", "reachable", "maintenance", "new_leader", "unknown_change"],
)
async def test_a_returned_worker_is_told_of_its_unreachable_replica(sessions, event):
    """Its copy may still say that the replica runs, and then it reports
    nothing. The row stays as it is until the Worker has looked."""
    instance = _instance(worker_id=event.data.id, state=UNREACHABLE)
    await _add(sessions, instance)

    assert await _announced(sessions, event) == [(EventType.UPDATED, UNREACHABLE, None)]
    async with sessions() as session:
        row = await ModelInstance.one_by_id(session, 1)
        assert row.state == UNREACHABLE


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "event",
    [
        _back(_worker(), changed_fields={"labels": ([{}], [{"a": "b"}])}),
        _back(_worker(state=WorkerStateEnum.UNREACHABLE, unreachable=True)),
        _back(_worker(state=WorkerStateEnum.NOT_READY)),
        _back(_worker(), EventType.DELETED),
        _back(_worker(cluster_id=2)),
        _back(_worker(linux_nvidia_2_4080_16gx2)),
    ],
    ids=["label_edit", "still_away", "not_ready", "deleted", "cluster", "other_worker"],
)
async def test_other_worker_events_send_nothing(sessions, event):
    await _add(sessions, _instance(worker_id=_worker().id, state=UNREACHABLE))

    assert await _announced(sessions, event) == []


@pytest.mark.asyncio
async def test_a_follower_that_is_back_is_told_as_well(sessions):
    follower = _worker(linux_nvidia_2_4080_16gx2)
    instance = _instance(state=UNREACHABLE, worker_id=_worker().id)
    instance.distributed_servers = DistributedServers(
        subordinate_workers=[
            ModelInstanceSubordinateWorker(
                worker_id=follower.id, worker_name=follower.name, state=UNREACHABLE
            )
        ]
    )
    await _add(sessions, instance)

    assert len(await _announced(sessions, _back(follower))) == 1


@pytest.mark.asyncio
async def test_reconnect_announces_matching_replicas_in_one_commit(
    sessions, monkeypatch
):
    worker = _worker()
    for instance_id, worker_id in [(2, worker.id), (1, worker.id), (3, 77)]:
        row = _instance(id=instance_id, worker_id=worker_id, state=UNREACHABLE)
        row.name = f"model-{instance_id}"
        await _add(sessions, row)
    commit = AsyncMock()
    original = AsyncSession.commit
    searched = ModelInstance.all_by_fields
    queried = []

    async def counted(session):
        await commit()
        await original(session)

    async def load_candidates(*args, **kwargs):
        rows = await searched(*args, **kwargs)
        queried.extend(row.id for row in rows)
        return rows

    monkeypatch.setattr(ModelInstance, "all_by_fields", load_candidates)
    monkeypatch.setattr(AsyncSession, "commit", counted)
    assert len(await _announced(sessions, _back(worker))) == 2
    assert sorted(queried) == [1, 2]
    commit.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    ["running", "sleeping", "failed", "told_to_stop", "managed", "replaced"],
)
async def test_replicas_that_are_not_waiting_are_left_alone(sessions, case):
    """One that sleeps or was told to stop has given its GPU to another, and
    one that was given up is gone. Nothing may bring these back."""
    worker = _worker()
    instance = _instance(worker_id=worker.id, state=UNREACHABLE)
    if case == "running":
        instance.state = RUNNING
    elif case == "sleeping":
        instance.state = ModelInstanceStateEnum.SLEEPING
    elif case == "failed":
        instance.state = ModelInstanceStateEnum.ERROR
    elif case == "told_to_stop":
        instance.distributed_servers = DistributedServers(
            legacy_stop=ModelInstanceLegacyStop(
                token=uuid4(),
                restart_count=0,
                worker_ids=[worker.id],
                worker_principal_ids={worker.id: None},
            )
        )
    elif case == "managed":
        instance.distributed_servers = DistributedServers(
            workloads=[new_model_instance_workload(worker_id=worker.id)]
        )
    elif case == "replaced":
        instance.worker_id = worker.id + 1
    await _add(sessions, instance)

    assert await _announced(sessions, _back(worker)) == []


@pytest.mark.asyncio
async def test_a_draining_replica_is_told_of_with_its_drain(sessions):
    """It goes on answering what it has left, and stays withdrawn."""
    worker = _worker()
    since = datetime(2026, 1, 1)
    await _add(
        sessions,
        _instance(worker_id=worker.id, state=UNREACHABLE, draining_since=since),
    )

    [(_, state, draining_since)] = await _announced(sessions, _back(worker))

    assert state == UNREACHABLE
    assert draining_since is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["reported", "deleted"])
async def test_a_replica_that_changed_since_the_search_is_not_told_of(
    sessions, monkeypatch, change
):
    """The Worker may report first. News of the older state after that would
    take the replica out of service again."""
    worker = _worker()
    await _add(sessions, _instance(worker_id=worker.id, state=UNREACHABLE))
    search = ModelInstance.all_by_fields.__func__

    async def searched(cls, session, *args, **kwargs):
        found = await search(cls, session, *args, **kwargs)
        session.expunge_all()
        await session.rollback()
        async with sessions() as other:
            row = await ModelInstance.one_by_id(other, 1)
            if change == "reported":
                await row.update(other, {"state": RUNNING})
            else:
                await row.delete(other)
        return found

    monkeypatch.setattr(ModelInstance, "all_by_fields", classmethod(searched))
    sent = await _announced(sessions, _back(worker))

    assert UNREACHABLE not in [
        state for kind, state, _ in sent if kind == EventType.UPDATED
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "role, told",
    [("primary", True), ("subordinate", True), ("stranger", False)],
)
async def test_the_watch_of_the_worker_carries_what_is_sent_again(sessions, role, told):
    """A Worker follows only what is assigned to it. What is sent out again for a
    Worker that is back changes nothing in the row, and reaches it all the same."""
    worker = _worker()
    primary = worker.id if role == "primary" else 77
    instance = _instance(worker_id=primary, state=UNREACHABLE)
    if role == "subordinate":
        member = ModelInstanceSubordinateWorker(worker_id=worker.id)
        instance.distributed_servers = DistributedServers(subordinate_workers=[member])
    await _add(sessions, instance)
    watch = ModelInstance.subscribe(
        source="test", route_key=("assigned_worker_id", worker.id)
    )
    got = []

    async def follow():
        async for event in watch:
            got.append(event.type)

    task = asyncio.create_task(follow())
    await asyncio.sleep(0.1)
    assert got == ([EventType.CREATED] if told else [])
    got.clear()
    await WorkerController._announce_unreachable_instances(_back(worker))
    await asyncio.sleep(0.1)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    assert got == ([EventType.UPDATED] if told else [])
