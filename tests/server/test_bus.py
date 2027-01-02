import ast
import asyncio
import logging
from dataclasses import replace
from pathlib import Path
from typing import Optional
from unittest.mock import patch

import pytest
from sqlmodel import SQLModel
from sqlalchemy.orm import Session

from gpustack.mixins.active_record import (
    ActiveRecordMixin,
    CommitEvent,
    send_post_commit_events,
)

from gpustack.schemas.cache_services import (
    CacheService,
    CacheServiceInstance,
    CacheServiceStateEnum,
)
from gpustack.schemas.gpu_instance_persistent_volume_types import (
    GPUInstancePersistentVolumeType,
    GPUInstancePersistentVolumeTypeSpec,
)
from gpustack.schemas.gpu_instance_persistent_volumes import (
    GPUInstancePersistentVolume,
    GPUInstancePersistentVolumePhase,
    GPUInstancePersistentVolumeSpec,
    GPUInstancePersistentVolumeStatus,
)
from gpustack.schemas.gpu_instance_ssh_public_keys import (
    GPUInstanceSSHPublicKey,
    GPUInstanceSSHPublicKeySpec,
)
from gpustack.schemas.gpu_instance_templates import (
    GPUInstanceSpecTemplate,
    GPUInstanceTemplate,
)
from gpustack.schemas.gpu_instance_types import (
    GPUInstanceType,
    GPUInstanceTypeSpec,
)
from gpustack.schemas.gpu_instances import (
    GPUInstance,
    GPUInstanceSpec,
)
from gpustack.server.bus import (
    Event,
    EventBus,
    EventType,
    Subscriber,
    event_field,
    resolve_event_id,
)
from gpustack.server.coordinator.cache import (
    EventCacheManager,
    clear_all_caches,
    get_change_detector,
)


@pytest.mark.asyncio
async def test_updated_event_overflow_does_not_leave_unreceivable_latest_event():
    """Regression for #4794: queue-full UPDATED ids must remain deliverable."""
    queue_size = 4
    subscriber = Subscriber(topic="modelinstance", source="test", queue_size=queue_size)

    total = queue_size + 5
    enqueue_tasks = [
        asyncio.create_task(
            subscriber.enqueue(
                Event(
                    type=EventType.UPDATED,
                    data={"id": event_id, "value": event_id},
                    id=event_id,
                )
            )
        )
        for event_id in range(total)
    ]

    received_ids = []
    for _ in range(total):
        event = await asyncio.wait_for(subscriber.receive(), timeout=2)
        received_ids.append(event.id)

    await asyncio.gather(*enqueue_tasks)

    assert sorted(received_ids) == list(range(total))
    assert subscriber.latest_by_key == {}
    assert subscriber.queue.empty()


@pytest.mark.asyncio
async def test_updated_events_for_same_id_are_coalesced_to_latest():
    subscriber = Subscriber(topic="modelinstance", source="test")

    await subscriber.enqueue(
        Event(type=EventType.UPDATED, data={"id": 1, "value": "old"}, id=1)
    )
    await subscriber.enqueue(
        Event(type=EventType.UPDATED, data={"id": 1, "value": "mid"}, id=1)
    )
    await subscriber.enqueue(
        Event(type=EventType.UPDATED, data={"id": 1, "value": "new"}, id=1)
    )

    event = await asyncio.wait_for(subscriber.receive(), timeout=1)
    assert event.id == 1
    assert event.data["value"] == "new"
    assert subscriber.latest_by_key == {}
    assert subscriber.queue.empty()


@pytest.mark.asyncio
async def test_subscriber_filters_event_types_before_enqueue():
    subscriber = Subscriber(
        topic="modelinstance",
        source="scheduler",
        event_types={EventType.CREATED},
    )

    await subscriber.enqueue(Event(type=EventType.UPDATED, data={"id": 1}, id=1))
    await subscriber.enqueue(Event(type=EventType.DELETED, data={"id": 2}, id=2))
    assert subscriber.queue.empty()
    assert subscriber.latest_by_key == {}

    await subscriber.enqueue(Event(type=EventType.CREATED, data={"id": 3}, id=3))
    event = await asyncio.wait_for(subscriber.receive(), timeout=1)
    assert event.type == EventType.CREATED
    assert event.id == 3


@pytest.mark.asyncio
async def test_queue_full_log_includes_metadata(caplog):
    """The warning must identify which subscriber backpressured."""
    subscriber = Subscriber(topic="modelinstance", source="scheduler", queue_size=1)
    await subscriber.enqueue(Event(type=EventType.CREATED, data={"id": 1}, id=1))

    caplog.set_level(logging.WARNING, logger="gpustack.server.bus")
    pending = asyncio.create_task(
        subscriber.enqueue(Event(type=EventType.CREATED, data={"id": 2}, id=2))
    )
    # Yield so the enqueue task hits the full-queue branch.
    await asyncio.sleep(0)
    await asyncio.sleep(0)

    await asyncio.wait_for(subscriber.receive(), timeout=1)
    await asyncio.wait_for(subscriber.receive(), timeout=1)
    await pending

    matching = [
        rec
        for rec in caplog.records
        if "queue full, applying backpressure" in rec.getMessage()
    ]
    assert matching, "expected queue-full backpressure log entry"
    msg = matching[0].getMessage()
    assert "source=scheduler" in msg
    assert "topic=modelinstance" in msg
    assert "event_type=CREATED" in msg
    assert "id=2" in msg
    assert "queue_size=1" in msg


@pytest.mark.asyncio
async def test_publish_does_not_let_slow_subscriber_block_peers():
    """A full-queue subscriber must not head-of-line block its peers."""
    from gpustack.server.bus import EventBus

    bus = EventBus()
    topic = "_test_publish_fanout"
    slow = bus.subscribe(topic, source="slow")
    fast = bus.subscribe(topic, source="fast")
    slow.queue = asyncio.Queue(maxsize=1)
    await slow.enqueue(Event(type=EventType.CREATED, data={"id": 0}, id=0))

    try:
        await bus.publish(topic, Event(type=EventType.CREATED, data={"id": 1}, id=1))
        delivered = await asyncio.wait_for(fast.receive(), timeout=1)
        assert delivered.id == 1
        assert slow.queue.qsize() == 1  # still backpressured
    finally:
        bus.unsubscribe(topic, slow)
        bus.unsubscribe(topic, fast)


@pytest.mark.asyncio
async def test_cancelled_updated_put_rolls_back_latest_by_key():
    """If the producer task is cancelled while awaiting backpressure,
    ``latest_by_key`` must be rolled back so the next UPDATED for the same
    id can re-enter the queue. Without rollback this reproduces the
    #4794 stranded-id bug, just triggered by cancel rather than QueueFull.
    """
    subscriber = Subscriber(topic="modelinstance", source="test", queue_size=1)

    # Fill the queue with an unrelated event so the next put will block.
    await subscriber.enqueue(Event(type=EventType.CREATED, data={"id": 0}, id=0))

    # Start an UPDATED enqueue for id=42 — it writes latest_by_key[42]
    # then awaits put on the full queue.
    cancelled = asyncio.create_task(
        subscriber.enqueue(Event(type=EventType.UPDATED, data={"id": 42}, id=42))
    )
    for _ in range(5):
        await asyncio.sleep(0)
        if 42 in subscriber.latest_by_key:
            break
    assert 42 in subscriber.latest_by_key

    cancelled.cancel()
    try:
        await cancelled
    except asyncio.CancelledError:
        pass
    # Rollback should clear the orphan entry.
    assert 42 not in subscriber.latest_by_key

    # A fresh UPDATED for id=42 must be deliverable. Drain the prefill
    # first to avoid a second blocking put.
    drained = await asyncio.wait_for(subscriber.receive(), timeout=1)
    assert drained.id == 0
    await subscriber.enqueue(
        Event(type=EventType.UPDATED, data={"id": 42, "v": "fresh"}, id=42)
    )
    delivered = await asyncio.wait_for(subscriber.receive(), timeout=1)
    assert delivered.id == 42
    assert delivered.data["v"] == "fresh"


@pytest.mark.asyncio
async def test_non_updated_events_block_under_backpressure_not_drop():
    subscriber = Subscriber(topic="modelinstance", source="test", queue_size=2)

    await subscriber.enqueue(Event(type=EventType.CREATED, data={"id": 1}, id=1))
    await subscriber.enqueue(Event(type=EventType.CREATED, data={"id": 2}, id=2))
    pending = asyncio.create_task(
        subscriber.enqueue(Event(type=EventType.CREATED, data={"id": 3}, id=3))
    )
    await asyncio.sleep(0)
    assert not pending.done()

    first = await asyncio.wait_for(subscriber.receive(), timeout=1)
    assert first.id == 1
    await asyncio.wait_for(pending, timeout=1)

    second = await asyncio.wait_for(subscriber.receive(), timeout=1)
    third = await asyncio.wait_for(subscriber.receive(), timeout=1)
    assert {second.id, third.id} == {2, 3}


@pytest.mark.asyncio
async def test_unsubscribe_drains_pending_puts_and_releases_pending_tasks():
    """An SSE consumer that disconnects while its queue is full leaves
    enqueue tasks stuck on ``queue.put``. Without the close-on-unsubscribe
    drain, those tasks (held by the bus's ``_pending_tasks`` retain set)
    pin the subscriber + 1024 events alive forever — that's the
    ghost-subscriber half of the issue #5073 leak.
    """
    from gpustack.server.bus import EventBus

    bus = EventBus()
    topic = "_test_unsubscribe_drain"
    subscriber = bus.subscribe(topic, source="ghost")
    subscriber.queue = asyncio.Queue(maxsize=1)
    # Saturate the queue so the next route call will block on put.
    await subscriber.enqueue(Event(type=EventType.CREATED, data={"id": 0}, id=0))

    # Route a non-UPDATED event — fan-out spawns a task that blocks on put.
    bus._route_event(Event(type=EventType.CREATED, data={"id": 1}, id=1), topic)
    await asyncio.sleep(0)
    blocked = next(iter(bus._pending_tasks))
    assert not blocked.done()

    # Unsubscribe must close the subscriber, draining its queue so the
    # blocked enqueue task can finish and the retain-set discards it.
    qsize_before = subscriber.queue.qsize()
    bus.unsubscribe(topic, subscriber)
    await asyncio.wait_for(blocked, timeout=1)
    # The done callback on _spawn fires before ``await blocked`` returns,
    # so by here the retain set must have released the task.
    assert blocked not in bus._pending_tasks
    assert subscriber._closed is True
    # The drained event is gone; the previously-blocked put resolved and
    # placed its event back, so the net queue depth is at most what we
    # started with — no leak amplification.
    assert subscriber.queue.qsize() <= qsize_before

    # Post-close enqueues are silently dropped: no new entries reach the
    # queue, no new entries land in latest_by_key.
    pre_post_qsize = subscriber.queue.qsize()
    await subscriber.enqueue(Event(type=EventType.CREATED, data={"id": 2}, id=2))
    await subscriber.enqueue(Event(type=EventType.UPDATED, data={"id": 3}, id=3))
    assert subscriber.queue.qsize() == pre_post_qsize
    assert subscriber.latest_by_key == {}


@pytest.mark.asyncio
async def test_unsubscribe_unwinds_putters_beyond_queue_capacity():
    """Stalled consumer + high event rate parks more putters than the
    queue can hold. ``close`` must unwind every one of them — the surplus
    beyond ``maxsize`` cannot be reached by drain alone (each get_nowait
    wakes only one putter), so we also cancel residual ``_putters``.
    """
    from gpustack.server.bus import EventBus

    bus = EventBus()
    topic = "_test_unsubscribe_deep_backlog"
    subscriber = bus.subscribe(topic, source="stalled")
    subscriber.queue = asyncio.Queue(maxsize=2)

    # Fill the queue, then route enough additional events that the parked
    # putter count exceeds the queue's capacity by a wide margin.
    await subscriber.enqueue(Event(type=EventType.CREATED, data={"id": 0}, id=0))
    await subscriber.enqueue(Event(type=EventType.CREATED, data={"id": 1}, id=1))
    extra = 8
    for i in range(extra):
        bus._route_event(
            Event(type=EventType.CREATED, data={"id": 100 + i}, id=100 + i),
            topic,
        )
    # Yield so each enqueue task reaches its blocking put.
    for _ in range(extra + 2):
        await asyncio.sleep(0)
    blocked_tasks = list(bus._pending_tasks)
    assert len(blocked_tasks) == extra
    assert all(not t.done() for t in blocked_tasks)

    bus.unsubscribe(topic, subscriber)
    # All blocked enqueue tasks must finish — either via the woken
    # put-and-exit path (up to maxsize) or via the cancellation path.
    await asyncio.wait_for(
        asyncio.gather(*blocked_tasks, return_exceptions=True),
        timeout=1,
    )
    for t in blocked_tasks:
        assert t.done()
    assert all(t not in bus._pending_tasks for t in blocked_tasks)
    putters = getattr(subscriber.queue, "_putters", None)
    assert putters is None or len(putters) == 0


class _PersistedRow(SQLModel):
    """A real model, for the paths that ``model_copy`` the payload."""

    id: Optional[int] = None
    name: Optional[str] = None


class _Row:
    """Stand-in for a SQLModel row: attribute access, and an ``id``."""

    def __init__(self, id, name=None, cluster_id=None):
        self.id = id
        self.name = name
        self.cluster_id = cluster_id


def _crossed_instances(event: Event) -> Event:
    """The event as another instance receives it, id-only payload and all.

    Mirrors what a coordinator does: ``to_dict`` on the publishing side,
    ``from_dict`` on the receiving one.
    """
    return Event.from_dict(event.to_dict())


def test_unknown_diff_is_preserved_by_replace_and_stays_local():
    event = Event(type=EventType.UPDATED, data={"id": 17}, changes_unknown=True)

    assert replace(event).changes_unknown
    assert event == replace(event, changes_unknown=False)
    assert "changes_unknown" not in event.to_dict()
    assert not _crossed_instances(event).changes_unknown


def test_cross_instance_delete_payload_is_id_only():
    """The shape every consumer has to tolerate, pinned.

    A delete crossing instances carries ``{"id": N}``: to_dict strips the row
    down to its id, and by the time it lands the row is gone, so nothing can
    re-hydrate it. Attribute access is what breaks, and it breaks only on the
    replica that did not serve the write -- which is why it survives testing.
    """
    received = _crossed_instances(Event(type=EventType.DELETED, data=_Row(42, "r")))

    assert received.data == {"id": 42}
    with pytest.raises(AttributeError):
        received.data.id


def test_event_id_survives_the_serialization_round_trip():
    """``resolve_event_id`` can just read ``Event.id`` because both paths fill
    it: ``__post_init__`` derives it from a hydrated row, and ``to_dict`` /
    ``from_dict`` carry it explicitly."""
    hydrated = Event(type=EventType.DELETED, data=_Row(42, "r"))

    assert resolve_event_id(hydrated) == 42
    assert resolve_event_id(_crossed_instances(hydrated)) == 42


def test_a_created_event_has_no_id_until_the_insert_assigns_one():
    """Why :meth:`Event.refresh_id` exists.

    ``ActiveRecordMixin.create`` queues the event and *then* calls ``save``,
    so the Event is built while the row's primary key is still None. Deriving
    at construction is all ``__post_init__`` can do, and for a create it
    derives nothing.
    """
    pre_insert = Event(type=EventType.CREATED, data=_Row(None, "r"))
    assert resolve_event_id(pre_insert) is None

    pre_insert.data.id = 42  # the INSERT
    pre_insert.refresh_id()

    assert resolve_event_id(pre_insert) == 42


def test_refresh_id_does_not_overwrite_an_id_that_arrived_explicitly():
    """Over the wire the id is all that survives and ``data`` is stripped, so
    an explicit id outranks whatever can be read back off the payload."""
    crossed = Event(type=EventType.DELETED, data={"id": 42}, id=42)
    crossed.data = {}
    crossed.refresh_id()

    assert resolve_event_id(crossed) == 42


@pytest.mark.asyncio
async def test_the_commit_hook_publishes_a_created_event_with_its_id():
    """The gap this closes: every consumer reading ``Event.id`` rather than
    ``data.id`` saw None on every create, so anything that returned early on a
    missing id silently did nothing until a restart replayed the row."""
    row = _PersistedRow(id=None, name="r")
    commit_event = CommitEvent(name="modelroute", type=EventType.CREATED, data=row)
    assert commit_event.event.id is None, "built before the flush"

    row.id = 42  # the INSERT, during save()

    published = []

    class _RecordingBus:
        async def publish(self, name, event):
            published.append((name, event))

    session = Session(info={"pending_events": [commit_event]})
    with patch("gpustack.mixins.active_record.event_bus", _RecordingBus()):
        send_post_commit_events(session)
        await asyncio.sleep(0)

    assert len(published) == 1
    name, event = published[0]
    assert name == "modelroute"
    assert resolve_event_id(event) == 42
    # Derived after the detaching copy, so the two can never disagree.
    assert event.id == event.data.id


def test_resolve_event_id_survives_a_dataless_event():
    assert resolve_event_id(Event(type=EventType.DELETED, data=None, id=7)) == 7
    assert resolve_event_id(Event(type=EventType.HEARTBEAT, data=None)) is None


def test_event_field_reads_both_shapes_and_falls_back():
    hydrated = Event(type=EventType.DELETED, data=_Row(42, "r", cluster_id=9))
    crossed = _crossed_instances(hydrated)

    assert event_field(hydrated.data, "cluster_id") == 9
    # Gone from the id-only payload: must read as "unknown", not as a value.
    assert event_field(crossed.data, "cluster_id") is None
    assert event_field(crossed.data, "cluster_id", "?") == "?"
    assert event_field(None, "cluster_id", "?") == "?"


def test_event_field_treats_an_explicit_none_as_absent():
    """A null column and a missing key both mean "nothing to act on" -- callers
    branch on one check, not two."""
    assert event_field(_Row(1, name=None), "name", "fallback") == "fallback"
    assert event_field({"id": 1, "name": None}, "name", "fallback") == "fallback"


def test_principal_topic_is_registered_for_cross_instance_enrichment():
    """Identity consolidation renamed the topic out from under the registry.

    ``User is Principal``, and subscribe() keys the topic off ``__name__``, so
    events publish to 'principal'. While only the stale 'user' key was
    registered, _process_coordinator_event dropped every cross-instance
    principal event before it could reach a subscriber.
    """
    from gpustack.schemas.users import User
    from gpustack.server.coordinator.models import get_model_for_topic

    assert User.__name__.lower() == "principal"
    assert get_model_for_topic("principal") is not None


def test_every_configurable_content_source_is_registered():
    """Each of these has a controller on the leader subscribing to its rows,
    while the write that changes one lands on whichever server served the
    request. An unregistered topic has its cross-instance events dropped, so a
    document configured through a standby would never reach the leader that
    acts on it — silently, since a dropped topic looks exactly like a quiet
    one."""
    from gpustack.schemas.catalog_source import CatalogSource
    from gpustack.schemas.inference_backend_source import InferenceBackendSource
    from gpustack.schemas.runner_source import InferenceRunnerSource
    from gpustack.schemas.router_source import RouterImageSource
    from gpustack.schemas.cache_provider_source import CacheProviderSource
    from gpustack.server.coordinator.models import get_model_for_topic

    for model in (
        CatalogSource,
        InferenceBackendSource,
        InferenceRunnerSource,
        RouterImageSource,
        CacheProviderSource,
    ):
        topic = model.__name__.lower()
        assert get_model_for_topic(topic) is model, topic


def test_every_gpu_service_model_is_registered():
    """Every GPU service resource has leader controllers, metering subscribers,
    or watch streams, while writes can land on any server replica."""
    from gpustack.server.coordinator.models import get_model_for_topic

    for model in (
        GPUInstance,
        GPUInstancePersistentVolume,
        GPUInstancePersistentVolumeType,
        GPUInstanceSSHPublicKey,
        GPUInstanceTemplate,
        GPUInstanceType,
    ):
        topic = model.__name__.lower()
        assert get_model_for_topic(topic) is model, topic


def _is_model_name(name: str) -> bool:
    return bool(name) and name[0].isupper() and not name.isupper()


def _direct_subscribed_model(call: ast.Call) -> Optional[str]:
    if (
        isinstance(call.func, ast.Attribute)
        and call.func.attr in ("subscribe", "streaming")
        and isinstance(call.func.value, ast.Name)
    ):
        return call.func.value.id
    if isinstance(call.func, ast.Name) and call.func.id == "tenant_streaming":
        model_arg = call.args[0] if call.args else None
        if model_arg is None:
            model_arg = next(
                (kw.value for kw in call.keywords if kw.arg == "model"), None
            )
        if isinstance(model_arg, ast.Name):
            return model_arg.id
    return None


def _indirect_subscribed_attrs(class_node: ast.ClassDef) -> set:
    attrs = set()
    for node in ast.walk(class_node):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in ("subscribe", "streaming")
            and isinstance(node.func.value, ast.Attribute)
            and isinstance(node.func.value.value, ast.Name)
            and node.func.value.value.id in ("self", "cls")
        ):
            attrs.add(node.func.value.attr)
    return attrs


def _class_attr_model(class_node: ast.ClassDef, attr: str) -> Optional[str]:
    for stmt in class_node.body:
        if isinstance(stmt, ast.Assign):
            targets = [t.id for t in stmt.targets if isinstance(t, ast.Name)]
            value = stmt.value
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            targets = [stmt.target.id]
            value = stmt.value
        else:
            continue
        if attr in targets and isinstance(value, ast.Name) and _is_model_name(value.id):
            return value.id
    return None


def _inherits_from(classes_by_name: dict, class_name: str, ancestor: str) -> bool:
    seen = set()
    stack = [class_name]
    while stack:
        current = stack.pop()
        if current == ancestor:
            return True
        if current in seen:
            continue
        seen.add(current)
        for cls_node in classes_by_name.get(current, ()):
            for base in cls_node.bases:
                if isinstance(base, ast.Name):
                    stack.append(base.id)
                elif isinstance(base, ast.Attribute):
                    stack.append(base.attr)
    return False


def _collect_subscribed_topics(root: Path) -> set:
    topics = set()
    classes_by_name: dict = {}
    indirect_bases = set()

    for path in root.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                classes_by_name.setdefault(node.name, []).append(node)
                for attr in _indirect_subscribed_attrs(node):
                    indirect_bases.add((node.name, attr))
            elif isinstance(node, ast.Call):
                model_name = _direct_subscribed_model(node)
                if model_name and _is_model_name(model_name):
                    topics.add(model_name.lower())

    for base_name, attr in indirect_bases:
        for class_name, class_nodes in classes_by_name.items():
            if not _inherits_from(classes_by_name, class_name, base_name):
                continue
            for class_node in class_nodes:
                model_name = _class_attr_model(class_node, attr)
                if model_name:
                    topics.add(model_name.lower())

    return topics


def test_every_subscribed_model_is_registered():
    """Guard against adding a .subscribe() / .streaming() / tenant_streaming()
    caller (direct or via self.MODEL class attributes) without registering the
    model's topic in _ModelRegistry."""
    from gpustack.server.coordinator.models import get_model_for_topic

    # Models that intentionally do not cross server instances via _ModelRegistry:
    # - GPUDevice: read-only SQL view over workers, not published on 'gpudevice'.
    # - ResourceEvent: produced and consumed exclusively on the leader process.
    exempt = {"gpudevice", "resourceevent"}

    root = Path(__file__).resolve().parents[2] / "gpustack"
    subscribed_topics = _collect_subscribed_topics(root)

    missing = sorted(
        topic
        for topic in subscribed_topics - exempt
        if get_model_for_topic(topic) is None
    )
    assert missing == [], f"Subscribed topics missing from _ModelRegistry: {missing}"


def test_subscribed_topic_collector_resolves_subclass_model_attr(tmp_path):
    """Ensure base-class ``self.MODEL.subscribe(...)`` and keyword-arg
    ``tenant_streaming(model=...)`` both resolve their model topics."""
    (tmp_path / "controllers.py").write_text(
        "class BaseController:\n"
        "    MODEL = None\n"
        "    async def start(self):\n"
        "        async for _ in self.MODEL.subscribe(source='test'):\n"
        "            pass\n\n"
        "class WidgetController(BaseController):\n"
        "    MODEL = UnregisteredWidget\n\n"
        "def route(ctx):\n"
        "    return tenant_streaming(model=KeywordWidget, ctx=ctx)\n",
        encoding="utf-8",
    )

    assert _collect_subscribed_topics(tmp_path) == {
        "unregisteredwidget",
        "keywordwidget",
    }


@pytest.fixture(
    params=[
        (
            GPUInstance,
            {
                "id": 101,
                "name": "gi-1",
                "owner_principal_id": 1,
                "spec": GPUInstanceSpec(type_="gpu", image="busybox"),
            },
        ),
        (
            GPUInstancePersistentVolume,
            {
                "id": 102,
                "name": "pv-1",
                "owner_principal_id": 1,
                "spec": GPUInstancePersistentVolumeSpec(type_="pvt-1", capacity="10Gi"),
            },
        ),
        (
            GPUInstancePersistentVolumeType,
            {
                "id": 103,
                "name": "pvt-1",
                "owner_principal_id": 1,
                "spec": GPUInstancePersistentVolumeTypeSpec(),
            },
        ),
        (
            GPUInstanceSSHPublicKey,
            {
                "id": 104,
                "name": "key-1",
                "owner_principal_id": 1,
                "spec": GPUInstanceSSHPublicKeySpec(data="ssh-ed25519 AAAA"),
            },
        ),
        (
            GPUInstanceTemplate,
            {
                "id": 105,
                "name": "tpl-1",
                "owner_principal_id": 1,
                "spec": GPUInstanceSpecTemplate(image="busybox"),
            },
        ),
        (
            GPUInstanceType,
            {
                "id": 106,
                "cluster_id": 1,
                "name": "type-1",
                "spec": GPUInstanceTypeSpec(),
            },
        ),
    ],
    ids=[
        "gpuinstance",
        "gpuinstancepersistentvolume",
        "gpuinstancepersistentvolumetype",
        "gpuinstancesshpublickey",
        "gpuinstancetemplate",
        "gpuinstancetype",
    ],
)
def gpu_service_row(request):
    model, fields = request.param
    return model(**fields)


@pytest.mark.asyncio
async def test_cross_instance_gpu_service_creation_reaches_subscriber(gpu_service_row):
    row = gpu_service_row
    model = type(row)
    topic = model.__name__.lower()
    bus = EventBus()
    subscriber = bus.subscribe(topic, source="test")

    with (
        patch("gpustack.server.coordinator.cache._cache_manager", EventCacheManager()),
        patch("gpustack.server.db.async_session", _FakeSession),
        patch.object(model, "one_by_id", return_value=row),
    ):
        await bus._process_coordinator_event(
            Event(type=EventType.CREATED, data={"id": row.id}), topic
        )
        delivered = await asyncio.wait_for(subscriber.receive(), timeout=1)

    assert delivered.type == EventType.CREATED
    assert delivered.data is row


@pytest.mark.parametrize(
    "model, fields",
    [
        (
            GPUInstance,
            {
                "id": 101,
                "name": "gi-1",
                "owner_principal_id": 1,
                "spec": GPUInstanceSpec(type_="gpu", image="busybox"),
            },
        ),
        (
            GPUInstancePersistentVolume,
            {
                "id": 102,
                "name": "pv-1",
                "owner_principal_id": 1,
                "spec": GPUInstancePersistentVolumeSpec(type_="pvt-1", capacity="10Gi"),
            },
        ),
    ],
    ids=["gpuinstance", "gpuinstancepersistentvolume"],
)
@pytest.mark.asyncio
async def test_remote_gpu_service_delete_after_preload_delivers_cached_row(
    model, fields
):
    from gpustack.server.server import Server

    row = model(**fields)
    topic = model.__name__.lower()
    server = Server(config=None, worker_process=None)
    server._coordinator = _FakeDistributedCoordinator()
    bus = EventBus()
    subscriber = bus.subscribe(topic, source="test")

    with (
        patch("gpustack.server.coordinator.cache._cache_manager", EventCacheManager()),
        patch("gpustack.server.server.async_session", _FakeSession),
        patch.object(ActiveRecordMixin, "all", return_value=[]),
        patch.object(model, "all", return_value=[row]),
        patch("gpustack.server.db.async_session", _FakeSession),
        patch.object(model, "one_by_id", return_value=None),
    ):
        await server._preload_change_detector_cache()
        await bus._process_coordinator_event(
            Event(type=EventType.DELETED, data={"id": row.id}), topic
        )
        delivered = await asyncio.wait_for(subscriber.receive(), timeout=1)

    assert delivered.type == EventType.DELETED
    assert delivered.data is row


@pytest.mark.parametrize(
    "model, before_fields, after_fields, expected_field",
    [
        (
            GPUInstance,
            {
                "id": 201,
                "name": "gi-1",
                "owner_principal_id": 1,
                "spec": GPUInstanceSpec(type_="gpu", image="busybox"),
            },
            {
                "id": 201,
                "name": "gi-1",
                "owner_principal_id": 1,
                "spec": GPUInstanceSpec(
                    type_="gpu",
                    image="busybox",
                    ssh_public_keys=[{"name": "k1"}],
                ),
            },
            "spec",
        ),
        (
            GPUInstancePersistentVolume,
            {
                "id": 202,
                "name": "pv-1",
                "owner_principal_id": 1,
                "spec": GPUInstancePersistentVolumeSpec(type_="pvt-1", capacity="10Gi"),
                "status": GPUInstancePersistentVolumeStatus(
                    phase=GPUInstancePersistentVolumePhase.READY
                ),
            },
            {
                "id": 202,
                "name": "pv-1",
                "owner_principal_id": 1,
                "spec": GPUInstancePersistentVolumeSpec(type_="pvt-1", capacity="10Gi"),
                "status": GPUInstancePersistentVolumeStatus(
                    phase=GPUInstancePersistentVolumePhase.DELETING
                ),
            },
            "status",
        ),
    ],
    ids=["gpuinstance-spec", "pv-deleting"],
)
@pytest.mark.asyncio
async def test_first_remote_gpu_service_update_after_preload_reports_changes(
    model, before_fields, after_fields, expected_field
):
    from gpustack.server.server import Server

    before = model(**before_fields)
    after = model(**after_fields)
    topic = model.__name__.lower()
    server = Server(config=None, worker_process=None)
    server._coordinator = _FakeDistributedCoordinator()
    bus = EventBus()
    subscriber = bus.subscribe(topic, source="test")

    with (
        patch("gpustack.server.coordinator.cache._cache_manager", EventCacheManager()),
        patch("gpustack.server.server.async_session", _FakeSession),
        patch.object(ActiveRecordMixin, "all", return_value=[]),
        patch.object(model, "all", return_value=[before]),
        patch("gpustack.server.db.async_session", _FakeSession),
        patch.object(model, "one_by_id", return_value=after),
    ):
        await server._preload_change_detector_cache()
        await bus._process_coordinator_event(
            Event(type=EventType.UPDATED, data={"id": before.id}), topic
        )
        delivered = await asyncio.wait_for(subscriber.receive(), timeout=1)

    assert delivered.type == EventType.UPDATED
    assert delivered.data is after
    assert delivered.changed_fields[expected_field] == (
        getattr(before, expected_field),
        getattr(after, expected_field),
    )


@pytest.fixture(
    params=[
        (CacheService, {"provider_name": "LMCache"}),
        (CacheServiceInstance, {"cache_service_id": 7, "worker_id": 3}),
    ],
    ids=["service", "instance"],
)
def cache_row(request):
    model, fields = request.param
    return model.model_validate({"id": 17, "name": "cache", "cluster_id": 1, **fields})


@pytest.mark.asyncio
async def test_cross_instance_cache_creation_reaches_subscriber(cache_row):
    row = cache_row
    model = type(row)
    topic = model.__name__.lower()
    bus = EventBus()
    subscriber = bus.subscribe(topic, source="test")

    with (
        patch("gpustack.server.coordinator.cache._cache_manager", EventCacheManager()),
        patch("gpustack.server.db.async_session", _FakeSession),
        patch.object(model, "one_by_id", return_value=row),
    ):
        await bus._process_coordinator_event(
            Event(type=EventType.CREATED, data={"id": row.id}), topic
        )
        delivered = await asyncio.wait_for(subscriber.receive(), timeout=1)

    assert delivered.type == EventType.CREATED
    assert delivered.data is row


@pytest.mark.asyncio
async def test_first_remote_cache_update_after_preload_reports_changes(cache_row):
    from gpustack.server.server import Server

    model = type(cache_row)
    topic = model.__name__.lower()
    changes = {"state": CacheServiceStateEnum.RUNNING}
    if isinstance(cache_row, CacheServiceInstance):
        changes["port"] = 5000
    updated = model.model_validate({**cache_row.model_dump(), **changes})
    server = Server(config=None, worker_process=None)
    server._coordinator = _FakeDistributedCoordinator()
    bus = EventBus()
    subscriber = bus.subscribe(topic, source="test")

    with (
        patch("gpustack.server.coordinator.cache._cache_manager", EventCacheManager()),
        patch("gpustack.server.server.async_session", _FakeSession),
        patch.object(ActiveRecordMixin, "all", return_value=[]),
        patch.object(model, "all", return_value=[cache_row]),
        patch("gpustack.server.db.async_session", _FakeSession),
        patch.object(model, "one_by_id", return_value=updated),
    ):
        await server._preload_change_detector_cache()
        await bus._process_coordinator_event(
            Event(type=EventType.UPDATED, data={"id": cache_row.id}), topic
        )
        delivered = await asyncio.wait_for(subscriber.receive(), timeout=1)

    for field, value in changes.items():
        assert delivered.changed_fields[field] == (getattr(cache_row, field), value)


@pytest.mark.asyncio
async def test_coalescing_preserves_an_unknown_remote_diff(cache_row):
    model = type(cache_row)
    topic = model.__name__.lower()
    bus = EventBus()
    subscriber = bus.subscribe(topic, source="test")
    observer = bus.subscribe(topic, source="test")
    with (
        patch("gpustack.server.coordinator.cache._cache_manager", EventCacheManager()),
        patch("gpustack.server.db.async_session", _FakeSession),
        patch.object(model, "one_by_id", return_value=cache_row),
    ):
        for first in (True, False):
            await bus._process_coordinator_event(
                Event(type=EventType.UPDATED, data={"id": cache_row.id}), topic
            )
            observed = await asyncio.wait_for(observer.receive(), timeout=1)
            assert observed.changes_unknown is first
        delivered = await asyncio.wait_for(subscriber.receive(), timeout=1)
        assert delivered.changes_unknown
        assert delivered.changed_fields == {}


async def _deliver(event_type, warm_cache):
    """Push a wire-shaped event through the bus and return what a subscriber got.

    Mirrors the receiving side of a cross-instance hop: the coordinator hands
    _process_coordinator_event an id-only payload, and whatever comes out the
    other side is what every consumer must be written against.
    """
    clear_all_caches()
    bus = EventBus()
    subscriber = bus.subscribe("modelroute", source="test")

    with (
        patch("gpustack.server.bus.get_model_for_topic", return_value=_FakeRow),
        patch("gpustack.server.db.async_session", _FakeSession),
    ):
        if warm_cache:
            # Only a prior cross-instance non-DELETE warms the detector.
            await bus._process_coordinator_event(
                Event(type=EventType.UPDATED, data={"id": 5}, id=5), "modelroute"
            )
            await asyncio.sleep(0.05)
            while not subscriber.queue.empty():
                subscriber.queue.get_nowait()

        await bus._process_coordinator_event(
            Event(type=event_type, data={"id": 5}, id=5), "modelroute"
        )
        await asyncio.sleep(0.05)

    if subscriber.queue.empty():
        return None
    return subscriber.queue.get_nowait().data


class _FakeRow:
    def __init__(self, id):
        self.id = id

    @classmethod
    async def one_by_id(cls, session, id, **kwargs):
        return cls(id)


class _FakeSession:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class _FakeDistributedCoordinator:
    """Stands in for an out-of-tree coordinator: events reach us from peers."""

    is_distributed = True

    def subscribe(self, channel, callback):
        pass


class _FakeLocalCoordinator:
    """Stands in for LocalCoordinator: nothing reaches us from anywhere else."""

    is_distributed = False


@pytest.mark.asyncio
@pytest.mark.parametrize("event_type", [EventType.CREATED, EventType.UPDATED])
async def test_non_delete_events_are_always_delivered_hydrated(event_type):
    """The invariant the consumer guards rest on.

    A CREATED/UPDATED that crosses instances is re-read from the database
    before delivery, so it never reaches a subscriber id-only. That is why a
    handler may guard on the payload shape without skipping any update -- the
    guard can only ever fire for a delete.
    """
    delivered = await _deliver(event_type, warm_cache=False)

    assert isinstance(delivered, _FakeRow)
    assert delivered.id == 5


@pytest.mark.asyncio
async def test_only_a_delete_with_a_cold_cache_is_delivered_id_only():
    """The one path that produces the dict -- and the one that hides it.

    With the detector warm the delete is enriched from cache and arrives
    hydrated, which is why this reproduces on some instances and not others.
    """
    assert await _deliver(EventType.DELETED, warm_cache=False) == {"id": 5}
    assert isinstance(await _deliver(EventType.DELETED, warm_cache=True), _FakeRow)


@pytest.mark.asyncio
async def test_locally_published_row_warms_the_change_detector():
    """A row this instance created must be enrichable when another deletes it.

    The detector used to be warmed only by cross-instance events, so a row
    created here was never in our own cache -- create on A, delete on B, and
    A got a payload it could not act on. Publishing locally now warms it, so
    the later cross-instance DELETE is enriched from cache instead.
    """
    clear_all_caches()
    bus = EventBus()
    bus.set_coordinator(_FakeDistributedCoordinator())
    subscriber = bus.subscribe("modelroute", source="test")
    row = _FakeRow(5)

    with (
        patch("gpustack.server.bus.get_model_for_topic", return_value=_FakeRow),
        patch("gpustack.server.db.async_session", _FakeSession),
    ):
        # The local publish path: data is the row itself, not an id-only dict.
        await bus._process_coordinator_event(
            Event(type=EventType.CREATED, data=row, id=5), "modelroute"
        )
        await asyncio.sleep(0.05)
        while not subscriber.queue.empty():
            subscriber.queue.get_nowait()

        assert get_change_detector("modelroute").get(5) is row

        # Now the delete arrives from the instance that served it.
        await bus._process_coordinator_event(
            Event(type=EventType.DELETED, data={"id": 5}, id=5), "modelroute"
        )
        await asyncio.sleep(0.05)

    delivered = subscriber.queue.get_nowait().data
    assert delivered is row, "delete should have been enriched from the local write"


@pytest.mark.asyncio
async def test_local_delete_forgets_the_row():
    """The counterpart: a row deleted here must not linger in the cache."""
    clear_all_caches()
    bus = EventBus()
    bus.set_coordinator(_FakeDistributedCoordinator())
    bus.subscribe("modelroute", source="test")
    row = _FakeRow(5)

    with (
        patch("gpustack.server.bus.get_model_for_topic", return_value=_FakeRow),
        patch("gpustack.server.db.async_session", _FakeSession),
    ):
        await bus._process_coordinator_event(
            Event(type=EventType.CREATED, data=row, id=5), "modelroute"
        )
        await asyncio.sleep(0.05)
        assert get_change_detector("modelroute").get(5) is row

        await bus._process_coordinator_event(
            Event(type=EventType.DELETED, data=row, id=5), "modelroute"
        )
        await asyncio.sleep(0.05)

    assert get_change_detector("modelroute").get(5) is None


def test_event_field_rejects_being_handed_the_event():
    """The asymmetry with resolve_event_id is easy to trip over, and reading a
    field off an Event would otherwise silently yield the default."""
    event = Event(type=EventType.DELETED, data=_Row(42, "r"), id=42)

    with pytest.raises(TypeError, match="takes Event.data"):
        event_field(event, "name")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "coordinator, topic, reason",
    [
        (_FakeLocalCoordinator(), "modelroute", "single-node"),
        (_FakeDistributedCoordinator(), "_unregistered_topic", "unregistered topic"),
        (None, "modelroute", "no coordinator"),
    ],
)
async def test_local_row_is_not_cached_where_nothing_could_read_it(
    coordinator, topic, reason
):
    """The cache is only ever read from the id-only branch, so writing to it
    outside the cases that reach that branch is pure cost -- up to maxsize
    detached rows per topic, and on an append-only table with monotonic ids
    the LRU never even hits.

    Single-node is the default deployment and has no cross-instance path at
    all; an unregistered topic returns before the lookup in every mode.
    """
    clear_all_caches()
    bus = EventBus()
    if coordinator is not None:
        bus.set_coordinator(coordinator)
    bus.subscribe(topic, source="test")

    with (
        patch("gpustack.server.bus.get_model_for_topic", return_value=None),
        patch("gpustack.server.db.async_session", _FakeSession),
    ):
        await bus._process_coordinator_event(
            Event(type=EventType.CREATED, data=_FakeRow(5), id=5), topic
        )
        await asyncio.sleep(0.05)

    assert get_change_detector(topic).get(5) is None, f"cached despite {reason}"


@pytest.mark.asyncio
async def test_local_write_sharpens_changed_fields_of_a_later_remote_event():
    """Warming the detector locally also moves the diff baseline forward.

    ``changed_fields`` is computed against the last state this instance knew.
    Before, that was only the startup snapshot or the last cross-instance
    event, so a locally-served write was invisible to it and the next remote
    event diffed against a stale baseline. Several handlers gate on this
    (``"state"``, ``"labels"``, ``"deleted_at"``), so the sharper baseline
    means fewer missed transitions.
    """
    clear_all_caches()
    bus = EventBus()
    bus.set_coordinator(_FakeDistributedCoordinator())
    subscriber = bus.subscribe("worker", source="test")

    served_here = _FakeRow(5)
    served_here.state = "READY"
    remote = _FakeRow(5)
    remote.state = "NOT_READY"

    async def _returns_remote(cls, session, id, **kwargs):
        return remote

    with (
        patch("gpustack.server.bus.get_model_for_topic", return_value=_FakeRow),
        patch("gpustack.server.db.async_session", _FakeSession),
        patch.object(_FakeRow, "one_by_id", classmethod(_returns_remote)),
    ):
        # A write this instance served: state becomes READY.
        await bus._process_coordinator_event(
            Event(type=EventType.UPDATED, data=served_here, id=5), "worker"
        )
        await asyncio.sleep(0.05)
        # Drain via receive(), not get_nowait(): UPDATED events coalesce on
        # latest_by_key, and only receive() pops that.
        await asyncio.wait_for(subscriber.receive(), timeout=1)

        # Then a peer flips it back, and we learn about it id-only.
        await bus._process_coordinator_event(
            Event(type=EventType.UPDATED, data={"id": 5}, id=5), "worker"
        )
        await asyncio.sleep(0.05)

    delivered = subscriber.queue.get_nowait()
    assert delivered.changed_fields.get("state") == ("READY", "NOT_READY")


@pytest.mark.asyncio
async def test_coalesced_diff_spans_only_updates_queued_for_this_subscriber():
    slow, fast = Subscriber(), Subscriber()
    changes = [
        {"state": ("pending", "running")},
        {"port": (None, 123)},
        {"state": ("running", "pending")},
    ]
    for diff in changes:
        event = Event(type=EventType.UPDATED, data={"id": 9}, changed_fields=diff)
        await slow.enqueue(event)
        await fast.enqueue(event)
        assert (await fast.receive()).changed_fields == diff
    assert (await slow.receive()).changed_fields == {
        "state": (["pending"], ["pending"]),
        "port": (None, 123),
    }


@pytest.mark.asyncio
async def test_coalesced_relationship_deltas_keep_additions_and_removals():
    from types import SimpleNamespace
    from gpustack.schemas.model_routes import ModelRoute

    subscriber = Subscriber()
    route = ModelRoute.model_construct(id=3)
    a, b, c = (SimpleNamespace(id=i) for i in (1, 2, 3))
    x = SimpleNamespace(id=None, name="x")
    y = SimpleNamespace(id=None, name="y")
    for delta in [([a], [b, x, y]), ([b], [c])]:
        await subscriber.enqueue(
            Event(
                type=EventType.UPDATED,
                id=3,
                data=route,
                changed_fields={"route_targets": delta},
            )
        )
    assert subscriber.queue.qsize() == 1
    assert (await subscriber.receive()).changed_fields["route_targets"] == (
        [a],
        [x, y, c],
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("mixed", [False, True])
async def test_list_column_membership_merges_remote_and_local_history(mixed):
    from pydantic import BaseModel

    from gpustack.server.coordinator.cache import ChangeDetector

    class Row(BaseModel):
        id: int
        members: list

    detector = ChangeDetector("sample")
    a, b, c, d = ({"id": i} for i in range(4))
    rows = [Row(id=7, members=members) for members in ([a, d], [b], [a, c])]
    first = detector.detect_changes(rows[0], rows[1])
    second = (
        {"members": ([rows[1].members], [rows[2].members])}
        if mixed
        else detector.detect_changes(rows[1], rows[2])
    )
    subscriber = Subscriber()
    for row, changes in zip(rows[1:], (first, second)):
        await subscriber.enqueue(
            Event(type=EventType.UPDATED, data=row, changed_fields=changes)
        )
    assert (await subscriber.receive()).changed_fields["members"] == ([d], [c])


@pytest.mark.asyncio
@pytest.mark.parametrize("bare_first", [False, True])
@pytest.mark.parametrize("remote_unknown", [False, True])
async def test_coalescing_with_bare_update_keeps_latest_diff(
    bare_first, remote_unknown
):
    subscriber = Subscriber()
    bare = Event(type=EventType.UPDATED, data={"id": 9}, changes_unknown=remote_unknown)
    detailed = Event(
        type=EventType.UPDATED,
        data={"id": 9},
        changed_fields={"state_message": ("old", "new")},
    )
    for event in (bare, detailed) if bare_first else (detailed, bare):
        await subscriber.enqueue(event)
    merged = await subscriber.receive()
    assert merged.changed_fields == (detailed.changed_fields if bare_first else {})
    assert merged.changes_unknown == (remote_unknown or not bare_first)


@pytest.mark.asyncio
async def test_coalesced_known_empty_updates_keep_their_known_diff():
    subscriber = Subscriber()
    for _ in range(2):
        await subscriber.enqueue(Event(type=EventType.UPDATED, data={"id": 9}))
    merged = await subscriber.receive()
    assert merged.changed_fields == {}
    assert not merged.changes_unknown


@pytest.mark.asyncio
@pytest.mark.parametrize("remote_first", [False, True])
@pytest.mark.parametrize(
    ("old", "new"),
    [({"a": 1}, {"b": 2}), (None, None), (None, {"b": 2}), ({"a": 1}, None)],
)
async def test_coalesced_scalar_has_local_history_shape(remote_first, old, new):
    subscriber = Subscriber()
    middle = {"a": 2}
    before = [] if old is None else [old]
    after = [] if new is None else [new]
    changes = (
        ((old, middle), ([middle], after))
        if remote_first
        else ((before, [middle]), (middle, new))
    )
    for change in changes:
        await subscriber.enqueue(
            Event(
                type=EventType.UPDATED,
                data={"id": 9},
                changed_fields={"config": change},
            )
        )
    assert (await subscriber.receive()).changed_fields["config"] == (before, after)


@pytest.mark.asyncio
async def test_route_key_dispatches_only_matching_subscribers_and_wildcards():
    from types import SimpleNamespace

    bus = EventBus()
    sub_c1 = bus.subscribe(
        "modelinstance", source="streaming", route_key=("cluster_id", 1)
    )
    sub_c2 = bus.subscribe(
        "modelinstance", source="streaming", route_key=("cluster_id", 2)
    )
    sub_all = bus.subscribe("modelinstance", source="controller")

    ev = Event(
        type=EventType.UPDATED,
        data=SimpleNamespace(id=10, cluster_id=1),
        id=10,
    )
    await bus.publish("modelinstance", ev)

    assert not bus._pending_tasks
    assert sub_c1.queue.qsize() == 1
    assert sub_c2.queue.qsize() == 0
    assert sub_all.queue.qsize() == 1
    assert (await sub_c1.receive()).id == 10
    assert (await sub_all.receive()).id == 10

    bus.unsubscribe("modelinstance", sub_c1)
    bus.unsubscribe("modelinstance", sub_c2)
    bus.unsubscribe("modelinstance", sub_all)
    assert "modelinstance" not in bus._indexed_subscribers
    assert "modelinstance" not in bus._wildcard_subscribers


@pytest.mark.asyncio
async def test_id_only_tombstone_broadcasts_to_indexed_subscribers():
    bus = EventBus()
    sub_c1 = bus.subscribe(
        "modelinstance", source="streaming", route_key=("cluster_id", 1)
    )
    sub_c2 = bus.subscribe(
        "modelinstance", source="streaming", route_key=("cluster_id", 2)
    )

    tombstone = Event(type=EventType.DELETED, data={"id": 42}, id=42)
    await bus.publish("modelinstance", tombstone)

    assert (await sub_c1.receive()).id == 42
    assert (await sub_c2.receive()).id == 42
    bus.unsubscribe("modelinstance", sub_c1)
    bus.unsubscribe("modelinstance", sub_c2)


@pytest.mark.asyncio
async def test_subscriber_preserves_fifo_when_backpressure_drains():
    """A newer event arriving while an earlier backpressured put is still
    pending must not jump ahead via put_nowait once the consumer frees a slot."""
    bus = EventBus()
    sub = Subscriber(topic="t", source="test", queue_size=1)
    bus.subscribers["t"] = [sub]
    bus._wildcard_subscribers["t"] = [sub]

    e1 = Event(type=EventType.CREATED, data={"id": 1}, id=1)
    e2 = Event(type=EventType.CREATED, data={"id": 2}, id=2)
    e3 = Event(type=EventType.DELETED, data={"id": 2}, id=2)

    # Fill the single slot, then park e2 on backpressure.
    await bus.publish("t", e1)
    await bus.publish("t", e2)
    assert sub._pending_puts == 1

    # Free the slot without letting e2's task resume first, then publish e3.
    first = sub.queue.get_nowait()
    assert first.id == 1
    assert not sub.queue.full()

    await bus.publish("t", e3)
    assert sub._pending_puts == 2

    second = await sub.receive()
    third = await sub.receive()
    assert [second.type, third.type] == [EventType.CREATED, EventType.DELETED]
    assert [second.id, third.id] == [2, 2]
    assert sub._pending_puts == 0


@pytest.mark.asyncio
async def test_route_event_tolerates_unhashable_indexed_field_values():
    from types import SimpleNamespace

    bus = EventBus()
    sub_indexed = bus.subscribe("t", source="streaming", route_key=("cluster_id", 1))
    sub_wildcard = bus.subscribe("t", source="controller")

    ev = Event(
        type=EventType.UPDATED,
        data=SimpleNamespace(id=7, cluster_id=["unexpected"]),
        id=7,
    )
    await bus.publish("t", ev)

    assert sub_indexed.queue.qsize() == 0
    assert (await sub_wildcard.receive()).id == 7
    bus.unsubscribe("t", sub_indexed)
    bus.unsubscribe("t", sub_wildcard)


@pytest.mark.asyncio
async def test_closed_subscriber_skips_unstarted_backpressure_put():
    """Closing a subscriber before a spawned backpressure task starts must not
    enqueue into the drained queue or bump ENQUEUED."""
    from gpustack.server.bus import EventCountKind

    bus = EventBus()
    sub = Subscriber(topic="t", source="test", queue_size=1)
    bus.subscribers["t"] = [sub]
    bus._wildcard_subscribers["t"] = [sub]

    await bus.publish("t", Event(type=EventType.CREATED, data={"id": 1}, id=1))
    await bus.publish("t", Event(type=EventType.CREATED, data={"id": 2}, id=2))
    assert sub._pending_puts == 1

    # Close before the backpressure task for id=2 has run its first step.
    sub.close()
    await asyncio.sleep(0)

    assert sub.queue.empty()
    assert sub.latest_by_key == {}
    assert sub._pending_puts == 0
    assert sub.event_counts.get((EventCountKind.ENQUEUED, EventType.CREATED.name)) == 1


@pytest.mark.asyncio
async def test_partial_dict_missing_route_field_broadcasts_to_indexed_subscribers():
    """A partial dict payload that has extra keys (so not id-only) but omits the
    indexed route field must fall back to broadcasting to every bucket on that
    field rather than being silently dropped."""
    bus = EventBus()
    sub_c1 = bus.subscribe(
        "modelinstance", source="streaming", route_key=("cluster_id", 1)
    )
    sub_c2 = bus.subscribe(
        "modelinstance", source="streaming", route_key=("cluster_id", 2)
    )

    partial = Event(
        type=EventType.UPDATED,
        data={"id": 55, "state": "error"},
        id=55,
    )
    await bus.publish("modelinstance", partial)

    assert (await sub_c1.receive()).id == 55
    assert (await sub_c2.receive()).id == 55
    bus.unsubscribe("modelinstance", sub_c1)
    bus.unsubscribe("modelinstance", sub_c2)


@pytest.mark.asyncio
async def test_coordinator_event_enriches_cluster_and_worker_pool_summary_counts():
    """Cross-instance coordinator enrichment for cluster and workerpool topics
    must populate lightweight summary counts before routing to watch subscribers."""
    from sqlalchemy.ext.asyncio import create_async_engine
    from sqlmodel.ext.asyncio.session import AsyncSession

    from gpustack.schemas.clusters import (
        Cluster,
        ClusterPublic,
        WorkerPool,
        WorkerPoolPublic,
    )
    from gpustack.schemas.models import Model, SourceEnum
    from gpustack.schemas.workers import (
        GPUDeviceStatus,
        MemoryInfo,
        Worker,
        WorkerStateEnum,
        WorkerStatus,
    )

    clear_all_caches()
    engine = create_async_engine("sqlite+aiosqlite://")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(Cluster.__table__.create)
            await conn.run_sync(WorkerPool.__table__.create)
            await conn.run_sync(Worker.__table__.create)
            await conn.run_sync(Model.__table__.create)

        def _gpu_status(count: int) -> WorkerStatus:
            return WorkerStatus(
                gpu_devices=[
                    GPUDeviceStatus(
                        index=i,
                        name="NVIDIA A100",
                        vendor="nvidia",
                        memory=MemoryInfo(total=80 * 1024**3, used=0),
                    )
                    for i in range(count)
                ]
            )

        async with AsyncSession(engine, expire_on_commit=False) as session:
            session.add_all(
                [
                    Cluster(id=1, name="ha-cluster", owner_principal_id=1),
                    WorkerPool(
                        id=10,
                        name="ha-pool",
                        cluster_id=1,
                        owner_principal_id=1,
                        instance_type="gpu-1",
                        os_image="ubuntu-22.04",
                        image_name="gpustack/gpustack:dev",
                    ),
                    Worker(
                        id=101,
                        name="w1",
                        hostname="h1",
                        cluster_id=1,
                        worker_pool_id=10,
                        owner_principal_id=1,
                        ip="10.0.0.1",
                        ifname="eth0",
                        port=10150,
                        metrics_port=10151,
                        worker_uuid="uuid-101",
                        state=WorkerStateEnum.READY,
                        status=_gpu_status(4),
                    ),
                    Worker(
                        id=102,
                        name="w2",
                        hostname="h2",
                        cluster_id=1,
                        worker_pool_id=10,
                        owner_principal_id=1,
                        ip="10.0.0.2",
                        ifname="eth0",
                        port=10150,
                        metrics_port=10151,
                        worker_uuid="uuid-102",
                        state=WorkerStateEnum.NOT_READY,
                        status=_gpu_status(2),
                    ),
                    Model(
                        id=1,
                        name="m1",
                        cluster_id=1,
                        owner_principal_id=1,
                        source=SourceEnum.HUGGING_FACE,
                        huggingface_repo_id="org/m1",
                        backend="vllm",
                    ),
                ]
            )
            await session.commit()

        bus = EventBus()
        bus.set_coordinator(_FakeDistributedCoordinator())
        cluster_sub = bus.subscribe("cluster", source="streaming")
        pool_sub = bus.subscribe("workerpool", source="streaming")

        with patch(
            "gpustack.server.db.async_session",
            lambda: AsyncSession(engine, expire_on_commit=False),
        ):
            await bus._process_coordinator_event(
                Event(type=EventType.UPDATED, data={"id": 1}, id=1), "cluster"
            )
            await bus._process_coordinator_event(
                Event(type=EventType.UPDATED, data={"id": 10}, id=10), "workerpool"
            )

        cluster_event = await asyncio.wait_for(cluster_sub.receive(), timeout=1)
        cluster_pub = ClusterPublic.model_validate(cluster_event.data)
        assert (
            cluster_pub.workers,
            cluster_pub.ready_workers,
            cluster_pub.gpus,
            cluster_pub.models,
        ) == (2, 1, 6, 1)

        pool_event = await asyncio.wait_for(pool_sub.receive(), timeout=1)
        pool_pub = WorkerPoolPublic.model_validate(pool_event.data)
        assert (pool_pub.workers, pool_pub.ready_workers) == (2, 1)

        bus.unsubscribe("cluster", cluster_sub)
        bus.unsubscribe("workerpool", pool_sub)
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_coordinator_events_for_same_key_preserve_arrival_order():
    """A slow UPDATED DB fetch must not overtake a subsequent DELETED for the same ID
    and resurrect the deleted entity in ChangeDetector or downstream subscribers."""
    from gpustack.schemas.models import Model, SourceEnum

    clear_all_caches()
    bus = EventBus()
    bus.set_coordinator(_FakeDistributedCoordinator())
    sub = bus.subscribe("model", source="test")

    detector = get_change_detector("model")
    initial = Model(
        id=7,
        name="m-initial",
        replicas=1,
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/m",
        backend="vllm",
    )
    detector.put(7, initial)

    update_fetch_started = asyncio.Event()
    release_update_fetch = asyncio.Event()

    class _DummySessionCtx:
        async def __aenter__(self):
            return object()

        async def __aexit__(self, exc_type, exc, tb):
            return False

    call_count = 0

    async def fake_one_by_id(_session, obj_id):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            update_fetch_started.set()
            await release_update_fetch.wait()
            return Model(
                id=obj_id,
                name="m-initial",
                replicas=2,
                source=SourceEnum.HUGGING_FACE,
                huggingface_repo_id="org/m",
                backend="vllm",
            )
        return None

    with (
        patch("gpustack.server.db.async_session", lambda: _DummySessionCtx()),
        patch.object(Model, "one_by_id", side_effect=fake_one_by_id),
    ):
        bus._on_coordinator_event(
            Event(type=EventType.UPDATED, data={"id": 7}, id=7), "model"
        )
        await asyncio.wait_for(update_fetch_started.wait(), timeout=1)

        bus._on_coordinator_event(
            Event(type=EventType.DELETED, data={"id": 7}, id=7), "model"
        )
        # Let any unserialized tasks run while the first fetch is still blocked.
        await asyncio.sleep(0.05)
        release_update_fetch.set()

        first = await asyncio.wait_for(sub.receive(), timeout=1)
        second = await asyncio.wait_for(sub.receive(), timeout=1)

    assert first.type == EventType.UPDATED
    assert second.type == EventType.DELETED
    assert detector.get(7) is None
    bus.unsubscribe("model", sub)


@pytest.mark.asyncio
async def test_coordinator_event_db_fetches_respect_concurrency_limit(monkeypatch):
    """Concurrent cross-instance event enrichment must bound simultaneous DB sessions."""
    import gpustack.server.bus as bus_mod
    from gpustack.schemas.models import Model, SourceEnum

    clear_all_caches()
    monkeypatch.setattr(
        bus_mod, "EVENT_BUS_COORDINATOR_FETCH_CONCURRENCY", 3, raising=False
    )

    bus = EventBus()
    bus.set_coordinator(_FakeDistributedCoordinator())
    sub = bus.subscribe("model", source="test")

    active_sessions = 0
    peak_sessions = 0

    class _CountingSessionCtx:
        async def __aenter__(self):
            nonlocal active_sessions, peak_sessions
            active_sessions += 1
            peak_sessions = max(peak_sessions, active_sessions)
            await asyncio.sleep(0.02)
            return object()

        async def __aexit__(self, exc_type, exc, tb):
            nonlocal active_sessions
            active_sessions -= 1
            return False

    async def fake_one_by_id(_session, obj_id):
        return Model(
            id=obj_id,
            name=f"m-{obj_id}",
            replicas=1,
            source=SourceEnum.HUGGING_FACE,
            huggingface_repo_id="org/m",
            backend="vllm",
        )

    total = 15
    with (
        patch("gpustack.server.db.async_session", lambda: _CountingSessionCtx()),
        patch.object(Model, "one_by_id", side_effect=fake_one_by_id),
    ):
        for idx in range(1, total + 1):
            bus._on_coordinator_event(
                Event(type=EventType.CREATED, data={"id": idx}, id=idx), "model"
            )
        received = [
            await asyncio.wait_for(sub.receive(), timeout=2) for _ in range(total)
        ]

    assert len(received) == total
    assert peak_sessions <= 3
    bus.unsubscribe("model", sub)


@pytest.mark.asyncio
async def test_worker_preload_and_change_detector_omit_worker_status():
    """Preloading and caching Worker rows in ChangeDetector must not load or pin
    Worker.status blobs, while live enriched Worker events keep their status."""
    from sqlalchemy import event as sa_event
    from sqlalchemy.ext.asyncio import create_async_engine
    from sqlmodel.ext.asyncio.session import AsyncSession

    from gpustack.schemas.workers import (
        GPUDeviceStatus,
        MemoryInfo,
        Worker,
        WorkerStateEnum,
        WorkerStatus,
    )
    from gpustack.server.coordinator.cache import preload_cache

    clear_all_caches()
    engine = create_async_engine("sqlite+aiosqlite://")
    executed_sql = []

    def _capture_sql(_conn, _cursor, statement, _parameters, _context, _executemany):
        executed_sql.append(statement)

    try:
        async with engine.begin() as conn:
            await conn.run_sync(Worker.__table__.create)

        status_blob = WorkerStatus(
            gpu_devices=[
                GPUDeviceStatus(
                    index=0,
                    name="NVIDIA H100",
                    vendor="nvidia",
                    memory=MemoryInfo(total=80 * 1024**3, used=1024),
                )
            ]
        )
        async with AsyncSession(engine, expire_on_commit=False) as session:
            session.add(
                Worker(
                    id=1,
                    name="w-cache",
                    hostname="h-cache",
                    cluster_id=1,
                    ip="10.0.0.1",
                    ifname="eth0",
                    port=10150,
                    metrics_port=10151,
                    worker_uuid="u-cache-1",
                    labels={"env": "dev"},
                    state=WorkerStateEnum.READY,
                    status=status_blob,
                )
            )
            await session.commit()

        sa_event.listen(engine.sync_engine, "before_cursor_execute", _capture_sql)
        try:
            async with AsyncSession(engine, expire_on_commit=False) as session:
                count = await preload_cache("worker", Worker, session)
                assert count == 1
        finally:
            sa_event.remove(engine.sync_engine, "before_cursor_execute", _capture_sql)

        worker_selects = [s for s in executed_sql if "FROM workers" in s]
        assert worker_selects
        assert all("workers.status" not in s for s in worker_selects)

        detector = get_change_detector("worker")
        cached = detector.get(1)
        assert cached is not None
        assert cached.status is None

        async with AsyncSession(engine, expire_on_commit=False) as session:
            db_worker = await Worker.one_by_id(session, 1)
            db_worker.labels = {"env": "prod"}
            session.add(db_worker)
            await session.commit()

        bus = EventBus()
        bus.set_coordinator(_FakeDistributedCoordinator())
        sub = bus.subscribe("worker", source="streaming")
        with patch(
            "gpustack.server.db.async_session",
            lambda: AsyncSession(engine, expire_on_commit=False),
        ):
            await bus._process_coordinator_event(
                Event(type=EventType.UPDATED, data={"id": 1}, id=1), "worker"
            )

        delivered = await asyncio.wait_for(sub.receive(), timeout=1)
        assert delivered.data.status is not None
        assert "labels" in delivered.changed_fields
        assert "status" not in delivered.changed_fields
        assert detector.get(1).status is None
        bus.unsubscribe("worker", sub)
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_server_preload_change_detector_cache_rolls_back_failed_topic():
    """A failed topic preload must roll back the shared session so remaining topics
    do not fail with an aborted transaction."""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from gpustack.server.server import Server

    fake_session = SimpleNamespace(rollback=AsyncMock())

    class _FakeSessionCtx:
        async def __aenter__(self):
            return fake_session

        async def __aexit__(self, exc_type, exc, tb):
            return False

    preloaded_topics = []

    async def fake_preload(topic, _model_cls, _session):
        if topic == "worker":
            raise RuntimeError("simulated table failure")
        preloaded_topics.append(topic)
        return 1

    fake_server = SimpleNamespace(_coordinator=_FakeDistributedCoordinator())
    with (
        patch("gpustack.server.server.async_session", lambda: _FakeSessionCtx()),
        patch("gpustack.server.server.preload_cache", side_effect=fake_preload),
    ):
        await Server._preload_change_detector_cache(fake_server)

    fake_session.rollback.assert_awaited_once()
    assert "model" in preloaded_topics


@pytest.mark.asyncio
async def test_cancelled_coordinator_key_queue_evicts_key_mapping():
    """Cancelling an in-flight per-key drain task with pending queued events
    must propagate CancelledError and clear _coordinator_key_queues[key]."""
    from gpustack.schemas.models import Model

    clear_all_caches()
    bus = EventBus()
    bus.set_coordinator(_FakeDistributedCoordinator())
    sub = bus.subscribe("model", source="test")

    started = asyncio.Event()
    never = asyncio.Event()

    class _DummySessionCtx:
        async def __aenter__(self):
            return object()

        async def __aexit__(self, exc_type, exc, tb):
            return False

    async def blocked_one_by_id(_session, _obj_id):
        started.set()
        await never.wait()

    with (
        patch("gpustack.server.db.async_session", lambda: _DummySessionCtx()),
        patch.object(Model, "one_by_id", side_effect=blocked_one_by_id),
    ):
        bus._on_coordinator_event(
            Event(type=EventType.UPDATED, data={"id": 99}, id=99), "model"
        )
        await asyncio.wait_for(started.wait(), timeout=1)
        bus._on_coordinator_event(
            Event(type=EventType.DELETED, data={"id": 99}, id=99), "model"
        )
        assert ("model", 99) in bus._coordinator_key_queues

        tasks = list(bus._pending_tasks)
        assert len(tasks) == 1
        tasks[0].cancel()
        with pytest.raises(asyncio.CancelledError):
            await tasks[0]

    assert ("model", 99) not in bus._coordinator_key_queues
    bus.unsubscribe("model", sub)
