import asyncio
from collections import deque
import logging
from dataclasses import replace
from enum import Enum
from typing import Any, Callable, Deque, Dict, Iterable, List, Optional, Set, Tuple

from sqlalchemy import inspect

from gpustack.envs import (
    EVENT_BUS_COORDINATOR_FETCH_CONCURRENCY,
    EVENT_BUS_SUBSCRIBER_QUEUE_SIZE,
)
from gpustack.server.cache import evict_cached_all

# Re-export from coordinator.base for backward compatibility
from gpustack.server.coordinator.base import (
    Event,
    EventType,
    changed_scalar,
    event_changed,
    event_field,
    is_id_only,
    resolve_event_id,
)
from gpustack.server.coordinator.cache import ListDelta, get_change_detector
from gpustack.server.coordinator.models import get_model_for_topic

logger = logging.getLogger(__name__)
_MISSING = object()
# Local telemetry topic carrying status-only Worker updates for UI watch streams
# without waking control-plane controllers or triggering coordinator broadcasts.
WORKER_STATUS_TOPIC = "worker_status"
# Internal topic for synthetic ModelController wakeups (e.g. from instance,
# route, or worker controllers) so controller triggers do not fan out empty
# Model UPDATED frames to every worker watch stream.
MODEL_RECONCILE_TOPIC = "model_reconcile"


class EventCountKind(Enum):
    """Subscriber-side counter buckets surfaced as Prometheus labels.

    On the normal completion path:
    ``RECEIVED = FILTERED + COALESCED + ENQUEUED`` and
    ``BACKPRESSURED ⊆ ENQUEUED``. If a ``put`` is cancelled mid-flight,
    BACKPRESSURED may have been bumped without a matching ENQUEUED — the
    ``latest_by_key`` rollback in ``enqueue`` keeps the queue/dict
    invariant intact, but the counter invariant is best-effort.
    """

    RECEIVED = "received"
    FILTERED = "filtered"
    COALESCED = "coalesced"
    ENQUEUED = "enqueued"
    BACKPRESSURED = "backpressured"


# Re-export for backward compatibility
__all__ = [
    'WORKER_STATUS_TOPIC',
    'MODEL_RECONCILE_TOPIC',
    'Event',
    'EventType',
    'EventCountKind',
    'Subscriber',
    'EventBus',
    'event_bus',
    'set_coordinator',
    'event_decoder',
    # Payload-shape helpers. Exported here rather than left in
    # coordinator.base because this is the module consumers -- in-tree and
    # plugins alike -- already import Event/EventType from, and handling
    # both shapes is not optional for any of them. See Event's docstring.
    'changed_scalar',
    'event_changed',
    'event_field',
    'is_id_only',
    'resolve_event_id',
]


def event_decoder(obj):
    if "type" in obj:
        obj["type"] = EventType[obj["type"]]
    return obj


def _list_delta(history: Tuple[Any, Any], relationship: bool) -> ListDelta:
    if isinstance(history, ListDelta) or relationship:
        return ListDelta(*history)

    # SQLAlchemy wraps the snapshots of a list-valued column in scalar history.
    def snapshot(side):
        if isinstance(side, (tuple, list)) and side and isinstance(side[0], list):
            return side[0]
        return []

    old, new = history
    return ListDelta.between(snapshot(old), snapshot(new)) or ListDelta([], [])


def _row_key(row: Any) -> Tuple[str, Any]:
    """Distinguish pending relationship members until a database ID is available."""
    row_id = event_field(row, "id")
    return ("id", row_id) if row_id is not None else ("object", id(row))


def _merge_list_deltas(first: ListDelta, second: ListDelta) -> ListDelta:
    removed = {_row_key(row): row for row in first.removed}
    added = {_row_key(row): row for row in first.added}
    for row in second.removed:
        key = _row_key(row)
        if added.pop(key, None) is None:
            removed[key] = row
    for row in second.added:
        key = _row_key(row)
        if removed.pop(key, None) is None:
            added[key] = row
    return ListDelta(list(removed.values()), list(added.values()))


def _merge_updates(previous: Event, latest: Event) -> Event:
    """Retain differences since this subscriber last consumed the row."""
    unknown = previous.changes_unknown or latest.changes_unknown
    if not previous.changed_fields or not latest.changed_fields:
        # Consumers interpret a bare diff differently. Preserve the latest
        # diff and signal any known history discarded from the earlier update.
        return replace(latest, changes_unknown=unknown or bool(previous.changed_fields))
    merged = dict(previous.changed_fields)
    mapper = inspect(type(latest.data), raiseerr=False)
    relationships = mapper.relationships if mapper is not None else {}
    for name, change in latest.changed_fields.items():
        if name not in merged:
            merged[name] = change
            continue
        first = merged[name]
        relationship = relationships.get(name)
        if relationship is not None and not relationship.uselist:
            # To-one notifications can carry a pair of model summaries.
            merged[name] = (first[0], change[1])
        elif (
            relationship is not None
            or isinstance(first, ListDelta)
            or isinstance(change, ListDelta)
        ):
            merged[name] = _merge_list_deltas(
                _list_delta(first, relationship is not None),
                _list_delta(change, relationship is not None),
            )
        else:
            before = changed_scalar(first[0])
            after = changed_scalar(change[1])
            merged[name] = (
                [] if before is None else [before],
                [] if after is None else [after],
            )
    # The detector advances for every update, even while this subscriber's
    # earlier update is queued. Later diffs cannot recover an unknown baseline.
    return replace(
        latest,
        changed_fields=merged,
        changes_unknown=unknown,
    )


class Subscriber:
    """A bus subscriber owning its own bounded queue.

    UPDATED events for the same id are coalesced via ``latest_by_key``.
    Invariant: ``id ∈ latest_by_key`` iff there is (or will be) a queue
    token whose ``receive()`` will pop it. Publish paths enqueue synchronously
    when the queue has room and no backpressured puts are pending, and spawn a
    per-event task when full (see ``EventBus._route_event``), so backpressure
    stalls only the per-event task, not the caller.
    """

    def __init__(
        self,
        topic: Optional[str] = None,
        source: Optional[str] = None,
        event_types: Optional[Iterable[EventType]] = None,
        queue_size: Optional[int] = None,
        event_filter: Optional[Callable[[Event], bool]] = None,
        route_key: Optional[Tuple[str, Any]] = None,
    ):
        self.topic = topic
        self.source = source
        self.event_types: Optional[Set[EventType]] = (
            set(event_types) if event_types else None
        )
        self.event_filter = event_filter
        self.route_key = route_key
        self.queue: asyncio.Queue = asyncio.Queue(
            maxsize=(
                queue_size
                if queue_size is not None
                else EVENT_BUS_SUBSCRIBER_QUEUE_SIZE
            )
        )
        self.latest_by_key: Dict[Any, Event] = {}
        self._pending_puts: int = 0
        # Read by ``BusMetricsCollector`` and reflected as Prometheus counters.
        self.event_counts: Dict[Tuple[EventCountKind, str], int] = {}
        # Set by ``EventBus.unsubscribe``. Pending ``enqueue`` tasks still
        # retain a strong reference to this subscriber via ``_pending_tasks``,
        # and a task blocked on ``queue.put`` (full queue + slow/dead
        # consumer) would otherwise pin the subscriber + its 1024 queued
        # events alive forever. ``close()`` drains the queue so those puts
        # resolve and the tasks unwind.
        self._closed: bool = False

    def _bump(self, kind: EventCountKind, event_type: EventType) -> None:
        key = (kind, event_type.name)
        self.event_counts[key] = self.event_counts.get(key, 0) + 1

    def should_enqueue(self, event: Event) -> bool:
        """Pre-enqueue filter. Drops events the subscriber has opted out of."""
        if self.event_types is not None and event.type not in self.event_types:
            return False
        return self.event_filter is None or self.event_filter(event)

    def try_enqueue_nowait(
        self, event: Event, *, filter_passed: Optional[bool] = None
    ) -> Optional[Any]:
        """Synchronously enqueue when the queue has room; otherwise return a
        backpressure coroutine to be awaited or spawned by the caller.

        In single-threaded asyncio, the synchronous check-and-insert runs
        atomically without suspending, avoiding per-subscriber Task allocation
        and Lock overhead on the common non-full fast path.
        """
        if self._closed:
            return None

        self._bump(EventCountKind.RECEIVED, event.type)

        if filter_passed is None:
            passed = self.should_enqueue(event)
        else:
            passed = filter_passed and (
                self.event_types is None or event.type in self.event_types
            )
        if not passed:
            self._bump(EventCountKind.FILTERED, event.type)
            return None

        if event.type == EventType.UPDATED and event.id is not None:
            previous = self.latest_by_key.get(event.id)
            if previous is not None:
                self.latest_by_key[event.id] = _merge_updates(previous, event)
                self._bump(EventCountKind.COALESCED, event.type)
                return None
            self.latest_by_key[event.id] = event
            if not self.queue.full() and self._pending_puts == 0:
                self.queue.put_nowait(event)
                self._bump(EventCountKind.ENQUEUED, event.type)
                return None
            self._pending_puts += 1
            return self._put_updated_with_backpressure(event)

        if not self.queue.full() and self._pending_puts == 0:
            self.queue.put_nowait(event)
            self._bump(EventCountKind.ENQUEUED, event.type)
            return None
        self._pending_puts += 1
        return self._put_with_backpressure(event)

    async def _put_updated_with_backpressure(self, event: Event):
        try:
            await self._put_with_backpressure(event)
        except BaseException:
            # If the put was cancelled or errored before a token reached
            # the queue, neither this event nor any later UPDATED that
            # piggybacked on the same dict entry will ever be popped.
            # Roll back so the next UPDATED for this id can re-enter
            # the queue.
            self.latest_by_key.pop(event.id, None)
            raise

    async def enqueue(self, event: Event):
        coro = self.try_enqueue_nowait(event)
        if coro is not None:
            await coro

    async def _put_with_backpressure(self, event: Event):
        try:
            if self._closed:
                return
            if self.queue.full():
                logger.warning(
                    "Subscriber queue full, applying backpressure: "
                    "source=%s topic=%s event_type=%s id=%s queue_size=%s",
                    self.source,
                    self.topic,
                    event.type.name,
                    event.id,
                    self.queue.qsize(),
                )
                self._bump(EventCountKind.BACKPRESSURED, event.type)
            await self.queue.put(event)
            self._bump(EventCountKind.ENQUEUED, event.type)
        finally:
            self._pending_puts = max(0, self._pending_puts - 1)

    async def receive(self) -> Any:
        event = await self.queue.get()
        if event.type == EventType.UPDATED and event.id is not None:
            return self.latest_by_key.pop(event.id, event)

        return event

    def close(self) -> None:
        """Mark closed and release every event still tied to this subscriber.

        Two distinct holders to clear:
          1. Events already enqueued — events sitting in ``queue``.
          2. Events still waiting to enqueue — events held by ``put``
             callers parked on ``Queue._putters`` because the queue was
             full when they arrived.

        ``get_nowait`` covers (1) and, as a side effect, wakes one parked
        putter per call. So it reaches at most ``maxsize`` of (2); under
        a long stall + high event rate the parked count can exceed that
        and the surplus stays stuck. The cancel pass cleans those up
        directly. Both passes are sync and O(N), so ``unsubscribe`` never
        blocks. Idempotent.
        """
        if self._closed:
            return
        self._closed = True
        self.latest_by_key.clear()
        # (1) Drop everything already in the queue.
        while True:
            try:
                self.queue.get_nowait()
            except asyncio.QueueEmpty:
                break
        # (2) Cancel parked putters drain didn't reach. ``_putters`` is
        # private but stable since 3.4; getattr keeps us safe if it moves.
        putters = getattr(self.queue, "_putters", None)
        if putters is not None:
            for putter in list(putters):
                if not putter.done():
                    putter.cancel()
            putters.clear()


async def _enrich_coordinator_object(session: Any, topic: str, obj: Any) -> None:
    """Populate lightweight summary counts on coordinator-rehydrated rows."""
    if topic == "cluster":
        from gpustack.server.cluster_load import populate_cluster_summary_counts

        await populate_cluster_summary_counts(session, obj)
    elif topic == "workerpool":
        from gpustack.server.cluster_load import populate_worker_pool_counts

        await populate_worker_pool_counts(session, obj)


def _extract_route_values(event: Event, field_name: str) -> Optional[Iterable[Any]]:
    """Extract routing key value(s) from ``event`` for ``field_name``.

    Returns ``None`` when the event cannot be scoped safely (e.g. missing field
    or unknown previous values on an update), signaling callers to broadcast to
    every subscriber indexed on ``field_name``.
    """
    if field_name == "assigned_worker_id":
        if event.changes_unknown:
            return None
        from gpustack.utils.model_instance_workers import (
            distributed_servers_worker_ids,
            model_instance_assigned_worker_ids,
        )

        ids = set(model_instance_assigned_worker_ids(event.data))
        changed = event.changed_fields
        if isinstance(changed, dict):
            if "worker_id" in changed:
                pair = changed["worker_id"]
                if isinstance(pair, (tuple, list)):
                    for raw in pair:
                        val = changed_scalar(raw)
                        if type(val) is int:
                            ids.add(val)
            if "distributed_servers" in changed:
                pair = changed["distributed_servers"]
                if isinstance(pair, (tuple, list)):
                    for raw in pair:
                        ids.update(distributed_servers_worker_ids(changed_scalar(raw)))
        return ids

    if isinstance(event.data, dict):
        val = event.data.get(field_name, _MISSING)
    else:
        val = getattr(event.data, field_name, _MISSING)
    if val is _MISSING:
        return None
    return (val,)


class EventBus:
    def __init__(self):
        """
        Initialize EventBus.

        Uses coordinator for distributed pub/sub when available,
        otherwise operates in local-only mode.
        """
        self.subscribers: Dict[str, List[Subscriber]] = {}
        # Routing indexes for O(1) dispatch to subscribers scoped by a single
        # exact-match field (e.g. cluster_id, worker_id, owner_principal_id).
        # ``self.subscribers`` still holds every live subscriber so metrics and
        # fallback broadcasts (such as ID-only tombstones) see the complete set.
        self._wildcard_subscribers: Dict[str, List[Subscriber]] = {}
        self._indexed_subscribers: Dict[str, Dict[str, Dict[Any, List[Subscriber]]]] = (
            {}
        )
        # Lightweight synchronous callbacks notified when cross-instance
        # coordinator events arrive for a topic (e.g. process-local cache
        # invalidation in HA). Kept outside ``self.subscribers`` so they do not
        # inflate subscriber metrics or enqueue backpressure.
        self._remote_listeners: Dict[str, List[Callable[[Event], None]]] = {}
        self._coordinator = None
        self._listen_task: Optional[asyncio.Task] = None
        self._subscribed_channels: set = set()
        self._coordinator_callbacks: Dict[str, Callable[[Event], Any]] = {}
        # Holds strong references to fire-and-forget tasks so the GC
        # doesn't reap them mid-execution (Python's create_task only
        # holds a weak reference to the task it returns).
        self._pending_tasks: Set[asyncio.Task] = set()
        # Event counts of unsubscribed subscribers, folded in on unsubscribe
        # and never decremented. ``BusMetricsCollector`` adds these to the
        # live subscribers' counts so ``bus_events_total`` stays monotonic
        # even for short-lived sources (notably source="streaming", one
        # subscriber per open watch stream): without this, a stream closing
        # would drop the summed series and Prometheus would read it as a
        # counter reset, mis-counting rate()/increase(). Keyed by
        # ``(topic, source, kind, event_type)`` — a bounded label space, so
        # this dict cannot grow without limit.
        self.retired_event_counts: Dict[Tuple[str, str, str, str], int] = {}
        # Topics already reported as missing from ``_ModelRegistry``, so that
        # warning fires once each rather than once per dropped event.
        self._unregistered_topics_warned: Set[str] = set()
        # Per-(topic, entity_id) FIFO queues ensuring cross-instance events for
        # the same entity are enriched and routed strictly in arrival order.
        self._coordinator_key_queues: Dict[Tuple[str, Any], Deque[Event]] = {}
        self._fetch_semaphore: Optional[asyncio.Semaphore] = None
        self._fetch_semaphore_loop: Optional[asyncio.AbstractEventLoop] = None
        self._fetch_semaphore_limit: Optional[int] = None

    def _get_fetch_semaphore(self) -> asyncio.Semaphore:
        limit = max(1, int(EVENT_BUS_COORDINATOR_FETCH_CONCURRENCY))
        loop = asyncio.get_running_loop()
        if (
            self._fetch_semaphore is None
            or self._fetch_semaphore_loop is not loop
            or self._fetch_semaphore_limit != limit
        ):
            self._fetch_semaphore = asyncio.Semaphore(limit)
            self._fetch_semaphore_loop = loop
            self._fetch_semaphore_limit = limit
        return self._fetch_semaphore

    def _spawn(self, coro) -> asyncio.Task:
        """``asyncio.create_task`` plus retain-and-discard bookkeeping."""
        task = asyncio.create_task(coro)
        self._pending_tasks.add(task)
        task.add_done_callback(self._pending_tasks.discard)
        return task

    def set_coordinator(self, coordinator):
        """Set the coordinator for distributed pub/sub."""
        self._coordinator = coordinator

    async def start(self):
        """Start the EventBus listener."""
        if self._coordinator:
            # Register ourselves as a subscriber to coordinator
            for topic in set(self.subscribers) | set(self._remote_listeners):
                self._subscribe_to_coordinator(topic)
            logger.info("EventBus started with coordinator")

    async def stop(self):
        """Stop the EventBus."""
        if self._listen_task:
            self._listen_task.cancel()
            try:
                await self._listen_task
            except asyncio.CancelledError:
                pass
        logger.info("EventBus stopped")

    def subscribe(
        self,
        topic: str,
        source: Optional[str] = None,
        event_types: Optional[Iterable[EventType]] = None,
        event_filter: Optional[Callable[[Event], bool]] = None,
        route_key: Optional[Tuple[str, Any]] = None,
    ) -> Subscriber:
        """Subscribe to a topic.

        ``source`` is a free-form label used in queue-full log lines so
        operators can identify which consumer is backpressuring. ``event_types``
        is an optional whitelist applied before enqueue — events not matching
        are dropped without occupying a queue slot. ``event_filter`` further
        narrows matching live events using their payload. ``route_key`` is an
        optional ``(field_name, expected_value)`` tuple that indexes this
        subscriber for O(1) topic dispatch instead of linear fan-out.
        """
        subscriber = Subscriber(
            topic=topic,
            source=source,
            event_types=event_types,
            event_filter=event_filter,
            route_key=route_key,
        )
        first_subscriber = topic not in self.subscribers
        self._register_subscriber(topic, subscriber)
        if first_subscriber and self._coordinator:
            self._subscribe_to_coordinator(topic)
        return subscriber

    def _register_subscriber(self, topic: str, subscriber: Subscriber) -> None:
        self.subscribers.setdefault(topic, []).append(subscriber)
        if subscriber.route_key is not None:
            field_name, field_value = subscriber.route_key
            by_field = self._indexed_subscribers.setdefault(topic, {})
            by_value = by_field.setdefault(field_name, {})
            by_value.setdefault(field_value, []).append(subscriber)
        else:
            self._wildcard_subscribers.setdefault(topic, []).append(subscriber)

    def has_distributed_coordinator(self) -> bool:
        """Return whether a distributed cross-instance coordinator is active."""
        return self._coordinator is not None and self._coordinator.is_distributed

    def has_subscribers(self, topic: str) -> bool:
        """Return whether ``topic`` currently has any local subscribers."""
        return bool(self.subscribers.get(topic))

    def attach_topic(self, topic: str, subscriber: Subscriber) -> None:
        """Attach an existing subscriber to an additional topic.

        When a coordinator is active (local or distributed), subscribes the
        auxiliary topic on demand for the first local subscriber so publishes
        routed through the coordinator reach local subscribers while replicas
        with no active watchers incur no cross-instance traffic.
        """
        first_subscriber = topic not in self.subscribers
        self._register_subscriber(topic, subscriber)
        if first_subscriber and self._coordinator:
            self._subscribe_to_coordinator(topic)

    def add_remote_event_listener(
        self, topic: str, callback: Callable[[Event], None]
    ) -> None:
        """Register a lightweight callback for cross-instance coordinator events
        on ``topic`` without creating a queued subscriber."""
        listeners = self._remote_listeners.setdefault(topic, [])
        if callback not in listeners:
            listeners.append(callback)
        if self._coordinator and topic not in self._subscribed_channels:
            self._subscribe_to_coordinator(topic)

    def remove_remote_event_listener(
        self, topic: str, callback: Callable[[Event], None]
    ) -> None:
        """Unregister a previously registered remote event listener."""
        listeners = self._remote_listeners.get(topic)
        if not listeners:
            return
        try:
            listeners.remove(callback)
        except ValueError:
            return
        if not listeners:
            del self._remote_listeners[topic]
            if not self.subscribers.get(topic):
                self._unsubscribe_from_coordinator(topic)

    def _notify_remote_listeners(self, topic: str, event: Event) -> None:
        listeners = self._remote_listeners.get(topic)
        if not listeners:
            return
        for callback in list(listeners):
            try:
                callback(event)
            except Exception as e:
                logger.warning(
                    "Remote event listener failed for topic %s: %s", topic, e
                )

    def detach_topic(self, topic: str, subscriber: Subscriber) -> None:
        """Detach a subscriber from an auxiliary topic without closing it."""
        subs = self.subscribers.get(topic)
        if subs is not None:
            try:
                subs.remove(subscriber)
            except ValueError:
                return
            if not subs:
                del self.subscribers[topic]
                if not self._remote_listeners.get(topic):
                    self._unsubscribe_from_coordinator(topic)
            self._remove_from_routing_index(topic, subscriber)

    def publish_local(self, topic: str, event: Event) -> None:
        """Deliver an event strictly to local subscribers of ``topic``."""
        if not self.subscribers.get(topic):
            return
        self._route_event(event, topic)

    def _unsubscribe_from_coordinator(self, topic: str) -> None:
        callback = self._coordinator_callbacks.pop(topic, None)
        self._subscribed_channels.discard(topic)
        if callback is not None and self._coordinator is not None:
            try:
                self._coordinator.unsubscribe(topic, callback)
            except ValueError:
                pass

    def _subscribe_to_coordinator(self, topic: str) -> None:
        """Subscribe to coordinator for a topic."""
        if topic in self._subscribed_channels or (
            not self.subscribers.get(topic) and not self._remote_listeners.get(topic)
        ):
            return

        try:
            # Create a closure that captures the topic
            def on_event(event: Event):
                self._on_coordinator_event(event, topic)

            # Register callback with coordinator
            self._coordinator.subscribe(topic, on_event)
            self._coordinator_callbacks[topic] = on_event
            self._subscribed_channels.add(topic)
            if self.has_distributed_coordinator():
                # Register before replay can load its snapshot. A cached
                # snapshot from before registration may omit remote writes.
                self._evict_snapshot(topic)
            logger.debug(f"Subscribed to coordinator topic: {topic}")
        except Exception as e:
            logger.error(f"Failed to subscribe to coordinator topic {topic}: {e}")

    @staticmethod
    def _evict_snapshot(topic: str) -> None:
        model_class = get_model_for_topic(topic)
        if model_class is not None:
            evict_cached_all(model_class)

    def _on_coordinator_event(self, event: Event, topic: str):
        """Handle event received from coordinator.

        Coordinator implementations must invoke this callback from the main
        event loop (see Coordinator.subscribe); a coordinator whose driver
        fires events from a background thread is responsible for bridging
        to the main loop itself (e.g. via loop.call_soon_threadsafe).
        """
        if is_id_only(event.data):
            # A change another server committed. The cache invalidation it
            # sends as well is a message of its own and may come much later.
            self._evict_snapshot(topic)
        entity_id = resolve_event_id(event)
        try:
            if entity_id is not None:
                key = (topic, entity_id)
                existing_queue = self._coordinator_key_queues.get(key)
                if existing_queue is not None:
                    existing_queue.append(event)
                    return
                queue: Deque[Event] = deque([event])
                self._coordinator_key_queues[key] = queue
                self._spawn(self._drain_coordinator_key_queue(key, topic, queue))
            else:
                self._spawn(self._process_coordinator_event(event, topic))
        except RuntimeError:
            if entity_id is not None:
                self._coordinator_key_queues.pop((topic, entity_id), None)
            logger.warning(
                f"No running event loop for coordinator event on topic {topic}, skipping"
            )

    async def _drain_coordinator_key_queue(
        self, key: Tuple[str, Any], topic: str, queue: Deque[Event]
    ) -> None:
        try:
            while queue:
                next_event = queue[0]
                try:
                    await self._process_coordinator_event(next_event, topic)
                except BaseException:
                    logger.warning(
                        f"Draining coordinator queue for {key} aborted; dropping "
                        f"{len(queue)} pending events"
                    )
                    raise
                finally:
                    queue.popleft()
        finally:
            if self._coordinator_key_queues.get(key) is queue:
                self._coordinator_key_queues.pop(key, None)

    def _remember_local_row(self, event: Event, topic: str):
        """Cache a locally-published row so a later cross-instance DELETE for
        it can still be enriched.

        Without this the change detector only ever learns about rows from
        *other* instances, so a row created here is never in our own cache --
        and when another instance deletes it, the DELETE arrives with nothing
        but an id and there is no longer a row to re-read. Create on A, delete
        on B, and A gets a payload it cannot act on. That is the common path,
        not an edge case, so warm the cache from writes we serve ourselves.

        It does not remove the id-only shape (a restart, a dropped event or an
        LRU eviction all still produce it) -- consumers must keep handling it.
        It just stops the most frequent cause.

        Side effect worth knowing about: ``changed_fields`` on a later
        cross-instance event is now diffed against the last state this
        instance saw rather than against the startup snapshot, so the handlers
        gated on it (``"state"``, ``"labels"``, ``"deleted_at"``) see fewer
        missed transitions.

        Both gates below exist because this cache is only ever *read* from the
        id-only branch of :meth:`_process_coordinator_event`. Writing entries
        no reader can reach is not free: it pins up to ``maxsize`` detached
        rows per topic, and on an append-only table with monotonic ids the
        LRU never hits at all, so it is pure churn.
        """
        # No cross-instance path, so no id-only payload will ever arrive to
        # be enriched. Single-node is the default deployment; do not make it
        # pay for a distributed-mode optimisation.
        if self._coordinator is None or not self._coordinator.is_distributed:
            return
        if topic in (WORKER_STATUS_TOPIC, MODEL_RECONCILE_TOPIC):
            return
        # Unregistered topics return before the lookup in every mode.
        if get_model_for_topic(topic) is None:
            return
        if event.id is None or isinstance(event.data, dict) or event.data is None:
            return
        detector = get_change_detector(topic)
        if event.type == EventType.DELETED:
            detector.remove(event.id)
        else:
            detector.put(event.id, event.data)

    async def _process_stateless_coordinator_event(self, event: Event, topic: str):
        """Hydrate a cross-instance event without diffing against a topic-local
        ChangeDetector so synthetic wakeups and status telemetry never carry
        stale ``changed_fields`` and skip DB fetches when unwatched."""
        from gpustack.server.db import async_session

        if not self.subscribers.get(topic):
            return
        model_class = get_model_for_topic(topic)
        if model_class is None:
            return
        try:
            async with self._get_fetch_semaphore():
                async with async_session() as session:
                    obj = await model_class.one_by_id(session, event.id)
                    if obj is None:
                        return
            self._route_event(
                Event(
                    type=event.type,
                    data=obj,
                    changed_fields={},
                    id=event.id,
                ),
                topic,
            )
        except Exception as e:
            logger.error(
                f"Failed to enrich coordinator event for {topic}: {e}. "
                f"Skipping event to avoid sending incomplete data."
            )

    async def _process_coordinator_event(self, event: Event, topic: str):
        """
        Process event from coordinator.

        For cross-instance events (only ID received), this method:
        1. Fetches full data from database
        2. Detects changes using local cache
        3. Reconstructs the event with complete data and changed_fields
        """
        # Delay import to avoid circular imports
        from gpustack.server.db import async_session

        # Check if this is a cross-instance event (only has ID)
        if not is_id_only(event.data):
            # Local event or cache event, route directly
            logger.trace(
                f"Routing non-ID-only event for topic {topic}: data type={type(event.data).__name__}, keys={list(event.data.keys()) if isinstance(event.data, dict) else 'N/A'}, id={event.id}"
            )
            self._remember_local_row(event, topic)
            self._route_event(event, topic)
            return

        # Skip events with no ID - we can't fetch from database
        if event.id is None:
            logger.warning(
                f"Skipping event for topic {topic}: no ID present, cannot fetch data."
            )
            return

        if topic in (WORKER_STATUS_TOPIC, MODEL_RECONCILE_TOPIC):
            await self._process_stateless_coordinator_event(event, topic)
            return

        if not self.subscribers.get(topic) and self._remote_listeners.get(topic):
            # Standby replicas with no watch subscribers on this topic still
            # invalidate process-local caches without incurring a DB fetch.
            self._notify_remote_listeners(topic, event)
            return

        try:
            model_class = get_model_for_topic(topic)
            if model_class is None:
                # Unregistered topic: every cross-instance event on it is
                # dropped here, so its subscribers only ever see writes this
                # instance served. That is a silent, total loss of one topic's
                # distributed delivery, and the registry is a hand-maintained
                # allowlist -- the way this goes wrong is a topic gaining a
                # subscriber without gaining an entry, which debug-level hides.
                # Once per topic, not per event: the affected topics include
                # high-frequency ones, and the second line says nothing new.
                if topic not in self._unregistered_topics_warned:
                    self._unregistered_topics_warned.add(topic)
                    logger.warning(
                        f"Dropping cross-instance events for topic {topic}: not "
                        f"registered in _ModelRegistry, so they cannot be "
                        f"enriched. Subscribers on this topic will not see "
                        f"writes served by other instances. Further drops on "
                        f"this topic are not logged."
                    )
                return

            # Use ChangeDetector to detect changes and manage cache
            detector = get_change_detector(topic)

            if event.type == EventType.DELETED:
                old_obj = detector.get(event.id)
                # For DELETED events, object is already gone from DB;
                # use cached old_obj as the data for the event without
                # checking out a database session (note: omitted large fields
                # such as Worker.status read as None on cached tombstones).
                if old_obj is not None:
                    enriched_event = Event(
                        type=event.type,
                        data=old_obj,
                        changed_fields={},
                        id=event.id,
                    )
                    logger.trace(
                        f"Enriched DELETED event for topic {topic}: id={event.id}, "
                        f"using cached {type(old_obj).__name__}"
                    )
                    self._notify_remote_listeners(topic, enriched_event)
                    self._route_event(enriched_event, topic)
                else:
                    logger.trace(
                        f"Routing ID-only DELETED event for topic {topic}: id={event.id}, "
                        f"no cached object available"
                    )
                    self._notify_remote_listeners(topic, event)
                    self._route_event(event, topic)
                detector.remove(event.id)
                return

            async with self._get_fetch_semaphore():
                async with async_session() as session:
                    # Fetch full object from database
                    obj = await model_class.one_by_id(session, event.id)

                    if obj is None:
                        # Object not in DB (race condition or already deleted), skip
                        logger.debug(
                            f"Skipping event for topic {topic}: object {event.id} not found in database."
                        )
                        self._notify_remote_listeners(topic, event)
                        return

                    await _enrich_coordinator_object(session, topic, obj)

            old_obj = detector.get(event.id)

            # Detect changes for non-DELETE events
            changed_fields = detector.detect_changes(old_obj, obj)

            # Update cache with new object
            detector.put(event.id, obj)

            # Reconstruct event with full data and detected changes
            enriched_event = Event(
                type=event.type,
                data=obj,
                changed_fields=changed_fields,
                id=event.id,
                changes_unknown=event.type == EventType.UPDATED and old_obj is None,
            )
            logger.trace(
                f"Enriched event for topic {topic}: id={event.id}, "
                f"model={type(obj).__name__}, changed_fields={list(changed_fields.keys())}"
            )

            self._notify_remote_listeners(topic, enriched_event)
            self._route_event(enriched_event, topic)

        except Exception as e:
            logger.error(
                f"Failed to enrich coordinator event for {topic}: {e}. "
                f"Skipping event to avoid sending incomplete data."
            )
            self._notify_remote_listeners(topic, event)
            # Skip the event rather than sending incomplete data
            return

    def _deliver_to(self, subscribers: Iterable[Subscriber], event: Event) -> None:
        filter_cache: Dict[Any, bool] = {}
        for subscriber in subscribers:
            filter_fn = subscriber.event_filter
            filter_passed: Optional[bool] = None
            if filter_fn is not None and getattr(filter_fn, "_cacheable", False):
                filter_passed = filter_cache.get(filter_fn)
                if filter_passed is None:
                    filter_passed = bool(filter_fn(event))
                    filter_cache[filter_fn] = filter_passed
            coro = subscriber.try_enqueue_nowait(event, filter_passed=filter_passed)
            if coro is not None:
                self._spawn(coro)

    def _route_event(self, event: Event, topic: str):
        """Route event to subscribers of the specific topic.

        Enqueues synchronously when a subscriber's queue has room and only
        spawns a task on backpressure so a slow consumer cannot head-of-line
        block its peers without paying per-subscriber Task overhead on the
        common path. Indexed subscribers receive O(1) lookup by their
        ``route_key``; tombstones without payload attributes fall back to full
        topic broadcast so deletions are never dropped.
        """
        all_subs = self.subscribers.get(topic)
        if not all_subs:
            return
        indexed = self._indexed_subscribers.get(topic)
        if not indexed or event.data is None or is_id_only(event.data):
            self._deliver_to(all_subs, event)
            return

        wildcards = self._wildcard_subscribers.get(topic)
        if wildcards:
            self._deliver_to(wildcards, event)

        for field_name, by_value in indexed.items():
            values = _extract_route_values(event, field_name)
            if values is None:
                # Partial payload or unknown previous values: broadcast to every
                # subscriber indexed on this field so they can filter locally.
                for bucket in by_value.values():
                    self._deliver_to(bucket, event)
                continue
            for val in values:
                try:
                    matched = by_value.get(val)
                except TypeError:
                    matched = None
                    logger.warning(
                        "Unhashable route key value for topic=%s field=%s; "
                        "skipping indexed dispatch",
                        topic,
                        field_name,
                    )
                if matched:
                    self._deliver_to(matched, event)

    def _remove_from_routing_index(self, topic: str, subscriber: Subscriber) -> None:
        if subscriber.route_key is None:
            wildcards = self._wildcard_subscribers.get(topic)
            if wildcards is not None:
                try:
                    wildcards.remove(subscriber)
                except ValueError:
                    pass
                if not wildcards:
                    self._wildcard_subscribers.pop(topic, None)
            return

        field_name, field_value = subscriber.route_key
        by_field = self._indexed_subscribers.get(topic)
        if by_field is None:
            return
        by_value = by_field.get(field_name)
        if by_value is None:
            return
        bucket = by_value.get(field_value)
        if bucket is not None:
            try:
                bucket.remove(subscriber)
            except ValueError:
                pass
            if not bucket:
                by_value.pop(field_value, None)
        if not by_value:
            by_field.pop(field_name, None)
        if not by_field:
            self._indexed_subscribers.pop(topic, None)

    def unsubscribe(self, topic: str, subscriber: Subscriber):
        """Unsubscribe from a topic.

        Closing the subscriber here (rather than relying on GC) drains its
        queue so any in-flight enqueue tasks blocked on ``queue.put`` can
        unwind. Without this, ``_pending_tasks`` would retain those tasks —
        and through them the subscriber + its 1024 queued events — forever.
        """
        removed = False
        if topic in self.subscribers:
            try:
                self.subscribers[topic].remove(subscriber)
                removed = True
            except ValueError:
                # Defensive: tolerate double-unsubscribe.
                pass
            if not self.subscribers[topic]:
                del self.subscribers[topic]
        if removed:
            self._remove_from_routing_index(topic, subscriber)
        # Fold this subscriber's counts into the bus-level accumulator so
        # bus_events_total keeps the departed subscriber's contribution
        # instead of dropping it. Only on the first (successful) removal, so
        # a double-unsubscribe can't double-count. list() copies in case an
        # in-flight enqueue is still bumping the dict.
        if removed:
            source = subscriber.source or ""
            for (kind, event_type_name), count in list(subscriber.event_counts.items()):
                key = (topic, source, kind.value, event_type_name)
                self.retired_event_counts[key] = (
                    self.retired_event_counts.get(key, 0) + count
                )
        subscriber.close()

    async def publish(self, topic: str, event: Event):
        """Publish an event to a topic.

        With a coordinator, distribution flows through it so every instance
        sees the event on the same path. On failure or in standalone mode,
        fall back to ``_route_event`` for local fan-out — non-full subscribers
        enqueue synchronously, and full queues spawn a per-event task so
        backpressure on one consumer does not head-of-line block its peers.
        """
        if self._coordinator:
            try:
                await self._coordinator.publish(topic, event)
                return
            except Exception as e:
                logger.error(
                    f"Failed to publish event to coordinator, "
                    f"falling back to local delivery: {e}"
                )

        self._route_event(event, topic)


event_bus = EventBus()


def set_coordinator(coordinator):
    """Set the coordinator for the global event bus."""
    event_bus.set_coordinator(coordinator)
