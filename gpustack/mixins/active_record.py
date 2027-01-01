import asyncio
from contextlib import nullcontext
from contextvars import ContextVar
from copy import deepcopy
from datetime import datetime, timezone
from enum import Enum
import importlib
from inspect import isawaitable
import logging
import math
import time
import types
import weakref
from uuid import UUID
from typing import (
    AbstractSet,
    Any,
    AsyncGenerator,
    Awaitable,
    Callable,
    Iterable,
    List,
    Optional,
    Union,
    Tuple,
    get_args,
    get_origin,
)

import anyio
from pydantic import BaseModel
from sqlalchemy import func, event as sa_event, inspect
from sqlmodel import SQLModel, and_, asc, col, desc, or_, select, text, exists
from sqlmodel.ext.asyncio.session import AsyncSession
from sqlalchemy.exc import IntegrityError, InvalidRequestError, OperationalError
from sqlalchemy.orm import Session, SessionTransaction
from sqlalchemy.orm.attributes import get_history, set_committed_value
from sqlalchemy.orm.exc import FlushError
from sqlalchemy.orm.state import InstanceState
from gpustack.schemas.common import PaginatedList, Pagination
from gpustack.mixins.immutable import ImmutableFieldsMixin
from gpustack.server.coordinator.base import encode_watch_event
from gpustack.server.bus import (
    Event,
    EventType,
    _extract_route_values,
    event_bus,
    is_id_only,
)
from gpustack.server.cache import (
    class_key,
    delete_cache_by_key,
    invalidate_cache_by_key_sync,
    locked_cached,
)
from gpustack.server.db import async_session

logger = logging.getLogger(__name__)

_IMMUTABLE_EVENT_TYPES = (
    type(None),
    int,
    float,
    str,
    bool,
    bytes,
    datetime,
    Enum,
    UUID,
)


def _copy_field_value(value: Any, memo: dict) -> Any:
    """Fast deep copy for ORM field values, avoiding copy.deepcopy on scalars
    and Pydantic models."""
    if isinstance(value, _IMMUTABLE_EVENT_TYPES):
        return value
    if isinstance(value, BaseModel):
        obj_id = id(value)
        cached = memo.get(obj_id)
        if cached is not None:
            return cached
        copied = value.model_copy(deep=True)
        memo[obj_id] = copied
        return copied
    if type(value) is dict:
        return {k: _copy_field_value(v, memo) for k, v in value.items()}
    if type(value) is list:
        return [_copy_field_value(v, memo) for v in value]
    if type(value) is tuple:
        return tuple(_copy_field_value(v, memo) for v in value)
    return deepcopy(value, memo)


def _copy_changed_fields(
    changed_fields: Optional[dict], memo: Optional[dict] = None
) -> dict:
    if not changed_fields:
        return {}
    memo = {} if memo is None else memo
    return {k: _copy_field_value(v, memo) for k, v in changed_fields.items()}


def _copy_event_data(data: Any, memo: Optional[dict] = None) -> Any:
    """Copy loaded ORM data without lazy loads or copying collection adapters."""
    memo = {} if memo is None else memo
    if isinstance(data, list):
        return [_copy_event_data(item, memo) for item in data]
    state = inspect(data, raiseerr=False)
    if not isinstance(state, InstanceState):
        return _copy_field_value(data, memo)
    if id(data) in memo:
        return memo[id(data)]
    model_fields = data.__class__.model_fields
    values = {
        key: _copy_field_value(value, memo)
        for key, value in state.dict.items()
        if key in model_fields
    }
    copied = data.__class__(**values)
    memo[id(data)] = copied
    private = getattr(data, "__pydantic_private__", None)
    if private:
        target_private = getattr(copied, "__pydantic_private__", None)
        if target_private is None:
            target_private = {}
            object.__setattr__(copied, "__pydantic_private__", target_private)
        for key, value in private.items():
            target_private[key] = _copy_field_value(value, memo)
    for relationship in state.mapper.relationships:
        if relationship.key not in state.dict:
            continue
        value = state.dict[relationship.key]
        copied_value = (
            [_copy_event_data(item, memo) for item in value]
            if relationship.uselist
            else _copy_event_data(value, memo)
        )
        set_committed_value(copied, relationship.key, copied_value)
    return copied


class CommitEvent:
    name: str
    event: Event

    def __init__(self, name: str, type: EventType, data: Any):
        self.name = name
        self.data = data
        self.event = Event(type=type, data=data)
        self.needs_snapshot = True
        self.needs_commit_snapshot = False

    def snapshot(self) -> None:
        """Keep a payload usable after rollback expires the source object."""
        memo: dict = {}
        payload = _copy_event_data(self.data, memo)
        state = inspect(self.data, raiseerr=False)
        for key in state.expired_attributes if isinstance(state, InstanceState) else ():
            if key in self.event.data.__dict__:
                payload.__dict__[key] = _copy_event_data(
                    self.event.data.__dict__[key], memo
                )
        self.event = Event(
            type=self.event.type,
            data=payload,
            changed_fields=_copy_changed_fields(self.event.changed_fields, memo),
            id=self.event.id,
        )
        self.needs_snapshot = False
        self.needs_commit_snapshot = False


@sa_event.listens_for(Session, "after_transaction_create")
def checkpoint_pending_events(
    session: Session, transaction: SessionTransaction
) -> None:
    if transaction.nested:
        events = session.info.get("pending_events", [])
        for event in events:
            if event.needs_snapshot or event.needs_commit_snapshot:
                event.snapshot()
        session.info.setdefault("pending_event_savepoints", {})[transaction] = [
            (
                event,
                Event(
                    type=event.event.type,
                    data=event.event.data,
                    changed_fields=_copy_changed_fields(event.event.changed_fields),
                    id=event.event.id,
                ),
            )
            for event in events
        ]


@sa_event.listens_for(Session, "after_transaction_end")
def discard_uncommitted_events(
    session: Session, transaction: SessionTransaction
) -> None:
    for obj, key, had_value, old_value in session.info.pop("_preserved_updated_at", ()):
        if had_value:
            set_committed_value(obj, key, old_value)
        else:
            obj.__dict__.pop(key, None)
    if transaction.parent is None:
        session.info.pop("pending_events", None)
        session.info.pop("pending_event_savepoints", None)
    elif transaction.nested:
        checkpoints = session.info.get("pending_event_savepoints", {})
        checkpoint = checkpoints.pop(transaction, None)
        # Successful SAVEPOINT commits remove their checkpoint in after_commit.
        # Rollback and close restore both the queue and outer event metadata.
        if checkpoint is not None:
            session.info["pending_events"] = [event for event, _ in checkpoint]
            for event, snapshot in checkpoint:
                event.event = snapshot
                event.needs_snapshot = False
                event.needs_commit_snapshot = False
        if not checkpoints:
            session.info.pop("pending_event_savepoints", None)


@sa_event.listens_for(Session, "after_flush_postexec")
def snapshot_pending_events(session: Session, flush_context) -> None:
    for obj, key, had_value, old_value in session.info.pop("_preserved_updated_at", ()):
        if had_value:
            set_committed_value(obj, key, old_value)
    for event in session.info.get("pending_events", []):
        if event.needs_snapshot:
            event.snapshot()


def _has_loaded_relationships(obj: Any) -> bool:
    """True when ``obj`` has any ORM relationship already populated in memory."""
    state = inspect(obj, raiseerr=False)
    if not isinstance(state, InstanceState):
        return False
    return any(rel.key in state.dict for rel in state.mapper.relationships)


def _preserve_updated_at_for_dirty(
    session: Session, dirty_objs: List[Any]
) -> set[Tuple[int, str]]:
    """Keep the database ``updated_at`` via SQL self-assignment for status-only writes.

    Using the table column expression (``updated_at = <table>.updated_at``) both
    suppresses the Python-side ``onupdate`` hook and prevents an unlocked reader
    with a stale in-memory timestamp from reverting a newer committed value.
    """
    preserved: List[Tuple[Any, str, bool, Any]] = []
    for obj in dirty_objs:
        should_preserve = getattr(obj, "_should_preserve_updated_at", None)
        if should_preserve is None:
            continue
        state = inspect(obj, raiseerr=False)
        if not isinstance(state, InstanceState):
            continue
        updated_at_key = getattr(obj, "__updated_at_name__", "updated_at")
        table = getattr(obj, "__table__", None)
        if table is None or updated_at_key not in table.c:
            continue
        if state.attrs[updated_at_key].history.has_changes():
            continue
        if should_preserve(state):
            had_value = updated_at_key in state.dict
            old_value = state.dict.get(updated_at_key)
            setattr(obj, updated_at_key, table.c[updated_at_key])
            preserved.append((obj, updated_at_key, had_value, old_value))
    if preserved:
        session.info["_preserved_updated_at"] = preserved
    return {(id(obj), key) for obj, key, _, _ in preserved}


@sa_event.listens_for(Session, "before_flush")
def find_history(session: Session, flush_context, instances):
    dirty_objs = [obj for obj in session.dirty if instances is None or obj in instances]
    preserved_keys = _preserve_updated_at_for_dirty(session, dirty_objs)
    events: List[CommitEvent] = session.info.get("pending_events", [])
    if len(events) == 0:
        return
    dirty_obj_ids = {id(obj) for obj in dirty_objs}
    changed_ids = dirty_obj_ids | {id(obj) for obj in (*session.new, *session.deleted)}
    for event in events:
        obj_id = id(event.data)
        if obj_id in changed_ids:
            event.needs_snapshot = True
        elif changed_ids and _has_loaded_relationships(event.data):
            # Defer re-snapshotting loaded related rows until commit (or a
            # SAVEPOINT checkpoint) so N sequential flushes stay O(N).
            event.needs_commit_snapshot = True
        if obj_id not in dirty_obj_ids:
            continue
        obj = event.data
        relationship_keys = {rel.key for rel in obj.__mapper__.relationships}
        state = inspect(obj)
        # Include loaded relationships alongside committed_state because
        # in-place collection mutations (e.g. list.append) do not record the
        # relationship key in committed_state.
        keys_to_check = set(state.committed_state.keys()) | (
            relationship_keys & state.dict.keys()
        )
        for key in keys_to_check:
            if (obj_id, key) in preserved_keys:
                continue
            hist = get_history(obj, key)
            if hist.has_changes():
                if key in relationship_keys:
                    added_dump = [
                        rel_obj.__class__.model_validate(rel_obj.model_dump())
                        for rel_obj in hist.added
                        if rel_obj is not None
                    ]
                    deleted_dump = [
                        rel_obj.__class__.model_validate(rel_obj.model_dump())
                        for rel_obj in hist.deleted
                        if rel_obj is not None
                    ]
                    event.event.changed_fields[key] = (deleted_dump, added_dump)
                else:
                    event.event.changed_fields[key] = (hist.deleted, hist.added)


_POST_COMMIT_HOOKS: dict[str, List[Callable[[Event], None]]] = {}


def register_post_commit_hook(topic: str, hook: Callable[[Event], None]) -> None:
    """Register a synchronous callback invoked after outer transaction commit
    for events published on ``topic``.

    Fires only for ORM writes that record commit events (``create``, ``update``,
    ``batch_update``, ``delete``); raw SQL statements (e.g. ``flush_heartbeats``)
    bypass these hooks.
    """
    hooks = _POST_COMMIT_HOOKS.setdefault(topic, [])
    if hook not in hooks:
        hooks.append(hook)


# commit hook to send events after a database commit
@sa_event.listens_for(Session, "after_commit")
def send_post_commit_events(session: Session):
    nested = session.get_nested_transaction()
    if nested is not None:
        session.info.get("pending_event_savepoints", {}).pop(nested, None)
        return
    events: List[CommitEvent] = session.info.pop("pending_events", [])
    invalidated_classes = set()
    for event in events:
        model_cls = type(event.data) if event.data is not None else None
        if model_cls is not None and model_cls not in invalidated_classes:
            invalidated_classes.add(model_cls)
            _clear_replay_index_for_class(model_cls)
            invalidate_cache_by_key_sync(
                _key=class_key("cached_all")(None, model_cls),
                sync_coordinator=False,
            )
    for event in events:
        try:
            # Capture final loaded values if the row changed after its last
            # flush snapshot or if a later flush may have updated a loaded
            # related row. No SQL is issued.
            if event.needs_snapshot or event.needs_commit_snapshot:
                event.snapshot()
            bus_event = event.event
            for hook in _POST_COMMIT_HOOKS.get(event.name, ()):
                try:
                    hook(bus_event)
                except Exception as hook_err:
                    logger.exception(
                        f"Post-commit hook failed for {event.name}: {hook_err}"
                    )
            logger.trace(
                f"Sending event {event.name} of type {bus_event.type}, id {bus_event.id}"
            )
            asyncio.create_task(event_bus.publish(event.name, bus_event))
        except Exception as e:
            logger.exception(f"Failed to publish events: {e}")


# ``LIKE`` reads ``%`` and ``_`` in the pattern as wildcards, so an unescaped
# needle silently changed what a search meant: ``team_a`` matched ``teamXa`` and a
# lone ``%`` matched every row. The watch stream's ``_match_fuzzy_fields`` does a
# plain Python substring test and never had wildcards, so the two disagreed — a
# searched page listed a superset of the rows it then received updates for.
# Escaping converges the SQL onto the literal reading the stream already had.
_LIKE_ESCAPE = "\\"


# SQL LIMIT/OFFSET values are signed 64-bit integers across supported databases.
_MAX_SQL_BIGINT = (1 << 63) - 1


def _fuzzy_pattern(value: Any) -> str:
    """``value`` as a case-folded ``LIKE`` pattern matching it literally."""
    needle = str(value).lower()
    # The escape character first, or escaping the wildcards would re-escape it.
    for special in (_LIKE_ESCAPE, "%", "_"):
        needle = needle.replace(special, _LIKE_ESCAPE + special)
    return f"%{needle}%"


def fuzzy_like(column: Any, value: Any):
    """A ``LIKE`` predicate matching ``value`` literally in ``column``, case-folded.

    Public because a route that builds its own search condition needs the same
    reading of the needle as the generic one below: an escape rule that lives in
    two places is an escape rule that drifts.
    """
    return func.lower(column).like(_fuzzy_pattern(value), escape=_LIKE_ESCAPE)


def _fuzzy_conditions(cls, fuzzy_fields: Optional[dict]) -> List:
    """The OR-ed ``LIKE`` predicates for ``fuzzy_fields``, lowered on both sides.

    One definition, because both the item query and its COUNT need the
    identical predicate: written out separately they drift, and a COUNT that
    loses the ``lower()`` on each side disagrees with the page it counts.
    """
    return [
        fuzzy_like(getattr(cls, key), value)
        for key, value in (fuzzy_fields or {}).items()
    ]


_PUBLIC_CLASS_SENTINEL = object()
_PUBLIC_CLASS_CACHE: dict = {}
_PUBLIC_CHANGED_FIELDS_CACHE: dict[
    Tuple[type, type], Tuple[AbstractSet[str], AbstractSet[str]]
] = {}


def _unwrap_optional(annotation: Any) -> Any:
    """Strip NoneType from Optional/Union annotations for public-field comparison."""
    origin = get_origin(annotation)
    if origin in (Union, types.UnionType):
        non_none = tuple(arg for arg in get_args(annotation) if arg is not type(None))
        if len(non_none) == 1:
            return non_none[0]
        return non_none
    return annotation


def _contains_orm_or_model(value: Any) -> bool:
    """Return True if value contains a SQLAlchemy ORM or Pydantic model instance."""
    if isinstance(value, BaseModel) or hasattr(value, "_sa_instance_state"):
        return True
    if isinstance(value, (list, tuple, set, frozenset)):
        return any(_contains_orm_or_model(item) for item in value)
    if isinstance(value, dict):
        return any(_contains_orm_or_model(v) for v in value.values())
    return False


# Priority order for deriving a safe single-field EventBus routing index key
# from exact-match ``fields`` filters when deletions do not need to escape
# the filter scope.
_ROUTABLE_FIELD_PRIORITY = ("worker_id", "model_id", "cluster_id", "owner_principal_id")


# Single-entry replay index per (model_cls, field_name) keyed by identity of
# the list returned by ``cached_all()``. Turns O(W * N) reconnect replay into
# O(N) once per snapshot + O(1) lookup per reconnecting worker.
_REPLAY_INDEX_CACHE: dict[Tuple[type, str], Tuple[List[Any], dict[Any, List[Any]]]] = {}

# Shared initial replay Event wrappers per model_cls keyed by identity of the
# list returned by ``cached_all()`` so reconnecting watch streams reuse
# ``event._watch_frame_cache`` for cacheable transforms instead of re-encoding
# every item per subscriber.
_REPLAY_EVENTS_CACHE: dict[type, Tuple[List[Any], dict[int, Event]]] = {}


def _replay_events_for_snapshot(
    cls: type, initial_items: List[Any], items: Iterable[Any]
) -> List[Event]:
    cached = _REPLAY_EVENTS_CACHE.get(cls)
    if cached is not None and cached[0] is initial_items:
        events_by_item = cached[1]
    else:
        events_by_item = {
            id(item): Event(type=EventType.CREATED, data=item) for item in initial_items
        }
        _REPLAY_EVENTS_CACHE[cls] = (initial_items, events_by_item)
    return [
        events_by_item.get(id(item)) or Event(type=EventType.CREATED, data=item)
        for item in items
    ]


def _replay_items_for_route_key(
    cls: type, initial_items: List[Any], route_key: Tuple[str, Any]
) -> Iterable[Any]:
    field_name, field_value = route_key
    cache_key = (cls, field_name)
    cached = _REPLAY_INDEX_CACHE.get(cache_key)
    if cached is not None and cached[0] is initial_items:
        return cached[1].get(field_value, ())

    index: dict[Any, List[Any]] = {}
    for item in initial_items:
        values = _extract_route_values(
            Event(type=EventType.CREATED, data=item), field_name
        )
        if values is None:
            return initial_items
        for val in values:
            try:
                bucket = index.get(val)
            except TypeError:
                return initial_items
            if bucket is None:
                index[val] = [item]
            else:
                bucket.append(item)
    _REPLAY_INDEX_CACHE[cache_key] = (initial_items, index)
    return index.get(field_value, ())


def _clear_replay_index_for_class(cls: type) -> None:
    stale_keys = [key for key in _REPLAY_INDEX_CACHE if key[0] is cls]
    for key in stale_keys:
        _REPLAY_INDEX_CACHE.pop(key, None)
    _REPLAY_EVENTS_CACHE.pop(cls, None)


def _build_streaming_subscribe_kwargs(
    options: Optional[List],
    effective_route_key: Optional[Tuple[str, Any]],
    extra_topics: Optional[Iterable[str]],
    use_cache: bool,
    event_filter: Optional[Callable[[Event], bool]] = None,
) -> dict:
    subscribe_kwargs: dict = {"source": "streaming", "options": options}
    if effective_route_key is not None:
        subscribe_kwargs["route_key"] = effective_route_key
    if extra_topics:
        subscribe_kwargs["extra_topics"] = extra_topics
    if not use_cache:
        subscribe_kwargs["use_cache"] = False
    if event_filter is not None:
        subscribe_kwargs["event_filter"] = event_filter
    return subscribe_kwargs


def _select_route_key(
    fields: Optional[dict],
    send_delete_for_previously_delivered: bool,
    explicit_route_key: Optional[Tuple[str, Any]] = None,
) -> Optional[Tuple[str, Any]]:
    """Choose the most selective exact-match field for EventBus routing.

    Auto-derived ``fields`` routing is disabled when
    ``send_delete_for_previously_delivered`` is true so deletions after an
    ownership or scope change still reach subscribers tracking previously
    delivered IDs; an explicit caller-verified ``explicit_route_key`` for an
    immutable partition field is still honored.
    """
    if send_delete_for_previously_delivered:
        return explicit_route_key
    if fields:
        for key in _ROUTABLE_FIELD_PRIORITY:
            if key in fields and fields[key] is not None:
                return (key, fields[key])
    return explicit_route_key


_DEFAULT_HEARTBEAT_INTERVAL_SECONDS = 15.0
_HEARTBEAT_INTERVAL_SECONDS = _DEFAULT_HEARTBEAT_INTERVAL_SECONDS
# HTTP watch streams use a 25s heartbeat cadence (well within 30s proxy idle
# timeouts and the 45s client read timeout) to cut steady-state ASGI framing
# CPU across 10k-25k concurrent worker watch streams while internal controllers
# keep the 15s cadence.
_STREAM_HEARTBEAT_INTERVAL_SECONDS = 25.0
_HEARTBEAT_TICK_SECONDS = 1.0
# Shared read-only sentinel pushed to idle subscribers; consumers must not
# mutate this Event instance.
_HEARTBEAT_EVENT = Event(type=EventType.HEARTBEAT, data=None)
_HEARTBEAT_WHEELS: (
    "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, _HeartbeatWheel]"
) = weakref.WeakKeyDictionary()
# Set by ActiveRecordMixin.streaming() so subscribe() delegates activity resets
# to actual delivered frames rather than events that streaming() filters out.
_STREAM_ACTIVITY_HOOK: ContextVar[Optional[List[Callable[[], None]]]] = ContextVar(
    "_stream_activity_hook", default=None
)


class _HeartbeatWheel:
    """Deadline-based 1-second timer wheel that pushes shared HEARTBEAT events
    to idle EventBus subscribers without per-subscriber ``asyncio.wait_for``
    Task allocation or cancellation.

    Activity resets update only a subscriber's deadline timestamp in O(1); when
    the wheel reaches the subscriber's current slot and its deadline has moved
    out, the subscriber is lazily re-slotted into the exact future bucket.
    """

    def __init__(self, loop: asyncio.AbstractEventLoop):
        self._loop = loop
        self._interval_seconds = _HEARTBEAT_INTERVAL_SECONDS
        self._tick_seconds = _HEARTBEAT_TICK_SECONDS
        max_interval = max(
            self._interval_seconds,
            (
                _STREAM_HEARTBEAT_INTERVAL_SECONDS
                if _HEARTBEAT_INTERVAL_SECONDS == _DEFAULT_HEARTBEAT_INTERVAL_SECONDS
                else self._interval_seconds
            ),
        )
        self._num_buckets = max(
            2, int(math.ceil(max_interval / self._tick_seconds)) + 1
        )
        self._buckets: List[set] = [set() for _ in range(self._num_buckets)]
        self._bucket_of: dict = {}
        self._deadlines: dict = {}
        self._intervals: dict = {}
        self._heartbeat_pending: set = set()
        self._tick_index: int = 0
        self._task: Optional[asyncio.Task] = None

    def _slot_for_delay(self, delay_seconds: float) -> int:
        ticks = max(
            1, min(self._num_buckets, int(round(delay_seconds / self._tick_seconds)))
        )
        return (self._tick_index + ticks - 1) % self._num_buckets

    def _place(self, subscriber: Any, delay_seconds: float) -> None:
        target = self._slot_for_delay(delay_seconds)
        self._buckets[target].add(subscriber)
        self._bucket_of[subscriber] = target

    def register(
        self, subscriber: Any, interval_seconds: Optional[float] = None
    ) -> None:
        interval = (
            self._interval_seconds if interval_seconds is None else interval_seconds
        )
        now = time.monotonic()
        self._intervals[subscriber] = interval
        self._deadlines[subscriber] = now + interval
        self._place(subscriber, interval)
        if self._task is None or self._task.done():
            self._task = self._loop.create_task(self._run())

    def mark_activity(self, subscriber: Any) -> None:
        if subscriber in self._deadlines:
            interval = self._intervals.get(subscriber, self._interval_seconds)
            self._deadlines[subscriber] = time.monotonic() + interval

    def clear_heartbeat_pending(self, subscriber: Any) -> None:
        self._heartbeat_pending.discard(subscriber)

    def unregister(self, subscriber: Any) -> None:
        idx = self._bucket_of.pop(subscriber, None)
        if idx is not None:
            self._buckets[idx].discard(subscriber)
        self._deadlines.pop(subscriber, None)
        self._intervals.pop(subscriber, None)
        self._heartbeat_pending.discard(subscriber)
        if not self._deadlines and self._task is not None and not self._task.done():
            self._task.cancel()
            self._task = None

    async def _run(self) -> None:
        try:
            half_tick = self._tick_seconds * 0.5
            while self._deadlines:
                await asyncio.sleep(self._tick_seconds)
                due = self._buckets[self._tick_index]
                self._buckets[self._tick_index] = set()
                self._tick_index = (self._tick_index + 1) % self._num_buckets
                if not due:
                    continue
                now = time.monotonic()
                for subscriber in due:
                    deadline = self._deadlines.get(subscriber)
                    if deadline is None or getattr(subscriber, "_closed", False):
                        continue
                    interval = self._intervals.get(subscriber, self._interval_seconds)
                    remaining = deadline - now
                    if remaining > half_tick:
                        self._place(subscriber, remaining)
                        continue
                    if subscriber in self._heartbeat_pending:
                        self._deadlines[subscriber] = now + interval
                        self._place(subscriber, interval)
                        continue
                    try:
                        subscriber.queue.put_nowait(_HEARTBEAT_EVENT)
                        self._heartbeat_pending.add(subscriber)
                        self._deadlines[subscriber] = now + interval
                        self._place(subscriber, interval)
                    except asyncio.QueueFull:
                        # Queue is saturated with real events; recheck on the
                        # next tick without advancing the expired deadline.
                        self._place(subscriber, self._tick_seconds)
        except asyncio.CancelledError:
            return


async def _first_stream_event(
    events: AsyncGenerator[Event, None],
    mark_frame_delivered: List[Callable[[], None]],
) -> Tuple[bool, Optional[Event]]:
    """Pull the first event from ``subscribe()`` with ``_STREAM_ACTIVITY_HOOK``
    scoped strictly to ``__anext__()`` so it never spans a yield."""
    hook_token = _STREAM_ACTIVITY_HOOK.set(mark_frame_delivered)
    try:
        return True, await events.__anext__()
    except StopAsyncIteration:
        return False, None
    finally:
        _STREAM_ACTIVITY_HOOK.reset(hook_token)


def _get_heartbeat_wheel() -> _HeartbeatWheel:
    loop = asyncio.get_running_loop()
    wheel = _HEARTBEAT_WHEELS.get(loop)
    if wheel is None:
        wheel = _HeartbeatWheel(loop)
        _HEARTBEAT_WHEELS[loop] = wheel
    return wheel


class ActiveRecordMixin(ImmutableFieldsMixin):
    """ActiveRecordMixin provides a set of methods to interact with the database."""

    __config__ = None

    @property
    def primary_key(self):
        """Return the primary key of the object."""

        return self.__mapper__.primary_key_from_instance(self)

    @classmethod
    async def first(cls, session: AsyncSession):
        """Return the first object of the model."""

        statement = select(cls)
        result = await session.exec(statement)
        return result.first()

    @classmethod
    async def one_by_id(
        cls,
        session: AsyncSession,
        id: int,
        for_update: bool = False,
        options: Optional[List] = None,
        *,
        refresh: bool = False,
    ):
        """Return the object with the given id. Return None if not found.

        If `for_update` is True, the row will be locked until the end of the transaction.
        If `options` is provided, it will be passed to the query for eager loading relationships.
        If `refresh` is True, reload the row within the caller's transaction
        without autoflush. Pending changes to this model must be flushed first.
        In-place JSON changes must be tracked before flushing. Refresh bypasses
        ORM identity-map reuse, not transaction isolation, and does not commit,
        roll back or close the caller's session.
        """
        load_options = {"with_for_update": for_update}
        if not refresh or options is not None:
            load_options["options"] = options
        if refresh:
            cls._check_refreshable(session)
            load_options["populate_existing"] = True
        with session.no_autoflush if refresh else nullcontext():
            return await session.get(cls, id, **load_options)

    @classmethod
    def _check_refreshable(cls, session: AsyncSession) -> None:
        """Reject refreshing pending changes to this model before an explicit flush."""
        for objects in (session.new, session.dirty, session.deleted):
            for obj in objects:
                if isinstance(obj, cls) and (
                    obj in session.new
                    or obj in session.deleted
                    or session.is_modified(obj, include_collections=True)
                ):
                    raise InvalidRequestError(
                        f"Cannot refresh {cls.__name__} with unflushed changes; "
                        "flush or discard them first"
                    )

    @classmethod
    async def all_by_ids(
        cls,
        session: AsyncSession,
        ids: Iterable[int],
        *,
        for_update: bool = False,
        refresh: bool = False,
        options: Optional[List] = None,
    ) -> List[SQLModel]:
        """Read distinct primary keys in order; omit missing rows.

        An empty set performs no query or refresh. Explicit refresh uses the
        same pending-change and transaction ownership contract as one_by_id.

        Args:
            session: Existing caller-owned session.
            ids: Primary keys to read; absent rows are omitted.
            for_update: Hold row locks until the caller ends the transaction.
            refresh: Reload existing objects without autoflush. Defaults to False.
            options: Optional SQLAlchemy loader options (e.g. ``defer``).
        """
        identities = sorted(set(ids))
        if not identities:
            return []
        if refresh:
            cls._check_refreshable(session)
        statement = (
            select(cls)
            .where(cls.id.in_(identities))
            .order_by(*cls.__mapper__.primary_key)
        )
        if options:
            statement = statement.options(*options)
        if refresh:
            statement = statement.execution_options(
                populate_existing=True, autoflush=False
            )
        if for_update:
            statement = statement.with_for_update()
        with session.no_autoflush if refresh else nullcontext():
            return list((await session.exec(statement)).all())

    @classmethod
    async def first_by_field(cls, session: AsyncSession, field: str, value: Any):
        """Return the first object with the given field and value. Return None if not found."""

        return await cls.first_by_fields(session, {field: value})

    @classmethod
    async def one_by_field(
        cls,
        session: AsyncSession,
        field: str,
        value: Any,
        options: Optional[List] = None,
    ):
        """Return the object with the given field and value. Return None if not found."""

        return await cls.one_by_fields(session, {field: value}, options=options)

    @classmethod
    async def exist_by_field(
        cls,
        session: AsyncSession,
        field: str,
        value: Any,
        options: Optional[List] = None,
    ) -> bool:
        """Return True if the object with the given field and value exists."""

        return await cls.exist_by_fields(session, {field: value}, options=options)

    @classmethod
    async def first_by_fields(cls, session: AsyncSession, fields: dict):
        """
        Return the first object with the given fields and values.
        Return None if not found.
        """

        statement = select(cls)
        for key, value in fields.items():
            statement = statement.where(getattr(cls, key) == value)

        result = await session.exec(statement)
        return result.first()

    @classmethod
    async def one_by_fields(
        cls,
        session: AsyncSession,
        fields: dict,
        options: Optional[List] = None,
        *,
        for_update: bool = False,
    ):
        """Return the object with the given fields and values. Return None if not found.

        If `for_update` is True, the row is locked until the caller's
        transaction ends, so a read-modify-write against it is serialized
        across concurrent writers. Matching rows are locked in primary-key
        order. Dialects without row locks (SQLite) ignore the clause.
        """

        statement = select(cls)
        for key, value in fields.items():
            statement = statement.where(getattr(cls, key) == value)

        if options:
            statement = statement.options(*options)
        if for_update:
            statement = statement.order_by(
                *cls.__mapper__.primary_key
            ).with_for_update()

        result = await session.exec(statement)
        return result.first()

    @classmethod
    async def exist_by_fields(
        cls, session: AsyncSession, fields: dict, options: Optional[List] = None
    ) -> bool:
        """Return True if the object with the given fields and values exists."""

        statement = select(cls)
        for key, value in fields.items():
            statement = statement.where(getattr(cls, key) == value)

        if options:
            statement = statement.options(*options)

        exists_statement = select(exists(statement))
        result = await session.exec(exists_statement)
        return result.one_or_none() or False

    @classmethod
    async def all_by_field(
        cls,
        session: AsyncSession,
        field: str,
        value: Any,
        for_update: bool = False,
        *,
        refresh: bool = False,
    ):
        """
        Return all objects with the given field and value.
        Return an empty list if not found.

        Explicit refresh reloads rows in primary-key order without autoflush,
        using the same pending-change and transaction contract as one_by_id.
        Locked reads also take their rows in primary-key order, so concurrent
        lockers of overlapping rows cannot deadlock on the order alone.
        """
        if refresh:
            cls._check_refreshable(session)
        statement = select(cls).where(getattr(cls, field) == value)
        if refresh or for_update:
            statement = statement.order_by(*cls.__mapper__.primary_key)
        if refresh:
            statement = statement.execution_options(
                populate_existing=True, autoflush=False
            )
        if for_update:
            statement = statement.with_for_update()

        with session.no_autoflush if refresh else nullcontext():
            result = await session.exec(statement)
            return result.all()

    @classmethod
    async def all_by_fields(
        cls,
        session: AsyncSession,
        fields: Optional[dict] = None,
        fuzzy_fields: Optional[dict] = None,
        extra_conditions: Optional[List] = None,
        options: Optional[List] = None,
    ):
        """
        Return all objects with the given fields and values.
        Return an empty list if not found.
        """
        if fields is None:
            fields = {}
        statement = select(cls)
        for key, value in fields.items():
            statement = statement.where(getattr(cls, key) == value)

        fuzzy_conditions = _fuzzy_conditions(cls, fuzzy_fields)
        if fuzzy_conditions:
            statement = statement.where(or_(*fuzzy_conditions))

        if extra_conditions:
            statement = statement.where(and_(*extra_conditions))

        if options:
            statement = statement.options(*options)

        result = await session.exec(statement)
        return result.all()

    @classmethod
    async def paginated_by_query(
        cls,
        session: AsyncSession,
        fields: Optional[dict] = None,
        fuzzy_fields: Optional[dict] = None,
        extra_conditions: Optional[List] = None,
        page: int = 1,
        per_page: int = 100,
        order_by: Optional[List[Tuple[Union[str, Any], str]]] = None,
        options: Optional[List] = None,
    ) -> PaginatedList[SQLModel]:
        """
        Return a paginated and optionally sorted list of objects matching the given query criteria.

        Args:
            session (AsyncSession): The SQLAlchemy async session used to interact with the database.
            fields (Optional[dict]): Exact match filters as key-value pairs.
            fuzzy_fields (Optional[dict]): Fuzzy match filters using the SQL `LIKE` operator.
            extra_conditions (Optional[List]): Additional SQLAlchemy conditions to apply to the query.
            page (int): Page number for pagination, starting from 1. Default is 1.
            per_page (int): Number of items per page. Default is 100.
            order_by (Optional[List[Tuple[Union[str, Any], str]]]): List of tuples specifying the
                fields or expressions to sort by and their respective directions ('asc' or 'desc').
                If not provided, defaults to `created_at DESC`.

        Returns:
            PaginatedList[SQLModel]: A paginated list of matching objects with pagination metadata.
        """

        statement = select(cls)
        if fields:
            conditions = [
                col(getattr(cls, key)) == value for key, value in fields.items()
            ]
            statement = statement.where(and_(*conditions))

        # Built once and applied to the COUNT below as well, the way
        # ``extra_conditions`` already is. Rebuilding the predicate a second time
        # is what let the two drift: the count omitted the ``lower()`` on each
        # side, so on a database whose LIKE is case-sensitive a search differing
        # in case from the stored value returned rows ``total`` did not count —
        # a page rendering items its pagination said were not there.
        fuzzy_conditions = _fuzzy_conditions(cls, fuzzy_fields)
        if fuzzy_conditions:
            statement = statement.where(or_(*fuzzy_conditions))

        if extra_conditions:
            statement = statement.where(and_(*extra_conditions))

        if options:
            statement = statement.options(*options)

        if not order_by:
            order_by = [("created_at", "desc")]

        for field_expression, direction in order_by:
            if isinstance(field_expression, str):
                if '.' in str(field_expression):
                    # Nested fields for JSON columns
                    expr = cls._parse_nested_field_expression(session, field_expression)
                    statement = statement.order_by(
                        asc(expr) if direction.lower() == "asc" else desc(expr)
                    )
                else:
                    # Regular fields
                    column = col(getattr(cls, field_expression))
                    statement = statement.order_by(
                        asc(column) if direction.lower() == "asc" else desc(column)
                    )
            else:
                # Expression
                statement = statement.order_by(
                    asc(field_expression)
                    if direction.lower() == "asc"
                    else desc(field_expression)
                )

        count_statement = select(func.count(cls.id))
        if fields:
            conditions = [
                col(getattr(cls, key)) == value for key, value in fields.items()
            ]
            count_statement = count_statement.where(and_(*conditions))

        if fuzzy_conditions:
            count_statement = count_statement.where(or_(*fuzzy_conditions))

        if extra_conditions:
            count_statement = count_statement.where(and_(*extra_conditions))

        count = (await session.exec(count_statement)).one()

        # A page size below one means "no pagination", as for page < 1.
        sized = per_page is not None and per_page > 0
        paginated = page is not None and page > 0 and sized
        total_page = (count + per_page - 1) // per_page if sized else int(count > 0)

        # Skip the row query once OFFSET reaches the total row count so an
        # arbitrarily large page number never binds an out-of-range int64 OFFSET.
        if paginated and (page - 1) * per_page >= count:
            items = []
        else:
            if paginated:
                statement = statement.offset((page - 1) * per_page).limit(
                    min(per_page, _MAX_SQL_BIGINT)
                )
            items = (await session.exec(statement)).all()

        pagination = Pagination(
            page=page,
            perPage=per_page,
            total=count,
            totalPage=total_page,
        )

        return PaginatedList[cls](items=items, pagination=pagination)

    @classmethod
    def _parse_nested_field_expression(
        cls, session: AsyncSession, field_expression: Union[str, Any]
    ) -> Any:
        """
        Parse dot-separated nested field expressions and generate appropriate
        database expressions for sorting.

        Supports JSON field sorting with dot notation, e.g., "memory.utilization_rate".
        Supports casting using "::type" suffix, e.g., "status.memory.utilization_rate::numeric".
        Supported casting types include: numeric, boolean, text, date, datetime.
        Supports getting the length of JSON arrays using "[]" suffix.
        Compatible with both PostgreSQL and MySQL databases.

        Args:
            cls: SQLModel class
            session: Database session (used to detect database dialect)
            field_expression: Field or expression, e.g., "memory.utilization_rate"

        Returns:
            SQLAlchemy expression object suitable for use in ORDER BY clause

        Raises:
            AttributeError: If the base column doesn't exist in the model
        """
        if not isinstance(field_expression, str):
            # Already an expression
            return field_expression

        cast_type = None
        if "::" in field_expression:
            field_expression, cast_type = field_expression.rsplit("::", 1)
            ALLOWED_CASTS = {'numeric', 'boolean', 'text', 'date', 'datetime'}
            if cast_type and cast_type not in ALLOWED_CASTS:
                raise ValueError(f"Invalid cast type: {cast_type}")

        is_array_length = False
        if field_expression.endswith("[]"):
            is_array_length = True
            field_expression = field_expression[:-2]

        parts = field_expression.split('.')

        if len(parts) < 2:
            # Regular fields
            return getattr(cls, field_expression)

        # The first part is the column name in the database table
        column_name = parts[0]
        json_path_parts = parts[1:]

        dialect = None
        if session.bind and hasattr(session.bind, 'dialect'):
            dialect = session.bind.dialect.name

        if dialect == 'postgresql':
            if is_array_length:
                # Build PGSQL JSON path length expression like jsonb_array_length(status->'gpus')
                json_path_str = "->".join([f"'{part}'" for part in json_path_parts])
                json_expr = text(
                    f"COALESCE(jsonb_array_length(({column_name}->{json_path_str})::jsonb), 0)"
                )
            else:
                # Build PGSQL JSON path like
                # '(status #>> '{"memory","utilization_rate"}')::numeric'.
                # Keep the spaces around #>>: openGauss accepts '#' in
                # identifiers and would read 'status#' as a column name.
                json_path_str = ",".join([f'"{part}"' for part in json_path_parts])
                if not cast_type:
                    cast_type = "numeric"
                json_expr = text(
                    f"({column_name} #>> '{{{json_path_str}}}')::{cast_type}"
                )

        elif dialect == 'mysql':
            if is_array_length:
                # Build MySQL JSON path length expression like JSON_LENGTH(status, '$.gpus')
                json_path = '.'.join(json_path_parts)
                json_expr = text(
                    f"COALESCE(JSON_LENGTH({column_name}, '$.{json_path}'), 0)"
                )
            else:
                # Build MySQL JSON path like '$.utilization_rate' or '$.memory.utilization_rate'
                json_path = '.'.join(json_path_parts)
                json_expr = text(f"JSON_VALUE({column_name}, '$.{json_path}')")

        else:
            # Should not reach
            raise RuntimeError(f"Unsupported database dialect: {dialect}")

        return json_expr

    @classmethod
    def convert_without_saving(
        cls, source: Union[dict, SQLModel], update: Optional[dict] = None
    ) -> SQLModel:
        """
        Convert the source to the model without saving to the database.
        Return None if failed.
        """

        if isinstance(source, cls):
            obj = source
            if update:
                for k, v in update.items():
                    setattr(obj, k, v)
        elif isinstance(source, SQLModel):
            obj = cls.from_orm(source, update=update)
        elif isinstance(source, dict):
            obj = cls.parse_obj(source, update=update)
        return obj

    async def _refresh_related_objects(self, session: AsyncSession):
        """Refresh all related objects of the given object."""

        for rel in self.__mapper__.relationships:
            if rel.direction.name != "MANYTOONE":
                continue
            if not hasattr(self, rel.key):
                continue
            rel_obj = getattr(self, rel.key, None)
            if rel_obj is None:
                continue
            elif isinstance(rel_obj, list) and len(rel_obj) == 0:
                continue
            elif isinstance(rel_obj, InstanceState):
                continue
            await session.refresh(rel_obj)

    def _get_flush_targets(self, session: AsyncSession) -> List[SQLModel]:
        # always needs to flush self
        rtn = [self]
        state: InstanceState = inspect(self)
        dirty_objs = [obj for obj in session.dirty]
        state_dict = state.dict
        for rel in self.__mapper__.relationships:
            if rel.direction.name != "MANYTOMANY":
                continue
            if rel.key not in state_dict:
                continue
            hist = get_history(self, rel.key)
            if not hist.has_changes():
                continue
            for obj in getattr(self, rel.key, ()) or ():
                if obj in dirty_objs:
                    rtn.append(obj)
            for obj in hist.deleted:
                if obj in dirty_objs:
                    rtn.append(obj)
        return rtn

    @classmethod
    async def create(
        cls,
        session: AsyncSession,
        source: Union[dict, SQLModel],
        update: Optional[dict] = None,
        auto_commit: bool = True,
    ) -> Optional[SQLModel]:
        """Create and save a new record for the model."""

        obj = cls.convert_without_saving(source, update)
        if obj is None:
            return None

        cls._publish_event_after_commit(session, EventType.CREATED, obj)
        await obj.save(session, auto_commit=auto_commit)
        return obj

    @classmethod
    async def create_or_update(
        cls,
        session: AsyncSession,
        source: Union[dict, SQLModel],
        update: Optional[dict] = None,
        auto_commit: bool = True,
    ) -> Optional[SQLModel]:
        """Create or update a record for the model."""

        obj = cls.convert_without_saving(source, update)
        if obj is None:
            return None
        pk = cls.__mapper__.primary_key_from_instance(obj)
        if pk[0] is not None:
            existing = await session.get(cls, pk)
            if existing is None:
                return None
            else:
                await existing.update(session, obj, auto_commit=auto_commit)
                return existing
        else:
            return await cls.create(session, obj, auto_commit=auto_commit)

    @classmethod
    async def count(cls, session: AsyncSession) -> int:
        """Return the number of records in the model."""
        statement = select(func.count()).select_from(cls)
        result = await session.exec(statement)
        return result.one()

    @classmethod
    async def count_by_field(cls, session: AsyncSession, field: str, value: Any) -> int:
        """Return the number of records matching the given field and value."""

        return await cls.count_by_fields(session, {field: value})

    @classmethod
    async def count_by_fields(
        cls,
        session: AsyncSession,
        fields: Optional[dict] = None,
        extra_conditions: Optional[List] = None,
    ) -> int:
        """
        Return the number of records matching the given fields and conditions.
        """
        if fields is None:
            fields = {}
        statement = select(func.count(cls.id))
        for key, value in fields.items():
            statement = statement.where(getattr(cls, key) == value)

        if extra_conditions:
            statement = statement.where(and_(*extra_conditions))

        result = await session.exec(statement)
        return result.one_or_none() or 0

    async def refresh(self, session: AsyncSession):
        """Refresh the object from the database."""

        await session.refresh(self)

    async def save(self, session: AsyncSession, auto_commit=True):
        """Save the object to the database. Raise exception if failed."""

        session.add(self)
        try:
            targets = self._get_flush_targets(session)
            await session.flush(targets)

            if auto_commit:
                await session.commit()
                await session.refresh(self)
            if session.is_active:
                await self._refresh_related_objects(session)
            # Invalidate cached_all cache on successful write
            await self.__class__._invalidate_cached_all()
        except (IntegrityError, OperationalError, FlushError) as e:
            await session.rollback()
            raise e
        except Exception as e:
            await session.rollback()
            raise e

    async def update(
        self,
        session: AsyncSession,
        source: Union[dict, SQLModel, None] = None,
        auto_commit=True,
    ):
        """Update the object with the source and save to the database."""

        if isinstance(source, SQLModel):
            source = {
                key: getattr(source, key, None) for key in source.model_fields_set
            }
        elif source is None:
            source = {}

        self._assert_immutable_update(source)
        for key, value in source.items():
            setattr(self, key, value)
        self._publish_event_after_commit(session, EventType.UPDATED, self)
        await self.save(session, auto_commit=auto_commit)

    @classmethod
    async def batch_update(
        cls,
        session: AsyncSession,
        updates: List[SQLModel],
        auto_commit: bool = True,
        publish_event_ids: Optional[AbstractSet[Any]] = None,
    ) -> int:
        """Batch update multiple records with different data.

        Args:
            session: The database session
            updates: A list of SQLModel objects with id field
            auto_commit: Whether to commit the transaction automatically
            publish_event_ids: Optional subset of IDs that should emit
                control-plane ``UPDATED`` events. ``None`` publishes for every
                updated row.

        Returns:
            The number of records successfully updated

        Example:
            updates = [
                Model(id=1, name="llama", state="ready"),
                Model(id=2, name="qwen", state="not_ready"),
            ]
            count = await Model.batch_update(session, updates)
        """
        if not updates:
            return 0

        try:
            for obj in updates:
                if publish_event_ids is None or obj.id in publish_event_ids:
                    cls._publish_event_after_commit(session, EventType.UPDATED, obj)
                session.add(obj)

            if auto_commit:
                await session.commit()

            # Evict cached_all locally on telemetry-only batches without
            # broadcasting cross-replica invalidation when no control-plane
            # events were emitted.
            if publish_event_ids is None or publish_event_ids:
                await cls._invalidate_cached_all()
            else:
                _clear_replay_index_for_class(cls)
                invalidate_cache_by_key_sync(
                    _key=class_key("cached_all")(None, cls),
                    sync_coordinator=False,
                )
            return len(updates)
        except Exception as e:
            await session.rollback()
            raise e

    async def delete(self, session: AsyncSession, soft=False, auto_commit=True):
        """Delete the object from the database."""
        self._publish_event_after_commit(session, EventType.DELETED, self)

        if soft or self._has_cascade_delete():
            if hasattr(self, "deleted_at"):
                # timestamp is stored without timezone in db
                self.deleted_at = datetime.now(timezone.utc).replace(tzinfo=None)
                await self.save(session, auto_commit=False)
            await self._handle_cascade_delete(session, soft=soft, auto_commit=False)
        if not soft:
            await session.delete(self)
        if not auto_commit:
            return
        await session.commit()
        # Invalidate cached_all cache after successful delete
        await self.__class__._invalidate_cached_all()

    async def _handle_cascade_delete(
        self, session: AsyncSession, soft=False, auto_commit=True
    ):
        """Handle cascading deletes for all defined relationships."""
        for rel in self.__mapper__.relationships:
            if rel.cascade.delete:
                # Load the related objects
                await session.refresh(self)
                related_objects = getattr(self, rel.key)

                # Delete each related object
                if isinstance(related_objects, list):
                    for related_object in related_objects:
                        await related_object.delete(
                            session, soft=soft, auto_commit=auto_commit
                        )
                elif related_objects:
                    await related_objects.delete(
                        session, soft=soft, auto_commit=auto_commit
                    )

    def _has_cascade_delete(self):
        """Check if the model has cascade delete relationships."""
        return any(rel.cascade.delete for rel in self.__mapper__.relationships)

    @classmethod
    async def all(cls, session: AsyncSession, options: Optional[List] = None):
        """Return all objects of the model."""
        statement = select(cls)
        if options:
            statement = statement.options(*options)
        result = await session.exec(statement)
        return result.all()

    @classmethod
    async def _do_cached_all_query(cls, options: Optional[List] = None):
        """Execute the cached_all query in a shielded context.

        This runs the entire database operation including session cleanup
        in a way that's protected from anyio cancellation.
        """
        session = async_session()
        try:
            results = await cls.all(session, options=options)
            for item in results:
                session.expunge(item)
            return results
        finally:
            await session.close()

    @classmethod
    @locked_cached(key=class_key("cached_all"))
    async def cached_all(cls, options: Optional[List] = None):
        """Return all objects with caching for subscribe() initial data loading."""
        logger.debug(f"Loading cached {cls.__name__} with options={options}")
        # Run the entire database operation in a shielded context to protect
        # from anyio cancellation. This prevents connection pool issues when
        # CancelledError interrupts database operations or session cleanup.
        with anyio.CancelScope(shield=True):
            return await cls._do_cached_all_query(options)

    @classmethod
    async def _invalidate_cached_all(cls):
        """Invalidate cached_all cache for this model class."""
        _clear_replay_index_for_class(cls)
        cache_key = class_key("cached_all")(None, cls)
        await delete_cache_by_key(_key=cache_key)

    @classmethod
    async def delete_all(cls, session: AsyncSession, soft=False):
        """Delete all objects of the model."""

        for obj in await cls.all(session):
            cls._publish_event_after_commit(session, EventType.DELETED, obj)
            await obj.delete(session, soft=soft, auto_commit=False)
        try:
            await session.commit()
            # Invalidate cached_all cache after successful delete_all
            await cls._invalidate_cached_all()
        except Exception as e:
            await session.rollback()
            logger.error(f"Failed to delete all objects of {cls.__name__}: {e}")
            raise

    @classmethod
    def _publish_event_after_commit(
        cls, session: AsyncSession, event_type: str, data: Any
    ):
        sync_session = session.sync_session
        if not sync_session.in_transaction():
            if not sync_session.autobegin:
                raise InvalidRequestError(
                    "Autobegin is disabled on this Session; "
                    "please call session.begin() to start a new transaction"
                )
            # Establish only the ORM transaction scope; no connection or SQL.
            sync_session.begin()
        session.info.setdefault("pending_events", []).append(
            CommitEvent(
                name=cls.__name__.lower(),
                type=event_type,
                data=data,
            )
        )

    @classmethod
    async def _load_replay_items(
        cls,
        options: Optional[List],
        route_key: Optional[Tuple[str, Any]],
        use_cache: bool,
    ) -> list:
        if use_cache:
            initial_items = await cls.cached_all(options=options)
            if route_key is not None:
                return _replay_items_for_route_key(cls, initial_items, route_key)
            return initial_items
        initial_items = await cls._do_cached_all_query(options=options)
        if route_key is not None:
            field_name, expected = route_key
            return [
                item
                for item in initial_items
                if getattr(item, field_name, None) == expected
            ]
        return initial_items

    @classmethod
    async def _load_replay_events(
        cls,
        options: Optional[List],
        route_key: Optional[Tuple[str, Any]],
        use_cache: bool,
    ) -> List[Event]:
        if use_cache:
            initial_items = await cls.cached_all(options=options)
            items = (
                _replay_items_for_route_key(cls, initial_items, route_key)
                if route_key is not None
                else initial_items
            )
            if options is None:
                return _replay_events_for_snapshot(cls, initial_items, items)
            return [Event(type=EventType.CREATED, data=item) for item in items]
        replay_items = await cls._load_replay_items(options, route_key, use_cache=False)
        return [Event(type=EventType.CREATED, data=item) for item in replay_items]

    @classmethod
    def publish_unchanged(cls, session: AsyncSession, obj: Any) -> None:
        """Tell the subscribers of a row as it is, once ``session`` commits.

        ``obj`` has to be locked by the transaction. Otherwise a writer could
        commit first and its event be followed by the older row.
        """
        cls._publish_event_after_commit(session, EventType.UPDATED, obj)

    @classmethod
    async def subscribe(
        cls,
        source: str,
        options: Optional[List] = None,
        event_types: Optional[Iterable[EventType]] = None,
        replay_existing: bool = True,
        event_filter: Optional[Callable[[Event], bool]] = None,
        route_key: Optional[Tuple[str, Any]] = None,
        extra_topics: Optional[Iterable[str]] = None,
        use_cache: bool = True,
    ) -> AsyncGenerator[Event, None]:
        """Subscribe to bus events for this model.

        ``source`` labels the consumer in queue-full logs. ``event_types``
        whitelists pre-enqueue, so filtered events don't take queue slots.
        ``event_filter`` can further narrow live events before enqueueing.
        ``replay_existing=False`` skips the initial CREATED snapshot for
        consumers that bootstrap themselves.
        """
        topic = cls.__name__.lower()
        subscribe_kwargs: dict = {
            "source": source,
            "event_types": event_types,
            "event_filter": event_filter,
        }
        if route_key is not None:
            subscribe_kwargs["route_key"] = route_key
        subscriber = event_bus.subscribe(topic, **subscribe_kwargs)
        attached_extra_topics = tuple(
            t for t in (extra_topics or ()) if t and t != topic
        )
        for extra_topic in attached_extra_topics:
            event_bus.attach_topic(extra_topic, subscriber)
        log_fn = logger.debug if source == "streaming" else logger.info
        log_fn(
            "subscribed, source=%s topic=%s subscriber=%s",
            source,
            topic,
            id(subscriber),
        )

        wheel: Optional[_HeartbeatWheel] = None
        try:
            if replay_existing:
                include_created = (
                    event_types is None or EventType.CREATED in event_types
                )
                if include_created:
                    for replay_event in await cls._load_replay_events(
                        options, route_key, use_cache
                    ):
                        yield replay_event

            if isinstance(getattr(subscriber, "queue", None), asyncio.Queue):
                wheel = _get_heartbeat_wheel()
                activity_hook = _STREAM_ACTIVITY_HOOK.get()
                external_activity_tracking = activity_hook is not None
                stream_interval = (
                    _STREAM_HEARTBEAT_INTERVAL_SECONDS
                    if (
                        external_activity_tracking
                        and _HEARTBEAT_INTERVAL_SECONDS
                        == _DEFAULT_HEARTBEAT_INTERVAL_SECONDS
                    )
                    else _HEARTBEAT_INTERVAL_SECONDS
                )
                wheel.register(subscriber, interval_seconds=stream_interval)
                if external_activity_tracking:
                    activity_hook.append(lambda: wheel.mark_activity(subscriber))
                while True:
                    event = await subscriber.receive()
                    if event.type == EventType.HEARTBEAT:
                        wheel.clear_heartbeat_pending(subscriber)
                    elif not external_activity_tracking:
                        wheel.mark_activity(subscriber)
                    yield event
            else:
                while True:
                    try:
                        async with asyncio.timeout(_HEARTBEAT_INTERVAL_SECONDS):
                            event = await subscriber.receive()
                        yield event
                    except TimeoutError:
                        yield _HEARTBEAT_EVENT
        finally:
            if wheel is not None:
                wheel.unregister(subscriber)
            for extra_topic in attached_extra_topics:
                event_bus.detach_topic(extra_topic, subscriber)
            event_bus.unsubscribe(cls.__name__.lower(), subscriber)

    @classmethod
    async def streaming(
        cls,
        fields: Optional[dict] = None,
        fuzzy_fields: Optional[dict] = None,
        filter_func: Optional[Callable[[Any], Union[bool, Awaitable[bool]]]] = None,
        options: Optional[List] = None,
        event_transform: Optional[Callable[[Event], Awaitable[None]]] = None,
        *,
        send_delete_for_previously_delivered: bool = False,
        send_delete_on_unmatch: bool = False,
        route_key: Optional[Tuple[str, Any]] = None,
        extra_topics: Optional[Iterable[str]] = None,
        use_cache: bool = True,
        event_filter: Optional[Callable[[Event], bool]] = None,
    ) -> AsyncGenerator[str, None]:
        """Stream events matching the given criteria as JSON strings.

        Args:
            fields: Exact match filters as key-value pairs
            fuzzy_fields: Fuzzy match filters
            filter_func: Optional sync or async predicate applied before projection
            options: SQLAlchemy options for eager loading relationships (e.g., selectinload)
            event_transform: Optional async hook called with the public Event
                right before serialization. May mutate ``event.data`` in
                place to inject fields derived from outside the raw
                subscribe payload — used e.g. by /v2/workers to inject
                allocated computed from current ModelInstance bindings so
                the watch stream matches the REST response.

                Security invariant for frame caching: when ``event_transform``
                carries ``_cacheable = True``, the serialized watch frame is
                cached on the shared ``Event`` keyed only by ``(cls,
                event_transform)`` with **no** caller or tenant context.
                Only mark pure, caller-independent transforms ``_cacheable`` —
                never a transform that redacts, trims, or branches on caller
                identity, role, or permissions.
            send_delete_for_previously_delivered: Track delivered IDs and send
                a removal when a later delete cannot match the filters.
            route_key: Optional ``(field_name, value)`` routing key for O(1)
                EventBus dispatch when events are scoped to a single immutable
                partition (e.g. ``cluster_id`` or ``owner_principal_id``).
        """
        delivered_ids = set() if send_delete_for_previously_delivered else None
        effective_route_key = _select_route_key(
            fields, send_delete_for_previously_delivered, route_key
        )
        events = cls.subscribe(
            **_build_streaming_subscribe_kwargs(
                options, effective_route_key, extra_topics, use_cache, event_filter
            )
        )

        # Share public projection and JSON encoding across concurrent
        # subscribers receiving the same Event instance when the transform is
        # absent or explicitly marked deterministic/cacheable.
        cacheable_transform = event_transform is None or getattr(
            event_transform, "_cacheable", False
        )
        cache_key = (cls, event_transform) if cacheable_transform else None

        mark_frame_delivered: List[Callable[[], None]] = []
        try:
            has_event, event = await _first_stream_event(events, mark_frame_delivered)
            while has_event:
                if event.type == EventType.HEARTBEAT:
                    yield "\n\n"
                elif event_filter is None or event_filter(event):
                    formatted, delivered_type, delivered_id = (
                        await cls._stream_one_event(
                            event,
                            fields,
                            fuzzy_fields,
                            filter_func,
                            delivered_ids,
                            event_transform,
                            cache_key,
                            send_delete_on_unmatch=send_delete_on_unmatch,
                        )
                    )
                    if formatted is not None:
                        if delivered_ids is not None:
                            if delivered_type == EventType.DELETED:
                                delivered_ids.discard(delivered_id)
                            elif delivered_id is not None:
                                delivered_ids.add(delivered_id)
                        if mark_frame_delivered:
                            mark_frame_delivered[0]()
                        yield formatted

                if not mark_frame_delivered:
                    has_event, event = await _first_stream_event(
                        events, mark_frame_delivered
                    )
                else:
                    try:
                        event = await events.__anext__()
                    except StopAsyncIteration:
                        break
        except asyncio.CancelledError:
            # Re-raise to ensure proper structured concurrency cancellation state
            raise
        except Exception as e:
            logger.error(f"Error in streaming {cls.__name__}: {e}")
        finally:
            await events.aclose()

    @classmethod
    async def _stream_one_event(
        cls,
        event: Event,
        fields: Optional[dict],
        fuzzy_fields: Optional[dict],
        filter_func: Optional[Callable[[Any], Union[bool, Awaitable[bool]]]],
        delivered_ids: Optional[AbstractSet[Any]],
        event_transform: Optional[Callable[[Event], Awaitable[None]]],
        cache_key: Optional[Tuple[Any, Any]],
        *,
        send_delete_on_unmatch: bool = False,
    ) -> Tuple[Optional[str], Optional[EventType], Optional[Any]]:
        """Filter, project, and encode one event for a watch stream."""
        previously_delivered = delivered_ids is not None and event.id in delivered_ids
        known_delete = previously_delivered and event.type == EventType.DELETED
        if known_delete and is_id_only(event.data):
            tombstone = Event(type=EventType.DELETED, data={"id": event.id})
            return await cls._transform_and_format(tombstone, event_transform)

        matched = cls._match_fields(event, fields) and cls._match_fuzzy_fields(
            event, fuzzy_fields
        )
        if matched and filter_func:
            matched = filter_func(event.data)
            if isawaitable(matched):
                matched = await matched

        if matched:
            if cache_key is not None:
                frame_cache = getattr(event, "_watch_frame_cache", None)
                if frame_cache is not None and cache_key in frame_cache:
                    return frame_cache[cache_key]

            public_data = cls._convert_to_public_class(event.data)
            public_event = Event(
                type=event.type,
                data=public_data,
                changed_fields=cls._sanitize_public_changed_fields(
                    event.changed_fields, public_data
                ),
                id=event.id,
            )
            formatted, ok = await cls._apply_transform_and_format(
                public_event, event_transform
            )
            result = (formatted, public_event.type, public_event.id)
            if cache_key is not None and ok:
                frame_cache = getattr(event, "_watch_frame_cache", None)
                if frame_cache is None:
                    frame_cache = {}
                    event._watch_frame_cache = frame_cache
                frame_cache[cache_key] = result
            return result

        if known_delete or (
            send_delete_on_unmatch
            and previously_delivered
            and event.type == EventType.UPDATED
        ):
            tombstone = Event(type=EventType.DELETED, data={"id": event.id})
            return await cls._transform_and_format(tombstone, event_transform)

        return None, None, None

    @classmethod
    async def _transform_and_format(
        cls,
        public_event: Event,
        event_transform: Optional[Callable[[Event], Awaitable[None]]],
    ) -> Tuple[Optional[str], EventType, Optional[Any]]:
        formatted, _ = await cls._apply_transform_and_format(
            public_event, event_transform
        )
        return formatted, public_event.type, public_event.id

    @classmethod
    async def _apply_transform_and_format(
        cls,
        public_event: Event,
        event_transform: Optional[Callable[[Event], Awaitable[None]]],
    ) -> Tuple[Optional[str], bool]:
        ok = True
        if event_transform is not None:
            try:
                await event_transform(public_event)
            except Exception as e:
                ok = False
                logger.error(
                    f"event_transform failed for {cls.__name__} "
                    f"event {public_event.id}: {e}"
                )
        return cls._format_event(public_event), ok

    @classmethod
    def _match_fields(cls, event: Any, fields: Optional[dict]) -> bool:
        """Match fields using AND condition.

        ``deleted_at: None`` is exempt on a DELETED event. Callers pass it to
        mean "stream the live rows", but :meth:`delete` stamps ``deleted_at``
        before the after-commit hook publishes, so matching it here dropped the
        one event that says the row is gone — leaving it rendered on every open
        page until a reload. :meth:`_format_event` already assumes the opposite,
        keeping id-only payloads for DELETED alone so "clients can still remove
        by ID from their cache".

        The exemption is per-key, not per-event: every other filter still
        applies, so a stream scoped to one cluster (or one name) never learns
        about another's deletions. And only ``None`` is exempt — a concrete
        timestamp would mean "this retirement", not "live rows".
        """
        for key, value in (fields or {}).items():
            if (
                key == "deleted_at"
                and value is None
                and event.type == EventType.DELETED
            ):
                continue
            if getattr(event.data, key, None) != value:
                return False
        return True

    @classmethod
    def _match_fuzzy_fields(cls, event: Any, fuzzy_fields: Optional[dict]) -> bool:
        """Match fuzzy fields using OR condition.

        A key whose attribute is None is skipped rather than stringified: SQL is
        the reference here, and ``NULL LIKE '%x%'`` is NULL, never true. Reading
        it as ``str(None)`` made every row with a NULL column match the term
        "none", so a search for it returned nothing from the read while the
        stream kept delivering those rows — they appeared in an empty list one by
        one as they changed. An id-only payload resolves every key to None the
        same way.
        """
        for key, value in (fuzzy_fields or {}).items():
            attr_value = getattr(event.data, key, None)
            if attr_value is None:
                continue
            if str(value).lower() in str(attr_value).lower():
                return True
        return not fuzzy_fields

    @classmethod
    def _get_public_class(cls) -> Optional[type]:
        """Return the cached ``<Model>Public`` class if one exists."""
        public_class = _PUBLIC_CLASS_CACHE.get(cls, _PUBLIC_CLASS_SENTINEL)
        if public_class is _PUBLIC_CLASS_SENTINEL:
            class_module = importlib.import_module(cls.__module__)
            public_class = getattr(class_module, f"{cls.__name__}Public", None)
            _PUBLIC_CLASS_CACHE[cls] = public_class
        return public_class

    @classmethod
    def _convert_to_public_class(cls, data: Any) -> Any:
        """Convert the instance to the corresponding Public class if it exists."""
        # If data is a dict (e.g., ID-only event), return as-is
        if isinstance(data, dict):
            return data
        public_class = cls._get_public_class()
        return public_class.model_validate(data) if public_class else data

    @classmethod
    def _changed_field_sanitization_rules(
        cls, public_cls: type
    ) -> Tuple[AbstractSet[str], AbstractSet[str]]:
        """Return ``(redacted_fields, relationship_keys)`` for public SSE ``changed_fields``.

        Any ORM field omitted from the Public projection, marked ``exclude=True``
        on the Public model, or retyped into a masked/projected representation
        (e.g. ``CloudCredential.secret``, ``ModelProvider.api_tokens``,
        ``Cluster.worker_config``, ``Cluster.k8s_options``) is stripped so raw
        ORM change history cannot bypass public serialization. SQLAlchemy
        relationship keys are also tracked so raw related ORM objects are
        stripped while plain-dict projected summaries are preserved.
        """
        cache_key = (cls, public_cls)
        cached = _PUBLIC_CHANGED_FIELDS_CACHE.get(cache_key)
        if cached is not None:
            return cached
        orm_fields = getattr(cls, "model_fields", {})
        pub_fields = getattr(public_cls, "model_fields", {})
        redacted = frozenset(
            name
            for name, orm_field in orm_fields.items()
            if name not in pub_fields
            or bool(pub_fields[name].exclude)
            or _unwrap_optional(orm_field.annotation)
            != _unwrap_optional(pub_fields[name].annotation)
        )
        mapper = getattr(cls, "__mapper__", None)
        relationship_keys = (
            frozenset(mapper.relationships.keys())
            if mapper is not None
            else frozenset()
        )
        rules = (redacted, relationship_keys)
        _PUBLIC_CHANGED_FIELDS_CACHE[cache_key] = rules
        return rules

    @classmethod
    def _sanitize_public_changed_fields(
        cls,
        changed_fields: Optional[dict],
        public_data: Any,
    ) -> dict:
        if not changed_fields:
            return {}
        if isinstance(public_data, dict):
            if is_id_only(public_data):
                return {}
            public_cls = cls._get_public_class()
            if public_cls is None:
                return dict(changed_fields)
        elif isinstance(public_data, BaseModel):
            public_cls = type(public_data)
        else:
            return dict(changed_fields)

        redacted, relationship_keys = cls._changed_field_sanitization_rules(public_cls)
        if not redacted and not relationship_keys:
            return dict(changed_fields)
        return {
            key: value
            for key, value in changed_fields.items()
            if key not in redacted
            and (key not in relationship_keys or not _contains_orm_or_model(value))
        }

    @staticmethod
    def _format_event(event: Any) -> Optional[str]:
        """Format the event as a JSON string."""
        # Skip ID-only events for CREATED/UPDATED - they can't be properly validated by clients
        # But allow ID-only for DELETED - clients can still remove by ID from their cache
        if event.type != EventType.DELETED and is_id_only(event.data):
            return None
        return encode_watch_event(event)
