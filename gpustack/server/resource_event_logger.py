"""Subscribe to ``GPUInstance`` + ``GPUInstancePersistentVolume`` pub/sub and
translate row-level events into semantic ``resource_events`` rows.

This is the *source of truth* for downstream collectors:

* ``ResourceUsageCollector`` reads ``phase_to_metered`` /
  ``phase_left_metered`` pairs to compute instance-runtime rollups.
* ``StorageUsageCollector`` reads ``created`` / ``deleted`` pairs (PV is
  lifecycle-gated, no phase state machine).
* The resource-events UI reads everything for the audit trail.

Only **metering-relevant transitions** are recorded — an in-memory per-resource
state guard dedups the storm of status updates the reconciler emits while a
phase stays the same, so we don't append a ``phase_to_metered`` row on every
heartbeat. The guard is per-process, so on startup ``_warmup_instances`` /
``_warmup_volumes`` rehydrate it from ``resource_events`` (latest event per
resource): without that, a restart would re-emit a spurious
``phase_to_metered`` for an already-metered instance — a duplicate "Metering
Started" in the audit log AND a window-start reset that drops the pre-restart /
downtime tail from the rollup.

The bus never replays a deletion committed while nothing was subscribed, and
the collectors keep metering a resource until its ``deleted`` row exists. So
each subscription also closes, on startup, every lifecycle the event log holds
open for a row that no longer exists. A resource whose transition fails to be
written is handled again from its current row, without waiting for another
event that may never come. Once a subscription knows a resource's row is gone,
the events the bus still delivers for it predate the deletion and are skipped,
so they neither cancel a pending deletion nor reopen the resource.

Leader-only: one logger across the cluster, else each transition is written
twice. Events are written via ``ResourceEvent.create`` (NOT raw ``session.add``)
so the row publishes onto the event bus the collectors subscribe to.
"""

import asyncio
import logging
from contextlib import suppress
from dataclasses import replace
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Dict, Optional, Set, Tuple, Type

from gpustack.mixins import BaseModelMixin
from gpustack.schemas.gpu_instance_persistent_volumes import GPUInstancePersistentVolume
from gpustack.schemas.gpu_instances import GPUInstance
from gpustack.schemas.resource_events import (
    EVENT_TYPE_CREATED,
    EVENT_TYPE_DELETED,
    EVENT_TYPE_PHASE_LEFT_METERED,
    EVENT_TYPE_PHASE_TO_METERED,
    RESOURCE_TYPE_CPU_INSTANCE,
    RESOURCE_TYPE_GPU_INSTANCE,
    RESOURCE_TYPE_PERSISTENT_VOLUME,
    ResourceEvent,
)
from gpustack.server.bus import (
    Event,
    EventType,
    event_bus,
    event_field,
    is_id_only,
    resolve_event_id,
)
from gpustack.server.db import async_session
from gpustack.server.resource_metering_events import latest_lifecycle_events
from gpustack.server.services import ClusterService, PrincipalService
from gpustack.utils.resource_usage import (
    instance_resource_type,
    is_metered_phase,
    parse_accelerator_count,
)

logger = logging.getLogger(__name__)
_INSTANCE_RESOURCE_TYPES = (RESOURCE_TYPE_CPU_INSTANCE, RESOURCE_TYPE_GPU_INSTANCE)
_INSTANCE_LIFECYCLE_TYPES = (
    EVENT_TYPE_CREATED,
    EVENT_TYPE_PHASE_TO_METERED,
    EVENT_TYPE_PHASE_LEFT_METERED,
    EVENT_TYPE_DELETED,
)
_VOLUME_LIFECYCLE_TYPES = (EVENT_TYPE_CREATED, EVENT_TYPE_DELETED)


def _utc_now() -> datetime:
    """Naive UTC, matching ``TimestampsMixin._datetime_func`` convention."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _phase_of(instance: Any) -> Optional[str]:
    """Read ``status.phase`` defensively across ORM rows and dict payloads."""
    status = event_field(instance, "status")
    if status is None:
        return None
    return event_field(status, "phase")


def _instance_resource_type(instance: Any) -> str:
    """Derive ``gpu_instance`` vs ``cpu_instance`` from the requested
    accelerator count across ORM rows and dict payloads."""
    spec = event_field(instance, "spec")
    resources = event_field(spec, "resources")
    accelerator = event_field(resources, "accelerator")
    return instance_resource_type(parse_accelerator_count(accelerator))


async def _resolve_principals(
    session,
    consumer_principal_id: Optional[int],
    creator_id: Optional[int],
    cluster_id: Optional[int],
) -> tuple[Optional[int], Optional[str], Optional[str], Optional[str], Optional[str]]:
    """Resolve the three-principal snapshot for an event.

    ``consumer_principal_id`` (the resource's owning tenant = consumer) and
    ``cluster_id`` come from the live entity; the PROVIDER (``owner``) is the
    cluster's owner — clusters are shareable, so the tenant running on a shared
    cluster (consumer) differs from the cluster owner (provider). Without a
    cluster (e.g. PV) provider == consumer.

    Returns ``(owner_principal_id, owner_name, consumer_name, creator_name,
    cluster_name)``. Resolved once here (the only place that sees the live
    entities) so the names ride ``resource_events`` into ``metered_usage``
    without re-resolving. ids that no longer resolve (delete race) yield
    ``None`` — the id is still preserved for audit.

    Cluster and principal lookups go through the cached ``ClusterService`` /
    ``PrincipalService`` so a reconciler storm of events for the same tenant /
    cluster hits the in-memory cache instead of the DB. Names are slowly
    changing, so cache-TTL staleness here is acceptable.
    """
    cluster_name = None
    owner_principal_id = consumer_principal_id  # default: self-owned (no cluster)
    if cluster_id is not None:
        c = await ClusterService(session).get_by_id(cluster_id)
        if c is not None:
            cluster_name = c.name
            owner_principal_id = c.owner_principal_id

    principals = PrincipalService(session)
    # Per-call memo of the principal ROW so owner == consumer (self-owned)
    # resolves once even on a cold cache; the service cache then makes it cheap
    # across events. Caching the row (not just the name) lets the consumer kind
    # come from the same lookup — no extra round-trip.
    principal_cache: Dict[int, Any] = {}

    async def principal_of(pid: Optional[int]):
        if pid is None:
            return None
        if pid not in principal_cache:
            principal_cache[pid] = await principals.get_by_id(pid)
        return principal_cache[pid]

    async def name_of(pid: Optional[int]) -> Optional[str]:
        p = await principal_of(pid)
        return p.name if p else None

    owner_name = await name_of(owner_principal_id)
    consumer_name = await name_of(consumer_principal_id)
    creator_name = await name_of(creator_id)

    # Consumer principal kind (``org`` / ``user`` / ``group``) snapshot, so the
    # Organization breakdown can tag a personal (USER) consumer. Reuses the
    # cached principal row resolved for ``consumer_name`` above.
    consumer_principal = await principal_of(consumer_principal_id)
    consumer_kind: Optional[str] = None
    if consumer_principal is not None:
        kind = consumer_principal.kind
        consumer_kind = kind.value if hasattr(kind, "value") else kind

    return (
        owner_principal_id,
        owner_name,
        consumer_name,
        creator_name,
        cluster_name,
        consumer_kind,
    )


def _model_dump_safe(obj: Any) -> Any:
    """Serialize ``obj`` to JSON-safe types for ``spec_snapshot``."""
    if obj is None:
        return None
    if hasattr(obj, "model_dump"):
        try:
            return obj.model_dump(mode="json")
        except Exception:  # pragma: no cover - defensive
            return str(obj)
    return obj


class ResourceEventLogger:
    """Long-running task: bridges DB pub/sub → ``resource_events`` rows."""

    SOURCE = "resource_event_logger"
    # Seconds before the resources whose handling failed are handled again.
    # The delay doubles while some keep failing, up to ``MAX_RETRY_DELAY``.
    RETRY_DELAY = 1.0
    MAX_RETRY_DELAY = 60.0

    def __init__(self) -> None:
        # resource_id → last-known metered state (open window or not).
        self._instance_metered: Dict[int, bool] = {}
        # resource_id → last-known metadata, preserved so an id-only
        # cross-instance DELETE keeps resource_type, owner, creator, and cluster.
        self._instance_metadata: Dict[int, Dict[str, Any]] = {}
        self._volume_metadata: Dict[int, Dict[str, Any]] = {}
        # resource_ids we've already written a ``created`` row for this process.
        self._instance_created: Set[int] = set()
        self._volume_created: Set[int] = set()
        # resource_ids whose row a subscription knows is gone: the bus
        # delivered their deletion, or a read found the row missing. Rows are
        # hard-deleted and ids are not reused, so the events the bus still
        # delivers for them predate the deletion and are skipped (see
        # ``_handle_queued``). The ids stay here whether or not their closing
        # rows are written yet; a pending one also stays in its
        # subscription's ``failed`` set until a retry writes them.
        self._instance_gone: Set[int] = set()
        self._volume_gone: Set[int] = set()

    async def start_instances(self) -> None:
        """Record GPU / CPU instance transitions until cancelled.

        The instance and volume subscriptions run as separately supervised
        tasks, so one that fails is restarted on its own while the other one
        keeps running. Each warmup therefore rebuilds only its own
        subscription's guards.
        """
        await self._run(
            GPUInstance,
            self._warmup_instances,
            self._handle_instance,
            self._instance_gone,
        )

    async def start_volumes(self) -> None:
        """Record persistent volume lifecycle events until cancelled. Runs
        apart from ``start_instances``, for the reason given there."""
        await self._run(
            GPUInstancePersistentVolume,
            self._warmup_volumes,
            self._handle_volume,
            self._volume_gone,
        )

    async def _run(
        self,
        model: Type[BaseModelMixin],
        warmup: Callable[[], Awaitable[Set[int]]],
        handle: Callable[[Event], Awaitable[None]],
        gone: Set[int],
    ) -> None:
        """Record the events of one resource family until cancelled.

        The bus subscriber is registered before the event log and the live
        table are read, so every change committed after that is queued while
        they are read. A resource whose lifecycle the event log holds open but
        whose row is gone was deleted before that, while nothing recorded it:
        during a failed attempt's backoff, a leader failover or a restart.
        Its closing rows are written here, through the same path as an id-only
        delete, before the live rows are replayed and the queued events are
        handled.

        A resource whose handling fails, on startup or for a queued event, is
        handled again from its current row once ``RETRY_DELAY`` has passed
        (see ``_retry``), unless a later event for it is handled first. No
        event follows a deletion and none need follow a replayed row, so the
        retry does not wait for one, and one failing resource does not keep
        the subscription from handling the others.

        A deletion takes precedence over the events delivered after it. The
        bus re-reads a changed row in a task of its own, so an update read
        before a deletion can be delivered after it. Once the subscription
        receives a deletion, or finds a row gone, the resource's id joins
        ``gone`` and its later events are skipped, whether its closing rows
        were written or are still pending in ``failed``. A pending deletion is
        therefore written only by ``_retry``, through ``_close``.
        """
        topic = model.__name__.lower()
        subscriber = event_bus.subscribe(topic, source=self.SOURCE)
        failed: Set[int] = set()
        try:
            open_ids = await warmup()
            # Read the table itself: a ``cached_all`` snapshot can predate the
            # subscriber and still list a row deleted since.
            async with async_session() as session:
                rows = await model.all(session)
            for rid in sorted(open_ids - {row.id for row in rows}):
                await self._close(topic, handle, rid, gone, failed)
            for row in rows:
                replayed = Event(type=EventType.CREATED, data=row)
                await self._handle(topic, handle, replayed, failed)
            loop = asyncio.get_running_loop()
            delay, retry_at = self.RETRY_DELAY, None
            while True:
                if not failed:
                    delay, retry_at = self.RETRY_DELAY, None
                elif retry_at is None:
                    retry_at = loop.time() + delay
                event = None
                with suppress(TimeoutError):
                    async with asyncio.timeout_at(retry_at):
                        event = await subscriber.receive()
                if event is not None:
                    await self._handle_queued(topic, handle, event, gone, failed)
                if retry_at is not None and loop.time() >= retry_at:
                    await self._retry(model, topic, handle, gone, failed)
                    delay = min(delay * 2, self.MAX_RETRY_DELAY)
                    retry_at = None
        finally:
            event_bus.unsubscribe(topic, subscriber)

    async def _handle_queued(
        self,
        topic: str,
        handle: Callable[[Event], Awaitable[None]],
        event: Event,
        gone: Set[int],
        failed: Set[int],
    ) -> None:
        """Handle an event the bus delivered, unless the resource's row is
        known to be gone (see ``_run``).

        A deletion adds its id to ``gone`` before it is handled. An update read
        before the deletion but delivered after it is then skipped, instead of
        being handled in place of the deletion's retry, which would drop the
        pending deletion, or reopening the resource once its closing rows are
        written. A deletion delivered for an id already in ``gone``, such as
        one queued while ``_run`` found the row gone on startup, is skipped
        too: its closing rows are written or pending in ``failed``."""
        rid = resolve_event_id(event)
        if event.data is None or rid in gone:
            return
        if event.type == EventType.DELETED:
            gone.add(rid)
        elif rid in failed and event.type == EventType.UPDATED:
            # An update carries the resource's current row, so it is handled
            # like a retry, as CREATED: an instance whose ``created`` write
            # failed gets that row before its next phase row.
            event = replace(event, type=EventType.CREATED)
        await self._handle(topic, handle, event, failed)

    async def _retry(
        self,
        model: Type[BaseModelMixin],
        topic: str,
        handle: Callable[[Event], Awaitable[None]],
        gone: Set[int],
        failed: Set[int],
    ) -> None:
        """Handle each resource in ``failed`` again from its row, read now
        rather than taken from the event that failed: as CREATED while the row
        exists, which writes a missing ``created`` and the transition its phase
        calls for, and through ``_close`` once it is gone, as it is for every
        deletion the bus delivered. A failed read is logged and leaves every id
        in ``failed`` for the next retry."""
        try:
            async with async_session() as session:
                rows = {row.id: row for row in await model.all_by_ids(session, failed)}
        except Exception:
            logger.exception(
                "resource_event_logger: failed to read %s rows to retry", topic
            )
            return
        for rid in sorted(failed):
            row = rows.get(rid)
            if row is None:
                await self._close(topic, handle, rid, gone, failed)
            else:
                current = Event(type=EventType.CREATED, data=row)
                await self._handle(topic, handle, current, failed)

    async def _close(
        self,
        topic: str,
        handle: Callable[[Event], Awaitable[None]],
        rid: int,
        gone: Set[int],
        failed: Set[int],
    ) -> None:
        """Write the closing rows of a resource whose row is gone, through the
        id-only delete path. Its id joins ``gone`` first: the events the bus
        still delivers for it predate the deletion, so they are skipped whether
        or not the write succeeds. A failed write leaves the id in ``failed``
        for ``_retry``."""
        gone.add(rid)
        deleted = Event(type=EventType.DELETED, data={"id": rid})
        await self._handle(topic, handle, deleted, failed)

    @staticmethod
    async def _handle(
        topic: str,
        handle: Callable[[Event], Awaitable[None]],
        event: Event,
        failed: Set[int],
    ) -> None:
        """Run ``handle`` on ``event``. A failure, including a failed read of
        the event log, is logged and leaves the resource's guards unchanged;
        its id stays in ``failed`` until an event or a retry for it
        succeeds."""
        rid = resolve_event_id(event)
        try:
            await handle(event)
        except Exception:
            logger.exception(
                "resource_event_logger: failed to handle %s event type=%s id=%s",
                topic,
                event.type,
                event.id,
            )
            if rid is not None:
                failed.add(rid)
            return
        failed.discard(rid)

    async def _warmup_instances(self) -> Set[int]:
        """Seed ``_instance_metered`` / ``_instance_created`` /
        ``_instance_metadata`` from live and archived lifecycle events before
        the instance subscription replays the live rows.

        The dedup guards are per-process in-memory state. Without rehydrating
        them, a restart sees ``prev_metered=False`` for an instance that is in
        fact still metered, so the first post-restart status update re-emits a
        spurious ``phase_to_metered`` — a second "Metering Started" in the audit
        log with no intervening "Metering Stopped", AND it overwrites the
        collector's reconciled window start (line ``_handle_event``), dropping
        the pre-restart / downtime tail from the rollup. Seeding from the latest
        event per resource makes a restart a no-op: no duplicate event, the
        collector keeps the window it reconciled from the original
        ``phase_to_metered``.

        A failed read propagates, so supervision retries the subscription
        before it replays anything: empty guards would re-emit every transition
        the event log already holds, and would close no lifecycle. No
        transition can be written while the database is unreachable anyway.

        Returns:
            The ids of the instances whose lifecycle the event log holds open.
        """
        async with async_session() as session:
            # CPU and GPU events share instance IDs.
            events = await latest_lifecycle_events(
                session,
                _INSTANCE_RESOURCE_TYPES,
                _INSTANCE_LIFECYCLE_TYPES,
            )

        # Replaced rather than merged, so a restarted subscription, which
        # reuses this logger, starts from exactly what the event log holds.
        self._instance_metered.clear()
        self._instance_created.clear()
        self._instance_metadata.clear()
        for e in events:
            # A deleted resource is gone (ids aren't reused) — nothing to dedup.
            if e.resource_id is None or e.event_type == EVENT_TYPE_DELETED:
                continue
            rid = e.resource_id
            self._instance_created.add(rid)
            self._instance_metadata[rid] = {
                "resource_type": e.resource_type,
                "name": e.resource_name,
                "owner_principal_id": e.consumer_principal_id,
                "creator_id": e.creator_id,
                "cluster_id": e.cluster_id,
            }
            self._instance_metered[rid] = e.event_type == EVENT_TYPE_PHASE_TO_METERED
        return set(self._instance_metadata)

    async def _warmup_volumes(self) -> Set[int]:
        """Seed ``_volume_created`` / ``_volume_metadata`` from live and
        archived lifecycle events before the volume subscription replays the
        live rows, like ``_warmup_instances``. Volumes use a separate ID space
        and only open or close once.

        Returns:
            The ids of the volumes whose lifecycle the event log holds open.
        """
        async with async_session() as session:
            events = await latest_lifecycle_events(
                session,
                (RESOURCE_TYPE_PERSISTENT_VOLUME,),
                _VOLUME_LIFECYCLE_TYPES,
            )

        self._volume_created.clear()
        self._volume_metadata.clear()
        for e in events:
            if e.resource_id is None or e.event_type == EVENT_TYPE_DELETED:
                continue
            rid = e.resource_id
            self._volume_created.add(rid)
            self._volume_metadata[rid] = {
                "name": e.resource_name,
                "owner_principal_id": e.consumer_principal_id,
                "creator_id": e.creator_id,
            }
        return set(self._volume_metadata)

    async def _recover_instance_metadata(
        self, rid: int
    ) -> Optional[Tuple[Dict[str, Any], bool]]:
        """Look up the latest lifecycle row for an instance whose in-memory
        metadata is missing (e.g. rows a previous leader wrote after the
        startup warmup read the event log).

        Returns:
            The instance's metadata and whether its metering window is open, or
            ``None`` when the event log holds no open lifecycle for it. A failed
            lookup raises, so its deletion is retried instead of being skipped
            as one of an unseen instance.
        """
        async with async_session() as session:
            events = await latest_lifecycle_events(
                session,
                _INSTANCE_RESOURCE_TYPES,
                _INSTANCE_LIFECYCLE_TYPES,
                resource_id=rid,
            )
        if not events or events[0].event_type == EVENT_TYPE_DELETED:
            return None
        latest = events[0]
        return (
            {
                "resource_type": latest.resource_type,
                "name": latest.resource_name,
                "owner_principal_id": latest.consumer_principal_id,
                "creator_id": latest.creator_id,
                "cluster_id": latest.cluster_id,
            },
            latest.event_type == EVENT_TYPE_PHASE_TO_METERED,
        )

    async def _recover_volume_metadata(self, rid: int) -> Optional[Dict[str, Any]]:
        """Look up the latest lifecycle row for a persistent volume whose
        in-memory metadata is missing (e.g. rows a previous leader wrote after
        the startup warmup read the event log).

        Returns:
            The volume's metadata, or ``None`` when the event log holds no open
            lifecycle for it. A failed lookup raises, like
            ``_recover_instance_metadata``.
        """
        async with async_session() as session:
            events = await latest_lifecycle_events(
                session,
                (RESOURCE_TYPE_PERSISTENT_VOLUME,),
                _VOLUME_LIFECYCLE_TYPES,
                resource_id=rid,
            )
        if not events or events[0].event_type == EVENT_TYPE_DELETED:
            return None
        latest = events[0]
        return {
            "name": latest.resource_name,
            "owner_principal_id": latest.consumer_principal_id,
            "creator_id": latest.creator_id,
        }

    # ------------------------------------------------------------------
    # GPU / CPU instances — state-gated time-based (Pending/Ready/...)
    # ------------------------------------------------------------------

    async def _handle_instance(self, event) -> None:
        instance = event.data
        rid = resolve_event_id(event)
        if rid is None:
            return
        id_only = is_id_only(instance)
        if id_only:
            metadata = self._instance_metadata.get(rid)
            if metadata is None and event.type == EventType.DELETED:
                recovered = await self._recover_instance_metadata(rid)
                if recovered is not None:
                    metadata, was_metered = recovered
                    if was_metered:
                        self._instance_metered[rid] = True
            if metadata is None:
                logger.debug(
                    "resource_event_logger: skipping id-only %s for unseen instance %s",
                    event.type,
                    rid,
                )
                return
            resource_type = metadata["resource_type"]
            new_phase = None
        else:
            resource_type = _instance_resource_type(instance)
            new_phase = _phase_of(instance)
            metadata = {
                "resource_type": resource_type,
                "name": event_field(instance, "name"),
                "owner_principal_id": event_field(instance, "owner_principal_id"),
                "creator_id": event_field(instance, "creator_id"),
                "cluster_id": event_field(instance, "cluster_id"),
            }
            self._instance_metadata[rid] = metadata

        def emit(event_type: str, message: Optional[str] = None):
            return self._write_event(
                resource_type=resource_type,
                resource_id=rid,
                resource_name=metadata["name"],
                # The instance's owning tenant is the consumer; the
                # provider (owner) is derived from the cluster downstream.
                consumer_principal_id=metadata["owner_principal_id"],
                creator_id=metadata["creator_id"],
                cluster_id=metadata["cluster_id"],
                event_type=event_type,
                phase=new_phase,
                spec_snapshot=None if id_only else _model_dump_safe(instance),
                message=message,
            )

        if event.type == EventType.DELETED:
            if self._instance_metered.get(rid):
                await emit(EVENT_TYPE_PHASE_LEFT_METERED)
                # Set before the ``deleted`` write, so a retry of a deletion
                # whose ``deleted`` write failed does not close it twice.
                self._instance_metered[rid] = False
            await emit(EVENT_TYPE_DELETED, "instance deleted")
            self._instance_metered.pop(rid, None)
            self._instance_created.discard(rid)
            self._instance_metadata.pop(rid, None)
            return

        if id_only:
            return

        # CREATED / UPDATED — write ``created`` once, then only on metered flips.
        # A guard changes only once its row is written: a write that raises is
        # logged by ``_run``, which handles this instance again (see ``_retry``)
        # instead of the guard skipping the transition for good.
        if event.type == EventType.CREATED and rid not in self._instance_created:
            await emit(EVENT_TYPE_CREATED, "instance created")
            self._instance_created.add(rid)

        now_metered = is_metered_phase(new_phase)
        prev_metered = self._instance_metered.get(rid, False)
        if now_metered and not prev_metered:
            await emit(EVENT_TYPE_PHASE_TO_METERED)
            self._instance_metered[rid] = True
        elif not now_metered and prev_metered:
            await emit(EVENT_TYPE_PHASE_LEFT_METERED)
            self._instance_metered[rid] = False

    # ------------------------------------------------------------------
    # Persistent volumes — lifecycle-gated (created → ... → deleted)
    # ------------------------------------------------------------------

    async def _handle_volume(self, event) -> None:
        volume = event.data
        rid = resolve_event_id(event)
        if rid is None:
            return
        id_only = is_id_only(volume)
        if id_only:
            metadata = self._volume_metadata.get(rid)
            if metadata is None and event.type == EventType.DELETED:
                metadata = await self._recover_volume_metadata(rid)
            if metadata is None:
                logger.debug(
                    "resource_event_logger: skipping id-only %s for unseen volume %s",
                    event.type,
                    rid,
                )
                return
        else:
            metadata = {
                "name": event_field(volume, "name"),
                "owner_principal_id": event_field(volume, "owner_principal_id"),
                "creator_id": event_field(volume, "creator_id"),
            }
            self._volume_metadata[rid] = metadata

        def emit(event_type: str, message: Optional[str] = None):
            return self._write_event(
                resource_type=RESOURCE_TYPE_PERSISTENT_VOLUME,
                resource_id=rid,
                resource_name=metadata["name"],
                consumer_principal_id=metadata["owner_principal_id"],
                creator_id=metadata["creator_id"],
                cluster_id=None,  # PVs aren't pinned to a cluster → owner==consumer
                event_type=event_type,
                phase=None,
                spec_snapshot=None if id_only else _model_dump_safe(volume),
                message=message,
            )

        if event.type == EventType.DELETED:
            await emit(EVENT_TYPE_DELETED, "persistent volume deleted")
            self._volume_created.discard(rid)
            self._volume_metadata.pop(rid, None)
            return

        if id_only:
            return

        # PV meters from creation regardless of attach; only ``created`` matters
        # to the collector. ``updated`` (attach/detach/resize) is intentionally
        # not recorded — it would add audit noise without affecting metering.
        # The guard is set once the row is written, so ``_run`` retries a
        # ``created`` whose write raised.
        if rid not in self._volume_created:
            await emit(EVENT_TYPE_CREATED, "persistent volume created")
            self._volume_created.add(rid)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    async def _write_event(
        self,
        *,
        resource_type: str,
        resource_id: Optional[int],
        resource_name: Optional[str],
        consumer_principal_id: Optional[int],
        creator_id: Optional[int],
        cluster_id: Optional[int],
        event_type: str,
        phase: Optional[str],
        spec_snapshot: Optional[dict] = None,
        message: Optional[str] = None,
    ) -> None:
        async with async_session() as session:
            (
                owner_principal_id,
                owner_name,
                consumer_name,
                creator_name,
                cluster_name,
                consumer_principal_kind,
            ) = await _resolve_principals(
                session, consumer_principal_id, creator_id, cluster_id
            )
            row = ResourceEvent(
                occurred_at=_utc_now(),
                owner_principal_id=owner_principal_id,
                owner_name=owner_name,
                consumer_principal_id=consumer_principal_id,
                consumer_name=consumer_name,
                consumer_principal_kind=consumer_principal_kind,
                creator_id=creator_id,
                creator_name=creator_name,
                cluster_id=cluster_id,
                cluster_name=cluster_name,
                resource_type=resource_type,
                resource_id=resource_id,
                resource_name=resource_name or "",
                event_type=event_type,
                event_message=message,
                phase=phase,
                spec_snapshot=spec_snapshot,
            )
            # Must go through ``create`` (not raw session.add) so the row
            # publishes onto the event bus the collectors subscribe to. The
            # commit is the last step that can fail: callers set their dedup
            # guards once this returns, so a step failing after the row is
            # durable, such as the refresh ``create`` runs after committing,
            # would make the next event write the transition a second time.
            await ResourceEvent.create(session, row, auto_commit=False)
            await session.commit()
