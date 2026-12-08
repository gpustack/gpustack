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
heartbeat. The guard is per-process, so on startup ``_warmup_state`` rehydrates
it from ``resource_events`` (latest event per resource): without that, a restart
would re-emit a spurious ``phase_to_metered`` for an already-metered instance
— a duplicate "Metering Started" in the audit log AND a window-start reset that
drops the pre-restart / downtime tail from the rollup.

Leader-only: one logger across the cluster, else each transition is written
twice. Events are written via ``ResourceEvent.create`` (NOT raw ``session.add``)
so the row publishes onto the event bus the collectors subscribe to.
"""

import asyncio
import logging
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Dict, Optional, Set, Tuple

from sqlalchemy import func
from sqlalchemy.exc import DBAPIError, OperationalError, TimeoutError
from sqlmodel import col, select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.schemas.gpu_instance_persistent_volumes import GPUInstancePersistentVolume
from gpustack.schemas.gpu_instances import GPUInstance
from gpustack.schemas.metered_usage import METER_INSTANCE_UPTIME, METER_STORAGE_CAPACITY
from gpustack.schemas.resource_events import (
    EVENT_TYPE_CREATED,
    EVENT_TYPE_DELETED,
    EVENT_TYPE_PHASE_LEFT_METERED,
    EVENT_TYPE_PHASE_TO_METERED,
    RESOURCE_TYPE_PERSISTENT_VOLUME,
    PendingResourceSettlement,
    ResourceEvent,
    ResourceEventArchive,
)
from gpustack.server.bus import (
    EventType,
    event_field,
    is_id_only,
    resolve_event_id,
)
from gpustack.server.db import async_session
from gpustack.server.services import ClusterService, PrincipalService
from gpustack.utils.resource_usage import (
    instance_resource_type,
    is_metered_phase,
    parse_accelerator_count,
)

logger = logging.getLogger(__name__)

_MAX_PENDING_EVENTS = 64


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

    def __init__(
        self,
        instance_lock: Optional[asyncio.Lock] = None,
        volume_lock: Optional[asyncio.Lock] = None,
        *,
        instance_inflight: Optional[Counter[int]] = None,
        volume_inflight: Optional[Counter[int]] = None,
        snapshot_instance: Optional[
            Callable[[AsyncSession, ResourceEvent], Awaitable[Optional[dict]]]
        ] = None,
        snapshot_volume: Optional[
            Callable[[AsyncSession, ResourceEvent], Awaitable[Optional[dict]]]
        ] = None,
    ) -> None:
        self._instance_lock = (
            instance_lock if instance_lock is not None else asyncio.Lock()
        )
        self._volume_lock = volume_lock if volume_lock is not None else asyncio.Lock()
        self._instance_inflight = (
            instance_inflight if instance_inflight is not None else Counter()
        )
        self._volume_inflight = (
            volume_inflight if volume_inflight is not None else Counter()
        )
        self._snapshot_instance = snapshot_instance
        self._snapshot_volume = snapshot_volume
        # resource_id → last-known metered state (open window or not).
        self._instance_metered: Dict[int, bool] = {}
        # resource_id → last-known metadata, preserved so an id-only
        # cross-instance DELETE keeps resource_type, owner, creator, and cluster.
        self._instance_metadata: Dict[int, Dict[str, Any]] = {}
        self._volume_metadata: Dict[int, Dict[str, Any]] = {}
        # resource_ids we've already written a ``created`` row for this process.
        self._instance_created: Set[int] = set()
        self._volume_created: Set[int] = set()

    async def start(self) -> None:
        # Rebuild the dedup guards from the event log BEFORE subscribing, so a
        # restart doesn't re-emit transitions for resources that were already
        # metered / created.
        await self._warmup_state()
        await asyncio.gather(
            self._run_instances(),
            self._run_persistent_volumes(),
        )

    async def _warmup_state(self) -> None:
        """Seed ``_instance_metered`` / ``_instance_created`` / ``_volume_created``
        from ``resource_events`` on startup.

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
        """
        try:
            async with async_session() as session:
                # Latest lifecycle event per (resource_type, resource_id),
                # reduced in SQL instead of loading the whole history: id is the
                # autoincrement append order, so MAX(id) per group is the most
                # recent event — one row per resource. resource_type is in the
                # group key because instance and PV ids are separate spaces and
                # can collide.
                latest_ids = (
                    select(func.max(ResourceEvent.id))
                    .where(
                        ResourceEvent.event_type.in_(
                            [
                                EVENT_TYPE_CREATED,
                                EVENT_TYPE_PHASE_TO_METERED,
                                EVENT_TYPE_PHASE_LEFT_METERED,
                                EVENT_TYPE_DELETED,
                            ]
                        )
                    )
                    .group_by(ResourceEvent.resource_type, ResourceEvent.resource_id)
                )
                events = (
                    await session.exec(
                        select(ResourceEvent).where(ResourceEvent.id.in_(latest_ids))
                    )
                ).all()
        except Exception:
            logger.exception("resource_event_logger: startup warmup failed")
            return

        # One row per (resource_type, resource_id) already — the latest event.
        latest: Dict[Tuple[str, int], ResourceEvent] = {}
        for e in events:
            if e.resource_id is not None:
                latest[(e.resource_type, e.resource_id)] = e

        for (resource_type, rid), e in latest.items():
            # A deleted resource is gone (ids aren't reused) — nothing to dedup.
            if e.event_type == EVENT_TYPE_DELETED:
                continue
            if resource_type == RESOURCE_TYPE_PERSISTENT_VOLUME:
                self._volume_created.add(rid)
                self._volume_metadata[rid] = {
                    "name": e.resource_name,
                    "owner_principal_id": e.consumer_principal_id,
                    "creator_id": e.creator_id,
                }
            else:
                self._instance_created.add(rid)
                self._instance_metadata[rid] = {
                    "resource_type": resource_type,
                    "name": e.resource_name,
                    "owner_principal_id": e.consumer_principal_id,
                    "creator_id": e.creator_id,
                    "cluster_id": e.cluster_id,
                }
                self._instance_metered[rid] = (
                    e.event_type == EVENT_TYPE_PHASE_TO_METERED
                )

    async def _recover_instance_metadata(
        self, rid: int
    ) -> Optional[Tuple[Dict[str, Any], bool]]:
        """Look up the latest lifecycle row for an instance whose in-memory
        metadata is missing (e.g. after a failed startup warmup)."""
        try:
            async with async_session() as session:
                stmt = (
                    select(ResourceEvent)
                    .where(
                        ResourceEvent.resource_id == rid,
                        ResourceEvent.resource_type != RESOURCE_TYPE_PERSISTENT_VOLUME,
                        ResourceEvent.event_type.in_(
                            [
                                EVENT_TYPE_CREATED,
                                EVENT_TYPE_PHASE_TO_METERED,
                                EVENT_TYPE_PHASE_LEFT_METERED,
                                EVENT_TYPE_DELETED,
                            ]
                        ),
                    )
                    .order_by(col(ResourceEvent.id).desc())
                    .limit(1)
                )
                latest = (await session.exec(stmt)).first()
        except Exception:
            logger.exception(
                "resource_event_logger: failed to look up metadata for instance %s",
                rid,
            )
            return None
        if latest is None or latest.event_type == EVENT_TYPE_DELETED:
            return None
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
        in-memory metadata is missing (e.g. after a failed startup warmup)."""
        try:
            async with async_session() as session:
                stmt = (
                    select(ResourceEvent)
                    .where(
                        ResourceEvent.resource_id == rid,
                        ResourceEvent.resource_type == RESOURCE_TYPE_PERSISTENT_VOLUME,
                        ResourceEvent.event_type.in_(
                            [EVENT_TYPE_CREATED, EVENT_TYPE_DELETED]
                        ),
                    )
                    .order_by(col(ResourceEvent.id).desc())
                    .limit(1)
                )
                latest = (await session.exec(stmt)).first()
        except Exception:
            logger.exception(
                "resource_event_logger: failed to look up metadata for volume %s",
                rid,
            )
            return None
        if latest is None or latest.event_type == EVENT_TYPE_DELETED:
            return None
        return {
            "name": latest.resource_name,
            "owner_principal_id": latest.consumer_principal_id,
            "creator_id": latest.creator_id,
        }

    # ------------------------------------------------------------------
    # GPU / CPU instances — state-gated time-based (Pending/Ready/...)
    # ------------------------------------------------------------------

    async def _run_instances(self) -> None:
        await self._consume(GPUInstance, self._handle_instance, self._instance_inflight)

    async def _consume(self, model, handler, inflight: Counter[int]) -> None:
        tails = {}
        pending = set()

        async def apply(event, occurred_at, resource_id, previous):
            try:
                if previous is not None:
                    await previous
                await handler(event, occurred_at=occurred_at)
            except Exception:
                logger.exception(
                    "Failed to record %s lifecycle event id=%s",
                    model.__name__,
                    resource_id,
                )
            finally:
                inflight[resource_id] -= 1
                if not inflight[resource_id]:
                    del inflight[resource_id]
                if tails.get(resource_id) is asyncio.current_task():
                    del tails[resource_id]

        async with asyncio.TaskGroup() as tasks:
            async for event in model.subscribe(source=self.SOURCE):
                if event.type == EventType.HEARTBEAT:
                    continue
                resource_id = resolve_event_id(event)
                if resource_id is None:
                    continue
                # Register before yielding so ticks cannot pass an observed transition.
                occurred_at = _utc_now()
                inflight[resource_id] += 1
                task = tasks.create_task(
                    apply(event, occurred_at, resource_id, tails.get(resource_id))
                )
                tails[resource_id] = task
                pending.add(task)
                task.add_done_callback(pending.discard)
                if len(pending) >= _MAX_PENDING_EVENTS:
                    await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)

    async def _handle_instance(
        self, event, *, occurred_at: Optional[datetime] = None
    ) -> None:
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
                occurred_at=occurred_at,
            )

        if event.type == EventType.DELETED:
            if self._instance_metered.get(rid):
                await emit(EVENT_TYPE_PHASE_LEFT_METERED)
            await emit(EVENT_TYPE_DELETED, "instance deleted")
            self._instance_metered.pop(rid, None)
            self._instance_created.discard(rid)
            self._instance_metadata.pop(rid, None)
            return

        if id_only:
            return

        # CREATED / UPDATED — write ``created`` once, then only on metered flips.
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

    async def _run_persistent_volumes(self) -> None:
        await self._consume(
            GPUInstancePersistentVolume, self._handle_volume, self._volume_inflight
        )

    async def _handle_volume(
        self, event, *, occurred_at: Optional[datetime] = None
    ) -> None:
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
                occurred_at=occurred_at,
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
        occurred_at: Optional[datetime] = None,
    ) -> None:
        lock = (
            self._volume_lock
            if resource_type == RESOURCE_TYPE_PERSISTENT_VOLUME
            else self._instance_lock
        )
        occurred_at = occurred_at if occurred_at is not None else _utc_now()
        closing = resource_id is not None and event_type in (
            EVENT_TYPE_PHASE_LEFT_METERED,
            EVENT_TYPE_DELETED,
        )
        delay = 1
        while True:
            try:
                async with lock:
                    await self._persist_event(
                        resource_type,
                        resource_id,
                        resource_name,
                        consumer_principal_id,
                        creator_id,
                        cluster_id,
                        event_type,
                        phase,
                        spec_snapshot,
                        message,
                        occurred_at=occurred_at,
                        closing=closing,
                        retrying=delay > 1,
                    )
                return
            except (DBAPIError, TimeoutError) as exc:
                if not closing or (
                    isinstance(exc, DBAPIError)
                    and not isinstance(exc, OperationalError)
                    and not exc.connection_invalidated
                ):
                    raise
                logger.warning(
                    "Retrying close registration for %s id=%s in %ss",
                    resource_type,
                    resource_id,
                    delay,
                    exc_info=True,
                )
                await asyncio.sleep(delay)
                delay = min(delay * 2, 30)

    async def _persist_event(
        self,
        resource_type: str,
        resource_id: Optional[int],
        resource_name: Optional[str],
        consumer_principal_id: Optional[int],
        creator_id: Optional[int],
        cluster_id: Optional[int],
        event_type: str,
        phase: Optional[str],
        spec_snapshot: Optional[dict],
        message: Optional[str],
        *,
        occurred_at: datetime,
        closing: bool,
        retrying: bool,
    ) -> None:
        opening_id = None
        try:
            async with async_session() as session:
                if retrying:
                    existing = await session.exec(
                        select(ResourceEvent.id)
                        .where(
                            ResourceEvent.resource_type == resource_type,
                            ResourceEvent.resource_id == resource_id,
                            ResourceEvent.event_type == event_type,
                            ResourceEvent.occurred_at == occurred_at,
                        )
                        .limit(1)
                    )
                    if existing.first() is not None:
                        return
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
                    occurred_at=occurred_at,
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
                # publishes onto the event bus the collectors subscribe to.
                if closing:
                    await ResourceEvent.create(session, row, auto_commit=False)
                    await self._enqueue_close(session, row)
                    await session.commit()
                elif resource_id is not None and self._is_opening(
                    resource_type, event_type
                ):
                    await ResourceEvent.create(session, row, auto_commit=False)
                    opening_id = row.id
                    await session.commit()
                else:
                    await ResourceEvent.create(session, row)
        except (DBAPIError, TimeoutError):
            # Release the failed session's connection before checking the write.
            if opening_id is None or not await self._opening_was_committed(
                opening_id, resource_type, resource_id, event_type
            ):
                raise
            logger.warning(
                "resource_event_logger: opening event confirmed after commit error "
                "event_id=%s event_type=%s resource_type=%s resource_id=%s",
                opening_id,
                event_type,
                resource_type,
                resource_id,
            )

    @staticmethod
    async def _opening_was_committed(
        event_id: int, resource_type: str, resource_id: int, event_type: str
    ) -> bool:
        # The flushed ID identifies this attempt without relying on timestamp
        # precision or the latest lifecycle event still being the opening.
        async with async_session() as session:
            for table in (ResourceEvent, ResourceEventArchive):
                existing = await session.exec(
                    select(table.id).where(
                        table.id == event_id,
                        table.resource_type == resource_type,
                        table.resource_id == resource_id,
                        table.event_type == event_type,
                    )
                )
                if existing.first() is not None:
                    return True
        return False

    @staticmethod
    def _is_opening(resource_type: str, event_type: str) -> bool:
        if resource_type == RESOURCE_TYPE_PERSISTENT_VOLUME:
            return event_type == EVENT_TYPE_CREATED
        return event_type == EVENT_TYPE_PHASE_TO_METERED

    @staticmethod
    async def _latest_lifecycle_event(
        session,
        resource_type: str,
        resource_id: int,
        *,
        before_id: Optional[int] = None,
    ):
        is_volume = resource_type == RESOURCE_TYPE_PERSISTENT_VOLUME
        lifecycle = (
            (EVENT_TYPE_CREATED, EVENT_TYPE_DELETED)
            if is_volume
            else (
                EVENT_TYPE_PHASE_TO_METERED,
                EVENT_TYPE_PHASE_LEFT_METERED,
                EVENT_TYPE_DELETED,
            )
        )
        previous = None
        for table in (ResourceEvent, ResourceEventArchive):
            statement = select(table).where(
                table.resource_id == resource_id,
                table.event_type.in_(lifecycle),
            )
            if before_id is not None:
                statement = statement.where(table.id < before_id)
            if is_volume:
                statement = statement.where(
                    table.resource_type == RESOURCE_TYPE_PERSISTENT_VOLUME
                )
            else:
                statement = statement.where(
                    table.resource_type != RESOURCE_TYPE_PERSISTENT_VOLUME
                )
            candidate = (
                await session.exec(statement.order_by(table.id.desc()).limit(1))
            ).first()
            if candidate is not None and (
                previous is None or candidate.id > previous.id
            ):
                previous = candidate
        return previous

    async def _enqueue_close(self, session, closing: ResourceEvent) -> None:
        is_volume = closing.resource_type == RESOURCE_TYPE_PERSISTENT_VOLUME
        opened = EVENT_TYPE_CREATED if is_volume else EVENT_TYPE_PHASE_TO_METERED
        previous = await self._latest_lifecycle_event(
            session, closing.resource_type, closing.resource_id, before_id=closing.id
        )
        if previous is None or previous.event_type != opened:
            return
        snapshotter = self._snapshot_volume if is_volume else self._snapshot_instance
        snapshot = await snapshotter(session, previous) if snapshotter else None
        session.add(
            PendingResourceSettlement(
                close_event_id=closing.id,
                meter_key=(
                    METER_STORAGE_CAPACITY if is_volume else METER_INSTANCE_UPTIME
                ),
                resource_id=closing.resource_id,
                ended_at=closing.occurred_at,
                open_event_snapshot=previous.model_dump(mode="json"),
                window_snapshot=snapshot,
            )
        )
