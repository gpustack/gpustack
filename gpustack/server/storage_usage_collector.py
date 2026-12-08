"""Aggregate ``resource_events`` for persistent volumes into ``metered_usage``.

PV is lifecycle-gated: from CREATED to DELETED the volume occupies its
capacity **regardless of attachment** (created ⇒ metered, like AWS EBS). So
there is no phase state machine and no attached/dangling split — one
``storage.capacity`` row per (volume, day), ``quantity`` = capacity_mib ×
metered seconds.

Idempotency mirrors ``ResourceUsageCollector``: each row carries a
``settled_until`` high-water mark, so replay / tick overlap / restart never
double-counts.
"""

import asyncio
from collections import Counter
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from typing import Collection, Dict, Optional

from pydantic import TypeAdapter
from sqlalchemy import func
from sqlmodel import select

from gpustack import envs
from gpustack.schemas.metered_usage import (
    METER_STORAGE_CAPACITY,
    RESOURCE_TYPE_PERSISTENT_VOLUME,
    UNIT_MIB_SECONDS,
    MeteredUsage,
    MeteredUsageArchive,
)
from gpustack.schemas.resource_events import (
    EVENT_TYPE_CREATED,
    EVENT_TYPE_DELETED,
    RESOURCE_TYPE_PERSISTENT_VOLUME as EVENT_RESOURCE_TYPE_PV,
    PendingResourceSettlement,
    ResourceEvent,
)
from gpustack.server.bus import EventType, Subscriber, event_bus
from gpustack.server.db import async_session
from gpustack.server.resource_usage_collector import (
    _apply_opening,
    _clamped_seconds,
    _is_current_opening,
    _naive_utc,
    _precedes_close,
    _retry_openings,
    _snapshot_dict,
)
from gpustack.schemas.gpu_instance_persistent_volume_types import (
    GPUInstancePersistentVolumeType,
)
from gpustack.utils.resource_usage import (
    iter_utc_hour_segments,
    parse_quantity_to_mib,
    volume_sku,
)

logger = logging.getLogger(__name__)

# Bound retries for windows that have no durable close record.
_CLOSE_SETTLE_MAX_ATTEMPTS = 288


def _utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


@dataclass
class _OpenVolume:
    volume_id: int
    volume_name: str
    volume_display_name: Optional[str]
    storage_type: Optional[str]
    owner_principal_id: Optional[int]
    owner_name: Optional[str]
    consumer_principal_id: Optional[int]
    consumer_name: Optional[str]
    consumer_principal_kind: Optional[str]
    creator_id: Optional[int]
    creator_name: Optional[str]
    window_start: datetime
    capacity_mib: int
    settled_through: Optional[datetime] = None
    closed_at: Optional[datetime] = None
    close_settle_failures: int = 0
    # ``spec.type_`` resolves to this volume-type id; used to look up the
    # provisioner category (nfs / s3) for the sku. Resolved lazily on first
    # settle and cached so the per-bucket hot path stays DB-free.
    volume_type_id: Optional[int] = None
    storage_category: Optional[str] = None
    category_resolved: bool = False
    open_event_id: Optional[int] = None


def _open_volume_from_event(evt: ResourceEvent) -> Optional[_OpenVolume]:
    if evt.resource_id is None:
        return None
    snap = _snapshot_dict(evt.spec_snapshot)
    spec = snap.get("spec") or {}
    return _OpenVolume(
        volume_id=evt.resource_id,
        volume_name=evt.resource_name or snap.get("name") or "",
        volume_display_name=snap.get("display_name"),
        storage_type=spec.get("type_") or spec.get("type"),
        volume_type_id=snap.get("persistent_volume_type_id"),
        owner_principal_id=evt.owner_principal_id,
        owner_name=evt.owner_name,
        consumer_principal_id=evt.consumer_principal_id,
        consumer_name=evt.consumer_name,
        consumer_principal_kind=getattr(evt, "consumer_principal_kind", None),
        creator_id=evt.creator_id,
        creator_name=evt.creator_name,
        window_start=_naive_utc(evt.occurred_at),
        open_event_id=evt.id,
        capacity_mib=parse_quantity_to_mib(spec.get("capacity")),
    )


def _category_from_spec(spec) -> Optional[str]:
    """Provisioner kind of a volume type from its spec — ``nfs`` / ``s3`` by
    which config block is populated, ``None`` if neither (or no spec).

    Accepts either the ORM-loaded pydantic spec model or a plain dict (some
    drivers / configs surface the JSON column un-parsed), so resolution never
    silently degrades the sku to ``volume--unknown--<type_name>``."""
    if spec is None:
        return None

    def _get(key: str):
        return spec.get(key) if isinstance(spec, dict) else getattr(spec, key, None)

    if _get("nfs") is not None:
        return "nfs"
    if _get("s3") is not None:
        return "s3"
    return None


async def _resolve_storage_category(session, vol: _OpenVolume) -> Optional[str]:
    """Resolve a volume's provisioner category for the sku. Prefers the
    ``persistent_volume_type_id`` FK (survives a type rename); falls back to the
    (owner, name) unique key. ``None`` if the type was deleted — the sku then
    degrades to ``volume--<type_name>`` rather than failing."""
    vt = None
    if vol.volume_type_id is not None:
        vt = await session.get(GPUInstancePersistentVolumeType, vol.volume_type_id)
    if vt is None and vol.storage_type:
        vt = (
            await session.exec(
                select(GPUInstancePersistentVolumeType).where(
                    GPUInstancePersistentVolumeType.owner_principal_id
                    == vol.owner_principal_id,
                    GPUInstancePersistentVolumeType.name == vol.storage_type,
                )
            )
        ).first()
    return _category_from_spec(vt.spec) if vt is not None else None


class StorageUsageCollector:
    """Long-running task: settle PV-capacity windows into ``metered_usage``."""

    SOURCE = "storage_usage_collector"

    def __init__(
        self,
        lock: Optional[asyncio.Lock] = None,
        *,
        inflight: Optional[Counter[int]] = None,
    ) -> None:
        self._inflight = inflight if inflight is not None else Counter()
        self._open: Dict[int, _OpenVolume] = {}
        self._open_retries: Dict[int, ResourceEvent] = {}
        self._lock = lock if lock is not None else asyncio.Lock()

    async def start(self) -> None:
        topic = ResourceEvent.__name__.lower()
        subscriber = event_bus.subscribe(
            topic, source=self.SOURCE, event_types=(EventType.CREATED,)
        )
        try:
            delay = 1
            while True:
                try:
                    async with self._lock:
                        async with async_session() as session:
                            watermark = (
                                await session.exec(select(func.max(ResourceEvent.id)))
                            ).one() or 0
                        await self._reconcile_open_volumes(raise_on_error=True)
                        await self._drain_pending_locked()
                    break
                except Exception:
                    logger.exception("storage_usage_collector: startup retry")
                    await asyncio.sleep(delay)
                    delay = min(delay * 2, 30)
            await asyncio.gather(
                self._run_events(subscriber, watermark), self._run_tick()
            )
        finally:
            event_bus.unsubscribe(topic, subscriber)

    async def _reconcile_open_volumes(self, *, raise_on_error: bool = False) -> None:
        """Rebuild open PV windows from ``resource_events`` on startup — a volume
        whose latest lifecycle event is ``created`` (no later ``deleted``) is
        still metering. Per-row ``settled_until`` keeps re-settle idempotent."""
        try:
            # One session for the whole rebuild — the seeding shares it (a
            # closed-session seed would raise, get swallowed below, and
            # silently skip the high-water resume it exists to provide).
            async with async_session() as session:
                # Latest lifecycle event per volume, reduced in SQL: id is the
                # autoincrement append order, so MAX(id) per resource_id is the
                # most recent — one row per volume instead of the full history.
                latest_ids = (
                    select(func.max(ResourceEvent.id))
                    .where(ResourceEvent.resource_type == EVENT_RESOURCE_TYPE_PV)
                    .where(
                        ResourceEvent.event_type.in_(
                            [EVENT_TYPE_CREATED, EVENT_TYPE_DELETED]
                        )
                    )
                    .group_by(ResourceEvent.resource_id)
                )
                events = (
                    await session.exec(
                        select(ResourceEvent).where(ResourceEvent.id.in_(latest_ids))
                    )
                ).all()
                latest: Dict[int, ResourceEvent] = {}
                for e in events:
                    if e.resource_id is not None:
                        latest[e.resource_id] = e  # one row per volume (latest)
                for rid, e in latest.items():
                    if e.event_type == EVENT_TYPE_CREATED:
                        vol = _open_volume_from_event(e)
                        if vol is not None and vol.capacity_mib > 0:
                            self._open[rid] = vol
                if self._open:
                    await self._seed_settled_through(session)
                    logger.info(
                        "storage_usage_collector: reconciled %d open volume(s) "
                        "on startup",
                        len(self._open),
                    )
        except Exception:
            logger.exception("storage_usage_collector: startup reconcile failed")
            if raise_on_error:
                raise

    async def _seed_settled_through(self, session) -> None:
        """Seed each rebuilt volume's ``settled_through`` from its row's persisted
        high-water mark (``MAX(settled_until)``), so a long-lived volume resumes
        from where it left off instead of re-iterating every hour back to
        ``window_start`` on restart. Pure perf hint — correctness still rests on
        the per-row ``settled_until`` clamp, so a missing value is safe."""
        hwm_rows = (
            await session.exec(
                select(
                    MeteredUsage.resource_id,
                    func.max(MeteredUsage.settled_until),
                )
                .where(
                    MeteredUsage.meter_key == METER_STORAGE_CAPACITY,
                    MeteredUsage.resource_id.in_(list(self._open.keys())),
                )
                .group_by(MeteredUsage.resource_id)
            )
        ).all()
        for rid, hwm in hwm_rows:
            vol = self._open.get(rid)
            if vol is not None and hwm is not None:
                vol.settled_through = _naive_utc(hwm)

    async def _run_events(self, subscriber: Subscriber, watermark: int) -> None:
        while True:
            event = await subscriber.receive()
            resource_event = event.data
            if not isinstance(resource_event, ResourceEvent):
                continue
            if resource_event.id is None or resource_event.id <= watermark:
                continue
            if resource_event.resource_type != EVENT_RESOURCE_TYPE_PV:
                continue
            try:
                await self._handle_event(resource_event)
            except Exception:
                logger.exception(
                    "storage_usage_collector: failed to handle event id=%s "
                    "event_type=%s",
                    resource_event.id,
                    resource_event.event_type,
                )

    async def _handle_event(self, evt: ResourceEvent) -> None:
        async with self._lock:
            if evt.event_type == EVENT_TYPE_CREATED:
                if evt.id is None:
                    existing = self._open.get(evt.resource_id)
                    if existing is not None and existing.closed_at is not None:
                        await self._settle_before_reopen(existing)
                    await self._install_opening(evt)
                else:
                    await _apply_opening(self._open_retries, evt, self._install_opening)
                return
            if evt.event_type == EVENT_TYPE_DELETED:
                if evt.resource_id is None:
                    return
                if evt.id is not None:
                    active = self._open.get(evt.resource_id)
                    if active is not None and _precedes_close(
                        active, evt.id, _naive_utc(evt.occurred_at)
                    ):
                        del self._open[evt.resource_id]
                    await self._drain_pending_locked(resource_id=evt.resource_id)
                    return
                vol = self._open.get(evt.resource_id)
                if vol is not None:
                    close_ts = _naive_utc(evt.occurred_at)
                    if vol.closed_at is None or close_ts < vol.closed_at:
                        vol.closed_at = close_ts
                    await self._settle_locked(vol, vol.closed_at)
                    self._open.pop(evt.resource_id, None)
            # UPDATED / attached / detached — audit-only, no rollup effect.

    async def _settle_before_reopen(self, vol: _OpenVolume) -> None:
        if vol.closed_at is None:
            return
        try:
            await self._settle_locked(vol, vol.closed_at)
            self._open.pop(vol.volume_id, None)
        except Exception:
            logger.exception(
                "storage_usage_collector: failed to settle pending "
                "closed window before recreating volume_id=%s; its tail "
                "from %s to %s is not billed",
                vol.volume_id,
                vol.settled_through or vol.window_start,
                vol.closed_at,
            )

    async def _install_opening(self, evt: ResourceEvent) -> None:
        vol = _open_volume_from_event(evt)
        if vol is None or vol.capacity_mib <= 0:
            return
        if evt.id is not None:
            async with async_session() as session:
                if not await _is_current_opening(
                    session,
                    evt,
                    (EVENT_RESOURCE_TYPE_PV,),
                    (EVENT_TYPE_CREATED, EVENT_TYPE_DELETED),
                ):
                    return
        self._open[vol.volume_id] = vol

    async def snapshot_for_close(
        self, session, opening: ResourceEvent
    ) -> Optional[dict]:
        vol = self._open.get(opening.resource_id)
        if vol is None or vol.open_event_id != opening.id:
            vol = _open_volume_from_event(opening)
        if vol is None:
            return None
        if not vol.storage_category:
            vol.storage_category = await _resolve_storage_category(session, vol)
            vol.category_resolved = vol.storage_category is not None
        return TypeAdapter(_OpenVolume).dump_python(vol, mode="json")

    async def _drain_pending_locked(
        self, *, resource_id: Optional[int] = None
    ) -> set[int]:
        statement = select(
            PendingResourceSettlement.close_event_id,
            PendingResourceSettlement.resource_id,
        ).where(PendingResourceSettlement.meter_key == METER_STORAGE_CAPACITY)
        if resource_id is not None:
            statement = statement.where(
                PendingResourceSettlement.resource_id == resource_id
            )
        async with async_session() as session:
            pending_ids = (
                await session.exec(
                    statement.order_by(PendingResourceSettlement.close_event_id)
                )
            ).all()
        blocked: set[int] = set()
        for close_id, resource_id in pending_ids:
            if resource_id in blocked:
                continue
            try:
                async with async_session() as session:
                    pending = await session.get(PendingResourceSettlement, close_id)
                    if pending is None:
                        continue
                    end = _naive_utc(pending.ended_at)
                    active = self._open.get(resource_id)
                    if active is not None and _precedes_close(active, close_id, end):
                        del self._open[resource_id]
                    if pending.window_snapshot is not None:
                        vol = TypeAdapter(_OpenVolume).validate_python(
                            pending.window_snapshot
                        )
                    else:
                        vol = _open_volume_from_event(
                            ResourceEvent.model_validate(pending.open_event_snapshot)
                        )
                        if vol is None:
                            raise ValueError("Missing resource window snapshot")
                    if not await self._settle_locked(
                        vol, end, session=session, include_archive=True
                    ):
                        blocked.add(resource_id)
                        continue
                    await session.delete(pending)
                    await session.commit()
            except Exception:
                blocked.add(resource_id)
                logger.exception(
                    "storage_usage_collector: pending settlement failed id=%s", close_id
                )
        return blocked

    async def _run_tick(self) -> None:
        interval = max(60, envs.STORAGE_USAGE_TICK_SECONDS)
        while True:
            await asyncio.sleep(interval)
            try:
                await self._tick_once()
            except Exception:
                logger.exception("storage_usage_collector: tick failed")

    async def _tick_once(self) -> None:
        async with self._lock:
            now = _utc_now()
            blocked_ids = await self._drain_pending_locked()
            await _retry_openings(self._open_retries, self._install_opening)
            for volume_id, vol in list(self._open.items()):
                if (
                    volume_id in blocked_ids
                    or volume_id in self._inflight
                    or volume_id in self._open_retries
                ):
                    continue
                try:
                    closed_at = vol.closed_at
                    await self._settle_locked(vol, closed_at or now)
                    if closed_at is not None:
                        self._open.pop(volume_id, None)
                except Exception:
                    if closed_at is not None and self._note_close_settle_failure(vol):
                        self._drop_closed_window(volume_id, vol)
                    else:
                        logger.exception(
                            "storage_usage_collector: tick settle failed volume_id=%s",
                            volume_id,
                        )
            pending_ids = [
                volume_id
                for volume_id, vol in self._open.items()
                if vol.closed_at is not None
            ]
            await self._seal_due(now, pending_ids)

    @staticmethod
    def _note_close_settle_failure(vol: _OpenVolume) -> bool:
        vol.close_settle_failures += 1
        return vol.close_settle_failures >= _CLOSE_SETTLE_MAX_ATTEMPTS

    def _drop_closed_window(self, volume_id: int, vol: _OpenVolume) -> None:
        self._open.pop(volume_id, None)
        logger.error(
            "storage_usage_collector: dropping closed window after settlement "
            "retries volume_id=%s close_time=%s unsettled_range_start=%s",
            volume_id,
            vol.closed_at,
            vol.settled_through or vol.window_start,
            exc_info=True,
        )

    async def _seal_due(
        self, now: datetime, exclude_resource_ids: Collection[int] = ()
    ) -> None:
        try:
            async with async_session() as session:
                await MeteredUsage.seal_due(
                    session,
                    METER_STORAGE_CAPACITY,
                    now,
                    envs.METERED_USAGE_SEAL_GRACE_SECONDS,
                    exclude_resource_ids=set(exclude_resource_ids)
                    | self._inflight.keys()
                    | self._open_retries.keys(),
                    protect_pending=True,
                )
        except Exception:
            logger.exception("storage_usage_collector: seal failed")

    async def _settle_locked(
        self,
        vol: _OpenVolume,
        end_ts: datetime,
        *,
        session=None,
        include_archive: bool = False,
    ) -> bool:
        # All hour-segments of one settle share a single session/transaction;
        # the per-row settled_until clamp keeps it idempotent on retry.
        start = vol.window_start
        if vol.settled_through is not None and vol.settled_through > start:
            start = vol.settled_through
        segments = iter_utc_hour_segments(start, end_ts)
        if segments:
            if session is None:
                async with async_session() as owned:
                    watermark = vol.settled_through
                    try:
                        settled = await self._settle_locked(
                            vol, end_ts, session=owned, include_archive=include_archive
                        )
                        if settled:
                            await owned.commit()
                        return settled
                    except BaseException:
                        vol.settled_through = watermark
                        raise
            # Resolve the provisioner category once per window (cached on the
            # vol); it's static for a volume type, so later settles reuse it.
            if not vol.category_resolved or (
                include_archive and not vol.storage_category
            ):
                vol.storage_category = await _resolve_storage_category(session, vol)
                vol.category_resolved = vol.storage_category is not None
            # A live volume always has a type (``spec.type_`` is required)
            # whose provisioner resolves — the type can't be deleted while in
            # use (FK RESTRICT) and a valid type always has nfs/s3. A missing
            # value means a malformed snapshot: skip the rollup with a warning
            # rather than record an unattributable sku.
            if vol.storage_type and vol.storage_category:
                for bucket_start, seg_start, seg_end in segments:
                    await self._upsert_bucket(
                        session,
                        vol,
                        bucket_start,
                        seg_start,
                        seg_end,
                        include_archive=include_archive,
                    )
            else:
                logger.warning(
                    "storage_usage_collector: missing storage type/category "
                    "for volume_id=%s (type=%r category=%r); skipping rollup",
                    vol.volume_id,
                    vol.storage_type,
                    vol.storage_category,
                )
                return False
        if vol.settled_through is None or end_ts > vol.settled_through:
            vol.settled_through = end_ts
        return True

    async def _upsert_bucket(  # noqa: C901
        self,
        session,
        vol: _OpenVolume,
        bucket_start: datetime,
        seg_start: datetime,
        seg_end: datetime,
        *,
        include_archive: bool = False,
    ) -> None:
        if vol.capacity_mib <= 0:
            return
        sku = volume_sku(vol.storage_category, vol.storage_type)
        # Matched on the sku too, mirroring the natural key. A volume's sku is
        # stable in practice — it is derived from its type, and the type reference
        # is set at creation — but the update API does accept a new ``spec.type_``,
        # and without the sku here that would recompute the whole hour under the
        # new type instead of splitting the hour between the two, which is the
        # defect the instance meter carries the shape in its key to avoid. One row
        # per (volume, hour, sku) is what the widened ``uq_metered_usage`` allows.
        row = (
            await session.exec(
                select(MeteredUsage).where(
                    MeteredUsage.meter_key == METER_STORAGE_CAPACITY,
                    MeteredUsage.resource_id == vol.volume_id,
                    MeteredUsage.bucket_start == bucket_start,
                    MeteredUsage.sku == sku,
                    MeteredUsage.sku_count == 1,
                )
            )
        ).first()

        # Archival may commit between the initial cold lookup and the hot lookup.
        if row is None and include_archive:
            row = await MeteredUsageArchive.find_bucket(
                session,
                meter_key=METER_STORAGE_CAPACITY,
                resource_id=vol.volume_id,
                sku=sku,
                sku_count=Decimal(1),
                bucket_start=bucket_start,
            )
            # Older archivers also moved unsealed buckets. Complete only their
            # missing tail in place so the billing key stays in a single table.
            if row is not None and row.sealed_at is None:
                end = _naive_utc(row.settled_until) if row.settled_until else None
                if end is None and row.quantity:
                    raise ValueError("Archived usage has no settlement cursor")
                seconds = _clamped_seconds(seg_start, seg_end, end)
                if seconds > 0:
                    row.quantity += seconds * vol.capacity_mib
                    row.settled_until = seg_end
                return

        prior = _naive_utc(row.settled_until) if row is not None else None
        add_seconds = _clamped_seconds(seg_start, seg_end, prior)
        delta_capacity = add_seconds * vol.capacity_mib
        dimensions = {
            "storage_type": vol.storage_type,
            "storage_category": vol.storage_category,
            "capacity_mib": vol.capacity_mib,
        }

        if row is not None:
            # Sealed buckets are final — drop any late segment (see
            # MeteredUsage.seal_due) rather than mutate a metered row.
            if row.sealed_at is not None:
                if add_seconds > 0:
                    logger.warning(
                        "storage_usage_collector: dropping %ss for sealed "
                        "bucket volume_id=%s bucket_start=%s",
                        add_seconds,
                        vol.volume_id,
                        bucket_start,
                    )
                return
            if add_seconds > 0:
                row.quantity += delta_capacity
                row.settled_until = seg_end
            row.resource_name = vol.volume_name or row.resource_name
            if vol.volume_display_name is not None:
                row.resource_display_name = vol.volume_display_name
            if vol.owner_name is not None:
                row.owner_name = vol.owner_name
            if vol.consumer_name is not None:
                row.consumer_name = vol.consumer_name
            if vol.consumer_principal_kind is not None:
                row.consumer_principal_kind = vol.consumer_principal_kind
            if vol.creator_name is not None:
                row.creator_name = vol.creator_name
            # ``row.sku`` is what we matched on, so it needs no rewrite.
            row.dimensions = dimensions
            session.add(row)
            return

        if add_seconds <= 0:
            return
        session.add(
            MeteredUsage(
                owner_principal_id=vol.owner_principal_id,
                owner_name=vol.owner_name,
                consumer_principal_id=vol.consumer_principal_id,
                consumer_name=vol.consumer_name,
                consumer_principal_kind=vol.consumer_principal_kind,
                creator_id=vol.creator_id,
                creator_name=vol.creator_name,
                cluster_id=None,
                cluster_name=None,
                meter_key=METER_STORAGE_CAPACITY,
                resource_type=RESOURCE_TYPE_PERSISTENT_VOLUME,
                resource_id=vol.volume_id,
                resource_name=vol.volume_name or "",
                resource_display_name=vol.volume_display_name,
                sku=sku,
                sku_count=1,
                dimensions=dimensions,
                bucket_start=bucket_start,
                quantity=delta_capacity,
                unit=UNIT_MIB_SECONDS,
                settled_until=seg_end,
            )
        )






