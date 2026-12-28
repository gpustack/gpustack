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
import logging
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from typing import Collection, Deque, Dict, Optional

from sqlalchemy import func, union, union_all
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
    ResourceEvent,
)
from gpustack.server.db import async_session
from gpustack.server.resource_metering_events import (
    latest_lifecycle_event_id,
    latest_lifecycle_events,
    recent_closed_windows,
)
from gpustack.server.resource_usage_collector import (
    _CLOSE_RECOVERY_LOOKBACK,
    _clamped_seconds,
    _naive_utc,
    _run_with_metering_startup,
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

# A closed window whose tail keeps failing to settle on the periodic tick is
# dropped (with an ERROR) after this many failed ticks, so a permanent failure
# is not retried and logged forever. That is about a day at the default 300 s
# tick (less if the interval is lowered), so a tail outlasts a long database
# outage. The resource's buckets are left out of sealing while the window is
# pending, so the hour is still open when the retry succeeds; they are sealed
# on the first sealing pass after the window settles or is dropped.
_CLOSE_SETTLE_MAX_ATTEMPTS = 288
_LIFECYCLE_TYPES = (EVENT_TYPE_CREATED, EVENT_TYPE_DELETED)
_RESOURCE_TYPES = (EVENT_RESOURCE_TYPE_PV,)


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
    closed_at: Optional[datetime] = field(default=None)
    close_settle_failures: int = field(default=0)
    replaying_close: bool = False
    resume_from_ledger: bool = False
    # ``spec.type_`` resolves to this volume-type id; used to look up the
    # provisioner category (nfs / s3) for the sku. Resolved lazily on first
    # settle and cached so the per-bucket hot path stays DB-free.
    volume_type_id: Optional[int] = None
    storage_category: Optional[str] = None
    category_resolved: bool = False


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


async def _resolve_replay_storage_category(session, vol: _OpenVolume) -> Optional[str]:
    """Identify the SKU used by the historical window, independent of name reuse."""
    if not vol.storage_type:
        return None
    first_bucket = vol.window_start.replace(minute=0, second=0, microsecond=0)
    categories = {
        volume_sku(category, vol.storage_type): category for category in ("nfs", "s3")
    }
    history = union(
        *(
            select(table.sku).where(
                table.meter_key == METER_STORAGE_CAPACITY,
                table.resource_id == vol.volume_id,
                table.owner_principal_id == vol.owner_principal_id,
                table.sku_count == Decimal(1),
                table.sku.in_(categories),
                table.bucket_start >= first_bucket,
                table.bucket_start < vol.closed_at,
                table.settled_until > vol.window_start,
                table.settled_until <= vol.closed_at,
                table.quantity > 0,
            )
            for table in (MeteredUsage, MeteredUsageArchive)
        )
    ).subquery()
    skus = (await session.exec(select(history.c.sku))).all()
    if len(skus) == 1:
        return categories[skus[0]]
    if not skus and vol.volume_type_id is not None:
        vt = await session.get(GPUInstancePersistentVolumeType, vol.volume_type_id)
        # The type's provisioner cannot be edited through the update API. The
        # creation time also guards against a replacement with a recycled ID.
        created_at = _naive_utc(vt.created_at) if vt is not None else None
        if created_at is not None and created_at <= vol.window_start:
            category = _category_from_spec(vt.spec)
            if category:
                return category
    return None


async def _replay_bucket_seconds(
    session,
    vol: _OpenVolume,
    sku: str,
    row: Optional[MeteredUsage],
    bucket_start: datetime,
    seg_start: datetime,
    seg_end: datetime,
) -> int:
    """Clamp against both SKU formats without bypassing finalization."""
    billed_until = seg_start
    finalized_as = missing_cursor_in = None
    if row is not None:
        cursor = _naive_utc(row.settled_until)
        if cursor is not None:
            billed_until = max(billed_until, cursor)
        if row.sealed_at is not None:
            finalized_as = "sealed"
        if cursor is None and (row.quantity or finalized_as):
            missing_cursor_in = finalized_as or "historical"

    # Older storage rows used the type name verbatim as their SKU. Their
    # cursors still cover this volume's usage, but cannot tell us its provisioner.
    for table in (MeteredUsage, MeteredUsageArchive):
        if _clamped_seconds(seg_start, seg_end, billed_until) == 0:
            return 0
        archived = table is MeteredUsageArchive
        keys = (sku, vol.storage_type) if archived else (vol.storage_type,)
        rows = await session.exec(
            select(table.sku, table.settled_until, table.sealed_at).where(
                table.meter_key == METER_STORAGE_CAPACITY,
                table.resource_id == vol.volume_id,
                table.bucket_start == bucket_start,
                table.sku.in_(keys),
                table.sku_count == Decimal(1),
            )
        )
        for history_sku, settled_until, sealed_at in rows:
            cursor = _naive_utc(settled_until)
            source = "archived" if archived else "sealed" if sealed_at else "historical"
            if cursor is None:
                missing_cursor_in = source
            else:
                billed_until = max(billed_until, cursor)
            if row is None and (archived or sealed_at is not None):
                if history_sku == sku or cursor is None or cursor > seg_start:
                    finalized_as = source

    add_seconds = _clamped_seconds(seg_start, seg_end, billed_until)
    if add_seconds <= 0:
        return 0
    if missing_cursor_in:
        logger.warning(
            "storage_usage_collector: missing settlement cursor for %s "
            "bucket volume_id=%s bucket_start=%s; cannot recover tail",
            missing_cursor_in,
            vol.volume_id,
            bucket_start,
        )
        return 0
    if finalized_as:
        logger.warning(
            "storage_usage_collector: dropping %ss for %s "
            "bucket volume_id=%s bucket_start=%s",
            add_seconds,
            finalized_as,
            vol.volume_id,
            bucket_start,
        )
        return 0
    return add_seconds


class StorageUsageCollector:
    """Long-running task: settle PV-capacity windows into ``metered_usage``."""

    SOURCE = "storage_usage_collector"

    def __init__(self) -> None:
        self._open: Dict[int, _OpenVolume] = {}
        self._closed_windows: Dict[int, Deque[_OpenVolume]] = {}
        self._lock = asyncio.Lock()

    async def start(self) -> None:
        await _run_with_metering_startup(
            self.SOURCE,
            _RESOURCE_TYPES,
            _LIFECYCLE_TYPES,
            self._reconcile_open_volumes,
            self._handle_event,
            self._run_tick,
        )

    async def _reconcile_open_volumes(self) -> int:
        """Restore active PV windows and recover recently deleted tails in order."""
        since = _utc_now() - _CLOSE_RECOVERY_LOOKBACK
        first_bucket = since.replace(minute=0, second=0, microsecond=0)
        open_volumes: Dict[int, _OpenVolume] = {}
        closed_volumes: Dict[int, Deque[_OpenVolume]] = {}
        async with async_session() as session:
            watermark = await latest_lifecycle_event_id(
                session, _RESOURCE_TYPES, _LIFECYCLE_TYPES
            )
            events = await latest_lifecycle_events(
                session, _RESOURCE_TYPES, _LIFECYCLE_TYPES, through=watermark
            )
            closed = await recent_closed_windows(
                session,
                _RESOURCE_TYPES,
                EVENT_TYPE_CREATED,
                (EVENT_TYPE_DELETED,),
                since,
                watermark,
            )
            for evt in events:
                if evt.event_type == EVENT_TYPE_CREATED:
                    vol = _open_volume_from_event(evt)
                    if vol is not None and vol.capacity_mib > 0:
                        vol.resume_from_ledger = True
                        open_volumes[vol.volume_id] = vol
        for opening, closing in closed:
            vol = _open_volume_from_event(opening)
            if vol is not None and vol.capacity_mib > 0:
                vol.closed_at = _naive_utc(closing.occurred_at)
                vol.settled_through = first_bucket
                vol.replaying_close = True
                closed_volumes.setdefault(vol.volume_id, deque()).append(vol)
        self._open = open_volumes
        self._closed_windows = closed_volumes
        for volume_id in list(self._closed_windows):
            await self._retry_previous_closes(volume_id)
        logger.info(
            "storage_usage_collector: reconciled %d open volume(s) on startup",
            len(self._open),
        )
        return watermark

    async def _seed_settled_through(self, session, vol: _OpenVolume) -> None:
        """Use the resolved and raw type SKU cursors, including archived hours."""
        sku = volume_sku(vol.storage_category, vol.storage_type)
        cursors = union_all(
            *(
                select(func.max(table.settled_until).label("cursor")).where(
                    table.meter_key == METER_STORAGE_CAPACITY,
                    table.resource_id == vol.volume_id,
                    table.sku.in_((sku, vol.storage_type)),
                    table.sku_count == Decimal(1),
                )
                for table in (MeteredUsage, MeteredUsageArchive)
            )
        ).subquery()
        hwm = (await session.exec(select(func.max(cursors.c.cursor)))).one()
        if hwm is not None:
            vol.settled_through = _naive_utc(hwm)
        vol.resume_from_ledger = False

    async def _handle_event(self, evt: ResourceEvent) -> None:
        async with self._lock:
            if evt.event_type == EVENT_TYPE_CREATED:
                vol = _open_volume_from_event(evt)
                if vol is not None and vol.capacity_mib > 0:
                    existing = self._open.get(vol.volume_id)
                    if existing is not None and existing.closed_at is not None:
                        self._closed_windows.setdefault(vol.volume_id, deque()).append(
                            existing
                        )
                    await self._retry_previous_closes(vol.volume_id)
                    self._open[vol.volume_id] = vol
                return
            if evt.event_type == EVENT_TYPE_DELETED:
                if evt.resource_id is None:
                    return
                vol = self._open.get(evt.resource_id)
                if vol is not None:
                    close_ts = _naive_utc(evt.occurred_at)
                    if vol.closed_at is None or close_ts < vol.closed_at:
                        vol.closed_at = close_ts
                    if not await self._retry_previous_closes(vol.volume_id):
                        return
                    # The periodic tick retries a failed tail settlement; a
                    # repeated delete also retries it, at the earliest close time seen.
                    await self._settle_locked(vol, vol.closed_at)
                    self._open.pop(evt.resource_id, None)
            # UPDATED / attached / detached — audit-only, no rollup effect.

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
            for volume_id in list(self._closed_windows):
                await self._retry_previous_closes(volume_id, periodic=True)
            for volume_id, vol in list(self._open.items()):
                if volume_id in self._closed_windows:
                    continue
                try:
                    # A deleted volume is never billed past its delete time.
                    closed_at = vol.closed_at
                    end_ts = now if closed_at is None else closed_at
                    await self._settle_locked(vol, end_ts)
                    if closed_at is not None:
                        self._open.pop(volume_id, None)
                except Exception:
                    if closed_at is not None and self._note_close_settle_failure(vol):
                        self._drop_closed_window(volume_id, vol)
                    else:
                        logger.exception(
                            "storage_usage_collector: tick settle failed "
                            "volume_id=%s",
                            volume_id,
                        )
            pending_ids = [
                volume_id
                for volume_id, vol in self._open.items()
                if vol.closed_at is not None
            ]
            pending_ids.extend(self._closed_windows)
            # Seal fully-elapsed buckets after settling (see
            # MeteredUsage.seal_due). Volumes with a pending closed window stay
            # open for their retry; sealing under the lock keeps a close that
            # fails meanwhile from being sealed before it is excluded.
            await self._seal_due(now, pending_ids)

    @staticmethod
    def _note_close_settle_failure(vol: _OpenVolume) -> bool:
        vol.close_settle_failures += 1
        return vol.close_settle_failures >= _CLOSE_SETTLE_MAX_ATTEMPTS

    async def _retry_previous_closes(
        self, volume_id: int, *, periodic: bool = False
    ) -> bool:
        pending = self._closed_windows.get(volume_id)
        if pending is None:
            return True
        while pending:
            vol = pending[0]
            try:
                await self._settle_locked(vol, vol.closed_at)
            except Exception:
                if periodic and self._note_close_settle_failure(vol):
                    self._log_dropped_window(vol)
                else:
                    logger.exception(
                        "storage_usage_collector: failed to settle previous "
                        "closed window volume_id=%s",
                        volume_id,
                    )
                    return False
            pending.popleft()
        self._closed_windows.pop(volume_id)
        return True

    def _drop_closed_window(self, volume_id: int, vol: _OpenVolume) -> None:
        self._open.pop(volume_id, None)
        self._log_dropped_window(vol)

    @staticmethod
    def _log_dropped_window(vol: _OpenVolume) -> None:
        logger.error(
            "storage_usage_collector: dropping closed window after settlement "
            "retries volume_id=%s close_time=%s unsettled_range_start=%s",
            vol.volume_id,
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
                    exclude_resource_ids=exclude_resource_ids,
                )
        except Exception:
            logger.exception("storage_usage_collector: seal failed")

    async def _settle_locked(self, vol: _OpenVolume, end_ts: datetime) -> None:
        # All hour-segments of one settle share a single session/transaction;
        # the per-row settled_until clamp keeps it idempotent on retry.
        start = vol.window_start
        if vol.settled_through is not None and vol.settled_through > start:
            start = vol.settled_through
        if end_ts > start:
            async with async_session() as session:
                # Resolve the provisioner category once per window (cached on the
                # vol); it's static for a volume type, so later settles reuse it.
                if not vol.category_resolved:
                    resolve = (
                        _resolve_replay_storage_category
                        if vol.replaying_close
                        else _resolve_storage_category
                    )
                    vol.storage_category = await resolve(session, vol)
                    vol.category_resolved = True
                    if vol.replaying_close and not vol.storage_category:
                        logger.error(
                            "storage_usage_collector: cannot establish historical storage SKU "
                            "for volume_id=%s (type=%r type_id=%s) window_start=%s "
                            "close_time=%s; skipping replay",
                            vol.volume_id,
                            vol.storage_type,
                            vol.volume_type_id,
                            vol.window_start,
                            vol.closed_at,
                        )
                # A live volume always has a type (``spec.type_`` is required)
                # whose provisioner resolves — the type can't be deleted while in
                # use (FK RESTRICT) and a valid type always has nfs/s3. A missing
                # value means a malformed snapshot: skip the rollup with a warning
                # rather than record an unattributable sku.
                if vol.storage_type and vol.storage_category:
                    if vol.resume_from_ledger:
                        await self._seed_settled_through(session, vol)
                        start = max(start, vol.settled_through or start)
                    for bucket_start, seg_start, seg_end in iter_utc_hour_segments(
                        start, end_ts
                    ):
                        await self._upsert_bucket(
                            session, vol, bucket_start, seg_start, seg_end
                        )
                    await session.commit()
                elif not vol.replaying_close:
                    logger.warning(
                        "storage_usage_collector: missing storage type/category "
                        "for volume_id=%s (type=%r category=%r); skipping rollup",
                        vol.volume_id,
                        vol.storage_type,
                        vol.storage_category,
                    )
        if vol.settled_through is None or end_ts > vol.settled_through:
            vol.settled_through = end_ts

    async def _upsert_bucket(  # noqa: C901
        self,
        session,
        vol: _OpenVolume,
        bucket_start: datetime,
        seg_start: datetime,
        seg_end: datetime,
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

        if vol.replaying_close:
            add_seconds = await _replay_bucket_seconds(
                session, vol, sku, row, bucket_start, seg_start, seg_end
            )
        else:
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
            if vol.replaying_close:
                return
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
