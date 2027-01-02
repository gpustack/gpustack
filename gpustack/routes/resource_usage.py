"""Read API for the unified resource metering framework (``metered_usage``).

Endpoints (mounted under ``/usage``):

* ``POST /usage/resource/breakdown``       — by resource_type
* ``POST /usage/gpu-instances/breakdown``  — by instance_type(sku) / instance / user
* ``POST /usage/storage/breakdown``        — by type(sku) / volume / user
* ``GET  /usage/summary``                  — cross-resource KPIs (tokens unioned in)
* ``GET  /usage/resource-events``          — resource-events lifecycle log

The token tabs keep using ``gpustack/routes/usage.py`` (``model_usages``)
unchanged; this module only serves the time-based resources.
"""

import asyncio
import contextlib
import json
import logging
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from functools import partial
from math import ceil
from typing import (
    Annotated,
    Any,
    AsyncIterator,
    Dict,
    List,
    NamedTuple,
    Optional,
    Set,
    Tuple,
    Type,
    Union,
)

from fastapi import APIRouter, Query
from pydantic import BaseModel, Field, ValidationInfo, field_validator
from sqlalchemy import Select, and_, case, desc, func, literal_column, or_, tuple_
from sqlmodel import select

from gpustack import envs
from gpustack.api.exceptions import (
    ClientFacingValidationError,
    ForbiddenException,
    InvalidException,
)
from gpustack.routes.usage import (
    _group_member_user_ids,
    _organization_info_by_id,
    _resolve_effective_scope,
    _stream_result,
)
from gpustack.schemas.common import Pagination
from gpustack.schemas.metered_usage import (
    METER_INSTANCE_UPTIME,
    METER_STORAGE_CAPACITY,
    RESOURCE_TYPE_CPU_INSTANCE,
    RESOURCE_TYPE_GPU_INSTANCE,
    RESOURCE_TYPE_PERSISTENT_VOLUME,
    MeteredUsage,
)
from gpustack.schemas.gpu_instance_persistent_volumes import (
    GPUInstancePersistentVolume,
)
from gpustack.schemas.gpu_instances import GPUInstance
from gpustack.schemas.model_usage import ModelUsage, OperationEnum
from gpustack.schemas.principals import (
    Principal,
    PrincipalType,
    is_reserved_principal_name,
)
from gpustack.schemas.usage import (
    USAGE_EXPORT_SPLIT_AUTO,
    UsageExportEstimateResponse,
    UsageExportShape,
    UsageExportSheet,
    UsageExportSheetEstimate,
    USAGE_GRANULARITY_DAY,
    USAGE_GRANULARITY_HOUR,
    USAGE_GRANULARITY_MONTH,
    USAGE_GRANULARITY_WEEK,
    USAGE_SCOPE_ALL,
    USAGE_SCOPE_SELF,
    usage_date_range_error,
)
from gpustack.schemas.resource_events import ResourceEvent
from gpustack.server.db import async_session
from gpustack.server.deps import CurrentUserDep, SessionDep, TenantContextDep
from gpustack.utils.export_delivery import (
    ExportSheetPlan,
    export_response,
    split_export_response,
    trailer_context,
)
from gpustack.utils.export_limits import (
    build_export_estimate,
    effective_export_format,
    export_columns_payload,
    export_split_plan,
    export_too_large,
    requested_platform_wide,
)
from gpustack.utils.resource_usage import (
    SLICE_MODE_PROFILE,
    SLICE_MODE_RATIO,
    SLICE_MODE_WHOLE,
    parse_accelerator_count,
    slice_mode_of,
)
from gpustack.utils.tabular_export import ExportStageTimer
from gpustack.utils.usage_export import (
    UNTRACKED_ORGANIZATION_NAME,
    build_resource_export_columns,
    resource_export_column_keys,
    resource_export_row,
    supports_gpu_allocation,
)
from gpustack.utils.rollup_tz import (
    resolve_rollup_tz,
    rollup_fixed_tz,
    rollup_offset_minutes,
    to_rollup_aware,
)

logger = logging.getLogger(__name__)

router = APIRouter()


# ---------------------------------------------------------------------------
# Metric definitions — each pins a meter + a quantity→display conversion.
# Expressed as SQL so SUM happens in the DB.
# ---------------------------------------------------------------------------

_UPTIME = MeteredUsage.meter_key == METER_INSTANCE_UPTIME
_STORAGE = MeteredUsage.meter_key == METER_STORAGE_CAPACITY


def _sum_case(condition, value) -> Any:
    return func.coalesce(func.sum(case((condition, value), else_=0)), 0)


def _metric_columns() -> Dict[str, Any]:
    q = MeteredUsage.quantity
    return {
        # instance.uptime seconds → hours
        "instance_hours": _sum_case(_UPTIME, q) / 3600.0,
        # uptime seconds × card count → GPU-hours. Filtered to GPU instances:
        # CPU rows carry sku_count=1 (whole machine), so without the resource
        # filter their instance-seconds would leak into GPU-Hours.
        "gpu_hours": _sum_case(
            and_(_UPTIME, MeteredUsage.resource_type == RESOURCE_TYPE_GPU_INSTANCE),
            q * MeteredUsage.sku_count,
        )
        / 3600.0,
        # uptime seconds × sku_count → the BILLED quantity, for every instance
        # kind. This is ``gpu_hours`` without the GPU filter, and it is what
        # ``amount = quantity * sku_count * unit_price`` multiplies.
        "unit_hours": _sum_case(_UPTIME, q * MeteredUsage.sku_count) / 3600.0,
        # storage.capacity mib-seconds → GB·days
        "gb_days": _sum_case(_STORAGE, q) / 1024.0 / 86400.0,
        "gb_hours": _sum_case(_STORAGE, q) / 1024.0 / 3600.0,
    }


# ---------------------------------------------------------------------------
# Requests
# ---------------------------------------------------------------------------


class ResourceBreakdownRequest(BaseModel):
    scope: str = USAGE_SCOPE_ALL
    start_date: date
    end_date: date
    # One or more grouping dimensions, combined left-to-right (mirrors the token
    # usage API's ``group_by: ["date", "user"]``). A trend splits a bucketed
    # series via ["date", "<dim>"]; a table uses a single ["<dim>"].
    group_by: List[str] = Field(default_factory=lambda: ["resource_type"])
    granularity: str = USAGE_GRANULARITY_DAY
    include_gpu_allocation: bool = False
    order_by: Optional[str] = None  # a metric key; default = first metric
    descending: bool = True
    # Optional "filter by user" — restricts to these creator (principal) ids.
    # Safe in any scope: in SELF scope it only ever intersects with the
    # caller's own rows, so it can't widen visibility.
    creator_ids: Optional[List[int]] = None
    # Optional "filter by resource" — instance ids (GPU tab) / volume ids
    # (Storage tab). Both narrow ``resource_id``; an endpoint only ever
    # receives the kind that matches its ``base_filter``.
    instance_ids: Optional[List[int]] = None
    volume_ids: Optional[List[int]] = None
    # Platform-wide "All" view only (admin, no selected Org). ``organization_ids``
    # narrows ``consumer_principal_id``; ``user_group_ids`` is expanded to the
    # groups' direct USER members and narrows ``creator_id``. Both are gated in
    # ``_run_breakdown`` (org: admin-only; user-group: non-self scope).
    organization_ids: Optional[List[int]] = None
    user_group_ids: Optional[List[int]] = None
    # ``-1`` is the no-pagination sentinel (return all buckets) used by the
    # trend chart and the export path; any other value must be positive.
    page: int = 1
    # Generous ceiling (abuse cap only). Kept at 10000 for backward compat:
    # older UIs fetch the whole filtered set via perPage=10000, so lowering it
    # would 400 their trend/export requests during a rolling upgrade. New
    # callers fetch the full series via page=-1 instead.
    perPage: int = Field(default=20, ge=1, le=10000)

    @field_validator("end_date")
    @classmethod
    def validate_date_range(cls, value: date, info: ValidationInfo) -> date:
        if error := usage_date_range_error(info.data.get("start_date"), value):
            raise ClientFacingValidationError(error)
        return value

    @field_validator("page")
    @classmethod
    def validate_page(cls, value: int) -> int:
        # ``-1`` is the no-pagination sentinel; otherwise a positive page. Reject
        # 0 and any other negative so a stray value can't pass as "no pagination"
        # and be echoed back as a bogus pagination.page (e.g. "page -42 of 1").
        if value != -1 and value < 1:
            raise ValueError("page must be a positive number or -1 (no pagination)")
        return value


def _parse_id_csv(value: Optional[str]) -> Optional[List[int]]:
    """Parse a comma-separated id list from a GET query param.

    GET endpoints take ``creator_ids`` as a CSV string (e.g. ``"3,7"``) rather
    than repeated params so the frontend doesn't have to fight axios array
    serialization. Returns ``None`` for empty/blank so callers can skip the
    filter entirely."""
    if not value:
        return None
    out: List[int] = []
    for part in value.split(","):
        part = part.strip()
        if part:
            try:
                out.append(int(part))
            except ValueError:
                continue
    return out or None


def _is_platform_wide(user, ctx) -> bool:
    """Platform admin acting without a pinned Org — the only context where the
    cross-tenant Organization dimension / filter is meaningful (mirrors
    ``/usage`` and the meta gating)."""
    # Read straight off the user: a defaulted lookup would answer "not an
    # admin" for a renamed or missing field, which is a permission decision
    # made by a typo. ``ctx`` is optional by contract — the GET endpoints call
    # in without one.
    return bool(user.is_admin) and (
        ctx is None or getattr(ctx, "current_principal_id", None) is None
    )


def _check_resource_filter_permission(
    user,
    ctx,
    effective_scope: str,
    *,
    organization_ids=None,
    user_group_ids=None,
) -> None:
    """Gate the cross-tenant filters (shared by breakdown + GET endpoints).

    Organization filtering is the platform-wide "All" view — a platform admin
    without a pinned Org. The user-group filter is a cross-user surface, so
    it's forbidden in self scope (mirrors the token usage gating)."""
    if organization_ids and not _is_platform_wide(user, ctx):
        raise ForbiddenException(message="No permission to filter by organization")
    if user_group_ids and effective_scope == USAGE_SCOPE_SELF:
        raise ForbiddenException(message="No permission to filter by user group")


def _check_resource_permission(user, ctx, request, effective_scope: str) -> None:
    """Breakdown gating — the filter checks plus the organization group-by
    dimension (also platform-wide-only)."""
    if "organization" in request.group_by and not _is_platform_wide(user, ctx):
        raise ForbiddenException(message="No permission to group by organization")
    _check_resource_filter_permission(
        user,
        ctx,
        effective_scope,
        organization_ids=request.organization_ids,
        user_group_ids=request.user_group_ids,
    )


# group_by token → (label column expr factory). resource/user/sku/date.
def _group_columns(
    group_by: str, session, granularity: str = USAGE_GRANULARITY_DAY
) -> Tuple[List, List]:
    if group_by == "resource_type":
        return [MeteredUsage.resource_type.label("group_key")], [
            MeteredUsage.resource_type
        ]
    if group_by == "instance_type":
        # Group by the actual resource *shape* = the flavor ``sku`` plus
        # ``sku_count`` (GPU card count / CPU base-flavor unit count). A generic
        # CPU flavor hosts 1c2g / 2c4g / 3c6g and a GPU flavor hosts different
        # card counts, all under one sku; sku_count splits them. Both are indexed
        # columns — ``dimensions`` is a display blob and grouping on its JSON
        # would force a full scan, so the shape's specs are read from a
        # representative row per (sku, sku_count) instead (see _attach_dimensions).
        return (
            [
                MeteredUsage.sku.label("group_key"),
                MeteredUsage.sku_count.label("group_sku_count"),
            ],
            [MeteredUsage.sku, MeteredUsage.sku_count],
        )
    if group_by in ("type", "sku"):
        return [MeteredUsage.sku.label("group_key")], [MeteredUsage.sku]
    if group_by in ("instance", "volume", "resource"):
        return (
            [
                MeteredUsage.resource_id.label("group_id"),
                MeteredUsage.resource_name.label("group_key"),
            ],
            [MeteredUsage.resource_id, MeteredUsage.resource_name],
        )
    if group_by == "user":
        return (
            [
                MeteredUsage.creator_id.label("group_id"),
                MeteredUsage.creator_name.label("group_key"),
            ],
            [MeteredUsage.creator_id, MeteredUsage.creator_name],
        )
    if group_by == "organization":
        # Consumer Org (``consumer_principal_id``). No name is denormalized on
        # metered_usage, so ``_enrich_items`` resolves it live from principals
        # (same as the token side). Only the id column is carried here.
        return (
            [MeteredUsage.consumer_principal_id.label("group_id")],
            [MeteredUsage.consumer_principal_id],
        )
    if group_by == "date":
        expr = _bucket_expr(session, granularity)
        return [expr.label("group_date")], [expr]
    raise InvalidException(message=f"Unsupported group_by: {group_by}")


def _rollup_shift(col, dialect: str, offset_min: int):
    """Add the rollup-tz UTC offset (minutes) to a UTC timestamp column so SQL
    date bucketing groups by the rollup-tz calendar. A plain interval add →
    portable across PostgreSQL / MySQL with no tz tables (fixed offset, so
    DST-naive)."""
    if offset_min == 0:
        return col
    if dialect == "postgresql":
        return col + literal_column(f"interval '{offset_min} minutes'")
    if dialect == "mysql":
        return func.date_add(col, literal_column(f"interval {offset_min} minute"))
    # Fallback for the in-memory sqlite test engine / any other backend.
    sign = "+" if offset_min >= 0 else "-"
    return func.datetime(col, f"{sign}{abs(offset_min)} minutes")


def _bucket_expr(session, granularity: str):
    """Time-bucket expression over ``bucket_start`` for the requested
    granularity. Rows are stored at hourly UTC granularity; we shift to the
    rollup timezone (so buckets follow the operator's calendar, consistent with
    the token rollup) then truncate via date_trunc (PostgreSQL) / date functions
    (MySQL).

    For a half-hour-offset rollup tz (e.g. ``+05:30``) the hour labels land on
    the UTC ``:30`` boundary, so one stored UTC hour straddles two displayed
    hours. Harmless for aggregation (totals are unchanged) — only the hour-axis
    labels look offset by 30 minutes."""
    dialect = session.get_bind().dialect.name
    col = _rollup_shift(MeteredUsage.bucket_start, dialect, rollup_offset_minutes())
    if granularity == USAGE_GRANULARITY_HOUR:
        if dialect == "postgresql":
            return func.date_trunc("hour", col)
        if dialect == "mysql":
            return func.date_format(col, "%Y-%m-%d %H:00:00")
        return func.strftime("%Y-%m-%d %H:00:00", col)  # sqlite test engine
    if dialect == "postgresql":
        unit = {
            USAGE_GRANULARITY_WEEK: "week",
            USAGE_GRANULARITY_MONTH: "month",
        }.get(granularity, "day")
        return func.date_trunc(unit, col)
    # MySQL (and the sqlite test engine)
    if granularity == USAGE_GRANULARITY_MONTH:
        return func.date_format(col, "%Y-%m-01")
    if granularity == USAGE_GRANULARITY_WEEK:
        # Monday-start week, matching PostgreSQL's date_trunc('week').
        return func.subdate(func.date(col), func.weekday(col))
    return func.date(col)  # day


def _localize_bucket(value: Any, granularity: str, fixed_tz=None) -> Any:
    """Label an hour bucket with the rollup offset so it serializes
    self-describing (e.g. ``2026-06-10T14:00:00+08:00``).

    ``_bucket_expr`` already shifted ``bucket_start`` into the rollup wall clock;
    this just attaches the matching fixed offset. The SQL value is a naive
    datetime (PostgreSQL ``date_trunc``) or an ``"YYYY-MM-DD HH:00:00"`` string
    (MySQL ``date_format``). Day/week/month buckets are calendar dates with no
    time-of-day, so they carry no offset and pass through unchanged.

    Pass ``fixed_tz`` to reuse one resolved per request (avoids re-reading the
    env for every row); defaults to resolving it."""
    if granularity != USAGE_GRANULARITY_HOUR or value is None:
        return value
    if isinstance(value, str):
        value = datetime.fromisoformat(value)
    if isinstance(value, datetime) and value.tzinfo is None:
        return value.replace(tzinfo=fixed_tz or rollup_fixed_tz())
    return value


def _rollup_day_window(
    start_date: Optional[date], end_date: Optional[date]
) -> Tuple[Optional[datetime], Optional[datetime]]:
    """Map an inclusive rollup-tz day range to a half-open UTC ``[start, end)``
    datetime window. Both ends are shifted back by the rollup offset, so a stored
    UTC timestamp compares against the rollup calendar day the UI selected — the
    same shift ``_bucket_expr`` applies to the displayed buckets. Half-open +
    naive datetimes keep the bucket_start / occurred_at index usable (no
    per-row ``cast(..., Date)``). A ``None`` bound yields ``None`` (skip it)."""
    offset = timedelta(minutes=rollup_offset_minutes())
    start_dt = (
        datetime(start_date.year, start_date.month, start_date.day) - offset
        if start_date is not None
        else None
    )
    end_dt = (
        datetime(end_date.year, end_date.month, end_date.day)
        + timedelta(days=1)
        - offset
        if end_date is not None
        else None
    )
    return start_dt, end_dt


def _bucket_in_range(statement, start_date: date, end_date: date):
    """Filter ``MeteredUsage.bucket_start`` to the inclusive rollup-tz day range
    [start_date, end_date] (see :func:`_rollup_day_window`)."""
    start_dt, end_dt = _rollup_day_window(start_date, end_date)
    return statement.where(MeteredUsage.bucket_start >= start_dt).where(
        MeteredUsage.bucket_start < end_dt
    )


def _apply_scope(
    statement,
    *,
    user,
    ctx,
    scope: str,
    base_filter=None,
    creator_ids=None,
    resource_ids=None,
    organization_ids=None,
    group_member_ids=None,
):
    if base_filter is not None:
        statement = statement.where(base_filter)
    if scope == USAGE_SCOPE_SELF:
        statement = statement.where(MeteredUsage.creator_id == user.id)
    if ctx is not None and ctx.current_principal_id is not None:
        # Tenant scope follows the consumer (the tenant that ran the resource);
        # owner is the cluster provider. "My org's usage" = consumer_principal_id
        # — same as the token side (model_usages.consumer_principal_id).
        statement = statement.where(
            MeteredUsage.consumer_principal_id == ctx.current_principal_id
        )
    if creator_ids:
        statement = statement.where(MeteredUsage.creator_id.in_(creator_ids))
    if resource_ids:
        statement = statement.where(MeteredUsage.resource_id.in_(resource_ids))
    if organization_ids:
        statement = statement.where(
            MeteredUsage.consumer_principal_id.in_(organization_ids)
        )
    # ``None`` → no user-group filter; an empty set → the group has no members,
    # so match nothing rather than silently ignoring the filter.
    if group_member_ids is not None:
        statement = statement.where(MeteredUsage.creator_id.in_(group_member_ids))
    return statement


class ExportEnrichmentCache:
    """Remembers what an entity resolved to, for the length of one export.

    Enrichment is a property of the ENTITY, not of the batch it landed in —
    and the streaming export calls ``_enrich_items`` once per 1000-row batch,
    while a ``group_by: ["date", "volume"]`` result repeats every volume on
    every date. Without memoizing, a 145k-row storage export re-resolves the
    same ~1200 volumes 145 times, including a MAX()-per-resource aggregate
    across ``metered_usage`` that costs far more than the batch it serves.
    Cached, the cost scales with distinct entities instead of with rows — the
    same shape the token export's ``_IdentityCache`` has.

    Scoped to one export, so "does this volume still exist" is answered once
    per run — consistent with the single query snapshot the rows come from.
    """

    def __init__(self):
        self.entity_exists: Dict[Any, bool] = {}
        self.entity_names: Dict[Any, str] = {}
        self.creator_exists: Dict[Any, bool] = {}
        self.org_info: Dict[Any, Any] = {}
        self.dimensions: Dict[Any, dict] = {}
        self.shapes: Dict[Any, List[dict]] = {}

    async def resolve(self, known: Dict, keys, fetch) -> None:
        """Fill ``known`` for whatever ``keys`` it is missing, and only those."""
        missing = [key for key in set(keys) if key not in known]
        if missing:
            known.update(await fetch(missing))


async def _enrich_items(  # noqa: C901
    session,
    gb: str,
    items: List[dict],
    window: Optional[Tuple[Optional[datetime], Optional[datetime]]] = None,
    cache: Optional[ExportEnrichmentCache] = None,
    bucketed: bool = False,
) -> None:
    """Post-query enrichment of breakdown rows (mutates ``items`` in place).

    * entity groupings (user / instance / volume): resolve display names
      (``metered_usage`` doesn't snapshot them) and flag rows whose entity was
      since deleted — the same "(Deleted)" treatment the token breakdown gives.
    * instance-type / per-instance groupings: attach the flavor's display fields
      (pretty product name + per-card cpu/mem/vram) so the UI renders them like
      the GPU Instances list instead of the raw flavor slug. Dimensions are
      flavor-constant per sku, so one representative row per sku is enough.
    """
    if not items:
        return
    if gb in ("user", "instance", "volume"):
        ids = [i["id"] for i in items if i.get("id") is not None]
        exists: Dict[Any, bool] = cache.entity_exists if cache else {}
        names: Dict[Any, str] = cache.entity_names if cache else {}

        async def fetch_entities(missing):
            if gb == "user":
                principals = (
                    await session.exec(
                        select(Principal).where(Principal.id.in_(missing))
                    )
                ).all()
                # Show the login name (``name``), not ``display_name`` — the
                # Tokens tab groups users by login name too, so both usage
                # surfaces stay consistent. Resolving live (by id) reflects a
                # rename; rows whose principal is gone keep the snapshot
                # ``creator_name`` (also a login name) set as ``key`` above.
                names.update({p.id: p.name for p in principals})
                live = {p.id for p in principals}
            else:
                model = GPUInstance if gb == "instance" else GPUInstancePersistentVolume
                live = set(
                    (
                        await session.exec(
                            select(model.id).where(model.id.in_(missing))
                        )
                    ).all()
                )
            return {rid: rid in live for rid in missing}

        if cache is not None:
            await cache.resolve(exists, ids, fetch_entities)
        elif ids:
            exists.update(await fetch_entities(list(set(ids))))
        for i in items:
            rid = i.get("id")
            if rid is None:
                continue
            if gb == "user" and names.get(rid):
                i["key"] = names[rid]
            i["deleted"] = not exists.get(rid, False)

    # Organization grouping: prefer the LIVE principal name (fresh on rename,
    # consistent with the token breakdown); fall back to the row
    # ``consumer_name`` / kind snapshot only when the principal is gone
    # (hard-deleted), then to ``Org #{id}`` so a pre-upgrade deleted row never
    # renders an empty label. The live map doubles as the existence check (id
    # absent → gone → deleted). A NULL consumer id is un-attributed usage —
    # left keyless ("Untracked").
    if gb == "organization":
        ids = [i["id"] for i in items if i.get("id") is not None]
        info: Dict[Any, Any] = cache.org_info if cache else {}

        async def fetch_orgs(missing):
            found = await _organization_info_by_id(session, missing)
            # Record the misses too. A gone Org that stays out of the cache
            # would be re-queried by every batch it appears in — which is the
            # cost this cache exists to remove.
            return {oid: found.get(oid) for oid in missing}

        if cache is not None:
            await cache.resolve(info, ids, fetch_orgs)
        elif ids:
            info = await _organization_info_by_id(session, ids)
        for i in items:
            rid = i.get("id")
            if rid is None:
                i["deleted"] = False
                continue
            live = info.get(rid)
            snapshot_name = i.pop("_org_name", None)
            snapshot_kind = i.pop("_org_kind", None)
            i["key"] = (live[0] if live else None) or snapshot_name or f"Org {rid}"
            i["organization_kind"] = (live[1] if live else None) or snapshot_kind
            i["deleted"] = live is None

    # Per-entity rows carry their owner (``creator_id``/``creator_name``); flag
    # whether that principal still exists so the UI can tag a since-deleted
    # owner "(Deleted)", the same treatment the ``user`` grouping gives via
    # ``deleted`` above. Only instance/volume rows carry a creator (see
    # ``carries_creator`` in ``_run_breakdown``); the snapshot ``creator_name``
    # is kept as the label regardless, so a gone owner still shows a name.
    if gb in ("instance", "volume"):
        creator_ids = {
            i["creator_id"] for i in items if i.get("creator_id") is not None
        }
        creator_exists: Dict[Any, bool] = cache.creator_exists if cache else {}

        async def fetch_creators(missing):
            # Exclude soft-deleted principals (``deleted_at`` set) — they're
            # "deleted" everywhere else (see organization_members), so a
            # soft-deleted owner must flag ``creator_deleted`` too, not just a
            # hard-deleted / never-existed id.
            live = set(
                (
                    await session.exec(
                        select(Principal.id).where(
                            Principal.id.in_(missing),
                            Principal.deleted_at.is_(None),
                        )
                    )
                ).all()
            )
            return {cid: cid in live for cid in missing}

        if cache is not None:
            await cache.resolve(creator_exists, creator_ids, fetch_creators)
        elif creator_ids:
            creator_exists.update(await fetch_creators(list(creator_ids)))
        for i in items:
            cid = i.get("creator_id")
            if cid is not None:
                i["creator_deleted"] = not creator_exists.get(cid, False)

    await _attach_organization(session, items, cache=cache)
    await _attach_dimensions(session, gb, items, window, cache=cache, bucketed=bucketed)


async def _attach_organization(session, items: List[dict], cache=None) -> None:
    """Resolve the organization an entity row BELONGS TO (mutates in place).

    This is the attribute form of the organization dimension: an instance or
    volume has exactly one consumer, so naming it adds a column without
    changing which rows exist. A no-op unless the statement carried the
    consumer columns (see ``carries_organization``).

    Resolution deliberately mirrors the dimension in ``_enrich_items``: live
    principal name by id, the row's own snapshot when that principal is gone,
    ``Org {id}`` as the last resort, and ``Untracked`` for usage with no
    consumer at all. One organization must read the same whether it is the
    thing being grouped or an attribute of the thing being grouped — two
    spellings of one tenant is precisely what makes an export unusable for
    reconciliation.
    """
    tagged = [item for item in items if "organization_id" in item]
    if not tagged:
        return

    ids = [item["organization_id"] for item in tagged if item["organization_id"]]
    info: Dict[Any, Any] = cache.org_info if cache is not None else {}

    async def fetch_orgs(missing):
        found = await _organization_info_by_id(session, missing)
        return {oid: found.get(oid) for oid in missing}

    if cache is not None:
        await cache.resolve(info, ids, fetch_orgs)
    elif ids:
        info = await _organization_info_by_id(session, ids)

    for item in tagged:
        oid = item["organization_id"]
        snapshot_name = item.pop("_consumer_name", None)
        snapshot_kind = item.pop("_consumer_kind", None)
        if not oid:
            # NULL consumer is un-attributed usage, not missing data (§3.10.4).
            item["organization_name"] = UNTRACKED_ORGANIZATION_NAME
            item["organization_kind"] = None
            item["organization_deleted"] = False
            continue
        live = info.get(oid)
        item["organization_name"] = (
            (live[0] if live else None) or snapshot_name or f"Org {oid}"
        )
        item["organization_kind"] = (live[1] if live else None) or snapshot_kind
        item["organization_deleted"] = live is None


async def _fill_missing(awaitable, keys) -> dict:
    """Await a lookup and record an entry for every key, hits and misses alike.

    A key whose lookup found nothing must still land in the cache, or every
    batch containing it re-runs the query that already came back empty.
    """
    found = await awaitable
    return {key: found.get(key) or {} for key in keys}


class _Representative(NamedTuple):
    """One group's display facts, all read off the SAME ``metered_usage`` row."""

    dimensions: dict
    sku: Optional[str]
    instance_type_name: Optional[str]
    definition_snapshot: Optional[str]


_EMPTY_REPRESENTATIVE = _Representative({}, None, None, None)


async def _dims_by_representative(session, *, group_col, keys, extra_filter):
    """``{group value: _Representative}`` from the latest row per group.

    Picks MAX(id) per ``group_col`` among rows matching ``extra_filter`` (e.g.
    uptime / storage-capacity meter) and returns that representative row's
    ``dimensions`` blob — dimensions are constant per group so any row will do.

    The type identity travels WITH the dimensions rather than being aggregated
    separately, because the two have to describe the same shape. ``func.max`` over
    ``sku`` picks the lexicographic maximum, which for a hash is an arbitrary
    member — so a reconfigured instance produced a row labelled with one shape's
    type name and specced with another's (CPU-2c4g by name, 4 x A100 by
    ``dimensions``). That the group holds ONE shape is precisely the assumption
    this release breaks.
    """
    if not keys:
        return {}
    rep_ids = (
        select(func.max(MeteredUsage.id))
        .where(extra_filter)
        .where(group_col.in_(keys))
        .group_by(group_col)
    )
    rows = (
        await session.exec(
            select(
                group_col,
                MeteredUsage.dimensions,
                MeteredUsage.sku,
                MeteredUsage.instance_type_name,
                MeteredUsage.definition_snapshot,
            ).where(MeteredUsage.id.in_(rep_ids))
        )
    ).all()
    return {r[0]: _Representative(r[1] or {}, r[2], r[3], r[4]) for r in rows}


async def _dims_by_shape(session, shapes):
    """``{(sku, sku_count): (dimensions, instance_type_name, definition_snapshot)}``
    from the latest row per shape.

    Instance types are grouped by ``(sku, sku_count)``; every row of one shape
    has the same specs (cpu/mem/cards) and flavor fields, so one MAX(id) per
    ``(sku, sku_count)`` supplies the whole display blob. Grouping is on indexed
    columns, not JSON.

    The two extra columns are what keep the breakdown readable now that ``sku``
    is an opaque ``sha1:`` hash: ``instance_type_name`` is the row label and
    ``definition_snapshot`` is how a caller folds the same type across clusters
    (``sku`` embeds the cluster, so it cannot).
    """
    skus = {s for s, _ in shapes if s}
    if not skus:
        return {}
    rep_ids = (
        select(func.max(MeteredUsage.id))
        .where(_UPTIME)
        .where(MeteredUsage.sku.in_(skus))
        .group_by(MeteredUsage.sku, MeteredUsage.sku_count)
    )
    rows = (
        await session.exec(
            select(
                MeteredUsage.sku,
                MeteredUsage.sku_count,
                MeteredUsage.dimensions,
                MeteredUsage.instance_type_name,
                MeteredUsage.definition_snapshot,
            ).where(MeteredUsage.id.in_(rep_ids))
        )
    ).all()
    return {(r[0], r[1]): (r[2] or {}, r[3], r[4]) for r in rows}


def _rounded_parts(values: List[float], digits: int = 2) -> List[float]:
    """Round each part so the parts still SUM to the rounded total.

    Rounding independently does not: 2534s at 2 units and 933s at 4 units are
    1.4078 h and 1.0367 h, which round to 1.41 + 1.04 = 2.45 while their total
    rounds to 2.44. A breakdown exists to be reconciled against its row, so a
    visible 0.01 gap defeats it.

    Largest-remainder allocation: round every part, then push the whole residual
    onto the biggest one — where a 0.01 shift is proportionally smallest.
    """
    if not values:
        return []
    parts = [round(v, digits) for v in values]
    residual = round(round(sum(values), digits) - sum(parts), digits)
    if residual:
        biggest = max(range(len(values)), key=lambda n: values[n])
        parts[biggest] = round(parts[biggest] + residual, digits)
    return parts


async def _attach_shapes(
    session,
    items: List[dict],
    window: Optional[Tuple[Optional[datetime], Optional[datetime]]],
    cache: Optional["ExportEnrichmentCache"] = None,
) -> None:
    """Attach ``shapes`` — the billed shapes a per-instance row is made of — in
    place. Emitted for every row that HAS one, single-shape rows included; never
    conditional on the row having been reconfigured.

    A row with no uptime rows at all gets no field, so a consumer must treat it as
    optional rather than indexing straight into it. That is reachable: under the
    generic ``/resource/breakdown`` this grouping keys on ``resource_id`` alone
    (no ``resource_type`` filter, no ``base_filter``), so a storage row lands here
    too — and it has no shapes to describe.

    A per-instance row aggregates by ``resource_id``, so the several
    ``metered_usage`` rows an instance produced (one per ``(sku, sku_count)``,
    which is what the natural key is for) collapse into one item whose
    ``dimensions`` describe only the LATEST of them. That is a lie as soon as the
    instance was reconfigured mid-period. ``shapes`` restores what the
    aggregation dropped.

    Emitted even for a single shape because the UI renders every row's usage as
    an explicit ``unit × count × hours = value`` formula — so it needs the count
    and the per-unit spec of EVERY row, not just reconfigured ones. Deriving them
    client-side (``unit_hours / instance_hours``) would be a rounded division and
    would silently disagree on non-integer requests.

    Each entry carries its OWN ``dimensions``-derived facets, not the item's:
    changing the instance type produces shapes with different ``sku``, and their
    per-unit spec can differ (a 1c2g flavor vs a 2c4g one). The item-level
    ``dimensions`` only has the latest.

    Only valid for rows that cover the whole window — see the ``bucketed`` guard
    in :func:`_attach_dimensions`.
    """
    ids = [i.get("id") for i in items if i.get("id") is not None]
    if not ids:
        return
    # A shape breakdown is a property of the INSTANCE over the export's window,
    # not of the batch it landed in, so it memoizes like every other enrichment
    # (see ExportEnrichmentCache). Two aggregate queries over ``metered_usage``
    # per 1000-row batch is the exact degradation that cache exists to remove.
    known: Dict[Any, List[dict]] = cache.shapes if cache else {}
    if cache is not None:
        await cache.resolve(
            known, ids, lambda missing: _shapes_by_instance(session, missing, window)
        )
    else:
        known = await _shapes_by_instance(session, ids, window)
    for i in items:
        shapes = known.get(i.get("id"))
        if shapes:
            i["shapes"] = shapes


async def _shapes_by_instance(
    session,
    ids: List[Any],
    window: Optional[Tuple[Optional[datetime], Optional[datetime]]],
) -> Dict[Any, List[dict]]:
    """``{resource_id: [shape, …]}`` over ``window``, one entry per requested id.

    Ids with no rows map to ``[]`` rather than being absent, so a caller caching
    the result does not re-run the query that already came back empty.
    """
    start_dt, end_dt = window or (None, None)

    agg = (
        select(
            MeteredUsage.resource_id,
            MeteredUsage.sku,
            MeteredUsage.sku_count,
            func.sum(MeteredUsage.quantity).label("seconds"),
            func.min(MeteredUsage.bucket_start).label("first_bucket"),
            func.max(MeteredUsage.id).label("rep_id"),
        )
        .where(_UPTIME, MeteredUsage.resource_id.in_(ids))
        .group_by(MeteredUsage.resource_id, MeteredUsage.sku, MeteredUsage.sku_count)
    )
    if start_dt is not None:
        agg = agg.where(MeteredUsage.bucket_start >= start_dt)
    if end_dt is not None:
        agg = agg.where(MeteredUsage.bucket_start < end_dt)
    rows = (await session.exec(agg)).all()

    by_instance: Dict[Any, List[Any]] = {rid: [] for rid in ids}
    for row in rows:
        by_instance.setdefault(row[0], []).append(row)
    if not rows:
        return by_instance

    rep_ids = [r[5] for rs in by_instance.values() for r in rs]
    dim_rows = (
        await session.exec(
            select(MeteredUsage.id, MeteredUsage.dimensions).where(
                MeteredUsage.id.in_(rep_ids)
            )
        )
    ).all()
    dims_by_id = {r[0]: (r[1] or {}) for r in dim_rows}

    shapes_by_instance: Dict[Any, List[dict]] = {}
    for rid, shapes in by_instance.items():
        if not shapes:
            shapes_by_instance[rid] = []
            continue
        ordered = sorted(shapes, key=lambda s: (s[4], s[5]))
        seconds = [float(s[3] or 0) for s in ordered]
        counts = [float(s[2] or 0) for s in ordered]
        inst_h = _rounded_parts([x / 3600.0 for x in seconds])
        unit_h = _rounded_parts([x * c / 3600.0 for x, c in zip(seconds, counts)])
        shapes_by_instance[rid] = [
            {
                "sku": s[1],
                "sku_count": s[2],
                "instance_hours": inst_h[n],
                "unit_hours": unit_h[n],
                **{
                    k: dims_by_id.get(s[5], {}).get(k)
                    for k in (
                        "product",
                        "gpu_count",
                        "vram_mib",
                        "cpu_milli",
                        "memory_mib",
                        # The formula's MULTIPLICAND is "one unit", not the
                        # instance total: the cell reads `1c2g × 4 × 70.05h`.
                        # Cannot be derived as total/count — that division
                        # inverts a ``round()`` (``_resolve_sku_count``) and so
                        # disagrees whenever the request is not an exact multiple
                        # of the unit (3500m on a 1c2g flavor → count 4 → 875m).
                        "unit_cpu_milli",
                        "unit_memory_mib",
                        "slice_mode",
                        "sliced_memory_percentage",
                        "partitioned_profile",
                    )
                },
            }
            for n, s in enumerate(ordered)
        ]
    return shapes_by_instance


async def _attach_dimensions(  # noqa: C901
    session,
    gb: str,
    items: List[dict],
    window: Optional[Tuple[Optional[datetime], Optional[datetime]]] = None,
    cache: Optional[ExportEnrichmentCache] = None,
    bucketed: bool = False,
) -> None:
    """Attach the ``dimensions`` the UI needs per grouping (in place).

    Only the ``instance_type`` / ``instance`` / ``volume`` groupings carry
    dimensions; for any other grouping (e.g. ``user`` / ``date``) this is a
    no-op.

    The lookups here are the expensive half of enrichment — a MAX(id) per
    group over ``metered_usage`` — and their answers are flavor- or
    resource-constant. Given a cache they run once per entity for the whole
    export instead of once per batch.
    """
    if gb == "instance_type":
        # One representative row per (sku, sku_count) supplies the whole shape's
        # display blob (product / per-unit specs / VRAM are flavor-constant;
        # cpu/mem/cards are constant within the shape).
        shapes = {(i.get("sku"), i.get("sku_count")) for i in items}
        dims: Dict[Any, dict] = cache.dimensions if cache else {}
        if cache is not None:
            await cache.resolve(
                dims,
                shapes,
                lambda missing: _fill_missing(
                    _dims_by_shape(session, missing), missing
                ),
            )
        else:
            dims = await _dims_by_shape(session, shapes)
        for i in items:
            # ``sku_count`` is NOT popped — it is half of the row's public
            # identity, not just an internal lookup key.
            d, type_name, definition_snapshot = dims.get(
                (i.get("sku"), i.get("sku_count"))
            ) or ({}, None, None)
            # The grouping key is still ``(sku, sku_count)`` — the correct, exact
            # identity — but ``sku`` is now an opaque hash, so the row LABEL comes
            # from the snapshotted type name. The raw ``sku`` stays on the item as
            # its own field, so nothing loses access to the exact key.
            if type_name:
                i["key"] = type_name
            i["definition_snapshot"] = definition_snapshot
            i["dimensions"] = {
                "product": d.get("product"),
                "unit_cpu_milli": d.get("unit_cpu_milli"),
                "unit_memory_mib": d.get("unit_memory_mib"),
                "vram_mib": d.get("vram_mib"),
                # GPU card count (0 for CPU) — the UI uses it to tell GPU from
                # CPU and to render "<product> x <cards>".
                "gpu_count": d.get("gpu_count"),
                # Instance totals (requested cpu/ram) so each row shows its real
                # size — "CPU Only · 3 vCPU · 6 GB" / "NVIDIA-A100-80GB x 4".
                "cpu_milli": d.get("cpu_milli"),
                "memory_mib": d.get("memory_mib"),
                # Card-pool key + how the card is carved up, so a sliced row is
                # distinguishable from a whole-card row of the same type.
                "gpu_type": d.get("gpu_type"),
                "slice_mode": d.get("slice_mode"),
                "sliced_memory_percentage": d.get("sliced_memory_percentage"),
                "partitioned_profile": d.get("partitioned_profile"),
                "slice_share_milli": d.get("slice_share_milli"),
            }
    elif gb == "instance":
        # Per-instance dims: gpu_count varies per instance (unlike the flavor),
        # so the Instances table renders "<product> x <count>" plus the spec
        # popover like the GPU Instances list. Keyed by resource_id since the
        # sku is count-independent. ``persistent_mib`` was snapshotted at
        # metering time, so it survives the PV being deleted later.
        keys = [i.get("id") for i in items if i.get("id") is not None]
        dims: Dict[Any, dict] = cache.dimensions if cache else {}
        if cache is not None:
            await cache.resolve(
                dims,
                keys,
                lambda missing: _fill_missing(
                    _dims_by_representative(
                        session,
                        group_col=MeteredUsage.resource_id,
                        keys=missing,
                        extra_filter=_UPTIME,
                    ),
                    missing,
                ),
            )
        else:
            dims = await _dims_by_representative(
                session,
                group_col=MeteredUsage.resource_id,
                keys=keys,
                extra_filter=_UPTIME,
            )
        for i in items:
            rep = dims.get(i.get("id")) or _EMPTY_REPRESENTATIVE
            d = rep.dimensions
            # Realign the row's type identity with the specs beside it. Both were
            # already on the item from the aggregate select, but from a different
            # shape (``func.max`` over a hash column). A reconfigured instance is
            # exactly where they diverge, and a row that names one type while
            # describing another is worse than either alone. ``shapes`` below is
            # what states the full history; these three describe the LATEST shape,
            # which is what the rest of the row does too.
            #
            # Only when an uptime representative exists, which is also the test for
            # "this row IS an instance". The generic ``/resource/breakdown`` has no
            # ``base_filter``, and this grouping keys on ``resource_id`` alone, so a
            # storage row lands here too; overwriting unconditionally erased its
            # perfectly good ``volume--<kind>--<type>`` sku. For those rows the
            # aggregate MAX is exact anyway — a volume has one sku — so leaving
            # them alone is both correct and a smaller claim.
            if rep is not _EMPTY_REPRESENTATIVE:
                i["sku"] = rep.sku
                i["instance_type_name"] = rep.instance_type_name
                i["definition_snapshot"] = rep.definition_snapshot
            i["dimensions"] = {
                "product": d.get("product"),
                "unit_cpu_milli": d.get("unit_cpu_milli"),
                "unit_memory_mib": d.get("unit_memory_mib"),
                "vram_mib": d.get("vram_mib"),
                "gpu_count": d.get("gpu_count"),
                # Instance totals (requested cpu/ram) — what the row actually
                # holds, vs the per-unit flavor specs above. The headline spec
                # for CPU instances (gpu_count=0), where unit_* alone would
                # understate a multi-unit request (e.g. 4c8g on a 1c2g flavor).
                "cpu_milli": d.get("cpu_milli"),
                "memory_mib": d.get("memory_mib"),
                "ephemeral_mib": d.get("ephemeral_mib"),
                "local_storage_mib": d.get("local_storage_mib"),
                "persistent_mib": d.get("persistent_mib"),
                # Card-pool key + slicing facets. ``gpu_type`` matters most here:
                # ``sku`` is an opaque hash, so without it a row whose type has
                # no ``status.detail`` (hence no ``product``) has nothing
                # readable left to label the Instance Type column with.
                "gpu_type": d.get("gpu_type"),
                "slice_mode": d.get("slice_mode"),
                "sliced_memory_percentage": d.get("sliced_memory_percentage"),
                "partitioned_profile": d.get("partitioned_profile"),
                "slice_share_milli": d.get("slice_share_milli"),
            }
        # Skipped for a time-bucketed grouping (``["date", "instance"]``). A shape
        # breakdown aggregates the instance over the whole window, so on a per-day
        # row it would describe 30 days against metrics covering one — the very
        # mismatch the ``window`` argument exists to prevent, one level up. There
        # is no per-bucket variant to fall back to either: the point of the field
        # is "what is this row's total made of", and a bucketed row's total is
        # already narrow enough to read. Only the per-instance table asks for it.
        if not bucketed:
            await _attach_shapes(session, items, window, cache=cache)
    elif gb == "volume":
        # Per-volume storage type + provisioned capacity (constant per volume),
        # for the Storage tab's Type / Capacity columns.
        keys = [i.get("id") for i in items if i.get("id") is not None]
        dims: Dict[Any, dict] = cache.dimensions if cache else {}
        if cache is not None:
            await cache.resolve(
                dims,
                keys,
                lambda missing: _fill_missing(
                    _dims_by_representative(
                        session,
                        group_col=MeteredUsage.resource_id,
                        keys=missing,
                        extra_filter=MeteredUsage.meter_key == METER_STORAGE_CAPACITY,
                    ),
                    missing,
                ),
            )
        else:
            dims = await _dims_by_representative(
                session,
                group_col=MeteredUsage.resource_id,
                keys=keys,
                extra_filter=MeteredUsage.meter_key == METER_STORAGE_CAPACITY,
            )
        for i in items:
            d = (dims.get(i.get("id")) or _EMPTY_REPRESENTATIVE).dimensions
            i["dimensions"] = {
                "storage_type": d.get("storage_type"),
                "capacity_mib": d.get("capacity_mib"),
            }


_GPU_ALLOCATION_FIELDS = (
    "slice_mode",
    "sliced_memory_percentage",
    "partitioned_profile",
    "gpu_count",
)


class _GPUAllocation(NamedTuple):
    mode: str
    percentage: int
    card_count: int
    label: str


def _gpu_allocation(row) -> Optional[_GPUAllocation]:
    count = parse_accelerator_count(getattr(row, "gpu_count", None))
    percentage = parse_accelerator_count(getattr(row, "sliced_memory_percentage", None))
    profile = getattr(row, "partitioned_profile", None)
    stored_mode = getattr(row, "slice_mode", None)
    mode = stored_mode or slice_mode_of(percentage, profile)
    if mode == SLICE_MODE_PROFILE and profile:
        label = profile
    elif mode == SLICE_MODE_RATIO and percentage:
        label = f"{percentage}%"
    elif mode == SLICE_MODE_WHOLE and (count or stored_mode):
        label = "Full GPU"
    else:
        return None
    return _GPUAllocation(
        mode, percentage if mode == SLICE_MODE_RATIO else 0, max(1, count), label
    )


def _format_gpu_allocations(allocations: Set[_GPUAllocation]) -> Optional[str]:
    return (
        " / ".join(
            f"{a.label} × {a.card_count}" if a.card_count > 1 else a.label
            for a in sorted(allocations)
        )
        or None
    )


def _allocation_group_filter(columns, keys):
    # A grouping key can contain a NULL sku or resource id on historical rows.
    # SQL tuple membership only matches keys whose components are all non-NULL.
    complete = [key for key in keys if None not in key]
    nullable = [key for key in keys if None in key]
    return or_(
        tuple_(*columns).in_(complete),
        *(
            and_(*(col == value for col, value in zip(columns, key)))
            for key in nullable
        ),
    )


async def _attach_gpu_allocations(session, source: Select, rows, items: List[dict]):
    """Read allocation facts for the returned groups inside the same scope."""
    group_columns = tuple(source.selected_columns)[: -len(_GPU_ALLOCATION_FIELDS)]
    row_keys = [
        tuple(getattr(row, col.key, None) for col in group_columns) for row in rows
    ]
    labels = {key: set() for key in row_keys}
    selected = list(labels)
    # Bound the number of group keys sent to SQL even for unpaginated requests.
    batch_size = 250
    for start in range(0, len(selected), batch_size):
        batch = selected[start : start + batch_size]
        statement = source.where(_allocation_group_filter(group_columns, batch))
        result = await session.stream(statement.execution_options(yield_per=batch_size))
        try:
            async for row in result:
                allocation = _gpu_allocation(row)
                if allocation:
                    labels[row[: len(group_columns)]].add(allocation)
        finally:
            await result.close()

    for key, item in zip(row_keys, items):
        item["gpu_allocation"] = _format_gpu_allocations(labels[key])


@dataclass
class ResourceBreakdownQuery:
    """The statements behind one resource-breakdown request.

    Mirrors ``BreakdownQuery`` on the token side: built once by
    :func:`_build_resource_breakdown_statement` and shared by the JSON routes
    and the streaming export routes, so scope resolution and the permission
    gate exist in exactly one place. ``items_statement`` is ordered but not
    paginated — slicing belongs to the caller.
    """

    summary_statement: Any
    items_statement: Any
    count_statement: Any
    metric_keys: List[str]
    carries_creator: bool
    carries_organization: bool
    effective_scope: str
    gpu_allocation_source: Optional[Select]

    @property
    def includes_gpu_allocation(self) -> bool:
        return self.gpu_allocation_source is not None


def _resource_breakdown_sort_keys(request, metric_keys: List[str]) -> List[str]:
    requested = request.order_by if request.order_by in metric_keys else None
    # A valid metric takes precedence over the chart's default date order.
    keys = ["group_date"] if "date" in request.group_by and requested is None else []
    metric = requested or next(iter(metric_keys), None)
    if metric is not None:
        keys.append(metric)
    return keys


async def _build_resource_breakdown_statement(  # noqa: C901
    session,
    *,
    user,
    ctx,
    request: ResourceBreakdownRequest,
    base_filter,
    metric_keys: List[str],
    join_instances: bool = True,
    join_volumes: bool = True,
    strict_scope: bool = False,
    include_gpu_allocation: bool = False,
) -> ResourceBreakdownQuery:
    """Resolve scope, check permission and build the breakdown statements.

    ``strict_scope`` makes an unauthorized ``all`` a 403 instead of a silent
    downgrade to ``self``. The export path sets it only when the caller
    explicitly asked for platform-wide data — see the token-side
    ``_build_breakdown_statement`` for the full reasoning.
    """
    effective_scope = _resolve_effective_scope(user, ctx, request.scope)
    if (
        strict_scope
        and request.scope == USAGE_SCOPE_ALL
        and effective_scope != USAGE_SCOPE_ALL
    ):
        raise ForbiddenException(message="No permission to export platform-wide usage")
    _check_resource_permission(user, ctx, request, effective_scope)
    metrics = _metric_columns()
    metric_keys = [k for k in metric_keys if k in metrics]

    # Expand any user-group filter to its direct USER members before building
    # the query so the (sync) scope application can apply a plain creator_id
    # membership.
    group_member_ids = None
    if request.user_group_ids:
        group_member_ids = await _group_member_user_ids(session, request.user_group_ids)

    resource_ids = (request.instance_ids or []) + (request.volume_ids or [])
    base = select().select_from(MeteredUsage)
    base = _apply_scope(
        base,
        user=user,
        ctx=ctx,
        scope=effective_scope,
        base_filter=base_filter,
        creator_ids=request.creator_ids,
        resource_ids=resource_ids or None,
        organization_ids=request.organization_ids,
        group_member_ids=group_member_ids,
    )
    base = _bucket_in_range(base, request.start_date, request.end_date)
    scoped_usage = base

    # "resources" = Active Instances/Volumes, so it must EXCLUDE rows whose
    # resource was since deleted (metered_usage keeps deleted rows for the record,
    # but the UI counts only live ones). LEFT JOIN the source tables on the
    # resource_id — type-qualified so the instance/volume id spaces don't cross —
    # and count only ids that still resolve. Usage metrics (gpu_hours, …) keep
    # summing every row, deleted or not. The 1:1 join (id PK) doesn't fan rows.
    #
    # Only join the table(s) the endpoint can actually return: the GPU tab never
    # has PV rows and vice versa, so a single-resource endpoint skips the dead
    # join (the resource breakdown spans both and keeps both). Avoids a join the
    # planner may not always elide.
    live_conds = []
    if join_instances:
        base = base.join(
            GPUInstance,
            and_(
                GPUInstance.id == MeteredUsage.resource_id,
                MeteredUsage.resource_type.in_(
                    [RESOURCE_TYPE_GPU_INSTANCE, RESOURCE_TYPE_CPU_INSTANCE]
                ),
            ),
            isouter=True,
        )
        live_conds.append(GPUInstance.id.isnot(None))
    if join_volumes:
        base = base.join(
            GPUInstancePersistentVolume,
            and_(
                GPUInstancePersistentVolume.id == MeteredUsage.resource_id,
                MeteredUsage.resource_type == RESOURCE_TYPE_PERSISTENT_VOLUME,
            ),
            isouter=True,
        )
        live_conds.append(GPUInstancePersistentVolume.id.isnot(None))
    active_resource_id = case(
        (or_(*live_conds), MeteredUsage.resource_id),
        else_=None,
    )

    # summary row (no grouping)
    summary_cols = [metrics[k].label(k) for k in metric_keys]
    summary_cols += [
        func.count(func.distinct(active_resource_id)).label("resources"),
        func.count(func.distinct(MeteredUsage.creator_id)).label("active_users"),
    ]
    summary_statement = base.with_only_columns(*summary_cols)

    # Combine each grouping dimension left-to-right (e.g. ["date",
    # "instance_type"] → one (date, sku) row per bucket per group). Only "date"
    # is ever paired with another dimension, so the labels (group_date vs
    # group_key/group_id) don't clash.
    select_cols: List[Any] = []
    group_cols: List[Any] = []
    for gb in request.group_by:
        sc, gc = _group_columns(gb, session, request.granularity)
        select_cols.extend(sc)
        group_cols.extend(gc)
    agg_cols = [metrics[k].label(k) for k in metric_keys]
    agg_cols += [
        func.count(func.distinct(active_resource_id)).label("resources"),
        func.count(func.distinct(MeteredUsage.creator_id)).label("active_users"),
        func.max(MeteredUsage.bucket_start).label("last_active"),
        # One sku per resource — carry it so per-instance / per-volume rows can
        # show their Instance Type / Storage Type even when grouped by resource.
        func.max(MeteredUsage.sku).label("sku"),
        # ``sku`` is an opaque ``sha1:`` hash for instances, so it cannot be a
        # label. These two carry the readable name and the cross-cluster
        # definition id alongside it, on the same MAX-per-resource basis.
        #
        # Exact for the ``instance_type`` grouping, whose group IS one
        # ``(sku, sku_count)``. For a per-INSTANCE grouping it is not: one
        # instance can hold several shapes, and MAX over a hash picks a
        # lexicographic winner unrelated to the shape ``dimensions`` describes —
        # so ``_enrich_items`` re-reads all three off the representative row and
        # overwrites them there. On a coarser grouping (``date`` alone) the group
        # spans many resources and none of the three is meaningful, which is why
        # no caller reads them on those rows.
        func.max(MeteredUsage.instance_type_name).label("instance_type_name"),
        func.max(MeteredUsage.definition_snapshot).label("definition_snapshot"),
    ]
    # Carry the owner only when a per-entity dimension is grouped on: one
    # instance/volume is created by a single principal, so within such a group
    # ``creator_id`` / ``creator_name`` are constant and MAX collapses to that
    # one row's pair (same trick as ``sku``). For coarser groupings (``date``,
    # ``instance_type``, ``type``/``sku``, ``resource_type``) a single group
    # spans many creators, and taking MAX of id and name *independently* would
    # pair one user's id with another's name — so those groupings omit the
    # fields entirely rather than emit a mismatched owner. ``user`` grouping
    # already carries the creator as the group key/id, so it doesn't need them.
    carries_creator = any(gb in ("instance", "volume") for gb in request.group_by)
    if carries_creator:
        agg_cols += [
            func.max(MeteredUsage.creator_id).label("creator_id"),
            func.max(MeteredUsage.creator_name).label("creator_name"),
        ]
    # Organization grouping is by consumer_principal_id only; carry the
    # consumer name / kind snapshot (MAX picks up whichever rows have it —
    # pre-upgrade rows are NULL) so a deleted Org keeps its name and personal
    # (USER) rows are taggable, resolved in ``_enrich_items``.
    if "organization" in request.group_by:
        agg_cols += [
            func.max(MeteredUsage.consumer_name).label("org_name"),
            func.max(MeteredUsage.consumer_principal_kind).label("org_kind"),
        ]
    # The organization an entity BELONGS TO, carried as an attribute of the row
    # rather than as a grouping key — exactly like the creator above, and safe
    # for exactly the same reason: an instance or volume has one consumer, so
    # MAX collapses to that one row's values and the three stay consistent with
    # each other. Coarser groupings span many consumers and get nothing.
    #
    # Only in the platform-wide "All" view: with an Org pinned, every row has
    # the same one and the columns would be three constants. Deciding that here
    # rather than letting the client ask keeps the file's shape server-owned —
    # and the client cannot know it anyway, since it is a property of the
    # caller's tenancy, not of the query.
    carries_organization = carries_creator and _is_platform_wide(user, ctx)
    if carries_organization:
        agg_cols += [
            func.max(MeteredUsage.consumer_principal_id).label("consumer_id"),
            func.max(MeteredUsage.consumer_name).label("consumer_name"),
            func.max(MeteredUsage.consumer_principal_kind).label("consumer_kind"),
        ]
    grouped = base.with_only_columns(*select_cols, *agg_cols).group_by(*group_cols)

    sort_columns = [
        grouped.selected_columns[key]
        for key in _resource_breakdown_sort_keys(request, metric_keys)
    ]
    grouped = grouped.order_by(
        *(desc(column) if request.descending else column for column in sort_columns)
    )

    return ResourceBreakdownQuery(
        summary_statement=summary_statement,
        items_statement=grouped,
        count_statement=select(func.count()).select_from(grouped.subquery()),
        metric_keys=metric_keys,
        carries_creator=carries_creator,
        carries_organization=carries_organization,
        effective_scope=effective_scope,
        # Project just the scalar facets: equal billed weights can describe
        # different allocations, while identical hourly snapshots need one row.
        # The metric and count queries do not select these facets.
        gpu_allocation_source=(
            scoped_usage.with_only_columns(
                *select_cols,
                *(
                    MeteredUsage.dimensions[field].as_string().label(field)
                    for field in _GPU_ALLOCATION_FIELDS
                ),
            )
            .where(MeteredUsage.resource_type == RESOURCE_TYPE_GPU_INSTANCE)
            .distinct()
            if include_gpu_allocation and supports_gpu_allocation(request.group_by)
            else None
        ),
    )


def _metrics_of(row, metric_keys: List[str]) -> Dict[str, Any]:
    out = {k: round(float(getattr(row, k, 0) or 0), 2) for k in metric_keys}
    out["resources"] = int(getattr(row, "resources", 0) or 0)
    out["active_users"] = int(getattr(row, "active_users", 0) or 0)
    return out


# The grouping columns a breakdown statement may or may not have selected.
_OPTIONAL_ROW_COLUMNS = (
    "group_date",
    "group_key",
    "group_id",
    "group_sku_count",
    "org_name",
    "consumer_id",
    "sku",
)


def _columns_present(row) -> Set[str]:
    """Which of the optional columns this statement selected.

    Answered once per batch rather than once per row, because it is a property
    of the STATEMENT. That matters more than it looks: a missing key on a
    SQLAlchemy Row goes through its exception machinery — ``_key_fallback``
    builds an error object that ``hasattr`` immediately discards — so five
    probes a row is over a million throwaway calls on a 100k-row export.

    Reads the result's own key map where there is one, and falls back to
    probing the attributes for row objects that have none (tests pass plain
    namespaces); either way the cost is paid once.
    """
    mapping = getattr(row, "_mapping", None)
    if mapping is not None:
        return set(mapping.keys())
    return {name for name in _OPTIONAL_ROW_COLUMNS if hasattr(row, name)}


def _rows_to_items(
    rows,
    *,
    request: ResourceBreakdownRequest,
    metric_keys: List[str],
    carries_creator: bool,
    aware_tz,
    fixed_tz,
) -> List[dict]:
    """Aggregated rows → breakdown items.

    Extracted so the streaming export builds items with the same code as the
    JSON route; the two must not diverge in what a row means.
    """
    items = []
    if not rows:
        return items
    present = _columns_present(rows[0])
    has_date = "group_date" in present
    has_key = "group_key" in present
    has_id = "group_id" in present
    has_sku_count = "group_sku_count" in present
    has_org = "org_name" in present
    has_consumer = "consumer_id" in present
    has_sku = "sku" in present

    for row in rows:
        item = {"metrics": _metrics_of(row, metric_keys)}
        # Carry whichever grouping columns this query selected — a compound
        # (date + dimension) trend row has both ``group_date`` and ``group_key``.
        if has_date:
            item["date"] = _localize_bucket(
                row.group_date, request.granularity, fixed_tz
            )
        if has_key:
            item["key"] = row.group_key
        if has_id:
            item["id"] = row.group_id
        # instance_type rows are grouped by (sku, sku_count). Carry sku_count as
        # a PUBLIC field: together with ``sku`` it is the row's full identity, and
        # a client keyed on the display label alone collides whenever one type
        # name appears twice (same definition on two clusters, or a whole-card row
        # next to a sliced row of the same type). Enrichment also uses it to fetch
        # the right per-shape representative for display.
        if has_sku_count:
            item["sku_count"] = row.group_sku_count
        # Organization grouping: carry the consumer name / kind snapshot for
        # ``_enrich_items`` (popped there once the display key is resolved).
        if has_org:
            item["_org_name"] = row.org_name
            item["_org_kind"] = getattr(row, "org_kind", None)
        # The consumer this entity belongs to. Carried under its own keys, not
        # the dimension's: when organization IS the grouping these are absent,
        # and mixing the two would leave "whose row is this" ambiguous.
        if has_consumer:
            item["organization_id"] = row.consumer_id
            item["_consumer_name"] = getattr(row, "consumer_name", None)
            item["_consumer_kind"] = getattr(row, "consumer_kind", None)
        item["sku"] = row.sku if has_sku else None
        # Readable label + cross-cluster definition id for the opaque sku above.
        # Set here for every grouping; ``_attach_dimensions`` (which runs after
        # this) overwrites them for the instance_type grouping, where they come
        # from the per-shape representative row instead.
        item["instance_type_name"] = getattr(row, "instance_type_name", None)
        item["definition_snapshot"] = getattr(row, "definition_snapshot", None)
        # Owner of the resource, present only for resource-dimension groupings
        # (see ``carries_creator``) so per-instance / per-volume (and
        # date+instance) rows show their creator without a ``user`` grouping.
        if carries_creator:
            item["creator_id"] = getattr(row, "creator_id", None)
            item["creator_name"] = getattr(row, "creator_name", None)
        # max(bucket_start) is a UTC instant → show it in the rollup tz, aware
        # (carries an offset) so the API is self-describing and the UI renders
        # the rollup wall clock via parseZone without re-converting.
        item["metrics"]["last_active"] = to_rollup_aware(
            getattr(row, "last_active", None), aware_tz
        )
        items.append(item)
    return items


async def _run_breakdown(
    session,
    *,
    user,
    ctx,
    request: ResourceBreakdownRequest,
    base_filter,
    metric_keys: List[str],
    join_instances: bool = True,
    join_volumes: bool = True,
    include_gpu_allocation: bool = False,
):
    query = await _build_resource_breakdown_statement(
        session,
        user=user,
        ctx=ctx,
        request=request,
        base_filter=base_filter,
        metric_keys=metric_keys,
        join_instances=join_instances,
        join_volumes=join_volumes,
        include_gpu_allocation=include_gpu_allocation,
    )
    metric_keys = query.metric_keys
    carries_creator = query.carries_creator
    grouped = query.items_statement
    summary_row = (await session.exec(query.summary_statement)).first()
    total = (await session.exec(query.count_statement)).first() or 0

    # No-pagination returns the whole series; ``total`` (bucket count) is known
    # here, so reject an over-large result before fetching its rows rather than
    # silently truncating (which would reintroduce the chart-gap bug).
    if request.page <= 0 and total > envs.USAGE_BREAKDOWN_MAX_NO_PAGINATION_ROWS:
        raise InvalidException(
            message=(
                f"Result set too large ({total} buckets, limit "
                f"{envs.USAGE_BREAKDOWN_MAX_NO_PAGINATION_ROWS}). Narrow the "
                "date range or add filters."
            )
        )

    # ``page <= 0`` is the project-wide "no pagination" sentinel (mirrors
    # ActiveRecordMixin.page_query): the trend chart needs every bucket, so an
    # order-by-metric page would drop low-usage (often most recent) buckets and
    # leave gaps. Replaces the old ``perPage=10000`` workaround on the client.
    if request.page > 0 and (request.page - 1) * request.perPage >= total:
        rows = []
    else:
        items_stmt = grouped
        if request.page > 0:
            items_stmt = items_stmt.offset((request.page - 1) * request.perPage).limit(
                request.perPage
            )
        rows = (await session.exec(items_stmt)).all()

    def metrics_of(row) -> Dict[str, Any]:
        return _metrics_of(row, metric_keys)

    # Resolve the rollup tz once per request (not per row): the DST-correct tz
    # for instants, plus the fixed-offset tz that labels the SQL-shifted buckets.
    aware_tz = resolve_rollup_tz()
    fixed_tz = rollup_fixed_tz()
    items = _rows_to_items(
        rows,
        request=request,
        metric_keys=metric_keys,
        carries_creator=carries_creator,
        aware_tz=aware_tz,
        fixed_tz=fixed_tz,
    )

    # Resolve display fields for the secondary dimension regardless of whether
    # a date axis is present — a grouped trend (["date", <dim>]) needs them too,
    # else e.g. instance_type series carry the raw flavor slug instead of the
    # pretty product name in the chart legend (#5700). ``granularity`` only
    # changes the time bucket, never the group_by tokens, so this is granularity
    # agnostic (hour/day/week/month all share the ["date", <dim>] shape).
    dims = [g for g in request.group_by if g != "date"]
    if dims:
        await _enrich_items(
            session,
            dims[0],
            items,
            _rollup_day_window(request.start_date, request.end_date),
            bucketed="date" in request.group_by,
        )
    if query.gpu_allocation_source is not None:
        await _attach_gpu_allocations(session, query.gpu_allocation_source, rows, items)

    return {
        "summary": metrics_of(summary_row) if summary_row is not None else {},
        "group_by": request.group_by,
        "pagination": Pagination(
            page=request.page,
            perPage=request.perPage,
            total=total,
            totalPage=(
                ceil(total / request.perPage)
                if request.page > 0 and total
                else (1 if total else 0)
            ),
        ),
        "items": items,
    }


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


# Metrics a tab meters, in file/column order. Shared by the JSON breakdown and
# the export so the two cannot drift: the export builds its columns from this
# list, so a metric present on one side only is a column the page shows and the
# file lacks (which is how ``unit_hours`` came to have an export title no sheet
# could use). ``[0]`` doubles as the default sort key.
_GPU_METRIC_KEYS = ["unit_hours", "gpu_hours", "instance_hours"]
_STORAGE_METRIC_KEYS = ["gb_days", "gb_hours"]


@router.post("/resource/breakdown")
async def resource_breakdown(
    session: SessionDep,
    user: CurrentUserDep,
    ctx: TenantContextDep,
    request: ResourceBreakdownRequest,
):
    return await _run_breakdown(
        session,
        user=user,
        ctx=ctx,
        request=request,
        base_filter=None,
        metric_keys=["unit_hours", "instance_hours", "gpu_hours", "gb_days"],
    )


@router.post("/gpu-instances/breakdown")
async def gpu_instances_breakdown(
    session: SessionDep,
    user: CurrentUserDep,
    ctx: TenantContextDep,
    request: ResourceBreakdownRequest,
):
    allowed = {"instance_type", "instance", "user", "date", "organization"}
    request.group_by = [g for g in request.group_by if g in allowed] or [
        "instance_type"
    ]
    return await _run_breakdown(
        session,
        user=user,
        ctx=ctx,
        request=request,
        base_filter=and_(
            MeteredUsage.meter_key == METER_INSTANCE_UPTIME,
            # CPU-only instances are metered as ``cpu_instance`` — the tab
            # shows both; they just contribute 0 to gpu_hours (see
            # _metric_columns).
            MeteredUsage.resource_type.in_(
                [RESOURCE_TYPE_GPU_INSTANCE, RESOURCE_TYPE_CPU_INSTANCE]
            ),
        ),
        metric_keys=_GPU_METRIC_KEYS,
        join_volumes=False,  # GPU rows never resolve against the PV table
        include_gpu_allocation=request.include_gpu_allocation,
    )


@router.post("/storage/breakdown")
async def storage_breakdown(
    session: SessionDep,
    user: CurrentUserDep,
    ctx: TenantContextDep,
    request: ResourceBreakdownRequest,
):
    allowed = {"type", "volume", "user", "date", "organization"}
    request.group_by = [g for g in request.group_by if g in allowed] or ["type"]
    return await _run_breakdown(
        session,
        user=user,
        ctx=ctx,
        request=request,
        base_filter=(MeteredUsage.meter_key == METER_STORAGE_CAPACITY),
        metric_keys=_STORAGE_METRIC_KEYS,
        join_instances=False,  # PV rows never resolve against the instance table
    )


class ResourceExportRequest(ResourceBreakdownRequest, UsageExportShape):
    """``/{gpu-instances,storage}/breakdown/export`` payload.

    Same filters as the breakdown request — the file and the table must come
    from one predicate — plus the export-only knobs, which come from
    :class:`UsageExportShape` so both exports enforce the same ones.
    ``group_by`` is narrowed to optional so the single-table and multi-table
    shapes stay mutually exclusive.
    """

    group_by: Optional[List[str]] = None

    def to_breakdown_request(self, sheet: UsageExportSheet) -> ResourceBreakdownRequest:
        # A sheet's ``sort_by`` is the token side's spelling of an order — a
        # metric key, optionally with a leading ``-`` for descending — which
        # this request pair keeps as two fields. Translated rather than
        # ignored, so a multi-sheet payload can order a date sheet and a
        # top-N sheet differently the way the other export can.
        order_by, descending = self.order_by, self.descending
        if sheet.sort_by:
            descending = sheet.sort_by.startswith("-")
            # ``removeprefix``, not ``lstrip``: the latter strips EVERY leading
            # dash, so a malformed "--x" would arrive as the key "x".
            order_by = sheet.sort_by.removeprefix("-")
        # ``page=-1``: an export is the whole result set by definition.
        return ResourceBreakdownRequest(
            **{
                **self.model_dump(
                    exclude={
                        "group_by",
                        "sheets",
                        "format",
                        "split",
                        "page",
                        "order_by",
                        "descending",
                    }
                ),
                "group_by": sheet.group_by,
                "order_by": order_by,
                "descending": descending,
                "page": -1,
            }
        )


async def _resolve_resource_export_sheets(
    session,
    user,
    ctx,
    request: ResourceExportRequest,
    *,
    base_filter,
    metric_keys: List[str],
    join_instances: bool,
    join_volumes: bool,
    allowed: Set[str],
    tolerate_forbidden: bool,
    include_gpu_allocation: bool = False,
) -> List[Tuple[UsageExportSheet, Optional[ResourceBreakdownQuery], Optional[str]]]:
    sheets = request.resolved_sheets()
    if len(sheets) > envs.USAGE_EXPORT_MAX_SHEETS:
        raise InvalidException(
            message=(
                f"Too many sheets ({len(sheets)}, limit "
                f"{envs.USAGE_EXPORT_MAX_SHEETS})."
            )
        )
    resolved = []
    for sheet in sheets:
        unsupported = [g for g in sheet.group_by if g not in allowed]
        if unsupported:
            raise InvalidException(
                message=(
                    f"Unsupported group_by for this export: "
                    f"{', '.join(unsupported)}"
                )
            )
        # At most one dimension besides ``date``. ``_group_columns`` labels
        # EVERY dimension's columns ``group_id`` / ``group_key``, so a second
        # one collides with the first and the row only ever carries one pair
        # (see the note there — only ``date`` was ever meant to be paired).
        # The JSON route survives that as a single ambiguous label; an export
        # cannot, because it spells the dimensions out into their own columns
        # and would fill "User" with the volume's name. Refuse rather than
        # write a file that states something untrue.
        dimensions = [g for g in sheet.group_by if g != "date"]
        if len(dimensions) > 1:
            raise InvalidException(
                message=(
                    "Only one grouping dimension (optionally with 'date') can "
                    f"be exported at a time; got: {', '.join(dimensions)}. "
                    "Export them as separate sheets instead."
                )
            )
        breakdown_request = request.to_breakdown_request(sheet)
        try:
            query = await _build_resource_breakdown_statement(
                session,
                user=user,
                ctx=ctx,
                request=breakdown_request,
                base_filter=base_filter,
                metric_keys=metric_keys,
                join_instances=join_instances,
                join_volumes=join_volumes,
                strict_scope=requested_platform_wide(request),
                include_gpu_allocation=include_gpu_allocation,
            )
        except ForbiddenException as exc:
            if not tolerate_forbidden:
                raise
            resolved.append((sheet, None, exc.message))
            continue
        resolved.append((sheet, query, None))
    return resolved


def _gpu_allocation_export_statement(query: ResourceBreakdownQuery, request):
    """Read the distinct allocations for each report group in the same cursor."""
    groups = query.items_statement.order_by(None).subquery("usage_groups")
    allocations = query.gpu_allocation_source.subquery("usage_allocations")
    keys = [key for key in allocations.c.keys() if key not in _GPU_ALLOCATION_FIELDS]
    nullable_key = "group_id" if "group_id" in keys else "group_key"
    left, right = groups.c[nullable_key], allocations.c[nullable_key]
    # Keep the NULL match an equality join, with a separate NULL check so a
    # real key equal to the fallback still cannot match a missing key.
    fallback = 0 if nullable_key == "group_id" else "<missing>"
    match = and_(
        *(groups.c[key] == allocations.c[key] for key in keys if key != nullable_key),
        func.coalesce(left, fallback) == func.coalesce(right, fallback),
        left.is_(None) == right.is_(None),
    )
    sort_columns = [
        groups.c[key]
        for key in _resource_breakdown_sort_keys(request, query.metric_keys)
    ]
    statement = (
        select(*groups.c, *(allocations.c[field] for field in _GPU_ALLOCATION_FIELDS))
        .select_from(groups.outerjoin(allocations, match))
        .order_by(
            *(
                desc(column) if request.descending else column
                for column in sort_columns
            ),
            # Keep a group's records contiguous even when report metrics tie.
            *(groups.c[key] for key in keys),
        )
    )
    return statement, keys


async def _resource_export_partitions(result, allocation_keys):
    """Fold adjacent allocation records into one output row per report group."""
    chunk_size = envs.USAGE_EXPORT_STREAM_CHUNK_ROWS
    if not allocation_keys:
        async for partition in result.partitions(chunk_size):
            yield partition, []
        return

    rows, allocations = [], []
    previous_row, previous_key = None, None
    labels: Set[_GPUAllocation] = set()
    async for partition in result.partitions(chunk_size):
        for row in partition:
            key = tuple(getattr(row, name, None) for name in allocation_keys)
            if key != previous_key:
                if previous_row is not None:
                    rows.append(previous_row)
                    allocations.append(_format_gpu_allocations(labels))
                    if len(rows) == chunk_size:
                        yield rows, allocations
                        rows, allocations = [], []
                previous_row, previous_key = row, key
                labels.clear()
            allocation = _gpu_allocation(row)
            if allocation:
                labels.add(allocation)

    if previous_row is not None:
        rows.append(previous_row)
        allocations.append(_format_gpu_allocations(labels))
        yield rows, allocations


def _build_resource_items_batch(
    partition,
    allocations,
    request: ResourceBreakdownRequest,
    metric_keys: List[str],
    carries_creator: bool,
    aware_tz,
    fixed_tz,
) -> List[dict]:
    items = _rows_to_items(
        partition,
        request=request,
        metric_keys=metric_keys,
        carries_creator=carries_creator,
        aware_tz=aware_tz,
        fixed_tz=fixed_tz,
    )
    for item, allocation in zip(items, allocations):
        item["gpu_allocation"] = allocation
    return items


def _build_resource_export_rows_batch(
    items: List[dict],
    group_by: List[str],
    metric_keys: List[str],
    granularity: str,
    carries_organization: bool,
    include_gpu_allocation: bool,
) -> List[List[Any]]:
    return [
        resource_export_row(
            item,
            group_by,
            metric_keys,
            granularity=granularity,
            carries_organization=carries_organization,
            include_gpu_allocation=include_gpu_allocation,
        )
        for item in items
    ]


async def _stream_resource_export_rows(
    session,
    query: ResourceBreakdownQuery,
    request: ResourceBreakdownRequest,
) -> AsyncIterator[List[Any]]:
    """Stream export rows off a server-side cursor, enriching per batch.

    Display names and deletion flags come from a second query, which cannot
    run on this connection while the cursor is open — so enrichment borrows a
    session of its own for the length of the stream. Memory stays bounded by
    the batch size instead of the result set.
    """
    aware_tz = resolve_rollup_tz()
    fixed_tz = rollup_fixed_tz()
    dims = [g for g in request.group_by if g != "date"]
    window = _rollup_day_window(request.start_date, request.end_date)

    @contextlib.asynccontextmanager
    async def _enricher():
        """One extra connection for the whole stream, not one per batch."""
        if not dims:
            yield None
            return
        async with async_session() as enrich_session:
            yield enrich_session

    # One cache for the whole stream. Without it every batch re-resolves the
    # same entities — see ``ExportEnrichmentCache``.
    cache = ExportEnrichmentCache()
    timer = ExportStageTimer()
    rows_out = 0
    batches = 0

    statement, allocation_keys = query.items_statement, []
    if query.includes_gpu_allocation:
        statement, allocation_keys = _gpu_allocation_export_statement(query, request)
    async with _enricher() as enrich_session:
        result = await _stream_result(session, statement)
        try:
            partitions = _resource_export_partitions(result, allocation_keys)
            while True:
                # Driven by hand rather than ``async for`` so the wait on the
                # cursor can be charged separately — and the FIRST wait charged
                # separately again. A GROUP BY ... ORDER BY cannot hand back one
                # row before it has produced and sorted them all, so the whole
                # cost of the aggregate lands on that first fetch; every later
                # one is just transferring an already-computed result. Two
                # numbers that behave completely differently, and summing them
                # hides the only one worth optimizing.
                with timer.stage("aggregate" if batches == 0 else "fetch"):
                    batch = await anext(partitions, None)
                if batch is None:
                    break
                partition, allocations = batch
                batch = None
                batches += 1
                with timer.stage("build"):
                    items = await asyncio.to_thread(
                        _build_resource_items_batch,
                        partition,
                        allocations,
                        request,
                        query.metric_keys,
                        query.carries_creator,
                        aware_tz,
                        fixed_tz,
                    )
                partition = None
                allocations = None
                if enrich_session is not None:
                    with timer.stage("enrich"):
                        # Same window the rows were aggregated over. Without it
                        # ``_attach_shapes`` would describe each instance's WHOLE
                        # history while its metrics cover the selected range —
                        # segment hours that do not add up to the row.
                        await _enrich_items(
                            enrich_session,
                            dims[0],
                            items,
                            window=window,
                            cache=cache,
                            bucketed="date" in request.group_by,
                        )
                with timer.stage("build"):
                    batch_rows = await asyncio.to_thread(
                        _build_resource_export_rows_batch,
                        items,
                        request.group_by,
                        query.metric_keys,
                        request.granularity,
                        query.carries_organization,
                        query.includes_gpu_allocation,
                    )
                items = None
                # Built first, then yielded, so formatting time is attributed
                # to ``build`` instead of disappearing into the suspension at
                # yield.
                for row in batch_rows:
                    rows_out += 1
                    yield row
                batch_rows = None
        finally:
            # Reached on the normal end of the stream and on an abandoned
            # download alike: the cursor is server-side, so leaving it open
            # holds a connection for as long as the pool takes to notice.
            await result.close()

    # A slow export is otherwise invisible: the request logs one 200 and the
    # duration of the whole download, with no way to tell an expensive
    # aggregate from expensive enrichment. Entity counts are the number that
    # explains enrichment — its cost tracks them, not row count.
    logger.info(
        "usage export streamed: group_by=%s rows=%d batches=%d "
        "entities=%d creators=%d dimensions=%d %s",
        ",".join(request.group_by),
        rows_out,
        batches,
        len(cache.entity_exists),
        len(cache.creator_exists),
        len(cache.dimensions),
        timer.summary(),
    )


async def _resource_export_response(
    session,
    user,
    ctx,
    request: ResourceExportRequest,
    *,
    base_filter,
    metric_keys: List[str],
    join_instances: bool,
    join_volumes: bool,
    allowed: Set[str],
    prefix: str,
    include_gpu_allocation: bool = False,
):
    sheets = await _resolve_resource_export_sheets(
        session,
        user,
        ctx,
        request,
        base_filter=base_filter,
        metric_keys=metric_keys,
        join_instances=join_instances,
        join_volumes=join_volumes,
        allowed=allowed,
        tolerate_forbidden=False,
        include_gpu_allocation=include_gpu_allocation,
    )

    # Size every sheet before a byte goes out: the status code is committed as
    # soon as streaming starts, so an over-limit sheet must fail here.
    totals: Dict[str, int] = {}
    over_limit = None
    sizing_started = time.monotonic()
    for sheet, query, _ in sheets:
        totals[sheet.key] = int(
            (await session.exec(query.count_statement)).first() or 0
        )
        if over_limit is None and totals[sheet.key] > envs.USAGE_EXPORT_MAX_ROWS:
            over_limit = (sheet, totals[sheet.key])

    # This counts rows of the same GROUP BY the stream is about to replay, so
    # the export pays for the aggregate TWICE and the user waits through this
    # one before the download even begins. It is also the cleanest measurement
    # available: no Python, no encoding, no network — a slow number here is
    # the query and nothing else.
    logger.info(
        "usage export sized: group_by=%s sheets=%d rows=%d count=%.1fs",
        ",".join(request.group_by or []),
        len(sheets),
        sum(totals.values()),
        time.monotonic() - sizing_started,
    )

    def plans() -> List[ExportSheetPlan]:
        """What each sheet writes — resolved only once a file will be written."""
        return [
            ExportSheetPlan(
                key=sheet.key,
                name=sheet.name,
                columns=build_resource_export_columns(
                    sheet.group_by,
                    query.metric_keys,
                    query.carries_organization,
                    include_gpu_allocation=query.includes_gpu_allocation,
                ),
                total=totals[sheet.key],
                rows=partial(
                    _stream_resource_export_rows,
                    session,
                    query,
                    request.to_breakdown_request(sheet),
                ),
            )
            for sheet, query, _ in sheets
        ]

    context = trailer_context(
        sheets[0][1].effective_scope, getattr(ctx, "current_principal_id", None)
    )

    if over_limit is not None:
        # Splitting works for any grouping — parts are row slices, not date
        # ranges — so there is no "cannot be split" branch.
        if request.split == USAGE_EXPORT_SPLIT_AUTO:
            return split_export_response(
                plans(),
                request=request,
                prefix=prefix,
                context=context,
                limit=envs.USAGE_EXPORT_MAX_ROWS,
                export_format=request.format,
            )
        sheet, total = over_limit
        members = sum(export_split_plan(totals, envs.USAGE_EXPORT_MAX_ROWS).values())
        raise export_too_large(
            request,
            sheet.key,
            total,
            envs.USAGE_EXPORT_MAX_ROWS,
            split_parts=(
                members if members <= envs.USAGE_EXPORT_MAX_SPLIT_MEMBERS else None
            ),
        )

    return await export_response(
        plans(),
        request=request,
        prefix=prefix,
        export_format=effective_export_format(request.format, totals.values()),
        context=context,
    )


async def _resource_export_estimate(
    session, user, ctx, request: ResourceExportRequest, **kwargs
) -> UsageExportEstimateResponse:
    sheets = await _resolve_resource_export_sheets(
        session, user, ctx, request, tolerate_forbidden=True, **kwargs
    )
    estimates = []
    total = 0
    for sheet, query, reason in sheets:
        if query is None:
            estimates.append(
                UsageExportSheetEstimate(
                    key=sheet.key,
                    name=sheet.name,
                    total=0,
                    available=False,
                    reason=reason,
                )
            )
            continue
        sheet_total = int((await session.exec(query.count_statement)).first() or 0)
        total += sheet_total
        estimates.append(
            UsageExportSheetEstimate(
                key=sheet.key,
                name=sheet.name,
                total=sheet_total,
                columns=export_columns_payload(
                    resource_export_column_keys(
                        sheet.group_by,
                        query.metric_keys,
                        query.carries_organization,
                        include_gpu_allocation=query.includes_gpu_allocation,
                    ),
                    build_resource_export_columns(
                        sheet.group_by,
                        query.metric_keys,
                        query.carries_organization,
                        include_gpu_allocation=query.includes_gpu_allocation,
                    ),
                ),
            )
        )
    # Same assembly as the token estimate, so the two dialogs offer the same
    # remedies for the same numbers.
    return build_export_estimate(request, estimates, total)


_GPU_EXPORT_KWARGS = dict(
    base_filter=and_(
        MeteredUsage.meter_key == METER_INSTANCE_UPTIME,
        MeteredUsage.resource_type.in_(
            [RESOURCE_TYPE_GPU_INSTANCE, RESOURCE_TYPE_CPU_INSTANCE]
        ),
    ),
    metric_keys=_GPU_METRIC_KEYS,
    join_instances=True,
    join_volumes=False,
    allowed={"instance_type", "instance", "user", "date", "organization"},
    include_gpu_allocation=True,
)

_STORAGE_EXPORT_KWARGS = dict(
    base_filter=(MeteredUsage.meter_key == METER_STORAGE_CAPACITY),
    metric_keys=_STORAGE_METRIC_KEYS,
    join_instances=False,
    join_volumes=True,
    allowed={"type", "volume", "user", "date", "organization"},
)


@router.post("/gpu-instances/breakdown/export")
async def export_gpu_instances_breakdown(
    session: SessionDep,
    user: CurrentUserDep,
    ctx: TenantContextDep,
    request: ResourceExportRequest,
):
    return await _resource_export_response(
        session, user, ctx, request, prefix="gpu-instances", **_GPU_EXPORT_KWARGS
    )


@router.post(
    "/gpu-instances/breakdown/export/estimate",
    response_model=UsageExportEstimateResponse,
)
async def estimate_gpu_instances_breakdown_export(
    session: SessionDep,
    user: CurrentUserDep,
    ctx: TenantContextDep,
    request: ResourceExportRequest,
):
    return await _resource_export_estimate(
        session, user, ctx, request, **_GPU_EXPORT_KWARGS
    )


@router.post("/storage/breakdown/export")
async def export_storage_breakdown(
    session: SessionDep,
    user: CurrentUserDep,
    ctx: TenantContextDep,
    request: ResourceExportRequest,
):
    return await _resource_export_response(
        session, user, ctx, request, prefix="storage", **_STORAGE_EXPORT_KWARGS
    )


@router.post(
    "/storage/breakdown/export/estimate",
    response_model=UsageExportEstimateResponse,
)
async def estimate_storage_breakdown_export(
    session: SessionDep,
    user: CurrentUserDep,
    ctx: TenantContextDep,
    request: ResourceExportRequest,
):
    return await _resource_export_estimate(
        session, user, ctx, request, **_STORAGE_EXPORT_KWARGS
    )


def _validate_query_date_range(
    start_date: Optional[date], end_date: Optional[date]
) -> None:
    """Validate GET dates after authorizing filters so forbidden filters return 403.

    POST validates dates with the request body, before handler-level filter checks.
    """
    if error := usage_date_range_error(start_date, end_date):
        raise InvalidException(message=error)


@router.get("/summary")
async def usage_summary(
    session: SessionDep,
    user: CurrentUserDep,
    ctx: TenantContextDep,
    start_date: date,
    end_date: date,
    scope: str = USAGE_SCOPE_ALL,
    creator_ids: Optional[str] = None,
    organization_ids: Optional[str] = None,
    user_group_ids: Optional[str] = None,
    exclude_operations: Optional[str] = None,
):
    effective_scope = _resolve_effective_scope(user, ctx, scope)
    org_id = ctx.current_principal_id if ctx is not None else None
    creator_id_list = _parse_id_csv(creator_ids)
    organization_id_list = _parse_id_csv(organization_ids)
    user_group_id_list = _parse_id_csv(user_group_ids)
    _check_resource_filter_permission(
        user,
        ctx,
        effective_scope,
        organization_ids=organization_id_list,
        user_group_ids=user_group_id_list,
    )
    _validate_query_date_range(start_date, end_date)
    group_member_ids = None
    if user_group_id_list:
        group_member_ids = await _group_member_user_ids(session, user_group_id_list)

    # metered_usage side (instances + storage)
    mu = select().select_from(MeteredUsage)
    mu = _apply_scope(
        mu,
        user=user,
        ctx=ctx,
        scope=effective_scope,
        creator_ids=creator_id_list,
        organization_ids=organization_id_list,
        group_member_ids=group_member_ids,
    )
    mu = _bucket_in_range(mu, start_date, end_date)
    metrics = _metric_columns()
    mu_row = (
        await session.exec(
            mu.with_only_columns(
                metrics["instance_hours"].label("instance_hours"),
                metrics["gpu_hours"].label("gpu_hours"),
                # The billed quantity, and the only compute figure here that
                # counts CPU instances — ``gpu_hours`` is 0 for every one of
                # them, so a CPU-only deployment had a ~0 compute headline.
                metrics["unit_hours"].label("unit_hours"),
                metrics["gb_days"].label("gb_days"),
                func.count(func.distinct(MeteredUsage.creator_id)).label(
                    "active_users"
                ),
            )
        )
    ).first()

    # token side (model_usages) — scoped by consumer_principal_id. The user
    # filter maps onto the token consumer (model_usages.user_id) so the Tokens
    # headline narrows in lockstep with the compute/storage figures.
    tu = select().select_from(ModelUsage)
    if effective_scope == USAGE_SCOPE_SELF:
        tu = tu.where(ModelUsage.user_id == user.id)
    if org_id is not None:
        tu = tu.where(ModelUsage.consumer_principal_id == org_id)
    if creator_id_list:
        tu = tu.where(ModelUsage.user_id.in_(creator_id_list))
    if organization_id_list:
        tu = tu.where(ModelUsage.consumer_principal_id.in_(organization_id_list))
    if group_member_ids is not None:
        tu = tu.where(ModelUsage.user_id.in_(group_member_ids))
    if exclude_operations:
        excluded_ops: List[OperationEnum] = []
        for raw_op in exclude_operations.split(","):
            raw_op = raw_op.strip()
            if not raw_op:
                continue
            try:
                excluded_ops.append(OperationEnum(raw_op))
            except ValueError as exc:
                raise InvalidException(
                    message=f"Invalid exclude_operations value: {raw_op}"
                ) from exc
        if excluded_ops:
            tu = tu.where(
                or_(
                    ModelUsage.operation.is_(None),
                    ModelUsage.operation.notin_(excluded_ops),
                )
            )
    tu = tu.where(ModelUsage.date >= start_date).where(ModelUsage.date <= end_date)
    tu_row = (
        await session.exec(
            tu.with_only_columns(
                func.coalesce(func.sum(ModelUsage.prompt_token_count), 0).label(
                    "input_tokens"
                ),
                func.coalesce(func.sum(ModelUsage.completion_token_count), 0).label(
                    "output_tokens"
                ),
                func.count(func.distinct(ModelUsage.user_id)).label(
                    "token_active_users"
                ),
            )
        )
    ).first()

    input_tokens = int(getattr(tu_row, "input_tokens", 0) or 0)
    output_tokens = int(getattr(tu_row, "output_tokens", 0) or 0)

    return {
        # Input = prompt tokens, Output = completion tokens (cached is folded
        # into prompt). total = input + output.
        "total_tokens": input_tokens + output_tokens,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "token_active_users": int(getattr(tu_row, "token_active_users", 0) or 0),
        "gpu_hours": round(float(getattr(mu_row, "gpu_hours", 0) or 0), 2),
        "unit_hours": round(float(getattr(mu_row, "unit_hours", 0) or 0), 2),
        "instance_hours": round(float(getattr(mu_row, "instance_hours", 0) or 0), 2),
        "storage_gb_days": round(float(getattr(mu_row, "gb_days", 0) or 0), 2),
        "active_users": int(getattr(mu_row, "active_users", 0) or 0),
    }


def _phase_message_of(spec_snapshot) -> Optional[str]:
    """``status.phaseMessage`` from the event's spec snapshot — the detail behind
    a failure phase (the UI shows it as the event's error message). Reads both
    the snake / camel key since serialization differs by path."""
    if isinstance(spec_snapshot, str):
        # Some drivers / replay paths hand back the JSON column as a raw string.
        try:
            spec_snapshot = json.loads(spec_snapshot)
        except (ValueError, TypeError):
            return None
    if not isinstance(spec_snapshot, dict):
        return None
    status = spec_snapshot.get("status")
    if not isinstance(status, dict):
        return None
    return status.get("phase_message") or status.get("phaseMessage")


@router.get("/resource-events")
async def resource_events(  # noqa: C901
    session: SessionDep,
    user: CurrentUserDep,
    ctx: TenantContextDep,
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
    resource_type: Optional[str] = None,
    resource_name: Optional[str] = None,
    event_types: Optional[str] = None,
    scope: str = USAGE_SCOPE_ALL,
    creator_ids: Optional[str] = None,
    organization_ids: Optional[str] = None,
    user_group_ids: Optional[str] = None,
    page: Annotated[int, Query(ge=1)] = 1,
    perPage: Annotated[int, Query(ge=1, le=10000)] = 50,
):
    effective_scope = _resolve_effective_scope(user, ctx, scope)
    org_id = ctx.current_principal_id if ctx is not None else None
    creator_id_list = _parse_id_csv(creator_ids)
    organization_id_list = _parse_id_csv(organization_ids)
    user_group_id_list = _parse_id_csv(user_group_ids)
    _check_resource_filter_permission(
        user,
        ctx,
        effective_scope,
        organization_ids=organization_id_list,
        user_group_ids=user_group_id_list,
    )
    _validate_query_date_range(start_date, end_date)
    group_member_ids = None
    if user_group_id_list:
        group_member_ids = await _group_member_user_ids(session, user_group_id_list)
    # Comma-separated event types (e.g. "created,deleted"); the only emitted
    # types are created / deleted / phase_to_metered / phase_left_metered.
    event_type_list = (
        [e.strip() for e in event_types.split(",") if e.strip()]
        if event_types
        else None
    )

    stmt = select(ResourceEvent)
    if effective_scope == USAGE_SCOPE_SELF:
        stmt = stmt.where(ResourceEvent.creator_id == user.id)
    if org_id is not None:
        # Tenant scope follows the consumer, same as metered_usage.
        stmt = stmt.where(ResourceEvent.consumer_principal_id == org_id)
    if creator_id_list:
        stmt = stmt.where(ResourceEvent.creator_id.in_(creator_id_list))
    if organization_id_list:
        stmt = stmt.where(ResourceEvent.consumer_principal_id.in_(organization_id_list))
    if group_member_ids is not None:
        stmt = stmt.where(ResourceEvent.creator_id.in_(group_member_ids))
    if resource_type:
        stmt = stmt.where(ResourceEvent.resource_type == resource_type)
    if event_type_list:
        stmt = stmt.where(ResourceEvent.event_type.in_(event_type_list))
    if resource_name and resource_name.strip():
        # Case-insensitive substring ("fuzzy") match on the resource name —
        # func.lower(...) LIKE keeps it portable across PostgreSQL and MySQL.
        needle = f"%{resource_name.strip().lower()}%"
        stmt = stmt.where(func.lower(ResourceEvent.resource_name).like(needle))
    # Filter by the rollup-tz calendar day, matching how occurred_at is
    # displayed (and the breakdown buckets) — NOT the raw UTC day. Otherwise an
    # event at 2026-05-26 20:00 UTC, shown as 2026-05-27 04:00+08:00, would be
    # missed by a 2026-05-27 filter and wrongly returned by a 2026-05-26 one
    # (the #5523 cross-boundary bug). Half-open UTC window, no per-row cast.
    ev_start, ev_end = _rollup_day_window(start_date, end_date)
    if ev_start is not None:
        stmt = stmt.where(ResourceEvent.occurred_at >= ev_start)
    if ev_end is not None:
        stmt = stmt.where(ResourceEvent.occurred_at < ev_end)

    count_stmt = select(func.count()).select_from(stmt.subquery())
    total = (await session.exec(count_stmt)).first() or 0

    # An out-of-range page is empty even if its offset exceeds the SQL integer range.
    offset = (page - 1) * perPage
    rows = []
    if offset < total:
        rows = (
            await session.exec(
                stmt.order_by(desc(ResourceEvent.occurred_at))
                .offset(offset)
                .limit(perPage)
            )
        ).all()

    aware_tz = resolve_rollup_tz()  # resolved once, not per row
    return {
        "pagination": Pagination(
            page=page,
            perPage=perPage,
            total=total,
            totalPage=ceil(total / perPage) if total else 0,
        ),
        "items": [
            {
                "id": r.id,
                # Show the event instant in the rollup tz, aware (carries an
                # offset) so the API is self-describing and the UI renders the
                # rollup wall clock via parseZone without re-converting.
                "occurred_at": to_rollup_aware(r.occurred_at, aware_tz),
                "resource_type": r.resource_type,
                "resource_id": r.resource_id,
                "resource_name": r.resource_name,
                "event_type": r.event_type,
                "event_message": r.event_message,
                "phase": r.phase,
                "phase_message": _phase_message_of(r.spec_snapshot),
                "creator_id": r.creator_id,
                "creator_name": r.creator_name,
            }
            for r in rows
        ],
    }


async def _creator_name_snapshots(session, ids: Set[int]) -> Dict[int, str]:
    """Login-name snapshot per creator id, for creators whose principal row is
    gone.

    Unions the ``creator_name`` snapshots on ``metered_usage`` and
    ``resource_events`` — mirroring the id union that builds the creator set —
    and keeps any one non-null value per id. These snapshots are login names
    (resolved from ``Principal.name`` at event time), so the fallback stays
    consistent with the live-resolved labels.
    """
    if not ids:
        return {}
    out: Dict[int, str] = {}
    for col_id, col_name in (
        (MeteredUsage.creator_id, MeteredUsage.creator_name),
        (ResourceEvent.creator_id, ResourceEvent.creator_name),
    ):
        rows = (
            await session.exec(
                select(col_id, col_name)
                .where(col_id.in_(ids), col_name.isnot(None))
                .distinct()
            )
        ).all()
        for cid, cname in rows:
            if cid is not None and cname and cid not in out:
                out[cid] = cname
    return out


@router.get("/resource/meta")
async def resource_meta(  # noqa: C901
    session: SessionDep,
    user: CurrentUserDep,
    ctx: TenantContextDep,
    scope: str = USAGE_SCOPE_ALL,
):
    """Filter dropdown source for the resource tabs:

    * ``creators`` — distinct creators (principals) in the caller's scope, union
      of ``metered_usage`` (metered rollups) and ``resource_events`` (lifecycle
      log superset). Drives the "filter by user" select on every tab.
    * ``instances`` / ``volumes`` — distinct resources in scope (id + snapshot
      name), driving the per-entity select on the GPU Instances / Storage tabs.

    Mirrors the Tokens tab's ``/usage/meta`` filter lists."""
    effective_scope = _resolve_effective_scope(user, ctx, scope)
    org_id = ctx.current_principal_id if ctx is not None else None

    def _scoped(stmt, creator_col, scope_col):
        if effective_scope == USAGE_SCOPE_SELF:
            stmt = stmt.where(creator_col == user.id)
        if org_id is not None:
            # Tenant scope = consumer_principal_id.
            stmt = stmt.where(scope_col == org_id)
        return stmt

    async def _distinct_creators(creator_col, scope_col) -> Set[Optional[int]]:
        stmt = _scoped(
            select(creator_col).where(creator_col.isnot(None)).distinct(),
            creator_col,
            scope_col,
        )
        return set((await session.exec(stmt)).all())

    ids = await _distinct_creators(
        MeteredUsage.creator_id, MeteredUsage.consumer_principal_id
    )
    ids |= await _distinct_creators(
        ResourceEvent.creator_id, ResourceEvent.consumer_principal_id
    )
    ids.discard(None)

    creators = []
    if ids:
        principals = (
            await session.exec(select(Principal).where(Principal.id.in_(ids)))
        ).all()
        # Login name (``name``), not ``display_name`` — keeps the resource
        # filter consistent with the breakdown labels and the Tokens tab.
        name_by_id = {p.id: p.name for p in principals}
        # Snapshot login-name fallback for creators whose principal is gone,
        # so a since-deleted user still shows their name instead of a bare id
        # (the breakdown does the same via the ``creator_name`` snapshot).
        snapshot_by_id = await _creator_name_snapshots(session, ids - set(name_by_id))
        # A creator id that no longer resolves to a principal was deleted —
        # flag it so the filter shows a "(Deleted)" tag (same as the Tokens tab).
        creators = [
            {
                "id": cid,
                "label": name_by_id.get(cid)
                or snapshot_by_id.get(cid)
                or f"User {cid}",
                "deleted": cid not in name_by_id,
            }
            for cid in ids
        ]
        creators.sort(key=lambda c: (c["label"] or "").lower())

    # Distinct resources of one type — id + latest snapshot name. metered_usage
    # snapshots the name, so deleted resources still resolve a label; flag the
    # ones no longer live (not in the source table) so the filter can tag them.
    async def _resources(
        resource_types: List[str],
        model: Type[Union[GPUInstance, GPUInstancePersistentVolume]],
    ) -> List[Dict[str, Any]]:
        stmt = _scoped(
            select(
                MeteredUsage.resource_id,
                func.max(MeteredUsage.resource_name).label("name"),
            )
            .where(MeteredUsage.resource_type.in_(resource_types))
            .where(MeteredUsage.resource_id.isnot(None))
            .group_by(MeteredUsage.resource_id),
            MeteredUsage.creator_id,
            MeteredUsage.consumer_principal_id,
        )
        rows = (await session.exec(stmt)).all()
        rids = [r.resource_id for r in rows]
        live: set[int] = set()
        if rids:
            live = set(
                (await session.exec(select(model.id).where(model.id.in_(rids)))).all()
            )
        out = [
            {
                "id": r.resource_id,
                "label": r.name or f"#{r.resource_id}",
                "deleted": r.resource_id not in live,
            }
            for r in rows
        ]
        out.sort(key=lambda x: (x["label"] or "").lower())
        return out

    instances = await _resources(
        [RESOURCE_TYPE_GPU_INSTANCE, RESOURCE_TYPE_CPU_INSTANCE], GPUInstance
    )
    volumes = await _resources(
        [RESOURCE_TYPE_PERSISTENT_VOLUME], GPUInstancePersistentVolume
    )

    # Organization + user-group filter sources — both are the cross-tenant
    # "All" view only: admin acting without a selected Org. A caller scoped to
    # a single Org (org owner, or admin with a pinned Org) sees neither, since
    # cross-Org grouping / group filtering is meaningless within one tenant
    # (mirrors the Tokens tab's /usage/meta gating).
    organizations: List[Dict[str, Any]] = []
    user_groups: List[Dict[str, Any]] = []
    if user.is_admin and org_id is None:
        groups = (
            await session.exec(
                select(Principal)
                .where(
                    Principal.kind == PrincipalType.GROUP,
                    Principal.deleted_at.is_(None),
                )
                .order_by(Principal.display_name, Principal.name)
            )
        ).all()
        user_groups = [
            {"id": g.id, "label": g.display_name or g.name or f"Group {g.id}"}
            for g in groups
            if not is_reserved_principal_name(g.name)
        ]
        # Platform-wide: no scope filter applies, so a plain distinct over
        # both sources yields every consumer Org that has usage.
        org_ids: Set[int] = set()
        for scope_col in (
            MeteredUsage.consumer_principal_id,
            ResourceEvent.consumer_principal_id,
        ):
            rows = (
                await session.exec(
                    select(scope_col).where(scope_col.isnot(None)).distinct()
                )
            ).all()
            org_ids |= set(rows)
        org_ids.discard(None)
        if org_ids:
            info = await _organization_info_by_id(session, org_ids)
            # Snapshot ``consumer_name`` per consumer id (from both sources) —
            # the fallback label for a since-deleted Org so it shows its real
            # name instead of a bare id, matching the breakdown table.
            snapshot_names: Dict[int, str] = {}
            for id_col, name_col in (
                (MeteredUsage.consumer_principal_id, MeteredUsage.consumer_name),
                (ResourceEvent.consumer_principal_id, ResourceEvent.consumer_name),
            ):
                rows = (
                    await session.exec(
                        select(id_col, func.max(name_col))
                        .where(id_col.in_(org_ids), name_col.isnot(None))
                        .group_by(id_col)
                    )
                ).all()
                for cid, nm in rows:
                    if cid is not None and nm:
                        snapshot_names.setdefault(cid, nm)
            organizations = [
                {
                    "id": oid,
                    "label": (info[oid][0] if oid in info else None)
                    or snapshot_names.get(oid)
                    or f"Org {oid}",
                    "deleted": oid not in info,
                    # ``kind`` (org / user / group) so the filter can tag a
                    # personal (USER) consumer, matching the breakdown table.
                    "kind": info[oid][1] if oid in info else None,
                }
                for oid in org_ids
            ]
            organizations.sort(key=lambda o: (o["label"] or "").lower())

    return {
        "creators": creators,
        "instances": instances,
        "volumes": volumes,
        "organizations": organizations,
        "user_groups": user_groups,
    }
