import asyncio
import contextlib
from dataclasses import dataclass
from functools import partial
import logging
import time
from datetime import date, datetime
from math import ceil
from typing import Annotated, Any, AsyncIterator, Dict, List, Optional

from fastapi import APIRouter, Query
from sqlalchemy import Date, Select, and_, asc, case, cast, desc
from sqlalchemy.ext.asyncio import AsyncSession as SAAsyncSession
from sqlmodel import func, or_, select

from gpustack import envs
from gpustack.api.exceptions import ForbiddenException, InvalidException
from gpustack.schemas.api_keys import ApiKey
from gpustack.schemas.model_routes import ModelRoute
from gpustack.schemas.audio import audio_ms_to_seconds
from gpustack.schemas.model_usage import ModelUsage, OperationEnum
from gpustack.schemas.videos import video_ms_to_seconds
from gpustack.schemas.users import User
from gpustack.schemas.principals import (
    OrgRole,
    Principal,
    PrincipalMembership,
    PrincipalType,
    is_reserved_principal_name,
)
from gpustack.schemas.usage import (
    USAGE_GRANULARITY_MONTH,
    USAGE_GRANULARITY_DAY,
    USAGE_GRANULARITY_WEEK,
    USAGE_GROUP_BY_API_KEY,
    USAGE_GROUP_BY_DATE,
    USAGE_GROUP_BY_OPERATION,
    USAGE_GROUP_BY_ORGANIZATION,
    USAGE_GROUP_BY_ROUTE,
    USAGE_GROUP_BY_USER,
    USAGE_GROUP_BYS,
    USAGE_SCOPE_ALL,
    USAGE_SCOPE_SELF,
    USAGE_METRIC_API_KEYS_USED,
    USAGE_METRIC_API_REQUESTS,
    USAGE_METRIC_AVG_TOKENS_PER_REQUEST,
    USAGE_METRIC_INPUT_CACHED_TOKENS,
    USAGE_METRIC_DATE,
    USAGE_METRIC_IMAGE_COUNT,
    USAGE_METRIC_IMAGE_PIXELS,
    USAGE_METRIC_VIDEO_COUNT,
    USAGE_METRIC_VIDEO_SECONDS,
    USAGE_METRIC_VIDEO_UNKNOWN_DURATION_REQUESTS,
    USAGE_METRIC_AUDIO_CHARACTERS,
    USAGE_METRIC_AUDIO_SECONDS,
    USAGE_METRIC_AUDIO_UNKNOWN_DURATION_REQUESTS,
    USAGE_METRIC_INPUT_TOKENS,
    USAGE_METRIC_LAST_ACTIVE,
    USAGE_METRIC_MODELS_CALLED,
    USAGE_METRIC_OUTPUT_TOKENS,
    USAGE_METRIC_TOTAL_TOKENS,
    USAGE_SORT_DESC,
    USAGE_EXPORT_SPLIT_AUTO,
    UsageBreakdownDateDimension,
    UsageBreakdownDimension,
    UsageBreakdownItem,
    UsageBreakdownOperationDimension,
    UsageBreakdownRequest,
    UsageBreakdownResponse,
    UsageExportEstimateResponse,
    UsageExportRequest,
    UsageExportSheetEstimate,
    UsageFilterItem,
    UsageFilterOption,
    UsageFilters,
    UsageIdentity,
    UsageIdentityCurrent,
    UsageIdentityValue,
    UsageMetaResponse,
    UsageOption,
    UsageSummary,
)
from gpustack.schemas.common import Pagination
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
from gpustack.utils.tabular_export import ExportStageTimer
from gpustack.utils.usage_export import (
    build_export_columns,
    export_column_keys,
    export_row,
)
from gpustack.utils.usage_snapshots import (
    format_usage_api_key_label,
    format_usage_date_label,
    format_usage_organization_label,
    format_usage_route_label,
    format_usage_user_label,
)

logger = logging.getLogger(__name__)

router = APIRouter()

# Names every file this router hands out (``usage_by_user_<dates>.csv``), so a
# download can be told from the resource tabs' at a glance.
EXPORT_FILE_PREFIX = "usage"

METRIC_OPTIONS = [
    UsageOption(key=USAGE_METRIC_INPUT_TOKENS, label="Input Tokens"),
    UsageOption(key=USAGE_METRIC_OUTPUT_TOKENS, label="Output Tokens"),
    UsageOption(key=USAGE_METRIC_INPUT_CACHED_TOKENS, label="Input Cached Tokens"),
    UsageOption(key=USAGE_METRIC_TOTAL_TOKENS, label="Total Tokens"),
    UsageOption(key=USAGE_METRIC_API_REQUESTS, label="API Requests"),
    UsageOption(key=USAGE_METRIC_IMAGE_COUNT, label="Images Generated"),
    UsageOption(key=USAGE_METRIC_IMAGE_PIXELS, label="Image Pixels"),
    UsageOption(key=USAGE_METRIC_VIDEO_COUNT, label="Videos Generated"),
    UsageOption(key=USAGE_METRIC_VIDEO_SECONDS, label="Video Seconds"),
    UsageOption(key=USAGE_METRIC_AUDIO_CHARACTERS, label="Audio Characters"),
    UsageOption(key=USAGE_METRIC_AUDIO_SECONDS, label="Audio Seconds"),
]

# Operations a caller can scope usage to. Labels follow the operation, not
# the endpoint: ``image_generation`` covers both generations and edits.
# ``domain`` partitions operations into ``tokens`` vs ``media`` so clients
# don't hardcode which operations belong to which Usage tab.
OPERATION_OPTIONS = [
    UsageOption(
        key=OperationEnum.CHAT_COMPLETION.value,
        label="Chat Completion",
        domain="tokens",
    ),
    UsageOption(
        key=OperationEnum.COMPLETION.value,
        label="Completion",
        domain="tokens",
    ),
    UsageOption(
        key=OperationEnum.EMBEDDING.value,
        label="Embedding",
        domain="tokens",
    ),
    UsageOption(
        key=OperationEnum.RERANK.value,
        label="Rerank",
        domain="tokens",
    ),
    UsageOption(
        key=OperationEnum.IMAGE_GENERATION.value,
        label="Image Generation",
        domain="media",
    ),
    UsageOption(
        key=OperationEnum.VIDEO_GENERATION.value,
        label="Video Generation",
        domain="media",
    ),
    UsageOption(
        key=OperationEnum.AUDIO_SPEECH.value,
        label="Text to Speech",
        domain="media",
    ),
    UsageOption(
        key=OperationEnum.AUDIO_TRANSCRIPTION.value,
        label="Speech to Text",
        domain="media",
    ),
]
_OPERATION_LABELS = {opt.key: opt.label for opt in OPERATION_OPTIONS}
GRANULARITY_OPTIONS = [
    UsageOption(key=USAGE_GRANULARITY_DAY, label="Day"),
    UsageOption(key=USAGE_GRANULARITY_WEEK, label="Week"),
    UsageOption(key=USAGE_GRANULARITY_MONTH, label="Month"),
]
SELF_GROUP_BY_OPTIONS = [
    UsageOption(key=USAGE_GROUP_BY_DATE, label="Date"),
    UsageOption(key=USAGE_GROUP_BY_API_KEY, label="API Key"),
    UsageOption(key=USAGE_GROUP_BY_ROUTE, label="Route"),
    UsageOption(key=USAGE_GROUP_BY_OPERATION, label="Operation"),
]
ADMIN_GROUP_BY_OPTIONS = [
    UsageOption(key=USAGE_GROUP_BY_DATE, label="Date"),
    UsageOption(key=USAGE_GROUP_BY_USER, label="User"),
    UsageOption(key=USAGE_GROUP_BY_API_KEY, label="API Key"),
    UsageOption(key=USAGE_GROUP_BY_ROUTE, label="Route"),
    UsageOption(key=USAGE_GROUP_BY_OPERATION, label="Operation"),
]


def _null_safe_column_filter(column, value: Any):
    if value is None:
        return column.is_(None)
    return column == value


def _metric_columns() -> Dict[str, Any]:
    return {
        USAGE_METRIC_INPUT_TOKENS: func.coalesce(
            func.sum(ModelUsage.prompt_token_count), 0
        ),
        USAGE_METRIC_OUTPUT_TOKENS: func.coalesce(
            func.sum(ModelUsage.completion_token_count), 0
        ),
        USAGE_METRIC_INPUT_CACHED_TOKENS: func.coalesce(
            func.sum(ModelUsage.prompt_cached_token_count), 0
        ),
        USAGE_METRIC_TOTAL_TOKENS: func.coalesce(
            func.sum(ModelUsage.prompt_token_count + ModelUsage.completion_token_count),
            0,
        ),
        USAGE_METRIC_API_REQUESTS: func.coalesce(func.sum(ModelUsage.request_count), 0),
        USAGE_METRIC_IMAGE_COUNT: func.coalesce(
            func.sum(
                case(
                    (
                        or_(
                            ModelUsage.operation == OperationEnum.IMAGE_GENERATION,
                            and_(
                                ModelUsage.operation.is_(None),
                                ModelUsage.output_duration_ms == 0,
                                ModelUsage.input_duration_ms == 0,
                                ModelUsage.input_characters == 0,
                            ),
                        ),
                        ModelUsage.media_count,
                    ),
                    else_=0,
                )
            ),
            0,
        ),
        USAGE_METRIC_IMAGE_PIXELS: func.coalesce(
            func.sum(
                case(
                    (
                        or_(
                            ModelUsage.operation == OperationEnum.IMAGE_GENERATION,
                            and_(
                                ModelUsage.operation.is_(None),
                                ModelUsage.output_duration_ms == 0,
                                ModelUsage.input_duration_ms == 0,
                                ModelUsage.input_characters == 0,
                            ),
                        ),
                        ModelUsage.media_pixels,
                    ),
                    else_=0,
                )
            ),
            0,
        ),
        USAGE_METRIC_VIDEO_COUNT: func.coalesce(
            func.sum(
                case(
                    (
                        ModelUsage.operation == OperationEnum.VIDEO_GENERATION,
                        ModelUsage.media_count,
                    ),
                    else_=0,
                )
            ),
            0,
        ),
        # Sort and aggregate directly on integer milliseconds; response mapping
        # converts to seconds (2 decimal places).
        USAGE_METRIC_VIDEO_SECONDS: func.coalesce(
            func.sum(
                case(
                    (
                        ModelUsage.operation == OperationEnum.VIDEO_GENERATION,
                        ModelUsage.output_duration_ms,
                    ),
                    else_=0,
                )
            ),
            0,
        ),
        USAGE_METRIC_VIDEO_UNKNOWN_DURATION_REQUESTS: func.coalesce(
            func.sum(
                case(
                    (
                        ModelUsage.operation == OperationEnum.VIDEO_GENERATION,
                        ModelUsage.unknown_duration_requests,
                    ),
                    else_=0,
                )
            ),
            0,
        ),
        USAGE_METRIC_AUDIO_CHARACTERS: func.coalesce(
            func.sum(
                case(
                    (
                        ModelUsage.operation == OperationEnum.AUDIO_SPEECH,
                        ModelUsage.input_characters,
                    ),
                    else_=0,
                )
            ),
            0,
        ),
        # Sort and aggregate directly on integer milliseconds; response mapping
        # converts to seconds (2 decimal places).
        USAGE_METRIC_AUDIO_SECONDS: func.coalesce(
            func.sum(
                case(
                    (
                        ModelUsage.operation == OperationEnum.AUDIO_TRANSCRIPTION,
                        ModelUsage.input_duration_ms,
                    ),
                    else_=0,
                )
            ),
            0,
        ),
        USAGE_METRIC_AUDIO_UNKNOWN_DURATION_REQUESTS: func.coalesce(
            func.sum(
                case(
                    (
                        ModelUsage.operation == OperationEnum.AUDIO_TRANSCRIPTION,
                        ModelUsage.unknown_duration_requests,
                    ),
                    else_=0,
                )
            ),
            0,
        ),
        # "Models called" counts distinct logical model endpoints — i.e.
        # distinct routes the caller hit. Untracked usage (NULL
        # ``model_route_id``) is dropped by COUNT(DISTINCT ...) and shows
        # up only as its own row in the route breakdown.
        USAGE_METRIC_MODELS_CALLED: func.count(
            func.distinct(ModelUsage.model_route_id)
        ),
    }


def _date_bucket_expression(session, granularity: str):
    if granularity == USAGE_GRANULARITY_DAY:
        return ModelUsage.date

    dialect = session.get_bind().dialect.name
    if granularity == USAGE_GRANULARITY_WEEK:
        if dialect == "postgresql":
            return cast(func.date_trunc("week", ModelUsage.date), Date)
        if dialect == "mysql":
            return func.subdate(ModelUsage.date, func.weekday(ModelUsage.date))
    if granularity == USAGE_GRANULARITY_MONTH:
        if dialect == "postgresql":
            return cast(func.date_trunc("month", ModelUsage.date), Date)
        if dialect == "mysql":
            return func.str_to_date(
                func.date_format(ModelUsage.date, "%Y-%m-01"), "%Y-%m-%d"
            )

    return ModelUsage.date


def _group_columns(group_by: str, *, date_bucket_expr=None):
    if group_by == USAGE_GROUP_BY_DATE:
        if date_bucket_expr is None:
            date_bucket_expr = ModelUsage.date
        return [date_bucket_expr.label("group_date")], [date_bucket_expr]
    if group_by == USAGE_GROUP_BY_USER:
        return [
            ModelUsage.user_name.label("group_user_name"),
            ModelUsage.user_id.label("group_user_id"),
        ], [ModelUsage.user_name, ModelUsage.user_id]
    if group_by == USAGE_GROUP_BY_ROUTE:
        return [
            ModelUsage.model_route_name.label("group_model_route_name"),
            ModelUsage.model_route_id.label("group_model_route_id"),
        ], [ModelUsage.model_route_name, ModelUsage.model_route_id]
    if group_by == USAGE_GROUP_BY_ORGANIZATION:
        # Group by the consumer principal id only. The display name / kind
        # snapshot (``consumer_name`` / ``consumer_principal_kind``) is added
        # as MAX() aggregates in the breakdown handler (so a mix of pre- and
        # post-upgrade rows for one Org still collapses to a single row), with
        # a live ``_organization_info_by_id`` fallback for pre-upgrade rows.
        return [
            ModelUsage.consumer_principal_id.label("group_organization_id"),
        ], [ModelUsage.consumer_principal_id]
    if group_by == USAGE_GROUP_BY_OPERATION:
        return [ModelUsage.operation.label("group_operation")], [ModelUsage.operation]
    return [
        ModelUsage.user_name.label("group_user_name"),
        ModelUsage.api_key_name.label("group_api_key_name"),
        ModelUsage.access_key.label("group_access_key"),
        ModelUsage.api_key_is_custom.label("group_api_key_is_custom"),
        ModelUsage.user_id.label("group_user_id"),
        ModelUsage.api_key_id.label("group_api_key_id"),
    ], [
        ModelUsage.user_name,
        ModelUsage.api_key_name,
        ModelUsage.access_key,
        ModelUsage.api_key_is_custom,
        ModelUsage.user_id,
        ModelUsage.api_key_id,
    ]


def _combined_group_columns(group_bys: List[str], *, date_bucket_expr=None):
    select_columns = []
    select_column_keys = set()
    group_columns = []
    group_column_keys = set()
    for group_by in group_bys:
        current_select_columns, current_group_columns = _group_columns(
            group_by, date_bucket_expr=date_bucket_expr
        )
        for column in current_select_columns:
            key = getattr(column, "key", None) or str(column)
            if key in select_column_keys:
                continue
            select_column_keys.add(key)
            select_columns.append(column)
        for column in current_group_columns:
            key = str(column)
            if key in group_column_keys:
                continue
            group_column_keys.add(key)
            group_columns.append(column)
    return select_columns, group_columns


def _row_identity(group_by: str, row: Any) -> UsageIdentity:
    if group_by == USAGE_GROUP_BY_USER:
        user_id = getattr(row, "group_user_id", None)
        return UsageIdentity(
            value=UsageIdentityValue(user_name=getattr(row, "group_user_name", None)),
            current=None if user_id is None else UsageIdentityCurrent(user_id=user_id),
        )
    if group_by == USAGE_GROUP_BY_ROUTE:
        route_id = getattr(row, "group_model_route_id", None)
        return UsageIdentity(
            value=UsageIdentityValue(
                route_name=getattr(row, "group_model_route_name", None)
            ),
            current=(
                None if route_id is None else UsageIdentityCurrent(route_id=route_id)
            ),
        )
    api_key_id = getattr(row, "group_api_key_id", None)
    current = None
    if api_key_id is not None:
        current = UsageIdentityCurrent(
            user_id=getattr(row, "group_user_id", None),
            api_key_id=api_key_id,
        )
    return UsageIdentity(
        value=UsageIdentityValue(
            user_name=getattr(row, "group_user_name", None),
            api_key_name=getattr(row, "group_api_key_name", None),
            access_key=getattr(row, "group_access_key", None),
            api_key_is_custom=getattr(row, "group_api_key_is_custom", None),
        ),
        current=current,
    )


def _row_date_dimension(row: Any, granularity: str) -> UsageBreakdownDateDimension:
    value = _coerce_date(row.group_date)
    return UsageBreakdownDateDimension(
        value=value, label=format_usage_date_label(value, granularity)
    )


def _coerce_date(value: Any) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        return date.fromisoformat(value[:10])
    return value


# Dimension → the model whose live row proves the referenced entity still
# exists. model_usages is now fully FK-less, so a deleted entity keeps its
# (dangling) id on the row; the read path checks existence here to tag such
# rows ``(Deleted)``. ``model_id`` / ``provider_id`` aren't listed — they have
# no display dimension.
_DIMENSION_ENTITY_MODEL = {
    USAGE_GROUP_BY_USER: Principal,
    USAGE_GROUP_BY_ROUTE: ModelRoute,
    USAGE_GROUP_BY_API_KEY: ApiKey,
}

# Dimension → the aggregated row attribute holding that entity's id, used to
# collect ids for the existence lookup in the breakdown handler.
_DIMENSION_ROW_ID_ATTR = {
    USAGE_GROUP_BY_USER: "group_user_id",
    USAGE_GROUP_BY_ROUTE: "group_model_route_id",
    USAGE_GROUP_BY_API_KEY: "group_api_key_id",
}


def _identity_entity_id(group_by: str, identity: UsageIdentity) -> Optional[int]:
    """The entity id this identity is keyed on (``None`` when unresolvable)."""
    current = identity.current
    if current is None:
        return None
    if group_by == USAGE_GROUP_BY_USER:
        return current.user_id
    if group_by == USAGE_GROUP_BY_ROUTE:
        return current.route_id
    return current.api_key_id


def _row_dimension(
    group_by: str, row: Any, existing_ids: Optional[set] = None
) -> UsageBreakdownDimension:
    if group_by == USAGE_GROUP_BY_API_KEY and not getattr(
        row, "group_api_key_name", None
    ):
        return UsageBreakdownDimension(
            identity=None,
            label="-",
            deleted=False,
        )
    # NULL route_id + NULL name collapses to "Untracked" — exclusively
    # pre-upgrade historical rollup rows once the ingest invariant (every
    # request carries model_route_id) is enforced. Marked deleted=False so the
    # bucket isn't tagged "(Deleted)" — its NULL has a structural cause, not a
    # reference loss.
    if (
        group_by == USAGE_GROUP_BY_ROUTE
        and getattr(row, "group_model_route_id", None) is None
        and not getattr(row, "group_model_route_name", None)
    ):
        return UsageBreakdownDimension(
            identity=None,
            label="Untracked",
            deleted=False,
        )
    identity = _row_identity(group_by, row)
    deleted = _identity_deleted(group_by, identity, existing_ids)
    return UsageBreakdownDimension(
        identity=identity,
        label=_identity_label(group_by, identity),
        deleted=deleted,
    )


def _is_platform_wide(user, ctx) -> bool:
    """Platform admin acting without a pinned Org — the cross-tenant view.

    The one context where the Organization dimension, the Organization filter
    and the per-row tenant attribute are meaningful: an Org owner scoped to
    their own Org would only ever see the one, so all three are hidden there.

    The resource routes have the identical helper.
    """
    # Read straight off the user: a defaulted lookup would answer "not an
    # admin" for a renamed or missing field, which is a permission decision
    # made by a typo.
    return bool(user.is_admin) and ctx.current_principal_id is None


def _row_org_dimension(
    row: Any, org_info_by_id: Optional[Dict[int, tuple]] = None
) -> UsageBreakdownDimension:
    # The consumer name / kind is snapshotted on the row (``consumer_name`` /
    # ``consumer_principal_kind``, carried as MAX() aggregates), so a deleted
    # Org keeps its real name and a personal (USER) row is taggable — parity
    # with the other dimensions. Pre-upgrade rows have no snapshot, so fall
    # back to the live lookup. Deletion is by live existence (the id-set
    # doubles as the existence check). A NULL consumer id is un-attributed
    # direct traffic (cookie-authed, no api_key) → "Untracked", not deleted.
    org_info_by_id = org_info_by_id or {}
    org_id = getattr(row, "group_organization_id", None)
    if org_id is None:
        return UsageBreakdownDimension(identity=None, label="Untracked", deleted=False)
    live = org_info_by_id.get(org_id)
    snapshot_name = getattr(row, "group_organization_name", None)
    snapshot_kind = getattr(row, "group_organization_kind", None)
    # Prefer the LIVE principal name so the label stays consistent across the
    # token / resource tabs and fresh on rename; fall back to the row snapshot
    # only when the principal is gone (hard-deleted) — the snapshot's sole
    # purpose. Standardized on ``name`` (slug), not display_name.
    name = (live[0] if live else None) or snapshot_name
    kind = (live[1] if live else None) or snapshot_kind
    return UsageBreakdownDimension(
        identity=UsageIdentity(
            value=UsageIdentityValue(organization_name=name, organization_kind=kind),
            current=UsageIdentityCurrent(organization_id=org_id),
        ),
        label=format_usage_organization_label(name),
        deleted=live is None,
    )


def _identity_deleted(
    group_by: str, identity: UsageIdentity, existing_ids: Optional[set] = None
) -> bool:
    # Every id column on model_usages is FK-less, so a deleted user / route /
    # api_key keeps its (now dangling) id on the row rather than nulling out.
    # Resolve deletion by live existence: gone if the id isn't among the
    # entities that still exist. ``existing_ids is None`` means the caller
    # didn't resolve existence, so fall back to the id-present heuristic. A
    # ``None`` id is a legacy SET NULL row whose parent is gone → deleted.
    entity_id = _identity_entity_id(group_by, identity)
    if entity_id is None:
        return True
    if existing_ids is None:
        return False
    return entity_id not in existing_ids


def _identity_label(group_by: str, identity: UsageIdentity) -> str:
    # Pure display name — deletion is carried by the ``deleted`` field and the
    # entity id by ``identity.current``. The client composes any "(Deleted)"
    # marker itself so it stays localizable and so row keys / de-duplication key
    # off the id rather than the (non-unique) name text.
    value = identity.value
    if group_by == USAGE_GROUP_BY_USER:
        return format_usage_user_label(value.user_name)
    if group_by == USAGE_GROUP_BY_ROUTE:
        return format_usage_route_label(value.route_name)
    return format_usage_api_key_label(
        user_name=value.user_name,
        api_key_name=value.api_key_name,
    )


# One ``IN (...)`` renders one bind parameter per id, and PostgreSQL's wire
# protocol caps a statement at 65535 of them. A breakdown grouped by a single
# entity dimension has as many distinct ids as it has rows, so a large export
# would sail past that ceiling and fail outright. Chunk well under it.
_ID_LOOKUP_CHUNK = 5000


def _id_chunks(ids) -> List[List[Any]]:
    unique = sorted({i for i in ids if i is not None})
    return [
        unique[start : start + _ID_LOOKUP_CHUNK]
        for start in range(0, len(unique), _ID_LOOKUP_CHUNK)
    ]


async def _existing_entity_ids(session, model, ids) -> set:
    """The subset of ``ids`` that still resolve to a live ``model`` row.

    model_usages ids are FK-less (kept on parent delete for attribution), so a
    gone entity no longer nulls out — the read path checks existence here to
    tag such rows ``(Deleted)`` while keeping them attributable / filterable.
    Existence is by raw id (no soft-delete filter), matching the old FK
    ``SET NULL`` behavior which only fired on hard delete.
    """
    existing: set = set()
    for chunk in _id_chunks(ids):
        rows = await _get_rows(session, select(model.id).where(model.id.in_(chunk)))
        existing.update(rows)
    return existing


async def _existing_ids_for_dimension(session, group_by: str, ids) -> Optional[set]:
    """Resolve which ``ids`` still exist for a display dimension, or ``None``
    for a dimension with no backing entity (e.g. date)."""
    model = _DIMENSION_ENTITY_MODEL.get(group_by)
    if model is None:
        return None
    return await _existing_entity_ids(session, model, ids)


async def _organization_info_by_id(session, ids) -> Dict[int, tuple]:
    """Map consumer-principal id → ``(name, kind)`` for live principals.

    Used as the fallback when a usage row carries no ``consumer_name`` snapshot
    (pre-upgrade rows) and to detect deletion: an id missing from the result is
    a gone principal → the caller tags the row ``(Deleted)``. Existence is by
    raw id (no soft-delete filter), matching the FK-less attribution contract
    on model_usages. ``kind`` is the ``PrincipalType`` value.
    """
    principals = []
    for chunk in _id_chunks(ids):
        principals.extend(
            await _get_rows(session, select(Principal).where(Principal.id.in_(chunk)))
        )
    # Use the principal ``name`` (the stable slug), NOT ``display_name`` — the
    # Organization breakdown is standardized on ``name`` so the token and
    # resource tabs stay consistent (resource snapshots ``name`` too).
    return {
        p.id: (
            p.name or "",
            p.kind.value if hasattr(p.kind, "value") else p.kind,
        )
        for p in principals
    }


async def _group_member_user_ids(session, group_ids) -> set:
    """Direct USER members of the given GROUP principals.

    Nested-group members are intentionally NOT expanded (see the product
    decision): a user-group filter resolves to the group's direct users
    only. An empty set (group with no user members) makes the caller match
    zero rows.
    """
    unique = {g for g in group_ids if g is not None}
    if not unique:
        return set()
    stmt = (
        select(PrincipalMembership.member_principal_id)
        .join(Principal, Principal.id == PrincipalMembership.member_principal_id)
        .where(
            PrincipalMembership.parent_principal_id.in_(unique),
            PrincipalMembership.deleted_at.is_(None),
            Principal.kind == PrincipalType.USER,
            Principal.deleted_at.is_(None),
        )
    )
    return set(await _get_rows(session, stmt))


def _user_filter_conditions(value: UsageIdentityValue, current: UsageIdentityCurrent):
    conditions = []
    if value.user_name is not None:
        conditions.append(
            _null_safe_column_filter(ModelUsage.user_name, value.user_name)
        )
    if current.user_id is not None:
        conditions.append(ModelUsage.user_id == current.user_id)
    else:
        conditions.append(ModelUsage.user_id.is_(None))
        if value.user_name is None:
            conditions.append(ModelUsage.user_name.is_(None))
    return conditions


def _route_filter_conditions(value: UsageIdentityValue, current: UsageIdentityCurrent):
    conditions = []
    if value.route_name is not None:
        conditions.append(
            _null_safe_column_filter(ModelUsage.model_route_name, value.route_name)
        )
    if current.route_id is not None:
        conditions.append(ModelUsage.model_route_id == current.route_id)
    else:
        conditions.append(ModelUsage.model_route_id.is_(None))
        if value.route_name is None:
            conditions.append(ModelUsage.model_route_name.is_(None))
    return conditions


def _default_filter_conditions(
    value: UsageIdentityValue, current: UsageIdentityCurrent
):
    conditions = []
    if value.user_name is not None:
        conditions.append(
            _null_safe_column_filter(ModelUsage.user_name, value.user_name)
        )
    if value.api_key_name is not None:
        conditions.append(
            _null_safe_column_filter(ModelUsage.api_key_name, value.api_key_name)
        )
    if value.access_key is not None:
        conditions.append(
            _null_safe_column_filter(ModelUsage.access_key, value.access_key)
        )
    if value.api_key_is_custom is not None:
        conditions.append(
            _null_safe_column_filter(
                ModelUsage.api_key_is_custom, value.api_key_is_custom
            )
        )
    if current.api_key_id is None:
        conditions.append(ModelUsage.api_key_id.is_(None))
    else:
        conditions.append(ModelUsage.api_key_id == current.api_key_id)
    if current.user_id is not None:
        conditions.append(ModelUsage.user_id == current.user_id)
    return conditions


def _filter_condition(group_by: str, item: UsageFilterItem):
    value = item.identity.value
    current = item.identity.current or UsageIdentityCurrent()
    if group_by == USAGE_GROUP_BY_USER:
        conditions = _user_filter_conditions(value, current)
    elif group_by == USAGE_GROUP_BY_ROUTE:
        conditions = _route_filter_conditions(value, current)
    elif group_by == USAGE_GROUP_BY_ORGANIZATION:
        conditions = [
            _null_safe_column_filter(
                ModelUsage.consumer_principal_id, current.organization_id
            )
        ]
    else:
        conditions = _default_filter_conditions(value, current)
    return and_(*conditions)


def _can_use_all_scope(user: User, ctx) -> bool:
    """The cross-user (``all``) view is meaningful for platform admin
    and real Org owner only. Others fall back to ``self``.

    Personal Org owner doesn't qualify even though their ``org_role``
    is OWNER: a Personal Org has exactly one member, so ``all`` would
    just be ``self`` — and worse, the org_id filter applied for ``all``
    would hide the user's own usage from Platform-shared models, since
    those rows carry the model owner's owner_principal_id, not the
    Personal Org's.
    """
    if user.is_admin:
        return True
    if ctx is None:
        return False
    if ctx.org_role != OrgRole.OWNER:
        return False
    return not ctx.current_is_personal_scope


def _resolve_effective_scope(user: User, ctx, requested_scope: str) -> str:
    """Map requested scope onto what the caller actually gets.

    - ``self`` always allowed.
    - ``all`` allowed for managers / admin; non-managers asking for
      ``all`` are silently downgraded to ``self`` (the request default
      is ``all``, so a regular user with no explicit scope shouldn't
      hit a 403). Privacy-sensitive group_bys (e.g. ``user``) are
      rejected later in ``_check_permission`` once the effective scope
      is locked.
    """
    if requested_scope == USAGE_SCOPE_SELF:
        return USAGE_SCOPE_SELF
    if not _can_use_all_scope(user, ctx):
        return USAGE_SCOPE_SELF
    return USAGE_SCOPE_ALL


def _self_scope_consumer_condition(user_id: int, org_id: int, model=ModelUsage):
    """Consumer-side scoping for the ``self`` view, on ``model``'s columns.

    Shared by the token breakdown (``ModelUsage``) and the per-request audit
    list (``ModelUsageDetails``), which carry the same consumer column.

    In personal scope (``org_id`` is the caller's own USER-principal) the
    caller's un-attributed rows (``consumer_principal_id IS NULL``) are
    surfaced alongside their personal-Org rows. Cookie-authed direct
    traffic — e.g. the UI Playground — carries no api_key and no
    ``X-Organization-Id``, so its rows land NULL; without this branch the
    strict ``consumer_principal_id == org_id`` equality silently drops the
    user's own usage from their Usage page. When acting inside a real Org
    the strict equality is kept so personal direct usage doesn't bleed
    into the Org view.
    """
    if org_id == user_id:
        return or_(
            model.consumer_principal_id == org_id,
            model.consumer_principal_id.is_(None),
        )
    return model.consumer_principal_id == org_id


def _apply_operation_filter(
    statement: Select,
    operations: Optional[List[OperationEnum]],
    exclude_operations: Optional[List[OperationEnum]],
) -> Select:
    if operations and exclude_operations:
        raise InvalidException(
            message="operations and exclude_operations cannot both be set"
        )
    if operations:
        return statement.where(ModelUsage.operation.in_(operations))
    if exclude_operations:
        return statement.where(
            or_(
                ModelUsage.operation.is_(None),
                ModelUsage.operation.not_in(exclude_operations),
            )
        )
    return statement


def _apply_usage_scope_and_filters(
    statement: Select,
    *,
    user: User,
    filters,
    scope: str,
    org_id: Optional[int] = None,
    group_member_user_ids: Optional[set] = None,
) -> Select:
    # ``self`` scope always restricts to the caller's own rows and
    # current Org. ``all`` scope restricts to the current Org unless
    # platform admin is in cross-org "All" mode. The Org dimension is
    # the consumer side (API-key owner), which answers "what did this
    # Org spend" — the only question the Usage page surfaces today. A
    # symmetric provider view (rows whose model / deployment is owned
    # by this Org) is deferred until there's an actual product surface
    # for it.
    if scope == USAGE_SCOPE_SELF:
        statement = statement.where(ModelUsage.user_id == user.id)
        if org_id is not None:
            statement = statement.where(_self_scope_consumer_condition(user.id, org_id))
    elif org_id is not None:
        statement = statement.where(ModelUsage.consumer_principal_id == org_id)

    for group_by, items in [
        (USAGE_GROUP_BY_USER, filters.users),
        (USAGE_GROUP_BY_API_KEY, filters.api_keys),
        (USAGE_GROUP_BY_ROUTE, filters.routes),
        (USAGE_GROUP_BY_ORGANIZATION, filters.organizations),
    ]:
        if not items:
            continue
        if group_by == USAGE_GROUP_BY_USER and scope == USAGE_SCOPE_SELF:
            raise ForbiddenException(message="No permission to filter by user")
        statement = statement.where(
            or_(*[_filter_condition(group_by, item) for item in items])
        )

    # User-group filter is resolved (async) to its direct USER members by the
    # caller and applied here as a user_id membership. ``None`` → no group
    # filter requested; an empty set → the group has no members, so match
    # nothing rather than silently ignoring the filter.
    if group_member_user_ids is not None:
        statement = statement.where(ModelUsage.user_id.in_(group_member_user_ids))
    # Operation narrows *what* was consumed, never *whose* usage is visible,
    # so it is open to every scope.
    return _apply_operation_filter(
        statement,
        getattr(filters, "operations", None),
        getattr(filters, "exclude_operations", None),
    )


def _base_statement() -> Select:
    return select().select_from(ModelUsage)


def _date_scoped_statement(
    statement: Select, start_date: date, end_date: date
) -> Select:
    return statement.where(ModelUsage.date >= start_date).where(
        ModelUsage.date <= end_date
    )


def _exclude_incomplete_api_key_identity(statement: Select) -> Select:
    # An empty-string comparison becomes UNKNOWN in openGauss A mode. Fall
    # back to length there without changing other databases' collation rules.
    return (
        statement.where(ModelUsage.api_key_name.is_not(None))
        .where(
            func.coalesce(
                ModelUsage.api_key_name != "", func.length(ModelUsage.api_key_name) > 0
            )
        )
        .where(ModelUsage.access_key.is_not(None))
        .where(
            func.coalesce(
                ModelUsage.access_key != "", func.length(ModelUsage.access_key) > 0
            )
        )
    )


async def _get_rows(session, statement: Select):
    return (await session.exec(statement)).all()


async def _get_first_row(session, statement: Select):
    rows = await _get_rows(session, statement)
    return rows[0] if rows else None


async def _stream_result(session, statement: Select):
    """Stream a Core ``Select`` over the session's underlying connection.

    Reuses the session's active connection and transaction while bypassing
    ORM session-level row wrapping, reducing per-row GC pressure on large
    exports. Falls back to ``session.stream`` for non-SQLAlchemy stubs.
    """
    if isinstance(session, SAAsyncSession):
        conn = await session.connection()
        return await conn.stream(statement)
    return await session.stream(statement)


def _summary_from_row(row: Any) -> UsageSummary:
    if row is None:
        return UsageSummary()
    return UsageSummary(
        input_tokens=int(getattr(row, USAGE_METRIC_INPUT_TOKENS, 0) or 0),
        output_tokens=int(getattr(row, USAGE_METRIC_OUTPUT_TOKENS, 0) or 0),
        input_cached_tokens=int(getattr(row, USAGE_METRIC_INPUT_CACHED_TOKENS, 0) or 0),
        total_tokens=int(getattr(row, USAGE_METRIC_TOTAL_TOKENS, 0) or 0),
        api_requests=int(getattr(row, USAGE_METRIC_API_REQUESTS, 0) or 0),
        models_called=int(getattr(row, USAGE_METRIC_MODELS_CALLED, 0) or 0),
        image_count=int(getattr(row, USAGE_METRIC_IMAGE_COUNT, 0) or 0),
        image_pixels=int(getattr(row, USAGE_METRIC_IMAGE_PIXELS, 0) or 0),
        video_count=int(getattr(row, USAGE_METRIC_VIDEO_COUNT, 0) or 0),
        video_seconds=video_ms_to_seconds(
            int(getattr(row, USAGE_METRIC_VIDEO_SECONDS, 0) or 0)
        ),
        video_unknown_duration_requests=int(
            getattr(row, USAGE_METRIC_VIDEO_UNKNOWN_DURATION_REQUESTS, 0) or 0
        ),
        audio_characters=int(getattr(row, USAGE_METRIC_AUDIO_CHARACTERS, 0) or 0),
        audio_seconds=audio_ms_to_seconds(
            int(getattr(row, USAGE_METRIC_AUDIO_SECONDS, 0) or 0)
        ),
        audio_unknown_duration_requests=int(
            getattr(row, USAGE_METRIC_AUDIO_UNKNOWN_DURATION_REQUESTS, 0) or 0
        ),
    )


def _option_from_identity(
    group_by: str, identity: UsageIdentity, existing_ids: Optional[set] = None
) -> UsageFilterOption:
    # Match the breakdown row's "Untracked" treatment so the filter option
    # list and the row labels stay consistent. NULL route_id + NULL
    # route_name is structural (pre-upgrade data), not a deletion.
    if (
        group_by == USAGE_GROUP_BY_ROUTE
        and identity.value.route_name is None
        and identity.current is None
    ):
        return UsageFilterOption(
            identity=identity,
            label="Untracked",
            deleted=False,
        )
    deleted = _identity_deleted(group_by, identity, existing_ids)
    return UsageFilterOption(
        identity=identity,
        label=_identity_label(group_by, identity),
        deleted=deleted,
    )


async def _get_filter_options(
    session,
    *,
    base_statement: Select,
    group_by: str,
) -> List[UsageFilterOption]:
    select_columns, group_columns = _group_columns(group_by)
    if group_by == USAGE_GROUP_BY_API_KEY:
        base_statement = _exclude_incomplete_api_key_identity(base_statement)
    rows = await _get_rows(
        session,
        base_statement.with_only_columns(*select_columns)
        .distinct()
        .order_by(*group_columns),
    )
    identities = [_row_identity(group_by, row) for row in rows]
    # Resolve which referenced entities still exist so gone ones are tagged
    # ``(Deleted)`` — every id is FK-less now, so it no longer nulls out on
    # delete. ``None`` for dimensions with no backing entity.
    existing_ids = await _existing_ids_for_dimension(
        session,
        group_by,
        [_identity_entity_id(group_by, idt) for idt in identities],
    )
    return [
        _option_from_identity(group_by, identity, existing_ids)
        for identity in identities
    ]


async def _get_organization_filter_options(
    session, *, base_statement: Select
) -> List[UsageFilterOption]:
    """Consumer Orgs that appear in the (scoped) usage rows, resolved to
    display names. NULL consumer ids (un-attributed direct traffic) are
    dropped — there's no Org to filter on. Prefer the live principal name;
    fall back to the row ``consumer_name`` snapshot so a since-deleted Org
    still shows its real name (not a bare id) — matching the breakdown table
    and the user/route/api_key filters."""
    rows = await _get_rows(
        session,
        base_statement.with_only_columns(
            ModelUsage.consumer_principal_id.label("group_organization_id"),
            func.max(ModelUsage.consumer_name).label("group_organization_name"),
            func.max(ModelUsage.consumer_principal_kind).label(
                "group_organization_kind"
            ),
        ).group_by(ModelUsage.consumer_principal_id),
    )
    ids = [getattr(row, "group_organization_id", None) for row in rows]
    info = await _organization_info_by_id(session, ids)
    options: List[UsageFilterOption] = []
    for row in rows:
        org_id = getattr(row, "group_organization_id", None)
        if org_id is None:
            continue
        live = info.get(org_id)
        snapshot_name = getattr(row, "group_organization_name", None)
        snapshot_kind = getattr(row, "group_organization_kind", None)
        name = (live[0] if live else None) or snapshot_name
        kind = (live[1] if live else None) or snapshot_kind
        options.append(
            UsageFilterOption(
                identity=UsageIdentity(
                    value=UsageIdentityValue(
                        organization_name=name, organization_kind=kind
                    ),
                    current=UsageIdentityCurrent(organization_id=org_id),
                ),
                label=format_usage_organization_label(name),
                deleted=live is None,
            )
        )
    return options


async def _get_user_group_filter_options(session) -> List[UsageFilterOption]:
    """All non-reserved GROUP principals, offered as user-group filters.

    Unlike the other filter options this isn't derived from the usage rows
    (a group has no column on model_usages) — it lists the groups an admin
    can filter by; the group is expanded to its members at query time."""
    groups = await _get_rows(
        session,
        select(Principal)
        .where(Principal.kind == PrincipalType.GROUP, Principal.deleted_at.is_(None))
        .order_by(Principal.display_name, Principal.name),
    )
    options: List[UsageFilterOption] = []
    for group in groups:
        if is_reserved_principal_name(group.name):
            continue
        label = group.display_name or group.name or ""
        options.append(
            UsageFilterOption(
                identity=UsageIdentity(
                    value=UsageIdentityValue(group_name=label),
                    current=UsageIdentityCurrent(group_id=group.id),
                ),
                label=label,
                deleted=False,
            )
        )
    return options


@router.get("/meta", response_model=UsageMetaResponse, response_model_exclude_none=True)
async def get_usage_meta(  # noqa: C901
    session: SessionDep,
    user: CurrentUserDep,
    ctx: TenantContextDep,
    scope: str = USAGE_SCOPE_ALL,
    operations: Annotated[Optional[List[OperationEnum]], Query()] = None,
    exclude_operations: Annotated[Optional[List[OperationEnum]], Query()] = None,
):
    # Default scope is "all"; downgrades to "self" for non-managers so
    # the page works without an explicit scope param.
    if scope == USAGE_SCOPE_ALL and not _can_use_all_scope(user, ctx):
        scope = USAGE_SCOPE_SELF
    elif scope not in (USAGE_SCOPE_SELF, USAGE_SCOPE_ALL):
        raise InvalidException(message=f"Unsupported scope: {scope}")
    base_statement = _apply_operation_filter(
        _base_statement(), operations, exclude_operations
    )
    if scope == USAGE_SCOPE_SELF:
        base_statement = base_statement.where(ModelUsage.user_id == user.id)
        if ctx.current_principal_id is not None:
            base_statement = base_statement.where(
                _self_scope_consumer_condition(user.id, ctx.current_principal_id)
            )
    elif ctx.current_principal_id is not None:
        base_statement = base_statement.where(
            ModelUsage.consumer_principal_id == ctx.current_principal_id
        )

    is_platform_wide = _is_platform_wide(user, ctx)

    user_options: List[UsageFilterOption] = []
    if scope == USAGE_SCOPE_ALL:
        user_options = await _get_filter_options(
            session, base_statement=base_statement, group_by=USAGE_GROUP_BY_USER
        )
    api_key_options = await _get_filter_options(
        session, base_statement=base_statement, group_by=USAGE_GROUP_BY_API_KEY
    )
    route_options = await _get_filter_options(
        session, base_statement=base_statement, group_by=USAGE_GROUP_BY_ROUTE
    )

    # Org / user-group options are queried last so the earlier
    # user/api_key/route option query order stays stable. Both are
    # platform-wide-only (admin acting across all Orgs): a caller scoped to a
    # single Org — org owner, or admin with a pinned Org — sees neither, since
    # cross-Org grouping / group filtering is meaningless within one tenant.
    user_group_options: List[UsageFilterOption] = []
    organization_options: List[UsageFilterOption] = []
    if is_platform_wide:
        user_group_options = await _get_user_group_filter_options(session)
        organization_options = await _get_organization_filter_options(
            session, base_statement=base_statement
        )

    if scope == USAGE_SCOPE_ALL:
        group_by_options = list(ADMIN_GROUP_BY_OPTIONS)
        if is_platform_wide:
            group_by_options.append(
                UsageOption(key=USAGE_GROUP_BY_ORGANIZATION, label="Organization")
            )
    else:
        group_by_options = SELF_GROUP_BY_OPTIONS

    return UsageMetaResponse(
        metrics=METRIC_OPTIONS,
        granularities=GRANULARITY_OPTIONS,
        group_bys=group_by_options,
        operations=OPERATION_OPTIONS,
        filters=UsageFilters(
            users=user_options,
            api_keys=api_key_options,
            routes=route_options,
            organizations=organization_options,
            user_groups=user_group_options,
        ),
    )


def _check_permission(user: User, ctx, request, effective_scope: str) -> None:
    """``mine`` view forbids the user-grouping / user-filter dimensions
    (privacy: a user can only see their own rows). ``org`` view allows
    them since the caller is admin / owner / manager.

    The Organization dimension (group-by + filter) is the platform-wide
    "All" view — allowed only for a platform admin acting WITHOUT a pinned
    Org (``current_principal_id is None``); an admin scoped to one Org sees
    a single consumer and ``/usage/meta`` hides the option, so reject it
    here too. The user-group filter reveals which users belong to a group's
    usage, so it's gated like the user filter (forbidden in ``self`` scope)."""
    group_by = request.group_by
    group_bys = group_by if isinstance(group_by, list) else [group_by]
    if effective_scope == USAGE_SCOPE_SELF:
        if USAGE_GROUP_BY_USER in group_bys:
            raise ForbiddenException(message="No permission to group by user")
        if request.filters.users:
            raise ForbiddenException(message="No permission to filter by user")
        if request.filters.user_groups:
            raise ForbiddenException(message="No permission to filter by user group")
    is_platform_wide = _is_platform_wide(user, ctx)
    if not is_platform_wide:
        if USAGE_GROUP_BY_ORGANIZATION in group_bys:
            raise ForbiddenException(message="No permission to group by organization")
        if request.filters.organizations:
            raise ForbiddenException(message="No permission to filter by organization")


def _sort_expression(sort_by: str, metric_columns: Dict[str, Any], date_sort_expr=None):
    if sort_by == USAGE_METRIC_DATE:
        return date_sort_expr if date_sort_expr is not None else ModelUsage.date
    if sort_by == USAGE_METRIC_AVG_TOKENS_PER_REQUEST:
        return metric_columns[USAGE_METRIC_TOTAL_TOKENS] / func.nullif(
            metric_columns[USAGE_METRIC_API_REQUESTS], 0
        )
    if sort_by == USAGE_METRIC_API_KEYS_USED:
        return func.count(func.distinct(ModelUsage.access_key))
    if sort_by == USAGE_METRIC_LAST_ACTIVE:
        return func.max(ModelUsage.date)
    if sort_by in metric_columns:
        return metric_columns[sort_by]
    return metric_columns[USAGE_METRIC_TOTAL_TOKENS]


def _order_expression(
    order_by: List[tuple[str, str]],
    metric_columns: Dict[str, Any],
    date_sort_expr=None,
    *,
    grouped_by_date: bool = False,
):
    if not order_by:
        # A date-grouped result is a time series and has to come out in time
        # order; sorting it by tokens alone leaves the calendar shuffled. The
        # metric follows as the tie-break, because a bucket is not one row: a
        # ["date", "user"] grouping has as many rows per date as it has users,
        # and ordering by date alone leaves their order to the database — which
        # a paginated /breakdown turns into rows repeated or skipped across
        # pages. Only the DEFAULT changes; an explicit sort still wins.
        order_by = (
            [
                (USAGE_METRIC_DATE, USAGE_SORT_DESC),
                (USAGE_METRIC_TOTAL_TOKENS, USAGE_SORT_DESC),
            ]
            if grouped_by_date
            else [(USAGE_METRIC_TOTAL_TOKENS, USAGE_SORT_DESC)]
        )

    sort_exprs = []
    for sort_by, direction in order_by:
        sort_expr = _sort_expression(sort_by, metric_columns, date_sort_expr)
        sort_exprs.append(
            desc(sort_expr) if direction == USAGE_SORT_DESC else asc(sort_expr)
        )
    return sort_exprs


def _row_count_value(row: Any) -> int:
    if row is None:
        return 0
    if isinstance(row, tuple):
        return int(row[0] or 0)
    return int(row or 0)


def _single_group_by(group_bys: List[str], group_by: str) -> bool:
    return len(group_bys) == 1 and group_bys[0] == group_by


def _breakdown_bucket_granularity(request: UsageBreakdownRequest) -> str:
    if USAGE_GROUP_BY_DATE not in request.group_by:
        return USAGE_GRANULARITY_DAY
    return request.granularity or USAGE_GRANULARITY_DAY


def _build_breakdown_item(
    group_bys: List[str],
    row: Any,
    granularity: str,
    existing_ids_by_dim: Optional[Dict[str, set]] = None,
    org_info_by_id: Optional[Dict[int, tuple]] = None,
    carries_organization: bool = False,
) -> UsageBreakdownItem:
    existing_ids_by_dim = existing_ids_by_dim or {}
    api_requests = int(getattr(row, USAGE_METRIC_API_REQUESTS, 0) or 0)
    total_tokens = int(getattr(row, USAGE_METRIC_TOTAL_TOKENS, 0) or 0)
    breakdown_item = UsageBreakdownItem(
        input_tokens=int(getattr(row, USAGE_METRIC_INPUT_TOKENS, 0) or 0),
        output_tokens=int(getattr(row, USAGE_METRIC_OUTPUT_TOKENS, 0) or 0),
        input_cached_tokens=int(getattr(row, USAGE_METRIC_INPUT_CACHED_TOKENS, 0) or 0),
        total_tokens=total_tokens,
        api_requests=api_requests,
        avg_tokens_per_request=total_tokens / api_requests if api_requests else 0,
        image_count=int(getattr(row, USAGE_METRIC_IMAGE_COUNT, 0) or 0),
        image_pixels=int(getattr(row, USAGE_METRIC_IMAGE_PIXELS, 0) or 0),
        video_count=int(getattr(row, USAGE_METRIC_VIDEO_COUNT, 0) or 0),
        video_seconds=video_ms_to_seconds(
            int(getattr(row, USAGE_METRIC_VIDEO_SECONDS, 0) or 0)
        ),
        video_unknown_duration_requests=int(
            getattr(row, USAGE_METRIC_VIDEO_UNKNOWN_DURATION_REQUESTS, 0) or 0
        ),
        audio_characters=int(getattr(row, USAGE_METRIC_AUDIO_CHARACTERS, 0) or 0),
        audio_seconds=audio_ms_to_seconds(
            int(getattr(row, USAGE_METRIC_AUDIO_SECONDS, 0) or 0)
        ),
        audio_unknown_duration_requests=int(
            getattr(row, USAGE_METRIC_AUDIO_UNKNOWN_DURATION_REQUESTS, 0) or 0
        ),
        last_active=getattr(row, USAGE_METRIC_LAST_ACTIVE, None),
    )
    if USAGE_GROUP_BY_DATE in group_bys:
        breakdown_item.date = _row_date_dimension(row, granularity)
    if USAGE_GROUP_BY_USER in group_bys:
        breakdown_item.user = _row_dimension(
            USAGE_GROUP_BY_USER, row, existing_ids_by_dim.get(USAGE_GROUP_BY_USER)
        )
    if USAGE_GROUP_BY_API_KEY in group_bys:
        breakdown_item.api_key = _row_dimension(
            USAGE_GROUP_BY_API_KEY,
            row,
            existing_ids_by_dim.get(USAGE_GROUP_BY_API_KEY),
        )
    if USAGE_GROUP_BY_ROUTE in group_bys:
        breakdown_item.route = _row_dimension(
            USAGE_GROUP_BY_ROUTE, row, existing_ids_by_dim.get(USAGE_GROUP_BY_ROUTE)
        )
    # Same field either way: as the grouped dimension, or as the tenant this
    # row belongs to. One organization, one representation.
    if USAGE_GROUP_BY_ORGANIZATION in group_bys or carries_organization:
        breakdown_item.organization = _row_org_dimension(row, org_info_by_id)
    if USAGE_GROUP_BY_OPERATION in group_bys:
        raw_op = getattr(row, "group_operation", None)
        op_value = raw_op.value if isinstance(raw_op, OperationEnum) else raw_op
        breakdown_item.operation = UsageBreakdownOperationDimension(
            value=op_value,
            label=_OPERATION_LABELS.get(op_value, op_value or "Unknown"),
        )

    if _single_group_by(group_bys, USAGE_GROUP_BY_USER):
        breakdown_item.models_called = int(
            getattr(row, USAGE_METRIC_MODELS_CALLED, 0) or 0
        )
        breakdown_item.api_keys_used = int(
            getattr(row, USAGE_METRIC_API_KEYS_USED, 0) or 0
        )
    elif _single_group_by(group_bys, USAGE_GROUP_BY_API_KEY):
        breakdown_item.models_called = int(
            getattr(row, USAGE_METRIC_MODELS_CALLED, 0) or 0
        )
    elif _single_group_by(group_bys, USAGE_GROUP_BY_ROUTE):
        breakdown_item.models_called = int(
            getattr(row, USAGE_METRIC_MODELS_CALLED, 0) or 0
        )
        breakdown_item.api_keys_used = int(
            getattr(row, USAGE_METRIC_API_KEYS_USED, 0) or 0
        )
    elif _single_group_by(group_bys, USAGE_GROUP_BY_ORGANIZATION):
        breakdown_item.models_called = int(
            getattr(row, USAGE_METRIC_MODELS_CALLED, 0) or 0
        )
        breakdown_item.api_keys_used = int(
            getattr(row, USAGE_METRIC_API_KEYS_USED, 0) or 0
        )
    return breakdown_item


@dataclass
class BreakdownQuery:
    """The statements behind one breakdown request.

    Built once by :func:`_build_breakdown_statement` and shared by the JSON
    ``/breakdown`` route and the streaming ``/breakdown/export`` route. Sharing
    is the point: scope resolution, the permission gate and the filter
    application must not be re-implemented per route, or the export's
    visibility will drift from the list's — the classic export IDOR.

    ``items_statement`` is ordered but NOT paginated; slicing is the caller's
    job (the export path deliberately never slices).
    """

    scoped_statement: Select
    summary_statement: Select
    items_statement: Select
    count_statement: Select
    granularity: str
    effective_scope: str
    # Whether the rows carry the consumer tenant as an attribute — see the
    # note in ``_build_breakdown_statement``.
    carries_organization: bool = False


async def _build_breakdown_statement(
    session,
    user: User,
    ctx,
    request: UsageBreakdownRequest,
    *,
    strict_scope: bool = False,
) -> BreakdownQuery:
    """Resolve scope, check permission and build the breakdown statements.

    ``strict_scope`` refuses an unauthorized ``all`` instead of letting
    :func:`_resolve_effective_scope` downgrade it to ``self``. The export path
    sets it when the caller EXPLICITLY asked for platform-wide data (see
    :func:`requested_platform_wide`): the file leaves the page, and whoever
    opens it cannot tell that "platform-wide usage" is actually one person's
    rows, so the request is answered with a 403 rather than a differently
    scoped file. A caller who merely took the default ``all`` — every client
    that doesn't set ``scope`` — is downgraded as usual and gets their own
    rows, with the effective scope recorded in the file's trailer.
    """
    effective_scope = _resolve_effective_scope(user, ctx, request.scope)
    if (
        strict_scope
        and request.scope == USAGE_SCOPE_ALL
        and effective_scope != USAGE_SCOPE_ALL
    ):
        raise ForbiddenException(message="No permission to export platform-wide usage")
    _check_permission(user, ctx, request, effective_scope)

    # Expand any user-group filter to its direct USER members before
    # building the query so the (sync) filter application can apply a plain
    # user_id membership.
    group_member_user_ids: Optional[set] = None
    if request.filters.user_groups:
        group_ids = [
            item.identity.current.group_id
            for item in request.filters.user_groups
            if item.identity.current is not None
            and item.identity.current.group_id is not None
        ]
        group_member_user_ids = await _group_member_user_ids(session, group_ids)

    metric_columns = _metric_columns()
    base_statement = _apply_usage_scope_and_filters(
        _base_statement(),
        user=user,
        filters=request.filters,
        scope=effective_scope,
        org_id=ctx.current_principal_id,
        group_member_user_ids=group_member_user_ids,
    )
    if _single_group_by(request.group_by, USAGE_GROUP_BY_API_KEY):
        base_statement = _exclude_incomplete_api_key_identity(base_statement)
    scoped_statement = _date_scoped_statement(
        base_statement, request.start_date, request.end_date
    )
    summary_columns = [metric_columns[item].label(item) for item in metric_columns]
    summary_statement = scoped_statement.with_only_columns(*summary_columns)

    granularity = _breakdown_bucket_granularity(request)
    date_bucket_expr = _date_bucket_expression(session, granularity)
    select_columns, group_columns = _combined_group_columns(
        request.group_by, date_bucket_expr=date_bucket_expr
    )
    aggregate_columns = [
        metric_columns[USAGE_METRIC_INPUT_TOKENS].label(USAGE_METRIC_INPUT_TOKENS),
        metric_columns[USAGE_METRIC_OUTPUT_TOKENS].label(USAGE_METRIC_OUTPUT_TOKENS),
        metric_columns[USAGE_METRIC_INPUT_CACHED_TOKENS].label(
            USAGE_METRIC_INPUT_CACHED_TOKENS
        ),
        metric_columns[USAGE_METRIC_TOTAL_TOKENS].label(USAGE_METRIC_TOTAL_TOKENS),
        metric_columns[USAGE_METRIC_API_REQUESTS].label(USAGE_METRIC_API_REQUESTS),
        metric_columns[USAGE_METRIC_IMAGE_COUNT].label(USAGE_METRIC_IMAGE_COUNT),
        metric_columns[USAGE_METRIC_IMAGE_PIXELS].label(USAGE_METRIC_IMAGE_PIXELS),
        metric_columns[USAGE_METRIC_VIDEO_COUNT].label(USAGE_METRIC_VIDEO_COUNT),
        metric_columns[USAGE_METRIC_VIDEO_SECONDS].label(USAGE_METRIC_VIDEO_SECONDS),
        metric_columns[USAGE_METRIC_VIDEO_UNKNOWN_DURATION_REQUESTS].label(
            USAGE_METRIC_VIDEO_UNKNOWN_DURATION_REQUESTS
        ),
        metric_columns[USAGE_METRIC_AUDIO_CHARACTERS].label(
            USAGE_METRIC_AUDIO_CHARACTERS
        ),
        metric_columns[USAGE_METRIC_AUDIO_SECONDS].label(USAGE_METRIC_AUDIO_SECONDS),
        metric_columns[USAGE_METRIC_AUDIO_UNKNOWN_DURATION_REQUESTS].label(
            USAGE_METRIC_AUDIO_UNKNOWN_DURATION_REQUESTS
        ),
        metric_columns[USAGE_METRIC_MODELS_CALLED].label(USAGE_METRIC_MODELS_CALLED),
        func.count(func.distinct(ModelUsage.access_key)).label(
            USAGE_METRIC_API_KEYS_USED
        ),
        func.max(ModelUsage.date).label(USAGE_METRIC_LAST_ACTIVE),
    ]
    if USAGE_GROUP_BY_ORGANIZATION in request.group_by:
        # Grouped by consumer_principal_id only; MAX() picks up the snapshot
        # name / kind from whichever rows carry it (pre-upgrade rows are NULL).
        aggregate_columns += [
            func.max(ModelUsage.consumer_name).label("group_organization_name"),
            func.max(ModelUsage.consumer_principal_kind).label(
                "group_organization_kind"
            ),
        ]
    # The tenant a row BELONGS TO, carried as an attribute rather than as a
    # grouping key, so that a cross-tenant export says whose each row is
    # without changing which rows exist.
    #
    # What makes MAX() safe here is that ``consumer_principal_id`` is
    # denormalized FROM THE API KEY: one api_key has one consumer, so an
    # api_key-grouped bucket has exactly one, and the three MAX()es cannot
    # disagree with each other. That invariant is why the condition is
    # api_key — not user (who can hold keys in several Orgs) and not route
    # (which Orgs share). Getting this wrong would pair one tenant's id with
    # another's name, and a wrong attribution is worse than none.
    #
    # Labels match the DIMENSION's on purpose: ``_row_org_dimension`` and the
    # export row then read one organization the same way in either role,
    # instead of two code paths that can drift into two spellings of one
    # tenant. The two are mutually exclusive, so the labels cannot collide.
    carries_organization = (
        USAGE_GROUP_BY_API_KEY in request.group_by
        and USAGE_GROUP_BY_ORGANIZATION not in request.group_by
        and _is_platform_wide(user, ctx)
    )
    if carries_organization:
        aggregate_columns += [
            func.max(ModelUsage.consumer_principal_id).label("group_organization_id"),
            func.max(ModelUsage.consumer_name).label("group_organization_name"),
            func.max(ModelUsage.consumer_principal_kind).label(
                "group_organization_kind"
            ),
        ]
    grouped_statement = scoped_statement.with_only_columns(
        *select_columns, *aggregate_columns
    ).group_by(*group_columns)

    count_statement = select(func.count()).select_from(grouped_statement.subquery())
    date_sort_expr = (
        date_bucket_expr
        if USAGE_GROUP_BY_DATE in request.group_by
        else func.max(ModelUsage.date)
    )
    sort_exprs = _order_expression(
        request.order_by,
        metric_columns,
        date_sort_expr,
        grouped_by_date=USAGE_GROUP_BY_DATE in request.group_by,
    )
    return BreakdownQuery(
        scoped_statement=scoped_statement,
        summary_statement=summary_statement,
        items_statement=grouped_statement.order_by(*sort_exprs),
        count_statement=count_statement,
        granularity=granularity,
        effective_scope=effective_scope,
        carries_organization=carries_organization,
    )


class _IdentityCache:
    """What each referenced entity resolved to, for the length of one export.

    Existence and Org info are properties of the ENTITY, not of the batch it
    landed in, and a ``["date", "user"]`` result repeats every user on every
    date — so a lookup per batch would ask the same question hundreds of
    times. Each id is resolved once here and reused for the rest of the run,
    which also keeps "does this user still exist" answered consistently across
    a file that takes minutes to write.

    Absence is cached too (``checked``): an id that resolved to nothing is a
    deleted entity, and without remembering the misses those are exactly the
    ids that would be re-queried on every batch.
    """

    def __init__(self):
        self.existing_by_dim: Dict[str, set] = {}
        self.checked_by_dim: Dict[str, set] = {}
        self.org_info: Dict[int, tuple] = {}
        self.checked_orgs: set = set()

    @property
    def entities(self) -> int:
        return sum(len(ids) for ids in self.checked_by_dim.values())


async def _resolve_identities(
    session,
    cache: _IdentityCache,
    rows,
    group_by: List[str],
    carries_organization: bool,
) -> None:
    """Resolve whatever this batch references and the cache doesn't hold yet.

    Runs on ``session`` — a connection of its own, because the export's main
    connection is busy holding the row cursor open and cannot be asked
    anything else while it is.
    """
    for dimension, id_attr in _DIMENSION_ROW_ID_ATTR.items():
        if dimension not in group_by:
            continue
        checked = cache.checked_by_dim.setdefault(dimension, set())
        existing = cache.existing_by_dim.setdefault(dimension, set())
        ids = {
            entity_id
            for entity_id in (getattr(row, id_attr, None) for row in rows)
            if entity_id is not None
        } - checked
        if not ids:
            continue
        found = await _existing_ids_for_dimension(session, dimension, list(ids))
        checked |= ids
        existing |= found or set()

    # Also when organization is only an ATTRIBUTE of the row: the column is
    # resolved live exactly like the dimension, so it needs the same lookup.
    if USAGE_GROUP_BY_ORGANIZATION in group_by or carries_organization:
        org_ids = {
            org_id
            for org_id in (getattr(row, "group_organization_id", None) for row in rows)
            if org_id is not None
        } - cache.checked_orgs
        if org_ids:
            cache.org_info.update(
                await _organization_info_by_id(session, list(org_ids))
            )
            cache.checked_orgs |= org_ids


def _build_export_batch(
    partition,
    group_by: List[str],
    granularity: str,
    existing_by_dim: Dict[str, set],
    org_info: Dict[int, tuple],
    carries_organization: bool,
) -> List[List[Any]]:
    return [
        export_row(
            _build_breakdown_item(
                group_by,
                row,
                granularity,
                existing_by_dim,
                org_info,
                carries_organization,
            ),
            group_by,
            carries_organization,
        )
        for row in partition
    ]


async def _stream_export_rows(
    session, query: BreakdownQuery, group_by: List[str]
) -> AsyncIterator[List[Any]]:
    """Yield export rows straight off a server-side cursor.

    Rows are turned into :func:`_build_breakdown_item` results first, so an
    exported number is produced by exactly the same code as the number on
    screen — the two cannot drift.

    Names and deletion flags come from a second query, which cannot run on
    this connection while the cursor is open, so enrichment borrows a session
    of its own for the length of the stream and memoizes what it resolves.
    Memory stays bounded by the batch size and by the number of distinct
    entities, never by the result set.
    """
    timer = ExportStageTimer()
    cache = _IdentityCache()
    rows_out = 0
    batches = 0

    # A date-only export references no entity, so it needs no second
    # connection at all.
    needs_enrichment = (
        any(dimension in group_by for dimension in _DIMENSION_ROW_ID_ATTR)
        or USAGE_GROUP_BY_ORGANIZATION in group_by
        or query.carries_organization
    )

    @contextlib.asynccontextmanager
    async def _enricher():
        """One extra connection for the whole stream, not one per batch."""
        if not needs_enrichment:
            yield None
            return
        async with async_session() as enrich_session:
            yield enrich_session

    async with _enricher() as enrich_session:
        result = await _stream_result(session, query.items_statement)
        try:
            partitions = result.partitions(envs.USAGE_EXPORT_STREAM_CHUNK_ROWS)
            while True:
                # Hand-driven so the wait on the cursor is charged separately,
                # and the first wait separately again: a GROUP BY ... ORDER BY
                # produces and sorts every row before releasing one, so the
                # aggregate's entire cost lands on that first fetch while the
                # rest are mere transfers.
                with timer.stage("aggregate" if batches == 0 else "fetch"):
                    partition = await anext(partitions, None)
                if partition is None:
                    break
                batches += 1
                if enrich_session is not None:
                    with timer.stage("enrich"):
                        await _resolve_identities(
                            enrich_session,
                            cache,
                            partition,
                            group_by,
                            query.carries_organization,
                        )
                with timer.stage("build"):
                    batch_rows = await asyncio.to_thread(
                        _build_export_batch,
                        partition,
                        group_by,
                        query.granularity,
                        cache.existing_by_dim,
                        cache.org_info,
                        query.carries_organization,
                    )
                partition = None
                for row in batch_rows:
                    rows_out += 1
                    yield row
                batch_rows = None
        finally:
            # Reached on the normal end of the stream and on an abandoned
            # download alike: the cursor is server-side, so leaving it open
            # holds a connection for as long as the pool takes to notice.
            await result.close()

    # Split out so a slow export can be attributed. Enrichment scales with
    # distinct ENTITIES and the stream with ROWS; a request log shows only
    # their sum, which is not enough to know which one to go after.
    logger.info(
        "usage export streamed: group_by=%s rows=%d batches=%d entities=%d %s",
        ",".join(group_by),
        rows_out,
        batches,
        cache.entities,
        timer.summary(),
    )


async def _resolve_export_sheets(
    session,
    user: User,
    ctx,
    request: UsageExportRequest,
    *,
    tolerate_forbidden: bool,
) -> List[tuple]:
    """Build (sheet, query_or_None, reason) for every requested sheet.

    ``tolerate_forbidden`` is what separates the two callers. The estimate
    endpoint reports an unavailable sheet so the UI can grey out just that
    table; the export endpoint refuses the whole request, because quietly
    dropping one table produces a file the user believes is complete.
    """
    if len(request.resolved_sheets()) > envs.USAGE_EXPORT_MAX_SHEETS:
        raise InvalidException(
            message=(
                f"Too many sheets ({len(request.resolved_sheets())}, limit "
                f"{envs.USAGE_EXPORT_MAX_SHEETS})."
            )
        )
    resolved = []
    for sheet in request.resolved_sheets():
        # The sheet type only checks structure; the legal dimension names are
        # this endpoint's to define.
        unsupported = [g for g in sheet.group_by if g not in USAGE_GROUP_BYS]
        if unsupported:
            raise InvalidException(
                message=f"Unsupported group_by: {', '.join(unsupported)}"
            )
        breakdown_request = request.to_breakdown_request(sheet)
        try:
            query = await _build_breakdown_statement(
                session,
                user,
                ctx,
                breakdown_request,
                strict_scope=requested_platform_wide(request),
            )
        except ForbiddenException as exc:
            if not tolerate_forbidden:
                raise
            resolved.append((sheet, None, exc.message))
            continue
        resolved.append((sheet, query, None))
    return resolved


@router.post(
    "/breakdown/export/estimate",
    response_model=UsageExportEstimateResponse,
)
async def estimate_usage_breakdown_export(
    session: SessionDep,
    user: CurrentUserDep,
    ctx: TenantContextDep,
    request: UsageExportRequest,
):
    """Row counts for an export the user has not committed to yet.

    Exists so the UI can say "this will be 183,000 rows" *before* the click,
    instead of surfacing a failure thirty seconds in. For a multi-table export
    this replaces one probe request per table.
    """
    sheets = await _resolve_export_sheets(
        session, user, ctx, request, tolerate_forbidden=True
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
        sheet_total = _row_count_value(
            await _get_first_row(session, query.count_statement)
        )
        total += sheet_total
        estimates.append(
            UsageExportSheetEstimate(
                key=sheet.key,
                name=sheet.name,
                total=sheet_total,
                columns=export_columns_payload(
                    export_column_keys(sheet.group_by, query.carries_organization),
                    build_export_columns(sheet.group_by, query.carries_organization),
                ),
            )
        )
    return build_export_estimate(request, estimates, total)


@router.post("/breakdown/export")
async def export_usage_breakdown(
    session: SessionDep,
    user: CurrentUserDep,
    ctx: TenantContextDep,
    request: UsageExportRequest,
):
    """Stream the full filtered result set as a downloadable file."""
    sheets = await _resolve_export_sheets(
        session, user, ctx, request, tolerate_forbidden=False
    )

    # Count every sheet before writing a byte: once the response starts the
    # status code is committed, so an over-limit sheet has to fail here or not
    # at all.
    totals: Dict[str, int] = {}
    over_limit = None
    sizing_started = time.monotonic()
    for sheet, query, _ in sheets:
        totals[sheet.key] = _row_count_value(
            await _get_first_row(session, query.count_statement)
        )
        if over_limit is None and totals[sheet.key] > envs.USAGE_EXPORT_MAX_ROWS:
            over_limit = (sheet, totals[sheet.key])

    # Counting replays the same GROUP BY the stream is about to run, so the
    # export pays for the aggregate twice and the user waits through this half
    # before the download starts. It is also the purest measurement we have —
    # no Python, no encoding, no network — so a slow number here is the query.
    logger.info(
        "usage export sized: sheets=%d rows=%d count=%.1fs",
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
                columns=build_export_columns(
                    sheet.group_by, query.carries_organization
                ),
                total=totals[sheet.key],
                rows=partial(_stream_export_rows, session, query, sheet.group_by),
            )
            for sheet, query, _ in sheets
        ]

    context = trailer_context(sheets[0][1].effective_scope, ctx.current_principal_id)

    if over_limit is not None:
        # Every sheet's count is in hand, which is what the splitter needs to
        # size its parts. Splitting works for ANY grouping — parts are slices
        # of the row stream, not narrower date ranges — so there is no "this
        # one cannot be split" branch.
        if request.split == USAGE_EXPORT_SPLIT_AUTO:
            return split_export_response(
                plans(),
                request=request,
                prefix=EXPORT_FILE_PREFIX,
                context=context,
                limit=envs.USAGE_EXPORT_MAX_ROWS,
                export_format=request.format,
            )
        sheet, sheet_total = over_limit
        members = sum(export_split_plan(totals, envs.USAGE_EXPORT_MAX_ROWS).values())
        raise export_too_large(
            request,
            sheet.key,
            sheet_total,
            envs.USAGE_EXPORT_MAX_ROWS,
            split_parts=(
                members if members <= envs.USAGE_EXPORT_MAX_SPLIT_MEMBERS else None
            ),
        )

    return await export_response(
        plans(),
        request=request,
        prefix=EXPORT_FILE_PREFIX,
        export_format=effective_export_format(request.format, totals.values()),
        context=context,
    )


@router.post(
    "/breakdown",
    response_model=UsageBreakdownResponse,
    response_model_exclude_none=True,
)
async def get_usage_breakdown(
    session: SessionDep,
    user: CurrentUserDep,
    ctx: TenantContextDep,
    request: UsageBreakdownRequest,
):
    query = await _build_breakdown_statement(session, user, ctx, request)
    summary_row = await _get_first_row(session, query.summary_statement)
    granularity = query.granularity

    total = _row_count_value(await _get_first_row(session, query.count_statement))
    # No-pagination (page <= 0) returns the whole series. ``total`` (the bucket
    # count) is already computed above, so reject an over-large result before
    # fetching its rows — narrowing the range / adding filters beats silently
    # truncating, which would reintroduce the chart-gap bug this path fixes.
    if request.page <= 0 and total > envs.USAGE_BREAKDOWN_MAX_NO_PAGINATION_ROWS:
        raise InvalidException(
            message=(
                f"Result set too large ({total} buckets, limit "
                f"{envs.USAGE_BREAKDOWN_MAX_NO_PAGINATION_ROWS}). Narrow the "
                "date range or add filters."
            )
        )

    # ``page <= 0`` is the project-wide "no pagination" sentinel (mirrors
    # ActiveRecordMixin.page_query): return every bucket unsliced. The trend
    # chart needs the full date series — a token-sorted page would drop the
    # low-traffic (often most recent) buckets and leave gaps in the chart.
    if request.page > 0 and (request.page - 1) * request.perPage >= total:
        item_rows = []
    else:
        items_statement = query.items_statement
        if request.page > 0:
            items_statement = items_statement.offset(
                (request.page - 1) * request.perPage
            ).limit(request.perPage)
        item_rows = await _get_rows(session, items_statement)

    # Resolve which referenced entities still exist so gone ones are tagged
    # ``(Deleted)`` — every id is FK-less now, so a deleted entity keeps its
    # (dangling) id on the row rather than nulling out.
    existing_ids_by_dim: Dict[str, set] = {}
    for dim, id_attr in _DIMENSION_ROW_ID_ATTR.items():
        if dim in request.group_by:
            existing_ids_by_dim[dim] = await _existing_ids_for_dimension(
                session, dim, [getattr(r, id_attr, None) for r in item_rows]
            )

    # Organization: resolve live (name, kind) as the fallback for rows without
    # a snapshot, and to detect deletion (id no longer among live principals).
    org_info_by_id: Dict[int, tuple] = {}
    if USAGE_GROUP_BY_ORGANIZATION in request.group_by or query.carries_organization:
        org_info_by_id = await _organization_info_by_id(
            session,
            [getattr(r, "group_organization_id", None) for r in item_rows],
        )

    return UsageBreakdownResponse(
        summary=_summary_from_row(summary_row),
        group_by=request.group_by,
        granularity=granularity if USAGE_GROUP_BY_DATE in request.group_by else None,
        pagination=Pagination(
            page=request.page,
            perPage=request.perPage,
            total=total,
            totalPage=(
                ceil(total / request.perPage)
                if request.page > 0 and total
                else (1 if total else 0)
            ),
        ),
        items=[
            _build_breakdown_item(
                request.group_by,
                row,
                granularity,
                existing_ids_by_dim,
                org_info_by_id,
                query.carries_organization,
            )
            for row in item_rows
        ],
    )
