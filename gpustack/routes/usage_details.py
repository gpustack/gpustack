"""Per-request usage audit: the detail list, its filter options and its export.

Sibling of ``routes.usage``: the breakdown aggregates ``model_usages`` into
buckets, this reads ``model_usage_details`` — one row per request — so an
operator can reconcile the metered totals against individual calls and a
billing audit can see who called what with which key.

Three things this module has to get right, in order of consequence:

* **Tenant visibility is the CONSUMER side.** A detail row carries two tenant
  ids: ``owner_principal_id`` (whose model was called) and
  ``consumer_principal_id`` (whose API key paid). The audit question is
  "what did this Org spend", so the scope follows the consumer — the same
  predicate the breakdown uses (``_self_scope_consumer_condition``), NOT the
  generic ``tenant_list_conditions``, which filters on the owner and would
  hand one Org the per-request trail of every other Org that shares its
  models. The list, the meta and the export all go through one builder so
  the export cannot see a row the list would refuse.

* **Rows live in two tables.** Rows past ``USAGE_DETAILS_RETENTION_MONTHS``
  are moved to ``model_usage_details_archive``; the move is a transaction, so
  an id is in exactly one table at a time and the UNION below never
  duplicates. Every read unions both under one predicate, rather than
  deciding from the retention cutoff whether the archive can hold rows in
  range. It cannot tell: the sweep moves rows by timestamp, so the cutoff's
  own day is split between the two tables; a sweep that has not run yet (or
  a server that just started) leaves due rows in the hot table; and raising
  the retention months moves the cutoff back over rows that were already
  archived. Each case would silently drop requests from the list, the
  totals, the options and the export. The archive is indexed on ``date``,
  so the half of the union that matches nothing is an index range scan.

* **A detail row names an API key, and the trail is a management view.** It
  is open only to callers who may see a whole Org's usage — a platform
  admin, or the owner of an Org — and refused to everyone else: an ordinary
  user does not get a personal view of it here (the Usage page's Tokens tab
  is where their own consumption is shown), and worker / cluster service
  accounts have no business reading which key made a call. The refusal is
  one check at the door, so the list, the meta and the export cannot drift
  apart on who gets in.
"""

import asyncio
import contextlib
import json
import logging
from dataclasses import dataclass
from functools import partial
from math import ceil
from time import monotonic
from typing import (
    Annotated,
    Any,
    AsyncIterator,
    Callable,
    Dict,
    List,
    Optional,
    Sequence,
    Tuple,
)

from fastapi import APIRouter, Query
from sqlalchemy import (
    LargeBinary,
    Select,
    String,
    and_,
    case,
    cast,
    func,
    literal,
    or_,
    select,
    type_coerce,
)

from gpustack import envs
from gpustack.api.auth import is_server_token_principal
from gpustack.api.exceptions import ForbiddenException
from gpustack.api.tenant import TenantContext, bypass_tenant_filter
from gpustack.schemas.api_keys import ApiKey
from gpustack.schemas.audio import audio_ms_to_seconds
from gpustack.schemas.common import Pagination, UTCDateTime
from gpustack.schemas.clusters import Cluster
from gpustack.schemas.model_provider import ModelProvider
from gpustack.schemas.model_routes import ModelRoute
from gpustack.schemas.model_usage import OperationEnum
from gpustack.schemas.model_usage_details import (
    USAGE_STATUS_ERROR,
    USAGE_STATUS_OK,
    USAGE_STATUS_SUCCESS,
    ModelUsageDetails,
    ModelUsageDetailsArchive,
)
from gpustack.schemas.principals import Principal, PrincipalType
from gpustack.schemas.usage import (
    USAGE_EXPORT_SPLIT_AUTO,
    USAGE_SCOPE_ALL,
    USAGE_SCOPE_SELF,
    UsageExportSheetEstimate,
)
from gpustack.schemas.usage_details import (
    UsageDetailsEntity,
    UsageDetailsExportRequest,
    UsageDetailsFilters,
    UsageDetailsItem,
    UsageDetailsListParams,
    UsageDetailsMetaResponse,
    UsageDetailsResponse,
    UsageDetailsScopeParams,
    UsageDetailsSummary,
    UsageDetailsTagOption,
)
from gpustack.schemas.users import User
from gpustack.schemas.videos import video_ms_to_seconds
from gpustack.server.db import async_session
from gpustack.server.deps import CurrentUserDep, SessionDep, TenantContextDep
from gpustack.routes.usage import (
    _can_use_all_scope,
    _existing_entity_ids,
    _get_rows,
    _organization_info_by_id,
    _resolve_effective_scope,
    _self_scope_consumer_condition,
    _stream_result,
)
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
)
from gpustack.utils.tabular_export import ExportStageTimer
from gpustack.utils.usage_details_export import (
    DETAILS_EXPORT_SHEET_KEY,
    build_details_export_columns,
    details_export_column_keys,
    details_export_row_from_record,
    duration_ms as _duration_ms,
    has_legacy_video_signal as _has_legacy_video_signal,
    media_fields_from_row as _media_fields_from_row,
    operation_from_label as _operation_from_label,
)

logger = logging.getLogger(__name__)

router = APIRouter()

# Names the download (``usage_details_by_details_<dates>.xlsx``) after the
# feature it came from, the way ``usage`` names the breakdown's.
EXPORT_FILE_PREFIX = "usage_details"

# The columns every detail read projects, in no particular order — the row
# builder looks them up by name. Both tables carry exactly these (the
# archiver asserts the two layouts are identical at startup).
_ROW_COLUMNS = (
    "id",
    "date",
    "created_at",
    "started_at",
    "completed_at",
    "status_code",
    "completed",
    "request_id",
    "upstream_response_id",
    "operation",
    "request_path",
    "request_method",
    "tags",
    "ttft_ms",
    "user_id",
    "user_name",
    "model_id",
    "model_name",
    "model_route_id",
    "model_route_name",
    "consumer_principal_id",
    "provider_id",
    "provider_name",
    "provider_type",
    "cluster_id",
    "cluster_name",
    "api_key_id",
    "api_key_name",
    "api_key_is_custom",
    "prompt_token_count",
    "completion_token_count",
    "prompt_cached_token_count",
    # Generic physical-unit media columns (disambiguated by ``operation``).
    "media_count",
    "media_pixels",
    "output_duration_ms",
    "input_duration_ms",
    "input_characters",
    "media_width",
    "media_height",
)


@dataclass
class DetailsQuery:
    """The statements behind one detail request.

    Built once by :func:`_build_details_query` and shared by the JSON list,
    the meta options and the streaming export — scope resolution and the
    permission gate must not be re-implemented per route, or the export's
    visibility will drift from the list's.

    ``items_statement`` is ordered but NOT paginated; slicing is the caller's
    job (the export path deliberately never slices).
    """

    rows: Any
    summary_statement: Select
    items_statement: Select
    effective_scope: str


def _assert_details_readable(user: User, ctx: TenantContext) -> None:
    """Refuse the callers the audit list is not for.

    An ordinary user, who cannot see a whole Org's usage, is refused
    outright: a detail row names the API key behind each call, and the
    per-request trail is a management view. Worker and cluster principals
    are refused for the same reason — they authenticate as ``kind=SYSTEM``
    and reach every ``v1_base_router`` route. The in-memory platform server
    token keeps access: it is the platform-level secret and already bypasses
    tenant filters elsewhere.
    """
    user_ = ctx.user
    if (
        user_ is not None
        and getattr(user_, "kind", None) == PrincipalType.SYSTEM
        and not is_server_token_principal(user_)
    ):
        raise ForbiddenException(
            message="System principals cannot access usage details"
        )
    if not bypass_tenant_filter(ctx) and not _can_use_all_scope(user, ctx):
        raise ForbiddenException(message="No permission to access usage details")


def _resolve_details_scope(
    user: User, ctx: TenantContext, params: UsageDetailsScopeParams
) -> str:
    """The scope the caller actually gets.

    ``self`` is honoured for a signed-in admin as it is on the breakdown:
    with no Org pinned, ``bypass_tenant_filter`` is true for them, and
    answering ``self`` with ``all`` would hand a caller who asked for their
    own rows — in a file, whose trailer would then read ``scope=self`` —
    every tenant's. The platform server token is the exception: it is not
    a person and has no rows of its own, so it always gets ``all``.
    Everyone else has already passed the door check, so ``all`` is theirs;
    ``self`` narrows a manager to their own rows.
    """
    is_server_token = (
        ctx.user is not None
        and getattr(ctx.user, "kind", None) == PrincipalType.SYSTEM
        and is_server_token_principal(ctx.user)
    )
    if bypass_tenant_filter(ctx) and (
        is_server_token or params.scope != USAGE_SCOPE_SELF
    ):
        return USAGE_SCOPE_ALL
    return _resolve_effective_scope(user, ctx, params.scope)


def _scope_conditions(
    params: UsageDetailsFilters,
    user: User,
    ctx: TenantContext,
    effective_scope: str,
    model: Any,
) -> List[Any]:
    """Consumer-side visibility clauses — see the module docstring."""
    conditions: List[Any] = []
    if effective_scope == USAGE_SCOPE_SELF:
        conditions.append(model.user_id == user.id)
        if ctx.current_principal_id is not None:
            conditions.append(
                _self_scope_consumer_condition(
                    user.id, ctx.current_principal_id, model=model
                )
            )
    elif ctx.current_principal_id is not None:
        conditions.append(model.consumer_principal_id == ctx.current_principal_id)
    return conditions


def _date_conditions(params: Any, model: Any) -> List[Any]:
    """The required date range, on the row's ``date`` column."""
    return [model.date >= params.start_date, model.date <= params.end_date]


def _filter_column(model: Any, name: str):
    """The expression a filter names one row column by.

    ``status_code`` is the derived outcome (:func:`_status_code`), since the
    filter runs inside each table's ``WHERE``, before the union projects it.
    """
    return _status_code(model) if name == "status_code" else getattr(model, name)


def _entity_filters(params: Any, model: Any, filters: Sequence[tuple]) -> List[Any]:
    """Plain equality for the filters that name one row column.

    ``filters`` pairs a column with the query parameter carrying its value, so
    a reader over a narrower row can leave out the columns it does not show.
    """
    conditions: List[Any] = []
    for column_name, param_name in filters:
        value = getattr(params, param_name)
        if value is not None:
            conditions.append(_filter_column(model, column_name) == value)
    return conditions


# Column → query parameter, for every entity the audit list filters by.
_ENTITY_FILTERS = (
    ("model_route_id", "route_id"),
    ("api_key_id", "api_key_id"),
    ("user_id", "user_id"),
    ("request_id", "request_id"),
    ("status_code", "status_code"),
    ("model_name", "model_name"),
    ("provider_id", "provider_id"),
    ("cluster_id", "cluster_id"),
)


def _outcome_filters(params: Any, model: Any) -> List[Any]:
    """The request's own attributes: endpoint, outcome class, operation, tag."""
    conditions: List[Any] = []
    if params.request_path is not None:
        conditions.append(_text_match(model.request_path, params.request_path))
    if params.request_method is not None:
        conditions.append(model.request_method == params.request_method)
    if params.status is not None:
        # 2xx is success; 3xx never reaches this table (the proxy follows
        # redirects upstream) so the complement is simply "4xx or up".
        code = _filter_column(model, "status_code")
        conditions.append(
            code < 400 if params.status == USAGE_STATUS_SUCCESS else code >= 400
        )
    if params.operation:
        # Compared as text, on both tables. The hot table's ``operation`` is a
        # string column and the archive's is the native enum (the two were
        # created by different revisions), so an enum-typed parameter matches
        # one table and is a type error on the other; the stored label is the
        # enum member's name on both.
        ops = (
            list(params.operation)
            if isinstance(params.operation, (list, tuple, set))
            else [params.operation]
        )
        op_names = [op.name for op in ops]
        if len(op_names) == 1:
            conditions.append(cast(model.operation, String) == op_names[0])
        elif op_names:
            conditions.append(cast(model.operation, String).in_(op_names))
    if params.tag_key is not None:
        # One JSON key, compared as text: ``tags ->> 'k'`` on PostgreSQL /
        # openGauss and ``JSON_UNQUOTE(JSON_EXTRACT(tags, '$."k"'))`` on MySQL /
        # OceanBase. ``as_string`` is the generic JSON type's portable form of
        # "this element as text", which is what keeps this off the dialect
        # branch. Rows written without tags hold JSON ``null`` rather than SQL
        # NULL, and openGauss refuses to look into anything but a JSON object;
        # guard the extraction behind a CASE with ``ltrim`` so non-objects
        # evaluate to NULL without touching ``->>`` while leading-whitespace
        # objects still match. A value with ``*`` / ``?`` is a glob; without
        # either it is an exact match.
        is_object = func.ltrim(cast(model.tags, String)).like("{%")
        tag_value = case((is_object, model.tags[params.tag_key].as_string()))
        conditions.append(_text_match(tag_value, params.tag_value))
    return conditions


def _filter_conditions(params: UsageDetailsFilters, model: Any) -> List[Any]:
    """The caller's filters.

    Only intersects with the scope: a filter naming an entity outside the
    caller's scope simply matches nothing, so it cannot widen visibility.
    """
    return (
        _date_conditions(params, model)
        + _entity_filters(params, model, _ENTITY_FILTERS)
        + _outcome_filters(params, model)
    )


def _text_match(column: Any, pattern: str) -> Any:
    """A column against a user-typed pattern: a glob if it has wildcards.

    ``*`` and ``?`` make it a glob; anything else is an exact match, so a
    path with no wildcards in it cannot accidentally match more than the
    one the caller named.
    """
    if '*' in pattern or '?' in pattern:
        return column.like(glob_to_like(pattern), escape='\\')
    return column == pattern


def glob_to_like(pattern: str) -> str:
    """A shell-style glob as a SQL ``LIKE`` pattern.

    ``*`` matches any run of characters and ``?`` one character; everything
    else — including LIKE's own ``%`` and ``_`` and the escape character — is
    matched literally, so a user agent string such as ``python-requests/2.*``
    means what it reads as.
    """
    out = []
    for char in pattern:
        if char == '*':
            out.append('%')
        elif char == '?':
            out.append('_')
        else:
            out.append(('\\' + char) if char in ('\\', '%', '_') else char)
    return ''.join(out)


def _status_code(model: Any):
    """A row's outcome: the column where it was recorded, ``completed`` where
    it was not.

    A replica on the previous release writes rows without ``status_code``
    during a rolling upgrade. The column is therefore nullable and a NULL
    is derived here, by the rule ingest uses for a report without a code and
    the migration's backfill uses for old rows, so one request reads the
    same before and after it was archived.
    """
    return func.coalesce(
        model.status_code,
        case((model.completed.is_(True), USAGE_STATUS_OK), else_=USAGE_STATUS_ERROR),
    )


def _row_select(model: Any, archived: bool, conditions: Sequence[Any]) -> Select:
    """Project one table's rows, tagged with which table they came from.

    ``operation`` is projected as text on both sides. The models declare the
    same enum for the two tables, but the databases do not hold it that way:
    the hot table's column was created as a string by an earlier revision
    and the archive's as the native enum, and a ``UNION`` requires every
    column to have one type — PostgreSQL refuses the pair outright. Both
    store the enum member's name, which :func:`_operation_from_label` turns
    back into the member.

    ``status_code`` is projected through :func:`_status_code`, so every read
    of the union — the list, the totals, the filters, the options and the
    export — sees the derived outcome and none has to repeat the rule.
    """
    columns = [_projected(model, name) for name in _ROW_COLUMNS]
    return select(*columns, literal(archived).label("archived")).where(*conditions)


def _projected(model: Any, name: str):
    """One column of a detail row as the union projects it."""
    if name == "operation":
        return cast(getattr(model, name), String).label(name)
    if name == "status_code":
        return _status_code(model).label(name)
    return getattr(model, name)


def _request_time(rows: Any):
    """When the request finished, falling back to when the row was written.

    Coerced to ``UTCDateTime`` so the result comes back as a datetime on
    every dialect — ``coalesce`` alone leaves the type to the driver.
    """
    return type_coerce(
        func.coalesce(rows.c.completed_at, rows.c.created_at), UTCDateTime()
    )


def _table_summary_select(model: Any, conditions: Sequence[Any]) -> Select:
    """Aggregate one detail table directly, grouped by ``operation``.

    Aggregating hot and archive tables independently before ``UNION ALL``
    avoids materializing the full 35+ column row projection across both tables
    just to compute summary counts/sums, and avoids per-row operation
    ``CASE`` checks because Python maps the at-most ~9 operation buckets.
    """
    status_expr = _status_code(model)
    return (
        select(
            cast(model.operation, String).label("operation"),
            func.count(model.id).label("requests"),
            func.coalesce(
                func.sum(case((status_expr != USAGE_STATUS_OK, 1), else_=0)), 0
            ).label("failed_requests"),
            func.coalesce(func.sum(model.prompt_token_count), 0).label("input_tokens"),
            func.coalesce(func.sum(model.prompt_cached_token_count), 0).label(
                "input_cached_tokens"
            ),
            func.coalesce(func.sum(model.completion_token_count), 0).label(
                "output_tokens"
            ),
            func.coalesce(
                func.sum(model.prompt_token_count + model.completion_token_count), 0
            ).label("total_tokens"),
            func.coalesce(func.sum(model.media_count), 0).label("media_count"),
            func.coalesce(func.sum(model.media_pixels), 0).label("media_pixels"),
            func.coalesce(func.sum(model.output_duration_ms), 0).label(
                "output_duration_ms"
            ),
            func.coalesce(func.sum(model.input_duration_ms), 0).label(
                "input_duration_ms"
            ),
            func.coalesce(func.sum(model.input_characters), 0).label(
                "input_characters"
            ),
            func.coalesce(
                func.sum(
                    case(
                        (
                            and_(
                                model.operation.is_(None),
                                model.media_pixels == 0,
                                or_(
                                    and_(
                                        model.output_duration_ms.is_not(None),
                                        model.output_duration_ms > 0,
                                    ),
                                    and_(
                                        model.media_width.is_not(None),
                                        model.media_height.is_not(None),
                                    ),
                                ),
                            ),
                            model.media_count,
                        ),
                        else_=0,
                    )
                ),
                0,
            ).label("legacy_video_count"),
            func.coalesce(
                func.sum(
                    case(
                        (
                            and_(
                                status_expr == USAGE_STATUS_OK,
                                model.media_count > 0,
                                model.output_duration_ms.is_(None),
                            ),
                            1,
                        ),
                        else_=0,
                    )
                ),
                0,
            ).label("unknown_output_duration_requests"),
            func.coalesce(
                func.sum(
                    case(
                        (
                            and_(
                                status_expr == USAGE_STATUS_OK,
                                model.input_duration_ms.is_(None),
                            ),
                            1,
                        ),
                        else_=0,
                    )
                ),
                0,
            ).label("unknown_input_duration_requests"),
        )
        .where(*conditions)
        .group_by(model.operation)
    )


def _build_statements(
    params: Any,
    user: User,
    ctx: TenantContext,
    effective_scope: str,
    *,
    filters: Callable[[Any], List[Any]],
    with_filters: bool = True,
) -> DetailsQuery:
    """The statements behind one read of ``model_usage_details``.

    Carries no permission decision of its own: the caller has already decided
    who gets in and which scope they get, and hands the row filters in as a
    function so a reader over fewer columns can match them its own way.

    ``with_filters=False`` yields the scope-and-date-range-only statements
    the filter options are derived from, so an option never names an entity
    whose rows the caller cannot see.
    """

    def conditions(model: Any) -> List[Any]:
        clauses = _scope_conditions(params, user, ctx, effective_scope, model)
        if with_filters:
            return clauses + _date_conditions(params, model) + filters(model)
        return clauses + _date_conditions(params, model)

    hot_conditions = conditions(ModelUsageDetails)
    archive_conditions = conditions(ModelUsageDetailsArchive)

    # Both tables, always — see the module docstring for why the cutoff
    # cannot decide this.
    base = _row_select(ModelUsageDetails, False, hot_conditions).union_all(
        _row_select(ModelUsageDetailsArchive, True, archive_conditions)
    )
    rows = base.subquery("usage_details_rows")

    summary_statement = _table_summary_select(
        ModelUsageDetails, hot_conditions
    ).union_all(_table_summary_select(ModelUsageDetailsArchive, archive_conditions))

    # The request time is projected alongside the row's own columns so the
    # builder reads one value instead of re-deriving it per row.
    items_statement = select(rows, _request_time(rows).label("request_time")).order_by(
        _request_time(rows).desc(), rows.c.id.desc()
    )
    return DetailsQuery(
        rows=rows,
        summary_statement=summary_statement,
        items_statement=items_statement,
        effective_scope=effective_scope,
    )


def _build_details_query(
    user: User,
    ctx: TenantContext,
    params: UsageDetailsScopeParams,
    *,
    with_filters: bool = True,
) -> DetailsQuery:
    """Resolve scope, check permission and build the detail statements."""
    _assert_details_readable(user, ctx)
    effective_scope = _resolve_details_scope(user, ctx, params)
    if (
        effective_scope == USAGE_SCOPE_SELF
        and getattr(params, "user_id", None) is not None
        and params.user_id != user.id
    ):
        raise ForbiddenException(message="No permission to filter by user")
    return _build_statements(
        params,
        user,
        ctx,
        effective_scope,
        filters=lambda model: _entity_filters(params, model, _ENTITY_FILTERS)
        + _outcome_filters(params, model),
        with_filters=with_filters,
    )


def _summary_from_rows(rows: Sequence[Any]) -> UsageDetailsSummary:
    if not rows:
        return UsageDetailsSummary()
    requests = 0
    failed_requests = 0
    input_tokens = 0
    input_cached_tokens = 0
    output_tokens = 0
    total_tokens = 0
    image_count = 0
    image_pixels = 0
    video_count = 0
    video_duration_ms = 0
    video_unknown_duration_requests = 0
    audio_characters = 0
    audio_duration_ms = 0
    audio_unknown_duration_requests = 0

    for row in rows:
        requests += int(getattr(row, "requests", 0) or 0)
        failed_requests += int(getattr(row, "failed_requests", 0) or 0)
        input_tokens += int(getattr(row, "input_tokens", 0) or 0)
        input_cached_tokens += int(getattr(row, "input_cached_tokens", 0) or 0)
        output_tokens += int(getattr(row, "output_tokens", 0) or 0)
        total_tokens += int(getattr(row, "total_tokens", 0) or 0)

        op = _operation_from_label(getattr(row, "operation", None))
        row_media_count = int(getattr(row, "media_count", 0) or 0)
        row_media_pixels = int(getattr(row, "media_pixels", 0) or 0)
        row_output_duration_ms = int(getattr(row, "output_duration_ms", 0) or 0)
        row_input_duration_ms = int(getattr(row, "input_duration_ms", 0) or 0)
        row_input_characters = int(getattr(row, "input_characters", 0) or 0)
        row_unknown_output = int(
            getattr(row, "unknown_output_duration_requests", 0) or 0
        )
        row_unknown_input = int(getattr(row, "unknown_input_duration_requests", 0) or 0)

        if op == OperationEnum.IMAGE_GENERATION:
            image_count += row_media_count
            image_pixels += row_media_pixels
        elif op == OperationEnum.VIDEO_GENERATION:
            video_count += row_media_count
            video_duration_ms += row_output_duration_ms
            video_unknown_duration_requests += row_unknown_output
        elif op == OperationEnum.AUDIO_SPEECH:
            audio_characters += row_input_characters
        elif op == OperationEnum.AUDIO_TRANSCRIPTION:
            audio_duration_ms += row_input_duration_ms
            audio_unknown_duration_requests += row_unknown_input
        elif op is None:
            image_pixels += row_media_pixels
            video_duration_ms += row_output_duration_ms
            audio_characters += row_input_characters
            audio_duration_ms += row_input_duration_ms
            raw_legacy_video_count = getattr(row, "legacy_video_count", None)
            if raw_legacy_video_count is not None:
                row_legacy_video_count = int(raw_legacy_video_count or 0)
                video_count += row_legacy_video_count
                image_count += max(row_media_count - row_legacy_video_count, 0)
            elif _has_legacy_video_signal(
                row_media_pixels,
                row_output_duration_ms,
                getattr(row, "media_width", None),
                getattr(row, "media_height", None),
            ):
                video_count += row_media_count
            else:
                image_count += row_media_count

    return UsageDetailsSummary(
        requests=requests,
        failed_requests=failed_requests,
        input_tokens=input_tokens,
        input_cached_tokens=input_cached_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        image_count=image_count,
        image_pixels=image_pixels,
        video_count=video_count,
        video_seconds=video_ms_to_seconds(video_duration_ms),
        video_unknown_duration_requests=video_unknown_duration_requests,
        audio_characters=audio_characters,
        audio_seconds=audio_ms_to_seconds(audio_duration_ms),
        audio_unknown_duration_requests=audio_unknown_duration_requests,
    )


def _build_item(row: Any, org_info_by_id: Dict[int, tuple]) -> UsageDetailsItem:
    """One projected row → one response item.

    Names come from the row's own snapshots (they survive the entity's
    deletion); only the consumer tenant has no snapshot on a detail row, so
    its name is the live principal's and ``deleted`` means that principal no
    longer resolves.
    """
    started_at = row.started_at
    completed_at = row.completed_at
    duration_ms = _duration_ms(started_at, completed_at)
    prompt_tokens = int(row.prompt_token_count or 0)
    completion_tokens = int(row.completion_token_count or 0)
    operation = _operation_from_label(row.operation)
    (
        image_count,
        image_pixels,
        video_count,
        video_seconds,
        video_width,
        video_height,
        audio_characters,
        audio_seconds,
    ) = _media_fields_from_row(row, operation)

    def entity(entity_id: Any, **fields: Any) -> Optional[UsageDetailsEntity]:
        if entity_id is None:
            return None
        return UsageDetailsEntity(id=entity_id, **fields)

    live_org = org_info_by_id.get(row.consumer_principal_id)
    return UsageDetailsItem(
        id=row.id,
        time=row.request_time,
        started_at=started_at,
        completed_at=completed_at,
        duration_ms=duration_ms,
        status_code=row.status_code,
        completed=bool(row.completed),
        request_id=row.request_id,
        upstream_response_id=row.upstream_response_id,
        operation=operation,
        request_path=row.request_path,
        request_method=row.request_method,
        tags=dict(row.tags) if row.tags else {},
        model_id=row.model_id,
        model_name=row.model_name,
        route=entity(row.model_route_id, name=row.model_route_name),
        api_key=entity(
            row.api_key_id,
            name=row.api_key_name,
            user_id=row.user_id,
            user_name=row.user_name,
        ),
        user=entity(row.user_id, name=row.user_name),
        organization=entity(
            row.consumer_principal_id,
            name=live_org[0] if live_org else None,
            deleted=live_org is None,
        ),
        provider_name=row.provider_name,
        provider_type=row.provider_type,
        cluster_name=row.cluster_name,
        input_tokens=prompt_tokens,
        input_cached_tokens=int(row.prompt_cached_token_count or 0),
        output_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        image_count=image_count,
        image_pixels=image_pixels,
        video_count=video_count,
        video_seconds=video_seconds,
        video_width=video_width,
        video_height=video_height,
        audio_characters=audio_characters,
        audio_seconds=audio_seconds,
        ttft_ms=row.ttft_ms,
        archived=bool(row.archived),
    )


async def _org_info_for(session, rows) -> Dict[int, tuple]:
    # A page repeats the same few tenants on most of its rows.
    ids = list(
        dict.fromkeys(
            r.consumer_principal_id for r in rows if r.consumer_principal_id is not None
        )
    )
    if not ids:
        return {}
    return await _organization_info_by_id(session, ids)


# Item attribute → the live model whose row proves the entity still exists.
# Every id on a detail row is FK-less, so a deleted entity keeps its id and
# the read path resolves existence to tag it — the breakdown's convention.
_ITEM_ENTITY_MODELS = (
    ("route", ModelRoute),
    ("api_key", ApiKey),
    ("user", Principal),
)


class _EntityExistence:
    """Which referenced entities still exist, remembered for one read.

    A page repeats the same few routes and keys on every row, and an export
    repeats them on every batch, so each id is looked up once. Absence is
    cached too: a deleted entity is exactly the id that would otherwise be
    re-queried on every batch.
    """

    def __init__(self) -> None:
        self._existing: Dict[str, set] = {
            attr: set() for attr, _ in _ITEM_ENTITY_MODELS
        }
        self._checked: Dict[str, set] = {attr: set() for attr, _ in _ITEM_ENTITY_MODELS}

    async def resolve(self, session, items: List[UsageDetailsItem]) -> None:
        for attr, model in _ITEM_ENTITY_MODELS:
            ids = {
                getattr(item, attr).id
                for item in items
                if getattr(item, attr) is not None
            }
            missing = ids - self._checked[attr]
            if missing:
                self._existing[attr] |= await _existing_entity_ids(
                    session, model, list(missing)
                )
                self._checked[attr] |= missing
            for item in items:
                entity = getattr(item, attr)
                if entity is not None:
                    entity.deleted = entity.id not in self._existing[attr]


def _mark_deleted(options: List[UsageDetailsEntity], existing: set) -> None:
    for option in options:
        option.deleted = option.id not in existing


def _tag_documents(tags_column: Any, session) -> Any:
    """The tag column as the text its documents are told apart by.

    One document always renders as one text within a column, on every
    supported database. On MySQL and OceanBase that text comes out under the
    connection's case-insensitive collation, so ``DISTINCT`` merges two
    documents that differ only in the case of a value (``Python`` and
    ``python``) and one of the two options is lost — while the tag filter,
    which compares the JSON value itself, keeps them apart and matches only
    the one that was asked for. The comparison is made binary there, so the
    options and the filter agree.
    """
    document = cast(tags_column, String)
    if session.get_bind().dialect.name == "mysql":
        document = cast(document, LargeBinary)
    return document


async def _tag_options(
    session, tags_column: Any
) -> Tuple[List[UsageDetailsTagOption], bool]:
    """Every ``key: value`` tag pair that appears in the visible rows.

    The distinct documents are taken as text: DISTINCT over a JSON column is
    not portable (PostgreSQL's ``json`` has no equality operator, and
    jsonb_each / JSON_TABLE exist on one side only), while one document always
    renders as one text within a column. DISTINCT over key/value pairs is not
    an option either, so the pairs are flattened here. The set of distinct tag
    combinations is the set of distinct clients, not of requests, so it
    usually stays small next to the row count — but a caller controls their
    own user agent, and one who varies it on every request makes every
    document distinct. The options are a pick-list, so they are bounded and
    streamed rather than collected whole.

    Returns the pairs and whether any was left out: one document past the
    cap is read on purpose, so the flag is set only when the subset really
    is one. The caller is told through the meta response, since a tag filter
    typed by hand matches rows the pick-list does not offer.
    """
    document = _tag_documents(tags_column, session)
    statement = (
        select(document.label("tags"))
        .where(tags_column.is_not(None))
        .distinct()
        # In text order, so the subset a limit leaves is the same from one
        # call to the next.
        .order_by(document)
        .limit(_MAX_TAG_DOCUMENTS + 1)
    )
    tags: Dict[tuple, UsageDetailsTagOption] = {}
    documents = 0
    truncated = False
    # Off a cursor: the documents are caller-influenced, so they are never
    # collected before they are counted.
    result = await session.stream(statement)
    try:
        async for row in result:
            if documents >= _MAX_TAG_DOCUMENTS:
                # The document past the cap: proof of more, not an option.
                truncated = True
                break
            # Each row is a one-column Row; unpack it so the JSON text, not
            # the Row wrapper (whose ``items`` is its own method), is what is
            # parsed. A row written with no tags holds JSON ``null`` rather
            # than SQL NULL (the ORM stores a Python ``None`` that way), which
            # ``IS NOT NULL`` does not filter: nothing to iterate, not an
            # error.
            pairs = (json.loads(row[0]) or {}) if row[0] else {}
            documents += 1
            for key, value in pairs.items():
                pair = (key, value)
                if pair in tags:
                    # Seen in an earlier document: nothing is left out.
                    continue
                if len(tags) >= _MAX_TAG_PAIRS:
                    truncated = True
                    continue
                tags[pair] = UsageDetailsTagOption(key=key, value=value)
    finally:
        await result.close()
    if truncated:
        _warn_tag_options_truncated(documents, len(tags))
    return list(tags.values()), truncated


# What the tag filter offers at most. A pick-list longer than this is not
# one anybody picks from, and the documents are caller-influenced.
_MAX_TAG_DOCUMENTS = 1000
_MAX_TAG_PAIRS = 2000

# The truncation warning is request-scoped, and a client that varies a header
# on every request trips it on each meta call. Logged this often at most.
_TAG_OPTIONS_WARN_INTERVAL = 3600
_tag_options_warned_at: Optional[float] = None


def _warn_tag_options_truncated(documents: int, pairs: int) -> None:
    global _tag_options_warned_at
    now = monotonic()
    last = _tag_options_warned_at
    if last is not None and now - last < _TAG_OPTIONS_WARN_INTERVAL:
        return
    _tag_options_warned_at = now
    logger.warning(
        "usage tag options truncated: %d documents, %d pairs; the filter "
        "offers a subset of the tags in range",
        documents,
        pairs,
    )


@router.get("/details", response_model=UsageDetailsResponse)
async def get_usage_details(
    params: Annotated[UsageDetailsListParams, Query()],
    session: SessionDep,
    user: CurrentUserDep,
    ctx: TenantContextDep,
):
    """One page of per-request rows over the filtered set."""
    query = _build_details_query(user, ctx, params)
    summary = _summary_from_rows(await _get_rows(session, query.summary_statement))

    total = summary.requests
    offset = (params.page - 1) * params.perPage
    if offset >= total:
        rows = []
    else:
        items_statement = query.items_statement.offset(offset).limit(params.perPage)
        rows = await _get_rows(session, items_statement)
    org_info_by_id = await _org_info_for(session, rows)
    items = [_build_item(row, org_info_by_id) for row in rows]
    await _EntityExistence().resolve(session, items)

    return UsageDetailsResponse(
        pagination=Pagination(
            page=params.page,
            perPage=params.perPage,
            total=total,
            totalPage=ceil(total / params.perPage) if total else 0,
        ),
        summary=summary,
        items=items,
    )


@router.get("/details/meta", response_model=UsageDetailsMetaResponse)
async def get_usage_details_meta(
    params: Annotated[UsageDetailsScopeParams, Query()],
    session: SessionDep,
    user: CurrentUserDep,
    ctx: TenantContextDep,
):
    """Routes, API keys and users that appear in the caller's visible rows.

    Takes only the date range and scope: these options are what the entity
    filters are chosen from, so accepting the filters here would hide every
    option but the selected one.
    """
    query = _build_details_query(user, ctx, params, with_filters=False)
    rows = query.rows

    route_rows = await _get_rows(
        session,
        select(rows.c.model_route_id, rows.c.model_route_name)
        .where(rows.c.model_route_id.is_not(None))
        .distinct()
        .order_by(rows.c.model_route_name),
    )
    routes = [
        UsageDetailsEntity(id=r.model_route_id, name=r.model_route_name)
        for r in route_rows
    ]
    _mark_deleted(
        routes, await _existing_entity_ids(session, ModelRoute, [r.id for r in routes])
    )

    key_rows = await _get_rows(
        session,
        select(
            rows.c.api_key_id,
            rows.c.api_key_name,
            rows.c.user_id,
            rows.c.user_name,
        )
        .where(rows.c.api_key_id.is_not(None))
        .distinct()
        .order_by(rows.c.api_key_name, rows.c.user_name),
    )
    # A renamed key leaves several name snapshots behind; keep the first.
    api_keys: List[UsageDetailsEntity] = []
    seen_keys = set()
    for r in key_rows:
        if r.api_key_id in seen_keys:
            continue
        seen_keys.add(r.api_key_id)
        api_keys.append(
            UsageDetailsEntity(
                id=r.api_key_id,
                name=r.api_key_name,
                user_id=r.user_id,
                user_name=r.user_name,
            )
        )
    _mark_deleted(
        api_keys, await _existing_entity_ids(session, ApiKey, [k.id for k in api_keys])
    )

    users: List[UsageDetailsEntity] = []
    if query.effective_scope == USAGE_SCOPE_ALL:
        user_rows = await _get_rows(
            session,
            select(rows.c.user_id, rows.c.user_name)
            .where(rows.c.user_id.is_not(None))
            .distinct()
            .order_by(rows.c.user_name),
        )
        users = [UsageDetailsEntity(id=r.user_id, name=r.user_name) for r in user_rows]
        _mark_deleted(
            users, await _existing_entity_ids(session, Principal, [u.id for u in users])
        )

    # The serving side: external providers and clusters, each also a filter
    # option. Names are the row's snapshot (a renamed entity leaves its old
    # name on its old rows, as routes do), the first per id wins, and a
    # deleted one is tagged the way the route options are.
    async def _named_options(id_col, name_col, live_model) -> List[UsageDetailsEntity]:
        option_rows = await _get_rows(
            session,
            select(id_col, name_col)
            .where(id_col.is_not(None))
            .distinct()
            .order_by(name_col),
        )
        options: Dict[int, UsageDetailsEntity] = {}
        for r in option_rows:
            options.setdefault(r[0], UsageDetailsEntity(id=r[0], name=r[1]))
        result = list(options.values())
        _mark_deleted(
            result, await _existing_entity_ids(session, live_model, list(options))
        )
        return result

    providers = await _named_options(
        rows.c.provider_id, rows.c.provider_name, ModelProvider
    )
    clusters = await _named_options(rows.c.cluster_id, rows.c.cluster_name, Cluster)

    # Deployment names, in the order they are offered.
    model_rows = await _get_rows(
        session,
        select(rows.c.model_name).distinct().order_by(rows.c.model_name),
    )
    models = [r[0] for r in model_rows]

    # The codes that actually appear, for the status filter's captions.
    code_rows = await _get_rows(
        session, select(rows.c.status_code).distinct().order_by(rows.c.status_code)
    )
    status_codes = [r[0] for r in code_rows]

    tags, tags_truncated = await _tag_options(session, rows.c.tags)

    return UsageDetailsMetaResponse(
        routes=routes,
        api_keys=api_keys,
        users=users,
        models=models,
        providers=providers,
        clusters=clusters,
        status_codes=status_codes,
        tags=tags,
        tags_truncated=tags_truncated,
    )


class _OrgInfoCache:
    """Consumer-tenant names remembered across batches of one export.

    The names come from the enrichment session, which is a second connection:
    it cannot be the one holding the export cursor open.
    """

    def __init__(self) -> None:
        self._org_info: Dict[int, tuple] = {}
        self._checked_orgs: set = set()

    async def resolve(self, rows: Sequence[Any], session) -> Dict[int, tuple]:
        missing = {
            r.consumer_principal_id
            for r in rows
            if r.consumer_principal_id is not None
            and r.consumer_principal_id not in self._checked_orgs
        }
        if missing:
            self._org_info.update(
                await _organization_info_by_id(session, list(missing))
            )
            self._checked_orgs |= missing
        return self._org_info


async def _stream_rows(
    session,
    query: DetailsQuery,
    build_batch: Callable[[Sequence[Any], Any], List[Sequence[Any]]],
    label: str,
    total: int,
    *,
    enrich: Optional[Callable[[Sequence[Any], Any], Any]] = None,
) -> AsyncIterator[Sequence[Any]]:
    """Yield export rows straight off a server-side cursor.

    Optional ``enrich`` runs on a second connection (the first holds the
    cursor open) and may memoize what it resolves across batches. Row
    flattening runs on a worker thread so building each batch does not stall
    the event loop.

    The stream stops at ``total``, the count the export was planned with. The
    count and the cursor are two statements, and on a database that takes a
    new snapshot per statement a request committed in between is in the
    cursor and not in the count: the list is newest first, so it lands at
    the head and pushes the oldest rows past ``total``. Uncapped, a CSV
    could exceed the row limit under a trailer that reports fewer rows, and
    a split export — which takes ``ceil(total / limit)`` slices and no more
    — would leave rows in none of its files.
    """
    timer = ExportStageTimer()
    rows_out = 0
    batches = 0

    if total <= 0:
        logger.info(
            "%s export streamed: rows=0 batches=0 %s",
            label,
            timer.summary(),
        )
        return

    @contextlib.asynccontextmanager
    async def _enricher():
        if enrich is None:
            yield None
            return
        async with async_session() as enrich_session:
            yield enrich_session

    async with _enricher() as enrich_session:
        result = await _stream_result(session, query.items_statement)
        try:
            partitions = result.partitions(envs.USAGE_EXPORT_STREAM_CHUNK_ROWS)
            while rows_out < total:
                with timer.stage("query" if batches == 0 else "fetch"):
                    partition = await anext(partitions, None)
                if partition is None:
                    break
                batches += 1
                remaining = total - rows_out
                batch_rows = list(partition[:remaining])
                partition = None
                enriched = None
                if enrich is not None:
                    with timer.stage("enrich"):
                        enriched = await enrich(batch_rows, enrich_session)
                with timer.stage("build"):
                    export_rows = await asyncio.to_thread(
                        build_batch, batch_rows, enriched
                    )
                batch_rows = None
                for row in export_rows:
                    yield row
                    rows_out += 1
                export_rows = None
        finally:
            # Reached on the normal end of the stream and on an abandoned
            # download alike: the cursor is server-side, so leaving it open
            # holds a connection for as long as the pool takes to notice.
            await result.close()

    logger.info(
        "%s export streamed: rows=%d batches=%d %s",
        label,
        rows_out,
        batches,
        timer.summary(),
    )


def _build_details_export_batch(
    rows: Sequence[Any], org_info: Dict[int, tuple]
) -> List[Sequence[Any]]:
    return [details_export_row_from_record(row, org_info) for row in rows]


async def _stream_details_rows(
    session, query: DetailsQuery, total: int
) -> AsyncIterator[Sequence[Any]]:
    """The audit list's export rows: ``total`` is the count it was planned with."""
    org_cache = _OrgInfoCache()
    async for row in _stream_rows(
        session,
        query,
        _build_details_export_batch,
        "usage details",
        total,
        enrich=org_cache.resolve,
    ):
        yield row


async def _export_plan(
    session, user: User, ctx: TenantContext, request: UsageDetailsExportRequest
) -> tuple:
    """The sized query behind an export; the door check is the list's own."""
    query = _build_details_query(user, ctx, request)
    summary = _summary_from_rows(await _get_rows(session, query.summary_statement))
    return query, summary


async def _export_query_response(
    request, *, prefix, sheet_key, total, columns, stream, context
):
    """One single-table export as a download, under the shared row limit.

    Decides nothing about who gets in or what is read: the statements behind
    ``stream`` and the row count are the caller's, and this only wraps them
    in the file the export flow delivers.
    """

    def plans() -> List[ExportSheetPlan]:
        return [
            ExportSheetPlan(
                key=sheet_key,
                name=None,
                columns=columns,
                total=total,
                rows=partial(stream),
            )
        ]

    if total > envs.USAGE_EXPORT_MAX_ROWS:
        if request.split == USAGE_EXPORT_SPLIT_AUTO:
            return split_export_response(
                plans(),
                request=request,
                prefix=prefix,
                context=context,
                limit=envs.USAGE_EXPORT_MAX_ROWS,
                export_format=request.format,
            )
        members = sum(
            export_split_plan({sheet_key: total}, envs.USAGE_EXPORT_MAX_ROWS).values()
        )
        raise export_too_large(
            request,
            sheet_key,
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
        export_format=effective_export_format(request.format, [total]),
        context=context,
    )


@router.post("/details/export")
async def export_usage_details(
    session: SessionDep,
    user: CurrentUserDep,
    ctx: TenantContextDep,
    request: UsageDetailsExportRequest,
):
    """Stream the full filtered result set as a downloadable file."""
    query, summary = await _export_plan(session, user, ctx, request)
    return await _export_query_response(
        request,
        prefix=EXPORT_FILE_PREFIX,
        sheet_key=DETAILS_EXPORT_SHEET_KEY,
        total=summary.requests,
        columns=build_details_export_columns(),
        stream=partial(_stream_details_rows, session, query, summary.requests),
        context=trailer_context(query.effective_scope, ctx.current_principal_id),
    )


@router.post("/details/export/estimate")
async def estimate_usage_details_export(
    session: SessionDep,
    user: CurrentUserDep,
    ctx: TenantContextDep,
    request: UsageDetailsExportRequest,
):
    """Row count for an export the user has not committed to yet."""
    _, summary = await _export_plan(session, user, ctx, request)
    estimate = UsageExportSheetEstimate(
        key=DETAILS_EXPORT_SHEET_KEY,
        total=summary.requests,
        columns=export_columns_payload(
            details_export_column_keys(), build_details_export_columns()
        ),
    )
    return build_export_estimate(request, [estimate], summary.requests)
