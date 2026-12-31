"""A user's own requests: the list, its filter options and its export.

The other reader of ``model_usage_details`` beside ``routes.usage_details``.
The audit list answers "what did this Org call and with which key"; this
answers "what did I call and what did it cost me" for a user who cannot see
an Org's usage at all — until now they had the daily rollup on the Usage
page and nothing to open it up into.

Three things this module has to get right:

* **The rows are the caller's own, always.** There is no ``scope`` to choose:
  the statements are pinned to ``user_id`` = the caller and to the
  breakdown's ``self`` consumer predicate, whatever parameters arrive.

* **A separate door, with no exception.** Every SYSTEM principal is refused,
  the platform server token included — a token has no requests of its own,
  and the audit list is where a platform-wide reader belongs.

* **Less is shown than the row carries, by type.** The item is
  ``UsageRequestItem`` and the file columns are its own: what a request was
  sent through (the deployment, provider, cluster behind the name that was
  asked for), who else it involved and the key's access key are not in them,
  so they cannot be returned by forgetting to blank them. The statements,
  the archive union, the outcome filters and the export delivery are the
  audit list's, shared, so the two cannot drift on what a request is.

The management filters (another user, the route, the provider, the cluster)
are refused by the parameter models rather than accepted and ignored; see
``gpustack.schemas.usage_requests``.
"""

import logging
from functools import partial
from math import ceil
from typing import Annotated, Any, AsyncIterator, Dict, List, Sequence

from fastapi import APIRouter, Query
from sqlalchemy import String, case, cast, func, literal, select

from gpustack.api.exceptions import ForbiddenException
from gpustack.api.tenant import TenantContext
from gpustack.schemas.api_keys import ApiKey
from gpustack.schemas.common import Pagination
from gpustack.schemas.principals import PrincipalType
from gpustack.schemas.usage import USAGE_SCOPE_SELF, UsageExportSheetEstimate
from gpustack.schemas.usage_requests import (
    UsageRequestItem,
    UsageRequestKey,
    UsageRequestsExportRequest,
    UsageRequestsListParams,
    UsageRequestsMeta,
    UsageRequestsParams,
    UsageRequestsResponse,
)
from gpustack.schemas.users import User
from gpustack.server.deps import CurrentUserDep, SessionDep, TenantContextDep
from gpustack.routes.usage import _existing_entity_ids, _get_rows
from gpustack.routes.usage_details import (
    DetailsQuery,
    _build_statements,
    _entity_filters,
    _export_query_response,
    _operation_from_label,
    _outcome_filters,
    _stream_rows,
    _summary_from_rows,
    _tag_options,
)
from gpustack.utils.export_delivery import trailer_context
from gpustack.utils.export_limits import (
    build_export_estimate,
    export_columns_payload,
)
from gpustack.utils.usage_details_export import (
    duration_ms as _duration_ms,
    media_fields_from_row as _media_fields_from_row,
)
from gpustack.utils.usage_requests_export import (
    REQUESTS_EXPORT_SHEET_KEY,
    build_requests_export_columns,
    requests_export_column_keys,
    requests_export_row_from_record,
)

logger = logging.getLogger(__name__)

router = APIRouter()

# Names the download (``usage_requests_by_requests_<dates>.xlsx``) after the
# endpoint that produced it.
EXPORT_FILE_PREFIX = "usage_requests"

# Column → query parameter, for the filters that name one column of the
# caller's own row. The audit list's other entity filters describe somebody
# else or the serving side and are refused by the parameter models.
_REQUEST_FILTERS = (
    ("api_key_id", "api_key_id"),
    ("request_id", "request_id"),
    ("status_code", "status_code"),
)


def _assert_requests_readable(user: User, ctx: TenantContext) -> None:
    """Refuse the callers this list is not for.

    Worker, cluster and platform-token principals authenticate as
    ``kind=SYSTEM`` and reach every ``v1_base_router`` route. None of them is
    a person with requests of their own, so none gets in — there is no
    server-token exception here, unlike the audit list.
    """
    user_ = ctx.user
    if user_ is not None and getattr(user_, "kind", None) == PrincipalType.SYSTEM:
        raise ForbiddenException(message="Only a user can list their own requests")


def _id_label(route_id: Any):
    # ``'#' || id`` on PostgreSQL / openGauss and ``CONCAT('#', id)`` on
    # MySQL / OceanBase: SQLAlchemy renders its own for each.
    return literal("#", String) + cast(route_id, String)


def _displayed_model(model: Any):
    """The name the caller addressed: the route's, else the deployment's.

    A routed request names the deployment that actually answered in
    ``model_name``; which deployment (or external provider) sits behind a
    route is what an operator configures, not what the caller asked for.

    A route deleted before the row was written leaves its id on the row and
    no name. That is still a routed request, so it is shown by its id —
    ``#<id>``, the way a deleted entity is shown elsewhere — and never by
    the deployment behind it.

    This is the SQL half of one rule; :func:`_shown_model` is its Python
    half, and the two are edited together.
    """
    route_id, route_name = model.model_route_id, model.model_route_name
    return case(
        (
            route_id.is_not(None),
            func.coalesce(func.nullif(route_name, ""), _id_label(route_id)),
        ),
        else_=model.model_name,
    )


def _shown_model(row: Any) -> str:
    """``_displayed_model`` on a projected row, by the same rule.

    The Python half of :func:`_displayed_model`; a change to one is a change
    to the other, or the list and its summary would disagree on the name
    shown. ``test_the_model_shown_is_one_rule_in_sql_and_in_python`` holds
    the two side by side.
    """
    if row.model_route_id is not None:
        return row.model_route_name or f"#{row.model_route_id}"
    return row.model_name


def _build_requests_query(
    user: User,
    ctx: TenantContext,
    params: UsageRequestsParams,
    *,
    with_filters: bool = True,
) -> DetailsQuery:
    """The caller's own rows under the caller's filters.

    The scope is not read from the parameters: it is ``self``, so the
    statements are pinned to ``user_id`` = the caller and to the ``self``
    consumer predicate whatever arrives.
    """
    _assert_requests_readable(user, ctx)

    def filters(model: Any) -> List[Any]:
        conditions = _entity_filters(params, model, _REQUEST_FILTERS)
        if params.model_name is not None:
            # Matched on the name the list shows, not on the deployment that
            # answered behind a route.
            conditions.append(_displayed_model(model) == params.model_name)
        return conditions + _outcome_filters(params, model)

    return _build_statements(
        params, user, ctx, USAGE_SCOPE_SELF, filters=filters, with_filters=with_filters
    )


def _build_request_item(row: Any) -> UsageRequestItem:
    """One projected row → one of the caller's own requests."""
    started_at = row.started_at
    completed_at = row.completed_at
    duration_ms = _duration_ms(started_at, completed_at)
    input_tokens = int(row.prompt_token_count or 0)
    output_tokens = int(row.completion_token_count or 0)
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
    return UsageRequestItem(
        request_id=row.request_id,
        upstream_response_id=row.upstream_response_id,
        time=row.request_time,
        started_at=started_at,
        completed_at=completed_at,
        duration_ms=duration_ms,
        status_code=row.status_code,
        completed=bool(row.completed),
        operation=operation,
        request_path=row.request_path,
        request_method=row.request_method,
        tags=dict(row.tags) if row.tags else {},
        model=_shown_model(row),
        api_key=(
            UsageRequestKey(id=row.api_key_id, name=row.api_key_name)
            if row.api_key_id is not None
            else None
        ),
        input_tokens=input_tokens,
        input_cached_tokens=int(row.prompt_cached_token_count or 0),
        output_tokens=output_tokens,
        total_tokens=input_tokens + output_tokens,
        image_count=image_count,
        image_pixels=image_pixels,
        video_count=video_count,
        video_seconds=video_seconds,
        video_width=video_width,
        video_height=video_height,
        audio_characters=audio_characters,
        audio_seconds=audio_seconds,
        ttft_ms=row.ttft_ms,
    )


class _RequestKeyExistence:
    """Which of the caller's keys still exist, remembered for one read.

    An export repeats the same few keys on every batch, so each id is looked
    up once; absence is cached too, a deleted key being exactly the id that
    would otherwise be re-queried on every batch.
    """

    def __init__(self) -> None:
        self._checked: set = set()
        self._existing: set = set()

    async def resolve(self, session, items: List[UsageRequestItem]) -> None:
        """Mark the keys on a page of items."""
        await self.mark(session, [i.api_key for i in items if i.api_key is not None])

    async def mark(self, session, keys) -> None:
        ids = {key.id for key in keys}
        missing = ids - self._checked
        if missing:
            self._existing |= await _existing_entity_ids(session, ApiKey, list(missing))
            self._checked |= missing
        for key in keys:
            key.deleted = key.id not in self._existing


def _build_request_export_batch(rows: Sequence[Any], _: Any) -> List[Sequence[Any]]:
    return [requests_export_row_from_record(row, _shown_model(row)) for row in rows]


async def _stream_request_rows(
    session, query: DetailsQuery, total: int
) -> AsyncIterator[Any]:
    """The own-requests export rows, built with the same field rules as the list.

    ``total`` is the count the export was planned with; the stream stops
    there, for the reason ``usage_details._stream_rows`` gives.
    """
    async for row in _stream_rows(
        session, query, _build_request_export_batch, "own requests", total
    ):
        yield row


@router.get("/requests", response_model=UsageRequestsResponse)
async def get_usage_requests(
    params: Annotated[UsageRequestsListParams, Query()],
    session: SessionDep,
    user: CurrentUserDep,
    ctx: TenantContextDep,
):
    """One page of the caller's own requests."""
    query = _build_requests_query(user, ctx, params)
    summary = _summary_from_rows(await _get_rows(session, query.summary_statement))

    total = summary.requests
    offset = (params.page - 1) * params.perPage
    if offset >= total:
        rows = []
    else:
        items_statement = query.items_statement.offset(offset).limit(params.perPage)
        rows = await _get_rows(session, items_statement)
    items = [_build_request_item(row) for row in rows]
    await _RequestKeyExistence().resolve(session, items)

    return UsageRequestsResponse(
        pagination=Pagination(
            page=params.page,
            perPage=params.perPage,
            total=total,
            totalPage=ceil(total / params.perPage) if total else 0,
        ),
        summary=summary,
        items=items,
    )


@router.get("/requests/meta", response_model=UsageRequestsMeta)
async def get_usage_requests_meta(
    params: Annotated[UsageRequestsParams, Query()],
    session: SessionDep,
    user: CurrentUserDep,
    ctx: TenantContextDep,
):
    """The caller's own keys, model names, outcome codes and tags in the range.

    Takes the date range alone: these options are what the filters are chosen
    from, so accepting the filters here would hide every option but the
    selected one. ``tags`` is a bounded subset of the pairs in range, and
    ``tags_truncated`` says when it is one.
    """
    query = _build_requests_query(user, ctx, params, with_filters=False)
    rows = query.rows

    key_rows = await _get_rows(
        session,
        select(rows.c.api_key_id, rows.c.api_key_name)
        .where(rows.c.api_key_id.is_not(None))
        .distinct()
        .order_by(rows.c.api_key_name, rows.c.api_key_id),
    )
    # A renamed key leaves several name snapshots behind; keep the first.
    api_keys: Dict[int, UsageRequestKey] = {}
    for r in key_rows:
        api_keys.setdefault(
            r.api_key_id, UsageRequestKey(id=r.api_key_id, name=r.api_key_name)
        )
    keys = list(api_keys.values())
    await _RequestKeyExistence().mark(session, keys)

    # The names the list shows, which is what ``model_name`` matches on.
    shown = _displayed_model(rows.c)
    model_rows = await _get_rows(
        session, select(shown.label("model")).distinct().order_by(shown)
    )

    # The codes that actually appear, for the status filter's captions.
    code_rows = await _get_rows(
        session, select(rows.c.status_code).distinct().order_by(rows.c.status_code)
    )

    tags, tags_truncated = await _tag_options(session, rows.c.tags)

    return UsageRequestsMeta(
        api_keys=keys,
        models=[r[0] for r in model_rows],
        status_codes=[r[0] for r in code_rows],
        tags=tags,
        tags_truncated=tags_truncated,
    )


async def _export_plan(
    session, user: User, ctx: TenantContext, request: UsageRequestsExportRequest
) -> tuple:
    """The sized query behind an export; the door check is the list's own."""
    query = _build_requests_query(user, ctx, request)
    summary = _summary_from_rows(await _get_rows(session, query.summary_statement))
    return query, summary


@router.post("/requests/export")
async def export_usage_requests(
    session: SessionDep,
    user: CurrentUserDep,
    ctx: TenantContextDep,
    request: UsageRequestsExportRequest,
):
    """Stream the caller's own filtered requests as a downloadable file."""
    query, summary = await _export_plan(session, user, ctx, request)
    return await _export_query_response(
        request,
        prefix=EXPORT_FILE_PREFIX,
        sheet_key=REQUESTS_EXPORT_SHEET_KEY,
        total=summary.requests,
        columns=build_requests_export_columns(),
        stream=partial(_stream_request_rows, session, query, summary.requests),
        context=trailer_context(USAGE_SCOPE_SELF, ctx.current_principal_id),
    )


@router.post("/requests/export/estimate")
async def estimate_usage_requests_export(
    session: SessionDep,
    user: CurrentUserDep,
    ctx: TenantContextDep,
    request: UsageRequestsExportRequest,
):
    """Row count for an export the user has not committed to yet."""
    _, summary = await _export_plan(session, user, ctx, request)
    estimate = UsageExportSheetEstimate(
        key=REQUESTS_EXPORT_SHEET_KEY,
        total=summary.requests,
        columns=export_columns_payload(
            requests_export_column_keys(), build_requests_export_columns()
        ),
    )
    return build_export_estimate(request, [estimate], summary.requests)
