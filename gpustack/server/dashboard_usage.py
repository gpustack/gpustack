"""Scoped dashboard aggregation over daily usage and boundary-day audit rows.

Whole calendar days use the compact rollup. Partial days use completion-anchored
details, including archived rows, so a comparison never includes a future part
of the previous period. No live model join is used to attribute historical usage.
"""

import json
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, Iterable, List, Mapping, Optional, Set, Tuple

from sqlalchemy import String, and_, case, cast, func, literal, or_, select, union_all
from sqlalchemy.sql.selectable import Subquery
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.schemas.api_keys import ApiKey
from gpustack.schemas.dashboard_overview import (
    DashboardApiKey,
    DashboardBucket,
    DashboardMetrics,
    DashboardRank,
    DashboardRoute,
    DashboardRouteTrend,
)
from gpustack.schemas.model_usage import ModelUsage
from gpustack.schemas.model_routes import ModelRoute
from gpustack.schemas.model_usage_details import (
    ModelUsageDetails,
    ModelUsageDetailsArchive,
)
from gpustack.schemas.principals import Principal
from gpustack.utils.rollup_tz import resolve_rollup_tz
from gpustack.utils.usage_snapshots import format_usage_route_label


@dataclass(frozen=True)
class DashboardWindow:
    start: datetime
    end: datetime
    previous_start: datetime
    previous_end: datetime
    buckets: List[Tuple[datetime, datetime]]


def _shift_calendar_days(value: datetime, days: int) -> datetime:
    """Shift a timezone-aware datetime by calendar days preserving wall clock."""
    return datetime.combine(
        value.date() + timedelta(days=days),
        value.time(),
        tzinfo=value.tzinfo,
    )


def dashboard_window(period: str, now: datetime) -> DashboardWindow:
    """Build calendar-day or rolling-hour windows in the configured timezone."""
    end = now.astimezone(resolve_rollup_tz()).replace(second=0, microsecond=0)
    if period == '24h':
        end_utc = end.astimezone(timezone.utc)
        start_utc = end_utc - timedelta(hours=24)
        start = start_utc.astimezone(end.tzinfo)
        buckets = [
            (
                (start_utc + timedelta(hours=i)).astimezone(end.tzinfo),
                (start_utc + timedelta(hours=i + 1)).astimezone(end.tzinfo),
            )
            for i in range(24)
        ]
        return DashboardWindow(
            start,
            end,
            (start_utc - timedelta(hours=24)).astimezone(end.tzinfo),
            start,
            buckets,
        )
    else:
        days = 7 if period == '7d' else 30
        today_start = end.replace(hour=0, minute=0)
        start = _shift_calendar_days(today_start, -(days - 1))
        buckets = [
            (
                _shift_calendar_days(start, i),
                min(_shift_calendar_days(start, i + 1), end),
            )
            for i in range(days)
        ]
    return DashboardWindow(
        start,
        end,
        _shift_calendar_days(start, -days),
        _shift_calendar_days(end, -days),
        buckets,
    )


def _utc(value: datetime) -> datetime:
    return value.astimezone(timezone.utc).replace(tzinfo=None)


def usage_conditions(
    table: Any, consumer_id: Optional[int], cluster_id: Optional[int]
) -> List[Any]:
    # MCP tool calls share the usage tables but are metered per call, with no
    # tokens to chart. The model dashboard reads the model rows only.
    conditions = [table.call_type == "model"]
    if consumer_id is not None:
        conditions.append(table.consumer_principal_id == consumer_id)
    if cluster_id is not None:
        conditions.append(table.cluster_id == cluster_id)
    return conditions


def _projection(table, bucket, *, include_consumer_info: bool = False):
    if include_consumer_info:
        consumer_name = func.coalesce(table.consumer_name, Principal.name)
        consumer_kind = func.coalesce(
            table.consumer_principal_kind, func.lower(cast(Principal.kind, String))
        )
    else:
        consumer_name = table.consumer_name
        consumer_kind = table.consumer_principal_kind
    return [
        bucket.label('bucket'),
        table.user_id,
        table.user_name,
        table.api_key_id,
        table.api_key_name,
        table.model_id,
        table.provider_id,
        table.model_name,
        table.consumer_principal_id.label('consumer_id'),
        consumer_name.label('consumer_name'),
        consumer_kind.label('consumer_kind'),
        table.model_route_id.label('route_id'),
        table.model_route_name.label('route_name'),
        table.prompt_token_count.label('input_tokens'),
        table.prompt_cached_token_count.label('input_cached_tokens'),
        table.completion_token_count.label('output_tokens'),
        table.request_count.label('api_requests'),
    ]


def _select_usage(table, bucket, *, include_consumer_info: bool = False):
    statement = select(
        *_projection(table, bucket, include_consumer_info=include_consumer_info)
    )
    if include_consumer_info:
        statement = statement.outerjoin(
            Principal, Principal.id == table.consumer_principal_id
        )
    return statement


async def resolve_cluster_fallback_days(
    session: AsyncSession,
    consumer_id: Optional[int],
    before_date: date,
) -> Set[date]:
    """Return historical days where rollup rows lack cluster_id but details cover them."""
    rollup_stmt = (
        select(
            ModelUsage.date,
            func.coalesce(func.sum(ModelUsage.request_count), 0).label('reqs'),
        )
        .where(
            ModelUsage.date < before_date,
            ModelUsage.cluster_id.is_(None),
            ModelUsage.model_id.is_not(None),
            *usage_conditions(ModelUsage, consumer_id, None),
        )
        .group_by(ModelUsage.date)
    )
    unassigned_dates = [
        row['date']
        for row in (await session.execute(rollup_stmt)).mappings().all()
        if int(row['reqs'] or 0) > 0
    ]
    if not unassigned_dates:
        return set()

    total_stmt = (
        select(
            ModelUsage.date,
            func.coalesce(func.sum(ModelUsage.request_count), 0).label('reqs'),
        )
        .where(
            ModelUsage.date.in_(unassigned_dates),
            ModelUsage.model_id.is_not(None),
            *usage_conditions(ModelUsage, consumer_id, None),
        )
        .group_by(ModelUsage.date)
    )
    total_by_date = {
        row['date']: int(row['reqs'] or 0)
        for row in (await session.execute(total_stmt)).mappings().all()
    }

    detail_by_date: Dict[date, int] = {}
    for table in (ModelUsageDetails, ModelUsageDetailsArchive):
        detail_stmt = (
            select(
                table.date,
                func.coalesce(func.sum(table.request_count), 0).label('reqs'),
            )
            .where(
                table.date.in_(unassigned_dates),
                table.model_id.is_not(None),
                table.cluster_id.is_not(None),
                *usage_conditions(table, consumer_id, None),
            )
            .group_by(table.date)
        )
        for row in (await session.execute(detail_stmt)).mappings().all():
            d = row['date']
            detail_by_date[d] = detail_by_date.get(d, 0) + int(row['reqs'] or 0)

    return {
        d
        for d, total_reqs in total_by_date.items()
        if total_reqs > 0 and detail_by_date.get(d, 0) >= total_reqs
    }


def window_source(
    start: datetime,
    end: datetime,
    buckets: List[Tuple[datetime, datetime]],
    consumer_id: Optional[int] = None,
    cluster_id: Optional[int] = None,
    *,
    include_consumer_info: bool = False,
    detail_days: Optional[Iterable[date]] = None,
    use_rollup: bool = True,
) -> Subquery:
    """Return a bounded SQL source without overlapping rollup/detail days."""
    complete: List[date] = []
    partial: List[Tuple[datetime, datetime]] = []
    fallback_days = set(detail_days) if detail_days else set()
    hourly = len(buckets) > 1 and _utc(buckets[1][0]) - _utc(
        buckets[0][0]
    ) <= timedelta(hours=1)
    day = start.replace(hour=0, minute=0, second=0, microsecond=0)
    while day < end:
        next_day = _shift_calendar_days(day, 1)
        lo, hi = max(start, day), min(end, next_day)
        if (
            use_rollup
            and lo == day
            and hi == next_day
            and not hourly
            and day.date() not in fallback_days
        ):
            complete.append(day.date())
        elif lo < hi:
            partial.append((lo, hi))
        day = next_day

    statements = []
    if complete:
        complete_set = set(complete)
        date_buckets = [
            (ModelUsage.date == lo.date(), i)
            for i, (lo, _) in enumerate(buckets)
            if lo.date() in complete_set
        ]
        bucket_expr = case(*date_buckets, else_=-1) if date_buckets else literal(-1)
        rollup = _select_usage(
            ModelUsage,
            bucket_expr,
            include_consumer_info=include_consumer_info,
        ).where(
            ModelUsage.date.in_(complete),
            *usage_conditions(ModelUsage, consumer_id, cluster_id),
        )
        statements.append(rollup)

    if partial:
        for table in (ModelUsageDetails, ModelUsageDetailsArchive):
            anchor = func.coalesce(
                table.completed_at, table.started_at, table.created_at
            )
            time_bucket = case(
                *[
                    (and_(anchor >= _utc(lo), anchor < _utc(hi)), i)
                    for i, (lo, hi) in enumerate(buckets)
                ],
                else_=-1,
            )
            bounds = [and_(anchor >= _utc(lo), anchor < _utc(hi)) for lo, hi in partial]
            statement = _select_usage(
                table,
                time_bucket,
                include_consumer_info=include_consumer_info,
            ).where(
                table.date >= start.date() - timedelta(days=1),
                table.date <= end.date() + timedelta(days=1),
                or_(*bounds),
                *usage_conditions(table, consumer_id, cluster_id),
            )
            statements.append(statement)

    if not statements:
        return (
            _select_usage(ModelUsage, literal(-1), include_consumer_info=False)
            .where(literal(False))
            .subquery('dashboard_usage')
        )
    if len(statements) == 1:
        return statements[0].subquery('dashboard_usage')
    return union_all(*statements).subquery('dashboard_usage')


def lifetime_source(
    consumer_id: Optional[int] = None,
    cluster_id: Optional[int] = None,
    before_date: Optional[date] = None,
    *,
    include_consumer_info: bool = False,
    detail_days: Optional[Iterable[date]] = None,
) -> Subquery:
    fallback_days = {
        d for d in (detail_days or ()) if before_date is None or d < before_date
    }
    conditions = usage_conditions(ModelUsage, consumer_id, cluster_id)
    if before_date is not None:
        conditions.append(ModelUsage.date < before_date)
    if fallback_days:
        conditions.append(ModelUsage.date.notin_(fallback_days))
    rollup = _select_usage(
        ModelUsage,
        literal(-1),
        include_consumer_info=include_consumer_info,
    ).where(*conditions)
    if not fallback_days:
        return rollup.subquery('lifetime_usage')

    statements = [rollup]
    for table in (ModelUsageDetails, ModelUsageDetailsArchive):
        detail_conditions = [
            table.date.in_(fallback_days),
            *usage_conditions(table, consumer_id, cluster_id),
        ]
        statements.append(
            _select_usage(
                table,
                literal(-1),
                include_consumer_info=include_consumer_info,
            ).where(*detail_conditions)
        )
    return union_all(*statements).subquery('lifetime_usage')


def metric_columns(source: Subquery, *, distinct: bool = True) -> List[Any]:
    c = source.c
    columns = [
        func.coalesce(func.sum(c[name]), 0).label(name)
        for name in (
            'input_tokens',
            'input_cached_tokens',
            'output_tokens',
            'api_requests',
        )
    ]
    if distinct:
        columns.append(func.count(func.distinct(c.user_id)).label('active_users'))
    return columns


def metrics(row: Mapping[str, Any]) -> DashboardMetrics:
    values = {
        key: int(row.get(key, 0) or 0)
        for key in DashboardMetrics.model_fields
        if key != 'total_tokens'
    }
    values['total_tokens'] = values['input_tokens'] + values['output_tokens']
    return DashboardMetrics(**values)


async def query_metrics(session: AsyncSession, source: Subquery) -> DashboardMetrics:
    row = (await session.execute(select(*metric_columns(source)))).mappings().one()
    return metrics(row)


async def query_lifetime(
    session: AsyncSession,
    consumer_id: Optional[int],
    cluster_id: Optional[int],
    today_start: datetime,
    today: DashboardMetrics,
    *,
    detail_days: Optional[Iterable[date]] = None,
) -> Tuple[DashboardMetrics, int]:
    # Reuse today's bounded aggregate so lifetime shares the response cutoff.
    fallback_days = set(detail_days) if detail_days else set()
    source = lifetime_source(
        consumer_id,
        cluster_id,
        today_start.date(),
        detail_days=fallback_days,
    )
    row = (
        (await session.execute(select(*metric_columns(source, distinct=False))))
        .mappings()
        .one()
    )
    unassigned = 0
    if cluster_id is not None:
        unassigned_conditions = [
            ModelUsage.date < today_start.date(),
            ModelUsage.cluster_id.is_(None),
            ModelUsage.model_id.is_not(None),
            *usage_conditions(ModelUsage, consumer_id, None),
        ]
        if fallback_days:
            unassigned_conditions.append(ModelUsage.date.notin_(fallback_days))
        statement = select(func.coalesce(func.sum(ModelUsage.request_count), 0)).where(
            *unassigned_conditions
        )
        unassigned = int((await session.execute(statement)).scalar_one())
    counts = metrics(row)
    for field in (
        'input_tokens',
        'input_cached_tokens',
        'output_tokens',
        'total_tokens',
        'api_requests',
    ):
        setattr(counts, field, getattr(counts, field) + getattr(today, field))
    return counts, unassigned


async def query_buckets(
    session: AsyncSession, source: Subquery, buckets: List[Tuple[datetime, datetime]]
) -> List[DashboardBucket]:
    rows = (
        (
            await session.execute(
                select(source.c.bucket, *metric_columns(source)).group_by(
                    source.c.bucket
                )
            )
        )
        .mappings()
        .all()
    )
    by_index = {r['bucket']: metrics(r) for r in rows}
    return [
        DashboardBucket(
            start=lo, end=hi, **by_index.get(i, DashboardMetrics()).model_dump()
        )
        for i, (lo, hi) in enumerate(buckets)
    ]


async def query_users(
    session: AsyncSession, source: Subquery, metric: str
) -> List[DashboardRank]:
    c = source.c
    order = (
        func.sum(c.input_tokens + c.output_tokens)
        if metric == 'tokens'
        else func.sum(c.api_requests)
    )
    statement = (
        select(
            c.user_id.label('id'),
            func.max(c.user_name).label('name'),
            *metric_columns(source),
        )
        .where(c.user_id.is_not(None))
        .group_by(c.user_id)
        .order_by(order.desc(), c.user_id)
        .limit(10)
    )
    rows = (await session.execute(statement)).mappings().all()
    return [
        DashboardRank(
            id=row['id'], name=row['name'] or 'Unknown', **metrics(row).model_dump()
        )
        for row in rows
    ]


def _route_key(route_id: Optional[int], route_name: Optional[str]) -> str:
    return 'route:' + json.dumps([route_id, route_name])


def _route_match_condition(
    c: Any, route_id: Optional[int], route_name: Optional[str]
) -> Any:
    id_cond = c.route_id.is_(None) if route_id is None else c.route_id == route_id
    name_cond = (
        c.route_name.is_(None) if route_name is None else c.route_name == route_name
    )
    return and_(id_cond, name_cond)


async def query_routes(
    session: AsyncSession, source: Subquery, metric: str
) -> List[DashboardRoute]:
    c = source.c
    order = (
        func.sum(c.input_tokens + c.output_tokens)
        if metric == 'tokens'
        else func.sum(c.api_requests)
    )
    statement = (
        select(c.route_id, c.route_name, *metric_columns(source))
        .group_by(c.route_id, c.route_name)
        .order_by(order.desc(), c.route_id, c.route_name)
        .limit(10)
    )
    rows = (await session.execute(statement)).mappings().all()
    ids = {r['route_id'] for r in rows if r['route_id'] is not None}
    existing = set()
    if ids:
        existing = set(
            (
                await session.execute(
                    select(ModelRoute.id).where(
                        ModelRoute.id.in_(ids), ModelRoute.deleted_at.is_(None)
                    )
                )
            )
            .scalars()
            .all()
        )
    return [
        DashboardRoute(
            key=_route_key(r['route_id'], r['route_name']),
            id=r['route_id'],
            name=format_usage_route_label(r['route_name']),
            deleted=(
                bool(r['route_id'] is not None or r['route_name'])
                and r['route_id'] not in existing
            ),
            **metrics(r).model_dump(),
        )
        for r in rows
    ]


async def query_route_trends(
    session: AsyncSession,
    source: Subquery,
    bucket_count: int,
    route_keys: List[str],
) -> List[DashboardRouteTrend]:
    """Aggregate per-bucket token and request series for selected route keys."""
    unique_keys = list(dict.fromkeys(route_keys))
    if not unique_keys or bucket_count <= 0:
        return []
    c = source.c
    match_conditions = []
    for key in unique_keys:
        if not key.startswith('route:'):
            continue
        route_id, route_name = json.loads(key[len('route:') :])
        match_conditions.append(_route_match_condition(c, route_id, route_name))
    if not match_conditions:
        return []
    statement = (
        select(
            c.bucket,
            c.route_id,
            c.route_name,
            func.coalesce(func.sum(c.input_tokens + c.output_tokens), 0).label(
                'total_tokens'
            ),
            func.coalesce(func.sum(c.api_requests), 0).label('api_requests'),
        )
        .where(c.bucket >= 0, c.bucket < bucket_count, or_(*match_conditions))
        .group_by(c.bucket, c.route_id, c.route_name)
    )
    rows = (await session.execute(statement)).mappings().all()
    by_key: Dict[str, Tuple[List[int], List[int]]] = {
        key: ([0] * bucket_count, [0] * bucket_count) for key in unique_keys
    }
    for row in rows:
        idx = int(row['bucket'])
        key = _route_key(row['route_id'], row['route_name'])
        if key in by_key and 0 <= idx < bucket_count:
            by_key[key][0][idx] = int(row['total_tokens'] or 0)
            by_key[key][1][idx] = int(row['api_requests'] or 0)
    return [
        DashboardRouteTrend(
            key=key,
            total_tokens=by_key[key][0],
            api_requests=by_key[key][1],
        )
        for key in unique_keys
    ]


async def query_route_count(session: AsyncSession, source: Subquery) -> int:
    groups = select(source.c.route_id, source.c.route_name).distinct().subquery()
    return (
        await session.execute(select(func.count()).select_from(groups))
    ).scalar_one()


async def query_api_keys(
    session: AsyncSession, source: Subquery, metric: str
) -> List[DashboardApiKey]:
    c = source.c
    order = (
        func.sum(c.input_tokens + c.output_tokens)
        if metric == 'tokens'
        else func.sum(c.api_requests)
    )
    statement = (
        select(
            c.api_key_id.label('id'),
            func.max(c.api_key_name).label('name'),
            func.max(c.user_name).label('user_name'),
            *metric_columns(source),
        )
        .where(c.api_key_id.is_not(None))
        .group_by(c.api_key_id)
        .order_by(order.desc(), c.api_key_id)
        .limit(10)
    )
    rows = (await session.execute(statement)).mappings().all()
    ids = {r['id'] for r in rows if r['id'] is not None}
    existing_names: Dict[int, str] = {}
    if ids:
        live_keys = (
            (
                await session.execute(
                    select(ApiKey.id, ApiKey.name).where(
                        ApiKey.id.in_(ids), ApiKey.deleted_at.is_(None)
                    )
                )
            )
            .mappings()
            .all()
        )
        existing_names = {int(k['id']): k['name'] for k in live_keys}
    return [
        DashboardApiKey(
            id=row['id'],
            name=existing_names.get(row['id']) or row['name'] or 'Unknown Key',
            user_name=row['user_name'],
            deleted=row['id'] is not None and row['id'] not in existing_names,
            **metrics(row).model_dump(),
        )
        for row in rows
    ]


@dataclass(frozen=True)
class DeploymentPeriodUsage:
    local_tokens: Dict[int, int]
    external_tokens: Dict[Tuple[int, str], int]
    local_today_tokens: Dict[int, int]
    external_today_tokens: Dict[Tuple[int, str], int]
    local_requests: Dict[int, int]
    external_requests: Dict[Tuple[int, str], int]


async def query_deployment_period_usage(
    session: AsyncSession,
    source: Subquery,
    *,
    today_bucket: Optional[int] = None,
) -> DeploymentPeriodUsage:
    """Aggregate deployment period tokens, requests, and optional today tokens."""
    c = source.c
    total_expr = c.input_tokens + c.output_tokens
    columns = [
        c.model_id,
        c.provider_id,
        c.model_name,
        func.coalesce(func.sum(total_expr), 0).label('tokens'),
        func.coalesce(func.sum(c.api_requests), 0).label('requests'),
    ]
    if today_bucket is not None:
        columns.append(
            func.coalesce(
                func.sum(case((c.bucket == today_bucket, total_expr), else_=0)), 0
            ).label('today_tokens')
        )
    statement = select(*columns).group_by(c.model_id, c.provider_id, c.model_name)
    rows = (await session.execute(statement)).mappings().all()
    local_tokens: Dict[int, int] = {}
    external_tokens: Dict[Tuple[int, str], int] = {}
    local_today: Dict[int, int] = {}
    external_today: Dict[Tuple[int, str], int] = {}
    local_requests: Dict[int, int] = {}
    external_requests: Dict[Tuple[int, str], int] = {}
    for row in rows:
        tokens = int(row['tokens'] or 0)
        reqs = int(row['requests'] or 0)
        today_tokens = int(row.get('today_tokens', 0) or 0)
        if row['model_id'] is not None and row['provider_id'] is None:
            model_id = int(row['model_id'])
            local_tokens[model_id] = local_tokens.get(model_id, 0) + tokens
            if reqs:
                local_requests[model_id] = local_requests.get(model_id, 0) + reqs
            if today_tokens:
                local_today[model_id] = local_today.get(model_id, 0) + today_tokens
        elif (
            row['provider_id'] is not None
            and row['model_id'] is None
            and row['model_name']
        ):
            key = (int(row['provider_id']), str(row['model_name']))
            external_tokens[key] = external_tokens.get(key, 0) + tokens
            if reqs:
                external_requests[key] = external_requests.get(key, 0) + reqs
            if today_tokens:
                external_today[key] = external_today.get(key, 0) + today_tokens
    return DeploymentPeriodUsage(
        local_tokens=local_tokens,
        external_tokens=external_tokens,
        local_today_tokens=local_today,
        external_today_tokens=external_today,
        local_requests=local_requests,
        external_requests=external_requests,
    )


async def query_deployment_period_tokens(
    session: AsyncSession, source: Subquery
) -> Tuple[Dict[int, int], Dict[Tuple[int, str], int]]:
    """Aggregate period tokens by local model_id or external (provider_id, name)."""
    totals = await query_deployment_period_usage(session, source)
    return totals.local_tokens, totals.external_tokens


async def query_deployment_period_and_today_tokens(
    session: AsyncSession, source: Subquery, today_bucket: int
) -> Tuple[
    Dict[int, int],
    Dict[Tuple[int, str], int],
    Dict[int, int],
    Dict[Tuple[int, str], int],
]:
    """Aggregate period and today tokens per deployment in one scan of source."""
    totals = await query_deployment_period_usage(
        session, source, today_bucket=today_bucket
    )
    return (
        totals.local_tokens,
        totals.external_tokens,
        totals.local_today_tokens,
        totals.external_today_tokens,
    )


async def begin_snapshot(session: AsyncSession) -> None:
    """Keep related aggregates in one stable snapshot when supported."""
    if not session.in_transaction() and session.get_bind().dialect.name in (
        'postgresql',
        'mysql',
    ):
        await session.connection(
            execution_options={'isolation_level': 'REPEATABLE READ'}
        )
