from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from zoneinfo import ZoneInfo

import pytest
from sqlalchemy.dialects import mysql, postgresql

from gpustack.schemas.model_usage import ModelUsage
from gpustack.schemas.dashboard_overview import DashboardMetrics
from gpustack.schemas.model_usage_details import (
    ModelUsageDetails,
    ModelUsageDetailsArchive,
)
from gpustack.server import dashboard_usage as usage
from gpustack.server.metrics_collector import (
    ModelUsageMetrics,
    _make_buffer_key,
    create_or_update_model_usage,
)


@pytest.fixture(autouse=True)
def timezone_and_cache(monkeypatch):
    monkeypatch.setattr(usage, 'resolve_rollup_tz', lambda: ZoneInfo('Asia/Shanghai'))


@pytest.mark.parametrize(
    'period,buckets,first',
    [
        ('24h', 24, '2026-10-26T14:32:00+08:00'),
        ('7d', 7, '2026-10-21T00:00:00+08:00'),
        ('30d', 30, '2026-09-28T00:00:00+08:00'),
    ],
)
def test_windows_share_a_cutoff_and_previous_clock_time(period, buckets, first):
    w = usage.dashboard_window(
        period, datetime(2026, 10, 27, 6, 32, 59, tzinfo=timezone.utc)
    )
    assert w.start.isoformat() == first
    assert len(w.buckets) == buckets
    assert w.buckets[-1][1] == w.end
    assert w.previous_end.hour == w.end.hour
    assert w.previous_end.minute == w.end.minute
    assert w.previous_end - w.previous_start == w.end - w.start
    assert all(a[1] == b[0] for a, b in zip(w.buckets, w.buckets[1:]))


@pytest.mark.parametrize('dialect', [postgresql.dialect(), mysql.dialect()])
def test_boundaries_archives_and_scopes_compile_for_supported_dialects(dialect):
    w = usage.dashboard_window('7d', datetime(2026, 10, 27, 6, 32, tzinfo=timezone.utc))
    source = usage.window_source(w.start, w.end, w.buckets, consumer_id=7, cluster_id=3)
    compiled = source.select().compile(
        dialect=dialect, compile_kwargs={'literal_binds': True}
    )
    sql = str(compiled)
    for table in ('model_usages', 'model_usage_details', 'model_usage_details_archive'):
        assert f'{table}.consumer_principal_id = 7' in sql
        assert f'{table}.cluster_id = 3' in sql
        # MCP tool calls share the tables but are metered per call, with no
        # tokens to chart.
        assert f'{table}.call_type = ' in sql
    assert "2026-10-26 16:00:00" in sql
    assert "2026-10-27 06:32:00" in sql
    assert (
        'coalesce(model_usage_details.completed_at, '
        'model_usage_details.started_at, model_usage_details.created_at)' in sql
    )
    assert 'model_usages.date IN' in sql
    assert 'UNION ALL' in sql
    # Attribution survives a model moving or being deleted.
    assert 'JOIN models' not in sql


@pytest.mark.asyncio
async def test_summary_preserves_cached_input_without_double_counting():
    row = dict(
        input_tokens=100,
        input_cached_tokens=60,
        output_tokens=20,
        api_requests=9,
        active_users=3,
    )
    result = Mock()
    result.mappings.return_value.one.return_value = row
    session = SimpleNamespace(execute=AsyncMock(return_value=result))
    counts = await usage.query_metrics(session, usage.lifetime_source(7))
    assert counts.total_tokens == 120
    assert counts.input_tokens - counts.input_cached_tokens == 40
    assert counts.api_requests == 9
    assert counts.active_users == 3


@pytest.mark.asyncio
async def test_lifetime_uses_completed_days_and_the_same_today_cutoff():
    result = Mock()
    result.mappings.return_value.one.return_value = dict(
        input_tokens=100, input_cached_tokens=60, output_tokens=20, api_requests=9
    )
    session = SimpleNamespace(execute=AsyncMock(return_value=result))
    today = DashboardMetrics(
        input_tokens=10,
        input_cached_tokens=6,
        output_tokens=2,
        total_tokens=12,
        api_requests=1,
    )
    start = datetime(2026, 10, 27, tzinfo=ZoneInfo('Asia/Shanghai'))
    counts, unknown = await usage.query_lifetime(session, 7, None, start, today)
    sql = str(
        session.execute.call_args.args[0].compile(
            compile_kwargs={'literal_binds': True}
        )
    )
    assert "model_usages.date < '2026-10-27'" in sql
    assert 'model_usages.consumer_principal_id = 7' in sql
    assert counts.total_tokens == 132
    assert counts.input_cached_tokens == 66
    assert counts.api_requests == 10
    assert unknown == 0


@pytest.mark.asyncio
async def test_empty_buckets_remain_visible_and_do_not_inflate_activity():
    result = Mock()
    result.mappings.return_value.all.return_value = [
        dict(bucket=1, input_tokens=5, api_requests=1, active_users=1)
    ]
    session = SimpleNamespace(execute=AsyncMock(return_value=result))
    start = datetime(2026, 10, 27, tzinfo=timezone.utc)
    buckets = [
        (start, start + timedelta(hours=1)),
        (start + timedelta(hours=1), start + timedelta(hours=2)),
    ]
    points = await usage.query_buckets(session, usage.lifetime_source(), buckets)
    assert [p.total_tokens for p in points] == [0, 5]
    assert [p.active_users for p in points] == [0, 1]


@pytest.mark.asyncio
async def test_top_users_group_by_id_with_no_organization_enrichment():
    result = Mock()
    result.mappings.return_value.all.return_value = []
    session = SimpleNamespace(execute=AsyncMock(return_value=result))
    await usage.query_users(session, usage.lifetime_source(7), 'tokens')
    sql = str(session.execute.call_args.args[0])
    assert 'GROUP BY lifetime_usage.user_id' in sql
    assert 'GROUP BY lifetime_usage.user_name' not in sql
    assert 'LIMIT' in sql


def test_cluster_snapshots_partition_the_ingest_buffer():
    a = ModelUsageMetrics(model='m', model_id=1, user_id=2, cluster_id=3)
    b = a.model_copy(update={'cluster_id': 4})
    assert _make_buffer_key(a) != _make_buffer_key(b)


@pytest.mark.asyncio
async def test_rollup_lookup_includes_the_request_cluster(monkeypatch):
    lookup = AsyncMock(return_value=None)
    monkeypatch.setattr(ModelUsage, 'one_by_fields', lookup)
    save = AsyncMock()
    monkeypatch.setattr(ModelUsage, 'save', save)
    metric = ModelUsage(
        model_id=1,
        model_name='m',
        cluster_id=3,
        date=datetime(2026, 10, 27).date(),
        prompt_token_count=2,
        completion_token_count=1,
        request_count=1,
    )
    await create_or_update_model_usage(Mock(), metric)
    assert lookup.call_args.kwargs['fields']['cluster_id'] == 3


def test_hot_and_archive_detail_shapes_remain_aligned():
    assert {c.name: str(c.type) for c in ModelUsageDetails.__table__.columns} == {
        c.name: str(c.type) for c in ModelUsageDetailsArchive.__table__.columns
    }


def test_hourly_midnight_window_does_not_use_a_daily_rollup():
    w = usage.dashboard_window(
        '24h', datetime(2026, 10, 27, 16, 0, tzinfo=timezone.utc)
    )
    source = usage.window_source(w.start, w.end, w.buckets)
    sql = str(source.select().compile(dialect=postgresql.dialect()))
    assert 'model_usages' not in sql
    assert 'model_usage_details' in sql
    assert 'principals' not in sql
    assert w.end.hour == 0
    assert len(w.buckets) == 24


@pytest.mark.parametrize(
    'now',
    [
        datetime(2026, 3, 8, 16, tzinfo=timezone.utc),
        datetime(2026, 11, 1, 17, tzinfo=timezone.utc),
    ],
)
def test_rolling_hours_are_elapsed_hours_across_dst(monkeypatch, now):
    monkeypatch.setattr(
        usage, 'resolve_rollup_tz', lambda: ZoneInfo('America/New_York')
    )
    w = usage.dashboard_window('24h', now)
    assert w.end.astimezone(timezone.utc) - w.start.astimezone(
        timezone.utc
    ) == timedelta(hours=24)
    assert all(
        hi.astimezone(timezone.utc) - lo.astimezone(timezone.utc) == timedelta(hours=1)
        for lo, hi in w.buckets
    )


@pytest.mark.asyncio
@pytest.mark.parametrize('metric', ['tokens', 'requests'])
async def test_route_distribution_keeps_usage_identities_and_untracked_history(metric):
    identities = [(1, 'same'), (2, 'same'), (1, 'renamed'), (None, None), (9, 'gone')]
    rows = [
        dict(route_id=id, route_name=name, input_tokens=10, api_requests=1)
        for id, name in identities
    ]
    grouped = Mock()
    grouped.mappings.return_value.all.return_value = rows
    live = Mock()
    live.scalars.return_value.all.return_value = [1, 2]
    session = SimpleNamespace(execute=AsyncMock(side_effect=[grouped, live]))

    result = await usage.query_routes(session, usage.lifetime_source(), metric)

    assert len({row.key for row in result}) == 5
    assert [row.name for row in result] == [
        'same',
        'same',
        'renamed',
        'Untracked',
        'gone',
    ]
    assert [row.deleted for row in result] == [False, False, False, False, True]
    assert sum(row.total_tokens for row in result) == 50
    sql = str(
        session.execute.call_args_list[0]
        .args[0]
        .compile(compile_kwargs={'literal_binds': True})
    )
    assert 'GROUP BY lifetime_usage.route_id, lifetime_usage.route_name' in sql
    assert 'LIMIT 10' in sql
    assert 'GROUP BY lifetime_usage.model_id' not in sql
    live_sql = str(
        session.execute.call_args_list[1]
        .args[0]
        .compile(compile_kwargs={'literal_binds': True})
    )
    assert 'model_routes.deleted_at IS NULL' in live_sql


@pytest.mark.asyncio
@pytest.mark.parametrize('dialect', [postgresql.dialect(), mysql.dialect()])
async def test_route_group_count_includes_untracked_and_snapshot_names(dialect):
    result = Mock()
    result.scalar_one.return_value = 7
    session = SimpleNamespace(execute=AsyncMock(return_value=result))
    assert await usage.query_route_count(session, usage.lifetime_source()) == 7
    sql = str(session.execute.call_args.args[0].compile(dialect=dialect))
    assert 'SELECT DISTINCT lifetime_usage.route_id' in sql
    assert 'lifetime_usage.route_name' in sql
    assert 'route_id IS NOT NULL' not in sql


@pytest.mark.asyncio
@pytest.mark.parametrize('metric', ['tokens', 'requests'])
async def test_api_keys_group_by_id_mark_deleted_and_hide_secrets(metric):
    rows = [
        dict(
            id=11,
            name='old-name',
            user_name='alice',
            input_tokens=40,
            output_tokens=10,
            api_requests=3,
        ),
        dict(
            id=12,
            name='deleted-key',
            user_name='bob',
            input_tokens=20,
            output_tokens=5,
            api_requests=1,
        ),
    ]
    grouped = Mock()
    grouped.mappings.return_value.all.return_value = rows
    live = Mock()
    live.mappings.return_value.all.return_value = [{'id': 11, 'name': 'renamed-key'}]
    session = SimpleNamespace(execute=AsyncMock(side_effect=[grouped, live]))

    result = await usage.query_api_keys(session, usage.lifetime_source(), metric)

    assert [(r.id, r.name, r.user_name, r.deleted) for r in result] == [
        (11, 'renamed-key', 'alice', False),
        (12, 'deleted-key', 'bob', True),
    ]
    dumped = result[0].model_dump()
    assert 'access_key' not in dumped
    assert 'secret_key' not in dumped
    assert 'hashed_secret_key' not in dumped
    sql = str(
        session.execute.call_args_list[0]
        .args[0]
        .compile(compile_kwargs={'literal_binds': True})
    )
    assert 'lifetime_usage.api_key_id IS NOT NULL' in sql
    assert 'GROUP BY lifetime_usage.api_key_id' in sql
    assert 'LIMIT 10' in sql
    live_sql = str(
        session.execute.call_args_list[1]
        .args[0]
        .compile(compile_kwargs={'literal_binds': True})
    )
    assert 'api_keys.deleted_at IS NULL' in live_sql


@pytest.mark.asyncio
async def test_deployment_period_tokens_separate_local_model_ids_and_external_keys():
    rows = [
        dict(model_id=10, provider_id=None, model_name='qwen', tokens=100, requests=2),
        dict(model_id=20, provider_id=None, model_name='qwen', tokens=250, requests=5),
        dict(model_id=None, provider_id=3, model_name='gpt-4o', tokens=400, requests=4),
        dict(
            model_id=None,
            provider_id=None,
            model_name='orphan',
            tokens=999,
            requests=1,
        ),
    ]
    grouped = Mock()
    grouped.mappings.return_value.all.return_value = rows
    session = SimpleNamespace(execute=AsyncMock(return_value=grouped))

    local_totals, external_totals = await usage.query_deployment_period_tokens(
        session, usage.lifetime_source()
    )
    assert local_totals == {10: 100, 20: 250}
    assert external_totals == {(3, 'gpt-4o'): 400}


@pytest.mark.asyncio
async def test_route_trends_align_buckets_and_handle_untracked_routes():
    rows = [
        dict(
            bucket=0, route_id=1, route_name='qwen3', total_tokens=100, api_requests=2
        ),
        dict(
            bucket=2, route_id=1, route_name='qwen3', total_tokens=300, api_requests=5
        ),
        dict(bucket=1, route_id=None, route_name=None, total_tokens=50, api_requests=1),
    ]
    grouped = Mock()
    grouped.mappings.return_value.all.return_value = rows
    session = SimpleNamespace(execute=AsyncMock(return_value=grouped))

    keys = ['route:[1, "qwen3"]', 'route:[null, null]', 'route:[1, "qwen3"]']
    trends = await usage.query_route_trends(session, usage.lifetime_source(), 3, keys)

    assert len(trends) == 2
    assert trends[0].key == 'route:[1, "qwen3"]'
    assert trends[0].total_tokens == [100, 0, 300]
    assert trends[0].api_requests == [2, 0, 5]
    assert trends[1].key == 'route:[null, null]'
    assert trends[1].total_tokens == [0, 50, 0]
    assert trends[1].api_requests == [0, 1, 0]
    sql = str(
        session.execute.call_args.args[0].compile(
            compile_kwargs={'literal_binds': True}
        )
    )
    assert 'lifetime_usage.route_id IS NULL' in sql
    assert 'lifetime_usage.route_name IS NULL' in sql


def test_calendar_day_windows_preserve_midnight_across_dst_transitions(monkeypatch):
    from zoneinfo import ZoneInfo

    ny = ZoneInfo('America/New_York')
    monkeypatch.setattr(usage, 'resolve_rollup_tz', lambda: ny)
    # 7d window spanning the 2026-03-08 spring-forward DST transition.
    now = datetime(2026, 3, 10, 14, 30, tzinfo=ny)
    window = usage.dashboard_window('7d', now)

    assert window.start == datetime(2026, 3, 4, 0, 0, tzinfo=ny)
    assert window.end == datetime(2026, 3, 10, 14, 30, tzinfo=ny)
    assert window.previous_start == datetime(2026, 2, 25, 0, 0, tzinfo=ny)
    assert window.previous_end == datetime(2026, 3, 3, 14, 30, tzinfo=ny)
    for lo, hi in window.buckets[:-1]:
        assert (lo.hour, lo.minute) == (0, 0)
        assert (hi.hour, hi.minute) == (0, 0)
    # Complete days (2026-03-04 .. 2026-03-09) must all land in the daily rollup.
    sql = str(
        usage.window_source(window.start, window.end, window.buckets).compile(
            compile_kwargs={'literal_binds': True}
        )
    )
    for day in range(4, 10):
        assert f'2026-03-0{day}' in sql


def test_window_and_lifetime_sources_skip_empty_branches_and_opt_in_principal_join():
    tz = ZoneInfo('Asia/Shanghai')
    # Whole-day-only range: only rollup branch is emitted without detail or Principal join.
    start = datetime(2026, 10, 20, 0, 0, tzinfo=tz)
    end = datetime(2026, 10, 22, 0, 0, tzinfo=tz)
    buckets = [
        (
            datetime(2026, 10, 20, 0, 0, tzinfo=tz),
            datetime(2026, 10, 21, 0, 0, tzinfo=tz),
        ),
        (
            datetime(2026, 10, 21, 0, 0, tzinfo=tz),
            datetime(2026, 10, 22, 0, 0, tzinfo=tz),
        ),
    ]
    whole_sql = str(
        usage.window_source(start, end, buckets)
        .select()
        .compile(dialect=postgresql.dialect(), compile_kwargs={'literal_binds': True})
    )
    assert 'model_usages' in whole_sql
    assert 'model_usage_details' not in whole_sql
    assert 'UNION ALL' not in whole_sql
    assert 'LEFT OUTER JOIN principals' not in whole_sql

    # Opt-in consumer info joins Principal and lowercases Principal.kind for pre-upgrade rows.
    consumer_sql = str(
        usage.window_source(start, end, buckets, include_consumer_info=True)
        .select()
        .compile(dialect=postgresql.dialect(), compile_kwargs={'literal_binds': True})
    )
    assert 'LEFT OUTER JOIN principals' in consumer_sql
    assert 'lower(CAST(principals.kind AS VARCHAR))' in consumer_sql

    # Zero-width window (e.g. midnight today_source) yields a safe empty subquery.
    empty_sql = str(
        usage.window_source(start, start, [(start, start)])
        .select()
        .compile(dialect=postgresql.dialect(), compile_kwargs={'literal_binds': True})
    )
    assert 'false' in empty_sql.lower()
    assert 'LEFT OUTER JOIN principals' not in empty_sql

    lifetime_default_sql = str(
        usage.lifetime_source().select().compile(dialect=postgresql.dialect())
    )
    assert 'LEFT OUTER JOIN principals' not in lifetime_default_sql
    lifetime_consumer_sql = str(
        usage.lifetime_source(include_consumer_info=True)
        .select()
        .compile(dialect=postgresql.dialect())
    )
    assert 'LEFT OUTER JOIN principals' in lifetime_consumer_sql
    assert 'lower(CAST(principals.kind AS VARCHAR))' in lifetime_consumer_sql


@pytest.mark.asyncio
async def test_cluster_fallback_days_recovers_complete_days_and_excludes_from_unassigned():
    day_ok = datetime(2026, 10, 25).date()
    day_partial = datetime(2026, 10, 24).date()

    def make_result(rows):
        res = Mock()
        res.mappings.return_value.all.return_value = rows
        return res

    session = SimpleNamespace(
        execute=AsyncMock(
            side_effect=[
                make_result(
                    [{'date': day_ok, 'reqs': 2}, {'date': day_partial, 'reqs': 3}]
                ),
                make_result(
                    [{'date': day_ok, 'reqs': 2}, {'date': day_partial, 'reqs': 5}]
                ),
                make_result(
                    [{'date': day_ok, 'reqs': 1}, {'date': day_partial, 'reqs': 2}]
                ),
                make_result([{'date': day_ok, 'reqs': 1}]),
            ]
        )
    )
    fallback = await usage.resolve_cluster_fallback_days(
        session, consumer_id=7, before_date=datetime(2026, 10, 27).date()
    )
    assert fallback == {day_ok}

    # Window source moves day_ok out of model_usages and into detail/archive tables.
    w = usage.dashboard_window('7d', datetime(2026, 10, 27, 6, 32, tzinfo=timezone.utc))
    window_sql = str(
        usage.window_source(
            w.start, w.end, w.buckets, consumer_id=7, cluster_id=3, detail_days=fallback
        )
        .select()
        .compile(dialect=postgresql.dialect(), compile_kwargs={'literal_binds': True})
    )
    # 2026-10-25 must not be in model_usages; 2026-10-24 remains in rollup.
    rollup_part = window_sql.split('UNION ALL')[0]
    assert '2026-10-25' not in rollup_part
    assert '2026-10-24' in rollup_part

    # query_lifetime recovers day_ok via details and excludes it from unassigned.
    metrics_res = Mock()
    metrics_res.mappings.return_value.one.return_value = dict(
        input_tokens=10, input_cached_tokens=0, output_tokens=5, api_requests=2
    )
    unassigned_res = Mock()
    unassigned_res.scalar_one.return_value = 3
    life_session = SimpleNamespace(
        execute=AsyncMock(side_effect=[metrics_res, unassigned_res])
    )
    counts, unassigned = await usage.query_lifetime(
        life_session,
        7,
        3,
        datetime(2026, 10, 27, tzinfo=ZoneInfo('Asia/Shanghai')),
        DashboardMetrics(),
        detail_days=fallback,
    )
    assert counts.api_requests == 2
    assert unassigned == 3
    life_sql = str(
        life_session.execute.call_args_list[0]
        .args[0]
        .compile(dialect=postgresql.dialect(), compile_kwargs={'literal_binds': True})
    )
    assert 'NOT IN' in life_sql and '2026-10-25' in life_sql
    assert 'model_usage_details' in life_sql
    unassigned_sql = str(
        life_session.execute.call_args_list[1]
        .args[0]
        .compile(dialect=postgresql.dialect(), compile_kwargs={'literal_binds': True})
    )
    assert 'NOT IN' in unassigned_sql and '2026-10-25' in unassigned_sql


@pytest.mark.asyncio
async def test_deployment_period_and_today_tokens_aggregate_in_single_pass():
    rows = [
        dict(
            model_id=10,
            provider_id=None,
            model_name='qwen',
            tokens=500,
            requests=4,
            today_tokens=120,
        ),
        dict(
            model_id=11,
            provider_id=None,
            model_name='flux',
            tokens=0,
            requests=3,
            today_tokens=0,
        ),
        dict(
            model_id=None,
            provider_id=3,
            model_name='gpt-4o',
            tokens=400,
            requests=2,
            today_tokens=80,
        ),
    ]
    grouped = Mock()
    grouped.mappings.return_value.all.return_value = rows
    session = SimpleNamespace(execute=AsyncMock(return_value=grouped))

    totals = await usage.query_deployment_period_usage(
        session, usage.lifetime_source(), today_bucket=6
    )
    assert totals.local_tokens == {10: 500, 11: 0}
    assert totals.external_tokens == {(3, 'gpt-4o'): 400}
    assert totals.local_today_tokens == {10: 120}
    assert totals.external_today_tokens == {(3, 'gpt-4o'): 80}
    assert totals.local_requests == {10: 4, 11: 3}
    assert totals.external_requests == {(3, 'gpt-4o'): 2}


def test_24h_previous_window_at_midnight_stays_on_detail_tables():
    w = usage.dashboard_window(
        '24h', datetime(2026, 10, 27, 16, 0, tzinfo=timezone.utc)
    )
    prev = usage.window_source(
        w.previous_start,
        w.previous_end,
        [(w.previous_start, w.previous_end)],
        use_rollup=False,
    )
    sql = str(prev.select().compile(dialect=postgresql.dialect()))
    assert 'model_usages' not in sql
    assert 'model_usage_details' in sql


@pytest.mark.asyncio
async def test_dst_spring_transition_counts_post_midnight_request_once(monkeypatch):
    from sqlalchemy.ext.asyncio import create_async_engine
    from sqlmodel import SQLModel
    from sqlmodel.ext.asyncio.session import AsyncSession

    from gpustack.server import metrics_collector
    from gpustack.utils import rollup_tz

    monkeypatch.setenv('TZ', 'America/Los_Angeles')
    monkeypatch.setattr(rollup_tz.envs, 'TIMEZONE', '')
    monkeypatch.setattr(metrics_collector, '_ROLLUP_TZ', None)
    monkeypatch.setattr(usage, 'resolve_rollup_tz', rollup_tz.resolve_rollup_tz)

    tz = rollup_tz.resolve_rollup_tz()
    assert getattr(tz, 'key', None) == 'America/Los_Angeles'

    # 2026-03-09 00:30 PDT = 2026-03-09T07:30:00Z (2026-03-08 23:30 under stale PST).
    completed_utc = datetime(2026, 3, 9, 7, 30, tzinfo=timezone.utc)
    metric = ModelUsageMetrics(
        model='m',
        model_id=1,
        user_id=2,
        completed_at=int(completed_utc.timestamp() * 1000),
        input_token=10,
        output_token=5,
        request_count=1,
    )
    bucket_date, dt_naive = metrics_collector._resolve_metric_datetime(metric)
    assert bucket_date == datetime(2026, 3, 9).date()

    engine = create_async_engine('sqlite+aiosqlite://')
    async with engine.begin() as conn:
        await conn.run_sync(
            SQLModel.metadata.create_all,
            tables=[
                ModelUsage.__table__,
                ModelUsageDetails.__table__,
                ModelUsageDetailsArchive.__table__,
            ],
        )
    try:
        async with AsyncSession(engine) as session:
            session.add(
                ModelUsage(
                    date=bucket_date,
                    model_id=1,
                    model_name='m',
                    user_id=2,
                    prompt_token_count=10,
                    completion_token_count=5,
                    request_count=1,
                )
            )
            session.add(
                ModelUsageDetails(
                    date=bucket_date,
                    model_id=1,
                    model_name='m',
                    user_id=2,
                    prompt_token_count=10,
                    completion_token_count=5,
                    request_count=1,
                    completed_at=dt_naive,
                    created_at=dt_naive,
                    updated_at=dt_naive,
                )
            )
            await session.commit()

            now = datetime(2026, 3, 9, 19, 0, tzinfo=timezone.utc)
            w7 = usage.dashboard_window('7d', now)
            src7 = usage.window_source(w7.start, w7.end, w7.buckets)
            counts7 = await usage.query_metrics(session, src7)
            assert counts7.api_requests == 1

            w24 = usage.dashboard_window('24h', now)
            today_start = w24.end.replace(hour=0, minute=0)
            today_src = usage.window_source(
                today_start, w24.end, [(today_start, w24.end)]
            )
            today_counts = await usage.query_metrics(session, today_src)
            assert today_counts.api_requests == 1
    finally:
        await engine.dispose()
