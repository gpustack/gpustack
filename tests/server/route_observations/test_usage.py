"""On-demand route reads only depend on 2.4 metering evidence."""

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from sqlalchemy.dialects import mysql, postgresql

from gpustack.server.route_observations import usage

NOW = datetime.now(timezone.utc)
OLD = NOW - timedelta(hours=1)
TIME = NOW - timedelta(minutes=1)


def target(mid=1, *, rid=6, owner=12, backup=False, **extra):
    values = dict(
        route_id=rid,
        id=mid,
        owner_principal_id=owner,
        model_id=mid,
        deployment_id=mid,
        provider_id=None,
        visible_provider_id=None,
        updated_at=OLD,
        route_updated_at=OLD,
        overridden_model_name=None,
        name=f"t{mid}",
        fallback_status_codes=["4xx", "5xx"] if backup else [],
    )
    return SimpleNamespace(**{**values, **extra})


def report(request_id, mid, status=200, at=TIME, **extra):
    values = dict(
        model_id=mid,
        provider_id=None,
        request_id=request_id,
        api_key_id=8,
        user_id=31,
        operation="chat",
        started_at=at - timedelta(seconds=1),
        completed_at=at,
        status_code=status,
    )
    return SimpleNamespace(**{**values, **extra})


def session_with(*rows):
    return SimpleNamespace(
        exec=AsyncMock(return_value=SimpleNamespace(all=lambda: list(rows)))
    )


@pytest.fixture(autouse=True)
def clear_caches(monkeypatch):
    monkeypatch.setattr(usage, "_scan", asyncio.Lock())
    for cache in (usage._recent, usage._details):
        cache.clear()
    yield
    for cache in (usage._recent, usage._details):
        cache.clear()


@pytest.fixture
def targets():
    return [target(), target(2, backup=True)]


@pytest.mark.asyncio
async def test_one_request_one_outcome_with_direct_backup_and_failed_reports(targets):
    session = session_with(
        report("a", 1),
        report("a", 1),
        report("b", 1, 500, TIME - timedelta(minutes=1)),
        report("b", 2),
        report("c", 1, 500),
        report("c", 2, 500),
        report("d", 2),
        report("e", 1, 500),
        report("f", 7),
    )
    detail = await usage.detail(session, targets)
    assert detail.window.model_dump() == dict(
        requests=5,
        backup_requests=3,
        backup_success=2,
        primary_success=1,
        no_success=2,
        unknown=1,
    )
    assert sum(m.requests for m in detail.minutes) == 5
    assert [(r.requests, r.success) for r in detail.targets] == [(4, 1), (3, 2)]
    assert detail.usage.status == "partial"
    assert detail.usage.last_backup_at == TIME
    assert "request_id" not in detail.model_dump_json()
    assert "api_key" not in detail.model_dump_json()
    assert await usage.detail(session, targets) == detail
    session.exec.assert_awaited_once()
    sql = str(
        session.exec.await_args.args[0].compile(compile_kwargs={"literal_binds": True})
    )
    assert "owner_principal_id = 12" in sql and "model_route_id IN (6)" in sql
    assert "LIMIT" in sql and "completed_at >=" in sql


@pytest.mark.parametrize(
    "group",
    [
        [report(None, 1)],
        [report("m", 1, None)],
        [report("m", 1, started_at=None)],
        [report("m", 2, started_at=OLD)],
        [report("m", 1), report("m", 2)],
        [report("m", 2), report("m", 1, 500, user_id=99)],
        [report("m", 2), report("m", 1, 500, api_key_id=1)],
        [report("m", 2), report("m", 1, 500, operation="other")],
        [report("m", 1), report("m", 1, 500)],
        [report("m", 1), report("m", 2, 500)],
        [report("m", 1, 500), report("m", 2, at=NOW)],
        [
            report("m", 1, 500, NOW - usage._WINDOW - timedelta(seconds=1)),
            report("m", 2),
        ],
    ],
)
def test_uncertain_chain_is_not_a_confirmed_outcome(targets, group):
    detail = usage._aggregate(targets, usage._evidence(targets, NOW), group)
    assert detail.window.requests == 0
    assert detail.window.unknown == 1
    assert detail.usage.status == "insufficient"
    assert detail.usage.last_backup_at is None


@pytest.mark.parametrize("length", [1, 5, 15])
def test_only_complete_chains_contribute_to_the_selected_window(targets, length):
    evidence = usage._evidence(targets, NOW, timedelta(minutes=length))
    start, end = evidence.start, evidence.end
    second = timedelta(seconds=1)
    reports = [
        report("first", 1, at=start, started_at=start),
        report("last", 1, 500, at=start + second),
        report("last", 2, at=end - second),
        report("left", 1, 500, at=start - second),
        report("left", 2, at=start + second),
        report("right", 1, 500, at=end - second),
        report("right", 2, at=end),
        report("guard-only", 1, 500, at=start - second),
        report("guard-only", 2, at=end),
        report("long", 2, at=start + second, started_at=start - second),
        report(None, 1, at=start + second),
        report(None, 1, at=end - second),
        report(None, 1, at=end),
    ]
    detail = usage._aggregate(targets, evidence, reports)
    assert len(detail.minutes) == length
    assert detail.minutes[0].start == start
    assert detail.minutes[-1].start == end - timedelta(minutes=1)
    assert detail.minutes[0].primary_success == 1
    assert detail.minutes[-1].backup_success == 1
    assert detail.window.requests == 2
    assert detail.window.unknown == 5
    assert detail.minutes[0].unknown == (5 if length == 1 else 3)
    assert detail.minutes[-1].unknown == (5 if length == 1 else 2)
    assert detail.usage.status == "partial"
    assert detail.usage.last_backup_at == end - second
    assert detail.usage.last_primary_at == start + second


@pytest.mark.asyncio
async def test_detail_window_scopes_cache_and_guarded_query(targets):
    session = session_with()
    results = {
        length: await usage.detail(session, targets, window_minutes=length)
        for length in (1, 5, 15)
    }
    assert await usage.detail(session, targets) == results[15]
    for length, result in results.items():
        assert result.usage.end - result.usage.start == timedelta(minutes=length)
        assert result == await usage.detail(session, targets, window_minutes=length)
    assert session.exec.await_count == 3
    for call, result in zip(
        session.exec.await_args_list, results.values(), strict=True
    ):
        params = call.args[0].compile().params.values()
        lower, upper = sorted(v for v in params if isinstance(v, datetime))
        assert lower == result.usage.start - timedelta(seconds=10)
        assert upper == result.usage.end + timedelta(seconds=10)


def test_aliases_and_hidden_resources_are_not_evidence():
    for row in (
        target(deployment_id=None),
        target(overridden_model_name="model:adapter"),
        target(model_id=None, deployment_id=None, provider_id=42),
    ):
        assert not usage._bindings([row])
    provider = target(
        model_id=None, deployment_id=None, provider_id=42, visible_provider_id=42
    )
    assert usage._bindings([provider]) == {(None, 42): provider}
    assert not usage._bindings([provider, provider])
    assert not usage._bindings([target(), target(backup=True)])


@pytest.mark.asyncio
async def test_skip_usage_for_primary_only_list_and_ambiguous_sources():
    session = session_with()
    assert await usage.summaries(session, {6: [target()]}) == {}
    ambiguous = [target(), target(backup=True)]
    assert (await usage.summaries(session, {6: ambiguous}))[6].status == "insufficient"
    assert (await usage.detail(session, ambiguous)).window is None
    session.exec.assert_not_awaited()


@pytest.mark.asyncio
async def test_page_reads_latest_per_source_once_and_scopes_owner_and_revision(targets):
    session = session_with(
        SimpleNamespace(
            model_route_id=6,
            model_id=2,
            provider_id=None,
            last_at=TIME,
        )
    )
    groups = {6: targets, 7: [target(3, rid=7, owner=8, backup=True)]}
    a, b = await asyncio.gather(
        usage.summaries(session, groups), usage.summaries(session, groups)
    )
    assert a == b and a[6].last_backup_at == TIME and a[7].last_backup_at is None
    assert await usage.summaries(session, {6: targets}) == {6: a[6]}
    session.exec.assert_awaited_once()
    for dialect in (postgresql.dialect(), mysql.dialect()):
        sql = str(
            session.exec.await_args.args[0].compile(
                dialect=dialect, compile_kwargs={"literal_binds": True}
            )
        )
        assert "GROUP BY" in sql and "max(" in sql and "request_id" not in sql
        assert "owner_principal_id = 12" in sql and "owner_principal_id = 8" in sql
        assert "model_route_id IN (6)" in sql and "model_route_id IN (7)" in sql
    targets[1].updated_at = TIME + timedelta(seconds=1)
    result = (await usage.summaries(session, {6: targets}))[6]
    assert result.last_backup_at is None
    assert result.status == "partial"
    assert session.exec.await_count == 2
    sql = str(session.exec.await_args.args[0])
    assert sql.count("model_usage_details.started_at >=") == 2


@pytest.mark.asyncio
async def test_incomplete_window_after_role_change(targets):
    targets[1].updated_at = TIME - timedelta(seconds=5)
    session = session_with(
        report("a", 2, at=TIME - timedelta(seconds=6)), report("b", 1)
    )
    result = await usage.detail(session, targets)
    assert result.usage.status == "partial"
    assert result.usage.last_backup_at is None
    assert result.window.requests == result.window.unknown == 1


@pytest.mark.asyncio
async def test_budget_failure_is_not_zero_traffic(targets, monkeypatch):
    at = datetime.now(timezone.utc) - timedelta(seconds=30)
    session = session_with(report("a", 1, at=at), report("b", 2, at=at))
    monkeypatch.setattr(usage, "_MAX_REPORTS", 1)
    detail = await usage.detail(session, targets)
    assert detail.window is None and detail.usage.status == "limited"
    assert detail.usage.limit_reason == "volume"
    monkeypatch.setattr(usage, "_MAX_REPORTS", 2)
    shorter = await usage.detail(session, targets, window_minutes=5)
    assert shorter.window.requests == 2 and shorter.usage.limit_reason is None
    session.exec.side_effect = TimeoutError
    shortest = await usage.detail(session, targets, window_minutes=1)
    assert shortest.usage.limit_reason == "timeout"
    assert await usage.detail(session, targets) == detail
    result = await usage.summaries(session, {6: targets})
    assert result[6].status == "limited"
    assert result[6].limit_reason == "timeout"
    assert result[6].last_backup_at is None


@pytest.mark.asyncio
async def test_summary_volume_budget_reports_reason(targets, monkeypatch):
    monkeypatch.setattr(usage, "_MAX_SOURCES", 1)
    result = await usage.summaries(session_with(object(), object()), {6: targets})
    assert result[6].status == "limited"
    assert result[6].limit_reason == "volume"
