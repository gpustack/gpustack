"""Bounded, on-demand reads of existing metering data for route managers.

The owner is authorized before each lookup. Only route aggregates are shared
within that scope. Consumer identities, request IDs and raw rows never enter
the cache or the public response.
"""

import asyncio
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Sequence, Tuple

from cachetools import TTLCache
from sqlalchemy import Row, and_, case, func, literal, or_
from sqlmodel import col, select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.schemas import model_route_observations as obs
from gpustack.schemas.common import UTCDateTime
from gpustack.schemas.model_usage_details import (
    ModelUsageDetails as Usage,
    USAGE_STATUS_OK,
    USAGE_STATUS_ERROR,
)

_MINUTE = timedelta(minutes=1)
_WINDOW = timedelta(minutes=obs.DEFAULT_WINDOW_MINUTES)
_LAG = timedelta(seconds=10)
_READ_SECONDS = 1.5
_MAX_REPORTS = 30000
_MAX_SOURCES = 2048
# One active range scan per API process. Recheck the cache inside the lock
# so concurrent viewers can use a single result.
_scan = asyncio.Lock()
_recent = TTLCache(maxsize=2048, ttl=45)
_details = TTLCache(maxsize=128, ttl=30)


def _key(rows: Sequence[Row]) -> tuple:
    return tuple(
        sorted(
            (
                r.id,
                r.route_id,
                r.owner_principal_id,
                r.assignment_at,
                r.created_at,
                getattr(r, "name", None),
                r.model_id,
                r.provider_id,
                r.deployment_id,
                r.visible_provider_id,
                r.overridden_model_name,
                bool(r.fallback_status_codes),
            )
            for r in rows
        )
    )


def _cutoff(rows: Sequence[Row]) -> datetime:
    """Only changes to target assignments invalidate attribution after recovery."""
    created = max(row.created_at for row in rows)
    stamp = rows[0].assignment_at
    if stamp is None:
        return created
    try:
        return max(created, datetime.fromisoformat(stamp))
    except (TypeError, ValueError):
        # A malformed or timezone-less assignment must not validate old traffic.
        return datetime.max.replace(tzinfo=timezone.utc)


def _evidence(
    rows: Sequence[Row], end: datetime, window: timedelta = _WINDOW
) -> obs.UsageEvidence:
    start = end - window
    changed = _cutoff(rows) if rows else end
    sources = _bindings(rows)
    if changed >= end or not sources:
        status = "insufficient"
    elif changed > start or len(sources) != len(rows):
        status = "partial"
    else:
        status = "available"
    return obs.UsageEvidence(start=start, end=end, status=status)


def _bindings(rows: Sequence[Row]) -> Dict[Tuple, Row]:
    """A provider ID alone cannot distinguish two targets at the same provider."""
    sources = {}
    for row in rows:
        key = row.model_id, row.provider_id
        if (
            (row.model_id is None) == (row.provider_id is None)
            or key != (row.deployment_id, row.visible_provider_id)
            or (row.model_id is not None and row.overridden_model_name)
            or key in sources
        ):
            sources[key] = None
        else:
            sources[key] = row
    return {k: v for k, v in sources.items() if v is not None}


def _note(evidence: obs.UsageEvidence, target: Row, at: datetime) -> None:
    if target.fallback_status_codes:
        evidence.last_backup_at = max(evidence.last_backup_at or at, at)
    else:
        evidence.last_primary_at = max(evidence.last_primary_at or at, at)


def _scope(groups: Dict[int, List[Row]]):
    # Match both the authorized parent and the producer snapshot on each
    # report, including unscoped administrators viewing several owners.
    by_owner = defaultdict(list)
    for rid, rows in groups.items():
        by_owner[rows[0].owner_principal_id].append(rid)
    return or_(
        *(
            and_(
                Usage.owner_principal_id == owner,
                col(Usage.model_route_id).in_(ids),
            )
            for owner, ids in by_owner.items()
        )
    )


def _latest_statement(
    groups: Dict[int, List[Row]], cutoffs: Dict[int, datetime], end: datetime
):
    columns = (Usage.model_route_id, Usage.model_id, Usage.provider_id)
    # A stream can begin before the window and still provide evidence of
    # activity. Only the assignment boundary applies to its start time.
    # Most reports postdate every assignment on the page. Only older
    # streams need the per-route comparison inside MAX.
    by_route = {i: literal(at, type_=UTCDateTime()) for i, at in cutoffs.items()}
    valid_time = Usage.started_at <= Usage.completed_at
    assigned = and_(
        valid_time,
        or_(
            Usage.started_at >= max(cutoffs.values()),
            Usage.started_at >= case(by_route, value=Usage.model_route_id),
        ),
    )
    return (
        select(
            *columns,
            func.max(case((assigned, Usage.completed_at))).label("last_at"),
            func.min(Usage.started_at).label("first_start"),
            func.max(case((valid_time, 0), else_=1)).label("invalid_time"),
            # The list cannot pair failures with successes across targets
            # without fetching request IDs. Warn even when only a failure survives.
            func.max(case((Usage.status_code == USAGE_STATUS_OK, 0), else_=1)).label(
                "has_failure"
            ),
        )
        .where(
            _scope(groups),
            Usage.deleted_at.is_(None),
            Usage.completed_at >= end - _WINDOW,
            Usage.completed_at < end,
        )
        .group_by(*columns)
        .limit(_MAX_SOURCES + 1)
    )


async def _latest(
    session: AsyncSession, groups: Dict[int, List[Row]], end: datetime
) -> Dict[int, obs.UsageEvidence]:
    result = {rid: _evidence(rows, end) for rid, rows in groups.items()}
    valid = {
        i: rows for i, rows in groups.items() if result[i].status != "insufficient"
    }
    if not valid:
        return result
    cutoffs = {i: _cutoff(rows) for i, rows in valid.items()}
    statement = _latest_statement(valid, cutoffs, end)
    sources = {i: _bindings(rows) for i, rows in valid.items()}
    latest = (await session.exec(statement)).all()
    if len(latest) > _MAX_SOURCES:
        for i in valid:
            result[i].status = "limited"
            result[i].limit_reason = "volume"
        return result
    for report in latest:
        rid = report.model_route_id
        target = sources[rid].get((report.model_id, report.provider_id))
        if not target or report.last_at is None:
            result[rid].status = "partial"
            continue
        if report.has_failure:
            result[rid].attempts_may_be_missing = True
        if (
            report.has_failure
            or report.invalid_time
            or report.first_start < cutoffs[rid]
        ):
            result[rid].status = "partial"
        _note(result[rid], target, report.last_at)
    return result


async def summaries(
    session: AsyncSession, groups: Dict[int, List[Row]]
) -> Dict[int, obs.UsageEvidence]:
    """Batch only visible routes with a configured backup. No request-ID grouping."""
    keys = {
        i: _key(rows)
        for i, rows in groups.items()
        if any(r.fallback_status_codes for r in rows)
    }
    if not keys:
        return {}
    end = datetime.now(timezone.utc) - _LAG
    values = {i: _recent[k] for i, k in keys.items() if k in _recent}
    if len(values) == len(keys):
        return values
    missing = {}
    try:
        async with asyncio.timeout(_READ_SECONDS):
            async with _scan:
                values.update({i: _recent[k] for i, k in keys.items() if k in _recent})
                missing = {i: groups[i] for i in keys if i not in values}
                if missing:
                    values.update(await _latest(session, missing, end))
                    for i in missing:
                        _recent[keys[i]] = values[i]
    except TimeoutError:
        for i in keys.keys() - values.keys():
            values[i] = obs.UsageEvidence(
                start=end - _WINDOW, end=end, status="limited", limit_reason="timeout"
            )
            # A timeout spent waiting for another page's scan gives no
            # reason to block this page's next lookup for the cache TTL.
            if i in missing:
                values[i] = _recent.setdefault(keys[i], values[i])
            else:
                values[i] = _recent.get(keys[i], values[i])
    return values


def _target_result(row: Row) -> obs.TargetResult:
    return obs.TargetResult(
        target_id=row.id,
        name=row.name,
        role="backup" if row.fallback_status_codes else "primary",
        source="model" if row.model_id else "provider",
        model_id=row.deployment_id,
        provider_id=row.visible_provider_id,
    )


def _classify(
    reports: List[Row], sources: Dict[Tuple, Row]
) -> Optional[Dict[int, bool]]:
    """Count a target once per request. Ambiguous successes cannot be apportioned."""
    if len({(r.api_key_id, r.user_id, r.operation) for r in reports}) != 1:
        return None
    outcomes = {}
    success = None
    for row in reports:
        target = sources.get((row.model_id, row.provider_id))
        if target is None or row.status_code not in (
            USAGE_STATUS_OK,
            USAGE_STATUS_ERROR,
        ):
            return None
        ok = row.status_code == USAGE_STATUS_OK
        if ok:
            # Identical deliveries can span flushes. Distinct successes cannot
            # both be the terminal attempt of the same downstream request.
            attempt = (target.id, row.started_at, row.completed_at)
            if success is not None and success != attempt:
                return None
            success = attempt
        outcomes[target.id] = ok or outcomes.get(target.id, False)
    if success and any(row.completed_at > success[2] for row in reports):
        return None
    return outcomes


def _count(
    reports: List[Row],
    sources: Dict[Tuple, Row],
    targets: Dict[int, obs.TargetResult],
    minute: obs.RouteMinute,
    evidence: obs.UsageEvidence,
) -> None:
    outcomes = _classify(reports, sources)
    if not outcomes:
        minute.unknown += 1
        return
    backup = {i for i in outcomes if targets[i].role == "backup"}
    if backup and any(ok for i, ok in outcomes.items() if i not in backup):
        minute.unknown += 1
        return
    minute.requests += 1
    minute.backup_requests += int(bool(backup))
    if not any(outcomes.values()):
        minute.no_success += 1
        # An empty or interrupted report can win a buffer tie. Lack of a
        # stored success cannot rule out another selection or fallback.
        evidence.attempts_may_be_missing = True
        evidence.status = "partial"
    elif backup:
        minute.backup_success += 1
    else:
        minute.primary_success += 1
    for i, ok in outcomes.items():
        targets[i].requests += 1
        targets[i].success += int(ok)
    for row in reports:
        _note(evidence, sources[row.model_id, row.provider_id], row.completed_at)


def _aggregate(
    rows: Sequence[Row], evidence: obs.UsageEvidence, reports: List[Row]
) -> obs.UsageDetail:
    sources = _bindings(rows)
    targets = {r.id: _target_result(r) for r in sources.values()}
    minutes = [
        obs.RouteMinute(start=evidence.start + i * _MINUTE)
        for i in range((evidence.end - evidence.start) // _MINUTE)
    ]
    cutoff = max(_cutoff(rows), evidence.start)
    groups = defaultdict(list)
    for row in reports:
        if not row.request_id or not row.request_id.strip():
            if evidence.start <= row.completed_at < evidence.end:
                minutes[(row.completed_at - evidence.start) // _MINUTE].unknown += 1
            continue
        groups[row.request_id].append(row)
    for group in groups.values():
        # Guard rows can invalidate a chain but never contribute their own
        # traffic or move a request to a different minute.
        times = [
            r.completed_at
            for r in group
            if evidence.start <= r.completed_at < evidence.end
        ]
        if not times:
            continue
        minute = minutes[(max(times) - evidence.start) // _MINUTE]
        if len(times) != len(group) or any(
            r.started_at is None or not cutoff <= r.started_at <= r.completed_at
            for r in group
        ):
            minute.unknown += 1
            continue
        _count(group, sources, targets, minute, evidence)
    window = obs.RouteWindow(
        **{k: sum(getattr(m, k) for m in minutes) for k in obs.RouteWindow.model_fields}
    )
    if window.unknown:
        evidence.status = "partial" if window.requests else "insufficient"
    return obs.UsageDetail(
        usage=evidence,
        window=window,
        minutes=minutes,
        targets=sorted(
            targets.values(), key=lambda t: (t.role == "backup", t.target_id)
        ),
    )


async def _read_detail(
    session: AsyncSession, rows: Sequence[Row], evidence: obs.UsageEvidence
) -> obs.UsageDetail:
    # Include a short guard on both edges to avoid splitting a fallback chain.
    statement = (
        select(
            Usage.model_id,
            Usage.provider_id,
            Usage.request_id,
            Usage.status_code,
            Usage.api_key_id,
            Usage.user_id,
            Usage.operation,
            Usage.started_at,
            Usage.completed_at,
        )
        .where(
            _scope({rows[0].route_id: list(rows)}),
            Usage.deleted_at.is_(None),
            Usage.completed_at >= evidence.start - _LAG,
            Usage.completed_at < evidence.end + _LAG,
        )
        .limit(_MAX_REPORTS + 1)
    )
    reports = (await session.exec(statement)).all()
    if len(reports) > _MAX_REPORTS:
        evidence.status = "limited"
        evidence.limit_reason = "volume"
        return obs.UsageDetail(usage=evidence)
    return await asyncio.to_thread(_aggregate, rows, evidence, reports)


async def detail(
    session: AsyncSession,
    rows: Sequence[Row],
    *,
    window_minutes: obs.WindowMinutes = obs.DEFAULT_WINDOW_MINUTES,
    retry_timeout: bool = False,
) -> obs.UsageDetail:
    """Compute bounded deduplicated counts only when a manager opens a route."""
    end = datetime.now(timezone.utc) - _LAG
    evidence = _evidence(rows, end, timedelta(minutes=window_minutes))
    if evidence.status == "insufficient":
        return obs.UsageDetail(usage=evidence)
    key = (_key(rows), window_minutes)
    cached = _details.get(key)
    if cached is not None:
        if not retry_timeout or cached.usage.limit_reason != "timeout":
            return cached
        # Only an explicit retry can discard a timeout. Concurrent retries
        # share the scan and keep the same queue and execution budget.
        _details.pop(key, None)
    try:
        async with asyncio.timeout(_READ_SECONDS):
            async with _scan:
                if key not in _details:
                    _details[key] = await _read_detail(
                        session, rows, evidence.model_copy()
                    )
                return _details[key]
    except TimeoutError:
        evidence.status = "limited"
        evidence.limit_reason = "timeout"
        return _details.setdefault(key, obs.UsageDetail(usage=evidence))
