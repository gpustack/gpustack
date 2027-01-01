"""Deduplication of gateway usage reports inside the ingest buffer.

The token-usage plugin delivers a usage report at least once: a batch that
fails is retried, and a retry re-sends the same report. A report repeated
while the first one is still in this process's buffer must add neither a
second audit row nor a second rollup.

The window is the buffer plus the write in flight -- roughly one flush
interval. Once the write resolves the request id leaves the window, so a
report that arrives after that is written again: nothing is consulted in the
database, and the column and index a durable guarantee would need are not
part of this.

The key is the reported ``request_id``, which identifies a *downstream*
request rather than a filter-chain run. A fallback pass is an internal
redirect of one downstream request. Final usage takes precedence over an
empty or incomplete report while both are buffered.
"""

import asyncio
from contextlib import asynccontextmanager
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.auth import gateway_metrics_token_auth
from gpustack.routes import gateway_metrics
from gpustack.schemas.api_keys import ApiKey
from gpustack.schemas.deleted_api_keys import DeletedApiKey
from gpustack.schemas.clusters import Cluster
from gpustack.schemas.model_provider import ModelProvider
from gpustack.schemas.model_routes import ModelRoute, ModelRouteTarget
from gpustack.schemas.model_usage import ModelUsage
from gpustack.schemas.model_usage_details import ModelUsageDetails
from gpustack.schemas.models import Model
from gpustack.schemas.principals import Principal, PrincipalType
from gpustack.server import metrics_collector as mc
from gpustack.server.metrics_collector import (
    ModelUsageMetrics,
    accumulate_gateway_metrics,
    flush_gateway_metrics,
    gateway_details_buffer,
    gateway_details_by_id,
)
from gpustack.server.route_observations import usage

NOW = datetime(2026, 12, 1, 12, 0, 0)
REQUEST_ID = "f333e8fa-2a54-4c1c-8d57-8360efbd5010"
OTHER_REQUEST_ID = "40ca0508-afb2-4243-a0cb-b97a883c3b11"
THIRD_REQUEST_ID = "6d3b4f5e-4b3a-4a2b-9c1d-0e1f2a3b4c5d"


def _metric(**overrides):
    fields = {
        "model": "qwen3-0.6b",
        "model_id": 1,
        "user_id": 7,
        "model_route_id": 1,
        "completed": True,
        "input_token": 10,
        "output_token": 5,
        "total_token": 15,
    }
    fields.update(overrides)
    return ModelUsageMetrics(**fields)


@pytest.fixture(autouse=True)
def clear_buffers():
    for buffers in (gateway_details_buffer, gateway_details_by_id):
        buffers.clear()
    mc._has_superseded_details = False
    mc._BATCH_DUPLICATE_REPORT_THROTTLE.reset()
    mc._BUFFER_DUPLICATE_REPORT_THROTTLE.reset()
    mc._DETAILS_OVERFLOW_THROTTLE.reset()
    mc._oversized_reported_id_warned_at.clear()
    mc._oversized_reported_id_suppressed.clear()
    yield
    for buffers in (gateway_details_buffer, gateway_details_by_id):
        buffers.clear()
    mc._has_superseded_details = False


@pytest.fixture(autouse=True)
def pin_rollup_tz(monkeypatch):
    monkeypatch.setattr(mc, "_ROLLUP_TZ", ZoneInfo("UTC"))


@pytest_asyncio.fixture
async def db(monkeypatch):
    engine = create_async_engine("sqlite+aiosqlite://")
    async with engine.begin() as conn:
        for table in (
            Model,
            ModelProvider,
            Principal,
            ApiKey,
            DeletedApiKey,
            ModelRoute,
            ModelRouteTarget,
            Cluster,
            ModelUsage,
            ModelUsageDetails,
        ):
            await conn.run_sync(table.__table__.create)

    async with AsyncSession(engine, expire_on_commit=False) as s:
        s.add(
            Model(
                id=1,
                name="qwen3-0.6b",
                source="huggingface",
                created_at=NOW,
                updated_at=NOW,
            )
        )
        s.add(
            Model(
                id=2,
                name="primary",
                source="huggingface",
                created_at=NOW,
                updated_at=NOW,
            )
        )
        s.add(
            Principal(
                id=7,
                kind=PrincipalType.USER,
                name="alice",
                source="local",
                is_admin=False,
                is_active=True,
                created_at=NOW,
                updated_at=NOW,
            )
        )
        await s.commit()

        @asynccontextmanager
        async def _session():
            yield s

        monkeypatch.setattr("gpustack.server.metrics_collector.async_session", _session)
        yield SimpleNamespace(session=s)
    await engine.dispose()


async def _details(db):
    return (await db.session.exec(select(ModelUsageDetails))).all()


async def _rollups(db):
    return (await db.session.exec(select(ModelUsage))).all()


def _capture_flush(monkeypatch):
    """Capture the arguments ``flush_gateway_metrics`` hands to the store."""
    captured = {}

    async def capture(rollups, details):
        captured["rollups"] = list(rollups)
        captured["details"] = list(details)

    monkeypatch.setattr(mc, "store_usage_metrics", capture)
    return captured


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "creator, target_model, override, deleted, expected",
    [
        (1, 1, "qwen3-0.6b:sql", False, 1),
        (1, 1, "qwen3-0.6b:other", False, 0),
        (1, 2, "qwen3-0.6b:sql", False, 0),
        (2, 1, "qwen3-0.6b:sql", False, 0),
        (1, 1, "qwen3-0.6b:sql", True, 0),
    ],
)
async def test_usage_matches_the_rewritten_adapter_on_a_shared_route(
    db, creator, target_model, override, deleted, expected
):
    # The gateway reports the selected target's downstream name while the
    # shared route keeps its public address through a deployment rename.
    route = ModelRoute(id=1, name="old:sql", created_model_id=creator)
    db.session.add_all(
        [
            route,
            ModelRouteTarget(
                route_id=1,
                route_name=route.name,
                name="adapter",
                model_id=target_model,
                overridden_model_name=override,
                deleted_at=NOW if deleted else None,
            ),
            ModelRouteTarget(
                route_id=1, route_name=route.name, name="other", model_id=2
            ),
        ]
    )
    await db.session.commit()
    await accumulate_gateway_metrics(
        [_metric(model="qwen3-0.6b:sql", request_id=REQUEST_ID)]
    )
    await flush_gateway_metrics()

    for rows in (await _details(db), await _rollups(db)):
        assert len(rows) == expected
        if expected:
            (row,) = rows
            assert (row.model_route_id, row.model_route_name, row.model_id) == (
                1,
                "old:sql",
                1,
            )
            assert (row.prompt_token_count, row.completion_token_count) == (10, 5)


@pytest.mark.asyncio
async def test_a_report_repeated_inside_one_batch_is_stored_once(db):
    report = _metric(request_id=REQUEST_ID)

    await accumulate_gateway_metrics([report, report, report])
    await flush_gateway_metrics()

    rows = await _details(db)
    assert len(rows) == 1
    assert rows[0].request_id == REQUEST_ID
    (rollup,) = await _rollups(db)
    assert rollup.request_count == 1
    assert rollup.prompt_token_count == 10
    assert rollup.completion_token_count == 5


@pytest.mark.asyncio
async def test_a_report_repeated_beside_a_buffered_one_is_stored_once(db):
    await accumulate_gateway_metrics([_metric(request_id=REQUEST_ID)])
    await accumulate_gateway_metrics([_metric(request_id=REQUEST_ID)])
    await accumulate_gateway_metrics([_metric(request_id=OTHER_REQUEST_ID)])
    await flush_gateway_metrics()

    assert {row.request_id for row in await _details(db)} == {
        REQUEST_ID,
        OTHER_REQUEST_ID,
    }
    (rollup,) = await _rollups(db)
    assert rollup.request_count == 2


@pytest.mark.asyncio
async def test_two_final_reports_for_one_request_keep_the_first_in_the_window(db):
    # Different token counts alone are no reason to replace final usage.
    await accumulate_gateway_metrics([_metric(request_id=REQUEST_ID)])
    await accumulate_gateway_metrics(
        [_metric(request_id=REQUEST_ID, input_token=3, output_token=4)]
    )
    await flush_gateway_metrics()

    rows = await _details(db)
    assert len(rows) == 1
    assert rows[0].request_id == REQUEST_ID
    (rollup,) = await _rollups(db)
    assert rollup.request_count == 1
    assert rollup.prompt_token_count == 10
    assert rollup.completion_token_count == 5


def _fallback_reports(stream, response_id):
    failed = _metric(
        request_id=REQUEST_ID,
        model_id=2,
        model='primary',
        completed=not stream,
        status_code=500 if stream else 200,
        input_token=0,
        output_token=0,
        total_token=0,
        request_content_bytes=28,
    )
    success = _metric(
        request_id=REQUEST_ID,
        upstream_response_id=response_id,
        status_code=200,
        input_token=21,
        output_token=3 if response_id else 0,
        total_token=24 if response_id else 21,
    )
    return failed, success


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stream,response_id", [(False, "chat"), (True, "sse"), (False, None)]
)
@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
async def test_successful_fallback_supplies_the_detail_and_rollup(
    db, stream, response_id, split, reverse
):
    failed, success = _fallback_reports(stream, response_id)
    reports = [success, failed] if reverse else [failed, success]
    if split:
        for report in reports:
            await accumulate_gateway_metrics([report])
    else:
        await accumulate_gateway_metrics(reports)
    await flush_gateway_metrics()

    (row,) = await _details(db)
    assert row.request_id == REQUEST_ID
    assert row.model_id == success.model_id
    assert row.upstream_response_id == response_id
    assert row.completed and row.status_code == 200
    assert row.prompt_token_count == success.input_token
    assert row.completion_token_count == success.output_token
    (rollup,) = await _rollups(db)
    assert rollup.model_id == success.model_id
    assert rollup.request_count == 1
    assert rollup.prompt_token_count == success.input_token
    assert rollup.completion_token_count == success.output_token


def _observation_targets(failed, backup, owner, now):
    return [
        SimpleNamespace(
            id=m.model_id,
            route_id=m.model_route_id,
            owner_principal_id=owner,
            model_id=m.model_id,
            deployment_id=m.model_id,
            provider_id=None,
            visible_provider_id=None,
            created_at=now - timedelta(hours=1),
            assignment_at=None,
            overridden_model_name=None,
            name=m.model,
            fallback_status_codes=["5xx"] if m is backup else [],
        )
        for m in (failed, backup)
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("delivery", ["batch", "buffer", "separate_flushes"])
@pytest.mark.parametrize("has_usage", [True, False])
async def test_route_observations_follow_metered_fallback_reports(
    db, monkeypatch, delivery, has_usage
):
    monkeypatch.setattr(usage, "_recent", {})
    monkeypatch.setattr(usage, "_details", {})
    failed, backup = _fallback_reports(True, "backup")
    now = datetime.now(timezone.utc)
    at = int((now - timedelta(minutes=2)).timestamp() * 1000)
    failed.started_at, failed.completed_at = at - 1000, at
    backup.started_at, backup.completed_at = at, at + 1000
    if not has_usage:
        # A successful response without metered units cannot supersede
        # a buffered primary error.
        backup.input_token = backup.output_token = backup.total_token = 0
    if delivery == "batch":
        await accumulate_gateway_metrics([failed, backup])
    else:
        await accumulate_gateway_metrics([failed])
        if delivery == "separate_flushes":
            await flush_gateway_metrics()
        await accumulate_gateway_metrics([backup])
    await flush_gateway_metrics()

    rows = await _details(db)
    rollups = await _rollups(db)
    if delivery == "separate_flushes":
        assert sorted(r.model_id for r in rows) == [1, 2]
    else:
        (row,) = rows
        (rollup,) = rollups
        expected = backup if has_usage else failed
        assert row.model_id == rollup.model_id == expected.model_id
        assert row.request_count == rollup.request_count == 1

    targets = _observation_targets(failed, backup, rows[0].owner_principal_id, now)
    backup_recorded = has_usage or delivery == "separate_flushes"
    detail = await usage.detail(db.session, targets)
    summary = (await usage.summaries(db.session, {1: targets}))[1]
    assert detail.window.requests == 1
    assert detail.window.primary_success == 0
    assert detail.window.backup_requests == int(backup_recorded)
    assert detail.window.backup_success == int(backup_recorded)
    assert detail.window.no_success == int(not backup_recorded)
    assert detail.window.unknown == 0
    for evidence in (detail.usage, summary):
        if backup_recorded:
            assert evidence.last_backup_at == datetime.fromtimestamp(
                backup.completed_at / 1000, timezone.utc
            )
        else:
            assert evidence.status == "partial"
            assert evidence.attempts_may_be_missing
            assert evidence.last_backup_at is None


@pytest.mark.asyncio
async def test_stream_activity_requires_the_same_assignment_but_not_a_full_window(
    db, monkeypatch
):
    monkeypatch.setattr(usage, "_recent", {})
    monkeypatch.setattr(usage, "_details", {})
    failed, backup = _fallback_reports(True, "backup")
    now = datetime.now(timezone.utc).replace(microsecond=0)
    start = now - timedelta(minutes=17)
    end = now - timedelta(minutes=2)
    backup.started_at = int(start.timestamp() * 1000)
    backup.completed_at = int(end.timestamp() * 1000)
    await accumulate_gateway_metrics([backup])
    await flush_gateway_metrics()
    (row,) = await _details(db)
    targets = _observation_targets(failed, backup, row.owner_principal_id, now)
    summary = (await usage.summaries(db.session, {1: targets}))[1]
    assert summary.last_backup_at == end
    # The activity indicator can use the completion, but the request
    # crosses the interval and cannot enter its outcome denominator.
    detail = await usage.detail(db.session, targets)
    assert detail.window.requests == 0 and detail.window.unknown == 1
    for target in targets:
        target.assignment_at = (start + timedelta(seconds=1)).isoformat()
    summary = (await usage.summaries(db.session, {1: targets}))[1]
    assert summary.last_backup_at is None and summary.status == "partial"


@pytest.mark.asyncio
async def test_two_successful_targets_across_flushes_have_no_unique_winner(
    db, monkeypatch
):
    monkeypatch.setattr(usage, "_details", {})
    primary, backup = _fallback_reports(False, "backup")
    now = datetime.now(timezone.utc)
    for index, report in enumerate((primary, backup)):
        report.started_at = int((now.timestamp() - 120 + index) * 1000)
        report.completed_at = report.started_at + 500
        await accumulate_gateway_metrics([report])
        await flush_gateway_metrics()
    rows = await _details(db)
    assert [row.status_code for row in rows] == [200, 200]
    targets = _observation_targets(primary, backup, rows[0].owner_principal_id, now)
    detail = await usage.detail(db.session, targets)
    assert detail.usage.status == "insufficient"
    assert detail.window.unknown == 1 and detail.window.requests == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("write_fails", [False, True])
async def test_fallback_arriving_during_flush_keeps_its_own_reservation(
    db, monkeypatch, write_fails
):
    failed, success = _fallback_reports(True, "fallback")
    store = mc.store_usage_metrics

    async def delayed_store(rollups, details):
        await accumulate_gateway_metrics([failed, success])
        if write_fails:
            raise RuntimeError("write failed")
        await store(rollups, details)

    await accumulate_gateway_metrics([failed])
    with monkeypatch.context() as patch:
        patch.setattr(mc, "store_usage_metrics", delayed_store)
        await flush_gateway_metrics()
    assert [r.upstream_response_id for r in gateway_details_buffer] == ['fallback']
    await accumulate_gateway_metrics([success])
    await flush_gateway_metrics()

    rows = await _details(db)
    assert len(rows) == (1 if write_fails else 2)
    assert [r.upstream_response_id for r in rows if r.completed] == ["fallback"]
    assert sum(r.completion_token_count for r in await _rollups(db)) == 3
    assert not gateway_details_by_id


@pytest.mark.asyncio
@pytest.mark.parametrize("split", [False, True])
async def test_fallback_keeps_its_arrival_order_at_the_buffer_cap(
    db, monkeypatch, split
):
    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_BUFFER_MAX_SIZE", 1)
    failed, success = _fallback_reports(False, "winner")
    other = _metric(request_id=OTHER_REQUEST_ID)
    if split:
        await accumulate_gateway_metrics([failed])
        await accumulate_gateway_metrics([other, success])
    else:
        await accumulate_gateway_metrics([failed, other, success])
    await flush_gateway_metrics()

    (row,) = await _details(db)
    assert row.upstream_response_id == "winner"


@pytest.mark.asyncio
@pytest.mark.parametrize("write_fails", [False, True])
async def test_evicted_fallback_does_not_release_a_write_in_flight(
    db, monkeypatch, write_fails
):
    failed, success = _fallback_reports(True, "winner")
    store = mc.store_usage_metrics

    async def delayed_store(rollups, details):
        await accumulate_gateway_metrics(
            [success, _metric(request_id=OTHER_REQUEST_ID)]
        )
        await accumulate_gateway_metrics([failed])
        if write_fails:
            raise RuntimeError("write failed")
        await store(rollups, details)

    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_BUFFER_MAX_SIZE", 1)
    await accumulate_gateway_metrics([failed])
    with monkeypatch.context() as patch:
        patch.setattr(mc, "store_usage_metrics", delayed_store)
        await flush_gateway_metrics()
    await flush_gateway_metrics()

    ids = [r.request_id for r in await _details(db)]
    assert ids.count(OTHER_REQUEST_ID) == 1
    assert ids.count(REQUEST_ID) == (0 if write_fails else 1)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "field", ["user_id", "model_route_id", "organization_id", "access_key"]
)
async def test_an_unrelated_report_cannot_supersede_the_original(monkeypatch, field):
    failed, success = _fallback_reports(True, "unrelated")
    value = 99 if field.endswith("_id") and field != "organization_id" else "other"
    captured = _capture_flush(monkeypatch)
    await accumulate_gateway_metrics([failed])
    await accumulate_gateway_metrics([success.model_copy(update={field: value})])
    await flush_gateway_metrics()

    (row,) = captured["details"]
    assert row.model_id == failed.model_id
    assert not row.completed


@pytest.mark.asyncio
async def test_a_report_repeated_while_the_write_is_in_flight_is_stored_once(
    db, monkeypatch
):
    # Between the drain and the commit the row is in neither the buffer nor
    # the database, so only the ids this process is still holding can answer.
    store = mc.store_usage_metrics
    retried = asyncio.Event()
    finish_write = asyncio.Event()

    async def slow_store(rollups, details):
        await accumulate_gateway_metrics([_metric(request_id=REQUEST_ID)])
        retried.set()
        await finish_write.wait()
        await store(rollups, details)

    monkeypatch.setattr(mc, "store_usage_metrics", slow_store)

    await accumulate_gateway_metrics([_metric(request_id=REQUEST_ID)])
    flushing = asyncio.create_task(flush_gateway_metrics())
    await retried.wait()
    finish_write.set()
    await flushing

    assert len(await _details(db)) == 1
    assert gateway_details_buffer == []
    (rollup,) = await _rollups(db)
    assert rollup.request_count == 1


@pytest.mark.asyncio
async def test_a_failed_flush_rebuffers_the_batch_without_duplicating_it(
    db, monkeypatch
):
    store = mc.store_usage_metrics
    attempts = SimpleNamespace(count=0)

    async def failing_once(rollups, details):
        attempts.count += 1
        if attempts.count == 1:
            raise RuntimeError("database is down")
        await store(rollups, details)

    monkeypatch.setattr(mc, "store_usage_metrics", failing_once)

    await accumulate_gateway_metrics([_metric(request_id=REQUEST_ID)])
    await flush_gateway_metrics()
    assert len(gateway_details_buffer) == 1
    assert gateway_details_by_id.keys() == {REQUEST_ID}

    await flush_gateway_metrics()
    assert len(await _details(db)) == 1
    (rollup,) = await _rollups(db)
    assert rollup.request_count == 1


@pytest.mark.asyncio
async def test_deduplication_ends_when_the_write_resolves(db):
    # The window is the buffer plus the write in flight. A retry that lands
    # after its row was written is written again -- nothing is consulted in
    # the database.
    await accumulate_gateway_metrics([_metric(request_id=REQUEST_ID)])
    await flush_gateway_metrics()
    await accumulate_gateway_metrics([_metric(request_id=REQUEST_ID)])
    await flush_gateway_metrics()

    assert len(await _details(db)) == 2
    (rollup,) = await _rollups(db)
    assert rollup.request_count == 2


@pytest.mark.asyncio
async def test_reports_without_a_request_id_are_never_deduplicated(db):
    await accumulate_gateway_metrics([_metric(), _metric()])
    await flush_gateway_metrics()

    rows = await _details(db)
    assert len(rows) == 2
    assert [row.request_id for row in rows] == [None, None]
    (rollup,) = await _rollups(db)
    assert rollup.request_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_id",
    [
        # Wider than the column: ingest stores it as absent, so it is not a
        # key either.
        "a" * 256,
        # Names no request, and every report carrying one would collapse
        # into a single buffered report.
        "",
    ],
)
async def test_an_unusable_request_id_is_not_a_dedup_key(db, request_id):
    await accumulate_gateway_metrics(
        [_metric(request_id=request_id), _metric(request_id=request_id)]
    )
    await flush_gateway_metrics()

    assert len(await _details(db)) == 2


@pytest.mark.asyncio
async def test_an_overlong_request_id_is_reported_once_per_write(db, caplog):
    # The id is examined while buffering, while draining and while the row is
    # built, but the warning belongs to the write: one line, not one per pass.
    overlong = "a" * 256

    with caplog.at_level("WARNING"):
        await accumulate_gateway_metrics([_metric(request_id=overlong)])
        await flush_gateway_metrics()

    warnings = [
        record
        for record in caplog.records
        if "carried a request_id" in record.getMessage()
    ]
    assert len(warnings) == 1
    rows = await _details(db)
    assert [row.request_id for row in rows] == [None]


@pytest.mark.asyncio
async def test_a_retried_array_of_reports_is_stored_once(db):
    # End to end over the endpoint the plugin posts to, with the batch the
    # plugin sends and the retry of the same batch inside the window.
    app = FastAPI()
    app.include_router(gateway_metrics.router)
    app.dependency_overrides[gateway_metrics_token_auth] = lambda: None
    batch = [
        {
            "model": "qwen3-0.6b",
            "model_id": 1,
            "user_id": 7,
            "model_route_id": 1,
            "completed": True,
            "input_token": 10,
            "output_token": 5,
            "request_id": REQUEST_ID,
        },
        {
            "model": "qwen3-0.6b",
            "model_id": 1,
            "user_id": 7,
            "model_route_id": 1,
            "completed": True,
            "input_token": 3,
            "output_token": 4,
            "request_id": OTHER_REQUEST_ID,
        },
    ]

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        for _ in range(2):
            response = await client.post("/gateway-metrics", json=batch)
            assert response.status_code == 200

    await flush_gateway_metrics()

    assert {row.request_id for row in await _details(db)} == {
        REQUEST_ID,
        OTHER_REQUEST_ID,
    }
    (rollup,) = await _rollups(db)
    assert rollup.request_count == 2
    assert rollup.prompt_token_count == 13
    assert rollup.completion_token_count == 9


@pytest.mark.asyncio
async def test_a_duplicate_is_never_buffered(db, monkeypatch):
    # There is no separate rollup buffer to keep in sync any more: a report
    # that is dropped here never reaches the flush batch, so it cannot be
    # counted by either write.
    await accumulate_gateway_metrics([_metric(request_id=REQUEST_ID)])
    await accumulate_gateway_metrics([_metric(request_id=REQUEST_ID)])

    assert len(gateway_details_buffer) == 1
    assert gateway_details_by_id.keys() == {REQUEST_ID}

    captured = _capture_flush(monkeypatch)
    await flush_gateway_metrics()

    (rollup,) = captured["rollups"]
    assert rollup.request_count == 1
    assert len(captured["details"]) == 1


@pytest.mark.asyncio
async def test_an_evicted_report_can_be_accepted_again_and_counted_once(
    db, monkeypatch, caplog
):
    # Eviction drops the audit row and its usage contribution together, so
    # the id has to stop answering for it: a retry is accepted again, and the
    # next flush counts it once.
    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_BUFFER_MAX_SIZE", 1)
    await accumulate_gateway_metrics([_metric(request_id=REQUEST_ID)])

    with caplog.at_level("WARNING"):
        await accumulate_gateway_metrics([_metric(request_id=OTHER_REQUEST_ID)])

    assert [metric.request_id for metric in gateway_details_buffer] == [
        OTHER_REQUEST_ID
    ]
    assert gateway_details_by_id.keys() == {OTHER_REQUEST_ID}
    assert "gateway_details_buffer exceeded cap" in caplog.text

    await accumulate_gateway_metrics([_metric(request_id=REQUEST_ID)])
    await flush_gateway_metrics()

    rows = await _details(db)
    assert [row.request_id for row in rows] == [REQUEST_ID]
    (rollup,) = await _rollups(db)
    assert rollup.request_count == 1
    assert rollup.prompt_token_count == 10


@pytest.mark.asyncio
async def test_a_retry_that_races_its_own_eviction_is_lost_not_double_counted(
    db, monkeypatch
):
    # X is buffered, then one batch carries X's retry and a newer row. The
    # retry is dropped while X's id is still registered, and the newer row
    # then evicts X and releases its id. X is lost outright: no audit row, no
    # usage. That is accepted over counting it twice.
    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_BUFFER_MAX_SIZE", 1)
    await accumulate_gateway_metrics([_metric(request_id=REQUEST_ID)])
    await accumulate_gateway_metrics(
        [
            _metric(request_id=REQUEST_ID),
            _metric(request_id=OTHER_REQUEST_ID),
        ]
    )
    await flush_gateway_metrics()

    rows = await _details(db)
    assert [row.request_id for row in rows] == [OTHER_REQUEST_ID]
    (rollup,) = await _rollups(db)
    assert rollup.request_count == 1


@pytest.mark.asyncio
async def test_overflow_skips_retained_rows_without_superseded_details(monkeypatch):
    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_BUFFER_MAX_SIZE", 3)
    await accumulate_gateway_metrics(
        [
            _metric(request_id=REQUEST_ID),
            _metric(),
            _metric(request_id=OTHER_REQUEST_ID),
        ]
    )
    retained = gateway_details_buffer[1:]
    dedup_id = mc._dedup_request_id

    def checked_id(row):
        assert all(row is not other for other in retained)
        return dedup_id(row)

    monkeypatch.setattr(mc, "_dedup_request_id", checked_id)
    await accumulate_gateway_metrics([_metric(request_id=THIRD_REQUEST_ID)])

    assert [r.request_id for r in gateway_details_buffer] == [
        None,
        OTHER_REQUEST_ID,
        THIRD_REQUEST_ID,
    ]
    assert gateway_details_by_id.keys() == {OTHER_REQUEST_ID, THIRD_REQUEST_ID}


@pytest.mark.asyncio
async def test_failed_flush_preserves_buffered_and_in_flight_fallbacks(monkeypatch):
    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_BUFFER_MAX_SIZE", 3)
    failed, success = _fallback_reports(True, "first")
    other_failed, other_success = _fallback_reports(True, "second")
    other_failed.request_id = other_success.request_id = OTHER_REQUEST_ID

    async def failing_store(rollups, details):
        await accumulate_gateway_metrics([other_failed, success])
        await accumulate_gateway_metrics([other_success])
        raise RuntimeError("write failed")

    await accumulate_gateway_metrics(
        [_metric(request_id=THIRD_REQUEST_ID), _metric(), failed]
    )
    monkeypatch.setattr(mc, "store_usage_metrics", failing_store)
    await flush_gateway_metrics()

    # The stale buffered row cannot cost the restored, unkeyed row its slot.
    assert [r.request_id for r in gateway_details_buffer] == [
        None,
        REQUEST_ID,
        OTHER_REQUEST_ID,
    ]
    assert gateway_details_by_id.keys() == {REQUEST_ID, OTHER_REQUEST_ID}
    assert not mc._writing_by_id

    captured = _capture_flush(monkeypatch)
    await flush_gateway_metrics()
    assert [r.upstream_response_id for r in captured["details"]] == [
        None,
        "first",
        "second",
    ]
    assert not gateway_details_buffer
    assert not gateway_details_by_id


@pytest.mark.asyncio
async def test_trim_keeps_the_newest_rows_at_the_cap(monkeypatch, caplog):
    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_BUFFER_MAX_SIZE", 3)
    ids = [REQUEST_ID, OTHER_REQUEST_ID, THIRD_REQUEST_ID, "d", "e"]
    with caplog.at_level("WARNING"):
        await accumulate_gateway_metrics(
            [_metric(request_id=request_id) for request_id in ids]
        )

    assert [metric.request_id for metric in gateway_details_buffer] == ids[-3:]
    assert gateway_details_by_id.keys() == set(ids[-3:])


@pytest.mark.asyncio
async def test_overflow_is_reported_once_per_interval(monkeypatch, caplog):
    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_BUFFER_MAX_SIZE", 1)
    with caplog.at_level("WARNING"):
        for request_id in (REQUEST_ID, OTHER_REQUEST_ID, THIRD_REQUEST_ID):
            await accumulate_gateway_metrics([_metric(request_id=request_id)])

    warnings = [
        record
        for record in caplog.records
        if "gateway_details_buffer exceeded cap" in record.getMessage()
    ]
    assert len(warnings) == 1
    assert "dropped 1 oldest detail rows" in warnings[0].getMessage()


@pytest.mark.asyncio
async def test_batch_and_buffer_duplicates_are_reported_separately(caplog):
    with caplog.at_level("WARNING"):
        await accumulate_gateway_metrics(
            [_metric(request_id=REQUEST_ID) for _ in range(4)]
        )
        await accumulate_gateway_metrics([_metric(request_id=REQUEST_ID)])

    assert "Dropped 3 gateway usage report(s)" in caplog.text
    assert "repeated a request_id already seen in the same batch" in caplog.text
    assert "Dropped 1 gateway usage report(s)" in caplog.text
    assert "already buffered or being written" in caplog.text


@pytest.mark.asyncio
async def test_flush_aggregates_details_sharing_a_buffer_key(db):
    await accumulate_gateway_metrics(
        [
            _metric(request_id=REQUEST_ID, input_token=10, output_token=5),
            _metric(request_id=OTHER_REQUEST_ID, input_token=3, output_token=4),
            _metric(request_id=THIRD_REQUEST_ID, input_token=7, output_token=1),
        ]
    )
    await flush_gateway_metrics()

    assert len(await _details(db)) == 3
    (rollup,) = await _rollups(db)
    assert rollup.request_count == 3
    assert rollup.prompt_token_count == 20
    assert rollup.completion_token_count == 10


@pytest.mark.asyncio
async def test_flush_keeps_different_buffer_keys_separate(db):
    await accumulate_gateway_metrics(
        [
            _metric(request_id=REQUEST_ID, access_key="key-a"),
            _metric(request_id=OTHER_REQUEST_ID, access_key="key-b"),
        ]
    )
    await flush_gateway_metrics()

    rollups = await _rollups(db)
    assert len(rollups) == 2
    assert {rollup.request_count for rollup in rollups} == {1}


@pytest.mark.asyncio
async def test_flush_strips_per_request_tags_from_the_rollup(monkeypatch):
    await accumulate_gateway_metrics(
        [_metric(request_id=REQUEST_ID, attributes={"app": "web"})]
    )
    captured = _capture_flush(monkeypatch)
    await flush_gateway_metrics()

    (rollup,) = captured["rollups"]
    (detail,) = captured["details"]
    assert rollup.attributes is None
    assert detail.attributes == {"app": "web"}


@pytest.mark.asyncio
async def test_flush_buckets_a_stream_that_crosses_midnight(db):
    nov_14_ms = 1700000000000
    nov_15_ms = nov_14_ms + 24 * 3600 * 1000
    await accumulate_gateway_metrics(
        [
            _metric(request_id=REQUEST_ID, completed_at=nov_14_ms),
            _metric(request_id=OTHER_REQUEST_ID, completed_at=nov_15_ms),
        ]
    )
    await flush_gateway_metrics()

    rollups = await _rollups(db)
    assert {rollup.date for rollup in rollups} == {
        date(2023, 11, 14),
        date(2023, 11, 15),
    }


@pytest.mark.asyncio
async def test_flush_rollup_matches_incremental_merge():
    details = [
        _metric(
            request_id=REQUEST_ID,
            input_token=10,
            output_token=5,
            total_token=15,
            input_cached_token=2,
            attributes={"app": "web"},
        ),
        _metric(
            request_id=OTHER_REQUEST_ID,
            input_token=3,
            output_token=4,
            total_token=7,
            input_cached_token=1,
        ),
    ]
    expected = details[0].model_copy()
    expected.attributes = None
    mc._merge_rollup(expected, details[1])

    (rollup,) = mc._rollups_from_details(details)

    assert rollup == expected
