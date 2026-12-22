"""Deduplication of gateway usage reports inside the ingest buffer.

The token-usage plugin delivers a usage report at least once: a batch that
fails is retried, and a retry re-sends the same report. A report repeated
while the first one is still in this process's buffer must add neither a
second audit row nor a second rollup.

The window is the buffer plus the write in flight — roughly one flush
interval. Once the write resolves the request id leaves the window, so a
report that arrives after that is written again: nothing is consulted in the
database, and the column and index a durable guarantee would need are not
part of this.

The key is the reported ``request_id``, which identifies a *downstream*
request rather than a filter-chain run. A fallback pass is an internal
redirect of one downstream request and reports twice under the same id, so
the second report is dropped while the first is still in the window.
"""

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime
from types import SimpleNamespace

import pytest
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.auth import gateway_token_auth
from gpustack.routes import gateway_metrics
from gpustack.schemas.api_keys import ApiKey
from gpustack.schemas.clusters import Cluster
from gpustack.schemas.model_provider import ModelProvider
from gpustack.schemas.model_routes import ModelRoute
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
    gateway_details_request_ids,
    gateway_metrics_buffer,
)

NOW = datetime(2026, 12, 1, 12, 0, 0)
REQUEST_ID = "f333e8fa-2a54-4c1c-8d57-8360efbd5010"
OTHER_REQUEST_ID = "40ca0508-afb2-4243-a0cb-b97a883c3b11"


def _metric(**overrides):
    fields = {
        "model": "qwen3-0.6b",
        "model_id": 1,
        "user_id": 7,
        "model_route_id": 1,
        "completed": True,
        "input_token": 10,
        "output_token": 5,
    }
    fields.update(overrides)
    return ModelUsageMetrics(**fields)


@pytest.fixture(autouse=True)
def clear_buffers():
    for buffers in (
        gateway_metrics_buffer,
        gateway_details_buffer,
        gateway_details_request_ids,
    ):
        buffers.clear()
    yield
    for buffers in (
        gateway_metrics_buffer,
        gateway_details_buffer,
        gateway_details_request_ids,
    ):
        buffers.clear()


@pytest_asyncio.fixture
async def db(monkeypatch):
    engine = create_async_engine("sqlite+aiosqlite://")
    async with engine.begin() as conn:
        for table in (
            Model,
            ModelProvider,
            Principal,
            ApiKey,
            ModelRoute,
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
async def test_a_fallback_pass_reusing_the_request_id_is_dropped_in_the_window(
    db,
):
    # A fallback pass is an internal redirect of one downstream request and
    # reports again under the same id, with different token counts. The
    # second report is dropped while the first is still buffered, so neither
    # the audit trail nor the rollup records the pass.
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
    assert gateway_details_request_ids == {REQUEST_ID}

    await flush_gateway_metrics()
    assert len(await _details(db)) == 1
    (rollup,) = await _rollups(db)
    assert rollup.request_count == 1


@pytest.mark.asyncio
async def test_deduplication_ends_when_the_write_resolves(db):
    # The window is the buffer plus the write in flight. A retry that lands
    # after its row was written is written again — nothing is consulted in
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
    mc._oversized_reported_id_warned_at.clear()
    mc._oversized_reported_id_suppressed.clear()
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
    app.dependency_overrides[gateway_token_auth] = lambda: None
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
async def test_a_duplicate_is_dropped_before_it_reaches_the_rollup(db):
    # The rollup is aggregated while buffering, so a duplicate dropped later
    # than that would still have been counted.
    await accumulate_gateway_metrics([_metric(request_id=REQUEST_ID)])
    await accumulate_gateway_metrics([_metric(request_id=REQUEST_ID)])

    (buffered,) = gateway_metrics_buffer.values()
    assert buffered.request_count == 1
    assert len(gateway_details_buffer) == 1


@pytest.mark.asyncio
async def test_an_evicted_report_can_be_accepted_again_when_spill_is_unavailable(
    db, monkeypatch
):
    # Without a spill directory the row is gone for good, so its id must stop
    # answering for it: a retry has to be accepted again, even though the
    # rollup then counts that request a second time.
    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_BUFFER_MAX_SIZE", 1)
    await accumulate_gateway_metrics([_metric(request_id=REQUEST_ID)])
    await accumulate_gateway_metrics([_metric(request_id=OTHER_REQUEST_ID)])

    assert [metric.request_id for metric in gateway_details_buffer] == [
        OTHER_REQUEST_ID
    ]
    assert gateway_details_request_ids == {OTHER_REQUEST_ID}

    await accumulate_gateway_metrics([_metric(request_id=REQUEST_ID)])

    assert [metric.request_id for metric in gateway_details_buffer] == [REQUEST_ID]
    assert gateway_details_request_ids == {REQUEST_ID}


@pytest.mark.asyncio
async def test_batch_and_buffer_duplicates_are_reported_separately(caplog):
    mc._BATCH_DUPLICATE_REPORT_THROTTLE.reset()
    mc._BUFFER_DUPLICATE_REPORT_THROTTLE.reset()

    with caplog.at_level("WARNING"):
        await accumulate_gateway_metrics(
            [_metric(request_id=REQUEST_ID) for _ in range(4)]
        )
        await accumulate_gateway_metrics([_metric(request_id=REQUEST_ID)])

    assert "Dropped 3 gateway usage report(s)" in caplog.text
    assert "repeated a request_id already seen in the same batch" in caplog.text
    assert "Dropped 1 gateway usage report(s)" in caplog.text
    assert "already buffered or being written" in caplog.text
