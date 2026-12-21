"""``model_usage_details.report_id`` — the gateway plugin's per-report identity.

The plugin delivers a usage report at least once: a batch that fails is
retried, and every report carries ``report_id``, the SHA-256 hex of the report
marshalled without that field. A report whose id ingest has already recorded
must add neither a second audit row nor a second rollup, whether the repeat
arrives inside one batch, beside a report still buffered, or after the row was
written. A report without an id — a plugin that predates the field — is never
deduplicated.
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
    gateway_details_report_ids,
    gateway_metrics_buffer,
)

NOW = datetime(2026, 12, 1, 12, 0, 0)
REPORT_ID = "a" * 64
OTHER_REPORT_ID = "b" * 64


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
        gateway_details_report_ids,
    ):
        buffers.clear()
    yield
    for buffers in (
        gateway_metrics_buffer,
        gateway_details_buffer,
        gateway_details_report_ids,
    ):
        buffers.clear()


@pytest_asyncio.fixture
async def db(monkeypatch):
    """A session serving both the dedup lookup and the flush.

    ``lookups`` counts how often ingest opened a session to ask which ids are
    already recorded, which is what a batch without ids must not do.
    """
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

        lookups = SimpleNamespace(count=0)

        @asynccontextmanager
        async def _session():
            lookups.count += 1
            yield s

        monkeypatch.setattr("gpustack.server.metrics_collector.async_session", _session)
        yield SimpleNamespace(session=s, lookups=lookups)
    await engine.dispose()


async def _details(db):
    return (await db.session.exec(select(ModelUsageDetails))).all()


async def _rollups(db):
    return (await db.session.exec(select(ModelUsage))).all()


@pytest.mark.asyncio
async def test_a_report_repeated_inside_one_batch_is_stored_once(db):
    report = _metric(report_id=REPORT_ID)

    await accumulate_gateway_metrics([report, report, report])
    await flush_gateway_metrics()

    rows = await _details(db)
    assert len(rows) == 1
    assert rows[0].report_id == REPORT_ID
    (rollup,) = await _rollups(db)
    assert rollup.request_count == 1
    assert rollup.prompt_token_count == 10
    assert rollup.completion_token_count == 5


@pytest.mark.asyncio
async def test_a_report_repeated_beside_a_buffered_one_is_stored_once(db):
    await accumulate_gateway_metrics([_metric(report_id=REPORT_ID)])
    await accumulate_gateway_metrics([_metric(report_id=REPORT_ID)])
    await accumulate_gateway_metrics([_metric(report_id=OTHER_REPORT_ID)])
    await flush_gateway_metrics()

    assert {row.report_id for row in await _details(db)} == {
        REPORT_ID,
        OTHER_REPORT_ID,
    }
    (rollup,) = await _rollups(db)
    assert rollup.request_count == 2


@pytest.mark.asyncio
async def test_a_retry_of_a_committed_report_is_stored_once(db):
    # The retry the plugin sends after a batch it believed failed: the rows
    # are already in the database by the time it arrives.
    await accumulate_gateway_metrics([_metric(report_id=REPORT_ID)])
    await flush_gateway_metrics()
    await accumulate_gateway_metrics([_metric(report_id=REPORT_ID)])
    await flush_gateway_metrics()

    assert len(await _details(db)) == 1
    (rollup,) = await _rollups(db)
    assert rollup.request_count == 1
    assert rollup.prompt_token_count == 10


@pytest.mark.asyncio
async def test_a_retry_arriving_while_the_write_is_in_flight_is_stored_once(
    db, monkeypatch
):
    # Between the drain and the commit the row is in neither the buffer nor the
    # database, so only the ids this process is still holding can answer.
    store = mc.store_usage_metrics
    retried = asyncio.Event()
    finish_write = asyncio.Event()

    async def slow_store(rollups, details):
        await accumulate_gateway_metrics([_metric(report_id=REPORT_ID)])
        retried.set()
        await finish_write.wait()
        await store(rollups, details)

    monkeypatch.setattr(mc, "store_usage_metrics", slow_store)

    await accumulate_gateway_metrics([_metric(report_id=REPORT_ID)])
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

    await accumulate_gateway_metrics([_metric(report_id=REPORT_ID)])
    await flush_gateway_metrics()
    assert len(gateway_details_buffer) == 1

    await flush_gateway_metrics()
    assert len(await _details(db)) == 1
    (rollup,) = await _rollups(db)
    assert rollup.request_count == 1


@pytest.mark.asyncio
async def test_reports_without_a_report_id_are_never_deduplicated(db):
    await accumulate_gateway_metrics([_metric(), _metric()])
    await flush_gateway_metrics()

    rows = await _details(db)
    assert len(rows) == 2
    assert [row.report_id for row in rows] == [None, None]
    (rollup,) = await _rollups(db)
    assert rollup.request_count == 2
    # Nothing to look up, so ingest asks the database nothing.
    assert db.lookups.count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "report_id",
    [
        # Wider than the column: an insert that failed on it would take the
        # whole flush batch with it, and re-buffering would repeat that.
        "a" * 65,
        # A value like any other, and every report carrying one would collide
        # with the others in the unique index.
        "",
    ],
)
async def test_an_unusable_report_id_is_stored_as_absent(db, report_id):
    await accumulate_gateway_metrics(
        [_metric(report_id=report_id), _metric(report_id=report_id)]
    )
    await flush_gateway_metrics()

    rows = await _details(db)
    assert len(rows) == 2
    assert [row.report_id for row in rows] == [None, None]


@pytest.mark.asyncio
async def test_a_retried_array_of_reports_is_stored_once(db):
    # End to end over the endpoint the plugin posts to, with the batch the
    # plugin sends and the retry of the same batch.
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
            "report_id": REPORT_ID,
        },
        {
            "model": "qwen3-0.6b",
            "model_id": 1,
            "user_id": 7,
            "model_route_id": 1,
            "completed": True,
            "input_token": 3,
            "output_token": 4,
            "report_id": OTHER_REPORT_ID,
        },
    ]

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        for _ in range(2):
            response = await client.post("/gateway-metrics", json=batch)
            assert response.status_code == 200
            await flush_gateway_metrics()

    assert {row.report_id for row in await _details(db)} == {
        REPORT_ID,
        OTHER_REPORT_ID,
    }
    (rollup,) = await _rollups(db)
    assert rollup.request_count == 2
    assert rollup.prompt_token_count == 13
    assert rollup.completion_token_count == 9


@pytest.mark.asyncio
async def test_a_duplicate_is_dropped_before_it_reaches_the_rollup(db):
    # The rollup is aggregated while buffering, so a duplicate dropped later
    # than that would still have been counted.
    await accumulate_gateway_metrics([_metric(report_id=REPORT_ID)])
    await accumulate_gateway_metrics([_metric(report_id=REPORT_ID)])

    (buffered,) = gateway_metrics_buffer.values()
    assert buffered.request_count == 1
    assert len(gateway_details_buffer) == 1


@pytest.mark.asyncio
async def test_an_evicted_report_can_be_accepted_again(db, monkeypatch):
    # A row dropped from the buffer was never written, so its id must not keep
    # answering for it.
    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_BUFFER_MAX_SIZE", 1)
    await accumulate_gateway_metrics([_metric(report_id=REPORT_ID)])
    await accumulate_gateway_metrics([_metric(report_id=OTHER_REPORT_ID)])

    assert [metric.report_id for metric in gateway_details_buffer] == [OTHER_REPORT_ID]
    assert gateway_details_report_ids == {OTHER_REPORT_ID}
