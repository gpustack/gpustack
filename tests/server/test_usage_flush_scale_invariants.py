"""Deterministic scaling invariants of the gateway usage flush.

One flush writes a detail row per request and adds the batch to the daily
rollups. These tests count statements instead of measuring time, so they hold on
any machine. ``hack/perf/bench_usage_flush.py`` measures the same path against a
real database.
"""

from contextlib import asynccontextmanager
from datetime import datetime
import math
from typing import AsyncIterator, List

import pytest
import pytest_asyncio
from sqlalchemy import event, func, select
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.schemas.api_keys import ApiKey
from gpustack.schemas.clusters import Cluster
from gpustack.schemas.model_provider import ModelProvider
from gpustack.schemas.model_routes import ModelRoute
from gpustack.schemas.model_usage import ModelUsage
from gpustack.schemas.model_usage_details import ModelUsageDetails
from gpustack.schemas.models import Model
from gpustack.schemas.principals import Principal, PrincipalType
from gpustack.server import metrics_collector

NOW = datetime(2026, 9, 11, 12, 0, 0)
COMPLETED_AT_MS = 1757548800000
USER_IDS = (7, 8, 9)


@pytest_asyncio.fixture
async def engine(monkeypatch) -> AsyncIterator[AsyncEngine]:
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

    async with AsyncSession(engine) as session:
        session.add(
            Model(
                id=1,
                name="qwen3-0.6b",
                source="huggingface",
                created_at=NOW,
                updated_at=NOW,
            )
        )
        for user_id in USER_IDS:
            session.add(
                Principal(
                    id=user_id,
                    kind=PrincipalType.USER,
                    name=f"user-{user_id}",
                    source="local",
                    is_admin=False,
                    is_active=True,
                    created_at=NOW,
                    updated_at=NOW,
                )
            )
        await session.commit()

    @asynccontextmanager
    async def _session():
        async with AsyncSession(engine, expire_on_commit=False) as session:
            yield session

    monkeypatch.setattr(metrics_collector, "async_session", _session)
    monkeypatch.setattr(metrics_collector, "_reports_closed", False)
    for name in ("gateway_details_by_id", "_writing_by_id"):
        monkeypatch.setattr(metrics_collector, name, {})
    monkeypatch.setattr(metrics_collector, "gateway_details_buffer", [])
    yield engine
    await engine.dispose()


async def _flush(engine: AsyncEngine, count: int, prefix: str) -> List[str]:
    """Flush ``count`` reports of the same users and return the statements run."""
    await metrics_collector.accumulate_gateway_metrics(
        [
            metrics_collector.ModelUsageMetrics(
                model="qwen3-0.6b",
                model_id=1,
                user_id=USER_IDS[i % len(USER_IDS)],
                input_token=10,
                output_token=20,
                completed=True,
                completed_at=COMPLETED_AT_MS,
                request_id=f"{prefix}-{i}",
            )
            for i in range(count)
        ]
    )
    statements: List[str] = []

    def _record(conn, cursor, statement, parameters, context, executemany):
        statements.append(" ".join(statement.split()))

    event.listen(engine.sync_engine, "before_cursor_execute", _record)
    try:
        await metrics_collector.flush_gateway_metrics()
    finally:
        event.remove(engine.sync_engine, "before_cursor_execute", _record)
    return statements


def _detail_inserts(statements: List[str]) -> List[str]:
    return [s for s in statements if s.startswith("INSERT INTO model_usage_details ")]


@pytest.mark.asyncio
async def test_only_detail_inserts_grow_with_the_requests_of_a_flush(engine):
    # The rollup rows exist after the first flush, so the two that are compared
    # take the same path.
    await _flush(engine, len(USER_IDS), "warmup")
    small = await _flush(engine, 30, "small")
    large = await _flush(engine, 300, "large")

    # Detail rows are inserted in batches, which have a test of their own.
    assert len(large) - len(_detail_inserts(large)) == len(small) - len(
        _detail_inserts(small)
    )


@pytest.mark.asyncio
async def test_detail_rows_are_inserted_in_bounded_batches(engine):
    batch_size = metrics_collector._DETAIL_INSERT_BATCH_SIZE
    count = 2 * batch_size + 1

    statements = await _flush(engine, count, "batches")

    assert len(_detail_inserts(statements)) == math.ceil(count / batch_size)


@pytest.mark.asyncio
async def test_rollups_and_details_account_for_every_request(engine):
    await _flush(engine, 30, "first")
    await _flush(engine, 60, "second")

    async with engine.connect() as conn:
        details = (
            await conn.execute(
                select(
                    func.count(),
                    func.sum(ModelUsageDetails.prompt_token_count),
                    func.sum(ModelUsageDetails.completion_token_count),
                )
            )
        ).one()
        rollups = (
            await conn.execute(
                select(
                    func.sum(ModelUsage.request_count),
                    func.sum(ModelUsage.prompt_token_count),
                    func.sum(ModelUsage.completion_token_count),
                )
            )
        ).one()
        rollup_rows = (
            await conn.execute(select(func.count()).select_from(ModelUsage))
        ).scalar_one()

    assert tuple(details) == tuple(rollups) == (90, 900, 1800)
    assert rollup_rows == len(USER_IDS)
