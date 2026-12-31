"""Several Servers flush their own gateway buffers into the same daily
``ModelUsage`` rows. Each adds to what it reads, so the read must lock the row,
and the rows of one flush must be locked in an order every Server shares."""

from contextlib import asynccontextmanager
from datetime import datetime

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.schemas.api_keys import ApiKey
from gpustack.schemas.clusters import Cluster
from gpustack.schemas.model_provider import ModelProvider
from gpustack.schemas.model_routes import ModelRoute
from gpustack.schemas.model_usage import ModelUsage
from gpustack.schemas.model_usage_details import ModelUsageDetails
from gpustack.schemas.models import Model
from gpustack.schemas.principals import Principal, PrincipalType
from gpustack.server.metrics_collector import ModelUsageMetrics, store_usage_metrics

NOW = datetime(2026, 9, 11, 12, 0, 0)
COMPLETED_AT_MS = 1757548800000


@pytest_asyncio.fixture
async def session(monkeypatch):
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
        for id, name in ((7, "alice"), (9, "bob")):
            s.add(
                Principal(
                    id=id,
                    kind=PrincipalType.USER,
                    name=name,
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
        yield s
    await engine.dispose()


def _metric(user_id):
    return ModelUsageMetrics(
        model="qwen3-0.6b",
        model_id=1,
        user_id=user_id,
        input_token=10,
        output_token=20,
        completed=True,
        completed_at=COMPLETED_AT_MS,
    )


@pytest.fixture
def lookups(monkeypatch):
    seen = []
    original = ModelUsage.one_by_fields.__func__

    async def spy(cls, session, fields, options=None, **kwargs):
        seen.append((fields["user_id"], kwargs.get("for_update", False)))
        return await original(cls, session, fields, options, **kwargs)

    monkeypatch.setattr(ModelUsage, "one_by_fields", classmethod(spy))
    return seen


@pytest.mark.asyncio
@pytest.mark.parametrize("users", [(7, 9), (9, 7)])
async def test_a_flush_locks_the_daily_rows_it_adds_to_in_one_order(
    session, lookups, users
):
    await store_usage_metrics([_metric(user) for user in users], [])
    assert lookups == [(7, True), (9, True)]
