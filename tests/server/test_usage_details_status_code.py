"""The two-valued ``status_code`` on the usage-detail audit row.

Ingest classifies every report as ``200`` (succeeded) or ``500`` (did not).
A report that carries a code is believed unless it is outside the pair; one
that carries none is classified from ``completed``, which is what the
migration's backfill does for pre-existing rows — so old and new rows agree.
"""

from contextlib import asynccontextmanager
from datetime import datetime

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.schemas.api_keys import ApiKey
from gpustack.schemas.clusters import Cluster
from gpustack.schemas.model_provider import ModelProvider
from gpustack.schemas.model_routes import ModelRoute
from gpustack.schemas.model_usage import ModelUsage
from gpustack.schemas.model_usage_details import (
    USAGE_STATUS_ERROR,
    USAGE_STATUS_OK,
    ModelUsageDetails,
)
from gpustack.schemas.models import Model
from gpustack.schemas.principals import Principal, PrincipalType
from gpustack.server.metrics_collector import (
    ModelUsageMetrics,
    _resolve_status_code,
    store_usage_metrics,
)

NOW = datetime(2026, 12, 1, 12, 0, 0)


def _metric(**overrides):
    fields = {"model": "qwen3-0.6b", "model_id": 1, "user_id": 7, "completed": True}
    fields.update(overrides)
    return ModelUsageMetrics(**fields)


@pytest.mark.parametrize(
    "reported,completed,expected",
    [
        (None, True, USAGE_STATUS_OK),
        (None, False, USAGE_STATUS_ERROR),
        (200, False, USAGE_STATUS_OK),
        (204, False, USAGE_STATUS_OK),
        (429, True, USAGE_STATUS_ERROR),
        (500, True, USAGE_STATUS_ERROR),
        (404, True, USAGE_STATUS_ERROR),
        (502, False, USAGE_STATUS_ERROR),
    ],
)
def test_status_code_is_two_valued(reported, completed, expected):
    assert _resolve_status_code(_metric(status_code=reported, completed=completed)) == (
        expected
    )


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
        yield s
    await engine.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reported,completed,expected",
    [
        (None, True, USAGE_STATUS_OK),
        (None, False, USAGE_STATUS_ERROR),
        (200, False, USAGE_STATUS_OK),
        (404, True, USAGE_STATUS_ERROR),
    ],
)
async def test_status_code_lands_on_the_audit_row(
    session, reported, completed, expected
):
    await store_usage_metrics([], [_metric(status_code=reported, completed=completed)])

    (row,) = (await session.exec(select(ModelUsageDetails))).all()
    assert row.status_code == expected
    assert row.completed is completed
