"""The ``status_code`` on the usage-detail audit row.

Ingest normalizes any 2xx the gateway saw to ``200`` (succeeded) and keeps a
reported 4xx / 5xx as that HTTP status (failed). A reported code that is
neither 2xx nor 4xx/5xx (1xx, 3xx, or outside HTTP's range) cannot be a
success and is recorded as ``500``. Only a report carrying no code is
classified from ``completed``, which is what the migration's backfill does
for pre-existing rows, so old and new rows agree.
"""

from contextlib import asynccontextmanager
from datetime import datetime

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.schemas.api_keys import ApiKey
from gpustack.schemas.deleted_api_keys import DeletedApiKey
from gpustack.schemas.clusters import Cluster
from gpustack.schemas.model_provider import ModelProvider
from gpustack.schemas.model_routes import ModelRoute
from gpustack.schemas.model_usage import ModelUsage, OperationEnum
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
        (429, True, 429),
        (500, True, 500),
        (404, True, 404),
        (502, False, 502),
        (503, False, 503),
        (400, False, 400),
        (599, True, 599),
        (302, True, USAGE_STATUS_ERROR),
        (302, False, USAGE_STATUS_ERROR),
        (399, False, USAGE_STATUS_ERROR),
        (99, True, USAGE_STATUS_ERROR),
        (100, True, USAGE_STATUS_ERROR),
        (600, False, USAGE_STATUS_ERROR),
    ],
)
def test_status_code_keeps_a_reported_failure(reported, completed, expected):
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
            DeletedApiKey,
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
    "reported,completed,expected_status,expected_completed",
    [
        (None, True, USAGE_STATUS_OK, True),
        (None, False, USAGE_STATUS_ERROR, False),
        (200, True, USAGE_STATUS_OK, True),
        (200, False, USAGE_STATUS_OK, False),
        (204, True, USAGE_STATUS_OK, True),
        (404, True, 404, False),
        (500, True, 500, False),
        (503, False, 503, False),
        (302, True, USAGE_STATUS_ERROR, False),
    ],
)
async def test_status_code_lands_on_the_audit_row(
    session, reported, completed, expected_status, expected_completed
):
    await store_usage_metrics([], [_metric(status_code=reported, completed=completed)])

    (row,) = (await session.exec(select(ModelUsageDetails))).all()
    assert row.status_code == expected_status
    assert row.completed is expected_completed


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", list(OperationEnum))
async def test_failed_upstream_reports_are_incomplete_for_every_operation(
    session, operation
):
    # Gateway plugins classify failures differently by operation (e.g. image
    # generation reports completed=false while token operations report it as
    # true on an upstream 500). Ingest enforces one outcome for all of them.
    await store_usage_metrics(
        [],
        [
            _metric(
                status_code=500,
                completed=True,
                operation=operation,
                request_id=f"failed-{operation.value}",
            )
        ],
    )

    (row,) = (await session.exec(select(ModelUsageDetails))).all()
    assert row.operation == operation
    assert row.status_code == 500
    assert row.completed is False
    assert row.prompt_token_count == 0
    assert row.completion_token_count == 0
    assert row.media_count == 0
