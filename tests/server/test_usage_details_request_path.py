"""``model_usage_details.request_path`` — the endpoint a request was sent to.

The path is the fact and ``operation`` its classification: a report that
carries a path but no operation gets one derived on ingest, and a path the
enum does not know still lands on the row with no operation, so a new endpoint
is recorded the day it ships rather than after the enum is extended.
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
from gpustack.schemas.model_usage_details import ModelUsageDetails
from gpustack.schemas.models import Model
from gpustack.schemas.principals import Principal, PrincipalType
from gpustack.server.metrics_collector import (
    ModelUsageMetrics,
    accumulate_gateway_metrics,
    gateway_details_buffer,
    gateway_details_by_id,
    flush_gateway_metrics,
)

NOW = datetime(2026, 12, 1, 12, 0, 0)


def _metric(**overrides):
    fields = {
        "model": "qwen3-0.6b",
        "model_id": 1,
        "user_id": 7,
        "model_route_id": 1,
        "completed": True,
    }
    fields.update(overrides)
    return ModelUsageMetrics(**fields)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path,expected",
    [
        ("/v1/completions", OperationEnum.COMPLETION),
        ("/v1/messages", None),
    ],
)
async def test_accumulate_derives_the_operation_from_the_path(path, expected):
    # A report from a proxy that states the path but not the operation. The
    # buffers keep copies, so the classification is read off what they hold;
    # the caller's instance stays as it was reported.
    gateway_details_buffer.clear()
    gateway_details_by_id.clear()
    metric = _metric(request_path=path)

    await accumulate_gateway_metrics([metric])

    assert [m.operation for m in gateway_details_buffer] == [expected]
    assert metric.operation is None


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
    "path,expected_operation",
    [
        ("/v1/chat/completions", OperationEnum.CHAT_COMPLETION),
        # An endpoint the enum does not know yet: the row still carries it.
        ("/v1/messages", None),
    ],
)
async def test_request_path_lands_on_the_audit_row(session, path, expected_operation):
    # Through the path a report really takes: it is classified when it is
    # buffered, and what the buffers hold is what the flush writes.
    gateway_details_buffer.clear()
    gateway_details_by_id.clear()
    await accumulate_gateway_metrics([_metric(request_path=path)])
    await flush_gateway_metrics()

    (row,) = (await session.exec(select(ModelUsageDetails))).all()
    assert row.request_path == path
    assert row.operation is expected_operation
    # The rollup the report was buffered into is classified the same way.
    (rollup,) = (await session.exec(select(ModelUsage))).all()
    assert rollup.operation is expected_operation


@pytest.mark.asyncio
async def test_an_oversized_path_is_stored_as_absent(session):
    gateway_details_buffer.clear()
    gateway_details_by_id.clear()
    await accumulate_gateway_metrics([_metric(request_path="/" + "a" * 300)])
    await flush_gateway_metrics()

    (row,) = (await session.exec(select(ModelUsageDetails))).all()
    assert row.request_path is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method,expected",
    [
        ("post", "POST"),
        ("patch", "PATCH"),
        # Longer than the column: dropped, since a flush that fails on one row
        # re-buffers the whole batch and would stop usage persisting.
        ("X" * 17, None),
        (None, None),
    ],
)
async def test_a_method_is_stored_upper_cased_and_one_too_long_is_dropped(
    session, method, expected
):
    gateway_details_buffer.clear()
    gateway_details_by_id.clear()
    await accumulate_gateway_metrics([_metric(request_method=method)])
    await flush_gateway_metrics()

    (row,) = (await session.exec(select(ModelUsageDetails))).all()
    assert row.request_method == expected
