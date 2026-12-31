"""Several Servers flush their own gateway buffers into the same daily
``ModelUsage`` rows. Each adds to what it reads, so the read must lock the row,
and the rows of one flush must be locked in an order every Server shares."""

from contextlib import asynccontextmanager
from datetime import date, datetime, timezone

import pytest
import pytest_asyncio
from sqlalchemy import event
from sqlalchemy.dialects import postgresql
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.schemas.api_keys import ApiKey
from gpustack.schemas.clusters import Cluster
from gpustack.schemas.model_provider import ModelProvider
from gpustack.schemas.model_routes import ModelRoute
from gpustack.schemas.model_usage import (
    USAGE_QUANTITY_MAX,
    ModelUsage,
    OperationEnum,
)
from gpustack.schemas.model_usage_details import ModelUsageDetails
from gpustack.schemas.models import Model
from gpustack.schemas.principals import Principal, PrincipalType
from gpustack.server import metrics_collector
from gpustack.server.metrics_collector import (
    ModelUsageMetrics,
    _add_to_daily_rows,
    store_usage_metrics,
)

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


def _usage(**overrides) -> ModelUsage:
    values = {
        "model_id": 1,
        "model_name": "qwen3-0.6b",
        "user_id": 7,
        "access_key": "abc",
        "consumer_principal_id": 7,
        "model_route_id": 21,
        "model_route_name": "route",
        "cluster_id": 3,
        "operation": OperationEnum.CHAT_COMPLETION,
        "date": date(2026, 9, 11),
        "prompt_token_count": 10,
        "completion_token_count": 5,
        "request_count": 1,
    }
    return ModelUsage(**{**values, **overrides})


async def _add(session, *usages):
    await _add_to_daily_rows(session, list(usages))
    await session.commit()


async def _rows(session):
    statement = select(ModelUsage).order_by(ModelUsage.id)
    result = await session.exec(statement.execution_options(populate_existing=True))
    return result.all()


@asynccontextmanager
async def _recorded_statements(session):
    """Record the statements as PostgreSQL would run them. SQLite has no row
    locks and leaves them out."""
    statements = []

    def record(conn, clauseelement, multiparams, params, execution_options):
        compiled = clauseelement.compile(dialect=postgresql.dialect())
        statements.append(" ".join(str(compiled).split()))

    engine = session.get_bind()
    event.listen(engine, "before_execute", record)
    try:
        yield statements
    finally:
        event.remove(engine, "before_execute", record)


@pytest.mark.asyncio
async def test_usage_is_added_to_the_stored_row(session):
    await _add(session, _usage(media_count=4, media_pixels=400))
    await _add(session, _usage(media_count=1, media_pixels=50))

    (row,) = await _rows(session)
    assert (row.prompt_token_count, row.completion_token_count) == (20, 10)
    assert (row.media_count, row.media_pixels) == (5, 450)
    assert row.request_count == 2


@pytest.mark.asyncio
async def test_usage_of_one_row_is_merged_before_it_is_written(session):
    await _add(session, _usage(), _usage(), _usage(user_id=9))

    rows = await _rows(session)
    assert [(row.user_id, row.request_count) for row in rows] == [(7, 2), (9, 1)]


@pytest.mark.asyncio
async def test_media_units_stay_within_the_column(session):
    await _add(session, _usage(media_count=USAGE_QUANTITY_MAX - 1))
    await _add(session, _usage(media_count=5))

    (row,) = await _rows(session)
    assert row.media_count == USAGE_QUANTITY_MAX


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "field, other",
    [
        ("model_id", None),
        ("user_id", 9),
        ("user_id", None),
        ("provider_id", 4),
        ("provider_name", "other"),
        ("provider_type", "openai"),
        ("model_name", "qwen3-0.6b:adapter"),
        ("model_route_id", None),
        ("access_key", None),
        ("api_key_id", 5),
        ("operation", None),
        ("consumer_principal_id", None),
        ("cluster_id", 4),
        ("date", date(2026, 9, 12)),
    ],
)
async def test_each_key_column_separates_the_rows(session, field, other):
    # Twice, so the second pass has to find both rows again.
    for _ in range(2):
        await _add(session, _usage(), _usage(**{field: other}))

    rows = await _rows(session)
    assert [row.request_count for row in rows] == [2, 2]
    assert {getattr(row, field) for row in rows} == {getattr(_usage(), field), other}


@pytest.mark.asyncio
@pytest.mark.parametrize("reported, stored", [("renamed", "renamed"), (None, "route")])
async def test_the_route_name_follows_the_last_known_one(session, reported, stored):
    await _add(session, _usage())
    await _add(session, _usage(model_route_name=reported))

    (row,) = await _rows(session)
    assert row.model_route_name == stored
    assert row.request_count == 2


@pytest.mark.asyncio
async def test_usage_goes_to_the_first_of_two_rows_with_the_same_key(session):
    session.add_all([_usage(), _usage()])
    await session.commit()

    await _add(session, _usage())

    assert [row.request_count for row in await _rows(session)] == [2, 1]


@pytest.mark.asyncio
async def test_a_row_deleted_before_it_is_locked_is_inserted_again(
    session, monkeypatch
):
    async def deleted(session, usages):
        return {metrics_collector._usage_row_key(usages[0]): 12345}

    monkeypatch.setattr(metrics_collector, "_find_daily_row_ids", deleted)
    await _add(session, _usage())

    (row,) = await _rows(session)
    assert row.request_count == 1


@pytest.mark.asyncio
async def test_rows_are_locked_in_primary_key_order_before_they_are_changed(session):
    usages = [_usage(user_id=user_id) for user_id in (9, 7)]
    await _add(session, usages[0])
    await _add(session, usages[1])

    async with _recorded_statements(session) as statements:
        await _add(session, *(_usage(user_id=user_id) for user_id in (7, 9)))

    lock = next(i for i, s in enumerate(statements) if s.endswith("FOR UPDATE"))
    write = next(i for i, s in enumerate(statements) if s.startswith("UPDATE"))
    assert "ORDER BY model_usages.id FOR UPDATE" in statements[lock]
    assert lock < write


@pytest.mark.asyncio
async def test_statements_do_not_grow_with_the_rows_of_a_batch(session):
    counts = []
    for size in (5, 50):
        usages = [_usage(user_id=100 * size + i) for i in range(size)]
        for _ in ("insert", "update"):
            async with _recorded_statements(session) as statements:
                await _add(session, *(u.model_copy() for u in usages))
            counts.append(len(statements))

    assert counts[:2] == counts[2:]


@pytest.mark.asyncio
async def test_a_flush_of_several_batches_updates_every_row(session, monkeypatch):
    monkeypatch.setattr(metrics_collector, "_USAGE_ROW_BATCH_SIZE", 3)
    for _ in range(2):
        await _add(session, *(_usage(user_id=user_id) for user_id in range(1, 11)))

    rows = await _rows(session)
    assert len(rows) == 10
    assert {row.request_count for row in rows} == {2}


@pytest.mark.asyncio
async def test_a_flush_resolves_the_timezone_once_per_step(session, monkeypatch):
    calls = []

    def resolve():
        calls.append(1)
        return timezone.utc

    monkeypatch.setattr(metrics_collector, "resolve_rollup_tz", resolve)
    details = [_metric(7) for _ in range(20)]
    rollups = metrics_collector._rollups_from_details(details)
    await store_usage_metrics(rollups, details)

    assert len(calls) == 2
