"""Tags on the usage-detail audit row — the configured ``attributionHeaders``.

Tags are caller-controlled text, so ingest bounds them (one oversized value
is dropped like an oversized id; a row keeps at most N). The list filter
compares one JSON key as text through SQLAlchemy's JSON type, which has to
render on both supported dialect families.
"""

from contextlib import asynccontextmanager
from datetime import datetime
from unittest.mock import patch

import pytest
import pytest_asyncio
from sqlalchemy.dialects import mysql, postgresql
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.schemas.api_keys import ApiKey
from gpustack.schemas.clusters import Cluster
from gpustack.schemas.model_provider import ModelProvider
from gpustack.schemas.model_routes import ModelRoute
from gpustack.schemas.model_usage import ModelUsage, OperationEnum
from gpustack.schemas.model_usage_details import ModelUsageDetails
from gpustack.schemas.models import Model
from gpustack.schemas.principals import Principal, PrincipalType
from gpustack.server import metrics_collector as collector
from gpustack.server.metrics_collector import (
    _MAX_TAG_VALUE_CHARS,
    _MAX_TAGS_PER_ROW,
    ModelUsageMetrics,
    _bounded_tags,
    store_usage_metrics,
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


def test_no_tags_is_absent_rather_than_an_empty_object():
    assert _bounded_tags(None) is None
    assert _bounded_tags({}) is None


def test_an_oversized_value_is_dropped_not_truncated():
    tags = {"user-agent": "x" * (_MAX_TAG_VALUE_CHARS + 1), "app_id": "web"}

    assert _bounded_tags(tags) == {"app_id": "web"}


def test_a_row_keeps_at_most_the_cap():
    tags = {f"k{i}": str(i) for i in range(_MAX_TAGS_PER_ROW + 5)}

    bounded = _bounded_tags(tags)

    assert len(bounded) == _MAX_TAGS_PER_ROW
    # The first N in iteration order, so which tags survive is stable.
    assert bounded == {f"k{i}": str(i) for i in range(_MAX_TAGS_PER_ROW)}


def test_a_mojibake_value_is_dropped_not_stored():
    # U+FFFD is introduced when the gateway plugin JSON-encodes header
    # bytes that are not valid UTF-8 (or sent literally in valid UTF-8);
    # the original characters are gone by ingest, so as a defensive
    # guard the tag is dropped rather than stored corrupted. A
    # correctly decoded non-ASCII value is kept verbatim.
    tags = {
        "user-agent": "audit-ua/caf\ufffd-\ufffd-\ufffdmlaut",
        "app_id": "café-ñ-ümlaut",
    }

    assert _bounded_tags(tags) == {"app_id": "café-ñ-ümlaut"}


def test_values_are_stored_as_text():
    assert _bounded_tags({"n": 1, "k": None}) == {"n": "1"}


@pytest.mark.parametrize(
    "dialect,needle",
    [
        (postgresql.dialect(), "tags ->> 'user-agent'"),
        (
            mysql.dialect(),
            "JSON_UNQUOTE(JSON_EXTRACT(model_usage_details.tags, '$.\"user-agent\"'))",
        ),
    ],
)
def test_tag_filter_renders_on_both_dialect_families(dialect, needle):
    condition = ModelUsageDetails.tags["user-agent"].as_string() == "curl/8.4.0"

    sql = str(
        condition.compile(dialect=dialect, compile_kwargs={"literal_binds": True})
    )

    assert needle in sql
    assert "'curl/8.4.0'" in sql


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
async def test_tags_land_on_the_audit_row(session):
    await store_usage_metrics(
        [],
        [
            _metric(attributes={"user-agent": "curl/8.4.0", "app_id": "web"}),
            _metric(),
        ],
    )

    rows = (await session.exec(select(ModelUsageDetails))).all()
    assert [row.tags for row in rows if row.tags] == [
        {"user-agent": "curl/8.4.0", "app_id": "web"}
    ]
    # A report without tags stores NULL rather than an empty document.
    assert sum(row.tags is None for row in rows) == 1


@pytest.mark.asyncio
async def test_tags_are_bounded_before_any_buffer_holds_the_row():
    # The details buffer's cap counts rows, not what one row carries, and a
    # failed flush re-queues what is in it: a value over the cap must not
    # reach a buffer at all. The rollup records no tags, so it carries none.
    oversized = "x" * (_MAX_TAG_VALUE_CHARS + 1)
    with patch.object(collector, "gateway_details_buffer", []):
        await collector.accumulate_gateway_metrics(
            [_metric(attributes={"user-agent": oversized, "app_id": "web"})]
        )

        (detail,) = collector.gateway_details_buffer
        assert detail.attributes == {"app_id": "web"}
        (rollup,) = collector._rollups_from_details(
            list(collector.gateway_details_buffer)
        )
        assert rollup.attributes is None


# The hot table's ``operation`` is a string column and the archive's is the
# native enum (they were created by different revisions), so the filter is
# written as a text comparison that renders for both without a dialect branch.
@pytest.mark.parametrize(
    "dialect,needle",
    [
        (postgresql.dialect(), "CAST(model_usage_details.operation AS VARCHAR)"),
        (mysql.dialect(), "CAST(model_usage_details.operation AS CHAR)"),
    ],
)
def test_operation_filter_compares_as_text(dialect, needle):
    from gpustack.routes.usage_details import _filter_conditions
    from gpustack.schemas.usage_details import UsageDetailsFilters

    params = UsageDetailsFilters(
        start_date="2026-12-07",
        end_date="2026-12-07",
        operation=OperationEnum.EMBEDDING,
    )

    (condition,) = _filter_conditions(params, ModelUsageDetails)[2:]

    sql = str(
        condition.compile(dialect=dialect, compile_kwargs={"literal_binds": True})
    )
    assert needle in sql
    assert "EMBEDDING" in sql


@pytest.mark.parametrize(
    "glob,like",
    [
        ("curl/*", "curl/%"),
        ("python-requests/2.?", "python-requests/2._"),
        # LIKE's own wildcards and the escape char are literal in a glob.
        ("100%_off", "100\\%\\_off"),
        ("a\\\\b", "a\\\\\\\\b"),
        ("curl/8.4.0", "curl/8.4.0"),
    ],
)
def test_glob_to_like(glob, like):
    from gpustack.routes.usage_details import glob_to_like

    assert glob_to_like(glob) == like


def test_tag_filter_with_a_glob_renders_as_like():
    from gpustack.routes.usage_details import _filter_conditions
    from gpustack.schemas.usage_details import UsageDetailsFilters

    params = UsageDetailsFilters(
        start_date="2026-12-07",
        end_date="2026-12-07",
        tag_key="user-agent",
        tag_value="python-requests/*",
    )

    (condition,) = _filter_conditions(params, ModelUsageDetails)[2:]

    sql = str(condition.compile(dialect=postgresql.dialect()))
    assert "LIKE" in sql
    assert "ESCAPE" in sql
