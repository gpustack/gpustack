"""Per-request locating data on the audit row: ``ttft_ms``, ``request_id``
and ``upstream_response_id``.

Run against a real database rather than a stubbed session, because what is
being checked is that reported values survive the whole ingest path onto the
row -- a mocked ``session.add`` would accept them whether or not the column
exists. They are deliberately *not* on ``ModelUsage``: that row aggregates a
day's requests, where an id or a single TTFT would mean nothing.
"""

import logging
from contextlib import asynccontextmanager
from datetime import datetime
from unittest.mock import AsyncMock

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
from gpustack.schemas.model_usage_details import ModelUsageDetails
from gpustack.schemas.models import Model
from gpustack.schemas.principals import Principal, PrincipalType
from gpustack.server.metrics_collector import (
    ModelUsageMetrics,
    _make_buffer_key,
    store_usage_metrics,
)

NOW = datetime(2026, 9, 11, 12, 0, 0)
# 1757548800000 ms = 2026-09-11 UTC.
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
        async def _session(bind=None):
            yield s

        monkeypatch.setattr("gpustack.server.metrics_collector.async_session", _session)
        yield s
    await engine.dispose()


def _metric(**overrides):
    fields = {
        "model": "qwen3-0.6b",
        "model_id": 1,
        "user_id": 7,
        "input_token": 10,
        "output_token": 20,
        "completed": True,
        "completed_at": COMPLETED_AT_MS,
    }
    fields.update(overrides)
    return ModelUsageMetrics(**fields)


async def _details(session):
    return (await session.exec(select(ModelUsageDetails))).all()


@pytest.mark.asyncio
async def test_reported_ids_and_ttft_land_on_the_audit_row(session):
    metric = _metric(
        ttft_ms=123,
        request_id="3f9c1b2e-77a4-4f21-9a0e-1c5d8e2b4a67",
        upstream_response_id="chatcmpl-Bx1kQZ2v",
    )

    await store_usage_metrics([], [metric])

    (row,) = await _details(session)
    assert row.ttft_ms == 123
    assert row.request_id == "3f9c1b2e-77a4-4f21-9a0e-1c5d8e2b4a67"
    assert row.upstream_response_id == "chatcmpl-Bx1kQZ2v"


@pytest.mark.asyncio
async def test_dashboard_snapshots_and_batch_request_count_survive_ingest(session):
    metric = _metric(cluster_id=17, request_count=3)
    await store_usage_metrics([metric], [metric])
    (detail,) = await _details(session)
    (rollup,) = (await session.exec(select(ModelUsage))).all()
    assert detail.cluster_id == rollup.cluster_id == 17
    assert detail.request_count == rollup.request_count == 3
    assert detail.consumer_name == rollup.consumer_name == 'alice'
    assert detail.consumer_principal_kind == rollup.consumer_principal_kind == 'user'


@pytest.mark.asyncio
async def test_a_report_carrying_none_of_them_stores_nulls(session):
    """Each is absent in ordinary traffic -- ``ttft_ms`` on every
    non-streaming request, ``upstream_response_id`` whenever the upstream
    mints none -- so absence has to be storable, not a defaulted value that
    reads as reported."""
    await store_usage_metrics([], [_metric()])

    (row,) = await _details(session)
    assert row.ttft_ms is None
    assert row.request_id is None
    assert row.upstream_response_id is None


@pytest.mark.asyncio
async def test_an_oversized_reported_id_is_stored_as_absent(session, caplog):
    """``upstream_response_id`` is copied verbatim out of a third-party
    response body, so nothing bounds it on the way here. The columns are
    VARCHAR(255) on MySQL and OceanBase, which reject an over-long value rather
    than truncating -- and a rejected insert is not one lost row, because
    ``flush_gateway_metrics`` re-buffers the batch, so one such value would
    fail every later flush and stop usage persisting for good."""
    with caplog.at_level(logging.WARNING):
        await store_usage_metrics(
            [],
            [
                _metric(
                    request_id="r" * 300,
                    upstream_response_id="chatcmpl-" + "x" * 300,
                )
            ],
        )

    (row,) = await _details(session)
    assert row.request_id is None
    assert row.upstream_response_id is None
    # The row itself still lands: dropping the id costs the id, not the audit
    # record or every report queued behind it.
    assert row.prompt_token_count == 10
    assert "over the 255 the column holds" in caplog.text


@pytest.mark.asyncio
async def test_an_id_exactly_at_the_limit_is_kept(session):
    """The bound is the column width, not a margin below it."""
    await store_usage_metrics([], [_metric(upstream_response_id="x" * 255)])

    (row,) = await _details(session)
    assert row.upstream_response_id == "x" * 255


@pytest.mark.parametrize("reported", [2**31, 2**63, -1])
@pytest.mark.asyncio
async def test_an_out_of_range_ttft_is_stored_as_absent(session, caplog, reported):
    """``ttft_ms`` is a 32-bit ``Integer`` on every supported database, and the
    rollup and audit rows share one commit -- so a value no column can hold
    costs the whole flush window's usage, not one field, and keeps costing it
    while the batch is re-buffered. A duration below zero is a clock that moved
    backwards, which ``None`` describes and a negative number does not."""
    with caplog.at_level(logging.WARNING):
        await store_usage_metrics([], [_metric(ttft_ms=reported)])

    (row,) = await _details(session)
    assert row.ttft_ms is None
    # The rest of the row lands: the bound costs the TTFT, not the audit
    # record or every report queued behind it.
    assert row.prompt_token_count == 10
    assert "outside the [0, 2147483648) the column holds" in caplog.text


@pytest.mark.asyncio
async def test_a_ttft_at_the_bounds_is_kept(session):
    """The bounds are the column's range, not a margin inside it."""
    await store_usage_metrics(
        [], [_metric(ttft_ms=0), _metric(ttft_ms=2**31 - 1, request_id="second")]
    )

    assert {row.ttft_ms for row in await _details(session)} == {0, 2**31 - 1}


@pytest.mark.asyncio
async def test_two_reports_may_share_one_request_id(session):
    """A fallback pass is an internal redirect of one downstream request and
    reports twice, so the column is indexed and never constrained unique. A
    UNIQUE here would drop the second row -- or fail the whole flush."""
    shared = "3f9c1b2e-77a4-4f21-9a0e-1c5d8e2b4a67"

    await store_usage_metrics(
        [],
        [
            _metric(request_id=shared, upstream_response_id="chatcmpl-first"),
            _metric(request_id=shared, upstream_response_id="chatcmpl-second"),
        ],
    )

    rows = await _details(session)
    assert [row.request_id for row in rows] == [shared, shared]
    assert {row.upstream_response_id for row in rows} == {
        "chatcmpl-first",
        "chatcmpl-second",
    }
    assert not any(
        index.unique
        for index in ModelUsageDetails.__table__.indexes
        if "request_id" in index.columns
    )


@pytest.mark.asyncio
async def test_the_daily_rollup_does_not_carry_them(session):
    """``ModelUsage`` aggregates many requests into one row, so a per-request
    id on it could only name an arbitrary one of them."""
    await store_usage_metrics([_metric(request_id="req-1", ttft_ms=5)], [])

    # The report was accepted -- so the absence below is the schema's doing,
    # not a metric that was dropped before it got there.
    assert len((await session.exec(select(ModelUsage))).all()) == 1
    rollup_columns = {c.name for c in ModelUsage.__table__.columns}
    assert not rollup_columns & {"ttft_ms", "request_id", "upstream_response_id"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("batch_size", "expected_insert_stmts"),
    [
        (10, 1),
        (2, 2),
    ],
)
async def test_bulk_insert_persists_chunked_rows_with_mixed_optional_fields(
    session, monkeypatch, batch_size, expected_insert_stmts
):
    """Core table bulk inserts must emit one batched INSERT per chunk even
    when rows carry staggered NULLs across optional fields."""
    from sqlalchemy import event
    from gpustack.schemas.model_usage import OperationEnum
    import gpustack.server.metrics_collector as mc

    monkeypatch.setattr(mc, "_DETAIL_INSERT_BATCH_SIZE", batch_size)
    metrics = [
        _metric(
            request_id="req-1",
            user_id=7,
            operation=OperationEnum.CHAT_COMPLETION,
            ttft_ms=42,
        ),
        _metric(request_id="req-2", user_id=None, operation=None, ttft_ms=None),
        _metric(
            request_id="req-3",
            user_id=7,
            input_token=100,
            output_token=50,
            operation=OperationEnum.EMBEDDING,
            upstream_response_id="embd-1",
        ),
        _metric(
            request_id="req-4",
            user_id=None,
            ttft_ms=9,
            upstream_response_id=None,
        ),
    ]

    detail_inserts = []
    sync_engine = session.get_bind()

    def _on_execute(conn, cursor, statement, parameters, context, executemany):
        if statement.lstrip().upper().startswith("INSERT INTO MODEL_USAGE_DETAILS"):
            detail_inserts.append((statement, executemany))

    event.listen(sync_engine, "before_cursor_execute", _on_execute)
    try:
        await store_usage_metrics([], metrics)
    finally:
        event.remove(sync_engine, "before_cursor_execute", _on_execute)

    assert len(detail_inserts) == expected_insert_stmts
    assert all(executemany for _, executemany in detail_inserts)

    rows = sorted(await _details(session), key=lambda r: r.request_id)
    assert [r.request_id for r in rows] == ["req-1", "req-2", "req-3", "req-4"]
    assert rows[0].consumer_principal_id == 7
    assert rows[0].operation == OperationEnum.CHAT_COMPLETION
    assert rows[0].ttft_ms == 42
    assert rows[1].consumer_principal_id is None
    assert rows[1].operation is None
    assert rows[1].ttft_ms is None
    assert (rows[2].prompt_token_count, rows[2].completion_token_count) == (100, 50)
    assert rows[2].operation == OperationEnum.EMBEDDING
    assert rows[2].upstream_response_id == "embd-1"
    assert rows[3].consumer_principal_id is None
    assert rows[3].ttft_ms == 9


@pytest.mark.asyncio
async def test_bulk_insert_covers_all_detail_columns_and_snapshot_keys(
    session, monkeypatch
):
    """Every non-PK column on ``ModelUsageDetails`` must be populated in the
    Core bulk insert payload, and ``_build_metric_snapshot`` must never emit
    keys outside the table schema."""
    from gpustack.schemas.model_usage import OperationEnum
    import gpustack.server.metrics_collector as mc

    table_columns = {c.name for c in ModelUsageDetails.__table__.columns}
    captured_snapshots = []
    real_build_snapshot = mc._build_metric_snapshot

    def _spy_snapshot(*args, **kwargs):
        snap = real_build_snapshot(*args, **kwargs)
        captured_snapshots.append(snap)
        return snap

    captured_params = []
    real_exec = session.exec

    async def _spy_exec(statement, *args, params=None, **kwargs):
        if getattr(statement, "table", None) is ModelUsageDetails.__table__:
            captured_params.extend(params or [])
        return await real_exec(statement, *args, params=params, **kwargs)

    monkeypatch.setattr(mc, "_build_metric_snapshot", _spy_snapshot)
    monkeypatch.setattr(session, "exec", _spy_exec)

    metric = _metric(
        cluster_id=17,
        request_count=2,
        image_count=3,
        image_pixel_count=3 * 512 * 512,
        completed=True,
        status_code=200,
        operation=OperationEnum.IMAGE_GENERATION,
        request_id="req-full",
        upstream_response_id="img-123",
        request_path="/v1/images/generations",
        request_method="post",
        attributes={"app": "studio", "env": "prod"},
    )
    await store_usage_metrics([], [metric])

    assert captured_snapshots
    for snap in captured_snapshots:
        assert set(snap) <= table_columns

    assert len(captured_params) == 1
    assert set(captured_params[0]) == table_columns - {"id"}

    (row,) = await _details(session)
    assert row.cluster_id == 17
    assert row.consumer_name == "alice"
    assert row.consumer_principal_kind == "user"
    assert row.request_count == 2
    assert row.image_count == 3
    assert row.image_pixel_count == 3 * 512 * 512
    assert row.status_code == 200
    assert row.request_path == "/v1/images/generations"
    assert row.request_method == "POST"
    assert row.tags == {"app": "studio", "env": "prod"}


@pytest.mark.asyncio
async def test_rollup_write_lock_is_taken_only_when_rollups_are_written(
    session, monkeypatch
):
    """Details are append-only, so a details-only flush needs no cross-process
    lock; both lock paths run for exactly the transactions that upsert rollups."""
    import gpustack.server.metrics_collector as mc

    mysql_acquire = AsyncMock(return_value=None)
    session_acquire = AsyncMock()
    monkeypatch.setattr(mc, "acquire_mysql_rollup_lock", mysql_acquire)
    monkeypatch.setattr(mc, "acquire_session_rollup_lock", session_acquire)
    monkeypatch.setattr(mc, "release_rollup_lock", AsyncMock())

    await store_usage_metrics([], [_metric(request_id="req-detail-only")])
    mysql_acquire.assert_awaited_once_with(False)
    session_acquire.assert_not_awaited()

    await store_usage_metrics([_metric(request_id="req-rollup")], [])
    mysql_acquire.assert_awaited_with(True)
    session_acquire.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_report_that_is_not_stored_is_logged_at_info(session, caplog):
    """A report that fails validation leaves no row behind, and the line keyed
    on its request id is the only trace of it -- so it cannot wait for DEBUG,
    which is off in a running deployment."""
    with caplog.at_level(logging.INFO, logger="gpustack.server.metrics_collector"):
        await store_usage_metrics([], [_metric(model_id=999, request_id="lost-1")])

    assert await _details(session) == []
    assert "dropped detail metric: request_id=lost-1" in caplog.text


@pytest.mark.asyncio
async def test_a_clean_flush_logs_nothing_at_info(session, caplog):
    """A flush runs on a fixed interval for the life of the process, so the
    tally of a flush that stored everything is DEBUG."""
    with caplog.at_level(logging.INFO, logger="gpustack.server.metrics_collector"):
        await store_usage_metrics([], [_metric()])

    assert "usage ingest" not in caplog.text


@pytest.mark.asyncio
async def test_deleted_api_key_preserves_request_time_attribution(session):
    """Deleting an API key before pending usage flushes must not drop
    api_key_id / api_key_name / consumer_principal_id on persisted rows."""
    org = Principal(
        id=20,
        kind=PrincipalType.ORG,
        name="acme-org",
        source="local",
        is_admin=False,
        is_active=True,
        created_at=NOW,
        updated_at=NOW,
    )
    session.add(org)
    await session.commit()

    metric = _metric(
        request_id="req-deleted-key",
        access_key="ak_deleted_18",
        api_key_id=18,
        api_key_name="ephemeral-key",
        api_key_is_custom=True,
        api_key_owner_principal_id=20,
    )

    await store_usage_metrics([metric], [metric])

    (detail,) = await _details(session)
    (rollup,) = (await session.exec(select(ModelUsage))).all()
    assert detail.api_key_id == 18
    assert detail.api_key_name == "ephemeral-key"
    assert detail.access_key == "ak_deleted_18"
    assert detail.api_key_is_custom is True
    assert detail.consumer_principal_id == 20
    assert detail.consumer_name == "acme-org"
    assert rollup.api_key_id == 18
    assert rollup.api_key_name == "ephemeral-key"
    assert rollup.consumer_principal_id == 20


@pytest.mark.asyncio
async def test_live_api_key_overrides_request_time_snapshot(session):
    """When the API key row still exists at flush time, live row fields win."""
    session.add(
        ApiKey(
            id=19,
            name="renamed-key",
            access_key="ak_live_19",
            hashed_secret_key="hash_19",
            user_id=7,
            is_custom=False,
            created_at=NOW,
            updated_at=NOW,
        )
    )
    await session.commit()

    metric = _metric(
        request_id="req-live-key",
        access_key="ak_live_19",
        api_key_id=19,
        api_key_name="old-name",
        api_key_is_custom=True,
    )

    await store_usage_metrics([], [metric])

    (detail,) = await _details(session)
    assert detail.api_key_id == 19
    assert detail.api_key_name == "renamed-key"
    assert detail.api_key_is_custom is False


@pytest.mark.asyncio
async def test_recreated_custom_key_does_not_steal_deleted_key_attribution(session):
    """Deleting custom key A and creating custom key B with the same access_key
    before flush must keep key A's buffered metric attributed to key A."""
    org_a = Principal(
        id=21,
        kind=PrincipalType.ORG,
        name="org-a",
        source="local",
        is_admin=False,
        is_active=True,
        created_at=NOW,
        updated_at=NOW,
    )
    org_b = Principal(
        id=22,
        kind=PrincipalType.ORG,
        name="org-b",
        source="local",
        is_admin=False,
        is_active=True,
        created_at=NOW,
        updated_at=NOW,
    )
    session.add(org_a)
    session.add(org_b)
    session.add(
        ApiKey(
            id=30,
            name="recreated-key-b",
            access_key="ak_shared_custom",
            hashed_secret_key="hash_30",
            user_id=7,
            is_custom=True,
            owner_principal_id=22,
            created_at=NOW,
            updated_at=NOW,
        )
    )
    await session.commit()

    metric_a = _metric(
        request_id="req-old-custom-a",
        access_key="ak_shared_custom",
        api_key_id=29,
        api_key_name="deleted-key-a",
        api_key_is_custom=True,
        api_key_owner_principal_id=21,
    )

    await store_usage_metrics([metric_a], [metric_a])

    (detail,) = await _details(session)
    (rollup,) = (await session.exec(select(ModelUsage))).all()
    assert detail.api_key_id == 29
    assert detail.api_key_name == "deleted-key-a"
    assert detail.consumer_principal_id == 21
    assert detail.consumer_name == "org-a"
    assert rollup.api_key_id == 29
    assert rollup.consumer_principal_id == 21


@pytest.mark.asyncio
async def test_gateway_deleted_key_ignores_x_organization_id_fallback(session):
    """A gateway metric carrying access_key with api_key_id=None (deleted key)
    must not fall back to client-supplied organization_id."""
    org_spoof = Principal(
        id=23,
        kind=PrincipalType.ORG,
        name="spoof-org",
        source="local",
        is_admin=False,
        is_active=True,
        created_at=NOW,
        updated_at=NOW,
    )
    session.add(org_spoof)
    await session.commit()

    metric = _metric(
        request_id="req-gw-deleted-key",
        access_key="ak_gw_deleted",
        api_key_id=None,
        organization_id="23",
    )

    await store_usage_metrics([], [metric])

    (detail,) = await _details(session)
    # Falls back to caller's personal USER principal (user_id=7), not org 23.
    assert detail.consumer_principal_id == 7


def test_make_buffer_key_separates_distinct_keys_sharing_access_key():
    """Two keys sharing access_key in one flush window must not merge."""
    metric_a = _metric(
        access_key="ak_shared_custom",
        api_key_id=29,
        api_key_owner_principal_id=21,
    )
    metric_b = _metric(
        access_key="ak_shared_custom",
        api_key_id=30,
        api_key_owner_principal_id=22,
    )
    assert _make_buffer_key(metric_a) != _make_buffer_key(metric_b)
