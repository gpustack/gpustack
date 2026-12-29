import asyncio
from datetime import date
from unittest.mock import AsyncMock, MagicMock
from zoneinfo import ZoneInfo

import pytest

from types import SimpleNamespace

from gpustack.schemas.model_usage import USAGE_QUANTITY_MAX, ModelUsage, OperationEnum
from gpustack.schemas.models import Model
from gpustack.schemas.principals import PrincipalType, platform_principal_id
from gpustack.server.metrics_collector import (
    _BATCH_DUPLICATE_REPORT_THROTTLE,
    _BUFFER_DUPLICATE_REPORT_THROTTLE,
    _DETAILS_OVERFLOW_THROTTLE,
    ModelUsageMetrics,
    _build_metric_snapshot,
    _estimate_partial_usage,
    _make_buffer_key,
    _namespace_mcp_tool_names,
    _oversized_reported_id_suppressed,
    _oversized_reported_id_warned_at,
    _resolve_metric_datetime,
    _resolve_usage_tokens,
    _rollups_from_details,
    _validate_usage_metric,
    accumulate_gateway_metrics,
    create_or_update_model_usage,
    flush_gateway_metrics,
    gateway_details_buffer,
    gateway_details_by_id,
    store_usage_metrics,
)


def _snapshot_for(user, *, organization_id=None):
    """Run ``_build_metric_snapshot`` for a model-less cookie metric (no
    api_key) attributed to ``user``. Mirrors OSS Playground traffic."""
    metric = ModelUsageMetrics(
        model="qwen3-0.6b",
        user_id=getattr(user, "id", None),
        organization_id=organization_id,
    )
    user_by_id = {} if user is None else {user.id: user}
    return _build_metric_snapshot(
        metric,
        {},  # model_by_id
        {},  # provider_by_id
        user_by_id,
        {},  # api_key_by_access_key
        {},  # cluster_names_by_id
        {},  # route_name_by_id
        {},  # route_owner_by_id
    )


def _snapshot_with_api_key(user, api_key, *, organization_id=None):
    """Run ``_build_metric_snapshot`` for a model-less api_key metric.
    Mirrors gateway traffic authenticated by an API key."""
    metric = ModelUsageMetrics(
        model="qwen3-0.6b",
        user_id=getattr(user, "id", None),
        access_key=api_key.access_key,
        organization_id=organization_id,
    )
    user_by_id = {} if user is None else {user.id: user}
    return _build_metric_snapshot(
        metric,
        {},  # model_by_id
        {},  # provider_by_id
        user_by_id,
        {api_key.access_key: api_key},  # api_key_by_access_key
        {},  # cluster_names_by_id
        {},  # route_name_by_id
        {},  # route_owner_by_id
    )


def _api_key(owner_principal_id, *, access_key="ak", id=3, is_custom=False):
    return SimpleNamespace(
        id=id,
        name="key",
        access_key=access_key,
        is_custom=is_custom,
        owner_principal_id=owner_principal_id,
    )


def test_consumer_fallback_regular_user_attributes_to_self():
    user = SimpleNamespace(id=5, name="carol", kind=PrincipalType.USER, is_admin=False)
    snapshot = _snapshot_for(user)
    assert snapshot["consumer_principal_id"] == 5


def test_consumer_fallback_admin_attributes_to_self():
    # No-Org admin (OSS admin / Enterprise "All" scope) with no api_key and no
    # Org header attributes usage to their own personal domain — NOT the
    # platform Org. Use an id distinct from ``platform_principal_id()`` so the
    # assertion can't pass by coincidence.
    user = SimpleNamespace(id=7, name="admin", kind=PrincipalType.USER, is_admin=True)
    assert platform_principal_id() != 7
    snapshot = _snapshot_for(user)
    assert snapshot["consumer_principal_id"] == 7


def test_consumer_org_header_wins_over_fallback():
    # Enterprise cookie path: organization_id present → fallback must not run.
    user = SimpleNamespace(id=5, name="carol", kind=PrincipalType.USER, is_admin=False)
    snapshot = _snapshot_for(user, organization_id="42")
    assert snapshot["consumer_principal_id"] == 42


def test_consumer_fallback_skips_system_caller():
    user = SimpleNamespace(
        id=9, name="worker", kind=PrincipalType.SYSTEM, is_admin=False
    )
    snapshot = _snapshot_for(user)
    assert "consumer_principal_id" not in snapshot


def test_consumer_api_key_owner_pins_consumer():
    # A key with a non-NULL owner pins the consumer to that tenant (an Org
    # or a personal principal), regardless of who the calling user is.
    user = SimpleNamespace(id=5, name="carol", kind=PrincipalType.USER, is_admin=False)
    snapshot = _snapshot_with_api_key(user, _api_key(owner_principal_id=42))
    assert snapshot["consumer_principal_id"] == 42


def test_consumer_api_key_null_owner_attributes_to_self():
    # An admin "All"-mode key has ``owner_principal_id = NULL``. The usage must
    # fall through to the caller's personal domain instead of landing NULL,
    # while the api_key metadata is still recorded.
    user = SimpleNamespace(id=7, name="admin", kind=PrincipalType.USER, is_admin=True)
    snapshot = _snapshot_with_api_key(user, _api_key(owner_principal_id=None))
    assert snapshot["consumer_principal_id"] == 7
    assert snapshot["api_key_id"] == 3
    assert snapshot["access_key"] == "ak"


def test_consumer_api_key_path_ignores_org_header():
    # FK safety: the gateway / api_key path must never trust the raw
    # X-Organization-Id header (unvalidated there). A NULL-owner key with a
    # header present still attributes to the caller's personal domain, not the
    # header value.
    user = SimpleNamespace(id=7, name="admin", kind=PrincipalType.USER, is_admin=True)
    snapshot = _snapshot_with_api_key(
        user, _api_key(owner_principal_id=None), organization_id="999"
    )
    assert snapshot["consumer_principal_id"] == 7


@pytest.fixture(autouse=True)
def clear_buffer():
    gateway_details_buffer.clear()
    gateway_details_by_id.clear()
    _DETAILS_OVERFLOW_THROTTLE.reset()
    _BATCH_DUPLICATE_REPORT_THROTTLE.reset()
    _BUFFER_DUPLICATE_REPORT_THROTTLE.reset()
    _oversized_reported_id_warned_at.clear()
    _oversized_reported_id_suppressed.clear()
    yield
    gateway_details_buffer.clear()
    gateway_details_by_id.clear()


def _capture_flush(monkeypatch):
    """Capture the rollups and details a flush hands to ``store_usage_metrics``."""
    captured = {}

    async def capture(rollups, details):
        captured["rollups"] = list(rollups)
        captured["details"] = list(details)

    monkeypatch.setattr(
        "gpustack.server.metrics_collector.store_usage_metrics", capture
    )
    asyncio.run(flush_gateway_metrics())
    return captured


@pytest.fixture(autouse=True)
def pin_rollup_tz(monkeypatch):
    # Pin to UTC so date assertions are deterministic regardless of the
    # host's local timezone. Per-test overrides can re-monkeypatch this.
    monkeypatch.setattr("gpustack.server.metrics_collector._ROLLUP_TZ", ZoneInfo("UTC"))


def test_model_usage_metrics_defaults():
    m = ModelUsageMetrics(model="qwen3-0.6b")
    assert m.input_token == 0
    assert m.output_token == 0
    assert m.total_token == 0
    assert m.input_cached_token == 0
    assert m.request_count == 1
    assert m.user_id is None
    assert m.model_id is None
    assert m.provider_id is None
    assert m.access_key is None


# 1700000000000 ms = 2023-11-14 UTC; pin completed_at so the date segment
# of the buffer key is deterministic.
_FIXED_COMPLETED_AT_MS = 1700000000000
_FIXED_DATE_ISO = "2023-11-14"


def test_make_buffer_key():
    m = ModelUsageMetrics(
        model="qwen3-0.6b",
        model_id=1,
        user_id=2,
        access_key="abc",
        model_route_id=9,
        completed_at=_FIXED_COMPLETED_AT_MS,
    )
    # Segment order: call_type, mcp_server_id, tool_name, model_id,
    # provider_id, model, user_id, access_key, organization_id, model_route_id,
    # cluster_id, operation, date.
    assert _make_buffer_key(m) == f"model...1..qwen3-0.6b.2.abc..9...{_FIXED_DATE_ISO}"


def test_make_buffer_key_none_fields():
    m = ModelUsageMetrics(model="qwen3-0.6b", completed_at=_FIXED_COMPLETED_AT_MS)
    assert _make_buffer_key(m) == f"model.....qwen3-0.6b.......{_FIXED_DATE_ISO}"


def test_make_buffer_key_route_separates_otherwise_identical_metrics():
    """Different routes must split into different rollup keys even when
    user / model / api_key / date all match — otherwise route-grouped
    breakdowns would merge unrelated traffic."""
    base = dict(
        model="qwen3-0.6b",
        model_id=1,
        user_id=2,
        access_key="abc",
        completed_at=_FIXED_COMPLETED_AT_MS,
    )
    assert _make_buffer_key(
        ModelUsageMetrics(**base, model_route_id=1)
    ) != _make_buffer_key(ModelUsageMetrics(**base, model_route_id=2))


def test_make_buffer_key_organization_separates_otherwise_identical_metrics():
    """Same user / api_key / route called from two Org contexts within
    one flush window must stay separate — the DB upsert key in
    ``create_or_update_model_usage`` includes ``consumer_principal_id``,
    so merging in memory and splitting on write would lose tokens."""
    base = dict(
        model="qwen3-0.6b",
        model_id=1,
        user_id=2,
        access_key="abc",
        model_route_id=9,
        completed_at=_FIXED_COMPLETED_AT_MS,
    )
    assert _make_buffer_key(
        ModelUsageMetrics(**base, organization_id="1")
    ) != _make_buffer_key(ModelUsageMetrics(**base, organization_id="2"))


def test_accumulate_new_entry():
    m = ModelUsageMetrics(
        model="qwen3-0.6b",
        model_id=1,
        user_id=2,
        input_token=100,
        output_token=200,
        input_cached_token=60,
        request_count=1,
    )
    asyncio.run(accumulate_gateway_metrics([m]))
    (entry,) = gateway_details_buffer
    assert entry.input_token == 100
    assert entry.output_token == 200
    assert entry.input_cached_token == 60
    assert entry.request_count == 1


def test_accumulate_same_key_sums_values(monkeypatch):
    m1 = ModelUsageMetrics(
        model="qwen3-0.6b",
        model_id=1,
        user_id=2,
        input_token=100,
        output_token=200,
        input_cached_token=60,
        request_count=1,
    )
    m2 = ModelUsageMetrics(
        model="qwen3-0.6b",
        model_id=1,
        user_id=2,
        input_token=50,
        output_token=80,
        input_cached_token=15,
        request_count=1,
    )
    asyncio.run(accumulate_gateway_metrics([m1]))
    asyncio.run(accumulate_gateway_metrics([m2]))
    captured = _capture_flush(monkeypatch)
    (entry,) = captured["rollups"]
    assert entry.input_token == 150
    assert entry.output_token == 280
    assert entry.input_cached_token == 75
    assert entry.request_count == 2
    assert len(captured["details"]) == 2


def test_model_usage_metrics_image_units_default_to_zero():
    # Reports from gateway plugins that predate media metering carry no
    # image fields and must still validate.
    m = ModelUsageMetrics.model_validate({"model": "m", "input_token": 5})
    assert m.image_count == 0
    assert m.image_pixel_count == 0


def test_accumulate_sums_image_units_and_keeps_details_per_request(monkeypatch):
    def image_metric(count, pixels):
        return ModelUsageMetrics(
            model="sd-turbo",
            model_id=7,
            user_id=2,
            operation=OperationEnum.IMAGE_GENERATION,
            completed=True,
            image_count=count,
            image_pixel_count=pixels,
        )

    asyncio.run(accumulate_gateway_metrics([image_metric(2, 2 * 512 * 512)]))
    asyncio.run(accumulate_gateway_metrics([image_metric(1, 1024 * 1024)]))

    captured = _capture_flush(monkeypatch)
    (entry,) = captured["rollups"]
    assert entry.image_count == 3
    assert entry.image_pixel_count == 2 * 512 * 512 + 1024 * 1024
    assert entry.request_count == 2
    assert [d.image_count for d in captured["details"]] == [2, 1]


def test_negative_image_report_cannot_cancel_valid_usage(monkeypatch):
    def image_metric(count, pixels):
        return ModelUsageMetrics(
            model="sd-turbo",
            model_id=7,
            user_id=2,
            operation=OperationEnum.IMAGE_GENERATION,
            image_count=count,
            image_pixel_count=pixels,
        )

    asyncio.run(accumulate_gateway_metrics([image_metric(2, 2 * 512 * 512)]))
    asyncio.run(accumulate_gateway_metrics([image_metric(-3, -(10**9))]))

    captured = _capture_flush(monkeypatch)
    (entry,) = captured["rollups"]
    assert entry.image_count == 2
    assert entry.image_pixel_count == 2 * 512 * 512
    # Rollup and audit rows carry the same bounded values.
    assert [(d.image_count, d.image_pixel_count) for d in captured["details"]] == [
        (2, 2 * 512 * 512),
        (0, 0),
    ]


def test_image_units_saturate_at_the_bigint_limit(monkeypatch):
    near_max = USAGE_QUANTITY_MAX - 1

    def image_metric(count):
        return ModelUsageMetrics(
            model="sd-turbo",
            model_id=7,
            user_id=2,
            operation=OperationEnum.IMAGE_GENERATION,
            image_count=count,
            image_pixel_count=count,
        )

    asyncio.run(accumulate_gateway_metrics([image_metric(10**30)]))
    assert gateway_details_buffer[0].image_count == USAGE_QUANTITY_MAX
    gateway_details_buffer.clear()

    asyncio.run(accumulate_gateway_metrics([image_metric(near_max)]))
    asyncio.run(accumulate_gateway_metrics([image_metric(near_max)]))
    captured = _capture_flush(monkeypatch)
    (entry,) = captured["rollups"]
    assert entry.image_count == USAGE_QUANTITY_MAX
    assert entry.image_pixel_count == USAGE_QUANTITY_MAX


@pytest.mark.asyncio
async def test_create_or_update_accumulates_image_units(monkeypatch):
    def usage(images, pixels):
        return ModelUsage(
            model_id=7,
            model_name="sd-turbo",
            user_id=2,
            model_route_id=21,
            date=date(2023, 11, 14),
            prompt_token_count=0,
            completion_token_count=0,
            request_count=1,
            image_count=images,
            image_pixel_count=pixels,
            operation=OperationEnum.IMAGE_GENERATION,
        )

    existing = usage(4, 4 * 1024 * 1024)

    async def fake_one_by_fields(session, fields, **kwargs):
        return existing

    monkeypatch.setattr(ModelUsage, "one_by_fields", fake_one_by_fields)
    monkeypatch.setattr(ModelUsage, "save", AsyncMock())

    await create_or_update_model_usage(
        MagicMock(), usage(1, 512 * 512), auto_commit=False
    )

    assert existing.image_count == 5
    assert existing.image_pixel_count == 4 * 1024 * 1024 + 512 * 512
    assert existing.request_count == 2


@pytest.mark.asyncio
async def test_create_or_update_locks_rollup_row_before_incrementing(monkeypatch):
    """The API server and the usage-ingest service each flush their own buffer
    into the same rollup row, so the read that precedes the increment must
    hold the row lock for the transaction."""
    existing = ModelUsage(
        model_id=7,
        model_name="qwen3-0.6b",
        user_id=2,
        model_route_id=21,
        date=date(2023, 11, 14),
        prompt_token_count=1,
        completion_token_count=1,
        prompt_cached_token_count=0,
        request_count=1,
    )
    calls = []

    async def fake_one_by_fields(session, fields, **kwargs):
        calls.append(kwargs)
        return existing

    monkeypatch.setattr(ModelUsage, "one_by_fields", fake_one_by_fields)
    monkeypatch.setattr(ModelUsage, "save", AsyncMock())

    incoming = ModelUsage(
        model_id=7,
        model_name="qwen3-0.6b",
        user_id=2,
        model_route_id=21,
        date=date(2023, 11, 14),
        prompt_token_count=10,
        completion_token_count=5,
        prompt_cached_token_count=0,
        request_count=1,
    )
    await create_or_update_model_usage(MagicMock(), incoming, auto_commit=False)

    assert calls == [{"for_update": True}]
    assert existing.prompt_token_count == 11
    assert existing.request_count == 2


def _lock_session(dialect: str) -> MagicMock:
    session = MagicMock()
    session.get_bind.return_value.dialect.name = dialect
    session.execute = AsyncMock()
    # A real Result is sync after the awaited execute(); an AsyncMock child
    # would be a coroutine.
    session.execute.return_value = MagicMock()
    session.execute.return_value.scalar.return_value = 1
    session.rollback = AsyncMock()
    return session


def _engine(dialect: str, acquired: int = 1) -> SimpleNamespace:
    connection = MagicMock()
    connection.execute = AsyncMock()
    connection.execute.return_value = MagicMock()
    connection.execute.return_value.scalar.return_value = acquired
    connection.commit = AsyncMock()
    connection.close = AsyncMock()
    connection.invalidate = AsyncMock()
    engine = MagicMock()
    engine.dialect.name = dialect
    engine.connect = AsyncMock(return_value=connection)
    return SimpleNamespace(engine=engine, connection=connection)


def _db_error(errno=None, sqlstate=None, message="db error") -> Exception:
    error = RuntimeError(message)
    error.errno = errno
    error.sqlstate = sqlstate
    return error


@pytest.mark.asyncio
@pytest.mark.parametrize("dialect", ["mysql", "postgresql", "sqlite"])
async def test_mysql_rollup_lock_needs_a_dedicated_connection(dialect, monkeypatch):
    """MySQL's named lock belongs to a connection, so it is taken on one the
    caller keeps; other dialects never open a second connection."""
    from gpustack.server import metrics_collector as mc

    fake = _engine(dialect)
    monkeypatch.setattr(mc.db, "engine", fake.engine)

    assert await mc.acquire_mysql_rollup_lock(False) is None
    fake.engine.connect.assert_not_awaited()

    lock_connection = await mc.acquire_mysql_rollup_lock(True)
    await mc.release_rollup_lock(lock_connection)

    if dialect == "mysql":
        # Taken on that one connection, its transaction committed before the
        # session is bound so the session owns the one its commit ends, then
        # released cleanly and returned to the pool.
        assert lock_connection is fake.connection
        lock_sql = [
            str(call.args[0]) for call in fake.connection.execute.await_args_list
        ]
        assert [s.split("(")[0].strip() for s in lock_sql] == [
            "SELECT GET_LOCK",
            "SELECT RELEASE_LOCK",
        ]
        assert fake.connection.commit.await_count == 2
        fake.connection.close.assert_awaited_once()
        fake.connection.invalidate.assert_not_awaited()
    else:
        assert lock_connection is None
        fake.engine.connect.assert_not_awaited()


@pytest.mark.asyncio
async def test_release_retires_the_connection_when_the_lock_is_not_released(
    monkeypatch,
):
    """A connection that may still hold the named lock must never go back to
    the pool; closing it ends the lock."""
    from gpustack.server import metrics_collector as mc

    fake = _engine("mysql")
    monkeypatch.setattr(mc.db, "engine", fake.engine)
    lock_connection = await mc.acquire_mysql_rollup_lock(True)
    # RELEASE_LOCK on this connection now reports the lock as not held.
    fake.connection.execute.return_value.scalar.return_value = 0

    await mc.release_rollup_lock(lock_connection)

    fake.connection.invalidate.assert_awaited_once()
    fake.connection.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_release_retires_the_connection_when_cancellation_hits_mid_release(
    monkeypatch,
):
    """A cancellation during RELEASE_LOCK or its commit bypasses ``except
    Exception``; the lock-owning connection must still be retired."""
    from gpustack.server import metrics_collector as mc

    fake = _engine("mysql")
    fake.connection.execute.side_effect = asyncio.CancelledError()
    monkeypatch.setattr(mc.db, "engine", fake.engine)

    with pytest.raises(asyncio.CancelledError):
        await mc.release_rollup_lock(fake.connection)
    fake.connection.invalidate.assert_awaited_once()
    fake.connection.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_session_rollup_lock_follows_the_dialect():
    """The transaction-scoped advisory lock runs on the flush session for
    PostgreSQL and openGauss, and nowhere else."""
    from gpustack.server import metrics_collector as mc

    postgres = _lock_session("postgresql")
    await mc.acquire_session_rollup_lock(postgres)
    sql = [str(call.args[0]) for call in postgres.execute.await_args_list]
    assert len(sql) == 1 and "pg_advisory_xact_lock" in sql[0]

    for dialect in ("mysql", "sqlite"):
        session = _lock_session(dialect)
        await mc.acquire_session_rollup_lock(session)
        session.execute.assert_not_awaited()


@pytest.mark.asyncio
async def test_contended_rollup_lock_fails_the_flush_instead_of_skipping_it(
    monkeypatch,
):
    """Writing without the lock is exactly the double-insert window the lock
    closes, so a timeout must surface to the caller, which re-buffers."""
    from gpustack.server import metrics_collector as mc

    fake = _engine("mysql", acquired=0)
    monkeypatch.setattr(mc.db, "engine", fake.engine)

    with pytest.raises(mc.RollupLockContendedError, match="timed out"):
        await mc.acquire_mysql_rollup_lock(True)
    fake.connection.close.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("dialect", ["mysql", "postgresql"])
async def test_rollup_lock_missing_function_degrades_to_a_warning(
    dialect, caplog, monkeypatch
):
    """A database without the named-lock function must keep metering with the
    row lock alone rather than fail every flush."""
    from gpustack.server import metrics_collector as mc

    with caplog.at_level("WARNING", logger="gpustack.server.metrics_collector"):
        if dialect == "mysql":
            fake = _engine("mysql")
            fake.connection.execute.side_effect = _db_error(
                errno=1305, message="FUNCTION does not exist"
            )
            monkeypatch.setattr(mc.db, "engine", fake.engine)
            assert await mc.acquire_mysql_rollup_lock(True) is None
            fake.connection.close.assert_awaited_once()
        else:
            session = _lock_session("postgresql")
            session.execute.side_effect = _db_error(
                sqlstate="42883", message="unrecognized function"
            )
            await mc.acquire_session_rollup_lock(session)
            # The rejected statement aborted the transaction; the flush that
            # follows cannot run inside it.
            session.rollback.assert_awaited_once()

    assert "flushing without it" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("dialect", ["mysql", "postgresql"])
async def test_rollup_lock_errors_other_than_a_missing_function_propagate(
    dialect, monkeypatch
):
    """A lock timeout, a deadlock or a lost connection must fail the flush so
    it is retried; only the absence of the function may downgrade it."""
    from gpustack.server import metrics_collector as mc

    if dialect == "mysql":
        fake = _engine("mysql")
        fake.connection.execute.side_effect = _db_error(
            errno=1205, message="lock wait timeout"
        )
        monkeypatch.setattr(mc.db, "engine", fake.engine)
        with pytest.raises(RuntimeError):
            await mc.acquire_mysql_rollup_lock(True)
        fake.connection.close.assert_awaited_once()
    else:
        session = _lock_session("postgresql")
        session.execute.side_effect = _db_error(
            sqlstate="55P03", message="lock not available"
        )
        with pytest.raises(RuntimeError):
            await mc.acquire_session_rollup_lock(session)
        session.rollback.assert_not_awaited()


@pytest.mark.asyncio
async def test_lock_connection_is_retired_when_cancellation_hits_after_get_lock(
    monkeypatch,
):
    """Cancellation is a BaseException: it must not leak a connection that
    holds the named lock into the pool."""
    from gpustack.server import metrics_collector as mc

    fake = _engine("mysql")
    fake.connection.commit.side_effect = asyncio.CancelledError()
    monkeypatch.setattr(mc.db, "engine", fake.engine)

    with pytest.raises(asyncio.CancelledError):
        await mc.acquire_mysql_rollup_lock(True)
    fake.connection.invalidate.assert_awaited_once()
    fake.connection.close.assert_awaited_once()


@pytest.mark.parametrize(
    "cap,pending,arrivals_by_flush,expected_details",
    [
        (1, "A", ["B"], "B"),
        (1, "AB", [""], "B"),
        (1, "AB", ["C"], "C"),
        pytest.param(1, "AB", ["C", "D"], "D", id="two-consecutive-failures"),
        (4, "AB", ["CD"], "ABCD"),
        (0, "AB", ["C"], ""),
    ],
)
@pytest.mark.asyncio
async def test_failed_flush_retries_all_usage_and_newest_details(
    monkeypatch, cap, pending, arrivals_by_flush, expected_details
):
    from gpustack.server import metrics_collector as mc

    def reports(ids):
        return [
            ModelUsageMetrics(
                model="m",
                model_route_id=1,
                request_id=key,
                completed=True,
                completed_at=1757548800000,
                input_token=10,
            )
            for key in ids
        ]

    async def fail_during_ingest(rollups, details):
        await accumulate_gateway_metrics(reports(arrivals))
        raise RuntimeError("write failed")

    monkeypatch.setattr(mc.envs, "USAGE_DETAILS_BUFFER_MAX_SIZE", cap)
    await accumulate_gateway_metrics(reports(pending))
    monkeypatch.setattr(mc, "store_usage_metrics", fail_during_ingest)
    received = pending
    for arrivals in arrivals_by_flush:
        await mc.flush_gateway_metrics()
        received += arrivals
        retained = received[-cap:] if cap else ""
        assert [row.request_id for row in gateway_details_buffer] == list(retained)
        if retained:
            # The rollup is recomputed from the retained audit rows on every
            # retry, so an eviction during a failed flush costs usage too.
            (restored,) = mc._rollups_from_details(list(gateway_details_buffer))
            assert (restored.request_count, restored.input_token) == (
                len(retained),
                10 * len(retained),
            )

    retry = AsyncMock()
    monkeypatch.setattr(mc, "store_usage_metrics", retry)
    await mc.flush_gateway_metrics()
    if expected_details:
        retry.assert_awaited_once()
        (rollup,), details = retry.await_args.args
        assert [row.request_id for row in details] == list(expected_details)
        count = len(expected_details)
        assert (rollup.request_count, rollup.input_token) == (count, 10 * count)
    else:
        # Everything was evicted, so there is no usage left to retry.
        retry.assert_not_awaited()
    assert not gateway_details_buffer and not gateway_details_by_id


@pytest.mark.asyncio
async def test_cancelled_flush_rebuffers_the_drained_batch_before_newer_reports(
    monkeypatch,
):
    from gpustack.server import metrics_collector as mc

    report = ModelUsageMetrics(
        model="m",
        model_route_id=1,
        organization_id="shared",
        request_id="report",
        completed=True,
        completed_at=1757548800000,
        input_token=10,
        output_token=5,
        total_token=15,
        input_cached_token=2,
        image_count=USAGE_QUANTITY_MAX - 1,
        image_pixel_count=USAGE_QUANTITY_MAX - 1,
    )
    other = report.model_copy(
        update={"organization_id": "pending", "request_id": "other"}
    )
    newer = report.model_copy(update={"organization_id": "new", "request_id": "newer"})

    async def cancelled_store(rollups, details):
        await accumulate_gateway_metrics([newer])
        raise asyncio.CancelledError()

    monkeypatch.setattr(mc, "store_usage_metrics", cancelled_store)
    await accumulate_gateway_metrics([report, other])
    with pytest.raises(asyncio.CancelledError):
        await mc.flush_gateway_metrics()

    # The drained batch goes back at the head, ahead of reports accepted while
    # the write was in flight, and its ids are re-registered for the retry.
    assert [row.request_id for row in gateway_details_buffer] == [
        "report",
        "other",
        "newer",
    ]
    assert gateway_details_by_id.keys() == {"report", "other", "newer"}

    # A retry of a re-buffered report is still a duplicate.
    await accumulate_gateway_metrics([report])
    assert [row.request_id for row in gateway_details_buffer] == [
        "report",
        "other",
        "newer",
    ]


@pytest.mark.asyncio
async def test_interrupted_flush_puts_the_drained_batch_back(monkeypatch, caplog):
    """The flush drains the buffers before writing. A cancellation at shutdown
    does not go through ``except Exception``, so without re-buffering there
    the batch would be gone before the shutdown accounting counts it."""
    from gpustack.server import metrics_collector as mc

    async def cancelled_store(rollups, details):
        raise asyncio.CancelledError()

    monkeypatch.setattr(mc, "store_usage_metrics", cancelled_store)
    metric = ModelUsageMetrics(model="qwen3-0.6b", model_id=1, user_id=2, input_token=1)
    async with mc.gateway_buffers_lock:
        mc.gateway_details_buffer.clear()
        mc.gateway_details_by_id.clear()
    try:
        await mc.accumulate_gateway_metrics([metric])
        with caplog.at_level("WARNING", logger="gpustack.server.metrics_collector"):
            with pytest.raises(asyncio.CancelledError):
                await mc.flush_gateway_metrics()
        async with mc.gateway_buffers_lock:
            assert len(mc.gateway_details_buffer) == 1
            assert len(mc.gateway_details_by_id) == 0
    finally:
        async with mc.gateway_buffers_lock:
            mc.gateway_details_buffer.clear()
            mc.gateway_details_by_id.clear()
    assert "re-buffering" in caplog.text


def test_accumulate_different_keys(monkeypatch):
    m1 = ModelUsageMetrics(model="qwen3-0.6b", model_id=1, user_id=2, input_token=100)
    m2 = ModelUsageMetrics(model="qwen3-0.6b", model_id=1, user_id=3, input_token=50)
    asyncio.run(accumulate_gateway_metrics([m1, m2]))
    captured = _capture_flush(monkeypatch)
    assert len(captured["rollups"]) == 2


def test_accumulate_total_token_summed(monkeypatch):
    m1 = ModelUsageMetrics(model="m", model_id=1, total_token=300)
    m2 = ModelUsageMetrics(model="m", model_id=1, total_token=100)
    asyncio.run(accumulate_gateway_metrics([m1]))
    asyncio.run(accumulate_gateway_metrics([m2]))
    captured = _capture_flush(monkeypatch)
    (entry,) = captured["rollups"]
    assert entry.total_token == 400


def test_resolve_usage_tokens_falls_back_total_for_reranker_model():
    metric = ModelUsageMetrics(model="bge-m3", total_token=77)
    model = type("StubModel", (), {"categories": ["reranker"]})()

    prompt_tokens, completion_tokens = _resolve_usage_tokens(metric, model)

    assert prompt_tokens == 77
    assert completion_tokens == 0


# ---------------------------------------------------------------------------
# _estimate_partial_usage — server-side backfill for incomplete reports
# ---------------------------------------------------------------------------


def test_estimate_partial_usage_skips_completed_reports():
    # ``completed=True`` means the canonical usage chunk arrived; no estimation
    # should overwrite the authoritative tokens.
    metric = ModelUsageMetrics(
        model="m",
        completed=True,
        request_content_bytes=4096,
        output_chunk_count=128,
    )
    _estimate_partial_usage(metric)
    assert metric.input_token == 0
    assert metric.output_token == 0
    assert metric.total_token == 0


@pytest.mark.parametrize("status_code", [404, 429, 500, 503])
def test_estimate_partial_usage_skips_reported_failures(monkeypatch, status_code):
    # A non-2xx outcome is a finished failure, not an interrupted stream: it
    # must not receive token estimates the upstream never produced.
    monkeypatch.setattr("gpustack.envs.USAGE_ESTIMATED_BYTES_PER_INPUT_TOKEN", 4)
    metric = ModelUsageMetrics(
        model="m",
        completed=False,
        status_code=status_code,
        request_content_bytes=400,
        output_chunk_count=10,
    )
    _estimate_partial_usage(metric)
    assert metric.input_token == 0
    assert metric.output_token == 0
    assert metric.total_token == 0


def test_estimate_partial_usage_backfills_a_cut_2xx_response(monkeypatch):
    # A 2xx whose body was cut mid-stream still has no upstream usage, so the
    # server estimates it from the request bytes and observed chunks.
    monkeypatch.setattr("gpustack.envs.USAGE_ESTIMATED_BYTES_PER_INPUT_TOKEN", 4)
    monkeypatch.setattr("gpustack.envs.USAGE_ESTIMATED_TOKENS_PER_OUTPUT_CHUNK", 2)
    metric = ModelUsageMetrics(
        model="m",
        completed=False,
        status_code=200,
        request_content_bytes=400,
        output_chunk_count=10,
    )
    _estimate_partial_usage(metric)
    assert metric.input_token == 100
    assert metric.output_token == 20
    assert metric.total_token == 120


def test_estimate_partial_usage_backfills_blank_tokens(monkeypatch):
    # Pin divisors so the assertion is independent of the production defaults.
    monkeypatch.setattr("gpustack.envs.USAGE_ESTIMATED_BYTES_PER_INPUT_TOKEN", 4)
    monkeypatch.setattr("gpustack.envs.USAGE_ESTIMATED_TOKENS_PER_OUTPUT_CHUNK", 2)
    metric = ModelUsageMetrics(
        model="m",
        completed=False,
        request_content_bytes=400,
        output_chunk_count=10,
    )
    _estimate_partial_usage(metric)
    assert metric.input_token == 100  # 400 / 4
    assert metric.output_token == 20  # 10 * 2
    assert metric.total_token == 120


def test_estimate_partial_usage_preserves_existing_partial_values(monkeypatch):
    # Anthropic-style early ``input_token`` from message_start must survive
    # — only blank slots get filled.
    monkeypatch.setattr("gpustack.envs.USAGE_ESTIMATED_BYTES_PER_INPUT_TOKEN", 4)
    metric = ModelUsageMetrics(
        model="m",
        completed=False,
        input_token=999,
        request_content_bytes=400,
        output_chunk_count=0,
    )
    _estimate_partial_usage(metric)
    assert metric.input_token == 999  # not overwritten
    assert metric.output_token == 0  # no chunks → no estimate


def test_estimate_partial_usage_clamps_input_token_to_at_least_one(monkeypatch):
    # Tiny payload (< divisor) must still produce a non-zero input token —
    # otherwise the request count rises but token count stays at 0 forever
    # for short prompts on disconnect, masking the request from billing.
    monkeypatch.setattr("gpustack.envs.USAGE_ESTIMATED_BYTES_PER_INPUT_TOKEN", 100)
    metric = ModelUsageMetrics(
        model="m",
        completed=False,
        request_content_bytes=10,
    )
    _estimate_partial_usage(metric)
    assert metric.input_token == 1


# ---------------------------------------------------------------------------
# _trim_details_buffer_locked — bounds details buffer under flush failure
# ---------------------------------------------------------------------------


def test_accumulate_caps_details_buffer_and_drops_oldest(monkeypatch, caplog):
    # Cap to 3 so the test is fast; push 5 distinct metrics and assert the
    # oldest two are evicted FIFO with a WARNING log.
    monkeypatch.setattr("gpustack.envs.USAGE_DETAILS_BUFFER_MAX_SIZE", 3)

    metrics = [
        ModelUsageMetrics(model="m", model_id=1, user_id=i, input_token=i)
        for i in range(1, 6)
    ]
    with caplog.at_level("WARNING"):
        asyncio.run(accumulate_gateway_metrics(metrics))

    assert len(gateway_details_buffer) == 3
    # FIFO eviction: the surviving entries are the last three pushed.
    assert [e.user_id for e in gateway_details_buffer] == [3, 4, 5]
    assert any(
        "gateway_details_buffer exceeded cap" in rec.message for rec in caplog.records
    )


# ---------------------------------------------------------------------------
# Buffer key splits across midnight so cross-day streams roll up separately
# ---------------------------------------------------------------------------


def test_make_buffer_key_splits_across_midnight():
    # Two metrics identical except for the completion date — must hash to
    # distinct keys so the rollup attributes each request to the day it
    # ended in (proxy contract: completed_at anchors the billing period).
    nov_14_ms = 1700000000000  # 2023-11-14
    nov_15_ms = nov_14_ms + 24 * 3600 * 1000  # 2023-11-15

    m_day1 = ModelUsageMetrics(
        model="qwen3-0.6b",
        model_id=1,
        user_id=2,
        completed_at=nov_14_ms,
    )
    m_day2 = ModelUsageMetrics(
        model="qwen3-0.6b",
        model_id=1,
        user_id=2,
        completed_at=nov_15_ms,
    )

    key1 = _make_buffer_key(m_day1)
    key2 = _make_buffer_key(m_day2)
    assert key1 != key2
    assert key1.endswith(".2023-11-14")
    assert key2.endswith(".2023-11-15")


def test_accumulate_splits_rollup_across_midnight(monkeypatch):
    nov_14_ms = 1700000000000
    nov_15_ms = nov_14_ms + 24 * 3600 * 1000
    asyncio.run(
        accumulate_gateway_metrics(
            [
                ModelUsageMetrics(
                    model="qwen3-0.6b",
                    model_id=1,
                    user_id=2,
                    input_token=10,
                    completed_at=nov_14_ms,
                ),
                ModelUsageMetrics(
                    model="qwen3-0.6b",
                    model_id=1,
                    user_id=2,
                    input_token=20,
                    completed_at=nov_15_ms,
                ),
            ]
        )
    )
    captured = _capture_flush(monkeypatch)
    assert len(captured["rollups"]) == 2


# ---------------------------------------------------------------------------
# Date bucket follows ``_ROLLUP_TZ``, not UTC — regression guard for the
# off-by-one-day issue where post-local-midnight traffic was attributed to
# the previous UTC day in deployments east of UTC.
# ---------------------------------------------------------------------------


def test_resolve_metric_datetime_buckets_in_local_tz(monkeypatch):
    # 1700000000000 ms = 2023-11-14T22:13:20 UTC = 2023-11-15 06:13:20 +08:00.
    # Under Asia/Shanghai the bucket must land on Nov-15, even though the UTC
    # date is Nov-14. The returned dt stays naive UTC so audit/lifecycle
    # stamps don't drift.
    monkeypatch.setattr(
        "gpustack.server.metrics_collector._ROLLUP_TZ", ZoneInfo("Asia/Shanghai")
    )
    metric = ModelUsageMetrics(model="m", completed_at=1700000000000)
    bucket_date, dt = _resolve_metric_datetime(metric)
    assert bucket_date == date(2023, 11, 15)
    assert (dt.year, dt.month, dt.day) == (2023, 11, 14)


def test_resolve_metric_datetime_buckets_in_utc_by_default(monkeypatch):
    # Same instant under UTC must bucket on Nov-14 — guards the inverse so
    # the local-tz patch can't silently regress to "always Asia/Shanghai".
    monkeypatch.setattr("gpustack.server.metrics_collector._ROLLUP_TZ", ZoneInfo("UTC"))
    metric = ModelUsageMetrics(model="m", completed_at=1700000000000)
    bucket_date, _ = _resolve_metric_datetime(metric)
    assert bucket_date == date(2023, 11, 14)


def test_make_buffer_key_splits_across_local_midnight(monkeypatch):
    # Two completions straddling local midnight in Asia/Shanghai must hash
    # to distinct buffer keys — without the timezone-aware bucketing both
    # would collapse into the same UTC date.
    monkeypatch.setattr(
        "gpustack.server.metrics_collector._ROLLUP_TZ", ZoneInfo("Asia/Shanghai")
    )
    # 1700000000000 ms = 2023-11-14T22:13:20 UTC; subtract 6h14m20s
    # (22460s) → 2023-11-14 15:59:00 UTC = 2023-11-14 23:59 +08:00.
    just_before_local_midnight_ms = 1700000000000 - 22460 * 1000
    # Subtract 6h12m20s (22340s) → 2023-11-14 16:01:00 UTC = 2023-11-15 00:01 +08:00.
    just_after_local_midnight_ms = 1700000000000 - 22340 * 1000

    m_before = ModelUsageMetrics(
        model="m",
        model_id=1,
        user_id=2,
        completed_at=just_before_local_midnight_ms,
    )
    m_after = ModelUsageMetrics(
        model="m",
        model_id=1,
        user_id=2,
        completed_at=just_after_local_midnight_ms,
    )

    key_before = _make_buffer_key(m_before)
    key_after = _make_buffer_key(m_after)
    assert key_before.endswith(".2023-11-14")
    assert key_after.endswith(".2023-11-15")


@pytest.mark.asyncio
async def test_create_or_update_refreshes_route_name_on_rename(monkeypatch):
    """A mid-day route rename must converge the (route_id, date) cell to
    one row with the latest non-NULL name — not split into two rows or
    keep the morning's stale snapshot."""
    existing = ModelUsage(
        model_id=1,
        model_name="qwen3-0.6b",
        user_id=2,
        access_key="abc",
        model_route_id=21,
        model_route_name="old-name",
        date=date(2023, 11, 14),
        prompt_token_count=100,
        completion_token_count=50,
        prompt_cached_token_count=0,
        request_count=1,
    )

    async def fake_one_by_fields(session, fields, **kwargs):
        return existing

    monkeypatch.setattr(ModelUsage, "one_by_fields", fake_one_by_fields)

    incoming = ModelUsage(
        model_id=1,
        model_name="qwen3-0.6b",
        user_id=2,
        access_key="abc",
        model_route_id=21,
        model_route_name="new-name",
        date=date(2023, 11, 14),
        prompt_token_count=30,
        completion_token_count=20,
        prompt_cached_token_count=0,
        request_count=1,
    )

    save_mock = AsyncMock()
    monkeypatch.setattr(ModelUsage, "save", save_mock)

    await create_or_update_model_usage(MagicMock(), incoming, auto_commit=False)

    assert existing.model_route_name == "new-name"
    assert existing.prompt_token_count == 130
    assert existing.completion_token_count == 70
    assert existing.request_count == 2
    save_mock.assert_awaited_once()


@pytest.mark.asyncio
async def test_create_or_update_preserves_route_name_when_incoming_is_null(
    monkeypatch,
):
    """If the live route was deleted between dispatch and flush, the name
    lookup returns NULL — but the rollup row's existing snapshot must
    survive so that audit/breakdown can still label the bucket."""
    existing = ModelUsage(
        model_id=1,
        model_name="qwen3-0.6b",
        user_id=2,
        access_key="abc",
        model_route_id=21,
        model_route_name="old-name",
        date=date(2023, 11, 14),
        prompt_token_count=100,
        completion_token_count=50,
        prompt_cached_token_count=0,
        request_count=1,
    )

    async def fake_one_by_fields(session, fields, **kwargs):
        return existing

    monkeypatch.setattr(ModelUsage, "one_by_fields", fake_one_by_fields)

    incoming = ModelUsage(
        model_id=1,
        model_name="qwen3-0.6b",
        user_id=2,
        access_key="abc",
        model_route_id=21,
        model_route_name=None,
        date=date(2023, 11, 14),
        prompt_token_count=30,
        completion_token_count=20,
        prompt_cached_token_count=0,
        request_count=1,
    )

    save_mock = AsyncMock()
    monkeypatch.setattr(ModelUsage, "save", save_mock)

    await create_or_update_model_usage(MagicMock(), incoming, auto_commit=False)

    assert existing.model_route_name == "old-name"
    assert existing.prompt_token_count == 130
    save_mock.assert_awaited_once()


def _fake_model(model_id: int, name: str) -> MagicMock:
    model = MagicMock()
    model.id = model_id
    model.name = name
    return model


def test_validate_usage_metric_base_model_matches():
    metric = ModelUsageMetrics(model="qwen3-0.6b", model_id=5, user_id=2)
    models = {5: _fake_model(5, "qwen3-0.6b")}
    assert _validate_usage_metric(metric, models, {}, {2}, {}, {}) is True


def test_an_mcp_metric_needs_no_model_or_provider():
    """The model and provider columns are empty on an MCP row; its server and
    tool are audit dimensions, not entities the row has to resolve."""
    metric = ModelUsageMetrics(
        model="docs",
        call_type="mcp_tool",
        mcp_server_id=7,
        tool_name="docs___weather",
        user_id=2,
    )

    assert _validate_usage_metric(metric, {}, {}, {2}, {}, {}) is True


def test_an_mcp_metric_with_an_unknown_user_is_rejected():
    metric = ModelUsageMetrics(
        model="docs",
        call_type="mcp_tool",
        mcp_server_id=7,
        tool_name="docs___weather",
        user_id=2,
    )

    assert _validate_usage_metric(metric, {}, {}, set(), {}, {}) is False


def test_an_mcp_metric_snapshots_the_server_name_and_owner():
    server = SimpleNamespace(id=7, name="Docs MCP", owner_principal_id=42)
    user = SimpleNamespace(id=5, name="carol", kind=PrincipalType.USER, is_admin=False)
    metric = ModelUsageMetrics(
        model="docs",
        call_type="mcp_tool",
        mcp_server_id=7,
        tool_name="docs___weather",
        user_id=5,
    )

    snapshot = _build_metric_snapshot(
        metric, {}, {}, {5: user}, {}, {}, {}, {}, {7: server}
    )

    assert snapshot["model_id"] is None
    assert snapshot["model_name"] == "Docs MCP"
    assert snapshot["owner_principal_id"] == 42
    assert snapshot["consumer_principal_id"] == 5


def test_an_mcp_metric_with_no_server_row_keeps_the_reported_name():
    """A deleted server leaves its reported slug and no owner, the same way a
    deleted model leaves its name and id."""
    user = SimpleNamespace(id=5, name="carol", kind=PrincipalType.USER, is_admin=False)
    metric = ModelUsageMetrics(
        model="docs",
        call_type="mcp_tool",
        mcp_server_id=7,
        tool_name="docs___weather",
        user_id=5,
    )

    snapshot = _build_metric_snapshot(metric, {}, {}, {5: user}, {}, {}, {}, {}, {})

    assert snapshot["model_name"] == "docs"
    assert "owner_principal_id" not in snapshot


def test_a_bare_hub_tool_name_is_namespaced_from_the_server_row():
    """A hub tools/call reaches the provider route with ``:path`` still
    ``/mcp-hub`` -- the router dispatches it by the asserted server header and
    leaves the path alone -- so the gateway can read no namespace from the
    path and reports the bare tool. The control plane owns the spelling -- the
    bare slug in the default Org, ``{owner}_{slug}`` elsewhere -- and
    namespaces the bare form from the server row and its owner, so the rollup
    keys it together with the same tool called directly. A name that already
    carries a namespace, a model row, and a row whose server is gone are left
    exactly as reported."""
    default_server = SimpleNamespace(id=7, slug="docs", owner_principal_id=1)
    org_a_server = SimpleNamespace(id=9, slug="docs", owner_principal_id=5)
    servers = {7: default_server, 9: org_a_server}
    owners = {1: "default", 5: "org-a"}

    bare = ModelUsageMetrics(
        model="mcp-server-7", call_type="mcp_tool", mcp_server_id=7, tool_name="weather"
    )
    bare_org_a = ModelUsageMetrics(
        model="mcp-server-9", call_type="mcp_tool", mcp_server_id=9, tool_name="weather"
    )
    namespaced = ModelUsageMetrics(
        model="docs", call_type="mcp_tool", mcp_server_id=7, tool_name="docs___weather"
    )
    # A direct call outside the default Org: the gateway read the slug from
    # the path, so the reported prefix is not the canonical namespace.
    direct_org_a = ModelUsageMetrics(
        model="docs", call_type="mcp_tool", mcp_server_id=9, tool_name="docs___weather"
    )
    # A tool whose own name contains the separator keeps it: only the
    # server's prefix is stripped, on the first occurrence.
    sepy_tool = ModelUsageMetrics(
        model="docs", call_type="mcp_tool", mcp_server_id=7, tool_name="docs___a___b"
    )
    model_row = ModelUsageMetrics(model="docs", tool_name="weather")
    dead = ModelUsageMetrics(
        model="mcp-server-8", call_type="mcp_tool", mcp_server_id=8, tool_name="weather"
    )
    _namespace_mcp_tool_names(
        [bare, bare_org_a, namespaced, direct_org_a, sepy_tool, model_row, dead],
        servers,
        owners,
    )

    # Same slug, two Orgs: every entry path lands on the hub's canonical
    # spelling for the server that owns the row.
    assert bare.tool_name == "docs___weather"
    assert bare_org_a.tool_name == "org-a_docs___weather"
    assert namespaced.tool_name == "docs___weather"
    assert direct_org_a.tool_name == "org-a_docs___weather"
    assert sepy_tool.tool_name == "docs___a___b"
    assert model_row.tool_name == "weather"
    assert dead.tool_name == "weather"

    # With no server rows at all there is nothing to namespace from.
    unlooked = ModelUsageMetrics(
        model="mcp-server-7", call_type="mcp_tool", mcp_server_id=7, tool_name="weather"
    )
    _namespace_mcp_tool_names([unlooked], None)
    assert unlooked.tool_name == "weather"


def test_a_namespaced_tool_name_is_bounded_again():
    """The ingest bound covers the reported name alone, and the namespace is
    prepended at flush, so the canonical spelling is bounded once more on its
    way to the column. Over the bound it is dropped like any other reported
    id, so the rollup and the detail row carry the same value and neither
    can hold what the column refuses."""
    server = SimpleNamespace(id=7, slug="docs", owner_principal_id=1)
    # ``docs___`` is seven characters: 249 is one over the column once it is
    # prepended, 248 lands exactly on it.
    over = ModelUsageMetrics(
        model="mcp-server-7",
        call_type="mcp_tool",
        mcp_server_id=7,
        tool_name="y" * 249,
    )
    exact = ModelUsageMetrics(
        model="mcp-server-7",
        call_type="mcp_tool",
        mcp_server_id=7,
        tool_name="x" * 248,
    )

    _namespace_mcp_tool_names([over, exact], {7: server}, {1: "default"})

    assert over.tool_name is None
    assert exact.tool_name == "docs___" + "x" * 248
    assert len(exact.tool_name) == 255


def test_mcp_rollups_split_by_server_and_tool():
    """The aggregation key grows by the MCP dimensions so two tools on one
    server never merge, and a model row never merges with either."""
    details = [
        ModelUsageMetrics(
            model="docs",
            call_type="mcp_tool",
            mcp_server_id=7,
            tool_name="docs___weather",
            user_id=2,
        ),
        ModelUsageMetrics(
            model="docs",
            call_type="mcp_tool",
            mcp_server_id=7,
            tool_name="docs___time",
            user_id=2,
        ),
        ModelUsageMetrics(model="docs", user_id=2),
    ]

    rollups = _rollups_from_details(details)

    assert len(rollups) == 3
    assert {rollup.tool_name for rollup in rollups} == {
        None,
        "docs___weather",
        "docs___time",
    }


@pytest.mark.asyncio
async def test_an_mcp_metric_is_normalized_on_ingest():
    metric = ModelUsageMetrics(
        model="docs",
        call_type="mcp_tool",
        mcp_server_id=7,
        tool_name="docs___weather",
        mcp_session_id="sess-1",
        input_bytes=-5,
        output_bytes=USAGE_QUANTITY_MAX + 1,
        mcp_error=True,
        request_id="req-1",
    )

    await accumulate_gateway_metrics([metric])

    (stored,) = gateway_details_buffer
    assert stored.operation == OperationEnum.MCP_TOOL_CALL
    assert stored.input_bytes == 0
    assert stored.output_bytes == USAGE_QUANTITY_MAX
    assert stored.mcp_error is True


def test_validate_usage_metric_lora_route_binding_accepts_mismatch():
    """LoRA metrics carry the LoRA route name (``base:adapter``) in
    ``metric.model``; validator must accept the mismatch with base
    ``model.name`` as long as ``model_route_id`` resolves to a route
    bound to the same base model id."""
    metric = ModelUsageMetrics(
        model="qwen3-0.6b:art", model_id=5, model_route_id=14, user_id=2
    )
    models = {5: _fake_model(5, "qwen3-0.6b")}
    route_name_by_id = {14: "qwen3-0.6b:art"}
    route_base_model_id_by_id = {14: 5}
    assert (
        _validate_usage_metric(
            metric, models, {}, {2}, route_name_by_id, route_base_model_id_by_id
        )
        is True
    )


def test_validate_usage_metric_mismatch_without_route_is_rejected():
    """Garbage ``metric.model`` with no compensating route binding must
    still be dropped — the LoRA branch is a targeted exemption, not an
    open door."""
    metric = ModelUsageMetrics(
        model="qwen3-0.6b:art", model_id=5, model_route_id=None, user_id=2
    )
    models = {5: _fake_model(5, "qwen3-0.6b")}
    assert _validate_usage_metric(metric, models, {}, {2}, {}, {}) is False


def test_validate_usage_metric_lora_route_bound_to_other_base_is_rejected():
    """A LoRA route belonging to a different base model_id must not
    rescue the mismatch — otherwise a malicious / regressed gateway
    could attribute usage to the wrong model."""
    metric = ModelUsageMetrics(
        model="other-base:art", model_id=5, model_route_id=14, user_id=2
    )
    models = {5: _fake_model(5, "qwen3-0.6b")}
    route_name_by_id = {14: "other-base:art"}
    route_base_model_id_by_id = {14: 99}
    assert (
        _validate_usage_metric(
            metric, models, {}, {2}, route_name_by_id, route_base_model_id_by_id
        )
        is False
    )


def test_validate_usage_metric_lora_route_name_mismatch_is_rejected():
    """If the route id resolves but its name disagrees with
    ``metric.model``, the upload is incoherent — drop it."""
    metric = ModelUsageMetrics(
        model="qwen3-0.6b:art", model_id=5, model_route_id=14, user_id=2
    )
    models = {5: _fake_model(5, "qwen3-0.6b")}
    route_name_by_id = {14: "qwen3-0.6b:different-adapter"}
    route_base_model_id_by_id = {14: 5}
    assert (
        _validate_usage_metric(
            metric, models, {}, {2}, route_name_by_id, route_base_model_id_by_id
        )
        is False
    )


def test_validate_usage_metric_unknown_model_id_is_rejected():
    metric = ModelUsageMetrics(model="qwen3-0.6b", model_id=999, user_id=2)
    assert _validate_usage_metric(metric, {}, {}, {2}, {}, {}) is False


def test_store_usage_metrics_loads_lora_base_model_by_id(monkeypatch):
    """LoRA metrics carry the route name (``base:adapter``) in
    ``metric.model``, which matches no Model row by name. The base model
    must be loaded by ``metric.model_id`` instead — otherwise the metric is
    dropped at the ``models.get(model_id)`` gate before the LoRA route
    matching logic ever runs. Guards against regressing to a name-only
    model query."""

    class _FakeSession:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        def get_bind(self):
            return SimpleNamespace(dialect=SimpleNamespace(name="sqlite"))

        async def commit(self):
            pass

        async def rollback(self):
            pass

        def add(self, obj):
            pass

    monkeypatch.setattr(
        "gpustack.server.metrics_collector.async_session",
        lambda bind=None: _FakeSession(),
    )

    model_query = AsyncMock(return_value=[])
    monkeypatch.setattr(Model, "all_by_fields", model_query)
    for class_path in (
        "gpustack.server.metrics_collector.ModelProvider.all_by_fields",
        "gpustack.server.metrics_collector.Principal.all_by_fields",
        "gpustack.server.metrics_collector.ApiKey.all_by_fields",
        "gpustack.server.metrics_collector.ModelRoute.all_by_fields",
        "gpustack.server.metrics_collector.Cluster.all_by_fields",
    ):
        monkeypatch.setattr(class_path, AsyncMock(return_value=[]))

    metric = ModelUsageMetrics(
        model="qwen3-0.6b:art", model_id=1, model_route_id=14, user_id=2
    )
    asyncio.run(store_usage_metrics([metric]))

    extra_conditions = model_query.call_args.kwargs["extra_conditions"]
    sql = str(
        extra_conditions[0].compile(compile_kwargs={"literal_binds": True})
    ).lower()
    # Loaded by BOTH name and id; the id branch is what rescues LoRA.
    assert "name in" in sql
    assert "id in" in sql
    assert "1" in sql


@pytest.mark.asyncio
async def test_load_mcp_servers_skips_soft_deleted_rows():
    # A soft-deleted server must not snapshot its name or owner onto a usage
    # row: the reported slug stands alone, the way a deleted model's does.
    from datetime import datetime, timezone

    from sqlalchemy.ext.asyncio import create_async_engine
    from sqlmodel import SQLModel
    from sqlmodel.ext.asyncio.session import AsyncSession

    from gpustack.schemas.mcp_servers import McpServer
    from gpustack.schemas.model_routes import AccessPolicyEnum
    from gpustack.server.metrics_collector import _load_mcp_servers

    engine = create_async_engine("sqlite+aiosqlite://")
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all, tables=[McpServer.__table__])
    async with AsyncSession(engine, expire_on_commit=False) as s:
        live = McpServer(
            name="live",
            slug="live",
            endpoint_url="https://x/mcp",
            access_policy=AccessPolicyEnum.AUTHED,
            owner_principal_id=1,
        )
        gone = McpServer(
            name="gone",
            slug="gone",
            endpoint_url="https://y/mcp",
            access_policy=AccessPolicyEnum.AUTHED,
            owner_principal_id=2,
        )
        s.add_all([live, gone])
        await s.commit()
        await s.refresh(live)
        await s.refresh(gone)
        gone.deleted_at = datetime.now(timezone.utc)
        s.add(gone)
        await s.commit()

        result = await _load_mcp_servers(s, {live.id, gone.id})
    await engine.dispose()

    assert set(result) == {live.id}
