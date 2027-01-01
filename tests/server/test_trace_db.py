"""The trace deadline must retire only the connection owned by the stalled read."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import asyncpg
import pytest
from sqlalchemy.exc import OperationalError

from gpustack.api.exceptions import ServiceUnavailableException
from gpustack.server import db, trace_db


@pytest.mark.asyncio
@pytest.mark.parametrize("postgres", [True, False])
async def test_expired_read_aborts_only_its_driver_connection(postgres):
    driver = MagicMock(spec=asyncpg.Connection if postgres else ["close"])
    abort = driver.terminate if postgres else driver.close
    disconnected = asyncio.Event()
    abort.side_effect = disconnected.set
    context = SimpleNamespace(is_disconnect=False, invalidate_pool_on_disconnect=True)

    async def query():
        proxy = SimpleNamespace(is_valid=True, driver_connection=driver)
        trace_db._checkout(None, None, proxy)
        try:
            await disconnected.wait()
        finally:
            trace_db._disconnect(context)

    with pytest.raises(ServiceUnavailableException):
        await trace_db.read_trace_db("worker_auth", query, timeout=0.05)
    abort.assert_called_once_with()
    await asyncio.sleep(0)
    assert context.is_disconnect
    assert not context.invalidate_pool_on_disconnect
    # The same engine may be handling ordinary management requests.
    other = SimpleNamespace(is_disconnect=False, invalidate_pool_on_disconnect=True)
    trace_db._disconnect(other)
    assert not other.is_disconnect and other.invalidate_pool_on_disconnect


@pytest.mark.asyncio
async def test_cancelled_pool_ping_terminates_only_in_an_expired_trace_read():
    driver = MagicMock(spec=asyncpg.Connection)
    dbapi = SimpleNamespace(driver_connection=driver)
    trace_db._invalidate(dbapi, None, asyncio.CancelledError())
    driver.terminate.assert_not_called()
    released = asyncio.Event()

    async def ping():
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError as exc:
            trace_db._invalidate(dbapi, None, exc)
            released.set()
            raise

    with pytest.raises(ServiceUnavailableException):
        await trace_db.read_trace_db("worker_auth", ping, timeout=0.05)
    await asyncio.wait_for(released.wait(), 1)
    driver.terminate.assert_called_once_with()


@pytest.mark.asyncio
async def test_late_checkout_cannot_start_a_query_after_the_deadline():
    release = asyncio.Event()
    finished = asyncio.Event()
    run = MagicMock()

    async def wait_for_pool():
        try:
            await release.wait()
            trace_db._checkout(None, None, MagicMock())
            run()
        finally:
            finished.set()

    with pytest.raises(ServiceUnavailableException):
        await trace_db.read_trace_db("worker_auth", wait_for_pool, timeout=0.05)
    release.set()
    await asyncio.wait_for(finished.wait(), 1)
    run.assert_not_called()


@pytest.mark.asyncio
async def test_caller_cancellation_does_not_abort_a_returned_connection():
    driver = MagicMock(spec=asyncpg.Connection)
    checked_in = asyncio.Event()
    finished = asyncio.Event()

    async def query():
        proxy = SimpleNamespace(is_valid=True, driver_connection=driver)
        trace_db._checkout(None, None, proxy)
        proxy.is_valid = False
        checked_in.set()
        try:
            await asyncio.Event().wait()
        finally:
            finished.set()

    task = asyncio.create_task(trace_db.read_trace_db("instance_lookup", query))
    await asyncio.wait_for(checked_in.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.wait_for(finished.wait(), 1)
    driver.terminate.assert_not_called()


@pytest.mark.parametrize(
    "cause,code",
    [
        (asyncpg.InvalidPasswordError("secret"), "sqlstate=28P01"),
        (ConnectionRefusedError(111, "secret"), "errno=111"),
        (Exception(1045, "secret"), "errno=1045"),
    ],
)
def test_log_uses_only_safe_driver_metadata(cause, code, caplog, monkeypatch):
    monkeypatch.setattr(trace_db, "_logged", {})
    error = OperationalError("secret sql", ("secret parameter",), cause)
    for stage in ["worker_auth", "worker_auth", "instance_lookup"]:
        result = trace_db.database_error(stage, error)
        assert result.status_code == 503
        assert result.message == "Trace ingest is unavailable"
    assert caplog.text.count(code) == 2
    assert caplog.text.count("worker_auth") == 1
    assert caplog.text.count("instance_lookup") == 1
    assert "secret" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["ping", "late", "policy"])
async def test_stalled_read_returns_the_real_pool_slot(phase, monkeypatch):
    """Exercise the dialect's ping/rollback and the pool's checkout failure path."""
    from sqlalchemy.dialects.postgresql.asyncpg import (
        AsyncAdapt_asyncpg_connection,
        PGDialect_asyncpg,
    )
    from sqlalchemy.engine import Engine, make_url
    from sqlalchemy.ext.asyncio import AsyncEngine
    from sqlalchemy.pool import AsyncAdaptedQueuePool
    from sqlalchemy.util import greenlet_spawn

    ready = asyncio.Event()
    release = asyncio.Event()
    closed = asyncio.Event()
    late = asyncio.Event()
    dialect = PGDialect_asyncpg(dbapi=PGDialect_asyncpg.import_dbapi())

    async def ping(sql):
        assert sql == ";"
        ready.set()
        if phase == "ping":
            await release.wait()
        if phase == "late":
            await late.wait()

    async def rollback():
        if phase == "ping":
            await release.wait()

    async def close(**kwargs):
        closed.set()
        if phase == "late":
            await release.wait()

    driver = MagicMock(spec=asyncpg.Connection)
    driver.fetchrow = AsyncMock(side_effect=ping)
    driver.transaction.return_value.start = AsyncMock()
    driver.transaction.return_value.rollback = AsyncMock(side_effect=rollback)
    driver.is_closed.return_value = False
    driver.close = AsyncMock(side_effect=close)
    pool = AsyncAdaptedQueuePool(
        lambda: AsyncAdapt_asyncpg_connection(dialect.dbapi, driver),
        dialect=dialect,
        pool_size=1,
        max_overflow=0,
        pre_ping=True,
        timeout=0.2,
    )
    engine = AsyncEngine(Engine(pool, dialect, make_url("postgresql+asyncpg://")))
    monkeypatch.setattr(db, "engine", engine)
    first = await greenlet_spawn(pool.connect)
    await greenlet_spawn(first.close)

    async def read():
        connection = await greenlet_spawn(pool.connect)
        try:
            assert phase == "policy"
            await release.wait()
        finally:
            await greenlet_spawn(connection.close)

    try:
        task = asyncio.create_task(
            trace_db.read_trace_db("worker_auth", read, timeout=0.08)
        )
        await asyncio.wait_for(ready.wait(), 1)
        with pytest.raises(ServiceUnavailableException):
            await task
        late.set()
        if phase == "late":
            await asyncio.wait_for(closed.wait(), 1)
            await asyncio.sleep(0.1)
            release.set()
        async with asyncio.timeout(0.6):
            while pool.checkedout():
                await asyncio.sleep(0.01)
        driver.terminate.assert_called()
        retry = await greenlet_spawn(pool.connect)
        await greenlet_spawn(retry.close)
        assert pool.checkedout() == 0
    finally:
        late.set()
        release.set()
        await asyncio.sleep(0)
        await engine.dispose()


@pytest.mark.asyncio
async def test_expiring_parent_leaves_child_policy_connection_alone():
    parent, child = MagicMock(), MagicMock()

    async def nested():
        trace_db._checkout(
            None, None, SimpleNamespace(is_valid=True, driver_connection=child)
        )

    async def policy():
        trace_db._checkout(
            None, None, SimpleNamespace(is_valid=True, driver_connection=parent)
        )
        await asyncio.create_task(nested())
        await asyncio.Event().wait()

    with pytest.raises(ServiceUnavailableException):
        await trace_db.read_trace_db("worker_auth", policy, timeout=0.05)
    parent.terminate.assert_called_once()
    child.terminate.assert_not_called()


@pytest.mark.asyncio
async def test_full_cleanup_budget_rejects_work_until_a_read_finishes(monkeypatch):

    monkeypatch.setattr(trace_db, "MAX_TRACE_UPLOADS", 1)
    monkeypatch.setattr(trace_db, "_draining", set())
    release = asyncio.Event()
    retry = AsyncMock(return_value=True)

    async def policy():
        await release.wait()

    try:
        with pytest.raises(ServiceUnavailableException):
            await trace_db.read_trace_db("worker_auth", policy, timeout=0.05)
        with pytest.raises(ServiceUnavailableException, match="busy"):
            await trace_db.read_trace_db("worker_auth", retry)
        retry.assert_not_called()
    finally:
        release.set()
        await asyncio.gather(*trace_db._draining, return_exceptions=True)
    assert await trace_db.read_trace_db("worker_auth", retry)


@pytest.mark.asyncio
async def test_failover_without_matching_primary_is_retryable(caplog):
    async def no_primary():
        raise asyncpg.TargetServerAttributeNotMatched("private target")

    with pytest.raises(ServiceUnavailableException):
        await trace_db.read_trace_db("worker_auth", no_primary)
    assert "TargetServerAttributeNotMatched" in caplog.text
    assert "private target" not in caplog.text
