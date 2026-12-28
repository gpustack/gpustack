"""The trace deadline must retire only the connection owned by the stalled read."""

import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock

import asyncpg
import pytest
from sqlalchemy.exc import OperationalError

from gpustack.api.exceptions import ServiceUnavailableException
from gpustack.server import trace_db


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
        await disconnected.wait()
        trace_db._disconnect(context)
        raise OSError("connection closed")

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
