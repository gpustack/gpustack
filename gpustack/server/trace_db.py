"""Bound database reads for Worker authentication and trace ownership checks."""

import asyncio
import logging
import re
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import AsyncIterator, Awaitable, Callable, Optional, TypeVar

import asyncpg
from cachetools import TTLCache
from sqlalchemy import event
from sqlalchemy.exc import DBAPIError, TimeoutError as PoolTimeout
from sqlalchemy.pool import PoolProxiedConnection

from gpustack.api.exceptions import (
    InternalServerErrorException,
    ServiceUnavailableException,
)
from gpustack.server import db

logger = logging.getLogger(__name__)
MAX_TRACE_UPLOADS = 16
_CHECKOUT_CANCEL_INTERVAL = 0.05
_DB_ERRORS = (
    DBAPIError,
    PoolTimeout,
    OSError,
    asyncpg.PostgresError,
    asyncpg.TargetServerAttributeNotMatched,
)
_T = TypeVar("_T")
_logged = TTLCache(maxsize=128, ttl=60)


@dataclass
class _Read:
    owner: Optional[asyncio.Task] = None
    connection: Optional[PoolProxiedConnection] = None
    aborted: bool = False
    pending_cancel: Optional[asyncio.TimerHandle] = None

    def stop_cancelling(self) -> None:
        if self.pending_cancel is not None:
            self.pending_cancel.cancel()
            self.pending_cancel = None

    def abort(self, task: asyncio.Task) -> None:
        self.aborted = True
        if self.connection is not None and self.connection.is_valid:
            _terminate(self.connection.driver_connection)
            # A policy can hold a connection while awaiting a non-DB operation.
            task.cancel()
            return

        # A ping can enter a blocking rollback after cancellation. Only
        # interrupt the wait until the pool starts disposing of the connection.
        def interrupt():
            if not task.done():
                task.cancel()
                self.pending_cancel = loop.call_later(
                    _CHECKOUT_CANCEL_INTERVAL, interrupt
                )

        loop = asyncio.get_running_loop()
        self.pending_cancel = loop.call_later(_CHECKOUT_CANCEL_INTERVAL, interrupt)


_current: ContextVar[Optional[_Read]] = ContextVar("trace_db_read", default=None)
_deadline: ContextVar[Optional[asyncio.Timeout]] = ContextVar(
    "trace_upload_deadline", default=None
)
_draining: set[asyncio.Task] = set()


def _checkout(dbapi, record, proxy: PoolProxiedConnection) -> None:
    read = _current.get()
    # An authentication hook can spawn independent tasks inheriting this context.
    if read is not None and read.owner is asyncio.current_task():
        if read.aborted:
            read.stop_cancelling()
            raise asyncio.CancelledError
        read.connection = proxy


def _terminate(driver) -> None:
    if hasattr(driver, "terminate"):
        driver.terminate()  # asyncpg.close() waits for the server
    else:
        driver.close()  # asyncmy's synchronous socket close


def _invalidate(dbapi, record, error) -> None:
    # A cancelled pool pre-ping has no checked-out proxy yet. Stop the
    # transport before the dialect tries to wait for a cancellation reply.
    read = _current.get()
    if read is not None and read.aborted and read.owner is asyncio.current_task():
        read.stop_cancelling()
        if isinstance(error, asyncio.CancelledError):
            _terminate(dbapi.driver_connection)


def _disconnect(context) -> None:
    # The local abort affects only this connection, not other pooled sessions.
    read = _current.get()
    if read is not None and read.aborted:
        context.is_disconnect = True
        context.invalidate_pool_on_disconnect = False


def _observe_trace_pool() -> None:
    """Attach once, only to engines actually serving Worker uploads."""
    if db.engine is None or db.engine.dialect.name not in ("postgresql", "mysql"):
        return
    engine = db.engine.sync_engine
    if not event.contains(engine, "checkout", _checkout):
        event.listen(engine, "checkout", _checkout)
        event.listen(engine, "invalidate", _invalidate)
        event.listen(engine, "handle_error", _disconnect)


def in_trace_upload() -> bool:
    """Return whether the current request is on the trace upload route."""
    return _deadline.get() is not None


def database_error(stage: str, error: Exception) -> ServiceUnavailableException:
    """Report safe driver metadata without formatting SQL, parameters or credentials."""
    original = getattr(error, "orig", None) or error
    cause = original.__cause__ or original
    sqlstate = getattr(cause, "sqlstate", None) or getattr(original, "sqlstate", None)
    code = getattr(cause, "errno", None)
    if isinstance(sqlstate, str) and re.fullmatch("[A-Z0-9]{5}", sqlstate):
        detail = f" sqlstate={sqlstate}"
    elif type(code) is int:
        detail = f" errno={code}"
    elif original.args and type(original.args[0]) is int:
        detail = f" errno={original.args[0]}"
    else:
        detail = ""
    key = (stage, type(cause).__name__, detail)
    if key not in _logged:
        _logged[key] = True
        logger.error("Trace database failure stage=%s cause=%s%s", *key)
    message = (
        "Trace upload timed out"
        if isinstance(error, TimeoutError)
        else "Trace ingest is unavailable"
    )
    return ServiceUnavailableException(message, log_level=logging.DEBUG)


@asynccontextmanager
async def upload_deadline(seconds: float) -> AsyncIterator[None]:
    """Distinguish an upload deadline from a client cancelling a database read."""
    async with asyncio.timeout(seconds) as deadline:
        token = _deadline.set(deadline)
        try:
            yield
        finally:
            _deadline.reset(token)


def _finished(task: asyncio.Task) -> None:
    _draining.discard(task)
    if not task.cancelled():
        task.exception()


async def read_trace_db(
    stage: str, query: Callable[[], Awaitable[_T]], *, timeout: Optional[float] = None
) -> _T:
    """Let the caller leave even when the driver stalls on cancel or rollback."""
    # Fail fast if the driver stops making progress even after a local abort.
    if len(_draining) >= MAX_TRACE_UPLOADS:
        raise ServiceUnavailableException("Trace ingest is busy")
    _observe_trace_pool()
    read = _Read()

    async def run():
        read.owner = asyncio.current_task()
        token = _current.set(read)
        try:
            return await query()
        finally:
            read.stop_cancelling()
            _current.reset(token)
            read.owner = None

    task = asyncio.create_task(run())
    task.add_done_callback(_finished)
    try:
        done, _ = await asyncio.wait([task], timeout=timeout)
        if not done:
            raise TimeoutError
        return task.result()
    except asyncio.CancelledError:
        deadline = _deadline.get()
        if deadline is not None and deadline.expired():
            raise database_error(stage, TimeoutError()) from None
        raise
    except _DB_ERRORS as exc:
        raise database_error(stage, exc) from None
    except InternalServerErrorException as exc:
        # The main API's credential resolver wraps driver errors in HTTP 500.
        # Never pass a formatted SQL exception to the HTTP error handler.
        if isinstance(exc.__context__, _DB_ERRORS):
            raise database_error(stage, exc.__context__) from None
        raise
    finally:
        if not task.done():
            _draining.add(task)
            read.abort(task)
