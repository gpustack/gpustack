"""Whether this server can reach its database, for the readiness probe."""

import asyncio
import logging
import time
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Optional, Set

from sqlalchemy import event, text
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

logger = logging.getLogger(__name__)

# How long a check waits for an answer. Shorter than the 2s the chart's
# readinessProbe waits, so that an unreachable database is answered with a 503
# rather than a probe timeout.
CHECK_TIMEOUT_SECONDS = 1.5
# How long an attempt may go on in the background after its check gave up.
# Opening a connection takes some twenty round trips, which a distant database
# does not finish within one check. Shorter than the chart's 10s probe period,
# so that a probe never waits for an attempt the previous one started.
ATTEMPT_TIMEOUT_SECONDS = 8.0
# /readyz takes no credentials. Reusing a recent result keeps the load on the
# database independent of how often the endpoint is requested.
RESULT_TTL_SECONDS = 1.0

# "Too many connections" in its variants: for the server, a database or a user.
CONNECTION_LIMIT_SQLSTATE = "53300"
CONNECTION_LIMIT_MYSQL_CODES = {1040, 1203, 1226}


def is_connection_limit_error(error: BaseException) -> bool:
    """Report whether the server refused a connection only for lack of a slot."""
    # The drivers' own errors reach the caller bare or wrapped by SQLAlchemy.
    for candidate in (error, getattr(error, "orig", None), error.__cause__):
        if getattr(candidate, "sqlstate", None) == CONNECTION_LIMIT_SQLSTATE:
            return True
        args = getattr(candidate, "args", None)
        code = args[0] if args else None
        if isinstance(code, int) and code in CONNECTION_LIMIT_MYSQL_CODES:
            return True
    return False


@dataclass
class _Connection:
    """The connection kept between checks."""

    connection: AsyncConnection
    driver_connection: Any
    opened_at: float


class _Attempt:
    """One try at getting an answer from the database."""

    def __init__(self) -> None:
        self.task: Optional[asyncio.Task] = None
        self.started_at = time.monotonic()
        # What to close when the attempt is abandoned.
        self.driver_connection: Any = None


# Set inside an attempt's task, for the connect listener to find the attempt.
_current_attempt: ContextVar[Optional[_Attempt]] = ContextVar(
    "database_readiness_attempt", default=None
)


class DatabaseReadiness:
    """Checks the database over a connection of its own.

    The API's connection pool is deliberately not used. Under load it can be
    exhausted while the database is fine, and reporting that as not ready would
    take busy replicas out of service together. For the same reason a server
    that refuses the connection only because it has too many counts as
    reachable.

    Args:
        engine: Engine to connect with. It must not pool connections: the one
            connection in use is kept here between checks.
        timeout: Seconds a check waits for an answer.
        attempt_timeout: Seconds after which an unanswered attempt is given up.
        result_ttl: Seconds a result is reused for.
        max_connection_age: Seconds after which the kept connection is replaced,
            or None to keep it. An open connection can outlive the ability to
            open new ones, which the API's pool needs.
    """

    def __init__(
        self,
        engine: AsyncEngine,
        timeout: float = CHECK_TIMEOUT_SECONDS,
        attempt_timeout: float = ATTEMPT_TIMEOUT_SECONDS,
        result_ttl: float = RESULT_TTL_SECONDS,
        max_connection_age: Optional[float] = None,
    ):
        self._engine = engine
        self._timeout = timeout
        self._attempt_timeout = attempt_timeout
        self._result_ttl = result_ttl
        self._max_connection_age = max_connection_age
        self._lock = asyncio.Lock()
        self._ready: Optional[bool] = None
        self._checked_at = 0.0
        self._kept: Optional[_Connection] = None
        self._attempt: Optional[_Attempt] = None
        # Strong references to abandoned attempts that are still unwinding.
        self._abandoned: Set[asyncio.Task] = set()

    @classmethod
    def for_engine(
        cls, engine: AsyncEngine, max_connection_age: Optional[float] = None
    ) -> "DatabaseReadiness":
        """Create a check that also covers connections still being set up."""
        readiness = cls(engine, max_connection_age=max_connection_age)
        # First in line, because the listeners after it already query the
        # server and can get stuck doing so.
        event.listen(
            engine.sync_engine,
            "connect",
            lambda connection, _record: readiness.note_driver_connection(
                connection.driver_connection
            ),
            insert=True,
        )
        return readiness

    def note_driver_connection(self, driver_connection: Any) -> None:
        """Remember what to close should the current attempt be abandoned."""
        attempt = _current_attempt.get()
        if attempt is not None:
            attempt.driver_connection = driver_connection

    def start(self) -> None:
        """Open the connection ahead of the first check, without waiting."""
        if self._attempt is None:
            self._attempt = self._start_attempt()

    async def check(self) -> bool:
        """Report whether the database answered within the timeout.

        Concurrent callers share one attempt, and a caller that goes away does
        not end it.
        """
        async with self._lock:
            if (
                self._ready is None
                or time.monotonic() - self._checked_at >= self._result_ttl
            ):
                self._record(await self._run_check())
            return bool(self._ready)

    def _record(self, error: Optional[BaseException]) -> None:
        ready = error is None
        if not ready and self._ready is not False:
            # Driver messages can contain connection details.
            logger.warning(
                "Database is unreachable (%s); reporting this server as not ready.",
                type(error).__name__,
            )
        elif ready and self._ready is False:
            logger.info("Database is reachable again; reporting this server as ready.")
        self._ready = ready
        self._checked_at = time.monotonic()

    async def _run_check(self) -> Optional[BaseException]:
        """Wait for an answer and return the error, or None if there was one.

        ``asyncio.wait_for`` is not a bound here: it cancels the query and waits
        for it to finish, and that can block for as long as the peer stays
        silent.
        """
        attempt = self._attempt
        if attempt is not None and attempt.task.done():
            # It ended after its check had given up. The result is outdated by
            # now, but a connection it opened is worth keeping.
            self._finish(attempt)
            attempt = None
        elif (
            attempt is not None
            and time.monotonic() - attempt.started_at >= self._attempt_timeout
        ):
            self._abandon(attempt)
            attempt = None
        if attempt is None:
            attempt = self._attempt = self._start_attempt()
        done, _ = await asyncio.wait({attempt.task}, timeout=self._timeout)
        if not done:
            return TimeoutError()
        return self._finish(attempt)

    def _start_attempt(self) -> _Attempt:
        attempt = _Attempt()
        kept, self._kept = self._kept, None
        token = _current_attempt.set(attempt)
        try:
            attempt.task = asyncio.create_task(self._query(attempt, kept))
        finally:
            _current_attempt.reset(token)
        return attempt

    def _finish(self, attempt: _Attempt) -> Optional[BaseException]:
        """Take over the connection of a completed attempt, or its error."""
        self._attempt = None
        if attempt.task.cancelled():
            return asyncio.CancelledError()
        error = attempt.task.exception()
        if error is None:
            self._kept = attempt.task.result()
        elif is_connection_limit_error(error):
            logger.debug("The database has no connection left for the readiness check.")
            return None
        return error

    async def _query(
        self, attempt: _Attempt, kept: Optional[_Connection]
    ) -> _Connection:
        """Get an answer and return the connection that gave it.

        A kept connection may have been closed by the server since the last
        check. That says nothing about the database, so a new one decides.
        """
        if kept is not None:
            attempt.driver_connection = kept.driver_connection
            try:
                if not self._is_expired(kept):
                    await self._ping(attempt, kept.connection)
                    return kept
                await kept.connection.close()
            except Exception as e:
                if attempt.task in self._abandoned:
                    raise
                logger.debug(
                    "Reconnecting for the readiness check (%s)", type(e).__name__
                )
        attempt.driver_connection = None
        connection = await self._engine.connect()
        opened = _Connection(connection, attempt.driver_connection, time.monotonic())
        await self._ping(attempt, connection)
        return opened

    def _is_expired(self, kept: _Connection) -> bool:
        return (
            self._max_connection_age is not None
            and time.monotonic() - kept.opened_at >= self._max_connection_age
        )

    async def _ping(self, attempt: _Attempt, connection: AsyncConnection) -> None:
        try:
            await connection.execute(text("SELECT 1"))
            # Do not sit in an open transaction until the next check.
            await connection.rollback()
        except BaseException:
            _close_without_waiting(attempt.driver_connection)
            await connection.invalidate()
            await connection.close()
            raise

    def _abandon(self, attempt: _Attempt) -> None:
        """Let an attempt that ran out of time unwind on its own.

        Closing the connection makes it fail wherever it is waiting, including
        the places that cancellation does not reach.
        """

        def _on_done(task: asyncio.Task) -> None:
            self._abandoned.discard(task)
            if task.cancelled():
                return
            error = task.exception()
            if error is None:
                # It connected after all, and nobody is left to use it.
                _close_without_waiting(task.result().driver_connection)
            else:
                logger.debug(
                    "Abandoned readiness check failed (%s)", type(error).__name__
                )

        self._attempt = None
        self._abandoned.add(attempt.task)
        attempt.task.add_done_callback(_on_done)
        _close_without_waiting(attempt.driver_connection)
        attempt.task.cancel()


def _close_without_waiting(driver_connection: Any) -> None:
    """Close a driver connection without a goodbye its peer may never answer."""
    if driver_connection is None:
        return
    if hasattr(driver_connection, "terminate"):  # asyncpg
        driver_connection.terminate()
    else:  # asyncmy
        driver_connection.close()
