"""Whether this server can reach its database, for the readiness probe."""

import asyncio
import logging
import time
from typing import Any, Optional, Set

from sqlalchemy import event, text
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

logger = logging.getLogger(__name__)

# Shorter than the 2s the chart's readinessProbe waits, so that an unreachable
# database is answered with a 503 rather than a probe timeout.
CHECK_TIMEOUT_SECONDS = 1.5
# /readyz takes no credentials. Reusing a recent result keeps the load on the
# database independent of how often the endpoint is requested.
RESULT_TTL_SECONDS = 1.0


class DatabaseReadiness:
    """Checks the database over a connection of its own.

    The API's connection pool is deliberately not used. Under load it can be
    exhausted while the database is fine, and reporting that as not ready would
    take busy replicas out of service together.

    Args:
        engine: Engine to connect with. It must not pool connections: the one
            connection in use is kept here between checks.
        timeout: Seconds a check may take in total.
        result_ttl: Seconds a result is reused for.
    """

    def __init__(
        self,
        engine: AsyncEngine,
        timeout: float = CHECK_TIMEOUT_SECONDS,
        result_ttl: float = RESULT_TTL_SECONDS,
    ):
        self._engine = engine
        self._timeout = timeout
        self._result_ttl = result_ttl
        self._lock = asyncio.Lock()
        self._ready: Optional[bool] = None
        self._checked_at = 0.0
        self._connection: Optional[AsyncConnection] = None
        self._driver_connection: Any = None
        # Strong references to timed-out checks that are still unwinding.
        self._abandoned: Set[asyncio.Task] = set()

    @classmethod
    def for_engine(cls, engine: AsyncEngine) -> "DatabaseReadiness":
        """Create a check that also covers connections still being set up."""
        readiness = cls(engine)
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
        """Remember the connection to close if the current check times out."""
        self._driver_connection = driver_connection

    async def check(self) -> bool:
        """Report whether the database answers a query within the timeout.

        Concurrent callers share one check.
        """
        async with self._lock:
            if (
                self._ready is None
                or time.monotonic() - self._checked_at >= self._result_ttl
            ):
                error = await self._run_check()
                self._record(error)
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
        """Query the database and return the error, or None if it answered.

        ``asyncio.wait_for`` is not a bound here: it waits for the cancelled
        query to finish, and that can block for as long as the peer stays
        silent. A check that runs out of time is abandoned instead.
        """
        connection, self._connection = self._connection, None
        task = asyncio.create_task(self._query(connection))
        try:
            done, _ = await asyncio.wait({task}, timeout=self._timeout)
        except asyncio.CancelledError:
            self._abandon(task)
            raise
        if not done:
            self._abandon(task)
            return TimeoutError()
        if task.cancelled():
            return asyncio.CancelledError()
        if task.exception() is not None:
            return task.exception()
        self._connection = task.result()
        return None

    async def _query(self, connection: Optional[AsyncConnection]) -> AsyncConnection:
        """Run a query and return the connection that answered it.

        A kept connection may have been closed by the server since the last
        check. That says nothing about the database, so a new one decides.
        """
        if connection is not None:
            try:
                await self._ping(connection)
                return connection
            except Exception as e:
                logger.debug(f"Reconnecting for the readiness check: {e}")
        connection = await self._engine.connect()
        await self._ping(connection)
        return connection

    async def _ping(self, connection: AsyncConnection) -> None:
        try:
            await connection.execute(text("SELECT 1"))
            # Do not sit in an open transaction until the next check.
            await connection.rollback()
        except BaseException:
            self._close_driver_connection()
            await connection.invalidate()
            await connection.close()
            raise

    def _abandon(self, task: asyncio.Task) -> None:
        """Let a check that ran out of time unwind on its own.

        Closing the connection makes it fail wherever it is waiting, including
        the places that cancellation does not reach.
        """

        def _on_done(t: asyncio.Task) -> None:
            self._abandoned.discard(t)
            if not t.cancelled() and t.exception() is not None:
                logger.debug(f"Abandoned readiness check failed: {t.exception()}")

        self._abandoned.add(task)
        task.add_done_callback(_on_done)
        self._close_driver_connection()
        task.cancel()

    def _close_driver_connection(self) -> None:
        """Close the connection without waiting for its peer."""
        connection, self._driver_connection = self._driver_connection, None
        if connection is None:
            return
        if hasattr(connection, "terminate"):  # asyncpg
            connection.terminate()
        else:  # asyncmy
            connection.close()
