import asyncio
import time

import pytest
import pytest_asyncio
from sqlalchemy.exc import OperationalError

from gpustack.server.db_readiness import DatabaseReadiness


class FakeDriverConnection:
    """Mirrors asyncpg, whose terminate() does not wait for the peer."""

    def __init__(self):
        self.closed = asyncio.Event()

    def terminate(self):
        self.closed.set()


class FakeConnection:
    def __init__(self, database, driver_connection):
        self._database = database
        self.driver_connection = driver_connection
        self.stale = False
        self.rollbacks = 0

    async def execute(self, _statement):
        self._database.queries += 1
        if self.stale:
            raise ConnectionResetError(f"server closed the connection {self.stale}")
        if self._database.silent:
            # A query to a silent peer outlasts its own cancellation and ends
            # only with the connection.
            while not self.driver_connection.closed.is_set():
                try:
                    await self.driver_connection.closed.wait()
                except asyncio.CancelledError:
                    pass
            raise ConnectionResetError("connection terminated")
        await asyncio.sleep(0)

    async def rollback(self):
        self.rollbacks += 1

    async def invalidate(self):
        pass

    async def close(self):
        pass


class FakeDatabase:
    """The database as the readiness check sees it, through its engine."""

    def __init__(self):
        self.connect_error = None
        self.connect_seconds = 0
        self.silent = False
        self.queries = 0
        self.connections = []
        self.readiness = None

    async def connect(self):
        await asyncio.sleep(self.connect_seconds)
        if self.connect_error is not None:
            raise self.connect_error
        driver_connection = FakeDriverConnection()
        self.readiness.note_driver_connection(driver_connection)
        self.connections.append(FakeConnection(self, driver_connection))
        return self.connections[-1]


@pytest_asyncio.fixture
async def database():
    database = FakeDatabase()
    yield database
    # Release attempts that are still waiting, or the event loop cannot close.
    for connection in database.connections:
        connection.driver_connection.terminate()


@pytest.fixture
def readiness(database):
    database.readiness = DatabaseReadiness(
        database, timeout=0.1, attempt_timeout=0.3, result_ttl=0
    )
    return database.readiness


@pytest.mark.asyncio
async def test_one_connection_is_kept_without_an_open_transaction(database, readiness):
    for _ in range(3):
        assert await readiness.check()

    assert len(database.connections) == 1
    assert database.connections[0].rollbacks == 3


@pytest.mark.asyncio
async def test_readiness_follows_the_database(database, readiness, caplog):
    error = ConnectionRefusedError("connect to user:secret@database failed")
    database.connect_error = error
    with caplog.at_level("INFO"):
        assert not await readiness.check()
        assert not await readiness.check()
        database.connect_error = None
        assert await readiness.check()

    # Probes repeat every few seconds, so only the transitions are logged, and
    # the driver's message stays out because it can name the database user.
    assert [record.levelname for record in caplog.records] == ["WARNING", "INFO"]
    assert "ConnectionRefusedError" in caplog.text
    assert "secret" not in caplog.text


@pytest.mark.asyncio
async def test_a_stale_kept_connection_is_replaced_within_the_check(
    database, readiness
):
    assert await readiness.check()
    database.connections[0].stale = True

    assert await readiness.check()
    assert len(database.connections) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("kept_connection", [True, False])
async def test_a_silent_database_cannot_hold_the_check(
    database, readiness, kept_connection
):
    """The bound holds even though the query ignores its cancellation."""
    if kept_connection:
        assert await readiness.check()
    database.silent = True

    started = time.monotonic()
    assert not await asyncio.wait_for(readiness.check(), timeout=5)
    assert time.monotonic() - started < 2


@pytest.mark.asyncio
async def test_an_unanswered_attempt_is_replaced(database, readiness, caplog):
    database.silent = True
    with caplog.at_level("DEBUG"):
        assert not await readiness.check()
        stuck = database.connections[0]
        await asyncio.sleep(0.3)
        database.silent = False

        assert await readiness.check()
        await asyncio.sleep(0)

    assert stuck.driver_connection.closed.is_set()
    assert len(database.connections) == 2
    assert not database.connections[1].driver_connection.closed.is_set()


@pytest.mark.asyncio
async def test_a_connection_slower_than_one_check_is_still_established(
    database, readiness
):
    """A distant database must not start over on every probe."""
    database.connect_seconds = 0.15

    assert not await readiness.check()
    assert await readiness.check()
    assert len(database.connections) == 1


@pytest.mark.asyncio
async def test_an_answer_after_the_check_keeps_the_connection(database, readiness):
    """A busy server must not give up a connection it may not get back."""
    assert await readiness.check()
    connection = database.connections[0]
    answer = asyncio.Event()

    async def answer_late(_statement):
        await answer.wait()

    connection.execute = answer_late
    assert not await readiness.check()
    answer.set()

    assert await readiness.check()
    assert database.connections == [connection]
    assert not connection.driver_connection.closed.is_set()


class PostgresError(Exception):
    def __init__(self, sqlstate):
        super().__init__("secret")
        self.sqlstate = sqlstate


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error,ready",
    [
        # Too many connections: the server answered, and connections opened
        # earlier keep working.
        (PostgresError("53300"), True),
        (OperationalError("", {}, Exception(1040, "Too many connections")), True),
        (OperationalError("", {}, Exception(1203, "max_user_connections")), True),
        # Starting up, and not reachable.
        (PostgresError("57P03"), False),
        (OperationalError("", {}, Exception(2003, "Can't connect")), False),
    ],
)
async def test_only_a_connection_limit_counts_as_an_answer(
    database, readiness, error, ready
):
    database.connect_error = error

    assert await readiness.check() is ready


@pytest.mark.asyncio
async def test_an_old_connection_does_not_vouch_for_new_ones(database):
    database.readiness = DatabaseReadiness(
        database, result_ttl=0, max_connection_age=0.05
    )
    assert await database.readiness.check()
    await asyncio.sleep(0.05)
    assert await database.readiness.check()
    assert len(database.connections) == 2

    await asyncio.sleep(0.05)
    database.connect_error = ConnectionRefusedError()
    assert not await database.readiness.check()


@pytest.mark.asyncio
async def test_an_abandoned_attempt_leaves_no_connection_behind(database, readiness):
    """Connecting can still succeed after the attempt was given up."""
    connect = database.connect
    proceed = asyncio.Event()

    async def connect_despite_cancellation():
        while not proceed.is_set():
            try:
                await proceed.wait()
            except asyncio.CancelledError:
                pass
        return await connect()

    database.connect = connect_despite_cancellation
    assert not await readiness.check()
    await asyncio.sleep(0.3)
    database.connect = connect
    assert await readiness.check()
    in_use = database.connections[0]

    proceed.set()
    while readiness._abandoned:
        await asyncio.sleep(0)
    late = database.connections[1]
    assert late.driver_connection.closed.is_set()
    assert not in_use.driver_connection.closed.is_set()


@pytest.mark.asyncio
async def test_a_caller_that_goes_away_does_not_end_the_attempt(database, readiness):
    database.connect_seconds = 0.05
    caller = asyncio.create_task(readiness.check())
    await asyncio.sleep(0.01)
    caller.cancel()
    await asyncio.gather(caller, return_exceptions=True)

    assert await readiness.check()
    assert len(database.connections) == 1


@pytest.mark.asyncio
async def test_driver_messages_are_not_logged(database, readiness, caplog):
    with caplog.at_level("DEBUG"):
        assert await readiness.check()
        database.connections[0].stale = "secret"
        database.connect_error = PostgresError("28P01")
        assert not await readiness.check()

    assert "ConnectionResetError" in caplog.text
    assert "secret" not in caplog.text


@pytest.mark.asyncio
async def test_concurrent_and_repeated_requests_share_one_query(database):
    readiness = DatabaseReadiness(database, result_ttl=60)
    database.readiness = readiness

    assert all(await asyncio.gather(*(readiness.check() for _ in range(20))))
    assert await readiness.check()
    assert database.queries == 1
