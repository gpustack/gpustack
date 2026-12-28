import asyncio
import time

import pytest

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
            raise ConnectionResetError("server closed the connection")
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
        self.reachable = True
        self.silent = False
        self.queries = 0
        self.connections = []
        self.readiness = None

    async def connect(self):
        if not self.reachable:
            raise ConnectionRefusedError("connect to user:secret@database failed")
        driver_connection = FakeDriverConnection()
        self.readiness.note_driver_connection(driver_connection)
        self.connections.append(FakeConnection(self, driver_connection))
        return self.connections[-1]


@pytest.fixture
def database():
    return FakeDatabase()


@pytest.fixture
def readiness(database):
    database.readiness = DatabaseReadiness(database, timeout=0.1, result_ttl=0)
    return database.readiness


@pytest.mark.asyncio
async def test_one_connection_is_kept_without_an_open_transaction(database, readiness):
    for _ in range(3):
        assert await readiness.check()

    assert len(database.connections) == 1
    assert database.connections[0].rollbacks == 3


@pytest.mark.asyncio
async def test_readiness_follows_the_database(database, readiness, caplog):
    database.reachable = False
    with caplog.at_level("INFO"):
        assert not await readiness.check()
        assert not await readiness.check()
        database.reachable = True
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
    assert database.connections[-1].driver_connection.closed.is_set()

    database.silent = False
    assert await readiness.check()


@pytest.mark.asyncio
async def test_concurrent_and_repeated_requests_share_one_query(database):
    readiness = DatabaseReadiness(database, result_ttl=60)
    database.readiness = readiness

    assert all(await asyncio.gather(*(readiness.check() for _ in range(20))))
    assert await readiness.check()
    assert database.queries == 1
