"""The tombstones of deleted API keys.

``DeletedApiKeyService.record`` copies a key's identity into
``deleted_api_keys`` in the caller's transaction and purges the tombstones
past their retention on every write. ``UserService.delete`` records the keys
the database cascade is about to take -- the user's own, and the ones that
name the user's principal as owner -- before the delete commits.

Every ``DELETE`` on the table names one row a plain read found, by primary
key, in ascending id order: under InnoDB's REPEATABLE READ a ``DELETE`` that
matches nothing takes a gap lock, a multi-row ``IN (...)`` over most of the
table is a scan that locks every row it passes, and the tombstone ``INSERT``
of a concurrent delete then waits on those locks.
"""

from datetime import datetime, timedelta, timezone

import pytest
import pytest_asyncio
from sqlalchemy import event
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.schemas.api_keys import ApiKey, PermissionScope
from gpustack.schemas.clusters import CloudCredential, Cluster, WorkerPool
from gpustack.schemas.deleted_api_keys import DELETED_API_KEY_RETENTION, DeletedApiKey
from gpustack.schemas.gpu_instance_persistent_volume_types import (
    GPUInstancePersistentVolumeType,
)
from gpustack.schemas.gpu_instance_persistent_volumes import (
    GPUInstancePersistentVolume,
)
from gpustack.schemas.gpu_instances import GPUInstance
from gpustack.schemas.principals import Principal, PrincipalType
from gpustack.schemas.workers import Worker
from gpustack.server.services import DeletedApiKeyService, UserService

USER_ID = 1
OTHER_USER_ID = 2
ORG_ID = 10


@pytest_asyncio.fixture
async def session():
    engine = create_async_engine("sqlite+aiosqlite://")
    async with engine.begin() as conn:
        for table in (
            Principal.__table__,
            ApiKey.__table__,
            DeletedApiKey.__table__,
            CloudCredential.__table__,
            Cluster.__table__,
            WorkerPool.__table__,
            Worker.__table__,
            GPUInstancePersistentVolumeType.__table__,
            GPUInstancePersistentVolume.__table__,
            GPUInstance.__table__,
        ):
            await conn.run_sync(table.create)
    async with AsyncSession(engine, expire_on_commit=False) as s:
        s.add(
            Principal(id=USER_ID, name="alice", kind=PrincipalType.USER, is_admin=False)
        )
        s.add(
            Principal(
                id=OTHER_USER_ID, name="bob", kind=PrincipalType.USER, is_admin=False
            )
        )
        s.add(Principal(id=ORG_ID, name="acme", kind=PrincipalType.ORG, is_admin=False))
        await s.commit()
        yield s
    await engine.dispose()


async def _key(
    session, *, name, access_key, user_id=USER_ID, owner_principal_id=ORG_ID
):
    key = ApiKey(
        name=name,
        user_id=user_id,
        owner_principal_id=owner_principal_id,
        access_key=access_key,
        hashed_secret_key=f"hash-{access_key}",
        is_custom=True,
        scope=[PermissionScope.ALL],
    )
    session.add(key)
    await session.commit()
    await session.refresh(key)
    return key


async def _tombstones(session):
    return (await session.exec(select(DeletedApiKey))).all()


async def _tombstone(session, *, id, access_key, age: timedelta):
    session.add(
        DeletedApiKey(
            id=id,
            access_key=access_key,
            name=f"old-{id}",
            is_custom=False,
            user_id=USER_ID,
            owner_principal_id=ORG_ID,
            deleted_at=datetime.now(timezone.utc).replace(tzinfo=None) - age,
        )
    )
    await session.commit()


def _identity(row):
    return (
        row.id,
        row.access_key,
        row.name,
        row.is_custom,
        row.user_id,
        row.owner_principal_id,
    )


def _statements(session):
    """The SQL statements the session's connection runs from here on, each
    with its parameters."""
    statements = []

    def _capture(connection, cursor, statement, parameters, context, executemany):
        statements.append((" ".join(statement.split()), parameters))

    event.listen(session.get_bind(), "before_cursor_execute", _capture)
    return statements


def _deletes_on(statements):
    return [
        (statement, parameters)
        for statement, parameters in statements
        if statement.upper().startswith("DELETE FROM DELETED_API_KEYS")
    ]


@pytest.mark.asyncio
async def test_record_copies_the_identity_and_stamps_the_delete_time(session):
    key = await _key(session, name="team", access_key="ak-record")

    assert await DeletedApiKeyService(session).record([key]) == 1
    await session.commit()

    (tombstone,) = await _tombstones(session)
    assert _identity(tombstone) == (key.id, "ak-record", "team", True, USER_ID, ORG_ID)
    assert tombstone.deleted_at is not None


@pytest.mark.asyncio
async def test_record_replaces_a_tombstone_under_the_same_id(session):
    """Ids are the keys' own, and a database that reuses one means the newer
    key is the one in-flight reports name."""
    await _tombstone(session, id=7, access_key="ak-old", age=timedelta(days=1))
    key = await _key(session, name="team", access_key="ak-record")
    key.id = 7

    await DeletedApiKeyService(session).record([key])
    await session.commit()

    (tombstone,) = await _tombstones(session)
    assert _identity(tombstone) == (7, "ak-record", "team", True, USER_ID, ORG_ID)


@pytest.mark.asyncio
async def test_record_deletes_nothing_when_there_is_no_tombstone_to_replace_or_purge(
    session,
):
    """The usual delete: no tombstone under the key's id and nothing past the
    retention. SQLite cannot show the gap lock, so what is asserted is that
    no ``DELETE`` reaches the table at all."""
    statements = _statements(session)
    key = await _key(session, name="team", access_key="ak-record")

    await DeletedApiKeyService(session).record([key])
    await session.commit()

    assert _deletes_on(statements) == []
    (tombstone,) = await _tombstones(session)
    assert _identity(tombstone) == (key.id, "ak-record", "team", True, USER_ID, ORG_ID)


@pytest.mark.asyncio
async def test_purge_deletes_nothing_when_no_tombstone_is_expired(session):
    await _tombstone(
        session,
        id=1,
        access_key="ak-fresh",
        age=DELETED_API_KEY_RETENTION - timedelta(days=1),
    )
    statements = _statements(session)

    assert await DeletedApiKeyService(session).purge() == 0

    assert _deletes_on(statements) == []
    assert [row.id for row in await _tombstones(session)] == [1]


@pytest.mark.asyncio
async def test_the_deletes_that_do_run_name_rows_by_primary_key_only(session):
    """A tombstone under the key's id is replaced and an expired one is purged;
    each ``DELETE`` names the ids a read found, never a range on
    ``deleted_at``."""
    key = await _key(session, name="team", access_key="ak-record")
    await _tombstone(
        session,
        id=key.id + 1000,
        access_key="ak-stale",
        age=DELETED_API_KEY_RETENTION + timedelta(days=1),
    )
    await _tombstone(session, id=key.id, access_key="ak-old", age=timedelta(days=1))
    statements = _statements(session)

    await DeletedApiKeyService(session).record([key])
    await session.commit()

    deletes = _deletes_on(statements)
    assert [parameters[0] for _, parameters in deletes] == [key.id, key.id + 1000]
    for statement, _ in deletes:
        assert "deleted_api_keys.id = ?" in statement
        assert " IN " not in statement
        assert "deleted_at" not in statement
    rows = {row.id: row for row in await _tombstones(session)}
    assert set(rows) == {key.id}
    assert rows[key.id].access_key == "ak-record"


@pytest.mark.asyncio
async def test_a_backlog_of_expired_tombstones_is_deleted_one_id_per_statement(
    session,
):
    """Everything that aged past the retention while no key was deleted goes
    in one purge. Each id gets its own ``DELETE``, an index equality, and the
    ids go in ascending order so two purges of overlapping rows lock them
    the same way round; a multi-row ``IN (...)`` over most of the table is
    planned as a scan on MySQL, and the scan locks the rows it passes."""
    for id in (5, 3, 1, 4, 2):
        await _tombstone(
            session,
            id=id,
            access_key=f"ak-stale-{id}",
            age=DELETED_API_KEY_RETENTION + timedelta(days=1),
        )
    statements = _statements(session)

    assert await DeletedApiKeyService(session).purge() == 5

    deletes = _deletes_on(statements)
    assert len(deletes) == 5
    assert [parameters[0] for _, parameters in deletes] == [1, 2, 3, 4, 5]
    for statement, _ in deletes:
        assert "deleted_api_keys.id = ?" in statement
    assert await _tombstones(session) == []


@pytest.mark.asyncio
async def test_record_purges_tombstones_past_retention_and_keeps_fresh_ones(
    session,
):
    await _tombstone(
        session,
        id=1,
        access_key="ak-stale",
        age=DELETED_API_KEY_RETENTION + timedelta(days=1),
    )
    await _tombstone(
        session,
        id=2,
        access_key="ak-fresh",
        age=DELETED_API_KEY_RETENTION - timedelta(days=1),
    )
    key = await _key(session, name="team", access_key="ak-record")

    await DeletedApiKeyService(session).record([key])
    await session.commit()

    ids = sorted(row.id for row in await _tombstones(session))
    assert ids == sorted([2, key.id])


@pytest.mark.asyncio
async def test_user_delete_tombstones_every_key_the_cascade_takes(session):
    """Both foreign keys into principals cascade: the key's user, and the
    principal it acts as -- a user's personal-scope key names the user's own
    principal as owner. Every such key is tombstoned; a colleague's key in
    the same Org is not touched. (Taking the rows is the database's cascade,
    which the migrations put on ``user_id``; a table built from the model
    lacks it, so the live rows are not what is asserted here.)"""
    own = await _key(
        session, name="own", access_key="ak-own", owner_principal_id=USER_ID
    )
    in_org = await _key(session, name="in-org", access_key="ak-in-org")
    colleague = await _key(
        session, name="colleague", access_key="ak-colleague", user_id=OTHER_USER_ID
    )
    user = await Principal.one_by_id(session, USER_ID)

    await UserService(session).delete(user)

    tombstones = {row.id: row for row in await _tombstones(session)}
    assert set(tombstones) == {own.id, in_org.id}
    assert _identity(tombstones[own.id]) == (
        own.id,
        "ak-own",
        "own",
        True,
        USER_ID,
        USER_ID,
    )
    assert _identity(tombstones[in_org.id]) == (
        in_org.id,
        "ak-in-org",
        "in-org",
        True,
        USER_ID,
        ORG_ID,
    )
    assert await Principal.one_by_id(session, USER_ID) is None
    assert (await ApiKey.one_by_id(session, colleague.id)) is not None
