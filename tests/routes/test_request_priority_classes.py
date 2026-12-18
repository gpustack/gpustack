"""The request priority classes: seeded, listed, edited within their rules.

Four things carry the weight. The built-in classes are rows the server seeds
at startup, idempotently, and they keep their name and value whatever an
admin sends. A name and a value each belong to one class, and a second row
taking either is refused with the class that got there first. A class of the
operator's own is a row like any other, editable and deletable. And the list
reads most urgent first, the order a set of classes is read in.
"""

import pytest
import pytest_asyncio
from pydantic import ValidationError
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import (
    AlreadyExistsException,
    ConflictException,
    InvalidException,
    NotFoundException,
)
from gpustack.routes import request_priority_classes as routes
from gpustack.schemas.api_keys import ApiKey
from gpustack.schemas.principals import (
    REQUEST_PRIORITY_MAX,
    REQUEST_PRIORITY_MIN,
    Principal,
    PrincipalType,
)
from gpustack.schemas.request_priority_classes import (
    REQUEST_PRIORITY_BUILTIN_CLASSES,
    _has_column,
    RequestPriorityClass,
    RequestPriorityClassListParams,
    RequestPriorityClassUpdate,
    make_default_request_priority_class,
    sync_builtin_request_priority_classes,
)


@pytest_asyncio.fixture
async def session():
    engine = create_async_engine("sqlite+aiosqlite://")
    async with engine.begin() as conn:
        # The callers a class is refused deletion over, beside the classes.
        await conn.run_sync(RequestPriorityClass.__table__.create)
        await conn.run_sync(Principal.__table__.create)
        await conn.run_sync(ApiKey.__table__.create)
    async with AsyncSession(engine, expire_on_commit=False) as s:
        yield s
    await engine.dispose()


@pytest_asyncio.fixture
async def seeded(session):
    await sync_builtin_request_priority_classes(session)
    return session


async def _names(session, order_by=None):
    page = await routes.get_request_priority_classes(
        session, RequestPriorityClassListParams(sort_by=order_by)
    )
    return [(row.name, row.value, row.builtin) for row in page.items]


@pytest.mark.asyncio
async def test_the_built_in_classes_are_seeded_once_and_stay(session):
    rows = await sync_builtin_request_priority_classes(session)
    assert {row.name: row.value for row in rows} == REQUEST_PRIORITY_BUILTIN_CLASSES
    assert all(row.builtin for row in rows)
    assert REQUEST_PRIORITY_BUILTIN_CLASSES == {
        "urgent": 40,
        "elevated": 20,
        "baseline": 0,
        "deferred": -20,
    }

    # Again: nothing added, and a description an admin wrote is left alone.
    high = await RequestPriorityClass.one_by_field(session, "name", "elevated")
    high.description = "Latency-sensitive callers"
    await session.commit()
    rows = await sync_builtin_request_priority_classes(session)
    assert len(rows) == len(REQUEST_PRIORITY_BUILTIN_CLASSES)
    again = await RequestPriorityClass.one_by_field(session, "name", "elevated")
    assert again.description == "Latency-sensitive callers"


@pytest.mark.asyncio
async def test_a_class_that_took_a_built_in_name_is_adopted(session):
    session.add(RequestPriorityClass(name="elevated", value=20, builtin=False))
    await session.commit()

    rows = await sync_builtin_request_priority_classes(session)

    elevated = next(row for row in rows if row.name == "elevated")
    assert elevated.builtin
    assert len(rows) == len(REQUEST_PRIORITY_BUILTIN_CLASSES)


@pytest.mark.asyncio
async def test_upgraded_users_are_settled_on_the_default_once(session):
    """A database upgraded from before the feature carries no number to
    convert and no user naming a class: the next start settles its users on
    the default, rather than leaving the upgrade-era users classless while
    only new users are given one. Afterwards a NULL is the administrator's
    doing, and survives every later start."""
    await sync_builtin_request_priority_classes(session)
    default = await RequestPriorityClass.one_by_field(session, "name", "baseline")
    session.add_all(
        [
            Principal(name="alice", kind=PrincipalType.USER),
            Principal(name="bob", kind=PrincipalType.USER),
        ]
    )
    await session.commit()

    await sync_builtin_request_priority_classes(session)

    for name in ("alice", "bob"):
        user = await Principal.one_by_field(session, "name", name)
        assert user.request_priority_class_id == default.id

    # An administrator clears one: the signature of a settled database --
    # a user naming a class -- now holds the next starts off.
    bob = await Principal.one_by_field(session, "name", "bob")
    bob.request_priority_class_id = None
    await session.commit()

    await sync_builtin_request_priority_classes(session)

    bob = await Principal.one_by_field(session, "name", "bob")
    assert bob.request_priority_class_id is None
    alice = await Principal.one_by_field(session, "name", "alice")
    assert alice.request_priority_class_id == default.id


@pytest.mark.asyncio
async def test_a_seed_racing_another_startup_is_retried(session, monkeypatch):
    """Two servers seed a fresh table at once and the unique indexes pick a
    loser: the loser's second pass reads the winner's rows as already seeded
    and startup carries on, rather than failing on rows it was itself about
    to add."""
    from gpustack.schemas import request_priority_classes as module

    calls = []
    once = module._sync_builtin_request_priority_classes_once

    async def racing(s):
        calls.append(1)
        if len(calls) == 1:
            # Where the other startup's commit landed: the rows this pass
            # was about to write, then the constraint it collides with.
            for name, value in REQUEST_PRIORITY_BUILTIN_CLASSES.items():
                s.add(RequestPriorityClass(name=name, value=value, builtin=True))
            await s.flush()
            raise IntegrityError("INSERT INTO request_priority_classes", None, None)
        return await once(s)

    monkeypatch.setattr(module, "_sync_builtin_request_priority_classes_once", racing)

    rows = await sync_builtin_request_priority_classes(session)

    assert len(calls) == 2
    assert {row.name: row.value for row in rows} == REQUEST_PRIORITY_BUILTIN_CLASSES
    # One row per class, not a doubled set from the two passes.
    stored = (await session.exec(select(RequestPriorityClass))).all()
    assert len(stored) == len(REQUEST_PRIORITY_BUILTIN_CLASSES)


@pytest.mark.asyncio
async def test_a_built_in_name_taken_over_is_not_doubled_by_adoption(session):
    """A database from an earlier build still holds the built-in under its
    old name while an operator has meanwhile written a class of their own
    under the current one. Renaming is blocked and the operator's row stays
    the operator's -- promoting it would put two built-in rows in one slot
    and read the operator's arbitrary value as the built-in's. The built-in
    keeps its old name until the operator moves off the collision."""
    session.add(RequestPriorityClass(name="critical", value=40, builtin=True))
    session.add(RequestPriorityClass(name="urgent", value=5, builtin=False))
    await session.commit()

    rows = await sync_builtin_request_priority_classes(session)

    by_name = {row.name: row for row in rows}
    assert by_name["critical"].builtin
    assert by_name["critical"].value == 40
    assert not by_name["urgent"].builtin
    assert by_name["urgent"].value == 5
    # The slots with nothing in their way are seeded and adopted as usual.
    assert all(
        by_name[name].builtin and by_name[name].value == value
        for name, value in REQUEST_PRIORITY_BUILTIN_CLASSES.items()
        if name != "urgent"
    )

    # Again: stable, with no second promotion.
    rows = await sync_builtin_request_priority_classes(session)
    again = {row.name: row for row in rows}
    assert not again["urgent"].builtin and again["critical"].builtin


@pytest.mark.asyncio
async def test_a_built_in_class_under_its_earlier_name_is_renamed_in_place(session):
    # What a database seeded by an earlier build holds: the old names, a
    # description an admin wrote, the default on the anchor, and a grant.
    old = {
        "critical": 40,
        "high": 20,
        "normal": 0,
        "low": -20,
        "batch": -40,
    }
    for name, value in old.items():
        session.add(RequestPriorityClass(name=name, value=value, builtin=True))
    await session.commit()
    normal = await RequestPriorityClass.one_by_field(session, "name", "normal")
    normal.is_default = True
    high = await RequestPriorityClass.one_by_field(session, "name", "high")
    high.description = "Latency-sensitive callers"
    principal = Principal(
        name="alice", kind=PrincipalType.USER, request_priority_class_id=normal.id
    )
    session.add(principal)
    await session.commit()
    normal_id, high_id = normal.id, high.id

    rows = await sync_builtin_request_priority_classes(session)

    assert {row.name: row.value for row in rows} == REQUEST_PRIORITY_BUILTIN_CLASSES
    assert all(row.builtin for row in rows)
    # The same rows, not new ones: the grant, the description and the default
    # all stay where they were.
    baseline = await RequestPriorityClass.one_by_id(session, normal_id)
    assert (baseline.name, baseline.is_default) == ("baseline", True)
    elevated = await RequestPriorityClass.one_by_id(session, high_id)
    assert (elevated.name, elevated.description) == (
        "elevated",
        "Latency-sensitive callers",
    )
    await session.refresh(principal)
    assert principal.request_priority_class_id == normal_id


@pytest.mark.asyncio
async def test_an_operators_class_that_merely_shares_an_old_name_stays_theirs(
    session,
):
    # Not the built-in's value: the old spelling is theirs, and the built-in
    # is seeded beside it.
    session.add(RequestPriorityClass(name="high", value=15, builtin=False))
    await session.commit()

    rows = await sync_builtin_request_priority_classes(session)

    theirs = next(row for row in rows if row.name == "high")
    assert (theirs.value, theirs.builtin) == (15, False)
    assert ("elevated", 20, True) in [(r.name, r.value, r.builtin) for r in rows]


@pytest.mark.asyncio
async def test_a_retired_built_in_nothing_names_goes_even_as_the_default(session):
    # What a database seeded when ``batch`` was built in holds: the row,
    # and an administrator's choice of it as the default.
    session.add(RequestPriorityClass(name="batch", value=-40, builtin=True))
    await session.commit()
    batch = await RequestPriorityClass.one_by_field(session, "name", "batch")
    batch.is_default = True
    await session.commit()

    rows = await sync_builtin_request_priority_classes(session)

    assert {row.name: row.value for row in rows} == REQUEST_PRIORITY_BUILTIN_CLASSES
    assert await RequestPriorityClass.one_by_field(session, "name", "batch") is None
    # The default did not go with it: the anchor is the default again.
    default = await RequestPriorityClass.one_by_field(session, "name", "baseline")
    assert default.is_default


@pytest.mark.asyncio
async def test_a_retired_built_in_a_grant_still_names_becomes_the_operators(
    session,
):
    session.add(RequestPriorityClass(name="batch", value=-40, builtin=True))
    await session.commit()
    batch = await RequestPriorityClass.one_by_field(session, "name", "batch")
    session.add(
        ApiKey(
            name="nightly",
            access_key="ak",
            hashed_secret_key="h",
            user_id=1,
            request_priority_class_id=batch.id,
        )
    )
    session.add(
        Principal(
            name="bob", kind=PrincipalType.USER, request_priority_class_id=batch.id
        )
    )
    await session.commit()
    batch_id = batch.id

    rows = await sync_builtin_request_priority_classes(session)

    kept = next(row for row in rows if row.name == "batch")
    # Still there, and now a row the administrator can rename, re-value or
    # delete -- which is what moving the callers off it needs.
    assert (kept.id, kept.value, kept.builtin) == (batch_id, -40, False)
    assert len(rows) == len(REQUEST_PRIORITY_BUILTIN_CLASSES) + 1
    key = (await session.exec(select(ApiKey))).one()
    assert key.request_priority_class_id == batch_id
    bob = (await session.exec(select(Principal))).one()
    assert bob.request_priority_class_id == batch_id


@pytest.mark.asyncio
async def test_an_operators_class_under_a_retired_name_is_not_touched(session):
    session.add(RequestPriorityClass(name="batch", value=-40, builtin=False))
    await session.commit()

    rows = await sync_builtin_request_priority_classes(session)

    theirs = next(row for row in rows if row.name == "batch")
    assert (theirs.value, theirs.builtin) == (-40, False)


@pytest.mark.asyncio
async def test_a_legacy_number_is_converted_once_and_the_column_goes(session):
    # What a database seeded by an earlier build of this release holds: the
    # priority as a plain number, which no class names yet.
    for table in ("principals", "api_keys"):
        await session.execute(
            text(f"ALTER TABLE {table} ADD COLUMN request_priority INTEGER")
        )
    session.add(
        Principal(
            name="carol",
            kind=PrincipalType.USER,
            request_priority_policy="DECREASE_ONLY",
        )
    )
    session.add(
        Principal(
            name="dan",
            kind=PrincipalType.USER,
            request_priority_policy="DECREASE_ONLY",
        )
    )
    await session.commit()
    await session.execute(
        text("UPDATE principals SET request_priority = 40 WHERE name = 'carol'")
    )
    await session.commit()

    rows = await sync_builtin_request_priority_classes(session)

    urgent = next(row for row in rows if row.name == "urgent")
    baseline = next(row for row in rows if row.name == "baseline")
    carol = await Principal.one_by_field(session, "name", "carol")
    dan = await Principal.one_by_field(session, "name", "dan")
    assert carol.request_priority_class_id == urgent.id
    assert dan.request_priority_class_id == baseline.id
    for table in ("principals", "api_keys"):
        assert not await _has_column(session, table, "request_priority")

    # An administrator clears Dan's class -- no class, no priority -- and
    # the next start leaves that alone rather than handing the default back.
    dan.request_priority_class_id = None
    session.add(dan)
    await session.commit()
    await sync_builtin_request_priority_classes(session)
    await session.refresh(dan)
    assert dan.request_priority_class_id is None


@pytest.mark.asyncio
async def test_a_database_without_the_legacy_number_settles_its_users(session):
    seeded = await sync_builtin_request_priority_classes(session)
    baseline = next(row for row in seeded if row.name == "baseline")
    session.add(
        Principal(
            name="erin",
            kind=PrincipalType.USER,
            request_priority_policy="DECREASE_ONLY",
        )
    )
    await session.commit()

    # The upgrade path from before the feature carries no numbers to convert,
    # which is no reason to leave its users without the default: the next
    # start settles them, and the start after that reads the settled class
    # and stays its hands off.
    await sync_builtin_request_priority_classes(session)
    erin = await Principal.one_by_field(session, "name", "erin")
    await session.refresh(erin)
    assert erin.request_priority_class_id == baseline.id
    assert baseline.is_default

    # The signature is "no user names a class at all". With erin as the
    # only user, clearing her reads as unsettled again and the next start
    # settles her; a database where anyone keeps a class is what holds the
    # clears of the rest off.
    erin.request_priority_class_id = None
    session.add(erin)
    await session.commit()
    await sync_builtin_request_priority_classes(session)
    erin = await Principal.one_by_field(session, "name", "erin")
    await session.refresh(erin)
    assert erin.request_priority_class_id == baseline.id


@pytest.mark.asyncio
async def test_the_list_reads_most_urgent_first(seeded):
    assert await _names(seeded) == [
        ("urgent", 40, True),
        ("elevated", 20, True),
        ("baseline", 0, True),
        ("deferred", -20, True),
    ]
    # And by name when asked.
    assert [name for name, _, _ in await _names(seeded, order_by="name")] == [
        "baseline",
        "deferred",
        "elevated",
        "urgent",
    ]


@pytest.mark.asyncio
async def test_a_class_of_the_operators_own_is_created_and_listed_with_the_rest(seeded):
    created = await routes.create_request_priority_class(
        seeded, RequestPriorityClassUpdate(name="realtime", value=60)
    )

    assert created.builtin is False
    assert (await _names(seeded))[:1] == [("realtime", 60, False)]
    assert (
        await routes.get_request_priority_class(seeded, created.id)
    ).name == "realtime"


@pytest.mark.parametrize(
    "body, message",
    [
        (
            RequestPriorityClassUpdate(name="elevated", value=20),
            "'elevated' already exists",
        ),
        (
            RequestPriorityClassUpdate(name="elevated", value=5),
            "'elevated' already exists",
        ),
        (
            RequestPriorityClassUpdate(name="realtime", value=20),
            "'elevated' already has the value 20",
        ),
        (RequestPriorityClassUpdate(name="Realtime", value=60), "lowercase letter"),
        (RequestPriorityClassUpdate(name="realtime!", value=60), "lowercase letter"),
    ],
)
@pytest.mark.asyncio
async def test_a_class_that_takes_a_name_or_a_value_is_refused_with_the_holder(
    seeded, body, message
):
    with pytest.raises((AlreadyExistsException, InvalidException)) as raised:
        await routes.create_request_priority_class(seeded, body)
    assert message in raised.value.message


def test_the_value_is_bounded_before_any_route_sees_it():
    with pytest.raises(ValidationError):
        RequestPriorityClassUpdate(name="realtime", value=101)
    with pytest.raises(ValidationError):
        RequestPriorityClassUpdate(name="realtime", value=-101)


@pytest.mark.asyncio
async def test_a_built_in_class_keeps_its_name_and_may_be_revalued(seeded):
    elevated = await RequestPriorityClass.one_by_field(seeded, "name", "elevated")

    with pytest.raises(InvalidException) as raised:
        await routes.update_request_priority_class(
            seeded, elevated.id, RequestPriorityClassUpdate(name="raised", value=20)
        )
    assert "cannot be renamed" in raised.value.message

    with pytest.raises(InvalidException) as raised:
        await routes.delete_request_priority_class(seeded, elevated.id)
    assert "cannot be deleted" in raised.value.message

    # Its value and description are the operator's to write, to the full
    # range, and the name is what stays.
    updated = await routes.update_request_priority_class(
        seeded,
        elevated.id,
        RequestPriorityClassUpdate(
            name="elevated", value=35, description="Latency-sensitive callers"
        ),
    )
    assert (updated.name, updated.value, updated.builtin) == ("elevated", 35, True)
    assert updated.description == "Latency-sensitive callers"

    for edge in (REQUEST_PRIORITY_MIN, REQUEST_PRIORITY_MAX):
        updated = await routes.update_request_priority_class(
            seeded, elevated.id, RequestPriorityClassUpdate(name="elevated", value=edge)
        )
        assert updated.value == edge

    # Re-valuing onto another class's value is refused as for any class.
    with pytest.raises(AlreadyExistsException):
        await routes.update_request_priority_class(
            seeded, elevated.id, RequestPriorityClassUpdate(name="elevated", value=40)
        )


@pytest.mark.parametrize("value", [REQUEST_PRIORITY_MIN - 1, REQUEST_PRIORITY_MAX + 1])
def test_an_update_out_of_range_is_refused_by_the_model(value):
    with pytest.raises(ValidationError):
        RequestPriorityClassUpdate(name="elevated", value=value)


@pytest.mark.asyncio
async def test_a_class_of_the_operators_own_is_edited_and_deleted(seeded):
    created = await routes.create_request_priority_class(
        seeded, RequestPriorityClassUpdate(name="realtime", value=60)
    )

    renamed = await routes.update_request_priority_class(
        seeded, created.id, RequestPriorityClassUpdate(name="pressing", value=55)
    )
    assert (renamed.name, renamed.value) == ("pressing", 55)

    # Re-valuing onto another class's value is refused like creating it.
    with pytest.raises(AlreadyExistsException) as raised:
        await routes.update_request_priority_class(
            seeded, created.id, RequestPriorityClassUpdate(name="pressing", value=20)
        )
    assert "'elevated' already has the value 20" in raised.value.message

    await routes.delete_request_priority_class(seeded, created.id)
    with pytest.raises(NotFoundException):
        await routes.get_request_priority_class(seeded, created.id)
    # The built-in classes are untouched by any of it.
    assert len((await seeded.exec(select(RequestPriorityClass))).all()) == len(
        REQUEST_PRIORITY_BUILTIN_CLASSES
    )


@pytest.mark.asyncio
async def test_a_class_in_use_is_refused_deletion_and_names_who_uses_it(seeded):
    realtime = await routes.create_request_priority_class(
        seeded, RequestPriorityClassUpdate(name="realtime", value=45)
    )
    user = Principal(
        kind=PrincipalType.USER,
        name="alice",
        is_active=True,
        request_priority_class_id=realtime.id,
    )
    seeded.add(user)
    key = ApiKey(
        name="k",
        access_key="ak",
        hashed_secret_key="h",
        user_id=1,
        request_priority_class_id=realtime.id,
    )
    seeded.add(key)
    await seeded.commit()

    with pytest.raises(ConflictException) as raised:
        await routes.delete_request_priority_class(seeded, realtime.id)
    assert "in use by 1 user(s) and 1 API key(s)" in raised.value.message

    # Reassigned, the class may go.
    user.request_priority_class_id = None
    key.request_priority_class_id = None
    await seeded.commit()
    await routes.delete_request_priority_class(seeded, realtime.id)
    assert await RequestPriorityClass.one_by_id(seeded, realtime.id) is None


@pytest.mark.asyncio
async def test_a_user_without_a_class_is_given_the_baseline(session):
    """What a new user is given, settled once at startup for the users a
    deployment upgraded from an earlier build already had -- and never
    twice: a class an administrator chose, or cleared, stays."""
    await session.execute(
        text("ALTER TABLE principals ADD COLUMN request_priority INTEGER")
    )
    alice = Principal(kind=PrincipalType.USER, name="alice", is_active=True)
    bob = Principal(
        kind=PrincipalType.USER,
        name="bob",
        is_active=True,
        request_priority_class_id=999,
    )
    org = Principal(kind=PrincipalType.ORG, name="acme", is_active=True)
    session.add_all([alice, bob, org])
    await session.commit()

    await sync_builtin_request_priority_classes(session)

    normal = await RequestPriorityClass.one_by_field(session, "name", "baseline")
    elevated = await RequestPriorityClass.one_by_field(session, "name", "elevated")

    # The sync writes in SQL, so the objects already in the session have to
    # be loaded again to see it.
    async def shows(user):
        await session.refresh(user)
        return user.request_priority_class_id

    assert await shows(alice) == normal.id
    assert await shows(bob) == 999
    # Only users: an Org or a Group has no place in the queue.
    assert await shows(org) is None

    alice.request_priority_class_id = elevated.id
    await session.commit()
    await sync_builtin_request_priority_classes(session)
    assert await shows(alice) == elevated.id


@pytest.mark.asyncio
async def test_the_sync_keeps_exactly_one_default_and_leaves_a_chosen_one(session):
    """``baseline`` is made the default where none is, and a default an
    administrator chose is left alone; a user is not moved with it."""
    alice = Principal(kind=PrincipalType.USER, name="alice", is_active=True)
    session.add(alice)
    await session.commit()

    rows = await sync_builtin_request_priority_classes(session)
    assert [row.name for row in rows if row.is_default] == ["baseline"]
    await session.refresh(alice)
    # The start that makes the default settles the never-settled user too.
    baseline = next(row for row in rows if row.name == "baseline")
    assert alice.request_priority_class_id == baseline.id

    low = await RequestPriorityClass.one_by_field(session, "name", "deferred")
    # Moved the way an administrator moves it: the route unsets the last one.
    await routes.update_request_priority_class(
        session,
        low.id,
        RequestPriorityClassUpdate(name="deferred", value=-20, is_default=True),
    )

    rows = await sync_builtin_request_priority_classes(session)
    assert [row.name for row in rows if row.is_default] == ["deferred"]
    await session.refresh(alice)
    # Settled users are not moved to the new default; a user created from
    # here on is given it by the route that creates them.
    assert alice.request_priority_class_id == baseline.id


@pytest.mark.asyncio
async def test_making_a_class_the_default_moves_the_mark(seeded):
    realtime = await routes.create_request_priority_class(
        seeded, RequestPriorityClassUpdate(name="realtime", value=45)
    )
    normal = await RequestPriorityClass.one_by_field(seeded, "name", "baseline")
    assert normal.is_default is True

    made = await routes.update_request_priority_class(
        seeded,
        realtime.id,
        RequestPriorityClassUpdate(name="realtime", value=45, is_default=True),
    )
    assert made.is_default is True
    await seeded.refresh(normal)
    assert normal.is_default is False
    # Making the same class the default again is a no-op, not a second mark.
    again = await make_default_request_priority_class(seeded, realtime)
    assert again.is_default is True
    rows = await RequestPriorityClass.all_by_fields(seeded)
    assert [row.name for row in rows if row.is_default] == ["realtime"]
    # Exactly one, among all the classes.
    rows = await RequestPriorityClass.all_by_fields(seeded)
    assert [row.name for row in rows if row.is_default] == ["realtime"]

    # An update that leaves the mark out does not move it.
    await routes.update_request_priority_class(
        seeded, realtime.id, RequestPriorityClassUpdate(name="realtime", value=46)
    )
    assert realtime.is_default is True


@pytest.mark.asyncio
async def test_the_default_cannot_be_cleared_or_deleted(seeded):
    normal = await RequestPriorityClass.one_by_field(seeded, "name", "baseline")

    with pytest.raises(InvalidException) as raised:
        await routes.update_request_priority_class(
            seeded,
            normal.id,
            RequestPriorityClassUpdate(name="baseline", value=0, is_default=False),
        )
    assert "make another class the default first" in raised.value.message

    realtime = await routes.create_request_priority_class(
        seeded, RequestPriorityClassUpdate(name="realtime", value=45, is_default=True)
    )
    assert realtime.is_default is True
    # Once another is the default, the built-in still cannot go -- but a
    # custom one that stopped being the default can.
    other = await routes.create_request_priority_class(
        seeded, RequestPriorityClassUpdate(name="spare", value=30, is_default=True)
    )
    await routes.delete_request_priority_class(seeded, realtime.id)
    assert await RequestPriorityClass.one_by_id(seeded, realtime.id) is None
    assert other.is_default is True


@pytest.mark.asyncio
async def test_a_legacy_number_no_class_has_gets_a_class_of_its_own(session):
    # 15 was a class of an administrator's own on the earlier build, which
    # seeded none of its classes; the number is all that reached this one.
    await session.execute(
        text("ALTER TABLE principals ADD COLUMN request_priority INTEGER")
    )
    session.add(
        Principal(
            name="felix",
            kind=PrincipalType.USER,
            request_priority_policy="DECREASE_ONLY",
        )
    )
    await session.commit()
    await session.execute(
        text("UPDATE principals SET request_priority = 15 WHERE name = 'felix'")
    )
    await session.commit()

    rows = await sync_builtin_request_priority_classes(session)

    made = next(row for row in rows if row.value == 15)
    assert (made.name, made.builtin) == ("legacy_15", False)
    felix = await Principal.one_by_field(session, "name", "felix")
    assert felix.request_priority_class_id == made.id


@pytest.mark.asyncio
async def test_a_retired_built_in_a_legacy_number_names_stays(session):
    # -40 named ``batch`` on the earlier build; the grant is still the number
    # when the classes are settled, and must not be turned into the default.
    session.add(RequestPriorityClass(name="batch", value=-40, builtin=True))
    await session.execute(
        text("ALTER TABLE api_keys ADD COLUMN request_priority INTEGER")
    )
    session.add(
        ApiKey(name="nightly", access_key="ak", hashed_secret_key="h", user_id=1)
    )
    await session.commit()
    await session.execute(text("UPDATE api_keys SET request_priority = -40"))
    await session.commit()

    rows = await sync_builtin_request_priority_classes(session)

    kept = next(row for row in rows if row.name == "batch")
    assert kept.builtin is False
    key = (await session.exec(select(ApiKey))).one()
    assert key.request_priority_class_id == kept.id


@pytest.mark.asyncio
async def test_the_legacy_number_on_the_keys_alone_is_converted_and_dropped(session):
    await session.execute(
        text("ALTER TABLE api_keys ADD COLUMN request_priority INTEGER")
    )
    session.add(ApiKey(name="k", access_key="ak", hashed_secret_key="h", user_id=1))
    await session.commit()
    await session.execute(text("UPDATE api_keys SET request_priority = 20"))
    await session.commit()

    await sync_builtin_request_priority_classes(session)

    key = (await session.exec(select(ApiKey))).one()
    elevated = await RequestPriorityClass.one_by_field(session, "name", "elevated")
    assert key.request_priority_class_id == elevated.id
    assert not await _has_column(session, "api_keys", "request_priority")


@pytest.mark.asyncio
async def test_a_legacy_number_on_a_user_and_a_key_alike_gets_one_class(session):
    await session.execute(
        text("ALTER TABLE principals ADD COLUMN request_priority INTEGER")
    )
    await session.execute(
        text("ALTER TABLE api_keys ADD COLUMN request_priority INTEGER")
    )
    session.add(
        Principal(
            name="gina",
            kind=PrincipalType.USER,
            request_priority_policy="DECREASE_ONLY",
        )
    )
    session.add(ApiKey(name="k", access_key="ak", hashed_secret_key="h", user_id=1))
    await session.commit()
    await session.execute(
        text("UPDATE principals SET request_priority = 15 WHERE name = 'gina'")
    )
    await session.execute(text("UPDATE api_keys SET request_priority = 15"))
    await session.commit()

    rows = await sync_builtin_request_priority_classes(session)

    assert [row.name for row in rows if row.value == 15] == ["legacy_15"]


@pytest.mark.asyncio
async def test_a_legacy_number_gets_a_name_no_class_of_the_operators_holds(session):
    # The administrator already has a ``legacy_15``, for another value.
    session.add(RequestPriorityClass(name="legacy_15", value=6, builtin=False))
    await session.execute(
        text("ALTER TABLE principals ADD COLUMN request_priority INTEGER")
    )
    session.add(
        Principal(
            name="hana",
            kind=PrincipalType.USER,
            request_priority_policy="DECREASE_ONLY",
        )
    )
    await session.commit()
    await session.execute(
        text("UPDATE principals SET request_priority = 15 WHERE name = 'hana'")
    )
    await session.commit()

    rows = await sync_builtin_request_priority_classes(session)

    made = next(row for row in rows if row.value == 15)
    assert made.name == "legacy_15_2"
    hana = await Principal.one_by_field(session, "name", "hana")
    assert hana.request_priority_class_id == made.id
