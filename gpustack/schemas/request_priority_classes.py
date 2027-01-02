"""The inference request priority classes.

A class is what a grant of a priority names -- ``elevated`` -- and what a
recorded request's value is shown as, so the two are read in both directions
and a value may belong to one class only. The built-in classes are fixed
rows (``builtin``): they cannot be renamed or deleted, so a grant that names
``elevated`` means the same thing on every deployment; their value and
description are the operator's to set, within the range core validates a
priority against. Any number of the operator's own may be added alongside
them, in the same range. The classes are platform-wide: a queue position
is not an Org's to define, and the gateway publishes the same set to every
cluster.

A row's ``value`` is the number that reaches the engine through the gateway,
sign-flipped where the engine reads the other way; see
``gpustack.gateway.utils``. Nothing here interprets it.
"""

import re
import time
from datetime import datetime
from typing import Any, ClassVar, Dict, Iterable, List, Optional, Tuple

from sqlalchemy import Boolean, false, inspect, text
from sqlalchemy.exc import IntegrityError, OperationalError, ProgrammingError
from sqlmodel import Column, Field, SQLModel, select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.mixins import BaseModelMixin
from gpustack.mixins.active_record import register_post_commit_hook
from gpustack.schemas.common import ListParams, PaginatedList
from gpustack.schemas.principals import (
    REQUEST_PRIORITY_MAX,
    REQUEST_PRIORITY_MIN,
    PrincipalType,
)
from gpustack.server.cache import is_bypass_locked_cache, register_cache_clear_hook

# A class name is spelled the way a code identifier is: what a grant carries
# in a header or a config file, and what an operator types to name one.
REQUEST_PRIORITY_CLASS_NAME = re.compile(r"[a-z][a-z0-9_-]{0,31}")

# The classes every deployment has, by name. 0 is the anchor: every caller
# without a priority runs on it, and it is the one value both engines read
# alike, since negating it changes nothing. The three others step down from
# it by 20. The names say where in the queue a class puts a request, as the
# value does; none reads as an alert severity.
REQUEST_PRIORITY_BUILTIN_CLASSES: Dict[str, int] = {
    "urgent": 40,
    "elevated": 20,
    "baseline": 0,
    "deferred": -20,
}

# The anchor by name: the class a new user is given where no class is the
# default.
REQUEST_PRIORITY_BASELINE_CLASS = "baseline"

# Built-in classes an earlier build of this release seeded that are no
# longer among them. At startup such a row goes when nothing names it; one
# a user or an API key still runs as is left in place as the operator's
# own, so the grant keeps meaning what it did and an administrator can
# move the callers off it in their own time.
REQUEST_PRIORITY_RETIRED_BUILTIN_CLASSES: Dict[str, int] = {"batch": -40}

# What a built-in class was called by an earlier build of this release. The
# row is renamed in place at startup rather than seeded anew, so a grant that
# points at the row's id follows it, and so do its description and its being
# the default. A class of the operator's that merely shares the old spelling
# and not the value is left theirs.
REQUEST_PRIORITY_BUILTIN_CLASS_RENAMES: Dict[str, str] = {
    "critical": "urgent",
    "high": "elevated",
    "normal": "baseline",
    "low": "deferred",
}


class RequestPriorityClassBase(SQLModel):
    id: Optional[int] = Field(default=None, primary_key=True)
    name: str = Field(index=True, unique=True, max_length=32)
    value: int = Field(unique=True, ge=REQUEST_PRIORITY_MIN, le=REQUEST_PRIORITY_MAX)
    description: Optional[str] = Field(default=None, nullable=True)
    # Set by the server for the built-in rows and nowhere else: a client
    # cannot make a class of its own uneditable, and a built-in row cannot be
    # edited. NOT NULL, so there is one spelling of "not built in".
    builtin: bool = Field(
        default=False, sa_column=Column(Boolean, nullable=False, server_default=false())
    )
    # The class a new user is given, and the one the startup sync settles
    # users without a class on. Exactly one row carries it at a time; the
    # route moves it, and refuses to leave none. ``baseline`` until an
    # administrator chooses another. NOT NULL, like ``builtin``.
    is_default: bool = Field(
        default=False, sa_column=Column(Boolean, nullable=False, server_default=false())
    )


class RequestPriorityClass(RequestPriorityClassBase, BaseModelMixin, table=True):
    __tablename__ = "request_priority_classes"

    @classmethod
    def is_valid_name(cls, name: str) -> bool:
        return REQUEST_PRIORITY_CLASS_NAME.fullmatch(name) is not None


class RequestPriorityClassUpdate(SQLModel):
    # Every field may change on a class of the operator's own; a built-in
    # class keeps its name, and the route says so. ``is_default`` set makes
    # the class the default and unsets the one that was; left out, the
    # default stays where it is.
    name: str = Field(max_length=32)
    value: int = Field(ge=REQUEST_PRIORITY_MIN, le=REQUEST_PRIORITY_MAX)
    description: Optional[str] = Field(default=None, nullable=True)
    is_default: Optional[bool] = Field(default=None)


class RequestPriorityClassPublic(SQLModel):
    id: int
    name: str
    value: int
    description: Optional[str] = None
    builtin: bool
    is_default: bool = False
    created_at: datetime
    updated_at: datetime


class RequestPriorityClassListParams(ListParams):
    # ``value`` first among the defaults' peers: most urgent first is the
    # order a list of classes is read in.
    sortable_fields: ClassVar[List[str]] = ["value", "name", "created_at", "updated_at"]


RequestPriorityClassesPublic = PaginatedList[RequestPriorityClassPublic]


async def sync_builtin_request_priority_classes(
    session: AsyncSession,
) -> List[RequestPriorityClass]:
    """Seed and settle the built-in classes, once retried against a concurrent start.

    Every server startup runs this, and two of them can race in two ways.
    They can read the same fresh table and commit the same rows -- the unique
    name and value indexes then make one fail with an ``IntegrityError``. Or,
    on a database an earlier build left the number on, both read the column as
    present and one drops it while the other's conversion or drop still names
    it, surfacing as a missing-column error. Both mean the sibling won that
    step, and a pass over what it committed reads the table as already settled
    -- so the whole sync is retried rather than carried into startup as an
    error. The retry re-inspects the columns, so the second pass finds the
    number gone and does nothing it would duplicate.
    """
    for attempt in (1, 2):
        try:
            return await _sync_builtin_request_priority_classes_once(session)
        except (IntegrityError, OperationalError, ProgrammingError):
            await session.rollback()
            if attempt == 2:
                raise


async def _sync_builtin_request_priority_classes_once(
    session: AsyncSession,
) -> List[RequestPriorityClass]:
    """Make sure the built-in classes exist, and return what is there now.

    Creates the built-in rows that are missing and leaves everything else
    alone: a row an operator added, and a built-in row's description, which
    is theirs to write. A built-in row under the name an earlier build gave
    it is renamed to its current one first, and one an earlier build seeded
    that is no longer built in goes unless a grant still names it. Makes
    ``baseline`` the default where no class is, so there is always one. Run
    at startup rather than in a migration, so a database created by
    ``create_all`` and one upgraded revision by revision arrive at the same
    rows.

    Then, with the classes in place, it settles who names which, once: a
    priority a build of this release stored as a plain number is turned into
    the class of that value, and a user without a class is given the default.
    Both run here for the same reason the rows do -- a migration cannot name
    a class it has not seeded yet -- and the number columns are dropped
    after, so a later start leaves an administrator's choices alone.
    """
    rows = (await session.exec(select(RequestPriorityClass))).all()
    by_name = {row.name: row for row in rows}
    occupied: set = set()
    for old, new in REQUEST_PRIORITY_BUILTIN_CLASS_RENAMES.items():
        row = by_name.get(old)
        if row is None:
            continue
        if new in by_name:
            # The built-in sits under a name the rename has not taken it
            # out of, and that name still fills its slot: an operator's
            # class carrying the current spelling stays the operator's,
            # rather than a second row built in over it.
            if row.builtin:
                occupied.add(new)
            continue
        if not row.builtin and row.value != REQUEST_PRIORITY_BUILTIN_CLASSES[new]:
            continue
        row.name = new
        row.builtin = True
        session.add(row)
    await session.flush()
    rows = (await session.exec(select(RequestPriorityClass))).all()
    by_name = {row.name: row for row in rows}
    for name, value in REQUEST_PRIORITY_BUILTIN_CLASSES.items():
        row = by_name.get(name)
        if row is None:
            session.add(RequestPriorityClass(name=name, value=value, builtin=True))
        elif not row.builtin and name not in occupied:
            # An operator's class that took a built-in's name before the
            # built-ins existed: it is the one the name means from now on.
            # Where the built-in still stands under its earlier name, the
            # slot is filled there and this row is simply the operator's.
            row.builtin = True
            session.add(row)
    rows = (await session.exec(select(RequestPriorityClass))).all()
    await _retire_builtin_request_priority_classes(session, rows)
    rows = (await session.exec(select(RequestPriorityClass))).all()
    defaults = [row for row in rows if row.is_default]
    if len(defaults) > 1:
        # One default, always. The earliest chosen is the one kept; the rest
        # are a database edited by hand, which is the only way to get here.
        for stray in sorted(defaults, key=lambda row: row.id)[1:]:
            stray.is_default = False
            session.add(stray)
        defaults = defaults[:1]
    if not defaults:
        # ``baseline``, the anchor, where it exists; else the least urgent
        # built-in, so a default never puts a newcomer above the baseline.
        by_name = {row.name: row for row in rows}
        fallback = sorted((row for row in rows if row.builtin), key=lambda r: r.value)
        chosen = by_name.get(REQUEST_PRIORITY_BASELINE_CLASS) or (
            fallback[0] if fallback else None
        )
        if chosen is not None:
            chosen.is_default = True
            session.add(chosen)
    await session.commit()

    default = await default_request_priority_class(session)
    if default is not None:
        await _convert_legacy_request_priorities(session, default.id)
    invalidate_request_priority_class_cache()
    return (await session.exec(select(RequestPriorityClass))).all()


async def default_request_priority_class(
    session: AsyncSession,
) -> Optional[RequestPriorityClass]:
    """The class a new user is given: the one marked default."""
    rows = await RequestPriorityClass.all_by_fields(
        session, extra_conditions=[RequestPriorityClass.is_default.is_(True)]
    )
    return rows[0] if rows else None


async def make_default_request_priority_class(
    session: AsyncSession, row: RequestPriorityClass
) -> RequestPriorityClass:
    """Make ``row`` the one default; the row that was loses it.

    Every class row is locked first, in one order, so two requests each
    making a different class the default run one after the other rather
    than each clearing what the other is about to set. The row handed back
    is the locked one, which carries the flag; the caller's ``row`` may be a
    stale copy.
    """
    locked = (
        await session.exec(
            select(RequestPriorityClass)
            .order_by(RequestPriorityClass.id)
            .with_for_update()
        )
    ).all()
    target = next((other for other in locked if other.id == row.id), row)
    for other in locked:
        if other.is_default and other.id != row.id:
            other.is_default = False
            session.add(other)
    target.is_default = True
    session.add(target)
    return target


async def lock_request_priority_class(
    session: AsyncSession, class_id: int
) -> Optional[RequestPriorityClass]:
    """The class by id, locked for the transaction's remainder, or ``None``.

    A grant that names a class and the deletion of that class are a
    check and an act on the same row; the lock puts them in an order, so a
    grant committed after a deletion began finds the class gone and is
    refused, rather than landing on a row that is no longer there. Where the
    database has no such lock the act still ends in a defined place: a grant
    naming a class that has gone resolves as no class.
    """
    return (
        await session.exec(
            select(RequestPriorityClass)
            .where(RequestPriorityClass.id == class_id)
            .with_for_update()
        )
    ).first()


async def request_priority_class_by_name(
    session: AsyncSession, name: str
) -> Optional[RequestPriorityClass]:
    return await RequestPriorityClass.one_by_field(session, "name", name)


# Bounds how long a value can be served after a change whose event this server
# never received, or that was read from a transaction snapshot older than it.
_PRIORITY_CLASS_CACHE_TTL_SECONDS = 60

# The snapshot and the monotonic time it expires at.
_priority_class_values_cache: Optional[Tuple[Dict[int, int], float]] = None
_priority_class_cache_version: int = 0


def invalidate_request_priority_class_cache(*_args: Any) -> None:
    """Drop the in-memory ``{id: value}`` priority-class snapshot."""
    global _priority_class_values_cache, _priority_class_cache_version
    _priority_class_cache_version += 1
    _priority_class_values_cache = None


register_post_commit_hook(
    "requestpriorityclass", invalidate_request_priority_class_cache
)
register_cache_clear_hook(invalidate_request_priority_class_cache)


async def request_priority_class_values(
    session: AsyncSession, class_ids: Iterable[Optional[int]]
) -> Dict[int, int]:
    """``{id: value}`` for the classes among ``class_ids``, ignoring the rest."""
    global _priority_class_values_cache
    wanted = {class_id for class_id in class_ids if class_id is not None}
    if not wanted:
        return {}
    if is_bypass_locked_cache():
        rows = await RequestPriorityClass.all_by_fields(
            session, extra_conditions=[RequestPriorityClass.id.in_(wanted)]
        )
        return {row.id: row.value for row in rows}
    values: Optional[Dict[int, int]] = None
    if _priority_class_values_cache is not None:
        cached, expires_at = _priority_class_values_cache
        # An id missing from the snapshot may be a class added since it was
        # taken, so only a snapshot that covers every wanted id answers.
        if time.monotonic() < expires_at and wanted <= cached.keys():
            values = cached
    if values is None:
        version_before = _priority_class_cache_version
        rows = await RequestPriorityClass.all(session)
        values = {row.id: row.value for row in rows if row.id is not None}
        if _priority_class_cache_version == version_before:
            _priority_class_values_cache = (
                values,
                time.monotonic() + _PRIORITY_CLASS_CACHE_TTL_SECONDS,
            )
    return {class_id: values[class_id] for class_id in wanted if class_id in values}


async def _retire_builtin_request_priority_classes(
    session: AsyncSession, rows: List[RequestPriorityClass]
) -> None:
    """Take the retired built-ins out of the way of the ones that remain.

    A built-in row under a retired name, and still one -- ``builtin`` set,
    which an operator's class of the same name is not -- goes when nothing
    names it; a default that goes is settled right after, by the caller. A
    row a user or an API key still runs as is kept and made the operator's
    own, so the grant keeps meaning what it did and an administrator can
    re-value, rename or delete it once the callers are moved off it. A
    grant stored as the number itself, by a build of this release, names
    the row too: the conversion that follows turns it into this class, and
    deleting the row first would turn it into the default instead.
    """
    for row in rows:
        if not row.builtin or row.name not in REQUEST_PRIORITY_RETIRED_BUILTIN_CLASSES:
            continue
        if await _request_priority_class_in_use(session, row.id, row.value):
            row.builtin = False
            session.add(row)
        else:
            await session.delete(row)
    await session.flush()


async def _request_priority_class_in_use(
    session: AsyncSession, class_id: int, value: int
) -> bool:
    """Whether a user or an API key names the class, by id or by value.

    Plain SQL over the two tables, like the legacy conversion below: the
    columns belong to the release's migration and are not mapped everywhere
    this runs.
    """
    for table in ("principals", "api_keys"):
        if await _has_column(session, table, "request_priority_class_id"):
            used = await session.scalar(
                text(
                    f"SELECT 1 FROM {table} "
                    "WHERE request_priority_class_id = :id LIMIT 1"
                ),
                {"id": class_id},
            )
            if used is not None:
                return True
        if await _has_column(session, table, "request_priority"):
            # A grant a build of this release stored as the number itself,
            # which the conversion below has not named a class for yet.
            used = await session.scalar(
                text(f"SELECT 1 FROM {table} WHERE request_priority = :value LIMIT 1"),
                {"value": value},
            )
            if used is not None:
                return True
    return False


async def _has_table(session: AsyncSession, table: str) -> bool:
    return await (await session.connection()).run_sync(
        lambda connection: inspect(connection).has_table(table)
    )


async def _has_column(session: AsyncSession, table: str, column: str) -> bool:
    if not await _has_table(session, table):
        return False

    def inspect_columns(connection) -> bool:
        return any(c["name"] == column for c in inspect(connection).get_columns(table))

    return await (await session.connection()).run_sync(inspect_columns)


async def _convert_legacy_request_priorities(
    session: AsyncSession, default_class_id: int
) -> None:
    """Name the class of every priority a build of this release stored as a
    number -- once.

    A database seeded by an earlier build of this release carries
    ``request_priority`` on ``principals`` and ``api_keys``; one created since
    does not, and the columns are not mapped, so this is plain SQL and does
    nothing where they are absent. A number no class has is left alone:
    nothing can run as it, and an administrator decides which class it should
    be. Then every user without a class is given the default -- what a new
    user is given, so a deployment upgraded from an earlier build does not
    have two kinds of user -- and the number columns are dropped, which is
    what makes this once: a class an administrator clears afterwards is not
    handed back on the next start. The drop is the last step, so a start that
    does not get to it finds the numbers still there and converts again.
    """
    # Either table may carry the number alone: a build of this release kept
    # the per-key grant before the user default, and a drop that got as far
    # as one table leaves the other to a later start.
    legacy_tables = [
        table
        for table in ("principals", "api_keys")
        if await _has_column(session, table, "request_priority")
    ]
    if not legacy_tables:
        # No numbers to carry: the ordinary path from a release before the
        # feature. Its users are settled on the default once by the revision
        # that adds the class column, not here -- inferring it from whether
        # any user still names a class would hand the default back to an
        # administrator's cleared user on the next start.
        return
    # A number no class has was a grant under a class of the administrator's
    # own that nothing seeds here: it gets one of the operator's own rather
    # than being lost with the column.
    unmapped = set()
    for table in legacy_tables:
        if not await _has_column(session, table, "request_priority_class_id"):
            # The number without the column that names a class for it: a
            # database an interim build created without the revision. The
            # revision adds it; nothing can be converted until then.
            continue
        values = (
            (
                await session.execute(
                    text(
                        f"SELECT DISTINCT request_priority FROM {table} t "
                        "WHERE t.request_priority IS NOT NULL "
                        "AND t.request_priority_class_id IS NULL "
                        "AND NOT EXISTS (SELECT 1 FROM request_priority_classes c "
                        "WHERE c.value = t.request_priority)"
                    )
                )
            )
            .scalars()
            .all()
        )
        unmapped.update(values)
    # One class per value, though a user and a key may both carry it, under
    # a name of its own: an administrator may already have a class spelled
    # ``legacy_5``, for another value, and that name stays theirs.
    taken = {
        row.name for row in (await session.exec(select(RequestPriorityClass))).all()
    }
    for value in sorted(unmapped):
        name, ordinal = f"legacy_{value}", 2
        while name in taken:
            name = f"legacy_{value}_{ordinal}"
            ordinal += 1
        taken.add(name)
        session.add(RequestPriorityClass(name=name, value=value, builtin=False))
    await session.flush()
    for table in legacy_tables:
        if not await _has_column(session, table, "request_priority_class_id"):
            continue
        await session.execute(
            text(
                f"UPDATE {table} SET request_priority_class_id = ("
                "SELECT c.id FROM request_priority_classes c "
                f"WHERE c.value = {table}.request_priority) "
                "WHERE request_priority_class_id IS NULL "
                "AND request_priority IS NOT NULL"
            )
        )
    if await _has_column(session, "principals", "request_priority_class_id"):
        await session.execute(
            text(
                "UPDATE principals SET request_priority_class_id = :default "
                "WHERE kind = :kind AND request_priority_class_id IS NULL"
            ),
            # The enum column keeps the member's name, as SQLAlchemy spells it.
            {"default": default_class_id, "kind": PrincipalType.USER.name},
        )
    await session.commit()
    # Only what was converted goes: a table still waiting for the column
    # keeps its numbers for the start after the revision adds it.
    for table in legacy_tables:
        if await _has_column(session, table, "request_priority") and await _has_column(
            session, table, "request_priority_class_id"
        ):
            await session.execute(
                text(f"ALTER TABLE {table} DROP COLUMN request_priority")
            )
    await session.commit()
