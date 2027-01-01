"""Provider, route and route-target writers lock rows in one order.

Two transactions that lock the same rows in opposite orders deadlock on
PostgreSQL and MySQL, and the database aborts one of them. Every writer of
this family therefore takes its row locks in the order documented on
``_lock_route``: providers in id order, then the route, then its targets
in id order. A route write locks the providers it validates targets
against before the route, and the provider writers lock the provider row
before its targets, so a provider update that removes a model and a target
write naming it serialize.

SQLite has no row locks, so each handler runs against an in-memory SQLite
database while the statements it issues are recorded; a locking read
counts as the lock it takes on PostgreSQL and MySQL.
"""

import asyncio
from datetime import datetime, timezone
from typing import Dict, List, Optional, Set, Tuple

import pytest
import pytest_asyncio
from sqlalchemy import Select, event
from sqlalchemy.dialects import mysql, postgresql
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import SQLModel
from sqlmodel.ext.asyncio.session import AsyncSession

import gpustack.schemas  # noqa: F401  (registers every table)
from gpustack.api.exceptions import InvalidException, NotFoundException
from gpustack.api.tenant import TenantContext
from gpustack.routes import model_provider as provider_routes
from gpustack.routes import model_routes
from gpustack.schemas.model_provider import (
    ModelProvider,
    ModelProviderTypeEnum,
    ModelProviderUpdate,
    ProviderModel,
    TypesafeConfig,
)
from gpustack.schemas.model_routes import (
    ModelRoute,
    ModelRouteCreate,
    ModelRouteTarget,
    ModelRouteTargetUpdateItem,
    ModelRouteTargetUpdateWithPlugins,
    ModelRouteUpdate,
    SetFallbackTargetInput,
    TargetStateEnum,
)
from gpustack.schemas.principals import Principal, PrincipalType
from gpustack.server.route_observations.assignment import ASSIGNMENT_KEY

ROUTES = "model_routes"
TARGETS = "model_route_targets"
PROVIDERS = "model_providers"
POLICIES = "model_route_capability_policies"


def _decision_config() -> TypesafeConfig:
    return TypesafeConfig(
        type=ModelProviderTypeEnum.GPUSTACK_LB_TYPESAFE,
        endpoint="http://decision.local:8000",
    )


class _Recorder:
    """Records the reads, row locks and writes of each transaction."""

    def __init__(self, engine):
        self.transactions: List[List[Tuple[str, Optional[str]]]] = []
        event.listen(engine.sync_engine, "begin", self._begin)
        event.listen(engine.sync_engine, "before_execute", self._reads)
        event.listen(engine.sync_engine, "before_cursor_execute", self._writes)

    def _begin(self, conn):
        self.transactions.append([])

    def _reads(self, conn, clauseelement, multiparams, params, execution_options):
        if not isinstance(clauseelement, Select):
            return
        froms = clauseelement.get_final_froms()
        table = getattr(froms[0], "name", None) if froms else None
        if clauseelement._for_update_arg is None:
            self.transactions[-1].append(("read", table))
            return
        for dialect in (postgresql.dialect(), mysql.dialect()):
            assert "FOR UPDATE" in str(clauseelement.compile(dialect=dialect))
        self.transactions[-1].append(("lock", table))

    def _writes(self, conn, cursor, statement, params, context, executemany):
        words = statement.split()
        if words[0] == "UPDATE":
            self.transactions[-1].append(("update", words[1]))
        elif words[0] in ("DELETE", "INSERT"):
            self.transactions[-1].append((words[0].lower(), words[2]))

    def locking_transaction(
        self, reads: bool = False
    ) -> List[Tuple[str, Optional[str]]]:
        """The locks and writes of the first transaction that takes a lock.

        Args:
            reads: Also return the plain reads, in statement order.
        """
        events = next(
            events
            for events in self.transactions
            if any(kind == "lock" for kind, _ in events)
        )
        return [item for item in events if reads or item[0] != "read"]


@pytest_asyncio.fixture
async def db():
    engine = create_async_engine("sqlite+aiosqlite://")
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)
    async with AsyncSession(engine, expire_on_commit=False) as session:
        org = Principal(name="org-a", kind=PrincipalType.ORG)
        admin = Principal(name="admin", kind=PrincipalType.USER, is_admin=True)
        session.add_all([org, admin])
        await session.flush()
        provider = ModelProvider(
            name="decision-p",
            owner_principal_id=org.id,
            config=_decision_config(),
            models=[ProviderModel(name="dec-1"), ProviderModel(name="dec-2")],
        )
        route = ModelRoute(
            name="route-a", targets=2, ready_targets=2, owner_principal_id=org.id
        )
        session.add_all([provider, route])
        await session.flush()
        targets = [
            ModelRouteTarget(
                name=f"target-{model_name}",
                route_name=route.name,
                route_id=route.id,
                provider_id=provider.id,
                overridden_model_name=model_name,
                weight=100,
                state=TargetStateEnum.ACTIVE,
            )
            for model_name in ("dec-1", "dec-2")
        ]
        session.add_all(targets)
        await session.commit()
        seeded = {
            "ctx": TenantContext(
                user=admin,
                is_platform_admin=True,
                current_principal_id=None,
                org_role=None,
            ),
            "org_id": org.id,
            "route_id": route.id,
            "provider_id": provider.id,
            "target_ids": [target.id for target in targets],
        }
    seeded["recorder"] = _Recorder(engine)
    yield engine, seeded
    await engine.dispose()


def _target_item(seeded, index: int, **overrides) -> ModelRouteTargetUpdateItem:
    fields = {
        "id": seeded["target_ids"][index],
        "provider_id": seeded["provider_id"],
        "overridden_model_name": f"dec-{index + 1}",
        "weight": 80,
    }
    fields.update(overrides)
    return ModelRouteTargetUpdateItem(**fields)


async def _update_route(session, seeded):
    await model_routes.update_model_route(
        seeded["route_id"],
        session,
        seeded["ctx"],
        ModelRouteUpdate(
            name="route-a",
            description="new description",
            targets=[_target_item(seeded, 0), _target_item(seeded, 1)],
        ),
    )


async def _update_decision_route(session, seeded):
    """Drops the route's targets while the decision section pins their
    provider, so only the section names the provider."""
    await model_routes.update_model_route(
        seeded["route_id"],
        session,
        seeded["ctx"],
        ModelRouteUpdate(
            name="route-a",
            targets=[],
            plugins={
                "decision-service": {
                    "enabled": True,
                    "providerId": seeded["provider_id"],
                    "decisionModel": "jev-latest",
                }
            },
        ),
    )


async def _create_route(session, seeded):
    await model_routes.create_model_route(
        session,
        seeded["ctx"],
        ModelRouteCreate(
            name="route-new",
            targets=[_target_item(seeded, 0, id=None, weight=100)],
        ),
    )


async def _create_decision_route(session, seeded):
    await model_routes.create_model_route(
        session,
        seeded["ctx"],
        ModelRouteCreate(
            name="route-new",
            plugins={
                "decision-service": {
                    "enabled": True,
                    "providerId": seeded["provider_id"],
                    "decisionModel": "jev-latest",
                }
            },
        ),
    )


async def _delete_route(session, seeded):
    await model_routes.delete_model_route(seeded["route_id"], session, seeded["ctx"])


async def _add_targets(session, seeded):
    await model_routes.add_model_route_targets(
        seeded["route_id"],
        session,
        seeded["ctx"],
        [_target_item(seeded, 0, id=None, weight=100)],
    )


async def _update_target(session, seeded):
    await model_routes.update_model_route_target(
        seeded["target_ids"][0],
        session,
        seeded["ctx"],
        ModelRouteTargetUpdateWithPlugins(
            provider_id=seeded["provider_id"],
            overridden_model_name="dec-1",
            weight=50,
        ),
    )


async def _delete_target(session, seeded):
    await model_routes.delete_model_route_target(
        seeded["target_ids"][0], session, seeded["ctx"]
    )


async def _set_fallback(session, seeded):
    await model_routes.set_fallback_target(
        seeded["target_ids"][0],
        session,
        seeded["ctx"],
        SetFallbackTargetInput(fallback_status_codes=["5xx"]),
    )


_ROUTE_WRITERS = [
    _update_route,
    _delete_route,
    _add_targets,
    _update_target,
    _delete_target,
    _set_fallback,
]


@pytest.mark.asyncio
@pytest.mark.parametrize("write", _ROUTE_WRITERS)
async def test_route_writers_lock_the_route_before_touching_targets(db, write):
    engine, seeded = db
    async with AsyncSession(engine, expire_on_commit=False) as session:
        await write(session, seeded)

    events = seeded["recorder"].locking_transaction()
    route_lock = events.index(("lock", ROUTES))
    later = [
        index
        for index, (kind, name) in enumerate(events)
        if name == TARGETS or (name == ROUTES and kind != "lock")
    ]
    assert later and all(route_lock < index for index in later), events


@pytest.mark.asyncio
@pytest.mark.parametrize("write", _ROUTE_WRITERS)
async def test_route_writers_lock_before_their_snapshot_is_taken(db, write):
    """MySQL's REPEATABLE READ takes a transaction's snapshot at its first
    plain read. The target reads after the route lock (the route's target
    counters, the targets a route delete notifies about) see a target that
    another writer committed while this one waited for the lock only if no
    plain read precedes the route lock in the same transaction."""
    engine, seeded = db
    async with AsyncSession(engine, expire_on_commit=False) as session:
        await write(session, seeded)

    events = seeded["recorder"].locking_transaction(reads=True)
    route_lock = events.index(("lock", ROUTES))
    assert all(item == ("lock", PROVIDERS) for item in events[:route_lock]), events
    assert ("read", TARGETS) in events[route_lock:], events


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "write",
    [
        _create_route,
        _update_route,
        _update_decision_route,
        _add_targets,
        _update_target,
    ],
)
async def test_route_writers_lock_their_providers_first(db, write):
    """The providers a write validates targets against, or pins in its
    decision-service section, are locked before the route and its targets
    and before any plain read, the snapshot MySQL's REPEATABLE READ takes."""
    engine, seeded = db
    async with AsyncSession(engine, expire_on_commit=False) as session:
        await write(session, seeded)

    events = seeded["recorder"].locking_transaction(reads=True)
    assert events[0] == ("lock", PROVIDERS), events
    assert any(name in (ROUTES, TARGETS) for _, name in events[1:]), events


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "write",
    [
        _create_route,
        _update_route,
        _update_decision_route,
        _add_targets,
        _update_target,
    ],
)
async def test_route_writers_do_not_lock_another_orgs_provider(db, write):
    """A write naming another Org's provider is rejected, and never locks
    that provider's row: a lock held while the write waits for its own route
    would block the other Org's provider update or delete."""
    engine, seeded = db
    async with AsyncSession(engine, expire_on_commit=False) as session:
        org_b = Principal(name="org-b", kind=PrincipalType.ORG)
        session.add(org_b)
        await session.flush()
        provider_b = ModelProvider(
            name="decision-b",
            owner_principal_id=org_b.id,
            config=_decision_config(),
            models=[ProviderModel(name="dec-1"), ProviderModel(name="dec-2")],
        )
        session.add(provider_b)
        await session.commit()
        foreign = {**seeded, "provider_id": provider_b.id}

    async with AsyncSession(engine, expire_on_commit=False) as session:
        with pytest.raises(InvalidException, match="same Org"):
            await write(session, foreign)

    transactions = seeded["recorder"].transactions
    assert all(
        ("lock", PROVIDERS) not in events for events in transactions
    ), transactions


_PROVIDER_NOT_FOUND = "ModelProvider with id '{id}' not found."


def _decision_provider_not_found(route: str) -> str:
    return (
        f"Invalid plugins section for ModelRoute '{route}': providerId {{id}} "
        "does not reference a decision-service ModelProvider "
        "(gpustack-lb-typesafe type)"
    )


_MISSED_PROVIDER_CASES = [
    (_create_route, NotFoundException, _PROVIDER_NOT_FOUND),
    (_update_route, NotFoundException, _PROVIDER_NOT_FOUND),
    (_add_targets, NotFoundException, _PROVIDER_NOT_FOUND),
    (_update_target, NotFoundException, _PROVIDER_NOT_FOUND),
    (
        _create_decision_route,
        InvalidException,
        _decision_provider_not_found("route-new"),
    ),
    (_update_decision_route, InvalidException, _decision_provider_not_found("route-a")),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "write, error, message",
    _MISSED_PROVIDER_CASES,
    ids=[write.__name__ for write, _, _ in _MISSED_PROVIDER_CASES],
)
async def test_route_writers_reject_a_provider_their_ownership_read_missed(
    db, monkeypatch, write, error, message
):
    """A provider the write's unlocked ownership read does not find is
    rejected with the error validation reports for a missing provider,
    before the write locks or writes anything. Here the provider is created
    after that read, when the write takes its provider locks: validated
    after the route lock instead, it would be accepted without its row
    lock, or locked after the route row."""
    engine, seeded = db
    created_id = seeded["provider_id"] + 1
    lock_providers = model_routes._lock_providers

    async def create_provider_then_lock(session, provider_ids):
        session.add(
            ModelProvider(
                id=created_id,
                name="decision-created",
                owner_principal_id=seeded["org_id"],
                config=_decision_config(),
                models=[ProviderModel(name="dec-1"), ProviderModel(name="dec-2")],
            )
        )
        await session.flush()
        await lock_providers(session, provider_ids)

    monkeypatch.setattr(model_routes, "_lock_providers", create_provider_then_lock)
    async with AsyncSession(engine, expire_on_commit=False) as session:
        with pytest.raises(error) as raised:
            await write(session, {**seeded, "provider_id": created_id})

    assert raised.value.message == message.format(id=created_id)
    transactions = seeded["recorder"].transactions
    assert all(
        kind == "read" for events in transactions for kind, _ in events
    ), transactions


async def _remove_provider_model(session, seeded):
    await provider_routes.update_model_provider(
        session,
        seeded["ctx"],
        seeded["provider_id"],
        ModelProviderUpdate(
            name="decision-p",
            config=_decision_config(),
            models=[ProviderModel(name="dec-2")],
        ),
    )


async def _delete_provider(session, seeded):
    await provider_routes.delete_model_provider(
        session, seeded["ctx"], seeded["provider_id"]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "write", [_add_targets, _delete_target, _set_fallback, _remove_provider_model]
)
async def test_assignment_change_is_committed_with_the_target_write(db, write):
    engine, seeded = db
    start = datetime.now(timezone.utc)
    async with AsyncSession(engine, expire_on_commit=False) as session:
        await write(session, seeded)
    events = seeded["recorder"].locking_transaction()
    assert events.index(("lock", ROUTES)) < events.index(("lock", TARGETS))
    assert ("update", ROUTES) in events
    async with AsyncSession(engine) as reader:
        route = await ModelRoute.one_by_id(reader, seeded["route_id"])
        assert datetime.fromisoformat(route.meta[ASSIGNMENT_KEY]) >= start


@pytest.mark.asyncio
async def test_assignment_boundary_survives_weight_and_code_edits(db):
    engine, seeded = db
    async with AsyncSession(engine, expire_on_commit=False) as session:
        await _set_fallback(session, seeded)
        route = await ModelRoute.one_by_id(session, seeded["route_id"], refresh=True)
        stamp = route.meta[ASSIGNMENT_KEY]
        await model_routes.set_fallback_target(
            seeded["target_ids"][0],
            session,
            seeded["ctx"],
            SetFallbackTargetInput(fallback_status_codes=["4xx", "5xx"]),
        )
        await _update_target(session, seeded)
        await _update_route(session, seeded)
        await session.refresh(route)
        assert route.meta[ASSIGNMENT_KEY] == stamp


@pytest.mark.asyncio
async def test_role_swap_and_explicit_meta_edit_share_the_new_boundary(db):
    engine, seeded = db
    async with AsyncSession(engine, expire_on_commit=False) as session:
        await _set_fallback(session, seeded)
        start = datetime.now(timezone.utc)
        result = await model_routes.update_model_route(
            seeded["route_id"],
            session,
            seeded["ctx"],
            ModelRouteUpdate(
                name="route-a",
                targets=[
                    _target_item(seeded, 0, fallback_status_codes=None),
                    _target_item(seeded, 1, fallback_status_codes=["5xx"]),
                ],
                meta={"note": "operator", ASSIGNMENT_KEY: "forged"},
            ),
        )
        assert ASSIGNMENT_KEY not in result.meta
    async with AsyncSession(engine) as reader:
        route = await ModelRoute.one_by_id(reader, seeded["route_id"])
        assert route.meta["note"] == "operator"
        assert datetime.fromisoformat(route.meta[ASSIGNMENT_KEY]) >= start


@pytest.mark.asyncio
@pytest.mark.parametrize("write", [_remove_provider_model, _delete_provider])
async def test_provider_writers_lock_the_provider_before_its_targets(db, write):
    engine, seeded = db
    async with AsyncSession(engine, expire_on_commit=False) as session:
        await write(session, seeded)

    events = seeded["recorder"].locking_transaction(reads=True)
    assert events[0] == ("lock", PROVIDERS), events
    target_lock = events.index(("lock", TARGETS))
    assert target_lock < events.index(("delete", TARGETS)), events


@pytest.mark.asyncio
async def test_provider_delete_locks_before_its_snapshot_is_taken(db):
    """MySQL's REPEATABLE READ takes a transaction's snapshot at its first
    plain read. The delete's reference checks see a route write that
    committed while the delete waited for its locks only if no plain read
    precedes those locks in the same transaction."""
    engine, seeded = db
    async with AsyncSession(engine, expire_on_commit=False) as session:
        await _delete_provider(session, seeded)

    events = seeded["recorder"].locking_transaction(reads=True)
    provider_lock = events.index(("lock", PROVIDERS))
    assert all(kind == "lock" for kind, _ in events[:provider_lock]), events
    assert ("read", POLICIES) in events[provider_lock:], events


@pytest.mark.asyncio
@pytest.mark.parametrize("write", [_update_target, _delete_target, _set_fallback])
async def test_target_writers_404_on_a_target_deleted_before_the_lock(
    db, monkeypatch, write
):
    """A provider write deletes its targets without taking the route lock, so
    a target read before the route lock may be gone once it is held."""
    engine, seeded = db
    target_id = seeded["target_ids"][0]
    table = ModelRouteTarget.__table__
    lock_route = model_routes._lock_route

    async def lock_route_after_a_provider_write(session, *args, **kwargs):
        connection = await session.connection()
        await connection.execute(table.delete().where(table.c.id == target_id))
        return await lock_route(session, *args, **kwargs)

    monkeypatch.setattr(model_routes, "_lock_route", lock_route_after_a_provider_write)
    async with AsyncSession(engine, expire_on_commit=False) as session:
        with pytest.raises(NotFoundException):
            await write(session, seeded)


class _ProviderRowLocks:
    """Emulates provider row locks, which SQLite lacks.

    A locking read of a provider row waits while another session's
    transaction holds the row, and the row is released when the holding
    transaction ends, as on PostgreSQL and MySQL.
    """

    def __init__(self, monkeypatch):
        self.contended = asyncio.Event()
        self._locks: Dict[int, asyncio.Lock] = {}
        self._holders: Dict[int, AsyncSession] = {}
        self._sessions: Set[int] = set()
        one_by_id = ModelProvider.one_by_id
        all_by_ids = ModelProvider.all_by_ids

        async def locked_one_by_id(session, id, for_update=False, *args, **kwargs):
            if for_update:
                await self._acquire(session, [id])
            return await one_by_id(session, id, for_update, *args, **kwargs)

        async def locked_all_by_ids(session, ids, *, for_update=False, **kwargs):
            ids = sorted(set(ids))
            if for_update:
                await self._acquire(session, ids)
            return await all_by_ids(session, ids, for_update=for_update, **kwargs)

        monkeypatch.setattr(ModelProvider, "one_by_id", locked_one_by_id)
        monkeypatch.setattr(ModelProvider, "all_by_ids", locked_all_by_ids)

    async def _acquire(self, session: AsyncSession, ids: List[int]) -> None:
        for row_id in sorted(ids):
            if self._holders.get(row_id) is session:
                continue
            lock = self._locks.setdefault(row_id, asyncio.Lock())
            if lock.locked():
                self.contended.set()
            await lock.acquire()
            self._holders[row_id] = session
            self._release_when_transaction_ends(session)

    def _release_when_transaction_ends(self, session: AsyncSession) -> None:
        if id(session) in self._sessions:
            return
        self._sessions.add(id(session))

        def release(sync_session, transaction):
            if transaction.parent is not None:
                return
            for row_id, holder in list(self._holders.items()):
                if holder is session:
                    del self._holders[row_id]
                    self._locks[row_id].release()

        event.listen(session.sync_session, "after_transaction_end", release)


@pytest.mark.asyncio
async def test_target_naming_a_model_removed_concurrently_is_not_left_active(
    db, monkeypatch
):
    """A provider update removing a model and a target write naming that
    model on another route serialize on the provider row: the target either
    commits first and is deleted by the update, or validates against the
    updated model list and is rejected."""
    engine, seeded = db
    async with AsyncSession(engine, expire_on_commit=False) as session:
        route_b = ModelRoute(
            name="route-b", owner_principal_id=seeded["org_id"], targets=0
        )
        session.add(route_b)
        await session.commit()
        route_b_id = route_b.id
    locks = _ProviderRowLocks(monkeypatch)

    async def add_removed_model_to_route_b():
        async with AsyncSession(engine, expire_on_commit=False) as session:
            await model_routes.add_model_route_targets(
                route_b_id,
                session,
                seeded["ctx"],
                [_target_item(seeded, 0, id=None, weight=100)],
            )

    provider_update = ModelProvider.update
    concurrent: List[asyncio.Task] = []

    async def update_while_a_target_is_added(self, *args, **kwargs):
        # The target write starts after the update has scanned the targets
        # of the removed model and runs until it finishes or waits on a lock.
        if not concurrent:
            concurrent.append(asyncio.create_task(add_removed_model_to_route_b()))
            contended = asyncio.create_task(locks.contended.wait())
            await asyncio.wait(
                {concurrent[0], contended}, return_when=asyncio.FIRST_COMPLETED
            )
            contended.cancel()
        return await provider_update(self, *args, **kwargs)

    monkeypatch.setattr(ModelProvider, "update", update_while_a_target_is_added)
    async with AsyncSession(engine, expire_on_commit=False) as session:
        await _remove_provider_model(session, seeded)
    (added,) = await asyncio.gather(*concurrent, return_exceptions=True)

    async with AsyncSession(engine) as session:
        live = await ModelRouteTarget.all_by_fields(
            session, fields={"provider_id": seeded["provider_id"], "deleted_at": None}
        )
    assert sorted((t.route_id, t.overridden_model_name) for t in live) == [
        (seeded["route_id"], "dec-2")
    ]
    assert isinstance(added, InvalidException), added
