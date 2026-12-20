"""Route, route-target and provider writers lock rows in one order.

Two transactions that lock the same rows in opposite orders deadlock on
PostgreSQL and MySQL, and the database aborts one of them. Every writer of
this family therefore takes its row locks in the order documented on
``_lock_route``: the route, then its targets in id order, then providers.
The provider writers never lock a route, so they lock the provider's
targets before the provider row.

SQLite has no row locks, so each handler runs against an in-memory SQLite
database while the statements it issues are recorded; a locking read
counts as the lock it takes on PostgreSQL and MySQL.
"""

from typing import List, Optional, Tuple

import pytest
import pytest_asyncio
from sqlalchemy import Select, event
from sqlalchemy.dialects import mysql, postgresql
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import SQLModel
from sqlmodel.ext.asyncio.session import AsyncSession

import gpustack.schemas  # noqa: F401  (registers every table)
from gpustack.api.exceptions import NotFoundException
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
    ModelRouteTarget,
    ModelRouteTargetUpdateItem,
    ModelRouteTargetUpdateWithPlugins,
    ModelRouteUpdate,
    TargetStateEnum,
)
from gpustack.schemas.principals import Principal, PrincipalType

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


def _first(events, table: str) -> int:
    return next(index for index, (_, name) in enumerate(events) if name == table)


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


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "write",
    [_update_route, _delete_route, _add_targets, _update_target, _delete_target],
)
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
@pytest.mark.parametrize(
    "write",
    [_update_route, _delete_route, _add_targets, _update_target, _delete_target],
)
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
    assert events[0] == ("lock", ROUTES), events
    assert ("read", TARGETS) in events, events


@pytest.mark.asyncio
async def test_decision_route_update_locks_route_then_targets_then_provider(db):
    engine, seeded = db
    async with AsyncSession(engine, expire_on_commit=False) as session:
        await model_routes.update_model_route(
            seeded["route_id"],
            session,
            seeded["ctx"],
            ModelRouteUpdate(
                name="route-a",
                targets=[_target_item(seeded, 0), _target_item(seeded, 1)],
                plugins={
                    "decision-service": {
                        "enabled": True,
                        "providerId": seeded["provider_id"],
                        "decisionModel": "jev-latest",
                    }
                },
            ),
        )

    events = seeded["recorder"].locking_transaction()
    assert (
        events.index(("lock", ROUTES))
        < events.index(("lock", TARGETS))
        < events.index(("lock", PROVIDERS))
    ), events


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
@pytest.mark.parametrize("write", [_remove_provider_model, _delete_provider])
async def test_provider_writers_lock_targets_before_the_provider(db, write):
    engine, seeded = db
    async with AsyncSession(engine, expire_on_commit=False) as session:
        await write(session, seeded)

    events = seeded["recorder"].locking_transaction()
    target_lock = events.index(("lock", TARGETS))
    assert target_lock < _first(events, PROVIDERS), events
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
@pytest.mark.parametrize("write", [_update_target, _delete_target])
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
