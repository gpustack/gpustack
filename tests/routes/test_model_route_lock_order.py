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
from sqlalchemy import event
from sqlalchemy.dialects import mysql, postgresql
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import SQLModel
from sqlmodel.ext.asyncio.session import AsyncSession

import gpustack.schemas  # noqa: F401  (registers every table)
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


def _decision_config() -> TypesafeConfig:
    return TypesafeConfig(
        type=ModelProviderTypeEnum.GPUSTACK_LB_TYPESAFE,
        endpoint="http://decision.local:8000",
    )


class _Recorder:
    """Records the row locks and writes of the first transaction."""

    def __init__(self, engine):
        self.events: List[Tuple[str, Optional[str]]] = []
        event.listen(engine.sync_engine, "before_execute", self._locks)
        event.listen(engine.sync_engine, "before_cursor_execute", self._writes)
        event.listen(engine.sync_engine, "commit", self._commit)

    def _locks(self, conn, clauseelement, multiparams, params, execution_options):
        if getattr(clauseelement, "_for_update_arg", None) is None:
            return
        for dialect in (postgresql.dialect(), mysql.dialect()):
            assert "FOR UPDATE" in str(clauseelement.compile(dialect=dialect))
        self.events.append(("lock", clauseelement.get_final_froms()[0].name))

    def _writes(self, conn, cursor, statement, params, context, executemany):
        words = statement.split()
        if words[0] == "UPDATE":
            self.events.append(("update", words[1]))
        elif words[0] in ("DELETE", "INSERT"):
            self.events.append((words[0].lower(), words[2]))

    def _commit(self, conn):
        self.events.append(("commit", None))

    def first_transaction(self) -> List[Tuple[str, Optional[str]]]:
        return self.events[: self.events.index(("commit", None))]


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

    events = seeded["recorder"].first_transaction()
    route_lock = events.index(("lock", ROUTES))
    later = [
        index
        for index, (kind, name) in enumerate(events)
        if name == TARGETS or (name == ROUTES and kind != "lock")
    ]
    assert later and all(route_lock < index for index in later), events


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

    events = seeded["recorder"].first_transaction()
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

    events = seeded["recorder"].first_transaction()
    target_lock = events.index(("lock", TARGETS))
    assert target_lock < _first(events, PROVIDERS), events
    assert target_lock < events.index(("delete", TARGETS)), events
