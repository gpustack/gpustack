"""Verify bounded negative caching for missing API keys and model routes."""

import asyncio

import pytest
from sqlalchemy import event as sa_event
from sqlalchemy import insert as sa_insert
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import SQLModel
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.auth import get_user_from_api_token
from gpustack.schemas.api_keys import ApiKey
from gpustack.schemas.clusters import Cluster
from gpustack.schemas.model_routes import (
    AccessPolicyEnum,
    ModelRoute,
    ModelRouteTarget,
    TargetStateEnum,
)
from gpustack.schemas.models import Model
from gpustack.schemas.principals import Principal, PrincipalType
from gpustack.security import generate_access_key, generate_secret_key, get_secret_hash
from gpustack.server.bus import Event, EventType, event_bus
from gpustack.server.cache import cache, locked_cached
from gpustack.server.services import APIKeyService, ModelRouteService


async def _setup_auth_db():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(
            lambda c: SQLModel.metadata.create_all(
                c,
                tables=[
                    Principal.__table__,
                    ApiKey.__table__,
                    Cluster.__table__,
                    Model.__table__,
                    ModelRoute.__table__,
                    ModelRouteTarget.__table__,
                ],
            )
        )
    return engine


@pytest.mark.asyncio
async def test_invalid_api_token_negative_caches_missing_keys_and_invalidates_on_create():
    await cache.clear()
    engine = await _setup_auth_db()
    queries = []

    def _record_sql(_conn, _cursor, statement, _params, _ctx, _many):
        if "FROM api_keys" in statement:
            queries.append(statement)

    sa_event.listen(engine.sync_engine, "before_cursor_execute", _record_sql)
    try:
        access_key = generate_access_key()
        secret_key = generate_secret_key()
        token = f"gpustack_{access_key}_{secret_key}"

        async with AsyncSession(engine, expire_on_commit=False) as session:
            user1, key1 = await get_user_from_api_token(session, token)
            assert (user1, key1) == (None, None)
            first_pass_queries = len(queries)
            assert first_pass_queries == 3

            # Second lookup for the same missing token and absent legacy markers
            # must be served from the negative cache with zero SQL queries.
            queries.clear()
            user2, key2 = await get_user_from_api_token(session, token)
            assert (user2, key2) == (None, None)
            assert queries == []

            # A brand-new unknown access_key only queries its own access_key once
            # because the absent legacy markers (__legacy_token__ and "") remain cached.
            other_token = f"gpustack_{generate_access_key()}_{generate_secret_key()}"
            queries.clear()
            user3, key3 = await get_user_from_api_token(session, other_token)
            assert (user3, key3) == (None, None)
            assert len(queries) == 1

            # Creating a real ApiKey with that access_key must immediately evict
            # its negative cache entry so it resolves on the very next lookup.
            owner = Principal(
                name="alice",
                kind=PrincipalType.USER,
                is_active=True,
                is_admin=False,
            )
            session.add(owner)
            await session.commit()
            await session.refresh(owner)

            created_key = await ApiKey.create(
                session,
                ApiKey(
                    name="k1",
                    access_key=access_key,
                    hashed_secret_key=get_secret_hash(secret_key),
                    user_id=owner.id,
                    owner_principal_id=owner.id,
                ),
            )
            resolved = await APIKeyService(session).get_by_access_key(access_key)
            assert resolved is not None
            assert resolved.id == created_key.id
    finally:
        sa_event.remove(engine.sync_engine, "before_cursor_execute", _record_sql)
        await cache.clear()
        await engine.dispose()


@pytest.mark.asyncio
async def test_missing_model_route_auth_info_is_negative_cached_and_evicted_on_create():
    await cache.clear()
    engine = await _setup_auth_db()
    queries = []

    def _record_sql(_conn, _cursor, statement, _params, _ctx, _many):
        if "FROM model_routes" in statement or "FROM principals" in statement:
            queries.append(statement)

    sa_event.listen(engine.sync_engine, "before_cursor_execute", _record_sql)
    try:
        async with AsyncSession(engine, expire_on_commit=False) as session:
            platform_org = Principal(
                id=1,
                name="platform",
                kind=PrincipalType.ORG,
                is_active=True,
                is_admin=False,
            )
            session.add(platform_org)
            await session.commit()

            svc = ModelRouteService(session)
            queries.clear()
            assert await svc.get_model_auth_info_by_name("nonexistent-model") is None
            assert len(queries) >= 1

            queries.clear()
            assert await svc.get_model_auth_info_by_name("nonexistent-model") is None
            assert queries == []

            # Creating the route + target must evict the negative cache entry.
            route = await ModelRoute.create(
                session,
                ModelRoute(
                    name="nonexistent-model",
                    owner_principal_id=1,
                    access_policy=AccessPolicyEnum.PUBLIC,
                    targets=1,
                    ready_targets=1,
                ),
            )
            await ModelRouteTarget.create(
                session,
                ModelRouteTarget(
                    name="t1",
                    route_id=route.id,
                    route_name=route.name,
                    state=TargetStateEnum.ACTIVE,
                    weight=100,
                ),
            )
            info = await svc.get_model_auth_info_by_name("nonexistent-model")
            assert info == (AccessPolicyEnum.PUBLIC, "static_token_not_found")
    finally:
        sa_event.remove(engine.sync_engine, "before_cursor_execute", _record_sql)
        await cache.clear()
        await engine.dispose()


@pytest.mark.asyncio
async def test_key_created_on_another_server_resolves_once_its_event_arrives():
    """A cross-server event names the row by id only, never by access key."""
    await cache.clear()
    engine = await _setup_auth_db()
    access_key = generate_access_key()
    try:
        async with AsyncSession(engine, expire_on_commit=False) as session:
            service = APIKeyService(session)
            assert await service.get_by_access_key(access_key) is None

            await session.execute(
                sa_insert(ApiKey).values(
                    id=1,
                    name="k1",
                    access_key=access_key,
                    hashed_secret_key="hash",
                    user_id=1,
                    scope=[],
                )
            )
            await session.commit()
            assert await service.get_by_access_key(access_key) is None

            event_bus._notify_remote_listeners(
                "apikey", Event(type=EventType.CREATED, data={"id": 1}, id=1)
            )
            resolved = await service.get_by_access_key(access_key)
            assert resolved is not None and resolved.id == 1
    finally:
        await cache.clear()
        await engine.dispose()


@pytest.mark.asyncio
async def test_miss_in_flight_while_the_cache_is_cleared_is_not_stored():
    rows = {}
    started, release = asyncio.Event(), asyncio.Event()

    @locked_cached(negative_ttl=60)
    async def lookup(name):
        found = rows.get(name)
        started.set()
        await release.wait()
        return found

    first = asyncio.create_task(lookup("in-flight-miss"))
    await started.wait()
    rows["in-flight-miss"] = "created"
    lookup.negative_cache.clear()
    release.set()

    assert await first is None
    assert await lookup("in-flight-miss") == "created"
    await cache.clear()
