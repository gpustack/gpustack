"""Verify /token-auth hot-path caching for RequestPriorityClass, marker refresh,
and gateway key-ref assertions."""

from types import SimpleNamespace
import pytest
from sqlalchemy import event as sa_event
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import SQLModel
from sqlmodel.ext.asyncio.session import AsyncSession
from starlette.datastructures import Headers

from gpustack.api.auth import (
    GATEWAY_ASSERTED_KEY_REF_HEADER,
    GATEWAY_AUTH_TOKEN_HEADER,
    authenticate_gateway_asserted_identity,
)
from gpustack.routes.token import _marker_caller
from gpustack.schemas.api_keys import ApiKey
from gpustack.schemas.clusters import Cluster
from gpustack.schemas.config import GatewayModeEnum
from gpustack.schemas.principals import Principal, PrincipalType
from gpustack.schemas.request_priority_classes import (
    RequestPriorityClass,
    request_priority_class_values,
)
from gpustack.schemas.workers import Worker
from gpustack.security import generate_access_key, generate_secret_key, get_secret_hash
from gpustack.server.cache import cache
from gpustack.server.services import APIKeyService


async def _setup_hot_path_db():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(
            lambda c: SQLModel.metadata.create_all(
                c,
                tables=[
                    Principal.__table__,
                    Cluster.__table__,
                    Worker.__table__,
                    ApiKey.__table__,
                    RequestPriorityClass.__table__,
                ],
            )
        )
    return engine


@pytest.mark.asyncio
async def test_request_priority_class_values_caches_and_invalidates_on_update():
    await cache.clear()
    engine = await _setup_hot_path_db()
    queries = []

    def _record_sql(_conn, _cursor, statement, _params, _ctx, _many):
        if "FROM request_priority_classes" in statement:
            queries.append(statement)

    sa_event.listen(engine.sync_engine, "before_cursor_execute", _record_sql)
    try:
        async with AsyncSession(engine, expire_on_commit=False) as session:
            cls_row = await RequestPriorityClass.create(
                session,
                RequestPriorityClass(name="elevated", value=20, builtin=True),
            )
            queries.clear()

            first = await request_priority_class_values(session, [cls_row.id])
            assert first == {cls_row.id: 20}
            assert len(queries) == 1

            queries.clear()
            second = await request_priority_class_values(session, [cls_row.id])
            assert second == {cls_row.id: 20}
            assert queries == []

            # Updating the class value must immediately invalidate the cache.
            await cls_row.update(session, {"value": 35})
            updated = await request_priority_class_values(session, [cls_row.id])
            assert updated == {cls_row.id: 35}
    finally:
        sa_event.remove(engine.sync_engine, "before_cursor_execute", _record_sql)
        await cache.clear()
        await engine.dispose()


@pytest.mark.asyncio
async def test_marker_caller_and_asserted_key_ref_use_in_memory_caches_when_warm():
    await cache.clear()
    engine = await _setup_hot_path_db()
    queries = []

    def _record_sql(_conn, _cursor, statement, _params, _ctx, _many):
        if any(
            tbl in statement
            for tbl in (
                "FROM principals",
                "FROM api_keys",
                "FROM request_priority_classes",
            )
        ):
            queries.append(statement)

    try:
        async with AsyncSession(engine, expire_on_commit=False) as session:
            p_cls = await RequestPriorityClass.create(
                session,
                RequestPriorityClass(name="urgent", value=40, builtin=True),
            )
            user = await Principal.create(
                session,
                Principal(
                    name="bob",
                    kind=PrincipalType.USER,
                    is_active=True,
                    is_admin=False,
                    request_priority_class_id=p_cls.id,
                ),
            )
            ak_val = generate_access_key()
            sk_val = generate_secret_key()
            key = await ApiKey.create(
                session,
                ApiKey(
                    name="bob-key",
                    access_key=ak_val,
                    hashed_secret_key=get_secret_hash(sk_val),
                    user_id=user.id,
                    owner_principal_id=user.id,
                    request_priority_class_id=p_cls.id,
                ),
            )

            marker = {
                "consumer": f"{ak_val}.gpustack-{user.id}",
                "key": key.id,
            }

            def _make_asserted_req():
                cfg = SimpleNamespace(
                    gateway_mode=GatewayModeEnum.embedded,
                    get_derived_gateway_token=lambda: "gw-secret",
                )
                app = SimpleNamespace(
                    state=SimpleNamespace(server_config=cfg, plugins=[])
                )
                return SimpleNamespace(
                    app=app,
                    state=SimpleNamespace(),
                    headers=Headers(
                        {
                            GATEWAY_AUTH_TOKEN_HEADER: "gw-secret",
                            GATEWAY_ASSERTED_KEY_REF_HEADER: str(key.id),
                        }
                    ),
                )

            # Warm caches on the first call.
            prio1, key1 = await _marker_caller(session, marker)
            assert prio1 == 40
            assert key1 is not None and key1.id == key.id

            u1, k1 = await authenticate_gateway_asserted_identity(
                _make_asserted_req(), session
            )
            assert u1 is not None and u1.id == user.id
            assert k1 is not None and k1.id == key.id

            # Subsequent calls must execute zero SQL queries against principals,
            # api_keys, or request_priority_classes.
            sa_event.listen(engine.sync_engine, "before_cursor_execute", _record_sql)
            try:
                prio2, key2 = await _marker_caller(session, marker)
                assert prio2 == 40
                assert key2 is not None and key2.id == key.id

                u2, k2 = await authenticate_gateway_asserted_identity(
                    _make_asserted_req(), session
                )
                assert u2 is not None and u2.id == user.id
                assert k2 is not None and k2.id == key.id
                assert queries == []
            finally:
                sa_event.remove(
                    engine.sync_engine, "before_cursor_execute", _record_sql
                )

            # Deleting the API key must evict APIKeyService.get_by_id immediately.
            await APIKeyService(session).delete(key)
            assert await _marker_caller(session, marker) == (None, None)
            assert await authenticate_gateway_asserted_identity(
                _make_asserted_req(), session
            ) == (None, None)
    finally:
        await cache.clear()
        await engine.dispose()
