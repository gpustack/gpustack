from datetime import date, datetime
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.routes.usage import (
    USAGE_GROUP_BY_API_KEY,
    _exclude_incomplete_api_key_identity,
    _existing_entity_ids,
    _filter_condition,
    _row_dimension,
)
from gpustack.schemas.api_keys import ApiKey
from gpustack.schemas.deleted_api_keys import DeletedApiKey
from gpustack.schemas.model_usage import ModelUsage
from gpustack.schemas.principals import Principal, PrincipalType
from gpustack.schemas.usage import UsageFilterItem


@pytest.mark.parametrize(
    "mode, expected_ids",
    [
        ("standard", [1, 6]),
        ("empty_string_is_null", [1, 6]),
        ("pad_space", [1]),
    ],
)
def test_usage_api_key_filter_keeps_complete_identities(mode, expected_ids):
    engine = create_engine("sqlite://")
    collation = "RTRIM" if mode == "pad_space" else "BINARY"
    with engine.begin() as connection:
        connection.exec_driver_sql(
            "CREATE TABLE model_usages "
            f"(id INTEGER PRIMARY KEY, api_key_name TEXT COLLATE {collation}, "
            f"access_key TEXT COLLATE {collation})"
        )
        rows = [
            (1, "named key", "fixture-key"),
            (2, None, "fixture-key"),
            (3, "", "fixture-key"),
            (4, "named key", None),
            (5, "named key", ""),
            (6, " ", "fixture-key"),
        ]
        if mode == "empty_string_is_null":
            rows = [
                tuple(None if value == "" else value for value in row) for row in rows
            ]
        connection.exec_driver_sql("INSERT INTO model_usages VALUES (?, ?, ?)", rows)

        if mode == "empty_string_is_null":
            # Model openGauss A-mode empty-string binding without a database service.
            @event.listens_for(connection, "before_cursor_execute", retval=True)
            def empty_bindings_as_null(
                conn, cursor, statement, parameters, context, executemany
            ):
                return statement, tuple(
                    None if value == "" else value for value in parameters
                )

        statement = _exclude_incomplete_api_key_identity(select(ModelUsage.id))
        ids = connection.execute(statement.order_by(ModelUsage.id)).scalars().all()
        assert ids == expected_ids


@pytest.mark.asyncio
async def test_a_deleted_key_is_tagged_deleted_and_stays_filterable_by_id():
    """A deleted key is gone from api_keys and kept in deleted_api_keys. The
    breakdown and the filter options tag it (Deleted) through the live-id
    lookup, and the by-id filter reads model_usages, so its rows are still
    selected."""
    engine = create_async_engine("sqlite+aiosqlite://")
    async with engine.begin() as conn:
        for table in (Principal, ApiKey, DeletedApiKey, ModelUsage):
            await conn.run_sync(table.__table__.create)
    try:
        async with AsyncSession(engine, expire_on_commit=False) as session:
            session.add(
                Principal(id=1, name="alice", kind=PrincipalType.USER, is_admin=False)
            )
            session.add(
                ApiKey(
                    id=1,
                    name="live",
                    user_id=1,
                    owner_principal_id=1,
                    access_key="ak-live",
                    hashed_secret_key="h1",
                )
            )
            session.add(
                DeletedApiKey(
                    id=2,
                    access_key="ak-old",
                    name="old-key",
                    is_custom=True,
                    user_id=1,
                    owner_principal_id=1,
                    deleted_at=datetime(2026, 1, 1),
                )
            )
            session.add(
                ModelUsage(
                    id=1,
                    date=date(2026, 1, 1),
                    model_name="qwen3-0.6b",
                    prompt_token_count=1,
                    completion_token_count=1,
                    request_count=1,
                    user_id=1,
                    user_name="alice",
                    api_key_id=2,
                    api_key_name="old-key",
                    access_key="ak-old",
                    api_key_is_custom=True,
                )
            )
            await session.commit()

            existing = await _existing_entity_ids(session, ApiKey, [1, 2])
            assert existing == {1}
            row = SimpleNamespace(
                group_api_key_id=2,
                group_api_key_name="old-key",
                group_user_id=1,
                group_user_name="alice",
            )
            dimension = _row_dimension(USAGE_GROUP_BY_API_KEY, row, existing)
            assert dimension.deleted is True
            assert dimension.identity.current.api_key_id == 2

            condition = _filter_condition(
                USAGE_GROUP_BY_API_KEY, UsageFilterItem(identity=dimension.identity)
            )
            selected = (
                await session.exec(select(ModelUsage.id).where(condition))
            ).all()
            assert selected == [1]
    finally:
        await engine.dispose()
