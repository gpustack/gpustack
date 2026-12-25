"""Cache-service column typing checks.

The cache_services migration creates ``state`` as VARCHAR. These tests
pin the ORM columns to plain strings so PostgreSQL never renders
native-enum casts (``$1::cacheservicestateenum``) that the database has
no type for, and so values are stored as the enum values, not the enum
member names.
"""

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql
from sqlmodel import select

from gpustack.schemas.cache_services import (
    CacheService,
    CacheServiceInstance,
    CacheServiceStateEnum,
)


def test_state_columns_are_plain_strings():
    for column in (
        CacheService.__table__.c.state,
        CacheServiceInstance.__table__.c.state,
    ):
        assert isinstance(column.type, sa.String)
        assert isinstance(column.type, sa.Enum)
        assert not column.type.native_enum
        assert not column.type.create_constraint


def test_enum_filters_compile_to_string_binds_on_postgresql():
    statement = select(CacheService).where(
        CacheService.state == CacheServiceStateEnum.RUNNING,
    )
    compiled = statement.compile(
        dialect=postgresql.asyncpg.dialect(),
        compile_kwargs={"render_postcompile": True},
    )

    assert "::cacheservicestateenum" not in str(compiled)
    assert "running" in compiled.params.values()


def test_instance_enum_filters_compile_to_string_binds_on_postgresql():
    statement = select(CacheServiceInstance).where(
        CacheServiceInstance.state == CacheServiceStateEnum.RUNNING,
    )
    compiled = statement.compile(
        dialect=postgresql.asyncpg.dialect(),
        compile_kwargs={"render_postcompile": True},
    )

    assert "::cacheservicestateenum" not in str(compiled)
    assert "running" in compiled.params.values()
