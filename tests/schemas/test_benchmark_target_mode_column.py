"""The `target_mode` column stores the enum VALUE, not its member name.

`target_mode` and `load_type` on `benchmarks` use a non-native VARCHAR-backed
Enum with `values_callable` so persisted rows hold enum values
(`'model_instance'`, `'route'`) rather than member names (`'INSTANCE'`), with
no native database enum type or CHECK constraint, while hydrating back as the
declared Python Enum.
"""

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from gpustack.schemas.benchmark import Benchmark, BenchmarkTargetModeEnum


def test_target_mode_column_stores_the_value_not_the_member_name():
    column = Benchmark.__table__.c["target_mode"]
    assert isinstance(column.type, sa.String)
    assert isinstance(column.type, sa.Enum)
    assert not column.type.native_enum
    assert not column.type.create_constraint
    assert list(column.type.enums) == [m.value for m in BenchmarkTargetModeEnum]

    dialect = postgresql.asyncpg.dialect()
    type_impl = column.type.dialect_impl(dialect)
    bind = type_impl.bind_processor(dialect)
    read = type_impl.result_processor(dialect, None)
    assert bind(BenchmarkTargetModeEnum.INSTANCE) == "model_instance"
    assert read("model_instance") is BenchmarkTargetModeEnum.INSTANCE


def test_target_mode_column_matches_load_type():
    """One convention per table, so a reader does not have to check each field."""
    target_mode = Benchmark.__table__.c["target_mode"]
    load_type = Benchmark.__table__.c["load_type"]
    assert type(target_mode.type) is type(load_type.type)


def test_the_migration_backfill_is_a_readable_value():
    """`'model_instance'` — what the migration writes — round-trips as the enum."""
    assert BenchmarkTargetModeEnum("model_instance") is BenchmarkTargetModeEnum.INSTANCE
    assert BenchmarkTargetModeEnum.INSTANCE.value == "model_instance"
    assert BenchmarkTargetModeEnum.ROUTE.value == "route"
