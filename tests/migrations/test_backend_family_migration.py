import importlib.util
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from sqlalchemy.dialects import mysql, postgresql
from sqlalchemy.schema import CreateColumn

from gpustack.schemas.inference_backend import InferenceBackend
from gpustack.schemas.models import BackendEnum


@pytest.fixture
def migration(monkeypatch):
    revisions = Path(__file__).resolve().parents[2] / "gpustack/migrations/versions"
    (path,) = revisions.glob("*_v2_4_0_database_changes.py")
    spec = importlib.util.spec_from_file_location("backend_family_migration", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "op", MagicMock())
    return module


@pytest.mark.parametrize("dialect", [postgresql.dialect(), mysql.dialect()])
def test_backend_family_column_uses_nullable_canonical_strings(
    migration, monkeypatch, dialect
):
    monkeypatch.setattr(
        migration, "table_exists", lambda table: table == "inference_backends"
    )
    monkeypatch.setattr(migration, "column_exists", lambda table, column: False)
    migration.upgrade()

    table, column = migration.op.add_column.call_args.args
    assert table == "inference_backends"
    assert column.name == "backend_family"
    assert column.nullable and column.server_default is None

    model_column = InferenceBackend.__table__.c.backend_family
    migration_ddl = str(CreateColumn(column).compile(dialect=dialect))
    model_ddl = str(CreateColumn(model_column).compile(dialect=dialect))
    assert "VARCHAR(255)" in migration_ddl
    assert migration_ddl == model_ddl
    assert model_column.type.enum_class is BackendEnum
    type_impl = model_column.type.dialect_impl(dialect)
    bind = type_impl.bind_processor(dialect)
    read = type_impl.result_processor(dialect, None)
    for name, family in [
        ("vLLM", BackendEnum.VLLM),
        ("SGLang", BackendEnum.SGLANG),
        (None, None),
    ]:
        assert bind(family) == name
        assert read(name) is family


@pytest.mark.parametrize("has_table", [False, True])
def test_backend_family_migration_is_reversible_and_repeatable(
    migration, monkeypatch, has_table
):
    columns = set()
    monkeypatch.setattr(
        migration,
        "table_exists",
        lambda table: has_table and table == "inference_backends",
    )
    monkeypatch.setattr(migration.sa, "inspect", lambda bind: MagicMock())
    monkeypatch.setattr(
        migration, "column_exists", lambda table, column: column in columns
    )
    migration.op.add_column.side_effect = lambda table, column: columns.add(column.name)
    migration.op.drop_column.side_effect = lambda table, column: columns.remove(column)

    migration.upgrade()
    migration.upgrade()
    assert columns == ({"backend_family"} if has_table else set())
    migration.downgrade()
    migration.downgrade()
    assert not columns
    assert migration.op.add_column.call_count == int(has_table)
    assert migration.op.drop_column.call_count == int(has_table)


@pytest.mark.parametrize("pending", [None, (1,)])
def test_pending_settlements_guard_downgrade(migration, monkeypatch, pending):
    monkeypatch.setattr(
        migration, "table_exists", lambda table: table == migration.TABLE
    )
    migration.op.get_bind.return_value.execute.return_value.first.return_value = pending
    if pending:
        with pytest.raises(RuntimeError, match="Settle all pending resource usage"):
            migration.downgrade()
        migration.op.drop_table.assert_not_called()
    else:
        migration.downgrade()
        migration.op.drop_table.assert_called_once_with(migration.TABLE)
