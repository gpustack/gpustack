import importlib.util
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from sqlalchemy.dialects import mysql, postgresql
from sqlalchemy.schema import CreateColumn

from gpustack.schemas.workers import Worker


@pytest.fixture
def migration(monkeypatch):
    revisions = Path(__file__).resolve().parents[2] / "gpustack/migrations/versions"
    (path,) = revisions.glob("*_v2_4_0_database_changes.py")
    spec = importlib.util.spec_from_file_location(
        "worker_registration_idempotency_migration", path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "op", MagicMock())
    return module


@pytest.mark.parametrize("dialect", [postgresql.dialect(), mysql.dialect()])
def test_worker_registration_idempotency_columns_match_model_ddl(
    migration, monkeypatch, dialect
):
    monkeypatch.setattr(migration, "table_exists", lambda table: table == "workers")
    monkeypatch.setattr(migration, "column_exists", lambda table, column: False)
    monkeypatch.setattr(migration, "index_exists", lambda table, index: False)

    migration._upgrade_worker_registration_idempotency()

    added = {
        call.args[1].name: call.args[1]
        for call in migration.op.add_column.call_args_list
    }
    assert set(added) == {
        "registration_idempotency_key",
        "registration_idempotency_expires_at",
    }
    for name, column in added.items():
        assert column.nullable and column.server_default is None
        model_column = Worker.__table__.c[name]
        migration_ddl = str(CreateColumn(column).compile(dialect=dialect))
        model_ddl = str(CreateColumn(model_column).compile(dialect=dialect))
        assert migration_ddl == model_ddl

    migration.op.create_index.assert_called_once_with(
        "ix_workers_registration_idempotency_key",
        "workers",
        ["registration_idempotency_key"],
        unique=True,
    )


@pytest.mark.parametrize("has_table", [False, True])
def test_worker_registration_idempotency_migration_is_reversible_and_repeatable(
    migration, monkeypatch, has_table
):
    columns = set()
    indexes = set()
    monkeypatch.setattr(
        migration,
        "table_exists",
        lambda table: has_table and table == "workers",
    )
    monkeypatch.setattr(
        migration, "column_exists", lambda table, column: column in columns
    )
    monkeypatch.setattr(
        migration, "index_exists", lambda table, index: index in indexes
    )
    migration.op.add_column.side_effect = lambda table, column: columns.add(column.name)
    migration.op.drop_column.side_effect = lambda table, column: columns.remove(column)
    migration.op.create_index.side_effect = lambda name, table, cols, **kw: indexes.add(
        name
    )
    migration.op.drop_index.side_effect = lambda name, **kw: indexes.remove(name)

    migration._upgrade_worker_registration_idempotency()
    migration._upgrade_worker_registration_idempotency()
    if has_table:
        assert columns == {
            "registration_idempotency_key",
            "registration_idempotency_expires_at",
        }
        assert indexes == {"ix_workers_registration_idempotency_key"}
    else:
        assert not columns and not indexes

    migration._downgrade_worker_registration_idempotency()
    migration._downgrade_worker_registration_idempotency()
    assert not columns and not indexes
    assert migration.op.add_column.call_count == (2 if has_table else 0)
    assert migration.op.drop_column.call_count == (2 if has_table else 0)
    assert migration.op.create_index.call_count == (1 if has_table else 0)
    assert migration.op.drop_index.call_count == (1 if has_table else 0)
