"""The request-priority schema of the v2.4.0 bundle revision.

A column on ``principals`` for a user's default, and the table of per-key
grants. The column has to be nullable with no default on every supported
database -- NULL means "nothing configured", which differs from 0 -- and the
table has to follow the key out of existence.
"""

import importlib.util
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from sqlalchemy import Column, Integer, MetaData, Table, UniqueConstraint
from sqlalchemy.dialects import mysql, postgresql
from sqlalchemy.schema import CreateColumn, CreateTable

from gpustack.schemas.api_key_request_priorities import APIKeyRequestPriority
from gpustack.schemas.principals import Principal

_TABLE = APIKeyRequestPriority.__table__


@pytest.fixture
def migration(monkeypatch):
    revisions = Path(__file__).resolve().parents[2] / "gpustack/migrations/versions"
    (path,) = revisions.glob("*_v2_4_0_database_changes.py")
    spec = importlib.util.spec_from_file_location("request_priority_migration", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "op", MagicMock())
    # Every other table of the revision is present and complete; what is
    # under test is the request-priority column and the grant table.
    monkeypatch.setattr(module, "table_exists", lambda table: table != _TABLE.name)
    monkeypatch.setattr(module, "column_exists", lambda table, column: False)
    monkeypatch.setattr(module, "_upgrade_image_usage_columns", lambda: None)
    monkeypatch.setattr(module, "_downgrade_image_usage_columns", lambda: None)
    return module


@pytest.mark.parametrize("dialect", [postgresql.dialect(), mysql.dialect()])
def test_the_users_column_matches_the_model_on_every_dialect(migration, dialect):
    migration.upgrade()

    (column,) = [
        call.args[1]
        for call in migration.op.add_column.call_args_list
        if call.args[1].name == "request_priority"
    ]
    assert migration.op.add_column.call_args.args == ("principals", column)

    assert column.nullable and column.server_default is None
    assert str(CreateColumn(column).compile(dialect=dialect)) == str(
        CreateColumn(Principal.__table__.c.request_priority).compile(dialect=dialect)
    )


@pytest.mark.parametrize("dialect", [postgresql.dialect(), mysql.dialect()])
def test_the_grants_table_matches_the_model_on_every_dialect(migration, dialect):
    """What the revision hands Alembic declares what the model does: the
    columns and their nullability, the one-grant-per-key constraint, and both
    references with their delete rules. Compared structurally -- column order
    and type spellings are the dialect's business, not the revision's."""
    migration.upgrade()

    migration.op.create_table.assert_called_once()
    name, *elements = migration.op.create_table.call_args.args

    assert name == _TABLE.name
    # The references need their targets to resolve: bare ids stand in for
    # the two tables the grant points at, which the revision assumes exist.
    metadata = MetaData()
    Table("api_keys", metadata, Column("id", Integer, primary_key=True))
    Table("principals", metadata, Column("id", Integer, primary_key=True))
    migrated = Table(name, metadata, *elements)
    # Compiles on the dialect at all.
    str(CreateTable(migrated).compile(dialect=dialect))

    def shape(table):
        return (
            {c.name: c.nullable for c in table.columns},
            {
                (fk.parent.name, fk.target_fullname, fk.ondelete)
                for fk in table.foreign_keys
            },
            {
                tuple(c.name for c in constraint.columns)
                for constraint in table.constraints
                if isinstance(constraint, UniqueConstraint)
            },
        )

    assert shape(migrated) == shape(_TABLE)
    assert shape(_TABLE)[2] == {("api_key_id",)}


def test_a_second_run_adds_neither_the_column_nor_the_table(migration):
    """A revision may land on a database that is already partly through it."""
    added = [_TABLE.name, ("principals", "request_priority")]
    migration.table_exists = lambda table: table in added
    migration.column_exists = lambda table, column: (table, column) in added

    migration.upgrade()

    migration.op.create_table.assert_not_called()
    assert [
        call.args
        for call in migration.op.add_column.call_args_list
        if call.args[1].name == "request_priority"
    ] == []


def test_the_downgrade_removes_both(migration):
    """Dropping the grant table first: it holds the column no other table
    refers to, and the order keeps the downgrade one that can be re-run."""
    migration.table_exists = lambda table: True
    migration.column_exists = lambda table, column: True
    migration.upgrade()

    migration.downgrade()

    migration.op.drop_table.assert_called_once_with(_TABLE.name)
    dropped = [call.args for call in migration.op.drop_column.call_args_list]
    assert ("principals", "request_priority") in dropped
