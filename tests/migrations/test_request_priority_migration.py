"""The request-priority schema of the v2.4.0 bundle revision.

A nullable column on ``principals`` for a user's default and the same on
``api_keys`` for a key's grant. Both have to be nullable with no default on
every supported database: NULL means "nothing configured", which differs
from 0.
"""

import importlib.util
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from sqlalchemy.dialects import mysql, postgresql
from sqlalchemy.schema import CreateColumn

from gpustack.schemas.api_keys import ApiKey
from gpustack.schemas.principals import Principal

FORMER_GRANT_TABLE = "api_key_request_priorities"
# The two columns of the revision, each with the model column it has to match.
_COLUMNS = (
    ("principals", Principal.__table__.c.request_priority),
    ("api_keys", ApiKey.__table__.c.request_priority),
)


@pytest.fixture
def migration(monkeypatch):
    revisions = Path(__file__).resolve().parents[2] / "gpustack/migrations/versions"
    (path,) = revisions.glob("*_v2_4_0_database_changes.py")
    spec = importlib.util.spec_from_file_location("request_priority_migration", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "op", MagicMock())
    # A database that knows its tables, has never held the grant and knows
    # none of the columns. What is under test is the two columns and the
    # former grant table.
    monkeypatch.setattr(
        module, "table_exists", lambda table: table != FORMER_GRANT_TABLE
    )
    monkeypatch.setattr(module, "column_exists", lambda table, column: False)
    monkeypatch.setattr(module, "_upgrade_image_usage_columns", lambda: None)
    monkeypatch.setattr(module, "_downgrade_image_usage_columns", lambda: None)
    return module


def _priority_columns_added(module):
    return [
        (call.args[0], call.args[1])
        for call in module.op.add_column.call_args_list
        if call.args[1].name == "request_priority"
    ]


@pytest.mark.parametrize("dialect", [postgresql.dialect(), mysql.dialect()])
def test_the_columns_match_their_models_on_every_dialect(migration, dialect):
    migration.upgrade()

    added = dict(_priority_columns_added(migration))
    assert set(added) == {table for table, _ in _COLUMNS}
    for table, model_column in _COLUMNS:
        column = added[table]
        assert column.nullable and column.server_default is None
        assert str(CreateColumn(column).compile(dialect=dialect)) == str(
            CreateColumn(model_column).compile(dialect=dialect)
        )


def test_no_table_is_created(migration):
    """A grant is a column on its key, not a row of its own."""
    migration.upgrade()

    migration.op.create_table.assert_not_called()


def test_a_second_run_adds_neither_column(migration):
    """A revision may land on a database that is already partly through it."""
    migration.column_exists = lambda table, column: column == "request_priority"

    migration.upgrade()

    assert _priority_columns_added(migration) == []


def test_a_grant_left_by_an_earlier_build_is_folded_onto_its_key(migration):
    """Databases of this release, before the grant became a column, hold it
    in a table of its own: its live rows are carried over and the table goes."""
    migration.table_exists = lambda table: True

    migration.upgrade()

    (statement,) = [call.args[0] for call in migration.op.execute.call_args_list]
    # Revoked grants were soft-deleted rows, so only live ones are carried.
    assert "g.deleted_at IS NULL" in statement
    assert "g.api_key_id = api_keys.id" in statement
    migration.op.drop_table.assert_called_once_with(FORMER_GRANT_TABLE)


def test_nothing_is_folded_or_dropped_without_the_former_table(migration):
    migration.upgrade()

    migration.op.execute.assert_not_called()
    migration.op.drop_table.assert_not_called()


def test_the_downgrade_removes_both_columns(migration):
    migration.column_exists = lambda table, column: True

    migration.downgrade()

    dropped = {call.args for call in migration.op.drop_column.call_args_list}
    assert {(table, "request_priority") for table, _ in _COLUMNS} <= dropped
