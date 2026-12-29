"""The request-priority schema of the v2.4.0 bundle revision.

The priority as a class: a nullable ``request_priority_class_id`` on
``principals`` and on ``api_keys`` -- NULL means "nothing configured", which
differs from 0 -- and a ``request_priority_policy`` on ``principals`` that
is never NULL, so every user reads as having a policy from the moment the
column lands. The plain ``request_priority`` number an earlier build of the
release stored is not added here any more; where such a build left it, the
former grant table is folded onto it and the server's startup sync converts
and drops it.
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
# The columns of the revision, each with the model column it has to match.
_COLUMNS = (
    ("principals", Principal.__table__.c.request_priority_class_id),
    ("api_keys", ApiKey.__table__.c.request_priority_class_id),
    ("principals", Principal.__table__.c.request_priority_policy),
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
    # Indexes are asked about only on a table that already exists; the
    # default is that they are there, so that path adds nothing.
    monkeypatch.setattr(module, "index_exists", lambda table, index: True)
    # The rest of the bundle, each with its own test: stubbed so that what
    # they add to the mock is not taken for the grant's.
    for step in (
        "_upgrade_image_usage_columns",
        "_downgrade_image_usage_columns",
        "_upgrade_usage_details_status_code",
        "_downgrade_usage_details_status_code",
        "_upgrade_usage_details_request_path",
        "_downgrade_usage_details_request_path",
        "_upgrade_usage_details_request_method",
        "_downgrade_usage_details_request_method",
        "_upgrade_usage_details_tags",
        "_downgrade_usage_details_tags",
        "_upgrade_usage_details_indexes",
        "_downgrade_usage_details_indexes",
        "_upgrade_versioned_deployment_columns",
        "_downgrade_versioned_deployment_columns",
        "_consolidate_runner_artifacts",
        "_consolidate_motor_state",
        "_create_router_source_tables",
        "_drop_router_source_tables",
        "_upgrade_dashboard_usage",
        "_downgrade_dashboard_usage",
        "_upgrade_mcp_server_tables",
        "_downgrade_mcp_server_tables",
        "_upgrade_mcp_tool_tables",
        "_downgrade_mcp_tool_tables",
        "_upgrade_mcp_usage_columns",
        "_downgrade_mcp_usage_columns",
        "_add_mcp_operation_value",
    ):
        monkeypatch.setattr(module, step, lambda: None)
    return module


def _priority_columns_added(module):
    names = {model_column.name for _, model_column in _COLUMNS}
    return [
        (call.args[0], call.args[1])
        for call in module.op.add_column.call_args_list
        if call.args[1].name in names
    ]


@pytest.mark.parametrize("dialect", [postgresql.dialect(), mysql.dialect()])
def test_the_columns_match_their_models_on_every_dialect(migration, dialect):
    migration.upgrade()

    added = {
        (table, column.name): column
        for table, column in _priority_columns_added(migration)
    }
    assert set(added) == {(table, c.name) for table, c in _COLUMNS}
    for table, model_column in _COLUMNS:
        column = added[(table, model_column.name)]
        if model_column.name == "request_priority_class_id":
            assert column.nullable and column.server_default is None
        else:
            assert column.nullable is False
            assert str(column.server_default.arg) == "DECREASE_ONLY"
        assert str(CreateColumn(column).compile(dialect=dialect)) == str(
            CreateColumn(model_column).compile(dialect=dialect)
        )


def test_no_table_is_created(migration):
    """A grant is a column on its key, not a row of its own."""
    migration.upgrade()

    migration.op.create_table.assert_not_called()


def test_a_second_run_adds_neither_column(migration):
    """A revision may land on a database that is already partly through it."""
    migration.column_exists = lambda table, column: column in (
        "request_priority_class_id",
        "request_priority_policy",
    )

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
    # Aggregated: two live rows for one key made a scalar subquery abort on
    # PostgreSQL, and the fold carries the least urgent of them.
    assert "SELECT MIN(g.priority)" in statement
    migration.op.drop_table.assert_called_once_with(FORMER_GRANT_TABLE)


def test_the_former_number_columns_are_not_added(migration):
    """A database without the plain ``request_priority`` columns has nothing
    to convert, and a grant is a class rather than a number."""

    migration.upgrade()

    added = {call.args[1].name for call in migration.op.add_column.call_args_list}
    assert "request_priority" not in added


def test_nothing_is_folded_or_dropped_without_the_former_table(migration):
    migration.upgrade()

    migration.op.execute.assert_not_called()
    migration.op.drop_table.assert_not_called()


def test_the_downgrade_removes_the_class_columns_and_keeps_the_numbers(
    migration,
):
    migration.column_exists = lambda table, column: True

    migration.downgrade()

    dropped = {call.args for call in migration.op.drop_column.call_args_list}
    assert {(table, model_column.name) for table, model_column in _COLUMNS} <= dropped
    # The plain number columns stay: a build of this release reads them, and
    # each grant is written back as its number before its class goes.
    assert ("principals", "request_priority") not in dropped
    assert ("api_keys", "request_priority") not in dropped
    statements = [call.args[0] for call in migration.op.execute.call_args_list]
    assert any(
        "UPDATE principals SET request_priority = (" in s
        and "c.id = principals.request_priority_class_id" in s
        for s in statements
    )


def test_the_downgrade_needs_the_classes_table_to_write_back(migration):
    """The caller columns and the classes table land in one upgrade but not
    in one transaction: an interrupted upgrade can leave the columns naming
    classes that were never stored. The downgrade then drops the columns
    without reading a table that is not there -- the ids resolve to nothing,
    so there is no grant worth writing back."""
    migration.column_exists = lambda table, column: True
    migration.table_exists = lambda table: table != "request_priority_classes"

    migration.downgrade()

    statements = [call.args[0] for call in migration.op.execute.call_args_list]
    assert not any("request_priority_classes" in str(s) for s in statements)
    dropped = {call.args for call in migration.op.drop_column.call_args_list}
    assert {
        ("principals", "request_priority_class_id"),
        ("api_keys", "request_priority_class_id"),
    } <= dropped


def test_the_downgrade_adds_the_number_column_the_startup_sync_dropped(
    migration,
):
    migration.column_exists = lambda table, column: column != "request_priority"

    migration.downgrade()

    added = {
        (call.args[0], call.args[1].name)
        for call in migration.op.add_column.call_args_list
    }
    assert {
        ("principals", "request_priority"),
        ("api_keys", "request_priority"),
    } <= added


def test_the_mode_column_is_a_four_valued_enum_defaulting_to_off(migration):
    migration.upgrade()

    (call,) = [
        call
        for call in _mode_batch(migration).add_column.call_args_list
        if call.args[0].name == "request_priority_mode"
    ]
    (column,) = call.args
    assert column.name == "request_priority_mode"
    assert column.nullable is False
    assert str(column.server_default.arg) == "OFF"
    # The database's own spelling of the four modes, on PostgreSQL and
    # openGauss a type of this name and on MySQL and OceanBase inlined.
    assert column.type.enums == ["OFF", "AUTO", "INCREASE", "DECREASE"]
    assert column.type.name == "requestprioritymodeenum"


def test_a_second_run_adds_the_mode_column_neither(migration):
    migration.column_exists = lambda table, column: True

    migration.upgrade()

    assert _mode_batch(migration).add_column.call_args_list == []


@pytest.mark.parametrize(
    "dialect, references_the_type",
    [("postgresql", True), ("mysql", False), ("sqlite", False)],
)
def test_the_column_recreates_the_type_only_where_there_is_one_to_collide(
    migration, monkeypatch, dialect, references_the_type
):
    """PostgreSQL and openGauss get the type made explicitly, so the column
    must reference it with ``create_type=False``: the batch operation would
    otherwise emit a second CREATE TYPE and fail on the one just made. MySQL
    and OceanBase inline the enum per column, so the generic type is the
    right -- and only -- spelling there."""
    migration.op.get_bind.return_value.dialect.name = dialect

    migration.upgrade()

    (added,) = [
        call.args[0]
        for call in _mode_batch(migration).add_column.call_args_list
        if call.args[0].name == "request_priority_mode"
    ]
    create_type = getattr(added.type, "create_type", True)
    assert create_type is (False if references_the_type else True)
    assert added.type.enums == ["OFF", "AUTO", "INCREASE", "DECREASE"]
    assert added.type.name == "requestprioritymodeenum"


@pytest.mark.parametrize(
    "dialect, has_a_type",
    [("postgresql", True), ("mysql", True), ("sqlite", False)],
)
def test_the_enum_type_is_created_only_where_it_is_a_type(
    migration, monkeypatch, dialect, has_a_type
):
    create = MagicMock()
    monkeypatch.setattr(migration.sa.Enum, "create", create)
    migration.op.get_bind.return_value.dialect.name = dialect

    migration.upgrade()

    assert create.call_count == (1 if has_a_type else 0)
    if has_a_type:
        assert create.call_args.kwargs["checkfirst"] is True


def test_the_downgrade_drops_the_mode_column_and_its_type(migration, monkeypatch):
    migration.column_exists = lambda table, column: True
    drop = MagicMock()
    monkeypatch.setattr(migration.sa.Enum, "drop", drop)
    migration.op.get_bind.return_value.dialect.name = "postgresql"

    migration.downgrade()

    dropped = {call.args for call in _mode_batch(migration).drop_column.call_args_list}
    assert ("request_priority_mode",) in dropped
    assert drop.call_count == 1


def test_the_classes_table_is_created_with_its_columns_and_lookups(migration):
    # The mock fixture answers "exists" for every table; this one has to be
    # absent for the step to run.
    migration.table_exists = lambda table: table not in (
        "request_priority_classes",
        "api_key_request_priorities",
    )
    migration.index_exists = lambda table, index: False

    migration.upgrade()

    (call,) = [
        call
        for call in migration.op.create_table.call_args_list
        if call.args[0] == "request_priority_classes"
    ]
    columns = {
        column.name: column for column in call.args[1:] if hasattr(column, "name")
    }
    assert columns["name"].nullable is False
    assert columns["builtin"].nullable is False
    assert columns["builtin"].server_default is not None
    # The default mark: NOT NULL with a default, so every row has one.
    assert columns["is_default"].nullable is False
    assert columns["is_default"].server_default is not None
    # A name and a value each belong to one class: both are looked up.
    batch = _mode_batch(migration)
    unique_lookups = {
        call.args[1][0]: call.kwargs["unique"]
        for call in batch.create_index.call_args_list
        if call.args[0].startswith("ix_request_priority_classes_")
    }
    assert unique_lookups == {"name": True, "value": True}


def test_a_table_from_an_earlier_build_gets_its_indexes(migration):
    """The table shipped in this release before its two unique indexes did,
    or before the default mark: a database from that build has the table and
    not them, and the revision adds what is missing rather than returning."""
    migration.index_exists = lambda table, index: False

    migration.upgrade()

    lookups = {
        call.args[1][0]: call.kwargs["unique"]
        for call in _mode_batch(migration).create_index.call_args_list
        if call.args[0].startswith("ix_request_priority_classes_")
    }
    assert lookups == {"name": True, "value": True}


# ``models.request_priority_mode`` is written through a batch, so it is read
# off the batch context the mock hands back rather than off ``op`` itself.
def _mode_batch(module):
    return module.op.batch_alter_table.return_value.__enter__.return_value
