"""``model_usage_details.report_id`` — the dedup id the gateway plugin sends.

The column is a step of the v2.4.0 bundle. It has to land on the hot AND the
archive table: the archiver mirrors the two column lists and refuses to start
when they differ. Only the hot table is indexed, uniquely — it is the table
ingest writes, so the index is what refuses a duplicate that slips past the
in-process checks. Existing rows are NULL on both tables, and NULL takes no
part in a unique index, so the index builds over them as they are.
"""

import importlib.util
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy.dialects import mysql, postgresql
from sqlalchemy.schema import CreateColumn

import gpustack.migrations.utils as migration_utils

HOT_TABLE = "model_usage_details"
ARCHIVE_TABLE = "model_usage_details_archive"
TABLES = (HOT_TABLE, ARCHIVE_TABLE)
UNIQUE_INDEX = "uq_model_usage_details_report_id"

_path = (
    Path(__file__).resolve().parents[2]
    / "gpustack/migrations/versions"
    / "2026_11_26_1000-b6e37a509d24_v2_4_0_database_changes.py"
)


def _load():
    assert _path.exists(), "The report_id column requires a migration"
    spec = importlib.util.spec_from_file_location("v2_4_0_changes_report_id", _path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def migration(monkeypatch):
    """The bundle with only the two per-request tables in the database, so
    the other steps stay out of the calls this file asserts on."""
    module = _load()
    op = MagicMock()
    # One context manager per ``batch_alter_table`` call, remembering its
    # table: a shared return value would pool every step's calls into one
    # list and the per-table assertions could not tell them apart.
    batches = []

    def _batch(table_name, *args, **kwargs):
        context = MagicMock()
        context.table_name = table_name
        batches.append(context)
        return context

    op.batch_alter_table.side_effect = _batch
    monkeypatch.setattr(module, "op", op)
    module._batches = batches
    monkeypatch.setattr(module, "table_exists", lambda name: name in TABLES)
    monkeypatch.setattr(module, "column_exists", lambda *args: False)
    monkeypatch.setattr(module, "index_exists", lambda *args: False)
    return module


def _added_columns(migration):
    """``(table_name, column)`` for every column the upgrade added."""
    return [
        (context.table_name, call.args[0])
        for context in migration._batches
        for call in context.__enter__.return_value.add_column.call_args_list
    ]


def _dropped_columns(migration):
    """``(table_name, column_name)`` for every column the downgrade dropped."""
    return [
        (context.table_name, call.args[0])
        for context in migration._batches
        for call in context.__enter__.return_value.drop_column.call_args_list
    ]


def test_the_bundle_upgrade_adds_the_column_to_both_tables(migration):
    migration.upgrade()

    added = {
        (table, column.name)
        for table, column in _added_columns(migration)
        if column.name == "report_id"
    }
    assert added == {(HOT_TABLE, "report_id"), (ARCHIVE_TABLE, "report_id")}


@pytest.mark.parametrize("dialect", [postgresql.dialect(), mysql.dialect()])
def test_the_column_is_a_nullable_64_character_string(migration, dialect):
    migration._upgrade_usage_details_report_id()

    columns = [column for _, column in _added_columns(migration)]
    assert len(columns) == len(TABLES)
    for column in columns:
        assert column.nullable
        assert column.server_default is None
        ddl = str(CreateColumn(column).compile(dialect=dialect))
        assert "VARCHAR(64)" in ddl
        assert "NOT NULL" not in ddl


def test_only_the_hot_table_is_indexed_and_uniquely(migration):
    migration._upgrade_usage_details_report_id()

    (index,) = migration.op.create_index.call_args_list
    assert index.args[0] == UNIQUE_INDEX
    assert index.args[1] == HOT_TABLE
    assert index.args[2] == ["report_id"]
    assert index.kwargs["unique"] is True


def test_the_step_skips_a_table_that_already_carries_the_column(migration, monkeypatch):
    monkeypatch.setattr(
        migration, "column_exists", lambda table, col: table == ARCHIVE_TABLE
    )
    migration._upgrade_usage_details_report_id()

    added = {(table, column.name) for table, column in _added_columns(migration)}
    assert added == {(HOT_TABLE, "report_id")}


def test_the_step_skips_an_index_that_already_exists(migration, monkeypatch):
    monkeypatch.setattr(migration, "index_exists", lambda *args: True)
    migration._upgrade_usage_details_report_id()

    assert migration.op.create_index.call_args_list == []


def test_the_step_skips_a_missing_table(migration, monkeypatch):
    monkeypatch.setattr(migration, "table_exists", lambda name: name != ARCHIVE_TABLE)
    migration._upgrade_usage_details_report_id()

    added = {(table, column.name) for table, column in _added_columns(migration)}
    assert added == {(HOT_TABLE, "report_id")}


def test_the_bundle_downgrade_drops_the_index_and_both_columns(migration, monkeypatch):
    monkeypatch.setattr(migration, "column_exists", lambda *args: True)
    monkeypatch.setattr(migration, "index_exists", lambda *args: True)
    migration.downgrade()

    dropped_index = [
        call
        for call in migration.op.drop_index.call_args_list
        if call.args[0] == UNIQUE_INDEX
    ]
    assert len(dropped_index) == 1
    assert dropped_index[0].kwargs["table_name"] == HOT_TABLE
    assert {
        (table, name)
        for table, name in _dropped_columns(migration)
        if name == "report_id"
    } == {
        (HOT_TABLE, "report_id"),
        (ARCHIVE_TABLE, "report_id"),
    }


# ---------------------------------------------------------------------------
# The step run for real, against a database that already holds rows.
# ---------------------------------------------------------------------------


@pytest.fixture
def connection():
    engine = sa.create_engine("sqlite://")
    conn = engine.connect()
    metadata = sa.MetaData()
    for table in TABLES:
        sa.Table(
            table,
            metadata,
            sa.Column("id", sa.Integer, primary_key=True),
            sa.Column("model_name", sa.String(255)),
        )
    metadata.create_all(conn)
    try:
        yield conn
    finally:
        conn.close()
        engine.dispose()


@pytest.fixture
def real_migration(connection, monkeypatch):
    module = _load()
    operations = Operations(MigrationContext.configure(connection))
    # The revision's own ``op`` and the one the existence helpers in
    # ``gpustack.migrations.utils`` read are separate imports of the same
    # proxy, so both have to point at this connection.
    monkeypatch.setattr(module, "op", operations)
    monkeypatch.setattr(migration_utils, "op", operations)
    return module


def _columns(connection, table):
    return {col["name"] for col in sa.inspect(connection).get_columns(table)}


def _indexes(connection, table):
    return {ix["name"]: ix for ix in sa.inspect(connection).get_indexes(table)}


def test_the_step_runs_on_a_database_that_already_holds_rows(
    real_migration, connection
):
    for table in TABLES:
        connection.execute(
            sa.text(f"INSERT INTO {table} (id, model_name) VALUES (1, 'qwen3-0.6b')")
        )
    connection.commit()

    real_migration._upgrade_usage_details_report_id()

    for table in TABLES:
        assert "report_id" in _columns(connection, table)
        # Every pre-existing row reads as absent rather than as some
        # invented id.
        rows = connection.execute(sa.text(f"SELECT report_id FROM {table}")).all()
        assert rows == [(None,)]


def test_the_index_is_unique_on_the_hot_table_and_absent_from_the_archive(
    real_migration, connection
):
    real_migration._upgrade_usage_details_report_id()

    hot_indexes = _indexes(connection, HOT_TABLE)
    # The SQLite inspector reports the flag as 1 rather than a bool.
    assert hot_indexes[UNIQUE_INDEX]["unique"]
    assert hot_indexes[UNIQUE_INDEX]["column_names"] == ["report_id"]
    assert UNIQUE_INDEX not in _indexes(connection, ARCHIVE_TABLE)


def test_null_ids_stay_unconstrained_and_a_repeated_id_is_refused(
    real_migration, connection
):
    real_migration._upgrade_usage_details_report_id()
    insert = sa.text(
        f"INSERT INTO {HOT_TABLE} (id, model_name, report_id) "
        "VALUES (:id, 'm', :report_id)"
    )

    # Reports written before the plugin carried an id: no id is not a value
    # that can collide, on any supported database.
    for row_id in (1, 2):
        connection.execute(insert, {"id": row_id, "report_id": None})
    connection.execute(insert, {"id": 3, "report_id": "a" * 64})
    connection.commit()

    with pytest.raises(sa.exc.IntegrityError):
        connection.execute(insert, {"id": 4, "report_id": "a" * 64})
    connection.rollback()


def test_the_step_is_safe_to_replay(real_migration, connection):
    real_migration._upgrade_usage_details_report_id()
    real_migration._upgrade_usage_details_report_id()

    assert "report_id" in _columns(connection, HOT_TABLE)


def test_the_step_downgrade_removes_what_it_added(real_migration, connection):
    real_migration._upgrade_usage_details_report_id()
    real_migration._downgrade_usage_details_report_id()

    for table in TABLES:
        assert "report_id" not in _columns(connection, table)
    assert UNIQUE_INDEX not in _indexes(connection, HOT_TABLE)
