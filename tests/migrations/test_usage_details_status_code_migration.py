"""``model_usage_details.status_code`` — one step of the v2.4.0 bundle.

The column has to land on the hot AND the archive table (the archiver's bulk
``INSERT ... SELECT`` requires identical layouts), every pre-existing row has
to be backfilled from ``completed`` with the same rule ingest uses for a
report without a code, and the whole step has to be safe to replay on a
database that already carries it.
"""

import importlib.util
from datetime import date
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy.dialects import mysql, postgresql
from sqlalchemy.schema import CreateColumn

HEAD_BEFORE = "f8c4a291bd65"
TABLES = ("model_usage_details", "model_usage_details_archive")

_path = (
    Path(__file__).resolve().parents[2]
    / "gpustack/migrations/versions"
    / "2026_11_26_1000-b6e37a509d24_v2_4_0_database_changes.py"
)


def _load():
    assert _path.exists(), "The status-code column requires a migration"
    spec = importlib.util.spec_from_file_location("v2_4_0_changes", _path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def migration(monkeypatch):
    module = _load()
    op = MagicMock()
    # One context manager per ``batch_alter_table`` call, remembering its
    # table: a shared return value would pool every step's ``add_column``
    # calls into one list and the per-step assertions below could not tell
    # them apart.
    batches = []

    def _batch(table_name, *args, **kwargs):
        context = MagicMock()
        context.table_name = table_name
        batches.append(context)
        return context

    op.batch_alter_table.side_effect = _batch
    monkeypatch.setattr(module, "op", op)
    module._batches = batches
    # Only the detail tables exist, so the bundle's other steps stay out of
    # the call counts this file asserts on.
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


def _columns_named(migration, name):
    return [column for _, column in _added_columns(migration) if column.name == name]


def test_revision_follows_the_current_head():
    assert _load().down_revision == HEAD_BEFORE


def test_upgrade_adds_the_column_to_both_tables(migration):
    migration.upgrade()

    tables = {
        table
        for table, column in _added_columns(migration)
        if column.name == "status_code"
    }
    assert tables == set(TABLES)
    # One backfill per table, from the status-code step alone.
    assert migration.op.execute.call_count == len(TABLES)


@pytest.mark.parametrize("dialect", [postgresql.dialect(), mysql.dialect()])
def test_column_is_not_null_with_a_failure_default(migration, dialect):
    migration.upgrade()

    columns = _columns_named(migration, "status_code")
    assert len(columns) == len(TABLES)
    for column in columns:
        assert not column.nullable
        ddl = str(CreateColumn(column).compile(dialect=dialect))
        assert "NOT NULL" in ddl
        assert "DEFAULT 500" in ddl


@pytest.mark.parametrize("dialect", [postgresql.dialect(), mysql.dialect()])
def test_backfill_maps_completed_to_200_and_everything_else_to_500(migration, dialect):
    migration.upgrade()

    statements = [call.args[0] for call in migration.op.execute.call_args_list]
    for table_name, statement in zip(TABLES, statements):
        sql = str(
            statement.compile(dialect=dialect, compile_kwargs={"literal_binds": True})
        )
        assert table_name in sql
        assert sql.upper().startswith("UPDATE")
        assert "CASE" in sql.upper()
        assert "completed" in sql
        assert "200" in sql and "500" in sql


@pytest.mark.parametrize(
    "has_table,has_column", [(True, True), (False, False), (True, False)]
)
def test_upgrade_skips_what_already_exists(
    migration, monkeypatch, has_table, has_column
):
    monkeypatch.setattr(migration, "table_exists", lambda name: has_table)
    monkeypatch.setattr(migration, "column_exists", lambda *args: has_column)

    migration.upgrade()

    if has_table and not has_column:
        assert len(_columns_named(migration, "status_code")) == len(TABLES)
        assert len(_columns_named(migration, "request_path")) == len(TABLES)
        assert len(_columns_named(migration, "request_method")) == len(TABLES)
        assert len(_columns_named(migration, "tags")) == len(TABLES)
    else:
        migration.op.batch_alter_table.assert_not_called()
        migration.op.execute.assert_not_called()


@pytest.mark.parametrize(
    "column_name", ["status_code", "request_path", "request_method", "tags"]
)
def test_upgrade_finds_only_the_missing_column(migration, monkeypatch, column_name):
    """A database that already carries the other columns (they were folded
    into the bundle one at a time) gets the missing one and nothing else."""
    present = {"status_code", "request_path", "request_method", "tags"} - {column_name}
    monkeypatch.setattr(migration, "column_exists", lambda table, name: name in present)

    migration.upgrade()

    added = _added_columns(migration)
    assert {column.name for _, column in added} == {column_name}
    assert {table for table, _ in added} == set(TABLES)
    # The status-code backfill only runs with the status-code column.
    assert migration.op.execute.call_count == (
        len(TABLES) if column_name == "status_code" else 0
    )


@pytest.mark.parametrize("dialect", [postgresql.dialect(), mysql.dialect()])
def test_request_path_is_a_nullable_string(migration, dialect):
    migration.upgrade()

    columns = _columns_named(migration, "request_path")
    assert len(columns) == len(TABLES)
    for column in columns:
        assert column.nullable
        assert "VARCHAR(255)" in str(CreateColumn(column).compile(dialect=dialect))


@pytest.mark.parametrize("dialect", [postgresql.dialect(), mysql.dialect()])
def test_request_method_is_a_short_nullable_string(migration, dialect):
    migration.upgrade()

    columns = _columns_named(migration, "request_method")
    assert len(columns) == len(TABLES)
    for column in columns:
        assert column.nullable
        assert "VARCHAR(16)" in str(CreateColumn(column).compile(dialect=dialect))


@pytest.mark.parametrize("has_column", [True, False])
def test_downgrade_drops_the_column_only_where_present(
    migration, monkeypatch, has_column
):
    monkeypatch.setattr(migration, "column_exists", lambda *args: has_column)

    migration.downgrade()

    dropped = _dropped_columns(migration)
    assert len(dropped) == len(TABLES) * 4 * int(has_column)
    if has_column:
        assert {table for table, _ in dropped} == set(TABLES)
        assert {name for _, name in dropped} == {
            "status_code",
            "request_path",
            "request_method",
            "tags",
        }


@pytest.mark.parametrize("dialect", [postgresql.dialect(), mysql.dialect()])
def test_tags_is_the_same_json_type_on_every_dialect(migration, dialect):
    """Plain JSON wherever it lands. The filter options take their DISTINCT
    over the column cast to text, so nothing depends on the database having an
    equality operator for JSON (PostgreSQL's ``json`` has none) or on a
    dialect-specific type."""
    migration.upgrade()

    columns = _columns_named(migration, "tags")
    assert len(columns) == len(TABLES)
    for column in columns:
        assert column.nullable
        ddl = str(CreateColumn(column).compile(dialect=dialect))
        assert "JSON" in ddl and "JSONB" not in ddl


def test_every_read_of_the_detail_tables_is_indexed(migration):
    """Each list is bounded by the required date range and then narrowed to
    one consumer tenant or to one user, on the hot table and on the archive
    alike."""
    migration.upgrade()

    created = {
        (call.args[0], call.args[1], tuple(call.args[2]))
        for call in migration.op.create_index.call_args_list
    }

    assert created == {
        (f"ix_{table}_{suffix}", table, tuple(columns))
        for table in TABLES
        for suffix, columns in migration._DETAIL_INDEXES
    }
    for _, columns in migration._DETAIL_INDEXES:
        # The range column leads every composite, or ends one that starts
        # with the tenant it narrows to.
        assert columns[-1] == "date"


@pytest.mark.parametrize("exists", [True, False])
def test_an_index_is_created_only_where_missing(migration, monkeypatch, exists):
    monkeypatch.setattr(migration, "index_exists", lambda *args: exists)

    migration.upgrade()

    if exists:
        migration.op.create_index.assert_not_called()
    else:
        assert migration.op.create_index.call_count == len(TABLES) * len(
            migration._DETAIL_INDEXES
        )


def test_downgrade_drops_the_indexes(migration, monkeypatch):
    monkeypatch.setattr(migration, "column_exists", lambda *args: True)
    monkeypatch.setattr(migration, "index_exists", lambda *args: True)

    migration.downgrade()

    dropped = {
        (call.args[0], call.kwargs["table_name"])
        for call in migration.op.drop_index.call_args_list
    }

    assert dropped == {
        (f"ix_{table}_{suffix}", table)
        for table in TABLES
        for suffix, _ in migration._DETAIL_INDEXES
    }


def _legacy_details_table(metadata, table_name):
    return sa.Table(
        table_name,
        metadata,
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("completed", sa.Boolean, nullable=False),
        sa.Column("prompt_token_count", sa.Integer, nullable=False),
        # What the indexes are built on.
        sa.Column("date", sa.Date, nullable=False),
        sa.Column("user_id", sa.Integer, nullable=True),
        sa.Column("consumer_principal_id", sa.Integer, nullable=True),
    )


@pytest.mark.parametrize("table_name", TABLES)
def test_backfill_runs_and_replays_on_a_real_database(table_name):
    """The UPDATE is written once for every dialect; prove the expression
    executes on SQLite and leaves no row behind on a second run."""
    module = _load()
    engine = sa.create_engine("sqlite://")
    metadata = sa.MetaData()
    _legacy_details_table(metadata, table_name)
    metadata.create_all(engine)

    with engine.begin() as conn:
        conn.execute(
            sa.insert(metadata.tables[table_name]),
            [
                {
                    "id": 1,
                    "completed": True,
                    "prompt_token_count": 10,
                    "date": date(2026, 11, 1),
                    "user_id": 7,
                    "consumer_principal_id": 7,
                },
                {
                    "id": 2,
                    "completed": False,
                    "prompt_token_count": 20,
                    "date": date(2026, 11, 2),
                    "user_id": None,
                    "consumer_principal_id": None,
                },
            ],
        )

    def run_upgrade():
        with engine.begin() as conn:
            with Operations.context(MigrationContext.configure(conn)):
                module.upgrade()

    run_upgrade()

    with engine.connect() as conn:
        rows = dict(
            conn.execute(
                sa.select(metadata.tables[table_name].c.id, sa.text("status_code"))
            ).all()
        )
    assert rows == {1: 200, 2: 500}

    with engine.connect() as conn:
        index_names = {
            index["name"] for index in sa.inspect(conn).get_indexes(table_name)
        }
    assert {
        f"ix_{table_name}_{suffix}" for suffix, _ in module._DETAIL_INDEXES
    } <= index_names

    # Replaying must find the columns and the indexes and do nothing rather
    # than fail.
    run_upgrade()
