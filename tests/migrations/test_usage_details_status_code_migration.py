"""``model_usage_details.status_code`` — the v2.4.0 bundle's first change.

The column has to land on the hot AND the archive table (the archiver's bulk
``INSERT ... SELECT`` requires identical layouts), every pre-existing row has
to be backfilled from ``completed`` with the same rule ingest uses for a
report without a code, and the whole step has to be safe to replay on a
database that already carries it.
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

HEAD_BEFORE = "f8c4a291bd65"
TABLES = ("model_usage_details", "model_usage_details_archive")

_path = (
    Path(__file__).resolve().parents[2]
    / "gpustack/migrations/versions"
    / "2026_12_01_1000-e85130031cae_v2_4_0_database_changes.py"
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
    monkeypatch.setattr(module, "op", MagicMock())
    monkeypatch.setattr(module, "table_exists", lambda name: True)
    monkeypatch.setattr(module, "column_exists", lambda *args: False)
    return module


def _added_column(migration, index):
    """The column the ``index``-th ``batch_alter_table`` block added."""
    table_name = migration.op.batch_alter_table.call_args_list[index].args[0]
    batch_op = migration.op.batch_alter_table.return_value.__enter__.return_value
    return table_name, batch_op.add_column.call_args.args[0]


def test_revision_follows_the_current_head():
    assert _load().down_revision == HEAD_BEFORE


def test_upgrade_adds_the_column_to_both_tables(migration):
    migration.upgrade()

    tables = [call.args[0] for call in migration.op.batch_alter_table.call_args_list]
    assert sorted(tables) == sorted(TABLES)
    # One backfill per table.
    assert migration.op.execute.call_count == len(TABLES)


@pytest.mark.parametrize("dialect", [postgresql.dialect(), mysql.dialect()])
def test_column_is_not_null_with_a_failure_default(migration, dialect):
    migration.upgrade()

    for index in range(len(TABLES)):
        _, column = _added_column(migration, index)
        assert column.name == "status_code"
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
        assert migration.op.batch_alter_table.call_count == len(TABLES)
    else:
        migration.op.batch_alter_table.assert_not_called()
        migration.op.execute.assert_not_called()


@pytest.mark.parametrize("has_column", [True, False])
def test_downgrade_drops_the_column_only_where_present(
    migration, monkeypatch, has_column
):
    monkeypatch.setattr(migration, "column_exists", lambda *args: has_column)

    migration.downgrade()

    batch_ops = migration.op.batch_alter_table.return_value.__enter__.return_value
    assert batch_ops.drop_column.call_count == len(TABLES) * int(has_column)
    if has_column:
        batch_ops.drop_column.assert_called_with("status_code")


def _legacy_details_table(metadata, table_name):
    return sa.Table(
        table_name,
        metadata,
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("completed", sa.Boolean, nullable=False),
        sa.Column("prompt_token_count", sa.Integer, nullable=False),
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
                {"id": 1, "completed": True, "prompt_token_count": 10},
                {"id": 2, "completed": False, "prompt_token_count": 20},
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

    # Replaying must find the column and do nothing rather than fail.
    run_upgrade()
