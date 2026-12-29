"""``model_usage_details.status_code`` — one step of the v2.4.0 bundle.

The column has to land on the hot AND the archive table (the archiver's bulk
``INSERT ... SELECT`` requires identical layouts), every pre-existing row has
to be backfilled from ``completed`` with the same rule ingest uses for a
report without a code, and the whole step has to be safe to replay on a
database that already carries it. It stays nullable and without a default,
since a replica on the previous release keeps writing rows without it during
a rolling upgrade.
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
    # The MCP server tables share this bundle but have nothing to do with the
    # status-code step under test; keep them out of the call counts.
    monkeypatch.setattr(module, "_upgrade_mcp_server_tables", lambda: None)
    monkeypatch.setattr(module, "_downgrade_mcp_server_tables", lambda: None)
    monkeypatch.setattr(module, "_upgrade_mcp_tool_tables", lambda: None)
    monkeypatch.setattr(module, "_downgrade_mcp_tool_tables", lambda: None)
    monkeypatch.setattr(module, "_upgrade_mcp_usage_columns", lambda: None)
    monkeypatch.setattr(module, "_downgrade_mcp_usage_columns", lambda: None)
    monkeypatch.setattr(module, "_add_mcp_operation_value", lambda: None)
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


def test_the_column_lands_nullable_and_without_a_default(migration):
    # MySQL and OceanBase commit the add on its own. A default there would
    # stamp 500 on every past success before the backfill could tell them
    # apart, and NOT NULL would refuse the add outright.
    migration.upgrade()

    columns = _columns_named(migration, "status_code")
    assert len(columns) == len(TABLES)
    for column in columns:
        assert column.nullable
        assert column.server_default is None


def test_the_column_stays_nullable_with_no_default(migration):
    # During a rolling upgrade a replica on the previous release writes rows
    # without the column. A server default would stamp ``500`` on each of its
    # successful requests for good — the backfill only revisits NULL rows —
    # and NOT NULL would refuse the row outright. So the revision never
    # tightens the column: a NULL outcome is derived from ``completed`` where
    # the rows are read, and making it NOT NULL is left to a revision that
    # ships once no older writer can remain.
    migration.upgrade()

    for context in migration._batches:
        context.__enter__.return_value.alter_column.assert_not_called()


def test_add_and_backfill_run_in_that_order_on_each_table(migration):
    # Each table is carried through both steps before the next one is
    # started: a database that commits DDL mid-way resumes from the top, and
    # a table must never be left between the add and the backfill.
    # The steps are recorded as they happen: a MagicMock's global call log
    # does not order the calls made on the contexts it handed out.
    steps = []

    def _batch(table_name, *args, **kwargs):
        context = MagicMock()
        inner = context.__enter__.return_value
        inner.add_column.side_effect = lambda column: steps.append(
            ("add", table_name, column.name)
        )
        inner.alter_column.side_effect = lambda name, **_: steps.append(
            ("constraint", table_name, name)
        )
        return context

    migration.op.batch_alter_table.side_effect = _batch
    migration.op.execute.side_effect = lambda statement: steps.append(
        ("backfill", None, None)
    )

    migration.upgrade()

    status_code_steps = [
        kind for kind, _, name in steps if name == "status_code" or kind == "backfill"
    ]

    assert status_code_steps == ["add", "backfill"] * len(TABLES)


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
        # Only the rows without an outcome: a resumed upgrade finishes the
        # backfill, and one over a migrated table overwrites nothing.
        assert "status_code IS NULL" in sql


@pytest.mark.parametrize(
    "has_table,has_column", [(True, True), (False, False), (True, False)]
)
def test_upgrade_skips_what_already_exists(
    migration, monkeypatch, has_table, has_column
):
    # Only the detail tables follow ``has_table``; no other table exists, so
    # the bundle's other steps add nothing to the counts asserted below.
    monkeypatch.setattr(
        migration, "table_exists", lambda name: has_table and name in TABLES
    )
    monkeypatch.setattr(migration, "column_exists", lambda *args: has_column)

    migration.upgrade()

    if has_table and not has_column:
        assert len(_columns_named(migration, "status_code")) == len(TABLES)
        assert len(_columns_named(migration, "request_path")) == len(TABLES)
        assert len(_columns_named(migration, "request_method")) == len(TABLES)
        assert len(_columns_named(migration, "tags")) == len(TABLES)
    elif has_column:
        # The column is already there: none is added, and the backfill still
        # runs (it matches nothing on a finished table and finishes an
        # interrupted one).
        assert not _columns_named(migration, "status_code")
        assert migration.op.execute.call_count == len(TABLES)
    else:
        # No detail table, so none of their columns lands; the bundle goes on
        # to create the tables of its other steps, which is not at issue here.
        assert _added_columns(migration) == []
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
    # The backfill runs on every start of the revision, whatever is missing:
    # it is what resumes an upgrade interrupted after the column landed.
    assert migration.op.execute.call_count == len(TABLES)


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


def test_the_date_index_belongs_to_the_revision_that_created_the_tables(migration):
    """v2.2 built ``ix_<table>_date`` on both tables, under this name. It is
    therefore skipped on upgrade — and must not be dropped on downgrade, or
    a rollback that continues past this revision would have v2.2's own
    downgrade drop it a second time and fail."""
    migration.upgrade()
    migration.downgrade()

    created = {call.args[0] for call in migration.op.create_index.call_args_list}
    dropped = {call.args[0] for call in migration.op.drop_index.call_args_list}

    for table in TABLES:
        assert f"ix_{table}_date" not in created
        assert f"ix_{table}_date" not in dropped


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

    expected = {
        (f"ix_{table}_{suffix}", table)
        for table in TABLES
        for suffix, _ in migration._DETAIL_INDEXES
    }
    dropped = {
        (call.args[0], call.kwargs["table_name"])
        for call in migration.op.drop_index.call_args_list
        if (call.args[0], call.kwargs["table_name"]) in expected
    }

    assert dropped == expected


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


def _legacy_row(row_id, completed):
    return {
        "id": row_id,
        "completed": completed,
        "prompt_token_count": 10,
        "date": date(2026, 11, 1),
        "user_id": 7,
        "consumer_principal_id": 7,
    }


@pytest.mark.parametrize("table_name", TABLES)
def test_a_backfill_interrupted_after_the_column_landed_is_finished_on_resume(
    table_name,
):
    """MySQL and OceanBase commit the add on its own, so the column can exist
    with every row still without an outcome. The next start must fill those
    rows, not read the column as finished."""
    module = _load()
    engine = sa.create_engine("sqlite://")
    metadata = sa.MetaData()
    table = _legacy_details_table(metadata, table_name)
    table.append_column(sa.Column("status_code", sa.Integer, nullable=True))
    metadata.create_all(engine)

    with engine.begin() as conn:
        conn.execute(
            sa.insert(table),
            [_legacy_row(1, True), _legacy_row(2, False)],
        )

    def run_upgrade():
        with engine.begin() as conn:
            with Operations.context(MigrationContext.configure(conn)):
                module.upgrade()

    def outcomes():
        with engine.connect() as conn:
            return dict(
                conn.execute(sa.select(table.c.id, sa.text("status_code"))).all()
            )

    run_upgrade()

    assert outcomes() == {1: 200, 2: 500}
    column = next(
        c
        for c in sa.inspect(engine).get_columns(table_name)
        if c["name"] == "status_code"
    )
    assert column["nullable"] is True
    assert column["default"] is None

    # A replica still on the previous release writes a row without the
    # column after the upgrade: it lands NULL, not 500, and stays so — the
    # reads derive the outcome from ``completed``.
    with engine.begin() as conn:
        conn.execute(sa.insert(table), [_legacy_row(3, True)])

    assert outcomes() == {1: 200, 2: 500, 3: None}

    # The next pass of the revision gives that row its outcome too, and is
    # not applied over rows that already have one.
    run_upgrade()

    assert outcomes() == {1: 200, 2: 500, 3: 200}

    run_upgrade()

    assert outcomes() == {1: 200, 2: 500, 3: 200}
