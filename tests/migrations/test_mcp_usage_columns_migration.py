"""MCP tool-call usage columns in their own revision.

The columns land on the rollup and on both per-request tables (the archiver's
bulk ``INSERT ... SELECT`` requires identical layouts), ``call_type`` is NOT
NULL and defaults to ``model`` so every pre-existing row keeps reading as a
model call, and the whole step replays without adding anything twice.

The revision follows the v2.4.0 bundle rather than editing it: a database
already stamped at ``b6e37a509d24`` must receive these columns from
``alembic upgrade head``.
"""

import importlib.util
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import sqlalchemy as sa
from alembic import command
from alembic.config import Config
from alembic.migration import MigrationContext
from alembic.operations import Operations

TABLES = ("model_usage_details", "model_usage_details_archive")
ROLLUP_COLUMNS = ("call_type", "mcp_server_id", "tool_name")
DETAIL_COLUMNS = (
    "call_type",
    "mcp_server_id",
    "tool_name",
    "mcp_session_id",
    "input_bytes",
    "output_bytes",
    "mcp_error",
)

_path = (
    Path(__file__).resolve().parents[2]
    / "gpustack/migrations/versions"
    / "2026_12_25_1000-abe1410b08e2_add_mcp_usage_columns.py"
)


def _load():
    assert _path.exists(), "The MCP usage columns require a migration"
    spec = importlib.util.spec_from_file_location("mcp_usage_columns", _path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def migration(monkeypatch):
    module = _load()
    op = MagicMock()
    monkeypatch.setattr(module, "op", op)
    # Only the usage tables exist, so the step adds nothing else.
    monkeypatch.setattr(
        module, "table_exists", lambda name: name in ("model_usages", *TABLES)
    )
    monkeypatch.setattr(module, "column_exists", lambda *args: False)
    return module


def _added(migration):
    """``(table_name, column)`` for every column the upgrade added."""
    return [
        (call.args[0], call.args[1]) for call in migration.op.add_column.call_args_list
    ]


def _pg_conn(monkeypatch, module, *, label_present):
    """A bind whose dialect is postgresql and whose pg_enum lookup answers
    ``label_present``; records every statement it executes."""
    conn = MagicMock()
    conn.dialect.name = "postgresql"
    executed = []

    def execute(stmt, *args, **kwargs):
        text = str(stmt)
        executed.append(text)
        result = MagicMock()
        if "pg_enum" in text:
            result.first.return_value = (1,) if label_present else None
        return result

    conn.execute.side_effect = execute
    module.op.get_bind.return_value = conn
    return conn, executed


def test_upgrade_adds_the_mcp_operation_label_on_postgresql(monkeypatch):
    module = _load()
    monkeypatch.setattr(module, "op", MagicMock())
    _, executed = _pg_conn(monkeypatch, module, label_present=False)

    module._add_mcp_operation_value()

    assert any(
        "ALTER TYPE operationenum ADD VALUE 'MCP_TOOL_CALL'" in text
        for text in executed
    )


def test_upgrade_skips_the_operation_label_when_present(monkeypatch):
    module = _load()
    monkeypatch.setattr(module, "op", MagicMock())
    _, executed = _pg_conn(monkeypatch, module, label_present=True)

    module._add_mcp_operation_value()

    assert not any("ALTER TYPE" in text for text in executed)


def test_builtin_flag_lands_on_mcp_servers_and_replays(tmp_path):
    module = _load()
    engine = sa.create_engine(f"sqlite:///{tmp_path / 'builtin.db'}")
    metadata = sa.MetaData()
    sa.Table(
        "mcp_servers",
        metadata,
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("slug", sa.String(63)),
    )
    metadata.create_all(engine)

    def run_upgrade():
        with engine.begin() as conn:
            with Operations.context(MigrationContext.configure(conn)):
                module._upgrade_mcp_builtin_flag()

    run_upgrade()
    with engine.connect() as conn:
        columns = {
            column["name"] for column in sa.inspect(conn).get_columns("mcp_servers")
        }
    assert "builtin" in columns
    # Replaying finds the column and does nothing rather than fail.
    run_upgrade()


def test_revision_follows_the_v24_bundle():
    module = _load()

    assert module.revision == "abe1410b08e2"
    assert module.down_revision == "b6e37a509d24"


def test_upgrade_and_downgrade_are_wired(migration, monkeypatch):
    migration.upgrade()

    assert migration.op.add_column.call_count == len(ROLLUP_COLUMNS) + 2 * len(
        DETAIL_COLUMNS
    )

    monkeypatch.setattr(migration, "column_exists", lambda *args: True)
    migration.downgrade()

    assert migration.op.drop_column.call_count == len(ROLLUP_COLUMNS) + 2 * len(
        DETAIL_COLUMNS
    )


def test_upgrade_adds_the_rollup_columns_once(migration):
    migration._upgrade_mcp_usage_columns()

    assert [
        column.name for table, column in _added(migration) if table == "model_usages"
    ] == [*ROLLUP_COLUMNS]


def test_upgrade_adds_the_detail_columns_to_both_tables(migration):
    migration._upgrade_mcp_usage_columns()

    for table in TABLES:
        assert [
            column.name
            for added_table, column in _added(migration)
            if added_table == table
        ] == [*DETAIL_COLUMNS]


def test_call_type_is_not_null_and_defaults_to_model(migration):
    migration._upgrade_mcp_usage_columns()

    columns = [column for _, column in _added(migration) if column.name == "call_type"]
    assert len(columns) == 3
    for column in columns:
        assert column.nullable is False
        assert str(column.server_default.arg) == "model"


def test_the_mcp_dimensions_are_nullable(migration):
    migration._upgrade_mcp_usage_columns()

    for _, column in _added(migration):
        if column.name == "call_type":
            continue
        assert column.nullable is True
        assert column.server_default is None


def test_upgrade_skips_what_already_exists(migration, monkeypatch):
    present = set(DETAIL_COLUMNS) | set(ROLLUP_COLUMNS)
    monkeypatch.setattr(migration, "column_exists", lambda table, name: name in present)

    migration._upgrade_mcp_usage_columns()

    migration.op.add_column.assert_not_called()


def test_downgrade_drops_every_column_it_added(migration, monkeypatch):
    monkeypatch.setattr(migration, "column_exists", lambda *args: True)

    migration._downgrade_mcp_usage_columns()

    dropped = [
        (call.args[0], call.args[1]) for call in migration.op.drop_column.call_args_list
    ]
    for table in TABLES:
        assert [name for dropped_table, name in dropped if dropped_table == table] == [
            *reversed(DETAIL_COLUMNS)
        ]
    assert [
        name for dropped_table, name in dropped if dropped_table == "model_usages"
    ] == [*reversed(ROLLUP_COLUMNS)]


def test_downgrade_drops_only_what_is_present(migration, monkeypatch):
    monkeypatch.setattr(
        migration, "column_exists", lambda table, name: name == "call_type"
    )

    migration._downgrade_mcp_usage_columns()

    dropped = [call.args[1] for call in migration.op.drop_column.call_args_list]
    assert dropped == ["call_type"] * 3


def test_old_rows_read_as_model_calls_on_a_real_database():
    """The default fills existing rows, and replaying the step adds nothing."""
    module = _load()
    engine = sa.create_engine("sqlite://")
    metadata = sa.MetaData()
    sa.Table("model_usages", metadata, sa.Column("id", sa.Integer, primary_key=True))
    sa.Table(
        "model_usage_details", metadata, sa.Column("id", sa.Integer, primary_key=True)
    )
    sa.Table(
        "model_usage_details_archive",
        metadata,
        sa.Column("id", sa.Integer, primary_key=True),
    )
    metadata.create_all(engine)

    with engine.begin() as conn:
        conn.execute(sa.insert(metadata.tables["model_usages"]), [{"id": 1}])

    def run_upgrade():
        with engine.begin() as conn:
            with Operations.context(MigrationContext.configure(conn)):
                module._upgrade_mcp_usage_columns()

    run_upgrade()

    with engine.connect() as conn:
        call_type = conn.execute(sa.text("SELECT call_type FROM model_usages")).scalar()
        detail_columns = {
            column["name"]
            for column in sa.inspect(conn).get_columns("model_usage_details")
        }
    assert call_type == "model"
    assert set(DETAIL_COLUMNS) <= detail_columns

    # Replaying must find the columns and do nothing rather than fail.
    run_upgrade()


def test_a_database_stamped_at_the_v24_bundle_gets_the_columns(tmp_path):
    """The regression this revision exists for: a development database already
    stamped at ``b6e37a509d24`` must receive the columns from
    ``alembic upgrade head``, not from a rerun of the bundle."""
    engine = sa.create_engine(f"sqlite:///{tmp_path / 'dev.db'}")
    metadata = sa.MetaData()
    sa.Table("model_usages", metadata, sa.Column("id", sa.Integer, primary_key=True))
    sa.Table(
        "model_usage_details", metadata, sa.Column("id", sa.Integer, primary_key=True)
    )
    sa.Table(
        "model_usage_details_archive",
        metadata,
        sa.Column("id", sa.Integer, primary_key=True),
    )
    metadata.create_all(engine)

    config = Config()
    config.set_main_option(
        "script_location",
        str(Path(__file__).resolve().parents[2] / "gpustack/migrations"),
    )
    config.set_main_option("sqlalchemy.url", str(engine.url))
    config.set_main_option("path_separator", "os")
    command.stamp(config, "b6e37a509d24")
    command.upgrade(config, "abe1410b08e2")

    with engine.connect() as conn:
        version = conn.execute(
            sa.text("SELECT version_num FROM alembic_version")
        ).scalar_one()
        detail_columns = {
            column["name"]
            for column in sa.inspect(conn).get_columns("model_usage_details")
        }
    assert version == "abe1410b08e2"
    assert set(DETAIL_COLUMNS) <= detail_columns
