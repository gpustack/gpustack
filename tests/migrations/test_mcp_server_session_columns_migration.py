"""The MCP server session and protocol columns.

``session_required`` and ``protocol_version`` record what discovery learned
about the upstream. The first is NOT NULL with a false default so existing
rows keep reading as stateless; the second is nullable. The step is guarded
with ``column_exists`` so replaying it adds nothing.
"""

import importlib.util
from pathlib import Path
from unittest.mock import MagicMock

import sqlalchemy as sa
from alembic import command
from alembic.config import Config
from alembic.migration import MigrationContext
from alembic.operations import Operations
from alembic.script import ScriptDirectory

_path = (
    Path(__file__).resolve().parents[2]
    / "gpustack/migrations/versions"
    / "2026_12_25_1100-b1f2c3d4e5f6_add_mcp_server_session_columns.py"
)


def _load():
    assert _path.exists(), "The MCP server session columns require a migration"
    spec = importlib.util.spec_from_file_location("mcp_server_session_columns", _path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _mcp_servers_metadata():
    metadata = sa.MetaData()
    sa.Table(
        "mcp_servers",
        metadata,
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("slug", sa.String(63)),
    )
    return metadata


def _run(module, engine, fn):
    with engine.begin() as conn:
        with Operations.context(MigrationContext.configure(conn)):
            fn()


def test_revision_follows_the_mcp_usage_revision():
    module = _load()

    assert module.revision == "b1f2c3d4e5f6"
    assert module.down_revision == "abe1410b08e2"


def test_upgrade_adds_the_columns_and_replays(tmp_path):
    module = _load()
    engine = sa.create_engine(f"sqlite:///{tmp_path / 'session.db'}")
    _mcp_servers_metadata().create_all(engine)

    _run(module, engine, module.upgrade)

    with engine.connect() as conn:
        columns = {
            column["name"]: column
            for column in sa.inspect(conn).get_columns("mcp_servers")
        }
    assert columns["session_required"]["nullable"] is False
    assert columns["protocol_version"]["nullable"] is True

    # Replaying finds both columns and does nothing rather than fail.
    _run(module, engine, module.upgrade)


def test_downgrade_drops_only_what_is_present(tmp_path):
    module = _load()
    engine = sa.create_engine(f"sqlite:///{tmp_path / 'session.db'}")
    _mcp_servers_metadata().create_all(engine)
    _run(module, engine, module.upgrade)

    _run(module, engine, module.downgrade)

    with engine.connect() as conn:
        columns = {
            column["name"] for column in sa.inspect(conn).get_columns("mcp_servers")
        }
    assert "session_required" not in columns
    assert "protocol_version" not in columns


def test_upgrade_is_guarded_per_column(monkeypatch):
    module = _load()
    op = MagicMock()
    monkeypatch.setattr(module, "op", op)
    monkeypatch.setattr(module, "table_exists", lambda name: True)
    monkeypatch.setattr(
        module,
        "column_exists",
        lambda table, name: name == "session_required",
    )

    module.upgrade()

    assert [call.args[1].name for call in op.add_column.call_args_list] == [
        "protocol_version"
    ]


def test_a_database_at_the_mcp_usage_revision_reaches_the_new_head(tmp_path):
    module = _load()
    engine = sa.create_engine(f"sqlite:///{tmp_path / 'dev.db'}")
    metadata = sa.MetaData()
    sa.Table("mcp_servers", metadata, sa.Column("id", sa.Integer, primary_key=True))
    metadata.create_all(engine)

    config = Config()
    config.set_main_option(
        "script_location",
        str(Path(__file__).resolve().parents[2] / "gpustack/migrations"),
    )
    config.set_main_option("sqlalchemy.url", str(engine.url))
    config.set_main_option("path_separator", "os")
    command.stamp(config, "abe1410b08e2")
    command.upgrade(config, "head")

    with engine.connect() as conn:
        version = conn.execute(
            sa.text("SELECT version_num FROM alembic_version")
        ).scalar_one()
        columns = {
            column["name"] for column in sa.inspect(conn).get_columns("mcp_servers")
        }
    assert version == "c3d4e5f6a7b8"
    assert {"session_required", "protocol_version", "hub_enabled"} <= columns


def test_the_migration_graph_has_one_head():
    config = Config()
    config.set_main_option(
        "script_location",
        str(Path(__file__).resolve().parents[2] / "gpustack/migrations"),
    )
    assert ScriptDirectory.from_config(config).get_heads() == ["c3d4e5f6a7b8"]
