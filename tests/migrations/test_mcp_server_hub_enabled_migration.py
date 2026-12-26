"""The server-level hub switch and the retired tool-level published flag."""

import importlib.util
from pathlib import Path

import sqlalchemy as sa
from alembic import command
from alembic.config import Config
from alembic.migration import MigrationContext
from alembic.operations import Operations
from alembic.script import ScriptDirectory

_path = (
    Path(__file__).resolve().parents[2]
    / "gpustack/migrations/versions"
    / "2026_12_25_1200-c3d4e5f6a7b8_add_mcp_server_hub_enabled.py"
)


def _load():
    assert _path.exists(), "The MCP server hub switch requires a migration"
    spec = importlib.util.spec_from_file_location("mcp_server_hub_enabled", _path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _metadata():
    """The tables as the previous revision leaves them."""
    metadata = sa.MetaData()
    sa.Table("mcp_servers", metadata, sa.Column("id", sa.Integer, primary_key=True))
    tools = sa.Table(
        "mcp_tools",
        metadata,
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("published", sa.Boolean, nullable=False),
    )
    sa.Index("ix_mcp_tools_published", tools.c.published)
    return metadata


def _run(module, engine, fn):
    with engine.begin() as conn:
        with Operations.context(MigrationContext.configure(conn)):
            fn()


def _columns(engine, table):
    with engine.connect() as conn:
        return {column["name"] for column in sa.inspect(conn).get_columns(table)}


def _indexes(engine, table):
    with engine.connect() as conn:
        return {index["name"] for index in sa.inspect(conn).get_indexes(table)}


def test_revision_follows_the_session_columns():
    module = _load()

    assert module.revision == "c3d4e5f6a7b8"
    assert module.down_revision == "b1f2c3d4e5f6"


def test_upgrade_adds_hub_enabled_and_drops_published(tmp_path):
    module = _load()
    engine = sa.create_engine(f"sqlite:///{tmp_path / 'hub.db'}")
    _metadata().create_all(engine)

    _run(module, engine, module.upgrade)

    assert "hub_enabled" in _columns(engine, "mcp_servers")
    assert "published" not in _columns(engine, "mcp_tools")
    assert "ix_mcp_tools_published" not in _indexes(engine, "mcp_tools")

    # Replaying finds the new column and the old one already gone.
    _run(module, engine, module.upgrade)


def test_downgrade_restores_published_and_drops_hub_enabled(tmp_path):
    module = _load()
    engine = sa.create_engine(f"sqlite:///{tmp_path / 'hub.db'}")
    _metadata().create_all(engine)
    _run(module, engine, module.upgrade)

    _run(module, engine, module.downgrade)

    assert "hub_enabled" not in _columns(engine, "mcp_servers")
    assert "published" in _columns(engine, "mcp_tools")
    assert "ix_mcp_tools_published" in _indexes(engine, "mcp_tools")


def test_a_database_at_the_session_revision_reaches_the_new_head(tmp_path):
    module = _load()
    engine = sa.create_engine(f"sqlite:///{tmp_path / 'dev.db'}")
    _metadata().create_all(engine)

    config = Config()
    config.set_main_option(
        "script_location",
        str(Path(__file__).resolve().parents[2] / "gpustack/migrations"),
    )
    config.set_main_option("sqlalchemy.url", str(engine.url))
    config.set_main_option("path_separator", "os")
    command.stamp(config, "b1f2c3d4e5f6")
    command.upgrade(config, "head")

    with engine.connect() as conn:
        version = conn.execute(
            sa.text("SELECT version_num FROM alembic_version")
        ).scalar_one()
    assert version == "c3d4e5f6a7b8"
    assert "hub_enabled" in _columns(engine, "mcp_servers")
    assert "published" not in _columns(engine, "mcp_tools")


def test_the_migration_graph_has_one_head():
    config = Config()
    config.set_main_option(
        "script_location",
        str(Path(__file__).resolve().parents[2] / "gpustack/migrations"),
    )
    assert ScriptDirectory.from_config(config).get_heads() == ["c3d4e5f6a7b8"]
