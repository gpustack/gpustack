"""The ``deleted_api_keys`` table, folded into the v2.4.0 bundle.

Upgrade creates the table -- the key's id as primary key, FK-less principal
ids, a NOT NULL ``deleted_at`` -- and the index on ``access_key``; downgrade
drops both. Run on SQLite through the bundle's own steps and through the
real revision chain.
"""

from pathlib import Path

import sqlalchemy as sa
from alembic import command
from alembic.config import Config
from alembic.migration import MigrationContext
from alembic.operations import Operations
from alembic.script import ScriptDirectory

REVISION = "b6e37a509d24"
PREVIOUS = "f8c4a291bd65"

EXPECTED_COLUMNS = {
    "id": ("INTEGER", False),
    "access_key": ("VARCHAR", False),
    "name": ("VARCHAR", False),
    "is_custom": ("BOOLEAN", False),
    "user_id": ("INTEGER", False),
    "owner_principal_id": ("INTEGER", True),
    "deleted_at": ("TIMESTAMP", False),
}
EXPECTED_INDEXES = {"ix_deleted_api_keys_access_key": ["access_key"]}


def _migration_config(url=None):
    config = Config()
    config.set_main_option(
        "script_location",
        str(Path(__file__).resolve().parents[2] / "gpustack/migrations"),
    )
    if url is not None:
        config.set_main_option("sqlalchemy.url", url)
    return config


def _migration_module():
    return (
        ScriptDirectory.from_config(_migration_config()).get_revision(REVISION).module
    )


def _schema(connection):
    inspector = sa.inspect(connection)
    columns = {
        c["name"]: (c["type"].__class__.__name__, c["nullable"])
        for c in inspector.get_columns("deleted_api_keys")
    }
    indexes = {
        ix["name"]: ix["column_names"]
        for ix in inspector.get_indexes("deleted_api_keys")
    }
    return columns, indexes


def test_bundle_step_creates_the_table_and_index_and_downgrade_drops_them():
    module = _migration_module()
    engine = sa.create_engine("sqlite://")
    try:
        with engine.begin() as connection:
            with Operations.context(MigrationContext.configure(connection)):
                module._upgrade_deleted_api_keys()
                # Re-running on an existing table must be a no-op.
                module._upgrade_deleted_api_keys()

                assert _schema(connection) == (EXPECTED_COLUMNS, EXPECTED_INDEXES)
                inspector = sa.inspect(connection)
                assert inspector.get_foreign_keys("deleted_api_keys") == []
                assert inspector.get_pk_constraint("deleted_api_keys")[
                    "constrained_columns"
                ] == ["id"]

                module._downgrade_deleted_api_keys()
                # Re-running downgrade after removal must be a no-op.
                module._downgrade_deleted_api_keys()
                assert (
                    "deleted_api_keys" not in sa.inspect(connection).get_table_names()
                )
    finally:
        engine.dispose()


def test_upgrade_from_the_previous_revision_creates_the_table_and_downgrade_drops_it(
    tmp_path,
):
    engine = sa.create_engine(f"sqlite:///{tmp_path / 'deleted_api_keys.db'}")
    config = _migration_config(str(engine.url))
    try:
        command.stamp(config, PREVIOUS)
        command.upgrade(config, "head")
        with engine.connect() as connection:
            assert _schema(connection) == (EXPECTED_COLUMNS, EXPECTED_INDEXES)

        command.downgrade(config, PREVIOUS)
        with engine.connect() as connection:
            assert "deleted_api_keys" not in sa.inspect(connection).get_table_names()
    finally:
        engine.dispose()


def test_a_database_already_at_the_bundle_head_gets_the_table_by_stamping_back(
    tmp_path,
):
    """A development database that ran the bundle before this table was
    folded into it is already at the head, so an upgrade creates nothing.
    Stamping it back to the previous revision and upgrading again runs the
    bundle over it, and every step skips what is already there."""
    engine = sa.create_engine(f"sqlite:///{tmp_path / 'already_at_head.db'}")
    config = _migration_config(str(engine.url))
    try:
        command.stamp(config, REVISION)
        command.upgrade(config, "head")
        with engine.connect() as connection:
            assert "deleted_api_keys" not in sa.inspect(connection).get_table_names()

        command.stamp(config, PREVIOUS)
        command.upgrade(config, "head")
        with engine.connect() as connection:
            assert _schema(connection) == (EXPECTED_COLUMNS, EXPECTED_INDEXES)
    finally:
        engine.dispose()
