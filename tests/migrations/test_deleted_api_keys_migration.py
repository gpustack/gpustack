"""The deleted_api_keys table revision.

Upgrade creates the table -- the key's id as primary key, FK-less principal
ids, a NOT NULL ``deleted_at`` -- and the index on ``access_key``; downgrade
drops both. Run on SQLite through the real revision.
"""

import importlib.util
from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations


@pytest.fixture
def migration():
    path = (
        Path(__file__).resolve().parents[2]
        / "gpustack/migrations/versions"
        / "2026_12_31_1000-935ddeba67ee_deleted_api_keys.py"
    )
    spec = importlib.util.spec_from_file_location("deleted_api_keys_migration", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_upgrade_creates_the_table_and_index_and_downgrade_drops_them(
    migration, monkeypatch
):
    engine = sa.create_engine("sqlite://")
    try:
        with engine.begin() as connection:
            op = Operations(MigrationContext.configure(connection))
            migration.op = op
            # ``table_exists`` / ``index_exists`` read through the utils
            # module's own proxy.
            monkeypatch.setattr("gpustack.migrations.utils.op", op)

            migration.upgrade()
            # Re-runnable: a second pass finds everything in place.
            migration.upgrade()

            inspector = sa.inspect(connection)
            columns = {
                c["name"]: (c["type"].__class__.__name__, c["nullable"])
                for c in inspector.get_columns("deleted_api_keys")
            }
            assert columns == {
                "id": ("INTEGER", False),
                "access_key": ("VARCHAR", False),
                "name": ("VARCHAR", False),
                "is_custom": ("BOOLEAN", False),
                "user_id": ("INTEGER", False),
                "owner_principal_id": ("INTEGER", True),
                "deleted_at": ("TIMESTAMP", False),
            }
            assert inspector.get_foreign_keys("deleted_api_keys") == []
            assert inspector.get_pk_constraint("deleted_api_keys")[
                "constrained_columns"
            ] == ["id"]
            (index,) = inspector.get_indexes("deleted_api_keys")
            assert (index["name"], index["column_names"], index["unique"]) == (
                "ix_deleted_api_keys_access_key",
                ["access_key"],
                0,
            )

            migration.downgrade()
            assert "deleted_api_keys" not in inspector.get_table_names()
            # Re-runnable: nothing left to drop.
            migration.downgrade()
    finally:
        engine.dispose()
