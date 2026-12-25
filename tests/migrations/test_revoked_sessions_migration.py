"""Verify v2.4.0 migration creates and removes the revoked_sessions table."""

from pathlib import Path

from alembic.config import Config
from alembic.migration import MigrationContext
from alembic.operations import Operations
from alembic.script import ScriptDirectory
import sqlalchemy as sa

REVISION = "b6e37a509d24"


def _migration_module():
    config = Config()
    config.set_main_option(
        "script_location",
        str(Path(__file__).resolve().parents[2] / "gpustack/migrations"),
    )
    return ScriptDirectory.from_config(config).get_revision(REVISION).module


def test_revoked_sessions_upgrade_and_downgrade_are_idempotent():
    module = _migration_module()
    engine = sa.create_engine("sqlite://")

    with engine.connect() as conn:
        with Operations.context(MigrationContext.configure(conn)):
            module._upgrade_revoked_sessions()
            # Re-running upgrade on an existing table must be a no-op.
            module._upgrade_revoked_sessions()

            inspector = sa.inspect(conn)
            assert "revoked_sessions" in inspector.get_table_names()
            columns = {
                col["name"]: col for col in inspector.get_columns("revoked_sessions")
            }
            assert set(columns.keys()) == {"sid", "expires_at"}
            assert columns["sid"]["nullable"] is False
            assert columns["expires_at"]["nullable"] is False
            pk = inspector.get_pk_constraint("revoked_sessions")
            assert pk["constrained_columns"] == ["sid"]
            indexes = {
                ix["name"]: ix["column_names"]
                for ix in inspector.get_indexes("revoked_sessions")
            }
            assert indexes["ix_revoked_sessions_expires_at"] == ["expires_at"]

            module._downgrade_revoked_sessions()
            # Re-running downgrade after removal must be a no-op.
            module._downgrade_revoked_sessions()
            assert "revoked_sessions" not in sa.inspect(conn).get_table_names()
