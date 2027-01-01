"""Verify v2.4.0 migration creates and removes the metrics_configs table."""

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


def test_metrics_config_upgrade_and_downgrade_are_idempotent():
    module = _migration_module()
    engine = sa.create_engine("sqlite://")

    with engine.connect() as conn:
        with Operations.context(MigrationContext.configure(conn)):
            module._upgrade_metrics_config()
            # Re-running upgrade on an existing table must be a no-op.
            module._upgrade_metrics_config()

            inspector = sa.inspect(conn)
            assert "metrics_configs" in inspector.get_table_names()
            columns = {
                col["name"]: col for col in inspector.get_columns("metrics_configs")
            }
            assert set(columns.keys()) == {"id", "config", "updated_at"}
            assert columns["id"]["nullable"] is False
            assert columns["config"]["nullable"] is False
            assert columns["updated_at"]["nullable"] is False
            pk = inspector.get_pk_constraint("metrics_configs")
            assert pk["constrained_columns"] == ["id"]

            module._downgrade_metrics_config()
            # Re-running downgrade after removal must be a no-op.
            module._downgrade_metrics_config()
            assert "metrics_configs" not in sa.inspect(conn).get_table_names()
