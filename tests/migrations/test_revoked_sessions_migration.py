"""Verify v2.4.0 migration creates and removes the revoked_sessions table."""

from pathlib import Path
from unittest.mock import MagicMock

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


def test_revoked_sessions_mysql_uses_information_schema_statistics(monkeypatch):
    module = _migration_module()
    existing = set()
    ops = MagicMock()
    bind = ops.get_bind.return_value
    bind.dialect.name = "mysql"
    bind.execute.return_value.scalars.side_effect = lambda: iter(existing)
    batch = ops.batch_alter_table.return_value.__enter__.return_value

    monkeypatch.setattr(module, "op", ops)
    monkeypatch.setattr(module, "table_exists", lambda name: name == "revoked_sessions")
    monkeypatch.setattr(module, "index_exists", lambda *_: False)

    # Preexisting table missing index -> creates index after checking STATISTICS.
    module._upgrade_revoked_sessions()
    ops.create_table.assert_not_called()
    batch.create_index.assert_called_once_with(
        "ix_revoked_sessions_expires_at", ["expires_at"], unique=False
    )
    sql, params = bind.execute.call_args.args
    assert "information_schema.STATISTICS" in str(sql)
    assert "TABLE_SCHEMA = DATABASE()" in str(sql)
    assert params == {"table_name": "revoked_sessions"}

    # Once STATISTICS reports the index, upgrade retry skips index creation
    # and downgrade drops the index before dropping the table.
    existing.add("ix_revoked_sessions_expires_at")
    batch.create_index.reset_mock()
    module._upgrade_revoked_sessions()
    batch.create_index.assert_not_called()

    module._downgrade_revoked_sessions()
    batch.drop_index.assert_called_once_with("ix_revoked_sessions_expires_at")
    ops.drop_table.assert_called_once_with("revoked_sessions")
