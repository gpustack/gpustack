from pathlib import Path

import sqlalchemy as sa
from alembic.config import Config
from alembic.migration import MigrationContext
from alembic.operations import Operations
from alembic.script import ScriptDirectory


def test_image_dataset_migration_preserves_old_rows_and_is_repeatable():
    config = Config()
    config.set_main_option(
        "script_location",
        str(Path(__file__).resolve().parents[2] / "gpustack/migrations"),
    )
    migration = ScriptDirectory.from_config(config).get_revision("e3a6148c0b25").module
    engine = sa.create_engine("sqlite://")
    with (
        engine.begin() as connection,
        Operations.context(MigrationContext.configure(connection)),
    ):
        connection.execute(sa.text("CREATE TABLE benchmarks (id INTEGER PRIMARY KEY)"))
        connection.execute(sa.text("INSERT INTO benchmarks (id) VALUES (1)"))

        migration.upgrade()
        migration.upgrade()
        assert connection.execute(
            sa.text("SELECT id, dataset_image FROM benchmarks")
        ).all() == [(1, None)]

        migration.downgrade()
        migration.downgrade()
        assert [
            item["name"] for item in sa.inspect(connection).get_columns("benchmarks")
        ] == ["id"]
        assert connection.execute(sa.text("SELECT id FROM benchmarks")).scalar() == 1
    engine.dispose()
