"""The v2.4.0 bundle persists LB target group membership on ``model_route_targets``."""

import importlib.util
import sqlite3
from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations

# Match by revision id rather than file name so timestamp renames do not break the test.
_PATH = next(
    (Path(__file__).resolve().parents[2] / "gpustack/migrations/versions").glob(
        "*b6e37a509d24*.py"
    )
)
_spec = importlib.util.spec_from_file_location("v2_4_0_database_changes", _PATH)
migration = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(migration)


@pytest.fixture
def db(tmp_path, monkeypatch):
    """A `model_route_targets` table with one pre-existing row, wired to alembic's `op`."""
    path = tmp_path / "gpustack.db"
    engine = sa.create_engine(f"sqlite:///{path}")
    with engine.begin() as conn:
        conn.execute(
            sa.text("CREATE TABLE model_route_targets (id INTEGER PRIMARY KEY)")
        )
        conn.execute(sa.text("INSERT INTO model_route_targets (id) VALUES (1)"))

    connection = engine.connect()
    ctx = MigrationContext.configure(connection)
    ops = Operations(ctx)
    monkeypatch.setattr(migration, "op", ops)
    # The bundle creates tables as well as columns, so what exists is read
    # back from the database this fixture owns: alembic's helpers go through
    # the module-level proxy, which is not active outside a migration run.
    monkeypatch.setattr(
        migration,
        "table_exists",
        lambda name: name in sa.inspect(connection).get_table_names(),
    )
    monkeypatch.setattr(
        migration,
        "index_exists",
        lambda table, name: any(
            index["name"] == name for index in sa.inspect(connection).get_indexes(table)
        ),
    )
    monkeypatch.setattr(
        migration,
        "column_exists",
        lambda table, column: column
        in {c["name"] for c in sa.inspect(connection).get_columns(table)},
    )
    yield connection, path
    connection.close()


def _columns(path):
    con = sqlite3.connect(path)
    try:
        return {c[1] for c in con.execute("PRAGMA table_info(model_route_targets)")}
    finally:
        con.close()


def test_upgrade_adds_nullable_groups_column(db):
    connection, path = db
    migration.upgrade()
    connection.commit()

    assert "groups" in _columns(path)
    con = sqlite3.connect(path)
    try:
        rows = con.execute("SELECT groups FROM model_route_targets").fetchall()
        assert rows == [(None,)]
    finally:
        con.close()


def test_upgrade_twice_is_idempotent(db):
    connection, path = db
    migration.upgrade()
    connection.commit()
    migration.upgrade()
    connection.commit()

    assert "groups" in _columns(path)


def test_downgrade_drops_groups_column_and_is_idempotent(db):
    connection, path = db
    migration.upgrade()
    connection.commit()
    migration.downgrade()
    connection.commit()
    assert "groups" not in _columns(path)

    migration.downgrade()
    connection.commit()
    assert "groups" not in _columns(path)
