"""The v2.4.0 bundle adding `models.request_priority_mode`.

Run against a real database rather than a mock: the column is an enum, which
on PostgreSQL and openGauss is a type created before the column and on SQLite
a CHECK constraint, and the whole revision runs so the step is seen to sit
among the others without disturbing them.
"""

import importlib.util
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
    """A `models` table with one pre-existing deployment, wired to alembic's `op`."""
    path = tmp_path / "gpustack.db"
    engine = sa.create_engine(f"sqlite:///{path}")
    with engine.begin() as conn:
        conn.execute(sa.text("CREATE TABLE models (id INTEGER PRIMARY KEY, name TEXT)"))
        conn.execute(sa.text("INSERT INTO models (id, name) VALUES (1, 'llama')"))

    connection = engine.connect()
    ctx = MigrationContext.configure(connection)
    monkeypatch.setattr(migration, "op", Operations(ctx))
    # What exists is read back from the database this fixture owns: alembic's
    # helpers go through the module-level proxy, which is not active outside
    # a migration run.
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
    yield connection
    connection.close()


def _mode_column(connection):
    return next(
        column
        for column in sa.inspect(connection).get_columns("models")
        if column["name"] == "request_priority_mode"
    )


def _modes(connection):
    return connection.execute(
        sa.text("SELECT request_priority_mode FROM models")
    ).fetchall()


def test_upgrade_adds_the_mode_not_null_and_defaulting_to_off(db):
    connection = db
    migration.upgrade()
    connection.commit()

    column = _mode_column(connection)
    assert column["nullable"] is False
    assert "OFF" in column["default"]
    # The deployment that predates the column is left alone, as it was before.
    assert _modes(connection) == [("OFF",)]


def test_the_mode_takes_each_of_its_four_values(db):
    connection = db
    migration.upgrade()
    connection.commit()

    for mode in ("AUTO", "INCREASE", "DECREASE", "OFF"):
        connection.execute(
            sa.text("UPDATE models SET request_priority_mode = :mode"), {"mode": mode}
        )
        assert _modes(connection) == [(mode,)]


def test_upgrade_twice_adds_the_mode_once(db):
    connection = db
    migration.upgrade()
    connection.commit()
    migration.upgrade()
    connection.commit()

    names = [column["name"] for column in sa.inspect(connection).get_columns("models")]
    assert names.count("request_priority_mode") == 1


def test_downgrade_drops_the_mode_and_is_idempotent(db):
    connection = db
    migration.upgrade()
    connection.commit()

    migration.downgrade()
    connection.commit()
    names = [column["name"] for column in sa.inspect(connection).get_columns("models")]
    assert "request_priority_mode" not in names

    migration.downgrade()
    connection.commit()


def _unique_indexes(connection):
    return {
        index["name"]: (index["column_names"], index["unique"])
        for index in sa.inspect(connection).get_indexes("request_priority_classes")
    }


def test_upgrade_creates_the_classes_table_with_a_unique_name_and_value(db):
    connection = db
    migration.upgrade()
    connection.commit()

    assert "request_priority_classes" in sa.inspect(connection).get_table_names()
    columns = {
        column["name"]: column
        for column in sa.inspect(connection).get_columns("request_priority_classes")
    }
    # One spelling of "not built in": the column cannot be NULL.
    assert columns["builtin"]["nullable"] is False
    assert columns["builtin"]["default"] is not None
    # A name and a value each belong to one class: both are looked up.
    indexes = _unique_indexes(connection)
    assert indexes["ix_request_priority_classes_name"] == (["name"], True)
    assert indexes["ix_request_priority_classes_value"] == (["value"], True)


def test_the_classes_table_is_dropped_on_downgrade(db):
    connection = db
    migration.upgrade()
    connection.commit()

    migration.downgrade()
    connection.commit()
    assert "request_priority_classes" not in sa.inspect(connection).get_table_names()


def _principals_without_numbers(connection):
    connection.execute(
        sa.text(
            "CREATE TABLE principals (id INTEGER PRIMARY KEY, kind TEXT, "
            "request_priority_class_id INTEGER)"
        )
    )


def test_settle_names_the_default_for_classless_upgraded_users(db):
    """A database upgraded from before the feature carries no number to
    convert and its users no class: this revision, run once, settles them on
    the baseline anchor rather than leaving it to a startup heuristic that a
    later clearing would look identical to."""
    connection = db
    _principals_without_numbers(connection)
    migration.upgrade()
    connection.commit()
    connection.execute(
        sa.text(
            "INSERT INTO principals (id, kind, request_priority_class_id) "
            "VALUES (1, 'USER', NULL), (2, 'USER', NULL), (3, 'ORG', NULL)"
        )
    )
    connection.commit()

    migration._settle_request_priority_users()
    connection.commit()

    baseline_id = connection.execute(
        sa.text("SELECT id FROM request_priority_classes WHERE name = 'baseline'")
    ).scalar()
    assert baseline_id is not None
    settled = connection.execute(
        sa.text(
            "SELECT id, request_priority_class_id FROM principals "
            "WHERE kind = 'USER' ORDER BY id"
        )
    ).fetchall()
    assert settled == [(1, baseline_id), (2, baseline_id)]
    # An org is not a caller in the queue.
    org = connection.execute(
        sa.text("SELECT request_priority_class_id FROM principals WHERE kind = 'ORG'")
    ).scalar()
    assert org is None


def test_settle_uses_a_legacy_normal_row_as_the_anchor(db):
    """A database an earlier build of this release seeded carries the anchor
    under its old name `normal` at value 0, and the unique value index would
    reject a second value-0 baseline. The settle lands on that existing row
    rather than inserting a duplicate, leaving the startup sync to rename it."""
    connection = db
    connection.execute(
        sa.text(
            "CREATE TABLE request_priority_classes (id INTEGER PRIMARY KEY, "
            "name TEXT, value INTEGER, builtin INTEGER, is_default INTEGER, "
            "description TEXT, created_at TEXT, updated_at TEXT, deleted_at TEXT)"
        )
    )
    connection.execute(
        sa.text(
            "INSERT INTO request_priority_classes "
            "(id, name, value, builtin, is_default, created_at, updated_at) "
            "VALUES (1, 'normal', 0, 1, 1, '', '')"
        )
    )
    _principals_without_numbers(connection)
    connection.execute(sa.text("INSERT INTO principals (id, kind) VALUES (1, 'USER')"))
    connection.commit()

    migration._settle_request_priority_users()
    connection.commit()

    # No duplicate value-0 row was inserted.
    count = connection.execute(
        sa.text("SELECT COUNT(*) FROM request_priority_classes WHERE value = 0")
    ).scalar()
    assert count == 1
    settled = connection.execute(
        sa.text("SELECT request_priority_class_id FROM principals WHERE id = 1")
    ).scalar()
    assert settled == 1


def test_settle_leaves_a_number_bearing_database_to_the_conversion(db):
    """Where an earlier build of this release left the number, the startup
    conversion -- not this blanket settle -- places each user's class from
    that number. Settling here would overwrite a legacy grant with the
    baseline, so the presence of the number column holds the pass off."""
    connection = db
    connection.execute(
        sa.text(
            "CREATE TABLE principals (id INTEGER PRIMARY KEY, kind TEXT, "
            "request_priority INTEGER, request_priority_class_id INTEGER)"
        )
    )
    migration.upgrade()
    connection.commit()
    connection.execute(
        sa.text(
            "INSERT INTO principals (id, kind, request_priority) "
            "VALUES (1, 'USER', 40)"
        )
    )
    connection.commit()

    migration._settle_request_priority_users()
    connection.commit()

    got = connection.execute(
        sa.text("SELECT request_priority_class_id FROM principals WHERE id = 1")
    ).scalar()
    assert got is None
