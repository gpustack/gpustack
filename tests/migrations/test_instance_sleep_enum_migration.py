"""The ``SLEEPING`` label of the v2.4.0 bundle (b6e37a509d24) on PostgreSQL."""

import importlib
from unittest.mock import MagicMock

import pytest

migration = importlib.import_module(
    "gpustack.migrations.versions."
    "2026_11_26_1000-b6e37a509d24_v2_4_0_database_changes"
)


@pytest.fixture
def database(monkeypatch):
    """A PostgreSQL with one schema for this Server and one for another."""
    connection = MagicMock()
    connection.dialect.name = "postgresql"
    connection.own, connection.other = ["RUNNING"], ["RUNNING"]

    def execute(statement, *_):
        seen = list(connection.own)
        if "pg_type_is_visible" not in str(statement):
            seen += connection.other
        return [(label,) for label in seen]

    connection.execute.side_effect = execute
    monkeypatch.setattr(migration, "op", MagicMock(get_bind=lambda: connection))
    monkeypatch.setattr(migration, "table_exists", lambda _: True)
    monkeypatch.setattr(migration, "column_exists", lambda *_: True)
    monkeypatch.setattr(migration, "sql_enum", MagicMock())
    return connection


def test_the_label_of_another_schema_does_not_count(database):
    database.other.append("SLEEPING")
    migration._upgrade_instance_sleep()
    migration.sql_enum.add_enum_values.assert_called_once()


def test_an_upgrade_can_be_repeated(database):
    database.own.append("SLEEPING")
    migration._upgrade_instance_sleep()
    migration.sql_enum.add_enum_values.assert_not_called()


@pytest.mark.parametrize("times_before", [0, 1])
def test_a_downgrade_can_be_repeated(database, times_before):
    if not times_before:
        database.own.append("SLEEPING")
    migration._downgrade_instance_sleep()
    assert migration.sql_enum.remove_enum_values.call_count == 1 - times_before
