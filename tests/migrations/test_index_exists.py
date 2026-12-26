"""``index_exists`` on the databases whose indexes SQLAlchemy cannot all read."""

import importlib
from unittest.mock import MagicMock

import pytest
import sqlalchemy as sa
from sqlalchemy.dialects import mysql, postgresql

from gpustack.migrations import utils


@pytest.fixture
def connection(monkeypatch):
    connection = MagicMock()
    connection.dialect = mysql.dialect()
    inspector = MagicMock()
    # What SQLAlchemy finds on OceanBase, whatever indexes there are.
    inspector.get_indexes.return_value = []
    monkeypatch.setattr(utils.op, "get_bind", lambda: connection)
    monkeypatch.setattr(utils.sa, "inspect", lambda _: inspector)
    return connection


def _statements(connection):
    return [str(call.args[0]) for call in connection.execute.call_args_list]


@pytest.mark.parametrize("name, expected", [("ix_a", True), ("ix_b", False)])
def test_mysql_and_oceanbase_are_asked_for_their_indexes(connection, name, expected):
    rows = [{"Key_name": "PRIMARY"}, {"Key_name": "ix_a"}]
    connection.execute.return_value.mappings.return_value = rows
    assert utils.index_exists("order", name) is expected
    assert _statements(connection) == ["SHOW INDEX FROM `order`"]


def test_an_error_of_the_database_is_not_taken_for_a_missing_index(connection):
    lost = sa.exc.OperationalError("SHOW INDEX", {}, Exception("connection lost"))
    connection.execute.side_effect = lost
    with pytest.raises(sa.exc.OperationalError):
        utils.index_exists("models", "ix_a")


def test_postgresql_never_sees_a_statement_it_does_not_know(connection):
    """One that fails would end the transaction the whole upgrade runs in."""
    connection.dialect = postgresql.dialect()
    assert utils.index_exists("models", "ix_a") is False
    assert _statements(connection) == []


def test_the_benchmark_archive_can_be_upgraded_again(connection, monkeypatch):
    migration = importlib.import_module(
        "gpustack.migrations.versions."
        "2026_11_19_0100-f8c4a291bd65_benchmark_monitoring_payloads"
    )
    connection.execute.return_value.mappings.return_value = [
        {"Key_name": "ix_benchmark_monitoring_payloads_due"},
        {"Key_name": "ix_benchmark_monitoring_payloads_expiry"},
    ]
    op = MagicMock(get_bind=lambda: connection)
    monkeypatch.setattr(migration, "op", op)
    monkeypatch.setattr(migration, "table_exists", lambda _: True)
    monkeypatch.setattr(migration, "column_exists", lambda *_: True)
    migration.upgrade()
    op.create_index.assert_not_called()
