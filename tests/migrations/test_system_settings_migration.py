"""Compile the bundle DDL without connecting to a database."""

import importlib.util
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import sqlalchemy as sa
from sqlalchemy.dialects import mysql, postgresql
from sqlalchemy.schema import CreateTable

from gpustack.schemas.system_settings import SystemSetting


@pytest.mark.parametrize("dialect", [postgresql.dialect(), mysql.dialect()])
def test_system_settings_schema_and_reruns(dialect):
    revisions = Path(__file__).resolve().parents[2] / "gpustack/migrations/versions"
    (path,) = revisions.glob("*_v2_4_0_database_changes.py")
    spec = importlib.util.spec_from_file_location("settings_migration", path)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    migration.op = MagicMock()
    migration.table_exists = MagicMock(side_effect=[False, True, True, False])

    migration._create_system_settings()
    migration._create_system_settings()
    migration.op.create_table.assert_called_once()
    table, *columns = migration.op.create_table.call_args.args
    created = sa.Table(table, sa.MetaData(), *columns)
    expected = "MEDIUMTEXT" if dialect.name == "mysql" else "TEXT"
    assert created.c.encrypted_secrets.type.compile(dialect=dialect) == expected
    assert str(CreateTable(created).compile(dialect=dialect)) == str(
        CreateTable(SystemSetting.__table__).compile(dialect=dialect)
    )
    migration.op.execute.assert_not_called()
    migration._drop_system_settings()
    migration._drop_system_settings()
    migration.op.drop_table.assert_called_once_with("system_settings")
