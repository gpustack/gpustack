"""Verify openGauss gpu_devices_view handling for worker table migrations."""

import importlib.util
from pathlib import Path
from unittest.mock import MagicMock

from alembic.migration import MigrationContext
from alembic.operations import Operations
import pytest
import sqlalchemy as sa

from gpustack.schemas.stmt import (
    worker_after_create_view_stmt_opengauss,
    worker_after_drop_view_stmt_postgres,
)

VERSIONS_DIR = Path(__file__).resolve().parents[2] / "gpustack/migrations/versions"


def _load_migration(glob_pattern: str, module_name: str):
    (path,) = VERSIONS_DIR.glob(glob_pattern)
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run_migration(connection, fn):
    context = MigrationContext.configure(connection)
    with Operations.context(context):
        fn()


@pytest.mark.parametrize(
    "glob_pattern, module_name, column_name",
    [
        (
            "*_kv_transfer_interfaces.py",
            "kv_transfer_interfaces_migration",
            "kv_transfer_ifname",
        ),
        (
            "*_v2_4_0_database_changes.py",
            "v2_4_0_worker_view_migration",
            "gpu_device_configs",
        ),
        (
            "*_v2_4_0_database_changes.py",
            "v2_4_0_worker_proxy_ready_view_migration",
            "proxy_ready",
        ),
    ],
)
@pytest.mark.parametrize("opengauss", [True, False])
def test_worker_column_migration_drops_view_before_alter_on_opengauss(
    monkeypatch, glob_pattern, module_name, column_name, opengauss
):
    """On openGauss, migrations that alter ``workers`` must drop
    ``gpu_devices_view`` before adding or dropping columns; on other
    databases the view is left untouched.
    """
    module = _load_migration(glob_pattern, module_name)
    columns = set()
    events = []

    mock_op = MagicMock()
    mock_op.execute.side_effect = lambda stmt: events.append(("execute", str(stmt)))

    def _add_column(table, column):
        events.append(("add_column", table, column.name))
        if table == "workers":
            columns.add(column.name)

    def _drop_column(table, col):
        events.append(("drop_column", table, col))
        if table == "workers":
            columns.remove(col)

    mock_op.add_column.side_effect = _add_column
    mock_op.drop_column.side_effect = _drop_column

    monkeypatch.setattr(module, "op", mock_op)
    monkeypatch.setattr(module, "is_opengauss", lambda bind: opengauss)
    monkeypatch.setattr(module, "table_exists", lambda table: table == "workers")
    monkeypatch.setattr(
        module,
        "column_exists",
        lambda table, col: table == "workers" and col in columns,
    )

    module.upgrade()
    module.upgrade()

    drop_event = ("execute", worker_after_drop_view_stmt_postgres)
    add_event = ("add_column", "workers", column_name)
    assert events.count(add_event) == 1
    if opengauss:
        assert events.count(drop_event) == 1
        assert events.index(drop_event) < events.index(add_event)
    else:
        assert drop_event not in events

    events.clear()
    module.downgrade()
    module.downgrade()

    drop_col_event = ("drop_column", "workers", column_name)
    assert events.count(drop_col_event) == 1
    if opengauss:
        assert events.count(drop_event) == 1
        assert events.index(drop_event) < events.index(drop_col_event)
    else:
        assert drop_event not in events


@pytest.mark.parametrize("opengauss", [True, False])
def test_v24_incremental_proxy_ready_migration_drops_view_once_on_opengauss(
    monkeypatch, opengauss
):
    """When ``workers.gpu_device_configs`` already exists and only
    ``workers.proxy_ready`` is missing, openGauss must still drop
    ``gpu_devices_view`` exactly once before altering ``workers``.
    """
    module = _load_migration(
        "*_v2_4_0_database_changes.py",
        "v2_4_0_incremental_proxy_ready_view_migration",
    )
    columns = {"gpu_device_configs"}
    events = []

    mock_op = MagicMock()
    mock_op.execute.side_effect = lambda stmt: events.append(("execute", str(stmt)))

    def _add_column(table, column):
        events.append(("add_column", table, column.name))
        if table == "workers":
            columns.add(column.name)

    def _drop_column(table, col):
        events.append(("drop_column", table, col))
        if table == "workers":
            columns.remove(col)

    mock_op.add_column.side_effect = _add_column
    mock_op.drop_column.side_effect = _drop_column

    monkeypatch.setattr(module, "op", mock_op)
    monkeypatch.setattr(module, "is_opengauss", lambda bind: opengauss)
    monkeypatch.setattr(module, "table_exists", lambda table: table == "workers")
    monkeypatch.setattr(
        module,
        "column_exists",
        lambda table, col: table == "workers" and col in columns,
    )

    module.upgrade()
    module.upgrade()

    drop_event = ("execute", worker_after_drop_view_stmt_postgres)
    add_event = ("add_column", "workers", "proxy_ready")
    assert events.count(add_event) == 1
    assert ("add_column", "workers", "gpu_device_configs") not in events
    if opengauss:
        assert events.count(drop_event) == 1
        assert events.index(drop_event) < events.index(add_event)
    else:
        assert drop_event not in events

    events.clear()
    columns.discard("gpu_device_configs")
    module.downgrade()
    module.downgrade()

    drop_col_event = ("drop_column", "workers", "proxy_ready")
    assert events.count(drop_col_event) == 1
    assert ("drop_column", "workers", "gpu_device_configs") not in events
    if opengauss:
        assert events.count(drop_event) == 1
        assert events.index(drop_event) < events.index(drop_col_event)
    else:
        assert drop_event not in events


def test_kv_transfer_interfaces_migration_is_idempotent_on_sqlite():
    """``921586f4a09b`` adds and drops ``workers.kv_transfer_ifname``
    idempotently without dropping views on non-openGauss dialects.
    """
    module = _load_migration(
        "*_kv_transfer_interfaces.py", "kv_transfer_interfaces_sqlite"
    )
    engine = sa.create_engine("sqlite:///:memory:")
    with engine.begin() as conn:
        conn.execute(
            sa.text("CREATE TABLE workers (id INTEGER PRIMARY KEY, name TEXT NOT NULL)")
        )
        conn.execute(sa.text("CREATE VIEW gpu_devices_view AS SELECT id FROM workers"))

        _run_migration(conn, module.upgrade)
        _run_migration(conn, module.upgrade)
        cols = {c["name"] for c in sa.inspect(conn).get_columns("workers")}
        assert "kv_transfer_ifname" in cols
        assert "gpu_devices_view" in sa.inspect(conn).get_view_names()

        _run_migration(conn, module.downgrade)
        _run_migration(conn, module.downgrade)
        cols = {c["name"] for c in sa.inspect(conn).get_columns("workers")}
        assert "kv_transfer_ifname" not in cols
        assert "gpu_devices_view" in sa.inspect(conn).get_view_names()


def test_opengauss_gpu_devices_view_avoids_from_clause_lateral_srf():
    """The openGauss ``gpu_devices_view`` expands ``generate_series`` in a
    subquery SELECT list rather than an implicit-lateral FROM-clause SRF so
    ``pg_get_viewdef()`` does not emit ``LATERAL``.
    """
    ddl = worker_after_create_view_stmt_opengauss
    assert "FROM (" in ddl
    assert "generate_series(" in ddl
    assert "AS idx" in ddl
    assert "AS s(idx)" not in ddl
    assert "LATERAL" not in ddl
    assert not sa.text(ddl)._bindparams
