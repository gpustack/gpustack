"""Cross-database migration lock around online Alembic runs."""

from contextlib import contextmanager
import logging
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from alembic import command
from alembic.config import Config as AlembicConfig
from sqlalchemy import create_engine, text
from sqlalchemy.dialects import mysql, postgresql, sqlite

from gpustack.server.metrics_collector import _ROLLUP_LOCK_NAME
import gpustack.utils.db as db_utils
from gpustack.utils.db import (
    DEFAULT_MIGRATION_LOCK_TIMEOUT_SECONDS,
    _advisory_lock_key,
    _mysql_migration_lock_name,
    migration_lock,
)

ROOT = Path(__file__).resolve().parents[2]
CORE_LOCK_NAME = "gpustack.db_migration"
PLUGIN_LOCK_NAME = "gpustack_plugin.db_migration"


def _make_connection(
    dialect, *, in_transaction: bool = False, database: str = "gpustack"
):
    conn = MagicMock()
    conn.dialect = dialect
    conn.closed = False
    conn.invalidated = False
    conn.in_transaction.return_value = in_transaction
    conn.engine = SimpleNamespace(url=SimpleNamespace(database=database))
    return conn


def _executed_sql(conn):
    return [(str(call.args[0]), call.args[1]) for call in conn.execute.call_args_list]


def test_default_timeout_is_600_seconds():
    assert DEFAULT_MIGRATION_LOCK_TIMEOUT_SECONDS == 600


def test_advisory_lock_keys_are_distinct_signed_64bit_integers():
    names = [CORE_LOCK_NAME, PLUGIN_LOCK_NAME, _ROLLUP_LOCK_NAME]
    keys = [_advisory_lock_key(name) for name in names]
    assert len(set(keys)) == len(names)
    for key in keys:
        assert -(2**63) <= key <= 2**63 - 1
    assert _advisory_lock_key(CORE_LOCK_NAME) == _advisory_lock_key(CORE_LOCK_NAME)


def test_mysql_lock_names_are_scoped_per_database_and_within_64_chars():
    conn_a = _make_connection(mysql.dialect(), database="gpustack_a")
    conn_b = _make_connection(mysql.dialect(), database="gpustack_b")

    core_a = _mysql_migration_lock_name(conn_a, CORE_LOCK_NAME)
    core_b = _mysql_migration_lock_name(conn_b, CORE_LOCK_NAME)
    plugin_a = _mysql_migration_lock_name(conn_a, PLUGIN_LOCK_NAME)
    long_a = _mysql_migration_lock_name(conn_a, "x" * 100)

    assert core_a != core_b
    assert core_a != plugin_a
    for scoped in (core_a, core_b, plugin_a, long_a):
        assert len(scoped) <= 64


def test_mysql_lock_name_falls_back_to_select_database():
    conn = _make_connection(mysql.dialect(), database="")
    conn.execute.return_value.scalar.return_value = "fallback_db"
    scoped = _mysql_migration_lock_name(conn, CORE_LOCK_NAME)
    conn_direct = _make_connection(mysql.dialect(), database="fallback_db")
    assert scoped == _mysql_migration_lock_name(conn_direct, CORE_LOCK_NAME)
    assert str(conn.execute.call_args_list[0].args[0]) == "SELECT DATABASE()"


def test_postgresql_acquires_xact_lock_inside_transaction_without_commit_or_unlock():
    conn = _make_connection(postgresql.dialect(), in_transaction=True)
    conn.execute.return_value.scalar.return_value = True
    expected_key = _advisory_lock_key(CORE_LOCK_NAME)

    events = []
    with migration_lock(conn, CORE_LOCK_NAME):
        events.append("body")
        assert _executed_sql(conn) == [
            (
                "SELECT pg_try_advisory_xact_lock(CAST(:key AS BIGINT))",
                {"key": expected_key},
            )
        ]

    assert events == ["body"]
    # Transaction-scoped lock: never commits early and never calls session unlock.
    assert len(_executed_sql(conn)) == 1
    conn.commit.assert_not_called()
    conn.rollback.assert_not_called()


def test_postgresql_requires_active_transaction():
    conn = _make_connection(postgresql.dialect(), in_transaction=False)
    with pytest.raises(RuntimeError, match="active transaction"):
        with migration_lock(conn, CORE_LOCK_NAME):
            pytest.fail("body must not run outside an active transaction")


def test_postgresql_polls_logs_waiting_every_30s_and_acquires(monkeypatch, caplog):
    conn = _make_connection(postgresql.dialect(), in_transaction=True)
    conn.execute.return_value.scalar.side_effect = [False, False, False, True]
    clock = [0.0]

    def fake_monotonic():
        return clock[0]

    def fake_sleep(seconds):
        clock[0] += seconds

    monkeypatch.setattr(db_utils.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(db_utils.time, "sleep", fake_sleep)

    with caplog.at_level(logging.INFO, logger=db_utils.logger.name):
        with migration_lock(
            conn,
            CORE_LOCK_NAME,
            timeout_seconds=600,
            poll_interval_seconds=20.0,
            log_interval_seconds=30.0,
        ):
            pass

    assert len(_executed_sql(conn)) == 4
    wait_logs = [
        rec.getMessage() for rec in caplog.records if CORE_LOCK_NAME in rec.getMessage()
    ]
    # Logged immediately on first contention (t=0s) and again once >=30s elapsed (t=40s).
    assert len(wait_logs) == 2
    assert "elapsed 0s / 600s" in wait_logs[0]
    assert "elapsed 40s / 600s" in wait_logs[1]


def test_postgresql_times_out_after_limit_without_running_body(monkeypatch, caplog):
    conn = _make_connection(postgresql.dialect(), in_transaction=True)
    conn.execute.return_value.scalar.return_value = False
    clock = [0.0]

    monkeypatch.setattr(db_utils.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        db_utils.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s)
    )

    with caplog.at_level(logging.INFO, logger=db_utils.logger.name):
        with pytest.raises(TimeoutError, match="Timed out after 60s"):
            with migration_lock(
                conn,
                CORE_LOCK_NAME,
                timeout_seconds=60,
                poll_interval_seconds=30.0,
                log_interval_seconds=30.0,
            ):
                pytest.fail("body must not run after timeout")

    wait_logs = [
        rec.getMessage() for rec in caplog.records if CORE_LOCK_NAME in rec.getMessage()
    ]
    assert len(wait_logs) == 2


def test_mysql_acquires_with_scoped_name_and_releases_named_lock():
    conn = _make_connection(mysql.dialect(), database="gpustack_prod")
    scoped = _mysql_migration_lock_name(conn, CORE_LOCK_NAME)
    conn.execute.return_value.scalar.return_value = 1

    with migration_lock(conn, CORE_LOCK_NAME):
        assert _executed_sql(conn) == [
            ("SELECT GET_LOCK(:name, :timeout)", {"name": scoped, "timeout": 0})
        ]
        assert conn.commit.call_count == 1

    assert _executed_sql(conn) == [
        ("SELECT GET_LOCK(:name, :timeout)", {"name": scoped, "timeout": 0}),
        ("SELECT RELEASE_LOCK(:name)", {"name": scoped}),
    ]
    assert conn.commit.call_count == 2


def test_mysql_waits_in_30s_slices_logs_and_times_out(monkeypatch, caplog):
    conn = _make_connection(mysql.dialect(), database="gpustack_prod")
    scoped = _mysql_migration_lock_name(conn, CORE_LOCK_NAME)
    clock = [0.0]

    def fake_execute(stmt, params):
        if "GET_LOCK" in str(stmt):
            clock[0] += params["timeout"]
        result = MagicMock()
        result.scalar.return_value = 0
        return result

    conn.execute.side_effect = fake_execute
    monkeypatch.setattr(db_utils.time, "monotonic", lambda: clock[0])

    with caplog.at_level(logging.INFO, logger=db_utils.logger.name):
        with pytest.raises(TimeoutError, match="Timed out after 65s"):
            with migration_lock(
                conn,
                CORE_LOCK_NAME,
                timeout_seconds=65,
                slice_seconds=30,
                log_interval_seconds=30.0,
            ):
                pytest.fail("body must not run on timeout")

    waits = [params["timeout"] for _, params in _executed_sql(conn)]
    assert waits == [0, 30, 30, 5]
    wait_logs = [
        rec.getMessage() for rec in caplog.records if scoped in rec.getMessage()
    ]
    assert len(wait_logs) == 3
    assert "elapsed 0s / 65s" in wait_logs[0]
    assert "elapsed 30s / 65s" in wait_logs[1]
    assert "elapsed 60s / 65s" in wait_logs[2]


def test_mysql_releases_named_lock_on_migration_error():
    conn = _make_connection(mysql.dialect(), in_transaction=True, database="gpustack")
    scoped = _mysql_migration_lock_name(conn, CORE_LOCK_NAME)
    conn.execute.return_value.scalar.return_value = 1

    with pytest.raises(RuntimeError, match="migration failed"):
        with migration_lock(conn, CORE_LOCK_NAME, timeout_seconds=30):
            raise RuntimeError("migration failed")

    conn.rollback.assert_called_once()
    assert _executed_sql(conn)[-1] == (
        "SELECT RELEASE_LOCK(:name)",
        {"name": scoped},
    )


def test_mysql_release_failure_does_not_mask_original_error():
    conn = _make_connection(mysql.dialect(), database="gpustack")
    acquire_res = MagicMock()
    acquire_res.scalar.return_value = 1
    conn.execute.side_effect = [acquire_res, RuntimeError("connection lost")]

    with pytest.raises(ValueError, match="ddl failed"):
        with migration_lock(conn, CORE_LOCK_NAME):
            raise ValueError("ddl failed")


def test_mysql_null_status_raises_without_releasing():
    conn = _make_connection(mysql.dialect(), database="gpustack")
    conn.execute.return_value.scalar.return_value = None

    with pytest.raises(RuntimeError, match="GET_LOCK returned None"):
        with migration_lock(conn, CORE_LOCK_NAME, timeout_seconds=15):
            pytest.fail("body must not run when GET_LOCK errored")

    assert len(_executed_sql(conn)) == 1


def test_sqlite_is_a_noop():
    conn = _make_connection(sqlite.dialect())
    ran = False
    with migration_lock(conn, CORE_LOCK_NAME):
        ran = True
    assert ran is True
    conn.execute.assert_not_called()
    conn.commit.assert_not_called()


def test_closed_mysql_connection_skips_unlock():
    conn = _make_connection(mysql.dialect(), database="gpustack")
    conn.execute.return_value.scalar.return_value = 1
    with migration_lock(conn, CORE_LOCK_NAME):
        conn.closed = True
    assert len(_executed_sql(conn)) == 1


def test_offline_sql_mode_does_not_acquire_migration_lock(monkeypatch):
    """Offline SQL rendering (alembic upgrade --sql) never touches the database lock."""
    called = []
    monkeypatch.setattr(
        "gpustack.utils.db.migration_lock",
        lambda *args, **kwargs: called.append((args, kwargs)),
    )
    alembic_cfg = AlembicConfig()
    alembic_cfg.set_main_option(
        "script_location", str(ROOT / "gpustack" / "migrations")
    )
    alembic_cfg.set_main_option("sqlalchemy.url", "postgresql://user:pass@localhost/db")
    command.upgrade(alembic_cfg, "1dd9fa5b38ff", sql=True)
    assert called == []


def test_online_mode_invokes_migration_lock(monkeypatch, tmp_path):
    """Online Alembic runs enter migration_lock with the core lock name."""
    seen = []
    real_lock = migration_lock

    def _spy(connection, lock_name, *args, **kwargs):
        seen.append((connection.dialect.name, lock_name))
        return real_lock(connection, lock_name, *args, **kwargs)

    monkeypatch.setattr("gpustack.utils.db.migration_lock", _spy)
    alembic_cfg = AlembicConfig()
    alembic_cfg.set_main_option(
        "script_location", str(ROOT / "gpustack" / "migrations")
    )
    alembic_cfg.set_main_option(
        "sqlalchemy.url", f"sqlite:///{tmp_path / 'core_lock_test.db'}"
    )
    command.upgrade(alembic_cfg, "1dd9fa5b38ff")
    assert seen == [("sqlite", CORE_LOCK_NAME)]


def test_postgresql_env_holds_lock_on_dedicated_connection_across_mid_commit(
    monkeypatch,
):
    events = []
    lock = _make_connection(postgresql.dialect(), in_transaction=False)
    migration = _make_connection(postgresql.dialect(), in_transaction=False)
    lock_tx_active = False

    @contextmanager
    def lock_begin():
        nonlocal lock_tx_active
        lock_tx_active = True
        lock.in_transaction.return_value = True
        events.append("begin_lock_tx")
        try:
            yield
        finally:
            lock_tx_active = False
            lock.in_transaction.return_value = False
            events.append("end_lock_tx")

    lock.begin.side_effect = lock_begin
    connections = iter([lock, migration])

    @contextmanager
    def fake_connect(_connectable):
        connection = next(connections)
        events.append("connect_lock" if connection is lock else "connect_migration")
        yield connection

    @contextmanager
    def fake_begin_transaction():
        events.append("begin_migration")
        migration.in_transaction.return_value = True
        try:
            yield
        finally:
            migration.in_transaction.return_value = False
            events.append("end_migration")

    @contextmanager
    def spy_migration_lock(conn, lock_name, *args, **kwargs):
        assert conn is lock
        assert conn.in_transaction() is True
        assert lock_name == CORE_LOCK_NAME
        events.append("lock")
        yield
        events.append("unlock")

    def configure(**kwargs):
        assert kwargs["connection"] is migration

    def fake_run_migrations():
        events.append("upgrade_before_commit")
        assert lock_tx_active is True
        # Simulate an autocommit_block() committing the migration transaction midway.
        migration.commit()
        migration.in_transaction.return_value = False
        events.append("migration_mid_commit")
        assert lock_tx_active is True
        assert lock.in_transaction() is True
        events.append("upgrade_after_commit")

    fake_engine = MagicMock()
    fake_engine.dialect = postgresql.dialect()
    monkeypatch.setattr("sqlalchemy.engine_from_config", lambda *a, **k: fake_engine)
    monkeypatch.setattr(
        "gpustack.utils.db.connect_with_opengauss_auth_hint", fake_connect
    )
    monkeypatch.setattr("gpustack.utils.db.disable_mysql_autocommit", lambda _: None)
    monkeypatch.setattr("gpustack.utils.db.migration_lock", spy_migration_lock)
    monkeypatch.setattr("alembic.context.configure", configure)
    monkeypatch.setattr("alembic.context.begin_transaction", fake_begin_transaction)
    monkeypatch.setattr("alembic.context.run_migrations", fake_run_migrations)

    command.upgrade(_alembic_config("postgresql://user:pass@localhost/db"), "head")

    assert events == [
        "connect_lock",
        "begin_lock_tx",
        "lock",
        "connect_migration",
        "begin_migration",
        "upgrade_before_commit",
        "migration_mid_commit",
        "upgrade_after_commit",
        "end_migration",
        "unlock",
        "end_lock_tx",
    ]
    assert lock_tx_active is False


def _alembic_config(url):
    config = AlembicConfig()
    config.set_main_option("script_location", str(ROOT / "gpustack" / "migrations"))
    config.set_main_option("sqlalchemy.url", url)
    return config


def test_postgresql_lock_survives_a_real_alembic_autocommit(monkeypatch):
    url = os.environ.get("GPUSTACK_TEST_POSTGRES_URL")
    if not url:
        pytest.skip(
            "GPUSTACK_TEST_POSTGRES_URL must point to a disposable PostgreSQL database"
        )
    engine = create_engine(url)
    key = _advisory_lock_key(CORE_LOCK_NAME)
    statement = text("SELECT pg_try_advisory_xact_lock(CAST(:key AS BIGINT))")

    try:
        with engine.begin() as contender:

            def try_lock():
                return contender.execute(statement, {"key": key}).scalar_one()

            def migrate():
                from alembic import context

                migration = context.get_bind()
                # Each SELECT establishes a real database transaction and returns
                # its ID. Alembic must commit it before the autocommit block.
                before = migration.exec_driver_sql("SELECT txid_current()").scalar_one()
                assert try_lock() is False
                with context.get_context().autocommit_block():
                    assert (
                        migration.exec_driver_sql("SELECT txid_current()").scalar_one()
                        != before
                    )
                    assert try_lock() is False
                assert try_lock() is False

            monkeypatch.setattr("alembic.context.run_migrations", migrate)
            command.upgrade(_alembic_config(url), "head")
            assert try_lock() is True
    finally:
        engine.dispose()


def test_postgresql_reads_the_newest_state_after_a_wait(monkeypatch):
    """The isolation level is set before the first query, and only once."""
    conn = _make_connection(postgresql.dialect(), in_transaction=True)
    conn.execute.return_value.scalar.side_effect = [False, True]
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    with migration_lock(conn, CORE_LOCK_NAME):
        pass

    ran = [
        str(call.args[0])
        for call in conn.mock_calls
        if call[0] in ("execute", "exec_driver_sql")
    ]
    assert ran[0] == "SET TRANSACTION ISOLATION LEVEL READ COMMITTED"
    assert len(ran) == 4
    assert "set_config(name, '0', true)" in ran[1]
    assert "idle_in_transaction_session_timeout" in ran[1]
    assert "session_timeout" in ran[1]
    assert all("pg_try_advisory_xact_lock" in statement for statement in ran[2:])


def test_mysql_keeps_its_isolation_level():
    conn = _make_connection(mysql.dialect())
    conn.execute.return_value.scalar.return_value = 1
    with migration_lock(conn, CORE_LOCK_NAME):
        pass
    conn.exec_driver_sql.assert_not_called()
