import importlib.util
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from sqlalchemy.dialects import mysql, postgresql
from sqlalchemy.schema import CreateColumn

from gpustack.server.usage_details_archiver import _assert_archive_shape_aligned

USAGE_TABLES = {"model_usages", "model_usage_details", "model_usage_details_archive"}
DETAIL_TABLES = {"model_usage_details", "model_usage_details_archive"}
MEDIA_ROLLUP_COLUMNS = {
    "media_count",
    "media_pixels",
    "output_duration_ms",
    "input_duration_ms",
    "input_characters",
    "unknown_duration_requests",
}
MEDIA_DETAIL_NONNULL_COLUMNS = {"media_count", "media_pixels", "input_characters"}
MEDIA_DETAIL_NULLABLE_BIGINT_COLUMNS = {"output_duration_ms", "input_duration_ms"}
MEDIA_DETAIL_DIMENSION_COLUMNS = {"media_width", "media_height"}


@pytest.fixture
def migration(monkeypatch):
    path = (
        Path(__file__).resolve().parents[2]
        / "gpustack/migrations/versions"
        / "2026_11_26_1000-b6e37a509d24_v2_4_0_database_changes.py"
    )
    spec = importlib.util.spec_from_file_location("video_usage_migration", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "op", MagicMock())
    monkeypatch.setattr(module, "table_exists", lambda name: name != "video_usage_jobs")
    monkeypatch.setattr(module, "column_exists", lambda *args: False)
    monkeypatch.setattr(module, "index_exists", lambda *args: False)
    return module


def _media_column_calls(op_method):
    target_cols = (
        MEDIA_ROLLUP_COLUMNS
        | MEDIA_DETAIL_NONNULL_COLUMNS
        | MEDIA_DETAIL_NULLABLE_BIGINT_COLUMNS
        | MEDIA_DETAIL_DIMENSION_COLUMNS
    )
    return [
        c
        for c in op_method.call_args_list
        if c.args[0] in USAGE_TABLES
        and (
            (hasattr(c.args[1], "name") and c.args[1].name in target_cols)
            or (isinstance(c.args[1], str) and c.args[1] in target_cols)
        )
    ]


@pytest.mark.parametrize("dialect", [postgresql.dialect(), mysql.dialect()])
def test_media_columns_and_ledger_table_created(migration, dialect):
    migration.upgrade()

    calls = _media_column_calls(migration.op.add_column)
    added = {(c.args[0], c.args[1].name) for c in calls}
    expected = {("model_usages", col) for col in MEDIA_ROLLUP_COLUMNS} | {
        (t, col)
        for t in DETAIL_TABLES
        for col in (
            MEDIA_DETAIL_NONNULL_COLUMNS
            | MEDIA_DETAIL_NULLABLE_BIGINT_COLUMNS
            | MEDIA_DETAIL_DIMENSION_COLUMNS
        )
    }
    assert added == expected
    # model_usages stays free of per-request dimension columns.
    assert ("model_usages", "media_width") not in added
    assert ("model_usages", "media_height") not in added

    for call in calls:
        table, column = call.args[0], call.args[1]
        ddl = str(CreateColumn(column).compile(dialect=dialect))
        if (
            table in DETAIL_TABLES
            and column.name in MEDIA_DETAIL_NULLABLE_BIGINT_COLUMNS
        ):
            assert column.nullable is True
            assert "BIGINT" in ddl
        elif column.name in MEDIA_DETAIL_DIMENSION_COLUMNS:
            assert column.nullable is True
            assert "INT" in ddl
        else:
            assert column.nullable is False
            assert "BIGINT" in ddl and "DEFAULT '0'" in ddl and "NOT NULL" in ddl

    created_tables = [c.args[0] for c in migration.op.create_table.call_args_list]
    assert "video_usage_jobs" in created_tables
    batch_op = migration.op.batch_alter_table.return_value.__enter__.return_value
    video_indexes = {c.args[0] for c in batch_op.create_index.call_args_list}
    assert "ix_video_usage_jobs_status_created_at" in video_indexes


def test_postgresql_enum_upgrade_uses_autocommit_and_is_idempotent(
    migration, monkeypatch
):
    conn = MagicMock()
    conn.dialect.name = "postgresql"
    conn.execute.return_value.fetchall.return_value = [("IMAGE_GENERATION",)]
    migration.op.get_bind.return_value = conn
    migration.op.get_context.return_value.autocommit_block.return_value = nullcontext()

    migration.upgrade()

    executed_sql = [str(c.args[0]) for c in conn.execute.call_args_list]
    assert any(
        "ALTER TYPE operationenum ADD VALUE 'VIDEO_GENERATION'" in sql
        for sql in executed_sql
    )
    migration.op.get_context.return_value.autocommit_block.assert_called_once()

    # Re-run when label already exists: no second ALTER TYPE.
    conn.reset_mock()
    conn.execute.return_value.fetchall.return_value = [
        ("IMAGE_GENERATION",),
        ("VIDEO_GENERATION",),
    ]
    migration._upgrade_video_operation_enum()
    executed_sql = [str(c.args[0]) for c in conn.execute.call_args_list]
    assert not any("ALTER TYPE" in sql for sql in executed_sql)


@pytest.mark.parametrize(
    "labels, expect_add",
    [
        (["CHAT_COMPLETION", "AUDIO_TRANSCRIPTION"], True),
        (["CHAT_COMPLETION", "AUDIO_TRANSCRIPTION", "VIDEO_GENERATION"], False),
    ],
)
def test_postgresql_enum_upgrade_with_uncommitted_labels(migration, labels, expect_add):
    """Labels added earlier in the open transaction can be listed.

    PostgreSQL 16 and earlier raise when a query produces an enum value whose
    label is uncommitted, as enum_range() does; the label names in pg_enum stay
    readable.
    """
    executed_sql = []

    def execute(stmt, params=None):
        sql = str(stmt)
        executed_sql.append(sql)
        if "enum_range" in sql or "enum_first" in sql or "enum_last" in sql:
            raise RuntimeError(
                'unsafe use of new value "AUDIO_TRANSCRIPTION" '
                'of enum type operationenum'
            )
        result = MagicMock()
        if "pg_enum" in sql:
            result.fetchall.return_value = [(label,) for label in labels]
        return result

    conn = MagicMock()
    conn.dialect.name = "postgresql"
    conn.execute.side_effect = execute
    migration.op.get_bind.return_value = conn
    migration.op.get_context.return_value.autocommit_block.return_value = nullcontext()

    migration._upgrade_video_operation_enum()

    added = [sql for sql in executed_sql if "ALTER TYPE" in sql]
    assert added == (
        ["ALTER TYPE operationenum ADD VALUE 'VIDEO_GENERATION'"] if expect_add else []
    )


def test_mysql_enum_upgrade_and_downgrade(migration, monkeypatch):
    conn = MagicMock()
    conn.dialect.name = "mysql"
    migration.op.get_bind.return_value = conn
    monkeypatch.setattr(migration, "column_exists", lambda t, c: c == "operation")
    add_mock = MagicMock()
    mod_mock = MagicMock()
    monkeypatch.setattr(migration.sql_enum, "add_mysql_enum_values", add_mock)
    monkeypatch.setattr(migration.sql_enum, "modify_mysql_table_column_enum", mod_mock)

    migration._upgrade_video_operation_enum()
    add_mock.assert_called_once_with(
        {
            "model_usages": "operation",
            "model_usage_details": "operation",
            "model_usage_details_archive": "operation",
        },
        "VIDEO_GENERATION",
    )

    migration._downgrade_video_operation_enum()
    assert mod_mock.call_count == 3


def test_downgrade_drops_video_ledger_and_media_columns(migration, monkeypatch):
    monkeypatch.setattr(migration, "table_exists", lambda name: True)
    monkeypatch.setattr(migration, "column_exists", lambda table, col: True)

    migration.downgrade()

    dropped_tables = [c.args[0] for c in migration.op.drop_table.call_args_list]
    assert "video_usage_jobs" in dropped_tables
    dropped = {c.args for c in _media_column_calls(migration.op.drop_column)}
    assert dropped == (
        {("model_usages", col) for col in MEDIA_ROLLUP_COLUMNS}
        | {
            (t, col)
            for t in DETAIL_TABLES
            for col in (
                MEDIA_DETAIL_NONNULL_COLUMNS
                | MEDIA_DETAIL_NULLABLE_BIGINT_COLUMNS
                | MEDIA_DETAIL_DIMENSION_COLUMNS
            )
        }
    )


def test_mysql_non_enum_varchar_operation_upgrade_and_downgrade_do_not_crash(
    migration, monkeypatch
):
    """Non-mocked sql_enum test: MySQL varchar(16)/varchar(32) operation columns
    must widen safely on upgrade and be skipped cleanly (no ValueError) by
    ``sql_enum.modify_mysql_table_column_enum`` on both upgrade and downgrade.
    """
    executed_sql = []

    class FakeResult:
        def __init__(self, row):
            self._row = row

        def fetchone(self):
            return self._row

        def first(self):
            return self._row

    class FakeMySQLConn:
        dialect = mysql.dialect()

        def execute(self, stmt, params=None):
            sql = str(stmt)
            executed_sql.append((sql, params))
            if "information_schema.COLUMNS" in sql and params:
                table = params.get("table_name") or params.get("table")
                if table == "model_usages":
                    return FakeResult(("varchar(16)", "YES", None))
                return FakeResult(("varchar(32)", "YES", None))
            return FakeResult(None)

    conn = FakeMySQLConn()
    monkeypatch.setattr(migration.op, "get_bind", lambda: conn)
    monkeypatch.setattr(migration.sql_enum.op, "get_bind", lambda: conn)
    monkeypatch.setattr(migration, "column_exists", lambda t, c: c == "operation")

    # Upgrade widens model_usages.operation from varchar(16) -> VARCHAR(32)
    # and does NOT crash trying to parse varchar(...) as enum(...).
    migration._upgrade_video_operation_enum()
    assert any(
        "ALTER TABLE `model_usages` MODIFY COLUMN `operation` VARCHAR(32) NULL" in sql
        for sql, _ in executed_sql
    )
    assert not any("ENUM(" in sql.upper() for sql, _ in executed_sql)

    # Downgrade also skips non-ENUM columns cleanly without raising ValueError.
    executed_sql.clear()
    migration._downgrade_video_operation_enum()
    assert not any("ALTER TABLE" in sql for sql, _ in executed_sql)


def test_usage_details_and_archive_columns_remain_aligned():
    _assert_archive_shape_aligned()
