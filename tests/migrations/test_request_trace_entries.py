from io import StringIO
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import sqlalchemy as sa
from alembic.config import Config
from alembic.migration import MigrationContext
from alembic.operations import Operations
from alembic.script import ScriptDirectory

from gpustack.schemas.request_trace_entry import RequestTraceEntry


@pytest.fixture
def migration():
    config = Config()
    config.set_main_option(
        "script_location",
        str(Path(__file__).resolve().parents[2] / "gpustack/migrations"),
    )
    return ScriptDirectory.from_config(config).get_revision("b6e37a509d24").module


@pytest.mark.parametrize(
    "dialect, expected",
    [
        (
            "postgresql",
            "(model_id, scope, started_ns, trace_id, entry_span_id) WHERE disconnected",
        ),
        (
            "mysql",
            "(model_id, scope, disconnected, started_ns, trace_id, entry_span_id)",
        ),
    ],
)
def test_trace_indexes_follow_page_order(migration, monkeypatch, dialect, expected):
    statements = []
    engine = sa.create_mock_engine(
        f"{dialect}://",
        lambda ddl, *a, **kw: statements.append(
            str(ddl.compile(dialect=engine.dialect))
        ),
    )
    RequestTraceEntry.__table__.create(engine)
    output = StringIO()
    context = MigrationContext.configure(
        dialect_name=dialect, opts={"as_sql": True, "output_buffer": output}
    )
    monkeypatch.setattr(migration, "table_exists", lambda name: False)
    with Operations.context(context):
        migration._create_request_trace_entries()

    prefix = "CREATE INDEX ix_trace_disconnect ON request_trace_entries "
    status = "CREATE INDEX ix_trace_status ON request_trace_entries "
    for sql in ("\n".join(statements), output.getvalue()):
        assert sql.count(status) == 1
        if dialect == "postgresql":
            assert (
                status + "(model_id, scope, status_class, started_ns, trace_id, "
                "entry_span_id) WHERE status_class IS NOT NULL AND status_class <> 2"
                in sql
            )
            assert "ix_trace_instance" not in sql
        else:
            assert status + "(model_id, scope, status_class, started_ns)" in sql
            assert (
                "CREATE INDEX ix_trace_instance ON request_trace_entries "
                "(model_id, scope, instance_id, started_ns)" in sql
            )
        assert "status_class SMALLINT" in sql
        assert "alternate_id" not in sql
        assert "ix_trace_alternate" not in sql
        assert (
            "CREATE INDEX ix_trace_page ON request_trace_entries "
            "(model_id, scope, started_ns, trace_id, entry_span_id)" in sql
        )
        assert sql.count(prefix) == 1
        assert prefix + expected in sql


def test_mysql_trace_indexes_resume_when_reflection_misses_existing_keys(
    migration, monkeypatch
):
    # OceanBase adds BLOCK_SIZE to SHOW CREATE TABLE. MySQL reflection
    # can miss every key even though the database has already committed it.
    existing = {
        "ix_trace_page",
        "ix_trace_disconnect",
        "ix_trace_request",
        "ix_trace_expiry",
        "ix_trace_status",
    }
    ops = MagicMock()
    bind = ops.get_bind.return_value
    bind.dialect.name = "mysql"
    bind.execute.return_value.scalars.return_value = existing
    create = ops.batch_alter_table.return_value.__enter__.return_value.create_index
    monkeypatch.setattr(migration, "op", ops)
    monkeypatch.setattr(migration, "table_exists", lambda _: True)
    monkeypatch.setattr(migration, "index_exists", lambda *_: False)

    migration._create_request_trace_entries()
    create.assert_called_once()
    assert create.call_args.args[0] == "ix_trace_instance"
    sql, params = bind.execute.call_args.args
    assert "information_schema.STATISTICS" in str(sql)
    assert "TABLE_SCHEMA = DATABASE()" in str(sql)
    assert params == {"table_name": "request_trace_entries"}

    existing.add("ix_trace_instance")
    create.reset_mock()
    migration._create_request_trace_entries()
    create.assert_not_called()
    ops.create_table.assert_not_called()


def test_trace_index_upgrade_resume_and_downgrade(migration):
    table = RequestTraceEntry.__table__
    engine = sa.create_engine("sqlite://")
    with engine.begin() as conn, Operations.context(MigrationContext.configure(conn)):
        migration.upgrade()
        conn.execute(
            table.insert().values(
                trace_id="ab",
                entry_span_id="0000000000000001",
                model_id=1,
                scope="platform",
                started_ns=123,
                duration_ns=456,
                observed_by="gpustack.higress",
                disconnected=False,
            )
        )
        conn.execute(sa.text("DROP INDEX ix_trace_disconnect"))
        migration.upgrade()
        migration.upgrade()
        assert conn.execute(sa.select(table.c.trace_id)).scalar_one() == "ab"
        indexes = sa.inspect(conn).get_indexes(table.name)
        migration.downgrade()
        migration.downgrade()
        assert not sa.inspect(conn).has_table(table.name)
        table.create(conn)
        assert sa.inspect(conn).get_indexes(table.name) == indexes
    engine.dispose()
