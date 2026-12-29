"""History DDL must be repeatable and portable across supported SQL dialects."""

import importlib.util
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import sqlalchemy as sa
from sqlalchemy.dialects import mysql, postgresql
from sqlalchemy.schema import CreateTable


@pytest.fixture
def migration(monkeypatch):
    path = next(
        (Path(__file__).resolve().parents[2] / "gpustack/migrations/versions").glob(
            "*367a3982fcde*.py"
        )
    )
    spec = importlib.util.spec_from_file_location("revision_schema_migration", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "op", MagicMock())
    monkeypatch.setattr(module, "table_exists", lambda name: False)
    monkeypatch.setattr(module, "column_exists", lambda table, column: False)
    return module


@pytest.fixture
def router_migration(monkeypatch):
    paths = list(
        (Path(__file__).resolve().parents[2] / "gpustack/migrations/versions").glob(
            "*a7e2c9d4f681*.py"
        )
    )
    assert paths, "Router snapshots need a migration after the existing head"
    spec = importlib.util.spec_from_file_location("router_snapshot_migration", paths[0])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "op", MagicMock())
    monkeypatch.setattr(module, "table_exists", lambda name: True)
    monkeypatch.setattr(module, "column_exists", lambda table, column: False)
    inspector = MagicMock()
    inspector.get_indexes.return_value = []
    monkeypatch.setattr(module.sa, 'inspect', lambda bind: inspector)
    return module


@pytest.mark.parametrize("dialect", [postgresql.dialect(), mysql.dialect()])
def test_history_schema_constraints_and_default(migration, dialect):
    migration._upgrade_model_revisions()
    table_name, column = migration.op.add_column.call_args.args
    assert table_name == "models"
    assert column.name == "revision_history_limit"
    assert column.nullable is False
    assert column.server_default.arg == '10'

    args = migration.op.create_table.call_args.args
    metadata = sa.MetaData()
    for name in ("models", "principals"):
        sa.Table(name, metadata, sa.Column("id", sa.Integer, primary_key=True))
    table = sa.Table(args[0], metadata, *args[1:])
    ddl = str(CreateTable(table).compile(dialect=dialect))
    assert "UNIQUE (model_id, revision)" in ddl
    assert "REFERENCES models (id) ON DELETE CASCADE" in ddl
    assert "REFERENCES principals (id) ON DELETE SET NULL" in ddl
    assert "spec JSON NOT NULL" in ddl
    assert not table.c.created_at.nullable


@pytest.mark.parametrize(
    "has_column,has_table", [(True, True), (True, False), (False, True)]
)
def test_partial_upgrade_only_creates_missing_objects(
    migration, monkeypatch, has_column, has_table
):
    monkeypatch.setattr(migration, "column_exists", lambda *args: has_column)
    monkeypatch.setattr(migration, "table_exists", lambda *args: has_table)
    migration._upgrade_model_revisions()
    assert migration.op.add_column.call_count == int(not has_column)
    assert migration.op.create_table.call_count == int(not has_table)


@pytest.mark.parametrize("dialect", [postgresql.dialect(), mysql.dialect()])
def test_router_snapshot_is_nullable_portable_json(
    router_migration, monkeypatch, dialect
):
    from sqlalchemy.schema import CreateColumn

    migration = router_migration
    migration.upgrade()
    table, column = migration.op.add_column.call_args.args
    assert table == "model_instances"
    assert column.nullable
    assert "router_peer_snapshot JSON" in str(
        CreateColumn(column).compile(dialect=dialect)
    )
    migration.op.reset_mock()
    monkeypatch.setattr(migration, "column_exists", lambda *args: True)
    migration.upgrade()
    migration.op.add_column.assert_not_called()
    migration.downgrade()
    migration.op.drop_column.assert_called_once_with(
        "model_instances", "router_peer_snapshot"
    )


def test_router_snapshot_revision_runs_after_an_existing_database_head():
    from alembic.config import Config
    from alembic.script import ScriptDirectory

    cfg = Config()
    cfg.set_main_option(
        "script_location",
        str(Path(__file__).resolve().parents[2] / "gpustack/migrations"),
    )
    scripts = ScriptDirectory.from_config(cfg)
    revision = scripts.get_revision("a7e2c9d4f681")
    assert revision.down_revision == "f4a5b6c7d8e9"
    pending = list(
        scripts.iterate_revisions(scripts.get_current_head(), "f4a5b6c7d8e9")
    )
    assert revision.revision in {step.revision for step in pending}


def test_router_snapshot_is_not_added_by_the_shipped_bundle(migration):
    assert not hasattr(migration, "_upgrade_router_peer_snapshot")


@pytest.mark.parametrize(
    "table_exists,column_exists", [(False, False), (False, True), (True, False)]
)
def test_router_snapshot_absent_objects_make_downgrade_a_noop(
    router_migration, monkeypatch, table_exists, column_exists
):
    monkeypatch.setattr(router_migration, "table_exists", lambda _: table_exists)
    monkeypatch.setattr(router_migration, "column_exists", lambda *args: column_exists)
    router_migration.downgrade()
    router_migration.op.drop_column.assert_not_called()


@pytest.mark.parametrize('existing', [[], ['cluster_id'], ['cluster_id', 'model_id']])
def test_instance_lookup_indexes_preserve_existing_fk_indexes(
    lookup_migration, monkeypatch, existing
):
    migration = lookup_migration
    indexes = [{'name': field, 'column_names': [field, 'id']} for field in existing]
    inspector = MagicMock()
    inspector.get_indexes.return_value = indexes
    monkeypatch.setattr(migration.sa, 'inspect', lambda bind: inspector)
    monkeypatch.setattr(migration, 'table_exists', lambda name: True)
    migration._upgrade_model_instance_lookup_indexes()
    created = {call.args[0] for call in migration.op.create_index.call_args_list}
    assert created == {
        f'ix_model_instances_{field}'
        for field in ('cluster_id', 'model_id')
        if field not in existing
    }
    migration._downgrade_model_instance_lookup_indexes()
    migration.op.drop_index.assert_not_called()
    migration.op.create_index.reset_mock()
    inspector.get_indexes.return_value = [
        {'name': f'ix_model_instances_{field}', 'column_names': [field]}
        for field in ('cluster_id', 'model_id')
    ]
    migration._upgrade_model_instance_lookup_indexes()
    migration.op.create_index.assert_not_called()
    migration._downgrade_model_instance_lookup_indexes()
    assert migration.op.drop_index.call_count == 2


@pytest.mark.parametrize('dialect', [postgresql.dialect(), mysql.dialect()])
def test_instance_lookup_index_ddl_is_portable(dialect):
    from gpustack.schemas.models import ModelInstance
    from sqlalchemy.schema import CreateIndex

    for field in ('model_id', 'cluster_id'):
        index = next(
            ix
            for ix in ModelInstance.__table__.indexes
            if ix.name == f'ix_model_instances_{field}'
        )
        ddl = str(CreateIndex(index).compile(dialect=dialect))
        assert f'ON model_instances ({field})' in ddl


@pytest.fixture
def lookup_migration(monkeypatch):
    path = next(
        (Path(__file__).resolve().parents[2] / "gpustack/migrations/versions").glob(
            "*v2_3_1_database_changes.py"
        )
    )
    spec = importlib.util.spec_from_file_location("v231_migration", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "op", MagicMock())
    module.op.get_bind.return_value.dialect.name = 'postgresql'
    return module


@pytest.mark.parametrize('dialect', ['postgresql', 'mysql'])
def test_lookup_index_downgrade_preserves_required_mysql_fk_index(
    lookup_migration, monkeypatch, dialect
):
    migration = lookup_migration
    migration.op.get_bind.return_value.dialect.name = dialect
    inspector = MagicMock()
    inspector.get_indexes.return_value = [
        {'name': f'ix_model_instances_{field}', 'column_names': [field]}
        for field in ('cluster_id', 'model_id')
    ]
    inspector.get_foreign_keys.return_value = [
        {'constrained_columns': [field]} for field in ('cluster_id', 'model_id')
    ]
    monkeypatch.setattr(migration.sa, 'inspect', lambda bind: inspector)
    monkeypatch.setattr(migration, 'table_exists', lambda _: True)
    migration._downgrade_model_instance_lookup_indexes()
    assert migration.op.drop_index.call_count == (0 if dialect == 'mysql' else 2)


def test_v231_indexes_run_for_databases_already_at_v230():
    from alembic.config import Config
    from alembic.script import ScriptDirectory

    cfg = Config()
    cfg.set_main_option(
        "script_location",
        str(Path(__file__).resolve().parents[2] / "gpustack/migrations"),
    )
    scripts = ScriptDirectory.from_config(cfg)
    pending = scripts.iterate_revisions(scripts.get_current_head(), "a7e2c9d4f681")
    assert "c8d3e6f1a902" in {step.revision for step in pending}


def test_v231_bundle_applies_snapshot_and_lookup_indexes(lookup_migration, monkeypatch):
    migration = lookup_migration
    inspector = MagicMock()
    inspector.get_indexes.return_value = []
    monkeypatch.setattr(migration.sa, 'inspect', lambda bind: inspector)
    monkeypatch.setattr(migration, 'table_exists', lambda _: True)
    monkeypatch.setattr(migration, 'column_exists', lambda *args: False)
    migration.upgrade()
    assert migration.op.add_column.call_args.args[1].name == 'model_config_snapshot'
    assert migration.op.create_index.call_count == 2
    inspector.get_indexes.return_value = [
        {'name': f'ix_model_instances_{field}', 'column_names': [field]}
        for field in ('cluster_id', 'model_id')
    ]
    monkeypatch.setattr(migration, 'column_exists', lambda *args: True)
    migration.downgrade()
    assert migration.op.drop_index.call_count == 2
    migration.op.drop_column.assert_called_once_with(
        'model_instances', 'model_config_snapshot'
    )


def v24_migration_config(url=None):
    from alembic.config import Config

    config = Config()
    config.set_main_option(
        "script_location",
        str(Path(__file__).resolve().parents[2] / "gpustack/migrations"),
    )
    if url is not None:
        config.set_main_option("sqlalchemy.url", url)
    return config


def test_the_revision_graph_has_a_single_head():
    from alembic.script import ScriptDirectory

    scripts = ScriptDirectory.from_config(v24_migration_config())
    assert scripts.get_heads() == ["b6e37a509d24"]
    assert scripts.get_revision("b6e37a509d24").down_revision == "f8c4a291bd65"


@pytest.mark.parametrize("dialect", [postgresql.dialect(), mysql.dialect()])
def test_v24_bundle_adds_only_missing_nullable_columns(monkeypatch, dialect):
    from alembic.script import ScriptDirectory
    from sqlalchemy.schema import CreateColumn

    script = ScriptDirectory.from_config(v24_migration_config()).get_revision(
        "b6e37a509d24"
    )
    migration = script.module
    existing_columns = {("models", "disaggregation")}
    columns = existing_columns.copy()
    op = MagicMock()
    op.add_column.side_effect = lambda table, column: columns.add((table, column.name))
    op.drop_column.side_effect = lambda table, name: columns.remove((table, name))
    op.get_bind.return_value.execute.return_value.mappings.return_value.all.return_value = (
        []
    )
    monkeypatch.setattr(migration, "op", op)
    monkeypatch.setattr(migration, "table_exists", lambda table: True)
    monkeypatch.setattr(migration, "index_exists", lambda table, name: True)
    monkeypatch.setattr(
        migration, "column_exists", lambda table, name: (table, name) in columns
    )

    migration.upgrade()
    migration.upgrade()
    # The nullable columns the bundle adds with a plain ``add_column``. The
    # usage tables also get their image counters there, NOT NULL with a
    # server default; they are tracked so the set arithmetic stays honest
    # but are covered by test_image_usage_columns_migration.
    hash_type = "VARCHAR(255)" if dialect.name == "mysql" else "VARCHAR"
    expected = {
        ("inference_backends", "backend_family"): "VARCHAR(255)",
        ("benchmarks", "env"): "JSON",
        ("workers", "gpu_device_configs"): "JSON",
        ("models", "pd_revision_state"): "JSON",
        ("models", "scheduler_validation"): "VARCHAR(6)",
        ("models", "volume_mounts"): "JSON",
        ("model_instances", "scheduler_validation_result"): "JSON",
        ("model_instances", "pd_revision_id"): "INTEGER",
        ("model_revisions", "plan"): "JSON",
        ("runner_override_entries", "artifact"): "JSON",
        ("model_instances", "adapter_state"): "JSON",
        ("benchmarks", "dataset_image"): "JSON",
        ("model_route_targets", "groups"): "JSON",
        ("catalog_sources", "recipe_content"): (
            "LONGTEXT" if dialect.name == "mysql" else "TEXT"
        ),
        ("catalog_sources", "recipe_content_hash"): hash_type,
        ("catalog_sources", "recipe_remote_hash"): hash_type,
        ("catalog_model_entries", "payload_hash"): hash_type,
        # The former grant table exists in this scenario, so its fold carries
        # the grants onto the key's number column, which it adds when missing.
        ("api_keys", "request_priority"): "INTEGER",
        ("principals", "request_priority_class_id"): "INTEGER",
        ("api_keys", "request_priority_class_id"): "INTEGER",
    }
    usage_columns = {
        (table, column)
        for table in (
            "model_usages",
            "model_usage_details",
            "model_usage_details_archive",
        )
        for column in ("image_count", "image_pixel_count")
    } | {
        ("model_usages", "cluster_id"),
        *(
            (table, column)
            for table in ("model_usage_details", "model_usage_details_archive")
            for column in ("consumer_name", "consumer_principal_kind", "request_count")
        ),
    }
    # Never NULL, so it is not among the nullable columns; see below. Every
    # existing row gets the default the moment the column lands, which is what
    # lets the server read a policy off any user without a special case.
    policy_column = ("principals", "request_priority_policy")
    # The default mark on a class, on a database that already holds the
    # table: NOT NULL with a default, like the policy. Covered on its own in
    # test_request_priority_migration.
    default_column = ("request_priority_classes", "is_default")
    # The MCP servers' authorization mode: NOT NULL with a default, so every
    # existing server reads as governed. Covered on its own in
    # test_mcp_server_tables.
    authz_column = ("mcp_servers", "authz")
    # MCP tool-call usage shares the usage tables: a NOT NULL ``call_type``
    # defaulting to ``model`` plus nullable MCP dimensions, on the rollup and
    # both per-request tables. Covered on their own in
    # test_mcp_usage_columns_migration.
    mcp_usage_columns = {
        ("model_usages", column)
        for column in ("call_type", "mcp_server_id", "tool_name")
    } | {
        (table, column)
        for table in ("model_usage_details", "model_usage_details_archive")
        for column in (
            "call_type",
            "mcp_server_id",
            "tool_name",
            "mcp_session_id",
            "input_bytes",
            "output_bytes",
            "mcp_error",
        )
    }
    assert columns == existing_columns | set(
        expected
    ) | usage_columns | mcp_usage_columns | {
        policy_column,
        default_column,
        authz_column,
    }
    (policy_call,) = [
        call
        for call in op.add_column.call_args_list
        if call.args[1].name == "request_priority_policy"
    ]
    assert policy_call.args[1].nullable is False
    assert str(policy_call.args[1].server_default.arg) == "DECREASE_ONLY"
    (authz_call,) = [
        call
        for call in op.add_column.call_args_list
        if (call.args[0], call.args[1].name) == authz_column
    ]
    assert authz_call.args[1].nullable is False
    assert str(authz_call.args[1].server_default.arg) == "governed"

    nullable = [
        call
        for call in op.add_column.call_args_list
        if (call.args[0], call.args[1].name) in expected
    ]
    assert len(nullable) == len(expected)
    for call in nullable:
        table, column = call.args
        assert column.nullable
        ddl = CreateColumn(column).compile(dialect=dialect)
        # A name that is reserved on the dialect (``groups`` on MySQL) is
        # quoted; the DDL must still name exactly the expected column.
        quoted = dialect.identifier_preparer.quote(column.name)
        assert str(ddl) == f"{quoted} {expected[table, column.name]}"

    migration.downgrade()
    migration.downgrade()
    # The default mark goes with the classes table, which the downgrade drops
    # whole rather than column by column, and so does the MCP authorization
    # mode with its table; both pairs stay in this bookkeeping.
    # The plain number columns stay or are added back: each grant is written
    # onto one as its value before the column naming its class is dropped.
    assert columns == existing_columns | {
        default_column,
        authz_column,
        ("principals", "request_priority"),
        ("api_keys", "request_priority"),
    }
    dropped = {call.args for call in op.drop_column.call_args_list}
    assert dropped == (
        {(table, column) for (table, column) in expected}
        - {("api_keys", "request_priority")}
    ) | set(usage_columns) | mcp_usage_columns | {policy_column}


def test_v24_upgrade_preserves_unbound_pd_and_downgrade_restores_parent(tmp_path):
    from alembic import command

    engine = sa.create_engine(f'sqlite:///{tmp_path / "v24.db"}')
    try:
        config = v24_migration_config(str(engine.url))
        metadata = sa.MetaData()
        models = sa.Table(
            "models",
            metadata,
            sa.Column("id", sa.Integer, primary_key=True),
            sa.Column("disaggregation", sa.JSON(none_as_null=True)),
        )
        pd_config = {"mode": "vllm-nixl"}
        with engine.begin() as connection:
            metadata.create_all(connection)
            connection.execute(
                models.insert(),
                [
                    {"id": 1, "disaggregation": pd_config},
                    {"id": 2, "disaggregation": None},
                    {"id": 3, "disaggregation": {}},
                ],
            )
        command.stamp(config, "f8c4a291bd65")
        command.upgrade(config, "head")

        with engine.begin() as connection:
            models = sa.Table("models", sa.MetaData(), autoload_with=connection)
            states = sa.select(models.c.pd_revision_state).order_by(models.c.id)
            assert connection.execute(states).scalars().all() == [
                None,
                None,
                None,
            ]
            current_state = {"running_revision_id": 42}
            connection.execute(
                models.update()
                .where(models.c.id == 1)
                .values(pd_revision_state=current_state)
            )
            assert (
                connection.execute(
                    sa.text("SELECT version_num FROM alembic_version")
                ).scalar_one()
                == "b6e37a509d24"
            )
            inspector = sa.inspect(connection)
            assert "router_image_sources" in inspector.get_table_names()
            assert "router_override_entries" in inspector.get_table_names()
            assert any(
                ix["name"] == "ix_router_image_sources_name" and ix["unique"]
                for ix in inspector.get_indexes("router_image_sources")
            )
            assert any(
                ix["name"] == "ix_router_override_entries_service"
                for ix in inspector.get_indexes("router_override_entries")
            )

        command.upgrade(config, "head")
        with engine.connect() as connection:
            assert connection.execute(states).scalars().all() == [
                current_state,
                None,
                None,
            ]

        command.downgrade(config, "f8c4a291bd65")
        with engine.connect() as connection:
            inspector = sa.inspect(connection)
            assert "router_image_sources" not in inspector.get_table_names()
            assert "router_override_entries" not in inspector.get_table_names()
            models = sa.Table("models", sa.MetaData(), autoload_with=connection)
            assert list(models.c.keys()) == ["id", "disaggregation"]
            assert connection.execute(
                sa.select(models).order_by(models.c.id)
            ).all() == [(1, pd_config), (2, None), (3, {})]
            assert (
                connection.execute(
                    sa.text("SELECT version_num FROM alembic_version")
                ).scalar_one()
                == "f8c4a291bd65"
            )
    finally:
        engine.dispose()


def test_v24_router_source_tables_create_missing_indexes_when_tables_preexist(tmp_path):
    from alembic import command

    engine = sa.create_engine(f'sqlite:///{tmp_path / "v24_router_tables.db"}')
    try:
        config = v24_migration_config(str(engine.url))
        metadata = sa.MetaData()
        sa.Table(
            "router_override_entries",
            metadata,
            sa.Column("id", sa.Integer, primary_key=True),
            sa.Column("service", sa.String(), nullable=False),
        )
        sa.Table(
            "router_image_sources",
            metadata,
            sa.Column("id", sa.Integer, primary_key=True),
            sa.Column("name", sa.String(), nullable=False),
        )
        with engine.begin() as connection:
            metadata.create_all(connection)
        # The bundle runs from the previous release's head: the tables are
        # already there, and it must only add what they lack.
        command.stamp(config, "f8c4a291bd65")
        command.upgrade(config, "head")

        with engine.connect() as connection:
            inspector = sa.inspect(connection)
            assert any(
                ix["name"] == "ix_router_image_sources_name" and ix["unique"]
                for ix in inspector.get_indexes("router_image_sources")
            )
            assert any(
                ix["name"] == "ix_router_override_entries_service"
                for ix in inspector.get_indexes("router_override_entries")
            )

        with engine.begin() as connection:
            connection.execute(sa.text("DROP INDEX ix_router_image_sources_name"))

        command.downgrade(config, "f8c4a291bd65")
        with engine.connect() as connection:
            inspector = sa.inspect(connection)
            assert "router_image_sources" not in inspector.get_table_names()
            assert "router_override_entries" not in inspector.get_table_names()
    finally:
        engine.dispose()
