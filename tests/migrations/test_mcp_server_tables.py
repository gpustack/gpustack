"""Verify the MCP server tables in the v2.4.0 bundle revision."""

from pathlib import Path

from alembic.config import Config
from alembic.migration import MigrationContext
from alembic.operations import Operations
from alembic.script import ScriptDirectory
import sqlalchemy as sa

REVISION = 'b6e37a509d24'


def _load_bundle():
    config = Config()
    config.set_main_option(
        'script_location',
        str(Path(__file__).resolve().parents[2] / 'gpustack/migrations'),
    )
    scripts = ScriptDirectory.from_config(config)
    return scripts, scripts.get_revision(REVISION).module


def _run(connection, module, direction):
    context = MigrationContext.configure(connection)
    with Operations.context(context):
        if direction == 'upgrade':
            module._upgrade_mcp_server_tables()
        else:
            module._downgrade_mcp_server_tables()


def test_the_bundle_is_the_single_head():
    scripts, module = _load_bundle()
    assert len(scripts.get_heads()) == 1
    assert module.revision == REVISION


def test_mcp_tables_are_created_once_and_downgraded():
    _, module = _load_bundle()
    engine = sa.create_engine('sqlite:///:memory:')
    with engine.begin() as connection:
        connection.execute(sa.text('CREATE TABLE principals (id INTEGER PRIMARY KEY)'))
        _run(connection, module, 'upgrade')
        _run(connection, module, 'upgrade')

        inspector = sa.inspect(connection)
        assert {
            'mcp_servers',
            'mcp_server_principals',
        } <= set(inspector.get_table_names())

        server_columns = {
            column['name'] for column in inspector.get_columns('mcp_servers')
        }
        assert {
            'id',
            'slug',
            'name',
            'endpoint_url',
            'transport',
            'upstream_path',
            'auth',
            'enabled',
            'access_policy',
            'state',
            'state_message',
            'last_checked_at',
            'owner_principal_id',
            'created_at',
            'updated_at',
            'deleted_at',
        } <= server_columns

        unique = {
            tuple(
                sorted(
                    constraint.get('column_names')
                    or constraint.get('column_keys')
                    or []
                )
            )
            for constraint in inspector.get_unique_constraints('mcp_servers')
        }
        assert ('owner_principal_id', 'slug') in unique
        assert {
            'ix_mcp_servers_slug',
            'ix_mcp_servers_enabled',
            'ix_mcp_servers_owner_principal_id',
        } <= {index['name'] for index in inspector.get_indexes('mcp_servers')}

        principal_unique = {
            tuple(
                sorted(
                    constraint.get('column_names')
                    or constraint.get('column_keys')
                    or []
                )
            )
            for constraint in inspector.get_unique_constraints('mcp_server_principals')
        }
        assert ('mcp_server_id', 'principal_id') in principal_unique

        _run(connection, module, 'downgrade')
        _run(connection, module, 'downgrade')
        inspector = sa.inspect(connection)
        assert 'mcp_servers' not in inspector.get_table_names()
        assert 'mcp_server_principals' not in inspector.get_table_names()
