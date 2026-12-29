"""Verify the MCP tables in the v2.4.0 bundle revision.

The MCP schema lands in its final shape directly in the bundle: the spec
``state`` / projected ``status`` server columns, the governed tool catalog and
both grant tables. The intra-release revisions that first added an ``enabled``
switch, a ``published`` tool flag, ``display_name`` and ``upstream_path`` and
then dropped them are folded in here, so a fresh install never carries them.
"""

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


def _run(connection, module, helper):
    context = MigrationContext.configure(connection)
    with Operations.context(context):
        getattr(module, helper)()


def test_the_bundle_is_the_single_head():
    scripts, module = _load_bundle()
    assert len(scripts.get_heads()) == 1
    assert module.revision == REVISION


def test_mcp_server_tables_are_created_once_and_downgraded():
    _, module = _load_bundle()
    engine = sa.create_engine('sqlite:///:memory:')
    with engine.begin() as connection:
        connection.execute(sa.text('CREATE TABLE principals (id INTEGER PRIMARY KEY)'))
        _run(connection, module, '_upgrade_mcp_server_tables')
        _run(connection, module, '_upgrade_mcp_server_tables')

        inspector = sa.inspect(connection)
        assert {
            'mcp_servers',
            'mcp_server_principals',
        } <= set(inspector.get_table_names())

        server_columns = {
            column['name'] for column in inspector.get_columns('mcp_servers')
        }
        # The final shape: spec state plus the projected status, the built-in
        # flag, the authorization mode and the session/protocol columns.
        assert {
            'id',
            'slug',
            'name',
            'endpoint_url',
            'transport',
            'auth',
            'access_policy',
            'state',
            'status',
            'status_reason',
            'status_message',
            'last_synced_at',
            'builtin',
            'authz',
            'session_required',
            'protocol_version',
            'owner_principal_id',
            'created_at',
            'updated_at',
            'deleted_at',
        } <= server_columns
        # The transient intra-release columns never land on a fresh install.
        assert (
            not {
                'display_name',
                'upstream_path',
                'enabled',
                'hub_enabled',
                'state_message',
                'last_checked_at',
            }
            & server_columns
        )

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
        indexes = {index['name'] for index in inspector.get_indexes('mcp_servers')}
        assert {
            'ix_mcp_servers_slug',
            'ix_mcp_servers_state',
            'ix_mcp_servers_owner_principal_id',
        } <= indexes
        assert 'ix_mcp_servers_enabled' not in indexes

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

        _run(connection, module, '_downgrade_mcp_server_tables')
        _run(connection, module, '_downgrade_mcp_server_tables')
        inspector = sa.inspect(connection)
        assert 'mcp_servers' not in inspector.get_table_names()
        assert 'mcp_server_principals' not in inspector.get_table_names()


def test_an_older_table_gains_authz_and_the_builtin_row_moves_to_its_slug():
    """A database seeded by an older build has no ``authz`` and the underscore
    slug. The step adds the column with the governed default, marks the
    built-in row delegated and renames it in place, and is idempotent."""
    _, module = _load_bundle()
    engine = sa.create_engine('sqlite:///:memory:')
    with engine.begin() as connection:
        connection.execute(sa.text('CREATE TABLE principals (id INTEGER PRIMARY KEY)'))
        _run(connection, module, '_upgrade_mcp_server_tables')
        connection.execute(sa.text('ALTER TABLE mcp_servers DROP COLUMN authz'))
        insert = (
            'INSERT INTO mcp_servers (id, name, transport, endpoint_url, '
            'access_policy, owner_principal_id, state, status, builtin, '
            'session_required, slug, created_at, updated_at) VALUES '
            "(:id, :name, 'streamable_http', 'https://gpustack.example.com/mcp', "
            "'authed', 1, 'enabled', 'Ready', :builtin, 0, :slug, "
            "'2026-01-01 00:00:00', '2026-01-01 00:00:00')"
        )
        connection.execute(
            sa.text(insert),
            {
                'id': 8,
                'name': 'GPUStack Helper',
                'builtin': 1,
                'slug': 'gpustack_helper',
            },
        )
        connection.execute(
            sa.text(insert),
            {'id': 9, 'name': 'docs', 'builtin': 0, 'slug': 'docs'},
        )

        _run(connection, module, '_upgrade_mcp_server_tables')
        _run(connection, module, '_upgrade_mcp_server_tables')

        authz = {
            column['name']: column
            for column in sa.inspect(connection).get_columns('mcp_servers')
        }['authz']
        assert authz['nullable'] is False
        # A pre-existing ordinary row reads as governed.
        assert (
            connection.execute(
                sa.text("SELECT authz FROM mcp_servers WHERE slug = 'docs'")
            ).scalar()
            == 'governed'
        )
        # The built-in row was moved, not duplicated.
        rows = connection.execute(
            sa.text('SELECT id, slug, authz FROM mcp_servers WHERE builtin = 1')
        ).all()
        assert rows == [(8, 'gpustack-helper', 'delegated')]
        assert (
            connection.execute(sa.text('SELECT count(*) FROM mcp_servers')).scalar()
            == 2
        )


def test_mcp_tool_tables_are_created_once_and_downgraded():
    _, module = _load_bundle()
    engine = sa.create_engine('sqlite:///:memory:')
    with engine.begin() as connection:
        connection.execute(sa.text('CREATE TABLE principals (id INTEGER PRIMARY KEY)'))
        _run(connection, module, '_upgrade_mcp_server_tables')
        _run(connection, module, '_upgrade_mcp_tool_tables')
        _run(connection, module, '_upgrade_mcp_tool_tables')

        inspector = sa.inspect(connection)
        assert {'mcp_tools', 'mcp_tool_principals'} <= set(inspector.get_table_names())

        tool_columns = {column['name'] for column in inspector.get_columns('mcp_tools')}
        assert {
            'id',
            'mcp_server_id',
            'name',
            'display_name',
            'description',
            'input_schema',
            'annotations',
            'enabled',
            'access_policy',
            'schema_hash',
            'last_seen_at',
        } <= tool_columns
        # Hub visibility lives on the server, not on the tool.
        assert 'published' not in tool_columns

        tool_indexes = {index['name'] for index in inspector.get_indexes('mcp_tools')}
        assert {'ix_mcp_tools_mcp_server_id', 'ix_mcp_tools_enabled'} <= tool_indexes
        assert 'ix_mcp_tools_published' not in tool_indexes

        tool_unique = {
            tuple(sorted(constraint.get('column_names') or []))
            for constraint in inspector.get_unique_constraints('mcp_tools')
        }
        assert ('mcp_server_id', 'name') in tool_unique

        _run(connection, module, '_downgrade_mcp_tool_tables')
        _run(connection, module, '_downgrade_mcp_tool_tables')
        inspector = sa.inspect(connection)
        assert 'mcp_tools' not in inspector.get_table_names()
        assert 'mcp_tool_principals' not in inspector.get_table_names()
