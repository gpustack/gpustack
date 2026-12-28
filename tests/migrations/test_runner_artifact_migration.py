from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic.config import Config
from alembic.migration import MigrationContext
from alembic.operations import Operations
from alembic.script import ScriptDirectory

TABLE = 'runner_override_entries'


@pytest.fixture
def migration():
    config = Config()
    config.set_main_option(
        'script_location',
        str(Path(__file__).resolve().parents[2] / 'gpustack/migrations'),
    )
    return ScriptDirectory.from_config(config).get_revision('b6e37a509d24').module


@pytest.fixture
def connection():
    engine = sa.create_engine('sqlite://')
    with engine.begin() as conn, Operations.context(MigrationContext.configure(conn)):
        yield conn
    engine.dispose()


def _create(connection, *columns):
    table = sa.Table(
        TABLE,
        sa.MetaData(),
        sa.Column('id', sa.Integer, primary_key=True),
        sa.Column('dependencies', sa.JSON(none_as_null=True)),
        *columns,
    )
    table.create(connection)
    return table


def _read(connection):
    table = sa.Table(TABLE, sa.MetaData(), autoload_with=connection)
    return connection.execute(sa.select(table).order_by(table.c.id)).mappings().all()


def test_upgrade_preserves_dependencies_and_artifact_data(connection, migration):
    table = _create(
        connection,
        sa.Column('image_manifest_digest', sa.String(71)),
        sa.Column('image_index_digest', sa.String(71)),
        sa.Column('dependency_probe', sa.JSON(none_as_null=True)),
        sa.Column('bundles', sa.JSON(none_as_null=True)),
    )
    manifest = 'sha256:' + '1' * 64
    index = 'sha256:' + '2' * 64
    dependencies = {
        'lmcache': '0.4.4',
        'vllm-router': '0.1.17',
        'sglang-router': '0.3.2',
    }
    probe = {'checked': ['nixl', 'lmcache'], 'image_manifest_digest': manifest}
    python_launcher = {
        'name': 'vllm-router',
        'version': '0.1.17',
        'entrypoint': '/opt/venv/bin/vllm-router',
        'args': [],
        'launch_mode': 'python_launcher',
        'cli_flags': ['--prefill'],
    }
    python_module = {
        'name': 'sglang-router',
        'version': '0.3.2',
        'entrypoint': '/opt/venv/bin/python',
        'args': ['-m', 'sglang_router.launch_router'],
        'launch_mode': 'python_module',
    }
    independent = {**python_launcher, 'version': '0.1.16'}
    native = {
        **python_launcher,
        'entrypoint': '/usr/local/bin/vllm-router',
        'launch_mode': 'native_binary',
        'cli_flags': ['--epd-config'],
    }
    bundles = [python_launcher, python_module, independent, native]
    connection.execute(
        table.insert().values(
            id=1,
            dependencies=dependencies,
            image_manifest_digest=manifest,
            image_index_digest=index,
            dependency_probe=probe,
            bundles=bundles,
        )
    )
    connection.execute(
        table.insert().values(id=2, dependency_probe=sa.JSON.NULL, bundles=[])
    )
    connection.execute(table.insert().values(id=3))

    migration.upgrade()
    migration.upgrade()

    rows = _read(connection)
    assert set(rows[0]) == {'id', 'dependencies', 'artifact'}
    assert rows[0]['dependencies'] == dependencies
    assert rows[0]['artifact'] == {
        'manifest_digest': manifest,
        'index_digest': index,
        'dependency_probe': probe,
        'router_entrypoints': [
            *(
                {
                    **{key: value for key, value in entry.items() if key != 'version'},
                    'dependency': entry['name'],
                }
                for entry in (python_launcher, python_module)
            ),
            independent,
            native,
        ],
    }
    assert rows[1]['artifact'] == {'router_entrypoints': []}
    assert rows[2]['artifact'] is None

    migration.downgrade()
    migration.downgrade()

    assert _read(connection) == [
        {'id': 1, 'dependencies': dependencies},
        {'id': 2, 'dependencies': None},
        {'id': 3, 'dependencies': None},
    ]


def test_upgrade_can_resume_with_some_legacy_columns_gone(connection, migration):
    table = _create(
        connection,
        sa.Column('artifact', sa.JSON(none_as_null=True)),
        sa.Column('image_manifest_digest', sa.String(71)),
        sa.Column('bundles', sa.JSON(none_as_null=True)),
    )
    artifact = {'manifest_digest': 'sha256:' + '3' * 64, 'router_entrypoints': []}
    stale = 'sha256:' + '4' * 64
    connection.execute(
        table.insert().values(id=1, artifact=artifact, image_manifest_digest=stale)
    )
    connection.execute(table.insert().values(id=2, bundles=[]))

    migration.upgrade()

    first, second = _read(connection)
    assert set(first) == {'id', 'dependencies', 'artifact'}
    assert first['artifact'] == artifact
    assert second['artifact'] == {'router_entrypoints': []}


def test_upgrade_relaxes_router_override_variant_for_opengauss(connection, migration):
    migration.upgrade()
    migration.upgrade()

    inspector = sa.inspect(connection)
    router_cols = {
        col['name']: col for col in inspector.get_columns('router_override_entries')
    }
    assert router_cols['variant']['nullable'] is True

    # Pre-existing table with NOT NULL variant (e.g. earlier v2.4 dev DB) is also relaxed.
    connection.execute(sa.text('DROP TABLE router_override_entries'))
    connection.execute(
        sa.text(
            'CREATE TABLE router_override_entries ('
            'id INTEGER PRIMARY KEY, '
            'service VARCHAR NOT NULL, '
            'service_version VARCHAR NOT NULL, '
            'variant VARCHAR NOT NULL, '
            'platform VARCHAR NOT NULL, '
            'docker_image TEXT NOT NULL, '
            'deprecated BOOLEAN NOT NULL)'
        )
    )

    migration.upgrade()
    inspector = sa.inspect(connection)
    router_cols = {
        col['name']: col for col in inspector.get_columns('router_override_entries')
    }
    assert router_cols['variant']['nullable'] is True
