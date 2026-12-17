"""Verify the standalone runner_override_entries nullable-string migration."""

import shutil
from pathlib import Path
from unittest.mock import patch

from alembic import command
from alembic.config import Config
from alembic.migration import MigrationContext
from alembic.operations import Operations
from alembic.script import ScriptDirectory
import pytest
import sqlalchemy as sa

REVISION = '4c8a91e2f30b'
PARENT_REVISION = 'e7b3c9a14f20'
CHILD_REVISION = 'f8c4a291bd65'
TABLE = 'runner_override_entries'
COLUMNS = ('backend_version', 'original_backend_version', 'backend_variant')


def _migration_config(url=None):
    config = Config()
    config.set_main_option(
        'script_location',
        str(Path(__file__).resolve().parents[2] / 'gpustack/migrations'),
    )
    if url is not None:
        config.set_main_option('sqlalchemy.url', url)
    return config


def _load_migration():
    scripts = ScriptDirectory.from_config(_migration_config())
    return scripts.get_revision(REVISION).module


def _run_upgrade(connection, module):
    context = MigrationContext.configure(connection)
    with Operations.context(context):
        module.upgrade()


def _run_downgrade(connection, module):
    context = MigrationContext.configure(connection)
    with Operations.context(context):
        module.downgrade()


def _create_runner_override_table(connection):
    connection.execute(
        sa.text(
            f'CREATE TABLE {TABLE} ('
            'id INTEGER PRIMARY KEY, '
            'backend VARCHAR NOT NULL, '
            'backend_version VARCHAR NOT NULL, '
            'original_backend_version VARCHAR NOT NULL, '
            'backend_variant VARCHAR NOT NULL, '
            'service VARCHAR NOT NULL, '
            'service_version VARCHAR NOT NULL, '
            'platform VARCHAR NOT NULL, '
            'docker_image TEXT NOT NULL)'
        )
    )


def test_revision_chain_stays_single_head_for_v23_backport_and_main():
    scripts = ScriptDirectory.from_config(_migration_config())
    assert len(scripts.get_heads()) == 1

    rev = scripts.get_revision(REVISION)
    child_rev = scripts.get_revision(CHILD_REVISION)
    assert rev.down_revision == PARENT_REVISION
    assert child_rev.down_revision == REVISION


def test_upgrade_and_downgrade_are_idempotent_and_backfill_nulls():
    module = _load_migration()
    engine = sa.create_engine('sqlite:///:memory:')
    with engine.begin() as connection:
        _create_runner_override_table(connection)

        _run_upgrade(connection, module)
        _run_upgrade(connection, module)

        cols = {col['name']: col for col in sa.inspect(connection).get_columns(TABLE)}
        for col_name in COLUMNS:
            assert cols[col_name]['nullable'] is True

        # Simulate openGauss A-compat storing empty strings as NULL.
        connection.execute(
            sa.text(
                f'INSERT INTO {TABLE} '
                '(id, backend, backend_version, original_backend_version, '
                'backend_variant, service, service_version, platform, docker_image) '
                'VALUES (1, \'corex\', NULL, NULL, NULL, \'vllm\', \'0.8.3\', '
                '\'linux/amd64\', \'gpustack/runner:corex4.2-vllm0.8.3\')'
            )
        )

        _run_downgrade(connection, module)
        _run_downgrade(connection, module)

        cols = {col['name']: col for col in sa.inspect(connection).get_columns(TABLE)}
        for col_name in COLUMNS:
            assert cols[col_name]['nullable'] is False

        row = connection.execute(
            sa.text(
                f'SELECT backend_version, original_backend_version, backend_variant '
                f'FROM {TABLE} WHERE id = 1'
            )
        ).one()
        assert row == ('', '', '')


def test_upgrade_and_downgrade_noop_when_table_missing():
    module = _load_migration()
    engine = sa.create_engine('sqlite:///:memory:')
    with engine.begin() as connection:
        _run_upgrade(connection, module)
        _run_downgrade(connection, module)


def test_downgrade_noop_on_opengauss():
    module = _load_migration()
    engine = sa.create_engine('sqlite:///:memory:')
    with engine.begin() as connection:
        _create_runner_override_table(connection)
        _run_upgrade(connection, module)

        with patch.object(module, 'is_opengauss', return_value=True):
            _run_downgrade(connection, module)

        cols = {col['name']: col for col in sa.inspect(connection).get_columns(TABLE)}
        for col_name in COLUMNS:
            assert cols[col_name]['nullable'] is True


@pytest.mark.parametrize('via_v23', [False, True], ids=['direct', 'via_v2.3'])
def test_alembic_upgrade_from_v23_to_main_relaxes_runner_overrides(tmp_path, via_v23):
    path = tmp_path / 'runner_override_upgrade.db'
    engine = sa.create_engine(f'sqlite:///{path}')
    with engine.begin() as connection:
        _create_runner_override_table(connection)
        connection.execute(
            sa.text(
                'CREATE TABLE benchmarks (id INTEGER PRIMARY KEY, name VARCHAR(64))'
            )
        )

    config = _migration_config(str(engine.url))
    command.stamp(config, PARENT_REVISION)

    if via_v23:
        versions = tmp_path / 'v2.3-dev'
        versions.mkdir()
        scripts = ScriptDirectory.from_config(config)
        for step in scripts.walk_revisions(head=REVISION):
            shutil.copyfile(step.path, versions / Path(step.path).name)
        backport = _migration_config(str(engine.url))
        backport.set_main_option('path_separator', 'os')
        backport.set_main_option('version_locations', str(versions))
        command.upgrade(backport, 'head')
        with engine.connect() as connection:
            assert (
                connection.execute(
                    sa.text('SELECT version_num FROM alembic_version')
                ).scalar_one()
                == REVISION
            )

    command.upgrade(config, CHILD_REVISION)
    with engine.connect() as connection:
        cols = {col['name']: col for col in sa.inspect(connection).get_columns(TABLE)}
        for col_name in COLUMNS:
            assert cols[col_name]['nullable'] is True
