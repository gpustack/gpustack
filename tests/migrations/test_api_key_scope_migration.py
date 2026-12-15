"""Verify the legacy model-restricted API key scope migration."""

import json
import shutil
from pathlib import Path

from alembic import command
from alembic.config import Config
from alembic.migration import MigrationContext
from alembic.operations import Operations
from alembic.script import ScriptDirectory
import pytest
import sqlalchemy as sa

REVISION = 'e7b3c9a14f20'
PARENT_REVISION = '921586f4a09b'
CHILD_REVISION = 'f8c4a291bd65'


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


def _create_tables(connection):
    connection.execute(
        sa.text(
            'CREATE TABLE principals ('
            'id INTEGER PRIMARY KEY, '
            'kind VARCHAR(16) NOT NULL)'
        )
    )
    connection.execute(
        sa.text(
            'CREATE TABLE api_keys ('
            'id INTEGER PRIMARY KEY, '
            'user_id INTEGER NOT NULL, '
            'is_custom BOOLEAN NOT NULL DEFAULT 0, '
            'scope JSON NOT NULL, '
            'allowed_model_names JSON)'
        )
    )


def test_revision_chain_stays_single_head_for_v23_backport_and_main():
    scripts = ScriptDirectory.from_config(_migration_config())
    assert len(scripts.get_heads()) == 1

    fix_rev = scripts.get_revision(REVISION)
    child_rev = scripts.get_revision(CHILD_REVISION)
    assert fix_rev.down_revision == PARENT_REVISION
    assert child_rev.down_revision == REVISION


@pytest.mark.parametrize(
    'principal_kind,is_custom,initial_scope,allowed_models,expected_scope',
    [
        ('USER', False, ['*'], ['qwen3'], ['inference']),
        ('USER', False, ['*'], ['qwen3', 'llama3'], ['inference']),
        ('USER', False, ['*'], None, ['*']),
        ('USER', False, ['*'], [], ['*']),
        ('USER', True, ['*'], ['qwen3'], ['*']),
        ('SYSTEM', False, ['*'], ['qwen3'], ['*']),
        ('system', False, ['*'], ['qwen3'], ['*']),
        (
            'USER',
            False,
            ['management', 'inference'],
            ['qwen3'],
            ['management', 'inference'],
        ),
        ('USER', False, ['inference'], ['qwen3'], ['inference']),
        ('USER', False, ['management'], ['qwen3'], ['management']),
        ('USER', False, [], ['qwen3'], []),
        ('USER', False, ['*', 'management'], ['qwen3'], ['*', 'management']),
    ],
    ids=[
        'legacy_single_model_narrowed',
        'legacy_multi_model_narrowed',
        'legacy_null_models_kept',
        'legacy_empty_models_kept',
        'custom_key_kept',
        'system_principal_uppercase_kept',
        'system_principal_lowercase_kept',
        'explicit_management_and_inference_kept',
        'inference_only_kept',
        'management_only_kept',
        'empty_scope_kept',
        'explicit_management_with_wildcard_kept',
    ],
)
def test_upgrade_narrows_only_eligible_legacy_wildcard_keys(
    principal_kind, is_custom, initial_scope, allowed_models, expected_scope
):
    module = _load_migration()
    engine = sa.create_engine('sqlite:///:memory:')
    with engine.begin() as connection:
        _create_tables(connection)
        connection.execute(
            sa.text('INSERT INTO principals (id, kind) VALUES (10, :kind)'),
            {'kind': principal_kind},
        )
        connection.execute(
            sa.text(
                'INSERT INTO api_keys (id, user_id, is_custom, scope, allowed_model_names) '
                'VALUES (1, 10, :is_custom, :scope, :models)'
            ),
            {
                'is_custom': is_custom,
                'scope': json.dumps(initial_scope),
                'models': (
                    json.dumps(allowed_models) if allowed_models is not None else None
                ),
            },
        )
        _run_upgrade(connection, module)
        # Re-running upgrade is idempotent.
        _run_upgrade(connection, module)

        row_scope, row_models = connection.execute(
            sa.text('SELECT scope, allowed_model_names FROM api_keys WHERE id = 1')
        ).one()
        assert json.loads(row_scope) == expected_scope
        assert (
            json.loads(row_models) if row_models is not None else None
        ) == allowed_models


def test_upgrade_ignores_json_null_literal_and_missing_schema():
    module = _load_migration()

    empty_engine = sa.create_engine('sqlite:///:memory:')
    with empty_engine.begin() as connection:
        _run_upgrade(connection, module)

    json_null_engine = sa.create_engine('sqlite:///:memory:')
    with json_null_engine.begin() as connection:
        _create_tables(connection)
        connection.execute(
            sa.text("INSERT INTO principals (id, kind) VALUES (10, 'USER')")
        )
        connection.execute(
            sa.text(
                "INSERT INTO api_keys (id, user_id, is_custom, scope, allowed_model_names) "
                "VALUES (1, 10, 0, '[\"*\"]', 'null')"
            )
        )
        _run_upgrade(connection, module)
        row_scope = connection.execute(
            sa.text('SELECT scope FROM api_keys WHERE id = 1')
        ).scalar_one()
        assert json.loads(row_scope) == ['*']


def test_upgrade_handles_more_than_one_chunk():
    module = _load_migration()
    total = module._CHUNK_SIZE + 5
    engine = sa.create_engine('sqlite:///:memory:')
    with engine.begin() as connection:
        _create_tables(connection)
        connection.execute(
            sa.text("INSERT INTO principals (id, kind) VALUES (10, 'USER')")
        )
        connection.execute(
            sa.text(
                'INSERT INTO api_keys (id, user_id, is_custom, scope, allowed_model_names) '
                'VALUES (:id, 10, 0, :scope, :models)'
            ),
            [
                {
                    'id': idx,
                    'scope': json.dumps(['*']),
                    'models': json.dumps(['qwen3']),
                }
                for idx in range(1, total + 1)
            ],
        )
        _run_upgrade(connection, module)
        scopes = [
            json.loads(val)
            for (val,) in connection.execute(
                sa.text('SELECT scope FROM api_keys')
            ).fetchall()
        ]
        assert len(scopes) == total
        assert all(scope == ['inference'] for scope in scopes)


@pytest.mark.parametrize('via_v232', [False, True], ids=['direct', 'via_v2.3.2'])
def test_alembic_upgrade_from_v231_to_main_narrows_legacy_keys(tmp_path, via_v232):
    path = tmp_path / 'api_key_upgrade.db'
    engine = sa.create_engine(f'sqlite:///{path}')
    with engine.begin() as connection:
        _create_tables(connection)
        connection.execute(sa.text('CREATE TABLE workers (id INTEGER PRIMARY KEY)'))
        connection.execute(
            sa.text(
                'CREATE TABLE benchmarks (id INTEGER PRIMARY KEY, name VARCHAR(64))'
            )
        )
        connection.execute(
            sa.text(
                "INSERT INTO principals (id, kind) VALUES "
                "(10, 'USER'), (20, 'SYSTEM')"
            )
        )
        connection.execute(
            sa.text(
                'INSERT INTO api_keys '
                '(id, user_id, is_custom, scope, allowed_model_names) VALUES '
                '(1, 10, 0, \'["*"]\', \'["qwen3"]\'), '
                '(2, 10, 0, \'["*"]\', NULL), '
                '(3, 10, 0, \'["*"]\', \'[]\'), '
                '(4, 10, 0, \'["management", "inference"]\', \'["qwen3"]\'), '
                '(5, 10, 1, \'["*"]\', \'["qwen3"]\'), '
                '(6, 20, 0, \'["*"]\', \'["qwen3"]\')'
            )
        )

    config = _migration_config(str(engine.url))
    command.stamp(config, 'c8d3e6f1a902')

    if via_v232:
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
        rows = {
            row_id: (
                json.loads(scope),
                json.loads(models) if models is not None else None,
            )
            for row_id, scope, models in connection.execute(
                sa.text(
                    'SELECT id, scope, allowed_model_names FROM api_keys ORDER BY id'
                )
            ).fetchall()
        }
        assert rows == {
            1: (['inference'], ['qwen3']),
            2: (['*'], None),
            3: (['*'], []),
            4: (['management', 'inference'], ['qwen3']),
            5: (['*'], ['qwen3']),
            6: (['*'], ['qwen3']),
        }

    # Downgrade across this data revision succeeds as a no-op.
    command.downgrade(config, PARENT_REVISION)
    with engine.connect() as connection:
        assert (
            connection.execute(
                sa.text('SELECT version_num FROM alembic_version')
            ).scalar_one()
            == PARENT_REVISION
        )
