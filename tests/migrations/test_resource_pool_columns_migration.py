"""The columns for autoscaling and resource pools, beside the v2.4.0 bundle."""

from pathlib import Path

from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
import pytest
import sqlalchemy as sa

REVISION = 'd2a6f0c93e71'
PARENT_REVISION = '4c8a91e2f30b'
BUNDLE_REVISION = 'b6e37a509d24'
COLUMNS = (
    ('models', 'resource_pool_id'),
    ('models', 'autoscaling_policy'),
    ('models', 'scaling_status'),
    ('model_instances', 'boot_id'),
    ('model_instances', 'sleep_status'),
)


def _config(url=None):
    config = Config()
    config.set_main_option(
        'script_location',
        str(Path(__file__).resolve().parents[2] / 'gpustack/migrations'),
    )
    if url is not None:
        config.set_main_option('sqlalchemy.url', url)
    return config


@pytest.fixture
def database(tmp_path):
    """A database whose last migration was the one before."""
    engine = sa.create_engine(f"sqlite:///{tmp_path / 'stamped.db'}")
    with engine.begin() as connection:
        for table in ('models', 'model_instances'):
            connection.execute(
                sa.text(f'CREATE TABLE {table} (id INTEGER PRIMARY KEY, name TEXT)')
            )
            connection.execute(sa.text(f"INSERT INTO {table} VALUES (1, 'kept')"))
    config = _config(str(engine.url))
    command.stamp(config, PARENT_REVISION)
    yield engine, config
    engine.dispose()


def _present(engine):
    inspector = sa.inspect(engine)
    return [
        column in {found['name'] for found in inspector.get_columns(table)}
        for table, column in COLUMNS
    ]


def _version(engine):
    with engine.connect() as connection:
        return connection.execute(
            sa.text('SELECT version_num FROM alembic_version')
        ).scalar_one()


def test_it_stands_beside_the_bundle_which_knows_none_of_its_columns():
    scripts = ScriptDirectory.from_config(_config())
    assert scripts.get_revision(REVISION).down_revision == PARENT_REVISION
    bundle = Path(scripts.get_revision(BUNDLE_REVISION).path).read_text()
    assert not [column for _, column in COLUMNS if column in bundle]


@pytest.mark.parametrize('reached', [REVISION, BUNDLE_REVISION])
def test_a_database_that_has_one_of_the_two_gets_the_other(database, reached):
    engine, config = database
    command.upgrade(config, reached)
    assert _version(engine) == reached

    command.upgrade(config, 'head')

    assert all(_present(engine))
    columns = {column['name'] for column in sa.inspect(engine).get_columns('models')}
    assert 'pd_revision_state' in columns


def test_the_columns_come_empty_and_go_again(database):
    engine, config = database

    command.upgrade(config, REVISION)

    assert all(_present(engine))
    with engine.connect() as connection:
        for table, column in COLUMNS:
            row = connection.execute(sa.text(f'SELECT name, {column} FROM {table}'))
            assert row.one() == ('kept', None)

    command.downgrade(config, PARENT_REVISION)
    assert not any(_present(engine))
    assert _version(engine) == PARENT_REVISION


def test_an_interrupted_upgrade_and_downgrade_can_run_again(database):
    engine, config = database
    with engine.begin() as connection:
        connection.execute(
            sa.text('ALTER TABLE models ADD COLUMN resource_pool_id VARCHAR(64)')
        )

    command.upgrade(config, REVISION)
    assert all(_present(engine))

    with engine.begin() as connection:
        connection.execute(sa.text('ALTER TABLE model_instances DROP COLUMN boot_id'))
    command.downgrade(config, PARENT_REVISION)
    assert not any(_present(engine))


def test_missing_tables_are_left_alone(tmp_path):
    engine = sa.create_engine(f"sqlite:///{tmp_path / 'empty.db'}")
    config = _config(str(engine.url))
    command.stamp(config, PARENT_REVISION)
    command.upgrade(config, REVISION)
    command.downgrade(config, PARENT_REVISION)
    engine.dispose()
