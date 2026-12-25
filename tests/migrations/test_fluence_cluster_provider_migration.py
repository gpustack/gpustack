from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic.config import Config
from alembic.migration import MigrationContext
from alembic.operations import Operations
from alembic.script import ScriptDirectory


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


def _provider_tables(connection):
    """The three tables that carry the provider enum, as plain strings."""
    metadata = sa.MetaData()
    clusters = sa.Table(
        'clusters',
        metadata,
        sa.Column('id', sa.Integer, primary_key=True),
        sa.Column('provider', sa.String),
        sa.Column('credential_id', sa.Integer),
    )
    workers = sa.Table(
        'workers',
        metadata,
        sa.Column('id', sa.Integer, primary_key=True),
        sa.Column('provider', sa.String),
    )
    credentials = sa.Table(
        'cloud_credentials',
        metadata,
        sa.Column('id', sa.Integer, primary_key=True),
        sa.Column('provider', sa.String),
    )
    metadata.create_all(connection)
    return clusters, workers, credentials


def test_upgrade_is_a_no_op_where_the_enum_is_a_string(connection, migration):
    """SQLite stores the enum as a string, so there is no type to extend."""
    migration._upgrade_fluence_cluster_provider()
    migration._upgrade_fluence_cluster_provider()


def test_downgrade_moves_fluence_rows_off_the_provider(connection, migration):
    clusters, workers, credentials = _provider_tables(connection)
    connection.execute(
        clusters.insert(),
        [
            {'id': 1, 'provider': 'Fluence', 'credential_id': 10},
            {'id': 2, 'provider': 'Shuihua', 'credential_id': 11},
        ],
    )
    connection.execute(
        workers.insert(),
        [{'id': 1, 'provider': 'Fluence'}, {'id': 2, 'provider': 'DigitalOcean'}],
    )
    connection.execute(
        credentials.insert(),
        [{'id': 10, 'provider': 'Fluence'}, {'id': 11, 'provider': 'Shuihua'}],
    )

    migration._downgrade_fluence_cluster_provider()

    assert connection.execute(
        sa.select(
            clusters.c.id, clusters.c.provider, clusters.c.credential_id
        ).order_by(clusters.c.id)
    ).all() == [(1, 'Docker', None), (2, 'Shuihua', 11)]
    assert connection.execute(
        sa.select(workers.c.provider).order_by(workers.c.id)
    ).scalars().all() == ['Docker', 'DigitalOcean']
    assert connection.execute(sa.select(credentials.c.id)).scalars().all() == [11]


def test_downgrade_tolerates_missing_tables(connection, migration):
    migration._downgrade_fluence_cluster_provider()
