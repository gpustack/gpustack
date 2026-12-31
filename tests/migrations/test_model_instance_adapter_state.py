from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic.config import Config
from alembic.migration import MigrationContext
from alembic.operations import Operations
from alembic.script import ScriptDirectory

TABLE = 'model_instances'
LEGACY = 'motor_membership_state'
ADAPTER = 'adapter_state'
UNSET_FIELDS = {
    'pd_revision_id': None,
    'scheduler_validation_result': None,
    'boot_id': None,
    'sleep_status': None,
}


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
        *(sa.Column(name, sa.JSON(none_as_null=True)) for name in columns),
    )
    table.create(connection)
    return table


def _read(connection):
    table = sa.Table(TABLE, sa.MetaData(), autoload_with=connection)
    return [
        dict(row)
        for row in connection.execute(sa.select(table).order_by(table.c.id)).mappings()
    ]


def test_upgrade_preserves_motor_state_and_null_instances(connection, migration):
    table = _create(connection, LEGACY)
    state = {
        'schema_version': 1,
        'next_id': 9,
        'identities': {'engine-fingerprint': 8},
        'confirmed_fingerprint': 'confirmed',
        'conductor_endpoint': '192.0.2.11:10001',
    }
    connection.execute(table.insert().values(id=1, motor_membership_state=state))
    connection.execute(table.insert().values(id=2, motor_membership_state=sa.JSON.NULL))
    connection.execute(table.insert().values(id=3))

    migration.upgrade()
    migration.upgrade()

    assert _read(connection) == [
        {'id': 1, **UNSET_FIELDS, ADAPTER: {'motor_v1': state}},
        {'id': 2, **UNSET_FIELDS, ADAPTER: None},
        {'id': 3, **UNSET_FIELDS, ADAPTER: None},
    ]

    migration.downgrade()
    migration.downgrade()

    assert _read(connection) == [{'id': 1}, {'id': 2}, {'id': 3}]


def test_upgrade_resume_merges_only_missing_motor_namespace(connection, migration):
    table = _create(connection, LEGACY, ADAPTER)
    legacy = {'next_id': 3}
    newer = {'next_id': 5}
    conductor = {'kv_conductor': {'cursor': 4}}
    connection.execute(
        table.insert(),
        [
            {'id': 1, LEGACY: legacy, ADAPTER: conductor},
            {'id': 2, LEGACY: legacy, ADAPTER: {**conductor, 'motor_v1': newer}},
            {'id': 3, LEGACY: None, ADAPTER: conductor},
        ],
    )

    migration.upgrade()

    assert _read(connection) == [
        {'id': 1, **UNSET_FIELDS, ADAPTER: {**conductor, 'motor_v1': legacy}},
        {'id': 2, **UNSET_FIELDS, ADAPTER: {**conductor, 'motor_v1': newer}},
        {'id': 3, **UNSET_FIELDS, ADAPTER: conductor},
    ]
