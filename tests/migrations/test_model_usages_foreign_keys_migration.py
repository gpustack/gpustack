"""Verify that model_usages ends up without foreign keys on MySQL dialects."""

from pathlib import Path
from unittest.mock import patch

from alembic.config import Config
from alembic.migration import MigrationContext
from alembic.operations import Operations
from alembic.script import ScriptDirectory
import pytest
import sqlalchemy as sa

from gpustack.migrations.utils import foreign_key_names

REVISION = 'd2f7b81c4e60'
PARENT_REVISION = '4c8a91e2f30b'
CHILD_REVISION = 'f8c4a291bd65'
CATALOG = 'information_schema.KEY_COLUMN_USAGE'


def _scripts():
    config = Config()
    config.set_main_option(
        'script_location',
        str(Path(__file__).resolve().parents[2] / 'gpustack/migrations'),
    )
    return ScriptDirectory.from_config(config)


@pytest.fixture
def connection():
    """A connection whose catalog lists foreign keys that reflection misses.

    An attached SQLite database plays information_schema, so the catalog query
    itself runs. ``model_usages`` declares no foreign key, which is what
    SQLAlchemy's reflection reports on OceanBase.
    """
    engine = sa.create_engine('sqlite://')
    with engine.connect() as conn:
        conn.connection.driver_connection.create_function(
            'DATABASE', 0, lambda: 'gpustack'
        )
        conn.execute(sa.text("ATTACH DATABASE ':memory:' AS information_schema"))
        conn.execute(
            sa.text(
                f'CREATE TABLE {CATALOG} (TABLE_SCHEMA TEXT, TABLE_NAME TEXT, '
                'CONSTRAINT_NAME TEXT, COLUMN_NAME TEXT, REFERENCED_TABLE_NAME TEXT)'
            )
        )
        conn.execute(
            sa.text(f'INSERT INTO {CATALOG} VALUES (:s, :t, :n, :c, :r)'),
            [
                dict(zip('stncr', row))
                for row in (
                    ('gpustack', 'model_usages', 'PRIMARY', 'id', None),
                    ('gpustack', 'model_usages', 'fk_route', 'route_id', 'routes'),
                    ('gpustack', 'model_usages', 'fk_pair', 'a', 'pairs'),
                    ('gpustack', 'model_usages', 'fk_pair', 'b', 'pairs'),
                    ('gpustack', 'models', 'fk_models', 'cluster_id', 'clusters'),
                    ('other', 'model_usages', 'fk_other', 'route_id', 'routes'),
                )
            ],
        )
        conn.execute(sa.text('CREATE TABLE model_usages (id INTEGER PRIMARY KEY)'))
        yield conn


def _upgrade(connection, dialect_name):
    """Run upgrade() and return the constraints it dropped."""
    module = _scripts().get_revision(REVISION).module
    dropped = []

    def drop_constraint(name, table_name, type_):
        assert type_ == 'foreignkey'
        dropped.append((table_name, name))
        connection.execute(
            sa.text(
                f"DELETE FROM {CATALOG} WHERE TABLE_SCHEMA = 'gpustack' "
                'AND TABLE_NAME = :t AND CONSTRAINT_NAME = :n'
            ),
            {'t': table_name, 'n': name},
        )

    with Operations.context(MigrationContext.configure(connection)):
        with (
            patch.object(connection.dialect, 'name', dialect_name),
            patch.object(module.op, 'drop_constraint', drop_constraint),
        ):
            module.upgrade()
    return dropped


def test_revision_sits_between_v23_and_v24_revisions():
    scripts = _scripts()
    assert scripts.get_revision(REVISION).down_revision == PARENT_REVISION
    assert scripts.get_revision(CHILD_REVISION).down_revision == REVISION


def test_upgrade_drops_every_foreign_key_the_catalog_lists_once(connection):
    """Only model_usages in the current schema is touched, and a rerun is a
    no-op."""
    assert sa.inspect(connection).get_foreign_keys('model_usages') == []

    assert _upgrade(connection, 'mysql') == [
        ('model_usages', 'fk_pair'),
        ('model_usages', 'fk_route'),
    ]
    assert _upgrade(connection, 'mysql') == []


def test_upgrade_skips_other_dialects(connection):
    assert _upgrade(connection, 'sqlite') == []


def test_upgrade_skips_missing_table(connection):
    connection.execute(sa.text('DROP TABLE model_usages'))
    assert _upgrade(connection, 'mysql') == []


def test_foreign_key_names_uses_reflection_on_other_dialects():
    engine = sa.create_engine('sqlite://')
    with engine.connect() as conn:
        conn.execute(sa.text('CREATE TABLE parent (id INTEGER PRIMARY KEY)'))
        conn.execute(
            sa.text(
                'CREATE TABLE child (id INTEGER PRIMARY KEY, parent_id INTEGER, '
                'CONSTRAINT fk_child_parent FOREIGN KEY (parent_id) '
                'REFERENCES parent (id))'
            )
        )
        with Operations.context(MigrationContext.configure(conn)):
            assert foreign_key_names('child') == ['fk_child_parent']
            assert foreign_key_names('parent') == []
