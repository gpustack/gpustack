"""Add the columns for autoscaling and for deployments that share GPUs.

``models.autoscaling_policy`` and ``models.scaling_status`` hold the settings of
a deployment that is scaled on its own and what became of them.
``models.resource_pool_id`` names the pool of GPUs that a deployment runs in. A
plugin owns the pools, so it carries no foreign key.
``model_instances.boot_id`` identifies the running process, and
``model_instances.sleep_status`` with the state ``SLEEPING`` tells of an engine
that released its GPUs without being stopped.

All of them are nullable with no backfill: every existing deployment keeps its
replicas and uses the GPUs of its cluster.

This is a revision of its own, beside the v2.4.0 bundle, because databases
already stand at it. Keep it when the release is bundled.

Downgrade discards the columns and turns sleeping instances into failed ones.

Revision ID: d2a6f0c93e71
Revises: 4c8a91e2f30b
Create Date: 2026-12-22 10:00:00.000000
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

from gpustack.migrations.utils import column_exists, table_exists
from gpustack.utils import sql_enum

revision: str = 'd2a6f0c93e71'
down_revision: Union[str, None] = '4c8a91e2f30b'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_JSON = sa.JSON(none_as_null=True)
_COLUMNS = (
    ('models', 'resource_pool_id'),
    ('model_instances', 'boot_id'),
)
_AUTOSCALING_COLUMNS = ('autoscaling_policy', 'scaling_status')
_INSTANCE_STATES = sa.Enum(
    'INITIALIZING',
    'PENDING',
    'STARTING',
    'RUNNING',
    'SCHEDULED',
    'ERROR',
    'DOWNLOADING',
    'ANALYZING',
    'UNREACHABLE',
    'SLEEPING',
    name='modelinstancestateenum',
)


def _upgrade_autoscaling_columns() -> None:
    for name in _AUTOSCALING_COLUMNS:
        if table_exists('models') and not column_exists('models', name):
            op.add_column('models', sa.Column(name, _JSON, nullable=True))


def _downgrade_autoscaling_columns() -> None:
    for name in reversed(_AUTOSCALING_COLUMNS):
        if table_exists('models') and column_exists('models', name):
            op.drop_column('models', name)


def _postgres_instance_states(conn) -> set:
    """The labels of the enum that the unqualified name stands for.

    Several schemas of one database may each have a type of that name.
    """
    # Read from the catalog: enum_range() counts as a use of every value, which
    # PostgreSQL refuses for one added earlier in the same transaction.
    rows = conn.execute(
        sa.text(
            'SELECT e.enumlabel FROM pg_enum e '
            'JOIN pg_type t ON t.oid = e.enumtypid '
            "WHERE t.typname = 'modelinstancestateenum' "
            'AND pg_type_is_visible(t.oid)'
        )
    )
    return {row[0] for row in rows}


def _upgrade_instance_sleep() -> None:
    if not table_exists('model_instances'):
        return
    conn = op.get_bind()
    is_known = (
        conn.dialect.name == 'postgresql'
        and 'SLEEPING' in _postgres_instance_states(conn)
    )
    if not is_known and column_exists('model_instances', 'state'):
        sql_enum.add_enum_values(
            {'model_instances': 'state'}, _INSTANCE_STATES, 'SLEEPING'
        )
    if not column_exists('model_instances', 'sleep_status'):
        op.add_column(
            'model_instances', sa.Column('sleep_status', sa.JSON(), nullable=True)
        )


def _downgrade_instance_sleep() -> None:
    if not table_exists('model_instances'):
        return
    if column_exists('model_instances', 'sleep_status'):
        op.drop_column('model_instances', 'sleep_status')
    conn = op.get_bind()
    if (
        conn.dialect.name == 'postgresql'
        and 'SLEEPING' not in _postgres_instance_states(conn)
    ):
        # PostgreSQL refuses to compare the column with a label it does not know.
        return
    if column_exists('model_instances', 'state'):
        sql_enum.remove_enum_values(
            {'model_instances': ('state', 'ERROR')}, _INSTANCE_STATES, 'SLEEPING'
        )


def upgrade() -> None:
    _upgrade_autoscaling_columns()
    _upgrade_instance_sleep()
    for table, column in _COLUMNS:
        if table_exists(table) and not column_exists(table, column):
            op.add_column(table, sa.Column(column, sa.String(64), nullable=True))


def downgrade() -> None:
    for table, column in reversed(_COLUMNS):
        if table_exists(table) and column_exists(table, column):
            op.drop_column(table, column)
    _downgrade_instance_sleep()
    _downgrade_autoscaling_columns()
