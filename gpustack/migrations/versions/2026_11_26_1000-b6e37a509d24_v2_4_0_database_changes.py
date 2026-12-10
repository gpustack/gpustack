"""v2.4.0 database changes.

Add the inference backend family and benchmark env, meter image
generation in images and pixels on the model usage tables, add a user's
inference request priority, and the table of per-API-key grants of one.

Revision ID: b6e37a509d24
Revises: f8c4a291bd65
Create Date: 2026-11-26 10:00:00.000000
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

from gpustack.migrations.utils import column_exists, table_exists

revision: str = 'b6e37a509d24'
down_revision: Union[str, None] = 'f8c4a291bd65'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

# Tables that carry per-request or rolled-up model usage quantities.
_USAGE_TABLES = (
    'model_usages',
    'model_usage_details',
    'model_usage_details_archive',
)
_IMAGE_USAGE_COLUMNS = ('image_count', 'image_pixel_count')

# A user's default inference request priority, and the per-key grant that
# overrides it. The grant is its own table: NULL is a value on the user
# column -- "nothing configured" -- and a key with no row inherits it.
_REQUEST_PRIORITY_COLUMN_TABLES = ('principals',)
_REQUEST_PRIORITY_TABLE = 'api_key_request_priorities'


def upgrade() -> None:
    if table_exists('inference_backends') and not column_exists('inference_backends', 'backend_family'):
        op.add_column('inference_backends', sa.Column('backend_family', sa.String(255), nullable=True))
    if table_exists('benchmarks') and not column_exists('benchmarks', 'env'):
        op.add_column('benchmarks', sa.Column('env', sa.JSON(), nullable=True))
    for table in _REQUEST_PRIORITY_COLUMN_TABLES:
        if table_exists(table) and not column_exists(table, 'request_priority'):
            op.add_column(
                table, sa.Column('request_priority', sa.Integer(), nullable=True)
            )
    _upgrade_request_priority_grants()

    _upgrade_image_usage_columns()


def _upgrade_request_priority_grants() -> None:
    if table_exists(_REQUEST_PRIORITY_TABLE):
        return
    op.create_table(
        _REQUEST_PRIORITY_TABLE,
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('api_key_id', sa.Integer(), nullable=False),
        # The Org the key belongs to. A plain integer: the grant lives and
        # dies with the key through the cascade below, so it needs no
        # foreign key of its own.
        sa.Column('owner_principal_id', sa.Integer(), nullable=True),
        sa.Column('priority', sa.Integer(), nullable=False),
        sa.Column('granted_by', sa.Integer(), nullable=True),
        sa.Column('created_at', sa.TIMESTAMP(), nullable=False),
        sa.Column('updated_at', sa.TIMESTAMP(), nullable=False),
        sa.Column('deleted_at', sa.TIMESTAMP(), nullable=True),
        sa.ForeignKeyConstraint(
            ['api_key_id'], ['api_keys.id'], ondelete='CASCADE'
        ),
        sa.ForeignKeyConstraint(
            ['granted_by'], ['principals.id'], ondelete='SET NULL'
        ),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint(
            'api_key_id', name='uix_api_key_request_priority_key'
        ),
    )


def downgrade() -> None:
    _downgrade_image_usage_columns()

    if table_exists(_REQUEST_PRIORITY_TABLE):
        op.drop_table(_REQUEST_PRIORITY_TABLE)
    for table in _REQUEST_PRIORITY_COLUMN_TABLES:
        if table_exists(table) and column_exists(table, 'request_priority'):
            op.drop_column(table, 'request_priority')
    if table_exists('benchmarks') and column_exists('benchmarks', 'env'):
        op.drop_column('benchmarks', 'env')
    if table_exists('inference_backends') and column_exists('inference_backends', 'backend_family'):
        op.drop_column('inference_backends', 'backend_family')


def _upgrade_image_usage_columns() -> None:
    for table in _USAGE_TABLES:
        if not table_exists(table):
            continue
        for column in _IMAGE_USAGE_COLUMNS:
            if column_exists(table, column):
                continue
            # ``server_default`` backfills existing rows to 0 on every
            # supported database without a separate UPDATE.
            op.add_column(
                table,
                sa.Column(
                    column, sa.BigInteger(), nullable=False, server_default='0'
                ),
            )


def _downgrade_image_usage_columns() -> None:
    for table in _USAGE_TABLES:
        if not table_exists(table):
            continue
        for column in _IMAGE_USAGE_COLUMNS:
            if column_exists(table, column):
                op.drop_column(table, column)
