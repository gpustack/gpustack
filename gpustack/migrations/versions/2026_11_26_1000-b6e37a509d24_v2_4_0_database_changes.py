"""v2.4.0 database changes.

Add the inference backend family, benchmark env, per-GPU worker device
configs, and meter image generation in images and pixels on the model
usage tables.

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


def upgrade() -> None:
    if table_exists('inference_backends') and not column_exists('inference_backends', 'backend_family'):
        op.add_column('inference_backends', sa.Column('backend_family', sa.String(255), nullable=True))
    if table_exists('benchmarks') and not column_exists('benchmarks', 'env'):
        op.add_column('benchmarks', sa.Column('env', sa.JSON(), nullable=True))
    if table_exists('workers') and not column_exists('workers', 'gpu_device_configs'):
        op.add_column(
            'workers', sa.Column('gpu_device_configs', sa.JSON(), nullable=True)
        )

    _upgrade_image_usage_columns()


def downgrade() -> None:
    _downgrade_image_usage_columns()

    if table_exists('workers') and column_exists('workers', 'gpu_device_configs'):
        op.drop_column('workers', 'gpu_device_configs')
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
