"""v2.4.0 database changes.

Add the inference backend family and benchmark env, meter image
generation in images and pixels on the model usage tables, add a user's
inference request priority, and the per-API-key grant of one.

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
# overrides it. Each is a nullable column where NULL means "nothing
# configured", so a key with none inherits its owner's default.
_REQUEST_PRIORITY_COLUMN_TABLES = ('principals', 'api_keys')
# Builds of this release before the grant became a column kept it here.
_FORMER_GRANT_TABLE = 'api_key_request_priorities'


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
    _fold_former_grant_table()
    _upgrade_image_usage_columns()


def _fold_former_grant_table() -> None:
    """Carry grants of an earlier build of this release onto their keys."""
    if not table_exists(_FORMER_GRANT_TABLE):
        return
    # A correlated subquery rather than UPDATE ... JOIN, which the four
    # supported databases spell differently. A revoked grant was a soft
    # deleted row, so only live ones are carried over.
    op.execute(
        'UPDATE api_keys SET request_priority = ('
        'SELECT g.priority FROM api_key_request_priorities g '
        'WHERE g.api_key_id = api_keys.id AND g.deleted_at IS NULL)'
    )
    op.drop_table(_FORMER_GRANT_TABLE)


def downgrade() -> None:
    _downgrade_image_usage_columns()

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
