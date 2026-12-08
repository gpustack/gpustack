"""v2.4.0 database changes.

Revision ID: b6e37a509d24
Revises: f8c4a291bd65
Create Date: 2026-11-26 10:00:00.000000
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

from gpustack.migrations.utils import column_exists, table_exists
from gpustack.schemas.common import UTCDateTime

revision: str = 'b6e37a509d24'
down_revision: Union[str, None] = 'f8c4a291bd65'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


TABLE = "pending_resource_settlements"
INDEX = "ix_pending_resource_settlements_meter_resource"


def upgrade() -> None:
    if table_exists('inference_backends') and not column_exists('inference_backends', 'backend_family'):
        op.add_column('inference_backends', sa.Column('backend_family', sa.String(255), nullable=True))
    if table_exists('benchmarks') and not column_exists('benchmarks', 'env'):
        op.add_column('benchmarks', sa.Column('env', sa.JSON(), nullable=True))

    if not table_exists(TABLE):
        op.create_table(
            TABLE,
            sa.Column("close_event_id", sa.Integer(), primary_key=True, autoincrement=False),
            sa.Column("meter_key", sa.String(64), nullable=False),
            sa.Column("resource_id", sa.Integer(), nullable=False),
            sa.Column("ended_at", UTCDateTime(), nullable=False),
            sa.Column("open_event_snapshot", sa.JSON(), nullable=False),
            sa.Column("window_snapshot", sa.JSON(), nullable=True),
        )
    if INDEX not in {index["name"] for index in sa.inspect(op.get_bind()).get_indexes(TABLE)}:
        op.create_index(INDEX, TABLE, ["meter_key", "resource_id"])


def downgrade() -> None:
    if table_exists(TABLE):
        pending = op.get_bind().execute(sa.text(f"SELECT 1 FROM {TABLE}")).first()
        if pending is not None:
            raise RuntimeError("Settle all pending resource usage before downgrading")
        op.drop_table(TABLE)
    if table_exists('benchmarks') and column_exists('benchmarks', 'env'):
        op.drop_column('benchmarks', 'env')
    if table_exists('inference_backends') and column_exists('inference_backends', 'backend_family'):
        op.drop_column('inference_backends', 'backend_family')
