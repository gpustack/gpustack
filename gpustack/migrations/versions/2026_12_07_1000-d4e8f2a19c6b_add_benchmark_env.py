"""Add env column to benchmarks table.

Revision ID: d4e8f2a19c6b
Revises: b6e37a509d24
Create Date: 2026-12-07 10:00:00.000000
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

from gpustack.migrations.utils import column_exists, table_exists

revision: str = 'd4e8f2a19c6b'
down_revision: Union[str, None] = 'b6e37a509d24'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    if table_exists('benchmarks') and not column_exists('benchmarks', 'env'):
        op.add_column('benchmarks', sa.Column('env', sa.JSON(), nullable=True))


def downgrade() -> None:
    if table_exists('benchmarks') and column_exists('benchmarks', 'env'):
        op.drop_column('benchmarks', 'env')
