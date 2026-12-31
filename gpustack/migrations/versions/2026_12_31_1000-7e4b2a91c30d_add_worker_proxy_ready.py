"""Add nullable proxy_ready column to workers.

Revision ID: 7e4b2a91c30d
Revises: b6e37a509d24
Create Date: 2026-12-31 10:00:00.000000
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

from gpustack.migrations.utils import column_exists, is_opengauss, table_exists
from gpustack.schemas.stmt import worker_after_drop_view_stmt_postgres

revision: str = "7e4b2a91c30d"
down_revision: Union[str, None] = "b6e37a509d24"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def _drop_gpu_devices_view_on_opengauss() -> None:
    # openGauss re-parses dependent views during ALTER TABLE on workers and
    # rejects stored gpu_devices_view definitions that deparse with LATERAL.
    # Server startup recreates the view in init_db().
    if is_opengauss(op.get_bind()):
        op.execute(sa.text(worker_after_drop_view_stmt_postgres))


def upgrade() -> None:
    if table_exists("workers") and not column_exists("workers", "proxy_ready"):
        _drop_gpu_devices_view_on_opengauss()
        op.add_column("workers", sa.Column("proxy_ready", sa.Boolean(), nullable=True))


def downgrade() -> None:
    if table_exists("workers") and column_exists("workers", "proxy_ready"):
        _drop_gpu_devices_view_on_opengauss()
        op.drop_column("workers", "proxy_ready")
