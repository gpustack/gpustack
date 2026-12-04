"""Persist outstanding resource close settlements."""

import sqlalchemy as sa
from alembic import op

from gpustack.migrations.utils import table_exists
from gpustack.schemas.common import UTCDateTime

revision = "a40f9d67b28e"
down_revision = "b6e37a509d24"
branch_labels = None
depends_on = None

TABLE = "pending_resource_settlements"
INDEX = "ix_pending_resource_settlements_meter_resource"


def upgrade() -> None:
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
