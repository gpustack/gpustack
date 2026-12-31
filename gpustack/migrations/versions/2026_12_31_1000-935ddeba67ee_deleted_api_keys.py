"""Keep the identity of deleted API keys for usage reports still in flight.

A key deleted right after an inference response used to be gone by the time
the batched usage report reached the flush, so the row lost its
``api_key_id`` / ``api_key_name`` and an Org's usage fell back to the
caller's personal principal. ``api_keys`` keeps its global uniques and none
of its read paths change; a deletion now copies the key's identity into
``deleted_api_keys`` first. The rows are FK-less, so the database-level
cascade that takes ``api_keys`` on a principal or Org deletion cannot reach
them, and they are purged 30 days after the delete.

Revision ID: 935ddeba67ee
Revises: b6e37a509d24
Create Date: 2026-12-31 10:00:00.000000
"""

from typing import Sequence, Union

import sqlmodel
from alembic import op
import sqlalchemy as sa

import gpustack  # noqa: F401  (keeps SQLModel registrations side-effect-loaded)
from gpustack.migrations.utils import index_exists, table_exists

revision: str = '935ddeba67ee'
down_revision: Union[str, None] = 'b6e37a509d24'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_TABLE = 'deleted_api_keys'
_ACCESS_KEY_INDEX = 'ix_deleted_api_keys_access_key'


def upgrade() -> None:
    if not table_exists(_TABLE):
        op.create_table(
            _TABLE,
            # The key's own id; the sequence that produced it is not this
            # table's to continue.
            sa.Column('id', sa.Integer(), nullable=False, autoincrement=False),
            sa.Column('access_key', sqlmodel.sql.sqltypes.AutoString(), nullable=False),
            sa.Column('name', sqlmodel.sql.sqltypes.AutoString(), nullable=False),
            sa.Column('is_custom', sa.Boolean(), nullable=False),
            # Plain integers on purpose: no foreign key, so nothing cascades
            # into a tombstone.
            sa.Column('user_id', sa.Integer(), nullable=False),
            sa.Column('owner_principal_id', sa.Integer(), nullable=True),
            sa.Column(
                'deleted_at', gpustack.schemas.common.UTCDateTime(), nullable=False
            ),
            sa.PrimaryKeyConstraint('id'),
        )
    if not index_exists(_TABLE, _ACCESS_KEY_INDEX):
        op.create_index(_ACCESS_KEY_INDEX, _TABLE, ['access_key'], unique=False)


def downgrade() -> None:
    if not table_exists(_TABLE):
        return
    # The tombstones only serve the reports in flight at the time of the
    # downgrade; beyond that flush window nothing reads them.
    if index_exists(_TABLE, _ACCESS_KEY_INDEX):
        op.drop_index(_ACCESS_KEY_INDEX, table_name=_TABLE)
    op.drop_table(_TABLE)
