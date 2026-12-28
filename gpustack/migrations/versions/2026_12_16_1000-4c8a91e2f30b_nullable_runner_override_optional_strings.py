"""Relax optional string columns on runner_override_entries for openGauss.

openGauss with default ``sql_compatibility = A`` converts empty strings
(``""``) into ``NULL`` on write. Reconciling runner override entries that
leave ``backend_version``, ``original_backend_version``, or
``backend_variant`` empty therefore violated ``NOT NULL`` constraints on
openGauss.

This standalone revision relaxes those three columns to nullable so empty
strings can persist on openGauss while ``NullToEmptyString`` maps ``NULL``
back to ``""`` on read. It ships in v2.3.x; later release bundles must retain
this revision and its parent to keep a single linear Alembic upgrade path
from v2.3.x databases to v2.4.0+.

Revision ID: 4c8a91e2f30b
Revises: e7b3c9a14f20
Create Date: 2026-12-16 10:00:00.000000
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
import sqlmodel

from gpustack.migrations.utils import is_opengauss, table_exists

revision: str = '4c8a91e2f30b'
down_revision: Union[str, None] = 'e7b3c9a14f20'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_TABLE = 'runner_override_entries'
_NULLABLE_STRING_COLUMNS = (
    'backend_version',
    'original_backend_version',
    'backend_variant',
)


def upgrade() -> None:
    if not table_exists(_TABLE):
        return

    inspector = sa.inspect(op.get_bind())
    col_meta = {col['name']: col for col in inspector.get_columns(_TABLE)}
    to_relax = [
        col
        for col in _NULLABLE_STRING_COLUMNS
        if col in col_meta and not col_meta[col].get('nullable', True)
    ]
    if not to_relax:
        return

    with op.batch_alter_table(_TABLE, schema=None) as batch_op:
        for col in to_relax:
            batch_op.alter_column(
                col,
                existing_type=sqlmodel.sql.sqltypes.AutoString(),
                nullable=True,
            )


def downgrade() -> None:
    if not table_exists(_TABLE):
        return

    conn = op.get_bind()
    if is_opengauss(conn):
        # openGauss in default A-compatibility stores '' as NULL, so NULL rows
        # cannot be backfilled to '' to satisfy a NOT NULL constraint.
        return

    inspector = sa.inspect(conn)
    col_meta = {col['name']: col for col in inspector.get_columns(_TABLE)}
    to_tighten = [
        col
        for col in _NULLABLE_STRING_COLUMNS
        if col in col_meta and col_meta[col].get('nullable', False)
    ]
    if not to_tighten:
        return

    override_table = sa.table(
        _TABLE,
        *(sa.column(col, sqlmodel.sql.sqltypes.AutoString()) for col in to_tighten),
    )
    for col in to_tighten:
        op.execute(
            override_table.update()
            .where(override_table.c[col].is_(None))
            .values({col: ''})
        )

    with op.batch_alter_table(_TABLE, schema=None) as batch_op:
        for col in to_tighten:
            batch_op.alter_column(
                col,
                existing_type=sqlmodel.sql.sqltypes.AutoString(),
                nullable=False,
            )
