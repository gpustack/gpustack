"""Add MCP tool-call usage columns to the model usage tables.

MCP ``tools/call`` reports share ``model_usages`` and the two per-request
tables with model traffic. ``call_type`` is NOT NULL and defaults to ``model``
so every row written before this revision keeps reading as a model call; the
MCP dimensions are nullable and stay NULL on model rows, which is what leaves
the model metrics and exports unchanged. The two per-request tables take the
same columns in the same order because the archiver's bulk
``INSERT ... SELECT`` requires identical layouts.

Revision ID: abe1410b08e2
Revises: b6e37a509d24
Create Date: 2026-12-25 10:00:00.000000
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
import sqlmodel

from gpustack.migrations.utils import column_exists, table_exists

revision: str = 'abe1410b08e2'
down_revision: Union[str, None] = 'b6e37a509d24'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_DETAIL_TABLES = ('model_usage_details', 'model_usage_details_archive')

_ROLLUP_COLUMNS = (
    (
        'call_type',
        sa.Column(
            'call_type', sa.String(32), nullable=False, server_default='model'
        ),
    ),
    ('mcp_server_id', sa.Column('mcp_server_id', sa.Integer(), nullable=True)),
    (
        'tool_name',
        sa.Column(
            'tool_name',
            sqlmodel.sql.sqltypes.AutoString(length=255),
            nullable=True,
        ),
    ),
)

_DETAIL_COLUMNS = (
    (
        'call_type',
        sa.Column(
            'call_type', sa.String(32), nullable=False, server_default='model'
        ),
    ),
    ('mcp_server_id', sa.Column('mcp_server_id', sa.Integer(), nullable=True)),
    (
        'tool_name',
        sa.Column(
            'tool_name',
            sqlmodel.sql.sqltypes.AutoString(length=255),
            nullable=True,
        ),
    ),
    (
        'mcp_session_id',
        sa.Column(
            'mcp_session_id',
            sqlmodel.sql.sqltypes.AutoString(length=255),
            nullable=True,
        ),
    ),
    ('input_bytes', sa.Column('input_bytes', sa.BigInteger(), nullable=True)),
    ('output_bytes', sa.Column('output_bytes', sa.BigInteger(), nullable=True)),
    ('mcp_error', sa.Column('mcp_error', sa.Boolean(), nullable=True)),
)


def _upgrade_mcp_usage_columns() -> None:
    if table_exists('model_usages'):
        for name, column in _ROLLUP_COLUMNS:
            if not column_exists('model_usages', name):
                op.add_column('model_usages', column)
    for table_name in _DETAIL_TABLES:
        if not table_exists(table_name):
            continue
        for name, column in _DETAIL_COLUMNS:
            if not column_exists(table_name, name):
                op.add_column(table_name, column)


def _downgrade_mcp_usage_columns() -> None:
    for table_name in _DETAIL_TABLES:
        if not table_exists(table_name):
            continue
        for name, _ in reversed(_DETAIL_COLUMNS):
            if column_exists(table_name, name):
                op.drop_column(table_name, name)
    if table_exists('model_usages'):
        for name, _ in reversed(_ROLLUP_COLUMNS):
            if column_exists('model_usages', name):
                op.drop_column('model_usages', name)


def upgrade() -> None:
    _upgrade_mcp_usage_columns()


def downgrade() -> None:
    _downgrade_mcp_usage_columns()
