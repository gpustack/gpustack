"""Add MCP tool-call usage columns, the built-in flag and the tool catalog.

MCP ``tools/call`` reports share ``model_usages`` and the two per-request
tables with model traffic. ``call_type`` is NOT NULL and defaults to ``model``
so every row written before this revision keeps reading as a model call; the
MCP dimensions are nullable and stay NULL on model rows, which is what leaves
the model metrics and exports unchanged. The two per-request tables take the
same columns in the same order because the archiver's bulk
``INSERT ... SELECT`` requires identical layouts.

The same revision carries the rest of the MCP schema that lands with usage:
the ``builtin`` flag on ``mcp_servers`` and the governed ``mcp_tools`` catalog
with its per-principal grants. New tools default to disabled and unpublished;
``access_policy`` is nullable so NULL inherits the provider's policy.

Revision ID: abe1410b08e2
Revises: b6e37a509d24
Create Date: 2026-12-25 10:00:00.000000
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
import sqlmodel

import gpustack
from gpustack.migrations.utils import column_exists, table_exists
import gpustack.utils.sql_enum as sql_enum

revision: str = 'abe1410b08e2'
down_revision: Union[str, None] = 'b6e37a509d24'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_DETAIL_TABLES = ('model_usage_details', 'model_usage_details_archive')

# ``operation`` is an OperationEnum column on all three usage tables. SQLModel
# stores the member NAME, so the MCP label is the upper-case ``MCP_TOOL_CALL``.
# PostgreSQL (and openGauss, which rides the postgresql dialect) share one
# ``operationenum`` type across the tables; MySQL inlines the enum per column.
_OPERATION_ENUM_NAME = 'operationenum'
_MCP_OPERATION = 'MCP_TOOL_CALL'
_OPERATION_TABLES = {
    'model_usages': 'operation',
    'model_usage_details': 'operation',
    'model_usage_details_archive': 'operation',
}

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


def _add_mcp_operation_value() -> None:
    """Teach the ``operation`` enum the MCP tool-call label.

    Without it the rollup's ``SELECT ... WHERE operation = 'MCP_TOOL_CALL'``
    fails on PostgreSQL with ``invalid input value for enum operationenum``.
    The add is guarded so replaying the revision is a no-op.
    """
    conn = op.get_bind()
    if conn.dialect.name == 'postgresql':
        # One shared type across the three tables: add the label once. Guard
        # with a pg_enum lookup rather than ADD VALUE IF NOT EXISTS, which
        # openGauss does not accept.
        present = conn.execute(
            sa.text(
                "SELECT 1 FROM pg_enum e "
                "JOIN pg_type t ON e.enumtypid = t.oid "
                "WHERE t.typname = :type_name AND e.enumlabel = :label"
            ),
            {'type_name': _OPERATION_ENUM_NAME, 'label': _MCP_OPERATION},
        ).first()
        if present is None:
            conn.execute(
                sa.text(
                    f"ALTER TYPE {_OPERATION_ENUM_NAME} "
                    f"ADD VALUE '{_MCP_OPERATION}'"
                )
            )
    elif conn.dialect.name == 'mysql':
        # Idempotent: the helper rewrites a column only when its value set
        # actually changes.
        sql_enum.add_mysql_enum_values(_OPERATION_TABLES, _MCP_OPERATION)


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


def _upgrade_mcp_builtin_flag() -> None:
    # Marks the platform-seeded assistant server (gpustack_helper) as built-in
    # so it cannot be edited or deleted. Existing rows default to false.
    if table_exists('mcp_servers') and not column_exists('mcp_servers', 'builtin'):
        op.add_column(
            'mcp_servers',
            sa.Column(
                'builtin', sa.Boolean(), nullable=False, server_default='false'
            ),
        )


def _downgrade_mcp_builtin_flag() -> None:
    if table_exists('mcp_servers') and column_exists('mcp_servers', 'builtin'):
        op.drop_column('mcp_servers', 'builtin')


_MCP_TOOLS = 'mcp_tools'
_MCP_TOOL_PRINCIPALS = 'mcp_tool_principals'


def _upgrade_mcp_tool_tables() -> None:
    if not table_exists(_MCP_TOOLS):
        op.create_table(
            _MCP_TOOLS,
            sa.Column(
                'created_at', gpustack.schemas.common.UTCDateTime(), nullable=False
            ),
            sa.Column(
                'updated_at', gpustack.schemas.common.UTCDateTime(), nullable=False
            ),
            sa.Column(
                'deleted_at', gpustack.schemas.common.UTCDateTime(), nullable=True
            ),
            sa.Column('mcp_server_id', sa.Integer(), nullable=False),
            sa.Column(
                'name', sqlmodel.sql.sqltypes.AutoString(length=255), nullable=False
            ),
            sa.Column(
                'display_name',
                sqlmodel.sql.sqltypes.AutoString(length=255),
                nullable=True,
            ),
            sa.Column('description', sa.Text(), nullable=True),
            sa.Column('input_schema', sa.JSON(), nullable=True),
            sa.Column('annotations', sa.JSON(), nullable=True),
            sa.Column('enabled', sa.Boolean(), nullable=False),
            sa.Column('published', sa.Boolean(), nullable=False),
            # Nullable varchar like mcp_servers.access_policy: NULL inherits.
            sa.Column(
                'access_policy', sqlmodel.sql.sqltypes.AutoString(), nullable=True
            ),
            sa.Column(
                'schema_hash',
                sqlmodel.sql.sqltypes.AutoString(length=64),
                nullable=True,
            ),
            sa.Column(
                'last_seen_at', gpustack.schemas.common.UTCDateTime(), nullable=True
            ),
            sa.Column('id', sa.Integer(), nullable=False),
            sa.PrimaryKeyConstraint('id'),
            sa.ForeignKeyConstraint(
                ['mcp_server_id'], ['mcp_servers.id'], ondelete='CASCADE'
            ),
            sa.UniqueConstraint(
                'mcp_server_id', 'name', name='uix_mcp_tool_server_name'
            ),
        )
        op.create_index(
            op.f('ix_mcp_tools_mcp_server_id'),
            _MCP_TOOLS,
            ['mcp_server_id'],
            unique=False,
        )
        op.create_index(
            op.f('ix_mcp_tools_enabled'), _MCP_TOOLS, ['enabled'], unique=False
        )
        op.create_index(
            op.f('ix_mcp_tools_published'), _MCP_TOOLS, ['published'], unique=False
        )

    if not table_exists(_MCP_TOOL_PRINCIPALS):
        op.create_table(
            _MCP_TOOL_PRINCIPALS,
            sa.Column(
                'created_at', gpustack.schemas.common.UTCDateTime(), nullable=False
            ),
            sa.Column(
                'updated_at', gpustack.schemas.common.UTCDateTime(), nullable=False
            ),
            sa.Column(
                'deleted_at', gpustack.schemas.common.UTCDateTime(), nullable=True
            ),
            sa.Column('tool_id', sa.Integer(), nullable=False),
            sa.Column('principal_id', sa.Integer(), nullable=False),
            sa.Column('id', sa.Integer(), nullable=False),
            sa.PrimaryKeyConstraint('id'),
            sa.ForeignKeyConstraint(['tool_id'], ['mcp_tools.id'], ondelete='CASCADE'),
            sa.ForeignKeyConstraint(
                ['principal_id'], ['principals.id'], ondelete='CASCADE'
            ),
            sa.UniqueConstraint(
                'tool_id', 'principal_id', name='uix_mcp_tool_principal'
            ),
        )
        op.create_index(
            op.f('ix_mcp_tool_principals_tool_id'),
            _MCP_TOOL_PRINCIPALS,
            ['tool_id'],
            unique=False,
        )


def _downgrade_mcp_tool_tables() -> None:
    # Grants first: their rows reference the tool table.
    if table_exists(_MCP_TOOL_PRINCIPALS):
        op.drop_index(
            op.f('ix_mcp_tool_principals_tool_id'), table_name=_MCP_TOOL_PRINCIPALS
        )
        op.drop_table(_MCP_TOOL_PRINCIPALS)
    if table_exists(_MCP_TOOLS):
        op.drop_index(op.f('ix_mcp_tools_published'), table_name=_MCP_TOOLS)
        op.drop_index(op.f('ix_mcp_tools_enabled'), table_name=_MCP_TOOLS)
        op.drop_index(op.f('ix_mcp_tools_mcp_server_id'), table_name=_MCP_TOOLS)
        op.drop_table(_MCP_TOOLS)


def upgrade() -> None:
    _upgrade_mcp_usage_columns()
    if table_exists('model_usages'):
        _add_mcp_operation_value()
    _upgrade_mcp_builtin_flag()
    _upgrade_mcp_tool_tables()


def downgrade() -> None:
    _downgrade_mcp_tool_tables()
    _downgrade_mcp_builtin_flag()
    _downgrade_mcp_usage_columns()
    # The ``MCP_TOOL_CALL`` enum label is deliberately left in place.
    # ``operationenum`` is a single shared type across the three usage tables
    # on PostgreSQL, so dropping the label would mean recreating the type and
    # rewriting every column that uses it — destructive, and an unused label
    # is harmless. The MCP columns above are what this revision owns.
