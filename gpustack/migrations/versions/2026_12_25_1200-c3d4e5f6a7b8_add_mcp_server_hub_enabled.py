"""Move hub visibility from the tool row to the MCP server row.

``mcp_tools.published`` repeated a provider-level decision on every tool: the
hub either aggregates a server or it does not, and an unpublished tool was
already unreachable through the hub while remaining callable on its provider's
own path. ``mcp_servers.hub_enabled`` records that decision once. The column is
NOT NULL with a false default, so existing servers keep their current behavior
(not aggregated) until an operator opts in.

The ``published`` column and its index are dropped. Every step is guarded, so
replaying the revision is a no-op, and the downgrade restores the old column
while removing ``hub_enabled``.

Revision ID: c3d4e5f6a7b8
Revises: b1f2c3d4e5f6
Create Date: 2026-12-25 12:00:00.000000
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

from gpustack.migrations.utils import column_exists, index_exists, table_exists

revision: str = 'c3d4e5f6a7b8'
down_revision: Union[str, None] = 'b1f2c3d4e5f6'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_MCP_SERVERS = 'mcp_servers'
_MCP_TOOLS = 'mcp_tools'
_PUBLISHED_INDEX = 'ix_mcp_tools_published'


def upgrade() -> None:
    if table_exists(_MCP_SERVERS) and not column_exists(_MCP_SERVERS, 'hub_enabled'):
        op.add_column(
            _MCP_SERVERS,
            sa.Column(
                'hub_enabled',
                sa.Boolean(),
                nullable=False,
                server_default=sa.false(),
            ),
        )
    if table_exists(_MCP_TOOLS):
        if index_exists(_MCP_TOOLS, _PUBLISHED_INDEX):
            op.drop_index(_PUBLISHED_INDEX, table_name=_MCP_TOOLS)
        if column_exists(_MCP_TOOLS, 'published'):
            op.drop_column(_MCP_TOOLS, 'published')


def downgrade() -> None:
    if table_exists(_MCP_TOOLS) and not column_exists(_MCP_TOOLS, 'published'):
        op.add_column(
            _MCP_TOOLS,
            sa.Column(
                'published',
                sa.Boolean(),
                nullable=False,
                server_default=sa.false(),
            ),
        )
    if table_exists(_MCP_TOOLS) and not index_exists(
        _MCP_TOOLS, _PUBLISHED_INDEX
    ):
        op.create_index(
            _PUBLISHED_INDEX,
            _MCP_TOOLS,
            ['published'],
            unique=False,
        )
    if table_exists(_MCP_SERVERS) and column_exists(_MCP_SERVERS, 'hub_enabled'):
        op.drop_column(_MCP_SERVERS, 'hub_enabled')
