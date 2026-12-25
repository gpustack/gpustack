"""Add MCP server session and protocol columns.

``session_required`` records whether the upstream's ``initialize`` response
carries ``Mcp-Session-Id``. The hub is stateless, so it excludes such a server
from the aggregate catalog and refuses a hub call with an instruction to
connect directly. ``protocol_version`` records the version the upstream
selected, so the UI and the hub can tell a modern from a legacy upstream
without another probe.

Both columns are additive and re-runnable: the upgrade is guarded with
``column_exists``, and the downgrade drops only what is present.

Revision ID: b1f2c3d4e5f6
Revises: abe1410b08e2
Create Date: 2026-12-25 11:00:00.000000
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
import sqlmodel

from gpustack.migrations.utils import column_exists, table_exists

revision: str = 'b1f2c3d4e5f6'
down_revision: Union[str, None] = 'abe1410b08e2'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    if not table_exists('mcp_servers'):
        return
    if not column_exists('mcp_servers', 'session_required'):
        op.add_column(
            'mcp_servers',
            sa.Column(
                'session_required',
                sa.Boolean(),
                nullable=False,
                server_default=sa.false(),
            ),
        )
    if not column_exists('mcp_servers', 'protocol_version'):
        op.add_column(
            'mcp_servers',
            sa.Column(
                'protocol_version',
                sqlmodel.sql.sqltypes.AutoString(length=64),
                nullable=True,
            ),
        )


def downgrade() -> None:
    if not table_exists('mcp_servers'):
        return
    if column_exists('mcp_servers', 'protocol_version'):
        op.drop_column('mcp_servers', 'protocol_version')
    if column_exists('mcp_servers', 'session_required'):
        op.drop_column('mcp_servers', 'session_required')
