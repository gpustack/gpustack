"""Bring the columns for autoscaling and the v2.4.0 bundle together.

Both follow the same revision, so that a database that has only one of them
gets the other. They change different columns, and this revision changes
nothing itself.

Revision ID: e4b7a1d90c52
Revises: b6e37a509d24, d2a6f0c93e71
Create Date: 2026-12-25 10:00:00.000000
"""

from typing import Sequence, Union

revision: str = 'e4b7a1d90c52'
down_revision: Union[str, Sequence[str], None] = ('b6e37a509d24', 'd2a6f0c93e71')
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    pass


def downgrade() -> None:
    # A merge has nothing to take back.
    pass
