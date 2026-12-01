"""v2.4.0 database changes

Bundles the pre-release schema changes for v2.4.0:

1. ``model_usage_details.status_code`` / ``model_usage_details_archive.status_code``:
    the per-request outcome as a two-valued code — ``200`` for a request that
    completed, ``500`` for one that failed or was interrupted. The gateway
    plugin reports it; until a report carries one, ingest derives it from the
    ``completed`` flag, and this revision backfills the rows written before the
    column existed the same way, so old and new rows answer the same question.

    NOT NULL with a ``500`` server default: an unknown outcome must not read as
    a success, since billing gates per-request charges on it. The two tables
    have to stay column-identical — archival is a bulk ``INSERT ... SELECT`` —
    so the column lands on both or the archiver refuses to start.

Revision ID: e85130031cae
Revises: f8c4a291bd65
Create Date: 2026-12-01 10:00:00.000000

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

from gpustack.migrations.utils import column_exists, table_exists

# revision identifiers, used by Alembic.
revision: str = 'e85130031cae'
down_revision: Union[str, None] = 'f8c4a291bd65'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_DETAILS_TABLES = ('model_usage_details', 'model_usage_details_archive')

_STATUS_OK = 200
_STATUS_ERROR = 500


def upgrade() -> None:
    """Every step checks for its own object first.

    The bundle accumulates the pre-release revisions of one release, so a
    development database may already carry a later-folded object. Skipping
    what is present lets such a database be stamped back to the previous
    revision and migrated forward instead of rebuilt.
    """
    _upgrade_usage_details_status_code()


def downgrade() -> None:
    _downgrade_usage_details_status_code()


def _upgrade_usage_details_status_code() -> None:
    for table_name in _DETAILS_TABLES:
        if not table_exists(table_name) or column_exists(table_name, 'status_code'):
            continue
        with op.batch_alter_table(table_name, schema=None) as batch_op:
            batch_op.add_column(
                sa.Column(
                    'status_code',
                    sa.Integer(),
                    nullable=False,
                    # An integer literal, not a string: every supported
                    # database renders ``DEFAULT 500`` for an INT column and
                    # none has to coerce it.
                    server_default=sa.text(str(_STATUS_ERROR)),
                )
            )
        # Backfill from the completion flag. One UPDATE per table expressed
        # through SQLAlchemy so the boolean comparison renders for every
        # supported dialect without branching on ``dialect.name``; ``completed``
        # is NOT NULL, so there is no third branch to cover.
        table = sa.table(
            table_name,
            sa.column('completed', sa.Boolean()),
            sa.column('status_code', sa.Integer()),
        )
        op.execute(
            table.update().values(
                status_code=sa.case(
                    (table.c.completed.is_(True), _STATUS_OK), else_=_STATUS_ERROR
                )
            )
        )


def _downgrade_usage_details_status_code() -> None:
    for table_name in _DETAILS_TABLES:
        if table_exists(table_name) and column_exists(table_name, 'status_code'):
            with op.batch_alter_table(table_name, schema=None) as batch_op:
                batch_op.drop_column('status_code')
