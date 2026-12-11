"""v2.4.0 database changes.

Bundles the pre-release schema changes for v2.4.0:

1. ``inference_backends.backend_family``: the engine family a backend
   belongs to, used to match placement constraints against selector families.
   ``benchmarks.env``: the environment a benchmark run carries.

2. ``image_count`` / ``image_pixel_count`` on ``model_usages``,
   ``model_usage_details`` and ``model_usage_details_archive``: image
   generation metered in images and pixels. Non-null with a zero server
   default, so existing rows read as zero.

3. ``model_usage_details.status_code`` / ``model_usage_details_archive.status_code``:
   the per-request outcome as a two-valued code — ``200`` for a request that
   completed, ``500`` for one that failed or was interrupted. The gateway
   plugin reports it; until a report carries one, ingest derives it from the
   ``completed`` flag, and this revision backfills the rows written before the
   column existed the same way, so old and new rows answer the same question.

   Nullable with no server default, and it stays that way: during a rolling
   upgrade a replica on the previous release keeps writing rows without the
   column, and a default would record each of its successful requests as a
   failure for good. A NULL outcome is derived from ``completed`` where the
   rows are read (``routes.usage_details._status_code``), by the rule the
   backfill uses; making the column NOT NULL is left to a revision that ships
   once no older writer can remain. The two tables have to stay
   column-identical — archival is a bulk ``INSERT ... SELECT`` — so the column
   lands on both or the archiver refuses to start.

   The column lands nullable and without a default, then the backfill fills
   only the rows without an outcome: on the databases whose DDL commits on
   its own, an upgrade interrupted between the two steps resumes on the next
   start rather than leaving past successes marked as failures.

4. ``model_usage_details.request_path`` / ``model_usage_details_archive.request_path``:
   the request's URI path (``/v1/chat/completions``). The operation is a
   classification of the path; storing the path lets a new endpoint be
   recorded before the enum knows it, with the operation derived at ingest.
   Nullable with no backfill — earlier rows never recorded it.

   ``request_method`` lands beside it in the same revision and the same
   shape (``String(16)``): the HTTP method the caller used, upper-cased at
   the gateway. The path and the method together name the endpoint.

5. ``model_usage_details.tags`` / ``model_usage_details_archive.tags``:
   caller-supplied attribution (the gateway plugin's ``attributionHeaders``,
   e.g. the user agent) as a JSON object. The keys are whatever the operator
   configured, so they are data rather than columns. Nullable, no backfill.

6. Indexes on both per-request tables for the reads the audit list and a
   user's own requests make: every one is bounded by the required date range,
   and then narrowed to one consumer tenant or to one user.
   ``(consumer_principal_id, date)``; ``(user_id, date)``. The ``date`` index
   itself is v2.2's, built under the same name on both tables, so this
   revision neither creates nor drops it.

Revision ID: b6e37a509d24
Revises: f8c4a291bd65
Create Date: 2026-11-26 10:00:00.000000

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

from gpustack.migrations.utils import column_exists, index_exists, table_exists

revision: str = 'b6e37a509d24'
down_revision: Union[str, None] = 'f8c4a291bd65'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

# Tables that carry per-request or rolled-up model usage quantities.
_USAGE_TABLES = (
    'model_usages',
    'model_usage_details',
    'model_usage_details_archive',
)
_IMAGE_USAGE_COLUMNS = ('image_count', 'image_pixel_count')

# The two per-request tables: the hot one and the one the archiver moves
# rows into. They have to stay column-identical.
_DETAIL_TABLES = ('model_usage_details', 'model_usage_details_archive')

_STATUS_OK = 200
_STATUS_ERROR = 500


def upgrade() -> None:
    """Every step checks for its own objects first.

    The bundle accumulates the pre-release revisions of one release, so a
    development database may already carry a step that was folded in later.
    Skipping what is present lets such a database be stamped back to the
    previous revision and migrated forward instead of rebuilt.
    """
    if table_exists('inference_backends') and not column_exists('inference_backends', 'backend_family'):
        op.add_column('inference_backends', sa.Column('backend_family', sa.String(255), nullable=True))
    if table_exists('benchmarks') and not column_exists('benchmarks', 'env'):
        op.add_column('benchmarks', sa.Column('env', sa.JSON(), nullable=True))

    _upgrade_image_usage_columns()
    _upgrade_usage_details_status_code()
    _upgrade_usage_details_request_path()
    _upgrade_usage_details_request_method()
    _upgrade_usage_details_tags()
    _upgrade_usage_details_indexes()


def downgrade() -> None:
    _downgrade_usage_details_indexes()
    _downgrade_usage_details_tags()
    _downgrade_usage_details_request_method()
    _downgrade_usage_details_request_path()
    _downgrade_usage_details_status_code()
    _downgrade_image_usage_columns()

    if table_exists('benchmarks') and column_exists('benchmarks', 'env'):
        op.drop_column('benchmarks', 'env')
    if table_exists('inference_backends') and column_exists('inference_backends', 'backend_family'):
        op.drop_column('inference_backends', 'backend_family')


def _upgrade_image_usage_columns() -> None:
    for table in _USAGE_TABLES:
        if not table_exists(table):
            continue
        for column in _IMAGE_USAGE_COLUMNS:
            if column_exists(table, column):
                continue
            # ``server_default`` backfills existing rows to 0 on every
            # supported database without a separate UPDATE.
            op.add_column(
                table,
                sa.Column(
                    column, sa.BigInteger(), nullable=False, server_default='0'
                ),
            )


def _downgrade_image_usage_columns() -> None:
    for table in _USAGE_TABLES:
        if not table_exists(table):
            continue
        for column in _IMAGE_USAGE_COLUMNS:
            if column_exists(table, column):
                op.drop_column(table, column)


def _upgrade_usage_details_status_code() -> None:
    # Two steps that each stand on their own. PostgreSQL and openGauss run
    # the whole revision in one transaction, but MySQL and OceanBase commit
    # DDL on its own, so an upgrade interrupted between the two steps leaves
    # a database that the next start resumes from the top. "The column
    # exists" must therefore not be read as "the rows were backfilled".
    #
    # The column then stays nullable and without a server default. During a
    # rolling upgrade a replica still on the previous release keeps writing
    # rows without it; a default would stamp ``500`` on every one of its
    # successful requests, for good — the backfill below only revisits rows
    # that are NULL, and those would not be. A NULL outcome is instead
    # derived from ``completed`` where the rows are read, by the same rule
    # ingest uses for a report without a code (``usage_details._status_code``).
    # Making it NOT NULL is left to a revision that ships once no older
    # writer can remain.
    for table_name in _DETAIL_TABLES:
        if not table_exists(table_name):
            continue
        if not column_exists(table_name, 'status_code'):
            with op.batch_alter_table(table_name, schema=None) as batch_op:
                # Nullable, and without a server default: every existing row
                # gets NULL — "outcome not yet known" — which is exactly what
                # the backfill keys on.
                batch_op.add_column(
                    sa.Column('status_code', sa.Integer(), nullable=True)
                )
        # Only the rows still without an outcome, so a replay after an
        # interruption finishes the backfill instead of skipping it, and one
        # over a fully migrated table writes nothing. The outcome comes from
        # the completion flag: one UPDATE per table expressed through
        # SQLAlchemy so the boolean comparison renders for every supported
        # dialect without branching on ``dialect.name``; ``completed`` is NOT
        # NULL, so there is no third branch to cover.
        table = sa.table(
            table_name,
            sa.column('completed', sa.Boolean()),
            sa.column('status_code', sa.Integer()),
        )
        op.execute(
            table.update()
            .where(table.c.status_code.is_(None))
            .values(
                status_code=sa.case(
                    (table.c.completed.is_(True), _STATUS_OK), else_=_STATUS_ERROR
                )
            )
        )


def _downgrade_usage_details_status_code() -> None:
    for table_name in _DETAIL_TABLES:
        if table_exists(table_name) and column_exists(table_name, 'status_code'):
            with op.batch_alter_table(table_name, schema=None) as batch_op:
                batch_op.drop_column('status_code')


def _upgrade_usage_details_request_path() -> None:
    # Nullable with no backfill: the path was never recorded before this
    # column, so there is nothing to derive it from. Rows written from here
    # on carry it, and the operation is derived from it at ingest.
    for table_name in _DETAIL_TABLES:
        if not table_exists(table_name) or column_exists(table_name, 'request_path'):
            continue
        with op.batch_alter_table(table_name, schema=None) as batch_op:
            batch_op.add_column(
                sa.Column('request_path', sa.String(length=255), nullable=True)
            )


def _downgrade_usage_details_request_path() -> None:
    for table_name in _DETAIL_TABLES:
        if table_exists(table_name) and column_exists(table_name, 'request_path'):
            with op.batch_alter_table(table_name, schema=None) as batch_op:
                batch_op.drop_column('request_path')


def _upgrade_usage_details_request_method() -> None:
    # Nullable with no backfill, for the same reason as ``request_path``.
    for table_name in _DETAIL_TABLES:
        if not table_exists(table_name) or column_exists(table_name, 'request_method'):
            continue
        with op.batch_alter_table(table_name, schema=None) as batch_op:
            batch_op.add_column(
                sa.Column('request_method', sa.String(length=16), nullable=True)
            )


def _downgrade_usage_details_request_method() -> None:
    for table_name in _DETAIL_TABLES:
        if table_exists(table_name) and column_exists(table_name, 'request_method'):
            with op.batch_alter_table(table_name, schema=None) as batch_op:
                batch_op.drop_column('request_method')


def _upgrade_usage_details_tags() -> None:
    # The same JSON type as every other JSON column, on every supported
    # database. The filter options take their DISTINCT over the column cast to
    # text rather than over the JSON value, so nothing here depends on the
    # database having an equality operator for JSON (PostgreSQL's ``json`` has
    # none). No backfill, for the same reason as ``request_path``.
    for table_name in _DETAIL_TABLES:
        if not table_exists(table_name) or column_exists(table_name, 'tags'):
            continue
        with op.batch_alter_table(table_name, schema=None) as batch_op:
            batch_op.add_column(sa.Column('tags', sa.JSON(), nullable=True))


def _downgrade_usage_details_tags() -> None:
    for table_name in _DETAIL_TABLES:
        if table_exists(table_name) and column_exists(table_name, 'tags'):
            with op.batch_alter_table(table_name, schema=None) as batch_op:
                batch_op.drop_column('tags')


# Name suffix → columns. A read is always bounded by the date range and then
# narrowed to one consumer tenant (the audit list for an Org) or to one user
# (their own requests); the platform-wide read has the date column alone.
#
# Only the indexes this revision adds. The ``date`` index is not among them:
# the revision that created the tables (v2.2) already built it on both under
# the same name, so it is skipped on upgrade and must be left alone on
# downgrade — dropping it here would leave that revision's own downgrade to
# drop it a second time and fail.
_DETAIL_INDEXES = (
    ('consumer_date', ['consumer_principal_id', 'date']),
    ('user_date', ['user_id', 'date']),
)


def _upgrade_usage_details_indexes() -> None:
    for table_name in _DETAIL_TABLES:
        if not table_exists(table_name):
            continue
        for suffix, columns in _DETAIL_INDEXES:
            name = f'ix_{table_name}_{suffix}'
            if not index_exists(table_name, name):
                op.create_index(name, table_name, columns)


def _downgrade_usage_details_indexes() -> None:
    for table_name in _DETAIL_TABLES:
        if not table_exists(table_name):
            continue
        for suffix, _ in _DETAIL_INDEXES:
            name = f'ix_{table_name}_{suffix}'
            if index_exists(table_name, name):
                op.drop_index(name, table_name=table_name)
