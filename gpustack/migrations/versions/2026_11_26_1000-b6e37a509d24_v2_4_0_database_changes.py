"""v2.4.0 database changes.

Bundles the pre-release schema changes for v2.4.0:

1. ``inference_backends.backend_family``: the engine family a backend
   belongs to, used to match placement constraints against selector families.
   ``benchmarks.env``: the environment a benchmark run carries.
   ``workers.gpu_device_configs``: per-GPU control-plane labels and
   maintenance settings keyed by GPU UUID with slot fallback.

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

7. ``request_priority`` on ``principals`` and ``api_keys``: a user's default
   inference request priority, and the per-key grant that overrides it. Each
   is nullable, where NULL means "nothing configured", so a key with none
   inherits its owner's default. A build of this release that kept the grant
   in its own table has it folded onto the key. Superseded within the
   release by step 7b, and added here no longer: a database without them
   has nothing to convert. Where a build of this release left them, the
   startup sync turns each number into the class of that value once the
   classes are seeded -- which a migration cannot wait for -- and then
   drops the column, so that a class an administrator clears afterwards is
   not handed back on the next start. A downgrade writes each grant back
   as its number, onto that column where it is still there and onto one
   added for it where the startup sync dropped it.

7b. ``request_priority_class_id`` on ``principals`` and ``api_keys``, and
   ``request_priority_policy`` on ``principals``: the priority as a class
   (step 9), which is what a user is granted and what a key may name within
   the user's policy (``FIXED`` / ``DECREASE_ONLY`` / ``CEILING``; a plain
   string column, for the four databases' sake).

8. ``models.request_priority_mode``: whether the gateway takes charge of a
   request's priority on the deployment, and in which direction the engine
   reads one. NOT NULL and defaulting to ``OFF``: a deployment that predates
   it has the gateway leave the priority alone, as it did before.

9. ``request_priority_classes``: what a grant of a priority names and what a
   recorded request's value is shown as. ``name`` and ``value`` are each
   unique; ``builtin`` marks the fixed rows, which the server seeds at
   startup.

9. ``model_route_targets.groups``: the names of the route-level LB groups
   a target belongs to (JSON array of strings; NULL and [] both mean "in
   no group"). The group definitions themselves ride
   ``ModelRoute.meta["lb"]`` and need no column. Same storage shape as
   ``fallback_status_codes``.

9. Nullable ``variant`` column on ``router_override_entries``: openGauss with
   default ``sql_compatibility = A`` stores empty strings as ``NULL``, causing
   reconcile inserts to violate ``NOT NULL`` constraints. Relaxing ``variant``
   to nullable lets empty strings persist on openGauss while
   ``NullToEmptyString`` maps ``NULL`` back to ``""`` on read.

10. Deployment recipes: the companion document on each catalog source,
    a payload hash on catalog entries, and custom recipes scoped by owner
    and model with optimistic concurrency control.

11. ``model_routes.owner_principal_id`` of LoRA child routes: the route a
    deployment creates for each of its adapters belongs to the deployment's
    Org, as the deployment's own route does, so the Org manages it and
    addresses it as ``<org>/<deployment>:<adapter>``. Rows that sit in
    another principal (the platform Org, which a route written without an
    owner falls back to) are moved to the deployment's Org. Data only and
    not reversed by the downgrade: the previous release serves a LoRA route
    in either Org, and moving one back would put it outside the Org of the
    deployment it targets again.
12. Nullable scheduler validation preference on models and the placement
    decision on instances. Role preferences live in the roles JSON.

13. ``revoked_sessions``: server-side denylist of session identifiers recorded
    on logout until their expiration time.

14. ``metrics_configs``: shared custom metrics mapping configuration stored as
    a singleton row so every Server instance reads and writes the same values.

15. MCP server management: ``mcp_servers`` (registration with a spec ``state``
    of disabled / enabled / direct and a projected ``status``), its
    ``mcp_server_principals`` grants, the governed ``mcp_tools`` catalog and
    ``mcp_tool_principals`` grants. MCP ``tools/call`` usage shares the model
    usage tables: ``call_type`` (NOT NULL, default ``model``) plus nullable MCP
    dimensions on ``model_usages`` and both per-request tables, and the
    ``MCP_TOOL_CALL`` label on the ``operation`` enum. These land in their final
    shape directly; the intra-release revisions that first added an ``enabled``
    switch, a ``published`` tool flag, ``display_name`` and ``upstream_path``
    and then dropped them are folded in here, so a fresh install never carries
    the transient columns.

    ``mcp_servers.authz`` (NOT NULL, default ``governed``) records whether the
    gateway governs a server or the server authorizes its callers itself
    (``delegated``); only the built-in assistant is delegated, and this
    revision also moves that row to its public slug and marks it.

Revision ID: b6e37a509d24
Revises: f8c4a291bd65
Create Date: 2026-11-26 10:00:00.000000

"""

from typing import Sequence, Union
import logging

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import mysql, postgresql
import sqlmodel

import gpustack
from gpustack.migrations.utils import (
    column_exists,
    index_exists,
    is_opengauss,
    table_exists,
)
import gpustack.utils.sql_enum as sql_enum
from gpustack.schemas.stmt import worker_after_drop_view_stmt_postgres

revision: str = 'b6e37a509d24'
down_revision: Union[str, None] = 'f8c4a291bd65'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

logger = logging.getLogger(__name__)

CATALOG_SOURCES = 'catalog_sources'
# Each catalog source keeps its recipe document beside the catalog document,
# so either is fetched only when it moves. The recipes materialize into
# catalog_model_entries as a further kind.
RECIPE_DOCUMENT_COLUMNS = ('recipe_content', 'recipe_content_hash', 'recipe_remote_hash')
CATALOG_MODEL_ENTRIES = 'catalog_model_entries'
# A digest of each entry's payload, written with it, by which the recipe index
# tells a changed row apart. A row written before it has none until it next
# changes.
PAYLOAD_HASH = 'payload_hash'

# The recipes managed in the UI, one model per row, an Org's own or the
# platform's (no owner); the platform's materialize into catalog_model_entries
# beside the catalog sources' recipes.
CUSTOM_RECIPES = 'custom_recipes'
METRICS_CONFIGS = 'metrics_configs'

# Tables that carry per-request or rolled-up model usage quantities.
_USAGE_TABLES = (
    'model_usages',
    'model_usage_details',
    'model_usage_details_archive',
)
_IMAGE_USAGE_COLUMNS = ('image_count', 'image_pixel_count')

# A user's default inference request priority, and the per-key grant that
# overrides it. Each is a nullable column where NULL means "nothing
# configured", so a key with none inherits its owner's default.
_REQUEST_PRIORITY_COLUMN_TABLES = ('principals', 'api_keys')
# Builds of this release before the grant became a column kept it here.
_FORMER_GRANT_TABLE = 'api_key_request_priorities'
# The priority as a class: on both tables, next to the number it replaces.
_REQUEST_PRIORITY_CLASS_COLUMN_TABLES = ('principals', 'api_keys')
_REQUEST_PRIORITY_POLICY_DEFAULT = 'DECREASE_ONLY'

# The values of ``models.request_priority_mode``: a type of its own on
# PostgreSQL and openGauss, inlined into the column on MySQL and OceanBase.
_REQUEST_PRIORITY_MODE_VALUES = ('OFF', 'AUTO', 'INCREASE', 'DECREASE')

# The two per-request tables: the hot one and the one the archiver moves
# rows into. They have to stay column-identical.
_DETAIL_TABLES = ('model_usage_details', 'model_usage_details_archive')

_STATUS_OK = 200
_STATUS_ERROR = 500

_JSON = sa.JSON(none_as_null=True)
_VERSIONED_DEPLOYMENT_COLUMNS = (
    ('model_revisions', 'plan', _JSON),
    ('models', 'pd_revision_state', _JSON),
    ('models', 'scheduler_validation', sa.String(6)),
    ('models', 'volume_mounts', _JSON),
    ('model_instances', 'scheduler_validation_result', _JSON),
    ('model_instances', 'pd_revision_id', sa.Integer()),
    ('model_instances', 'adapter_state', _JSON),
    ('runner_override_entries', 'artifact', _JSON),
    ('benchmarks', 'dataset_image', _JSON),
)

# Column → key in ``runner_override_entries.artifact``. Only the ones present
# are carried over; a database that never ran an interim build has none.
_RUNNER_LEGACY_COLUMNS = (
    ('image_manifest_digest', 'manifest_digest', sa.String(71)),
    ('image_index_digest', 'index_digest', sa.String(71)),
    ('dependency_probe', 'dependency_probe', _JSON),
    ('bundles', 'router_entrypoints', _JSON),
)
_ROUTER_NULLABLE_STRING_COLUMNS = ('variant',)

# Rows are carried over in batches, so a large table does not have to be
# read into memory at once.
_BATCH_SIZE = 500


def _backfill_model_usage_cluster_id() -> None:
    if not (
        table_exists('model_usages')
        and column_exists('model_usages', 'cluster_id')
        and column_exists('model_usages', 'model_id')
        and column_exists('model_usages', 'request_count')
    ):
        return
    detail_tables = [
        name
        for name in ('model_usage_details', 'model_usage_details_archive')
        if (
            table_exists(name)
            and column_exists(name, 'cluster_id')
            and column_exists(name, 'model_id')
            and column_exists(name, 'request_count')
        )
    ]
    if not detail_tables:
        return
    conn = op.get_bind()
    if conn is None or not hasattr(conn, 'execute'):
        return

    unassigned_rows = conn.execute(
        sa.text(
            """
            SELECT date, model_id, COALESCE(SUM(request_count), 0)
            FROM model_usages
            WHERE cluster_id IS NULL
              AND model_id IS NOT NULL
            GROUP BY date, model_id
            """
        )
    ).fetchall()
    unassigned_keys = {
        (row[0], int(row[1]))
        for row in unassigned_rows
        if row[0] is not None and row[1] is not None and int(row[2] or 0) > 0
    }
    if not unassigned_keys:
        return

    all_rollup_rows = conn.execute(
        sa.text(
            """
            SELECT date, model_id, COALESCE(SUM(request_count), 0)
            FROM model_usages
            WHERE model_id IS NOT NULL
            GROUP BY date, model_id
            """
        )
    ).fetchall()
    rollup_totals = {
        (row[0], int(row[1])): int(row[2] or 0)
        for row in all_rollup_rows
        if row[0] is not None and row[1] is not None
    }

    clusters_by_key = {}
    detail_reqs_by_key = {}
    for name in detail_tables:
        rows = conn.execute(
            sa.text(
                f"""
                SELECT date, model_id, cluster_id, COALESCE(SUM(request_count), 0)
                FROM {name}
                WHERE model_id IS NOT NULL
                  AND cluster_id IS NOT NULL
                GROUP BY date, model_id, cluster_id
                """
            )
        ).fetchall()
        for row in rows:
            if row[0] is None or row[1] is None or row[2] is None:
                continue
            key = (row[0], int(row[1]))
            if key not in unassigned_keys:
                continue
            clusters_by_key.setdefault(key, set()).add(int(row[2]))
            detail_reqs_by_key[key] = detail_reqs_by_key.get(key, 0) + int(row[3] or 0)

    for key in unassigned_keys:
        rollup_total = rollup_totals.get(key, 0)
        clusters = clusters_by_key.get(key)
        if (
            rollup_total <= 0
            or not clusters
            or len(clusters) != 1
            or detail_reqs_by_key.get(key, 0) < rollup_total
        ):
            continue
        conn.execute(
            sa.text(
                """
                UPDATE model_usages
                SET cluster_id = :cluster_id
                WHERE date = :usage_date
                  AND model_id = :model_id
                  AND cluster_id IS NULL
                """
            ),
            {
                'cluster_id': next(iter(clusters)),
                'usage_date': key[0],
                'model_id': key[1],
            },
        )


def _upgrade_dashboard_usage() -> None:
    if table_exists('model_usages') and not column_exists('model_usages', 'cluster_id'):
        op.add_column('model_usages', sa.Column('cluster_id', sa.Integer(), nullable=True))
    for name in ('model_usage_details', 'model_usage_details_archive'):
        for column in ('consumer_name', 'consumer_principal_kind'):
            if table_exists(name) and not column_exists(name, column):
                op.add_column(name, sa.Column(column, sqlmodel.sql.sqltypes.AutoString(), nullable=True))
        if table_exists(name) and not column_exists(name, 'request_count'):
            op.add_column(name, sa.Column('request_count', sa.BigInteger(), nullable=False, server_default='1'))
    _backfill_model_usage_cluster_id()
    for name in ('model_usages', 'model_usage_details', 'model_usage_details_archive'):
        index = f'ix_{name}_dashboard_scope_date'
        if (
            table_exists(name)
            and not index_exists(name, index)
            and all(
                column_exists(name, col)
                for col in ('consumer_principal_id', 'date', 'cluster_id')
            )
        ):
            op.create_index(index, name, ['consumer_principal_id', 'date', 'cluster_id'])


def _downgrade_dashboard_usage() -> None:
    for name in ('model_usages', 'model_usage_details', 'model_usage_details_archive'):
        index = f'ix_{name}_dashboard_scope_date'
        if table_exists(name) and index_exists(name, index):
            op.drop_index(index, table_name=name)
    for name in ('model_usage_details', 'model_usage_details_archive'):
        for column in ('consumer_name', 'consumer_principal_kind'):
            if table_exists(name) and column_exists(name, column):
                op.drop_column(name, column)
        if table_exists(name) and column_exists(name, 'request_count'):
            op.drop_column(name, 'request_count')
    if table_exists('model_usages') and column_exists('model_usages', 'cluster_id'):
        op.drop_column('model_usages', 'cluster_id')


_MCP_SERVERS = 'mcp_servers'
_MCP_SERVER_PRINCIPALS = 'mcp_server_principals'
# The built-in assistant's public slug, and the spelling a build of this
# release seeded before the row became a gateway provider (any other spelling
# on a live builtin row is moved to it).
_BUILTIN_MCP_SERVER_SLUG = 'gpustack-helper'


def _upgrade_mcp_server_tables() -> None:
    """MCP server registration and its per-principal grants.

    Two tables because the grants are evaluated on the server: they are not
    published to the edge, so they have nowhere else to live.
    """
    if not table_exists(_MCP_SERVERS):
        op.create_table(
            _MCP_SERVERS,
            sa.Column(
                'created_at', gpustack.schemas.common.UTCDateTime(), nullable=False
            ),
            sa.Column(
                'updated_at', gpustack.schemas.common.UTCDateTime(), nullable=False
            ),
            sa.Column(
                'deleted_at', gpustack.schemas.common.UTCDateTime(), nullable=True
            ),
            sa.Column('name', sqlmodel.sql.sqltypes.AutoString(length=255), nullable=False),
            sa.Column('transport', sqlmodel.sql.sqltypes.AutoString(), nullable=False),
            sa.Column('description', sa.Text(), nullable=True),
            sa.Column('endpoint_url', sa.Text(), nullable=False),
            sa.Column('auth', sa.JSON(), nullable=True),
            sa.Column(
                'access_policy', sqlmodel.sql.sqltypes.AutoString(), nullable=False
            ),
            sa.Column('owner_principal_id', sa.Integer(), nullable=False),
            # spec.state carries the operator's intent in one value: disabled
            # (no route, no hub), enabled (route and hub), direct (route only).
            sa.Column(
                'state',
                sqlmodel.sql.sqltypes.AutoString(),
                nullable=False,
                server_default='enabled',
            ),
            # status is the observed projection of the spec and the last sync.
            sa.Column(
                'status',
                sqlmodel.sql.sqltypes.AutoString(),
                nullable=False,
                server_default='NotSynced',
            ),
            sa.Column(
                'status_reason',
                sqlmodel.sql.sqltypes.AutoString(length=64),
                nullable=True,
            ),
            sa.Column('status_message', sa.Text(), nullable=True),
            sa.Column(
                'last_synced_at', gpustack.schemas.common.UTCDateTime(), nullable=True
            ),
            sa.Column('builtin', sa.Boolean(), nullable=False, server_default='false'),
            # governed: the gateway authorizes and injects the stored
            # credential. delegated: the server authorizes each caller with
            # the caller's own credential. Seed-only, never an API write.
            sa.Column(
                'authz',
                sqlmodel.sql.sqltypes.AutoString(),
                nullable=False,
                server_default='governed',
            ),
            sa.Column(
                'session_required', sa.Boolean(), nullable=False, server_default=sa.false()
            ),
            sa.Column(
                'protocol_version',
                sqlmodel.sql.sqltypes.AutoString(length=64),
                nullable=True,
            ),
            sa.Column('id', sa.Integer(), nullable=False),
            sa.Column('slug', sqlmodel.sql.sqltypes.AutoString(length=63), nullable=False),
            sa.PrimaryKeyConstraint('id'),
            sa.ForeignKeyConstraint(
                ['owner_principal_id'], ['principals.id'], ondelete='CASCADE'
            ),
            sa.UniqueConstraint(
                'owner_principal_id', 'slug', name='uix_mcp_server_owner_slug'
            ),
        )
        op.create_index(
            op.f('ix_mcp_servers_slug'), _MCP_SERVERS, ['slug'], unique=False
        )
        op.create_index(
            op.f('ix_mcp_servers_owner_principal_id'),
            _MCP_SERVERS,
            ['owner_principal_id'],
            unique=False,
        )
        op.create_index(
            op.f('ix_mcp_servers_state'), _MCP_SERVERS, ['state'], unique=False
        )

    # A table that predates this step has neither the column nor the data
    # change; one the create above just made has both.
    if table_exists(_MCP_SERVERS):
        if not column_exists(_MCP_SERVERS, 'authz'):
            op.add_column(
                _MCP_SERVERS,
                sa.Column(
                'authz',
                sqlmodel.sql.sqltypes.AutoString(),
                nullable=False,
                    server_default='governed',
                ),
            )
        _delegate_builtin_mcp_server()

    if not table_exists(_MCP_SERVER_PRINCIPALS):
        op.create_table(
            _MCP_SERVER_PRINCIPALS,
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
            sa.Column('principal_id', sa.Integer(), nullable=False),
            sa.Column('id', sa.Integer(), nullable=False),
            sa.PrimaryKeyConstraint('id'),
            sa.ForeignKeyConstraint(
                ['mcp_server_id'], ['mcp_servers.id'], ondelete='CASCADE'
            ),
            sa.ForeignKeyConstraint(
                ['principal_id'], ['principals.id'], ondelete='CASCADE'
            ),
            sa.UniqueConstraint(
                'mcp_server_id', 'principal_id', name='uix_mcp_server_principal'
            ),
        )
        op.create_index(
            op.f('ix_mcp_server_principals_mcp_server_id'),
            _MCP_SERVER_PRINCIPALS,
            ['mcp_server_id'],
            unique=False,
        )


def _delegate_builtin_mcp_server() -> None:
    """The built-in assistant becomes a delegated provider on its public slug.

    The slug takes the public spelling so the gateway router can rewrite a
    hub call to its provider path, and ``authz`` records that the assistant
    authorizes each caller itself. Both are keyed on ``builtin``, never on the
    old slug, so a row an older build seeded is renamed in place rather than
    left beside a duplicate. Only a live row is renamed: a soft-deleted one
    cannot collide with the row the startup seed ensures, and moving it could
    collide with something else. A rename that would clash with another
    server already holding the slug is skipped and logged.

    Not reversed on its own: the downgrade drops the table this row lives in.
    """
    if not (table_exists(_MCP_SERVERS) and column_exists(_MCP_SERVERS, 'authz')):
        return
    conn = op.get_bind()
    servers = sa.table(
        _MCP_SERVERS,
        sa.column('id', sa.Integer()),
        sa.column('slug', sa.String()),
        sa.column('owner_principal_id', sa.Integer()),
        sa.column('authz', sa.String()),
        sa.column('builtin', sa.Boolean()),
        sa.column('deleted_at', sa.DateTime()),
    )
    conn.execute(
        sa.update(servers)
        .where(servers.c.builtin.is_(True))
        .values(authz='delegated')
    )
    rows = conn.execute(
        sa.select(servers.c.id, servers.c.owner_principal_id)
        .where(
            servers.c.builtin.is_(True),
            servers.c.deleted_at.is_(None),
            servers.c.slug != _BUILTIN_MCP_SERVER_SLUG,
        )
        .order_by(servers.c.id)
    ).fetchall()
    for server_id, owner_id in rows:
        taken = conn.execute(
            sa.select(servers.c.id)
            .where(
                servers.c.owner_principal_id == owner_id,
                servers.c.slug == _BUILTIN_MCP_SERVER_SLUG,
                servers.c.id != server_id,
            )
            .limit(1)
        ).first()
        if taken is not None:
            logger.warning(
                "Built-in MCP server %s keeps its current slug: server %s "
                "already has the slug %r.",
                server_id,
                taken[0],
                _BUILTIN_MCP_SERVER_SLUG,
            )
            continue
        conn.execute(
            sa.update(servers)
            .where(servers.c.id == server_id)
            .values(slug=_BUILTIN_MCP_SERVER_SLUG)
        )


def _downgrade_mcp_server_tables() -> None:
    # Grants first: their rows reference the server table.
    if table_exists(_MCP_SERVER_PRINCIPALS):
        op.drop_index(
            op.f('ix_mcp_server_principals_mcp_server_id'),
            table_name=_MCP_SERVER_PRINCIPALS,
        )
        op.drop_table(_MCP_SERVER_PRINCIPALS)
    if table_exists(_MCP_SERVERS):
        op.drop_index(op.f('ix_mcp_servers_state'), table_name=_MCP_SERVERS)
        op.drop_index(
            op.f('ix_mcp_servers_owner_principal_id'), table_name=_MCP_SERVERS
        )
        op.drop_index(op.f('ix_mcp_servers_slug'), table_name=_MCP_SERVERS)
        op.drop_table(_MCP_SERVERS)


_MCP_TOOLS = 'mcp_tools'
_MCP_TOOL_PRINCIPALS = 'mcp_tool_principals'

# ``operation`` is an OperationEnum column on all three usage tables. SQLModel
# stores the member NAME, so the MCP label is the upper-case ``MCP_TOOL_CALL``.
# PostgreSQL (and openGauss, which rides the postgresql dialect) share one
# ``operationenum`` type across the tables; MySQL inlines the enum per column.
_MCP_OPERATION_ENUM_NAME = 'operationenum'
_MCP_OPERATION = 'MCP_TOOL_CALL'
_MCP_OPERATION_TABLES = {
    'model_usages': 'operation',
    'model_usage_details': 'operation',
    'model_usage_details_archive': 'operation',
}

# MCP ``tools/call`` reports share the usage tables with model traffic.
# ``call_type`` is NOT NULL and defaults to ``model`` so every row written
# before the column keeps reading as a model call; the MCP dimensions are
# nullable and stay NULL on model rows. The two per-request tables take the
# same columns in the same order because the archiver's bulk
# ``INSERT ... SELECT`` requires identical layouts.
_MCP_ROLLUP_COLUMNS = (
    ('call_type', sa.Column('call_type', sa.String(32), nullable=False, server_default='model')),
    ('mcp_server_id', sa.Column('mcp_server_id', sa.Integer(), nullable=True)),
    ('tool_name', sa.Column('tool_name', sqlmodel.sql.sqltypes.AutoString(length=255), nullable=True)),
)

_MCP_DETAIL_COLUMNS = (
    ('call_type', sa.Column('call_type', sa.String(32), nullable=False, server_default='model')),
    ('mcp_server_id', sa.Column('mcp_server_id', sa.Integer(), nullable=True)),
    ('tool_name', sa.Column('tool_name', sqlmodel.sql.sqltypes.AutoString(length=255), nullable=True)),
    ('mcp_session_id', sa.Column('mcp_session_id', sqlmodel.sql.sqltypes.AutoString(length=255), nullable=True)),
    ('input_bytes', sa.Column('input_bytes', sa.BigInteger(), nullable=True)),
    ('output_bytes', sa.Column('output_bytes', sa.BigInteger(), nullable=True)),
    ('mcp_error', sa.Column('mcp_error', sa.Boolean(), nullable=True)),
)


def _add_mcp_operation_value() -> None:
    """Teach the ``operation`` enum the MCP tool-call label.

    Without it the rollup's ``SELECT ... WHERE operation = 'MCP_TOOL_CALL'``
    fails on PostgreSQL with ``invalid input value for enum operationenum``.
    The add is guarded so replaying the step is a no-op. ``ALTER TYPE ... ADD
    VALUE`` cannot run inside a transaction on openGauss (and PostgreSQL < 12),
    so it runs in an autocommit block; the pg_enum probe stays in the
    transaction.
    """
    conn = op.get_bind()
    if conn.dialect.name == 'postgresql':
        present = conn.execute(
            sa.text(
                "SELECT 1 FROM pg_enum e "
                "JOIN pg_type t ON e.enumtypid = t.oid "
                "WHERE t.typname = :type_name AND e.enumlabel = :label"
            ),
            {'type_name': _MCP_OPERATION_ENUM_NAME, 'label': _MCP_OPERATION},
        ).first()
        if present is None:
            with op.get_context().autocommit_block():
                conn.execute(
                    sa.text(
                        f"ALTER TYPE {_MCP_OPERATION_ENUM_NAME} "
                        f"ADD VALUE '{_MCP_OPERATION}'"
                    )
                )
    elif conn.dialect.name == 'mysql':
        sql_enum.add_mysql_enum_values(_MCP_OPERATION_TABLES, _MCP_OPERATION)


def _upgrade_mcp_usage_columns() -> None:
    if table_exists('model_usages'):
        for name, column in _MCP_ROLLUP_COLUMNS:
            if not column_exists('model_usages', name):
                op.add_column('model_usages', column)
    for table_name in _DETAIL_TABLES:
        if not table_exists(table_name):
            continue
        for name, column in _MCP_DETAIL_COLUMNS:
            if not column_exists(table_name, name):
                op.add_column(table_name, column)


def _downgrade_mcp_usage_columns() -> None:
    for table_name in _DETAIL_TABLES:
        if not table_exists(table_name):
            continue
        for name, _ in reversed(_MCP_DETAIL_COLUMNS):
            if column_exists(table_name, name):
                op.drop_column(table_name, name)
    if table_exists('model_usages'):
        for name, _ in reversed(_MCP_ROLLUP_COLUMNS):
            if column_exists('model_usages', name):
                op.drop_column('model_usages', name)


def _upgrade_mcp_tool_tables() -> None:
    """The governed tool catalog and its per-principal grants.

    A discovered tool lands enabled; the provider's policy already decides who
    can call it. ``access_policy`` is nullable so NULL inherits the provider's
    policy. Hub visibility lives on the server (``state``), not on the tool.
    """
    if not table_exists(_MCP_TOOLS):
        op.create_table(
            _MCP_TOOLS,
            sa.Column('created_at', gpustack.schemas.common.UTCDateTime(), nullable=False),
            sa.Column('updated_at', gpustack.schemas.common.UTCDateTime(), nullable=False),
            sa.Column('deleted_at', gpustack.schemas.common.UTCDateTime(), nullable=True),
            sa.Column('mcp_server_id', sa.Integer(), nullable=False),
            sa.Column('name', sqlmodel.sql.sqltypes.AutoString(length=255), nullable=False),
            sa.Column('display_name', sqlmodel.sql.sqltypes.AutoString(length=255), nullable=True),
            sa.Column('description', sa.Text(), nullable=True),
            sa.Column('input_schema', sa.JSON(), nullable=True),
            sa.Column('annotations', sa.JSON(), nullable=True),
            sa.Column('enabled', sa.Boolean(), nullable=False),
            # Nullable varchar like mcp_servers.access_policy: NULL inherits.
            sa.Column('access_policy', sqlmodel.sql.sqltypes.AutoString(), nullable=True),
            sa.Column('schema_hash', sqlmodel.sql.sqltypes.AutoString(length=64), nullable=True),
            sa.Column('last_seen_at', gpustack.schemas.common.UTCDateTime(), nullable=True),
            sa.Column('id', sa.Integer(), nullable=False),
            sa.PrimaryKeyConstraint('id'),
            sa.ForeignKeyConstraint(['mcp_server_id'], ['mcp_servers.id'], ondelete='CASCADE'),
            sa.UniqueConstraint('mcp_server_id', 'name', name='uix_mcp_tool_server_name'),
        )
        op.create_index(op.f('ix_mcp_tools_mcp_server_id'), _MCP_TOOLS, ['mcp_server_id'], unique=False)
        op.create_index(op.f('ix_mcp_tools_enabled'), _MCP_TOOLS, ['enabled'], unique=False)

    if not table_exists(_MCP_TOOL_PRINCIPALS):
        op.create_table(
            _MCP_TOOL_PRINCIPALS,
            sa.Column('created_at', gpustack.schemas.common.UTCDateTime(), nullable=False),
            sa.Column('updated_at', gpustack.schemas.common.UTCDateTime(), nullable=False),
            sa.Column('deleted_at', gpustack.schemas.common.UTCDateTime(), nullable=True),
            sa.Column('tool_id', sa.Integer(), nullable=False),
            sa.Column('principal_id', sa.Integer(), nullable=False),
            sa.Column('id', sa.Integer(), nullable=False),
            sa.PrimaryKeyConstraint('id'),
            sa.ForeignKeyConstraint(['tool_id'], ['mcp_tools.id'], ondelete='CASCADE'),
            sa.ForeignKeyConstraint(['principal_id'], ['principals.id'], ondelete='CASCADE'),
            sa.UniqueConstraint('tool_id', 'principal_id', name='uix_mcp_tool_principal'),
        )
        op.create_index(op.f('ix_mcp_tool_principals_tool_id'), _MCP_TOOL_PRINCIPALS, ['tool_id'], unique=False)


def _downgrade_mcp_tool_tables() -> None:
    # Grants first: their rows reference the tool table.
    if table_exists(_MCP_TOOL_PRINCIPALS):
        op.drop_index(op.f('ix_mcp_tool_principals_tool_id'), table_name=_MCP_TOOL_PRINCIPALS)
        op.drop_table(_MCP_TOOL_PRINCIPALS)
    if table_exists(_MCP_TOOLS):
        op.drop_index(op.f('ix_mcp_tools_enabled'), table_name=_MCP_TOOLS)
        op.drop_index(op.f('ix_mcp_tools_mcp_server_id'), table_name=_MCP_TOOLS)
        op.drop_table(_MCP_TOOLS)


def upgrade() -> None:
    """Every step checks for its own objects first.

    The bundle accumulates the pre-release revisions of one release, so a
    development database may already carry a step that was folded in later.
    Skipping what is present lets such a database be stamped back to the
    previous revision and migrated forward instead of rebuilt.
    """
    _upgrade_dashboard_usage()
    if table_exists('inference_backends') and not column_exists('inference_backends', 'backend_family'):
        op.add_column('inference_backends', sa.Column('backend_family', sa.String(255), nullable=True))
    if table_exists('benchmarks') and not column_exists('benchmarks', 'env'):
        op.add_column('benchmarks', sa.Column('env', sa.JSON(), nullable=True))
    if table_exists('workers') and not column_exists('workers', 'gpu_device_configs'):
        if is_opengauss(op.get_bind()):
            op.execute(sa.text(worker_after_drop_view_stmt_postgres))
        op.add_column(
            'workers', sa.Column('gpu_device_configs', sa.JSON(), nullable=True)
        )

    _fold_former_grant_table()
    _upgrade_request_priority_classes_on_callers()
    _upgrade_request_priority_mode()
    _create_request_priority_classes()
    _settle_request_priority_users()
    _upgrade_image_usage_columns()
    _upgrade_usage_details_status_code()
    _upgrade_usage_details_request_path()
    _upgrade_usage_details_request_method()
    _upgrade_usage_details_tags()
    _upgrade_usage_details_indexes()

    _upgrade_lb_target_groups()
    _upgrade_lora_route_owners()

    _upgrade_versioned_deployment_columns()
    _consolidate_runner_artifacts()
    _consolidate_motor_state()
    _create_router_source_tables()
    _upgrade_router_override_nullable_strings()

    if not table_exists(CUSTOM_RECIPES):
        op.create_table(
            CUSTOM_RECIPES,
            sa.Column('created_at', gpustack.schemas.common.UTCDateTime(), nullable=False),
            sa.Column('updated_at', gpustack.schemas.common.UTCDateTime(), nullable=False),
            sa.Column('deleted_at', gpustack.schemas.common.UTCDateTime(), nullable=True),
            sa.Column('name', sqlmodel.sql.sqltypes.AutoString(), nullable=False),
            sa.Column('scope_key', sa.String(64), nullable=False),
            sa.Column('revision', sa.Integer(), nullable=False),
            sa.Column('recipe', sa.JSON(), nullable=False),
            sa.Column('owner_principal_id', sa.Integer(), nullable=True),
            sa.Column('id', sa.Integer(), nullable=False),
            sa.ForeignKeyConstraint(
                ['owner_principal_id'], ['principals.id'], ondelete='CASCADE'
            ),
            sa.PrimaryKeyConstraint('id'),
            sa.UniqueConstraint(
                'scope_key', name='uix_custom_recipes_name_per_owner'
            ),
        )

    if table_exists(CATALOG_SOURCES):
        columns = (
            # LONGTEXT on MySQL, as ``content`` is: the document runs to megabytes.
            sa.Column(
                'recipe_content',
                sa.Text().with_variant(mysql.LONGTEXT(), 'mysql'),
                nullable=True,
            ),
            sa.Column('recipe_content_hash', sqlmodel.sql.sqltypes.AutoString(), nullable=True),
            sa.Column('recipe_remote_hash', sqlmodel.sql.sqltypes.AutoString(), nullable=True),
        )
        for column in columns:
            if not column_exists(CATALOG_SOURCES, column.name):
                op.add_column(CATALOG_SOURCES, column)

    if table_exists(CATALOG_MODEL_ENTRIES) and not column_exists(CATALOG_MODEL_ENTRIES, PAYLOAD_HASH):
        op.add_column(
            CATALOG_MODEL_ENTRIES,
            sa.Column(PAYLOAD_HASH, sqlmodel.sql.sqltypes.AutoString(), nullable=True),
        )

    _upgrade_mcp_server_tables()
    _upgrade_mcp_tool_tables()
    _upgrade_mcp_usage_columns()
    if table_exists('model_usages'):
        _add_mcp_operation_value()
    _upgrade_revoked_sessions()
    _upgrade_metrics_config()


def _upgrade_request_priority_classes_on_callers() -> None:
    """The class a user is granted and a key may name, beside the number."""
    for table in _REQUEST_PRIORITY_CLASS_COLUMN_TABLES:
        if table_exists(table) and not column_exists(
            table, 'request_priority_class_id'
        ):
            op.add_column(
                table,
                sa.Column('request_priority_class_id', sa.Integer(), nullable=True),
            )
    table = 'principals'
    if table_exists(table) and not column_exists(table, 'request_priority_policy'):
        # NOT NULL with a default: on each of the four databases, adding a
        # column with a default fills the existing rows with it.
        op.add_column(
            table,
            sa.Column(
                'request_priority_policy',
                sa.String(32),
                nullable=False,
                server_default=_REQUEST_PRIORITY_POLICY_DEFAULT,
            ),
        )


def _downgrade_request_priority_classes_on_callers() -> None:
    # What a grant is worth survives the classes going: where a build of this
    # release still reads the plain number, each grant is written back as
    # one before the column that names its class is dropped.
    # The caller columns and the classes table are created by the same
    # upgrade but not atomically, so a caller column can name classes that
    # were never there: with no rows to read, the ids resolve to nothing and
    # there is nothing to write back.
    has_classes = table_exists('request_priority_classes')
    for table in _REQUEST_PRIORITY_CLASS_COLUMN_TABLES:
        if not table_exists(table) or not column_exists(
            table, 'request_priority_class_id'
        ):
            continue
        if not column_exists(table, 'request_priority'):
            op.add_column(
                table, sa.Column('request_priority', sa.Integer(), nullable=True)
            )
        if has_classes:
            op.execute(
                'UPDATE ' + table + ' SET request_priority = ('
                'SELECT c.value FROM request_priority_classes c '
                'WHERE c.id = ' + table + '.request_priority_class_id) '
                'WHERE request_priority IS NULL '
                'AND request_priority_class_id IS NOT NULL'
            )
        op.drop_column(table, 'request_priority_class_id')
    if table_exists('principals') and column_exists(
        'principals', 'request_priority_policy'
    ):
        op.drop_column('principals', 'request_priority_policy')


def _fold_former_grant_table() -> None:
    """Carry grants of an earlier build of this release onto their keys."""
    if not table_exists(_FORMER_GRANT_TABLE):
        return
    # The table predates the per-key number, and a database upgraded from
    # that build has the grants but nowhere to carry them to.
    if not column_exists('api_keys', 'request_priority'):
        op.add_column(
            'api_keys', sa.Column('request_priority', sa.Integer(), nullable=True)
        )
    # A correlated subquery rather than UPDATE ... JOIN, which the four
    # supported databases spell differently. A revoked grant was a soft
    # deleted row, so only live ones are carried over. The subquery
    # aggregates: nothing in that table kept a key to one live grant, and a
    # scalar subquery with two rows would abort the upgrade on PostgreSQL
    # and openGauss. Of several, the least urgent one is carried -- a grant
    # never grows in the fold.
    op.execute(
        'UPDATE api_keys SET request_priority = ('
        'SELECT MIN(g.priority) FROM api_key_request_priorities g '
        'WHERE g.api_key_id = api_keys.id AND g.deleted_at IS NULL)'
    )
    op.drop_table(_FORMER_GRANT_TABLE)


def _create_request_priority_classes() -> None:
    """The request priority classes. The built-in rows are seeded by the
    server at startup rather than here, so a database created by
    ``create_all`` and one upgraded to this revision hold the same rows."""
    table = 'request_priority_classes'
    preexisting = table_exists(table)
    if preexisting:
        # Folded in after the table first shipped in this release: the
        # default, on a database that already holds the table.
        if not column_exists(table, 'is_default'):
            op.add_column(
                table,
                sa.Column(
                    'is_default', sa.Boolean(), server_default=sa.false(), nullable=False
                ),
            )
        _create_request_priority_class_indexes(table, preexisting)
        return
    op.create_table(
        table,
        sa.Column('created_at', gpustack.schemas.common.UTCDateTime(), nullable=False),
        sa.Column('updated_at', gpustack.schemas.common.UTCDateTime(), nullable=False),
        sa.Column('deleted_at', gpustack.schemas.common.UTCDateTime(), nullable=True),
        sa.Column('name', sqlmodel.sql.sqltypes.AutoString(length=32), nullable=False),
        sa.Column('value', sa.Integer(), nullable=False),
        sa.Column('description', sqlmodel.sql.sqltypes.AutoString(), nullable=True),
        sa.Column('builtin', sa.Boolean(), server_default=sa.false(), nullable=False),
        sa.Column('is_default', sa.Boolean(), server_default=sa.false(), nullable=False),
        sa.Column('id', sa.Integer(), nullable=False),
        sa.PrimaryKeyConstraint('id'),
    )
    _create_request_priority_class_indexes(table, preexisting)


def _settle_request_priority_users() -> None:
    """Name the default class for the users this revision introduces it to.

    A database upgraded from before the feature holds existing users and no
    class to name, and the server seeds the built-in classes at startup --
    after this revision, so it cannot be the one to settle them without a
    marker that says an administrator has since cleared them on purpose.
    Alembic runs this revision exactly once per database, so the settle lives
    here and needs no column to record it: it points the classless users at
    an inserted anchor row, which the startup seed then finds already there
    and leaves. A user an administrator clears after the upgrade stays
    cleared, because no later start repeats this.

    The anchor is whatever already fills the baseline slot: a database an
    earlier build of this release seeded carries the row under its earlier
    name ``normal`` (value 0), which the startup sync renames in place -- so
    this settles onto that row rather than inserting a second value-0 the
    unique index would reject. Only a database that carries no value-0 row at
    all gets the insert. The update names a single id in a subquery on a
    different table, so all four databases accept it.
    """
    classes = 'request_priority_classes'
    if not table_exists(classes) or not table_exists('principals'):
        return
    if not column_exists('principals', 'request_priority_class_id'):
        return
    if column_exists('principals', 'request_priority'):
        # A database an earlier build of this release left the number on: the
        # startup conversion names each user's class from that number, and it
        # is the conversion -- not this blanket settle -- that must place the
        # default. Stepping in here would give a legacy 40 the baseline.
        return
    bind = op.get_bind()
    anchor = bind.execute(
        sa.text(
            "SELECT id FROM request_priority_classes "
            "WHERE name = 'baseline' OR value = 0"
        )
    ).first()
    if anchor is None:
        bind.execute(
            sa.text(
                "INSERT INTO request_priority_classes "
                "(created_at, updated_at, name, value, builtin, is_default) "
                "VALUES (CURRENT_TIMESTAMP, CURRENT_TIMESTAMP, 'baseline', 0, "
                "true, true)"
            )
        )
        anchor = bind.execute(
            sa.text(
                "SELECT id FROM request_priority_classes WHERE name = 'baseline'"
            )
        ).first()
    bind.execute(
        sa.text(
            "UPDATE principals SET request_priority_class_id = :anchor "
            "WHERE kind = 'USER' AND request_priority_class_id IS NULL"
        ),
        {"anchor": anchor[0]},
    )


def _create_request_priority_class_indexes(table: str, preexisting: bool) -> None:
    # A name and a value each belong to one class: both are looked up. A
    # table from an earlier build of this release may have come without
    # them, so the lookup is asked, not assumed.
    for index, column in (
        ('ix_request_priority_classes_name', 'name'),
        ('ix_request_priority_classes_value', 'value'),
    ):
        if not preexisting or not index_exists(table, index):
            _create_router_index(table, index, [column], unique=True)


def _drop_request_priority_classes() -> None:
    if table_exists('request_priority_classes'):
        op.drop_table('request_priority_classes')


def _request_priority_mode_enum() -> sa.Enum:
    return sa.Enum(*_REQUEST_PRIORITY_MODE_VALUES, name='requestprioritymodeenum')


def _upgrade_request_priority_mode() -> None:
    if not table_exists('models') or column_exists('models', 'request_priority_mode'):
        return
    mode = _request_priority_mode_enum()
    bind = op.get_bind()
    if bind.dialect.name in ('postgresql', 'mysql'):
        mode.create(bind, checkfirst=True)
    column_type = mode
    if bind.dialect.name == 'postgresql':
        # The type exists by now. The reference tells the batch operation not
        # to emit a second CREATE TYPE with the column, which would fail on
        # the type the line above just made. MySQL and OceanBase inline the
        # enum per column and have no separate type to collide with.
        column_type = postgresql.ENUM(
            *_REQUEST_PRIORITY_MODE_VALUES,
            name='requestprioritymodeenum',
            create_type=False,
        )
    with op.batch_alter_table('models', schema=None) as batch_op:
        # NOT NULL, the default filling the rows that already exist: each
        # keeps the gateway away from its requests' priority, as before.
        batch_op.add_column(
            sa.Column(
                'request_priority_mode',
                column_type,
                nullable=False,
                server_default='OFF',
            )
        )


def _downgrade_request_priority_mode() -> None:
    if table_exists('models') and column_exists('models', 'request_priority_mode'):
        with op.batch_alter_table('models', schema=None) as batch_op:
            batch_op.drop_column('request_priority_mode')
        bind = op.get_bind()
        if bind.dialect.name in ('postgresql', 'mysql'):
            _request_priority_mode_enum().drop(bind, checkfirst=True)


def downgrade() -> None:
    _downgrade_metrics_config()
    _downgrade_revoked_sessions()
    # The MCP_TOOL_CALL enum label is left in place: operationenum is a single
    # shared type on PostgreSQL, so dropping it would mean recreating the type
    # and rewriting every column that uses it. An unused label is harmless.
    _downgrade_mcp_usage_columns()
    _downgrade_mcp_tool_tables()
    _downgrade_mcp_server_tables()

    if table_exists(CATALOG_MODEL_ENTRIES) and column_exists(CATALOG_MODEL_ENTRIES, PAYLOAD_HASH):
        op.drop_column(CATALOG_MODEL_ENTRIES, PAYLOAD_HASH)

    if table_exists(CUSTOM_RECIPES):
        op.drop_table(CUSTOM_RECIPES)

    if table_exists(CATALOG_SOURCES):
        for name in reversed(RECIPE_DOCUMENT_COLUMNS):
            if column_exists(CATALOG_SOURCES, name):
                op.drop_column(CATALOG_SOURCES, name)

    _drop_router_source_tables()
    _downgrade_versioned_deployment_columns()

    # LoRA child route owners (step 11) stay with the deployment's Org: the
    # previous release serves the route there, and nothing tells a moved row
    # apart from one created in that Org after the upgrade.
    _downgrade_lb_target_groups()
    _downgrade_usage_details_indexes()
    _downgrade_usage_details_tags()
    _downgrade_usage_details_request_method()
    _downgrade_usage_details_request_path()
    _downgrade_usage_details_status_code()
    _downgrade_image_usage_columns()

    if table_exists('workers') and column_exists('workers', 'gpu_device_configs'):
        if is_opengauss(op.get_bind()):
            op.execute(sa.text(worker_after_drop_view_stmt_postgres))
        op.drop_column('workers', 'gpu_device_configs')
    # The plain number columns stay, where they are: they are what a build
    # of this release reads, and the grants were just written back as one.
    _downgrade_request_priority_classes_on_callers()
    _drop_request_priority_classes()
    _downgrade_request_priority_mode()
    if table_exists('benchmarks') and column_exists('benchmarks', 'env'):
        op.drop_column('benchmarks', 'env')
    if table_exists('inference_backends') and column_exists('inference_backends', 'backend_family'):
        op.drop_column('inference_backends', 'backend_family')
    _downgrade_dashboard_usage()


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


def _upgrade_versioned_deployment_columns() -> None:
    # All nullable and without a default: a row that predates the column
    # has nothing to say about it, and the reader treats NULL as "unset".
    for table, name, column_type in _VERSIONED_DEPLOYMENT_COLUMNS:
        if table_exists(table) and not column_exists(table, name):
            op.add_column(table, sa.Column(name, column_type, nullable=True))


def _downgrade_versioned_deployment_columns() -> None:
    for table, name, _ in reversed(_VERSIONED_DEPLOYMENT_COLUMNS):
        if table_exists(table) and column_exists(table, name):
            op.drop_column(table, name)


def _upgrade_lb_target_groups() -> None:
    if table_exists('model_route_targets') and not column_exists(
        'model_route_targets', 'groups'
    ):
        op.add_column(
            'model_route_targets',
            sa.Column('groups', sa.JSON(), nullable=True),
        )


def _downgrade_lb_target_groups() -> None:
    if table_exists('model_route_targets') and column_exists(
        'model_route_targets', 'groups'
    ):
        op.drop_column('model_route_targets', 'groups')


def _upgrade_lora_route_owners() -> None:
    """Move each LoRA child route into the Org of the deployment it serves.

    Only a row that is unambiguously such a route moves: one a deployment
    created (``created_model_id``), named ``<deployment>:<adapter>`` after
    it, owned by another principal than the deployment, and whose every live
    target is that deployment. A row whose name the deployment's Org already
    holds stays where it is, since route names are unique per Org.

    API key allowlists (``api_keys.allowed_model_names``) are deliberately
    left untouched. A moved route is published as
    ``<org>/<deployment>:<adapter>``, and allowlists compare model IDs as
    exact strings, so an entry naming the bare ``<deployment>:<adapter>`` no
    longer admits it. The column decides what a key may call, and a bare
    entry cannot be attributed to the moved route with certainty: the key's
    user may belong to several Orgs, and the bare name now resolves in the
    ``default`` Org. Operators update both the model IDs their clients send
    and the allowlists of affected keys.
    """
    if not (
        table_exists('model_routes')
        and table_exists('models')
        and table_exists('model_route_targets')
        and column_exists('model_routes', 'created_model_id')
        and column_exists('model_routes', 'owner_principal_id')
        and column_exists('models', 'owner_principal_id')
    ):
        return
    conn = op.get_bind()
    routes = sa.table(
        'model_routes',
        sa.column('id', sa.Integer()),
        sa.column('name', sa.String()),
        sa.column('created_model_id', sa.Integer()),
        sa.column('owner_principal_id', sa.Integer()),
        sa.column('deleted_at', sa.DateTime()),
    )
    models = sa.table(
        'models',
        sa.column('id', sa.Integer()),
        sa.column('name', sa.String()),
        sa.column('owner_principal_id', sa.Integer()),
    )
    targets = sa.table(
        'model_route_targets',
        sa.column('route_id', sa.Integer()),
        sa.column('model_id', sa.Integer()),
        sa.column('deleted_at', sa.DateTime()),
    )
    candidates = conn.execute(
        sa.select(
            routes.c.id,
            routes.c.name,
            models.c.id,
            models.c.name,
            models.c.owner_principal_id,
        )
        .select_from(routes.join(models, models.c.id == routes.c.created_model_id))
        .where(
            routes.c.deleted_at.is_(None),
            routes.c.owner_principal_id != models.c.owner_principal_id,
        )
        .order_by(routes.c.id)
    ).fetchall()
    for route_id, route_name, model_id, model_name, model_owner in candidates:
        # The suffix rules out the deployment's own route, named exactly
        # after it, and anything not named as one of its adapters.
        if not route_name.startswith(f'{model_name}:'):
            continue
        other_target = conn.execute(
            sa.select(targets.c.route_id)
            .where(
                targets.c.route_id == route_id,
                targets.c.deleted_at.is_(None),
                sa.or_(targets.c.model_id.is_(None), targets.c.model_id != model_id),
            )
            .limit(1)
        ).first()
        if other_target is not None:
            continue
        # Soft-deleted rows count too: the per-Org unique constraint does.
        taken = conn.execute(
            sa.select(routes.c.id)
            .where(
                routes.c.owner_principal_id == model_owner,
                routes.c.name == route_name,
            )
            .limit(1)
        ).first()
        if taken is not None:
            logger.warning(
                "LoRA model route %s (%r) keeps its current owner: the Org of "
                "its deployment already has model route %s of that name.",
                route_id,
                route_name,
                taken[0],
            )
            continue
        conn.execute(
            sa.update(routes)
            .where(routes.c.id == route_id)
            .values(owner_principal_id=model_owner)
        )


def _batches(connection, query, identifier):
    query = query.order_by(identifier).limit(_BATCH_SIZE)
    batch = connection.execute(query).mappings().all()
    while batch:
        yield batch
        batch = connection.execute(query.where(identifier > batch[-1]['id'])).mappings().all()


def _compact_entrypoints(entrypoints, dependencies):
    result = []
    for entrypoint in entrypoints:
        if isinstance(entrypoint, dict):
            name = entrypoint.get('name')
            version = entrypoint.get('version')
            if (
                entrypoint.get('launch_mode') in ('python_launcher', 'python_module')
                and 'dependency' not in entrypoint
                and isinstance(name, str)
                and isinstance(version, str)
                and dependencies.get(name) == version
            ):
                entrypoint = {**entrypoint, 'dependency': name}
                del entrypoint['version']
        result.append(entrypoint)
    return result


def _consolidate_runner_artifacts() -> None:
    # A row that already carries an artifact was carried over by an earlier
    # run and is left alone; one with nothing but NULLs has nothing to move.
    table = 'runner_override_entries'
    if not table_exists(table):
        return
    legacy = tuple(
        column for column in _RUNNER_LEGACY_COLUMNS if column_exists(table, column[0])
    )
    if not legacy:
        return

    entries = sa.table(
        table,
        sa.column('id', sa.Integer()),
        sa.column('dependencies', _JSON),
        sa.column('artifact', _JSON),
        *(sa.column(name, column_type) for name, _, column_type in legacy),
    )
    connection = op.get_bind()
    statement = (
        entries.update()
        .where(entries.c.id == sa.bindparam('row_id'))
        .values(artifact=sa.bindparam('new_artifact'))
    )
    for batch in _batches(connection, sa.select(entries), entries.c.id):
        updates = []
        for row in batch:
            if row['artifact'] is not None:
                continue
            artifact = {
                key: row[name] for name, key, _ in legacy if row[name] is not None
            }
            if not artifact:
                continue
            if 'router_entrypoints' in artifact:
                artifact['router_entrypoints'] = _compact_entrypoints(
                    artifact['router_entrypoints'], row['dependencies'] or {}
                )
            updates.append({'row_id': row['id'], 'new_artifact': artifact})
        if updates:
            connection.execute(statement, updates)

    for name, _, _ in legacy:
        op.drop_column(table, name)


def _consolidate_motor_state() -> None:
    # The Motor state moves under ``motor_v1`` in the adapter state. A state
    # already there is the newer one and wins: the old column only holds what
    # an interim build last wrote.
    table = 'model_instances'
    if not table_exists(table) or not column_exists(table, 'motor_membership_state'):
        return
    instances = sa.table(
        table,
        sa.column('id', sa.Integer()),
        sa.column('motor_membership_state', _JSON),
        sa.column('adapter_state', _JSON),
    )
    connection = op.get_bind()
    query = sa.select(instances).where(instances.c.motor_membership_state.is_not(None))
    statement = (
        instances.update()
        .where(instances.c.id == sa.bindparam('row_id'))
        .values(adapter_state=sa.bindparam('new_state'))
    )
    for batch in _batches(connection, query, instances.c.id):
        updates = []
        for row in batch:
            legacy = row['motor_membership_state']
            current = row['adapter_state']
            if legacy is not None and (current is None or 'motor_v1' not in current):
                updates.append(
                    {
                        'row_id': row['id'],
                        'new_state': {'motor_v1': legacy, **(current or {})},
                    }
                )
        if updates:
            connection.execute(statement, updates)
    op.drop_column(table, 'motor_membership_state')


def _create_router_source_tables() -> None:
    _create_router_override_entries()
    _create_router_image_sources()


def _create_router_index(table, name, columns, unique):
    with op.batch_alter_table(table, schema=None) as batch_op:
        batch_op.create_index(batch_op.f(name), columns, unique=unique)


def _create_router_override_entries() -> None:
    table = 'router_override_entries'
    index = 'ix_router_override_entries_service'
    preexisting = table_exists(table)
    if not preexisting:
        op.create_table(
            table,
            sa.Column('created_at', gpustack.schemas.common.UTCDateTime(), nullable=False),
            sa.Column('updated_at', gpustack.schemas.common.UTCDateTime(), nullable=False),
            sa.Column('deleted_at', gpustack.schemas.common.UTCDateTime(), nullable=True),
            sa.Column('service', sqlmodel.sql.sqltypes.AutoString(), nullable=False),
            sa.Column(
                'service_version', sqlmodel.sql.sqltypes.AutoString(), nullable=False
            ),
            sa.Column('variant', sqlmodel.sql.sqltypes.AutoString(), nullable=True),
            sa.Column('platform', sqlmodel.sql.sqltypes.AutoString(), nullable=False),
            sa.Column('docker_image', sa.Text(), nullable=False),
            sa.Column('deprecated', sa.Boolean(), nullable=False),
            sa.Column('artifact', _JSON, nullable=True),
            sa.Column('source_name', sqlmodel.sql.sqltypes.AutoString(), nullable=False),
            sa.Column('source_type', sqlmodel.sql.sqltypes.AutoString(), nullable=False),
            sa.Column('owner_principal_id', sa.Integer(), nullable=True),
            sa.Column('id', sa.Integer(), nullable=False),
            sa.PrimaryKeyConstraint('id'),
        )
    # A table created just above cannot carry its index; a pre-existing one
    # is probed, since a development database may have created it without.
    if not preexisting or not index_exists(table, index):
        _create_router_index(table, index, ['service'], unique=False)


def _create_router_image_sources() -> None:
    table = 'router_image_sources'
    index = 'ix_router_image_sources_name'
    preexisting = table_exists(table)
    if not preexisting:
        op.create_table(
            table,
            sa.Column('created_at', gpustack.schemas.common.UTCDateTime(), nullable=False),
            sa.Column('updated_at', gpustack.schemas.common.UTCDateTime(), nullable=False),
            sa.Column('deleted_at', gpustack.schemas.common.UTCDateTime(), nullable=True),
            sa.Column('name', sqlmodel.sql.sqltypes.AutoString(), nullable=False),
            sa.Column('source_type', sqlmodel.sql.sqltypes.AutoString(), nullable=False),
            sa.Column(
                'content',
                sa.Text().with_variant(mysql.LONGTEXT(), 'mysql'),
                nullable=True,
            ),
            sa.Column('url', sqlmodel.sql.sqltypes.AutoString(), nullable=True),
            sa.Column('content_hash', sqlmodel.sql.sqltypes.AutoString(), nullable=True),
            sa.Column('remote_hash', sqlmodel.sql.sqltypes.AutoString(), nullable=True),
            sa.Column('enabled', sa.Boolean(), nullable=False),
            sa.Column('auto_update_hours', sa.Integer(), nullable=False),
            sa.Column('owner_principal_id', sa.Integer(), nullable=True),
            sa.Column('id', sa.Integer(), nullable=False),
            sa.PrimaryKeyConstraint('id'),
        )
    if not preexisting or not index_exists(table, index):
        _create_router_index(table, index, ['name'], unique=True)


def _drop_router_source_tables() -> None:
    if table_exists('router_image_sources'):
        if index_exists('router_image_sources', 'ix_router_image_sources_name'):
            with op.batch_alter_table('router_image_sources', schema=None) as batch_op:
                batch_op.drop_index(batch_op.f('ix_router_image_sources_name'))
        op.drop_table('router_image_sources')

    if table_exists('router_override_entries'):
        if index_exists(
            'router_override_entries', 'ix_router_override_entries_service'
        ):
            with op.batch_alter_table(
                'router_override_entries', schema=None
            ) as batch_op:
                batch_op.drop_index(batch_op.f('ix_router_override_entries_service'))
        op.drop_table('router_override_entries')


def _upgrade_router_override_nullable_strings() -> None:
    table = 'router_override_entries'
    if not table_exists(table):
        return
    inspector = sa.inspect(op.get_bind())
    col_meta = {col['name']: col for col in inspector.get_columns(table)}
    to_relax = [
        col
        for col in _ROUTER_NULLABLE_STRING_COLUMNS
        if col in col_meta and not col_meta[col].get('nullable', True)
    ]
    if not to_relax:
        return
    with op.batch_alter_table(table, schema=None) as batch_op:
        for col in to_relax:
            batch_op.alter_column(
                col,
                existing_type=sqlmodel.sql.sqltypes.AutoString(),
                nullable=True,
            )


def _revoked_sessions_index_exists(table: str, index: str) -> bool:
    bind = op.get_bind()
    if (
        bind is not None
        and getattr(getattr(bind, 'dialect', None), 'name', None) == 'mysql'
    ):
        # OceanBase appends index options that MySQL reflection can skip.
        # Read the catalog directly so retries and downgrades see existing indexes.
        rows = bind.execute(
            sa.text(
                "SELECT DISTINCT INDEX_NAME FROM information_schema.STATISTICS "
                "WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = :table_name"
            ),
            {'table_name': table},
        )
        return index in set(rows.scalars())
    return index_exists(table, index)


def _upgrade_revoked_sessions() -> None:
    table = 'revoked_sessions'
    index = 'ix_revoked_sessions_expires_at'
    preexisting = table_exists(table)
    if not preexisting:
        op.create_table(
            table,
            sa.Column('sid', sa.String(length=64), nullable=False),
            sa.Column('expires_at', gpustack.schemas.common.UTCDateTime(), nullable=False),
            sa.PrimaryKeyConstraint('sid'),
        )
    if not preexisting or not _revoked_sessions_index_exists(table, index):
        with op.batch_alter_table(table, schema=None) as batch_op:
            batch_op.create_index(index, ['expires_at'], unique=False)


def _downgrade_revoked_sessions() -> None:
    table = 'revoked_sessions'
    index = 'ix_revoked_sessions_expires_at'
    if table_exists(table):
        if _revoked_sessions_index_exists(table, index):
            with op.batch_alter_table(table, schema=None) as batch_op:
                batch_op.drop_index(index)
        op.drop_table(table)


def _upgrade_metrics_config() -> None:
    if table_exists(METRICS_CONFIGS):
        return
    op.create_table(
        METRICS_CONFIGS,
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('config', sa.JSON(), nullable=False),
        sa.Column('updated_at', gpustack.schemas.common.UTCDateTime(), nullable=False),
        sa.PrimaryKeyConstraint('id'),
    )


def _downgrade_metrics_config() -> None:
    if table_exists(METRICS_CONFIGS):
        op.drop_table(METRICS_CONFIGS)
