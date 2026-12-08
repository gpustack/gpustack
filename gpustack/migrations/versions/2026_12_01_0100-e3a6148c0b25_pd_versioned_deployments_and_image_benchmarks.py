"""Database changes for v2.4.0.

Revision ID: e3a6148c0b25
Revises: b6e37a509d24
Create Date: 2026-12-01 01:00:00.000000

Adds the v2.4.0 deployment, adapter, runner artifact, benchmark image columns,
and standalone PD router image source tables (``router_image_sources`` and
``router_override_entries``).

Downgrade removes the v2.4-only deployment, adapter, runner artifact, router
image source, and benchmark image state. The Motor and runner columns accepted
by the upgrade were inputs from interim v2.4 builds and are absent from the
v2.3 schema. Their data is consolidated on upgrade and is discarded on
downgrade.
"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import mysql
import sqlmodel

import gpustack
from gpustack.migrations.utils import column_exists, index_exists, table_exists

revision = 'e3a6148c0b25'
down_revision = 'b6e37a509d24'
branch_labels = None
depends_on = None

_JSON = sa.JSON(none_as_null=True)
_COLUMNS = (
    ('model_revisions', 'plan', _JSON),
    ('models', 'pd_revision_state', _JSON),
    ('model_instances', 'pd_revision_id', sa.Integer()),
    ('model_instances', 'adapter_state', _JSON),
    ('runner_override_entries', 'artifact', _JSON),
    ('benchmarks', 'dataset_image', _JSON),
)

_RUNNER_LEGACY_COLUMNS = (
    ('image_manifest_digest', 'manifest_digest', sa.String(71)),
    ('image_index_digest', 'index_digest', sa.String(71)),
    ('dependency_probe', 'dependency_probe', _JSON),
    ('bundles', 'router_entrypoints', _JSON),
)


def _batches(connection, query, identifier):
    query = query.order_by(identifier).limit(500)
    batch = connection.execute(query).mappings().all()
    while batch:
        yield batch
        batch = connection.execute(
            query.where(identifier > batch[-1]['id'])
        ).mappings().all()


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
    table = 'runner_override_entries'
    if not table_exists(table):
        return
    legacy = tuple(column for column in _RUNNER_LEGACY_COLUMNS if column_exists(table, column[0]))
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
            artifact = {key: row[name] for name, key, _ in legacy if row[name] is not None}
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
                    {'row_id': row['id'], 'new_state': {'motor_v1': legacy, **(current or {})}}
                )
        if updates:
            connection.execute(statement, updates)
    op.drop_column(table, 'motor_membership_state')


def _create_router_source_tables() -> None:
    if not table_exists('router_override_entries'):
        op.create_table(
            'router_override_entries',
            sa.Column(
                'created_at', gpustack.schemas.common.UTCDateTime(), nullable=False
            ),
            sa.Column(
                'updated_at', gpustack.schemas.common.UTCDateTime(), nullable=False
            ),
            sa.Column(
                'deleted_at', gpustack.schemas.common.UTCDateTime(), nullable=True
            ),
            sa.Column('service', sqlmodel.sql.sqltypes.AutoString(), nullable=False),
            sa.Column(
                'service_version', sqlmodel.sql.sqltypes.AutoString(), nullable=False
            ),
            sa.Column('variant', sqlmodel.sql.sqltypes.AutoString(), nullable=False),
            sa.Column('platform', sqlmodel.sql.sqltypes.AutoString(), nullable=False),
            sa.Column('docker_image', sa.Text(), nullable=False),
            sa.Column('deprecated', sa.Boolean(), nullable=False),
            sa.Column('artifact', _JSON, nullable=True),
            sa.Column(
                'source_name', sqlmodel.sql.sqltypes.AutoString(), nullable=False
            ),
            sa.Column(
                'source_type', sqlmodel.sql.sqltypes.AutoString(), nullable=False
            ),
            sa.Column('owner_principal_id', sa.Integer(), nullable=True),
            sa.Column('id', sa.Integer(), nullable=False),
            sa.PrimaryKeyConstraint('id'),
        )
    if not index_exists(
        'router_override_entries', 'ix_router_override_entries_service'
    ):
        with op.batch_alter_table('router_override_entries', schema=None) as batch_op:
            batch_op.create_index(
                batch_op.f('ix_router_override_entries_service'),
                ['service'],
                unique=False,
            )

    if not table_exists('router_image_sources'):
        op.create_table(
            'router_image_sources',
            sa.Column(
                'created_at', gpustack.schemas.common.UTCDateTime(), nullable=False
            ),
            sa.Column(
                'updated_at', gpustack.schemas.common.UTCDateTime(), nullable=False
            ),
            sa.Column(
                'deleted_at', gpustack.schemas.common.UTCDateTime(), nullable=True
            ),
            sa.Column('name', sqlmodel.sql.sqltypes.AutoString(), nullable=False),
            sa.Column(
                'source_type', sqlmodel.sql.sqltypes.AutoString(), nullable=False
            ),
            sa.Column(
                'content',
                sa.Text().with_variant(mysql.LONGTEXT(), 'mysql'),
                nullable=True,
            ),
            sa.Column('url', sqlmodel.sql.sqltypes.AutoString(), nullable=True),
            sa.Column(
                'content_hash', sqlmodel.sql.sqltypes.AutoString(), nullable=True
            ),
            sa.Column(
                'remote_hash', sqlmodel.sql.sqltypes.AutoString(), nullable=True
            ),
            sa.Column('enabled', sa.Boolean(), nullable=False),
            sa.Column('auto_update_hours', sa.Integer(), nullable=False),
            sa.Column('owner_principal_id', sa.Integer(), nullable=True),
            sa.Column('id', sa.Integer(), nullable=False),
            sa.PrimaryKeyConstraint('id'),
        )
    if not index_exists('router_image_sources', 'ix_router_image_sources_name'):
        with op.batch_alter_table('router_image_sources', schema=None) as batch_op:
            batch_op.create_index(
                batch_op.f('ix_router_image_sources_name'),
                ['name'],
                unique=True,
            )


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


def upgrade() -> None:
    for table, name, column_type in _COLUMNS:
        if table_exists(table) and not column_exists(table, name):
            op.add_column(table, sa.Column(name, column_type, nullable=True))
    _consolidate_runner_artifacts()
    _consolidate_motor_state()
    _create_router_source_tables()


def downgrade() -> None:
    _drop_router_source_tables()
    for table, name, _ in reversed(_COLUMNS):
        if table_exists(table) and column_exists(table, name):
            op.drop_column(table, name)
