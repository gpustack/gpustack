"""Database changes for v2.4.0.

Revision ID: e3a6148c0b25
Revises: f8c4a291bd65
Create Date: 2026-12-01 01:00:00.000000

Downgrade removes the v2.4-only deployment, adapter, runner artifact and
benchmark image state. The Motor and runner columns accepted by the upgrade
were inputs from interim v2.4 builds and are absent from the v2.3 schema.
Their data is consolidated on upgrade and is discarded on downgrade.
"""

from alembic import op
import sqlalchemy as sa

from gpustack.migrations.utils import column_exists, table_exists

revision = 'e3a6148c0b25'
down_revision = 'f8c4a291bd65'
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


def _mark_legacy_pd_deployments() -> None:
    if not table_exists('models') or not column_exists('models', 'disaggregation'):
        return
    models = sa.table(
        'models',
        sa.column('id', sa.Integer()),
        sa.column('disaggregation', sa.JSON()),
        sa.column('pd_revision_state', _JSON),
    )
    connection = op.get_bind()
    query = sa.select(models).where(models.c.disaggregation.is_not(None))
    statement = (
        models.update()
        .where(models.c.id == sa.bindparam('row_id'))
        .values(pd_revision_state=sa.bindparam('new_pd_state'))
    )
    for batch in _batches(connection, query, models.c.id):
        updates = []
        for row in batch:
            config = row['disaggregation']
            if isinstance(config, dict) and config.get('mode') and not row['pd_revision_state']:
                updates.append(
                    {'row_id': row['id'], 'new_pd_state': {'legacy_review_required': True}}
                )
        if updates:
            connection.execute(statement, updates)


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


def upgrade() -> None:
    for table, name, column_type in _COLUMNS:
        if table_exists(table) and not column_exists(table, name):
            op.add_column(table, sa.Column(name, column_type, nullable=True))
    _mark_legacy_pd_deployments()
    _consolidate_runner_artifacts()
    _consolidate_motor_state()


def downgrade() -> None:
    for table, name, _ in reversed(_COLUMNS):
        if table_exists(table) and column_exists(table, name):
            op.drop_column(table, name)
