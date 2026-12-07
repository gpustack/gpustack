"""v2.4.0 database changes.

Revision ID: b6e37a509d24
Revises: f8c4a291bd65
Create Date: 2026-11-26 10:00:00.000000
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import mysql
import sqlmodel

import gpustack
from gpustack.migrations.utils import column_exists, table_exists

revision: str = 'b6e37a509d24'
down_revision: Union[str, None] = 'f8c4a291bd65'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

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


def upgrade() -> None:
    if table_exists('inference_backends') and not column_exists('inference_backends', 'backend_family'):
        op.add_column('inference_backends', sa.Column('backend_family', sa.String(255), nullable=True))

    if not table_exists(CUSTOM_RECIPES):
        op.create_table(
            CUSTOM_RECIPES,
            sa.Column('created_at', gpustack.schemas.common.UTCDateTime(), nullable=False),
            sa.Column('updated_at', gpustack.schemas.common.UTCDateTime(), nullable=False),
            sa.Column('deleted_at', gpustack.schemas.common.UTCDateTime(), nullable=True),
            sa.Column('name', sqlmodel.sql.sqltypes.AutoString(), nullable=False),
            sa.Column('recipe', sa.JSON(), nullable=False),
            sa.Column('owner_principal_id', sa.Integer(), nullable=True),
            sa.Column('id', sa.Integer(), nullable=False),
            sa.ForeignKeyConstraint(
                ['owner_principal_id'], ['principals.id'], ondelete='CASCADE'
            ),
            sa.PrimaryKeyConstraint('id'),
            sa.UniqueConstraint(
                'name', 'owner_principal_id', name='uix_custom_recipes_name_per_owner'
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


def downgrade() -> None:
    if table_exists(CATALOG_MODEL_ENTRIES) and column_exists(CATALOG_MODEL_ENTRIES, PAYLOAD_HASH):
        op.drop_column(CATALOG_MODEL_ENTRIES, PAYLOAD_HASH)

    if table_exists(CUSTOM_RECIPES):
        op.drop_table(CUSTOM_RECIPES)

    if table_exists(CATALOG_SOURCES):
        for name in reversed(RECIPE_DOCUMENT_COLUMNS):
            if column_exists(CATALOG_SOURCES, name):
                op.drop_column(CATALOG_SOURCES, name)

    if table_exists('inference_backends') and column_exists('inference_backends', 'backend_family'):
        op.drop_column('inference_backends', 'backend_family')
