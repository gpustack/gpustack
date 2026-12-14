"""Narrow legacy model-restricted API keys from wildcard scope to inference-only.

The v2.2.0 migration backfilled every pre-existing API key with ``scope = ["*"]``,
granting platform management access even to keys that restricted
``allowed_model_names``. This data migration narrows wildcard-scoped keys that
specify a non-empty ``allowed_model_names`` list to ``["inference"]`` while
leaving unrestricted keys (and keys that explicitly carry ``"management"``)
untouched.

This standalone revision ships in v2.3.x. Later release bundles must retain
this revision and its parent to support upgrades from v2.3.x databases.

Revision ID: e7b3c9a14f20
Revises: 921586f4a09b
Create Date: 2026-12-14 10:00:00.000000
"""

import json
from typing import Any, List, Optional, Sequence, Union

from alembic import op
import sqlalchemy as sa

from gpustack.migrations.utils import column_exists, table_exists

revision: str = 'e7b3c9a14f20'
down_revision: Union[str, None] = '921586f4a09b'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_CHUNK_SIZE = 500


def _parse_json_list(value: Any) -> Optional[List[Any]]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (ValueError, TypeError):
            return None
    if isinstance(value, list):
        return value
    return None


def upgrade() -> None:
    if (
        not table_exists('api_keys')
        or not column_exists('api_keys', 'scope')
        or not column_exists('api_keys', 'allowed_model_names')
    ):
        return

    conn = op.get_bind()
    api_keys = sa.table(
        'api_keys',
        sa.column('id', sa.Integer()),
        sa.column('scope', sa.JSON()),
        sa.column('allowed_model_names', sa.JSON()),
    )
    rows = conn.execute(
        sa.select(
            api_keys.c.id,
            api_keys.c.scope,
            api_keys.c.allowed_model_names,
        ).where(api_keys.c.allowed_model_names.is_not(None))
    ).fetchall()

    ids_to_narrow: List[int] = []
    for row_id, raw_scope, raw_allowed_models in rows:
        allowed_models = _parse_json_list(raw_allowed_models)
        scopes = _parse_json_list(raw_scope)
        if (
            allowed_models
            and scopes
            and '*' in scopes
            and 'management' not in scopes
        ):
            ids_to_narrow.append(row_id)

    for start in range(0, len(ids_to_narrow), _CHUNK_SIZE):
        chunk = ids_to_narrow[start : start + _CHUNK_SIZE]
        conn.execute(
            sa.update(api_keys)
            .where(api_keys.c.id.in_(chunk))
            .values(scope=['inference'])
        )


def downgrade() -> None:
    # Irreversible data narrowing: once a row has scope=["inference"], it is
    # indistinguishable from keys that were created with inference-only scope.
    # ["inference"] is valid on all v2.2+ and v2.3+ releases.
    pass
