"""Drop foreign keys OceanBase databases still carry on model_usages.

``model_usages`` is FK-less by design: a usage row keeps the raw ids of the
entities it is attributed to after they are deleted. Revision c4d7e8f9a0b1
drops the constraints it finds through SQLAlchemy reflection, which returns no
foreign keys on OceanBase, so those databases reach this point with all of them
in place. A usage row whose route, model or key was deleted before the flush is
then rejected, and it fails the whole batch it is written with.

This standalone revision ships in v2.3.x; later release bundles must retain it
and its parent to keep a single linear Alembic upgrade path from v2.3.x
databases to v2.4.0+.

Revision ID: d2f7b81c4e60
Revises: 4c8a91e2f30b
Create Date: 2026-12-24 10:00:00.000000
"""

from typing import Sequence, Union

from alembic import op

from gpustack.migrations.utils import foreign_key_names, table_exists

revision: str = 'd2f7b81c4e60'
down_revision: Union[str, None] = '4c8a91e2f30b'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_TABLE = 'model_usages'


def upgrade() -> None:
    # Reflection is reliable on the other dialects, so c4d7e8f9a0b1 already
    # left them without foreign keys.
    if op.get_bind().dialect.name != 'mysql' or not table_exists(_TABLE):
        return

    for name in foreign_key_names(_TABLE):
        op.drop_constraint(name, _TABLE, type_='foreignkey')


def downgrade() -> None:
    # Not reversible: usage rows may reference entities that no longer exist,
    # so the constraints cannot be added back. The parent revision's schema
    # does not include them either.
    pass
