"""Migration diff guardrails catch released edits and undocumented no-op downgrades."""

import pytest

from hack.check_migrations import (
    check_released_immutability,
    validate_migration_source,
)


def test_released_immutability_blocks_modified_and_deleted_released_files():
    released = {
        "gpustack/migrations/versions/2026_10_30_1600-c8d3e6f1a902_v2_3_1_database_changes.py"
    }
    errors = check_released_immutability(
        [
            (
                "M",
                "gpustack/migrations/versions/2026_10_30_1600-c8d3e6f1a902_v2_3_1_database_changes.py",
            ),
            (
                "A",
                "gpustack/migrations/versions/2026_12_15_0100-111111111111_new_change.py",
            ),
        ],
        released,
        "v2.3.1",
    )
    assert len(errors) == 1
    assert "v2.3.1" in errors[0]


@pytest.mark.parametrize("body", ["pass", "return", "return None", "..."])
def test_validate_migration_source_flags_undocumented_noop_downgrades(body):
    source = f"""
def upgrade() -> None:
    pass

def downgrade() -> None:
    {body}
"""
    errors = validate_migration_source("rev.py", source)
    assert any("no-op" in err for err in errors)


def test_validate_migration_source_flags_missing_downgrade():
    source = """
def upgrade() -> None:
    pass
"""
    errors = validate_migration_source("rev.py", source)
    assert any("missing downgrade()" in err for err in errors)


@pytest.mark.parametrize(
    "downgrade_body",
    [
        "# Irreversible data backfill.\n    pass",
        '"""Irreversible data backfill."""\n    pass',
        'op.drop_column("models", "foo")',
    ],
)
def test_validate_migration_source_accepts_real_or_documented_downgrades(
    downgrade_body,
):
    source = f"""
from alembic import op

def upgrade() -> None:
    pass

def downgrade() -> None:
    {downgrade_body}
"""
    assert validate_migration_source("rev.py", source) == []
