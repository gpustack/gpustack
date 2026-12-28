"""The v2.4.0 bundle moves LoRA child routes into their deployment's Org."""

import importlib.util
from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations

# Match by revision id rather than file name so timestamp renames do not break the test.
_PATH = next(
    (Path(__file__).resolve().parents[2] / "gpustack/migrations/versions").glob(
        "*b6e37a509d24*.py"
    )
)
_spec = importlib.util.spec_from_file_location("v2_4_0_database_changes", _PATH)
migration = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(migration)

PLATFORM, ORG_A = 1, 2

# (id, name, created_model_id, owner_principal_id, deleted_at)
_ROUTES = [
    (10, "qwen3", 1, ORG_A, None),
    (11, "qwen3:adapter1", 1, PLATFORM, None),
    (12, "qwen3:foreign", 1, PLATFORM, None),
    (13, "qwen3:taken", 1, PLATFORM, None),
    (14, "qwen3:taken", None, ORG_A, None),
    (15, "qwen3:gone", 1, PLATFORM, "2026-01-01 00:00:00"),
    (16, "renamed", 1, PLATFORM, None),
    (17, "llama:adapter1", 2, PLATFORM, None),
]
# (route_id, model_id)
_TARGETS = [(10, 1), (11, 1), (12, 1), (12, 3), (13, 1), (15, 1), (16, 1), (17, 2)]
_EXPECTED_OWNERS = {
    10: ORG_A,  # the deployment's own route
    11: ORG_A,  # moved
    12: PLATFORM,  # also targets another deployment
    13: PLATFORM,  # the Org already holds the name
    14: ORG_A,
    15: PLATFORM,  # soft-deleted
    16: PLATFORM,  # not named as an adapter of its deployment
    17: PLATFORM,  # platform deployment, already in its Org
}


@pytest.fixture
def connection(tmp_path, monkeypatch):
    engine = sa.create_engine(f"sqlite:///{tmp_path / 'gpustack.db'}")
    with engine.begin() as conn:
        conn.execute(
            sa.text(
                "CREATE TABLE models (id INTEGER PRIMARY KEY, name VARCHAR, "
                "owner_principal_id INTEGER NOT NULL)"
            )
        )
        conn.execute(
            sa.text(
                "CREATE TABLE model_routes (id INTEGER PRIMARY KEY, name VARCHAR, "
                "created_model_id INTEGER, owner_principal_id INTEGER NOT NULL, "
                "deleted_at DATETIME)"
            )
        )
        conn.execute(
            sa.text(
                "CREATE TABLE model_route_targets (id INTEGER PRIMARY KEY, "
                "route_id INTEGER, model_id INTEGER, deleted_at DATETIME)"
            )
        )
        conn.execute(
            sa.text(
                "INSERT INTO models (id, name, owner_principal_id) "
                "VALUES (:id, :name, :owner)"
            ),
            [
                {"id": 1, "name": "qwen3", "owner": ORG_A},
                {"id": 2, "name": "llama", "owner": PLATFORM},
                {"id": 3, "name": "other", "owner": ORG_A},
            ],
        )
        conn.execute(
            sa.text(
                "INSERT INTO model_routes "
                "(id, name, created_model_id, owner_principal_id, deleted_at) "
                "VALUES (:id, :name, :created_model_id, :owner, :deleted_at)"
            ),
            [
                dict(zip(("id", "name", "created_model_id", "owner", "deleted_at"), r))
                for r in _ROUTES
            ],
        )
        conn.execute(
            sa.text(
                "INSERT INTO model_route_targets (route_id, model_id) "
                "VALUES (:route_id, :model_id)"
            ),
            [{"route_id": r, "model_id": m} for r, m in _TARGETS],
        )

    connection = engine.connect()
    monkeypatch.setattr(
        migration, "op", Operations(MigrationContext.configure(connection))
    )
    # alembic's helpers go through the module-level proxy, which is not
    # active outside a migration run, so existence is read back directly.
    monkeypatch.setattr(
        migration,
        "table_exists",
        lambda name: name in sa.inspect(connection).get_table_names(),
    )
    monkeypatch.setattr(
        migration,
        "index_exists",
        lambda table, name: any(
            index["name"] == name for index in sa.inspect(connection).get_indexes(table)
        ),
    )
    monkeypatch.setattr(
        migration,
        "column_exists",
        lambda table, column: column
        in {c["name"] for c in sa.inspect(connection).get_columns(table)},
    )
    yield connection
    connection.close()


def _owners(connection):
    rows = connection.execute(
        sa.text("SELECT id, owner_principal_id FROM model_routes")
    ).fetchall()
    return dict(rows)


def test_upgrade_moves_only_unambiguous_lora_routes(connection):
    migration.upgrade()
    connection.commit()

    assert _owners(connection) == _EXPECTED_OWNERS


def test_upgrade_twice_is_idempotent(connection):
    migration.upgrade()
    connection.commit()
    migration.upgrade()
    connection.commit()

    assert _owners(connection) == _EXPECTED_OWNERS
