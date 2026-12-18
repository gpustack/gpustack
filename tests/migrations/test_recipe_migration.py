import importlib.util
from pathlib import Path
from unittest.mock import MagicMock

import pytest

RECIPE_DOCUMENT_COLUMNS = {
    "recipe_content",
    "recipe_content_hash",
    "recipe_remote_hash",
}


@pytest.fixture
def migration(monkeypatch):
    revisions = Path(__file__).resolve().parents[2] / "gpustack/migrations/versions"
    (path,) = revisions.glob("*_v2_4_0_database_changes.py")
    spec = importlib.util.spec_from_file_location("recipe_migration", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "op", MagicMock())
    return module


@pytest.mark.parametrize("has_catalog_sources", [False, True])
def test_the_recipe_tables_and_columns_are_reversible_and_repeatable(
    migration, monkeypatch, has_catalog_sources
):
    tables = (
        {"catalog_sources", "catalog_model_entries"} if has_catalog_sources else set()
    )
    monkeypatch.setattr(migration, "index_exists", lambda table, index: True)
    columns = set()
    monkeypatch.setattr(migration, "table_exists", lambda table: table in tables)
    monkeypatch.setattr(
        migration, "column_exists", lambda table, column: (table, column) in columns
    )
    migration.op.create_table.side_effect = lambda name, *_, **__: tables.add(name)

    def drop_table(name):
        # A table's columns go with it, as they do in each of the four
        # databases; a revision that adds a column to a table it created on
        # an earlier pass is still reversible.
        tables.remove(name)
        columns.difference_update({column for column in columns if column[0] == name})

    migration.op.drop_table.side_effect = drop_table
    migration.op.add_column.side_effect = lambda table, column: columns.add(
        (table, column.name)
    )
    migration.op.drop_column.side_effect = lambda table, column: columns.remove(
        (table, column)
    )

    migration.upgrade()
    migration.upgrade()
    assert "custom_recipes" in tables
    assert {c for t, c in columns if t == "catalog_sources"} == (
        RECIPE_DOCUMENT_COLUMNS if has_catalog_sources else set()
    )
    assert {c for t, c in columns if t == "catalog_model_entries"} == (
        {"payload_hash"} if has_catalog_sources else set()
    )
    created = [call.args[0] for call in migration.op.create_table.call_args_list]
    assert created.count("custom_recipes") == 1

    migration.downgrade()
    migration.downgrade()
    assert "custom_recipes" not in tables
    assert not columns
