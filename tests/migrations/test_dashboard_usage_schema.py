import importlib.util
from pathlib import Path
from types import SimpleNamespace

import sqlalchemy as sa
from sqlalchemy.dialects import mysql, postgresql


def _load_migration():
    path = (
        Path(__file__).resolve().parents[2]
        / 'gpustack/migrations/versions/2026_11_26_1000-b6e37a509d24_v2_4_0_database_changes.py'
    )
    spec = importlib.util.spec_from_file_location('dashboard_migration', path)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    return migration


def test_dashboard_schema_upgrade_and_downgrade_are_retryable(monkeypatch):
    migration = _load_migration()
    tables = ('model_usages', 'model_usage_details', 'model_usage_details_archive')
    columns = {name: {'consumer_principal_id', 'date', 'model_id'} for name in tables}
    columns['model_usages'].add('request_count')
    columns['model_usage_details'].add('cluster_id')
    columns['model_usage_details_archive'].add('cluster_id')
    indexes = {name: set() for name in tables}
    added = []

    def add_column(name, column):
        assert column.name not in columns[name]
        for dialect in (postgresql.dialect(), mysql.dialect()):
            assert str(column.type.compile(dialect=dialect))
        columns[name].add(column.name)
        added.append((name, column.name))

    monkeypatch.setattr(migration, 'table_exists', lambda name: name in columns)
    monkeypatch.setattr(
        migration, 'column_exists', lambda name, column: column in columns[name]
    )
    monkeypatch.setattr(
        migration, 'index_exists', lambda name, index: index in indexes[name]
    )
    monkeypatch.setattr(
        migration,
        'op',
        SimpleNamespace(
            add_column=add_column,
            drop_column=lambda name, column: columns[name].remove(column),
            create_index=lambda index, name, keys: indexes[name].add(index),
            drop_index=lambda index, table_name: indexes[table_name].remove(index),
            get_bind=lambda: None,
        ),
    )
    migration._upgrade_dashboard_usage()
    first = list(added)
    migration._upgrade_dashboard_usage()
    assert added == first
    assert len(added) == 7
    assert all(len(indexes[name]) == 1 for name in tables)
    migration._downgrade_dashboard_usage()
    migration._downgrade_dashboard_usage()
    assert 'cluster_id' not in columns['model_usages']
    assert 'cluster_id' in columns['model_usage_details']
    assert not any(indexes.values())


def test_dashboard_cluster_id_backfill_checks_combined_detail_coverage(monkeypatch):
    migration = _load_migration()
    engine = sa.create_engine('sqlite://')
    with engine.begin() as conn:
        conn.execute(
            sa.text('CREATE TABLE models (id INTEGER PRIMARY KEY, cluster_id INTEGER)')
        )
        for name in (
            'model_usages',
            'model_usage_details',
            'model_usage_details_archive',
        ):
            conn.execute(
                sa.text(
                    f'CREATE TABLE {name} ('
                    'id INTEGER PRIMARY KEY, date TEXT, '
                    'model_id INTEGER, cluster_id INTEGER, request_count INTEGER)'
                )
            )
        # Model 1 moved from cluster 10 to cluster 20; backfill must honor details (10).
        conn.execute(sa.text('INSERT INTO models VALUES (1, 20)'))
        conn.execute(
            sa.text(
                """
                INSERT INTO model_usages VALUES
                    (1, '2026-10-20', 1, NULL, 100),
                    (2, '2026-10-20', 2, NULL, 50),
                    (3, '2026-10-20', 3, NULL, 100),
                    (4, '2026-10-20', 4, NULL, 100),
                    (5, '2026-10-20', 1, 99, 5),
                    (6, '2026-10-20', NULL, NULL, 10)
                """
            )
        )
        conn.execute(
            sa.text(
                """
                INSERT INTO model_usage_details VALUES
                    (1, '2026-10-20', 1, 10, 100),
                    (2, '2026-10-20', 2, 10, 25),
                    (3, '2026-10-20', 3, 30, 60),
                    (4, '2026-10-20', 4, 40, 40)
                """
            )
        )
        conn.execute(
            sa.text(
                """
                INSERT INTO model_usage_details_archive VALUES
                    (1, '2026-10-20', 2, 20, 25),
                    (2, '2026-10-20', 4, 40, 60)
                """
            )
        )

        tables = {
            'models': {'id', 'cluster_id'},
            'model_usages': {'id', 'date', 'model_id', 'cluster_id', 'request_count'},
            'model_usage_details': {
                'id',
                'date',
                'model_id',
                'cluster_id',
                'request_count',
            },
            'model_usage_details_archive': {
                'id',
                'date',
                'model_id',
                'cluster_id',
                'request_count',
            },
        }
        monkeypatch.setattr(migration, 'table_exists', lambda name: name in tables)
        monkeypatch.setattr(
            migration, 'column_exists', lambda name, col: col in tables.get(name, set())
        )
        monkeypatch.setattr(migration, 'op', SimpleNamespace(get_bind=lambda: conn))

        migration._backfill_model_usage_cluster_id()
        migration._backfill_model_usage_cluster_id()

        rows = dict(
            conn.execute(
                sa.text('SELECT id, cluster_id FROM model_usages ORDER BY id')
            ).all()
        )
        assert rows == {
            1: None,  # Total rollup 105 (row 1 + row 5), details cover 100 -> incomplete
            2: None,  # Conflicting hot (10) vs archive (20) cluster_ids remain NULL
            3: None,  # Incomplete coverage (60 < 100) remains NULL
            4: 40,  # Combined hot (40) + archive (60) == 100 on unique cluster 40
            5: 99,  # Existing cluster_id preserved
            6: None,  # External model usage without model_id remains NULL
        }

        # When model 1 moved from 10 -> 20 and details cover all 100 requests on a day,
        # backfill assigns 10 (detail cluster) rather than 20 (live model cluster).
        conn.execute(
            sa.text("INSERT INTO model_usages VALUES (7, '2026-10-19', 1, NULL, 100)")
        )
        conn.execute(
            sa.text(
                "INSERT INTO model_usage_details VALUES (5, '2026-10-19', 1, 10, 100)"
            )
        )
        migration._backfill_model_usage_cluster_id()
        moved_cluster = conn.execute(
            sa.text('SELECT cluster_id FROM model_usages WHERE id = 7')
        ).scalar_one()
        assert moved_cluster == 10
