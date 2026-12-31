"""Unit and integration tests for gpustack.server.worker_derived_cache."""

import asyncio
from types import SimpleNamespace
from typing import Tuple
from unittest.mock import patch

import pytest
from sqlalchemy import event as sa_event
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import AsyncAdaptedQueuePool
from sqlmodel import SQLModel, select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.tenant import TenantContext, tenant_cache_scope
from gpustack.schemas.clusters import Cluster
from gpustack.schemas.principals import PrincipalType
from gpustack.schemas.workers import Worker, WorkerStateEnum
from gpustack.server.bus import Event, EventType
from gpustack.server.worker_derived_cache import (
    SingleflightLockPool,
    WorkerDerivedCache,
    bump_worker_cache_version,
)


async def _wal_sqlite_engine(tmp_path, *, pool_size: int = 5):
    db_file = tmp_path / "worker_derived_cache.db"
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{db_file}",
        connect_args={"isolation_level": None},
        poolclass=AsyncAdaptedQueuePool,
        pool_size=pool_size,
        max_overflow=0,
        # Keep well above event loop pauses (e.g. a full GC late in a large test
        # session), which also expire waiting checkouts. A deadlock never resolves.
        pool_timeout=10,
    )

    @sa_event.listens_for(engine.sync_engine, "connect")
    def _on_connect(dbapi_conn, _rec):
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL")
        cur.close()

    @sa_event.listens_for(engine.sync_engine, "begin")
    def _on_begin(conn):
        conn.exec_driver_sql("BEGIN")

    async with engine.begin() as conn:
        await conn.run_sync(
            SQLModel.metadata.create_all,
            tables=[Cluster.__table__, Worker.__table__],
        )
    factory = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    return engine, factory


@pytest.mark.asyncio
@pytest.mark.parametrize("fake_dialect", ["postgresql", "sqlite"])
async def test_singleflight_coalesces_and_releases_pool_connections(
    tmp_path, fake_dialect
):
    """Concurrent cold-cache requests coalesce into one load and release their
    read transaction before queueing on the lock across all dialects."""
    engine, factory = await _wal_sqlite_engine(tmp_path, pool_size=2)
    cache: WorkerDerivedCache[int, str] = WorkerDerivedCache(
        ttl=10.0, register_hooks=False
    )
    load_calls = 0

    try:

        async def _run():
            nonlocal load_calls
            async with factory() as s:
                # Start a read transaction before hitting the cache.
                await s.exec(select(Cluster))

                async def _loader():
                    nonlocal load_calls
                    load_calls += 1
                    # Simulate a loader that also needs a second connection.
                    async with factory() as inner:
                        await inner.exec(select(Cluster))
                    await asyncio.sleep(0.05)
                    return f"val-{fake_dialect}", True

                return await cache.get_or_load(
                    s, 1, _loader, allow_commit=True, singleflight=True
                )

        with patch(
            "gpustack.server.worker_derived_cache.session_dialect_name",
            return_value=fake_dialect,
        ):
            results = await asyncio.gather(*[_run() for _ in range(10)])

        assert results == [f"val-{fake_dialect}"] * 10
        assert load_calls == 1
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_snapshot_version_guard_blocks_stale_writes(tmp_path):
    """A worker event during a load or an open transaction with allow_commit=False
    prevents writing a potentially stale value into the cache."""
    engine, factory = await _wal_sqlite_engine(tmp_path)
    cache: WorkerDerivedCache[int, int] = WorkerDerivedCache(
        ttl=10.0, register_hooks=False
    )
    try:
        # 1) Open transaction with allow_commit=False on SQLite/MySQL skips caching.
        async with factory() as s:
            await s.exec(select(Cluster))
            val = await cache.get_or_load(
                s,
                1,
                lambda: asyncio.sleep(0, result=(42, True)),
                allow_commit=False,
                singleflight=False,
            )
            assert val == 42
            assert 1 not in cache.entries

        # 2) Worker version bump mid-load prevents storing stale result.
        async with factory() as s:

            async def _load_with_bump():
                bump_worker_cache_version(None)
                return 99, True

            val = await cache.get_or_load(s, 2, _load_with_bump, allow_commit=True)
            assert val == 99
            assert 2 not in cache.entries

        # 3) Local topic invalidation mid-load also blocks storing stale result.
        async with factory() as s:

            async def _load_with_local_inv():
                cache.invalidate(3)
                return 77, True

            val = await cache.get_or_load(s, 3, _load_with_local_inv, allow_commit=True)
            assert val == 77
            assert 3 not in cache.entries
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_eviction_validator_dynamic_ttl_and_cluster_invalidation(tmp_path):
    engine, factory = await _wal_sqlite_engine(tmp_path)
    cache: WorkerDerivedCache[Tuple[int, str], Tuple[int, str]] = WorkerDerivedCache(
        ttl=lambda val: 10.0 if val[0] >= 2 else 0.01,
        max_entries=2,
        cluster_id_matcher=lambda key, cid: key[0] == cid,
        register_hooks=False,
    )
    try:
        cache.set((1, "a"), (2, "v1"), now=100.0)
        cache.set((2, "b"), (2, "v2"), now=101.0)
        # Adding a third key evicts oldest ((1, "a")).
        cache.set((3, "c"), (2, "v3"), now=102.0)
        assert (1, "a") not in cache.entries
        assert (2, "b") in cache.entries
        assert (3, "c") in cache.entries

        # Validator mismatch forces cache miss.
        assert cache.get((2, "b"), now=103.0, validator=lambda v: v[1] == "v2") == (
            2,
            "v2",
        )
        assert cache.get((2, "b"), now=103.0, validator=lambda v: v[1] == "v9") is None

        # Cluster-scoped event evicts only cluster 2.
        ev_c2 = Event(
            type=EventType.UPDATED,
            data=SimpleNamespace(cluster_id=2),
            changed_fields={"state": WorkerStateEnum.READY},
        )
        cache.on_event(ev_c2)
        assert (2, "b") not in cache.entries
        assert (3, "c") in cache.entries

        # cluster_id change evicts all clusters.
        ev_move = Event(
            type=EventType.UPDATED,
            data=SimpleNamespace(cluster_id=3),
            changed_fields={"cluster_id": 4},
        )
        cache.on_event(ev_move)
        assert not cache.entries
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_singleflight_lock_pool_prunes_unlocked_entries():
    pool = SingleflightLockPool(max_locks=2)
    l1 = pool.get("k1")
    l2 = pool.get("k2")
    assert pool.get("k1") is l1
    async with l1:
        l3 = pool.get("k3")
        assert l3 is not l2
        # Locked entry l1 is retained; unlocked entry l2 was pruned.
        assert pool.get("k1") is l1
        assert pool.get("k2") is not l2


def test_tenant_cache_scope_distinguishes_callers():
    admin_all = TenantContext(
        user=SimpleNamespace(id=1, kind=PrincipalType.USER),
        is_platform_admin=True,
        current_principal_id=None,
        org_role=None,
    )
    admin_org = TenantContext(
        user=SimpleNamespace(id=1, kind=PrincipalType.USER),
        is_platform_admin=True,
        current_principal_id=10,
        org_role=None,
    )
    org_user = TenantContext(
        user=SimpleNamespace(id=2, kind=PrincipalType.USER),
        is_platform_admin=False,
        current_principal_id=10,
        org_role=None,
    )
    sys_cluster = TenantContext(
        user=SimpleNamespace(id=3, kind=PrincipalType.SYSTEM),
        is_platform_admin=False,
        current_principal_id=None,
        org_role=None,
        scoped_cluster_id=5,
        scoped_cluster_owner_id=10,
    )
    scopes = [
        tenant_cache_scope(None),
        tenant_cache_scope(admin_all),
        tenant_cache_scope(admin_org),
        tenant_cache_scope(org_user),
        tenant_cache_scope(sys_cluster),
    ]
    # admin_org and org_user share the exact same org-10 read visibility, while
    # admin_all, sys_cluster, and None are all distinct.
    assert tenant_cache_scope(admin_org) == tenant_cache_scope(org_user)
    assert len(set(scopes)) == 4


@pytest.mark.asyncio
async def test_overview_worker_stats_preserves_postgresql_snapshot_transaction(
    tmp_path, monkeypatch
):
    """On PostgreSQL/openGauss, _load_overview_worker_stats must not commit the
    REPEATABLE READ snapshot opened by usage.begin_snapshot(session)."""
    from gpustack.schemas.clusters import ClusterProvider
    from gpustack.server import dashboard_overview

    engine, factory = await _wal_sqlite_engine(tmp_path)
    dashboard_overview.invalidate_overview_worker_stats_cache()
    monkeypatch.setattr(dashboard_overview, "_OVERVIEW_WORKER_STATS_CACHE_THRESHOLD", 0)
    try:
        async with factory() as s:
            s.add(
                Cluster(
                    id=1,
                    name="c1",
                    provider=ClusterProvider.Docker,
                    owner_principal_id=1,
                )
            )
            s.add(
                Worker(
                    id=1,
                    name="w-1",
                    hostname="h-1",
                    ip="10.0.0.1",
                    port=10150,
                    ifname="eth0",
                    token="tok-1",
                    worker_uuid="uuid-1",
                    cluster_id=1,
                    owner_principal_id=1,
                    state=WorkerStateEnum.READY,
                )
            )
            await s.commit()

        async with factory() as s:
            await s.exec(select(Cluster))
            assert s.in_transaction() is True
            with (
                patch(
                    "gpustack.server.worker_derived_cache.session_dialect_name",
                    return_value="postgresql",
                ),
                patch(
                    "gpustack.server.dashboard_overview.session_dialect_name",
                    return_value="postgresql",
                ),
                patch.object(s, "commit", wraps=s.commit) as commit_spy,
            ):
                stats = await dashboard_overview._load_overview_worker_stats(s, None)

            assert commit_spy.await_count == 0
            assert s.in_transaction() is True
            assert stats.worker_group.total == 1
            assert None in dashboard_overview._OVERVIEW_WORKER_STATS_TTL_CACHE
    finally:
        dashboard_overview.invalidate_overview_worker_stats_cache()
        await engine.dispose()
