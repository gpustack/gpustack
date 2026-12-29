import asyncio
import datetime
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy import inspect as sa_inspect
from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import SQLModel
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.mixins.active_record import _REPLAY_INDEX_CACHE
from gpustack.schemas.common import (
    PreSerializedJSON,
    has_non_finite_float,
    pydantic_column_type,
)
from gpustack.schemas.workers import (
    CPUInfo,
    GPUCoreInfo,
    GPUDeviceStatus,
    Maintenance,
    MemoryInfo,
    UptimeInfo,
    Worker,
    WorkerStateEnum,
    WorkerStatus,
)
from gpustack.server import cache as cache_mod
from gpustack.server import worker_status_buffer as buffer_mod
from gpustack.server.bus import (
    WORKER_STATUS_TOPIC,
    Event,
    EventBus,
    EventType,
    event_bus,
)
from gpustack.server.cluster_load import (
    get_worker_status_snapshot,
    has_warm_worker_cache,
    invalidate_worker_status_snapshot,
    parse_raw_labels,
    parse_raw_maintenance,
    parse_raw_system_reserved,
    record_worker_status_snapshot,
    resolve_worker_statuses,
)
from gpustack.server.services import WorkerService


def _sample_status(power_used: float = 120.0, util: float = 15.0) -> WorkerStatus:
    return WorkerStatus(
        cpu=CPUInfo(total=32, utilization_rate=util),
        memory=MemoryInfo(
            total=256 * 1024**3, used=16 * 1024**3, utilization_rate=6.25
        ),
        gpu_devices=[
            GPUDeviceStatus(
                index=0,
                name="NVIDIA H100",
                type="cuda",
                vendor="nvidia",
                compute_capability="9.0",
                arch_family="Hopper",
                power_used=power_used,
                temperature=42.0,
                core=GPUCoreInfo(total=132, utilization_rate=util),
                memory=MemoryInfo(
                    total=80 * 1024**3,
                    used=4 * 1024**3,
                    utilization_rate=5.0,
                    allocated=0,
                ),
            )
        ],
    )


def test_preserialized_json_and_direct_pydantic_bind_processor():
    col_type = pydantic_column_type(WorkerStatus)()
    pg_proc = col_type.bind_processor(postgresql.dialect())
    sq_proc = col_type.bind_processor(sqlite.dialect())

    status = _sample_status()
    raw = status.model_dump_json(by_alias=True)
    wrapped = PreSerializedJSON(raw)

    assert pg_proc(wrapped) == raw
    assert sq_proc(wrapped) == raw
    assert json.loads(pg_proc(status)) == json.loads(raw)
    assert pg_proc(None) == "null"

    # Non-finite floats must be rejected instead of coerced to JSON null.
    nan_status = WorkerStatus(uptime=UptimeInfo(uptime=float("nan"), boot_time="t"))
    assert has_non_finite_float(nan_status) is True
    with pytest.raises(ValueError, match="not JSON compliant"):
        pg_proc(nan_status)
    with pytest.raises(ValueError, match="not JSON compliant"):
        sq_proc(nan_status)


@pytest.mark.asyncio
async def test_fast_memory_cache_helpers_jitter_and_clear_hooks():
    cleared = []
    cache_mod.register_cache_clear_hook(lambda: cleared.append(True))
    await cache_mod.cache.clear()
    assert cleared == [True]

    try:
        worker = Worker(
            id=501,
            name="w-501",
            ip="10.0.0.1",
            cluster_id=1,
            state=WorkerStateEnum.READY,
            status=_sample_status(),
        )
        assert cache_mod.set_cache_by_key_sync(
            WorkerService.get_by_id, 501, value=worker, ttl=60
        )
        assert cache_mod.has_cached_instance_of(Worker) is True
        assert cache_mod.get_cache_by_key_sync(WorkerService.get_by_id, 501) is worker

        fast_dict, prefix, suffix = cache_mod.fast_memory_cache_dict_and_affixes(
            WorkerService.get_by_id
        )
        assert fast_dict is not None
        assert fast_dict.get(f"{prefix}501{suffix}") is worker

        # Eviction always bumps the key version even when absent so concurrent
        # in-flight reads cannot store stale data after back-to-back evictions.
        version_before = cache_mod._cache_version_seq
        assert cache_mod._fast_delete_memory_cache_key("nonexistent-key") is True
        assert cache_mod._cache_version_seq == version_before + 1

        # Jitter applies only to TTLs >= 60s and stays in [0.8 * ttl, ttl].
        assert cache_mod._jittered_ttl(15) == 15
        for _ in range(20):
            j = cache_mod._jittered_ttl(600)
            assert 480 <= j <= 600
    finally:
        await cache_mod.cache.clear()


def test_raw_column_parsers_fast_paths():
    maint = parse_raw_maintenance('{"enabled": false, "message": null}')
    assert maint is not None and maint.enabled is False
    assert parse_raw_maintenance("null") is None
    assert parse_raw_labels('{"rack": "r1"}') == {"rack": "r1"}
    assert parse_raw_labels("{}") == {}
    sr = parse_raw_system_reserved('{"ram": null, "vram": null}')
    assert sr is not None and sr.ram is None and sr.vram is None


@pytest.mark.asyncio
async def test_core_status_flush_fast_path_preserves_digests_and_snapshots():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)

    await cache_mod.cache.clear()
    try:
        now = datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0)
        initial_status = _sample_status(power_used=100.0, util=10.0)
        async with AsyncSession(engine, expire_on_commit=False) as session:
            w1 = Worker(
                id=1,
                name="w-ready",
                hostname="w-ready",
                ip="10.0.0.1",
                ifname="eth0",
                port=10150,
                metrics_port=10151,
                token="t1",
                worker_uuid="u1",
                cluster_id=1,
                state=WorkerStateEnum.READY,
                heartbeat_time=now,
                updated_at=now.replace(tzinfo=None),
                status=initial_status,
            )
            w2 = Worker(
                id=2,
                name="w-maint",
                hostname="w-maint",
                ip="10.0.0.2",
                ifname="eth0",
                port=10150,
                metrics_port=10151,
                token="t2",
                worker_uuid="u2",
                cluster_id=1,
                state=WorkerStateEnum.MAINTENANCE,
                maintenance=Maintenance(enabled=True, message="drain"),
                heartbeat_time=now,
                updated_at=now.replace(tzinfo=None),
                status=initial_status,
            )
            session.add_all([w1, w2])
            await session.commit()

        # Warm w1 in WorkerService.get_by_id with a memoized evaluation digest,
        # and also populate secondary worker caches that ORM batch_update clears.
        async with AsyncSession(engine, expire_on_commit=False) as session:
            warm_w1 = await WorkerService(session).get_by_id(1)
        assert warm_w1 is not None
        warm_w1.__dict__["_eval_key_digest"] = "digest-v1"
        warm_w1.__dict__["_identity_json_bytes"] = b'{"id":1}'
        cache_mod.set_cache_by_key_sync(
            WorkerService.get_by_id, 1, value=warm_w1, ttl=65
        )
        cache_mod.set_cache_by_key_sync(
            WorkerService.get_by_name, "w-ready", value=warm_w1, ttl=65
        )
        cache_mod.set_cache_by_key_sync(
            WorkerService.get_by_cluster_id_name, 1, "w-ready", value=warm_w1, ttl=65
        )
        cached_all_key = cache_mod.class_key("cached_all")(None, Worker)
        cache_mod.set_cache_by_key_sync(_key=cached_all_key, value=[warm_w1], ttl=65)
        _REPLAY_INDEX_CACHE[(Worker, "cluster_id")] = ([warm_w1], {1: [warm_w1]})

        next_status = _sample_status(power_used=250.0, util=85.0)
        reports = {
            1: {"status": next_status, "heartbeat_time": now},
            2: {"status": next_status, "heartbeat_time": now},
        }

        orm_fallback_ids = []
        orig_orm = buffer_mod._write_worker_status_orm

        async def _spy_orm(session, reps, worker_ids, flush_updated_at, **kwargs):
            orm_fallback_ids.extend(worker_ids)
            return await orig_orm(session, reps, worker_ids, flush_updated_at, **kwargs)

        with (
            patch.object(
                buffer_mod,
                "async_session",
                lambda: AsyncSession(engine, expire_on_commit=False),
            ),
            patch.object(buffer_mod, "_write_worker_status_orm", _spy_orm),
        ):
            await buffer_mod._write_worker_status(reports)

        # w1 took the Core UPDATE fast path; w2 (maintenance) fell back to ORM.
        assert orm_fallback_ids == [2]

        # Secondary worker caches were evicted locally by the Core fast path.
        assert (
            cache_mod.get_cache_by_key_sync(WorkerService.get_by_name, "w-ready")
            is None
        )
        assert (
            cache_mod.get_cache_by_key_sync(
                WorkerService.get_by_cluster_id_name, 1, "w-ready"
            )
            is None
        )
        assert cache_mod.get_cache_by_key_sync(_key=cached_all_key) is None
        assert (Worker, "cluster_id") not in _REPLAY_INDEX_CACHE

        cached_w1 = cache_mod.get_cache_by_key_sync(WorkerService.get_by_id, 1)
        assert cached_w1 is not None
        assert cached_w1.__dict__.get("_eval_key_digest") == "digest-v1"
        assert cached_w1.__dict__.get("_identity_json_bytes") == b'{"id":1}'
        assert "attrs" not in sa_inspect(cached_w1).__dict__

        # Immutable status snapshots were populated for both workers.
        snap_1 = get_worker_status_snapshot(1, cached_w1.updated_at, require_model=True)
        assert snap_1 is not None and snap_1[1] is next_status
        snap_2 = get_worker_status_snapshot(2, cached_w1.updated_at, require_model=True)
        assert snap_2 is not None
    finally:
        await cache_mod.cache.clear()
        await engine.dispose()


@pytest.mark.asyncio
async def test_resolve_worker_statuses_ha_snapshot_parity_and_invalidation():
    await cache_mod.cache.clear()
    try:
        ts_1 = datetime.datetime(2026, 12, 28, 12, 0, 0, tzinfo=datetime.timezone.utc)
        ts_2 = datetime.datetime(2026, 12, 28, 12, 0, 30, tzinfo=datetime.timezone.utc)
        status_1 = _sample_status()

        record_worker_status_snapshot(9101, ts_1, status_1)
        with patch(
            "gpustack.server.cluster_load.is_distributed_cache_enabled",
            return_value=True,
        ):
            assert has_warm_worker_cache() is True

        session = MagicMock()
        session.exec = AsyncMock()
        resolved = await resolve_worker_statuses(
            session, [(9101, ts_1.replace(tzinfo=None))]
        )
        assert resolved == {9101: status_1}
        session.exec.assert_not_awaited()

        # Newer DB timestamp forces DB read and refreshes snapshot.
        miss_res = MagicMock()
        miss_res.all.return_value = [(9101, '{"gpu_devices": [{"type": "cuda"}]}')]
        session.exec = AsyncMock(return_value=miss_res)
        resolved_2 = await resolve_worker_statuses(session, [(9101, ts_2)])
        assert resolved_2 == {9101: '{"gpu_devices": [{"type": "cuda"}]}'}
        assert session.exec.await_count == 1

        session.exec.reset_mock()
        assert await resolve_worker_statuses(session, [(9101, ts_2)]) == {
            9101: '{"gpu_devices": [{"type": "cuda"}]}'
        }
        session.exec.assert_not_awaited()

        # Remote control-plane "worker" event evicts WorkerService.get_by_id & snapshot.
        event_bus._notify_remote_listeners(
            "worker", Event(type=EventType.UPDATED, data={"id": 9101}, id=9101)
        )
        assert get_worker_status_snapshot(9101, ts_2) is None
    finally:
        await cache_mod.cache.clear()
        invalidate_worker_status_snapshot()


class _FakeDistributedCoordinator:
    is_distributed = True

    def __init__(self):
        self.subscribed = {}

    def subscribe(self, topic, callback):
        self.subscribed[topic] = callback

    def unsubscribe(self, topic, callback):
        self.subscribed.pop(topic, None)


@pytest.mark.asyncio
async def test_event_bus_remote_listener_notifies_standby_replica_without_db_fetch():
    bus = EventBus()
    coord = _FakeDistributedCoordinator()
    bus.set_coordinator(coord)

    received = []
    bus.add_remote_event_listener("worker", received.append)
    await bus.start()

    assert "worker" in coord.subscribed
    assert not bus.has_subscribers("worker")

    with patch("gpustack.server.db.async_session") as mock_session:
        await bus._process_coordinator_event(
            Event(type=EventType.UPDATED, data={"id": 77}, id=77), "worker"
        )
        mock_session.assert_not_called()

    assert [ev.id for ev in received] == [77]

    # Telemetry topic does not invoke control-plane "worker" remote listeners.
    await bus._process_coordinator_event(
        Event(type=EventType.UPDATED, data={"id": 77}, id=77), WORKER_STATUS_TOPIC
    )
    assert [ev.id for ev in received] == [77]


@pytest.mark.asyncio
async def test_status_flush_locking_read_db_error_does_not_retry_one_by_one():
    """A DB failure during the row-locking read aborts the batch without
    retrying every worker individually."""
    await cache_mod.cache.clear()
    buffer_mod.worker_status_flush_buffer.clear()
    buffer_mod.heartbeat_retry_buffer.clear()
    try:
        now = datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0)
        for wid in range(1, 6):
            buffer_mod.worker_status_flush_buffer[wid] = {
                "status": _sample_status(),
                "heartbeat_time": now,
            }

        fake_session = MagicMock()
        fake_session.__aenter__ = AsyncMock(return_value=fake_session)
        fake_session.__aexit__ = AsyncMock(return_value=None)
        lock_mock = AsyncMock(side_effect=RuntimeError("db connection lost"))

        with (
            patch.object(buffer_mod, "async_session", lambda: fake_session),
            patch.object(Worker, "all_by_ids", lock_mock),
        ):
            await buffer_mod.flush_worker_status()

        assert lock_mock.await_count == 1
        assert set(buffer_mod.heartbeat_retry_buffer.keys()) == {1, 2, 3, 4, 5}
    finally:
        buffer_mod.worker_status_flush_buffer.clear()
        buffer_mod.heartbeat_retry_buffer.clear()


@pytest.mark.asyncio
async def test_back_to_back_invalidations_prevent_stale_in_flight_cache_fill():
    """Two consecutive invalidations around queued readers must still bump the
    version when the key is absent from all three maps so the second reader
    cannot store stale data on completion."""
    await cache_mod.cache.clear()
    r1_started = asyncio.Event()
    r1_release = asyncio.Event()
    r2_started = asyncio.Event()
    r2_release = asyncio.Event()
    calls = 0

    class _DummyService:
        @cache_mod.locked_cached(ttl=60)
        async def fetch_value(self, item_id: int) -> str:
            nonlocal calls
            calls += 1
            if calls == 1:
                r1_started.set()
                await r1_release.wait()
                return "v1"
            if calls == 2:
                r2_started.set()
                await r2_release.wait()
                return "stale-v2"
            return "fresh-v3"

    svc = _DummyService()
    try:
        t1 = asyncio.create_task(svc.fetch_value(42))
        await r1_started.wait()
        # Reader 2 queues on Reader 1's lock before the first invalidation pops it.
        t2 = asyncio.create_task(svc.fetch_value(42))
        await asyncio.sleep(0)

        # Invalidation #1 pops the lock while t1 and t2 are holding/waiting on it.
        cache_mod.invalidate_cache_by_key_sync(
            _DummyService.fetch_value, 42, sync_coordinator=False
        )
        r1_release.set()
        assert await t1 == "v1"

        # Reader 2 wakes up on the popped lock and enters fetch_value while the
        # key is absent from _cache, _cache_locks, and _handlers.
        await r2_started.wait()

        # Invalidation #2 must still bump the version despite key absence.
        cache_mod.invalidate_cache_by_key_sync(
            _DummyService.fetch_value, 42, sync_coordinator=False
        )
        r2_release.set()
        assert await t2 == "stale-v2"

        assert cache_mod.get_cache_by_key_sync(_DummyService.fetch_value, 42) is None
        assert await svc.fetch_value(42) == "fresh-v3"
    finally:
        await cache_mod.cache.clear()


@pytest.mark.asyncio
async def test_non_finite_status_report_is_dropped_without_breaking_other_workers():
    """A status report containing NaN is rejected and dropped for that worker
    alone; healthy workers commit cleanly and Worker.all() remains readable."""
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)

    await cache_mod.cache.clear()
    buffer_mod.worker_status_flush_buffer.clear()
    buffer_mod.heartbeat_retry_buffer.clear()
    try:
        now = datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0)
        good_initial = _sample_status(util=10.0)
        good_initial.uptime = UptimeInfo(uptime=100.0, boot_time="2026-01-01")
        async with AsyncSession(engine, expire_on_commit=False) as session:
            for wid in (1, 2):
                session.add(
                    Worker(
                        id=wid,
                        name=f"w-{wid}",
                        hostname=f"w-{wid}",
                        ip=f"10.0.0.{wid}",
                        ifname="eth0",
                        port=10150,
                        metrics_port=10151,
                        token=f"t-{wid}",
                        worker_uuid=f"u-{wid}",
                        cluster_id=1,
                        state=WorkerStateEnum.READY,
                        heartbeat_time=now,
                        updated_at=now.replace(tzinfo=None),
                        status=good_initial,
                    )
                )
            await session.commit()

        good_next = _sample_status(util=55.0)
        good_next.uptime = UptimeInfo(uptime=200.0, boot_time="2026-01-01")
        bad_next = _sample_status(util=20.0)
        bad_next.uptime = UptimeInfo(uptime=float("nan"), boot_time="2026-01-01")

        # Pre-serializer skips invalid entries instead of aborting the batch.
        pre = buffer_mod._serialize_worker_statuses({1: good_next, 2: bad_next})
        assert set(pre.keys()) == {1}

        buffer_mod.worker_status_flush_buffer[1] = {
            "status": good_next,
            "heartbeat_time": now,
        }
        buffer_mod.worker_status_flush_buffer[2] = {
            "status": bad_next,
            "heartbeat_time": now,
        }
        with patch.object(
            buffer_mod,
            "async_session",
            lambda: AsyncSession(engine, expire_on_commit=False),
        ):
            await buffer_mod.flush_worker_status()

        async with AsyncSession(engine, expire_on_commit=False) as session:
            rows = await Worker.all(session)
        by_id = {w.id: w for w in rows}
        assert by_id[1].status.uptime.uptime == 200.0
        assert by_id[2].status.uptime.uptime == 100.0
        assert 2 in buffer_mod.heartbeat_retry_buffer
        assert 1 not in buffer_mod.heartbeat_retry_buffer
    finally:
        buffer_mod.worker_status_flush_buffer.clear()
        buffer_mod.heartbeat_retry_buffer.clear()
        await cache_mod.cache.clear()
        await engine.dispose()


@pytest.mark.asyncio
async def test_find_history_detects_in_place_relationship_mutation_without_attrs():
    """In-place collection append on a loaded relationship is recorded in
    changed_fields without materializing state.attrs."""
    from sqlalchemy.orm import selectinload

    from gpustack.schemas.clusters import Cluster, ClusterProvider, WorkerPool

    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)

    published = []

    async def _capture_publish(topic, event):
        published.append((topic, event))

    try:
        async with AsyncSession(engine, expire_on_commit=False) as session:
            cluster = Cluster(
                name="rel-c1",
                provider=ClusterProvider.Docker,
                owner_principal_id=1,
            )
            session.add(cluster)
            await session.commit()
            await session.refresh(cluster)

            loaded = await Cluster.one_by_id(
                session,
                cluster.id,
                options=[selectinload(Cluster.cluster_worker_pools)],
            )
            assert loaded is not None
            pool = WorkerPool(
                name="pool-1",
                cluster_id=loaded.id,
                instance_type="g5.xlarge",
                os_image="ubuntu",
                image_name="gpustack/gpustack:latest",
            )
            loaded.cluster_worker_pools.append(pool)
            with patch.object(event_bus, "publish", side_effect=_capture_publish):
                await loaded.update(session)
            assert "attrs" not in sa_inspect(loaded).__dict__

        await asyncio.sleep(0)
        cluster_events = [
            ev
            for topic, ev in published
            if topic == "cluster" and ev.type == EventType.UPDATED
        ]
        assert cluster_events
        assert "cluster_worker_pools" in cluster_events[-1].changed_fields
    finally:
        await engine.dispose()
