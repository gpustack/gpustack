import datetime
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy import inspect as sa_inspect
from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import SQLModel
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.schemas.common import PreSerializedJSON, pydantic_column_type
from gpustack.schemas.workers import (
    CPUInfo,
    GPUCoreInfo,
    GPUDeviceStatus,
    Maintenance,
    MemoryInfo,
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

        # Absent key eviction skips version bump.
        version_before = cache_mod._cache_version_seq
        assert cache_mod._fast_delete_memory_cache_key("nonexistent-key") is True
        assert cache_mod._cache_version_seq == version_before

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

        # Warm w1 in WorkerService.get_by_id with a memoized evaluation digest.
        async with AsyncSession(engine, expire_on_commit=False) as session:
            warm_w1 = await WorkerService(session).get_by_id(1)
        assert warm_w1 is not None
        warm_w1.__dict__["_eval_key_digest"] = "digest-v1"
        warm_w1.__dict__["_identity_json_bytes"] = b'{"id":1}'
        cache_mod.set_cache_by_key_sync(
            WorkerService.get_by_id, 1, value=warm_w1, ttl=65
        )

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
