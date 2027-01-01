"""Regression tests for watch replay frame caching, controller notification
debouncing, model_reconcile topic isolation, and SQL-filtered WorkerSyncer."""

import asyncio
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy.dialects import mysql, postgresql, sqlite
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.orm import sessionmaker
from sqlmodel import SQLModel
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.mixins import active_record as ar
from gpustack.schemas.clusters import Cluster, ClusterProvider, ClusterStateEnum
from gpustack.schemas.models import Model
from gpustack.schemas.workers import (
    GPUDeviceStatus,
    Maintenance,
    MemoryInfo,
    OperatingSystemInfo,
    Worker,
    WorkerStateEnum,
    WorkerStatus,
)
from gpustack.server.bus import (
    MODEL_RECONCILE_TOPIC,
    Event,
    EventBus,
    EventType,
)
from gpustack.server.coordinator.local import LocalCoordinator
from gpustack.server.coordinator.models import get_model_for_topic
from gpustack.server.worker_instance_cleaner import WorkerInstanceCleaner
from gpustack.server.worker_syncer import (
    WorkerSyncer,
    _build_sync_worker_stmt,
    _load_sync_workers,
    _SyncWorkerRow,
)


async def _async_empty():
    return []


def _make_worker(
    wid: int,
    *,
    state: WorkerStateEnum = WorkerStateEnum.READY,
    state_message: str | None = None,
    heartbeat_time: datetime | None = None,
    maintenance: Maintenance | None = None,
    unreachable: bool = False,
) -> Worker:
    return Worker(
        id=wid,
        name=f"worker-{wid}",
        hostname=f"host-{wid}",
        ip="10.0.0.1",
        ifname="eth0",
        port=10150,
        worker_uuid=f"uuid-{wid}",
        cluster_id=1,
        state=state,
        state_message=state_message,
        heartbeat_time=heartbeat_time,
        maintenance=maintenance,
        unreachable=unreachable,
        status=WorkerStatus(
            gpu_devices=[
                GPUDeviceStatus(
                    index=0,
                    device_index=0,
                    name="NVIDIA H100 80GB HBM3",
                    vendor="nvidia",
                    type="cuda",
                    memory=MemoryInfo(total=80 * (1024**3)),
                )
            ],
            os=OperatingSystemInfo(name="linux", architecture="amd64"),
            memory=MemoryInfo(total=512 * (1024**3)),
        ),
    )


@pytest.mark.asyncio
async def test_replay_events_cache_reuses_encoded_watch_frames_across_streams(
    monkeypatch,
):
    """Concurrent reconnecting watch streams sharing a cached_all snapshot
    reuse encoded frames via shared replay Event wrappers until invalidated."""
    bus = EventBus()
    monkeypatch.setattr(ar, "event_bus", bus)
    monkeypatch.setattr(ar, "_HEARTBEAT_WHEELS", ar.weakref.WeakKeyDictionary())
    ar._clear_replay_index_for_class(Cluster)

    now = datetime(2026, 12, 28, 12, 0, 0, tzinfo=timezone.utc)
    snapshot = [
        Cluster(
            id=i,
            name=f"cluster-{i}",
            provider=ClusterProvider.Docker,
            state=ClusterStateEnum.READY,
            created_at=now,
            updated_at=now,
        )
        for i in (1, 2)
    ]

    async def fake_cached_all(cls, options=None):
        return snapshot

    monkeypatch.setattr(Cluster, "cached_all", classmethod(fake_cached_all))

    encode_calls = 0
    orig_format = Cluster._format_event

    def counting_format(event):
        nonlocal encode_calls
        encode_calls += 1
        return orig_format(event)

    monkeypatch.setattr(Cluster, "_format_event", staticmethod(counting_format))

    streams = [Cluster.streaming(), Cluster.streaming()]
    frames = []
    for stream in streams:
        frames.append([await stream.__anext__(), await stream.__anext__()])
        await stream.aclose()

    assert frames[0] == frames[1]
    assert encode_calls == 2

    # Clearing replay cache forces fresh Event wrappers on subsequent streams.
    ar._clear_replay_index_for_class(Cluster)
    stream3 = Cluster.streaming()
    frame3 = [await stream3.__anext__(), await stream3.__anext__()]
    await stream3.aclose()
    assert frame3 == frames[0]
    assert encode_calls == 4


@pytest.mark.asyncio
async def test_streaming_uses_stream_heartbeat_interval_while_controllers_keep_default(
    monkeypatch,
):
    """HTTP streaming subscribers register with _STREAM_HEARTBEAT_INTERVAL_SECONDS
    while internal subscribe() consumers keep _HEARTBEAT_INTERVAL_SECONDS."""
    bus = EventBus()
    monkeypatch.setattr(ar, "event_bus", bus)
    monkeypatch.setattr(ar, "_HEARTBEAT_WHEELS", ar.weakref.WeakKeyDictionary())
    monkeypatch.setattr(
        Cluster, "cached_all", classmethod(lambda cls, **kw: _async_empty())
    )

    stream = Cluster.streaming()
    stream_task = asyncio.create_task(stream.__anext__())
    await asyncio.sleep(0)

    ctrl = Cluster.subscribe(source="controller", replay_existing=False)
    ctrl_task = asyncio.create_task(ctrl.__anext__())
    await asyncio.sleep(0)

    wheel = ar._get_heartbeat_wheel()
    intervals = sorted(wheel._intervals.values())
    assert intervals == sorted(
        [ar._HEARTBEAT_INTERVAL_SECONDS, ar._STREAM_HEARTBEAT_INTERVAL_SECONDS]
    )

    stream_task.cancel()
    ctrl_task.cancel()
    await asyncio.gather(stream_task, ctrl_task, return_exceptions=True)
    await stream.aclose()
    await ctrl.aclose()


@pytest.mark.asyncio
async def test_model_reconcile_topic_delivers_through_local_coordinator(monkeypatch):
    """Under LocalCoordinator (single-server default), Model.subscribe with
    extra_topics=(MODEL_RECONCILE_TOPIC,) must register with the coordinator so
    synthetic wakeups reach ModelController without leaking to public watchers."""
    bus = EventBus()
    coordinator = LocalCoordinator()
    bus.set_coordinator(coordinator)
    await bus.start()
    monkeypatch.setattr(ar, "event_bus", bus)
    monkeypatch.setattr(ar, "_HEARTBEAT_WHEELS", ar.weakref.WeakKeyDictionary())

    public_sub = bus.subscribe("model", source="streaming")
    ctrl_stream = Model.subscribe(
        source="model_controller",
        extra_topics=(MODEL_RECONCILE_TOPIC,),
        replay_existing=False,
    )
    ctrl_next = asyncio.create_task(ctrl_stream.__anext__())
    await asyncio.sleep(0)
    # Allow the coordinator subscription task spawned by attach_topic to run.
    await asyncio.sleep(0)

    model = Model(
        id=42,
        name="qwen",
        replicas=1,
        cluster_id=1,
        source="huggingface",
    )
    await bus.publish(
        MODEL_RECONCILE_TOPIC,
        Event(type=EventType.UPDATED, data=model),
    )

    received = await asyncio.wait_for(ctrl_next, timeout=2.0)
    assert received.type == EventType.UPDATED
    assert received.id == 42
    assert public_sub.queue.empty()

    await ctrl_stream.aclose()
    bus.unsubscribe("model", public_sub)
    await bus.stop()


@pytest.mark.asyncio
async def test_model_reconcile_ha_wakeup_emits_empty_changed_fields_after_model_edit():
    """Cross-instance ID-only MODEL_RECONCILE_TOPIC wakeups always deliver
    empty changed_fields so unrelated prior Model edits never suppress
    downstream route or catalogue reconciliation."""
    bus = EventBus()
    ctrl_sub = bus.subscribe("model", source="model_controller")
    bus.attach_topic(MODEL_RECONCILE_TOPIC, ctrl_sub)

    model_v1 = Model(
        id=7,
        name="qwen",
        description="first",
        replicas=1,
        cluster_id=1,
        source="huggingface",
    )
    model_v2 = Model(
        id=7,
        name="qwen",
        description="second",
        replicas=1,
        cluster_id=1,
        source="huggingface",
    )

    cm = MagicMock()
    cm.__aenter__ = AsyncMock(return_value=MagicMock())
    cm.__aexit__ = AsyncMock(return_value=False)

    with (
        patch("gpustack.server.db.async_session", return_value=cm),
        patch.object(Model, "one_by_id", AsyncMock(side_effect=[model_v1, model_v2])),
    ):
        await bus._process_coordinator_event(
            Event(type=EventType.UPDATED, data={"id": 7}, id=7),
            MODEL_RECONCILE_TOPIC,
        )
        first = await ctrl_sub.receive()
        assert first.id == 7
        assert first.data.description == "first"
        assert first.changed_fields == {}

        await bus._process_coordinator_event(
            Event(type=EventType.UPDATED, data={"id": 7}, id=7),
            MODEL_RECONCILE_TOPIC,
        )
        second = await ctrl_sub.receive()
        assert second.id == 7
        assert second.data.description == "second"
        assert second.changed_fields == {}

    bus.detach_topic(MODEL_RECONCILE_TOPIC, ctrl_sub)
    bus.unsubscribe("model", ctrl_sub)


def test_model_reconcile_topic_registered_in_model_registry():
    """MODEL_RECONCILE_TOPIC must resolve to Model so HA cross-instance wakeups
    are enriched and delivered to ModelController on the leader replica."""
    assert get_model_for_topic(MODEL_RECONCILE_TOPIC) is Model


@pytest.mark.asyncio
async def test_model_reconcile_topic_isolated_from_public_model_watchers():
    """Synthetic MODEL_RECONCILE_TOPIC wakeups reach ModelController without
    fanning out to public /v2/models watch subscribers."""
    bus = EventBus()
    worker_sub = bus.subscribe("model", source="streaming")
    controller_sub = bus.subscribe("model", source="model_controller")
    bus.attach_topic(MODEL_RECONCILE_TOPIC, controller_sub)

    await bus.publish(
        MODEL_RECONCILE_TOPIC,
        Event(type=EventType.UPDATED, data={"id": 42}, id=42),
    )

    assert worker_sub.queue.empty()
    received = await controller_sub.receive()
    assert received.id == 42
    assert received.type == EventType.UPDATED

    bus.detach_topic(MODEL_RECONCILE_TOPIC, controller_sub)
    bus.unsubscribe("model", controller_sub)
    bus.unsubscribe("model", worker_sub)


@pytest.mark.parametrize(
    "dialect",
    [
        postgresql.asyncpg.dialect(),
        mysql.asyncmy.dialect(),
        sqlite.aiosqlite.dialect(),
    ],
)
def test_build_sync_worker_stmt_compiles_across_dialects(dialect):
    stmt = _build_sync_worker_stmt(candidates_only=True)
    compiled = str(stmt.compile(dialect=dialect))
    assert "workers.state !=" in compiled
    assert "workers.heartbeat_time <=" in compiled
    assert "workers.maintenance" in compiled


@pytest.mark.asyncio
async def test_worker_syncer_sql_candidate_filter_skips_healthy_ready_fleet():
    """In auto mode above 50 workers (and disabled mode), WorkerSyncer loads
    only candidate workers that can transition state instead of the full fleet."""
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)
    session_factory = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    now = datetime.now(timezone.utc)
    stale = now - timedelta(seconds=600)
    async with session_factory() as session:
        for i in range(1, 56):
            session.add(
                _make_worker(i, state=WorkerStateEnum.READY, heartbeat_time=now)
            )
        session.add(_make_worker(56, state=WorkerStateEnum.READY, heartbeat_time=stale))
        session.add(
            _make_worker(57, state=WorkerStateEnum.NOT_READY, heartbeat_time=now)
        )
        session.add(
            _make_worker(
                58,
                state=WorkerStateEnum.READY,
                heartbeat_time=now,
                maintenance=Maintenance(enabled=True),
            )
        )
        session.add(
            _make_worker(
                59,
                state=WorkerStateEnum.READY,
                heartbeat_time=now,
                unreachable=True,
            )
        )
        session.add(
            _make_worker(
                60,
                state=WorkerStateEnum.READY,
                state_message="stale message",
                heartbeat_time=now,
            )
        )
        session.add(_make_worker(61, state=WorkerStateEnum.READY, heartbeat_time=None))
        await session.commit()

    syncer = WorkerSyncer(lambda: None, lambda: None)
    async with session_factory() as session:
        with patch(
            "gpustack.server.worker_syncer.envs.WORKER_UNREACHABLE_CHECK_MODE", "auto"
        ):
            rows, check_unreachable = await _load_sync_workers(
                session,
                should_check_unreachable=syncer._should_check_unreachable,
            )
        assert check_unreachable is False
        assert sorted(r.id for r in rows) == [56, 57, 58, 59, 60, 61]
        assert all(isinstance(r, _SyncWorkerRow) for r in rows)

        stale_row = next(r for r in rows if r.id == 56)
        stale_row.compute_state()
        assert stale_row.state == WorkerStateEnum.NOT_READY

        with patch(
            "gpustack.server.worker_syncer.envs.WORKER_UNREACHABLE_CHECK_MODE",
            "enabled",
        ):
            all_rows, check_enabled = await _load_sync_workers(
                session,
                should_check_unreachable=syncer._should_check_unreachable,
            )
        assert check_enabled is True
        assert len(all_rows) == 61

        mock_should_check = MagicMock(return_value=False)
        with patch(
            "gpustack.server.worker_syncer.envs.WORKER_UNREACHABLE_CHECK_MODE",
            "disabled",
        ):
            disabled_rows, check_disabled = await _load_sync_workers(
                session,
                should_check_unreachable=mock_should_check,
            )
        assert check_disabled is False
        assert mock_should_check.call_count == 1
        assert sorted(r.id for r in disabled_rows) == [56, 57, 58, 59, 60, 61]

        with patch(
            "gpustack.server.worker_syncer.envs.WORKER_UNREACHABLE_CHECK_MODE",
            "enabled",
        ):
            hb_rows, hb_check = await _load_sync_workers(
                session,
                candidates_only=True,
            )
        assert hb_check is None
        assert sorted(r.id for r in hb_rows) == [56, 57, 58, 59, 60, 61]

    await engine.dispose()


@pytest.mark.asyncio
async def test_worker_instance_cleaner_uses_load_only_and_detects_offline_workers():
    """WorkerInstanceCleaner inspects NOT_READY workers via load_only without
    loading Worker.status."""
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)
    session_factory = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    now = datetime.now(timezone.utc)
    stale = now - timedelta(seconds=3600)
    async with session_factory() as session:
        session.add(
            _make_worker(1, state=WorkerStateEnum.NOT_READY, heartbeat_time=stale)
        )
        session.add(_make_worker(2, state=WorkerStateEnum.READY, heartbeat_time=now))
        await session.commit()

    cleaner = WorkerInstanceCleaner(interval=30)
    mock_all_instances = AsyncMock(return_value=[])
    with (
        patch(
            "gpustack.server.worker_instance_cleaner.async_session",
            session_factory,
        ),
        patch(
            "gpustack.server.worker_instance_cleaner.ModelInstance.all_by_fields",
            mock_all_instances,
        ),
        patch(
            "gpustack.server.worker_instance_cleaner.is_heartbeat_offline",
            return_value=(True, "1h ago"),
        ),
    ):
        await cleaner._cleanup_offline_worker_instances()

    assert mock_all_instances.await_count == 1
    await engine.dispose()
