import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from gpustack.schemas.benchmark import Benchmark, BenchmarkStateEnum
from gpustack.schemas.cache_services import (
    CacheServiceInstance,
    CacheServiceStateEnum,
)
from gpustack.server.bus import Event, EventType
from gpustack.worker.benchmark_manager import BenchmarkManager
from gpustack.worker.cache_service_manager import CacheServiceManager
from gpustack.worker.container_logs import ContainerLogPersister


@pytest.mark.asyncio
async def test_cache_service_deleted_event_runs_teardown_off_event_loop():
    loop_thread_id = threading.get_ident()
    entered_worker_thread = threading.Event()
    unblock_delete = threading.Event()
    delete_thread_ids = []

    manager = object.__new__(CacheServiceManager)
    manager._worker_id_getter = lambda: 1
    manager._metrics_targets = {}
    manager._start_tokens = {}
    manager._starting = set()
    manager._stopping = set()
    manager._last_start_attempt = {}
    manager._cache_service_instance_by_instance_id = {}
    manager._assigned_ports = {}
    manager._logs = MagicMock()

    instance = CacheServiceInstance(
        id=11,
        name='cache-inst-11',
        cache_service_id=3,
        cluster_id=1,
        worker_id=1,
        state=CacheServiceStateEnum.RUNNING,
    )

    def blocking_delete(_workload_name):
        delete_thread_ids.append(threading.get_ident())
        entered_worker_thread.set()
        assert unblock_delete.wait(timeout=2.0), 'event loop remained blocked'

    with patch(
        'gpustack.worker.cache_service_manager.delete_workload',
        side_effect=blocking_delete,
    ):
        manager._handle_cache_service_instance_event(
            Event(type=EventType.DELETED, data=instance)
        )
        # If teardown ran synchronously on the event loop thread, control would
        # not reach here until unblock_delete timed out after 2s.
        await asyncio.to_thread(entered_worker_thread.wait, 1.0)
        assert entered_worker_thread.is_set()
        unblock_delete.set()
        for _ in range(50):
            if instance.id not in manager._cache_service_instance_by_instance_id:
                break
            await asyncio.sleep(0.02)

    assert delete_thread_ids and delete_thread_ids[0] != loop_thread_id
    assert instance.id not in manager._cache_service_instance_by_instance_id


@pytest.mark.asyncio
async def test_benchmark_deleted_and_stopped_events_run_teardown_off_event_loop(
    tmp_path,
):
    loop_thread_id = threading.get_ident()
    stop_thread_ids = []
    entered = threading.Event()
    unblock = threading.Event()

    cfg = SimpleNamespace(
        log_dir=str(tmp_path / 'logs'),
        benchmark_dir=str(tmp_path / 'benchmarks'),
    )
    mgr = BenchmarkManager(lambda: 1, lambda: MagicMock(), cfg)
    mgr._finalize_partial_analysis = lambda _b: None
    mgr._dump_benchmark_logs_to_file = lambda _b: None

    def blocking_delete(_workload_name):
        stop_thread_ids.append(threading.get_ident())
        entered.set()
        assert unblock.wait(timeout=2.0), 'event loop remained blocked'

    deleted_bm = Benchmark(
        id=41,
        name='bm-41',
        cluster_id=1,
        worker_id=1,
        model_instance_name='mi-1',
        state=BenchmarkStateEnum.RUNNING,
        dataset_name='Random',
        profile='Latency',
    )
    with patch(
        'gpustack.worker.benchmark_manager.delete_workload',
        side_effect=blocking_delete,
    ):
        mgr._handle_benchmark_event(Event(type=EventType.DELETED, data=deleted_bm))
        assert mgr._is_canceled(deleted_bm)
        assert 41 in mgr._teardown_claims
        await asyncio.to_thread(entered.wait, 1.0)
        assert entered.is_set()
        unblock.set()
        for _ in range(50):
            if mgr._is_torn_down(41) and 41 not in mgr._teardown_claims:
                break
            await asyncio.sleep(0.02)
        assert mgr._is_torn_down(41)
        assert stop_thread_ids == [stop_thread_ids[0]]
        assert stop_thread_ids[0] != loop_thread_id

        entered.clear()
        unblock.clear()
        stop_thread_ids.clear()
        stopped_bm = Benchmark(
            id=42,
            name='bm-42',
            cluster_id=1,
            worker_id=1,
            model_instance_name='mi-1',
            state=BenchmarkStateEnum.STOPPED,
            dataset_name='Random',
            profile='Latency',
        )
        mgr._handle_benchmark_event(Event(type=EventType.UPDATED, data=stopped_bm))
        await asyncio.to_thread(entered.wait, 1.0)
        assert entered.is_set()
        unblock.set()
        for _ in range(50):
            if mgr._is_torn_down(42) and 42 not in mgr._teardown_claims:
                break
            await asyncio.sleep(0.02)
        assert mgr._is_torn_down(42)
        assert stop_thread_ids and stop_thread_ids[0] != loop_thread_id


class _ClosableFollowStream:
    def __init__(self, stop_event: threading.Event, *, set_stop_on_connect: bool):
        self._stop_event = stop_event
        self._set_stop_on_connect = set_stop_on_connect
        self.closed = False
        if set_stop_on_connect:
            stop_event.set()

    def __iter__(self):
        yield b'2026-06-01T00:00:01Z first line\n'
        self._stop_event.set()
        yield b'2026-06-01T00:00:02Z second line\n'

    def close(self):
        self.closed = True


@pytest.mark.parametrize('set_stop_on_connect', [True, False])
def test_container_log_persister_closes_follow_stream_on_exit(
    tmp_path, set_stop_on_connect
):
    persister = ContainerLogPersister()
    stop_event = threading.Event()
    created_streams = []

    def fake_read_runtime_logs(**kwargs):
        assert kwargs['follow'] is True
        stream = _ClosableFollowStream(
            stop_event, set_stop_on_connect=set_stop_on_connect
        )
        created_streams.append(stream)
        return stream

    log_file = tmp_path / 'container.log'
    with (
        patch(
            'gpustack.worker.container_logs._read_runtime_logs',
            side_effect=fake_read_runtime_logs,
        ),
        patch.object(persister, '_wait_for_container_recovery', return_value=False),
    ):
        persister._persist_container_logs('workload-a', str(log_file), stop_event)

    assert len(created_streams) == 1
    assert created_streams[0].closed is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'event_type,state',
    [
        (EventType.UPDATED, BenchmarkStateEnum.STOPPED),
        (EventType.DELETED, BenchmarkStateEnum.QUEUED),
    ],
)
async def test_benchmark_stopped_while_starting_launches_no_process(
    tmp_path, event_type, state
):
    """The teardown runs on another thread, so it can finish before the start it
    is meant to undo has launched anything."""

    def benchmark(benchmark_state):
        return Benchmark(
            id=43,
            name='bm-43',
            cluster_id=1,
            worker_id=1,
            model_instance_name='mi-1',
            state=benchmark_state,
            dataset_name='Random',
            profile='Latency',
            run_id='r1',
        )

    cfg = SimpleNamespace(
        log_dir=str(tmp_path / 'logs'),
        benchmark_dir=str(tmp_path / 'benchmarks'),
        system_default_container_registry=None,
    )
    mgr = BenchmarkManager(lambda: 1, lambda: MagicMock(), cfg)
    mgr._finalize_partial_analysis = lambda _b: None
    mgr._dump_benchmark_logs_to_file = lambda _b: None

    looking_up = threading.Event()
    finish_lookup = threading.Event()

    def slow_lookup(_name):
        looking_up.set()
        assert finish_lookup.wait(timeout=2.0)
        return None

    module = 'gpustack.worker.benchmark_manager'
    with (
        patch(f'{module}.get_workload', side_effect=slow_lookup),
        patch(f'{module}.delete_workload'),
        patch(f'{module}.registration.determine_default_registry', return_value=None),
        patch(f'{module}.multiprocessing.Process') as process,
    ):
        start = asyncio.create_task(
            mgr._start_benchmark(benchmark(BenchmarkStateEnum.QUEUED))
        )
        assert await asyncio.to_thread(looking_up.wait, 1.0)
        mgr._handle_benchmark_event(Event(type=event_type, data=benchmark(state)))
        finish_lookup.set()
        await start
        for _ in range(50):
            if mgr._is_torn_down(43):
                break
            await asyncio.sleep(0.02)

    process.return_value.start.assert_not_called()
    assert mgr._is_torn_down(43)
    assert mgr._provisioning_processes == {}
    assert mgr._active_benchmark_id is None
