import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from gpustack.config import registration
from gpustack.gateway.utils import (
    _worker_reserve_proxy_registry,
    model_instances_registry_list,
)
from gpustack.routes import openai as openai_routes
from gpustack.routes import workers as workers_routes
from gpustack.schemas.config import ModelInstanceProxyModeEnum
from gpustack.schemas.models import Model, ModelInstance, ModelInstanceStateEnum
from gpustack.schemas.workers import (
    Worker,
    WorkerStateEnum,
    WorkerStatus,
    WorkerStatusStored,
)
from gpustack.server import controllers as server_controllers
from gpustack.server import worker_status_buffer
from gpustack.server.bus import Event, EventType
from gpustack.utils.model_instance_workers import inference_proxy_unavailable
from gpustack.worker import worker as worker_module
from gpustack.worker.collector import WorkerStatusCollector
from gpustack.worker.worker_manager import WorkerManager
from tests.utils.mock import mock_async_session


@pytest.fixture
def clean_registry_cache():
    registration.determine_default_registry.cache_clear()
    try:
        yield
    finally:
        registration.determine_default_registry.cache_clear()


@pytest.mark.asyncio
async def test_start_async_does_not_block_worker_api_on_registry_probe(monkeypatch):
    runtime = worker_module.Worker.__new__(worker_module.Worker)
    runtime._worker_manager = Mock(check_server_version=AsyncMock())
    runtime._clientset = Mock()
    runtime._worker_id = 2
    runtime._config = Mock(
        proxy_mode=None,
        worker_ip="127.0.0.1",
        worker_ifname="lo",
        system_default_container_registry=None,
    )
    runtime._default_config = None
    runtime._serve_manager = Mock()
    runtime._serve_manager.watch_models = AsyncMock()
    runtime._serve_manager.watch_model_instances_event = AsyncMock()
    runtime._serve_manager.watch_model_instances = AsyncMock()
    runtime._benchmark_manager = Mock()
    runtime._benchmark_manager.watch_benchmarks_event = AsyncMock()
    runtime._cache_service_manager = Mock()
    runtime._cache_service_manager.watch_cache_service_instances_event = AsyncMock()
    runtime._workload_cleaner = Mock()
    runtime._cache_provider_manager = Mock()
    runtime._exporter_enabled = False
    runtime._async_tasks = []
    runtime._register = AsyncMock()
    runtime._start_trace_proxy_if_needed = Mock()
    runtime._stop_trace_proxy = Mock()
    runtime.log_worker_config = Mock()

    backend_manager = Mock()
    backend_manager.start_listener = AsyncMock()
    file_manager = Mock()
    file_manager.watch_model_files = AsyncMock()

    monkeypatch.setattr(
        worker_module, "InferenceBackendManager", Mock(return_value=backend_manager)
    )
    monkeypatch.setattr(
        worker_module, "ModelFileManager", Mock(return_value=file_manager)
    )
    monkeypatch.setattr(worker_module, "add_signal_handlers_in_loop", Mock())
    monkeypatch.setattr(worker_module, "run_periodically_in_thread", Mock())

    loop_thread = threading.get_ident()
    probe_started = threading.Event()
    release_probe = threading.Event()
    probe_threads = []
    serve_started = asyncio.Event()

    def slow_registry_probe(override=None):
        probe_threads.append(threading.get_ident())
        probe_started.set()
        release_probe.wait(timeout=5)
        return override

    async def fake_serve_apis():
        serve_started.set()

    monkeypatch.setattr(
        worker_module.registration, "determine_default_registry", slow_registry_probe
    )
    runtime._serve_apis = fake_serve_apis

    start_task = asyncio.create_task(runtime.start_async())
    try:
        # _serve_apis must begin executing without waiting for the slow registry probe.
        await asyncio.wait_for(serve_started.wait(), timeout=1.0)
        assert probe_started.wait(timeout=1.0)
        assert probe_threads == [probe_threads[0]]
        assert probe_threads[0] != loop_thread
    finally:
        release_probe.set()
        await asyncio.wait_for(start_task, timeout=2.0)


def test_determine_default_registry_cache_is_thread_safe_and_deduplicates(
    monkeypatch, clean_registry_cache
):
    probe_calls = 0
    probe_calls_lock = threading.Lock()
    entered = threading.Event()
    second_contending = threading.Event()
    release = threading.Event()

    class _TrackingLock:
        def __init__(self, lock):
            self._lock = lock
            self._entries = 0
            self._entries_lock = threading.Lock()

        def __enter__(self):
            with self._entries_lock:
                self._entries += 1
                is_second = self._entries == 2
            if is_second:
                second_contending.set()
            self._lock.acquire()
            return self

        def __exit__(self, exc_type, exc, tb):
            self._lock.release()
            return False

    def fake_reachable(address: str) -> bool:
        nonlocal probe_calls
        with probe_calls_lock:
            probe_calls += 1
        entered.set()
        release.wait(timeout=2)
        return address == "https://quay.io"

    monkeypatch.setattr(registration, "_probe_lock", _TrackingLock(threading.Lock()))
    monkeypatch.setattr(registration, "check_registry_reachable", fake_reachable)

    results = []
    errors = []

    def caller():
        try:
            results.append(registration.determine_default_registry(None))
        except Exception as exc:
            errors.append(exc)

    t1 = threading.Thread(target=caller)
    t2 = threading.Thread(target=caller)
    t1.start()
    try:
        assert entered.wait(timeout=1.0)
        t2.start()
        assert second_contending.wait(timeout=1.0)
    finally:
        release.set()
    t1.join(timeout=2.0)
    t2.join(timeout=2.0)

    assert not t1.is_alive() and not t2.is_alive()
    assert not errors
    assert results == ["quay.io", "quay.io"]
    # Both threads should share one sequence of registry probes
    # (docker hub + quay.nju.edu.cn + quay).
    assert probe_calls == 3


def test_determine_default_registry_short_circuits_and_respects_override(
    monkeypatch, clean_registry_cache
):
    probed = []

    def fake_reachable(address: str) -> bool:
        probed.append(address)
        return address == "https://registry-1.docker.io"

    monkeypatch.setattr(registration, "check_registry_reachable", fake_reachable)

    assert (
        registration.determine_default_registry("custom.registry") == "custom.registry"
    )
    assert probed == []

    assert registration.determine_default_registry(None) is None
    assert registration.determine_default_registry("") is None
    assert probed == ["https://registry-1.docker.io"]


@pytest.mark.asyncio
async def test_serve_apis_signals_ready_only_when_uvicorn_started(
    monkeypatch, tmp_path
):
    notified = []

    class FakeServer:
        def __init__(self, config, started_value):
            self.config = config
            self.started = False
            self._started_value = started_value

        async def startup(self, sockets=None):
            self.started = self._started_value

        async def serve(self):
            await self.startup()

    def build_runtime():
        runtime = worker_module.Worker.__new__(worker_module.Worker)
        runtime._is_embedded = True
        runtime._address = "127.0.0.1"
        runtime._api_ready = False
        runtime._serve_manager = Mock()
        runtime._config = Mock(
            data_dir=str(tmp_path),
            disable_openapi_docs=True,
            get_api_port=lambda _: 10150,
        )
        runtime._on_api_server_started = lambda: notified.append("started")
        return runtime

    monkeypatch.setattr(worker_module, "setup_logging", lambda: None)
    monkeypatch.setattr(worker_module, "read_worker_token", lambda _: "tok")
    monkeypatch.setattr(
        worker_module.uvicorn, "Server", lambda cfg: FakeServer(cfg, True)
    )
    await build_runtime()._serve_apis()
    assert notified == ["started"]

    notified.clear()
    monkeypatch.setattr(
        worker_module.uvicorn, "Server", lambda cfg: FakeServer(cfg, False)
    )
    await build_runtime()._serve_apis()
    assert notified == []


def test_on_api_server_started_marks_ready_and_syncs_status():
    synced = threading.Event()
    runtime = worker_module.Worker.__new__(worker_module.Worker)
    runtime._api_ready = False
    runtime._worker_manager = Mock(sync_worker_status=synced.set)

    assert runtime.is_api_ready() is False
    runtime._on_api_server_started()

    assert runtime.is_api_ready() is True
    assert synced.wait(timeout=1.0)


def test_worker_status_collector_reports_proxy_ready_state():
    ready = False
    cfg = Mock(
        get_gpu_devices=Mock(return_value=[]),
        get_system_info=Mock(return_value=None),
        kv_transfer_ifname=None,
        worker_metrics_port=10151,
        disable_worker_metrics=False,
        advertise_address=None,
        worker_port=10150,
        get_system_reserved=Mock(return_value={"ram": 0, "vram": 0}),
        proxy_mode=ModelInstanceProxyModeEnum.WORKER,
    )
    collector = WorkerStatusCollector(
        cfg=cfg,
        worker_ip_getter=lambda: "10.0.0.2",
        worker_ifname_getter=lambda: "eth0",
        worker_id_getter=lambda: 2,
        worker_uuid_getter=lambda: "uuid-2",
        proxy_ready_getter=lambda: ready,
    )
    collector._detector_factory = Mock(
        detect_system_info=Mock(return_value=WorkerStatus.get_default_status()),
        detect_gpus=Mock(return_value=[]),
    )

    initial_payload = collector.collect(initial=True)
    assert initial_payload.status.proxy_ready is False

    ready = True
    started_payload = collector.collect(initial=False)
    assert started_payload.status.proxy_ready is True

    legacy_collector = WorkerStatusCollector(
        cfg=cfg,
        worker_ip_getter=lambda: "10.0.0.2",
        worker_ifname_getter=lambda: "eth0",
        worker_id_getter=lambda: 2,
        worker_uuid_getter=lambda: "uuid-2",
    )
    legacy_collector._detector_factory = collector._detector_factory
    assert legacy_collector.collect(initial=True).status.proxy_ready is None


def test_worker_manager_sync_worker_status_serializes_concurrent_reports():
    first_entered = threading.Event()
    release_first = threading.Event()
    ready = False
    posted = []

    def timed_collect(clientset=None):
        snapshot = ready
        if not first_entered.is_set():
            first_entered.set()
            release_first.wait(timeout=2.0)
        return snapshot

    manager = WorkerManager.__new__(WorkerManager)
    manager._status_sync_lock = threading.Lock()
    manager._on_identity_update = None
    manager._clientset = Mock()
    manager._collector = Mock(timed_collect=timed_collect)
    manager._status_client = Mock(
        create=lambda status, include_identity=False: posted.append(status)
    )

    t1 = threading.Thread(target=manager.sync_worker_status)
    t2 = threading.Thread(target=manager.sync_worker_status)
    t1.start()
    try:
        assert first_entered.wait(timeout=1.0)
        ready = True
        t2.start()
        # Give t2 a moment to queue behind _status_sync_lock before releasing t1.
        assert not posted
    finally:
        release_first.set()
    t1.join(timeout=2.0)
    t2.join(timeout=2.0)

    assert not t1.is_alive() and not t2.is_alive()
    assert posted == [False, True]


def _make_worker(
    *,
    proxy_mode: ModelInstanceProxyModeEnum,
    proxy_ready=None,
    include_status: bool = True,
    proxy_address=None,
) -> Worker:
    status = WorkerStatus(proxy_ready=proxy_ready) if include_status else None
    return Worker(
        id=2,
        name="worker-2",
        hostname="worker-2",
        ip="192.168.50.19",
        ifname="eth0",
        port=10150,
        worker_uuid="uuid-2",
        cluster_id=1,
        state=WorkerStateEnum.READY,
        proxy_mode=proxy_mode,
        proxy_address=proxy_address,
        status=status,
    )


@pytest.mark.parametrize(
    "proxy_mode,proxy_ready,include_status,proxy_address,expected_routable",
    [
        (ModelInstanceProxyModeEnum.WORKER, False, True, None, False),
        (ModelInstanceProxyModeEnum.WORKER, True, True, None, True),
        (ModelInstanceProxyModeEnum.WORKER, None, True, None, True),
        (ModelInstanceProxyModeEnum.WORKER, None, False, None, True),
        (ModelInstanceProxyModeEnum.DIRECT, False, True, None, True),
        (
            ModelInstanceProxyModeEnum.TUNNEL,
            False,
            True,
            "http://127.0.0.1:30079",
            True,
        ),
    ],
)
def test_worker_proxy_readiness_gates_worker_mode_route_publication(
    proxy_mode, proxy_ready, include_status, proxy_address, expected_routable
):
    worker = _make_worker(
        proxy_mode=proxy_mode,
        proxy_ready=proxy_ready,
        include_status=include_status,
        proxy_address=proxy_address,
    )
    instance = ModelInstance(
        id=8,
        name="qwen3-06b-1",
        model_id=10,
        model_name="qwen3-06b",
        cluster_id=1,
        worker_id=worker.id,
        worker_ip=worker.ip,
        port=40000,
        state=ModelInstanceStateEnum.RUNNING,
    )

    destinations = model_instances_registry_list([instance], {worker.id: worker})
    assert bool(destinations) is expected_routable
    if proxy_mode == ModelInstanceProxyModeEnum.WORKER:
        assert (_worker_reserve_proxy_registry(worker) is not None) is expected_routable
        assert inference_proxy_unavailable(worker) is (not expected_routable)
        assert bool(openai_routes._proxy_endpoints(instance, {worker.id: worker})) is (
            expected_routable
        )


@pytest.mark.asyncio
async def test_create_worker_status_wakes_flusher_only_on_proxy_ready_transition():
    worker_status_buffer.worker_status_flush_buffer.clear()
    worker_status_buffer.worker_status_flush_event.clear()
    worker_status_buffer.pending_proxy_ready_workers.clear()

    worker = _make_worker(
        proxy_mode=ModelInstanceProxyModeEnum.WORKER,
        proxy_ready=False,
    )
    user = SimpleNamespace(worker=worker)
    payload_ready = WorkerStatusStored(
        hostname=worker.hostname,
        ip=worker.ip,
        ifname=worker.ifname,
        port=worker.port,
        worker_uuid=worker.worker_uuid,
        proxy_mode=ModelInstanceProxyModeEnum.WORKER,
        status=WorkerStatus(proxy_ready=True),
    )

    try:
        resp = await workers_routes.create_worker_status(user, payload_ready)
        assert resp.status_code == 204
        assert worker_status_buffer.worker_status_flush_event.is_set()

        # Steady-state ready -> ready updates should not wake the flusher early.
        worker.status.proxy_ready = True
        worker_status_buffer.worker_status_flush_event.clear()
        resp = await workers_routes.create_worker_status(user, payload_ready)
        assert resp.status_code == 204
        assert not worker_status_buffer.worker_status_flush_event.is_set()

        # Even if user.worker is a cached snapshot with proxy_ready=True, a
        # registration tracked in pending_proxy_ready_workers still wakes flush.
        worker_status_buffer.pending_proxy_ready_workers.add(worker.id)
        resp = await workers_routes.create_worker_status(user, payload_ready)
        assert resp.status_code == 204
        assert worker_status_buffer.worker_status_flush_event.is_set()
        assert worker.id not in worker_status_buffer.pending_proxy_ready_workers
    finally:
        worker_status_buffer.worker_status_flush_buffer.clear()
        worker_status_buffer.worker_status_flush_event.clear()
        worker_status_buffer.pending_proxy_ready_workers.clear()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "old_ready,new_ready,expect_notify",
    [
        (False, True, True),
        (True, False, True),
        (None, False, True),
        (True, True, False),
        (None, True, False),
    ],
)
async def test_worker_controller_notifies_routes_on_proxy_ready_transition(
    monkeypatch, old_ready, new_ready, expect_notify
):
    worker = _make_worker(
        proxy_mode=ModelInstanceProxyModeEnum.WORKER,
        proxy_ready=new_ready,
    )
    instance = ModelInstance(
        id=8,
        name="qwen3-06b-1",
        model_id=10,
        model_name="qwen3-06b",
        cluster_id=1,
        worker_id=worker.id,
        worker_ip=worker.ip,
        port=40000,
        state=ModelInstanceStateEnum.RUNNING,
    )
    model = Model(
        id=10,
        name="qwen3-06b",
        cluster_id=1,
        replicas=1,
        ready_replicas=1,
    )

    cm = mock_async_session()
    monkeypatch.setattr(server_controllers, "async_session", lambda: cm)
    monkeypatch.setattr(
        ModelInstance, "all_by_fields", AsyncMock(return_value=[instance])
    )
    monkeypatch.setattr(Model, "all_by_fields", AsyncMock(return_value=[model]))
    publish_mock = AsyncMock()
    notify_mock = AsyncMock()
    monkeypatch.setattr(server_controllers.event_bus, "publish", publish_mock)
    monkeypatch.setattr(server_controllers, "notify_model_route_target", notify_mock)

    controller = server_controllers.WorkerController.__new__(
        server_controllers.WorkerController
    )
    event = Event(
        type=EventType.UPDATED,
        data=worker,
        changed_fields={
            "status": (
                [WorkerStatus(proxy_ready=old_ready)],
                [WorkerStatus(proxy_ready=new_ready)],
            )
        },
    )
    await controller._notify_relatives(event)

    if expect_notify:
        notify_mock.assert_awaited_once()
        called_event = notify_mock.await_args.kwargs["event"]
        assert called_event.changed_fields["worker_proxy_ready"] == (
            old_ready,
            new_ready,
        )
    else:
        notify_mock.assert_not_awaited()


@pytest.mark.parametrize(
    ("proxy_mode", "unreachable", "extra", "expected"),
    [
        (ModelInstanceProxyModeEnum.WORKER, False, {}, False),
        (ModelInstanceProxyModeEnum.WORKER, False, {"status": None}, False),
        (
            ModelInstanceProxyModeEnum.WORKER,
            False,
            {"status": SimpleNamespace(proxy_ready=None)},
            False,
        ),
        (
            ModelInstanceProxyModeEnum.WORKER,
            False,
            {"status": SimpleNamespace(proxy_ready=False)},
            True,
        ),
        (
            ModelInstanceProxyModeEnum.WORKER,
            False,
            {"status": SimpleNamespace(proxy_ready=True)},
            False,
        ),
        (ModelInstanceProxyModeEnum.WORKER, True, {}, True),
        (ModelInstanceProxyModeEnum.DIRECT, True, {}, False),
    ],
)
def test_inference_proxy_unavailable_handles_lightweight_worker_stubs(
    proxy_mode, unreachable, extra, expected
):
    stub = SimpleNamespace(
        proxy_mode=proxy_mode,
        unreachable=unreachable,
        state=WorkerStateEnum.READY,
        maintenance=None,
        **extra,
    )
    assert inference_proxy_unavailable(stub) is expected
