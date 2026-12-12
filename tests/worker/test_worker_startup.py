import asyncio
import threading
from unittest.mock import AsyncMock, Mock

import pytest

from gpustack.config import registration
from gpustack.worker import worker as worker_module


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


def test_determine_default_registry_cache_is_thread_safe_and_deduplicates(monkeypatch):
    registration.cache.clear()
    probe_calls = 0
    probe_calls_lock = threading.Lock()
    entered = threading.Event()
    release = threading.Event()

    def fake_reachable(address: str) -> bool:
        nonlocal probe_calls
        with probe_calls_lock:
            probe_calls += 1
        entered.set()
        release.wait(timeout=2)
        return address == "https://quay.io"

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
    assert entered.wait(timeout=1.0)
    t2.start()
    release.set()
    t1.join(timeout=2.0)
    t2.join(timeout=2.0)

    assert not errors
    assert results == ["quay.io", "quay.io"]
    # Both threads should share a single pair of registry probes (docker hub + quay).
    assert probe_calls == 2
    registration.cache.clear()


def test_determine_default_registry_short_circuits_and_respects_override(monkeypatch):
    registration.cache.clear()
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
    registration.cache.clear()
