import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from gpustack.client.worker_manager_clients import WorkerStatusClient
from gpustack.schemas.workers import WorkerStatus, WorkerStatusPublic
from gpustack.utils.task import watch_reconnect_delay
from gpustack.worker import worker as worker_module
from gpustack.worker import worker_manager as worker_manager_module
from gpustack.worker.model_file_manager import ModelFileManager
from gpustack.worker.serve_manager import ServeManager


def _status_payload() -> WorkerStatusPublic:
    return WorkerStatusPublic(
        hostname="worker-1",
        ip="10.0.0.1",
        ifname="eth0",
        port=10150,
        worker_uuid="worker-uuid-1",
        status=WorkerStatus.get_default_status(),
    )


def test_worker_status_client_include_identity_returns_payload_or_none():
    http = Mock()
    client = SimpleNamespace(get_httpx_client=lambda: http)
    status_client = WorkerStatusClient(client)

    http.post.return_value = SimpleNamespace(
        status_code=200,
        json=lambda: {"id": 7, "me": True, "owner_principal_id": 5},
    )
    payload = status_client.create(_status_payload(), include_identity=True)
    assert payload == {"id": 7, "me": True, "owner_principal_id": 5}
    assert http.post.call_args.kwargs["params"] == {"include_identity": "true"}

    # Backward compatibility: older servers return 204 ignoring include_identity.
    http.post.return_value = SimpleNamespace(status_code=204)
    assert status_client.create(_status_payload(), include_identity=True) is None


def test_worker_manager_sync_updates_timestamp_and_forwards_identity(monkeypatch):
    clock = {"now": 500.0}
    monkeypatch.setattr(worker_manager_module.time, "monotonic", lambda: clock["now"])

    received = []
    manager = object.__new__(worker_manager_module.WorkerManager)
    manager._collector = SimpleNamespace(timed_collect=lambda cs: _status_payload())
    manager._clientset = Mock()
    manager._status_client = Mock()
    manager._on_identity_update = received.append
    manager.last_status_sync_monotonic = None
    manager._status_sync_lock = threading.Lock()
    manager._identity_callback_lock = threading.Lock()

    manager._status_client.create.return_value = {
        "id": 7,
        "name": "worker-7",
        "ip": "10.0.0.7",
        "cluster_id": 2,
        "owner_principal_id": 9,
        "system_principal_id": 12,
        "me": True,
    }
    manager.sync_worker_status()

    assert manager.last_status_sync_monotonic == 500.0
    assert len(received) == 1
    assert received[0]["id"] == 7

    # Failed status sync (transient) does not advance timestamp or notify callback.
    clock["now"] = 530.0
    manager._status_client.create.side_effect = RuntimeError("network error")
    manager.sync_worker_status()
    assert manager.last_status_sync_monotonic == 500.0
    assert len(received) == 1

    # 204 response (None identity) notifies callback so identity can be re-verified.
    clock["now"] = 560.0
    manager._status_client.create.side_effect = None
    manager._status_client.create.return_value = None
    manager.sync_worker_status()
    assert manager.last_status_sync_monotonic == 560.0
    assert received[-1] is None

    # Definitive auth/not-found rejection notifies callback immediately.
    from gpustack.api.exceptions import ForbiddenException

    clock["now"] = 590.0
    manager._status_client.create.side_effect = ForbiddenException(message="deleted")
    manager.sync_worker_status()
    assert manager.last_status_sync_monotonic == 560.0
    assert len(received) == 3 and received[-1] is None


def test_worker_on_identity_unavailable_clears_shared_and_forces_refresh():
    from threading import Lock

    runtime = object.__new__(worker_module.Worker)
    runtime._worker_identity_lock = Lock()
    runtime._shared_worker_identity = (SimpleNamespace(id=7), 100.0)
    runtime._exporter_enabled = True
    runtime._exporter = Mock()

    runtime._on_worker_identity_update(None)
    assert runtime._shared_worker_identity is None
    runtime._exporter.refresh_worker_identity.assert_called_once_with()


def test_worker_heartbeat_skips_after_recent_status_sync_and_falls_back(monkeypatch):
    clock = {"now": 1000.0}
    monkeypatch.setattr(worker_module.time, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(worker_module.envs, "WORKER_HEARTBEAT_INTERVAL", 30)
    monkeypatch.setattr(worker_module.envs, "WORKER_STATUS_SYNC_INTERVAL", 30)

    http = Mock()
    http.post.return_value = SimpleNamespace(status_code=204)
    runtime = object.__new__(worker_module.Worker)
    runtime._worker_id = 7
    runtime._clientset = SimpleNamespace(
        http_client=SimpleNamespace(get_httpx_client=lambda: http)
    )
    runtime._worker_manager = SimpleNamespace(last_status_sync_monotonic=None)

    # No status sync yet: heartbeat must be sent.
    runtime._heartbeat()
    assert http.post.call_count == 1

    # Recent status sync within skip window: heartbeat is skipped.
    runtime._worker_manager.last_status_sync_monotonic = 980.0
    runtime._heartbeat()
    assert http.post.call_count == 1

    # Stale status sync beyond skip window: heartbeat resumes.
    clock["now"] = 1016.0
    runtime._heartbeat()
    assert http.post.call_count == 2


def test_worker_heartbeat_never_skips_when_status_sync_is_less_frequent(monkeypatch):
    clock = {"now": 1000.0}
    monkeypatch.setattr(worker_module.time, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(worker_module.envs, "WORKER_HEARTBEAT_INTERVAL", 90)
    monkeypatch.setattr(worker_module.envs, "WORKER_STATUS_SYNC_INTERVAL", 300)

    http = Mock()
    http.post.return_value = SimpleNamespace(status_code=204)
    runtime = object.__new__(worker_module.Worker)
    runtime._worker_id = 7
    runtime._clientset = SimpleNamespace(
        http_client=SimpleNamespace(get_httpx_client=lambda: http)
    )
    runtime._worker_manager = SimpleNamespace(last_status_sync_monotonic=990.0)

    runtime._heartbeat()
    assert http.post.call_count == 1


def test_watch_reconnect_delay_within_bounds():
    samples = [watch_reconnect_delay(2.0, 10.0) for _ in range(50)]
    assert all(2.0 <= delay <= 10.0 for delay in samples)
    assert len(set(samples)) > 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "manager, watch, resource",
    [
        (ServeManager, "watch_model_instances_event", "model_instances"),
        (ModelFileManager, "watch_model_files", "model_files"),
    ],
)
async def test_what_places_a_replica_reconnects_within_five_seconds(
    monkeypatch, manager, watch, resource
):
    awatch = AsyncMock(side_effect=[ConnectionError()] * 50 + [asyncio.CancelledError])
    follower = manager.__new__(manager)
    monkeypatch.setattr(manager, "_worker_id", 1, raising=False)
    clientset = SimpleNamespace(**{resource: SimpleNamespace(awatch=awatch)})
    monkeypatch.setattr(manager, "_clientset", clientset, raising=False)
    follower._prerun = lambda: None
    pause = AsyncMock()
    monkeypatch.setattr(asyncio, "sleep", pause)
    await getattr(follower, watch)()
    delays = [call.args[0] for call in pause.await_args_list]
    assert len(delays) == 50
    assert all(2.0 <= delay <= 5.0 for delay in delays)
