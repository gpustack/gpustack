from types import SimpleNamespace
from unittest.mock import Mock

from gpustack.client.worker_manager_clients import WorkerStatusClient
from gpustack.schemas.workers import WorkerStatus, WorkerStatusPublic
from gpustack.utils.task import watch_reconnect_delay
from gpustack.worker import worker as worker_module
from gpustack.worker import worker_manager as worker_manager_module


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

    # Failed status sync does not advance last_status_sync_monotonic.
    clock["now"] = 530.0
    manager._status_client.create.side_effect = RuntimeError("network error")
    manager.sync_worker_status()
    assert manager.last_status_sync_monotonic == 500.0


def test_worker_heartbeat_skips_after_recent_status_sync_and_falls_back(monkeypatch):
    clock = {"now": 1000.0}
    monkeypatch.setattr(worker_module.time, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(worker_module.envs, "WORKER_HEARTBEAT_INTERVAL", 30)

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


def test_watch_reconnect_delay_within_bounds():
    samples = [watch_reconnect_delay(2.0, 10.0) for _ in range(50)]
    assert all(2.0 <= delay <= 10.0 for delay in samples)
    assert len(set(samples)) > 1
