"""Unit tests for worker readiness waits."""

from unittest.mock import Mock

from e2e.utils.wait import wait_for_any_worker_ready


def test_wait_for_any_worker_ready_returns_only_after_registration():
    client = Mock()
    client.list_workers.side_effect = [
        {"items": []},
        {"items": [{"id": 1, "name": "worker-a", "state": "pending"}]},
        {"items": [{"id": 1, "name": "worker-a", "state": "ready"}]},
    ]

    worker = wait_for_any_worker_ready(client, timeout=1, interval=0)

    assert worker["name"] == "worker-a"
    assert client.list_workers.call_count == 3
