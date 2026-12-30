"""Unit tests for Allure failure-log attachments."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from e2e.conftest import save_logs_on_failure


def _run_fixture(request, client, config) -> None:
    fixture = save_logs_on_failure.__wrapped__(request, client, config)
    next(fixture)
    with pytest.raises(StopIteration):
        next(fixture)


def test_failure_logs_are_attached_to_allure(monkeypatch):
    request = SimpleNamespace(
        node=SimpleNamespace(name="test_deploy", rep_call=SimpleNamespace(failed=True))
    )
    client = Mock()
    client.list_model_instances.return_value = {
        "items": [
            {"id": 1, "name": "model-a"},
            {"id": 2, "name": "model-b"},
        ]
    }
    client.get_model_instance_logs.side_effect = [
        "engine logs",
        RuntimeError("missing"),
    ]
    config = SimpleNamespace(test=SimpleNamespace(save_logs_on_failure=True))
    attach = Mock()
    monkeypatch.setattr("e2e.conftest.allure.attach", attach)

    _run_fixture(request, client, config)

    attach.assert_called_once()
    content = attach.call_args.args[0]
    assert "Instance 1 (model-a)" in content
    assert "engine logs" in content
    assert "Instance 2 (model-b)" in content
    assert "Failed to get logs: missing" in content
    assert attach.call_args.kwargs["name"] == "Model instance logs"


@pytest.mark.parametrize("enabled,failed", [(False, True), (True, False)])
def test_failure_logs_are_only_attached_for_enabled_failures(
    monkeypatch, enabled, failed
):
    request = SimpleNamespace(
        node=SimpleNamespace(
            name="test_deploy", rep_call=SimpleNamespace(failed=failed)
        )
    )
    client = Mock()
    config = SimpleNamespace(test=SimpleNamespace(save_logs_on_failure=enabled))
    attach = Mock()
    monkeypatch.setattr("e2e.conftest.allure.attach", attach)

    _run_fixture(request, client, config)

    client.list_model_instances.assert_not_called()
    attach.assert_not_called()
