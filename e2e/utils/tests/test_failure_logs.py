"""Unit tests for Allure failure-log attachments."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from e2e.conftest import _attach_model_instance_logs, _maybe_attach_failure_logs


def _config(enabled=True):
    return SimpleNamespace(test=SimpleNamespace(save_logs_on_failure=enabled))


def _item(client=None, uses_client=True):
    funcargs = {"gpustack_client": client} if client is not None else {}
    return SimpleNamespace(
        fixturenames=["gpustack_client"] if uses_client else [],
        funcargs=funcargs,
    )


def test_failure_logs_attach_content_to_allure(monkeypatch):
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
    attach = Mock()
    monkeypatch.setattr("e2e.conftest.allure.attach", attach)

    _attach_model_instance_logs(client)

    attach.assert_called_once()
    content = attach.call_args.args[0]
    assert "Instance 1 (model-a)" in content
    assert "engine logs" in content
    assert "Instance 2 (model-b)" in content
    assert "Failed to get logs: missing" in content
    assert attach.call_args.kwargs["name"] == "Model instance logs"


def test_hook_helper_attaches_once_on_first_failure_report(monkeypatch):
    client = Mock()
    client.list_model_instances.return_value = {"items": []}
    item = _item(client=client)
    rep = SimpleNamespace(failed=True, when="setup")
    attach = Mock()
    monkeypatch.setattr("e2e.conftest.allure.attach", attach)

    _maybe_attach_failure_logs(item, rep, _config(True))
    call_rep = SimpleNamespace(failed=True, when="call")
    _maybe_attach_failure_logs(item, call_rep, _config(True))

    client.list_model_instances.assert_called_once()
    attach.assert_called_once()


@pytest.mark.parametrize("enabled,failed", [(False, True), (True, False)])
def test_failure_logs_are_only_attached_for_enabled_failures(
    monkeypatch, enabled, failed
):
    client = Mock()
    item = _item(client=client)
    rep = SimpleNamespace(failed=failed, when="call")
    attach = Mock()
    monkeypatch.setattr("e2e.conftest.allure.attach", attach)

    _maybe_attach_failure_logs(item, rep, _config(enabled))

    client.list_model_instances.assert_not_called()
    attach.assert_not_called()


def test_failure_without_shared_client_never_queries_or_instantiates_client(
    monkeypatch,
):
    attach = Mock()
    monkeypatch.setattr("e2e.conftest.allure.attach", attach)
    item = _item(client=None, uses_client=False)
    rep = SimpleNamespace(failed=True, when="call")

    _maybe_attach_failure_logs(item, rep, _config(True))

    attach.assert_not_called()


def test_teardown_report_does_not_duplicate_logs(monkeypatch):
    client = Mock()
    item = _item(client=client)
    rep = SimpleNamespace(failed=True, when="teardown")
    attach = Mock()
    monkeypatch.setattr("e2e.conftest.allure.attach", attach)

    _maybe_attach_failure_logs(item, rep, _config(True))

    client.list_model_instances.assert_not_called()
    attach.assert_not_called()


def test_client_errors_during_log_capture_do_not_propagate(monkeypatch):
    client = Mock()
    client.list_model_instances.side_effect = RuntimeError("server gone")
    monkeypatch.setattr("e2e.conftest.allure.attach", Mock())
    item = _item(client=client)
    rep = SimpleNamespace(failed=True, when="call")

    _maybe_attach_failure_logs(item, rep, _config(True))
