from unittest.mock import Mock

import pytest

from e2e.utils.client import GPUStackClient


@pytest.fixture
def client():
    instance = GPUStackClient(base_url="http://gpustack.test")
    yield instance
    instance.close()


def test_restart_model_uses_restart_endpoint(client):
    response = Mock()
    response.json.return_value = {"restarted": True}
    client._request = Mock(return_value=response)

    assert client.restart_model(7) == {"restarted": True}
    client._request.assert_called_once_with("POST", "/v2/models/7/restart")


def test_get_model_instance_log_options_uses_options_endpoint(client):
    response = Mock()
    response.json.return_value = {"workers": []}
    client._request = Mock(return_value=response)

    assert client.get_model_instance_log_options(7) == {"workers": []}
    client._request.assert_called_once_with("GET", "/v2/model-instances/7/log-options")


@pytest.mark.parametrize(
    "kwargs,expected_params",
    [
        ({}, {"tail": 100}),
        ({"previous": True}, {"tail": 100, "previous": "true"}),
        (
            {"worker_id": 3, "source": "engine", "tail": 5},
            {"tail": 5, "worker_id": 3, "source": "engine"},
        ),
    ],
)
def test_get_model_instance_logs_passes_query_parameters(
    client, kwargs, expected_params
):
    response = Mock()
    response.text = "log output"
    client._request = Mock(return_value=response)

    assert client.get_model_instance_logs(7, **kwargs) == "log output"
    client._request.assert_called_once_with(
        "GET",
        "/v2/model-instances/7/logs",
        params=expected_params,
    )
