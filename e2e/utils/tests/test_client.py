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


def test_stream_retries_once_after_401_relogin():
    import httpx

    from e2e.utils.client import GPUStackClient

    state = {"logins": 0, "stream_calls": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/auth/login":
            state["logins"] += 1
            return httpx.Response(
                200,
                json={"access_token": "t"},
                headers={"Set-Cookie": f"gpustack_session=s{state['logins']}; Path=/"},
            )
        state["stream_calls"] += 1
        if state["stream_calls"] == 1:
            return httpx.Response(401, json={"detail": "expired"})
        body = 'data: {"id":"x"}\n\ndata: [DONE]\n\n'
        return httpx.Response(
            200, content=body.encode(), headers={"Content-Type": "text/event-stream"}
        )

    client = GPUStackClient(base_url="http://gpustack.test", admin_password="pw")
    client._client.close()
    client._client = httpx.Client(
        base_url="http://gpustack.test",
        transport=httpx.MockTransport(handler),
    )
    try:
        chunks = list(
            client._openai_stream_events("/v1/chat/completions", {"model": "m"})
        )
    finally:
        client.close()

    assert chunks == ['{"id":"x"}', "[DONE]"]
    assert state["logins"] == 2
    assert state["stream_calls"] == 2


def test_stream_persistent_401_raises_after_one_relogin():
    import httpx

    from e2e.utils.client import GPUStackClient, GPUStackClientError

    state = {"logins": 0, "stream_calls": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/auth/login":
            state["logins"] += 1
            return httpx.Response(200, json={"ok": True})
        state["stream_calls"] += 1
        return httpx.Response(401, json={"detail": "unauthorized"})

    client = GPUStackClient(base_url="http://gpustack.test", admin_password="pw")
    client._client.close()
    client._client = httpx.Client(
        base_url="http://gpustack.test",
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(GPUStackClientError) as exc:
        list(client._openai_stream_events("/v1/chat/completions", {"model": "m"}))
    client.close()

    assert exc.value.status_code == 401
    assert state["logins"] == 2
    assert state["stream_calls"] == 2
