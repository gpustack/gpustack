from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from gpustack.api import exceptions
from gpustack.api.auth import GATEWAY_AUTH_TOKEN_HEADER
from gpustack.routes import gateway_metrics
from gpustack.routes.routes import api_router


def test_hot_internal_routes_precede_management_routes():
    paths = [getattr(route, "path", "") for route in api_router.routes]
    metrics_idx = paths.index("/v2/usage/gateway-metrics")
    token_auth_idx = paths.index("/token-auth")
    heartbeat_idx = paths.index("/v2/worker-heartbeat")
    status_idx = paths.index("/v2/worker-status")
    models_idx = paths.index("/v2/models")

    assert metrics_idx < models_idx
    assert token_auth_idx < models_idx
    assert heartbeat_idx < models_idx
    assert status_idx < models_idx


@pytest.mark.parametrize(
    ("payload", "expected_count"),
    [
        ({"model": "qwen3-4b", "input_token": 10, "output_token": 5}, 1),
        (
            [
                {"model": "qwen3-4b", "input_token": 10, "output_token": 5},
                {"model": "qwen3-4b", "input_token": 20, "output_token": 8},
            ],
            2,
        ),
        ([], 0),
    ],
)
def test_report_gateway_metrics_accepts_single_and_batch_payloads(
    config, monkeypatch, payload, expected_count
):
    accumulate = AsyncMock()
    monkeypatch.setattr(gateway_metrics, "accumulate_gateway_metrics", accumulate)

    app = FastAPI()
    app.state.server_config = config
    exceptions.register_handlers(app)
    app.include_router(gateway_metrics.router, prefix="/v2/usage")
    client = TestClient(app)

    response = client.post(
        "/v2/usage/gateway-metrics",
        json=payload,
        headers={GATEWAY_AUTH_TOKEN_HEADER: config.get_derived_gateway_token()},
    )

    assert response.status_code == 200
    if expected_count == 0:
        accumulate.assert_not_awaited()
    else:
        accumulate.assert_awaited_once()
        (items,) = accumulate.await_args.args
        assert len(items) == expected_count
        assert all(item.model == "qwen3-4b" for item in items)


def test_report_gateway_metrics_rejects_oversized_batch(config, monkeypatch):
    accumulate = AsyncMock()
    monkeypatch.setattr(gateway_metrics, "accumulate_gateway_metrics", accumulate)

    app = FastAPI()
    app.state.server_config = config
    exceptions.register_handlers(app)
    app.include_router(gateway_metrics.router, prefix="/v2/usage")
    client = TestClient(app)

    oversized = [
        {"model": "qwen3-4b", "input_token": 1, "output_token": 1}
        for _ in range(gateway_metrics.MAX_GATEWAY_METRICS_BATCH_SIZE + 1)
    ]
    response = client.post(
        "/v2/usage/gateway-metrics",
        json=oversized,
        headers={GATEWAY_AUTH_TOKEN_HEADER: config.get_derived_gateway_token()},
    )

    assert response.status_code == 422
    accumulate.assert_not_awaited()


def test_report_gateway_metrics_rejects_missing_gateway_token(config):
    app = FastAPI()
    app.state.server_config = config
    exceptions.register_handlers(app)
    app.include_router(gateway_metrics.router, prefix="/v2/usage")
    client = TestClient(app)

    response = client.post(
        "/v2/usage/gateway-metrics",
        json={"model": "qwen3-4b", "input_token": 10, "output_token": 5},
    )

    assert response.status_code == 401
