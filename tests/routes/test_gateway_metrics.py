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


@pytest.mark.parametrize("field", ["started_at", "completed_at"])
def test_report_gateway_metrics_rejects_out_of_range_timestamp_in_batch(
    config, monkeypatch, field
):
    """An out-of-range timestamp anywhere in a batch must fail with HTTP 422
    before mutating either usage buffer."""
    from gpustack.server import metrics_collector as mc

    monkeypatch.setattr(mc, "gateway_metrics_buffer", {})
    monkeypatch.setattr(mc, "gateway_details_buffer", [])

    app = FastAPI()
    app.state.server_config = config
    exceptions.register_handlers(app)
    app.include_router(gateway_metrics.router, prefix="/v2/usage")
    client = TestClient(app)

    batch = [
        {"model": "qwen3-4b", "input_token": 10, "output_token": 5},
        {"model": "qwen3-4b", "input_token": 20, "output_token": 8, field: 10**20},
        {"model": "qwen3-4b", "input_token": 30, "output_token": 9},
    ]
    response = client.post(
        "/v2/usage/gateway-metrics",
        json=batch,
        headers={GATEWAY_AUTH_TOKEN_HEADER: config.get_derived_gateway_token()},
    )

    assert response.status_code == 422
    assert mc.gateway_metrics_buffer == {}
    assert mc.gateway_details_buffer == []


@pytest.mark.asyncio
async def test_accumulate_gateway_metrics_is_atomic_on_normalization_error(monkeypatch):
    """If normalization fails mid-batch, neither shared buffer may contain
    partial mutations from earlier items."""
    from gpustack.server import metrics_collector as mc

    monkeypatch.setattr(mc, "gateway_metrics_buffer", {})
    monkeypatch.setattr(mc, "gateway_details_buffer", [])

    first = mc.ModelUsageMetrics(model="qwen3-4b", input_token=10, output_token=5)
    second = mc.ModelUsageMetrics(model="qwen3-4b", input_token=20, output_token=8)
    # Bypass Pydantic construction to simulate a post-construction failure
    # during batch normalization.
    second.completed_at = 10**20
    third = mc.ModelUsageMetrics(model="qwen3-4b", input_token=30, output_token=9)

    with pytest.raises((OverflowError, OSError, ValueError)):
        await mc.accumulate_gateway_metrics([first, second, third])

    assert mc.gateway_metrics_buffer == {}
    assert mc.gateway_details_buffer == []


@pytest.mark.asyncio
async def test_accumulate_gateway_metrics_clones_rollup_only_on_new_key(monkeypatch):
    """Batch accumulation must keep caller, detail, and rollup entries isolated
    while cloning a rollup copy only when a rollup key is first inserted."""
    from gpustack.server import metrics_collector as mc

    monkeypatch.setattr(mc, "gateway_metrics_buffer", {})
    monkeypatch.setattr(mc, "gateway_details_buffer", [])

    copy_count = 0
    real_model_copy = mc.ModelUsageMetrics.model_copy

    def _counting_copy(self, *args, **kwargs):
        nonlocal copy_count
        copy_count += 1
        return real_model_copy(self, *args, **kwargs)

    monkeypatch.setattr(mc.ModelUsageMetrics, "model_copy", _counting_copy)

    items = [
        mc.ModelUsageMetrics(
            model="qwen3-4b",
            model_id=1,
            model_route_id=2,
            input_token=10,
            output_token=5,
            completed_at=1_757_548_800_000,
            attributes={"app": f"client-{i}"},
        )
        for i in range(5)
    ]
    await mc.accumulate_gateway_metrics(items)

    # 5 detail copies + 1 rollup copy for the single shared aggregation key.
    assert copy_count == 6
    assert len(mc.gateway_details_buffer) == 5
    assert len(mc.gateway_metrics_buffer) == 1
    (rollup,) = mc.gateway_metrics_buffer.values()
    assert rollup.request_count == 5
    assert rollup.input_token == 50
    assert rollup.output_token == 25
    assert rollup.attributes is None
    for i, detail in enumerate(mc.gateway_details_buffer):
        assert detail is not items[i]
        assert detail is not rollup
        assert detail.request_count == 1
        assert detail.attributes == {"app": f"client-{i}"}
