from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from gpustack.api import exceptions
from gpustack.api.auth import GATEWAY_AUTH_TOKEN_HEADER, gateway_token_auth
from gpustack.config.config import Config
from gpustack.gateway import token_usage_plugin
from gpustack.gateway.ext_auth import ext_auth_default_config
from gpustack.server import metrics_collector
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
    monkeypatch.setattr(gateway_metrics, "ingest_gateway_metrics", accumulate)

    app = FastAPI()
    app.state.server_config = config
    exceptions.register_handlers(app)
    app.include_router(gateway_metrics.router, prefix="/v2/usage")
    client = TestClient(app)

    response = client.post(
        "/v2/usage/gateway-metrics",
        json=payload,
        headers={GATEWAY_AUTH_TOKEN_HEADER: config.get_derived_gateway_metrics_token()},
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
    monkeypatch.setattr(gateway_metrics, "ingest_gateway_metrics", accumulate)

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
        headers={GATEWAY_AUTH_TOKEN_HEADER: config.get_derived_gateway_metrics_token()},
    )

    assert response.status_code == 422
    accumulate.assert_not_awaited()


@pytest.mark.parametrize(
    ("payload", "expected_ids"),
    [
        (
            [
                {"model": "qwen3-4b", "access_key": "ak", "api_key_id": 3},
                {"model": "qwen3-4b", "access_key": "ak"},
                {"model": "qwen3-4b", "api_key_id": 5},
            ],
            [3, None, 5],
        ),
        ({"model": "qwen3-4b"}, [None]),
    ],
)
def test_report_gateway_metrics_carries_the_reported_key_id(
    config, monkeypatch, payload, expected_ids
):
    """``api_key_id`` rides the report as sent -- nothing looks it up at
    ingest -- and a report without it (an older plugin) is still accepted."""
    accumulate = AsyncMock()
    monkeypatch.setattr(gateway_metrics, "ingest_gateway_metrics", accumulate)

    app = FastAPI()
    app.state.server_config = config
    exceptions.register_handlers(app)
    app.include_router(gateway_metrics.router, prefix="/v2/usage")
    client = TestClient(app)

    response = client.post(
        "/v2/usage/gateway-metrics",
        json=payload,
        headers={GATEWAY_AUTH_TOKEN_HEADER: config.get_derived_gateway_metrics_token()},
    )

    assert response.status_code == 200
    (items,) = accumulate.await_args.args
    assert [item.api_key_id for item in items] == expected_ids


def test_report_gateway_metrics_asks_for_retry_when_ingest_is_closed(
    config, monkeypatch
):
    ingest = AsyncMock(
        side_effect=gateway_metrics.ReportsClosedError("the server is shutting down")
    )
    monkeypatch.setattr(gateway_metrics, "ingest_gateway_metrics", ingest)
    app = FastAPI()
    app.state.server_config = config
    exceptions.register_handlers(app)
    app.include_router(gateway_metrics.router, prefix="/v2/usage")

    response = TestClient(app).post(
        "/v2/usage/gateway-metrics",
        json={"model": "qwen3-4b", "input_token": 10, "output_token": 5},
        headers={GATEWAY_AUTH_TOKEN_HEADER: config.get_derived_gateway_metrics_token()},
    )

    assert response.status_code == 503
    ingest.assert_awaited_once()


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
    before mutating the usage buffer."""
    from gpustack.server import metrics_collector as mc

    monkeypatch.setattr(mc, "gateway_details_buffer", [])
    monkeypatch.setattr(mc, "gateway_details_by_id", {})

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
        headers={GATEWAY_AUTH_TOKEN_HEADER: config.get_derived_gateway_metrics_token()},
    )

    assert response.status_code == 422
    assert mc.gateway_details_buffer == []
    assert mc.gateway_details_by_id == {}


@pytest.mark.asyncio
async def test_accumulate_gateway_metrics_is_atomic_on_normalization_error(monkeypatch):
    """If normalization fails mid-batch, the shared buffer may not contain
    partial mutations from earlier items."""
    from gpustack.server import metrics_collector as mc

    monkeypatch.setattr(mc, "gateway_details_buffer", [])
    monkeypatch.setattr(mc, "gateway_details_by_id", {})

    first = mc.ModelUsageMetrics(model="qwen3-4b", input_token=10, output_token=5)
    second = mc.ModelUsageMetrics(model="qwen3-4b", input_token=20, output_token=8)
    third = mc.ModelUsageMetrics(model="qwen3-4b", input_token=30, output_token=9)
    # Fail normalization on the second item, after the first has already been
    # prepared: the shared buffers may not keep that partial work.
    real_sanitize = mc._sanitize_media_units
    sanitized = SimpleNamespace(count=0)

    def failing_sanitize(metric):
        sanitized.count += 1
        if sanitized.count == 2:
            raise ValueError("normalization failed")
        real_sanitize(metric)

    monkeypatch.setattr(mc, "_sanitize_media_units", failing_sanitize)

    with pytest.raises(ValueError, match="normalization failed"):
        await mc.accumulate_gateway_metrics([first, second, third])

    assert mc.gateway_details_buffer == []
    assert mc.gateway_details_by_id == {}


@pytest.mark.asyncio
async def test_accumulate_gateway_metrics_clones_each_report(monkeypatch):
    """Batch accumulation must keep the caller's instances untouched while the
    buffer holds one independent copy per report."""
    from gpustack.server import metrics_collector as mc

    monkeypatch.setattr(mc, "gateway_details_buffer", [])
    monkeypatch.setattr(mc, "gateway_details_by_id", {})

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

    # One detail copy per report; rollup copies happen at flush time.
    assert copy_count == 5
    assert len(mc.gateway_details_buffer) == 5
    (rollup,) = mc._rollups_from_details(list(mc.gateway_details_buffer))
    assert rollup.request_count == 5
    assert rollup.input_token == 50
    assert rollup.output_token == 25
    assert rollup.attributes is None
    for i, detail in enumerate(mc.gateway_details_buffer):
        assert detail is not items[i]
        assert detail is not rollup
        assert detail.request_count == 1
        assert detail.attributes == {"app": f"client-{i}"}


@pytest.fixture
def client(config, monkeypatch):
    monkeypatch.setattr(metrics_collector, "gateway_details_by_id", {})
    monkeypatch.setattr(metrics_collector, "gateway_details_buffer", [])
    app = FastAPI()
    app.state.server_config = config
    exceptions.register_handlers(app)
    app.include_router(gateway_metrics.router, prefix="/v2/usage")
    app.get("/gateway-auth", dependencies=[Depends(gateway_token_auth)])(
        lambda: {"ok": True}
    )
    with TestClient(app) as client:
        yield client


@pytest.mark.parametrize("body", [None, {"model": "test", "total_token": 7}])
@pytest.mark.parametrize(
    "credential",
    ["anonymous", "admin", "invalid", "non-ascii", "forwarded", "ext-auth"],
)
def test_user_requests_cannot_report_metrics(client, config, body, credential):
    headers = {}
    if credential == "admin":
        headers["Authorization"] = "Bearer test-admin-key"
    elif credential == "invalid":
        headers[GATEWAY_AUTH_TOKEN_HEADER] = "invalid"
    elif credential == "non-ascii":
        headers[GATEWAY_AUTH_TOKEN_HEADER] = "\u00ff".encode("latin-1")
    elif credential == "forwarded":
        _, spec = token_usage_plugin(config)
        headers.update(spec.defaultConfig["header_add"])
    elif credential == "ext-auth":
        spec = ext_auth_default_config(config, Mock())
        headers.update(spec["authz"]["authorization_request"]["headers_to_add"])
    response = client.post("/v2/usage/gateway-metrics", headers=headers, json=body)
    assert response.status_code == 401
    assert metrics_collector.gateway_details_buffer == []
    assert metrics_collector.gateway_details_by_id == {}


def test_report_credential_accepts_metrics_without_authorizing_forwarded_requests(
    client, config
):
    _, spec = token_usage_plugin(config)
    headers = spec.defaultConfig["report_header_add"]
    report = {"model": "test", "model_route_id": 3, "total_token": 7, "completed": True}
    response = client.post("/v2/usage/gateway-metrics", headers=headers, json=report)
    assert response.status_code == 200
    assert len(metrics_collector.gateway_details_buffer) == 1
    assert metrics_collector.gateway_details_buffer[0].total_token == 7
    assert client.post("/v2/usage/gateway-metrics", headers=headers).status_code == 422
    assert client.get("/gateway-auth", headers=headers).status_code == 401
    assert (
        client.get(
            "/gateway-auth",
            headers={GATEWAY_AUTH_TOKEN_HEADER: config.get_derived_gateway_token()},
        ).status_code
        == 200
    )


def test_report_credentials_are_separated_and_stable(config, tmp_path):
    same_key = Config(
        token="test",
        jwt_secret_key=config.jwt_secret_key,
        data_dir=str(tmp_path / "same"),
    )
    different_key = Config(
        token="test",
        jwt_secret_key="another-test-key",
        data_dir=str(tmp_path / "different"),
    )
    token = config.get_derived_gateway_metrics_token()
    assert len(token) == 64
    assert token != config.get_derived_gateway_token()
    assert token != config.get_derived_auth_cache_key()
    assert token == same_key.get_derived_gateway_metrics_token()
    assert token != different_key.get_derived_gateway_metrics_token()
