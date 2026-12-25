from types import SimpleNamespace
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
        headers={GATEWAY_AUTH_TOKEN_HEADER: config.get_derived_gateway_token()},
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
    real_sanitize = mc._sanitize_image_units
    sanitized = SimpleNamespace(count=0)

    def failing_sanitize(metric):
        sanitized.count += 1
        if sanitized.count == 2:
            raise ValueError("normalization failed")
        real_sanitize(metric)

    monkeypatch.setattr(mc, "_sanitize_image_units", failing_sanitize)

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


def test_report_gateway_metrics_preserves_captured_key_and_consumer_fields(
    config, monkeypatch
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
        json={
            "model": "qwen3-4b",
            "input_token": 14,
            "output_token": 12,
            "user_id": 5,
            "access_key": "ak_org",
            "api_key_id": 31,
            "api_key_name": "org-a-key",
            "api_key_is_custom": False,
            "consumer_principal_id": 42,
        },
        headers={GATEWAY_AUTH_TOKEN_HEADER: config.get_derived_gateway_token()},
    )

    assert response.status_code == 200
    accumulate.assert_awaited_once()
    (items,) = accumulate.await_args.args
    assert len(items) == 1
    assert items[0].api_key_id == 31
    assert items[0].api_key_name == "org-a-key"
    assert items[0].api_key_is_custom is False
    assert items[0].consumer_principal_id == 42


@pytest.mark.asyncio
async def test_enrich_api_key_metrics_captures_org_and_personal_before_delete(
    monkeypatch,
):
    from gpustack.schemas.principals import PrincipalType
    from gpustack.server import db as server_db
    from gpustack.server import metrics_collector as mc
    from gpustack.server import services

    monkeypatch.setattr(server_db, "engine", object())

    org_key = SimpleNamespace(
        id=31,
        name="org-a-key",
        access_key="ak_org",
        is_custom=False,
        owner_principal_id=42,
    )
    all_key = SimpleNamespace(
        id=32,
        name="admin-all-key",
        access_key="ak_all",
        is_custom=True,
        owner_principal_id=None,
    )
    admin_user = SimpleNamespace(id=7, name="admin", kind=PrincipalType.USER)

    class FakeAPIKeyService:
        async def get_by_access_key(self, access_key):
            return {"ak_org": org_key, "ak_all": all_key}.get(access_key)

    class FakeUserService:
        async def get_by_id(self, user_id):
            return admin_user if user_id == 7 else None

    monkeypatch.setattr(services, "APIKeyService", FakeAPIKeyService)
    monkeypatch.setattr(services, "UserService", FakeUserService)

    m_org = mc.ModelUsageMetrics(model="qwen3-4b", user_id=5, access_key="ak_org")
    m_all = mc.ModelUsageMetrics(model="qwen3-4b", user_id=7, access_key="ak_all")
    m_replaced = mc.ModelUsageMetrics(
        model="qwen3-4b",
        user_id=5,
        access_key="ak_org",
        api_key_id=11,
        api_key_name="old-key",
        consumer_principal_id=19,
    )

    await mc.enrich_api_key_metrics([m_org, m_all, m_replaced])

    assert m_org.api_key_id == 31
    assert m_org.api_key_name == "org-a-key"
    assert m_org.api_key_is_custom is False
    assert m_org.consumer_principal_id == 42

    assert m_all.api_key_id == 32
    assert m_all.api_key_name == "admin-all-key"
    assert m_all.api_key_is_custom is True
    assert m_all.consumer_principal_id == 7

    # Pre-captured identity for a replaced key must not be overwritten.
    assert m_replaced.api_key_id == 11
    assert m_replaced.api_key_name == "old-key"
    assert m_replaced.consumer_principal_id == 19
