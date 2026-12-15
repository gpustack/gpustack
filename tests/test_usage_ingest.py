import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from httpx import ASGITransport, AsyncClient

from gpustack.api.auth import GATEWAY_AUTH_TOKEN_HEADER
from gpustack.routes import gateway_metrics
from gpustack.usage_ingest import create_usage_ingest_app

_REPORT = {"model": "qwen3-4b", "input_token": 10, "output_token": 5}


@pytest.fixture
def ingest(config, monkeypatch):
    init_db = AsyncMock()
    flush = AsyncMock()
    monkeypatch.setattr("gpustack.usage_ingest.init_db", init_db)
    monkeypatch.setattr("gpustack.usage_ingest.flush_gateway_metrics", flush)

    async def idle():
        await asyncio.Event().wait()

    # The periodic flush loop would only sleep for its interval here.
    monkeypatch.setattr("gpustack.usage_ingest.flush_gateway_metrics_to_db", idle)
    app = create_usage_ingest_app(config)

    @asynccontextmanager
    async def client():
        # httpx does not run ASGI lifespan, so the startup/shutdown hooks
        # are driven explicitly.
        async with app.router.lifespan_context(app):
            async with AsyncClient(
                transport=ASGITransport(app=app), base_url="http://ingest"
            ) as c:
                yield c

    return SimpleNamespace(app=app, client=client, init_db=init_db, flush=flush)


@pytest.mark.asyncio
async def test_usage_ingest_app_accepts_gateway_reports(ingest, monkeypatch):
    accumulate = AsyncMock()
    monkeypatch.setattr(gateway_metrics, "accumulate_gateway_metrics", accumulate)
    token = ingest.app.state.server_config.get_derived_gateway_token()

    async with ingest.client() as client:
        response = await client.post(
            "/v2/usage/gateway-metrics",
            json=[_REPORT],
            headers={GATEWAY_AUTH_TOKEN_HEADER: token},
        )
        assert response.status_code == 200
        (items,) = accumulate.await_args.args
        assert len(items) == 1 and items[0].model == "qwen3-4b"

    ingest.init_db.assert_awaited_once()
    # Reports acknowledged before shutdown are written out on exit.
    ingest.flush.assert_awaited_once()


@pytest.mark.asyncio
async def test_usage_ingest_app_rejects_reports_without_the_gateway_token(ingest):
    async with ingest.client() as client:
        response = await client.post("/v2/usage/gateway-metrics", json=[_REPORT])
        assert response.status_code == 401


@pytest.mark.asyncio
async def test_usage_ingest_app_mounts_only_the_report_and_probe_routes(ingest):
    async with ingest.client() as client:
        assert (await client.get("/healthz")).status_code == 200
        assert (await client.get("/v2/models")).status_code == 404
