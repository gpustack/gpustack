import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from httpx import ASGITransport, AsyncClient

from gpustack.api.auth import GATEWAY_AUTH_TOKEN_HEADER
from gpustack.routes import gateway_metrics
from gpustack.server import metrics_collector
from gpustack.usage_ingest import create_usage_ingest_app

_REPORT = {"model": "qwen3-4b", "input_token": 10, "output_token": 5}


@pytest.fixture
def ingest(config, monkeypatch):
    connect_db = AsyncMock()
    flush = AsyncMock()
    monkeypatch.setattr("gpustack.usage_ingest.connect_db", connect_db)
    monkeypatch.setattr("gpustack.usage_ingest.flush_gateway_metrics", flush)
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

    return SimpleNamespace(app=app, client=client, connect_db=connect_db, flush=flush)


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

    ingest.connect_db.assert_awaited_once()
    # Reports acknowledged before shutdown are written out on exit.
    ingest.flush.assert_awaited_once()


@pytest.mark.asyncio
async def test_shutdown_lets_an_in_flight_flush_finish(config, monkeypatch):
    """The periodic flush drains the buffers before it writes; stopping the
    loop must wait for that write rather than cancel it, or the drained batch
    is lost before the final flush runs."""
    monkeypatch.setattr("gpustack.usage_ingest.FLUSH_INTERVAL_SECONDS", 0.01)
    monkeypatch.setattr("gpustack.usage_ingest.connect_db", AsyncMock())
    writing = asyncio.Event()
    release = asyncio.Event()
    calls = []

    async def slow_flush():
        calls.append("start")
        writing.set()
        await release.wait()
        calls.append("done")

    monkeypatch.setattr("gpustack.usage_ingest.flush_gateway_metrics", slow_flush)
    app = create_usage_ingest_app(config)

    async with app.router.lifespan_context(app):
        await writing.wait()
        # Lifespan exit sets stop while the flush above is still writing.
        asyncio.get_running_loop().call_soon(release.set)

    assert calls == ["start", "done", "start", "done"]


@pytest.mark.asyncio
async def test_shutdown_reports_reports_it_could_not_write(config, monkeypatch, caplog):
    """A shutdown flush that fails cannot retry; the count of what was not
    written is the only trace of it, so it has to be in the log."""
    monkeypatch.setattr("gpustack.usage_ingest.connect_db", AsyncMock())
    monkeypatch.setattr("gpustack.usage_ingest.FLUSH_INTERVAL_SECONDS", 0.01)

    async def failing_flush():
        raise RuntimeError("database gone")

    monkeypatch.setattr("gpustack.usage_ingest.flush_gateway_metrics", failing_flush)
    app = create_usage_ingest_app(config)
    # The buffers are process-wide; other tests may have left reports in them.
    async with metrics_collector.gateway_buffers_lock:
        metrics_collector.gateway_metrics_buffer.clear()
        metrics_collector.gateway_details_buffer.clear()
        metrics_collector.gateway_details_buffer.append(
            metrics_collector.ModelUsageMetrics(model="qwen3-4b")
        )
    try:
        with caplog.at_level("ERROR", logger="gpustack.usage_ingest"):
            async with app.router.lifespan_context(app):
                pass
    finally:
        async with metrics_collector.gateway_buffers_lock:
            metrics_collector.gateway_details_buffer.clear()

    assert "0 rollup and 1 detail usage reports" in caplog.text


@pytest.mark.asyncio
async def test_shutdown_does_not_wait_forever_for_a_wedged_flush(
    config, monkeypatch, caplog
):
    """A flush stuck on a dead peer must not stall s6's stop sequence until
    the supervisor kills the process; shutdown gives up after a bound."""
    monkeypatch.setattr("gpustack.usage_ingest.connect_db", AsyncMock())
    monkeypatch.setattr("gpustack.usage_ingest.FLUSH_INTERVAL_SECONDS", 0.01)
    monkeypatch.setattr("gpustack.usage_ingest._SHUTDOWN_BUDGET_SECONDS", 0.2)
    writing = asyncio.Event()
    calls = []

    async def wedged_flush():
        # Every flush wedges, the final one included: neither may hang shutdown.
        calls.append(1)
        writing.set()
        await asyncio.Event().wait()

    monkeypatch.setattr("gpustack.usage_ingest.flush_gateway_metrics", wedged_flush)
    app = create_usage_ingest_app(config)

    with caplog.at_level("ERROR", logger="gpustack.usage_ingest"):
        async with app.router.lifespan_context(app):
            await writing.wait()

    assert "did not finish within the shutdown budget" in caplog.text
    # The wedged flush ate the whole budget, so there is nothing left for the
    # final one; that is reported rather than waited on.
    assert "No shutdown budget left for the final flush" in caplog.text


@pytest.mark.asyncio
async def test_serve_exits_nonzero_when_the_server_never_started(config, monkeypatch):
    """uvicorn only logs a failed lifespan and returns; a zero exit would tell
    s6 not to restart while the gateway keeps routing reports here."""
    import gpustack.usage_ingest as usage_ingest

    class _Server:
        started = False

        def __init__(self, config):
            pass

        async def serve(self):
            pass

    monkeypatch.setattr(usage_ingest.uvicorn, "Server", _Server)

    with pytest.raises(SystemExit) as exit_info:
        await usage_ingest.serve_usage_ingest(config)
    assert exit_info.value.code == 1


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
