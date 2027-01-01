import asyncio
import logging
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from httpx import ASGITransport, AsyncClient

from gpustack.api.auth import GATEWAY_AUTH_TOKEN_HEADER
from gpustack.routes import gateway_metrics
from gpustack.server import metrics_collector
from gpustack.usage_ingest import FailedRequestAccessFilter, create_usage_ingest_app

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
    monkeypatch.setattr(gateway_metrics, "ingest_gateway_metrics", accumulate)
    token = ingest.app.state.server_config.get_derived_gateway_metrics_token()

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

    assert "1 detail usage reports" in caplog.text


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
async def test_serve_configures_graceful_shutdown_timeout(config, monkeypatch):
    """Uvicorn request draining must be bounded so request draining plus
    lifespan flush draining stay within usage-ingest's s6 timeout-kill."""
    import gpustack.usage_ingest as usage_ingest

    captured = {}

    class _Server:
        started = True

        def __init__(self, uvicorn_config):
            captured["config"] = uvicorn_config

        async def serve(self):
            pass

    monkeypatch.setattr(usage_ingest.uvicorn, "Server", _Server)

    await usage_ingest.serve_usage_ingest(config)

    assert (
        captured["config"].timeout_graceful_shutdown
        == usage_ingest._GRACEFUL_SHUTDOWN_TIMEOUT_SECONDS
    )
    assert isinstance(captured["config"].timeout_graceful_shutdown, int)


@pytest.mark.asyncio
async def test_usage_ingest_app_rejects_missing_and_forwarding_tokens(ingest):
    async with ingest.client() as client:
        response = await client.post("/v2/usage/gateway-metrics", json=[_REPORT])
        assert response.status_code == 401
        token = ingest.app.state.server_config.get_derived_gateway_token()
        response = await client.post(
            "/v2/usage/gateway-metrics",
            json=[_REPORT],
            headers={GATEWAY_AUTH_TOKEN_HEADER: token},
        )
        assert response.status_code == 401


@pytest.mark.asyncio
async def test_usage_ingest_app_mounts_only_the_report_and_probe_routes(ingest):
    async with ingest.client() as client:
        assert (await client.get("/healthz")).status_code == 200
        assert (await client.get("/v2/models")).status_code == 404


@pytest.mark.asyncio
async def test_a_received_report_is_logged_at_debug_only(ingest, monkeypatch, caplog):
    """The receipt line is one per report, so at the request rates this
    endpoint is built for it is the noise an operator has to read the failures
    through."""
    monkeypatch.setattr(gateway_metrics, "ingest_gateway_metrics", AsyncMock())
    token = ingest.app.state.server_config.get_derived_gateway_metrics_token()

    async with ingest.client() as client:
        with caplog.at_level(logging.INFO, logger="gpustack.routes.gateway_metrics"):
            await client.post(
                "/v2/usage/gateway-metrics",
                json=[_REPORT],
                headers={GATEWAY_AUTH_TOKEN_HEADER: token},
            )
        assert "usage ingest received report" not in caplog.text

        with caplog.at_level(logging.DEBUG, logger="gpustack.routes.gateway_metrics"):
            await client.post(
                "/v2/usage/gateway-metrics",
                json=[_REPORT],
                headers={GATEWAY_AUTH_TOKEN_HEADER: token},
            )
        assert "usage ingest received report" in caplog.text


@pytest.mark.asyncio
async def test_log_level_api_needs_the_gateway_token(ingest):
    """The service holds one credential, and the log-level API is no exception:
    an unauthenticated caller must not be able to turn this process's logging
    up and down."""
    root = logging.getLogger()
    original = root.level
    token = ingest.app.state.server_config.get_derived_gateway_token()
    try:
        async with ingest.client() as client:
            denied = await client.put("/debug/log_level", content=b"debug")
            assert denied.status_code == 401
            assert (await client.get("/debug/log_level")).status_code == 401

            allowed = await client.put(
                "/debug/log_level",
                content=b"debug",
                headers={GATEWAY_AUTH_TOKEN_HEADER: token},
            )
            assert allowed.status_code == 200
            assert root.level == logging.DEBUG
            read_back = await client.get(
                "/debug/log_level", headers={GATEWAY_AUTH_TOKEN_HEADER: token}
            )
            assert read_back.json() == "DEBUG"
    finally:
        root.setLevel(original)


@pytest.mark.asyncio
async def test_the_memory_dump_is_out_of_reach_of_the_gateway_token(ingest):
    """The gateway token is a weaker tier than the admin session the server
    mounts its debug router at, and the tracemalloc snapshot is not something
    that tier is meant to reach."""
    token = ingest.app.state.server_config.get_derived_gateway_token()
    async with ingest.client() as client:
        response = await client.get(
            "/debug/memory", headers={GATEWAY_AUTH_TOKEN_HEADER: token}
        )
        assert response.status_code == 404


@pytest.mark.parametrize("status", [200, 204, 400, 422, 499, 500])
def test_the_access_log_keeps_failed_requests_and_drops_the_rest(status):
    """A report that never reached the handler -- a body truncated by a
    cancelled upstream connection, a POST without the gateway token -- is
    visible only here, and the successful lines would bury it."""
    record = logging.LogRecord(
        "uvicorn.access",
        logging.INFO,
        __file__,
        1,
        '%s - "%s %s HTTP/%s" %d',
        ("127.0.0.1:1234", "POST", "/v2/usage/gateway-metrics", "1.1", status),
        None,
    )
    root = logging.getLogger()
    original = root.level
    try:
        root.setLevel(logging.INFO)
        assert FailedRequestAccessFilter().filter(record) is (status >= 400)
        root.setLevel(logging.DEBUG)
        assert FailedRequestAccessFilter().filter(record) is True
    finally:
        root.setLevel(original)


@pytest.mark.parametrize("args", [(), None, ("127.0.0.1:1234",)])
def test_the_access_log_keeps_a_record_whose_status_it_cannot_read(args):
    """A record that carries no status is not a successful request, so it is
    kept: dropping it would hide exactly the line this filter exists for."""
    record = logging.LogRecord(
        "uvicorn.access",
        logging.INFO,
        __file__,
        1,
        "%s",
        args,
        None,
    )
    root = logging.getLogger()
    original = root.level
    try:
        root.setLevel(logging.INFO)
        assert FailedRequestAccessFilter().filter(record) is True
    finally:
        root.setLevel(original)


@pytest.mark.asyncio
async def test_a_mid_body_disconnect_is_logged(ingest, caplog):
    """Uvicorn emits no access record when the client disappears before the
    response starts, so the receive wrapper is the only trace of that POST."""
    token = ingest.app.state.server_config.get_derived_gateway_metrics_token()
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v2/usage/gateway-metrics",
        "raw_path": b"/v2/usage/gateway-metrics",
        "query_string": b"",
        "root_path": "",
        "headers": [
            (b"content-type", b"application/json"),
            (b"content-length", b"100"),
            (GATEWAY_AUTH_TOKEN_HEADER.lower().encode(), token.encode()),
        ],
        "client": ("127.0.0.1", 12345),
        "server": ("ingest", 80),
    }
    messages = iter(
        [
            {"type": "http.request", "body": b'{"model":', "more_body": True},
            {"type": "http.disconnect"},
        ]
    )

    async def receive():
        return next(messages)

    async def send(message):
        pass

    with caplog.at_level(logging.INFO):
        try:
            await ingest.app(scope, receive, send)
        except Exception:
            # Starlette raises ClientDisconnect out of body parsing; the
            # disconnect is logged before that.
            pass

    assert "client disconnected before the request body completed" in caplog.text
    assert (
        "POST /v2/usage/gateway-metrics from 127.0.0.1:12345 after 9 body byte(s)"
        in caplog.text
    )


@pytest.mark.asyncio
async def test_a_complete_request_does_not_log_a_disconnect(ingest, caplog):
    token = ingest.app.state.server_config.get_derived_gateway_metrics_token()

    async with ingest.client() as client:
        with caplog.at_level(logging.INFO):
            response = await client.post(
                "/v2/usage/gateway-metrics",
                json=[_REPORT],
                headers={GATEWAY_AUTH_TOKEN_HEADER: token},
            )

    assert response.status_code == 200
    assert "client disconnected before the request body completed" not in caplog.text
