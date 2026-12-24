import asyncio
import logging
from unittest.mock import AsyncMock

import pytest

import gpustack.server.metrics_collector as mc
from gpustack.server import app as server_app
from gpustack.server.app import create_app
from gpustack.server.server import Server
from gpustack.utils import process as process_utils


@pytest.mark.asyncio
async def test_flush_gateway_metrics_loop_survives_error(monkeypatch):
    """A flush error must not escape the loop. If it did, the exception would
    propagate through the server's asyncio.gather and crash the whole process;
    the loop should log and retry on the next tick.
    """
    calls = {"flush": 0, "sleep": 0}

    async def _boom():
        calls["flush"] += 1
        raise RuntimeError("db unavailable")

    async def _sleep(_seconds):
        calls["sleep"] += 1
        # End the otherwise-infinite loop the way a real shutdown would.
        if calls["sleep"] >= 2:
            raise asyncio.CancelledError()

    monkeypatch.setattr(mc, "flush_gateway_metrics", _boom)
    monkeypatch.setattr("gpustack.server.metrics_collector.asyncio.sleep", _sleep)

    with pytest.raises(asyncio.CancelledError):
        await mc.flush_gateway_metrics_to_db()

    # Iteration 1: sleep ok -> flush raised -> swallowed; iteration 2: sleep
    # raises CancelledError, which propagates (clean shutdown).
    assert calls["flush"] == 1


@pytest.mark.asyncio
async def test_drain_gateway_metrics_flusher_waits_for_in_flight_and_flushes(
    monkeypatch,
):
    """Stopping the periodic flusher via stop event lets an in-flight DB write
    complete and then executes a final flush for remaining buffered reports."""
    monkeypatch.setattr(mc, "FLUSH_INTERVAL_SECONDS", 0.01)
    writing = asyncio.Event()
    release = asyncio.Event()
    calls = []

    async def _slow_flush():
        calls.append("start")
        writing.set()
        await release.wait()
        calls.append("done")

    monkeypatch.setattr(mc, "flush_gateway_metrics", _slow_flush)
    stop = asyncio.Event()
    flusher = asyncio.create_task(mc.flush_gateway_metrics_to_db(stop))
    await writing.wait()
    asyncio.get_running_loop().call_soon(release.set)

    await mc.drain_gateway_metrics_flusher(stop, flusher, budget_seconds=1.0)

    assert flusher.done()
    assert calls == ["start", "done", "start", "done"]


@pytest.mark.asyncio
async def test_drain_gateway_metrics_flusher_bounds_wedged_flush(monkeypatch, caplog):
    """A flush stuck on an unavailable database must not block server shutdown
    past the drain budget and must log the remaining unflushed count."""
    monkeypatch.setattr(mc, "FLUSH_INTERVAL_SECONDS", 0.01)
    writing = asyncio.Event()

    async def _wedged_flush():
        writing.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(mc, "flush_gateway_metrics", _wedged_flush)
    stop = asyncio.Event()
    flusher = asyncio.create_task(mc.flush_gateway_metrics_to_db(stop))
    await writing.wait()

    async with mc.gateway_buffers_lock:
        mc.gateway_details_buffer.clear()
        mc.gateway_details_buffer.append(mc.ModelUsageMetrics(model="lab-qwen"))
    try:
        with caplog.at_level(logging.ERROR, logger=mc.__name__):
            await mc.drain_gateway_metrics_flusher(stop, flusher, budget_seconds=0.1)
    finally:
        async with mc.gateway_buffers_lock:
            mc.gateway_details_buffer.clear()

    assert flusher.done()
    assert "did not finish within the shutdown budget" in caplog.text
    assert "No shutdown budget left for the final gateway metrics flush." in caplog.text
    assert "1 detail usage reports" in caplog.text


@pytest.mark.asyncio
async def test_app_lifespan_drains_gateway_metrics_on_shutdown(config, monkeypatch):
    """Exiting FastAPI lifespan must invoke the registered metrics drain hook."""
    monkeypatch.delenv("GPUSTACK_RUN_DIR", raising=False)
    monkeypatch.setattr(server_app.ui, "register", lambda app: None)
    monkeypatch.setattr(server_app, "patch_docs", lambda *args: None)
    cfg = config.model_copy(update={"disable_tracing": True})
    app = create_app(cfg)
    drain = AsyncMock()
    app.state.drain_gateway_metrics = drain

    async with app.router.lifespan_context(app):
        drain.assert_not_awaited()

    drain.assert_awaited_once()


@pytest.mark.asyncio
async def test_server_drain_gateway_metrics_is_idempotent(config, monkeypatch):
    """Calling _drain_gateway_metrics from both lifespan and signal teardown
    must drain only once."""
    drain_mock = AsyncMock()
    monkeypatch.setattr(
        "gpustack.server.server.drain_gateway_metrics_flusher", drain_mock
    )
    server = Server(config=config, worker_process=None)
    server._gateway_metrics_stop = asyncio.Event()

    await server._drain_gateway_metrics()
    await server._drain_gateway_metrics()

    drain_mock.assert_awaited_once()


@pytest.mark.asyncio
async def test_shutdown_event_loop_runs_hook_before_cancelling_tasks(monkeypatch):
    """Pre-cancel shutdown hooks must run before sibling tasks are cancelled
    so an in-flight metrics flush can complete cleanly."""
    events = []
    ready = asyncio.Event()
    terminated = []

    async def _worker():
        ready.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            events.append("cancelled")
            raise

    async def _on_shutdown():
        events.append("hook")

    monkeypatch.setattr(
        process_utils,
        "handle_termination_signal",
        lambda sig=None: terminated.append(sig),
    )
    original_set = process_utils.threading_stop_event.is_set()
    task = asyncio.create_task(_worker())
    await ready.wait()
    try:
        await process_utils.shutdown_event_loop(
            sig=15,
            loop=asyncio.get_running_loop(),
            on_shutdown=_on_shutdown,
        )
    finally:
        if not original_set:
            process_utils.threading_stop_event.clear()

    assert events == ["hook", "cancelled"]
    assert terminated == [15]
    assert task.cancelled()
