import asyncio
import logging
import signal
import socket

import aiohttp
from fastapi import FastAPI
from fastapi.responses import JSONResponse
import pytest
import uvicorn

import gpustack.server.metrics_collector as mc
from gpustack.server import app as server_app
from gpustack.server.app import create_app
from gpustack.server.server import Server
from gpustack.utils import process as process_utils


@pytest.fixture(autouse=True)
def reports_open(monkeypatch):
    """A Server that stops here takes no more reports, but the process goes on.

    The writes replaced here empty the buffer without the IDs that belong to it,
    so each test has IDs of its own.
    """
    monkeypatch.setattr(mc, "_reports_closed", False)
    monkeypatch.setattr(mc, "gateway_details_by_id", {})
    monkeypatch.setattr(mc, "_writing_by_id", {})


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
async def test_app_lifespan_drains_gateway_metrics_before_tracing_teardown(
    config, monkeypatch
):
    """Exiting FastAPI lifespan must drain buffered gateway metrics before
    inference_tracing teardown so slow/unreachable OTLP export cannot starve
    the database flush budget."""
    from contextlib import asynccontextmanager

    monkeypatch.delenv("GPUSTACK_RUN_DIR", raising=False)
    monkeypatch.setattr(server_app.ui, "register", lambda app: None)
    monkeypatch.setattr(server_app, "patch_docs", lambda *args: None)
    events = []

    @asynccontextmanager
    async def _fake_tracing(*_args, **_kwargs):
        try:
            yield None
        finally:
            events.append("tracing_exit")

    monkeypatch.setattr(server_app, "inference_tracing", _fake_tracing)
    cfg = config.model_copy(update={"disable_tracing": True})
    app = create_app(cfg)

    async def _drain():
        events.append("drain_gateway_metrics")

    app.state.drain_gateway_metrics = _drain

    async with app.router.lifespan_context(app):
        assert events == []

    assert events == ["drain_gateway_metrics", "tracing_exit"]


@pytest.mark.asyncio
async def test_server_drain_gateway_metrics_is_single_flight(config, monkeypatch):
    """Concurrent callers (e.g. FastAPI lifespan and signal shutdown) must all
    wait on the same in-flight drain task and execute the flush only once."""
    started = asyncio.Event()
    release = asyncio.Event()
    completed = []
    calls = 0

    async def _slow_drain(stop, flusher, **_kwargs):
        nonlocal calls
        calls += 1
        started.set()
        await release.wait()
        completed.append("drained")

    monkeypatch.setattr(
        "gpustack.server.server.drain_gateway_metrics_flusher", _slow_drain
    )
    server = Server(config=config, worker_process=None)
    server._gateway_metrics_stop = asyncio.Event()

    first = asyncio.create_task(server._drain_gateway_metrics())
    await started.wait()
    second = asyncio.create_task(server._drain_gateway_metrics())
    await asyncio.sleep(0)

    # Second caller must wait until the single drain finishes, not return early.
    assert not first.done()
    assert not second.done()

    release.set()
    await asyncio.gather(first, second)
    # Subsequent call after completion returns immediately without re-running.
    await server._drain_gateway_metrics()

    assert calls == 1
    assert completed == ["drained"]


@pytest.mark.asyncio
async def test_server_graceful_shutdown_waits_for_in_flight_request_before_flushing(
    config, monkeypatch, tmp_path
):
    """Graceful shutdown must let an in-flight HTTP request finish and buffer
    its usage row before the final metrics flush runs."""
    monkeypatch.setenv("GPUSTACK_RUN_DIR", str(tmp_path / "run"))
    request_entered = asyncio.Event()
    release_request = asyncio.Event()
    flushed = []

    async def _fake_flush():
        async with mc.gateway_buffers_lock:
            flushed.extend(mc.gateway_details_buffer)
            mc.gateway_details_buffer.clear()

    monkeypatch.setattr(mc, "flush_gateway_metrics", _fake_flush)
    monkeypatch.setattr(mc, "FLUSH_INTERVAL_SECONDS", 60.0)

    server = Server(config=config, worker_process=None)
    server._write_server_pid_file()
    assert server._pid_file is not None and server._pid_file.exists()

    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        yield
        await server._drain_gateway_metrics()

    app = FastAPI(lifespan=_lifespan)

    @app.post("/v1/chat/completions")
    async def _slow_chat():
        request_entered.set()
        await release_request.wait()
        await mc.accumulate_gateway_metrics(
            [mc.ModelUsageMetrics(model="lab-qwen", request_id="inflight-req-1")]
        )
        return JSONResponse({"ok": True})

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    uv_config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=port,
        access_log=False,
        log_level="error",
        timeout_graceful_shutdown=2,
    )
    uv_server = process_utils.create_managed_uvicorn_server(uv_config)
    server._uvicorn_server = uv_server
    server._gateway_metrics_stop = asyncio.Event()
    server._gateway_metrics_flusher_task = asyncio.create_task(
        mc.flush_gateway_metrics_to_db(server._gateway_metrics_stop)
    )
    server._uvicorn_serve_task = asyncio.create_task(uv_server.serve())

    try:
        for _ in range(100):
            if uv_server.started:
                break
            await asyncio.sleep(0.02)
        assert uv_server.started

        async with aiohttp.ClientSession() as session:
            req_task = asyncio.create_task(
                session.post(f"http://127.0.0.1:{port}/v1/chat/completions")
            )
            await asyncio.wait_for(request_entered.wait(), timeout=2.0)

            shutdown_task = asyncio.create_task(server._graceful_shutdown())
            await asyncio.sleep(0.05)
            # Final flush must not have run while the request is still in-flight.
            assert server._gateway_metrics_drain_task is None
            assert flushed == []

            release_request.set()
            resp = await asyncio.wait_for(req_task, timeout=2.0)
            assert resp.status == 200
            await resp.release()
            await asyncio.wait_for(shutdown_task, timeout=3.0)
    finally:
        if not server._uvicorn_serve_task.done():
            uv_server.should_exit = True
            await asyncio.gather(server._uvicorn_serve_task, return_exceptions=True)
        if not server._gateway_metrics_flusher_task.done():
            server._gateway_metrics_flusher_task.cancel()
            await asyncio.gather(
                server._gateway_metrics_flusher_task, return_exceptions=True
            )
        async with mc.gateway_buffers_lock:
            mc.gateway_details_buffer.clear()

    assert [m.request_id for m in flushed] == ["inflight-req-1"]
    assert not (tmp_path / "run" / "server.pid").exists()


@pytest.mark.asyncio
async def test_add_signal_handlers_in_loop_second_signal_forces_exit(monkeypatch):
    """A second signal delivered while graceful shutdown is in progress must
    immediately force-exit instead of hanging behind a stuck drain hook."""
    registered = {}
    loop = asyncio.get_running_loop()
    monkeypatch.setattr(
        loop,
        "add_signal_handler",
        lambda sig, cb, *args: registered.__setitem__(sig, (cb, args)),
    )
    monkeypatch.setattr(process_utils.platform, "system", lambda: "linux")
    terminated = []
    monkeypatch.setattr(
        process_utils,
        "handle_termination_signal",
        lambda sig=None: terminated.append(sig),
    )

    hook_started = asyncio.Event()
    release_hook = asyncio.Event()

    async def _on_shutdown():
        hook_started.set()
        await release_hook.wait()

    real_all_tasks = asyncio.all_tasks
    test_task = asyncio.current_task()
    monkeypatch.setattr(
        asyncio,
        "all_tasks",
        lambda _loop=None: [t for t in real_all_tasks(_loop) if t is not test_task],
    )

    original_set = process_utils.threading_stop_event.is_set()
    process_utils.add_signal_handlers_in_loop(on_shutdown=_on_shutdown)

    term_cb, term_args = registered[signal.SIGTERM]
    int_cb, int_args = registered[signal.SIGINT]
    try:
        term_cb(*term_args)
        await hook_started.wait()
        assert terminated == []

        # Second signal forces immediate termination while hook is still blocked.
        int_cb(*int_args)
        assert terminated == [signal.SIGINT]

        release_hook.set()
        for task in list(real_all_tasks(loop)):
            if task is not test_task:
                await task
    finally:
        if not original_set:
            process_utils.threading_stop_event.clear()

    assert terminated == [signal.SIGINT, signal.SIGTERM]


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


@pytest.mark.asyncio
async def test_shutdown_event_loop_bounds_uncancellable_task_and_graceful_exit(
    monkeypatch, caplog
):
    """A task that ignores cancellation must not hang shutdown past
    gather_timeout, and graceful_exit=True must terminate child processes and
    exit with status 0 instead of re-raising SIGTERM."""
    ready = asyncio.Event()
    release = asyncio.Event()
    failing_ready = asyncio.Event()

    async def _stubborn():
        ready.set()
        while not release.is_set():
            try:
                await release.wait()
            except asyncio.CancelledError:
                pass

    async def _failing_on_cancel():
        failing_ready.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            raise RuntimeError("cleanup boom")

    child_term = []
    exit_codes = []
    monkeypatch.setattr(
        process_utils,
        "terminate_child_processes",
        lambda pid: child_term.append(pid),
    )
    monkeypatch.setattr(
        process_utils.os,
        "_exit",
        lambda code: exit_codes.append(code),
    )
    monkeypatch.setattr(
        process_utils,
        "handle_termination_signal",
        lambda sig=None: pytest.fail("graceful_exit should not re-signal"),
    )

    real_all_tasks = asyncio.all_tasks
    test_task = asyncio.current_task()
    monkeypatch.setattr(
        asyncio,
        "all_tasks",
        lambda _loop=None: [t for t in real_all_tasks(_loop) if t is not test_task],
    )

    original_set = process_utils.threading_stop_event.is_set()
    stubborn = asyncio.create_task(_stubborn())
    failing = asyncio.create_task(_failing_on_cancel(), name="failing-cleanup")
    await asyncio.gather(ready.wait(), failing_ready.wait())
    try:
        with caplog.at_level(logging.WARNING, logger=process_utils.__name__):
            await process_utils.shutdown_event_loop(
                sig=signal.SIGTERM,
                loop=asyncio.get_running_loop(),
                graceful_exit=True,
                gather_timeout=0.05,
            )
    finally:
        release.set()
        await asyncio.gather(stubborn, failing, return_exceptions=True)
        if not original_set:
            process_utils.threading_stop_event.clear()

    assert (
        "Task failing-cleanup failed during shutdown: RuntimeError('cleanup boom')"
        in caplog.text
    )
    assert "Timed out after 0.1s waiting for 1 task(s) to cancel" in caplog.text
    assert len(child_term) == 1
    assert exit_codes == [0]


def test_create_managed_uvicorn_server_disables_capture_signals(monkeypatch):
    """create_managed_uvicorn_server leaves signal handling exclusively to
    add_signal_handlers_in_loop so uvicorn never overrides or re-raises SIGTERM,
    without rewriting custom uvicorn.Server subclasses."""
    from gpustack.exporter import exporter as exporter_module
    from gpustack.worker import worker as worker_module

    assert (
        worker_module.create_managed_uvicorn_server
        is process_utils.create_managed_uvicorn_server
    )
    assert (
        exporter_module.create_managed_uvicorn_server
        is process_utils.create_managed_uvicorn_server
    )
    srv = process_utils.create_managed_uvicorn_server(uvicorn.Config(FastAPI()))
    with srv.capture_signals():
        assert srv._captured_signals == []

    class _CustomServer(uvicorn.Server):
        pass

    monkeypatch.setattr(process_utils.uvicorn, "Server", _CustomServer)
    custom = process_utils.create_managed_uvicorn_server(uvicorn.Config(FastAPI()))
    assert isinstance(custom, _CustomServer)
    assert custom.capture_signals != process_utils._noop_capture_signals


@pytest.mark.asyncio
async def test_server_and_metric_exporter_share_loop_without_spurious_second_signal(
    config, monkeypatch, tmp_path
):
    """Running MetricExporter in the Server's main-thread event loop alongside
    add_signal_handlers_in_loop must not install a competing uvicorn signal
    handler or re-raise SIGTERM while an in-flight request drains and flushes."""
    from contextlib import asynccontextmanager
    from gpustack.exporter import exporter as exporter_module

    monkeypatch.setenv("GPUSTACK_RUN_DIR", str(tmp_path / "run"))
    request_entered = asyncio.Event()
    release_request = asyncio.Event()
    flushed = []
    exit_codes = []
    forced = []
    child_term = []

    async def _fake_flush():
        async with mc.gateway_buffers_lock:
            flushed.extend(mc.gateway_details_buffer)
            mc.gateway_details_buffer.clear()

    monkeypatch.setattr(mc, "flush_gateway_metrics", _fake_flush)
    monkeypatch.setattr(mc, "FLUSH_INTERVAL_SECONDS", 60.0)
    monkeypatch.setattr(
        process_utils,
        "handle_termination_signal",
        lambda sig=None: forced.append(sig),
    )
    monkeypatch.setattr(
        process_utils,
        "terminate_child_processes",
        lambda pid: child_term.append(pid),
    )
    monkeypatch.setattr(
        process_utils.os,
        "_exit",
        lambda code: exit_codes.append(code),
    )
    monkeypatch.setattr(exporter_module.REGISTRY, "register", lambda _c: None)

    def _free_port() -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            return s.getsockname()[1]

    api_port = _free_port()
    metrics_port = _free_port()
    server = Server(
        config=config.model_copy(update={"metrics_port": metrics_port}),
        worker_process=None,
    )

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        try:
            yield
        finally:
            await server._drain_gateway_metrics()

    app = FastAPI(lifespan=_lifespan)

    @app.post("/v1/chat/completions")
    async def _slow_chat():
        request_entered.set()
        await release_request.wait()
        await mc.accumulate_gateway_metrics(
            [mc.ModelUsageMetrics(model="lab-qwen", request_id="exporter-sigterm-1")]
        )
        return JSONResponse({"ok": True})

    uv_config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=api_port,
        access_log=False,
        log_level="error",
        timeout_graceful_shutdown=2,
    )
    uv_server = process_utils.create_managed_uvicorn_server(uv_config)
    server._uvicorn_server = uv_server
    server._gateway_metrics_stop = asyncio.Event()
    server._gateway_metrics_flusher_task = asyncio.create_task(
        mc.flush_gateway_metrics_to_db(server._gateway_metrics_stop)
    )
    server._uvicorn_serve_task = asyncio.create_task(uv_server.serve())
    process_utils.add_signal_handlers_in_loop(
        on_shutdown=server._graceful_shutdown,
        graceful_exit=True,
        gather_timeout=1.0,
    )
    exporter = exporter_module.MetricExporter(cfg=server._config)
    exporter_task = asyncio.create_task(exporter.start())

    loop = asyncio.get_running_loop()
    real_all_tasks = asyncio.all_tasks
    test_task = asyncio.current_task()
    monkeypatch.setattr(
        asyncio,
        "all_tasks",
        lambda _loop=None: [t for t in real_all_tasks(_loop) if t is not test_task],
    )
    original_set = process_utils.threading_stop_event.is_set()
    original_sigterm = signal.getsignal(signal.SIGTERM)
    original_sigint = signal.getsignal(signal.SIGINT)
    try:
        for _ in range(100):
            if uv_server.started:
                break
            await asyncio.sleep(0.02)
        assert uv_server.started
        # Wait until MetricExporter is serving on its port so its uvicorn
        # server is actively inside capture_signals().
        async with aiohttp.ClientSession() as probe_session:
            for _ in range(100):
                try:
                    async with probe_session.get(
                        f"http://127.0.0.1:{metrics_port}/metrics"
                    ) as r:
                        if r.status == 200:
                            break
                except aiohttp.ClientError:
                    await asyncio.sleep(0.02)

        async with aiohttp.ClientSession() as session:
            req_task = asyncio.create_task(
                session.post(f"http://127.0.0.1:{api_port}/v1/chat/completions")
            )
            await asyncio.wait_for(request_entered.wait(), timeout=2.0)

            # Deliver a real SIGTERM to this process while both API server
            # and MetricExporter are serving on the same event loop.
            import os as _os

            _os.kill(_os.getpid(), signal.SIGTERM)
            await asyncio.sleep(0.05)
            assert exit_codes == []
            assert flushed == []

            release_request.set()
            resp = await asyncio.wait_for(req_task, timeout=2.0)
            assert resp.status == 200
            await resp.release()

            # Wait for the signal-triggered shutdown_event_loop task to finish.
            for _ in range(100):
                if exit_codes:
                    break
                await asyncio.sleep(0.02)
    finally:
        loop.remove_signal_handler(signal.SIGTERM)
        loop.remove_signal_handler(signal.SIGINT)
        signal.signal(signal.SIGTERM, original_sigterm)
        signal.signal(signal.SIGINT, original_sigint)
        for task in (
            exporter_task,
            server._uvicorn_serve_task,
            server._gateway_metrics_flusher_task,
        ):
            if not task.done():
                task.cancel()
        await asyncio.gather(
            exporter_task,
            server._uvicorn_serve_task,
            server._gateway_metrics_flusher_task,
            return_exceptions=True,
        )
        async with mc.gateway_buffers_lock:
            mc.gateway_details_buffer.clear()
        if not original_set:
            process_utils.threading_stop_event.clear()

    assert [m.request_id for m in flushed] == ["exporter-sigterm-1"]
    assert forced == []
    assert len(child_term) == 1
    assert exit_codes == [0]
