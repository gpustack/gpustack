"""A Server a test can send signals to: its own start and its handling of signals,
without a database, a gateway and the background work.

Takes the port, the kind of gate and how the database behaves. Prints what a test wants to know.
"""

import asyncio
import contextlib
import logging
import subprocess
import sys
from types import SimpleNamespace

from fastapi import FastAPI
from starlette.responses import JSONResponse, StreamingResponse

logging.addLevelName(5, "TRACE")
logging.Logger.trace = lambda self, message, *args, **kwargs: None

from gpustack.schemas.config import GatewayModeEnum  # noqa: E402
from gpustack.api.auth import gateway_metrics_token_auth  # noqa: E402
from gpustack.routes import gateway_metrics  # noqa: E402
from gpustack.server.replicas import cold_start  # noqa: E402
from gpustack.server import metrics_collector  # noqa: E402
from gpustack.server import server as module  # noqa: E402
from gpustack.utils.task import run_asyncio  # noqa: E402

TOKEN = "entry-token"


def say(*words) -> None:
    print(*words, flush=True)


class OldGate:
    """One that does not know that it can be asked to stop."""

    def __init__(self):
        self.stopping = asyncio.Event()

    async def handle(self, model_id, scope, receive, send):
        say("waits")
        await self.stopping.wait()
        await JSONResponse(
            {"error": {"type": "server_shutting_down"}},
            503,
            {"x-gpustack-retry-elsewhere": "true"},
        )(scope, receive, send)


class Gate(OldGate):
    async def stop(self):
        self.stopping.set()
        await asyncio.sleep(0.05)


class StuckGate(OldGate):
    async def stop(self):
        say("stuck")
        await asyncio.Event().wait()


class BrokenGate(OldGate):
    async def stop(self):
        raise RuntimeError("broken")


GATES = {"new": Gate, "old": OldGate, "stuck": StuckGate, "broken": BrokenGate}


class Server(module.Server):
    def _run_migrations(self):
        pass

    async def _prepare_data(self):
        pass

    async def _cleanup_orphaned_gateway_data(self):
        pass

    def _validate_configured_model_catalog(self):
        pass

    def _enqueue_operator_process(self):
        pass

    async def _init_coordinator(self, app):
        pass

    async def _preload_change_detector_cache(self):
        pass

    def _start_sub_processes(self):
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        say("child", child.pid)

    async def _start_leader_only_tasks(self):
        async def work():
            try:
                await asyncio.Event().wait()
            finally:
                say("background task ended")

        self._create_async_task(work())

    def _nothing(self, *_args):
        pass

    _write_server_pid_file = _nothing
    _start_benchmark_monitoring_archiver = _nothing
    _start_worker_status_flusher = _nothing
    _start_query_count_logger = _nothing
    _start_default_registry_checker = _nothing
    _start_proxy_servers = _nothing
    _start_extension_plugins = _nothing
    _start_gpustack_operator_subscription = _nothing


async def store(_rollups, details):
    say("written", len(details))


async def store_without_an_answer(_rollups, _details):
    say("writing")
    await asyncio.Event().wait()


async def store_slowly(rollups, details):
    await asyncio.sleep(0.5)
    await store(rollups, details)


DATABASES = {"answers": store, "slow": store_slowly, "hangs": store_without_an_answer}


def create_app(_config) -> FastAPI:
    @contextlib.asynccontextmanager
    async def lifespan(app):
        yield
        await app.state.drain_gateway_metrics()

    app = FastAPI(lifespan=lifespan)
    app.include_router(gateway_metrics.router, prefix="/v2/usage")
    app.dependency_overrides[gateway_metrics_token_auth] = lambda: None
    app.add_middleware(cold_start.ColdStartMiddleware)

    @app.get("/healthz")
    async def healthz():
        return "ok"

    @app.get("/stream")
    async def stream():
        async def parts():
            while True:
                yield b"data: 1\n\n"
                await asyncio.sleep(0.02)

        return StreamingResponse(parts(), media_type="text/event-stream")

    @app.get("/metered")
    async def metered():
        try:
            await asyncio.Event().wait()
        finally:
            report = metrics_collector.ModelUsageMetrics(model="m", request_id="late")
            await metrics_collector.accumulate_gateway_metrics([report])

    return app


async def main(
    port: int, kind: str, database: str, gateway_mode: str = "embedded"
) -> None:
    mode = GatewayModeEnum(gateway_mode)
    config = SimpleNamespace(
        external_auth_insecure_skip_tls_verify=False,
        gateway_mode=mode,
        server_role=lambda: None,
        disable_metrics=False,
        metrics_port=0,
        get_api_port=lambda: port,
        get_gateway_port=lambda: 80,
        get_tls_secret_name=lambda: None,
        get_derived_entry_token=lambda: TOKEN,
    )
    cold_start.get_global_config = lambda: config
    module.create_app = create_app
    metrics_collector.store_usage_metrics = DATABASES[database]
    # A second HTTP server in the same process, as in the product.
    module.MetricExporter.generate_metrics_cache = lambda self: asyncio.sleep(3600)
    module.load_pd_modes = lambda: None
    module.initialize_gateway = lambda _config: None
    module.verify_published_plugin_modules = lambda _config: asyncio.sleep(0)
    module.Server._wait_for_gateway_ready = lambda self: asyncio.sleep(0)

    async def non_ending_refresh(_config):
        say("refresh task started")
        try:
            await asyncio.Event().wait()
        finally:
            say("refresh task ended")

    module.refresh_http_wasm_plugins = non_ending_refresh
    if kind in GATES:
        cold_start.install_gate(GATES[kind]())
    await Server(config, None).start()


if __name__ == "__main__":
    run_asyncio(main(int(sys.argv[1]), *sys.argv[2:]))
