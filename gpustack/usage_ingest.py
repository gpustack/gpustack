import asyncio
import logging
import sys
from contextlib import asynccontextmanager
from typing import AsyncIterator

import uvicorn
from fastapi import FastAPI

from gpustack.api import exceptions
from gpustack.config.config import Config
from gpustack.routes.gateway_metrics import router as gateway_metrics_router
from gpustack.routes.probes import router as probes_router
from gpustack.schemas.config import GatewayModeEnum
from gpustack.server.init_db import connect_db
from gpustack.server.metrics_collector import (
    FLUSH_INTERVAL_SECONDS,
    flush_gateway_metrics,
    gateway_details_buffer,
    gateway_metrics_buffer,
    gateway_buffers_lock,
)

logger = logging.getLogger(__name__)

# One budget for the whole drain at shutdown, shared by the wait for an
# in-flight periodic flush and the final flush after it. It has to fit
# inside s6's S6_SERVICES_GRACETIME (3s in the container image), or the
# supervisor kills the process mid-flush and the drain buys nothing.
_SHUTDOWN_BUDGET_SECONDS = 2.5


async def _flush_until_stopped(stop: asyncio.Event) -> None:
    """Flush on the shared interval until ``stop`` is set.

    Unlike cancelling a sleeping task, waiting on an event lets a flush that
    is already writing to the database finish: ``flush_gateway_metrics``
    drains the buffers before the write, so cancelling it mid-write would
    lose the batch it drained.
    """
    while True:
        try:
            await asyncio.wait_for(stop.wait(), timeout=FLUSH_INTERVAL_SECONDS)
            return
        except asyncio.TimeoutError:
            pass
        try:
            await flush_gateway_metrics()
        except asyncio.CancelledError:
            raise
        except Exception:
            # Nothing is lost here: a failed flush already put its batch
            # back, and the next tick retries. Log and keep serving reports.
            logger.exception("Error in gateway metrics flush loop")


def create_usage_ingest_app(cfg: Config) -> FastAPI:
    """The usage-report endpoint and nothing else.

    Only the routes the gateway's token-usage plugin needs are mounted. The
    management and inference routers stay out so this process imports and
    runs none of the control plane: the point of the process is that usage
    accounting never shares the server's event loop.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # The server migrated the schema; this process only connects. Running
        # init_db here would drop and recreate shared views under a live API.
        await connect_db(cfg.get_database_url())
        stop = asyncio.Event()
        flusher = asyncio.create_task(_flush_until_stopped(stop))
        try:
            yield
        finally:
            stop.set()
            loop = asyncio.get_running_loop()
            deadline = loop.time() + _SHUTDOWN_BUDGET_SECONDS
            try:
                await asyncio.wait_for(
                    asyncio.shield(flusher),
                    timeout=max(deadline - loop.time(), 0),
                )
            except asyncio.TimeoutError:
                flusher.cancel()
                # Cancelling makes the flush put its batch back and release
                # the database lock; that cleanup is awaited too, but within
                # the same budget, so a stuck cleanup cannot run past the
                # supervisor's deadline. The task is left to finish or die
                # with the loop.
                try:
                    await asyncio.wait_for(
                        asyncio.gather(flusher, return_exceptions=True),
                        timeout=max(deadline - loop.time(), 0.1),
                    )
                except asyncio.TimeoutError:
                    logger.error(
                        "Gateway metrics flush did not stop after cancellation; "
                        "abandoning its cleanup."
                    )
                logger.error(
                    "Gateway metrics flush did not finish within the shutdown "
                    "budget; abandoning it."
                )
            except Exception:
                logger.exception("Gateway metrics flush loop failed on shutdown")
            # Reports accepted before shutdown are already acknowledged to the
            # gateway, which will not send them again; write them out with
            # whatever is left of the same budget.
            remaining = deadline - loop.time()
            if remaining <= 0:
                logger.error("No shutdown budget left for the final flush.")
            else:
                try:
                    await asyncio.wait_for(flush_gateway_metrics(), timeout=remaining)
                except asyncio.TimeoutError:
                    logger.error(
                        "Final gateway metrics flush did not finish within the "
                        "shutdown budget; abandoning it."
                    )
                except Exception:
                    logger.exception("Error flushing gateway metrics on shutdown")
            async with gateway_buffers_lock:
                unflushed = len(gateway_metrics_buffer), len(gateway_details_buffer)
            if unflushed != (0, 0):
                logger.error(
                    "Exiting with %d rollup and %d detail usage reports that "
                    "could not be written to the database.",
                    *unflushed,
                )

    app = FastAPI(
        title="GPUStack Usage Ingest",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.state.server_config = cfg
    exceptions.register_handlers(app)
    app.include_router(gateway_metrics_router, prefix="/v2/usage")
    app.include_router(probes_router)
    return app


async def serve_usage_ingest(cfg: Config) -> None:
    """Serve the usage-report endpoint.

    Binds loopback beside the embedded gateway, which reaches it from the
    same network namespace so nothing outside the host can and the gateway
    token is the only credential it needs; any other gateway mode binds all
    interfaces, as the API server does, behind a deployment's Service.

    Raises:
        SystemExit: The server never started (a failed lifespan, such as an
            unreachable database). uvicorn only logs that and returns, and
            a zero exit would tell s6 not to restart while the gateway keeps
            routing reports here.
    """
    config = uvicorn.Config(
        create_usage_ingest_app(cfg),
        # Same rule as the API server: loopback beside the embedded gateway,
        # which reaches it from the same network namespace; any other mode
        # runs the service behind a deployment's Service.
        host=(
            "127.0.0.1" if cfg.gateway_mode == GatewayModeEnum.embedded else "0.0.0.0"
        ),
        port=cfg.usage_ingest_port,
        access_log=False,
        log_level="debug" if cfg.debug else "error",
    )
    server = uvicorn.Server(config)
    await server.serve()
    if not server.started:
        logger.error("Usage ingest service failed to start.")
        sys.exit(1)
