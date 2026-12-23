import asyncio
import logging
import sys
from contextlib import asynccontextmanager
from typing import AsyncIterator

import uvicorn
from fastapi import Depends, FastAPI
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from gpustack.api import exceptions
from gpustack.api.auth import gateway_token_auth
from gpustack.config.config import Config
from gpustack.routes import debug as debug_router
from gpustack.routes.gateway_metrics import router as gateway_metrics_router
from gpustack.routes.probes import router as probes_router
from gpustack.schemas.config import GatewayModeEnum
from gpustack.server.init_db import connect_db
from gpustack.server.metrics_collector import (
    FLUSH_INTERVAL_SECONDS,
    configure_usage_details_spill,
    flush_gateway_metrics,
    gateway_details_buffer,
    gateway_metrics_buffer,
    gateway_buffers_lock,
    start_usage_details_spill_writer,
    stop_usage_details_spill_writer,
)

logger = logging.getLogger(__name__)


class FailedRequestAccessFilter(logging.Filter):
    """Keep the access log to the requests that did not succeed.

    A usage report that never reached the handler -- a body truncated by a
    cancelled upstream connection, a POST without the gateway token -- leaves
    no trace in the ingest path's own logs, so the access log is the only
    place it shows. The successful lines would bury it at the request rates
    this service is built for, so they are kept for DEBUG and the rest is what
    an operator sees by default.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        if logging.getLogger().isEnabledFor(logging.DEBUG):
            return True
        # uvicorn logs ``'%s - "%s %s HTTP/%s" %d'`` with the status last.
        status = (
            record.args[-1] if isinstance(record.args, tuple) and record.args else None
        )
        return not isinstance(status, int) or status >= 400


def _log_client_disconnect(scope: Scope, received: int) -> None:
    """Record a request whose body stopped arriving before it completed."""
    client = scope.get("client")
    client_str = f"{client[0]}:{client[1]}" if client else "unknown"
    logger.info(
        "Usage ingest client disconnected before the request body completed: "
        "%s %s from %s after %d body byte(s).",
        scope.get("method", "?"),
        scope.get("path", "?"),
        client_str,
        received,
    )


class DisconnectLoggingMiddleware:
    """Log a request whose body was cut off before it completed.

    Uvicorn writes its access-log line when the response starts, and its
    ``send()`` returns early once the client is gone, so a POST that
    disconnects while its body is still arriving leaves no access record. This
    wrapper counts the body bytes received and logs the disconnect itself,
    which is the only trace of that report.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        received = 0

        async def logged_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
            elif message["type"] == "http.disconnect":
                _log_client_disconnect(scope, received)
            return message

        await self.app(scope, logged_receive, send)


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

    Only the routes the gateway's token-usage plugin needs are mounted, plus
    the log-level API that turns this process's own logging up for a repro.
    The management and inference routers stay out so this process imports and
    runs none of the control plane: the point of the process is that usage
    accounting never shares the server's event loop.
    """
    # This process owns one of the details buffers, so it owns a spill
    # directory under the data directory as well.
    configure_usage_details_spill(cfg.data_dir, "usage-ingest")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # The server migrated the schema; this process only connects. Running
        # init_db here would drop and recreate shared views under a live API.
        await connect_db(cfg.get_database_url())
        await start_usage_details_spill_writer()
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
                await asyncio.gather(flusher, return_exceptions=True)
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
            await stop_usage_details_spill_writer(
                timeout=max(deadline - loop.time(), 0.0)
            )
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
    app.add_middleware(DisconnectLoggingMiddleware)
    app.state.server_config = cfg
    exceptions.register_handlers(app)
    app.include_router(gateway_metrics_router, prefix="/v2/usage")
    app.include_router(probes_router)
    # The server's own log-level API, so a running service can be turned up to
    # DEBUG for a repro and back down without a restart. It carries the gateway
    # token rather than an admin session: this process runs none of the
    # control plane the server's ``get_admin_user`` chain belongs to, and the
    # gateway token is the credential it already holds. Only the log-level
    # routes come along -- the rest of the server's debug router (the
    # tracemalloc snapshot) stays at the admin tier it was written for.
    app.include_router(
        debug_router.log_level_router,
        dependencies=[Depends(gateway_token_auth)],
        prefix="/debug",
        include_in_schema=False,
    )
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
        # Access logging records the HTTP status of every usage POST, including
        # ones whose body was truncated by a cancelled upstream connection and
        # so failed parsing before reaching the handler's own receipt log.
        # ``FailedRequestAccessFilter`` keeps the successful lines out of it
        # unless the process is at DEBUG.
        access_log=True,
        # uvicorn's own logging config would install its handlers and drop the
        # filters set on its loggers; without it those records reach the root
        # handler and come out in the same format as every other line here.
        log_config=None,
        log_level="info",
    )
    access_logger = logging.getLogger("uvicorn.access")
    if not any(isinstance(f, FailedRequestAccessFilter) for f in access_logger.filters):
        access_logger.addFilter(FailedRequestAccessFilter())
    server = uvicorn.Server(config)
    await server.serve()
    if not server.started:
        logger.error("Usage ingest service failed to start.")
        sys.exit(1)
