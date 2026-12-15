import asyncio
import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

import uvicorn
from fastapi import FastAPI

from gpustack.api import exceptions
from gpustack.config.config import Config
from gpustack.routes.gateway_metrics import router as gateway_metrics_router
from gpustack.routes.probes import router as probes_router
from gpustack.server.init_db import init_db
from gpustack.server.metrics_collector import (
    flush_gateway_metrics,
    flush_gateway_metrics_to_db,
)

logger = logging.getLogger(__name__)


def create_usage_ingest_app(cfg: Config) -> FastAPI:
    """The usage-report endpoint and nothing else.

    Only the routes the gateway's token-usage plugin needs are mounted. The
    management and inference routers stay out so this process imports and
    runs none of the control plane: the point of the process is that usage
    accounting never shares the server's event loop.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        await init_db(cfg.get_database_url())
        flusher = asyncio.create_task(flush_gateway_metrics_to_db())
        try:
            yield
        finally:
            flusher.cancel()
            await asyncio.gather(flusher, return_exceptions=True)
            # Reports accepted before shutdown are already acknowledged to the
            # gateway, which will not send them again; write them out.
            try:
                await flush_gateway_metrics()
            except Exception:
                logger.exception("Error flushing gateway metrics on shutdown")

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
    """Serve the usage-report endpoint on the loopback interface.

    The gateway reaches it from the same network namespace; nothing outside
    the host can, which is what keeps the gateway token the only credential
    it needs.
    """
    config = uvicorn.Config(
        create_usage_ingest_app(cfg),
        host="127.0.0.1",
        port=cfg.usage_ingest_port,
        access_log=False,
        log_level="error",
    )
    await uvicorn.Server(config).serve()
