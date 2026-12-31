"""Dedicated HTTP endpoint for Worker and engine OTLP exports."""

import logging
from contextlib import asynccontextmanager
from typing import Annotated, AsyncIterator, Optional

import uvicorn
from fastapi import Depends, FastAPI, Request
from fastapi.security import HTTPAuthorizationCredentials
from sqlalchemy.orm import contains_eager
from sqlmodel import select

from gpustack.api import auth, exceptions
from gpustack.config.config import Config
from gpustack.observability.tempo import tempo_http_client
from gpustack.routes.probes import healthz
from gpustack.routes.request_traces import (
    ingest_worker_traces,
    worker_trace_router,
)
from gpustack.schemas.config import GatewayModeEnum
from gpustack.schemas.api_keys import ApiKey
from gpustack.schemas.principals import Principal, PrincipalType
from gpustack.schemas.workers import Worker
from gpustack.security import (
    get_key_pair,
    is_legacy_token_access_key,
    parse_hyphen_uuid,
)
from gpustack.server.app import load_authentication_plugins
from gpustack.server.cache import bypass_locked_cache
from gpustack.server.db import async_session
from gpustack.server.init_db import connect_db
from gpustack.server.trace_db import read_trace_db

logger = logging.getLogger(__name__)

# Leave time in the upload budget for workload authorization and delivery.
_WORKER_LOOKUP_TIMEOUT = 2


async def _worker_binding(access: str, *, with_policy: bool):
    # The sibling does not receive the API's credential revocation events.
    # Hooks see the detached Worker, so they need the same fields as on the API.
    worker = contains_eager(Principal.worker)
    if not with_policy:
        worker = worker.load_only(Worker.id, Worker.cluster_id)
    stmt = (
        select(ApiKey, Principal)
        .join_from(ApiKey, Principal, ApiKey.user_id == Principal.id)
        .join(Principal.worker)
        .where(
            ApiKey.access_key == access,
            ApiKey.deleted_at.is_(None),
            Principal.kind == PrincipalType.SYSTEM,
            Principal.deleted_at.is_(None),
            Worker.deleted_at.is_(None),
        )
        .options(worker)
    )

    async with async_session() as session:
        return (await session.exec(stmt)).first()


async def _authenticate_worker(
    request: Request,
    bearer: Annotated[
        Optional[HTTPAuthorizationCredentials], Depends(auth.bearer_auth)
    ],
) -> None:
    """Apply the API authentication policy to a fresh Worker binding."""
    if not bearer:
        raise auth.credentials_exception()

    async def authenticate():
        access, secret = get_key_pair(bearer.credentials)
        row = None
        if not is_legacy_token_access_key(access) and parse_hyphen_uuid(access) is None:
            row = await _worker_binding(
                access, with_policy=auth._has_authenticated_hooks(request)
            )
        key, principal = row or (None, None)
        if key is not None and not await auth.verify_api_key(key, [secret]):
            key, principal = None, None
        # This process has no subscriber for policy updates such as IP ACL changes.
        with bypass_locked_cache():
            await auth._settle_authentication(request, None, principal, key, None)

    await read_trace_db("worker_auth", authenticate, timeout=_WORKER_LOOKUP_TIMEOUT)


def create_trace_ingest_app(cfg: Config) -> FastAPI:
    """Serve the same Worker-authorized upload as the main API, without UI routes."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # The API owns schema migrations. Here the database supplies the
        # Worker's identity and the current instance assignments.
        engine = await connect_db(cfg.get_database_url(), pool_limit=4)
        try:
            async with tempo_http_client(cfg.get_trace_tls_dir()) as client:
                app.state.tempo_ingest_client = client
                yield
        finally:
            await engine.dispose()

    app = FastAPI(
        title="GPUStack Trace Ingest",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.state.server_config = cfg
    # Plugins may attach API-only dependencies to every existing route.
    load_authentication_plugins(app, cfg)
    app.add_api_route("/healthz", healthz, methods=["GET"], include_in_schema=False)
    app.include_router(
        worker_trace_router,
        prefix="/v2",
        dependencies=[
            Depends(_authenticate_worker),
            Depends(auth.require_system_route_access({("POST", ingest_worker_traces)})),
            Depends(auth.management_scope),
        ],
    )
    exceptions.register_handlers(app)
    return app


async def serve_trace_ingest(cfg: Config) -> None:
    """Listen on loopback for embedded Higress or the chart's internal Service."""
    if not cfg.use_trace_ingest_service():
        raise RuntimeError("Worker trace ingest is not configured")
    host = "127.0.0.1" if cfg.gateway_mode == GatewayModeEnum.embedded else "0.0.0.0"
    logger.info("Serving Worker traces on %s:%s", host, cfg.trace_ingest_port)
    server = uvicorn.Server(
        uvicorn.Config(
            create_trace_ingest_app(cfg),
            host=host,
            port=cfg.trace_ingest_port,
            log_config=None,
            access_log=False,
            timeout_graceful_shutdown=10,
        )
    )
    await server.serve()
    if not server.started:
        raise SystemExit(1)
