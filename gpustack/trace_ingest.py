"""Dedicated HTTP endpoint for Worker and engine OTLP exports."""

import asyncio
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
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
    TraceUploadRoute,
    ingest_worker_traces,
    trace_upload_slot,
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
from gpustack.server.db import async_session
from gpustack.server.init_db import connect_db
from gpustack.server.trace_db import read_trace_db

logger = logging.getLogger(__name__)

# A shared lookup can outlive a cancelled request. Bound the read itself.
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

    async def fetch():
        async with async_session() as session:
            return (await session.exec(stmt)).first()

    return await read_trace_db("worker_auth", fetch, timeout=_WORKER_LOOKUP_TIMEOUT)


async def _authenticate_worker(
    request: Request,
    bearer: Annotated[
        Optional[HTTPAuthorizationCredentials], Depends(auth.bearer_auth)
    ],
) -> None:
    """Read the current key, principal and Worker binding in one short transaction."""
    if not bearer:
        raise auth.credentials_exception()
    # An unresolved identity is audited as a failed credential by the same
    # policy hooks as the main API.
    identity = await _resolve_worker(request, bearer.credentials)
    key, principal = identity or (None, None)
    await auth._settle_authentication(request, None, principal, key, None)


async def _resolve_worker(
    request: Request, token: str
) -> Optional[tuple[ApiKey, Principal]]:
    access, secret = get_key_pair(token)
    if is_legacy_token_access_key(access) or parse_hyphen_uuid(access) is not None:
        return None
    # Concurrent uploads can share a pending read, never a verification
    # result. No credential is retained once the database lookup completes.
    pending = request.app.state.worker_lookups
    task = pending.get(access)
    if task is None or task.done():
        task = pending[access] = asyncio.create_task(
            _worker_binding(access, with_policy=auth._has_authenticated_hooks(request))
        )

        def forget(done):
            if pending.get(access) is done:
                del pending[access]
            # The last waiter may have been cancelled during the shielded read.
            if not done.cancelled():
                done.exception()

        task.add_done_callback(forget)
    row = await asyncio.shield(task)
    if row is None:
        return None
    key, principal = row
    if key.expires_at is not None and key.expires_at <= datetime.now(timezone.utc):
        return None
    if not await auth._verify_secret_against_key(key, [secret]):
        return None
    return key, principal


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
    app.state.plugin_contexts = load_authentication_plugins(cfg)
    app.state.worker_lookups = {}
    exceptions.register_handlers(app)
    app.add_api_route("/healthz", healthz, methods=["GET"], include_in_schema=False)
    app.router.add_api_route(
        "/v2/traces/otlp",
        ingest_worker_traces,
        route_class_override=TraceUploadRoute,
        methods=["POST"],
        dependencies=[
            Depends(_authenticate_worker),
            Depends(auth.require_system_route_access({("POST", ingest_worker_traces)})),
            Depends(auth.management_scope),
            Depends(trace_upload_slot),
        ],
        include_in_schema=False,
    )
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
