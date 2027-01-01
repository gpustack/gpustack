"""Platform-level diagnostics for the server, workers, and serving workloads."""

import logging
from time import perf_counter
from typing import Annotated, List, Optional

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel
from sqlalchemy import func, or_, text
from sqlalchemy.exc import SQLAlchemyError
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import (
    BadRequestException,
    ConflictException,
    ServiceUnavailableException,
)
from gpustack.api.tenant import require_platform_admin
from gpustack.config.config import get_global_config
from gpustack.logging import log_export_configured
from gpustack.observability import managed_export
from gpustack.observability.log_query import (
    SystemLogQuery,
    SystemLogResponse,
    query_system_logs,
    redact_diagnostic_text,
)
from gpustack.schemas.models import ModelInstance, ModelInstanceStateEnum
from gpustack.schemas.workers import Worker, WorkerStateEnum
from gpustack.server.bus import event_bus
from gpustack.server.deps import SessionDep
from gpustack.server.settings.observability import resolve_log_query

router = APIRouter(dependencies=[Depends(require_platform_admin)])
_UNHEALTHY_LIMIT = 20
_STATE_MESSAGE_LIMIT = 300
_DATABASE_ERRORS = (SQLAlchemyError, OSError)


class DatabaseHealth(BaseModel):
    ok: bool
    latency_ms: float
    error: Optional[str] = None


class EventBusHealth(BaseModel):
    subscriber_count: int = 0
    queue_depth: int = 0
    max_saturation_ratio: float = 0.0
    full_queues: int = 0


class UnhealthyWorker(BaseModel):
    id: int
    name: str
    cluster_id: Optional[int]
    state: WorkerStateEnum
    state_message: Optional[str]
    unreachable: bool


class WorkerHealth(BaseModel):
    total: int
    ready: int
    not_ready: int
    unreachable: int
    unhealthy_workers: List[UnhealthyWorker]


class UnhealthyInstance(BaseModel):
    id: int
    name: str
    model_id: int
    worker_id: Optional[int]
    state: ModelInstanceStateEnum
    restart_count: int
    state_message: Optional[str]


class InstanceHealth(BaseModel):
    total: int
    running: int
    error: int
    starting: int
    pending: int
    unhealthy_instances: List[UnhealthyInstance]


class LoggingHealth(BaseModel):
    log_level: str
    log_export_enabled: bool
    log_query_configured: bool


class TracingHealth(BaseModel):
    tracing_enabled: bool
    trace_query_configured: bool


class SystemHealthSnapshot(BaseModel):
    database: DatabaseHealth
    event_bus: EventBusHealth
    workers: Optional[WorkerHealth] = None
    model_instances: Optional[InstanceHealth] = None
    logging: LoggingHealth
    tracing: TracingHealth


def _event_bus_health() -> EventBusHealth:
    result = EventBusHealth()
    for subscribers in getattr(event_bus, "subscribers", {}).values():
        for subscriber in subscribers:
            queue = subscriber.queue
            depth = queue.qsize()
            result.subscriber_count += 1
            result.queue_depth += depth
            result.full_queues += int(queue.full())
            if queue.maxsize > 0:
                result.max_saturation_ratio = max(
                    result.max_saturation_ratio, depth / queue.maxsize
                )
    return result


def _state_message(message: Optional[str]) -> Optional[str]:
    return (
        redact_diagnostic_text(message)[:_STATE_MESSAGE_LIMIT]
        if message is not None
        else None
    )


async def _worker_health(session: AsyncSession) -> WorkerHealth:
    live = Worker.deleted_at.is_(None)
    counts = await session.exec(
        select(Worker.state, Worker.unreachable, func.count())
        .where(live)
        .group_by(Worker.state, Worker.unreachable)
    )
    total = ready = unreachable = 0
    for state, is_unreachable, count in counts:
        total += count
        if is_unreachable or state == WorkerStateEnum.UNREACHABLE:
            unreachable += count
        elif state == WorkerStateEnum.READY:
            ready += count
    rows = await session.exec(
        select(
            Worker.id,
            Worker.name,
            Worker.cluster_id,
            Worker.state,
            Worker.state_message,
            Worker.unreachable,
        )
        .where(live, or_(Worker.state != WorkerStateEnum.READY, Worker.unreachable))
        .order_by(Worker.id)
        .limit(_UNHEALTHY_LIMIT)
    )
    return WorkerHealth(
        total=total,
        ready=ready,
        not_ready=total - ready - unreachable,
        unreachable=unreachable,
        unhealthy_workers=[
            UnhealthyWorker(
                id=id,
                name=name,
                cluster_id=cluster_id,
                state=state,
                state_message=_state_message(message),
                unreachable=is_unreachable or state == WorkerStateEnum.UNREACHABLE,
            )
            for id, name, cluster_id, state, message, is_unreachable in rows
        ],
    )


async def _instance_health(session: AsyncSession) -> InstanceHealth:
    live = ModelInstance.deleted_at.is_(None)
    counts = dict(
        (
            await session.exec(
                select(ModelInstance.state, func.count())
                .where(live)
                .group_by(ModelInstance.state)
            )
        ).all()
    )
    rows = await session.exec(
        select(
            ModelInstance.id,
            ModelInstance.name,
            ModelInstance.model_id,
            ModelInstance.worker_id,
            ModelInstance.state,
            ModelInstance.restart_count,
            ModelInstance.state_message,
        )
        .where(live, ModelInstance.state != ModelInstanceStateEnum.RUNNING)
        .order_by(ModelInstance.id)
        .limit(_UNHEALTHY_LIMIT)
    )
    return InstanceHealth(
        total=sum(counts.values()),
        running=counts.get(ModelInstanceStateEnum.RUNNING, 0),
        error=counts.get(ModelInstanceStateEnum.ERROR, 0),
        starting=counts.get(ModelInstanceStateEnum.STARTING, 0),
        pending=counts.get(ModelInstanceStateEnum.PENDING, 0),
        unhealthy_instances=[
            UnhealthyInstance(
                id=id,
                name=name,
                model_id=model_id,
                worker_id=worker_id,
                state=state,
                restart_count=restart_count or 0,
                state_message=_state_message(message),
            )
            for id, name, model_id, worker_id, state, restart_count, message in rows
        ],
    )


@router.get("/health")
async def get_system_health(session: SessionDep) -> SystemHealthSnapshot:
    """Return a read-only snapshot, including signals independent of the database."""
    cfg = get_global_config()
    started = perf_counter()
    error = None
    try:
        await session.execute(text("SELECT 1"))
    except _DATABASE_ERRORS:
        error = "Database probe failed"
    latency_ms = (perf_counter() - started) * 1000

    workers = instances = None
    query_configured = bool(cfg.get_log_query_url())
    if error is None:
        try:
            workers = await _worker_health(session)
            instances = await _instance_health(session)
            query_configured = bool(
                (await resolve_log_query(session, cfg)).get_log_query_url()
            )
        except (ConflictException, ServiceUnavailableException):
            query_configured = False
        except _DATABASE_ERRORS:
            error = "Database health reads failed"
    return SystemHealthSnapshot(
        database=DatabaseHealth(ok=error is None, latency_ms=latency_ms, error=error),
        event_bus=_event_bus_health(),
        workers=workers,
        model_instances=instances,
        logging=LoggingHealth(
            log_level=logging.getLevelName(
                logging.getLogger("gpustack").getEffectiveLevel()
            ),
            log_export_enabled=(
                managed_export.is_log_forwarding(cfg)
                if cfg.managed_log_export
                else log_export_configured(cfg)
            ),
            log_query_configured=query_configured,
        ),
        tracing=TracingHealth(
            tracing_enabled=bool(cfg.effective_trace_otlp_endpoint),
            trace_query_configured=bool(cfg.get_trace_query_url()),
        ),
    )


@router.get("/logs")
async def get_system_logs(
    filters: Annotated[SystemLogQuery, Query()],
    session: SessionDep,
) -> SystemLogResponse:
    """Read exported logs with fixed filters, reporting unavailable sources in-band."""
    cfg = get_global_config()
    snapshot = await resolve_log_query(session, cfg)
    await session.rollback()
    try:
        return await query_system_logs(snapshot, filters, online=snapshot is not cfg)
    except ValueError as exc:
        raise BadRequestException(message=str(exc)) from None
