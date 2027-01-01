import asyncio
import gzip
import io
import re
import time
import zlib
from collections import Counter, defaultdict
from typing import Annotated, AsyncIterator, List, Optional

import aiohttp
from fastapi import APIRouter, Depends, HTTPException, Path, Query, Request, Response
from fastapi.routing import APIRoute
from google.protobuf.message import DecodeError
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceRequest,
    ExportTraceServiceResponse,
)
from sqlalchemy.exc import DBAPIError, TimeoutError as PoolTimeout
from sqlalchemy.orm import load_only
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.auth import get_worker_principal
from gpustack.api.exceptions import (
    BadRequestException,
    ForbiddenException,
    NotFoundException,
    ServiceUnavailableException,
)
from gpustack.api.tenant import (
    assert_resource_visible,
    bypass_tenant_filter,
)
from gpustack.config.config import get_global_config
from gpustack.monitoring.prometheus import parse_window
from gpustack.monitoring.time_range import measured_interval
from gpustack.observability.request_traces import (
    SPAN_ID,
    TRACE_ID,
    ObservationSource,
    HttpStatusFilter,
    RequestTraceCapabilities,
    RequestTraceDetail,
    RequestTraceMetrics,
    RequestTraceSamples,
    RequestTraceRecord,
    TempoQueryClient,
    get_request_trace,
    _run_trace_thread,
)
from gpustack.observability.trace_search import (
    DEFAULT_SAMPLE_SIZE,
    MAX_SAMPLE_SIZE,
    search_platform_requests,
)
from gpustack.observability.tracing import PUBLIC_INFERENCE_PATHS
from gpustack.schemas.model_usage_details import (
    ModelUsageDetails,
    USAGE_STATUS_ERROR,
    USAGE_STATUS_OK,
)
from gpustack.schemas.models import Model, ModelInstance, member_worker_ids
from gpustack.schemas.principals import Principal, PrincipalType
from gpustack.schemas.workers import Worker
from gpustack.server.db import async_session
from gpustack.server.deps import SessionDep, TenantContextDep
from gpustack.server.trace_db import (
    MAX_TRACE_UPLOADS,
    database_error,
    read_trace_db,
    upload_deadline,
)


async def _trace_model(
    ctx: TenantContextDep, session: SessionDep, id: Annotated[int, Path(gt=0)]
) -> int:
    if ctx.user.kind == PrincipalType.SYSTEM:
        raise ForbiddenException(
            message="Model request traces require a user principal"
        )
    model = await Model.one_by_id(session, id)
    assert_resource_visible(ctx, model, not_found_message="Model not found")
    if model.owner_principal_id is None and not bypass_tenant_filter(ctx):
        raise NotFoundException(message="Model not found")
    return id


TraceModelDep = Annotated[int, Depends(_trace_model)]
router = APIRouter(prefix="/{id}/request-traces")


def _query_url() -> str:
    cfg = get_global_config()
    url = cfg.get_trace_query_url()
    if not url or not cfg.effective_trace_otlp_endpoint:
        raise ServiceUnavailableException("Trace query is not configured")
    return url


def _get_query_client(request: Request) -> Optional[TempoQueryClient]:
    return getattr(request.app.state, "tempo_query_client", None)


def _query_client(request: Request) -> TempoQueryClient:
    client = _get_query_client(request)
    if client is None:
        raise ServiceUnavailableException("Trace query client is unavailable")
    return client


def _usage_matches_entry(
    row: RequestTraceRecord, status: Optional[int], completed: bool
) -> bool:
    if row.status_code is None:
        return True
    # An upstream interruption after the first chunk can leave a 200 entry
    # without a client disconnect flag and an inferred 500 on the usage row.
    if (
        not completed
        and row.status_code == 200
        and row.stream is not False
        and status in (None, USAGE_STATUS_ERROR)
    ):
        return True
    success = status == USAGE_STATUS_OK if status is not None else completed
    return (200 <= row.status_code < 300) == success


async def _populate_request_metrics(
    session: AsyncSession,
    model_id: int,
    rows: List[RequestTraceRecord],
) -> None:
    # An ID shared by multiple entries cannot attribute usage to one of them.
    counts = Counter(
        row.request_id
        for row in rows
        if row.observation_source == "platform" and row.request_id
    )
    candidates = {
        row.request_id: row
        for row in rows
        if row.observation_source == "platform"
        and counts[row.request_id] == 1
        and not row.usage_ambiguous
    }
    if not candidates:
        return

    usage = ModelUsageDetails
    # TraceModelDep authorizes the model's traces and their metrics together.
    # Match only the requested (model_id, request_id), including historical usage.
    statement = select(
        usage.request_id,
        usage.ttft_ms,
        usage.completed,
        usage.prompt_token_count,
        usage.completion_token_count,
        usage.status_code,
        usage.request_path,
    ).where(
        usage.model_id == model_id,
        usage.request_id.in_(candidates.keys()),
    )
    metrics = {}
    paths = defaultdict(set)
    for (
        request_id,
        ttft,
        completed,
        input_tokens,
        output_tokens,
        status,
        path,
    ) in await session.exec(statement):
        paths[request_id].add(path)
        # TraceQL can hide a successful retry. A request-level usage row
        # cannot describe an attempt with a different outcome.
        # A gateway fallback can report multiple observations under one ID.
        if (
            request_id in metrics
            or (ttft is None and not completed)
            or not _usage_matches_entry(candidates[request_id], status, completed)
        ):
            metrics[request_id] = None
        else:
            metrics[request_id] = RequestTraceMetrics(
                ttft_ms=ttft,
                input_tokens=input_tokens if completed else None,
                output_tokens=output_tokens if completed else None,
            )

    for request_id, row in candidates.items():
        row.request_metrics = metrics.get(request_id)
        if row.path is None and len(paths[request_id]) == 1:
            (path,) = paths[request_id]
            if path in PUBLIC_INFERENCE_PATHS:
                row.path = path


@router.get("/capabilities")
async def get_capabilities(
    request: Request, model_id: TraceModelDep
) -> RequestTraceCapabilities:
    cfg = get_global_config()
    tracing_enabled = bool(cfg.effective_trace_otlp_endpoint)
    return RequestTraceCapabilities(
        tracing_enabled=tracing_enabled,
        trace_query_configured=(
            tracing_enabled
            and bool(cfg.get_trace_query_url())
            and _get_query_client(request) is not None
        ),
    )


@router.get("")
async def list_traces(
    request: Request,
    model_id: TraceModelDep,
    session: SessionDep,
    window: str = "24h",
    q: Optional[str] = None,
    instance_id: Annotated[Optional[int], Query(gt=0, le=2_147_483_647)] = None,
    http_status: Optional[HttpStatusFilter] = None,
    min_duration_ms: Annotated[Optional[int], Query(ge=0, le=2_147_483_647)] = None,
    start: Annotated[Optional[int], Query(ge=0)] = None,
    end: Annotated[Optional[int], Query(ge=0)] = None,
    original_end: Annotated[Optional[int], Query(ge=0)] = None,
    page_size: Annotated[int, Query(ge=1, le=MAX_SAMPLE_SIZE)] = DEFAULT_SAMPLE_SIZE,
) -> RequestTraceSamples:
    """Find a bounded sample of platform requests in one Tempo search."""
    if q and len(q) > 255:
        raise BadRequestException(
            message="Trace search identifier must be at most 255 characters",
            details={"code": "trace_request_id_too_long"},
        )
    # FastAPI ignores unknown parameters. Do not silently broaden a filtered query.
    params = request.query_params
    if "outcome" in params or "no_engine" in params:
        raise BadRequestException(
            message=(
                "Use http_status for list filtering. "
                "Inspect trace details for outcome and engine spans."
            )
        )
    if "cursor" in params or params.get("scope", "platform") != "platform":
        raise BadRequestException(
            message="Only platform request samples without cursors are supported."
        )
    start, end = _search_range(window, start, end, original_end)
    samples = await search_platform_requests(
        _query_client(request),
        _query_url(),
        model_id,
        start=start,
        end=end,
        original_end=original_end,
        limit=page_size,
        instance_id=instance_id,
        identifier=q or None,
        http_status=http_status,
        min_duration_ms=min_duration_ms,
    )
    await _populate_request_metrics(session, model_id, samples.items)
    return samples


def _search_range(
    window: str, start: Optional[int], end: Optional[int], original_end: Optional[int]
) -> tuple[int, int]:
    now = int(time.time())
    if start is None and end is None and original_end is None:
        end = now + 1
        try:
            return end - parse_window(window), end
        except ValueError as exc:
            raise BadRequestException(message=str(exc)) from None
    try:
        # A follow-up preserves the exclusive end of the current second, even
        # if the next replica's clock is a couple of seconds behind.
        interval = measured_interval(
            start, original_end if original_end is not None else end, now=now + 3
        )
        if end is None or not interval.start < end <= interval.end:
            raise ValueError
    except (ValueError, OverflowError):
        raise BadRequestException(
            message="Provide start and end in the past with a span of up to 7 days"
        ) from None
    return int(interval.start), end


@router.get("/{trace_id}")
async def get_trace(
    request: Request,
    model_id: TraceModelDep,
    session: SessionDep,
    trace_id: Annotated[str, Path(pattern=f"^{TRACE_ID}$")],
    request_id: Optional[str] = None,
    entry_span_id: Annotated[Optional[str], Query(pattern=f"^{SPAN_ID}$")] = None,
    scope: Optional[ObservationSource] = None,
) -> RequestTraceDetail:
    if scope and entry_span_id is None:
        raise BadRequestException(message="A scoped detail requires entry_span_id")
    detail = await get_request_trace(
        _query_client(request),
        _query_url(),
        model_id,
        trace_id,
        request_id,
        entry_span_id.lower() if entry_span_id is not None else None,
        scope=scope,
    )
    if detail is None:
        raise NotFoundException(message="Request trace not found")
    await _populate_request_metrics(session, model_id, [detail.request])
    return detail


_MAX_TRACE_INGEST_BYTES = 4 * 1024 * 1024
# Leave time to return a retryable error before the Worker proxy's 5s timeout.
_TRACE_INGEST_TIMEOUT = 4


def _trace_target(
    attributes, instance_key: str, *, resource: bool = False
) -> Optional[tuple[int, int]]:
    model_key = "gpustack.model_id"
    ids = {}
    for attr in attributes:
        if attr.key not in (model_key, instance_key):
            continue
        value = attr.value.int_value
        if resource and re.fullmatch(r"[1-9][0-9]{0,9}", attr.value.string_value):
            value = int(attr.value.string_value)
        if attr.key in ids or not 0 < value <= 2**31 - 1:
            raise ForbiddenException(message="Invalid trace workload identity")
        ids[attr.key] = value
    if not ids:
        return None
    if len(ids) != 2:
        raise ForbiddenException(message="Incomplete trace workload identity")
    return ids[model_key], ids[instance_key]


def _worker_trace_targets(batch: ExportTraceServiceRequest) -> set[tuple[int, int]]:
    targets = set()
    for group in batch.resource_spans:
        attributes = group.resource.attributes
        services = [a.value.string_value for a in attributes if a.key == "service.name"]
        if len(services) > 1 or any(
            name in ("gpustack.server", "gpustack.higress") for name in services
        ):
            raise ForbiddenException(message="Invalid Worker trace service")
        worker_service = services == ["gpustack.worker"]
        engine = _trace_target(attributes, "gpustack.engine_instance_id", resource=True)
        if engine:
            targets.add(engine)
        for scope in group.scope_spans:
            for span in scope.spans:
                target = _trace_target(span.attributes, "gpustack.model_instance_id")
                # Require the identity that model-scoped queries use for this source.
                if (worker_service and not target) or (
                    not worker_service and not engine
                ):
                    raise ForbiddenException(message="Missing trace workload identity")
                if target:
                    targets.add(target)
    return targets


def _decode_trace_batch(body: bytes, encoding: str):
    try:
        if encoding == "gzip":
            with gzip.GzipFile(fileobj=io.BytesIO(body)) as compressed:
                body = compressed.read(_MAX_TRACE_INGEST_BYTES + 1)
            if len(body) > _MAX_TRACE_INGEST_BYTES:
                raise HTTPException(status_code=413, detail="Trace batch is too large")
        batch = ExportTraceServiceRequest.FromString(body)
    except (DecodeError, gzip.BadGzipFile, EOFError, zlib.error):
        raise HTTPException(
            status_code=400, detail="Invalid OTLP trace batch"
        ) from None

    return batch, _worker_trace_targets(batch)


def _filter_trace_batch(batch, assigned: set[tuple[int, int]]) -> tuple[bytes, int]:
    filtered = ExportTraceServiceRequest()
    rejected = 0
    for group in batch.resource_spans:
        engine = _trace_target(
            group.resource.attributes, "gpustack.engine_instance_id", resource=True
        )
        accepted_group = filtered.resource_spans.add()
        accepted_group.CopyFrom(group)
        del accepted_group.scope_spans[:]
        for scope in group.scope_spans:
            accepted_scope = accepted_group.scope_spans.add()
            accepted_scope.CopyFrom(scope)
            del accepted_scope.spans[:]
            for span in scope.spans:
                target = _trace_target(span.attributes, "gpustack.model_instance_id")
                if (engine and engine not in assigned) or (
                    target and target not in assigned
                ):
                    rejected += 1
                else:
                    accepted_scope.spans.add().CopyFrom(span)
            if not accepted_scope.spans:
                del accepted_group.scope_spans[-1]
        if not accepted_group.scope_spans:
            del filtered.resource_spans[-1]
    return filtered.SerializeToString(), rejected


async def _trace_cpu_work(function, *args, limiter: Optional[asyncio.Semaphore] = None):
    async with limiter or asyncio.Semaphore(1):
        return await _run_trace_thread(function, *args)


async def _authorize_trace_batch(
    body: bytes,
    encoding: str,
    worker: Worker,
    *,
    limiter: Optional[asyncio.Semaphore] = None,
) -> tuple[bytes, str, int]:
    batch, targets = await _trace_cpu_work(
        _decode_trace_batch, body, encoding, limiter=limiter
    )
    claims = {}
    for model_id, instance_id in targets:
        claims.setdefault(instance_id, set()).add(model_id)

    async def fetch_assignments():
        instance_ids = sorted(claims)
        assigned = set()
        async with async_session() as session:
            for start in range(0, len(instance_ids), 1000):
                instances = await ModelInstance.all_by_ids(
                    session,
                    instance_ids[start : start + 1000],
                    options=[
                        load_only(
                            ModelInstance.id,
                            ModelInstance.model_id,
                            ModelInstance.cluster_id,
                            ModelInstance.worker_id,
                            ModelInstance.distributed_servers,
                            ModelInstance.deleted_at,
                        )
                    ],
                )
                for instance in instances:
                    claimed = claims[instance.id]
                    if (
                        claimed != {instance.model_id}
                        or instance.cluster_id != worker.cluster_id
                    ):
                        raise ForbiddenException(
                            message="Invalid trace workload ownership"
                        )
                    if instance.deleted_at is None and worker.id in member_worker_ids(
                        instance
                    ):
                        assigned.add((instance.model_id, instance.id))
        return assigned

    assigned = (
        await read_trace_db("instance_lookup", fetch_assignments) if claims else set()
    )
    if targets <= assigned:
        return body, encoding, 0
    # A Worker batch can include final spans from deleted or reassigned instances.
    body, rejected = await _trace_cpu_work(
        _filter_trace_batch, batch, assigned, limiter=limiter
    )
    return body, "", rejected


class TraceUploadRoute(APIRoute):
    """Bound authentication, body reads, assignment checks and forwarding together."""

    def get_route_handler(self):
        handler = super().get_route_handler()

        async def upload(request: Request) -> Response:
            try:
                async with upload_deadline(_TRACE_INGEST_TIMEOUT):
                    return await handler(request)
            except TimeoutError:
                raise ServiceUnavailableException("Trace upload timed out") from None
            except (DBAPIError, PoolTimeout, OSError) as exc:
                raise database_error("upload", exc) from None

        return upload


async def trace_upload_slot(request: Request) -> AsyncIterator[None]:
    """Bound whole uploads before reading payloads, including slow Tempo writes."""
    slots = getattr(request.app.state, "trace_upload_slots", None)
    if slots is None:
        slots = request.app.state.trace_upload_slots = asyncio.Semaphore(
            MAX_TRACE_UPLOADS
        )
    if slots.locked():
        raise ServiceUnavailableException("Trace ingest is busy")
    async with slots:
        yield


worker_trace_router = APIRouter(route_class=TraceUploadRoute)


@worker_trace_router.post(
    "/traces/otlp", dependencies=[Depends(trace_upload_slot)], include_in_schema=False
)
async def ingest_worker_traces(
    request: Request,
    principal: Annotated[Principal, Depends(get_worker_principal)],
) -> Response:
    """Limit trace decoding independently of request and receiver I/O."""
    limiter = getattr(request.app.state, "trace_ingest_limiter", None)
    if limiter is None:
        limiter = request.app.state.trace_ingest_limiter = asyncio.Semaphore(4)
    return await _ingest_worker_trace_batch(request, principal, limiter)


async def _ingest_worker_trace_batch(
    request: Request,
    principal: Principal,
    limiter: asyncio.Semaphore,
) -> Response:

    cfg = get_global_config()
    ingest_url = cfg.get_trace_ingest_url() if cfg else None
    if not ingest_url:
        raise ServiceUnavailableException("Trace ingest is not configured")

    content_type = (
        request.headers.get("content-type", "").partition(";")[0].strip().lower()
    )
    if content_type != "application/x-protobuf":
        raise HTTPException(
            status_code=415, detail="Expected application/x-protobuf payload"
        )
    content_encoding = request.headers.get("content-encoding", "").strip().lower()
    if content_encoding not in ("", "gzip"):
        raise HTTPException(
            status_code=415, detail="Unsupported content-encoding for trace ingest"
        )

    if principal.worker is None:
        raise ForbiddenException(
            message="Trace ingest requires a bound Worker principal"
        )

    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > _MAX_TRACE_INGEST_BYTES:
            raise HTTPException(status_code=413, detail="Trace batch is too large")
        body.extend(chunk)
    payload = bytes(body)
    payload, content_encoding, rejected = await _authorize_trace_batch(
        payload, content_encoding, principal.worker, limiter=limiter
    )
    rejection_message = "Discarded spans for deleted or unassigned instances"
    if rejected and not payload:
        result = ExportTraceServiceResponse()
        result.partial_success.rejected_spans = rejected
        result.partial_success.error_message = rejection_message
        return Response(result.SerializeToString(), media_type="application/x-protobuf")

    client: Optional[aiohttp.ClientSession] = getattr(
        request.app.state, "tempo_ingest_client", None
    )
    if client is None:
        raise ServiceUnavailableException("Trace ingest client is unavailable")

    headers = {"Content-Type": "application/x-protobuf"}
    if content_encoding:
        headers["Content-Encoding"] = content_encoding

    try:
        async with client.post(
            ingest_url,
            data=payload,
            headers=headers,
            allow_redirects=False,
            timeout=aiohttp.ClientTimeout(total=_TRACE_INGEST_TIMEOUT),
        ) as resp:
            resp_body = await resp.read()
            if 200 <= resp.status < 300:
                result = ExportTraceServiceResponse.FromString(resp_body)
                if rejected:
                    result.partial_success.rejected_spans += rejected
                    result.partial_success.error_message = rejection_message
                    resp_body = result.SerializeToString()
            media_type = (
                resp.headers.get("Content-Type", "application/x-protobuf")
                .partition(";")[0]
                .strip()
            )
            return Response(
                content=resp_body,
                status_code=resp.status,
                media_type=media_type or "application/x-protobuf",
            )
    except (aiohttp.ClientError, asyncio.TimeoutError, DecodeError):
        raise ServiceUnavailableException(
            "Trace ingest service is unavailable"
        ) from None
