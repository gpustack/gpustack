import asyncio
import gzip
import io
import re
import zlib
from typing import Annotated, Optional
import aiohttp
from fastapi import Depends, HTTPException, Request, Response
from google.protobuf.message import DecodeError
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceRequest,
    ExportTraceServiceResponse,
)
from gpustack.api.auth import get_worker_principal
from gpustack.api.exceptions import ForbiddenException, ServiceUnavailableException
from gpustack.config.config import get_global_config
from gpustack.schemas.models import ModelInstance, member_worker_ids
from gpustack.schemas.principals import Principal
from gpustack.schemas.workers import Worker
from gpustack.server.db import async_session


_MAX_TRACE_INGEST_BYTES = 4 * 1024 * 1024
_TRACE_INGEST_TIMEOUT = 5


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
    # Cancelling the await cannot stop a running decoder thread. Drain it before
    # releasing its CPU slot so cancellations cannot evade the cap.
    async with limiter or asyncio.Semaphore(1):
        task = asyncio.create_task(asyncio.to_thread(function, *args))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            await asyncio.gather(task, return_exceptions=True)
            raise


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
    instance_ids = sorted(claims)
    assigned = set()
    if instance_ids:
        async with async_session() as session:
            for start in range(0, len(instance_ids), 1000):
                instances = await ModelInstance.all_by_ids(
                    session, instance_ids[start : start + 1000]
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
    if targets <= assigned:
        return body, encoding, 0
    # A Worker batch can include final spans from deleted or reassigned instances.
    body, rejected = await _trace_cpu_work(
        _filter_trace_batch, batch, assigned, limiter=limiter
    )
    return body, "", rejected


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
