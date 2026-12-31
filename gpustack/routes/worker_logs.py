"""Bound Worker ingestion of already redacted Docker Alloy log batches."""

import asyncio
import re
from typing import Annotated, Optional

from fastapi import Depends, HTTPException, Request, Response
from google.protobuf.message import DecodeError
from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import (
    ExportLogsServiceRequest,
)

from gpustack.api.auth import get_worker_principal
from gpustack.api.exceptions import ForbiddenException, ServiceUnavailableException
from gpustack.observability import managed_export
from gpustack.routes.request_traces import _trace_cpu_work
from gpustack.schemas.models import ModelInstance, member_worker_ids
from gpustack.schemas.principals import Principal, PrincipalType
from gpustack.schemas.workers import Worker
from gpustack.server.db import async_session

_PROTOBUF = "application/x-protobuf"
_MAX_BYTES = 4 * 1024 * 1024
_MAX_RECORDS = 4096
_MAX_INSTANCES = 256
_SERVICE = "service.name"
_LOG_FIELDS = {
    "request_id",
    "pd_coordinator_id",
    "logger",
    "exception.stacktrace",
    "method",
    "path",
    "response_code",
    "duration",
    "role",
    "engine_request_id",
    "pd_attempt_id",
    "prefill_endpoint",
    "decode_endpoint",
}
_INVALID = "Invalid Worker log identity"
_MALFORMED = "Malformed Worker log record"


def _number(value, *, zero: bool = False) -> int:
    # Docker filelog captures strings, while ParseJSON decodes numbers as doubles.
    kind = value.WhichOneof("value")
    if kind == "int_value":
        number = value.int_value
    elif kind == "double_value" and value.double_value.is_integer():
        number = int(value.double_value)
    elif kind == "string_value" and re.fullmatch(r"[0-9]{1,10}", value.string_value):
        number = int(value.string_value)
    else:
        raise HTTPException(400, _MALFORMED)
    if not (0 if zero else 1) <= number <= 2**31 - 1:
        raise HTTPException(400, _MALFORMED)
    return number


def _attributes(items, worker: Worker) -> dict:
    attrs = {}
    for attr in items:
        if attr.key in attrs:
            raise HTTPException(400, _MALFORMED)
        attrs[attr.key] = attr.value
    for key, expected in (("worker_id", worker.id), ("cluster_id", worker.cluster_id)):
        if key in attrs and _number(attrs[key]) != expected:
            raise ForbiddenException(message=_INVALID)
    if "worker_name" in attrs and attrs["worker_name"].string_value != worker.name:
        raise ForbiddenException(message=_INVALID)
    return attrs


def _normalize_record(record, worker, engine: bool) -> Optional[tuple]:
    attrs = _attributes(record.attributes, worker)
    if _SERVICE in attrs:
        raise ForbiddenException(message=_INVALID)
    if record.body.WhichOneof("value") != "string_value":
        raise HTTPException(400, _MALFORMED)
    workload = None
    if engine or {"model_id", "model_instance_id", "restart_count"}.intersection(attrs):
        # Worker proxy diagnostics can identify the target instance alone.
        # Engine archive paths always carry the full workload identity.
        if "model_instance_id" not in attrs:
            raise HTTPException(400, _MALFORMED)
        if engine and ("model_id" not in attrs or "restart_count" not in attrs):
            raise HTTPException(400, _MALFORMED)
        workload = (
            _number(attrs["model_id"]) if "model_id" in attrs else None,
            _number(attrs["model_instance_id"]),
            (
                _number(attrs["restart_count"], zero=True)
                if "restart_count" in attrs
                else None
            ),
        )

    # Keep only the structured metadata used by our log pipeline. Never forward
    # extra resource labels, tenant claims or aliases for authenticated identity.
    del record.attributes[:]
    for key, value in attrs.items():
        if key in _LOG_FIELDS and value.WhichOneof("value") in (
            "string_value",
            "int_value",
            "double_value",
            "bool_value",
        ):
            record.attributes.add(key=key).value.CopyFrom(value)
    record.attributes.add(key="worker_id").value.int_value = worker.id
    record.attributes.add(key="cluster_id").value.int_value = worker.cluster_id
    record.attributes.add(key="worker_name").value.string_value = worker.name
    if workload:
        for key, number in zip(
            ("model_id", "model_instance_id", "restart_count"), workload
        ):
            if number is not None:
                record.attributes.add(key=key).value.int_value = number
    return workload


def _decode_logs(
    payload: bytes, worker: Worker
) -> tuple[ExportLogsServiceRequest, list]:
    try:
        batch = ExportLogsServiceRequest.FromString(payload)
    except DecodeError:
        raise HTTPException(400, "Invalid OTLP logs") from None
    batch.DiscardUnknownFields()
    targets = []
    for group in batch.resource_logs:
        attrs = _attributes(group.resource.attributes, worker)
        service = attrs[_SERVICE].string_value if _SERVICE in attrs else None
        if service not in ("gpustack.worker", "gpustack.engine"):
            raise ForbiddenException(message=_INVALID)
        group.ClearField("resource")
        group.resource.attributes.add(key=_SERVICE).value.string_value = service
        group.ClearField("schema_url")
        for scope in group.scope_logs:
            scope.ClearField("scope")
            scope.ClearField("schema_url")
            for record in scope.log_records:
                if len(targets) >= _MAX_RECORDS:
                    raise HTTPException(413, "Too many log records")
                targets.append(
                    _normalize_record(record, worker, service == "gpustack.engine")
                )
    if not targets:
        raise HTTPException(400, "Empty OTLP logs")
    return batch, targets


async def _stale_targets(worker: Worker, targets: set) -> set:
    targets.discard(None)
    if not targets:
        return set()
    ids = {target[1] for target in targets}
    if len(ids) > _MAX_INSTANCES:
        raise HTTPException(413, "Too many log sources")
    async with async_session() as session:
        rows = await ModelInstance.all_by_ids(session, sorted(ids))
    instances = {instance.id: instance for instance in rows}
    stale = set()
    for target in targets:
        model_id, instance_id, restart = target
        instance = instances.get(instance_id)
        # A hard-deleted instance leaves no ownership proof. Drop its records
        # without losing unrelated logs already in the same Alloy batch.
        if instance is None:
            stale.add(target)
            continue
        current = instance.restart_count or 0
        if (
            instance.cluster_id != worker.cluster_id
            or (model_id is not None and instance.model_id != model_id)
            or (restart is not None and restart > current)
        ):
            raise ForbiddenException(message=_INVALID)
        # Match the current/previous archive window used by the log viewer.
        if (
            instance.deleted_at is not None
            or worker.id not in member_worker_ids(instance)
            or (restart is not None and restart < current - 1)
        ):
            stale.add(target)
    return stale


def _encode_logs(batch: ExportLogsServiceRequest, targets: list, stale: set) -> bytes:
    if stale:
        per_record = iter(targets)
        filtered = ExportLogsServiceRequest()
        for group in batch.resource_logs:
            accepted = filtered.resource_logs.add()
            accepted.resource.CopyFrom(group.resource)
            for scope in group.scope_logs:
                records = [
                    r for r in scope.log_records if next(per_record) not in stale
                ]
                if records:
                    accepted.scope_logs.add().log_records.extend(records)
            if not accepted.scope_logs:
                del filtered.resource_logs[-1]
        batch = filtered
    result = batch.SerializeToString()
    if len(result) > _MAX_BYTES:
        raise HTTPException(413, "Log batch too large")
    return result


async def ingest_worker_logs(
    request: Request, principal: Annotated[Principal, Depends(get_worker_principal)]
) -> Response:
    """Only a registered Worker may submit its own application and engine logs."""
    worker = principal.worker
    if (
        principal.kind != PrincipalType.SYSTEM
        or not principal.id
        or not worker
        or worker.system_principal_id != principal.id
        or worker.deleted_at is not None
        or not worker.cluster_id
    ):
        raise ForbiddenException(message="A bound Worker is required")
    cfg = request.app.state.server_config
    if not cfg.managed_log_export:
        raise ServiceUnavailableException("Managed log ingestion is unavailable")
    content = request.headers.get("content-type", "").partition(";")[0].strip().lower()
    encoding = request.headers.get("content-encoding", "").strip().lower()
    if content != _PROTOBUF or encoding not in ("", "identity"):
        raise HTTPException(415, "Expected uncompressed OTLP protobuf")

    limiter = getattr(request.app.state, "worker_log_limiter", None)
    if limiter is None:
        limiter = request.app.state.worker_log_limiter = asyncio.Semaphore(4)
    if limiter.locked():
        raise HTTPException(429, "Log ingestion is busy")
    try:
        async with limiter, asyncio.timeout(5):
            destination = managed_export.log_destination(cfg)
            body = bytearray()
            async for chunk in request.stream():
                if len(body) + len(chunk) > _MAX_BYTES:
                    raise HTTPException(413, "Log batch too large")
                body.extend(chunk)
            batch, targets = await _trace_cpu_work(_decode_logs, bytes(body), worker)
            stale = await _stale_targets(worker, set(targets))
            payload = await _trace_cpu_work(_encode_logs, batch, targets, stale)
            # An empty filtered protobuf batch only contains stale records.
            # Acknowledge it locally without contacting the Collector.
            if payload and not await managed_export.ingest_worker_logs(
                cfg, payload, destination=destination
            ):
                raise ServiceUnavailableException(
                    "Managed log ingestion is unavailable"
                )
    except TimeoutError:
        raise HTTPException(504, "Log ingestion timed out") from None
    return Response(content=b"", media_type=_PROTOBUF)
