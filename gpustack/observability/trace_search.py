"""Index managed OTLP entry spans and page them in a stable order."""

import asyncio
import logging
import time
from collections import deque
from typing import Iterator, Optional

from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceRequest,
    ExportTraceServiceResponse,
)
from sqlalchemy import delete, func, insert, or_, tuple_
from sqlalchemy.exc import IntegrityError
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack import envs
from gpustack.observability.request_traces import (
    HttpStatusFilter,
    ObservationSource,
    RequestTracePage,
    RequestTraceRecord,
    TracePagePosition,
    _NANOSECONDS_PER_SECOND,
    _Span,
    _engine_phase,
    _instance_name,
    _resource_service,
    _run_trace_thread,
    _scoped_http,
    _tempo_trace_id,
    has_disconnect_flag,
)
from gpustack.observability.tempo import tempo_retention_ns
from gpustack.schemas.request_trace_entry import RequestTraceEntry as Entry
from gpustack.server.db import async_session

logger = logging.getLogger(__name__)

_HTTP_CLASSES = {"2xx": 2, "3xx": 3, "4xx": 4, "5xx": 5}
_WRITE_BATCH = 500
_DELETE_BATCH = 5000
# About 50 seconds at 100 requests/s with four entries per request.
_MAX_PENDING = 20_000


def _entry_row(
    scope: ObservationSource, trace_id: str, span: _Span, model_id: int
) -> Optional[RequestTraceRecord]:
    if not span.matches_entry(scope, model_id):
        return None
    platform = scope == "platform"
    _, instance_id = span.target if platform else span.native_target
    status, flags = _scoped_http(span, scope)
    stream = span.attrs.get("gpustack.stream") if platform else None
    return RequestTraceRecord(
        trace_id=trace_id,
        entry_span_id=span.id,
        observation_source=scope,
        engine_phase=_engine_phase(span),
        request_id=span.request_id if platform else span.native_request_id,
        started_at_ms=span.start // 1_000_000,
        duration_ms=span.duration / 1_000_000,
        observed_by=span.service,
        path=span.path,
        status_code=status,
        response_flags=flags,
        stream=stream if type(stream) is bool else None,
        instance_id=instance_id,
        instance_name=(
            _instance_name(instance_id, [span], [span]) if instance_id else None
        ),
        outcome=None,
        has_engine=None,
        engine=None,
    )


def _otlp_attributes(attributes) -> dict:
    result = {}
    for attr in attributes:
        kind = attr.value.WhichOneof("value")
        if kind in ("string_value", "int_value", "bool_value"):
            value = getattr(attr.value, kind)
            if isinstance(value, str) and "\x00" in value:
                continue
            result[attr.key] = value
    return result


def _request_id(value: object) -> Optional[str]:
    # A shortened ID could match an unrelated request or usage record.
    if isinstance(value, str) and 0 < len(value) <= 255:
        return value
    return None


def _project(
    span: _Span, trace_id: str, scope: ObservationSource, model_id: int
) -> Optional[dict]:
    row = _entry_row(scope, trace_id, span, model_id)
    if not row or (row.instance_id or 0) >= 2**31:
        return None
    return dict(
        model_id=model_id,
        scope=scope,
        trace_id=trace_id,
        entry_span_id=span.id,
        started_ns=span.start,
        duration_ns=span.duration,
        request_id=_request_id(row.request_id),
        status_code=row.status_code,
        status_class=row.status_code // 100 if row.status_code else None,
        response_flags=row.response_flags[:255] if row.response_flags else None,
        disconnected=has_disconnect_flag(row.response_flags),
        observed_by=row.observed_by[:255],
        engine_phase=row.engine_phase,
        path=row.path,
        stream=row.stream,
        instance_id=row.instance_id,
        instance_name=row.instance_name,
    )


def _otlp_spans(batch: ExportTraceServiceRequest) -> Iterator[tuple[_Span, str]]:
    for group in batch.resource_spans:
        resource = _otlp_attributes(group.resource.attributes)
        if not isinstance(resource.get("service.name", ""), str):
            continue
        service = _resource_service(resource)
        for scope in group.scope_spans:
            for item in scope.spans:
                if len(item.span_id) != 8 or item.span_id == bytes(8):
                    continue
                if max(item.start_time_unix_nano, item.end_time_unix_nano) >= 2**63:
                    continue
                span = _Span(
                    id=item.span_id.hex(),
                    parent_id=None,
                    name=item.name,
                    service=service,
                    start=item.start_time_unix_nano,
                    duration=max(
                        0, item.end_time_unix_nano - item.start_time_unix_nano
                    ),
                    status="unset",
                    attrs=_otlp_attributes(item.attributes),
                    resource=resource,
                    kind=str(item.kind),
                )
                yield span, _tempo_trace_id(item.trace_id.hex())


def _project_batch(batch: ExportTraceServiceRequest | bytes) -> list[dict]:
    """Keep valid entries even if another span in the batch cannot be projected."""
    if isinstance(batch, bytes):
        batch = ExportTraceServiceRequest.FromString(batch)
    rows = []
    logged_failure = False
    for span, trace_id in _otlp_spans(batch):
        scope = span.native_source or "platform"
        model_id, _ = span.target if scope == "platform" else span.native_target
        if not model_id or model_id >= 2**31 or not trace_id:
            continue
        try:
            if row := _project(span, trace_id, scope, model_id):
                rows.append(row)
        except Exception as exc:
            if not logged_failure:
                logger.error("Failed to project trace entries (%s)", type(exc).__name__)
                logged_failure = True
    return rows


def _record(entry: Entry) -> RequestTraceRecord:
    return RequestTraceRecord(
        trace_id=entry.trace_id,
        entry_span_id=entry.entry_span_id,
        observation_source=entry.scope,
        started_at_ms=entry.started_ns // 1_000_000,
        duration_ms=entry.duration_ns / 1_000_000,
        request_id=entry.request_id,
        observed_by=entry.observed_by,
        engine_phase=entry.engine_phase,
        path=entry.path,
        status_code=entry.status_code,
        response_flags=entry.response_flags,
        stream=entry.stream,
        instance_id=entry.instance_id,
        instance_name=entry.instance_name,
        outcome=None,
        has_engine=None,
        engine=None,
    )


async def _mark_shared_requests(
    session: AsyncSession, model_id: int, items: list[RequestTraceRecord]
) -> None:
    # A fallback can land on another page or be hidden by a status/instance
    # filter. Check only the requested IDs, across this model's platform rows.
    ids = {row.request_id for row in items if row.request_id}
    if not ids:
        return
    stmt = (
        select(Entry.request_id)
        .where(
            Entry.model_id == model_id,
            Entry.scope == "platform",
            Entry.request_id.in_(list(ids)),
        )
        .group_by(Entry.request_id)
        .having(func.count() > 1)
    )
    shared = set(await session.exec(stmt))
    for row in items:
        row.usage_ambiguous = row.request_id in shared


async def search_index(
    session: AsyncSession,
    model_id: int,
    *,
    scope: ObservationSource,
    position: TracePagePosition,
    page_size: int,
    identifier: Optional[str],
    instance_id: Optional[int],
    http_status: Optional[HttpStatusFilter],
) -> RequestTracePage:
    """Read one page for the model authorized by TraceModelDep."""
    order = (Entry.started_ns, Entry.trace_id, Entry.entry_span_id)
    stmt = select(Entry).where(
        Entry.model_id == model_id,
        Entry.scope == scope,
        Entry.started_ns >= position.start * _NANOSECONDS_PER_SECOND,
        Entry.started_ns < position.end * _NANOSECONDS_PER_SECOND,
    )
    if position.after_entry:
        # The explicit time bound also lets MySQL seek to the boundary
        # when it cannot use the tuple comparison as an index range.
        stmt = stmt.where(
            Entry.started_ns <= position.after_entry[0],
            tuple_(*order) < position.after_entry,
        )
    if instance_id is not None:
        stmt = stmt.where(Entry.instance_id == instance_id)
    if http_status == "disconnected":
        stmt = stmt.where(Entry.disconnected)
    elif http_status:
        stmt = stmt.where(Entry.status_class == _HTTP_CLASSES[http_status])
    if identifier:
        matches = [Entry.request_id == identifier]
        if trace_id := _tempo_trace_id(identifier):
            matches.append(Entry.trace_id == trace_id)
        stmt = stmt.where(or_(*matches))
    if instance_id is None and not identifier and http_status != "disconnected":
        # A backward scan of the global expiry index can read every newer
        # entry from other models before reaching an idle model's first page.
        stmt = stmt.with_hint(
            Entry, "IGNORE INDEX (ix_trace_expiry)", dialect_name="mysql"
        )
    stmt = stmt.order_by(*(column.desc() for column in order)).limit(page_size + 1)
    entries = (await session.exec(stmt)).all()
    items = [_record(entry) for entry in entries[:page_size]]
    if scope == "platform":
        await _mark_shared_requests(session, model_id, items)
    next_cursor = None
    if len(entries) > page_size:
        last = entries[page_size - 1]
        key = (last.started_ns, last.trace_id, last.entry_span_id)
        next_cursor = position.model_copy(update={"after_entry": key}).encode()
    return RequestTracePage(
        items=items,
        cursor=position.encode(),
        next_cursor=next_cursor,
    )


async def _insert_entries(rows: list[dict]) -> None:
    # Exporters can resend an entire batch after an acknowledgement is lost.
    # Keep the common case a single bulk insert on all supported databases.
    entries = {(r["trace_id"], r["entry_span_id"]): r for r in rows}
    async with async_session() as session:
        try:
            await session.exec(insert(Entry.__table__), params=list(entries.values()))
            await session.commit()
        except IntegrityError:
            await session.rollback()
            keys = (Entry.trace_id, Entry.entry_span_id)
            existing = await session.exec(
                select(*keys).where(tuple_(*keys).in_(list(entries)))
            )
            for key in existing:
                entries.pop(tuple(key), None)
            if entries:
                await session.exec(
                    insert(Entry.__table__), params=list(entries.values())
                )
                await session.commit()


async def prune_entries() -> None:
    """Evict old entries in short transactions."""
    cutoff = time.time_ns() - tempo_retention_ns()
    limit = envs.TRACE_INDEX_MAX_BYTES // envs.TRACE_INDEX_ENTRY_BYTES
    async with async_session() as session:
        count = (await session.exec(select(func.count()).select_from(Entry))).one()
        if count > limit:
            # Anchor eviction to the newest 90%. A concurrent pruner can remove
            # old rows without moving this boundary. Keep ties at the cutoff.
            boundary = (
                select(Entry.started_ns)
                .order_by(Entry.started_ns.desc())
                .offset(limit * 9 // 10 - 1)
                .limit(1)
            )
            keep_from = (await session.exec(boundary)).first()
            if keep_from is not None:
                cutoff = max(cutoff, keep_from)

    oldest = (
        select(Entry.started_ns)
        .where(Entry.started_ns < cutoff)
        .order_by(Entry.started_ns)
        .limit(_DELETE_BATCH)
    )
    while True:
        async with async_session() as session:
            times = (await session.exec(oldest)).all()
            if not times:
                return
            await session.exec(delete(Entry).where(Entry.started_ns <= times[-1]))
            await session.commit()
        await asyncio.sleep(0)


class TraceIndex:
    """Batch list writes independently of inference and OTLP delivery."""

    def __init__(self):
        self.pending = deque()
        self._projection_slots = asyncio.Semaphore(4)
        self.stopped = asyncio.Event()

    async def accept(
        self,
        batch: ExportTraceServiceRequest | bytes,
        result: ExportTraceServiceResponse,
    ) -> None:
        # Tempo has already acknowledged the export. Never ask the sender to
        # replay a successful batch because its list projection failed.
        if result.partial_success.rejected_spans:
            # OTLP reports only a count, not which spans were rejected.
            logger.warning("Skipping trace index batch after partial Tempo rejection")
            return
        try:
            async with self._projection_slots:
                rows = await _run_trace_thread(_project_batch, batch)
        except Exception as exc:
            logger.error("Failed to decode trace batch (%s)", type(exc).__name__)
            return
        available = _MAX_PENDING - len(self.pending)
        if len(rows) > available:
            logger.warning(
                "Trace index queue full, dropping %d entries", len(rows) - available
            )
            rows = rows[:available]
        self.pending.extend(rows)

    async def run(self) -> None:
        while not self.stopped.is_set() or self.pending:
            try:
                await asyncio.wait_for(self.stopped.wait(), 0.25)
            except asyncio.TimeoutError:
                pass
            while self.pending:
                size = min(len(self.pending), _WRITE_BATCH)
                batch = [self.pending.popleft() for _ in range(size)]
                for attempt in range(2):
                    try:
                        await _insert_entries(batch)
                        break
                    except Exception as exc:
                        # SQL exceptions can include every row in the batch.
                        if attempt == 0:
                            await asyncio.sleep(1)
                            continue
                        logger.error(
                            "Failed to store %d trace entries (%s)",
                            len(batch),
                            type(exc).__name__,
                        )

    async def cleanup(self) -> None:
        while True:
            try:
                await prune_entries()
            except Exception:
                logger.exception("Failed to prune trace entries")
            await asyncio.sleep(30 * 60)
