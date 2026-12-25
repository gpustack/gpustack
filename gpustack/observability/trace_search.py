"""Read request-level spans directly from Tempo Search, without trace lookups."""

import asyncio
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Iterator, List, Literal, Optional, Set, Tuple

from gpustack.api.exceptions import ServiceUnavailableException
from gpustack.observability.request_traces import (
    ObservationSource,
    RequestTracePage,
    RequestTraceRecord,
    TempoQueryClient,
    TracePagePosition,
    _CLUSTER_ID,
    _CLUSTER_PATTERN,
    _GATEWAY,
    _GATEWAY_HTTP_CODE,
    _NANOSECONDS_PER_SECOND,
    _SERVER,
    _SGLANG_REQUEST_MODULE,
    _TEMPO_QUERY_TIMEOUT,
    _VLLM_MODULE_ATTRIBUTE,
    _SearchBudgetExceeded,
    _Span,
    _attributes,
    _candidate_key,
    _engine_phase,
    _identifier_literal,
    _instance_name,
    _resource_service,
    _scoped_http,
    _search_limit_error,
    _search_metadata,
    _span_id,
    _span_sets,
    _tempo_trace_id,
    has_disconnect_flag,
)

HttpStatusFilter = Literal["2xx", "3xx", "4xx", "5xx", "disconnected"]
_EntryKey = Tuple[int, str, str]
_MAX_SEARCH_REQUESTS = 32
# Tempo 2.10 copies the scanner during scope lookahead. An attribute crossing
# its 1 KiB read boundary can consume the next buffer and truncate the query.
_SEARCH_QUERY_BYTES = 1024

_HTTP_CLASSES = {"2xx": 2, "3xx": 3, "4xx": 4, "5xx": 5}
_DISCONNECT_PATTERN = "(^|.*,)[[:space:]]*DC[[:space:]]*(,.*|$)"

# Search returns attributes used to match an entry. Select its optional
# display fields as well, including paths that may be present on either source.
PLATFORM_FIELDS = (
    "span.http.response.status_code",
    "span.http.route",
    "span.url.path",
    "span.response_flags",
    "span.gpustack.cancelled",
    "span.gpustack.stream",
    "span.gpustack.model_instance_id",
    "span.gpustack.model_instance_name",
)

_MODEL_ID = "resource.gpustack.model_id"
_INSTANCE_ID = "resource.gpustack.engine_instance_id"
_INSTANCE_NAME = "resource.gpustack.engine_instance_name"
_ROLE = "resource.gpustack.engine_role"
_STATUS = "span.http.response.status_code"
# Model, instance and role are already matched on this span by the predicate.
NATIVE_FIELDS = (
    _INSTANCE_NAME,
    f"resource.{_VLLM_MODULE_ATTRIBUTE}",
    "span:kind",
    "span.http.request.method",
    "span.http.route",
    "span.url.path",
    _STATUS,
    "span.response_flags",
    "span.request_id",
    "span.gen_ai.request.id",
    "span.module",
    "span.rid",
)


# Exact ID predicates already return the matching ID. Project the other
# identity fields so the same entry checks can run locally.
NATIVE_ID_FIELDS = {
    "engine": (
        _INSTANCE_ID,
        _INSTANCE_NAME,
        _ROLE,
        f"resource.{_VLLM_MODULE_ATTRIBUTE}",
        "span.module",
        "span.rid",
        "span.gen_ai.request.id",
        "span.http.route",
        "span.url.path",
    ),
    "router": (
        _INSTANCE_ID,
        _INSTANCE_NAME,
        _ROLE,
        "span:kind",
        "span.http.request.method",
        "span.http.route",
        "span.url.path",
        _STATUS,
        "span.response_flags",
        "span.request_id",
    ),
}


def platform_predicate(
    model_id: int, instance_id: Optional[int], http_status: Optional[str]
) -> str:
    """Return the same-span conditions that identify a platform entry."""
    cluster = _CLUSTER_PATTERN.format(
        model=model_id,
        instance=instance_id if instance_id is not None else _CLUSTER_ID,
    )
    gateway = [
        f'resource.service.name="{_GATEWAY}"',
        'span.http.method="POST"',
        f'span.upstream_cluster=~"{cluster}"',
    ]
    server = [
        f'resource.service.name="{_SERVER}"',
        "span:kind=server",
        'span.http.request.method="POST"',
        "span.http.route!=nil",
        f"span.gpustack.model_id={model_id}",
    ]
    if instance_id is not None:
        server.append(f"span.gpustack.model_instance_id={instance_id}")

    status_pattern = _GATEWAY_HTTP_CODE
    if http_status == "disconnected":
        gateway.append(f'span.response_flags=~"{_DISCONNECT_PATTERN}"')
        server.append("span.gpustack.cancelled=true")
    elif http_status is not None:
        status_class = _HTTP_CLASSES[http_status]
        status_pattern = f"^0*{status_class}[0-9][0-9]$"
        server.append(
            f"(span.http.response.status_code>={status_class * 100}"
            f"&&span.http.response.status_code<{(status_class + 1) * 100})"
        )

    # Tempo returns the gateway's string-valued status as a matching attribute.
    # Selecting it or adding an integer predicate reads the integer column and
    # can return nil for this string value.
    gateway.append(f'span.http.status_code=~"{status_pattern}"')

    predicate = f'(({"&&".join(gateway)})||({"&&".join(server)}))'
    return predicate + '&&span.gpustack.request_id=~".+"'


def native_model_predicate(model_id: int) -> str:
    return f'({_MODEL_ID}="{model_id}"||{_MODEL_ID}={model_id})'


def native_predicate(
    scope: ObservationSource,
    model_id: int,
    instance_id: Optional[int],
    http_status: Optional[str],
) -> str:
    """Build the same-span conditions for managed native requests."""
    conditions = [native_model_predicate(model_id)]
    if instance_id is None:
        conditions.append(f'({_INSTANCE_ID}=~"[1-9][0-9]{{0,18}}"||{_INSTANCE_ID}>0)')
    else:
        conditions.append(
            f'({_INSTANCE_ID}="{instance_id}"||{_INSTANCE_ID}={instance_id})'
        )

    if scope == "engine":
        conditions.extend(
            (
                f'{_ROLE}=~"engine|prefill|decode"',
                f'(name="llm_request"||(span.module="{_SGLANG_REQUEST_MODULE}"'
                '&&span.rid=~".+"))',
            )
        )
    else:
        conditions.extend(
            (
                f'{_ROLE}="router"',
                "span:kind=server",
                'span.http.request.method="POST"',
                # The row check applies the full inference path allowlist.
                "(span.http.route!=nil||span.url.path!=nil)",
            )
        )
        if http_status == "disconnected":
            conditions.append(f'span.response_flags=~"{_DISCONNECT_PATTERN}"')
        elif http_status is not None:
            family = _HTTP_CLASSES[http_status]
            conditions.append(
                f'(({_STATUS}>={family * 100}&&{_STATUS}<{(family + 1) * 100})'
                f'||{_STATUS}=~"0*{family}[0-9][0-9]")'
            )
    return "&&".join(conditions)


def matches_http_status(row: RequestTraceRecord, http_status: Optional[str]) -> bool:
    """Check a projected row against the requested HTTP status class or flag."""
    if http_status is None:
        return True
    if http_status == "disconnected":
        return has_disconnect_flag(row.response_flags)
    return (
        row.status_code is not None
        and row.status_code // 100 == _HTTP_CLASSES[http_status]
    )


def _search_span(item: dict) -> _Span:
    span_id = _span_id(item["spanID"])
    if not span_id:
        raise ValueError("Missing entry span ID")
    # Tempo flattens projected resource and span fields into one attribute
    # list. Each scope queries model identity from only one of these sources.
    attrs = _attributes(item.get("attributes", []))
    return _Span(
        id=span_id,
        parent_id=None,
        name=item.get("name", ""),
        service=_resource_service(attrs),
        start=int(item["startTimeUnixNano"]),
        duration=int(item.get("durationNanos", 0)),
        status="unset",
        attrs=attrs,
        resource=attrs,
        kind=str(attrs.get("kind", "")).lower(),
    )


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


def _project_query(predicate: str, fields: Tuple[str, ...]) -> str:
    # Tempo combines fragments by Trace ID and keeps one span set per group.
    select = ",".join(("span:id", "name", "resource.service.name", *fields))
    return f"{{{predicate}}} | by(span:id) | select({select}) with (most_recent=true)"


@dataclass(frozen=True)
class _EntrySearch:
    scope: ObservationSource
    model_id: int
    instance_id: Optional[int]
    http_status: Optional[HttpStatusFilter]
    identifier: Optional[str]

    def query(self) -> str:
        if self.scope == "platform":
            predicate = platform_predicate(
                self.model_id, self.instance_id, self.http_status
            )
            fields = PLATFORM_FIELDS
        else:
            predicate = native_predicate(
                self.scope, self.model_id, self.instance_id, self.http_status
            )
            fields = NATIVE_FIELDS
        if not self.identifier:
            return _project_query(predicate, fields)
        value = _identifier_literal(self.identifier)
        names = {
            "platform": ("gpustack.request_id",),
            "router": ("request_id", "gen_ai.request.id"),
            "engine": ("gen_ai.request.id", "rid"),
        }
        matches = [f"span.{name}={value}" for name in names[self.scope]]
        if trace_id := _tempo_trace_id(self.identifier):
            matches.append(f'trace:id="{trace_id}"')
        match = "(" + "||".join(matches) + ")"
        query = _project_query(f"({predicate})&&{match}", fields)
        if len(query.encode()) <= _SEARCH_QUERY_BYTES:
            return query
        # Preserve exact matching and model isolation before falling back to
        # local matching for literals too long for Tempo's scanner.
        if self.scope == "platform":
            compact = f"({predicate})&&{match}"
            compact_fields = ("span.http.route", _STATUS, "span.response_flags")
            # Tempo also returns attributes matched by the server predicate.
            if self.http_status != "disconnected":
                compact_fields += ("span.gpustack.cancelled",)
            if self.instance_id is None:
                compact_fields += ("span.gpustack.model_instance_id",)
        else:
            compact = f"{native_model_predicate(self.model_id)}&&{match}"
            compact_fields = NATIVE_ID_FIELDS[self.scope]
        short = _project_query(compact, compact_fields)
        if len(short.encode()) <= _SEARCH_QUERY_BYTES:
            return short
        return _project_query(predicate, fields)

    def rows(
        self,
        traces: List[dict],
        start: int,
        end: int,
        position: TracePagePosition,
        usage_entries: Dict[str, Set[Tuple[str, str]]],
    ) -> List[Tuple[_EntryKey, RequestTraceRecord]]:
        start *= _NANOSECONDS_PER_SECOND
        end *= _NANOSECONDS_PER_SECOND
        rows = {}
        for trace in traces:
            trace_id = _tempo_trace_id(trace["traceID"])
            if not trace_id:
                continue
            for group in _span_sets(trace):
                for item in group["spans"]:
                    span = _search_span(item)
                    row = _entry_row(self.scope, trace_id, span, self.model_id)
                    if row is None:
                        continue
                    identity = (trace_id, span.id)
                    second = span.start // _NANOSECONDS_PER_SECOND
                    if (
                        self.scope == "platform"
                        and row.request_id
                        and position.start <= second < position.end
                    ):
                        usage_entries[row.request_id].add(identity)
                    key = (span.start, *identity)
                    if (
                        start <= span.start < end
                        and (position.after_entry is None or key < position.after_entry)
                        and self.matches(row, span)
                    ):
                        rows[identity] = (key, row)
        return sorted(rows.values(), key=lambda entry: entry[0], reverse=True)

    def matches(self, row: RequestTraceRecord, span: _Span) -> bool:
        if self.instance_id is not None and row.instance_id != self.instance_id:
            return False
        if not matches_http_status(row, self.http_status):
            return False
        return (
            not self.identifier
            or _tempo_trace_id(self.identifier) == row.trace_id
            or self.identifier == row.request_id
            or span.matches_request_id(self.identifier)
        )


async def _projected_batch(
    client: TempoQueryClient,
    base_url: str,
    search: _EntrySearch,
    position: TracePagePosition,
    page_size: int,
    budget: Iterator[int],
) -> Tuple[List[dict], Optional[int]]:
    query = search.query()
    candidates, cutoff = await _search_metadata(
        client,
        base_url,
        query,
        position,
        page_size,
        projection="entries",
        budget=budget,
    )
    traces = list(candidates.values())
    if cutoff is not None and cutoff // _NANOSECONDS_PER_SECOND < position.before:
        # This window includes entries above the cutoff whose trace may sort
        # below it. Tempo can rank the same trace by a different fragment here.
        window = TracePagePosition(
            start=max(position.start, cutoff // _NANOSECONDS_PER_SECOND),
            end=position.before,
            before=position.before,
        )
        extra, _ = await _search_metadata(
            client,
            base_url,
            query,
            window,
            # Allow for repeated primary results plus another page of traces.
            len(traces) + page_size,
            projection="overlap",
            budget=budget,
        )
        traces.extend(extra.values())
    if cutoff is not None and cutoff < position.start * _NANOSECONDS_PER_SECOND:
        # Only overlapping traces remain and the late-entry search covered them.
        cutoff = None
    return traces, cutoff


async def _entry_page(
    client: TempoQueryClient,
    base_url: str,
    search: _EntrySearch,
    position: TracePagePosition,
    page_size: int,
) -> RequestTracePage:
    budget = iter(range(_MAX_SEARCH_REQUESTS))
    scan = position.model_copy(
        update={"boundary": (position.end * _NANOSECONDS_PER_SECOND, "0")}
    )
    if position.after_entry:
        started, trace_id, _ = position.after_entry
        scan.before = min(position.end, started // _NANOSECONDS_PER_SECOND + 1)
        scan.boundary = (started, trace_id)
    entries = []
    usage_entries = defaultdict(set)
    next_key = None
    try:
        async with asyncio.timeout(_TEMPO_QUERY_TIMEOUT):
            while True:
                traces, cutoff = await _projected_batch(
                    client, base_url, search, scan, page_size, budget
                )
                rows = await client.run(
                    search.rows, traces, scan.start, scan.before, scan, usage_entries
                )
                if cutoff is not None:
                    rows = [r for r in rows if r[0][0] > cutoff]
                remaining = page_size - len(entries)
                entries.extend(rows[:remaining])
                if len(entries) == page_size:
                    if cutoff is not None or len(rows) > remaining:
                        next_key = entries[-1][0]
                    break
                if cutoff is None:
                    break
                # The entire tied timestamp is pending. Move past only the
                # completed portion, even when all its rows were filtered out.
                scan.after_entry = (cutoff + 1, "0", "0" * 16)
                scan.before = cutoff // _NANOSECONDS_PER_SECOND + 1
                scan.boundary = (cutoff + 1, "0")
                scan.skipped = _skipped(traces, scan.boundary)
    except (TimeoutError, _SearchBudgetExceeded) as exc:
        if scan.after_entry == position.after_entry:
            if isinstance(exc, _SearchBudgetExceeded):
                raise _search_limit_error() from None
            raise
        next_key = scan.after_entry

    items = [row for _, row in entries]
    for row in items:
        if row.request_id and len(usage_entries.get(row.request_id, ())) > 1:
            row.usage_ambiguous = True
    next_cursor = None
    if next_key:
        next_cursor = position.model_copy(
            update={"after_entry": next_key, "skipped": _skipped(traces, next_key[:2])}
        ).encode()
    return RequestTracePage(
        items=items, cursor=position.encode(), next_cursor=next_cursor
    )


def _skipped(traces: List[dict], boundary: Tuple[int, str]) -> int:
    second = boundary[0] // _NANOSECONDS_PER_SECOND
    consumed = set()
    for trace in traces:
        if "startTimeUnixNano" not in trace:
            continue
        started, trace_id = key = _candidate_key(trace)
        if started // _NANOSECONDS_PER_SECOND == second and key >= boundary:
            consumed.add(trace_id)
    return len(consumed)


async def search_trace_entries(
    client: TempoQueryClient,
    base_url: str,
    model_id: int,
    *,
    position: TracePagePosition,
    page_size: int,
    scope: ObservationSource,
    identifier: Optional[str],
    instance_id: Optional[int],
    http_status: Optional[HttpStatusFilter],
) -> RequestTracePage:
    """Return one bounded page of matching entries, including partial traces."""
    search = _EntrySearch(scope, model_id, instance_id, http_status, identifier)
    try:
        return await _entry_page(client, base_url, search, position, page_size)
    except TimeoutError:
        raise ServiceUnavailableException("Trace query timed out") from None
    except (AttributeError, KeyError, TypeError, ValueError):
        raise ServiceUnavailableException("Trace query returned invalid data") from None
