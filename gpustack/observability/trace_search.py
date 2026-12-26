"""Read request-level spans directly from Tempo Search, without trace lookups."""

import asyncio
import logging
import time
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
    _CLUSTER_PATTERN,
    _GATEWAY,
    _GATEWAY_HTTP_CODE,
    _MAX_SPANS_PER_SET,
    _NANOSECONDS_PER_SECOND,
    _SERVER,
    _WORKER,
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
    _positive_int,
    _resource_service,
    _scoped_http,
    _search_batch,
    _search_limit_error,
    _search_metadata,
    _span_id,
    _span_sets,
    _tempo_trace_id,
    has_disconnect_flag,
)

logger = logging.getLogger(__name__)

HttpStatusFilter = Literal["2xx", "3xx", "4xx", "5xx", "disconnected"]
_EntryKey = Tuple[int, str, str]
_MAX_SEARCH_REQUESTS = 32
# Tempo 2.10 copies the scanner during scope lookahead. An attribute crossing
# its 1 KiB read boundary can consume the next buffer and truncate the query.
_SEARCH_QUERY_BYTES = 1024

# A page is searched from its newest end in slices of time. The first one is small,
# because an older slice may be a large scan for rows the page has no room for. An
# empty or thin slice grows the next one, a full or slow one halves it.
_FIRST_SLICE_SECONDS = 15 * 60
_MIN_SLICE_SECONDS = 60
_SLICE_GROWTH = 4
_SLOW_SLICE_SECONDS = 2
# Tempo needs about as long for one trace as for some hundred, so a query asks for
# more than a page. The larger number is for traffic that the smaller cannot judge.
_SLICE_TRACES = (500, 2000)
# The most traces to read again for entries that are newer than their trace.
_OVERLAP_TRACES = 2000

# The rows of a page whose replica is looked up in one query, which has to stay
# below that size, and how long the page waits for the answers.
_REPLICA_LOOKUP_BATCH = 12
_REPLICA_LOOKUP_TIMEOUT = 3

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
    """Return the same-span conditions that identify a platform entry.

    Without an instance they include the one numbered 0, where the Server holds a
    request until a replica serves. The row check rejects malformed names.
    """
    cluster = _CLUSTER_PATTERN.format(
        model=model_id,
        instance=instance_id if instance_id is not None else "[0-9]{1,19}",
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


def _late_query(query: str, lag: int) -> str:
    """Keep the entries that began more than a time after their trace.

    A trace lasts at least from its start to the end of the entry, so it is longer
    than the entry by at least the time between the two starts.
    """
    late = f" | {{trace:duration-span:duration>{lag}ns}} | by(span:id)"
    return query.replace(" | by(span:id)", late, 1)


def _overlap_estimate(traces: List[dict], covered: int) -> float:
    """Guess how many traces run at some moment of the time their starts cover."""
    lasted = sum(int(trace.get("durationMs", 0)) for trace in traces) * 1_000_000
    return len(traces) + lasted / covered


def _open_starts(
    traces: List[dict], position: TracePagePosition, cutoff: int
) -> List[int]:
    """Return the starts of the traces between the cutoff and the cursor."""
    keys = map(_candidate_key, traces)
    return [
        key[0]
        for key in keys
        if key[0] > cutoff and (position.boundary is None or key < position.boundary)
    ]


def _open_entry_starts(
    traces: List[dict], position: TracePagePosition, cutoff: int
) -> List[int]:
    """Return the starts of the entries between the cutoff and the cursor."""
    end = (position.before * _NANOSECONDS_PER_SECOND, "", "")
    last = min(end, position.after_entry or end)
    keys = {
        (
            int(span["startTimeUnixNano"]),
            _tempo_trace_id(trace["traceID"]) or "",
            _span_id(span["spanID"]) or "",
        )
        for trace in traces
        for group in _span_sets(trace)
        for span in group["spans"]
    }
    return [key[0] for key in keys if key[0] > cutoff and key < last]


async def _projected_batch(
    client: TempoQueryClient,
    base_url: str,
    search: _EntrySearch,
    position: TracePagePosition,
    page_size: int,
    budget: Iterator[int],
) -> Tuple[List[dict], Optional[int]]:
    """Read the newest traces of a slice.

    Returns:
        The traces, and the time after which they hold every entry of the slice.
        Without that time they hold all of them.
    """
    query = search.query()
    slice_start = position.start * _NANOSECONDS_PER_SECOND
    for limit in _SLICE_TRACES:
        candidates, cutoff = await _search_metadata(
            client,
            base_url,
            query,
            position,
            max(limit, page_size),
            projection="entries",
            budget=budget,
        )
        traces = list(candidates.values())
        if cutoff is None:
            return traces, None
        if cutoff // _NANOSECONDS_PER_SECOND >= position.before:
            return traces, cutoff

        # Tempo ranks traces by their start, so one below the cutoff may still
        # hold an entry above it. Tempo can also rank a trace by another fragment
        # than the one with the entry, so all traces of that time are read again.
        window = TracePagePosition(
            start=max(position.start, cutoff // _NANOSECONDS_PER_SECOND),
            end=position.before,
            before=position.before,
        )
        starts = _open_starts(traces, position, cutoff)
        # The guess may be wrong, so it has to fit twice.
        if (
            starts
            and 2 * _overlap_estimate(traces, max(starts) - cutoff) <= _OVERLAP_TRACES
        ):
            extra, more = await _search_metadata(
                client,
                base_url,
                query,
                window,
                _OVERLAP_TRACES,
                projection="overlap",
                budget=budget,
            )
            if more is None:
                floor = cutoff
                break

        # Too many requests run at once to read them all. Accept only the newest
        # entries, enough for a page. Another one of their time belongs to a trace
        # above the cutoff, unless it began later than its trace by more than the
        # time between the two. Few do, and those are read here.
        entries = _open_entry_starts(traces, position, cutoff) or starts
        if not entries:
            continue
        lag = sorted(entries, reverse=True)[:page_size][-1] - cutoff - 1
        late_query = _late_query(query, lag)
        if len(late_query.encode()) > _SEARCH_QUERY_BYTES:
            continue
        extra, more = await _search_metadata(
            client,
            base_url,
            late_query,
            window,
            _OVERLAP_TRACES,
            projection="overlap",
            budget=budget,
        )
        if more is None:
            floor = cutoff + lag
            break
    else:
        raise _SearchBudgetExceeded
    traces.extend(extra.values())
    # Below the start of the slice only overlapping traces remain, and the second
    # search covered them.
    return traces, floor if floor >= slice_start else None


def _next_width(width: int, seconds: float, full: bool) -> int:
    """Return how much time the slice after this one covers."""
    if full or seconds > _SLOW_SLICE_SECONDS:
        return max(_MIN_SLICE_SECONDS, width // 2)
    return width * _SLICE_GROWTH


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
    width = _FIRST_SLICE_SECONDS
    try:
        async with asyncio.timeout(_TEMPO_QUERY_TIMEOUT):
            while True:
                piece = scan.model_copy(
                    update={"start": max(position.start, scan.before - width)}
                )
                began = time.monotonic()
                traces, cutoff = await _projected_batch(
                    client, base_url, search, piece, page_size, budget
                )
                width = _next_width(width, time.monotonic() - began, cutoff is not None)
                if cutoff is None and piece.start > position.start:
                    cutoff = piece.start * _NANOSECONDS_PER_SECOND - 1
                rows = await client.run(
                    search.rows, traces, piece.start, scan.before, scan, usage_entries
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


async def _name_serving_instances(
    client: TempoQueryClient,
    base_url: str,
    model_id: int,
    items: List[RequestTraceRecord],
) -> None:
    """Name the replica of requests that the gateway sent on without one.

    Such a request waited at the Server until a replica served. The Worker that
    answered it names the replica in a span of the same trace. No replica is
    shown where there is more than one to choose from, or Tempo does not answer.
    """
    unnamed = {
        (row.trace_id, row.request_id): row
        for row in items
        if row.instance_id is None
        and row.observed_by == _GATEWAY
        and not row.usage_ambiguous
    }
    if not unnamed:
        return
    traces = sorted({trace_id for trace_id, _ in unnamed})
    start = min(row.started_at_ms for row in unnamed.values()) // 1000
    end = max(row.started_at_ms + row.duration_ms for row in unnamed.values())
    lookups = [
        _search_batch(
            client,
            base_url,
            _replica_query(model_id, traces[i : i + _REPLICA_LOOKUP_BATCH]),
            start,
            int(end // 1000) + 1,
            _REPLICA_LOOKUP_BATCH,
            _MAX_SPANS_PER_SET,
        )
        for i in range(0, len(traces), _REPLICA_LOOKUP_BATCH)
    ]
    served = defaultdict(dict)
    try:
        async with asyncio.timeout(_REPLICA_LOOKUP_TIMEOUT):
            answers = await asyncio.gather(*lookups)
        for payload, _ in answers:
            for trace in payload.get("traces") or []:
                trace_id = _tempo_trace_id(trace["traceID"])
                for group in _span_sets(trace):
                    for item in group["spans"]:
                        attrs = _attributes(item.get("attributes", []))
                        instance = _positive_int(
                            attrs.get("gpustack.model_instance_id")
                        )
                        key = (trace_id, attrs.get("gpustack.request_id"))
                        if instance and key in unnamed:
                            name = attrs.get("gpustack.model_instance_name")
                            served[key][instance] = name or served[key].get(instance)
    except (
        AttributeError,
        KeyError,
        ServiceUnavailableException,
        TimeoutError,
        TypeError,
        ValueError,
    ) as exc:
        logger.debug("Failed to look up serving replicas (%s)", type(exc).__name__)
        return
    for key, instances in served.items():
        if len(instances) == 1:
            ((instance_id, name),) = instances.items()
            row = unnamed[key]
            row.instance_id = instance_id
            row.instance_name = name[:255] if isinstance(name, str) else None


def _replica_query(model_id: int, trace_ids: List[str]) -> str:
    traces = "||".join(f'trace:id="{trace_id}"' for trace_id in trace_ids)
    return _project_query(
        f'resource.service.name="{_WORKER}"&&span.gpustack.model_id={model_id}'
        f"&&({traces})",
        (
            "span.gpustack.request_id",
            "span.gpustack.model_instance_id",
            "span.gpustack.model_instance_name",
        ),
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
        page = await _entry_page(client, base_url, search, position, page_size)
    except TimeoutError:
        raise ServiceUnavailableException("Trace query timed out") from None
    except (AttributeError, KeyError, TypeError, ValueError):
        raise ServiceUnavailableException("Trace query returned invalid data") from None
    if scope == "platform":
        await _name_serving_instances(client, base_url, model_id, page.items)
    return page
