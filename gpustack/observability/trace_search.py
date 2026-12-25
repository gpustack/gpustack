"""Sample platform request entries in one bounded Tempo Search."""

import json
from collections import defaultdict
from dataclasses import dataclass
from typing import Optional

from gpustack.api.exceptions import BadRequestException, ServiceUnavailableException
from gpustack.observability.request_traces import (
    HttpStatusFilter,
    RequestTraceRecord,
    RequestTraceSamples,
    TempoQueryClient,
    TraceSampleQuery,
    _CLUSTER_ID,
    _CLUSTER_PATTERN,
    _GATEWAY,
    _GATEWAY_HTTP_CODE,
    _NANOSECONDS_PER_SECOND,
    _SERVER,
    _Span,
    _attributes,
    _instance_name,
    _scoped_http,
    _span_id,
    _tempo_trace_id,
    has_disconnect_flag,
)

_DISCONNECT_PATTERN = "(^|.*,)[[:space:]]*DC[[:space:]]*(,.*|$)"
# Tempo 2.10 can truncate a TraceQL attribute crossing its scanner buffer.
_SEARCH_QUERY_BYTES = 1024
DEFAULT_SAMPLE_SIZE = 20
MAX_SAMPLE_SIZE = 200


def _next_sample(
    sample: RequestTraceSamples,
    start: int,
    end: int,
    limit: int,
    extra_ns: Optional[int],
) -> None:
    """Offer a single follow-up search, keeping a split second in range."""
    boundary = sample.items[-1].started_at_ms // 1000
    newest = sample.items[0].started_at_ms // 1000
    # Tempo limits traces, not matching entries. Filtering a trace at the
    # boundary can consume the lookahead without yielding another visible row.
    split = extra_ns is None or extra_ns // _NANOSECONDS_PER_SECOND == boundary
    if split and limit == MAX_SAMPLE_SIZE and newest > boundary:
        # Newer seconds consumed part of the budget. Give the oldest second
        # a full batch, even when it is the first second of the search.
        sample.next_query = TraceSampleQuery(
            start=start, end=boundary + 1, page_size=limit
        )
        return
    if split and limit < MAX_SAMPLE_SIZE:
        # If a whole batch fits in one second, avoid re-reading the same
        # entries on several successive clicks just to reach the cap.
        dense = (
            limit >= DEFAULT_SAMPLE_SIZE and extra_ns is not None and newest == boundary
        )
        sample.next_query = TraceSampleQuery(
            start=start,
            end=end if extra_ns is None else boundary + 1,
            page_size=MAX_SAMPLE_SIZE if dense else min(limit * 2, MAX_SAMPLE_SIZE),
        )
        return
    sample.truncated = split
    if start < boundary < end:
        sample.next_query = TraceSampleQuery(
            start=start, end=boundary, page_size=min(limit, DEFAULT_SAMPLE_SIZE)
        )


def _empty_sample(
    start: int, end: int, limit: int, latest_overlap_ns: int
) -> RequestTraceSamples:
    """Move past overlapping traces whose matching entries start beyond end."""
    sample = RequestTraceSamples(items=[])
    # Tempo selects whole traces. Only entries beyond the right edge provide
    # a cutoff, even when older entries also consume the candidate budget.
    earlier = min(end - 1, latest_overlap_ns // _NANOSECONDS_PER_SECOND)
    if start < earlier:
        sample.truncated = True
        sample.next_query = TraceSampleQuery(
            start=start, end=earlier, page_size=min(limit, DEFAULT_SAMPLE_SIZE)
        )
    elif limit < MAX_SAMPLE_SIZE:
        sample.next_query = TraceSampleQuery(
            start=start, end=end, page_size=MAX_SAMPLE_SIZE
        )
    else:
        sample.truncated = True
    return sample


def _entry_row(
    trace_id: str, span: _Span, model_id: int
) -> Optional[RequestTraceRecord]:
    if not span.matches_entry("platform", model_id):
        return None
    _, instance_id = span.target
    status, flags = _scoped_http(span, "platform")
    stream = span.attrs.get("gpustack.stream")
    return RequestTraceRecord(
        trace_id=trace_id,
        entry_span_id=span.id,
        request_id=span.request_id,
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


def _matches_http_status(row: RequestTraceRecord, http_status: Optional[str]) -> bool:
    if not http_status:
        return True
    if http_status == "disconnected":
        return has_disconnect_flag(row.response_flags)
    return row.status_code is not None and row.status_code // 100 == int(http_status[0])


def _search_span(item: dict) -> _Span:
    span_id = _span_id(item["spanID"])
    if not span_id:
        raise ValueError("Missing entry span ID")
    attrs = _attributes(item.get("attributes", []))
    return _Span(
        id=span_id,
        parent_id=None,
        name=item.get("name", ""),
        service=attrs.get("service.name", ""),
        start=int(item["startTimeUnixNano"]),
        duration=int(item.get("durationNanos", 0)),
        status="unset",
        attrs=attrs,
        kind=str(attrs.get("kind", "")).lower(),
    )


@dataclass(frozen=True)
class _PlatformSearch:
    model_id: int
    identifier: Optional[str]
    http_status: Optional[HttpStatusFilter]
    min_duration_ms: Optional[int]
    instance_id: Optional[int]

    def query(self) -> str:
        cluster = _CLUSTER_PATTERN.format(
            model=self.model_id,
            instance=self.instance_id if self.instance_id is not None else _CLUSTER_ID,
        )
        gateway = (
            f'resource.service.name="{_GATEWAY}"&&span.http.method="POST"'
            f'&&span.upstream_cluster=~"{cluster}"'
        )
        server = (
            f'resource.service.name="{_SERVER}"&&span:kind=server'
            '&&span.http.request.method="POST"&&span.http.route!=nil'
            f"&&span.gpustack.model_id={self.model_id}"
        )
        if self.instance_id is not None:
            server += f"&&span.gpustack.model_instance_id={self.instance_id}"
        status = _GATEWAY_HTTP_CODE
        if self.http_status == "disconnected":
            gateway += f'&&span.response_flags=~"{_DISCONNECT_PATTERN}"'
            server += "&&span.gpustack.cancelled=true"
        elif self.http_status:
            family = int(self.http_status[0])
            status = f"^0*{family}[0-9][0-9]$"
            server += (
                f"&&span.http.response.status_code>={family * 100}"
                f"&&span.http.response.status_code<{(family + 1) * 100}"
            )
        # Tempo returns the gateway's string code through a matching predicate.
        # Selecting it directly reads the integer column and can return nil.
        gateway += f'&&span.http.status_code=~"{status}"'
        request_id = (
            "=" + json.dumps(self.identifier, ensure_ascii=False)
            if self.identifier
            else '=~".+"'
        )
        predicate = f"(({gateway})||({server}))&&span.gpustack.request_id{request_id}"
        if self.min_duration_ms:
            predicate += f"&&duration>={self.min_duration_ms}ms"

        # A fallback can produce distinct entries in fragments of one trace.
        # Keep each entry's own fields without loading any trace details.
        query = (
            f"{{{predicate}}} | by(span:id) | select(span:id,name,resource.service.name,"
            "span.http.response.status_code,span.http.route,span.response_flags,"
            "span.gpustack.cancelled,span.gpustack.model_instance_id"
        )
        optional = (
            ",span.url.path,span.gpustack.stream,span.gpustack.model_instance_name"
        )
        suffix = ") with (most_recent=true)"
        # Drop only optional display fields for long IDs. Never replace an
        # exact ID lookup with an unfiltered sample of the model's traffic.
        if len((query + optional + suffix).encode()) <= _SEARCH_QUERY_BYTES:
            return query + optional + suffix
        if len((query + suffix).encode()) > _SEARCH_QUERY_BYTES:
            raise BadRequestException(
                "Request ID is too long for a Tempo search",
                details={"code": "trace_request_id_too_long"},
            )
        return query + suffix

    def samples(
        self, payload: dict, start: int, end: int, limit: int
    ) -> RequestTraceSamples:
        entries = {}
        usage_entries = defaultdict(set)
        traces = payload.get("traces") or []
        latest_overlap_ns = 0
        for trace in traces:
            trace_id = _tempo_trace_id(trace["traceID"])
            if not trace_id:
                continue
            # Older Tempo responses expose just the first group as spanSet.
            for group in trace.get("spanSets") or [trace["spanSet"]]:
                for item in group["spans"]:
                    span = _search_span(item)
                    row = _entry_row(trace_id, span, self.model_id)
                    if row is None:
                        continue
                    identity = (trace_id, span.id)
                    usage_entries[row.request_id].add(identity)
                    if not self.matches(row):
                        continue
                    second = span.start // _NANOSECONDS_PER_SECOND
                    if second >= end:
                        latest_overlap_ns = max(
                            latest_overlap_ns, int(trace.get("startTimeUnixNano") or 0)
                        )
                    elif second >= start:
                        entries[identity] = (span.start, row)
        if not entries and len(traces) > limit:
            return _empty_sample(start, end, limit, latest_overlap_ns)
        ordered = sorted(entries, key=lambda k: (entries[k][0], k), reverse=True)
        items = [entries[k][1] for k in ordered[:limit]]
        for row in items:
            row.usage_ambiguous = len(usage_entries[row.request_id]) > 1
        sample = RequestTraceSamples(items=items)
        if len(ordered) > limit or len(traces) > limit:
            extra_ns = entries[ordered[limit]][0] if len(ordered) > limit else None
            _next_sample(sample, start, end, limit, extra_ns)
        # Tempo may stop early after filling its limit (including lookahead).
        # Otherwise an unfinished search cannot establish an empty result.
        metrics = payload.get("metrics") or {}
        if len(traces) <= limit and int(metrics.get("completedJobs", 0)) < int(
            metrics.get("totalJobs", 0)
        ):
            if not items:
                raise ServiceUnavailableException(
                    "Trace query returned incomplete data"
                )
            sample.truncated = True
        return sample

    def matches(self, row: RequestTraceRecord) -> bool:
        return (
            (not self.identifier or row.request_id == self.identifier)
            and (self.instance_id is None or row.instance_id == self.instance_id)
            and _matches_http_status(row, self.http_status)
            and row.duration_ms >= (self.min_duration_ms or 0)
        )


async def search_platform_requests(
    client: TempoQueryClient,
    base_url: str,
    model_id: int,
    *,
    start: int,
    end: int,
    limit: int,
    identifier: Optional[str],
    http_status: Optional[HttpStatusFilter],
    min_duration_ms: Optional[int],
    instance_id: Optional[int] = None,
) -> RequestTraceSamples:
    """Use one search with a lookahead, without automatically refilling a batch."""
    search = _PlatformSearch(
        model_id, identifier, http_status, min_duration_ms, instance_id
    )
    payload = await client.get_json(
        f"{base_url}/api/search",
        {
            "q": search.query(),
            "start": start,
            "end": end,
            "limit": limit + 1,
            "spss": 1,
        },
    )
    try:
        return await client.run(search.samples, payload, start, end, limit)
    except (AttributeError, KeyError, TypeError, ValueError):
        raise ServiceUnavailableException("Trace query returned invalid data") from None
