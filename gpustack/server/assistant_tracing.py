"""Resolve request and trace IDs and explain latency across serving stages."""

import re
from typing import List, Optional
from urllib.parse import parse_qs, urlsplit

import httpx

from gpustack.observability.request_traces import (
    SPAN_ID,
    TRACE_ID,
    HttpStatusFilter,
    ObservationSource,
    _GATEWAY_ROUTE,
    _PD_ENGINE_SERVICE,
    _VLLM_ROUTER,
)
from gpustack.server.assistant_optimization import ReadJSON

_TRACE_PATH = re.compile(rf'(?:/v2/)?models/([0-9]+)/request-traces/({TRACE_ID})')
_TRACE_QUERY_FIELDS = ('entry_span_id', 'request_id', 'scope')
_REFERENCE_FIELDS = ('trace_id', 'entry_span_id', 'request_id')
_LIST_FIELDS = (
    *_REFERENCE_FIELDS,
    *(
        'started_at_ms duration_ms status_code response_flags instance_id instance_name '
        'observation_source engine_phase request_metrics'
    ).split(),
)
_REQUEST_FIELDS = _LIST_FIELDS + (
    'outcome',
    'has_engine',
    'observed_by',
    'path',
    'stream',
)
_SPAN_FIELDS = (
    'id parent_id name service role phase start_offset_ms duration_ms status'
).split()
_TIMED_ROLES = ('gateway', 'proxy', 'router', 'engine')
_ROLE_PRIORITY = {'engine': 3, 'router': 4, 'proxy': 5, 'gateway': 6}
_MAX_KEY_SPANS = 25
_UNAVAILABLE_STATUSES = (502, 503, 504)
_LONG_INPUT_TOKENS = 4096
_PREFILL_TOKENS_PER_SECOND = 1000.0


def _validate_model_id(model_id: int) -> None:
    if type(model_id) is not int or model_id <= 0:
        raise ValueError('model_id must be a positive integer.')


def _reference_id(name: str, value: Optional[str], pattern: str) -> Optional[str]:
    if value is None:
        return None
    if not isinstance(value, str) or not re.fullmatch(pattern, value):
        raise ValueError(f'Invalid {name}.')
    return value.lower()


def _merge_reference(name: str, explicit, parsed):
    if explicit is not None and parsed is not None and explicit != parsed:
        raise ValueError(f'Conflicting {name} values.')
    return explicit if explicit is not None else parsed


def _parse_trace_path(value: str) -> dict:
    url = urlsplit(value)
    if url.scheme or url.netloc:
        if (
            url.scheme not in ('http', 'https')
            or not url.hostname
            or not url.path.startswith('/v2/')
        ):
            raise ValueError('Invalid request trace URL.')
    match = _TRACE_PATH.fullmatch(url.path)
    if not match:
        raise ValueError('Expected a request trace detail URL, path, or ID.')
    params = parse_qs(
        url.query,
        keep_blank_values=True,
        strict_parsing=True,
        max_num_fields=len(_TRACE_QUERY_FIELDS),
    )
    if any(
        key not in _TRACE_QUERY_FIELDS or len(values) != 1
        for key, values in params.items()
    ):
        raise ValueError('Invalid request trace URL query parameters.')
    return {
        'model_id': int(match[1]),
        'trace_id': match[2],
        **{key: values[0] for key, values in params.items()},
    }


def parse_trace_reference(
    trace_url_or_id: Optional[str] = None,
    *,
    model_id: Optional[int] = None,
    trace_id: Optional[str] = None,
    entry_span_id: Optional[str] = None,
    request_id: Optional[str] = None,
    scope: Optional[ObservationSource] = None,
) -> dict:
    """Extract identifiers from explicit fields or a request trace reference.

    Args:
        trace_url_or_id: HTTP(S) detail URL, detail path, or bare trace ID.
        model_id: Explicit deployment identifier.
        trace_id: Explicit trace identifier.
        entry_span_id: Explicit entry span identifier.
        request_id: Explicit inference request identifier.
        scope: Entry source selected in the trace list.

    Returns:
        Identifiers suitable for requests through the local platform API reader.

    Raises:
        ValueError: The reference is malformed or identifies conflicting targets.
    """
    parsed = {}
    if trace_url_or_id is not None:
        if not isinstance(trace_url_or_id, str):
            raise ValueError('Expected a request trace detail URL, path, or ID.')
        value = trace_url_or_id.strip()
        parsed = (
            {'trace_id': value}
            if re.fullmatch(TRACE_ID, value)
            else _parse_trace_path(value)
        )
    if model_id is not None:
        _validate_model_id(model_id)
    model_id = _merge_reference('model_id', model_id, parsed.get('model_id'))
    if model_id is not None:
        _validate_model_id(model_id)
    request_id = _merge_reference('request_id', request_id, parsed.get('request_id'))
    if request_id is not None and (
        not isinstance(request_id, str) or not request_id.strip()
    ):
        raise ValueError('Invalid request_id.')
    reference = {
        'model_id': model_id,
        'trace_id': _merge_reference(
            'trace_id',
            _reference_id('trace_id', trace_id, TRACE_ID),
            _reference_id('trace_id', parsed.get('trace_id'), TRACE_ID),
        ),
        'entry_span_id': _merge_reference(
            'entry_span_id',
            _reference_id('entry_span_id', entry_span_id, SPAN_ID),
            _reference_id('entry_span_id', parsed.get('entry_span_id'), SPAN_ID),
        ),
        'request_id': request_id,
    }
    scope = _merge_reference('scope', scope, parsed.get('scope'))
    if scope is not None:
        if scope not in ('platform', 'router', 'engine'):
            raise ValueError('Invalid request trace scope.')
        if reference['trace_id'] and not reference['entry_span_id']:
            raise ValueError('A scoped trace ID requires entry_span_id.')
        reference['scope'] = scope
    return reference


def _select_fields(values: dict, fields) -> dict:
    return {field: values[field] for field in fields if field in values}


def _span_role(span: dict) -> str:
    if span['role'] == 'other' and span['service'] == _VLLM_ROUTER:
        return 'router'
    return span['role']


def _span_end(span: dict) -> float:
    return span['start_offset_ms'] + span['duration_ms']


def _span_coverage(spans: List[dict]) -> Optional[float]:
    if not spans:
        return None
    duration = 0.0
    covered_until = spans[0]['start_offset_ms']
    for span in spans:
        end = _span_end(span)
        duration += max(0.0, end - max(covered_until, span['start_offset_ms']))
        covered_until = max(covered_until, end)
    return duration


def _handoff_gap(engine_spans: List[dict]) -> Optional[float]:
    phases = {'prefill': [], 'decode': []}
    for span in engine_spans:
        phase = span.get('phase')
        if phase is None and (match := _PD_ENGINE_SERVICE.fullmatch(span['service'])):
            phase = match[1]
        if phase:
            phases[phase].append(span)
    prefill, decode = phases['prefill'], phases['decode']
    if not prefill or not decode:
        return None
    decode_start = decode[0]['start_offset_ms']
    # Use the latest end of prefill work that started before this decode.
    prefill_end = max(
        (
            _span_end(span)
            for span in prefill
            if span['start_offset_ms'] <= decode_start
        ),
        default=decode_start,
    )
    return max(0.0, decode_start - prefill_end)


def _span_breakdown(total: float, spans: List[dict], attempts: dict) -> dict:
    by_role = {role: [] for role in _TIMED_ROLES}
    for span in spans:
        if (role := _span_role(span)) in by_role:
            by_role[role].append(span)
    # Each role measures the union of its wall-clock intervals. Different
    # roles can cover the same time and their durations are not additive.
    durations = {
        f'{role}_span_ms': _span_coverage(role_spans)
        for role, role_spans in by_role.items()
    }
    engine_duration = durations['engine_span_ms']
    return {
        'total_ms': total,
        'span_timing': 'wall_clock_union_by_role',
        **durations,
        'platform_overhead_ms': (
            max(0.0, total - engine_duration) if engine_duration is not None else None
        ),
        'pd_handoff_gap_ms': _handoff_gap(by_role['engine']),
        'gateway_attempts': len(attempts),
        'retry_count': max(0, len(attempts) - 1),
        'attempted_instance_ids': list(
            dict.fromkeys(attempt['instance_id'] for attempt in attempts.values())
        ),
        'attempts': list(attempts.values()),
    }


def _gateway_attempts(spans: List[dict]) -> dict:
    attempts = {}
    for span in spans:
        if span['role'] == 'gateway' and (
            match := _GATEWAY_ROUTE.fullmatch(span['name'])
        ):
            attempts[span['id']] = {
                'instance_id': int(match[2]),
                'duration_ms': span['duration_ms'],
                'status': span['status'],
            }
    return attempts


def _phase_metrics(record: dict, phase: str) -> dict:
    by_phase = record.get('engine_by_phase') or {}
    if any(by_phase.values()):
        return by_phase.get(phase) or {}
    return record.get('engine') or {}


def _prefill_signals(prefill: dict, throughput: Optional[float]) -> List[str]:
    queue, ttft = prefill.get('queue_ms'), prefill.get('ttft_ms')
    prefill_ms, tokens = prefill.get('prefill_ms'), prefill.get('input_tokens')
    signals = []
    if queue is not None and (queue >= 1000 or (ttft and queue >= 0.4 * ttft)):
        signals.append('queue_dominated')
    if prefill_ms is not None and (
        prefill_ms >= 1000 or (ttft and prefill_ms >= 0.5 * ttft)
    ):
        if tokens is None or throughput is None:
            return signals
        # Treat throughput as a diagnostic heuristic, not a backend SLA.
        if throughput < _PREFILL_TOKENS_PER_SECOND:
            signals.append('prefill_slow')
        elif tokens >= _LONG_INPUT_TOKENS:
            signals.append('prefill_long_input')
    return signals


def _decode_signals(decode: dict, total: float) -> List[str]:
    if (decode.get('tpot_ms') or 0) >= 100:
        return ['decode_high_tpot']
    duration = decode.get('decode_ms')
    if (
        total > 0
        and duration is not None
        and duration >= 0.5 * total
        and (decode.get('output_tokens') or 0) >= 512
    ):
        return ['decode_long_output']
    return []


def _trace_signals(request: dict, breakdown: dict, spans_complete: bool) -> List[str]:
    signals = []
    status = request.get('status_code')
    outcome = request.get('outcome')
    if outcome == 'error' or (status is not None and status >= 400):
        signals.append('error_response')
    if outcome == 'cancelled' or status == 499:
        signals.append('client_cancelled')
    if breakdown['retry_count']:
        signals.append('gateway_retry')
    if not request['has_engine']:
        signals.append('no_engine_spans')
    if (breakdown['pd_handoff_gap_ms'] or 0) >= 500 and spans_complete:
        signals.append('pd_handoff_slow')
    overhead, total = breakdown['platform_overhead_ms'], breakdown['total_ms']
    if (
        request['has_engine']
        and spans_complete
        and overhead is not None
        and overhead >= 500
        and total > 0
        and overhead >= 0.3 * total
    ):
        signals.append('platform_overhead')
    return signals


def _span_priority(span: dict, entry_span_id: Optional[str], attempts: dict) -> int:
    if span['id'] == entry_span_id:
        return 0
    if span['status'] == 'error':
        return 1
    if span['id'] in attempts:
        return 2
    return _ROLE_PRIORITY.get(_span_role(span), 7)


def summarize_trace_detail(detail: dict) -> dict:
    """Summarize a RequestTraceDetail without fetching any additional evidence.

    Args:
        detail: Authorized detail payload from the platform API.

    Returns:
        Timing, diagnostic signals, selected spans, and log correlation hints.
    """
    record = detail['request']
    request = _select_fields(record, _REQUEST_FIELDS)
    spans = sorted(detail['spans'], key=lambda span: span['start_offset_ms'])
    spans_total = detail['span_count']
    attempts = _gateway_attempts(spans)
    breakdown = _span_breakdown(request['duration_ms'], spans, attempts)

    prefill, decode = _phase_metrics(record, 'prefill'), _phase_metrics(
        record, 'decode'
    )
    prefill_ms, input_tokens = (
        prefill.get('prefill_ms') or 0,
        prefill.get('input_tokens') or 0,
    )
    decode_ms, output_tokens = (
        decode.get('decode_ms') or 0,
        decode.get('output_tokens') or 0,
    )
    prefill_rate = (
        1000 * input_tokens / prefill_ms
        if prefill_ms > 0 and input_tokens > 0
        else None
    )
    decode_rate = (
        1000 * (output_tokens - 1) / decode_ms
        if decode_ms > 0 and output_tokens > 1
        else None
    )
    breakdown.update(
        engine=record.get('engine'),
        engine_by_phase=record.get('engine_by_phase'),
        prefill_tokens_per_s=prefill_rate,
        decode_tokens_per_s=decode_rate,
        span_timings_partial=spans_total > len(spans),
    )
    signals = [
        *_trace_signals(request, breakdown, spans_total == len(spans)),
        *_prefill_signals(prefill, prefill_rate),
        *_decode_signals(decode, request['duration_ms']),
    ]
    selected = sorted(
        spans,
        key=lambda span: _span_priority(span, request.get('entry_span_id'), attempts),
    )[:_MAX_KEY_SPANS]
    return {
        'request': request,
        'breakdown': breakdown,
        'signals': signals,
        'key_spans': [_select_fields(span, _SPAN_FIELDS) for span in selected],
        'spans_total': spans_total,
        'spans_truncated': spans_total > len(selected),
        'log_lookup_hints': {
            **{
                key: request.get(key)
                for key in ('instance_id', 'instance_name', 'request_id', 'trace_id')
            },
            'attempted_instance_ids': breakdown['attempted_instance_ids'],
        },
    }


async def _trace_capability_failure(
    read_json: ReadJSON, path: str, model_id: int
) -> Optional[dict]:
    capabilities = await read_json(f'{path}/capabilities')
    enabled = capabilities['tracing_enabled']
    configured = capabilities['trace_query_configured']
    if enabled and configured:
        return None
    return {
        'available': False,
        'model_id': model_id,
        'tracing_enabled': enabled,
        'trace_query_configured': configured,
        'reason': 'trace_query_not_configured' if enabled else 'tracing_disabled',
        'next_action': (
            'Ask a platform administrator to configure trace queries.'
            if enabled
            else 'Ask a platform administrator to enable request tracing.'
        ),
    }


def _trace_query_unavailable(model_id: int) -> dict:
    return {
        'available': False,
        'model_id': model_id,
        'reason': 'trace_query_unavailable',
        'next_action': 'Retry or ask a platform administrator to check trace query health.',
    }


async def _lookup_page(
    read_json: ReadJSON,
    path: str,
    params: dict,
    scope: Optional[ObservationSource] = None,
    *,
    request_id: Optional[str] = None,
    entry_span_id: Optional[str] = None,
) -> dict:
    """Prefer the platform entry, then try native IDs only on an exact lookup."""
    scopes = (scope or 'platform',)
    if not scope and params.get('q') and not params.get('http_status'):
        scopes = ('platform', 'router', 'engine')
    for source in scopes:
        page = await read_json(path, params={**params, 'scope': source})
        if request_id is not None:
            # A hexadecimal request ID can also match an unrelated trace ID.
            matches = [
                item
                for item in page['items']
                if item.get('request_id') == request_id
                and (
                    entry_span_id is None or item.get('entry_span_id') == entry_span_id
                )
            ]
            page = {**page, 'items': matches}
        if page['items']:
            return page
    return page


async def _fetch_trace_detail(read_json: ReadJSON, path: str, reference: dict) -> dict:
    model_id = reference['model_id']
    trace_id = reference['trace_id']
    entry_span_id = reference['entry_span_id']
    request_id = reference['request_id']
    scope = reference.get('scope')
    not_found = {'available': True, 'found': False, **reference}
    if trace_id is None:
        page = await _lookup_page(
            read_json,
            path,
            {'q': request_id, 'window': '7d', 'page_size': 5},
            scope=scope,
            request_id=request_id,
            entry_span_id=entry_span_id,
        )
        matches = page['items']
        if len(matches) != 1:
            if matches:
                not_found['matches'] = [
                    _select_fields(item, _LIST_FIELDS) for item in matches
                ]
            return not_found
        match = matches[0]
        trace_id = _reference_id('trace_id', match['trace_id'], TRACE_ID)
        entry_span_id = entry_span_id or match.get('entry_span_id')
        not_found.update(trace_id=trace_id, entry_span_id=entry_span_id)
        scope = match['observation_source']

    params = {
        'entry_span_id': entry_span_id,
        'request_id': request_id,
        'scope': scope,
    }
    try:
        detail = await read_json(
            f'{path}/{trace_id}',
            params={key: value for key, value in params.items() if value is not None},
        )
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 404:
            return not_found
        raise
    return {
        'available': True,
        'found': True,
        'model_id': model_id,
        **summarize_trace_detail(detail),
    }


async def fetch_request_trace(
    *,
    read_json: ReadJSON,
    model_id: Optional[int] = None,
    trace_id: Optional[str] = None,
    entry_span_id: Optional[str] = None,
    request_id: Optional[str] = None,
    trace_url: Optional[str] = None,
    scope: Optional[ObservationSource] = None,
) -> dict:
    """Read a model's trace detail after checking tracing capability.

    Args:
        read_json: Authorized platform API reader.
        model_id: Deployment identifier.
        trace_id: Trace identifier when known.
        entry_span_id: Entry span identifier for a request within the trace.
        request_id: Inference request identifier or selector.
        trace_url: Optional detail URL, path, or bare trace ID.
        scope: Select the entry's observation_source when inspecting a list row.

    Returns:
        Trace summary, bounded lookup candidates, or an availability result.
    """
    reference = parse_trace_reference(
        trace_url,
        model_id=model_id,
        trace_id=trace_id,
        entry_span_id=entry_span_id,
        request_id=request_id,
        scope=scope,
    )
    model_id = reference['model_id']
    if model_id is None or not (reference['trace_id'] or reference['request_id']):
        raise ValueError('Specify a model_id and a trace_id or request_id.')

    path = f'/v2/models/{model_id}/request-traces'
    try:
        if failure := await _trace_capability_failure(read_json, path, model_id):
            return failure
        return await _fetch_trace_detail(read_json, path, reference)
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code not in _UNAVAILABLE_STATUSES:
            raise
    except httpx.RequestError:
        pass
    return _trace_query_unavailable(model_id)


async def lookup_request_traces(
    *,
    read_json: ReadJSON,
    model_id: int,
    query: Optional[str] = None,
    scope: Optional[ObservationSource] = None,
    http_status: Optional[HttpStatusFilter] = None,
    instance_id: Optional[int] = None,
    window: str = '24h',
    start: Optional[int] = None,
    end: Optional[int] = None,
    limit: int = 10,
) -> dict:
    """Read one bounded page of a model's request traces.

    Args:
        read_json: Authorized platform API reader.
        model_id: Deployment identifier.
        query: Optional exact trace or request identifier.
        scope: Optional entry source. Exact IDs can fall back to native sources.
        http_status: HTTP response class or disconnect flag for platform or Router.
        instance_id: Optional model instance identifier filter.
        window: Relative lookback when no absolute range is specified.
        start: Optional range start as Unix seconds.
        end: Optional range end as Unix seconds.
        limit: Requested page size, capped at ten.

    Returns:
        Compact trace records and whether the API has more results.
    """
    _validate_model_id(model_id)
    path = f'/v2/models/{model_id}/request-traces'
    page_size = min(max(limit, 1), 10)
    filters = {
        'q': query,
        'http_status': http_status,
        'instance_id': instance_id,
        'start': start,
        'end': end,
    }
    params = {
        'window': window,
        'page_size': page_size,
        **{key: value for key, value in filters.items() if value is not None},
    }
    try:
        if failure := await _trace_capability_failure(read_json, path, model_id):
            return failure
        page = await _lookup_page(read_json, path, params, scope)
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code not in _UNAVAILABLE_STATUSES:
            raise
        return _trace_query_unavailable(model_id)
    except httpx.RequestError:
        return _trace_query_unavailable(model_id)
    return {
        'available': True,
        'model_id': model_id,
        'items': [
            _select_fields(item, _LIST_FIELDS) for item in page['items'][:page_size]
        ],
        'has_more': bool(page.get('next_cursor')),
        'note': (
            'This is a bounded single-page lookup. Use get_model_metrics for aggregate '
            'latency trends. To inspect a row, call inspect_request_trace with its '
            'trace_id and entry_span_id, and set scope to its observation_source.'
        ),
    }
