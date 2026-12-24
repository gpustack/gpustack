from unittest.mock import AsyncMock, call

import httpx
import pytest

from gpustack.observability.request_traces import RequestTraceDetail, RequestTraceRecord
from gpustack.server.assistant_tracing import (
    fetch_request_trace,
    lookup_request_traces,
    parse_trace_reference,
    summarize_trace_detail,
)

_TRACE = '8bc05f8273a7a8aa92f61b96365b57b5'
_ENTRY = '036464a87abc382e'
_PATH = '/v2/models/4/request-traces'
_URL = f'http://81.85.2.218{_PATH}/{_TRACE}?entry_span_id={_ENTRY}'
_CAPABILITIES = {'tracing_enabled': True, 'trace_query_configured': True}


def _record(**overrides):
    data = {
        'trace_id': _TRACE,
        'entry_span_id': _ENTRY,
        'request_id': 'req-7',
        'started_at_ms': 1500,
        'duration_ms': 4000,
        'observed_by': 'gpustack.higress',
        'path': '/v1/chat/completions',
        'status_code': 200,
        'outcome': 'success',
        'stream': True,
        'instance_id': 9,
        'instance_name': 'model-4-f8s2',
        'has_engine': True,
        'engine': None,
        **overrides,
    }
    return RequestTraceRecord.model_validate(data).model_dump()


def _span(span_id, role, start, duration, **overrides):
    return {
        'id': span_id,
        'parent_id': _ENTRY,
        'name': role,
        'service': role,
        'role': role,
        'start_offset_ms': start,
        'duration_ms': duration,
        'status': 'ok',
        **overrides,
    }


def _detail(spans=None, span_count=None, **overrides):
    if spans is None:
        spans = [_span(_ENTRY, 'gateway', 0, 4000, parent_id=None)]
        if overrides.get('has_engine', True):
            spans.append(_span('engine', 'engine', 100, 3600))
    return RequestTraceDetail(
        request=_record(**overrides),
        spans=spans,
        span_count=len(spans) if span_count is None else span_count,
    ).model_dump()


def _http_error(status, path):
    request = httpx.Request('GET', f'http://local{path}')
    response = httpx.Response(status, request=request)
    return httpx.HTTPStatusError('Route error', request=request, response=response)


@pytest.mark.parametrize(
    'reference',
    [
        _URL,
        f'{_PATH}/{_TRACE}?entry_span_id={_ENTRY}',
        f'models/4/request-traces/{_TRACE}?entry_span_id={_ENTRY}',
    ],
)
def test_parse_trace_reference_from_url_or_path(reference):
    assert parse_trace_reference(reference, trace_id=_TRACE.upper()) == {
        'model_id': 4,
        'trace_id': _TRACE,
        'entry_span_id': _ENTRY,
        'request_id': None,
    }


def test_parse_trace_reference_with_bare_id_and_request_selector():
    assert parse_trace_reference(_TRACE.upper(), model_id=4, request_id='req-7') == {
        'model_id': 4,
        'trace_id': _TRACE,
        'entry_span_id': None,
        'request_id': 'req-7',
    }
    reference = parse_trace_reference(f'{_PATH}/{_TRACE}?request_id=engine%2F7')
    assert reference['request_id'] == 'engine/7'


@pytest.mark.parametrize(
    'reference',
    [
        f'file://host{_PATH}/{_TRACE}',
        f'//host{_PATH}/{_TRACE}',
        f'https://host/other{_PATH}/{_TRACE}',
        f'https://host{_PATH}',
        f'{_PATH}/{_TRACE}/other',
        f'{_PATH}/bad-id',
        f'/v2/models/0/request-traces/{_TRACE}',
        f'{_PATH}/{_TRACE}?entry_span_id=invalid',
        f'{_URL}&scope=invalid',
        f'{_URL}&scope=platform&scope=engine',
        f'{_URL}&scope=platform&next=http://other',
        f'{_PATH}/{_TRACE}?scope=engine',
        f'{_PATH}/{_TRACE}?request_id=1&request_id=2',
        f'{_PATH}/{_TRACE}?request_id=',
        f'{_PATH}/{_TRACE}?request_id=%20',
        f'{_PATH}/{_TRACE}?next=http://other',
    ],
)
def test_reject_invalid_trace_url_or_path(reference):
    with pytest.raises(ValueError):
        parse_trace_reference(reference)


@pytest.mark.parametrize(
    ('field', 'value', 'message'),
    [
        ('request_id', '', 'Invalid request_id'),
        ('request_id', '   ', 'Invalid request_id'),
        ('model_id', 5, 'Conflicting model_id'),
        ('trace_id', '111', 'Conflicting trace_id'),
        ('entry_span_id', '1234567890abcdef', 'Conflicting entry_span_id'),
        ('model_id', True, 'model_id must'),
        ('model_id', -1, 'model_id must'),
        ('trace_id', 'a' * 33, 'Invalid trace_id'),
        ('entry_span_id', '123', 'Invalid entry_span_id'),
    ],
)
def test_reject_invalid_or_conflicting_explicit_reference(field, value, message):
    with pytest.raises(ValueError, match=message):
        parse_trace_reference(_URL, **{field: value})


def test_explicit_trace_scope_requires_an_entry_and_must_match_the_url():
    with pytest.raises(ValueError, match='entry_span_id'):
        parse_trace_reference(trace_id=_TRACE, scope='engine')
    with pytest.raises(ValueError, match='Conflicting scope'):
        parse_trace_reference(f'{_URL}&scope=router', scope='engine')


def test_trace_reference_requires_matching_case_sensitive_request_ids():
    reference = f'{_PATH}/{_TRACE}?request_id=Req%2F7'
    assert parse_trace_reference(reference, request_id='Req/7')['request_id'] == 'Req/7'
    with pytest.raises(ValueError, match='Conflicting request_id'):
        parse_trace_reference(reference, request_id='req/7')


def test_trace_waterfall_unions_overlapping_spans_and_identifies_attempts_and_pd_gap():
    first = _span(
        'first',
        'gateway',
        100,
        300,
        name='router outbound|1||model-4-5.static egress',
        status='error',
    )
    second = _span(
        'second',
        'gateway',
        500,
        3100,
        name='router outbound|2||model-4-9-w3.dns egress',
    )
    result = summarize_trace_detail(
        _detail(
            spans=[
                second,
                _span('decode', 'engine', 1700, 1300, service='sglang.decode'),
                _span(_ENTRY, 'gateway', 0, 4000, parent_id=None),
                _span('proxy', 'proxy', 500, 3200),
                _span('router', 'other', 550, 2700, service='vllm-router'),
                _span('prefill', 'engine', 600, 500, phase='prefill'),
                _span('nested-engine', 'engine', 700, 100, parent_id='prefill'),
                first,
            ],
            engine_by_phase={
                'prefill': {
                    'ttft_ms': 500,
                    'queue_ms': 240,
                    'prefill_ms': 150,
                    'input_tokens': 1000,
                },
                'decode': {'decode_ms': 1200, 'tpot_ms': 120, 'output_tokens': 11},
            },
        )
    )

    breakdown = result['breakdown']
    assert breakdown['total_ms'] == 4000
    assert breakdown['gateway_span_ms'] == 4000
    assert breakdown['proxy_span_ms'] == 3200
    assert breakdown['router_span_ms'] == 2700
    assert breakdown['engine_span_ms'] == 1800
    assert breakdown['platform_overhead_ms'] == 2200
    assert breakdown['pd_handoff_gap_ms'] == 600
    assert breakdown['gateway_attempts'] == 2
    assert breakdown['retry_count'] == 1
    assert breakdown['attempted_instance_ids'] == [5, 9]
    assert breakdown['attempts'] == [
        {'instance_id': 5, 'duration_ms': 300, 'status': 'error'},
        {'instance_id': 9, 'duration_ms': 3100, 'status': 'ok'},
    ]
    assert breakdown['engine_by_phase']['prefill']['queue_ms'] == 240
    assert breakdown['prefill_tokens_per_s'] == pytest.approx(6666.667)
    assert breakdown['decode_tokens_per_s'] == pytest.approx(8.333333)
    assert set(result['signals']) == {
        'gateway_retry',
        'pd_handoff_slow',
        'platform_overhead',
        'queue_dominated',
        'decode_high_tpot',
    }
    assert result['log_lookup_hints'] == {
        'instance_id': 9,
        'instance_name': 'model-4-f8s2',
        'request_id': 'req-7',
        'trace_id': _TRACE,
        'attempted_instance_ids': [5, 9],
    }
    assert result['key_spans'][0]['id'] == _ENTRY


@pytest.mark.parametrize(
    ('engine', 'signals'),
    [
        (
            {'ttft_ms': 700, 'prefill_ms': 400, 'input_tokens': 4096},
            ['prefill_long_input'],
        ),
        ({'ttft_ms': 700, 'prefill_ms': 400, 'input_tokens': 100}, ['prefill_slow']),
        ({'prefill_ms': 5000, 'input_tokens': 4096}, ['prefill_slow']),
        (
            {'decode_ms': 2300, 'output_tokens': 512, 'tpot_ms': 4.5},
            ['decode_long_output'],
        ),
        (
            {'decode_ms': 3000, 'output_tokens': 512, 'tpot_ms': 100},
            ['decode_high_tpot'],
        ),
        ({'queue_ms': 1000}, ['queue_dominated']),
        ({'queue_ms': 0, 'ttft_ms': 0, 'decode_ms': 2300, 'output_tokens': 1}, []),
    ],
)
def test_trace_signals_use_observed_engine_metrics(engine, signals):
    result = summarize_trace_detail(_detail(engine=engine))
    assert result['signals'] == signals
    assert result['breakdown']['engine'] == _record(engine=engine)['engine']


@pytest.mark.parametrize(
    ('outcome', 'status_code', 'signals'),
    [
        ('error', None, ['error_response']),
        ('unknown', 503, ['error_response']),
        ('cancelled', None, ['client_cancelled']),
        ('cancelled', 499, ['error_response', 'client_cancelled']),
    ],
)
def test_trace_outcome_and_request_metrics_without_engine(
    outcome, status_code, signals
):
    request_metrics = {'ttft_ms': 230, 'input_tokens': 50, 'output_tokens': 450}
    result = summarize_trace_detail(
        _detail(
            outcome=outcome,
            status_code=status_code,
            has_engine=False,
            request_metrics=request_metrics,
        )
    )

    assert result['signals'] == [*signals, 'no_engine_spans']
    assert result['request']['request_metrics'] == request_metrics
    assert result['breakdown']['engine'] is None
    assert result['breakdown']['platform_overhead_ms'] is None


def test_key_spans_keep_diagnostic_spans_ahead_of_early_miscellaneous_spans():
    result = summarize_trace_detail(
        _detail(
            spans=[
                *[_span(f'other-{index}', 'other', index, 1) for index in range(32)],
                _span(_ENTRY, 'gateway', 40, 4000),
                _span('proxy', 'proxy', 60, 100),
                _span('failure', 'other', 100, 5, status='error'),
                _span('engine', 'engine', 101, 3600),
            ],
            span_count=42,
        )
    )

    assert result['spans_total'] == 42
    assert result['spans_truncated'] is True
    assert result['breakdown']['span_timings_partial'] is True
    assert len(result['key_spans']) == 25
    assert [span['id'] for span in result['key_spans'][:4]] == [
        _ENTRY,
        'failure',
        'engine',
        'proxy',
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize('scope', [None, 'platform', 'router', 'engine'])
@pytest.mark.parametrize('request_id', [None, 'req-7'])
async def test_fetch_trace_url_uses_only_local_capabilities_and_detail_paths(
    scope, request_id
):
    read_json = AsyncMock(side_effect=[_CAPABILITIES, _detail()])

    url = f'{_URL}&scope={scope}' if scope else _URL
    if request_id:
        url = f'{url}&request_id={request_id}'
    result = await fetch_request_trace(read_json=read_json, trace_url=url)

    assert result['available'] is True
    assert result['found'] is True
    assert result['model_id'] == 4
    assert result['request']['trace_id'] == _TRACE
    assert read_json.await_args_list == [
        call(f'{_PATH}/capabilities'),
        call(
            f'{_PATH}/{_TRACE}',
            params={
                'entry_span_id': _ENTRY,
                **({'scope': scope} if scope else {}),
                **({'request_id': request_id} if request_id else {}),
            },
        ),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('candidate_ids', 'found', 'matches'),
    [
        ([], False, []),
        (['req-7'], True, []),
        (['req-7', 'req-9'], True, []),
        (['req-7', 'req-7', 'req-9'], False, [_TRACE, '2']),
        (['req-8', 'req-9'], False, []),
    ],
)
async def test_fetch_trace_resolves_exact_request_id_without_guessing(
    candidate_ids, found, matches
):
    records = [
        _record(trace_id=_TRACE if index == 1 else str(index), request_id=candidate)
        for index, candidate in enumerate(candidate_ids, 1)
    ]
    read_json = AsyncMock(
        side_effect=[
            _CAPABILITIES,
            {'items': records},
            *([_detail()] if found else [{'items': []}, {'items': []}]),
        ]
    )

    result = await fetch_request_trace(
        read_json=read_json, model_id=4, request_id='req-7'
    )

    calls = [
        call(f'{_PATH}/capabilities'),
        call(
            _PATH,
            params={'q': 'req-7', 'window': '7d', 'page_size': 5, 'scope': 'platform'},
        ),
    ]
    if found:
        calls.append(
            call(
                f'{_PATH}/{_TRACE}',
                params={
                    'entry_span_id': _ENTRY,
                    'request_id': 'req-7',
                    'scope': 'platform',
                },
            )
        )
    elif not matches:
        calls.extend(
            call(
                _PATH,
                params={'q': 'req-7', 'window': '7d', 'page_size': 5, 'scope': source},
            )
            for source in ['router', 'engine']
        )
    assert read_json.await_args_list == calls
    assert result['available'] is True
    assert result['found'] is found
    assert [record['trace_id'] for record in result.get('matches', [])] == matches


@pytest.mark.asyncio
@pytest.mark.parametrize('source', ['router', 'engine'])
@pytest.mark.parametrize('explicit', [True, False])
async def test_fetch_trace_resolves_native_request_id_via_entry_span(source, explicit):
    row = _record(request_id='native-request-7', observation_source=source)
    scopes = ['platform', 'router']
    if source == 'engine':
        scopes.append('engine')
    if explicit:
        scopes = [source]
    read_json = AsyncMock(
        side_effect=[
            _CAPABILITIES,
            *[{'items': []} for _ in scopes[:-1]],
            {'items': [row]},
            _detail(request_id='native-request-7', observation_source=source),
        ]
    )
    result = await fetch_request_trace(
        read_json=read_json,
        model_id=4,
        request_id='native-request-7',
        scope=source if explicit else None,
    )
    assert result['found'] is True
    assert read_json.await_args_list == [
        call(f'{_PATH}/capabilities'),
        *[
            call(
                _PATH,
                params={
                    'q': 'native-request-7',
                    'window': '7d',
                    'page_size': 5,
                    'scope': scope,
                },
            )
            for scope in scopes
        ],
        call(
            f'{_PATH}/{_TRACE}',
            params={
                'entry_span_id': _ENTRY,
                'scope': source,
                'request_id': 'native-request-7',
            },
        ),
    ]


@pytest.mark.asyncio
async def test_lookup_exact_id_falls_back_only_without_an_explicit_scope():
    row = _record(request_id='native', observation_source='engine')
    read_json = AsyncMock(
        side_effect=[
            _CAPABILITIES,
            {'items': []},
            {'items': []},
            {'items': [row]},
            _CAPABILITIES,
            {'items': []},
        ]
    )
    result = await lookup_request_traces(
        read_json=read_json, model_id=4, query='native'
    )
    assert result['items'][0]['observation_source'] == 'engine'
    missing = await lookup_request_traces(
        read_json=read_json, model_id=4, query='native', scope='router'
    )
    assert missing['items'] == []
    assert [
        c.kwargs['params']['scope']
        for c in read_json.await_args_list
        if 'params' in c.kwargs
    ] == ['platform', 'router', 'engine', 'router']


@pytest.mark.asyncio
@pytest.mark.parametrize('status', [404, 502, 503, 504])
async def test_fetch_trace_distinguishes_missing_detail_from_unavailable_queries(
    status,
):
    read_json = AsyncMock(
        side_effect=[_CAPABILITIES, _http_error(status, f'{_PATH}/{_TRACE}')]
    )
    result = await fetch_request_trace(read_json=read_json, trace_url=_URL)

    if status == 404:
        assert result['available'] is True
        assert result['found'] is False
        assert result['trace_id'] == _TRACE
    else:
        assert result['available'] is False
        assert result['reason'] == 'trace_query_unavailable'


@pytest.mark.asyncio
@pytest.mark.parametrize('status', [401, 403, 404])
async def test_fetch_trace_propagates_model_capability_access_errors(status):
    error = _http_error(status, f'{_PATH}/capabilities')
    read_json = AsyncMock(side_effect=error)
    with pytest.raises(httpx.HTTPStatusError) as exc:
        await fetch_request_trace(read_json=read_json, trace_url=_URL)
    assert exc.value is error
    read_json.assert_awaited_once_with(f'{_PATH}/capabilities')


@pytest.mark.asyncio
async def test_fetch_trace_propagates_detail_forbidden():
    error = _http_error(403, f'{_PATH}/{_TRACE}')
    read_json = AsyncMock(side_effect=[_CAPABILITIES, error])
    with pytest.raises(httpx.HTTPStatusError) as exc:
        await fetch_request_trace(read_json=read_json, trace_url=_URL)
    assert exc.value is error


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('enabled', 'reason'),
    [(False, 'tracing_disabled'), (True, 'trace_query_not_configured')],
)
@pytest.mark.parametrize('lookup', [False, True])
async def test_request_trace_tools_skip_queries_when_capabilities_unavailable(
    enabled, reason, lookup
):
    caps = {'tracing_enabled': enabled, 'trace_query_configured': False}
    read_json = AsyncMock(return_value=caps)

    if lookup:
        result = await lookup_request_traces(read_json=read_json, model_id=4)
    else:
        result = await fetch_request_trace(read_json=read_json, trace_url=_URL)

    assert result == {
        'available': False,
        'model_id': 4,
        **caps,
        'reason': reason,
        'next_action': result['next_action'],
    }
    assert result['next_action']
    read_json.assert_awaited_once_with(f'{_PATH}/capabilities')


@pytest.mark.asyncio
@pytest.mark.parametrize(('requested', 'page_size'), [(0, 1), (50, 10)])
async def test_lookup_traces_reads_one_compact_page_with_bounded_size(
    requested, page_size
):
    records = [_record(status_code=503)] * page_size
    read_json = AsyncMock(
        side_effect=[_CAPABILITIES, {'items': records, 'next_cursor': 'more'}]
    )

    result = await lookup_request_traces(
        read_json=read_json,
        model_id=4,
        query='req-7',
        http_status='5xx',
        instance_id=9,
        start=100,
        end=200,
        limit=requested,
    )

    assert read_json.await_args_list == [
        call(f'{_PATH}/capabilities'),
        call(
            _PATH,
            params={
                'window': '24h',
                'q': 'req-7',
                'scope': 'platform',
                'http_status': '5xx',
                'instance_id': 9,
                'start': 100,
                'end': 200,
                'page_size': page_size,
            },
        ),
    ]
    assert result['has_more'] is True
    assert len(result['items']) == page_size
    assert result['items'][0] == {
        key: records[0][key]
        for key in (
            'trace_id',
            'entry_span_id',
            'request_id',
            'started_at_ms',
            'duration_ms',
            'status_code',
            'observation_source',
            'engine_phase',
            'response_flags',
            'instance_id',
            'instance_name',
            'request_metrics',
        )
    }
    assert 'get_model_metrics' in result['note']
    assert 'inspect_request_trace' in result['note']


@pytest.mark.asyncio
async def test_shared_native_request_id_returns_candidates_until_entry_is_selected():
    entries = [
        _record(
            request_id='native',
            observation_source='engine',
            entry_span_id=f'{i:016x}',
            engine_phase=phase,
        )
        for i, phase in enumerate(('prefill', 'decode'), 1)
    ]
    pages = [_CAPABILITIES, {'items': []}, {'items': []}, {'items': entries}]
    read_json = AsyncMock(side_effect=pages)
    result = await fetch_request_trace(
        read_json=read_json, model_id=4, request_id='native'
    )
    assert not result['found']
    assert [item['engine_phase'] for item in result['matches']] == ['prefill', 'decode']
    assert read_json.await_count == 4

    selected = entries[1]['entry_span_id']
    read_json = AsyncMock(
        side_effect=[
            *pages,
            _detail(
                request_id='native', observation_source='engine', entry_span_id=selected
            ),
        ]
    )
    result = await fetch_request_trace(
        read_json=read_json, model_id=4, request_id='native', entry_span_id=selected
    )
    assert result['found']
    assert read_json.await_args == call(
        f'{_PATH}/{_TRACE}',
        params={'scope': 'engine', 'entry_span_id': selected, 'request_id': 'native'},
    )
