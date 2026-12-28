import json
from unittest.mock import AsyncMock, call

import httpx
import pytest

from gpustack.server.assistant_optimization import (
    fetch_benchmarks,
    fetch_model_metrics,
    fetch_resource_metrics,
    summarize_series_points,
)


@pytest.mark.parametrize('points', [None, [], [[1, None], [2, float('nan')]]])
def test_summarize_empty_series(points):
    assert summarize_series_points(points) == {
        'latest': None,
        'avg': None,
        'p95': None,
        'max': None,
        'min': None,
        'samples': 0,
    }


def test_summarize_series_points():
    assert summarize_series_points(
        [[3, 20], [1, 1], [2, 100], [5, None], [6, float('nan')], [7, float('inf')]]
    ) == {
        'latest': 20.0,
        'avg': 40.333,
        'p95': 92.0,
        'max': 100.0,
        'min': 1.0,
        'samples': 3,
    }


def _monitoring(metric, unit, dimensions):
    return {
        'available': True,
        'metrics': {
            metric: {
                'kind': 'gauge',
                'unit': unit,
                'measurement_scope': 'physical_gpu',
                'status': 'available',
                'series': [
                    {
                        'name': 'sample',
                        'statistic': 'current',
                        'dimensions': dimensions,
                        'points': [[1000, 10], [1001, 30]],
                    }
                ],
            }
        },
    }


def _http_error(status, path):
    request = httpx.Request('GET', f'http://test{path}')
    response = httpx.Response(status, request=request)
    return httpx.HTTPStatusError(
        'Diagnostic containing sensitive data', request=request, response=response
    )


@pytest.mark.asyncio
async def test_worker_metrics_preserve_dimensions_and_discard_points():
    data = _monitoring('gpu_utilization', 'percent', {'device_id': 'node:cuda:0'})
    data['worker_id'] = 7
    data['metrics']['gpu_utilization']['series'].append(
        {
            'name': 'second device',
            'statistic': 'current',
            'dimensions': {'device_id': 'node:cuda:1'},
            'points': [[1000, 42]],
        }
    )
    read_json = AsyncMock(return_value=data)

    result = await fetch_resource_metrics(
        worker_id=7, window='15m', read_json=read_json
    )

    read_json.assert_awaited_once_with(
        '/v2/workers/7/metrics', params={'window': '15m'}
    )
    assert result['target'] == {'worker_id': 7}
    assert result['window'] == '15m'
    assert result['available'] is True
    series = result['metrics']['gpu_utilization']['series']
    assert result['metrics']['gpu_utilization']['unit'] == 'percent'
    assert series[0] == {
        'name': 'sample',
        'statistic': 'current',
        'dimensions': {'device_id': 'node:cuda:0'},
        'latest': 30.0,
        'avg': 20.0,
        'p95': 29.0,
        'max': 30.0,
        'min': 10.0,
        'samples': 2,
    }
    assert series[1]['dimensions'] == {'device_id': 'node:cuda:1'}
    assert series[1]['samples'] == 1
    assert series[1]['p95'] == 42.0
    assert 'points' not in json.dumps(result)


@pytest.mark.asyncio
async def test_gpu_metrics_prefer_gpu_and_preserve_inventory_label():
    device_id = 'node:cuda:0'
    data = _monitoring('gpu_memory_used', 'bytes', {'device_id': device_id})
    data.update(
        worker_id=7,
        selected_device_id='monitoring-device-id',
        devices=[{'id': 'monitoring-device-id', 'name': 'GPU A', 'current': {}}],
    )
    read_json = AsyncMock(return_value=data)

    result = await fetch_resource_metrics(
        worker_id=99, gpu_device_id=device_id, read_json=read_json
    )

    read_json.assert_awaited_once_with(
        '/v2/gpu-devices/node%3Acuda%3A0/metrics', params={'window': '1h'}
    )
    assert result['target'] == {
        'gpu_device_id': device_id,
        'selected_device_id': 'monitoring-device-id',
        'worker_id': 7,
    }
    assert result['devices'] == [{'id': 'monitoring-device-id', 'name': 'GPU A'}]


@pytest.mark.asyncio
async def test_resource_metrics_require_a_target():
    read_json = AsyncMock()
    with pytest.raises(ValueError, match=r'Specify worker_id or gpu_device_id\.'):
        await fetch_resource_metrics(read_json=read_json)
    read_json.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('window', ['2m', '8d', 'invalid'])
async def test_resource_metrics_validate_api_window(window):
    read_json = AsyncMock()
    with pytest.raises(ValueError, match='[Ww]indow'):
        await fetch_resource_metrics(worker_id=7, window=window, read_json=read_json)
    read_json.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('data', 'reason'),
    [
        ({}, 'no_samples'),
        (
            {'available': False, 'reason': 'prometheus_unavailable'},
            'prometheus_unavailable',
        ),
    ],
)
async def test_resource_metrics_report_missing_history(data, reason):
    result = await fetch_resource_metrics(
        worker_id=7, read_json=AsyncMock(return_value=data)
    )
    assert result == {
        'target': {'worker_id': 7},
        'window': '1h',
        'available': False,
        'warnings': [reason],
        'metrics': {},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize('status', [404, 503])
async def test_resource_metrics_distinguish_missing_target_from_unavailable_collector(
    status,
):
    read_json = AsyncMock(side_effect=_http_error(status, '/v2/workers/7/metrics'))
    if status == 404:
        with pytest.raises(httpx.HTTPStatusError):
            await fetch_resource_metrics(worker_id=7, read_json=read_json)
    else:
        result = await fetch_resource_metrics(worker_id=7, read_json=read_json)
        assert result['available'] is False
        assert result['warnings'] == ['monitoring_unavailable']


@pytest.mark.asyncio
@pytest.mark.parametrize('filtered', [False, True])
async def test_model_metrics_summarize_authorized_engine_history(filtered):
    metric = 'time_to_first_token'
    data = _monitoring(metric, 'seconds', {'role': 'prefill'})
    data.update(start=1000, end=1300, history_scope='current_instances')
    data['metrics'][metric]['measurement_scope'] = 'engine'
    data['metrics'][metric]['summaries'] = [{'statistic': 'p95', 'value': 29}]
    read_json = AsyncMock(return_value=data)
    filters = (
        {
            'window': 'ignored_for_absolute_range',
            'role': 'prefill',
            'start': 1000,
            'end': 1300,
            'instance_ids': [11, 22],
        }
        if filtered
        else {}
    )

    result = await fetch_model_metrics(model_id=4, read_json=read_json, **filters)

    params = (
        {**filters, 'instance_ids': '11,22'}
        if filtered
        else {'window': '1h', 'role': 'all'}
    )
    read_json.assert_awaited_once_with('/v2/models/4/metrics', params=params)
    assert result['available'] is True
    assert result['model_id'] == 4
    assert result['role'] == params['role']
    assert result['start'] == 1000
    assert result['end'] == 1300
    assert result['history_scope'] == 'current_instances'
    assert result['metrics'][metric]['series'][0]['avg'] == 20
    assert result['metrics'][metric]['range_summaries'] == [
        {'statistic': 'p95', 'value': 29}
    ]
    assert 'points' not in json.dumps(result)


@pytest.mark.asyncio
async def test_model_metrics_validate_relative_window():
    read_json = AsyncMock()
    with pytest.raises(ValueError, match='Invalid window'):
        await fetch_model_metrics(model_id=4, window='invalid', read_json=read_json)
    read_json.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('status', [502, 503, 504, None])
async def test_model_metrics_degrade_on_collector_failure(status):
    error = (
        _http_error(status, '/v2/models/4/metrics')
        if status
        else httpx.ConnectError('offline')
    )
    result = await fetch_model_metrics(
        model_id=4, read_json=AsyncMock(side_effect=error)
    )

    assert result['available'] is False
    assert result['warnings'] == ['monitoring_unavailable']
    assert result['metrics'] == {}


@pytest.mark.asyncio
@pytest.mark.parametrize('status', [401, 403, 404])
async def test_model_metrics_preserve_access_and_not_found_errors(status):
    error = _http_error(status, '/v2/models/4/metrics')
    with pytest.raises(httpx.HTTPStatusError) as exc:
        await fetch_model_metrics(model_id=4, read_json=AsyncMock(side_effect=error))
    assert exc.value is error


def _benchmark(id, *, role='decode', **overrides):
    return {
        'id': id,
        'name': f'run-{id}',
        'model_id': 4,
        'model_name': 'model',
        'cluster_id': 5,
        'profile': 'Custom',
        'dataset_name': 'Random',
        'request_rate': 10,
        'total_requests': 100,
        'state': 'completed',
        'created_at': '2026-12-07T06:00:00Z',
        'time_to_first_token_mean': 0.12,
        'inter_token_latency_mean': 0.05,
        'itl_per_chunk_p95': 71.25,
        'request_total': 10,
        'request_successful': 10,
        'request_errored': 0,
        'request_incomplete': 0,
        'raw_metrics': {'requests': ['raw request']},
        'snapshot': {
            'instances': {
                f'instance-{id}': {
                    'role': role,
                    'backend': 'vllm',
                    'backend_version': '0.12',
                    'backend_parameters': [
                        '--tensor-parallel-size=2',
                        '--api-key',
                        f'key-for-{id}',
                        f'--label=env-secret-for-{id}',
                    ],
                    'env': {'CUSTOM_VALUE': f'env-secret-for-{id}'},
                    'run_command': 'secret run command',
                },
            },
        },
        **overrides,
    }


@pytest.mark.asyncio
async def test_benchmark_list_filters_model_id_before_pagination():
    read_json = AsyncMock(
        return_value={
            'items': [_benchmark(2), _benchmark(3)],
            'pagination': {'totalPage': 300},
        }
    )
    result = await fetch_benchmarks(model_id=4, limit=2, read_json=read_json)
    read_json.assert_awaited_once_with(
        '/v2/benchmarks', params={'model_id': 4, 'perPage': 2}
    )
    assert [item['id'] for item in result['items']] == [2, 3]
    first = result['items'][0]
    assert first['profile'] == 'Custom'
    assert first['metrics']['time_to_first_token_mean'] == 0.12
    assert first['metrics']['itl_per_chunk_p95'] == 71.25
    assert first['metrics']['success_rate'] == 1.0
    assert first['metrics']['error_rate'] == 0.0
    assert 'snapshot' not in first
    assert 'raw_metrics' not in first


@pytest.mark.asyncio
@pytest.mark.parametrize(('limit', 'per_page'), [(0, 1), (50, 20)])
async def test_benchmark_list_clamps_page_size(limit, per_page):
    read_json = AsyncMock(return_value={'items': []})
    result = await fetch_benchmarks(
        limit=limit,
        read_json=read_json,
    )
    assert result['items'] == []
    assert result['next_action'] == (
        'No benchmark records exist yet. Call plan_benchmark(model_id=...) '
        'to check missing preferences or prepare a validated benchmark plan.'
    )
    read_json.assert_awaited_once_with('/v2/benchmarks', params={'perPage': per_page})


@pytest.mark.asyncio
@pytest.mark.parametrize('unavailable', [None, 'metrics', 'resource-metrics'])
async def test_benchmark_detail_masks_snapshot_and_summarizes_monitoring(unavailable):
    row = _benchmark(
        3,
        state_message='Value env-secret-for-3 Authorization: Basic sample-credential',
        load_type='concurrency',
        stages=[{'rate': 2, 'max_seconds': 30, 'env': {'LEAK': 'do-not-copy'}}],
    )
    path = '/v2/benchmarks/3'
    url_results = {
        path: row,
        f'{path}/metrics': _monitoring(
            'running_requests', 'requests', {'role': 'decode'}
        ),
        f'{path}/resource-metrics': _monitoring(
            'gpu_utilization', 'percent', {'device_id': 'a'}
        ),
    }
    latencies = {
        'kind': 'histogram',
        'unit': 'seconds',
        'measurement_scope': 'request',
        'status': 'available',
        'series': [
            {
                'name': 'p95',
                'statistic': 'p95',
                'dimensions': {},
                'points': [[1000, None]],
                'lower_bounds': [[1000, 4.0]],
            }
        ],
        'summaries': [
            {'statistic': 'p95', 'dimensions': {}, 'value': None, 'lower_bound': 4.0},
            {'statistic': 'p50', 'dimensions': {}, 'value': None, 'upper_bound': 0.01},
        ],
    }
    url_results[f'{path}/metrics']['metrics']['time_to_first_token'] = latencies

    async def read(path):
        if path == f'/v2/benchmarks/3/{unavailable}':
            raise _http_error(404, path)
        return url_results[path]

    read_json = AsyncMock(side_effect=read)
    result = await fetch_benchmarks(
        benchmark_id=3,
        read_json=read_json,
    )

    assert read_json.await_args_list == [call(url) for url in url_results]
    assert result['workload']['load_type'] == 'concurrency'
    assert result['workload']['stages'] == [{'rate': 2, 'max_seconds': 30}]
    assert result['model_snapshot']['captured_instances'] == 1
    assert result['model_snapshot']['backend_version'] == '0.12'
    assert result['model_snapshot']['backend_parameters'] == [
        '--tensor-parallel-size=2',
        '--api-key',
        '••••••',
        '--label=••••••',
    ]
    for endpoint, name, metric in (
        ('metrics', 'engine_metrics', 'running_requests'),
        ('resource-metrics', 'resource_metrics', 'gpu_utilization'),
    ):
        if unavailable == endpoint:
            assert result[name] == {
                'available': False,
                'warnings': ['monitoring_http_404'],
                'metrics': {},
            }
        else:
            assert result[name]['available'] is True
            assert result[name]['metrics'][metric]['series'][0]['avg'] == 20.0
    if unavailable != 'metrics':
        p95 = result['engine_metrics']['metrics']['time_to_first_token']
        assert p95['series'] == []
        assert p95['range_summaries'][0]['lower_bound'] == 4.0
        assert p95['range_summaries'][1]['upper_bound'] == 0.01
    rendered = json.dumps(result, allow_nan=False)
    for forbidden in (
        'points',
        'key-for-3',
        'env-secret-for-3',
        'sample-credential',
        'secret run command',
        'CUSTOM_VALUE',
        'raw request',
        'do-not-copy',
        'Diagnostic',
    ):
        assert forbidden not in rendered


@pytest.mark.asyncio
async def test_benchmark_comparison_deltas_and_redacted_config_diff():
    baseline = _benchmark(
        1, output_tokens_per_second_mean=40, input_tokens_per_second_mean=12
    )
    candidate = _benchmark(
        2,
        role='prefill',
        time_to_first_token_mean=0.09,
        itl_per_chunk_p95=60,
        request_successful=9,
        request_errored=1,
        output_tokens_per_second_mean=50,
    )
    config = candidate['snapshot']['instances']['instance-2']
    config.update(backend='sglang', backend_version='0.13')
    config['backend_parameters'][0] = '--tensor-parallel-size=4'
    candidate['snapshot']['instances']['instance-3'] = {**config, 'role': 'decode'}
    read_json = AsyncMock(side_effect=[candidate, baseline])

    result = await fetch_benchmarks(
        benchmark_id=2,
        compare_with_benchmark_id=1,
        read_json=read_json,
    )

    assert read_json.await_args_list == [
        call('/v2/benchmarks/2'),
        call('/v2/benchmarks/1'),
    ]
    assert result['baseline_id'] == 1
    assert result['candidate_id'] == 2
    deltas = result['metric_deltas']
    assert deltas['time_to_first_token_mean'] == {
        'baseline': 0.12,
        'candidate': 0.09,
        'delta': -0.03,
        'delta_pct': -25.0,
    }
    assert deltas['output_tokens_per_second_mean']['delta_pct'] == 25.0
    assert deltas['request_successful']['delta'] == -1
    assert deltas['itl_per_chunk_p95']['delta'] == -11.25
    assert deltas['error_rate'] == {
        'baseline': 0.0,
        'candidate': 0.1,
        'delta': 0.1,
        'delta_pct': None,
    }
    assert deltas['success_rate']['delta_pct'] == -10.0
    assert 'input_tokens_per_second_mean' not in deltas
    diff = result['config_diff']
    assert diff['backend'] == {'baseline': 'vllm', 'candidate': 'sglang'}
    assert diff['backend_version'] == {'baseline': '0.12', 'candidate': '0.13'}
    assert diff['captured_instances'] == {'baseline': 1, 'candidate': 2}
    assert [role['role'] for role in diff['roles']['candidate']] == [
        'decode',
        'prefill',
    ]
    assert diff['backend_parameters']['candidate'] == [
        '--tensor-parallel-size=4',
        '--api-key',
        '••••••',
        '--label=••••••',
    ]
    rendered = json.dumps(result, allow_nan=False)
    for forbidden in (
        'key-for-',
        'env-secret-for-',
        'CUSTOM_VALUE',
        'secret run command',
    ):
        assert forbidden not in rendered


@pytest.mark.asyncio
async def test_benchmark_comparison_without_historical_config():
    read_json = AsyncMock(side_effect=[_benchmark(2), _benchmark(1, snapshot=None)])
    result = await fetch_benchmarks(
        benchmark_id=2,
        compare_with_benchmark_id=1,
        read_json=read_json,
    )
    assert result['baseline']['model_snapshot'] is None
    assert result['config_diff'] is None
    assert result['metric_deltas']['time_to_first_token_mean']['delta'] == 0.0


@pytest.mark.asyncio
async def test_metrics_timeout_returns_no_evidence():
    read = AsyncMock(side_effect=TimeoutError('private endpoint'))
    for result in (
        await fetch_resource_metrics(worker_id=1, read_json=read),
        await fetch_model_metrics(model_id=1, read_json=read),
    ):
        assert not result['available']
        assert result['warnings'] == ['monitoring_unavailable']

    read = AsyncMock(side_effect=[_benchmark(1), TimeoutError(), TimeoutError()])
    result = await fetch_benchmarks(benchmark_id=1, read_json=read)
    for field in ('engine_metrics', 'resource_metrics'):
        assert not result[field]['available']
        assert result[field]['warnings'] == ['monitoring_unavailable']
