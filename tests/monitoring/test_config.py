"""Query declarations drive expressions without changing authorized API semantics."""

from copy import deepcopy
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from gpustack.monitoring import config
from gpustack.monitoring.catalog import (
    HARDWARE_KEYS,
    HARDWARE_KINDS,
    RDMA_COUNTER_SUPPORT_KEY,
    RDMA_HARDWARE_KEYS,
    model_metric_definitions,
)
from gpustack.schemas.model_metrics import MetricDimensions
from gpustack.monitoring.queries import (
    MetricQueryScope,
    build_gauge_query,
    build_counter_query,
    build_counter_observations,
    build_ratio_query,
    build_histogram_query,
    build_histogram_components,
)


def _document():
    return deepcopy(config.load_query_config().model_dump(mode='json'))


@pytest.mark.parametrize('view', ['aggregate', 'instances'])
def test_packaged_expressions_match_reviewed_query_fixtures(view):
    fixture = (
        Path(__file__).parents[1] / 'fixtures/monitoring_queries/query_parity.json'
    )
    expected = next(
        row['expressions']
        for row in json.loads(fixture.read_text())
        if row['view'] == view
    )
    scope = MetricQueryScope(1, 9, (12, 13), ('prefill', 'decode'), view)
    actual = {
        'gauge': build_gauge_query('gpustack:num_requests_running', scope),
        'gauge_max': build_gauge_query(
            'gpustack:pd_router_worker_health',
            scope,
            aggregate='max',
            group_by=('role', 'model_instance_id', 'worker'),
        ),
        'counter': build_counter_query('gpustack:generation_tokens_total', scope, 90),
        'counter_summary': build_counter_query(
            'gpustack:generation_tokens_total', scope, 3600, summary=True
        ),
        'counter_observations': build_counter_observations(
            'gpustack:prefix_cache_hits_total', scope, 3600, summary=True
        ),
        'ratio': build_ratio_query(
            'gpustack:prefix_cache_hits_total',
            'gpustack:prefix_cache_queries_total',
            scope,
            90,
        ),
        **{
            f'histogram_{s}': build_histogram_query(
                'gpustack:time_to_first_token_seconds', scope, s, 90
            )
            for s in ('avg', 'p50', 'p95', 'p99')
        },
        **{
            f'histogram_summary_{k}': v
            for k, v in build_histogram_components(
                'gpustack:time_to_first_token_seconds', scope, 3600
            ).items()
        },
    }
    assert actual == expected


def test_metric_profiles_and_chart_sources_are_resolved_from_yaml():
    definitions = {m.key: m for m in model_metric_definitions('sglang')}
    assert definitions['prefix_cache_hit_rate'].kind == 'gauge'
    assert definitions['prefix_cache_hit_rate'].query_profile == 'gauge'
    assert definitions['prefix_cache_hit_rate'].denominator is None
    assert definitions['pd_kv_transfer'].measurement_scope == 'bootstrap_handshake'
    assert definitions['pd_kv_transfer'].section == 'pd'
    assert 'filesystem_usage' not in HARDWARE_KEYS
    assert all(key not in HARDWARE_KEYS for key in RDMA_HARDWARE_KEYS)
    assert len(RDMA_HARDWARE_KEYS) == 14
    assert len(RDMA_COUNTER_SUPPORT_KEY) == 13
    declaration = config.get_query_config()
    assert declaration.charts['model.ttft'].metrics == ('ttft',)
    assert declaration.hardware_metrics['rdma_port_state'].kind == 'gauge'
    assert declaration.hardware_metrics['rdma_port_state'].maximum == 6
    for key in RDMA_COUNTER_SUPPORT_KEY:
        metric = declaration.hardware_metrics[key]
        assert metric.kind == 'counter'
        assert metric.query_profile == 'hardware_counter'
        assert metric.family.endswith('_total')
        assert metric.model_resource is False
        assert HARDWARE_KINDS[key] == 'counter'
    for chart_key in (
        'worker.rdma_link_health',
        'worker.rdma_errors',
        'worker.rdma_congestion',
        'worker.rdma_throughput',
    ):
        assert declaration.charts[chart_key].apis == ('worker_resource',)
    assert declaration.profiles['hardware_counter'].scope == 'hardware'
    assert declaration.profiles['hardware_counter'].kind == 'counter'
    assert declaration.metrics['ttft'].query_profile == 'histogram'
    ingress = declaration.metrics['ingress_ttft']
    assert ingress.query_profile == 'gateway_average'
    assert ingress.family.endswith('llm_first_token_duration')
    assert ingress.denominator.endswith('llm_stream_duration_count')
    assert ingress.scale == 0.001
    assert declaration.profiles[ingress.query_profile].scope == 'gateway'
    assert (
        declaration.profiles['histogram']
        .expressions['p95']
        .startswith('histogram_quantile(0.95,')
    )


def test_scheduler_totals_select_empty_priority_before_guarding_and_aggregation():
    definitions = {m.key: m for m in model_metric_definitions('sglang')}
    scope = MetricQueryScope(1, 9, (12,), ('prefill',), sample_start=1000.25)
    for key in (
        'running_requests',
        'waiting_requests',
        'pd_prefill_bootstrap_queue',
        'pd_prefill_inflight_queue',
        'pd_decode_prealloc_queue',
        'pd_decode_transfer_queue',
    ):
        definition = definitions[key]
        query = build_gauge_query(
            definition.family, scope, profile=definition.query_profile
        )
        sample_selector = scope.selector({'priority': ''})
        assert definition.family + sample_selector in query
        assert f'timestamp({definition.family}{sample_selector}) >= 1000.25' in query
        assert 'gpustack:runtime_metrics_scrape_status' in query
        assert 'gpustack:model_instance_source_info' in query
        assert 'sum by (role)' in query
    regular = {m.key: m for m in model_metric_definitions('vllm')}
    assert regular['running_requests'].query_profile == 'gauge'


@pytest.mark.parametrize(
    'label', ['cluster_id', 'model_instance_id', 'role', 'worker_id']
)
def test_profile_native_labels_cannot_override_authorized_scope(label):
    document = _document()
    document['profiles']['gauge']['sample_labels'] = {label: 'other'}
    with pytest.raises(ValidationError):
        config.MonitoringQueries.model_validate(document)


@pytest.mark.parametrize(
    'profile', ['counter', 'histogram', 'hardware_gauge', 'hardware_counter']
)
def test_native_sample_labels_do_not_change_non_engine_gauge_profiles(profile):
    document = _document()
    document['profiles'][profile]['sample_labels'] = {'priority': ''}
    with pytest.raises(ValidationError):
        config.MonitoringQueries.model_validate(document)


def test_pd_query_kinds_match_independent_worker_normalization_definitions():
    from gpustack.utils.metrics import get_builtin_metrics_config

    worker = get_builtin_metrics_config()['gpustack_metrics']
    declaration = config.get_query_config()
    for key in (
        'pd_kv_transfer',
        'pd_kv_transfer_post',
        'pd_kv_allocation',
        'pd_kv_transfer_bytes',
        'pd_kv_transfer_speed',
        'pd_prefill_bootstrap_queue',
        'pd_prefill_inflight_queue',
        'pd_decode_prealloc_queue',
        'pd_decode_transfer_queue',
        'router_requests',
        'router_request_duration',
    ):
        metric = declaration.metrics[key]
        family = metric.family.removesuffix('_total')
        assert worker[family]['type'].lower() == metric.kind
    assert declaration.metrics['pd_kv_transfer_speed'].unit == 'bytes_per_second'
    assert declaration.metrics['router_requests'].family.endswith('_total')


def test_changing_only_a_declared_expression_changes_the_query_and_keeps_scope(
    monkeypatch,
):
    document = _document()
    document['profiles']['counter']['expressions'][
        'rate'
    ] = 'irate(${family}${selector}[${window_seconds}s])'
    declaration = config.MonitoringQueries.model_validate(document)
    monkeypatch.setattr(config, 'get_query_config', lambda: declaration)
    query = build_counter_query(
        'gpustack:generation_tokens_total',
        MetricQueryScope(1, 9, (12,), ('decode',)),
        90,
    )
    assert 'irate(gpustack:generation_tokens_total{' in query
    assert 'model_instance_id=~"12"' in query
    assert 'gpustack:runtime_metrics_scrape_status' in query
    assert 'gpustack:model_instance_source_info' in query


def test_metric_can_select_a_specialized_profile_without_changing_other_metrics(
    monkeypatch,
):
    document = _document()
    document['profiles']['custom_histogram'] = deepcopy(
        document['profiles']['histogram']
    )
    document['profiles']['custom_histogram']['expressions'][
        'p95'
    ] = 'clamp_min(histogram_quantile(0.95, ${buckets}), 0)'
    document['metrics']['ttft']['query_profile'] = 'custom_histogram'
    declaration = config.MonitoringQueries.model_validate(document)
    monkeypatch.setattr(config, 'get_query_config', lambda: declaration)
    definitions = {m.key: m for m in model_metric_definitions('vllm')}
    scope = MetricQueryScope(1, 9, (12,), ('',))
    ttft = build_histogram_query(
        definitions['ttft'].family,
        scope,
        'p95',
        90,
        profile=definitions['ttft'].query_profile,
    )
    tpot = build_histogram_query(
        definitions['tpot'].family,
        scope,
        'p95',
        90,
        profile=definitions['tpot'].query_profile,
    )
    assert ttft.startswith('(clamp_min(')
    assert tpot.startswith('(histogram_quantile(')


@pytest.mark.parametrize(
    'seconds,step,window',
    [
        (300, 15, 75),
        (3600, 30, 90),
        (21600, 180, 240),
        (86400, 720, 780),
        (604800, 5040, 5100),
    ],
)
def test_declared_default_windows_match_the_api(seconds, step, window):
    policy = config.get_query_config().time_windows.llm
    assert policy.step(seconds) == step
    assert policy.rate_window(step) == window


def test_benchmark_grid_policy_is_bounded_and_separate_from_model_sampling():
    windows = config.get_query_config().time_windows
    assert windows.benchmark.step(3) == windows.benchmark.step(15) == 1
    assert windows.benchmark.step(604800) == 5040
    assert windows.llm.step(15) == windows.hardware.step(15) == 15


@pytest.mark.parametrize(
    'field,value',
    [
        ('min_step_seconds', 0),
        ('target_points', 1001),
        ('target_points', True),
        ('unknown', 1),
    ],
)
def test_invalid_benchmark_grid_policy_is_rejected(field, value):
    document = _document()
    document['time_windows']['benchmark'][field] = value
    with pytest.raises(ValidationError):
        config.MonitoringQueries.model_validate(document)


@pytest.mark.parametrize(
    'section,key,value',
    [
        ('expressions', 'aggregate', '${expression}'),
        ('expressions', 'engine_guard', '${expression} ${selector}'),
        ('expressions', 'divide', '${numerator} / ${unknown}'),
        ('expressions', 'pair', '${left.__class__} ${right}'),
    ],
)
def test_invalid_or_missing_template_variables_are_rejected(section, key, value):
    document = _document()
    document[section][key] = value
    with pytest.raises(ValidationError):
        config.MonitoringQueries.model_validate(document)


@pytest.mark.parametrize(
    'mutation',
    [
        'version',
        'bool_version',
        'missing_profile',
        'kind_mismatch',
        'hardware_missing_kind',
        'hardware_invalid_kind',
        'hardware_profile_mismatch',
        'unknown_chart_metric',
        'chart_api',
        'filesystem_api',
        'scope_removed',
        'bad_backend_field',
        'bool_step',
    ],
)
def test_invalid_declarations_fail_closed(mutation):
    document = _document()
    if mutation == 'version':
        document['schema_version'] = 2
    elif mutation == 'bool_version':
        document['schema_version'] = True
    elif mutation == 'missing_profile':
        document['metrics']['ttft']['query_profile'] = 'missing'
    elif mutation == 'kind_mismatch':
        document['metrics']['ttft']['query_profile'] = 'gauge'
    elif mutation == 'hardware_missing_kind':
        del document['hardware_metrics']['gpu_utilization']['kind']
    elif mutation == 'hardware_invalid_kind':
        document['hardware_metrics']['gpu_utilization']['kind'] = 'histogram'
    elif mutation == 'hardware_profile_mismatch':
        document['hardware_metrics']['gpu_utilization']['query_profile'] = 'counter'
    elif mutation == 'unknown_chart_metric':
        document['charts']['model.ttft']['metrics'] = ['unregistered']
    elif mutation == 'chart_api':
        document['charts']['model.ttft']['apis'] = ['worker_resource']
    elif mutation == 'filesystem_api':
        document['charts']['worker.filesystem']['apis'] = ['gpu_resource']
    elif mutation == 'scope_removed':
        document['profiles']['counter']['expressions'][
            'rate'
        ] = 'rate(${family}[${window_seconds}s])'
    elif mutation == 'bad_backend_field':
        document['metrics']['ttft']['backend_overrides'] = {
            'sglang': {'unexpected': True}
        }
    elif mutation == 'bool_step':
        document['time_windows']['llm']['min_step_seconds'] = True
    with pytest.raises(ValidationError):
        config.MonitoringQueries.model_validate(document)


def test_duplicate_yaml_keys_are_rejected(tmp_path):
    path = tmp_path / 'queries.yaml'
    path.write_text('schema_version: 1\nschema_version: 1\n')
    with pytest.raises(ValueError, match='Duplicate query configuration key'):
        config.load_query_config(path)


def test_default_profile_used_by_source_identity_checks_cannot_disappear():
    document = _document()
    document['profiles']['renamed_hardware'] = document['profiles'].pop(
        'hardware_gauge'
    )
    for metric in document['hardware_metrics'].values():
        metric['query_profile'] = 'renamed_hardware'
    with pytest.raises(ValidationError, match='hardware_gauge'):
        config.MonitoringQueries.model_validate(document)


@pytest.mark.asyncio
async def test_model_collector_consumes_metric_profile_and_time_policy(monkeypatch):
    from tests.monitoring.test_models import (
        _collector,
        _histogram_data,
        _instance,
        _model,
        _prometheus,
    )

    document = _document()
    document['time_windows']['llm']['target_points'] = 60
    document['profiles']['custom_histogram'] = deepcopy(
        document['profiles']['histogram']
    )
    document['profiles']['custom_histogram']['expressions'][
        'p95'
    ] = 'clamp_min(histogram_quantile(0.95, ${buckets}), 0)'
    document['metrics']['ttft']['query_profile'] = 'custom_histogram'
    declaration = config.MonitoringQueries.model_validate(document)
    monkeypatch.setattr(config, 'get_query_config', lambda: declaration)
    module = _collector()
    requests = _prometheus(monkeypatch, module, _histogram_data)
    response = await module.collect_model_metrics(
        _model(), [_instance()], window_seconds=3600, client=object()
    )
    assert (response.step, response.rate_window_seconds) == (60, 120)
    assert response.metrics['ttft'].status == 'available'
    assert any(
        'clamp_min(histogram_quantile(0.95,' in query and '[120s]' in query
        for kind, query in requests
        if kind == 'range'
    )
    assert any(
        'increase(' in query and '[3600s]' in query
        for kind, query in requests
        if kind == 'instant'
    )


@pytest.mark.asyncio
async def test_direct_resource_collector_consumes_hardware_expression_and_window(
    monkeypatch,
):
    from gpustack.monitoring.resources import (
        collect_resource_metrics,
        inventory_devices,
    )
    from tests.monitoring.test_hardware import _worker, _environment

    document = _document()
    document['time_windows']['hardware']['target_points'] = 120
    document['time_windows']['hardware']['freshness_seconds'] = 90
    declaration = config.MonitoringQueries.model_validate(document)
    monkeypatch.setattr(config, 'get_query_config', lambda: declaration)
    worker = _worker()
    _, _, calls = _environment(monkeypatch, [worker])
    response = await collect_resource_metrics(
        worker, inventory_devices(worker), window_seconds=3600, client=object()
    )
    assert response.step == 30
    assert calls and all('<= 90)' in expression for expression in calls)


@pytest.mark.parametrize(
    'mutation',
    [
        'engine_gateway_family',
        'gateway_engine_family',
        'missing_count',
        'engine_profile',
    ],
)
def test_gateway_query_declarations_cannot_alias_engine_histograms(mutation):
    document = _document()
    if mutation == 'engine_gateway_family':
        document['metrics']['ttft']['family'] = document['metrics']['ingress_ttft'][
            'family'
        ]
    elif mutation == 'gateway_engine_family':
        document['metrics']['ingress_ttft']['family'] = document['metrics']['ttft'][
            'family'
        ]
    elif mutation == 'missing_count':
        document['metrics']['ingress_ttft']['denominator'] = None
    else:
        document['metrics']['ingress_ttft']['query_profile'] = 'histogram'
    with pytest.raises(ValidationError):
        config.MonitoringQueries.model_validate(document)


@pytest.mark.parametrize(
    'mutation',
    [
        'missing_total',
        'profile_mismatch',
        'gauge_using_counter_profile',
        'invalid_var',
        'rdma_chart_api',
        'engine_counter_profile',
    ],
)
def test_invalid_hardware_counter_and_rdma_declarations_fail_closed(mutation):
    document = _document()
    if mutation == 'missing_total':
        document['hardware_metrics']['rdma_link_down'][
            'family'
        ] = 'worker_rdma_link_down'
    elif mutation == 'profile_mismatch':
        document['hardware_metrics']['rdma_link_down'][
            'query_profile'
        ] = 'hardware_gauge'
    elif mutation == 'gauge_using_counter_profile':
        document['hardware_metrics']['rdma_port_state'][
            'query_profile'
        ] = 'hardware_counter'
    elif mutation == 'invalid_var':
        document['profiles']['hardware_counter']['expressions'][
            'increase'
        ] = 'increase(${family}${selector}[${window_seconds}s])'
    elif mutation == 'rdma_chart_api':
        document['charts']['worker.rdma_link_health']['apis'] = ['gpu_resource']
    elif mutation == 'engine_counter_profile':
        document['hardware_metrics']['rdma_link_down']['query_profile'] = 'counter'
    with pytest.raises(ValidationError):
        config.MonitoringQueries.model_validate(document)


def test_hardware_counter_default_profile_cannot_disappear():
    document = _document()
    document['profiles']['renamed_counter'] = document['profiles'].pop(
        'hardware_counter'
    )
    for metric in document['hardware_metrics'].values():
        if metric['kind'] == 'counter':
            metric['query_profile'] = 'renamed_counter'
    with pytest.raises(ValidationError, match='hardware_counter'):
        config.MonitoringQueries.model_validate(document)


def test_hardware_counter_profile_renders_rate_increase_and_window_rate():
    declaration = config.get_query_config()
    selector = 'gpustack:worker_rdma_link_down_total{worker_id="7"}'
    inc = declaration.query(
        'hardware_counter',
        'counter',
        'increase',
        scope='hardware',
        selector=selector,
        window_seconds=3600,
    )
    assert inc == f'increase({selector}[3600s])'
    assert (
        declaration.query(
            'hardware_counter',
            'counter',
            'rate',
            scope='hardware',
            selector=selector,
            window_seconds=75,
        )
        == f'rate({selector}[75s])'
    )
    assert (
        declaration.query(
            'hardware_counter',
            'counter',
            'window_rate',
            scope='hardware',
            expression=inc,
            window_seconds=3600,
        )
        == f'({inc}) / 3600'
    )


def test_metric_dimensions_accepts_rdma_labels_omits_none_and_forbids_extras():
    dims = MetricDimensions(
        worker_id=7,
        adapter='mlx5_0',
        port='1',
        link_layer='InfiniBand',
    )
    assert dims.model_dump() == {
        'worker_id': 7,
        'adapter': 'mlx5_0',
        'port': '1',
        'link_layer': 'InfiniBand',
    }
    partial = MetricDimensions(worker_id=7, adapter='mlx5_0')
    assert partial.model_dump() == {'worker_id': 7, 'adapter': 'mlx5_0'}
    with pytest.raises(ValidationError):
        MetricDimensions(worker_id=7, unknown_label='bad')
