def test_motor_router_exports_received_requests_and_scheduler_metrics():
    from prometheus_client import CollectorRegistry, generate_latest
    from gpustack.worker.runtime_metrics_aggregator import RuntimeMetricsAggregator
    from tests.worker.test_runtime_metrics import _families

    metrics = _families(
        '# TYPE motor:router_received_requests_total counter\n'
        'motor:router_received_requests_total 65\n'
        '# TYPE motor:endpoint_state gauge\n'
        'motor:endpoint_state{instance_id="11",endpoint_id="0",role="prefill",'
        'stat="request_count"} 3\n'
        'motor:endpoint_state{instance_id="11",endpoint_id="0",role="prefill",'
        'stat="fresh_load"} 7.5\n'
        'motor:endpoint_state{instance_id="11",endpoint_id="0",role="prefill",'
        'stat="total_cnt"} 130\n'
        '# TYPE motor:router_upstream_health gauge\n'
        'motor:router_upstream_health{instance_id="11",endpoint_id="0",role="prefill"} 1\n'
        'motor:router_upstream_health{instance_id="12",endpoint_id="0",role="decode"} 0\n',
        None,
    )
    aggregator = RuntimeMetricsAggregator(cache={}, worker_id_getter=lambda: 1)
    labels = {
        'source_kind': 'motor_router',
        'source_name': 'motor-router',
        'workload_name': 'router-deployment',
        'restart_count': '2',
        'model_instance_id': '8',
        'role': 'router',
    }
    unified, raw = {}, {}
    aggregator._process_endpoint_metrics(
        metrics, labels, 'vLLM', None, unified, raw, {}
    )
    assert set(unified) == {
        'gpustack:pd_router_requests',
        'gpustack:motor_router_endpoint_inflight_requests',
        'gpustack:motor_router_endpoint_load_score',
        'gpustack:motor_router_upstream_health',
    }
    assert set(raw) == set(metrics)
    counter = unified['gpustack:pd_router_requests']
    assert counter.type == 'counter'
    assert len(counter.samples) == 1
    assert counter.samples[0].value == 65
    assert counter.samples[0].labels == {**labels, 'exposition_scope': 'router'}

    endpoint_labels = {
        **labels,
        'exposition_scope': 'router',
        'instance_id': '11',
        'endpoint_id': '0',
        'native_role': 'prefill',
    }
    for family, value in (
        ('gpustack:motor_router_endpoint_inflight_requests', 3),
        ('gpustack:motor_router_endpoint_load_score', 7.5),
        ('gpustack:motor_router_upstream_health', 1),
    ):
        assert unified[family].type == 'gauge'
        assert unified[family].samples[0].value == value
        assert unified[family].samples[0].labels == endpoint_labels
    assert unified['gpustack:motor_router_upstream_health'].samples[1].value == 0

    registry = CollectorRegistry()
    registry.register(
        type('Collector', (), {'collect': lambda self: unified.values()})()
    )
    assert b'# TYPE gpustack:pd_router_requests_total counter\n' in generate_latest(
        registry
    )


def test_motor_router_falls_back_to_entry_endpoint_total_cnt():
    from prometheus_client import CollectorRegistry, generate_latest
    from gpustack.worker.runtime_metrics_aggregator import RuntimeMetricsAggregator
    from tests.worker.test_runtime_metrics import _families

    metrics = _families(
        '# TYPE motor:endpoint_state gauge\n'
        'motor:endpoint_state{instance_id="3",endpoint_id="0",role="prefill",'
        'stat="total_cnt"} 7358\n'
        'motor:endpoint_state{instance_id="5",endpoint_id="1",role="prefill",'
        'stat="total_cnt"} 42\n'
        'motor:endpoint_state{instance_id="4",endpoint_id="0",role="decode",'
        'stat="total_cnt"} 7291\n'
        'motor:endpoint_state{instance_id="6",endpoint_id="0",role="encode",'
        'stat="total_cnt"} 100\n'
        'motor:endpoint_state{instance_id="7",endpoint_id="0",role="union",'
        'stat="total_cnt"} 15\n'
        'motor:endpoint_state{instance_id="3",endpoint_id="0",role="prefill",'
        'stat="request_count"} 2\n',
        None,
    )
    aggregator = RuntimeMetricsAggregator(cache={}, worker_id_getter=lambda: 1)
    labels = {
        'source_kind': 'motor_router',
        'source_name': 'motor-router',
        'workload_name': 'router-deployment',
        'restart_count': '0',
        'model_instance_id': '7',
        'role': 'router',
    }
    unified, raw = {}, {}
    aggregator._process_endpoint_metrics(
        metrics, labels, 'vLLM', None, unified, raw, {}
    )
    assert set(unified) == {
        'gpustack:pd_router_requests',
        'gpustack:motor_router_endpoint_inflight_requests',
    }
    counter = unified['gpustack:pd_router_requests']
    assert counter.type == 'counter'
    samples = [
        (
            s.labels['instance_id'],
            s.labels['endpoint_id'],
            s.labels['native_role'],
            s.value,
        )
        for s in counter.samples
    ]
    assert samples == [
        ('3', '0', 'prefill', 7358),
        ('5', '1', 'prefill', 42),
        ('7', '0', 'union', 15),
    ]
    for sample in counter.samples:
        assert sample.name == 'gpustack:pd_router_requests_total'
        assert sample.labels['exposition_scope'] == 'router'
        assert sample.labels['model_instance_id'] == '7'

    registry = CollectorRegistry()
    registry.register(
        type('Collector', (), {'collect': lambda self: unified.values()})()
    )
    assert b'# TYPE gpustack:pd_router_requests_total counter\n' in generate_latest(
        registry
    )


def test_motor_router_native_ingress_counter_wins_regardless_of_family_order():
    from gpustack.worker.runtime_metrics_aggregator import RuntimeMetricsAggregator
    from tests.worker.test_runtime_metrics import _families

    metrics = _families(
        '# TYPE motor:endpoint_state gauge\n'
        'motor:endpoint_state{instance_id="11",endpoint_id="0",role="prefill",'
        'stat="total_cnt"} 130\n'
        '# TYPE motor:router_received_requests_total counter\n'
        'motor:router_received_requests_total 65\n',
        None,
    )
    aggregator = RuntimeMetricsAggregator(cache={}, worker_id_getter=lambda: 1)
    unified, raw = {}, {}
    aggregator._process_endpoint_metrics(
        metrics,
        {'source_kind': 'motor_router', 'role': 'router'},
        'vLLM',
        None,
        unified,
        raw,
        {},
    )
    counter = unified['gpustack:pd_router_requests']
    assert len(counter.samples) == 1
    assert counter.samples[0].value == 65
    assert 'instance_id' not in counter.samples[0].labels


def test_motor_router_leaves_unverified_metric_shapes_in_raw_export():
    from gpustack.worker.runtime_metrics_aggregator import RuntimeMetricsAggregator
    from tests.worker.test_runtime_metrics import _families

    metrics = _families(
        '# TYPE motor:router_received_requests_total gauge\n'
        'motor:router_received_requests_total 65\n'
        '# TYPE motor:endpoint_state gauge\n'
        'motor:endpoint_state{instance_id="11",endpoint_id="0",role="prefill",'
        'stat="active_tokens"} 130\n'
        'motor:endpoint_state{instance_id="11",endpoint_id="0",role="prefill",'
        'stat="total_cnt"} 130.5\n'
        'motor:endpoint_state{instance_id="11",endpoint_id="0",role="prefill",'
        'stat="total_cnt"} -1\n'
        'motor:endpoint_state{instance_id="11",endpoint_id="0",role="decode",'
        'stat="total_cnt"} 130\n'
        'motor:endpoint_state{instance_id="unknown",endpoint_id="0",role="prefill",'
        'stat="total_cnt"} 130\n'
        'motor:endpoint_state{instance_id="unknown",endpoint_id="0",role="prefill",'
        'stat="request_count"} 3\n'
        'motor:endpoint_state{instance_id="11",endpoint_id="0",role="prefill",'
        'stat="fresh_load"} NaN\n'
        '# TYPE motor:router_upstream_health gauge\n'
        'motor:router_upstream_health{instance_id="11",endpoint_id="0",role="prefill"} 2\n',
        None,
    )
    aggregator = RuntimeMetricsAggregator(cache={}, worker_id_getter=lambda: 1)
    unified, raw = {}, {}
    aggregator._process_endpoint_metrics(
        metrics,
        {'source_kind': 'motor_router', 'role': 'router'},
        'vLLM',
        None,
        unified,
        raw,
        {},
    )
    assert not unified
    assert set(raw) == set(metrics)


def test_managed_motor_uses_its_reserved_observability_port(monkeypatch):
    from unittest.mock import Mock
    from gpustack.schemas.models import PortBand
    from tests.worker.test_runtime_metrics import (
        _families,
        _managed_instance,
        _source_aggregator,
    )

    instance = _managed_instance(
        backend='MindIE-Motor',
        role='router',
        port=8100,
        ports=[8100, 8101, 8102],
        named_ports={'prometheus': PortBand(base=8102)},
    )
    aggregator, _ = _source_aggregator(instance, worker_id=1)
    collect = Mock(
        return_value=_families(
            '# TYPE motor:endpoint_state gauge\n'
            'motor:endpoint_state{instance_id="11",endpoint_id="0",role="prefill",'
            'stat="fresh_load"} 1.25\n',
            None,
        )
    )
    monkeypatch.setattr(
        aggregator._metrics_client, 'fetch_metrics_from_endpoint', collect
    )
    aggregator.aggregate()
    collect.assert_called_once_with('10.0.0.1:8102', '/metrics?type=motor')
    sample = aggregator._cache['unified'][
        'gpustack:motor_router_endpoint_load_score'
    ].samples[0]
    assert (
        sample.labels['source_kind'] == sample.labels['source_name'] == 'motor_router'
    )
    assert sample.labels['model_instance_id'] == str(instance.id)
    assert sample.value == 1.25
    assert 'gpustack:pd_router_requests' not in aggregator._cache['unified']
