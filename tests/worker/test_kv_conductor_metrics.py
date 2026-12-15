import http.client
import json
from types import SimpleNamespace

import pytest

from gpustack.worker.kv_conductor_metrics import (
    kv_conductor_health_metrics,
    parse_kv_conductor_workers,
)
from gpustack.worker.runtime_metrics_client import Client, MetricsScrapeResult
from tests.worker.test_runtime_metrics import _managed_instance, _source_aggregator


@pytest.mark.parametrize(
    ('registry_status', 'scrape_status'),
    [(200, 'success'), (503, 'error'), ('timeout', 'error'), (None, 'parse_error')],
)
def test_worker_probes_conductor_instead_of_polling_the_engine(
    monkeypatch, registry_status, scrape_status
):
    instance = _managed_instance(
        role='kv-conductor',
        worker_ip='10.0.0.1',
        port=8050,
        group_id='group',
        pid=1,
        spec_digest='digest',
    )
    aggregator, client = _source_aggregator(instance, worker_id=1)
    model = client.models.list.return_value.items[0]

    def index(model_name, tenant, blocks):
        return {'model_name': model_name, 'tenant_id': tenant, 'total_blocks': blocks}

    payload = json.dumps(
        {
            'workers': [],
            'indexer': [
                index(model.name, 'default', 0),
                index('other', 'default', 42),
                index(model.name, 'other', 99),
            ],
        }
    ).encode()
    calls = []

    class Connection:
        def __init__(self, host, port, *, timeout):
            assert host == '10.0.0.1' and port == 8050 and timeout > 0

        def request(self, method, path):
            assert method == 'GET'
            calls.append(path)
            self.path = path

        def getresponse(self):
            if self.path == '/workers' and registry_status == 'timeout':
                raise TimeoutError
            status, body = (
                (200, b'OK')
                if self.path == '/health'
                else (
                    (200, b'{')
                    if registry_status is None
                    else (registry_status, payload)
                )
            )
            return SimpleNamespace(status=status, read=lambda limit: body[:limit])

        def close(self):
            pass

    monkeypatch.setattr(http.client, 'HTTPConnection', Connection)
    aggregator.aggregate()
    assert sorted(calls) == ['/health', '/workers']
    metrics = aggregator._cache['unified']
    health = metrics['gpustack:kv_conductor_health'].samples[0]
    assert health.value == 1
    assert (
        health.labels['source_kind'] == health.labels['source_name'] == 'kv_conductor'
    )
    assert health.labels['worker_id'] == '1'
    status = metrics['gpustack:runtime_metrics_scrape_status'].samples[0]
    assert status.labels['status'] == scrape_status
    if registry_status == 200:
        sample = metrics['gpustack:kv_conductor_index_blocks'].samples[0]
        assert sample.value == 0
        assert sample.labels['model_instance_id'] == str(instance.id)
    else:
        assert 'gpustack:kv_conductor_index_blocks' not in metrics


def test_missing_conductor_registry_probe_keeps_health_only():
    endpoint = '10.0.0.1:8050'
    results = {
        (endpoint, '/health'): MetricsScrapeResult(
            kv_conductor_health_metrics(True), status='success'
        )
    }
    merged = Client._merge_kv_conductor_probes(endpoint, results)

    assert set(merged) == {'gpustack:kv_conductor_health'}
    assert merged.status == 'error'


def test_rejects_malformed_conductor_publisher_identity():
    worker = {
        'instance_id': 'vllm-prefill-2',
        'model_name': 'model',
        'tenant_id': 'default',
        'endpoints': {
            '0': {'dp_rank': 0, 'medium_endpoints': {'npu': 'tcp://redacted:8080'}}
        },
    }
    with pytest.raises(ValueError, match='Invalid KV Conductor event endpoint'):
        parse_kv_conductor_workers(
            json.dumps({'workers': [worker], 'indexer': []}).encode(), 'model'
        )


def test_conductor_health_transport_failure_emits_unhealthy_and_supports_ipv6(
    monkeypatch,
):
    seen = []

    class FailingConnection:
        def __init__(self, host, port, *, timeout):
            seen.append((host, port))

        def request(self, method, path):
            raise OSError('connection refused')

        def close(self):
            pass

    monkeypatch.setattr(http.client, 'HTTPConnection', FailingConnection)
    client = Client()
    result = client._fetch_kv_conductor_probe('[fd00::1]:8050', '/health', 'model')

    assert seen == [('fd00::1', 8050)]
    assert result.status == 'error'
    assert result['gpustack:kv_conductor_health'].samples[0].value == 0.0


def test_malformed_rows_and_worker_entries_are_skipped_without_dropping_valid_metrics(
    caplog,
):
    payload = {
        'indexer': [
            'not-a-dict',
            {'model_name': 'other-model'},
            {'model_name': 'other-model', 'tenant_id': 'default', 'total_blocks': 'x'},
            {'model_name': 'model', 'tenant_id': 'default', 'total_blocks': 17},
        ],
        'workers': [
            'bad-row',
            {'tenant_id': 'default'},
            {
                'instance_id': 123,
                'model_name': 'model',
                'tenant_id': 'default',
                'endpoints': {},
            },
            {
                'instance_id': 'vllm-prefill-1',
                'model_name': 'model',
                'tenant_id': 'default',
                'endpoints': 'not-a-dict',
            },
            {
                'instance_id': 'vllm-prefill-2',
                'model_name': 'model',
                'tenant_id': 'default',
                'endpoints': {
                    'bad': 'not-a-dict',
                    '1': {
                        'dp_rank': 99,
                        'medium_endpoints': {'npu': 'tcp://10.0.0.2:1'},
                    },
                    '0': {
                        'dp_rank': 0,
                        'medium_endpoints': {'npu': 'tcp://10.0.0.2:5557'},
                    },
                },
            },
            {
                'instance_id': 'vllm-prefill-3',
                'model_name': 'model',
                'tenant_id': 'default',
                'endpoints': {
                    '0': {
                        'dp_rank': 0,
                        'medium_endpoints': {'npu': 'tcp://10.0.0.3:5557'},
                    }
                },
            },
        ],
    }

    with caplog.at_level('WARNING', logger='gpustack.worker.kv_conductor_metrics'):
        metrics = parse_kv_conductor_workers(json.dumps(payload).encode(), 'model')

    assert metrics['gpustack:kv_conductor_index_blocks'].samples[0].value == 17
    registered = {
        (
            sample.labels['native_publisher_id'],
            sample.labels['dp_rank'],
            sample.labels['event_endpoint'],
        )
        for sample in metrics['gpustack:kv_conductor_publisher_registered'].samples
    }
    assert registered == {
        ('vllm-prefill-2', '0', 'tcp://10.0.0.2:5557'),
        ('vllm-prefill-3', '0', 'tcp://10.0.0.3:5557'),
    }
    assert caplog.records

    # Top-level structural corruption still raises ValueError.
    with pytest.raises(ValueError, match='Invalid KV Conductor registry rows'):
        parse_kv_conductor_workers(
            json.dumps({'workers': 'not-a-list', 'indexer': []}).encode(), 'model'
        )
