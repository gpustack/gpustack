from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest


def _member(id, role, **kwargs):
    return SimpleNamespace(
        id=id,
        name=f'{role}-{id}',
        role=role,
        worker_id=2,
        group_id='active',
        restart_count=0,
        pd_revision_id=3,
        draining_since=None,
        **kwargs,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('age', 'publisher_query_fails'),
    [(2, False), (-0.001, False), (-60, False), (60, False), (2, True), (None, False)],
)
async def test_conductor_snapshot_preserves_zero_and_checks_the_registered_generation(
    monkeypatch, age, publisher_query_fails
):
    from gpustack.monitoring import motor

    now = 2000
    model = SimpleNamespace(id=24, cluster_id=1)
    instances = [
        _member(14, 'router'),
        _member(15, 'kv-conductor'),
        _member(16, 'prefill', named_ports={'kv_events': SimpleNamespace(base=29609)}),
        _member(17, 'prefill', named_ports={'kv_events': SimpleNamespace(base=29610)}),
    ]
    source = {'source_kind': 'kv_conductor', 'model_instance_id': '15'}

    def row(value, **labels):
        return {'metric': {**source, **labels}, 'value': [now, str(value)]}

    async def read(_client, _url, query, _now):
        assert 'status="success"' not in query
        assert 'gpustack:model_instance_source_info{' in query
        assert 'timestamp(gpustack:runtime_metrics_scrape_status{' in query
        if 'gpustack:kv_conductor_health{' in query:
            return [row(1)]
        if age is None:
            return []
        if 'gpustack:kv_conductor_sampled_at_seconds{' in query:
            return [row(now - age)]
        if 'gpustack:kv_conductor_index_blocks{' in query:
            return [row(0)]
        assert 'gpustack:kv_conductor_publisher_registered{' in query
        if publisher_query_fails:
            raise ValueError('Prometheus could not evaluate the registration query')
        return [
            row(
                1,
                dp_rank='0',
                event_endpoint='tcp://10.0.0.2:29609',
                native_publisher_id='vllm-prefill-4',
            ),
            row(
                1,
                dp_rank='0',
                event_endpoint='tcp://10.0.0.2:29610',
                native_publisher_id='vllm-prefill-1',
            ),
            row(
                1,
                dp_rank='0',
                event_endpoint='tcp://10.0.0.2:29610',
                native_publisher_id='vllm-prefill-5',
                model_instance_id='999',
            ),
        ]

    monkeypatch.setattr(motor, 'prometheus_url', lambda: 'http://metrics.invalid')
    monkeypatch.setattr(motor, 'query_instant', AsyncMock(side_effect=read))
    result = await motor.collect_kv_conductor_status(
        model,
        instances,
        {2: '10.0.0.2'},
        {(14, '4', '0', 'prefill'): 16, (14, '5', '0', 'prefill'): 17},
        client=object(),
        now=now,
    )
    assert result.model_id == 24
    assert len(result.instances) == 1
    item = result.instances[0]
    assert item.health == 'healthy'
    if age is None or age < -5:
        assert item.status == 'unavailable'
        assert item.index_blocks is item.registered_dp is None
        assert all(row.registration == 'unknown' for row in item.publishers)
    elif age < 45:
        assert item.status == 'available'
        assert item.index_blocks == 0
        if publisher_query_fails:
            assert item.registered_prefills is item.registered_dp is None
            assert all(row.registration == 'unknown' for row in item.publishers)
        else:
            assert item.registered_prefills == item.registered_dp == 1
            assert [row.registration for row in item.publishers] == [
                'registered',
                'unregistered',
            ]
    else:
        assert item.status == 'stale'
        assert item.index_blocks is None
        assert item.registered_dp is None
        assert all(row.registration == 'unknown' for row in item.publishers)


@pytest.mark.asyncio
async def test_motor_endpoint_timeseries_require_current_authorized_members(
    monkeypatch,
):
    from gpustack.monitoring import models
    from gpustack.schemas.model_metrics import ModelMetric
    from gpustack.monitoring.queries import MetricQueryScope

    router = _member(14, 'router')
    prefill = _member(16, 'prefill')
    collection = models._Collection(
        SimpleNamespace(id=24),
        [router],
        None,
        None,
        100,
        400,
        15,
        75,
        'aggregate',
        (),
        upstream_instances=[router, prefill],
        motor_upstream_ids={(14, '4', '0', 'prefill'): 16},
    )
    labels = {
        'role': 'router',
        'source_kind': 'motor_router',
        'model_instance_id': '14',
        'instance_id': '4',
        'endpoint_id': '0',
        'native_role': 'prefill',
    }

    async def read(query, *, ranged=False):
        assert 'restart_count="0"' in query
        assert 'worker_id="2"' in query
        if ranged:
            return [{'metric': labels, 'values': [[200, '3']]}]
        return [
            {'metric': labels, 'value': [400, '1']},
            {'metric': {**labels, 'instance_id': '5'}, 'value': [400, '7']},
        ]

    monkeypatch.setattr(collection, 'read', read)
    metric = ModelMetric(
        kind='gauge', unit='requests', measurement_scope='router_endpoint_state'
    )
    matches, unresolved = await collection.motor_members(
        'gpustack:motor_router_endpoint_inflight_requests',
        metric,
        MetricQueryScope(1, 24, (14,), ('router',)),
    )
    assert unresolved and len(matches) == 1
    assert metric.summaries[0].dimensions.upstream_instance_id == 16
    assert metric.series[0].points == [(200, 3)]
    assert metric.series[0].dimensions.upstream_instance_id == 16


def test_sglang_encoder_observations_and_vllm_coverage_are_disjoint():
    from gpustack.monitoring import models
    from gpustack.monitoring.catalog import model_metric_definitions

    model = SimpleNamespace(
        disaggregation=object(), roles=[SimpleNamespace(name='encoder')]
    )
    sglang = {item.key: item for item in model_metric_definitions('sglang')}
    vllm = {item.key: item for item in model_metric_definitions('vllm')}
    assert models._roles(sglang['encoder_forward'], model, 'sglang', 'all')[0] == (
        'encoder',
    )
    assert (
        models._roles(sglang['encoder_forward'], model, 'sglang', 'prefill')[1]
        == 'not_applicable'
    )
    assert (
        models._roles(vllm['encoder_forward'], model, 'vllm', 'all')[1] == 'unsupported'
    )
    assert vllm['encoder_queue_wait'].family == 'gpustack:request_queue_time_seconds'


def test_motor_marks_router_request_duration_unsupported():
    from gpustack.monitoring import models
    from gpustack.monitoring.catalog import model_metric_definitions

    model = SimpleNamespace(
        disaggregation=object(),
        roles=[
            SimpleNamespace(name='prefill'),
            SimpleNamespace(name='decode'),
            SimpleNamespace(name='router'),
        ],
    )
    vllm = {item.key: item for item in model_metric_definitions('vllm')}
    assert models._roles(
        vllm['router_request_duration'], model, 'vllm', 'all', motor_present=True
    ) == ((), 'unsupported', 'metric_not_provided')
    assert models._roles(
        vllm['router_request_duration'], model, 'vllm', 'all', motor_present=False
    ) == (('router',), None, None)


@pytest.mark.asyncio
@pytest.mark.parametrize('hybrid_fallback', [True, False])
async def test_motor_endpoint_ids_wait_for_readback_of_current_membership(
    monkeypatch, hybrid_fallback
):
    from gpustack.monitoring import motor
    from gpustack.server.pd.motor_config import HYBRID_FALLBACK_FEATURE

    router = _member(14, 'router', model_id=24)
    engine = _member(
        16,
        'decode' if hybrid_fallback else 'prefill',
        model_id=24,
        state='running',
        last_restart_time=None,
        distributed_servers=None,
        gpu_indexes=[0],
        port=40000,
    )
    worker_ips = {2: '10.0.0.2'}
    running_model = SimpleNamespace(
        name='motor-model',
        roles=[],
        backend_parameters=[],
        disaggregation=SimpleNamespace(
            features=[HYBRID_FALLBACK_FEATURE] if hybrid_fallback else []
        ),
    )
    sources = motor.desired_sources(
        running_model,
        router,
        [engine],
        worker_ips,
        affinity=False,
        hybrid_fallback=hybrid_fallback,
    )
    (member_key,) = sources
    state = SimpleNamespace(
        confirmed_fingerprint='confirmed-previous-generation',
        identities={member_key: 4},
    )
    monkeypatch.setattr(motor, 'get_motor_state', lambda _router: state)
    monkeypatch.setattr(
        motor, 'load_pd_execution_model', AsyncMock(return_value=running_model)
    )

    live_model = SimpleNamespace(id=24, disaggregation=SimpleNamespace(features=[]))
    inputs = (None, live_model, [router], [engine], worker_ips)
    assert await motor.motor_upstream_ids(*inputs) == {}

    state.confirmed_fingerprint = motor.fingerprint(sources)
    assert await motor.motor_upstream_ids(*inputs) == {
        (14, '4', '0', engine.role): 16,
    }

    assert await motor.motor_upstream_ids(*inputs[:3], [], inputs[4]) == {}
