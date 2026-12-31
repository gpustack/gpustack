from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock
from urllib.parse import urlsplit

import aiohttp
import pytest

from gpustack.schemas.models import (
    DisaggregationSpec,
    Model,
    ModelInstance,
    PDRevisionState,
    PortBand,
)
from gpustack.server.pd import membership, motor_membership, router_membership, runtime
from gpustack.server.pd.motor_config import HYBRID_FALLBACK_FEATURE


class MotorHTTP:
    def __init__(self):
        self.registry = {}
        self.requests = []
        self.ready = True
        self.retain_retired_members = False
        self.errors = {}

    @asynccontextmanager
    async def request(self, method, url, *, json=None, **kwargs):
        path = urlsplit(url).path
        self.requests.append((method, path, json))
        if path in self.errors:
            raise self.errors[path]
        if (method, path) == ('GET', '/instances'):
            payload = {
                'count': len(self.registry),
                'instances': list(self.registry.values()),
            }
        elif (method, path) == ('GET', '/readiness'):
            payload = {'ready': self.ready}
        else:
            assert (method, path) == ('POST', '/instances/refresh')
            if json['event'] == 'del':
                if not self.retain_retired_members:
                    for instance in json['instances']:
                        del self.registry[instance['id']]
            else:
                assert json['event'] in ('add', 'set')
                if json['event'] == 'set':
                    self.registry.clear()
                self.registry.update((item['id'], item) for item in json['instances'])
            payload = {'status': 'success'}
        yield SimpleNamespace(status=200, json=AsyncMock(return_value=payload))


@pytest.fixture
def motor_group(monkeypatch):
    model = SimpleNamespace(
        id=46,
        name='hybrid-model',
        cluster_id=2,
        owner_principal_id=1,
        replicas=1,
        disaggregation=DisaggregationSpec(mode='vllm-ascend-mooncake'),
        pd_revision_state=PDRevisionState(running_revision_id=5, execution_id='active'),
    )
    frozen = SimpleNamespace(
        id=model.id,
        name=model.name,
        disaggregation=model.disaggregation.model_copy(deep=True),
        _frozen_pd_mode=SimpleNamespace(router=SimpleNamespace(adapter='motor_v1')),
        roles=[],
        backend_parameters=[],
    )

    def member(id, role, worker_id, port, **fields):
        return SimpleNamespace(
            id=id,
            role=role,
            model_id=model.id,
            group_id=f'{model.id}-active',
            cluster_id=model.cluster_id,
            owner_principal_id=model.owner_principal_id,
            worker_id=worker_id,
            pd_revision_id=5,
            state='running',
            deleted_at=None,
            draining_since=None,
            distributed_servers=None,
            gpu_indexes=[0],
            restart_count=0,
            last_restart_time=None,
            port=port,
            **fields,
        )

    router = member(
        72,
        'router',
        8,
        40001,
        adapter_state=None,
        named_ports={'management': PortBand(base=40002)},
        spec_digest='bound-spec',
    )
    engines = {
        'prefill': member(73, 'prefill', 8, 40100),
        'decode': member(74, 'decode', 9, 40100),
    }
    instances = [router, *engines.values()]
    ips = {8: '10.0.0.8', 9: '10.0.0.9'}
    monkeypatch.setattr(Model, 'one_by_id', AsyncMock(return_value=model))
    monkeypatch.setattr(
        ModelInstance, 'all_by_field', AsyncMock(return_value=instances)
    )
    monkeypatch.setattr(ModelInstance, 'one_by_id', AsyncMock(return_value=router))
    monkeypatch.setattr(
        runtime, 'load_pd_execution_model', AsyncMock(return_value=frozen)
    )
    monkeypatch.setattr(
        router_membership, 'router_worker_ips', AsyncMock(return_value=ips)
    )

    http = MotorHTTP()
    client = MagicMock()
    client.__aenter__.return_value = http
    monkeypatch.setattr(
        motor_membership.aiohttp, 'ClientSession', lambda **kwargs: client
    )
    monkeypatch.setattr(
        motor_membership, 'create_worker_tcp_connector', lambda **kwargs: None
    )
    control = MagicMock()
    control.__aenter__.return_value = SimpleNamespace(
        add=Mock(), commit=AsyncMock(), rollback=AsyncMock()
    )
    monkeypatch.setattr(motor_membership, 'AsyncSession', lambda **kwargs: control)
    dial = AsyncMock(return_value=(ips[router.worker_id], None, None))
    session = SimpleNamespace(bind=object())

    async def reconcile(*, include_router=True):
        members = instances if include_router else list(engines.values())
        await motor_membership.reconcile_motor_router(session, frozen, members, dial)
        return membership.outcome_for(model.id)

    try:
        yield SimpleNamespace(
            router=router,
            engines=engines,
            frozen=frozen,
            reconcile=reconcile,
            http=http,
            dial=dial,
        )
    finally:
        membership.forget(model.id)


@pytest.mark.asyncio
@pytest.mark.parametrize('hybrid_fallback', [True, False])
@pytest.mark.parametrize('missing_role', ['prefill', 'decode'])
async def test_motor_removes_the_offline_peer_without_replacing_the_survivor(
    motor_group, hybrid_fallback, missing_role
):
    http = motor_group.http
    if hybrid_fallback:
        motor_group.frozen.disaggregation.features = [HYBRID_FALLBACK_FEATURE]

    assert (await motor_group.reconcile()).ok
    ids_by_role = {item['role']: item['id'] for item in http.registry.values()}
    capabilities = ['prefill_handoff_decode']
    if hybrid_fallback:
        capabilities.append('decode_colocation')
    assert ids_by_role.keys() == {'prefill', 'decode'}
    assert all(
        item['dispatch_capabilities'] == capabilities for item in http.registry.values()
    )
    initial = motor_membership.get_motor_state(motor_group.router)
    assert initial.confirmed_fingerprint

    motor_group.engines[missing_role].state = 'error'
    http.requests.clear()
    outcome = await motor_group.reconcile()
    assert outcome.ok is hybrid_fallback
    assert not outcome.unreadable
    assert set(http.registry) == set(ids_by_role.values()) - {ids_by_role[missing_role]}
    (update,) = (payload for method, _, payload in http.requests if method == 'POST')
    assert update['event'] == 'del'
    assert [item['id'] for item in update['instances']] == [ids_by_role[missing_role]]
    assert (('GET', '/readiness', None) in http.requests) is hybrid_fallback
    confirmed = motor_membership.get_motor_state(motor_group.router)
    assert (
        confirmed.confirmed_fingerprint != initial.confirmed_fingerprint
    ) is hybrid_fallback
    if not hybrid_fallback:
        assert 'Prefill and Decode' in outcome.reason


@pytest.mark.asyncio
@pytest.mark.parametrize('failure', ['no-engines', 'not-ready', 'readback-mismatch'])
async def test_motor_hybrid_membership_requires_peers_readback_and_readiness(
    motor_group, failure
):
    motor_group.frozen.disaggregation.features = [HYBRID_FALLBACK_FEATURE]
    http = motor_group.http
    assert (await motor_group.reconcile()).ok
    initial = motor_membership.get_motor_state(motor_group.router).confirmed_fingerprint

    motor_group.engines['prefill'].state = 'error'
    if failure == 'no-engines':
        motor_group.engines['decode'].state = 'error'
    elif failure == 'not-ready':
        http.ready = False
    else:
        http.retain_retired_members = True

    http.requests.clear()
    for _ in range(membership.PERSISTENT_FAILURE_PASSES):
        outcome = await motor_group.reconcile()
        assert not outcome.ok
        assert not outcome.unreadable
        assert outcome.unreadable_router_ids == []
        assert outcome.reason == (
            'Waiting for Motor readiness with confirmed Prefill or Decode membership'
        )
    confirmed = motor_membership.get_motor_state(motor_group.router)
    assert confirmed.confirmed_fingerprint == initial
    assert (('GET', '/readiness', None) in http.requests) is (failure == 'not-ready')


@pytest.mark.asyncio
@pytest.mark.parametrize('phase', ['instances', 'readiness', 'missing-address'])
@pytest.mark.parametrize('router_state', ['running', 'starting'])
async def test_motor_reports_unreachable_running_router(
    motor_group, phase, router_state
):
    motor_group.router.state = router_state
    if phase == 'missing-address':
        motor_group.dial.return_value = (None, None, None)
    else:
        motor_group.http.errors[f'/{phase}'] = (
            aiohttp.ClientConnectionError('connection reset')
            if phase == 'instances'
            else TimeoutError('readiness timed out')
        )

    outcome = await motor_group.reconcile()
    assert not outcome.ok
    assert outcome.unreadable is (router_state == 'running')
    assert outcome.unreadable_router_ids == (
        [motor_group.router.id] if router_state == 'running' else []
    )


@pytest.mark.asyncio
@pytest.mark.parametrize('replacement_state', ['absent', 'pending', 'starting'])
async def test_motor_restart_budget_requires_a_readable_registry(
    motor_group, replacement_state
):
    router = motor_group.router
    model_id = motor_group.frozen.id
    http = motor_group.http
    transport_error = aiohttp.ClientConnectionError('connection reset')

    async def record_running_failures():
        router.state = 'running'
        http.errors['/instances'] = transport_error
        for _ in range(membership.RESTART_AFTER_UNREADABLE_PASSES):
            outcome = await motor_group.reconcile()
            assert outcome.unreadable_router_ids == [router.id]

    for _ in range(membership.RESTART_ATTEMPT_LIMIT):
        await record_running_failures()
        assert membership.should_restart_router(model_id, router.id)
        membership.note_restart_ordered(model_id, [router.id])

        router.id += 10
        router.adapter_state = None
        router.state = 'starting' if replacement_state == 'starting' else 'pending'
        outcome = await motor_group.reconcile(
            include_router=replacement_state != 'absent'
        )
        assert not outcome.ok
        assert not outcome.unreadable

    await record_running_failures()
    assert membership.restarts_exhausted(model_id)
    assert not membership.should_restart_router(model_id, router.id)

    del http.errors['/instances']
    http.ready = False
    outcome = await motor_group.reconcile()
    assert not outcome.ok
    assert not outcome.unreadable
    assert {item['role'] for item in http.registry.values()} == {'prefill', 'decode'}
    assert not membership.restarts_exhausted(model_id)

    await record_running_failures()
    assert membership.should_restart_router(model_id, router.id)
