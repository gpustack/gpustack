from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from sqlalchemy.dialects import mysql, postgresql

from gpustack.policies.resource_view import ResourceView
from gpustack.policies.worker_filters.backend_framework_filter import (
    BackendFrameworkFilter,
)
from gpustack.scheduler import evaluator, port_budget, scheduler
from gpustack.scheduler.group_capacity import GroupCapacity
from gpustack.schemas.models import (
    BackendEnum,
    ComputedResourceClaim,
    DisaggregationSpec,
    DistributedServers,
    Model,
    ModelInstance,
    ModelInstanceSubordinateWorker,
    ModelInstanceStateEnum,
    RoleResources,
    RoleSpec,
    RouterCPURejection,
    SourceEnum,
)
from gpustack.schemas.pd_mode_resolution import PDResolvedRole
from gpustack.schemas.port_reservations import WorkerPortAvailability
from gpustack.schemas.workers import (
    CPUInfo,
    KernelInfo,
    MemoryInfo,
    SystemReserved,
    Worker,
    WorkerStateEnum,
    WorkerStatus,
)
from gpustack.server.pd.mode_catalog import get_pd_mode
from gpustack.server.pd.motor_config import motor_mode_spec
from gpustack.utils.motor_kv_conductor import MOTOR_IMAGE_PLATFORM


def _worker(number=1, cores=2):
    return Worker(
        id=number,
        name=f"worker-{number}",
        cluster_id=1,
        labels={"worker-name": f"worker-{number}"},
        state=WorkerStateEnum.READY,
        system_reserved=SystemReserved(ram=0, vram=0),
        status=WorkerStatus(
            memory=MemoryInfo(total=8 * 1024**3),
            cpu=CPUInfo(total=cores) if cores is not None else None,
        ),
    )


def _model(number=1, *, cpu=None, allowed=None, replicas=1):
    return Model(
        id=number,
        name=f"pd-{number}",
        cluster_id=1,
        backend=BackendEnum.VLLM.value,
        source=SourceEnum.LOCAL_PATH,
        local_path="/models/pd",
        roles=[
            RoleSpec(
                name="router",
                replicas=replicas,
                resources=RoleResources(cpu=cpu) if cpu is not None else None,
                worker_selector={"worker-name": allowed} if allowed else None,
            )
        ],
    )


def _instance(number, model_id, worker_id=None, cpu_millicores=None):
    return ModelInstance(
        id=number,
        name=f"router-{number}",
        model_id=model_id,
        model_name=f"pd-{model_id}",
        source=SourceEnum.LOCAL_PATH,
        local_path="/models/pd",
        cluster_id=1,
        role="router",
        state=(
            ModelInstanceStateEnum.SCHEDULED
            if worker_id
            else ModelInstanceStateEnum.PENDING
        ),
        worker_id=worker_id,
        computed_resource_claim=(
            ComputedResourceClaim(cpu_millicores=cpu_millicores) if worker_id else None
        ),
    )


@pytest.fixture
def scheduling(monkeypatch, config):
    async def supported(_filter, workers):
        return workers, []

    async def port_snapshots(workers, exclude_instance_id=None):
        return {
            worker.id: WorkerPortAvailability(
                worker_id=worker.id, generation=uuid4(), port_range="40000-40063"
            )
            for worker in workers
        }

    monkeypatch.setattr(BackendFrameworkFilter, "filter", supported)
    monkeypatch.setattr(port_budget, "worker_port_snapshots", port_snapshots)
    monkeypatch.setattr(scheduler, "_group_topology", AsyncMock(return_value=None))
    monkeypatch.setattr('gpustack.envs.SCHEDULER_SCALE_UP_LOCALITY_MAX_SCORE', 0)
    return config


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('cores', 'existing_cpu', 'cpu_request', 'fits', 'diagnostic'),
    [
        (2, None, None, True, None),
        (2, 575, None, False, '1425m'),
        (2, 500, 1.5, True, None),
        (2, 500, 1.5001, False, '1501m'),
        (None, None, None, False, 'unavailable'),
    ],
)
async def test_router_preflight_and_placement_share_cpu_accounting(
    scheduling, cores, existing_cpu, cpu_request, fits, diagnostic
):
    worker = _worker(cores=cores)
    model = _model(cpu=cpu_request)
    instances = [_instance(2, 2, worker.id, existing_cpu)]
    view = ResourceView(instances)
    group = GroupCapacity(scheduling, model, [worker], instances, resource_view=view)

    slots = await group('router', [worker.id], [])
    candidate, messages = await scheduler.find_candidate(
        None, scheduling, model, [worker], instances, role='router', resource_view=view
    )

    assert slots == ({} if cores is None else {1: int(fits)})
    assert (candidate is not None) is fits
    if fits:
        assert candidate.computed_resource_claim.cpu_millicores == int(
            (cpu_request or 2) * 1000
        )
    else:
        assert diagnostic in ''.join(messages)
        assert diagnostic in ''.join(group.notes_for('router'))


@pytest.mark.asyncio
async def test_router_cpu_refusal_is_available_when_another_worker_fits(scheduling):
    candidate, messages = await scheduler.find_candidate(
        None,
        scheduling,
        _model(),
        [_worker(1, cores=1), _worker(2)],
        [],
        role='router',
        resource_view=ResourceView([]),
    )

    assert candidate.worker.id == 2
    assert 'Worker worker-1: CPU capacity 1000m available' in ''.join(messages)


@pytest.mark.asyncio
@pytest.mark.parametrize('surviving_role', ['prefill', 'decode'])
async def test_motor_replacement_can_share_the_surviving_engine_worker(
    scheduling, surviving_role
):
    failed = _worker(1, cores=4)
    failed.state = WorkerStateEnum.UNREACHABLE
    healthy = _worker(2, cores=4)
    for worker in (failed, healthy):
        worker.status.kernel = KernelInfo(name='Linux', architecture='aarch64')

    model = _model()
    model.roles[0].backend = 'MindIE-Motor'
    model.roles += [RoleSpec(name='prefill'), RoleSpec(name='decode')]
    model.disaggregation = DisaggregationSpec(
        mode='vllm-ascend-mooncake', features=['hybrid_fallback']
    )
    model._frozen_pd_mode = motor_mode_spec(get_pd_mode(model.disaggregation.mode))
    model._frozen_pd_role_platforms = {'router': MOTOR_IMAGE_PLATFORM}
    model._frozen_pd_router = PDResolvedRole(
        backend='MindIE-Motor',
        image_source='catalog',
        command_source='recipe',
        ports=model._frozen_pd_mode.router.ports,
    )
    engine = _instance(10, model.id, healthy.id)
    engine.role = surviving_role
    engine.state = ModelInstanceStateEnum.RUNNING
    engine.group_id = 'running'
    engine.port = 40000
    engine.gpu_indexes = [0]
    engine.computed_resource_claim = ComputedResourceClaim(vram={0: 16 * 1024**3})
    candidate, messages = await scheduler.find_candidate(
        None,
        scheduling,
        model,
        [failed, healthy],
        [engine],
        role='router',
        group_id=engine.group_id,
        resource_view=ResourceView([engine]),
    )

    assert candidate is not None, messages
    assert candidate.worker.id == healthy.id
    assert not candidate.gpu_indexes


@pytest.mark.asyncio
async def test_group_slot_simulation_subtracts_its_first_router(scheduling):
    model = _model(cpu=1.5, replicas=2)
    group = GroupCapacity(
        scheduling, model, [_worker()], [], resource_view=ResourceView([])
    )
    assert await group('router', [1], []) == {1: 1}
    assert await group.commit('router', [1, 1], []) == []


@pytest.mark.asyncio
async def test_commit_rechecks_other_models_under_the_worker_lock(
    scheduling, monkeypatch
):
    worker = _worker()
    first, second = _instance(10, 1), _instance(20, 2)
    models = [_model(), _model(2)]
    events = []
    session = SimpleNamespace(rollback=AsyncMock())

    async def lock_worker(db, ids, *, for_update, refresh):
        assert db is session and ids == {worker.id} and for_update and refresh
        events.append('worker-lock')
        return [worker]

    async def discovery(db, field, value, *, refresh):
        assert field == 'model_id' and refresh
        return [row for row in (first, second) if row.model_id == value]

    async def current(statement):
        assert events[-1] == 'worker-lock'
        for dialect in (mysql.dialect(), postgresql.dialect()):
            sql = str(
                statement.compile(
                    dialect=dialect, compile_kwargs={'literal_binds': True}
                )
            )
            assert 'FOR UPDATE' in sql and 'worker_id IN (1)' in sql
        assert statement.get_execution_options()['populate_existing']
        events.append('current-claims')
        return SimpleNamespace(all=lambda: [first, second])

    session.exec = AsyncMock(side_effect=current)
    monkeypatch.setattr(Worker, 'all_by_ids', lock_worker)
    monkeypatch.setattr(ModelInstance, 'all_by_field', discovery)
    service = SimpleNamespace(update=AsyncMock())
    monkeypatch.setattr(scheduler, 'ModelInstanceService', Mock(return_value=service))

    # Both solves see the same empty ledger. The first commit has no Pod yet.
    candidates = []
    for model in models:
        candidate, _ = await scheduler.find_candidate(
            None,
            scheduling,
            model,
            [worker],
            [],
            role='router',
            resource_view=ResourceView([]),
        )
        assert candidate is not None
        candidates.append(candidate)
    assert await scheduler.apply_candidate_to_instance(
        session, models[0], first, candidates[0]
    )
    assert first.computed_resource_claim.cpu_millicores == 2000
    assert not await scheduler.apply_candidate_to_instance(
        session, models[1], second, candidates[1]
    )
    session.rollback.assert_awaited_once()
    assert second.worker_id is None
    service.update.assert_awaited_once_with(first)

    first.worker_id = None
    first.computed_resource_claim = None
    assert await scheduler.apply_candidate_to_instance(
        session, models[1], second, candidates[1]
    )
    assert events == ['worker-lock', 'current-claims'] * 3


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('old_worker', 'expected_name', 'expected_generation'),
    [(None, 'router-7', 3), (1, 'router-7', 3), (2, 'router-7-4-rr', 4)],
)
async def test_router_reassignment_isolates_the_workload(
    scheduling, old_worker, expected_name, expected_generation
):
    model = _model()
    row = _instance(7, 1, worker_id=old_worker)
    row.restart_count = 3
    row.port = 40000
    row.ports = [40000]
    row.pid = 123
    candidate, _ = await scheduler.find_candidate(
        None,
        scheduling,
        model,
        [_worker()],
        [],
        role='router',
        resource_view=ResourceView([]),
    )
    assert candidate is not None
    assert await scheduler.apply_candidate_to_instance(
        None, model, row, candidate, commit=False, admission={row.id: row}
    )
    assert row.worker_id == 1
    assert row.name == expected_name
    assert row.restart_count == expected_generation
    if expected_generation == 4:
        assert row.port is None and row.ports is None and row.pid is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('allowed', 'tried', 'eligible'),
    [
        (None, [1, 2], {3}),
        (None, [1, 2, 3], {1, 2, 3}),
        ('worker-1', [1, 2], {1}),
    ],
)
async def test_recovery_prefers_an_alternative_but_respects_selector(
    scheduling, allowed, tried, eligible
):
    model = _model(allowed=allowed)
    instance = _instance(1, 1)
    instance.distributed_servers = DistributedServers(
        router_cpu_rejection=RouterCPURejection(worker_ids=tried, message='OutOfcpu')
    )
    candidate, _ = await scheduler.find_candidate(
        None,
        scheduling,
        model,
        [_worker(1), _worker(2), _worker(3)],
        [instance],
        role='router',
        exclude_instance_id=instance.id,
        resource_view=ResourceView([instance]),
    )
    assert candidate.worker.id in eligible
    instance.state = ModelInstanceStateEnum.ANALYZING
    assert await scheduler.apply_candidate_to_instance(
        None,
        model,
        instance,
        candidate,
        commit=False,
        admission={instance.id: instance},
    )
    history = instance.distributed_servers.router_cpu_rejection
    if candidate.worker.id in tried:
        assert history is None
    else:
        assert history.worker_ids == tried


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'cores, replicas, fits', [(1, 1, False), (2, 1, True), (2, 2, False), (4, 2, True)]
)
async def test_router_only_evaluation_checks_all_cpu_slots(
    scheduling, monkeypatch, cores, replicas, fits
):
    monkeypatch.setattr(evaluator.Cluster, 'one_by_id', AsyncMock(return_value=None))
    result = await evaluator.evaluate_group(
        scheduling,
        None,
        _model(replicas=replicas),
        [_worker(cores=cores)],
        [],
        cluster_id=1,
        cache_instances=[],
    )
    assert (result.total is not None) is fits
    if fits:
        assert result.claims[0].replicas == replicas
    else:
        assert any('CPU' in message for message in result.messages)
        assert result.demands[0].placeable == cores // 2


@pytest.mark.asyncio
async def test_router_preflight_cache_tracks_claims_and_capacity_not_utilization(
    monkeypatch,
):
    model = _model()
    worker = _worker()
    existing = _instance(2, 2, worker.id, 1500)
    evaluate = AsyncMock(
        side_effect=lambda *args, **kwargs: evaluator.ModelEvaluationResult()
    )
    monkeypatch.setattr(evaluator, 'evaluate_cache', {})
    monkeypatch.setattr(
        evaluator, 'visible_cache_service', AsyncMock(return_value=None)
    )
    monkeypatch.setattr(evaluator, 'cache_instances_in', AsyncMock(return_value=[]))
    monkeypatch.setattr(
        evaluator, 'get_catalog_spec_by_source_key', AsyncMock(return_value=None)
    )
    monkeypatch.setattr(evaluator, 'evaluate_model', evaluate)
    monkeypatch.setattr(evaluator, 'evaluate_model_limiter', evaluator.AsyncLimiter(10))
    args = (None, None, model, [worker])

    empty = await evaluator.evaluate_model_with_cache(*args, [])
    occupied = await evaluator.evaluate_model_with_cache(*args, [existing])
    assert occupied is not empty
    worker.status.cpu.utilization_rate = 78
    assert await evaluator.evaluate_model_with_cache(*args, [existing]) is occupied
    assert await evaluator.evaluate_model_with_cache(*args, []) is empty
    worker.status.cpu.total = 4
    assert await evaluator.evaluate_model_with_cache(*args, [existing]) is not occupied
    assert evaluate.await_count == 3


@pytest.mark.asyncio
@pytest.mark.parametrize('resource', ['primary-ram', 'subordinate-ram', 'unified-vram'])
async def test_router_preflight_rechecks_ram_reserved_by_another_model(
    scheduling, monkeypatch, resource
):
    model = _model()
    worker = _worker()
    other = _instance(2, 2, worker_id=worker.id)
    other.role = 'decode'
    claim = ComputedResourceClaim(ram=7 * 1024**3)
    if resource == 'subordinate-ram':
        other.worker_id = 2
        other.distributed_servers = DistributedServers(
            subordinate_workers=[
                ModelInstanceSubordinateWorker(
                    worker_id=worker.id, computed_resource_claim=claim
                )
            ]
        )
    elif resource == 'unified-vram':
        worker.status.memory.is_unified_memory = True
        other.gpu_indexes = [0]
        other.computed_resource_claim = ComputedResourceClaim(vram={0: claim.ram})
    else:
        other.computed_resource_claim = claim

    async def evaluate(
        config,
        session,
        spec,
        workers,
        instances,
        *,
        cache_services,
        defaults_applied,
        include_placement,
        **kwargs,
    ):
        group = await evaluator.evaluate_group(
            config, session, spec, workers, instances, **kwargs
        )
        return evaluator.ModelEvaluationResult(compatible=group.total is not None)

    monkeypatch.setattr(evaluator, 'evaluate_cache', {})
    monkeypatch.setattr(evaluator, 'evaluate_model_limiter', evaluator.AsyncLimiter(10))
    monkeypatch.setattr(evaluator, 'evaluate_model', evaluate)
    monkeypatch.setattr(
        evaluator, 'visible_cache_service', AsyncMock(return_value=None)
    )
    monkeypatch.setattr(evaluator, 'cache_instances_in', AsyncMock(return_value=[]))
    monkeypatch.setattr(
        evaluator, 'get_catalog_spec_by_source_key', AsyncMock(return_value=None)
    )
    monkeypatch.setattr(evaluator.Cluster, 'one_by_id', AsyncMock(return_value=None))
    args = (scheduling, None, model, [worker])

    fit = await evaluator.evaluate_model_with_cache(*args, [], cluster_id=1)
    blocked = await evaluator.evaluate_model_with_cache(*args, [other], cluster_id=1)

    assert fit.compatible and not fit.error, fit.error_message
    assert not blocked.compatible and not blocked.error, blocked.error_message
    assert (
        await evaluator.evaluate_model_with_cache(*args, [other], cluster_id=1)
        is blocked
    )
    assert await evaluator.evaluate_model_with_cache(*args, [], cluster_id=1) is fit
