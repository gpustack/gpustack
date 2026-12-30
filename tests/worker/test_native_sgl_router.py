"""Native sgl-router creation and recovery with a shared Engine API."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call

import docker.errors
import pytest
from docker.models.containers import Container as DockerContainer
from gpustack_runtime import envs as runtime_envs
from gpustack_runtime.deployer import (
    DockerDeployer,
    DockerWorkloadStatus,
    KubernetesDeployer,
)
from httpx import ReadTimeout
from requests import Response

from gpustack.api.exceptions import InvalidException
from gpustack.schemas.models import (
    Model,
    ModelInstanceStateEnum,
    ModelInstanceWorkloadStateEnum,
    ModelPublic,
    PortBand,
)
from gpustack.server.services import ModelInstanceService
from gpustack.worker.serve_manager import ServeManager
from tests.worker import test_serve_manager_lifecycle as lifecycle
from tests.worker import test_sglang_smg_deployer as deployer

# Use the same two-worker runtime and reporting API as managed SMG recovery.
manager = lifecycle.manager
managed = lifecycle.managed
smg = lifecycle.smg
docker_client = deployer.docker_client
kube_client = deployer.kube_client
pytestmark = pytest.mark.parametrize('manager', [1], indirect=True)


@pytest.fixture
def native_smg(smg):
    smg.model.backend_version = '1.0.0'
    smg.instance.ports.remove(40023)
    for task in smg.instance.distributed_servers.workloads:
        if task.component.kind == 'sglang_engine':
            task.component.router_version = '0.1.0'
        else:
            task.component.metrics_port = None
    return smg


def _sync(s):
    s.serve._sync_managed_model_instance(s.instance)
    lifecycle._finish_managed_tasks(s)
    return s.instance.distributed_servers.workloads


@pytest.mark.parametrize('create_error', [False, True])
def test_native_smg_initial_create_waits_for_running_engines_and_ready_api(
    native_smg, create_error
):
    s = native_smg
    s.model.restart_on_error = False
    s.model.restarting_since = datetime.now(timezone.utc)
    s.instance.state = ModelInstanceStateEnum.STARTING
    local = lifecycle._local_manifest(s)
    for item in local:
        item.state = ModelInstanceWorkloadStateEnum.PENDING
        item.component.ready = False
    peer = s.instance.distributed_servers.workloads[1]
    peer.state = ModelInstanceWorkloadStateEnum.PENDING
    s.instance.distributed_servers.workloads = [peer]
    s.runtime.clear()
    assert s.serve._start_managed_workloads(
        s.instance, local, lifecycle._managed_plans(local)
    )
    assert s.events == ['report', 'create:engine-1']

    _, engine, router = _sync(s)
    assert engine.state == ModelInstanceWorkloadStateEnum.RUNNING
    assert router.state == ModelInstanceWorkloadStateEnum.PENDING
    s.serve._sync_managed_rank_health.assert_called_once()
    engine.component.ready = True
    assert _sync(s)[-1].state == ModelInstanceWorkloadStateEnum.PENDING
    peer.state = ModelInstanceWorkloadStateEnum.RUNNING
    engine.component.ready = False
    assert _sync(s)[-1].state == ModelInstanceWorkloadStateEnum.PENDING
    assert s.create.call_count == 1

    engine.component.ready = True
    if create_error:
        s.create.side_effect = RuntimeError('Router admission failed')
    s.serve._model_instance_by_instance_id.clear()
    _sync(s)
    _, engine, router = _sync(s)
    assert s.create.call_count == 2
    plan = s.create.call_args.args[0]
    assert plan.labels['gpustack.ai/component-attempt'] == '0'
    assert plan.containers[0].execution.command == ['sgl-router']
    assert engine.component.ready
    assert router.state == (
        ModelInstanceWorkloadStateEnum.STOPPED
        if create_error
        else ModelInstanceWorkloadStateEnum.RUNNING
    )
    s.delete.assert_not_called()


@pytest.mark.parametrize('public_model', [False, True])
def test_native_router_recovery_keeps_engine_and_policy(native_smg, public_model):
    s = native_smg
    s.model.backend_parameters.append('--policy=round_robin')
    if public_model:
        now = datetime.now(timezone.utc)
        s.client.models.get.return_value = ModelPublic.model_validate(
            {**s.model.model_dump(), 'created_at': now, 'updated_at': now}
        )
    item = lifecycle._pending_cpu(s)
    engine = lifecycle._local_manifest(s)[0].model_dump()
    _sync(s)
    _sync(s)
    assert s.create.call_count == 1
    plan = s.create.call_args.args[0]
    assert plan.name == item.name
    assert plan.containers[0].image == engine['component']['image']
    assert plan.labels['gpustack.ai/component-attempt'] == '1'
    execution = plan.containers[0].execution
    assert execution.command == ['sgl-router']
    args = execution.args
    assert f'--model-id={s.instance.model_name}' in args
    assert args[args.index('--dp-rank-policy') + 1] == 'round_robin'
    assert lifecycle._local_manifest(s)[0].model_dump() == engine
    s.delete.assert_not_called()


@pytest.fixture
def existing_pending_router(native_smg):
    s = native_smg
    s.runtime[-1].state = lifecycle.WorkloadStatusStateEnum.PENDING
    item = s.instance.distributed_servers.workloads[-1]
    item.state = ModelInstanceWorkloadStateEnum.PENDING
    item.component.ready = False
    s.instance.state = ModelInstanceStateEnum.STARTING
    s.serve._hold_managed_instance(s.instance)
    return s


@pytest.fixture
def pending_native_router(existing_pending_router):
    s = existing_pending_router
    s.runtime.pop()
    return s


@pytest.fixture
def cache_router(pending_native_router, tmp_path, monkeypatch):
    s = pending_native_router
    s.serve._config.cache_dir = str(tmp_path / 'cache')
    source = tmp_path / 'model'
    source.mkdir()
    for name in ('tokenizer.json', 'tokenizer_config.json', 'weights.safetensors'):
        (source / name).write_text('{}')
    s.instance.resolved_path = str(source)
    s.instance.backend_version = '1.0.0'
    s.instance.distributed_servers.workloads = lifecycle._local_manifest(s)
    s.instance.distributed_servers.subordinate_workers = []
    s.instance.named_ports = {
        '_sglang_kv_events': PortBand(base=40100, count=2),
        '_sglang_load': PortBand(base=40200, count=2),
    }
    s.instance.ports.extend([40100, 40200])
    s.model.backend_parameters += [
        '--policy=cache_aware',
        '--dp-rank-policy=least_tokens',
    ]
    s.snapshots = []

    def create(plan, directory, *, before_create):
        before_create()
        s.snapshots.append(directory)
        s.create(plan)

    monkeypatch.setattr(
        'gpustack.worker.serve_manager.create_sglang_smg_workload',
        create,
        raising=False,
    )
    return s


@pytest.mark.parametrize('custom', [False, True])
def test_cache_router_reuses_snapshot_and_releases_it_only_after_engine_stop(
    cache_router, custom
):
    s = cache_router
    if custom:
        from gpustack.schemas.models import SGLangRoutingPlan

        s.model.backend_version = s.instance.backend_version = 'release-custom'
        s.model.backend_parameters = [
            '--policy=cache_aware',
            '--dp-rank-policy=least_tokens',
        ]
        s.instance.distributed_servers.sglang_routing_plan = SGLangRoutingPlan(
            ranks=2, attention=True, router='native'
        )
    _sync(s)
    _sync(s)
    assert len(s.snapshots) == 1
    snapshot = s.snapshots[0]
    assert {p.name for p in snapshot.iterdir()} == {
        'tokenizer.json',
        'tokenizer_config.json',
    }
    inode = snapshot.stat().st_ino
    first = s.create.call_args.args[0]
    args = first.containers[0].execution.args
    assert 'cache_aware' in args and 'least_tokens' in args
    assert '--tokenizer-path' in args and '--no-tokenizer' not in args
    assert first.containers[0].image == 'mirror/engine:v1'

    item = lifecycle._local_manifest(s)[-1]
    assert s.serve._stop_smg(s.instance, item)
    assert snapshot.exists()
    lifecycle._pending_cpu(s)
    _sync(s)
    assert s.snapshots == [snapshot, snapshot]
    assert snapshot.stat().st_ino == inode
    assert s.create.call_args.args[0].containers[0].execution.args == args
    assert s.serve._stop_managed_model_instance(s.instance, delete_logs=False)
    assert not snapshot.exists()


@pytest.mark.parametrize('changed', ['path', 'ports'])
def test_cache_router_does_not_claim_an_attempt_after_inputs_change(
    cache_router, monkeypatch, changed
):
    from gpustack.worker.tokenizer_assets import prepare_sglang_tokenizer

    s = cache_router

    def prepare(*args, **kwargs):
        directory = prepare_sglang_tokenizer(*args, **kwargs)
        if changed == 'path':
            s.instance.resolved_path += '-other'
        else:
            s.instance.named_ports['_sglang_load'].base += 10
        return directory

    monkeypatch.setattr(
        'gpustack.worker.serve_manager.prepare_sglang_tokenizer', prepare, raising=False
    )
    _sync(s)
    assert s.instance.distributed_servers.smg_create_attempt is None
    s.create.assert_not_called()
    s.delete.assert_not_called()


@pytest.mark.parametrize('fault', ['tokenizer', 'band', 'version'])
def test_cache_router_preparation_failure_reports_reason_before_claim(
    cache_router, fault
):
    s = cache_router
    if fault == 'tokenizer':
        s.instance.resolved_path += '-missing'
    elif fault == 'band':
        del s.instance.named_ports['_sglang_load']
    else:
        s.instance.backend_version = '0.5.23'
    _sync(s)
    s.create.assert_not_called()
    s.delete.assert_not_called()
    assert s.instance.distributed_servers.smg_create_attempt is None
    assert any(
        'SMG recovery is blocked' in (call.kwargs['report'].state_message or '')
        for call in s.client.model_instances.report_workloads.call_args_list
    )


@pytest.mark.parametrize(
    'failure,reason',
    [
        ('docker', 'outside the Docker Worker mounts'),
        ('kubernetes', 'requires the tokenizer Worker node'),
        ('contract', '_container_matches_spec'),
    ],
)
def test_cache_router_mount_failure_does_not_consume_attempt(
    cache_router, request, monkeypatch, failure, reason
):
    s = cache_router
    s.model.restart_on_error = True
    monkeypatch.setattr(
        'gpustack.worker.serve_manager.create_sglang_smg_workload',
        deployer.create_sglang_smg_workload,
    )
    if failure == 'kubernetes':
        client = request.getfixturevalue('kube_client')
        client.call_api.side_effect = deployer._kube_request
        monkeypatch.setattr(runtime_envs, 'GPUSTACK_RUNTIME_KUBERNETES_NODE_NAME', '')
        monkeypatch.setattr(
            KubernetesDeployer, '_get_default_node_name', lambda self: 'node'
        )
    else:
        client = request.getfixturevalue('docker_client')
        if failure == 'contract':
            monkeypatch.delattr(DockerDeployer, '_container_matches_spec')
        else:
            monkeypatch.setattr(
                runtime_envs, 'GPUSTACK_RUNTIME_DEPLOY_MIRRORED_DEPLOYMENT', True
            )
            monkeypatch.setattr(
                DockerDeployer, '_find_self_container', lambda self: Mock(attrs={})
            )

    for _ in range(2):
        engine, router = _sync(s)
        assert engine.component.ready
        assert router.state == ModelInstanceWorkloadStateEnum.PENDING
        assert s.instance.distributed_servers.smg_create_attempt is None
    reports = [
        c.kwargs['report']
        for c in s.client.model_instances.report_workloads.call_args_list
    ]
    assert all(report.smg_create_attempt is None for report in reports)
    assert any(reason in (report.state_message or '') for report in reports)
    if failure == 'kubernetes':
        assert all(c.args[1] == 'GET' for c in client.call_api.call_args_list)
    else:
        client.containers.create.assert_not_called()
    s.delete.assert_not_called()


@pytest.mark.parametrize('create_fails', [False, True])
def test_cache_router_uses_same_attempt_after_mount_is_fixed(
    cache_router, docker_client, monkeypatch, create_fails
):
    s = cache_router
    s.model.restart_on_error = False
    mounts = []
    monkeypatch.setattr(
        'gpustack.worker.serve_manager.create_sglang_smg_workload',
        deployer.create_sglang_smg_workload,
    )
    monkeypatch.setattr(
        runtime_envs, 'GPUSTACK_RUNTIME_DEPLOY_MIRRORED_DEPLOYMENT', True
    )
    monkeypatch.setattr(
        DockerDeployer,
        '_find_self_container',
        lambda self: Mock(attrs={'Mounts': mounts}),
    )
    assert _sync(s)[-1].state == ModelInstanceWorkloadStateEnum.PENDING
    assert s.instance.distributed_servers.smg_create_attempt is None
    docker_client.containers.create.assert_not_called()
    mounts.append(
        dict(Type='bind', Source='/host/cache', Destination=s.serve._config.cache_dir)
    )
    router_name = s.instance.distributed_servers.workloads[-1].name

    def create(**options):
        assert s.instance.distributed_servers.smg_create_attempt == 0
        if create_fails:
            raise RuntimeError('runtime unavailable')
        if options['name'] == f'{router_name}-run-0':
            s.runtime.append(
                SimpleNamespace(
                    name=router_name,
                    labels=options['labels'],
                    state=lifecycle.WorkloadStatusStateEnum.RUNNING,
                )
            )
        return Mock(id=options['name'], status='created')

    docker_client.containers.create.side_effect = create
    engine, router = _sync(s)
    assert engine.component.ready
    assert router.name == router_name
    assert router.state == (
        ModelInstanceWorkloadStateEnum.STOPPED
        if create_fails
        else ModelInstanceWorkloadStateEnum.RUNNING
    )
    assert s.instance.distributed_servers.smg_create_attempt == 0
    assert docker_client.containers.create.call_count == (1 if create_fails else 2)
    s.delete.assert_not_called()


def test_load_only_router_recovery_does_not_mount_tokenizer(cache_router):
    s = cache_router
    s.model.backend_parameters.remove('--policy=cache_aware')
    s.instance.resolved_path = None
    _sync(s)
    assert s.snapshots == []
    args = s.create.call_args.args[0].containers[0].execution.args
    assert 'least_tokens' in args and '--no-tokenizer' in args


def test_cache_router_conflict_adopts_matching_attempt_without_delete(
    cache_router, monkeypatch
):
    from gpustack.worker.sglang_smg_deployer import SGLangSMGConflict

    s = cache_router

    def conflict(plan, directory, *, before_create):
        before_create()
        s.snapshots.append(directory)
        s.create(plan)
        raise SGLangSMGConflict()

    monkeypatch.setattr(
        'gpustack.worker.serve_manager.create_sglang_smg_workload',
        conflict,
        raising=False,
    )
    _sync(s)
    assert _sync(s)[-1].state == ModelInstanceWorkloadStateEnum.RUNNING
    assert len(s.snapshots) == 1
    assert s.create.call_count == 1
    s.delete.assert_not_called()


@pytest.fixture
def conflicted_pause(cache_router, docker_client, monkeypatch):
    """Have Docker keep only our unstarted pause after a run-container race."""
    s = cache_router
    s.model.restart_on_error = True
    monkeypatch.setattr(
        'gpustack.worker.serve_manager.create_sglang_smg_workload',
        deployer.create_sglang_smg_workload,
    )
    router_name = lifecycle._local_manifest(s)[-1].name
    s.remove = docker_client.api.remove_container
    s.pause_id = 'a' * 64

    def create(**options):
        if options['name'] == f'{router_name}-run-0':
            response = Response()
            response.status_code = 409
            raise docker.errors.APIError('already exists', response=response)
        assert options['name'] == f'{router_name}-pause'
        s.pause = DockerContainer(
            client=docker_client,
            attrs={
                'Id': s.pause_id,
                'Name': '/' + options['name'],
                'Created': '2026-01-01T00:00:00Z',
                'Config': {'Labels': options['labels']},
                'State': {'Status': 'created'},
            },
        )
        s.runtime.append(DockerWorkloadStatus(router_name, [s.pause]))
        return s.pause

    docker_client.containers.create.side_effect = create
    unavailable = Response()
    unavailable.status_code = 503
    s.remove.side_effect = docker.errors.APIError(
        'Docker unavailable', response=unavailable
    )
    engine, router = _sync(s)
    assert engine.component.ready
    assert router.state == ModelInstanceWorkloadStateEnum.UNKNOWN
    assert s.instance.distributed_servers.smg_create_attempt == 0
    s.remove.assert_called_once_with(s.pause_id)
    return s


@pytest.mark.parametrize('already_gone', [False, True])
def test_cache_router_retries_only_its_pause_until_confirmed_absent(
    conflicted_pause, docker_client, already_gone
):
    s = conflicted_pause
    engine = lifecycle._local_manifest(s)[0]
    snapshot = next(Path(s.serve._config.cache_dir).rglob('assets'))
    # A second failed removal must remain retryable.
    assert _sync(s)[-1].state == ModelInstanceWorkloadStateEnum.UNKNOWN
    assert s.remove.call_args_list == [call(s.pause_id)] * 2
    s.remove.side_effect = docker.errors.NotFound('gone') if already_gone else None
    assert _sync(s)[-1].state == ModelInstanceWorkloadStateEnum.UNKNOWN
    assert s.remove.call_args_list == [call(s.pause_id)] * 3
    # The removal response alone cannot authorize a replacement.
    assert _sync(s)[-1].state == ModelInstanceWorkloadStateEnum.UNKNOWN
    assert s.remove.call_count == 3
    s.runtime.pop()
    _sync(s)
    current, router = _sync(s)
    assert current == engine
    assert router.state == ModelInstanceWorkloadStateEnum.STOPPED
    assert s.instance.distributed_servers.smg_create_attempt == 0
    assert docker_client.containers.create.call_count == 2
    assert snapshot.is_dir()
    s.delete.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize('restart', [False, True])
async def test_pause_cleanup_survives_worker_restart_and_respects_server_policy(
    conflicted_pause, monkeypatch, restart
):
    s = conflicted_pause
    s.model.restart_on_error = restart
    s.remove.side_effect = lambda container_id: s.runtime.pop()
    # Only the Docker and Server observations and the private cache survive.
    s.serve = ServeManager(lambda: 1, lambda: s.client, s.serve._config)
    s.serve._ensure_managed_log_persistence = Mock()
    s.serve._sync_managed_rank_health = Mock()
    with ThreadPoolExecutor(max_workers=1) as pool:
        s.serve._managed_stop_executor = pool
        _sync(s)
        engine, router = _sync(s)
    assert s.remove.call_args_list == [call(s.pause_id)] * 2
    assert engine.component.ready
    assert router.state == ModelInstanceWorkloadStateEnum.STOPPED
    assert s.instance.distributed_servers.smg_create_attempt == 0
    s.delete.assert_not_called()

    service = ModelInstanceService(Mock())
    service._managed_workers_ready = AsyncMock(return_value=True)
    monkeypatch.setattr(Model, 'one_by_id', AsyncMock(return_value=s.model))
    changes, _ = await service._managed_smg_reconcile(
        s.instance, s.instance.distributed_servers.workloads, allow_restart=True
    )
    servers = changes['distributed_servers']
    assert servers.workloads[0] == engine
    assert servers.workloads[-1].component.attempt == (1 if restart else 0)
    assert servers.smg_create_attempt == (None if restart else 0)


@pytest.mark.parametrize(
    'change', ['replacement', 'running', 'outage', 'foreign', 'unclaimed', 'ambiguous']
)
def test_cache_router_pause_cleanup_requires_same_unstarted_container(
    conflicted_pause, change
):
    s = conflicted_pause
    if change == 'replacement':
        s.pause.attrs['Id'] = 'b' * 64
    elif change == 'running':
        s.pause.attrs['State']['Status'] = 'running'
    elif change == 'outage':
        s.list.side_effect = RuntimeError('Docker unavailable')
    elif change == 'unclaimed':
        s.instance.distributed_servers.smg_create_attempt = None
    elif change == 'ambiguous':
        s.runtime.append(s.runtime[-1])
    else:
        s.runtime[-1].labels['gpustack.ai/component-attempt'] = '1'
    _sync(s)
    _sync(s)
    s.remove.assert_called_once_with(s.pause_id)
    s.delete.assert_not_called()


def test_pending_native_router_waits_during_runtime_outage(pending_native_router):
    s = pending_native_router
    s.list.side_effect = RuntimeError('unavailable')
    router = _sync(s)[-1]
    s.create.assert_not_called()
    s.delete.assert_not_called()
    assert router.state == ModelInstanceWorkloadStateEnum.PENDING


@pytest.mark.usefixtures('manager')
@pytest.mark.parametrize(
    'fixture,attempt,restart',
    [
        ('pending_native_router', 0, False),
        ('pending_native_router', 0, True),
        ('pending_native_router', 1, True),
        ('smg', 1, True),
    ],
)
def test_missing_pending_router_cannot_reuse_attempt(
    request, fixture, attempt, restart
):
    s = request.getfixturevalue(fixture)
    s.model.restart_on_error = restart
    if attempt:
        lifecycle._pending_cpu(s)
    create = s.create.side_effect

    def pending(plan):
        create(plan)
        s.runtime[-1].state = lifecycle.WorkloadStatusStateEnum.PENDING

    s.create.side_effect = pending
    assert _sync(s)[-1].state == 'pending'
    s.create.assert_called_once()
    assert _sync(s)[-1].state == 'pending'
    s.runtime[:] = [w for w in s.runtime if w.name.startswith('engine')]
    s.serve._model_instance_by_instance_id.clear()
    _sync(s)
    router = _sync(s)[-1]
    s.create.assert_called_once()
    assert router.state == 'stopped'
    assert router.component.attempt == attempt
    assert s.runtime[0].name == 'engine-1'
    s.delete.assert_not_called()


@pytest.mark.parametrize('lookup', ['get', 'list'])
def test_unstarted_replacement_waits_for_successful_lookup(
    pending_native_router, lookup
):
    s = pending_native_router
    lifecycle._pending_cpu(s)
    query = getattr(s, lookup)
    fetch = query.side_effect
    query.side_effect = RuntimeError('lookup unavailable')
    assert _sync(s)[-1].state == 'pending'
    s.create.assert_not_called()

    query.side_effect = fetch
    _sync(s)
    engine = next(
        w for w in s.instance.distributed_servers.workloads if w.name == 'engine-1'
    )
    engine.component.ready = True
    assert _sync(s)[-1].state == 'running'
    s.create.assert_called_once()


@pytest.mark.parametrize('attempt', [0, 1])
@pytest.mark.parametrize('condition', ['normal', 'capacity', 'engine', 'lookup'])
def test_existing_pending_router_is_adopted_once(
    existing_pending_router, monkeypatch, attempt, condition
):
    s = existing_pending_router
    s.model.restart_on_error = attempt > 0
    if attempt:
        status = s.runtime[-1]
        router = lifecycle._pending_cpu(s)
        status.name = router.name
        status.labels = s.serve._registered_workload_labels(s.instance, router)
        s.runtime.append(status)

    with monkeypatch.context() as patch:
        if condition == 'capacity':
            patch.setattr('gpustack.worker.serve_manager._MANAGED_TASK_CONCURRENCY', 0)
        elif condition == 'engine':
            s.instance.distributed_servers.workloads[0].component.ready = False
        elif condition == 'lookup':
            patch.setattr(
                s.list, 'side_effect', [RuntimeError('unavailable'), list(s.runtime)]
            )
        assert _sync(s)[-1].state == 'pending'
    assert s.instance.distributed_servers.smg_create_attempt == attempt

    s.runtime.pop()
    s.serve._model_instance_by_instance_id.clear()
    engine = next(
        w for w in s.instance.distributed_servers.workloads if w.name == 'engine-1'
    )
    engine.component.ready = True
    _sync(s)
    assert _sync(s)[-1].state == 'stopped'
    s.create.assert_not_called()
    s.delete.assert_not_called()


def test_pending_router_disappears_after_preparation_lookup(existing_pending_router):
    s = existing_pending_router
    s.model.restart_on_error = False

    def discover_then_remove():
        found = list(s.runtime)
        if len(found) == 2:
            s.runtime.pop()
        return found

    s.list.side_effect = discover_then_remove
    _sync(s)
    assert _sync(s)[-1].state == 'stopped'
    assert s.instance.distributed_servers.smg_create_attempt == 0
    s.create.assert_not_called()
    s.delete.assert_not_called()


def test_adoption_timeout_preserves_engine_health_checks(existing_pending_router):
    s = existing_pending_router
    s.instance.distributed_servers.workloads[0].component.ready = False
    report = s.client.model_instances.report_workloads
    send = report.side_effect
    report.side_effect = ReadTimeout('adoption unavailable')
    assert _sync(s)[-1].state == 'pending'
    s.serve._sync_managed_rank_health.assert_called_once()
    report.side_effect = send
    assert _sync(s)[-1].state == 'pending'
    assert s.instance.distributed_servers.smg_create_attempt == 0
    s.create.assert_not_called()
    s.delete.assert_not_called()


def test_lookup_failure_after_smg_create_waits_for_observation(pending_native_router):
    s = pending_native_router
    create = s.create.side_effect
    fetch = s.list.side_effect

    def create_then_disconnect(plan):
        create(plan)
        s.list.side_effect = RuntimeError('runtime unavailable')

    s.create.side_effect = create_then_disconnect
    assert _sync(s)[-1].state == 'unknown'
    s.list.side_effect = fetch
    assert _sync(s)[-1].state == 'running'
    s.create.assert_called_once()
    s.delete.assert_not_called()


@pytest.mark.parametrize('committed', [True, False])
def test_uncertain_smg_claim_uses_server_record(pending_native_router, committed):
    s = pending_native_router
    report = s.client.model_instances.report_workloads
    send = report.side_effect

    def lost(**kwargs):
        if kwargs['report'].smg_create_attempt is None:
            return send(**kwargs)
        if committed:
            send(**kwargs)
        raise ReadTimeout('claim response lost')

    report.side_effect = lost
    _sync(s)
    s.create.assert_not_called()
    report.side_effect = send
    s.serve._model_instance_by_instance_id.clear()
    router = _sync(s)[-1]
    assert router.state == ('stopped' if committed else 'running')
    assert s.create.call_count == int(not committed)


@pytest.mark.parametrize('change', ['stop', 'engine'])
def test_smg_create_rechecks_authority_after_claim(pending_native_router, change):
    s = pending_native_router
    s.model.restart_on_error = False
    report = s.client.model_instances.report_workloads
    send = report.side_effect

    def changed(**kwargs):
        result = send(**kwargs)
        if kwargs['report'].smg_create_attempt is not None:
            workloads = s.instance.distributed_servers.workloads
            if change == 'stop':
                workloads[-1].component.stop_requested = True
            else:
                engine = next(w for w in workloads if w.name == 'engine-1')
                engine.component.ready = False
        return result

    report.side_effect = changed
    assert _sync(s)[-1].state == 'stopped'
    assert s.instance.distributed_servers.smg_create_attempt == 0
    s.create.assert_not_called()
    s.delete.assert_not_called()


@pytest.mark.parametrize('existing', [False, True])
def test_smg_create_requires_server_support(existing_pending_router, existing):
    s = existing_pending_router
    if not existing:
        s.runtime.pop()
    report = s.client.model_instances.report_workloads
    send = report.side_effect

    def unsupported(**kwargs):
        if kwargs['report'].smg_create_attempt is not None:
            raise InvalidException(
                "('body', 'smg_create_attempt'): Extra inputs are not permitted"
            )
        return send(**kwargs)

    report.side_effect = unsupported
    assert _sync(s)[-1].state == 'pending'
    s.create.assert_not_called()
    assert (
        sum(c.kwargs['report'].smg_create_attempt == 0 for c in report.call_args_list)
        == 1
    )
    assert any(
        'Upgrade the Server' in (c.kwargs['report'].state_message or '')
        for c in report.call_args_list
    ) == (not existing)
    report.side_effect = send
    assert _sync(s)[-1].state == ('pending' if existing else 'running')
    assert s.instance.distributed_servers.smg_create_attempt == 0
    assert s.create.call_count == int(not existing)


@pytest.mark.parametrize(
    'fence', ['attempt', 'stop', 'generation', 'drain', 'response_lost']
)
def test_late_native_router_create_preserves_engine(pending_native_router, fence):
    s = pending_native_router
    old_name = s.instance.distributed_servers.workloads[-1].name
    create = s.create.side_effect

    def late(plan):
        create(plan)
        current = s.instance.distributed_servers.workloads[-1]
        if fence == 'attempt':
            current.name = f'{s.instance.name}-r3-smg-a1'
            current.component.attempt = 1
        elif fence == 'stop':
            current.component.stop_requested = True
        elif fence == 'generation':
            s.instance.restart_count += 1
        elif fence == 'drain':
            s.instance.draining_since = datetime.now(timezone.utc)
        else:
            raise ReadTimeout('create response lost')

    s.create.side_effect = late
    _sync(s)
    assert s.create.call_count == 1
    assert old_name in [c.args[0] for c in s.delete.call_args_list]
    assert all(not c.args[0].startswith('engine') for c in s.delete.call_args_list)
    assert any(w.name == 'engine-1' for w in s.runtime)
    assert s.instance.id in s.serve._assigned_ports
