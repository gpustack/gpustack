"""Native sgl-router creation and recovery with a shared Engine API."""

from datetime import datetime, timezone

import pytest
from httpx import ReadTimeout

from gpustack.schemas.models import (
    ModelInstanceStateEnum,
    ModelInstanceWorkloadStateEnum,
    ModelPublic,
)
from tests.worker import test_serve_manager_lifecycle as lifecycle


# Use the same two-worker runtime and reporting API as managed SMG recovery.
manager = lifecycle.manager
managed = lifecycle.managed
smg = lifecycle.smg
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
def pending_native_router(native_smg):
    s = native_smg
    s.runtime[:] = [w for w in s.runtime if w.name.startswith('engine')]
    item = s.instance.distributed_servers.workloads[-1]
    item.state = ModelInstanceWorkloadStateEnum.PENDING
    item.component.ready = False
    s.instance.state = ModelInstanceStateEnum.STARTING
    s.serve._hold_managed_instance(s.instance)
    return s


def test_pending_native_router_waits_during_runtime_outage(pending_native_router):
    s = pending_native_router
    s.list.side_effect = RuntimeError('unavailable')
    router = _sync(s)[-1]
    s.create.assert_not_called()
    s.delete.assert_not_called()
    assert router.state == ModelInstanceWorkloadStateEnum.PENDING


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
