from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gpustack.api.exceptions import ConflictException
from gpustack.schemas.model_revisions import ModelRevision
from gpustack.schemas.models import (
    Model,
    ModelInstanceStateEnum,
    ModelStateEnum,
    PDRevisionState,
    PDRoleRollout,
)
from gpustack.server.pd import runtime as pd_runtime


def test_execution_revision_uses_current_generation_before_new_target():
    model = SimpleNamespace(
        pd_revision_state=PDRevisionState(running_revision_id=10, target_revision_id=11)
    )
    assert pd_runtime.execution_revision_id(model, []) == 11
    assert (
        pd_runtime.execution_revision_id(
            model, [SimpleNamespace(pd_revision_id=10)] * 2
        )
        == 10
    )
    assert (
        pd_runtime.execution_revision_id(model, [SimpleNamespace(pd_revision_id=None)])
        is None
    )
    with pytest.raises(ConflictException):
        pd_runtime.execution_revision_id(
            model,
            [SimpleNamespace(pd_revision_id=10), SimpleNamespace(pd_revision_id=11)],
        )


@pytest.mark.asyncio
async def test_runtime_projects_saved_role_and_source(monkeypatch):
    model = Model(
        id=1,
        name="qa",
        source="local_path",
        local_path="/new",
        cluster_id=2,
        owner_principal_id=5,
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )
    revision = ModelRevision(
        id=10,
        revision=3,
        model_id=1,
        spec={
            "source": "local_path",
            "local_path": "/old",
            "disaggregation": {"mode": "vllm-nixl"},
            "roles": [{"name": "prefill", "replicas": 1}],
        },
        plan={
            "mode": "vllm-nixl",
            "topology": "pd",
            "recipe_revision": 1,
            "router": "vLLM Router",
            "catalog_digest": "fixture",
            "mode_spec": {"name": "vllm-nixl", "roles": {"prefill": {}}},
            "roles": {
                "prefill": {
                    "backend": "vLLM",
                    "backend_version": "0.33.0",
                    "command_source": "image_entrypoint",
                    "image_name": "example/engine:v1",
                }
            },
        },
    )
    reader = AsyncMock(return_value=revision)
    monkeypatch.setattr(pd_runtime, "model_revision_by_id", reader)
    runtime = await pd_runtime.load_pd_execution_model(None, model, 10)
    reader.assert_awaited_once_with(None, 1, 10)
    assert runtime.id == 1
    assert runtime.cluster_id == 2
    assert runtime.local_path == "/old"
    assert runtime.roles[0].image_name == "example/engine:v1"
    assert model.local_path == "/new"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("saved_restart", "live_restart"), [(True, False), (False, True)]
)
async def test_runtime_propagates_live_restart_on_error(
    monkeypatch, saved_restart, live_restart
):
    model = Model(
        id=1,
        name="qa",
        source="local_path",
        local_path="/model",
        cluster_id=2,
        owner_principal_id=5,
        restart_on_error=live_restart,
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )
    revision = ModelRevision(
        id=10,
        revision=3,
        model_id=1,
        spec={
            "source": "local_path",
            "local_path": "/model",
            "restart_on_error": saved_restart,
            "disaggregation": {"mode": "vllm-nixl"},
            "roles": [{"name": "prefill", "replicas": 1}],
        },
        plan={
            "mode": "vllm-nixl",
            "topology": "pd",
            "recipe_revision": 1,
            "router": "vLLM Router",
            "catalog_digest": "fixture",
            "mode_spec": {"name": "vllm-nixl", "roles": {"prefill": {}}},
            "roles": {
                "prefill": {
                    "backend": "vLLM",
                    "backend_version": "0.33.0",
                    "command_source": "image_entrypoint",
                    "image_name": "example/engine:v1",
                }
            },
        },
    )
    monkeypatch.setattr(
        pd_runtime, "model_revision_by_id", AsyncMock(return_value=revision)
    )

    runtime = await pd_runtime.load_pd_execution_model(None, model, 10)
    assert runtime.restart_on_error is live_restart


def test_old_execution_cannot_launch_after_explicit_restart():
    model = SimpleNamespace(
        id=1,
        replicas=1,
        pd_revision_state=PDRevisionState(
            running_revision_id=10,
            target_revision_id=10,
            execution_id="retry",
        ),
    )
    old = SimpleNamespace(pd_revision_id=10, group_id="1-old", draining_since=None)
    candidate = SimpleNamespace(
        pd_revision_id=10, group_id="1-retry", draining_since=None
    )
    assert not pd_runtime.bound_member_may_launch(model, old)
    assert pd_runtime.bound_member_may_launch(model, candidate)
    old_in_flight = pd_runtime.pd_state_after_reconcile(
        model, [old], ModelStateEnum.RUNNING
    )
    assert old_in_flight == model.pd_revision_state
    restarting = pd_runtime.pd_state_after_reconcile(
        model, [candidate], ModelStateEnum.ERROR
    )
    assert restarting.running_revision_id is None
    assert restarting.target_revision_id == 10
    current = pd_runtime.pd_state_after_reconcile(
        model, [candidate], ModelStateEnum.RUNNING
    )
    assert current.running_revision_id == 10
    assert current.target_revision_id is None
    assert current.last_successful_revision_id == 10
    assert current.execution_id == "retry"


def test_pd_revision_state_ignores_legacy_extra_fields():
    state = PDRevisionState.model_validate(
        {
            "running_revision_id": 5,
            "legacy_review_required": True,
            "legacy_registration": {"status": "registered", "known": [], "missing": []},
        }
    )
    assert state == PDRevisionState(running_revision_id=5)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'condition',
    [
        'active',
        'wrong_worker',
        'old_round',
        'old_revision',
        'draining',
        'stopping',
        'running',
        'extra_fields',
    ],
)
async def test_conductor_startup_failure_is_bound_to_active_worker_and_revision(
    monkeypatch, condition
):
    from gpustack.api.exceptions import BadRequestException, ForbiddenException
    from gpustack.routes.model_instances import report_model_instance_workloads
    from gpustack.schemas.models import (
        DistributedServers,
        ModelInstance,
        ModelInstanceMemberReport,
    )
    from gpustack.schemas.principals import PrincipalType
    from gpustack.schemas.workers import Worker

    instance = ModelInstance(
        id=9,
        name='router-conductor',
        model_id=1,
        model_name='model',
        cluster_id=2,
        worker_id=3,
        group_id='1-current',
        role='kv-conductor',
        pd_revision_id=12,
        restart_count=4,
        state=ModelInstanceStateEnum.STARTING,
    )
    model = Model(
        id=instance.model_id,
        name='model',
        replicas=1,
        pd_revision_state=PDRevisionState(
            target_revision_id=13 if condition == 'old_revision' else 12,
            execution_id='current',
        ),
    )
    worker = SimpleNamespace(
        id=6 if condition == 'wrong_worker' else 3,
        system_principal_id=15,
        cluster_id=2,
        deleted_at=None,
    )
    principal = SimpleNamespace(kind=PrincipalType.SYSTEM, id=15, worker=worker)
    ctx = SimpleNamespace(user=principal)
    session = AsyncMock()
    monkeypatch.setattr(Worker, 'one_by_id', AsyncMock(return_value=worker))
    monkeypatch.setattr(Model, 'one_by_id', AsyncMock(return_value=model))
    lookup = AsyncMock(return_value=instance)
    monkeypatch.setattr(ModelInstance, 'one_by_id', lookup)
    monkeypatch.setattr(
        'gpustack.routes.model_instances.assert_resource_visible', lambda *a, **kw: None
    )
    persist = AsyncMock()
    monkeypatch.setattr(
        'gpustack.routes.model_instances._persist_instance_update', persist
    )

    if condition == 'draining':
        instance.draining_since = datetime.now(timezone.utc)
    if condition == 'stopping':
        instance.distributed_servers = DistributedServers(stop_requested=True)
    if condition == 'running':
        instance.state = ModelInstanceStateEnum.RUNNING
    report = ModelInstanceMemberReport(
        restart_count=3 if condition == 'old_round' else 4,
        state=ModelInstanceStateEnum.ERROR,
        state_message='CPU runtime failed',
        **({'backend_version': '1.0'} if condition == 'extra_fields' else {}),
    )
    if condition == 'active':
        assert (
            await report_model_instance_workloads(session, ctx, instance.id, report)
            is instance
        )
        persist.assert_awaited_once()
        service_arg, instance_arg, fields_arg = persist.await_args.args
        assert service_arg.session is session
        assert instance_arg is instance
        assert fields_arg == {
            'state': ModelInstanceStateEnum.ERROR,
            'state_message': 'CPU runtime failed',
        }
    else:
        exception = {
            'wrong_worker': ForbiddenException,
            'extra_fields': BadRequestException,
        }.get(condition, ConflictException)
        with pytest.raises(exception):
            await report_model_instance_workloads(session, ctx, instance.id, report)
        persist.assert_not_called()

    lookup.assert_awaited_once_with(session, instance.id, for_update=True, refresh=True)


def _rolling_model(**state):
    return SimpleNamespace(
        id=1,
        replicas=1,
        pd_revision_state=PDRevisionState(
            running_revision_id=10, execution_id="run", **state
        ),
    )


def _bound(id, role, revision, group="1-run"):
    return SimpleNamespace(
        id=id, role=role, pd_revision_id=revision, group_id=group, draining_since=None
    )


def test_a_role_restart_binds_only_its_roles_to_the_new_revision():
    rollout = PDRoleRollout(roles=["router"], revision_id=11, instance_ids=[3])
    model = _rolling_model(rollout=rollout)
    members = [_bound(1, "prefill", 10), _bound(3, "router", 10)]

    assert pd_runtime.execution_revision_id(model, members) == 11
    assert pd_runtime.role_revision_id(model, "router", 11) == 11
    assert pd_runtime.role_revision_id(model, "prefill", 11) == 10
    # The member being replaced serves until it is drained; its replacement
    # and the untouched role launch on their own revisions.
    assert all(pd_runtime.bound_member_may_launch(model, m) for m in members)
    assert pd_runtime.bound_member_may_launch(model, _bound(4, "router", 11))
    assert not pd_runtime.bound_member_may_launch(model, _bound(5, "prefill", 11))


def test_roles_keep_their_revisions_after_a_role_restart():
    model = _rolling_model(role_revisions={"prefill": 9, "decode": 9})
    model.pd_revision_state.running_revision_id = 11
    members = [_bound(1, "prefill", 9), _bound(4, "router", 11)]

    assert pd_runtime.execution_revision_id(model, members) == 11
    # The group's plan does not fall back while the restarted role has no member.
    assert pd_runtime.execution_revision_id(model, members[:1]) == 11
    assert all(pd_runtime.bound_member_may_launch(model, m) for m in members)
    assert pd_runtime.role_revision_id(model, "decode", 11) == 9
    assert not pd_runtime.bound_member_may_launch(model, _bound(5, "decode", 11))
    assert pd_runtime.referenced_revision_ids(model.pd_revision_state) == {9, 11}


def test_a_new_execution_supersedes_role_revisions():
    rollout = PDRoleRollout(roles=["router"], revision_id=11, instance_ids=[3])
    model = _rolling_model(
        target_revision_id=12, role_revisions={"prefill": 9}, rollout=rollout
    )
    assert pd_runtime.active_role_rollout(model) is None
    assert pd_runtime.role_revision_id(model, "prefill", 12) == 12
    assert not pd_runtime.bound_member_may_launch(model, _bound(3, "router", 10))
    # The superseded group still resolves to one plan while it stops.
    old = [_bound(1, "prefill", 9, "1-old"), _bound(3, "router", 10, "1-old")]
    assert pd_runtime.execution_revision_id(model, old) == 10

    promoted = pd_runtime.pd_state_after_reconcile(
        model, [_bound(6, "prefill", 12)], ModelStateEnum.RUNNING
    )
    assert promoted.running_revision_id == 12
    assert promoted.role_revisions == {} and promoted.rollout is None
