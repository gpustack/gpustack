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


@pytest.mark.parametrize(
    "changes, expected",
    [
        ({}, False),
        ({"replicas": 3, "autoscaling_policy": {"enabled": True}}, False),
        # What the scheduler works out for the selected GPUs and writes down.
        (
            {
                "gpu_selector": {"gpu_ids": ["w:cuda:0"], "gpus_per_replica": 1},
                "distributed_inference_across_workers": True,
            },
            False,
        ),
        (
            {"gpu_selector": {"gpu_ids": ["w:cuda:1"], "gpus_per_replica": 1}},
            True,
        ),
        ({"env": {"A": "2"}}, True),
        # Fields added by a newer release at their default value do not mark
        # unmodified members as stale.
        ({"request_priority_mode": "OFF"}, False),
        ({"placement_strategy": "spread"}, False),
        ({"future_optional_field": None}, False),
        # Non-default values on newly present fields still require a restart.
        ({"request_priority_mode": "ON"}, True),
        ({"future_optional_field": "custom"}, True),
    ],
)
def test_only_a_revision_that_starts_members_differently_needs_a_restart(
    changes, expected
):
    spec = {
        "replicas": 1,
        "env": None,
        "gpu_selector": {"gpu_ids": ["w:cuda:0"], "gpus_per_replica": None},
        "distributed_inference_across_workers": False,
    }
    active = ModelRevision(id=1, model_id=1, revision=1, spec=spec, plan={"a": 1})
    latest = ModelRevision(
        id=2, model_id=1, revision=2, spec={**spec, **changes}, plan={"a": 1}
    )

    assert pd_runtime.needs_restart(active, latest) is expected
    assert pd_runtime.needs_restart(active, active) is False
    latest.plan = {"a": 2}
    assert pd_runtime.needs_restart(active, latest) is True


def test_restart_is_required_without_a_comparable_execution_plan():
    active = ModelRevision(id=1, model_id=1, revision=1, spec={}, plan={"a": 1})
    latest = ModelRevision(id=2, model_id=1, revision=2, spec={}, plan=None)
    assert pd_runtime.needs_restart(active, None)
    assert pd_runtime.needs_restart(active, latest)
    latest.plan = active.plan
    assert pd_runtime.needs_restart(None, latest)


@pytest.mark.parametrize(
    "active_roles, latest_roles, active_plan, latest_plan, expected",
    [
        # New optional role field at None default does not trigger restart.
        (
            [{"name": "prefill", "env": None}],
            [{"name": "prefill", "env": None, "default_suppressions": None}],
            {"mode": "pd", "roles": {"prefill": {"backend": "vllm"}}},
            {"mode": "pd", "roles": {"prefill": {"backend": "vllm"}}},
            False,
        ),
        # Explicit empty volume_mounts override on a role differs from omitted None.
        (
            [{"name": "prefill", "env": None}],
            [{"name": "prefill", "env": None, "volume_mounts": []}],
            {"mode": "pd", "roles": {"prefill": {"backend": "vllm"}}},
            {"mode": "pd", "roles": {"prefill": {"backend": "vllm"}}},
            True,
        ),
        # Plan fields added at schema defaults do not trigger restart.
        (
            [{"name": "prefill", "env": None}],
            [{"name": "prefill", "env": None}],
            {"mode": "pd", "roles": {"prefill": {"backend": "vllm"}}},
            {
                "mode": "pd",
                "vendor": None,
                "features": [],
                "roles": {
                    "prefill": {"backend": "vllm", "backend_frameworks": []},
                },
            },
            False,
        ),
        # Plan field added with a non-default value does trigger restart.
        (
            [{"name": "prefill", "env": None}],
            [{"name": "prefill", "env": None}],
            {"mode": "pd", "roles": {"prefill": {"backend": "vllm"}}},
            {
                "mode": "pd",
                "features": ["nixl"],
                "roles": {"prefill": {"backend": "vllm"}},
            },
            True,
        ),
    ],
)
def test_needs_restart_ignores_default_fields_in_nested_roles_and_plan(
    active_roles, latest_roles, active_plan, latest_plan, expected
):
    base_spec = {"replicas": 1, "env": None}
    active = ModelRevision(
        id=1,
        model_id=1,
        revision=1,
        spec={**base_spec, "roles": active_roles},
        plan=active_plan,
    )
    latest = ModelRevision(
        id=2,
        model_id=1,
        revision=2,
        spec={**base_spec, "roles": latest_roles},
        plan=latest_plan,
    )
    assert pd_runtime.needs_restart(active, latest) is expected


@pytest.mark.parametrize(
    "active_spec, latest_spec, expected",
    [
        # Deployment extended_kv_cache: ram_ratio 1.2 -> None requires restart.
        (
            {
                "replicas": 1,
                "extended_kv_cache": {
                    "enabled": True,
                    "mode": "local",
                    "ram_ratio": 1.2,
                },
            },
            {
                "replicas": 1,
                "extended_kv_cache": {
                    "enabled": True,
                    "mode": "local",
                    "ram_ratio": None,
                },
            },
            True,
        ),
        # Deployment extended_kv_cache: ram_ratio None -> 1.2 requires restart.
        (
            {
                "replicas": 1,
                "extended_kv_cache": {
                    "enabled": True,
                    "mode": "local",
                    "ram_ratio": None,
                },
            },
            {
                "replicas": 1,
                "extended_kv_cache": {
                    "enabled": True,
                    "mode": "local",
                    "ram_ratio": 1.2,
                },
            },
            True,
        ),
        # Role extended_kv_cache: ram_ratio 1.2 -> None requires restart.
        (
            {
                "replicas": 1,
                "roles": [
                    {
                        "name": "prefill",
                        "extended_kv_cache": {
                            "enabled": True,
                            "mode": "local",
                            "ram_ratio": 1.2,
                        },
                    }
                ],
            },
            {
                "replicas": 1,
                "roles": [
                    {
                        "name": "prefill",
                        "extended_kv_cache": {
                            "enabled": True,
                            "mode": "local",
                            "ram_ratio": None,
                        },
                    }
                ],
            },
            True,
        ),
        # Role extended_kv_cache: ram_ratio None -> 1.2 requires restart.
        (
            {
                "replicas": 1,
                "roles": [
                    {
                        "name": "prefill",
                        "extended_kv_cache": {
                            "enabled": True,
                            "mode": "local",
                            "ram_ratio": None,
                        },
                    }
                ],
            },
            {
                "replicas": 1,
                "roles": [
                    {
                        "name": "prefill",
                        "extended_kv_cache": {
                            "enabled": True,
                            "mode": "local",
                            "ram_ratio": 1.2,
                        },
                    }
                ],
            },
            True,
        ),
        # Deployment speculative_config: field cleared to None requires restart.
        (
            {
                "replicas": 1,
                "speculative_config": {
                    "enabled": True,
                    "algorithm": "eagle3",
                    "num_draft_tokens": 4,
                },
            },
            {
                "replicas": 1,
                "speculative_config": {
                    "enabled": True,
                    "algorithm": "eagle3",
                    "num_draft_tokens": None,
                },
            },
            True,
        ),
        # Role speculative_config: field added from None requires restart.
        (
            {
                "replicas": 1,
                "roles": [
                    {
                        "name": "decode",
                        "speculative_config": {
                            "enabled": True,
                            "algorithm": "eagle3",
                            "num_draft_tokens": None,
                        },
                    }
                ],
            },
            {
                "replicas": 1,
                "roles": [
                    {
                        "name": "decode",
                        "speculative_config": {
                            "enabled": True,
                            "algorithm": "eagle3",
                            "num_draft_tokens": 4,
                        },
                    }
                ],
            },
            True,
        ),
        # Unchanged enabled extended_kv_cache with ram_ratio=None stays non-stale.
        (
            {
                "replicas": 1,
                "extended_kv_cache": {
                    "enabled": True,
                    "mode": "local",
                    "ram_ratio": None,
                },
            },
            {
                "replicas": 2,
                "extended_kv_cache": {
                    "enabled": True,
                    "mode": "local",
                    "ram_ratio": None,
                },
            },
            False,
        ),
    ],
)
def test_needs_restart_detects_switched_field_none_vs_default(
    active_spec, latest_spec, expected
):
    plan = {"mode": "pd", "roles": {"prefill": {"backend": "vllm"}}}
    active = ModelRevision(id=1, model_id=1, revision=1, spec=active_spec, plan=plan)
    latest = ModelRevision(id=2, model_id=1, revision=2, spec=latest_spec, plan=plan)
    assert pd_runtime.needs_restart(active, latest) is expected
