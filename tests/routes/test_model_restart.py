"""The group restart endpoint.

`POST /v2/models/{id}/restart` exists because "restart" had no backend at all —
the whole API had zero restart routes, and restarting in practice meant
deleting an instance and letting replica convergence rebuild it. For a group
that sequence is a correctness bug rather than an inconvenience: between the
two deletes there is a new-generation prefill paired with an old-generation
decode, and the engines accept that pairing. A `max_model_len` mismatch
handshakes, transfers, and only surfaces on a long prompt — after prefill has
already been paid for.

So the properties pinned here are the ones that make that window impossible:
the whole generation goes down together, part of it is replaced only when the
saved revisions prove no mismatched pair can form, and a restart already in
flight is refused rather than restarted again.
"""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gpustack import envs
from gpustack.api.exceptions import (
    BadRequestException,
    ConflictException,
    ForbiddenException,
    InternalServerErrorException,
)
from gpustack.routes.models import (
    _restart_after_save,
    _restart_in_flight,
    restart_model,
)
from gpustack.schemas.model_revisions import ModelRevision
from gpustack.schemas.models import (
    DistributedServers,
    Model,
    ModelInstance,
    ModelInstanceStateEnum,
    ModelRestartRequest,
    PDRevisionState,
    PDRoleRollout,
    RoleSpec,
    SourceEnum,
)
from gpustack.server.pd.role_restart import RestartScope

TARGET = "sha1:current"


def _model(roles=None) -> Model:
    return Model(
        id=1,
        name="m",
        replicas=1,
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/repo",
        owner_principal_id=1,
        cluster_id=1,
        roles=roles,
    )


def _pd_roles():
    return [
        RoleSpec(name="prefill", replicas=1),
        RoleSpec(name="decode", replicas=1),
        RoleSpec(name="router", replicas=1, cpu_only=True),
    ]


def _instance(id, role=None, spec_digest=TARGET) -> ModelInstance:
    return ModelInstance(
        id=id,
        name=f"m-{id}",
        model_id=1,
        model_name="m",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/repo",
        state=ModelInstanceStateEnum.RUNNING,
        role=role,
        spec_digest=spec_digest,
    )


async def _restart(model, instances, roles=None):
    deleted = []

    async def _batch_delete(rows):
        deleted.extend(rows)
        return [r.name for r in rows]

    async def _update(row, source=None, **kwargs):
        # The endpoint marks the guard through the service. Applied to the row
        # rather than recorded, so a test can restart the same model twice and
        # see the second call meet the mark the first one left.
        for key, value in (source or {}).items():
            setattr(row, key, value)

    service = MagicMock(return_value=SimpleNamespace(batch_delete=_batch_delete))

    async def _stop_instances(row, rows, source=None):
        await _update(row, source)
        for instance in rows:
            instance.draining_since = instance.draining_since or datetime.now(
                timezone.utc
            )

    model_service = MagicMock(
        return_value=SimpleNamespace(update=_update, stop_instances=_stop_instances)
    )
    with (
        patch("gpustack.routes.models.Model.one_by_id", AsyncMock(return_value=model)),
        patch("gpustack.routes.models.assert_resource_visible", MagicMock()),
        patch(
            "gpustack.routes.models.model_spec_digest",
            AsyncMock(return_value=TARGET),
        ),
        patch(
            "gpustack.routes.models.ModelInstance.all_by_fields",
            AsyncMock(return_value=instances),
        ),
        patch("gpustack.routes.models.ModelInstanceService", service),
        patch("gpustack.routes.models.ModelService", model_service),
    ):
        from fastapi import Response

        response = Response(status_code=200)
        result = await restart_model(
            MagicMock(),
            MagicMock(),
            1,
            response,
            ModelRestartRequest(roles=roles) if roles else None,
        )
        assert response.status_code == (202 if result.restarted else 200)
    return result, deleted


@pytest.mark.asyncio
@pytest.mark.parametrize("pd", [False, True])
async def test_restart_only_waits_for_physical_stop_for_pd(pd):
    model = _model(roles=_pd_roles() if pd else None)
    instances = [
        _instance(1, role="prefill" if pd else None),
        _instance(2, role="decode" if pd else None),
    ]
    instances[0].distributed_servers = DistributedServers(workloads=[])
    result, deleted = await _restart(model, instances)
    assert result.restarted is True
    assert result.completed is False
    assert result.deleted_instances == ([] if pd else [i.name for i in instances])
    assert deleted == ([] if pd else instances)
    assert model.restarting_since is not None
    assert all((instance.draining_since is not None) == pd for instance in instances)
    if pd:
        assert "stop" in result.message.lower()


@pytest.mark.asyncio
async def test_managed_stop_guard_does_not_expire():
    model = _model()
    model.restarting_since = datetime.now(timezone.utc) - timedelta(days=1)
    instance = _instance(1)
    instance.draining_since = model.restarting_since
    instance.distributed_servers = DistributedServers(workloads=[])
    with pytest.raises(ConflictException):
        await _restart(model, [instance])


@pytest.mark.asyncio
async def test_restart_pins_saved_revision_in_same_write_as_stop_requests():
    from gpustack.server.controllers import _generation_group_id

    model = _model(roles=_pd_roles())
    model.pd_revision_state = PDRevisionState(
        running_revision_id=12, last_successful_revision_id=12, execution_id="first"
    )
    revision = ModelRevision(id=13, model_id=model.id, revision=13, spec={}, plan={})
    instance = _instance(1, role="prefill")
    instance.group_id = _generation_group_id(model, TARGET)
    instance.distributed_servers = DistributedServers(workloads=[])

    with patch(
        "gpustack.routes.models.latest_revision", AsyncMock(return_value=revision)
    ):
        result, deleted = await _restart(model, [instance])

    assert result.phase == "restarting" and not deleted
    assert instance.draining_since is not None
    assert model.pd_revision_state.target_revision_id == 13
    assert model.pd_revision_state.running_revision_id == 12
    assert model.pd_revision_state.last_successful_revision_id == 12
    assert _generation_group_id(model, TARGET) != instance.group_id


@pytest.mark.asyncio
@pytest.mark.parametrize("managed", [False, True])
async def test_restart_after_saving_a_plan_uses_the_member_stop_policy(managed):
    model = _model(roles=_pd_roles())
    model.pd_revision_state = PDRevisionState(
        running_revision_id=12, last_successful_revision_id=12, execution_id="first"
    )
    saved = ModelRevision(id=13, model_id=model.id, revision=13, spec={}, plan={})
    instance = _instance(1, role="prefill")
    instance.group_id = "1-first"
    instance.pd_revision_id = 12
    if managed:
        instance.distributed_servers = DistributedServers(workloads=[])
    session = MagicMock()
    models = SimpleNamespace(update=AsyncMock(), stop_instances=AsyncMock())
    members = SimpleNamespace(batch_delete=AsyncMock(return_value=[instance.name]))
    with (
        patch(
            "gpustack.routes.models.ModelInstance.all_by_field",
            AsyncMock(return_value=[instance]),
        ),
        patch("gpustack.routes.models.ModelService", return_value=models),
        patch("gpustack.routes.models.ModelInstanceService", return_value=members),
    ):
        await _restart_after_save(session, model, saved)

    if managed:
        models.update.assert_not_awaited()
        members.batch_delete.assert_not_awaited()
        row, instances, fields = models.stop_instances.await_args.args
        assert row is model and instances == [instance]
    else:
        models.stop_instances.assert_not_awaited()
        members.batch_delete.assert_awaited_once_with([instance])
        row, fields = models.update.await_args.args
        assert row is model
        assert models.update.await_args.kwargs == {"auto_commit": False}
    state = fields["pd_revision_state"]
    assert state.target_revision_id == 13
    assert state.running_revision_id == 12
    assert state.execution_id != "first"


@pytest.mark.asyncio
@pytest.mark.parametrize("running", [False, True])
async def test_restart_after_saving_a_plain_revision_retires_its_instances(running):
    model = _model()
    saved = ModelRevision(id=13, model_id=model.id, revision=13, spec={})
    instance = _instance(1)
    session = MagicMock(commit=AsyncMock())
    models = SimpleNamespace(update=AsyncMock(), stop_instances=AsyncMock())
    members = SimpleNamespace(batch_delete=AsyncMock(return_value=[instance.name]))
    with (
        patch(
            "gpustack.routes.models.ModelInstance.all_by_field",
            AsyncMock(return_value=[instance] if running else []),
        ),
        patch("gpustack.routes.models.ModelService", return_value=models),
        patch("gpustack.routes.models.ModelInstanceService", return_value=members),
    ):
        await _restart_after_save(session, model, saved)

    models.stop_instances.assert_not_awaited()
    if running:
        row, fields = models.update.await_args.args
        assert row is model and set(fields) == {"restarting_since"}
        members.batch_delete.assert_awaited_once_with([instance])
        session.commit.assert_not_awaited()
    else:
        models.update.assert_not_awaited()
        members.batch_delete.assert_not_awaited()
        session.commit.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("saved_fix", [False, True])
async def test_retry_of_empty_pd_group_applies_the_latest_saved_revision(saved_fix):
    model = _model(roles=_pd_roles())
    model.pd_revision_state = PDRevisionState(
        target_revision_id=13, last_successful_revision_id=12, execution_id="failed"
    )
    newest = 14 if saved_fix else 13
    revision = ModelRevision(
        id=newest, model_id=model.id, revision=newest, spec={}, plan={}
    )
    latest = AsyncMock(return_value=revision)

    with patch("gpustack.routes.models.latest_revision", latest):
        result, deleted = await _restart(model, [])

    assert result.phase == "restarting" and not deleted
    assert model.pd_revision_state.execution_id != "failed"
    assert model.pd_revision_state.target_revision_id == newest
    assert model.pd_revision_state.last_successful_revision_id == 12
    assert latest.await_args.args[1:] == (model.id,)


@pytest.mark.asyncio
async def test_restart_rebuilds_unbound_v23_pd_deployment_without_preview():
    model = _model(roles=_pd_roles())
    model.pd_revision_state = None
    instance = _instance(1, role="prefill")
    instance.distributed_servers = DistributedServers(workloads=[])

    result, _ = await _restart(model, [instance])

    assert result.restarted is True
    assert instance.draining_since is not None
    assert model.restarting_since is not None
    assert model.pd_revision_state is None


@pytest.mark.asyncio
async def test_a_model_pending_deletion_cannot_accept_restart():
    model = _model()
    model.deleted_at = datetime.now(timezone.utc)
    with pytest.raises(ConflictException):
        await _restart(model, [_instance(1)])


@pytest.mark.asyncio
async def test_a_stale_group_goes_down_whole():
    """All of it, in one batch. Deleting members one at a time is exactly how
    the cross-generation window is produced."""
    members = [
        _instance(1, role="prefill", spec_digest="sha1:old"),
        _instance(2, role="decode", spec_digest="sha1:old"),
        _instance(3, role="router", spec_digest="sha1:old"),
    ]
    result, deleted = await _restart(_model(roles=_pd_roles()), members)

    assert result.restarted is True
    assert result.spec_digest == TARGET
    assert len(deleted) == 3
    assert {i.role for i in deleted} == {"prefill", "decode", "router"}


@pytest.mark.asyncio
async def test_rebuilding_is_left_to_replica_convergence():
    """Convergence is the one place that knows a group forms its GPU roles
    atomically and holds the router back until they run. Recreating here would
    be a second implementation of the rule that matters most."""
    members = [_instance(1, role="prefill", spec_digest="sha1:old")]
    result, _ = await _restart(_model(roles=_pd_roles()), members)

    assert result.deleted_instances == ["m-1"]
    assert "re-form" in result.message


@pytest.mark.asyncio
async def test_a_group_already_on_the_current_spec_is_still_rebuilt():
    """This asserted the opposite until the endpoint stopped short-circuiting
    on a converged group.

    Two reasons it flipped. The word on the menu is "restart", and the state an
    operator reaches for it in — a process wedged behind a socket while the
    control plane still calls it RUNNING — is exactly the one a digest
    comparison cannot see. And only a group's members carry a `spec_digest` at
    all, so the short-circuit made the same button rebuild a role-less
    deployment while doing nothing to a PD group on its current spec."""
    members = [
        _instance(1, role="prefill"),
        _instance(2, role="decode"),
        _instance(3, role="router"),
    ]
    result, deleted = await _restart(_model(roles=_pd_roles()), members)

    assert result.restarted is True
    assert sorted(result.deleted_instances) == ["m-1", "m-2", "m-3"]


# --- the guard against a second teardown ----------------------------------- #


@pytest.mark.asyncio
async def test_a_restart_records_that_one_is_in_flight():
    """The fact has to be written down, because it cannot be read back off the
    rows: the teardown is synchronous and the reconcile rebuilds from the same
    target digest, so there is no moment when the table shows two
    generations."""
    model = _model(roles=_pd_roles())
    assert model.restarting_since is None

    await _restart(model, [_instance(1, role="prefill")])

    assert model.restarting_since is not None


@pytest.mark.asyncio
async def test_a_second_click_while_the_replacements_are_starting_is_refused():
    """The regression this guard exists for, measured on a live group: a
    second restart 4.5s after the first returned 200 and deleted the three
    replacements the first one had just created, costing the group another full
    startup with nothing in the UI to say why it was back at pending.

    The replacements are ordinary members carrying the target digest, which is
    why the digest comparison this replaces could never see them."""
    model = _model(roles=_pd_roles())
    await _restart(model, [_instance(1, role="prefill"), _instance(2, role="decode")])

    replacements = [_instance(3, role="prefill"), _instance(4, role="decode")]
    replacements[0].state = ModelInstanceStateEnum.STARTING
    with pytest.raises(ConflictException):
        await _restart(model, replacements)


@pytest.mark.asyncio
async def test_a_stale_guard_lapses_rather_than_wedging_the_button():
    """A group that never converges is exactly the one an operator needs to
    restart again. A guard with no expiry would answer 409 to them forever."""
    model = _model(roles=_pd_roles())
    model.restarting_since = datetime.now(timezone.utc) - timedelta(
        seconds=envs.RESTART_IN_FLIGHT_LAPSE_SECONDS + 1
    )

    result, deleted = await _restart(model, [_instance(1, role="prefill")])

    assert result.restarted is True
    assert len(deleted) == 1


@pytest.mark.asyncio
async def test_mixed_digests_alone_do_not_refuse_anything():
    """The old guard's whole condition, now inert. Kept as a test because the
    shape is tempting to reintroduce: it reads like "mid-replacement" and is
    not, and a group that somehow does hold two generations is the one most in
    need of the restart that would collapse them into one."""
    members = [
        _instance(1, role="prefill", spec_digest=TARGET),
        _instance(2, role="decode", spec_digest="sha1:old"),
    ]
    result, deleted = await _restart(_model(roles=_pd_roles()), members)

    assert result.restarted is True
    assert len(deleted) == 2


def test_the_guard_reads_naive_and_aware_timestamps_alike():
    """`UTCDateTime` hands back an aware value; a row that reached memory
    without passing through the column is naive. Subtracting the wrong one
    raises, and a TypeError here is a 500 on the restart button."""
    model = _model()
    for since in (
        datetime.now(timezone.utc),
        datetime.now(timezone.utc).replace(tzinfo=None),
    ):
        model.restarting_since = since
        assert _restart_in_flight(model) is True


@pytest.mark.asyncio
async def test_a_model_with_no_instances_reports_nothing_to_do():
    result, deleted = await _restart(_model(roles=_pd_roles()), [])

    assert result.restarted is False
    assert result.completed is True
    assert deleted == []
    assert result.spec_digest == TARGET


@pytest.mark.asyncio
async def test_a_role_less_model_restarts_the_same_way():
    """The mechanism is identical, so refusing here would be an arbitrary
    restriction — and the same "edited the config, nothing happened" problem
    exists for a single-instance model."""
    members = [_instance(1, spec_digest="sha1:old")]
    result, deleted = await _restart(_model(), members)

    assert result.restarted is True
    assert len(deleted) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize('family_retained', [False, True])
async def test_independent_sglang_restart_rechecks_family_after_stop(
    monkeypatch, family_retained
):
    from gpustack.schemas.inference_backend import InferenceBackend
    from gpustack.schemas.models import (
        BackendEnum,
        ModelInstanceWorkload,
        ModelInstanceWorkloadStateEnum,
        PortBand,
        ROUTER_DEFAULT_MEMORY,
        ComputedResourceClaim,
    )
    from gpustack.server import controllers
    from gpustack.server.services import ModelInstanceService

    model = _model()
    model.backend = 'vendor-sglang'
    model.backend_parameters = ['--dp=2']
    model.restart_on_error = True
    instance = _instance(1)
    instance.backend = model.backend
    instance.port = 40000
    instance.ports = [40000, 40001, 40002]
    instance.named_ports = {'_sglang_engine_api': PortBand(base=40000)}
    instance.computed_resource_claim = ComputedResourceClaim(
        ram=ROUTER_DEFAULT_MEMORY + 1024
    )
    workloads = [
        ModelInstanceWorkload(
            name='engine',
            worker_id=1,
            state=ModelInstanceWorkloadStateEnum.STOPPED,
            component={'kind': 'sglang_engine', 'api_port': 40000, 'dp_size': 2},
        ),
        ModelInstanceWorkload(
            name='smg',
            worker_id=1,
            state=ModelInstanceWorkloadStateEnum.RUNNING,
            component={'kind': 'sglang_smg', 'api_port': 40001, 'metrics_port': 40002},
        ),
    ]
    instance.distributed_servers = DistributedServers(workloads=workloads)
    lookup = AsyncMock(return_value=model)
    monkeypatch.setattr(Model, 'one_by_id', lookup)
    monkeypatch.setattr(
        controllers, 'model_spec_digest', AsyncMock(return_value=instance.spec_digest)
    )
    monkeypatch.setattr(
        InferenceBackend,
        'one_by_fields',
        AsyncMock(
            side_effect=lambda _, fields: (
                InferenceBackend(
                    backend_name=model.backend,
                    backend_family=BackendEnum.SGLANG if family_retained else None,
                )
                if fields['owner_principal_id'] == model.owner_principal_id
                else None
            )
        ),
    )
    service = ModelInstanceService(MagicMock())
    assert await service._managed_restart(instance, workloads) == ({}, None)
    lookup.assert_not_awaited()

    workloads[1].state = ModelInstanceWorkloadStateEnum.STOPPED
    source, delay = await service._managed_restart(instance, workloads)
    assert delay is None
    assert source['restart_count'] == 1
    assert source['spec_digest'] == instance.spec_digest
    assert 'backend' not in source
    if family_retained:
        assert source['distributed_servers'].workloads == []
        assert 'named_ports' not in source
    else:
        assert source['distributed_servers'].workloads is None
        assert source['distributed_servers'].orchestration_mode == 'legacy'
        assert source['port'] is source['ports'] is source['named_ports'] is None
        assert source['computed_resource_claim'].ram == 1024


def _running_group(rollout=None):
    model = _model(roles=_pd_roles())
    model.pd_revision_state = PDRevisionState(
        running_revision_id=12, execution_id="run", rollout=rollout
    )
    members = [
        _instance(i, role=role)
        for i, role in enumerate(("prefill", "prefill", "decode", "router"), start=1)
    ]
    for member in members:
        member.group_id, member.pd_revision_id = "1-run", 12
    return model, members


async def _restart_roles(model, members, roles, scope=None, static=None):
    revision = ModelRevision(id=13, model_id=model.id, revision=13, spec={}, plan={})
    with (
        patch(
            "gpustack.routes.models.latest_revision", AsyncMock(return_value=revision)
        ),
        patch(
            "gpustack.routes.models.bound_restart_scope",
            AsyncMock(return_value=scope or RestartScope()),
        ),
        patch(
            "gpustack.routes.models.independent_restart_reason",
            AsyncMock(return_value=static),
        ),
    ):
        return await _restart(model, members, roles)


@pytest.mark.asyncio
async def test_a_role_restart_records_its_members_and_stops_nothing():
    """The other roles keep serving, so the request only names who is replaced
    and on which revision. Replica convergence does the replacing."""
    model, members = _running_group()
    members[1].draining_since = datetime.now(timezone.utc)

    result, deleted = await _restart_roles(
        model, members, ["router", "prefill"], RestartScope(roles=frozenset({"router"}))
    )

    state = model.pd_revision_state
    assert result.restarted is True and not deleted
    assert state.rollout == PDRoleRollout(
        roles=["prefill", "router"], revision_id=13, instance_ids=[1, 4]
    )
    assert (state.running_revision_id, state.execution_id) == (12, "run")
    assert state.target_revision_id is None and model.restarting_since is None
    assert members[0].draining_since is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "roles,scope,static,error",
    [
        (["encoder"], None, None, BadRequestException),
        (["router"], RestartScope(reason="Shared settings changed."), None, None),
        (["router"], RestartScope(roles=frozenset({"prefill"})), None, None),
        (["decode"], None, "The router is static.", None),
    ],
)
async def test_a_role_restart_is_refused_when_more_than_its_roles_changed(
    roles, scope, static, error
):
    model, members = _running_group()
    with pytest.raises(error or ConflictException):
        await _restart_roles(model, members, roles, scope, static)
    assert model.pd_revision_state.rollout is None


@pytest.mark.asyncio
@pytest.mark.parametrize("blocker", ["target", "stopped", "unbound", "role restart"])
async def test_a_role_restart_needs_a_settled_running_group(blocker):
    model, members = _running_group(
        PDRoleRollout(roles=["prefill"], revision_id=12, instance_ids=[1, 2])
        if blocker == "role restart"
        else None
    )
    if blocker == "target":
        model.pd_revision_state.target_revision_id = 13
    elif blocker == "stopped":
        model.replicas = 0
    elif blocker == "unbound":
        model.pd_revision_state = None
    with pytest.raises(ConflictException):
        await _restart_roles(model, members, ["router"])


@pytest.mark.parametrize('action', ['idle', 'restarting', 'stopping'])
@pytest.mark.parametrize('error', [False, True])
def test_model_operation_markers_preserve_serving_state(action, error):
    from gpustack.schemas.models import ModelPublic, ModelStateEnum

    model = _model()
    model.created_at = model.updated_at = datetime.now(timezone.utc)
    if action == 'restarting':
        model.restarting_since = datetime.now(timezone.utc)
    if action == 'stopping':
        model.deleted_at = datetime.now(timezone.utc)
    if error:
        model.state = ModelStateEnum.ERROR
    public = ModelPublic.model_validate(model)
    restored = ModelPublic.model_validate_json(public.model_dump_json())
    for snapshot in (public, restored):
        assert snapshot.state == model.state
        assert snapshot.restarting_since == model.restarting_since
        assert snapshot.deleted_at == model.deleted_at
        assert 'lifecycle' not in snapshot.model_dump()
    assert 'lifecycle' not in ModelPublic.model_json_schema()['properties']


@pytest.mark.asyncio
@pytest.mark.parametrize('pd', [False, True])
async def test_error_model_restart_progress_survives_get_and_watch(monkeypatch, pd):
    from gpustack.routes import models
    from gpustack.schemas.models import ModelPublic, ModelStateEnum
    from gpustack.server.bus import Event, EventType

    model = _model(roles=_pd_roles() if pd else None)
    model.created_at = model.updated_at = datetime.now(timezone.utc)
    model.state, model.state_message = ModelStateEnum.ERROR, 'Engine failed'
    instance = _instance(1, role='prefill' if pd else None)
    instance.distributed_servers = DistributedServers(workloads=[])

    result, _ = await _restart(model, [instance])

    assert result.accepted is True and result.completed is False
    assert result.phase == 'restarting'
    monkeypatch.setattr(models.Model, 'one_by_id', AsyncMock(return_value=model))
    monkeypatch.setattr(models, 'assert_resource_visible', lambda *_a, **_kw: None)
    monkeypatch.setattr(models, 'model_members_stale', AsyncMock(return_value=False))
    monkeypatch.setattr(models, 'is_lora_list_stale', lambda _: False)
    public = await models.get_model(MagicMock(), MagicMock(), model.id)
    event = Event(type=EventType.UPDATED, data=public)
    watched = ModelPublic.model_validate_json(event.data.model_dump_json())
    for snapshot in (public, watched):
        assert snapshot.restarting_since == model.restarting_since
        assert snapshot.restarting_since is not None
        assert snapshot.state == ModelStateEnum.ERROR
        assert snapshot.state_message == 'Engine failed'


@pytest.mark.asyncio
@pytest.mark.parametrize('completed', [False, True])
@pytest.mark.parametrize('error', [False, True])
async def test_model_delete_retains_null_body_and_status(monkeypatch, completed, error):
    import httpx
    from fastapi import FastAPI
    from gpustack.routes import models
    from gpustack.schemas.models import (
        ModelPublic,
        ModelStateEnum,
    )
    from gpustack.server.deps import get_session, get_tenant_context
    from gpustack.server.bus import Event, EventType

    model = _model()
    model.created_at = model.updated_at = datetime.now(timezone.utc)
    if error:
        model.state = ModelStateEnum.ERROR

    async def remove_model(row):
        if not completed:
            row.deleted_at = datetime.now(timezone.utc)
        return completed

    remove = AsyncMock(side_effect=remove_model)
    monkeypatch.setattr(models.Model, 'one_by_id', AsyncMock(return_value=model))
    monkeypatch.setattr(models, 'model_members_stale', AsyncMock(return_value=False))
    monkeypatch.setattr(models, 'is_lora_list_stale', lambda _: False)
    monkeypatch.setattr(models, 'assert_resource_visible', lambda *_a, **_kw: None)
    monkeypatch.setattr(
        models, 'ModelService', lambda _: SimpleNamespace(delete=remove)
    )
    app = FastAPI()
    app.include_router(models.router, prefix='/models')
    app.dependency_overrides[get_session] = lambda: MagicMock()
    app.dependency_overrides[get_tenant_context] = lambda: MagicMock()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url='http://test'
    ) as client:
        response = await client.delete('/models/1')
        if not completed:
            observed = await client.get('/models/1')
            assert observed.status_code == 200
            public = ModelPublic.model_validate(observed.json())
            assert public.deleted_at == model.deleted_at
            assert public.deleted_at is not None
            assert public.state == model.state
            event = Event(type=EventType.UPDATED, data=public)
            watched = ModelPublic.model_validate_json(event.data.model_dump_json())
            assert watched.deleted_at == public.deleted_at
            assert watched.state == model.state
    assert response.status_code == (200 if completed else 202)
    assert response.json() is None
    schema = app.openapi()['paths']['/models/{id}']['delete']
    assert set(schema['responses']) >= {'200', '202'}
    assert 'ModelLifecycleResult' not in str(schema)
    remove.assert_awaited_once()


# --- a member that is not running anything --------------------------------- #


@pytest.mark.asyncio
async def test_a_group_with_a_failed_member_is_restarted():
    """Reporting "already run the current configuration" to someone whose
    group is half down is not merely unhelpful, it is untrue: a member in
    ERROR is not running that configuration, it is not running anything. And
    it left the one operation they reached for with nothing to do."""
    model = _model()
    instances = [
        _instance(1, spec_digest=TARGET),
        _instance(2, spec_digest=TARGET),
    ]
    instances[1].state = ModelInstanceStateEnum.ERROR

    result, deleted = await _restart(model, instances)

    assert result.restarted is True
    assert len(deleted) == 2
    # Named, because the reason it failed is usually still there and a bare
    # "restarted" invites an immediate retry of the same failure.
    assert instances[1].name in result.message
    assert "check its log" in result.message


@pytest.mark.asyncio
async def test_a_healthy_group_is_rebuilt_without_the_failure_wording():
    """A healthy group restarts too, but must not be handed the sentence
    written for a group with a dead member — that one tells the reader to go
    read a log before retrying, and there is no log to read."""
    model = _model()
    instances = [_instance(1, spec_digest=TARGET)]

    result, deleted = await _restart(model, instances)

    assert result.restarted is True
    assert len(deleted) == 1
    assert "check its log" not in result.message


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'failure, expected_error',
    [
        (RuntimeError('boom'), InternalServerErrorException),
        (ConflictException(message='Cannot prove stop'), ConflictException),
    ],
)
async def test_a_teardown_that_failed_leaves_no_guard_behind(failure, expected_error):
    """Nothing was torn down, so there are no replacements to protect. The
    failure the operator now has to retry is the worst possible moment to
    answer their retry with a 409."""
    model = _model(roles=_pd_roles())

    async def _explode(_rows):
        raise failure

    service = MagicMock(return_value=SimpleNamespace(batch_delete=_explode))

    async def _update(row, source=None, **kwargs):
        for key, value in (source or {}).items():
            setattr(row, key, value)

    model_service = MagicMock(return_value=SimpleNamespace(update=_update))
    with (
        patch("gpustack.routes.models.Model.one_by_id", AsyncMock(return_value=model)),
        patch(
            "gpustack.routes.models.Model.one_by_id",
            AsyncMock(return_value=model),
        ),
        patch("gpustack.routes.models.assert_resource_visible", MagicMock()),
        patch(
            "gpustack.routes.models.model_spec_digest", AsyncMock(return_value=TARGET)
        ),
        patch(
            "gpustack.routes.models.ModelInstance.all_by_fields",
            AsyncMock(return_value=[_instance(1, role="prefill")]),
        ),
        patch("gpustack.routes.models.ModelInstanceService", service),
        patch("gpustack.routes.models.ModelService", model_service),
    ):
        with pytest.raises(expected_error):
            await restart_model(MagicMock(), MagicMock(), 1)

    assert model.restarting_since is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'operation', ['managed_restart', 'model_delete', 'instance_delete']
)
@pytest.mark.parametrize(
    'error_type', [ConflictException, ForbiddenException, RuntimeError]
)
async def test_lifecycle_preserves_defined_api_errors(
    monkeypatch, operation, error_type
):
    from gpustack.routes import models, model_instances

    model = _model(roles=_pd_roles())
    instance = _instance(1, role='prefill' if operation == 'managed_restart' else None)
    instance.distributed_servers = DistributedServers(workloads=[])
    failure = error_type('blocked')
    stop = AsyncMock(side_effect=failure)
    monkeypatch.setattr(models.Model, 'one_by_id', AsyncMock(return_value=model))
    monkeypatch.setattr(models, 'assert_resource_visible', lambda *_a, **_kw: None)
    monkeypatch.setattr(
        model_instances, 'assert_resource_visible', lambda *_a, **_kw: None
    )
    monkeypatch.setattr(models, 'model_spec_digest', AsyncMock(return_value=TARGET))
    monkeypatch.setattr(
        models.ModelInstance, 'all_by_fields', AsyncMock(return_value=[instance])
    )
    monkeypatch.setattr(
        models.ModelInstance, 'one_by_id', AsyncMock(return_value=instance)
    )
    monkeypatch.setattr(
        models,
        'ModelService',
        lambda _: SimpleNamespace(stop_instances=stop, delete=stop),
    )
    monkeypatch.setattr(
        model_instances, 'ModelInstanceService', lambda _: SimpleNamespace(delete=stop)
    )
    handler = {
        'managed_restart': models.restart_model,
        'model_delete': models.delete_model,
        'instance_delete': model_instances.delete_model_instance,
    }[operation]
    expected = (
        InternalServerErrorException if error_type is RuntimeError else error_type
    )
    with pytest.raises(expected) as raised:
        await handler(MagicMock(), MagicMock(), 1)
    assert raised.value.status_code == (
        500 if error_type is RuntimeError else failure.status_code
    )
    stop.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "paused,draining,stale,system",
    [
        (False, True, None, False),
        (True, False, None, False),
        (False, True, "group", False),
        (True, False, "revision", False),
        (False, True, None, True),
        (True, False, None, True),
        (False, True, "group", True),
        (True, False, "revision", True),
    ],
)
async def test_delete_bound_instance_allows_current_and_stale_generation_cleanup(
    monkeypatch, paused, draining, stale, system
):
    from fastapi import Response

    from gpustack.routes import model_instances
    from gpustack.schemas.principals import PrincipalType

    model = _model(roles=_pd_roles())
    model.replicas = 0 if paused else 1
    model.pd_revision_state = PDRevisionState(
        running_revision_id=12, execution_id="group"
    )
    instance = _instance(1, role="prefill")
    instance.group_id = "1-prior" if stale == "group" else "1-group"
    instance.pd_revision_id = 11 if stale == "revision" else 12
    if draining:
        instance.draining_since = datetime.now(timezone.utc)
    delete = AsyncMock(return_value=False)
    monkeypatch.setattr(Model, "one_by_id", AsyncMock(return_value=model))
    monkeypatch.setattr(ModelInstance, "one_by_id", AsyncMock(return_value=instance))
    monkeypatch.setattr(model_instances, "assert_resource_visible", MagicMock())
    monkeypatch.setattr(
        model_instances,
        "ModelInstanceService",
        lambda _: SimpleNamespace(delete=delete),
    )
    ctx = SimpleNamespace(
        user=SimpleNamespace(
            kind=PrincipalType.SYSTEM if system else PrincipalType.USER
        )
    )
    response = Response()
    session = MagicMock()

    await model_instances.delete_model_instance(session, ctx, 1, response)
    delete.assert_awaited_once_with(instance)
    assert response.status_code == 202


@pytest.mark.asyncio
@pytest.mark.parametrize("concurrent_update", [False, True])
async def test_restart_error_preserves_concurrent_pd_revision_state(concurrent_update):
    original_state = PDRevisionState(
        running_revision_id=10, last_successful_revision_id=10, execution_id="exec-old"
    )
    model = _model(roles=_pd_roles())
    model.pd_revision_state = original_state
    revision = ModelRevision(id=11, model_id=model.id, revision=11, spec={}, plan={})
    instance = _instance(1, role="prefill")

    current_model = _model(roles=_pd_roles())
    updates = []

    async def fake_model_update(target, fields=None):
        updates.append((target, dict(fields or {})))
        for k, v in (fields or {}).items():
            setattr(target, k, v)
        if target is model:
            current_model.restarting_since = model.restarting_since
            current_model.pd_revision_state = (
                PDRevisionState(
                    running_revision_id=10,
                    target_revision_id=12,
                    execution_id="exec-concurrent",
                )
                if concurrent_update
                else model.pd_revision_state
            )

    model_service = MagicMock()
    model_service.return_value.update = AsyncMock(side_effect=fake_model_update)
    instance_service = MagicMock()
    instance_service.return_value.batch_delete = AsyncMock(
        side_effect=RuntimeError("db failure")
    )

    with (
        patch("gpustack.routes.models.assert_resource_visible"),
        patch(
            "gpustack.routes.models.Model.one_by_id",
            AsyncMock(side_effect=[model, current_model]),
        ),
        patch(
            "gpustack.routes.models.model_spec_digest",
            AsyncMock(return_value=TARGET),
        ),
        patch(
            "gpustack.routes.models.ModelInstance.all_by_fields",
            AsyncMock(return_value=[instance]),
        ),
        patch(
            "gpustack.routes.models.latest_revision", AsyncMock(return_value=revision)
        ),
        patch("gpustack.routes.models.ModelService", model_service),
        patch("gpustack.routes.models.ModelInstanceService", instance_service),
    ):
        with pytest.raises(InternalServerErrorException) as raised:
            await restart_model(MagicMock(), MagicMock(), 1)
    assert "Failed to restart model" in raised.value.message

    assert len(updates) == 2
    restore_target, restore_fields = updates[1]
    assert restore_target is current_model
    assert restore_fields["restarting_since"] is None
    if concurrent_update:
        assert "pd_revision_state" not in restore_fields
        assert current_model.pd_revision_state.execution_id == "exec-concurrent"
    else:
        assert restore_fields["pd_revision_state"] == original_state


@pytest.mark.asyncio
async def test_a_role_restart_takes_over_the_one_in_progress():
    """A halted restart is retried, or pointed at a newer revision, by naming
    its roles again. Every member of those roles is replaced, whichever
    revision the unfinished restart left it on."""
    model, members = _running_group(
        PDRoleRollout(roles=["prefill"], revision_id=12, instance_ids=[1, 2])
    )
    members[0].pd_revision_id = 12  # a replacement the first restart created
    members[0].state = ModelInstanceStateEnum.ERROR

    await _restart_roles(model, members, ["router", "prefill"])

    assert model.pd_revision_state.rollout == PDRoleRollout(
        roles=["prefill", "router"], revision_id=13, instance_ids=[1, 2, 4]
    )


def test_an_empty_role_list_is_not_a_whole_restart():
    """Naming no role is a malformed request, not a request for every role."""
    from pydantic import ValidationError

    from gpustack.schemas.models import ModelRestartRequest

    assert ModelRestartRequest().roles is None
    with pytest.raises(ValidationError):
        ModelRestartRequest(roles=[])
