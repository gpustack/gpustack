from contextlib import asynccontextmanager
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import asyncio
import pytest

from gpustack.schemas.config import GatewayModeEnum
from gpustack.schemas.models import (
    DisaggregationSpec,
    Model,
    ModelInstanceStateEnum,
    RoleSpec,
    SourceEnum,
)
from gpustack.server import controllers, workqueue
from gpustack.server.pd import membership as pd_membership
from gpustack.server.bus import Event, EventType
from gpustack.server.controllers import sync_model_status


class RegistryResponse:
    def __init__(self, payload=None, status=200):
        self.payload = payload
        self.status = status

    async def json(self):
        return self.payload

    async def text(self):
        return ""

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'parameters,persisted_policy,requires_stop',
    [
        (['--tp-size=2'], None, True),
        (['--elastic-ep-backend=mooncake'], None, False),
        (['--elastic-ep-backend=mooncake'], True, True),
    ],
)
async def test_controller_recovers_legacy_role_with_scoped_family(
    monkeypatch, parameters, persisted_policy, requires_stop
):
    from gpustack.schemas.inference_backend import InferenceBackend
    from gpustack.schemas.models import DistributedServers, ModelInstance
    from gpustack.schemas.workers import Worker
    from gpustack.server.services import ModelInstanceService
    from tests.utils.model import make_model, new_model_instance

    backend = 'decode-nightly'
    model = make_model(
        backend='vLLM',
        owner_principal_id=17,
        roles=[RoleSpec(name='decode', backend=backend, backend_parameters=parameters)],
    )
    model.id = 26
    instance = new_model_instance(1, 'decode', model.id, worker_id=1)
    instance.role = 'decode'
    instance.backend = backend
    instance.state = ModelInstanceStateEnum.RUNNING
    instance.distributed_servers = DistributedServers.model_validate(
        {
            'mode': 'initialize_later',
            'group_recovery': persisted_policy,
            'subordinate_workers': [{'worker_id': 2, 'state': 'error'}],
        }
    )
    session = AsyncMock()
    definitions = {
        owner: InferenceBackend(
            backend_name=backend, owner_principal_id=owner, backend_family=family
        )
        for owner, family in ((18, 'vLLM'), (17, 'SGLang'))
    }
    monkeypatch.setattr(
        InferenceBackend,
        'cached_all',
        AsyncMock(return_value=list(definitions.values())),
    )
    monkeypatch.setattr(
        InferenceBackend,
        'one_by_fields',
        AsyncMock(
            side_effect=lambda session, fields: definitions.get(
                fields['owner_principal_id']
            )
        ),
    )
    monkeypatch.setattr(
        ModelInstance, 'all_by_field', AsyncMock(return_value=[instance])
    )
    monkeypatch.setattr(ModelInstance, 'one_by_id', AsyncMock(return_value=instance))
    monkeypatch.setattr(
        Model, 'one_by_id', AsyncMock(side_effect=lambda *a, **k: model.model_copy())
    )
    monkeypatch.setattr(
        Worker,
        'one_by_id',
        AsyncMock(
            side_effect=lambda session, id, **k: SimpleNamespace(
                system_principal_id=id + 10
            )
        ),
    )
    update = AsyncMock()
    monkeypatch.setattr(ModelInstanceService, 'update', update)

    controller = object.__new__(controllers.ModelController)
    due = await controller._sync_managed_model_instances(session, model)

    assert due is None
    if requires_stop:
        update.assert_awaited_once()
        source = update.await_args.args[1]
        assert source['state'] == ModelInstanceStateEnum.ERROR
        assert source['distributed_servers'].legacy_stop is not None
        assert instance.backend == backend
    else:
        update.assert_not_awaited()
    if persisted_policy is not None:
        InferenceBackend.cached_all.assert_not_awaited()
        InferenceBackend.one_by_fields.assert_not_awaited()
    else:
        InferenceBackend.cached_all.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize('family', ['vLLM', 'SGLang'])
async def test_managed_restart_resolves_family_before_rebinding_launch_inputs(
    monkeypatch, family
):
    from gpustack.schemas.inference_backend import InferenceBackend
    from gpustack.schemas.models import DistributedServers
    from gpustack.server.services import ModelInstanceService
    from tests.utils.model import (
        make_model,
        new_model_instance,
        new_model_instance_workload,
    )

    backend = 'vendor-engine'
    model = make_model(
        backend=backend, backend_version='release-key', owner_principal_id=17
    )
    model.id = 26
    instance = new_model_instance(99, 'engine', model.id, worker_id=1)
    instance.backend = backend
    instance.backend_version = 'old-key'
    instance.api_detected_backend_version = '0.27.1'
    instance.spec_digest = 'old'
    instance.distributed_servers = DistributedServers.model_validate(
        {'workloads': [new_model_instance_workload(state='stopped')]}
    )
    definition = InferenceBackend(
        backend_name=backend, owner_principal_id=17, backend_family=family
    )
    monkeypatch.setattr(Model, 'one_by_id', AsyncMock(return_value=model))
    monkeypatch.setattr(controllers, 'model_spec_digest', AsyncMock(return_value='new'))
    monkeypatch.setattr(
        controllers, 'matches_model_spec', AsyncMock(return_value=False)
    )
    monkeypatch.setattr(
        InferenceBackend, 'one_by_fields', AsyncMock(side_effect=[None, definition])
    )
    service = ModelInstanceService(AsyncMock())

    async def rebind(current, launch_model, *, backend_family):
        assert current is instance
        assert backend_family == family
        assert launch_model.backend == backend
        return {'model_config_snapshot': None}

    monkeypatch.setattr(service, '_managed_restart_configuration', rebind)

    source, due = await service._managed_restart(
        instance, instance.distributed_servers.workloads
    )

    assert due is None
    assert source['state'] == ModelInstanceStateEnum.SCHEDULED
    assert source['restart_count'] == 1
    assert source['backend'] == backend
    assert source['backend_version'] == 'release-key'
    assert source['api_detected_backend_version'] is None


@pytest.fixture
def recovery(monkeypatch, config):
    model = Model(
        id=4246,
        name="pd",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="Qwen/Qwen3-0.6B",
        roles=[RoleSpec(name=name) for name in ("prefill", "decode", "router")],
        disaggregation=DisaggregationSpec(mode="vllm-nixl"),
        owner_principal_id=1,
        cluster_id=1,
    )
    instances = [
        SimpleNamespace(
            id=i,
            role=role,
            state=ModelInstanceStateEnum.RUNNING,
            worker_id=1,
            worker_ip="10.0.0.1",
            port=40000 + i,
            restart_count=0,
            last_restart_time=None,
            distributed_servers=None,
        )
        for i, role in enumerate(("prefill", "decode", "router"), start=1)
    ]
    state = SimpleNamespace(
        model=model,
        instances=instances,
        registry={},
        calls=[],
        now=100.0,
        admit=True,
        drain_due=None,
    )

    def request(method, url, **kwargs):
        state.calls.append((method, url))
        if method == "GET":
            return RegistryResponse({"workers": list(state.registry.values())})
        assert method == "POST"
        body = kwargs["json"]
        if state.admit:
            state.registry[body["url"]] = body
        return RegistryResponse(status=200 if state.admit else 503)

    reconcile = pd_membership.reconcile

    async def reconcile_with_client(*args, **kwargs):
        return await reconcile(*args, **kwargs, client=SimpleNamespace(request=request))

    async def sync_status(session, current):
        if current.disaggregation and current.disaggregation.mode.value == "vllm-nixl":
            await controllers._reconcile_router_membership(
                session, current, state.instances
            )

    @asynccontextmanager
    async def session():
        yield MagicMock(commit=AsyncMock())

    clock = SimpleNamespace(monotonic=lambda: state.now)
    monkeypatch.setattr(pd_membership, "time", clock)
    monkeypatch.setattr(workqueue, "time", clock)
    monkeypatch.setattr(pd_membership, "_ADMISSION_WINDOW_SECONDS", 0)
    monkeypatch.setattr(pd_membership, "reconcile", reconcile_with_client)
    monkeypatch.setattr(controllers, "async_session", session)
    monkeypatch.setattr(
        controllers.ModelInstance,
        "all_by_field",
        AsyncMock(return_value=state.instances),
    )
    monkeypatch.setattr(
        controllers, "_router_dial", AsyncMock(return_value=("10.0.0.1", None, None))
    )
    monkeypatch.setattr(
        Model, "one_by_id", AsyncMock(side_effect=lambda *args, **kwargs: state.model)
    )
    state.sync_replicas = AsyncMock(side_effect=lambda *args: state.drain_due)
    monkeypatch.setattr(controllers, "sync_replicas", state.sync_replicas)
    monkeypatch.setattr(controllers, "sync_model_status", sync_status)
    monkeypatch.setattr(controllers, "notify_model_route_target", AsyncMock())
    monkeypatch.setattr(controllers, "sync_categories_and_meta", AsyncMock())
    state.controller = controllers.ModelController(
        config.model_copy(update={"gateway_mode": GatewayModeEnum.disabled})
    )
    monkeypatch.setattr(state.controller, "_ensure_model_mcp_bridge", AsyncMock())
    monkeypatch.setattr(state.controller, "_sync_model_ai_proxy", AsyncMock())
    pd_membership.forget(model.id)
    yield state
    pd_membership.forget(model.id)


@pytest.mark.asyncio
@pytest.mark.parametrize("changed_field", ["restart_count", "last_restart_time"])
async def test_same_router_identity_replays_members_after_restart(
    recovery, changed_field
):
    state = recovery
    await controllers._reconcile_router_membership(None, state.model, state.instances)
    assert len(state.registry) == 2
    state.registry.clear()
    state.calls.clear()
    value = 1 if changed_field == "restart_count" else datetime.now(timezone.utc)
    setattr(state.instances[-1], changed_field, value)

    await controllers._reconcile_router_membership(None, state.model, state.instances)

    assert len(state.registry) == 2
    assert sum(method == "POST" for method, _ in state.calls) == 2
    assert controllers.upstream_registration_ready(state.model)


@pytest.mark.asyncio
async def test_empty_registry_recovers_without_another_bus_event(recovery):
    state = recovery
    await state.controller._reconcile(Event(type=EventType.UPDATED, data=state.model))
    assert len(state.registry) == 2
    state.registry.clear()
    state.now += pd_membership.RESETTLE_AFTER_SECONDS

    event = await asyncio.wait_for(state.controller._queue.get(), timeout=0.1)
    await state.controller._reconcile(event.object)

    assert len(state.registry) == 2
    assert controllers.upstream_registration_ready(state.model)


@pytest.mark.asyncio
async def test_failed_registration_retries_without_restarting_engines(recovery):
    state = recovery
    state.admit = False
    await state.controller._reconcile(Event(type=EventType.UPDATED, data=state.model))
    assert not controllers.upstream_registration_ready(state.model)
    state.admit = True
    state.now += 5

    event = await asyncio.wait_for(state.controller._queue.get(), timeout=0.1)
    await state.controller._reconcile(event.object)

    assert len(state.registry) == 2
    assert controllers.upstream_registration_ready(state.model)
    assert all(instance.restart_count == 0 for instance in state.instances)


@pytest.mark.asyncio
async def test_router_absence_invalidates_previous_registration(recovery):
    state = recovery
    router = state.instances[-1]
    await controllers._reconcile_router_membership(None, state.model, state.instances)
    state.registry.clear()
    router.state = ModelInstanceStateEnum.ERROR
    await controllers._reconcile_router_membership(None, state.model, state.instances)
    assert not controllers.upstream_registration_ready(state.model)

    router.state = ModelInstanceStateEnum.RUNNING
    await controllers._reconcile_router_membership(None, state.model, state.instances)

    assert len(state.registry) == 2
    assert controllers.upstream_registration_ready(state.model)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", [None, "vllm-mooncake", "custom", "stopped"])
async def test_only_active_dynamic_deployments_schedule_membership_checks(
    recovery, mode
):
    state = recovery
    if mode == "stopped":
        state.model.replicas = 0
    else:
        state.model.disaggregation = DisaggregationSpec(mode=mode) if mode else None

    await state.controller._reconcile(Event(type=EventType.UPDATED, data=state.model))

    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(state.controller._queue.get(), timeout=0.01)


@pytest.mark.asyncio
@pytest.mark.parametrize("drain_due", [2.0, 120.0])
async def test_membership_check_and_drain_share_the_earliest_timer(recovery, drain_due):
    state = recovery
    state.drain_due = drain_due
    await state.controller._reconcile(Event(type=EventType.UPDATED, data=state.model))
    state.now += min(drain_due, pd_membership.RESETTLE_AFTER_SECONDS)

    event = await asyncio.wait_for(state.controller._queue.get(), timeout=0.1)

    assert event.keys == (state.model.id,)


@pytest.mark.asyncio
@pytest.mark.parametrize("deleted", [False, True])
async def test_delayed_event_reads_current_deployment_before_reconciling(
    recovery, deleted
):
    state = recovery
    old = state.model.model_copy(deep=True)
    if deleted:
        state.model = None
    else:
        state.model.replicas = 0

    await state.controller._reconcile(Event(type=EventType.UPDATED, data=old))

    if deleted:
        state.sync_replicas.assert_not_called()
    else:
        assert state.sync_replicas.call_args.args[1].replicas == 0


@pytest.mark.asyncio
async def test_temporary_model_read_failure_keeps_a_retry(recovery, monkeypatch):
    state = recovery
    read = AsyncMock(side_effect=[RuntimeError("database unavailable"), state.model])
    monkeypatch.setattr(Model, "one_by_id", read)
    event = workqueue.WorkEvent(
        keys=(state.model.id,),
        type=workqueue.WorkEventType.MODIFIED,
        object=Event(type=EventType.UPDATED, data=state.model),
    )

    await state.controller._process(event)
    assert state.controller._queue.failures(event.keys) == 1
    state.now += 1
    retry = await asyncio.wait_for(state.controller._queue.get(), timeout=0.1)
    await state.controller._process(retry)

    assert len(state.registry) == 2
    assert state.controller._queue.failures(event.keys) == 0


@pytest.mark.parametrize(
    "failures, delay", [(1, 5.0), (2, 10.0), (12, 60.0), (30, 60.0)]
)
def test_membership_failure_retries_back_off_with_a_cap(recovery, failures, delay):
    for _ in range(failures):
        pd_membership.record(
            recovery.model.id,
            pd_membership.MembershipOutcome(ok=False, reason="offline"),
        )

    assert pd_membership.reconcile_after(recovery.model) == delay


def test_successful_membership_resets_failure_backoff(recovery):
    for _ in range(12):
        pd_membership.record(
            recovery.model.id, pd_membership.MembershipOutcome(ok=False)
        )
    pd_membership.record(recovery.model.id, pd_membership.MembershipOutcome(ok=True))
    pd_membership.record(recovery.model.id, pd_membership.MembershipOutcome(ok=False))

    assert pd_membership.reconcile_after(recovery.model) == 5.0


def test_servable_registry_with_stale_entries_retries_before_periodic_check(recovery):
    model_id = recovery.model.id
    pd_membership.note_settled(model_id, "membership")
    pd_membership.record(
        model_id,
        pd_membership.MembershipOutcome(
            ok=True, reason="stale member still registered"
        ),
    )
    assert not pd_membership.settled(model_id, "membership")
    assert controllers.upstream_registration_ready(recovery.model)
    assert pd_membership.reconcile_after(recovery.model) == 5.0


@pytest.mark.asyncio
async def test_bound_static_recipe_does_not_schedule_dynamic_membership_timer(
    monkeypatch, recovery
):
    from gpustack.schemas.models import PDRevisionState
    from gpustack.server.pd.mode_catalog import load_pd_mode_catalog

    model = recovery.model
    model.pd_revision_state = PDRevisionState(running_revision_id=7)
    for member in recovery.instances:
        member.group_id = "active"
        member.pd_revision_id = 7
    recipe = next(
        recipe
        for recipe in load_pd_mode_catalog().recipes["vllm-nixl"]
        if recipe.topology == "epd"
    )
    effective = model.model_copy(deep=True)
    effective.disaggregation.topology = "epd"
    effective._frozen_pd_mode = recipe.mode_spec
    load = AsyncMock(return_value=effective)
    monkeypatch.setattr(controllers, "load_pd_execution_model", load)

    assert pd_membership.reconcile_after(model) == 5.0
    assert await controllers._router_membership_due(None, model) is None
    load.assert_awaited_once_with(None, model, 7)


@pytest.mark.asyncio
async def test_static_sglang_epd_retries_transient_encoder_registration(
    monkeypatch, recovery
):
    from gpustack.server.pd import sglang_epd
    from gpustack.server.pd.mode_catalog import load_pd_mode_catalog

    model = recovery.model
    model.disaggregation = DisaggregationSpec(mode="sglang-nixl", topology="epd")
    recipe = next(
        recipe
        for recipe in load_pd_mode_catalog().recipes["sglang-nixl"]
        if recipe.topology == "epd"
    )
    model._frozen_pd_mode = recipe.mode_spec
    model.roles[-1].run_command = "router --prefills {{prefill_urls | join(',')}}"
    reconcile = AsyncMock(return_value="Encoder registry temporarily unavailable")
    monkeypatch.setattr(sglang_epd, "reconcile_sglang_encoders", reconcile)
    static_reasons = []

    async def static_membership(
        session, model, instances, encoder_reason, *, policy_model=None
    ):
        # The startup peers still match; only the Encoder wait holds the group.
        static_reasons.append(encoder_reason)
        pd_membership.record(
            model.id,
            controllers._with_encoder_wait(
                pd_membership.MembershipOutcome(ok=True), encoder_reason
            ),
        )

    monkeypatch.setattr(
        controllers, "_record_static_router_membership", static_membership
    )
    await controllers._reconcile_router_membership(None, model, recovery.instances)
    assert static_reasons == ["Encoder registry temporarily unavailable"]
    assert pd_membership.outcome_for(model.id).ok is False
    assert pd_membership.reconcile_after(model) == 5.0

    reconcile.return_value = None
    for member in recovery.instances:
        member.state = ModelInstanceStateEnum.STARTING
    await controllers._reconcile_router_membership(None, model, recovery.instances)
    assert pd_membership.reconcile_after(model) is None


@pytest.mark.asyncio
async def test_persistent_membership_failure_does_not_self_trigger_a_loop(
    recovery, monkeypatch
):
    state = recovery
    state.admit = False
    for instance in state.instances:
        instance.draining_since = None
        instance.cache_config = None
    for _ in range(pd_membership.PERSISTENT_FAILURE_PASSES - 1):
        pd_membership.record(state.model.id, pd_membership.MembershipOutcome(ok=False))

    async def degradation_reasons(*args, **kwargs):
        return [], kwargs["state_message"]

    async def publish_status(current):
        state.controller._queue.add(
            workqueue.WorkEvent(
                keys=(current.id,),
                type=workqueue.WorkEventType.MODIFIED,
                object=Event(
                    type=EventType.UPDATED, data=current.model_copy(deep=True)
                ),
            )
        )

    update = AsyncMock(side_effect=publish_status)
    monkeypatch.setattr(controllers, "sync_model_status", sync_model_status)
    monkeypatch.setattr(
        controllers.ModelInstance,
        "all_by_field",
        AsyncMock(return_value=state.instances),
    )
    monkeypatch.setattr(
        controllers, "ModelService", lambda session: SimpleNamespace(update=update)
    )
    monkeypatch.setattr(controllers, "_degradation_reasons", degradation_reasons)
    monkeypatch.setattr(
        controllers, "model_members_stale", AsyncMock(return_value=False)
    )
    monkeypatch.setattr(controllers, "reconcile_route_target_states", AsyncMock())

    await state.controller._reconcile(Event(type=EventType.UPDATED, data=state.model))
    event = await asyncio.wait_for(state.controller._queue.get(), timeout=0.1)
    await state.controller._process(event)

    assert not controllers.upstream_registration_ready(state.model)
    assert update.call_count == 1
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(state.controller._queue.get(), timeout=0.01)

    state.now += pd_membership.reconcile_after(state.model)
    retry = await asyncio.wait_for(state.controller._queue.get(), timeout=0.1)
    await state.controller._process(retry)

    assert pd_membership.consecutive_failures(state.model.id) == 7
    assert update.call_count == 1


@pytest.mark.asyncio
async def test_router_restart_resets_only_the_recreated_routers_streak(monkeypatch):
    model_id = 4302
    model = SimpleNamespace(id=model_id, name="pd", pd_revision_state=None)

    def router(router_id):
        return SimpleNamespace(
            id=router_id,
            name=f"router-{router_id}",
            role="router",
            state=ModelInstanceStateEnum.RUNNING,
            draining_since=None,
            group_id=None,
            pd_revision_id=None,
        )

    first, second = router(1), router(2)
    deleted = []

    async def delete(instance):
        deleted.append(instance.id)

    monkeypatch.setattr(
        controllers,
        "ModelInstanceService",
        lambda session: SimpleNamespace(delete=delete),
    )
    limit = pd_membership.RESTART_AFTER_UNREADABLE_PASSES
    pd_membership.forget(model_id)
    try:
        pd_membership.record(
            model_id,
            pd_membership.MembershipOutcome(
                ok=False, unreadable=True, unreadable_router_ids=[1]
            ),
        )
        for _ in range(limit - 1):
            pd_membership.record(
                model_id,
                pd_membership.MembershipOutcome(
                    ok=False, unreadable=True, unreadable_router_ids=[1, 2]
                ),
            )
        await controllers._restart_unreachable_routers(None, model, [first, second])
        assert deleted == [1]
        assert pd_membership._unreadable[model_id] == {2: limit - 1}
    finally:
        pd_membership.forget(model_id)


@pytest.mark.asyncio
async def test_router_restart_preserves_streak_when_delete_fails(monkeypatch):
    model_id = 4303
    model = SimpleNamespace(id=model_id, name="pd", pd_revision_state=None)

    def router(router_id):
        return SimpleNamespace(
            id=router_id,
            name=f"router-{router_id}",
            role="router",
            state=ModelInstanceStateEnum.RUNNING,
            draining_since=None,
            group_id=None,
            pd_revision_id=None,
        )

    failing, succeeding = router(1), router(2)
    deleted = []

    async def delete(instance):
        if instance.id == 1:
            raise RuntimeError("transient db error")
        deleted.append(instance.id)

    monkeypatch.setattr(
        controllers,
        "ModelInstanceService",
        lambda session: SimpleNamespace(delete=delete),
    )
    limit = pd_membership.RESTART_AFTER_UNREADABLE_PASSES
    pd_membership.forget(model_id)
    try:
        for _ in range(limit):
            pd_membership.record(
                model_id,
                pd_membership.MembershipOutcome(
                    ok=False, unreadable=True, unreadable_router_ids=[1, 2]
                ),
            )
        await controllers._restart_unreachable_routers(
            None, model, [failing, succeeding]
        )
        assert deleted == [2]
        assert pd_membership.should_restart_router(model_id, 1)
        assert not pd_membership.should_restart_router(model_id, 2)
    finally:
        pd_membership.forget(model_id)


@pytest.mark.asyncio
async def test_sglang_epd_prefill_dial_falls_back_when_worker_not_in_batch_map(
    monkeypatch, recovery
):
    from gpustack.server.pd import sglang_epd
    from gpustack.server.pd.mode_catalog import load_pd_mode_catalog

    model = recovery.model
    model.disaggregation = DisaggregationSpec(mode="sglang-nixl", topology="epd")
    recipe = next(
        recipe
        for recipe in load_pd_mode_catalog().recipes["sglang-nixl"]
        if recipe.topology == "epd"
    )
    model._frozen_pd_mode = recipe.mode_spec
    model.roles[-1].run_command = "router --prefills {{prefill_urls | join(',')}}"
    for member in recovery.instances:
        member.group_id = "grp-1"

    worker_1 = SimpleNamespace(id=1, name="w1")
    dial_kwargs = []

    async def fake_router_dial(dial_session, instance, workers_by_id=None):
        dial_kwargs.append((instance.worker_id, workers_by_id))
        return "10.0.0.1", "http://proxy:8080", "tok"

    async def fake_reconcile(session, current_model, instances, prefill_dial):
        await prefill_dial(session, SimpleNamespace(worker_id=1, worker_ip="10.0.0.1"))
        await prefill_dial(
            session, SimpleNamespace(worker_id=99, worker_ip="10.0.0.99")
        )
        return None

    monkeypatch.setattr(
        controllers, "_load_workers_by_id", AsyncMock(return_value={1: worker_1})
    )
    monkeypatch.setattr(controllers, "_router_dial", fake_router_dial)
    monkeypatch.setattr(sglang_epd, "reconcile_sglang_encoders", fake_reconcile)
    monkeypatch.setattr(controllers, "_record_static_router_membership", AsyncMock())

    await controllers._reconcile_router_membership(
        SimpleNamespace(), model, recovery.instances
    )

    assert dial_kwargs == [
        (1, {1: worker_1}),
        (99, None),
    ]
