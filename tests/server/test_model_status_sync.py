"""Model-level status aggregation.

``sync_model_status`` is the single owner of the Model row's status fields: one
scan of the model's instances answers the RUNNING count, the lifecycle value,
the per-role detail and the degradation markers, and one change gate writes
them.

Two properties are load-bearing and pinned here:

* a model with no ``roles`` behaves exactly as it did before the field
  existed — ``ready_replicas`` stays a plain count of RUNNING instances, and
  the servability gate stays equivalent to ``ready_replicas > 0``;
* a group requires its router, ready engine roles, and membership confirmation
  before it can serve. Motor hybrid fallback allows one engine role to serve
  when its peer is unavailable.
"""

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.schemas.cache_services import CacheConfigSnapshot
from gpustack.schemas.model_routes import TargetStateEnum
from gpustack.schemas.principals import Principal
from gpustack.schemas.models import (
    DegradationReasonEnum,
    DisaggregationSpec,
    DistributedServers,
    Model,
    ModelInstance,
    ModelInstanceStateEnum,
    ModelStateEnum,
    PDRevisionState,
    RoleSpec,
    RoleStatus,
    SourceEnum,
)
from gpustack.server import controllers
from gpustack.server.controllers import (
    ModelRouteTargetController,
    derive_model_state,
    is_model_servable,
    sync_model_status,
    upstream_registration_ready,
)
from gpustack.server.bus import Event, EventType
from gpustack.server.pd import membership as pd_membership, motor_membership
from gpustack.server.pd.mode_catalog import get_pd_mode
from gpustack.server.pd.motor_config import motor_mode_spec


def _model(replicas=1, roles=None, **kwargs) -> Model:
    return Model(
        id=1,
        name="m",
        replicas=replicas,
        ready_replicas=0,
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/repo",
        owner_principal_id=1,
        roles=roles,
        **kwargs,
    )


def _pd_roles(prefill=3, decode=1, router=1):
    return [
        RoleSpec(name="prefill", replicas=prefill),
        RoleSpec(name="decode", replicas=decode),
        RoleSpec(name="router", replicas=router),
    ]


def _instance(
    id,
    state=ModelInstanceStateEnum.RUNNING,
    role=None,
    cache_config=None,
) -> ModelInstance:
    return ModelInstance(
        id=id,
        name=f"m-{id}",
        model_id=1,
        model_name="m",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/repo",
        state=state,
        role=role,
        cache_config=cache_config,
    )


def _members(counts, state=ModelInstanceStateEnum.RUNNING):
    """One instance per unit of ``{role: count}``, numbered uniquely."""
    instances = []
    for role, count in counts.items():
        for _ in range(count):
            instances.append(_instance(len(instances) + 1, state=state, role=role))
    return instances


async def _sync(model, instances):
    """Run the owner against a fake session, returning (changed, update_mock)."""
    update = AsyncMock()
    service = MagicMock(return_value=SimpleNamespace(update=update))
    with (
        patch(
            "gpustack.server.controllers.ModelInstance.all_by_field",
            AsyncMock(return_value=instances),
        ),
        patch("gpustack.server.controllers.ModelService", service),
    ):
        changed = await sync_model_status(
            MagicMock(get=AsyncMock(return_value=model), commit=AsyncMock()), model
        )
    return changed, update


# --- role-less models: the compatibility baseline -------------------------- #


@pytest.mark.asyncio
async def test_role_less_pending_when_nothing_ready():
    model = _model(replicas=2)
    changed, _ = await _sync(model, [_instance(1, ModelInstanceStateEnum.DOWNLOADING)])

    assert changed is True
    assert model.state == ModelStateEnum.PENDING
    assert model.ready_replicas == 0
    assert model.state_message is None
    # Nothing role-shaped is invented for a plain deployment.
    assert model.role_status is None
    assert model.degradations is None


@pytest.mark.asyncio
async def test_role_less_short_of_replicas_serves_and_is_marked_degraded():
    """One ready replica serves, so the model is RUNNING; being short of the
    requested count is `ratio_unmet` beside the state, not inside it. PARTIAL
    means "up but unservable", which a role-less model cannot be."""
    model = _model(replicas=3)
    changed, _ = await _sync(
        model,
        [
            _instance(1),
            _instance(2, ModelInstanceStateEnum.STARTING),
            _instance(3, ModelInstanceStateEnum.PENDING),
        ],
    )

    assert changed is True
    assert model.state == ModelStateEnum.RUNNING
    assert model.state_message == "1/3 replicas ready"
    assert model.degradations == [DegradationReasonEnum.RATIO_UNMET.value]
    assert model.ready_replicas == 1


@pytest.mark.asyncio
async def test_role_less_running_when_count_met():
    model = _model(replicas=2)
    changed, _ = await _sync(model, [_instance(1), _instance(2)])

    assert changed is True
    assert model.state == ModelStateEnum.RUNNING
    assert model.state_message is None
    assert model.ready_replicas == 2


@pytest.mark.asyncio
async def test_role_less_error_when_nothing_ready_and_a_member_failed():
    model = _model(replicas=1)
    changed, _ = await _sync(model, [_instance(1, ModelInstanceStateEnum.ERROR)])

    assert changed is True
    assert model.state == ModelStateEnum.ERROR
    assert model.state_message == "1/1 instances failed"
    assert model.ready_replicas == 0


@pytest.mark.asyncio
async def test_a_failed_member_does_not_mask_a_serving_model():
    """Readiness is decided before failure: a deployment with members up is
    serving whatever else failed, so ERROR is reserved for "nothing ready"."""
    model = _model(replicas=2)
    changed, _ = await _sync(
        model, [_instance(1), _instance(2, ModelInstanceStateEnum.ERROR)]
    )

    assert changed is True
    assert model.state == ModelStateEnum.RUNNING
    assert model.degradations == [DegradationReasonEnum.RATIO_UNMET.value]
    assert model.ready_replicas == 1


@pytest.mark.asyncio
async def test_unreachable_members_read_as_not_ready_not_failed():
    """UNREACHABLE is a worker comms fault that clears when the worker comes
    back, so it is not a failure at the model level."""
    model = _model(replicas=1)
    changed, _ = await _sync(model, [_instance(1, ModelInstanceStateEnum.UNREACHABLE)])

    assert changed is True
    assert model.state == ModelStateEnum.PENDING
    assert model.ready_replicas == 0


@pytest.mark.asyncio
async def test_unchanged_status_is_not_written_back():
    """The change gate: a steady state produces no UPDATE, so watchers have
    nothing to churn on."""
    model = _model(replicas=1)
    instances = [_instance(1)]

    changed, update = await _sync(model, instances)
    assert changed is True
    assert update.await_count == 1

    changed, update = await _sync(model, instances)
    assert changed is False
    assert update.await_count == 0


@pytest.mark.asyncio
async def test_deleted_model_is_left_alone():
    model = _model(replicas=1, deleted_at=object())
    changed, update = await _sync(model, [_instance(1)])

    assert changed is False
    assert update.await_count == 0
    assert model.state is None


# --- groups: per-role readiness -------------------------------------------- #


@pytest.mark.asyncio
async def test_group_with_router_down_is_not_running():
    """3P1D with the router still down: four RUNNING instances, no service."""
    model = _model(replicas=1, roles=_pd_roles())
    instances = _members({"prefill": 3, "decode": 1})

    changed, _ = await _sync(model, instances)

    assert changed is True
    # The count keeps its meaning: it counts RUNNING instances, nothing else.
    assert model.ready_replicas == 4
    assert model.state == ModelStateEnum.PARTIAL
    assert model.state_message == "roles not ready: router"
    assert {name: (s.desired, s.ready) for name, s in model.role_status.items()} == {
        "prefill": (3, 3),
        "decode": (1, 1),
        "router": (1, 0),
    }
    assert is_model_servable(model) is False


@pytest.mark.asyncio
async def test_group_with_router_up_is_running():
    model = _model(replicas=1, roles=_pd_roles())
    instances = _members({"prefill": 3, "decode": 1, "router": 1})

    changed, _ = await _sync(model, instances)

    assert changed is True
    assert model.ready_replicas == 5
    assert model.state == ModelStateEnum.RUNNING
    assert model.state_message is None
    assert {name: (s.desired, s.ready) for name, s in model.role_status.items()} == {
        "prefill": (3, 3),
        "decode": (1, 1),
        "router": (1, 1),
    }
    assert is_model_servable(model) is True


@pytest.mark.asyncio
async def test_group_short_of_its_ratio_still_serves():
    """One ready member per role is the gate, not a full house: requiring
    every member would make a 3P1D scale-up unservable while it scales."""
    model = _model(replicas=1, roles=_pd_roles())
    instances = _members({"prefill": 1, "decode": 1, "router": 1})

    await _sync(model, instances)

    assert model.state == ModelStateEnum.RUNNING
    assert model.role_status["prefill"].desired == 3
    assert model.role_status["prefill"].ready == 1
    assert is_model_servable(model) is True


@pytest.mark.asyncio
async def test_group_desired_comes_from_the_spec_not_the_scan():
    """An instance that was never created has no state, so the denominator
    can only come from ``roles[].replicas``."""
    model = _model(replicas=1, roles=_pd_roles(prefill=4, decode=2))
    instances = _members({"router": 1})

    await _sync(model, instances)

    assert {name: (s.desired, s.ready) for name, s in model.role_status.items()} == {
        "prefill": (4, 0),
        "decode": (2, 0),
        "router": (1, 1),
    }
    assert model.state == ModelStateEnum.PARTIAL
    assert model.state_message == "roles not ready: decode, prefill"


@pytest.mark.asyncio
async def test_group_pending_when_no_member_is_ready():
    model = _model(replicas=1, roles=_pd_roles())
    instances = _members({"prefill": 3, "router": 1}, ModelInstanceStateEnum.STARTING)

    await _sync(model, instances)

    assert model.ready_replicas == 0
    assert model.state == ModelStateEnum.PENDING
    assert model.role_status["prefill"].ready == 0


@pytest.mark.asyncio
async def test_group_error_when_nothing_ready_and_members_failed():
    model = _model(replicas=1, roles=_pd_roles(prefill=1))
    instances = _members({"prefill": 1, "router": 1}, ModelInstanceStateEnum.ERROR)

    await _sync(model, instances)

    assert model.state == ModelStateEnum.ERROR
    assert model.state_message == "2/2 members failed"


@pytest.mark.asyncio
async def test_role_less_instances_are_counted_but_not_bucketed():
    """A member carrying no role still counts toward ``ready_replicas`` — the
    counter is a plain count — but it cannot satisfy a declared role."""
    model = _model(replicas=1, roles=_pd_roles(prefill=1))
    instances = _members({"prefill": 1, "decode": 1, "router": 1})
    instances.append(_instance(99))

    await _sync(model, instances)

    assert model.ready_replicas == 4
    assert sum(s.ready for s in model.role_status.values()) == 3
    assert model.state == ModelStateEnum.RUNNING


# --- degradation markers --------------------------------------------------- #


def _cache_config(injected: bool, reason=None) -> CacheConfigSnapshot:
    return CacheConfigSnapshot(cache_service_id=7, injected=injected, reason=reason)


@pytest.mark.asyncio
async def test_cache_not_injected_coexists_with_running():
    """A cache that never attached is a degradation, not a failure: the
    instance starts anyway, just slower."""
    model = _model(replicas=1)
    instances = [
        _instance(1, cache_config=_cache_config(False, "endpoint unreachable"))
    ]

    await _sync(model, instances)

    assert model.state == ModelStateEnum.RUNNING
    assert model.degradations == [DegradationReasonEnum.CACHE_NOT_INJECTED.value]
    assert model.state_message == ("shared cache not injected: endpoint unreachable")
    assert is_model_servable(model) is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "state",
    [
        ModelInstanceStateEnum.PENDING,
        ModelInstanceStateEnum.ANALYZING,
        ModelInstanceStateEnum.SCHEDULED,
        ModelInstanceStateEnum.INITIALIZING,
        ModelInstanceStateEnum.DOWNLOADING,
        ModelInstanceStateEnum.STARTING,
    ],
)
async def test_provisional_cache_snapshot_does_not_mark_startup_degraded(state):
    model = _model(
        degradations=[DegradationReasonEnum.CACHE_NOT_INJECTED.value],
        state_message="shared cache not injected: awaiting placement",
    )
    instance = _instance(
        1, state, cache_config=_cache_config(False, "awaiting placement")
    )

    await _sync(model, [instance])

    assert model.degradations is None
    assert model.state_message is None
    assert instance.cache_config.injected is False


@pytest.mark.asyncio
async def test_cache_attachment_during_startup_never_reports_degradation():
    model = _model()
    instance = _instance(
        1,
        ModelInstanceStateEnum.PENDING,
        cache_config=_cache_config(False, "awaiting placement"),
    )
    await _sync(model, [instance])
    assert model.degradations is None

    instance.cache_config = _cache_config(True)
    for state in (
        ModelInstanceStateEnum.SCHEDULED,
        ModelInstanceStateEnum.INITIALIZING,
        ModelInstanceStateEnum.DOWNLOADING,
        ModelInstanceStateEnum.STARTING,
        ModelInstanceStateEnum.RUNNING,
    ):
        instance.state = state
        await _sync(model, [instance])
        assert model.degradations is None
        assert model.state_message is None

    assert model.state == ModelStateEnum.RUNNING


@pytest.mark.asyncio
async def test_starting_replica_does_not_degrade_running_peers_cache():
    model = _model(replicas=2)
    instances = [
        _instance(1, cache_config=_cache_config(True)),
        _instance(
            2,
            ModelInstanceStateEnum.PENDING,
            cache_config=_cache_config(False, "awaiting placement"),
        ),
    ]

    await _sync(model, instances)

    assert model.state == ModelStateEnum.RUNNING
    assert model.degradations == [DegradationReasonEnum.RATIO_UNMET.value]
    assert model.state_message == "1/2 replicas ready"


@pytest.mark.asyncio
async def test_cache_degradation_is_appended_to_the_state_message():
    model = _model(replicas=2)
    instances = [
        _instance(1, cache_config=_cache_config(False)),
        _instance(2, ModelInstanceStateEnum.PENDING),
    ]

    await _sync(model, instances)

    assert model.state == ModelStateEnum.RUNNING
    assert model.state_message == "1/2 replicas ready; shared cache not injected"
    # Two reasons coexist, and both coexist with RUNNING.
    assert model.degradations == [
        DegradationReasonEnum.RATIO_UNMET.value,
        DegradationReasonEnum.CACHE_NOT_INJECTED.value,
    ]


@pytest.mark.asyncio
async def test_no_cache_and_attached_cache_are_not_degradations():
    for cache_config in (None, _cache_config(True)):
        model = _model(replicas=1)
        await _sync(model, [_instance(1, cache_config=cache_config)])

        assert model.state == ModelStateEnum.RUNNING
        assert model.degradations is None
        assert model.state_message is None


@pytest.mark.asyncio
async def test_stale_is_left_unset():
    """``stale`` compares a member's ``spec_digest`` against the model's
    current digest, and nothing computes either yet. Deriving it from an
    unwritten column would mark every model stale."""
    model = _model(replicas=1)
    await _sync(model, [_instance(1)])

    assert model.stale is None


# --- the status actually persists ------------------------------------------ #


@pytest_asyncio.fixture
async def db_session():
    engine = create_async_engine("sqlite+aiosqlite://")
    async with engine.begin() as conn:
        await conn.run_sync(Model.__table__.create)
        await conn.run_sync(ModelInstance.__table__.create)
        # The status owner resolves the model's workload namespace from
        # its owner Principal, so the round-trip needs that table too.
        await conn.run_sync(Principal.__table__.create)
    # Production sessions keep loaded attributes across commits (`db.py`).
    async with AsyncSession(engine, expire_on_commit=False) as session:
        yield session
    await engine.dispose()


@pytest.mark.asyncio
async def test_status_round_trips_through_the_database(db_session):
    """The whole aggregate has to survive a write and a reload, and the
    reloaded row has to compare equal to a freshly computed one — otherwise
    the change gate fires on every pass and every watcher churns."""
    db_session.add(_model(replicas=1, roles=_pd_roles(prefill=2)))
    for instance in _members({"prefill": 2, "decode": 1, "router": 1}):
        db_session.add(instance)
    await db_session.commit()

    model = await Model.one_by_id(db_session, 1)
    assert await sync_model_status(db_session, model) is True

    reloaded = await Model.one_by_id(db_session, model.id)
    assert reloaded.state == ModelStateEnum.RUNNING
    assert reloaded.ready_replicas == 4
    assert {name: (s.desired, s.ready) for name, s in reloaded.role_status.items()} == {
        "prefill": (2, 2),
        "decode": (1, 1),
        "router": (1, 1),
    }

    # Second pass over an unchanged world: nothing to write.
    assert await sync_model_status(db_session, reloaded) is False


@pytest.mark.asyncio
async def test_status_pass_preserves_restart_saved_during_router_io(
    db_session, monkeypatch
):
    db_session.add(
        _model(
            replicas=0,
            roles=_pd_roles(),
            pd_revision_state=PDRevisionState(
                target_revision_id=12, execution_id="old"
            ),
        )
    )
    await db_session.commit()
    model = await Model.one_by_id(db_session, 1)
    restart_time = datetime.now(timezone.utc)
    new_binding = PDRevisionState(target_revision_id=13, execution_id="new")
    monkeypatch.setattr(
        controllers, "load_pd_execution_model", AsyncMock(return_value=model)
    )

    async def save_restart(*_args, **_kwargs):
        async with AsyncSession(db_session.bind) as writer:
            live = await Model.one_by_id(writer, 1)
            live.replicas = 1
            live.restarting_since = restart_time
            live.pd_revision_state = new_binding
            await writer.commit()

    monkeypatch.setattr(controllers, "_reconcile_router_membership", save_restart)
    updated = await sync_model_status(db_session, model)
    reloaded = await Model.one_by_id(db_session, 1, refresh=True)

    assert reloaded.pd_revision_state == new_binding
    assert reloaded.restarting_since == restart_time
    assert not updated


@pytest.mark.asyncio
async def test_unversioned_pd_status_pass_ends_its_transaction_and_rechecks_intent(
    db_session, monkeypatch
):
    db_session.add(
        _model(
            replicas=1,
            roles=_pd_roles(),
            disaggregation=DisaggregationSpec(mode="vllm-nixl"),
        )
    )
    await db_session.commit()
    model = await Model.one_by_id(db_session, 1)
    assert model.pd_revision_state is None and model.restarting_since is None
    before = (model.state, model.role_status)
    monkeypatch.setattr(
        controllers, "load_pd_execution_model", AsyncMock(return_value=model)
    )
    open_during_io = []

    async def stop_during_router_io(*_args, **_kwargs):
        open_during_io.append(db_session.in_transaction())
        async with AsyncSession(db_session.bind) as writer:
            live = await Model.one_by_id(writer, 1)
            live.replicas = 0
            await writer.commit()

    monkeypatch.setattr(
        controllers, "_reconcile_router_membership", stop_during_router_io
    )
    updated = await sync_model_status(db_session, model)
    reloaded = await Model.one_by_id(db_session, 1, refresh=True)

    assert open_during_io == [False]
    assert not updated
    assert reloaded.replicas == 0
    assert (reloaded.state, reloaded.role_status) == before


@pytest.mark.asyncio
async def test_degradations_round_trip_and_clear(db_session):
    db_session.add(_model(replicas=1))
    db_session.add(_instance(1, cache_config=_cache_config(False, "no route to host")))
    await db_session.commit()

    model = await Model.one_by_id(db_session, 1)
    assert await sync_model_status(db_session, model) is True
    reloaded = await Model.one_by_id(db_session, 1)
    assert reloaded.degradations == [DegradationReasonEnum.CACHE_NOT_INJECTED.value]

    # The marker is derived, so it clears itself once the cache attaches.
    instance = await ModelInstance.one_by_id(db_session, 1)
    instance.cache_config = _cache_config(True)
    db_session.add(instance)
    await db_session.commit()

    reloaded = await Model.one_by_id(db_session, 1)
    assert await sync_model_status(db_session, reloaded) is True
    reloaded = await Model.one_by_id(db_session, 1)
    assert reloaded.degradations is None
    assert reloaded.state_message is None


# --- the servability gate -------------------------------------------------- #


@pytest.mark.parametrize(
    "replicas, ready",
    [(1, 0), (1, 1), (3, 0), (3, 1), (3, 2), (3, 3), (0, 0), (0, 1)],
)
def test_gate_is_byte_for_byte_the_old_one_for_a_role_less_model(replicas, ready):
    """The ``ModelRouteTarget`` ACTIVE predicate moved from
    ``ready_replicas > 0`` to ``Model.state``. For a model with no roles the
    two must agree on every input, including a model scaling up (1 of 3
    ready) — taking that out of service would be a new outage, not a fix."""
    model = _model(replicas=replicas)
    model.ready_replicas = ready
    model.state, _ = derive_model_state(
        model,
        ready_replicas=ready,
        instance_count=max(replicas, ready),
        role_status=None,
        error_count=0,
    )

    assert is_model_servable(model) is (ready > 0)


def test_gate_falls_back_to_the_counter_for_rows_written_before_state_existed():
    """The migration adds ``state`` without a backfill, so a row can carry
    NULL until the owner first runs for it. Those rows must stay servable
    across the restart that introduces the field."""
    model = _model(replicas=1)
    model.state = None

    model.ready_replicas = 1
    assert is_model_servable(model) is True

    model.ready_replicas = 0
    assert is_model_servable(model) is False


@pytest.mark.parametrize(
    "state, expected",
    [
        (ModelStateEnum.RUNNING, True),
        (ModelStateEnum.PARTIAL, False),
        (ModelStateEnum.PENDING, False),
        (ModelStateEnum.ERROR, False),
    ],
)
def test_gate_requires_running_for_a_group(state, expected):
    """For a group PARTIAL means a role is at zero ready members, so the
    router cannot forward: not servable."""
    model = _model(replicas=1, roles=_pd_roles())
    model.state = state

    assert is_model_servable(model) is expected


# --- the upstream-registration seam ---------------------------------------- #


def test_upstream_registration_is_vacuous_without_a_router_role():
    assert upstream_registration_ready(_model(replicas=1)) is True
    assert (
        upstream_registration_ready(
            _model(replicas=1, roles=[RoleSpec(name="prefill", replicas=1)])
        )
        is True
    )


def test_a_group_parks_in_partial_when_the_upstream_is_not_registered():
    """The seam is the only place the second half of the RUNNING predicate is
    decided. Stub it out and the group must stay PARTIAL with a message
    rather than silently claiming to serve."""
    model = _model(replicas=1, roles=_pd_roles(prefill=1))
    role_status = {
        name: SimpleNamespace(desired=1, ready=1)
        for name in ("prefill", "decode", "router")
    }

    with patch(
        "gpustack.server.controllers.upstream_registration_ready",
        return_value=False,
    ):
        state, message = derive_model_state(
            model,
            ready_replicas=3,
            instance_count=3,
            role_status=role_status,
            error_count=0,
        )

    assert state == ModelStateEnum.PARTIAL
    assert message == "waiting for upstream registration"


# --- the gate as the route target sees it ---------------------------------- #


async def _run_sync_state(model, target):
    controller = ModelRouteTargetController(config=MagicMock())
    with (
        patch(
            "gpustack.server.controllers.ModelRouteTarget.one_by_id",
            AsyncMock(return_value=target),
        ),
        patch(
            "gpustack.server.controllers.Model.one_by_id",
            AsyncMock(return_value=model),
        ),
    ):
        await controller._sync_state(
            MagicMock(), target, Event(type=EventType.UPDATED, data=target)
        )


def _target():
    return SimpleNamespace(
        id=3,
        name="t",
        model_id=1,
        provider_id=None,
        state=TargetStateEnum.UNAVAILABLE,
        weight=42,
        is_default=True,
        update=AsyncMock(),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "state, expected",
    [
        (ModelStateEnum.RUNNING, TargetStateEnum.ACTIVE),
        # PARTIAL is unreachable for a plain model, and the gate is a plain
        # `state == RUNNING` — so were one ever written, it would correctly
        # read as unservable rather than as a special case.
        (ModelStateEnum.PARTIAL, TargetStateEnum.UNAVAILABLE),
        (ModelStateEnum.PENDING, TargetStateEnum.UNAVAILABLE),
        (ModelStateEnum.ERROR, TargetStateEnum.UNAVAILABLE),
    ],
)
async def test_route_target_state_for_a_plain_model(state, expected):
    model = _model(replicas=3)
    model.state = state
    target = _target()

    await _run_sync_state(model, target)

    assert target.state == expected
    # Weight and fallback mechanics are untouched by the gate change.
    assert target.weight == 42
    assert target.is_default is True


@pytest.mark.asyncio
async def test_route_target_goes_unavailable_when_a_group_loses_a_role():
    model = _model(replicas=1, roles=_pd_roles())
    model.state = ModelStateEnum.PARTIAL
    model.ready_replicas = 4
    target = _target()
    target.state = TargetStateEnum.ACTIVE

    await _run_sync_state(model, target)

    assert target.state == TargetStateEnum.UNAVAILABLE


def _motor_model(*, fallback=True, router_backend="MindIE-Motor", dependencies=None):
    roles = _pd_roles(prefill=1)
    roles[-1].backend = router_backend
    roles[-1].dependencies = dependencies
    return _model(
        backend="vLLM",
        roles=roles,
        disaggregation=DisaggregationSpec(
            mode="vllm-ascend-mooncake",
            features=["hybrid_fallback"] if fallback else [],
        ),
    )


@pytest.fixture
def motor_route(monkeypatch):
    """Exercise the controller through a recorded Motor readiness response."""
    target = _target()
    monkeypatch.setattr(
        controllers.ModelRouteTarget, "all_by_fields", AsyncMock(return_value=[target])
    )
    monkeypatch.setattr(controllers.Model, "one_by_id", AsyncMock())
    monkeypatch.setattr(
        controllers, "load_model_backend_families", AsyncMock(return_value={})
    )
    restart = AsyncMock()
    monkeypatch.setattr(controllers, "_restart_unreachable_routers", restart)
    control = SimpleNamespace(ready=True, target=target, restart=restart)

    async def reconcile_motor(session, model, instances, dial):
        engine_ready = any(
            instance.role in ("prefill", "decode")
            and instance.state == ModelInstanceStateEnum.RUNNING
            for instance in instances
        )
        router_ready = any(
            instance.role == "router"
            and instance.state == ModelInstanceStateEnum.RUNNING
            for instance in instances
        )
        ok = control.ready and engine_ready and router_ready
        pd_membership.record(
            model.id,
            pd_membership.MembershipOutcome(
                ok=ok, reason=None if ok else "waiting for Motor readiness"
            ),
        )

    async def sync(model, members):
        controllers.Model.one_by_id.return_value = model
        return await _sync(model, members)

    control.sync = sync
    monkeypatch.setattr(motor_membership, "reconcile_motor_router", reconcile_motor)
    yield control
    pd_membership.forget(target.model_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("lost_role", ["prefill", "decode"])
@pytest.mark.parametrize("fallback", [True, False])
async def test_motor_status_when_an_engine_goes_offline_and_recovers(
    motor_route, lost_role, fallback
):
    model = _motor_model(fallback=fallback)
    model._frozen_pd_mode = motor_mode_spec(get_pd_mode("vllm-ascend-mooncake"))
    members = _members({"prefill": 1, "decode": 1, "router": 1})
    lost = next(member for member in members if member.role == lost_role)
    survivor = next(
        member for member in members if member.role not in (lost_role, "router")
    )

    await motor_route.sync(model, members)
    assert model.state == ModelStateEnum.RUNNING
    assert model.degradations is None
    assert motor_route.target.state == TargetStateEnum.ACTIVE

    lost.state = ModelInstanceStateEnum.UNREACHABLE
    await motor_route.sync(model, members)
    assert model.role_status[lost_role].ready == 0
    if fallback:
        assert model.state == ModelStateEnum.RUNNING
        assert model.degradations == ["ratio_unmet", "hybrid_fallback"]
        assert (
            model.state_message
            == f"serving in hybrid fallback mode ({lost_role} unavailable)"
        )
        assert motor_route.target.state == TargetStateEnum.ACTIVE
    else:
        assert model.state == ModelStateEnum.PARTIAL
        assert model.degradations is None
        assert model.state_message == f"roles not ready: {lost_role}"
        assert motor_route.target.state == TargetStateEnum.UNAVAILABLE
    assert is_model_servable(model) is fallback
    assert survivor.state == ModelInstanceStateEnum.RUNNING
    assert survivor.restart_count == 0
    motor_route.restart.assert_not_awaited()

    lost.state = ModelInstanceStateEnum.RUNNING
    await motor_route.sync(model, members)
    assert model.state == ModelStateEnum.RUNNING
    assert model.degradations is None
    assert model.state_message is None
    assert motor_route.target.state == TargetStateEnum.ACTIVE


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "lost_roles,control_ready,message",
    [
        ({"prefill", "decode"}, True, "roles not ready: decode, prefill"),
        ({"decode", "router"}, True, "roles not ready: router"),
        ({"prefill", "kv-conductor"}, True, "roles not ready: kv-conductor"),
        (
            {"decode"},
            False,
            "waiting for upstream registration; waiting for Motor readiness",
        ),
    ],
)
async def test_motor_fallback_requires_a_router_an_engine_and_membership(
    motor_route, lost_roles, control_ready, message
):
    model = _motor_model()
    model.roles.append(RoleSpec(name="kv-conductor"))
    model._frozen_pd_mode = motor_mode_spec(get_pd_mode("vllm-ascend-mooncake"))
    members = _members({role.name: 1 for role in model.roles})
    await motor_route.sync(model, members)
    assert motor_route.target.state == TargetStateEnum.ACTIVE

    motor_route.ready = control_ready
    await motor_route.sync(
        model, [member for member in members if member.role not in lost_roles]
    )

    assert model.state == ModelStateEnum.PARTIAL
    assert model.state_message == message
    assert model.degradations is None
    assert not is_model_servable(model)
    assert motor_route.target.state == TargetStateEnum.UNAVAILABLE


@pytest.mark.asyncio
@pytest.mark.parametrize("running_fallback", [True, False])
async def test_motor_fallback_degradation_follows_the_running_plan(
    motor_route, monkeypatch, running_fallback
):
    model = _motor_model(fallback=not running_fallback)
    model.pd_revision_state = PDRevisionState(
        running_revision_id=11, execution_id="run"
    )
    runtime = _motor_model(fallback=running_fallback)
    runtime._frozen_pd_mode = motor_mode_spec(get_pd_mode("vllm-ascend-mooncake"))
    load = AsyncMock(return_value=runtime)
    monkeypatch.setattr(controllers, "load_pd_execution_model", load)
    monkeypatch.setattr(
        controllers, "model_members_stale", AsyncMock(return_value=True)
    )
    members = _members({"decode": 1, "router": 1})
    for member in members:
        member.group_id = "1-run"
        member.pd_revision_id = 11

    await motor_route.sync(model, members)

    assert load.await_args.args[2] == 11
    assert is_model_servable(model) is running_fallback
    assert ("hybrid_fallback" in (model.degradations or [])) is running_fallback


@pytest.mark.parametrize(
    "fallback,router_backend,dependencies,expected",
    [
        (True, "MindIE-Motor", None, True),
        (False, "MindIE-Motor", None, False),
        (True, "vLLM Router", None, False),
        (True, "MindIE-Motor", ["prefill", "decode"], False),
        (True, "MindIE-Motor", [], True),
    ],
)
def test_only_motor_fallback_relaxes_implicit_router_dependencies(
    fallback, router_backend, dependencies, expected
):
    model = _motor_model(
        fallback=fallback, router_backend=router_backend, dependencies=dependencies
    )
    router = model.roles[-1]
    assert (
        controllers._dependencies_ready(model, router, _members({"decode": 1}))
        is expected
    )
    assert controllers._dependencies_ready(model, router, []) is (dependencies == [])


@pytest.mark.asyncio
@pytest.mark.parametrize("lost_role", ["prefill", "decode"])
async def test_motor_replaces_a_coordinator_lost_with_either_engine(
    motor_route, monkeypatch, lost_role
):
    model = _motor_model()
    model.pd_revision_state = PDRevisionState(
        running_revision_id=11, execution_id="run"
    )
    runtime = model.model_copy(deep=True)
    runtime._frozen_pd_mode = motor_mode_spec(get_pd_mode("vllm-ascend-mooncake"))
    monkeypatch.setattr(
        controllers, "load_pd_execution_model", AsyncMock(return_value=runtime)
    )
    monkeypatch.setattr(
        controllers, "model_members_stale", AsyncMock(return_value=False)
    )
    monkeypatch.setattr(
        controllers, "model_spec_digest", AsyncMock(return_value="current")
    )
    monkeypatch.setattr(
        controllers, "get_draft_model_source", AsyncMock(return_value=None)
    )
    member_service = MagicMock()
    member_service.return_value.batch_create = AsyncMock()
    member_service.return_value.batch_delete = AsyncMock()
    monkeypatch.setattr(controllers, "ModelInstanceService", member_service)

    members = _members({"prefill": 1, "decode": 1, "router": 1})
    for member in members:
        member.group_id = "1-run"
        member.spec_digest = "current"
        member.pd_revision_id = 11
    await motor_route.sync(model, members)
    assert motor_route.target.state == TargetStateEnum.ACTIVE

    survivor = next(
        member for member in members if member.role not in (lost_role, "router")
    )
    survivors = [survivor]
    await motor_route.sync(model, survivors)
    assert model.state == ModelStateEnum.PARTIAL
    assert model.state_message == "roles not ready: router"
    assert motor_route.target.state == TargetStateEnum.UNAVAILABLE

    monkeypatch.setattr(
        ModelInstance, "all_by_field", AsyncMock(return_value=survivors)
    )
    await controllers._sync_replicas_per_role(MagicMock(), model)
    service = member_service.return_value
    created = [call.args[0][0] for call in service.batch_create.await_args_list]
    assert {member.role for member in created} == {lost_role, "router"}
    coordinator = next(member for member in created if member.role == "router")
    assert coordinator.state == ModelInstanceStateEnum.PENDING
    assert coordinator.backend == "MindIE-Motor"
    assert coordinator.group_id == survivor.group_id
    assert coordinator.pd_revision_id == survivor.pd_revision_id
    service.batch_delete.assert_not_awaited()

    router = ModelInstance.model_validate(
        coordinator,
        update={
            "id": 10,
            "state": ModelInstanceStateEnum.RUNNING,
            "worker_ip": "10.0.0.2",
            "port": 40000,
        },
    )
    await motor_route.sync(model, [survivor, router])

    assert model.state == ModelStateEnum.RUNNING
    assert model.degradations == ["ratio_unmet", "hybrid_fallback"]
    assert is_model_servable(model)
    assert motor_route.target.state == TargetStateEnum.ACTIVE
    upstreams = controllers._gateway_registrable_instances(model, [survivor, router])
    assert upstreams == [router]
    [(weight, _, registration)] = controllers.mcp_handler.model_instances_registry_list(
        upstreams
    )
    assert weight == 1
    assert registration.domain == "10.0.0.2:40000"
    assert survivor.state == ModelInstanceStateEnum.RUNNING
    assert survivor.restart_count == 0
    motor_route.restart.assert_not_awaited()


@pytest.mark.asyncio
async def test_notify_parents_publishes_recounted_counters():
    """The route snapshot republished on a target state change carries
    counters derived from the target rows, not the pre-reconcile row: the
    route row is only corrected one reconcile later (``_sync_targets``,
    triggered by this very event), and a pre-reconcile ``ready_targets``
    on the snapshot can regress watch-stream clients past the value the
    REST API already returned."""
    from gpustack.schemas.model_routes import ModelRoute, ModelRouteTarget

    controller = ModelRouteTargetController(config=MagicMock())
    target = SimpleNamespace(
        id=3,
        name="t",
        route_id=1,
        model_id=1,
        provider_id=None,
        state=TargetStateEnum.ACTIVE,
    )
    route = ModelRoute(id=1, name="r1", targets=2, ready_targets=0)
    route.route_targets = [
        ModelRouteTarget(
            id=11,
            name="r1-aaaaa",
            route_name="r1",
            route_id=1,
            model_id=1,
            state=TargetStateEnum.ACTIVE,
        ),
        ModelRouteTarget(
            id=12,
            name="r1-bbbbb",
            route_name="r1",
            route_id=1,
            model_id=2,
            state=TargetStateEnum.UNAVAILABLE,
        ),
        # an ACTIVE row retired via soft delete must not count
        ModelRouteTarget(
            id=13,
            name="r1-ccccc",
            route_name="r1",
            route_id=1,
            model_id=3,
            state=TargetStateEnum.ACTIVE,
            deleted_at=datetime(2026, 1, 1),
        ),
    ]
    published = []

    async def fake_publish(topic, event):
        published.append((topic, event))

    with (
        patch(
            "gpustack.server.controllers.ModelRoute.one_by_id",
            AsyncMock(return_value=route),
        ),
        patch(
            "gpustack.server.controllers.event_bus.publish",
            new=fake_publish,
        ),
        patch(
            "gpustack.server.controllers.notify_model_ai_proxy_change",
            AsyncMock(),
        ),
    ):
        await controller._notify_parents(
            MagicMock(),
            target,
            Event(
                type=EventType.UPDATED,
                data=target,
                changed_fields={
                    "state": (TargetStateEnum.UNAVAILABLE, TargetStateEnum.ACTIVE)
                },
            ),
        )

    assert published[0][0] == "modelroute"
    copied = published[0][1].data
    # derived from the loaded target rows, overriding the row's stale 0
    assert copied.targets == 2
    assert copied.ready_targets == 1


# --- what the "state means servable, degradation sits beside it" choice buys


@pytest.mark.asyncio
async def test_partial_is_unreachable_for_a_role_less_model():
    """PARTIAL means "members up and still unservable". A role-less model
    serves on its first ready replica, so it has no such condition — which is
    what lets the servability gate be a plain `state == RUNNING` everywhere,
    with no per-shape special case."""
    for replicas in range(0, 4):
        for ready in range(0, 4):
            for errors in range(0, 3):
                model = _model(replicas=replicas)
                instances = [_instance(i) for i in range(ready)] + [
                    _instance(100 + i, ModelInstanceStateEnum.ERROR)
                    for i in range(errors)
                ]
                await _sync(model, instances)
                assert model.state != ModelStateEnum.PARTIAL, (
                    replicas,
                    ready,
                    errors,
                )
                # And the gate still answers exactly what it answered before
                # this field existed.
                assert is_model_servable(model) is (ready > 0)


@pytest.mark.asyncio
async def test_a_group_below_its_ratio_serves_and_is_marked():
    """Every role covered but one below strength: servable, because requiring
    full staffing would take a 3P1D out of service for the whole of a
    scale-up. The shortfall is the marker's job."""
    model = _model(replicas=1, roles=_pd_roles(prefill=3, decode=1, router=1))
    await _sync(
        model,
        [
            _instance(1, role="prefill"),
            _instance(2, role="decode"),
            _instance(3, role="router"),
        ],
    )

    assert model.state == ModelStateEnum.RUNNING
    assert model.degradations == [DegradationReasonEnum.RATIO_UNMET.value]
    assert model.role_status["prefill"] == RoleStatus(desired=3, ready=1)
    assert is_model_servable(model) is True


@pytest.mark.asyncio
async def test_a_group_with_a_role_at_zero_is_not_called_degraded():
    """The marker says "serving, with less of it". A group missing a whole
    role serves nothing — PARTIAL says so — and `ratio_unmet` beside it read
    as reduced capacity for a deployment answering no requests at all.

    A count cannot tell these apart: this is two RUNNING instances either way.
    """
    model = _model(replicas=1, roles=_pd_roles(prefill=1, decode=1, router=1))
    await _sync(
        model,
        [
            _instance(1, role="prefill"),
            _instance(2, role="decode"),
            _instance(3, ModelInstanceStateEnum.ERROR, role="router"),
        ],
    )

    assert model.state == ModelStateEnum.PARTIAL
    assert model.state_message == "roles not ready: router"
    assert model.degradations is None
    assert model.ready_replicas == 2
    assert is_model_servable(model) is False


@pytest.mark.asyncio
async def test_a_group_whose_router_has_not_been_created_yet_is_not_degraded():
    """The same window, and it opens on every PD start: the router is created
    only once every GPU role has a RUNNING member (`_role_dependencies`), so
    between those two events the group is up, unservable, and not degraded."""
    model = _model(replicas=1, roles=_pd_roles(prefill=1, decode=1, router=1))
    await _sync(model, [_instance(1, role="prefill"), _instance(2, role="decode")])

    assert model.state == ModelStateEnum.PARTIAL
    assert model.degradations is None


@pytest.mark.asyncio
async def test_a_role_below_strength_beside_a_role_at_zero_still_says_nothing():
    """Both conditions at once. The shortfall is real, but reporting it while
    the group cannot serve puts two contradictory sentences on one row — and
    the actionable one is the role that is missing entirely."""
    model = _model(replicas=1, roles=_pd_roles(prefill=3, decode=1, router=1))
    await _sync(
        model,
        [
            _instance(1, role="prefill"),
            _instance(2, role="decode"),
        ],
    )

    assert model.state == ModelStateEnum.PARTIAL
    assert model.degradations is None
    assert model.role_status["prefill"] == RoleStatus(desired=3, ready=1)


@pytest.mark.asyncio
async def test_a_placement_marker_still_reports_while_unservable(monkeypatch):
    """Only the ratio is gated on serving. The rest describe placement or
    configuration and are true whether or not the deployment answers
    requests — a group whose pairing is all-remote is worth saying so about
    before it starts serving, not after."""
    model = _model(replicas=1, roles=_pd_roles(prefill=1, decode=1, router=1))
    monkeypatch.setattr(controllers, "_pairing_remote", lambda *a, **kw: True)
    await _sync(model, [_instance(1, role="prefill"), _instance(2, role="decode")])

    assert model.state == ModelStateEnum.PARTIAL
    assert model.degradations == [DegradationReasonEnum.PAIRING_REMOTE.value]


@pytest.mark.asyncio
async def test_a_group_at_full_strength_is_not_marked():
    model = _model(replicas=1, roles=_pd_roles(prefill=2, decode=1, router=1))
    await _sync(
        model,
        [
            _instance(1, role="prefill"),
            _instance(2, role="prefill"),
            _instance(3, role="decode"),
            _instance(4, role="router"),
        ],
    )

    assert model.state == ModelStateEnum.RUNNING
    assert model.degradations is None


@pytest.mark.asyncio
async def test_nothing_ready_is_not_called_degraded():
    """Otherwise every model would carry the marker throughout its first
    start, which is not a degradation but a normal beginning."""
    model = _model(replicas=3)
    await _sync(model, [_instance(1, ModelInstanceStateEnum.PENDING)])

    assert model.state == ModelStateEnum.PENDING
    assert model.degradations is None


# --- the owner has to run on the spec side too


@pytest.mark.asyncio
async def test_a_group_with_no_instances_still_gets_its_declared_shape():
    """A group parked at `replicas: 0` has no instances, so no instance event
    ever fires for it. Without a spec-side pass its `role_status` would stay
    NULL and the UI would have no declared shape to render — which the design
    requires to be present on the list response, not just the detail one."""
    model = _model(replicas=0, roles=_pd_roles(prefill=3, decode=1, router=1))
    changed, _ = await _sync(model, [])

    assert changed is True
    assert model.state == ModelStateEnum.PENDING
    assert model.role_status == {
        "prefill": RoleStatus(desired=3, ready=0),
        "decode": RoleStatus(desired=1, ready=0),
        "router": RoleStatus(desired=1, ready=0),
    }
    assert model.ready_replicas == 0
    assert model.degradations is None
    assert is_model_servable(model) is False


@pytest.mark.asyncio
async def test_desired_follows_a_spec_edit_with_no_instance_change():
    """`desired` comes from the spec, so editing `roles[].replicas` has to move
    it. On a stopped group nothing else changes, so nothing else would trigger
    the recompute."""
    model = _model(replicas=0, roles=_pd_roles(prefill=3))
    await _sync(model, [])
    assert model.role_status["prefill"].desired == 3

    model.roles[0].replicas = 5
    changed, _ = await _sync(model, [])

    assert changed is True
    assert model.role_status["prefill"].desired == 5


@pytest.mark.asyncio
async def test_a_second_pass_over_an_unchanged_model_writes_nothing():
    """What makes it safe to call the owner from both the spec side and the
    instance side: an idempotent pass behind a change gate cannot loop."""
    model = _model(replicas=1, roles=_pd_roles(prefill=1, decode=1, router=1))
    instances = [
        _instance(1, role="prefill"),
        _instance(2, role="decode"),
        _instance(3, role="router"),
    ]
    first, first_update = await _sync(model, instances)
    second, second_update = await _sync(model, instances)

    assert first is True
    assert first_update.await_count == 1
    assert second is False
    assert second_update.await_count == 0


def test_the_migration_only_writes_values_the_writer_produces():
    """The seed and the writer have to agree, or the upgrade itself puts a row
    into a state the owner would never choose. `partial`, for instance, is not
    a value `derive_model_state` returns for a role-less model, and the
    servability gate reads it as unroutable — seeding it would take every
    partially-scaled model out of service until its first reconcile."""
    import pathlib
    import re

    import gpustack

    versions = pathlib.Path(gpustack.__file__).parent / "migrations" / "versions"
    path = next(versions.glob("*f4a5b6c7d8e9*database_changes.py"))
    body = path.read_text()
    backfill = body[
        body.index("def _backfill_state") : body.index("def _add_benchmark_target_mode")
    ]
    produced = set(re.findall(r"'(pending|partial|running|error)'", backfill))
    assert produced, "no state literals found in the backfill"

    reachable = set()
    for replicas in range(0, 4):
        for ready in range(0, 4):
            for errors in range(0, 3):
                state, _ = derive_model_state(
                    _model(replicas=replicas),
                    ready_replicas=ready,
                    instance_count=ready + errors,
                    role_status=None,
                    error_count=errors,
                )
                reachable.add(state.value)

    assert produced <= reachable, (
        f"the backfill writes {sorted(produced - reachable)}, which "
        f"derive_model_state never produces for a role-less model"
    )


# --- readiness: any_per_role vs all ----------------------------------------- #


def _readiness_state(readiness, ready, desired=4):
    """A 4P1D group with `ready` prefills up, judged under one policy."""
    from gpustack.schemas.models import DisaggregationSpec, PDModeEnum

    model = _model(replicas=1, roles=_pd_roles(prefill=desired))
    if readiness is not None:
        model.disaggregation = DisaggregationSpec(
            mode=PDModeEnum.VLLM_NIXL, readiness=readiness
        )
    role_status = {
        "prefill": SimpleNamespace(desired=desired, ready=ready),
        "decode": SimpleNamespace(desired=1, ready=1),
        "router": SimpleNamespace(desired=1, ready=1),
    }
    with patch(
        "gpustack.server.controllers.upstream_registration_ready", return_value=True
    ):
        return derive_model_state(
            model,
            ready_replicas=ready + 2,
            instance_count=desired + 2,
            role_status=role_status,
            error_count=0,
        )


def test_the_default_serves_a_group_that_is_short_of_its_ratio():
    """The reason this policy is the default: requiring full staffing would
    make every scale-up an outage for its whole duration."""
    state, _ = _readiness_state("any_per_role", ready=3)
    assert state == ModelStateEnum.RUNNING


def test_readiness_all_withholds_a_group_that_is_short_of_its_ratio():
    """`readiness="all"` has to change the judgement, not merely read back: a
    3/4 prefill group is PARTIAL under it, where `any_per_role` calls the same
    group RUNNING. A setting that reads back but changes nothing is worse than
    an absent one."""
    state, message = _readiness_state("all", ready=3)
    assert state == ModelStateEnum.PARTIAL
    assert "prefill" in message


def test_readiness_all_serves_once_every_member_is_up():
    state, _ = _readiness_state("all", ready=4)
    assert state == ModelStateEnum.RUNNING


def test_a_group_with_no_disaggregation_block_uses_the_default():
    """Role-only orchestration has no `disaggregation` at all, and a row
    written before the field existed deserialises without it. Both must read
    as the forgiving policy rather than raise."""
    state, _ = _readiness_state(None, ready=3)
    assert state == ModelStateEnum.RUNNING


# --- the restart guard's release ------------------------------------------- #


@pytest.mark.asyncio
async def test_reaching_running_releases_the_restart_guard():
    """A serving deployment no longer needs to protect its replacements."""
    model = _model(roles=[RoleSpec(name="prefill", replicas=1)])
    model.restarting_since = datetime.now(timezone.utc)

    changed, _ = await _sync(model, [_instance(1, role="prefill")])

    assert changed is True
    assert model.state == ModelStateEnum.RUNNING
    assert model.restarting_since is None


@pytest.mark.asyncio
async def test_a_group_still_rebuilding_keeps_the_guard():
    """Releasing on anything short of RUNNING would reopen the window the
    guard exists for: the replacements are exactly the members that are not
    running yet."""
    model = _model(roles=[RoleSpec(name="prefill", replicas=1)])
    since = datetime.now(timezone.utc)
    model.restarting_since = since

    await _sync(model, [_instance(1, ModelInstanceStateEnum.STARTING, role="prefill")])

    assert model.state != ModelStateEnum.RUNNING
    assert model.restarting_since == since


@pytest.mark.asyncio
@pytest.mark.parametrize("with_roles", [False, True], ids=["plain", "pd"])
@pytest.mark.parametrize("with_members", [False, True], ids=["empty", "starting"])
async def test_a_stopped_deployment_releases_the_restart_guard(
    with_roles, with_members
):
    """Stop cancels a restart even when other status fields stay unchanged."""
    roles = _pd_roles(prefill=1) if with_roles else None
    model = _model(replicas=0, roles=roles)
    instances = (
        [
            _instance(
                1, ModelInstanceStateEnum.STARTING, role="prefill" if roles else None
            )
        ]
        if with_members
        else []
    )
    await _sync(model, instances)
    model.restarting_since = datetime.now(timezone.utc)

    changed, update = await _sync(model, instances)

    assert changed is True
    update.assert_awaited_once_with(model)
    assert model.restarting_since is None
    assert model.state == ModelStateEnum.PENDING

    unchanged, next_update = await _sync(model, instances)
    assert unchanged is False
    next_update.assert_not_awaited()


@pytest.mark.asyncio
async def test_an_enabled_group_with_no_replacements_keeps_the_restart_guard():
    model = _model(roles=_pd_roles(prefill=1))
    since = datetime.now(timezone.utc)
    model.restarting_since = since

    await _sync(model, [])

    assert model.state == ModelStateEnum.PENDING
    assert model.restarting_since == since


# --- the drain window, as a list row sees it ------------------------------- #


@pytest.mark.asyncio
async def test_a_drained_member_is_not_ready_but_is_still_a_member():
    """3P1D scaled to 2P1D: the three counts have to disagree, correctly.

    A drained member is deliberately left RUNNING so the decodes mid-request
    can finish pulling its KV — but the router dropped it when the window
    opened, so it is running without being reachable. Counting it as ready is
    what made the role report `3 / 2` for the length of the window, which reads
    as an edit that did not take.
    """
    model = _model(replicas=1, roles=_pd_roles(prefill=2))
    instances = _members({"prefill": 3, "decode": 1, "router": 1})
    instances[0].draining_since = datetime.now(timezone.utc)

    changed, _ = await _sync(model, instances)

    assert changed is True
    prefill = model.role_status["prefill"]
    assert (prefill.desired, prefill.ready, prefill.draining) == (2, 2, 1)
    # The model-level count is the one that keeps its pre-PD meaning: a plain
    # count of RUNNING instances, draining members and router included.
    assert model.ready_replicas == 5
    # And the group is serving throughout: the window is the whole point.
    assert model.state == ModelStateEnum.RUNNING


@pytest.mark.asyncio
async def test_a_broken_member_can_also_be_draining():
    """Not a corner — the ordinary case, and the one the counts must survive.

    Victim selection scores a member whose worker or state is bad at zero, so
    a broken member is the *first* one a scale-down picks. It is then draining
    and not RUNNING at once — absent from `ready`, present in `draining` —
    which is why `draining` cannot be derived from the other two counts and
    has to be reported in its own right.
    """
    model = _model(replicas=1, roles=_pd_roles(prefill=1, decode=1))
    instances = _members({"decode": 1, "router": 1})
    serving = _instance(10, role="prefill")
    leaving = _instance(11, role="prefill")
    broken = _instance(12, ModelInstanceStateEnum.ERROR, role="prefill")
    leaving.draining_since = datetime.now(timezone.utc)
    broken.draining_since = datetime.now(timezone.utc)

    await _sync(model, instances + [serving, leaving, broken])

    prefill = model.role_status["prefill"]
    assert (prefill.desired, prefill.ready, prefill.draining) == (1, 1, 2)
    # One member is genuinely serving the role, so the group still serves.
    assert model.state == ModelStateEnum.RUNNING


@pytest.mark.asyncio
async def test_a_settled_role_reports_nothing_draining():
    """Every member up and none leaving: the cell prints the fraction alone,
    and the reader is never shown a discrepancy that is not there."""
    model = _model(replicas=1, roles=_pd_roles(prefill=2, decode=1))
    instances = _members({"prefill": 2, "decode": 1, "router": 1})

    await _sync(model, instances)

    prefill = model.role_status["prefill"]
    assert (prefill.ready, prefill.desired) == (2, 2)
    assert all(status.draining == 0 for status in model.role_status.values())


@pytest.mark.asyncio
async def test_the_window_opening_and_closing_both_publish():
    """Both edges ride the change gate.

    Without this the UI would light up when the drain starts and stay lit: the
    reap deletes a row, and if the resulting `role_status` compared equal to
    the stored one nothing would publish the return to normal.
    """
    model = _model(replicas=1, roles=_pd_roles(prefill=2, decode=1))
    instances = _members({"prefill": 3, "decode": 1, "router": 1})
    instances[0].draining_since = datetime.now(timezone.utc)
    await _sync(model, instances)
    opened = model.role_status["prefill"]

    # The window closes the only way it can: the member is gone.
    changed, _ = await _sync(model, instances[1:])

    assert opened.draining == 1
    assert changed is True
    assert model.role_status["prefill"].draining == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("prefill_ready", [True, False])
async def test_membership_refresh_reason_waits_for_router_dependencies(prefill_ready):
    from gpustack.server.pd import membership as pd_membership

    model = _model(roles=_pd_roles(prefill=1))
    reason = "router membership changed; rebuilding router"
    pd_membership.record(
        model.id, pd_membership.MembershipOutcome(ok=False, reason=reason)
    )
    try:
        with patch(
            "gpustack.server.controllers._reconcile_router_membership", AsyncMock()
        ):
            prefill_state = (
                ModelInstanceStateEnum.RUNNING
                if prefill_ready
                else ModelInstanceStateEnum.ERROR
            )
            await _sync(
                model,
                [
                    _instance(1, prefill_state, role="prefill"),
                    _instance(2, role="decode"),
                ],
            )
        assert model.state == ModelStateEnum.PARTIAL
        if prefill_ready:
            assert reason in model.state_message
        else:
            assert model.state_message == "roles not ready: prefill, router"
    finally:
        pd_membership.forget(model.id)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "binding,live_restart,runtime_restart,replace",
    [
        ("v1", True, True, True),
        ("v1", False, False, False),
        ("bound", True, False, False),
        ("bound", False, True, True),
        ("superseded", True, True, False),
    ],
)
async def test_unreadable_router_recovery_respects_its_execution_binding(
    binding, live_restart, runtime_restart, replace
):
    from gpustack.server.pd import membership as pd_membership

    model = _model(
        roles=_pd_roles(prefill=1),
        disaggregation=DisaggregationSpec(mode="vllm-nixl"),
        restart_on_error=live_restart,
    )
    members = _members({"prefill": 1, "decode": 1, "router": 1})
    for member in members:
        member.group_id = "1-current"
    if binding in ("bound", "superseded"):
        model.pd_revision_state = PDRevisionState(
            running_revision_id=11,
            target_revision_id=12 if binding == "superseded" else None,
            execution_id="new" if binding == "superseded" else "current",
        )
        for member in members:
            member.pd_revision_id = 11

    runtime = model.model_copy(update={"restart_on_error": runtime_restart})
    outcome = pd_membership.MembershipOutcome(
        ok=False, reason="membership read failed", unreadable=True
    )
    for _ in range(pd_membership.RESTART_AFTER_UNREADABLE_PASSES):
        pd_membership.record(model.id, outcome)
    try:
        with (
            patch.object(controllers, "_reconcile_router_membership", AsyncMock()),
            patch.object(
                controllers, "load_pd_execution_model", AsyncMock(return_value=runtime)
            ),
            patch.object(
                controllers, "model_members_stale", AsyncMock(return_value=False)
            ),
            patch.object(
                controllers.ModelInstanceService, "delete", AsyncMock()
            ) as delete,
            patch.object(controllers, "reconcile_route_target_states", AsyncMock()),
        ):
            await _sync(model, members)
        if replace:
            delete.assert_awaited_once_with(members[-1])
        else:
            delete.assert_not_awaited()
        assert pd_membership.should_restart_router(model.id) is not replace
    finally:
        pd_membership.forget(model.id)


@pytest.mark.asyncio
@pytest.mark.parametrize("replicas", [0, 1])
async def test_pending_managed_stop_keeps_the_restart_guard(replicas):
    model = _model(replicas=replicas)
    since = datetime.now(timezone.utc)
    model.restarting_since = since
    instance = _instance(1)
    instance.draining_since = since
    instance.distributed_servers = DistributedServers(workloads=[])
    await _sync(model, [instance])
    assert model.restarting_since == since


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'missing', ['none', 'not_ready', 'headless', 'worker', 'error', 'draining']
)
async def test_managed_readiness_requires_whole_manifest(monkeypatch, missing):
    from gpustack.schemas.models import (
        ModelInstanceWorkload,
        ModelInstanceSubordinateWorker,
    )
    from gpustack.schemas.workers import WorkerStateEnum
    from gpustack.server.services import ModelInstanceService
    from tests.utils.model import new_model_instance_workload

    mi = _instance(1, state=ModelInstanceStateEnum.STARTING)
    mi.worker_id = 1
    mi.distributed_servers = DistributedServers(
        workloads=[
            ModelInstanceWorkload.model_validate(
                new_model_instance_workload(
                    worker_id=w,
                    node_rank=w - 1,
                    state='running',
                    dp_rank_placements=[
                        dict(
                            dp_rank=0,
                            node_rank=w - 1,
                            gpu_indexes=[0],
                            **(dict(api_port=41000, ready=True) if w == 1 else {}),
                        )
                    ],
                )
            )
            for w in (1, 2)
        ],
        subordinate_workers=[ModelInstanceSubordinateWorker(worker_id=2)],
    )
    if missing == 'not_ready':
        mi.distributed_servers.workloads[0].dp_rank_placements[0].ready = False
    elif missing == 'headless':
        mi.distributed_servers.workloads.pop()
    elif missing == 'error':
        mi.state = ModelInstanceStateEnum.ERROR
    elif missing == 'draining':
        mi.draining_since = datetime.now(timezone.utc)
    session = MagicMock(commit=AsyncMock())
    monkeypatch.setattr(ModelInstance, 'one_by_id', AsyncMock(return_value=mi))
    worker_lookup = AsyncMock(
        return_value=[
            SimpleNamespace(
                id=worker_id,
                state=(
                    WorkerStateEnum.UNREACHABLE
                    if missing == 'worker'
                    else WorkerStateEnum.READY
                ),
                deleted_at=None,
                unreachable=missing == 'worker',
                heartbeat_time=datetime.now(timezone.utc),
            )
            for worker_id in (1, 2)
        ]
    )
    monkeypatch.setattr(controllers.Worker, 'all_by_ids', worker_lookup)
    service = ModelInstanceService(session)
    service.update = AsyncMock()
    await service.reconcile_managed_instance(mi.id, 0, allow_restart=False)
    if missing == 'none':
        assert (
            service.update.await_args.args[1]['state'] == ModelInstanceStateEnum.RUNNING
        )
    else:
        service.update.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('missing', ['none', 'api', 'headless', 'member', 'worker'])
async def test_hybrid_readiness_requires_all_tasks_and_actual_apis(
    monkeypatch, missing
):
    from gpustack.server.services import ModelInstanceService
    from gpustack.schemas.models import ModelInstanceSubordinateWorker
    from tests.utils.model import new_hybrid_workload

    mi = _instance(1, state=ModelInstanceStateEnum.STARTING)
    mi.worker_id = 1
    tasks = [new_hybrid_workload(w, headless=w == 2, state='running') for w in (1, 2)]
    tasks[0]['component']['ready'] = missing != 'api'
    if missing == 'headless':
        tasks[1]['state'] = 'unknown'
    if missing == 'member':
        tasks.pop()
    mi.distributed_servers = DistributedServers(
        workloads=tasks,
        subordinate_workers=[ModelInstanceSubordinateWorker(worker_id=2)],
    )
    monkeypatch.setattr(ModelInstance, 'one_by_id', AsyncMock(return_value=mi))
    service = ModelInstanceService(MagicMock(commit=AsyncMock()))
    service._managed_workers_ready = AsyncMock(return_value=missing != 'worker')
    service._managed_smg_reconcile = AsyncMock(
        side_effect=AssertionError('Hybrid is not SGLang')
    )
    service.update = AsyncMock()
    await service.reconcile_managed_instance(mi.id, 0, allow_restart=False)
    if missing == 'none':
        assert (
            service.update.await_args.args[1]['state'] == ModelInstanceStateEnum.RUNNING
        )
    else:
        service.update.assert_not_awaited()


@pytest.mark.asyncio
async def test_sync_model_status_degrades_on_pd_plan_conflict(monkeypatch):
    from gpustack.api.exceptions import ConflictException
    from gpustack.schemas.models import (
        DisaggregationSpec,
        PDModeEnum,
        PDRevisionState,
    )
    from gpustack.server.pd import membership as pd_membership

    model = _model(
        replicas=1,
        roles=_pd_roles(prefill=1, decode=1),
        disaggregation=DisaggregationSpec(mode=PDModeEnum.VLLM_NIXL),
        pd_revision_state=PDRevisionState(
            running_revision_id=10, execution_id="exec-1"
        ),
    )
    instances = _members({"prefill": 1, "decode": 1, "router": 1})
    for instance in instances:
        instance.group_id = "1-exec-1"
    instances[0].pd_revision_id = 10
    instances[1].pd_revision_id = 11
    instances[2].pd_revision_id = 10

    reconcile = AsyncMock()
    monkeypatch.setattr(controllers, "_reconcile_router_membership", reconcile)
    monkeypatch.setattr(
        controllers, "model_members_stale", AsyncMock(return_value=False)
    )
    try:
        await _sync(model, instances)
        reconcile.assert_not_awaited()
        assert model.ready_replicas == 3
        assert model.state == ModelStateEnum.PARTIAL
        assert "conflicting revision bindings" in (model.state_message or "")

        session = MagicMock()
        monkeypatch.setattr(
            ModelInstance, "all_by_field", AsyncMock(return_value=instances)
        )
        assert await controllers._router_membership_due(session, model) is None

        # Also verify unavailable bound plan degrades cleanly rather than raising.
        instances[1].pd_revision_id = 10
        monkeypatch.setattr(
            controllers,
            "load_pd_execution_model",
            AsyncMock(
                side_effect=ConflictException(
                    message="The bound PD plan is unavailable"
                )
            ),
        )
        await _sync(model, instances)
        assert model.state == ModelStateEnum.PARTIAL
        assert "The bound PD plan is unavailable" in (model.state_message or "")
        assert await controllers._router_membership_due(session, model) is None
    finally:
        pd_membership.forget(model.id)
