"""Per-model reconcile debouncing.

For a role-bearing model this is a correctness requirement, not a throughput
one. The trigger chain is "instance DELETED -> Model UPDATED -> reconcile", so
retiring a 4P4D generation is nine deletions and nine reconciles — and every
middle one observes a group short of members. Reconciling on each recreates
what the deletion is halfway through removing.

The coalescing policy carries the load here, and the part worth pinning is that
it is NOT plain latest-wins: `notify_model_route_target` decides whether to
publish by asking which fields moved, so keeping only the newest event's
`changed_fields` silently drops the notification an earlier event carried.
"""

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel.ext.asyncio.session import AsyncSession
from gpustack.api.exceptions import ConflictException

from gpustack.config.config import Config
from gpustack.schemas.config import GatewayModeEnum, ModelInstanceProxyModeEnum
from gpustack.schemas.inference_backend import InferenceBackend
from gpustack.schemas.models import (
    BackendEnum,
    ComputedResourceClaim,
    DegradationReasonEnum,
    DisaggregationSpec,
    DistributedServerCoordinateModeEnum,
    DistributedServers,
    Model,
    ModelInstance,
    ModelInstanceCreate,
    ModelInstanceStateEnum,
    ModelInstanceSubordinateWorker,
    ModelInstanceWorkload,
    ModelInstanceWorkloadStateEnum,
    ModelRouteTarget,
    PDModeEnum,
    PDRevisionState,
    RoleSpec,
    SourceEnum,
)
from gpustack.server.pd import membership as pd_membership
from gpustack.server.bus import Event, EventBus, EventType
from gpustack.server.controllers import ModelController, ModelInstanceController
from gpustack.server.services import ModelInstanceService, WorkerService
from gpustack.server.workqueue import WorkEvent, WorkEventType
from gpustack.utils.model_instance_workers import managed_workload_serving_apis
from tests.utils.model import new_model_instance, new_model_instance_workload


def _controller() -> ModelController:
    config = Config(
        token="t",
        jwt_secret_key="s",
        gateway_mode=GatewayModeEnum.disabled,
        data_dir="/tmp/gpustack-test",
    )
    return ModelController(config)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'unavailable', ['none', 'missing', 'deleted', 'unreachable', 'offline', 'not_ready']
)
async def test_managed_worker_readiness_uses_one_fresh_complete_batch(unavailable):
    from gpustack.schemas.workers import Worker

    rows = [
        SimpleNamespace(
            id=id_,
            deleted_at=None,
            unreachable=False,
            state='maintenance' if id_ == 2 else 'ready',
            heartbeat_time=datetime.now(timezone.utc),
        )
        for id_ in (1, 2)
    ]
    if unavailable == 'missing':
        rows.pop()
    elif unavailable == 'deleted':
        rows[-1].deleted_at = datetime.now(timezone.utc)
    elif unavailable == 'unreachable':
        rows[-1].unreachable = True
    elif unavailable == 'offline':
        rows[-1].heartbeat_time = datetime.now(timezone.utc) - timedelta(days=1)
    elif unavailable == 'not_ready':
        rows[-1].state = 'not_ready'
    session = MagicMock()
    service = ModelInstanceService(session)
    with (
        patch.object(Worker, 'all_by_ids', AsyncMock(return_value=rows)) as batch,
        patch.object(Worker, 'one_by_id', AsyncMock()) as single,
    ):
        assert await service._managed_workers_ready({1, 2}) == (unavailable == 'none')
        batch.assert_awaited_once_with(session, {1, 2}, refresh=True)
        single.assert_not_awaited()


@pytest.mark.asyncio
async def test_managed_readiness_requires_an_instance_manifest():
    instance = new_model_instance(1, 'legacy', 1, worker_id=1)
    service = ModelInstanceService(MagicMock())

    assert not await service._managed_instance_ready(instance, [])
    assert not await service._managed_workers_ready({1}, instance=instance)


def _work(model_id, type_, changed_fields, changes_unknown=False):
    return WorkEvent(
        keys=(model_id,),
        type=type_,
        object=Event(
            type=EventType.UPDATED,
            data=SimpleNamespace(id=model_id, name="m"),
            changed_fields=changed_fields,
            changes_unknown=changes_unknown,
        ),
    )


# --- the coalescing policy ------------------------------------------------- #


def test_the_newest_row_wins():
    merge = ModelController._merge_events
    older = _work(1, WorkEventType.MODIFIED, {"replicas": (1, 2)})
    newer = _work(1, WorkEventType.MODIFIED, {"replicas": (2, 3)})

    merged = merge(older, newer)

    assert merged.object.data is newer.object.data


def test_the_merge_leaves_the_bus_owned_events_untouched():
    """The bus hands every subscriber the same ``Event`` instance, the API
    watch streams included, so a merge written onto ``new_event`` would
    rewrite the delta another subscriber is about to serialize. The merged
    payload is a copy; the inputs keep the deltas they arrived with."""
    merge = ModelController._merge_events
    older = _work(1, WorkEventType.MODIFIED, {"state": ("pending", "running")})
    newer = _work(1, WorkEventType.MODIFIED, {"description": ("a", "b")})

    merged = merge(older, newer)

    assert merged.object is not newer.object
    assert set(merged.object.changed_fields) == {"state", "description"}
    assert older.object.changed_fields == {"state": ("pending", "running")}
    assert newer.object.changed_fields == {"description": ("a", "b")}


def test_changed_fields_are_unioned_not_replaced():
    """The reason this is not latest-wins. A `state` transition followed by an
    unrelated edit would otherwise leave the gateway holding a target it was
    never told to update."""
    merge = ModelController._merge_events
    older = _work(1, WorkEventType.MODIFIED, {"state": ("pending", "running")})
    newer = _work(1, WorkEventType.MODIFIED, {"description": ("a", "b")})

    merged = merge(older, newer)

    assert set(merged.object.changed_fields) == {"state", "description"}


def test_a_field_that_moved_twice_keeps_the_whole_span():
    """One reconcile of everything since the last one means the pair has to
    describe the span, not its final step."""
    merge = ModelController._merge_events
    older = _work(1, WorkEventType.MODIFIED, {"ready_replicas": (0, 1)})
    newer = _work(1, WorkEventType.MODIFIED, {"ready_replicas": (1, 3)})

    merged = merge(older, newer)

    assert merged.object.changed_fields["ready_replicas"] == (0, 3)


def test_a_pending_deleted_is_sticky():
    """A row that is gone must not be reconciled as if merely updated."""
    merge = ModelController._merge_events
    deleted = _work(1, WorkEventType.DELETED, {})
    updated = _work(1, WorkEventType.MODIFIED, {"replicas": (1, 2)})

    assert merge(deleted, updated) is deleted


@pytest.mark.parametrize("bare_fields", [None, {}])
@pytest.mark.parametrize("bare_first", [True, False])
def test_a_bare_event_is_sticky_under_coalescing(bare_first, bare_fields):
    """A bare event coalesced with a field-carrying one stays bare.

    Consumers treat an empty/None ``changed_fields`` as "unknown changes,
    act anyway" -- the coordinator drops the wire field and the status
    change-gate absorbs the diff. Narrowing the merged event back to the
    fielded side's delta would drop the route notification the bare
    event was carrying, whichever order the two arrive in. Bare usually
    arrives as ``{}`` (``Event`` defaults it), so both spellings are
    covered."""
    merge = ModelController._merge_events
    bare = _work(1, WorkEventType.MODIFIED, bare_fields)
    fielded = _work(1, WorkEventType.MODIFIED, {"description": ("a", "b")})

    older, newer = (bare, fielded) if bare_first else (fielded, bare)
    merged = merge(older, newer)

    assert merged.object.data is newer.object.data
    assert not merged.object.changed_fields
    # The fielded side keeps its own delta; only the merged copy is bare.
    fielded_delta = {"description": ("a", "b")}
    assert fielded.object.changed_fields == fielded_delta


@pytest.mark.parametrize("unknown_first", [True, False])
def test_an_unknown_diff_is_sticky_under_coalescing(unknown_first):
    """A fielded event flagged ``changes_unknown`` merges to bare.

    The bus sets the flag when a coalesced update lost a known history --
    a bare event followed by a fielded one leaves a complete diff for the
    fielded side's fields and no record of what the bare one carried.
    Unioning it with a later complete diff would outvote the flag, and the
    gates that read "may have moved" off bareness would skip the pass."""
    merge = ModelController._merge_events
    unknown = _work(
        1, WorkEventType.MODIFIED, {"description": ("a", "b")}, changes_unknown=True
    )
    complete = _work(1, WorkEventType.MODIFIED, {"name": ("a", "b")})

    older, newer = (unknown, complete) if unknown_first else (complete, unknown)
    merged = merge(older, newer)

    assert merged.object.data is newer.object.data
    assert not merged.object.changed_fields
    assert unknown.object.changed_fields == {"description": ("a", "b")}
    assert complete.object.changed_fields == {"name": ("a", "b")}


@pytest.mark.parametrize("bare_fields", [None, {}])
def test_a_bare_merge_keeps_the_decision_catalogue_gate_open(bare_fields):
    """Merging a categories removal with a bare event must still sync.

    The decision catalogue skips non-decision models unless the event
    carries the categories change; a bare merge drops that delta, so the
    gate has to treat bare as "may have moved" or the entry goes stale
    with nothing periodic to rebuild it."""
    controller = _controller()
    merge = ModelController._merge_events
    fielded = _work(1, WorkEventType.MODIFIED, {"categories": (["decision"], [])})
    bare = _work(1, WorkEventType.MODIFIED, bare_fields)

    merged = merge(fielded, bare)
    # The row already settled without the category, so only the merged
    # event can say what moved.
    model = Model(id=1, name="m", categories=[])

    assert controller._affects_decision_catalogue(model, merged.object)


def test_an_unknown_diff_keeps_the_decision_catalogue_gate_open():
    """A ``changes_unknown`` event with an unrelated field delta still syncs.

    The flag is the bus's record that a lost history rode along with this
    event; the surviving delta names fields the catalogue does not read,
    so gating on the delta alone would leave the entry stale."""
    controller = _controller()
    model = Model(id=1, name="m", categories=[])
    event = Event(
        type=EventType.UPDATED,
        data=model,
        changed_fields={"description": ("a", "b")},
        changes_unknown=True,
    )

    assert controller._affects_decision_catalogue(model, event)


def test_a_deleted_upgrades_whatever_is_pending():
    merge = ModelController._merge_events
    updated = _work(1, WorkEventType.MODIFIED, {"replicas": (1, 2)})
    deleted = _work(1, WorkEventType.DELETED, {})

    assert merge(updated, deleted) is deleted


# --- the burst it exists to absorb ----------------------------------------- #


@pytest.mark.asyncio
async def test_a_burst_of_deletions_reconciles_once():
    """Nine members going away is nine bus events. Nine reconciles would each
    see an incomplete group; one reconcile sees the settled state."""
    controller = _controller()
    for _ in range(9):
        controller._queue.add(
            _work(1, WorkEventType.MODIFIED, {"ready_replicas": (1, 0)})
        )

    assert len(controller._queue) == 1


@pytest.mark.asyncio
async def test_different_models_are_not_collapsed_together():
    """Keyed per model, so one busy model cannot delay another."""
    controller = _controller()
    controller._queue.add(_work(1, WorkEventType.MODIFIED, {"replicas": (1, 2)}))
    controller._queue.add(_work(2, WorkEventType.MODIFIED, {"replicas": (1, 2)}))

    assert len(controller._queue) == 2


@pytest.mark.asyncio
async def test_one_models_events_reconcile_serially():
    """`sync_replicas` reads the instance set and then writes to it, so two
    passes overlapping on one model would both see the pre-write count and
    both create."""
    controller = _controller()
    running = []
    peak = 0

    async def _slow_reconcile(event):
        nonlocal peak
        running.append(1)
        peak = max(peak, len(running))
        await asyncio.sleep(0.01)
        running.pop()

    with patch.object(controller, "_reconcile", AsyncMock(side_effect=_slow_reconcile)):
        dispatch = asyncio.create_task(controller._dispatch())
        for i in range(4):
            controller._queue.add(
                _work(1, WorkEventType.MODIFIED, {"replicas": (i, i + 1)})
            )
            await asyncio.sleep(0.005)
        await asyncio.sleep(0.1)
        dispatch.cancel()
        await asyncio.gather(dispatch, return_exceptions=True)

    assert peak == 1, "two reconciles of one model overlapped"


@pytest.mark.asyncio
async def test_a_failed_reconcile_is_retried_with_backoff():
    controller = _controller()

    with patch.object(
        controller, "_reconcile", AsyncMock(side_effect=RuntimeError("boom"))
    ):
        await controller._process(
            _work(1, WorkEventType.MODIFIED, {"replicas": (1, 2)})
        )

    assert controller._queue.failures((1,)) == 1


@pytest.mark.asyncio
async def test_a_successful_reconcile_clears_the_backoff():
    controller = _controller()
    event = _work(1, WorkEventType.MODIFIED, {"replicas": (1, 2)})

    with patch.object(
        controller, "_reconcile", AsyncMock(side_effect=RuntimeError("boom"))
    ):
        await controller._process(event)
    with patch.object(controller, "_reconcile", AsyncMock()):
        await controller._process(event)

    assert controller._queue.failures((1,)) == 0


@pytest.mark.asyncio
async def test_id_only_delete_preserves_model_reconciliation(monkeypatch):
    from gpustack.mixins import active_record
    from gpustack.server import controllers, db
    from gpustack.server.coordinator.cache import ChangeDetector

    controller = _controller()
    bus = EventBus()
    detector = ChangeDetector("model")
    subscribed = asyncio.Event()
    loop = asyncio.get_running_loop()
    forgotten = loop.create_future()
    created = loop.create_future()
    model = Model(
        id=2,
        name="m",
        replicas=1,
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/repo",
        owner_principal_id=1,
        cluster_id=1,
    )

    @asynccontextmanager
    async def session():
        yield MagicMock(commit=AsyncMock())

    async def initial_models(**kwargs):
        subscribed.set()
        return []

    def find_model(session, model_id, **kwargs):
        return model if model_id == model.id else None

    monkeypatch.setattr(active_record, "event_bus", bus)
    monkeypatch.setattr("gpustack.server.bus.get_change_detector", lambda _: detector)
    monkeypatch.setattr(db, "async_session", session)
    monkeypatch.setattr(controllers, "async_session", session)
    monkeypatch.setattr(Model, "cached_all", initial_models)
    monkeypatch.setattr(Model, "one_by_id", AsyncMock(side_effect=find_model))
    monkeypatch.setattr(ModelInstance, "all_by_field", AsyncMock(return_value=[]))
    monkeypatch.setattr(controllers.pd_membership, "forget", forgotten.set_result)
    monkeypatch.setattr(controllers, "sync_model_status", AsyncMock())
    monkeypatch.setattr(controller, "_sync_model_gateway", AsyncMock())
    monkeypatch.setattr(
        ModelInstanceService, "create", AsyncMock(side_effect=created.set_result)
    )

    task = asyncio.create_task(controller.start())

    async def observe(result):
        done, _ = await asyncio.wait(
            (task, result), timeout=2, return_when=asyncio.FIRST_COMPLETED
        )
        if task in done:
            await task
        assert result in done
        return result.result()

    try:
        await asyncio.wait_for(subscribed.wait(), timeout=2)
        deleted_id = 1
        await bus._process_coordinator_event(
            Event(type=EventType.DELETED, data={"id": deleted_id}), "model"
        )
        assert await observe(forgotten) == deleted_id

        await bus._process_coordinator_event(
            Event(type=EventType.CREATED, data={"id": model.id}), "model"
        )
        instance = await observe(created)
        assert instance.model_id == model.id
        assert instance.state == ModelInstanceStateEnum.PENDING
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


# --- the one pass this controller books for itself ------------------------- #


async def _reconcile_once(
    controller, drain_due, recovery_due=None, *, status_elapsed=0
):
    """Drive one `_reconcile` with everything after `sync_replicas` stubbed.

    `_reconcile` swallows its own exceptions, so a half-built harness would
    show up as a booking that silently never happened rather than as an error.
    Everything it touches is patched for that reason.
    """
    model = Model(
        id=1,
        name="m",
        replicas=1,
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/repo",
        owner_principal_id=1,
        cluster_id=1,
    )

    @asynccontextmanager
    async def _session():
        yield MagicMock(commit=AsyncMock())

    # Advance only the controller's clock, leaving the real event loop running.
    now = 100.0
    loop = SimpleNamespace(time=lambda: now)

    async def _sync_status(_session, _model):
        nonlocal now
        now += status_elapsed

    with (
        patch(
            "gpustack.server.controllers.asyncio",
            SimpleNamespace(get_running_loop=lambda: loop),
        ),
        patch("gpustack.server.controllers.async_session", _session),
        patch(
            "gpustack.server.controllers.sync_replicas",
            AsyncMock(return_value=drain_due),
        ),
        patch(
            "gpustack.server.controllers.Model.one_by_id",
            AsyncMock(return_value=model),
        ),
        patch("gpustack.server.controllers.sync_model_status", _sync_status),
        patch("gpustack.server.controllers.notify_model_route_target", AsyncMock()),
        patch("gpustack.server.controllers.sync_categories_and_meta", AsyncMock()),
        patch.object(controller, "_ensure_model_mcp_bridge", AsyncMock()),
        patch.object(controller, "_sync_model_ai_proxy", AsyncMock()),
        patch.object(
            controller,
            "_sync_managed_model_instances",
            AsyncMock(return_value=recovery_due),
        ),
        patch.object(controller._queue, "add_after") as add_after,
    ):
        await controller._reconcile(
            Event(type=EventType.UPDATED, data=model, changed_fields={})
        )
    return add_after


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "prefill_backend, same_layout, skip_evaluation, family_status",
    [
        pytest.param(None, False, False, [(None, True)], id="builtin"),
        pytest.param(
            "vendor-vllm",
            False,
            False,
            [(BackendEnum.VLLM, True), (None, False)],
            id="independent-declaration-removed",
        ),
        pytest.param(
            "vendor-vllm",
            False,
            False,
            [(BackendEnum.VLLM, True), (BackendEnum.SGLANG, False)],
            id="independent-declaration-switched",
        ),
        pytest.param(
            "vendor-vllm", True, False, [(BackendEnum.VLLM, False)], id="same-layout"
        ),
        pytest.param(
            "vendor-vllm",
            False,
            True,
            [(BackendEnum.VLLM, False)],
            id="skip-evaluation",
        ),
    ],
)
async def test_instance_reconcile_publishes_scoped_pairing_status(
    monkeypatch, prefill_backend, same_layout, skip_evaluation, family_status
):
    layout = {"VLLM_KV_CACHE_LAYOUT": "LBHNC"}
    model = Model(
        id=5658,
        name="pd",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/repo",
        owner_principal_id=1,
        backend=BackendEnum.VLLM,
        disaggregation=DisaggregationSpec(mode=PDModeEnum.VLLM_NIXL),
        roles=[
            RoleSpec(name="prefill", replicas=1, backend=prefill_backend, env=layout),
            RoleSpec(name="decode", replicas=1, env=layout if same_layout else None),
            RoleSpec(name="router", replicas=1),
        ],
        env={"GPUSTACK_SKIP_MODEL_EVALUATION": "1"} if skip_evaluation else None,
    )
    instance = new_model_instance(1, "prefill", model.id)
    instance.role = "prefill"
    # A progress event reaches status sync without entering group recovery.
    event = Event(
        type=EventType.UPDATED,
        data=instance,
        changed_fields={"download_progress": (0, 10)},
    )
    controller = ModelInstanceController(_controller()._config)
    session = MagicMock(spec=AsyncSession)
    session.__aenter__.return_value = session
    monkeypatch.setattr("gpustack.server.controllers.async_session", lambda: session)
    monkeypatch.setattr(Model, "one_by_id", AsyncMock(return_value=model))
    monkeypatch.setattr(
        ModelInstance, "all_by_field", AsyncMock(return_value=[instance])
    )
    monkeypatch.setattr(ModelRouteTarget, "all_by_fields", AsyncMock(return_value=[]))
    catalog = AsyncMock()
    monkeypatch.setattr(InferenceBackend, "cached_all", catalog)
    try:
        with patch.object(Model, "update", autospec=True) as write:
            for family, unverified in family_status:
                catalog.return_value = (
                    [
                        InferenceBackend(
                            backend_name=prefill_backend,
                            owner_principal_id=model.owner_principal_id,
                            backend_family=family,
                        ),
                        InferenceBackend(
                            backend_name=prefill_backend,
                            owner_principal_id=2,
                            backend_family=BackendEnum.VLLM,
                        ),
                    ]
                    if prefill_backend
                    else []
                )
                await controller._reconcile(event)

                write.assert_awaited_once_with(model, session, None, auto_commit=True)
                assert model.degradations == (
                    [DegradationReasonEnum.PAIRING_UNVERIFIED.value]
                    if unverified
                    else None
                )
                assert model.backend == BackendEnum.VLLM
                assert model.roles[0].backend == prefill_backend
                write.reset_mock()
    finally:
        pd_membership.forget(model.id)


@pytest.mark.asyncio
async def test_an_open_drain_window_books_its_own_reap():
    """Nothing else would arrive.

    A member marked for drain changes no field `sync_model_status` publishes,
    so the mark produces no Model event, and a deployment that has settled
    produces none either. `_reap_drained` runs off this loop, so without the
    booking the window expires against a reconcile that never comes and the
    member holds its accelerators until someone happens to edit the model.
    """
    add_after = await _reconcile_once(_controller(), drain_due=42.0)

    add_after.assert_called_once()
    booked_event, delay = add_after.call_args[0]
    assert delay == 42.0
    assert booked_event.keys == (1,)


@pytest.mark.asyncio
async def test_nothing_draining_books_nothing():
    """The booking is the exception, not the routine: an ordinary reconcile
    must leave no timer behind, or every settled model would hold one."""
    add_after = await _reconcile_once(_controller(), drain_due=None)

    add_after.assert_not_called()


@pytest.mark.asyncio
async def test_replica_lock_is_released_before_the_status_pass():
    """`sync_replicas` locks the Model row; the status pass dials routers."""
    model = Model(
        id=1,
        name="m",
        replicas=1,
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/repo",
        owner_principal_id=1,
        cluster_id=1,
    )
    controller = _controller()
    order = []
    session = MagicMock(commit=AsyncMock(side_effect=lambda: order.append("commit")))

    @asynccontextmanager
    async def _session():
        yield session

    async def replicas(*args):
        order.append("sync_replicas")

    async def status(*args):
        order.append("sync_model_status")

    with (
        patch("gpustack.server.controllers.async_session", _session),
        patch("gpustack.server.controllers.sync_replicas", replicas),
        patch(
            "gpustack.server.controllers.Model.one_by_id",
            AsyncMock(return_value=model),
        ),
        patch("gpustack.server.controllers.sync_model_status", status),
        patch(
            "gpustack.server.controllers._router_membership_due",
            AsyncMock(return_value=None),
        ),
        patch("gpustack.server.controllers.notify_model_route_target", AsyncMock()),
        patch("gpustack.server.controllers.sync_categories_and_meta", AsyncMock()),
        patch.object(controller, "_ensure_model_mcp_bridge", AsyncMock()),
        patch.object(controller, "_sync_model_ai_proxy", AsyncMock()),
        patch.object(
            controller, "_sync_managed_model_instances", AsyncMock(return_value=None)
        ),
    ):
        await controller._reconcile(
            Event(type=EventType.UPDATED, data=model, changed_fields={})
        )
    assert order[:3] == ["sync_replicas", "commit", "sync_model_status"]


def _freeze_service_clock(
    monkeypatch, now: datetime = datetime(2026, 1, 1, tzinfo=timezone.utc)
) -> datetime:
    from gpustack.server import services

    class _FrozenDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return now.replace(tzinfo=None) if tz is None else now.astimezone(tz)

    monkeypatch.setattr(services, "datetime", _FrozenDateTime)
    return now


@pytest.fixture
def managed_recovery(monkeypatch):
    monkeypatch.setattr(InferenceBackend, "one_by_fields", AsyncMock(return_value=None))
    model = Model(
        id=1,
        name="m",
        replicas=1,
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/repo",
        cluster_id=1,
        restart_on_error=True,
    )
    instance = new_model_instance(
        1,
        "mi",
        model.id,
        worker_id=1,
        state=ModelInstanceStateEnum.RUNNING,
        gpu_indexes=[0],
        computed_resource_claim=ComputedResourceClaim(vram={0: 1024}),
    )
    instance.port = 40000
    instance.ports = [40000]
    instance.distributed_servers = DistributedServers(
        subordinate_workers=[
            ModelInstanceSubordinateWorker(worker_id=2, gpu_indexes=[0])
        ],
        workloads=[
            ModelInstanceWorkload.model_validate(
                new_model_instance_workload(
                    worker_id=worker_id, node_rank=worker_id - 1, state="running"
                )
            )
            for worker_id in (1, 2)
        ],
    )
    session = AsyncMock()
    session.get.side_effect = lambda cls, key, **kwargs: (
        instance if cls is ModelInstance else model if cls is Model else None
    )
    worker_lookup = AsyncMock(return_value=None)
    monkeypatch.setattr(WorkerService, 'get_by_id', worker_lookup)

    async def update(row, source=None):
        for key, value in (source or {}).items():
            setattr(row, key, value)
        await session.commit()

    with patch.object(
        ModelInstanceService, "update", AsyncMock(side_effect=update)
    ) as write:
        yield SimpleNamespace(
            model=model,
            instance=instance,
            session=session,
            service=ModelInstanceService(session),
            write=write,
            worker_lookup=worker_lookup,
        )


@pytest.fixture
def legacy_recovery(managed_recovery):
    ctx = managed_recovery
    ctx.model.backend = BackendEnum.VLLM
    ctx.instance.backend = BackendEnum.VLLM
    ctx.instance.distributed_servers.workloads = None
    ctx.instance.distributed_servers.orchestration_mode = 'legacy'
    ctx.instance.distributed_servers.mode = (
        DistributedServerCoordinateModeEnum.INITIALIZE_LATER
    )
    return ctx


@pytest.mark.asyncio
@pytest.mark.parametrize("binding", ["unbound", "active", "superseded"])
async def test_managed_pd_retry_obeys_running_plan_and_allows_unbound_v23(
    managed_recovery, monkeypatch, binding
):
    from gpustack.server.pd import runtime as pd_runtime
    from gpustack.validation.scheduler import EngineValidation

    ctx = managed_recovery
    ctx.model.disaggregation = DisaggregationSpec(mode="vllm-nixl")
    ctx.model.pd_revision_state = (
        None
        if binding == "unbound"
        else PDRevisionState(
            running_revision_id=11,
            target_revision_id=12 if binding == "superseded" else None,
            execution_id="next" if binding == "superseded" else "running",
        )
    )
    ctx.instance.group_id = "1-running"
    ctx.instance.role = "prefill"
    decision = EngineValidation(mode="warn", warnings=["placement rule"])
    ctx.instance.scheduler_validation_result = decision.model_copy(deep=True)
    if binding != "unbound":
        ctx.instance.pd_revision_id = 11
        ctx.model.stale = True
        ctx.model.restart_on_error = False
    ctx.instance.state = ModelInstanceStateEnum.ERROR
    for workload in ctx.instance.distributed_servers.workloads:
        workload.state = ModelInstanceWorkloadStateEnum.STOPPED
    frozen = ctx.model.model_copy(update={"restart_on_error": True})
    load = AsyncMock(return_value=frozen)
    monkeypatch.setattr(pd_runtime, "load_pd_execution_model", load)

    await ctx.service.reconcile_managed_instance(ctx.instance.id, 0)

    assert ctx.instance.scheduler_validation_result == decision
    if binding == "active":
        load.assert_awaited_once_with(ctx.session, ctx.model, 11)
        assert ctx.instance.state == ModelInstanceStateEnum.SCHEDULED
        assert ctx.instance.restart_count == 1
        assert ctx.instance.pd_revision_id == 11
        assert ctx.instance.ports == [40000]
    elif binding == "unbound":
        load.assert_not_awaited()
        assert ctx.instance.state == ModelInstanceStateEnum.SCHEDULED
        assert ctx.instance.restart_count == 1
        assert ctx.instance.pd_revision_id is None
        assert ctx.instance.ports == [40000]
    else:
        load.assert_not_awaited()
        assert ctx.instance.state == ModelInstanceStateEnum.ERROR
        assert ctx.instance.restart_count == 0
        ctx.write.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('failed_worker', [1, 2])
@pytest.mark.parametrize('group_recovery', [None, True])
@pytest.mark.parametrize('instance_type', [ModelInstance, ModelInstanceCreate])
@pytest.mark.parametrize('backend', [BackendEnum.VLLM, 'vendor-vllm'])
async def test_legacy_failure_events_persist_stop_confirmations_and_next_round(
    failed_worker, group_recovery, instance_type, backend, monkeypatch
):
    from gpustack.mixins import active_record
    from gpustack.schemas.inference_backend import InferenceBackend
    from gpustack.schemas.workers import Worker
    from gpustack.server import controllers

    engine = create_async_engine('sqlite+aiosqlite://')
    bus = EventBus()
    monkeypatch.setattr(active_record, 'event_bus', bus)
    monkeypatch.setattr(controllers, 'event_bus', bus)

    def session_factory():
        return AsyncSession(engine, expire_on_commit=False)

    monkeypatch.setattr(controllers, 'async_session', session_factory)
    model = Model(
        id=1,
        name='recovery',
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id='org/repo',
        backend=backend,
        backend_parameters=['--distributed-executor-backend=ray'],
        restart_on_error=True,
        cluster_id=1,
    )
    if backend == 'vendor-vllm':
        monkeypatch.setattr(
            InferenceBackend,
            'one_by_fields',
            AsyncMock(
                return_value=InferenceBackend(
                    backend_name=backend, backend_family=BackendEnum.VLLM
                )
            ),
        )
    instance = ModelInstance(
        id=1,
        name='recovery-instance',
        model_id=1,
        model_name=model.name,
        cluster_id=1,
        worker_id=1,
        source=model.source,
        huggingface_repo_id=model.huggingface_repo_id,
        backend=model.backend,
        state=ModelInstanceStateEnum.RUNNING,
        distributed_servers=DistributedServers(
            mode=DistributedServerCoordinateModeEnum.INITIALIZE_LATER,
            group_recovery=group_recovery,
            subordinate_workers=[
                ModelInstanceSubordinateWorker(
                    worker_id=2, state=ModelInstanceStateEnum.RUNNING
                )
            ],
        ),
    )
    try:
        async with engine.begin() as connection:
            for table in (Model.__table__, ModelInstance.__table__):
                await connection.run_sync(table.create)
        async with session_factory() as session:
            session.add(model)
            await session.commit()
            source = (
                instance
                if instance_type is ModelInstance
                else instance_type.model_validate(instance)
            )
            await ModelInstanceService(session).create(source)

        instance_events = bus.subscribe('modelinstance', source='test')
        model_events = bus.subscribe('model_reconcile', source='test')
        async with session_factory() as session:
            current = await ModelInstance.one_by_id(session, instance.id)
            if failed_worker == 1:
                source = {'state': ModelInstanceStateEnum.ERROR}
            else:
                servers = current.distributed_servers.model_copy(deep=True)
                servers.subordinate_workers[0].state = ModelInstanceStateEnum.ERROR
                source = {'distributed_servers': servers}
            await ModelInstanceService(session).update(current, source)

        controller = _controller()

        async def reconcile_next_event():
            event = await asyncio.wait_for(instance_events.receive(), timeout=2)
            await ModelInstanceController(controller._config)._reconcile(event)
            model_event = await asyncio.wait_for(model_events.receive(), timeout=2)
            await controller._reconcile(model_event)

        with (
            patch.object(
                Worker,
                'one_by_id',
                AsyncMock(
                    side_effect=lambda session, id, **kwargs: SimpleNamespace(
                        system_principal_id=id * 10
                    )
                ),
            ),
            patch.object(controllers, 'sync_replicas', AsyncMock(return_value=None)),
            patch.object(
                controllers, 'sync_model_status', AsyncMock(return_value=False)
            ),
            patch.object(
                controllers, 'cleanup_orphan_lora_routes', AsyncMock(return_value=False)
            ),
            patch.object(controller, '_sync_model_gateway', AsyncMock()),
        ):
            await reconcile_next_event()

            async with session_factory() as session:
                current = await ModelInstance.one_by_id(session, instance.id)
                guard = current.distributed_servers.legacy_stop
                assert current.state == ModelInstanceStateEnum.ERROR
                assert current.restart_count == 0
                assert guard is not None
                assert guard.worker_ids == [1, 2]
                assert guard.confirmed_worker_ids == []
                assert guard.worker_principal_ids == {1: 10, 2: 20}

            for confirmed in ([1], [1, 2]):
                async with session_factory() as session:
                    current = await ModelInstance.one_by_id(session, instance.id)
                    servers = current.distributed_servers.model_copy(deep=True)
                    servers.legacy_stop.confirmed_worker_ids = confirmed
                    await ModelInstanceService(session).update(
                        current, {'distributed_servers': servers}
                    )
                await reconcile_next_event()
                async with session_factory() as session:
                    current = await ModelInstance.one_by_id(session, instance.id)
                    if confirmed == [1]:
                        assert current.state == ModelInstanceStateEnum.ERROR
                        assert current.restart_count == 0
                        assert (
                            current.distributed_servers.legacy_stop.token == guard.token
                        )
                        assert (
                            current.distributed_servers.legacy_stop.confirmed_worker_ids
                            == confirmed
                        )
                    else:
                        assert current.state == ModelInstanceStateEnum.SCHEDULED
                        assert current.restart_count == 1
                        assert current.backend == backend
                        assert current.distributed_servers.legacy_stop is None
                        assert current.distributed_servers.group_recovery is True
                        assert (
                            current.distributed_servers.subordinate_workers[0].state
                            == ModelInstanceStateEnum.PENDING
                        )
    finally:
        await bus.stop()
        await engine.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize('failed_worker', [1, 2])
@pytest.mark.parametrize(
    'backend', [BackendEnum.VLLM, BackendEnum.SGLANG, BackendEnum.ASCEND_MINDIE]
)
async def test_legacy_failure_stops_all_members_before_advancing_once(
    legacy_recovery, failed_worker, backend
):
    from gpustack.schemas.workers import Worker

    ctx = legacy_recovery
    ctx.model.backend = ctx.instance.backend = backend
    if failed_worker == 1:
        ctx.instance.state = ModelInstanceStateEnum.ERROR
        ctx.instance.state_message = 'engine failed'
    else:
        follower = ctx.instance.distributed_servers.subordinate_workers[0]
        follower.state = ModelInstanceStateEnum.ERROR
        follower.state_message = 'engine failed'
    with patch.object(
        Worker,
        'one_by_id',
        AsyncMock(
            side_effect=lambda session, id, **kw: SimpleNamespace(
                system_principal_id=id * 10
            )
        ),
    ):
        await ctx.service.reconcile_managed_instance(ctx.instance.id, 0)
    guard = ctx.instance.distributed_servers.legacy_stop
    assert guard is not None
    assert guard.worker_ids == [1, 2]
    assert guard.worker_principal_ids == {1: 10, 2: 20}
    assert ctx.instance.state == ModelInstanceStateEnum.ERROR
    assert 'engine failed' in ctx.instance.state_message
    assert ctx.instance.restart_count == 0
    assert ctx.instance.draining_since is None
    guard.confirmed_worker_ids = [1]
    await ctx.service.reconcile_managed_instance(ctx.instance.id, 0)
    assert ctx.instance.restart_count == 0
    assert ctx.instance.distributed_servers.legacy_stop.token == guard.token
    guard.confirmed_worker_ids = [1, 2]
    await ctx.service.reconcile_managed_instance(ctx.instance.id, 0)
    await ctx.service.reconcile_managed_instance(ctx.instance.id, 0)
    await ctx.service.reconcile_managed_instance(ctx.instance.id, 1)
    assert ctx.instance.restart_count == 1
    assert ctx.instance.state == ModelInstanceStateEnum.SCHEDULED
    assert ctx.instance.distributed_servers.legacy_stop is None
    assert ctx.instance.distributed_servers.workloads is None
    follower = ctx.instance.distributed_servers.subordinate_workers[0]
    assert follower.state == ModelInstanceStateEnum.PENDING
    assert follower.pid is None
    assert ctx.instance.ports == [40000]
    assert ctx.write.await_count == 2


@pytest.mark.parametrize(
    'backend,parameters,expected',
    [
        (BackendEnum.VLLM, ['--distributed-executor-backend=mp'], True),
        (BackendEnum.VLLM, ['--distributed-executor-backend=ray'], True),
        (BackendEnum.VLLM, ['--distributed-executor-backend=custom.Executor'], False),
        (BackendEnum.VLLM, ['--enable-fault-tolerance'], False),
        (BackendEnum.VLLM, ['--enable-elastic-ep'], False),
        (
            BackendEnum.VLLM,
            ['--enable-elastic-ep', '--enable-fault-tolerance=false'],
            False,
        ),
        (BackendEnum.SGLANG, ['--elastic-ep-backend=mooncake'], False),
        (BackendEnum.SGLANG, [], True),
        (BackendEnum.ASCEND_MINDIE, [], True),
        (None, [], False),
        ('custom', [], False),
    ],
)
def test_legacy_group_recovery_respects_backend_recovery_boundary(
    legacy_recovery, backend, parameters, expected
):
    from gpustack.utils.model_instance_workers import requires_group_recovery

    ctx = legacy_recovery
    ctx.instance.backend = backend
    ctx.model.backend_parameters = parameters
    assert requires_group_recovery(ctx.instance, ctx.model) is expected


@pytest.mark.parametrize(
    'backend,base_parameters,role_parameters,expected',
    [
        (BackendEnum.VLLM, [], ['--enable-fault-tolerance'], False),
        (BackendEnum.VLLM, [], ['--enable-elastic-ep'], False),
        (
            BackendEnum.VLLM,
            [],
            ['--distributed-executor-backend=custom.Executor'],
            False,
        ),
        (BackendEnum.VLLM, ['--enable-fault-tolerance'], [], True),
        (BackendEnum.SGLANG, [], ['--elastic-ep-backend=mooncake'], False),
        (BackendEnum.SGLANG, ['--elastic-ep-backend=mooncake'], [], True),
    ],
)
def test_legacy_recovery_uses_role_parameters_before_startup_snapshot(
    legacy_recovery, backend, base_parameters, role_parameters, expected
):
    from gpustack.schemas.models import RoleSpec
    from gpustack.utils.model_instance_workers import requires_group_recovery

    ctx = legacy_recovery
    ctx.instance.backend = ctx.model.backend = backend
    ctx.instance.role = 'engine'
    ctx.model.backend_parameters = base_parameters
    ctx.model.roles = [RoleSpec(name='engine', backend_parameters=role_parameters)]

    assert requires_group_recovery(ctx.instance, ctx.model) is expected
    assert ctx.model.backend_parameters == base_parameters


@pytest.mark.parametrize('elastic_snapshot', [False, True])
def test_legacy_recovery_prefers_launch_snapshot_to_edited_role(
    legacy_recovery, elastic_snapshot
):
    from gpustack.schemas.models import ModelConfigSnapshot, RoleSpec
    from gpustack.utils.model_instance_workers import requires_group_recovery

    ctx = legacy_recovery
    elastic = ['--enable-elastic-ep']
    ctx.instance.role = 'engine'
    ctx.instance.model_config_snapshot = ModelConfigSnapshot(
        backend_parameters=elastic if elastic_snapshot else []
    )
    ctx.model.roles = [
        RoleSpec(name='engine', backend_parameters=[] if elastic_snapshot else elastic)
    ]

    assert requires_group_recovery(ctx.instance, ctx.model) is not elastic_snapshot


@pytest.mark.asyncio
@pytest.mark.parametrize('new_round', [False, True])
@pytest.mark.parametrize('group_recovery', [False, True])
@pytest.mark.parametrize('snapshot_present', [False, True])
async def test_server_keeps_policy_until_the_next_round(
    legacy_recovery, new_round, group_recovery, snapshot_present
):
    from gpustack.schemas.models import ModelConfigSnapshot

    ctx = legacy_recovery
    ctx.instance.restart_count = 3
    ctx.instance.distributed_servers.group_recovery = group_recovery
    ctx.instance.model_config_snapshot = (
        ModelConfigSnapshot(
            backend_parameters=[] if group_recovery else ['--enable-elastic-ep']
        )
        if snapshot_present
        else None
    )
    ctx.model.backend_parameters = ['--enable-elastic-ep'] if group_recovery else []
    if new_round and not group_recovery:
        from gpustack.schemas.models import ModelInstanceLegacyStop
        from uuid import uuid4

        ctx.instance.distributed_servers.legacy_stop = ModelInstanceLegacyStop(
            token=uuid4(),
            restart_count=3,
            worker_ids=[1, 2],
            worker_principal_ids={1: 10, 2: 20},
            confirmed_worker_ids=[1, 2],
        )
    source = {'restart_count': 4} if new_round else {'state_message': 'observed'}
    prepared = await ctx.service._prepare_recovery_policy(ctx.instance, source)
    if new_round:
        assert prepared['distributed_servers'].group_recovery is not group_recovery
        assert prepared['model_config_snapshot'] is None
        assert ctx.instance.distributed_servers.group_recovery is group_recovery
    else:
        assert prepared == source
        assert ctx.instance.distributed_servers.group_recovery is group_recovery


@pytest.mark.asyncio
@pytest.mark.parametrize('source_kind', ['in_place', 'dict', 'snapshot'])
@pytest.mark.parametrize('group_recovery', [False, True])
async def test_server_initializes_policy_without_a_launch_snapshot(
    legacy_recovery, source_kind, group_recovery
):
    from gpustack.schemas.models import ModelInstanceUpdate

    ctx = legacy_recovery
    ctx.model.backend_parameters = [] if group_recovery else ['--enable-elastic-ep']
    source = {
        'state': ModelInstanceStateEnum.SCHEDULED,
        'distributed_servers': ctx.instance.distributed_servers.model_copy(deep=True),
    }
    if source_kind == 'in_place':
        source = None
    elif source_kind == 'snapshot':
        source = ModelInstanceUpdate(
            **{
                **ctx.instance.model_dump(),
                **source,
                'source': SourceEnum.LOCAL_PATH,
                'local_path': '/model',
            }
        )
    prepared = await ctx.service._prepare_recovery_policy(ctx.instance, source)
    servers = (
        ctx.instance.distributed_servers
        if prepared is None
        else prepared['distributed_servers']
    )
    assert servers.group_recovery is group_recovery


@pytest.mark.asyncio
@pytest.mark.parametrize('flags,policy', [([], True), (['--enable_elastic_ep'], False)])
@pytest.mark.parametrize('role', [None, 'decode'])
async def test_independent_vllm_prepares_legacy_round_policy(
    legacy_recovery, monkeypatch, flags, policy, role
):
    from gpustack.schemas.inference_backend import InferenceBackend
    from gpustack.schemas.models import RoleSpec
    from gpustack.utils.model_instance_workers import requires_group_recovery

    ctx = legacy_recovery
    ctx.instance.backend = 'vendor-vllm'
    ctx.instance.role = role
    parameters = ['--distributed_executor_backend=mp', *flags]
    if role:
        ctx.model.backend = BackendEnum.SGLANG
        ctx.model.roles = [
            RoleSpec(
                name=role, backend=ctx.instance.backend, backend_parameters=parameters
            )
        ]
        assert not requires_group_recovery(ctx.instance)
    else:
        ctx.model.backend = ctx.instance.backend
        ctx.model.backend_parameters = parameters
    lookup = AsyncMock(
        return_value=InferenceBackend(
            backend_name=ctx.instance.backend, backend_family=BackendEnum.VLLM
        )
    )
    monkeypatch.setattr(InferenceBackend, 'one_by_fields', lookup)
    prepared = await ctx.service._prepare_recovery_policy(ctx.instance, {})
    ctx.instance.distributed_servers = prepared['distributed_servers']
    assert ctx.instance.distributed_servers.group_recovery is policy
    assert requires_group_recovery(ctx.instance) is policy
    assert ctx.instance.distributed_servers.recovery_backend == BackendEnum.VLLM
    lookup.return_value = None
    lookup.reset_mock()
    assert await ctx.service._prepare_recovery_policy(ctx.instance, {}) == {}
    lookup.assert_not_awaited()
    next_round = await ctx.service._prepare_recovery_policy(
        ctx.instance, {"restart_count": 1}
    )
    assert next_round["distributed_servers"].group_recovery is False
    assert next_round["distributed_servers"].recovery_backend == BackendEnum.CUSTOM


@pytest.mark.asyncio
async def test_bound_report_preserves_state_when_plan_is_unavailable(
    legacy_recovery, monkeypatch
):
    from gpustack.api.exceptions import ConflictException
    from gpustack.server.pd import runtime as pd_runtime

    ctx = legacy_recovery
    ctx.instance.pd_revision_id = 23
    monkeypatch.setattr(
        pd_runtime,
        'load_pd_execution_model',
        AsyncMock(
            side_effect=ConflictException(message='The bound PD plan is unavailable')
        ),
    )
    prepared = await ctx.service._prepare_recovery_policy(
        ctx.instance, {'state': ModelInstanceStateEnum.ERROR}
    )
    assert prepared['state'] == ModelInstanceStateEnum.ERROR
    assert prepared['distributed_servers'].group_recovery is None

    with pytest.raises(ConflictException):
        await ctx.service._prepare_recovery_policy(ctx.instance, {})
    with pytest.raises(ConflictException):
        await ctx.service._prepare_recovery_policy(
            ctx.instance,
            {'state': ModelInstanceStateEnum.SCHEDULED, 'restart_count': 1},
        )
    with pytest.raises(ConflictException):
        await ctx.service._prepare_recovery_policy(
            ctx.instance, {'state': ModelInstanceStateEnum.ERROR, 'worker_id': 3}
        )


@pytest.mark.asyncio
async def test_managed_restart_fences_an_unavailable_bound_plan(
    managed_recovery, monkeypatch, caplog
):
    import logging
    from gpustack.api.exceptions import ConflictException
    from gpustack.schemas.models import PDRevisionState
    from gpustack.server.pd import runtime as pd_runtime

    ctx = managed_recovery
    ctx.instance.state = ModelInstanceStateEnum.ERROR
    ctx.instance.pd_revision_id = 23
    ctx.instance.group_id = f'{ctx.model.id}-execution'
    ctx.model.pd_revision_state = PDRevisionState(
        target_revision_id=23, execution_id='execution'
    )
    for item in ctx.instance.distributed_servers.workloads:
        item.state = ModelInstanceWorkloadStateEnum.STOPPED
    load = AsyncMock(
        side_effect=ConflictException(message='The bound PD plan is unavailable')
    )
    monkeypatch.setattr(pd_runtime, 'load_pd_execution_model', load)

    with caplog.at_level(logging.WARNING, logger='gpustack.server.services'):
        await ctx.service.reconcile_managed_instance(ctx.instance.id, 0)

    load.assert_awaited_once()
    ctx.write.assert_not_awaited()
    assert ctx.instance.state == ModelInstanceStateEnum.ERROR
    assert ctx.instance.restart_count == 0
    assert any(
        record.levelno == logging.WARNING
        and f'model {ctx.instance.model_id}' in record.message
        and f'instance {ctx.instance.id}' in record.message
        and '23' in record.message
        and 'The bound PD plan is unavailable' in record.message
        for record in caplog.records
    )


@pytest.mark.asyncio
async def test_managed_restart_honors_live_restart_on_error_disable_for_bound_pd(
    managed_recovery, monkeypatch
):
    from gpustack.schemas.model_revisions import ModelRevision
    from gpustack.schemas.models import PDRevisionState
    from gpustack.server.pd import runtime as pd_runtime

    ctx = managed_recovery
    ctx.instance.state = ModelInstanceStateEnum.ERROR
    ctx.instance.pd_revision_id = 23
    ctx.instance.group_id = f'{ctx.model.id}-execution'
    ctx.model.restart_on_error = False
    ctx.model.pd_revision_state = PDRevisionState(
        running_revision_id=23, execution_id='execution'
    )
    for item in ctx.instance.distributed_servers.workloads:
        item.state = ModelInstanceWorkloadStateEnum.STOPPED
    revision = ModelRevision(
        id=23,
        revision=1,
        model_id=ctx.model.id,
        spec={
            'source': 'huggingface',
            'huggingface_repo_id': ctx.model.huggingface_repo_id,
            'restart_on_error': True,
            'disaggregation': {'mode': 'vllm-nixl'},
            'roles': [{'name': 'prefill', 'replicas': 1}],
        },
        plan={
            'mode': 'vllm-nixl',
            'topology': 'pd',
            'recipe_revision': 1,
            'router': 'vLLM Router',
            'catalog_digest': 'fixture',
            'mode_spec': {'name': 'vllm-nixl', 'roles': {'prefill': {}}},
            'roles': {
                'prefill': {
                    'backend': 'vLLM',
                    'backend_version': '0.33.0',
                    'command_source': 'image_entrypoint',
                    'image_name': 'example/engine:v1',
                }
            },
        },
    )
    reader = AsyncMock(return_value=revision)
    monkeypatch.setattr(pd_runtime, 'model_revision_by_id', reader)

    await ctx.service.reconcile_managed_instance(ctx.instance.id, 0)

    reader.assert_awaited_once_with(ctx.session, ctx.model.id, 23)
    ctx.write.assert_not_awaited()
    assert ctx.instance.restart_count == 0


@pytest.mark.asyncio
async def test_old_round_snapshot_does_not_select_recovery_policy(legacy_recovery):
    from gpustack.schemas.models import ModelConfigSnapshot, ModelInstanceLaunchIdentity

    ctx = legacy_recovery
    ctx.instance.restart_count = 4
    ctx.instance.model_config_snapshot = ModelConfigSnapshot(
        backend_parameters=[],
        launch_identity=ModelInstanceLaunchIdentity(
            instance_id=ctx.instance.id, worker_id=1, pid=100, restart_count=3
        ),
    )
    ctx.model.backend_parameters = ['--enable-elastic-ep']
    prepared = await ctx.service._prepare_recovery_policy(ctx.instance, {})
    assert prepared['distributed_servers'].group_recovery is False


@pytest.mark.asyncio
async def test_entering_group_recovery_waits_for_every_old_member(legacy_recovery):
    from gpustack.utils.model_instance_workers import requires_group_recovery

    ctx = legacy_recovery
    ctx.instance.restart_count = 3
    ctx.instance.distributed_servers.group_recovery = False
    ctx.model.backend_parameters = []
    source = await ctx.service._prepare_recovery_policy(
        ctx.instance, {'restart_count': 4, 'state': ModelInstanceStateEnum.SCHEDULED}
    )
    assert 'restart_count' not in source
    assert source['state'] == ModelInstanceStateEnum.ERROR
    assert source['distributed_servers'].group_recovery is False
    assert source['distributed_servers'].legacy_stop.restart_count == 3
    ctx.instance.distributed_servers = source['distributed_servers']
    ctx.instance.state = source['state']
    assert requires_group_recovery(ctx.instance, ctx.model)
    for confirmed in ([], [1], [1, 2]):
        ctx.instance.distributed_servers.legacy_stop.confirmed_worker_ids = confirmed
        restart, _ = await ctx.service._managed_restart(ctx.instance, None)
        if len(confirmed) < 2:
            assert restart == {}
        else:
            prepared = await ctx.service._prepare_recovery_policy(ctx.instance, restart)
            assert prepared['restart_count'] == 4
            assert prepared['distributed_servers'].group_recovery is True
            assert prepared['distributed_servers'].legacy_stop is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'blocked', ['restart_off', 'draining', 'model_restart', 'stopped', 'backoff']
)
async def test_legacy_recovery_keeps_existing_policy_and_persisted_backoff(
    legacy_recovery, monkeypatch, blocked
):
    from uuid import uuid4
    from gpustack.schemas.models import ModelInstanceLegacyStop

    now = _freeze_service_clock(monkeypatch)
    ctx = legacy_recovery
    ctx.instance.state = ModelInstanceStateEnum.ERROR
    ctx.instance.restart_count = 2
    ctx.instance.last_restart_time = now
    ctx.instance.distributed_servers.legacy_stop = ModelInstanceLegacyStop(
        token=uuid4(),
        restart_count=2,
        worker_ids=[1, 2],
        worker_principal_ids={1: 10, 2: 20},
        confirmed_worker_ids=[1, 2],
    )
    if blocked == 'restart_off':
        ctx.model.restart_on_error = False
    elif blocked == 'draining':
        ctx.instance.draining_since = now
    elif blocked == 'model_restart':
        ctx.model.restarting_since = now
    elif blocked == 'stopped':
        ctx.model.replicas = 0
    due = await ModelInstanceService(ctx.session).reconcile_managed_instance(
        ctx.instance.id, 2
    )
    assert ctx.instance.restart_count == 2
    ctx.write.assert_not_awaited()
    if blocked == 'backoff':
        assert due == 20
        ctx.instance.last_restart_time -= timedelta(seconds=21)
        await ModelInstanceService(ctx.session).reconcile_managed_instance(
            ctx.instance.id, 2
        )
        assert ctx.instance.restart_count == 3
        assert ctx.instance.distributed_servers.legacy_stop is None


@pytest.mark.asyncio
async def test_model_controller_reconciles_legacy_follower_failure(legacy_recovery):
    ctx = legacy_recovery
    ctx.instance.distributed_servers.subordinate_workers[0].state = (
        ModelInstanceStateEnum.ERROR
    )
    with (
        patch.object(
            ModelInstance, 'all_by_field', AsyncMock(return_value=[ctx.instance])
        ),
        patch.object(
            ModelInstanceService,
            'reconcile_managed_instance',
            AsyncMock(return_value=12),
        ) as reconcile,
    ):
        assert (
            await _controller()._sync_managed_model_instances(ctx.session, ctx.model)
            == 12
        )
    reconcile.assert_awaited_once_with(ctx.instance.id, 0, allow_restart=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("worker_index", [0, 1])
@pytest.mark.parametrize("failure", ["failed", "stopped"])
async def test_managed_task_failure_stops_the_complete_instance(
    managed_recovery, worker_index, failure
):
    ctx = managed_recovery
    task = ctx.instance.distributed_servers.workloads[worker_index]
    task.state = ModelInstanceWorkloadStateEnum(failure)
    resources = ctx.instance.computed_resource_claim.model_copy(deep=True)

    await ctx.service.reconcile_managed_instance(ctx.instance.id, 0)

    assert ctx.instance.state == ModelInstanceStateEnum.ERROR
    assert task.name in ctx.instance.state_message
    assert str(task.worker_id) in ctx.instance.state_message
    assert "rank" in ctx.instance.state_message
    assert "stopping" not in ctx.instance.state_message
    assert ctx.instance.restart_count == 0
    assert ctx.instance.computed_resource_claim == resources
    assert ctx.instance.ports == [40000]
    assert len(ctx.instance.distributed_servers.workloads) == 2
    ctx.write.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("task_state", ["pending", "running", "unknown"])
async def test_managed_nonterminal_observation_does_not_request_restart(
    managed_recovery, task_state
):
    ctx = managed_recovery
    ctx.instance.distributed_servers.workloads[1].state = (
        ModelInstanceWorkloadStateEnum(task_state)
    )

    assert await ctx.service.reconcile_managed_instance(ctx.instance.id, 0) is None

    ctx.write.assert_not_awaited()
    assert ctx.instance.state == ModelInstanceStateEnum.RUNNING


@pytest.mark.asyncio
@pytest.mark.parametrize("remaining", ["pending", "running", "failed", "unknown"])
async def test_managed_recovery_requires_every_registered_task_stopped(
    managed_recovery, remaining
):
    ctx = managed_recovery
    ctx.instance.state = ModelInstanceStateEnum.ERROR
    ctx.instance.state_message = "first rank failure"
    ctx.instance.spec_digest = 'old'
    ctx.instance.resolved_path = '/models/running-generation'
    ctx.instance.distributed_servers.workloads[0].state = (
        ModelInstanceWorkloadStateEnum.STOPPED
    )
    ctx.instance.distributed_servers.workloads[1].state = (
        ModelInstanceWorkloadStateEnum(remaining)
    )

    await ctx.service.reconcile_managed_instance(ctx.instance.id, 0)

    ctx.write.assert_not_awaited()
    assert ctx.instance.state_message == "first rank failure"
    assert ctx.instance.resolved_path == '/models/running-generation'
    ctx.session.execute.assert_not_awaited()
    assert ctx.instance.restart_count == 0
    assert ctx.instance.distributed_servers.workloads


@pytest.mark.asyncio
async def test_managed_stopped_generation_advances_once_with_fresh_locked_state(
    managed_recovery,
):
    ctx = managed_recovery
    ctx.instance.state = ModelInstanceStateEnum.ERROR
    for item in ctx.instance.distributed_servers.workloads:
        item.state = ModelInstanceWorkloadStateEnum.STOPPED
    resources = ctx.instance.computed_resource_claim.model_copy(deep=True)

    await ctx.service.reconcile_managed_instance(ctx.instance.id, 0)
    await ctx.service.reconcile_managed_instance(ctx.instance.id, 0)
    await ctx.service.reconcile_managed_instance(ctx.instance.id, 1)

    assert ctx.instance.restart_count == 1
    assert ctx.instance.last_restart_time is not None
    assert ctx.instance.state == ModelInstanceStateEnum.SCHEDULED
    assert ctx.instance.distributed_servers.workloads == []
    assert ctx.instance.computed_resource_claim == resources
    assert ctx.instance.worker_id == 1
    assert ctx.instance.distributed_servers.subordinate_workers[0].worker_id == 2
    ctx.write.assert_awaited_once()
    assert ctx.session.get.call_args_list[0].kwargs == {
        "with_for_update": True,
        "populate_existing": True,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reason",
    [
        "restart_off",
        "draining",
        "model_restart",
        "model_stopped",
        "model_deleted",
        "stale_pd",
    ],
)
async def test_managed_recovery_respects_current_policy_and_user_operations(
    managed_recovery, reason
):
    ctx = managed_recovery
    ctx.instance.state = ModelInstanceStateEnum.ERROR
    ctx.instance.state_message = "first rank failure"
    for item in ctx.instance.distributed_servers.workloads:
        item.state = ModelInstanceWorkloadStateEnum.STOPPED
    now = datetime.now(timezone.utc)
    if reason == "restart_off":
        ctx.model.restart_on_error = False
    elif reason == "draining":
        ctx.instance.draining_since = now
    elif reason == "model_restart":
        ctx.model.restarting_since = now
    elif reason == "model_stopped":
        ctx.model.replicas = 0
    elif reason == "model_deleted":
        ctx.model.deleted_at = now
    else:
        ctx.instance.group_id = "pd-group"
        ctx.model.stale = True

    await ctx.service.reconcile_managed_instance(ctx.instance.id, 0)

    ctx.write.assert_not_awaited()
    assert ctx.instance.state == ModelInstanceStateEnum.ERROR
    assert ctx.instance.state_message == "first rank failure"
    assert ctx.instance.restart_count == 0


@pytest.mark.asyncio
async def test_managed_failure_requests_cleanup_even_with_automatic_restart_off(
    managed_recovery,
):
    ctx = managed_recovery
    ctx.model.restart_on_error = False
    ctx.instance.distributed_servers.workloads[1].state = (
        ModelInstanceWorkloadStateEnum.FAILED
    )

    await ctx.service.reconcile_managed_instance(ctx.instance.id, 0)

    assert ctx.instance.state == ModelInstanceStateEnum.ERROR
    ctx.write.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "restart_count,delay",
    [(0, 0), (1, 10), (2, 20), (3, 40), (4, 80), (5, 160), (6, 300), (1000, 300)],
)
async def test_managed_restart_backoff_survives_a_new_service(
    managed_recovery, monkeypatch, restart_count, delay
):
    now = _freeze_service_clock(monkeypatch)
    ctx = managed_recovery
    ctx.instance.state = ModelInstanceStateEnum.ERROR
    ctx.instance.restart_count = restart_count
    ctx.instance.distributed_servers.workloads = []
    ctx.instance.distributed_servers.orchestration_mode = "managed"
    ctx.instance.last_restart_time = now - timedelta(seconds=1)

    due = await ModelInstanceService(ctx.session).reconcile_managed_instance(
        ctx.instance.id, restart_count
    )

    if delay:
        assert due == delay - 1
        ctx.write.assert_not_awaited()
        ctx.instance.updated_at = now
        repeated_due = await ctx.service.reconcile_managed_instance(
            ctx.instance.id, restart_count
        )
        assert repeated_due == due
        ctx.instance.last_restart_time -= timedelta(seconds=delay)
        await ModelInstanceService(ctx.session).reconcile_managed_instance(
            ctx.instance.id, restart_count
        )
    assert ctx.instance.restart_count == restart_count + 1
    ctx.write.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("manifest", [None, []])
async def test_managed_recovery_keeps_legacy_and_empty_manifest_distinct(
    managed_recovery, manifest
):
    ctx = managed_recovery
    ctx.instance.state = ModelInstanceStateEnum.ERROR
    ctx.instance.distributed_servers.workloads = manifest
    ctx.instance.distributed_servers.orchestration_mode = (
        "managed"
        if ctx.instance.distributed_servers.workloads is not None
        else "legacy"
    )

    await ctx.service.reconcile_managed_instance(ctx.instance.id, 0)

    assert ctx.instance.restart_count == (0 if manifest is None else 1)


@pytest.mark.asyncio
async def test_model_pass_books_managed_backoff_even_without_a_drain():
    controller = _controller()
    add_after = await _reconcile_once(controller, drain_due=None, recovery_due=17)
    assert add_after.call_args.args[1] == 17


@pytest.mark.asyncio
async def test_managed_retry_and_drain_share_the_earliest_model_timer():
    controller = _controller()
    add_after = await _reconcile_once(controller, drain_due=8, recovery_due=17)
    assert add_after.call_args.args[1] == 8


@pytest.mark.asyncio
@pytest.mark.parametrize("worker_index", [0, 1])
async def test_managed_failure_withdraws_before_gateway_work_even_if_it_fails(
    managed_recovery, worker_index
):
    ctx = managed_recovery
    controller = _controller()
    ctx.instance.distributed_servers.workloads[worker_index].state = (
        ModelInstanceWorkloadStateEnum.FAILED
    )

    @asynccontextmanager
    async def session():
        yield ctx.session

    async def gateway(*args):
        assert ctx.instance.state == ModelInstanceStateEnum.ERROR
        assert len(ctx.instance.distributed_servers.workloads) == 2
        raise RuntimeError("gateway unavailable")

    with (
        patch("gpustack.server.controllers.async_session", session),
        patch.object(Model, "one_by_id", AsyncMock(return_value=ctx.model)),
        patch.object(
            ModelInstance, "all_by_field", AsyncMock(return_value=[ctx.instance])
        ),
        patch(
            "gpustack.server.controllers.sync_replicas", AsyncMock(return_value=None)
        ),
        patch("gpustack.server.controllers.sync_model_status", AsyncMock()),
        patch("gpustack.server.controllers.notify_model_route_target", AsyncMock()),
        patch("gpustack.server.controllers.sync_categories_and_meta", AsyncMock()),
        patch.object(controller, "_ensure_model_mcp_bridge", AsyncMock()),
        patch.object(
            controller, "_sync_model_ai_proxy", AsyncMock(side_effect=gateway)
        ),
    ):
        await controller._process(
            WorkEvent(
                keys=(1,),
                type=WorkEventType.MODIFIED,
                object=Event(type=EventType.UPDATED, data=ctx.model),
            )
        )

    assert controller._queue.failures((1,)) == 1
    assert ctx.instance.restart_count == 0
    ctx.write.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("initializing", [False, True])
@pytest.mark.parametrize("guarded_legacy", [False, True])
@pytest.mark.parametrize(
    'changed_field',
    [
        None,
        'download_progress',
        'model_config_snapshot',
        'distributed_servers',
        'state',
        'restart_count',
        'draining_since',
        'worker_id',
        'worker_ip',
        'worker_advertise_address',
        'port',
        'ports',
    ],
)
async def test_rank_manifest_event_wakes_model_recovery_without_aggregate_change(
    managed_recovery, initializing, guarded_legacy, changed_field
):
    ctx = managed_recovery
    controller = ModelInstanceController(_controller()._config)
    if guarded_legacy:
        from uuid import uuid4
        from gpustack.schemas.models import ModelInstanceLegacyStop

        ctx.instance.distributed_servers.workloads = None
        ctx.instance.distributed_servers.orchestration_mode = "legacy"
        ctx.instance.distributed_servers.legacy_stop = ModelInstanceLegacyStop(
            token=uuid4(),
            restart_count=0,
            worker_ids=[1, 2],
            worker_principal_ids={1: 10, 2: 20},
            confirmed_worker_ids=[1, 2],
        )
    if initializing:
        ctx.instance.state = ModelInstanceStateEnum.INITIALIZING

    @asynccontextmanager
    async def session():
        yield ctx.session

    with (
        patch("gpustack.server.controllers.async_session", session),
        patch.object(Model, "one_by_id", AsyncMock(return_value=ctx.model)),
        patch.object(Model, "refresh", AsyncMock()),
        patch(
            "gpustack.server.controllers.sync_model_status",
            AsyncMock(return_value=False),
        ),
        patch(
            "gpustack.server.controllers.ensure_instance_model_file", AsyncMock()
        ) as ensure_files,
        patch(
            'gpustack.server.controllers.cleanup_orphan_lora_routes',
            AsyncMock(return_value=False),
        ),
        patch("gpustack.server.controllers.event_bus.publish", AsyncMock()) as publish,
        patch(
            "gpustack.server.controllers.notify_model_route_target", AsyncMock()
        ) as notify,
        patch(
            "gpustack.server.controllers.notify_model_ai_proxy_change",
            AsyncMock(),
        ) as notify_ai_proxy,
    ):
        await controller._reconcile(
            Event(
                type=EventType.UPDATED,
                data=ctx.instance,
                changed_fields=(
                    {changed_field: (None, getattr(ctx.instance, changed_field))}
                    if changed_field
                    else {}
                ),
            )
        )
        await asyncio.sleep(0)

    runtime_changed = changed_field not in (
        'download_progress',
        'model_config_snapshot',
    )
    initializing_early_return = initializing and not guarded_legacy
    identity_changed = changed_field in (
        None,
        'distributed_servers',
        'worker_id',
        'worker_ip',
        'worker_advertise_address',
        'port',
        'ports',
    )
    assert publish.await_count == int(runtime_changed)
    if runtime_changed:
        topic, event = publish.call_args.args
        assert topic == "model_reconcile"
        assert event.data.id == ctx.model.id
        assert event.type == EventType.UPDATED
    assert ensure_files.await_count == int(initializing_early_return)
    # Route updates always flow through ModelController via
    # MODEL_RECONCILE_TOPIC rather than calling notify_model_route_target
    # directly. During the INITIALIZING early return, identity field changes
    # enqueue ai-proxy sync without waiting for STARTING.
    assert notify.await_count == 0
    expected_ai_proxy = (
        identity_changed if initializing_early_return else runtime_changed
    )
    assert notify_ai_proxy.await_count == int(expected_ai_proxy)
    if expected_ai_proxy:
        assert notify_ai_proxy.await_args.args[1] == {ctx.model.id}
        if not initializing_early_return:
            assert (
                "instance_endpoints"
                in notify_ai_proxy.await_args.kwargs["changed_fields"]
            )


@pytest.mark.asyncio
async def test_managed_error_keeps_first_failure_despite_late_readiness(
    managed_recovery,
):
    ctx = managed_recovery
    ctx.instance.state = ModelInstanceStateEnum.ERROR
    ctx.instance.state_message = "original failure"
    ctx.instance.distributed_servers.workloads[0].dp_rank_placements[0].ready = True

    await ctx.service.reconcile_managed_instance(ctx.instance.id, 0)

    ctx.write.assert_not_awaited()
    assert ctx.instance.state == ModelInstanceStateEnum.ERROR
    assert ctx.instance.state_message == "original failure"


@pytest.mark.asyncio
async def test_partial_registration_can_recover_after_every_registered_task_stops(
    managed_recovery,
):
    ctx = managed_recovery
    ctx.instance.state = ModelInstanceStateEnum.ERROR
    ctx.instance.distributed_servers.workloads = (
        ctx.instance.distributed_servers.workloads[:1]
    )
    ctx.instance.distributed_servers.orchestration_mode = (
        "managed"
        if ctx.instance.distributed_servers.workloads is not None
        else "legacy"
    )
    ctx.instance.distributed_servers.workloads[0].state = (
        ModelInstanceWorkloadStateEnum.STOPPED
    )

    await ctx.service.reconcile_managed_instance(ctx.instance.id, 0)

    assert ctx.instance.restart_count == 1
    assert ctx.instance.distributed_servers.workloads == []


@pytest.mark.asyncio
async def test_manual_dp_edit_keeps_managed_recovery_until_explicit_rebuild(
    managed_recovery,
):
    ctx = managed_recovery
    ctx.model.env = {'GPUSTACK_MANUAL_DP': '1'}
    ctx.instance.state = ModelInstanceStateEnum.ERROR
    for task in ctx.instance.distributed_servers.workloads:
        task.state = ModelInstanceWorkloadStateEnum.STOPPED

    await ctx.service.reconcile_managed_instance(ctx.instance.id, 0)

    assert ctx.instance.restart_count == 1
    assert ctx.instance.distributed_servers.orchestration_mode == 'managed'
    assert ctx.instance.distributed_servers.workloads == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'backend,family,manual,managed',
    [
        ('vLLM', None, False, True),
        ('vendor-vllm', BackendEnum.VLLM, False, True),
        ('vendor-vllm', BackendEnum.VLLM, True, False),
        ('vendor-vllm', None, False, False),
    ],
)
async def test_replica_creation_persists_vllm_orchestration(
    managed_recovery, monkeypatch, backend, family, manual, managed
):
    from gpustack.schemas.inference_backend import InferenceBackend
    from gpustack.server.controllers import sync_replicas

    ctx = managed_recovery
    ctx.session.info = {}
    ctx.model.owner_principal_id = 7
    ctx.model.backend = backend
    ctx.model.backend_parameters = ['--data-parallel-hybrid-lb', '--tp=1', '--dp=2']
    ctx.model.env = {'GPUSTACK_MANUAL_DP': '1'} if manual else {}
    ctx.model.replicas = 2
    lookup = AsyncMock(
        return_value=[
            InferenceBackend(
                backend_name=backend, owner_principal_id=7, backend_family=family
            )
        ]
    )
    monkeypatch.setattr(InferenceBackend, 'cached_all', lookup)
    monkeypatch.setattr(ModelInstance, 'all_by_field', AsyncMock(return_value=[]))
    create = AsyncMock()
    monkeypatch.setattr(ModelInstanceService, 'create', create)

    await sync_replicas(ctx.session, ctx.model)

    assert create.await_count == 2
    assert lookup.await_count == (0 if backend == 'vLLM' else 1)
    row = create.await_args.args[0]
    assert row.backend == backend
    assert row.owner_principal_id == 7
    if managed:
        assert row.distributed_servers.orchestration_mode == 'managed'
        assert row.distributed_servers.workloads == []
        assert row.spec_digest
    else:
        assert row.distributed_servers is None
        assert row.spec_digest is None


@pytest.fixture
def db_loaded_engine_model():
    from sqlmodel import Session, create_engine

    engine = create_engine("sqlite://")
    Model.__table__.create(engine)

    def load(backend, roles=None):
        with Session(engine) as session:
            model = Model(
                name="loaded",
                source=SourceEnum.LOCAL_PATH,
                local_path="/model",
                backend=backend,
                backend_parameters=None,
                roles=roles,
                owner_principal_id=7,
            )
            session.add(model)
            session.commit()
            model_id = model.id
        with Session(engine) as session:
            loaded = session.get(Model, model_id)
            assert loaded.__pydantic_private__ is None
            return loaded

    yield load
    engine.dispose()


@pytest.mark.asyncio
async def test_replica_sync_resolves_family_on_loaded_row_without_parameters(
    db_loaded_engine_model, monkeypatch
):
    from gpustack.scheduler import evaluator
    from gpustack.server import controllers

    model = db_loaded_engine_model("vendor-sglang")
    catalog = AsyncMock(
        return_value=[
            InferenceBackend(
                backend_name=model.backend,
                owner_principal_id=7,
                backend_family=BackendEnum.SGLANG,
            ),
        ]
    )
    monkeypatch.setattr(InferenceBackend, "cached_all", catalog)
    monkeypatch.setattr(ModelInstance, "all_by_field", AsyncMock(return_value=[]))
    monkeypatch.setattr(
        controllers, "_lock_replica_sync_intent", AsyncMock(return_value=True)
    )
    monkeypatch.setattr(
        controllers, "get_draft_model_source", AsyncMock(return_value=None)
    )
    probe = MagicMock(wraps=evaluator.sglang_routing_plan)
    monkeypatch.setattr(evaluator, "sglang_routing_plan", probe)
    create = AsyncMock()
    monkeypatch.setattr(ModelInstanceService, "create", create)

    await controllers._sync_replicas_legacy(AsyncMock(), model)

    probe.assert_called_once_with(model, backend_family=BackendEnum.SGLANG)
    catalog.assert_awaited_once()
    request = create.await_args.args[0]
    assert request.backend == model.backend
    assert request.distributed_servers is None
    assert model.__pydantic_private__ is None


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["vLLM", "vendor-vllm"])
async def test_pd_legacy_recovery_on_db_loaded_model(
    db_loaded_engine_model, monkeypatch, backend
):
    from gpustack.utils.model_instance_workers import (
        requires_group_recovery,
        requires_group_recovery_for_model,
    )

    model = db_loaded_engine_model(
        "SGLang", roles=[RoleSpec(name="decode", backend=backend)]
    )
    instance = new_model_instance(7, "decode", model.id, worker_id=1)
    instance.role = "decode"
    instance.backend = backend
    instance.distributed_servers = DistributedServers(
        mode=DistributedServerCoordinateModeEnum.INITIALIZE_LATER,
        subordinate_workers=[ModelInstanceSubordinateWorker(worker_id=2)],
    )
    catalog = AsyncMock(
        return_value=[
            InferenceBackend(
                backend_name="vendor-vllm",
                owner_principal_id=7,
                backend_family=BackendEnum.VLLM,
            ),
        ]
    )
    monkeypatch.setattr(InferenceBackend, "cached_all", catalog)

    assert requires_group_recovery(instance, model, backend_family=BackendEnum.VLLM)
    assert await requires_group_recovery_for_model(AsyncMock(), instance, model)
    assert catalog.await_count == (0 if backend == "vLLM" else 1)
    assert model.__pydantic_private__ is None


def test_recorded_legacy_recovery_policy_does_not_need_backend_family(
    db_loaded_engine_model,
):
    from gpustack.utils.model_instance_workers import requires_group_recovery

    model = db_loaded_engine_model("vendor-vllm")
    instance = new_model_instance(7, "legacy", model.id, worker_id=1)
    instance.backend = model.backend
    instance.distributed_servers = DistributedServers(
        mode=DistributedServerCoordinateModeEnum.INITIALIZE_LATER,
        subordinate_workers=[ModelInstanceSubordinateWorker(worker_id=2)],
    )
    with pytest.raises(ValueError, match="backend_family is required.*vendor-vllm"):
        requires_group_recovery(instance, model)
    for recorded in (False, True):
        instance.distributed_servers.group_recovery = recorded
        assert requires_group_recovery(instance) is recorded


@pytest.mark.asyncio
@pytest.mark.parametrize('backend', ['vLLM', 'vendor-vllm'])
@pytest.mark.parametrize(
    'edited', [None, 'parameters', 'manual_dp', 'topology', 'version']
)
async def test_ordinary_managed_recovery_registers_the_current_configuration(
    managed_recovery, monkeypatch, edited, backend
):
    from gpustack.routes.model_instances import _validate_workload_layout
    from gpustack.schemas.inference_backend import InferenceBackend
    from gpustack.schemas.models import PortBand
    from gpustack.server.controllers import model_spec_digest

    ctx = managed_recovery
    ctx.session.info = {}
    ctx.model.backend = backend
    if backend == 'vendor-vllm':
        monkeypatch.setattr(
            InferenceBackend,
            'one_by_fields',
            AsyncMock(
                side_effect=lambda _session, fields: (
                    InferenceBackend(
                        backend_name=backend, backend_family=BackendEnum.VLLM
                    )
                    if fields['owner_principal_id'] is None
                    else None
                )
            ),
        )
    ctx.model.backend_version = '0.31.0'
    ctx.instance.backend = backend
    ctx.instance.backend_version = '0.31.0'
    ctx.instance.api_detected_backend_version = '0.31.0'
    ctx.model.backend_parameters = ['--data-parallel-external-lb', '--tp=1', '--dp=2']
    ctx.instance.spec_digest = await model_spec_digest(ctx.session, ctx.model)
    ctx.instance.state = ModelInstanceStateEnum.ERROR
    for task in ctx.instance.distributed_servers.workloads:
        task.state = ModelInstanceWorkloadStateEnum.STOPPED
    if edited:
        if edited == 'manual_dp':
            ctx.model.env = {'GPUSTACK_MANUAL_DP': '1'}
        elif edited == 'version':
            ctx.model.backend_version = '0.32.0'
        elif edited == 'topology':
            ctx.model.backend_parameters = [
                '--data-parallel-external-lb',
                '--tp=2',
                '--dp=1',
            ]
        else:
            ctx.model.backend_parameters.append('--max-model-len=4096')
        ctx.model.stale = True
        ctx.session.info.clear()
    target = await model_spec_digest(ctx.session, ctx.model)

    await ctx.service.reconcile_managed_instance(ctx.instance.id, 0)

    assert ctx.instance.state == ModelInstanceStateEnum.SCHEDULED
    assert ctx.instance.spec_digest == target
    assert ctx.instance.backend == ctx.model.backend
    assert ctx.instance.backend_version == ctx.model.backend_version
    assert ctx.instance.api_detected_backend_version == (None if edited else '0.31.0')
    assert ctx.instance.worker_id == 1
    assert ctx.instance.gpu_indexes == [0]
    assert ctx.instance.distributed_servers.orchestration_mode == 'managed'
    assert ctx.instance.port == (None if edited else 40000)
    assert ctx.instance.ports == (None if edited else [40000])
    # Preparation republishes the new generation's ports before task registration.
    api_count = 1 if edited == 'topology' else 2
    ctx.instance.named_ports = {
        '_vllm_external_api': PortBand(base=40000, count=api_count)
    }
    task = ModelInstanceWorkload.model_validate(
        new_model_instance_workload(worker_id=1, dp_rank=0)
    )
    await _validate_workload_layout(
        ctx.session,
        ctx.instance,
        [task],
    )


@pytest.mark.asyncio
@pytest.mark.parametrize('backend', ['vLLM', 'SGLang', 'custom'])
async def test_ordinary_recovery_uses_latest_single_entry_backend(
    managed_recovery, backend
):
    from gpustack.server.controllers import model_spec_digest

    ctx = managed_recovery
    ctx.session.info = {}
    ctx.model.backend = 'vLLM'
    ctx.model.backend_parameters = ['--data-parallel-external-lb', '--tp=1', '--dp=2']
    ctx.instance.spec_digest = await model_spec_digest(ctx.session, ctx.model)
    ctx.instance.state = ModelInstanceStateEnum.ERROR
    for task in ctx.instance.distributed_servers.workloads:
        task.state = ModelInstanceWorkloadStateEnum.STOPPED
    ctx.model.backend = backend
    ctx.model.backend_parameters = []
    ctx.model.stale = True
    ctx.session.info.clear()

    await ctx.service.reconcile_managed_instance(ctx.instance.id, 0)

    assert ctx.instance.backend == backend
    assert ctx.instance.distributed_servers.orchestration_mode == 'legacy'
    assert ctx.instance.distributed_servers.workloads is None
    assert ctx.instance.port is None and ctx.instance.ports is None
    assert ctx.instance.computed_resource_claim.vram == {0: 1024}


@pytest.mark.asyncio
@pytest.mark.parametrize("changed", ["deleted", "new_generation", "missing"])
async def test_managed_recovery_ignores_a_stale_reconcile_snapshot(
    managed_recovery, changed
):
    ctx = managed_recovery
    ctx.instance.state = ModelInstanceStateEnum.ERROR
    ctx.instance.distributed_servers.workloads = []
    ctx.instance.distributed_servers.orchestration_mode = "managed"
    if changed == "deleted":
        ctx.instance.deleted_at = datetime.now(timezone.utc)
    elif changed == "new_generation":
        ctx.instance.restart_count = 2
    else:
        ctx.session.get.return_value = None
        ctx.session.get.side_effect = None

    await ctx.service.reconcile_managed_instance(ctx.instance.id, 0)

    ctx.write.assert_not_awaited()
    ctx.session.commit.assert_awaited_once()


@pytest.mark.asyncio
async def test_new_model_controller_resumes_only_the_failed_managed_instance(
    managed_recovery,
):
    ctx = managed_recovery
    ctx.instance.state = ModelInstanceStateEnum.ERROR
    ctx.instance.distributed_servers.workloads = []
    ctx.instance.distributed_servers.orchestration_mode = "managed"
    healthy = ctx.instance.model_copy(deep=True)
    healthy.id = 2
    healthy.state = ModelInstanceStateEnum.RUNNING
    legacy = new_model_instance(3, "legacy", 1, state=ModelInstanceStateEnum.ERROR)

    with patch.object(
        ModelInstance,
        "all_by_field",
        AsyncMock(return_value=[ctx.instance, healthy, legacy]),
    ):
        await _controller()._sync_managed_model_instances(ctx.session, ctx.model)
        await _controller()._sync_managed_model_instances(ctx.session, ctx.model)

    ctx.write.assert_awaited_once()
    assert ctx.write.call_args.args[0].id == 1
    assert ctx.instance.restart_count == 1
    assert healthy.restart_count == 0
    assert healthy.state == ModelInstanceStateEnum.RUNNING
    assert legacy.restart_count == 0


@pytest.mark.asyncio
async def test_pd_config_change_blocks_recovery_before_stale_status_is_published(
    managed_recovery,
):
    ctx = managed_recovery
    ctx.instance.group_id = "pd-group"
    ctx.instance.state = ModelInstanceStateEnum.ERROR
    ctx.instance.distributed_servers.workloads = []
    ctx.instance.distributed_servers.orchestration_mode = "managed"
    ctx.model.stale = False

    with (
        patch.object(
            ModelInstance, "all_by_field", AsyncMock(return_value=[ctx.instance])
        ),
        patch(
            "gpustack.server.controllers.model_members_stale",
            AsyncMock(return_value=True),
        ),
    ):
        await _controller()._sync_managed_model_instances(ctx.session, ctx.model)

    ctx.write.assert_not_awaited()
    assert ctx.instance.restart_count == 0


@pytest.mark.asyncio
async def test_pd_failure_requests_cleanup_before_reading_recovery_configuration(
    managed_recovery,
):
    ctx = managed_recovery
    ctx.instance.group_id = "pd-group"
    ctx.instance.distributed_servers.workloads[1].state = (
        ModelInstanceWorkloadStateEnum.FAILED
    )
    with (
        patch.object(
            ModelInstance, "all_by_field", AsyncMock(return_value=[ctx.instance])
        ),
        patch(
            "gpustack.server.controllers.model_members_stale",
            AsyncMock(side_effect=RuntimeError("configuration unavailable")),
        ) as stale,
    ):
        await _controller()._sync_managed_model_instances(ctx.session, ctx.model)

    stale.assert_not_awaited()
    assert ctx.instance.state == ModelInstanceStateEnum.ERROR
    ctx.write.assert_awaited_once()


@pytest.mark.asyncio
async def test_managed_pd_failure_recovers_only_its_complete_instance(managed_recovery):
    ctx = managed_recovery
    ctx.instance.role, ctx.instance.group_id = 'prefill', 'g1'
    healthy = []
    for identity, role, group in [
        (2, 'decode', 'g1'),
        (3, 'router', 'g1'),
        (4, 'prefill', 'g2'),
    ]:
        peer = ctx.instance.model_copy(deep=True)
        peer.id, peer.role, peer.group_id = identity, role, group
        if role == 'router':
            peer.distributed_servers = None
        healthy.append(peer)
    before = [peer.model_dump() for peer in healthy]
    controller = ModelController.__new__(ModelController)
    with (
        patch.object(
            ModelInstance,
            'all_by_field',
            AsyncMock(return_value=[ctx.instance, *healthy]),
        ),
        patch(
            'gpustack.server.controllers.model_members_stale',
            AsyncMock(return_value=False),
        ),
    ):
        ctx.instance.distributed_servers.workloads[0].state = (
            ModelInstanceWorkloadStateEnum.FAILED
        )
        await controller._sync_managed_model_instances(ctx.session, ctx.model)
        assert ctx.instance.state == ModelInstanceStateEnum.ERROR
        for task in ctx.instance.distributed_servers.workloads:
            task.state = ModelInstanceWorkloadStateEnum.STOPPED
        await controller._sync_managed_model_instances(ctx.session, ctx.model)
    assert ctx.instance.restart_count == 1
    assert ctx.instance.distributed_servers.workloads == []
    assert [peer.model_dump() for peer in healthy] == before
    assert all(call.args[0] is ctx.instance for call in ctx.write.call_args_list)


@pytest.mark.asyncio
async def test_mixed_stop_waits_for_legacy_router_and_reuses_its_token(
    managed_recovery, monkeypatch
):
    from gpustack.server import services
    from gpustack.schemas.workers import Worker

    ctx = managed_recovery
    engine = ctx.instance
    engine.group_id = 'g1'
    for item in engine.distributed_servers.workloads:
        item.state = ModelInstanceWorkloadStateEnum.STOPPED
    router = new_model_instance(2, 'router', 1, worker_id=2)
    router.role, router.group_id = 'router', 'g1'
    router.distributed_servers = None
    rows = {1: engine, 2: router}
    monkeypatch.setattr(
        ModelInstance,
        'one_by_id',
        AsyncMock(side_effect=lambda session, identity, **kw: rows[identity]),
    )
    monkeypatch.setattr(
        Worker,
        'one_by_id',
        AsyncMock(return_value=SimpleNamespace(system_principal_id=20)),
    )

    async def persist(row, session, source=None, **kwargs):
        for key, value in (source or {}).items():
            setattr(row, key, value)
        return row

    monkeypatch.setattr(ModelInstance, 'update', persist)
    delete = AsyncMock()
    monkeypatch.setattr(ModelInstance, 'delete', delete)
    monkeypatch.setattr(ModelInstance, '_invalidate_cached_all', AsyncMock())
    monkeypatch.setattr(services, 'delete_cache_by_key', AsyncMock())
    invalidate = AsyncMock()
    monkeypatch.setattr(services, 'invalidate_workers_allocated', invalidate)
    assert (
        await ctx.service.batch_delete([engine, router], require_all_stopped=True) == []
    )
    guard = router.distributed_servers.legacy_stop
    assert guard.worker_ids == [2]
    assert guard.worker_principal_ids == {2: 20}
    assert router.distributed_servers.workloads is None
    token = guard.token
    assert (
        await ctx.service.batch_delete([engine, router], require_all_stopped=True) == []
    )
    assert router.distributed_servers.legacy_stop.token == token
    delete.assert_not_awaited()
    router.distributed_servers.legacy_stop.confirmed_worker_ids = [2]
    assert await ctx.service.batch_delete(
        [engine, router], require_all_stopped=True
    ) == [engine.name, router.name]
    assert delete.await_count == 2
    assert invalidate.await_count == 3


@pytest.mark.asyncio
@pytest.mark.parametrize('task_evidence', [False, True])
async def test_empty_stop_ownership_only_covers_unassigned_taskless_rows(
    managed_recovery, monkeypatch, task_evidence
):
    ctx = managed_recovery
    ctx.instance.group_id = 'g1'
    waiting = new_model_instance(
        2, 'waiting', 1, worker_id=None, state=ModelInstanceStateEnum.PENDING
    )
    waiting.pid = 123 if task_evidence else None
    waiting.port, waiting.ports, waiting.named_ports = None, None, None

    async def persist(row, session, source=None, **kwargs):
        for key, value in (source or {}).items():
            setattr(row, key, value)
        return row

    monkeypatch.setattr(ModelInstance, 'update', persist)
    if task_evidence:
        with pytest.raises(ConflictException):
            await ctx.service.request_stop([ctx.instance, waiting], auto_commit=False)
        assert waiting.distributed_servers is None
    else:
        await ctx.service.request_stop([ctx.instance, waiting], auto_commit=False)
        assert waiting.distributed_servers.legacy_stop.worker_ids == []
        assert waiting.distributed_servers.workloads is None


@pytest.fixture
def smg_recovery(managed_recovery):
    ctx = managed_recovery
    ctx.instance.distributed_servers.workloads = [
        ModelInstanceWorkload(
            name=f'engine-{worker}',
            worker_id=worker,
            state='running',
            component=dict(
                kind='sglang_engine',
                **(dict(api_port=40000, dp_size=2, ready=True) if worker == 1 else {}),
            ),
        )
        for worker in (1, 2)
    ] + [
        ModelInstanceWorkload(
            name='mi-r0-smg-a0',
            worker_id=1,
            state='failed',
            component=dict(kind='sglang_smg', api_port=40001, metrics_port=40002),
        )
    ]
    ctx.instance.distributed_servers.orchestration_mode = (
        "managed"
        if ctx.instance.distributed_servers.workloads is not None
        else "legacy"
    )
    workers = [
        SimpleNamespace(
            id=worker_id,
            deleted_at=None,
            unreachable=False,
            state='ready',
            heartbeat_time=datetime.now(timezone.utc),
        )
        for worker_id in (1, 2)
    ]
    with patch(
        'gpustack.server.services.Worker.all_by_ids',
        AsyncMock(return_value=workers),
    ):
        yield ctx


@pytest.mark.asyncio
async def test_smg_failure_and_recovery_preserve_healthy_engine_generation(
    smg_recovery,
):
    ctx = smg_recovery
    ctx.instance.distributed_servers.smg_create_attempt = 0
    engines = [w.model_dump() for w in ctx.instance.distributed_servers.workloads[:2]]
    await ctx.service.reconcile_managed_instance(ctx.instance.id, 0)
    smg = ctx.instance.distributed_servers.workloads[-1]
    assert ctx.instance.state == ModelInstanceStateEnum.STARTING
    assert smg.component.stop_requested
    assert ctx.instance.distributed_servers.smg_create_attempt == 0
    assert 'SMG' in ctx.instance.state_message
    smg.state = ModelInstanceWorkloadStateEnum.STOPPED
    await ctx.service.reconcile_managed_instance(ctx.instance.id, 0)
    await ctx.service.reconcile_managed_instance(ctx.instance.id, 0)
    smg = ctx.instance.distributed_servers.workloads[-1]
    assert smg.name == 'mi-r0-smg-a1'
    assert smg.component.attempt == 1
    assert ctx.instance.distributed_servers.smg_create_attempt is None
    assert not smg.component.stop_requested
    assert smg.component.api_port == 40001
    assert smg.component.metrics_port == 40002
    assert smg.state == ModelInstanceWorkloadStateEnum.PENDING
    assert ctx.instance.state_message == ''
    assert ctx.instance.restart_count == 0
    assert ctx.instance.last_restart_time is None
    assert [
        w.model_dump() for w in ctx.instance.distributed_servers.workloads[:2]
    ] == engines


@pytest.mark.asyncio
@pytest.mark.parametrize('state', ['failed', 'unknown', 'running'])
async def test_smg_unconfirmed_stop_cannot_advance_attempt(smg_recovery, state):
    ctx = smg_recovery
    smg = ctx.instance.distributed_servers.workloads[-1]
    smg.state = ModelInstanceWorkloadStateEnum(state)
    smg.component.stop_requested = True
    await ctx.service.reconcile_managed_instance(ctx.instance.id, 0)
    assert ctx.instance.distributed_servers.workloads[-1].component.attempt == 0
    assert ctx.instance.restart_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'fence',
    [
        'restart_off',
        'draining',
        'model_restart',
        'inactive',
        'stale',
        'deleted',
        'replicas_zero',
        'not_allowed',
        'engine_unknown',
        'worker_unknown',
    ],
)
async def test_smg_recovery_obeys_current_instance_and_model_fences(
    smg_recovery, fence
):
    ctx = smg_recovery
    smg = ctx.instance.distributed_servers.workloads[-1]
    smg.state = ModelInstanceWorkloadStateEnum.STOPPED
    smg.component.stop_requested = True
    if fence == 'restart_off':
        ctx.model.restart_on_error = False
    elif fence == 'draining':
        ctx.instance.draining_since = datetime.now(timezone.utc)
    elif fence == 'model_restart':
        ctx.model.restarting_since = datetime.now(timezone.utc)
    elif fence == 'inactive':
        ctx.instance.state = ModelInstanceStateEnum.SCHEDULED
    elif fence == 'stale':
        ctx.model.stale = True
    elif fence == 'deleted':
        ctx.model.deleted_at = datetime.now(timezone.utc)
    elif fence == 'replicas_zero':
        ctx.model.replicas = 0
    elif fence == 'engine_unknown':
        ctx.instance.distributed_servers.workloads[0].state = (
            ModelInstanceWorkloadStateEnum.UNKNOWN
        )
    elif fence == 'worker_unknown':
        with patch(
            'gpustack.server.services.Worker.all_by_ids',
            AsyncMock(return_value=[]),
        ):
            await ctx.service.reconcile_managed_instance(ctx.instance.id, 0)
        assert ctx.instance.distributed_servers.workloads[-1].component.attempt == 0
        return
    await ctx.service.reconcile_managed_instance(
        ctx.instance.id, 0, allow_restart=fence != 'not_allowed'
    )
    assert ctx.instance.distributed_servers.workloads[-1].component.attempt == 0
    assert ctx.instance.restart_count == 0
    assert (
        all(
            w.state == ModelInstanceWorkloadStateEnum.RUNNING
            for w in ctx.instance.distributed_servers.workloads[:2]
        )
        or fence == 'engine_unknown'
    )
    if fence == 'restart_off':
        assert 'disabled' in ctx.instance.state_message


@pytest.mark.asyncio
async def test_engine_failure_takes_priority_over_smg_recovery(smg_recovery):
    ctx = smg_recovery
    ctx.instance.distributed_servers.workloads[0].state = (
        ModelInstanceWorkloadStateEnum.FAILED
    )
    await ctx.service.reconcile_managed_instance(ctx.instance.id, 0)
    assert ctx.instance.state == ModelInstanceStateEnum.ERROR
    assert 'engine-1' in ctx.instance.state_message
    assert ctx.instance.distributed_servers.workloads[-1].component.attempt == 0


@pytest.mark.asyncio
async def test_smg_backoff_survives_service_restart(smg_recovery, monkeypatch):
    now = _freeze_service_clock(monkeypatch)
    ctx = smg_recovery
    smg = ctx.instance.distributed_servers.workloads[-1]
    smg.state = ModelInstanceWorkloadStateEnum.STOPPED
    smg.component.stop_requested = True
    smg.component.attempt = 2
    smg.component.last_restart_time = now
    due = await ModelInstanceService(ctx.session).reconcile_managed_instance(
        ctx.instance.id, 0
    )
    assert due == 20
    assert ctx.instance.distributed_servers.workloads[-1].component.attempt == 2
    ctx.instance.distributed_servers.workloads[
        -1
    ].component.last_restart_time -= timedelta(seconds=21)
    await ModelInstanceService(ctx.session).reconcile_managed_instance(
        ctx.instance.id, 0
    )
    assert ctx.instance.distributed_servers.workloads[-1].component.attempt == 3


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'missing',
    ['none', 'engine', 'engine_api', 'smg_ready', 'smg_stop', 'smg_owner', 'worker'],
)
async def test_smg_readiness_requires_complete_engine_and_current_smg(
    smg_recovery, missing
):
    ctx = smg_recovery
    ctx.instance.state = ModelInstanceStateEnum.STARTING
    workloads = ctx.instance.distributed_servers.workloads
    workloads[-1].state = ModelInstanceWorkloadStateEnum.RUNNING
    workloads[-1].component.ready = True
    if missing == 'engine':
        workloads.pop(1)
    elif missing == 'engine_api':
        workloads[0].component.ready = False
    elif missing == 'smg_ready':
        workloads[-1].component.ready = False
    elif missing == 'smg_stop':
        workloads[-1].component.stop_requested = True
    elif missing == 'smg_owner':
        workloads[-1].worker_id = 2
    elif missing == 'worker':
        with patch(
            'gpustack.server.services.Worker.all_by_ids',
            AsyncMock(return_value=[]),
        ):
            await ctx.service.reconcile_managed_instance(ctx.instance.id, 0)
        assert ctx.instance.state == ModelInstanceStateEnum.STARTING
        return
    await ctx.service.reconcile_managed_instance(ctx.instance.id, 0)
    assert ctx.instance.state == (
        ModelInstanceStateEnum.RUNNING
        if missing == 'none'
        else ModelInstanceStateEnum.STARTING
    )


@pytest.mark.asyncio
async def test_controller_resumes_smg_backoff_and_unknown_observation(
    smg_recovery, monkeypatch
):
    now = _freeze_service_clock(monkeypatch)
    ctx = smg_recovery
    smg = ctx.instance.distributed_servers.workloads[-1]
    smg.state = ModelInstanceWorkloadStateEnum.UNKNOWN
    with patch.object(
        ModelInstance, 'all_by_field', AsyncMock(return_value=[ctx.instance])
    ):
        assert (
            await _controller()._sync_managed_model_instances(ctx.session, ctx.model)
            is None
        )
        assert ctx.instance.state == ModelInstanceStateEnum.RUNNING
        assert not smg.component.stop_requested
        smg = ctx.instance.distributed_servers.workloads[-1]
        smg.state = ModelInstanceWorkloadStateEnum.STOPPED
        smg.component.attempt = 1
        smg.component.last_restart_time = now
        due = await _controller()._sync_managed_model_instances(ctx.session, ctx.model)
        assert due == 10
    assert ctx.instance.restart_count == 0


@pytest.mark.asyncio
async def test_smg_recovery_checks_current_spec_under_instance_lock(smg_recovery):
    ctx = smg_recovery
    ctx.instance.spec_digest = 'old'
    smg = ctx.instance.distributed_servers.workloads[-1]
    smg.state = ModelInstanceWorkloadStateEnum.STOPPED
    with patch(
        'gpustack.server.controllers.model_members_stale', AsyncMock(return_value=True)
    ) as stale:
        await ctx.service.reconcile_managed_instance(ctx.instance.id, 0)
    stale.assert_awaited_once_with(ctx.session, ctx.model, [ctx.instance])
    assert ctx.instance.distributed_servers.workloads[-1].component.attempt == 0


@pytest.mark.asyncio
async def test_smg_unconfirmed_stop_does_not_republish_unchanged_state(smg_recovery):
    ctx = smg_recovery
    await ctx.service.reconcile_managed_instance(ctx.instance.id, 0)
    ctx.write.reset_mock()
    await ctx.service.reconcile_managed_instance(ctx.instance.id, 0)
    ctx.write.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('pending', ['running', 'unknown', 'stopped'])
async def test_engine_generation_restart_waits_for_smg_stop(smg_recovery, pending):
    ctx = smg_recovery
    ctx.instance.distributed_servers.smg_create_attempt = 0
    ctx.instance.state = ModelInstanceStateEnum.ERROR
    for workload in ctx.instance.distributed_servers.workloads[:2]:
        workload.state = ModelInstanceWorkloadStateEnum.STOPPED
        workload.component.ready = False if workload.component.api_port else None
    ctx.instance.distributed_servers.workloads[-1].state = (
        ModelInstanceWorkloadStateEnum(pending)
    )
    await ctx.service.reconcile_managed_instance(ctx.instance.id, 0)
    assert ctx.instance.restart_count == int(pending == 'stopped')
    if pending == 'stopped':
        assert ctx.instance.distributed_servers.workloads == []
        assert ctx.instance.distributed_servers.smg_create_attempt is None
    else:
        assert len(ctx.instance.distributed_servers.workloads) == 3


@pytest.mark.asyncio
@pytest.mark.parametrize('fence', ['deleted', 'new_generation'])
async def test_smg_reconcile_does_not_modify_stale_instance_generation(
    smg_recovery, fence
):
    ctx = smg_recovery
    ctx.instance.distributed_servers.workloads[-1].state = (
        ModelInstanceWorkloadStateEnum.STOPPED
    )
    if fence == 'deleted':
        ctx.instance.deleted_at = datetime.now(timezone.utc)
    else:
        ctx.instance.restart_count = 1
    await ctx.service.reconcile_managed_instance(ctx.instance.id, 0)
    ctx.write.assert_not_awaited()
    assert ctx.instance.distributed_servers.workloads[-1].component.attempt == 0


@pytest.mark.asyncio
@pytest.mark.parametrize('ready', [False, True])
async def test_unreachable_managed_instance_recovers_only_after_fresh_readiness(
    managed_recovery, ready
):
    ctx = managed_recovery
    ctx.instance.state = ModelInstanceStateEnum.UNREACHABLE
    resources = ctx.instance.computed_resource_claim.model_copy(deep=True)
    with (
        patch.object(
            ModelInstance, 'all_by_field', AsyncMock(return_value=[ctx.instance])
        ),
        patch.object(
            ctx.service.__class__,
            '_managed_instance_ready',
            AsyncMock(return_value=ready),
        ) as probe,
    ):
        await _controller()._sync_managed_model_instances(ctx.session, ctx.model)
    probe.assert_awaited_once()
    assert ctx.instance.state == (
        ModelInstanceStateEnum.RUNNING if ready else ModelInstanceStateEnum.UNREACHABLE
    )
    assert ctx.instance.restart_count == 0
    assert ctx.instance.computed_resource_claim == resources
    assert len(ctx.instance.distributed_servers.workloads) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'blocked', [None, 'unready', 'unknown', 'worker', 'draining', 'epoch']
)
async def test_managed_worker_recovery_preserves_generation_and_readiness_fences(
    managed_recovery, blocked
):
    from gpustack.schemas.workers import Worker, WorkerStateEnum

    ctx = managed_recovery
    ctx.instance.state = ModelInstanceStateEnum.UNREACHABLE
    for workload in ctx.instance.distributed_servers.workloads:
        for placement in workload.dp_rank_placements:
            if placement.node_rank == 0:
                placement.ready = blocked != 'unready'
    if blocked == 'unknown':
        ctx.instance.distributed_servers.workloads[1].state = (
            ModelInstanceWorkloadStateEnum.UNKNOWN
        )
    if blocked == 'draining':
        ctx.instance.draining_since = datetime.now(timezone.utc)
    if blocked == 'epoch':
        ctx.instance.restart_count = 1
    workers = [
        SimpleNamespace(
            id=worker_id,
            deleted_at=None,
            unreachable=blocked == 'worker',
            state=WorkerStateEnum.READY,
            heartbeat_time=datetime.now(timezone.utc),
        )
        for worker_id in (1, 2)
    ]
    with patch.object(Worker, 'all_by_ids', AsyncMock(return_value=workers)):
        await ctx.service.reconcile_managed_instance(ctx.instance.id, 0)
    assert ctx.instance.state == (
        ModelInstanceStateEnum.RUNNING
        if blocked is None
        else ModelInstanceStateEnum.UNREACHABLE
    )
    assert ctx.instance.restart_count == int(blocked == 'epoch')


@pytest.fixture
def maintenance_recovery(hybrid_recovery, monkeypatch):
    from gpustack.schemas.workers import Worker, WorkerStateEnum

    ctx = hybrid_recovery
    ctx.instance.cluster_id = 1
    ctx.instance.state = ModelInstanceStateEnum.UNREACHABLE
    ctx.workers = {
        worker_id: SimpleNamespace(
            id=worker_id,
            cluster_id=1,
            deleted_at=None,
            state=WorkerStateEnum.MAINTENANCE,
            heartbeat_time=datetime.now(timezone.utc),
            unreachable=False,
            proxy_mode=ModelInstanceProxyModeEnum.DIRECT,
            proxy_address=None,
        )
        for worker_id in (1, 2, 3, 4)
    }
    monkeypatch.setattr(
        Worker,
        'all_by_ids',
        AsyncMock(
            side_effect=lambda session, members, **kwargs: [
                ctx.workers[key] for key in members if key in ctx.workers
            ]
        ),
    )
    return ctx


def _use_managed_rank_topology(ctx):
    ctx.instance.distributed_servers.workloads = [
        ModelInstanceWorkload.model_validate(
            new_model_instance_workload(
                worker_id=worker_id,
                dp_rank=(worker_id - 1) // 2,
                node_rank=(worker_id - 1) % 2,
                state='running',
            )
        )
        for worker_id in (1, 2, 3, 4)
    ]
    for workload in ctx.instance.distributed_servers.workloads:
        for placement in workload.dp_rank_placements:
            placement.ready = placement.node_rank == 0


@pytest.mark.asyncio
@pytest.mark.parametrize('topology', ['hybrid', 'ranks'])
@pytest.mark.parametrize('lost_worker', [1, 2])
@pytest.mark.parametrize('other_api_lost', [False, True])
async def test_managed_maintenance_path_loss_uses_serving_topology(
    maintenance_recovery, topology, lost_worker, other_api_lost
):
    ctx = maintenance_recovery
    ctx.instance.state = ModelInstanceStateEnum.RUNNING
    if topology == 'ranks':
        _use_managed_rank_topology(ctx)
    trigger = ctx.workers[lost_worker]
    trigger.proxy_mode = ModelInstanceProxyModeEnum.TUNNEL
    if other_api_lost:
        ctx.workers[3].proxy_mode = ModelInstanceProxyModeEnum.WORKER
        ctx.workers[3].unreachable = True
    before = ctx.instance.model_dump()

    assert await ctx.service.managed_maintenance_paths_unavailable(
        ctx.instance, trigger
    ) is (lost_worker == 1 and other_api_lost)
    assert ctx.instance.model_dump() == before


@pytest.mark.asyncio
@pytest.mark.parametrize('blocked', ['draining', 'unready', 'failed', 'headless'])
async def test_maintenance_path_loss_requires_a_current_serving_owner(
    maintenance_recovery, blocked
):
    ctx = maintenance_recovery
    ctx.instance.state = ModelInstanceStateEnum.RUNNING
    for worker_id in (1, 2, 3):
        ctx.workers[worker_id].proxy_mode = ModelInstanceProxyModeEnum.TUNNEL
    trigger = ctx.workers[2 if blocked == 'headless' else 1]
    if blocked == 'draining':
        ctx.instance.draining_since = datetime.now(timezone.utc)
    elif blocked == 'unready':
        ctx.instance.distributed_servers.workloads[2].component.ready = False
    elif blocked == 'failed':
        ctx.instance.distributed_servers.workloads[2].state = (
            ModelInstanceWorkloadStateEnum.FAILED
        )
        ctx.instance.distributed_servers.workloads[2].component.ready = False
    before = ctx.instance.model_dump()

    assert not await ctx.service.managed_maintenance_paths_unavailable(
        ctx.instance, trigger
    )
    assert ctx.instance.model_dump() == before


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'blocked',
    [
        None,
        'worker_api',
        'headless_proxy',
        'one_api_proxy',
        'all_api_proxy',
        'tunnel_missing',
        'offline',
        'unknown',
        'unready',
        'missing',
        'deleted',
        'nonmaintenance',
        'starting',
    ],
)
async def test_managed_maintenance_recovery_requires_fresh_group_and_serving_path(
    maintenance_recovery, blocked
):
    from gpustack.schemas.workers import WorkerStateEnum

    ctx = maintenance_recovery
    if blocked == 'worker_api':
        for worker in ctx.workers.values():
            worker.unreachable = True
    if blocked in ('headless_proxy', 'one_api_proxy', 'all_api_proxy'):
        lost = (2,) if blocked == 'headless_proxy' else (1,)
        if blocked == 'all_api_proxy':
            lost = (1, 3)
        for worker_id in lost:
            ctx.workers[worker_id].proxy_mode = ModelInstanceProxyModeEnum.WORKER
            ctx.workers[worker_id].unreachable = True
    if blocked == 'tunnel_missing':
        for worker_id in (1, 3):
            ctx.workers[worker_id].proxy_mode = ModelInstanceProxyModeEnum.TUNNEL
    if blocked == 'offline':
        ctx.workers[2].heartbeat_time -= timedelta(days=1)
    if blocked == 'unknown':
        ctx.instance.distributed_servers.workloads[1].state = (
            ModelInstanceWorkloadStateEnum.UNKNOWN
        )
    if blocked == 'unready':
        ctx.instance.distributed_servers.workloads[2].component.ready = False
    if blocked == 'missing':
        del ctx.workers[4]
    if blocked == 'deleted':
        ctx.workers[4].deleted_at = datetime.now(timezone.utc)
    if blocked == 'nonmaintenance':
        ctx.workers[2].state = WorkerStateEnum.READY
        ctx.workers[2].unreachable = True
    if blocked == 'starting':
        ctx.instance.state = ModelInstanceStateEnum.STARTING
        ctx.workers[2].unreachable = True
    initial_state = ctx.instance.state
    before = ctx.instance.distributed_servers.model_dump()

    await ctx.service.reconcile_managed_instance(ctx.instance.id, 0)

    assert ctx.instance.state == (
        ModelInstanceStateEnum.RUNNING
        if blocked in (None, 'worker_api', 'headless_proxy', 'one_api_proxy', 'offline')
        else initial_state
    )
    assert ctx.instance.distributed_servers.model_dump() == before
    assert ctx.instance.restart_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize('report_first', [False, True])
@pytest.mark.parametrize('topology', ['hybrid', 'ranks'])
async def test_managed_maintenance_recovery_waits_for_report_and_path(
    maintenance_recovery, report_first, topology
):
    ctx = maintenance_recovery
    if topology == 'ranks':
        _use_managed_rank_topology(ctx)
    ctx.instance.distributed_servers = ctx.instance.distributed_servers.model_copy(
        update={'maintenance_pending_worker_ids': [1, 3]}
    )
    apis = {
        item.worker_id: managed_workload_serving_apis(item)[0]
        for item in ctx.instance.distributed_servers.workloads
        if managed_workload_serving_apis(item)
    }
    for worker_id, api in apis.items():
        api.ready = False
        ctx.workers[worker_id].proxy_mode = ModelInstanceProxyModeEnum.TUNNEL
    ctx.workers[3].heartbeat_time -= timedelta(days=1)
    ctx.workers[2].heartbeat_time -= timedelta(days=1)
    changes = ['report', 'path'] if report_first else ['path', 'report']
    for index, change in enumerate(changes):
        if change == 'report':
            apis[1].ready = True
            ctx.instance.distributed_servers = (
                ctx.instance.distributed_servers.model_copy(
                    update={'maintenance_pending_worker_ids': [3]}
                )
            )
        else:
            ctx.workers[1].proxy_address = 'http://127.0.0.1:30079'

        await ctx.service.reconcile_managed_instance(ctx.instance.id, 0)

        assert ctx.instance.state == (
            ModelInstanceStateEnum.RUNNING
            if index == 1
            else ModelInstanceStateEnum.UNREACHABLE
        )
        assert all(
            item.state == ModelInstanceWorkloadStateEnum.RUNNING
            for item in ctx.instance.distributed_servers.workloads
        )
    assert not apis[3].ready


@pytest.mark.asyncio
@pytest.mark.parametrize('topology', ['hybrid', 'ranks'])
@pytest.mark.parametrize(
    'blocked',
    [None, 'starting', 'unknown', 'failed', 'missing', 'nonmaintenance', 'api'],
)
async def test_managed_recovery_retains_maintenance_headless_runtime_facts(
    maintenance_recovery, topology, blocked
):
    from gpustack.schemas.workers import WorkerStateEnum

    ctx = maintenance_recovery
    if topology == 'ranks':
        _use_managed_rank_topology(ctx)
    ctx.instance.distributed_servers.maintenance_pending_worker_ids = [3]
    for api in managed_workload_serving_apis(
        ctx.instance.distributed_servers.workloads[2]
    ):
        api.ready = False
    ctx.workers[3].proxy_mode = ModelInstanceProxyModeEnum.TUNNEL
    ctx.workers[3].heartbeat_time -= timedelta(days=1)
    ctx.workers[2].heartbeat_time -= timedelta(days=1)
    ctx.workers[2].unreachable = True
    if blocked == 'starting':
        ctx.instance.state = ModelInstanceStateEnum.STARTING
    elif blocked in ('unknown', 'failed'):
        ctx.instance.distributed_servers.workloads[1].state = (
            ModelInstanceWorkloadStateEnum(blocked)
        )
    elif blocked == 'missing':
        del ctx.workers[2]
    elif blocked == 'nonmaintenance':
        ctx.workers[2].state = WorkerStateEnum.READY
    elif blocked == 'api':
        ctx.workers[1].heartbeat_time -= timedelta(days=1)
    initial_state = ctx.instance.state
    before = ctx.instance.distributed_servers.model_dump()

    await ctx.service.reconcile_managed_instance(ctx.instance.id, 0)

    expected = initial_state
    if blocked is None:
        expected = ModelInstanceStateEnum.RUNNING
    elif blocked == 'failed':
        expected = ModelInstanceStateEnum.ERROR
    assert ctx.instance.state == expected
    assert ctx.instance.distributed_servers.model_dump() == before
    assert ctx.instance.restart_count == 0


@pytest.mark.asyncio
async def test_pending_maintenance_paths_require_a_new_runtime_confirmation(
    maintenance_recovery,
):
    ctx = maintenance_recovery
    ctx.instance.distributed_servers = ctx.instance.distributed_servers.model_copy(
        update={'maintenance_pending_worker_ids': [1, 3]}
    )

    await ctx.service.reconcile_managed_instance(ctx.instance.id, 0)

    assert ctx.instance.state == ModelInstanceStateEnum.UNREACHABLE
    ctx.write.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'blocked', ['unknown', 'missing', 'deleted', 'not_maintenance']
)
async def test_pending_maintenance_worker_cannot_hide_lost_runtime_evidence(
    maintenance_recovery, blocked
):
    from gpustack.schemas.workers import WorkerStateEnum

    ctx = maintenance_recovery
    ctx.instance.distributed_servers = ctx.instance.distributed_servers.model_copy(
        update={'maintenance_pending_worker_ids': [3]}
    )
    ctx.instance.distributed_servers.workloads[2].component.ready = False
    ctx.workers[3].proxy_mode = ModelInstanceProxyModeEnum.TUNNEL
    ctx.workers[3].heartbeat_time -= timedelta(days=1)
    if blocked == 'unknown':
        ctx.instance.distributed_servers.workloads[2].state = (
            ModelInstanceWorkloadStateEnum.UNKNOWN
        )
    elif blocked == 'missing':
        del ctx.workers[3]
    elif blocked == 'deleted':
        ctx.workers[3].deleted_at = datetime.now(timezone.utc)
    else:
        ctx.workers[3].state = WorkerStateEnum.READY

    await ctx.service.reconcile_managed_instance(ctx.instance.id, 0)

    assert ctx.instance.state == ModelInstanceStateEnum.UNREACHABLE
    ctx.write.assert_not_awaited()


@pytest.mark.asyncio
async def test_managed_restart_retires_maintenance_pending_observations(
    managed_recovery,
):
    ctx = managed_recovery
    ctx.instance.state = ModelInstanceStateEnum.ERROR
    ctx.instance.distributed_servers = ctx.instance.distributed_servers.model_copy(
        update={'maintenance_pending_worker_ids': [1]}
    )
    for workload in ctx.instance.distributed_servers.workloads:
        workload.state = ModelInstanceWorkloadStateEnum.STOPPED

    await ctx.service.reconcile_managed_instance(ctx.instance.id, 0)

    assert ctx.instance.state == ModelInstanceStateEnum.SCHEDULED
    assert ctx.instance.distributed_servers.maintenance_pending_worker_ids == []


@pytest.mark.asyncio
@pytest.mark.parametrize('lost_worker', [1, 2])
@pytest.mark.parametrize('restart_enabled', [False, True])
async def test_smg_worker_disconnect_preserves_processes_and_recovers(
    smg_recovery, lost_worker, restart_enabled
):
    ctx = smg_recovery
    ctx.model.restart_on_error = restart_enabled
    ctx.instance.state = ModelInstanceStateEnum.UNREACHABLE
    workloads = ctx.instance.distributed_servers.workloads
    smg = workloads[-1]
    smg.state = ModelInstanceWorkloadStateEnum.RUNNING
    smg.component.ready = True
    for item in workloads:
        if item.worker_id == lost_worker:
            item.state = ModelInstanceWorkloadStateEnum.UNKNOWN
            if item.component.api_port is not None:
                item.component.ready = False
    before = ctx.instance.model_dump()
    for _ in range(2):
        assert await ctx.service.reconcile_managed_instance(ctx.instance.id, 0) is None
        assert ctx.instance.model_dump() == before
    for item in workloads:
        item.state = ModelInstanceWorkloadStateEnum.RUNNING
        if item.component.api_port is not None:
            item.component.ready = True
    await ctx.service.reconcile_managed_instance(ctx.instance.id, 0)
    assert ctx.instance.state == ModelInstanceStateEnum.RUNNING
    assert ctx.instance.restart_count == 0
    assert ctx.instance.distributed_servers.workloads[-1].component.attempt == 0
    assert not ctx.instance.distributed_servers.workloads[-1].component.stop_requested


@pytest.mark.asyncio
async def test_unreleased_drain_retry_has_a_nonzero_delay():
    add_after = await _reconcile_once(_controller(), drain_due=0)
    assert add_after.call_args.args[1] == 1.0


@pytest.mark.asyncio
@pytest.mark.parametrize("elapsed,expected", [(0.25, 0.75), (1.25, 0.0)])
async def test_drain_retry_accounts_for_time_spent_syncing_status(elapsed, expected):
    add_after = await _reconcile_once(
        _controller(), drain_due=0, status_elapsed=elapsed
    )
    assert add_after.call_args.args[1] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize('headless', [False, True])
@pytest.mark.parametrize('state', ['failed', 'stopped'])
async def test_hybrid_task_failure_uses_complete_group_recovery(
    managed_recovery, headless, state
):
    from tests.utils.model import new_hybrid_workload

    ctx = managed_recovery
    ctx.instance.distributed_servers.workloads = [
        ModelInstanceWorkload.model_validate(new_hybrid_workload(1, state='running')),
        ModelInstanceWorkload.model_validate(
            new_hybrid_workload(2, headless=headless, state=state)
        ),
    ]
    ctx.instance.distributed_servers.orchestration_mode = "managed"
    await ctx.service.reconcile_managed_instance(ctx.instance.id, 0)
    assert ctx.instance.state == ModelInstanceStateEnum.ERROR
    assert 'Worker 2' in ctx.instance.state_message
    assert ctx.instance.restart_count == 0


@pytest.fixture
def hybrid_recovery(managed_recovery):
    from tests.utils.model import new_hybrid_workload

    ctx = managed_recovery
    ctx.model.backend = 'vLLM'
    ctx.model.backend_parameters = ['--data-parallel-hybrid-lb', '--tp=4', '--dp=2']
    ctx.instance.worker_ip = '10.0.0.1'
    ctx.instance.gpu_indexes = [0, 1]
    ctx.instance.distributed_servers.subordinate_workers = [
        ModelInstanceSubordinateWorker(
            worker_id=w, worker_ip=f'10.0.0.{w}', gpu_indexes=[0, 1]
        )
        for w in (2, 3, 4)
    ]
    ctx.instance.distributed_servers.workloads = [
        ModelInstanceWorkload.model_validate(
            new_hybrid_workload(w, headless=w in (2, 4), state='running')
        )
        for w in (1, 2, 3, 4)
    ]
    ctx.instance.distributed_servers.orchestration_mode = "managed"
    for task in ctx.instance.distributed_servers.workloads:
        if task.component.api_port:
            task.component.dp_size, task.component.ready = 1, True
    return ctx


@pytest.mark.asyncio
@pytest.mark.parametrize('worker_id', [1, 2, 3, 4])
@pytest.mark.parametrize('failure', ['failed', 'stopped'])
async def test_hybrid_any_required_task_failure_withdraws_all_apis(
    hybrid_recovery, worker_id, failure
):
    from gpustack.utils.model_instance_workers import model_instance_endpoints

    ctx = hybrid_recovery
    assert len(model_instance_endpoints(ctx.instance)) == 2
    task = ctx.instance.distributed_servers.workloads[worker_id - 1]
    task.state = ModelInstanceWorkloadStateEnum(failure)
    resources = ctx.instance.computed_resource_claim.model_copy(deep=True)
    await ctx.service.reconcile_managed_instance(ctx.instance.id, 0)
    assert ctx.instance.state == ModelInstanceStateEnum.ERROR
    assert f'Worker {worker_id}' in ctx.instance.state_message
    assert model_instance_endpoints(ctx.instance) == []
    assert ctx.instance.restart_count == 0
    assert len(ctx.instance.distributed_servers.workloads) == 4
    assert ctx.instance.computed_resource_claim == resources
    assert ctx.instance.ports == [40000]


@pytest.mark.asyncio
async def test_failure_message_uses_the_resolved_worker_name(hybrid_recovery):
    ctx = hybrid_recovery
    task = ctx.instance.distributed_servers.workloads[0]
    task.state = ModelInstanceWorkloadStateEnum.FAILED
    ctx.worker_lookup.return_value = SimpleNamespace(name='gpu-node-01')

    await ctx.service.reconcile_managed_instance(ctx.instance.id, 0)

    ctx.worker_lookup.assert_awaited_once_with(task.worker_id)
    assert ctx.instance.state == ModelInstanceStateEnum.ERROR
    assert '(gpu-node-01)' in ctx.instance.state_message


@pytest.mark.asyncio
async def test_failure_message_omits_an_unresolved_worker_name(hybrid_recovery):
    ctx = hybrid_recovery
    task = ctx.instance.distributed_servers.workloads[0]
    task.state = ModelInstanceWorkloadStateEnum.FAILED

    await ctx.service.reconcile_managed_instance(ctx.instance.id, 0)

    ctx.worker_lookup.assert_awaited_once_with(task.worker_id)
    message = ctx.instance.state_message
    assert f'on Worker {task.worker_id} has failed.' in message
    assert '()' not in message
    assert 'None' not in message


@pytest.mark.asyncio
@pytest.mark.parametrize('worker_id', [1, 2, 3, 4])
@pytest.mark.parametrize('pending', ['pending', 'running', 'failed', 'unknown'])
async def test_hybrid_recovery_waits_for_every_task_then_advances_once(
    hybrid_recovery, worker_id, pending
):
    ctx = hybrid_recovery
    ctx.instance.state = ModelInstanceStateEnum.ERROR
    for task in ctx.instance.distributed_servers.workloads:
        task.state = ModelInstanceWorkloadStateEnum.STOPPED
        task.component.ready = False if task.component.api_port else None
    last = ctx.instance.distributed_servers.workloads[worker_id - 1]
    last.state = ModelInstanceWorkloadStateEnum(pending)
    resources = ctx.instance.computed_resource_claim.model_copy(deep=True)
    await ctx.service.reconcile_managed_instance(ctx.instance.id, 0)
    ctx.write.assert_not_awaited()
    assert ctx.instance.restart_count == 0
    last.state = ModelInstanceWorkloadStateEnum.STOPPED
    await ctx.service.reconcile_managed_instance(ctx.instance.id, 0)
    await ctx.service.reconcile_managed_instance(ctx.instance.id, 0)
    await ctx.service.reconcile_managed_instance(ctx.instance.id, 1)
    assert ctx.instance.restart_count == 1
    assert ctx.instance.state == ModelInstanceStateEnum.SCHEDULED
    assert ctx.instance.distributed_servers.workloads == []
    assert ctx.instance.computed_resource_claim == resources
    assert [
        w.worker_id for w in ctx.instance.distributed_servers.subordinate_workers
    ] == [2, 3, 4]
    ctx.write.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize('pd', [False, True])
async def test_hybrid_user_delete_keeps_ordinary_fast_path_and_pd_stop_barrier(
    hybrid_recovery, monkeypatch, pd
):
    from gpustack.server import services

    ctx = hybrid_recovery
    if pd:
        ctx.instance.role, ctx.instance.group_id = 'prefill', 'group'
    deleted = AsyncMock()
    monkeypatch.setattr(ModelInstance, 'delete', deleted)
    monkeypatch.setattr(ModelInstance, '_invalidate_cached_all', AsyncMock())
    monkeypatch.setattr(services, 'delete_cache_by_key', AsyncMock())
    monkeypatch.setattr(services, 'invalidate_workers_allocated', AsyncMock())

    async def apply(row, session, source=None, **kwargs):
        for key, value in (source or {}).items():
            setattr(row, key, value)

    monkeypatch.setattr(ModelInstance, 'update', apply)
    assert await ctx.service.delete(ctx.instance) is (not pd)
    assert deleted.await_count == int(not pd)
    if pd:
        assert ctx.instance.draining_since is not None
        assert ctx.instance.distributed_servers.stop_requested
        assert len(ctx.instance.distributed_servers.workloads) == 4
        for task in ctx.instance.distributed_servers.workloads:
            task.state = ModelInstanceWorkloadStateEnum.STOPPED
            task.component.ready = False if task.component.api_port else None
        assert await ctx.service.delete(ctx.instance)
        deleted.assert_awaited_once()
    else:
        assert ctx.instance.draining_since is None
        assert not ctx.instance.distributed_servers.stop_requested


@pytest.mark.asyncio
@pytest.mark.parametrize('stopped', [False, True])
async def test_ep_only_switches_to_single_entry_only_after_all_tasks_stop(
    managed_recovery, stopped
):
    from gpustack.schemas.models import BackendEnum, ModelInstanceComponent

    ctx = managed_recovery
    ctx.model.backend = BackendEnum.SGLANG
    ctx.model.backend_parameters = ['--ep-size', '2']
    ctx.instance.computed_resource_claim.ram = 3 * 1024**3
    ctx.instance.state = ModelInstanceStateEnum.ERROR
    for item in ctx.instance.distributed_servers.workloads:
        item.component = ModelInstanceComponent(kind='sglang_engine')
        item.dp_rank_placements = []
        item.state = ModelInstanceWorkloadStateEnum.STOPPED
    if not stopped:
        ctx.instance.distributed_servers.workloads[0].state = (
            ModelInstanceWorkloadStateEnum.RUNNING
        )
    await ctx.service.reconcile_managed_instance(ctx.instance.id, 0)
    if stopped:
        assert ctx.instance.distributed_servers.workloads is None
        assert ctx.instance.port is None and ctx.instance.ports is None
        assert ctx.instance.named_ports is None
        assert ctx.instance.computed_resource_claim.ram == 1024**3
        assert ctx.instance.restart_count == 1
    else:
        ctx.write.assert_not_awaited()
        assert ctx.instance.computed_resource_claim.ram == 3 * 1024**3
        assert ctx.instance.distributed_servers.workloads


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'edited', [None, 'respelled', 'primary', 'draft', 'remove_draft', 'lora']
)
async def test_managed_recovery_prepares_files_for_the_adopted_spec(
    managed_recovery, monkeypatch, edited
):
    from gpustack.schemas.model_files import ModelFile
    from gpustack.schemas.models import (
        LoraListEntry,
        ModelSource,
        SpeculativeConfig,
        ModelConfigSnapshot,
    )
    from gpustack.schemas.cache_services import CacheConfigSnapshot
    from gpustack.schemas.workers import Worker
    from gpustack.server import controllers
    from gpustack.validation.scheduler import EngineValidation
    from sqlalchemy.orm.attributes import set_committed_value

    ctx = managed_recovery
    ctx.session.info = {}
    ctx.model.backend = 'vLLM'
    ctx.model.backend_parameters = ['--data-parallel-external-lb', '--tp=1', '--dp=2']
    monkeypatch.setattr(
        'gpustack.utils.model_source.get_catalog_draft_models',
        AsyncMock(return_value=[]),
    )
    worker = SimpleNamespace(id=ctx.instance.worker_id)
    monkeypatch.setattr(Worker, 'one_by_id', AsyncMock(return_value=worker))
    cache_config = AsyncMock(return_value=None)
    monkeypatch.setattr(
        'gpustack.server.services.resolve_instance_cache_config_safe', cache_config
    )
    ctx.instance.cache_config = CacheConfigSnapshot(cache_service_id=1, injected=True)
    ctx.instance.model_config_snapshot = ModelConfigSnapshot(
        backend_parameters=['--old']
    )
    ctx.model.speculative_config = SpeculativeConfig(draft_model='/models/draft-A')
    ctx.instance.source = ctx.model.source
    ctx.instance.huggingface_repo_id = ctx.model.huggingface_repo_id
    ctx.instance.resolved_path = '/models/primary-A'
    ctx.instance.draft_model_source = ModelSource(
        source='local_path', local_path='/models/draft-A'
    )
    ctx.instance.draft_model_resolved_path = '/models/draft-A'
    ctx.instance.download_progress = 100
    ctx.instance.draft_model_download_progress = 100
    ctx.instance.spec_digest = await controllers.model_spec_digest(
        ctx.session, ctx.model
    )
    decision = EngineValidation(mode="warn", warnings=["old configuration"])
    ctx.instance.scheduler_validation_result = decision.model_copy(deep=True)
    ctx.model.scheduler_validation = "strict"
    old_files = [
        ModelFile(
            id=wid,
            worker_id=wid,
            source=ctx.model.source,
            huggingface_repo_id=ctx.model.huggingface_repo_id,
            state='ready',
            resolved_paths=['/models/primary-A'],
        )
        for wid in (1, 2)
    ]
    set_committed_value(ctx.instance, 'model_files', old_files)
    old_draft_files = [
        ModelFile(
            id=wid + 2,
            worker_id=wid,
            source='local_path',
            local_path='/models/draft-A',
            state='ready',
            resolved_paths=['/models/draft-A'],
        )
        for wid in (1, 2)
    ]
    set_committed_value(ctx.instance, 'draft_model_files', old_draft_files)
    if edited == 'primary':
        ctx.model.source = SourceEnum.LOCAL_PATH
        ctx.model.local_path = '/models/primary-B'
        ctx.model.huggingface_repo_id = None
    elif edited == 'respelled':
        # A form fills in what it shows beside a switch that is off.
        ctx.model.speculative_config = SpeculativeConfig(
            draft_model='/models/draft-A', num_draft_tokens=4
        )
    elif edited == 'draft':
        ctx.model.speculative_config = SpeculativeConfig(draft_model='/models/draft-B')
    elif edited == 'remove_draft':
        ctx.model.speculative_config = None
    elif edited == 'lora':
        ctx.model.backend_parameters.append('--enable-lora')
        ctx.model.lora_list = [
            LoraListEntry(
                lora_name='adapter',
                source='huggingface',
                lora_repo_name='org/adapter',
            )
        ]
    ctx.session.info.clear()
    ctx.instance.state = ModelInstanceStateEnum.ERROR
    for task in ctx.instance.distributed_servers.workloads:
        task.state = ModelInstanceWorkloadStateEnum.STOPPED

    await ctx.service.reconcile_managed_instance(ctx.instance.id, 0)

    assert ctx.instance.spec_digest == await controllers.model_spec_digest(
        ctx.session, ctx.model
    )
    if edited in (None, 'respelled'):
        assert ctx.instance.scheduler_validation_result == decision
        assert ctx.instance.model_files == old_files
        assert ctx.instance.resolved_path == '/models/primary-A'
        ctx.session.execute.assert_not_awaited()
        cache_config.assert_not_awaited()
        assert ctx.instance.cache_config.injected is True
        return
    assert ctx.instance.source == ctx.model.source
    assert ctx.instance.huggingface_repo_id == ctx.model.huggingface_repo_id
    assert ctx.instance.local_path == ctx.model.local_path
    assert ctx.instance.resolved_path is None
    assert ctx.instance.draft_model_resolved_path is None
    assert ctx.instance.download_progress is None
    assert ctx.instance.draft_model_download_progress is None
    assert ctx.instance.cache_config is None
    assert ctx.instance.model_config_snapshot is None
    assert ctx.instance.scheduler_validation_result == EngineValidation(mode="strict")
    assert EngineValidation.for_launch(ctx.instance).mode == "strict"
    cache_config.assert_awaited_once_with(
        ctx.session,
        ctx.model,
        worker=worker,
        spans_workers=True,
        backend_family=BackendEnum.VLLM,
        validation=ctx.instance.scheduler_validation_result,
    )
    assert ctx.instance.model_files == []
    assert ctx.instance.draft_model_files == []
    assert ctx.session.execute.await_count == 2
    from gpustack.schemas.links import (
        ModelInstanceModelFileLink,
        ModelInstanceDraftModelFileLink,
    )

    for call, link in zip(
        ctx.session.execute.await_args_list,
        (ModelInstanceModelFileLink, ModelInstanceDraftModelFileLink),
    ):
        statement = call.args[0]
        assert statement.table.name == link.__tablename__
        assert statement.compile().params == {'model_instance_id_1': ctx.instance.id}
    assert not controllers._instance_model_files_complete(ctx.instance, ctx.model)
    if edited == 'remove_draft':
        assert ctx.instance.draft_model_source is None
    else:
        assert ctx.instance.draft_model_source.local_path == (
            '/models/draft-B' if edited == 'draft' else '/models/draft-A'
        )
    ctx.instance.cluster_id = 1
    primary_files = [
        ModelFile(
            id=wid + 4,
            worker_id=wid,
            cluster_id=1,
            source=ctx.model.source,
            huggingface_repo_id=ctx.model.huggingface_repo_id,
            local_path=ctx.model.local_path,
            state='ready',
            resolved_paths=[ctx.model.local_path or '/models/primary-A'],
        )
        for wid in (1, 2)
    ]
    draft_source = ctx.instance.draft_model_source
    draft_files = (
        [
            ModelFile(
                id=wid + 6,
                worker_id=wid,
                cluster_id=1,
                source='local_path',
                local_path=draft_source.local_path,
                state='ready',
                resolved_paths=[draft_source.local_path],
            )
            for wid in (1, 2)
        ]
        if draft_source
        else []
    )
    by_source = {ctx.instance.model_source_index: primary_files}
    if draft_source:
        by_source[draft_source.model_source_index] = draft_files
    monkeypatch.setattr(
        controllers.ModelFileService,
        'get_by_source_index',
        AsyncMock(side_effect=lambda index: by_source.get(index, [])),
    )
    monkeypatch.setattr(
        controllers.ModelFileService, 'get_by_resolved_path', AsyncMock(return_value=[])
    )
    create_file = AsyncMock()
    monkeypatch.setattr(ModelFile, 'create', create_file)
    primary_files = await controllers.get_or_create_model_files_for_instance(
        ctx.session, ctx.instance
    )
    if draft_source:
        draft_files = await controllers.get_or_create_model_files_for_instance(
            ctx.session, ctx.instance, is_draft_model=True
        )
    create_file.assert_not_awaited()
    set_committed_value(ctx.instance, 'model_files', primary_files)
    set_committed_value(ctx.instance, 'draft_model_files', draft_files)
    ctx.instance.state = ModelInstanceStateEnum.INITIALIZING
    monkeypatch.setattr(
        controllers, '_build_mounted_loras_payload', AsyncMock(return_value=([], []))
    )
    monkeypatch.setattr(
        controllers,
        '_get_worker_tenant_scopes',
        AsyncMock(return_value={1: (1, None), 2: (1, None)}),
    )
    assert await controllers._promote_to_starting_if_complete(ctx.session, ctx.instance)
    assert ctx.instance.resolved_path == primary_files[0].resolved_paths[0]
    assert ctx.instance.draft_model_resolved_path == (
        draft_source.local_path if draft_source else None
    )


@pytest.mark.asyncio
@pytest.mark.parametrize('stale_sibling', [False, True])
@pytest.mark.parametrize('fence', [None, 'pd', 'own_stale'])
async def test_current_smg_recovers_despite_a_stale_sibling(
    smg_recovery, stale_sibling, fence
):
    from gpustack.server.controllers import model_members_stale, model_spec_digest

    ctx = smg_recovery
    ctx.session.info = {}
    ctx.model.backend = 'SGLang'
    ctx.model.backend_parameters = ['--dp-size=2']
    ctx.model.replicas = 2
    ctx.instance.spec_digest = await model_spec_digest(ctx.session, ctx.model)
    sibling = ctx.instance.model_copy(deep=True, update={'id': 2, 'spec_digest': 'old'})
    ctx.model.stale = await model_members_stale(
        ctx.session,
        ctx.model,
        [ctx.instance, sibling] if stale_sibling else [ctx.instance],
    )
    if fence == 'pd':
        ctx.instance.group_id = 'group'
    elif fence == 'own_stale':
        ctx.instance.spec_digest = 'old'
    smg = ctx.instance.distributed_servers.workloads[-1]
    smg.state = ModelInstanceWorkloadStateEnum.STOPPED
    smg.component.stop_requested = True
    await ctx.service.reconcile_managed_instance(ctx.instance.id, 0)
    expected = int(fence != 'own_stale' and not (fence == 'pd' and stale_sibling))
    assert ctx.instance.distributed_servers.workloads[-1].component.attempt == expected


@pytest.mark.asyncio
async def test_recovery_serializes_with_inflight_file_preparation(
    managed_recovery, monkeypatch
):
    from gpustack.schemas.model_files import ModelFile
    from gpustack.server import controllers
    from sqlalchemy.orm.attributes import set_committed_value

    ctx = managed_recovery
    ctx.session.info = {}
    ctx.model.backend = 'vLLM'
    ctx.model.backend_parameters = ['--data-parallel-external-lb', '--tp=1', '--dp=2']
    current = ctx.instance
    current.cluster_id = 1
    current.source = ctx.model.source
    current.huggingface_repo_id = ctx.model.huggingface_repo_id
    current.spec_digest = await controllers.model_spec_digest(ctx.session, ctx.model)
    current.state = ModelInstanceStateEnum.INITIALIZING
    current.distributed_servers.workloads = []
    preparing = current.model_copy(deep=True)
    files = [
        ModelFile(
            id=wid,
            worker_id=wid,
            cluster_id=1,
            source=current.source,
            huggingface_repo_id=current.huggingface_repo_id,
            state='ready',
            resolved_paths=['/models/model-A'],
        )
        for wid in (1, 2)
    ]
    lookup_started, resume_lookup, recovery_started = (
        asyncio.Event(),
        asyncio.Event(),
        asyncio.Event(),
    )
    lock = asyncio.Lock()
    held = set()
    writer = MagicMock()

    async def acquire(session):
        if session not in held:
            await lock.acquire()
            held.add(session)

    def release(session):
        if session in held:
            held.remove(session)
            lock.release()

    async def load(session, id, *, for_update=False, options=None, **kwargs):
        if session is ctx.session:
            recovery_started.set()
        if for_update:
            await acquire(session)
        return preparing if options is not None else current

    async def load_files(session, id, *, for_update=False):
        if for_update:
            await acquire(session)
        return current

    async def lookup(index):
        assert index == preparing.model_source_index
        lookup_started.set()
        await resume_lookup.wait()
        return files

    monkeypatch.setattr(ModelInstance, 'one_by_id', AsyncMock(side_effect=load))
    monkeypatch.setattr(
        ModelInstance, 'one_by_id_with_model_files', AsyncMock(side_effect=load_files)
    )
    monkeypatch.setattr(Model, 'one_by_id', AsyncMock(return_value=ctx.model))
    monkeypatch.setattr(
        'gpustack.server.services.Worker.one_by_id', AsyncMock(return_value=None)
    )
    monkeypatch.setattr(
        controllers,
        '_get_worker_tenant_scopes',
        AsyncMock(return_value={1: (1, None), 2: (1, None)}),
    )
    monkeypatch.setattr(
        controllers.ModelFileService,
        'get_by_source_index',
        AsyncMock(side_effect=lookup),
    )
    writer.exec = AsyncMock(return_value=SimpleNamespace(first=lambda: None))
    pending = []
    writer.add.side_effect = pending.append

    async def commit_writer():
        if pending:
            set_committed_value(current, 'model_files', files)
            pending.clear()
        release(writer)

    async def commit_recovery():
        release(ctx.session)
        # A Worker can begin the replacement while the old preparation unwinds.
        current.state = ModelInstanceStateEnum.INITIALIZING

    writer.commit = AsyncMock(side_effect=commit_writer)
    ctx.session.commit.side_effect = commit_recovery

    task = asyncio.create_task(
        controllers.ensure_instance_model_file(writer, preparing)
    )
    await asyncio.wait_for(lookup_started.wait(), timeout=2)
    ctx.model.source = SourceEnum.LOCAL_PATH
    ctx.model.huggingface_repo_id = None
    ctx.model.local_path = '/models/model-B'
    ctx.session.info.clear()
    current.state = ModelInstanceStateEnum.ERROR
    recovery = asyncio.create_task(
        ctx.service.reconcile_managed_instance(current.id, 0)
    )
    try:
        await asyncio.wait_for(recovery_started.wait(), timeout=2)
        resume_lookup.set()
        await asyncio.wait_for(asyncio.gather(task, recovery), timeout=2)
    finally:
        resume_lookup.set()
        task.cancel()
        recovery.cancel()
        await asyncio.gather(task, recovery, return_exceptions=True)
        release(writer)
        release(ctx.session)
    assert current.restart_count == 1
    assert current.local_path == '/models/model-B'
    assert current.spec_digest == await controllers.model_spec_digest(
        ctx.session, ctx.model
    )
    assert current.resolved_path is None
    assert current.model_files == []


@pytest.mark.asyncio
@pytest.mark.parametrize("concurrent_state", ["modified", "deleted", "unchanged"])
async def test_lock_replica_sync_intent_rolls_back_on_mismatch(
    monkeypatch, concurrent_state
):
    from gpustack.server import controllers

    model = Model(
        id=1,
        name="m",
        replicas=1,
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/repo",
        owner_principal_id=1,
        cluster_id=1,
    )
    expected = controllers._replica_sync_intent(model)
    if concurrent_state == "modified":
        current = model.model_copy(update={"replicas": 0})
    elif concurrent_state == "deleted":
        current = None
    else:
        current = model.model_copy()

    load = AsyncMock(return_value=current)
    monkeypatch.setattr(Model, "one_by_id", load)
    session = SimpleNamespace(rollback=AsyncMock())

    matched = await controllers._lock_replica_sync_intent(session, model, expected)

    load.assert_awaited_once_with(session, model.id, for_update=True, refresh=True)
    if concurrent_state == "unchanged":
        assert matched is True
        session.rollback.assert_not_awaited()
    else:
        assert matched is False
        session.rollback.assert_awaited_once_with()


@pytest.mark.asyncio
async def test_sync_model_status_rolls_back_lock_when_intent_changes(monkeypatch):
    from gpustack.schemas.models import DisaggregationSpec
    from gpustack.server import controllers

    model = Model(
        id=1,
        name="pd-model",
        replicas=1,
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/repo",
        owner_principal_id=1,
        cluster_id=1,
        disaggregation=DisaggregationSpec(mode="vllm-nixl"),
        roles=[
            RoleSpec(name="prefill", replicas=1),
            RoleSpec(name="decode", replicas=1),
            RoleSpec(name="router", replicas=1, cpu_only=True),
        ],
    )
    changed = model.model_copy(update={"replicas": 0})
    session = SimpleNamespace(commit=AsyncMock(), rollback=AsyncMock())
    update = AsyncMock()
    monkeypatch.setattr(ModelInstance, "all_by_field", AsyncMock(return_value=[]))
    monkeypatch.setattr(
        controllers, "load_pd_execution_model", AsyncMock(return_value=model)
    )
    monkeypatch.setattr(controllers, "_reconcile_router_membership", AsyncMock())
    monkeypatch.setattr(
        controllers, "_degradation_reasons", AsyncMock(return_value=([], None))
    )
    monkeypatch.setattr(
        controllers, "model_members_stale", AsyncMock(return_value=False)
    )
    monkeypatch.setattr(Model, "one_by_id", AsyncMock(return_value=changed))
    monkeypatch.setattr(controllers.ModelService, "update", update)

    updated = await controllers.sync_model_status(session, model)

    assert updated is False
    session.rollback.assert_awaited_once_with()
    update.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("ranks", [1, 2, 4])
async def test_managed_restart_rebinds_sglang_command_ranks(
    smg_recovery, monkeypatch, ranks
):
    from gpustack.schemas.inference_backend import VersionConfigDict
    from gpustack.schemas.models import SGLangRoutingPlan

    ctx = smg_recovery
    ctx.model.backend = ctx.instance.backend = BackendEnum.SGLANG
    ctx.model.backend_version = "release-custom"
    ctx.instance.computed_resource_claim.ram = 3 << 30
    servers = ctx.instance.distributed_servers
    servers.sglang_routing_plan = SGLangRoutingPlan(
        ranks=2, attention=True, router="native"
    )
    for workload in servers.workloads:
        workload.state = ModelInstanceWorkloadStateEnum.STOPPED
    definition = InferenceBackend(
        backend_name="SGLang",
        version_configs=VersionConfigDict(
            root={
                "release-custom": {
                    "image_name": "gpustack/runner:cuda13.0-sglang1.0.0",
                    "run_command": f"--attn-dp-size={ranks}",
                }
            }
        ),
    )
    monkeypatch.setattr(
        InferenceBackend, "one_by_fields", AsyncMock(side_effect=[definition, None])
    )
    source, _ = await ctx.service._managed_restart(ctx.instance, servers.workloads)
    updated = source["distributed_servers"]
    if ranks == 1:
        assert updated.workloads is None and updated.sglang_routing_plan is None
        assert source["computed_resource_claim"].ram == 1 << 30
    else:
        assert updated.workloads == []
        assert updated.sglang_routing_plan.ranks == ranks
        assert "computed_resource_claim" not in source
    for field in ("port", "ports", "named_ports"):
        if ranks == 2:
            assert field not in source
        else:
            assert source[field] is None


@pytest.mark.asyncio
async def test_invalid_sglang_restart_preserves_stopped_generation(
    smg_recovery, monkeypatch
):
    from gpustack.schemas.inference_backend import VersionConfigDict
    from gpustack.schemas.models import SGLangRoutingPlan

    ctx = smg_recovery
    ctx.model.backend = ctx.instance.backend = BackendEnum.SGLANG
    ctx.model.backend_version = "release-custom"
    ctx.instance.state = ModelInstanceStateEnum.ERROR
    ctx.instance.computed_resource_claim.ram = 3 << 30
    servers = ctx.instance.distributed_servers
    servers.sglang_routing_plan = SGLangRoutingPlan(
        ranks=2, attention=True, router="native"
    )
    for workload in servers.workloads:
        workload.state = ModelInstanceWorkloadStateEnum.STOPPED
    definition = InferenceBackend(
        backend_name="SGLang",
        version_configs=VersionConfigDict(
            root={
                "release-custom": {
                    "image_name": "gpustack/runner:cuda13.0-sglang1.0.0",
                    "run_command": "--attn-dp-size=bad",
                }
            }
        ),
    )
    monkeypatch.setattr(
        InferenceBackend, "one_by_fields", AsyncMock(side_effect=[definition, None] * 2)
    )
    before = ctx.instance.model_dump(exclude={"state_message"})
    await ctx.service.reconcile_managed_instance(ctx.instance.id, 0)
    assert "--attn-dp-size requires a positive integer" in ctx.instance.state_message
    assert ctx.instance.model_dump(exclude={"state_message"}) == before

    definition.version_configs.root["release-custom"].run_command = "--attn-dp-size=2"
    await ctx.service.reconcile_managed_instance(ctx.instance.id, 0)
    assert ctx.instance.restart_count == 1
    assert ctx.instance.state == ModelInstanceStateEnum.SCHEDULED
    assert (
        ctx.instance.distributed_servers.sglang_routing_plan
        == servers.sglang_routing_plan
    )
    assert ctx.instance.computed_resource_claim.ram == 3 << 30
