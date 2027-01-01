"""Regression tests for scheduler bus-subscription parameters (issue #4794)."""

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from asyncmy.constants.ER import LOCK_WAIT_TIMEOUT
from asyncmy.errors import OperationalError as MySQLOperationalError
from sqlalchemy.exc import OperationalError
from sqlalchemy.exc import TimeoutError as SQLAlchemyTimeoutError

from gpustack.scheduler import scheduler as scheduling
from gpustack.scheduler.scheduler import Scheduler
from gpustack.schemas.models import (
    ComputedResourceClaim,
    DistributedServers,
    ModelInstance,
    RouterCPURejection,
)
from gpustack.server.bus import Event, EventBus, EventType
from tests.utils.model import new_model, new_model_instance


@pytest.mark.parametrize('state', ['pending', 'scheduled'])
@pytest.mark.parametrize('workload_state', ['pending', 'running', 'unknown', 'stopped'])
def test_periodic_scheduling_waits_until_the_manifest_is_retired(state, workload_state):
    from tests.utils.model import new_model_instance_workload

    scheduler = Scheduler(SimpleNamespace(cache_dir=None), check_interval=180)
    instance = new_model_instance(7, 'managed', 1, state=state)
    instance.worker_id = 1 if state == 'scheduled' else None
    instance.created_at = datetime.now(timezone.utc) - timedelta(minutes=10)
    instance.updated_at = datetime.now(timezone.utc) - timedelta(minutes=5)
    instance.distributed_servers = DistributedServers(
        workloads=[new_model_instance_workload(state=workload_state)]
    )
    assert not scheduler._should_schedule(instance)
    instance.distributed_servers.workloads = []
    instance.distributed_servers.orchestration_mode = "managed"
    assert scheduler._should_schedule(instance)


def test_a_new_scheduler_places_what_its_predecessor_left_analyzing():
    """A placement cut short by a Server that went away is taken up as soon as
    a scheduler starts, not after the instance has sat still for minutes."""
    scheduler = Scheduler(SimpleNamespace(cache_dir=None), check_interval=180)
    instance = new_model_instance(7, 'left', 1, state='analyzing')
    instance.worker_id = None
    instance.created_at = datetime.now(timezone.utc) - timedelta(seconds=40)
    instance.updated_at = datetime.now(timezone.utc) - timedelta(seconds=30)

    assert not scheduler._should_schedule(instance)
    assert scheduler._should_schedule(instance, taking_over=True)


@pytest.mark.asyncio
async def test_the_takeover_scan_evaluates_what_its_predecessor_left_analyzing():
    """The evaluation re-reads the replica before placing it, and that check
    has to accept the same replica the takeover scan picked."""
    scheduler = Scheduler(SimpleNamespace(cache_dir=None), check_interval=180)
    instance = new_model_instance(7, 'left', 1, state='analyzing')
    instance.worker_id = None
    instance.created_at = datetime.now(timezone.utc) - timedelta(seconds=40)
    instance.updated_at = datetime.now(timezone.utc) - timedelta(seconds=30)

    @asynccontextmanager
    async def session():
        yield SimpleNamespace()

    with (
        patch("gpustack.scheduler.scheduler.async_session", session),
        patch.object(ModelInstance, "all", AsyncMock(return_value=[instance])),
        patch.object(ModelInstance, "one_by_id", AsyncMock(return_value=instance)),
        patch(
            "gpustack.scheduler.scheduler.Model.one_by_id", AsyncMock(return_value=None)
        ) as read_model,
    ):
        await scheduler._enqueue_pending_instances(taking_over=True)

    read_model.assert_awaited_once()


@pytest.mark.asyncio
async def test_the_startup_scan_is_a_takeover():
    scheduler = Scheduler(SimpleNamespace(cache_dir=None), check_interval=180)
    forever = asyncio.Event()

    async def fake_subscribe(*args, **kwargs):
        await forever.wait()
        if False:
            yield  # pragma: no cover

    with (
        patch(
            "gpustack.scheduler.scheduler.ModelInstance.subscribe",
            side_effect=fake_subscribe,
        ),
        patch.object(scheduler, "_schedule_cycle", AsyncMock()),
        patch.object(
            scheduler, "_enqueue_pending_instances", AsyncMock()
        ) as mock_enqueue,
        patch("gpustack.scheduler.scheduler.AsyncIOScheduler"),
    ):
        task = asyncio.create_task(scheduler.start())
        for _ in range(50):
            await asyncio.sleep(0)
            if mock_enqueue.await_count:
                break
        try:
            mock_enqueue.assert_awaited_once_with(taking_over=True)
        finally:
            await _stop_task(task)


async def _stop_task(task: asyncio.Task) -> None:
    if not task.done():
        task.cancel()
    try:
        await task
    except (asyncio.CancelledError, Exception):
        pass


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'state,bound,registration_needed',
    [
        ('ready', 7, False),
        ('ready', None, True),
        ('not_ready', 7, False),
        ('unreachable', 7, False),
    ],
)
async def test_managed_admission_message_distinguishes_offline_workers(
    state, bound, registration_needed, monkeypatch
):
    monkeypatch.setattr(
        'gpustack.extension.resolve_version_info', lambda: ('2.3.1', 'test')
    )
    from gpustack.policies.worker_filters.status_filter import StatusFilter

    worker = SimpleNamespace(
        state=state,
        system_principal_id=bound,
        worker_version='2.3.0',
    )
    candidates, messages = await StatusFilter(None, True).filter([worker])
    assert bool(candidates) == (state == 'ready' and bound is not None)
    assert (
        any('re-register' in message.lower() for message in messages)
        == registration_needed
    )


@pytest.mark.asyncio
async def test_scheduler_subscribes_to_creation_and_cpu_recovery_without_replay():
    cfg = SimpleNamespace(cache_dir=None)
    scheduler = Scheduler(cfg, check_interval=180)

    captured_kwargs = {}
    forever = asyncio.Event()

    async def fake_subscribe(*args, **kwargs):
        captured_kwargs.update(kwargs)
        await forever.wait()
        if False:
            yield  # pragma: no cover

    with (
        patch(
            "gpustack.scheduler.scheduler.ModelInstance.subscribe",
            side_effect=fake_subscribe,
        ),
        patch.object(scheduler, "_schedule_cycle", AsyncMock()),
        patch.object(
            scheduler, "_enqueue_pending_instances", AsyncMock()
        ) as mock_enqueue,
        patch("gpustack.scheduler.scheduler.AsyncIOScheduler"),
    ):
        task = asyncio.create_task(scheduler.start())
        # Give start() a chance to set up the subscription.
        for _ in range(50):
            await asyncio.sleep(0)
            if captured_kwargs:
                break
        try:
            assert captured_kwargs.get("source") == "scheduler"
            assert captured_kwargs.get("event_types") == {
                EventType.CREATED,
                EventType.UPDATED,
            }
            assert (
                captured_kwargs.get("event_filter")
                is scheduling._scheduler_instance_event
            )
            assert captured_kwargs.get("replay_existing") is False
            # Bootstrap scan must have run at least once before the live loop.
            assert mock_enqueue.await_count >= 1
        finally:
            forever.set()
            await _stop_task(task)


@pytest.mark.asyncio
async def test_restarted_scheduler_starts_its_cycle_and_periodic_job_once():
    scheduler = Scheduler(SimpleNamespace(cache_dir=None), check_interval=180)
    subscriptions = 0
    resubscribed = asyncio.Event()
    forever = asyncio.Event()

    async def fake_subscribe(*args, **kwargs):
        nonlocal subscriptions
        subscriptions += 1
        if subscriptions == 1:
            raise OSError("database unavailable")
        resubscribed.set()
        await forever.wait()
        yield  # pragma: no cover

    with (
        patch(
            "gpustack.scheduler.scheduler.ModelInstance.subscribe",
            side_effect=fake_subscribe,
        ),
        patch.object(scheduler, "_schedule_cycle", AsyncMock()) as schedule_cycle,
        patch.object(
            scheduler, "_enqueue_pending_instances", AsyncMock()
        ) as enqueue_pending,
        patch("gpustack.scheduler.scheduler.AsyncIOScheduler") as periodic,
    ):
        with pytest.raises(OSError):
            await scheduler.start()
        task = asyncio.create_task(scheduler.start())
        try:
            await asyncio.wait_for(resubscribed.wait(), timeout=2)
            schedule_cycle.assert_called_once()
            periodic.assert_called_once()
            assert enqueue_pending.await_count == 2
        finally:
            forever.set()
            await _stop_task(task)


@pytest.mark.asyncio
async def test_restarted_scheduler_retries_a_periodic_job_that_failed_to_start():
    scheduler = Scheduler(SimpleNamespace(cache_dir=None), check_interval=180)
    subscribed = asyncio.Event()
    forever = asyncio.Event()

    async def fake_subscribe(*args, **kwargs):
        subscribed.set()
        await forever.wait()
        yield  # pragma: no cover

    failing = MagicMock()
    failing.start.side_effect = RuntimeError("periodic job failed to start")
    working = MagicMock()

    with (
        patch(
            "gpustack.scheduler.scheduler.ModelInstance.subscribe",
            side_effect=fake_subscribe,
        ),
        patch.object(scheduler, "_schedule_cycle", AsyncMock()) as schedule_cycle,
        patch.object(scheduler, "_enqueue_pending_instances", AsyncMock()),
        patch(
            "gpustack.scheduler.scheduler.AsyncIOScheduler",
            side_effect=[failing, working],
        ),
    ):
        with pytest.raises(RuntimeError):
            await asyncio.wait_for(scheduler.start(), timeout=2)
        task = asyncio.create_task(scheduler.start())
        try:
            await asyncio.wait_for(subscribed.wait(), timeout=2)
            working.add_job.assert_called_once()
            working.start.assert_called_once()
            schedule_cycle.assert_called_once()
        finally:
            forever.set()
            await _stop_task(task)


@pytest.mark.asyncio
async def test_enqueue_event_instance_evaluates_only_the_passed_instance():
    cfg = SimpleNamespace(cache_dir=None)
    scheduler = Scheduler(cfg, check_interval=180)

    instance = SimpleNamespace(id=7)

    with (
        patch.object(scheduler, "_evaluate", AsyncMock()) as mock_evaluate,
        patch.object(scheduler, "_should_schedule", return_value=True) as mock_should,
    ):
        await scheduler._enqueue_event_instance(instance)
        mock_should.assert_called_once_with(instance)
        mock_evaluate.assert_awaited_once_with(instance)

    # When _should_schedule returns False, no evaluation happens.
    with (
        patch.object(scheduler, "_evaluate", AsyncMock()) as mock_evaluate,
        patch.object(scheduler, "_should_schedule", return_value=False),
    ):
        await scheduler._enqueue_event_instance(instance)
        mock_evaluate.assert_not_awaited()

    # None and id-less payloads are no-ops.
    with (
        patch.object(scheduler, "_evaluate", AsyncMock()) as mock_evaluate,
        patch.object(scheduler, "_should_schedule", return_value=True) as mock_should,
    ):
        await scheduler._enqueue_event_instance(None)
        await scheduler._enqueue_event_instance(SimpleNamespace(id=None))
        mock_should.assert_not_called()
        mock_evaluate.assert_not_awaited()


@pytest.mark.asyncio
async def test_scheduler_handles_live_created_event_with_single_instance_path():
    cfg = SimpleNamespace(cache_dir=None)
    scheduler = Scheduler(cfg, check_interval=180)

    instance_payload = SimpleNamespace(id=42)
    created_event = SimpleNamespace(
        type=EventType.CREATED, data=instance_payload, id=42
    )
    forever = asyncio.Event()

    async def fake_subscribe(*args, **kwargs):
        yield created_event
        await forever.wait()

    with (
        patch(
            "gpustack.scheduler.scheduler.ModelInstance.subscribe",
            side_effect=fake_subscribe,
        ),
        patch.object(scheduler, "_schedule_cycle", AsyncMock()),
        patch.object(
            scheduler, "_enqueue_pending_instances", AsyncMock()
        ) as mock_full_scan,
        patch.object(
            scheduler, "_enqueue_event_instance", AsyncMock()
        ) as mock_event_path,
    ):
        with patch("gpustack.scheduler.scheduler.AsyncIOScheduler"):
            task = asyncio.create_task(scheduler.start())
            for _ in range(100):
                await asyncio.sleep(0)
                if mock_event_path.await_count >= 1:
                    break
            try:
                # Bootstrap scan ran exactly once at startup.
                assert mock_full_scan.await_count == 1
                # Event path was invoked once with the instance from the event.
                assert mock_event_path.await_count == 1
                mock_event_path.assert_awaited_with(instance_payload)
            finally:
                forever.set()
                await _stop_task(task)


@pytest.mark.asyncio
async def test_recovery_event_survives_coordinator_enrichment(monkeypatch):
    scheduler = Scheduler(SimpleNamespace(cache_dir=None))
    row = new_model_instance(420, 'router', 1, state='pending')
    row.role = 'router'
    row.worker_id = None
    row.updated_at = datetime.now(timezone.utc)
    row.created_at = row.updated_at - timedelta(minutes=5)
    row.distributed_servers = DistributedServers(
        router_cpu_rejection=RouterCPURejection(worker_ids=[1], message='OutOfcpu')
    )
    bus = EventBus()
    subscriber = bus.subscribe(
        'modelinstance', event_filter=scheduling._scheduler_instance_event
    )
    topic = 'modelinstance'

    @asynccontextmanager
    async def session():
        yield SimpleNamespace()

    monkeypatch.setattr('gpustack.server.db.async_session', session)
    monkeypatch.setattr(
        ModelInstance,
        'one_by_id',
        AsyncMock(side_effect=lambda *args: row.model_copy(deep=True)),
    )
    received = Event(type=EventType.UPDATED, data={'id': row.id}, id=row.id)
    try:
        await bus._process_coordinator_event(received, topic)
        await asyncio.sleep(0)
        assert subscriber.queue.empty()
        assert not scheduler._should_schedule(row)

        row.distributed_servers.router_cpu_rejection.retry_pending = True
        await bus._process_coordinator_event(received, topic)
        event = await asyncio.wait_for(subscriber.receive(), timeout=1)
        assert event.data.id == row.id
        with patch.object(scheduler, '_evaluate', AsyncMock()) as evaluate:
            await scheduler._enqueue_event_instance(event.data)
            evaluate.assert_awaited_once_with(event.data)
    finally:
        bus.unsubscribe(topic, subscriber)


@pytest.mark.parametrize(
    'driver_error',
    [
        pytest.param(MySQLOperationalError(), id='no-errno'),
        pytest.param(MySQLOperationalError(1054, 'Unknown column'), id='other-errno'),
        pytest.param(ValueError(LOCK_WAIT_TIMEOUT), id='unrelated-error-type'),
    ],
)
def test_other_dbapi_errors_are_not_retryable(driver_error):
    error = OperationalError(None, None, driver_error)
    assert not scheduling._is_transient_evaluation_error(error)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'state, failed_read, failure',
    [
        pytest.param('scheduled', None, None, id='already-assigned'),
        pytest.param('pending', None, None, id='claim'),
        pytest.param('analyzing', None, None, id='release-existing-claim'),
        pytest.param(
            'analyzing',
            'workers',
            ValueError('stale error'),
            id='reassigned-during-evaluation',
        ),
        pytest.param(
            'pending', 'instance', TimeoutError('read timeout'), id='instance-timeout'
        ),
        pytest.param(
            'pending',
            'workers',
            TimeoutError('read timeout'),
            id='worker-list-timeout',
        ),
        pytest.param(
            'pending',
            'workers',
            SQLAlchemyTimeoutError('pool timeout'),
            id='pool-timeout',
        ),
        pytest.param(
            'pending',
            'workers',
            OperationalError(
                None, None, ConnectionError(), connection_invalidated=True
            ),
            id='disconnected',
        ),
        pytest.param(
            'pending',
            'instance',
            OperationalError(
                None,
                None,
                MySQLOperationalError(LOCK_WAIT_TIMEOUT, 'Lock wait timeout exceeded'),
            ),
            id='mysql-router-row-lock-timeout',
        ),
        pytest.param(
            'pending',
            'workers',
            OperationalError(
                None,
                None,
                MySQLOperationalError(LOCK_WAIT_TIMEOUT, 'Lock wait timeout exceeded'),
            ),
            id='mysql-evaluation-lock-timeout',
        ),
        pytest.param(
            'pending', 'workers', ValueError('permanent error'), id='permanent-error'
        ),
    ],
)
async def test_recovery_claim_rechecks_the_row_under_lock(
    monkeypatch, state, failed_read, failure
):
    scheduler = Scheduler(SimpleNamespace(cache_dir=None))
    event_row = new_model_instance(7, 'router', 1, state='pending')
    event_row.role = 'router'
    event_row.worker_id = None
    event_row.state_message = 'OutOfcpu'
    event_row.updated_at = datetime.now(timezone.utc)
    event_row.created_at = event_row.updated_at - timedelta(minutes=5)
    event_row.distributed_servers = DistributedServers(
        router_cpu_rejection=RouterCPURejection(
            worker_ids=[1], message='OutOfcpu', retry_pending=True
        )
    )
    row = event_row.model_copy(deep=True, update={'state': state})
    if state == 'scheduled':
        row.worker_id = 2
    if state == 'analyzing':
        row.updated_at -= timedelta(minutes=4)
        row.distributed_servers.router_cpu_rejection.retry_pending = False
    db = SimpleNamespace(commit=AsyncMock())

    @asynccontextmanager
    async def session():
        yield db

    monkeypatch.setattr(scheduling, 'async_session', session)
    refreshed = None
    if state == 'analyzing' and failure is not None:
        refreshed = row.model_copy(
            update={'worker_id': 2, 'state': 'running', 'restart_count': 2}
        )
    get = AsyncMock(return_value=row)
    if failed_read == 'instance':
        get.side_effect = [failure, row]
    elif refreshed is not None:
        get.side_effect = [row, refreshed]
    monkeypatch.setattr(ModelInstance, 'one_by_id', get)
    monkeypatch.setattr(
        scheduling.Model,
        'one_by_id',
        AsyncMock(
            return_value=scheduling.Model(
                id=1,
                name='router-model',
                cluster_id=1,
                source='local_path',
                local_path='/nonexistent/router-model',
                backend='vLLM',
                replicas=1,
            )
        ),
    )
    workers = AsyncMock(
        side_effect=[failure, []] if failed_read == 'workers' else None, return_value=[]
    )
    monkeypatch.setattr(scheduling.Worker, 'all_by_fields', workers)
    monkeypatch.setattr(ModelInstance, 'all', AsyncMock(return_value=[row]))
    monkeypatch.setattr(
        scheduling, 'prioritize_workers_with_model_files', AsyncMock(return_value=[])
    )
    monkeypatch.setattr(scheduling, 'is_gguf_model', lambda model: False)

    async def evaluate(*args, **kwargs):
        if state == 'analyzing':
            db.commit.assert_awaited_once()
        return False

    monkeypatch.setattr(scheduling, 'evaluate_pretrained_config', evaluate)
    monkeypatch.setattr(scheduling, '_record_pd_connector_variant', lambda *args: False)
    persist = AsyncMock()
    monkeypatch.setattr(scheduling.ModelInstanceService, 'update', persist)

    await scheduler._evaluate_instance(event_row)

    get.assert_any_await(db, row.id, for_update=True, refresh=True)
    if state == 'scheduled':
        persist.assert_not_awaited()
        workers.assert_not_awaited()
        return
    if refreshed is not None:
        db.commit.assert_awaited_once()
        assert get.await_count == 2
        assert refreshed.state == 'running'
        persist.assert_not_awaited()
        assert await scheduler._queue.empty()
        return
    if isinstance(failure, ValueError):
        assert row.state == 'error'
        assert row.state_message == 'OutOfcpu\npermanent error'
        assert not scheduler._should_schedule(row)
        return
    if state == 'analyzing':
        persist.assert_not_awaited()
        db.commit.assert_awaited_once()
        assert not await scheduler._queue.empty()
        return
    if failure:
        assert row.state_message == 'OutOfcpu'
        assert await scheduler._queue.empty()
        if failed_read == 'instance':
            persist.assert_not_awaited()
            workers.assert_not_awaited()
            assert row.state == 'pending'
            assert row.distributed_servers.router_cpu_rejection.retry_pending
        else:
            assert row.state == 'analyzing'
            assert not scheduler._should_schedule(row)
            row.updated_at -= timedelta(minutes=4)
        await scheduler._enqueue_pending_instances()
        assert workers.await_count == (1 if failed_read == 'instance' else 2)
    persist.assert_awaited_once_with(row)
    assert row.state == 'analyzing'
    assert not row.distributed_servers.router_cpu_rejection.retry_pending
    assert (await asyncio.wait_for(scheduler._queue.get(), timeout=1)).id == row.id


@pytest.mark.asyncio
@pytest.mark.parametrize('transition', ['identity_binding', 'not_ready_to_ready'])
async def test_periodic_retry_observes_current_worker_admission_without_generation_change(
    transition,
    monkeypatch,
):
    monkeypatch.setattr(
        'gpustack.extension.resolve_version_info', lambda: ('2.3.1', 'test')
    )
    from contextlib import asynccontextmanager
    from datetime import datetime, timedelta, timezone
    from gpustack.schemas.models import (
        Model,
        ModelInstance,
        ModelInstanceStateEnum,
        DistributedServers,
    )
    from gpustack.policies.worker_filters.status_filter import StatusFilter
    from tests.utils.model import new_model_instance

    scheduler = Scheduler(SimpleNamespace(cache_dir=None), check_interval=180)
    instance = new_model_instance(7, 'pending', 1, state=ModelInstanceStateEnum.PENDING)
    instance.worker_id = None
    instance.created_at = datetime.now(timezone.utc) - timedelta(minutes=10)
    instance.updated_at = datetime.now(timezone.utc) - timedelta(minutes=5)
    instance.distributed_servers = DistributedServers(workloads=[])
    initial_epoch = instance.restart_count
    worker = SimpleNamespace(
        id=1,
        state='ready',
        system_principal_id=101,
        worker_version='2.3.0',
    )
    if transition == 'not_ready_to_ready':
        worker.state = 'not_ready'
    else:
        worker.system_principal_id = None
    model = Model(id=1, name='m', source='huggingface', huggingface_repo_id='a/b')
    eligibility = []

    async def evaluate(row):
        kept, _ = await StatusFilter(model, True).filter([worker])
        eligibility.append([w.id for w in kept])

    @asynccontextmanager
    async def session():
        yield SimpleNamespace()

    with (
        patch('gpustack.scheduler.scheduler.async_session', session),
        patch.object(ModelInstance, 'all', AsyncMock(return_value=[instance])),
        patch.object(
            scheduler, '_evaluate', AsyncMock(side_effect=evaluate)
        ) as evaluate_mock,
    ):
        await scheduler._enqueue_pending_instances()
        worker.system_principal_id = 101
        worker.state = 'ready'
        await scheduler._enqueue_pending_instances()
    assert eligibility == [[], [1]]
    assert evaluate_mock.await_count == 2
    assert instance.restart_count == initial_epoch
    assert instance.state == ModelInstanceStateEnum.PENDING


@pytest.mark.asyncio
async def test_failed_router_placement_retires_workload_before_reassignment():
    instance = new_model_instance(7, 'router', 1, state='pending')
    instance.role = 'router'
    instance.restart_count = 3
    instance.worker_id = 2
    instance.worker_name = 'worker-2'
    instance.worker_ip = '10.0.0.2'
    instance.pid = 123
    instance.port = 40000
    instance.ports = [40000]
    instance.named_ports = {'router': {'base': 40000}}
    instance.router_peer_snapshot = {'peer': 'old'}
    instance.model_config_snapshot = {'model': 'old'}
    instance.gpu_type = 'NVIDIA'
    instance.gpu_indexes = [0]
    instance.gpu_addresses = ['0000:01:00.0']
    retired_name = instance.get_deployment_metadata(2).name

    worker = SimpleNamespace(
        id=2, status=SimpleNamespace(supports_router_cpu_recovery=True)
    )
    assert scheduling._retry_failed_placement(instance, [worker])

    assert instance.worker_id is None
    assert instance.worker_name is None
    assert instance.worker_ip is None
    assert instance.pid is None
    assert instance.port is None
    assert instance.ports is None
    assert instance.named_ports is None
    assert instance.router_peer_snapshot is None
    assert instance.model_config_snapshot is None
    assert instance.gpu_type is None
    assert instance.gpu_indexes is None
    assert instance.gpu_addresses is None
    assert instance.restart_count == 4

    candidate = SimpleNamespace(
        worker=SimpleNamespace(
            id=3, name='worker-3', ip='10.0.0.3', advertise_address=None, ifname=None
        ),
        computed_resource_claim=None,
        gpu_type=None,
        gpu_indexes=None,
        gpu_addresses=None,
        subordinate_workers=None,
    )
    assert await scheduling.apply_candidate_to_instance(
        None,
        new_model(1, 'test', huggingface_repo_id='org/repo'),
        instance,
        candidate,
        backend_families={},
        commit=False,
        admission={instance.id: instance},
    )
    assert instance.worker_id == 3
    assert instance.restart_count == 4
    assert instance.get_deployment_metadata(3).name != retired_name


@pytest.mark.parametrize(
    'status', [None, SimpleNamespace(supports_router_cpu_recovery=False)]
)
@pytest.mark.asyncio
async def test_failed_router_placement_keeps_legacy_worker_binding(config, status):
    instance = new_model_instance(7, 'router', 1, state='scheduled')
    instance.role = 'router'
    instance.worker_id = 2
    instance.restart_count = 3
    instance.computed_resource_claim = ComputedResourceClaim(cpu_millicores=2000)
    instance.created_at = datetime.now(timezone.utc) - timedelta(minutes=8)
    instance.updated_at = datetime.now(timezone.utc) - timedelta(minutes=4)
    before = instance.model_dump()
    runner = Scheduler(config)
    worker = SimpleNamespace(
        id=2,
        name='worker-2',
        cluster_id=None,
        state=scheduling.WorkerStateEnum.READY,
        labels={},
        status=status,
    )
    model = new_model(1, 'test', huggingface_repo_id='org/repo')
    update = AsyncMock()

    @asynccontextmanager
    async def session():
        yield SimpleNamespace(commit=AsyncMock())

    with (
        patch.multiple(
            scheduling,
            async_session=session,
            load_model_backend_families=AsyncMock(return_value={}),
            prioritize_workers_with_model_files=AsyncMock(return_value=[worker]),
            evaluate_pretrained_config=AsyncMock(return_value=False),
            resolve_scheduling_backend_families=AsyncMock(return_value={}),
            find_candidate=AsyncMock(return_value=(None, ['No fit'])),
            _lock_scheduling_instances=AsyncMock(return_value=[instance]),
            ModelInstanceService=lambda _: SimpleNamespace(update=update),
        ),
        patch.object(ModelInstance, 'all', AsyncMock(return_value=[instance])),
        patch.object(ModelInstance, 'one_by_id', AsyncMock(return_value=instance)),
        patch.object(
            scheduling.Worker, 'all_by_fields', AsyncMock(return_value=[worker])
        ),
        patch.object(scheduling.Worker, 'all_by_ids', AsyncMock(return_value=[worker])),
        patch.object(scheduling.Model, 'one_by_id', AsyncMock(return_value=model)),
    ):
        await runner._enqueue_pending_instances()
        await runner._schedule_one(await asyncio.wait_for(runner._queue.get(), 1))

    update.assert_not_awaited()
    assert instance.model_dump() == before
    assert runner._should_schedule(instance)
