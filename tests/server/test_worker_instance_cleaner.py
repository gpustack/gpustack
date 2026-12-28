from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, patch

import pytest

from gpustack.schemas.models import (
    DistributedServerCoordinateModeEnum,
    DistributedServers,
    ModelInstanceSubordinateWorker,
    ModelInstanceStateEnum,
)
from gpustack.schemas.workers import WorkerStateEnum
from gpustack.server.worker_instance_cleaner import WorkerInstanceCleaner
from gpustack.utils import observation
from tests.fixtures.workers.fixtures import (
    linux_nvidia_1_4090_24gx1,
    linux_nvidia_2_4080_16gx2,
)
from tests.utils.mock import mock_async_session
from tests.utils.model import new_model_instance, new_model_instance_workload


@pytest.fixture(autouse=True)
def _no_observation_window(monkeypatch):
    """Age heartbeats from the record unless a test sets its own window."""
    monkeypatch.setattr(observation, "_observation_started_at", None)


def _observation_started(seconds_ago: int):
    return datetime.now(timezone.utc) - timedelta(seconds=seconds_ago)


def _offline_worker(worker, *, heartbeat_age_seconds: int = 600):
    worker.state = WorkerStateEnum.NOT_READY
    worker.maintenance = None
    worker.heartbeat_time = datetime.now(timezone.utc) - timedelta(
        seconds=heartbeat_age_seconds
    )
    return worker


@pytest.mark.asyncio
async def test_cleanup_offline_worker_instances_deletes_main_worker_instances():
    offline_worker = _offline_worker(linux_nvidia_1_4090_24gx1())
    other_worker = linux_nvidia_2_4080_16gx2()

    instance = new_model_instance(
        1,
        "main-worker-instance",
        1,
        worker_id=offline_worker.id,
        state=ModelInstanceStateEnum.RUNNING,
    )
    instance.worker_name = offline_worker.name

    batch_delete = AsyncMock(return_value=[instance.name])

    with (
        patch(
            "gpustack.server.worker_instance_cleaner.async_session",
            return_value=mock_async_session(),
        ),
        patch(
            "gpustack.server.worker_instance_cleaner.Worker.all_by_fields",
            AsyncMock(return_value=[offline_worker, other_worker]),
        ),
        patch(
            "gpustack.server.worker_instance_cleaner.ModelInstance.all",
            AsyncMock(return_value=[instance]),
        ),
        patch(
            "gpustack.server.worker_instance_cleaner.ModelInstanceService.batch_delete",
            batch_delete,
        ),
        patch(
            "gpustack.server.worker_instance_cleaner.envs.MODEL_INSTANCE_RESCHEDULE_GRACE_PERIOD",
            300,
        ),
    ):
        cleaner = WorkerInstanceCleaner()
        await cleaner._cleanup_offline_worker_instances()

    batch_delete.assert_awaited_once()
    deleted_instances = batch_delete.await_args.args[-1]
    assert [item.name for item in deleted_instances] == [instance.name]


@pytest.mark.asyncio
async def test_cleanup_offline_worker_instances_deletes_distributed_instances_with_offline_subordinate():
    main_worker = linux_nvidia_1_4090_24gx1()
    offline_subordinate = _offline_worker(linux_nvidia_2_4080_16gx2())

    instance = new_model_instance(
        1,
        "distributed-instance",
        1,
        worker_id=main_worker.id,
        state=ModelInstanceStateEnum.RUNNING,
    )
    instance.worker_name = main_worker.name
    instance.distributed_servers = DistributedServers(
        mode=DistributedServerCoordinateModeEnum.RUN_FIRST,
        subordinate_workers=[
            ModelInstanceSubordinateWorker(
                worker_id=offline_subordinate.id,
                worker_name=offline_subordinate.name,
                worker_ip=offline_subordinate.ip,
                state=ModelInstanceStateEnum.RUNNING,
            )
        ],
    )

    batch_delete = AsyncMock(return_value=[instance.name])

    with (
        patch(
            "gpustack.server.worker_instance_cleaner.async_session",
            return_value=mock_async_session(),
        ),
        patch(
            "gpustack.server.worker_instance_cleaner.Worker.all_by_fields",
            AsyncMock(return_value=[main_worker, offline_subordinate]),
        ),
        patch(
            "gpustack.server.worker_instance_cleaner.ModelInstance.all",
            AsyncMock(return_value=[instance]),
        ),
        patch(
            "gpustack.server.worker_instance_cleaner.ModelInstanceService.batch_delete",
            batch_delete,
        ),
        patch(
            "gpustack.server.worker_instance_cleaner.envs.MODEL_INSTANCE_RESCHEDULE_GRACE_PERIOD",
            300,
        ),
    ):
        cleaner = WorkerInstanceCleaner()
        await cleaner._cleanup_offline_worker_instances()

    batch_delete.assert_awaited_once()
    deleted_instances = batch_delete.await_args.args[-1]
    assert [item.name for item in deleted_instances] == [instance.name]


@pytest.mark.asyncio
@pytest.mark.parametrize("headless", [False, True])
@pytest.mark.parametrize(
    "manifest", [[], [new_model_instance_workload(state="unknown")], "guarded"]
)
async def test_offline_grace_does_not_delete_or_reschedule_managed_instances(
    headless, manifest, caplog
):
    main = linux_nvidia_1_4090_24gx1()
    subordinate = linux_nvidia_2_4080_16gx2()
    offline = _offline_worker(subordinate if headless else main)
    instance = new_model_instance(
        1,
        "managed",
        1,
        worker_id=main.id,
        state=ModelInstanceStateEnum.RUNNING,
        gpu_indexes=[0],
    )
    instance.worker_name = main.name
    instance.distributed_servers = DistributedServers(
        workloads=None if manifest == "guarded" else manifest,
        subordinate_workers=[
            ModelInstanceSubordinateWorker(
                worker_id=subordinate.id, worker_name=subordinate.name, gpu_indexes=[0]
            )
        ],
    )
    if manifest == "guarded":
        from uuid import uuid4
        from gpustack.schemas.models import ModelInstanceLegacyStop

        instance.distributed_servers.legacy_stop = ModelInstanceLegacyStop(
            token=uuid4(),
            restart_count=0,
            worker_ids=[main.id, subordinate.id],
            worker_principal_ids={main.id: 10, subordinate.id: 20},
        )
    with (
        patch(
            "gpustack.server.worker_instance_cleaner.async_session",
            return_value=mock_async_session(),
        ),
        patch(
            "gpustack.server.worker_instance_cleaner.Worker.all_by_fields",
            AsyncMock(return_value=[main, subordinate]),
        ),
        patch(
            "gpustack.server.worker_instance_cleaner.ModelInstance.all",
            AsyncMock(return_value=[instance]),
        ),
        patch(
            "gpustack.server.worker_instance_cleaner.ModelInstanceService.batch_delete",
            AsyncMock(),
        ) as delete,
    ):
        await WorkerInstanceCleaner()._cleanup_offline_worker_instances()
    delete.assert_not_awaited()
    assert instance.worker_id == main.id
    assert instance.draining_since is None
    assert "rescheduled" not in caplog.text
    assert offline.state == WorkerStateEnum.NOT_READY


@pytest.mark.asyncio
async def test_cleanup_keeps_instances_while_the_server_has_just_started(monkeypatch):
    """Server downtime must not be spent from the worker's grace period."""
    monkeypatch.setattr(
        observation, "_observation_started_at", _observation_started(30)
    )
    offline_worker = _offline_worker(
        linux_nvidia_1_4090_24gx1(), heartbeat_age_seconds=600
    )

    instance = new_model_instance(
        1,
        "instance-on-worker-down-before-the-restart",
        1,
        worker_id=offline_worker.id,
        state=ModelInstanceStateEnum.RUNNING,
    )
    instance.worker_name = offline_worker.name

    batch_delete = AsyncMock()

    with (
        patch(
            "gpustack.server.worker_instance_cleaner.async_session",
            return_value=mock_async_session(),
        ),
        patch(
            "gpustack.server.worker_instance_cleaner.Worker.all_by_fields",
            AsyncMock(return_value=[offline_worker]),
        ),
        patch(
            "gpustack.server.worker_instance_cleaner.ModelInstance.all",
            AsyncMock(return_value=[instance]),
        ),
        patch(
            "gpustack.server.worker_instance_cleaner.ModelInstanceService.batch_delete",
            batch_delete,
        ),
        patch(
            "gpustack.server.worker_instance_cleaner.envs.MODEL_INSTANCE_RESCHEDULE_GRACE_PERIOD",
            300,
        ),
    ):
        await WorkerInstanceCleaner()._cleanup_offline_worker_instances()

    batch_delete.assert_not_awaited()


@pytest.mark.asyncio
async def test_cleanup_still_reschedules_once_the_observation_window_expires(
    monkeypatch,
):
    monkeypatch.setattr(
        observation, "_observation_started_at", _observation_started(600)
    )
    offline_worker = _offline_worker(
        linux_nvidia_1_4090_24gx1(), heartbeat_age_seconds=600
    )

    instance = new_model_instance(
        1,
        "instance-on-a-worker-that-stayed-offline",
        1,
        worker_id=offline_worker.id,
        state=ModelInstanceStateEnum.RUNNING,
    )
    instance.worker_name = offline_worker.name

    batch_delete = AsyncMock(return_value=[instance.name])

    with (
        patch(
            "gpustack.server.worker_instance_cleaner.async_session",
            return_value=mock_async_session(),
        ),
        patch(
            "gpustack.server.worker_instance_cleaner.Worker.all_by_fields",
            AsyncMock(return_value=[offline_worker]),
        ),
        patch(
            "gpustack.server.worker_instance_cleaner.ModelInstance.all",
            AsyncMock(return_value=[instance]),
        ),
        patch(
            "gpustack.server.worker_instance_cleaner.ModelInstanceService.batch_delete",
            batch_delete,
        ),
        patch(
            "gpustack.server.worker_instance_cleaner.envs.MODEL_INSTANCE_RESCHEDULE_GRACE_PERIOD",
            300,
        ),
    ):
        await WorkerInstanceCleaner()._cleanup_offline_worker_instances()

    batch_delete.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "observed_for,should_delete",
    [
        (299, False),
        (301, True),
    ],
)
async def test_cleanup_follows_the_same_reschedule_grace_after_a_restart(
    monkeypatch, observed_for, should_delete
):
    """The reschedule countdown is the steady-state 300s, also after a restart.

    A stale heartbeat predates the observation window, so the window is the
    only clock that counts. The cleaner must act on
    MODEL_INSTANCE_RESCHEDULE_GRACE_PERIOD alone: adding the heartbeat grace
    on top would delay a genuinely dead worker by 150s and disagree with the
    300s the UI reports.
    """
    monkeypatch.setattr(
        observation, "_observation_started_at", _observation_started(observed_for)
    )
    offline_worker = _offline_worker(
        linux_nvidia_1_4090_24gx1(), heartbeat_age_seconds=600
    )

    instance = new_model_instance(
        1,
        "instance-during-the-heartbeat-grace",
        1,
        worker_id=offline_worker.id,
        state=ModelInstanceStateEnum.RUNNING,
    )
    instance.worker_name = offline_worker.name

    batch_delete = AsyncMock()

    with (
        patch(
            "gpustack.server.worker_instance_cleaner.async_session",
            return_value=mock_async_session(),
        ),
        patch(
            "gpustack.server.worker_instance_cleaner.Worker.all_by_fields",
            AsyncMock(return_value=[offline_worker]),
        ),
        patch(
            "gpustack.server.worker_instance_cleaner.ModelInstance.all",
            AsyncMock(return_value=[instance]),
        ),
        patch(
            "gpustack.server.worker_instance_cleaner.ModelInstanceService.batch_delete",
            batch_delete,
        ),
        patch(
            "gpustack.server.worker_instance_cleaner.envs.WORKER_HEARTBEAT_GRACE_PERIOD",
            150,
        ),
        patch(
            "gpustack.server.worker_instance_cleaner.envs.MODEL_INSTANCE_RESCHEDULE_GRACE_PERIOD",
            300,
        ),
    ):
        await WorkerInstanceCleaner()._cleanup_offline_worker_instances()

    if should_delete:
        batch_delete.assert_awaited_once()
    else:
        batch_delete.assert_not_awaited()


@pytest.mark.asyncio
async def test_cleanup_queries_only_not_ready_workers_and_defers_status(monkeypatch):
    from contextlib import asynccontextmanager
    from sqlalchemy import event
    from sqlalchemy.ext.asyncio import create_async_engine
    from sqlalchemy.orm import sessionmaker
    from sqlmodel import SQLModel
    from sqlmodel.ext.asyncio.session import AsyncSession
    from gpustack.schemas.workers import Worker, WorkerStatus

    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all, tables=[Worker.__table__])
    session_factory = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async with session_factory() as session:
        session.add_all(
            [
                Worker(
                    id=1,
                    name="ready-worker",
                    hostname="ready-worker",
                    ip="10.0.0.1",
                    ifname="eth0",
                    port=10150,
                    worker_uuid="w-ready",
                    cluster_id=1,
                    status=WorkerStatus(),
                    state=WorkerStateEnum.READY,
                ),
                Worker(
                    id=2,
                    name="offline-worker",
                    hostname="offline-worker",
                    ip="10.0.0.2",
                    ifname="eth0",
                    port=10150,
                    worker_uuid="w-offline",
                    cluster_id=1,
                    status=WorkerStatus(),
                    state=WorkerStateEnum.NOT_READY,
                    heartbeat_time=datetime.now(timezone.utc) - timedelta(seconds=60),
                ),
            ]
        )
        await session.commit()

    worker_sqls = []

    def _capture(_conn, _cursor, statement, _params, _ctx, _execmany):
        if "FROM workers" in statement:
            worker_sqls.append(statement)

    event.listen(engine.sync_engine, "before_cursor_execute", _capture)

    @asynccontextmanager
    async def _session():
        async with session_factory() as s:
            yield s

    monkeypatch.setattr(
        "gpustack.server.worker_instance_cleaner.async_session", _session
    )
    await WorkerInstanceCleaner()._cleanup_offline_worker_instances()
    await engine.dispose()

    assert len(worker_sqls) == 1
    assert "workers.state =" in worker_sqls[0]
    assert "workers.status" not in worker_sqls[0]
