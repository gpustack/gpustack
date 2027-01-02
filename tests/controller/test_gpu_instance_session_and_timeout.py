"""Regression tests for GPUInstance controller DB session scoping, concurrency bounds, and k8s client timeouts."""

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack import envs
from gpustack.gpu_instances import controllers as controllers_mod
from gpustack.gpu_instances.cluster_apis_util import get_k8s_client
from gpustack.gpu_instances.controllers import (
    GPUInstanceController,
    GPUInstancePersistentVolumeController,
)
from gpustack.schemas.clusters import Cluster, ClusterProvider
from gpustack.schemas.gpu_instance_persistent_volumes import (
    GPUInstancePersistentVolume,
    GPUInstancePersistentVolumeSpec,
    GPUInstancePersistentVolumeStatus,
)
from gpustack.schemas.gpu_instances import (
    GPUInstance,
    GPUInstancePhase,
    GPUInstanceSpec,
    GPUInstanceStatus,
)
from gpustack.schemas.principals import Principal, PrincipalType
from gpustack.schemas.workers import Worker, WorkerStateEnum
from gpustack.server.bus import Event, EventType
from gpustack.server.workqueue import WorkEvent, WorkEventType

NAMESPACE = "gpustack-user-1"
CLUSTER_ID = 2


@pytest_asyncio.fixture
async def engine():
    eng = create_async_engine("sqlite+aiosqlite://")
    async with eng.begin() as conn:
        for table in (
            Principal.__table__,
            Cluster.__table__,
            Worker.__table__,
            GPUInstancePersistentVolume.__table__,
            GPUInstance.__table__,
        ):
            await conn.run_sync(table.create)
    yield eng
    await eng.dispose()


@pytest.mark.asyncio
async def test_k8s_client_applies_default_timeout_only_to_non_watch_requests(
    monkeypatch,
):
    monkeypatch.setattr(envs, "GPU_INSTANCE_CLUSTER_REQUEST_TIMEOUT", 17)
    api = get_k8s_client(
        server_api_port=80,
        cluster_id=CLUSTER_ID,
        cluster_registration_token="tok",
    )
    try:
        mock_get = AsyncMock(return_value="ok")
        monkeypatch.setattr(api.rest_client, "GET", mock_get)

        await api.request(
            "GET",
            "http://localhost:80/apis/worker.gpustack.ai/v1/instancetypes",
            query_params=[("limit", "1")],
            _preload_content=True,
        )
        assert mock_get.await_args.kwargs["_request_timeout"] == 17

        mock_get.reset_mock()
        await api.request(
            "GET",
            "http://localhost:80/apis/worker.gpustack.ai/v1/instancetypes",
            query_params=[("watch", "True")],
            _preload_content=False,
        )
        assert mock_get.await_args.kwargs["_request_timeout"] is None

        mock_get.reset_mock()
        await api.request(
            "GET",
            "http://localhost:80/apis/worker.gpustack.ai/v1/instancetypes",
            _preload_content=True,
            _request_timeout=5,
        )
        assert mock_get.await_args.kwargs["_request_timeout"] == 5
    finally:
        await api.close()


@pytest.mark.asyncio
async def test_gpu_instance_reconcile_releases_db_session_before_cluster_ops_io(
    engine, monkeypatch
):
    async with AsyncSession(engine, expire_on_commit=False) as s:
        s.add(Principal(id=1, kind=PrincipalType.USER, name="alice"))
        s.add(
            Cluster(
                id=CLUSTER_ID,
                name="k8s-c2",
                owner_principal_id=1,
                provider=ClusterProvider.Kubernetes,
                registration_token="reg-tok",
            )
        )
        s.add(
            Worker(
                id=1,
                name="w-1",
                hostname="h-1",
                ip="10.0.0.1",
                ifname="eth0",
                port=80,
                worker_uuid="uuid-1",
                cluster_id=CLUSTER_ID,
                state=WorkerStateEnum.READY,
            )
        )
        s.add(
            GPUInstance(
                id=10,
                name="gi-10",
                owner_principal_id=1,
                cluster_id=CLUSTER_ID,
                spec=GPUInstanceSpec(type_="gpu-a100", image="busybox:latest"),
                status=None,
            )
        )
        await s.commit()

    active_sessions = 0
    sessions_during_ops = []

    @asynccontextmanager
    async def tracked_session():
        nonlocal active_sessions
        active_sessions += 1
        try:
            async with AsyncSession(engine, expire_on_commit=True) as session:
                yield session
        finally:
            active_sessions -= 1

    monkeypatch.setattr(controllers_mod, "async_session", tracked_session)

    class RecordingOps:
        org_namespace = NAMESPACE
        cluster_owner_principal_identifier = "user-1"

        async def __aenter__(self):
            sessions_during_ops.append(("enter", active_sessions))
            return self

        async def __aexit__(self, *args):
            sessions_during_ops.append(("exit", active_sessions))
            return False

        async def upsert_ssh_public_key(self, name, spec):
            sessions_during_ops.append(("upsert_ssh", active_sessions))

        async def create_instance(self, body):
            sessions_during_ops.append(("create_instance", active_sessions))

        async def read_instance(self, name):
            sessions_during_ops.append(("read_instance", active_sessions))
            return {
                "metadata": {"namespace": NAMESPACE},
                "status": {"phase": GPUInstancePhase.READY},
            }

    monkeypatch.setattr(controllers_mod, "ClusterOps", lambda **kwargs: RecordingOps())

    controller = GPUInstanceController(SimpleNamespace(get_api_port=lambda: 80))
    await controller._reconcile_instance(10, {})

    assert [name for name, _ in sessions_during_ops] == [
        "enter",
        "upsert_ssh",
        "create_instance",
        "read_instance",
        "exit",
    ]
    assert all(
        count == 0 for _, count in sessions_during_ops
    ), f"DB session stayed checked out during ClusterOps network calls: {sessions_during_ops}"

    async with AsyncSession(engine, expire_on_commit=False) as s:
        updated = await GPUInstance.one_by_id(s, 10)
        assert updated is not None
        assert updated.status is not None
        assert updated.status.phase == GPUInstancePhase.READY


@pytest.mark.asyncio
async def test_gpu_instance_controller_bounds_concurrent_reconciles(monkeypatch):
    monkeypatch.setattr(envs, "GPU_INSTANCE_RECONCILE_CONCURRENCY", 2)
    controller = GPUInstanceController(SimpleNamespace(get_api_port=lambda: 80))

    in_flight = 0
    peak = 0
    release = asyncio.Event()
    entered_twice = asyncio.Event()

    async def slow_reconcile(_event):
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        if in_flight >= 2:
            entered_twice.set()
        try:
            await release.wait()
        finally:
            in_flight -= 1

    monkeypatch.setattr(controller, "_reconcile", slow_reconcile)

    tasks = [
        asyncio.create_task(
            controller._process(
                WorkEvent(
                    keys=(idx,),
                    type=WorkEventType.MODIFIED,
                    object=Event(type=EventType.UPDATED, data=GPUInstance(id=idx)),
                )
            )
        )
        for idx in range(1, 7)
    ]
    await asyncio.wait_for(entered_twice.wait(), timeout=1.0)
    await asyncio.sleep(0.05)
    assert peak == 2
    assert in_flight == 2

    release.set()
    await asyncio.gather(*tasks)


@pytest.mark.asyncio
async def test_pv_finalizer_releases_db_session_before_cluster_ops_io(
    engine, monkeypatch
):
    async with AsyncSession(engine, expire_on_commit=False) as s:
        s.add(Principal(id=1, kind=PrincipalType.ORG, name="acme"))
        s.add(
            Cluster(
                id=10,
                name="k8s-c10",
                owner_principal_id=1,
                provider=ClusterProvider.Kubernetes,
                registration_token="tok-10",
            )
        )
        s.add(
            Worker(
                id=1,
                name="w-1",
                hostname="h-1",
                ip="10.0.0.1",
                ifname="eth0",
                port=80,
                status=GPUInstanceStatus().model_dump(),
                worker_uuid="uuid-1",
                cluster_id=10,
                state=WorkerStateEnum.READY,
            )
        )
        s.add(
            GPUInstancePersistentVolume(
                id=1,
                name="pv-1",
                owner_principal_id=1,
                persistent_volume_type_id=2,
                spec=GPUInstancePersistentVolumeSpec(type_="nfs"),
                status=GPUInstancePersistentVolumeStatus(phase="Deleting"),
            )
        )
        await s.commit()

    active_sessions = 0
    sessions_during_delete = []

    @asynccontextmanager
    async def tracked_session():
        nonlocal active_sessions
        active_sessions += 1
        try:
            async with AsyncSession(engine, expire_on_commit=True) as session:
                yield session
        finally:
            active_sessions -= 1

    monkeypatch.setattr(controllers_mod, "async_session", tracked_session)

    class RecordingPVOps:
        org_namespace = "gpustack-acme"

        async def __aenter__(self):
            sessions_during_delete.append(("enter", active_sessions))
            return self

        async def __aexit__(self, *args):
            sessions_during_delete.append(("exit", active_sessions))
            return False

        async def delete_persistent_volume(self, name):
            sessions_during_delete.append(("delete_pv", active_sessions))
            return False

    controller = GPUInstancePersistentVolumeController(
        SimpleNamespace(get_api_port=lambda: 80)
    )
    monkeypatch.setattr(
        controller, "_build_ops", lambda cluster, owner: RecordingPVOps()
    )

    await controller._finalize(1)

    assert [name for name, _ in sessions_during_delete] == [
        "enter",
        "delete_pv",
        "exit",
    ]
    assert all(
        count == 0 for _, count in sessions_during_delete
    ), f"DB session stayed checked out during PV finalizer network call: {sessions_during_delete}"

    async with AsyncSession(engine, expire_on_commit=False) as s:
        assert await GPUInstancePersistentVolume.one_by_id(s, 1) is None
