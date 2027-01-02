import asyncio
from datetime import datetime, timezone
import http
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from kubernetes_asyncio import client
import pytest
import pytest_asyncio
from sqlalchemy import event
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import (
    ConflictException,
    ServiceUnavailableException,
)
from gpustack.config.config import Config, GatewayModeEnum
from gpustack.gpu_instances import principal_cleanup
from gpustack.gpu_instances.cluster_apis import ClusterOps
from gpustack.gpu_instances.principal_cleanup import (
    NAMESPACE_DELETE_CONCURRENCY,
    _format_k8s_error,
    _matching_status_cluster_ids,
    delete_principal_namespaces,
    user_gpu_service_blockers,
)
from gpustack.schemas.clusters import (
    CloudCredential,
    Cluster,
    ClusterProvider,
    ClusterStateEnum,
    GpuInstanceOptions,
    K8sOptions,
    WorkerPool,
)
from gpustack.schemas.gpu_instance_persistent_volume_types import (
    GPUInstancePersistentVolumeType,
    GPUInstancePersistentVolumeTypePhase,
    GPUInstancePersistentVolumeTypeSpec,
    GPUInstancePersistentVolumeTypeStatus,
)
from gpustack.schemas.gpu_instance_persistent_volumes import (
    GPUInstancePersistentVolume,
    GPUInstancePersistentVolumePhase,
    GPUInstancePersistentVolumeSpec,
    GPUInstancePersistentVolumeStatus,
)
from gpustack.schemas.gpu_instance_ssh_public_keys import (
    GPUInstanceSSHPublicKey,
    GPUInstanceSSHPublicKeySpec,
)
from gpustack.schemas.gpu_instance_templates import (
    GPUInstanceSpecTemplate,
    GPUInstanceTemplate,
)
from gpustack.schemas.gpu_instances import (
    GPUInstance,
    GPUInstancePhase,
    GPUInstanceSpec,
    GPUInstanceStatus,
)
from gpustack.schemas.principals import Principal, PrincipalType
from gpustack.schemas.workers import Worker, WorkerStateEnum

PLATFORM_ORG_ID = 1
USER_ID = 10
OTHER_USER_ID = 11
ORG_ID = 20


@pytest_asyncio.fixture
async def session():
    engine = create_async_engine("sqlite+aiosqlite://")

    @event.listens_for(engine.sync_engine, "connect")
    def _enable_sqlite_fks(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    tables = (
        Principal.__table__,
        CloudCredential.__table__,
        Cluster.__table__,
        WorkerPool.__table__,
        Worker.__table__,
        GPUInstancePersistentVolumeType.__table__,
        GPUInstancePersistentVolume.__table__,
        GPUInstance.__table__,
        GPUInstanceSSHPublicKey.__table__,
        GPUInstanceTemplate.__table__,
    )
    async with engine.begin() as conn:
        for table in tables:
            await conn.run_sync(table.create)

    async with AsyncSession(engine, expire_on_commit=False) as s:
        s.add(
            Principal(
                id=PLATFORM_ORG_ID,
                name="default",
                kind=PrincipalType.ORG,
                is_admin=False,
            )
        )
        s.add(
            Principal(
                id=USER_ID,
                name="alice",
                kind=PrincipalType.USER,
                is_admin=False,
            )
        )
        s.add(
            Principal(
                id=OTHER_USER_ID,
                name="bob",
                kind=PrincipalType.USER,
                is_admin=False,
            )
        )
        s.add(
            Principal(
                id=ORG_ID,
                name="acme",
                kind=PrincipalType.ORG,
                is_admin=False,
            )
        )
        await s.commit()
        yield s

    await engine.dispose()


async def _add_cluster(
    session: AsyncSession,
    *,
    name: str,
    provider: ClusterProvider = ClusterProvider.Kubernetes,
    state: ClusterStateEnum = ClusterStateEnum.READY,
    k8s_options: K8sOptions | None = None,
    deleted_at: datetime | None = None,
    registration_token: str = "cluster-token",
) -> Cluster:
    cluster = Cluster(
        name=name,
        provider=provider,
        state=state,
        owner_principal_id=PLATFORM_ORG_ID,
        k8s_options=k8s_options,
        deleted_at=deleted_at,
        registration_token=registration_token,
    )
    session.add(cluster)
    await session.commit()
    await session.refresh(cluster)
    return cluster


async def _add_worker(
    session: AsyncSession,
    *,
    cluster_id: int,
    name: str,
    state: WorkerStateEnum = WorkerStateEnum.READY,
    deleted_at: datetime | None = None,
) -> Worker:
    worker = Worker(
        name=name,
        hostname=name,
        ip="10.0.0.1",
        ifname="eth0",
        port=10150,
        worker_uuid=f"uuid-{name}",
        cluster_id=cluster_id,
        owner_principal_id=PLATFORM_ORG_ID,
        provider=ClusterProvider.Kubernetes,
        state=state,
        deleted_at=deleted_at,
    )
    session.add(worker)
    await session.commit()
    await session.refresh(worker)
    return worker


async def _add_pvt(
    session: AsyncSession,
    *,
    owner_principal_id: int,
    name: str = "pvt-1",
    status: GPUInstancePersistentVolumeTypeStatus | None = None,
    deleted_at: datetime | None = None,
) -> GPUInstancePersistentVolumeType:
    pvt = GPUInstancePersistentVolumeType(
        owner_principal_id=owner_principal_id,
        name=name,
        spec=GPUInstancePersistentVolumeTypeSpec(),
        status=status,
        deleted_at=deleted_at,
    )
    session.add(pvt)
    await session.commit()
    await session.refresh(pvt)
    return pvt


async def _add_pv(
    session: AsyncSession,
    *,
    owner_principal_id: int,
    pvt_id: int,
    name: str = "pv-1",
    status: GPUInstancePersistentVolumeStatus | None = None,
    deleted_at: datetime | None = None,
) -> GPUInstancePersistentVolume:
    pv = GPUInstancePersistentVolume(
        owner_principal_id=owner_principal_id,
        persistent_volume_type_id=pvt_id,
        name=name,
        spec=GPUInstancePersistentVolumeSpec(type_="pvt-1"),
        status=status,
        deleted_at=deleted_at,
    )
    session.add(pv)
    await session.commit()
    await session.refresh(pv)
    return pv


async def _add_gpu_instance(
    session: AsyncSession,
    *,
    owner_principal_id: int,
    cluster_id: int,
    name: str = "gi-1",
    status: GPUInstanceStatus | None = None,
    deleted_at: datetime | None = None,
) -> GPUInstance:
    gi = GPUInstance(
        owner_principal_id=owner_principal_id,
        cluster_id=cluster_id,
        name=name,
        spec=GPUInstanceSpec(type_="gpu-small", image="ubuntu:22.04"),
        status=status,
        deleted_at=deleted_at,
    )
    session.add(gi)
    await session.commit()
    await session.refresh(gi)
    return gi


class _FakeClusterOpsFactory:
    """Test double for ClusterOps that records calls per cluster_id."""

    def __init__(self, *, exists_handler=None, delete_handler=None):
        self.exists_handler = exists_handler or (lambda cid, ns: True)
        self.delete_handler = delete_handler or (lambda cid, ns: True)
        self.created = []
        self.probe_calls = []
        self.delete_calls = []

    def __call__(
        self,
        *,
        server_api_port: int,
        cluster_id: int,
        cluster_registration_token: str,
        cluster_owner_principal_identifier: str,
        system_namespace: str | None = None,
    ):
        self.created.append(
            {
                "server_api_port": server_api_port,
                "cluster_id": cluster_id,
                "cluster_registration_token": cluster_registration_token,
                "cluster_owner_principal_identifier": cluster_owner_principal_identifier,
                "system_namespace": system_namespace,
            }
        )
        factory = self

        class _Ops:
            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb):
                return None

            async def namespace_exists(self, name: str) -> bool:
                factory.probe_calls.append((cluster_id, name))
                res = factory.exists_handler(cluster_id, name)
                if asyncio.iscoroutine(res):
                    return await res
                return res

            async def delete_namespace(self, name: str) -> bool:
                factory.delete_calls.append((cluster_id, name))
                res = factory.delete_handler(cluster_id, name)
                if asyncio.iscoroutine(res):
                    return await res
                return res

        return _Ops()


# ---------------------------------------------------------------------------
# 1. ClusterOps.namespace_exists
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_cluster_ops_namespace_exists_returns_true(monkeypatch):
    ops = ClusterOps(
        server_api_port=30080,
        cluster_id=1,
        cluster_registration_token="tok",
        cluster_owner_principal_identifier="acme",
    )
    core = MagicMock()
    core.read_namespace = AsyncMock(return_value=SimpleNamespace(metadata=None))
    monkeypatch.setattr(client, "CoreV1Api", lambda _api: core)

    try:
        assert await ops.namespace_exists("gpustack-acme") is True
        core.read_namespace.assert_awaited_once_with(name="gpustack-acme")
    finally:
        await ops.close()


@pytest.mark.asyncio
async def test_cluster_ops_namespace_exists_returns_false_on_404(monkeypatch):
    ops = ClusterOps(
        server_api_port=30080,
        cluster_id=1,
        cluster_registration_token="tok",
        cluster_owner_principal_identifier="acme",
    )
    core = MagicMock()
    core.read_namespace = AsyncMock(
        side_effect=client.exceptions.ApiException(
            status=http.HTTPStatus.NOT_FOUND, reason="Not Found"
        )
    )
    monkeypatch.setattr(client, "CoreV1Api", lambda _api: core)

    try:
        assert await ops.namespace_exists("gpustack-acme") is False
    finally:
        await ops.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "exc",
    [
        pytest.param(
            client.exceptions.ApiException(
                status=http.HTTPStatus.INTERNAL_SERVER_ERROR,
                reason="Internal Server Error",
            ),
            id="http-500",
        ),
        pytest.param(
            client.exceptions.ApiException(
                status=http.HTTPStatus.SERVICE_UNAVAILABLE,
                reason="Service Unavailable",
            ),
            id="http-503",
        ),
        pytest.param(
            client.exceptions.ApiException(
                status=http.HTTPStatus.FORBIDDEN,
                reason="Forbidden",
            ),
            id="http-403",
        ),
        pytest.param(RuntimeError("connection reset"), id="network-error"),
    ],
)
async def test_cluster_ops_namespace_exists_reraises_non_404_errors(monkeypatch, exc):
    ops = ClusterOps(
        server_api_port=30080,
        cluster_id=1,
        cluster_registration_token="tok",
        cluster_owner_principal_identifier="acme",
    )
    core = MagicMock()
    core.read_namespace = AsyncMock(side_effect=exc)
    monkeypatch.setattr(client, "CoreV1Api", lambda _api: core)

    try:
        with pytest.raises(type(exc)):
            await ops.namespace_exists("gpustack-acme")
    finally:
        await ops.close()


# ---------------------------------------------------------------------------
# 2. user_gpu_service_blockers
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_user_gpu_service_blockers_empty_and_ignores_ssh_keys_and_templates(
    session,
):
    assert await user_gpu_service_blockers(session, USER_ID) == []

    session.add(
        GPUInstanceSSHPublicKey(
            owner_principal_id=USER_ID,
            name="key-1",
            spec=GPUInstanceSSHPublicKeySpec(data="ssh-ed25519 AAAA"),
        )
    )
    session.add(
        GPUInstanceTemplate(
            owner_principal_id=USER_ID,
            name="tpl-1",
            spec=GPUInstanceSpecTemplate(image="ubuntu:22.04"),
        )
    )
    await session.commit()

    assert await user_gpu_service_blockers(session, USER_ID) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", [None, "Deleting"])
@pytest.mark.parametrize(
    "resource_kind,expected_label",
    [
        ("gpu_instance", "gpu_instances"),
        ("pv", "gpu_instance_persistent_volumes"),
        ("pvt", "gpu_instance_persistent_volume_types"),
    ],
)
async def test_user_gpu_service_blockers_detects_active_and_deleting_rows(
    session, resource_kind, expected_label, phase
):
    if resource_kind == "gpu_instance":
        cluster = await _add_cluster(session, name="k8s-1")
        status = (
            GPUInstanceStatus(phase=GPUInstancePhase.DELETING)
            if phase == "Deleting"
            else None
        )
        await _add_gpu_instance(
            session,
            owner_principal_id=USER_ID,
            cluster_id=cluster.id,
            status=status,
        )
    elif resource_kind == "pv":
        # Own the PVT under OTHER_USER_ID so only the PV belongs to USER_ID.
        pvt = await _add_pvt(session, owner_principal_id=OTHER_USER_ID, name="shared")
        status = (
            GPUInstancePersistentVolumeStatus(
                phase=GPUInstancePersistentVolumePhase.DELETING
            )
            if phase == "Deleting"
            else None
        )
        await _add_pv(
            session,
            owner_principal_id=USER_ID,
            pvt_id=pvt.id,
            status=status,
        )
    elif resource_kind == "pvt":
        status = (
            GPUInstancePersistentVolumeTypeStatus(
                phase=GPUInstancePersistentVolumeTypePhase.DELETING
            )
            if phase == "Deleting"
            else None
        )
        await _add_pvt(session, owner_principal_id=USER_ID, status=status)

    assert await user_gpu_service_blockers(session, USER_ID) == [expected_label]


@pytest.mark.asyncio
async def test_user_gpu_service_blockers_ignores_soft_deleted_and_other_owners(session):
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    cluster = await _add_cluster(session, name="k8s-1")

    pvt_soft = await _add_pvt(
        session, owner_principal_id=USER_ID, name="pvt-soft", deleted_at=now
    )
    await _add_pv(
        session,
        owner_principal_id=USER_ID,
        pvt_id=pvt_soft.id,
        name="pv-soft",
        deleted_at=now,
    )
    await _add_gpu_instance(
        session,
        owner_principal_id=USER_ID,
        cluster_id=cluster.id,
        name="gi-soft",
        deleted_at=now,
    )

    # Active resources owned by a different user must not block USER_ID.
    other_pvt = await _add_pvt(
        session, owner_principal_id=OTHER_USER_ID, name="other-pvt"
    )
    await _add_pv(
        session,
        owner_principal_id=OTHER_USER_ID,
        pvt_id=other_pvt.id,
        name="other-pv",
    )
    await _add_gpu_instance(
        session,
        owner_principal_id=OTHER_USER_ID,
        cluster_id=cluster.id,
        name="other-gi",
    )

    assert await user_gpu_service_blockers(session, USER_ID) == []


@pytest.mark.asyncio
async def test_user_gpu_service_blockers_returns_all_three_when_present(session):
    cluster = await _add_cluster(session, name="k8s-1")
    pvt = await _add_pvt(session, owner_principal_id=USER_ID, name="pvt-all")
    await _add_pv(session, owner_principal_id=USER_ID, pvt_id=pvt.id, name="pv-all")
    await _add_gpu_instance(
        session, owner_principal_id=USER_ID, cluster_id=cluster.id, name="gi-all"
    )

    assert await user_gpu_service_blockers(session, USER_ID) == [
        "gpu_instances",
        "gpu_instance_persistent_volumes",
        "gpu_instance_persistent_volume_types",
    ]


# ---------------------------------------------------------------------------
# 3. Unreachable cluster matrix & cluster selection
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_delete_namespaces_skips_zero_worker_cluster_with_info_log(
    session, monkeypatch, caplog
):
    await _add_cluster(session, name="empty-k8s")
    user = await session.get(Principal, USER_ID)
    factory = _FakeClusterOpsFactory()
    monkeypatch.setattr(principal_cleanup, "ClusterOps", factory)

    with caplog.at_level(logging.INFO, logger=principal_cleanup.__name__):
        await delete_principal_namespaces(session, user, server_api_port=30080)

    assert factory.probe_calls == []
    assert factory.delete_calls == []
    assert any(
        record.levelno == logging.INFO and "empty-k8s" in record.message
        for record in caplog.records
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "worker_state,worker_deleted",
    [
        pytest.param(WorkerStateEnum.NOT_READY, False, id="not-ready-worker"),
        pytest.param(WorkerStateEnum.UNREACHABLE, False, id="unreachable-worker"),
        pytest.param(WorkerStateEnum.READY, True, id="soft-deleted-ready-worker"),
    ],
)
async def test_delete_namespaces_skips_offline_cluster_without_principal_rows(
    session, monkeypatch, caplog, worker_state, worker_deleted
):
    cluster = await _add_cluster(session, name="offline-k8s")
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    await _add_worker(
        session,
        cluster_id=cluster.id,
        name="w-offline",
        state=worker_state,
        deleted_at=now if worker_deleted else None,
    )
    # Soft-deleted rows or another principal's rows on the offline cluster do not block.
    await _add_gpu_instance(
        session,
        owner_principal_id=USER_ID,
        cluster_id=cluster.id,
        name="gi-soft",
        deleted_at=now,
    )
    await _add_gpu_instance(
        session,
        owner_principal_id=OTHER_USER_ID,
        cluster_id=cluster.id,
        name="gi-other",
    )

    user = await session.get(Principal, USER_ID)
    factory = _FakeClusterOpsFactory()
    monkeypatch.setattr(principal_cleanup, "ClusterOps", factory)

    with caplog.at_level(logging.WARNING, logger=principal_cleanup.__name__):
        await delete_principal_namespaces(session, user, server_api_port=30080)

    assert factory.probe_calls == []
    assert factory.delete_calls == []
    assert any(
        record.levelno == logging.WARNING and "offline-k8s" in record.message
        for record in caplog.records
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "blocker_kind",
    [
        "gpu_instance",
        "pv_finalizing",
        "pv_unreachable_since",
        "pvt_finalizing",
        "pvt_unreachable_since",
    ],
)
async def test_delete_namespaces_raises_503_when_offline_cluster_has_principal_rows(
    session, monkeypatch, blocker_kind
):
    cluster = await _add_cluster(session, name="offline-k8s")
    await _add_worker(
        session,
        cluster_id=cluster.id,
        name="w-down",
        state=WorkerStateEnum.NOT_READY,
    )
    now = datetime.now(timezone.utc).replace(tzinfo=None)

    if blocker_kind == "gpu_instance":
        await _add_gpu_instance(
            session, owner_principal_id=USER_ID, cluster_id=cluster.id
        )
    elif blocker_kind == "pv_finalizing":
        pvt = await _add_pvt(session, owner_principal_id=OTHER_USER_ID, name="t1")
        await _add_pv(
            session,
            owner_principal_id=USER_ID,
            pvt_id=pvt.id,
            status=GPUInstancePersistentVolumeStatus(
                phase="Deleting", finalizing=[cluster.id]
            ),
        )
    elif blocker_kind == "pv_unreachable_since":
        pvt = await _add_pvt(session, owner_principal_id=OTHER_USER_ID, name="t2")
        await _add_pv(
            session,
            owner_principal_id=USER_ID,
            pvt_id=pvt.id,
            status=GPUInstancePersistentVolumeStatus(
                phase="Deleting", unreachable_since={cluster.id: now}
            ),
        )
    elif blocker_kind == "pvt_finalizing":
        await _add_pvt(
            session,
            owner_principal_id=USER_ID,
            status=GPUInstancePersistentVolumeTypeStatus(
                phase="Deleting", finalizing=[cluster.id]
            ),
        )
    elif blocker_kind == "pvt_unreachable_since":
        await _add_pvt(
            session,
            owner_principal_id=USER_ID,
            status=GPUInstancePersistentVolumeTypeStatus(
                phase="Deleting", unreachable_since={cluster.id: now}
            ),
        )

    user = await session.get(Principal, USER_ID)
    factory = _FakeClusterOpsFactory()
    monkeypatch.setattr(principal_cleanup, "ClusterOps", factory)

    with pytest.raises(ServiceUnavailableException) as exc_info:
        await delete_principal_namespaces(session, user, server_api_port=30080)

    assert "offline-k8s" in exc_info.value.message
    assert factory.probe_calls == []
    assert factory.delete_calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "blocker_kind",
    [
        "gpu_instance",
        "pv_finalizing",
        "pv_unreachable_since",
        "pvt_finalizing",
        "pvt_unreachable_since",
    ],
)
async def test_delete_namespaces_raises_503_when_zero_worker_cluster_has_principal_rows(
    session, monkeypatch, caplog, blocker_kind
):
    cluster = await _add_cluster(session, name="byo-empty-k8s")
    now = datetime.now(timezone.utc).replace(tzinfo=None)

    if blocker_kind == "gpu_instance":
        await _add_gpu_instance(
            session, owner_principal_id=USER_ID, cluster_id=cluster.id
        )
    elif blocker_kind == "pv_finalizing":
        pvt = await _add_pvt(session, owner_principal_id=OTHER_USER_ID, name="t1")
        await _add_pv(
            session,
            owner_principal_id=USER_ID,
            pvt_id=pvt.id,
            status=GPUInstancePersistentVolumeStatus(
                phase="Deleting", finalizing=[cluster.id]
            ),
        )
    elif blocker_kind == "pv_unreachable_since":
        pvt = await _add_pvt(session, owner_principal_id=OTHER_USER_ID, name="t2")
        await _add_pv(
            session,
            owner_principal_id=USER_ID,
            pvt_id=pvt.id,
            status=GPUInstancePersistentVolumeStatus(
                phase="Deleting", unreachable_since={cluster.id: now}
            ),
        )
    elif blocker_kind == "pvt_finalizing":
        await _add_pvt(
            session,
            owner_principal_id=USER_ID,
            status=GPUInstancePersistentVolumeTypeStatus(
                phase="Deleting", finalizing=[cluster.id]
            ),
        )
    elif blocker_kind == "pvt_unreachable_since":
        await _add_pvt(
            session,
            owner_principal_id=USER_ID,
            status=GPUInstancePersistentVolumeTypeStatus(
                phase="Deleting", unreachable_since={cluster.id: now}
            ),
        )

    user = await session.get(Principal, USER_ID)
    factory = _FakeClusterOpsFactory()
    monkeypatch.setattr(principal_cleanup, "ClusterOps", factory)

    with caplog.at_level(logging.INFO, logger=principal_cleanup.__name__):
        with pytest.raises(ServiceUnavailableException) as exc_info:
            await delete_principal_namespaces(session, user, server_api_port=30080)

    assert "byo-empty-k8s" in exc_info.value.message
    assert factory.probe_calls == []
    assert factory.delete_calls == []
    assert not any("Skipping namespace" in record.message for record in caplog.records)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "invalid_principal",
    [
        pytest.param(
            Principal(id=21, kind=PrincipalType.GROUP, name="acme"),
            id="group-colliding-with-org-name",
        ),
        pytest.param(
            Principal(id=22, kind=PrincipalType.SYSTEM, name="system/cluster-1"),
            id="system-principal",
        ),
        pytest.param(
            Principal(id=None, kind=PrincipalType.USER, name="alice"),
            id="user-missing-id",
        ),
        pytest.param(
            Principal(id=ORG_ID, kind=PrincipalType.ORG, name=""),
            id="org-empty-name",
        ),
        pytest.param(
            Principal(id=ORG_ID, kind=PrincipalType.ORG, name="   "),
            id="org-whitespace-name",
        ),
    ],
)
async def test_delete_namespaces_rejects_invalid_principal_identity(
    session, monkeypatch, invalid_principal
):
    c1 = await _add_cluster(session, name="k8s-live")
    await _add_worker(session, cluster_id=c1.id, name="w-live")

    factory = _FakeClusterOpsFactory()
    monkeypatch.setattr(principal_cleanup, "ClusterOps", factory)

    with pytest.raises(ValueError):
        await delete_principal_namespaces(
            session, invalid_principal, server_api_port=30080
        )

    assert factory.created == []
    assert factory.probe_calls == []
    assert factory.delete_calls == []


def test_matching_status_cluster_ids_handles_int_and_str_keys():
    raw_status = {
        "finalizing": ["7", 9],
        "unreachableSince": {"12": "2026-10-22T03:00:00", "invalid": "x"},
    }
    assert _matching_status_cluster_ids(raw_status, {7, 12, 99}) == {7, 12}


@pytest.mark.asyncio
async def test_delete_namespaces_includes_model_service_k8s_and_ignores_soft_deleted_and_docker(
    session, monkeypatch
):
    now = datetime.now(timezone.utc).replace(tzinfo=None)

    # Model Service K8s cluster (k8s_options=None, non-READY cluster state) with READY worker.
    model_k8s = await _add_cluster(
        session,
        name="model-k8s",
        provider=ClusterProvider.Kubernetes,
        state=ClusterStateEnum.PENDING,
        k8s_options=None,
    )
    await _add_worker(session, cluster_id=model_k8s.id, name="w-model")

    # GPU Service K8s cluster with READY worker.
    gpu_k8s = await _add_cluster(
        session,
        name="gpu-k8s",
        provider=ClusterProvider.Kubernetes,
        k8s_options=K8sOptions(gpu_instance_options=GpuInstanceOptions()),
    )
    await _add_worker(session, cluster_id=gpu_k8s.id, name="w-gpu")

    # Soft-deleted K8s cluster with READY worker -> must be ignored.
    deleted_k8s = await _add_cluster(
        session,
        name="deleted-k8s",
        provider=ClusterProvider.Kubernetes,
        deleted_at=now,
    )
    await _add_worker(session, cluster_id=deleted_k8s.id, name="w-del")

    # Docker cluster with READY worker -> must be ignored.
    docker_cluster = await _add_cluster(
        session,
        name="docker-1",
        provider=ClusterProvider.Docker,
    )
    await _add_worker(session, cluster_id=docker_cluster.id, name="w-docker")

    org = await session.get(Principal, ORG_ID)
    factory = _FakeClusterOpsFactory()
    monkeypatch.setattr(principal_cleanup, "ClusterOps", factory)

    await delete_principal_namespaces(session, org, server_api_port=30080)

    assert set(factory.probe_calls) == {
        (model_k8s.id, "gpustack-acme"),
        (gpu_k8s.id, "gpustack-acme"),
    }
    assert set(factory.delete_calls) == {
        (model_k8s.id, "gpustack-acme"),
        (gpu_k8s.id, "gpustack-acme"),
    }


# ---------------------------------------------------------------------------
# 4. System namespace collision guards
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "org_name,cfg_kwargs,cluster_ns",
    [
        pytest.param("default", {}, None, id="platform-default"),
        pytest.param("system", {}, None, id="default-system-namespace"),
        pytest.param(
            "custom-sys",
            {"namespace": "gpustack-custom-sys"},
            None,
            id="cfg-namespace",
        ),
        pytest.param(
            "gw-sys",
            {
                "gateway_mode": GatewayModeEnum.embedded,
                "gateway_namespace": "gpustack-gw-sys",
            },
            None,
            id="cfg-get-namespace",
        ),
        pytest.param(
            "cluster-ops",
            {},
            "gpustack-cluster-ops",
            id="cluster-k8s-options-namespace",
        ),
    ],
)
async def test_delete_namespaces_refuses_protected_system_namespaces(
    session, monkeypatch, temp_dir, org_name, cfg_kwargs, cluster_ns
):
    cfg = Config(
        token="test",
        jwt_secret_key="test",
        data_dir=temp_dir,
        **cfg_kwargs,
    )
    monkeypatch.setattr(principal_cleanup, "get_global_config", lambda: cfg)

    c_other = await _add_cluster(session, name="other-k8s")
    await _add_worker(session, cluster_id=c_other.id, name="w-other")

    if cluster_ns is not None:
        c_guarded = await _add_cluster(
            session,
            name="guarded-k8s",
            k8s_options=K8sOptions(namespace=cluster_ns),
        )
        await _add_worker(session, cluster_id=c_guarded.id, name="w-guarded")

    principal = Principal(
        id=999,
        name=org_name,
        kind=PrincipalType.ORG,
        is_admin=False,
    )
    factory = _FakeClusterOpsFactory()
    monkeypatch.setattr(principal_cleanup, "ClusterOps", factory)

    with pytest.raises(ConflictException):
        await delete_principal_namespaces(session, principal, server_api_port=30080)

    assert factory.probe_calls == []
    assert factory.delete_calls == []


# ---------------------------------------------------------------------------
# 5. Two-phase probe-before-delete, error formatting, concurrency & timeout
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "probe_exc,expected_substr,forbidden_substrings",
    [
        pytest.param(
            asyncio.TimeoutError(),
            "request timed out",
            [],
            id="timeout-error",
        ),
        pytest.param(
            client.exceptions.ApiException(
                status=http.HTTPStatus.SERVICE_UNAVAILABLE,
                reason="Service Unavailable",
                http_resp=SimpleNamespace(
                    status=503,
                    reason="Service Unavailable",
                    data='{"secret":"proxy-body"}',
                    getheaders=lambda: {"Authorization": "Bearer secret-tok"},
                ),
            ),
            "HTTP 503 Service Unavailable",
            ["proxy-body", "secret-tok", "Authorization"],
            id="api-503-no-secret-leak",
        ),
    ],
)
async def test_two_phase_aborts_before_any_delete_when_probe_fails(
    session, monkeypatch, probe_exc, expected_substr, forbidden_substrings
):
    c1 = await _add_cluster(session, name="k8s-1")
    c2 = await _add_cluster(session, name="k8s-2")
    await _add_worker(session, cluster_id=c1.id, name="w-1")
    await _add_worker(session, cluster_id=c2.id, name="w-2")

    def _exists(cid, _ns):
        if cid == c2.id:
            raise probe_exc
        return True

    user = await session.get(Principal, USER_ID)
    factory = _FakeClusterOpsFactory(exists_handler=_exists)
    monkeypatch.setattr(principal_cleanup, "ClusterOps", factory)

    with pytest.raises(ServiceUnavailableException) as exc_info:
        await delete_principal_namespaces(session, user, server_api_port=30080)

    assert factory.delete_calls == []
    assert exc_info.value.message
    assert expected_substr in exc_info.value.message
    for forbidden in forbidden_substrings:
        assert forbidden not in exc_info.value.message


@pytest.mark.asyncio
async def test_two_phase_deletes_only_clusters_where_namespace_exists(
    session, monkeypatch
):
    c1 = await _add_cluster(session, name="k8s-1")
    c2 = await _add_cluster(session, name="k8s-2")
    await _add_worker(session, cluster_id=c1.id, name="w-1")
    await _add_worker(session, cluster_id=c2.id, name="w-2")

    user = await session.get(Principal, USER_ID)
    factory = _FakeClusterOpsFactory(exists_handler=lambda cid, _ns: cid == c2.id)
    monkeypatch.setattr(principal_cleanup, "ClusterOps", factory)

    await delete_principal_namespaces(session, user, server_api_port=30080)

    assert set(factory.probe_calls) == {
        (c1.id, f"gpustack-user-{USER_ID}"),
        (c2.id, f"gpustack-user-{USER_ID}"),
    }
    assert factory.delete_calls == [(c2.id, f"gpustack-user-{USER_ID}")]


@pytest.mark.asyncio
async def test_delete_phase_treats_404_as_idempotent_success(session, monkeypatch):
    c1 = await _add_cluster(session, name="k8s-1")
    await _add_worker(session, cluster_id=c1.id, name="w-1")

    def _delete(_cid, _ns):
        raise client.exceptions.ApiException(
            status=http.HTTPStatus.NOT_FOUND, reason="Not Found"
        )

    user = await session.get(Principal, USER_ID)
    factory = _FakeClusterOpsFactory(delete_handler=_delete)
    monkeypatch.setattr(principal_cleanup, "ClusterOps", factory)

    await delete_principal_namespaces(session, user, server_api_port=30080)
    assert factory.delete_calls == [(c1.id, f"gpustack-user-{USER_ID}")]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "delete_exc,expected_substr",
    [
        pytest.param(
            client.exceptions.ApiException(
                status=http.HTTPStatus.INTERNAL_SERVER_ERROR,
                reason="Internal Server Error",
            ),
            "HTTP 500 Internal Server Error",
            id="delete-500",
        ),
        pytest.param(asyncio.TimeoutError(), "request timed out", id="delete-timeout"),
    ],
)
async def test_delete_phase_raises_503_on_non_404_failure(
    session, monkeypatch, delete_exc, expected_substr
):
    c1 = await _add_cluster(session, name="k8s-1")
    await _add_worker(session, cluster_id=c1.id, name="w-1")

    def _delete(_cid, _ns):
        raise delete_exc

    user = await session.get(Principal, USER_ID)
    factory = _FakeClusterOpsFactory(delete_handler=_delete)
    monkeypatch.setattr(principal_cleanup, "ClusterOps", factory)

    with pytest.raises(ServiceUnavailableException) as exc_info:
        await delete_principal_namespaces(session, user, server_api_port=30080)

    assert expected_substr in exc_info.value.message


@pytest.mark.asyncio
async def test_delete_namespaces_enforces_timeout_and_bounded_concurrency(
    session, monkeypatch
):
    total_clusters = NAMESPACE_DELETE_CONCURRENCY + 4
    for i in range(total_clusters):
        c = await _add_cluster(session, name=f"k8s-{i}")
        await _add_worker(session, cluster_id=c.id, name=f"w-{i}")

    active = 0
    max_active = 0

    async def _slow_exists(_cid, _ns):
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        await asyncio.sleep(0.01)
        active -= 1
        return False

    user = await session.get(Principal, USER_ID)
    factory = _FakeClusterOpsFactory(exists_handler=_slow_exists)
    monkeypatch.setattr(principal_cleanup, "ClusterOps", factory)

    await delete_principal_namespaces(session, user, server_api_port=30080)
    assert max_active <= NAMESPACE_DELETE_CONCURRENCY
    assert len(factory.probe_calls) == total_clusters

    # Verify per-call timeout aborts with 503.
    monkeypatch.setattr(principal_cleanup, "NAMESPACE_DELETE_TIMEOUT", 0.02)

    async def _hang(_cid, _ns):
        await asyncio.sleep(5)
        return True

    factory_timeout = _FakeClusterOpsFactory(exists_handler=_hang)
    monkeypatch.setattr(principal_cleanup, "ClusterOps", factory_timeout)

    with pytest.raises(ServiceUnavailableException) as exc_info:
        await delete_principal_namespaces(session, user, server_api_port=30080)

    assert "request timed out" in exc_info.value.message


def test_format_k8s_error_variants():
    assert _format_k8s_error(asyncio.TimeoutError()) == "request timed out"
    assert _format_k8s_error(TimeoutError()) == "request timed out"
    api_err = client.exceptions.ApiException(status=502, reason="Bad Gateway")
    assert _format_k8s_error(api_err) == "HTTP 502 Bad Gateway"
    assert _format_k8s_error(RuntimeError()) == "RuntimeError"
    assert _format_k8s_error(RuntimeError("boom")) == "RuntimeError: boom"


# ---------------------------------------------------------------------------
# 6. Transaction release before ClusterOps calls
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_session_transaction_committed_before_cluster_ops_calls(
    session, monkeypatch
):
    c1 = await _add_cluster(session, name="k8s-1")
    await _add_worker(session, cluster_id=c1.id, name="w-1")

    # Begin an active read transaction before calling delete_principal_namespaces.
    await session.exec(select(Principal.id).where(Principal.id == USER_ID))
    assert session.in_transaction() is True

    events = []
    orig_commit = session.commit

    async def _tracked_commit():
        events.append("commit")
        await orig_commit()

    monkeypatch.setattr(session, "commit", _tracked_commit)

    def _exists(_cid, _ns):
        events.append(("namespace_exists", session.in_transaction()))
        return True

    def _delete(_cid, _ns):
        events.append(("delete_namespace", session.in_transaction()))
        return True

    user = await session.get(Principal, USER_ID)
    factory = _FakeClusterOpsFactory(exists_handler=_exists, delete_handler=_delete)
    monkeypatch.setattr(principal_cleanup, "ClusterOps", factory)

    await delete_principal_namespaces(session, user, server_api_port=30080)

    assert events == [
        "commit",
        ("namespace_exists", False),
        ("delete_namespace", False),
    ]


@pytest.mark.asyncio
async def test_delete_namespaces_uses_global_config_api_port_when_omitted(
    session, monkeypatch, temp_dir
):
    cfg = Config(
        token="test",
        jwt_secret_key="test",
        data_dir=temp_dir,
        api_port=31234,
    )
    monkeypatch.setattr(principal_cleanup, "get_global_config", lambda: cfg)

    c1 = await _add_cluster(session, name="k8s-1")
    await _add_worker(session, cluster_id=c1.id, name="w-1")

    user = await session.get(Principal, USER_ID)
    factory = _FakeClusterOpsFactory()
    monkeypatch.setattr(principal_cleanup, "ClusterOps", factory)

    await delete_principal_namespaces(session, user)

    assert factory.created
    assert all(call["server_api_port"] == 31234 for call in factory.created)
