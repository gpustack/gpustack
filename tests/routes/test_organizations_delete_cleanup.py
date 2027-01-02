from datetime import datetime, timezone
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from sqlalchemy import event
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import (
    ConflictException,
    NotFoundException,
    ServiceUnavailableException,
)
from gpustack.config.config import Config
from gpustack.gpu_instances import principal_cleanup
from gpustack.routes import organizations
from gpustack.schemas.api_keys import ApiKey, PermissionScope
from gpustack.schemas.benchmark import Benchmark
from gpustack.schemas.clusters import (
    CloudCredential,
    Cluster,
    ClusterProvider,
    ClusterStateEnum,
    K8sOptions,
    WorkerPool,
)
from gpustack.schemas.deleted_api_keys import DeletedApiKey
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
from gpustack.schemas.inference_backend import InferenceBackend
from gpustack.schemas.model_routes import ModelRoute
from gpustack.schemas.models import Model, ModelInstance
from gpustack.schemas.principals import (
    Principal,
    PrincipalMembership,
    PrincipalType,
)
from gpustack.schemas.workers import Worker, WorkerStateEnum

PLATFORM_ORG_ID = 1
USER_ID = 2
ORG_ID = 10
OTHER_ORG_ID = 20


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
        PrincipalMembership.__table__,
        ApiKey.__table__,
        DeletedApiKey.__table__,
        CloudCredential.__table__,
        Cluster.__table__,
        WorkerPool.__table__,
        Worker.__table__,
        Model.__table__,
        ModelInstance.__table__,
        ModelRoute.__table__,
        Benchmark.__table__,
        InferenceBackend.__table__,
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
                id=ORG_ID,
                name="acme",
                kind=PrincipalType.ORG,
                is_admin=False,
            )
        )
        s.add(
            Principal(
                id=OTHER_ORG_ID,
                name="beta",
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
    name: str = "k8s-1",
    k8s_options: K8sOptions | None = None,
) -> Cluster:
    cluster = Cluster(
        name=name,
        provider=ClusterProvider.Kubernetes,
        state=ClusterStateEnum.READY,
        owner_principal_id=PLATFORM_ORG_ID,
        k8s_options=k8s_options,
        registration_token="cluster-token",
    )
    session.add(cluster)
    await session.commit()
    await session.refresh(cluster)
    return cluster


async def _add_worker(
    session: AsyncSession,
    *,
    cluster_id: int,
    name: str = "worker-1",
    state: WorkerStateEnum = WorkerStateEnum.READY,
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
    )
    session.add(worker)
    await session.commit()
    await session.refresh(worker)
    return worker


async def _add_gpu_service_resource(
    session: AsyncSession,
    *,
    resource_kind: str,
    owner_principal_id: int,
    deleting: bool = False,
    deleted_at: datetime | None = None,
    suffix: str = "1",
) -> None:
    if resource_kind == "gpu_instance":
        cluster = await _add_cluster(session, name=f"k8s-{owner_principal_id}-{suffix}")
        status = (
            GPUInstanceStatus(phase=GPUInstancePhase.DELETING) if deleting else None
        )
        session.add(
            GPUInstance(
                owner_principal_id=owner_principal_id,
                cluster_id=cluster.id,
                name=f"gi-{suffix}",
                spec=GPUInstanceSpec(type_="gpu-small", image="ubuntu:22.04"),
                status=status,
                deleted_at=deleted_at,
            )
        )
    elif resource_kind == "pv":
        # Own the PVT under PLATFORM_ORG_ID so only the PV belongs to owner_principal_id.
        pvt = GPUInstancePersistentVolumeType(
            owner_principal_id=PLATFORM_ORG_ID,
            name=f"shared-pvt-{owner_principal_id}-{suffix}",
            spec=GPUInstancePersistentVolumeTypeSpec(),
        )
        session.add(pvt)
        await session.commit()
        await session.refresh(pvt)
        status = (
            GPUInstancePersistentVolumeStatus(
                phase=GPUInstancePersistentVolumePhase.DELETING
            )
            if deleting
            else None
        )
        session.add(
            GPUInstancePersistentVolume(
                owner_principal_id=owner_principal_id,
                persistent_volume_type_id=pvt.id,
                name=f"pv-{suffix}",
                spec=GPUInstancePersistentVolumeSpec(type_=pvt.name),
                status=status,
                deleted_at=deleted_at,
            )
        )
    elif resource_kind == "pvt":
        status = (
            GPUInstancePersistentVolumeTypeStatus(
                phase=GPUInstancePersistentVolumeTypePhase.DELETING
            )
            if deleting
            else None
        )
        session.add(
            GPUInstancePersistentVolumeType(
                owner_principal_id=owner_principal_id,
                name=f"pvt-{suffix}",
                spec=GPUInstancePersistentVolumeTypeSpec(),
                status=status,
                deleted_at=deleted_at,
            )
        )
    elif resource_kind == "ssh_key":
        session.add(
            GPUInstanceSSHPublicKey(
                owner_principal_id=owner_principal_id,
                name=f"ssh-{suffix}",
                spec=GPUInstanceSSHPublicKeySpec(data="ssh-ed25519 AAAA"),
                deleted_at=deleted_at,
            )
        )
    elif resource_kind == "template":
        session.add(
            GPUInstanceTemplate(
                owner_principal_id=owner_principal_id,
                name=f"tpl-{suffix}",
                spec=GPUInstanceSpecTemplate(image="ubuntu:22.04"),
                deleted_at=deleted_at,
            )
        )
    else:
        raise ValueError(f"Unknown resource_kind: {resource_kind}")

    await session.commit()


async def _add_api_key(
    session: AsyncSession,
    *,
    owner_principal_id: int = ORG_ID,
    access_key: str = "ak-org",
    deleted_at: datetime | None = None,
) -> ApiKey:
    key = ApiKey(
        name=f"key-{access_key}",
        user_id=USER_ID,
        owner_principal_id=owner_principal_id,
        access_key=access_key,
        hashed_secret_key=f"hash-{access_key}",
        is_custom=True,
        scope=[PermissionScope.ALL],
        deleted_at=deleted_at,
    )
    session.add(key)
    await session.commit()
    await session.refresh(key)
    return key


async def _tombstones(session: AsyncSession) -> list[DeletedApiKey]:
    return list((await session.exec(select(DeletedApiKey))).all())


class _FakeClusterOpsFactory:
    """Minimal ClusterOps test double recording namespace probe and delete calls."""

    def __init__(self, *, exists: bool = True, probe_exc: Exception | None = None):
        self.exists = exists
        self.probe_exc = probe_exc
        self.probe_calls: list[tuple[int, str]] = []
        self.delete_calls: list[tuple[int, str]] = []

    def __call__(
        self,
        *,
        server_api_port: int,
        cluster_id: int,
        cluster_registration_token: str,
        cluster_owner_principal_identifier: str,
        system_namespace: str | None = None,
    ):
        factory = self

        class _Ops:
            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb):
                return None

            async def namespace_exists(self, name: str) -> bool:
                factory.probe_calls.append((cluster_id, name))
                if factory.probe_exc is not None:
                    raise factory.probe_exc
                return factory.exists

            async def delete_namespace(self, name: str) -> bool:
                factory.delete_calls.append((cluster_id, name))
                return True

        return _Ops()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "resource_kind,expected_label,deleting",
    [
        pytest.param("gpu_instance", "gpu_instances", False, id="gpu-instance-active"),
        pytest.param("gpu_instance", "gpu_instances", True, id="gpu-instance-deleting"),
        pytest.param("pv", "gpu_instance_persistent_volumes", False, id="pv-active"),
        pytest.param("pv", "gpu_instance_persistent_volumes", True, id="pv-deleting"),
        pytest.param(
            "pvt", "gpu_instance_persistent_volume_types", False, id="pvt-active"
        ),
        pytest.param(
            "pvt", "gpu_instance_persistent_volume_types", True, id="pvt-deleting"
        ),
        pytest.param(
            "ssh_key", "gpu_instance_ssh_public_keys", False, id="ssh-key-active"
        ),
        pytest.param("template", "gpu_instance_templates", False, id="template-active"),
    ],
)
async def test_has_resources_detects_all_gpu_service_tables(
    session, resource_kind, expected_label, deleting
):
    await _add_gpu_service_resource(
        session,
        resource_kind=resource_kind,
        owner_principal_id=ORG_ID,
        deleting=deleting,
    )

    blockers = await organizations._has_resources(session, ORG_ID)
    assert expected_label in blockers


@pytest.mark.asyncio
async def test_has_resources_ignores_soft_deleted_and_other_org_gpu_service_rows(
    session,
):
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    for idx, kind in enumerate(
        ("gpu_instance", "pv", "pvt", "ssh_key", "template"), start=1
    ):
        await _add_gpu_service_resource(
            session,
            resource_kind=kind,
            owner_principal_id=ORG_ID,
            deleted_at=now,
            suffix=f"soft-{idx}",
        )
        await _add_gpu_service_resource(
            session,
            resource_kind=kind,
            owner_principal_id=OTHER_ORG_ID,
            suffix=f"other-{idx}",
        )

    assert await organizations._has_resources(session, ORG_ID) == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "resource_kind,expected_label,deleting",
    [
        ("gpu_instance", "gpu_instances", False),
        ("gpu_instance", "gpu_instances", True),
        ("pv", "gpu_instance_persistent_volumes", False),
        ("pv", "gpu_instance_persistent_volumes", True),
        ("pvt", "gpu_instance_persistent_volume_types", False),
        ("pvt", "gpu_instance_persistent_volume_types", True),
        ("ssh_key", "gpu_instance_ssh_public_keys", False),
        ("template", "gpu_instance_templates", False),
    ],
)
async def test_delete_organization_blocks_409_on_gpu_service_tables(
    session, monkeypatch, resource_kind, expected_label, deleting
):
    await _add_gpu_service_resource(
        session,
        resource_kind=resource_kind,
        owner_principal_id=ORG_ID,
        deleting=deleting,
    )
    cleanup_mock = AsyncMock()
    monkeypatch.setattr(organizations, "delete_principal_namespaces", cleanup_mock)

    with pytest.raises(ConflictException) as exc_info:
        await organizations.delete_organization(session, ORG_ID)

    assert expected_label in exc_info.value.message
    cleanup_mock.assert_not_awaited()
    assert await Principal.one_by_id(session, ORG_ID) is not None
    assert await _tombstones(session) == []


@pytest.mark.asyncio
async def test_delete_organization_cleans_namespace_records_tombstones_and_deletes(
    session, monkeypatch, temp_dir
):
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    # Soft-deleted key is allowed past _has_resources and still needs tombstoning
    # when the Org row is deleted.
    soft_key = await _add_api_key(
        session,
        owner_principal_id=ORG_ID,
        access_key="ak-soft-org",
        deleted_at=now,
    )
    cfg = Config(
        token="test",
        jwt_secret_key="test",
        data_dir=temp_dir,
        api_port=31234,
    )
    monkeypatch.setattr(principal_cleanup, "get_global_config", lambda: cfg)

    cluster = await _add_cluster(session, name="k8s-ready")
    await _add_worker(session, cluster_id=cluster.id, name="w-ready")
    factory = _FakeClusterOpsFactory(exists=True)
    monkeypatch.setattr(principal_cleanup, "ClusterOps", factory)

    await organizations.delete_organization(session, ORG_ID)

    assert factory.probe_calls == [(cluster.id, "gpustack-acme")]
    assert factory.delete_calls == [(cluster.id, "gpustack-acme")]
    assert await Principal.one_by_id(session, ORG_ID) is None
    tombstones = await _tombstones(session)
    assert [row.id for row in tombstones] == [soft_key.id]
    assert tombstones[0].access_key == "ak-soft-org"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "cleanup_exc,expected_exc_cls",
    [
        pytest.param(
            ServiceUnavailableException(message="cluster unreachable"),
            ServiceUnavailableException,
            id="503-propagates",
        ),
        pytest.param(
            ConflictException(message="protected system namespace"),
            ConflictException,
            id="409-propagates",
        ),
    ],
)
async def test_delete_organization_propagates_cleanup_http_errors_atomically(
    session, monkeypatch, cleanup_exc, expected_exc_cls
):
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    await _add_api_key(
        session,
        owner_principal_id=ORG_ID,
        access_key="ak-atomic",
        deleted_at=now,
    )
    monkeypatch.setattr(
        organizations,
        "delete_principal_namespaces",
        AsyncMock(side_effect=cleanup_exc),
    )

    with pytest.raises(expected_exc_cls) as exc_info:
        await organizations.delete_organization(session, ORG_ID)

    assert exc_info.value.message == cleanup_exc.message
    assert await Principal.one_by_id(session, ORG_ID) is not None
    assert await _tombstones(session) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("race_kind", ["gpu_instance", "api_key"])
async def test_delete_organization_locked_recheck_catches_toctou_race(
    session, monkeypatch, race_kind
):
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    await _add_api_key(
        session,
        owner_principal_id=ORG_ID,
        access_key="ak-preexisting-soft",
        deleted_at=now,
    )

    lock_calls: list[dict] = []
    orig_one_by_id = Principal.one_by_id

    async def _tracked_one_by_id(cls, s, principal_id, for_update=False, **kwargs):
        if for_update:
            lock_calls.append(
                {"principal_id": principal_id, "for_update": for_update, **kwargs}
            )
        return await orig_one_by_id(s, principal_id, for_update=for_update, **kwargs)

    monkeypatch.setattr(
        organizations.Principal,
        "one_by_id",
        classmethod(_tracked_one_by_id),
    )

    async def _inject_race(_session, _principal):
        if race_kind == "gpu_instance":
            await _add_gpu_service_resource(
                _session,
                resource_kind="gpu_instance",
                owner_principal_id=ORG_ID,
                suffix="race",
            )
        else:
            await _add_api_key(
                _session,
                owner_principal_id=ORG_ID,
                access_key="ak-race",
            )

    monkeypatch.setattr(organizations, "delete_principal_namespaces", _inject_race)

    with pytest.raises(ConflictException) as exc_info:
        await organizations.delete_organization(session, ORG_ID)

    expected_blocker = "gpu_instances" if race_kind == "gpu_instance" else "api_keys"
    assert expected_blocker in exc_info.value.message
    assert len(lock_calls) == 1
    assert lock_calls[0]["principal_id"] == ORG_ID
    assert lock_calls[0]["for_update"] is True
    assert await Principal.one_by_id(session, ORG_ID) is not None
    assert await _tombstones(session) == []


@pytest.mark.asyncio
async def test_delete_organization_propagates_404_when_org_disappears_during_cleanup(
    session, monkeypatch
):
    async def _soft_delete_org_concurrently(_session, principal):
        principal.deleted_at = datetime.now(timezone.utc).replace(tzinfo=None)
        _session.add(principal)
        await _session.commit()

    monkeypatch.setattr(
        organizations,
        "delete_principal_namespaces",
        _soft_delete_org_concurrently,
    )

    with pytest.raises(NotFoundException):
        await organizations.delete_organization(session, ORG_ID)

    assert await _tombstones(session) == []
