"""Tests for user deletion kind guards, GPU Service blockers, namespace cleanup,
and locked TOCTOU re-checks."""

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
from gpustack.gpu_instances import principal_cleanup
from gpustack.routes import users as users_route
from gpustack.schemas.api_keys import ApiKey, PermissionScope
from gpustack.schemas.clusters import (
    CloudCredential,
    Cluster,
    ClusterProvider,
    ClusterStateEnum,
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
from gpustack.schemas.principals import (
    PLATFORM_PRINCIPAL_NAME,
    Principal,
    PrincipalType,
)
from gpustack.schemas.users import User
from gpustack.schemas.workers import Worker, WorkerStateEnum
from gpustack.server import cache as cache_module
from gpustack.server import services as services_module
from gpustack.server.services import UserService

PLATFORM_ORG_ID = 1
ADMIN_ID = 2
USER_ID = 10
OTHER_USER_ID = 11
ORG_ID = 20
GROUP_ID = 21
SYSTEM_ID = 22
SOFT_DELETED_USER_ID = 23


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
        ApiKey.__table__,
        DeletedApiKey.__table__,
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

    await cache_module.cache.clear()
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    async with AsyncSession(engine, expire_on_commit=False) as s:
        s.add_all(
            [
                Principal(
                    id=PLATFORM_ORG_ID,
                    name=PLATFORM_PRINCIPAL_NAME,
                    kind=PrincipalType.ORG,
                    is_admin=False,
                ),
                Principal(
                    id=ADMIN_ID,
                    name="admin",
                    kind=PrincipalType.USER,
                    is_admin=True,
                    is_active=True,
                ),
                Principal(
                    id=USER_ID,
                    name="alice",
                    kind=PrincipalType.USER,
                    is_admin=False,
                    is_active=True,
                ),
                Principal(
                    id=OTHER_USER_ID,
                    name="bob",
                    kind=PrincipalType.USER,
                    is_admin=False,
                    is_active=True,
                ),
                Principal(
                    id=ORG_ID,
                    name="acme",
                    kind=PrincipalType.ORG,
                    is_admin=False,
                ),
                Principal(
                    id=GROUP_ID,
                    name="eng-team",
                    kind=PrincipalType.GROUP,
                    is_admin=False,
                ),
                Principal(
                    id=SYSTEM_ID,
                    name="system/cluster-1",
                    kind=PrincipalType.SYSTEM,
                    is_admin=False,
                ),
                Principal(
                    id=SOFT_DELETED_USER_ID,
                    name="ghost",
                    kind=PrincipalType.USER,
                    is_admin=False,
                    is_active=True,
                    deleted_at=now,
                ),
            ]
        )
        await s.commit()
        try:
            yield s
        finally:
            await cache_module.cache.clear()

    await engine.dispose()


async def _add_api_key(
    session: AsyncSession,
    *,
    user_id: int = USER_ID,
    owner_principal_id: int = USER_ID,
    name: str = "user-key",
    access_key: str = "ak-user",
) -> ApiKey:
    key = ApiKey(
        name=name,
        user_id=user_id,
        owner_principal_id=owner_principal_id,
        access_key=access_key,
        hashed_secret_key=f"hash-{access_key}",
        is_custom=True,
        scope=[PermissionScope.ALL],
    )
    session.add(key)
    await session.commit()
    await session.refresh(key)
    return key


async def _add_cluster(
    session: AsyncSession,
    *,
    name: str = "k8s-1",
    with_ready_worker: bool = False,
) -> Cluster:
    cluster = Cluster(
        name=name,
        provider=ClusterProvider.Kubernetes,
        state=ClusterStateEnum.READY,
        owner_principal_id=PLATFORM_ORG_ID,
        registration_token="cluster-token",
    )
    session.add(cluster)
    await session.commit()
    await session.refresh(cluster)
    if with_ready_worker:
        worker = Worker(
            name=f"worker-{name}",
            hostname=f"worker-{name}",
            ip="10.0.0.1",
            ifname="eth0",
            port=10150,
            worker_uuid=f"uuid-{name}",
            cluster_id=cluster.id,
            owner_principal_id=PLATFORM_ORG_ID,
            provider=ClusterProvider.Kubernetes,
            state=WorkerStateEnum.READY,
        )
        session.add(worker)
        await session.commit()
    return cluster


async def _add_blocker(
    session: AsyncSession,
    *,
    owner_principal_id: int,
    resource_kind: str,
    phase: str | None = None,
) -> None:
    if resource_kind == "gpu_instance":
        cluster = await _add_cluster(session, name="k8s-blocker")
        status = (
            GPUInstanceStatus(phase=GPUInstancePhase.DELETING)
            if phase == "Deleting"
            else None
        )
        session.add(
            GPUInstance(
                owner_principal_id=owner_principal_id,
                cluster_id=cluster.id,
                name="gi-1",
                spec=GPUInstanceSpec(type_="gpu-small", image="ubuntu:22.04"),
                status=status,
            )
        )
        await session.commit()
        return

    if resource_kind == "pv":
        pvt = GPUInstancePersistentVolumeType(
            owner_principal_id=OTHER_USER_ID,
            name="shared-pvt",
            spec=GPUInstancePersistentVolumeTypeSpec(),
        )
        session.add(pvt)
        await session.commit()
        await session.refresh(pvt)
        status = (
            GPUInstancePersistentVolumeStatus(
                phase=GPUInstancePersistentVolumePhase.DELETING
            )
            if phase == "Deleting"
            else None
        )
        session.add(
            GPUInstancePersistentVolume(
                owner_principal_id=owner_principal_id,
                persistent_volume_type_id=pvt.id,
                name="pv-1",
                spec=GPUInstancePersistentVolumeSpec(type_="shared-pvt"),
                status=status,
            )
        )
        await session.commit()
        return

    if resource_kind == "pvt":
        status = (
            GPUInstancePersistentVolumeTypeStatus(
                phase=GPUInstancePersistentVolumeTypePhase.DELETING
            )
            if phase == "Deleting"
            else None
        )
        session.add(
            GPUInstancePersistentVolumeType(
                owner_principal_id=owner_principal_id,
                name="pvt-1",
                spec=GPUInstancePersistentVolumeTypeSpec(),
                status=status,
            )
        )
        await session.commit()
        return

    raise ValueError(f"Unsupported resource_kind: {resource_kind}")


async def _tombstones(session: AsyncSession):
    return (await session.exec(select(DeletedApiKey))).all()


async def _live_key_ids(session: AsyncSession):
    return (await session.exec(select(ApiKey.id))).all()


# ---------------------------------------------------------------------------
# 1. Kind guard & missing / soft-deleted rejection
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "target_id",
    [
        pytest.param(99999, id="missing"),
        pytest.param(SOFT_DELETED_USER_ID, id="soft-deleted-user"),
        pytest.param(PLATFORM_ORG_ID, id="platform-org"),
        pytest.param(ORG_ID, id="org-principal"),
        pytest.param(GROUP_ID, id="group-principal"),
        pytest.param(SYSTEM_ID, id="system-principal"),
    ],
)
async def test_delete_user_rejects_missing_soft_deleted_and_non_user_principals(
    session, monkeypatch, target_id
):
    await _add_api_key(
        session,
        user_id=USER_ID,
        owner_principal_id=ORG_ID,
        access_key="ak-org-owned",
    )
    cleanup_mock = AsyncMock()
    monkeypatch.setattr(services_module, "delete_principal_namespaces", cleanup_mock)

    with pytest.raises(NotFoundException) as exc_info:
        await users_route.delete_user(session=session, id=target_id)

    assert exc_info.value.status_code == 404
    cleanup_mock.assert_not_awaited()
    assert await _tombstones(session) == []
    if target_id != 99999:
        assert await Principal.one_by_id(session, target_id) is not None


# ---------------------------------------------------------------------------
# 2. GPU Service resource blockers (active and Deleting)
# ---------------------------------------------------------------------------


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
async def test_delete_user_blocks_on_active_and_deleting_gpu_service_resources(
    session, monkeypatch, resource_kind, expected_label, phase
):
    key = await _add_api_key(session, access_key="ak-blocked")
    await _add_blocker(
        session,
        owner_principal_id=USER_ID,
        resource_kind=resource_kind,
        phase=phase,
    )
    cleanup_mock = AsyncMock()
    monkeypatch.setattr(services_module, "delete_principal_namespaces", cleanup_mock)

    with pytest.raises(ConflictException) as exc_info:
        await users_route.delete_user(session=session, id=USER_ID)

    assert exc_info.value.status_code == 409
    assert expected_label in exc_info.value.message
    cleanup_mock.assert_not_awaited()
    assert await Principal.one_by_id(session, USER_ID) is not None
    assert await _live_key_ids(session) == [key.id]
    assert await _tombstones(session) == []


# ---------------------------------------------------------------------------
# 3. Succeeds with SSH keys / templates and cleans up user namespace
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_delete_user_succeeds_with_ssh_keys_and_templates_and_deletes_namespace(
    session, monkeypatch
):
    key = await _add_api_key(session, access_key="ak-cleanup-ok")
    session.add(
        GPUInstanceSSHPublicKey(
            owner_principal_id=USER_ID,
            name="ssh-1",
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
    cluster = await _add_cluster(session, name="k8s-live", with_ready_worker=True)
    await session.commit()

    probe_calls = []
    delete_calls = []

    class _FakeClusterOps:
        def __init__(self, **kwargs):
            self.cluster_id = kwargs["cluster_id"]

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return None

        async def namespace_exists(self, name: str) -> bool:
            probe_calls.append((self.cluster_id, name))
            return True

        async def delete_namespace(self, name: str) -> bool:
            delete_calls.append((self.cluster_id, name))
            return True

    monkeypatch.setattr(principal_cleanup, "ClusterOps", _FakeClusterOps)
    monkeypatch.setattr(
        principal_cleanup,
        "_resolve_server_api_port",
        lambda server_api_port, cfg: 30080,
    )

    await users_route.delete_user(session=session, id=USER_ID)

    expected_ns = f"gpustack-user-{USER_ID}"
    assert probe_calls == [(cluster.id, expected_ns)]
    assert delete_calls == [(cluster.id, expected_ns)]
    assert await Principal.one_by_id(session, USER_ID) is None
    assert (
        await session.exec(
            select(GPUInstanceSSHPublicKey).where(
                GPUInstanceSSHPublicKey.owner_principal_id == USER_ID
            )
        )
    ).all() == []
    assert (
        await session.exec(
            select(GPUInstanceTemplate).where(
                GPUInstanceTemplate.owner_principal_id == USER_ID
            )
        )
    ).all() == []
    (tombstone,) = await _tombstones(session)
    assert tombstone.id == key.id
    assert tombstone.access_key == "ak-cleanup-ok"


# ---------------------------------------------------------------------------
# 4 & 5. Ordering, atomicity, and HTTPException propagation (503 / 409)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "cleanup_exc,expected_type,expected_status",
    [
        pytest.param(
            ServiceUnavailableException(message="cluster unreachable"),
            ServiceUnavailableException,
            503,
            id="503-service-unavailable",
        ),
        pytest.param(
            ConflictException(message="protected system namespace"),
            ConflictException,
            409,
            id="409-protected-namespace",
        ),
    ],
)
async def test_delete_user_propagates_cleanup_http_exceptions_without_tombstones(
    session, monkeypatch, cleanup_exc, expected_type, expected_status
):
    key = await _add_api_key(session, access_key="ak-atomic")
    cleanup_mock = AsyncMock(side_effect=cleanup_exc)
    monkeypatch.setattr(services_module, "delete_principal_namespaces", cleanup_mock)

    with pytest.raises(expected_type) as exc_info:
        await users_route.delete_user(session=session, id=USER_ID)

    assert exc_info.value.status_code == expected_status
    cleanup_mock.assert_awaited_once()
    assert await Principal.one_by_id(session, USER_ID) is not None
    assert await _live_key_ids(session) == [key.id]
    assert await _tombstones(session) == []


# ---------------------------------------------------------------------------
# 6. TOCTOU race guard & locked row re-check
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "resource_kind,expected_label",
    [
        ("gpu_instance", "gpu_instances"),
        ("pv", "gpu_instance_persistent_volumes"),
        ("pvt", "gpu_instance_persistent_volume_types"),
    ],
)
async def test_delete_user_toctou_race_caught_by_locked_recheck(
    session, monkeypatch, resource_kind, expected_label
):
    key = await _add_api_key(session, access_key="ak-toctou")
    one_by_id_calls = []
    real_one_by_id = User.one_by_id.__func__

    async def _spy_one_by_id(cls, sess, obj_id, for_update=False, *args, **kwargs):
        one_by_id_calls.append((obj_id, for_update))
        return await real_one_by_id(cls, sess, obj_id, for_update, *args, **kwargs)

    monkeypatch.setattr(User, "one_by_id", classmethod(_spy_one_by_id))

    async def _inject_during_k8s_cleanup(sess, principal, **kwargs):
        await _add_blocker(
            sess,
            owner_principal_id=principal.id,
            resource_kind=resource_kind,
        )

    monkeypatch.setattr(
        services_module, "delete_principal_namespaces", _inject_during_k8s_cleanup
    )

    with pytest.raises(ConflictException) as exc_info:
        await users_route.delete_user(session=session, id=USER_ID)

    assert exc_info.value.status_code == 409
    assert expected_label in exc_info.value.message
    assert (USER_ID, True) in one_by_id_calls
    assert await Principal.one_by_id(session, USER_ID) is not None
    assert await _live_key_ids(session) == [key.id]
    assert await _tombstones(session) == []


@pytest.mark.asyncio
async def test_delete_user_toctou_only_admin_recheck_prevents_last_admin_delete(
    session, monkeypatch
):
    second_admin = Principal(
        id=30,
        name="admin2",
        kind=PrincipalType.USER,
        is_admin=True,
        is_active=True,
    )
    session.add(second_admin)
    await session.commit()
    key = await _add_api_key(
        session,
        user_id=second_admin.id,
        owner_principal_id=second_admin.id,
        access_key="ak-admin2",
    )

    async def _deactivate_other_admin_during_cleanup(sess, principal, **kwargs):
        other = await sess.get(Principal, ADMIN_ID)
        other.is_active = False
        sess.add(other)
        await sess.commit()

    monkeypatch.setattr(
        services_module,
        "delete_principal_namespaces",
        _deactivate_other_admin_during_cleanup,
    )

    with pytest.raises(ConflictException) as exc_info:
        await users_route.delete_user(session=session, id=second_admin.id)

    assert exc_info.value.status_code == 409
    assert "only admin" in exc_info.value.message.lower()
    assert await Principal.one_by_id(session, second_admin.id) is not None
    assert await _live_key_ids(session) == [key.id]
    assert await _tombstones(session) == []


# ---------------------------------------------------------------------------
# 7. Direct UserService.delete defense-in-depth & backwards compatibility
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_user_service_delete_blocks_gpu_service_resources_directly(
    session, monkeypatch
):
    key = await _add_api_key(session, access_key="ak-direct-block")
    await _add_blocker(
        session, owner_principal_id=USER_ID, resource_kind="gpu_instance"
    )
    cleanup_mock = AsyncMock()
    monkeypatch.setattr(services_module, "delete_principal_namespaces", cleanup_mock)

    user = await Principal.one_by_id(session, USER_ID)
    with pytest.raises(ConflictException) as exc_info:
        await UserService(session).delete(user)

    assert exc_info.value.status_code == 409
    assert "gpu_instances" in exc_info.value.message
    cleanup_mock.assert_not_awaited()
    assert await Principal.one_by_id(session, USER_ID) is not None
    assert await _live_key_ids(session) == [key.id]
    assert await _tombstones(session) == []


@pytest.mark.asyncio
async def test_delete_user_rejects_only_active_admin_without_cleanup(
    session, monkeypatch
):
    key = await _add_api_key(
        session,
        user_id=ADMIN_ID,
        owner_principal_id=ADMIN_ID,
        access_key="ak-only-admin",
    )
    cleanup_mock = AsyncMock()
    monkeypatch.setattr(services_module, "delete_principal_namespaces", cleanup_mock)

    with pytest.raises(ConflictException) as exc_info:
        await users_route.delete_user(session=session, id=ADMIN_ID)

    assert exc_info.value.status_code == 409
    assert "only admin" in exc_info.value.message.lower()
    cleanup_mock.assert_not_awaited()
    assert await Principal.one_by_id(session, ADMIN_ID) is not None
    assert await _live_key_ids(session) == [key.id]
    assert await _tombstones(session) == []


@pytest.mark.asyncio
async def test_delete_user_toctou_concurrent_delete_returns_404_without_tombstones(
    session, monkeypatch
):
    await _add_api_key(session, access_key="ak-concurrent-delete")

    async def _soft_delete_during_cleanup(sess, principal, **kwargs):
        row = await sess.get(Principal, principal.id)
        row.deleted_at = datetime.now(timezone.utc).replace(tzinfo=None)
        sess.add(row)
        await sess.commit()

    monkeypatch.setattr(
        services_module,
        "delete_principal_namespaces",
        _soft_delete_during_cleanup,
    )

    with pytest.raises(NotFoundException) as exc_info:
        await users_route.delete_user(session=session, id=USER_ID)

    assert exc_info.value.status_code == 404
    assert await _tombstones(session) == []


@pytest.mark.asyncio
async def test_user_service_delete_default_check_only_admin_false_allows_single_admin(
    session, monkeypatch
):
    cleanup_mock = AsyncMock()
    monkeypatch.setattr(services_module, "delete_principal_namespaces", cleanup_mock)

    admin = await Principal.one_by_id(session, ADMIN_ID)
    await UserService(session).delete(admin)

    cleanup_mock.assert_awaited_once()
    assert await Principal.one_by_id(session, ADMIN_ID) is None


@pytest.mark.asyncio
async def test_user_service_delete_check_only_admin_rejects_before_cleanup(
    session, monkeypatch
):
    key = await _add_api_key(
        session,
        user_id=ADMIN_ID,
        owner_principal_id=ADMIN_ID,
        access_key="ak-direct-admin",
    )
    cleanup_mock = AsyncMock()
    monkeypatch.setattr(services_module, "delete_principal_namespaces", cleanup_mock)

    sole_admin = await User.one_by_id(session, ADMIN_ID)
    with pytest.raises(ConflictException) as exc_info:
        await UserService(session).delete(sole_admin, check_only_admin=True)

    assert exc_info.value.status_code == 409
    assert "only admin" in exc_info.value.message.lower()
    cleanup_mock.assert_not_awaited()
    assert await Principal.one_by_id(session, ADMIN_ID) is not None
    assert await _live_key_ids(session) == [key.id]
    assert await _tombstones(session) == []


@pytest.mark.asyncio
async def test_delete_user_reads_fresh_db_instead_of_stale_cached_get_by_id(
    session, monkeypatch
):
    key = await _add_api_key(
        session,
        user_id=USER_ID,
        owner_principal_id=USER_ID,
        access_key="ak-stale-cache",
    )
    # Prime the read-through UserService.get_by_id cache with is_admin=False.
    cached_before = await UserService(session).get_by_id(USER_ID)
    assert cached_before is not None
    assert cached_before.is_admin is False

    # Promote USER_ID to sole active admin in DB without invalidating cache,
    # mirroring a concurrent update committed on another HA replica.
    user_row = await session.get(Principal, USER_ID)
    admin_row = await session.get(Principal, ADMIN_ID)
    user_row.is_admin = True
    admin_row.is_active = False
    session.add(user_row)
    session.add(admin_row)
    await session.commit()
    session.expunge_all()

    stale_snapshot = await UserService(session).get_by_id(USER_ID)
    assert stale_snapshot is not None
    assert stale_snapshot.is_admin is False

    cleanup_mock = AsyncMock()
    monkeypatch.setattr(services_module, "delete_principal_namespaces", cleanup_mock)

    with pytest.raises(ConflictException) as exc_info:
        await users_route.delete_user(session=session, id=USER_ID)

    assert exc_info.value.status_code == 409
    assert "only admin" in exc_info.value.message.lower()
    cleanup_mock.assert_not_awaited()
    assert await Principal.one_by_id(session, USER_ID) is not None
    assert await _live_key_ids(session) == [key.id]
    assert await _tombstones(session) == []
