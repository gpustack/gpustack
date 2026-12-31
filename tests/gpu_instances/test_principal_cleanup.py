"""Tests for cleaning Kubernetes namespaces when a principal is deleted."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from kubernetes_asyncio import client
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import (
    ConflictException,
    ServiceUnavailableException,
)
from gpustack.gpu_instances import cluster_apis, principal_cleanup
from gpustack.routes import organizations as organizations_route
from gpustack.routes import users as users_route
from gpustack.schemas.clusters import Cluster, ClusterProvider, ClusterStateEnum
from gpustack.schemas.principals import Principal, PrincipalType
from gpustack.schemas.workers import Worker, WorkerStateEnum
from gpustack.server import services
from gpustack.server.services import UserService


def _cluster(cluster_id, token="token", system_namespace=None):
    options = (
        None
        if system_namespace is None
        else SimpleNamespace(namespace=system_namespace)
    )
    return SimpleNamespace(
        id=cluster_id,
        registration_token=token,
        k8s_options=options,
    )


def _rows(*rows):
    result = MagicMock()
    result.all.return_value = list(rows)
    return result


def _session_with_clusters(
    *clusters,
    worker_rows=None,
    instances=(),
    persistent_volumes=(),
    persistent_volume_types=(),
):
    if worker_rows is None:
        worker_rows = [(cluster.id, WorkerStateEnum.READY) for cluster in clusters]
    responses = [
        _rows(*clusters),
        _rows(*worker_rows),
        _rows(*instances),
        _rows(*persistent_volumes),
        _rows(*persistent_volume_types),
    ]
    session = MagicMock()
    session.exec = AsyncMock(side_effect=responses)
    session.commit = AsyncMock()
    return session


def _install_fake_ops(
    monkeypatch,
    events,
    *,
    exists=True,
    exists_errors=None,
    delete_errors=None,
):
    exists_errors = exists_errors or {}
    delete_errors = delete_errors or {}

    class _FakeOps:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return None

        async def namespace_exists(self, name):
            cluster_id = self.kwargs["cluster_id"]
            events.append(("exists", cluster_id, name))
            if cluster_id in exists_errors:
                raise exists_errors[cluster_id]
            if isinstance(exists, dict):
                return exists.get(cluster_id, True)
            return exists

        async def delete_namespace(self, name):
            cluster_id = self.kwargs["cluster_id"]
            events.append(
                (
                    "delete",
                    cluster_id,
                    self.kwargs["cluster_owner_principal_identifier"],
                    name,
                )
            )
            if cluster_id in delete_errors:
                raise delete_errors[cluster_id]
            return True

    monkeypatch.setattr(principal_cleanup, "ClusterOps", _FakeOps)


@pytest.mark.asyncio
async def test_deletes_principal_namespace_in_each_cluster(monkeypatch):
    events = []
    _install_fake_ops(monkeypatch, events)
    user = Principal(id=42, kind=PrincipalType.USER, name="alice@example.com")
    session = _session_with_clusters(_cluster(1), _cluster(2))

    await principal_cleanup.delete_principal_namespaces(
        session, user, server_api_port=8080
    )

    deletes = [event for event in events if event[0] == "delete"]
    assert deletes == [
        ("delete", 1, "user-42", "gpustack-user-42"),
        ("delete", 2, "user-42", "gpustack-user-42"),
    ]
    # All reachability checks complete before the first delete.
    first_delete = events.index(deletes[0])
    assert sum(1 for event in events[:first_delete] if event[0] == "exists") == 2


@pytest.mark.asyncio
async def test_skips_clusters_not_ready(monkeypatch):
    events = []
    _install_fake_ops(monkeypatch, events)
    engine = create_async_engine("sqlite+aiosqlite://")
    async with engine.begin() as conn:
        await conn.run_sync(Cluster.__table__.create)
        await conn.run_sync(Worker.__table__.create)
    async with AsyncSession(engine, expire_on_commit=False) as session:
        clusters = [
            Cluster(
                id=1,
                name="ready",
                provider=ClusterProvider.Kubernetes,
                state=ClusterStateEnum.READY,
                owner_principal_id=1,
                registration_token="t",
            ),
            Cluster(
                id=2,
                name="provisioned",
                provider=ClusterProvider.Kubernetes,
                state=ClusterStateEnum.PROVISIONED,
                owner_principal_id=1,
                registration_token="t",
            ),
            Cluster(
                id=3,
                name="provisioning",
                provider=ClusterProvider.Kubernetes,
                state=ClusterStateEnum.PROVISIONING,
                owner_principal_id=1,
                registration_token="t",
            ),
            Cluster(
                id=4,
                name="pending",
                provider=ClusterProvider.Kubernetes,
                state=ClusterStateEnum.PENDING,
                owner_principal_id=1,
                registration_token="t",
            ),
            Cluster(
                id=5,
                name="docker",
                provider=ClusterProvider.Docker,
                state=ClusterStateEnum.READY,
                owner_principal_id=1,
                registration_token="t",
            ),
        ]
        for cluster in clusters:
            session.add(cluster)
        for cluster_id in range(1, 6):
            session.add(
                Worker(
                    name=f"worker-{cluster_id}",
                    hostname=f"host-{cluster_id}",
                    ip="127.0.0.1",
                    ifname="eth0",
                    port=8000,
                    worker_uuid=f"uuid-{cluster_id}",
                    cluster_id=cluster_id,
                    state=WorkerStateEnum.READY,
                )
            )
        await session.commit()

        await principal_cleanup.delete_principal_namespaces(
            session,
            Principal(id=42, kind=PrincipalType.USER, name="alice"),
            server_api_port=8080,
        )
    await engine.dispose()

    assert [event[1] for event in events if event[0] == "delete"] == [1, 2]


@pytest.mark.asyncio
async def test_skips_ready_cluster_without_workers(monkeypatch):
    events = []
    _install_fake_ops(monkeypatch, events)
    session = _session_with_clusters(_cluster(1), worker_rows=[])
    session.exec = AsyncMock(
        side_effect=[
            _rows(_cluster(1)),
            _rows(),
        ]
    )
    await principal_cleanup.delete_principal_namespaces(
        session,
        Principal(id=42, kind=PrincipalType.USER, name="alice"),
        server_api_port=8080,
    )
    assert not events
    session.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_skips_offline_cluster_without_principal_resources(monkeypatch):
    events = []
    _install_fake_ops(monkeypatch, events)
    user = Principal(id=42, kind=PrincipalType.USER, name="alice")
    session = _session_with_clusters(
        _cluster(1),
        _cluster(2),
        worker_rows=[
            (1, WorkerStateEnum.READY),
            (2, WorkerStateEnum.NOT_READY),
        ],
    )

    await principal_cleanup.delete_principal_namespaces(
        session, user, server_api_port=8080
    )

    assert [event[1] for event in events if event[0] == "delete"] == [1]


@pytest.mark.asyncio
async def test_offline_cluster_with_principal_resources_blocks_delete(monkeypatch):
    events = []
    _install_fake_ops(monkeypatch, events)
    user = Principal(id=42, kind=PrincipalType.USER, name="alice")
    session = _session_with_clusters(
        _cluster(1),
        _cluster(2),
        worker_rows=[
            (1, WorkerStateEnum.READY),
            (2, WorkerStateEnum.NOT_READY),
        ],
        instances=[SimpleNamespace(cluster_id=2)],
    )

    with pytest.raises(ServiceUnavailableException) as excinfo:
        await principal_cleanup.delete_principal_namespaces(
            session, user, server_api_port=8080
        )

    assert "cluster(s) 2" in excinfo.value.message
    assert not events
    session.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_refuses_cluster_system_namespace(monkeypatch):
    events = []
    _install_fake_ops(monkeypatch, events)
    org = Principal(id=7, kind=PrincipalType.ORG, name="prod")
    session = _session_with_clusters(_cluster(1, system_namespace="gpustack-prod"))

    with pytest.raises(ConflictException) as excinfo:
        await principal_cleanup.delete_principal_namespaces(
            session, org, server_api_port=8080
        )

    assert "system namespace gpustack-prod" in excinfo.value.message
    assert not events
    session.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_refuses_default_system_namespace(monkeypatch):
    events = []
    _install_fake_ops(monkeypatch, events)
    org = Principal(id=7, kind=PrincipalType.ORG, name="system")
    session = _session_with_clusters(_cluster(1))

    with pytest.raises(ConflictException) as excinfo:
        await principal_cleanup.delete_principal_namespaces(
            session, org, server_api_port=8080
        )
    assert "system namespace gpustack-system" in excinfo.value.message
    assert not events


@pytest.mark.asyncio
async def test_uses_org_name_for_org_namespace(monkeypatch):
    events = []
    _install_fake_ops(monkeypatch, events)
    org = Principal(id=7, kind=PrincipalType.ORG, name="acme")

    await principal_cleanup.delete_principal_namespaces(
        _session_with_clusters(_cluster(3)), org, server_api_port=8080
    )

    deletes = [event for event in events if event[0] == "delete"]
    assert deletes == [("delete", 3, "acme", "gpustack-acme")]


@pytest.mark.asyncio
async def test_preflight_failure_prevents_partial_delete(monkeypatch):
    events = []
    _install_fake_ops(
        monkeypatch,
        events,
        exists_errors={1: RuntimeError("unreachable")},
    )
    user = Principal(id=42, kind=PrincipalType.USER, name="alice")

    with pytest.raises(ServiceUnavailableException) as excinfo:
        await principal_cleanup.delete_principal_namespaces(
            _session_with_clusters(_cluster(1), _cluster(2)),
            user,
            server_api_port=8080,
        )

    assert "cluster 1" in excinfo.value.message
    assert "RuntimeError: unreachable" in excinfo.value.message
    assert [event for event in events if event[0] == "delete"] == []


@pytest.mark.asyncio
async def test_preflight_skips_absent_namespace(monkeypatch):
    events = []
    _install_fake_ops(monkeypatch, events, exists={1: False, 2: True})
    user = Principal(id=42, kind=PrincipalType.USER, name="alice")

    await principal_cleanup.delete_principal_namespaces(
        _session_with_clusters(_cluster(1), _cluster(2)),
        user,
        server_api_port=8080,
    )

    assert [event[1] for event in events if event[0] == "delete"] == [2]


@pytest.mark.asyncio
async def test_delete_failure_attempts_all_clusters_then_raises_503(monkeypatch):
    events = []
    _install_fake_ops(
        monkeypatch,
        events,
        delete_errors={1: RuntimeError("unreachable")},
    )
    user = Principal(id=42, kind=PrincipalType.USER, name="alice")

    with pytest.raises(ServiceUnavailableException) as excinfo:
        await principal_cleanup.delete_principal_namespaces(
            _session_with_clusters(_cluster(1), _cluster(2)),
            user,
            server_api_port=8080,
        )

    assert "cluster 1" in excinfo.value.message
    assert sorted(event[1] for event in events if event[0] == "delete") == [1, 2]


@pytest.mark.asyncio
async def test_timeout_failure_message_includes_exception_type(monkeypatch):
    events = []
    _install_fake_ops(
        monkeypatch,
        events,
        delete_errors={1: asyncio.TimeoutError()},
    )
    user = Principal(id=42, kind=PrincipalType.USER, name="alice")

    with pytest.raises(ServiceUnavailableException) as excinfo:
        await principal_cleanup.delete_principal_namespaces(
            _session_with_clusters(_cluster(1)),
            user,
            server_api_port=8080,
        )
    assert "TimeoutError" in excinfo.value.message
    assert not excinfo.value.message.endswith("cluster 1: ")


@pytest.mark.asyncio
async def test_database_transaction_ends_before_kubernetes_calls(monkeypatch):
    events = []
    _install_fake_ops(monkeypatch, events)
    user = Principal(id=42, kind=PrincipalType.USER, name="alice")
    session = _session_with_clusters(_cluster(1))
    session.commit.side_effect = lambda: events.append(("commit",))

    await principal_cleanup.delete_principal_namespaces(
        session, user, server_api_port=8080
    )

    assert events[0] == ("commit",)


@pytest.mark.asyncio
async def test_cluster_ops_namespace_exists_handles_404(monkeypatch):
    api_error = client.exceptions.ApiException(status=404)

    class _Core:
        async def read_namespace(self, name):
            raise api_error

    monkeypatch.setattr(cluster_apis, "get_k8s_client", lambda **kwargs: MagicMock())
    monkeypatch.setattr(cluster_apis.client, "CoreV1Api", lambda api_client: _Core())
    ops = cluster_apis.ClusterOps(
        server_api_port=8080,
        cluster_id=1,
        cluster_registration_token="token",
        cluster_owner_principal_identifier="user-42",
    )

    assert await ops.namespace_exists("gpustack-user-42") is False


@pytest.mark.asyncio
async def test_user_delete_cleans_namespaces_before_deleting_row(monkeypatch):
    order = []

    async def _cleanup(session, principal):
        order.append("cleanup")

    async def _delete(session):
        order.append("delete")

    user = MagicMock()
    user.id = 42
    user.name = "alice"
    user.delete = _delete
    monkeypatch.setattr(services, "delete_principal_namespaces", _cleanup)
    monkeypatch.setattr(services, "delete_cache_by_key", AsyncMock())
    monkeypatch.setattr(
        services.APIKeyService, "get_by_user_id", AsyncMock(return_value=[])
    )

    await UserService(MagicMock()).delete(user)

    assert order == ["cleanup", "delete"]


@pytest.mark.asyncio
async def test_user_delete_keeps_row_when_cleanup_fails(monkeypatch):
    user = MagicMock()
    user.id = 42
    user.name = "alice"
    user.delete = AsyncMock()
    monkeypatch.setattr(
        services,
        "delete_principal_namespaces",
        AsyncMock(side_effect=ServiceUnavailableException(message="unreachable")),
    )
    monkeypatch.setattr(services, "delete_cache_by_key", AsyncMock())
    monkeypatch.setattr(
        services.APIKeyService, "get_by_user_id", AsyncMock(return_value=[])
    )

    with pytest.raises(ServiceUnavailableException):
        await UserService(MagicMock()).delete(user)

    user.delete.assert_not_awaited()


@pytest.mark.asyncio
async def test_delete_user_route_propagates_cleanup_503(monkeypatch):
    user = MagicMock()
    monkeypatch.setattr(
        users_route.UserService, "get_by_id", AsyncMock(return_value=user)
    )
    monkeypatch.setattr(
        users_route, "is_only_admin_user", AsyncMock(return_value=False)
    )
    monkeypatch.setattr(
        users_route.UserService,
        "delete",
        AsyncMock(
            side_effect=ServiceUnavailableException(message="cluster 1: unavailable")
        ),
    )

    with pytest.raises(ServiceUnavailableException):
        await users_route.delete_user(session=MagicMock(), id=42)


@pytest.mark.asyncio
async def test_organization_delete_cleans_namespaces(monkeypatch):
    org = MagicMock()
    org.id = 7
    org.deleted_at = None
    org.kind = PrincipalType.ORG
    org.delete = AsyncMock()
    session = MagicMock()
    monkeypatch.setattr(
        organizations_route.Principal, "one_by_id", AsyncMock(return_value=org)
    )
    monkeypatch.setattr(
        organizations_route, "_has_resources", AsyncMock(return_value=[])
    )
    cleanup = AsyncMock()
    monkeypatch.setattr(organizations_route, "delete_principal_namespaces", cleanup)

    await organizations_route.delete_organization(session=session, id=7)

    cleanup.assert_awaited_once_with(session, org)
    org.delete.assert_awaited_once()


@pytest.mark.asyncio
async def test_organization_delete_route_propagates_cleanup_503(monkeypatch):
    org = MagicMock()
    org.id = 7
    org.deleted_at = None
    org.kind = PrincipalType.ORG
    org.delete = AsyncMock()
    monkeypatch.setattr(
        organizations_route.Principal, "one_by_id", AsyncMock(return_value=org)
    )
    monkeypatch.setattr(
        organizations_route, "_has_resources", AsyncMock(return_value=[])
    )
    monkeypatch.setattr(
        organizations_route,
        "delete_principal_namespaces",
        AsyncMock(
            side_effect=ServiceUnavailableException(message="cluster 1: unavailable")
        ),
    )

    with pytest.raises(ServiceUnavailableException):
        await organizations_route.delete_organization(session=MagicMock(), id=7)
    org.delete.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "table_name, label",
    [
        ("gpu_instances", "gpu_instances"),
        ("gpu_instance_persistent_volumes", "gpu_instance_persistent_volumes"),
        (
            "gpu_instance_persistent_volume_types",
            "gpu_instance_persistent_volume_types",
        ),
        ("gpu_instance_ssh_public_keys", "gpu_instance_ssh_public_keys"),
        ("gpu_instance_templates", "gpu_instance_templates"),
    ],
)
async def test_organization_blockers_include_gpu_resources(table_name, label):
    class _Session:
        async def exec(self, statement):
            result = MagicMock()
            result.first.return_value = 1 if table_name in str(statement) else None
            return result

    blockers = await organizations_route._has_resources(_Session(), 7)

    assert label in blockers
