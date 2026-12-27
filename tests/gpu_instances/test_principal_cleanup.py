"""Tests for cleaning Kubernetes namespaces when a principal is deleted."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.gpu_instances import principal_cleanup
from gpustack.routes import organizations as organizations_route
from gpustack.schemas.clusters import Cluster, ClusterProvider, ClusterStateEnum
from gpustack.schemas.principals import Principal, PrincipalType
from gpustack.server import services
from gpustack.server.services import UserService


def _cluster(cluster_id, token="token"):
    return SimpleNamespace(id=cluster_id, registration_token=token)


def _session_with_clusters(*clusters):
    result = MagicMock()
    result.all.return_value = list(clusters)
    session = MagicMock()
    session.exec = AsyncMock(return_value=result)
    return session


@pytest.mark.asyncio
async def test_deletes_principal_namespace_in_each_cluster(monkeypatch):
    calls = []

    class _FakeOps:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return None

        async def delete_namespace(self, name):
            calls.append(
                (
                    self.kwargs["cluster_id"],
                    self.kwargs["cluster_owner_principal_identifier"],
                    name,
                )
            )
            return True

    monkeypatch.setattr(principal_cleanup, "ClusterOps", _FakeOps)
    user = Principal(id=42, kind=PrincipalType.USER, name="alice@example.com")
    session = _session_with_clusters(_cluster(1), _cluster(2))

    await principal_cleanup.delete_principal_namespaces(
        session, user, server_api_port=8080
    )

    assert calls == [
        (1, "user-42", "gpustack-user-42"),
        (2, "user-42", "gpustack-user-42"),
    ]


@pytest.mark.asyncio
async def test_skips_clusters_not_ready(monkeypatch):
    calls = []

    class _FakeOps:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return None

        async def delete_namespace(self, name):
            calls.append(self.kwargs["cluster_id"])
            return True

    monkeypatch.setattr(principal_cleanup, "ClusterOps", _FakeOps)
    engine = create_async_engine("sqlite+aiosqlite://")
    async with engine.begin() as conn:
        await conn.run_sync(Cluster.__table__.create)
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
        await session.commit()

        await principal_cleanup.delete_principal_namespaces(
            session,
            Principal(id=42, kind=PrincipalType.USER, name="alice"),
            server_api_port=8080,
        )
    await engine.dispose()

    assert sorted(calls) == [1, 2]


@pytest.mark.asyncio
async def test_uses_org_name_for_org_namespace(monkeypatch):
    calls = []

    class _FakeOps:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return None

        async def delete_namespace(self, name):
            calls.append((self.kwargs["cluster_owner_principal_identifier"], name))
            return False

    monkeypatch.setattr(principal_cleanup, "ClusterOps", _FakeOps)
    org = Principal(id=7, kind=PrincipalType.ORG, name="acme")

    await principal_cleanup.delete_principal_namespaces(
        _session_with_clusters(_cluster(3)), org, server_api_port=8080
    )

    assert calls == [("acme", "gpustack-acme")]


@pytest.mark.asyncio
async def test_failure_attempts_all_clusters_then_raises(monkeypatch):
    calls = []

    class _FakeOps:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return None

        async def delete_namespace(self, name):
            cluster_id = self.kwargs["cluster_id"]
            calls.append(cluster_id)
            if cluster_id == 1:
                raise RuntimeError("unreachable")
            return True

    monkeypatch.setattr(principal_cleanup, "ClusterOps", _FakeOps)
    user = Principal(id=42, kind=PrincipalType.USER, name="alice")

    with pytest.raises(RuntimeError, match="cluster 1"):
        await principal_cleanup.delete_principal_namespaces(
            _session_with_clusters(_cluster(1), _cluster(2)),
            user,
            server_api_port=8080,
        )

    assert sorted(calls) == [1, 2]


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
