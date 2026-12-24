"""Cloud credential delete-in-use validation, secret preservation, and filters."""

from contextlib import asynccontextmanager
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.exc import IntegrityError

from gpustack.api.exceptions import register_handlers
from gpustack.api.tenant import TenantContext, get_tenant_context
from gpustack.routes import cloud_credentials
from gpustack.schemas.clusters import CloudCredential, ClusterProvider
from gpustack.schemas.common import PaginatedList, Pagination
from gpustack.schemas.principals import OrgRole, PrincipalType
from gpustack.server.db import get_session


def _context(
    *,
    admin: bool = False,
    principal_id: int | None = 101,
    org_role: OrgRole | None = OrgRole.OWNER,
    accessible_cluster_ids: set[int] | None = None,
) -> TenantContext:
    return TenantContext(
        user=SimpleNamespace(id=11, kind=PrincipalType.USER),
        is_platform_admin=admin,
        current_principal_id=principal_id,
        org_role=org_role,
        accessible_cluster_ids=accessible_cluster_ids or set(),
    )


def _credential(
    *,
    cred_id: int = 20,
    name: str = "do-prod",
    provider: ClusterProvider = ClusterProvider.DigitalOcean,
    owner_principal_id: int = 101,
    secret: str = "private-cloud-secret",
) -> CloudCredential:
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    return CloudCredential(
        id=cred_id,
        name=name,
        provider=provider,
        owner_principal_id=owner_principal_id,
        secret=secret,
        created_at=now,
        updated_at=now,
    )


@pytest.fixture
def env(monkeypatch):
    exec_result = MagicMock()
    exec_result.all.return_value = []
    session = AsyncMock()
    session.exec = AsyncMock(return_value=exec_result)

    @asynccontextmanager
    async def session_context():
        yield session

    monkeypatch.setattr(cloud_credentials, "async_session", session_context)

    app = FastAPI()
    register_handlers(app)
    app.include_router(cloud_credentials.router, prefix="/v2/cloud-credentials")
    app.dependency_overrides[get_session] = lambda: session
    app.dependency_overrides[get_tenant_context] = lambda: _context()

    with TestClient(app) as client:
        yield SimpleNamespace(
            app=app,
            client=client,
            session=session,
            exec_result=exec_result,
        )


def test_list_supports_provider_filter_and_keeps_deleted_at_with_name(monkeypatch, env):
    captured = {}

    async def fake_paginated_by_query(**kwargs):
        captured.update(kwargs)
        return PaginatedList(
            items=[],
            pagination=Pagination(page=1, perPage=10, total=0, totalPage=0),
        )

    monkeypatch.setattr(CloudCredential, "paginated_by_query", fake_paginated_by_query)

    response = env.client.get("/v2/cloud-credentials?provider=Shuihua&name=shuihua-dev")

    assert response.status_code == 200, response.text
    assert captured["fields"] == {
        "deleted_at": None,
        "name": "shuihua-dev",
        "provider": ClusterProvider.Shuihua,
    }


def test_get_blocks_shared_cluster_tenant(monkeypatch, env):
    cred = _credential(cred_id=20, name="org-a-cred", owner_principal_id=101)
    monkeypatch.setattr(CloudCredential, "one_by_id", AsyncMock(return_value=cred))

    # Another org granted access to a cluster must not see Org A's credential.
    env.app.dependency_overrides[get_tenant_context] = lambda: _context(
        principal_id=202,
        org_role=OrgRole.OWNER,
        accessible_cluster_ids={1},
    )
    denied = env.client.get("/v2/cloud-credentials/20")
    assert denied.status_code == 404
    assert "org-a-cred" not in denied.text


@pytest.mark.parametrize("secret_value", ["omitted", None, "", "   "])
def test_update_preserves_stored_secret_when_blank_or_omitted(
    monkeypatch, env, secret_value
):
    cred = _credential(cred_id=20, name="do-prod", owner_principal_id=101)
    captured_sources = []

    async def fake_update(self, session, source):
        captured_sources.append(source)
        if isinstance(source, dict):
            for key, val in source.items():
                setattr(self, key, val)
        else:
            for key in source.model_fields_set:
                setattr(self, key, getattr(source, key))

    monkeypatch.setattr(CloudCredential, "one_by_id", AsyncMock(return_value=cred))
    monkeypatch.setattr(CloudCredential, "update", fake_update)

    payload = {"name": "do-prod-renamed", "description": "updated"}
    if secret_value != "omitted":
        payload["secret"] = secret_value

    response = env.client.put("/v2/cloud-credentials/20", json=payload)

    assert response.status_code == 200, response.text
    assert cred.secret == "private-cloud-secret"
    assert cred.name == "do-prod-renamed"
    assert "private-cloud-secret" not in response.text
    assert len(captured_sources) == 1
    if secret_value != "omitted":
        assert isinstance(captured_sources[0], dict)
        assert "secret" not in captured_sources[0]


def test_delete_blocks_when_in_use_and_identifies_referencing_clusters(
    monkeypatch, env
):
    cred = _credential(cred_id=20, name="do-prod", owner_principal_id=101)
    delete_spy = AsyncMock()
    monkeypatch.setattr(CloudCredential, "one_by_id", AsyncMock(return_value=cred))
    monkeypatch.setattr(CloudCredential, "delete", delete_spy)
    env.exec_result.all.return_value = [
        (1, "cluster-a", 101),
        (2, "cluster-b", 101),
    ]

    response = env.client.delete("/v2/cloud-credentials/20")

    assert response.status_code == 409, response.text
    body = response.json()
    assert "cluster-a" in body["message"]
    assert "cluster-b" in body["message"]
    assert body["details"] == {
        "clusters": [
            {"id": 1, "name": "cluster-a"},
            {"id": 2, "name": "cluster-b"},
        ]
    }
    delete_spy.assert_not_awaited()


def test_delete_truncates_many_referencing_clusters_in_message(monkeypatch, env):
    cred = _credential(cred_id=20, name="do-prod", owner_principal_id=101)
    delete_spy = AsyncMock()
    monkeypatch.setattr(CloudCredential, "one_by_id", AsyncMock(return_value=cred))
    monkeypatch.setattr(CloudCredential, "delete", delete_spy)
    env.exec_result.all.return_value = [
        (idx, f"cluster-{idx}", 101) for idx in range(1, 8)
    ]

    response = env.client.delete("/v2/cloud-credentials/20")

    assert response.status_code == 409
    body = response.json()
    assert "(and 2 more)" in body["message"]
    assert len(body["details"]["clusters"]) == 7
    delete_spy.assert_not_awaited()


def test_delete_does_not_leak_foreign_cluster_names(monkeypatch, env):
    cred = _credential(cred_id=20, name="do-prod", owner_principal_id=101)
    delete_spy = AsyncMock()
    monkeypatch.setattr(CloudCredential, "one_by_id", AsyncMock(return_value=cred))
    monkeypatch.setattr(CloudCredential, "delete", delete_spy)
    env.exec_result.all.return_value = [(99, "secret-other-org-cluster", 202)]

    response = env.client.delete("/v2/cloud-credentials/20")

    assert response.status_code == 409
    assert "secret-other-org-cluster" not in response.text
    assert "details" not in response.json()
    delete_spy.assert_not_awaited()


def test_delete_converts_concurrent_integrity_error_to_conflict(monkeypatch, env):
    cred = _credential(cred_id=20, name="do-prod", owner_principal_id=101)
    monkeypatch.setattr(CloudCredential, "one_by_id", AsyncMock(return_value=cred))
    monkeypatch.setattr(
        CloudCredential,
        "delete",
        AsyncMock(side_effect=IntegrityError("DELETE", {}, Exception("fk"))),
    )
    first_result = MagicMock()
    first_result.all.return_value = []
    second_result = MagicMock()
    second_result.all.return_value = [(7, "raced-cluster", 101)]
    env.session.exec = AsyncMock(side_effect=[first_result, second_result])

    response = env.client.delete("/v2/cloud-credentials/20")

    assert response.status_code == 409, response.text
    assert "raced-cluster" in response.json()["message"]
    assert response.json()["details"] == {
        "clusters": [{"id": 7, "name": "raced-cluster"}]
    }


def test_delete_succeeds_when_unused(monkeypatch, env):
    cred = _credential(cred_id=20, name="do-prod", owner_principal_id=101)
    delete_spy = AsyncMock()
    monkeypatch.setattr(CloudCredential, "one_by_id", AsyncMock(return_value=cred))
    monkeypatch.setattr(CloudCredential, "delete", delete_spy)
    env.exec_result.all.return_value = []

    response = env.client.delete("/v2/cloud-credentials/20")

    assert response.status_code == 200, response.text
    delete_spy.assert_awaited_once_with(session=env.session)


def test_delete_rejects_unauthorized_caller_before_checking_clusters(monkeypatch, env):
    cred = _credential(cred_id=20, name="do-prod", owner_principal_id=101)
    delete_spy = AsyncMock()
    monkeypatch.setattr(CloudCredential, "one_by_id", AsyncMock(return_value=cred))
    monkeypatch.setattr(CloudCredential, "delete", delete_spy)
    env.exec_result.all.return_value = [(1, "sensitive-cluster", 101)]
    env.app.dependency_overrides[get_tenant_context] = lambda: _context(
        principal_id=101,
        org_role=OrgRole.MEMBER,
    )

    response = env.client.delete("/v2/cloud-credentials/20")

    assert response.status_code == 403
    assert "sensitive-cluster" not in response.text
    env.session.exec.assert_not_awaited()
    delete_spy.assert_not_awaited()
