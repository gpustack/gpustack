"""Cloud credential delete-in-use validation, secret preservation, and filters."""

from contextlib import asynccontextmanager
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import IntegrityError

from gpustack.api.exceptions import register_handlers
from gpustack.api.tenant import TenantContext, get_tenant_context
from gpustack.routes import cloud_credentials
from gpustack.routes.proxy import process_headers
from gpustack.schemas.clusters import (
    CloudCredential,
    CloudCredentialUpdate,
    ClusterProvider,
)
from gpustack.schemas.common import PaginatedList, Pagination
from gpustack.schemas.principals import OrgRole, PrincipalType
from gpustack.server.db import get_session


def _context(
    *,
    admin: bool = False,
    principal_id: int | None = 101,
    org_role: OrgRole | None = OrgRole.OWNER,
    accessible_cluster_ids: set[int] | None = None,
    current_is_personal_scope: bool = False,
) -> TenantContext:
    return TenantContext(
        user=SimpleNamespace(id=11, kind=PrincipalType.USER),
        is_platform_admin=admin,
        current_principal_id=principal_id,
        org_role=org_role,
        accessible_cluster_ids=accessible_cluster_ids or set(),
        current_is_personal_scope=current_is_personal_scope,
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


def _count_result(total_refs: int, visible_total: int) -> MagicMock:
    result = MagicMock()
    result.one.return_value = (total_refs, visible_total)
    return result


def _rows_result(rows: list[tuple[int, str]]) -> MagicMock:
    result = MagicMock()
    result.all.return_value = rows
    return result


@pytest.fixture
def env(monkeypatch):
    session = AsyncMock()
    session.exec = AsyncMock(return_value=_count_result(0, 0))
    session.rollback = AsyncMock()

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
    assert isinstance(captured_sources[0], CloudCredentialUpdate)
    assert "secret" not in captured_sources[0].model_fields_set


def test_delete_blocks_when_in_use_and_identifies_referencing_clusters(
    monkeypatch, env
):
    cred = _credential(cred_id=20, name="do-prod", owner_principal_id=101)
    delete_spy = AsyncMock()
    monkeypatch.setattr(CloudCredential, "one_by_id", AsyncMock(return_value=cred))
    monkeypatch.setattr(CloudCredential, "delete", delete_spy)
    env.session.exec = AsyncMock(
        side_effect=[
            _count_result(2, 2),
            _rows_result([(1, "cluster-a"), (2, "cluster-b")]),
        ]
    )

    response = env.client.delete("/v2/cloud-credentials/20")

    assert response.status_code == 409, response.text
    body = response.json()
    assert "cluster-a" in body["message"]
    assert "cluster-b" in body["message"]
    assert body["details"] == {
        "clusters": [
            {"id": 1, "name": "cluster-a"},
            {"id": 2, "name": "cluster-b"},
        ],
        "total": 2,
    }
    delete_spy.assert_not_awaited()


def test_delete_bounds_preview_query_and_caps_details_payload(monkeypatch, env):
    cred = _credential(cred_id=20, name="do-prod", owner_principal_id=101)
    delete_spy = AsyncMock()
    monkeypatch.setattr(CloudCredential, "one_by_id", AsyncMock(return_value=cred))
    monkeypatch.setattr(CloudCredential, "delete", delete_spy)
    env.session.exec = AsyncMock(
        side_effect=[
            _count_result(7, 7),
            _rows_result([(idx, f"cluster-{idx}") for idx in range(1, 6)]),
        ]
    )

    response = env.client.delete("/v2/cloud-credentials/20")

    assert response.status_code == 409
    body = response.json()
    assert "(and 2 more)" in body["message"]
    assert len(body["details"]["clusters"]) == 5
    assert body["details"]["total"] == 7
    preview_stmt = env.session.exec.call_args_list[1].args[0]
    compiled = str(
        preview_stmt.compile(
            dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True}
        )
    )
    assert "LIMIT 5" in compiled
    delete_spy.assert_not_awaited()


def test_delete_does_not_leak_foreign_cluster_names(monkeypatch, env):
    cred = _credential(cred_id=20, name="do-prod", owner_principal_id=101)
    delete_spy = AsyncMock()
    monkeypatch.setattr(CloudCredential, "one_by_id", AsyncMock(return_value=cred))
    monkeypatch.setattr(CloudCredential, "delete", delete_spy)
    # One active reference exists, but zero belong to the credential's owner.
    env.session.exec = AsyncMock(return_value=_count_result(1, 0))

    response = env.client.delete("/v2/cloud-credentials/20")

    assert response.status_code == 409
    assert "details" not in response.json()
    env.session.exec.assert_awaited_once()
    delete_spy.assert_not_awaited()


def test_delete_rolls_back_before_requerying_on_concurrent_integrity_error(
    monkeypatch, env
):
    cred = _credential(cred_id=20, name="do-prod", owner_principal_id=101)
    monkeypatch.setattr(CloudCredential, "one_by_id", AsyncMock(return_value=cred))
    monkeypatch.setattr(
        CloudCredential,
        "delete",
        AsyncMock(side_effect=IntegrityError("DELETE", {}, Exception("fk"))),
    )
    events: list[str] = []
    exec_results = iter(
        [
            _count_result(0, 0),
            _count_result(1, 1),
            _rows_result([(7, "raced-cluster")]),
        ]
    )

    async def tracked_exec(*args, **kwargs):
        events.append("exec")
        return next(exec_results)

    async def tracked_rollback():
        events.append("rollback")

    env.session.exec = AsyncMock(side_effect=tracked_exec)
    env.session.rollback = AsyncMock(side_effect=tracked_rollback)

    response = env.client.delete("/v2/cloud-credentials/20")

    assert response.status_code == 409, response.text
    assert events == ["exec", "rollback", "exec", "exec"]
    assert "raced-cluster" in response.json()["message"]
    assert response.json()["details"] == {
        "clusters": [{"id": 7, "name": "raced-cluster"}],
        "total": 1,
    }


def test_delete_succeeds_when_unused(monkeypatch, env):
    cred = _credential(cred_id=20, name="do-prod", owner_principal_id=101)
    delete_spy = AsyncMock()
    monkeypatch.setattr(CloudCredential, "one_by_id", AsyncMock(return_value=cred))
    monkeypatch.setattr(CloudCredential, "delete", delete_spy)
    env.session.exec = AsyncMock(return_value=_count_result(0, 0))

    response = env.client.delete("/v2/cloud-credentials/20")

    assert response.status_code == 200, response.text
    env.session.exec.assert_awaited_once()
    delete_spy.assert_awaited_once_with(session=env.session)


def test_delete_rejects_unauthorized_caller_before_checking_clusters(monkeypatch, env):
    cred = _credential(cred_id=20, name="do-prod", owner_principal_id=101)
    delete_spy = AsyncMock()
    monkeypatch.setattr(CloudCredential, "one_by_id", AsyncMock(return_value=cred))
    monkeypatch.setattr(CloudCredential, "delete", delete_spy)
    env.app.dependency_overrides[get_tenant_context] = lambda: _context(
        principal_id=101,
        org_role=OrgRole.MEMBER,
    )

    response = env.client.delete("/v2/cloud-credentials/20")

    assert response.status_code == 403
    env.session.exec.assert_not_awaited()
    delete_spy.assert_not_awaited()


@pytest.mark.parametrize(
    "ctx_kwargs,cred_owner,expected_status",
    [
        ({"principal_id": 101, "org_role": OrgRole.MEMBER}, 101, 403),
        (
            {
                "principal_id": 11,
                "org_role": None,
                "current_is_personal_scope": True,
            },
            11,
            403,
        ),
        (
            {
                "principal_id": 11,
                "org_role": None,
                "current_is_personal_scope": True,
            },
            101,
            404,
        ),
        ({"principal_id": 202, "org_role": OrgRole.OWNER}, 101, 404),
    ],
    ids=[
        "same_org_member",
        "personal_scope_self_owned",
        "personal_scope_org_owned",
        "foreign_org_owner",
    ],
)
def test_provider_proxy_denies_unauthorized_callers(
    monkeypatch, env, ctx_kwargs, cred_owner, expected_status
):
    cred = _credential(cred_id=20, name="do-prod", owner_principal_id=cred_owner)
    proxy_spy = AsyncMock()
    monkeypatch.setattr(CloudCredential, "one_by_id", AsyncMock(return_value=cred))
    monkeypatch.setattr(cloud_credentials, "proxy_to", proxy_spy)
    env.app.dependency_overrides[get_tenant_context] = lambda: _context(**ctx_kwargs)

    response = env.client.get("/v2/cloud-credentials/20/provider-proxy/v2/account")

    assert response.status_code == expected_status
    proxy_spy.assert_not_awaited()


def test_provider_proxy_rejects_soft_deleted_credential(monkeypatch, env):
    cred = _credential(cred_id=20, name="do-prod", owner_principal_id=101)
    cred.deleted_at = datetime(2026, 1, 2, tzinfo=timezone.utc)
    proxy_spy = AsyncMock()
    monkeypatch.setattr(CloudCredential, "one_by_id", AsyncMock(return_value=cred))
    monkeypatch.setattr(cloud_credentials, "proxy_to", proxy_spy)

    response = env.client.get("/v2/cloud-credentials/20/provider-proxy/v2/account")

    assert response.status_code == 404
    proxy_spy.assert_not_awaited()


@pytest.mark.parametrize(
    "ctx_kwargs",
    [
        {"principal_id": 101, "org_role": OrgRole.OWNER},
        {"admin": True, "principal_id": None, "org_role": None},
        {"admin": True, "principal_id": 101, "org_role": None},
    ],
    ids=["org_owner", "platform_admin_all", "platform_admin_act_as"],
)
def test_provider_proxy_allows_owner_and_admin_and_strips_caller_credentials(
    monkeypatch, env, ctx_kwargs
):
    cred = _credential(
        cred_id=20,
        name="do-prod",
        owner_principal_id=101,
        secret="provider-bearer-secret",
    )
    captured = {}

    async def fake_proxy_to(request, url, header_func=None):
        headers = process_headers(request.headers)
        if header_func is not None:
            headers = header_func(headers)
        captured["url"] = url
        captured["headers"] = headers
        return JSONResponse(status_code=200, content={"ok": True})

    monkeypatch.setattr(CloudCredential, "one_by_id", AsyncMock(return_value=cred))
    monkeypatch.setattr(cloud_credentials, "proxy_to", fake_proxy_to)
    env.app.dependency_overrides[get_tenant_context] = lambda: _context(**ctx_kwargs)

    response = env.client.get(
        "/v2/cloud-credentials/20/provider-proxy/v2/account?page=1",
        headers={
            "Authorization": "Bearer caller-gpustack-token",
            "X-API-Key": "caller-api-key",
            "Proxy-Authorization": "Basic caller-proxy-auth",
            "X-Forwarded-Authorization": "Bearer forwarded-token",
            "X-Forwarded-Cookie": "session=caller-cookie",
            "Accept": "application/json",
        },
    )

    assert response.status_code == 200, response.text
    assert captured["url"] == "https://api.digitalocean.com/v2/account?page=1"
    auth_headers = [
        (k, v) for k, v in captured["headers"].items() if k.lower() == "authorization"
    ]
    assert auth_headers == [("Authorization", "Bearer provider-bearer-secret")]
    lower_keys = {k.lower() for k in captured["headers"]}
    assert "x-api-key" not in lower_keys
    assert "proxy-authorization" not in lower_keys
    assert "cookie" not in lower_keys
    assert captured["headers"].get("accept") == "application/json"
