"""Provider and route management reject cluster and worker credentials."""

from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from gpustack.api.auth import get_current_user
from gpustack.api.exceptions import register_handlers
from gpustack.api.tenant import TenantContext, get_tenant_context
from gpustack.routes import benchmarks, model_provider, model_routes, models
from gpustack.routes.routes import management_router
from gpustack.schemas.models import Model
from gpustack.schemas.principals import OrgRole, PrincipalType
from gpustack.server.db import get_session

MANAGEMENT_ROUTERS = [
    (model_provider.router, "/v2/model-providers"),
    (model_routes.router, "/v2/model-routes"),
    (model_routes.target_router, "/v2/model-route-targets"),
]
MANAGEMENT_REQUESTS = [
    (method, prefix + route.path.replace("{id}", "2"))
    for router, prefix in MANAGEMENT_ROUTERS
    for route in router.routes
    for method in sorted(route.methods)
] + [("GET", prefix + "?watch=true") for _, prefix in MANAGEMENT_ROUTERS]


def _context(kind):
    user = SimpleNamespace(
        id=None if kind == "server" else 7,
        name="system/worker/test",
        kind=(
            PrincipalType.SYSTEM
            if kind in ("cluster", "worker", "server")
            else PrincipalType.USER
        ),
        is_admin=kind == "admin",
        worker=SimpleNamespace(id=11, cluster_id=1) if kind == "worker" else None,
        cluster=SimpleNamespace(id=1) if kind == "cluster" else None,
    )
    return TenantContext(
        user=user,
        is_platform_admin=kind == "admin",
        current_principal_id=10 if kind in ("owner", "member") else None,
        org_role=(
            OrgRole.OWNER
            if kind == "owner"
            else OrgRole.MEMBER if kind == "member" else None
        ),
        scoped_cluster_id=1 if kind in ("cluster", "worker") else None,
        scoped_cluster_owner_id=10 if kind in ("cluster", "worker") else None,
    )


@pytest.fixture(scope="module")
def management_app():
    app = FastAPI()
    register_handlers(app)
    # Exercise the production management gate and route-level role checks.
    app.include_router(management_router)
    return app


@pytest.fixture
def management_api(management_app, monkeypatch):
    session = AsyncMock()
    lookup = AsyncMock(return_value=None)
    for model in (
        model_provider.ModelProvider,
        model_routes.ModelRoute,
        model_routes.ModelRouteTarget,
        benchmarks.Benchmark,
    ):
        monkeypatch.setattr(model, "one_by_id", lookup)

    @asynccontextmanager
    async def open_session():
        yield session

    monkeypatch.setattr(model_provider, "async_session", open_session)
    monkeypatch.setattr(model_routes, "async_session", open_session)
    management_app.dependency_overrides[get_session] = lambda: session
    yield SimpleNamespace(app=management_app, lookup=lookup, session=session)
    management_app.dependency_overrides.clear()


def _authenticate(api, kind):
    ctx = _context(kind)
    api.app.dependency_overrides[get_current_user] = lambda: ctx.user
    api.app.dependency_overrides[get_tenant_context] = lambda: ctx


@pytest.mark.parametrize("kind", ["cluster", "worker"])
@pytest.mark.parametrize("method,path", MANAGEMENT_REQUESTS)
def test_service_accounts_cannot_reach_management_handlers(
    management_api, kind, method, path
):
    _authenticate(management_api, kind)
    with TestClient(management_api.app) as client:
        response = client.request(method, path, json={})
    assert response.status_code == 403
    management_api.lookup.assert_not_awaited()
    management_api.session.exec.assert_not_awaited()
    management_api.session.commit.assert_not_awaited()


@pytest.mark.parametrize("kind", ["owner", "admin", "server", "member"])
@pytest.mark.parametrize("prefix", [prefix for _, prefix in MANAGEMENT_ROUTERS])
def test_management_permissions_preserve_user_roles_and_platform_token(
    management_api, kind, prefix
):
    _authenticate(management_api, kind)
    with TestClient(management_api.app) as client:
        response = client.delete(f"{prefix}/2")
    if kind == "member":
        assert response.status_code == 403
        management_api.lookup.assert_not_awaited()
    else:
        # The allowed caller reaches the resource lookup and its missing-row check.
        assert response.status_code == 404
        management_api.lookup.assert_awaited_once()


@pytest.mark.parametrize("kind", ["worker", "cluster", "server"])
@pytest.mark.parametrize(
    "method,suffix,payload",
    [("PATCH", "state", {}), ("POST", "metrics", {}), ("POST", "results", [])],
)
def test_runtime_callbacks_still_admit_service_accounts(
    management_api, kind, method, suffix, payload
):
    _authenticate(management_api, kind)
    with TestClient(management_api.app) as client:
        response = client.request(method, f"/v2/benchmarks/2/{suffix}", json=payload)
    assert response.status_code == 404
    management_api.lookup.assert_awaited_once()


@pytest.mark.parametrize("kind,expected", [("owner", 200), ("member", 403)])
def test_create_model_audit_correlates_request(
    management_api, monkeypatch, caplog, kind, expected
):
    _authenticate(management_api, kind)
    now = datetime.now(timezone.utc)
    saved = Model(
        id=42,
        name="audit-fixture",
        source="huggingface",
        huggingface_repo_id="org/model",
        backend="vLLM",
        cluster_id=2,
        owner_principal_id=10,
        created_at=now,
        updated_at=now,
    )
    monkeypatch.setattr(
        models, "_resolve_target_org", AsyncMock(return_value=(10, None))
    )
    monkeypatch.setattr(models, "_check_model_create", AsyncMock())
    monkeypatch.setattr(models, "assert_cluster_belongs_to_org", AsyncMock())
    persist = AsyncMock(return_value=saved)
    monkeypatch.setattr(models, "_persist_model_create", persist)
    correlation_id = "58b22218-a907-423b-b323-a7d6478bf731"
    caplog.set_level(logging.INFO, logger="gpustack.api.management_audit")
    with TestClient(management_api.app) as client:
        response = client.post(
            "/v2/models",
            json={
                "name": "audit-fixture",
                "source": "huggingface",
                "huggingface_repo_id": "org/model",
                "backend": "vLLM",
                "cluster_id": 2,
                "env": {"TOKEN": "fixture-secret"},
            },
            headers={
                "X-GPUStack-Source": "assistant",
                "X-GPUStack-Correlation-Id": correlation_id,
                "X-GPUStack-Actor-Id": "999",
            },
        )
    assert response.status_code == expected
    events = [
        json.loads(record.getMessage())
        for record in caplog.records
        if record.name == "gpustack.api.management_audit"
    ]
    if kind == "member":
        persist.assert_not_awaited()
        management_api.session.commit.assert_not_awaited()
        assert events == []
        return

    management_api.session.commit.assert_awaited_once()
    assert [event["client_correlation_id"] for event in events] == [correlation_id]
    event = events[0]
    assert event["actor_id"] == 7
    assert event["tenant_id"] == 10
    assert event["client_source"] == "assistant"
    assert event["action"] == "model.create"
    assert event["resource_id"] == response.json()["id"] == 42
    assert len(response.json()["configuration_fingerprint"]) == 64
    assert event["result"] == "committed"
    assert event["config"]["cluster_id"] == 2
    assert "fixture-secret" not in caplog.text

    # Logging failure cannot turn a committed create into a retryable response.
    management_api.session.commit.reset_mock()
    with (
        patch.object(
            logging.getLogger("gpustack.api.management_audit"),
            "info",
            side_effect=OSError("logging sink unavailable"),
        ),
        TestClient(management_api.app) as client,
    ):
        response = client.post(
            "/v2/models",
            json={
                "name": "audit-fixture",
                "source": "huggingface",
                "huggingface_repo_id": "org/model",
                "backend": "vLLM",
                "cluster_id": 2,
            },
        )
    assert response.status_code == 200
    management_api.session.commit.assert_awaited_once()
    management_api.session.rollback.assert_not_awaited()


@pytest.mark.parametrize(
    "change", ["replicas", "worker_selector", "status", "empty_updated_at"]
)
def test_scale_checks_locked_configuration(management_api, monkeypatch, change):
    _authenticate(management_api, "owner")
    now = datetime.now(timezone.utc)
    payload = dict(
        name="qwen",
        source="huggingface",
        huggingface_repo_id="org/model",
    )
    model = Model(
        **payload,
        id=42,
        replicas=1,
        cluster_id=2,
        owner_principal_id=10,
        created_at=now,
        updated_at=now,
    )
    monkeypatch.setattr(Model, "one_by_id", AsyncMock(return_value=model))
    monkeypatch.setattr(models, "model_members_stale", AsyncMock(return_value=False))
    monkeypatch.setattr(models, "pd_revision_status", AsyncMock(return_value=None))
    lock = AsyncMock(return_value=model)
    monkeypatch.setattr(models, "lock_model", lock)

    async def apply_scale(session, ctx, model, model_in, **kwargs):
        model.replicas = model_in.replicas
        return model

    save = AsyncMock(side_effect=apply_scale)
    monkeypatch.setattr(models, "save_model_update", save)
    with TestClient(management_api.app) as client:
        fingerprint = client.get("/v2/models/42").json()["configuration_fingerprint"]
        headers = {"X-GPUStack-Expected-Configuration-Fingerprint": fingerprint}
        if change == "empty_updated_at":
            headers["X-GPUStack-Expected-Updated-At"] = ""
        elif change == "replicas":
            model.replicas = 3
        elif change == "worker_selector":
            model.worker_selector = {"pool": "moved"}
        else:
            model.ready_replicas = 1
            model.updated_at = datetime.now(timezone.utc)
        response = client.put(
            "/v2/models/42",
            json={**payload, "replicas": 0},
            headers=headers,
        )
        if change == "status":
            latest = client.get("/v2/models/42").json()
    lock.assert_awaited_once()
    if change == "status":
        assert response.status_code == 200
        assert latest["replicas"] == 0
        assert latest["configuration_fingerprint"] != fingerprint
        assert (
            response.json()["configuration_fingerprint"]
            == latest["configuration_fingerprint"]
        )
        save.assert_awaited_once()
    else:
        assert response.status_code == 409
        if change != "empty_updated_at":
            assert response.json()["details"]["code"] == "model_configuration_changed"
        save.assert_not_awaited()
        management_api.session.commit.assert_not_awaited()
