import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest
from sqlalchemy.exc import SQLAlchemyError

from gpustack.api.auth import get_current_user
from gpustack.api.exceptions import register_handlers
from gpustack.api.tenant import TenantContext, get_tenant_context
from gpustack.observability.log_query import SystemLogEntry, SystemLogResponse
from gpustack.routes import system_diagnostics
from gpustack.routes.routes import management_router
from gpustack.schemas.models import ModelInstanceStateEnum
from gpustack.schemas.principals import OrgRole, PrincipalType
from gpustack.schemas.workers import WorkerStateEnum
from gpustack.server.db import get_session


@pytest.fixture
def api(monkeypatch, config):
    app = FastAPI()
    register_handlers(app)
    app.include_router(management_router)
    user = SimpleNamespace(id=1, is_admin=True, kind=PrincipalType.USER)
    context = TenantContext(
        user=user, is_platform_admin=True, current_principal_id=None, org_role=None
    )
    session = AsyncMock()
    cfg = config.model_copy(
        update={
            "log_query_url": None,
            "log_otlp_endpoint": None,
            "disable_tracing": True,
        }
    )
    app.dependency_overrides[get_current_user] = lambda: user
    app.dependency_overrides[get_tenant_context] = lambda: context
    app.dependency_overrides[get_session] = lambda: session
    monkeypatch.setattr(system_diagnostics, "get_global_config", lambda: cfg)
    return SimpleNamespace(app=app, user=user, ctx=context, session=session, cfg=cfg)


@pytest.mark.parametrize("endpoint", ["health", "logs"])
@pytest.mark.parametrize("role", [None, OrgRole.OWNER])
def test_system_diagnostics_require_platform_admin(api, endpoint, role):
    api.user.is_admin = False
    api.ctx.is_platform_admin = False
    api.ctx.org_role = role
    api.ctx.current_principal_id = 2 if role else 1
    with TestClient(api.app) as client:
        response = client.get(f"/v2/system/{endpoint}")
    assert response.status_code == 403
    api.session.execute.assert_not_awaited()


@pytest.mark.parametrize("endpoint", ["health", "logs"])
def test_system_diagnostics_also_check_platform_context(api, endpoint):
    api.ctx.is_platform_admin = False
    with TestClient(api.app) as client:
        response = client.get(f"/v2/system/{endpoint}")
    assert response.status_code == 403
    api.session.execute.assert_not_awaited()


def test_platform_admin_health_has_bounded_db_and_bus_snapshot(api, monkeypatch):
    full_queue = asyncio.Queue(maxsize=1)
    full_queue.put_nowait(object())
    empty_queue = asyncio.Queue(maxsize=4)
    monkeypatch.setattr(
        system_diagnostics,
        "event_bus",
        SimpleNamespace(
            subscribers={
                "workers": [
                    SimpleNamespace(queue=full_queue),
                    SimpleNamespace(queue=empty_queue),
                ]
            }
        ),
    )
    worker_state = WorkerStateEnum
    instance_state = ModelInstanceStateEnum
    api.session.exec.side_effect = [
        [(worker_state.READY, False, 4), (worker_state.UNREACHABLE, True, 2)],
        [
            (
                5,
                "worker-a",
                3,
                worker_state.UNREACHABLE,
                "password=sample-secret " + "x" * 400,
                True,
            )
        ],
        Mock(
            **{
                "all.return_value": [
                    (instance_state.RUNNING, 7),
                    (instance_state.ERROR, 1),
                    (instance_state.STARTING, 2),
                    (instance_state.PENDING, 3),
                ]
            }
        ),
        [(8, "instance-a", 1, 5, instance_state.ERROR, 3, "Failed to start")],
    ]
    with TestClient(api.app) as client:
        response = client.get("/v2/system/health")
    assert response.status_code == 200
    data = response.json()
    assert data["database"]["ok"] is True
    assert data["database"]["latency_ms"] >= 0
    assert str(api.session.execute.await_args.args[0]) == "SELECT 1"
    assert data["event_bus"] == {
        "subscriber_count": 2,
        "queue_depth": 1,
        "max_saturation_ratio": 1.0,
        "full_queues": 1,
    }
    assert data["workers"]["total"] == 6
    assert data["workers"]["ready"] == 4
    assert data["workers"]["unreachable"] == 2
    (worker,) = data["workers"]["unhealthy_workers"]
    assert worker["cluster_id"] == 3
    assert len(worker["state_message"]) == 300
    assert "sample-secret" not in response.text
    assert data["model_instances"]["total"] == 13
    assert data["model_instances"]["starting"] == 2
    (instance,) = data["model_instances"]["unhealthy_instances"]
    assert instance["restart_count"] == 3
    assert instance["state"] == "error"
    for index in (1, 3):
        assert (
            api.session.exec.await_args_list[index].args[0].compile().params["param_1"]
            == 20
        )
    assert data["logging"]["log_export_enabled"] is False
    assert data["logging"]["log_query_configured"] is False
    assert data["tracing"] == {
        "tracing_enabled": False,
        "trace_query_configured": False,
    }


@pytest.mark.parametrize(
    "error", [SQLAlchemyError, TimeoutError, ConnectionRefusedError]
)
def test_platform_admin_health_sanitizes_database_failure(api, monkeypatch, error):
    monkeypatch.setattr(system_diagnostics, "event_bus", None)
    api.session.execute.side_effect = error("postgresql://private:secret@database")
    with TestClient(api.app) as client:
        response = client.get("/v2/system/health")
    assert response.status_code == 200
    data = response.json()
    assert data["database"]["ok"] is False
    assert data["database"]["error"] == "Database probe failed"
    assert data["event_bus"]["subscriber_count"] == 0
    assert data["workers"] is None
    assert data["model_instances"] is None
    assert "postgresql://" not in response.text
    api.session.exec.assert_not_awaited()


@pytest.mark.parametrize("error", [TimeoutError, ConnectionResetError])
def test_health_degrades_on_disconnected_database_during_reads(api, error):
    api.session.exec.side_effect = error("private connection details")
    with TestClient(api.app) as client:
        response = client.get("/v2/system/health")
    assert response.status_code == 200
    assert response.json()["database"]["error"] == "Database health reads failed"
    assert "private" not in response.text


def test_platform_admin_logs_degrade_when_unconfigured(api):
    with TestClient(api.app) as client:
        response = client.get("/v2/system/logs")
    assert response.status_code == 200
    data = response.json()
    assert data["available"] is False
    assert data["reason"] == "log_query_not_configured"
    assert "GPUSTACK_LOG_QUERY_URL" in data["hint"]
    assert data["entries"] == []


def test_platform_admin_logs_forward_filters_and_return_entries(api, monkeypatch):
    api.cfg.log_query_url = "http://loki"
    query = AsyncMock(
        return_value=SystemLogResponse(
            available=True,
            entries=[
                SystemLogEntry(
                    timestamp_ns=1,
                    timestamp="1970-01-01T00:00:00Z",
                    service="higress",
                    message="Request failed",
                    severity="ERROR",
                    attributes={"request_id": "abc"},
                )
            ],
            window="15m",
        )
    )
    monkeypatch.setattr(system_diagnostics, "query_system_logs", query)
    with TestClient(api.app) as client:
        response = client.get(
            "/v2/system/logs",
            params={"service": "higress", "severity": "ERROR", "request_id": "abc"},
        )
    assert response.status_code == 200
    cfg, filters = query.await_args.args
    assert cfg.get_log_query_url() == "http://loki"
    assert filters.service == "higress"
    assert filters.severity == "ERROR"
    assert filters.request_id == "abc"
    data = response.json()
    assert data["available"] is True
    assert data["entries"][0]["message"] == "Request failed"
    assert data["entries"][0]["attributes"] == {"request_id": "abc"}


def test_logs_reject_invalid_range_before_querying_loki(api):
    with TestClient(api.app) as client:
        response = client.get("/v2/system/logs", params={"window": "25h"})
    assert response.status_code == 400
