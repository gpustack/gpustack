from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from gpustack.routes import probes
from gpustack.routes.routes import api_router
from gpustack.server import db


def _client(router) -> TestClient:
    app = FastAPI()
    app.include_router(router)
    return TestClient(app)


def _set_database_reachable(monkeypatch, reachable: bool) -> None:
    readiness = Mock(check=AsyncMock(return_value=reachable))
    monkeypatch.setattr(db, "readiness", readiness)


@pytest.mark.parametrize("reachable,status_code", [(True, 200), (False, 503)])
def test_server_readiness_follows_the_database(monkeypatch, reachable, status_code):
    _set_database_reachable(monkeypatch, reachable)

    assert _client(api_router).get("/readyz").status_code == status_code


def test_server_is_not_ready_before_the_database_is_initialized(monkeypatch):
    monkeypatch.setattr(db, "readiness", None)

    assert _client(api_router).get("/readyz").status_code == 503


def test_server_liveness_ignores_the_database(monkeypatch):
    """Restarting the server does not bring its database back."""
    _set_database_reachable(monkeypatch, False)

    assert _client(api_router).get("/healthz").status_code == 200


@pytest.mark.parametrize("path", ["/healthz", "/readyz"])
def test_processes_without_a_database_are_always_ready(monkeypatch, path):
    monkeypatch.setattr(db, "readiness", None)

    assert _client(probes.router).get(path).status_code == 200
