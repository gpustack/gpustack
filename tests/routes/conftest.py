from unittest.mock import AsyncMock

from fastapi import FastAPI
import pytest

from gpustack.api.exceptions import register_handlers
from gpustack.routes import mcp_servers
from gpustack.routes.routes import management_router


@pytest.fixture(autouse=True)
def _upstream_resolution_stub(monkeypatch):
    """Registering an MCP server resolves its host against the connect policy.

    Tests have no network, so every create and endpoint change sees "not
    refused" unless a test replaces the stub to exercise a refusal.
    """
    monkeypatch.setattr(
        mcp_servers, "registration_refusal", AsyncMock(return_value=None)
    )


@pytest.fixture(scope="session")
def management_app():
    app = FastAPI()
    register_handlers(app)
    app.include_router(management_router)
    return app
