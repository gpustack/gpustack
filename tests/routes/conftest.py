from fastapi import FastAPI
import pytest

from gpustack.api.exceptions import register_handlers
from gpustack.routes.routes import management_router


@pytest.fixture(scope="session")
def management_app():
    app = FastAPI()
    register_handlers(app)
    app.include_router(management_router)
    return app
