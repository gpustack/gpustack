from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.testclient import TestClient

from gpustack.config.config import Config


def test_a_guarded_edit_passes_the_preflight_by_default():
    """The UI names the version it edits in a header of its own. The default list
    of headers has to let it through, or every save from another origin fails."""
    app = FastAPI()
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["https://ui.example.com"],
        allow_methods=["PUT"],
        allow_headers=Config.model_fields["allow_headers"].default,
    )

    response = TestClient(app).options(
        "/v2/models/1",
        headers={
            "Origin": "https://ui.example.com",
            "Access-Control-Request-Method": "PUT",
            "Access-Control-Request-Headers": (
                "content-type,x-gpustack-expected-updated-at"
            ),
        },
    )

    assert response.status_code == 200, response.text
