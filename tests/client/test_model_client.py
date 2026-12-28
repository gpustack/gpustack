import json
from unittest.mock import MagicMock

import httpx
import pytest

from gpustack.client.generated_model_client import ModelClient
from gpustack.schemas.models import ModelUpdate


@pytest.mark.parametrize("fields", [{}, {"backend": None}, {"backend": "SGLang"}])
def test_model_update_preserves_backend_field_presence(fields):
    payload = {"name": "demo", "source": "local_path", "local_path": "/models/demo"}
    transport = MagicMock()
    put = transport.get_httpx_client.return_value.put
    put.return_value = httpx.Response(
        200,
        json={
            **payload,
            "id": 1,
            "created_at": "2026-01-01T00:00:00Z",
            "updated_at": "2026-01-01T00:00:00Z",
        },
    )

    update = ModelUpdate(**payload, replicas=2, **fields)
    update.worker_selector["zone"] = "west"
    ModelClient(transport).update(1, update)
    body = json.loads(put.call_args.kwargs["content"])
    assert body["replicas"] == 2
    assert body["worker_selector"] == {"zone": "west"}
    assert ("backend" in body) == ("backend" in fields)
    assert body.get("backend") == fields.get("backend")
