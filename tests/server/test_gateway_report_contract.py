"""The gateway plugin's usage report, as it arrives on ``/gateway-metrics``.

The plugin reports the endpoint it saw (``request_path`` / ``request_method``)
and never an ``operation``; the server derives the operation from them. A
report stored without one is invisible to every ``operations`` filter.
"""

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from gpustack.api.auth import gateway_token_auth
from gpustack.routes import gateway_metrics
from gpustack.schemas.model_usage import OperationEnum
from gpustack.server.metrics_collector import (
    ModelUsageMetrics,
    _make_buffer_key,
    accumulate_gateway_metrics,
    gateway_details_buffer,
    gateway_metrics_buffer,
    operation_from_path,
)

# Posted by gpustack-token-usage 1.5.0 (gpustack-higress-plugins 0.5.8) for
# ``POST /v1/images/generations`` with ``{"n": 2, "size": "512x512"}``,
# captured from the plugin's host emulator. Not hand-written: the field set
# and spelling are the contract under test.
PLUGIN_IMAGE_REPORT = (
    '{"model":"flux","input_token":0,"output_token":0,"total_token":0,'
    '"input_cached_token":0,"request_count":1,"completed":true,'
    '"output_chunk_count":0,"request_content_bytes":0,'
    '"estimated_input_token":2,"started_at":1796788644760,'
    '"completed_at":1796788644760,"status_code":200,"image_count":2,'
    '"image_pixel_count":524288,"request_path":"/v1/images/generations",'
    '"request_method":"POST","model_id":7,"model_route_id":3}'
)


@pytest.fixture(autouse=True)
def clear_buffers():
    gateway_metrics_buffer.clear()
    gateway_details_buffer.clear()
    yield
    gateway_metrics_buffer.clear()
    gateway_details_buffer.clear()


@pytest.mark.asyncio
async def test_plugin_image_report_is_stored_as_image_generation():
    app = FastAPI()
    app.include_router(gateway_metrics.router)
    app.dependency_overrides[gateway_token_auth] = lambda: None

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(
            "/gateway-metrics",
            content=PLUGIN_IMAGE_REPORT,
            headers={"content-type": "application/json"},
        )

    assert response.status_code == 200
    (rollup,) = gateway_metrics_buffer.values()
    (detail,) = gateway_details_buffer
    for metric in (rollup, detail):
        assert metric.operation == OperationEnum.IMAGE_GENERATION
        assert metric.image_count == 2
        assert metric.image_pixel_count == 524288
    # The operation is part of the rollup key, so it is a row of its own.
    assert f".{OperationEnum.IMAGE_GENERATION.value}." in _make_buffer_key(rollup)


@pytest.mark.parametrize(
    "path, method, expected",
    [
        ("/v1/chat/completions", "POST", OperationEnum.CHAT_COMPLETION),
        ("/v1-openai/chat/completions", "POST", OperationEnum.CHAT_COMPLETION),
        (
            "/model/proxy/qwen/v1/chat/completions",
            "POST",
            OperationEnum.CHAT_COMPLETION,
        ),
        ("/v1/completions", "POST", OperationEnum.COMPLETION),
        ("/v1/embeddings", "POST", OperationEnum.EMBEDDING),
        ("/v1/rerank", "POST", OperationEnum.RERANK),
        ("/v1/images/generations", "POST", OperationEnum.IMAGE_GENERATION),
        ("/v1/images/edits", "POST", OperationEnum.IMAGE_GENERATION),
        ("/v1/audio/speech", "POST", OperationEnum.AUDIO_SPEECH),
        ("/v1/audio/transcriptions", "POST", OperationEnum.AUDIO_TRANSCRIPTION),
        ("/v1/images/generations/", "POST", OperationEnum.IMAGE_GENERATION),
        ("/v1/images/generations", None, OperationEnum.IMAGE_GENERATION),
        ("/v1/images/generations", "post", OperationEnum.IMAGE_GENERATION),
        # No operation of the enum, or not the endpoint's method.
        ("/v1/responses", "POST", None),
        ("/v1/messages", "POST", None),
        ("/v1/videos/abc", "GET", None),
        ("/v1/images/generations", "GET", None),
        (None, "POST", None),
        ("", None, None),
    ],
)
def test_operation_from_path(path, method, expected):
    assert operation_from_path(path, method) is expected


@pytest.mark.asyncio
async def test_reported_operation_is_not_overridden():
    metric = ModelUsageMetrics(
        model="m",
        model_route_id=1,
        operation=OperationEnum.EMBEDDING,
        request_path="/v1/chat/completions",
        request_method="POST",
    )
    await accumulate_gateway_metrics([metric])

    (rollup,) = gateway_metrics_buffer.values()
    assert rollup.operation == OperationEnum.EMBEDDING
