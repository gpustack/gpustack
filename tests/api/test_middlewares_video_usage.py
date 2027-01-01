"""Direct-path metering of synchronous video generation (``POST /v1/videos/sync``)."""

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI, Request
from fastapi.responses import Response, StreamingResponse
from httpx import ASGITransport, AsyncClient

from gpustack.api import middlewares
from gpustack.schemas.model_usage import OperationEnum
from gpustack.schemas.videos import VideoRequestParams


def _attach_state(request: Request, params: VideoRequestParams) -> None:
    request.state.user = SimpleNamespace(id=7)
    request.state.model = SimpleNamespace(id=11, name="minimax-h3", cluster_id=3)
    request.state.model_route_id = 21
    request.state.api_key = None
    request.state.start_time = datetime.now(timezone.utc)
    request.state.video_request_params = params


def _make_app(route_handler) -> FastAPI:
    app = FastAPI()
    app.add_middleware(middlewares.ModelUsageMiddleware)
    app.post("/v1/videos/sync")(route_handler)
    return app


@pytest.mark.asyncio
async def test_sync_video_2xx_streams_without_buffering_and_records_total_duration(
    monkeypatch,
):
    recorded = []
    monkeypatch.setattr(
        middlewares,
        "accumulate_gateway_metrics",
        AsyncMock(side_effect=lambda batch: recorded.extend(batch)),
    )

    chunks = [b"ftypmp42", b"\x00\x01\x02video-payload"]

    async def endpoint(request: Request):
        _attach_state(
            request,
            VideoRequestParams(count=2, duration_ms=5000, width=768, height=1344),
        )

        async def gen():
            for part in chunks:
                yield part

        return StreamingResponse(gen(), status_code=200, media_type="video/mp4")

    app = _make_app(endpoint)
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post("/v1/videos/sync")

    assert response.status_code == 200
    assert response.content == b"".join(chunks)
    assert len(recorded) == 1
    metric = recorded[0]
    assert metric.operation == OperationEnum.VIDEO_GENERATION
    assert metric.completed is True
    assert metric.request_count == 1
    assert metric.media_count == 2
    assert metric.output_duration_ms == 10000
    assert (metric.media_width, metric.media_height) == (768, 1344)


@pytest.mark.asyncio
async def test_sync_video_missing_params_records_conservatively(monkeypatch):
    recorded = []
    monkeypatch.setattr(
        middlewares,
        "accumulate_gateway_metrics",
        AsyncMock(side_effect=lambda batch: recorded.extend(batch)),
    )

    async def endpoint(request: Request):
        _attach_state(request, VideoRequestParams())
        return Response(content=b"mp4-bytes", status_code=200, media_type="video/mp4")

    app = _make_app(endpoint)
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post("/v1/videos/sync")

    assert response.status_code == 200
    assert len(recorded) == 1
    metric = recorded[0]
    assert metric.media_count == 1
    assert metric.output_duration_ms is None
    assert metric.media_width is None
    assert metric.media_height is None


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [400, 499, 500])
async def test_sync_video_non_2xx_records_nothing(monkeypatch, status_code):
    recorded = []
    monkeypatch.setattr(
        middlewares,
        "accumulate_gateway_metrics",
        AsyncMock(side_effect=lambda batch: recorded.extend(batch)),
    )

    async def endpoint(request: Request):
        _attach_state(
            request,
            VideoRequestParams(count=1, duration_ms=4000, width=1280, height=720),
        )
        return Response(content=b"error", status_code=status_code)

    app = _make_app(endpoint)
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post("/v1/videos/sync")

    assert response.status_code == status_code
    assert recorded == []


@pytest.mark.asyncio
async def test_sync_video_client_disconnect_mid_stream_records_nothing(monkeypatch):
    recorded = []
    monkeypatch.setattr(
        middlewares,
        "accumulate_gateway_metrics",
        AsyncMock(side_effect=lambda batch: recorded.extend(batch)),
    )

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/v1/videos/sync",
        "headers": [],
        "state": {
            "user": SimpleNamespace(id=7),
            "model": SimpleNamespace(id=11, name="minimax-h3", cluster_id=3),
            "model_route_id": 21,
            "api_key": None,
            "start_time": datetime.now(timezone.utc),
            "video_request_params": VideoRequestParams(
                count=1, duration_ms=6000, width=1280, height=720
            ),
        },
    }
    sent = []

    async def send(message):
        sent.append(message)

    responder = middlewares._VideoSyncUsageResponder(scope, send)
    await responder({"type": "http.response.start", "status": 200, "headers": []})
    await responder(
        {"type": "http.response.body", "body": b"chunk-1", "more_body": True}
    )

    assert len(sent) == 2
    assert recorded == []
