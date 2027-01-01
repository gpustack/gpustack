"""Image generation metering on the direct (non-gateway) inference path."""

import json
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from gpustack.api import middlewares
from gpustack.schemas.images import ImageRequestParams
from gpustack.schemas.model_usage import OperationEnum


def _state(params, *, stream=False):
    return {
        "user": SimpleNamespace(id=5),
        "model": SimpleNamespace(id=9, name="sd-turbo", cluster_id=1),
        "model_route_id": 21,
        "start_time": datetime.now(timezone.utc),
        "stream": stream,
        "image_request_params": params,
    }


def _request(params):
    return SimpleNamespace(state=SimpleNamespace(**_state(params)), headers={})


@pytest.fixture
def captured_metrics(monkeypatch):
    captured = []

    async def _capture(metrics):
        captured.extend(metrics)

    monkeypatch.setattr(middlewares, "accumulate_gateway_metrics", _capture)
    return captured


class _JSONStream:
    """Stands in for a downstream non-streaming JSON image response."""

    def __init__(self, payload, status_code=200):
        self.content_type = b"application/json"
        self.status_code = status_code
        self.chunks = [json.dumps(payload).encode()]


async def _run_image_middleware(
    params,
    upstream,
    *,
    stream: bool,
    stop_after: int | None = None,
):
    sent = []

    async def inner(scope, receive, send):
        await send(
            {
                "type": "http.response.start",
                "status": upstream.status_code,
                "headers": [(b"content-type", upstream.content_type)],
            }
        )
        chunks = list(upstream.chunks)
        if stop_after is not None:
            for chunk in chunks[:stop_after]:
                await send(
                    {"type": "http.response.body", "body": chunk, "more_body": True}
                )
            return
        for chunk in chunks:
            await send({"type": "http.response.body", "body": chunk, "more_body": True})
        await send({"type": "http.response.body", "body": b"", "more_body": False})

    async def send(message):
        sent.append(message)

    app = middlewares.ModelUsageMiddleware(inner)
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/v1/images/generations",
        "headers": [],
        "state": _state(params, stream=stream),
    }
    await app(scope, AsyncMock(), send)
    status_code = sent[0]["status"]
    body_chunks = [
        m["body"] for m in sent if m["type"] == "http.response.body" and m["body"]
    ]
    return status_code, body_chunks


@pytest.mark.asyncio
async def test_non_streaming_response_meters_the_images_returned(captured_metrics):
    # The backend returned 2 of the 4 requested images.
    payload = {"created": 1, "data": [{"b64_json": "a"}, {"b64_json": "b"}]}
    status_code, chunks = await _run_image_middleware(
        ImageRequestParams(n=4, size="512x512"),
        _JSONStream(payload),
        stream=False,
    )

    assert status_code == 200
    assert json.loads(b"".join(chunks)) == payload
    (metric,) = captured_metrics
    assert metric.operation == OperationEnum.IMAGE_GENERATION
    assert metric.media_count == 2
    assert metric.media_pixels == 2 * 512 * 512
    assert metric.request_count == 1
    assert metric.completed is True


@pytest.mark.asyncio
async def test_without_a_response_count_the_requested_n_is_metered(
    captured_metrics,
):
    request = _request(ImageRequestParams(n=3, size="1024x1024"))

    await middlewares.record_model_usage(
        request, {"total_tokens": 0}, OperationEnum.IMAGE_GENERATION
    )

    (metric,) = captured_metrics
    assert metric.media_count == 3
    assert metric.media_pixels == 3 * 1024 * 1024


@pytest.mark.asyncio
async def test_text_operations_carry_no_image_units(captured_metrics):
    request = _request(ImageRequestParams(n=3, size="1024x1024"))

    await middlewares.record_model_usage(request, None, OperationEnum.CHAT_COMPLETION)

    (metric,) = captured_metrics
    assert metric.media_count == 0
    assert metric.media_pixels == 0


class _SSEStream:
    """Stands in for a downstream SSE ``StreamingResponse``."""

    def __init__(self, events, status_code=200):
        self.content_type = b"text/event-stream"
        self.status_code = status_code
        self.chunks = [
            f"data: {event if isinstance(event, str) else json.dumps(event)}\n\n".encode()
            for event in events
        ]


def _image_event(index, finish_reason=None, progress=50.0):
    return {
        "created": 1,
        "object": "image.chunk",
        "data": [
            {
                "index": index,
                "object": "image",
                "progress": progress,
                "b64_json": "abc" if finish_reason else None,
                "finish_reason": finish_reason,
            }
        ],
    }


@pytest.mark.asyncio
async def test_image_stream_without_usage_event_meters_finished_images(
    captured_metrics,
):
    upstream = _SSEStream(
        [
            _image_event(0),
            _image_event(0, "stop", 100.0),
            _image_event(1),
            _image_event(1, "stop", 100.0),
            "[DONE]",
        ]
    )

    await _run_image_middleware(
        ImageRequestParams(n=3, size="512x512"), upstream, stream=True
    )

    # Two of the three requested images finished.
    (metric,) = captured_metrics
    assert metric.media_count == 2
    assert metric.media_pixels == 2 * 512 * 512


@pytest.mark.asyncio
async def test_image_stream_with_usage_event_is_metered_once(captured_metrics):
    usage_event = {**_image_event(0, "stop", 100.0), "usage": {"total_tokens": 0}}
    upstream = _SSEStream([_image_event(0), usage_event, "[DONE]"])

    await _run_image_middleware(
        ImageRequestParams(n=1, size="1024x1024"), upstream, stream=True
    )

    (metric,) = captured_metrics
    assert metric.media_count == 1
    assert metric.media_pixels == 1024 * 1024


@pytest.mark.asyncio
async def test_disconnect_after_usage_event_is_not_metered(captured_metrics):
    usage_event = {**_image_event(0, "stop", 100.0), "usage": {"total_tokens": 0}}
    upstream = _SSEStream([usage_event, "[DONE]"])

    # The client reads the usage event, then goes away before [DONE] / end of stream.
    await _run_image_middleware(
        ImageRequestParams(n=1, size="512x512"),
        upstream,
        stream=True,
        stop_after=1,
    )

    assert captured_metrics == []


@pytest.mark.asyncio
async def test_abandoned_image_stream_is_not_metered(captured_metrics):
    upstream = _SSEStream([_image_event(0), _image_event(0, "stop"), "[DONE]"])

    # The client goes away before the stream ends.
    await _run_image_middleware(
        ImageRequestParams(n=2, size="512x512"),
        upstream,
        stream=True,
        stop_after=1,
    )

    assert captured_metrics == []


class _RawStream:
    """Stands in for a streaming response whose body is not SSE, as when the
    worker fails before the first chunk and the proxy returns a JSON error."""

    def __init__(self, body, status_code):
        self.content_type = b"text/event-stream"
        self.status_code = status_code
        self.chunks = [body.encode()]


_STREAM_ERROR = {
    "error": {
        "message": "Service unavailable.",
        "code": 503,
        "type": "ServiceUnavailable",
    }
}


@pytest.mark.parametrize(
    "upstream",
    [
        pytest.param(lambda: _SSEStream([_STREAM_ERROR]), id="error-event"),
        pytest.param(
            lambda: _SSEStream([_image_event(0), _STREAM_ERROR]),
            id="error-after-progress",
        ),
        pytest.param(
            lambda: _RawStream(json.dumps(_STREAM_ERROR), 503), id="non-2xx-body"
        ),
        pytest.param(lambda: _SSEStream(["[DONE]"], 500), id="non-2xx-sse"),
    ],
)
@pytest.mark.asyncio
async def test_failed_image_stream_without_finished_images_is_not_metered(
    captured_metrics, upstream
):
    await _run_image_middleware(
        ImageRequestParams(n=4, size="1024x1024"), upstream(), stream=True
    )

    assert captured_metrics == []


@pytest.mark.asyncio
async def test_failed_image_stream_meters_only_finished_images(captured_metrics):
    upstream = _SSEStream(
        [
            _image_event(0),
            _image_event(0, "stop", 100.0),
            _image_event(1),
            _STREAM_ERROR,
        ]
    )

    await _run_image_middleware(
        ImageRequestParams(n=4, size="1024x1024"), upstream, stream=True
    )

    (metric,) = captured_metrics
    assert metric.media_count == 1
    assert metric.media_pixels == 1024 * 1024
    assert metric.completed is False


@pytest.mark.asyncio
async def test_unterminated_progress_only_stream_is_not_metered(captured_metrics):
    # The worker closed the connection with a 2xx and no [DONE].
    upstream = _SSEStream([_image_event(0), _image_event(1)])

    await _run_image_middleware(
        ImageRequestParams(n=4, size="1024x1024"), upstream, stream=True
    )

    assert captured_metrics == []


@pytest.mark.asyncio
async def test_unterminated_stream_meters_finished_images_as_incomplete(
    captured_metrics,
):
    upstream = _SSEStream([_image_event(0, "stop", 100.0), _image_event(1)])

    await _run_image_middleware(
        ImageRequestParams(n=4, size="1024x1024"), upstream, stream=True
    )

    (metric,) = captured_metrics
    assert metric.media_count == 1
    assert metric.completed is False


@pytest.mark.asyncio
async def test_usage_event_without_done_is_metered(captured_metrics):
    usage_event = {**_image_event(1), "usage": {"total_tokens": 7}}
    # Some backends close right after the usage event, with no [DONE].
    upstream = _SSEStream([_image_event(0), usage_event])

    await _run_image_middleware(
        ImageRequestParams(n=2, size="512x512"), upstream, stream=True
    )

    (metric,) = captured_metrics
    assert metric.request_count == 1
    assert metric.media_count == 2
    assert metric.completed is True


@pytest.mark.asyncio
async def test_streaming_response_keeps_upstream_status(captured_metrics):
    upstream = _SSEStream(["[DONE]"], 503)

    status_code, _ = await _run_image_middleware(
        ImageRequestParams(n=1, size="512x512"), upstream, stream=True
    )

    assert status_code == 503


@pytest.mark.asyncio
async def test_clean_image_stream_without_image_chunks_meters_requested_n(
    captured_metrics,
):
    usage_event = {"created": 1, "usage": {"total_tokens": 0}}
    upstream = _SSEStream([usage_event, "[DONE]"])

    await _run_image_middleware(
        ImageRequestParams(n=2, size="512x512"), upstream, stream=True
    )

    (metric,) = captured_metrics
    assert metric.media_count == 2
    assert metric.media_pixels == 2 * 512 * 512


@pytest.mark.asyncio
async def test_clean_progress_only_image_stream_meters_requested_n(captured_metrics):
    upstream = _SSEStream([_image_event(0), _image_event(1), "[DONE]"])

    await _run_image_middleware(
        ImageRequestParams(n=2, size="512x512"), upstream, stream=True
    )

    (metric,) = captured_metrics
    assert metric.media_count == 2
    assert metric.media_pixels == 2 * 512 * 512
    assert metric.completed is True


@pytest.mark.asyncio
async def test_progress_only_image_chunks_are_not_parsed(captured_metrics, monkeypatch):
    parsed = []
    track = middlewares._track_streamed_images

    def _spy(request, data):
        parsed.append(data)
        track(request, data)

    monkeypatch.setattr(middlewares, "_track_streamed_images", _spy)
    progress = {
        "created": 1,
        "object": "image.chunk",
        "data": [{"index": 0, "object": "image", "progress": 50.0}],
    }
    upstream = _SSEStream([progress, _image_event(0, "stop", 100.0), "[DONE]"])

    await _run_image_middleware(
        ImageRequestParams(n=1, size="512x512"), upstream, stream=True
    )

    assert len(parsed) == 1
    (metric,) = captured_metrics
    assert metric.media_count == 1


def _omni_final_frame(images):
    """vLLM-Omni's last streamed frame: every image, no finish_reason."""
    return {
        "object": "image.edit.chunk",
        "type": "image",
        "data": [{"b64_json": "abc", "url": None} for _ in range(images)],
        "created": 1,
        "model": "hunyuan",
    }


_OMNI_AR_DELTA = {
    "object": "image.edit.chunk",
    "type": "ar_delta",
    "delta": "A close-up photo",
    "index": 0,
    "created": 1,
}


async def _meter(params, events):
    _, chunks = await _run_image_middleware(params, _SSEStream(events), stream=True)
    return chunks


@pytest.mark.asyncio
async def test_omni_final_frame_counts_its_images(captured_metrics):
    await _meter(
        ImageRequestParams(n=3, size="512x512"),
        [_OMNI_AR_DELTA, _omni_final_frame(2), "[DONE]"],
    )

    (metric,) = captured_metrics
    assert metric.media_count == 2
    assert metric.media_pixels == 2 * 512 * 512
    assert metric.completed is True


@pytest.mark.asyncio
async def test_error_after_omni_final_frame_meters_its_images(captured_metrics):
    await _meter(
        ImageRequestParams(n=3, size="512x512"),
        [_OMNI_AR_DELTA, _omni_final_frame(2), _STREAM_ERROR, "[DONE]"],
    )

    (metric,) = captured_metrics
    assert metric.media_count == 2
    assert metric.completed is False


@pytest.mark.asyncio
async def test_omni_error_before_any_image_is_not_metered(captured_metrics):
    error = {"object": "error", "created": 1, "error": {"message": "x", "code": 500}}
    await _meter(
        ImageRequestParams(n=3, size="512x512"), [_OMNI_AR_DELTA, error, "[DONE]"]
    )

    assert captured_metrics == []


def _openai_completed(kind="image_generation.completed"):
    return {
        "type": kind,
        "b64_json": "abc",
        "created_at": 1,
        "size": "1024x1024",
        "usage": {"input_tokens": 10, "output_tokens": 20, "total_tokens": 30},
    }


@pytest.mark.asyncio
async def test_openai_completed_events_count_one_image_each(captured_metrics):
    partial = {"type": "image_generation.partial_image", "b64_json": "ab"}
    events = [partial, _openai_completed(), partial, _openai_completed()]

    chunks = await _meter(ImageRequestParams(n=4, size="1024x1024"), events)

    (metric,) = captured_metrics
    assert metric.media_count == 2
    assert metric.media_pixels == 2 * 1024 * 1024
    assert metric.completed is True
    # Passed through once each, untouched.
    assert len(chunks) == len(events)
    assert [json.loads(c.decode()[len("data: ") :]) for c in chunks] == events


@pytest.mark.asyncio
@pytest.mark.parametrize("padding", ["", " \t"])
async def test_completed_images_with_usage_are_decoded_once_per_event(
    captured_metrics, monkeypatch, padding
):
    # The terminal event and its usage share the same base64 image payload.
    events = [_openai_completed(), _openai_completed("image_edit.completed")]
    frames = [padding + json.dumps(event) + padding for event in events]
    upstream = _SSEStream(frames)
    upstream.chunks = [b"".join(upstream.chunks)]
    loads = Mock(wraps=json.loads)
    monkeypatch.setattr(
        middlewares, "json", SimpleNamespace(loads=loads, dumps=json.dumps)
    )

    _, chunks = await _run_image_middleware(
        ImageRequestParams(n=3, size="1024x1024"), upstream, stream=True
    )

    assert chunks == upstream.chunks
    assert [args[0] for args, _ in loads.call_args_list] == frames
    (metric,) = captured_metrics
    assert metric.media_count == 2
    assert metric.completed is True


@pytest.mark.asyncio
async def test_non_json_whitespace_preserves_image_count_but_not_usage(
    captured_metrics,
):
    # Image tracking strips a non-breaking space, but JSON usage parsing rejects it.
    upstream = _SSEStream(["\u00a0" + json.dumps(_openai_completed())])

    _, chunks = await _run_image_middleware(
        ImageRequestParams(n=2, size="1024x1024"), upstream, stream=True
    )

    assert chunks == upstream.chunks
    (metric,) = captured_metrics
    assert metric.media_count == 1
    assert metric.completed is False


@pytest.mark.asyncio
async def test_error_after_an_openai_completed_event_is_incomplete(
    captured_metrics,
):
    await _meter(
        ImageRequestParams(n=2, size="1024x1024"),
        [_openai_completed("image_edit.completed"), _STREAM_ERROR],
    )

    (metric,) = captured_metrics
    assert metric.media_count == 1
    assert metric.completed is False


@pytest.mark.asyncio
async def test_null_error_does_not_fail_a_clean_stream(captured_metrics):
    progress = {
        "created": 1,
        "object": "image.chunk",
        "data": [{"index": 0, "object": "image", "progress": 50.0}],
        "error": None,
    }
    await _meter(ImageRequestParams(n=2, size="512x512"), [progress, "[DONE]"])

    (metric,) = captured_metrics
    assert metric.media_count == 2
    assert metric.completed is True


@pytest.mark.asyncio
async def test_null_error_on_finished_images_keeps_them_complete(captured_metrics):
    finished = {**_image_event(0, "stop", 100.0), "error": None}
    await _meter(ImageRequestParams(n=1, size="512x512"), [finished, "[DONE]"])

    (metric,) = captured_metrics
    assert metric.media_count == 1
    assert metric.completed is True


@pytest.mark.asyncio
async def test_unknown_image_chunk_with_usage_is_forwarded_not_metered(
    captured_metrics, caplog
):
    odd = {"type": "something.new", "usage": {"total_tokens": 9}}
    chunks = await _meter(ImageRequestParams(n=2, size="512x512"), [odd])

    assert [json.loads(c.decode()[len("data: ") :]) for c in chunks] == [odd]
    # Its usage does not end the stream, so nothing is metered.
    assert captured_metrics == []
    assert "does not match the schema" in caplog.text


@pytest.mark.asyncio
async def test_final_frame_items_with_finish_reason_count_once(captured_metrics):
    frame = _omni_final_frame(2)
    for index, item in enumerate(frame["data"]):
        item.update(index=index, finish_reason="stop")
    await _meter(ImageRequestParams(n=3, size="512x512"), [frame, "[DONE]"])

    (metric,) = captured_metrics
    assert metric.media_count == 2


@pytest.mark.asyncio
async def test_request_without_any_size_meters_no_pixels(captured_metrics):
    # SGLang renders 1024x1024 here, other backends differ; the response's
    # size is the reliable source (gpustack-higress-plugin#84).
    await _meter(
        ImageRequestParams.from_mapping({"n": 2}),
        [_omni_final_frame(2), "[DONE]"],
    )

    (metric,) = captured_metrics
    assert metric.media_count == 2
    assert metric.media_pixels == 0


@pytest.mark.asyncio
async def test_completed_image_stream_with_org_header_is_not_cancelled_on_disconnect(
    captured_metrics, monkeypatch
):
    """Streamed image usage must be recorded before the terminal body frame is
    forwarded so Starlette's StreamingResponse disconnect listener cannot
    cancel usage recording while organization resolution awaits."""
    import asyncio
    from fastapi.responses import StreamingResponse

    async def slow_resolve_org(request, user, raw_header):
        for _ in range(3):
            await asyncio.sleep(0)
        return raw_header

    monkeypatch.setattr(middlewares, "_resolve_direct_consumer_org", slow_resolve_org)

    response_finished = asyncio.Event()
    sent = []

    async def receive():
        await response_finished.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)
        if message["type"] == "http.response.body" and not message.get(
            "more_body", False
        ):
            response_finished.set()

    async def inner(scope, inner_receive, inner_send):
        async def body_iter():
            yield f"data: {json.dumps(_image_event(0, 'stop', 100.0))}\n\n".encode()
            yield b"data: [DONE]\n\n"

        response = StreamingResponse(body_iter(), media_type="text/event-stream")
        await response(scope, inner_receive, inner_send)

    app = middlewares.ModelUsageMiddleware(inner)
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/v1/images/generations",
        "headers": [(b"x-organization-id", b"7")],
        "state": _state(ImageRequestParams(n=1, size="512x512"), stream=True),
    }
    await app(scope, receive, send)

    assert response_finished.is_set()
    (metric,) = captured_metrics
    assert metric.organization_id == "7"
    assert metric.media_count == 1
    assert metric.completed is True
