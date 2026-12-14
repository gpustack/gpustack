"""Image generation metering on the direct (non-gateway) inference path."""

import json
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from starlette.responses import Response

from gpustack.api import middlewares
from gpustack.schemas.images import ImageRequestParams, ImagesResponse
from gpustack.schemas.model_usage import OperationEnum


def _request(params):
    state = SimpleNamespace(
        user=SimpleNamespace(id=5),
        model=SimpleNamespace(id=9, name="sd-turbo", cluster_id=1),
        model_route_id=21,
        start_time=datetime.now(timezone.utc),
        stream=False,
        image_request_params=params,
    )
    return SimpleNamespace(state=state, headers={})


@pytest.fixture
def captured_metrics(monkeypatch):
    captured = []

    async def _capture(metrics):
        captured.extend(metrics)

    monkeypatch.setattr(middlewares, "accumulate_gateway_metrics", _capture)
    return captured


class _JSONStream:
    """Stands in for the downstream ``StreamingResponse`` the middleware reads."""

    def __init__(self, payload):
        self.headers = {"content-type": "application/json"}
        self.status_code = 200
        body = json.dumps(payload).encode()

        async def _iter():
            yield body

        self.body_iterator = _iter()


@pytest.mark.asyncio
async def test_non_streaming_response_meters_the_images_returned(captured_metrics):
    request = _request(ImageRequestParams(n=4, size="512x512"))
    # The backend returned 2 of the 4 requested images.
    response = _JSONStream(
        {"created": 1, "data": [{"b64_json": "a"}, {"b64_json": "b"}]}
    )

    result = await middlewares.process_request(
        request, response, ImagesResponse, OperationEnum.IMAGE_GENERATION
    )

    assert isinstance(result, Response)
    (metric,) = captured_metrics
    assert metric.operation == OperationEnum.IMAGE_GENERATION
    assert metric.image_count == 2
    assert metric.image_pixel_count == 2 * 512 * 512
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
    assert metric.image_count == 3
    assert metric.image_pixel_count == 3 * 1024 * 1024


@pytest.mark.asyncio
async def test_text_operations_carry_no_image_units(captured_metrics):
    request = _request(ImageRequestParams(n=3, size="1024x1024"))

    await middlewares.record_model_usage(request, None, OperationEnum.CHAT_COMPLETION)

    (metric,) = captured_metrics
    assert metric.image_count == 0
    assert metric.image_pixel_count == 0


class _SSEStream:
    """Stands in for a downstream SSE ``StreamingResponse``."""

    def __init__(self, events, status_code=200):
        self.headers = {"content-type": "text/event-stream"}
        self.status_code = status_code

        async def _iter():
            for event in events:
                payload = event if isinstance(event, str) else json.dumps(event)
                yield f"data: {payload}\n\n".encode()

        self.body_iterator = _iter()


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


def _streaming_request(params):
    request = _request(params)
    request.state.stream = True
    return request


async def _drain(response):
    return [chunk async for chunk in response.body_iterator]


@pytest.mark.asyncio
async def test_image_stream_without_usage_event_meters_finished_images(
    captured_metrics,
):
    request = _streaming_request(ImageRequestParams(n=3, size="512x512"))
    upstream = _SSEStream(
        [
            _image_event(0),
            _image_event(0, "stop", 100.0),
            _image_event(1),
            _image_event(1, "stop", 100.0),
            "[DONE]",
        ]
    )

    response = await middlewares.process_request(
        request, upstream, ImagesResponse, OperationEnum.IMAGE_GENERATION
    )
    await _drain(response)

    # Two of the three requested images finished.
    (metric,) = captured_metrics
    assert metric.image_count == 2
    assert metric.image_pixel_count == 2 * 512 * 512


@pytest.mark.asyncio
async def test_image_stream_with_usage_event_is_metered_once(captured_metrics):
    request = _streaming_request(ImageRequestParams(n=1, size="1024x1024"))
    usage_event = {**_image_event(0, "stop", 100.0), "usage": {"total_tokens": 0}}
    upstream = _SSEStream([_image_event(0), usage_event, "[DONE]"])

    response = await middlewares.process_request(
        request, upstream, ImagesResponse, OperationEnum.IMAGE_GENERATION
    )
    await _drain(response)

    (metric,) = captured_metrics
    assert metric.image_count == 1
    assert metric.image_pixel_count == 1024 * 1024


@pytest.mark.asyncio
async def test_disconnect_after_usage_event_is_not_metered(captured_metrics):
    request = _streaming_request(ImageRequestParams(n=1, size="512x512"))
    usage_event = {**_image_event(0, "stop", 100.0), "usage": {"total_tokens": 0}}
    upstream = _SSEStream([usage_event, "[DONE]"])

    response = await middlewares.process_request(
        request, upstream, ImagesResponse, OperationEnum.IMAGE_GENERATION
    )
    body = response.body_iterator
    # The client reads the usage event, then goes away before [DONE].
    await body.__anext__()
    await body.aclose()

    assert captured_metrics == []


@pytest.mark.asyncio
async def test_abandoned_image_stream_is_not_metered(captured_metrics):
    request = _streaming_request(ImageRequestParams(n=2, size="512x512"))
    upstream = _SSEStream([_image_event(0), _image_event(0, "stop"), "[DONE]"])

    response = await middlewares.process_request(
        request, upstream, ImagesResponse, OperationEnum.IMAGE_GENERATION
    )
    body = response.body_iterator
    await body.__anext__()
    # The client goes away before the stream ends.
    await body.aclose()

    assert captured_metrics == []


class _RawStream:
    """Stands in for a streaming response whose body is not SSE, as when the
    worker fails before the first chunk and the proxy returns a JSON error."""

    def __init__(self, body, status_code):
        self.headers = {"content-type": "text/event-stream"}
        self.status_code = status_code

        async def _iter():
            yield body.encode()

        self.body_iterator = _iter()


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
    request = _streaming_request(ImageRequestParams(n=4, size="1024x1024"))

    response = await middlewares.process_request(
        request, upstream(), ImagesResponse, OperationEnum.IMAGE_GENERATION
    )
    await _drain(response)

    assert captured_metrics == []


@pytest.mark.asyncio
async def test_failed_image_stream_meters_only_finished_images(captured_metrics):
    request = _streaming_request(ImageRequestParams(n=4, size="1024x1024"))
    upstream = _SSEStream(
        [
            _image_event(0),
            _image_event(0, "stop", 100.0),
            _image_event(1),
            _STREAM_ERROR,
        ]
    )

    response = await middlewares.process_request(
        request, upstream, ImagesResponse, OperationEnum.IMAGE_GENERATION
    )
    await _drain(response)

    (metric,) = captured_metrics
    assert metric.image_count == 1
    assert metric.image_pixel_count == 1024 * 1024
    assert metric.completed is False


@pytest.mark.asyncio
async def test_unterminated_progress_only_stream_is_not_metered(captured_metrics):
    request = _streaming_request(ImageRequestParams(n=4, size="1024x1024"))
    # The worker closed the connection with a 2xx and no [DONE].
    upstream = _SSEStream([_image_event(0), _image_event(1)])

    response = await middlewares.process_request(
        request, upstream, ImagesResponse, OperationEnum.IMAGE_GENERATION
    )
    await _drain(response)

    assert captured_metrics == []


@pytest.mark.asyncio
async def test_unterminated_stream_meters_finished_images_as_incomplete(
    captured_metrics,
):
    request = _streaming_request(ImageRequestParams(n=4, size="1024x1024"))
    upstream = _SSEStream([_image_event(0, "stop", 100.0), _image_event(1)])

    response = await middlewares.process_request(
        request, upstream, ImagesResponse, OperationEnum.IMAGE_GENERATION
    )
    await _drain(response)

    (metric,) = captured_metrics
    assert metric.image_count == 1
    assert metric.completed is False


@pytest.mark.asyncio
async def test_usage_event_without_done_is_metered(captured_metrics):
    request = _streaming_request(ImageRequestParams(n=2, size="512x512"))
    usage_event = {**_image_event(1), "usage": {"total_tokens": 7}}
    # Some backends close right after the usage event, with no [DONE].
    upstream = _SSEStream([_image_event(0), usage_event])

    response = await middlewares.process_request(
        request, upstream, ImagesResponse, OperationEnum.IMAGE_GENERATION
    )
    await _drain(response)

    (metric,) = captured_metrics
    assert metric.request_count == 1
    assert metric.image_count == 2
    assert metric.completed is True


@pytest.mark.asyncio
async def test_streaming_response_keeps_upstream_status(captured_metrics):
    request = _streaming_request(ImageRequestParams(n=1, size="512x512"))
    upstream = _SSEStream(["[DONE]"], 503)

    response = await middlewares.process_request(
        request, upstream, ImagesResponse, OperationEnum.IMAGE_GENERATION
    )
    await _drain(response)

    assert response.status_code == 503


@pytest.mark.asyncio
async def test_clean_image_stream_without_image_chunks_meters_requested_n(
    captured_metrics,
):
    request = _streaming_request(ImageRequestParams(n=2, size="512x512"))
    usage_event = {"created": 1, "usage": {"total_tokens": 0}}
    upstream = _SSEStream([usage_event, "[DONE]"])

    response = await middlewares.process_request(
        request, upstream, ImagesResponse, OperationEnum.IMAGE_GENERATION
    )
    await _drain(response)

    (metric,) = captured_metrics
    assert metric.image_count == 2
    assert metric.image_pixel_count == 2 * 512 * 512


@pytest.mark.asyncio
async def test_clean_progress_only_image_stream_meters_requested_n(captured_metrics):
    request = _streaming_request(ImageRequestParams(n=2, size="512x512"))
    upstream = _SSEStream([_image_event(0), _image_event(1), "[DONE]"])

    response = await middlewares.process_request(
        request, upstream, ImagesResponse, OperationEnum.IMAGE_GENERATION
    )
    await _drain(response)

    (metric,) = captured_metrics
    assert metric.image_count == 2
    assert metric.image_pixel_count == 2 * 512 * 512
    assert metric.completed is True


@pytest.mark.asyncio
async def test_progress_only_image_chunks_are_not_parsed(captured_metrics, monkeypatch):
    parsed = []
    track = middlewares._track_streamed_images

    def _spy(request, data):
        parsed.append(data)
        track(request, data)

    monkeypatch.setattr(middlewares, "_track_streamed_images", _spy)
    request = _streaming_request(ImageRequestParams(n=1, size="512x512"))
    progress = {
        "created": 1,
        "object": "image.chunk",
        "data": [{"index": 0, "object": "image", "progress": 50.0}],
    }
    upstream = _SSEStream([progress, _image_event(0, "stop", 100.0), "[DONE]"])

    response = await middlewares.process_request(
        request, upstream, ImagesResponse, OperationEnum.IMAGE_GENERATION
    )
    await _drain(response)

    assert len(parsed) == 1
    (metric,) = captured_metrics
    assert metric.image_count == 1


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
    request = _streaming_request(params)
    response = await middlewares.process_request(
        request, _SSEStream(events), ImagesResponse, OperationEnum.IMAGE_GENERATION
    )
    return await _drain(response)


@pytest.mark.asyncio
async def test_omni_final_frame_counts_its_images(captured_metrics):
    await _meter(
        ImageRequestParams(n=3, size="512x512"),
        [_OMNI_AR_DELTA, _omni_final_frame(2), "[DONE]"],
    )

    (metric,) = captured_metrics
    assert metric.image_count == 2
    assert metric.image_pixel_count == 2 * 512 * 512
    assert metric.completed is True


@pytest.mark.asyncio
async def test_error_after_omni_final_frame_meters_its_images(captured_metrics):
    await _meter(
        ImageRequestParams(n=3, size="512x512"),
        [_OMNI_AR_DELTA, _omni_final_frame(2), _STREAM_ERROR, "[DONE]"],
    )

    (metric,) = captured_metrics
    assert metric.image_count == 2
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
    assert metric.image_count == 2
    assert metric.image_pixel_count == 2 * 1024 * 1024
    assert metric.completed is True
    # Passed through once each, untouched.
    assert len(chunks) == len(events)
    assert [json.loads(c.decode()[len("data: ") :]) for c in chunks] == events


@pytest.mark.asyncio
async def test_error_after_an_openai_completed_event_is_incomplete(
    captured_metrics,
):
    await _meter(
        ImageRequestParams(n=2, size="1024x1024"),
        [_openai_completed("image_edit.completed"), _STREAM_ERROR],
    )

    (metric,) = captured_metrics
    assert metric.image_count == 1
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
    assert metric.image_count == 2
    assert metric.completed is True


@pytest.mark.asyncio
async def test_null_error_on_finished_images_keeps_them_complete(captured_metrics):
    finished = {**_image_event(0, "stop", 100.0), "error": None}
    await _meter(ImageRequestParams(n=1, size="512x512"), [finished, "[DONE]"])

    (metric,) = captured_metrics
    assert metric.image_count == 1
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
    assert metric.image_count == 2


@pytest.mark.asyncio
async def test_request_without_any_size_meters_no_pixels(captured_metrics):
    # SGLang renders 1024x1024 here, other backends differ; the response's
    # size is the reliable source (gpustack-higress-plugin#84).
    await _meter(
        ImageRequestParams.from_mapping({"n": 2}),
        [_omni_final_frame(2), "[DONE]"],
    )

    (metric,) = captured_metrics
    assert metric.image_count == 2
    assert metric.image_pixel_count == 0
