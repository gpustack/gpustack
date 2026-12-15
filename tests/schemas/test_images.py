import pytest

from gpustack.schemas.images import (
    ImageRequestParams,
    compute_image_usage,
    finished_image_indexes,
    parse_image_size,
    terminal_image_count,
)
from gpustack.schemas.model_usage import USAGE_QUANTITY_MAX


@pytest.mark.parametrize(
    "size, expected",
    [
        ("1024x1024", (1024, 1024)),
        ("1792X1024", (1792, 1024)),
        (" 512 x 768 ", (512, 768)),
        ("512*512", (512, 512)),
        ("auto", None),
        ("", None),
        (None, None),
        ("0x1024", None),
        ("1024", None),
        ("-1x5", None),
        ("1024x1024x3", None),
    ],
)
def test_parse_image_size(size, expected):
    assert parse_image_size(size) == expected


@pytest.mark.parametrize(
    "params, expected",
    [
        (None, ImageRequestParams(n=1, size=None)),
        ({}, ImageRequestParams(n=1, size=None)),
        ({"n": 4, "size": "512x512"}, ImageRequestParams(n=4, size="512x512")),
        # Multipart forms carry every field as a string.
        ({"n": "2", "size": "256x256"}, ImageRequestParams(n=2, size="256x256")),
        ({"n": "many"}, ImageRequestParams(n=1)),
        ({"n": 0}, ImageRequestParams(n=1)),
        ({"n": -3}, ImageRequestParams(n=1)),
        ({"size": 1024}, ImageRequestParams(n=1, size=None)),
    ],
)
def test_image_request_params_from_mapping(params, expected):
    assert ImageRequestParams.from_mapping(params) == expected


def test_usage_uses_requested_n_without_a_response_count():
    params = ImageRequestParams(n=3, size="1024x1024")

    assert compute_image_usage(params) == (3, 3 * 1024 * 1024)


def test_returned_image_count_takes_precedence_over_requested_n():
    params = ImageRequestParams(n=4, size="512x512")

    assert compute_image_usage(params, generated_count=2) == (2, 2 * 512 * 512)


def test_symbolic_size_counts_images_but_not_pixels():
    params = ImageRequestParams(n=2, size="auto")

    assert compute_image_usage(params) == (2, 0)


def test_missing_params_default_to_one_image():
    assert compute_image_usage(None) == (1, 0)


def test_client_supplied_n_cannot_overflow_the_usage_columns():
    params = ImageRequestParams(n=10**30, size="999999x999999")

    assert compute_image_usage(params) == (USAGE_QUANTITY_MAX, USAGE_QUANTITY_MAX)


@pytest.mark.parametrize(
    "chunk, expected",
    [
        ({"data": [{"index": 0, "finish_reason": "stop"}]}, [0]),
        ({"data": [{"index": 1, "finish_reason": None}]}, []),
        (
            {
                "data": [
                    {"index": 0, "finish_reason": "stop"},
                    {"index": 2, "finish_reason": "stop"},
                ]
            },
            [0, 2],
        ),
        ({"data": "nope"}, []),
        ({}, []),
    ],
)
def test_finished_image_indexes(chunk, expected):
    assert finished_image_indexes(chunk) == expected


def test_empty_response_records_no_images():
    params = ImageRequestParams(n=2, size="512x512")

    assert compute_image_usage(params, generated_count=0) == (0, 0)


@pytest.mark.parametrize(
    "params, pixels_per_image",
    [
        # SGLang diffusion renders width x height when given, not size.
        ({"size": "1024x1024", "width": 512, "height": 768}, 512 * 768),
        # Each side overrides only its own half of size.
        ({"size": "1024x1024", "width": 512}, 512 * 1024),
        ({"size": "1024x1024", "height": 768}, 1024 * 768),
        ({"width": 640, "height": 480}, 640 * 480),
        # Multipart forms carry them as strings.
        ({"size": "1024x1024", "width": "512", "height": "768"}, 512 * 768),
        # One side and no size is not a pixel size.
        ({"width": 512}, 0),
        # Unusable values fall back to size.
        ({"size": "1024x1024", "width": 0, "height": -1}, 1024 * 1024),
        ({"size": "1024x1024", "width": "wide", "height": None}, 1024 * 1024),
        ({"size": "1024x1024", "width": True}, 1024 * 1024),
        ({"size": "auto", "width": 512, "height": 512}, 512 * 512),
    ],
)
def test_explicit_width_and_height_win_over_size(params, pixels_per_image):
    request = ImageRequestParams.from_mapping({"n": 2, **params})

    assert compute_image_usage(request) == (2, 2 * pixels_per_image)


@pytest.mark.parametrize(
    "chunk, expected",
    [
        # vLLM-Omni: one final frame with every image, no finish_reason.
        ({"type": "image", "data": [{"b64_json": "a"}, {"b64_json": "b"}]}, 2),
        ({"type": "image", "data": []}, 0),
        ({"type": "image", "data": "nope"}, 0),
        ({"type": "ar_delta", "delta": "a cat"}, 0),
        # OpenAI: one completed event per image.
        ({"type": "image_generation.completed", "b64_json": "a"}, 1),
        ({"type": "image_edit.completed", "b64_json": "a"}, 1),
        ({"type": "image_generation.partial_image", "b64_json": "a"}, 0),
        ({"data": [{"index": 0, "finish_reason": "stop"}]}, 0),
    ],
)
def test_terminal_image_count(chunk, expected):
    assert terminal_image_count(chunk) == expected
