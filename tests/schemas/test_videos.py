import json
import pytest

from gpustack.schemas.model_usage import USAGE_QUANTITY_MAX
from gpustack.schemas.videos import (
    VIDEO_JOB_KEY_MAX_LEN,
    VideoRequestParams,
    bounded_video_job_key,
    compute_video_usage,
    parse_short_edge_aspect_ratio,
    parse_video_size,
    video_ms_to_seconds,
)


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("1280x720", (1280, 720)),
        ("768X1344", (768, 1344)),
        (" 1920 * 1080 ", (1920, 1080)),
        ("900x600", (900, 600)),
        ("auto", None),
        ("", None),
        (None, None),
        ("0x720", None),
        ("-1280x720", None),
        ("1280", None),
    ],
)
def test_parse_video_size(raw, expected):
    assert parse_video_size(raw) == expected


@pytest.mark.parametrize(
    "short_edge, aspect_ratio, expected",
    [
        (720, "16:9", (1280, 720)),
        (720, "9:16", (720, 1280)),
        (768, "1:1", (768, 768)),
        ("480", "4:3", (640, 480)),
        (720, "auto", None),
        (720, "0:16", None),
        (0, "16:9", None),
        (True, "16:9", None),
    ],
)
def test_parse_short_edge_aspect_ratio(short_edge, aspect_ratio, expected):
    assert parse_short_edge_aspect_ratio(short_edge, aspect_ratio) == expected


def test_request_params_openai_standard_and_custom_width_height():
    params = VideoRequestParams.from_mapping(
        {
            "seconds": "4.08",
            "size": "1280x720",
            "width": 900,
            "height": 600,
        }
    )
    assert params.count == 1
    assert params.duration_ms == 4080
    assert (params.width, params.height) == (900, 600)


def test_request_params_partial_width_overrides_matching_side_of_size():
    params = VideoRequestParams.from_mapping({"size": "1280x720", "width": 1024})
    assert (params.width, params.height) == (1024, 720)


def test_request_params_sglang_h3_target_json_and_multipart_string():
    target = {"duration_seconds": 6, "short_edge": 720, "aspect_ratio": "16:9"}
    for payload in (
        {"target": target, "num_outputs_per_prompt": 2},
        {"target": json.dumps(target), "num_outputs_per_prompt": "2"},
    ):
        params = VideoRequestParams.from_mapping(payload)
        assert params.count == 2
        assert params.duration_ms == 6000
        assert (params.width, params.height) == (1280, 720)


def test_request_params_vllm_omni_h3_extra_params_and_frames_fallback():
    params = VideoRequestParams.from_mapping(
        {"extra_params": {"duration": 5.5, "width": 768, "height": 1344}}
    )
    assert params.duration_ms == 5500
    assert (params.width, params.height) == (768, 1344)

    frame_params = VideoRequestParams.from_mapping({"num_frames": 97, "fps": 24})
    assert frame_params.duration_ms == round(97 / 24 * 1000)

    # Missing fps does not guess a default framerate (None = unknown).
    no_fps = VideoRequestParams.from_mapping({"num_frames": 97})
    assert no_fps.duration_ms is None


def test_request_params_conservative_defaults_on_missing_or_malformed_input():
    params = VideoRequestParams.from_mapping(
        {
            "seconds": "not-a-number",
            "size": "auto",
            "width": -10,
            "height": True,
            "n": 0,
        }
    )
    assert params == VideoRequestParams(
        count=1, duration_ms=None, width=None, height=None
    )


def test_request_params_clamps_extreme_float_seconds_without_overflow():
    params = VideoRequestParams.from_mapping({"seconds": 1e306})
    assert params.duration_ms == USAGE_QUANTITY_MAX


def test_parse_short_edge_aspect_ratio_handles_float_overflow():
    huge = "9" * 308
    tiny = "0." + "0" * 300 + "1"
    assert parse_short_edge_aspect_ratio(720, f"{huge}:{tiny}") is None
    assert parse_short_edge_aspect_ratio(720, f"{tiny}:{huge}") is None


def test_request_params_handles_400_digit_int_and_deeply_nested_json():
    huge_int = 10**400
    params = VideoRequestParams.from_mapping(
        {
            "seconds": huge_int,
            "num_frames": huge_int,
            "fps": 24,
            "target": '{"a":' * 2000 + "1" + "}" * 2000,
        }
    )
    assert params == VideoRequestParams(
        count=1, duration_ms=None, width=None, height=None
    )


def test_request_params_parses_sglang_num_outputs_and_vllm_omni_duration_s():
    params = VideoRequestParams.from_mapping(
        {"num_outputs": 2, "duration_s": 5.04, "seconds": 4}
    )
    assert params.count == 2
    assert params.duration_ms == 5040


def test_compute_video_usage_records_total_duration_for_multi_output():
    req = VideoRequestParams(count=2, duration_ms=5000, width=1280, height=720)
    count, total_ms, width, height = compute_video_usage(req)
    assert (count, total_ms, width, height) == (2, 10000, 1280, 720)


def test_compute_video_usage_saturates_at_bigint_max():
    req = VideoRequestParams(count=USAGE_QUANTITY_MAX, duration_ms=10000)
    count, total_ms, width, height = compute_video_usage(req)
    assert count == USAGE_QUANTITY_MAX
    assert total_ms == USAGE_QUANTITY_MAX
    assert (width, height) == (None, None)


def test_bounded_video_job_key_hashes_overlong_keys():
    short = "21:model-h3:vid_123"
    assert bounded_video_job_key(short, model_route_id=21) == short
    # Bare provider job ids are uniformly scoped by model_route_id.
    assert bounded_video_job_key("vid_123", model_route_id=21) == "21:vid_123"
    assert bounded_video_job_key("vid_123", model_route_id=22) == "22:vid_123"

    overlong = "21:model-h3:" + "a" * 300
    hashed = bounded_video_job_key(overlong, model_route_id=21)
    assert hashed is not None
    assert len(hashed) <= VIDEO_JOB_KEY_MAX_LEN
    assert hashed.startswith("21:sha256:")
    assert bounded_video_job_key("   ", model_route_id=21) is None


def test_video_ms_to_seconds():
    assert video_ms_to_seconds(0) == 0.0
    assert video_ms_to_seconds(-5) == 0.0
    assert video_ms_to_seconds(4080) == 4.08
    assert video_ms_to_seconds(10000) == 10.0
