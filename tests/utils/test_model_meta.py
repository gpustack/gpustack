import pytest

from gpustack.utils.model_meta import (
    apply_route_context_length,
    extract_context_length,
    merge_observed_model_meta,
    strip_backend_context_meta,
)


@pytest.mark.parametrize(
    "meta, backend, expected",
    [
        (None, "vLLM", None),
        ({}, "vLLM", None),
        ({"max_model_len": 262144}, "vLLM", 262144),
        ({"max_model_len": 131072}, "SGLang", 131072),
        # vLLM ignores leftover llama-box / MindIE keys when max_model_len is present.
        (
            {"n_ctx": 8192, "n_slot": 2, "max_model_len": 262144},
            "vLLM",
            262144,
        ),
        # vLLM does not fall back to stale keys from another backend.
        ({"n_ctx": 8192, "n_slot": 2}, "vLLM", None),
        ({"max_total_tokens": 4096}, "vLLM", None),
        # MindIE reads max_total_tokens and ignores leftover keys from other backends.
        (
            {"max_model_len": 262144, "max_total_tokens": 8192},
            "MindIE",
            8192,
        ),
        ({"max_model_len": 262144}, "MindIE", None),
        # llama-box / llama.cpp divides n_ctx by n_slot (defaulting n_slot to 1).
        ({"n_ctx": 16384, "n_slot": 2}, "llama-box", 8192),
        ({"n_ctx": 16384, "n_slot": 4}, "llama.cpp", 4096),
        ({"n_ctx": 8192}, "llama.cpp", 8192),
        ({"max_model_len": 32768}, "llama.cpp", 32768),
        # Custom / unknown backends prefer max_model_len, then n_ctx/n_slot, then max_total_tokens.
        ({"max_model_len": 65536, "n_ctx": 8192, "n_slot": 1}, "Custom", 65536),
        ({"n_ctx": 16384, "n_slot": 2}, "Custom", 8192),
        ({"max_total_tokens": 4096}, None, 4096),
        # Invalid values (bool, non-positive, non-numeric) are ignored.
        ({"max_model_len": True}, "vLLM", None),
        ({"max_model_len": 0}, "vLLM", None),
        ({"max_model_len": -128}, "vLLM", None),
        ({"max_model_len": "262144"}, "vLLM", None),
    ],
)
def test_extract_context_length(meta, backend, expected):
    assert extract_context_length(meta, backend) == expected


@pytest.mark.parametrize(
    "meta, context_length, expected_meta, expected_changed",
    [
        # Overwrites stale max_model_len while preserving unrelated keys.
        (
            {"max_model_len": 1048576, "lb_mode": "weighted"},
            262144,
            {"lb_mode": "weighted", "max_model_len": 262144},
            True,
        ),
        # Strips all conflicting backend context keys (including MindIE-only
        # token keys) and writes canonical max_model_len.
        (
            {
                "n_ctx": 16384,
                "n_slot": 2,
                "max_total_tokens": 4096,
                "max_batch_total_tokens": 8192,
                "max_input_length": 2048,
                "voices": ["a"],
            },
            8192,
            {"voices": ["a"], "max_model_len": 8192},
            True,
        ),
        # No-op when already up to date.
        (
            {"max_model_len": 262144, "lb_mode": "weighted"},
            262144,
            {"max_model_len": 262144, "lb_mode": "weighted"},
            False,
        ),
        # Preserves existing route context keys when no target reports a length.
        (
            {"max_model_len": 128000, "keep": 1},
            None,
            {"max_model_len": 128000, "keep": 1},
            False,
        ),
        # No-op when targets report none and route meta is empty/None.
        (None, None, None, False),
        ({}, None, {}, False),
        # Non-positive derived values are treated as unavailable.
        ({"max_model_len": 128000}, 0, {"max_model_len": 128000}, False),
    ],
)
def test_apply_route_context_length(
    meta, context_length, expected_meta, expected_changed
):
    updated, changed = apply_route_context_length(meta, context_length)
    assert updated == expected_meta
    assert changed is expected_changed


def test_merge_observed_model_meta_replaces_stale_backend_context_keys():
    existing = {
        "n_ctx": 8192,
        "n_slot": 2,
        "max_total_tokens": 4096,
        "languages": ["en"],
    }
    observed = {"max_model_len": 262144}

    merged = merge_observed_model_meta(existing, observed)

    assert merged == {"languages": ["en"], "max_model_len": 262144}


def test_merge_observed_model_meta_keeps_context_when_observation_has_none():
    existing = {"max_model_len": 262144}
    observed = {"voices": ["alloy"]}

    merged = merge_observed_model_meta(existing, observed)

    assert merged == {"max_model_len": 262144, "voices": ["alloy"]}


def test_merge_observed_model_meta_additive_for_heterogeneous_backends():
    existing = {"max_model_len": 32768}
    observed = {"max_total_tokens": 8192, "max_input_length": 4096}

    merged = merge_observed_model_meta(existing, observed, replace_context_keys=False)

    assert merged == {
        "max_model_len": 32768,
        "max_total_tokens": 8192,
        "max_input_length": 4096,
    }


def test_strip_backend_context_meta_preserves_non_context_keys():
    meta = {
        "n_ctx": 8192,
        "n_slot": 2,
        "max_model_len": 262144,
        "max_total_tokens": 4096,
        "max_batch_total_tokens": 8192,
        "max_input_length": 2048,
        "decision_image_input": "images",
        "video": {"resolutions": ["720p"]},
    }

    assert strip_backend_context_meta(meta) == {
        "decision_image_input": "images",
        "video": {"resolutions": ["720p"]},
    }
    assert strip_backend_context_meta(None) is None
