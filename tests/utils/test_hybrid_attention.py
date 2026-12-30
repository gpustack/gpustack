"""Recognizing hybrid-attention models from a pretrained config.

The verdict decides whether a deployment is warned about its extended KV
cache, so both directions matter: a recurrent-layer model must be caught
whichever way its family spells the composition out, and an ordinary
transformer — including one that alternates sliding and full attention —
must not be, or the warning sends users after settings that do nothing.
"""

import types

import pytest
from transformers import PretrainedConfig

from gpustack.utils.hybrid_attention import has_qwen3_gdn_state, is_hybrid_attention
from gpustack.utils.model_config import safe_pretrained_config_from_dict


def _config(**fields):
    return types.SimpleNamespace(**fields)


# Shapes taken from the families' own config.json.
QWEN3_5 = _config(
    model_type="qwen3_5",
    architectures=["Qwen3_5ForConditionalGeneration"],
    layer_types=["linear_attention"] * 3 + ["full_attention"],
    linear_key_head_dim=128,
    linear_conv_kernel_dim=4,
)
GEMMA3 = _config(
    model_type="gemma3_text",
    architectures=["Gemma3ForCausalLM"],
    layer_types=["sliding_attention"] * 5 + ["full_attention"],
)
LLAMA = _config(
    model_type="llama",
    architectures=["LlamaForCausalLM"],
    num_hidden_layers=32,
)
JAMBA = _config(
    model_type="jamba",
    architectures=["JambaForCausalLM"],
    layers_block_type=["mamba", "mamba", "attention"],
)
NEMOTRON_H = _config(
    model_type="nemotron_h",
    architectures=["NemotronHForCausalLM"],
    hybrid_override_pattern="M-M-M*-",
)
BAMBA = _config(
    model_type="bamba",
    architectures=["BambaForCausalLM"],
    mamba_d_state=128,
    mamba_expand=2,
)


@pytest.mark.parametrize(
    "config",
    [QWEN3_5, JAMBA, NEMOTRON_H, BAMBA],
    ids=["layer_types", "layers_block_type", "override_pattern", "state_fields"],
)
def test_recurrent_layers_are_recognized(config):
    assert is_hybrid_attention(config) is True


@pytest.mark.parametrize(
    "config",
    [
        LLAMA,
        # Alternating window sizes still page one KV pair per token, so
        # none of the hybrid cache requirements apply.
        GEMMA3,
        None,
        {},
    ],
    ids=["plain", "sliding_window", "unreadable", "empty"],
)
def test_ordinary_attention_is_not_reported(config):
    assert is_hybrid_attention(config) is False


def test_raw_config_mapping_is_read_like_a_config_object():
    """The local-path fallback hands back the parsed config.json rather than
    a PretrainedConfig."""
    assert is_hybrid_attention(
        {"model_type": "qwen3_next", "layer_types": ["linear_attention"]}
    )


def test_multimodal_wrapper_is_read_through_its_text_config():
    wrapper = _config(
        architectures=["SomeVLForConditionalGeneration"],
        vision_config=_config(num_hidden_layers=12),
        text_config=QWEN3_5,
    )

    assert is_hybrid_attention(wrapper) is True


def test_multimodal_wrapper_over_plain_attention_is_not_reported():
    wrapper = _config(
        architectures=["SomeVLForConditionalGeneration"],
        vision_config=_config(num_hidden_layers=12),
        text_config=LLAMA,
    )

    assert is_hybrid_attention(wrapper) is False


@pytest.mark.parametrize("as_object", [False, True])
@pytest.mark.parametrize(
    "outer_type,nested_type,layer_type,expected",
    [
        ("qwen3_5", None, "linear_attention", True),
        ("qwen3_5", "other", "linear_attention", False),
        ("qwen3_5", None, "full_attention", False),
        ("other", "qwen3_5_text", "linear_attention", True),
    ],
)
def test_qwen3_gdn_wrapper_model_type(
    as_object, outer_type, nested_type, layer_type, expected
):
    text_config = {"layer_types": [layer_type]}
    if nested_type is not None:
        text_config["model_type"] = nested_type
    wrapper = {
        "model_type": outer_type,
        "text_config": _config(**text_config) if as_object else text_config,
    }
    assert has_qwen3_gdn_state(_config(**wrapper) if as_object else wrapper) is expected


@pytest.mark.parametrize(
    "outer_type,layer_type,expected",
    [
        ("qwen3_5", "linear_attention", True),
        ("qwen3_5_moe", "linear_attention", True),
        ("qwen3_5", "full_attention", False),
        ("llama", "linear_attention", False),
    ],
)
def test_qwen3_gdn_pretrained_config_empty_nested_model_type(
    outer_type, layer_type, expected
):
    nested = PretrainedConfig.from_dict({"layer_types": [layer_type, "full_attention"]})
    wrapper = PretrainedConfig.from_dict(
        {"model_type": outer_type, "text_config": nested}
    )
    assert wrapper.text_config.model_type == ""
    assert has_qwen3_gdn_state(wrapper) is expected


def test_qwen3_gdn_safe_pretrained_fallback_empty_nested_model_type():
    parsed = safe_pretrained_config_from_dict(
        {
            "model_type": "qwen3_5",
            "text_config": {"layer_types": ["linear_attention", "full_attention"]},
        }
    )
    assert parsed.text_config.model_type == ""
    assert has_qwen3_gdn_state(parsed) is True


@pytest.mark.parametrize("as_pretrained", [False, True])
@pytest.mark.parametrize(
    "raw_config,expected",
    [
        (
            {
                "model_type": "custom_vlm",
                "llm_config": {
                    "model_type": "qwen3_next",
                    "layer_types": ["linear_attention", "full_attention"],
                },
            },
            True,
        ),
        (
            {
                "model_type": "custom_multimodal",
                "language_config": {
                    "model_type": "qwen3_5_text",
                    "layer_types": ["linear_attention", "full_attention"],
                },
            },
            True,
        ),
        (
            {
                "model_type": "qwen3_5_omni",
                "thinker_config": {
                    "model_type": "qwen3_5_omni_thinker",
                    "text_config": {
                        "model_type": "qwen3_5_moe_text",
                        "layer_types": ["linear_attention", "full_attention"],
                    },
                },
            },
            True,
        ),
        (
            {
                "model_type": "qwen3_5_omni",
                "thinker_config": {
                    "text_config": {
                        "model_type": "other",
                        "layer_types": ["linear_attention", "full_attention"],
                    },
                },
            },
            False,
        ),
        (
            {
                "model_type": "custom_vlm",
                "llm_config": {
                    "model_type": "qwen3_5_text",
                    "layer_types": ["full_attention"],
                },
            },
            False,
        ),
    ],
    ids=[
        "llm_config_qwen3_next",
        "language_config_qwen3_5_text",
        "omni_thinker_text_config",
        "omni_non_qwen_text_config",
        "llm_config_plain_attention",
    ],
)
def test_qwen3_gdn_nested_language_wrappers(as_pretrained, raw_config, expected):
    config = (
        safe_pretrained_config_from_dict(raw_config) if as_pretrained else raw_config
    )
    assert has_qwen3_gdn_state(config) is expected


def test_qwen3_gdn_nested_thinker_inherits_or_overrides_outer_model_type():
    inherited = {
        "model_type": "qwen3_5",
        "thinker_config": {
            "text_config": {"layer_types": ["linear_attention", "full_attention"]}
        },
    }
    overridden = {
        "model_type": "qwen3_5",
        "thinker_config": {
            "text_config": {
                "model_type": "other",
                "layer_types": ["linear_attention", "full_attention"],
            }
        },
    }
    assert has_qwen3_gdn_state(inherited) is True
    assert has_qwen3_gdn_state(overridden) is False


@pytest.mark.parametrize("empty_config", [None, {}])
def test_qwen3_gdn_empty_inputs(empty_config):
    assert has_qwen3_gdn_state(empty_config) is False


def test_qwen3_gdn_nested_config_priority_matches_text_config_paths():
    from gpustack.utils.model_config import get_hf_text_config

    llm_gdn_with_plain_text = {
        "model_type": "custom_vlm",
        "llm_config": {
            "model_type": "qwen3_next",
            "layer_types": ["linear_attention", "full_attention"],
        },
        "text_config": {
            "model_type": "llama",
            "layer_types": ["full_attention"],
        },
    }
    llm_plain_with_gdn_text = {
        "model_type": "custom_vlm",
        "llm_config": {
            "model_type": "llama",
            "layer_types": ["full_attention"],
        },
        "text_config": {
            "model_type": "qwen3_next",
            "layer_types": ["linear_attention", "full_attention"],
        },
    }
    assert get_hf_text_config(llm_gdn_with_plain_text).model_type == "qwen3_next"
    assert has_qwen3_gdn_state(llm_gdn_with_plain_text) is True
    assert get_hf_text_config(llm_plain_with_gdn_text).model_type == "llama"
    assert has_qwen3_gdn_state(llm_plain_with_gdn_text) is False
