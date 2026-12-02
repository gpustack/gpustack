import pytest

from gpustack.utils.recipes import (
    UNQUANTIZED,
    declares_quantization,
    external_repos,
    model_fingerprint,
    quantization_key,
)

QWEN_8B = {
    "architectures": ["Qwen3ForCausalLM"],
    "model_type": "qwen3",
    "hidden_size": 4096,
    "num_hidden_layers": 36,
    "intermediate_size": 12288,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "torch_dtype": "bfloat16",
}


def with_changes(config, **changes):
    return {**config, **changes}


def test_a_fine_tune_has_the_fingerprint_of_its_base():
    fine_tune = with_changes(
        QWEN_8B,
        torch_dtype="float16",
        max_position_embeddings=131072,
        _name_or_path="someone/qwen3-8b-finetune",
    )
    assert model_fingerprint(fine_tune) == model_fingerprint(QWEN_8B)


def test_a_quantized_copy_has_the_fingerprint_of_its_base():
    quantized = with_changes(
        QWEN_8B, quantization_config={"quant_method": "fp8", "fmt": "e4m3"}
    )
    assert model_fingerprint(quantized) == model_fingerprint(QWEN_8B)


@pytest.mark.parametrize(
    "changes",
    [
        {"num_hidden_layers": 64},
        {"hidden_size": 5120},
        {"architectures": ["LlamaForCausalLM"]},
        {"model_type": "qwen3_moe"},
    ],
)
def test_another_size_or_architecture_has_another_fingerprint(changes):
    assert model_fingerprint(with_changes(QWEN_8B, **changes)) != model_fingerprint(
        QWEN_8B
    )


def test_a_multimodal_config_is_fingerprinted_by_its_language_model():
    nested = {
        "architectures": ["Qwen3VLForConditionalGeneration"],
        "model_type": "qwen3_vl",
        "text_config": {"hidden_size": 4096, "num_hidden_layers": 36},
    }
    resized = {**nested, "text_config": {"hidden_size": 4096, "num_hidden_layers": 28}}
    assert model_fingerprint(nested) is not None
    assert model_fingerprint(nested) != model_fingerprint(resized)


@pytest.mark.parametrize(
    "config",
    [
        None,
        {},
        {"model_type": "qwen3", "hidden_size": 4096},
        # An architecture with no size would match every size of the family.
        {"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3"},
    ],
)
def test_a_config_without_architecture_and_size_has_no_fingerprint(config):
    assert model_fingerprint(config) is None


@pytest.mark.parametrize(
    "quantization, expected",
    [
        (None, UNQUANTIZED),
        ({"quant_method": "fp8"}, "fp8"),
        ({"quant_method": "mxfp4"}, "mxfp4"),
        ({"quant_method": "modelopt", "quant_algo": "NVFP4"}, "modelopt:nvfp4"),
        ({"quant_method": "modelopt", "quant_algo": "FP8"}, "modelopt:fp8"),
        (
            {
                "quant_method": "compressed-tensors",
                "config_groups": {
                    "group_0": {"weights": {"num_bits": 4, "type": "int"}}
                },
            },
            "compressed-tensors:int4",
        ),
        (
            {
                "quant_method": "compressed-tensors",
                "config_groups": {
                    "group_0": {"weights": {"num_bits": 8, "type": "float"}}
                },
            },
            "compressed-tensors:float8",
        ),
        ({"quant_method": "awq", "bits": 4}, "awq:int4"),
    ],
)
def test_quantization_key_names_how_weights_are_stored(quantization, expected):
    config = dict(QWEN_8B)
    if quantization is not None:
        config["quantization_config"] = quantization
    assert quantization_key(config) == expected


@pytest.mark.parametrize(
    "description, expected",
    [
        ({"model_quant_type": "W8A8_DYNAMIC"}, "modelslim:w8a8_dynamic"),
        ({"model_quant_type": "W4A8"}, "modelslim:w4a8"),
        ({"model_quant_type": "FLOAT"}, UNQUANTIZED),
        ({}, UNQUANTIZED),
        (None, UNQUANTIZED),
    ],
)
def test_a_modelslim_checkpoint_is_told_by_its_description(description, expected):
    # ModelSlim leaves config.json as the unquantized model's.
    assert quantization_key(QWEN_8B, description) == expected


def test_a_config_naming_its_quantization_is_taken_over_a_description():
    config = with_changes(QWEN_8B, quantization_config={"quant_method": "fp8"})

    assert declares_quantization(config)
    assert not declares_quantization(QWEN_8B)
    assert quantization_key(config, {"model_quant_type": "W8A8"}) == "fp8"


@pytest.mark.parametrize(
    "params",
    [
        pytest.param(["--speculative-draft-model-path=org/Draft"], id="joined"),
        pytest.param(["--speculative-draft-model-path", "org/Draft"], id="apart"),
        pytest.param(["--speculative-draft-model-path org/Draft"], id="spaced"),
        pytest.param(["--speculative_draft_model_path=org/Draft"], id="underscored"),
        pytest.param(
            ["--speculative-config", '{"method":"eagle3","model":"org/Draft"}'],
            id="json-apart",
        ),
    ],
)
def test_what_a_command_downloads_is_read_however_it_is_written(params):
    assert external_repos(["--tp", "8", *params]) == ["org/Draft"]


def test_a_command_with_an_unclosed_quote_downloads_nothing_it_can_name():
    assert external_repos(['--speculative-draft-model "unterminated']) == []
