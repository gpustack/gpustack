import pytest

from gpustack.utils.recipes import (
    UNQUANTIZED,
    declares_quantization,
    external_repos,
    model_fingerprint,
    quantization_bases,
    quantization_key,
    split_speculative,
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
        pytest.param(["--speculative-config.model=org/Draft"], id="dotted"),
        pytest.param(["--speculative_config.model", "org/Draft"], id="dotted-apart"),
        pytest.param(['--speculative-config.model="org/Draft"'], id="dotted-quoted"),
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


@pytest.mark.parametrize(
    "params",
    [
        pytest.param(
            ["--speculative-config", '{"method":"mtp","num_speculative_tokens":3}'],
            id="vllm-json-apart",
        ),
        pytest.param(
            [
                "--speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":3}'"
            ],
            id="vllm-json-spaced",
        ),
        pytest.param(
            [
                "--speculative_config.method",
                "mtp",
                "--speculative-config.num_speculative_tokens 3",
            ],
            id="vllm-dotted-apart-and-underscored",
        ),
    ],
)
def test_split_speculative_reads_a_flag_however_it_is_written(params):
    assert split_speculative("vLLM", ["--tp", "8", *params]) == (
        ["--tp", "8"],
        {"enabled": True, "algorithm": "mtp", "num_draft_tokens": 3},
    )


def test_split_speculative_keeps_a_value_written_after_its_flag_whole():
    _, spec = split_speculative(
        "SGLang",
        [
            "--speculative-algorithm=EAGLE3",
            "--speculative-draft-model-path=/my models/draft",
        ],
    )
    assert spec["draft_model"] == "/my models/draft"


def test_split_speculative_reads_sglang_flags_written_apart():
    rest, spec = split_speculative(
        "SGLang",
        [
            "--speculative-algorithm",
            "EAGLE3",
            "--speculative_draft_model_path org/Draft",
            "--speculative-num-steps",
            "3",
        ],
    )
    assert rest == ["--speculative-num-steps", "3"]
    assert spec == {"enabled": True, "algorithm": "eagle3", "draft_model": "org/Draft"}


@pytest.mark.parametrize(
    "backend, params, rest, spec",
    [
        pytest.param(
            "vLLM",
            [
                "--tensor-parallel-size=8",
                '--speculative-config={"method":"dflash","model":"org/Draft",'
                '"num_speculative_tokens":7,"attention_backend":"FLASH_ATTN"}',
            ],
            [
                "--tensor-parallel-size=8",
                "--speculative-config.attention_backend=FLASH_ATTN",
            ],
            {
                "enabled": True,
                "algorithm": "dflash",
                "draft_model": "org/Draft",
                "num_draft_tokens": 7,
            },
            id="vllm-json-other-keys-stay-flags",
        ),
        pytest.param(
            "vLLM",
            [
                "--speculative-config.method=mtp",
                "--speculative-config.num_speculative_tokens=3",
            ],
            [],
            {"enabled": True, "algorithm": "mtp", "num_draft_tokens": 3},
            id="vllm-dotted-flags",
        ),
        pytest.param(
            "vLLM",
            ['--speculative-config={"model":"RedHatAI/X-speculator.eagle3"}'],
            [],
            {"enabled": True, "draft_model": "RedHatAI/X-speculator.eagle3"},
            id="vllm-method-from-draft-config",
        ),
        pytest.param(
            "SGLang",
            [
                "--speculative-algorithm=DFLASH",
                "--speculative-draft-model-path=org/Draft",
                "--speculative-num-draft-tokens=8",
                "--speculative-num-steps=3",
            ],
            ["--speculative-num-steps=3"],
            {
                "enabled": True,
                "algorithm": "dflash",
                "draft_model": "org/Draft",
                "num_draft_tokens": 8,
            },
            id="sglang-tuning-stays",
        ),
        pytest.param(
            "SGLang",
            ["--speculative-algorithm=EAGLE", "--speculative-eagle-topk=1"],
            ["--speculative-eagle-topk=1"],
            {"enabled": True, "algorithm": "mtp"},
            id="sglang-eagle-without-draft-is-mtp",
        ),
    ],
)
def test_split_speculative_takes_the_speculative_decoding_parameters_set(
    backend, params, rest, spec
):
    assert split_speculative(backend, params) == (rest, spec)


@pytest.mark.parametrize(
    "backend, params",
    [
        pytest.param("vLLM", ["--tensor-parallel-size=8"], id="none-set"),
        pytest.param(
            "vLLM",
            ['--speculative-config={"method":"dflash","model":"$DFLASH_DIR"}'],
            id="draft-placeholder",
        ),
        pytest.param("vLLM", ["--speculative-config={not json"], id="not-json"),
        pytest.param(
            "vLLM",
            ["--speculative-config.num_speculative_tokens=3"],
            id="nothing-to-run",
        ),
        pytest.param(
            "SGLang", ["--speculative-draft-model-path=org/Draft"], id="no-algorithm"
        ),
        pytest.param(
            "llama-box", ['--speculative-config={"method":"mtp"}'], id="other-backend"
        ),
        pytest.param(
            "vLLM", ['--speculative-config={"method":"eagle-3"}'], id="not-a-name"
        ),
        pytest.param(
            "vLLM", ['--speculative-config={"method":null}'], id="null-method"
        ),
        pytest.param("vLLM", ["--speculative-config.method=true"], id="boolean-method"),
    ],
)
def test_split_speculative_leaves_what_the_config_cannot_hold(backend, params):
    assert split_speculative(backend, params) == (params, None)


def test_split_speculative_writes_other_keys_as_they_read_back():
    rest, _ = split_speculative(
        "vLLM",
        [
            '--speculative-config={"method":"dspark","enforce_eager":true,'
            '"draft_sample_method":"probabilistic","max_model_len":"65536",'
            '"rejection":{"method":"block"}}'
        ],
    )

    assert rest == [
        "--speculative-config.enforce_eager=true",
        "--speculative-config.draft_sample_method=probabilistic",
        '--speculative-config.max_model_len="65536"',
        '--speculative-config.rejection={"method":"block"}',
    ]


def test_sglang_ngram_window_bounds_are_structured():
    rest, spec = split_speculative(
        "SGLang",
        [
            "--speculative-algorithm=NGRAM",
            "--speculative-ngram-min-match-window-size=2",
            "--speculative-ngram-max-match-window-size=7",
        ],
    )
    assert not rest
    assert spec == {
        "enabled": True,
        "algorithm": "ngram",
        "ngram_min_match_length": 2,
        "ngram_max_match_length": 7,
    }


def test_quantization_names_preserve_release_task_and_local_paths():
    repos = [
        "org/A",
        "org/A-1214",
        "alt/A-1214-W4A8",
        "alt/A-FP8-1017",
        "org/A-Voice",
        "alt/A-Voice-FP8",
        "/models/A-FP8",
    ]
    assert quantization_bases(repos, {}) == {
        "alt/A-1214-W4A8": "org/A-1214",
        "alt/A-Voice-FP8": "org/A-Voice",
    }


def test_only_a_declared_mirror_disambiguates_a_base_repository():
    repos = ["org/A", "mirror/A", "alt/A-NVFP4"]
    assert quantization_bases(repos, {}) == {}
    mirrors = {"org/A": "mirror/A", "mirror/A": "mirror/A"}
    assert quantization_bases(repos, mirrors) == {"alt/A-NVFP4": "org/A"}
