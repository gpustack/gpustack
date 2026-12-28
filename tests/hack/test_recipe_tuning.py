import pytest

from hack.recipe_tuning import explicit_gpu_count, setting_errors


def test_preserves_vendor_tuning_including_new_flags_and_environment_variables():
    env = {
        "NCCL_DEBUG": "INFO",
        "MY_CUSTOM_MODE": "experimental",
        "VLLM_USE_DEEP_GEMM": "0",
        "SGLANG_OPT_HIP_OPUS_SPARSE_PREFILL": "true",
        "HCCL_BUFFSIZE": "1024",
        "HCCL_OP_EXPANSION_MODE": "AIV",
        "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
        "PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:128,expandable_segments:False",
        "VLLM_PP_LAYER_PARTITION": "35,37",
    }
    errors = setting_errors(
        [
            "--vendor-optimization",
            "fast",
            "--max-num-batched-tokens",
            "64",
            "--long-prefill-token-threshold=64",
            "--page-size",
            "64",
            "--attention-backend FLASHINFER",
            "--async-scheduling",
            '--additional-config={"new_optimizer":{"level":3}}',
        ],
        env,
    )
    assert not errors


@pytest.mark.parametrize(
    "key,value,reason",
    [
        ("NCCL_SOCKET_IFNAME", "eth0", "network"),
        ("HF_TOKEN", "private", "credential"),
        ("SOME_API_KEY", "private", "credential"),
        ("ACCESS_KEY_ID", "private", "credential"),
        ("APIKEY", "private", "credential"),
        ("MY_PASSWORD", "private", "credential"),
        ("GIT_AUTHORIZATION", "private", "credential"),
        ("GPUSTACK_FOO", "private", "runtime"),
        ("SOME_OPTION", "Bearer private", "credential"),
        ("SOME_OPTION", "hf_private", "credential"),
        ("SOME_OPTION", "token=private", "credential"),
        ("SOME_OPTION", "10.0.1.2:8080", "network"),
        ("SOME_OPTION", "https://private", "network"),
        ("SOME_OPTION", "model.internal", "network"),
        ("SOME_OPTION", "C:\\private", "path"),
        ("SOME_OPTION", "~/private", "path"),
        ("ASCEND_RT_VISIBLE_DEVICES", "0,1", "runtime"),
        ("PYTORCH_NPU_ALLOC_CONF", "expandable_segments:True\nprivate", "unsupported"),
    ],
)
def test_excluded_environment_values_are_absent_from_the_report(key, value, reason):
    assert setting_errors([], {key: value}) == [reason]


def test_exclude_the_entire_flag_and_its_value_without_disclosing_positional_values():
    errors = setting_errors(
        [
            "--api-key",
            "private",
            "private",
            "--api-key=private",
            "--download-dir /private",
            "--host",
            "private",
            "--tp",
            "2",
            '--additional-config={"nested":[{"key":"private"}]}',
            '--compilation-config={"mode":"private","mode":3}',
            '--option={"mode":',
            '--custom={"path":"private"}',
            "--tokenizer-mode=auto",
        ],
        {"bad name=private": "private"},
    )
    assert errors == [
        "credential",
        "credential",
        "path",
        "network",
        "credential",
        "unsupported",
        "unsupported",
        "path",
        "unsupported",
    ]


@pytest.mark.parametrize(
    "parameters",
    [
        ["--kv-cache-dtype-skip-layers=0", "1", "2", "--tp", "8"],
        ["--cuda-graph-bs-decode=1", "2", "4", "8"],
        ["--cpu-offload-params", "w13_weight", "w2_weight"],
        ["--offsets", "-1", "-0.5", "-1e-4", "-.5", "--tp=2"],
    ],
)
def test_multi_value_launch_options(parameters):
    assert setting_errors(parameters, {}) == []
    assert setting_errors(parameters + ["/private"], {}) == ["path"]
    assert setting_errors(parameters + ["--api-key", "private"], {}) == ["credential"]
    assert setting_errors(["unattached", *parameters], {}) == ["unsupported"]


@pytest.mark.parametrize(
    "parameters",
    [
        ["--tp", "2", "-p", "8000"],
        ["--tp=2", "-p8000"],
        ["--offsets", "-1", "-0.5", " -p", "8000"],
    ],
)
def test_short_options_cannot_be_values_of_a_long_option(parameters):
    assert "unsupported" in setting_errors(parameters, {})


@pytest.mark.parametrize(
    "backend,args,expected",
    [
        ("vLLM", ["--tp", "4", "--tensor-parallel-size=2", "--pp=2"], 4),
        ("vLLM", ["--tp=4", "--enable-expert-parallel"], 4),
        ("SGLang", ["--tp_size=4", "--dp_size=2", "--enable_dp_attention"], 4),
        ("SGLang", ["--tp=4", "--dp=2", "--attn-dp-size=2"], 8),
        ("vLLM", ["--omni", "--deploy-config=glm_image.yaml"], None),
        ("vLLM", ["--max-model-len=8192"], None),
        ("custom", ["--tp=2"], None),
    ],
)
def test_export_parallelism(backend, args, expected):
    assert explicit_gpu_count(backend, args) == expected


@pytest.mark.parametrize("args", [["--tp"], ["--tp=0"], ["--pp", "-2"], ["--tp=auto"]])
def test_invalid_parallelism(args):
    with pytest.raises(ValueError, match="positive integer"):
        explicit_gpu_count("vLLM", args)
