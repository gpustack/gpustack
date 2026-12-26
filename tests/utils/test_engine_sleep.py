"""Which deployments can put their engines to sleep."""

import pytest

from gpustack.schemas.models import (
    AutoscalingPolicy,
    AutoscalingSleep,
    ExtendedKVCacheConfig,
    GPUSelector,
    GPUTypeSelector,
    LoraListEntry,
    RoleSpec,
    ScalingStatus,
    SpeculativeConfig,
)
from gpustack.utils import engine_sleep
from gpustack.utils.engine_sleep import (
    POOL_SLEEP_ADAPTER,
    answered_differently,
    drop_outdated_sleep,
    launched_for_sleep,
    reads_weights_twice,
    sleep_enabled,
    sleep_environment,
    may_not_know_sleep,
    pool_sleep_mark,
    pool_sleep_obstacle,
    pool_sleep_refused,
    pool_sleep_warnings,
    refuse_pool_sleep,
    sleep_obstacle,
    tells_of_pool_sleep,
)
from tests.utils.model import new_model, new_model_instance


def _model(**fields):
    fields.setdefault("backend", "vLLM")
    return new_model(1, "m", huggingface_repo_id="org/m", **fields)


@pytest.mark.parametrize(
    "policy, enabled",
    [
        (None, False),
        (AutoscalingPolicy(), False),
        (AutoscalingPolicy(sleep=AutoscalingSleep(enabled=True)), True),
    ],
)
def test_sleep_is_off_unless_asked_for(policy, enabled):
    assert sleep_enabled(_model(autoscaling_policy=policy)) is enabled


@pytest.mark.parametrize(
    "fields, obstacle",
    [
        ({}, None),
        ({"backend_version": "0.30.0"}, None),
        ({"backend_version": "0.9.2"}, engine_sleep.UNSUPPORTED_VERSION),
        ({"backend": "llama-box"}, engine_sleep.UNSUPPORTED_BACKEND),
        (
            {
                "gpu_type_selector": GPUTypeSelector(
                    type="cuda", accelerator_sliced_memory_percentage=50
                )
            },
            engine_sleep.UNSUPPORTED_SHARED_GPU,
        ),
        (
            {"backend_parameters": ["--data-parallel-size=2"]},
            engine_sleep.UNSUPPORTED_DISTRIBUTED,
        ),
        (
            {"backend_parameters": ["--api-server-count", "2"]},
            engine_sleep.UNSUPPORTED_DISTRIBUTED,
        ),
        ({"backend_parameters": ["--tensor-parallel-size=2"]}, None),
        (
            {"run_command": "vllm serve {{model_path}}"},
            engine_sleep.UNSUPPORTED_COMMAND,
        ),
        (
            {"extended_kv_cache": ExtendedKVCacheConfig(enabled=True)},
            engine_sleep.UNSUPPORTED_KV_CACHE,
        ),
        (
            {"backend_parameters": ["--no-enable-sleep-mode"]},
            engine_sleep.UNSUPPORTED_DISABLED,
        ),
        ({"backend_parameters": ["--enable-sleep-mode"]}, None),
    ],
)
def test_what_keeps_engines_from_sleeping(fields, obstacle):
    assert sleep_obstacle(_model(**fields)) == obstacle


@pytest.mark.parametrize(
    "fields, obstacle",
    [
        ({}, None),
        ({"backend_version": "1.0.0"}, None),
        ({"backend_version": "0.5.12.post1"}, None),
        ({"backend_version": "0.5.11"}, engine_sleep.UNSUPPORTED_VERSION),
        ({"categories": ["image"]}, engine_sleep.UNSUPPORTED_BACKEND),
        (
            {"backend_parameters": ["--dp-size=2"]},
            engine_sleep.UNSUPPORTED_DISTRIBUTED,
        ),
        (
            {"backend_parameters": ["--tokenizer-worker-num 2"]},
            engine_sleep.UNSUPPORTED_DISTRIBUTED,
        ),
        ({"backend_parameters": ["--tp-size=2"]}, engine_sleep.UNSUPPORTED_MULTI_GPU),
        (
            {"gpu_selector": GPUSelector(gpus_per_replica=2)},
            engine_sleep.UNSUPPORTED_MULTI_GPU,
        ),
        ({"gpu_selector": GPUSelector(gpus_per_replica=1)}, None),
        (
            {"roles": [RoleSpec(name="prefill"), RoleSpec(name="decode")]},
            engine_sleep.UNSUPPORTED_PD,
        ),
        (
            {"backend_parameters": ["--enable-hierarchical-cache"]},
            engine_sleep.UNSUPPORTED_KV_CACHE,
        ),
        (
            {"extended_kv_cache": ExtendedKVCacheConfig(enabled=True)},
            engine_sleep.UNSUPPORTED_KV_CACHE,
        ),
        ({"run_command": "sglang serve"}, engine_sleep.UNSUPPORTED_COMMAND),
        (
            {"backend_parameters": ["--grpc-port=9000"]},
            engine_sleep.UNSUPPORTED_PARAMETER,
        ),
        (
            {"backend_parameters": ["--weight_cache_mode daemon"]},
            engine_sleep.UNSUPPORTED_PARAMETER,
        ),
        ({"env": {"SGLANG_RUST_SERVER": "1"}}, engine_sleep.UNSUPPORTED_PARAMETER),
        ({"env": {"SGLANG_LOG_LEVEL": "info"}}, None),
        ({"backend_parameters": ["--mem-fraction-static=0.8"]}, None),
    ],
)
def test_what_keeps_sglang_from_sleeping(fields, obstacle):
    assert sleep_obstacle(_model(backend="SGLang", **fields)) == obstacle


@pytest.mark.parametrize(
    "injected",
    [
        [
            "--enable-sleep-mode",
            "--middleware",
            engine_sleep.SLEEP_CONTROL_MIDDLEWARE,
        ],
        [f"--middleware={engine_sleep.SLEEP_CONTROL_MIDDLEWARE}"],
        ["--middleware", "[redacted].SleepControlMiddleware", "--port=8000"],
        ["--enable-sleep-mode", "--middleware=[redacted].SleepControlMiddleware"],
        ["--enable-metrics", "--enable-memory-saver"],
    ],
)
def test_an_engine_counts_as_able_to_sleep_only_if_started_so(injected):
    instance = new_model_instance(1, "m-1", 1)
    assert not launched_for_sleep(instance)
    instance.injected_backend_parameters = injected
    assert launched_for_sleep(instance)


@pytest.mark.parametrize(
    "injected",
    [
        ["--enable-metrics"],
        ["--middleware"],
        ["--middleware=[redacted].OtherMiddleware"],
        # A deployment may have any name.
        ["--served-model-name=demo.SleepControlMiddleware"],
        ["--served-model-name", "demo.SleepControlMiddleware"],
        ["--served-model-name=[redacted].SleepControlMiddleware"],
        ["--served-model-name", engine_sleep.SLEEP_CONTROL_MIDDLEWARE],
        ["--middleware=user_pkg.SleepControlMiddleware"],
        ["--middleware", "user_pkg.SleepControlMiddleware"],
        ["--middleware=my[redacted].SleepControlMiddleware"],
    ],
)
def test_what_only_looks_like_the_sleep_control_does_not_count(injected):
    instance = new_model_instance(1, "m-1", 1)
    instance.injected_backend_parameters = injected
    assert not launched_for_sleep(instance)


@pytest.mark.parametrize(
    "loras, speculative, twice",
    [
        ([], None, True),
        (["adapter"], None, False),
        ([], SpeculativeConfig(enabled=True, algorithm="ngram"), False),
        ([], SpeculativeConfig(enabled=False), True),
    ],
)
def test_weights_are_read_again_only_without_adapters_and_drafts(
    loras, speculative, twice
):
    instance = new_model_instance(1, "m-1", 1)
    instance.mounted_loras = loras
    model = _model(speculative_config=speculative)
    assert reads_weights_twice(model, instance) is twice


@pytest.mark.parametrize(
    "parameters, twice",
    [
        (["--max-model-len=4096", "--no-enable-lora"], True),
        (["--enable-lora"], False),
        (["--lora-modules", "a=/a", "b=/b"], False),
        (["--speculative-config={\"method\": \"ngram\"}"], False),
        (["--speculative-config.method eagle3"], False),
        (["-sc", "{\"method\": \"ngram\"}"], False),
        (["--spec-model=org/draft"], False),
        (["--config", "/etc/vllm.yaml"], False),
    ],
)
def test_adapters_and_drafts_given_as_parameters_are_not_read_again(parameters, twice):
    """The engine may still sleep, with its weights in host memory."""
    model = _model(backend_parameters=parameters)
    assert reads_weights_twice(model, new_model_instance(1, "m-1", 1)) is twice
    assert sleep_obstacle(model) is None


@pytest.mark.parametrize(
    "path, expected",
    [(None, "/gpustack/sleep"), ("/opt/x", "/gpustack/sleep:/opt/x")],
)
def test_the_engine_finds_its_sleep_control_first(path, expected):
    env = {"PYTHONPATH": path} if path else {}
    added = sleep_environment("t", env)
    assert added == {"GPUSTACK_SLEEP_CONTROL_TOKEN": "t", "PYTHONPATH": expected}


@pytest.mark.parametrize(
    "fields, devices, obstacle",
    [
        ({}, ("cuda",), None),
        ({"backend_version": None}, ("cuda",), None),
        ({"backend_version": "0.10.0"}, ("cuda",), None),
        ({"backend_version": "0.9.2"}, ("cuda",), engine_sleep.UNSUPPORTED_VERSION),
        # A version by a name of the user's own.
        ({"backend_version": "nightly-custom"}, ("cuda",), None),
        ({"image_name": "registry.example/vllm:mine"}, ("cuda",), None),
        ({"lora_list": [LoraListEntry(lora_name="a")]}, ("cuda",), None),
        ({"backend_parameters": ["--speculative-model=org/d"]}, ("cuda",), None),
        ({"backend_parameters": ["--config", "/etc/vllm.yaml"]}, ("cuda",), None),
        ({}, ("cann",), None),
        # It could not wake with what the user set, on Ascend only.
        (
            {"backend_parameters": ['--additional-config={"weight_nz_mode": 2}']},
            ("cann",),
            engine_sleep.UNSUPPORTED_PARAMETER,
        ),
        (
            {"backend_parameters": ['--additional-config={"weight_nz_mode": 2}']},
            ("cuda",),
            None,
        ),
        (
            {"backend_version": "0.18.0", "env": {"VLLM_ASCEND_ENABLE_NZ": "1"}},
            ("cann",),
            engine_sleep.UNSUPPORTED_PARAMETER,
        ),
        ({}, ("rocm",), None),
        ({"backend": "SGLang", "backend_version": "0.5.12"}, ("cuda",), None),
        ({"backend": "SGLang", "backend_version": "0.5.12"}, ("rocm",), None),
        # What it releases its memory with does not exist there.
        (
            {"backend": "SGLang", "backend_version": "0.5.12"},
            ("cann",),
            engine_sleep.POOL_OBSTACLE_ACCELERATOR,
        ),
        ({"backend": "MindIE"}, ("cann",), engine_sleep.UNSUPPORTED_BACKEND),
        ({"backend": "llama-box"}, ("cuda",), engine_sleep.UNSUPPORTED_BACKEND),
        ({"backend": "vox-box"}, ("cuda",), engine_sleep.UNSUPPORTED_BACKEND),
        (
            {"categories": ["speech_to_text"]},
            ("cuda",),
            engine_sleep.POOL_OBSTACLE_ANSWERS,
        ),
        (
            {"backend_parameters": ["-tp", "2"]},
            ("cuda",),
            engine_sleep.UNSUPPORTED_MULTI_GPU,
        ),
        (
            {"backend_parameters": ["--no-enable-sleep-mode"]},
            ("cuda",),
            engine_sleep.UNSUPPORTED_DISABLED,
        ),
    ],
)
def test_only_what_cannot_work_keeps_a_pool_engine_from_sleeping(
    fields, devices, obstacle
):
    model = _model(**{"backend_version": "0.34.0", **fields})
    assert pool_sleep_obstacle(model, devices) == obstacle


@pytest.mark.parametrize(
    "fields, devices, warnings",
    [
        ({}, ("cuda",), []),
        # Which one it will be is not known here.
        ({"backend_version": None}, ("cuda",), []),
        ({"backend_version": "0.33.0"}, ("cuda",), ["untested_version"]),
        # It was seen to sleep on Ascend only.
        ({"backend_version": "0.35.0"}, ("cann",), ["ascend"]),
        ({"backend_version": "0.35.0"}, ("cuda",), ["untested_version"]),
        ({"backend_version": "0.35.0"}, (), ["untested_version"]),
        (
            {"backend_version": "0.35.0"},
            ("cuda", "cann"),
            ["ascend", "untested_version"],
        ),
        ({}, ("cuda", "cann"), ["ascend"]),
        ({}, ("rocm",), ["untested_accelerator"]),
        ({"backend": "SGLang", "backend_version": "0.5.12"}, ("cuda",), ["sglang"]),
        ({"lora_list": [LoraListEntry(lora_name="a")]}, ("cuda",), ["adapters"]),
        ({"backend_parameters": ["--enable_lora"]}, ("cuda",), ["adapters"]),
        ({"backend_parameters": ["--lora-modules a=/a"]}, ("cuda",), ["adapters"]),
        ({"backend_parameters": ["--no-enable-lora"]}, ("cuda",), []),
        (
            {"backend_parameters": ["--speculative-config.method eagle3"]},
            ("cuda",),
            ["speculative"],
        ),
        ({"backend_parameters": ["-sc", "{}"]}, ("cuda",), ["speculative"]),
        (
            {
                "backend": "SGLang",
                "backend_version": "0.5.12",
                "backend_parameters": [
                    "--lora-paths=a=/a",
                    "--speculative-algorithm=x",
                ],
            },
            ("cuda",),
            ["sglang", "adapters", "speculative"],
        ),
        ({"backend_parameters": ["--config=/x.yaml"]}, ("cuda",), ["config_file"]),
        ({"image_name": "mine", "backend_version": None}, ("cuda",), ["custom_image"]),
        ({"meta": {"takes_media": True}}, ("cuda",), ["only_text_checked"]),
        (
            {"meta": {"input_modalities": ["text", "image"]}},
            ("cuda",),
            ["only_text_checked"],
        ),
        ({"meta": {"input_modalities": ["text"]}}, ("cuda",), []),
    ],
)
def test_what_is_known_to_go_wrong_is_said(fields, devices, warnings):
    model = _model(**{"backend_version": "0.34.0", **fields})
    assert pool_sleep_warnings(model, devices) == warnings


@pytest.mark.parametrize(
    "fields, devices, unsure",
    [
        ({}, ["cuda"], False),
        ({"backend_version": None}, ["cuda"], False),
        ({"image_name": "mine"}, ["cuda"], True),
        ({"backend_version": "mine-custom"}, ["cuda"], True),
        ({}, ["cann"], True),
    ],
)
def test_only_some_engines_may_not_know_the_options(fields, devices, unsure):
    model = _model(**{"backend_version": "0.34.0", **fields})
    assert may_not_know_sleep(model, devices) is unsure


_SPECULATIVE = SpeculativeConfig(enabled=True, algorithm="ngram")


@pytest.mark.parametrize(
    "change, forgotten",
    [
        ({}, False),
        ({"replicas": 3}, False),
        # A form may write what is off in either way.
        ({"speculative_config": SpeculativeConfig(enabled=False)}, False),
        ({"image_name": "mine:2"}, True),
        ({"backend_version": "0.35.0"}, True),
        ({"backend_version": None}, True),
        ({"huggingface_repo_id": "org/other"}, True),
        ({"backend_parameters": ["--x"]}, True),
        ({"lora_list": [LoraListEntry(lora_name="a")]}, True),
        ({"speculative_config": _SPECULATIVE}, True),
        ({"resource_pool_id": "q"}, True),
    ],
)
@pytest.mark.parametrize("kept_as", ["pool_sleep_refusal", "pool_wake_mismatch"])
def test_what_turned_out_is_remembered_until_an_edit_may_change_it(
    kept_as, change, forgotten
):
    model = _model(image_name="mine:1", backend_version="0.34.0", resource_pool_id="p")
    model.scaling_status = ScalingStatus(
        displaced=2, **{kept_as: refuse_pool_sleep(model, "x")}
    )
    before = {name: getattr(model, name) for name in change}
    for name, value in change.items():
        setattr(model, name, value)
    known = pool_sleep_refused(model) == "x" or answered_differently(model)
    assert known is not forgotten
    status = drop_outdated_sleep(model)
    assert status == (ScalingStatus(displaced=2) if forgotten else None)
    # Taking the edit back does not bring it back.
    model.scaling_status = status or model.scaling_status
    for name, value in before.items():
        setattr(model, name, value)
    known = pool_sleep_refused(model) == "x" or answered_differently(model)
    assert known is not forgotten


@pytest.mark.parametrize(
    "started_with, ran, tells",
    [
        ({}, "0.34.0", True),
        # Its image does not say which version it is.
        ({}, None, True),
        ({"backend_version": None}, "0.34.0", True),
        ({"backend_version": "0.33.0"}, "0.33.0", False),
        ({"resource_pool_id": "q"}, "0.34.0", False),
        ({"speculative_config": _SPECULATIVE}, "0.34.0", False),
        ({"backend_parameters": ["--x"]}, "0.34.0", False),
    ],
)
def test_a_replica_started_before_an_edit_tells_nothing(started_with, ran, tells):
    now = {"backend_version": "0.34.0", "resource_pool_id": "p"}
    instance = new_model_instance(1, "m-1", 1)
    mark = pool_sleep_mark(_model(**{**now, **started_with}))
    instance.adapter_state = {POOL_SLEEP_ADAPTER: mark}
    instance.backend_version = ran
    assert tells_of_pool_sleep(_model(**now), instance) is tells


def test_an_engine_with_a_version_tells_nothing_once_none_is_chosen():
    """The version that ran is filled in before it does, so somebody took it out."""
    model = _model(resource_pool_id="p")
    instance = new_model_instance(1, "m-1", 1)
    instance.adapter_state = {POOL_SLEEP_ADAPTER: pool_sleep_mark(model)}
    instance.backend_version = "0.34.0"
    assert not tells_of_pool_sleep(model, instance)
