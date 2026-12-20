import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from transformers import PretrainedConfig
from gpustack.policies.base import Allocated
from gpustack.policies.candidate_selectors import (
    SGLangResourceFitSelector,
    VLLMResourceFitSelector,
)
from gpustack.policies.resource_view import ResourceView
from gpustack.policies.utils import should_skip_gpu_count_check
from gpustack.scheduler.evaluator import evaluate_model_metadata
from gpustack.scheduler import evaluator, scheduler
from tests.fixtures.workers.fixtures import (
    linux_nvidia_1_4090_24gx1,
    linux_nvidia_4_4080_16gx4,
    linux_nvidia_19_4090_24gx2,
)
from tests.utils.model import make_model, new_model
from gpustack.scheduler.scheduler import (
    UNSUPPORTED_MODEL_REMEDY,
    evaluate_pretrained_config,
    set_model_gpus_per_replica,
)
from gpustack.schemas.models import CategoryEnum, BackendEnum, ComputedResourceClaim
from gpustack.schemas.model_evaluations import ModelSpec


@pytest.fixture(autouse=True)
def offline_model_metadata(monkeypatch):
    fixtures = Path(__file__).parents[1] / "fixtures" / "model_configs"
    cases = json.loads((fixtures / "scheduler_cases.json").read_text())
    snapshots = {
        "microsoft/Phi-4-multimodal-instruct": "phi4mm.json",
        "Qwen/Qwen2-0.5B-Instruct": "qwen2.json",
        "deepseek-ai/DeepSeek-R1": "deepseek_v3.json",
    }
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)

    def forbidden(*args, **kwargs):
        pytest.fail("Scheduler tests must not use network or repository Python")

    def get_config_dict(repo_id, **kwargs):
        if repo_id in snapshots:
            return json.loads((fixtures / snapshots[repo_id]).read_text()), {}
        assert repo_id in cases, f"Missing configuration fixture: {repo_id}"
        return cases[repo_id], {}

    def read_repo_file_content(model, file_path, **kwargs):
        assert file_path == "model_index.json"
        if model.huggingface_repo_id == "Tongyi-MAI/Z-Image-Turbo":
            return cases[model.huggingface_repo_id]
        return None

    monkeypatch.setattr(
        PretrainedConfig, "get_config_dict", staticmethod(get_config_dict)
    )
    monkeypatch.setattr(
        "gpustack.utils.hub.read_repo_file_content", read_repo_file_content
    )
    monkeypatch.setattr(
        "huggingface_hub.HfApi.auth_check", lambda *args, **kwargs: None
    )
    monkeypatch.setattr("requests.Session.request", forbidden)
    monkeypatch.setattr("httpx.Client.send", forbidden)
    monkeypatch.setattr(
        "transformers.dynamic_module_utils.get_class_from_dynamic_module", forbidden
    )
    monkeypatch.setattr(
        "transformers.models.auto.configuration_auto.get_class_from_dynamic_module",
        forbidden,
    )


@pytest.mark.parametrize(
    "backend,version,image,compatible",
    [
        (None, None, None, True),
        (BackendEnum.VLLM, None, None, False),
        (BackendEnum.CUSTOM, None, None, True),
        (BackendEnum.VLLM, "custom-version", None, True),
        (BackendEnum.VLLM, None, "example/custom-vllm:latest", True),
    ],
)
@pytest.mark.asyncio
async def test_unknown_architecture_only_rejects_explicit_builtin_vllm(
    config, backend, version, image, compatible
):
    model = ModelSpec(
        source="huggingface",
        huggingface_repo_id="google-t5/t5-base",
        backend=backend,
        backend_version=version,
        image_name=image,
    )
    actual, messages = await evaluate_model_metadata(config, model, [])
    assert actual == compatible
    if not compatible:
        assert "Unsupported architecture: ['T5ForConditionalGeneration']" in messages[0]
    else:
        assert messages == []


@pytest.mark.asyncio
async def test_registered_architecture_passes_builtin_vllm(config):
    model = ModelSpec(
        source="huggingface",
        huggingface_repo_id="LiquidAI/LFM3-1.7B",
        backend=BackendEnum.VLLM,
    )
    assert await evaluate_model_metadata(config, model, []) == (True, [])
    assert model.categories == [CategoryEnum.LLM]


@pytest.mark.asyncio
async def test_unselected_backend_routes_gguf_to_gguf_evaluation(config, monkeypatch):
    model = ModelSpec(
        source="huggingface",
        huggingface_repo_id="LiquidAI/LFM3-1.7B-GGUF",
        huggingface_filename="model.gguf",
    )
    evaluate_gguf = AsyncMock()
    monkeypatch.setattr(scheduler, "evaluate_gguf_model", evaluate_gguf)
    assert await evaluate_model_metadata(config, model, []) == (True, [])
    evaluate_gguf.assert_awaited_once_with(
        model, workers=[], backend_family=BackendEnum.CUSTOM
    )
    assert model.backend is None


@pytest.mark.parametrize("backend", [None, BackendEnum.VLLM])
@pytest.mark.asyncio
async def test_diffusion_detection_precedes_text_architecture_check(config, backend):
    model = ModelSpec(
        source="huggingface",
        huggingface_repo_id="Tongyi-MAI/Z-Image-Turbo",
        backend=backend,
    )
    assert await evaluate_model_metadata(config, model, []) == (True, [])
    assert model.categories == [CategoryEnum.IMAGE]


@pytest.mark.parametrize(
    "backend",
    [
        None,
        BackendEnum.VLLM,
        BackendEnum.SGLANG,
        BackendEnum.ASCEND_MINDIE,
        BackendEnum.CUSTOM,
    ],
)
@pytest.mark.parametrize(
    "repo_id", ["microsoft/Phi-4-multimodal-instruct", "deepseek-ai/DeepSeek-R1"]
)
@pytest.mark.parametrize("trusted", [False, True])
@pytest.mark.asyncio
async def test_auto_map_does_not_determine_backend_compatibility(
    config, backend, repo_id, trusted
):
    parameters = ["--trust-remote-code"] if trusted else []
    model = ModelSpec(
        source="huggingface",
        huggingface_repo_id=repo_id,
        backend=backend,
        backend_parameters=parameters.copy(),
    )
    assert await evaluate_model_metadata(config, model, []) == (True, [])
    assert model.backend_parameters == parameters
    assert model.categories == [CategoryEnum.LLM]


@pytest.mark.parametrize("failure", [None, "environment", "kv_cache", "resources"])
@pytest.mark.parametrize("trusted", [False, True])
@pytest.mark.parametrize(
    "repo_id", ["microsoft/Phi-4-multimodal-instruct", "deepseek-ai/DeepSeek-R1"]
)
@pytest.mark.asyncio
async def test_auto_map_preserves_full_evaluation(
    config, monkeypatch, failure, trusted, repo_id
):
    parameters = ["--trust-remote-code"] if trusted else []
    model = ModelSpec(
        source="huggingface",
        huggingface_repo_id=repo_id,
        backend=BackendEnum.VLLM,
        backend_parameters=parameters.copy(),
    )
    worker = SimpleNamespace(id=1, cluster_id=1)
    candidate = SimpleNamespace(
        overcommit=False,
        subordinate_workers=None,
        computed_resource_claim=ComputedResourceClaim(ram=1024, vram={0: 4096}),
    )
    environment = AsyncMock(
        return_value=(
            (False, ["Environment incompatible"])
            if failure == "environment"
            else (True, [])
        )
    )
    kv_cache = AsyncMock(
        return_value=(
            (False, ["KV cache incompatible"]) if failure == "kv_cache" else (True, [])
        )
    )
    resources = AsyncMock(
        return_value=(
            (None, ["Not enough VRAM"]) if failure == "resources" else (candidate, [])
        )
    )
    monkeypatch.setattr(evaluator, "set_default_spec", AsyncMock(return_value=False))
    monkeypatch.setattr(evaluator, "set_gguf_model_file_path", AsyncMock())
    monkeypatch.setattr(
        evaluator, "evaluate_model_input", AsyncMock(return_value=(True, []))
    )
    monkeypatch.setattr(evaluator, "evaluate_environment", environment)
    monkeypatch.setattr(evaluator, "evaluate_hybrid_model_kv_cache", kv_cache)
    monkeypatch.setattr(scheduler, "find_candidate", resources)
    result = await evaluator.evaluate_model(config, None, model, [worker], [])
    assert result.compatible == (failure is None)
    assert not result.error
    environment.assert_awaited_once()
    assert kv_cache.await_count == (0 if failure == "environment" else 1)
    assert resources.await_count == (0 if failure in {"environment", "kv_cache"} else 1)
    if failure is None:
        assert result.resource_claim.model_dump() == {"ram": 1024, "vram": 4096}
        assert result.resource_claim_by_cluster_id == {1: result.resource_claim}
    else:
        assert result.resource_claim is None
        expected = {
            "environment": "Environment incompatible",
            "kv_cache": "KV cache incompatible",
            "resources": "Unable to find a schedulable worker for the model.",
        }
        assert result.compatibility_messages[0] == expected[failure]
    assert result.scheduling_messages == (
        ["Not enough VRAM"] if failure == "resources" else []
    )
    assert len(result.compatibility_messages) == int(failure is not None)
    assert model.backend_parameters == parameters


@pytest.mark.asyncio
async def test_model_without_remote_code_declaration_has_no_hint(config):
    model = ModelSpec(
        source="huggingface",
        huggingface_repo_id="Qwen/Qwen2-0.5B-Instruct",
        backend=BackendEnum.VLLM,
    )
    assert await evaluate_model_metadata(config, model, []) == (True, [])


@pytest.mark.parametrize(
    "case_name, model, expect_error, expect_error_match, expect_categories",
    [
        (
            # Metadata inspection does not require executing custom model code.
            "custom_code_without_trust_remote_code",
            new_model(
                1,
                "test_name",
                1,
                huggingface_repo_id="microsoft/Phi-4-multimodal-instruct",
                backend=BackendEnum.VLLM,
                backend_parameters=[],
            ),
            None,
            None,
            ["LLM"],
        ),
        (
            # Inference trust flags do not change metadata inspection.
            "custom_code_with_trust_remote_code",
            new_model(
                1,
                "test_name",
                1,
                huggingface_repo_id="microsoft/Phi-4-multimodal-instruct",
                backend=BackendEnum.VLLM,
                backend_parameters=["--trust-remote-code"],
            ),
            None,
            None,
            ["LLM"],
        ),
        (
            # Checkpoint:
            # The model is of an unsupported architecture.
            # This should raise a ValueError with a specific message.
            "unsupported_architecture",
            new_model(
                1,
                "test_name",
                1,
                huggingface_repo_id="google-t5/t5-base",
                backend=BackendEnum.VLLM,
                backend_parameters=[],
            ),
            ValueError,
            "Unsupported architecture:",
            None,
        ),
        (
            # Checkpoint:
            # The model is of an unsupported architecture using custom backend.
            # This should pass without errors.
            "pass_unsupported_architecture_custom_backend",
            new_model(
                1,
                "test_name",
                1,
                huggingface_repo_id="google-t5/t5-base",
                backend=BackendEnum.CUSTOM,
                backend_parameters=[],
            ),
            None,
            None,
            None,
        ),
        (
            # Checkpoint:
            # The model is of an unsupported architecture using custom backend version.
            # This should pass without errors.
            "pass_unsupported_architecture_custom_backend_version",
            new_model(
                1,
                "test_name",
                1,
                huggingface_repo_id="google-t5/t5-base",
                backend=BackendEnum.VLLM,
                backend_version="custom_version",
                backend_parameters=[],
            ),
            None,
            None,
            None,
        ),
        (
            # Checkpoint:
            # The model is of an unsupported architecture using a custom image.
            # This should pass without errors.
            "pass_unsupported_architecture_custom_image",
            new_model(
                1,
                "test_name",
                1,
                huggingface_repo_id="google-t5/t5-base",
                backend=BackendEnum.VLLM,
                image_name="vllm/vllm-openai:nightly",
                backend_parameters=[],
            ),
            None,
            None,
            None,
        ),
        (
            # Checkpoint:
            # The model is of a supported architecture.
            # This should pass without errors.
            "supported_architecture",
            new_model(
                1,
                "test_name",
                1,
                huggingface_repo_id="Qwen/Qwen2-0.5B-Instruct",
                backend=BackendEnum.VLLM,
                backend_parameters=[],
            ),
            None,
            None,
            ["LLM"],
        ),
        (
            # Custom configuration metadata supports classification without imports.
            "custom_architecture_without_repository_imports",
            new_model(
                1,
                "test_name",
                1,
                huggingface_repo_id="deepseek-ai/DeepSeek-OCR",
                backend=BackendEnum.VLLM,
                backend_parameters=["--trust-remote-code"],
            ),
            None,
            None,
            ["LLM"],
        ),
        (
            # Checkpoint:
            # Image model.
            # This should pass without errors.
            "pass_image_model",
            new_model(
                1,
                "test_name",
                1,
                huggingface_repo_id="Tongyi-MAI/Z-Image-Turbo",
                backend=BackendEnum.SGLANG,
                backend_parameters=[],
                categories=[CategoryEnum.IMAGE],
            ),
            None,
            None,
            ["IMAGE"],
        ),
    ],
)
@pytest.mark.asyncio
async def test_evaluate_pretrained_config(
    config, case_name, model, expect_error, expect_error_match, expect_categories
):
    try:
        if expect_error:
            with pytest.raises(expect_error, match=expect_error_match):
                await evaluate_pretrained_config(model)
        else:
            await evaluate_pretrained_config(model)
            if expect_categories:
                assert model.categories == [CategoryEnum[c] for c in expect_categories]
    except AssertionError as e:
        raise AssertionError(f"Test case '{case_name}' failed: {e}") from e


@pytest.mark.parametrize(
    "case_name, model, expect_compatible, expect_error_match",
    [
        (
            # Checkpoint:
            # The model is of an unsupported architecture.
            # This should raise a ValueError with a specific message.
            "unsupported_architecture",
            new_model(
                1,
                "test_name",
                1,
                huggingface_repo_id="google-t5/t5-base",
                backend=BackendEnum.VLLM,
                backend_parameters=[],
            ),
            False,
            [
                f"Unsupported architecture: ['T5ForConditionalGeneration']. {UNSUPPORTED_MODEL_REMEDY}"
            ],
        ),
        (
            # Checkpoint:
            # The model is of an unsupported architecture but config environment variable set to skip evaluation.
            # This should return compatible.
            "pass_evaluation_skip",
            new_model(
                1,
                "test_name",
                1,
                huggingface_repo_id="google-t5/t5-base",
                backend=BackendEnum.VLLM,
                backend_parameters=[],
                env={"GPUSTACK_SKIP_MODEL_EVALUATION": "1"},
            ),
            True,
            [],
        ),
    ],
)
@pytest.mark.asyncio
async def test_evaluate_model_metadata(
    config, case_name, model, expect_compatible, expect_error_match
):
    try:
        actual_compatible, actual_error = await evaluate_model_metadata(
            config, model, []
        )
        assert (
            actual_compatible == expect_compatible
        ), f"Expected compatibility: {expect_compatible}, but got: {actual_compatible}. Error: {actual_error}"
        assert (
            expect_error_match == actual_error
        ), f"Expected error message: {expect_error_match}, but got: {actual_error}"
    except AssertionError as e:
        raise AssertionError(f"Test case '{case_name}' failed: {e}") from e


# --- issue #5089: GPUSTACK_SKIP_GPU_COUNT_CHECK bypass ---------------------

_MANUAL_8_GPU_IDS = [f"w22:cuda:{i}" for i in range(8)]
_TP8_DP2_DPL1 = [
    "--tensor-parallel-size=8",
    "--data-parallel-size=2",
    "--data-parallel-size-local=1",
]


@pytest.mark.parametrize(
    "case_name, manual_select, env, expected",
    [
        (
            "no_gpu_selector_env_set",
            False,
            {"GPUSTACK_SKIP_GPU_COUNT_CHECK": "1"},
            False,
        ),
        ("manual_no_env", True, None, False),
        ("manual_env_1", True, {"GPUSTACK_SKIP_GPU_COUNT_CHECK": "1"}, True),
        ("manual_env_true", True, {"GPUSTACK_SKIP_GPU_COUNT_CHECK": "TRUE"}, True),
        ("manual_env_yes", True, {"GPUSTACK_SKIP_GPU_COUNT_CHECK": "yes"}, True),
        ("manual_env_on", True, {"GPUSTACK_SKIP_GPU_COUNT_CHECK": "on"}, True),
        ("manual_dp", True, {"GPUSTACK_MANUAL_DP": "1"}, True),
        ("manual_dp_false", True, {"GPUSTACK_MANUAL_DP": "false"}, False),
        ("automatic_dp", False, {"GPUSTACK_MANUAL_DP": "1"}, False),
        ("manual_env_0", True, {"GPUSTACK_SKIP_GPU_COUNT_CHECK": "0"}, False),
        ("manual_env_false", True, {"GPUSTACK_SKIP_GPU_COUNT_CHECK": "false"}, False),
        ("manual_env_empty", True, {"GPUSTACK_SKIP_GPU_COUNT_CHECK": ""}, False),
    ],
)
def test_should_skip_gpu_count_check(case_name, manual_select, env, expected):
    model = make_model(
        gpus_per_replica=8,
        gpu_ids=_MANUAL_8_GPU_IDS if manual_select else None,
        backend=BackendEnum.VLLM.value,
        env=env,
    )
    assert should_skip_gpu_count_check(model) is expected, f"case '{case_name}' failed"


@pytest.mark.parametrize(
    "case_name, env, expected",
    [
        # world_size = tp*dp = 16 takes precedence by default.
        ("default", None, 16),
        # Bypass on: honor the manual selection (8 GPUs / 1 replica).
        ("skip", {"GPUSTACK_SKIP_GPU_COUNT_CHECK": "1"}, 8),
        ("manual_dp", {"GPUSTACK_MANUAL_DP": "1"}, 8),
    ],
)
@pytest.mark.parametrize("backend", [None, BackendEnum.VLLM.value])
def test_set_model_gpus_per_replica_skip_gpu_count_check(
    case_name, env, expected, backend
):
    model = make_model(
        gpus_per_replica=None,
        gpu_ids=_MANUAL_8_GPU_IDS,
        repo_id="deepseek-ai/DeepSeek-R1",
        backend=backend,
        backend_parameters=_TP8_DP2_DPL1,
        env=env,
    )
    set_model_gpus_per_replica(model)
    assert model.gpu_selector.gpus_per_replica == expected, f"case '{case_name}' failed"


def test_pd_default_width_accounts_for_every_engine_sharing_the_pool():
    from gpustack.schemas.models import RoleSpec

    model = make_model(
        gpus_per_replica=None,
        gpu_ids=_MANUAL_8_GPU_IDS,
        backend=BackendEnum.VLLM,
        roles=[
            RoleSpec(name="prefill", replicas=2),
            RoleSpec(name="decode", replicas=2),
            RoleSpec(name="router"),
        ],
    )
    assert set_model_gpus_per_replica(model)
    assert model.gpu_selector.gpus_per_replica == 2


def _build_selector_for_set_gpu_count(model) -> VLLMResourceFitSelector:
    # Bypass __init__ to exercise _set_gpu_count in isolation.
    selector = VLLMResourceFitSelector.__new__(VLLMResourceFitSelector)
    selector._model = model
    selector._backend_family = BackendEnum.VLLM
    selector._gpu_count = 0
    selector._selected_gpu_workers = []
    selector._selected_gpu_indexes_by_gpu_type_and_worker = {}
    return selector


def test_legacy_count_only_selector_does_not_pin_automatic_placement():
    model = make_model(gpus_per_replica=8, gpu_ids=[], backend=BackendEnum.VLLM)
    selector = _build_selector_for_set_gpu_count(model)
    selector._set_gpu_count()
    assert not selector._gpu_count
    assert scheduler.model_gpus_per_replica(model) is None
    assert not set_model_gpus_per_replica(model)
    assert model.gpu_selector.gpus_per_replica == 8


def test_set_gpu_count_mismatch_raises_by_default():
    model = make_model(
        gpus_per_replica=8,
        gpu_ids=_MANUAL_8_GPU_IDS,
        backend=BackendEnum.VLLM.value,
    )
    selector = _build_selector_for_set_gpu_count(model)
    with pytest.raises(ValueError, match="does not match the world size"):
        selector._set_gpu_count(world_size=16, strategies=["tp", "dp"])


@pytest.mark.parametrize(
    'flag', ['GPUSTACK_SKIP_GPU_COUNT_CHECK', 'GPUSTACK_MANUAL_DP']
)
def test_set_gpu_count_mismatch_bypassed(flag):
    model = make_model(
        gpus_per_replica=8,
        gpu_ids=_MANUAL_8_GPU_IDS,
        backend=BackendEnum.VLLM.value,
        env={flag: "1"},
    )
    selector = _build_selector_for_set_gpu_count(model)
    selector._set_gpu_count(world_size=16, strategies=["tp", "dp"])
    # Keeps the manual selection count instead of overwriting with world_size.
    assert selector._gpu_count == 8


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "backend,reserved,command,parameters,fraction",
    [
        (None, 0, None, [], 0.9),
        ("", 0, None, [], 0.9),
        (BackendEnum.VLLM, 0, None, [], 0.9),
        (None, 12, None, [], None),
        (BackendEnum.VLLM, 12, None, [], None),
        (None, 12, None, ["--gpu-memory-utilization=0.4"], 0.4),
        (None, 12, "vllm serve --gpu-memory-utilization 0.4", [], 0.4),
        (None, 12, "vllm serve m \\\n  --gpu-memory-utilization 0.4", [], 0.4),
        (
            None,
            2,
            "vllm serve m --served-model-name=[canary --gpu-memory-utilization 0.95",
            [],
            None,
        ),
        (
            None,
            12,
            """vllm serve m --lora-modules '{"name":"a b","path":"/m"}' """
            "--gpu-memory-utilization 0.4",
            [],
            0.4,
        ),
        (None, 12, "{{model_path}} --gpu_memory_utilization=0.4", [], 0.4),
        (None, 12, "{{model_path}} --gpu-memory-utilization {{MY_UTIL}}", [], 0.4),
        (
            None,
            12,
            "{{model_path}} --gpu-memory-utilization=0.4",
            ["--gpu_memory_utilization=0.95"],
            None,
        ),
        (
            None,
            12,
            "vllm serve --gpu-memory-utilization 0.95",
            ["--gpu-memory-utilization=0.4"],
            0.4,
        ),
        (
            None,
            12,
            None,
            ["--gpu-memory-utilization=0.4", "--gpu-memory-utilization=0.95"],
            None,
        ),
    ],
)
async def test_default_vllm_reserves_the_engine_fraction(
    config, backend, reserved, command, parameters, fraction
):
    worker = linux_nvidia_1_4090_24gx1()
    gpu = worker.status.gpu_devices[0]
    model = make_model(
        repo_id="Qwen/Qwen2-0.5B-Instruct",
        backend=backend,
        categories=[],
        run_command=command,
        backend_parameters=parameters,
        env={"GPUSTACK_MODEL_VRAM_CLAIM": str(4 * 1024**3), "MY_UTIL": "0.4"},
    )
    view = ResourceView(
        [], {worker.id: Allocated(ram=0, vram={gpu.index: reserved * 1024**3})}
    )
    selector = scheduler.build_candidate_selector(config, model, [], resource_view=view)
    candidates = await selector.select_candidates([worker])

    assert model.backend == backend
    if fraction is None:
        assert not candidates
    else:
        assert len(candidates) == 1
        assert candidates[0].computed_resource_claim.vram == {
            gpu.index: int(gpu.memory.total * fraction)
        }


@pytest.mark.asyncio
async def test_evaluation_returns_the_deferred_text_pool_width(config, monkeypatch):
    worker = linux_nvidia_4_4080_16gx4()
    worker.cluster_id = 1
    model = ModelSpec(
        source="huggingface",
        huggingface_repo_id="Qwen/Qwen2-0.5B-Instruct",
        gpu_selector={"gpu_ids": [f"{worker.name}:cuda:{i}" for i in range(4)]},
        backend_parameters=["--tp=2"],
        distributed_inference_across_workers=True,
        env={"GPUSTACK_MODEL_VRAM_CLAIM": str(4 * 1024**3)},
    )
    monkeypatch.setattr(
        evaluator, "get_catalog_spec_by_source_key", AsyncMock(return_value=None)
    )
    monkeypatch.setattr(
        "gpustack.routes.models.WorkerService.get_by_cluster_id_name",
        AsyncMock(return_value=worker),
    )
    monkeypatch.setattr(
        evaluator, "evaluate_environment", AsyncMock(return_value=(True, []))
    )
    monkeypatch.setattr(scheduler, "placement_worker_filters", lambda *a, **kw: [])
    result = await evaluator.evaluate_model(
        config,
        None,
        model,
        [worker],
        [],
        cluster_id=worker.cluster_id,
        backend_families={},
        resource_view=ResourceView([]),
    )
    assert result.compatible, result.compatibility_messages
    assert result.default_spec is not None
    assert result.default_spec.gpu_selector.gpus_per_replica == 2
    assert model.backend is None


@pytest.mark.asyncio
@pytest.mark.parametrize("width", [None, 2, 4])
async def test_unclassified_pool_waits_for_diffusion_detection(
    config, monkeypatch, width
):
    worker = linux_nvidia_19_4090_24gx2()
    model = ModelSpec(
        source="huggingface",
        huggingface_repo_id="Tongyi-MAI/Z-Image-Turbo",
        categories=[],
        gpu_selector={
            "gpu_ids": [f"{worker.name}:cuda:{i}" for i in range(2)],
            "gpus_per_replica": width,
        },
        backend_parameters=["--tensor-parallel-size=4"],
        env={"GPUSTACK_MODEL_VRAM_CLAIM": str(4 * 1024**3)},
    )
    monkeypatch.setattr(
        evaluator, "get_catalog_spec_by_source_key", AsyncMock(return_value=None)
    )
    monkeypatch.setattr(
        "gpustack.routes.models.WorkerService.get_by_cluster_id_name",
        AsyncMock(return_value=worker),
    )
    await evaluator.set_default_spec(None, model, [worker], backend_families={})
    valid, messages = await evaluator.evaluate_model_input(
        None, model, cluster_id=1, backend_families={}
    )
    if width == 4:
        assert not valid and "gpus_per_replica" in messages[0]
        assert model.gpu_selector.gpus_per_replica == 4
        return
    assert valid, messages
    assert model.gpu_selector.gpus_per_replica == width
    assert await evaluate_model_metadata(config, model, [worker]) == (True, [])
    assert model.categories == [CategoryEnum.IMAGE]
    assert model.gpu_selector.gpus_per_replica == 2
    selector = scheduler.build_candidate_selector(
        config, model, [], resource_view=ResourceView([])
    )
    assert isinstance(selector, scheduler.VLLMOmniResourceFitSelector)
    [candidate] = await selector.select_candidates([worker])
    assert candidate.overcommit
    assert candidate.gpu_indexes == [0, 1]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "width,command,parameters,tp,pp",
    [
        (None, "--tensor-parallel-size 2", ["--pipeline-parallel-size=2"], 2, 2),
        (4, "--tensor-parallel-size 2", ["--pipeline-parallel-size=2"], 2, 2),
        (None, "--pp 2 --tp 1", ["--tensor_parallel_size=2"], 2, 2),
        (2, "--tp 1", ["--served-model-name=demo"], 2, 1),
    ],
)
async def test_implicit_vllm_parallelism_matches_the_worker(
    config, width, command, parameters, tp, pp
):
    worker = linux_nvidia_4_4080_16gx4()
    model = make_model(
        repo_id="Qwen/Qwen2-0.5B-Instruct",
        gpu_ids=[f"{worker.name}:cuda:{i}" for i in range(4)],
        gpus_per_replica=width,
        run_command="{{model_path}} " + command,
        backend_parameters=parameters,
        env={"GPUSTACK_MODEL_VRAM_CLAIM": str(4 * 1024**3)},
    )
    assert set_model_gpus_per_replica(model) == (width is None)
    assert model.gpu_selector.gpus_per_replica == tp * pp
    selector = scheduler.build_candidate_selector(
        config, model, [], resource_view=ResourceView([])
    )
    [candidate] = await selector.select_candidates([worker])
    assert len(set(candidate.gpu_indexes)) == tp * pp
    assert candidate.parallelism == {"tp": tp, "pp": pp, "dp": 1}


@pytest.mark.asyncio
@pytest.mark.parametrize("parameters,expected", [([], 2), (["--tp=1"], 1)])
async def test_implicit_pool_without_metadata_shares_gpus_between_replicas(
    config, monkeypatch, parameters, expected
):
    worker = linux_nvidia_4_4080_16gx4()
    model = make_model(
        repo_id="Qwen/Qwen2-0.5B-Instruct",
        categories=[],
        gpu_ids=[f"{worker.name}:cuda:{i}" for i in range(4)],
        gpus_per_replica=None,
        backend_parameters=parameters,
        env={"GPUSTACK_MODEL_VRAM_CLAIM": str(4 * 1024**3)},
    )
    model.replicas = 2
    monkeypatch.setattr(
        evaluator, "get_catalog_spec_by_source_key", AsyncMock(return_value=None)
    )
    await evaluator.set_default_spec(None, model, [worker], backend_families={})
    selector = scheduler.build_candidate_selector(
        config, model, [], resource_view=ResourceView([])
    )
    candidates = await selector.select_candidates([worker])
    assert candidates
    assert {len(c.gpu_indexes) for c in candidates} == {expected}
    assert model.gpu_selector.gpus_per_replica is None


def test_default_vllm_uses_parallelism_to_size_a_manual_gpu_pool(config):
    model = make_model(
        gpu_ids=_MANUAL_8_GPU_IDS[:4],
        gpus_per_replica=None,
        backend_parameters=["--tensor-parallel-size=2"],
    )
    assert set_model_gpus_per_replica(model)
    assert model.gpu_selector.gpus_per_replica == 2
    selector = scheduler.build_candidate_selector(
        config, model, [], resource_view=ResourceView([])
    )
    assert isinstance(selector, VLLMResourceFitSelector)
    assert model.backend is None


@pytest.mark.asyncio
@pytest.mark.parametrize("evaluate", [True, False])
async def test_default_vllm_sizes_a_manual_pool_without_metadata(
    config, monkeypatch, evaluate
):
    worker = linux_nvidia_19_4090_24gx2()
    model = make_model(
        gpu_ids=[f"{worker.name}:cuda:{i}" for i in range(2)],
        gpus_per_replica=None,
        backend_parameters=["--tp=1", "--tokenizer-mode=mistral"],
        env={"GPUSTACK_MODEL_VRAM_CLAIM": str(4 * 1024**3)},
    )
    missing = AsyncMock(side_effect=ValueError("unknown architecture"))
    monkeypatch.setattr(scheduler, "get_pretrained_config_with_workers", missing)
    monkeypatch.setattr(
        "gpustack.policies.candidate_selectors.base_candidate_selector."
        "get_pretrained_config_with_workers",
        missing,
    )
    if evaluate:
        assert await evaluate_pretrained_config(model, [worker])
        assert model.gpu_selector.gpus_per_replica == 1
    monkeypatch.setattr(scheduler, "placement_worker_filters", lambda *a, **kw: [])
    candidate, messages = await scheduler.find_candidate(
        None, config, model, [worker], [], resource_view=ResourceView([])
    )
    assert candidate is not None, messages
    assert len(candidate.gpu_indexes) == 1


@pytest.mark.asyncio
async def test_default_vllm_reports_conflicting_saved_gpu_width(config, monkeypatch):
    worker = linux_nvidia_1_4090_24gx1()
    model = make_model(
        gpu_ids=[f"{worker.name}:cuda:{i}" for i in range(4)],
        gpus_per_replica=4,
        backend_parameters=["--tp=2"],
    )
    monkeypatch.setattr(scheduler, "placement_worker_filters", lambda *a, **kw: [])
    candidate, messages = await scheduler.find_candidate(
        None, config, model, [worker], [], resource_view=ResourceView([])
    )
    assert candidate is None
    assert "vLLM" in messages[0]
    assert "selected gpu count (4) does not match the world size (2)" in messages[0]
    assert model.gpu_selector.gpus_per_replica == 4


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error", [ValueError("unknown architecture"), TimeoutError(), OSError(), None]
)
async def test_default_vllm_keeps_placement_if_metadata_reread_fails(
    config, monkeypatch, error
):
    worker = linux_nvidia_1_4090_24gx1()
    model = make_model(repo_id="Qwen/Qwen2-0.5B-Instruct", categories=[])
    assert await evaluate_pretrained_config(model, [worker])
    weights = MagicMock(return_value=1024**3)
    monkeypatch.setattr("gpustack.policies.utils.get_model_weight_size", weights)
    monkeypatch.setattr(
        "gpustack.policies.candidate_selectors.base_candidate_selector."
        "get_pretrained_config_with_workers",
        AsyncMock(side_effect=error, return_value=None),
    )
    selector = scheduler.build_candidate_selector(
        config, model, [], resource_view=ResourceView([])
    )
    [candidate] = await selector.select_candidates([worker])
    weights.assert_called_once()
    gpu = worker.status.gpu_devices[0]
    assert candidate.computed_resource_claim.vram == {
        gpu.index: int(gpu.memory.total * 0.9)
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "backend,error",
    [
        (BackendEnum.VLLM, ValueError("unknown architecture")),
        (BackendEnum.VLLM, TimeoutError()),
        (BackendEnum.VLLM, OSError()),
        (None, RuntimeError("unexpected failure")),
    ],
)
async def test_selector_preserves_required_metadata_errors(
    config, monkeypatch, backend, error
):
    monkeypatch.setattr(
        "gpustack.policies.candidate_selectors.base_candidate_selector."
        "get_pretrained_config_with_workers",
        AsyncMock(side_effect=error),
    )
    selector = scheduler.build_candidate_selector(
        config, make_model(backend=backend), [], resource_view=ResourceView([])
    )
    with pytest.raises(ValueError, match="Failed to parse model"):
        await selector.select_candidates([linux_nvidia_1_4090_24gx1()])


@pytest.mark.parametrize(
    "categories,parameters,command,expected,width",
    [
        (
            [CategoryEnum.LLM],
            ["--omni"],
            None,
            scheduler.VLLMOmniResourceFitSelector,
            2,
        ),
        (
            [CategoryEnum.LLM],
            [],
            "{{model_path}} --omni",
            scheduler.CustomBackendResourceFitSelector,
            None,
        ),
        (
            [CategoryEnum.LLM, CategoryEnum.IMAGE],
            [],
            None,
            scheduler.VLLMOmniResourceFitSelector,
            2,
        ),
        (
            [CategoryEnum.LLM],
            [],
            None,
            scheduler.VLLMResourceFitSelector,
            2,
        ),
        (
            [CategoryEnum.EMBEDDING],
            [],
            None,
            scheduler.CustomBackendResourceFitSelector,
            None,
        ),
        (
            [CategoryEnum.RERANKER],
            [],
            None,
            scheduler.CustomBackendResourceFitSelector,
            None,
        ),
        (
            [CategoryEnum.SPEECH_TO_TEXT],
            [],
            None,
            scheduler.CustomBackendResourceFitSelector,
            None,
        ),
    ],
)
def test_omitted_backend_uses_engine_selector_for_supported_vllm_models(
    config, categories, parameters, command, expected, width
):
    model = make_model(
        categories=categories,
        backend_parameters=[*parameters, "--tp=2"],
        run_command=command,
    )
    selector = scheduler.build_candidate_selector(
        config, model, [], resource_view=ResourceView([])
    )
    assert type(selector) is expected
    assert scheduler.model_gpus_per_replica(model) == width
    assert model.backend is None


@pytest.mark.parametrize(
    "backend,family",
    [
        (BackendEnum.VLLM, None),
        ("vendor-vllm", BackendEnum.VLLM),
        ("vendor-vllm", None),
    ],
)
@pytest.mark.parametrize(
    "parameters,categories,omni",
    [
        ([], [CategoryEnum.LLM], False),
        (["--omni"], [CategoryEnum.LLM], True),
        (["--omni=0"], [CategoryEnum.LLM], False),
        ([], [CategoryEnum.IMAGE], True),
        ([], [CategoryEnum.TEXT_TO_SPEECH], True),
    ],
)
def test_vllm_family_uses_engine_selector_for_non_omni_models(
    config, backend, family, parameters, categories, omni
):
    from gpustack.policies.candidate_selectors.custom_backend_resource_fit_selector import (
        CustomBackendResourceFitSelector,
    )
    from gpustack.policies.candidate_selectors.vllm_omni_resource_fit_selector import (
        VLLMOmniResourceFitSelector,
    )

    model = new_model(
        1,
        "model",
        backend=backend,
        backend_parameters=parameters,
        categories=categories,
        huggingface_repo_id="test/model",
    )
    selector = scheduler.build_candidate_selector(
        config,
        model,
        [],
        resource_view=ResourceView([]),
        backend_family=family or backend,
    )
    vllm = backend == BackendEnum.VLLM or family == BackendEnum.VLLM
    if vllm and not omni:
        assert type(selector) is VLLMResourceFitSelector
    elif vllm and omni:
        assert type(selector) is VLLMOmniResourceFitSelector
    else:
        assert type(selector) is CustomBackendResourceFitSelector
    assert model.backend == backend


@pytest.mark.parametrize("sliced", [False, True])
def test_independent_backend_gpu_type_selectors_receive_family(config, sliced):
    from gpustack.schemas.models import GPUTypeSelector

    model = new_model(
        1,
        "custom-vllm",
        backend="vendor-vllm",
        huggingface_repo_id="test/model",
        owner_principal_id=42,
        backend_parameters=["--tensor-parallel-size=2"],
        gpu_type_selector=GPUTypeSelector(
            type="pool-a100",
            accelerator_sliced_cores_percentage=50 if sliced else 0,
            accelerator_sliced_memory_percentage=50 if sliced else 0,
        ),
    )
    families = {42: {"vendor-vllm": BackendEnum.VLLM}}
    selector = scheduler.build_candidate_selector(
        config,
        model,
        [],
        resource_view=ResourceView([]),
        backend_family=BackendEnum.VLLM,
        families_by_owner=families,
    )

    assert selector._backend_family == BackendEnum.VLLM
    assert selector._families_by_owner == families
    if sliced:
        assert type(selector) is scheduler.VGPUResourceFitSelector
    else:
        assert type(selector) is scheduler.InstanceTypeWholeCardSelector
        assert selector._cards_per_member() == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("family", [None, BackendEnum.SGLANG])
async def test_independent_sglang_environment_applies_engine_gpu_requirement(family):
    from gpustack_runtime.detector import ManufacturerEnum

    model = new_model(
        1, "model", backend="vendor-sglang", huggingface_repo_id="test/model"
    )
    backend_families = {model.backend: family} if family else {}
    gpu = SimpleNamespace(
        vendor=ManufacturerEnum.NVIDIA.value,
        name="T4",
        compute_capability="7.5",
    )
    workers = [SimpleNamespace(status=SimpleNamespace(gpu_devices=[gpu]))]
    compatible, messages = await evaluator.evaluate_environment(
        model, workers, backend_families=backend_families
    )
    assert compatible is (family is None)
    if family:
        assert "compute capability 8.0 or higher" in messages[0]
        gpu.compute_capability = "8.0"
        assert await evaluator.evaluate_environment(
            model, workers, backend_families=backend_families
        ) == (True, [])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case,has_roles,message",
    [
        ("fallthrough", True, "No suitable workers.\nDetails:\n"),
        ("resolve", False, "Failed to find candidate: resolve"),
        ("resolve", True, None),
        ("group", True, None),
        ("find", True, "Failed to find candidate: find"),
        ("no-workers", True, "No available workers"),
        ("no-model", True, "Model not found"),
    ],
)
async def test_schedule_backend_resolution_preserves_placement_boundaries(
    config, monkeypatch, case, has_roles, message
):
    from gpustack.schemas.models import (
        Model,
        ModelInstance,
        ModelInstanceStateEnum,
        RoleSpec,
    )
    from tests.utils.model import new_model_instance

    model = new_model(
        1, "model", backend="vendor-vllm", huggingface_repo_id="test/model"
    )
    if has_roles:
        model.roles = [RoleSpec(name="decode")]
    instance = new_model_instance(
        1, "instance", model.id, state=ModelInstanceStateEnum.ANALYZING
    )
    instance.role = "decode" if has_roles else None
    runner = scheduler.Scheduler(config)
    runner._try_schedule_group = AsyncMock(
        return_value=False, side_effect=RuntimeError(case) if case == "group" else None
    )
    resolve = AsyncMock(side_effect=RuntimeError(case) if case == "resolve" else None)
    find = AsyncMock(
        return_value=(None, []),
        side_effect=RuntimeError(case) if case == "find" else None,
    )
    update = AsyncMock()
    monkeypatch.setattr(scheduler, "async_session", MagicMock())
    monkeypatch.setattr(
        scheduler.Worker,
        "all",
        AsyncMock(return_value=[] if case == "no-workers" else [object()]),
    )
    monkeypatch.setattr(
        Model,
        "one_by_id",
        AsyncMock(return_value=None if case == "no-model" else model),
    )
    monkeypatch.setattr(ModelInstance, "one_by_id", AsyncMock(return_value=instance))
    monkeypatch.setattr(ModelInstance, "all", AsyncMock(return_value=[instance]))
    monkeypatch.setattr(scheduler, "resolve_scheduling_backend_families", resolve)
    monkeypatch.setattr(scheduler, "find_candidate", find)
    monkeypatch.setattr(
        scheduler, "_lock_scheduling_instances", AsyncMock(return_value=[instance])
    )
    monkeypatch.setattr(
        scheduler,
        "ModelInstanceService",
        lambda _session: SimpleNamespace(update=update),
    )

    if message is None:
        with pytest.raises(RuntimeError, match=case):
            await runner._schedule_one(instance)
        assert instance.state == ModelInstanceStateEnum.ANALYZING
        update.assert_not_awaited()
    else:
        await runner._schedule_one(instance)
        assert instance.state == ModelInstanceStateEnum.PENDING
        assert instance.state_message == message
        update.assert_awaited_once_with(instance)

    assert resolve.await_count == (case not in ("no-workers", "no-model"))
    assert runner._try_schedule_group.await_count == (
        case in ("fallthrough", "group", "find")
    )
    assert find.await_count == (case in ("fallthrough", "find"))


@pytest.mark.parametrize("category", [CategoryEnum.LLM, CategoryEnum.IMAGE])
def test_independent_sglang_uses_engine_selector_and_world_size(config, category):
    model = make_model(
        backend="vendor-sglang",
        categories=[category],
        gpu_ids=["worker:cuda:0", "worker:cuda:1", "worker:cuda:2"],
        gpus_per_replica=None,
        backend_parameters=["--tp=3"],
    )
    assert set_model_gpus_per_replica(model, backend_family=BackendEnum.SGLANG)
    assert model.gpu_selector.gpus_per_replica == 3
    selector = scheduler.build_candidate_selector(
        config,
        model,
        [],
        resource_view=ResourceView([]),
        backend_family=BackendEnum.SGLANG,
    )
    assert isinstance(selector, SGLangResourceFitSelector)
    assert model.backend == "vendor-sglang"

    model.gpu_selector = None
    selector = scheduler.build_candidate_selector(
        config,
        model,
        [],
        resource_view=ResourceView([]),
        backend_family=BackendEnum.SGLANG,
    )
    assert selector.should_skip_candidate_func(
        selector.find_multi_worker_multi_gpu_candidates
    ) is (category == CategoryEnum.IMAGE)
