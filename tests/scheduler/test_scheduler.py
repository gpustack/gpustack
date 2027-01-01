import json
from contextlib import asynccontextmanager
from datetime import datetime, timezone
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
)
from tests.utils.model import make_model, new_model, new_model_instance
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


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "repo_id,pool_size,tp,category",
    [
        ("Tongyi-MAI/Z-Image-Turbo", 2, 4, CategoryEnum.IMAGE),
        ("Qwen/Qwen2-0.5B-Instruct", 4, 2, CategoryEnum.LLM),
    ],
)
async def test_unselected_backend_sizes_manual_pool_after_classification(
    config, monkeypatch, repo_id, pool_size, tp, category
):
    monkeypatch.setattr(
        evaluator, "load_backend_definition", AsyncMock(return_value=None)
    )
    worker = linux_nvidia_4_4080_16gx4()
    worker.cluster_id = 1
    model = ModelSpec(
        source="huggingface",
        huggingface_repo_id=repo_id,
        gpu_selector={"gpu_ids": [f"{worker.name}:cuda:{i}" for i in range(pool_size)]},
        backend_parameters=[f"--tensor-parallel-size={tp}"],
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
    monkeypatch.setattr(scheduler.envs, "SCHEDULER_SCALE_UP_LOCALITY_MAX_SCORE", 0)
    result = await evaluator.evaluate_model(
        config,
        None,
        model,
        [worker],
        [],
        cluster_id=1,
        backend_families={},
        resource_view=ResourceView([]),
    )
    assert result.default_spec.gpu_selector.gpus_per_replica == 2
    assert model.categories == [category]
    assert model.backend is None
    if category == CategoryEnum.IMAGE:
        assert "parallelism world size (4)" in result.scheduling_messages[0]
    else:
        assert result.compatible, result.compatibility_messages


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
def test_set_model_gpus_per_replica_skip_gpu_count_check(case_name, env, expected):
    model = make_model(
        gpus_per_replica=None,
        gpu_ids=_MANUAL_8_GPU_IDS,
        repo_id="deepseek-ai/DeepSeek-R1",
        backend=BackendEnum.VLLM.value,
        backend_parameters=_TP8_DP2_DPL1,
        env=env,
    )
    set_model_gpus_per_replica(model)
    assert model.gpu_selector.gpus_per_replica == expected, f"case '{case_name}' failed"


@pytest.mark.parametrize("backend", [BackendEnum.VLLM, "vllm", "vendor-engine"])
def test_vllm_placement_reads_command_for_resolved_family(backend):
    from gpustack.utils.context_length import placement_parallelism

    model = make_model(
        backend=backend,
        run_command="vllm serve {{model_path}} --tensor-parallel-size 2",
    )
    assert scheduler.model_gpus_per_replica(model, backend_family=BackendEnum.VLLM) == 2
    assert placement_parallelism(model, BackendEnum.VLLM, [4]).tp == 2


@pytest.mark.parametrize("family", [BackendEnum.SGLANG, BackendEnum.CUSTOM])
def test_non_vllm_family_ignores_vllm_placement_flags_in_command(family):
    from gpustack.utils.context_length import placement_parallelism

    model = make_model(
        backend="vendor-engine",
        run_command="serve {{model_path}} --tensor-parallel-size 2",
    )
    assert scheduler.model_gpus_per_replica(model, backend_family=family) is None
    assert placement_parallelism(model, family, [4]).tp == 4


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
@pytest.mark.parametrize("backend", [None, "", BackendEnum.VLLM])
@pytest.mark.parametrize(
    "reserved_gib,command,parameters,claim_gib",
    [
        (12, None, [], None),
        (0, None, [], 21.6),
        (12, None, ["--gpu-memory-utilization=0.4"], 9.6),
        (0, "--gpu-memory-utilization={{GMU}}", [], 22.8),
        (2, "--gpu-memory-utilization=0.95", [], None),
        (12, "--gpu-memory-utilization=0.95", ["--gpu-memory-utilization=0.4"], 9.6),
    ],
)
async def test_vllm_reservation_for_existing_deployments(
    config, backend, reserved_gib, command, parameters, claim_gib
):
    worker = linux_nvidia_1_4090_24gx1()
    gpu = worker.status.gpu_devices[0]
    gpu.memory.total = 24 * 1024**3
    model = make_model(
        repo_id="Qwen/Qwen2-0.5B-Instruct",
        backend=backend,
        run_command=command,
        backend_parameters=parameters,
        env={"GPUSTACK_MODEL_VRAM_CLAIM": str(4 * 1024**3), "GMU": "0.95"},
    )
    reserved = Allocated(ram=0, vram={gpu.index: reserved_gib * 1024**3})
    selector = scheduler.build_candidate_selector(
        config, model, [], resource_view=ResourceView([], {worker.id: reserved})
    )
    candidates = await selector.select_candidates([worker])

    assert model.backend == backend
    if claim_gib is None:
        assert not candidates
    else:
        assert len(candidates) == 1
        assert candidates[0].computed_resource_claim.vram == {
            gpu.index: int(claim_gib * 1024**3)
        }


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", [None, "", BackendEnum.VLLM])
@pytest.mark.parametrize(
    "command,parameters,tp,pp",
    [
        (None, ["--tensor-parallel-size=2"], 2, 1),
        (
            "{{model_path}} --tensor-parallel-size={{TP}}",
            ["--pipeline-parallel-size=2"],
            2,
            2,
        ),
        ("--tensor-parallel-size=4", ["-tp", "2"], 2, 1),
        ("--tensor-parallel-size=2", [], 2, 1),
    ],
)
async def test_vllm_parallelism_sizes_existing_deployment_gpu_pool(
    config, backend, command, parameters, tp, pp
):
    worker = linux_nvidia_4_4080_16gx4()
    model = make_model(
        repo_id="Qwen/Qwen2-0.5B-Instruct",
        gpu_ids=[f"{worker.name}:cuda:{i}" for i in range(4)],
        gpus_per_replica=None,
        backend=backend,
        run_command=command,
        backend_parameters=parameters,
        env={"GPUSTACK_MODEL_VRAM_CLAIM": str(4 * 1024**3), "TP": "2"},
    )
    assert set_model_gpus_per_replica(model)
    assert model.gpu_selector.gpus_per_replica == tp * pp
    selector = scheduler.build_candidate_selector(
        config, model, [], resource_view=ResourceView([])
    )
    candidates = await selector.select_candidates([worker])
    assert candidates
    for candidate in candidates:
        assert len(candidate.gpu_indexes) == tp * pp
        assert candidate.parallelism == {"tp": tp, "pp": pp, "dp": 1}
    assert model.backend_parameters == parameters
    assert model.run_command == command
    assert model.backend == backend


@pytest.mark.asyncio
async def test_unselected_backend_sizes_pool_when_architecture_check_is_skipped(
    monkeypatch,
):
    monkeypatch.setattr(
        "gpustack.scheduler.evaluator.load_backend_definition",
        AsyncMock(return_value=None),
    )
    model = make_model(
        gpu_ids=_MANUAL_8_GPU_IDS[:4],
        gpus_per_replica=None,
        backend=None,
        backend_version="custom",
        backend_parameters=["--tensor-parallel-size=2"],
        categories=[],
    )
    monkeypatch.setattr(
        scheduler, "evaluate_diffusion_model", AsyncMock(return_value=False)
    )
    monkeypatch.setattr(
        scheduler,
        "get_pretrained_config_with_workers",
        AsyncMock(side_effect=ValueError),
    )
    await scheduler.evaluate_pretrained_config(model)
    assert model.categories == [CategoryEnum.LLM]
    assert model.gpu_selector.gpus_per_replica == 2


@pytest.mark.parametrize(
    "backend,family",
    [
        (BackendEnum.VLLM, None),
        (BackendEnum.CUSTOM, None),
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
    ready_worker = SimpleNamespace(
        id=1, name="w1", state=scheduler.WorkerStateEnum.READY, labels={}
    )
    monkeypatch.setattr(
        scheduler.Worker,
        "all_by_fields",
        AsyncMock(return_value=[] if case == "no-workers" else [ready_worker]),
    )
    monkeypatch.setattr(
        scheduler.Worker,
        "all_by_ids",
        AsyncMock(return_value=[] if case == "no-workers" else [ready_worker]),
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


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mandate,expected", [(None, True), ("strict", False), ("warn", True)]
)
async def test_architecture_policy_precedes_legacy_metadata_fallback(
    config, monkeypatch, mandate, expected
):
    model = ModelSpec(
        source="huggingface",
        huggingface_repo_id="google-t5/t5-base",
        backend=BackendEnum.VLLM,
        env={"GPUSTACK_SKIP_MODEL_EVALUATION": "1"},
    )
    original = evaluator.make_hashable_key(model, [])
    monkeypatch.setattr(config, "scheduler_validation", mandate)
    assert (original == evaluator.make_hashable_key(model, [])) == (mandate is None)
    compatible, messages = await evaluate_model_metadata(config, model, [])
    assert compatible is expected
    assert bool(messages) == (mandate is not None)
    if messages:
        assert "T5ForConditionalGeneration" in messages[0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "overrides,read_error,compatible",
    [
        ({}, False, False),
        ({"backend_version": "custom"}, False, True),
        ({"image_name": "example/engine:latest"}, False, True),
        ({"backend_parameters": ["--tokenizer-mode=mistral"]}, False, True),
        ({}, True, True),
    ],
)
async def test_unselected_backend_architecture_exemptions(
    config, monkeypatch, overrides, read_error, compatible
):
    model = ModelSpec(
        source="huggingface", huggingface_repo_id="google-t5/t5-base", **overrides
    )
    monkeypatch.setattr(
        scheduler,
        "get_pretrained_config_with_workers",
        AsyncMock(
            return_value=SimpleNamespace(architectures=[]),
            side_effect=ValueError("unreadable config") if read_error else None,
        ),
    )
    actual, messages = await evaluate_model_metadata(config, model, [])
    assert model.backend is None
    assert actual is compatible
    if compatible:
        assert messages == []
    else:
        assert "Unrecognized architecture" in messages[0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "preference,mandate,compatible",
    [
        (None, None, True),
        ("strict", None, False),
        ("warn", None, True),
        ("warn", "strict", False),
        ("strict", "warn", True),
    ],
)
async def test_pd_architecture_policy_with_replaced_prefill_env(
    config, monkeypatch, preference, mandate, compatible
):
    monkeypatch.setattr(config, "scheduler_validation", mandate)
    model = ModelSpec(
        source="huggingface",
        huggingface_repo_id="google-t5/t5-base",
        backend=BackendEnum.VLLM,
        env={"GPUSTACK_SKIP_MODEL_EVALUATION": "1"},
        disaggregation={"mode": "vllm-nixl", "topology": "pd"},
        roles=[
            {
                "name": "prefill",
                "env_mode": "replace",
                "env": {},
                "scheduler_validation": preference,
            },
            {"name": "decode"},
            {"name": "router"},
        ],
    )
    actual, messages = await evaluate_model_metadata(config, model, [])
    assert actual is compatible
    if mandate or preference:
        assert "T5ForConditionalGeneration" in messages[0]
    else:
        assert messages == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "backend,params,version,architectures,preference,mandate,legacy,preview_ok,enqueued",
    [
        ("Custom", [], None, [], None, "strict", False, True, True),
        ("VoxBox", [], None, [], None, "strict", False, True, True),
        (
            "vLLM",
            ["--tokenizer-mode=mistral"],
            None,
            [],
            None,
            "strict",
            False,
            True,
            True,
        ),
        ("community-vllm", [], None, [], None, "strict", False, True, True),
        ("vLLM", [], "custom", [], None, "strict", False, True, True),
        ("vLLM", [], None, [], None, None, False, False, True),
        ("vLLM", [], None, ["NewArchitecture"], None, None, False, False, True),
        ("vLLM", [], None, ["NewArchitecture"], "strict", None, False, False, False),
        ("vLLM", [], None, [], None, None, True, True, True),
        ("vLLM", [], None, [], "warn", "strict", True, False, False),
        ("vLLM", [], None, [], "strict", "warn", True, True, True),
    ],
)
async def test_metadata_policy_at_preview_and_enqueue(
    config,
    monkeypatch,
    backend,
    params,
    version,
    architectures,
    preference,
    mandate,
    legacy,
    preview_ok,
    enqueued,
):
    from gpustack.schemas.models import Model, ModelInstance

    monkeypatch.setattr(config, "scheduler_validation", mandate)
    pretrained = SimpleNamespace(architectures=architectures)
    monkeypatch.setattr(
        scheduler,
        "get_pretrained_config_with_workers",
        AsyncMock(return_value=pretrained),
    )
    monkeypatch.setattr(
        scheduler, "evaluate_diffusion_model", AsyncMock(return_value=False)
    )
    spec = ModelSpec(
        source="huggingface",
        huggingface_repo_id="org/model",
        backend=backend,
        backend_version=version,
        backend_parameters=params,
        scheduler_validation=preference,
        env={"GPUSTACK_SKIP_MODEL_EVALUATION": "0"} if legacy else {},
    )
    families = {"community-vllm": "vLLM"}
    monkeypatch.setattr(evaluator, "is_repo_cached", lambda *_: True)
    compatible, messages = await evaluate_model_metadata(
        config, spec, [], backend_families=families
    )
    assert compatible is preview_ok
    assert bool(messages) is (not preview_ok or mandate == "warn")

    model = Model.model_validate({**spec.model_dump(), "name": "test", "id": 1})
    instance = new_model_instance(1, "test-0", 1)
    instance.updated_at = instance.created_at = datetime.now(timezone.utc)
    db = SimpleNamespace(commit=AsyncMock())

    @asynccontextmanager
    async def session():
        yield db

    monkeypatch.setattr(scheduler, "async_session", session)
    monkeypatch.setattr(Model, "one_by_id", AsyncMock(return_value=model))
    monkeypatch.setattr(ModelInstance, "one_by_id", AsyncMock(return_value=instance))
    monkeypatch.setattr(scheduler.Worker, "all", AsyncMock(return_value=[]))
    monkeypatch.setattr(
        scheduler, "prioritize_workers_with_model_files", AsyncMock(return_value=[])
    )
    monkeypatch.setattr(
        scheduler, "load_model_backend_families", AsyncMock(return_value=families)
    )
    monkeypatch.setattr(scheduler.ModelService, "update", AsyncMock())
    instance_update = AsyncMock()
    monkeypatch.setattr(scheduler.ModelInstanceService, "update", instance_update)
    runner = scheduler.Scheduler(config)
    await runner._enqueue_event_instance(instance)

    assert runner._queue.qsize() == int(enqueued)
    assert instance_update.await_args.args == (instance,)
    if enqueued:
        assert instance.state == "analyzing"
        decision = scheduler._placement_validation(
            model,
            instance,
            model,
            SimpleNamespace(pretrained_config=pretrained),
            families,
        )
        assert decision.warnings == (messages if mandate == "warn" else [])
    else:
        assert instance.state == "error"
        assert instance.state_message == messages[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("selection", ["auto", "manual", "manual_with_width"])
async def test_mindie_engine_refusal_is_retryable_for_all_gpu_selections(
    config, monkeypatch, selection
):
    from gpustack.policies.candidate_selectors import base_candidate_selector
    from tests.fixtures.workers.fixtures import linux_ascend_1_910b_64gx8
    from tests.utils.mock import mock_async_session

    worker = linux_ascend_1_910b_64gx8(return_device=3)
    model = make_model(
        3 if selection == "manual_with_width" else None,
        [f"{worker.name}:cann:{i}" for i in range(3)] if selection != "auto" else None,
        backend=BackendEnum.ASCEND_MINDIE,
        backend_parameters=["--tensor-parallel-size=3"],
        scheduler_validation="strict",
        cluster_id=worker.cluster_id,
    )
    instance = new_model_instance(1, "mindie-0", model.id)
    instance.updated_at = instance.created_at = datetime.now(timezone.utc)
    metadata = AsyncMock(
        return_value=PretrainedConfig(
            architectures=["LlamaForCausalLM"], num_attention_heads=16
        )
    )
    for module in (scheduler, base_candidate_selector):
        monkeypatch.setattr(module, "get_pretrained_config_with_workers", metadata)
    monkeypatch.setattr(scheduler, "async_session", mock_async_session)
    monkeypatch.setattr(scheduler.Model, "one_by_id", AsyncMock(return_value=model))
    monkeypatch.setattr(
        scheduler.ModelInstance, "one_by_id", AsyncMock(return_value=instance)
    )
    monkeypatch.setattr(
        scheduler.ModelInstance, "all", AsyncMock(return_value=[instance])
    )
    monkeypatch.setattr(
        scheduler.Worker, "all_by_fields", AsyncMock(return_value=[worker])
    )
    monkeypatch.setattr(
        scheduler.Worker, "all_by_ids", AsyncMock(return_value=[worker])
    )
    monkeypatch.setattr(
        scheduler,
        "prioritize_workers_with_model_files",
        AsyncMock(return_value=[worker]),
    )
    monkeypatch.setattr(
        scheduler.BackendFrameworkFilter,
        "filter",
        AsyncMock(return_value=([worker], [])),
    )
    monkeypatch.setattr(
        scheduler,
        "load_resource_view",
        AsyncMock(return_value=scheduler.ResourceView([])),
    )
    monkeypatch.setattr(scheduler.ModelInstanceService, "update", AsyncMock())
    monkeypatch.setattr(scheduler.ModelService, "update", AsyncMock())
    monkeypatch.setattr(scheduler.envs, "SCHEDULER_SCALE_UP_LOCALITY_MAX_SCORE", 0)

    runner = scheduler.Scheduler(config)
    await runner._enqueue_event_instance(instance)
    assert runner._queue.qsize() == 1, instance.state_message
    await runner._schedule_one(await runner._queue.get())
    assert instance.state == "pending"
    assert "must be the power of 2" in instance.state_message
    assert "Failed to find candidate" not in instance.state_message


@pytest.mark.parametrize(
    "backend,selector_class",
    [
        (BackendEnum.VLLM, VLLMResourceFitSelector),
        (BackendEnum.SGLANG, SGLangResourceFitSelector),
    ],
)
def test_fixed_width_keeps_legacy_count_but_enforces_policy(
    config, monkeypatch, backend, selector_class
):
    from gpustack.policies.base import ModelInstanceScheduleCandidate
    from gpustack.policies.resource_view import ResourceView

    model = make_model(
        None, _MANUAL_8_GPU_IDS[:3], backend=backend, scheduler_validation="warn"
    )
    assert scheduler.model_gpus_per_replica(model) == 2
    model.env = {"GPUSTACK_SKIP_GPU_COUNT_CHECK": "1"}
    assert scheduler.model_gpus_per_replica(model) == 3
    model.gpu_selector.gpus_per_replica = 3
    for mandate, accepted in [("strict", False), ("warn", True)]:
        monkeypatch.setattr(config, "scheduler_validation", mandate)
        selector = selector_class(config, model, [], resource_view=ResourceView([]))
        selector._vision_num_attention_heads = 16
        candidate = ModelInstanceScheduleCandidate(
            None, [0, 1, 2], ComputedResourceClaim()
        )
        assert selector._fits_parallelism(candidate) is accepted
        assert bool(candidate.validation_warnings) == accepted

    # The count exception is still restricted to manual GPU IDs.
    model.gpu_selector = None
    selector = selector_class(config, model, [], resource_view=ResourceView([]))
    selector._vision_num_attention_heads = 16
    assert not selector._allows_tp_width(3)
    assert selector._allows_tp_width(4)
    assert not selector._validation.warnings


def test_rejected_candidate_does_not_leak_a_waiver_into_the_winner(config, monkeypatch):
    from gpustack.policies.base import ModelInstanceScheduleCandidate
    from gpustack.policies.resource_view import ResourceView
    from gpustack.schemas.model_evaluations import ModelEvaluationResult
    from gpustack.utils.context_length import CandidateParallelism

    model = make_model(
        backend="vLLM",
        backend_parameters=["--tp=3", "--dp=2"],
        scheduler_validation="warn",
    )
    selector = VLLMResourceFitSelector(
        config, model, [], resource_view=ResourceView([])
    )
    selector._vision_num_attention_heads = 16
    selector._vram_claim = 99
    rejected, winner = [
        ModelInstanceScheduleCandidate(
            None, list(range(6)), ComputedResourceClaim(vram={i: 10 for i in range(6)})
        )
        for _ in range(2)
    ]
    # Both layouts use six cards. Only the first has two copies of the weights.
    layouts = iter([CandidateParallelism(3, 1, 2), CandidateParallelism(2, 3)])
    monkeypatch.setattr(
        "gpustack.policies.candidate_selectors.base_candidate_selector.placement_parallelism",
        lambda *args: next(layouts),
    )
    assert not selector._fits_parallelism(rejected)
    assert rejected.validation_warnings
    assert selector._fits_parallelism(winner)
    result = ModelEvaluationResult()
    evaluator._record_validation_warnings(result, {"decode": [winner]}, [])
    assert result.validation_warnings == []
    assert winner.parallelism == {"tp": 2, "pp": 3, "dp": 1}


def test_sglang_compatibility_does_not_hide_topology_or_memory_parameters(config):
    from gpustack.policies.resource_view import ResourceView

    model = make_model(
        backend="SGLang",
        scheduler_validation="warn",
        backend_parameters=[
            "--nnodes=2",
            "--tp=4",
            "--dp=2",
            "--mem-fraction-static=0.75",
        ],
    )
    selector = SGLangResourceFitSelector(
        config, model, [], resource_view=ResourceView([])
    )
    selector._validate_and_set_arguments()
    assert selector._gpu_count == 8
    assert selector._param_mem_fraction_static == 0.75
    assert "multi-node data parallel" in selector._validation.warnings[0]
    model.backend_parameters = ["--nnodes=0"]
    with pytest.raises(ValueError, match="positive"):
        selector._validate_and_set_arguments()
    model.backend_parameters = ["--tp=0"]
    with pytest.raises(ValueError, match="positive"):
        SGLangResourceFitSelector(config, model, [], resource_view=ResourceView([]))


@pytest.mark.asyncio
async def test_waiver_cannot_promote_overcommit_or_swallow_parse_errors():
    trial = SimpleNamespace(validation_warnings=["engine rule"], overcommit=True)
    good = SimpleNamespace(validation_warnings=[], overcommit=False)
    selector = SimpleNamespace(select_candidates=AsyncMock(return_value=[trial, good]))
    placement = dict(allow_overcommit=False, placed_bands=[], all_workers=[], role=None)
    messages = []
    selected = await scheduler._select_candidates(
        selector, [], False, messages, **placement
    )
    assert selected == [good]
    assert not messages
    selector.select_candidates.return_value = [trial]
    assert not await scheduler._select_candidates(
        selector, [], False, messages, **placement
    )
    assert len(messages) == 1
    assert "overcommit" in messages[0]
    assert "engine compatibility" in messages[0]
    selector.select_candidates.side_effect = ValueError("invalid numeric argument")
    with pytest.raises(ValueError, match="invalid numeric argument"):
        await scheduler._select_candidates(selector, [], False, [], **placement)


@pytest.mark.parametrize(
    "params,gpu_count,reason",
    [
        (["--tp=1", "--dp=2"], 4, "divisible by nnodes"),
        (["--tp=3"], 4, "divisible by nnodes"),
        (["--tp=2", "--pp-size=3"], 6, "must divide one another"),
    ],
)
def test_sglang_declared_node_ranks_are_hard_in_warn_mode(
    config, params, gpu_count, reason
):
    from gpustack.policies.resource_view import ResourceView
    from gpustack.validation.scheduler import EngineCompatibilityError

    model = make_model(
        None,
        [f"node{node}:cuda:{i}" for node in (1, 2) for i in range(gpu_count // 2)],
        backend="SGLang",
        scheduler_validation="warn",
        backend_parameters=["--nnodes=2", *params],
        env={"GPUSTACK_SKIP_GPU_COUNT_CHECK": "1"},
    )
    selector = SGLangResourceFitSelector(
        config, model, [], resource_view=ResourceView([])
    )
    with pytest.raises(ValueError, match=reason) as exc:
        selector._validate_and_set_arguments()
    assert not isinstance(exc.value, EngineCompatibilityError)


@pytest.mark.parametrize("preference", [None, "warn"])
@pytest.mark.parametrize(
    "tp,local_indexes,reason",
    [(3, [0, 1], "divisible by nnodes (2)"), (4, [0], "needs 2 GPUs on each")],
)
def test_sglang_actual_worker_topology_is_checked_before_gpu_count_waiver(
    config,
    preference,
    tp,
    local_indexes,
    reason,
):
    from gpustack.policies.base import ModelInstanceScheduleCandidate
    from gpustack.policies.resource_view import ResourceView
    from gpustack.schemas.models import ModelInstanceSubordinateWorker

    model = make_model(
        None,
        ["node1:cuda:0", "node1:cuda:1", "node2:cuda:0", "node2:cuda:1"],
        backend="SGLang",
        scheduler_validation=preference,
        backend_parameters=[f"--tp={tp}"],
        env={"GPUSTACK_SKIP_GPU_COUNT_CHECK": "1"},
    )
    selector = SGLangResourceFitSelector(
        config, model, [], resource_view=ResourceView([])
    )
    selector._validate_and_set_arguments()
    distributed = ModelInstanceScheduleCandidate(
        None,
        local_indexes,
        ComputedResourceClaim(),
        subordinate_workers=[
            ModelInstanceSubordinateWorker(worker_id=2, gpu_indexes=[0, 1])
        ],
    )
    assert not selector._fits_parallelism(distributed)
    assert reason in selector.get_messages()[0]
    assert not distributed.validation_warnings


@pytest.mark.parametrize(
    "messages, text",
    [
        ([], ""),
        (["one"], "one"),
        (
            ["The GPUs are full.", "- GPU 5: 25 GiB"],
            "The GPUs are full.\n- GPU 5: 25 GiB",
        ),
        (["- filtered\n", "- too small\n"], "- filtered\n- too small"),
    ],
)
def test_each_message_of_a_waiting_replica_starts_on_its_own_line(messages, text):
    assert scheduler._join_messages(messages) == text
