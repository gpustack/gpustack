from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from gpustack.policies.candidate_selectors.custom_backend_resource_fit_selector import (
    CustomBackendResourceFitSelector,
)
from gpustack.policies.candidate_selectors.vllm_omni_resource_fit_selector import (
    VLLMOmniResourceFitSelector,
)
from gpustack.policies.candidate_selectors.vllm_resource_fit_selector import (
    VLLMResourceFitSelector,
)
from gpustack.policies.resource_view import ResourceView
from gpustack.policies.utils import estimate_diffusion_model_vram
from gpustack.schemas.models import (
    BackendEnum,
    CategoryEnum,
    GPUSelector,
    Model,
    SourceEnum,
)
from gpustack.schemas.workers import (
    GPUDeviceStatus,
    MemoryInfo,
    SystemReserved,
    Worker,
    WorkerStatus,
)
from gpustack.server.catalog_recipes import load_recipe_document, read_packaged_recipes
from gpustack.server.recipes import render_variant

GiB = 1024**3
MiB = 1024**2


def _make_worker(
    worker_id: int,
    name: str,
    gpu_totals: list[int],
    *,
    vendor: str = "nvidia",
    gpu_type: str = "cuda",
    ram_total: int = 128 * GiB,
) -> Worker:
    devices = [
        GPUDeviceStatus(
            index=i,
            device_index=i,
            device_chip_index=0,
            name=f"GPU-{i}",
            vendor=vendor,
            type=gpu_type,
            memory=MemoryInfo(
                total=total,
                used=0,
                allocated=0,
                is_unified_memory=False,
            ),
        )
        for i, total in enumerate(gpu_totals)
    ]
    return Worker(
        id=worker_id,
        name=name,
        ip="127.0.0.1",
        system_reserved=SystemReserved(ram=0, vram=0),
        status=WorkerStatus(
            gpu_devices=devices,
            memory=MemoryInfo(total=ram_total, used=0, allocated=0),
        ),
    )


def _make_model(
    repo_id: str,
    categories: list[CategoryEnum],
    *,
    backend_parameters: list[str] | None = None,
    env: dict[str, str] | None = None,
    gpu_ids: list[str] | None = None,
    gpus_per_replica: int | None = None,
    gpu_label_selector: dict[str, str] | None = None,
    replicas: int = 1,
) -> Model:
    gpu_selector = (
        GPUSelector(
            gpu_ids=gpu_ids,
            gpus_per_replica=gpus_per_replica,
            label_selector=gpu_label_selector,
        )
        if gpu_ids is not None
        or gpus_per_replica is not None
        or gpu_label_selector is not None
        else None
    )
    return Model(
        id=1,
        name=repo_id.split("/")[-1],
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id=repo_id,
        backend=BackendEnum.VLLM,
        categories=categories,
        backend_parameters=backend_parameters or ["--omni"],
        env=env,
        gpu_selector=gpu_selector,
        replicas=replicas,
    )


async def _run_omni_selector(
    config,
    model: Model,
    workers: list[Worker],
    *,
    weight_vram: int,
    pretrained_config=None,
    model_index=None,
    allocatable_override=None,
):
    selector = VLLMOmniResourceFitSelector(
        config,
        model,
        [],
        backend_family=BackendEnum.VLLM,
        resource_view=ResourceView([]),
    )
    with (
        patch(
            "gpustack.policies.candidate_selectors.vllm_omni_resource_fit_selector.get_pretrained_config_with_workers",
            new=AsyncMock(return_value=pretrained_config),
        ),
        patch(
            "gpustack.policies.candidate_selectors.vllm_omni_resource_fit_selector.get_diffusers_model_index_with_workers",
            new=AsyncMock(return_value=model_index),
        ),
        patch(
            "gpustack.policies.candidate_selectors.vllm_omni_resource_fit_selector.estimate_model_vram",
            new=AsyncMock(return_value=weight_vram),
        ),
    ):
        if allocatable_override is not None:
            with patch(
                "gpustack.policies.resource_view.ResourceView.allocatable",
                side_effect=allocatable_override,
            ):
                candidates = await selector.select_candidates(workers)
        else:
            candidates = await selector.select_candidates(workers)
    return selector, candidates


@pytest.mark.asyncio
async def test_qwen3_tts_claims_stage_fraction_on_32g_card(config):
    """Qwen3-TTS reserves 0.3 + 0.3 = 60% of whole-card VRAM on a 32 GiB GPU."""
    card_total = 32607 * MiB
    worker = _make_worker(1, "worker-5090d", [card_total])
    model = _make_model(
        "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        [CategoryEnum.TEXT_TO_SPEECH],
    )
    weight_claim = int(5.61 * GiB)
    pretrained = SimpleNamespace(
        model_type="qwen3_tts",
        architectures=["Qwen3TTSForConditionalGeneration"],
    )

    selector, candidates = await _run_omni_selector(
        config,
        model,
        [worker],
        weight_vram=weight_claim,
        pretrained_config=pretrained,
    )

    assert len(candidates) == 1
    assert candidates[0].gpu_indexes == [0]
    assert candidates[0].computed_resource_claim.vram == {0: int(card_total * 0.6)}
    assert candidates[0].computed_resource_claim.vram_utilization == 0.6
    assert "60%" in selector.get_messages()[0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "repo_id,card_gib,weight_gib,expect_fit",
    [
        ("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", 16, 11.21, False),
        ("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", 24, 11.21, True),
        ("Qwen/Qwen3-TTS-12Hz-0.6B-Base", 16, 5.61, True),
        ("Qwen/Qwen3-TTS-12Hz-0.6B-Base", 8, 5.61, False),
    ],
)
async def test_qwen3_tts_enforces_stage_budget_against_vram_claim(
    config, repo_id, card_gib, weight_gib, expect_fit
):
    """Admission requires the 60% stage VRAM budget to cover the model VRAM claim."""
    worker = _make_worker(1, f"worker-{card_gib}g", [card_gib * GiB])
    model = _make_model(repo_id, [CategoryEnum.TEXT_TO_SPEECH])
    weight_claim = int(weight_gib * GiB)

    selector, candidates = await _run_omni_selector(
        config, model, [worker], weight_vram=weight_claim
    )

    if expect_fit:
        assert len(candidates) == 1
        assert candidates[0].computed_resource_claim.vram == {
            0: int(card_gib * GiB * 0.6)
        }
    else:
        assert candidates == []
        combined = " ".join(selector.get_messages())
        assert "stage utilization" in combined
        assert "--stage-overrides" in combined


@pytest.mark.asyncio
async def test_qwen3_tts_stage_overrides_scales_claim(config):
    """--stage-overrides reduces the scheduled VRAM reservation accordingly."""
    card_total = 32 * GiB
    worker = _make_worker(1, "worker-32g", [card_total])
    model = _make_model(
        "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        [CategoryEnum.TEXT_TO_SPEECH],
        backend_parameters=[
            "--omni",
            '--stage-overrides='
            '{"0": {"gpu_memory_utilization": 0.15}, '
            '"1": {"gpu_memory_utilization": 0.15}}',
        ],
    )

    _, candidates = await _run_omni_selector(
        config, model, [worker], weight_vram=int(5.61 * GiB)
    )

    assert len(candidates) == 1
    assert candidates[0].computed_resource_claim.vram == {0: int(card_total * 0.3)}


@pytest.mark.asyncio
async def test_qwen3_tts_env_vram_claim_overrides_default_fraction(config):
    """Explicit GPUSTACK_MODEL_VRAM_CLAIM disables default card fraction."""
    worker = _make_worker(1, "worker-32g", [32 * GiB])
    override_bytes = 12 * GiB
    model = _make_model(
        "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        [CategoryEnum.TEXT_TO_SPEECH],
        env={"GPUSTACK_MODEL_VRAM_CLAIM": str(override_bytes)},
    )

    _, candidates = await _run_omni_selector(
        config, model, [worker], weight_vram=override_bytes
    )

    assert len(candidates) == 1
    assert candidates[0].computed_resource_claim.vram == {0: override_bytes}


@pytest.mark.asyncio
async def test_qwen2_5_omni_enforces_multi_gpu_stage_topology_per_platform(config):
    """Qwen2.5-Omni requires 2 GPUs (95%, 80%) on CUDA and 3 NPUs (80%, 80%, 15%) on Ascend."""
    cuda_1gpu = _make_worker(1, "cuda-1g", [32 * GiB])
    cuda_4gpu = _make_worker(2, "cuda-4g", [32 * GiB] * 4)
    ascend_3npu = _make_worker(
        3, "ascend-3n", [64 * GiB] * 3, vendor="ascend", gpu_type="cann"
    )
    model = _make_model("Qwen/Qwen2.5-Omni-7B", [CategoryEnum.LLM])
    pretrained = SimpleNamespace(
        model_type="qwen2_5_omni",
        architectures=["Qwen2_5OmniForConditionalGeneration"],
    )

    # 1-GPU CUDA worker cannot satisfy 2-GPU stage topology
    _, single_candidates = await _run_omni_selector(
        config, model, [cuda_1gpu], weight_vram=16 * GiB, pretrained_config=pretrained
    )
    assert single_candidates == []

    # 4-GPU CUDA worker selects exactly 2 GPUs with per-slot 95% and 80% claims
    _, cuda_candidates = await _run_omni_selector(
        config, model, [cuda_4gpu], weight_vram=16 * GiB, pretrained_config=pretrained
    )
    assert len(cuda_candidates) == 1
    assert len(cuda_candidates[0].gpu_indexes) == 2
    assert sorted(
        cuda_candidates[0].computed_resource_claim.vram.values(), reverse=True
    ) == [
        int(32 * GiB * 0.95),
        int(32 * GiB * 0.8),
    ]

    # 3-NPU Ascend worker selects 3 NPUs with 80%, 80%, 15% (clamped against weight share)
    _, npu_candidates = await _run_omni_selector(
        config, model, [ascend_3npu], weight_vram=16 * GiB, pretrained_config=pretrained
    )
    assert len(npu_candidates) == 1
    assert len(npu_candidates[0].gpu_indexes) == 3
    assert sorted(
        npu_candidates[0].computed_resource_claim.vram.values(), reverse=True
    ) == [
        int(64 * GiB * 0.8),
        int(64 * GiB * 0.8),
        int(64 * GiB * 0.15),
    ]


@pytest.mark.asyncio
async def test_glm_image_hybrid_ar_diffusion_topology(config):
    """GLM-Image matches via model_index.json and requires 2 GPUs on CUDA (60% + diffusion)."""
    worker_2gpu = _make_worker(1, "cuda-2g", [48 * GiB, 48 * GiB])
    model = _make_model("zai-org/GLM-Image", [CategoryEnum.IMAGE])

    _, candidates = await _run_omni_selector(
        config,
        model,
        [worker_2gpu],
        weight_vram=32 * GiB,
        pretrained_config=None,
        model_index={"_class_name": "GlmImagePipeline"},
    )

    assert len(candidates) == 1
    assert len(candidates[0].gpu_indexes) == 2
    assert sorted(
        candidates[0].computed_resource_claim.vram.values(), reverse=True
    ) == [
        int(48 * GiB * 0.6),
        16 * GiB,
    ]


@pytest.mark.asyncio
async def test_pure_diffusion_uses_weight_only_without_card_fraction(config):
    """Pure diffusion models (FLUX.2, Wan2.2) claim weights only, no whole-card fraction."""
    worker = _make_worker(1, "cuda-48g", [48 * GiB])
    model = _make_model("black-forest-labs/FLUX.2-dev", [CategoryEnum.IMAGE])
    weight_claim = 28 * GiB

    _, candidates = await _run_omni_selector(
        config,
        model,
        [worker],
        weight_vram=weight_claim,
        model_index={"_class_name": "Flux2Pipeline"},
    )

    assert len(candidates) == 1
    assert candidates[0].computed_resource_claim.vram == {0: weight_claim}
    assert candidates[0].computed_resource_claim.vram_utilization is None


@pytest.mark.asyncio
async def test_omni_manual_gpu_selection_applies_stage_fractions(config):
    """Manual GPU selection honors Qwen3-TTS 60% fraction and multi-GPU asymmetric slots."""
    worker = _make_worker(1, "worker-32g", [32 * GiB, 32 * GiB])

    tts_model = _make_model(
        "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        [CategoryEnum.TEXT_TO_SPEECH],
        gpu_ids=["worker-32g:cuda:0"],
    )
    _, tts_candidates = await _run_omni_selector(
        config, tts_model, [worker], weight_vram=int(5.61 * GiB)
    )
    assert len(tts_candidates) == 1
    assert tts_candidates[0].computed_resource_claim.vram == {0: int(32 * GiB * 0.6)}

    omni_model = _make_model(
        "Qwen/Qwen2.5-Omni-7B",
        [CategoryEnum.LLM],
        gpu_ids=["worker-32g:cuda:0", "worker-32g:cuda:1"],
    )
    _, omni_candidates = await _run_omni_selector(
        config, omni_model, [worker], weight_vram=16 * GiB
    )
    assert len(omni_candidates) == 1
    assert sorted(
        omni_candidates[0].computed_resource_claim.vram.values(), reverse=True
    ) == [
        int(32 * GiB * 0.95),
        int(32 * GiB * 0.8),
    ]


@pytest.mark.asyncio
async def test_custom_backend_manual_gpu_selection_honors_declared_fraction(config):
    """CustomBackendResourceFitSelector manual selection honors explicit utilization."""
    worker = _make_worker(1, "worker-24g", [24 * GiB])
    model = Model(
        id=1,
        name="custom-vllm",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/custom-model",
        backend=BackendEnum.CUSTOM,
        backend_parameters=["--gpu-memory-utilization=0.8"],
        gpu_selector=GPUSelector(gpu_ids=["worker-24g:cuda:0"]),
        replicas=1,
    )
    selector = CustomBackendResourceFitSelector(
        config, model, [], resource_view=ResourceView([])
    )
    with patch(
        "gpustack.policies.candidate_selectors.custom_backend_resource_fit_selector.estimate_model_vram",
        new=AsyncMock(return_value=6 * GiB),
    ):
        candidates = await selector.select_candidates([worker])

    assert len(candidates) == 1
    assert candidates[0].computed_resource_claim.vram == {0: int(24 * GiB * 0.8)}


@pytest.mark.asyncio
async def test_estimate_diffusion_model_vram_falls_back_when_no_model_index():
    """Hybrid image models without model_index.json (e.g. BAGEL) fall back to weight sizing."""
    model = _make_model("ByteDance-Seed/BAGEL-7B-MoT", [CategoryEnum.IMAGE])
    with (
        patch(
            "gpustack.policies.utils.get_diffusion_model_weight_size",
            side_effect=ValueError("No model_index.json in repo"),
        ),
        patch(
            "gpustack.policies.utils.get_model_weight_size",
            return_value=14 * GiB,
        ),
    ):
        vram = await estimate_diffusion_model_vram(model)

    assert vram == 14 * GiB


@pytest.mark.asyncio
async def test_logical_device_order_matches_worker_sorted_gpu_indexes(config):
    """Logical device 0 always maps to the lowest selected physical GPU index."""
    worker_bad = _make_worker(1, "worker-bad", [32 * GiB, 32 * GiB])
    worker_good = _make_worker(2, "worker-good", [32 * GiB, 32 * GiB])
    worker_3gpu = _make_worker(3, "worker-3g", [32 * GiB, 32 * GiB, 32 * GiB])
    model = _make_model("Qwen/Qwen2.5-Omni-7B", [CategoryEnum.LLM])
    pretrained = SimpleNamespace(
        model_type="qwen2_5_omni",
        architectures=["Qwen2_5OmniForConditionalGeneration"],
    )

    # [27G, 32G]: logical device 0 (95% = 30.4G) lands on GPU 0 (27G) -> rejected
    _, bad_candidates = await _run_omni_selector(
        config,
        model,
        [worker_bad],
        weight_vram=16 * GiB,
        pretrained_config=pretrained,
        allocatable_override=lambda w, gt=None: SimpleNamespace(
            vram={0: 27 * GiB, 1: 32 * GiB}, ram=128 * GiB
        ),
    )
    assert bad_candidates == []

    # [32G, 27G]: logical 0 -> GPU 0 (30.4G <= 32G), logical 1 -> GPU 1 (25.6G <= 27G)
    _, good_candidates = await _run_omni_selector(
        config,
        model,
        [worker_good],
        weight_vram=16 * GiB,
        pretrained_config=pretrained,
        allocatable_override=lambda w, gt=None: SimpleNamespace(
            vram={0: 32 * GiB, 1: 27 * GiB}, ram=128 * GiB
        ),
    )
    assert len(good_candidates) == 1
    assert good_candidates[0].gpu_indexes == [0, 1]
    assert good_candidates[0].computed_resource_claim.vram == {
        0: int(32 * GiB * 0.95),
        1: int(32 * GiB * 0.8),
    }

    # [20G, 32G, 27G]: selects [1, 2] so sorted logical 0 -> GPU 1, logical 1 -> GPU 2
    _, three_candidates = await _run_omni_selector(
        config,
        model,
        [worker_3gpu],
        weight_vram=16 * GiB,
        pretrained_config=pretrained,
        allocatable_override=lambda w, gt=None: SimpleNamespace(
            vram={0: 20 * GiB, 1: 32 * GiB, 2: 27 * GiB}, ram=128 * GiB
        ),
    )
    assert len(three_candidates) == 1
    assert three_candidates[0].gpu_indexes == [1, 2]
    assert three_candidates[0].computed_resource_claim.vram == {
        1: int(32 * GiB * 0.95),
        2: int(32 * GiB * 0.8),
    }


@pytest.mark.asyncio
async def test_manual_selection_asymmetric_slots_not_flagged_overcommit(config):
    """Valid asymmetric [95%, 80%] placement on [32G, 27G] succeeds even for replicas > 1."""
    worker = _make_worker(1, "worker-32g", [32 * GiB, 32 * GiB])
    model = _make_model(
        "Qwen/Qwen2.5-Omni-7B",
        [CategoryEnum.LLM],
        gpu_ids=["worker-32g:cuda:0", "worker-32g:cuda:1"],
        replicas=2,
    )
    pretrained = SimpleNamespace(
        model_type="qwen2_5_omni",
        architectures=["Qwen2_5OmniForConditionalGeneration"],
    )

    _, candidates = await _run_omni_selector(
        config,
        model,
        [worker],
        weight_vram=16 * GiB,
        pretrained_config=pretrained,
        allocatable_override=lambda w, gt=None: SimpleNamespace(
            vram={0: 32 * GiB, 1: 27 * GiB}, ram=128 * GiB
        ),
    )
    assert len(candidates) == 1
    assert candidates[0].gpu_indexes == [0, 1]
    assert candidates[0].computed_resource_claim.vram == {
        0: int(32 * GiB * 0.95),
        1: int(32 * GiB * 0.8),
    }


@pytest.mark.asyncio
async def test_manual_selection_allows_overcommit_for_fewer_gpus_than_required_topology(
    config,
):
    """Single-replica manual selection with fewer GPUs than stage topology warns and overcommits."""
    worker = _make_worker(1, "worker-32g", [32 * GiB, 32 * GiB])
    pretrained = SimpleNamespace(
        model_type="qwen2_5_omni",
        architectures=["Qwen2_5OmniForConditionalGeneration"],
    )

    # 1 GPU manually selected for 2-GPU Qwen2.5-Omni (replicas=1): admitted with overcommit=True.
    model = _make_model(
        "Qwen/Qwen2.5-Omni-7B",
        [CategoryEnum.LLM],
        gpu_ids=["worker-32g:cuda:0"],
    )
    selector, candidates = await _run_omni_selector(
        config, model, [worker], weight_vram=16 * GiB, pretrained_config=pretrained
    )
    assert len(candidates) == 1
    assert candidates[0].overcommit is True
    assert candidates[0].gpu_indexes == [0]
    assert candidates[0].computed_resource_claim.vram == {0: int(32 * GiB * 0.95)}
    assert "requires at least 2 GPU(s)" in selector.get_messages()[0]

    # 2 GPUs selected with gpus_per_replica=1 (replicas=1): admitted with overcommit=True.
    gpr_model = _make_model(
        "Qwen/Qwen2.5-Omni-7B",
        [CategoryEnum.LLM],
        gpu_ids=["worker-32g:cuda:0", "worker-32g:cuda:1"],
        gpus_per_replica=1,
    )
    gpr_sel, gpr_candidates = await _run_omni_selector(
        config, gpr_model, [worker], weight_vram=16 * GiB, pretrained_config=pretrained
    )
    assert len(gpr_candidates) == 1
    assert gpr_candidates[0].overcommit is True
    assert len(gpr_candidates[0].gpu_indexes) == 1
    assert "Configured gpus_per_replica (1)" in gpr_sel.get_messages()[0]

    # Multi-GPU under-count: 2 Ascend NPUs selected for 3-NPU Qwen2.5-Omni.
    ascend_worker = _make_worker(
        2, "ascend-3n", [64 * GiB, 64 * GiB, 64 * GiB], vendor="ascend", gpu_type="cann"
    )
    npu_model = _make_model(
        "Qwen/Qwen2.5-Omni-7B",
        [CategoryEnum.LLM],
        gpu_ids=["ascend-3n:cann:0", "ascend-3n:cann:1"],
    )
    npu_sel, npu_candidates = await _run_omni_selector(
        config,
        npu_model,
        [ascend_worker],
        weight_vram=16 * GiB,
        pretrained_config=pretrained,
    )
    assert len(npu_candidates) == 1
    assert npu_candidates[0].overcommit is True
    assert npu_candidates[0].gpu_indexes == [0, 1]
    assert npu_candidates[0].computed_resource_claim.vram == {
        0: int(64 * GiB * 0.8),
        1: int(64 * GiB * 0.8),
    }
    assert "requires at least 3 GPU(s)" in npu_sel.get_messages()[0]

    # Multi-replica (replicas=2) manual selection still disallows overcommit.
    multi_replica_model = _make_model(
        "Qwen/Qwen2.5-Omni-7B",
        [CategoryEnum.LLM],
        gpu_ids=["worker-32g:cuda:0", "worker-32g:cuda:1"],
        gpus_per_replica=1,
        replicas=2,
    )
    _, multi_candidates = await _run_omni_selector(
        config,
        multi_replica_model,
        [worker],
        weight_vram=16 * GiB,
        pretrained_config=pretrained,
    )
    assert multi_candidates == []

    # Asymmetric profile [0.7, 0.9] (Step-Audio-2) on 1x80 GiB GPU reserves the
    # conservative max fraction (0.9 = 72 GiB), consistent with vram_utilization.
    worker_80g = _make_worker(3, "worker-80g", [80 * GiB])
    step_audio_model = _make_model(
        "stepfun-ai/Step-Audio-2-mini",
        [CategoryEnum.LLM],
        gpu_ids=["worker-80g:cuda:0"],
    )
    step_audio_cfg = SimpleNamespace(
        model_type="step_audio_2",
        architectures=["StepAudio2ForConditionalGeneration"],
    )
    step_sel, step_candidates = await _run_omni_selector(
        config,
        step_audio_model,
        [worker_80g],
        weight_vram=40 * GiB,
        pretrained_config=step_audio_cfg,
    )
    assert len(step_candidates) == 1
    assert step_candidates[0].overcommit is True
    assert step_candidates[0].computed_resource_claim.vram == {0: int(80 * GiB * 0.9)}
    assert step_candidates[0].computed_resource_claim.vram_utilization == pytest.approx(
        0.9
    )
    assert "requires at least 2 GPU(s)" in step_sel.get_messages()[0]

    # Explicit --stage-overrides sparse devices on 2 GPUs still admits with warning
    # so the engine can report any runtime error to the operator.
    sparse_model = _make_model(
        "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        [CategoryEnum.TEXT_TO_SPEECH],
        backend_parameters=["--omni", '--stage-overrides={"1":{"devices":"2"}}'],
        gpu_ids=["worker-32g:cuda:0", "worker-32g:cuda:1"],
    )
    sparse_sel, sparse_candidates = await _run_omni_selector(
        config, sparse_model, [worker], weight_vram=6 * GiB
    )
    assert len(sparse_candidates) == 1
    assert sparse_candidates[0].overcommit is True
    assert sparse_candidates[0].gpu_indexes == [0, 1]
    assert "requires at least 3 GPU(s)" in sparse_sel.get_messages()[0]

    # Overcommitted >100% single-GPU utilization in manual selection warns & overcommits.
    over_gmu_model = _make_model(
        "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        [CategoryEnum.TEXT_TO_SPEECH],
        backend_parameters=["--omni", "--gpu-memory-utilization=0.6"],
        gpu_ids=["worker-32g:cuda:0"],
    )
    over_gmu_sel, over_gmu_candidates = await _run_omni_selector(
        config, over_gmu_model, [worker], weight_vram=6 * GiB
    )
    assert len(over_gmu_candidates) == 1
    assert over_gmu_candidates[0].overcommit is True
    assert over_gmu_candidates[0].gpu_indexes == [0]
    assert "exceeds 100% VRAM utilization" in over_gmu_sel.get_messages()[0]


@pytest.mark.asyncio
async def test_env_vram_claim_preserves_multi_gpu_topology(config):
    """GPUSTACK_MODEL_VRAM_CLAIM overrides memory sizing without dropping required GPU count."""
    worker_1g = _make_worker(1, "worker-1g", [80 * GiB])
    worker_2g = _make_worker(2, "worker-2g", [32 * GiB, 32 * GiB])
    model = _make_model(
        "Qwen/Qwen2.5-Omni-7B",
        [CategoryEnum.LLM],
        env={"GPUSTACK_MODEL_VRAM_CLAIM": str(24 * GiB)},
    )
    pretrained = SimpleNamespace(
        model_type="qwen2_5_omni",
        architectures=["Qwen2_5OmniForConditionalGeneration"],
    )

    _, c1 = await _run_omni_selector(
        config, model, [worker_1g], weight_vram=24 * GiB, pretrained_config=pretrained
    )
    assert c1 == []

    _, c2 = await _run_omni_selector(
        config, model, [worker_2g], weight_vram=24 * GiB, pretrained_config=pretrained
    )
    assert len(c2) == 1
    assert c2[0].gpu_indexes == [0, 1]
    assert c2[0].computed_resource_claim.vram == {0: 12 * GiB, 1: 12 * GiB}


@pytest.mark.asyncio
async def test_single_gpu_profile_does_not_spill_to_multi_gpu(config):
    """A 1-GPU stage profile (Qwen3-TTS) must not fall back to multi-GPU."""
    worker = _make_worker(1, "worker-2x4g", [4 * GiB, 4 * GiB])
    model = _make_model("Qwen/Qwen3-TTS-12Hz-0.6B-Base", [CategoryEnum.TEXT_TO_SPEECH])

    _, candidates = await _run_omni_selector(
        config, model, [worker], weight_vram=int(5.61 * GiB)
    )
    assert candidates == []


@pytest.mark.asyncio
async def test_explicit_deploy_config_high_concurrency_schedules_two_gpus(config):
    """--deploy-config qwen3_tts_high_concurrency schedules 2 GPUs at 30% each."""
    worker = _make_worker(1, "worker-2x32g", [32 * GiB, 32 * GiB])
    model = _make_model(
        "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        [CategoryEnum.TEXT_TO_SPEECH],
        backend_parameters=["--omni", "--deploy-config", "qwen3_tts_high_concurrency"],
    )

    _, candidates = await _run_omni_selector(
        config, model, [worker], weight_vram=int(5.61 * GiB)
    )
    assert len(candidates) == 1
    assert candidates[0].gpu_indexes == [0, 1]
    assert candidates[0].computed_resource_claim.vram == {
        0: int(32 * GiB * 0.3),
        1: int(32 * GiB * 0.3),
    }


@pytest.mark.asyncio
async def test_explicit_tp_flag_derives_gpu_count_for_omni_selector(config):
    """Explicit --tensor-parallel-size 2 prevents single-GPU placement."""
    worker_1g = _make_worker(1, "worker-1g", [48 * GiB])
    worker_2g = _make_worker(2, "worker-2g", [48 * GiB, 48 * GiB])
    model = _make_model(
        "black-forest-labs/FLUX.2-dev",
        [CategoryEnum.IMAGE],
        backend_parameters=["--omni", "--tensor-parallel-size=2"],
    )

    _, c1 = await _run_omni_selector(config, model, [worker_1g], weight_vram=24 * GiB)
    assert c1 == []

    _, c2 = await _run_omni_selector(config, model, [worker_2g], weight_vram=24 * GiB)
    assert len(c2) == 1
    assert c2[0].gpu_indexes == [0, 1]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "command,env,parameters,width",
    [
        ("--tp={{TP}}", {"TP": "2"}, [], 2),
        ("--tp {{TP}}", {"TP": "2"}, ["--tp=1"], 1),
        ("--tp={{gpu_count}}", {"gpu_count": "2"}, [], None),
        ("--chat-template='text --tp=2'", {}, [], None),
    ],
)
async def test_omni_command_placement(config, command, env, parameters, width):
    from gpustack.scheduler.scheduler import model_gpus_per_replica

    model = _make_model(
        "black-forest-labs/FLUX.2-dev",
        [CategoryEnum.IMAGE],
        backend_parameters=["--omni", *parameters],
        env=env,
    )
    model.run_command = "serve {{model_path}} " + command
    assert model_gpus_per_replica(model, backend_family=BackendEnum.VLLM) == width

    worker = _make_worker(1, "worker", [24 * GiB, 24 * GiB])
    _, candidates = await _run_omni_selector(
        config, model, [worker], weight_vram=8 * GiB
    )
    assert candidates
    assert all(len(c.gpu_indexes) == (width or 1) for c in candidates)


@pytest.mark.parametrize("text", ["--ulysses-degree=4", "--deploy-config=custom"])
def test_omni_placement_keeps_quoted_options_inside_values(text):
    from gpustack.scheduler.scheduler import model_gpus_per_replica

    model = _make_model(
        "black-forest-labs/FLUX.2-dev",
        [CategoryEnum.IMAGE],
        backend_parameters=["--omni", "--tp=2", f"--chat-template='text {text}'"],
        gpu_ids=[f"worker:cuda:{i}" for i in range(4)],
    )
    assert model_gpus_per_replica(model, backend_family=BackendEnum.VLLM) == 2

    model.backend_parameters = ["--omni", f"--tp=2 {text}"]
    assert model_gpus_per_replica(model, backend_family=BackendEnum.VLLM) == 4


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "command,env,width",
    [
        (None, {}, 2),
        (None, {"TP": "1"}, 1),
        ("serve {{model_path}} --tp=1", {}, 1),
    ],
)
async def test_omni_version_command_placement(config, command, env, width):
    from gpustack.scheduler import scheduler
    from gpustack.schemas.inference_backend import InferenceBackend

    model = _make_model("black-forest-labs/FLUX.2-dev", [CategoryEnum.IMAGE], env=env)
    model.backend = "vendor-vllm"
    model.backend_version = "nightly"
    model.run_command = command
    model.owner_principal_id = 42
    definition = InferenceBackend.model_validate(
        {
            "backend_name": model.backend,
            "backend_family": BackendEnum.VLLM,
            "owner_principal_id": 42,
            "version_configs": {
                "nightly": {
                    "image_name": "vendor/vllm:nightly",
                    "run_command": "serve {{model_path}} --tp={{TP}}",
                    "env": {"TP": "2"},
                }
            },
        }
    )
    worker = _make_worker(1, "worker", [24 * GiB, 24 * GiB])
    other = definition.model_copy(deep=True)
    other.owner_principal_id = 43
    other.version_configs.root["nightly"].env = {"TP": "4"}
    with patch.object(InferenceBackend, "cached_all", return_value=[definition, other]):
        _, candidates = await _run_omni_selector(
            config, model, [worker], weight_vram=8 * GiB
        )
        assert candidates
        assert all(len(c.gpu_indexes) == width for c in candidates)

        model.gpu_selector = GPUSelector(gpu_ids=[f"worker:cuda:{i}" for i in range(4)])
        with patch.object(
            scheduler, "_evaluate_pretrained_config_core", return_value=False
        ):
            await scheduler.evaluate_pretrained_config(
                model, backend_families={model.backend: BackendEnum.VLLM}
            )
        assert model.gpu_selector.gpus_per_replica == width
    assert model.run_command == command
    assert model.env == env


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "flag", ["GPUSTACK_MANUAL_DP", "GPUSTACK_SKIP_GPU_COUNT_CHECK"]
)
@pytest.mark.parametrize("on_model,expected", [(False, 2), (True, 4)])
async def test_omni_pool_policy_uses_only_model_env(flag, on_model, expected):
    from gpustack.scheduler.scheduler import set_placement_gpus_per_replica
    from gpustack.schemas.inference_backend import InferenceBackend

    model = _make_model(
        "black-forest-labs/FLUX.2-dev",
        [CategoryEnum.IMAGE],
        env={flag: "1"} if on_model else {},
        gpu_ids=[f"worker:cuda:{i}" for i in range(4)],
    )
    model.backend = "vendor-vllm"
    model.run_command = "serve {{model_path}} --tp={{TP}}"
    definition = InferenceBackend(
        backend_name=model.backend,
        backend_family=BackendEnum.VLLM,
        default_env={"TP": "2"} if on_model else {"TP": "2", flag: "1"},
    )
    with patch.object(InferenceBackend, "cached_all", return_value=[definition]):
        await set_placement_gpus_per_replica(model, backend_family=BackendEnum.VLLM)
    assert model.gpu_selector.gpus_per_replica == expected


@pytest.mark.asyncio
async def test_omni_builtin_version_command_requires_a_custom_version():
    from gpustack.policies.omni_profiles import omni_placement_model
    from gpustack.schemas.inference_backend import InferenceBackend

    model = _make_model("black-forest-labs/FLUX.2-dev", [CategoryEnum.IMAGE])
    model.backend_version = "nightly"
    definition = InferenceBackend.model_validate(
        {
            "backend_name": BackendEnum.VLLM,
            "version_configs": {
                "nightly": {
                    "image_name": "test/vllm:nightly",
                    "run_command": "serve {{model_path}} --tp=2",
                    "built_in_frameworks": ["cuda"],
                }
            },
        }
    )
    with patch.object(InferenceBackend, "cached_all", return_value=[definition]):
        assert (await omni_placement_model(model)).run_command is None
        config = definition.version_configs.root["nightly"]
        config.built_in_frameworks = None
        assert (await omni_placement_model(model)).run_command == config.run_command


@pytest.fixture(scope="module")
def wan_recipe():
    document = load_recipe_document(read_packaged_recipes())
    return next(
        r for r in document.recipes if r.name == "Wan-AI/Wan2.2-T2V-A14B-Diffusers"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("card", ["810e", "m890"])
async def test_wan_ppu_recipe_schedules_both_tp_ranks(config, wan_recipe, card):
    variant = next(
        v for v in wan_recipe.variants if v.hardware and v.hardware.id == card
    )
    rendered = render_variant(wan_recipe, variant, {})
    assert "--tensor-parallel-size=2" in rendered.backend_parameters
    model = _make_model(
        variant.repo_id,
        [CategoryEnum.VIDEO],
        backend_parameters=rendered.backend_parameters,
    )
    # The weights fit on one card, so only the stage topology requires both.
    worker = _make_worker(
        1, card, [variant.hardware.memory_gb * GiB] * 2, vendor="thead", gpu_type="hggc"
    )
    _, candidates = await _run_omni_selector(
        config,
        model,
        [worker],
        weight_vram=60 * GiB,
        model_index={"_class_name": "WanPipeline"},
    )
    assert [candidate.gpu_indexes for candidate in candidates] == [[0, 1]]


@pytest.mark.asyncio
async def test_qwen3_omni_captioner_uses_single_gpu_variant(config):
    """Qwen3-Omni-30B-A3B-Captioner with enable_audio_output=False schedules on 1 GPU."""
    worker = _make_worker(1, "worker-80g", [80 * GiB])
    model = _make_model("Qwen/Qwen3-Omni-30B-A3B-Captioner", [CategoryEnum.LLM])
    captioner_cfg = SimpleNamespace(
        model_type="qwen3_omni_moe",
        architectures=["Qwen3OmniMoeForConditionalGeneration"],
        enable_audio_output=False,
    )

    _, candidates = await _run_omni_selector(
        config, model, [worker], weight_vram=60 * GiB, pretrained_config=captioner_cfg
    )
    assert len(candidates) == 1
    assert candidates[0].gpu_indexes == [0]
    assert candidates[0].computed_resource_claim.vram == {0: int(80 * GiB * 0.9)}


@pytest.mark.asyncio
async def test_custom_backend_manual_selection_revalidates_weight_floor(config):
    """Multi-replica manual selection rejects when weight floor exceeds available VRAM."""
    worker = _make_worker(1, "worker-24g", [24 * GiB])
    model = Model(
        id=1,
        name="custom-vllm",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/custom-model",
        backend=BackendEnum.CUSTOM,
        backend_parameters=["--gpu-memory-utilization=0.2"],
        gpu_selector=GPUSelector(gpu_ids=["worker-24g:cuda:0"]),
        replicas=2,
    )
    selector = CustomBackendResourceFitSelector(
        config, model, [], resource_view=ResourceView([])
    )
    with (
        patch(
            "gpustack.policies.candidate_selectors.custom_backend_resource_fit_selector.estimate_model_vram",
            new=AsyncMock(return_value=20 * GiB),
        ),
        patch(
            "gpustack.policies.resource_view.ResourceView.allocatable",
            return_value=SimpleNamespace(vram={0: 10 * GiB}, ram=128 * GiB),
        ),
    ):
        candidates = await selector.select_candidates([worker])

    assert candidates == []


def test_vllm_backend_skips_auto_tp_for_multi_stage_omni():
    """Multi-stage Omni deployments skip auto --tensor-parallel-size N injection."""
    from gpustack.worker.backends.vllm import VLLMServer

    omni_model = _make_model("Qwen/Qwen2.5-Omni-7B", [CategoryEnum.LLM])
    server = VLLMServer.__new__(VLLMServer)
    server._model = omni_model
    server._backend_family = BackendEnum.VLLM
    server._model_path = "/models/qwen2.5-omni"
    server._worker = SimpleNamespace(ip="127.0.0.1")
    server._config = SimpleNamespace()
    server._model_instance = SimpleNamespace(
        model_name="qwen2.5-omni",
        gpu_indexes=[0, 1],
        distributed_servers=None,
        mounted_loras=[],
        role=None,
        workloads=None,
    )
    server.build_versioned_command_args = lambda defaults: (list(defaults), True)
    server._get_speculative_arguments = lambda: []
    server._build_ray_distributed_arguments = lambda ctx: []
    server._build_mp_multinode_arguments = lambda ctx: []
    server._build_extended_kv_cache_arguments = lambda ctx: []
    server._build_ascend_310p_arguments = lambda ctx: []
    server._get_selected_gpu_devices = lambda: []
    server._flatten_backend_param = lambda: list(omni_model.backend_parameters or [])
    server._get_injected_backend_parameters = lambda args, user, ep: []

    args, _ = server._build_command_args(
        port=8000, is_distributed=False, entrypoint=["vllm", "serve"]
    )
    assert "--omni" in args
    assert "--tensor-parallel-size" not in args

    # Single-stage pure diffusion on 2 GPUs still receives auto TP=2
    diff_model = _make_model("black-forest-labs/FLUX.2-dev", [CategoryEnum.IMAGE])
    server._model = diff_model
    server._model_path = "/models/flux2"
    server._flatten_backend_param = lambda: list(diff_model.backend_parameters or [])
    diff_args, _ = server._build_command_args(
        port=8000, is_distributed=False, entrypoint=["vllm", "serve"]
    )
    assert "--tensor-parallel-size" in diff_args
    idx = diff_args.index("--tensor-parallel-size")
    assert diff_args[idx + 1] == "2"


@pytest.mark.asyncio
async def test_manual_selection_marks_overcommit_true_when_vram_insufficient(config):
    """Overcommitted manual omni candidate sets overcommit=True for evaluator gating."""
    worker = _make_worker(1, "worker-32g", [32 * GiB])
    model = _make_model(
        "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        [CategoryEnum.TEXT_TO_SPEECH],
        gpu_ids=["worker-32g:cuda:0"],
    )

    _, candidates = await _run_omni_selector(
        config,
        model,
        [worker],
        weight_vram=int(5.61 * GiB),
        allocatable_override=lambda w, gt=None: SimpleNamespace(
            vram={0: 10 * GiB}, ram=128 * GiB
        ),
    )
    assert len(candidates) == 1
    assert candidates[0].computed_resource_claim.vram == {0: int(32 * GiB * 0.6)}
    assert candidates[0].overcommit is True


@pytest.mark.asyncio
async def test_manual_multi_gpu_selection_does_not_split_fixed_single_gpu_weights(
    config,
):
    """Manually selecting 2x4G GPUs for 1-GPU Qwen3-TTS keeps full weight floor on GPU 0."""
    worker = _make_worker(1, "worker-2x4g", [4 * GiB, 4 * GiB])
    model_single = _make_model(
        "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        [CategoryEnum.TEXT_TO_SPEECH],
        gpu_ids=["worker-2x4g:cuda:0", "worker-2x4g:cuda:1"],
        replicas=1,
    )
    _, c_single = await _run_omni_selector(
        config, model_single, [worker], weight_vram=int(5.61 * GiB)
    )
    assert len(c_single) == 1
    assert c_single[0].computed_resource_claim.vram == {0: int(5.61 * GiB), 1: 0}
    assert c_single[0].overcommit is True

    model_multi = _make_model(
        "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        [CategoryEnum.TEXT_TO_SPEECH],
        gpu_ids=["worker-2x4g:cuda:0", "worker-2x4g:cuda:1"],
        replicas=2,
    )
    _, c_multi = await _run_omni_selector(
        config, model_multi, [worker], weight_vram=int(5.61 * GiB)
    )
    assert c_multi == []


@pytest.mark.asyncio
async def test_custom_backend_manual_selection_no_false_overcommit_when_weight_fits(
    config,
):
    """CustomBackend manual selection does not misclassify weight > fraction as overcommit."""
    worker = _make_worker(1, "worker-24g", [24 * GiB])
    for replicas in (1, 2):
        model = Model(
            id=1,
            name="custom-vllm",
            source=SourceEnum.HUGGING_FACE,
            huggingface_repo_id="org/custom-model",
            backend=BackendEnum.CUSTOM,
            backend_parameters=["--gpu-memory-utilization=0.2"],
            gpu_selector=GPUSelector(gpu_ids=["worker-24g:cuda:0"]),
            replicas=replicas,
        )
        selector = CustomBackendResourceFitSelector(
            config, model, [], resource_view=ResourceView([])
        )
        with patch(
            "gpustack.policies.candidate_selectors.custom_backend_resource_fit_selector.estimate_model_vram",
            new=AsyncMock(return_value=10 * GiB),
        ):
            candidates = await selector.select_candidates([worker])

        assert len(candidates) == 1
        assert candidates[0].computed_resource_claim.vram == {0: 10 * GiB}
        assert candidates[0].overcommit is False


@pytest.mark.asyncio
async def test_dp_slot_selection_handles_16_npus_with_first_full(config):
    """Exact O(M*K) DP finds 8 free NPUs out of 16 even when NPU 0 is full."""
    worker = _make_worker(
        1, "ascend-16n", [64 * GiB] * 16, vendor="ascend", gpu_type="cann"
    )
    model = _make_model("tencent/HunyuanImage-3.0", [CategoryEnum.IMAGE])
    pretrained = SimpleNamespace(
        model_type="hunyuan_image_3_moe",
        architectures=["HunyuanImage3ForConditionalGeneration"],
    )
    avail_vram = {0: 0, **{i: 64 * GiB for i in range(1, 16)}}

    _, candidates = await _run_omni_selector(
        config,
        model,
        [worker],
        weight_vram=160 * GiB,
        pretrained_config=pretrained,
        allocatable_override=lambda w, gt=None: SimpleNamespace(
            vram=avail_vram, ram=512 * GiB
        ),
    )
    assert len(candidates) == 1
    assert len(candidates[0].gpu_indexes) == 8
    assert 0 not in candidates[0].gpu_indexes
    assert candidates[0].gpu_indexes == sorted(candidates[0].gpu_indexes)
    assert candidates[0].overcommit is False


@pytest.mark.asyncio
async def test_sparse_logical_devices_require_three_gpus_with_unused_middle_slot(
    config,
):
    """Logical devices [0, 2] require 3 GPUs so logical 2 maps to the 3rd visible GPU."""
    worker_2g = _make_worker(1, "worker-2g", [32 * GiB, 32 * GiB])
    worker_3g = _make_worker(2, "worker-3g", [32 * GiB, 32 * GiB, 32 * GiB])
    model = _make_model(
        "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        [CategoryEnum.TEXT_TO_SPEECH],
        backend_parameters=["--omni", '--stage-overrides={"1": {"devices": "2"}}'],
    )

    _, c2 = await _run_omni_selector(
        config, model, [worker_2g], weight_vram=int(5.61 * GiB)
    )
    assert c2 == []

    _, c3 = await _run_omni_selector(
        config, model, [worker_3g], weight_vram=int(5.61 * GiB)
    )
    assert len(c3) == 1
    assert c3[0].gpu_indexes == [0, 1, 2]
    assert c3[0].computed_resource_claim.vram == {
        0: int(32 * GiB * 0.3),
        1: 0,
        2: int(32 * GiB * 0.3),
    }


@pytest.mark.asyncio
async def test_label_selector_gpus_per_replica_does_not_split_fixed_single_gpu_profile(
    config,
):
    """Label-selected gpus_per_replica=2 keeps full weight on active slot 0 for Qwen3-TTS."""
    worker = _make_worker(1, "worker-2x4g", [4 * GiB, 4 * GiB])
    model = _make_model(
        "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        [CategoryEnum.TEXT_TO_SPEECH],
        gpus_per_replica=2,
        gpu_label_selector={"gpu": "4g"},
    )

    _, candidates = await _run_omni_selector(
        config, model, [worker], weight_vram=int(5.61 * GiB)
    )
    assert candidates == []


@pytest.mark.asyncio
async def test_manual_and_auto_tp_apply_fraction_uniformly_across_all_ranks(config):
    """Unmatched single-stage --tp=2 --gmu=0.8 books 80% per GPU in auto and manual."""
    worker = _make_worker(1, "worker-2x32g", [32 * GiB, 32 * GiB])
    params = ["--omni", "--tensor-parallel-size=2", "--gpu-memory-utilization=0.8"]

    auto_model = _make_model(
        "org/Unknown-Single-Stage-Omni", [CategoryEnum.LLM], backend_parameters=params
    )
    _, auto_cands = await _run_omni_selector(
        config, auto_model, [worker], weight_vram=6 * GiB
    )
    assert len(auto_cands) == 1
    assert auto_cands[0].computed_resource_claim.vram == {
        0: int(32 * GiB * 0.8),
        1: int(32 * GiB * 0.8),
    }

    manual_model = _make_model(
        "org/Unknown-Single-Stage-Omni",
        [CategoryEnum.LLM],
        backend_parameters=params,
        gpu_ids=["worker-2x32g:cuda:0", "worker-2x32g:cuda:1"],
    )
    _, manual_ok = await _run_omni_selector(
        config, manual_model, [worker], weight_vram=6 * GiB
    )
    assert len(manual_ok) == 1
    assert manual_ok[0].computed_resource_claim.vram == {
        0: int(32 * GiB * 0.8),
        1: int(32 * GiB * 0.8),
    }
    assert manual_ok[0].overcommit is False

    # When GPU 1 only has 10 GiB free, manual selection flags overcommit=True
    _, manual_over = await _run_omni_selector(
        config,
        manual_model,
        [worker],
        weight_vram=6 * GiB,
        allocatable_override=lambda w, gt=None: SimpleNamespace(
            vram={0: 32 * GiB, 1: 10 * GiB}, ram=128 * GiB
        ),
    )
    assert len(manual_over) == 1
    assert manual_over[0].computed_resource_claim.vram == {
        0: int(32 * GiB * 0.8),
        1: int(32 * GiB * 0.8),
    }
    assert manual_over[0].overcommit is True


@pytest.mark.asyncio
async def test_flat_tp1_with_stage_overrides_does_not_block_multi_gpu_pipeline(config):
    """Flat --tensor-parallel-size=1 does not override a 2-GPU --stage-overrides topology."""
    worker = _make_worker(1, "worker-2x32g", [32 * GiB, 32 * GiB])
    model = _make_model(
        "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        [CategoryEnum.TEXT_TO_SPEECH],
        backend_parameters=[
            "--omni",
            "--tensor-parallel-size=1",
            '--stage-overrides={"0": {"tensor_parallel_size": 1}, "1": {"devices": "1"}}',
        ],
    )

    _, candidates = await _run_omni_selector(
        config, model, [worker], weight_vram=int(5.61 * GiB)
    )
    assert len(candidates) == 1
    assert candidates[0].gpu_indexes == [0, 1]
    assert candidates[0].computed_resource_claim.vram == {
        0: int(32 * GiB * 0.3),
        1: int(32 * GiB * 0.3),
    }


@pytest.mark.asyncio
async def test_hunyuan_image3_dit_honors_explicit_gmu_override(config):
    """Explicit --gpu-memory-utilization=0.7 overrides hunyuan_image3_dit's 0.9 default."""
    worker = _make_worker(1, "worker-4x80g", [80 * GiB] * 4)
    model = _make_model(
        "tencent/HunyuanImage-3-DiT",
        [CategoryEnum.IMAGE],
        backend_parameters=["--omni", "--gpu-memory-utilization=0.7"],
    )
    pretrained = SimpleNamespace(
        model_type="hunyuan_image3_dit",
        architectures=["HunyuanImage3ForCausalMM"],
    )

    _, candidates = await _run_omni_selector(
        config,
        model,
        [worker],
        weight_vram=80 * GiB,
        pretrained_config=pretrained,
        allocatable_override=lambda w, gt=None: SimpleNamespace(
            vram={i: 64 * GiB for i in range(4)}, ram=512 * GiB
        ),
    )
    assert len(candidates) == 1
    assert candidates[0].gpu_indexes == [0, 1, 2, 3]
    assert candidates[0].computed_resource_claim.vram == {
        i: int(80 * GiB * 0.7) for i in range(4)
    }


def test_vllm_backend_skips_auto_tp_for_single_stage_explicit_topology():
    """Single-stage VibeVoice (explicit devices='0') skips auto --tensor-parallel-size 2."""
    from gpustack.worker.backends.vllm import VLLMServer

    vibe_model = _make_model("microsoft/VibeVoice-1.5B", [CategoryEnum.TEXT_TO_SPEECH])
    server = VLLMServer.__new__(VLLMServer)
    server._model = vibe_model
    server._backend_family = BackendEnum.VLLM
    server._model_path = "/models/vibevoice"
    server._worker = SimpleNamespace(ip="127.0.0.1")
    server._config = SimpleNamespace()
    server._model_instance = SimpleNamespace(
        model_name="vibevoice",
        gpu_indexes=[0, 1],
        distributed_servers=None,
        mounted_loras=[],
        role=None,
        workloads=None,
    )
    server.build_versioned_command_args = lambda defaults: (list(defaults), True)
    server._get_speculative_arguments = lambda: []
    server._build_ray_distributed_arguments = lambda ctx: []
    server._build_mp_multinode_arguments = lambda ctx: []
    server._build_extended_kv_cache_arguments = lambda ctx: []
    server._build_ascend_310p_arguments = lambda ctx: []
    server._get_selected_gpu_devices = lambda: []
    server._flatten_backend_param = lambda: list(vibe_model.backend_parameters or [])
    server._get_injected_backend_parameters = lambda args, user, ep: []

    args, _ = server._build_command_args(
        port=8000, is_distributed=False, entrypoint=["vllm", "serve"]
    )
    assert "--omni" in args
    assert "--tensor-parallel-size" not in args


@pytest.mark.asyncio
async def test_dp_replicates_full_weights_while_tp_shards_weights(config):
    """--data-parallel-size=2 requires full weights per GPU, unlike --tensor-parallel-size=2."""
    worker_2x24g = _make_worker(1, "worker-2x24g", [24 * GiB, 24 * GiB])
    worker_2x48g = _make_worker(2, "worker-2x48g", [48 * GiB, 48 * GiB])

    tp_model = _make_model(
        "black-forest-labs/FLUX.2-dev",
        [CategoryEnum.IMAGE],
        backend_parameters=["--omni", "--tensor-parallel-size=2"],
    )
    _, tp_cands = await _run_omni_selector(
        config, tp_model, [worker_2x24g], weight_vram=32 * GiB
    )
    assert len(tp_cands) == 1
    assert tp_cands[0].computed_resource_claim.vram == {0: 16 * GiB, 1: 16 * GiB}

    dp_model = _make_model(
        "black-forest-labs/FLUX.2-dev",
        [CategoryEnum.IMAGE],
        backend_parameters=["--omni", "--data-parallel-size=2"],
    )
    _, dp_24g = await _run_omni_selector(
        config, dp_model, [worker_2x24g], weight_vram=32 * GiB
    )
    assert dp_24g == []

    _, dp_48g = await _run_omni_selector(
        config, dp_model, [worker_2x48g], weight_vram=32 * GiB
    )
    assert len(dp_48g) == 1
    assert dp_48g[0].computed_resource_claim.vram == {0: 32 * GiB, 1: 32 * GiB}


@pytest.mark.asyncio
async def test_gpus_per_replica_conflicts_with_explicit_tp_world_size(config):
    """gpus_per_replica=1 with --tp=2 warns & overcommits in manual mode, rejects in label mode."""
    worker = _make_worker(1, "worker-2x32g", [32 * GiB, 32 * GiB])
    params = ["--omni", "--tensor-parallel-size=2"]

    manual_model = _make_model(
        "black-forest-labs/FLUX.2-dev",
        [CategoryEnum.IMAGE],
        backend_parameters=params,
        gpu_ids=["worker-2x32g:cuda:0"],
        gpus_per_replica=1,
    )
    sel_manual, c_manual = await _run_omni_selector(
        config, manual_model, [worker], weight_vram=20 * GiB
    )
    assert len(c_manual) == 1
    assert c_manual[0].overcommit is True
    assert c_manual[0].gpu_indexes == [0]
    assert "conflicts with parallelism world size (2)" in sel_manual.get_messages()[0]

    label_model = _make_model(
        "black-forest-labs/FLUX.2-dev",
        [CategoryEnum.IMAGE],
        backend_parameters=params,
        gpus_per_replica=1,
        gpu_label_selector={"gpu": "32g"},
    )
    sel_label, c_label = await _run_omni_selector(
        config, label_model, [worker], weight_vram=20 * GiB
    )
    assert c_label == []
    assert "conflicts with parallelism world size (2)" in sel_label.get_messages()[0]


@pytest.mark.asyncio
async def test_manual_tp1_with_two_gpus_does_not_shard_weights(config):
    """Explicit --tp=1 caps weight sharding even when manually selecting 2 GPUs."""
    worker = _make_worker(1, "worker-2x32g", [32 * GiB, 32 * GiB])
    model = _make_model(
        "black-forest-labs/FLUX.2-dev",
        [CategoryEnum.IMAGE],
        backend_parameters=["--omni", "--tensor-parallel-size=1"],
        gpu_ids=["worker-2x32g:cuda:0", "worker-2x32g:cuda:1"],
        gpus_per_replica=2,
    )
    sel, candidates = await _run_omni_selector(
        config, model, [worker], weight_vram=40 * GiB
    )
    assert len(candidates) == 1
    assert candidates[0].overcommit is True
    assert candidates[0].computed_resource_claim.vram == {0: 40 * GiB, 1: 40 * GiB}
    assert "conflicts with parallelism world size (1)" in sel.get_messages()[0]

    # Explicit --dp=2 without --tp still caps model weight shards at TP*PP = 1.
    worker_4x32g = _make_worker(2, "worker-4x32g", [32 * GiB] * 4)
    for params, expected_per_gpu, expected_overcommit in (
        (["--omni", "--data-parallel-size=2"], 40 * GiB, True),
        (
            ["--omni", "--data-parallel-size=2", "--tensor-parallel-size=1"],
            40 * GiB,
            True,
        ),
        (
            ["--omni", "--data-parallel-size=2", "--tensor-parallel-size=2"],
            20 * GiB,
            False,
        ),
    ):
        dp_model = _make_model(
            "black-forest-labs/FLUX.2-dev",
            [CategoryEnum.IMAGE],
            backend_parameters=params,
            gpu_ids=[f"worker-4x32g:cuda:{i}" for i in range(4)],
            gpus_per_replica=4,
        )
        _, dp_cands = await _run_omni_selector(
            config, dp_model, [worker_4x32g], weight_vram=40 * GiB
        )
        assert len(dp_cands) == 1
        assert dp_cands[0].overcommit is expected_overcommit
        assert dp_cands[0].computed_resource_claim.vram == {
            i: expected_per_gpu for i in range(4)
        }


@pytest.mark.asyncio
async def test_matched_profile_warns_when_explicit_parallelism_exceeds_selected_gpus(
    config,
):
    """Matched profiles warn & overcommit when --tp exceeds manual GPUs, but allow TP=1."""
    worker = _make_worker(1, "worker-2x32g", [32 * GiB, 32 * GiB])

    # Qwen3-TTS manual 1 GPU with --tp=2 warns & overcommits.
    tts_model = _make_model(
        "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        [CategoryEnum.TEXT_TO_SPEECH],
        backend_parameters=["--omni", "--tensor-parallel-size=2"],
        gpu_ids=["worker-2x32g:cuda:0"],
    )
    tts_sel, tts_cands = await _run_omni_selector(
        config, tts_model, [worker], weight_vram=6 * GiB
    )
    assert len(tts_cands) == 1
    assert tts_cands[0].overcommit is True
    assert (
        "Parallelism world size (2) from backend parameters exceeds the 1 GPU(s)"
        in tts_sel.get_messages()[0]
    )

    # Qwen2.5-Omni manual 2 GPUs with --tp=4 warns & overcommits.
    omni_cfg = SimpleNamespace(
        model_type="qwen2_5_omni",
        architectures=["Qwen2_5OmniForConditionalGeneration"],
    )
    omni_tp4 = _make_model(
        "Qwen/Qwen2.5-Omni-7B",
        [CategoryEnum.LLM],
        backend_parameters=["--omni", "--tensor-parallel-size=4"],
        gpu_ids=["worker-2x32g:cuda:0", "worker-2x32g:cuda:1"],
    )
    tp4_sel, tp4_cands = await _run_omni_selector(
        config, omni_tp4, [worker], weight_vram=16 * GiB, pretrained_config=omni_cfg
    )
    assert len(tp4_cands) == 1
    assert tp4_cands[0].overcommit is True
    assert (
        "Parallelism world size (4) from backend parameters exceeds the 2 GPU(s)"
        in tp4_sel.get_messages()[0]
    )

    # Split TP=2 in run_command + PP=2 in backend_parameters combines to world_size=4.
    omni_split = _make_model(
        "Qwen/Qwen2.5-Omni-7B",
        [CategoryEnum.LLM],
        backend_parameters=["--omni", "--pipeline-parallel-size=2"],
        gpu_ids=["worker-2x32g:cuda:0", "worker-2x32g:cuda:1"],
    )
    omni_split.run_command = "vllm serve {{model_path}} --tensor-parallel-size=2"
    split_sel, split_cands = await _run_omni_selector(
        config, omni_split, [worker], weight_vram=16 * GiB, pretrained_config=omni_cfg
    )
    assert len(split_cands) == 1
    assert split_cands[0].overcommit is True
    assert (
        "Parallelism world size (4) from backend parameters exceeds the 2 GPU(s)"
        in split_sel.get_messages()[0]
    )

    # Non-positive parallelism in run_command still fails validation.
    invalid_model = _make_model(
        "Qwen/Qwen2.5-Omni-7B",
        [CategoryEnum.LLM],
        backend_parameters=["--omni"],
    )
    invalid_model.run_command = "vllm serve {{model_path}} --tensor-parallel-size=0"
    with pytest.raises(ValueError, match="must be positive"):
        VLLMOmniResourceFitSelector(
            config, invalid_model, [], resource_view=ResourceView([])
        )

    # Qwen2.5-Omni manual 2 GPUs with --tp=1 stays valid without overcommit.
    omni_tp1 = _make_model(
        "Qwen/Qwen2.5-Omni-7B",
        [CategoryEnum.LLM],
        backend_parameters=["--omni", "--tensor-parallel-size=1"],
        gpu_ids=["worker-2x32g:cuda:0", "worker-2x32g:cuda:1"],
    )
    _, tp1_cands = await _run_omni_selector(
        config, omni_tp1, [worker], weight_vram=16 * GiB, pretrained_config=omni_cfg
    )
    assert len(tp1_cands) == 1
    assert tp1_cands[0].overcommit is False


@pytest.mark.asyncio
@pytest.mark.parametrize("gpu_count,replicas", [(4, 1), (8, 2)])
async def test_set_model_gpus_per_replica_combines_run_command_and_backend_parameters(
    config, gpu_count, replicas
):
    """Scheduler width derivation matches Selector when TP/PP span run_command and params."""
    from gpustack.scheduler.scheduler import set_model_gpus_per_replica

    worker = _make_worker(1, "worker-8x32g", [32 * GiB] * gpu_count)
    model = _make_model(
        "black-forest-labs/FLUX.2-dev",
        [CategoryEnum.IMAGE],
        backend_parameters=["--omni", "--pipeline-parallel-size=2"],
        gpu_ids=[f"worker-8x32g:cuda:{i}" for i in range(gpu_count)],
        replicas=replicas,
    )
    model.run_command = "vllm serve {{model_path}} --tensor-parallel-size=2"

    set_model_gpus_per_replica(model, backend_family=BackendEnum.VLLM)
    assert model.gpu_selector.gpus_per_replica == 4

    _, candidates = await _run_omni_selector(
        config, model, [worker], weight_vram=40 * GiB
    )
    assert len(candidates) == 1
    assert candidates[0].overcommit is False
    assert len(candidates[0].gpu_indexes) == 4
    assert all(
        v == 10 * GiB for v in candidates[0].computed_resource_claim.vram.values()
    )


@pytest.mark.asyncio
async def test_set_model_gpus_per_replica_clamps_single_replica_manual_overcommit_and_omitted_backend(
    config,
):
    """Single-replica manual selection caps inferred width to selected GPUs and handles backend=None."""
    from gpustack.scheduler.scheduler import set_model_gpus_per_replica

    # 2 manually selected GPUs with TP=2 (run_command) + PP=2 (backend_parameters):
    # width is capped at 2 so pre-validation passes and the selector warns & overcommits.
    worker_2x32g = _make_worker(1, "worker-2x32g", [32 * GiB, 32 * GiB])
    under_model = _make_model(
        "black-forest-labs/FLUX.2-dev",
        [CategoryEnum.IMAGE],
        backend_parameters=["--omni", "--pipeline-parallel-size=2"],
        gpu_ids=["worker-2x32g:cuda:0", "worker-2x32g:cuda:1"],
        replicas=1,
    )
    under_model.run_command = "vllm serve {{model_path}} --tensor-parallel-size=2"

    set_model_gpus_per_replica(under_model, backend_family=BackendEnum.VLLM)
    assert under_model.gpu_selector.gpus_per_replica == 2

    sel, cands = await _run_omni_selector(
        config, under_model, [worker_2x32g], weight_vram=40 * GiB
    )
    assert len(cands) == 1
    assert cands[0].overcommit is True
    assert cands[0].gpu_indexes == [0, 1]
    assert "conflicts with parallelism world size (4)" in sel.get_messages()[0]

    # Omitted backend (backend=None) still derives world_size=4 instead of 8
    # and routes through VLLMOmniResourceFitSelector in build_candidate_selector.
    from gpustack.scheduler.scheduler import build_candidate_selector

    omitted_backend_model = _make_model(
        "black-forest-labs/FLUX.2-dev",
        [CategoryEnum.IMAGE],
        backend_parameters=["--omni", "--pipeline-parallel-size=2"],
        gpu_ids=[f"worker-8x32g:cuda:{i}" for i in range(8)],
        replicas=1,
    )
    omitted_backend_model.backend = None
    omitted_backend_model.run_command = (
        "vllm serve {{model_path}} --tensor-parallel-size=2"
    )
    set_model_gpus_per_replica(omitted_backend_model, backend_family=BackendEnum.VLLM)
    assert omitted_backend_model.gpu_selector.gpus_per_replica == 4
    built_omni = build_candidate_selector(
        config, omitted_backend_model, [], resource_view=ResourceView([])
    )
    assert isinstance(built_omni, VLLMOmniResourceFitSelector)

    # The same backend default uses the regular vLLM selector for text.
    plain_text_model = _make_model(
        "Qwen/Qwen3-8B",
        [CategoryEnum.LLM],
    )
    plain_text_model.backend = None
    plain_text_model.backend_parameters = []
    built_plain = build_candidate_selector(
        config, plain_text_model, [], resource_view=ResourceView([])
    )
    assert type(built_plain) is VLLMResourceFitSelector


@pytest.mark.asyncio
async def test_non_device_stage_override_on_flux_preserves_tp2_and_diffusion_sizing(
    config,
):
    """FLUX.2 with --tp=2 and non-device --stage-overrides schedules 2 GPUs."""
    worker = _make_worker(1, "worker-2x24g", [24 * GiB, 24 * GiB])
    model = _make_model(
        "black-forest-labs/FLUX.2-dev",
        [CategoryEnum.IMAGE],
        backend_parameters=[
            "--omni",
            "--tensor-parallel-size=2",
            '--stage-overrides={"0": {"max_num_seqs": 1}}',
        ],
    )

    _, candidates = await _run_omni_selector(
        config, model, [worker], weight_vram=32 * GiB
    )
    assert len(candidates) == 1
    assert candidates[0].gpu_indexes == [0, 1]
    assert candidates[0].computed_resource_claim.vram == {0: 16 * GiB, 1: 16 * GiB}


@pytest.mark.asyncio
async def test_set_model_gpus_per_replica_preserves_omni_stage_topology(config):
    """set_model_gpus_per_replica does not clamp 3-NPU or 2-GPU stage-override omni models."""
    from gpustack.scheduler.scheduler import set_model_gpus_per_replica

    ascend_3npu = _make_worker(
        1, "ascend-3n", [64 * GiB] * 3, vendor="ascend", gpu_type="cann"
    )
    omni_model = _make_model(
        "Qwen/Qwen2.5-Omni-7B",
        [CategoryEnum.LLM],
        gpu_ids=["ascend-3n:cann:0", "ascend-3n:cann:1", "ascend-3n:cann:2"],
    )
    set_model_gpus_per_replica(omni_model, backend_family=BackendEnum.VLLM)
    assert omni_model.gpu_selector.gpus_per_replica == 3

    pretrained = SimpleNamespace(
        model_type="qwen2_5_omni",
        architectures=["Qwen2_5OmniForConditionalGeneration"],
    )
    _, npu_cands = await _run_omni_selector(
        config,
        omni_model,
        [ascend_3npu],
        weight_vram=16 * GiB,
        pretrained_config=pretrained,
    )
    assert len(npu_cands) == 1
    assert npu_cands[0].gpu_indexes == [0, 1, 2]

    cuda_2gpu = _make_worker(2, "cuda-2g", [32 * GiB, 32 * GiB])
    tts_model = _make_model(
        "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        [CategoryEnum.TEXT_TO_SPEECH],
        backend_parameters=[
            "--omni",
            "--tensor-parallel-size=1",
            '--stage-overrides={"0": {"tensor_parallel_size": 1}, "1": {"devices": "1"}}',
        ],
        gpu_ids=["cuda-2g:cuda:0", "cuda-2g:cuda:1"],
    )
    set_model_gpus_per_replica(tts_model, backend_family=BackendEnum.VLLM)
    assert tts_model.gpu_selector.gpus_per_replica == 2

    _, tts_cands = await _run_omni_selector(
        config, tts_model, [cuda_2gpu], weight_vram=int(5.61 * GiB)
    )
    assert len(tts_cands) == 1
    assert tts_cands[0].gpu_indexes == [0, 1]

    # Renamed private checkpoint with identical Qwen2.5-Omni config.json
    # also preserves all 3 Ascend NPUs without power-of-2 clamping.
    renamed_omni = _make_model(
        "org/private-checkpoint",
        [CategoryEnum.LLM],
        gpu_ids=["ascend-3n:cann:0", "ascend-3n:cann:1", "ascend-3n:cann:2"],
    )
    set_model_gpus_per_replica(renamed_omni, backend_family=BackendEnum.VLLM)
    assert renamed_omni.gpu_selector.gpus_per_replica == 3

    _, renamed_cands = await _run_omni_selector(
        config,
        renamed_omni,
        [ascend_3npu],
        weight_vram=16 * GiB,
        pretrained_config=pretrained,
    )
    assert len(renamed_cands) == 1
    assert renamed_cands[0].gpu_indexes == [0, 1, 2]


@pytest.mark.asyncio
async def test_dp_with_explicit_stage_devices_does_not_split_weights(config):
    """--data-parallel-size=2 with explicit devices still requires full weights per GPU."""
    worker_24g = _make_worker(1, "worker-2x24g", [24 * GiB, 24 * GiB])
    worker_40g = _make_worker(2, "worker-2x40g", [40 * GiB, 40 * GiB])
    model = _make_model(
        "black-forest-labs/FLUX.2-dev",
        [CategoryEnum.IMAGE],
        backend_parameters=[
            "--omni",
            "--data-parallel-size=2",
            '--stage-overrides={"0": {"devices": "0,1"}}',
        ],
    )

    _, c_24g = await _run_omni_selector(
        config, model, [worker_24g], weight_vram=32 * GiB
    )
    assert c_24g == []

    _, c_40g = await _run_omni_selector(
        config, model, [worker_40g], weight_vram=32 * GiB
    )
    assert len(c_40g) == 1
    assert c_40g[0].gpu_indexes == [0, 1]
    assert c_40g[0].computed_resource_claim.vram == {0: 32 * GiB, 1: 32 * GiB}


@pytest.mark.asyncio
async def test_leading_zero_device_override_rejects_underprovisioned_gpu(config):
    """Equivalent logical device strings ('0' and '00') accumulate VRAM on GPU 0."""
    worker = _make_worker(1, "worker-32g", [32 * GiB])
    model = _make_model(
        "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        [CategoryEnum.TEXT_TO_SPEECH],
        backend_parameters=[
            "--omni",
            '--stage-overrides={"1": {"devices": "00"}}',
        ],
    )

    _, candidates = await _run_omni_selector(
        config,
        model,
        [worker],
        weight_vram=int(5.61 * GiB),
        allocatable_override=lambda w, gpu_type=None: SimpleNamespace(
            ram=128 * GiB, vram={0: 12 * GiB}
        ),
    )
    assert candidates == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "params",
    [
        ["--omni", "--use-hsdp", "--hsdp-shard-size=2"],
        ["--omni", "--ulysses-degree=2"],
        ["--omni", "--deploy-config=/custom/unbundled.yaml"],
    ],
)
async def test_unmodeled_advanced_configs_preserve_auto_scheduling_and_emit_note(
    config, params
):
    """Unmodeled advanced parallelism/custom configs keep auto-scheduling and note limits."""
    worker = _make_worker(1, "worker-2x24g", [24 * GiB, 24 * GiB])
    model = _make_model(
        "black-forest-labs/FLUX.2-dev",
        [CategoryEnum.IMAGE],
        backend_parameters=params,
    )

    sel, candidates = await _run_omni_selector(
        config, model, [worker], weight_vram=40 * GiB
    )
    assert len(candidates) == 1
    assert candidates[0].gpu_indexes == [0, 1]
    assert candidates[0].computed_resource_claim.vram == {0: 20 * GiB, 1: 20 * GiB}
    assert "resource estimation is approximate" in sel.get_messages()[0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "deploy_flag",
    [
        "--deploy-config=/custom/wan22_2gpu.yaml",
        "--deploy-config=/settings/wan2_2.yaml",
    ],
)
async def test_custom_deploy_config_on_matched_profile_allows_multi_gpu_fallback(
    config, deploy_flag
):
    """Wan2.2 with a custom --deploy-config path is not locked to its 1-GPU profile."""
    worker = _make_worker(1, "worker-2x24g", [24 * GiB, 24 * GiB])
    params = [
        "--omni",
        deploy_flag,
        "--tensor-parallel-size=2",
    ]
    model_index = {"_class_name": "WanPipeline"}

    # Auto selection
    auto_model = _make_model(
        "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        [CategoryEnum.VIDEO],
        backend_parameters=params,
    )
    _, c_auto = await _run_omni_selector(
        config, auto_model, [worker], weight_vram=40 * GiB, model_index=model_index
    )
    assert len(c_auto) == 1
    assert c_auto[0].gpu_indexes == [0, 1]
    assert c_auto[0].computed_resource_claim.vram == {0: 20 * GiB, 1: 20 * GiB}

    # Explicit gpus_per_replica=2 + GPUSTACK_MODEL_VRAM_CLAIM=40GiB
    gpr_model = _make_model(
        "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        [CategoryEnum.VIDEO],
        backend_parameters=params,
        gpus_per_replica=2,
        env={"GPUSTACK_MODEL_VRAM_CLAIM": str(40 * GiB)},
    )
    _, c_gpr = await _run_omni_selector(
        config, gpr_model, [worker], weight_vram=40 * GiB, model_index=model_index
    )
    assert len(c_gpr) == 1
    assert c_gpr[0].gpu_indexes == [0, 1]
    assert c_gpr[0].computed_resource_claim.vram == {0: 20 * GiB, 1: 20 * GiB}

    # Manual 2-GPU selection
    manual_model = _make_model(
        "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        [CategoryEnum.VIDEO],
        backend_parameters=params,
        gpu_ids=["worker-2x24g:cuda:0", "worker-2x24g:cuda:1"],
    )
    _, c_manual = await _run_omni_selector(
        config, manual_model, [worker], weight_vram=40 * GiB, model_index=model_index
    )
    assert len(c_manual) == 1
    assert c_manual[0].overcommit is False
    assert c_manual[0].computed_resource_claim.vram == {0: 20 * GiB, 1: 20 * GiB}


@pytest.mark.asyncio
async def test_advanced_parallel_flags_do_not_block_explicit_four_gpu_placement(config):
    """--tp=2 --ulysses-degree=2 allows 4-GPU manual/gpus_per_replica/auto placement."""
    from gpustack.scheduler.scheduler import set_model_gpus_per_replica

    worker_4x24g = _make_worker(1, "worker-4x24g", [24 * GiB] * 4)
    params = ["--omni", "--tensor-parallel-size=2", "--ulysses-degree=2"]

    manual_model = _make_model(
        "black-forest-labs/FLUX.2-dev",
        [CategoryEnum.IMAGE],
        backend_parameters=params,
        gpu_ids=[f"worker-4x24g:cuda:{i}" for i in range(4)],
    )
    set_model_gpus_per_replica(manual_model, backend_family=BackendEnum.VLLM)
    assert manual_model.gpu_selector.gpus_per_replica == 4
    _, c_manual = await _run_omni_selector(
        config, manual_model, [worker_4x24g], weight_vram=40 * GiB
    )
    assert len(c_manual) == 1
    assert c_manual[0].gpu_indexes == [0, 1, 2, 3]
    assert c_manual[0].overcommit is False

    gpr_model = _make_model(
        "black-forest-labs/FLUX.2-dev",
        [CategoryEnum.IMAGE],
        backend_parameters=params,
        gpus_per_replica=4,
    )
    _, c_gpr = await _run_omni_selector(
        config, gpr_model, [worker_4x24g], weight_vram=40 * GiB
    )
    assert len(c_gpr) == 1
    assert c_gpr[0].gpu_indexes == [0, 1, 2, 3]

    # Auto-selection on 4x24GiB with 40GiB weights prefers all 4 GPUs (10GiB each)
    # rather than under-allocating to partial TP=2.
    auto_model = _make_model(
        "black-forest-labs/FLUX.2-dev",
        [CategoryEnum.IMAGE],
        backend_parameters=params,
    )
    _, c_auto = await _run_omni_selector(
        config, auto_model, [worker_4x24g], weight_vram=40 * GiB
    )
    assert len(c_auto) == 1
    assert c_auto[0].gpu_indexes == [0, 1, 2, 3]
    assert c_auto[0].computed_resource_claim.vram == {i: 10 * GiB for i in range(4)}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "override_json",
    [
        '{"0": {"devices": "0"}}',
        '{"0": {"max_num_seqs": 4}}',
    ],
)
async def test_non_gmu_stage_overrides_honor_env_vram_claim_in_selector(
    config, override_json
):
    """Qwen3-TTS with GPUSTACK_MODEL_VRAM_CLAIM=12GiB still fits 16GiB free VRAM."""
    worker = _make_worker(1, "worker-32g", [32 * GiB])
    model = _make_model(
        "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        [CategoryEnum.TEXT_TO_SPEECH],
        backend_parameters=["--omni", f"--stage-overrides={override_json}"],
        env={"GPUSTACK_MODEL_VRAM_CLAIM": str(12 * GiB)},
    )
    _, candidates = await _run_omni_selector(
        config,
        model,
        [worker],
        weight_vram=12 * GiB,
        allocatable_override=lambda w, gpu_type=None: SimpleNamespace(
            ram=128 * GiB, vram={0: 16 * GiB}
        ),
    )
    assert len(candidates) == 1
    assert candidates[0].computed_resource_claim.vram == {0: 12 * GiB}


@pytest.mark.asyncio
async def test_candidates_populate_cached_vram_and_pretrained_config(config):
    """Returned Omni candidates expose weight VRAM and pretrained_config for evaluator reuse."""
    worker = _make_worker(1, "worker-32g", [32 * GiB])
    model = _make_model(
        "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        [CategoryEnum.TEXT_TO_SPEECH],
        backend_parameters=["--omni"],
    )
    fake_cfg = SimpleNamespace(model_type="qwen3_tts")
    _, candidates = await _run_omni_selector(
        config,
        model,
        [worker],
        weight_vram=6 * GiB,
        pretrained_config=fake_cfg,
    )
    assert len(candidates) == 1
    assert candidates[0].estimated_vram_claim == 6 * GiB
    assert candidates[0].pretrained_config is fake_cfg


@pytest.mark.asyncio
async def test_builtin_single_gpu_diffusion_profile_with_ulysses_scales_across_gpus(
    config,
):
    """Matched 1-GPU diffusion profile (Wan2.2) + --ulysses-degree=2 opens topology."""
    model_index = {"_class_name": "WanPipeline"}
    params = ["--omni", "--ulysses-degree=2"]

    # 2x24 GiB auto selection: distributes 30 GiB across both GPUs (15 GiB each).
    worker_2x24g = _make_worker(1, "worker-2x24g", [24 * GiB, 24 * GiB])
    auto_model = _make_model(
        "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        [CategoryEnum.VIDEO],
        backend_parameters=params,
    )
    _, c_2x24 = await _run_omni_selector(
        config,
        auto_model,
        [worker_2x24g],
        weight_vram=30 * GiB,
        model_index=model_index,
    )
    assert len(c_2x24) == 1
    assert c_2x24[0].gpu_indexes == [0, 1]
    assert c_2x24[0].computed_resource_claim.vram == {0: 15 * GiB, 1: 15 * GiB}

    # 2x80 GiB auto selection: prefers multi-GPU instead of allocating a single GPU.
    worker_2x80g = _make_worker(2, "worker-2x80g", [80 * GiB, 80 * GiB])
    _, c_2x80 = await _run_omni_selector(
        config,
        auto_model,
        [worker_2x80g],
        weight_vram=30 * GiB,
        model_index=model_index,
    )
    assert len(c_2x80) == 1
    assert c_2x80[0].gpu_indexes == [0, 1]
    assert c_2x80[0].computed_resource_claim.vram == {0: 15 * GiB, 1: 15 * GiB}

    # 1x80 GiB fallback: still admits on a single-GPU worker when no multi-GPU host exists.
    worker_1x80g = _make_worker(3, "worker-1x80g", [80 * GiB])
    _, c_1x80 = await _run_omni_selector(
        config,
        auto_model,
        [worker_1x80g],
        weight_vram=30 * GiB,
        model_index=model_index,
    )
    assert len(c_1x80) == 1
    assert c_1x80[0].gpu_indexes == [0]

    # Manual 2-GPU selection splits weights instead of booking 0 bytes on GPU 1.
    manual_model = _make_model(
        "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        [CategoryEnum.VIDEO],
        backend_parameters=params,
        gpu_ids=["worker-2x24g:cuda:0", "worker-2x24g:cuda:1"],
    )
    _, c_manual = await _run_omni_selector(
        config,
        manual_model,
        [worker_2x24g],
        weight_vram=30 * GiB,
        model_index=model_index,
    )
    assert len(c_manual) == 1
    assert c_manual[0].overcommit is False
    assert c_manual[0].computed_resource_claim.vram == {0: 15 * GiB, 1: 15 * GiB}


@pytest.mark.asyncio
async def test_auto_selection_reports_overcommitted_utilization_message(config):
    """Overcommitted stage utilization (>100%) reports clear error instead of 0.0 GiB."""
    worker = _make_worker(1, "worker-32g", [32 * GiB])
    model = _make_model(
        "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        [CategoryEnum.TEXT_TO_SPEECH],
        backend_parameters=["--omni", "--gpu-memory-utilization=0.6"],
    )
    sel, candidates = await _run_omni_selector(
        config, model, [worker], weight_vram=6 * GiB
    )
    assert candidates == []
    combined = " ".join(sel.get_messages())
    assert "exceeds 100% VRAM utilization" in combined
    assert "0.0 GiB allocatable VRAM" not in combined


def test_model_gpus_per_replica_reads_omni_flags_from_run_command():
    """run_command flags like --deploy-config and --ulysses-degree affect width derivation."""
    from gpustack.scheduler.scheduler import model_gpus_per_replica

    model = _make_model(
        "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        [CategoryEnum.VIDEO],
        backend_parameters=["--omni", "--tensor-parallel-size=2"],
    )
    model.run_command = "vllm serve {{model_path}} --ulysses-degree 2"
    assert model_gpus_per_replica(model, backend_family=BackendEnum.VLLM) is None


@pytest.mark.asyncio
async def test_estimate_diffusion_model_vram_propagates_timeout_and_avoids_duplicate_rpc(
    monkeypatch,
):
    """TimeoutError is not retried for a second timeout, and missing local path runs one RPC."""
    import asyncio
    from gpustack.policies import utils as policy_utils

    remote_calls = []

    def _slow_diffusion(*_args, **_kwargs):
        remote_calls.append("diffusion")
        raise asyncio.TimeoutError()

    def _should_not_run(*_args, **_kwargs):
        remote_calls.append("fallback")
        return 10 * GiB

    monkeypatch.setattr(
        policy_utils, "get_diffusion_model_weight_size", _slow_diffusion
    )
    monkeypatch.setattr(policy_utils, "get_model_weight_size", _should_not_run)

    remote_model = _make_model("Wan-AI/Wan2.2-TI2V-5B-Diffusers", [CategoryEnum.VIDEO])
    await policy_utils.estimate_diffusion_model_vram(remote_model, None, [])
    assert remote_calls == ["diffusion"]

    rpc_calls = []

    async def _fake_local_weight_size(path, workers, is_diffusion=False):
        rpc_calls.append(is_diffusion)
        return 0

    monkeypatch.setattr(
        policy_utils, "get_local_model_weight_size", _fake_local_weight_size
    )
    local_model = Model(
        id=2,
        name="local-wan",
        source=SourceEnum.LOCAL_PATH,
        local_path="/nonexistent/worker-only/wan22",
        backend=BackendEnum.VLLM,
        categories=[CategoryEnum.VIDEO],
    )
    await policy_utils.estimate_diffusion_model_vram(local_model, None, [])
    assert rpc_calls == [True]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "card_sizes,override_json,expected_indexes,expected_vram",
    [
        (
            [16 * GiB],
            '{"0": {"gpu_memory_utilization": 0.55}, "1": {"gpu_memory_utilization": 0.2}}',
            [0],
            {0: int(16 * GiB * 0.75)},
        ),
        (
            [16 * GiB, 16 * GiB],
            '{"0": {"devices": "0", "gpu_memory_utilization": 0.6}, '
            '"1": {"devices": "1", "gpu_memory_utilization": 0.3}}',
            [0, 1],
            {0: int(16 * GiB * 0.6), 1: int(16 * GiB * 0.3)},
        ),
    ],
)
async def test_qwen3_tts_stage_overrides_satisfy_budget_on_16g_gpus(
    config, card_sizes, override_json, expected_indexes, expected_vram
):
    """Asymmetric or split-GPU --stage-overrides admit 1.7B TTS on 16 GiB GPUs."""
    worker = _make_worker(1, "worker-16g", card_sizes)
    model = _make_model(
        "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
        [CategoryEnum.TEXT_TO_SPEECH],
        backend_parameters=["--omni", f"--stage-overrides={override_json}"],
    )

    _, candidates = await _run_omni_selector(
        config, model, [worker], weight_vram=int(11.21 * GiB)
    )

    assert len(candidates) == 1
    assert candidates[0].gpu_indexes == expected_indexes
    assert candidates[0].computed_resource_claim.vram == expected_vram


@pytest.mark.asyncio
async def test_qwen3_tts_flat_gmu_overcommit_message_guides_to_stage_overrides(config):
    """Multi-stage >100% rejection explains flat --gpu-memory-utilization expansion."""
    worker = _make_worker(1, "worker-16g", [16 * GiB])
    model = _make_model(
        "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
        [CategoryEnum.TEXT_TO_SPEECH],
        backend_parameters=["--omni", "--gpu-memory-utilization=0.8"],
    )

    selector, candidates = await _run_omni_selector(
        config, model, [worker], weight_vram=int(11.21 * GiB)
    )

    assert candidates == []
    combined = " ".join(selector.get_messages())
    assert "exceeds 100% VRAM utilization" in combined
    assert "Flat --gpu-memory-utilization applies to each stage" in combined
    assert "--stage-overrides" in combined
    assert "of total VRAM" not in combined


@pytest.mark.asyncio
async def test_qwen3_tts_manual_selection_marks_stage_budget_shortfall_as_overcommit(
    config,
):
    """Manual selection with insufficient stage budget warns for 1 replica and rejects >1."""
    worker = _make_worker(1, "worker-16g", [16 * GiB])
    single = _make_model(
        "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
        [CategoryEnum.TEXT_TO_SPEECH],
        gpu_ids=["worker-16g:cuda:0"],
        replicas=1,
    )

    sel_single, cands_single = await _run_omni_selector(
        config, single, [worker], weight_vram=int(11.21 * GiB)
    )
    assert len(cands_single) == 1
    assert cands_single[0].overcommit is True
    combined = " ".join(sel_single.get_messages())
    assert "stage utilization" in combined
    assert "--stage-overrides" in combined

    multi = _make_model(
        "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
        [CategoryEnum.TEXT_TO_SPEECH],
        gpu_ids=["worker-16g:cuda:0"],
        replicas=2,
    )
    _, cands_multi = await _run_omni_selector(
        config, multi, [worker], weight_vram=int(11.21 * GiB)
    )
    assert cands_multi == []


@pytest.mark.asyncio
async def test_multi_gpu_stage_budget_rejects_under_budget_and_picks_fitting_pair(
    config,
):
    """Multi-GPU fraction-capped profiles enforce aggregate budget across selected GPUs."""
    model = _make_model("Qwen/Qwen2.5-Omni-7B", [CategoryEnum.LLM])
    pretrained = SimpleNamespace(
        model_type="qwen2_5_omni",
        architectures=["Qwen2_5OmniForConditionalGeneration"],
    )

    # 2x8 GiB gives 0.95*8 + 0.8*8 = 14.0 GiB < 16 GiB claim -> rejected
    worker_small = _make_worker(1, "worker-2x8g", [8 * GiB, 8 * GiB])
    sel_small, cands_small = await _run_omni_selector(
        config,
        model,
        [worker_small],
        weight_vram=16 * GiB,
        pretrained_config=pretrained,
    )
    assert cands_small == []
    assert "stage utilization" in " ".join(sel_small.get_messages())

    # Mixed-size worker (8 GiB, 16 GiB, 16 GiB): GPUs 1+2 meet 16 GiB budget (28 GiB).
    worker_mixed = _make_worker(2, "worker-mixed", [8 * GiB, 16 * GiB, 16 * GiB])
    _, cands_mixed = await _run_omni_selector(
        config,
        model,
        [worker_mixed],
        weight_vram=24 * GiB,
        pretrained_config=pretrained,
    )
    assert len(cands_mixed) == 1
    assert cands_mixed[0].gpu_indexes == [1, 2]


@pytest.mark.asyncio
async def test_hybrid_ar_diffusion_profile_is_not_rejected_by_llm_fraction_alone(
    config,
):
    """Co-located unbounded diffusion stage keeps weight-floor admission on the card."""
    worker = _make_worker(1, "worker-24g", [24 * GiB])
    model = _make_model("ByteDance-Seed/BAGEL-7B-MoT", [CategoryEnum.IMAGE])
    pretrained = SimpleNamespace(model_type="bagel")

    # BAGEL has stage 0 llm (0.48) + stage 1 diffusion (None) on GPU 0.
    # 0.48 * 24 = 11.52 GiB < 14 GiB total weight, but diffusion allocates outside LLM.
    _, candidates = await _run_omni_selector(
        config,
        model,
        [worker],
        weight_vram=14 * GiB,
        pretrained_config=pretrained,
    )
    assert len(candidates) == 1
    assert candidates[0].computed_resource_claim.vram == {0: 14 * GiB}


@pytest.mark.asyncio
async def test_stage_id_partial_stage_is_not_rejected_by_full_model_vram_claim(config):
    """Running a single filtered stage with --stage-id bypasses full-repo budget caps."""
    worker = _make_worker(1, "worker-16g", [16 * GiB])
    model = _make_model(
        "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
        [CategoryEnum.TEXT_TO_SPEECH],
        backend_parameters=["--omni", "--stage-id=1"],
    )

    _, candidates = await _run_omni_selector(
        config, model, [worker], weight_vram=int(11.21 * GiB)
    )
    assert len(candidates) == 1
    assert candidates[0].gpu_indexes == [0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "parallel_flag",
    [
        "--data-parallel-size=2",
        "--tensor-parallel-size=2",
    ],
)
async def test_open_topology_parallel_enforces_per_rank_budget_on_mixed_gpus(
    config, parallel_flag
):
    """Open-topology DP/TP rejects mixed-VRAM pairs where one rank cannot hold its share."""
    model = _make_model(
        "org/Unknown-Omni-LLM",
        [CategoryEnum.LLM],
        backend_parameters=["--omni", parallel_flag],
    )
    # 40 GiB model: DP=2 needs 40 GiB/rank, TP=2 needs 20 GiB/rank.
    # On [80 GiB, 16 GiB] at 90%, GPU 1 only gets 14.4 GiB -> must reject.
    worker_mixed_bad = _make_worker(1, "worker-80-16", [80 * GiB, 16 * GiB])
    sel_bad, cands_bad = await _run_omni_selector(
        config, model, [worker_mixed_bad], weight_vram=40 * GiB
    )
    assert cands_bad == []
    combined = " ".join(sel_bad.get_messages())
    assert "per-GPU requirement" in combined
    assert "across all GPUs" in combined

    # Manual selection on the same mixed pair flags overcommit with budget warning.
    manual_model = _make_model(
        "org/Unknown-Omni-LLM",
        [CategoryEnum.LLM],
        backend_parameters=["--omni", parallel_flag],
        gpu_ids=["worker-80-16:cuda:0", "worker-80-16:cuda:1"],
    )
    sel_man, cands_man = await _run_omni_selector(
        config, manual_model, [worker_mixed_bad], weight_vram=40 * GiB
    )
    assert len(cands_man) == 1
    assert cands_man[0].overcommit is True
    assert "stage utilization" in " ".join(sel_man.get_messages())

    # On [80 GiB, 48 GiB] at 90%, GPU 1 gets 43.2 GiB >= 40 GiB -> admitted.
    worker_mixed_ok = _make_worker(2, "worker-80-48", [80 * GiB, 48 * GiB])
    _, cands_ok = await _run_omni_selector(
        config, model, [worker_mixed_ok], weight_vram=40 * GiB
    )
    assert len(cands_ok) == 1
    assert cands_ok[0].gpu_indexes == [0, 1]


@pytest.mark.asyncio
async def test_multi_gpu_budget_diagnostics_use_physical_capacity_accurately(config):
    """Physical budget checks avoid cross-worker suppression and busy-GPU misattribution."""
    model_omni = _make_model("Qwen/Qwen2.5-Omni-7B", [CategoryEnum.LLM])
    pretrained = SimpleNamespace(
        model_type="qwen2_5_omni",
        architectures=["Qwen2_5OmniForConditionalGeneration"],
    )
    # Worker 1 is idle and under-budget (2x8 GiB -> 14 GiB < 16 GiB).
    # Worker 2 is also under-budget (2x8 GiB) and has low RAM.
    # Worker 2's RAM failure must not suppress Worker 1's budget-shortfall diagnostic.
    w_idle = _make_worker(1, "w-idle", [8 * GiB, 8 * GiB], ram_total=128 * GiB)
    w_low_ram = _make_worker(2, "w-low-ram", [8 * GiB, 8 * GiB], ram_total=1 * GiB)
    sel_cross, cands_cross = await _run_omni_selector(
        config,
        model_omni,
        [w_idle, w_low_ram],
        weight_vram=16 * GiB,
        pretrained_config=pretrained,
    )
    assert cands_cross == []
    assert "stage utilization" in " ".join(sel_cross.get_messages())

    # Open-topology 4x8 GiB worker with 2 GPUs busy (0 free) and 2 GPUs free (8 GiB).
    # Physically 3-4 GPUs satisfy the 18 GiB budget (21.6 / 28.8 GiB), so failure is
    # allocatable VRAM shortage rather than a 2-GPU stage budget shortfall.
    open_model = _make_model("org/Unknown-Omni-LLM", [CategoryEnum.LLM])
    w_busy = _make_worker(3, "w-4x8g", [8 * GiB] * 4)
    sel_busy, cands_busy = await _run_omni_selector(
        config,
        open_model,
        [w_busy],
        weight_vram=18 * GiB,
        allocatable_override=lambda w, gpu_type=None: SimpleNamespace(
            ram=128 * GiB, vram={0: 0, 1: 0, 2: 8 * GiB, 3: 8 * GiB}
        ),
    )
    assert cands_busy == []
    busy_msg = " ".join(sel_busy.get_messages())
    assert "allocatable VRAM across 4 GPUs" in busy_msg
    assert "below the estimated" not in busy_msg


@pytest.mark.asyncio
async def test_manual_multi_gpu_overcommit_preserves_exact_stage_fractions(config):
    """Manual overcommit on explicit multi-GPU stages keeps exact per-slot fractions."""
    worker = _make_worker(1, "worker-2x16g", [16 * GiB, 16 * GiB])
    override = (
        '{"0": {"devices": "0", "gpu_memory_utilization": 0.6}, '
        '"1": {"devices": "1", "gpu_memory_utilization": 0.3}}'
    )
    model = _make_model(
        "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
        [CategoryEnum.TEXT_TO_SPEECH],
        backend_parameters=["--omni", f"--stage-overrides={override}"],
        gpu_ids=["worker-2x16g:cuda:0", "worker-2x16g:cuda:1"],
    )
    # Trigger overcommit via insufficient host RAM while GPU 1 has 5 GiB free
    # (> 0.3*16 = 4.8 GiB, < uniform weight_share = 5.6 GiB).
    _, candidates = await _run_omni_selector(
        config,
        model,
        [worker],
        weight_vram=int(11.21 * GiB),
        allocatable_override=lambda w, gpu_type=None: SimpleNamespace(
            ram=1 * GiB, vram={0: 16 * GiB, 1: 5 * GiB}
        ),
    )
    assert len(candidates) == 1
    assert candidates[0].overcommit is True
    assert candidates[0].computed_resource_claim.vram == {
        0: int(16 * GiB * 0.6),
        1: int(16 * GiB * 0.3),
    }


@pytest.mark.asyncio
async def test_single_stage_explicit_multi_gpu_profile_enforces_per_rank_budget(config):
    """Single-stage multi-GPU explicit profiles (e.g. step_audio_2_asr) require per-rank budget."""
    model = _make_model("stepfun-ai/Step-Audio-2-ASR", [CategoryEnum.SPEECH_TO_TEXT])
    pretrained = SimpleNamespace(model_type="step_audio_2_asr")

    # step_audio_2_asr: 1 stage across devices 0,1 @ 0.8 -> 40 GiB model needs 20 GiB/rank.
    # [80 GiB, 16 GiB] gives 64 + 12.8 = 76.8 GiB total, but GPU 1 only gets 12.8 < 20 GiB.
    worker_bad = _make_worker(1, "worker-80-16", [80 * GiB, 16 * GiB])
    sel_bad, cands_bad = await _run_omni_selector(
        config, model, [worker_bad], weight_vram=40 * GiB, pretrained_config=pretrained
    )
    assert cands_bad == []
    assert "per-GPU requirement" in " ".join(sel_bad.get_messages())

    # [80 GiB, 32 GiB] gives 64 GiB and 25.6 GiB (>= 20 GiB each) -> admitted.
    worker_ok = _make_worker(2, "worker-80-32", [80 * GiB, 32 * GiB])
    _, cands_ok = await _run_omni_selector(
        config, model, [worker_ok], weight_vram=40 * GiB, pretrained_config=pretrained
    )
    assert len(cands_ok) == 1
    assert cands_ok[0].gpu_indexes == [0, 1]


@pytest.mark.asyncio
async def test_multi_gpu_budget_shortfall_prefers_closest_fitting_slot_count(config):
    """Equal-card open-topology diagnostics report the slot count with smallest deficit."""
    worker = _make_worker(1, "worker-3x8g", [8 * GiB] * 3)
    model = _make_model("org/Unknown-Omni-LLM", [CategoryEnum.LLM])
    # 25 GiB model on 3x8 GiB @ 90%: 2-GPU needs 12.5 GiB/rank, 3-GPU needs 8.33 GiB/rank.
    # Both have 7.2 GiB per-card budget; 3-GPU layout is closer and should be reported.
    sel, cands = await _run_omni_selector(config, model, [worker], weight_vram=25 * GiB)
    assert cands == []
    msg = " ".join(sel.get_messages())
    assert "3-GPU layout" in msg
    assert "8.33 GiB per-GPU requirement" in msg
