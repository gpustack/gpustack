import json
from pathlib import Path
from types import SimpleNamespace
import pytest

from gpustack.policies.base import ModelInstanceScheduleCandidate
from gpustack.schemas.models import (
    BackendEnum,
    CategoryEnum,
    ComputedResourceClaim,
    Model,
    ModelInstanceSubordinateWorker,
    SourceEnum,
)
from gpustack.utils.context_length import (
    DEFAULT_MAX_CONTEXT_LENGTH,
    DEFAULT_SPEECH_TO_TEXT_MAX_CONTEXT_LENGTH,
    FALLBACK_CONTEXT_LENGTH,
    default_context_length_cap,
    estimate_available_kv_bytes_per_gpu,
    estimate_request_kv_cache_bytes_per_gpu,
    estimate_weight_bytes_from_vram_claim,
    has_explicit_context_length,
    is_context_length_applicable,
    recommend_context_length,
    resolve_candidate_parallelism,
    resolve_kv_cache_dtype_from_parameters,
)
from gpustack.utils.model_config import safe_pretrained_config_from_dict

GIB = 1024**3


def _cfg(**kwargs):
    return SimpleNamespace(**kwargs)


def _candidate(vram_per_gpu: list[int], estimated_vram_claim: int):
    primary = {i: v for i, v in enumerate(vram_per_gpu)}
    return ModelInstanceScheduleCandidate(
        worker=SimpleNamespace(id=1, name="w1"),
        gpu_indexes=list(range(len(vram_per_gpu))),
        computed_resource_claim=ComputedResourceClaim(vram=primary),
        estimated_vram_claim=estimated_vram_claim,
    )


@pytest.mark.parametrize(
    "backend,family,categories,params,expected",
    [
        (BackendEnum.VLLM, BackendEnum.VLLM, [CategoryEnum.LLM], None, True),
        (BackendEnum.SGLANG, BackendEnum.SGLANG, [CategoryEnum.LLM], None, True),
        (
            BackendEnum.ASCEND_MINDIE,
            BackendEnum.ASCEND_MINDIE,
            [CategoryEnum.LLM],
            None,
            False,
        ),
        (BackendEnum.VLLM, BackendEnum.VLLM, [CategoryEnum.EMBEDDING], None, False),
        (
            BackendEnum.VLLM,
            BackendEnum.VLLM,
            [CategoryEnum.SPEECH_TO_TEXT],
            None,
            True,
        ),
        (
            BackendEnum.VLLM,
            BackendEnum.VLLM,
            [CategoryEnum.SPEECH_TO_TEXT],
            ["--omni"],
            False,
        ),
        (
            BackendEnum.SGLANG,
            BackendEnum.SGLANG,
            [CategoryEnum.SPEECH_TO_TEXT],
            None,
            False,
        ),
        (
            BackendEnum.VLLM,
            BackendEnum.VLLM,
            [CategoryEnum.TEXT_TO_SPEECH],
            None,
            False,
        ),
        (BackendEnum.VLLM, BackendEnum.VLLM, [CategoryEnum.LLM], ["--omni"], False),
        (BackendEnum.SGLANG, BackendEnum.SGLANG, [CategoryEnum.IMAGE], None, False),
    ],
)
def test_is_context_length_applicable(backend, family, categories, params, expected):
    model = Model(
        name="m",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/m",
        backend=backend,
        categories=categories,
        backend_parameters=params,
    )
    assert is_context_length_applicable(model, family) is expected


def test_kv_cache_gqa_and_tp_replication():
    # 32 layers, 4 KV heads, 128 head_dim, BF16 -> 65536 bytes/tok at TP1.
    cfg = _cfg(
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=4,
        head_dim=128,
        torch_dtype="bfloat16",
    )
    tp1 = estimate_request_kv_cache_bytes_per_gpu(cfg, 1024, tp_size=1)
    tp4 = estimate_request_kv_cache_bytes_per_gpu(cfg, 1024, tp_size=4)
    tp8 = estimate_request_kv_cache_bytes_per_gpu(cfg, 1024, tp_size=8)

    assert tp1 == 32 * 4 * (128 + 128) * 2 * 1024
    assert tp4 == tp1 // 4
    # TP > num_kv_heads replicates KV heads rather than dropping below 1 head per rank.
    assert tp8 == tp4


def test_kv_cache_mla_replicated_across_tp_and_sharded_across_pp():
    # DeepSeek-V3/R1 MLA: 61 layers, kv_lora_rank=512, qk_rope_head_dim=64, BF16.
    cfg = _cfg(
        num_hidden_layers=61,
        num_attention_heads=128,
        num_key_value_heads=128,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        torch_dtype="bfloat16",
    )
    tp1 = estimate_request_kv_cache_bytes_per_gpu(cfg, 131072, tp_size=1, pp_size=1)
    tp8 = estimate_request_kv_cache_bytes_per_gpu(cfg, 131072, tp_size=8, pp_size=1)
    pp2 = estimate_request_kv_cache_bytes_per_gpu(cfg, 131072, tp_size=8, pp_size=2)

    expected = 61 * (512 + 64) * 2 * 131072
    assert tp1 == expected
    # MLA stores a single compressed latent per rank; TP does not shard it.
    assert tp8 == expected
    assert pp2 == expected // 2


def test_kv_cache_fp8_dtype_halves_memory():
    cfg = _cfg(
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        torch_dtype="bfloat16",
    )
    bf16 = estimate_request_kv_cache_bytes_per_gpu(cfg, 8192)
    fp8 = estimate_request_kv_cache_bytes_per_gpu(cfg, 8192, kv_cache_dtype="fp8_e4m3")
    assert fp8 == bf16 // 2


def test_kv_cache_hybrid_and_sliding_window_layers():
    # 16 layers: 4 full_attention, 4 sliding_attention (window=4096), 8 linear_attention.
    layer_types = (
        ["full_attention"] * 4 + ["sliding_attention"] * 4 + ["linear_attention"] * 8
    )
    cfg = _cfg(
        num_hidden_layers=16,
        num_attention_heads=16,
        num_key_value_heads=4,
        head_dim=128,
        sliding_window=4096,
        layer_types=layer_types,
        torch_dtype="bfloat16",
    )
    # 4 full layers * 65536 + 4 sliding layers * min(4095 + 8192, 65536)
    expected_tokens = 4 * 65536 + 4 * (4095 + 8192)
    per_layer_tok = 4 * 256 * 2
    assert (
        estimate_request_kv_cache_bytes_per_gpu(cfg, 65536, max_in_flight_tokens=8192)
        == expected_tokens * per_layer_tok
    )


def test_kv_cache_qwen2_max_window_layers_partition():
    # Qwen2Config uses full attention for layers < max_window_layers and sliding
    # attention for layers >= max_window_layers.
    cfg = _cfg(
        num_hidden_layers=32,
        num_attention_heads=16,
        num_key_value_heads=4,
        head_dim=128,
        use_sliding_window=True,
        sliding_window=4096,
        max_window_layers=28,
        torch_dtype="bfloat16",
    )
    expected_tokens = 28 * 65536 + 4 * (4095 + 8192)
    per_layer_tok = 4 * 256 * 2
    assert (
        estimate_request_kv_cache_bytes_per_gpu(cfg, 65536, max_in_flight_tokens=8192)
        == expected_tokens * per_layer_tok
    )


def test_kv_cache_attention_free_ssm_returns_zero():
    cfg = _cfg(
        model_type="mamba2", num_hidden_layers=48, max_position_embeddings=262144
    )
    assert estimate_request_kv_cache_bytes_per_gpu(cfg, 131072) == 0
    assert (
        recommend_context_length(cfg, available_kv_bytes_per_gpu=4 * GIB)
        == DEFAULT_MAX_CONTEXT_LENGTH
    )


@pytest.mark.parametrize(
    "cfg_kwargs,available_kv_gib,tp_size,expected",
    [
        # DeepSeek-R1 MLA on 8xH200 (~35 GiB available KV per GPU) -> 128K
        (
            dict(
                num_hidden_layers=61,
                num_attention_heads=128,
                num_key_value_heads=128,
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                max_position_embeddings=163840,
            ),
            35.0,
            8,
            131072,
        ),
        # Qwen3-30B-A3B FP8 on 1x80G (~37.5 GiB available KV) -> 128K
        (
            dict(
                num_hidden_layers=48,
                num_attention_heads=32,
                num_key_value_heads=4,
                head_dim=128,
                max_position_embeddings=262144,
            ),
            37.5,
            1,
            131072,
        ),
        # Qwen2.5-32B FP8 on 1x80G (~35 GiB available KV) -> 64K
        (
            dict(
                num_hidden_layers=64,
                num_attention_heads=40,
                num_key_value_heads=8,
                head_dim=128,
                max_position_embeddings=131072,
            ),
            35.0,
            1,
            65536,
        ),
        # Llama-3.1-8B FP8 on 1x24G (~10.7 GiB available KV) -> 32K
        (
            dict(
                num_hidden_layers=32,
                num_attention_heads=32,
                num_key_value_heads=8,
                head_dim=128,
                max_position_embeddings=131072,
            ),
            10.7,
            1,
            32768,
        ),
        # Qwen2.5-14B BF16 on 1x48G (~10.2 GiB available KV) -> 16K
        (
            dict(
                num_hidden_layers=48,
                num_attention_heads=40,
                num_key_value_heads=8,
                head_dim=128,
                max_position_embeddings=131072,
            ),
            10.2,
            1,
            16384,
        ),
        # Llama-3.1-8B BF16 on 1x24G (~2.8 GiB available KV) -> 8K
        (
            dict(
                num_hidden_layers=32,
                num_attention_heads=32,
                num_key_value_heads=8,
                head_dim=128,
                max_position_embeddings=131072,
            ),
            2.8,
            1,
            8192,
        ),
        # Native 40960 model with plenty of VRAM -> preserves native 40960
        (
            dict(
                num_hidden_layers=36,
                num_attention_heads=32,
                num_key_value_heads=8,
                head_dim=128,
                max_position_embeddings=40960,
            ),
            40.0,
            1,
            40960,
        ),
        # Native 128000 model with plenty of VRAM -> preserves native 128000
        (
            dict(
                num_hidden_layers=32,
                num_attention_heads=32,
                num_key_value_heads=4,
                head_dim=128,
                max_position_embeddings=128000,
            ),
            40.0,
            1,
            128000,
        ),
        # Native 128000 model on tighter GPU -> steps down to 64K standard tier
        (
            dict(
                num_hidden_layers=32,
                num_attention_heads=32,
                num_key_value_heads=4,
                head_dim=128,
                max_position_embeddings=128000,
            ),
            12.0,
            1,
            65536,
        ),
        # Native <= 8K model -> None (no override needed)
        (
            dict(
                num_hidden_layers=32,
                num_attention_heads=32,
                num_key_value_heads=8,
                head_dim=128,
                max_position_embeddings=4096,
            ),
            40.0,
            1,
            None,
        ),
        # Unknown VRAM budget -> conservative 8K fallback
        (
            dict(
                num_hidden_layers=32,
                num_attention_heads=32,
                num_key_value_heads=8,
                head_dim=128,
                max_position_embeddings=131072,
            ),
            None,
            1,
            FALLBACK_CONTEXT_LENGTH,
        ),
        # Missing attention metadata -> conservative 8K fallback
        (
            dict(max_position_embeddings=131072),
            40.0,
            1,
            FALLBACK_CONTEXT_LENGTH,
        ),
    ],
)
def test_recommend_context_length_tiers(
    cfg_kwargs, available_kv_gib, tp_size, expected
):
    cfg = _cfg(**cfg_kwargs)
    avail = int(available_kv_gib * GIB) if available_kv_gib is not None else None
    assert (
        recommend_context_length(cfg, available_kv_bytes_per_gpu=avail, tp_size=tp_size)
        == expected
    )


def test_estimate_available_kv_bytes_per_gpu_uses_tightest_card_and_dp_weight_copies():
    # Multi-worker candidate: 2 GPUs on primary + 2 on subordinate, DP=2 -> TP=2.
    # Weight = 32 GiB (vram_claim = 32 * 1.2 + 2 = 40.4 GiB) -> 16 GiB/GPU with TP=2.
    vram_claim = int(32 * GIB * 1.2) + 2 * GIB
    cand = ModelInstanceScheduleCandidate(
        worker=SimpleNamespace(id=1, name="w1"),
        gpu_indexes=[0, 1],
        computed_resource_claim=ComputedResourceClaim(
            vram={0: int(80 * GIB * 0.9), 1: int(80 * GIB * 0.9)}
        ),
        subordinate_workers=[
            ModelInstanceSubordinateWorker(
                worker_id=2,
                gpu_indexes=[0, 1],
                computed_resource_claim=ComputedResourceClaim(
                    vram={0: int(48 * GIB * 0.9), 1: int(48 * GIB * 0.9)}
                ),
            )
        ],
        estimated_vram_claim=vram_claim,
    )
    avail, tp, pp = estimate_available_kv_bytes_per_gpu(
        cand,
        ["--distributed-executor-backend=mp", "--data-parallel-size=2"],
        BackendEnum.VLLM,
    )
    assert (tp, pp) == (2, 1)
    # Limiting GPU is 48G * 0.9 = 43.2 GiB; weight/GPU is 32/2 = 16 GiB -> non-KV ~18.8 GiB.
    expected = int(48 * GIB * 0.9) - int(16 * GIB * 1.05 + 2 * GIB)
    assert abs(avail - expected) < 1024


def test_has_explicit_context_length_vllm_and_sglang():
    assert has_explicit_context_length(["--max-model-len=64K"], BackendEnum.VLLM)
    assert has_explicit_context_length(
        ["--context-length", "32768"], BackendEnum.SGLANG
    )
    assert has_explicit_context_length(["--max-model-len=auto"], BackendEnum.VLLM)
    assert not has_explicit_context_length(["--tp=2"], BackendEnum.VLLM)


def test_estimate_available_kv_sglang_ep_size_not_treated_as_tp():
    # SGLang --ep-size is expert parallelism, not tensor parallelism.
    vram_claim = int(32 * GIB * 1.2) + 2 * GIB
    cand = _candidate([int(80 * GIB * 0.9)] * 4, estimated_vram_claim=vram_claim)

    _, tp_default, pp_default = estimate_available_kv_bytes_per_gpu(
        cand, ["--ep-size=8"], BackendEnum.SGLANG
    )
    assert (tp_default, pp_default) == (4, 1)

    _, tp_explicit, pp_explicit = estimate_available_kv_bytes_per_gpu(
        cand, ["--tp-size=2", "--ep-size=8", "--dp-size=2"], BackendEnum.SGLANG
    )
    assert (tp_explicit, pp_explicit) == (2, 1)


def test_estimate_available_kv_deducts_env_vram_claim_directly():
    # GPUSTACK_MODEL_VRAM_CLAIM already represents total non-KV model VRAM;
    # deduct it per model-parallel rank without inverting (x - 2 GiB) / 1.2.
    claim = 30 * GIB
    cand = _candidate(
        [int(80 * GIB * 0.9), int(80 * GIB * 0.9)], estimated_vram_claim=claim
    )
    avail, tp, pp = estimate_available_kv_bytes_per_gpu(
        cand,
        [],
        BackendEnum.VLLM,
        env={"GPUSTACK_MODEL_VRAM_CLAIM": str(claim)},
    )
    assert (tp, pp) == (2, 1)
    assert avail == int(80 * GIB * 0.9) - 15 * GIB


def test_estimate_available_kv_sglang_dp_attention_and_tp_alias():
    # With --enable-dp-attention, DP reuses TP GPUs (weights sharded across all
    # 8 GPUs) while non-MLA attention KV heads are sharded by tp // dp.
    weight = 160 * GIB
    vram_claim = int(weight * 1.2) + 2 * GIB
    cand = _candidate([int(80 * GIB * 0.9)] * 8, estimated_vram_claim=vram_claim)

    avail, attn_tp, pp = estimate_available_kv_bytes_per_gpu(
        cand,
        ["--tp-size=8", "--dp-size=8", "--enable-dp-attention"],
        BackendEnum.SGLANG,
    )
    assert (attn_tp, pp) == (1, 1)
    expected = int(80 * GIB * 0.9) - int((weight / 8) * 1.05 + 2 * GIB)
    assert abs(avail - expected) < 1024

    avail_partial, attn_tp_partial, pp_partial = estimate_available_kv_bytes_per_gpu(
        cand,
        ["--tp=8", "--attn-dp-size=2"],
        BackendEnum.SGLANG,
    )
    assert (attn_tp_partial, pp_partial) == (4, 1)
    assert abs(avail_partial - expected) < 1024

    # Combined outer DP + attention DP: --dp-size=2 replicates weights across
    # two 4-GPU groups while --attn-dp-size=2 halves attention TP within each.
    avail_combined, attn_tp_combined, pp_combined = estimate_available_kv_bytes_per_gpu(
        cand,
        ["--tp-size=4", "--dp-size=2", "--attn-dp-size=2"],
        BackendEnum.SGLANG,
    )
    assert (attn_tp_combined, pp_combined) == (2, 1)
    expected_combined = int(80 * GIB * 0.9) - int((weight / 4) * 1.05 + 2 * GIB)
    assert abs(avail_combined - expected_combined) < 1024


def test_estimate_available_kv_vllm_pcp_scales_tp_and_weight_replicas():
    # vLLM constraint: tp * pp * pcp * dp == total_gpus; weights are replicated
    # across pcp ranks just like dp.
    weight = 64 * GIB
    vram_claim = int(weight * 1.2) + 2 * GIB
    cand = _candidate([int(80 * GIB * 0.9)] * 8, estimated_vram_claim=vram_claim)

    avail, tp, pp = estimate_available_kv_bytes_per_gpu(
        cand,
        ["--prefill-context-parallel-size=2"],
        BackendEnum.VLLM,
    )
    assert (tp, pp) == (4, 1)
    # 8 GPUs with pcp=2 -> model_parallel_size = 4 -> 16 GiB weight per GPU.
    expected = int(80 * GIB * 0.9) - int((weight / 4) * 1.05 + 2 * GIB)
    assert abs(avail - expected) < 1024


def test_estimate_weight_bytes_overhead_only_returns_none():
    # A 2 GiB-only VRAM claim indicates weight size estimation failed; do not
    # treat the model as 0-byte weights.
    assert estimate_weight_bytes_from_vram_claim(2 * GIB) is None
    cand = _candidate([int(80 * GIB * 0.9)], estimated_vram_claim=2 * GIB)
    avail, tp, pp = estimate_available_kv_bytes_per_gpu(cand, [], BackendEnum.VLLM)
    assert avail is None
    assert (tp, pp) == (1, 1)


def test_kv_cache_mla_with_zero_qk_rope_head_dim():
    cfg = _cfg(
        num_hidden_layers=10,
        num_attention_heads=64,
        num_key_value_heads=64,
        head_dim=0,
        kv_lora_rank=512,
        qk_rope_head_dim=0,
        layer_types=["linear_attention"] * 6 + ["indexed_attention"] * 4,
        torch_dtype="bfloat16",
    )
    expected = 4 * 512 * 2 * 65536
    assert estimate_request_kv_cache_bytes_per_gpu(cfg, 65536) == expected


def test_kv_cache_unrecognized_layer_types_counted_conservatively():
    cfg = _cfg(
        num_hidden_layers=12,
        num_attention_heads=16,
        num_key_value_heads=4,
        head_dim=128,
        layer_types=["conv"] * 4 + ["minimax_m3_sparse"] * 8,
        torch_dtype="bfloat16",
    )
    # 4 conv layers -> 0 KV bytes; 8 unrecognized attention layers -> full seq_len.
    expected = 8 * 4 * 256 * 2 * 32768
    assert estimate_request_kv_cache_bytes_per_gpu(cfg, 32768) == expected


def test_kv_cache_gemma4_full_layers_ignore_inherited_sliding_window():
    fixture = (
        Path(__file__).resolve().parents[1]
        / "fixtures"
        / "model_configs"
        / "catalog"
        / "Gemma-4-E2B-it.json"
    )
    cfg = safe_pretrained_config_from_dict(json.loads(fixture.read_text()))
    # Gemma-4-E2B has 28 sliding layers (head_dim=256, sw=512) and 7 full layers
    # (head_dim=512, full seq_len), 1 KV head, BF16.
    seq_len = 131072
    sw_tokens = 512 - 1 + 8192
    expected = (28 * 1 * 512 * 2 * sw_tokens) + (7 * 1 * 1024 * 2 * seq_len)
    assert estimate_request_kv_cache_bytes_per_gpu(cfg, seq_len) == expected


def test_kv_cache_all_catalog_fixtures_never_crash_or_return_zero():
    fixtures_dir = (
        Path(__file__).resolve().parents[1] / "fixtures" / "model_configs" / "catalog"
    )
    manifest = json.loads((fixtures_dir / "manifest.json").read_text())
    skip_categories = {"speech_to_text", "text_to_speech", "image", "video"}

    for case in manifest["models"]:
        cfg = safe_pretrained_config_from_dict(
            json.loads((fixtures_dir / case["file"]).read_text())
        )
        kv = estimate_request_kv_cache_bytes_per_gpu(cfg, DEFAULT_MAX_CONTEXT_LENGTH)
        if not skip_categories.intersection(case.get("categories") or []):
            assert kv is not None and kv > 0, f"{case['file']} returned {kv}"


def test_kv_cache_per_layer_ambiguous_sliding_window_attribute():
    from transformers.integrations.heterogeneity.configuration_utils import (
        AmbiguousGlobalPerLayerAttributeError,
    )

    class _PerLayerView:
        def __init__(self, layers):
            self._layers = layers

        def __len__(self):
            return len(self._layers)

        def __iter__(self):
            return iter(self._layers)

    class _HeterogeneousConfig:
        per_layer_attributes = {"sliding_window"}
        layer_types = ["sliding_attention", "full_attention"]
        torch_dtype = "bfloat16"

        def __init__(self):
            self.per_layer_config = _PerLayerView(
                [
                    _cfg(
                        num_attention_heads=8,
                        num_key_value_heads=2,
                        head_dim=128,
                        sliding_window=1024,
                    ),
                    _cfg(
                        num_attention_heads=8,
                        num_key_value_heads=2,
                        head_dim=128,
                        sliding_window=None,
                    ),
                ]
            )

        @property
        def sliding_window(self):
            raise AmbiguousGlobalPerLayerAttributeError("sliding_window")

    seq_len = 65536
    sw_tokens = 1024 - 1 + 8192
    expected = (2 * 256 * 2 * sw_tokens) + (2 * 256 * 2 * seq_len)
    assert (
        estimate_request_kv_cache_bytes_per_gpu(_HeterogeneousConfig(), seq_len)
        == expected
    )


def test_kv_cache_max_window_layers_ge_num_layers_uses_full_attention():
    # When max_window_layers >= num_hidden_layers (even with use_sliding_window=True),
    # all layers 0..num_hidden_layers-1 use full attention, not sliding window.
    cfg = _cfg(
        num_hidden_layers=28,
        num_attention_heads=16,
        num_key_value_heads=4,
        head_dim=128,
        use_sliding_window=True,
        sliding_window=4096,
        max_window_layers=28,
        torch_dtype="bfloat16",
    )
    seq_len = 65536
    expected = 28 * 4 * 256 * 2 * seq_len
    assert estimate_request_kv_cache_bytes_per_gpu(cfg, seq_len) == expected


def test_estimate_available_kv_multinode_vllm_mp_ray_and_sglang():
    weight = 64 * GIB
    vram_claim = int(weight * 1.2) + 2 * GIB

    def _multinode_cand(node_gpu_counts):
        primary_vram = {i: int(80 * GIB * 0.9) for i in range(node_gpu_counts[0])}
        subs = [
            ModelInstanceSubordinateWorker(
                worker_id=idx + 2,
                gpu_indexes=list(range(count)),
                computed_resource_claim=ComputedResourceClaim(
                    vram={i: int(80 * GIB * 0.9) for i in range(count)}
                ),
            )
            for idx, count in enumerate(node_gpu_counts[1:])
        ]
        return ModelInstanceScheduleCandidate(
            worker=SimpleNamespace(id=1, name="w1"),
            gpu_indexes=list(range(node_gpu_counts[0])),
            computed_resource_claim=ComputedResourceClaim(vram=primary_vram),
            subordinate_workers=subs,
            estimated_vram_claim=vram_claim,
        )

    # vLLM MP multi-node on [4, 4] derives tp=4, pp=1, dp=2 (2 weight replicas).
    avail_mp, tp_mp, pp_mp = estimate_available_kv_bytes_per_gpu(
        _multinode_cand([4, 4]),
        ["--distributed-executor-backend=ray", "--distributed_executor_backend=mp"],
        BackendEnum.VLLM,
    )
    assert (tp_mp, pp_mp) == (4, 1)
    expected_mp = int(80 * GIB * 0.9) - int((weight / 4) * 1.05 + 2 * GIB)
    assert abs(avail_mp - expected_mp) < 1024

    # Independent vLLM-family custom backend defaults to MP on multi-node.
    avail_custom_mp, tp_custom_mp, pp_custom_mp = estimate_available_kv_bytes_per_gpu(
        _multinode_cand([4, 4]),
        [],
        BackendEnum.VLLM,
        backend="custom-vllm",
    )
    assert (tp_custom_mp, pp_custom_mp) == (4, 1)
    assert abs(avail_custom_mp - expected_mp) < 1024

    # vLLM Ray multi-node on [8, 8] derives tp=8, pp=2, dp=1 (sharded across 16 GPUs).
    avail_ray, tp_ray, pp_ray = estimate_available_kv_bytes_per_gpu(
        _multinode_cand([8, 8]), [], BackendEnum.VLLM
    )
    assert (tp_ray, pp_ray) == (8, 2)
    expected_ray = int(80 * GIB * 0.9) - int((weight / 16) * 1.05 + 2 * GIB)
    assert abs(avail_ray - expected_ray) < 1024

    # SGLang even multi-node [8, 8] -> tp=8, pp=2; uneven [4, 2] -> tp=1, pp=6.
    _, tp_sg_even, pp_sg_even = estimate_available_kv_bytes_per_gpu(
        _multinode_cand([8, 8]), [], BackendEnum.SGLANG
    )
    assert (tp_sg_even, pp_sg_even) == (8, 2)

    _, tp_sg_uneven, pp_sg_uneven = estimate_available_kv_bytes_per_gpu(
        _multinode_cand([4, 2]), [], BackendEnum.SGLANG
    )
    assert (tp_sg_uneven, pp_sg_uneven) == (1, 6)


def test_estimate_available_kv_vgpu_slice_applies_memory_utilization():
    weight = 8 * GIB
    vram_claim = int(weight * 1.2) + 2 * GIB
    # vGPU slice candidate records raw slice VRAM with gpu_indexes=None.
    cand = ModelInstanceScheduleCandidate(
        worker=SimpleNamespace(id=1, name="w1"),
        gpu_indexes=None,
        computed_resource_claim=ComputedResourceClaim(vram={0: 24 * GIB}),
        estimated_vram_claim=vram_claim,
    )
    avail_default, tp, pp = estimate_available_kv_bytes_per_gpu(
        cand, [], BackendEnum.VLLM
    )
    assert (tp, pp) == (1, 1)
    expected_default = int(24 * GIB * 0.9) - int(weight * 1.05 + 2 * GIB)
    assert abs(avail_default - expected_default) < 1024

    avail_custom, _, _ = estimate_available_kv_bytes_per_gpu(
        cand, ["--mem-fraction-static=0.8"], BackendEnum.SGLANG
    )
    expected_custom = int(24 * GIB * 0.8) - int(weight * 1.05 + 2 * GIB)
    assert abs(avail_custom - expected_custom) < 1024


def test_last_wins_parameter_parsing():
    assert (
        resolve_kv_cache_dtype_from_parameters(
            ["--kv-cache-dtype=fp8", "--kv-cache-dtype=auto"]
        )
        == "auto"
    )
    vram_claim = int(16 * GIB * 1.2) + 2 * GIB
    cand = _candidate([int(80 * GIB * 0.9)] * 4, estimated_vram_claim=vram_claim)
    _, tp, pp = estimate_available_kv_bytes_per_gpu(
        cand,
        ["--tp-size=4", "--tp-size=2", "--pp-size=1", "--pp-size=2"],
        BackendEnum.SGLANG,
    )
    assert (tp, pp) == (2, 2)


def test_kv_cache_mimo_hybrid_layer_pattern_and_deepseek_v41_conservative_fallback():
    fixtures_dir = (
        Path(__file__).resolve().parents[1] / "fixtures" / "model_configs" / "catalog"
    )
    seq_len = DEFAULT_MAX_CONTEXT_LENGTH

    # MiMo-V2.6-Pro: 10 full-attention (0) + 60 SWA-128 (1) layers via hybrid_layer_pattern.
    mimo_cfg = safe_pretrained_config_from_dict(
        json.loads((fixtures_dir / "MiMo-V2.6-Pro-MOPD.json").read_text())
    )
    mimo_kv = estimate_request_kv_cache_bytes_per_gpu(mimo_cfg, seq_len)
    sw_tokens = 128 - 1 + 8192
    expected_mimo = (10 * seq_len + 60 * sw_tokens) * (8 * (192 + 128) * 2)
    assert mimo_kv == expected_mimo

    # DeepSeek-V4.1-Flash: bare sliding_window=128 without layer_types or
    # use_sliding_window=True falls back conservatively to full attention.
    ds_cfg = safe_pretrained_config_from_dict(
        json.loads((fixtures_dir / "DeepSeek-V4.1-Flash-1214.json").read_text())
    )
    ds_kv = estimate_request_kv_cache_bytes_per_gpu(ds_cfg, seq_len)
    assert ds_kv == 10 * GIB


def test_kv_cache_per_layer_config_respects_use_sliding_window_false():
    cfg = _cfg(
        use_sliding_window=False,
        torch_dtype="bfloat16",
        per_layer_config=[
            _cfg(
                num_attention_heads=8,
                num_key_value_heads=2,
                head_dim=128,
                sliding_window=1024,
                use_sliding_window=None,
            ),
            _cfg(
                num_attention_heads=8,
                num_key_value_heads=2,
                head_dim=128,
                sliding_window=1024,
            ),
        ],
    )
    seq_len = 65536
    assert estimate_request_kv_cache_bytes_per_gpu(cfg, seq_len) == (
        2 * 2 * 256 * 2 * seq_len
    )

    # Without layer_types or explicit use_sliding_window=True, bare sliding_window
    # stays conservatively full attention.
    bare_cfg = _cfg(
        dtype="bfloat16",
        per_layer_config=[
            _cfg(
                num_attention_heads=8,
                num_key_value_heads=2,
                head_dim=128,
                sliding_window=1024,
            ),
        ],
    )
    assert estimate_request_kv_cache_bytes_per_gpu(bare_cfg, seq_len) == (
        1 * 2 * 256 * 2 * seq_len
    )


def test_kv_cache_max_window_layers_requires_use_sliding_window_true():
    # max_window_layers is only active when use_sliding_window is explicitly True.
    cfg = _cfg(
        num_hidden_layers=32,
        num_attention_heads=16,
        num_key_value_heads=4,
        head_dim=128,
        use_sliding_window=None,
        sliding_window=4096,
        max_window_layers=8,
        dtype="bfloat16",
    )
    seq_len = 65536
    assert estimate_request_kv_cache_bytes_per_gpu(cfg, seq_len) == (
        32 * 4 * 256 * 2 * seq_len
    )

    # Explicit use_sliding_window=False overrides all-sliding model types too.
    mistral_no_sw = _cfg(
        model_type="mistral",
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        use_sliding_window=False,
        sliding_window=4096,
        dtype="bfloat16",
    )
    assert estimate_request_kv_cache_bytes_per_gpu(mistral_no_sw, seq_len) == (
        32 * 8 * 256 * 2 * seq_len
    )


def test_estimate_available_kv_narrow_explicit_tp_on_manual_gpus():
    # Explicit --tp=2 on 4 manually selected GPUs shards weights across 2 GPUs, not 4.
    weight = 32 * GIB
    vram_claim = int(weight * 1.2) + 2 * GIB
    cand = _candidate([int(80 * GIB * 0.9)] * 4, estimated_vram_claim=vram_claim)

    avail, tp, pp = estimate_available_kv_bytes_per_gpu(
        cand, ["--tp=2"], BackendEnum.VLLM
    )
    assert (tp, pp) == (2, 1)
    expected = int(80 * GIB * 0.9) - int((weight / 2) * 1.05 + 2 * GIB)
    assert abs(avail - expected) < 1024


def test_is_context_length_applicable_tolerates_none_categories():
    model = SimpleNamespace(
        backend=BackendEnum.VLLM, categories=None, backend_parameters=None
    )
    assert is_context_length_applicable(model, BackendEnum.VLLM) is True
    omni_model = SimpleNamespace(
        backend=BackendEnum.VLLM, categories=None, backend_parameters=["--omni"]
    )
    assert is_context_length_applicable(omni_model, BackendEnum.VLLM) is False


def test_sglang_multinode_dpa_without_explicit_tp_pp_dp():
    # SGLang multi-node [8, 8] with --attn-dp-size=2 (no tp/pp/dp) launches
    # tp=8, pp=2 (weight_mp_size=16) and attention TP = 8 // 2 = 4.
    weight = 160 * GIB
    vram_claim = int(weight * 1.2) + 2 * GIB
    cand = ModelInstanceScheduleCandidate(
        worker=SimpleNamespace(id=1, name="w1"),
        gpu_indexes=list(range(8)),
        computed_resource_claim=ComputedResourceClaim(
            vram={i: int(80 * GIB * 0.9) for i in range(8)}
        ),
        subordinate_workers=[
            ModelInstanceSubordinateWorker(
                worker_id=2,
                gpu_indexes=list(range(8)),
                computed_resource_claim=ComputedResourceClaim(
                    vram={i: int(80 * GIB * 0.9) for i in range(8)}
                ),
            )
        ],
        estimated_vram_claim=vram_claim,
    )
    avail, attn_tp, pp = estimate_available_kv_bytes_per_gpu(
        cand, ["--attn-dp-size=2"], BackendEnum.SGLANG
    )
    assert (attn_tp, pp) == (4, 2)
    expected = int(80 * GIB * 0.9) - int((weight / 16) * 1.05 + 2 * GIB)
    assert abs(avail - expected) < 1024


def test_single_node_explicit_dp_without_tp_uses_tp_1():
    # On single-node / Ray, explicit --dp without --tp suppresses auto-TP -> tp=1.
    weight = 16 * GIB
    vram_claim = int(weight * 1.2) + 2 * GIB
    cand = _candidate([int(80 * GIB * 0.9)] * 4, estimated_vram_claim=vram_claim)

    avail_vllm, tp_vllm, pp_vllm = estimate_available_kv_bytes_per_gpu(
        cand, ["--data-parallel-size=2"], BackendEnum.VLLM
    )
    assert (tp_vllm, pp_vllm) == (1, 1)
    expected = int(80 * GIB * 0.9) - int(weight * 1.05 + 2 * GIB)
    assert abs(avail_vllm - expected) < 1024

    avail_sg, tp_sg, pp_sg = estimate_available_kv_bytes_per_gpu(
        cand, ["--dp-size=2"], BackendEnum.SGLANG
    )
    assert (tp_sg, pp_sg) == (1, 1)
    assert abs(avail_sg - expected) < 1024


def test_kv_dtype_root_config_fallback_and_float8_spelling():
    # Root config declares float32 while text_config omits dtype.
    cfg = _cfg(
        dtype="float32",
        text_config=_cfg(
            num_hidden_layers=16,
            num_attention_heads=16,
            num_key_value_heads=4,
            head_dim=128,
        ),
    )
    f32 = estimate_request_kv_cache_bytes_per_gpu(cfg, 8192)
    fp8 = estimate_request_kv_cache_bytes_per_gpu(
        cfg, 8192, kv_cache_dtype="float8_e4m3fn"
    )
    assert f32 == 16 * 4 * 256 * 4 * 8192
    assert fp8 == f32 // 4


def test_sglang_pure_sliding_window_uses_full_token_cache():
    # Mistral 7B v0.1 has 32 all-sliding layers (sliding_window=4096).
    # At 32K, full-token KV is 4.0 GiB while SWA is ~1.5 GiB.
    # vLLM evicts outside the window (32K fits in 3.5 GiB), whereas SGLang
    # allocates a full-token cache and must step down to 8K.
    mistral = _cfg(
        model_type="mistral",
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        sliding_window=4096,
        max_position_embeddings=32768,
        torch_dtype="bfloat16",
    )
    budget = int(3.5 * GIB)

    vllm_kv_32k = estimate_request_kv_cache_bytes_per_gpu(
        mistral, 32768, backend_family=BackendEnum.VLLM
    )
    sglang_kv_32k = estimate_request_kv_cache_bytes_per_gpu(
        mistral, 32768, backend_family=BackendEnum.SGLANG
    )
    assert sglang_kv_32k == 4 * GIB
    assert vllm_kv_32k < 2 * GIB

    assert (
        recommend_context_length(
            mistral,
            available_kv_bytes_per_gpu=budget,
            backend_family=BackendEnum.VLLM,
        )
        == 32768
    )
    assert (
        recommend_context_length(
            mistral,
            available_kv_bytes_per_gpu=budget,
            backend_family=BackendEnum.SGLANG,
        )
        == 8192
    )


def test_hybrid_swa_respects_engine_disable_flags():
    # Gemma 3 4B layout: 34 layers (5:1 sliding:full), 4 KV heads, head_dim=256,
    # bf16. SGLang does not include Gemma 3 in its hybrid-SWA allowlist and
    # allocates full KV cache for all layers (~17 GiB at 128K), whereas vLLM
    # applies hybrid SWA pooling unless --disable-hybrid-kv-cache-manager is set.
    gemma3 = _cfg(
        model_type="gemma3_text",
        num_hidden_layers=34,
        num_attention_heads=8,
        num_key_value_heads=4,
        head_dim=256,
        sliding_window=1024,
        layer_types=(["sliding_attention"] * 5 + ["full_attention"]) * 5
        + ["sliding_attention"] * 4,
        max_position_embeddings=131072,
        torch_dtype="bfloat16",
    )
    full_kv_128k = 34 * 4 * 512 * 2 * 131072

    sg_default = estimate_request_kv_cache_bytes_per_gpu(
        gemma3, 131072, backend_family=BackendEnum.SGLANG
    )
    vllm_default = estimate_request_kv_cache_bytes_per_gpu(
        gemma3, 131072, backend_family=BackendEnum.VLLM
    )
    assert sg_default == full_kv_128k
    assert vllm_default < full_kv_128k

    # With an 8 GiB KV budget, SGLang needs ~17 GiB for 128K (4.25 GiB for 32K,
    # 8.5 GiB at 2x margin) and must step down to 16K rather than recommending 128K.
    assert (
        recommend_context_length(
            gemma3,
            available_kv_bytes_per_gpu=8 * GIB,
            backend_family=BackendEnum.SGLANG,
        )
        == 16384
    )

    # Disabling hybrid KV manager on vLLM also falls back to full-token cache.
    vllm_disabled = estimate_request_kv_cache_bytes_per_gpu(
        gemma3,
        131072,
        backend_family=BackendEnum.VLLM,
        backend_parameters=["--disable-hybrid-kv-cache-manager"],
    )
    assert vllm_disabled == full_kv_128k


def test_vllm_mla_disable_env_falls_back_to_uncompressed_mha():
    fixture_path = (
        Path(__file__).resolve().parents[1]
        / "fixtures"
        / "model_configs"
        / "deepseek_v3.json"
    )
    cfg = safe_pretrained_config_from_dict(json.loads(fixture_path.read_text()))
    seq_len = 32768
    tp_size = 8

    mla_kv = estimate_request_kv_cache_bytes_per_gpu(
        cfg,
        seq_len,
        tp_size=tp_size,
        backend_family=BackendEnum.VLLM,
    )
    mha_kv = estimate_request_kv_cache_bytes_per_gpu(
        cfg,
        seq_len,
        tp_size=tp_size,
        backend_family=BackendEnum.VLLM,
        env={"VLLM_MLA_DISABLE": "1"},
    )
    # Compressed MLA: 61 * (512 + 64) * 2 * 32768 = ~2.14 GiB.
    # Uncompressed MHA (tp=8 -> 16 kv heads/rank, padded head_dim=192):
    # 61 * 16 * (2 * 192) * 2 * 32768 = ~22.88 GiB (>10x larger).
    assert mla_kv == 61 * (512 + 64) * 2 * seq_len
    assert mha_kv == 61 * (128 // tp_size) * (2 * 192) * 2 * seq_len
    assert mha_kv > mla_kv * 10

    # With a 16 GiB KV budget, compressed MLA fits 64K while VLLM_MLA_DISABLE=1
    # must step down to 8K.
    assert (
        recommend_context_length(
            cfg,
            available_kv_bytes_per_gpu=16 * GIB,
            tp_size=tp_size,
            backend_family=BackendEnum.VLLM,
        )
        == 65536
    )
    assert (
        recommend_context_length(
            cfg,
            available_kv_bytes_per_gpu=16 * GIB,
            tp_size=tp_size,
            backend_family=BackendEnum.VLLM,
            env={"VLLM_MLA_DISABLE": "1"},
        )
        == 8192
    )


def test_untyped_hybrid_per_layer_config_uses_hybrid_sliding_flag():
    # Per-layer config without explicit layer_types: 2 full layers + 6 sliding layers.
    full_layer = _cfg(
        num_attention_heads=16,
        num_key_value_heads=4,
        head_dim=128,
        use_sliding_window=False,
        sliding_window=None,
    )
    sw_layer = _cfg(
        num_attention_heads=16,
        num_key_value_heads=4,
        head_dim=128,
        use_sliding_window=True,
        sliding_window=1024,
    )
    cfg = _cfg(
        model_type="custom_hybrid",
        per_layer_config=[full_layer] * 2 + [sw_layer] * 6,
        torch_dtype="bfloat16",
    )
    seq_len = 65536
    full_kv = 8 * 4 * 256 * 2 * seq_len

    # vLLM applies hybrid SWA reduction by default; SGLang sizes conservatively as full.
    sg_default = estimate_request_kv_cache_bytes_per_gpu(
        cfg, seq_len, backend_family=BackendEnum.SGLANG
    )
    vllm_default = estimate_request_kv_cache_bytes_per_gpu(
        cfg, seq_len, backend_family=BackendEnum.VLLM
    )
    assert sg_default == full_kv
    assert vllm_default < full_kv

    # Disabling hybrid KV manager on vLLM also falls back to full-token KV.
    vllm_disabled = estimate_request_kv_cache_bytes_per_gpu(
        cfg,
        seq_len,
        backend_family=BackendEnum.VLLM,
        backend_parameters=["--disable-hybrid-kv-cache-manager"],
    )
    assert vllm_disabled == full_kv


def test_run_command_memory_utilization_tightens_regular_gpu_kv_budget():
    # When selector budgeted at default 0.9 on a 24 GiB card but run_command sets
    # --gpu-memory-utilization=0.5 (or --mem-fraction-static=0.5), KV sizing
    # clamps against physical GPU total * 0.5 rather than budgeting at 0.9.
    weight = 8.5 * GIB
    vram_claim = int(weight * 1.2) + 2 * GIB
    cand = ModelInstanceScheduleCandidate(
        worker=SimpleNamespace(
            id=1,
            name="w1",
            status=SimpleNamespace(
                gpu_devices=[
                    SimpleNamespace(index=0, memory=SimpleNamespace(total=24 * GIB))
                ]
            ),
        ),
        gpu_indexes=[0],
        computed_resource_claim=ComputedResourceClaim(vram={0: int(24 * GIB * 0.9)}),
        estimated_vram_claim=vram_claim,
    )

    avail_default, _, _ = estimate_available_kv_bytes_per_gpu(
        cand, [], BackendEnum.VLLM
    )
    avail_vllm_05, _, _ = estimate_available_kv_bytes_per_gpu(
        cand, ["--gpu-memory-utilization=0.5"], BackendEnum.VLLM
    )
    avail_sg_05, _, _ = estimate_available_kv_bytes_per_gpu(
        cand, ["--mem-fraction-static=0.5"], BackendEnum.SGLANG
    )
    non_kv = int(weight * 1.05 + 2 * GIB)
    assert abs(avail_default - (int(24 * GIB * 0.9) - non_kv)) < 1024
    assert abs(avail_vllm_05 - (int(24 * GIB * 0.5) - non_kv)) < 1024
    assert abs(avail_sg_05 - (int(24 * GIB * 0.5) - non_kv)) < 1024
    assert avail_vllm_05 < avail_default


def test_hybrid_disable_flags_follow_last_wins_semantics():
    hybrid = _cfg(
        model_type="gemma3_text",
        num_hidden_layers=12,
        num_attention_heads=16,
        num_key_value_heads=4,
        head_dim=128,
        sliding_window=1024,
        layer_types=["full_attention"] * 2 + ["sliding_attention"] * 10,
        max_position_embeddings=131072,
        torch_dtype="bfloat16",
    )
    seq_len = 65536
    swa_kv = estimate_request_kv_cache_bytes_per_gpu(
        hybrid, seq_len, backend_family=BackendEnum.VLLM
    )
    full_kv = 12 * 4 * 256 * 2 * seq_len
    assert swa_kv < full_kv

    # Later negation or false value overrides an earlier disable flag.
    assert (
        estimate_request_kv_cache_bytes_per_gpu(
            hybrid,
            seq_len,
            backend_family=BackendEnum.VLLM,
            backend_parameters=[
                "--disable-hybrid-kv-cache-manager",
                "--no-disable-hybrid-kv-cache-manager",
            ],
        )
        == swa_kv
    )
    assert (
        estimate_request_kv_cache_bytes_per_gpu(
            hybrid,
            seq_len,
            backend_family=BackendEnum.VLLM,
            backend_parameters=[
                "--no-disable-hybrid-kv-cache-manager",
                "--disable-hybrid-kv-cache-manager",
            ],
        )
        == full_kv
    )
    assert (
        estimate_request_kv_cache_bytes_per_gpu(
            hybrid,
            seq_len,
            backend_family=BackendEnum.VLLM,
            backend_parameters=["--response-role=a --disable-hybrid-kv-cache-manager"],
            tokenized=True,
        )
        == swa_kv
    )
    # A separate value remains one token even if it contains a flag name.
    assert (
        estimate_request_kv_cache_bytes_per_gpu(
            hybrid,
            seq_len,
            backend_family=BackendEnum.VLLM,
            backend_parameters=[
                "--response-role",
                "a --disable-hybrid-kv-cache-manager",
            ],
        )
        == swa_kv
    )
    # A line continuation within a packed parameter introduces a real flag.
    assert (
        estimate_request_kv_cache_bytes_per_gpu(
            hybrid,
            seq_len,
            backend_family=BackendEnum.VLLM,
            backend_parameters=["--tp 2 \\\n--disable-hybrid-kv-cache-manager"],
        )
        == full_kv
    )
    assert (
        estimate_request_kv_cache_bytes_per_gpu(
            hybrid,
            seq_len,
            backend_family=BackendEnum.SGLANG,
            backend_parameters=[
                "--disable-hybrid-swa-memory=true",
                "--disable-hybrid-swa-memory=false",
            ],
        )
        == full_kv
    )


def test_multinode_run_command_utilization_clamps_subordinate_gpu_total():
    # Heterogeneous multi-node candidate (80 GiB primary + 24 GiB subordinate)
    # with --gpu-memory-utilization=0.5 must clamp against the 24 GiB subordinate.
    w_primary = SimpleNamespace(
        id=1,
        name="w-80g",
        status=SimpleNamespace(
            gpu_devices=[
                SimpleNamespace(index=0, memory=SimpleNamespace(total=80 * GIB))
            ]
        ),
    )
    w_sub = SimpleNamespace(
        id=2,
        name="w-24g",
        status=SimpleNamespace(
            gpu_devices=[
                SimpleNamespace(index=0, memory=SimpleNamespace(total=24 * GIB))
            ]
        ),
    )
    weight = 16 * GIB
    vram_claim = int(weight * 1.2) + 2 * GIB
    cand = ModelInstanceScheduleCandidate(
        worker=w_primary,
        gpu_indexes=[0],
        computed_resource_claim=ComputedResourceClaim(vram={0: int(80 * GIB * 0.9)}),
        subordinate_workers=[
            ModelInstanceSubordinateWorker(
                worker_id=2,
                gpu_indexes=[0],
                computed_resource_claim=ComputedResourceClaim(
                    vram={0: int(24 * GIB * 0.9)}
                ),
            )
        ],
        estimated_vram_claim=vram_claim,
    )

    avail, _, _ = estimate_available_kv_bytes_per_gpu(
        cand,
        ["--gpu-memory-utilization=0.5"],
        BackendEnum.VLLM,
        workers=[w_primary, w_sub],
    )
    non_kv_per_gpu = int((weight / 2) * 1.05 + 2 * GIB)
    assert abs(avail - (int(24 * GIB * 0.5) - non_kv_per_gpu)) < 1024


def test_explicit_parallelism_exceeding_candidate_gpus_is_clamped():
    # Parallelism flags from run_command larger than the candidate's allocated
    # GPUs must be bounded by num_gpus so weights/KV are not over-sharded.
    weight = 16 * GIB
    vram_claim = int(weight * 1.2) + 2 * GIB
    cand_1 = _candidate([int(80 * GIB * 0.9)], estimated_vram_claim=vram_claim)
    avail_1, tp_1, pp_1 = estimate_available_kv_bytes_per_gpu(
        cand_1, ["--tp=4", "--pp=2"], BackendEnum.VLLM
    )
    assert (tp_1, pp_1) == (1, 1)
    expected_1 = int(80 * GIB * 0.9) - int(weight * 1.05 + 2 * GIB)
    assert abs(avail_1 - expected_1) < 1024

    cand_2 = _candidate([int(80 * GIB * 0.9)] * 2, estimated_vram_claim=vram_claim)
    avail_2, tp_2, pp_2 = estimate_available_kv_bytes_per_gpu(
        cand_2, ["--tp=4", "--pp=2"], BackendEnum.SGLANG
    )
    assert (tp_2, pp_2) == (2, 1)
    expected_2 = int(80 * GIB * 0.9) - int((weight / 2) * 1.05 + 2 * GIB)
    assert abs(avail_2 - expected_2) < 1024


def test_is_context_length_applicable_detects_omni_in_run_command():
    omni_via_cmd = SimpleNamespace(
        backend=BackendEnum.VLLM,
        categories=None,
        backend_parameters=None,
        run_command="vllm serve {{model_path}} --omni",
    )
    assert is_context_length_applicable(omni_via_cmd, BackendEnum.VLLM) is False

    omni_with_categories = SimpleNamespace(
        backend=BackendEnum.VLLM,
        categories=[CategoryEnum.LLM],
        backend_parameters=None,
        run_command="vllm serve {{model_path}} --omni",
    )
    assert is_context_length_applicable(omni_with_categories, BackendEnum.VLLM) is False


def test_context_applicability_splits_only_stored_parameters():
    model = SimpleNamespace(
        categories=None,
        run_command='{{model_path}} --response-role="a --config demo"',
        backend_parameters=None,
    )
    assert is_context_length_applicable(model, BackendEnum.VLLM)
    model.backend_parameters = ["--config /etc/vllm.yaml"]
    assert not is_context_length_applicable(model, BackendEnum.VLLM)


def test_vllm_kv_cache_memory_bytes_caps_available_kv_budget():
    # BF16 Llama 3.1 8B on an 80 GiB GPU with --kv-cache-memory-bytes=4294967296
    # (4 GiB) allocates a 4 GiB KV pool: 128K needs 16 GiB, 16K needs 2 GiB
    # (4 GiB with 2x margin) -> recommends 16384 instead of 131072.
    llama8b = _cfg(
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        max_position_embeddings=131072,
        torch_dtype="bfloat16",
    )
    weight = 15 * GIB
    vram_claim = int(weight * 1.2) + 2 * GIB
    cand = _candidate([int(80 * GIB * 0.9)], estimated_vram_claim=vram_claim)

    avail_default, tp, pp = estimate_available_kv_bytes_per_gpu(
        cand, [], BackendEnum.VLLM
    )
    assert avail_default > 50 * GIB
    assert (
        recommend_context_length(
            llama8b,
            available_kv_bytes_per_gpu=avail_default,
            tp_size=tp,
            pp_size=pp,
            backend_family=BackendEnum.VLLM,
        )
        == 131072
    )

    for flag, expected_bytes, expected_tier in (
        ("--kv-cache-memory-bytes=4294967296", 4 * GIB, 16384),
        ("--kv-cache-memory-bytes=4G", 4 * GIB, 16384),
        # Lowercase 'g' is decimal (4 * 10^9 = 3.725 GiB < 4 GiB needed for 16K * 2x).
        ("--kv-cache-memory-bytes=4g", 4 * 1000**3, 8192),
    ):
        avail_capped, tp, pp = estimate_available_kv_bytes_per_gpu(
            cand, [flag], BackendEnum.VLLM
        )
        assert avail_capped == expected_bytes
        assert (
            recommend_context_length(
                llama8b,
                available_kv_bytes_per_gpu=avail_capped,
                tp_size=tp,
                pp_size=pp,
                backend_family=BackendEnum.VLLM,
                backend_parameters=[flag],
            )
            == expected_tier
        )

    # Non-vLLM suffix (e.g. GiB) is ignored rather than misparsed.
    avail_invalid, _, _ = estimate_available_kv_bytes_per_gpu(
        cand, ["--kv-cache-memory-bytes=4GiB"], BackendEnum.VLLM
    )
    assert avail_invalid == avail_default

    # When weight_bytes is unknown, explicit KV bytes is still clamped to GPU VRAM.
    cand_no_weight = _candidate([int(16 * GIB * 0.9)], estimated_vram_claim=None)
    avail_clamped, _, _ = estimate_available_kv_bytes_per_gpu(
        cand_no_weight, ["--kv-cache-memory-bytes=64G"], BackendEnum.VLLM
    )
    assert avail_clamped == int(16 * GIB * 0.9)


def test_chunked_local_attention_disabled_by_default_on_vllm_and_sglang():
    # Llama 4 (48 layers: 36 chunked_attention + 12 full_attention, 8 kv heads,
    # head_dim=128, bf16, attention_chunk_size=8192) at TP4:
    # - Full-token KV at 128K = 48 * 2 * 256 * 2 * 131072 = 6.0 GiB.
    # - Hybrid chunked KV at 128K = (12 * 131072 + 36 * 16384) * 1024 = 2.0625 GiB.
    # vLLM disables hybrid KV cache manager by default for chunked local attention,
    # so default 4.5 GiB budget must NOT recommend 128K; opting in via
    # --no-disable-hybrid-kv-cache-manager enables hybrid savings -> 128K.
    llama4 = _cfg(
        model_type="llama4_text",
        num_hidden_layers=48,
        num_attention_heads=40,
        num_key_value_heads=8,
        head_dim=128,
        attention_chunk_size=8192,
        layer_types=(["chunked_attention"] * 3 + ["full_attention"]) * 12,
        max_position_embeddings=131072,
        torch_dtype="bfloat16",
    )
    budget = int(4.5 * GIB)

    vllm_default_kv = estimate_request_kv_cache_bytes_per_gpu(
        llama4, 131072, tp_size=4, backend_family=BackendEnum.VLLM
    )
    sglang_default_kv = estimate_request_kv_cache_bytes_per_gpu(
        llama4, 131072, tp_size=4, backend_family=BackendEnum.SGLANG
    )
    vllm_opted_in_kv = estimate_request_kv_cache_bytes_per_gpu(
        llama4,
        131072,
        tp_size=4,
        backend_family=BackendEnum.VLLM,
        backend_parameters=["--no-disable-hybrid-kv-cache-manager"],
    )
    assert vllm_default_kv == 6 * GIB
    assert sglang_default_kv == 6 * GIB
    assert vllm_opted_in_kv < 2.2 * GIB

    assert (
        recommend_context_length(
            llama4,
            available_kv_bytes_per_gpu=budget,
            tp_size=4,
            backend_family=BackendEnum.VLLM,
        )
        == 32768
    )
    assert (
        recommend_context_length(
            llama4,
            available_kv_bytes_per_gpu=budget,
            tp_size=4,
            backend_family=BackendEnum.VLLM,
            backend_parameters=["--no-disable-hybrid-kv-cache-manager"],
        )
        == 131072
    )
    assert (
        recommend_context_length(
            llama4,
            available_kv_bytes_per_gpu=budget,
            tp_size=4,
            backend_family=BackendEnum.VLLM,
            backend_parameters=["--disable-hybrid-kv-cache-manager=false"],
        )
        == 131072
    )


def test_candidate_min_physical_gpu_total_filters_by_gpu_type_on_mixed_vendor_worker():
    from gpustack.utils.context_length import _candidate_min_physical_gpu_total

    w1 = SimpleNamespace(
        id=1,
        status=SimpleNamespace(
            gpu_devices=[
                SimpleNamespace(
                    index=0, type="rocm", memory=SimpleNamespace(total=24 * GIB)
                ),
                SimpleNamespace(
                    index=0, type="cuda", memory=SimpleNamespace(total=80 * GIB)
                ),
            ]
        ),
    )
    w2 = SimpleNamespace(
        id=2,
        status=SimpleNamespace(
            gpu_devices=[
                SimpleNamespace(
                    index=0, type="rocm", memory=SimpleNamespace(total=16 * GIB)
                ),
                SimpleNamespace(
                    index=0, type="cuda", memory=SimpleNamespace(total=40 * GIB)
                ),
            ]
        ),
    )
    sub = SimpleNamespace(
        worker_id=2,
        gpu_indexes=[0],
        gpu_type=None,
        computed_resource_claim=SimpleNamespace(vram={0: int(40 * GIB * 0.9)}),
    )
    cand = SimpleNamespace(
        worker=w1,
        gpu_indexes=[0],
        gpu_type="cuda",
        computed_resource_claim=SimpleNamespace(vram={0: int(80 * GIB * 0.9)}),
        estimated_vram_claim=16 * GIB,
        subordinate_workers=[sub],
    )
    assert _candidate_min_physical_gpu_total(cand, workers=[w1, w2]) == 40 * GIB

    avail, tp, pp = estimate_available_kv_bytes_per_gpu(
        cand,
        ["--gpu-memory-utilization=0.9"],
        BackendEnum.VLLM,
        workers=[w1, w2],
    )
    # Limiting physical GPU is w2's 40 GiB CUDA (not 16/24 GiB ROCm).
    assert tp == 1
    assert pp == 2
    assert avail > 20 * GIB


def test_vllm_config_file_disables_auto_context_length():
    model = Model(
        name="m",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/model",
        backend=BackendEnum.VLLM,
        categories=[CategoryEnum.LLM],
    )
    assert not is_context_length_applicable(
        model, BackendEnum.VLLM, launch_args=["--config", "/etc/vllm.yaml"]
    )
    assert not is_context_length_applicable(
        model, BackendEnum.VLLM, launch_args=["--config=/etc/vllm.yaml"]
    )


def test_recommend_context_length_steps_below_8k_when_8k_cannot_fit():
    # Llama 3.1 8B BF16: 1x 8K request = 1 GiB, 1x 4K = 512 MiB, 1x 2K = 256 MiB,
    # 1x 1K = 128 MiB. Never recommend 8K when even a single 8K request overflows.
    cfg = _cfg(
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        max_position_embeddings=131072,
        torch_dtype="bfloat16",
    )
    assert (
        recommend_context_length(cfg, available_kv_bytes_per_gpu=512 * 1024**2) == 4096
    )
    assert (
        recommend_context_length(cfg, available_kv_bytes_per_gpu=300 * 1024**2) == 2048
    )
    assert (
        recommend_context_length(cfg, available_kv_bytes_per_gpu=150 * 1024**2) == 1024
    )
    assert (
        recommend_context_length(cfg, available_kv_bytes_per_gpu=64 * 1024**2) is None
    )
    assert recommend_context_length(cfg, available_kv_bytes_per_gpu=0) is None
    assert recommend_context_length(cfg, available_kv_bytes_per_gpu=-1 * GIB) is None


def test_vllm_managed_lb_and_executor_params_match_worker_parallelism():
    # Managed external LB on 2 nodes x 1 GPU replicates weights across both cards
    # (dp=2, tp=1, pp=1), rather than splitting via Ray pp=2.
    weight = 16 * GIB
    vram_claim = int(weight * 1.2) + 2 * GIB
    sub = ModelInstanceSubordinateWorker(
        worker_id=2,
        gpu_indexes=[0],
        computed_resource_claim=ComputedResourceClaim(vram={0: int(24 * GIB * 0.9)}),
    )
    cand = SimpleNamespace(
        worker=SimpleNamespace(id=1),
        gpu_indexes=[0],
        computed_resource_claim=ComputedResourceClaim(vram={0: int(24 * GIB * 0.9)}),
        estimated_vram_claim=vram_claim,
        subordinate_workers=[sub],
    )
    avail_lb, tp_lb, pp_lb = estimate_available_kv_bytes_per_gpu(
        cand,
        ["--data-parallel-external-lb"],
        BackendEnum.VLLM,
        backend=BackendEnum.VLLM,
    )
    expected_full_weight = int(24 * GIB * 0.9) - int(weight * 1.05 + 2 * GIB)
    assert (tp_lb, pp_lb) == (1, 1)
    assert abs(avail_lb - expected_full_weight) < 1024

    # Worker model_executor_backend reads model.backend_parameters, not run_command.
    # Custom image with --distributed-executor-backend=ray only in run_command still
    # launches MP dp_only (tp=1, pp=1, full weights per GPU).
    avail_exec, tp_exec, pp_exec = estimate_available_kv_bytes_per_gpu(
        cand,
        ["--distributed-executor-backend=ray"],
        BackendEnum.VLLM,
        backend=BackendEnum.VLLM,
        image_name="vllm/vllm-openai:v0.18.0",
        executor_parameters=[],
    )
    assert (tp_exec, pp_exec) == (1, 1)
    assert abs(avail_exec - expected_full_weight) < 1024


@pytest.mark.parametrize(
    "executor_params,expected_pp",
    [(None, 1), (["--distributed-executor-backend ray"], 2)],
)
def test_executor_selection_keeps_rendered_values_intact(executor_params, expected_pp):
    tp, pp, _ = resolve_candidate_parallelism(
        ["--response-role=a --distributed-executor-backend=ray"],
        BackendEnum.VLLM,
        num_gpus=2,
        per_node_gpus=[1, 1],
        backend=BackendEnum.VLLM,
        image_name="vllm/vllm-openai:v0.18.0",
        executor_parameters=executor_params,
        tokenized=True,
    )
    assert (tp, pp) == (1, expected_pp)


@pytest.mark.parametrize(
    "categories,expected_cap",
    [
        ([CategoryEnum.SPEECH_TO_TEXT], DEFAULT_SPEECH_TO_TEXT_MAX_CONTEXT_LENGTH),
        ([CategoryEnum.LLM], DEFAULT_MAX_CONTEXT_LENGTH),
        ([CategoryEnum.LLM, CategoryEnum.SPEECH_TO_TEXT], DEFAULT_MAX_CONTEXT_LENGTH),
        ([], DEFAULT_MAX_CONTEXT_LENGTH),
    ],
)
def test_default_context_length_cap(categories, expected_cap):
    model = Model(
        name="m",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/m",
        backend=BackendEnum.VLLM,
        categories=categories,
    )
    assert default_context_length_cap(model) == expected_cap


def test_speech_to_text_weight_inversion_and_qwen3_asr_recommendation():
    """Non-LLM VRAM claims invert 512 MiB overhead and cap Qwen3-ASR at 8K."""
    fixture = (
        Path(__file__).resolve().parents[1]
        / "fixtures"
        / "model_configs"
        / "catalog"
        / "Qwen3-ASR-1.7B.json"
    )
    cfg = safe_pretrained_config_from_dict(json.loads(fixture.read_text()))

    # Qwen3-ASR-1.7B: ~4.375 GiB weights * 1.2 + 512 MiB = 5.75 GiB claim.
    weight_bytes = int(4.375 * GIB)
    vram_claim = int(weight_bytes * 1.2) + 512 * 1024**2
    cand_16g = _candidate([int(16 * GIB * 0.9)], estimated_vram_claim=vram_claim)
    avail_16g, tp, pp = estimate_available_kv_bytes_per_gpu(
        cand_16g, [], BackendEnum.VLLM, is_llm=False
    )
    expected_avail = int(16 * GIB * 0.9) - int(weight_bytes * 1.05 + 2 * GIB)
    assert (tp, pp) == (1, 1)
    assert abs(avail_16g - expected_avail) < 1024
    assert (
        recommend_context_length(
            cfg,
            available_kv_bytes_per_gpu=avail_16g,
            cap=DEFAULT_SPEECH_TO_TEXT_MAX_CONTEXT_LENGTH,
            backend_family=BackendEnum.VLLM,
        )
        == 8192
    )

    cand_8g = _candidate([int(8 * GIB * 0.9)], estimated_vram_claim=vram_claim)
    avail_8g, _, _ = estimate_available_kv_bytes_per_gpu(
        cand_8g, [], BackendEnum.VLLM, is_llm=False
    )
    assert (
        recommend_context_length(
            cfg,
            available_kv_bytes_per_gpu=avail_8g,
            cap=DEFAULT_SPEECH_TO_TEXT_MAX_CONTEXT_LENGTH,
            backend_family=BackendEnum.VLLM,
        )
        == 4096
    )

    # Whisper models have native max_target_positions <= 8192 and need no override.
    whisper_cfg = _cfg(
        num_hidden_layers=32,
        num_attention_heads=20,
        num_key_value_heads=20,
        head_dim=64,
        max_target_positions=448,
        torch_dtype="float16",
    )
    assert (
        recommend_context_length(
            whisper_cfg,
            available_kv_bytes_per_gpu=avail_16g,
            cap=DEFAULT_SPEECH_TO_TEXT_MAX_CONTEXT_LENGTH,
            backend_family=BackendEnum.VLLM,
        )
        is None
    )
