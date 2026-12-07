"""Resource- and model-aware default context length estimation.

Estimates per-GPU KV cache usage from a model's Hugging Face config using the
same per-rank geometry as vLLM V1 and SGLang (TP KV-head replication, MLA
latent replication, PP layer sharding, hybrid recurrent layers, and sliding or
chunked local attention windows), then selects the largest standard context
tier up to 128K that fits the estimated KV budget with concurrency headroom.
"""

import logging
import math
from typing import Any, List, Mapping, Optional, Sequence, Tuple

from transformers.integrations.heterogeneity.configuration_utils import (
    AmbiguousGlobalPerLayerAttributeError,
)

from gpustack.schemas.models import (
    BackendEnum,
    CategoryEnum,
    is_audio_model,
    is_image_or_video_model,
    is_omni_model,
)
from gpustack.utils.command import (
    find_bool_parameter,
    find_last_int_parameter,
    find_last_parameter,
    find_parameter,
    resolve_executor_backend,
)
from gpustack.utils.model_config import get_hf_text_config, get_max_model_len
from gpustack.utils.vllm_topology import (
    parse_user_parallelism,
    validate_multinode_topology,
    vllm_executor_parameter,
)

logger = logging.getLogger(__name__)

DEFAULT_MAX_CONTEXT_LENGTH = 131072
FALLBACK_CONTEXT_LENGTH = 8192
CONTEXT_LENGTH_TIERS: Tuple[int, ...] = (131072, 65536, 32768, 16384, 8192)
DEFAULT_CONCURRENCY_MARGIN = 2.0
DEFAULT_CHUNKED_PREFILL_TOKENS = 8192

# Per-GPU fixed overhead for PyTorch context, NCCL buffers, and CUDA graphs.
PER_GPU_OVERHEAD_BYTES = 2 * 1024**3
WEIGHT_ACTIVATION_OVERHEAD_FACTOR = 1.05

# Inverse of gpustack.policies.utils.estimate_model_vram for LLM models:
# VRAM = WEIGHT_SIZE * 1.2 + 2 GiB.
_LLM_VRAM_CLAIM_OVERHEAD_BYTES = 2 * 1024**3
_LLM_VRAM_CLAIM_FACTOR = 1.2

_ATTENTION_FREE_MODEL_TYPES = frozenset({"mamba", "mamba2", "falcon_mamba"})
_ALL_SLIDING_MODEL_TYPES = frozenset({"mistral", "mixtral"})
_ZERO_KV_LAYER_TYPES = frozenset(
    {
        "linear_attention",
        "mamba",
        "mamba2",
        "conv",
        "moe",
        "mlp",
        "recurrent",
        "deltanet",
        "gated_deltanet",
        "ssd",
        "rwkv",
    }
)
_SLIDING_LAYER_TYPES = frozenset({"sliding_attention", "sliding_window"})
_CHUNKED_LAYER_TYPES = frozenset({"chunked_attention"})

CONTEXT_LENGTH_PARAM_BY_FAMILY = {
    BackendEnum.VLLM: "max-model-len",
    BackendEnum.SGLANG: "context-length",
}

CONTEXT_LENGTH_ALIASES_BY_FAMILY = {
    BackendEnum.VLLM: ["max-model-len", "max_model_len"],
    BackendEnum.SGLANG: ["context-length", "context_length"],
}


def get_context_length_param_name(backend_family: Optional[str]) -> Optional[str]:
    """Return the canonical CLI flag name (without leading dashes) for a backend."""
    return CONTEXT_LENGTH_PARAM_BY_FAMILY.get(backend_family)


def get_context_length_param_aliases(backend_family: Optional[str]) -> List[str]:
    """Return recognized CLI flag aliases for context length on a backend."""
    return list(CONTEXT_LENGTH_ALIASES_BY_FAMILY.get(backend_family, []))


def has_explicit_context_length(
    backend_parameters: Optional[Sequence[str]],
    backend_family: Optional[str],
) -> bool:
    """Return True when backend_parameters already declares a context length."""
    aliases = get_context_length_param_aliases(backend_family)
    if not aliases or not backend_parameters:
        return False
    return find_parameter(list(backend_parameters), aliases) is not None


def resolve_kv_cache_dtype_from_parameters(
    backend_parameters: Optional[Sequence[str]],
) -> Optional[str]:
    """Read an explicit KV cache dtype parameter if supplied."""
    if not backend_parameters:
        return None
    return find_last_parameter(
        list(backend_parameters),
        ["kv-cache-dtype", "kv_cache_dtype"],
    )


def is_context_length_applicable(model: Any, backend_family: Optional[str]) -> bool:
    """Whether automatic context-length defaulting applies to this model and backend."""
    if backend_family not in CONTEXT_LENGTH_PARAM_BY_FAMILY:
        return False
    categories = getattr(model, "categories", None) or []
    if categories and CategoryEnum.LLM not in categories:
        return False
    if categories:
        if (
            is_audio_model(model)
            or is_image_or_video_model(model)
            or is_omni_model(model, backend_family=backend_family)
        ):
            return False
    elif backend_family == BackendEnum.VLLM and find_bool_parameter(
        list(getattr(model, "backend_parameters", None) or []), ["omni"]
    ):
        return False
    return True


def estimate_weight_bytes_from_vram_claim(vram_claim: Optional[int]) -> Optional[int]:
    """Recover approximate model weight size from an LLM selector VRAM claim.

    Returns ``None`` when ``vram_claim`` does not exceed the fixed 2 GiB
    framework overhead (e.g., when weight-size estimation failed and fell back
    to overhead-only).
    """
    if vram_claim is None or vram_claim <= _LLM_VRAM_CLAIM_OVERHEAD_BYTES:
        return None
    return int((vram_claim - _LLM_VRAM_CLAIM_OVERHEAD_BYTES) / _LLM_VRAM_CLAIM_FACTOR)


def candidate_per_gpu_reserved_vram(candidate: Any) -> List[int]:
    """Collect the reserved VRAM bytes for every GPU assigned to a candidate."""
    reserved: List[int] = []
    primary_claim = getattr(candidate, "computed_resource_claim", None)
    if primary_claim and primary_claim.vram:
        reserved.extend(int(v) for v in primary_claim.vram.values() if v and v > 0)
    for sub in getattr(candidate, "subordinate_workers", None) or []:
        sub_claim = getattr(sub, "computed_resource_claim", None)
        if sub_claim and sub_claim.vram:
            reserved.extend(int(v) for v in sub_claim.vram.values() if v and v > 0)
    return reserved


def candidate_per_node_gpu_counts(candidate: Any) -> List[int]:
    """Return per-worker GPU counts ``[primary, *subordinates]`` for a candidate."""
    counts: List[int] = []
    primary_claim = getattr(candidate, "computed_resource_claim", None)
    if primary_claim and primary_claim.vram:
        primary_count = sum(1 for v in primary_claim.vram.values() if v and v > 0)
        if primary_count > 0:
            counts.append(primary_count)
    for sub in getattr(candidate, "subordinate_workers", None) or []:
        sub_claim = getattr(sub, "computed_resource_claim", None)
        if sub_claim and sub_claim.vram:
            sub_count = sum(1 for v in sub_claim.vram.values() if v and v > 0)
            if sub_count > 0:
                counts.append(sub_count)
    return counts


def _distributed_ray_or_sglang_parallelism(
    per_node_gpus: Sequence[int],
) -> Tuple[int, int]:
    """Mirror ``cal_distributed_parallelism_arguments`` for Ray and SGLang multi-node."""
    if len(set(per_node_gpus)) == 1:
        return max(1, per_node_gpus[0]), len(per_node_gpus)
    return 1, max(1, sum(per_node_gpus))


def _resolve_vllm_executor_backend(
    params: List[str],
    backend: Optional[str],
    backend_version: Optional[str],
    image_name: Optional[str],
) -> str:
    """Mirror ``model_executor_backend`` for vLLM distributed launcher selection."""
    explicit = vllm_executor_parameter(params)
    if explicit is not None:
        return "mp" if explicit == "mp" else "ray"
    if backend and backend != BackendEnum.VLLM:
        return "mp"
    return resolve_executor_backend(None, backend_version, image_name)


def _resolve_vllm_parallelism(
    params: List[str],
    total_gpus: int,
    per_node_gpus: Optional[Sequence[int]],
    backend: Optional[str],
    backend_version: Optional[str],
    image_name: Optional[str],
) -> Tuple[int, int, int]:
    parsed = parse_user_parallelism(params, last_wins=True)
    pcp = max(1, parsed.pcp or 1)
    if per_node_gpus and len(per_node_gpus) > 1:
        executor = _resolve_vllm_executor_backend(
            params, backend, backend_version, image_name
        )
        if executor == "mp":
            try:
                topology = validate_multinode_topology(list(per_node_gpus), parsed)
                return topology.tp, topology.pp, max(1, topology.tp * topology.pp)
            except ValueError:
                pass
        elif (
            parsed.tp is None
            and parsed.pp is None
            and parsed.dp is None
            and parsed.pcp is None
        ):
            tp, pp = _distributed_ray_or_sglang_parallelism(per_node_gpus)
            return tp, pp, max(1, tp * pp)

    dp = max(1, parsed.dp or 1)
    pp = max(1, parsed.pp or 1)
    if parsed.tp is not None:
        tp = max(1, parsed.tp)
    elif parsed.dp is not None or parsed.pp is not None:
        # Outside vLLM MP multi-node, explicit --dp/--pp suppresses worker
        # auto-TP injection so vLLM runs with tp=1 unless --tp is also set.
        tp = 1
    else:
        tp = max(1, total_gpus // (dp * pcp * pp))
    return tp, pp, max(1, tp * pp)


def _resolve_sglang_parallelism(
    params: List[str],
    total_gpus: int,
    per_node_gpus: Optional[Sequence[int]],
) -> Tuple[int, int, int]:
    dp_raw = find_last_int_parameter(params, ["data-parallel-size", "dp-size", "dp"])
    attn_dp_raw = find_last_int_parameter(
        params, ["attn-dp-size", "attention-data-parallel-size"]
    )
    enable_dp_attention = find_bool_parameter(
        params, ["enable-dp-attention"], last_wins=True
    )
    pp_raw = find_last_int_parameter(params, ["pp-size", "pipeline-parallel-size"])
    tp_raw = find_last_int_parameter(params, ["tp-size", "tensor-parallel-size", "tp"])

    dp_flag = max(1, dp_raw or 1)
    attn_dp_flag = max(1, attn_dp_raw or 1)
    pp = max(1, pp_raw or 1)

    if enable_dp_attention and attn_dp_flag == 1:
        # Legacy DPA syntax: --dp-size specifies attention DP inside the TP group
        # without replicating weights across separate GPU groups.
        attn_dp = dp_flag
    else:
        # Outer DP replicates weights across GPU groups; --attn-dp-size only
        # partitions attention KV heads inside each TP group.
        attn_dp = attn_dp_flag

    if (
        per_node_gpus
        and len(per_node_gpus) > 1
        and tp_raw is None
        and pp_raw is None
        and dp_raw is None
    ):
        tp, pp = _distributed_ray_or_sglang_parallelism(per_node_gpus)
        attn_tp = max(1, tp // attn_dp)
        return attn_tp, pp, max(1, tp * pp)

    if tp_raw is not None:
        tp = max(1, tp_raw)
    elif dp_raw is not None or pp_raw is not None:
        # Explicit --dp/--pp suppresses worker auto-TP injection in sglang.py.
        tp = 1
    else:
        tp = total_gpus
    attn_tp = max(1, tp // attn_dp)
    return attn_tp, pp, max(1, tp * pp)


def resolve_candidate_parallelism(
    backend_parameters: Optional[Sequence[str]],
    backend_family: Optional[str],
    num_gpus: int,
    *,
    per_node_gpus: Optional[Sequence[int]] = None,
    backend: Optional[str] = None,
    backend_version: Optional[str] = None,
    image_name: Optional[str] = None,
) -> Tuple[int, int, int]:
    """Resolve ``(attn_tp_size, pp_size, weight_mp_size)`` for ``num_gpus`` cards.

    ``weight_mp_size`` is the number of GPUs sharding one full copy of model
    weights (``tp * pp`` before dividing by attention-DP). ``attn_tp_size`` is
    the tensor-parallel degree sharding attention KV heads.
    """
    params = list(backend_parameters or [])
    total_gpus = max(1, num_gpus)
    if backend_family == BackendEnum.VLLM:
        return _resolve_vllm_parallelism(
            params, total_gpus, per_node_gpus, backend, backend_version, image_name
        )
    if backend_family == BackendEnum.SGLANG:
        return _resolve_sglang_parallelism(params, total_gpus, per_node_gpus)
    return total_gpus, 1, total_gpus


def _resolve_memory_utilization(
    backend_parameters: Optional[Sequence[str]],
    backend_family: Optional[str],
) -> float:
    """Resolve the engine's GPU memory utilization fraction for raw slice VRAM."""
    default_util = 0.9
    if not backend_parameters:
        return default_util
    if backend_family == BackendEnum.VLLM:
        aliases = ["gpu-memory-utilization", "gpu_memory_utilization"]
    elif backend_family == BackendEnum.SGLANG:
        aliases = ["mem-fraction-static", "mem_fraction_static"]
    else:
        return default_util
    raw = find_last_parameter(list(backend_parameters), aliases)
    if raw is None:
        return default_util
    try:
        value = float(raw)
        if 0.0 < value <= 1.0:
            return value
    except (TypeError, ValueError):
        pass
    return default_util


def _parse_env_vram_claim(env: Optional[Mapping[str, Any]]) -> Optional[int]:
    if not env or "GPUSTACK_MODEL_VRAM_CLAIM" not in env:
        return None
    try:
        value = int(env["GPUSTACK_MODEL_VRAM_CLAIM"])
        return value if value > 0 else None
    except (TypeError, ValueError):
        return None


def estimate_available_kv_bytes_per_gpu(
    candidate: Any,
    backend_parameters: Optional[Sequence[str]],
    backend_family: Optional[str],
    *,
    weight_bytes: Optional[int] = None,
    env: Optional[Mapping[str, Any]] = None,
    backend: Optional[str] = None,
    backend_version: Optional[str] = None,
    image_name: Optional[str] = None,
) -> Tuple[Optional[int], int, int]:
    """Estimate per-GPU KV cache memory budget and return ``(kv_bytes, tp, pp)``.

    Uses the tightest GPU assigned to the candidate because KV cache pools must
    accommodate every rank equally.
    """
    per_gpu_reserved = candidate_per_gpu_reserved_vram(candidate)
    if not per_gpu_reserved:
        return None, 1, 1

    num_gpus = len(per_gpu_reserved)
    per_node_gpus = candidate_per_node_gpu_counts(candidate)
    tp_size, pp_size, weight_mp_size = resolve_candidate_parallelism(
        backend_parameters,
        backend_family,
        num_gpus,
        per_node_gpus=per_node_gpus,
        backend=backend,
        backend_version=backend_version,
        image_name=image_name,
    )

    model_parallel_size = max(1, weight_mp_size)
    limiting_gpu_vram = min(per_gpu_reserved)
    if getattr(candidate, "gpu_indexes", None) is None:
        # vGPU / GPU Instance Type claims record raw slice or card VRAM rather
        # than utilization-adjusted VRAM, so apply the engine's fraction here.
        limiting_gpu_vram = int(
            limiting_gpu_vram
            * _resolve_memory_utilization(backend_parameters, backend_family)
        )

    env_vram_claim = _parse_env_vram_claim(env)
    if weight_bytes is None and env_vram_claim is not None:
        # GPUSTACK_MODEL_VRAM_CLAIM already represents total non-KV model VRAM
        # (overriding weight * 1.2 + 2 GiB), so deduct it directly per rank.
        non_kv_per_gpu = int(env_vram_claim / model_parallel_size)
        return limiting_gpu_vram - non_kv_per_gpu, tp_size, pp_size

    if weight_bytes is None:
        weight_bytes = estimate_weight_bytes_from_vram_claim(
            getattr(candidate, "estimated_vram_claim", None)
        )
    if weight_bytes is None:
        return None, tp_size, pp_size

    weight_per_gpu = weight_bytes / model_parallel_size
    non_kv_per_gpu = int(
        weight_per_gpu * WEIGHT_ACTIVATION_OVERHEAD_FACTOR + PER_GPU_OVERHEAD_BYTES
    )
    return limiting_gpu_vram - non_kv_per_gpu, tp_size, pp_size


def _config_field(config: Any, name: str, default: Any = None) -> Any:
    if isinstance(config, dict):
        return config.get(name, default)
    try:
        return getattr(config, name, default)
    except AmbiguousGlobalPerLayerAttributeError:
        return default


def _positive_int(value: Any) -> Optional[int]:
    if type(value) is int and value > 0:
        return value
    return None


def _resolve_kv_dtype_bytes(
    text_config: Any,
    kv_cache_dtype: Optional[str],
    fallback_config: Any = None,
) -> float:
    """Resolve bytes per KV cache element from CLI flag or model dtype."""
    if kv_cache_dtype:
        normalized = str(kv_cache_dtype).strip().lower()
        if normalized != "auto":
            if "fp4" in normalized or "int4" in normalized:
                return 0.5
            if (
                "fp8" in normalized
                or "float8" in normalized
                or "int8" in normalized
                or normalized == "c8"
            ):
                return 1.0
            if "32" in normalized or normalized == "float":
                return 4.0
            if "16" in normalized:
                return 2.0

    raw_dtype = _config_field(text_config, "dtype") or _config_field(
        text_config, "torch_dtype"
    )
    if raw_dtype is None and fallback_config is not None:
        raw_dtype = _config_field(fallback_config, "dtype") or _config_field(
            fallback_config, "torch_dtype"
        )
    if raw_dtype is not None:
        dtype_name = str(raw_dtype).lower()
        if "float32" in dtype_name or dtype_name == "float":
            return 4.0
    return 2.0


def _layer_effective_tokens(
    kind: str,
    seq_len: int,
    sliding_window: Optional[int],
    chunk_size: Optional[int],
    max_in_flight_tokens: int,
) -> int:
    """Return effective KV-cached tokens for one layer of type ``kind``.

    Known recurrent / non-attention layers hold fixed-size state (0 paged KV
    tokens). Unrecognized layer kinds are conservatively counted as full
    attention (``seq_len``) rather than skipped as 0-byte layers.
    """
    if kind in _ZERO_KV_LAYER_TYPES:
        return 0
    if kind in _SLIDING_LAYER_TYPES:
        if sliding_window:
            return min(sliding_window - 1 + max_in_flight_tokens, seq_len)
        return seq_len
    if kind in _CHUNKED_LAYER_TYPES:
        if chunk_size:
            return min(chunk_size + max_in_flight_tokens, seq_len)
        return seq_len
    return seq_len


def _sliding_window_layer_tokens(
    text_config: Any,
    num_layers: int,
    seq_len: int,
    sliding_window: int,
    max_in_flight_tokens: int,
) -> Optional[Tuple[int, int]]:
    use_sliding = _config_field(text_config, "use_sliding_window")
    if use_sliding is False:
        return None
    model_type = str(_config_field(text_config, "model_type") or "").lower()
    if use_sliding is not True and model_type not in _ALL_SLIDING_MODEL_TYPES:
        return None
    sliding_tokens = min(sliding_window - 1 + max_in_flight_tokens, seq_len)
    max_window_layers = _positive_int(_config_field(text_config, "max_window_layers"))
    if max_window_layers is not None and max_window_layers < num_layers:
        # In HF Qwen2Config, layers 0..max_window_layers-1 use full attention
        # and layers >= max_window_layers use sliding_attention.
        full_layers = max_window_layers
        sw_layers = num_layers - full_layers
        return num_layers, full_layers * seq_len + sw_layers * sliding_tokens
    if max_window_layers is None:
        return num_layers, num_layers * sliding_tokens
    return None


def _effective_layer_tokens(
    text_config: Any,
    num_layers: int,
    seq_len: int,
    max_in_flight_tokens: int,
) -> Tuple[int, int]:
    """Return ``(full_equiv_layers, total_effective_tokens_across_layers)``.

    Accounts for hybrid recurrent layers (zero paged attention tokens), sliding
    window layers (``sliding_window - 1 + max_in_flight_tokens``), and chunked
    local attention layers (``attention_chunk_size + max_in_flight_tokens``).
    """
    sliding_window = _positive_int(_config_field(text_config, "sliding_window"))
    chunk_size = _positive_int(_config_field(text_config, "attention_chunk_size"))

    layer_types = _config_field(text_config, "layer_types") or _config_field(
        text_config, "layers_block_type"
    )
    if isinstance(layer_types, (list, tuple)) and layer_types:
        total_tokens = 0
        active_layers = 0
        for raw_kind in layer_types:
            tokens = _layer_effective_tokens(
                str(raw_kind).lower(),
                seq_len,
                sliding_window,
                chunk_size,
                max_in_flight_tokens,
            )
            if tokens > 0:
                total_tokens += tokens
                active_layers += 1
        return active_layers, total_tokens

    hybrid_layer_pattern = _config_field(text_config, "hybrid_layer_pattern")
    if (
        isinstance(hybrid_layer_pattern, (list, tuple))
        and hybrid_layer_pattern
        and all(
            type(entry) is int and entry in (0, 1) for entry in hybrid_layer_pattern
        )
    ):
        sliding_tokens = (
            min(sliding_window - 1 + max_in_flight_tokens, seq_len)
            if sliding_window
            else seq_len
        )
        sw_layers = sum(hybrid_layer_pattern)
        full_layers = len(hybrid_layer_pattern) - sw_layers
        return len(hybrid_layer_pattern), (
            full_layers * seq_len + sw_layers * sliding_tokens
        )

    pattern = _config_field(text_config, "hybrid_override_pattern")
    if isinstance(pattern, str) and pattern:
        attention_layers = pattern.count("*")
        return attention_layers, attention_layers * seq_len

    if sliding_window:
        sliding_result = _sliding_window_layer_tokens(
            text_config, num_layers, seq_len, sliding_window, max_in_flight_tokens
        )
        if sliding_result is not None:
            return sliding_result

    return num_layers, num_layers * seq_len


def _layer_bytes_per_token(
    layer: Any, tp_size: int, dtype_bytes: float
) -> Optional[float]:
    """Return KV cache bytes per token per GPU for a single layer config."""
    # MLA stores a single compressed latent vector (kv_lora_rank + qk_rope_head_dim)
    # replicated on every TP rank (head_size_v == 0, num_kv_heads_per_rank == 1).
    kv_lora_rank = _positive_int(_config_field(layer, "kv_lora_rank"))
    if kv_lora_rank:
        qk_rope_head_dim = _positive_int(_config_field(layer, "qk_rope_head_dim")) or 0
        return (kv_lora_rank + qk_rope_head_dim) * dtype_bytes

    num_attn = _positive_int(_config_field(layer, "num_attention_heads"))
    num_kv = _positive_int(_config_field(layer, "num_key_value_heads")) or num_attn
    head_dim = _positive_int(_config_field(layer, "head_dim"))
    if head_dim is None:
        hidden = _positive_int(_config_field(layer, "hidden_size"))
        if hidden and num_attn:
            head_dim = hidden // num_attn
    if not num_kv or not head_dim:
        return None
    v_head_dim = _positive_int(_config_field(layer, "v_head_dim")) or head_dim
    # TP shards KV heads down to 1; further TP ranks replicate heads.
    kv_heads_per_rank = max(1, math.ceil(num_kv / max(1, tp_size)))
    return kv_heads_per_rank * (head_dim + v_head_dim) * dtype_bytes


def _estimate_per_layer_config_kv_bytes(
    text_config: Any,
    per_layer_config: Sequence[Any],
    seq_len: int,
    tp_size: int,
    pp_size: int,
    dtype_bytes: float,
    max_in_flight_tokens: int,
) -> Optional[int]:
    """Estimate per-GPU KV bytes when each layer declares its own dimensions."""
    layer_types = _config_field(text_config, "layer_types") or _config_field(
        text_config, "layers_block_type"
    )
    if not isinstance(layer_types, (list, tuple)):
        layer_types = None
    global_sw = _positive_int(_config_field(text_config, "sliding_window"))
    global_chunk = _positive_int(_config_field(text_config, "attention_chunk_size"))
    global_use_sw = _config_field(text_config, "use_sliding_window")
    model_type = str(_config_field(text_config, "model_type") or "").lower()

    total_bytes = 0.0
    for idx, layer in enumerate(per_layer_config):
        raw_kind = (
            layer_types[idx]
            if layer_types is not None and idx < len(layer_types)
            else _config_field(layer, "layer_type")
        )
        if raw_kind is not None:
            layer_sw = (
                _positive_int(_config_field(layer, "sliding_window")) or global_sw
            )
            layer_chunk = (
                _positive_int(_config_field(layer, "attention_chunk_size"))
                or global_chunk
            )
            layer_tokens = _layer_effective_tokens(
                str(raw_kind).lower(),
                seq_len,
                layer_sw,
                layer_chunk,
                max_in_flight_tokens,
            )
            if layer_tokens == 0:
                continue
        else:
            layer_use_sw = _config_field(layer, "use_sliding_window")
            if layer_use_sw is None:
                layer_use_sw = global_use_sw
            layer_sw = _positive_int(_config_field(layer, "sliding_window"))
            use_layer_sw = layer_use_sw is True or (
                layer_use_sw is not False and model_type in _ALL_SLIDING_MODEL_TYPES
            )
            layer_tokens = (
                min(layer_sw - 1 + max_in_flight_tokens, seq_len)
                if layer_sw and use_layer_sw
                else seq_len
            )

        bytes_per_token = _layer_bytes_per_token(layer, tp_size, dtype_bytes)
        if bytes_per_token is None:
            return None
        total_bytes += bytes_per_token * layer_tokens
    return int(math.ceil(total_bytes / max(1, pp_size)))


def _has_per_layer_config(text_config: Any) -> bool:
    per_layer_config = _config_field(text_config, "per_layer_config")
    if isinstance(per_layer_config, (list, tuple)) and per_layer_config:
        return True
    per_layer_attrs = _config_field(text_config, "per_layer_attributes")
    return bool(
        per_layer_attrs
        and per_layer_config is not None
        and hasattr(per_layer_config, "__len__")
        and len(per_layer_config) > 0
    )


def estimate_request_kv_cache_bytes_per_gpu(
    pretrained_config: Any,
    seq_len: int,
    *,
    tp_size: int = 1,
    pp_size: int = 1,
    kv_cache_dtype: Optional[str] = None,
    max_in_flight_tokens: int = DEFAULT_CHUNKED_PREFILL_TOKENS,
) -> Optional[int]:
    """Estimate single-request KV cache bytes per GPU at ``seq_len``.

    Returns:
        - ``0`` for pure SSM / attention-free models;
        - positive byte count when attention geometry is known;
        - ``None`` when the config lacks required attention dimensions.
    """
    if pretrained_config is None or seq_len <= 0:
        return None

    text_config = get_hf_text_config(pretrained_config)
    if text_config is None:
        return None

    model_type = str(_config_field(text_config, "model_type") or "").lower()
    if model_type in _ATTENTION_FREE_MODEL_TYPES:
        return 0

    dtype_bytes = _resolve_kv_dtype_bytes(
        text_config, kv_cache_dtype, fallback_config=pretrained_config
    )

    if _has_per_layer_config(text_config):
        return _estimate_per_layer_config_kv_bytes(
            text_config,
            _config_field(text_config, "per_layer_config"),
            seq_len,
            tp_size,
            pp_size,
            dtype_bytes,
            max_in_flight_tokens,
        )

    num_layers = _positive_int(_config_field(text_config, "num_hidden_layers"))
    if not num_layers:
        return None

    active_layers, total_effective_tokens = _effective_layer_tokens(
        text_config, num_layers, seq_len, max_in_flight_tokens
    )
    if active_layers == 0 or total_effective_tokens == 0:
        return 0

    bytes_per_layer_token = _layer_bytes_per_token(text_config, tp_size, dtype_bytes)
    if bytes_per_layer_token is None:
        return None
    total_bytes = bytes_per_layer_token * total_effective_tokens
    return int(math.ceil(total_bytes / max(1, pp_size)))


def recommend_context_length(
    pretrained_config: Any,
    *,
    available_kv_bytes_per_gpu: Optional[int],
    tp_size: int = 1,
    pp_size: int = 1,
    kv_cache_dtype: Optional[str] = None,
    cap: int = DEFAULT_MAX_CONTEXT_LENGTH,
    fallback: int = FALLBACK_CONTEXT_LENGTH,
    concurrency_margin: float = DEFAULT_CONCURRENCY_MARGIN,
) -> Optional[int]:
    """Select the recommended default context length for a model deployment.

    Returns ``None`` when the model's native maximum context length is unavailable
    or already within the conservative fallback threshold (<= 8192), so no
    override parameter needs to be injected.
    """
    if pretrained_config is None:
        return None

    text_config = get_hf_text_config(pretrained_config)
    native_max = get_max_model_len(
        text_config, default=None, fallback_config=pretrained_config
    )
    if native_max is None or native_max <= fallback:
        return None

    if available_kv_bytes_per_gpu is None:
        return min(native_max, fallback)

    upper_bound = min(cap, native_max)
    candidates: List[int] = []
    if upper_bound not in CONTEXT_LENGTH_TIERS:
        candidates.append(upper_bound)
    candidates.extend(tier for tier in CONTEXT_LENGTH_TIERS if tier <= upper_bound)

    for tier in candidates:
        req_kv = estimate_request_kv_cache_bytes_per_gpu(
            pretrained_config,
            tier,
            tp_size=tp_size,
            pp_size=pp_size,
            kv_cache_dtype=kv_cache_dtype,
        )
        if req_kv is None:
            return min(native_max, fallback)
        if req_kv == 0 or req_kv * concurrency_margin <= available_kv_bytes_per_gpu:
            return tier

    return min(native_max, fallback)
