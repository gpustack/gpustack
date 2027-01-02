"""Resource- and model-aware default context length estimation.

Estimates per-GPU KV cache usage from a model's Hugging Face config using the
same per-rank geometry as vLLM V1 and SGLang (TP KV-head replication, MLA
latent replication, PP layer sharding, hybrid recurrent layers, and sliding or
chunked local attention windows), then selects the largest standard context
tier up to 128K that fits the estimated KV budget with concurrency headroom.

Set ``tokenized=True`` when passing rendered argv as ``backend_parameters``.
Stored backend parameters can contain several flags per item and need splitting.
An explicit ``executor_parameters`` list always comes from the stored model.
"""

import logging
import math
import re
import shlex
from dataclasses import dataclass
from typing import Any, List, Mapping, Optional, Sequence, Tuple

from transformers.integrations.heterogeneity.configuration_utils import (
    AmbiguousGlobalPerLayerAttributeError,
)

from gpustack.schemas.models import (
    BackendEnum,
    CategoryEnum,
    ModelSpecBase,
    is_image_or_video_model,
    is_omni_model,
)
from gpustack.utils.command import (
    find_bool_parameter,
    find_last_int_parameter,
    find_last_parameter,
    find_parameter,
    flatten_to_argv,
)
from gpustack.utils.model_config import get_hf_text_config, get_max_model_len
from gpustack.utils.template import deployment_variables, render
from gpustack.utils.vllm_kv_cache import combine_vllm_argv
from gpustack.utils.vllm_topology import (
    MultinodeUserParallelism,
    managed_lb_parallelism,
    parse_user_parallelism,
    validate_multinode_topology,
    vllm_executor_backend,
    vllm_lb_mode,
)

logger = logging.getLogger(__name__)

DEFAULT_MAX_CONTEXT_LENGTH = 131072
DEFAULT_SPEECH_TO_TEXT_MAX_CONTEXT_LENGTH = 8192
FALLBACK_CONTEXT_LENGTH = 8192
CONTEXT_LENGTH_TIERS: Tuple[int, ...] = (131072, 65536, 32768, 16384, 8192)
SUB_FALLBACK_CONTEXT_LENGTH_TIERS: Tuple[int, ...] = (4096, 2048, 1024)
MIN_CONTEXT_LENGTH = SUB_FALLBACK_CONTEXT_LENGTH_TIERS[-1]
DEFAULT_CONCURRENCY_MARGIN = 2.0
DEFAULT_CHUNKED_PREFILL_TOKENS = 8192

# Per-GPU fixed overhead for PyTorch context, NCCL buffers, and CUDA graphs.
PER_GPU_OVERHEAD_BYTES = 2 * 1024**3
WEIGHT_ACTIVATION_OVERHEAD_FACTOR = 1.05

# Inverse of gpustack.policies.utils.estimate_model_vram:
# LLM: VRAM = WEIGHT_SIZE * 1.2 + 2 GiB
# Non-LLM (e.g. speech_to_text): VRAM = WEIGHT_SIZE * 1.2 + 512 MiB
_LLM_VRAM_CLAIM_OVERHEAD_BYTES = 2 * 1024**3
_NON_LLM_VRAM_CLAIM_OVERHEAD_BYTES = 512 * 1024**2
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


def split_command_arguments(command: Optional[str]) -> List[str]:
    """Split a launch command string into CLI tokens."""
    if not command or not command.strip():
        return []
    try:
        return shlex.split(command)
    except ValueError:
        return command.split()


def vllm_placement_arguments(
    model: ModelSpecBase, *, role: Optional[str] = None
) -> List[str]:
    """Read launch flags from an effective vLLM model or role."""
    # SQLAlchemy can hydrate a Model without initializing Pydantic private state.
    private = getattr(model, "__pydantic_private__", None) or {}
    entrypoint = private.get("_vllm_entrypoint_args")
    if entrypoint is None and role is not None:
        entrypoint = (getattr(model, "_frozen_pd_entrypoints", None) or {}).get(role)
    command_env = private.get("_vllm_command_env")
    return vllm_launch_arguments(
        model.backend_parameters,
        entrypoint,
        getattr(model, "run_command", None),
        getattr(model, "env", None) if command_env is None else command_env,
    )


def vllm_launch_arguments(
    backend_parameters: Optional[Sequence[str]],
    entrypoint: Optional[Sequence[str]],
    command: Optional[str],
    command_env: Optional[Mapping[str, Any]],
    *,
    tokenized: bool = False,
) -> List[str]:
    """Resolve argv in launch order while leaving deployment variables unbound."""
    # Entrypoint tokens are literal. Only the run command is a template.
    variables = dict(command_env or {})
    # The worker owns these values. Neither a placeholder nor an env entry
    # named gpu_count tells us how many cards will be assigned.
    for name in deployment_variables():
        variables[name] = "{{" + name + "}}"
    rendered = render(command, variables, context="run command")
    prefix = [*(entrypoint or []), *split_command_arguments(rendered)]
    if tokenized:
        return combine_vllm_argv(None, [*prefix, *(backend_parameters or [])])
    return combine_vllm_argv(backend_parameters, prefix)


def vllm_placement_parallelism(model: ModelSpecBase) -> MultinodeUserParallelism:
    """Use the same dimensions to size a replica and validate its allocation."""
    return parse_user_parallelism(
        vllm_placement_arguments(model), last_wins=True, tokenized=True
    )


def has_explicit_context_length(
    backend_parameters: Optional[Sequence[str]],
    backend_family: Optional[str],
    *,
    tokenized: bool = False,
) -> bool:
    """Return True when CLI parameters already declare a context length."""
    aliases = get_context_length_param_aliases(backend_family)
    if not aliases or not backend_parameters:
        return False
    value = find_parameter(list(backend_parameters), aliases, tokenized=tokenized)
    return value is not None


def resolve_kv_cache_dtype_from_parameters(
    backend_parameters: Optional[Sequence[str]],
    *,
    tokenized: bool = False,
) -> Optional[str]:
    """Read an explicit KV cache dtype parameter if supplied."""
    if not backend_parameters:
        return None
    return find_last_parameter(
        list(backend_parameters),
        ["kv-cache-dtype", "kv_cache_dtype"],
        tokenized=tokenized,
    )


def default_context_length_cap(model: Any) -> int:
    """Return the automatic context-length ceiling for a model's modality.

    Speech-to-text models on vLLM (e.g. Qwen3-ASR, Granite-Speech) often inherit
    64K–128K positional limits from their LLM backbones while audio encoder
    profiling and short-to-medium transcription workloads need far less context.
    """
    categories = getattr(model, "categories", None) or []
    if CategoryEnum.SPEECH_TO_TEXT in categories and CategoryEnum.LLM not in categories:
        return DEFAULT_SPEECH_TO_TEXT_MAX_CONTEXT_LENGTH
    return DEFAULT_MAX_CONTEXT_LENGTH


def is_context_length_applicable(
    model: Any,
    backend_family: Optional[str],
    *,
    launch_args: Optional[Sequence[str]] = None,
) -> bool:
    """Check whether defaulting applies, using rendered argv when supplied."""
    if backend_family not in CONTEXT_LENGTH_PARAM_BY_FAMILY:
        return False
    categories = getattr(model, "categories", None) or []
    if categories:
        if (
            CategoryEnum.TEXT_TO_SPEECH in categories
            or is_image_or_video_model(model)
            or is_omni_model(model, backend_family=backend_family)
        ):
            return False
        is_vllm_stt = (
            backend_family == BackendEnum.VLLM
            and CategoryEnum.SPEECH_TO_TEXT in categories
        )
        if CategoryEnum.LLM not in categories and not is_vllm_stt:
            return False
    if backend_family == BackendEnum.VLLM:
        args = (
            list(launch_args)
            if launch_args is not None
            else split_command_arguments(getattr(model, "run_command", None))
            + flatten_to_argv(getattr(model, "backend_parameters", None))
        )
        if find_bool_parameter(args, ["omni"], last_wins=True, tokenized=True):
            return False
        # vLLM CLI flags override values inside --config <file.yaml>, and
        # evaluation cannot read worker-local YAML files.
        if find_parameter(args, ["config"], tokenized=True) is not None:
            return False
    return True


def estimate_weight_bytes_from_vram_claim(
    vram_claim: Optional[int],
    *,
    overhead_bytes: int = _LLM_VRAM_CLAIM_OVERHEAD_BYTES,
) -> Optional[int]:
    """Recover approximate model weight size from a selector VRAM claim.

    Returns ``None`` when ``vram_claim`` does not exceed ``overhead_bytes``
    (e.g., when weight-size estimation failed and fell back to overhead-only).
    """
    if vram_claim is None or vram_claim <= overhead_bytes:
        return None
    return int((vram_claim - overhead_bytes) / _LLM_VRAM_CLAIM_FACTOR)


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


@dataclass(frozen=True)
class CandidateParallelism:
    """Physical model shards and independent copies for an engine candidate."""

    tp: int
    pp: int
    dp: int = 1
    pcp: int = 1
    attention_dp: int = 1

    @property
    def weight_shards(self) -> int:
        return self.tp * self.pp


def distributed_ray_or_sglang_parallelism(
    per_node_gpus: Sequence[int],
) -> Tuple[int, int]:
    """Choose the worker launch defaults from the per-node allocation."""
    if len(set(per_node_gpus)) == 1:
        return max(1, per_node_gpus[0]), len(per_node_gpus)
    return 1, max(1, sum(per_node_gpus))


def _resolve_vllm_parallelism(
    params: List[str],
    total_gpus: int,
    per_node_gpus: Optional[Sequence[int]],
    backend: Optional[str],
    backend_version: Optional[str],
    image_name: Optional[str],
    executor_params: Optional[Sequence[str]] = None,
    *,
    strict: bool = False,
    user: Optional[MultinodeUserParallelism] = None,
) -> CandidateParallelism:
    parsed = user or parse_user_parallelism(params, last_wins=True, tokenized=True)
    pcp = max(1, parsed.pcp or 1)
    if vllm_lb_mode(params, tokenized=True) != "internal":
        try:
            counts = list(per_node_gpus) if per_node_gpus else total_gpus
            topology = managed_lb_parallelism(params, counts, tokenized=True)
            return CandidateParallelism(topology.tp, topology.pp, topology.dp, pcp)
        except ValueError:
            if strict:
                raise
    if per_node_gpus and len(per_node_gpus) > 1:
        executor = vllm_executor_backend(
            list(executor_params) if executor_params is not None else params,
            backend,
            backend_version,
            image_name,
            tokenized=executor_params is None,
        )
        if executor == "mp":
            try:
                topology = validate_multinode_topology(list(per_node_gpus), parsed)
                return CandidateParallelism(topology.tp, topology.pp, topology.dp, pcp)
            except ValueError:
                if strict:
                    raise
        elif (
            parsed.tp is None
            and parsed.pp is None
            and parsed.dp is None
            and parsed.pcp is None
        ):
            tp, pp = distributed_ray_or_sglang_parallelism(per_node_gpus)
            return CandidateParallelism(tp, pp)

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
    return CandidateParallelism(tp, pp, dp, pcp)


def _resolve_sglang_parallelism(
    params: List[str],
    total_gpus: int,
    per_node_gpus: Optional[Sequence[int]],
) -> CandidateParallelism:
    dp_raw = find_last_int_parameter(
        params, ["data-parallel-size", "dp-size", "dp"], tokenized=True
    )
    attn_dp_raw = find_last_int_parameter(
        params, ["attn-dp-size", "attention-data-parallel-size"], tokenized=True
    )
    enable_dp_attention = find_bool_parameter(
        params, ["enable-dp-attention"], last_wins=True, tokenized=True
    )
    pp_raw = find_last_int_parameter(
        params, ["pp-size", "pipeline-parallel-size"], tokenized=True
    )
    tp_raw = find_last_int_parameter(
        params, ["tp-size", "tensor-parallel-size", "tp"], tokenized=True
    )

    dp_flag = max(1, dp_raw or 1)
    attn_dp_flag = max(1, attn_dp_raw or 1)
    pp = max(1, pp_raw or 1)

    if enable_dp_attention and attn_dp_flag == 1:
        # Legacy DPA syntax: --dp-size specifies attention DP inside the TP group
        # without replicating weights across separate GPU groups.
        attn_dp = dp_flag
        dp_flag = 1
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
        tp, pp = distributed_ray_or_sglang_parallelism(per_node_gpus)
    elif tp_raw is not None:
        tp = max(1, tp_raw)
    elif dp_raw is not None or pp_raw is not None:
        # Explicit --dp/--pp suppresses worker auto-TP injection in sglang.py.
        tp = 1
    else:
        tp = total_gpus
    return CandidateParallelism(tp, pp, dp_flag, attention_dp=attn_dp)


def placement_parallelism(
    model, family: str, counts: List[int]
) -> CandidateParallelism:
    """Resolve the full launch shape before context sizing clamps it to capacity."""
    params = flatten_to_argv(model.backend_parameters)
    if family == BackendEnum.SGLANG:
        return _resolve_sglang_parallelism(params, sum(counts), counts)
    user = None
    if family == BackendEnum.VLLM and getattr(model, "disaggregation", None):
        params = vllm_placement_arguments(model)
        user = parse_user_parallelism(params, last_wins=True, tokenized=True)
    elif family == BackendEnum.VLLM:
        user = vllm_placement_parallelism(model)
    return _resolve_vllm_parallelism(
        params,
        sum(counts),
        counts,
        model.backend,
        model.backend_version,
        model.image_name,
        strict=True,
        user=user,
    )


def resolve_candidate_parallelism(
    backend_parameters: Optional[Sequence[str]],
    backend_family: Optional[str],
    num_gpus: int,
    *,
    per_node_gpus: Optional[Sequence[int]] = None,
    backend: Optional[str] = None,
    backend_version: Optional[str] = None,
    image_name: Optional[str] = None,
    executor_parameters: Optional[Sequence[str]] = None,
    tokenized: bool = False,
) -> Tuple[int, int, int]:
    """Resolve ``(attn_tp_size, pp_size, weight_mp_size)`` for ``num_gpus`` cards.

    ``weight_mp_size`` is the number of GPUs sharding one full copy of model
    weights (``tp * pp`` before dividing by attention-DP). ``attn_tp_size`` is
    the tensor-parallel degree sharding attention KV heads.
    """
    params = list(backend_parameters or [])
    if not tokenized:
        params = flatten_to_argv(params)
    total_gpus = max(1, num_gpus)
    if backend_family == BackendEnum.VLLM:
        layout = _resolve_vllm_parallelism(
            params,
            total_gpus,
            per_node_gpus,
            backend,
            backend_version,
            image_name,
            executor_params=executor_parameters,
        )
    elif backend_family == BackendEnum.SGLANG:
        layout = _resolve_sglang_parallelism(params, total_gpus, per_node_gpus)
    else:
        return total_gpus, 1, total_gpus

    # Bound explicit parallelism (e.g., flags from run_command that selectors do
    # not parse) by the GPUs actually allocated to the candidate so weights and
    # KV cache are never divided across more GPUs than exist.
    weight_mp = max(1, min(layout.weight_shards, total_gpus))
    attn_tp = max(1, min(layout.tp // layout.attention_dp, total_gpus))
    pp = max(1, min(layout.pp, max(1, total_gpus // attn_tp)))
    return attn_tp, pp, weight_mp


def _explicit_memory_utilization(
    backend_parameters: Optional[Sequence[str]],
    backend_family: Optional[str],
) -> Optional[float]:
    """Read an explicit GPU memory utilization fraction if declared in CLI args."""
    if not backend_parameters:
        return None
    if backend_family == BackendEnum.VLLM:
        aliases = ["gpu-memory-utilization", "gpu_memory_utilization"]
    elif backend_family == BackendEnum.SGLANG:
        aliases = ["mem-fraction-static", "mem_fraction_static"]
    else:
        return None
    raw = find_last_parameter(list(backend_parameters), aliases, tokenized=True)
    if raw is None:
        return None
    try:
        value = float(raw)
        if 0.0 < value <= 1.0:
            return value
    except (TypeError, ValueError):
        pass
    return None


def _resolve_memory_utilization(
    backend_parameters: Optional[Sequence[str]],
    backend_family: Optional[str],
) -> float:
    """Resolve the engine's GPU memory utilization fraction for raw slice VRAM."""
    explicit = _explicit_memory_utilization(backend_parameters, backend_family)
    return explicit if explicit is not None else 0.9


def _worker_assigned_gpu_totals(
    worker: Any,
    gpu_indexes: Sequence[int],
    gpu_type: Optional[str] = None,
) -> List[int]:
    gpus = getattr(getattr(worker, "status", None), "gpu_devices", None) or []
    if not gpus or not gpu_indexes:
        return []
    assigned = set(gpu_indexes)
    return [
        int(gpu.memory.total)
        for gpu in gpus
        if getattr(gpu, "index", None) in assigned
        and (gpu_type is None or getattr(gpu, "type", None) == gpu_type)
        and getattr(getattr(gpu, "memory", None), "total", None)
    ]


def _candidate_min_physical_gpu_total(
    candidate: Any,
    workers: Optional[Sequence[Any]] = None,
) -> Optional[int]:
    """Return the smallest physical GPU memory total across primary and subordinates."""
    gpu_indexes = getattr(candidate, "gpu_indexes", None) or []
    candidate_gpu_type = getattr(candidate, "gpu_type", None)
    totals = _worker_assigned_gpu_totals(
        getattr(candidate, "worker", None),
        gpu_indexes,
        gpu_type=candidate_gpu_type,
    )
    subordinates = getattr(candidate, "subordinate_workers", None) or []
    if subordinates and workers:
        workers_by_id = {getattr(w, "id", None): w for w in workers}
        for sw in subordinates:
            sw_worker = workers_by_id.get(getattr(sw, "worker_id", None))
            if sw_worker is not None:
                totals.extend(
                    _worker_assigned_gpu_totals(
                        sw_worker,
                        getattr(sw, "gpu_indexes", None) or [],
                        gpu_type=getattr(sw, "gpu_type", None) or candidate_gpu_type,
                    )
                )
    return min(totals) if totals else None


# Matches vLLM's human_readable_int: lowercase k/m/g/t are decimal (1000^n)
# and uppercase K/M/G/T are binary (1024^n).
_VLLM_BYTE_SIZE_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([kmgtKMGT])?\s*$")
_VLLM_BYTE_SIZE_MULTIPLIERS = {
    "": 1,
    "k": 1000,
    "m": 1000**2,
    "g": 1000**3,
    "t": 1000**4,
    "K": 1024,
    "M": 1024**2,
    "G": 1024**3,
    "T": 1024**4,
}


def _parse_vllm_byte_size(raw: Optional[str]) -> Optional[int]:
    if not raw:
        return None
    match = _VLLM_BYTE_SIZE_RE.match(str(raw))
    if not match:
        return None
    value = float(match.group(1))
    unit = match.group(2) or ""
    multiplier = _VLLM_BYTE_SIZE_MULTIPLIERS.get(unit)
    if multiplier is None or value <= 0:
        return None
    return int(value * multiplier)


def _explicit_kv_cache_memory_bytes(
    backend_parameters: Optional[Sequence[str]],
    backend_family: Optional[str],
) -> Optional[int]:
    """Read vLLM's explicit ``--kv-cache-memory-bytes`` pool budget when set."""
    if backend_family != BackendEnum.VLLM or not backend_parameters:
        return None
    raw = find_last_parameter(
        list(backend_parameters),
        ["kv-cache-memory-bytes", "kv_cache_memory_bytes"],
        tokenized=True,
    )
    return _parse_vllm_byte_size(raw)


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
    workers: Optional[Sequence[Any]] = None,
    executor_parameters: Optional[Sequence[str]] = None,
    is_llm: bool = True,
    tokenized: bool = False,
) -> Tuple[Optional[int], int, int]:
    """Estimate per-GPU KV cache memory budget and return ``(kv_bytes, tp, pp)``.

    Uses the tightest GPU assigned to the candidate because KV cache pools must
    accommodate every rank equally.
    """
    per_gpu_reserved = candidate_per_gpu_reserved_vram(candidate)
    if not per_gpu_reserved:
        return None, 1, 1

    if not tokenized:
        backend_parameters = flatten_to_argv(list(backend_parameters or []))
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
        executor_parameters=executor_parameters,
        tokenized=True,
    )

    model_parallel_size = max(1, weight_mp_size)
    limiting_gpu_vram = min(per_gpu_reserved)
    usable_vram = getattr(candidate, "usable_vram_per_gpu", None)
    if usable_vram is not None:
        limiting_gpu_vram = min(limiting_gpu_vram, usable_vram)
    if getattr(candidate, "gpu_indexes", None) is None:
        # vGPU / GPU Instance Type claims record raw slice or card VRAM rather
        # than utilization-adjusted VRAM, so apply the engine's fraction here.
        limiting_gpu_vram = int(
            limiting_gpu_vram
            * _resolve_memory_utilization(backend_parameters, backend_family)
        )
    else:
        # A resolved launch template can impose a tighter utilization limit
        # than the deployment flags available during placement.
        explicit_util = _explicit_memory_utilization(backend_parameters, backend_family)
        if explicit_util is not None:
            min_physical_total = _candidate_min_physical_gpu_total(
                candidate, workers=workers
            )
            if min_physical_total is not None:
                limiting_gpu_vram = min(
                    limiting_gpu_vram, int(min_physical_total * explicit_util)
                )

    explicit_kv_bytes = _explicit_kv_cache_memory_bytes(
        backend_parameters, backend_family
    )

    env_vram_claim = _parse_env_vram_claim(env)
    if weight_bytes is None and env_vram_claim is not None:
        # GPUSTACK_MODEL_VRAM_CLAIM already represents total non-KV model VRAM
        # (overriding weight * 1.2 + 2 GiB), so deduct it directly per rank.
        non_kv_per_gpu = int(env_vram_claim / model_parallel_size)
        avail_kv = limiting_gpu_vram - non_kv_per_gpu
        if explicit_kv_bytes is not None:
            avail_kv = min(avail_kv, explicit_kv_bytes)
        return avail_kv, tp_size, pp_size

    if weight_bytes is None:
        overhead_bytes = (
            _LLM_VRAM_CLAIM_OVERHEAD_BYTES
            if is_llm
            else _NON_LLM_VRAM_CLAIM_OVERHEAD_BYTES
        )
        weight_bytes = estimate_weight_bytes_from_vram_claim(
            getattr(candidate, "estimated_vram_claim", None),
            overhead_bytes=overhead_bytes,
        )
    if weight_bytes is None:
        if explicit_kv_bytes is not None:
            return min(explicit_kv_bytes, limiting_gpu_vram), tp_size, pp_size
        return None, tp_size, pp_size

    weight_per_gpu = weight_bytes / model_parallel_size
    non_kv_per_gpu = int(
        weight_per_gpu * WEIGHT_ACTIVATION_OVERHEAD_FACTOR + PER_GPU_OVERHEAD_BYTES
    )
    avail_kv = limiting_gpu_vram - non_kv_per_gpu
    if explicit_kv_bytes is not None:
        avail_kv = min(avail_kv, explicit_kv_bytes)
    return avail_kv, tp_size, pp_size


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


def _is_env_truthy(env: Optional[Mapping[str, Any]], key: str) -> bool:
    """Return True when an environment variable is set to a truthy value."""
    if not env:
        return False
    raw = env.get(key)
    if raw is None:
        return False
    if isinstance(raw, bool):
        return raw
    return str(raw).strip().lower() in ("1", "true", "yes", "on")


_VLLM_DISABLE_HYBRID_FLAGS = (
    "disable-hybrid-kv-cache-manager",
    "disable_hybrid_kv_cache_manager",
)
_VLLM_ENABLE_HYBRID_FLAGS = (
    "no-disable-hybrid-kv-cache-manager",
    "no_disable_hybrid_kv_cache_manager",
)


def _vllm_explicit_disable_hybrid_kv_cache_manager(
    flat: Sequence[str],
) -> Optional[bool]:
    """Return True/False when vLLM's hybrid KV manager flag is explicitly set, else None."""
    result: Optional[bool] = None
    i = 0
    while i < len(flat):
        token = flat[i]
        if not token.startswith("--"):
            i += 1
            continue
        body = token[2:]
        if "=" in body:
            name, value = body.split("=", 1)
            val_lower = value.strip().lower()
            if name in _VLLM_DISABLE_HYBRID_FLAGS:
                result = val_lower not in ("0", "false", "no", "off")
            elif name in _VLLM_ENABLE_HYBRID_FLAGS:
                result = val_lower in ("0", "false", "no", "off")
            i += 1
            continue
        if body in _VLLM_DISABLE_HYBRID_FLAGS:
            if i + 1 < len(flat) and not flat[i + 1].startswith("-"):
                val_lower = flat[i + 1].strip().lower()
                if val_lower in ("1", "true", "yes", "on", "0", "false", "no", "off"):
                    result = val_lower in ("1", "true", "yes", "on")
                    i += 2
                    continue
            result = True
        elif body in _VLLM_ENABLE_HYBRID_FLAGS:
            result = False
        i += 1
    return result


def _resolve_kv_cache_mode(
    backend_family: Optional[str],
    env: Optional[Mapping[str, Any]],
    backend_parameters: Optional[Sequence[str]],
    *,
    tokenized: bool,
) -> Tuple[bool, bool, bool, bool]:
    """Return ``(use_mla, allow_pure_sliding, allow_hybrid_sliding, allow_chunked)``.

    - vLLM disables compressed MLA when ``VLLM_MLA_DISABLE`` is truthy, disables
      hybrid sliding KV pooling when ``--disable-hybrid-kv-cache-manager`` is
      enabled, and disables hybrid KV caching by default for chunked local
      attention unless ``--no-disable-hybrid-kv-cache-manager`` (or
      ``--disable-hybrid-kv-cache-manager=false``) is explicitly passed.
    - SGLang restricts hybrid SWA memory pooling to an internal per-version
      architecture allowlist (excluding e.g. Gemma 2/3) and allocates full-token
      KV caches for pure sliding-window and chunked local attention models, so
      all SWA and chunked layers are sized as full attention on SGLang.
    """
    use_mla = not (
        backend_family != BackendEnum.SGLANG and _is_env_truthy(env, "VLLM_MLA_DISABLE")
    )
    if backend_family == BackendEnum.SGLANG:
        return use_mla, False, False, False

    if backend_family == BackendEnum.VLLM:
        params = backend_parameters or []
        if not tokenized:
            params = flatten_to_argv(list(params))
        explicit_disable = _vllm_explicit_disable_hybrid_kv_cache_manager(params)
        allow_hybrid_sliding = explicit_disable is not True
        allow_chunked = explicit_disable is False
        return use_mla, True, allow_hybrid_sliding, allow_chunked

    return use_mla, True, True, False


def _layer_effective_tokens(
    kind: str,
    seq_len: int,
    sliding_window: Optional[int],
    chunk_size: Optional[int],
    max_in_flight_tokens: int,
    *,
    allow_sliding: bool = True,
    allow_chunked: bool = True,
) -> int:
    """Return effective KV-cached tokens for one layer of type ``kind``.

    Known recurrent / non-attention layers hold fixed-size state (0 paged KV
    tokens). Unrecognized layer kinds are conservatively counted as full
    attention (``seq_len``) rather than skipped as 0-byte layers.
    """
    if kind in _ZERO_KV_LAYER_TYPES:
        return 0
    if kind in _SLIDING_LAYER_TYPES:
        if sliding_window and allow_sliding:
            return min(sliding_window - 1 + max_in_flight_tokens, seq_len)
        return seq_len
    if kind in _CHUNKED_LAYER_TYPES:
        if chunk_size and allow_chunked:
            return min(chunk_size + max_in_flight_tokens, seq_len)
        return seq_len
    return seq_len


def _sliding_window_layer_tokens(
    text_config: Any,
    num_layers: int,
    seq_len: int,
    sliding_window: int,
    max_in_flight_tokens: int,
    *,
    allow_pure_sliding: bool = True,
    allow_hybrid_sliding: bool = True,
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
        if not allow_hybrid_sliding:
            return None
        # In HF Qwen2Config, layers 0..max_window_layers-1 use full attention
        # and layers >= max_window_layers use sliding_attention.
        full_layers = max_window_layers
        sw_layers = num_layers - full_layers
        return num_layers, full_layers * seq_len + sw_layers * sliding_tokens
    if max_window_layers is None:
        if not allow_pure_sliding:
            return None
        return num_layers, num_layers * sliding_tokens
    return None


def _has_full_attention_kind(kinds: Sequence[str]) -> bool:
    return any(
        kind not in _ZERO_KV_LAYER_TYPES
        and kind not in _SLIDING_LAYER_TYPES
        and kind not in _CHUNKED_LAYER_TYPES
        for kind in kinds
    )


def _effective_layer_tokens(
    text_config: Any,
    num_layers: int,
    seq_len: int,
    max_in_flight_tokens: int,
    *,
    allow_pure_sliding: bool = True,
    allow_hybrid_sliding: bool = True,
    allow_chunked: bool = False,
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
        kinds = [str(raw_kind).lower() for raw_kind in layer_types]
        allow_sliding = (
            allow_hybrid_sliding
            if _has_full_attention_kind(kinds)
            else allow_pure_sliding
        )
        total_tokens = 0
        active_layers = 0
        for kind in kinds:
            tokens = _layer_effective_tokens(
                kind,
                seq_len,
                sliding_window,
                chunk_size,
                max_in_flight_tokens,
                allow_sliding=allow_sliding,
                allow_chunked=allow_chunked,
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
        sw_layers = sum(hybrid_layer_pattern)
        full_layers = len(hybrid_layer_pattern) - sw_layers
        allow_sliding = allow_hybrid_sliding if full_layers > 0 else allow_pure_sliding
        sliding_tokens = (
            min(sliding_window - 1 + max_in_flight_tokens, seq_len)
            if sliding_window and allow_sliding
            else seq_len
        )
        return len(hybrid_layer_pattern), (
            full_layers * seq_len + sw_layers * sliding_tokens
        )

    pattern = _config_field(text_config, "hybrid_override_pattern")
    if isinstance(pattern, str) and pattern:
        attention_layers = pattern.count("*")
        return attention_layers, attention_layers * seq_len

    if sliding_window:
        sliding_result = _sliding_window_layer_tokens(
            text_config,
            num_layers,
            seq_len,
            sliding_window,
            max_in_flight_tokens,
            allow_pure_sliding=allow_pure_sliding,
            allow_hybrid_sliding=allow_hybrid_sliding,
        )
        if sliding_result is not None:
            return sliding_result

    return num_layers, num_layers * seq_len


def _layer_bytes_per_token(
    layer: Any,
    tp_size: int,
    dtype_bytes: float,
    *,
    use_mla: bool = True,
) -> Optional[float]:
    """Return KV cache bytes per token per GPU for a single layer config."""
    # MLA stores a single compressed latent vector (kv_lora_rank + qk_rope_head_dim)
    # replicated on every TP rank (head_size_v == 0, num_kv_heads_per_rank == 1).
    kv_lora_rank = _positive_int(_config_field(layer, "kv_lora_rank"))
    qk_rope_head_dim = _positive_int(_config_field(layer, "qk_rope_head_dim")) or 0
    if kv_lora_rank and use_mla:
        return (kv_lora_rank + qk_rope_head_dim) * dtype_bytes

    num_attn = _positive_int(_config_field(layer, "num_attention_heads"))
    num_kv = _positive_int(_config_field(layer, "num_key_value_heads")) or num_attn
    if kv_lora_rank and not use_mla:
        # When MLA is disabled (e.g. VLLM_MLA_DISABLE=1), vLLM falls back to
        # uncompressed MHA with K/V head size padded to max(qk_head_dim, v_head_dim).
        qk_nope_head_dim = _positive_int(_config_field(layer, "qk_nope_head_dim"))
        if num_kv and qk_nope_head_dim:
            k_head_dim = qk_nope_head_dim + qk_rope_head_dim
            v_head_dim = _positive_int(_config_field(layer, "v_head_dim")) or k_head_dim
            padded_head_dim = max(k_head_dim, v_head_dim)
            kv_heads_per_rank = max(1, math.ceil(num_kv / max(1, tp_size)))
            return kv_heads_per_rank * 2 * padded_head_dim * dtype_bytes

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


def _per_layer_sliding_window(
    layer: Any,
    global_use_sw: Any,
    model_type: str,
) -> Optional[int]:
    """Return an untyped layer's sliding window when sliding attention is active."""
    layer_use_sw = _config_field(layer, "use_sliding_window")
    if layer_use_sw is None:
        layer_use_sw = global_use_sw
    layer_sw = _positive_int(_config_field(layer, "sliding_window"))
    if not layer_sw:
        return None
    if layer_use_sw is True or (
        layer_use_sw is not False and model_type in _ALL_SLIDING_MODEL_TYPES
    ):
        return layer_sw
    return None


def _estimate_per_layer_config_kv_bytes(
    text_config: Any,
    per_layer_config: Sequence[Any],
    seq_len: int,
    tp_size: int,
    pp_size: int,
    dtype_bytes: float,
    max_in_flight_tokens: int,
    *,
    use_mla: bool = True,
    allow_pure_sliding: bool = True,
    allow_hybrid_sliding: bool = True,
    allow_chunked: bool = False,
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

    layer_specs: List[Tuple[Optional[str], Optional[int], Any]] = []
    has_full_attention = False
    for idx, layer in enumerate(per_layer_config):
        raw_kind = (
            layer_types[idx]
            if layer_types is not None and idx < len(layer_types)
            else _config_field(layer, "layer_type")
        )
        kind = str(raw_kind).lower() if raw_kind is not None else None
        if kind is not None:
            if _has_full_attention_kind([kind]):
                has_full_attention = True
            layer_specs.append((kind, None, layer))
        else:
            untyped_sw = _per_layer_sliding_window(layer, global_use_sw, model_type)
            if untyped_sw is None:
                has_full_attention = True
            layer_specs.append((None, untyped_sw, layer))

    allow_sliding = allow_hybrid_sliding if has_full_attention else allow_pure_sliding

    total_bytes = 0.0
    for kind, untyped_sw, layer in layer_specs:
        if kind is not None:
            layer_sw = (
                _positive_int(_config_field(layer, "sliding_window")) or global_sw
            )
            layer_chunk = (
                _positive_int(_config_field(layer, "attention_chunk_size"))
                or global_chunk
            )
            layer_tokens = _layer_effective_tokens(
                kind,
                seq_len,
                layer_sw,
                layer_chunk,
                max_in_flight_tokens,
                allow_sliding=allow_sliding,
                allow_chunked=allow_chunked,
            )
            if layer_tokens == 0:
                continue
        else:
            layer_tokens = (
                min(untyped_sw - 1 + max_in_flight_tokens, seq_len)
                if untyped_sw and allow_sliding
                else seq_len
            )

        bytes_per_token = _layer_bytes_per_token(
            layer, tp_size, dtype_bytes, use_mla=use_mla
        )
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
    backend_family: Optional[str] = None,
    env: Optional[Mapping[str, Any]] = None,
    backend_parameters: Optional[Sequence[str]] = None,
    tokenized: bool = False,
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

    use_mla, allow_pure_sliding, allow_hybrid_sliding, allow_chunked = (
        _resolve_kv_cache_mode(
            backend_family, env, backend_parameters, tokenized=tokenized
        )
    )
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
            use_mla=use_mla,
            allow_pure_sliding=allow_pure_sliding,
            allow_hybrid_sliding=allow_hybrid_sliding,
            allow_chunked=allow_chunked,
        )

    num_layers = _positive_int(_config_field(text_config, "num_hidden_layers"))
    if not num_layers:
        return None

    active_layers, total_effective_tokens = _effective_layer_tokens(
        text_config,
        num_layers,
        seq_len,
        max_in_flight_tokens,
        allow_pure_sliding=allow_pure_sliding,
        allow_hybrid_sliding=allow_hybrid_sliding,
        allow_chunked=allow_chunked,
    )
    if active_layers == 0 or total_effective_tokens == 0:
        return 0

    bytes_per_layer_token = _layer_bytes_per_token(
        text_config, tp_size, dtype_bytes, use_mla=use_mla
    )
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
    backend_family: Optional[str] = None,
    env: Optional[Mapping[str, Any]] = None,
    backend_parameters: Optional[Sequence[str]] = None,
    tokenized: bool = False,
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
    if available_kv_bytes_per_gpu <= 0:
        return None

    upper_bound = min(cap, native_max)
    candidates: List[int] = []
    if upper_bound not in CONTEXT_LENGTH_TIERS:
        candidates.append(upper_bound)
    candidates.extend(tier for tier in CONTEXT_LENGTH_TIERS if tier <= upper_bound)

    last_req_kv: Optional[int] = None
    for tier in candidates:
        req_kv = estimate_request_kv_cache_bytes_per_gpu(
            pretrained_config,
            tier,
            tp_size=tp_size,
            pp_size=pp_size,
            kv_cache_dtype=kv_cache_dtype,
            backend_family=backend_family,
            env=env,
            backend_parameters=backend_parameters,
            tokenized=tokenized,
        )
        if req_kv is None:
            return min(native_max, fallback)
        last_req_kv = req_kv
        if req_kv == 0 or req_kv * concurrency_margin <= available_kv_bytes_per_gpu:
            return tier

    # Keep the 8K floor when a single 8K request still fits; otherwise step down
    # to smaller power-of-two tiers so evaluation never recommends a length that
    # cannot fit even one request in the KV cache pool.
    if last_req_kv is not None and last_req_kv <= available_kv_bytes_per_gpu:
        return min(native_max, fallback)

    for tier in SUB_FALLBACK_CONTEXT_LENGTH_TIERS:
        if tier > upper_bound:
            continue
        req_kv = estimate_request_kv_cache_bytes_per_gpu(
            pretrained_config,
            tier,
            tp_size=tp_size,
            pp_size=pp_size,
            kv_cache_dtype=kv_cache_dtype,
            backend_family=backend_family,
            env=env,
            backend_parameters=backend_parameters,
            tokenized=tokenized,
        )
        if req_kv is None:
            return None
        if req_kv == 0 or req_kv <= available_kv_bytes_per_gpu:
            return tier

    return None
