"""Backend-aware accounting for offloaded PLE and Engram lookup tables."""

import asyncio
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import json
import logging
import os
import re
from typing import Any, Dict, Iterator, List, Literal, Optional, Tuple

from packaging.version import InvalidVersion, Version

from gpustack import envs
from gpustack.client.worker_filesystem_client import (
    WorkerFilesystemClient,
    probe_workers_until_first,
)
from gpustack.policies.worker_filters.cluster_filter import ClusterFilter
from gpustack.policies.utils import (
    get_ram_claim_from_model_env,
    get_vram_claim_from_model_env,
    is_encoder_only_model,
)
from gpustack.schemas.models import (
    BackendEnum,
    Model,
    SourceEnum,
    get_backend,
    get_engine_version,
    require_backend_family,
)
from gpustack.schemas.workers import Worker
from gpustack.utils.command import (
    find_last_parameter,
    flatten_to_argv,
)
from gpustack.utils.hub import (
    MAX_SAFETENSORS_PATTERN_LENGTH,
    read_safetensors_tensors,
)
from gpustack.utils.unit import byte_to_gib

logger = logging.getLogger(__name__)
LookupTableKind = Literal["ple", "engram"]
OffloadMode = Literal["cpu", "disk"]
EstimateSource = Literal["safetensors", "config"]

# Matches vLLM's `_ENGRAM_WEIGHT_RE` in vllm/model_executor/model_loader/weight_utils.py,
# covering DeepSeek-V4.1 Engram, HYV4Flash Engram, and Qwen4 PLE tables.
DEFAULT_LOOKUP_TABLE_TENSOR_PATTERN = (
    r"(?:^|\.)(?:"
    r"engram\.embed\.(?:weight|scale)|"
    r"engram(?:_layer)?\.multi_head_embedding\.embedding\.weight(?:_scale_inv)?|"
    r"ple\.ple_embedding\.ngram_embedding(?:\.shard_[0-9]+)?\.weight"
    r")$"
)
_PLE_TENSOR_HINT_RE = re.compile(r"(?:^|\.)ple\.ple_embedding\.ngram_embedding(?:\.|$)")
_FLOAT_TENSOR_BYTES = {"F16": 2, "BF16": 2, "F32": 4}
WEIGHT_HEADER_TIMEOUT = 15


@dataclass(frozen=True)
class LookupTableEstimate:
    """Result of detecting and estimating offloaded lookup tables."""

    vram_bytes: int = 0
    ram_bytes: int = 0
    kind: Optional[LookupTableKind] = None
    detected: bool = False
    offload_mode: Optional[OffloadMode] = None
    source: Optional[EstimateSource] = None
    reason: Optional[str] = None


def get_lookup_table_tensor_pattern() -> str:
    """Return the active tensor-name regex, falling back to the default if invalid."""
    configured = (envs.LOOKUP_TABLE_TENSOR_PATTERN or "").strip()
    if not configured:
        return DEFAULT_LOOKUP_TABLE_TENSOR_PATTERN
    if len(configured) > MAX_SAFETENSORS_PATTERN_LENGTH:
        logger.warning(
            "GPUSTACK_LOOKUP_TABLE_TENSOR_PATTERN exceeds %d characters; "
            "falling back to built-in pattern",
            MAX_SAFETENSORS_PATTERN_LENGTH,
        )
        return DEFAULT_LOOKUP_TABLE_TENSOR_PATTERN
    try:
        re.compile(configured)
    except re.error as exc:
        logger.warning(
            "Invalid GPUSTACK_LOOKUP_TABLE_TENSOR_PATTERN (%s); "
            "falling back to built-in pattern",
            exc,
        )
        return DEFAULT_LOOKUP_TABLE_TENSOR_PATTERN
    return configured


def detect_lookup_table_source_from_config(
    config: Any,
) -> Tuple[Optional[LookupTableKind], Any]:
    """Detect lookup table kind and the config object declaring its layers."""
    if config is None:
        return None, None
    text_config = _get(config, "text_config")
    sources = (text_config, config) if text_config is not None else (config,)
    for source in sources:
        ple_layers = _get(source, "ple_layer_ids")
        if isinstance(ple_layers, (list, tuple)) and len(ple_layers) > 0:
            return "ple", source
        engram_layers = _get(source, "engram_layer_ids")
        if isinstance(engram_layers, (list, tuple)) and len(engram_layers) > 0:
            return "engram", source
    return None, None


def detect_lookup_table_kind_from_config(config: Any) -> Optional[LookupTableKind]:
    """Detect whether model configuration declares non-empty PLE or Engram layers."""
    kind, _ = detect_lookup_table_source_from_config(config)
    return kind


def infer_lookup_table_kind_from_tensors(
    tensors: Dict[str, Any],
) -> Optional[LookupTableKind]:
    """Derive table kind from matched safetensors tensor names."""
    if not tensors:
        return None
    for name in tensors:
        if _PLE_TENSOR_HINT_RE.search(name) is not None:
            return "ple"
    return "engram"


def _has_explicit_lookup_flags(model: Model) -> bool:
    """Whether deployment flags explicitly reference Engram/PLE offload settings."""
    argv = flatten_to_argv(model.backend_parameters)
    return any(
        arg == "--ple-offload-embedding"
        or arg.split("=", 1)[0].replace("_", "-") in ("--engram-config",)
        or arg.split("=", 1)[0].replace("_", "-").startswith("--engram-config.")
        for arg in argv
    )


def _backend_version(model: Model) -> Optional[Version]:
    """Resolve the version whose lookup defaults are used for estimation.

    Auto without a custom image assumes EngramConfig's default CPU offload,
    available from v0.31. This does not constrain the worker's runner choice.
    Explicit invalid versions and custom images without a version return None.
    """
    if (
        not model.backend_version
        and not model.image_name
        and get_backend(model) == BackendEnum.VLLM
    ):
        return Version("0.31.0")
    version = get_engine_version(model)
    try:
        return Version(version) if version else None
    except InvalidVersion:
        return None


def _uses_vllm_lookup_defaults(model: Model) -> bool:
    """Apply CPU offload defaults to vLLM v0.30+ (including rc/dev) and custom backends.

    Custom images and unparseable versions are assumed to enable CPU offload.
    Recognized versions use the default from v0.30 onward, including prerelease
    and dev builds.
    """
    version = _backend_version(model)
    if model.image_name or version is None:
        return True
    return bool(version.release[:2] >= (0, 30))


def get_offloaded_lookup_table_kind(
    model: Model,
    config: Any = None,
    *,
    backend_family: Optional[str] = None,
) -> Optional[LookupTableKind]:
    """Resolve supported backend offload settings from model configuration."""
    family = require_backend_family(get_backend(model), backend_family)
    if family not in (BackendEnum.VLLM, BackendEnum.SGLANG):
        return None
    kind = detect_lookup_table_kind_from_config(config)
    if kind is None:
        return None
    try:
        offload_mode, _ = _resolve_offload_mode(
            model, kind, config, backend_family=family
        )
    except (ValueError, TypeError):
        logger.warning(
            "Cannot interpret lookup table offload settings for %s", model.name
        )
        return None
    return kind if offload_mode is not None else None


def _resolve_offload_mode(
    model: Model,
    kind: LookupTableKind,
    config: Any,
    *,
    backend_family: str,
) -> Tuple[Optional[OffloadMode], Optional[str]]:
    if backend_family == BackendEnum.SGLANG:
        return _resolve_sglang_offload_mode(model, kind, config)
    return _resolve_vllm_offload_mode(model)


def _resolve_sglang_offload_mode(
    model: Model, kind: LookupTableKind, config: Any
) -> Tuple[Optional[OffloadMode], Optional[str]]:
    """Resolve SGLang offload settings for resource estimation.

    PLE follows the CUDA default of offloading when the runtime dtype is BF16,
    with explicit flags taking precedence. Platform-specific defaults are not
    modeled; deployments with different behavior can override resource claims.
    Engram requires explicit CPU placement.
    """
    parameters = model.backend_parameters
    if kind == "ple":
        storage = find_last_parameter(parameters, ["ple-offload-backend"])
        if storage not in (None, "pinned", "file"):
            raise ValueError("Unsupported PLE storage")
        enabled = None
        # BooleanOptionalAction uses the last positive or negative flag.
        for arg in flatten_to_argv(parameters):
            if arg == "--ple-offload-embedding":
                enabled = True
            elif arg == "--no-ple-offload-embedding":
                enabled = False
        if enabled is True:
            return "cpu", None
        if enabled is False:
            return None, "explicit --no-ple-offload-embedding"
        if _sglang_ple_dtype(model, config) == "bfloat16":
            return "cpu", None
        return None, "SGLang PLE offload is disabled for non-bfloat16 runtime dtype"

    value = find_last_parameter(parameters, ["engram-config"])
    engram_cfg = json.loads(value) if value is not None else {}
    if not isinstance(engram_cfg, dict):
        raise ValueError("Invalid Engram configuration")
    if engram_cfg.get("placement") != "cpu":
        return None, "SGLang Engram requires --engram-config with placement=cpu"
    if engram_cfg.get("lookup") == "peer_read":
        return None, "SGLang Engram peer_read does not offload to local host RAM"
    return "cpu", None


def _sglang_ple_dtype(model: Model, config: Any) -> str:
    """Resolve the runtime dtype used by SGLang's PLE offload default.

    Explicit dtype overrides model metadata. Auto preserves BF16/FP16 and
    downcasts FP32 (also the missing-metadata default) to FP16 for Qwen.
    Weight quantization and the PLE embedding's storage dtype are independent
    of this runtime dtype.
    """
    dtype = find_last_parameter(model.backend_parameters, ["dtype"])
    auto = dtype is None or dtype.lower() == "auto"
    if auto:
        text_config = _get(config, "text_config") or config
        dtype = (
            _get(text_config, "dtype")
            or _get(text_config, "torch_dtype")
            or _get(config, "dtype")
            or _get(config, "torch_dtype")
            or "float32"
        )
    dtype = str(dtype).removeprefix("torch.").lower()
    dtype = {"half": "float16", "float": "float32"}.get(dtype, dtype)
    if dtype not in ("bfloat16", "float16", "float32"):
        raise ValueError("Unsupported SGLang runtime dtype")
    return "float16" if auto and dtype == "float32" else dtype


def _engram_config(model: Model) -> Dict[str, Any]:
    """Parse Engram settings used by the lookup table estimator.

    Hyphenated and underscored aliases share last-value precedence. Any dotted
    Engram arguments form a separate object that replaces the entire JSON
    object, regardless of argument order. Only cpu_offload and disk_offload
    are needed here and must be booleans. Malformed configuration raises
    ValueError or TypeError.
    """
    parameters = model.backend_parameters
    # vLLM accepts both spellings; resolve aliases together to preserve ordering.
    value = find_last_parameter(parameters, ["engram-config", "engram_config"])
    config = json.loads(value) if value is not None else {}
    if not isinstance(config, dict):
        raise ValueError("Invalid Engram configuration")
    # vLLM appends the object built from all dotted fields after regular JSON
    # arguments. Unrelated dotted fields therefore also discard cpu_offload
    # and disk_offload.
    # https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/utils/argparse_utils.py
    if any(
        arg.split("=", 1)[0].replace("_", "-").startswith("--engram-config.")
        for arg in flatten_to_argv(parameters)
    ):
        config = {}
    for field in ("cpu_offload", "disk_offload"):
        dotted = find_last_parameter(
            parameters, [f"engram-config.{field}", f"engram_config.{field}"]
        )
        if dotted is not None:
            config[field] = json.loads(dotted.lower())
        if field in config and type(config[field]) is not bool:
            raise ValueError(f"Invalid {field} setting")
    return config


def _resolve_vllm_offload_mode(
    model: Model,
) -> Tuple[Optional[OffloadMode], Optional[str]]:
    """Resolve whether vLLM offloads lookup tables to CPU RAM or disk.

    disk_offload takes precedence over cpu_offload (matching vLLM EngramConfig).
    Explicit configuration takes precedence over applicable legacy environment
    settings, then version defaults.
    """
    config = _engram_config(model)
    if config.get("disk_offload") is True:
        return "disk", None
    if "cpu_offload" in config:
        if config["cpu_offload"]:
            return "cpu", None
        return None, "explicit cpu_offload=false"
    version = _backend_version(model)
    env = model.env or {}
    # v0.30 reads this environment variable; v0.31 and later use EngramConfig's
    # True default. Explicit configuration takes precedence in both.
    # https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/config/engram.py
    if "VLLM_PLE_CPU_OFFLOAD" in env and (
        version is None or version.release[:2] < (0, 31)
    ):
        if bool(int(env["VLLM_PLE_CPU_OFFLOAD"])):
            return "cpu", None
        return None, "VLLM_PLE_CPU_OFFLOAD=0"
    if _uses_vllm_lookup_defaults(model):
        return "cpu", None
    logger.debug(
        "Lookup offload defaults do not apply to %s (version=%s, image=%s); "
        "use explicit Engram configuration or resource claims",
        model.name,
        model.backend_version,
        model.image_name,
    )
    return (
        None,
        f"vLLM {model.backend_version} does not default to CPU offload",
    )


def _has_custom_table_loader_env(model: Model) -> bool:
    return any(
        name == "DSV41_ENGRAM_DTYPE" or name.startswith("VLLM_PLE_QUANT_")
        for name in model.env or {}
    )


def estimate_offloaded_lookup_bytes(
    model: Model, config: Any, *, backend_family: Optional[str] = None
) -> int:
    """Estimate table bytes from already-loaded configuration metadata.

    Unsupported formats or incomplete dimensions retain the full-weight VRAM
    estimate. No weight files or additional model metadata are requested.

    Model configuration overrides are not applied to this estimate; lookup
    table dimensions and storage precision come from checkpoint metadata.
    Deployments whose overrides change these properties should set
    GPUSTACK_MODEL_VRAM_CLAIM and GPUSTACK_MODEL_RAM_CLAIM explicitly.

    Args:
        model: Deployment settings, including offload and resource overrides.
        config: Loaded model configuration as a dictionary or attribute object.

    Returns:
        Bytes for one full, unreplicated set of lookup tables deducted from VRAM.
        Zero when offload cannot be established, metadata is unsupported, or
        explicit RAM and VRAM claims make estimation unnecessary.
    """
    return estimate_offloaded_lookup_from_config(
        model, config, backend_family=backend_family
    ).vram_bytes


def estimate_offloaded_lookup_from_config(
    model: Model, config: Any, *, backend_family: Optional[str] = None
) -> LookupTableEstimate:
    """Estimate offloaded lookup tables purely from loaded configuration metadata."""
    family = require_backend_family(get_backend(model), backend_family)
    if (
        get_vram_claim_from_model_env(model) is not None
        and get_ram_claim_from_model_env(model) is not None
    ):
        return LookupTableEstimate()
    if family not in (BackendEnum.VLLM, BackendEnum.SGLANG):
        return LookupTableEstimate()
    if is_encoder_only_model(model):
        return LookupTableEstimate()
    kind, table_config = detect_lookup_table_source_from_config(config)
    if kind is None:
        return LookupTableEstimate()
    return _finalize_lookup_estimate(
        model,
        config,
        kind=kind,
        table_config=table_config,
        tensors=None,
        header_error=None,
        headers_checked=False,
        backend_family=family,
    )


def _warn_unestimated(model: Model) -> None:
    logger.warning(
        "Cannot estimate offloaded lookup tables from the configuration for %s; "
        "using the full weight size for VRAM; table RAM is not estimated. "
        "Set GPUSTACK_MODEL_VRAM_CLAIM "
        "and GPUSTACK_MODEL_RAM_CLAIM to override the estimate.",
        model.name,
    )


def _estimate_from_config_for_kind(
    model: Model,
    config: Any,
    kind: LookupTableKind,
    *,
    backend_family: str,
    table_config: Any = None,
) -> int:
    text_config = _get(config, "text_config")
    layer_config = table_config or text_config or config
    quantization = _get(layer_config, "quantization_config")
    if quantization is None and text_config is not None:
        quantization = _get(text_config, "quantization_config")
    if quantization is None:
        quantization = _get(config, "quantization_config") or {}
    if not isinstance(quantization, dict):
        raise ValueError("Unsupported quantization metadata")
    _validate_custom_table_format(model, config, layer_config, quantization)
    _validate_runtime_quantization(model, quantization, backend_family=backend_family)
    if kind == "engram":
        if (
            backend_family == BackendEnum.SGLANG
            and quantization.get("engram_embed_quant", "fp8") != "fp8"
        ):
            raise ValueError("Unsupported SGLang Engram precision")
        return _estimate_engram(layer_config, quantization)
    return _estimate_ple(
        model, config, layer_config, quantization, backend_family=backend_family
    )


def _sum_safetensors_table_bytes(
    model: Model,
    config: Any,
    tensors: Dict[str, Dict[str, Any]],
    kind: LookupTableKind,
    *,
    backend_family: str,
) -> int:
    if backend_family == BackendEnum.SGLANG and kind == "engram":
        text_config = _get(config, "text_config") or config
        quantization = _get(text_config, "quantization_config")
        if quantization is None:
            quantization = _get(config, "quantization_config") or {}
        if (
            isinstance(quantization, dict)
            and quantization.get("engram_embed_quant", "fp8") != "fp8"
        ):
            raise ValueError("Unsupported SGLang Engram precision")

    runtime_dtype = (
        find_last_parameter(model.backend_parameters, ["dtype"]) or "auto"
    ).lower()
    total = 0
    for tensor in tensors.values():
        start, end = tensor["data_offsets"]
        if not 0 <= start <= end:
            raise ValueError("Invalid lookup table data offsets")
        element = _FLOAT_TENSOR_BYTES.get(tensor["dtype"])
        # The VRAM estimate deducts stored bytes and does not rescale to --dtype.
        if (
            element
            and runtime_dtype != "auto"
            and _dtype_bytes(runtime_dtype) != element
        ):
            raise ValueError("Runtime table precision differs from the checkpoint")
        total += end - start
    return total


async def estimate_offloaded_lookup_bytes_from_weights(
    model: Model,
    config: Any,
    token: Optional[str] = None,
    workers: Optional[List[Worker]] = None,
    *,
    backend_family: Optional[str] = None,
) -> int:
    """Estimate VRAM bytes offloaded for lookup tables from headers or config."""
    return (
        await estimate_offloaded_lookup_tables(
            model,
            config,
            token=token,
            workers=workers,
            backend_family=backend_family,
        )
    ).vram_bytes


def _needs_full_header_scan(
    model: Model,
    config: Any,
    config_kind: Optional[LookupTableKind],
) -> bool:
    """Return True when unindexed shard headers should also be scanned."""
    if config_kind is not None:
        return True
    if _has_explicit_lookup_flags(model):
        return True
    if (envs.LOOKUP_TABLE_TENSOR_PATTERN or "").strip():
        return True
    return config is None or config == {}


async def estimate_offloaded_lookup_tables(
    model: Model,
    config: Any,
    token: Optional[str] = None,
    workers: Optional[List[Worker]] = None,
    *,
    backend_family: Optional[str] = None,
) -> LookupTableEstimate:
    """Detect and measure offloaded PLE/Engram lookup tables for a deployment.

    Prefers measuring exact tensor sizes from safetensors headers so new
    architectures, quantization formats, and incomplete config metadata are
    handled without allowlists. Falls back to the configuration formula when
    safetensors headers are unavailable.
    """
    family = require_backend_family(get_backend(model), backend_family)
    if (
        get_vram_claim_from_model_env(model) is not None
        and get_ram_claim_from_model_env(model) is not None
    ):
        return LookupTableEstimate()
    if family not in (BackendEnum.VLLM, BackendEnum.SGLANG):
        return LookupTableEstimate()
    if is_encoder_only_model(model):
        return LookupTableEstimate()

    config_kind, table_config = detect_lookup_table_source_from_config(config)
    require_index = not _needs_full_header_scan(model, config, config_kind)
    tensors, header_error = await _try_read_lookup_tensors(
        model, token, workers, require_index=require_index
    )

    if tensors:
        tensor_kind = infer_lookup_table_kind_from_tensors(tensors)
        kind = (
            config_kind
            if config_kind == "ple" and tensor_kind == "engram"
            else tensor_kind
        )
    elif config_kind is not None:
        kind = config_kind
    elif _has_explicit_lookup_flags(model):
        if header_error is not None:
            logger.warning(
                "Cannot read lookup table sizes from the weights of %s: %r; "
                "using the full weight size for VRAM. Set GPUSTACK_MODEL_VRAM_CLAIM "
                "and GPUSTACK_MODEL_RAM_CLAIM to override the estimate.",
                model.name,
                header_error,
            )
            return LookupTableEstimate(
                detected=True,
                reason="safetensors headers unavailable",
            )
        if tensors is not None:
            logger.warning(
                "No lookup table tensors found in the weights of %s; "
                "using the full weight size for VRAM. Set GPUSTACK_MODEL_VRAM_CLAIM "
                "and GPUSTACK_MODEL_RAM_CLAIM to override the estimate.",
                model.name,
            )
            return LookupTableEstimate(
                detected=True,
                reason="no matching lookup table tensors found in weights",
            )
        return LookupTableEstimate()
    else:
        return LookupTableEstimate()

    assert kind is not None
    return _finalize_lookup_estimate(
        model,
        config,
        kind=kind,
        table_config=table_config,
        tensors=tensors,
        header_error=header_error,
        headers_checked=True,
        backend_family=family,
    )


def _finalize_lookup_estimate(  # noqa: C901
    model: Model,
    config: Any,
    *,
    kind: LookupTableKind,
    table_config: Any,
    tensors: Optional[Dict[str, Dict[str, Any]]],
    header_error: Optional[Exception],
    headers_checked: bool,
    backend_family: str,
) -> LookupTableEstimate:
    try:
        offload_mode, disabled_reason = _resolve_offload_mode(
            model, kind, config, backend_family=backend_family
        )
    except (ValueError, TypeError):
        logger.warning(
            "Cannot interpret lookup table offload settings for %s", model.name
        )
        return LookupTableEstimate(
            detected=True,
            kind=kind,
            reason="cannot interpret lookup table offload settings",
        )

    if offload_mode is None:
        return LookupTableEstimate(
            detected=True,
            kind=kind,
            reason=disabled_reason,
        )

    if _has_custom_table_loader_env(model):
        _warn_unestimated(model)
        return LookupTableEstimate(
            detected=True,
            kind=kind,
            offload_mode=offload_mode,
            reason="custom table loader environment variables are set",
        )

    if tensors is not None:
        if not tensors:
            logger.warning(
                "No lookup table tensors found in the weights of %s; "
                "using the full weight size for VRAM. Set GPUSTACK_MODEL_VRAM_CLAIM "
                "and GPUSTACK_MODEL_RAM_CLAIM to override the estimate.",
                model.name,
            )
            return LookupTableEstimate(
                detected=True,
                kind=kind,
                offload_mode=offload_mode,
                reason="no matching lookup table tensors found in weights",
            )
        try:
            total = _sum_safetensors_table_bytes(
                model, config, tensors, kind, backend_family=backend_family
            )
        except Exception as exc:
            logger.warning(
                "Cannot read lookup table sizes from the weights of %s: %r; "
                "using the full weight size for VRAM. Set GPUSTACK_MODEL_VRAM_CLAIM "
                "and GPUSTACK_MODEL_RAM_CLAIM to override the estimate.",
                model.name,
                exc,
            )
            return LookupTableEstimate(
                detected=True,
                kind=kind,
                offload_mode=offload_mode,
                reason=str(exc),
            )
        if total > 0:
            return LookupTableEstimate(
                vram_bytes=total,
                ram_bytes=0 if offload_mode == "disk" else total,
                kind=kind,
                detected=True,
                offload_mode=offload_mode,
                source="safetensors",
            )
        return LookupTableEstimate(
            detected=True,
            kind=kind,
            offload_mode=offload_mode,
            reason="lookup table size evaluated to zero",
        )

    try:
        table_bytes = _estimate_from_config_for_kind(
            model,
            config,
            kind,
            backend_family=backend_family,
            table_config=table_config,
        )
    except (ValueError, TypeError, KeyError):
        if header_error is not None:
            logger.warning(
                "Cannot read lookup table sizes from the weights of %s: %r; "
                "using the full weight size for VRAM. Set GPUSTACK_MODEL_VRAM_CLAIM "
                "and GPUSTACK_MODEL_RAM_CLAIM to override the estimate.",
                model.name,
                header_error,
            )
            reason = "safetensors headers unavailable"
        elif headers_checked:
            _warn_unestimated(model)
            reason = (
                "safetensors headers unavailable and configuration metadata "
                "is unsupported"
            )
        else:
            _warn_unestimated(model)
            reason = "configuration metadata is unsupported"
        return LookupTableEstimate(
            detected=True,
            kind=kind,
            offload_mode=offload_mode,
            reason=reason,
        )

    if table_bytes <= 0:
        return LookupTableEstimate(
            detected=True,
            kind=kind,
            offload_mode=offload_mode,
            reason="lookup table size evaluated to zero",
        )

    return LookupTableEstimate(
        vram_bytes=table_bytes,
        ram_bytes=0 if offload_mode == "disk" else table_bytes,
        kind=kind,
        detected=True,
        offload_mode=offload_mode,
        source="config",
    )


def format_lookup_table_message(
    estimate: LookupTableEstimate,
    model: Optional[Model] = None,
) -> Optional[str]:
    """Format a user-facing scheduling note when lookup tables were detected."""
    if not estimate.detected:
        return None
    vram_overridden = (
        model is not None and get_vram_claim_from_model_env(model) is not None
    )
    ram_overridden = (
        model is not None and get_ram_claim_from_model_env(model) is not None
    )
    if estimate.vram_bytes > 0:
        vram_gib = byte_to_gib(estimate.vram_bytes)
        if vram_overridden:
            if estimate.offload_mode == "disk" and estimate.ram_bytes == 0:
                return (
                    "VRAM uses GPUSTACK_MODEL_VRAM_CLAIM override; disk-offloaded "
                    "lookup tables reserve no host RAM (override RAM with "
                    "GPUSTACK_MODEL_RAM_CLAIM)."
                )
            ram_gib = byte_to_gib(estimate.ram_bytes)
            return (
                f"VRAM uses GPUSTACK_MODEL_VRAM_CLAIM override; {ram_gib} GiB of "
                "lookup tables counted as host RAM (override RAM with "
                "GPUSTACK_MODEL_RAM_CLAIM)."
            )
        if ram_overridden:
            return (
                f"{vram_gib} GiB of lookup tables excluded from VRAM; host RAM uses "
                "GPUSTACK_MODEL_RAM_CLAIM override (override VRAM with "
                "GPUSTACK_MODEL_VRAM_CLAIM)."
            )
        if estimate.offload_mode == "disk" and estimate.ram_bytes == 0:
            return (
                f"{vram_gib} GiB of disk-offloaded lookup tables excluded from VRAM "
                "with no host RAM reserved (override with "
                "GPUSTACK_MODEL_VRAM_CLAIM / GPUSTACK_MODEL_RAM_CLAIM)."
            )
        return (
            f"{vram_gib} GiB of lookup tables excluded from VRAM and counted "
            "as host RAM (override with GPUSTACK_MODEL_VRAM_CLAIM / "
            "GPUSTACK_MODEL_RAM_CLAIM)."
        )
    reason = estimate.reason or "unable to determine table size"
    return (
        f"Lookup tables were detected but not deducted from VRAM ({reason}). "
        "Set GPUSTACK_MODEL_VRAM_CLAIM and GPUSTACK_MODEL_RAM_CLAIM to override."
    )


_LOOKUP_TENSORS: ContextVar[Optional[Dict[Any, Dict[str, Dict[str, Any]]]]] = (
    ContextVar("_LOOKUP_TENSORS", default=None)
)


@contextmanager
def reuse_lookup_tensors(
    tensors_cache: Dict[Any, Dict[str, Dict[str, Any]]],
) -> Iterator[None]:
    """Share safetensors lookup-table header reads during a group placement."""
    token = _LOOKUP_TENSORS.set(tensors_cache)
    try:
        yield
    finally:
        _LOOKUP_TENSORS.reset(token)


def _lookup_tensors_cache_key(
    model: Model, pattern: str, *, require_index: bool
) -> Optional[Tuple[Any, str, str, bool]]:
    source = getattr(model, "source", None)
    if source == SourceEnum.HUGGING_FACE:
        identifier = getattr(model, "huggingface_repo_id", None)
    elif source == SourceEnum.MODEL_SCOPE:
        identifier = getattr(model, "model_scope_model_id", None)
    elif source == SourceEnum.LOCAL_PATH:
        identifier = (getattr(model, "local_path", None) or "").strip()
    else:
        return None
    if not identifier:
        return None
    return (source, identifier, pattern, require_index)


def _store_lookup_tensors(
    cache: Optional[Dict[Any, Dict[str, Dict[str, Any]]]],
    cache_key: Optional[Tuple[Any, str, str, bool]],
    tensors: Optional[Dict[str, Dict[str, Any]]],
) -> Optional[Dict[str, Dict[str, Any]]]:
    if cache is not None and cache_key and tensors is not None:
        cache[cache_key] = tensors
    return tensors


async def try_read_safetensors_tensors(
    model: Model,
    pattern: str,
    token: Optional[str],
    workers: Optional[List[Worker]],
    *,
    require_index: bool = False,
) -> Tuple[Optional[Dict[str, Dict[str, Any]]], Optional[Exception]]:
    try:
        # A timed-out read keeps running and caches its result for later passes.
        tensors = await asyncio.wait_for(
            _read_lookup_tensors(
                model, pattern, token, workers, require_index=require_index
            ),
            timeout=WEIGHT_HEADER_TIMEOUT,
        )
        return tensors, None
    except Exception as exc:
        logger.debug(
            "Failed to read safetensors headers for %s: %r",
            model.name,
            exc,
        )
        return None, exc


async def _try_read_lookup_tensors(
    model: Model,
    token: Optional[str],
    workers: Optional[List[Worker]],
    *,
    require_index: bool = False,
) -> Tuple[Optional[Dict[str, Dict[str, Any]]], Optional[Exception]]:
    return await try_read_safetensors_tensors(
        model,
        get_lookup_table_tensor_pattern(),
        token,
        workers,
        require_index=require_index,
    )


async def _read_lookup_tensors(
    model: Model,
    pattern: str,
    token: Optional[str],
    workers: Optional[List[Worker]],
    *,
    require_index: bool = False,
) -> Optional[Dict[str, Dict[str, Any]]]:
    path = (model.local_path or "").strip()
    if model.source == SourceEnum.LOCAL_PATH and not path:
        raise ValueError("Local path must be specified for LOCAL_PATH source")
    cache = _LOOKUP_TENSORS.get()
    cache_key = _lookup_tensors_cache_key(model, pattern, require_index=require_index)
    if cache is not None and cache_key and cache_key in cache:
        return cache[cache_key]
    if model.source != SourceEnum.LOCAL_PATH or os.path.exists(path) or not workers:
        kwargs: Dict[str, Any] = {"pattern": pattern}
        if require_index:
            kwargs["require_index"] = True
        return _store_lookup_tensors(
            cache,
            cache_key,
            await asyncio.to_thread(
                read_safetensors_tensors, model, None, token, **kwargs
            ),
        )

    if getattr(model, "cluster_id", None) is not None:
        workers, _ = await ClusterFilter(model).filter(workers)
        if not workers:
            raise FileNotFoundError(
                f"Cannot read safetensors headers of {path} on workers"
            )

    async with WorkerFilesystemClient() as client:

        async def read_on_worker(worker: Worker) -> Optional[Dict[str, Dict[str, Any]]]:
            try:
                kwargs: Dict[str, Any] = {"pattern": pattern}
                if require_index:
                    kwargs["require_index"] = True
                return await client.read_safetensors_tensors(worker, path, **kwargs)
            except Exception as e:
                logger.debug(
                    "Failed to read safetensors headers on worker %s: %s",
                    worker.id,
                    e,
                )
                return None

        result = await probe_workers_until_first(
            workers,
            read_on_worker,
            lambda r: r is not None,
        )
        if result is not None:
            return _store_lookup_tensors(cache, cache_key, result)
    raise FileNotFoundError(f"Cannot read safetensors headers of {path} on workers")


def _get(config: Any, key: str) -> Any:
    return config.get(key) if isinstance(config, dict) else getattr(config, key, None)


def _positive_int(value: Any) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError("Missing or invalid lookup table dimension")
    return value


def _layer_ids(config: Any, key: str) -> List[int]:
    ids = _get(config, key)
    if not isinstance(ids, (list, tuple)) or any(
        type(layer) is not int or layer < 0 for layer in ids
    ):
        raise ValueError("Missing or invalid lookup table layers")
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate lookup table layers")
    return list(ids)


def _validate_runtime_quantization(
    model: Model, quantization: Dict, *, backend_family: Optional[str] = None
) -> None:
    family = require_backend_family(get_backend(model), backend_family)
    quant = find_last_parameter(model.backend_parameters, ["quantization", "q"])
    if quant is not None and family == BackendEnum.VLLM:
        quant = quant.lower()
    if quant is not None and quant != quantization.get("quant_method"):
        raise ValueError("Runtime quantization differs from checkpoint metadata")


def _estimate_engram(config: Any, quantization: Dict) -> int:
    layers = _layer_ids(config, "engram_layer_ids")
    if not layers:
        return 0
    rows = _get(config, "engram_num_embeddings")
    if not isinstance(rows, (list, tuple)) or len(rows) != len(layers):
        raise ValueError("Engram table sizes must match the configured layers")
    dim = _positive_int(_get(config, "engram_head_dim"))
    if (
        quantization.get("quant_method") != "fp8"
        or quantization.get("scale_fmt") != "ue8m0"
        or quantization.get("weight_block_size") != [32, 32]
        or dim % 32
        or quantization.get("modules_to_not_convert")
        or quantization.get("ignored_layers")
    ):
        raise ValueError("Unsupported Engram table precision")
    row_bytes = _engram_row_bytes(quantization, layers, dim)
    return sum(_positive_int(row) for row in rows) * row_bytes


def _validate_custom_table_format(
    model: Model, root: Any, config: Any, quantization: Dict
) -> None:
    """Reject known custom table layouts that need explicit resource claims.

    Community NVFP4/INT4 tables and external PLE tables can retain the backbone's
    FP8 metadata. Their custom loaders do not follow the native table layout.
    """
    fields = ("engram_quant", "engram_quant_block_size", "engram_quant_global_scale")
    if any(
        _get(source, field) is not None
        for source in (root, config, quantization)
        for field in fields
    ):
        raise ValueError("Unsupported custom Engram table format")
    if _has_custom_table_loader_env(model):
        raise ValueError("Custom table loading requires an explicit resource claim")


def _engram_row_bytes(quantization: Dict, layers: List[int], dim: int) -> int:
    """Count packed table values and UE8M0 scales for supported Engram formats.

    This describes storage in a compatible engine, not engine availability.
    Partial layer conversions and alternative scale layouts are unsupported.
    """
    table_format = quantization.get("engram_embed_quant", "fp8")
    if table_format not in ("fp8", "mxfp4"):
        raise ValueError("Unsupported Engram embedding quantization")
    if (
        quantization.get("engram_embed_block_size", 32) != 32
        or quantization.get("engram_embed_scale_dtype", "ue8m0") != "ue8m0"
    ):
        raise ValueError("Unsupported Engram embedding scales")
    if "engram_embed_layers" in quantization and set(
        _layer_ids(quantization, "engram_embed_layers")
    ) != set(layers):
        raise ValueError("Unsupported partial Engram table quantization")
    # MXFP4 packs two values per byte; both formats retain one scale byte per 32
    # values. Expert quantization does not determine the embedding table format.
    # https://github.com/vllm-project/vllm/pull/61530
    return (dim // 2 if table_format == "mxfp4" else dim) + dim // 32


def _estimate_ple(
    model: Model,
    root: Any,
    config: Any,
    quantization: Dict,
    *,
    backend_family: Optional[str] = None,
) -> int:
    layers = _layer_ids(config, "ple_layer_ids")
    if not layers:
        return 0
    vocab = _positive_int(_get(config, "ngram_vocab_size_base"))
    dim = _positive_int(_get(config, "ple_embed_dim"))
    ngram = _positive_int(_get(config, "ngram_size"))
    heads = _positive_int(_get(config, "heads_per_ngram")) * (ngram - 1)
    if heads <= 0 or dim % heads or min(layers) < 1:
        raise ValueError("Invalid PLE table dimensions")
    # Each head has roughly vocab rows and dim/heads columns. The base vocab
    # excludes prime rounding and padding from the table size, leaving those
    # bytes in the GPU estimate.
    # https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/models/qwen4_exp/nvidia/ngram_embedding.py
    return (
        vocab
        * dim
        * sum(
            _ple_bytes_per_parameter(
                model, root, config, quantization, layer, backend_family=backend_family
            )
            for layer in layers
        )
    )


def _dtype_bytes(dtype: Any) -> int:
    sizes = {"float16": 2, "half": 2, "bfloat16": 2, "float32": 4, "float": 4}
    name = str(dtype).lower().removeprefix("torch.")
    if name not in sizes:
        raise ValueError("Unknown table precision")
    return sizes[name]


def _ple_bytes_per_parameter(
    model: Model,
    root: Any,
    config: Any,
    quantization: Dict[str, Any],
    layer: int,
    *,
    backend_family: Optional[str] = None,
) -> int:
    family = require_backend_family(get_backend(model), backend_family)
    embedding_dtype = _get(config, "ple_embedding_dtype")
    if embedding_dtype == "float8_e4m3fn":
        return 1
    if embedding_dtype is not None:
        raise ValueError("Unsupported PLE embedding dtype")
    method = quantization.get("quant_method")
    if (quantization and method is None) or method not in (None, "fp8"):
        raise ValueError("Unsupported PLE quantization")
    if method == "fp8" and (
        family == BackendEnum.SGLANG or not _ple_excluded(quantization, layer)
    ):
        # The global FP8 scale remains on GPU and is not deducted here.
        return 1
    text_config = _get(root, "text_config")
    dtype = (
        _get(config, "dtype")
        or _get(config, "torch_dtype")
        or (_get(text_config, "dtype") if text_config is not None else None)
        or (_get(text_config, "torch_dtype") if text_config is not None else None)
        or _get(root, "dtype")
        or _get(root, "torch_dtype")
    )
    size = _dtype_bytes(dtype)
    runtime_dtype = find_last_parameter(model.backend_parameters, ["dtype"])
    if (
        runtime_dtype is not None
        and runtime_dtype.lower() != "auto"
        and _dtype_bytes(runtime_dtype) != size
    ):
        raise ValueError("Runtime table precision differs from the checkpoint")
    return size


def _ple_excluded(quantization: Dict, layer: int) -> bool:
    # vLLM FP8 uses the first nonempty exclusion list and exact module matching.
    excluded = (
        quantization.get("ignored_layers")
        or quantization.get("modules_to_not_convert")
        or []
    )
    if not isinstance(excluded, (list, tuple)) or any(
        not isinstance(entry, str) for entry in excluded
    ):
        raise ValueError("Invalid PLE quantization exclusions")
    suffix = f"layers.{layer - 1}.ple.ple_embedding.ngram_embedding"
    prefixes = [f"model.{suffix}", f"model.language_model.{suffix}"]
    # PLE checkpoint shards form one runtime embedding parameter in vLLM.
    return any(
        entry == prefix or entry.startswith(prefix + ".shard_")
        for entry in excluded
        for prefix in prefixes
    )
