import math
from typing import Any, Dict, Mapping, Optional, Tuple

CONTEXT_LENGTH_META_KEYS = frozenset(
    {
        "max_model_len",
        "n_ctx",
        "n_slot",
        "max_total_tokens",
    }
)

BACKEND_CONTEXT_META_KEYS = frozenset(
    {
        "max_model_len",
        "n_ctx",
        "n_slot",
        "max_total_tokens",
        "max_batch_total_tokens",
        "max_input_length",
    }
)

_OPENAI_MAX_MODEL_LEN_BACKENDS = frozenset({"vllm", "sglang", "voxbox"})
_LLAMA_CTX_BACKENDS = frozenset({"llama-box", "llama.cpp"})
_TGI_INFO_BACKENDS = frozenset({"mindie"})


def _positive_int(value: Any) -> Optional[int]:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    if isinstance(value, float):
        if math.isfinite(value) and value > 0:
            converted = int(value)
            return converted if converted > 0 else None
        return None
    return None


def _extract_llama_context_length(meta: Mapping[str, Any]) -> Optional[int]:
    n_ctx = _positive_int(meta.get("n_ctx"))
    if n_ctx is None:
        return None
    n_slot = _positive_int(meta.get("n_slot")) or 1
    ctx = n_ctx // n_slot
    return ctx if ctx > 0 else None


def extract_context_length(
    meta: Optional[Mapping[str, Any]],
    backend: Optional[str] = None,
) -> Optional[int]:
    """Extract the effective context length from a model's metadata.

    Selects the key corresponding to ``backend`` when known so leftover keys
    from a different backend cannot outrank the active backend's reported
    value.

    Args:
        meta: Model metadata dictionary.
        backend: Optional backend name (e.g. ``vLLM``, ``SGLang``, ``MindIE``,
            ``llama.cpp``).

    Returns:
        Positive integer context length, or ``None`` if unavailable.
    """
    if not meta:
        return None

    normalized = backend.strip().lower() if isinstance(backend, str) else ""
    if normalized in _OPENAI_MAX_MODEL_LEN_BACKENDS:
        return _positive_int(meta.get("max_model_len"))
    if normalized in _TGI_INFO_BACKENDS:
        return _positive_int(meta.get("max_total_tokens"))
    if normalized in _LLAMA_CTX_BACKENDS:
        return _extract_llama_context_length(meta) or _positive_int(
            meta.get("max_model_len")
        )

    return (
        _positive_int(meta.get("max_model_len"))
        or _extract_llama_context_length(meta)
        or _positive_int(meta.get("max_total_tokens"))
    )


def apply_route_context_length(
    meta: Optional[Mapping[str, Any]],
    context_length: Optional[int],
    *,
    has_deployment_targets: bool,
) -> Tuple[Optional[Dict[str, Any]], bool]:
    """Apply a target-derived context length onto a route's metadata.

    For routes targeting at least one deployment, context-length keys are
    derived from the deployment targets and normalized to ``max_model_len``;
    stale keys from previous targets or backends are removed. Routes without
    deployment targets (e.g. provider-only routes) are left unchanged.

    Args:
        meta: Current ``ModelRoute.meta`` value.
        context_length: Derived positive context length, or ``None`` when none
            of the chosen deployment targets report one.
        has_deployment_targets: Whether the route currently has at least one
            live target pointing to a non-deleted deployment.

    Returns:
        Tuple ``(updated_meta, changed)``.
    """
    if not has_deployment_targets:
        return (dict(meta) if meta is not None else None), False

    original = dict(meta or {})
    updated = {k: v for k, v in original.items() if k not in CONTEXT_LENGTH_META_KEYS}
    normalized_len = _positive_int(context_length)
    if normalized_len is not None:
        updated["max_model_len"] = normalized_len

    if updated == original:
        return (dict(meta) if meta is not None else None), False
    return updated, True


def strip_backend_context_meta(
    meta: Optional[Mapping[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Remove backend-observed runtime context keys from ``model.meta``."""
    if meta is None:
        return None
    return {k: v for k, v in meta.items() if k not in BACKEND_CONTEXT_META_KEYS}


def merge_observed_model_meta(
    existing_meta: Optional[Mapping[str, Any]],
    observed_meta: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Merge runtime-observed backend metadata onto ``model.meta``.

    When ``observed_meta`` contains any backend context key, stale context keys
    from previously used backends are cleared before merging so old keys cannot
    outrank the current backend's observation.

    Args:
        existing_meta: Current ``Model.meta`` value.
        observed_meta: Newly observed metadata from a running instance.

    Returns:
        Merged metadata dictionary.
    """
    merged = dict(existing_meta or {})
    if not observed_meta:
        return merged
    if any(key in observed_meta for key in BACKEND_CONTEXT_META_KEYS):
        for key in BACKEND_CONTEXT_META_KEYS:
            merged.pop(key, None)
    merged.update(observed_meta)
    return merged
