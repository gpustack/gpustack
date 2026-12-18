import math
from typing import Any, Dict, Mapping, Optional, Tuple

from gpustack.schemas.models import ModelSpecBase, RoleNameEnum, get_backend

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

# All backend-specific context/token keys stripped from route.meta when
# normalizing a derived context length to ``max_model_len``.
CONTEXT_LENGTH_META_KEYS = BACKEND_CONTEXT_META_KEYS

_OPENAI_MAX_MODEL_LEN_BACKENDS = frozenset({"vllm", "sglang", "voxbox"})
_LLAMA_CTX_BACKENDS = frozenset({"llama-box", "llama.cpp"})
_TGI_INFO_BACKENDS = frozenset({"mindie"})
_NON_SERVING_ROLES = frozenset((RoleNameEnum.ROUTER,))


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


def serving_backends(model: ModelSpecBase) -> Tuple[str, ...]:
    """Return distinct normalized backend names for a model's serving roles.

    Excludes non-serving control-plane roles (``router``). For single-role
    deployments with no ``roles`` list, returns ``model.backend`` if set.
    """
    roles = getattr(model, "roles", None) or []
    serving_roles = [r for r in roles if r.name not in _NON_SERVING_ROLES]
    if not serving_roles:
        backend = getattr(model, "backend", None)
        if isinstance(backend, str) and backend.strip():
            return (backend.strip().lower(),)
        return ()
    default_backend = get_backend(model)
    backends = set()
    for role in serving_roles:
        role_backend = getattr(role, "backend", None)
        effective = (
            role_backend.strip()
            if isinstance(role_backend, str) and role_backend.strip()
            else default_backend
        )
        backends.add(effective.strip().lower())
    return tuple(sorted(backends))


def has_heterogeneous_serving_backends(model: ModelSpecBase) -> bool:
    """Whether a multi-role deployment mixes more than one serving backend."""
    return len(serving_backends(model)) > 1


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


def extract_model_context_length(model: ModelSpecBase) -> Optional[int]:
    """Extract the effective context length for a ``Model`` deployment.

    Respects PD serving-role backend overrides; when serving roles mix
    different backends (e.g. custom PD with vLLM prefill and MindIE decode),
    takes the minimum across each serving backend's reported context key.
    """
    meta = getattr(model, "meta", None)
    if not meta:
        return None
    backends = serving_backends(model)
    if not backends:
        return extract_context_length(meta, None)
    if len(backends) == 1:
        return extract_context_length(meta, backends[0])
    lengths = [
        ctx
        for backend in backends
        if (ctx := extract_context_length(meta, backend)) is not None
    ]
    return min(lengths) if lengths else None


def apply_route_context_length(
    meta: Optional[Mapping[str, Any]],
    context_length: Optional[int],
) -> Tuple[Optional[Dict[str, Any]], bool]:
    """Apply a target-derived context length onto a route's metadata.

    When a positive ``context_length`` is derived from deployment targets,
    conflicting backend-specific context keys are removed and
    ``max_model_len`` is written. When ``context_length`` is ``None`` (e.g.
    provider-only routes, deployments whose backend does not report runtime
    metadata, or before the first observation), existing route metadata is
    preserved unchanged.

    Args:
        meta: Current ``ModelRoute.meta`` value.
        context_length: Derived positive context length, or ``None`` when no
            selected deployment target reports one.

    Returns:
        Tuple ``(updated_meta, changed)``.
    """
    normalized_len = _positive_int(context_length)
    if normalized_len is None:
        return (dict(meta) if meta is not None else None), False

    original = dict(meta or {})
    updated = {k: v for k, v in original.items() if k not in CONTEXT_LENGTH_META_KEYS}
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
    *,
    replace_context_keys: bool = True,
) -> Dict[str, Any]:
    """Merge runtime-observed backend metadata onto ``model.meta``.

    When ``replace_context_keys`` is True (single-backend or homogeneous
    deployments) and ``observed_meta`` contains any backend context key, stale
    context keys from previously used backends are cleared before merging so
    old keys cannot outrank the current backend's observation. Heterogeneous
    multi-backend PD deployments pass ``replace_context_keys=False`` so peer
    roles reporting different backend keys merge additively without oscillating.

    Args:
        existing_meta: Current ``Model.meta`` value.
        observed_meta: Newly observed metadata from a running instance.
        replace_context_keys: Whether to clear existing backend context keys
            when ``observed_meta`` reports one.

    Returns:
        Merged metadata dictionary.
    """
    merged = dict(existing_meta or {})
    if not observed_meta:
        return merged
    if replace_context_keys and any(
        key in observed_meta for key in BACKEND_CONTEXT_META_KEYS
    ):
        for key in BACKEND_CONTEXT_META_KEYS:
            merged.pop(key, None)
    merged.update(observed_meta)
    return merged
