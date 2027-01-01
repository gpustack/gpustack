"""Inference backend platform support and version resolution.

Test classes are organized by backend, not by platform: the platform a
run targets comes from gpu.type (--gpu-type / E2E_GPU_TYPE / config.yaml),
which accepts a comma-separated mix (e.g. "nvidia,ascend") for clusters
with heterogeneous GPUs. This module maps the configured GPU types to
platforms, declares which platforms each inference backend supports so
unsupported combinations are skipped at collection time, and resolves the
backend version configured for the current platforms.
"""

from typing import Dict, FrozenSet, List, Optional

from e2e.utils.config import E2EConfig

# Maps gpu.type to the platform prefix used in models.backend_versions
# keys. New platforms extend both this map and the config keys, e.g. a
# "musa" gpu.type would look up musa_vLLM.
GPU_TYPE_TO_PLATFORM = {
    "nvidia": "cuda",
    "amd": "rocm",
    "ascend": "cann",
}

# Platforms each inference backend can run on. Tests marked for a backend
# are skipped at collection time when the configured platform is not
# listed here.
BACKEND_PLATFORMS: Dict[str, FrozenSet[str]] = {
    "vLLM": frozenset({"cuda", "rocm", "cann"}),
    # SGLang has no working ROCm build in the e2e environments.
    "SGLang": frozenset({"cuda", "cann"}),
    "MindIE": frozenset({"cann"}),
}

# Maps a pytest marker to the backend it selects. The collection hook in
# e2e/conftest.py uses it together with BACKEND_PLATFORMS to skip backends
# the configured platform does not support.
MARKER_TO_BACKEND = {
    "vllm": "vLLM",
    "sglang": "SGLang",
    "mindie": "MindIE",
}


def parse_gpu_types(gpu_type: str) -> List[str]:
    """Configured gpu.type as a list of lowercase entries.

    A single value yields a one-element list; a comma-separated mix
    (e.g. "nvidia,ascend") yields every entry, for clusters with
    heterogeneous GPUs.
    """
    return [t.strip().lower() for t in gpu_type.split(",") if t.strip()]


def platform_for_gpu_type(gpu_type: str) -> Optional[str]:
    """Platform prefix for a single gpu type, None when unmapped."""
    return GPU_TYPE_TO_PLATFORM.get(gpu_type.lower())


def platforms_for_gpu_types(gpu_type: str) -> List[str]:
    """Platform prefixes for the configured gpu types.

    Unmapped types (e.g. "cpu") are dropped, so an empty result restricts
    nothing. Duplicate platforms are collapsed, order preserved.
    """
    return list(
        dict.fromkeys(
            p
            for p in (platform_for_gpu_type(t) for t in parse_gpu_types(gpu_type))
            if p
        )
    )


def is_cpu_only(gpu_type: str) -> bool:
    """Whether the configured gpu types are exactly CPU (no GPU runtime)."""
    return parse_gpu_types(gpu_type) == ["cpu"]


def backend_supported(backend: str, platform: Optional[str]) -> bool:
    """Whether a backend can run on the given platform.

    An unmapped platform (None, e.g. gpu.type "cpu") restricts nothing.
    """
    if platform is None:
        return True
    return platform in BACKEND_PLATFORMS.get(backend, frozenset())


def backend_supported_on_any(backend: str, platforms: List[str]) -> bool:
    """Whether a backend can run on at least one of the given platforms.

    An empty platform list (e.g. gpu.type "cpu") restricts nothing.
    """
    if not platforms:
        return True
    return any(backend_supported(backend, platform) for platform in platforms)


def resolve_backend_version(e2e_config: E2EConfig, backend: str) -> Optional[str]:
    """Configured version for a backend, or None for the server default.

    Looks up "<platform>_<backend>" for each configured platform in gpu.type
    order (the platforms come from the configured gpu types), then falls back
    to the plain backend name, so an unqualified entry applies to every
    platform.

    Args:
        e2e_config: E2E configuration holding models.backend_versions.
        backend: Backend name, e.g. "vLLM".

    Returns:
        The configured version string, or None when no entry matches.
    """
    if e2e_config.target.engine:
        from .targets import engine_target

        target = engine_target(e2e_config)
        if target.engine.lower() != backend.lower():
            return None
        return target.engine_version

    versions = e2e_config.models.backend_versions
    for platform in platforms_for_gpu_types(e2e_config.gpu.type):
        version = versions.get(f"{platform}_{backend}")
        if version:
            return version
    return versions.get(backend) or None
