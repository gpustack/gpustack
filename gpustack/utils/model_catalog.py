from typing import Dict, List, Optional, Set, Tuple

from packaging.version import Version
from packaging.specifiers import SpecifierSet
from gpustack_runtime.detector import ManufacturerEnum
from gpustack_runtime.detector.ascend import get_ascend_cann_variant

from gpustack.schemas.model_sets import ModelSpec
from gpustack.schemas.workers import GPUDeviceStatus

_GPUProfile = Tuple[str, Optional[str], str]


def filter_specs_by_gpu(
    gpus: List[GPUDeviceStatus], specs: List[ModelSpec]
) -> List[ModelSpec]:
    """Filter model specs based on the GPUs available."""

    # Matched specs mapping by mode (standard, throughput, latency, etc.).
    filtered: Dict[str, ModelSpec] = {}
    gpu_profiles = _build_gpu_profiles(gpus)

    for spec in specs:
        # If already selected for this mode, skip
        if spec.mode in filtered:
            continue

        gf = spec.gpu_filters
        if gf and (gf.vendor or gf.compute_capability or gf.vendor_variant):
            wanted_vendors = (
                {v.strip().lower() for v in gf.vendor if v.strip()}
                if gf.vendor
                else None
            )
            wanted_variants = (
                {v.strip().lower() for v in gf.vendor_variant if v.strip()}
                if gf.vendor_variant
                else None
            )
            # One card must satisfy the complete filter; different cards in a
            # heterogeneous cluster cannot supply separate matching fields.
            if not any(
                _matches_gpu_profile(
                    profile,
                    wanted_vendors,
                    gf.compute_capability,
                    wanted_variants,
                )
                for profile in gpu_profiles
            ):
                continue

        filtered[spec.mode] = spec

    result = list(filtered.values())

    # Sort by conventional mode priority regardless of catalog entry order.
    ORDER = {"throughput": 0, "latency": 1, "standard": 2}
    result.sort(key=lambda spec: (ORDER.get(spec.mode, 999), spec.mode))

    return result


def _build_gpu_profiles(gpus: List[GPUDeviceStatus]) -> List[_GPUProfile]:
    """Build deduplicated (vendor, compute_capability, vendor_variant) tuples."""
    unique_devices = {
        ((gpu.vendor or "").strip().lower(), gpu.compute_capability, gpu.arch_family)
        for gpu in gpus
    }
    return [
        (vendor, cc, _resolve_vendor_variant(vendor, cc, arch_family))
        for vendor, cc, arch_family in unique_devices
    ]


def _resolve_vendor_variant(
    vendor: str, compute_capability: Optional[str], arch_family: Optional[str]
) -> str:
    """Resolve the normalized vendor variant for a device (Ascend CANN or Hygon arch)."""
    variant: Optional[str] = None
    if vendor == ManufacturerEnum.ASCEND and arch_family:
        variant = get_ascend_cann_variant(arch_family)
    elif vendor == ManufacturerEnum.HYGON:
        variant = compute_capability
    return (variant or "").strip().lower()


def _matches_gpu_profile(
    profile: _GPUProfile,
    wanted_vendors: Optional[Set[str]],
    compute_capability: Optional[str],
    wanted_variants: Optional[Set[str]],
) -> bool:
    """Check whether one GPU profile satisfies all configured filter constraints.

    A ``None`` wanted set means the field is unconstrained, while an empty set
    (e.g. from blank filter entries) rejects all devices.
    """
    vendor, gpu_cc, variant = profile

    if wanted_vendors is not None and (not vendor or vendor not in wanted_vendors):
        return False

    if compute_capability and not match_compute_capability(compute_capability, gpu_cc):
        return False

    if wanted_variants is not None and (not variant or variant not in wanted_variants):
        return False

    return True


def match_compute_capability(filter_str: Optional[str], gpu_cc: Optional[str]) -> bool:
    """Check if the GPU compute capability matches the given filter string.

    Args:
        filter_str (Optional[str]): The pip-style version specifier string.
        gpu_cc (Optional[str]): The GPU compute capability version string.

    Returns:
        bool: True if the GPU compute capability matches the filter, False otherwise.
    """
    if not filter_str:
        return True

    if not gpu_cc:
        return False

    try:
        spec_set = SpecifierSet(filter_str)
        cc_version = Version(gpu_cc)
        return cc_version in spec_set
    except Exception:
        return False
