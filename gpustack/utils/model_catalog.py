from typing import Dict, List, Optional

from packaging.version import Version
from packaging.specifiers import SpecifierSet
from gpustack_runtime.detector import ManufacturerEnum
from gpustack_runtime.detector.ascend import get_ascend_cann_variant

from gpustack.schemas.model_sets import ModelSpec
from gpustack.schemas.gpu_filters import GPUFilters
from gpustack.schemas.workers import GPUDeviceStatus


def filter_specs_by_gpu(
    gpus: List[GPUDeviceStatus], specs: List[ModelSpec]
) -> List[ModelSpec]:
    """Filter model specs based on the GPUs available."""

    # Matched specs mapping by mode (standard, throughput, latency, etc.).
    filtered: Dict[str, ModelSpec] = {}

    for spec in specs:
        # If already selected for this mode, skip
        if spec.mode in filtered:
            continue

        gf = spec.gpu_filters
        if gf and (gf.vendor or gf.compute_capability or gf.vendor_variant):
            # One card must satisfy the complete filter; different cards in a
            # heterogeneous cluster cannot supply separate matching fields.
            if not any(_matches_gpu_filters(gpu, gf) for gpu in gpus):
                continue

        filtered[spec.mode] = spec

    result = list(filtered.values())

    # Sort by conventional mode priority regardless of catalog entry order.
    ORDER = {"throughput": 0, "latency": 1, "standard": 2}
    result.sort(key=lambda spec: (ORDER.get(spec.mode, 999), spec.mode))

    return result


def _matches_gpu_filters(gpu: GPUDeviceStatus, filters: GPUFilters) -> bool:
    vendor = (gpu.vendor or "").lower()
    if filters.vendor and vendor not in {v.lower() for v in filters.vendor}:
        return False

    if filters.compute_capability and not match_compute_capability(
        filters.compute_capability, gpu.compute_capability
    ):
        return False

    if filters.vendor_variant:
        variant = None
        if vendor == ManufacturerEnum.ASCEND and gpu.arch_family:
            variant = get_ascend_cann_variant(gpu.arch_family)
        elif vendor == ManufacturerEnum.HYGON:
            variant = gpu.compute_capability

        wanted = {v.strip().lower() for v in filters.vendor_variant}
        if not variant or variant.strip().lower() not in wanted:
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
