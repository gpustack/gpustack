"""Which targets can carry vLLM's local extended KV cache.

Lives in ``utils`` (not in ``worker.backends``) so scheduler / policies code
can import it without dragging in worker-only dependencies such as
``gpustack_runtime.deployer`` — the same reason ``vllm_topology`` sits here.
The worker skips the connector on whatever reason this returns and the model
evaluator reports it, so the compatibility check and the running instance
cannot drift apart.
"""

from typing import Optional

from gpustack_runtime.deployer.__utils__ import compare_versions
from gpustack_runtime.detector import ManufacturerEnum, manufacturer_to_backend
from gpustack_runtime.detector.ascend import get_ascend_cann_variant

# SimpleCPUOffloadConnector supports CUDA (0.19.0+), ROCm (0.21.0+), and
# Ascend (vllm-ascend 0.21.0+, which registers its NPU-native worker under the
# same name). One 0.21.0 floor covers all three targets uniformly.
VLLM_LOCAL_KV_CACHE_MIN_VERSION = "0.21.0"

_ASCEND_IDENTIFIERS = {
    ManufacturerEnum.ASCEND.value,
    manufacturer_to_backend(ManufacturerEnum.ASCEND),
}
_SUPPORTED_IDENTIFIERS = {
    ManufacturerEnum.NVIDIA.value,
    ManufacturerEnum.AMD.value,
    ManufacturerEnum.ASCEND.value,
    manufacturer_to_backend(ManufacturerEnum.NVIDIA),
    manufacturer_to_backend(ManufacturerEnum.AMD),
    manufacturer_to_backend(ManufacturerEnum.ASCEND),
}


def is_vllm_local_kv_cache_vendor_supported(vendor: Optional[str]) -> bool:
    """Whether the accelerator vendor or runtime framework supports local KV cache."""
    return vendor in _SUPPORTED_IDENTIFIERS


def vllm_local_kv_cache_unsupported_reason(
    vendor: Optional[str],
    arch_family: Optional[str],
    backend_version: Optional[str],
) -> Optional[str]:
    """Why local extended KV cache cannot run on this vLLM target.

    ``None`` when hardware and any known engine version allow attempting the
    connector. An unknown version does not establish connector availability;
    the selected image must support the requested configuration.

    Args:
        vendor: Accelerator vendor (e.g. ``"nvidia"``, ``"amd"``, ``"ascend"``)
            or runtime framework (e.g. ``"cuda"``, ``"rocm"``, ``"cann"``).
        arch_family: SoC name of the target device, e.g. ``"Ascend910B3"``.
        backend_version: Comparable vLLM or vLLM Ascend version, or None if unknown.

    Returns:
        A user-facing reason, or None when the target is supported.
    """
    if not is_vllm_local_kv_cache_vendor_supported(vendor):
        return (
            "Extended KV cache with the vLLM backend requires NVIDIA, AMD or "
            "Ascend devices."
        )

    is_ascend_target = vendor in _ASCEND_IDENTIFIERS
    if is_ascend_target and get_ascend_cann_variant(arch_family) == "310p":
        # The runner images leave every KV offload component out of the 310P
        # build, and upstream validates the connector on A2/A3 only.
        return "Extended KV cache is not supported on Ascend 310P devices."

    supported = (
        not backend_version
        or compare_versions(backend_version, VLLM_LOCAL_KV_CACHE_MIN_VERSION) >= 0
    )

    if not supported:
        return (
            f"Extended KV cache with the vLLM backend requires vLLM "
            f"{VLLM_LOCAL_KV_CACHE_MIN_VERSION} or later, "
            f"but version {backend_version} is selected."
        )

    return None
