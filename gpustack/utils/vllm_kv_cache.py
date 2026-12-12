"""Which targets can carry vLLM's local extended KV cache.

Lives in ``utils`` (not in ``worker.backends``) so scheduler / policies code
can import it without dragging in worker-only dependencies such as
``gpustack_runtime.deployer`` — the same reason ``vllm_topology`` sits here.
The worker skips the connector on whatever reason this returns and the model
evaluator reports it, so the compatibility check and the running instance
cannot drift apart.
"""

from typing import List, Mapping, Optional, Sequence, Tuple

from gpustack_runtime.deployer.__utils__ import compare_versions
from gpustack_runtime.detector import ManufacturerEnum, manufacturer_to_backend
from gpustack_runtime.detector.ascend import get_ascend_cann_variant

from gpustack.utils.command import _FALSY_VALUES, _iter_param_pairs
from gpustack.utils.gpu import make_gpu_id
from gpustack.utils.gpu_config import get_gpu_labels, is_gpu_in_maintenance
from gpustack.utils.version import pick_runtime_version
from gpustack.utils.vllm_topology import (
    normalize_vllm_parameters,
    parse_user_parallelism,
)

# vllm-ascend registers its NPU-native worker under SimpleCPUOffloadConnector
# from 0.21.0 onward.
ASCEND_LOCAL_KV_CACHE_MIN_VERSION = "0.21.0"

# Upstream CUDA/ROCm SimpleCPUOffloadConnector carries the cross-stream sync
# fix (vLLM #46278), eager-mode BlockPool registration/flush fix (vLLM #53532),
# and uneven pipeline-stage block-count alignment (vLLM #52921) from vLLM
# 0.33.0 onward. Earlier CUDA/ROCm releases continue to use LMCacheConnectorV1
# for backward compatibility.
VLLM_SIMPLE_CPU_OFFLOAD_MIN_VERSION = "0.33.0"

# Uneven pipeline stages can allocate different CPU offload block counts on
# vLLM < 0.33.0 and trigger out-of-bounds KV copies; worker block-count
# alignment landed in vLLM 0.33.0 (vLLM #52921).
VLLM_SIMPLE_CPU_OFFLOAD_PP_MIN_VERSION = "0.33.0"

_ASCEND_IDENTIFIERS = {
    ManufacturerEnum.ASCEND.value,
    manufacturer_to_backend(ManufacturerEnum.ASCEND),
}
_VENDOR_TO_RUNNER_BACKEND = {
    ManufacturerEnum.NVIDIA.value: manufacturer_to_backend(ManufacturerEnum.NVIDIA),
    ManufacturerEnum.AMD.value: manufacturer_to_backend(ManufacturerEnum.AMD),
    ManufacturerEnum.ASCEND.value: manufacturer_to_backend(ManufacturerEnum.ASCEND),
    manufacturer_to_backend(ManufacturerEnum.NVIDIA): manufacturer_to_backend(
        ManufacturerEnum.NVIDIA
    ),
    manufacturer_to_backend(ManufacturerEnum.AMD): manufacturer_to_backend(
        ManufacturerEnum.AMD
    ),
    manufacturer_to_backend(ManufacturerEnum.ASCEND): manufacturer_to_backend(
        ManufacturerEnum.ASCEND
    ),
}
_SUPPORTED_IDENTIFIERS = set(_VENDOR_TO_RUNNER_BACKEND)


def is_vllm_local_kv_cache_vendor_supported(vendor: Optional[str]) -> bool:
    """Whether the accelerator vendor or runtime framework supports local KV cache."""
    return vendor in _SUPPORTED_IDENTIFIERS


def uses_vllm_simple_cpu_offload_connector(
    vendor: Optional[str],
    backend_version: Optional[str],
) -> bool:
    """Whether local extended KV cache uses SimpleCPUOffloadConnector on this target.

    Ascend always uses ``SimpleCPUOffloadConnector``. NVIDIA and AMD use it
    from vLLM ``0.33.0`` onward (and when the engine version is unknown, such as
    custom images), while keeping ``LMCacheConnectorV1`` for older releases.
    """
    if not is_vllm_local_kv_cache_vendor_supported(vendor):
        return False
    if vendor in _ASCEND_IDENTIFIERS:
        return True
    if not backend_version:
        return True
    return compare_versions(backend_version, VLLM_SIMPLE_CPU_OFFLOAD_MIN_VERSION) >= 0


def _combine_vllm_argv(
    backend_parameters: Optional[Sequence[str]],
    extra_arguments: Optional[Sequence[str]] = None,
) -> List[str]:
    """Combine command arguments and user backend parameters in final argv order.

    ``extra_arguments`` (entrypoint / run_command / generated startup flags) come
    first and are already tokenized; user ``backend_parameters`` follow and may
    contain shell-like strings. Placing user parameters last matches vLLM's
    argparse last-wins order.
    """
    combined: List[str] = []
    if extra_arguments:
        combined.extend(
            normalize_vllm_parameters(list(extra_arguments), tokenized=True)
        )
    if backend_parameters:
        combined.extend(
            normalize_vllm_parameters(list(backend_parameters), tokenized=False)
        )
    return combined


def is_vllm_prefix_caching_disabled(
    backend_parameters: Optional[Sequence[str]],
    extra_arguments: Optional[Sequence[str]] = None,
) -> bool:
    """Whether vLLM startup args explicitly disable prefix caching.

    vLLM V1 enables prefix caching by default, so an absent flag means enabled.
    Follows argparse last-wins semantics across ``--enable-prefix-caching`` and
    ``--no-enable-prefix-caching`` in final argv order.
    """
    params = _combine_vllm_argv(backend_parameters, extra_arguments)
    if not params:
        return False
    disabled = False
    for key, value in _iter_param_pairs(params, tokenized=True):
        if key == "no-enable-prefix-caching":
            disabled = value is None or value.lower() not in _FALSY_VALUES
        elif key == "enable-prefix-caching":
            disabled = value is not None and value.lower() in _FALSY_VALUES
    return disabled


def has_vllm_pipeline_parallel(
    backend_parameters: Optional[Sequence[str]],
    extra_arguments: Optional[Sequence[str]] = None,
) -> bool:
    """Whether pipeline parallelism (``pp > 1``) is enabled in the vLLM args."""
    combined = _combine_vllm_argv(backend_parameters, extra_arguments)
    if not combined:
        return False
    pp = parse_user_parallelism(combined, last_wins=True, tokenized=True).pp
    return pp is not None and pp > 1


def worker_platform_arch(worker) -> Optional[str]:
    labels = getattr(worker, "labels", None) or {}
    os_name = labels.get("os")
    arch = labels.get("arch")
    if os_name and arch:
        return f"{os_name}/{arch}"
    return None


def candidate_gpu_targets(
    gpu_selector,
    workers: Sequence,
    *,
    worker_selector: Optional[Mapping[str, str]] = None,
) -> List[Tuple]:
    """Return ``(worker, gpu)`` pairs narrowed by ``worker_selector`` and
    ``gpu_selector`` if set."""
    selected = (
        set(getattr(gpu_selector, "gpu_ids", None) or []) if gpu_selector else set()
    )
    label_selector = (
        getattr(gpu_selector, "label_selector", None) if gpu_selector else None
    )

    targets: List[Tuple] = []
    for worker in workers:
        if worker_selector:
            labels = getattr(worker, "labels", None) or {}
            if any(
                k not in labels or labels[k] != v for k, v in worker_selector.items()
            ):
                continue
        if not worker.status or not worker.status.gpu_devices:
            continue
        for gpu in worker.status.gpu_devices:
            if is_gpu_in_maintenance(worker, gpu):
                continue
            if (
                selected
                and make_gpu_id(worker.name, gpu.type, gpu.index) not in selected
            ):
                continue
            if label_selector:
                gpu_labels = get_gpu_labels(worker, gpu)
                if any(
                    k not in gpu_labels or gpu_labels[k] != v
                    for k, v in label_selector.items()
                ):
                    continue
            targets.append((worker, gpu))
    return targets


def resolve_auto_vllm_version(
    vendor: Optional[str],
    arch_family: Optional[str],
    runtime_version: Optional[str],
    platform_arch: Optional[str] = None,
    runner_overrides: Optional[List] = None,
) -> Optional[str]:
    """Resolve the vLLM service version ``Auto`` selects for a candidate device.

    Matches the runner-lookup and runtime-matching rules in
    ``InferenceServer._resolve_image`` so admission and pre-deploy evaluation
    enforce the same version floors as the worker. When ``runtime_version`` is
    missing, falls back to the single available runner or newest runtime via
    ``pick_runtime_version``.
    """
    backend = _VENDOR_TO_RUNNER_BACKEND.get(vendor)
    if not backend:
        return None

    backend_variant = None
    if backend == manufacturer_to_backend(ManufacturerEnum.ASCEND):
        backend_variant = (
            get_ascend_cann_variant(arch_family) if arch_family else None
        ) or "910b"

    from gpustack.schemas.runner_source import merged_backend_runners

    runners = merged_backend_runners(
        list(runner_overrides or []),
        backend=backend,
        backend_variant=backend_variant,
        service="vllm",
        service_version=None,
        platform=platform_arch,
        with_deprecated=False,
    )
    if not runners or not runners[0].versions:
        return None

    versioned = runners[0].versions
    if len(versioned) == 1:
        picked_runner = versioned[0]
    else:
        picked_runtime = pick_runtime_version(
            [candidate.version for candidate in versioned],
            runtime_version,
        )
        picked_runner = next(
            (c for c in versioned if c.version == picked_runtime),
            None,
        )
        if picked_runner is None:
            return None

    try:
        return picked_runner.variants[0].services[0].versions[0].version
    except (IndexError, AttributeError):
        return None


def resolve_vllm_target_version(
    backend: Optional[str],
    backend_version: Optional[str],
    image_name: Optional[str],
    worker,
    gpu,
    runner_overrides: Optional[List] = None,
) -> Optional[str]:
    """Resolve the effective vLLM version for a candidate ``(worker, gpu)``."""
    if backend_version:
        return backend_version
    if image_name or backend != "vLLM":
        return None
    return resolve_auto_vllm_version(
        gpu.vendor,
        gpu.arch_family,
        getattr(gpu, "runtime_version", None),
        platform_arch=worker_platform_arch(worker),
        runner_overrides=runner_overrides,
    )


def vllm_local_kv_cache_unsupported_reason(
    vendor: Optional[str],
    arch_family: Optional[str],
    backend_version: Optional[str],
    *,
    pipeline_parallel: bool = False,
    prefix_caching_disabled: bool = False,
    advisory_version_floor: bool = False,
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
        pipeline_parallel: Whether pipeline parallelism (``pp > 1``) is enabled.
        prefix_caching_disabled: Whether prefix caching is explicitly disabled.
        advisory_version_floor: When True (PD mode), treat the general Ascend
            version floor as advisory while still enforcing hardware limits,
            prefix-caching conflicts, and known unsafe PP version bounds.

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

    if not uses_vllm_simple_cpu_offload_connector(vendor, backend_version):
        return None

    if prefix_caching_disabled:
        return (
            "Local extended KV cache with vLLM requires prefix caching to be "
            "enabled; remove '--no-enable-prefix-caching'."
        )

    if backend_version:
        if (
            pipeline_parallel
            and compare_versions(
                backend_version, VLLM_SIMPLE_CPU_OFFLOAD_PP_MIN_VERSION
            )
            < 0
        ):
            return (
                f"Local extended KV cache with vLLM pipeline parallelism "
                f"requires vLLM {VLLM_SIMPLE_CPU_OFFLOAD_PP_MIN_VERSION} or "
                f"later, but version {backend_version} is selected."
            )
        if (
            not advisory_version_floor
            and is_ascend_target
            and compare_versions(backend_version, ASCEND_LOCAL_KV_CACHE_MIN_VERSION) < 0
        ):
            return (
                f"Extended KV cache with the vLLM backend requires vLLM "
                f"{ASCEND_LOCAL_KV_CACHE_MIN_VERSION} or later, "
                f"but version {backend_version} is selected."
            )

    return None
