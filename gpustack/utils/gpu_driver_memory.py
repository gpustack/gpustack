"""Memory in use on a GPU that nobody runs anything on.

Most drivers keep next to nothing. That of Ascend keeps some GB of the HBM of
every NPU, 3397 to 3449 of 65536 MiB on a 910B2, and reports them as used. Only
the 910B2 was measured; what is assumed of other NPUs is an estimate.
"""

from typing import Optional

from gpustack_runtime.detector import ManufacturerEnum

_GIB = 1024**3
_LARGE_NPU = 32 * _GIB
_ON_LARGE_NPU = 4 * _GIB
_SHARE_OF_SMALL_NPU = 0.08
# The size of the 910B2 as its driver reports it is 64 GiB. This is the least that
# was measured there.
_MEASURED_NPU = 60 * _GIB
_LEAST_ON_MEASURED_NPU = 3397 * 1024**2
# A driver keeps a little for itself, so a claim on all of a GPU cannot be met to the
# last byte.
_WHOLE_GPU_RATIO = 0.95


def driver_memory(vendor: Optional[str], total: int) -> int:
    """The most a driver keeps for itself on a GPU, in bytes.

    0 where it is too little to matter.

    Args:
        total: The memory of the GPU in bytes.
    """
    if vendor != ManufacturerEnum.ASCEND.value:
        return 0
    if total >= _LARGE_NPU:
        return _ON_LARGE_NPU
    return int(total * _SHARE_OF_SMALL_NPU)


def least_driver_memory(vendor: Optional[str], total: int) -> int:
    """What a driver keeps for itself on a GPU in any case, in bytes.

    To be taken off what is in use, where the rest is put down to engines. The most
    it may keep would leave them with too little, or with nothing.

    Args:
        total: The memory of the GPU in bytes.
    """
    if vendor == ManufacturerEnum.ASCEND.value and total >= _MEASURED_NPU:
        return _LEAST_ON_MEASURED_NPU
    return driver_memory(vendor, total)


def memory_to_load(claimed: int, total: int, driver: int) -> int:
    """How much has to be free on a GPU before a model is loaded there, in bytes.

    Worker and Server have to agree on it: a replica that is placed where its Worker
    finds less is refused.

    Args:
        claimed: What the replica claims on the GPU.
        total: The memory of the GPU.
        driver: What its driver may keep, see ``driver_memory``.
    """
    return min(claimed, int(total * _WHOLE_GPU_RATIO), max(0, total - driver))
