"""Physical checks on GPUs that one deployment gets after another.

A container that is gone says nothing about its GPU: the driver may still be
taking memory back, or something this Worker does not know may use it. Where a
claim names its GPUs by UUID, the Worker therefore looks at the devices
themselves before it loads a model and before it reports that one has left.
What cannot be read counts as in use.
"""

import logging
import time
from typing import Callable, Dict, NamedTuple, Optional, Sequence

from gpustack.schemas.models import GPU_MEMORY_NOT_RELEASED, ComputedResourceClaim
from gpustack.utils.gpu_driver_memory import (
    driver_memory,
    least_driver_memory,
    memory_to_load,
)

logger = logging.getLogger(__name__)

_MIB = 1024**2
_POLL_SECONDS = 0.2


class GPUMemory(NamedTuple):
    uuid: str
    total: int
    """In bytes, 0 where the driver does not tell."""
    free: Optional[int]
    driver: int = 0
    """The most the driver may keep for itself. It counts against an engine that is
    to load: whether that has room must not be told too well."""
    used: Optional[int] = None
    """In bytes, with what the driver keeps. None where it does not tell."""
    least_driver: int = 0
    """What the driver keeps in any case. It is taken off what engines are said to
    hold: taking off the most would leave them with too little, or with nothing."""


def detect_gpu_memory() -> Dict[int, GPUMemory]:
    """The GPUs of this Worker by the index that replicas are placed by.

    Whatever is decided about an engine by the memory of its GPUs is read here. What
    keeps the GPUs from being read is raised.
    """
    from gpustack.detectors.runtime.runtime import detect_runtime_devices

    return {
        device.index: GPUMemory(
            uuid=device.uuid,
            total=int((device.memory or 0) * _MIB),
            free=(
                max(0, int((device.memory - device.memory_used) * _MIB))
                if device.memory and device.memory_used is not None
                else None
            ),
            driver=driver_memory(device.manufacturer, int((device.memory or 0) * _MIB)),
            used=(
                int(device.memory_used * _MIB)
                if device.memory_used is not None
                else None
            ),
            least_driver=least_driver_memory(
                device.manufacturer, int((device.memory or 0) * _MIB)
            ),
        )
        for device in detect_runtime_devices()
    }


def read_gpu_memory() -> Optional[Dict[int, GPUMemory]]:
    """The same, None if they cannot be read."""
    try:
        return detect_gpu_memory() or None
    except Exception as e:
        logger.warning("Cannot read GPU memory: %s", e)
        return None


def _identity_obstacle(
    index: int, expected: Optional[str], device: Optional[GPUMemory]
) -> Optional[str]:
    observed = device.uuid if device else None
    if not expected or not observed or observed != expected:
        return (
            f"GPU {index} is not the one the replica was placed on: expected "
            f"{expected or 'unknown'}, found {observed or 'none'}."
        )
    return None


def placement_obstacle(
    claim: Optional[ComputedResourceClaim], indexes: Sequence[int]
) -> Optional[str]:
    """Verify exact devices before launching an engine without an operator pin."""
    if not indexes:
        return "The replica has no selected pool GPUs."
    devices = read_gpu_memory()
    if devices is None:
        return "The GPUs of the Worker cannot be read."
    uuids = (claim.gpu_uuids if claim else None) or {}
    for index in indexes:
        if obstacle := _identity_obstacle(index, uuids.get(index), devices.get(index)):
            return obstacle
    return None


def loading_obstacle(claim: Optional[ComputedResourceClaim]) -> Optional[str]:
    """Why a model must not be loaded onto the GPUs of its claim, None if it may.

    It begins with ``GPU_MEMORY_NOT_RELEASED`` where only the memory in use is in
    the way, so the Server can tell that from a model that does not start.
    """
    if claim is None or not claim.gpu_uuids:
        return None
    devices = read_gpu_memory()
    if devices is None:
        return "The GPUs of the Worker cannot be read."
    for index, uuid in claim.gpu_uuids.items():
        device = devices.get(index)
        if obstacle := _identity_obstacle(index, uuid, device):
            return obstacle
        if obstacle := _shortage(index, device, claim):
            return f"{GPU_MEMORY_NOT_RELEASED}: {obstacle}"
    return None


def release_obstacle(claim: Optional[ComputedResourceClaim]) -> Optional[str]:
    """Why the GPUs of a replica that ended are not free yet, None if they are."""
    if claim is None or not claim.gpu_uuids:
        return None
    devices = read_gpu_memory()
    if devices is None:
        return "The GPUs of the Worker cannot be read."
    present = {device.uuid: (index, device) for index, device in devices.items()}
    for claimed, uuid in claim.gpu_uuids.items():
        if uuid not in present:
            # Nothing is held on a GPU that is gone, and nothing gets loaded
            # onto another one in its place.
            continue
        index, device = present[uuid]
        if obstacle := _shortage(index, device, claim, claimed):
            return obstacle
    return None


def wait_until_clear(
    obstacle_of: Callable[[Optional[ComputedResourceClaim]], Optional[str]],
    claim: Optional[ComputedResourceClaim],
    seconds: float,
) -> Optional[str]:
    """Give the driver a moment to take memory back.

    Args:
        obstacle_of: ``loading_obstacle`` or ``release_obstacle``.

    Returns:
        What is still in the way after that time, None if nothing is.
    """
    until = time.monotonic() + seconds
    while (obstacle := obstacle_of(claim)) and time.monotonic() < until:
        time.sleep(_POLL_SECONDS)
    return obstacle


def _shortage(
    index: int,
    device: GPUMemory,
    claim: ComputedResourceClaim,
    claimed: Optional[int] = None,
) -> Optional[str]:
    if device.free is None:
        return f"The memory in use on GPU {index} is not known."
    vram = (claim.vram or {}).get(index if claimed is None else claimed, 0)
    needed = memory_to_load(vram, device.total, device.driver)
    if device.free >= needed:
        return None
    return (
        f"GPU {index} has {device.free // _MIB} MiB free, less than the "
        f"{needed // _MIB} MiB claimed."
    )
