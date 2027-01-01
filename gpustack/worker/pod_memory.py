"""Read an engine's Linux memory cgroup from the Kubernetes Worker's node."""

import math
import re
from mmap import PAGESIZE
from pathlib import Path
from typing import Union
from uuid import UUID

from gpustack_runtime.deployer import WorkloadStatus

from gpustack.utils.path_security import resolve_safe_path

_CGROUP_MOUNT = Path("/run/gpustack/host-cgroup")
_V1_UNLIMITED = (2**63 - 1) // PAGESIZE * PAGESIZE
_SYSTEMD_RUNTIME = {"containerd": "cri-containerd", "cri-o": "crio", "docker": "docker"}


def available_pod_memory(workload: WorkloadStatus) -> Union[int, float]:
    """Bytes available to the engine, or infinity if its hierarchy is unlimited.

    The Pod directory accounts for the entire Pod, including sidecars. A read
    from inside the engine alone can miss the Pod when cgroup namespaces hide
    its ancestors.

    Raises:
        ValueError: Workload identity, layout, or accounting data is unknown.
        OSError: The cgroup files cannot be read.
    """
    pod = getattr(workload, "_k_pod", None)
    if pod is None or pod.metadata.deletion_timestamp is not None:
        raise ValueError("the engine Pod is unknown or leaving")
    engine = next(
        (c for c in pod.status.container_statuses or () if c.name == "default"),
        None,
    )
    if engine is None or engine.state is None or engine.state.running is None:
        raise ValueError("the engine container is not running")
    root = _CGROUP_MOUNT
    v1 = (root / "memory" / "memory.limit_in_bytes").is_file()
    if v1:
        root /= "memory"
    elif not (root / "cgroup.controllers").is_file():
        raise ValueError("the node cgroup hierarchy is unavailable")

    root = root.resolve()
    group = _engine_cgroup(
        root, pod.metadata.uid, pod.status.qos_class, engine.container_id
    )
    limit_file = "memory.limit_in_bytes" if v1 else "memory.max"
    usage_file = "memory.usage_in_bytes" if v1 else "memory.current"
    available = math.inf
    # The v2 root has no memory.max. Host memory is checked separately.
    for directory in (group, *group.parents):
        if directory == root:
            break
        raw_limit = (directory / limit_file).read_text().strip()
        if not v1 and raw_limit == "max":
            continue
        limit = _bytes(raw_limit)
        if v1 and limit == _V1_UNLIMITED:
            continue
        used = _bytes((directory / usage_file).read_text().strip())
        available = min(available, max(0, limit - used))
    return available


def _engine_cgroup(root: Path, uid: str, qos: str, container_id: str) -> Path:
    if not uid or str(UUID(uid)) != uid:
        raise ValueError("the engine Pod UID is unknown")
    if qos not in ("Guaranteed", "Burstable", "BestEffort"):
        raise ValueError("the engine Pod QoS class is unknown")
    runtime, _, identity = (container_id or "").partition("://")
    if not re.fullmatch(r"[0-9a-f]{64}", identity) or runtime not in _SYSTEMD_RUNTIME:
        raise ValueError("the engine container ID is unknown")

    # Kubernetes names its cgroups by Pod UID with both supported drivers.
    cgroupfs = root / "kubepods"
    systemd = root / "kubepods.slice"
    prefix = "kubepods"
    if qos != "Guaranteed":
        cgroupfs /= qos.lower()
        prefix += f"-{qos.lower()}"
        systemd /= f"{prefix}.slice"
    systemd /= f"{prefix}-pod{uid.replace('-', '_')}.slice"
    for candidate in (
        systemd / f"{_SYSTEMD_RUNTIME[runtime]}-{identity}.scope",
        cgroupfs / f"pod{uid}" / identity,
    ):
        if resolve_safe_path(candidate, root) != candidate:
            raise ValueError("the engine cgroup is not at its expected path")
        if candidate.is_dir():
            return candidate
    raise ValueError("the engine cgroup is unavailable")


def _bytes(value: str) -> int:
    if not value.isascii() or not value.isdecimal():
        raise ValueError("invalid cgroup memory value")
    return int(value)
