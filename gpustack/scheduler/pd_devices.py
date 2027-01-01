"""Device placement constraints for disaggregated inference."""

from typing import Iterable, List, Mapping, Optional, Set, Tuple, Union

from gpustack.policies.base import ModelInstanceScheduleCandidate
from gpustack.scheduler.offer_slot import _stand_in_for
from gpustack.schemas.model_sets import ModelSpec
from gpustack.schemas.models import Model, ModelInstance, PDModeEnum, RoleNameEnum
from gpustack.schemas.workers import Worker
from gpustack.utils.gpu import copy_worker_with_gpu_devices

_PEER = {
    RoleNameEnum.PREFILL: RoleNameEnum.DECODE,
    RoleNameEnum.DECODE: RoleNameEnum.PREFILL,
}
MOONCAKE_SEPARATION = (
    "Ascend Mooncake requires prefill and decode to use different NPUs."
)


def exclusive_peer(
    model: Union[Model, ModelSpec], role: Optional[str]
) -> Optional[str]:
    """Return the role that must use distinct devices, if any."""
    pd = getattr(model, "disaggregation", None)
    if getattr(pd, "mode", None) == PDModeEnum.VLLM_ASCEND_MOONCAKE:
        return _PEER.get(role)
    return None


def peer_devices(
    model: Union[Model, ModelSpec], role: Optional[str], siblings: Iterable[object]
) -> Set[Tuple[int, int]]:
    """Find NPUs on the other end of this group's Mooncake transfers."""
    peer = exclusive_peer(model, role)
    if peer is None:
        return set()

    blocked = set()
    for sibling in siblings:
        if getattr(sibling, "deleted_at", None) is not None:
            continue
        if (
            getattr(sibling, "placement_role", None) or getattr(sibling, "role", None)
        ) != peer:
            continue
        blocked.update(_devices(sibling))
    return blocked


def _devices(instance):
    servers = getattr(instance, "distributed_servers", None)
    return {
        (binding.worker_id, idx)
        for binding in (
            instance,
            *(getattr(servers, "subordinate_workers", None) or []),
        )
        if binding.worker_id is not None
        for idx in binding.gpu_indexes or []
    }


def exclude_peer_devices(
    workers: Iterable[Worker], blocked: Set[Tuple[int, int]]
) -> Tuple[List[Worker], List[str]]:
    """Explain the P2P constraint only when it removes a candidate NPU."""
    result = []
    removed = False
    for worker in workers:
        devices = (worker.status and worker.status.gpu_devices) or []
        available = [
            d
            for d in devices
            if (worker.id, d.index) not in blocked
            or (d.vendor or "").lower() != "ascend"
        ]
        if len(available) == len(devices):
            result.append(worker)
            continue
        removed = True
        if available:
            result.append(copy_worker_with_gpu_devices(worker, available))
    return result, [MOONCAKE_SEPARATION] if removed else []


def conflicts_after_lock(
    model: Model,
    rows: Mapping[int, ModelInstance],
    candidates: Mapping[int, ModelInstanceScheduleCandidate],
) -> bool:
    """A concurrent scale-out can bind the peer after candidate selection."""
    if (
        getattr(getattr(model, "disaggregation", None), "mode", None)
        != PDModeEnum.VLLM_ASCEND_MOONCAKE
    ):
        return False
    # Check each new placement against retained rows and earlier candidates.
    placed: dict[str, List[object]] = {}
    for instance_id, candidate in candidates.items():
        row = rows.get(instance_id)
        group = getattr(row, "group_id", None)
        role = getattr(row, "role", None)
        if group is None or role not in _PEER:
            continue
        if group not in placed:
            placed[group] = [
                other
                for key, other in rows.items()
                if key not in candidates and getattr(other, "group_id", None) == group
            ]
        binding = _stand_in_for(candidate, role=role)
        if peer_devices(model, role, placed[group]) & _devices(binding):
            return True
        placed[group].append(binding)
    return False
