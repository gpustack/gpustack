"""Explain which GPUs existing allocations rule out for a deployment."""

from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Set, Tuple

from gpustack.policies.resource_view import ResourceView
from gpustack.policies.utils import group_workers_by_gpu_type
from gpustack.schemas.models import ModelInstance
from gpustack.schemas.principals import platform_principal_id
from gpustack.schemas.workers import Worker
from gpustack.utils.unit import byte_to_gib

# Bound the length of a message that is stored on the instance row.
_MAX_BLOCKED_GPUS_SHOWN = 3
_MAX_HOLDERS_SHOWN = 3

# Worker id, GPU type and GPU index.
GPUKey = Tuple[int, Optional[str], int]


@dataclass(frozen=True)
class BlockedGPU:
    """A GPU without enough allocatable VRAM for the required fraction.

    ``own_holders`` maps the ID of each instance with the deployment's owner to
    its name and the bytes it holds here. ``visible`` is False on a worker of
    another owner, whose capacity and other tenants must not be described.
    """

    worker_name: str
    index: int
    available: int
    total: int
    visible: bool
    own_holders: Mapping[int, Tuple[str, int]] = field(default_factory=dict)
    other_holder_count: int = 0
    other_holder_vram: int = 0

    def describe(self) -> str:
        text = (
            f"worker {self.worker_name} GPU {self.index} has "
            f"{byte_to_gib(self.available):.2f} of {byte_to_gib(self.total):.2f} GiB "
            f"allocatable ({self.available / self.total:.1%})"
        )
        holders, hidden = _list_holders(self.own_holders)
        other_count = self.other_holder_count + len(hidden)
        if other_count:
            other_vram = self.other_holder_vram + sum(hidden)
            label = "other instance" if holders else "instance"
            holders.append(
                f"{other_count} {label}{'s' if other_count > 1 else ''} "
                f"({byte_to_gib(other_vram):.2f} GiB)"
            )
        return f"{text}, allocated to {', '.join(holders)}" if holders else text


def _list_holders(
    holders: Mapping[int, Tuple[str, int]],
) -> Tuple[List[str], List[int]]:
    """Return the largest holders as text and the bytes held by each of the rest."""
    ranked = sorted(holders.values(), key=lambda holder: holder[1], reverse=True)
    shown = [
        f"{name} ({byte_to_gib(vram):.2f} GiB)"
        for name, vram in ranked[:_MAX_HOLDERS_SHOWN]
    ]
    return shown, [vram for _, vram in ranked[_MAX_HOLDERS_SHOWN:]]


@dataclass
class BlockedGPUs:
    """The GPUs checked for one deployment and the ones that are blocked.

    Keyed by GPU, so reports from overlapping sets of workers can be merged
    without counting a GPU twice.
    """

    checked: Set[GPUKey] = field(default_factory=set)
    blocked: Dict[GPUKey, BlockedGPU] = field(default_factory=dict)

    def merge(self, other: "BlockedGPUs") -> None:
        self.checked |= other.checked
        self.blocked.update(other.blocked)

    def message(self) -> Optional[str]:
        """Render one line, or None when no GPU is blocked."""
        if not self.blocked:
            return None
        text = (
            f"{len(self.blocked)}/{len(self.checked)} of GPUs do not have enough "
            "allocatable VRAM to meet the VRAM utilization ratio"
        )
        visible = sorted(
            (gpu for gpu in self.blocked.values() if gpu.visible),
            key=lambda gpu: gpu.available / gpu.total,
            reverse=True,
        )
        if visible:
            details = [gpu.describe() for gpu in visible[:_MAX_BLOCKED_GPUS_SHOWN]]
            if len(self.blocked) > len(details):
                details.append(f"and {len(self.blocked) - len(details)} more")
            return f"{text}: {'; '.join(details)}."

        own: Dict[int, Tuple[str, int]] = {}
        for gpu in self.blocked.values():
            for instance_id, (name, vram) in gpu.own_holders.items():
                own[instance_id] = (name, own.get(instance_id, (name, 0))[1] + vram)
        holders, hidden = _list_holders(own)
        if hidden:
            holders.append(f"and {len(hidden)} more")
        if holders:
            text += f". Your instances holding VRAM on them: {', '.join(holders)}"
        return f"{text}."


def find_blocked_gpus(
    workers: List[Worker],
    resource_view: ResourceView,
    gpu_memory_utilization: Mapping[str, float],
    owner_principal_id: Optional[int],
    selected_gpus: Optional[Mapping[str, Mapping[str, List[int]]]] = None,
    *,
    fractions_by_capacity: Optional[Mapping[str, Mapping[int, float]]] = None,
) -> BlockedGPUs:
    """Find the GPUs with less VRAM left than an engine reserves on a card.

    An engine that takes a fraction of the whole card cannot use such a GPU,
    even if the card is idle. Only persisted instances count: members a group
    solve has tentatively placed are part of the deployment being explained.

    Args:
        workers: The workers under evaluation.
        resource_view: The allocations of this scheduling pass.
        gpu_memory_utilization: Required fraction by GPU type, "*" for all types.
        owner_principal_id: The deployment's owner. None is the platform.
        selected_gpus: Manually selected GPU indexes by GPU type and worker name.
        fractions_by_capacity: Per-device defaults when capacities differ within a type.
    """
    result = BlockedGPUs()
    if not any(gpu_memory_utilization.values()):
        return result

    view = resource_view.persisted()
    owner = owner_principal_id or platform_principal_id()
    for gpu_type, typed_workers in group_workers_by_gpu_type(workers).items():
        utilization = gpu_memory_utilization.get(
            gpu_type, gpu_memory_utilization.get("*", 0)
        )
        if not utilization:
            continue
        by_size = (fractions_by_capacity or {}).get(gpu_type, {})
        for worker in typed_workers:
            selected = (selected_gpus or {}).get(gpu_type, {}).get(worker.name, [])
            allocatable = view.allocatable(worker, gpu_type).vram
            blocked = []
            for gpu in getattr(worker.status, "gpu_devices", None) or []:
                if not gpu.memory or not gpu.memory.total:
                    continue
                if selected_gpus and gpu.index not in selected:
                    continue
                result.checked.add((worker.id, gpu_type, gpu.index))
                fraction = by_size.get(gpu.memory.total, utilization)
                if allocatable.get(gpu.index, 0) < int(gpu.memory.total * fraction):
                    blocked.append(gpu)
            if not blocked:
                continue

            holders = view.vram_holders(worker.id, gpu_type)
            visible = (worker.owner_principal_id or platform_principal_id()) == owner
            for gpu in blocked:
                result.blocked[(worker.id, gpu_type, gpu.index)] = _blocked_gpu(
                    worker.name,
                    gpu.index,
                    allocatable.get(gpu.index, 0),
                    gpu.memory.total,
                    visible,
                    holders.get(gpu.index, []),
                    owner,
                )
    return result


def _blocked_gpu(
    worker_name: str,
    index: int,
    available: int,
    total: int,
    visible: bool,
    holders: List[Tuple[ModelInstance, int]],
    owner: int,
) -> BlockedGPU:
    own = {}
    others = []
    for instance, vram in holders:
        if getattr(instance, "owner_principal_id", None) == owner:
            own[instance.id] = (instance.name, vram)
        else:
            others.append(vram)
    return BlockedGPU(
        worker_name=worker_name,
        index=index,
        available=available,
        total=total,
        visible=visible,
        own_holders=own,
        other_holder_count=len(others),
        other_holder_vram=sum(others),
    )
