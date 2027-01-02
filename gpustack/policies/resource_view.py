"""Resource accounting for one scheduling view, independent of workload storage."""

import logging
from dataclasses import dataclass
from typing import Dict, FrozenSet, Iterable, List, Mapping, Optional, Tuple

from gpustack.policies.base import Allocated, Allocatable
from gpustack.schemas.models import ModelInstance, RoleNameEnum
from gpustack.schemas.workers import SystemReserved, Worker
from gpustack.utils.model_instance_workers import residual_claim

logger = logging.getLogger(__name__)


def worker_cpu_millicores(worker: Worker) -> Optional[int]:
    """Use the reported logical CPU capacity, not transient CPU utilization."""
    cpu = getattr(worker.status, "cpu", None)
    total = cpu.total if cpu else None
    return total * 1000 if total and total > 0 else None


def _model_cpu_millicores(instance: ModelInstance) -> int:
    # Simulated placements carry the candidate's claim without a role field.
    if (
        getattr(instance, "deleted_at", None) is not None
        or getattr(instance, "role", RoleNameEnum.ROUTER.value)
        != RoleNameEnum.ROUTER.value
    ):
        return 0
    return getattr(instance.computed_resource_claim, "cpu_millicores", None) or 0


def cpu_allocated_by_worker(instances: Iterable[ModelInstance]) -> Dict[int, int]:
    """Sum committed CPU claims on their primary Workers (PD Routers only)."""
    allocated: Dict[int, int] = {}
    for instance in instances:
        worker_id = instance.worker_id
        if worker_id is not None and (cpu := _model_cpu_millicores(instance)):
            allocated[worker_id] = allocated.get(worker_id, 0) + cpu
    return allocated


def _apportion_residual_vram(claim: Dict[int, int], residual: int) -> Dict[int, int]:
    """Spread an engine's measured total over its originally claimed GPUs."""
    total = sum(claim.values())
    if not total:
        return claim
    residual = max(0, min(residual, total))
    remains: Dict[int, int] = {}
    cumulative_claim = accounted = 0
    for index, amount in sorted(claim.items()):
        cumulative_claim += amount
        # Cumulative rounding assigns every byte while keeping each share within its claim.
        cumulative_residual = residual * cumulative_claim // total
        remains[index] = cumulative_residual - accounted
        accounted = cumulative_residual
    return remains


def compute_worker_allocated(
    all_model_instances: List[ModelInstance],
    worker_id: int,
    gpu_type: Optional[str] = None,
) -> Allocated:
    """Aggregate current ModelInstance assignments for one Worker."""
    return compute_workers_allocated(all_model_instances, (worker_id,), gpu_type)[
        worker_id
    ]


def compute_workers_allocated(
    all_model_instances: Iterable[ModelInstance],
    worker_ids: Iterable[int],
    gpu_type: Optional[str] = None,
) -> Dict[int, Allocated]:
    """Aggregate CPU, RAM and VRAM for the selected Workers in one pass.

    Both main and subordinate workers reserve their declared RAM and VRAM.
    Host RAM is shared across GPU types; only VRAM is filtered by GPU type.
    Backends whose subordinate processes need no host RAM declare zero.
    """
    allocated = {worker_id: Allocated(ram=0, vram={}) for worker_id in worker_ids}

    def add_vram(worker: Allocated, vram_claim, claim_type: Optional[str]):
        typed = worker.vram_by_type.setdefault(claim_type, {})
        for gpu_index, vram in (vram_claim or {}).items():
            worker.vram[gpu_index] = worker.vram.get(gpu_index, 0) + vram
            typed[gpu_index] = typed.get(gpu_index, 0) + vram

    for mi in all_model_instances:
        primary = allocated.get(mi.worker_id)
        if primary is not None:
            claim = mi.computed_resource_claim
            if claim is not None:
                primary.ram += claim.ram or 0
                sleep = getattr(mi, "sleep_status", None)
                if sleep is not None:
                    # A sleeping engine keeps its claim, because it wakes where
                    # it is, and may hold its weights in host memory besides.
                    primary.ram += sleep.locked_ram_bytes or 0
                primary.cpu_millicores += _model_cpu_millicores(mi)
                if mi.gpu_indexes and (
                    gpu_type is None or mi.gpu_type is None or mi.gpu_type == gpu_type
                ):
                    residual = residual_claim(mi)
                    if residual is None:
                        add_vram(primary, claim.vram, mi.gpu_type)
                    else:
                        # Others use the GPU in the meantime.
                        remains = _apportion_residual_vram(claim.vram or {}, residual)
                        add_vram(primary, remains, mi.gpu_type)

        if mi.distributed_servers and mi.distributed_servers.subordinate_workers:
            for sw in mi.distributed_servers.subordinate_workers:
                follower = allocated.get(sw.worker_id)
                if follower is not None and sw.computed_resource_claim:
                    follower.ram += sw.computed_resource_claim.ram or 0
                    sw_gpu_type = sw.gpu_type or mi.gpu_type
                    if (
                        gpu_type is None
                        or sw_gpu_type is None
                        or sw_gpu_type == gpu_type
                    ):
                        add_vram(follower, sw.computed_resource_claim.vram, sw_gpu_type)

    return allocated


def compute_allocatable(
    worker: Worker, allocated: Allocated, gpu_type: Optional[str] = None
) -> Allocatable:
    """Subtract claims and system reservations from the capacity of a Worker.

    Args:
        worker: The Worker, with its reported status.
        allocated: Everything claimed on the Worker, on GPUs of every type.
        gpu_type: Limit the VRAM to GPUs of this type.

    Returns:
        What the scheduler may still place on the Worker.
    """
    status = worker.status
    memory = getattr(status, "memory", None)
    reserved = worker.system_reserved or SystemReserved()
    reserved_ram, reserved_vram = reserved.ram or 0, reserved.vram or 0

    allocatable = Allocatable(ram=0, vram={})
    cpu = worker_cpu_millicores(worker)
    if cpu is not None:
        allocatable.cpu_millicores = max(cpu - allocated.cpu_millicores, 0)

    claimed = allocated.vram_for(gpu_type)
    for gpu in getattr(status, "gpu_devices", None) or []:
        if (
            gpu.memory is None
            or gpu.memory.total is None
            or (gpu_type is not None and gpu.type != gpu_type)
        ):
            continue
        allocatable.vram[gpu.index] = max(
            gpu.memory.total - claimed.get(gpu.index, 0) - reserved_vram, 0
        )

    total_ram = (memory.total if memory else None) or 0
    allocatable.ram = max(total_ram - allocated.ram - reserved_ram, 0)

    if memory and memory.is_unified_memory:
        # Per-GPU capacity above counts only claims of the requested type,
        # but VRAM committed on every GPU type draws from the shared memory.
        allocatable.ram = max(
            allocatable.ram - reserved_vram - sum(allocated.vram.values()), 0
        )

        # UMA GPU memory comes out of shared host memory, so every reported
        # GPU is capped by what remains of it.
        for gpu_index, vram in allocatable.vram.items():
            allocatable.vram[gpu_index] = min(allocatable.ram, vram)

    return allocatable


@dataclass(frozen=True)
class GPUVram:
    """The claimed and remaining VRAM of one GPU, in bytes."""

    allocated: Optional[int] = 0
    # None when the capacity of the GPU is unknown.
    allocatable: Optional[int] = None


def gpu_vram_usage(
    worker: Optional[Worker], allocated: Allocated
) -> Dict[Tuple[str, Optional[int]], GPUVram]:
    """Map the type and index of each GPU on a Worker to its VRAM accounting."""
    devices = (worker and worker.status and worker.status.gpu_devices) or []
    usage = {}
    for gpu_type in {gpu.type or None for gpu in devices}:
        claimed = allocated.vram_for(gpu_type)
        free = compute_allocatable(worker, allocated, gpu_type).vram
        for gpu in devices:
            if (gpu.type or None) == gpu_type:
                usage[(gpu.type or "", gpu.index)] = GPUVram(
                    allocated=claimed.get(gpu.index, 0),
                    allocatable=free.get(gpu.index),
                )
    return usage


# TODO: With unified workloads, adapt every workload to a common claim input.
# Keep model placement metadata separate from resource accounting.
class ResourceView:
    """Combine model bindings and other workload reservations without querying storage.

    Derived views replace the model bindings for retries and capacity simulations,
    while retaining the same non-model reservations.
    """

    def __init__(
        self,
        model_instances: List[ModelInstance],
        reservations: Optional[Dict[int, Allocated]] = None,
    ) -> None:
        self._model_instances = model_instances
        self._reservations = {
            worker_id: Allocated(
                ram=claim.ram,
                vram=dict(claim.vram),
                cpu_millicores=claim.cpu_millicores,
            )
            for worker_id, claim in (reservations or {}).items()
        }

    def with_model_instances(self, instances: List[ModelInstance]) -> "ResourceView":
        """Replace model bindings, including any simulated assignments."""
        return ResourceView(instances, self._reservations)

    def with_reservations(self, extra: Mapping[int, Allocated]) -> "ResourceView":
        """Count further reservations as occupied, on top of the present ones."""
        combined = dict(self._reservations)
        for worker_id, claim in extra.items():
            present = combined.get(worker_id, Allocated(ram=0, vram={}))
            vram = dict(present.vram)
            for index, amount in claim.vram.items():
                vram[index] = vram.get(index, 0) + amount
            combined[worker_id] = Allocated(
                ram=present.ram + claim.ram,
                vram=vram,
                cpu_millicores=present.cpu_millicores + claim.cpu_millicores,
            )
        return ResourceView(self._model_instances, combined)

    def persisted(self) -> "ResourceView":
        """Leave out members that a group solve has placed but not saved."""
        saved = [
            instance
            for instance in self._model_instances
            if getattr(instance, "id", None) is not None
        ]
        if len(saved) == len(self._model_instances):
            return self
        return self.with_model_instances(saved)

    def has_reservation(self, worker_id: int) -> bool:
        """Whether this worker has a non-model resource reservation."""
        claim = self._reservations.get(worker_id)
        return bool(
            claim and (claim.ram or claim.cpu_millicores or any(claim.vram.values()))
        )

    def fully_reserved_gpu_indexes(self, worker: Worker) -> FrozenSet[int]:
        """Devices withheld by external reservations, independent of model usage."""
        claim = self._reservations.get(worker.id)
        if not claim or not claim.vram:
            return frozenset()
        capacities = {
            gpu.index: getattr(gpu.memory, "total", None)
            for gpu in getattr(worker.status, "gpu_devices", None) or []
        }
        return frozenset(
            index
            for index, amount in claim.vram.items()
            if amount > 0 and (not capacities.get(index) or amount >= capacities[index])
        )

    def reservation_key(self) -> Dict[int, dict]:
        """Return the external reservations that affect an evaluation cache key."""
        return {
            worker_id: {
                "ram": claim.ram,
                "vram": dict(claim.vram),
                "cpu_millicores": claim.cpu_millicores,
            }
            for worker_id, claim in self._reservations.items()
        }

    def allocated(self, worker_id: int, gpu_type: Optional[str] = None) -> Allocated:
        """Sum model and non-model claims for a worker."""
        allocated = compute_worker_allocated(self._model_instances, worker_id, gpu_type)
        reservation = self._reservations.get(worker_id)
        if reservation:
            allocated.ram += reservation.ram
            allocated.cpu_millicores += reservation.cpu_millicores
            untyped = allocated.vram_by_type.setdefault(None, {})
            for index, vram in reservation.vram.items():
                allocated.vram[index] = allocated.vram.get(index, 0) + vram
                untyped[index] = untyped.get(index, 0) + vram
        return allocated

    def vram_holders(
        self, worker_id: int, gpu_type: Optional[str] = None
    ) -> Dict[int, List[Tuple[ModelInstance, int]]]:
        """Map each GPU index of a worker to the instances holding VRAM on it.

        Every bound instance counts, whatever its state, because each of them
        reduces ``allocatable``. The amounts are bytes.
        """
        holders: Dict[int, List[Tuple[ModelInstance, int]]] = {}
        for instance in self._model_instances:
            claims = compute_worker_allocated([instance], worker_id, gpu_type).vram
            for index, vram in claims.items():
                if vram:
                    holders.setdefault(index, []).append((instance, vram))
        return holders

    def allocatable(
        self, worker: Worker, gpu_type: Optional[str] = None
    ) -> Allocatable:
        """Subtract reservations and system memory, including shared UMA capacity."""
        allocatable = compute_allocatable(worker, self.allocated(worker.id), gpu_type)

        if logger.isEnabledFor(logging.DEBUG):
            reserved = worker.system_reserved
            logger.debug(
                f"Worker {worker.name} gpu_type {gpu_type}, "
                f"reserved memory: {reserved.ram if reserved else None}, "
                f"reserved gpu memory: {reserved.vram if reserved else None}, "
                f"allocatable memory: {allocatable.ram}, "
                f"allocatable gpu memory: {allocatable.vram}"
            )
        return allocatable
