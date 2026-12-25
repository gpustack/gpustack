"""Resource accounting for one scheduling view, independent of workload storage."""

import logging
from typing import Dict, Iterable, List, Optional, Tuple

from gpustack.policies.base import Allocated, Allocatable
from gpustack.schemas.models import ModelInstance, RoleNameEnum
from gpustack.schemas.workers import Worker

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

    def add_vram(worker: Allocated, claim):
        for gpu_index, vram in (claim.vram or {}).items():
            worker.vram[gpu_index] = worker.vram.get(gpu_index, 0) + vram

    for mi in all_model_instances:
        primary = allocated.get(mi.worker_id)
        if primary is not None:
            claim = mi.computed_resource_claim
            if claim is not None:
                primary.ram += claim.ram or 0
                primary.cpu_millicores += _model_cpu_millicores(mi)
                if mi.gpu_indexes and (
                    gpu_type is None or mi.gpu_type is None or mi.gpu_type == gpu_type
                ):
                    add_vram(primary, claim)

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
                        add_vram(follower, sw.computed_resource_claim)

    return allocated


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
            for index, vram in reservation.vram.items():
                allocated.vram[index] = allocated.vram.get(index, 0) + vram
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
        is_unified_memory = worker.status.memory.is_unified_memory
        allocated = self.allocated(worker.id, gpu_type)

        allocatable = Allocatable(ram=0, vram={})
        cpu = worker_cpu_millicores(worker)
        if cpu is not None:
            allocatable.cpu_millicores = max(cpu - allocated.cpu_millicores, 0)
        if worker.status.gpu_devices:
            for _, gpu in enumerate(worker.status.gpu_devices):
                gpu_index = gpu.index

                if (
                    gpu.memory is None
                    or gpu.memory.total is None
                    or (gpu_type is not None and gpu.type != gpu_type)
                ):
                    continue
                allocatable_vram = max(
                    (
                        gpu.memory.total
                        - allocated.vram.get(gpu_index, 0)
                        - worker.system_reserved.vram
                    ),
                    0,
                )
                allocatable.vram[gpu_index] = allocatable_vram

        allocatable.ram = max(
            (worker.status.memory.total - allocated.ram - worker.system_reserved.ram), 0
        )

        if is_unified_memory:
            # Per-GPU capacity above counts only claims of the requested type,
            # but VRAM committed on every GPU type draws from the shared memory.
            committed = allocated if gpu_type is None else self.allocated(worker.id)
            allocatable.ram = max(
                allocatable.ram
                - worker.system_reserved.vram
                - sum(committed.vram.values()),
                0,
            )

            # UMA GPU memory comes out of shared host memory, so every reported
            # GPU is capped by what remains of it.
            for gpu_index, vram in allocatable.vram.items():
                allocatable.vram[gpu_index] = min(allocatable.ram, vram)

        logger.debug(
            f"Worker {worker.name} gpu_type {gpu_type}, "
            f"reserved memory: {worker.system_reserved.ram}, "
            f"reserved gpu memory: {worker.system_reserved.vram}, "
            f"allocatable memory: {allocatable.ram}, "
            f"allocatable gpu memory: {allocatable.vram}"
        )
        return allocatable
