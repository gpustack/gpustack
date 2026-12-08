"""Resource accounting for one scheduling view, independent of workload storage."""

import logging
from typing import Dict, Iterable, List, Optional

from gpustack.policies.base import Allocated, Allocatable
from gpustack.schemas.models import ModelInstance, RoleNameEnum
from gpustack.schemas.workers import Worker

logger = logging.getLogger(__name__)


def cuda_uuid_indexes(status) -> Dict[str, int]:
    return {
        gpu.uuid: gpu.index
        for gpu in getattr(status, "gpu_devices", None) or []
        if gpu.type == "cuda" and getattr(gpu, "uuid", None)
    }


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
    uuid_indexes: Optional[Dict[str, int]] = None,
) -> Allocated:
    """Aggregate current ModelInstance assignments for one Worker."""
    inventories = {worker_id: uuid_indexes} if uuid_indexes is not None else None
    return compute_workers_allocated(
        all_model_instances, (worker_id,), gpu_type, uuid_indexes_by_worker=inventories
    )[worker_id]


def compute_workers_allocated(
    all_model_instances: Iterable[ModelInstance],
    worker_ids: Iterable[int],
    gpu_type: Optional[str] = None,
    *,
    uuid_indexes_by_worker: Optional[Dict[int, Dict[str, int]]] = None,
) -> Dict[int, Allocated]:
    """Aggregate CPU, RAM and VRAM for the selected Workers in one pass.

    Both main and subordinate workers reserve their declared RAM and VRAM.
    Host RAM is shared across GPU types; only VRAM is filtered by GPU type.
    Backends whose subordinate processes need no host RAM declare zero.
    """
    allocated = {worker_id: Allocated(ram=0, vram={}) for worker_id in worker_ids}

    def add_vram(worker_id: int, claim):
        worker = allocated[worker_id]
        uuid_indexes = (uuid_indexes_by_worker or {}).get(worker_id)
        for gpu_index, vram in (claim.vram or {}).items():
            if uuid_indexes is not None:
                lease = getattr(claim, "docker_slice", None)
                ids = getattr(claim, "docker_gpu_uuids", None) or {}
                uuid = lease.gpu_uuid if lease else ids.get(gpu_index)
                if uuid:
                    if uuid not in uuid_indexes:
                        continue
                    gpu_index = uuid_indexes[uuid]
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
                    add_vram(mi.worker_id, claim)

        if mi.distributed_servers and mi.distributed_servers.subordinate_workers:
            for sw in mi.distributed_servers.subordinate_workers:
                follower = allocated.get(sw.worker_id)
                if follower is not None and sw.computed_resource_claim:
                    follower.ram += sw.computed_resource_claim.ram or 0
                    if (
                        gpu_type is None
                        or (getattr(sw, "gpu_type", None) or mi.gpu_type) == gpu_type
                    ):
                        add_vram(sw.worker_id, sw.computed_resource_claim)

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

    def allocated(
        self, worker_id: int, gpu_type: Optional[str] = None, *, uuid_indexes=None
    ) -> Allocated:
        """Sum model and non-model claims for a worker."""
        allocated = compute_worker_allocated(
            self._model_instances, worker_id, gpu_type, uuid_indexes
        )
        reservation = self._reservations.get(worker_id)
        if reservation:
            allocated.ram += reservation.ram
            allocated.cpu_millicores += reservation.cpu_millicores
            for index, vram in reservation.vram.items():
                allocated.vram[index] = allocated.vram.get(index, 0) + vram
        return allocated

    def allocatable(
        self, worker: Worker, gpu_type: Optional[str] = None
    ) -> Allocatable:
        """Subtract reservations and system memory, including shared UMA capacity."""
        is_unified_memory = worker.status.memory.is_unified_memory
        inventory = cuda_uuid_indexes(worker.status)
        allocated = self.allocated(worker.id, gpu_type, uuid_indexes=inventory)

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
            allocatable.ram = max(
                allocatable.ram
                - worker.system_reserved.vram
                - sum(allocated.vram.values()),
                0,
            )

            # For UMA, we need to set the gpu memory to the minimum of
            # the calculated with max allow gpu memory and the allocatable memory.
            if allocatable.vram:
                allocatable.vram[0] = min(allocatable.ram, allocatable.vram[0])

        logger.debug(
            f"Worker {worker.name} gpu_type {gpu_type}, "
            f"reserved memory: {worker.system_reserved.ram}, "
            f"reserved gpu memory: {worker.system_reserved.vram}, "
            f"allocatable memory: {allocatable.ram}, "
            f"allocatable gpu memory: {allocatable.vram}"
        )
        return allocatable
