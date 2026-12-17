"""Live cluster-level resource load aggregation over READY workers."""

import math
from typing import Dict, Iterable, List, Optional, Sequence

from sqlalchemy.orm import load_only
from sqlmodel import col, select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.policies.resource_view import compute_workers_allocated
from gpustack.schemas.clusters import Cluster, ClusterLoadSummary
from gpustack.schemas.models import ModelInstance
from gpustack.schemas.workers import Worker, WorkerStateEnum
from gpustack.utils.hardware_metrics import is_gpu_partition


def _finite_number(value: object) -> Optional[float]:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _get_attr(obj: object, key: str) -> object:
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(key)
    return getattr(obj, key, None)


def _memory_utilization_rate(memory: object) -> Optional[float]:
    rate = _finite_number(_get_attr(memory, "utilization_rate"))
    if rate is not None:
        return rate
    used = _finite_number(_get_attr(memory, "used"))
    total = _finite_number(_get_attr(memory, "total"))
    if used is not None and total is not None and total > 0:
        return (used / total) * 100.0
    return None


def _avg_and_max(values: Sequence[float]) -> tuple[Optional[float], Optional[float]]:
    if not values:
        return None, None
    return round(sum(values) / len(values), 1), round(max(values), 1)


def _is_mig_partition(device: object) -> bool:
    if isinstance(device, dict):
        return str(device.get("uuid") or "").upper().startswith("MIG-")
    return is_gpu_partition(device)


def _accumulate_memory(
    memory: object,
    rates: List[float],
    total: int,
    used: int,
    has_used: bool,
) -> tuple[int, int, bool]:
    if memory is None:
        return total, used, has_used
    rate = _memory_utilization_rate(memory)
    if rate is not None:
        rates.append(rate)
    mem_total = _finite_number(_get_attr(memory, "total"))
    if mem_total is not None and mem_total > 0:
        total += int(mem_total)
    mem_used = _finite_number(_get_attr(memory, "used"))
    if mem_used is not None and mem_used >= 0:
        used += int(mem_used)
        has_used = True
    return total, used, has_used


def _compute_allocated_vram(
    instances: Iterable[ModelInstance],
    ready_worker_ids: Sequence[int],
    vram_total: Optional[int],
) -> tuple[Optional[int], Optional[float]]:
    if vram_total is None:
        return None, None
    active_instances = [
        mi for mi in instances if getattr(mi, "deleted_at", None) is None
    ]
    allocated_by_worker = compute_workers_allocated(active_instances, ready_worker_ids)
    vram_allocated = sum(
        int(vram)
        for allocated in allocated_by_worker.values()
        for vram in allocated.vram.values()
        if vram
    )
    return vram_allocated, round((vram_allocated / vram_total) * 100.0, 1)


def compute_cluster_load_summary(
    workers: Iterable[Worker],
    instances: Iterable[ModelInstance] = (),
) -> ClusterLoadSummary:
    """Summarize live GPU/VRAM/CPU/RAM load from READY workers only."""
    ready_workers: List[Worker] = [
        worker
        for worker in workers
        if getattr(worker, "deleted_at", None) is None
        and worker.state == WorkerStateEnum.READY
    ]
    if not ready_workers:
        return ClusterLoadSummary(ready_workers=0, online_gpus=0)

    ready_worker_ids: List[int] = []
    online_gpus = 0
    gpu_rates: List[float] = []
    vram_rates: List[float] = []
    cpu_rates: List[float] = []
    ram_rates: List[float] = []

    vram_total, vram_used, has_vram_used = 0, 0, False
    ram_total, ram_used, has_ram_used = 0, 0, False

    for worker in ready_workers:
        if worker.id is not None:
            ready_worker_ids.append(worker.id)
        status = worker.status
        if status is None:
            continue

        cpu_rate = _finite_number(
            _get_attr(getattr(status, "cpu", None), "utilization_rate")
        )
        if cpu_rate is not None:
            cpu_rates.append(cpu_rate)

        ram_total, ram_used, has_ram_used = _accumulate_memory(
            getattr(status, "memory", None),
            ram_rates,
            ram_total,
            ram_used,
            has_ram_used,
        )

        devices = getattr(status, "gpu_devices", None) or []
        online_gpus += len(devices)
        for device in devices:
            if not _is_mig_partition(device):
                gpu_rate = _finite_number(
                    _get_attr(_get_attr(device, "core"), "utilization_rate")
                )
                if gpu_rate is not None:
                    gpu_rates.append(gpu_rate)
            vram_total, vram_used, has_vram_used = _accumulate_memory(
                _get_attr(device, "memory"),
                vram_rates,
                vram_total,
                vram_used,
                has_vram_used,
            )

    gpu_avg, gpu_max = _avg_and_max(gpu_rates)
    vram_avg, vram_max = _avg_and_max(vram_rates)
    cpu_avg, cpu_max = _avg_and_max(cpu_rates)
    ram_avg, ram_max = _avg_and_max(ram_rates)

    vram_total_out: Optional[int] = vram_total if vram_total > 0 else None
    vram_used_out: Optional[int] = (
        vram_used if vram_total_out is not None and has_vram_used else None
    )
    vram_allocated_out, vram_allocation_rate = _compute_allocated_vram(
        instances, ready_worker_ids, vram_total_out
    )

    ram_total_out: Optional[int] = ram_total if ram_total > 0 else None
    ram_used_out: Optional[int] = (
        ram_used if ram_total_out is not None and has_ram_used else None
    )

    return ClusterLoadSummary(
        ready_workers=len(ready_workers),
        online_gpus=online_gpus,
        gpu_utilization=gpu_avg,
        gpu_utilization_max=gpu_max,
        vram_utilization=vram_avg,
        vram_utilization_max=vram_max,
        vram_used=vram_used_out,
        vram_allocated=vram_allocated_out,
        vram_total=vram_total_out,
        vram_allocation_rate=vram_allocation_rate,
        cpu_utilization=cpu_avg,
        cpu_utilization_max=cpu_max,
        ram_utilization=ram_avg,
        ram_utilization_max=ram_max,
        ram_used=ram_used_out,
        ram_total=ram_total_out,
    )


def _cluster_needs_vram_allocation(cluster: Cluster) -> bool:
    for worker in cluster.cluster_workers or []:
        if (
            getattr(worker, "deleted_at", None) is None
            and worker.state == WorkerStateEnum.READY
            and worker.status is not None
            and (getattr(worker.status, "gpu_devices", None) or [])
        ):
            return True
    return False


async def populate_clusters_load(
    session: AsyncSession,
    clusters: Sequence[Cluster],
) -> None:
    """Compute and attach live load summaries for a batch of clusters in one DB read."""
    if not clusters:
        return

    gpu_cluster_ids = [
        cluster.id
        for cluster in clusters
        if cluster.id is not None and _cluster_needs_vram_allocation(cluster)
    ]

    instances_by_cluster: Dict[int, List[ModelInstance]] = {}
    if gpu_cluster_ids:
        statement = (
            select(ModelInstance)
            .options(
                load_only(
                    ModelInstance.id,
                    ModelInstance.cluster_id,
                    ModelInstance.worker_id,
                    ModelInstance.gpu_indexes,
                    ModelInstance.gpu_type,
                    ModelInstance.role,
                    ModelInstance.computed_resource_claim,
                    ModelInstance.distributed_servers,
                    ModelInstance.deleted_at,
                )
            )
            .where(
                col(ModelInstance.cluster_id).in_(gpu_cluster_ids),
                ModelInstance.deleted_at.is_(None),
            )
        )
        all_instances = (await session.exec(statement)).all()
        for instance in all_instances:
            if instance.cluster_id is not None:
                instances_by_cluster.setdefault(instance.cluster_id, []).append(
                    instance
                )

    for cluster in clusters:
        cluster._load = compute_cluster_load_summary(
            cluster.cluster_workers or [],
            instances_by_cluster.get(cluster.id, ()),
        )
