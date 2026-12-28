"""Live cluster-level resource load aggregation over READY workers."""

import asyncio
import json
import logging
import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from sqlalchemy import func, literal_column
from sqlalchemy.orm import load_only
from sqlmodel import col, select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.policies.resource_view import compute_workers_allocated
from gpustack.schemas.clusters import Cluster, ClusterLoadSummary, WorkerPool
from gpustack.schemas.models import Model, ModelInstance
from gpustack.schemas.workers import Worker, WorkerStateEnum
from gpustack.utils.hardware_metrics import is_gpu_partition

logger = logging.getLogger(__name__)


def raw_gpu_device_count(raw_status: Any) -> int:
    """Count gpu_devices entries from a raw JSON status column without
    hydrating ``WorkerStatus``."""
    if raw_status is None:
        return 0
    if isinstance(raw_status, (str, bytes, bytearray)):
        try:
            raw_status = json.loads(raw_status)
        except (TypeError, ValueError) as e:
            logger.warning("Failed to parse raw worker status JSON: %s", e)
            return 0
    if isinstance(raw_status, dict):
        devices = raw_status.get("gpu_devices")
        return len(devices) if isinstance(devices, list) else 0
    devices = getattr(raw_status, "gpu_devices", None)
    return len(devices) if devices else 0


async def load_worker_pool_counts(
    session: AsyncSession, worker_pool_id: int
) -> Tuple[int, int]:
    """Compute (workers, ready_workers) for a worker pool without hydrating Worker rows."""
    res = await session.exec(
        select(Worker.state)
        .where(Worker.worker_pool_id == worker_pool_id)
        .execution_options(autoflush=False)
    )
    states = res.all() if res is not None else []
    if not isinstance(states, list):
        return 0, 0
    total = len(states)
    ready = sum(
        1 for st in states if getattr(st, "value", st) == WorkerStateEnum.READY.value
    )
    return total, ready


async def load_cluster_summary_counts(
    session: AsyncSession, cluster_id: int
) -> Tuple[int, int, int, int]:
    """Compute (workers, ready_workers, gpus, models) for a cluster using
    lightweight column projections instead of eager-loading full Worker/Model ORM rows.
    """
    worker_res = await session.exec(
        select(Worker.state, literal_column("workers.status"))
        .where(Worker.cluster_id == cluster_id)
        .execution_options(autoflush=False)
    )
    rows = worker_res.all() if worker_res is not None else []
    if not isinstance(rows, list):
        rows = []
    total_workers = len(rows)
    ready_workers = 0
    total_gpus = 0
    for st, raw_status in rows:
        if getattr(st, "value", st) == WorkerStateEnum.READY.value:
            ready_workers += 1
        total_gpus += raw_gpu_device_count(raw_status)

    model_res = await session.exec(
        select(func.count(Model.id))
        .where(Model.cluster_id == cluster_id)
        .execution_options(autoflush=False)
    )
    raw_models = model_res.one() if model_res is not None else 0
    total_models = raw_models if isinstance(raw_models, int) else 0
    return total_workers, ready_workers, total_gpus, total_models


async def populate_worker_pool_counts(
    session: AsyncSession, worker_pool: WorkerPool
) -> None:
    """Attach lightweight worker counts to a WorkerPool without eager-loading workers."""
    if worker_pool.id is None:
        return
    workers, ready_workers = await load_worker_pool_counts(session, worker_pool.id)
    worker_pool._workers = workers
    worker_pool._ready_workers = ready_workers


async def populate_cluster_summary_counts(
    session: AsyncSession, cluster: Cluster
) -> None:
    """Attach lightweight summary counts to a Cluster without eager-loading workers or models."""
    if cluster.id is None:
        return
    workers, ready_workers, gpus, models = await load_cluster_summary_counts(
        session, cluster.id
    )
    cluster._workers = workers
    cluster._ready_workers = ready_workers
    cluster._gpus = gpus
    cluster._models = models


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


def _parse_raw_worker_status(raw_status: Any) -> Any:
    if raw_status is None:
        return None
    if isinstance(raw_status, (str, bytes, bytearray)):
        try:
            raw_status = json.loads(raw_status)
        except (TypeError, ValueError) as e:
            logger.warning("Failed to parse raw worker status JSON: %s", e)
            return None
        if not isinstance(raw_status, dict):
            return None
    return raw_status


def _aggregate_raw_cluster_workers(
    rows: Sequence[Tuple[Optional[int], Optional[int], Any, Any, Any]],
) -> Dict[int, Dict[str, Any]]:
    """Aggregate summary counts and live load metrics per cluster from raw rows."""
    by_cluster: Dict[int, Dict[str, Any]] = {}
    for worker_id, cluster_id, state, deleted_at, raw_status in rows:
        if cluster_id is None:
            continue
        bucket = by_cluster.get(cluster_id)
        if bucket is None:
            bucket = {
                "workers": 0,
                "ready_workers": 0,
                "gpus": 0,
                "live_ready_workers": 0,
                "ready_worker_ids": [],
                "online_gpus": 0,
                "gpu_rates": [],
                "vram_rates": [],
                "cpu_rates": [],
                "ram_rates": [],
                "vram_total": 0,
                "vram_used": 0,
                "has_vram_used": False,
                "ram_total": 0,
                "ram_used": 0,
                "has_ram_used": False,
                "has_ready_gpu": False,
            }
            by_cluster[cluster_id] = bucket

        bucket["workers"] += 1
        is_ready = getattr(state, "value", state) == WorkerStateEnum.READY.value
        if is_ready:
            bucket["ready_workers"] += 1

        status = _parse_raw_worker_status(raw_status)
        devices = _get_attr(status, "gpu_devices") or []
        if not isinstance(devices, list):
            devices = []
        bucket["gpus"] += len(devices)

        if deleted_at is not None or not is_ready:
            continue

        bucket["live_ready_workers"] += 1
        if worker_id is not None:
            bucket["ready_worker_ids"].append(worker_id)
        if status is None:
            continue

        cpu_rate = _finite_number(
            _get_attr(_get_attr(status, "cpu"), "utilization_rate")
        )
        if cpu_rate is not None:
            bucket["cpu_rates"].append(cpu_rate)

        bucket["ram_total"], bucket["ram_used"], bucket["has_ram_used"] = (
            _accumulate_memory(
                _get_attr(status, "memory"),
                bucket["ram_rates"],
                bucket["ram_total"],
                bucket["ram_used"],
                bucket["has_ram_used"],
            )
        )

        if devices:
            bucket["has_ready_gpu"] = True
            bucket["online_gpus"] += len(devices)
            for device in devices:
                if not _is_mig_partition(device):
                    gpu_rate = _finite_number(
                        _get_attr(_get_attr(device, "core"), "utilization_rate")
                    )
                    if gpu_rate is not None:
                        bucket["gpu_rates"].append(gpu_rate)
                bucket["vram_total"], bucket["vram_used"], bucket["has_vram_used"] = (
                    _accumulate_memory(
                        _get_attr(device, "memory"),
                        bucket["vram_rates"],
                        bucket["vram_total"],
                        bucket["vram_used"],
                        bucket["has_vram_used"],
                    )
                )

    return by_cluster


def _build_cluster_load_from_bucket(
    bucket: Optional[Dict[str, Any]],
    instances: Iterable[ModelInstance],
) -> ClusterLoadSummary:
    if not bucket or bucket["live_ready_workers"] == 0:
        return ClusterLoadSummary(ready_workers=0, online_gpus=0)

    gpu_avg, gpu_max = _avg_and_max(bucket["gpu_rates"])
    vram_avg, vram_max = _avg_and_max(bucket["vram_rates"])
    cpu_avg, cpu_max = _avg_and_max(bucket["cpu_rates"])
    ram_avg, ram_max = _avg_and_max(bucket["ram_rates"])

    vram_total_out: Optional[int] = (
        bucket["vram_total"] if bucket["vram_total"] > 0 else None
    )
    vram_used_out: Optional[int] = (
        bucket["vram_used"]
        if vram_total_out is not None and bucket["has_vram_used"]
        else None
    )
    vram_allocated_out, vram_allocation_rate = _compute_allocated_vram(
        instances, bucket["ready_worker_ids"], vram_total_out
    )

    ram_total_out: Optional[int] = (
        bucket["ram_total"] if bucket["ram_total"] > 0 else None
    )
    ram_used_out: Optional[int] = (
        bucket["ram_used"]
        if ram_total_out is not None and bucket["has_ram_used"]
        else None
    )

    return ClusterLoadSummary(
        ready_workers=bucket["live_ready_workers"],
        online_gpus=bucket["online_gpus"],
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


async def populate_clusters_summary_and_load(
    session: AsyncSession,
    clusters: Sequence[Cluster],
) -> None:
    """Populate summary counts and live load for clusters using raw projections,
    avoiding full Worker/Model ORM and Pydantic ``WorkerStatus`` hydration."""
    if not clusters:
        return

    cluster_ids = [cluster.id for cluster in clusters if cluster.id is not None]
    if not cluster_ids:
        return

    worker_res = await session.exec(
        select(
            Worker.id,
            Worker.cluster_id,
            Worker.state,
            Worker.deleted_at,
            literal_column("workers.status"),
        )
        .where(col(Worker.cluster_id).in_(cluster_ids))
        .execution_options(autoflush=False)
    )
    worker_rows = worker_res.all() if worker_res is not None else []
    if not isinstance(worker_rows, list):
        worker_rows = []

    if len(worker_rows) > 100:
        buckets = await asyncio.to_thread(_aggregate_raw_cluster_workers, worker_rows)
    else:
        buckets = _aggregate_raw_cluster_workers(worker_rows)

    model_res = await session.exec(
        select(Model.cluster_id, func.count(Model.id))
        .where(col(Model.cluster_id).in_(cluster_ids))
        .group_by(Model.cluster_id)
        .execution_options(autoflush=False)
    )
    model_counts: Dict[int, int] = {}
    if model_res is not None:
        for cid, cnt in model_res.all():
            if cid is not None and isinstance(cnt, int):
                model_counts[cid] = cnt

    gpu_cluster_ids = [
        cid for cid in cluster_ids if buckets.get(cid, {}).get("has_ready_gpu")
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
        cid = cluster.id
        bucket = buckets.get(cid) if cid is not None else None
        cluster._workers = bucket["workers"] if bucket else 0
        cluster._ready_workers = bucket["ready_workers"] if bucket else 0
        cluster._gpus = bucket["gpus"] if bucket else 0
        cluster._models = model_counts.get(cid, 0) if cid is not None else 0
        cluster._load = _build_cluster_load_from_bucket(
            bucket, instances_by_cluster.get(cid, ()) if cid is not None else ()
        )
