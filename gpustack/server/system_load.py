import asyncio
import json
import logging
import time

from typing import Any, Iterable, Tuple, Dict, List, Optional
from sqlalchemy import delete
from sqlmodel import col, select
from gpustack import envs
from gpustack.schemas.workers import Worker, WorkerStateEnum
from gpustack.schemas.system_load import SystemLoad
from gpustack.server.cluster_load import (
    raw_worker_status_text_column,
    resolve_worker_statuses,
    session_dialect_name,
)
from gpustack.server.db import async_session

logger = logging.getLogger(__name__)

SYSTEM_LOAD_RETENTION_DAYS = envs.SYSTEM_LOAD_RETENTION_DAYS
# Stay below SQLite's legacy 999 bind-parameter ceiling while keeping each
# delete transaction short across all supported databases.
_CLEANUP_BATCH_SIZE = 500
_CLEANUP_MAX_BATCHES_PER_PASS = 20
_CLEANUP_INTERVAL_SECONDS = 3600

_PROVISIONING_STATES = tuple(
    state for state in WorkerStateEnum if state.is_provisioning
)
_PROVISIONING_STATE_VALUES = frozenset(state.value for state in _PROVISIONING_STATES)


def _is_provisioning_state(state: Any) -> bool:
    if isinstance(state, WorkerStateEnum):
        return state.is_provisioning
    return getattr(state, "value", state) in _PROVISIONING_STATE_VALUES


def _parse_raw_status(status: Any) -> Any:
    if status is None:
        return None
    if isinstance(status, (str, bytes, bytearray)):
        try:
            status = json.loads(status)
        except (TypeError, ValueError) as e:
            logger.warning("Failed to parse raw worker status JSON: %s", e)
            return None
        if not isinstance(status, dict):
            return None
    return status


def _status_gpu_count(status: Any) -> int:
    if status is None:
        return 0
    if isinstance(status, dict):
        devices = status.get("gpu_devices")
        return len(devices) if isinstance(devices, list) else 0
    devices = getattr(status, "gpu_devices", None)
    return len(devices) if devices else 0


def _extract_status_rates(
    status: Any,
) -> Tuple[float, float, int, float, int, float]:
    """Extract (cpu, mem, gpu_cnt, gpu_sum, vram_cnt, vram_sum) from either a
    ``WorkerStatus`` model or a raw JSON dict/string without Pydantic hydration."""
    status = _parse_raw_status(status)
    if status is None:
        return 0.0, 0.0, 0, 0.0, 0, 0.0

    if isinstance(status, dict):
        cpu_obj = status.get("cpu")
        cpu_rate = (
            (cpu_obj.get("utilization_rate") or 0.0)
            if isinstance(cpu_obj, dict)
            else 0.0
        )
        mem_obj = status.get("memory")
        mem_rate = (
            (mem_obj.get("utilization_rate") or 0.0)
            if isinstance(mem_obj, dict)
            else 0.0
        )
        gpu_cnt = 0
        gpu_sum = 0.0
        vram_cnt = 0
        vram_sum = 0.0
        for gpu in status.get("gpu_devices") or ():
            if not isinstance(gpu, dict):
                continue
            core = gpu.get("core")
            if isinstance(core, dict) and core.get("utilization_rate") is not None:
                gpu_cnt += 1
                gpu_sum += core["utilization_rate"]
            mem = gpu.get("memory")
            if isinstance(mem, dict) and mem.get("utilization_rate") is not None:
                vram_cnt += 1
                vram_sum += mem["utilization_rate"]
        return cpu_rate, mem_rate, gpu_cnt, gpu_sum, vram_cnt, vram_sum

    cpu_rate = (
        status.cpu.utilization_rate
        if (status.cpu and status.cpu.utilization_rate)
        else 0.0
    )
    mem_rate = (
        status.memory.utilization_rate
        if (status.memory and status.memory.utilization_rate)
        else 0.0
    )
    gpu_cnt = 0
    gpu_sum = 0.0
    vram_cnt = 0
    vram_sum = 0.0
    for gpu in status.gpu_devices or ():
        if gpu.core and gpu.core.utilization_rate is not None:
            gpu_cnt += 1
            gpu_sum += gpu.core.utilization_rate
        if gpu.memory and gpu.memory.utilization_rate is not None:
            vram_cnt += 1
            vram_sum += gpu.memory.utilization_rate
    return cpu_rate, mem_rate, gpu_cnt, gpu_sum, vram_cnt, vram_sum


def _accumulate_cluster_loads(
    rows: Iterable[Tuple[Optional[int], Any]],
) -> Tuple[
    Dict[Optional[int], Tuple[float, float]], Dict[Optional[int], Tuple[float, float]]
]:
    """Aggregate CPU, RAM, GPU, and VRAM utilization rates in a single pass."""
    # Per-cluster accumulators (excluding cluster_id=None, whose rows still
    # contribute to the fleet-wide total_* aggregate under key None):
    # [worker_count, cpu_sum, mem_sum, gpu_cnt, gpu_sum, vram_cnt, vram_sum]
    stats: Dict[int, List[float]] = {}
    total_workers = 0
    total_cpu = 0.0
    total_mem = 0.0
    total_gpu_cnt = 0
    total_gpu_sum = 0.0
    total_vram_cnt = 0
    total_vram_sum = 0.0

    for cluster_id, status in rows:
        total_workers += 1
        cpu_rate, mem_rate, gpu_cnt, gpu_sum, vram_cnt, vram_sum = (
            _extract_status_rates(status)
        )
        total_cpu += cpu_rate
        total_mem += mem_rate
        total_gpu_cnt += gpu_cnt
        total_gpu_sum += gpu_sum
        total_vram_cnt += vram_cnt
        total_vram_sum += vram_sum

        if cluster_id is not None:
            bucket = stats.get(cluster_id)
            if bucket is None:
                bucket = [0, 0.0, 0.0, 0, 0.0, 0, 0.0]
                stats[cluster_id] = bucket
            bucket[0] += 1
            bucket[1] += cpu_rate
            bucket[2] += mem_rate
            bucket[3] += gpu_cnt
            bucket[4] += gpu_sum
            bucket[5] += vram_cnt
            bucket[6] += vram_sum

    cpu_mem: Dict[Optional[int], Tuple[float, float]] = {
        None: (
            (total_cpu / total_workers, total_mem / total_workers)
            if total_workers > 0
            else (0, 0)
        )
    }
    gpu_vram: Dict[Optional[int], Tuple[float, float]] = {
        None: (
            total_gpu_sum / total_gpu_cnt if total_gpu_cnt > 0 else 0,
            total_vram_sum / total_vram_cnt if total_vram_cnt > 0 else 0,
        )
    }
    for cluster_id, b in stats.items():
        w_cnt = b[0]
        cpu_mem[cluster_id] = (b[1] / w_cnt, b[2] / w_cnt)
        gpu_vram[cluster_id] = (
            b[4] / b[3] if b[3] > 0 else 0,
            b[6] / b[5] if b[5] > 0 else 0,
        )
    return cpu_mem, gpu_vram


def compute_avg_cpu_memory_utilization_rate(
    workers: List[Worker],
) -> Dict[int | None, Tuple[float, float]]:
    cpu_mem, _ = _accumulate_cluster_loads((w.cluster_id, w.status) for w in workers)
    return cpu_mem


def compute_avg_gpu_utilization_rate(
    workers: List[Worker],
) -> Dict[int | None, Tuple[float, float]]:
    _, gpu_vram = _accumulate_cluster_loads((w.cluster_id, w.status) for w in workers)
    return gpu_vram


def _build_system_loads(
    cpu_memory_by_cluster: Dict[Optional[int], Tuple[float, float]],
    gpu_vram_by_cluster: Dict[Optional[int], Tuple[float, float]],
) -> List[SystemLoad]:
    return [
        SystemLoad(
            cluster_id=cluster_id,
            cpu=cpu_memory_by_cluster.get(cluster_id, (0, 0))[0],
            ram=cpu_memory_by_cluster.get(cluster_id, (0, 0))[1],
            gpu=gpu_vram_by_cluster.get(cluster_id, (0, 0))[0],
            vram=gpu_vram_by_cluster.get(cluster_id, (0, 0))[1],
        )
        for cluster_id in set(cpu_memory_by_cluster) | set(gpu_vram_by_cluster)
    ]


def compute_system_load(workers: List[Worker]) -> List[SystemLoad]:
    cpu_memory_by_cluster, gpu_vram_by_cluster = _accumulate_cluster_loads(
        (worker.cluster_id, worker.status)
        for worker in workers
        if not worker.state.is_provisioning
    )
    return _build_system_loads(cpu_memory_by_cluster, gpu_vram_by_cluster)


def summarize_worker_rows(
    rows: Iterable[Tuple[Optional[int], Any, Any]],
) -> Tuple[int, int, List[SystemLoad]]:
    """Compute (worker_count, gpu_count, system_loads) in one pass over raw
    ``(cluster_id, state, status)`` rows without Pydantic hydration."""
    worker_count = 0
    gpu_count = 0
    active_rows: List[Tuple[Optional[int], Any]] = []
    for cluster_id, state, raw_status in rows:
        worker_count += 1
        parsed = _parse_raw_status(raw_status)
        gpu_count += _status_gpu_count(parsed)
        if not _is_provisioning_state(state):
            active_rows.append((cluster_id, parsed))
    cpu_mem, gpu_vram = _accumulate_cluster_loads(active_rows)
    return worker_count, gpu_count, _build_system_loads(cpu_mem, gpu_vram)


class SystemLoadCollector:
    def __init__(self, interval=60, cleanup_interval=_CLEANUP_INTERVAL_SECONDS):
        self.interval = interval
        self.cleanup_interval = cleanup_interval
        self._last_cleanup_monotonic: Optional[float] = None

    async def _cleanup_expired(self, session) -> int:
        retention_days = SYSTEM_LOAD_RETENTION_DAYS
        if retention_days <= 0:
            return 0
        now_mono = time.monotonic()
        if (
            self._last_cleanup_monotonic is not None
            and (now_mono - self._last_cleanup_monotonic) < self.cleanup_interval
        ):
            return 0

        cutoff = int(time.time()) - retention_days * 86400
        deleted_total = 0
        drained = False
        for _ in range(_CLEANUP_MAX_BATCHES_PER_PASS):
            stmt = (
                select(SystemLoad.id)
                .where(SystemLoad.timestamp < cutoff)
                .limit(_CLEANUP_BATCH_SIZE)
            )
            expired_ids = list((await session.exec(stmt)).all())
            if not expired_ids:
                drained = True
                break
            await session.exec(
                delete(SystemLoad).where(col(SystemLoad.id).in_(expired_ids))
            )
            await session.commit()
            deleted_total += len(expired_ids)
            if len(expired_ids) < _CLEANUP_BATCH_SIZE:
                drained = True
                break

        if drained:
            # A pass that stops at its batch limit leaves the interval unarmed,
            # so the next collection continues with the remaining backlog.
            self._last_cleanup_monotonic = time.monotonic()
        return deleted_total

    async def _collect_once(self) -> List[SystemLoad]:
        """Collect system load reusing warm worker caches and falling back to a
        raw JSON projection over active workers without ORM/Pydantic hydration."""
        async with async_session() as session:
            if session_dialect_name(session):
                stmt = (
                    select(Worker.id, Worker.updated_at, Worker.cluster_id)
                    .where(
                        Worker.deleted_at.is_(None),
                        Worker.state.not_in(_PROVISIONING_STATES),
                    )
                    .execution_options(autoflush=False)
                )
                light_rows = (await session.exec(stmt)).all()
                statuses_by_id = await resolve_worker_statuses(
                    session, [(row[0], row[1]) for row in light_rows]
                )
                rows = [(row[2], statuses_by_id.get(row[0])) for row in light_rows]
            else:
                stmt = select(Worker.cluster_id, raw_worker_status_text_column()).where(
                    Worker.deleted_at.is_(None),
                    Worker.state.not_in(_PROVISIONING_STATES),
                )
                rows = (await session.exec(stmt)).all()
            if len(rows) > 100:
                cpu_mem, gpu_vram = await asyncio.to_thread(
                    _accumulate_cluster_loads, rows
                )
            else:
                cpu_mem, gpu_vram = _accumulate_cluster_loads(rows)
            system_loads = _build_system_loads(cpu_mem, gpu_vram)
            session.add_all(system_loads)
            await session.commit()
            for sl in system_loads:
                session.expunge(sl)
            try:
                await self._cleanup_expired(session)
            except Exception as e:
                await session.rollback()
                logger.warning(f"Failed to clean up expired system loads: {e}")
            return system_loads

    async def start(self):
        while True:
            await asyncio.sleep(self.interval)
            try:
                await self._collect_once()
            except Exception as e:
                logger.error(f"Failed to collect system load: {e}")
