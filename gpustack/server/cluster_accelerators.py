import asyncio
import json
from types import SimpleNamespace
from typing import Any, Optional, Sequence, Set, Tuple

from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.schemas.workers import Worker, WorkerStateEnum
from gpustack.server.cluster_load import resolve_worker_statuses
from gpustack.server.worker_derived_cache import (
    WorkerDerivedCache,
    session_dialect_name,
)
from gpustack.utils.gpu_config import is_gpu_in_maintenance

_CLUSTER_VENDORS_CACHE_TTL_SECONDS = 5.0
_CLUSTER_VENDORS_CACHE_THRESHOLD = 100
_CLUSTER_VENDORS_STORE: WorkerDerivedCache[int, Set[str]] = WorkerDerivedCache(
    ttl=_CLUSTER_VENDORS_CACHE_TTL_SECONDS,
    max_entries=None,
    cluster_id_matcher=lambda key, cid: key == cid,
)
_CLUSTER_VENDORS_TTL_CACHE = _CLUSTER_VENDORS_STORE.entries


def invalidate_cluster_vendors_cache(cluster_id: Optional[int] = None) -> None:
    _CLUSTER_VENDORS_STORE.invalidate(cluster_id)


def _extract_vendors_from_raw_rows(rows: Sequence[Tuple[Any, Any]]) -> Set[str]:
    vendors: Set[str] = set()
    for gpu_device_configs, raw_status in rows:
        if not raw_status:
            continue
        if isinstance(raw_status, str):
            try:
                status = json.loads(raw_status)
            except Exception:
                continue
            devices = status.get("gpu_devices") if isinstance(status, dict) else None
        elif isinstance(raw_status, dict):
            devices = raw_status.get("gpu_devices")
        else:
            devices = getattr(raw_status, "gpu_devices", None)
        if not isinstance(devices, list):
            continue
        worker_stub = (
            SimpleNamespace(gpu_device_configs=gpu_device_configs)
            if gpu_device_configs
            else None
        )
        for device in devices:
            if device is None:
                continue
            vendor = (
                device.get("vendor")
                if isinstance(device, dict)
                else getattr(device, "vendor", None)
            )
            if vendor and (
                worker_stub is None or not is_gpu_in_maintenance(worker_stub, device)
            ):
                vendors.add(str(vendor).lower())
    return vendors


async def cluster_vendors(session: AsyncSession, cluster_id: Optional[int]) -> Set[str]:
    """Accelerator manufacturer slugs the cluster's ready workers report.

    One implementation for the two callers that must not disagree: the
    resolver that derives a PD recipe, and the request-time check that refuses
    one. Two copies of "what does this cluster have" would drift, and the
    failure would be a deployment the API accepted and the scheduler then
    found unplaceable.

    An empty set means **unknown**, not "no accelerators": a cluster whose
    workers have not reported devices yet reads the same as one with none, and
    neither may be judged as unable to run anything. Callers leave that case
    to scheduling.
    """
    if cluster_id is None:
        return set()

    if session_dialect_name(session):

        async def _load() -> Tuple[Set[str], bool]:
            res = await session.exec(
                select(
                    Worker.id,
                    Worker.updated_at,
                    Worker.gpu_device_configs,
                )
                .where(
                    Worker.cluster_id == cluster_id,
                    Worker.state == WorkerStateEnum.READY,
                    Worker.deleted_at.is_(None),
                )
                .execution_options(autoflush=False)
            )
            light_rows = list(res.all()) if res is not None else []
            statuses_by_id = await resolve_worker_statuses(
                session, [(row[0], row[1]) for row in light_rows]
            )
            rows = [(row[2], statuses_by_id.get(row[0])) for row in light_rows]
            if len(rows) > _CLUSTER_VENDORS_CACHE_THRESHOLD:
                vendors = await asyncio.to_thread(_extract_vendors_from_raw_rows, rows)
                return set(vendors), True
            return _extract_vendors_from_raw_rows(rows), False

        vendors = await _CLUSTER_VENDORS_STORE.get_or_load(
            session,
            cluster_id,
            _load,
            allow_commit=False,
            singleflight=False,
        )
        return set(vendors)

    # Ready only. A worker that has gone NOT_READY or ERROR keeps the GPU
    # telemetry it last reported, so counting it would keep a vendor
    # "available" after the last worker that could run it went away -- and
    # both callers turn that into a recipe the scheduler cannot then place.
    workers = await Worker.all_by_fields(
        session,
        fields={"cluster_id": cluster_id, "state": WorkerStateEnum.READY},
        extra_conditions=[Worker.deleted_at.is_(None)],
    )
    return {
        (device.vendor or "").lower()
        for worker in workers
        for device in (
            worker.status.gpu_devices
            if worker.status and worker.status.gpu_devices
            else []
        )
        if device.vendor and not is_gpu_in_maintenance(worker, device)
    }
