import asyncio
import json
import time
from types import SimpleNamespace
from typing import Any, Dict, Optional, Sequence, Set, Tuple

from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.schemas.workers import Worker, WorkerStateEnum
from gpustack.mixins.active_record import register_post_commit_hook
from gpustack.server.bus import event_bus, event_field
from gpustack.server.cache import register_cache_clear_hook
from gpustack.server.cluster_load import (
    fresh_worker_cache_session,
    resolve_worker_statuses,
    session_dialect_name,
    worker_cache_version,
)
from gpustack.utils.gpu_config import is_gpu_in_maintenance

_CLUSTER_VENDORS_CACHE_TTL_SECONDS = 5.0
_CLUSTER_VENDORS_CACHE_THRESHOLD = 100
_CLUSTER_VENDORS_TTL_CACHE: Dict[int, Tuple[float, Set[str]]] = {}


def invalidate_cluster_vendors_cache(cluster_id: Optional[int] = None) -> None:
    if cluster_id is None:
        _CLUSTER_VENDORS_TTL_CACHE.clear()
    else:
        _CLUSTER_VENDORS_TTL_CACHE.pop(cluster_id, None)


def _invalidate_cluster_vendors_on_worker_event(event: Any) -> None:
    changed = getattr(event, "changed_fields", None)
    if isinstance(changed, dict) and "cluster_id" in changed:
        invalidate_cluster_vendors_cache(None)
        return
    cluster_id = event_field(getattr(event, "data", None), "cluster_id")
    invalidate_cluster_vendors_cache(
        cluster_id if isinstance(cluster_id, int) else None
    )


register_post_commit_hook("worker", _invalidate_cluster_vendors_on_worker_event)
event_bus.add_remote_event_listener(
    "worker", _invalidate_cluster_vendors_on_worker_event
)
register_cache_clear_hook(invalidate_cluster_vendors_cache)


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
        now = time.monotonic()
        cached = _CLUSTER_VENDORS_TTL_CACHE.get(cluster_id)
        if (
            cached is not None
            and (now - cached[0]) < _CLUSTER_VENDORS_CACHE_TTL_SECONDS
        ):
            return set(cached[1])
        async with fresh_worker_cache_session(session) as (
            read_session,
            captured_version,
        ):
            res = await read_session.exec(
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
                read_session, [(row[0], row[1]) for row in light_rows]
            )
        rows = [(row[2], statuses_by_id.get(row[0])) for row in light_rows]
        if len(rows) > _CLUSTER_VENDORS_CACHE_THRESHOLD:
            vendors = await asyncio.to_thread(_extract_vendors_from_raw_rows, rows)
            if (
                captured_version is not None
                and worker_cache_version() == captured_version
            ):
                _CLUSTER_VENDORS_TTL_CACHE[cluster_id] = (
                    time.monotonic(),
                    set(vendors),
                )
            else:
                _CLUSTER_VENDORS_TTL_CACHE.pop(cluster_id, None)
        else:
            vendors = _extract_vendors_from_raw_rows(rows)
            _CLUSTER_VENDORS_TTL_CACHE.pop(cluster_id, None)
        return vendors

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
