"""Check PD role platform and Worker execution capabilities."""

from typing import List, Optional, Tuple

from gpustack.schemas.models import RoleNameEnum, find_role
from gpustack.schemas.pd_mode_resolution import PDResolvedRole
from gpustack.schemas.workers import (
    PD_CONFIGURED_KV_CONDUCTOR,
    PD_FROZEN_BACKEND_FAMILY,
    Worker,
)
from gpustack.utils.gpu import copy_worker_with_gpu_devices
from gpustack.utils.motor_kv_conductor import KV_CONDUCTOR_PLATFORM, kv_conductor_host
from gpustack.utils.platform import normalize_architecture


def role_artifact_platform(model, role: Optional[str]) -> Optional[str]:
    frozen_platforms = getattr(model, '_frozen_pd_role_platforms', {})
    platform = frozen_platforms.get(role)
    if platform is None and role == RoleNameEnum.KV_CONDUCTOR:
        spec = find_role(model, role)
        if spec is not None and not spec.image_name:
            return frozen_platforms.get(RoleNameEnum.ROUTER) or KV_CONDUCTOR_PLATFORM
    return platform


_DEFAULT_PLATFORM_VARIANTS = {
    ('arm64', 'v8'),
    ('amd64', 'v1'),
}


def normalize_artifact_platform(platform: str) -> Optional[str]:
    """Normalize an OCI `os/arch(/variant)` string for Worker comparison."""
    parts = platform.strip().lower().split('/')
    if len(parts) not in (2, 3) or any(not part for part in parts):
        return None
    system = parts[0]
    architecture = normalize_architecture(parts[1])
    variant = parts[2] if len(parts) == 3 else None
    if variant and (architecture, variant) not in _DEFAULT_PLATFORM_VARIANTS:
        return f'{system}/{architecture}/{variant}'
    return f'{system}/{architecture}'


def worker_matches_artifact_platform(worker: Worker, platform: Optional[str]) -> bool:
    """Require a known match for pinned platforms; preserve unpinned placement."""
    if not platform:
        return True
    expected = normalize_artifact_platform(platform)
    if expected is None:
        return False
    kernel = getattr(getattr(worker, 'status', None), 'kernel', None)
    name = getattr(kernel, 'name', None)
    arch = getattr(kernel, 'architecture', None)
    if not name or not arch:
        return False
    system = name.strip().lower()
    architecture = normalize_architecture(arch.strip())
    return f'{system}/{architecture}' == expected


def worker_matches_kv_conductor(model, worker: Worker) -> bool:
    """Require a reachable address and the configured runtime when requested."""
    if not kv_conductor_host(getattr(worker, 'ip', None)):
        return False
    configured = getattr(model, '_configured_kv_conductor', None)
    if configured is None:
        configured = find_role(model, RoleNameEnum.KV_CONDUCTOR) is not None
    status = getattr(worker, 'status', None)
    features = getattr(status, 'pd_execution_features', None) or []
    return not configured or PD_CONFIGURED_KV_CONDUCTOR in features


def worker_for_bound_engine(worker: Worker, engine: PDResolvedRole) -> Optional[Worker]:
    """Keep only devices compatible with the pinned image on a capable Worker."""
    status = getattr(worker, "status", None)
    if PD_FROZEN_BACKEND_FAMILY not in (
        getattr(status, "pd_execution_features", None) or []
    ):
        return None
    if not engine.backend_frameworks:
        return worker
    devices = getattr(status, "gpu_devices", None) or []
    matched = [
        device
        for device in devices
        if (getattr(device, "type", None) or "").strip().lower()
        in engine.backend_frameworks
    ]
    if not matched:
        return None
    if len(matched) == len(devices):
        return worker
    return copy_worker_with_gpu_devices(worker, matched)


def filter_pd_artifact_workers(
    model, role: Optional[str], workers: List[Worker]
) -> Tuple[List[Worker], List[str]]:
    platform = role_artifact_platform(model, role)
    eligible, messages = workers, []
    engine = getattr(model, "_frozen_pd_engine_roles", {}).get(role)
    if engine:
        eligible = [
            matched
            for worker in eligible
            if (matched := worker_for_bound_engine(worker, engine)) is not None
        ]
        if len(eligible) != len(workers):
            messages.append(
                f"Matched {len(eligible)}/{len(workers)} Workers for '{role}' "
                "with support for the planned engine family and image framework."
            )
    if platform:
        eligible = [
            worker
            for worker in eligible
            if worker_matches_artifact_platform(worker, platform)
        ]
        messages.append(
            f"Matched {len(eligible)}/{len(workers)} Workers for '{role}' "
            f"image platform {platform}."
        )
    if role == RoleNameEnum.KV_CONDUCTOR:
        matched = [
            worker for worker in eligible if worker_matches_kv_conductor(model, worker)
        ]
        if len(matched) != len(eligible):
            messages.append(
                f"Matched {len(matched)}/{len(eligible)} Workers with a routable "
                "IPv4 address and the required KV Conductor runtime."
            )
        eligible = matched
    return eligible, messages
