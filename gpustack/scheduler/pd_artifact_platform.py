"""Check PD role platform and Worker execution capabilities."""

from typing import List, Optional, Tuple

from gpustack.schemas.inference_backend import (
    KV_CONDUCTOR_PLATFORM,
    KV_CONDUCTOR_VERSION,
    is_built_in_kv_conductor,
)
from gpustack.schemas.models import RoleNameEnum, find_role
from gpustack.schemas.workers import PD_CONFIGURED_KV_CONDUCTOR, Worker
from gpustack.utils.motor_kv_conductor import kv_conductor_host
from gpustack.utils.platform import normalize_architecture


def role_artifact_platform(model, role: Optional[str]) -> Optional[str]:
    platform = getattr(model, '_frozen_pd_role_platforms', {}).get(role)
    if platform is None and role == RoleNameEnum.KV_CONDUCTOR:
        spec = find_role(model, role)
        if (
            spec is not None
            and (spec.backend is None or is_built_in_kv_conductor(spec.backend))
            and spec.backend_version in (None, KV_CONDUCTOR_VERSION)
            and not spec.image_name
        ):
            return KV_CONDUCTOR_PLATFORM
    return platform


def worker_matches_artifact_platform(worker: Worker, platform: Optional[str]) -> bool:
    """Require a known match for pinned platforms; preserve unpinned placement."""
    if not platform:
        return True
    kernel = getattr(getattr(worker, 'status', None), 'kernel', None)
    name = getattr(kernel, 'name', None)
    arch = getattr(kernel, 'architecture', None)
    if not name or not arch:
        return False
    system = name.lower()
    architecture = normalize_architecture(arch)
    expected = platform.lower()
    if expected == 'linux/arm64/v8':
        expected = 'linux/arm64'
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


def filter_pd_artifact_workers(
    model, role: Optional[str], workers: List[Worker]
) -> Tuple[List[Worker], List[str]]:
    platform = role_artifact_platform(model, role)
    eligible, messages = workers, []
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
