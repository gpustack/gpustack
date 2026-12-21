"""Validation rules for deployment-level and role-level volume mounts."""

import posixpath
import re
from typing import Dict, List, Optional, Sequence, Tuple

# Container mount targets reserved by the OS or GPUStack itself.
FORBIDDEN_MOUNT_PATHS = frozenset(
    {
        "/proc",
        "/sys",
        "/dev",
        "/gpustack",
        "/var/lib/gpustack",
    }
)

_DNS1123_LABEL_RE = re.compile(r"^[a-z0-9]([-a-z0-9]*[a-z0-9])?$")
_PVC_NAME_MAX_LEN = 253


def normalize_posix_path(path: str, *, field_name: str) -> str:
    """Validate and normalize an absolute POSIX path without traversal segments."""
    if not isinstance(path, str):
        raise ValueError(f"{field_name} must be a string.")
    raw = path.strip()
    if not raw:
        raise ValueError(f"{field_name} must not be empty.")
    if "\x00" in raw:
        raise ValueError(f"{field_name} must not contain null bytes.")
    if not raw.startswith("/"):
        raise ValueError(f"{field_name} must be an absolute path starting with '/'.")
    if ".." in raw.split("/"):
        raise ValueError(f"{field_name} must not contain '..' path segments.")
    normalized = posixpath.normpath(raw)
    if normalized.startswith("//"):
        normalized = "/" + normalized.lstrip("/")
    return normalized


def normalize_relative_sub_path(sub_path: str) -> str:
    """Validate and normalize a relative Kubernetes volumeMount subPath."""
    if not isinstance(sub_path, str):
        raise ValueError("sub_path must be a string.")
    raw = sub_path.strip()
    if not raw:
        raise ValueError("sub_path must not be empty when provided.")
    if "\x00" in raw:
        raise ValueError("sub_path must not contain null bytes.")
    if raw.startswith("/"):
        raise ValueError("sub_path must be a relative path.")
    segments = raw.split("/")
    if ".." in segments:
        raise ValueError("sub_path must not contain '..' path segments.")
    normalized = posixpath.normpath(raw)
    if normalized in ("", ".", "..") or normalized.startswith("../"):
        raise ValueError("sub_path must point to a valid relative path.")
    return normalized


def validate_pvc_name(claim_name: str) -> str:
    """Validate a Kubernetes PersistentVolumeClaim name (DNS-1123 subdomain)."""
    if not isinstance(claim_name, str):
        raise ValueError("claim_name must be a string.")
    name = claim_name.strip()
    if not name:
        raise ValueError("claim_name must not be empty.")
    labels = name.split(".")
    if len(name) > _PVC_NAME_MAX_LEN or not all(
        _DNS1123_LABEL_RE.fullmatch(label) for label in labels
    ):
        raise ValueError(
            f"Invalid claim_name '{name}': must be a valid DNS-1123 subdomain "
            "(dot-separated labels of lowercase alphanumeric characters or '-', "
            "each starting and ending with an alphanumeric character, max 253 characters)."
        )
    return name


def path_within_prefix(path: str, prefix: str) -> bool:
    """Return True when normalized POSIX `path` equals or lies under `prefix`."""
    if prefix == "/":
        return path.startswith("/")
    return path == prefix or path.startswith(f"{prefix}/")


def _paths_overlap(path_a: str, path_b: str) -> bool:
    """Return True when either normalized POSIX path contains the other."""
    return path_within_prefix(path_a, path_b) or path_within_prefix(path_b, path_a)


def is_forbidden_mount_path(normalized_path: str) -> bool:
    """Return True if a normalized container target path overlaps any reserved path."""
    if normalized_path == "/":
        return True
    return any(
        _paths_overlap(normalized_path, blocked) for blocked in FORBIDDEN_MOUNT_PATHS
    )


def validate_volume_mount_entry(mount) -> None:
    """Validate a single VolumeMount object in place (normalizing path fields)."""
    from gpustack.schemas.models import VolumeMountTypeEnum

    mount.mount_path = normalize_posix_path(mount.mount_path, field_name="mount_path")
    if is_forbidden_mount_path(mount.mount_path):
        raise ValueError(f"Container mount_path '{mount.mount_path}' is reserved.")

    if mount.type == VolumeMountTypeEnum.HOST_PATH:
        if not mount.host_path:
            raise ValueError("host_path is required when mount type is 'host_path'.")
        if mount.claim_name is not None:
            raise ValueError(
                "claim_name is not allowed when mount type is 'host_path'."
            )
        if mount.sub_path is not None:
            raise ValueError("sub_path is not allowed when mount type is 'host_path'.")
        mount.host_path = normalize_posix_path(mount.host_path, field_name="host_path")
        if mount.host_path == "/":
            raise ValueError("Host path '/' is not allowed.")
        return

    if mount.type == VolumeMountTypeEnum.PVC:
        if mount.host_path is not None:
            raise ValueError("host_path is not allowed when mount type is 'pvc'.")
        if not mount.claim_name:
            raise ValueError("claim_name is required when mount type is 'pvc'.")
        mount.claim_name = validate_pvc_name(mount.claim_name)
        if mount.sub_path is not None:
            if not mount.sub_path.strip():
                mount.sub_path = None
            else:
                mount.sub_path = normalize_relative_sub_path(mount.sub_path)
        return

    raise ValueError(f"Unsupported volume mount type: {mount.type}")


def _validate_mount_list_structure(mounts: Sequence, *, scope: str) -> None:
    seen_targets = set()
    for mount in mounts:
        validate_volume_mount_entry(mount)
        if mount.mount_path in seen_targets:
            raise ValueError(
                f"Duplicate volume mount_path '{mount.mount_path}' in {scope}."
            )
        seen_targets.add(mount.mount_path)


def _check_mount_against_cluster(
    mount,
    *,
    cluster,
    scope: str,
    require_cluster: bool = False,
) -> None:
    from gpustack.schemas.clusters import ClusterProvider
    from gpustack.schemas.models import VolumeMountTypeEnum

    if mount.type != VolumeMountTypeEnum.PVC:
        return

    if cluster is None:
        if require_cluster:
            raise ValueError(
                f"A valid target cluster is required to validate PVC mounts ({scope})."
            )
        return

    if cluster.provider != ClusterProvider.Kubernetes:
        raise ValueError(
            f"PVC volume mount '{mount.claim_name}' in {scope} is only "
            "supported on Kubernetes clusters."
        )


def _extract_plan_router(pd_plan) -> Tuple[Optional[object], Optional[object]]:
    """Extract (router_executable, mode_router_spec) from a PDDeploymentPlan or dict."""
    if pd_plan is None:
        return None, None
    if isinstance(pd_plan, dict):
        roles = pd_plan.get("roles") or {}
        executable = roles.get("router") if isinstance(roles, dict) else None
        mode_spec = pd_plan.get("mode_spec")
        router = (
            mode_spec.get("router")
            if isinstance(mode_spec, dict)
            else getattr(mode_spec, "router", None)
        )
        return executable, router
    roles = getattr(pd_plan, "roles", None)
    executable = roles.get("router") if isinstance(roles, dict) else None
    mode_spec = getattr(pd_plan, "mode_spec", None)
    router = getattr(mode_spec, "router", None) if mode_spec is not None else None
    return executable, router


def _is_motor_router(effective, role, executable=None, router=None) -> bool:
    """Return True when the router role launches through MotorServer without mounts."""
    if router is not None:
        adapter = (
            router.get("adapter")
            if isinstance(router, dict)
            else getattr(router, "adapter", None)
        )
        if adapter == "motor_v1":
            return True
    if executable is not None:
        exec_backend = (
            executable.get("backend")
            if isinstance(executable, dict)
            else getattr(executable, "backend", None)
        )
        if exec_backend == "MindIE-Motor":
            return True
    if getattr(role, "backend", None) == "MindIE-Motor":
        return True
    frozen_mode = getattr(effective, "_frozen_pd_mode", None)
    frozen_router = getattr(frozen_mode, "router", None) if frozen_mode else None
    return getattr(frozen_router, "adapter", None) == "motor_v1"


def _role_forbids_volume_mounts(effective, role, *, pd_plan=None) -> bool:
    """Return True when a PD role runs in an isolated container that ignores mounts."""
    from gpustack.schemas.models import RoleNameEnum
    from gpustack.utils.pd_router_launch import (
        is_isolated_catalog_router,
        is_isolated_router_executable,
    )

    if role.name == RoleNameEnum.KV_CONDUCTOR:
        return True
    if role.name != RoleNameEnum.ROUTER:
        return False
    if pd_plan is not None:
        executable, router = _extract_plan_router(pd_plan)
        if _is_motor_router(effective, role, executable=executable, router=router):
            return True
        if executable is not None and router is not None:
            return is_isolated_router_executable(executable, router)
    if _is_motor_router(effective, role):
        return True
    return is_isolated_catalog_router(effective, role.name)


def has_configured_volume_mounts(model, *, pd_plan=None) -> bool:
    """Return True if the model or any of its roles declares volume mounts."""
    mounts = getattr(model, "volume_mounts", None)
    if isinstance(mounts, (list, tuple)) and len(mounts) > 0:
        return True
    roles = getattr(model, "roles", None)
    if isinstance(roles, (list, tuple)):
        for role in roles:
            role_mounts = getattr(role, "volume_mounts", None)
            if isinstance(role_mounts, (list, tuple)):
                if len(role_mounts) > 0 or _role_forbids_volume_mounts(
                    model, role, pd_plan=pd_plan
                ):
                    return True
    return False


def _extract_role_host_files(effective, pd_plan=None) -> Dict[str, List[str]]:
    """Extract per-role required recipe host_files from a PD plan or built-in mode."""
    mode_spec = None
    if pd_plan is not None:
        mode_spec = (
            pd_plan.get("mode_spec")
            if isinstance(pd_plan, dict)
            else getattr(pd_plan, "mode_spec", None)
        )
    if mode_spec is None:
        from gpustack.server.pd.mode_catalog import pd_mode_for_model

        mode_spec = pd_mode_for_model(effective)
    if mode_spec is None:
        return {}
    mode_roles = (
        mode_spec.get("roles")
        if isinstance(mode_spec, dict)
        else getattr(mode_spec, "roles", None)
    )
    result: Dict[str, List[str]] = {}
    if isinstance(mode_roles, dict):
        for role_name, role_spec in mode_roles.items():
            host_files = (
                role_spec.get("host_files")
                if isinstance(role_spec, dict)
                else getattr(role_spec, "host_files", None)
            )
            if host_files:
                result[str(role_name)] = list(host_files)
    return result


def validate_mount_host_file_collisions(
    mount_paths: Sequence[str],
    host_files: Sequence[str],
    *,
    scope: Optional[str] = None,
) -> None:
    """Reject configured container mount paths that collide with required PD host files."""
    if not mount_paths or not host_files:
        return
    normalized_targets = [posixpath.normpath(path) for path in mount_paths]
    scope_suffix = f" in {scope}" if scope else ""
    for file_path in host_files:
        norm_file = posixpath.normpath(file_path)
        for target in normalized_targets:
            if _paths_overlap(target, norm_file):
                raise ValueError(
                    f"Configured volume mount '{target}'{scope_suffix} conflicts "
                    f"with required PD recipe host file '{norm_file}'."
                )


def apply_pd_resolution_volume_mount_validation(
    resolution,
    deployment,
    *,
    cluster,
    require_cluster: bool = True,
) -> None:
    """Validate deployment volume mounts against a resolved PD plan before signing."""
    if resolution.plan is None:
        return
    from gpustack.schemas.pd_mode_resolution import PDResolutionReason

    try:
        validate_deployment_volume_mounts(
            deployment,
            cluster=cluster,
            require_cluster=require_cluster,
            pd_plan=resolution.plan,
        )
    except ValueError as exc:
        resolution.status = "mismatch"
        resolution.plan = None
        resolution.reasons.insert(
            0,
            PDResolutionReason(
                code="invalid_volume_mounts",
                setting="volume_mounts",
                message=str(exc),
            ),
        )


def validate_deployment_volume_mounts(
    effective,
    *,
    cluster=None,
    require_cluster: bool = False,
    pd_plan=None,
) -> None:
    """Validate deployment-level and per-role volume mounts."""
    model_mounts = getattr(effective, "volume_mounts", None) or []
    if model_mounts:
        _validate_mount_list_structure(model_mounts, scope="deployment")
        for mount in model_mounts:
            _check_mount_against_cluster(
                mount,
                cluster=cluster,
                scope="deployment",
                require_cluster=require_cluster,
            )

    roles = getattr(effective, "roles", None) or []
    role_host_files = _extract_role_host_files(effective, pd_plan=pd_plan)
    for role in roles:
        forbids = _role_forbids_volume_mounts(effective, role, pd_plan=pd_plan)
        if role.volume_mounts is not None:
            if forbids:
                raise ValueError(
                    f"Role '{role.name}' runs in an isolated container and does not "
                    "support explicit volume_mounts."
                )
            scope = f"role '{role.name}'"
            if role.volume_mounts:
                _validate_mount_list_structure(role.volume_mounts, scope=scope)
                for mount in role.volume_mounts:
                    _check_mount_against_cluster(
                        mount,
                        cluster=cluster,
                        scope=scope,
                        require_cluster=require_cluster,
                    )
        if not forbids and role_host_files:
            host_files = role_host_files.get(str(role.name))
            effective_mounts = (
                model_mounts
                if role.volume_mounts is None
                else (role.volume_mounts or [])
            )
            if host_files and effective_mounts:
                validate_mount_host_file_collisions(
                    [mount.mount_path for mount in effective_mounts],
                    host_files,
                    scope=f"role '{role.name}'",
                )
