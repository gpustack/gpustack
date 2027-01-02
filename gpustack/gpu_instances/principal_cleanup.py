import asyncio
from dataclasses import dataclass
import http
import logging
from typing import Any, List, Optional, Sequence, Set, Tuple

from kubernetes_asyncio import client
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import (
    ConflictException,
    ServiceUnavailableException,
)
from gpustack.config.config import Config, get_global_config
from gpustack.gpu_instances.cluster_apis import ClusterOps
from gpustack.gpu_instances.cluster_apis_util import (
    DEFAULT_SYSTEM_NAMESPACE,
    get_namespace_name,
    principal_namespace_identifier,
)
from gpustack.schemas.clusters import Cluster, ClusterProvider
from gpustack.schemas.gpu_instance_persistent_volume_types import (
    GPUInstancePersistentVolumeType,
)
from gpustack.schemas.gpu_instance_persistent_volumes import (
    GPUInstancePersistentVolume,
)
from gpustack.schemas.gpu_instances import GPUInstance
from gpustack.schemas.principals import (
    PLATFORM_PRINCIPAL_NAME,
    Principal,
    PrincipalType,
)
from gpustack.schemas.workers import Worker, WorkerStateEnum

logger = logging.getLogger(__name__)

NAMESPACE_DELETE_TIMEOUT = 15.0
NAMESPACE_DELETE_CONCURRENCY = 8

_USER_GPU_SERVICE_BLOCKER_MODELS = (
    (GPUInstance, "gpu_instances"),
    (GPUInstancePersistentVolume, "gpu_instance_persistent_volumes"),
    (GPUInstancePersistentVolumeType, "gpu_instance_persistent_volume_types"),
)


@dataclass(frozen=True)
class _CleanupTarget:
    """Snapshot of cluster fields needed for Kubernetes calls after releasing DB state."""

    cluster_id: int
    cluster_name: str
    registration_token: str
    system_namespace: str


async def user_gpu_service_blockers(
    session: AsyncSession, owner_principal_id: int
) -> List[str]:
    """Return GPU Service resource types that still block deleting a user.

    Rows in ``status.phase == "Deleting"`` keep ``deleted_at IS NULL`` until
    their finalizers finish, so filtering on ``deleted_at IS NULL`` covers both
    active and finalizing resources.
    """
    blockers: List[str] = []
    for model_cls, label in _USER_GPU_SERVICE_BLOCKER_MODELS:
        stmt = (
            select(model_cls.id)
            .where(
                model_cls.owner_principal_id == owner_principal_id,
                model_cls.deleted_at.is_(None),
            )
            .limit(1)
        )
        if (await session.exec(stmt)).first() is not None:
            blockers.append(label)
    return blockers


def _static_protected_namespaces(cfg: Optional[Config]) -> Set[str]:
    """Return system namespaces that must never be deleted on principal teardown."""
    protected: Set[str] = {
        get_namespace_name(PLATFORM_PRINCIPAL_NAME),
        DEFAULT_SYSTEM_NAMESPACE,
    }
    if cfg is not None:
        if cfg.namespace:
            protected.add(cfg.namespace)
        if callable(getattr(cfg, "get_namespace", None)):
            resolved = cfg.get_namespace()
            if resolved:
                protected.add(resolved)
    return protected


def _cluster_system_namespace(cluster: Cluster, cfg: Optional[Config]) -> str:
    """Resolve the system namespace where a Kubernetes cluster's components run."""
    k8s_options = cluster.k8s_options
    cluster_ns: Optional[str] = None
    if isinstance(k8s_options, dict):
        cluster_ns = k8s_options.get("namespace")
    elif k8s_options is not None:
        cluster_ns = getattr(k8s_options, "namespace", None)
    cfg_ns = cfg.namespace if cfg is not None else None
    return cluster_ns or cfg_ns or DEFAULT_SYSTEM_NAMESPACE


def _format_k8s_error(exc: BaseException) -> str:
    """Format a Kubernetes or transport exception into a concise, safe reason.

    ``ApiException`` exposes raw proxy response bodies and headers in ``str(exc)``,
    so only the HTTP status code and reason phrase are included.
    """
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
        return "request timed out"
    if isinstance(exc, client.exceptions.ApiException):
        parts = ["HTTP"]
        if exc.status is not None:
            parts.append(str(exc.status))
        if exc.reason:
            parts.append(str(exc.reason))
        return " ".join(parts)
    raw = str(exc).strip()
    first_line = raw.splitlines()[0] if raw else ""
    if first_line:
        return f"{type(exc).__name__}: {first_line}"
    return type(exc).__name__


def _resolve_server_api_port(
    server_api_port: Optional[int], cfg: Optional[Config]
) -> int:
    """Determine the local server API port used to reach the cluster proxy."""
    if server_api_port is not None:
        return server_api_port
    if cfg is not None and callable(getattr(cfg, "get_api_port", None)):
        port = cfg.get_api_port()
        if port is not None:
            return port
    raise ServiceUnavailableException(
        message="Unable to determine server API port for Kubernetes namespace cleanup."
    )


async def _classify_clusters(
    session: AsyncSession, clusters: Sequence[Cluster]
) -> Tuple[List[Cluster], List[Cluster], List[Cluster]]:
    """Partition live Kubernetes clusters into ready, empty, and offline groups.

    Uses a three-column projection on ``Worker`` to avoid hydrating the large
    ``Worker.status`` JSON payload.
    """
    cluster_ids = [c.id for c in clusters if c.id is not None]
    if not cluster_ids:
        return [], [], []

    rows = (
        await session.exec(
            select(Worker.cluster_id, Worker.state, Worker.deleted_at).where(
                Worker.cluster_id.in_(cluster_ids)
            )
        )
    ).all()

    clusters_with_workers: Set[int] = set()
    clusters_with_ready_workers: Set[int] = set()
    for cluster_id, state, deleted_at in rows:
        if cluster_id is None:
            continue
        clusters_with_workers.add(cluster_id)
        if deleted_at is None and state == WorkerStateEnum.READY:
            clusters_with_ready_workers.add(cluster_id)

    ready_targets: List[Cluster] = []
    no_worker_clusters: List[Cluster] = []
    offline_clusters: List[Cluster] = []
    for cluster in clusters:
        if cluster.id in clusters_with_ready_workers:
            ready_targets.append(cluster)
        elif cluster.id not in clusters_with_workers:
            no_worker_clusters.append(cluster)
        else:
            offline_clusters.append(cluster)

    return ready_targets, no_worker_clusters, offline_clusters


def _matching_status_cluster_ids(status: Any, target_cluster_ids: Set[int]) -> Set[int]:
    """Return cluster IDs in ``target_cluster_ids`` referenced by a PV/PVT status."""
    if status is None or not target_cluster_ids:
        return set()

    if isinstance(status, dict):
        finalizing = status.get("finalizing")
        unreachable_since = status.get("unreachable_since") or status.get(
            "unreachableSince"
        )
    else:
        finalizing = getattr(status, "finalizing", None)
        unreachable_since = getattr(status, "unreachable_since", None)

    candidates: List[Any] = []
    if isinstance(finalizing, (list, tuple, set)):
        candidates.extend(finalizing)
    if isinstance(unreachable_since, dict):
        candidates.extend(unreachable_since.keys())

    matched: Set[int] = set()
    for cid in candidates:
        if isinstance(cid, bool):
            continue
        if isinstance(cid, int):
            parsed = cid
        elif isinstance(cid, str):
            try:
                parsed = int(cid)
            except ValueError:
                continue
        else:
            continue
        if parsed in target_cluster_ids:
            matched.add(parsed)
    return matched


async def _offline_cluster_ids_with_resources(
    session: AsyncSession, principal_id: int, offline_cluster_ids: Set[int]
) -> Set[int]:
    """Return offline cluster IDs still referenced by the principal's DB resources."""
    if not offline_cluster_ids:
        return set()

    blocked: Set[int] = set(
        cid
        for cid in (
            await session.exec(
                select(GPUInstance.cluster_id).where(
                    GPUInstance.owner_principal_id == principal_id,
                    GPUInstance.deleted_at.is_(None),
                    GPUInstance.cluster_id.in_(offline_cluster_ids),
                )
            )
        ).all()
        if cid is not None
    )

    for model_cls in (GPUInstancePersistentVolume, GPUInstancePersistentVolumeType):
        statuses = (
            await session.exec(
                select(model_cls.status).where(
                    model_cls.owner_principal_id == principal_id,
                    model_cls.deleted_at.is_(None),
                    model_cls.status.is_not(None),
                )
            )
        ).all()
        for status in statuses:
            blocked.update(_matching_status_cluster_ids(status, offline_cluster_ids))

    return blocked


async def _handle_unready_clusters(
    session: AsyncSession,
    principal: Principal,
    namespace: str,
    no_worker_clusters: Sequence[Cluster],
    offline_clusters: Sequence[Cluster],
) -> None:
    """Fail with 503 if any unready cluster holds principal resources, else log skips."""
    unready_clusters = [*no_worker_clusters, *offline_clusters]
    if not unready_clusters:
        return

    unready_ids = {c.id for c in unready_clusters if c.id is not None}
    blocked_ids: Set[int] = set()
    if principal.id is not None:
        blocked_ids = await _offline_cluster_ids_with_resources(
            session, principal.id, unready_ids
        )

    if blocked_ids:
        blocked_names = [c.name for c in unready_clusters if c.id in blocked_ids]
        raise ServiceUnavailableException(
            message=(
                f"Cannot clean up namespace '{namespace}': unreachable Kubernetes "
                f"cluster(s) {', '.join(blocked_names)} still have resources owned "
                f"by principal '{principal.name}'."
            )
        )

    if no_worker_clusters:
        logger.info(
            "Skipping namespace '%s' cleanup on Kubernetes cluster(s) with no "
            "registered workers: %s",
            namespace,
            ", ".join(c.name for c in no_worker_clusters),
        )

    if offline_clusters:
        logger.warning(
            "Skipping namespace '%s' cleanup on unreachable Kubernetes cluster(s) "
            "with no active READY workers: %s",
            namespace,
            ", ".join(c.name for c in offline_clusters),
        )


async def _probe_targets(
    targets: Sequence[_CleanupTarget],
    *,
    namespace: str,
    identifier: str,
    server_api_port: int,
) -> List[_CleanupTarget]:
    """Phase 1: probe all target clusters concurrently and return those where the namespace exists."""
    semaphore = asyncio.Semaphore(NAMESPACE_DELETE_CONCURRENCY)

    async def _probe_one(target: _CleanupTarget) -> Tuple[_CleanupTarget, bool]:
        async with semaphore:
            async with ClusterOps(
                server_api_port=server_api_port,
                cluster_id=target.cluster_id,
                cluster_registration_token=target.registration_token,
                cluster_owner_principal_identifier=identifier,
                system_namespace=target.system_namespace,
            ) as ops:
                exists = await asyncio.wait_for(
                    ops.namespace_exists(namespace),
                    timeout=NAMESPACE_DELETE_TIMEOUT,
                )
                return target, exists

    results = await asyncio.gather(
        *(_probe_one(target) for target in targets),
        return_exceptions=True,
    )

    existing_targets: List[_CleanupTarget] = []
    failures: List[str] = []
    for target, result in zip(targets, results):
        if isinstance(result, asyncio.CancelledError):
            raise result
        if isinstance(result, BaseException):
            failures.append(f"{target.cluster_name}: {_format_k8s_error(result)}")
            continue
        matched_target, exists = result
        if exists:
            existing_targets.append(matched_target)

    if failures:
        raise ServiceUnavailableException(
            message=(
                f"Failed to probe namespace '{namespace}' before deletion: "
                f"{'; '.join(failures)}"
            )
        )

    return existing_targets


async def _delete_targets(
    targets: Sequence[_CleanupTarget],
    *,
    namespace: str,
    identifier: str,
    server_api_port: int,
) -> None:
    """Phase 2: delete the namespace concurrently across clusters confirmed in Phase 1."""
    if not targets:
        return

    semaphore = asyncio.Semaphore(NAMESPACE_DELETE_CONCURRENCY)

    async def _delete_one(target: _CleanupTarget) -> None:
        async with semaphore:
            async with ClusterOps(
                server_api_port=server_api_port,
                cluster_id=target.cluster_id,
                cluster_registration_token=target.registration_token,
                cluster_owner_principal_identifier=identifier,
                system_namespace=target.system_namespace,
            ) as ops:
                try:
                    await asyncio.wait_for(
                        ops.delete_namespace(namespace),
                        timeout=NAMESPACE_DELETE_TIMEOUT,
                    )
                except client.exceptions.ApiException as e:
                    if e.status != http.HTTPStatus.NOT_FOUND:
                        raise

    results = await asyncio.gather(
        *(_delete_one(target) for target in targets),
        return_exceptions=True,
    )

    failures: List[str] = []
    for target, result in zip(targets, results):
        if isinstance(result, asyncio.CancelledError):
            raise result
        if isinstance(result, BaseException):
            failures.append(f"{target.cluster_name}: {_format_k8s_error(result)}")

    if failures:
        raise ServiceUnavailableException(
            message=(f"Failed to delete namespace '{namespace}': {'; '.join(failures)}")
        )


def _validate_cleanup_principal(principal: Principal) -> None:
    """Validate that ``principal`` is a user or org with a valid namespace identity."""
    if principal.kind not in (PrincipalType.USER, PrincipalType.ORG):
        raise ValueError(
            f"Unsupported principal kind for namespace cleanup: {principal.kind!r}."
        )
    if principal.kind == PrincipalType.USER and principal.id is None:
        raise ValueError("Cannot determine namespace for USER principal without an id.")
    if principal.kind == PrincipalType.ORG and not (
        principal.name and principal.name.strip()
    ):
        raise ValueError(
            "Cannot determine namespace for ORG principal without a non-empty name."
        )


async def delete_principal_namespaces(
    session: AsyncSession,
    principal: Principal,
    *,
    server_api_port: Optional[int] = None,
) -> None:
    """Delete a principal's Kubernetes namespace across all reachable Kubernetes clusters.

    Enforces static and per-cluster system-namespace guards before issuing any
    Kubernetes API request, releases any open DB read transaction before making
    loopback proxy calls, and runs a two-phase probe-before-delete pass so a
    probe failure aborts before any cluster's namespace is removed.
    """
    _validate_cleanup_principal(principal)
    identifier = principal_namespace_identifier(principal)
    namespace = get_namespace_name(identifier)

    cfg = get_global_config()
    if namespace in _static_protected_namespaces(cfg):
        raise ConflictException(
            message=(
                f"Refusing to delete protected system namespace '{namespace}' "
                f"for principal '{principal.name}'."
            )
        )

    clusters = (
        await session.exec(
            select(Cluster).where(
                Cluster.provider == ClusterProvider.Kubernetes,
                Cluster.deleted_at.is_(None),
            )
        )
    ).all()
    if not clusters:
        return

    cluster_system_namespaces = {}
    for cluster in clusters:
        sys_ns = _cluster_system_namespace(cluster, cfg)
        if namespace == sys_ns:
            raise ConflictException(
                message=(
                    f"Refusing to delete namespace '{namespace}' because it is "
                    f"the system namespace of cluster '{cluster.name}'."
                )
            )
        cluster_system_namespaces[cluster.id] = sys_ns

    ready_targets, no_worker_clusters, offline_clusters = await _classify_clusters(
        session, clusters
    )

    await _handle_unready_clusters(
        session, principal, namespace, no_worker_clusters, offline_clusters
    )

    if not ready_targets:
        return

    resolved_port = _resolve_server_api_port(server_api_port, cfg)
    targets = [
        _CleanupTarget(
            cluster_id=cluster.id,
            cluster_name=cluster.name,
            registration_token=cluster.registration_token or "",
            system_namespace=cluster_system_namespaces[cluster.id],
        )
        for cluster in ready_targets
        if cluster.id is not None
    ]

    # Release any open DB read transaction before loopback ClusterOps proxy calls
    # open their own AsyncSession on the server.
    if session.in_transaction():
        await session.commit()

    existing_targets = await _probe_targets(
        targets,
        namespace=namespace,
        identifier=identifier,
        server_api_port=resolved_port,
    )
    await _delete_targets(
        existing_targets,
        namespace=namespace,
        identifier=identifier,
        server_api_port=resolved_port,
    )
