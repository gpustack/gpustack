import asyncio
import logging
from dataclasses import dataclass
from typing import List, Optional, Set, Tuple

from kubernetes_asyncio import client
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import ConflictException, ServiceUnavailableException
from gpustack.config.config import get_global_config
from gpustack.gpu_instances.cluster_apis import ClusterOps
from gpustack.gpu_instances.cluster_apis_util import (
    DEFAULT_SYSTEM_NAMESPACE,
    get_namespace_name,
    principal_namespace_identifier,
)
from gpustack.schemas.clusters import Cluster, ClusterProvider, ClusterStateEnum
from gpustack.schemas.gpu_instance_persistent_volume_types import (
    GPUInstancePersistentVolumeType,
)
from gpustack.schemas.gpu_instance_persistent_volumes import (
    GPUInstancePersistentVolume,
)
from gpustack.schemas.gpu_instances import GPUInstance
from gpustack.schemas.principals import Principal
from gpustack.schemas.workers import Worker, WorkerStateEnum

logger = logging.getLogger(__name__)

NAMESPACE_DELETE_TIMEOUT = 15


@dataclass(frozen=True)
class _CleanupTarget:
    cluster_id: int
    registration_token: Optional[str]
    system_namespace: str


def _cluster_system_namespace(cluster: Cluster) -> str:
    options = getattr(cluster, "k8s_options", None)
    if isinstance(options, dict):
        namespace = options.get("namespace")
    else:
        namespace = getattr(options, "namespace", None)
    return namespace or DEFAULT_SYSTEM_NAMESPACE


def _failure_reason(error: Exception) -> str:
    """Render a concise, safe failure reason without response headers/body."""
    if isinstance(error, asyncio.TimeoutError):
        return f"TimeoutError: timed out after {NAMESPACE_DELETE_TIMEOUT}s"
    if isinstance(error, client.exceptions.ApiException):
        reason = getattr(error, "reason", None) or "Kubernetes API error"
        return f"HTTP {error.status}: {reason}"
    detail = str(error).strip()
    return f"{type(error).__name__}: {detail}" if detail else type(error).__name__


async def _worker_sets(
    session: AsyncSession, clusters: List[Cluster]
) -> Tuple[Set[int], Set[int]]:
    if not clusters:
        return set(), set()
    cluster_ids = [cluster.id for cluster in clusters]
    result = await session.exec(
        select(Worker.cluster_id, Worker.state).where(
            Worker.cluster_id.in_(cluster_ids)
        )
    )
    has_worker: Set[int] = set()
    has_ready_worker: Set[int] = set()
    for cluster_id, state in result.all():
        has_worker.add(cluster_id)
        state_value = getattr(state, "value", state)
        if state_value == WorkerStateEnum.READY.value:
            has_ready_worker.add(cluster_id)
    return has_worker, has_ready_worker


async def _resource_cluster_ids(
    session: AsyncSession, principal: Principal
) -> Set[int]:
    if principal.id is None:
        return set()
    cluster_ids: Set[int] = set()

    instances = (
        await session.exec(
            select(GPUInstance).where(GPUInstance.owner_principal_id == principal.id)
        )
    ).all()
    for instance in instances:
        if instance.cluster_id is not None:
            cluster_ids.add(instance.cluster_id)

    for model in (GPUInstancePersistentVolume, GPUInstancePersistentVolumeType):
        rows = (
            await session.exec(
                select(model).where(model.owner_principal_id == principal.id)
            )
        ).all()
        for row in rows:
            status = row.status
            if status is None:
                continue
            cluster_ids.update(int(cid) for cid in (status.finalizing or []))
            cluster_ids.update(
                int(cid) for cid in (status.unreachable_since or {}).keys()
            )
    return cluster_ids


async def _handle_offline_clusters(
    session: AsyncSession,
    principal: Principal,
    offline_clusters: List[Cluster],
    namespace: str,
) -> None:
    if not offline_clusters:
        return
    resource_clusters = await _resource_cluster_ids(session, principal)
    blocking = [
        cluster.id for cluster in offline_clusters if cluster.id in resource_clusters
    ]
    if blocking:
        joined = ", ".join(str(cid) for cid in sorted(blocking))
        raise ServiceUnavailableException(
            message=(
                f"Cannot delete namespace {namespace}: cluster(s) {joined} "
                "have no READY worker while principal resources remain"
            )
        )
    for cluster in offline_clusters:
        logger.warning(
            "Skipping namespace %s in unreachable cluster %s without "
            "principal resources",
            namespace,
            cluster.id,
        )


def _require_not_system_namespace(
    namespace: str, ready_clusters: List[Cluster]
) -> None:
    if namespace != DEFAULT_SYSTEM_NAMESPACE and all(
        namespace != _cluster_system_namespace(c) for c in ready_clusters
    ):
        return
    conflicts = [
        c.id
        for c in ready_clusters
        if namespace == DEFAULT_SYSTEM_NAMESPACE
        or namespace == _cluster_system_namespace(c)
    ]
    joined = ", ".join(str(cid) for cid in sorted(conflicts))
    raise ConflictException(
        message=f"Refusing to delete system namespace {namespace} in cluster(s) {joined}"
    )


def _build_ops(
    target: _CleanupTarget,
    identifier: str,
    server_api_port: int,
) -> ClusterOps:
    return ClusterOps(
        server_api_port=server_api_port,
        cluster_id=target.cluster_id,
        cluster_registration_token=target.registration_token,
        cluster_owner_principal_identifier=identifier,
        system_namespace=target.system_namespace,
    )


async def _probe_target(
    target: _CleanupTarget,
    namespace: str,
    identifier: str,
    server_api_port: int,
) -> Tuple[Optional[str], bool]:
    if not target.registration_token:
        return f"cluster {target.cluster_id}: missing registration token", False
    try:
        async with _build_ops(target, identifier, server_api_port) as ops:
            exists = await asyncio.wait_for(
                ops.namespace_exists(namespace),
                timeout=NAMESPACE_DELETE_TIMEOUT,
            )
        return None, exists
    except Exception as e:
        reason = _failure_reason(e)
        logger.error(
            "Failed to check namespace %s in cluster %s: %s",
            namespace,
            target.cluster_id,
            reason,
        )
        return f"cluster {target.cluster_id}: {reason}", False


async def _delete_target(
    target: _CleanupTarget,
    namespace: str,
    identifier: str,
    server_api_port: int,
) -> Optional[str]:
    try:
        async with _build_ops(target, identifier, server_api_port) as ops:
            await asyncio.wait_for(
                ops.delete_namespace(namespace),
                timeout=NAMESPACE_DELETE_TIMEOUT,
            )
        return None
    except Exception as e:
        reason = _failure_reason(e)
        logger.error(
            "Failed to delete namespace %s in cluster %s: %s",
            namespace,
            target.cluster_id,
            reason,
        )
        return f"cluster {target.cluster_id}: {reason}"


async def delete_principal_namespaces(
    session: AsyncSession,
    principal: Principal,
    *,
    server_api_port: Optional[int] = None,
) -> None:
    """Delete the principal's namespace from every reachable Kubernetes cluster."""
    identifier = principal_namespace_identifier(principal)
    namespace = get_namespace_name(identifier)

    result = await session.exec(
        select(Cluster).where(
            Cluster.provider == ClusterProvider.Kubernetes,
            Cluster.state.in_([ClusterStateEnum.READY, ClusterStateEnum.PROVISIONED]),
            Cluster.deleted_at.is_(None),
        )
    )
    clusters = result.all()
    if not clusters:
        return

    has_worker, has_ready_worker = await _worker_sets(session, clusters)
    ready_clusters = [c for c in clusters if c.id in has_ready_worker]
    offline_clusters = [
        c for c in clusters if c.id in has_worker and c.id not in has_ready_worker
    ]
    never_joined = [c.id for c in clusters if c.id not in has_worker]
    if never_joined:
        logger.info(
            "Skipping namespace %s in cluster(s) %s with no workers",
            namespace,
            ", ".join(str(cid) for cid in sorted(never_joined)),
        )
    await _handle_offline_clusters(session, principal, offline_clusters, namespace)
    if not ready_clusters:
        return

    _require_not_system_namespace(namespace, ready_clusters)
    targets = [
        _CleanupTarget(
            cluster_id=c.id,
            registration_token=c.registration_token,
            system_namespace=_cluster_system_namespace(c),
        )
        for c in ready_clusters
    ]
    if server_api_port is None:
        server_api_port = get_global_config().get_api_port()

    # End the read transaction before Kubernetes network calls.
    await session.commit()

    probes = await asyncio.gather(
        *(
            _probe_target(target, namespace, identifier, server_api_port)
            for target in targets
        )
    )
    failures = [failure for failure, _ in probes if failure]
    if failures:
        raise ServiceUnavailableException(
            message=f"Failed to delete namespace {namespace}: {'; '.join(failures)}"
        )

    to_delete = [target for target, (_, exists) in zip(targets, probes) if exists]
    if not to_delete:
        return

    failures = [
        failure
        for failure in await asyncio.gather(
            *(
                _delete_target(target, namespace, identifier, server_api_port)
                for target in to_delete
            )
        )
        if failure
    ]
    if failures:
        raise ServiceUnavailableException(
            message=f"Failed to delete namespace {namespace}: {'; '.join(failures)}"
        )
