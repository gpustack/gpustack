import asyncio
import logging
from typing import List, Optional

from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.config.config import get_global_config
from gpustack.gpu_instances.cluster_apis import ClusterOps
from gpustack.gpu_instances.cluster_apis_util import (
    get_namespace_name,
    principal_namespace_identifier,
)
from gpustack.schemas.clusters import Cluster, ClusterProvider, ClusterStateEnum
from gpustack.schemas.principals import Principal

logger = logging.getLogger(__name__)

NAMESPACE_DELETE_TIMEOUT = 15


async def delete_principal_namespaces(
    session: AsyncSession,
    principal: Principal,
    *,
    server_api_port: Optional[int] = None,
) -> None:
    """Delete the principal's namespace from every live Kubernetes cluster."""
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

    if server_api_port is None:
        server_api_port = get_global_config().get_api_port()

    async def _delete(cluster: Cluster) -> Optional[str]:
        if not cluster.registration_token:
            return f"cluster {cluster.id}: missing registration token"
        try:
            async with ClusterOps(
                server_api_port=server_api_port,
                cluster_id=cluster.id,
                cluster_registration_token=cluster.registration_token,
                cluster_owner_principal_identifier=identifier,
            ) as ops:
                await asyncio.wait_for(
                    ops.delete_namespace(namespace),
                    timeout=NAMESPACE_DELETE_TIMEOUT,
                )
            return None
        except Exception as e:
            logger.error(
                "Failed to delete namespace %s in cluster %s: %s",
                namespace,
                cluster.id,
                e,
            )
            return f"cluster {cluster.id}: {e}"

    failures: List[str] = [
        failure
        for failure in await asyncio.gather(*(_delete(c) for c in clusters))
        if failure
    ]
    if failures:
        raise RuntimeError(
            f"Failed to delete namespace {namespace}: {'; '.join(failures)}"
        )
