"""Catalog-driven startup membership for static PD routers."""

from typing import Any, Dict, List, Mapping, Optional, Sequence

from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from gpustack.schemas.models import Model, ModelInstance, ModelInstanceCreate
from gpustack.schemas.pd_modes import PDRouterMembershipUpdateEnum
from gpustack.schemas.workers import Worker
from gpustack.server.pd.mode_catalog import pd_mode_for_model
from gpustack.utils.pd_router_launch import resolve_router_launch
from gpustack.utils.pd_router_membership import (
    membership_update_policy,
    router_peer_snapshot,
    startup_router_tracks_encoder,
)

MEMBERSHIP_REFRESH_REASON = "router membership changed; rebuilding router"


def membership_policy(model: Model) -> PDRouterMembershipUpdateEnum:
    """Resolve the catalog policy with user-authored commands respected."""
    mode = pd_mode_for_model(model)
    return membership_update_policy(model, mode)


def tracks_startup_encoder(model: Model) -> bool:
    """Use the Worker launch's Encoder snapshot policy for reconciliation."""
    return startup_router_tracks_encoder(
        pd_mode_for_model(model),
        resolve_router_launch(model).command,
    )


def recorded_router_peers(
    router: ModelInstance, *, include_encoder: bool
) -> Optional[List[Dict[str, Any]]]:
    """Compare the stored snapshot using the Router's startup peer roles."""
    snapshot = router.router_peer_snapshot
    if snapshot is None or include_encoder:
        return snapshot
    return [peer for peer in snapshot if peer.get('role') != 'encoder']


async def expected_router_peers(
    session: AsyncSession,
    model: Model,
    instances: Sequence[ModelInstance],
    group_id: Optional[str],
    worker_ip_by_id: Optional[Mapping[int, str]] = None,
    *,
    include_encoder: bool,
) -> List[Dict[str, Any]]:
    """Use the same worker addresses and filters as command rendering."""
    if worker_ip_by_id is None:
        worker_ip_by_id = await router_worker_ips(session, model.cluster_id)
    return router_peer_snapshot(
        instances, group_id, worker_ip_by_id, include_encoder=include_encoder
    )


async def router_worker_ips(
    session: AsyncSession, cluster_id: Optional[int]
) -> Dict[int, str]:
    """Refresh active Worker addresses for a router peer snapshot.

    Args:
        session: The current reconciliation session.
        cluster_id: The cluster whose workers provide router peer addresses.

    Returns:
        Worker IP addresses keyed by worker id.
    """
    from gpustack.server.cluster_load import session_dialect_name

    if session_dialect_name(session) is not None:
        stmt = (
            select(Worker.id, Worker.ip)
            .where(
                Worker.cluster_id == cluster_id,
                Worker.deleted_at.is_(None),
                Worker.ip.is_not(None),
            )
            .execution_options(autoflush=False)
        )
        res = await session.exec(stmt)
        rows = res.all() if res is not None else []
        return {wid: ip for wid, ip in rows if ip}

    workers = await Worker.all_by_field(session, "cluster_id", cluster_id, refresh=True)
    return {
        worker.id: worker.ip
        for worker in workers
        if worker.ip and getattr(worker, "deleted_at", None) is None
    }


def router_refresh_ready(
    model: Model,
    snapshot: List[Dict[str, Any]],
    previous: Optional[List[Dict[str, Any]]],
    *,
    include_encoder: bool,
) -> bool:
    """Wait for pure scale-out, but remove invalid bootstrap metadata promptly.

    Both sides must remain renderable. A removed/restarted member needs an
    immediate refresh even while its replacement is pending; pure additions
    wait until the requested counts are ready to coalesce router replacements.
    """
    roles = (
        ("prefill", "decode", "encoder") if include_encoder else ("prefill", "decode")
    )
    counts = {
        name: len({p["id"] for p in snapshot if p["role"] == name}) for name in roles
    }
    if not all(counts.values()):
        return False
    if previous is None or any(peer not in snapshot for peer in previous):
        return True
    return all(
        counts[role.name] >= role.replicas
        for role in (model.roles or [])
        if role.name in counts
    )


async def seed_router_peer_snapshots(
    session: AsyncSession,
    model: Model,
    instances: Sequence[ModelInstance],
    group_id: str,
    pending: Sequence[ModelInstanceCreate],
) -> None:
    """Give static routers a baseline even when an older worker launches them.

    Current workers replace it with the actual rendered peers. A change during
    startup can then cause an extra replacement, but never an unbounded loop
    caused by a worker that does not yet write this field.
    """
    routers = [member for member in pending if member.role == "router"]
    if not routers:
        return
    if membership_policy(model) != PDRouterMembershipUpdateEnum.RESTART:
        return
    snapshot = await expected_router_peers(
        session,
        model,
        instances,
        group_id,
        include_encoder=tracks_startup_encoder(model),
    )
    for router in routers:
        router.router_peer_snapshot = snapshot
