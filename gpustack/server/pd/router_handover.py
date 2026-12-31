"""Replacing a static PD router while it serves.

A static router learns the Prefill and Decode members of its group at startup.
A deployment that allows it gets a second router with the current members, and
the first one leaves once the second serves. This module decides about
such a replacement and carries it out within a pass of
`gpustack.server.controllers`.
"""

import logging
import time
from datetime import datetime, timezone
from typing import (
    Any,
    Awaitable,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack import envs
from gpustack.schemas.models import (
    Model,
    ModelInstance,
    ModelInstanceStateEnum,
    RoleNameEnum,
)
from gpustack.schemas.pd_modes import PDRouterMembershipUpdateEnum
from gpustack.server.bus import Event
from gpustack.server.pd.router_membership import membership_policy
from gpustack.server.replicas.replica_drain import SERVING_STATES
from gpustack.server.services import ModelInstanceService
from gpustack.server.replicas.sleep_reconcile import _record_launch_spec

# It logs under the name of the controllers it is part of.
logger = logging.getLogger("gpustack.server.controllers")

# Pause before a replacement that failed is tried again, doubled every time.
ROUTER_RETRY_SECONDS = 60.0
ROUTER_RETRY_MAX_SECONDS = 600.0


def _aware(value: datetime) -> datetime:
    return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)


def hands_over_routers(model: Model, runtime_model: Model) -> bool:
    """Whether a static router is replaced by starting its successor first.

    Only a deployment whose autoscaling policy allows it: everywhere else a
    router with outdated peers is deleted and created again. The policy is the
    deployment's own; the router is the one its running plan launches.
    """
    policy = model.autoscaling_policy
    return (
        policy is not None
        and policy.allow_router_restart
        and membership_policy(runtime_model) == PDRouterMembershipUpdateEnum.RESTART
    )


def start_time_left(router: ModelInstance, now: datetime) -> Optional[float]:
    """Seconds a router still has to come up, 0 when it failed to.

    None for one that has come up.
    """
    if router.state in SERVING_STATES:
        return None
    if router.state == ModelInstanceStateEnum.ERROR:
        return 0.0
    if router.created_at is None:
        return envs.PD_ROUTER_START_TIMEOUT_SECONDS
    age = (now - _aware(router.created_at)).total_seconds()
    return max(0.0, envs.PD_ROUTER_START_TIMEOUT_SECONDS - age)


def withdrawn_from_routers_at(
    member: ModelInstance, instances: Sequence[ModelInstance]
) -> Optional[datetime]:
    """Since when no router of its group chooses a leaving member any more.

    A static router keeps choosing the members it was started with, whatever
    their state is now, until it is withdrawn itself.

    Args:
        member: A draining Prefill or Decode.
        instances: All instances of its deployment.

    Returns:
        None while a router that takes requests still knows the member.
    """
    latest = _aware(member.draining_since)
    for router in instances:
        if (
            router.role != RoleNameEnum.ROUTER.value
            or router.group_id != member.group_id
            or router.deleted_at is not None
            or router.state not in SERVING_STATES
        ):
            continue
        peers = router.router_peer_snapshot
        if peers is not None and all(peer.get("id") != member.id for peer in peers):
            continue
        if router.draining_since is None:
            return None
        latest = max(latest, _aware(router.draining_since))
    return latest


class RouterRetries:
    """When a replacement that failed may be tried again, by deployment.

    Held in memory on purpose: a restarted Server tries once more at once,
    which costs nothing but a router that does not come up.
    """

    def __init__(self):
        # Deployment -> peers of the failed router, retry time, failures so far.
        self._failed: Dict[int, Tuple[List[Dict[str, Any]], float, int]] = {}

    def failed(self, model_id: int, peers: List[Dict[str, Any]]) -> None:
        count = self._failed.get(model_id, (None, 0.0, 0))[2]
        pause = min(ROUTER_RETRY_SECONDS * 2**count, ROUTER_RETRY_MAX_SECONDS)
        self._failed[model_id] = (peers, time.monotonic() + pause, count + 1)

    def pause(self, model_id: int, peers: List[Dict[str, Any]]) -> float:
        """Seconds until a router with these peers may be started.

        Other peers than the last time are a new attempt.
        """
        known, until, _ = self._failed.get(model_id, (None, 0.0, 0))
        return max(0.0, until - time.monotonic()) if known == peers else 0.0

    def forget(self, model_id: int) -> None:
        self._failed.pop(model_id, None)


_router_retries = RouterRetries()


def _replacement_router_failed(event: Event, model: Model) -> bool:
    """Whether a router failed in a group whose routers are replaced in service.

    Such a group goes back to the routers it had, which the Model pass does.
    Elsewhere a failed router is left to its Worker.
    """
    policy = model.autoscaling_policy
    instance = event.data
    return (
        policy is not None
        and policy.allow_router_restart
        and instance.role == RoleNameEnum.ROUTER.value
        and instance.state == ModelInstanceStateEnum.ERROR
        and (not event.changed_fields or "state" in event.changed_fields)
    )


def _router_creator(
    session: AsyncSession,
    model: Model,
    runtime_model: Model,
    group_id: str,
    digest: str,
    backend_families: Mapping[str, str],
    binding: Dict[str, Any],
) -> Callable[[int, List[Dict[str, Any]]], Awaitable[None]]:
    """Creates routers of the group, each recorded with the given peers."""

    from gpustack.server.controllers import _build_instance_create

    async def create(count: int, peers: List[Dict[str, Any]]) -> None:
        role = next(r for r in runtime_model.roles if r.name == "router")
        pending = [
            await _build_instance_create(
                session,
                runtime_model,
                role,
                group_id,
                digest,
                backend_families=backend_families,
                **binding,
            )
            for _ in range(count)
        ]
        for router in pending:
            router.router_peer_snapshot = peers
        created = await ModelInstanceService(session).batch_create(pending)
        await _record_launch_spec(session, model, created)

    return create


async def _hand_over_routers(
    session: AsyncSession,
    model: Model,
    generation: Sequence[ModelInstance],
    changed: List[ModelInstance],
    snapshot: List[Dict[str, Any]],
    create_routers: Callable[[int, List[Dict[str, Any]]], Awaitable[Any]],
) -> Optional[float]:
    """Start routers with the current peers, then drain the ones they replace.

    The routers being replaced keep serving until their successors run; draining
    takes them out of the gateway at once and lets their requests finish (see
    `_advance_replica_drains`). A successor that fails, or does not come up in
    time, is given up: the group is back to the routers it had, and another one
    is started after a pause. A group with more routers than it declares and
    none to replace drains its oldest surplus.

    Returns:
        Seconds until this needs another look, None when it does not.
    """
    from gpustack.server.controllers import _release_and_delete

    role = next((r for r in model.roles or [] if r.name == "router"), None)
    if role is None:
        return None
    changed = list(changed)
    leaving_ids = {router.id for router in changed}
    current = [
        i
        for i in generation
        if i.role == "router" and i.draining_since is None and i.id not in leaving_ids
    ]
    now = datetime.now(timezone.utc)
    broken = _broken_routers(current, len(leaving_ids), role.replicas, now)
    if broken:
        if changed:
            _router_retries.failed(model.id, snapshot)
        logger.warning(
            f"Removing router(s) {', '.join(i.name for i in broken)} of model "
            f"{model.name}, which did not come up"
        )
        await _release_and_delete(session, broken)
        gone = {i.id for i in broken}
        current = [i for i in current if i.id not in gone]

    delays = []
    missing = role.replicas - len(current)
    if changed and missing > 0:
        pause = _router_retries.pause(model.id, snapshot)
        if not pause or len(changed) + len(current) < role.replicas:
            logger.info(
                f"Starting {missing} router(s) of model {model.name} with its "
                f"current peers to replace {len(changed)} router(s)"
            )
            await create_routers(missing, snapshot)
            return envs.PD_ROUTER_START_TIMEOUT_SECONDS
        delays.append(pause)

    running = [i for i in current if i.state == ModelInstanceStateEnum.RUNNING]
    if changed:
        leaving = sorted(changed, key=lambda i: i.id)
        spare = len(running) + len(changed) - role.replicas
    else:
        # Only what serves beyond the declared count: a router still starting
        # may be the one that is to stay. One out of reach goes first.
        leaving = sorted(
            (i for i in current if i.state in SERVING_STATES),
            key=lambda i: (i in running, i.id),
        )
        spare = len(leaving) - role.replicas if len(running) >= role.replicas else 0
    if len(running) >= role.replicas:
        _router_retries.forget(model.id)
    if len(changed) + len(current) > role.replicas:
        delays.extend(
            left
            for left in (start_time_left(i, now) for i in current)
            if left is not None
        )
    leaving = leaving[: max(0, spare)]
    for router in leaving:
        router.draining_since = now
        await router.update(session)
    if leaving:
        logger.info(
            f"Draining {len(leaving)} router(s) of model {model.name}; their "
            f"successors serve, and they stop once their requests are finished"
        )
    return min(delays) if delays else None


def _broken_routers(
    current: List[ModelInstance],
    replaced: int,
    declared: int,
    now: datetime,
) -> List[ModelInstance]:
    """The routers that failed or did not come up in time, the latest first.

    Only as many as there are beyond the declared count: a router within it is
    left to the ordinary recovery of its Worker.

    Args:
        current: The routers that are to stay.
        replaced: How many others serve until these do.
        declared: How many the group declares.
        now: The time to judge by.
    """
    surplus = max(0, replaced + len(current) - declared)
    failed = [i for i in current if start_time_left(i, now) == 0]
    return sorted(failed, key=lambda i: i.id, reverse=True)[:surplus]
