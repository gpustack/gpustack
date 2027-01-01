"""The part of replica convergence that lets engines sleep and wakes them.

It decides which sleeping replicas a deployment can still use, wakes them for
places that are missing, and takes replicas back that were leaving for a rest.
`gpustack.server.replicas.engine_sleep` carries a change out.
"""

import hashlib
import json
from datetime import timezone
from typing import Any, Dict, List, Optional, Sequence

from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.schemas.models import (
    Model,
    ModelInstance,
    ModelInstanceStateEnum,
    ScalingRunIntentEnum,
    ScalingStoppedByEnum,
    find_role,
    servable_instances,
)
from gpustack.server.replicas.engine_sleep import (
    can_be_woken,
    driver as engine_sleep_driver,
    in_pool,
    keeps_engines,
    next_look_at_sleepers,
    not_promised,
    on_its_turn,
    out_of_reach,
    pool_sleeps,
    remove_resting,
    surplus_resting,
    wake as wake_replicas,
)
from gpustack.server.coordinator.leadership import leader_epoch
from gpustack.server.services import ModelInstanceService
from gpustack.utils.engine_sleep import POOL_SLEEP_ADAPTER, pool_sleep_mark
from gpustack.utils.model_instance_workers import fills_place, is_resting


async def _with_sleepers_due(
    session: AsyncSession, model: Model, model_id: int, due: Optional[float]
) -> Optional[float]:
    """When the next pass is due, given that places may wait for sleepers."""
    from gpustack.server.controllers import _reload_if_expired

    # Without the lease the pass rolled back what it was about to stop.
    model = await _reload_if_expired(session, model, model_id)
    if model is None or due == 0 or not keeps_engines(model):
        return due
    instances = await ModelInstance.all_by_field(session, "model_id", model_id)
    again = await next_look_at_sleepers(session, model, instances)
    delays = [delay for delay in (due, again) if delay is not None]
    return min(delays) if delays else None


def _rests_at_zero(model: Model) -> bool:
    """Whether a deployment without replicas keeps engines that sleep.

    Not one that the user stopped.
    """
    return keeps_engines(model) and _was_laid_to_rest(model)


def _was_laid_to_rest(model: Model) -> bool:
    """Whether a deployment without replicas got there other than by a user's stop."""
    status = model.scaling_status
    if status is None:
        return False
    return (
        status.run_intent == ScalingRunIntentEnum.SLEEP_HELD
        or status.stopped_by == ScalingStoppedByEnum.SCHEDULE
        or (
            status.run_intent == ScalingRunIntentEnum.ACTIVE
            and status.scaled_to_zero_at is not None
        )
    )


def is_at_rest(model: Model) -> bool:
    """Whether replicas that are leaving may be taken back once the count is raised.

    To be asked before that write, for `take_back_withdrawn`. Not so when a user
    stopped the deployment, who gets new engines with the next start.
    """
    return not model.replicas and _was_laid_to_rest(model)


async def take_back_withdrawn(
    session: AsyncSession, model: Model, rested: bool
) -> List[ModelInstance]:
    """Return the replicas to service that a locked deployment, raised from zero, was
    still withdrawing. Never commits.

    Whoever raises the count calls it in the same transaction. A reconcile finds a
    replica leaving without knowing why, and makes a new one in its place. Those
    that sleep, or are falling asleep, it wakes by itself.

    No role gets more than it wants, and the last to leave come back first. An
    engine that is not known to run the present configuration goes on leaving, and
    so does one whose devices were promised to somebody, and one of a pool unless
    the pool gave the deployment the GPU it is on.

    Args:
        session: The session that holds the deployment's lock.
        model: The deployment, with its new count.
        rested: What `is_at_rest` said before.

    Returns:
        Those replicas, for the caller to invalidate after the commit.
    """
    from gpustack.server.controllers import _displaced

    if not rested or not model.replicas or model.restarting_since is not None:
        return []
    instances = await ModelInstance.all_by_field(session, "model_id", model.id)
    # Only those that take requests are withdrawn for a rest.
    leaving = [
        i
        for i in servable_instances(model, instances)
        if i.draining_since is not None and i.sleep_status is None
    ]
    if leaving and in_pool(model):
        leaving = await on_its_turn(session, model, leaving) or []
    leaving = await not_promised(session, leaving)
    leaving = [i for i in leaving if await _runs_current_spec(session, model, i)]
    leaving.sort(
        key=lambda i: (i.draining_since.replace(tzinfo=timezone.utc), i.id),
        reverse=True,
    )
    chosen: List[int] = []
    targets = {role.name: role.replicas for role in model.roles or []}
    for role, target in (targets or {None: model.replicas}).items():
        serving = sum(fills_place(i) for i in instances if role in (None, i.role))
        missing = max(0, target - _displaced(model, role) - serving)
        chosen += [i.id for i in leaving if role in (None, i.role)][:missing]
    return await ModelInstanceService(session).resume_drained(chosen, auto_commit=False)


async def _launch_spec(session: AsyncSession, model: Model) -> Dict[str, Any]:
    """What a replica started now depends on, to tell later whether it changed."""
    from gpustack.server.controllers import model_spec_digest

    selector = model.gpu_selector
    placement = {
        "gpu_ids": selector.gpu_ids if selector is not None else None,
        "worker_selector": model.worker_selector,
        "lora_list": [
            item.model_dump(mode="json", exclude_none=True)
            for item in model.lora_list or []
        ],
        "roles": [
            [
                role.name,
                role.gpu_selector.gpu_ids if role.gpu_selector is not None else None,
                role.worker_selector,
            ]
            for role in model.roles or []
        ],
    }
    blob = json.dumps(placement, sort_keys=True, default=str)
    return {
        "spec": await model_spec_digest(session, model),
        "placement": hashlib.sha1(blob.encode()).hexdigest(),
    }


_SLEEP_ADAPTER = "sleep_v1"


async def _record_launch_spec(
    session: AsyncSession, model: Model, instances: Sequence[ModelInstance]
) -> None:
    """Remember what new replicas are started with, if their deployment may ever rest.

    One that sleeps, or is leaving, then serves again only if that is the same.
    """
    if not instances or not (
        keeps_engines(model) or model.autoscaling_policy or model.scaling_schedule
    ):
        return
    marks: Dict[str, Dict[str, Any]] = {}
    if in_pool(model) and await pool_sleeps(session, model):
        marks[POOL_SLEEP_ADAPTER] = pool_sleep_mark(model)
    launch = await _launch_spec(session, model)
    for instance in instances:
        instance.adapter_state = {
            **(instance.adapter_state or {}),
            _SLEEP_ADAPTER: launch,
            **marks,
        }
    await ModelInstance.batch_update(session, list(instances))


async def _runs_current_spec(
    session: AsyncSession, model: Model, instance: ModelInstance
) -> bool:
    """Whether a replica started now would be the same as this one.

    An unrecorded start counts as a different one. As in `model_members_stale`,
    recording the version that an unpinned deployment turned out to run changes
    nothing.
    """
    from gpustack.server.controllers import matches_model_spec

    recorded = (instance.adapter_state or {}).get(_SLEEP_ADAPTER)
    if not recorded:
        return False
    launch = await _launch_spec(session, model)
    if recorded.get("placement") != launch["placement"]:
        return False
    spec = find_role(model, instance.role) if instance.role else None
    selector = getattr(spec, "gpu_selector", None) or model.gpu_selector
    wanted = selector.gpus_per_replica if selector is not None else None
    if wanted and wanted != len(instance.gpu_indexes or []):
        return False
    if await matches_model_spec(session, model, recorded.get("spec")):
        return True
    return (
        model.backend_version is not None
        and instance.backend_version in (None, model.backend_version)
        and await matches_model_spec(
            session, model, recorded.get("spec"), backend_version=None
        )
    )


async def _settled_instances(
    session: AsyncSession, model: Model, intent: dict
) -> Optional[List[ModelInstance]]:
    """The deployment's instances once its sleepers are settled.

    None when the deployment changed meanwhile.
    """
    instances = await ModelInstance.all_by_field(session, "model_id", model.id)
    if not any(instance.sleep_status is not None for instance in instances):
        return instances
    if not await _settle_sleepers(session, model, intent, instances):
        return None
    return await ModelInstance.all_by_field(session, "model_id", model.id)


async def _leads(session: AsyncSession) -> bool:
    return await leader_epoch(session) is not None


async def _settle_sleepers(
    session: AsyncSession,
    model: Model,
    intent: dict,
    instances: Sequence[ModelInstance],
) -> bool:
    """Remove the sleeping replicas a deployment cannot use again.

    Also resumes the changes a previous leader left unfinished. Returns False
    when the deployment changed meanwhile and the pass must start over.
    """
    from gpustack.server.controllers import (
        _lock_replica_sync_intent,
        _reload_if_expired,
    )

    engine_sleep_driver.ensure(instances)
    resting = [i for i in instances if is_resting(i) and i.draining_since is None]
    if not resting:
        return True
    reasons: Dict[str, List[int]] = {}
    if (
        not keeps_engines(model)
        or model.restarting_since is not None
        or (model.replicas == 0 and not _rests_at_zero(model))
    ):
        reasons["the deployment keeps none"] = [i.id for i in resting]
    else:
        for instance in resting:
            if instance.state != ModelInstanceStateEnum.SLEEPING:
                reasons.setdefault("the container is gone", []).append(instance.id)
            elif not await _runs_current_spec(session, model, instance):
                reasons.setdefault("the configuration changed", []).append(instance.id)
        unusable = {id for ids in reasons.values() for id in ids}
        surplus = surplus_resting(model, [i for i in instances if i.id not in unusable])
        if surplus:
            reasons["the deployment keeps fewer"] = surplus
    if not reasons:
        return True
    model_id = model.id
    for why, ids in reasons.items():
        await remove_resting(session, ids, why, may_write=_leads)
        # Without the lease that rolls back, and nothing read before is valid.
        model = await _reload_if_expired(session, model, model_id)
        if model is None:
            return False
        if not await _lock_replica_sync_intent(session, model, intent):
            return False
    return True


async def _wake_for(
    session: AsyncSession,
    model: Model,
    intent: dict,
    instances: Sequence[ModelInstance],
    missing: int,
) -> Optional[int]:
    """Wake sleeping replicas for up to ``missing`` places.

    A place is also kept for a sleeper whose Worker went out of reach a moment
    ago: a replica created for it would be one too many once the Worker is back.
    `sync_replicas` looks again shortly.

    Returns:
        How many places they fill, None when the deployment changed meanwhile.
    """
    from gpustack.server.controllers import _lock_replica_sync_intent

    if missing <= 0 or not any(is_resting(i) for i in instances):
        return 0
    if in_pool(model):
        turn = await on_its_turn(session, model, instances)
        if turn is None:
            # Nobody else may take its place either: the pool looks for a GPU for
            # a deployment that has a sleeper just as for one with a new replica.
            return min(missing, sum(can_be_woken(i) for i in instances))
        instances = turn
    woken = await wake_replicas(session, model, instances, missing)
    awaited = await out_of_reach(session, instances)
    if not await _lock_replica_sync_intent(session, model, intent):
        return None
    return min(missing, len(woken) + len(awaited))
