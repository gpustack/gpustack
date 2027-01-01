"""Who decided that a deployment runs, or does not.

A deployment at zero replicas looks the same whoever took it there, but only
the owner of a stop may lift it. These functions derive the ownership that a
write records in ``Model.scaling_status``.
"""

from datetime import datetime, timezone
from typing import Optional, Sequence

from gpustack.schemas.models import (
    AutoscalingPolicy,
    Model,
    RoleSpec,
    ScalingRunIntentEnum,
    ScalingSchedule,
    ScalingStatus,
    ScalingStoppedByEnum,
    schedule_sets_floor,
)

_autoscaling_provided = False


def set_autoscaling_provided(provided: bool) -> None:
    """Tell whether a plugin that carries out autoscaling policies is loaded."""
    global _autoscaling_provided
    _autoscaling_provided = provided


def displaced_replicas(
    policy: Optional[AutoscalingPolicy],
    status: Optional[ScalingStatus],
    role: Optional[str] = None,
) -> int:
    """Places of the target that stay empty for now.

    Their replicas gave their GPUs to a deployment of a higher tier. Creating
    others at once would only have them wait, so whoever took the GPUs decides
    when there is room again. Without autoscaling there are none: a fixed or
    scheduled number of replicas is always restored in full, and so is that of a
    deployment whose policy no plugin carries out, or is only to be observed,
    since nobody would ever release its places.

    Args:
        policy: The deployment's autoscaling policy.
        status: Its scaling status.
        role: The role to look at, None for a deployment without roles.
    """
    if not _autoscaling_provided:
        return 0
    if policy is None or not policy.enabled or policy.dry_run or status is None:
        return 0
    own = status if role is None else (status.roles or {}).get(role)
    return own.displaced if own is not None else 0


def without_displaced(status: ScalingStatus) -> ScalingStatus:
    """``status`` of a deployment whose target counts in full again."""
    roles = {
        name: own.model_copy(update={"displaced": 0})
        for name, own in (status.roles or {}).items()
    }
    return status.model_copy(update={"displaced": 0, "roles": roles or status.roles})


def with_reached_within(
    status: Optional[ScalingStatus],
    replicas: int,
    roles: Optional[Sequence[RoleSpec]],
) -> Optional[ScalingStatus]:
    """``status`` with no more replicas recorded as reached than are asked for.

    Belongs into the write that lowers a number. If it is raised again right
    away, nobody else can tell any more that it was lower in between.

    Args:
        status: The stored status; None on a deployment without one.
        replicas: Replica count of the deployment after the write. At 0 nothing
            stays on record, for its roles neither.
        roles: Its roles after the write, with their counts.

    Returns:
        ``status`` itself when there is nothing to lower.
    """
    recorded = status.reached_replicas if status is not None else None
    if not recorded:
        return status
    targets = {role.name: role.replicas or 0 for role in roles or []}
    if not targets:
        targets = {"*": replicas}
    reached = {
        name: min(count, targets.get(name, 0))
        for name, count in recorded.items()
        if replicas > 0 and targets.get(name, 0) > 0
    }
    if reached == recorded:
        return status
    return status.model_copy(update={"reached_replicas": reached or None})


def _with_intent(
    status: Optional[ScalingStatus],
    run_intent: ScalingRunIntentEnum,
    stopped_by: Optional[ScalingStoppedByEnum] = None,
) -> ScalingStatus:
    return without_displaced(status or ScalingStatus()).model_copy(
        update={
            "run_intent": run_intent,
            "stopped_by": stopped_by,
            # Whoever decides here takes over from autoscaling.
            "scaled_to_zero_at": None,
            "wake_deadline_at": None,
            "wake_backoff_until": None,
            "wake_failures": 0,
            "pre_sleep_desired": None,
        }
    )


def status_after_user_write(
    status: Optional[ScalingStatus],
    *,
    previous_replicas: int,
    replicas: int,
    schedule: Optional[ScalingSchedule],
    policy: Optional[AutoscalingPolicy] = None,
) -> Optional[ScalingStatus]:
    """The status after a user set the replica count or the schedule.

    Args:
        status: The stored status; None on a deployment without one.
        previous_replicas: Replica count before the write.
        replicas: Replica count after it.
        schedule: The schedule after the write.
        policy: The autoscaling policy after the write.

    Returns:
        ``status`` itself when the write expresses no new intent, so repeating
        a stored value never turns a deployment into a user-stopped one.
    """
    if schedule_sets_floor(policy, schedule):
        if (
            previous_replicas == 0
            and replicas == 0
            and status is not None
            and status.stopped_by == ScalingStoppedByEnum.SCHEDULE
        ):
            # The schedule stopped it and hands it to autoscaling, which starts it.
            return _with_intent(status, ScalingRunIntentEnum.ACTIVE).model_copy(
                update={"scaled_to_zero_at": datetime.now(timezone.utc)}
            )
    elif schedule is not None and schedule.enabled:
        if schedule.paused:
            return _with_intent(
                status, ScalingRunIntentEnum.STOPPED, ScalingStoppedByEnum.USER
            )
        # Enabling or resuming a schedule hands the deployment to it, which
        # lifts an earlier user stop.
        return status_after_scheduled_scale(status, replicas)
    if replicas > 0:
        if previous_replicas > 0 and (
            status is None or status.run_intent == ScalingRunIntentEnum.ACTIVE
        ):
            return _without_backoff(status)
        return _with_intent(status, ScalingRunIntentEnum.ACTIVE)
    if previous_replicas > 0 or (
        status is not None and status.stopped_by == ScalingStoppedByEnum.SCHEDULE
    ):
        return _with_intent(
            status, ScalingRunIntentEnum.STOPPED, ScalingStoppedByEnum.USER
        )
    return _without_backoff(status)


def _without_backoff(status: Optional[ScalingStatus]) -> Optional[ScalingStatus]:
    """``status`` for a deployment that was saved, which may have repaired what
    kept it from starting."""
    if status is None or status.wake_backoff_until is None:
        return status
    return status.model_copy(update={"wake_backoff_until": None, "wake_failures": 0})


def status_after_scheduled_scale(
    status: Optional[ScalingStatus], replicas: int
) -> ScalingStatus:
    """The status after the schedule set the replica count."""
    if replicas == 0:
        return _with_intent(
            status, ScalingRunIntentEnum.STOPPED, ScalingStoppedByEnum.SCHEDULE
        )
    return _with_intent(status, ScalingRunIntentEnum.ACTIVE)


def held_by_user(model: Model) -> bool:
    """Whether a user stopped or suspended this deployment, so that nothing
    automatic may start it."""
    status = model.scaling_status
    return (
        status is not None
        and status.run_intent != ScalingRunIntentEnum.ACTIVE
        and status.stopped_by == ScalingStoppedByEnum.USER
    )
