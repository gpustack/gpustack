"""The one way in which a stored replica target changes.

Several parts of the system set how many replicas a deployment, or a role of it,
should have, and each knows only its own reason. Who may override whom is
decided here, on the locked row, so that no writer has to know the others and
none can undo what counts for more than its own reason. Counts and the status
that explains them are written together, in one update.

Creating a deployment and deleting it are not a matter of who counts for more,
and do not go through here.
"""

import logging
from datetime import datetime
from enum import IntEnum
from typing import TYPE_CHECKING, Any, Dict, Optional, Union

from gpustack.schemas.models import Model, ModelUpdate, schedule_sets_floor
from gpustack.server.replicas.scaling_intent import held_by_user, with_reached_within

if TYPE_CHECKING:
    from gpustack.server.services import ModelService

logger = logging.getLogger(__name__)


class ReplicaSource(IntEnum):
    """Why a count changes. The higher value counts for more."""

    SCALE_TO_ZERO = 1
    """Nobody has used the deployment for a while."""
    AUTOSCALING = 2
    """The load asks for more or fewer replicas."""
    COLD_START = 3
    """A request starts a deployment at zero. Also the way back, where such a
    start fails or the GPU it was lent goes to another deployment."""
    GUARANTEE = 4
    """What the deployment has to have: its schedule or its minimum."""
    USER = 5
    """Somebody starts, stops, suspends or edits it."""


def effective_min_replicas(
    model: Model, role: Optional[str] = None, now: Optional[datetime] = None
) -> int:
    """The replicas nothing automatic may take from an autoscaled deployment.

    Args:
        model: The deployment.
        role: The role to look at. None for a deployment without roles, and for
            the switch that turns a group on, which is 0 or 1.
        now: Current time.

    Returns:
        The minimum, or the floor of a schedule where that is higher. 0 where
        there is neither: the deployment may go to zero, or no autoscaling
        policy is in force, as while its decisions are only recorded.
    """
    policy = model.autoscaling_policy
    if policy is None or not policy.enabled or policy.dry_run:
        return 0
    if role is not None:
        bounds = (policy.role_policies or {}).get(role)
        # Neither role serves without the other.
        return max(1, bounds.min_replicas or 0) if bounds is not None else 0
    if model.roles:
        return 0 if policy.allow_group_scale_to_zero else 1
    minimum = 1 if policy.min_replicas is None else policy.min_replicas
    return max(minimum, schedule_floor(model, now) or 0)


def schedule_floor(
    model: Model, now: Optional[datetime] = None, *, observed: bool = False
) -> Optional[int]:
    """The replicas a schedule beside autoscaling guarantees right now.

    That is the count of the window which is open. The baseline of the schedule
    is none: outside of the windows autoscaling keeps to its own minimum. Never
    more than the maximum of the policy. A pause of either suspends it, and so does
    a user who stopped the deployment. While decisions are only recorded it is not
    carried out either, and never for a deployment at zero that does not rest there:
    nothing but a user starts that one.

    Args:
        model: The deployment.
        now: Current time.
        observed: Tell also a floor that is only a part of what is recorded.

    Returns:
        The floor, None while there is none.
    """
    # The schedule's own loop writes through this module.
    from gpustack.server.scaling_scheduler import compute_desired_replicas

    policy, schedule = model.autoscaling_policy, model.scaling_schedule
    if not schedule_sets_floor(policy, schedule) or policy.paused or model.roles:
        return None
    if held_by_user(model):
        return None
    if not observed and (policy.dry_run or _is_off(model)):
        return None
    windows = schedule.model_copy(update={"baseline_replicas": None})
    floor = compute_desired_replicas(windows, now) or 0
    if policy.max_replicas is not None:
        floor = min(floor, policy.max_replicas)
    return floor or None


def _is_off(model: Model) -> bool:
    """Whether the deployment is at zero and autoscaling did not put it there."""
    status = model.scaling_status
    return model.replicas == 0 and (status is None or status.scaled_to_zero_at is None)


def _submitted_values(changes: Union[Dict[str, Any], ModelUpdate]) -> Dict[str, Any]:
    if isinstance(changes, dict):
        return changes
    return {name: getattr(changes, name) for name in changes.model_fields_set}


def outranked_by(
    model: Model,
    source: ReplicaSource,
    changes: Union[Dict[str, Any], ModelUpdate],
    now: Optional[datetime] = None,
) -> Optional[ReplicaSource]:
    """What keeps ``source`` from making these changes, None if nothing does.

    Args:
        model: The locked deployment, as stored.
        source: Who asks.
        changes: The columns to write. Without a count there is nothing to
            decide.
        now: Current time.
    """
    values = _submitted_values(changes)
    if source == ReplicaSource.USER or not values.keys() & {"replicas", "roles"}:
        return None
    policy = model.autoscaling_policy
    if held_by_user(model) or (
        policy is not None and policy.enabled and policy.dry_run
    ):
        # The count is the user's too while decisions are only recorded.
        return ReplicaSource.USER
    if source < ReplicaSource.COLD_START and _breaks_guarantee(model, values, now):
        return ReplicaSource.GUARANTEE
    if source == ReplicaSource.AUTOSCALING and model.replicas == 0:
        # From zero it takes a request, a guarantee or a user.
        return ReplicaSource.COLD_START
    status = model.scaling_status
    if (
        source == ReplicaSource.SCALE_TO_ZERO
        and status is not None
        and status.wake_deadline_at is not None
    ):
        # It is still being started, so nobody can have used it.
        return ReplicaSource.COLD_START
    return None


def _breaks_guarantee(
    model: Model, changes: Dict[str, Any], now: Optional[datetime]
) -> bool:
    """Whether a count goes down to less than its minimum. Raising one that is
    below it is fine, even if not all the way."""
    replicas = changes.get("replicas", model.replicas)
    if replicas < min(model.replicas, effective_min_replicas(model, None, now)):
        return True
    stored = {role.name: role.replicas for role in model.roles or []}
    return any(
        role.replicas
        < min(
            stored.get(role.name, 0),
            effective_min_replicas(model, role.name, now),
        )
        for role in changes.get("roles") or []
    )


async def write_replicas(
    service: "ModelService",
    model: Model,
    source: ReplicaSource,
    changes: Union[Dict[str, Any], ModelUpdate],
    now: Optional[datetime] = None,
) -> bool:
    """Set the replica counts of a locked deployment, unless something that
    counts for more stands against it. Never commits.

    Args:
        service: Writes the row, in the session that holds its lock.
        model: The deployment, read under that lock.
        source: Who asks.
        changes: ``replicas``, ``roles`` with their counts, and what is recorded
            with them, such as ``scaling_status``. A user's edit as submitted. How
            many replicas were reached is lowered here where the counts are.
        now: Current time.

    Returns:
        Whether it was written. If not, nothing was, and who asked decides anew
        on what the deployment looks like by then.
    """
    if source != ReplicaSource.USER:
        winner = outranked_by(model, source, changes, now)
        if winner is not None:
            logger.info(
                "Replicas of model %s stay: %s does not outrank %s",
                model.name,
                source.name,
                winner.name,
            )
            return False
    changes = _within_reached(model, changes)
    await service.update(model, changes, auto_commit=False)
    return True


def _within_reached(
    model: Model, changes: Union[Dict[str, Any], ModelUpdate]
) -> Union[Dict[str, Any], ModelUpdate]:
    """The changes, with what the deployment has reached lowered to its counts.

    Here and not where a writer builds its status, so that none can forget it.
    """
    values = _submitted_values(changes)
    status = values.get("scaling_status", model.scaling_status)
    lowered = with_reached_within(
        status,
        # One that is raised has not reached more than it was asked for before.
        min(model.replicas, values.get("replicas", model.replicas)),
        values.get("roles", model.roles),
    )
    if lowered is status:
        return changes
    if isinstance(changes, dict):
        return {**changes, "scaling_status": lowered}
    # Not a part of what a user submits, but saved with it.
    model.scaling_status = lowered
    return changes
