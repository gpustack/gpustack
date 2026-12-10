"""Select the immutable PD revision owned by a deployment generation."""

from typing import Optional, Sequence, Set, Union

from pydantic import ValidationError
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import ConflictException
from gpustack.schemas.model_revisions import PDExecutionConfig
from gpustack.schemas.models import (
    Model,
    ModelInstance,
    ModelPublic,
    ModelStateEnum,
    PDRevisionState,
    PDRoleRollout,
)
from gpustack.server.model_revisions import (
    deployment_spec,
    execution_spec,
    model_revision_by_id,
)


def active_role_rollout(model: Model) -> Optional[PDRoleRollout]:
    """The role restart in progress in the running execution, if any.

    A pending target starts a new execution of every role, which supersedes a
    restart of some of them.
    """
    state = getattr(model, "pd_revision_state", None)
    if state is None or state.target_revision_id is not None:
        return None
    return state.rollout


def role_revision_id(
    model: Model, role: Optional[str], default: Optional[int]
) -> Optional[int]:
    """The revision a new member of `role` is bound to.

    Args:
        model: The deployment that owns the member.
        role: The member's role.
        default: The revision of the generation the member joins.

    Returns:
        The role's own revision where a role restart gave it one, otherwise
        the generation's.
    """
    state = getattr(model, "pd_revision_state", None)
    if state is None or state.target_revision_id is not None:
        return default
    rollout = state.rollout
    if rollout is None:
        return state.role_revisions.get(role, default)
    if role in rollout.roles:
        return rollout.revision_id
    return state.role_revisions.get(role, state.running_revision_id)


def referenced_revision_ids(state: Optional[PDRevisionState]) -> Set[int]:
    """Every revision the deployment's members may be bound to."""
    if state is None:
        return set()
    revisions = {
        state.running_revision_id,
        state.target_revision_id,
        *state.role_revisions.values(),
    }
    if state.rollout is not None:
        revisions.add(state.rollout.revision_id)
    return revisions - {None}


def execution_revision_id(
    model: Model, members: Sequence[ModelInstance]
) -> Optional[int]:
    """An existing generation keeps its binding even while an edit is pending.

    Role restarts leave the running execution's roles on different revisions
    that agree on everything but the restarted roles' own settings. The
    revision the deployment records as running describes the whole group.
    """
    state = getattr(model, "pd_revision_state", None)
    if state is None:
        return None
    if not members:
        return state.target_revision_id or state.running_revision_id
    revisions = {getattr(member, "pd_revision_id", None) for member in members}
    current = f"{model.id}-{state.execution_id}" if state.execution_id else None
    if (
        state.target_revision_id is None
        and (state.rollout or state.role_revisions)
        and None not in revisions
        and all(member.group_id == current for member in members)
    ):
        # The running execution's own record outlives any one role's members.
        return state.rollout.revision_id if state.rollout else state.running_revision_id
    if len(revisions) == 1:
        return revisions.pop()
    if None in revisions or not (state.role_revisions or state.rollout):
        raise ConflictException(
            message="The PD group has conflicting revision bindings"
        )
    # A group superseded while its roles ran different revisions still stops
    # as one group; its newest revision describes it.
    return max(revisions)


async def load_pd_execution_model(
    session: AsyncSession, model: Model, revision_id: Optional[int]
) -> Union[Model, ModelPublic]:
    if revision_id is None:
        return model
    revision = await model_revision_by_id(session, model.id, revision_id)
    if revision is None or revision.plan is None:
        raise ConflictException(message="The bound PD plan is unavailable")
    try:
        config = PDExecutionConfig(
            revision=revision.revision, spec=revision.spec, plan=revision.plan
        )
        from gpustack.worker.pd_execution import project_pd_execution_model

        effective = project_pd_execution_model(
            ModelPublic.model_validate(model), config
        )
    except (ValidationError, ValueError):
        raise ConflictException(
            message="The bound PD plan cannot be executed"
        ) from None
    effective.replicas = model.replicas
    effective.restart_on_error = model.restart_on_error
    if execution_spec(deployment_spec(model)) == execution_spec(revision.spec):
        counts = {role.name: role.replicas for role in (model.roles or [])}
        for role in effective.roles or []:
            role.replicas = counts.get(role.name, role.replicas)
    return effective


def pd_state_after_reconcile(
    model: Model, instances: Sequence[ModelInstance], state: ModelStateEnum
) -> Optional[PDRevisionState]:
    """Promote a target only after membership and engine readiness converge."""
    binding = model.pd_revision_state
    if binding is None:
        return None
    if model.replicas == 0 and not instances:
        return binding.model_copy(
            update={
                "running_revision_id": None,
                "target_revision_id": None,
                "execution_id": None,
                "role_revisions": {},
                "rollout": None,
            }
        )
    target = binding.target_revision_id
    target_group = f"{model.id}-{binding.execution_id}"
    if (
        target is not None
        and instances
        and state == ModelStateEnum.RUNNING
        and all(
            instance.pd_revision_id == target and instance.group_id == target_group
            for instance in instances
        )
    ):
        return binding.model_copy(
            update={
                "running_revision_id": target,
                "last_successful_revision_id": target,
                "target_revision_id": None,
                "role_revisions": {},
                "rollout": None,
            }
        )
    running = binding.running_revision_id
    if (
        target is not None
        and running is not None
        and not any(
            member.pd_revision_id == running and member.group_id != target_group
            for member in instances
        )
    ):
        return binding.model_copy(update={"running_revision_id": None})
    return binding


def bound_member_matches_current_generation(
    model: Model, instance: ModelInstance
) -> bool:
    """Check a member's immutable binding against the active execution."""
    state = model.pd_revision_state
    if not (
        state
        and state.execution_id
        and instance.pd_revision_id is not None
        and instance.group_id == f"{model.id}-{state.execution_id}"
    ):
        return False
    rollout = active_role_rollout(model)
    if rollout is not None and getattr(instance, "id", None) in rollout.instance_ids:
        return True
    return instance.pd_revision_id == role_revision_id(
        model,
        getattr(instance, "role", None),
        state.target_revision_id or state.running_revision_id,
    )


def bound_member_may_launch(model: Model, instance: ModelInstance) -> bool:
    return (
        bool(model.replicas)
        and instance.draining_since is None
        and bound_member_matches_current_generation(model, instance)
    )


async def bound_members_stale(
    session: AsyncSession, model: Model, members: Sequence[ModelInstance]
) -> Optional[bool]:
    from gpustack.server.pd.role_restart import bound_restart_scope

    scope = await bound_restart_scope(session, model, members)
    return None if scope is None else scope.stale
