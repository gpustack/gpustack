"""Select the immutable PD revision owned by a deployment generation."""

from typing import Optional, Sequence, Union

from pydantic import ValidationError
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import ConflictException
from gpustack.schemas.model_revisions import ModelRevision, PDExecutionConfig
from gpustack.schemas.models import (
    Model,
    ModelInstance,
    ModelPublic,
    ModelStateEnum,
    PDRevisionState,
)
from gpustack.server.model_revisions import (
    deployment_spec,
    execution_spec,
    latest_revision,
    model_revision_by_id,
)


def execution_revision_id(
    model: Model, members: Sequence[ModelInstance]
) -> Optional[int]:
    """An existing generation keeps its binding even while an edit is pending."""
    state = getattr(model, "pd_revision_state", None)
    if state is None:
        return None
    if members:
        revisions = {getattr(member, "pd_revision_id", None) for member in members}
        if len(revisions) != 1:
            raise ConflictException(
                message="The PD group has conflicting revision bindings"
            )
        return revisions.pop()
    return state.target_revision_id or state.running_revision_id


async def load_pd_execution_model(
    session: AsyncSession, model: Model, revision_id: Optional[int]
) -> Union[Model, ModelPublic]:
    if revision_id is None:
        return model
    revision = await model_revision_by_id(session, model.id, revision_id)
    return pd_execution_model_from_revision(model, revision)


def pd_execution_model_from_revision(
    model: Model, revision: Optional[ModelRevision]
) -> ModelPublic:
    """Project one bound revision without reading it again during batch refresh."""
    if revision is None or revision.model_id != model.id or revision.plan is None:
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
    return bool(
        state
        and state.execution_id
        and instance.pd_revision_id is not None
        and instance.pd_revision_id
        == (state.target_revision_id or state.running_revision_id)
        and instance.group_id == f"{model.id}-{state.execution_id}"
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
    bound = {getattr(member, "pd_revision_id", None) for member in members}
    if not bound or bound == {None}:
        return None
    latest = await latest_revision(session, model.id, for_update=False)
    if latest is None or latest.plan is None or len(bound) != 1:
        return True
    revision_id = bound.pop()
    if revision_id == latest.id:
        return False
    active = await model_revision_by_id(session, model.id, revision_id)
    return (
        active is None
        or active.plan != latest.plan
        or execution_spec(active.spec) != execution_spec(latest.spec)
    )
