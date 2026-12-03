"""Select the immutable PD revision owned by a deployment generation."""

from typing import Optional, Sequence, Union

from pydantic import ValidationError
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import ConflictException
from gpustack.schemas.model_revisions import PDExecutionConfig
from gpustack.schemas.models import (
    Model,
    ModelInstance,
    ModelInstanceStateEnum,
    ModelPublic,
    ModelStateEnum,
    PDRevisionState,
    PDLegacyStatus,
)
from gpustack.server.model_revisions import (
    deployment_spec,
    execution_spec,
    latest_revision,
    model_revision_by_id,
)

_MISSING_LEGACY_EXECUTION_PLAN = "Original frozen execution plan"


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
                "legacy_review_required": False,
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


def legacy_pd_recovery_requires_preview(model: Model) -> bool:
    """Keep unbound legacy launches fenced until a versioned target succeeds."""
    binding = model.pd_revision_state
    return bool(binding and binding.legacy_review_required)


def legacy_pd_member_requires_preview(model: Model, instance: ModelInstance) -> bool:
    return (
        bool(instance.group_id)
        and getattr(instance, "pd_revision_id", None) is None
        and legacy_pd_recovery_requires_preview(model)
    )


def observe_legacy_pd_status(
    model: Model, instances: Sequence[ModelInstance]
) -> Optional[PDLegacyStatus]:
    if getattr(model, "disaggregation", None) is None:
        return None
    binding = model.pd_revision_state
    if binding is None or not binding.legacy_review_required:
        return None
    if any(
        (
            binding.running_revision_id,
            binding.target_revision_id,
            binding.last_successful_revision_id,
        )
    ):
        return None
    registration = binding.legacy_registration
    if model.replicas == 0 and not instances:
        return PDLegacyStatus(
            status="stopped",
            known=registration.known if registration else [],
            missing=list(
                dict.fromkeys(
                    [
                        "Running launch record",
                        _MISSING_LEGACY_EXECUTION_PLAN,
                        *(registration.missing if registration else []),
                    ]
                )
            ),
        )
    if registration is not None:
        missing = [_MISSING_LEGACY_EXECUTION_PLAN, *registration.missing]
        return registration.model_copy(update={"missing": list(dict.fromkeys(missing))})

    running = [
        member
        for member in instances
        if member.state == ModelInstanceStateEnum.RUNNING
        and member.draining_since is None
        and member.group_id
    ]
    known = []
    missing = [_MISSING_LEGACY_EXECUTION_PLAN]
    if len({member.group_id for member in running}) > 1:
        missing.append("A consistent running PD group")
    for role in model.roles or []:
        members = [member for member in running if member.role == role.name]
        if len(members) < role.replicas:
            missing.append(f"{role.name}: running instance")
        for member in members:
            image = getattr(member, "image_name", None)
            if image is None:
                missing.append(f"{member.name}: observed launch image")
            else:
                known.append(f"{member.name}: {image}")
                if "@sha256:" not in image:
                    missing.append(f"{member.name}: immutable image identity")
            if not member.backend_version or (
                role.name == "router" and not role.backend_version
            ):
                missing.append(f"{member.name}: observed program version")
            else:
                known.append(f"{member.name}: {member.backend_version}")
    return PDLegacyStatus(status="incomplete", known=known, missing=missing)
