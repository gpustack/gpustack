"""Select the immutable PD revision owned by a deployment generation."""

from enum import Enum
from typing import Any, Dict, Optional, Sequence, Type, Union, get_args, get_origin

from pydantic import BaseModel, ValidationError
from pydantic.fields import FieldInfo
from pydantic_core import PydanticUndefined
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import ConflictException
from gpustack.schemas.model_revisions import ModelRevision, PDExecutionConfig
from gpustack.schemas.models import (
    SWITCHED_FIELDS,
    Model,
    ModelInstance,
    ModelPublic,
    ModelSpecBase,
    ModelStateEnum,
    PDRevisionState,
)
from gpustack.schemas.pd_mode_resolution import PDDeploymentPlan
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


def needs_restart(
    active: Optional[ModelRevision], latest: Optional[ModelRevision]
) -> bool:
    """Whether members bound to ``active`` launch differently than ``latest`` says.

    Not every new revision does: a name or a replica count changes nothing about
    how a member is started, nor does a field added in another release that
    holds its default value.
    """
    if latest is None or latest.plan is None or active is None:
        return True
    return active.id != latest.id and (
        not _equivalent(active.plan, latest.plan, PDDeploymentPlan)
        or not _equivalent(
            execution_spec(active.spec),
            _without_filled_in(execution_spec(latest.spec), active.spec),
            ModelSpecBase,
        )
    )


def _unwrap_model(annotation: Any) -> Optional[Type[BaseModel]]:
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return annotation
    if get_origin(annotation) is Union:
        for arg in get_args(annotation):
            found = _unwrap_model(arg)
            if found is not None:
                return found
    return None


def _unwrap_list_item_model(annotation: Any) -> Optional[Type[BaseModel]]:
    origin = get_origin(annotation)
    if origin is Union:
        for arg in get_args(annotation):
            found = _unwrap_list_item_model(arg)
            if found is not None:
                return found
        return None
    if origin is list:
        args = get_args(annotation)
        return _unwrap_model(args[0]) if args else None
    return None


def _unwrap_dict_value_model(annotation: Any) -> Optional[Type[BaseModel]]:
    origin = get_origin(annotation)
    if origin is Union:
        for arg in get_args(annotation):
            found = _unwrap_dict_value_model(arg)
            if found is not None:
                return found
        return None
    if origin is dict:
        args = get_args(annotation)
        return _unwrap_model(args[1]) if len(args) == 2 else None
    return None


def _is_default_value(value: Any, field_info: Optional[FieldInfo]) -> bool:
    if value is None:
        return True
    if field_info is None:
        return False
    if field_info.default is not PydanticUndefined:
        default = field_info.default
    elif field_info.default_factory is not None:
        default = field_info.default_factory()
    else:
        return False
    if isinstance(default, BaseModel):
        default = default.model_dump(mode="json")
    elif isinstance(default, Enum):
        default = default.value
    return value == default


def _equivalent(left: Any, right: Any, annotation: Any = None) -> bool:
    if isinstance(left, dict) and isinstance(right, dict):
        return _dicts_equivalent(left, right, annotation)
    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            return False
        item_model = _unwrap_list_item_model(annotation)
        if item_model is None:
            return left == right
        return all(_equivalent(a, b, item_model) for a, b in zip(left, right))
    return left == right


def _dicts_equivalent(
    left: Dict[str, Any], right: Dict[str, Any], annotation: Any
) -> bool:
    model_cls = _unwrap_model(annotation)
    if model_cls is None:
        if set(left) != set(right):
            return False
        value_model = _unwrap_dict_value_model(annotation)
        if value_model is None:
            return left == right
        return all(_equivalent(left[k], right[k], value_model) for k in left)
    fields = model_cls.model_fields
    for key in set(left) | set(right):
        field_info = fields.get(key)
        if key not in left:
            if not _is_default_value(right[key], field_info):
                return False
        elif key not in right:
            if not _is_default_value(left[key], field_info):
                return False
        else:
            # switched_settings / switched_role_settings strip None keys from
            # SWITCHED_FIELDS, so missing keys there mean explicit None rather
            # than a schema default and must be compared exactly.
            child_annotation = (
                None
                if key in SWITCHED_FIELDS
                else (field_info.annotation if field_info else None)
            )
            if not _equivalent(left[key], right[key], child_annotation):
                return False
    return True


def _without_filled_in(spec: Dict[str, Any], before: Dict[str, Any]) -> Dict[str, Any]:
    """``spec`` without what the scheduler added to ``before``.

    It writes down what it worked out for manually selected GPUs. The next edit
    saves that along with its own change, but the members run with it already.
    """
    result = dict(spec)
    field = "distributed_inference_across_workers"
    if field in before and not before[field]:
        result[field] = before[field]
    chosen, chosen_before = spec.get("gpu_selector"), before.get("gpu_selector")
    if chosen and chosen_before and not chosen_before.get("gpus_per_replica"):
        width = {
            key: value
            for key, value in chosen_before.items()
            if key == "gpus_per_replica"
        }
        rest = {k: v for k, v in chosen.items() if k != "gpus_per_replica"}
        result["gpu_selector"] = {**rest, **width}
    return result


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
    return needs_restart(active, latest)
