"""Deployment configuration snapshots, history reads and transactional writes."""

from copy import deepcopy
import logging
from typing import Any, Dict, Optional, Sequence, Union

from pydantic import ValidationError
from sqlalchemy import delete, func, or_
from sqlalchemy.orm import aliased, load_only
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import BadRequestException
from gpustack.api.tenant import TenantContext, assert_resource_visible
from gpustack.schemas.models import (
    SWITCHED_FIELDS,
    Model,
    ModelBase,
    ModelInstance,
    ModelSource,
    PDPlanRoleSummary,
    PDPlanSummary,
    PDRevisionState,
    PDRevisionStatus,
    RoleSpec,
    default_backend,
    find_role,
    schedule_sets_floor,
    switched_role_settings,
    switched_settings,
)
from gpustack.schemas.pd_mode_resolution import PDDeploymentPlan
from gpustack.schemas.pd_modes import PDRouterMembershipUpdateEnum
from gpustack.schemas.model_revisions import ModelRevision, ModelRollbackPreview
from gpustack.schemas.deployment_document import (
    DeploymentChange,
    deployment_config_view,
)
from gpustack.validation.scheduler import server_validation

logger = logging.getLogger(__name__)

# An explicit projection keeps new runtime fields out of saved configuration.
REVISION_FIELDS = (
    "source",
    "huggingface_repo_id",
    "huggingface_filename",
    "model_scope_model_id",
    "model_scope_file_path",
    "local_path",
    "replicas",
    "categories",
    "placement_strategy",
    "cpu_offloading",
    "distributed_inference_across_workers",
    "worker_selector",
    "gpu_selector",
    "gpu_type_selector",
    "backend",
    "backend_version",
    "backend_parameters",
    "scheduler_validation",
    "image_name",
    "run_command",
    "native_anthropic_api",
    "generic_proxy",
    "request_priority_mode",
    "env",
    "volume_mounts",
    "restart_on_error",
    "extended_kv_cache",
    "speculative_config",
    "scaling_schedule",
    "autoscaling_policy",
    "resource_pool_id",
    "lora_list",
    "roles",
    "disaggregation",
    "gather",
)


def deployment_spec(model: ModelBase) -> Dict[str, Any]:
    """Return detached, normalized user configuration without identity or status."""
    data = model.model_dump(mode="json", include=set(REVISION_FIELDS))
    schedule = data.get("scaling_schedule")
    if schedule:
        schedule.pop("paused", None)
    if (
        schedule
        and schedule.get("enabled")
        and not schedule_sets_floor(model.autoscaling_policy, model.scaling_schedule)
    ):
        data["replicas"] = schedule["baseline_replicas"]
    _normalize_spec(data, model.name)
    return data


def _normalize_spec(
    data: Dict[str, Any], model_name: str, inherited: bool = False
) -> None:
    for field in (
        "worker_selector",
        "env",
        "volume_mounts",
        "backend_parameters",
        "lora_list",
        "roles",
    ):
        if not inherited and field in data and not data[field]:
            data[field] = None
    gpu_selector = data.get("gpu_selector")
    if isinstance(gpu_selector, dict) and not gpu_selector.get("label_selector"):
        gpu_selector["label_selector"] = None
    for adapter in data.get("lora_list") or []:
        adapter.pop("path", None)
        adapter.pop("model_file_id", None)
        adapter["lora_name"] = adapter["lora_name"].removeprefix(f"{model_name}:")
    for role in data.get("roles") or []:
        _normalize_spec(role, model_name, inherited=True)


def rollback_spec(current: Dict[str, Any], spec: Dict[str, Any]) -> Dict[str, Any]:
    # Absent fields carry no historical value; preserve their live configuration,
    # except volume_mounts which historical snapshots omitted before it existed.
    # Defaulting missing volume_mounts to None prevents live deployment mounts
    # from leaking onto restored roles and aligns preview diffs with current specs.
    desired = {
        **current,
        **{field: spec[field] for field in REVISION_FIELDS if field in spec},
    }
    if "volume_mounts" not in spec:
        desired["volume_mounts"] = None
    # Match preserve_validation_preferences without validating historical
    # snapshots or changing the stored revision during preview.
    locked = server_validation() is not None
    if locked:
        desired["scheduler_validation"] = current.get("scheduler_validation")
    if isinstance(spec.get("roles"), list):
        previous = {
            role["name"]: role.get("scheduler_validation")
            for role in current.get("roles") or []
        }
        desired["roles"] = deepcopy(spec["roles"])
        for role in desired["roles"]:
            if not isinstance(role, dict):
                continue
            name = role.get("name")
            if isinstance(name, str) and (locked or "scheduler_validation" not in role):
                role["scheduler_validation"] = previous.get(name)
            if "volume_mounts" not in role:
                role["volume_mounts"] = None
    # A historical default selects the engine for the target source. Replaying
    # a null would instead ask the update endpoint to clear the live engine.
    if desired.get("backend") in (None, "") and desired.get("backend") != current.get(
        "backend"
    ):
        try:
            source = ModelSource.model_validate(desired)
        except ValidationError as err:
            raise BadRequestException(
                message="Historical deployment source is invalid"
            ) from err
        desired["backend"] = default_backend(source).value
    return desired


def build_rollback_preview(
    model: ModelBase,
    latest: ModelRevision,
    target: ModelRevision,
    status: Optional[PDRevisionStatus],
) -> ModelRollbackPreview:
    """Compare saved deployment inputs and frozen plans without writing history."""
    current = deployment_spec(model)
    desired = rollback_spec(current, target.spec)
    changes = [
        DeploymentChange(
            field=field, current=current.get(field), desired=desired.get(field)
        )
        for field in REVISION_FIELDS
        if current.get(field) != desired.get(field)
    ]
    plan_changed = latest.plan != target.plan
    return ModelRollbackPreview(
        current_revision=latest.revision,
        target_revision=target.revision,
        running_revision=status.running_revision if status else None,
        apply_target_revision=status.target_revision if status else None,
        current=deployment_config_view(current),
        desired=deployment_config_view(desired),
        changes=changes,
        changed=bool(changes) or plan_changed,
        plan_changed=plan_changed,
        current_plan=public_pd_plan(latest.plan, spec=latest.spec),
        target_plan=public_pd_plan(target.plan, spec=target.spec),
    )


async def lock_model(session: AsyncSession, ctx: TenantContext, model_id: int) -> Model:
    """Serialize history changes and refresh rows already loaded by an import plan."""
    statement = (
        select(Model)
        .where(Model.id == model_id)
        .with_for_update()
        .execution_options(populate_existing=True)
    )
    model = (await session.exec(statement)).one_or_none()
    assert_resource_visible(ctx, model, not_found_message="Model not found")
    return model


async def prepare_history_read(
    session: AsyncSession, ctx: TenantContext, model_id: int
) -> None:
    """Authorize a history read and commit a baseline only when history is absent."""
    model = (
        await session.exec(
            select(Model)
            .where(Model.id == model_id)
            .execution_options(populate_existing=True)
        )
    ).one_or_none()
    assert_resource_visible(ctx, model, not_found_message="Model not found")
    revision_id = (
        await session.exec(
            select(ModelRevision.id).where(ModelRevision.model_id == model_id).limit(1)
        )
    ).first()
    if revision_id is not None:
        return

    # Refresh and recheck under the parent lock: another request may have
    # initialized history or changed the configuration since the ordinary read.
    model = await lock_model(session, ctx, model_id)
    await ensure_baseline(session, model)
    # Release the initialization lock before reading the response. Ending the
    # transaction also replaces a MySQL repeatable-read snapshot with no history.
    await session.commit()


_NON_EXECUTION_FIELDS = frozenset(
    {
        "replicas",
        "categories",
        "restart_on_error",
        "native_anthropic_api",
        "generic_proxy",
        "scaling_schedule",
        "autoscaling_policy",
        "resource_pool_id",
        "scheduler_validation",
    }
)


def execution_spec(spec: Dict[str, Any]) -> Dict[str, Any]:
    """Compare launch inputs independently of active role counts and non-runtime fields."""
    executable = {
        key: value for key, value in spec.items() if key not in _NON_EXECUTION_FIELDS
    }
    for field in SWITCHED_FIELDS:
        executable[field] = switched_settings(field, spec.get(field))
    if not executable.get("volume_mounts"):
        executable.pop("volume_mounts", None)
    if spec.get("roles"):
        roles = []
        for role in spec["roles"]:
            entry = {
                key: value
                for key, value in role.items()
                if key not in ("replicas", "scheduler_validation")
            }
            # Historical snapshots omit volume_mounts; treat missing and None
            # identically while preserving an explicit empty list [] override.
            if entry.get("volume_mounts") is None:
                entry.pop("volume_mounts", None)
            for field in SWITCHED_FIELDS:
                entry[field] = switched_role_settings(
                    field, role.get(field), spec.get(field)
                )
            roles.append(entry)
        executable["roles"] = roles
    return executable


async def latest_revision(
    session: AsyncSession, model_id: int, *, for_update: bool = True
) -> Optional[ModelRevision]:
    # Locking reads also see the latest committed history under MySQL's
    # repeatable-read isolation after waiting for the parent row lock.
    statement = (
        select(ModelRevision)
        .where(ModelRevision.model_id == model_id)
        .order_by(ModelRevision.revision.desc())
        .limit(1)
    )
    if for_update:
        statement = statement.with_for_update()
    return (await session.exec(statement)).first()


async def model_revision_by_id(
    session: AsyncSession, model_id: int, revision_id: int
) -> Optional[ModelRevision]:
    statement = select(ModelRevision).where(
        ModelRevision.model_id == model_id, ModelRevision.id == revision_id
    )
    return (await session.exec(statement)).one_or_none()


async def ensure_baseline(session: AsyncSession, model: Model) -> ModelRevision:
    """Save the pre-edit configuration once; callers hold the parent row lock."""
    latest = await latest_revision(session, model.id)
    if latest is None:
        latest = await append_revision(session, model, 1)
    return latest


class _UnspecifiedPlan:
    pass


_UNSPECIFIED_PLAN = _UnspecifiedPlan()


async def append_revision(
    session: AsyncSession,
    model: Model,
    revision: int,
    created_by: Optional[int] = None,
    *,
    plan: Optional[Dict[str, Any]] = None,
) -> ModelRevision:
    item = ModelRevision(
        model_id=model.id,
        revision=revision,
        spec=deployment_spec(model),
        plan=deepcopy(plan),
        created_by=created_by,
    )
    session.add(item)
    await session.flush()
    return item


async def record_update(
    session: AsyncSession,
    model: Model,
    before: Dict[str, Any],
    latest: ModelRevision,
    created_by: Optional[int] = None,
    *,
    plan: Union[Dict[str, Any], _UnspecifiedPlan, None] = _UNSPECIFIED_PLAN,
    force_revision: bool = False,
) -> ModelRevision:
    """Record a configuration or plan change under the model row lock."""
    spec_changed = deployment_spec(model) != before
    if isinstance(plan, _UnspecifiedPlan):
        if spec_changed and latest.plan is not None:
            raise ValueError("A managed deployment edit must supply the resulting plan")
        plan_changed = False
        plan = None
    else:
        plan_changed = plan != latest.plan
    if spec_changed or plan_changed or force_revision:
        latest = await append_revision(
            session, model, latest.revision + 1, created_by, plan=plan
        )
    await prune_revisions(session, model)
    return latest


def protected_pd_revisions(model: Model) -> Dict[int, str]:
    state = model.pd_revision_state
    if state is None:
        return {}
    references = (
        (state.last_successful_revision_id, "The last successful PD revision"),
        (state.target_revision_id, "The PD apply target"),
        (state.running_revision_id, "The running PD revision"),
    )
    return {revision: reason for revision, reason in references if revision is not None}


def _live_pd_revision_ids(model_id: int):
    return select(ModelInstance.pd_revision_id).where(
        ModelInstance.model_id == model_id,
        ModelInstance.deleted_at.is_(None),
        ModelInstance.pd_revision_id.is_not(None),
    )


async def pd_revision_has_live_members(
    session: AsyncSession, model_id: int, revision_id: int
) -> bool:
    statement = (
        _live_pd_revision_ids(model_id)
        .where(ModelInstance.pd_revision_id == revision_id)
        .limit(1)
    )
    return (await session.exec(statement)).first() is not None


def _validation_error_summary(exc: ValidationError) -> list[tuple[tuple, str]]:
    """Return error locations and types without raw input values or secrets."""
    return [
        (err["loc"], err["type"])
        for err in exc.errors(
            include_input=False, include_url=False, include_context=False
        )
    ]


def _router_role_from_spec(
    spec: Optional[Dict[str, Any]], *, model_id: Optional[int] = None
) -> Optional[RoleSpec]:
    """Extract the router RoleSpec from a persisted revision spec when valid."""
    if not isinstance(spec, dict):
        return None
    for entry in spec.get("roles") or []:
        if isinstance(entry, RoleSpec):
            if entry.name == "router":
                return entry
        elif isinstance(entry, dict) and entry.get("name") == "router":
            try:
                return RoleSpec.model_validate(entry)
            except ValidationError as exc:
                logger.warning(
                    "Invalid persisted PD router role for model %s: %s",
                    model_id,
                    _validation_error_summary(exc),
                )
                return None
    return None


def public_pd_plan(
    data: Optional[Dict[str, Any]],
    *,
    spec: Optional[Dict[str, Any]] = None,
    router_role: Optional[RoleSpec] = None,
) -> Optional[PDPlanSummary]:
    """Expose component identities without execution inputs."""
    if data is None:
        return None
    try:
        plan = PDDeploymentPlan.model_validate(data)
    except ValidationError:
        return None
    from gpustack.utils.pd_router_membership import plan_membership_update_policy

    effective_router_role = (
        router_role if router_role is not None else _router_role_from_spec(spec)
    )
    return PDPlanSummary(
        mode=plan.mode,
        topology=plan.topology,
        router=plan.router,
        membership_update=plan_membership_update_policy(
            plan, router_role=effective_router_role
        ),
        features=plan.features,
        roles={
            name: PDPlanRoleSummary(
                backend=role.backend,
                backend_version=role.backend_version,
                image_name=role.image_name or role.pull_reference,
                image_source=role.image_source,
                manifest_digest=(
                    role.artifact.manifest_digest if role.artifact else None
                ),
                platform=role.artifact.platform if role.artifact else None,
            )
            for name, role in plan.roles.items()
        },
    )


def model_pd_membership_update(
    model: ModelBase,
    plan_data: Optional[Dict[str, Any]] = None,
    *,
    spec: Optional[Dict[str, Any]] = None,
    router_role: Optional[RoleSpec] = None,
    use_model_router_role: bool = True,
) -> Optional[PDRouterMembershipUpdateEnum]:
    """Resolve the Router membership policy reported for one PD deployment."""
    if getattr(model, "disaggregation", None) is None:
        return None
    if plan_data is not None:
        try:
            plan = PDDeploymentPlan.model_validate(plan_data)
        except ValidationError as exc:
            logger.warning(
                "Invalid persisted PD plan for model %s: %s",
                getattr(model, "id", None),
                _validation_error_summary(exc),
            )
            return None
        from gpustack.utils.pd_router_membership import (
            plan_membership_update_policy,
        )

        effective_router_role = router_role
        if effective_router_role is None and spec is not None:
            effective_router_role = _router_role_from_spec(
                spec, model_id=getattr(model, "id", None)
            )
        if effective_router_role is None and use_model_router_role:
            effective_router_role = find_role(model, "router")
        return plan_membership_update_policy(plan, router_role=effective_router_role)
    from gpustack.server.pd.router_membership import membership_policy

    return membership_policy(model)


async def pd_revision_status(
    session: AsyncSession,
    model: Model,
    *,
    include_legacy: bool = False,
    for_update: bool = False,
) -> Optional[PDRevisionStatus]:
    """Use only history metadata in the deployment's own model scope."""
    state = model.pd_revision_state
    if state is None and not include_legacy:
        return None

    head = aliased(ModelRevision)
    latest = (
        select(head.id)
        .where(head.model_id == model.id)
        .order_by(head.revision.desc())
        .limit(1)
        .scalar_subquery()
    )
    statement = select(ModelRevision.id, ModelRevision.revision).where(
        ModelRevision.model_id == model.id,
        or_(
            ModelRevision.id == latest,
            ModelRevision.id.in_(list(protected_pd_revisions(model))),
        ),
    )
    if for_update:
        statement = statement.with_for_update()
    revisions = dict((await session.exec(statement)).all())
    return _pd_revision_status(state, revisions)


def _pd_revision_status(
    state: Optional[PDRevisionState], revisions: Dict[int, int]
) -> PDRevisionStatus:
    return PDRevisionStatus(
        saved_revision=max(revisions.values(), default=None),
        running_revision=revisions.get(state.running_revision_id) if state else None,
        target_revision=revisions.get(state.target_revision_id) if state else None,
        last_successful_revision=(
            revisions.get(state.last_successful_revision_id) if state else None
        ),
    )


async def _load_pd_revision_rows(
    session: AsyncSession,
    models: Sequence[Model],
    *,
    include_protected_plans: bool = False,
) -> tuple[
    Dict[int, ModelRevision],
    Dict[int, PDRevisionStatus],
    Dict[int, Optional[Dict[str, Any]]],
    Dict[int, Optional[Dict[str, Any]]],
]:
    """Load revision status (and optionally active plans/specs) for a model page."""
    by_model = {
        model.id: model for model in models if model.pd_revision_state is not None
    }
    if not by_model:
        return {}, {}, {}, {}
    model_ids = list(by_model)
    latest = (
        select(
            ModelRevision.model_id, func.max(ModelRevision.revision).label("version")
        )
        .where(ModelRevision.model_id.in_(model_ids))
        .group_by(ModelRevision.model_id)
        .subquery()
    )
    statement = (
        select(ModelRevision)
        .join(
            latest,
            (ModelRevision.model_id == latest.c.model_id)
            & (ModelRevision.revision == latest.c.version),
        )
        .options(
            load_only(
                ModelRevision.model_id, ModelRevision.revision, ModelRevision.plan
            )
        )
    )
    heads = {row.model_id: row for row in (await session.exec(statement)).all()}
    versions = {model_id: {} for model_id in model_ids}
    plans_by_revision: Dict[tuple[int, int], Optional[Dict[str, Any]]] = {}
    for model_id, head in heads.items():
        versions[model_id][head.id] = head.revision
        plans_by_revision[(model_id, head.id)] = head.plan
    protected_ids = {
        revision_id
        for model in by_model.values()
        for revision_id in protected_pd_revisions(model)
    }
    if protected_ids:
        columns = [
            ModelRevision.model_id,
            ModelRevision.id,
            ModelRevision.revision,
        ]
        if include_protected_plans:
            columns.append(ModelRevision.plan)
        protected = await session.exec(
            select(*columns).where(
                ModelRevision.model_id.in_(model_ids),
                ModelRevision.id.in_(protected_ids),
            )
        )
        for row in protected.all():
            model_id, revision_id, revision = row[0], row[1], row[2]
            versions[model_id][revision_id] = revision
            if include_protected_plans:
                plans_by_revision[(model_id, revision_id)] = row[3]

    statuses = {
        model_id: _pd_revision_status(model.pd_revision_state, versions[model_id])
        for model_id, model in by_model.items()
    }
    active_plans: Dict[int, Optional[Dict[str, Any]]] = {}
    active_specs: Dict[int, Optional[Dict[str, Any]]] = {}
    if include_protected_plans:
        stale_active_by_model: Dict[int, int] = {}
        for model_id, model in by_model.items():
            state = model.pd_revision_state
            head = heads.get(model_id)
            active_id = (
                state.running_revision_id
                or state.target_revision_id
                or (head.id if head is not None else None)
            )
            active_plans[model_id] = (
                plans_by_revision.get((model_id, active_id))
                if active_id is not None
                else None
            )
            if active_id is not None and (head is None or active_id != head.id):
                stale_active_by_model[model_id] = active_id
        if stale_active_by_model:
            stale_rows = await session.exec(
                select(
                    ModelRevision.model_id,
                    ModelRevision.id,
                    ModelRevision.spec,
                ).where(
                    ModelRevision.model_id.in_(list(stale_active_by_model)),
                    ModelRevision.id.in_(set(stale_active_by_model.values())),
                )
            )
            spec_by_revision = {(row[0], row[1]): row[2] for row in stale_rows.all()}
            for model_id, revision_id in stale_active_by_model.items():
                active_specs[model_id] = spec_by_revision.get((model_id, revision_id))
    return heads, statuses, active_plans, active_specs


async def list_pd_revision_status(
    session: AsyncSession, models: Sequence[Model]
) -> tuple[Dict[int, ModelRevision], Dict[int, PDRevisionStatus]]:
    """Load revision status for the already-authorized page in two queries."""
    heads, statuses, _, _ = await _load_pd_revision_rows(session, models)
    return heads, statuses


async def list_pd_revision_summaries(
    session: AsyncSession, models: Sequence[Model]
) -> tuple[
    Dict[int, ModelRevision],
    Dict[int, PDRevisionStatus],
    Dict[int, Optional[Dict[str, Any]]],
    Dict[int, Optional[Dict[str, Any]]],
]:
    """Load revision status, active plans, and non-head active specs for a model page."""
    return await _load_pd_revision_rows(session, models, include_protected_plans=True)


async def prune_revisions(session: AsyncSession, model: Model) -> None:
    """Retain the latest configuration plus the requested number of older ones."""
    # Offset N selects the (N + 1)th newest revision. Keep that boundary and
    # delete only older entries, retaining N older revisions plus the latest.
    statement = (
        select(ModelRevision.revision)
        .where(ModelRevision.model_id == model.id)
        .order_by(ModelRevision.revision.desc())
        .offset(model.revision_history_limit)
        .limit(1)
        .with_for_update()
    )
    boundary = (await session.exec(statement)).first()
    if boundary is not None:
        statement = delete(ModelRevision).where(
            ModelRevision.model_id == model.id,
            ModelRevision.revision < boundary,
            ModelRevision.id.not_in(_live_pd_revision_ids(model.id)),
        )
        protected = protected_pd_revisions(model)
        if protected:
            statement = statement.where(ModelRevision.id.not_in(list(protected)))
        await session.execute(statement)
