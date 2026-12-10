"""History operations scoped to an authorized model deployment."""

import math
from typing import Annotated, Any, Dict, Optional

from fastapi import APIRouter, Depends, Query, Request, Response
from pydantic import ValidationError
from sqlalchemy import delete, func
from sqlmodel import select

from gpustack.api.management_audit import ManagementAudit
from gpustack.api.exceptions import (
    BadRequestException,
    ConflictException,
    ForbiddenException,
    NotFoundException,
)
from gpustack.schemas.common import Pagination
from gpustack.schemas.deployment_document import (
    DeploymentChange,
    deployment_config_view,
)
from gpustack.schemas.model_revisions import (
    ModelRevision,
    ModelRevisionPublic,
    ModelRevisionSummary,
    ModelRevisionsPublic,
    ModelRollbackPreview,
    ModelRollbackRequest,
    PDExecutionConfig,
)
from gpustack.schemas.models import (
    Model,
    ModelPublic,
    ModelUpdate,
    PDRevisionStatus,
)
from gpustack.schemas.principals import PrincipalType
from gpustack.server.deps import SessionDep, TenantContextDep
from gpustack.server.model_revisions import (
    REVISION_FIELDS,
    deployment_spec,
    ensure_baseline,
    lock_model,
    pd_revision_has_live_members,
    pd_revision_status,
    prepare_history_read,
    protected_pd_revisions,
    public_pd_plan,
)


async def require_history_user(ctx: TenantContextDep) -> None:
    # Management authentication also accepts worker and cluster credentials.
    if ctx.user.kind == PrincipalType.SYSTEM:
        raise ForbiddenException(
            message="System principals cannot access model history"
        )


router = APIRouter(dependencies=[Depends(require_history_user)])


def _rollback_spec(model: Model, spec: Dict[str, Any]) -> Dict[str, Any]:
    # Absent fields carry no historical value; preserve their live configuration.
    return {
        **deployment_spec(model),
        **{field: spec[field] for field in REVISION_FIELDS if field in spec},
    }


async def _find_revision(
    session, model_id: int, revision: int, *, for_update: bool = False
) -> ModelRevision:
    statement = select(ModelRevision).where(
        ModelRevision.model_id == model_id, ModelRevision.revision == revision
    )
    if for_update:
        statement = statement.with_for_update()
    item = (await session.exec(statement)).one_or_none()
    if item is None:
        raise NotFoundException(message="Model revision not found")
    return item


def _assert_rollback_plan_executable(model: Model, target: ModelRevision) -> None:
    """Project the historical plan the way a bound member will launch it.

    The plan is frozen, so a revision whose plan no longer parses or no longer
    covers its saved roles would only fail once its members start.
    """
    from gpustack.worker.pd_execution import project_pd_execution_model

    try:
        project_pd_execution_model(
            ModelPublic.model_validate(model),
            PDExecutionConfig(
                revision=target.revision, spec=target.spec, plan=target.plan
            ),
        )
    except (ValidationError, ValueError):
        raise ConflictException(
            message="This revision's execution plan cannot be executed. "
            "Preview and save the desired deployment configuration."
        ) from None


async def _rollback_runtime_status(
    session: SessionDep, model: Model
) -> Optional[PDRevisionStatus]:
    if model.pd_revision_state is None:
        return None
    return await pd_revision_status(session, model, for_update=True)


async def _check_rollback_preview(
    session: SessionDep,
    model: Model,
    latest: ModelRevision,
    body: ModelRollbackRequest,
) -> None:
    fields = body.model_fields_set
    if fields.isdisjoint(
        {
            "expected_saved_revision",
            "expected_running_revision",
            "expected_target_revision",
        }
    ):
        return
    status = await _rollback_runtime_status(session, model)
    observed = {
        "expected_saved_revision": latest.revision,
        "expected_running_revision": status.running_revision if status else None,
        "expected_target_revision": status.target_revision if status else None,
    }
    if any(
        getattr(body, field) != revision
        for field, revision in observed.items()
        if field in fields
    ):
        raise ConflictException(
            message="The deployment revision changed. Refresh the rollback preview."
        )


@router.get("/{id}/revisions", response_model=ModelRevisionsPublic)
async def list_model_revisions(
    session: SessionDep,
    ctx: TenantContextDep,
    id: int,
    page: Annotated[int, Query(ge=1)] = 1,
    perPage: Annotated[int, Query(ge=1, le=100)] = 20,
) -> ModelRevisionsPublic:
    await prepare_history_read(session, ctx, id)
    total = (
        await session.exec(
            select(func.count())
            .select_from(ModelRevision)
            .where(ModelRevision.model_id == id)
        )
    ).one()
    # Project metadata in SQL so list requests never load configuration values.
    rows = (
        await session.exec(
            select(
                ModelRevision.id,
                ModelRevision.model_id,
                ModelRevision.revision,
                ModelRevision.created_at,
                ModelRevision.created_by,
            )
            .where(ModelRevision.model_id == id)
            .order_by(ModelRevision.revision.desc())
            .offset((page - 1) * perPage)
            .limit(perPage)
        )
    ).all()
    result = ModelRevisionsPublic(
        items=[ModelRevisionSummary.model_validate(dict(row._mapping)) for row in rows],
        pagination=Pagination(
            page=page,
            perPage=perPage,
            total=total,
            totalPage=math.ceil(total / perPage),
        ),
    )
    return result


@router.get("/{id}/revisions/{revision}", response_model=ModelRevisionPublic)
async def get_model_revision(
    session: SessionDep,
    ctx: TenantContextDep,
    id: int,
    revision: int,
) -> ModelRevisionPublic:
    await prepare_history_read(session, ctx, id)
    item = await _find_revision(session, id, revision)
    result = ModelRevisionPublic(
        **item.model_dump(exclude={"spec", "plan"}),
        spec=deployment_config_view(item.spec),
        plan=public_pd_plan(item.plan),
    )
    return result


@router.post("/{id}/rollback-preview", response_model=ModelRollbackPreview)
async def preview_model_rollback(
    session: SessionDep,
    ctx: TenantContextDep,
    id: int,
    body: ModelRollbackRequest,
) -> ModelRollbackPreview:
    model = await lock_model(session, ctx, id)
    latest = await ensure_baseline(session, model)
    target = await _find_revision(session, id, body.target_revision, for_update=True)
    current = deployment_spec(model)
    desired = _rollback_spec(model, target.spec)
    changes = [
        DeploymentChange(
            field=field, current=current.get(field), desired=desired.get(field)
        )
        for field in REVISION_FIELDS
        if current.get(field) != desired.get(field)
    ]
    plan_changed = latest.plan != target.plan
    status = await _rollback_runtime_status(session, model)
    result = ModelRollbackPreview(
        current_revision=latest.revision,
        target_revision=target.revision,
        running_revision=status.running_revision if status else None,
        apply_target_revision=status.target_revision if status else None,
        current=deployment_config_view(current),
        desired=deployment_config_view(desired),
        changes=changes,
        changed=bool(changes) or plan_changed,
        plan_changed=plan_changed,
        current_plan=public_pd_plan(latest.plan),
        target_plan=public_pd_plan(target.plan),
    )
    await session.commit()
    return result


@router.post("/{id}/rollback", response_model=ModelPublic)
async def rollback_model(
    session: SessionDep,
    ctx: TenantContextDep,
    id: int,
    body: ModelRollbackRequest,
    request: Request = None,
) -> ModelPublic:
    from gpustack.routes.models import save_model_update

    with ManagementAudit(
        ctx, "model.rollback", request, id, target_revision=body.target_revision
    ) as audit:
        model = await lock_model(session, ctx, id)
        audit.bind_owner(model)
        latest = await ensure_baseline(session, model)
        await _check_rollback_preview(session, model, latest, body)
        target = await _find_revision(
            session, id, body.target_revision, for_update=True
        )
        desired = _rollback_spec(model, target.spec)
        # A plain revision turns PD off and needs no plan; a PD revision saved
        # before plans were recorded cannot be executed by a versioned deployment.
        if (
            latest.plan is not None
            and target.plan is None
            and desired.get("disaggregation") is not None
        ):
            raise ConflictException(
                message="This revision has no recorded execution plan. Preview and save the desired deployment configuration."
            )
        if target.plan is not None:
            _assert_rollback_plan_executable(model, target)
        # Identity, access settings and retention always come from the live resource.
        data = model.model_dump(include=set(ModelUpdate.model_fields))
        data.update(desired)
        try:
            model_in = ModelUpdate.model_validate(data)
        except ValidationError:
            raise BadRequestException(
                message="Historical deployment configuration is invalid"
            ) from None
        options = {"restart": True} if body.restart else {}
        return await save_model_update(
            session,
            ctx,
            model,
            model_in,
            rollback_revision=target,
            audit=audit,
            **options,
        )


@router.delete("/{id}/revisions/{revision}", status_code=204)
async def delete_model_revision(
    session: SessionDep,
    ctx: TenantContextDep,
    id: int,
    revision: int,
) -> Response:
    model = await lock_model(session, ctx, id)
    latest = await ensure_baseline(session, model)
    target = await _find_revision(session, id, revision, for_update=True)
    if target.revision == latest.revision:
        raise ConflictException(message="The latest model revision cannot be deleted")
    reason = protected_pd_revisions(model).get(target.id)
    if reason:
        raise ConflictException(message=f"{reason} cannot be deleted")
    if await pd_revision_has_live_members(session, model.id, target.id):
        raise ConflictException(
            message="A revision used by a live model instance cannot be deleted"
        )
    await session.execute(delete(ModelRevision).where(ModelRevision.id == target.id))
    await session.commit()
    return Response(status_code=204)
