"""Check and resolve an update to a deployment's selected PD recipe."""

from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import ConflictException, NotFoundException
from gpustack.schemas.model_revisions import ModelRevision
from gpustack.schemas.models import Model, ModelUpdate
from gpustack.schemas.pd_mode_resolution import PDDeploymentPlan, PDDeploymentResolution
from gpustack.server.model_revisions import latest_revision
from gpustack.server.pd_mode_catalog import load_pd_mode_catalog
from gpustack.server.pd_mode_resolver import (
    load_pd_deployment_resolution,
    resolution_can_commit,
)


def check_catalog_update_allowed(model: Model, latest: ModelRevision) -> None:
    state = model.pd_revision_state
    if not state or model.disaggregation is None or latest.plan is None:
        raise NotFoundException(message="This deployment has no verified PD baseline.")
    if model.disaggregation.recipe_revision is not None:
        raise ConflictException(
            message="The deployment's PD recipe revision is pinned."
        )
    if (
        state.target_revision_id
        or state.running_revision_id not in (None, latest.id)
        or state.legacy_review_required
    ):
        raise ConflictException(
            message="Apply or discard the saved deployment change before updating the PD recipe."
        )


async def resolve_catalog_update(
    session: AsyncSession, model: Model, *, for_update: bool = False
) -> tuple[ModelRevision, ModelUpdate, PDDeploymentResolution]:
    latest = await latest_revision(session, model.id, for_update=for_update)
    if latest is None:
        raise NotFoundException(message="This deployment has no saved revision.")
    draft, resolution = await _resolve_catalog_update(session, model, latest)
    return latest, draft, resolution


async def _resolve_catalog_update(
    session: AsyncSession, model: Model, latest: ModelRevision
) -> tuple[ModelUpdate, PDDeploymentResolution]:
    check_catalog_update_allowed(model, latest)
    current = PDDeploymentPlan.model_validate(latest.plan)
    recipes = load_pd_mode_catalog().recipes.get(current.mode, [])
    if not any(
        candidate.revision > current.recipe_revision
        and candidate.status == 'active'
        and candidate.auto_select
        for recipe in recipes
        if (recipe.topology, recipe.router) == (current.topology, current.router)
        for candidate in recipe.revisions
    ):
        raise NotFoundException(
            message="No newer compatible PD recipe revision is available."
        )
    draft = ModelUpdate.model_validate(model)
    result = await load_pd_deployment_resolution(
        session,
        draft,
        owner_principal_id=model.owner_principal_id,
        cluster_id=model.cluster_id,
    )
    plan = result.plan
    compatible = bool(
        plan
        and (plan.mode, plan.topology, plan.router)
        == (current.mode, current.topology, current.router)
        and plan.recipe_revision > current.recipe_revision
    )
    if not compatible:
        raise NotFoundException(
            message="No newer compatible PD recipe revision is available."
        )
    return draft, result


async def pd_catalog_update_revision(
    session: AsyncSession, model: Model, latest: ModelRevision | None
) -> int | None:
    """Check for a compatible catalog update using a list page's loaded head."""
    if latest is None:
        return None
    try:
        _, result = await _resolve_catalog_update(session, model, latest)
    except (NotFoundException, ConflictException):
        return None
    return result.plan.recipe_revision if resolution_can_commit(result) else None
