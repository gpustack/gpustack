import math
from typing import List, Optional, Tuple

from fastapi import APIRouter, Request

from gpustack.api.exceptions import BadRequestException, NotFoundException
from gpustack.api.tenant import (
    TenantContext,
    assert_cluster_visible,
    cluster_scoped_system,
)
from gpustack.schemas.clusters import Cluster
from gpustack.schemas.common import PaginatedList, Pagination
from gpustack.schemas.models import ModelSource
from gpustack.schemas.recipes import (
    Recipe,
    RecipeEvaluateRequest,
    RecipeEvaluateResponse,
    RecipeIdentifyRequest,
    RecipeIdentifyResponse,
    RecipePublic,
    RecipeRenderRequest,
    RecipeSummaries,
    RecipeVariantRow,
    RecipeRenderResponse,
)
from gpustack.schemas.workers import Worker
from gpustack.server import recipes as recipe_service
from gpustack.server.deps import ListParamsDep, SessionDep, TenantContextDep

router = APIRouter()


def _source(request: ModelSource) -> ModelSource:
    return ModelSource(**request.model_dump(include=set(ModelSource.model_fields)))


def viewing_org(ctx: TenantContext) -> Optional[int]:
    """The Org whose recipes a caller sees beside the platform's: the one it
    acts in, a cluster's service account its cluster's owner; None, the
    platform's alone, for an admin acting in none."""
    if cluster_scoped_system(ctx):
        return ctx.scoped_cluster_owner_id
    return ctx.current_principal_id


async def _recipe_or_404(session, rid: str, org: Optional[int]) -> Recipe:
    recipe = await recipe_service.get_recipe(session, rid, org)
    if recipe is None:
        raise NotFoundException(message="Recipe not found")
    return recipe


async def _cluster_scope(
    session, ctx: TenantContext, cluster_id: Optional[int]
) -> Tuple[List[Worker], Optional[int]]:
    """The workers a request may judge against, and the owner the model would
    be created under (as ``create_model`` resolves it), so backend versions are
    read with the Org's own view."""
    owner_principal_id = ctx.current_principal_id
    if cluster_id is None:
        return [], owner_principal_id
    cluster = await Cluster.one_by_id(session, cluster_id)
    assert_cluster_visible(ctx, cluster, not_found_message="Cluster not found")
    if owner_principal_id is None:
        owner_principal_id = cluster.owner_principal_id
    return await recipe_service.cluster_workers(session, cluster_id), owner_principal_id


@router.get("", response_model=RecipeSummaries)
async def list_recipes(
    session: SessionDep, ctx: TenantContextDep, search: Optional[str] = None
):
    """Every recipe a deployment can use, for browsing and managing them."""
    index = await recipe_service.load_recipe_index(session, viewing_org(ctx))
    needle = (search or "").strip().lower()
    recipes = [
        r
        for r in index.recipes.values()
        if not needle or needle in r.name.lower() or needle in r.title.lower()
    ]
    recipes.sort(key=lambda r: r.title.lower())
    return RecipeSummaries(items=[recipe_service.summarize(r) for r in recipes])


@router.get("/variants", response_model=PaginatedList[RecipeVariantRow])
async def list_recipe_variants(
    session: SessionDep,
    ctx: TenantContextDep,
    params: ListParamsDep,
    search: Optional[str] = None,
    source: Optional[str] = None,
    backend: Optional[str] = None,
    vendor: Optional[str] = None,
    verified: bool = False,
):
    """Every recipe's configurations, flat, a page at a time."""
    index = await recipe_service.load_recipe_index(session, viewing_org(ctx))
    rows = recipe_service.variant_rows(index, search, source, backend, vendor, verified)
    page, per_page = params.page, params.perPage
    start = (page - 1) * per_page
    return PaginatedList[RecipeVariantRow](
        items=rows[start : start + per_page],
        pagination=Pagination(
            page=page,
            perPage=per_page,
            total=len(rows),
            totalPage=math.ceil(len(rows) / per_page),
        ),
    )


@router.post("/identify", response_model=RecipeIdentifyResponse)
async def identify_recipes(
    session: SessionDep, ctx: TenantContextDep, request_in: RecipeIdentifyRequest
):
    workers, org = await _cluster_scope(session, ctx, request_in.cluster_id)
    return await recipe_service.identify(session, _source(request_in), workers, org)


@router.get("/{id}", response_model=RecipePublic)
async def get_recipe(session: SessionDep, ctx: TenantContextDep, id: str):
    return recipe_service.to_public(await _recipe_or_404(session, id, viewing_org(ctx)))


@router.post("/{id}/evaluate", response_model=RecipeEvaluateResponse)
async def evaluate_recipe(
    request: Request,
    session: SessionDep,
    ctx: TenantContextDep,
    id: str,
    request_in: RecipeEvaluateRequest,
):
    # The recipes of the Org the model would be created under.
    workers, owner_principal_id = await _cluster_scope(
        session, ctx, request_in.cluster_id
    )
    recipe = await _recipe_or_404(session, id, owner_principal_id)
    catalog = await recipe_service.load_backend_catalog(session, owner_principal_id)
    return await recipe_service.evaluate_recipe(
        request.app.state.server_config,
        session,
        recipe,
        request_in.model_source(),
        workers,
        catalog,
        cluster_id=request_in.cluster_id,
        backend=request_in.backend,
        names=request_in.variants,
        quick=request_in.quick,
    )


@router.post("/{id}/render", response_model=RecipeRenderResponse)
async def render_recipe(
    session: SessionDep,
    ctx: TenantContextDep,
    id: str,
    request_in: RecipeRenderRequest,
):
    workers, owner_principal_id = await _cluster_scope(
        session, ctx, request_in.cluster_id
    )
    recipe = await _recipe_or_404(session, id, owner_principal_id)
    variant = recipe_service.find_variant(recipe, request_in.variant)
    if variant is None:
        raise NotFoundException(message="Recipe variant not found")
    # A configuration for any model deploys the form's model; it has none.
    if recipe.generic and request_in.source is None:
        raise BadRequestException(
            message="A configuration for any model needs the model it deploys."
        )

    # Without a cluster to read, nothing is resolved or reported missing.
    static = None
    if workers:
        catalog = await recipe_service.load_backend_catalog(session, owner_principal_id)
        static = recipe_service.static_fit(variant, workers, catalog)
    try:
        rendered = recipe_service.render_variant(
            recipe,
            variant,
            request_in.features,
            backend_version=static.version if static else None,
            source=request_in.source,
            model=_source(request_in) if request_in.source else None,
        )
    except ValueError as e:
        raise BadRequestException(message=str(e))
    if static:
        rendered.missing_vendors = static.missing_vendors
        rendered.missing_version = static.missing_version
        rendered.required_workers = static.required_workers
        rendered.available_workers = static.available_workers
        rendered.gpus_per_worker = static.gpus_per_worker
    return rendered
