import math
from datetime import datetime, timezone
from typing import List, Optional, Tuple

from fastapi import APIRouter, Depends, Request, Response

from gpustack.api.exceptions import (
    BadRequestException,
    ConflictException,
    NotFoundException,
)
from gpustack.api.tenant import TenantContext, cluster_scoped_system
from gpustack.routes.models import assert_cluster_belongs_to_org
from gpustack.schemas.clusters import Cluster
from gpustack.schemas.common import DatabaseId, PaginatedList, Pagination
from gpustack.schemas.custom_recipes import RecipeExportRequest
from gpustack.schemas.models import ModelSource
from gpustack.schemas.recipes import (
    Recipe,
    RecipeEvaluateRequest,
    RecipeEvaluateResponse,
    RecipeHardwareOptions,
    RecipeIdentifyRequest,
    RecipeIdentifyResponse,
    RecipePublic,
    RecipeRenderRequest,
    RecipeSummaries,
    RecipeVariantListParams,
    RecipeVariantRow,
    RecipeRenderResponse,
)
from gpustack.schemas.workers import Worker
from gpustack.server import recipes as recipe_service
from gpustack.server.custom_recipes import (
    custom_recipe_names,
    custom_recipes_of,
    export_recipe_document,
)
from gpustack.server.deps import SessionDep, TenantContextDep
from gpustack.utils.export_limits import attachment_headers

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


async def _target_org(
    session, ctx: TenantContext, cluster_id: Optional[int]
) -> Optional[int]:
    """Resolve recipe overlays and backend versions under the deployment owner."""
    owner = viewing_org(ctx)
    if cluster_id is None:
        return owner
    cluster = await Cluster.one_by_id(session, cluster_id)
    if cluster is None:
        raise NotFoundException(message="Cluster not found")
    if owner is None:
        owner = cluster.owner_principal_id
    await assert_cluster_belongs_to_org(
        ctx, session, cluster_id, owner, cluster=cluster
    )
    return owner


async def _cluster_scope(
    session, ctx: TenantContext, cluster_id: Optional[int]
) -> Tuple[List[Worker], Optional[int]]:
    owner = await _target_org(session, ctx, cluster_id)
    workers = (
        await recipe_service.cluster_workers(session, cluster_id)
        if cluster_id is not None
        else []
    )
    return workers, owner


@router.get("", response_model=RecipeSummaries)
async def list_recipes(
    session: SessionDep,
    ctx: TenantContextDep,
    search: Optional[str] = None,
    cluster_id: Optional[DatabaseId] = None,
):
    """Every recipe a deployment can use, for browsing and managing them."""
    org = await _target_org(session, ctx, cluster_id)
    index = await recipe_service.load_recipe_index(session, org)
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
    params: RecipeVariantListParams = Depends(),
    search: Optional[str] = None,
    source: Optional[str] = None,
    backend: Optional[str] = None,
    vendor: Optional[str] = None,
    hardware: Optional[str] = None,
    verified: bool = False,
    origin: Optional[str] = None,
):
    """List configurations by source group or exact display origin.

    ``source`` selects gpustack, vllm, sglang, hygon, community or custom. The
    broader platform and generic filters are also supported. ``origin`` narrows
    the result to one origin, such as vllm-omni or custom-catalog.
    """
    index = await recipe_service.load_recipe_index(session, viewing_org(ctx))
    rows = recipe_service.variant_rows(
        index,
        search,
        source,
        backend,
        vendor,
        verified,
        origin=origin,
        hardware=hardware,
    )
    rows = recipe_service.sort_variant_rows(rows, params.order_by)
    page, per_page = params.page, params.perPage
    if page < 1 or per_page < 1:
        # Return all items.
        return PaginatedList[RecipeVariantRow](
            items=rows,
            pagination=Pagination(
                page=1, perPage=len(rows), total=len(rows), totalPage=1
            ),
        )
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


@router.get("/hardware", response_model=RecipeHardwareOptions)
async def list_recipe_hardware(
    session: SessionDep,
    ctx: TenantContextDep,
    vendor: Optional[str] = None,
):
    """List distinct GPU models declared by recipes visible to the caller."""
    index = await recipe_service.load_recipe_index(session, viewing_org(ctx))
    return RecipeHardwareOptions(
        items=recipe_service.hardware_options(index, vendor=vendor)
    )


@router.post("/export")
async def export_recipes(
    session: SessionDep, ctx: TenantContextDep, export_in: RecipeExportRequest
):
    """Download configurations as a recipe document, to import here or
    elsewhere as custom recipes: of the recipes the caller sees, and by
    default the ones made in the UI that are theirs.

    POST rather than GET: ``/export`` would otherwise read as a recipe's id.
    """
    org = viewing_org(ctx)
    index = await recipe_service.load_recipe_index(session, org)
    custom_names = custom_recipe_names(await custom_recipes_of(session, org))
    exported_at = datetime.now(timezone.utc)
    try:
        content, count = export_recipe_document(
            index, export_in.variants, custom_names, exported_at
        )
    except ValueError as e:
        raise NotFoundException(message=str(e))
    if count == 0:
        raise BadRequestException(message="There are no configurations to export.")
    return Response(
        content=content,
        media_type="application/x-yaml",
        headers=attachment_headers(
            f"gpustack-recipes-{exported_at:%Y%m%d-%H%M%S}.yaml"
        ),
    )


@router.post("/identify", response_model=RecipeIdentifyResponse)
async def identify_recipes(
    session: SessionDep, ctx: TenantContextDep, request_in: RecipeIdentifyRequest
):
    workers, org = await _cluster_scope(session, ctx, request_in.cluster_id)
    return await recipe_service.identify(
        session,
        _source(request_in),
        workers,
        org,
        allow_server_local_path=ctx.is_platform_admin,
    )


@router.get("/{id}", response_model=RecipePublic)
async def get_recipe(
    session: SessionDep,
    ctx: TenantContextDep,
    id: str,
    cluster_id: Optional[DatabaseId] = None,
):
    org = await _target_org(session, ctx, cluster_id)
    return recipe_service.to_public(await _recipe_or_404(session, id, org))


@router.post("/{id}/evaluate", response_model=RecipeEvaluateResponse)
async def evaluate_recipe(
    request: Request,
    session: SessionDep,
    ctx: TenantContextDep,
    id: str,
    request_in: RecipeEvaluateRequest,
):
    # The recipes of the Org the model would be created under.
    cached_summary = None
    if (
        request_in.quick or not request_in.backend
    ) and request_in.cluster_id is not None:
        owner_principal_id = await _target_org(session, ctx, request_in.cluster_id)
        cached_summary = await recipe_service.load_cluster_hardware_summary(
            session, request_in.cluster_id
        )
        workers = (
            []
            if cached_summary is not None
            else await recipe_service.cluster_workers(session, request_in.cluster_id)
        )
    else:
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
        summary=cached_summary,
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
    if (
        request_in.revision is not None
        and request_in.revision != recipe_service.recipe_revision(recipe)
    ):
        raise ConflictException(message="Recipe changed. Refresh and try again.")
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
            model=request_in.model_source(),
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
