import math
from typing import List, Optional

from fastapi import APIRouter

from gpustack.api.tenant import assert_cluster_visible, assert_resource_visible
from gpustack.schemas.cache_services import CacheService
from gpustack.schemas.clusters import Cluster
from gpustack.schemas.common import DatabaseId, PaginatedList, Pagination
from gpustack.schemas.models import (
    Model,
    canonical_builtin_backend_name,
    canonicalize_model_backend_names,
    shared_cache_service_ids_by_role,
)
from gpustack.schemas.pd_mode_resolution import (
    PDDeploymentResolution,
    PDDeploymentResolveRequest,
    PDModeResolution,
    PDRecipeList,
)
from gpustack.schemas.pd_modes import PDMode
from gpustack.schemas.principals import platform_principal_id
from gpustack.server.cluster_accelerators import cluster_vendors
from gpustack.server.pd.mode_catalog import get_public_pd_modes, search_pd_recipes
from gpustack.server.pd.mode_resolver import (
    load_pd_deployment_resolution,
    prepare_pd_preview_token,
    resolution_can_commit,
    resolve_pd_mode,
)
from gpustack.server.deps import ListParamsDep, SessionDep, TenantContextDep
from gpustack.server.pd.plan_commit import pd_commit_context
from gpustack.utils.inference_backend import resolve_backend_family_name
from gpustack.validation.pd.common import effective_model_spec
from gpustack.validation.volume_mounts import (
    apply_pd_resolution_volume_mount_validation,
)

router = APIRouter()
recipe_router = APIRouter()
deployment_router = APIRouter()


@recipe_router.get('', response_model=PDRecipeList)
async def list_pd_recipes(
    hardware: Optional[str] = None,
    engine: Optional[str] = None,
    transport: Optional[str] = None,
    topology: Optional[str] = None,
    router: Optional[str] = None,
    connector: Optional[str] = None,
    role: Optional[str] = None,
    feature: Optional[str] = None,
    version: Optional[str] = None,
    status: Optional[str] = None,
    q: Optional[str] = None,
) -> PDRecipeList:
    return search_pd_recipes(
        hardware=hardware,
        engine=engine,
        transport=transport,
        topology=topology,
        router=router,
        connector=connector,
        role=role,
        feature=feature,
        version=version,
        status=status,
        q=q,
    )


@deployment_router.post('/resolve', response_model=PDDeploymentResolution)
async def resolve_pd_deployment(
    session: SessionDep,
    ctx: TenantContextDep,
    request: PDDeploymentResolveRequest,
) -> PDDeploymentResolution:
    stored = None
    if request.model_id is not None:
        stored = await Model.one_by_id(session, request.model_id)
        assert_resource_visible(ctx, stored, not_found_message='Model not found')
    deployment = canonicalize_model_backend_names(
        effective_model_spec(request.deployment, stored)
    )
    cluster_id = deployment.cluster_id
    cluster = None
    if cluster_id is not None:
        cluster = await Cluster.one_by_id(session, cluster_id)
        assert_cluster_visible(
            ctx, cluster, not_found_message=f'cluster {cluster_id} not found'
        )
    cluster_owner = cluster.owner_principal_id if cluster else None
    owner_id = (
        (stored.owner_principal_id if stored else ctx.current_principal_id)
        or cluster_owner
        or platform_principal_id()
    )
    for reference in set(shared_cache_service_ids_by_role(deployment).values()):
        cache = await CacheService.one_by_id(session, reference)
        assert_resource_visible(ctx, cache, not_found_message='Cache service not found')
    resolve_options = {'stored': stored} if stored is not None else {}
    resolution = await load_pd_deployment_resolution(
        session,
        deployment,
        owner_principal_id=owner_id,
        cluster_id=cluster_id,
        **resolve_options,
    )
    apply_pd_resolution_volume_mount_validation(
        resolution,
        deployment,
        cluster=cluster,
        require_cluster=True,
    )
    resolution.can_commit = resolution_can_commit(resolution)
    if resolution.can_commit:
        resolution.commit_context = await pd_commit_context(session, stored)
        resolution.preview_token = prepare_pd_preview_token(
            deployment,
            resolution.plan,
            owner_principal_id=owner_id,
            cluster_id=cluster_id,
            model_id=request.model_id,
            context=resolution.commit_context,
            resolution=resolution,
        )
    if resolution.plan:
        for role in resolution.plan.roles.values():
            role.env = {}
    return resolution


@router.get("", response_model=PaginatedList[PDMode])
async def list_pd_modes(
    params: ListParamsDep,
    search: Optional[str] = None,
):
    """The catalog behind the deployment form's single PD-mode dropdown.
    Read-only and bundled with the release, like the cache-provider
    catalog."""
    modes: List[PDMode] = get_public_pd_modes()
    if search:
        search = search.strip().lower()
        modes = [
            mode
            for mode in modes
            if search in mode.name.lower()
            or (mode.display_name and search in mode.display_name.lower())
        ]

    count = len(modes)

    if params.page < 1 or params.perPage < 1:
        # Return all items.
        pagination = Pagination(
            page=1,
            perPage=count,
            total=count,
            totalPage=1,
        )
        return PaginatedList[PDMode](items=modes, pagination=pagination)

    # Paginate results.
    total_page = math.ceil(count / params.perPage)

    start_index = (params.page - 1) * params.perPage
    end_index = start_index + params.perPage

    paginated_items = modes[start_index:end_index]

    pagination = Pagination(
        page=params.page,
        perPage=params.perPage,
        total=count,
        totalPage=total_page,
    )

    return PaginatedList[PDMode](items=paginated_items, pagination=pagination)


@router.get("/resolve", response_model=PDModeResolution)
async def resolve(
    session: SessionDep,
    ctx: TenantContextDep,
    cluster_id: Optional[DatabaseId] = None,
    backend: Optional[str] = None,
    vendor: Optional[str] = None,
):
    """Which recipe this deployment gets, and why every other one is out.

    Declared before ``/{name}`` on purpose: FastAPI matches in order, so the
    path parameter would otherwise swallow ``/resolve``.

    The judgement lives here rather than in the client because the deciding
    fact -- which accelerators the cluster's ready workers report -- is not in
    the deploy form. What the client has is the cluster's ``provider``
    (Docker / Kubernetes), which is the infrastructure provider, not the
    accelerator vendor.
    """
    cluster = None
    if cluster_id is not None:
        # The catalog itself carries no tenant data, but the accelerators a
        # cluster reports do: answering for an id the caller cannot see would
        # let any Org member probe another Org's hardware. Checked before the
        # query rather than filtered inside it, so an invisible cluster reads
        # as absent rather than as one with no accelerators — the latter would
        # come back as a resolution failure and leak its existence anyway.
        cluster = await Cluster.one_by_id(session, cluster_id)
        assert_cluster_visible(
            ctx, cluster, not_found_message=f"cluster {cluster_id} not found"
        )
    if backend:
        owner_id = (
            ctx.current_principal_id
            or (cluster.owner_principal_id if cluster else None)
            or platform_principal_id()
        )
        backend = await resolve_backend_family_name(
            session, canonical_builtin_backend_name(backend), owner_id, cached=False
        )
    vendors = await cluster_vendors(session, cluster_id)
    return resolve_pd_mode(backend, vendors, vendor=vendor)
