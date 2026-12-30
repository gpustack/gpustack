import asyncio
import logging
import math
import random
import secrets
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple, Union
from urllib.parse import unquote, urlencode

import aiohttp
from fastapi import APIRouter, Depends, Request, Response, Query
from fastapi.responses import RedirectResponse, StreamingResponse
from enum import Enum
from sqlalchemy.orm import defer, selectinload
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.streaming import tenant_streaming
from gpustack.api.exceptions import (
    AlreadyExistsException,
    BadRequestException,
    ForbiddenException,
    InternalServerErrorException,
    NotFoundException,
    InvalidException,
    ConflictException,
    ServiceUnavailableException,
)
from gpustack.api.responses import StreamingResponseWithStatusCode
from gpustack.schemas import Principal
from gpustack.schemas.common import PaginatedList, Pagination
from gpustack.schemas.config import (
    ModelInstanceProxyModeEnum,
    PredefinedConfigNoDefaults,
    parse_base_model_to_env_vars,
)
from gpustack.api.tenant import (
    TenantContext,
    bypass_tenant_filter,
    cluster_scoped_system,
    cluster_visibility_conditions,
    assert_cluster_visible,
    assert_cluster_writable,
    assert_resource_visible,
    validate_owner_principal,
)
from gpustack.schemas.workers import Worker, WorkerStateEnum
from gpustack.server.bus import Event, EventType, event_field, is_id_only
from gpustack.server.cluster_load import (
    load_cluster_summary_counts,
    populate_cluster_summary_counts,
    populate_clusters_summary_and_load,
)
from gpustack.server.db import async_session
from gpustack.server.deps import SessionDep, TenantContextDep
from gpustack.server.worker_request import get_worker_http_clients, stream_to_worker
from gpustack.schemas.clusters import (
    ClusterListParams,
    ClusterUpdate,
    ClusterCreate,
    ClusterCreateBase,
    CloudCredential,
    ClusterPublic,
    ClustersPublic,
    Cluster,
    ClusterStateEnum,
    ClusterProvider,
    SensitiveRegistrationConfig,
    ClusterRegistrationTokenPublic,
    WorkerPoolCreate,
    WorkerPoolPublic,
    WorkerPool,
    CloudOptions,
    K8sOptions,
    DATA_DIR_MOUNT_NAME,
    DATA_DIR_MOUNT_PATH,
    claims_data_dir,
    mount_host_path,
    normalize_data_dir_mount,
    is_gpu_service_cluster,
    is_gpu_service_k8s_options,
)
from gpustack.schemas.cluster_access import ClusterAccess
from gpustack.schemas.gpu_instances import GPUInstance
from gpustack.schemas.models import Model, ModelInstance
from gpustack.schemas.principals import (
    OrgRole,
    PrincipalType,
    get_authenticated_principal_id,
    platform_principal_id,
)
from gpustack.schemas.users import system_name_prefix
from gpustack.schemas.api_keys import ApiKey
from gpustack.security import (
    generate_access_key,
    generate_secret_key,
    get_secret_hash,
    new_secret_key_digest,
    API_KEY_PREFIX,
)
from gpustack.gpu_instances.cluster_apis_util import (
    principal_namespace_identifier,
    get_namespace_name,
)
from gpustack.k8s.bootstrap import render_bootstrap
from gpustack.k8s.chart import chart_available
from gpustack.k8s.manifest_template import TemplateConfig
from gpustack.config.config import (
    worker_trace_endpoint,
    get_global_config,
    get_cluster_image_name,
    has_custom_container_namespace,
)
from gpustack.utils.certificates import read_server_ca_bundle, server_ca_checksum
from gpustack.utils.grafana import resolve_grafana_base_url
from gpustack.utils.http_headers import (
    CREDENTIAL_REQUEST_HEADERS,
    HOP_BY_HOP_HEADERS,
    filter_proxy_request_headers,
)
from gpustack.cloud_providers.common import validate_cluster_credential
from gpustack_runtime.detector import ManufacturerEnum

logger = logging.getLogger(__name__)

_CLUSTER_SUMMARY_SORT_FIELDS = frozenset({"workers", "ready_workers", "gpus", "models"})

router = APIRouter()

# Pydantic SecretStr uses this fixed mask in public JSON responses.
MASKED_CLUSTER_SECRET = "**********"


async def _redact_cluster_event(event: Event) -> None:
    # Configurations are already projected in data. Their raw history and
    # non-public fields can contain credentials, including retired secrets.
    event.changed_fields = {
        key: value
        for key, value in (event.changed_fields or {}).items()
        if key in ClusterPublic.model_fields
        and key not in {"worker_config", "k8s_options"}
    }
    data = event.data
    if (
        event.type != EventType.DELETED
        and isinstance(data, ClusterPublic)
        and data.id is not None
        and data.workers == 0
        and data.ready_workers == 0
        and data.gpus == 0
        and data.models == 0
    ):
        from gpustack.server import db as server_db

        if server_db.engine is not None:
            try:
                async with async_session() as session:
                    workers_cnt, ready_cnt, gpus_cnt, models_cnt = (
                        await load_cluster_summary_counts(session, data.id)
                    )
                data.workers = workers_cnt
                data.ready_workers = ready_cnt
                data.gpus = gpus_cnt
                data.models = models_cnt
            except Exception:
                logger.debug(
                    "Failed to populate cluster %s watch summary counts",
                    data.id,
                    exc_info=True,
                )


def _can_view_cluster_deployment_options(
    cluster: Union[Cluster, ClusterPublic], ctx: TenantContext
) -> bool:
    """Whether the caller may read free-form deployment fields
    (``k8s_options.helm_values`` and ``k8s_options.operator``).

    Matches cluster management permission (owning Org owner or platform admin),
    excluding SYSTEM accounts, which do not need deployment options on
    ``ClusterPublic`` responses.
    """
    if ctx.user is not None and ctx.user.kind == PrincipalType.SYSTEM:
        return False
    return _is_cluster_manageable(cluster, ctx)


def redact_cluster_public_for_caller(
    cluster_public: ClusterPublic, ctx: TenantContext
) -> ClusterPublic:
    """Strip owner-only Kubernetes deployment options for non-managers."""
    if _can_view_cluster_deployment_options(cluster_public, ctx):
        return cluster_public
    if cluster_public.k8s_options is None:
        return cluster_public
    if (
        cluster_public.k8s_options.helm_values is None
        and cluster_public.k8s_options.operator is None
    ):
        return cluster_public
    k8s_options = cluster_public.k8s_options.model_copy(
        update={"helm_values": None, "operator": None}
    )
    return cluster_public.model_copy(update={"k8s_options": k8s_options})


def project_cluster_public(
    cluster: Union[Cluster, ClusterPublic], ctx: TenantContext
) -> ClusterPublic:
    """Project a Cluster to ClusterPublic with role-appropriate redaction."""
    public = (
        cluster
        if isinstance(cluster, ClusterPublic)
        else ClusterPublic.model_validate(cluster)
    )
    return redact_cluster_public_for_caller(public, ctx)


def _make_cluster_event_transform(
    ctx: TenantContext,
) -> Callable[[Event], Awaitable[None]]:
    # Intentionally not marked ``_cacheable``: projection branches on caller
    # permissions, so serialized watch frames must not be shared across
    # subscribers via ``Event._watch_frame_cache``.
    async def _transform(event: Event) -> None:
        await _redact_cluster_event(event)
        if is_id_only(event.data):
            return
        # Clear event.data before validating or projecting so any exception
        # leaves an ID-only payload (dropped for CREATED/UPDATED, tombstone
        # for DELETED) rather than leaking an unredacted raw payload. Catch
        # and log only the exception type so ValidationError input_value never
        # echoes secrets into server logs.
        raw = event.data
        event.data = {"id": event.id}
        try:
            if isinstance(raw, ClusterPublic):
                event.data = redact_cluster_public_for_caller(raw, ctx)
            elif isinstance(raw, (Cluster, dict)):
                event.data = redact_cluster_public_for_caller(
                    ClusterPublic.model_validate(raw), ctx
                )
        except Exception as e:
            logger.warning(
                "Failed to project streamed cluster event %s: %s",
                event.id,
                type(e).__name__,
            )

    return _transform


def get_server_url(request: Request, cluster_override: Optional[str]) -> str:
    """Resolve the worker-facing server URL.

    Priority:
    1. cluster override
    2. server_external_url
    3. request host (scheme + netloc). ForwardedHostPortMiddleware only gates
       X-Forwarded-Host rewriting by trusted_hosts; a directly supplied Host
       header still flows into request.url, so this is not full host-injection
       protection unless the server is reachable only via a trusted proxy.
    """
    if cluster_override:
        return cluster_override.rstrip("/")
    cfg = get_global_config()
    url = cfg.server_external_url if cfg else None
    if not url:
        url = f"{request.url.scheme}://{request.url.netloc}"
    return url.rstrip("/")


def _is_cluster_visible(
    cluster: Union[Cluster, ClusterPublic, Dict[str, Any]], ctx: TenantContext
) -> bool:
    """Python-side mirror of cluster_visibility_conditions for in-memory lists."""
    if cluster_scoped_system(ctx):
        return event_field(cluster, "id") == ctx.scoped_cluster_id
    if bypass_tenant_filter(ctx):
        return True
    if (
        ctx.current_principal_id is not None
        and event_field(cluster, "owner_principal_id") == ctx.current_principal_id
    ):
        return True
    if event_field(cluster, "id") in ctx.accessible_cluster_ids:
        return True
    return False


def _is_cluster_manageable(
    cluster: Union[Cluster, ClusterPublic], ctx: TenantContext
) -> bool:
    """Match cluster write permissions, including ownership and Org role."""
    if cluster_scoped_system(ctx):
        return event_field(cluster, "id") == ctx.scoped_cluster_id
    if bypass_tenant_filter(ctx):
        return True
    return (
        ctx.current_principal_id is not None
        and event_field(cluster, "owner_principal_id") == ctx.current_principal_id
        and (
            ctx.is_platform_admin
            or (not ctx.current_is_personal_scope and ctx.org_role == OrgRole.OWNER)
        )
    )


def _cluster_manageable_conditions(ctx: TenantContext) -> List[Any]:
    """SQL twin of :func:`_is_cluster_manageable`."""
    if cluster_scoped_system(ctx):
        return [Cluster.id == ctx.scoped_cluster_id]
    if bypass_tenant_filter(ctx):
        return []
    if ctx.current_principal_id is None or (
        not ctx.is_platform_admin
        and (ctx.current_is_personal_scope or ctx.org_role != OrgRole.OWNER)
    ):
        return [Cluster.id == -1]
    return [Cluster.owner_principal_id == ctx.current_principal_id]


def _k8s_options_has_gpu_instance_options(k8s_options: Any) -> bool:
    """Whether a ``k8s_options`` value opts in to GPU-instance handling.

    Delegates to the schema-level home of the purpose signal
    (``schemas/clusters.py``), which the gateway subscription reads too.
    """
    return is_gpu_service_k8s_options(k8s_options)


def _cluster_has_gpu_instance_options(cluster: Cluster) -> bool:
    """Whether the cluster opts in to GPU-instance handling."""
    return is_gpu_service_cluster(cluster)


@router.get("", response_model=ClustersPublic, response_model_exclude_none=True)
async def get_clusters(
    ctx: TenantContextDep,
    params: ClusterListParams = Depends(),
    name: str = None,
    search: str = None,
    mine: bool = False,
    gpu_instance_enabled: Optional[bool] = Query(
        None,
        description=(
            "Filter by GPU-instance enablement (presence of "
            "``k8s_options.gpu_instance_options``). ``true`` keeps only "
            "GPU-service clusters (GPU-instance picker); ``false`` keeps "
            "only model-deployment clusters (deploy picker). Unset returns "
            "every visible cluster."
        ),
    ),
):
    """List clusters.

    Default visibility is "everything the caller can use" — own-Org
    clusters plus clusters granted via ``cluster_access``.

    ``mine=true`` restricts to clusters the caller can manage: ownership
    must match the current principal and the caller must be an Org owner
    or platform admin. Cluster-scoped system accounts see their own cluster;
    platform admin in "All" mode sees everything.

    ``gpu_instance_enabled`` partitions visible clusters by purpose so
    the deploy picker and the GPU-instance picker each see only the
    clusters they can actually target.
    """
    fuzzy_fields = {}
    if search:
        fuzzy_fields = {"name": search}

    fields = {'deleted_at': None}
    if name:
        fields = {"name": name}

    extra_conditions = (
        _cluster_manageable_conditions(ctx)
        if mine
        else cluster_visibility_conditions(ctx, Cluster)
    )

    def _matches_gpu_filter(c: Cluster) -> bool:
        if gpu_instance_enabled is None:
            return True
        return _cluster_has_gpu_instance_options(c) == gpu_instance_enabled

    if params.watch:
        visibility_check = (
            (lambda c: _is_cluster_manageable(c, ctx))
            if mine
            else (lambda c: _is_cluster_visible(c, ctx))
        )
        return StreamingResponse(
            tenant_streaming(
                Cluster,
                ctx,
                fields=fields,
                fuzzy_fields=fuzzy_fields,
                visibility_filter=visibility_check,
                filter_func=_matches_gpu_filter,
                event_transform=_make_cluster_event_transform(ctx),
            ),
            media_type="text/event-stream",
        )

    async with async_session() as session:
        # Push visibility filtering into the query — own-Org cluster OR
        # cluster_access grant — instead of fetching the whole table and
        # filtering in Python.
        items = await Cluster.all_by_fields(
            session=session,
            fields=fields,
            fuzzy_fields=fuzzy_fields,
            extra_conditions=extra_conditions,
        )

        if gpu_instance_enabled is not None:
            items = [c for c in items if _matches_gpu_filter(c)]

        if not items:
            return PaginatedList[ClusterPublic](
                items=[],
                pagination=Pagination(
                    page=params.page,
                    perPage=params.perPage,
                    total=0,
                    totalPage=0,
                ),
            )

        if params.page < 1 or params.perPage < 1:
            await populate_clusters_summary_and_load(session, items)
            # Return all items.
            pagination = Pagination(
                page=1,
                perPage=len(items),
                total=len(items),
                totalPage=1,
            )
            return PaginatedList[ClusterPublic](
                items=[project_cluster_public(item, ctx) for item in items],
                pagination=pagination,
            )

        # sort in memory
        order_by = params.order_by
        needs_summary_for_sort = any(
            field in _CLUSTER_SUMMARY_SORT_FIELDS or field.startswith("load.")
            for field, _ in (order_by or [])
        )
        if needs_summary_for_sort:
            await populate_clusters_summary_and_load(session, items)

        if order_by:
            items = _sort_clusters(items, order_by)

        # Paginate results.
        start = (params.page - 1) * params.perPage
        end = start + params.perPage
        paginated_items = items[start:end]

        if not needs_summary_for_sort:
            await populate_clusters_summary_and_load(session, paginated_items)

        count = len(items)
        total_page = math.ceil(count / params.perPage)
        pagination = Pagination(
            page=params.page,
            perPage=params.perPage,
            total=count,
            totalPage=total_page,
        )

        return PaginatedList[ClusterPublic](
            items=[project_cluster_public(item, ctx) for item in paginated_items],
            pagination=pagination,
        )


def _sort_clusters(items: list, order_by: list) -> list:
    sorted_items = list(items)
    for field, direction in reversed(order_by):
        reverse = direction == "desc"
        non_null = []
        nulls = []
        for item in sorted_items:
            if _resolve_sort_value(item, field) is not None:
                non_null.append(item)
            else:
                nulls.append(item)
        non_null.sort(
            key=_make_sort_key(field),
            reverse=reverse,
        )
        sorted_items = non_null + nulls
    return sorted_items


def _resolve_sort_value(obj: Any, field: str) -> Any:
    current = obj
    for part in field.split("."):
        if current is None:
            return None
        current = getattr(current, part, None)
    return current


def _make_sort_key(field: str) -> Callable[[Any], tuple]:
    """
    Returns a key function for sorting objects by a given field.
    Handles:
      - None values (placed at the end regardless of sort direction),
      - Enum instances (uses .value for comparison),
      - Dotted nested paths (e.g. ``load.gpu_utilization``),
      - Other types (str, int, float, datetime, etc.) as long as they are comparable.
    """

    def key_func(obj: Any) -> tuple:
        val = _resolve_sort_value(obj, field)
        if val is None:
            # (1, None) ensures None is sorted after non-None values
            return (1, None)
        if isinstance(val, Enum):
            # Use the underlying value of the Enum for comparison
            sort_val = val.value
        else:
            sort_val = val
        # (0, sort_val) so non-None values come first
        return (0, sort_val)

    return key_func


@router.get("/{id}", response_model=ClusterPublic, response_model_exclude_none=True)
async def get_cluster(session: SessionDep, ctx: TenantContextDep, id: int):
    cluster = await Cluster.one_by_id(session, id)
    assert_cluster_visible(ctx, cluster, not_found_message=f"cluster {id} not found")
    await populate_clusters_summary_and_load(session, [cluster])
    return project_cluster_public(cluster, ctx)


DOCKER_HUB_REGISTRY_HOSTS = {
    "docker.io",
    "index.docker.io",
    "registry-1.docker.io",
    "registry.hub.docker.com",
}


def image_ref_registry(image_ref: str) -> Optional[str]:
    """
    The registry host of an image reference, or None when it is implicit.

    An implicit registry means Docker Hub: ``gpustack/gpustack:v1`` carries no
    host, while ``my-registry.cn/gpustack:v1`` does. A first segment holding a
    dot, a port, or the literal ``localhost`` is a host.
    """
    if "/" not in image_ref:
        # A bare name like "gpustack:v1" has no host at all. Splitting anyway
        # would hand back "gpustack:v1", whose tag colon reads as a port and
        # would pass for a registry.
        return None
    first = image_ref.split("/")[0]
    if "." in first or ":" in first or first == "localhost":
        return first
    return None


def is_docker_hub_registry(registry: str) -> bool:
    return registry.split("/")[0].lower() in DOCKER_HUB_REGISTRY_HOSTS


def apply_shuihua_defaults(
    input: Union[ClusterCreate, ClusterUpdate], existing: Optional[Cluster] = None
):
    """
    Default the Shuihua settings the caller left empty.

    ``proxy_mode`` defaults to tunnel because a Shuihua instance normally sits
    behind NAT with server-assigned port mappings, and nothing in the create
    API lets us request a mapping for the worker's own port — so the gateway
    cannot reach it directly. It is a default rather than a requirement: an
    operator running the server inside a network with direct routing to the
    instances can legitimately choose WORKER or DIRECT, and only they know
    that. Whatever the caller sets explicitly is left alone.

    On update a missing ``worker_config`` is left alone: ``Cluster.update``
    applies ``model_fields_set``, and assigning here would add
    ``worker_config`` to that set, overwriting the cluster's stored config with
    this bare default. When the caller does send one, the value already stored
    wins over the tunnel default -- sending worker_config replaces it wholesale,
    so defaulting blindly would silently flip a cluster the operator had put on
    WORKER or DIRECT.
    """
    stored = existing.worker_config if existing is not None else None
    fallback = (
        stored.proxy_mode
        if stored is not None and stored.proxy_mode is not None
        else ModelInstanceProxyModeEnum.TUNNEL
    )
    if input.worker_config is None:
        if not isinstance(input, ClusterCreate):
            return
        input.worker_config = PredefinedConfigNoDefaults(proxy_mode=fallback)
        return
    if input.worker_config.proxy_mode is None:
        input.worker_config.proxy_mode = fallback


def apply_fluence_defaults(
    input: Union[ClusterCreate, ClusterUpdate], existing: Optional[Cluster] = None
):
    """
    Default the Fluence settings the caller left empty.

    The only one is ``proxy_mode``, defaulted to tunnel like
    :func:`apply_shuihua_defaults` does: a Fluence VM's host and ports are only
    known once it runs, so the server cannot assume the gateway reaches the
    worker directly. Tunnel works whether or not it can, and an explicit choice
    is left alone.
    """
    apply_shuihua_defaults(input, existing)


def _post_update_worker_config(
    input: Union[ClusterCreate, ClusterUpdate],
    existing: Optional[Cluster] = None,
) -> Optional[PredefinedConfigNoDefaults]:
    """
    The worker_config once the update lands.

    Sending one replaces it wholesale, while a partial PUT keeps what is
    stored.
    """
    if isinstance(input, ClusterCreate) or "worker_config" in input.model_fields_set:
        return input.worker_config
    return existing.worker_config if existing is not None else None


def _post_update_cluster_registry(
    input: Union[ClusterCreate, ClusterUpdate],
    existing: Optional[Cluster] = None,
) -> Optional[str]:
    """
    The cluster's registry once the update lands.

    Mirrors the column get_cluster_image_name reads, plus the value already on
    the cluster: a partial PUT need not resend it, and Cluster.update keeps
    what it doesn't touch, so ignoring the stored one would reject an update to
    a cluster that is in fact configured. The legacy worker_config location is
    accepted for inputs that have not been hoisted onto the column yet.
    """
    worker_config = input.worker_config
    for candidate in (
        input.system_default_container_registry,
        worker_config.system_default_container_registry if worker_config else None,
        existing.system_default_container_registry if existing is not None else None,
    ):
        if candidate:
            return candidate
    return None


def _shuihua_pull_decision(
    input: Union[ClusterCreate, ClusterUpdate],
    existing: Optional[Cluster] = None,
) -> Tuple[Optional[str], str, str]:
    """
    The (registry, source label, missing-registry message) the Shuihua check
    validates, mirroring get_cluster_image_name.

    A full image override decides the image outright — the cluster's own, or
    the server-level one for a cluster pinning neither a registry, repository
    nor custom namespace, which a Helm install always sets. Otherwise the
    resolved registry does, so that is what gets validated instead.
    """
    cfg = get_global_config()
    effective_config = _post_update_worker_config(input, existing)
    override = effective_config.image_name_override if effective_config else None
    cluster_repo = effective_config.image_repo if effective_config else None
    cluster_namespace = (
        effective_config.container_namespace if effective_config else None
    )
    cluster_registry = _post_update_cluster_registry(input, existing)
    server_override = (
        cfg.image_name_override
        if cluster_registry is None
        and cluster_repo is None
        and not has_custom_container_namespace(cluster_namespace)
        else None
    )

    image = override or server_override
    if image:
        source = (
            f"the server-level image_name_override '{image}'"
            if server_override and not override
            else f"worker_config.image_name_override '{image}'"
        )
        return (
            image_ref_registry(image),
            source,
            f"{source} carries no registry host, so it resolves to Docker Hub, "
            f"which {ClusterProvider.Shuihua.value} instances cannot reach.",
        )

    registry = cluster_registry or cfg.system_default_container_registry
    source = "system_default_container_registry"
    return (
        registry,
        source,
        f"{source} is required for provider {ClusterProvider.Shuihua.value}: "
        "its instances cannot reach Docker Hub, so the registry to pull the "
        "worker image from has to be set on the cluster or as the server's "
        "default.",
    )


def check_shuihua_requirements(
    input: Union[ClusterCreate, ClusterUpdate], existing: Optional[Cluster] = None
) -> None:
    """
    Require a registry the Shuihua instances can actually pull from.

    ``determine_default_registry`` probes Docker Hub *from the server*, so a
    reachable server yields no registry prefix and the instance is told to pull
    ``gpustack/gpustack`` straight from Docker Hub. The cluster may inherit the
    registry from the server-level setting instead of carrying its own.

    On update only the parts the caller actually sends are checked: Cluster
    updates apply ``model_fields_set`` alone, so demanding these fields on
    every PUT would block unrelated edits such as a rename.
    """
    is_create = isinstance(input, ClusterCreate)
    sends_worker_config = "worker_config" in input.model_fields_set
    sends_registry = "system_default_container_registry" in input.model_fields_set

    if not (is_create or sends_worker_config or sends_registry):
        return

    registry, source, missing_message = _shuihua_pull_decision(input, existing)

    if not registry:
        raise InvalidException(message=missing_message)
    if is_docker_hub_registry(registry):
        raise InvalidException(
            message=(
                f"{source} points at Docker Hub ('{registry}'), which "
                f"{ClusterProvider.Shuihua.value} instances cannot reach. Use a "
                "mirror or a private registry."
            )
        )


async def check_cluster_credential(
    session: AsyncSession, ctx: TenantContext, cluster: ClusterCreateBase
) -> None:
    """Authorize the credential before persisting or updating a cluster."""
    if cluster.credential_id is None and cluster.provider in (
        ClusterProvider.Docker,
        ClusterProvider.Kubernetes,
    ):
        return
    credential = await CloudCredential.one_by_id(session, cluster.credential_id)
    message = f"cloud credential {cluster.credential_id} not found"
    if credential is None or credential.deleted_at is not None:
        raise NotFoundException(message=message)
    assert_resource_visible(ctx, credential, not_found_message=message)
    try:
        validate_cluster_credential(cluster, credential)
    except ValueError as e:
        raise InvalidException(message=str(e)) from e


def create_update_check(
    provider: ClusterProvider,
    input: Union[ClusterCreate, ClusterUpdate],
    existing: Optional[Cluster] = None,
):
    cfg = get_global_config()
    is_cloud_provider = provider not in [
        ClusterProvider.Kubernetes,
        ClusterProvider.Docker,
    ]
    if (
        is_cloud_provider
        and isinstance(input, ClusterCreate)
        and input.credential_id is None
    ):
        raise InvalidException(
            message=f"credential_id is required for provider {provider}"
        )
    server_url = input.server_url or cfg.server_external_url
    if is_cloud_provider and server_url is None:
        raise InvalidException(
            message=f"server_url is required for provider {provider}"
        )
    if provider == ClusterProvider.Shuihua:
        apply_shuihua_defaults(input, existing)
        check_shuihua_requirements(input, existing)
    if provider == ClusterProvider.Fluence:
        apply_fluence_defaults(input, existing)
    # The Kubernetes data-dir volume mount is checked by
    # ``enforce_data_dir_mounts``, after it has normalized the value — see the
    # note there on why it can't be validated off the request body.


def hoist_system_default_container_registry(
    input: Union[ClusterCreate, ClusterUpdate],
):
    """
    Make ``cluster.system_default_container_registry`` the single source of
    truth at persistence time.

    If the caller put the value inside ``worker_config`` (the legacy shape),
    promote it onto the top-level column and null it out in ``worker_config``
    so downstream image-resolution helpers can read the cluster column
    exclusively without ever reaching back into ``worker_config``. We don't
    overwrite the column if the caller already set it.
    """
    if input.worker_config is None:
        return
    nested = input.worker_config.system_default_container_registry
    if nested is None:
        return
    if not input.system_default_container_registry:
        input.system_default_container_registry = nested
    input.worker_config.system_default_container_registry = None


async def check_cluster_purpose_switch(
    session: AsyncSession, cluster: Cluster, input: ClusterUpdate
) -> None:
    """Block flipping a cluster's purpose while it still holds
    incompatible resources.

    ``k8s_options.gpu_instance_options`` being set means the cluster is
    used for GPU service; unset means it's used for model service. A
    cluster with models can't be flipped to GPU service; a cluster with
    GPU instances can't be flipped to model service.
    """
    if "k8s_options" not in input.model_fields_set:
        return
    existing_enabled = _cluster_has_gpu_instance_options(cluster)
    new_enabled = _k8s_options_has_gpu_instance_options(input.k8s_options)
    if existing_enabled == new_enabled:
        return
    if new_enabled:
        model_count = await Model.count_by_fields(
            session, {"cluster_id": cluster.id, "deleted_at": None}
        )
        if model_count > 0:
            noun = "model" if model_count == 1 else "models"
            verb = "exists" if model_count == 1 else "exist"
            raise ConflictException(
                message=(
                    f"Cannot switch cluster '{cluster.name}' to GPU service: "
                    f"{model_count} {noun} still {verb}. "
                    f"Delete all models first."
                )
            )
    else:
        instance_count = await GPUInstance.count_by_fields(
            session, {"cluster_id": cluster.id, "deleted_at": None}
        )
        if instance_count > 0:
            noun = "GPU instance" if instance_count == 1 else "GPU instances"
            verb = "exists" if instance_count == 1 else "exist"
            raise ConflictException(
                message=(
                    f"Cannot switch cluster '{cluster.name}' to model service: "
                    f"{instance_count} {noun} still {verb}. "
                    f"Delete all GPU instances first."
                )
            )


def enforce_data_dir_mounts(input: Union[ClusterCreate, ClusterUpdate]):
    """
    Require the reserved gpustack data-dir volume mount at index 0 of the value
    about to be persisted, and own every field of it except the host path.

    Index 0 is the whole locating rule, the same one the UI enforces on its
    side. The entry there is *verified*, not adopted: an unrelated mount in the
    reserved slot is refused rather than quietly rewritten into the data dir,
    which is what the workaround for #6145 ("add some mount to get past the
    validation") would otherwise have run into.

    A submitted ``k8s_options`` whose slot is empty is refused rather than
    completed. Every write path goes through here and the backfill migration
    fixed the historical rows, so the mount is present on every Kubernetes
    cluster by construction — a submission missing it means the caller built the
    payload wrong, and since the column is replaced wholesale it is probably
    dropping ``gpuInstanceOptions`` / ``namespace`` in the same breath. Refusing
    surfaces that; synthesizing the entry would answer the request correctly and
    swallow the anomaly.

    What is *not* refused is leaving ``k8s_options`` out of an update
    altogether: that is how the API says "unchanged" for every other field,
    and refusing it here would deadlock every update that does not touch
    Kubernetes options.
    """
    is_update = not isinstance(input, ClusterCreate)
    if is_update and "k8s_options" not in input.model_fields_set:
        # The caller didn't touch the field. ``ActiveRecord.update`` only assigns
        # keys in ``model_fields_set``, so the stored value — namespace,
        # gpuInstanceOptions and all — stands. Nothing to check, and touching
        # ``input.k8s_options`` here would turn "leave alone" into "overwrite".
        return

    if input.k8s_options is None:
        raise InvalidException(
            message=(
                "k8s_options is required for a Kubernetes cluster, including a "
                f"volumeMounts entry for the gpustack data dir ({DATA_DIR_MOUNT_PATH}). "
                "Omit the field entirely to leave the stored options unchanged."
            )
        )

    mounts = input.k8s_options.volume_mounts or []
    if not mounts:
        raise InvalidException(
            message=(
                "The first k8s_options.volumeMounts entry is reserved for the "
                f"gpustack data dir ({DATA_DIR_MOUNT_PATH}) and is required. "
                "Send back the entry the cluster already carries, or omit "
                "k8s_options entirely to leave the stored options unchanged."
            )
        )
    if not claims_data_dir(mounts[0]):
        raise InvalidException(
            message=(
                "The first k8s_options.volumeMounts entry is reserved for the "
                f"gpustack data dir, so it must be named {DATA_DIR_MOUNT_NAME} "
                f"or mounted at {DATA_DIR_MOUNT_PATH}; got "
                f"'{mounts[0].name}' at '{mounts[0].mount_path}'. Move that "
                "mount after the data dir entry."
            )
        )
    if mount_host_path(mounts[0]) is None:
        raise InvalidException(
            message=(
                f"The {DATA_DIR_MOUNT_PATH} volume mount is reserved for the "
                "gpustack data dir and must use a hostPath volume source."
            )
        )
    if any(claims_data_dir(m) for m in mounts[1:]):
        raise InvalidException(
            message=(
                f"Only the first k8s_options.volumeMounts entry may use the "
                f"name {DATA_DIR_MOUNT_NAME} or the mount path "
                f"{DATA_DIR_MOUNT_PATH}; both are reserved for the gpustack "
                "data dir. A second entry claiming either would render a "
                "DaemonSet Kubernetes rejects."
            )
        )

    normalize_data_dir_mount(input.k8s_options)

    # Post-condition on the shape about to be persisted, so a normalization bug
    # surfaces here rather than as a worker DaemonSet rendered without a
    # persistent data dir.
    persisted = input.k8s_options.volume_mounts[0]
    if (
        persisted.name != DATA_DIR_MOUNT_NAME
        or persisted.mount_path != DATA_DIR_MOUNT_PATH
        or persisted.read_only
        or mount_host_path(persisted) is None
    ):
        raise InternalServerErrorException(
            message="Failed to resolve the gpustack data dir volume mount."
        )


def _resolve_cluster_secret(
    value: Optional[str], supplied: bool, stored: Optional[str]
) -> Optional[str]:
    if supplied and value != MASKED_CLUSTER_SECRET:
        return value
    if value == MASKED_CLUSTER_SECRET and not stored:
        raise BadRequestException(
            message="No stored credential matches the mask; provide a new secret."
        )
    return stored


def _preserve_image_credentials(
    options: K8sOptions, stored: Optional[K8sOptions]
) -> None:
    if "image_credentials" not in options.model_fields_set:
        if stored is not None:
            options.image_credentials = stored.model_copy(deep=True).image_credentials
        return

    stored_credentials = (stored.image_credentials or []) if stored else []
    for credential in options.image_credentials or []:
        supplied = "password" in credential.model_fields_set
        if supplied and credential.password != MASKED_CLUSTER_SECRET:
            continue
        # Identity, rather than list position, prevents a reorder or a registry
        # edit from attaching a stored password to a different destination.
        matches = [
            item
            for item in stored_credentials
            if (item.registry, item.username)
            == (credential.registry, credential.username)
        ]
        if len(matches) > 1:
            raise BadRequestException(
                message="Ambiguous registry credential; provide an explicit password."
            )
        credential.password = _resolve_cluster_secret(
            credential.password, supplied, matches[0].password if matches else None
        )


def preserve_cluster_credentials(
    input: ClusterUpdate, existing: Optional[Cluster] = None
) -> None:
    """Keep omitted or masked secrets; explicit null or empty values clear them."""
    if input.worker_config is not None:
        stored = existing.worker_config if existing else None
        input.worker_config.huggingface_token = _resolve_cluster_secret(
            input.worker_config.huggingface_token,
            "huggingface_token" in input.worker_config.model_fields_set,
            stored.huggingface_token if stored else None,
        )
    if input.k8s_options is not None:
        _preserve_image_credentials(
            input.k8s_options, existing.k8s_options if existing else None
        )


@router.post("", response_model=ClusterPublic, response_model_exclude_none=True)
async def create_cluster(
    session: SessionDep, ctx: TenantContextDep, input: ClusterCreate
):
    # Every cluster has an owner Org. Fill in a sensible default when the
    # caller omitted it: their current Org context, or the platform Org
    # for admin in "All" mode (admin's home is Default).
    if input.owner_principal_id is None:
        input.owner_principal_id = ctx.current_principal_id or platform_principal_id()
    validate_owner_principal(input.owner_principal_id, ctx, resource_label="cluster")

    # Cluster names are unique within their owning Org, not globally —
    # two Orgs can each have a "c1".
    existing = await Cluster.one_by_fields(
        session,
        {
            'deleted_at': None,
            "name": input.name,
            "owner_principal_id": input.owner_principal_id,
        },
    )
    if existing:
        raise AlreadyExistsException(
            message=f"Cluster with name '{input.name}' already exists."
        )

    create_update_check(input.provider, input)
    await check_cluster_credential(session, ctx, input)
    preserve_cluster_credentials(input)
    if input.provider == ClusterProvider.Kubernetes:
        enforce_data_dir_mounts(input)
    hoist_system_default_container_registry(input)

    # Auto-promote the first cluster in an Org to that Org's default so
    # users don't have to flip a separate switch after onboarding.
    has_existing_in_org = await Cluster.first_by_field(
        session=session, field="owner_principal_id", value=input.owner_principal_id
    )
    auto_default = has_existing_in_org is None

    access_key = generate_access_key()
    secret_key = generate_secret_key()
    target_state = ClusterStateEnum.READY
    state_message = None
    if input.provider not in [ClusterProvider.Kubernetes, ClusterProvider.Docker]:
        target_state = ClusterStateEnum.PENDING
        state_message = "No workers have been provisioned for this cluster yet."
    pools = input.worker_pools or []
    for pool in pools:
        _reject_unsupported_pool_volumes(input.provider, pool.cloud_options)
    to_create_cluster = Cluster.model_validate(
        {
            **input.model_dump(exclude={"worker_pools"}),
            "state": target_state,
            "state_message": state_message,
            "hashed_suffix": secrets.token_hex(6),
            "registration_token": f"{API_KEY_PREFIX}_{access_key}_{secret_key}",
            "is_default": auto_default,
        }
    )
    to_create_principal = Principal(
        name=f'{system_name_prefix}-{to_create_cluster.hashed_suffix}',
        kind=PrincipalType.SYSTEM,
    )
    hashed_secret_key = await asyncio.to_thread(get_secret_hash, secret_key)
    to_create_apikey = ApiKey(
        name=f'{system_name_prefix}-{to_create_cluster.hashed_suffix}',
        access_key=access_key,
        hashed_secret_key=hashed_secret_key,
        secret_key_digest=new_secret_key_digest(
            secret_key=secret_key, is_custom=False, access_key=access_key
        ),
    )
    try:
        # create cluster
        cluster = await Cluster.create(session, to_create_cluster, auto_commit=False)
        # create pools
        for pool in pools:
            to_create_pool = WorkerPool.model_validate(
                {
                    **pool.model_dump(),
                    "cluster_id": cluster.id,
                    # Pool inherits its cluster's owner so list filters
                    # can scope without joining.
                    "owner_principal_id": cluster.owner_principal_id,
                    "cloud_options": (
                        pool.cloud_options if pool.cloud_options else CloudOptions()
                    ),
                }
            )
            to_create_pool.cluster = cluster
            await WorkerPool.create(
                session=session, source=to_create_pool, auto_commit=False
            )
        cluster_principal = await Principal.create(
            session, to_create_principal, auto_commit=False
        )
        cluster.system_principal_id = cluster_principal.id
        await cluster.save(session=session, auto_commit=False)
        to_create_apikey.user_id = cluster_principal.id
        await ApiKey.create(session=session, source=to_create_apikey, auto_commit=False)
        # Default-Org clusters default to "shared with everyone" — seed
        # an explicit ClusterAccess grant against ``system/authenticated``
        # so the policy is visible (and revocable) from the UI's
        # cluster-access view rather than baked into request resolution.
        if cluster.owner_principal_id == platform_principal_id():
            await ClusterAccess.create(
                session=session,
                source=ClusterAccess(
                    cluster_id=cluster.id,
                    principal_id=await get_authenticated_principal_id(session),
                    granted_by=ctx.user.id,
                ),
                auto_commit=False,
            )
        await session.commit()
        await session.refresh(cluster)
        return project_cluster_public(cluster, ctx)
    except Exception as e:
        raise InternalServerErrorException(message=f"Failed to create cluster: {e}")


@router.put("/{id}", response_model=ClusterPublic, response_model_exclude_none=True)
async def update_cluster(
    session: SessionDep, ctx: TenantContextDep, id: int, input: ClusterUpdate
):
    cluster = await Cluster.one_by_id(session, id)
    if not cluster:
        raise NotFoundException(message=f"cluster {id} not found")
    assert_cluster_writable(ctx, cluster)

    # Same rule as create: unique within the owning Org, so anything resolving
    # a cluster by name still finds one.
    if input.name != cluster.name:
        conflict = await Cluster.one_by_fields(
            session,
            {
                'deleted_at': None,
                "name": input.name,
                "owner_principal_id": cluster.owner_principal_id,
            },
        )
        if conflict:
            raise AlreadyExistsException(
                message=f"Cluster with name '{input.name}' already exists."
            )

    create_update_check(cluster.provider, input, existing=cluster)
    await check_cluster_credential(session, ctx, cluster)
    preserve_cluster_credentials(input, cluster)
    if cluster.provider == ClusterProvider.Kubernetes:
        enforce_data_dir_mounts(input)
        await check_cluster_purpose_switch(session, cluster, input)
    hoist_system_default_container_registry(input)
    await check_topology_layers_not_stranded(session, cluster, input)

    try:
        await populate_cluster_summary_counts(session, cluster)
        await cluster.update(session=session, source=input)
    except Exception as e:
        raise InternalServerErrorException(message=f"Failed to update cluster: {e}")

    return project_cluster_public(cluster, ctx)


async def check_topology_layers_not_stranded(
    session, cluster: Cluster, input: ClusterUpdate
):
    """Refuse a save that deletes a topology layer a model still gathers on.

    Saving the whole chain is the only delete there is — a layer is gone when
    the next PUT arrives without it — so the check belongs here rather than
    behind a delete endpoint that does not exist.

    Refusing is the only honest option. Dropping the models' requirement
    silently rewrites what someone asked for; leaving them pointing at nothing
    is worse, because the solver stands an unresolvable gather down rather
    than failing, so a `MustGather` would go on being stored while enforcing
    nothing — a promise with no mechanism behind it, which is exactly what
    `GatherSpec` refuses to allow anywhere else.
    """
    from gpustack.schemas.models import Model
    from gpustack.topology.tree import NODE_LAYER
    from gpustack.topology.vocabulary import VOCABULARY_IDS

    if "topology" not in input.model_fields_set:
        return

    # A layer stops being a gather tier two ways, and both strand the models
    # pointing at it: a custom one is deleted, a built-in one is switched off.
    # The second is the easy one to miss because the row survives — but
    # `ResolvedTopology.active()` drops it, so a `MustGather` on it would be a
    # promise with no mechanism behind it, which is exactly what `GatherSpec`
    # refuses to allow anywhere else.
    declared = list(input.topology.layers) if input.topology else []
    disabled = {layer.id for layer in declared if layer.disabled}
    surviving = {layer.id for layer in declared if not layer.disabled}
    surviving |= (set(VOCABULARY_IDS) | {NODE_LAYER}) - disabled

    stranded: Dict[str, List[str]] = {}
    for model in await Model.all_by_field(session, "cluster_id", cluster.id):
        layer = getattr(getattr(model, "gather", None), "layer", None)
        if layer and layer not in surviving:
            stranded.setdefault(layer, []).append(model.name)
    if not stranded:
        return

    detail = "; ".join(
        f"{layer} is used by {', '.join(sorted(names))}"
        for layer, names in sorted(stranded.items())
    )
    raise BadRequestException(
        message=(
            "Cannot remove or disable a topology layer that models still "
            f"gather on: {detail}. Change those models first."
        )
    )


@router.delete("/{id}")
async def delete_cluster(session: SessionDep, ctx: TenantContextDep, id: int):
    from sqlmodel import select

    existing = await Cluster.one_by_id(
        session,
        id,
        options=[
            # ``cluster_worker_pools`` and ``system_principal`` are
            # ``cascade="delete"`` relationships declared ``lazy="noload"``.
            # ``ActiveRecordMixin._handle_cascade_delete`` reads them off the
            # instance, so without eager loading they resolve to empty and the
            # ORM cascade silently no-ops.
            #
            # For the pools that costs the per-row DELETED events and
            # ``cached_all`` invalidation the mixin emits (the rows themselves
            # are still removed by ``worker_pools.cluster_id ON DELETE
            # CASCADE``). For ``system_principal`` it leaks the row outright:
            # that FK points the other way (``clusters.system_principal_id ...
            # ON DELETE SET NULL``), so nothing else cleans up the cluster's
            # bootstrap principal.
            selectinload(Cluster.cluster_worker_pools),
            selectinload(Cluster.system_principal),
        ],
    )
    if not existing or existing.deleted_at is not None:
        raise NotFoundException(message=f"cluster {id} not found")
    assert_cluster_writable(ctx, existing)
    # Use existence checks instead of eager-loading all workers/models/instances.
    has_workers = (
        await session.exec(select(Worker.id).where(Worker.cluster_id == id).limit(1))
    ).first()
    if has_workers is not None:
        raise ConflictException(
            message=f"cluster {existing.name}(id: {id}) has workers, cannot be deleted"
        )
    has_models = (
        await session.exec(select(Model.id).where(Model.cluster_id == id).limit(1))
    ).first()
    if has_models is not None:
        raise ConflictException(
            message=f"cluster {existing.name}(id: {id}) has models, cannot be deleted"
        )
    has_instances = (
        await session.exec(
            select(ModelInstance.id).where(ModelInstance.cluster_id == id).limit(1)
        )
    ).first()
    if has_instances is not None:
        raise ConflictException(
            message=f"cluster {existing.name}(id: {id}) has model instances, cannot be deleted"
        )
    try:
        await existing.delete(session=session)
    except Exception as e:
        raise InternalServerErrorException(message=f"Failed to delete cluster: {e}")


@router.post("/{id}/set-default")
async def set_default_cluster(session: SessionDep, ctx: TenantContextDep, id: int):
    # "Default cluster" is a per-Org concept now: each Org has at most
    # one default, and that's what its members' deploy form falls back
    # to. Writing it follows the standard cluster-write rule (admin
    # always; Org owner only on their own Org's clusters).
    cluster = await Cluster.one_by_id(session, id)
    if not cluster:
        raise NotFoundException(message=f"cluster {id} not found")
    assert_cluster_writable(ctx, cluster)

    try:
        # Unset any existing default in this cluster's Org. Postgres
        # holds this to one via a partial unique index; MySQL/OceanBase
        # have no partial-index equivalent, so we tolerate (and clear)
        # any duplicates instead of relying on the DB.
        existing_defaults = await Cluster.all_by_fields(
            session,
            {
                'is_default': True,
                'deleted_at': None,
                'owner_principal_id': cluster.owner_principal_id,
            },
        )
        for dc in existing_defaults:
            if dc.id != cluster.id:
                await populate_cluster_summary_counts(session, dc)
                await dc.update(
                    session=session,
                    source={"is_default": False},
                    auto_commit=False,
                )
        # Set this cluster as the Org's default.
        await populate_cluster_summary_counts(session, cluster)
        await cluster.update(
            session=session,
            source={"is_default": True},
            auto_commit=False,
        )
        await session.commit()
    except Exception as e:
        raise InternalServerErrorException(
            message=f"Failed to set default cluster: {e}"
        )


def _reject_unsupported_pool_volumes(
    provider: ClusterProvider, cloud_options: Optional[CloudOptions]
) -> None:
    """Refuse volumes on a provider that cannot attach them, at the request.

    Fluence only finds out after it has rented the VM, which would leave a
    running, billed machine behind a worker in ERROR.
    """
    if provider == ClusterProvider.Fluence and cloud_options and cloud_options.volumes:
        raise InvalidException(
            message="Fluence worker pools do not support volumes yet; remove them from the pool"
        )


@router.post("/{id}/worker-pools", response_model=WorkerPoolPublic)
async def create_worker_pool(
    session: SessionDep, ctx: TenantContextDep, id: int, input: WorkerPoolCreate
):
    cluster = await Cluster.one_by_id(session, id)
    if not cluster or cluster.deleted_at is not None:
        raise NotFoundException(message=f"cluster {id} not found")
    assert_cluster_writable(ctx, cluster)
    if cluster.provider in [ClusterProvider.Docker, ClusterProvider.Kubernetes]:
        raise InvalidException(
            message=f"Cannot create worker pool for cluster {cluster.name}(id: {id}) with provider {cluster.provider}"
        )
    _reject_unsupported_pool_volumes(cluster.provider, input.cloud_options)
    try:
        cloud_options = input.cloud_options or CloudOptions()
        worker_pool = WorkerPool.model_validate(
            {
                **input.model_dump(),
                "cluster_id": id,
                "owner_principal_id": cluster.owner_principal_id,
                "cloud_options": cloud_options,
            }
        )
        worker_pool.cluster = cluster
        return await WorkerPool.create(session, worker_pool)
    except Exception as e:
        raise InternalServerErrorException(message=f"Failed to create worker pool: {e}")


def get_registration_from_cluster(
    request: Request, cluster: Cluster
) -> ClusterRegistrationTokenPublic:
    config = cluster.worker_config.model_dump() if cluster.worker_config else {}
    sensitive_registration = SensitiveRegistrationConfig(
        token=cluster.registration_token, **config
    )
    server_url = get_server_url(request, cluster.server_url)
    env = parse_base_model_to_env_vars(sensitive_registration)
    global_config = get_global_config()
    trace_endpoint = worker_trace_endpoint(global_config)
    if trace_endpoint:
        env["GPUSTACK_TRACE_OTLP_ENDPOINT"] = trace_endpoint
    is_server_configured_endpoint = cluster.server_url is None or bool(
        global_config
        and global_config.server_external_url
        and server_url == global_config.server_external_url.rstrip("/")
    )
    if (
        # Verification is skipped outright, so the CA bootstrap checksum
        # would be dead weight in the registration command.
        not sensitive_registration.insecure_tls
        and global_config
        and is_server_configured_endpoint
        and server_url.startswith("https://")
    ):
        try:
            checksum = server_ca_checksum(
                read_server_ca_bundle(
                    global_config.ssl_ca_certfile, global_config.ssl_certfile
                )
            )
        except (OSError, ValueError) as error:
            logger.warning(
                "Failed to read the server CA bundle for worker registration: %s",
                error,
            )
            raise InternalServerErrorException(
                message="Failed to read the server CA bundle for worker registration."
            ) from error
        if checksum:
            env["GPUSTACK_SERVER_CA_CERT_SHA256"] = checksum

    return ClusterRegistrationTokenPublic(
        token=cluster.registration_token,
        server_url=server_url,
        image=get_cluster_image_name(
            cluster.worker_config, cluster.system_default_container_registry
        ),  # Default image, can be customized
        env=env,
        args=[],
    )


@router.get("/{id}/registration-token", response_model=ClusterRegistrationTokenPublic)
async def get_registration_token(
    request: Request, session: SessionDep, ctx: TenantContextDep, id: int
):
    cluster = await Cluster.one_by_id(session, id)
    if not cluster or cluster.deleted_at is not None:
        raise NotFoundException(message=f"cluster {id} not found")
    # Registration token is a write-class secret (anyone holding it can
    # register a worker into this cluster) — gate with the writable check.
    assert_cluster_writable(ctx, cluster)
    return get_registration_from_cluster(request, cluster)


@router.get("/{id}/manifests")
async def get_cluster_manifests(
    request: Request,
    session: SessionDep,
    ctx: TenantContextDep,
    id: int,
    runtime: Optional[List[ManufacturerEnum]] = Query(
        None,
        description=(
            "GPU vendor runtimes to include in the manifest. Repeat the "
            "parameter for multiple vendors (e.g. ?runtime=nvidia&runtime=ascend). "
            "The CPU worker DaemonSet is rendered alongside them unless "
            "`disable_cpu_worker` turns it off."
        ),
    ),
    disable_cpu_worker: bool = Query(
        False,
        description=(
            "Leave the CPU worker DaemonSet out of the manifest. It covers the "
            "nodes no GPU runtime claims, so this is what keeps workers off the "
            "CPU-only nodes of a cluster that also hosts the control plane. A "
            "supported GPU vendor must then be selected, by `runtime` here or "
            "by `worker.gpuVendors` in the cluster's `helmValues`; a manifest "
            "that would deploy no worker at all is refused."
        ),
    ),
):
    cluster = await Cluster.one_by_id(session, id)
    if not cluster or cluster.deleted_at is not None:
        raise NotFoundException(message=f"cluster {id} not found")
    # The manifest embeds the cluster registration token, a write-class
    # secret — gate it the same way as the registration-token endpoint.
    assert_cluster_writable(ctx, cluster)
    if cluster.provider != ClusterProvider.Kubernetes:
        raise InvalidException(
            message=f"Cannot get manifests for cluster {cluster.name}(id: {id}) with provider {cluster.provider}"
        )
    # TODO: Redundant principal names at the cluster level to reduce multiple queries.
    principal = await Principal.one_by_id(session, cluster.owner_principal_id)
    if not principal:
        raise NotFoundException(
            message=(
                f"Owner principal (id: {cluster.owner_principal_id}) of cluster "
                f"{cluster.name}(id: {id}) not found"
            )
        )

    # Resolve server-wide defaults onto a copy of k8s_options so the render
    # model only ever reads k8s_options. Copy (not mutate) the loaded cluster
    # so we don't risk persisting these derived values back to the DB.
    cfg = get_global_config()
    k8s_options = (cluster.k8s_options or K8sOptions()).model_copy()
    if not k8s_options.namespace:
        k8s_options.namespace = cfg.namespace
    if not k8s_options.operator_image:
        k8s_options.operator_image = cfg.operator_image

    # Only forward worker ports when the cluster explicitly overrides them;
    # otherwise let TemplateConfig fall back to its own defaults rather than
    # duplicating the default constants here.
    worker_config = cluster.worker_config
    config_kwargs = {
        "registration": get_registration_from_cluster(request, cluster),
        "cluster_owner_principal_identifier": principal_namespace_identifier(principal),
        "runtimes": runtime,
        "cpu_worker_enabled": not disable_cpu_worker,
        "k8s_options": k8s_options,
        "system_default_container_registry": cluster.system_default_container_registry
        or cfg.system_default_container_registry,
    }
    if worker_config:
        if worker_config.worker_port is not None:
            config_kwargs["worker_port"] = worker_config.worker_port
        if worker_config.worker_metrics_port is not None:
            config_kwargs["worker_metrics_port"] = worker_config.worker_metrics_port

    config = TemplateConfig(**config_kwargs)
    if not chart_available():
        raise InternalServerErrorException(
            message=(
                "The Helm chart this manifest installs is not present in this "
                "installation. It is packaged at build time (`make deps`); a "
                "manifest rendered without it would hand the cluster a chart URL "
                "that 404s."
            )
        )
    try:
        yaml_content = render_bootstrap(config)
    except ValueError as e:
        # Either the cluster is configured in a way the chart cannot express —
        # an image pinned by digest, or carrying no tag — or this request asks
        # for a manifest that deploys nothing, by disabling the CPU worker
        # without selecting a runtime. Its own message names which, and the fix
        # is the caller's either way, so this is not a server fault. Raised here
        # rather than deeper because this is where a cluster record becomes a
        # request.
        raise InvalidException(message=str(e))
    return Response(
        content=yaml_content,
        media_type="application/x-yaml",
        headers={"Content-Disposition": "attachment; filename=manifest.yaml"},
    )


@router.get("/{id}/dashboard")
async def get_cluster_dashboard(
    session: SessionDep,
    ctx: TenantContextDep,
    id: int,
    request: Request,
):
    cluster = await Cluster.one_by_id(session, id)
    assert_cluster_visible(ctx, cluster, not_found_message="cluster not found")

    cfg = get_global_config()
    if not cfg.get_grafana_url() or not cfg.grafana_worker_dashboard_uid:
        raise InternalServerErrorException(
            message="Grafana dashboard settings are not configured"
        )
    query_params = {"var-cluster_name": cluster.name}

    grafana_base = resolve_grafana_base_url(cfg, request)
    slug = "gpustack-worker"
    dashboard_url = f"{grafana_base}/d/{cfg.grafana_worker_dashboard_uid}/{slug}"
    if query_params:
        dashboard_url = f"{dashboard_url}?{urlencode(query_params)}"

    return RedirectResponse(url=dashboard_url, status_code=302)


# Hop-by-hop headers and other things we should not forward to the worker; the
# worker layer will inject its own Authorization, and the worker→k8s leg will
# inject the in-pod ServiceAccount token.
_CLUSTER_PROXY_REQUEST_HEADER_SKIP = (
    CREDENTIAL_REQUEST_HEADERS
    | HOP_BY_HOP_HEADERS
    | {
        "host",
        "content-length",
        "x-forwarded-host",
        "x-forwarded-port",
        "x-forwarded-proto",
        "x-gpustack-gateway-hop",
    }
)


# Non-manager callers (usage-grant users, Org members) reach the proxy only
# for their own workload resources: the UI reads GPU-instance and
# persistent-volume logs/events under the worker.gpustack.ai API group,
# scoped to the caller's principal namespace. Everything else — core
# resources such as Secrets, cluster-scoped reads, other namespaces, and any
# mutation — stays owner/admin-only.
_PROXY_READ_METHODS = {"GET", "HEAD", "OPTIONS"}
_PROXY_WORKLOAD_API_PREFIX = "apis/worker.gpustack.ai/"


def _canonicalize_proxy_path(raw: str) -> Optional[str]:
    """Reduce a proxy tail to the single representation that is both
    authorized and forwarded.

    Kubernetes API resource names cannot contain percent-escapes,
    backslashes, dot segments or URL delimiters, so anything left after one
    decode round that still looks like an encoding or a traversal attempt is
    rejected outright instead of being forwarded for a URL library to
    interpret. Returning one canonical form keeps the scope check and the
    forwarded path from diverging (the gateway normalizes plain and
    single-encoded dot segments, but a double-encoded one reaches the server
    verbatim and would otherwise pass the namespace check yet resolve to
    another resource downstream — the same divergence a decoded ``?`` or
    ``#`` would create by turning a suffix into a query or fragment).
    """
    decoded = unquote(raw)
    if any(c in decoded for c in "%\\?#") or any(
        ord(c) <= 0x20 or ord(c) == 0x7F for c in decoded
    ):
        return None
    segments = [s for s in decoded.split("/") if s]
    if any(seg in (".", "..") for seg in segments):
        return None
    return "/".join(segments)


def _proxy_path_namespace(path: str) -> Optional[str]:
    """The namespace segment of a Kubernetes API path, or None for a
    cluster-scoped or all-namespace request."""
    segments = [s for s in path.split("/") if s]
    for i, seg in enumerate(segments):
        if seg == "namespaces" and i + 1 < len(segments):
            return segments[i + 1]
    return None


async def _assert_workload_proxy_scope(
    session: AsyncSession, ctx: TenantContext, method: str, path: str
) -> None:
    """Confine a non-manager caller to read-only access to the workload API
    within their own principal namespace. The caller's namespace follows the
    principal they are acting as — their USER namespace in personal scope, the
    Org namespace when acting as an Org (Org members share it)."""
    normalized = path.lstrip("/")
    if method.upper() not in _PROXY_READ_METHODS or not normalized.startswith(
        _PROXY_WORKLOAD_API_PREFIX
    ):
        raise ForbiddenException(
            message="Insufficient permission to access this cluster resource"
        )
    if ctx.current_is_personal_scope:
        acting = ctx.user
    elif ctx.current_principal_id is not None:
        acting = await Principal.one_by_id(session, ctx.current_principal_id)
    else:
        acting = None
    if acting is None:
        raise ForbiddenException(
            message="Insufficient permission to access this cluster resource"
        )
    allowed_namespace = get_namespace_name(principal_namespace_identifier(acting))
    if _proxy_path_namespace(normalized) != allowed_namespace:
        raise ForbiddenException(
            message="Insufficient permission to access this cluster resource"
        )


@router.api_route(
    "/{id}/proxy/{path:path}",
    methods=["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"],
    include_in_schema=False,
)
async def cluster_apiserver_proxy(
    request: Request,
    ctx: TenantContextDep,
    id: int,
    path: str,
):
    """
    Proxy a request to the Kubernetes API server of a Kubernetes-provider
    cluster, by forwarding it through one of the cluster's worker pods. The
    worker uses its in-pod ServiceAccount credentials to call the API server.

    Uses an inline session instead of SessionDep so the session is released
    immediately after the initial lookup, preventing long-lived Kubernetes
    watch/log streams from holding a database connection.
    """
    # Authorize and forward the same canonical representation for every
    # caller — managers included — so no encoding variant can pass the scope
    # check as one path and reach the API server as another.
    path = _canonicalize_proxy_path(path)
    if path is None:
        raise ForbiddenException(
            message="Cluster proxy request path is not a plain Kubernetes API path"
        )
    async with async_session() as session:
        cluster = await Cluster.one_by_id(session, id)
        if not cluster or cluster.deleted_at is not None:
            raise NotFoundException(message=f"cluster {id} not found")
        # The proxy is a raw Kubernetes API passthrough authenticated with the
        # worker's in-pod ServiceAccount, so it is a cluster-management
        # capability. Owners and platform admin get the full passthrough;
        # everyone who can only use the cluster (a cluster_access grant, e.g.
        # the Default-Org "Everyone" grant, or an Org member) is confined to
        # read-only access to their own workload resources.
        assert_cluster_visible(
            ctx, cluster, not_found_message=f"cluster {id} not found"
        )
        if not _is_cluster_manageable(cluster, ctx):
            await _assert_workload_proxy_scope(session, ctx, request.method, path)
        if cluster.provider != ClusterProvider.Kubernetes:
            raise InvalidException(
                message=(
                    f"cluster {cluster.name}(id: {id}) provider is "
                    f"{cluster.provider.value}; API server proxy is only supported "
                    "for Kubernetes-provider clusters."
                )
            )

        workers = await Worker.all_by_fields(
            session,
            fields={"cluster_id": id, "state": WorkerStateEnum.READY},
            options=[defer(Worker.status)],
        )
        if not workers:
            # The gpustack-operator polls this proxy for worker API-service
            # readiness, so an unreachable cluster is an expected wait rather
            # than a fault — reporting each 503 at ERROR floods the log.
            raise ServiceUnavailableException(
                message=f"No reachable workers in cluster {cluster.name}(id: {id})",
                log_level=logging.WARNING,
            )
        worker = random.choice(workers)
        session.expunge(worker)

    headers = filter_proxy_request_headers(
        request.headers,
        extra_excluded=_CLUSTER_PROXY_REQUEST_HEADER_SKIP,
        strip_internal_prefix=True,
    )

    body = None
    if request.method not in ("GET", "HEAD", "OPTIONS"):
        body = await request.body()

    # request.query_params preserves order but a flat dict is sufficient for
    # the Kubernetes API surface we forward (no duplicate keys in practice).
    params = dict(request.query_params) or None

    # No total timeout — Kubernetes watch and log-follow streams may be open
    # indefinitely. Connect timeout still bounds the upstream connect step.
    timeout = aiohttp.ClientTimeout(total=None, sock_connect=10)

    proxy_client, no_proxy_client = get_worker_http_clients(request.app.state)
    return StreamingResponseWithStatusCode(
        stream_to_worker(
            worker=worker,
            method=request.method,
            path=f"cluster-proxy/{path}",
            proxy_client=proxy_client,
            no_proxy_client=no_proxy_client,
            params=params,
            data=body,
            headers=headers,
            timeout=timeout,
            raw=True,
        ),
    )
