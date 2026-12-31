import asyncio
import aiohttp
import hashlib
import json
import logging
import traceback
import weakref
from datetime import datetime, timezone
from typing import (
    Annotated,
    Any,
    Dict,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)
from uuid import uuid4
from fastapi import APIRouter, Depends, Query, Request, Response
from pydantic import AfterValidator, BaseModel
from fastapi.responses import RedirectResponse, StreamingResponse
from gpustack_runtime.detector import ManufacturerEnum
from sqlalchemy.orm import selectinload
from sqlmodel import or_, select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack import envs
from gpustack.validation.scheduler import (
    EngineValidation,
    preserve_validation_preferences,
    validation_mode,
)
from gpustack.api.auth import is_server_token_principal
from gpustack.api.streaming import tenant_streaming
from gpustack.api.management_audit import ManagementAudit
from gpustack.api.exceptions import (
    AlreadyExistsException,
    HTTPException,
    ConflictException,
    InternalServerErrorException,
    BadRequestException,
    ForbiddenException,
    InvalidException,
    NotFoundException,
)
from gpustack.schemas.common import DatabaseId, Pagination
from gpustack.schemas.model_metrics import (
    KVConductorStatus,
    MetricRole,
    MetricSection,
    MetricView,
    ModelMetrics,
    ModelMonitoringCapabilities,
    ModelResourceMetrics,
)
from gpustack.monitoring.models import (
    collect_model_metrics,
    monitoring_backend_family,
    parse_instance_ids as _monitoring_instance_ids,
)
from gpustack.monitoring.hardware import collect_model_resource_metrics
from gpustack.monitoring.motor import collect_kv_conductor_status, motor_upstream_ids
from gpustack.monitoring.time_range import (
    collect_monitoring_capabilities,
    monitoring_interval,
)
from gpustack.schemas.inference_backend import is_custom_backend
from gpustack.schemas.models import (
    CategoryEnum,
    ModelInstance,
    ModelInstanceStateEnum,
    ModelInstancesPublic,
    BackendEnum,
    member_worker_ids,
    canonical_builtin_backend_name,
    canonicalize_changed_role_backends,
    canonicalize_model_backend_names,
    canonicalize_role_backends,
    get_backend,
    get_backend_family,
    get_engine_version,
    is_image_or_video_model,
    role_takes_no_accelerator,
    ModelListParams,
    RoleNameEnum,
    SourceEnum,
    shared_cache_service_ids_by_role,
    require_backend_family,
    schedule_sets_floor,
)
from gpustack.schemas.cache_services import (
    CacheService,
    CacheServiceAttachedMetrics,
    ModelCacheMetricsPublic,
)
from gpustack.monitoring.prometheus import parse_window as parse_metrics_window
from gpustack.monitoring.cache import (
    collect_model_cache_metrics,
)
from gpustack.schemas.deployment_document import (
    OVERWRITABLE_FIELDS,
    DeploymentActionEnum,
    DeploymentExportRequest,
    DeploymentImportRequest,
    DeploymentImportResult,
    DeploymentPlanEntry,
    LoadedEntry,
    deployment_entry,
    diff_entries,
    dump_deployments,
    entry_document_form,
    entry_label,
    load_deployments,
    preserve_unchanged_import_backends,
)
from gpustack.schemas.clusters import Cluster
from gpustack.schemas.gpu_instance_types import GPUInstanceType
from gpustack.schemas.workers import GPUDeviceStatus, Worker
from gpustack.utils.version import version_in_range
from gpustack.api.tenant import (
    TenantContext,
    assert_cluster_visible,
    assert_resource_visible,
    cluster_scoped_system,
    tenant_list_conditions,
)
from gpustack.server.db import async_session
from gpustack.server.bus import Event, EventType, changed_scalar
from gpustack.server.deps import (
    ListParamsDep,
    SessionDep,
    TenantContextDep,
)
from gpustack.schemas.models import (
    DECISION_IMAGE_INPUT_META_KEY,
    DisaggregationSpec,
    ExtendedKVCacheConfig,
    LoraListEntry,
    apply_decision_image_input_meta,
    Model,
    ModelCreate,
    ModelCreateDraft,
    ModelSpecBase,
    ModelUpdate,
    ModelPublic,
    PDRevisionState,
    ModelRestartResult,
    ModelsPublic,
    ScalingSchedule,
    assert_five_field_crons,
)
from gpustack.routes.plugins.decision_service.providers import (
    assert_model_routes_accept_contract,
)
from gpustack.utils.model_meta import (
    has_heterogeneous_serving_backends,
    merge_observed_model_meta,
    strip_backend_context_meta,
)
from gpustack.schemas.model_revisions import ModelRevision
from gpustack.schemas.pd_mode_resolution import PDDeploymentPlan
from gpustack.server.pd.plan_commit import (
    PDModelProbe,
    confirm_pd_plan,
    pd_commit_context,
    prepare_pd_plan_probe,
)
from gpustack.server.pd.mode_resolver import (
    load_pd_deployment_resolution,
    prepare_pd_preview_token,
    resolution_can_commit,
)
from gpustack.schemas.model_routes import (
    AccessPolicyEnum,
    ModelRoute,
    ModelRouteTarget,
    TargetStateEnum,
)
from gpustack.schemas.links import ModelRoutePrincipalLink
from gpustack.schemas.principals import OrgRole, PrincipalType, platform_principal_id
from gpustack.server.services import (
    ModelInstanceService,
    ModelService,
    WorkerService,
    revoke_model_access_cache,
)
from gpustack.server.controllers import (
    model_members_stale,
    model_spec_digest,
    serving_model,
)
from gpustack.server.replicas.sleep_reconcile import is_at_rest, take_back_withdrawn
from gpustack.server.model_revisions import (
    append_revision,
    deployment_spec,
    execution_spec,
    ensure_baseline,
    latest_revision,
    list_pd_revision_summaries,
    lock_model,
    model_pd_membership_update,
    model_revision_by_id,
    pd_revision_status,
    public_pd_plan,
    record_update,
)
from gpustack.server.model_write_hooks import (
    enrich_models,
    enrich_watched_model,
    has_model_enrichment,
    keep_autoscaled_replicas,
    prepare_model_update,
    require_autoscaling_available,
    validate_model_write,
)
from gpustack.server.replicas.scaling_intent import status_after_user_write
from gpustack.server.replicas.replica_writer import ReplicaSource, write_replicas
from gpustack.server.scaling_scheduler import compute_desired_replicas
from gpustack.server.cache_provider_catalog import get_cache_provider
from gpustack.server.lora_adapters_discovery import list_adapters_for_base
from gpustack.server.lora_model_routes import (
    create_lora_model_routes,
    delete_deployment_route,
    has_primary_route,
    is_lora_list_stale,
    is_primary_route,
    load_deployment_routes as _own_model_routes,
    load_model_routes,
    plan_lora_routes,
    reconcile_lora_model_routes,
    serves_other_targets,
)
from gpustack.validation.pd import validate_pd_config
from gpustack.validation.pd.common import (
    OWNER_SCOPE_UNSET,
    pd_catalog_owner,
    saved_pd_role,
)
from gpustack.validation.pd.placement import roles_that_must_span
from gpustack.validation.pd.roles import validate_pd_cache_provider
from gpustack.utils.command import (
    GGUF_GPU_LAYER_ALIASES,
    BackendSeed,
    find_last_parameter,
    find_parameter,
)
from gpustack.utils.export_limits import attachment_headers, sanitize_filename
from gpustack.utils.convert import safe_int
from gpustack.utils.gpu import parse_gpu_id
from gpustack.schemas.models import RequestPriorityModeEnum
from gpustack.utils.inference_backend import (
    load_model_backend_definitions,
    load_model_backend_families,
    load_model_backend_seeds,
)
from gpustack.routes.model_common import (
    ModelStateFilterEnum,
    ScalingModeFilterEnum,
    build_category_conditions,
    categories_filter,
    model_state_condition,
    model_state_stream_filter,
    RunModeFilterEnum,
    run_mode_condition,
    run_mode_stream_filter,
    scaling_mode_condition,
    scaling_mode_stream_filter,
)
from gpustack.config.config import get_global_config
from gpustack.utils.grafana import (
    build_model_dashboard_url,
    model_monitoring_dashboard_params,
    resolve_grafana_base_url,
)
from gpustack.utils.lora_model_source import (
    lora_entry_to_model_source,
    lora_route_name_for,
    lora_source_matches_base_model,
    normalized_lora_list,
)
from gpustack.server.pd.router_membership import router_worker_ips
from gpustack.utils.model_instance_workers import (
    SGLANG_UNKNOWN_COMMAND_ROUTER,
    is_motor_metrics_router,
    get_model_instance_workloads,
    requires_model_instance_stop_barrier,
)

router = APIRouter()

logger = logging.getLogger(__name__)


def _make_model_watch_filter(categories, state=None, scaling_mode=None, run_mode=None):
    """Match the watch stream against the list's business filters."""
    predicates = []
    if scaling_mode is not None:
        predicates.append(lambda data: scaling_mode_stream_filter(data, scaling_mode))
    if run_mode is not None:
        predicates.append(lambda data: run_mode_stream_filter(data, run_mode))
    if state is not None:
        predicates.append(lambda data: model_state_stream_filter(data, state))
    if categories:
        predicates.append(lambda data: categories_filter(data, categories))

    def _visible(data) -> bool:
        for p in predicates:
            if not p(data):
                return False
        return True

    return _visible


def _mode_conditions(
    scaling_mode: Optional[ScalingModeFilterEnum],
    run_mode: Optional[RunModeFilterEnum],
) -> List[Any]:
    """Both filters apply together; combinations no row can have match nothing."""
    conditions = (scaling_mode_condition(scaling_mode), run_mode_condition(run_mode))
    return [condition for condition in conditions if condition is not None]


async def _attach_pd_revision_summaries(
    session: AsyncSession,
    models: Sequence[Model],
    rows: List[ModelPublic],
) -> None:
    heads, statuses, active_plans, active_specs = await list_pd_revision_summaries(
        session, models
    )
    for model, row in zip(models, rows):
        use_model_router_role = True
        if model.pd_revision_state is not None:
            row.pd_revision_status = statuses.get(model.id)
            head = heads.get(model.id)
            active_id = (
                model.pd_revision_state.running_revision_id
                or model.pd_revision_state.target_revision_id
                or (head.id if head is not None else None)
            )
            use_model_router_role = head is not None and active_id == head.id
        row.pd_membership_update = model_pd_membership_update(
            row,
            active_plans.get(model.id),
            spec=active_specs.get(model.id),
            use_model_router_role=use_model_router_role,
        )


@router.get("", response_model=ModelsPublic)
async def get_models(
    ctx: TenantContextDep,
    params: ModelListParams = Depends(),
    state: Optional[ModelStateFilterEnum] = Query(
        default=None,
        description="Filter by model state.",
    ),
    search: str = None,
    categories: Optional[List[str]] = Query(None, description="Filter by categories."),
    cluster_id: DatabaseId = None,
    backend: Optional[str] = Query(None, description="Filter by backend."),
    include_pd_status: bool = False,
    scaling_mode: Optional[ScalingModeFilterEnum] = Query(
        default=None,
        description="Filter by who sets the replica count.",
    ),
    run_mode: Optional[RunModeFilterEnum] = Query(
        default=None,
        description="Filter by whether the deployment runs in a resource pool.",
    ),
    request: Request = None,
):
    fuzzy_fields = {}
    if search:
        fuzzy_fields = {"name": search}

    fields = {}
    if cluster_id:
        fields["cluster_id"] = cluster_id

    if backend:
        fields["backend"] = backend

    if params.watch:
        stream_kwargs = {}
        if cluster_scoped_system(ctx):
            stream_kwargs["event_filter"] = _worker_model_watch_event_filter
        return StreamingResponse(
            tenant_streaming(
                Model,
                ctx,
                fields=fields,
                fuzzy_fields=fuzzy_fields,
                filter_func=_make_model_watch_filter(
                    categories, state, scaling_mode, run_mode
                ),
                event_transform=_watch_event_transform(request),
                **stream_kwargs,
            ),
            media_type="text/event-stream",
        )

    async with async_session() as session:
        extra_conditions = list(tenant_list_conditions(ctx, Model))
        if categories:
            conditions = build_category_conditions(session, Model, categories)
            extra_conditions.append(or_(*conditions))

        state_condition = model_state_condition(state)
        if state_condition is not None:
            extra_conditions.append(state_condition)

        extra_conditions += _mode_conditions(scaling_mode, run_mode)

        order_by = params.order_by
        if order_by:
            # When sorting by "source", add additional sorting fields for deterministic ordering
            new_order_by = []
            for field, direction in order_by:
                new_order_by.append((field, direction))
                if field == "source":
                    new_order_by.append(("huggingface_repo_id", direction))
                    new_order_by.append(("huggingface_filename", direction))
                    new_order_by.append(("model_scope_model_id", direction))
                    new_order_by.append(("model_scope_file_path", direction))
                    new_order_by.append(("local_path", direction))
            order_by = new_order_by

        result = await Model.paginated_by_query(
            session=session,
            fuzzy_fields=fuzzy_fields,
            extra_conditions=extra_conditions,
            page=params.page,
            per_page=params.perPage,
            fields=fields,
            order_by=order_by,
        )
        enriched = has_model_enrichment(request)
        if not include_pd_status and not enriched:
            return result
        rows = [ModelPublic.model_validate(model) for model in result.items]
        if include_pd_status:
            await _attach_pd_revision_summaries(session, result.items, rows)
        if enriched:
            await enrich_models(request, session, rows)
        return ModelsPublic(items=rows, pagination=result.pagination)


@router.get("/adapters", response_model=Dict[str, Any])
async def get_model_adapters(
    session: SessionDep,
    ctx: TenantContextDep,
    base: str = Query(
        ...,
        description=(
            "Base model repo id (e.g. Qwen/Qwen3-8B) for remote HF/ModelScope "
            "adapter discovery only."
        ),
    ),
    q: Optional[str] = Query(
        None,
        description="Optional keyword (Hugging Face search, ModelScope Search).",
    ),
    limit: int = Query(
        40,
        ge=1,
        le=200,
        description="Max adapter entries per remote source (HF and ModelScope).",
    ),
):
    return await list_adapters_for_base(session, base, ctx=ctx, q=q, limit=limit)


def _configuration_fingerprint(model: ModelPublic) -> str:
    """Bind the deployment target and desired replicas, excluding runtime status."""
    spec = deployment_spec(model)
    spec.update(name=model.name, cluster_id=model.cluster_id)
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()


def _with_fingerprint(public: ModelPublic) -> ModelPublic:
    public.configuration_fingerprint = _configuration_fingerprint(public)
    return public


# Compute on the validated write response, without hashing every row of a list.
ModelWriteResponse = Annotated[ModelPublic, AfterValidator(_with_fingerprint)]


_MODEL_UI_ONLY_WATCH_FIELDS = frozenset(
    {
        "ready_replicas",
        "state",
        "state_message",
        "role_status",
        "degradations",
        "has_stale_lora_instances",
        "pd_revision_state",
        "updated_at",
    }
)


def _worker_model_watch_event_filter(event: Event) -> bool:
    """Skip UI-only model status updates on worker watch streams.

    Workers only consume model specification fields, creation, and deletion;
    skipping controller-maintained status counter updates avoids fanning out
    every deployment state transition to every worker watch connection.
    """
    if event.type != EventType.UPDATED:
        return True
    changed = event.changed_fields
    if not changed:
        return bool(event.changes_unknown)
    for field, delta in changed.items():
        if field in _MODEL_UI_ONLY_WATCH_FIELDS:
            continue
        if field == "stale" and isinstance(delta, tuple) and len(delta) == 2:
            old_val = changed_scalar(delta[0])
            new_val = changed_scalar(delta[1])
            if not old_val and not new_val:
                continue
        return True
    return False


_worker_model_watch_event_filter._cacheable = True


async def _add_watch_fingerprint(event: Event) -> None:
    if isinstance(event.data, ModelPublic):
        _with_fingerprint(event.data)


_add_watch_fingerprint._cacheable = True


def _watch_event_transform(request: Optional[Request]):
    """Give a watch event what the list response of the same row carries."""
    if not has_model_enrichment(request):
        return _add_watch_fingerprint

    async def transform(event: Event) -> None:
        await _add_watch_fingerprint(event)
        if isinstance(event.data, ModelPublic) and event.type != EventType.DELETED:
            await enrich_watched_model(request, event.data)

    return transform


def _check_configuration(request: Optional[Request], model: Model) -> None:
    """Check the caller's precondition on the authorized, locked row."""
    if request is None:
        return
    expected = request.headers.get("x-gpustack-expected-configuration-fingerprint")
    if expected is not None and expected != _configuration_fingerprint(
        ModelPublic.model_validate(model)
    ):
        raise ConflictException(
            message="Model changed after the proposal. Request a new proposal.",
            details={"code": "model_configuration_changed"},
        )


@router.get("/{id}", response_model=ModelPublic)
async def get_model(
    session: SessionDep,
    ctx: TenantContextDep,
    id: int,
    request: Request = None,
):
    model = await Model.one_by_id(session, id, options=[selectinload(Model.instances)])
    assert_resource_visible(ctx, model, not_found_message="Model not found")
    public = _with_fingerprint(ModelPublic.model_validate(model))
    # Recovery reads this before starting a member. Controller-maintained
    # status can lag a saved edit or a deployment stop/start cycle.
    public.stale = await model_members_stale(
        session, model, [i for i in model.instances if i.deleted_at is None]
    )
    public.has_stale_lora_instances = is_lora_list_stale(model)
    public.pd_revision_status = await pd_revision_status(session, model)
    binding = model.pd_revision_state
    active_revision = None
    if binding is not None and binding.running_revision_id:
        active = await model_revision_by_id(
            session, model.id, binding.running_revision_id
        )
        if active is not None:
            public.pd_running_plan = public_pd_plan(active.plan, spec=active.spec)
            active_revision = active
    if active_revision is None and binding is not None:
        if binding.target_revision_id:
            active_revision = await model_revision_by_id(
                session, model.id, binding.target_revision_id
            )
        else:
            active_revision = await latest_revision(session, model.id, for_update=False)
    public.pd_membership_update = model_pd_membership_update(
        public,
        active_revision.plan if active_revision is not None else None,
        spec=active_revision.spec if active_revision is not None else None,
        use_model_router_role=active_revision is None,
    )
    await enrich_models(request, session, [public], include_evaluations=True)
    return public


@router.get("/{id}/dashboard")
async def get_model_dashboard(
    session: SessionDep,
    ctx: TenantContextDep,
    id: int,
    request: Request,
    window: Optional[str] = None,
    instance_ids: Optional[str] = None,
    role: Optional[MetricRole] = None,
    start: Optional[float] = None,
    end: Optional[float] = None,
):
    extra_params = None
    if any(value is not None for value in (window, instance_ids, role, start, end)):
        model, selected, _, seconds = await _monitoring_population(
            session, ctx, id, instance_ids, role or 'all', window or '1h', start, end
        )
        if not model.disaggregation and role not in (None, 'all'):
            raise BadRequestException(message="The model dashboard has no role filter")
        if instance_ids is not None and not selected:
            raise BadRequestException(message="No instances match the selected role")
        if (
            model.disaggregation
            and instance_ids is not None
            and not any(i.role in ('prefill', 'decode', 'router') for i in selected)
        ):
            raise BadRequestException(
                message="No supported PD roles match the selection"
            )
        extra_params = model_monitoring_dashboard_params(
            model,
            selected,
            window_seconds=seconds,
            role=role or 'all',
            restrict_instances=instance_ids is not None,
            start=start,
            end=end,
        )
    else:
        model = await _get_model(session=session, ctx=ctx, id=id)

    cfg = get_global_config()

    cluster = None
    if model.cluster_id is not None:
        cluster = await Cluster.one_by_id(session, model.cluster_id)

    # Which dashboard a deployment belongs on, and with which variables, is
    # `build_model_dashboard_url`'s to answer: a benchmark report links to the
    # same place and a group must not be sent to the model dashboard from
    # either door.
    dashboard_url = build_model_dashboard_url(
        cfg,
        resolve_grafana_base_url(cfg, request),
        model,
        cluster_name=cluster.name if cluster is not None else None,
        extra_params=extra_params,
        request=request,
    )
    if dashboard_url is None:
        raise InternalServerErrorException(
            message="Grafana dashboard settings are not configured"
        )

    return RedirectResponse(url=dashboard_url, status_code=302)


async def _get_model(
    session: SessionDep,
    ctx,
    id: int,
):
    model = await Model.one_by_id(session, id)
    assert_resource_visible(ctx, model, not_found_message="Model not found")
    return model


@router.get("/{id}/instances", response_model=ModelInstancesPublic)
async def get_model_instances(ctx: TenantContextDep, id: int, params: ListParamsDep):
    if params.watch:
        # Gate the stream on the same visibility check the non-watch
        # branch applies, so a model id outside the caller's scope can't
        # be tailed live.
        async with async_session() as session:
            model = await Model.one_by_id(session, id)
            assert_resource_visible(ctx, model, not_found_message="Model not found")
        fields = {"model_id": id}
        return StreamingResponse(
            tenant_streaming(
                ModelInstance,
                ctx,
                fields=fields,
                visibility_filter=lambda data: getattr(data, "model_id", None) == id,
            ),
            media_type="text/event-stream",
        )

    async with async_session() as session:
        model = await Model.one_by_id(
            session, id, options=[selectinload(Model.instances)]
        )
        assert_resource_visible(ctx, model, not_found_message="Model not found")

        instances = model.instances
        count = len(instances)
        # The route returns every instance; the page size only shapes the
        # metadata, so totalPage describes the payload rather than a slice.
        total_page = int(count > 0)
        pagination = Pagination(
            page=params.page,
            perPage=params.perPage,
            total=count,
            totalPage=total_page,
        )

        return ModelInstancesPublic(items=instances, pagination=pagination)


@router.get("/{id}/cache-metrics", response_model=ModelCacheMetricsPublic)
async def get_model_cache_metrics(
    request: Request,
    session: SessionDep,
    ctx: TenantContextDep,
    id: int,
    window: str = "1h",
):
    """What the shared cache service is doing for this deployment: the
    engines' own external-cache hit accounting, per instance, over the
    window. Gated on the deployment's visibility — a caller reading its
    own deployment's hit rate is not reading the cache service's
    telemetry, which stays the service owner's."""
    model = await Model.one_by_id(session, id, options=[selectinload(Model.instances)])
    assert_resource_visible(ctx, model, not_found_message="Model not found")
    try:
        window_seconds = parse_metrics_window(window)
    except ValueError as e:
        raise BadRequestException(message=str(e))
    cache_services_by_role = shared_cache_service_ids_by_role(model)
    if not cache_services_by_role:
        return ModelCacheMetricsPublic(
            available=False,
            reason="The deployment does not use a shared cache service",
        )
    attached = [
        CacheServiceAttachedMetrics(
            model_id=model.id,
            model_name=model.name,
            model_instance_name=instance.name,
            worker_name=instance.worker_name,
        )
        for instance in model.instances
        if getattr(instance, "role", None) in cache_services_by_role
    ]
    attached.sort(key=lambda row: row.model_instance_name or "")
    return await collect_model_cache_metrics(
        model.cluster_id,
        attached,
        window_seconds,
        client=getattr(request.app.state, "http_client_no_proxy", None),
    )


async def _monitoring_population(
    session, ctx, id, instance_ids, role, window, start=None, end=None
):
    # The router tier also enforces organization ownership. Keep direct handler
    # calls and SYSTEM runtime credentials behind the same monitoring boundary.
    if ctx is None or getattr(ctx.user, 'kind', None) == PrincipalType.SYSTEM:
        raise ForbiddenException(message="Model monitoring requires a user principal")
    ctx.assert_org_role(OrgRole.OWNER)
    try:
        seconds = (
            monitoring_interval(parse_metrics_window(window)).seconds
            if start is None and end is None
            else monitoring_interval(0, start, end).seconds
        )
    except ValueError as exc:
        raise BadRequestException(message="Invalid monitoring window") from exc
    requested = _monitoring_instance_ids(instance_ids)
    model = await Model.one_by_id(session, id, options=[selectinload(Model.instances)])
    assert_resource_visible(ctx, model, not_found_message="Model not found")
    if model.deleted_at is not None:
        raise NotFoundException(message="Model not found")
    visible = []
    for instance in model.instances:
        if instance.model_id != model.id or instance.deleted_at is not None:
            continue
        try:
            assert_resource_visible(
                ctx, instance, not_found_message="Model instance not found"
            )
        except NotFoundException:
            continue
        visible.append(instance)
    if requested is not None and not requested.issubset({i.id for i in visible}):
        raise NotFoundException(message="Model instance not found")
    selected = [i for i in visible if requested is None or i.id in requested]
    if role != 'all':
        selected = [i for i in selected if i.role == role]
    return model, sorted(selected, key=lambda instance: instance.id), visible, seconds


@router.get("/{id}/metrics", response_model=ModelMetrics)
async def get_model_metrics(
    request: Request,
    session: SessionDep,
    ctx: TenantContextDep,
    id: int,
    window: str = '1h',
    instance_ids: Optional[str] = None,
    role: MetricRole = 'all',
    view: MetricView = 'aggregate',
    statistic: Annotated[
        str,
        Query(
            pattern=r'^(avg|p50|p95|p99)(,(avg|p50|p95|p99)){0,3}$',
            description=(
                'Comma-separated latency trend statistics: avg, p50, p95, p99. '
                'Defaults to all four. Interval summaries always include all four.'
            ),
        ),
    ] = 'avg,p50,p95,p99',
    section: MetricSection = 'all',
    start: Optional[float] = None,
    end: Optional[float] = None,
) -> ModelMetrics:
    """Engine observations for the authorized current instance population."""
    model, instances, upstreams, seconds = await _monitoring_population(
        session, ctx, id, instance_ids, role, window, start, end
    )
    routers = [instance for instance in instances if is_motor_metrics_router(instance)]
    motor_peers = {}
    if routers and section != 'llm':
        ips = await router_worker_ips(session, model.cluster_id)
        motor_peers = await motor_upstream_ids(session, model, routers, upstreams, ips)
    execution = await serving_model(session, model, upstreams) or model
    return await collect_model_metrics(
        execution,
        instances,
        backend_family=await monitoring_backend_family(session, execution),
        window_seconds=seconds,
        role=role,
        view=view,
        statistics=tuple(dict.fromkeys(statistic.split(','))),
        section=section,
        upstream_instances=upstreams,
        **({'motor_upstream_ids': motor_peers} if motor_peers else {}),
        client=getattr(request.app.state, 'http_client_no_proxy', None),
        ingress_context=(
            'filtered' if instance_ids is not None or role != 'all' else 'deployment'
        ),
        **({'start': start, 'end': end} if start is not None else {}),
    )


@router.get("/{id}/kv-conductor-status", response_model=KVConductorStatus)
async def get_model_kv_conductor_status(
    request: Request, session: SessionDep, ctx: TenantContextDep, id: int
) -> KVConductorStatus:
    """Read the latest authorized managed Conductor and publisher observations."""
    model, instances, _, _ = await _monitoring_population(
        session, ctx, id, None, 'all', '1h'
    )
    if not any(instance.role == 'kv-conductor' for instance in instances):
        return KVConductorStatus(model_id=model.id)
    ips = await router_worker_ips(session, model.cluster_id)
    routers = [instance for instance in instances if is_motor_metrics_router(instance)]
    peers = await motor_upstream_ids(session, model, routers, instances, ips)
    args = model, instances, ips, peers
    client = getattr(request.app.state, 'http_client_no_proxy', None)
    if client is not None:
        return await collect_kv_conductor_status(*args, client=client)
    async with aiohttp.ClientSession() as client:
        return await collect_kv_conductor_status(*args, client=client)


@router.get("/{id}/resource-metrics", response_model=ModelResourceMetrics)
async def get_model_resource_metrics(
    request: Request,
    session: SessionDep,
    ctx: TenantContextDep,
    id: int,
    window: str = '1h',
    instance_ids: Optional[str] = None,
    role: MetricRole = 'all',
    device_id: Optional[str] = None,
    all_devices: bool = False,
    start: Optional[float] = None,
    end: Optional[float] = None,
) -> ModelResourceMetrics:
    """History of independently visible devices associated with the deployment."""
    model, instances, _, seconds = await _monitoring_population(
        session, ctx, id, instance_ids, role, window, start, end
    )
    return await collect_model_resource_metrics(
        model,
        instances,
        ctx,
        session,
        window_seconds=seconds,
        device_id=device_id,
        all_devices=all_devices,
        client=getattr(request.app.state, 'http_client_no_proxy', None),
        **({'start': start, 'end': end} if start is not None else {}),
    )


@router.get("/{id}/monitoring-capabilities", response_model=ModelMonitoringCapabilities)
async def get_model_monitoring_capabilities(
    request: Request,
    session: SessionDep,
    ctx: TenantContextDep,
    id: int,
) -> ModelMonitoringCapabilities:
    """Sanitized storage-policy hints behind the same Model visibility guard."""
    model, _, _, _ = await _monitoring_population(session, ctx, id, None, 'all', '1h')
    return await collect_monitoring_capabilities(
        model.id, client=getattr(request.app.state, 'http_client_no_proxy', None)
    )


def _preserve_scaling_schedule_pause(
    schedule: Optional[ScalingSchedule],
    stored: Optional[Model] = None,
    allow_override: bool = False,
) -> Optional[ScalingSchedule]:
    """Keep runtime pause state on an enabled plan, independently of edits."""
    if schedule is None:
        return None
    previous = stored.scaling_schedule if stored is not None else None
    if allow_override and "paused" in schedule.model_fields_set:
        paused = schedule.enabled and schedule.paused
    else:
        paused = bool(
            schedule.enabled and previous and previous.enabled and previous.paused
        )
    return schedule.model_copy(update={"paused": paused})


def _merge_scaling_schedule_update(
    model_in: ModelUpdate, stored: Model, allow_pause_override: bool = True
) -> None:
    """Keep sparse edits subject to the stored schedule's replica ownership."""
    if "scaling_schedule" in model_in.model_fields_set:
        model_in.scaling_schedule = _preserve_scaling_schedule_pause(
            model_in.scaling_schedule, stored, allow_override=allow_pause_override
        )
        return
    schedule = stored.scaling_schedule
    if (
        schedule
        and schedule.enabled
        and not schedule_sets_floor(model_in.autoscaling_policy, schedule)
        and "replicas" in model_in.model_fields_set
        and model_in.replicas != stored.replicas
    ):
        raise BadRequestException(
            message="Disable scheduled scaling before manually changing replicas."
        )
    # Validation and reconciliation need the stored schedule, but an unrelated
    # edit must not persist a schedule the caller did not submit.
    object.__setattr__(model_in, "scaling_schedule", schedule)


def apply_scaling_schedule_baseline(
    model_in: Union[ModelCreate, ModelUpdate, ModelSpecBase],
) -> None:
    """
    Drive ``replicas`` from an enabled scaling schedule.

    While a schedule is enabled the replica count is owned by the schedule:
    ``baseline_replicas`` plus the window rules are the user's input, and
    ``replicas`` becomes the scheduler-driven value. Set it to the count
    effective right now so the model doesn't run at a stale count until the
    scheduler's next tick. A submitted ``replicas`` is ignored in this mode.

    Beside an enabled autoscaling policy the schedule is only a floor and the
    submitted count stands.

    Call this as a server-side assignment *after* validation. Validating a
    rewritten ``replicas`` would make checks depend on the current wall clock:
    the value is a point-in-time output of the schedule, not caller intent.
    """
    schedule = getattr(model_in, "scaling_schedule", None)
    if not schedule or not schedule.enabled:
        return
    if schedule_sets_floor(model_in.autoscaling_policy, schedule):
        return
    if schedule.paused:
        model_in.replicas = 0
        return
    effective = compute_desired_replicas(schedule)
    if effective is not None:
        model_in.replicas = effective


def _schedule_owns_replicas(spec: ModelSpecBase) -> bool:
    """Whether the schedule sets the count, which nobody sets by hand then."""
    schedule = spec.scaling_schedule
    return bool(schedule and schedule.enabled) and not schedule_sets_floor(
        spec.autoscaling_policy, schedule
    )


def _max_intended_replicas(
    model_in: Union[ModelCreate, ModelUpdate, ModelSpecBase],
) -> int:
    """Largest replica count this deployment could ever run.

    Only for deciding *whether* placement needs validating. The plain
    ``replicas > 0`` gate assumes a zero count means no instances are ever
    placed, which a schedule breaks: ``replicas`` is then just the count for
    right now, and the scheduler raises it later. Scaling to zero outside
    business hours is a headline use case, so a submitted 0 must still get its
    ``gpu_selector`` checked. The validation view uses the submitted
    ``replicas`` when present and the stored count for sparse edits.
    """
    schedule = getattr(model_in, "scaling_schedule", None)
    if not schedule or not schedule.enabled:
        return model_in.replicas
    # An enabled schedule always carries a baseline and at least one rule.
    counts = [model_in.replicas, *(rule.replicas for rule in schedule.rules)]
    if not schedule_sets_floor(model_in.autoscaling_policy, schedule):
        counts.append(schedule.baseline_replicas)
    return max(counts)


def _is_schedule_pause_only_update(
    model_in: Union[ModelCreate, ModelUpdate, ModelSpecBase], stored: Optional[Model]
) -> bool:
    """Allow stopping an unchanged plan even when its placement is unavailable."""
    schedule = model_in.scaling_schedule
    previous = stored.scaling_schedule if stored is not None else None
    if not (
        schedule
        and schedule.enabled
        and schedule.paused
        and previous
        and previous.enabled
    ):
        return False
    if schedule.model_dump(exclude={"paused"}) != previous.model_dump(
        exclude={"paused"}
    ):
        return False
    return _unchanged_model_settings(model_in, stored, {"replicas", "scaling_schedule"})


def _unchanged_model_settings(
    model_in: ModelSpecBase, stored: Model, ignored_fields: Set[str]
) -> bool:
    fields = model_in.model_fields_set - ignored_fields
    if (
        not is_custom_backend(model_in.backend)
        and model_in.image_name
        and model_in.image_name == stored.image_name
        and model_in.backend_version is None
    ):
        # An unchanged image selects the runtime; clearing its unused catalog
        # version does not change the deployment's placement configuration.
        fields.discard("backend_version")
    # A null request-only field such as pd_plan_commit matches its absence in storage.
    return all(
        getattr(model_in, field) == getattr(stored, field, None) for field in fields
    )


def _is_stop_only_update(
    model_in: ModelSpecBase, stored: Optional[Model], effective: ModelSpecBase
) -> bool:
    """Whether the only change is pausing a schedule or scaling manually to zero."""
    if not isinstance(model_in, ModelUpdate) or stored is None:
        return False
    if _schedule_owns_replicas(effective):
        return _is_schedule_pause_only_update(model_in, stored)
    return (
        "replicas" in model_in.model_fields_set
        and model_in.replicas == 0
        and _unchanged_model_settings(model_in, stored, {"replicas"})
    )


def _validate_gpu_selector_conflicts(effective: ModelSpecBase) -> None:
    model_type = getattr(effective, "gpu_type_selector", None)
    model_gpu = getattr(effective, "gpu_selector", None)
    if model_type is not None and model_gpu is not None:
        if model_gpu.gpu_ids:
            raise BadRequestException(
                message="gpu_type_selector cannot be combined with gpu_selector: "
                "manual GPU selection and InstanceType-based sliced GPU selection "
                "are mutually exclusive."
            )
        if model_gpu.label_selector:
            raise BadRequestException(
                message="gpu_type_selector cannot be combined with gpu_selector.label_selector."
            )
    for role in getattr(effective, "roles", None) or []:
        effective_role_type = (
            role.gpu_type_selector if role.gpu_type_selector is not None else model_type
        )
        effective_role_gpu = (
            role.gpu_selector if role.gpu_selector is not None else model_gpu
        )
        if effective_role_type is not None and effective_role_gpu is not None:
            if effective_role_gpu.gpu_ids:
                raise BadRequestException(
                    message=f"Role '{role.name}': gpu_type_selector cannot be combined "
                    "with gpu_selector.gpu_ids."
                )
            if effective_role_gpu.label_selector:
                raise BadRequestException(
                    message=f"Role '{role.name}': gpu_type_selector cannot be combined "
                    "with gpu_selector.label_selector."
                )


async def _sglang_validation_template(
    session, model, family, owner, stopping_only, *, backend_families, pd_plan
):
    """Read launch templates in the deployment owner's scope before validation."""
    if stopping_only or pd_plan is not None or is_image_or_video_model(model):
        return None

    from gpustack.scheduler.evaluator import sglang_launch_template
    from gpustack.validation.pd.common import validation_role_model

    # A catalog read failure leaves the deployment's own command available.
    # Scheduling retries the lookup before choosing a placement.
    try:
        if model.roles:
            return {
                role.name: await sglang_launch_template(
                    session,
                    validation_role_model(model, role.name),
                    role.name,
                    owner_principal_id=owner,
                )
                for role in model.roles
                if not role_takes_no_accelerator(model, role.name)
                and get_backend_family(model, backend_families, role)
                == BackendEnum.SGLANG
            }
        if family == BackendEnum.SGLANG:
            return await sglang_launch_template(
                session, model, None, owner_principal_id=owner
            )
        return None
    except ValueError as exc:
        raise BadRequestException(message=f"Invalid SGLang entrypoint: {exc}") from exc


def _sglang_validation_view(
    model: ModelSpecBase, role, template, pd_plan: Optional[PDDeploymentPlan]
) -> Tuple[ModelSpecBase, List[str]]:
    """Read the launch prefix without substituting an assumed allocation."""
    from gpustack.utils.command import sglang_run_command_args
    from gpustack.validation.pd.effective import role_parameter_rows

    entrypoint = []
    command, env = model.run_command, model.env
    if role and (resolved := saved_pd_role(pd_plan, role.name)):
        # A bound role owns its command and must not inherit a newer catalog.
        entrypoint = resolved.entrypoint
        command, env = resolved.run_command, resolved.env
        model = model.model_copy(
            update={
                "backend_version": resolved.backend_version,
                "image_name": resolved.pull_reference,
                "backend_parameters": role_parameter_rows(resolved.backend_parameters),
            }
        )
        if resolved.image_source == "runner":
            model._frozen_pd_runner_image = resolved.pull_reference
    elif role and isinstance(template, Mapping) and (launch := template.get(role.name)):
        entrypoint = launch.entrypoint_args
        command, env = launch.run_command, launch.render_env
    elif role:
        entrypoint = getattr(model, "_frozen_pd_entrypoints", {}).get(role.name)
    elif template is not None:
        model, args = template.sglang_view(model)
        return model, [*template.entrypoint_args, *args]
    return model, [*(entrypoint or []), *sglang_run_command_args(command, env)]


def _validate_sglang_smg_policy(
    model: ModelSpecBase,
    *,
    backend_family: Optional[str] = None,
    backend_families=None,
    validation_warnings=None,
    stopping_only: bool = False,
    launch_template=None,
    pd_plan: Optional[PDDeploymentPlan] = None,
) -> None:
    from gpustack.utils.model_instance_workers import (
        validate_sglang_smg_policy,
        validate_sglang_dpa_version,
        validate_sglang_diffusion_version,
    )

    from gpustack.validation.pd.common import validation_role_model

    try:
        if stopping_only:
            return
        for role in model.roles or [None]:
            if role and role_takes_no_accelerator(model, role.name):
                continue
            family = (
                get_backend_family(model, backend_families, role)
                if role or not backend_family
                else backend_family
            )
            if family != BackendEnum.SGLANG:
                continue
            effective = validation_role_model(model, role.name) if role else model
            validation = EngineValidation.for_model(effective)
            view = effective
            command_prefix = []
            if is_image_or_video_model(effective):
                validate_sglang_diffusion_version(effective, validation)
            else:
                view, command_prefix = _sglang_validation_view(
                    effective, role, launch_template, pd_plan
                )
                validate_sglang_dpa_version(
                    view,
                    backend_family=family,
                    validation=validation,
                    command_prefix=command_prefix,
                )
            if role is None:
                validate_sglang_smg_policy(
                    view,
                    backend_family=family,
                    command_prefix=command_prefix,
                    validation_warnings=validation.warnings,
                )
            if validation_warnings is not None:
                validation_warnings.extend(
                    f"{role.name}: {msg}" if role else msg
                    for msg in validation.warnings
                )
    except ValueError as exc:
        raise BadRequestException(message=str(exc)) from exc


def _validate_manual_dp_config(
    model_in, stored=None, *, backend_family: Optional[str] = None
) -> bool:
    from gpustack.utils.vllm_topology import manual_dp_enabled
    from gpustack.validation.pd.common import effective_model_spec

    effective = effective_model_spec(model_in, stored)
    family = require_backend_family(get_backend(effective), backend_family)
    enabled = manual_dp_enabled(effective.env)
    role_enabled = any(manual_dp_enabled(role.env) for role in effective.roles or [])
    if (enabled or role_enabled) and (
        family != BackendEnum.VLLM
        or effective.roles
        or effective.disaggregation is not None
    ):
        raise BadRequestException(
            message='GPUSTACK_MANUAL_DP is supported only for ordinary vLLM deployments.'
        )
    return enabled


def _validate_non_model_workload(model: ModelSpecBase) -> None:
    from gpustack.validation.non_model_workload import validate_non_model_workload

    try:
        validate_non_model_workload(model)
    except ValueError as exc:
        raise BadRequestException(message=str(exc)) from exc


def _validate_request_priority_mode(
    model: ModelSpecBase,
    *,
    backend_families: Optional[Mapping[str, str]] = None,
    backend_seeds: Optional[Mapping[Tuple[str, Optional[str]], BackendSeed]] = None,
) -> None:
    """Refuse a ``request_priority_mode`` no engine parameter could put right.

    Judged on the merged deployment, like every other check here, and ahead
    of the custom-backend shortcut: a backend the gateway cannot translate a
    priority for is exactly the case this has to refuse.
    """
    from gpustack.gateway.utils import request_priority_problems

    for problem in request_priority_problems(model, backend_families, backend_seeds):
        raise BadRequestException(message=problem)


async def validate_model_in(
    session: SessionDep,
    model_in: Union[ModelCreate, ModelUpdate, ModelSpecBase],
    *,
    cluster_id: Optional[int] = None,
    stored: Optional[Model] = None,
    owner_principal_id: Any = OWNER_SCOPE_UNSET,
    backend_families: Optional[Mapping[str, str]] = None,
    plan_verified: bool = False,
    for_evaluation: bool = False,
    validation_warnings: Optional[List[str]] = None,
    pd_plan: Optional[object] = None,
    backend_canonicalized_only: bool = False,
) -> Mapping[str, str]:
    from gpustack.validation.pd.common import effective_model_spec

    # `stored` is the row being updated, so a sparse PUT is judged against the
    # merged state rather than against the handful of fields it happened to
    # send. Absent on create, where there is nothing to merge.
    effective = effective_model_spec(model_in, stored)
    # Resolved whatever the caller preloaded: the seeded commands are read
    # in the same scope below.
    owner = pd_catalog_owner(effective, owner_principal_id, stored=stored)
    if backend_families is None:
        backend_families = await load_model_backend_families(
            session, effective, owner, cached=False
        )
    family = get_backend_family(effective, backend_families)
    # Read only where the gateway would: a deployment on OFF has the
    # gateway translate nothing, and nothing is loaded for it.
    mode = getattr(effective, "request_priority_mode", None)
    backend_seeds = (
        await load_model_backend_seeds(session, effective, owner, cached=False)
        if mode in tuple(RequestPriorityModeEnum)
        and mode != RequestPriorityModeEnum.OFF
        else None
    )
    _validate_request_priority_mode(
        effective,
        backend_families=backend_families,
        backend_seeds=backend_seeds,
    )
    _default_distributed_inference(
        model_in,
        effective,
        family,
        stored,
        backend_canonicalized_only=backend_canonicalized_only,
    )
    _validate_non_model_workload(effective)
    generic_custom = is_custom_backend(effective.backend) and family not in (
        BackendEnum.VLLM,
        BackendEnum.SGLANG,
    )
    manual_dp = _validate_manual_dp_config(effective, backend_family=family)
    # API responses use short LoRA names; compare their stored form when
    # deciding whether a request only stops an unchanged deployment.
    if not generic_custom:
        validate_and_normalize_lora_list(model_in)

    from gpustack.validation.volume_mounts import (
        has_configured_volume_mounts,
        validate_deployment_volume_mounts,
    )

    if has_configured_volume_mounts(effective, pd_plan=pd_plan):
        target_cluster_id = (
            cluster_id
            if cluster_id is not None
            else getattr(effective, "cluster_id", None)
        )
        target_cluster = (
            await Cluster.one_by_id(session, target_cluster_id)
            if session is not None and target_cluster_id is not None
            else None
        )
        try:
            validate_deployment_volume_mounts(
                effective,
                cluster=target_cluster,
                require_cluster=session is not None,
                pd_plan=pd_plan,
            )
        except ValueError as exc:
            raise BadRequestException(message=str(exc)) from exc

    # A stricter engine policy must not prevent releasing an existing allocation.
    # A zero-replica edit can still change runtime settings and needs validation.
    stopping_only = _is_stop_only_update(model_in, stored, effective)
    pause_only = stopping_only and _schedule_owns_replicas(effective)
    stopping_existing = (
        stored is not None
        and isinstance(getattr(effective, "disaggregation", None), DisaggregationSpec)
        and (stopping_only or _max_intended_replicas(effective) == 0)
    )
    await validate_pd_config(
        session,
        model_in,
        cluster_id=cluster_id,
        stored=stored,
        owner_principal_id=owner,
        backend_families=backend_families,
        plan_verified=plan_verified,
        pd_plan=pd_plan,
        for_evaluation=for_evaluation,
        skip_runtime_availability=stopping_existing,
        stopping_only=stopping_only,
        validation_warnings=validation_warnings,
    )

    if not pause_only:
        if (
            canonical_builtin_backend_name(family)
            in (
                BackendEnum.VLLM,
                BackendEnum.SGLANG,
                BackendEnum.ASCEND_MINDIE,
            )
            and not stopping_only
        ):
            _validate_lora_sources(effective)
        _validate_gpu_selector_conflicts(effective)
        if effective.gpu_type_selector is not None:
            await validate_gpu_type_selector(session, effective, cluster_id=cluster_id)

    if (
        not stopping_only
        and effective.gpu_selector is not None
        and _max_intended_replicas(effective) > 0
    ):
        await validate_gpu_ids(
            session,
            effective,
            cluster_id=cluster_id,
            stored=stored,
            model_backend=(
                family
                if family in (BackendEnum.VLLM, BackendEnum.SGLANG)
                else effective.backend
            ),
        )

    _validate_sglang_smg_policy(
        effective,
        launch_template=await _sglang_validation_template(
            session,
            effective,
            family,
            owner,
            stopping_only,
            backend_families=backend_families,
            pd_plan=pd_plan,
        ),
        pd_plan=pd_plan,
        backend_family=family,
        backend_families=backend_families,
        validation_warnings=validation_warnings,
        stopping_only=stopping_only,
    )
    if generic_custom:
        logger.info("Skip model validation for custom backend")
        return backend_families

    if family == BackendEnum.VLLM and not manual_dp:
        from gpustack.utils.vllm_topology import validate_managed_lb_parameters

        try:
            validate_managed_lb_parameters(effective.backend_parameters)
        except ValueError as exc:
            raise BadRequestException(message=str(exc)) from exc

    # A custom image carries its own version and is not described by the runner
    # catalog, so there is nothing for backend_version to select.
    if (
        not is_custom_backend(effective.backend)
        and model_in.image_name
        and model_in.backend_version
    ):
        raise BadRequestException(
            message=(
                "Cannot set both a custom image and a backend version. "
                "Clear the backend version to deploy with a custom image."
            )
        )

    _validate_platform_backend_parameters(effective)
    return backend_families


def _validate_platform_backend_parameters(model_in: ModelSpecBase) -> None:
    if model_in.backend_parameters:
        param_gpu_layers = find_last_parameter(
            model_in.backend_parameters, GGUF_GPU_LAYER_ALIASES
        )

        if param_gpu_layers:
            int_param_gpu_layers = safe_int(param_gpu_layers, None)
            # llama.cpp reads -1 as "auto" and -2 as "all".
            if param_gpu_layers not in ("-1", "-2") and (
                not param_gpu_layers.isdigit()
                or int_param_gpu_layers is None
                or int_param_gpu_layers > 999
            ):
                raise BadRequestException(
                    message="Invalid backend parameter --gpu-layers. Please provide -1 (auto), -2 (all), or an integer in the range 0-999 (inclusive)."
                )

            if (
                int_param_gpu_layers == 0
                and model_in.gpu_selector is not None
                and (
                    model_in.gpu_selector.gpu_ids
                    or model_in.gpu_selector.label_selector
                )
            ):
                raise BadRequestException(
                    message="Cannot set --gpu-layers to 0 and select GPUs at the same time. Setting --gpu-layers to 0 means running on CPU only."
                )

        unsupported_params = [
            (
                ["port"],
                (
                    "Setting the port using --port is not supported. Ports are "
                    "automatically allocated by GPUStack."
                ),
            ),
            (
                ["api-key"],
                (
                    "Setting the API key using --api-key is not supported. API keys "
                    "are managed by GPUStack."
                ),
            ),
            (
                ["served-model-name"],
                (
                    "Setting the served model name using --served-model-name is not "
                    "supported. The model name is automatically set from your "
                    "deployment configuration."
                ),
            ),
        ]

        for param_names, error_message in unsupported_params:
            if find_parameter(model_in.backend_parameters, param_names):
                raise BadRequestException(message=error_message)


def _default_distributed_inference(
    model_in: ModelSpecBase,
    effective: ModelSpecBase,
    family: str,
    stored: Optional[Model] = None,
    *,
    backend_canonicalized_only: bool = False,
) -> None:
    field = "distributed_inference_across_workers"
    if field in model_in.model_fields_set:
        if model_in.distributed_inference_across_workers is not None:
            return
    elif stored is not None and (
        backend_canonicalized_only
        or "backend" not in model_in.model_fields_set
        or model_in.backend is None
        or model_in.backend == stored.backend
    ):
        return
    value = family in (BackendEnum.VLLM, BackendEnum.ASCEND_MINDIE, BackendEnum.SGLANG)
    if stored is None:
        object.__setattr__(model_in, "distributed_inference_across_workers", value)
    else:
        model_in.distributed_inference_across_workers = value
        effective.distributed_inference_across_workers = value


def _validate_lora_sources(model: ModelSpecBase) -> None:
    """Require valid adapter sources distinct from the base model."""
    for entry in normalized_lora_list(model):
        try:
            adapter = lora_entry_to_model_source(entry)
        except ValueError as exc:
            raise BadRequestException(message=str(exc)) from exc
        if lora_source_matches_base_model(adapter, model):
            distinct_field = (
                "local path"
                if adapter.source == model.source == SourceEnum.LOCAL_PATH
                else "source"
            )
            raise BadRequestException(
                message=(
                    f"LoRA adapter '{entry.lora_name}' must use a different {distinct_field} "
                    "from the base model."
                )
            )


def validate_and_normalize_lora_list(
    model_in: Union[ModelCreate, ModelUpdate, ModelSpecBase],
) -> None:
    """Normalize each lora_name to the stored "<base>:<short>" form.

    Accepts a bare short name and prepends the base prefix; a correct "<base>:"
    prefix is kept as-is. Rejects wrong prefixes, embedded colons, empty names,
    and duplicates. The API strips the prefix again on the way out (see
    ModelPublic._strip_lora_prefix).
    """
    lora_list = getattr(model_in, "lora_list", None)
    if not lora_list:
        return

    expected_prefix = f"{model_in.name}:"
    seen: set = set()
    for i, item in enumerate(lora_list):
        entry = LoraListEntry.model_validate(item) if isinstance(item, dict) else item
        short_name = (entry.lora_name or "").strip()
        if not short_name:
            raise BadRequestException(
                message="lora_name must not be empty in lora_list."
            )
        if ":" in short_name:
            if not short_name.startswith(expected_prefix):
                raise BadRequestException(
                    message=(
                        f"lora_name '{short_name}' must not contain ':'. Set "
                        f"lora_name to the bare adapter name (e.g. 'my-adapter'); "
                        f"the '{expected_prefix}' prefix is added automatically."
                    )
                )
            short_name = short_name[len(expected_prefix) :]
            if not short_name:
                raise BadRequestException(
                    message=(
                        f"lora_name is missing the suffix after the base model "
                        f"prefix '{expected_prefix}'."
                    )
                )
            if ":" in short_name:
                raise BadRequestException(
                    message=(
                        f"lora_name '{entry.lora_name}' must not contain a nested "
                        f"':' after the base model prefix."
                    )
                )
        entry.lora_name = lora_route_name_for(model_in.name, short_name)
        lora_list[i] = entry
        if short_name in seen:
            raise BadRequestException(
                message=f"Duplicate lora_name '{short_name}' in lora_list."
            )
        seen.add(short_name)


async def validate_gpu_type_selector(
    session: SessionDep,
    model_in: Union[ModelCreate, ModelUpdate, ModelSpecBase],
    *,
    cluster_id: Optional[int] = None,
):
    """Validate a model's ``gpu_type_selector`` against the local projection.

    Reads only the local ``GPUInstanceType`` projection table (synced from the
    operator watch stream); no Kubernetes client calls. Fails closed: anything
    that cannot be verified from the projection is rejected.
    """
    selector = model_in.gpu_type_selector

    gpu_selector = model_in.gpu_selector
    if gpu_selector is not None and gpu_selector.gpu_ids:
        raise BadRequestException(
            message="gpu_type_selector cannot be combined with gpu_selector: "
            "manual GPU selection and InstanceType-based sliced GPU selection "
            "are mutually exclusive."
        )
    if gpu_selector is not None and gpu_selector.label_selector:
        raise BadRequestException(
            message="gpu_type_selector cannot be combined with gpu_selector.label_selector: "
            "GPU label selection and InstanceType-based GPU selection "
            "are mutually exclusive."
        )

    # Narrowed to the slicing and partition modes, and it needs to be.
    #
    # A slice is a fraction of one card the node's device plugin picks at
    # allocation time, so "more than one" has no meaning: the caller cannot say
    # which card the first one landed on. A *whole-card* claim has no such
    # difficulty — the operator's resource model hands out several at once, and
    # the container sees exactly the devices allocated, so an engine told tp=4
    # finds four. Refusing that would refuse something the layer below can do.
    #
    # Note this check does not fire on the common path:
    # `set_model_gpus_per_replica` returns early unless `gpu_selector.gpu_ids`
    # is set, and manual ids are mutually exclusive with `gpu_type_selector`
    # above — so `gpus_per_replica` is `None` for every InstanceType claim.
    # Where it does fire it prevents a claim being accepted and then scheduled
    # onto one card while the engine expected several, which is worse than a
    # refusal. Whole-card multi-card is handled by
    # `InstanceTypeWholeCardSelector`.
    sliced_or_partitioned = (
        (selector.accelerator_sliced_memory_percentage or 0) > 0
        or (selector.accelerator_sliced_cores_percentage or 0) > 0
        or bool(selector.accelerator_partitioned_profile)
    )
    if (
        sliced_or_partitioned
        and gpu_selector is not None
        and gpu_selector.gpus_per_replica is not None
        and gpu_selector.gpus_per_replica > 1
    ):
        raise BadRequestException(
            message="gpus_per_replica must be 1 when a sliced or partitioned "
            "gpu_type_selector is set: one slice is a fraction of one card, so "
            "asking for several has no meaning. Use a whole-card claim (all "
            "slicing percentages zero) for a member that needs several cards."
        )

    memory_pct = selector.accelerator_sliced_memory_percentage
    cores_pct = selector.accelerator_sliced_cores_percentage
    memory_sliced = memory_pct is not None and memory_pct > 0
    cores_sliced = cores_pct is not None and cores_pct > 0
    if (memory_sliced or cores_sliced) and selector.accelerator_partitioned_profile:
        raise BadRequestException(
            message="accelerator_partitioned_profile cannot be combined with "
            "accelerator_sliced_memory_percentage or "
            "accelerator_sliced_cores_percentage: hardware partitioning and "
            "software slicing cannot both apply to one card."
        )

    effective_cluster_id = (
        cluster_id if cluster_id is not None else getattr(model_in, "cluster_id", None)
    )
    if effective_cluster_id is None:
        raise BadRequestException(
            message="A cluster must be specified when gpu_type_selector is set: "
            "the InstanceType projection is scoped per cluster."
        )

    matched_list = await GPUInstanceType.all_by_fields(
        session,
        fields={
            "cluster_id": effective_cluster_id,
            "deleted_at": None,
            "name": selector.type,
        },
    )
    if not matched_list:
        # Keep the two errors distinct: no synced types in the cluster at
        # all vs. this type missing.
        instance_types = await GPUInstanceType.all_by_fields(
            session,
            fields={"cluster_id": effective_cluster_id, "deleted_at": None},
        )
        if not instance_types:
            raise BadRequestException(
                message=f"Cluster {effective_cluster_id} has no synced GPU InstanceTypes: "
                "gpu_type_selector requires a Kubernetes cluster managed by "
                "gpustack-operator."
            )
        raise BadRequestException(
            message=f"GPU InstanceType '{selector.type}' not found in cluster "
            f"{effective_cluster_id}."
        )
    matched = matched_list[0]

    # A cluster also publishes non-accelerated InstanceTypes (a CPU-only pool),
    # and nothing about their name says so. The deploy form filters them out of
    # its GPU Type list, but an API caller can still name one — and it would
    # only fail later at scheduling, reported as a type that "does not report
    # its accelerator memory" rather than as the wrong kind of type.
    if not matched.spec.acceleratable:
        raise BadRequestException(
            message=f"GPU InstanceType '{selector.type}' in cluster "
            f"{effective_cluster_id} is not an accelerator type: "
            "gpu_type_selector requires one backed by GPUs."
        )

    # spec is projected as soon as the InstanceType appears, but status.detail is
    # backfilled by the operator afterwards, so a type can be nameable before its
    # hardware is known. Every mode needs the card's memory to size the claim
    # (a percentage of it, a profile out of it, or the whole card), so without it
    # the model would be accepted here and then never schedule — the fit would
    # report the type as unavailable or as not reporting its memory.
    detail = matched.status.detail if matched.status else None
    if detail is None or not detail.memory:
        raise BadRequestException(
            message=f"GPU InstanceType '{selector.type}' in cluster "
            f"{effective_cluster_id} does not report its accelerator memory yet: "
            "gpustack-operator has not finished backfilling the type. Retry once "
            "the type reports its hardware detail."
        )

    if selector.accelerator_partitioned_profile:
        sliced_detail = detail.sliced_detail
        physical = sliced_detail.physical if sliced_detail else None
        profiles = physical.profiles if physical and physical.profiles else []
        profile_names = {p.name for p in profiles if p.name}
        if selector.accelerator_partitioned_profile not in profile_names:
            raise BadRequestException(
                message=f"Profile '{selector.accelerator_partitioned_profile}' "
                f"is not offered by GPU InstanceType '{selector.type}' in "
                f"cluster {effective_cluster_id}. Available profiles: "
                f"{sorted(profile_names) or 'none'}."
            )


async def validate_gpu_ids(  # noqa: C901
    session: SessionDep,
    model_in: Union[ModelCreate, ModelUpdate, ModelSpecBase],
    *,
    cluster_id: Optional[int] = None,
    stored: Optional[Model] = None,
    model_backend: Optional[str] = None,
):
    effective_cluster_id = (
        cluster_id if cluster_id is not None else getattr(model_in, "cluster_id", None)
    )

    gpu_ids = model_in.gpu_selector.gpu_ids or []

    if (
        not gpu_ids
        and not model_in.gpu_selector.label_selector
        and model_in.gpu_selector.gpus_per_replica is not None
        and getattr(model_in, "gpu_type_selector", None) is None
    ):
        unchanged_stored = (
            stored is not None
            and stored.gpu_selector is not None
            and not stored.gpu_selector.gpu_ids
            and not stored.gpu_selector.label_selector
            and stored.gpu_selector.gpus_per_replica
            == model_in.gpu_selector.gpus_per_replica
        )
        if not unchanged_stored:
            raise BadRequestException(
                message=(
                    "gpu_selector.gpus_per_replica requires gpu_selector.gpu_ids "
                    "or gpu_selector.label_selector. "
                    "Omit gpu_selector for automatic scheduling."
                )
            )

    if gpu_ids and model_in.gpu_selector.gpus_per_replica:
        if len(gpu_ids) < model_in.gpu_selector.gpus_per_replica:
            raise BadRequestException(
                message="The number of selected GPUs must be greater than or equal to gpus_per_replica."
            )

    model_backend = model_backend or model_in.backend

    if model_backend == BackendEnum.VOX_BOX and (
        len(gpu_ids) > 1
        or (
            model_in.gpu_selector.gpus_per_replica is not None
            and model_in.gpu_selector.gpus_per_replica > 1
        )
    ):
        raise BadRequestException(
            message="The vox-box backend is restricted to execution on a single NVIDIA GPU."
        )

    worker_name_set = set()
    for gpu_id in gpu_ids:
        is_valid, matched = parse_gpu_id(gpu_id)
        if not is_valid:
            raise BadRequestException(message=f"Invalid GPU ID: {gpu_id}")

        worker_name = matched.get("worker_name")
        gpu_index = safe_int(matched.get("gpu_index"), -1)
        worker_name_set.add(worker_name)

        if effective_cluster_id is None:
            raise BadRequestException(
                message=f"A cluster context is required for manual GPU selection, but was not provided. Cannot validate worker '{worker_name}'."
            )

        worker = await WorkerService(session).get_by_cluster_id_name(
            effective_cluster_id, worker_name
        )
        if not worker:
            raise BadRequestException(message=f"Worker {worker_name} not found")

        gpu = (
            next(
                (gpu for gpu in worker.status.gpu_devices if gpu.index == gpu_index),
                None,
            )
            if worker.status and worker.status.gpu_devices
            else None
        )
        if gpu:
            validate_gpu(gpu, model_backend=model_backend)

        if model_backend == BackendEnum.VLLM and len(worker_name_set) > 1:
            await validate_distributed_vllm_limit_per_worker(session, model_in, worker)

    if (
        is_custom_backend(model_backend)
        and len(worker_name_set) > 1
        and model_in.replicas == 1
    ):
        raise BadRequestException(
            message="Distributed inference across multiple workers is not supported for custom backends."
        )


def validate_gpu(gpu_device: GPUDeviceStatus, model_backend: str = ""):
    if (
        model_backend == BackendEnum.VOX_BOX
        and gpu_device.vendor != ManufacturerEnum.NVIDIA.value
    ):
        raise BadRequestException(
            "The vox-box backend is supported only on NVIDIA GPUs."
        )

    if (
        model_backend == BackendEnum.ASCEND_MINDIE
        and gpu_device.vendor != ManufacturerEnum.ASCEND.value
    ):
        raise BadRequestException(
            f"Ascend MindIE backend requires Ascend NPUs. Selected {gpu_device.vendor} GPU is not supported."
        )


async def validate_distributed_vllm_limit_per_worker(
    session: AsyncSession, model: Union[ModelCreate, ModelUpdate], worker: Worker
):
    """
    Validate that there is no more than one distributed vLLM instance per worker.
    """
    instances = await ModelInstance.all_by_field(session, "worker_id", worker.id)
    for instance in instances:
        if (
            instance.distributed_servers
            and instance.distributed_servers.subordinate_workers
            and instance.model_name != model.name
        ):
            raise BadRequestException(
                message=f"Each worker can run only one distributed vLLM instance. Worker '{worker.name}' already has '{instance.name}'."
            )


async def assert_cluster_belongs_to_org(
    ctx: TenantContext,
    session: AsyncSession,
    cluster_id: Optional[int],
    owner_principal_id: int,
    cluster: Optional[Cluster] = None,
):
    """Ensure a chosen cluster is visible to the caller and owned by the
    given Org.

    A model runs on infrastructure owned by its Org, so its cluster must
    belong to that Org — otherwise a tenant could target the platform's
    (or another Org's) cluster, stamping a cross-tenant model. A cluster the
    caller can't see is reported as missing (404), so cross-tenant cluster
    ids can't be probed via a 403-vs-404 difference; a visible cluster owned
    by another Org is a 403. With no chosen cluster (``cluster_id is None``),
    this check is skipped; it does not select or assign a default cluster.

    ``cluster`` may be passed pre-fetched to avoid a duplicate lookup.
    """
    if cluster_id is None:
        return
    if cluster is None:
        cluster = await Cluster.one_by_id(session, cluster_id)
    not_found = f"Cluster {cluster_id} not found"
    assert_cluster_visible(ctx, cluster, not_found_message=not_found)
    if cluster.deleted_at is not None:
        raise NotFoundException(message=not_found)
    if cluster.owner_principal_id != owner_principal_id:
        raise ForbiddenException(
            message="The selected cluster does not belong to the current organization."
        )


class _CacheDeclaration(NamedTuple):
    """One extended-KV-cache configuration this deployment will actually run.

    A role-bearing deployment has more than one, because `extended_kv_cache`,
    `backend` and `backend_version` are all per-role overrides and the
    injection resolver reads them through the role's projection
    (`resolve_instance_cache_config`). Judging the Model's values alone would
    check a configuration no member runs.
    """

    role: Optional[str]
    ext: "ExtendedKVCacheConfig"
    backend_family: str
    backend_version: Optional[str]
    warn: bool = False

    @property
    def where(self) -> str:
        """The clause that says which member a refusal is about, empty at the
        model level so a role-less deployment's messages are unchanged."""
        return f" on role '{self.role}'" if self.role else ""


def _cache_declarations(
    model_in,
    *,
    backend_families: Mapping[str, str],
    include_model_defaults: bool = False,
) -> List[_CacheDeclaration]:
    """Every distinct cache configuration `model_in` would deploy.

    The inherit-when-None merge is spelled out rather than taken from
    `role_effective_model`, following the rest of this module: validation runs
    on a `ModelCreate` / `ModelUpdate` / `ModelSpec`, and building a
    `RoleEffectiveModel` out of a request body to read three fields off it is a
    conversion the projection was not written for.

    PD declarations retain their role because Store connector settings
    differ between prefill and decode. Other deployments
    deduplicate identical cache/backend configurations.

    With roles, the model-level cache is only a default inherited by roles
    that leave their cache unset. Include unused model defaults only when
    normalizing submitted fields, not when validating runtime references.
    """
    model_ext = getattr(model_in, "extended_kv_cache", None)
    model_version = get_engine_version(model_in)
    roles = getattr(model_in, "roles", None) or []

    declarations = [
        (
            _CacheDeclaration(
                None,
                model_ext,
                get_backend_family(model_in, backend_families),
                model_version,
                validation_mode(model_in) == "warn",
            )
            if model_ext and (not roles or include_model_defaults)
            else None
        )
    ]
    for role in roles:
        if role.name == RoleNameEnum.KV_CONDUCTOR:
            continue
        if role.name == "router" and role.extended_kv_cache is None:
            # Routers forward requests and do not inherit engine KV caches.
            continue
        ext = (
            role.extended_kv_cache if role.extended_kv_cache is not None else model_ext
        )
        if not ext:
            continue
        declarations.append(
            _CacheDeclaration(
                role.name,
                ext,
                get_backend_family(model_in, backend_families, role),
                get_engine_version(model_in, role),
                validation_mode(model_in, role) == "warn",
            )
        )

    seen = set()
    out: List[_CacheDeclaration] = []
    for declaration in declarations:
        if declaration is None:
            continue
        key = (
            declaration.role if getattr(model_in, "disaggregation", None) else None,
            declaration.ext.model_dump_json(),
            declaration.backend_family,
            declaration.backend_version,
            declaration.warn,
        )
        if key in seen:
            continue
        seen.add(key)
        out.append(declaration)
    return out


def _reject_a_split_cache_pool(declarations: List[_CacheDeclaration]) -> None:
    """Two roles of one deployment may not attach to two different cache
    services.

    The question this answers is whether `extended_kv_cache` is a per-member
    setting or a property of the deployment, and for the *identity of the
    service* it is the latter. A shared cache is one pool that the members
    write into and read out of; naming two makes it two pools, prefill stores a
    prefix into one and decode looks for it in the other, and nothing anywhere
    reports a miss — the requests all succeed, at the hit rate the feature
    exists to raise. That is the failure mode this module refuses on principle.

    Deliberately narrower than symmetry. Whether one side may take a cache while
    the other takes none is a *different* question, and the answer there does
    not depend on this one: this rule needs two roles that are both
    shared-enabled and cannot fire on a one-sided configuration at all.

    On that other question, note which way round the risk actually runs — a
    one-sided configuration is the *safe* one. Cache on prefill alone serves
    normally and the cache does its job. Both sides enabled is the combination
    that kills the decode engine once the pool actually hits, because vLLM's
    `MultiConnector` then runs two async loads per request and only
    deduplicates saves. Nor does NIXL's compatibility hash refuse a one-sided
    pair: what that hash carries is `is_hma_enabled`, which differs between the
    two sides only when the cache connector does not support HMA — a property
    of the `lmcache` build inside the engine image, not of the configuration.
    """
    services = {
        declaration.ext.cache_service_id
        for declaration in declarations
        # `is_shared()` reads the mode, not the id, so a shared declaration may
        # still be missing its `cache_service_id` here -- the misconfiguration
        # the per-declaration check rejects with a 400. Left in, `sorted()`
        # would compare None with an int and turn that into a 500.
        if declaration.role
        and declaration.ext.is_shared()
        and declaration.ext.cache_service_id is not None
    }
    if len(services) < 2:
        return

    raise BadRequestException(
        message=(
            f"The roles of this deployment name different cache services "
            f"({', '.join(str(service) for service in sorted(services))}). A "
            f"shared KV cache is one pool the whole deployment reads and "
            f"writes; two services are two pools, so a prefix stored by one "
            f"role is never found by the other and the only symptom is a cache "
            f"that never hits. Point every role at the same cache service, or "
            f"leave the roles' extended_kv_cache unset so they inherit the "
            f"model's."
        )
    )


async def validate_shared_kv_cache(
    session: AsyncSession,
    model_in: Union[ModelCreate, ModelUpdate],
    owner_principal_id: int,
    effective_cluster_id: Optional[int],
    stored: Optional[Model] = None,
    *,
    backend_families: Optional[Mapping[str, str]] = None,
) -> None:
    """Validate the effective extended-KV-cache configuration of each role.

    "shared" mode attaches the model's inference engine to a CacheService
    row, so the service must exist, belong to the model's Org (a
    cross-tenant id is reported as missing so service ids can't be probed),
    run in the model's cluster (the engine connects over the cluster
    network), and have a provider that knows how to inject connector
    config for the model's backend. "local" mode uses no service, so a
    stray cache_service_id is rejected as a mis-configuration rather than
    silently ignored.

    Each role's override, or its inherited Model default, receives the same
    checks. A role-less deployment uses the Model's configuration directly.
    Unused Model defaults are not runtime references and need no service
    lookup. Checking only the Model's value would accept a configuration under
    `roles[].extended_kv_cache` in every case this function exists to refuse —
    a service id that names nothing, 'local' carrying a service id, 'shared'
    carrying none, a service in another cluster, another tenant's service, a
    provider that cannot configure the backend, an engine version under the
    provider's floor. `validation.pd.roles` also checks the cache's compatibility
    with the deployment's PD mode, including role-level overrides.

    Mutates `model_in` in place: `_drop_local_only_cache_knobs` clears the
    local-cache sizing fields off submitted shared declarations. Inherited
    role cache configurations remain untouched by a sparse update.
    """
    from gpustack.validation.pd.common import effective_model_spec

    effective = effective_model_spec(model_in, stored)
    if backend_families is None:
        backend_families = await load_model_backend_families(
            session, effective, owner_principal_id, cached=False
        )
    declarations = _cache_declarations(effective, backend_families=backend_families)
    _reject_a_split_cache_pool(declarations)
    stopping_only = _is_stop_only_update(model_in, stored, effective)
    for declaration in declarations:
        await _validate_one_cache_declaration(
            session,
            declaration,
            owner_principal_id,
            effective_cluster_id,
            getattr(effective, "disaggregation", None),
            stopping_only=stopping_only,
        )
    _drop_local_only_cache_knobs(
        _cache_declarations(
            model_in, include_model_defaults=True, backend_families=backend_families
        )
    )


def _drop_local_only_cache_knobs(declarations: List[_CacheDeclaration]) -> None:
    """Clear the local-cache sizing knobs off every shared declaration.

    `ram_size` and `ram_ratio` size the cache the *engine process* offloads
    into host memory, and only a "local" cache has one. In "shared" mode the
    cache is a separate service with its own memory, which both worker
    backends say outright by returning before they apply either knob —
    `vllm.py` never passes `cpu_bytes_to_use_per_rank` in shared mode,
    `sglang.py` never passes `--hicache-ratio`.

    Left on the row they are not merely inert. The scheduler books host RAM
    from them (`get_computed_ram_claim`), and `ram_ratio` **defaults to 1.2**,
    so a deployment whose author only ever picked a cache service reserves
    1.2x its VRAM claim of memory that no process will take. On a tight host
    that surplus is enough to leave a group's small router without room while
    both engines fit, and the refusal names the router — the only member whose
    RAM was checked honestly.

    **Cleared rather than refused**, unlike the `cache_service_id`-under-local
    rule above. That one rejects a value only a user can have written; these
    two arrive as a schema default on rows whose author never set them, so
    refusing would make those deployments impossible to update without first
    editing a field they never touched. The RAM accounting does not depend on
    this either way — `get_computed_ram_claim` gates on `is_local()` — so this
    is about not storing a number that means nothing.
    """
    for declaration in declarations:
        ext = declaration.ext
        if not ext or not ext.is_shared():
            continue
        if ext.ram_size is None and ext.ram_ratio is None:
            continue
        logger.debug(
            "Dropping local-cache sizing (ram_size=%s, ram_ratio=%s) from a "
            "shared KV cache declaration%s; the cache service owns that memory.",
            ext.ram_size,
            ext.ram_ratio,
            declaration.where,
        )
        ext.ram_size = None
        ext.ram_ratio = None


def _extract_frameworks_from_raw_statuses(raw_statuses: Sequence[Any]) -> Set[str]:
    frameworks: Set[str] = set()
    for raw_status in raw_statuses:
        if raw_status is None:
            continue
        if isinstance(raw_status, (str, bytes, bytearray)):
            try:
                raw_status = json.loads(raw_status)
            except (TypeError, ValueError):
                continue
        if isinstance(raw_status, dict):
            devices = raw_status.get("gpu_devices") or []
        else:
            devices = getattr(raw_status, "gpu_devices", None) or []
        if not isinstance(devices, list):
            continue
        for device in devices:
            dev_type = (
                device.get("type")
                if isinstance(device, dict)
                else getattr(device, "type", None)
            )
            if dev_type:
                frameworks.add(dev_type)
    return frameworks


async def _cluster_accelerator_frameworks(
    session: AsyncSession, cluster_id: Optional[int]
) -> Set[str]:
    from gpustack.server.cluster_load import (
        resolve_worker_statuses,
        session_dialect_name,
    )

    if session_dialect_name(session) is not None:
        res = await session.exec(
            select(Worker.id, Worker.updated_at)
            .where(Worker.cluster_id == cluster_id, Worker.deleted_at.is_(None))
            .execution_options(autoflush=False)
        )
        light_rows = res.all() if res is not None else []
        statuses_by_id = await resolve_worker_statuses(session, light_rows)
        raw_statuses = [statuses_by_id.get(row[0]) for row in light_rows]
        if len(raw_statuses) > 100:
            return await asyncio.to_thread(
                _extract_frameworks_from_raw_statuses, raw_statuses
            )
        return _extract_frameworks_from_raw_statuses(raw_statuses)

    workers = await Worker.all_by_fields(
        session,
        fields={"cluster_id": cluster_id},
        extra_conditions=[Worker.deleted_at.is_(None)],
    )
    return {
        device.type
        for worker in workers
        for device in (
            worker.status.gpu_devices
            if worker.status and worker.status.gpu_devices
            else []
        )
        if device.type
    }


async def _validate_one_cache_declaration(
    session: AsyncSession,
    declaration: _CacheDeclaration,
    owner_principal_id: int,
    effective_cluster_id: Optional[int],
    disaggregation=None,
    *,
    stopping_only: bool = False,
) -> None:
    ext = declaration.ext
    where = declaration.where
    if not ext or not ext.enabled:
        return

    if ext.is_local():
        if ext.cache_service_id:
            raise BadRequestException(
                message=f"cache_service_id is only valid when mode is 'shared'{where}"
            )
        return

    if not ext.cache_service_id:
        raise BadRequestException(
            message=(
                f"cache_service_id is required when extended KV cache "
                f"mode is 'shared'{where}"
            )
        )

    cache_service = await CacheService.one_by_id(session, ext.cache_service_id)
    if (
        cache_service is None
        or cache_service.deleted_at is not None
        or cache_service.owner_principal_id != owner_principal_id
    ):
        raise NotFoundException(message=f"Cache service not found{where}")

    if (
        effective_cluster_id is not None
        and cache_service.cluster_id != effective_cluster_id
    ):
        raise BadRequestException(
            message=(
                f"The cache service must be in the same cluster as the "
                f"model{where}."
            )
        )

    validate_pd_cache_provider(
        disaggregation, cache_service.provider_name, role=declaration.role
    )

    provider = await get_cache_provider(session, cache_service.provider_name)
    backend = declaration.backend_family
    if provider is None or provider.integration_for(backend) is None:
        raise BadRequestException(
            message=(
                f"Cache service provider '{cache_service.provider_name}' is "
                f"not compatible with backend '{backend}'{where}."
            )
        )

    # Every built-in integration is framework-scoped, so a cluster whose
    # accelerators are all outside the provider's support matrix would
    # pass the framework-less check above and then degrade on every
    # instance. Pre-check against the cluster's actual accelerators;
    # accelerator-less clusters are left to scheduling.
    frameworks = await _cluster_accelerator_frameworks(
        session, cache_service.cluster_id
    )
    if frameworks and not any(
        provider.integration_for(backend, framework) for framework in frameworks
    ):
        raise BadRequestException(
            message=(
                f"Cache service provider '{cache_service.provider_name}' "
                f"has no '{backend}' integration for the cluster's "
                f"accelerators ({', '.join(sorted(frameworks))}){where}."
            )
        )

    # PD engine ranges are advisory for explicit versions so operators can
    # deploy images with their own connector fixes. A standalone deployment
    # can also defer engine version checks without bypassing service admission.
    # A pinned engine version below an integration's declared floor would
    # receive injected args the engine does not accept (e.g.
    # --shutdown-timeout) and fail to start. Reject when the version
    # falls outside every candidate integration's range; unparseable
    # versions fail open, and an unpinned version is resolved at deploy
    # time (the injection resolver re-checks it there).
    engine_version = declaration.backend_version
    if (
        engine_version
        and not disaggregation
        and not declaration.warn
        and not stopping_only
    ):
        candidates = (
            [provider.integration_for(backend, framework) for framework in frameworks]
            if frameworks
            else [provider.integration_for(backend)]
        )
        ranged = [c for c in candidates if c is not None and c.versions]
        if ranged and all(
            version_in_range(engine_version, c.versions) is False for c in ranged
        ):
            ranges = ", ".join(sorted({c.versions for c in ranged}))
            raise BadRequestException(
                message=(
                    f"Backend version {engine_version} is outside the "
                    f"cache provider's supported '{backend}' range "
                    f"({ranges}){where}."
                )
            )


class SpanningRole(BaseModel):
    name: str
    gpus: int


class SpanningPreview(BaseModel):
    """Which members of this draft cannot fit on one machine.

    Empty `roles` means «no, or not knowable», and the caller must treat those
    two the same: everything here is an addition to what a form could already
    say, never a precondition for saying it.
    """

    roles: List[SpanningRole]
    widest_worker_gpus: int


@router.post("/spanning-roles", response_model=SpanningPreview)
async def preview_spanning_roles(
    session: SessionDep, ctx: TenantContextDep, model_in: ModelCreateDraft
):
    """Answer «will a member of this have to occupy more than one machine».

    The deploy form's «at least about X% of requests pair on one host» is a
    FLOOR, and cross-machine members turn it the wrong way round rather than
    merely loosening it: a member too wide for any machine takes whole machines
    (the engine selectors allocate every GPU of every worker they pick), so no
    machine holds both a prefill and a decode and the true figure is exactly
    zero. A note reading «at least 25%» beside a real 0 is worse than no note.

    Asked of the server rather than computed in the form because the width is
    the engine's own arithmetic -- vLLM spells it `--tensor-parallel-size`,
    SGLang `--tp-size`, and both fold in pipeline and data parallelism. A
    second reading of those flags in TypeScript is a second answer to one
    question, and the two would drift.

    Safe to ask mid-typing because it is arithmetic and not a solve: see
    `roles_that_must_span`.
    """
    if model_in.cluster_id is None:
        return SpanningPreview(roles=[], widest_worker_gpus=0)

    target_org_id, cluster = await _resolve_target_org(
        ctx, session, model_in.cluster_id
    )
    # A shared cluster can supply capacity information while the
    # deployment's backend definitions still come from its target Org.
    assert_cluster_visible(
        ctx, cluster or await Cluster.one_by_id(session, model_in.cluster_id)
    )
    definitions = await load_model_backend_definitions(
        session, model_in, target_org_id, cached=False
    )
    backend_definitions = {
        definition.backend_name: definition
        for definition in definitions
        if definition is not None
    }
    backend_families = {
        name: definition.backend_family
        for name, definition in backend_definitions.items()
        if definition.backend_family is not None
    }
    spanning, widest = await roles_that_must_span(
        session,
        model_in,
        backend_families=backend_families,
        backend_definitions=backend_definitions,
        owner_principal_id=target_org_id,
    )
    return SpanningPreview(
        roles=[SpanningRole(name=name, gpus=width) for name, width in spanning],
        widest_worker_gpus=widest,
    )


async def _resolve_target_org(
    ctx: TenantContext, session: AsyncSession, cluster_id: Optional[int]
) -> Tuple[int, Optional[Cluster]]:
    """Resolve the Org a new model lands in, plus the cluster row if it
    had to be fetched on the way.

    Admin in "All" mode (no current principal) inherits the chosen
    cluster's Org, or falls back to the platform Org. The same value
    drives both the uniqueness pre-check and the row stamped on insert;
    resolving it up front keeps them in sync so the pre-check actually
    catches a collision in the Org the model will land in.
    """
    target_org_id = ctx.current_principal_id
    cluster = None
    if target_org_id is None and cluster_id is not None:
        # Admin "All" mode has no principal context; derive the owning Org
        # from the chosen cluster. Returned so the ownership check can
        # reuse it instead of doing a second lookup.
        cluster = await Cluster.one_by_id(session, cluster_id)
        if cluster is None:
            raise NotFoundException(message=f"Cluster {cluster_id} not found")
        target_org_id = cluster.owner_principal_id
    if target_org_id is None:
        target_org_id = platform_principal_id()
    return target_org_id, cluster


async def _assert_route_name_available(
    session: AsyncSession, model_in: ModelCreate, target_org_id: int
) -> None:
    """Reject a route name already taken in the target Org, when one is asked
    for. Separate from the model-name check so a path that already knows the
    model's fate can run just this half, and report it in the same words."""
    if not model_in.enable_model_route:
        return
    existing_route = await ModelRoute.one_by_fields(
        session,
        {"name": model_in.name, "owner_principal_id": target_org_id},
    )
    if existing_route:
        raise AlreadyExistsException(
            message=f"Model route with name '{model_in.name}' already exists."
        )


async def _assert_model_name_available(
    session: AsyncSession, model_in: ModelCreate, target_org_id: int
) -> None:
    """Reject a name already taken in the target Org.

    Only a new model has to clear this; overwriting an existing one collides
    with itself by definition.
    """
    # Model & ModelRoute names are unique within their Org. Two Orgs
    # can each have a "llama3" without colliding.
    existing = await Model.one_by_fields(
        session,
        {"name": model_in.name, "owner_principal_id": target_org_id},
    )
    if existing:
        raise AlreadyExistsException(
            message=f"Model with name '{model_in.name}' already exists."
        )
    await _assert_route_name_available(session, model_in, target_org_id)


async def _assert_model_update_name_available(
    session: AsyncSession, model: Model, model_in: ModelUpdate
) -> None:
    """Reject a rename onto a name another model in the same Org holds.

    Answers with the conflict create gives for a taken model name, before the
    per-Org unique constraint would reject the write at flush.
    """
    if "name" not in model_in.model_fields_set or model_in.name == model.name:
        return
    existing = await Model.one_by_fields(
        session,
        {"name": model_in.name, "owner_principal_id": model.owner_principal_id},
    )
    if existing and existing.id != model.id:
        raise AlreadyExistsException(
            message=f"Model with name '{model_in.name}' already exists."
        )


async def _validate_model_spec(
    session: AsyncSession,
    model_in: ModelCreate,
    target_org_id: int,
    *,
    backend_families: Optional[Mapping[str, str]] = None,
    plan_verified: bool = False,
    for_evaluation: bool = False,
    pd_plan: Optional[object] = None,
) -> List[str]:
    """Validate the spec itself, independent of whether it is new or replaces
    an existing row.

    Mutates ``model_in`` in place: LoRA names are normalized to the stored
    ``<base>:<short>`` form and the scaling-schedule baseline is applied.
    """
    model_in.scaling_schedule = _preserve_scaling_schedule_pause(
        model_in.scaling_schedule, allow_override=True
    )
    validation = {"plan_verified": True} if plan_verified else {}
    if for_evaluation:
        validation["for_evaluation"] = True
    if pd_plan is not None:
        validation["pd_plan"] = pd_plan
    warnings = []
    backend_families = await validate_model_in(
        session,
        model_in,
        owner_principal_id=target_org_id,
        backend_families=backend_families,
        validation_warnings=warnings,
        **validation,
    )
    # Server-side assignment, after validation: validation must see the replica
    # count the caller submitted, not the schedule-driven one.
    apply_scaling_schedule_baseline(model_in)
    await validate_shared_kv_cache(
        session,
        model_in,
        target_org_id,
        model_in.cluster_id,
        backend_families=backend_families,
    )
    return warnings


async def _check_model_create(
    session: AsyncSession,
    ctx: TenantContext,
    model_in: ModelCreate,
    target_org_id: int,
    cluster: Optional[Cluster],
    *,
    plan: Optional[PDDeploymentPlan] = None,
    for_evaluation: bool = False,
) -> List[str]:
    """Run every pre-insert check for a new model without writing anything.

    Mutates ``model_in`` in place, via :func:`_validate_model_spec`.
    """
    # The chosen cluster must exist, be visible to the caller, and be owned
    # by the target Org. In admin "All" mode target_org_id was derived from
    # the cluster, so the ownership check is trivially satisfied and this
    # mainly rejects a missing/deleted or non-visible cluster_id.
    await assert_cluster_belongs_to_org(
        ctx, session, model_in.cluster_id, target_org_id, cluster=cluster
    )
    await _assert_model_name_available(session, model_in, target_org_id)
    validation = {"plan_verified": True, "pd_plan": plan} if plan is not None else {}
    if for_evaluation:
        validation["for_evaluation"] = True
    return await _validate_model_spec(session, model_in, target_org_id, **validation)


async def _persist_model_create(
    session: AsyncSession,
    model_in: ModelCreate,
    target_org_id: int,
    created_by: Optional[int] = None,
    *,
    plan: Optional[PDDeploymentPlan] = None,
) -> Model:
    """Insert the model and, when ``enable_model_route`` is set, its
    route, target, Org grant and LoRA child routes. Never commits, so a
    caller can batch several models into one transaction.
    """
    preserve_validation_preferences(model_in)
    model_in_dict = model_in.model_dump(exclude={"enable_model_route"})

    # Stamp tenant scope. ModelBase has owner_principal_id defaulted to
    # PLATFORM_PRINCIPAL_ID, so `model_dump()` always emits the key —
    # `setdefault` would silently leave it at 1 even when the caller is
    # acting under a different Org. Override directly with the resolved
    # value.
    model_in_dict["owner_principal_id"] = target_org_id

    # Multi-tenant default: a non-platform Org's new model (and the
    # route(s) it spawns) is scoped to that Org via ALLOWED_PRINCIPALS
    # with the owning Org auto-granted below. The Default (platform) Org
    # keeps AUTHED. Caller's explicit ``access_policy`` always wins and
    # then manages its own grants via /principals. ``model_dump`` always
    # emits ``access_policy`` (it has a default), so override directly.
    org_scoped_default = (
        target_org_id is not None
        and target_org_id != platform_principal_id()
        and "access_policy" not in model_in.model_fields_set
    )
    if org_scoped_default:
        model_in_dict["access_policy"] = AccessPolicyEnum.ALLOWED_PRINCIPALS

    # A create that asks for no replicas is a stopped deployment from the start.
    model_in_dict["scaling_status"] = status_after_user_write(
        None,
        previous_replicas=model_in.replicas or 1,
        replicas=model_in.replicas,
        schedule=model_in.scaling_schedule,
        policy=model_in.autoscaling_policy,
    )
    model: Model = await Model.create(session, source=model_in_dict, auto_commit=False)
    # The pre-create evaluation runs on a ModelSpec copy whose meta (this
    # contract included) never reaches the persisted row, and nothing
    # re-evaluates a stored model afterward — so the write path itself
    # publishes the decision-API image-parameter contract, and the Model
    # controller's categories/meta sync carries it onto the route.
    apply_decision_image_input_meta(model)
    if plan is None:
        await append_revision(session, model, 1, created_by)
    else:
        revision = await append_revision(
            session, model, 1, created_by, plan=plan.model_dump(mode="json")
        )
        state = (
            PDRevisionState(target_revision_id=revision.id, execution_id=uuid4().hex)
            if model.replicas > 0
            else PDRevisionState()
        )
        await ModelService(session).update(
            model, {"pd_revision_state": state}, auto_commit=False
        )
    if not model_in.enable_model_route:
        return model
    await _create_primary_route(session, model, grant_owning_org=org_scoped_default)
    await create_lora_model_routes(
        session,
        model,
        access_policy=model.access_policy,
        generic_proxy=model.generic_proxy,
    )
    return model


async def _create_primary_route(
    session: AsyncSession, model: Model, *, grant_owning_org: bool
) -> None:
    """Create the deployment's primary route and its target without committing."""
    model_route = ModelRoute(
        name=model.name,
        description=model.description,
        categories=model.categories,
        generic_proxy=model.generic_proxy,
        created_model_id=model.id,
        access_policy=model.access_policy,
        owner_principal_id=model.owner_principal_id,
    )
    model_route: ModelRoute = await ModelRoute.create(
        session, source=model_route, auto_commit=False
    )
    model_route_target = ModelRouteTarget(
        name=f"{model.name}-deployment",
        route_name=model_route.name,
        generic_proxy=model.generic_proxy,
        model_route=model_route,
        model=model,
        # Policy load-balancing out of the box: with more than one
        # replica the gateway picks among the deployment's instances
        # per request, so the auto-created target carries no split
        # weight (capability scoring decides the instance). Single
        # replica deployments keep the weighted shape — there is
        # nothing to schedule between instances. This default is a
        # creation-time convenience only: scaling an existing deployment
        # across the 1-replica boundary later leaves the stored shape
        # alone, and an explicit edit wins either way.
        weight=0 if (model.replicas or 0) > 1 else 100,
        state=TargetStateEnum.UNAVAILABLE,
    )
    await ModelRouteTarget.create(
        session,
        source=model_route_target,
        auto_commit=False,
    )
    if (model.replicas or 0) > 1:
        from gpustack.routes.plugins import get_route_plugin
        from gpustack.routes.plugins.session_affinity.config import (
            DEFAULT_SESSION_KEYS,
        )

        # The capability defaults for a multi-replica deployment:
        # least-load decides between instances per request, session
        # affinity keeps a conversation on the instance that already has
        # its KV cache. Each entry goes through the plugin's own write
        # path so the default lands exactly as a client's plugins
        # section would.
        capability_defaults = (
            ("least-load", {"enabled": True}),
            (
                "session-affinity",
                {
                    "enabled": True,
                    "sessionKeys": [dict(key) for key in DEFAULT_SESSION_KEYS],
                },
            ),
        )
        for plugin_name, section in capability_defaults:
            plugin = get_route_plugin(plugin_name)
            if plugin is None:
                continue
            # A failing write (e.g. a missing policy table after an
            # incomplete migration) fails the deployment create and rolls
            # the whole transaction back — the same outcome as any other
            # route write failing, and visible in tests rather than
            # silently degrading the route.
            await plugin.on_route_write("create", model_route, section, session)
    if grant_owning_org:
        # Auto-grant the owning Org on the primary route so its
        # members see it out of the box. The route is brand new,
        # so no existence check is needed; LoRA child routes get
        # their own grants inside create_lora_model_routes.
        session.add(
            ModelRoutePrincipalLink(
                route_id=model_route.id,
                principal_id=model.owner_principal_id,
            )
        )


def _set_sglang_router_warning(
    response: Optional[Response], warnings: List[str]
) -> None:
    if response is not None and SGLANG_UNKNOWN_COMMAND_ROUTER in warnings:
        response.headers["Warning"] = f'299 GPUStack "{SGLANG_UNKNOWN_COMMAND_ROUTER}"'


@router.post(
    "",
    response_model=ModelWriteResponse,
)
async def create_model(
    session: SessionDep,
    ctx: TenantContextDep,
    model_in: ModelCreate,
    request: Request = None,
    response: Response = None,
):
    with ManagementAudit(ctx, "model.create", request) as audit:
        require_autoscaling_available(request, model_in)
        if model_in.cluster_id is None:
            # The column is NOT NULL, so an omitted cluster_id would only surface
            # after the insert fails, as a bare 500. The requirement lives on this
            # route rather than the schema because import entries share
            # ModelCreate and resolve their cluster by name during import
            # planning, which can legitimately parse without one.
            raise BadRequestException(
                message="cluster_id is required to create a model"
            )
        target_org_id, cluster = await _resolve_target_org(
            ctx, session, model_in.cluster_id
        )
        audit.bind_tenant(target_org_id)
        # Before anything looks at the cluster: the plan and the hook answer
        # with what they find there.
        await assert_cluster_belongs_to_org(
            ctx, session, model_in.cluster_id, target_org_id, cluster=cluster
        )
        plan = None
        if model_in.pd_plan_commit is not None:
            if (
                getattr(getattr(ctx, "user", None), "kind", None)
                == PrincipalType.SYSTEM
            ):
                raise ForbiddenException(message="Workers cannot commit a PD preview")
            pd_probe = await prepare_pd_plan_probe(
                session,
                model_in,
                owner_principal_id=target_org_id,
                cluster_id=model_in.cluster_id,
            )
            plan = await confirm_pd_plan(
                session,
                model_in,
                await pd_commit_context(session, None),
                owner_principal_id=target_org_id,
                cluster_id=model_in.cluster_id,
                probe=pd_probe,
            )
        plan_options = {"plan": plan} if plan is not None else {}
        # After the plan confirmation, which compares the submitted settings:
        # a hook may complete them with defaults.
        await validate_model_write(request, session, model_in, None)
        warnings = await _check_model_create(
            session, ctx, model_in, target_org_id, cluster, **plan_options
        )
        _set_sglang_router_warning(response, warnings)

        try:
            model = await _persist_model_create(
                session,
                model_in,
                target_org_id,
                getattr(getattr(ctx, "user", None), "id", None),
                **plan_options,
            )
            await session.commit()
            audit.record("committed", resource=model)
            if model_in.enable_model_route:
                await revoke_model_access_cache(session=session)
        except BadRequestException:
            await session.rollback()
            raise
        except Exception as e:
            await session.rollback()
            # Exception messages can contain SQL parameters, including configuration.
            logger.error(
                "Failed to create model: %s\n%s",
                type(e).__name__,
                "".join(traceback.format_tb(e.__traceback__)),
            )
            raise InternalServerErrorException(
                message="Failed to create model"
            ) from None

        return model


async def _models_to_export(
    session: AsyncSession, ctx: TenantContext, export_in: DeploymentExportRequest
) -> List[Model]:
    """The rows an export covers, by id so a re-export is byte-stable.

    With ``ids`` given, every id must resolve to a row the caller can see
    (and match ``cluster_id`` when set); otherwise 404 with no partial
    result, mirroring ``GET /models/{id}`` for cross-tenant ids.

    A document covers one Org: names are unique per Org, so two Orgs' rows
    could collide in one file, and an import lands every entry in one Org.
    """
    conditions = list(tenant_list_conditions(ctx, Model))
    if export_in.ids is not None:
        conditions.append(Model.id.in_(export_in.ids))
    fields = {}
    if export_in.cluster_id is not None:
        fields["cluster_id"] = export_in.cluster_id
    models = list(
        await Model.all_by_fields(session, fields=fields, extra_conditions=conditions)
    )
    if export_in.ids is not None:
        found = {model.id for model in models}
        missing = [str(id) for id in export_in.ids if id not in found]
        if missing:
            raise NotFoundException(message=f"Model not found: {', '.join(missing)}")
    orgs = {model.owner_principal_id for model in models}
    if len(orgs) > 1:
        raise BadRequestException(
            message="the selection spans more than one organization; export "
            "one organization at a time"
        )
    models.sort(key=lambda model: model.id)
    return models


async def _route_backed_model_ids(
    session: AsyncSession, models: List[Model]
) -> Set[int]:
    """Ids among the single-Org export whose primary route still exists."""
    models_by_id = {model.id: model for model in models if model.id is not None}
    if not models_by_id:
        return set()
    routes = await load_model_routes(
        session, list(models_by_id), models[0].owner_principal_id
    )
    return {
        route.created_model_id
        for route in routes
        if is_primary_route(models_by_id[route.created_model_id], route)
    }


async def _cluster_names_by_id(
    session: AsyncSession, models: List[Model]
) -> Dict[int, str]:
    """Names of the clusters ``models`` sit in, by id.

    The document names clusters rather than numbering them, and
    ``Model.cluster`` does not load with the row.
    """
    ids = {model.cluster_id for model in models if model.cluster_id is not None}
    if not ids:
        return {}
    result = await session.exec(
        select(Cluster.id, Cluster.name).where(Cluster.id.in_(list(ids)))
    )
    return {cluster_id: name for cluster_id, name in result.all()}


@router.post("/export")
async def export_models(
    session: SessionDep, ctx: TenantContextDep, export_in: DeploymentExportRequest
):
    """Download deployments as a YAML document (``schemas/deployment_document``).

    POST rather than GET: ``/export`` is a fixed segment inside the ``/{id}``
    namespace, and only a different method keeps it independent of route
    registration order.
    """
    models = await _models_to_export(session, ctx, export_in)
    route_backed_ids = await _route_backed_model_ids(session, models)
    cluster_names = await _cluster_names_by_id(session, models)
    exported_at = datetime.now(timezone.utc)
    content = dump_deployments(models, route_backed_ids, cluster_names, exported_at)
    if len(models) == 1:
        filename = sanitize_filename(f"{models[0].name}.yaml", "deployment.yaml")
    else:
        filename = f"gpustack-deployments-{exported_at:%Y%m%d-%H%M%S}.yaml"
    return Response(
        content=content,
        media_type="application/x-yaml",
        headers=attachment_headers(filename),
    )


class _ImportItem(NamedTuple):
    """One document entry: what would happen to it, and what it acts on."""

    plan: DeploymentPlanEntry
    entry: Optional[ModelCreate]
    """None when the entry did not parse."""
    existing: Optional[Model]
    """The row this entry would replace, if there is one."""
    pd_draft: Optional[ModelCreate] = None


def _apply_replica_override(model_in: ModelCreate, replicas: int) -> None:
    """Use the caller's replica count for this entry.

    Held to the same rules as the deploy form, which lets the count be set
    beside a manual GPU selection and validates the pair afterwards. An
    enabled scaling schedule is the one case where ``replicas`` is not the
    user's to set -- ``apply_scaling_schedule_baseline`` recomputes it from
    the schedule -- so the count lands on ``baseline_replicas``, which is what
    the form's Replicas field edits in that mode too.
    """
    model_in.replicas = replicas
    if _schedule_owns_replicas(model_in):
        model_in.scaling_schedule.baseline_replicas = replicas


def _resolve_scheduled_replicas(model_in: ModelCreate) -> Optional[str]:
    """Settle the count of an entry whose scaling schedule is enabled.

    Validation replaces ``replicas`` with the count the schedule computes from
    ``baseline_replicas``, so a count that reached only ``replicas`` was
    previewed as applied and then dropped (#7806). The count is settled here,
    before the snapshot, from the two fields the document may carry:

    - only ``baseline_replicas``: it is the count, which is what the schedule
      would compute anyway.
    - both, equal: accepted.
    - both, different: reported, because either edit would silently revert the
      other. ``baseline_replicas`` is required while the schedule is enabled,
      so a document cannot keep only ``replicas``.

    Returns the message for a document that names two counts, else None.
    """
    schedule = model_in.scaling_schedule
    if schedule is None or not schedule.enabled:
        return None
    baseline = schedule.baseline_replicas
    # ``replicas`` carries a default, so only the fields the document actually
    # set tell a count apart from an omitted one.
    if "replicas" not in model_in.model_fields_set or baseline is None:
        if baseline is not None:
            model_in.replicas = baseline
        return None
    if baseline != model_in.replicas:
        return (
            f"replicas {model_in.replicas} and scaling_schedule.baseline_replicas "
            f"{baseline} disagree; set them to the same count, or omit replicas"
        )
    return None


def _settle_replica_count(
    model_in: ModelCreate, import_in: DeploymentImportRequest
) -> Optional[str]:
    """Apply the caller's override and the document's own count, in that order.

    Both have to run before the snapshot the diff is taken from: validation
    replaces ``replicas`` afterwards, so anything settled later is previewed
    but never written.

    Returns the message for a document that names two counts, else None.
    """
    if model_in.name in import_in.replica_overrides:
        _apply_replica_override(model_in, import_in.replica_overrides[model_in.name])
    return _resolve_scheduled_replicas(model_in)


async def _overwrite_blockers(
    session: AsyncSession,
    existing: Model,
    model_in: ModelCreate,
    own_routes: List[ModelRoute],
    target_org_id: int,
) -> List[str]:
    """Why this deployment cannot be replaced, if it cannot.

    Overwriting is deliberately narrow, because a document is an easy thing to
    apply by accident: only a deployment that is both meant to be stopped and
    actually stopped.

    ``replicas`` alone is the operator's intent, not the cluster's state --
    instances are torn down asynchronously after a scale to zero, so a
    deployment can read as stopped while it is still serving. Both are
    checked, because the rest of the overwrite path is only safe once nothing
    is running -- dropping this deployment's model routes, and moving it to
    another cluster, both assume there is nothing left to cut off. A move is
    the entry's ``cluster`` to make: instances are only ever placed in the
    cluster the row names at the time they are created, so a stopped
    deployment has nothing to carry over.
    """
    blockers = []
    if existing.replicas > 0:
        blockers.append(
            f"already exists and is running (replicas={existing.replicas}); "
            "stop it before overwriting"
        )
    else:
        live = await ModelInstance.all_by_fields(
            session, {"model_id": existing.id, "deleted_at": None}
        )
        if live:
            blockers.append(
                f"already exists and still has {len(live)} instance(s) "
                "shutting down; wait for them to stop before overwriting"
            )

    if model_in.enable_model_route:
        if not has_primary_route(existing, own_routes):
            try:
                await _assert_route_name_available(session, model_in, target_org_id)
            except AlreadyExistsException as e:
                blockers.append(e.message)
        # Keeping the route still reaps the children the document drops.
        doomed = [route for route, _ in plan_lora_routes(own_routes, model_in).removals]
        detach_before = "removing the adapter(s)"
    else:
        # Disabling it drops every route this deployment owns.
        doomed, detach_before = own_routes, "disabling the route"

    # Deleting these is safe only because this deployment is stopped; another
    # one attached to the same route need not be.
    shared = [route for route in doomed if serves_other_targets(route)]
    # Never disclose platform route names to a deployment's Org.
    if any(route.owner_principal_id != target_org_id for route in shared):
        blockers.append(
            f"a shared platform route still serves this deployment; "
            f"detach it before {detach_before}"
        )
    local = sorted(
        route.name for route in shared if route.owner_principal_id == target_org_id
    )
    if local:
        blockers.append(
            f"model route(s) {', '.join(local)} also target other "
            f"deployments; detach them before {detach_before}"
        )
    return blockers


def _pd_cluster_move_blocker(
    existing: Model, model_in: ModelCreate, planned: bool
) -> Optional[str]:
    """Why a versioned PD deployment cannot move clusters with this entry.

    Its saved plan was resolved against the Workers of its current cluster, so
    a move needs a plan confirmed for the new one, as an edit does. An entry
    that turns PD off carries no plan to confirm.
    """
    if (
        planned
        or model_in.cluster_id == existing.cluster_id
        or existing.pd_revision_state is None
        or model_in.disaggregation is None
    ):
        return None
    return "Preview the PD deployment before changing its cluster."


class _ClusterMaps(NamedTuple):
    """The target Org's clusters, in the shapes the import reads them.

    A name the Org holds twice is left out of ``ids_by_name`` and kept in
    ``ambiguous``: it has to be reported, not picked between.
    """

    ids_by_name: Dict[str, int]
    names_by_id: Dict[int, str]
    ambiguous: Set[str]


async def _org_cluster_maps(session: AsyncSession, target_org_id: int) -> _ClusterMaps:
    """Fetched once for the whole document. A model's cluster must belong to
    its Org, so the Org's own are the whole of what an entry may name -- which
    is what keeps another Org's unreachable from here.
    """
    clusters = await Cluster.all_by_fields(
        session, {"owner_principal_id": target_org_id, "deleted_at": None}
    )
    ids_by_name: Dict[str, List[int]] = {}
    for each in clusters:
        ids_by_name.setdefault(each.name, []).append(each.id)
    return _ClusterMaps(
        ids_by_name={
            name: ids[0] for name, ids in ids_by_name.items() if len(ids) == 1
        },
        names_by_id={each.id: each.name for each in clusters},
        ambiguous={name for name, ids in ids_by_name.items() if len(ids) > 1},
    )


async def _document_org_id(session: AsyncSession, loaded: List[LoadedEntry]) -> int:
    """The Org an import lands in when the caller's context does not say.

    An admin in "All" mode has no principal context, and defaulting to the
    platform Org would land another Org's export in Default on a name match.
    Clusters are owned rows, so the document's ``cluster_name`` values answer
    it; anything but exactly one Org is refused.
    """
    named = sorted({entry.cluster_name for entry in loaded if entry.cluster_name})
    if not named:
        raise BadRequestException(
            message="no organization to import into: choose a target cluster, or "
            'switch to an organization, or name a "cluster_name" in the document'
        )
    clusters = await Cluster.all_by_fields(
        session, {"deleted_at": None}, extra_conditions=[Cluster.name.in_(named)]
    )
    if not clusters:
        raise BadRequestException(
            message=f"no cluster named {', '.join(named)} in this installation; "
            "rename them to clusters that exist here, or choose a target cluster "
            "for the import"
        )
    orgs = {cluster.owner_principal_id for cluster in clusters}
    if len(orgs) > 1:
        raise BadRequestException(
            message="the clusters this document names belong to more than one "
            "organization; import one organization at a time, or choose a target "
            "cluster for the import"
        )
    return orgs.pop()


def _entry_cluster_id(
    entry: LoadedEntry,
    forced_cluster_id: Optional[int],
    existing: Optional[Model],
    clusters: _ClusterMaps,
) -> Tuple[Optional[int], Optional[str]]:
    """Where an entry lands, and what is wrong if nowhere.

    In order: the cluster the request forces, the one the entry names, the one
    the deployment is already in -- the last keeps a document written before
    clusters were recorded working. Either of the first two may disagree with
    the row, and then the overwrite moves the deployment.

    ``clusters`` holds only the target Org's, so a name outside it is as good
    as absent.
    """
    if forced_cluster_id is not None:
        return forced_cluster_id, None
    if entry.cluster_name is not None:
        cluster_id = clusters.ids_by_name.get(entry.cluster_name)
        if cluster_id is not None:
            return cluster_id, None
        if entry.cluster_name in clusters.ambiguous:
            return None, (
                f"more than one cluster is named '{entry.cluster_name}'; rename "
                "them apart, or choose a target cluster for the import"
            )
        return None, (
            f"cluster '{entry.cluster_name}' not found; rename it to a cluster in "
            "this installation, or choose a target cluster for the import"
        )
    if existing is not None:
        return existing.cluster_id, None
    return None, (
        'no cluster; choose a target cluster for the import, or add a "cluster_name" '
        "field to this deployment"
    )


def _record_plan_error(plan: DeploymentPlanEntry, message: str) -> None:
    if message not in plan.errors:
        plan.errors.append(message)


async def _prepare_import_pd_plan(
    session: AsyncSession,
    request: DeploymentImportRequest,
    entry: DeploymentPlanEntry,
    deployment: ModelCreate,
    stored: Optional[Model],
    owner_id: int,
) -> Optional[ModelCreate]:
    if (
        entry.errors
        or not deployment.disaggregation
        or entry.action == DeploymentActionEnum.UNCHANGED
    ):
        return None
    if request.versioned_pd and request.dry_run:
        resolution_input = canonicalize_model_backend_names(deployment)
        if stored is not None:
            # Overwrites replace omitted document fields with their defaults.
            # Mark them on a copy so PD validation cannot inherit stored values.
            resolution_input = resolution_input.model_copy()
            resolution_input.model_fields_set.update(OVERWRITABLE_FIELDS)
        resolve_options = {"stored": stored} if stored is not None else {}
        resolution = await load_pd_deployment_resolution(
            session,
            resolution_input,
            owner_principal_id=owner_id,
            cluster_id=resolution_input.cluster_id,
            **resolve_options,
        )
        entry.pd_preview = resolution
        if resolution.plan is not None:
            from gpustack.validation.volume_mounts import (
                apply_pd_resolution_volume_mount_validation,
            )

            target_cluster = (
                await Cluster.one_by_id(session, resolution_input.cluster_id)
                if resolution_input.cluster_id is not None
                else None
            )
            apply_pd_resolution_volume_mount_validation(
                resolution,
                resolution_input,
                cluster=target_cluster,
                require_cluster=True,
            )
        resolution.can_commit = resolution_can_commit(resolution)
        if resolution.can_commit:
            resolution.commit_context = await pd_commit_context(session, stored)
            resolution.preview_token = prepare_pd_preview_token(
                resolution_input,
                resolution.plan,
                owner_principal_id=owner_id,
                cluster_id=resolution_input.cluster_id,
                model_id=stored.id if stored else None,
                context=resolution.commit_context,
                resolution=resolution,
            )
        if resolution.plan is not None:
            for role in resolution.plan.roles.values():
                role.env = {}
        if not resolution.can_commit:
            entry.errors.extend(reason.message for reason in resolution.reasons)
        return None
    commit = request.pd_plan_commits.get(deployment.name)
    if commit is None:
        if request.versioned_pd:
            entry.errors.append("Confirm the PD plan before importing this deployment.")
        return None
    return deployment.model_copy(deep=True, update={"pd_plan_commit": commit})


async def _entry_write_refusals(
    request: Optional[Request],
    session: AsyncSession,
    model_in: ModelCreate,
    existing: Optional[Model],
    dry_run: bool,
) -> List[str]:
    """A plugin's refusal of one entry, reported beside its other problems."""
    if existing is not None:
        # The document does not carry it and the overwrite keeps it, so the
        # entry has to go with the pool the deployment is in.
        model_in.resource_pool_id = existing.resource_pool_id
    try:
        await validate_model_write(
            request, session, model_in, existing, dry_run=dry_run
        )
    except HTTPException as e:
        if e.status_code >= 500:
            raise
        return [e.message]
    return []


def _prepare_pd_overwrite(
    request: DeploymentImportRequest,
    plan: DeploymentPlanEntry,
    deployment: ModelCreate,
    cluster_name: Optional[str],
) -> ModelCreate:
    """Use canonical engine names only after detecting a real PD overwrite."""
    if not deployment.disaggregation or (
        not request.versioned_pd and deployment.name not in request.pd_plan_commits
    ):
        return deployment
    canonical = canonicalize_model_backend_names(deployment)
    if canonical is not deployment:
        plan.desired = entry_document_form(canonical, cluster_name)
        plan.changes = diff_entries(plan.current, plan.desired)
    return canonical


async def _plan_import(
    session: AsyncSession,
    loaded: List[LoadedEntry],
    import_in: DeploymentImportRequest,
    target_org_id: int,
    clusters: _ClusterMaps,
    request: Optional[Request] = None,
) -> List[_ImportItem]:
    """Work out what importing this document would do, writing nothing.

    Every problem lands on the entry that caused it rather than aborting the
    pass, so one round trip tells the user about all of them at once.

    Rows are looked up scoped to ``target_org_id``, which is the caller's own
    Org (or, for an admin with no principal context, the target cluster's or
    the document's). That is the same boundary ``assert_resource_visible``
    enforces, so an entry can never name its way onto another Org's
    deployment. The cluster maps cover that same Org, so an entry naming
    another Org's cluster simply resolves to nothing.
    """
    items: List[_ImportItem] = []
    for entry in loaded:
        plan = DeploymentPlanEntry(
            index=entry.index,
            name=entry.name,
            errors=list(entry.errors),
            raw=entry.raw,
        )
        # The row this entry acts on, whether or not the entry parsed: an
        # entry that failed to validate still names a deployment, and the one
        # it would have replaced is what the user reads beside it to see what
        # they broke.
        existing = (
            await Model.one_by_fields(
                session, {"name": entry.name, "owner_principal_id": target_org_id}
            )
            if entry.name
            else None
        )
        existing_routes = (
            await _own_model_routes(session, existing) if existing is not None else []
        )
        if existing is not None:
            plan.current = deployment_entry(
                existing,
                has_primary_route(existing, existing_routes),
                clusters.names_by_id.get(existing.cluster_id),
            )

        model_in = entry.entry
        if model_in is None:
            items.append(_ImportItem(plan, None, None))
            continue

        model_in.cluster_id, cluster_error = _entry_cluster_id(
            entry, import_in.cluster_id, existing, clusters
        )
        if cluster_error is not None:
            plan.errors.append(cluster_error)
        preserve_unchanged_import_backends(
            model_in,
            raw_backend=entry.raw_backend,
            raw_role_backends=entry.raw_role_backends,
            stored=existing,
        )

        # Before the snapshot, so an adjusted count shows up in the diff and
        # is what gets written -- the preview and the write read the same
        # request.
        count_error = _settle_replica_count(model_in, import_in)
        if count_error is not None:
            plan.errors.append(count_error)
        backend_families = await load_model_backend_families(
            session, model_in, target_org_id, cached=False
        )
        _default_distributed_inference(
            model_in, model_in, get_backend_family(model_in, backend_families)
        )
        plan.errors.extend(
            await _entry_write_refusals(
                request, session, model_in, existing, import_in.dry_run
            )
        )
        # Snapshot before the checks below normalize LoRA names and the
        # replica count in place: the diff is against what the user wrote.
        preserve_validation_preferences(
            model_in, existing, preserve_omitted_roles=False
        )
        desired = entry_document_form(
            model_in, clusters.names_by_id.get(model_in.cluster_id)
        )
        plan.desired = desired
        if existing is None:
            plan.action = DeploymentActionEnum.CREATE
            # The model name is settled by the lookup above; only the route
            # name is still open.
            try:
                await _assert_route_name_available(session, model_in, target_org_id)
            except AlreadyExistsException as e:
                plan.errors.append(e.message)
        else:
            plan.changes = diff_entries(plan.current, desired)
            # The diff spells a cluster by name, and two of an Org's can share
            # one; only the id says whether the deployment actually moves.
            moves = model_in.cluster_id != existing.cluster_id
            plan.action = (
                DeploymentActionEnum.UPDATE
                if plan.changes or moves
                else DeploymentActionEnum.UNCHANGED
            )
            # Only an entry that would actually be written has to clear these.
            # An unchanged one writes nothing, so holding it to the overwrite
            # rules would reject re-importing an untouched export of a running
            # deployment -- the very thing a backup is for. A cluster that
            # disagrees is never unchanged: ``cluster`` is a document field,
            # so it lands in ``changes`` like any other.
            if plan.action is DeploymentActionEnum.UPDATE:
                model_in = _prepare_pd_overwrite(
                    import_in,
                    plan,
                    model_in,
                    clusters.names_by_id.get(model_in.cluster_id),
                )
                plan.errors.extend(
                    await _overwrite_blockers(
                        session,
                        existing,
                        model_in,
                        existing_routes,
                        target_org_id,
                    )
                )

        pd_draft = await _prepare_import_pd_plan(
            session, import_in, plan, model_in, existing, target_org_id
        )
        if plan.action is DeploymentActionEnum.UPDATE:
            blocker = _pd_cluster_move_blocker(
                existing,
                model_in,
                pd_draft is not None or plan.pd_preview is not None,
            )
            if blocker is not None:
                plan.errors.append(blocker)
        preview_resolved = plan.pd_preview is not None and plan.pd_preview.can_commit
        validation: Dict[str, Any] = (
            {"plan_verified": True} if preview_resolved or pd_draft is not None else {}
        )
        if plan.pd_preview is not None and plan.pd_preview.plan is not None:
            validation["pd_plan"] = plan.pd_preview.plan
        try:
            await _validate_model_spec(
                session,
                model_in,
                target_org_id,
                backend_families=backend_families,
                **validation,
            )
        except (BadRequestException, NotFoundException) as e:
            _record_plan_error(plan, e.message)
        items.append(_ImportItem(plan, model_in, existing, pd_draft))
    return items


@router.post("/import", response_model=DeploymentImportResult)
async def import_models(
    session: SessionDep,
    ctx: TenantContextDep,
    import_in: DeploymentImportRequest,
    request: Request = None,
):
    """Apply a deployment document, or none of it.

    A dry run always answers with the plan — which entries would be created,
    which overwritten and how, which are already as the document describes —
    so the client can show it and ask. Writing is a single transaction.

    A document lands in one Org: the caller's, the forced cluster's, or -- for
    an admin in "All" mode following the file -- the document's own clusters'.
    """
    try:
        loaded = await asyncio.to_thread(load_deployments, import_in.content)
    except ValueError as e:
        raise BadRequestException(message=str(e))

    # Refused as a whole rather than noted per entry: no edit of the document
    # short of removing the feature makes it importable here.
    for item in loaded:
        if item.entry is not None:
            require_autoscaling_available(request, item.entry)

    # A misspelled name would otherwise just not take effect, and the caller
    # would be told a count they never asked for is what will be written.
    unmatched = sorted(
        set(import_in.replica_overrides) - {entry.name for entry in loaded}
    )
    if unmatched:
        raise BadRequestException(
            message="replica_overrides names no deployment in the document: "
            f"{', '.join(unmatched)}"
        )

    if ctx.current_principal_id is None and import_in.cluster_id is None:
        # Nothing in the request says which Org, so the document decides.
        target_org_id = await _document_org_id(session, loaded)
        cluster = None
    else:
        target_org_id, cluster = await _resolve_target_org(
            ctx, session, import_in.cluster_id
        )
        if cluster is None and import_in.cluster_id is not None:
            cluster = await Cluster.one_by_id(session, import_in.cluster_id)
    # Once, up front: a bad cluster is one 404/403, not one error per entry.
    # A request that forces no cluster has nothing to check here; the clusters
    # the entries name are resolved against the Org's own, below.
    await assert_cluster_belongs_to_org(
        ctx, session, import_in.cluster_id, target_org_id, cluster=cluster
    )

    clusters = await _org_cluster_maps(session, target_org_id)
    items = await _plan_import(
        session, loaded, import_in, target_org_id, clusters, request
    )
    plans = [item.plan for item in items]
    valid = not any(plan.errors for plan in plans)
    if import_in.dry_run:
        return DeploymentImportResult(dry_run=True, valid=valid, entries=plans)
    if not valid:
        raise BadRequestException(
            message="\n".join(
                f"{entry_label(plan.index, plan.name)}: {error}"
                for plan in plans
                for error in plan.errors
            )
        )

    # Every unconfirmed overwrite at once, like every other problem the import
    # reports -- not just the first one the write loop happens to reach.
    unconfirmed = [
        f"{entry_label(item.plan.index, item.plan.name)}: already exists; "
        "confirm the overwrite before importing"
        for item in items
        if item.plan.action is DeploymentActionEnum.UPDATE
        and item.plan.name not in import_in.overwrite
    ]
    if unconfirmed:
        raise BadRequestException(message="\n".join(unconfirmed))

    try:
        models = await _persist_deployments(session, items, target_org_id, ctx)
        await session.commit()
    except (BadRequestException, ConflictException):
        await session.rollback()
        raise
    except Exception as e:
        await session.rollback()
        # Only the type: the exception text carries SQLAlchemy's bound
        # parameters, and for this route those include a deployment's `env`.
        logger.error(f"Failed to import deployments: {type(e).__name__}")
        raise InternalServerErrorException(message="Failed to import deployments")

    # After the commit, and outside its try: a cache that fails to clear has
    # not undone the write, and reporting 500 here would tell the caller
    # nothing happened when everything did.
    # An overwrite can create or drop routes either way, so it always
    # invalidates; a plain create only when it asked for a route.
    if any(
        item.plan.action is DeploymentActionEnum.UPDATE
        or (
            item.plan.action is DeploymentActionEnum.CREATE
            and item.entry.enable_model_route
        )
        for item in items
    ):
        await revoke_model_access_cache(session=session)

    return DeploymentImportResult(
        dry_run=False,
        valid=True,
        entries=plans,
        items=[ModelPublic.model_validate(model) for model in models],
    )


async def _persist_model_update(
    session: AsyncSession,
    existing: Model,
    model_in: ModelCreate,
    created_by: Optional[int] = None,
    *,
    plan: Optional[PDDeploymentPlan] = None,
) -> Model:
    """Replace ``existing`` with the entry and settle its routes. Never
    commits.

    A whole replacement, not a merge: the document is the desired state, so a
    field left out of it goes back to its default -- deleting a
    ``gpu_selector`` from the file is how a deployment returns to automatic
    placement. Only the document's own fields are written; see
    ``OVERWRITABLE_FIELDS`` for why that list is a whitelist.

    ``cluster_id`` is written beside them rather than from that list, which
    holds the document's field names: the document says ``cluster``, by name,
    and the route has already resolved it.
    """
    latest = await ensure_baseline(session, existing)
    before = deployment_spec(existing)
    preserve_validation_preferences(model_in, existing, preserve_omitted_roles=False)
    patch = {field: getattr(model_in, field) for field in OVERWRITABLE_FIELDS}
    patch["cluster_id"] = model_in.cluster_id
    patch["scaling_schedule"] = _preserve_scaling_schedule_pause(
        model_in.scaling_schedule, existing
    )
    if (
        patch["scaling_schedule"]
        and patch["scaling_schedule"].paused
        and not schedule_sets_floor(
            patch["autoscaling_policy"], patch["scaling_schedule"]
        )
    ):
        patch["replicas"] = 0
    patch["scaling_status"] = status_after_user_write(
        existing.scaling_status,
        previous_replicas=existing.replicas,
        replicas=patch["replicas"],
        schedule=patch["scaling_schedule"],
        policy=patch["autoscaling_policy"],
    )
    await write_replicas(ModelService(session), existing, ReplicaSource.USER, patch)
    # Same decision-API image contract as the create and PUT paths: an
    # import replaces the deployment's whole desired state, so the
    # contract is republished (or cleared) against the imported row too.
    apply_decision_image_input_meta(existing)
    await assert_model_routes_accept_contract(session, existing)
    options = _updated_plan_options(existing, before, latest, plan, None)
    saved = await record_update(
        session, existing, before, latest, created_by, **options
    )
    # An overwrite only reaches a stopped deployment with no instances left.
    await _settle_pd_revision_state(session, existing, saved, stopped=True)

    own = await _own_model_routes(session, existing)
    if not model_in.enable_model_route:
        # Safe because an overwrite only reaches a stopped deployment, so
        # nothing is being served through these.
        for route in own:
            await delete_deployment_route(session, route)
        return existing
    if not has_primary_route(existing, own):
        await _create_primary_route(
            session,
            existing,
            grant_owning_org=existing.access_policy
            == AccessPolicyEnum.ALLOWED_PRINCIPALS,
        )
    # A rebuilt primary may still have children from the original deployment.
    await reconcile_lora_model_routes(
        session, existing, plan=plan_lora_routes(own, existing)
    )
    return existing


async def _persist_deployments(
    session: AsyncSession,
    items: List[_ImportItem],
    target_org_id: int,
    ctx: TenantContext,
) -> List[Model]:
    """Write every entry without committing, and answer with the row each one
    settled on, in document order.

    Callers must have rejected the plan already if any entry carries errors,
    so every item here has an ``action`` and a parsed ``entry``.

    A LoRA route name conflict only surfaces while the routes are created, so
    it is relabelled here with the entry it belongs to, like every other error
    the import reports.
    """
    pd_probes: Dict[int, PDModelProbe] = {}
    for idx, item in enumerate(items):
        if (
            item.plan.action is not DeploymentActionEnum.UNCHANGED
            and item.pd_draft is not None
        ):
            pd_probes[idx] = await prepare_pd_plan_probe(
                session,
                item.pd_draft,
                owner_principal_id=target_org_id,
                cluster_id=item.pd_draft.cluster_id,
            )
    existing_ids = {
        idx: item.existing.id for idx, item in enumerate(items) if item.existing
    }
    if hasattr(session, "rollback"):
        # End any implicit read transaction opened by _plan_import or pre-lock
        # probes so MySQL REPEATABLE READ begins a fresh MVCC snapshot at
        # lock_model.
        await session.rollback()
    locked = {}
    for model_id in sorted(set(existing_ids.values())):
        locked[model_id] = await lock_model(session, ctx, model_id)
    created_by = getattr(getattr(ctx, "user", None), "id", None)
    models = []
    for idx, item in enumerate(items):
        if idx in existing_ids:
            item = item._replace(existing=locked[existing_ids[idx]])
        label = entry_label(item.plan.index, item.plan.name)
        if item.plan.action is DeploymentActionEnum.UNCHANGED:
            # The document already describes this row. Nothing to write, and
            # so nothing to confirm either.
            models.append(item.existing)
            continue
        try:
            plan_options = {}
            if item.pd_draft is not None:
                probe_options = {"probe": pd_probes[idx]} if idx in pd_probes else {}
                confirmed_plan = await confirm_pd_plan(
                    session,
                    item.pd_draft,
                    await pd_commit_context(session, item.existing, for_update=True),
                    owner_principal_id=target_org_id,
                    cluster_id=item.pd_draft.cluster_id,
                    model_id=item.existing.id if item.existing else None,
                    **probe_options,
                )
                await _revalidate_imported_volume_mounts(
                    session, item.entry, confirmed_plan
                )
                plan_options["plan"] = confirmed_plan
            if item.plan.action is DeploymentActionEnum.UPDATE:
                # Re-checked inside the transaction: the plan was built before
                # it opened, and the gate it enforces -- nothing running -- is
                # the whole reason dropping routes here is safe.
                own_routes = await _own_model_routes(session, item.existing)
                blockers = await _overwrite_blockers(
                    session,
                    item.existing,
                    item.entry,
                    own_routes,
                    target_org_id,
                )
                blocker = _pd_cluster_move_blocker(
                    item.existing, item.entry, "plan" in plan_options
                )
                if blocker is not None:
                    blockers.append(blocker)
                if blockers:
                    raise BadRequestException(message=blockers[0])
                models.append(
                    await _persist_model_update(
                        session, item.existing, item.entry, created_by, **plan_options
                    )
                )
            else:
                models.append(
                    await _persist_model_create(
                        session, item.entry, target_org_id, created_by, **plan_options
                    )
                )
        except BadRequestException as e:
            raise BadRequestException(message=f"{label}: {e.message}")
        except InvalidException as e:
            # The import entry point only lets BadRequestException through
            # as a client error; a contract refusal raised by the update
            # (a decision backend a route cannot serve) is one.
            raise BadRequestException(message=f"{label}: {e.message}")
    return models


async def _prepare_model_update_pd_probe(
    session: AsyncSession,
    ctx: TenantContext,
    model_id: int,
    model_in: ModelUpdate,
) -> Optional[PDModelProbe]:
    if model_in.pd_plan_commit is None:
        return None
    user = getattr(ctx, "user", None)
    if getattr(user, "kind", None) == PrincipalType.SYSTEM:
        return None
    statement = (
        select(Model)
        .where(Model.id == model_id)
        .execution_options(populate_existing=True)
    )
    existing = (await session.exec(statement)).one_or_none()
    assert_resource_visible(ctx, existing, not_found_message="Model not found")
    cluster_id = (
        model_in.cluster_id
        if "cluster_id" in model_in.model_fields_set
        else existing.cluster_id
    )
    await assert_cluster_belongs_to_org(
        ctx, session, cluster_id, existing.owner_principal_id
    )
    if existing.replicas > 0 and cluster_id != existing.cluster_id:
        return None
    from gpustack.validation.pd.common import effective_model_spec

    return await prepare_pd_plan_probe(
        session,
        effective_model_spec(model_in, existing),
        owner_principal_id=existing.owner_principal_id,
        cluster_id=cluster_id,
    )


@router.put(
    "/{id}",
    response_model=ModelWriteResponse,
)
async def update_model(
    session: SessionDep,
    ctx: TenantContextDep,
    id: int,
    model_in: ModelUpdate,
    request: Request = None,
    response: Response = None,
):
    with ManagementAudit(ctx, "model.update", request, id) as audit:
        await prepare_model_update(request, ctx, id, model_in)
        pd_probe = await _prepare_model_update_pd_probe(session, ctx, id, model_in)
        if (
            model_in.pd_plan_commit is not None
            and getattr(getattr(ctx, "user", None), "kind", None)
            != PrincipalType.SYSTEM
            and hasattr(session, "rollback")
        ):
            # End any implicit read transaction opened by the pre-lock probe so
            # MySQL REPEATABLE READ begins a fresh MVCC snapshot at lock_model.
            await session.rollback()
        model = await lock_model(session, ctx, id)
        audit.bind_owner(model)
        _check_configuration(request, model)
        expected = (
            request.headers.get("x-gpustack-expected-updated-at") if request else None
        )
        if expected is not None and (
            not model.updated_at
            or expected.replace("Z", "+00:00") != model.updated_at.isoformat()
        ):
            # Consoles without the code take an unknown text for this conflict,
            # and tell others apart by phrases that must not appear here: see
            # test_console_of_an_earlier_release_knows_the_conflict.
            raise ConflictException(
                message="The deployment has changed since it was opened. "
                "Refresh it and try again.",
                details={"code": "model_updated_at_conflict"},
            )
        options = {"pd_probe": pd_probe} if pd_probe is not None else {}
        if request is not None:
            options["request"] = request
        warnings = []
        if response is not None:
            options["validation_warnings"] = warnings
        updated = await save_model_update(
            session, ctx, model, model_in, audit=audit, **options
        )
        _set_sglang_router_warning(response, warnings)
        return updated


# The words an engine is finally started with. Under a priority mode other
# than OFF these decide whether it schedules by priority, so a change to any
# of them restarts the deployment: the gateway reads the saved words while a
# running instance keeps the old ones, and vLLM refuses a priority it was not
# started for.
_ENGINE_COMMAND_FIELDS = (
    "backend",
    "backend_version",
    "backend_parameters",
    "run_command",
)


def _engine_command_changed(
    before: Dict[str, Any],
    model_in: ModelUpdate,
    *,
    preserve_backend_names: bool = False,
) -> bool:
    """Whether the edit changes what an engine of the deployment is started
    with, at the top level or in any role.

    A disaggregated deployment is entered through its router, which only
    forwards, so each role's own words start its own engine. Roles are
    replaced wholesale by an edit that names them, so a role's field is
    compared however it got there: an override dropped with the rewrite
    changes the engine's command like one edited in place does.

    An empty string and an unset command are the same words to the engine,
    and ``deployment_spec`` normalizes away the empty -- except a role's
    ``backend_parameters``, where the two differ: unset inherits the
    deployment's parameters and an empty list clears them, so a role moving
    from one to the other changes the engine's command too.
    """
    for field in _ENGINE_COMMAND_FIELDS:
        if field not in model_in.model_fields_set:
            continue
        old, new = before.get(field), getattr(model_in, field)
        if field == "backend":
            if old != new and not preserve_backend_names:
                new = canonical_builtin_backend_name(new)
        else:
            old, new = old or None, new or None
        if old != new:
            return True
    if "roles" not in model_in.model_fields_set or model_in.roles is None:
        return False
    stored = {role.get("name"): role for role in before.get("roles") or []}
    for role in model_in.roles:
        prior = stored.get(role.name) or {}
        for field in _ENGINE_COMMAND_FIELDS:
            old, new = prior.get(field), getattr(role, field, None)
            if field == "backend":
                if old != new and not preserve_backend_names:
                    new = canonical_builtin_backend_name(new)
            elif field != "backend_parameters":
                old, new = old or None, new or None
            if old != new:
                return True
    return False


async def _commit_update(session: AsyncSession, model: Model, rested: bool) -> None:
    """Commit an edit. A deployment it starts keeps the replicas that were leaving."""
    resumed = await take_back_withdrawn(session, model, rested)
    await session.commit()
    if resumed:
        await ModelInstanceService(session).invalidate_instances(resumed)


async def save_model_update(
    session: AsyncSession,
    ctx: TenantContext,
    model: Model,
    model_in: ModelUpdate,
    *,
    audit: Optional[ManagementAudit] = None,
    rollback_revision: Optional[ModelRevision] = None,
    restart: bool = False,
    pd_probe: Optional[PDModelProbe] = None,
    validation_warnings: Optional[List[str]] = None,
    request: Optional[Request] = None,
) -> Model:
    """Apply a validated edit and its history atomically; the parent is locked."""
    try:
        user = getattr(ctx, "user", None)
        is_system = getattr(user, "kind", None) == PrincipalType.SYSTEM
        if is_system and model_in.pd_plan_commit is not None:
            raise ForbiddenException(message="Workers cannot commit a PD preview")
        if is_system:
            if model.pd_revision_state is not None:
                # Stopped and legacy deployments have no execution either, and a
                # Worker's whole-object snapshot must not rewrite their spec.
                result = await _save_pd_worker_metadata(session, user, model, model_in)
            else:
                result = await _save_worker_metadata(session, user, model, model_in)
            if audit is not None:
                audit.record("committed", resource=result)
            return result
        require_autoscaling_available(
            request, model_in, None if rollback_revision is not None else model
        )
        confirm_options = {"pd_probe": pd_probe} if pd_probe is not None else {}
        plan = await _confirm_pd_model_update(
            session, ctx, model, model_in, **confirm_options
        )
        # After the plan confirmation, which compares the submitted settings:
        # these replace counts and may complete settings with defaults.
        keep_autoscaled_replicas(request, model_in, model)
        # A new cluster is checked before the hook, which answers with what it
        # finds there.
        same_cluster = model_in.cluster_id == model.cluster_id
        await assert_cluster_belongs_to_org(
            ctx,
            session,
            None if same_cluster else model_in.cluster_id,
            model.owner_principal_id,
        )
        await validate_model_write(request, session, model_in, model)
        latest = None if is_system else await ensure_baseline(session, model)
        before = deployment_spec(model) if latest is not None else None
        # A rollback replays the saved spelling. Worker dispatch uses that
        # exact name, so restart detection and persistence must agree on it.
        preserve_backend_names = rollback_revision is not None
        if before is not None:
            # Keep the gateway's priority translation in sync with the running
            # engines. A mode change or a new command while priority is on can
            # otherwise send a priority to an engine that will refuse it.
            mode = before.get("request_priority_mode")
            mode_changed = (
                "request_priority_mode" in model_in.model_fields_set
                and mode != model_in.request_priority_mode.value
            )
            command_changed = (
                mode != RequestPriorityModeEnum.OFF.value
                and _engine_command_changed(
                    before, model_in, preserve_backend_names=preserve_backend_names
                )
            )
            restart = restart or mode_changed or command_changed
        stopped = model.replicas == 0
        disables_pd = _disables_pd(model, model_in)
        effective_plan = (
            None
            if disables_pd
            else (
                plan
                if plan is not None
                else (
                    rollback_revision.plan
                    if rollback_revision is not None
                    and rollback_revision.plan is not None
                    else (latest.plan if latest is not None else None)
                )
            )
        )
        runtime_options = {
            **(
                {"plan_verified": True, "pd_plan": effective_plan}
                if effective_plan is not None
                else {}
            ),
            **({"preserve_backend_names": True} if preserve_backend_names else {}),
        }
        if validation_warnings is not None:
            runtime_options["validation_warnings"] = validation_warnings
        rested = is_at_rest(model)
        await _apply_model_update(session, ctx, model, model_in, **runtime_options)
        saved = None
        if latest is not None:
            options = _updated_plan_options(
                model, before, latest, plan, rollback_revision
            )
            saved = await record_update(
                session, model, before, latest, getattr(user, "id", None), **options
            )
            enabling_pd = (
                before["disaggregation"] is None
                and saved is not None
                and saved.plan is not None
            )
            await _settle_pd_revision_state(
                session, model, saved, stopped=stopped, enabling_pd=enabling_pd
            )
            if (
                (stopped or enabling_pd)
                and model.replicas > 0
                and saved.plan is not None
                and model.pd_revision_state is not None
                and await _live_instances(session, model)
            ):
                # The previous execution (or plain instances when enabling PD)
                # is still running or stopping. Retire it behind the same stop
                # barrier a restart uses, so the new execution only forms once
                # every old member is gone.
                restart = True
        if restart and saved is not None and model.replicas > 0:
            if saved.plan is None and model.pd_revision_state is not None:
                raise ConflictException(
                    message="The saved PD execution plan is unavailable"
                )
            await _restart_after_save(session, model, saved)
        else:
            await _commit_update(session, model, rested)
        if audit is not None:
            audit.record("committed", resource=model)
    except HTTPException:
        await session.rollback()
        raise
    except Exception as e:
        await session.rollback()
        # Keep stack locations without logging configuration from the exception.
        logger.error(
            "Failed to update model: %s\n%s",
            type(e).__name__,
            "".join(traceback.format_tb(e.__traceback__)),
        )
        raise InternalServerErrorException(message="Failed to update model") from None
    await revoke_model_access_cache(session=session)
    return model


_PD_WORKER_METADATA_LOCKS: "weakref.WeakValueDictionary[int, asyncio.Lock]" = (
    weakref.WeakValueDictionary()
)


def _pd_worker_metadata_lock(model_id: int) -> asyncio.Lock:
    lock = _PD_WORKER_METADATA_LOCKS.get(model_id)
    if lock is None:
        lock = asyncio.Lock()
        _PD_WORKER_METADATA_LOCKS[model_id] = lock
    return lock


def _is_sqlite_session(session: AsyncSession) -> bool:
    bind = getattr(session, "bind", None)
    dialect = getattr(bind, "dialect", None)
    return getattr(dialect, "name", None) == "sqlite"


async def _revalidate_imported_volume_mounts(
    session: AsyncSession,
    entry: ModelCreate,
    pd_plan: PDDeploymentPlan,
) -> None:
    """Revalidate deployment volume mounts against the confirmed PD plan."""
    from gpustack.validation.volume_mounts import (
        has_configured_volume_mounts,
        validate_deployment_volume_mounts,
    )

    if not has_configured_volume_mounts(entry, pd_plan=pd_plan):
        return
    target_cluster = (
        await Cluster.one_by_id(session, entry.cluster_id)
        if entry.cluster_id is not None
        else None
    )
    try:
        validate_deployment_volume_mounts(
            entry,
            cluster=target_cluster,
            require_cluster=True,
            pd_plan=pd_plan,
        )
    except ValueError as exc:
        raise BadRequestException(message=str(exc)) from exc


def _worker_update_matches_backend(model: Model, update: ModelUpdate) -> bool:
    """Return False when a worker snapshot explicitly carries a different backend."""
    if "backend" not in update.model_fields_set:
        return True
    return canonical_builtin_backend_name(
        get_backend(update)
    ) == canonical_builtin_backend_name(get_backend(model))


def _can_backfill_worker_backend_version(model: Model, update: ModelUpdate) -> bool:
    """Allow a worker to backfill an unset backend_version only when the
    deployment still targets the same backend and has no explicit image_name.
    """
    fields_set = update.model_fields_set
    if (
        "backend_version" not in fields_set
        or not update.backend_version
        or model.backend_version
        or model.image_name
    ):
        return False
    return _worker_update_matches_backend(model, update)


async def _save_worker_metadata(
    session: AsyncSession, user, model: Model, update: ModelUpdate
) -> Model:
    """Persist only worker-reported runtime metadata on non-PD models.

    Workers submit whole-object snapshots when reporting ``meta`` or backfilling
    an unset ``backend_version``. Restricting SYSTEM updates to those fields
    prevents stale snapshots from overwriting administrator-controlled config
    such as ``volume_mounts``, ``env``, or ``scaling_schedule``.
    """
    worker = getattr(user, "worker", None)
    if not is_server_token_principal(user) and (
        worker is None
        or getattr(worker, "deleted_at", None) is not None
        or worker.cluster_id != model.cluster_id
    ):
        raise ForbiddenException(
            message="A bound Worker in the model's cluster must report metadata."
        )

    # Reject ownership changes before reducing the snapshot to runtime fields.
    model._assert_immutable_update(
        {name: getattr(update, name) for name in update.model_fields_set}
    )
    if not is_server_token_principal(user):
        members = await ModelInstance.all_by_fields(
            session,
            fields={"model_id": model.id, "deleted_at": None},
        )
        if not any(worker.id in member_worker_ids(member) for member in members):
            raise ForbiddenException(
                message="The Worker has no active instance of this model."
            )
    if not _worker_update_matches_backend(model, update):
        await session.commit()
        return model

    fields_set = update.model_fields_set
    wants_meta = "meta" in fields_set
    wants_version = _can_backfill_worker_backend_version(model, update)
    if not wants_meta and not wants_version:
        await session.commit()
        return model

    model_id = model.id
    async with _pd_worker_metadata_lock(model_id):
        if _is_sqlite_session(session):
            await session.rollback()
            fresh = (
                await session.exec(
                    select(Model)
                    .where(Model.id == model_id)
                    .execution_options(populate_existing=True)
                )
            ).one_or_none()
            if fresh is None:
                raise NotFoundException(message="Model not found")
            model = fresh

        if not _worker_update_matches_backend(model, update):
            await session.commit()
            return model

        updates: Dict[str, Any] = {}
        if wants_meta:
            current_meta = model.meta or {}
            observations = dict(update.meta or {})
            observations.pop(DECISION_IMAGE_INPUT_META_KEY, None)
            metadata = merge_observed_model_meta(
                current_meta,
                observations,
                replace_context_keys=not has_heterogeneous_serving_backends(model),
            )
            if metadata != current_meta:
                updates["meta"] = metadata
        if _can_backfill_worker_backend_version(model, update):
            updates["backend_version"] = update.backend_version

        if updates:
            await ModelService(session).update(model, updates, auto_commit=False)
        await session.commit()
        return model


async def _save_pd_worker_metadata(
    session: AsyncSession, user, model: Model, update: ModelUpdate
) -> Model:
    """Record observations without letting a Worker alter the desired plan."""
    worker = getattr(user, "worker", None)
    state = model.pd_revision_state
    if (
        worker is None
        or getattr(worker, "deleted_at", None) is not None
        or worker.cluster_id != model.cluster_id
    ):
        raise ForbiddenException(
            message="A bound Worker must report its PD model metadata."
        )
    members = await ModelInstance.all_by_fields(
        session,
        fields={"model_id": model.id, "worker_id": worker.id, "deleted_at": None},
    )
    if state.execution_id:
        revisions = {state.target_revision_id, state.running_revision_id} - {None}
        reporting = any(member.pd_revision_id in revisions for member in members)
    else:
        # Without an execution only an unbound legacy generation can serve.
        reporting = any(member.pd_revision_id is None for member in members)
    if not reporting:
        raise ForbiddenException(
            message="The Worker has no member of this PD execution."
        )
    if "meta" in update.model_fields_set:
        model_id = model.id
        async with _pd_worker_metadata_lock(model_id):
            if _is_sqlite_session(session):
                # SQLite ignores SELECT ... FOR UPDATE, so serialize concurrent
                # worker reporters in-process and re-read the latest committed meta.
                await session.rollback()
                fresh = (
                    await session.exec(
                        select(Model)
                        .where(Model.id == model_id)
                        .execution_options(populate_existing=True)
                    )
                ).one_or_none()
                if fresh is None:
                    raise NotFoundException(message="Model not found")
                model = fresh
            current_meta = model.meta or {}
            observations = dict(update.meta or {})
            observations.pop(DECISION_IMAGE_INPUT_META_KEY, None)
            metadata = merge_observed_model_meta(
                current_meta,
                observations,
                replace_context_keys=not has_heterogeneous_serving_backends(model),
            )
            if metadata != current_meta:
                await ModelService(session).update(
                    model, {"meta": metadata}, auto_commit=False
                )
            await session.commit()
            return model
    await session.commit()
    return model


def _disables_pd(model: Model, model_in: ModelUpdate) -> bool:
    """Whether the write turns a PD deployment back into a plain one."""
    from gpustack.validation.pd.common import model_field

    return (
        model.disaggregation is not None or model.pd_revision_state is not None
    ) and model_field(model_in, model, "disaggregation") is None


async def _live_instances(session: AsyncSession, model: Model) -> List[ModelInstance]:
    return list(
        await ModelInstance.all_by_fields(
            session, fields={"model_id": model.id, "deleted_at": None}
        )
    )


async def _settle_pd_revision_state(
    session: AsyncSession,
    model: Model,
    saved: ModelRevision,
    *,
    stopped: bool,
    enabling_pd: bool = False,
) -> None:
    """Bind the deployment's PD revision state to a saved write. Never commits.

    A plain deployment has no PD execution, so turning PD off drops the state
    and with it the generation fence; the controller retires the old members
    as it does for any deployment whose roles changed. Starting a stopped
    deployment (or enabling PD on a running plain deployment) targets the saved
    plan in a new execution.
    """
    current = model.pd_revision_state
    if model.disaggregation is None:
        state = None
    elif saved.plan is None:
        return
    else:
        state = current or PDRevisionState()
        if (stopped or (enabling_pd and current is None)) and model.replicas > 0:
            state = state.model_copy(
                update={"target_revision_id": saved.id, "execution_id": uuid4().hex}
            )
    if state != current:
        await ModelService(session).update(
            model, {"pd_revision_state": state}, auto_commit=False
        )


async def _restart_after_save(
    session: AsyncSession, model: Model, saved: ModelRevision
) -> None:
    """Restart onto a saved revision in the transaction that saved it.

    A PD revision starts a new execution of its plan. A plain deployment only
    retires its instances, as ``POST /restart`` does, and has nothing to
    restart when none are left.
    """
    instances = [
        instance
        for instance in await ModelInstance.all_by_field(
            session, "model_id", model.id, for_update=True, refresh=True
        )
        if instance.deleted_at is None
    ]
    if saved.plan is None and not instances:
        await session.commit()
        return
    if _restart_in_flight(model, instances):
        raise ConflictException(message="A deployment restart is already in progress.")
    fields: Dict[str, Any] = {"restarting_since": datetime.now(timezone.utc)}
    if saved.plan is not None:
        fields["pd_revision_state"] = (
            model.pd_revision_state or PDRevisionState()
        ).model_copy(
            update={"target_revision_id": saved.id, "execution_id": uuid4().hex}
        )
    service = ModelService(session)
    if any(requires_model_instance_stop_barrier(instance) for instance in instances):
        await service.stop_instances(model, instances, fields)
        return
    # Commit the new execution and retire the old ordinary instances together.
    await service.update(model, fields, auto_commit=not instances)
    if instances:
        await ModelInstanceService(session).batch_delete(instances)


async def _confirm_pd_model_update(
    session: AsyncSession,
    ctx: TenantContext,
    model: Model,
    model_in: ModelUpdate,
    *,
    pd_probe: Optional[PDModelProbe] = None,
) -> Optional[PDDeploymentPlan]:
    if model_in.pd_plan_commit is None:
        if (
            "cluster_id" in model_in.model_fields_set
            and model_in.cluster_id != model.cluster_id
            and (
                model.disaggregation is not None or model.pd_revision_state is not None
            )
        ):
            if model.replicas > 0:
                raise ConflictException(
                    message="Stop the PD deployment before changing its cluster."
                )
            if model.pd_revision_state is not None and not _disables_pd(
                model, model_in
            ):
                raise ConflictException(
                    message="Preview the PD deployment before changing its cluster."
                )
        return None
    from gpustack.validation.pd.common import effective_model_spec

    cluster_id = (
        model_in.cluster_id
        if "cluster_id" in model_in.model_fields_set
        else model.cluster_id
    )
    await assert_cluster_belongs_to_org(
        ctx, session, cluster_id, model.owner_principal_id
    )
    if model.replicas > 0 and cluster_id != model.cluster_id:
        raise ConflictException(
            message="Stop the PD deployment before changing its cluster."
        )
    effective = effective_model_spec(model_in, model)
    if effective.distributed_inference_across_workers is None:
        from gpustack.utils.inference_backend import resolve_backend_family_name

        backend = canonical_builtin_backend_name(get_backend(effective))
        family = await resolve_backend_family_name(
            session, backend, model.owner_principal_id, cached=False
        )
        _default_distributed_inference(model_in, effective, family, model)
    confirm_options = {"probe": pd_probe} if pd_probe is not None else {}
    return await confirm_pd_plan(
        session,
        effective,
        await pd_commit_context(session, model, for_update=True),
        owner_principal_id=model.owner_principal_id,
        cluster_id=cluster_id,
        model_id=model.id,
        stored=model,
        **confirm_options,
    )


def _updated_plan_options(
    model: Model,
    before: Dict[str, Any],
    latest: ModelRevision,
    plan: Optional[PDDeploymentPlan],
    rollback_revision: Optional[ModelRevision],
) -> Dict[str, Any]:
    if rollback_revision is not None:
        return {
            "plan": rollback_revision.plan,
            "force_revision": rollback_revision.plan is not None
            and rollback_revision.id != latest.id,
        }
    if plan is not None:
        return {"plan": plan.model_dump(mode="json")}
    if latest.plan is None:
        return {}
    if model.disaggregation is None:
        # Turning PD off saves a plain revision, which no plan applies to.
        return {"plan": None}
    if execution_spec(before) != execution_spec(deployment_spec(model)):
        raise ConflictException(
            message="Preview and confirm the changed PD deployment settings before saving."
        )
    return {"plan": latest.plan}


def _validate_categories_update(model_in: ModelUpdate, stored: Model) -> None:
    """The update-side half of the categories whitelist: an unchanged echo
    of the stored row passes — including legacy free-form values the column
    predating the whitelist can hold, which internal whole-object PUTs
    (workers persisting ``backend_version``, the UI) round-trip on every
    write — while a change is held to ``CategoryEnum`` exactly like create.
    """
    if "categories" not in model_in.model_fields_set:
        return
    if model_in.categories == stored.categories:
        return
    known = {e.value for e in CategoryEnum}
    for category in model_in.categories or []:
        if category not in known:
            raise BadRequestException(message=f"Invalid category: {category}")


def _validate_scaling_schedule_update(model_in: ModelUpdate, stored: Model) -> None:
    """The update-side half of the five-field cron rule: a rule cron the stored
    schedule already holds passes, so whole-object PUTs that echo the stored
    schedule keep working, while a new cron is held to it like create.
    """
    if "scaling_schedule" not in model_in.model_fields_set:
        return
    try:
        assert_five_field_crons(model_in.scaling_schedule, stored.scaling_schedule)
    except ValueError as e:
        raise BadRequestException(message=str(e))


def _canonicalize_update_backends(model: Model, model_in: ModelUpdate) -> bool:
    """Report whether PD normalization alone rewrote the deployment backend."""
    fields_set = model_in.model_fields_set
    if "backend" in fields_set and model_in.backend != model.backend:
        if not (model_in.backend or "").strip():
            raise BadRequestException(
                message="The deployment backend cannot be cleared."
            )
        model_in.backend = canonical_builtin_backend_name(model_in.backend)
    if "roles" in fields_set:
        model_in.roles = canonicalize_changed_role_backends(model_in.roles, model.roles)

    # A replica-only edit can reuse a frozen plan. Rewriting stored engine
    # names then would incorrectly turn scaling into an execution change.
    if model.disaggregation is not None:
        if model_in.pd_plan_commit is None:
            return False
    elif "disaggregation" not in fields_set or model_in.disaggregation is None:
        return False
    caller_set_backend = "backend" in fields_set
    source_backend = model_in.backend if caller_set_backend else model.backend
    canonical_backend = canonical_builtin_backend_name(source_backend)
    backend_canonicalized_only = False
    if canonical_backend != model.backend:
        backend_canonicalized_only = (
            not caller_set_backend or source_backend == model.backend
        )
        model_in.backend = canonical_backend
        model_in.model_fields_set.add("backend")
    source_roles = model_in.roles if "roles" in fields_set else model.roles
    canonical_roles = canonicalize_role_backends(source_roles)
    if canonical_roles != model.roles:
        model_in.roles = canonical_roles
        model_in.model_fields_set.add("roles")
    return backend_canonicalized_only


def _preserve_lora_on_rename(model: Model, model_in: ModelUpdate) -> None:
    """Carry omitted adapters through normalization under the new base name."""
    if (
        "name" in model_in.model_fields_set
        and model_in.name != model.name
        and "lora_list" not in model_in.model_fields_set
        and model.lora_list
    ):
        model_in.lora_list = [
            entry.model_copy(update={"lora_name": entry.lora_name.rsplit(":", 1)[-1]})
            for entry in normalized_lora_list(model)
        ]


async def _apply_model_update(
    session: AsyncSession,
    ctx: TenantContext,
    model: Model,
    model_in: ModelUpdate,
    *,
    preserve_backend_names: bool = False,
    plan_verified: bool = False,
    pd_plan: Optional[object] = None,
    validation_warnings: Optional[List[str]] = None,
) -> Model:
    """Validate and apply configuration, including derived routes, without committing."""
    await _assert_model_update_name_available(session, model, model_in)

    # Block re-pointing a model at another Org's (e.g. the Default org's
    # shared) or a non-visible cluster: its cluster must stay owned by the
    # model's Org.
    await assert_cluster_belongs_to_org(
        ctx, session, model_in.cluster_id, model.owner_principal_id
    )
    _validate_categories_update(model_in, model)
    _validate_scaling_schedule_update(model_in, model)
    _preserve_lora_on_rename(model, model_in)

    # Runtime settings belong to their backend. Validate a backend switch
    # against its replacement settings, while preserving fields explicitly
    # supplied in the request.
    fields_set = model_in.model_fields_set
    canonicalized_pd_backend = (
        not preserve_backend_names and _canonicalize_update_backends(model, model_in)
    )
    backend_switched = (
        "backend" in fields_set
        and model_in.backend is not None
        and canonical_builtin_backend_name(model_in.backend)
        != canonical_builtin_backend_name(model.backend)
    )
    if "backend" not in fields_set:
        object.__setattr__(model_in, "backend", model.backend)
    if backend_switched:
        for field in ("run_command", "image_name", "backend_version"):
            if field not in fields_set:
                setattr(model_in, field, None)
    elif (
        not is_custom_backend(model_in.backend)
        and model.image_name
        and model.backend_version
        and (
            "backend_version" not in fields_set
            or model_in.backend_version == model.backend_version
        )
        and ("image_name" not in fields_set or model_in.image_name)
    ):
        # An image selects the runtime, so an unchanged backend version is
        # unused while the image remains selected.
        model_in.backend_version = None

    # Validate against the merged state: a sparse update carries only the
    # fields being changed. object.__setattr__ keeps backfilled values out of
    # the persisted patch.
    for field in (
        "replicas",
        "gpu_type_selector",
        "gpu_selector",
        "cluster_id",
        "image_name",
        "backend_version",
        "autoscaling_policy",
    ):
        if field not in fields_set:
            object.__setattr__(model_in, field, getattr(model, field))

    # Workers report runtime versions through whole-object PUTs; their stale
    # schedule snapshot must not change an operator's execution state.
    user_kind = getattr(getattr(ctx, "user", None), "kind", None)
    preserve_validation_preferences(
        model_in, model, worker=user_kind == PrincipalType.SYSTEM
    )
    _merge_scaling_schedule_update(
        model_in, model, allow_pause_override=user_kind != PrincipalType.SYSTEM
    )
    validation = {
        "plan_verified": plan_verified,
        "backend_canonicalized_only": canonicalized_pd_backend,
    }
    if pd_plan is not None:
        validation["pd_plan"] = pd_plan
    backend_families = await validate_model_in(
        session,
        model_in,
        stored=model,
        validation_warnings=validation_warnings,
        **validation,
    )
    # Server-side assignment, after validation: validation must see the replica
    # count the caller submitted, not the schedule-driven one.
    # A policy that is turned on or off decides whether the stored schedule sets
    # the count or is only a floor, so the edit concerns the schedule too.
    owner_changes = user_kind != PrincipalType.SYSTEM and (
        schedule_sets_floor(model.autoscaling_policy, model.scaling_schedule)
        != schedule_sets_floor(model_in.autoscaling_policy, model_in.scaling_schedule)
    )
    if owner_changes or "scaling_schedule" in fields_set:
        apply_scaling_schedule_baseline(model_in)
    await validate_shared_kv_cache(
        session,
        model_in,
        model.owner_principal_id,
        model_in.cluster_id or model.cluster_id,
        stored=model,
        backend_families=backend_families,
    )

    model_in.model_fields_set.discard("pd_plan_commit")
    previous_name, previous_loras = model.name, model.lora_list
    if user_kind != PrincipalType.SYSTEM and (
        owner_changes or fields_set & {"replicas", "scaling_schedule"}
    ):
        # Server-owned, so not part of the request; saved with it below.
        model.scaling_status = status_after_user_write(
            model.scaling_status,
            previous_replicas=model.replicas,
            replicas=model_in.replicas,
            schedule=model_in.scaling_schedule,
            policy=model_in.autoscaling_policy,
        )
    await write_replicas(ModelService(session), model, ReplicaSource.USER, model_in)
    if backend_switched and model.meta:
        cleaned_meta = strip_backend_context_meta(model.meta)
        if cleaned_meta != model.meta:
            model.meta = cleaned_meta
    # Same contract as the create path: an update is the one write that can
    # change the deployment's category or serving backend after creation,
    # and existing rows created before the contract existed heal here too
    # (any whole-object PUT republishes it).
    apply_decision_image_input_meta(model)
    # A backend move can turn a route that also targets a typesafe provider
    # into the mixed one target validation forbids; checked here, the one
    # write that can change the declaration after creation.
    await assert_model_routes_accept_contract(session, model)
    if previous_loras != model.lora_list or (
        model.lora_list and previous_name != model.name
    ):
        await reconcile_lora_model_routes(session, model)
    return model


@router.post(
    "/{id}/restart",
    response_model=ModelRestartResult,
    responses={202: {"model": ModelRestartResult}},
)
async def restart_model(
    session: SessionDep,
    ctx: TenantContextDep,
    id: int,
    response: Response = None,
    request: Request = None,
):
    """Restart all instances on the current deployment configuration.

    PD deployments persist parent restart and child drain requests in one
    transaction. Replica convergence retires the old rows only after the
    managed manifests confirm that every old task stopped. Ordinary deployments
    delete their instance records and clean up tasks through Worker events.

    The response acknowledges an accepted managed restart with an empty
    deleted_instances list and a message explaining the pending stop barrier.
    Repeated requests cannot retire replacements while old managed rows still
    carry stop requests. There is no role-specific restart parameter."""
    with ManagementAudit(ctx, "model.restart", request, id) as audit:
        model = await Model.one_by_id(session, id, for_update=True)
        assert_resource_visible(ctx, model, not_found_message="Model not found")
        audit.bind_owner(model)
        if model.deleted_at is not None:
            raise ConflictException(
                message="The model is being deleted; wait for its workloads to stop."
            )

        _check_configuration(request, model)
        target = await model_spec_digest(session, model)
        instances = await ModelInstance.all_by_fields(
            session, fields={"model_id": model.id, "deleted_at": None}
        )

        revision_state = model.pd_revision_state
        if not instances and (revision_state is None or model.replicas == 0):
            audit.record("no_op", resource=model)
            return ModelRestartResult(
                spec_digest=target,
                restarted=False,
                completed=True,
                phase="completed",
                observe_url=f"/v2/models/{id}",
                message="No instances to restart; the model has none running.",
            )

        if _restart_in_flight(model, instances):
            # Tearing down again here would delete the replacements the previous
            # restart just created, and cost the group a second full startup.
            raise ConflictException(
                message="A restart is already in progress for this model: its "
                "members are still being rebuilt. Retry once it is running again."
            )

        failed = [
            instance.name
            for instance in instances
            if instance.state == ModelInstanceStateEnum.ERROR
        ]
        restart_fields = await _restart_fields(session, model)

        if not instances:
            await ModelService(session).update(model, restart_fields)
            audit.record("accepted", resource=model)
            return _accepted_pd_restart(
                response, id, target, "Restart accepted for the saved PD revision."
            )

        if any(
            requires_model_instance_stop_barrier(instance) for instance in instances
        ):
            try:
                await ModelService(session).stop_instances(
                    model, instances, restart_fields
                )
            except HTTPException:
                raise
            except Exception as exc:
                raise InternalServerErrorException(
                    message=f"Failed to restart model: {exc}"
                )
            audit.record("accepted", resource=model)
            return _accepted_pd_restart(
                response,
                id,
                target,
                "Restart accepted; waiting for all old workloads to stop before rebuilding.",
            )

        # No short-circuit on a converged group. Returning `restarted: false`
        # when the members already carry the target digest reads as "converge to
        # the current spec, and a converged group has nothing to converge".
        #
        # That would make the button mean two different things depending on the
        # row. Only a group's members are stamped with a `spec_digest` — a
        # role-less deployment's instances carry None, `{None} != {target}` is
        # always true, and so a plain model would always rebuild while a PD group
        # on its current spec answered with a sentence and did nothing. Same menu
        # entry, same wording, opposite behaviour — and the half that does nothing
        # would be the half whose members are hardest to cycle by hand.
        #
        # Between making both idempotent and making both act, act wins: "restart"
        # is the word on the menu, and the state an operator reaches for it in —
        # a wedged process that is RUNNING as far as the control plane knows — is
        # exactly the one a digest comparison cannot see. `deleted_instances` in
        # the result still reports what was actually torn down, so a caller that
        # cares can tell.
        #
        # No thrash risk: this endpoint is only ever reached by an explicit
        # request. Automatic recovery of a crashed member is the worker's, and it
        # has its own crash-loop brake.

        # Marked before the teardown, not after: if the process dies between the
        # two, a guard left on is recoverable (it lapses) while a guard never set
        # leaves the replacements exposed to the next click.
        restart_state = restart_fields.get("pd_revision_state")
        await ModelService(session).update(model, restart_fields)
        restart_started = model.restarting_since

        try:
            deleted = await ModelInstanceService(session).batch_delete(list(instances))
        except Exception as e:
            # Nothing was torn down, so there are no replacements to protect and no
            # reason to make the operator wait out the lapse. Released explicitly
            # rather than left to expire: the failure they now have to retry is the
            # worst moment to answer the retry with a 409.
            # Rollback expires model attributes and releases the original row lock.
            # A later request may own a different guard by the time we read it again.
            current = await Model.one_by_id(session, id, for_update=True, refresh=True)
            if current is not None and current.restarting_since == restart_started:
                restore_fields: Dict[str, Any] = {"restarting_since": None}
                if (
                    restart_state is not None
                    and current.pd_revision_state == restart_state
                ):
                    restore_fields["pd_revision_state"] = revision_state
                await ModelService(session).update(current, restore_fields)
            if isinstance(e, HTTPException):
                raise
            raise InternalServerErrorException(message=f"Failed to restart model: {e}")

        # Rebuilding is left to replica convergence rather than done here: it is
        # the one place that knows a group forms its GPU roles atomically and holds
        # the router back until they run, and duplicating that here would be a
        # second implementation of the rule that matters most.
        audit.record("accepted", resource=model)
        if response is not None:
            response.status_code = 202
        return ModelRestartResult(
            completed=False,
            phase="restarting",
            observe_url=f"/v2/models/{id}",
            spec_digest=target,
            restarted=True,
            deleted_instances=deleted,
            message=_restart_message(failed),
        )


def _accepted_pd_restart(
    response: Optional[Response], model_id: int, target: str, message: str
) -> ModelRestartResult:
    if response is not None:
        response.status_code = 202
    return ModelRestartResult(
        completed=False,
        phase="restarting",
        observe_url=f"/v2/models/{model_id}",
        spec_digest=target,
        restarted=True,
        message=message,
    )


async def _restart_fields(session: AsyncSession, model: Model) -> Dict[str, Any]:
    fields = {"restarting_since": datetime.now(timezone.utc)}
    revision_state = model.pd_revision_state
    if revision_state is None:
        return fields

    # An explicit restart applies the latest saved revision, so a fix saved
    # after a failed apply replaces the failed target.
    revision = await latest_revision(session, model.id)
    if revision is None:
        raise ConflictException(message="The saved PD revision is unavailable")
    if revision.plan is None:
        raise ConflictException(message="The saved PD execution plan is unavailable")
    fields["pd_revision_state"] = revision_state.model_copy(
        update={"target_revision_id": revision.id, "execution_id": uuid4().hex}
    )
    return fields


def _restart_in_flight(
    model: Model, instances: Optional[List[ModelInstance]] = None
) -> bool:
    """Whether a restart still protects old tasks or their replacements.

    Managed rows with a stop request retain the guard until their stop barrier
    is retired, regardless of elapsed time. After that, replacement startup
    uses the bounded guard until the status controller releases it."""
    since = model.restarting_since
    if since is None:
        return False
    if any(
        get_model_instance_workloads(instance) is not None
        and instance.draining_since is not None
        for instance in instances or []
    ):
        return True
    return restart_guard_active(since)


def restart_guard_active(since: datetime) -> bool:
    """Check the bounded startup guard. Draining workloads also block the write."""
    if since.tzinfo is None:
        since = since.replace(tzinfo=timezone.utc)
    age = (datetime.now(timezone.utc) - since).total_seconds()
    return age < envs.RESTART_IN_FLIGHT_LAPSE_SECONDS


def _restart_message(failed: List[str]) -> str:
    """Say whether a member was in error, because that leads to a different
    next step: a spec change is expected to fix itself, while a failed member
    usually means the reason it failed is still there."""
    if failed:
        return (
            f"Instances retired, including {len(failed)} in error "
            f"({', '.join(sorted(failed))}); the group will re-form on the "
            "current configuration. A member that failed for a reason still "
            "present will fail again — check its log before retrying."
        )
    return "Instances retired; the group will re-form on the current configuration."


@router.delete(
    "/{id}",
    response_model=None,
    responses={202: {"description": "Cleanup is pending"}},
)
async def delete_model(
    session: SessionDep,
    ctx: TenantContextDep,
    id: int,
    response: Response = None,
    request: Request = None,
) -> None:
    with ManagementAudit(ctx, "model.delete", request, id) as audit:
        model = await Model.one_by_id(
            session,
            id,
            for_update=True,
            options=[
                selectinload(Model.instances),
                selectinload(Model.model_route_targets),
            ],
        )
        assert_resource_visible(ctx, model, not_found_message="Model not found")
        audit.bind_owner(model)

        _check_configuration(request, model)
        try:
            completed = await ModelService(session).delete(model)
        except HTTPException:
            raise
        except Exception as e:
            raise InternalServerErrorException(message=f"Failed to delete model: {e}")
        audit.record("committed" if completed else "accepted")
        if response is not None and not completed:
            response.status_code = 202
