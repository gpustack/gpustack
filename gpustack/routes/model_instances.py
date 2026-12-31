import asyncio
import json
import sys
from contextlib import aclosing, suppress
from typing import AsyncIterator, Dict, List, Optional, Sequence, Tuple
import aiohttp
from fastapi import APIRouter, Request, Response, HTTPException
from pydantic import ValidationError
from sqlalchemy import Text, and_, cast, or_
from sqlmodel import col, select
from starlette.datastructures import Headers
from fastapi.responses import (
    StreamingResponse,
    RedirectResponse,
)
from urllib.parse import urlencode

from gpustack.api.streaming import tenant_streaming
from gpustack.api.responses import StreamingResponseWithStatusCode
from gpustack import envs
from gpustack.server.services import ModelInstanceService
from gpustack.server.controllers import model_members_stale
from gpustack.server.pd.runtime import (
    bound_member_may_launch,
    load_pd_execution_model,
)
from gpustack.server.model_revisions import model_revision_by_id
from gpustack.server.worker_request import (
    build_log_stream_timeout,
    classify_log_connection_error,
    format_log_stream_exception,
    get_worker_http_clients,
    raise_for_log_tunnel_disconnect,
    request_to_worker,
    stream_to_worker,
)
from gpustack.utils.name import is_router_recovery_workload_name
from gpustack.utils.motor_kv_conductor import KV_CONDUCTOR_ROLE
from gpustack.worker.logs import (
    LOG_RESTART_HEADER,
    LogOptionsDep,
    LogRestartCount,
    log_round_unavailable,
    select_log_restart,
)
from gpustack.api.exceptions import (
    HTTPException as APIHTTPException,
    BadRequestException,
    ConflictException,
    ErrorResponse,
    ForbiddenException,
    InternalServerErrorException,
    InvalidException,
    NotFoundException,
    PreconditionFailedException,
)
from gpustack.scheduler.pd_artifact_platform import worker_for_bound_engine
from gpustack.schemas.workers import PD_CONFIGURED_KV_CONDUCTOR, Worker
from gpustack.schemas.model_revisions import PDExecutionConfig
from gpustack.schemas.clusters import Cluster
from gpustack.schemas.common import DatabaseId, MAX_DATABASE_ID, Pagination
from gpustack.schemas.inference_backend import is_built_in_backend
from gpustack.api.auth import is_server_token_principal
from gpustack.api.tenant import (
    TenantContext,
    assert_resource_visible,
    tenant_list_conditions,
)
from gpustack.server.db import async_session
from gpustack.server.deps import ListParamsDep, SessionDep, TenantContextDep
from gpustack.server.bus import Event
from gpustack.schemas.models import (
    EVICTION_REFUSED,
    STOP_OBSTACLES,
    BackendEnum,
    DistributedServers,
    Model,
    ModelInstance,
    ModelInstanceCreate,
    ModelInstanceLogOptions,
    ModelInstanceLogWorkerOption,
    ModelInstancePublic,
    ModelInstanceMemberReport,
    ModelInstanceStopReport,
    ModelInstanceWorkload,
    ModelInstanceWorkloadStateEnum,
    member_worker_ids,
    ModelInstanceUpdate,
    ModelInstancesPublic,
    ModelInstanceStateEnum,
    RoleNameEnum,
    RouterCPURejection,
    ServeLogOptionsResponse,
    frozen_backend_family,
    get_backend,
    instance_gpu_type_selector,
    role_effective_model,
    require_backend_family,
)
from gpustack.schemas.model_files import ModelFileStateEnum
from gpustack.schemas.principals import PrincipalType
from gpustack.config.config import get_global_config
from gpustack.utils.grafana import (
    model_dashboard_scope_params,
    resolve_grafana_base_url,
    resolve_server_base_url,
)
from gpustack.utils.export_limits import attachment_headers, sanitize_filename
from gpustack.utils.inference_backend import (
    resolve_backend_family_name,
)
from gpustack.utils.tabular_export import stream_zip
from gpustack.utils.vllm_topology import (
    model_executor_backend,
    vllm_lb_mode,
    managed_lb_parallelism,
    external_lb_fragments,
)
from gpustack.utils.model_instance_workers import (
    INFERENCE_HEALTH_CHECK_FAILED_MESSAGE,
    SMG_SERVER_UPGRADE_MESSAGE,
    distributed_servers_worker_ids,
    get_model_instance_worker_match,
    get_model_instance_workloads,
    inference_proxy_unavailable,
    managed_worker_observed_ready,
    model_instance_assigned_worker_ids,
    workload_topology,
    model_instance_legacy_stop,
    model_instance_metrics_source_inventory,
    requires_group_recovery,
    requires_group_recovery_for_model,
    calculate_group_recovery_policy,
    has_group_recovery_layout,
    router_cpu_rejection,
    router_cpu_rejection_message,
)

router = APIRouter()


def _require_launch_binding(model: Model, instance: ModelInstance) -> None:
    if getattr(instance, "pd_revision_id", None) is not None and not (
        bound_member_may_launch(model, instance)
    ):
        raise ConflictException(
            message="The deployment configuration changed before launch"
        )


async def _launch_model(session, instance):
    model = await Model.one_by_id(session, instance.model_id, refresh=True)
    if model is None:
        raise ConflictException(message="Model configuration is unavailable")
    _require_launch_binding(model, instance)
    return model


async def _strip_private_snapshot_changes(event: Event) -> None:
    event.changed_fields = {
        name: values
        for name, values in event.changed_fields.items()
        if name not in {"model_config_snapshot", "adapter_state"}
    }


# Safe to share across concurrent authorized subscribers: pure key stripping
# with no caller, role, or tenant dependence.
_strip_private_snapshot_changes._cacheable = True


async def _is_vllm_ray_subordinate(session, model_instance: ModelInstance) -> bool:
    """Resolve the legacy subordinate's executor in the stored model's scope."""
    role = getattr(model_instance, 'role', None)
    backend = model_instance.backend
    if (
        not backend
        or role == 'router'
        or get_model_instance_workloads(model_instance) is not None
    ):
        return False
    executor = getattr(
        model_instance.distributed_servers, 'vllm_executor_backend', None
    )
    if executor is not None:
        return executor == 'ray'
    model = model_instance.model
    if model is None:
        return backend == BackendEnum.VLLM
    effective = role_effective_model(model, role)
    if get_backend(effective) != backend:
        return False
    family = await resolve_backend_family_name(
        session, backend, model.owner_principal_id, cached=False
    )
    return (
        family == BackendEnum.VLLM
        and model_executor_backend(effective, role=role) == 'ray'
    )


def _default_display_name(
    model_instance: ModelInstance, is_main_worker: bool, *, ray_subordinate: bool
) -> str:
    """Resolve the UI display name for the internal 'default' container."""
    backend = model_instance.backend
    backend_name = backend.value if hasattr(backend, "value") else backend
    if is_main_worker:
        return backend_name or "default"
    if ray_subordinate:
        return "ray-worker"
    # Generic subordinate: "sub-<backend>" or just "subordinate".
    return f"sub-{backend_name}" if backend_name else "subordinate"


async def _assigned_model_instance_ids(
    session,
    assigned_worker_id: int,
    fields: Dict[str, object],
    extra_conditions: List,
) -> List[int]:
    """Resolve model instance IDs assigned to ``assigned_worker_id`` across DB dialects.

    Uses a dialect-safe SQL prefilter (primary ``worker_id`` or non-null
    ``distributed_servers`` JSON containing the worker ID digits) followed by
    exact Python membership verification over subordinate and managed workloads.
    """
    prefilter = or_(
        col(ModelInstance.worker_id) == assigned_worker_id,
        and_(
            col(ModelInstance.distributed_servers).isnot(None),
            cast(ModelInstance.distributed_servers, Text).contains(
                str(assigned_worker_id), autoescape=True
            ),
        ),
    )
    candidate_stmt = select(
        ModelInstance.id,
        ModelInstance.worker_id,
        ModelInstance.distributed_servers,
    ).where(*extra_conditions, prefilter)
    for key, value in fields.items():
        candidate_stmt = candidate_stmt.where(col(getattr(ModelInstance, key)) == value)
    candidates = (await session.exec(candidate_stmt)).all()
    return [
        row_id
        for row_id, row_worker_id, row_servers in candidates
        if row_worker_id == assigned_worker_id
        or assigned_worker_id in distributed_servers_worker_ids(row_servers)
    ]


@router.get("", response_model=ModelInstancesPublic)
async def get_model_instances(
    ctx: TenantContextDep,
    params: ListParamsDep,
    id: Optional[DatabaseId] = None,
    model_id: Optional[DatabaseId] = None,
    worker_id: Optional[DatabaseId] = None,
    assigned_worker_id: Optional[DatabaseId] = None,
    cluster_id: Optional[DatabaseId] = None,
    state: Optional[str] = None,
    search: Optional[str] = None,
):
    fields = {}
    search = search.strip() if search else None
    fuzzy_fields = {"name": search} if search else {}
    if id:
        fields["id"] = id

    if model_id:
        fields["model_id"] = model_id

    if worker_id:
        fields["worker_id"] = worker_id

    if cluster_id:
        fields["cluster_id"] = cluster_id

    if state:
        fields["state"] = state

    if params.watch:
        stream_kwargs: Dict[str, object] = {
            "fields": fields,
            "fuzzy_fields": fuzzy_fields,
            "event_transform": _strip_private_snapshot_changes,
        }
        if assigned_worker_id is not None:
            target_worker_id = assigned_worker_id
            stream_kwargs["filter_func"] = (
                lambda row: target_worker_id in model_instance_assigned_worker_ids(row)
            )
            stream_kwargs["route_key"] = ("assigned_worker_id", target_worker_id)
            stream_kwargs["send_delete_for_previously_delivered"] = True
            stream_kwargs["send_delete_on_unmatch"] = True
        return StreamingResponse(
            tenant_streaming(
                ModelInstance,
                ctx,
                **stream_kwargs,
            ),
            media_type="text/event-stream",
        )

    async with async_session() as session:
        extra_conditions = tenant_list_conditions(ctx, ModelInstance)
        if assigned_worker_id is not None:
            matched_ids = await _assigned_model_instance_ids(
                session, assigned_worker_id, fields, extra_conditions
            )
            if not matched_ids:
                return ModelInstancesPublic(
                    items=[],
                    pagination=Pagination(
                        page=params.page,
                        perPage=params.perPage,
                        total=0,
                        totalPage=0,
                    ),
                )
            extra_conditions = [
                *extra_conditions,
                col(ModelInstance.id).in_(matched_ids),
            ]
        return await ModelInstance.paginated_by_query(
            session=session,
            fields=fields,
            fuzzy_fields=fuzzy_fields,
            extra_conditions=extra_conditions,
            page=params.page,
            per_page=params.perPage,
        )


@router.get("/{id}", response_model=ModelInstancePublic)
async def get_model_instance(
    session: SessionDep,
    ctx: TenantContextDep,
    id: int,
    check_configuration: bool = False,
):
    model_instance = await ModelInstance.one_by_id(session, id)
    assert_resource_visible(
        ctx,
        model_instance,
        not_found_message="Model instance not found",
    )
    if (
        has_group_recovery_layout(model_instance)
        and model_instance.distributed_servers.group_recovery is None
    ):
        model_instance = await ModelInstance.one_by_id(
            session, id, for_update=True, refresh=True
        )
        assert_resource_visible(ctx, model_instance)
        await ModelInstanceService(session).ensure_recovery_policy(model_instance)
    if check_configuration:
        model = await _launch_model(session, model_instance)
        if getattr(model_instance, "pd_revision_id", None) is None and (
            await model_members_stale(session, model, [model_instance])
        ):
            raise ConflictException(
                message="The deployment configuration changed before launch"
            )
    return model_instance


@router.get("/{id}/pd-execution-config", response_model=PDExecutionConfig)
async def get_pd_execution_config(
    session: SessionDep,
    ctx: TenantContextDep,
    id: int,
) -> PDExecutionConfig:
    """Return the immutable launch inputs to Workers assigned to this member."""
    instance = await ModelInstance.one_by_id(session, id)
    assert_resource_visible(ctx, instance, not_found_message="Model instance not found")
    worker = getattr(ctx.user, "worker", None)
    if (
        ctx.user.kind != PrincipalType.SYSTEM
        or worker is None
        or worker.deleted_at is not None
        or worker.system_principal_id != ctx.user.id
        or worker.id not in member_worker_ids(instance)
        or worker.cluster_id != instance.cluster_id
    ):
        raise ForbiddenException(
            message="A PD execution configuration requires an assigned bound Worker"
        )
    # The authenticated Worker is cached without its status.
    worker = await Worker.one_by_id(session, worker.id)
    if worker is None or worker.deleted_at is not None:
        raise ForbiddenException(
            message="A PD execution configuration requires an assigned bound Worker"
        )
    if instance.pd_revision_id is None:
        raise NotFoundException(message="Model instance has no PD execution plan")
    if instance.deleted_at is not None or instance.draining_since is not None:
        raise ConflictException(message="Model instance is stopping")
    revision = await model_revision_by_id(
        session, instance.model_id, instance.pd_revision_id
    )
    if revision is None or revision.plan is None:
        raise ConflictException(message="The bound PD execution plan is unavailable")
    try:
        config = PDExecutionConfig(
            revision=revision.revision, spec=revision.spec, plan=revision.plan
        )
    except ValidationError:
        raise ConflictException(
            message="The bound PD execution plan is unsupported"
        ) from None
    if instance.role not in config.plan.roles:
        raise ConflictException(
            message="The bound PD plan does not define the member's role"
        )
    engine = config.plan.roles[instance.role]
    if engine.backend_family and worker_for_bound_engine(worker, engine) is None:
        raise ConflictException(
            message="The assigned Worker does not support the planned engine family or image framework"
        )
    features = getattr(getattr(worker, 'status', None), 'pd_execution_features', None)
    roles = config.spec.get('roles') or []
    if PD_CONFIGURED_KV_CONDUCTOR not in (features or []) and any(
        role.get('name') == RoleNameEnum.KV_CONDUCTOR for role in roles
    ):
        if instance.role == RoleNameEnum.KV_CONDUCTOR:
            raise ConflictException(
                message="The assigned Worker cannot execute configured KV Conductor roles"
            )
        # Older peers regenerate the companion role from the plan and reject an
        # authored copy. Their own launch options are still frozen in the plan.
        config.spec = {
            **config.spec,
            'roles': [
                role for role in roles if role.get('name') != RoleNameEnum.KV_CONDUCTOR
            ],
        }
    return config


@router.get("/{id}/router-launch-config")
async def get_motor_router_launch_config(
    session: SessionDep,
    ctx: TenantContextDep,
    id: int,
    response: Response,
    group_id: str,
    pd_revision_id: int,
    restart_count: int,
    spec_digest: str,
):
    """Read Motor's private launch material as the bound Router Worker."""
    from gpustack.config.config import get_global_config
    from gpustack.schemas.motor import MotorMembershipState
    from gpustack.server.pd.motor_config import (
        coordinator_config,
        launch_fence,
        management_key,
    )
    from gpustack.server.pd.motor_membership import (
        conductor_endpoint,
        conductor_identity,
        control_eligible,
        get_motor_state,
        set_motor_state,
    )
    from gpustack.server.pd.router_membership import router_worker_ips
    from gpustack.utils.motor_parameters import parse_motor_parameters

    worker = getattr(ctx.user, "worker", None)
    if ctx.user.kind != PrincipalType.SYSTEM or worker is None:
        raise ForbiddenException(message="Motor launch requires the assigned Worker")
    instance = await ModelInstance.one_by_id(session, id, refresh=True, for_update=True)
    if (
        instance is None
        or instance.worker_id != worker.id
        or instance.cluster_id != worker.cluster_id
    ):
        raise ForbiddenException(message="Motor launch requires the assigned Worker")
    model = await Model.one_by_id(session, instance.model_id, refresh=True)
    if (
        not control_eligible(instance)
        or model is None
        or model.owner_principal_id != instance.owner_principal_id
        or not bound_member_may_launch(model, instance)
        or instance.pd_revision_id != pd_revision_id
        or instance.group_id != group_id
        or (instance.restart_count or 0) != restart_count
        or instance.spec_digest != spec_digest
    ):
        raise ConflictException(message="Motor launch generation is no longer active")
    config = await get_pd_execution_config(session, ctx, id)
    declared = config.plan.mode_spec.router
    if declared is None or declared.adapter != "motor_v1":
        raise ConflictException(message="The bound Router does not use Motor")

    endpoint = None
    if "kv_event_routing" in config.plan.features:
        members = await ModelInstance.all_by_field(session, "model_id", model.id)
        endpoint = conductor_endpoint(
            instance, members, await router_worker_ips(session, model.cluster_id)
        )
        if endpoint is None:
            raise ConflictException(message="Motor is waiting for its KV Conductor")
    try:
        coordinator = coordinator_config(
            instance,
            conductor=endpoint,
            tuning=parse_motor_parameters(
                config.plan.roles["router"].backend_parameters
            ),
        )
        key = management_key(get_global_config().jwt_secret_key, instance)
    except ValueError as error:
        raise ConflictException(message=str(error)) from None
    if endpoint is not None:
        state = get_motor_state(instance) or MotorMembershipState()
        identity = conductor_identity(endpoint)
        if state.conductor_endpoint != identity:
            set_motor_state(
                instance, state.model_copy(update={"conductor_endpoint": identity})
            )
            session.add(instance)
            await session.commit()
    response.headers["Cache-Control"] = "no-store"
    return {
        "launch_identity": launch_fence(instance),
        "coordinator_config": coordinator,
        "management_key": key,
        "conductor_endpoint": endpoint,
    }


def _dashboard_query_target(raw: dict) -> dict:
    target = {}
    for key in ('restart_count', 'dp_rank', 'worker_id', 'component', 'attempt'):
        value = raw.get(key)
        if value is not None:
            if key == 'component':
                if value not in ('sglang_engine', 'sglang_smg', 'vllm_hybrid'):
                    raise BadRequestException(message='Invalid dashboard component')
            else:
                if not value or not value.isascii() or not value.isdigit():
                    raise BadRequestException(message=f'Invalid dashboard {key}')
                try:
                    value = int(value)
                except ValueError as exc:
                    raise BadRequestException(
                        message=f'Invalid dashboard {key}'
                    ) from exc
                if key == 'worker_id' and value == 0:
                    raise BadRequestException(message='Invalid dashboard worker_id')
        target[key] = value
    if (target['attempt'] is not None and target['component'] != 'sglang_smg') or (
        target['component'] in ('sglang_smg', 'vllm_hybrid')
        and target['dp_rank'] is not None
    ):
        raise BadRequestException(message='Invalid dashboard source filters')
    return target


def _dashboard_source_scope(instance: ModelInstance, target: dict) -> dict:
    """Bind monitoring filters to registered listeners, regardless of readiness."""
    unavailable = NotFoundException(message='Dashboard source is unavailable')
    if get_model_instance_workloads(instance) is None:
        if any(value is not None for value in target.values()):
            raise unavailable
        return {}
    epoch = instance.restart_count or 0
    if target['restart_count'] not in (None, epoch):
        raise unavailable
    scope = dict(restart_count=epoch)
    inventory = model_instance_metrics_source_inventory(instance)
    component, rank, worker_id = (
        target['component'],
        target['dp_rank'],
        target['worker_id'],
    )
    candidates = inventory
    if component is not None:
        candidates = [source for source in candidates if source.kind == component]
    if rank is not None:
        candidates = [
            source
            for source in candidates
            if (
                source.kind == 'vllm_engine'
                and source.dp_rank == rank
                or source.kind == 'sglang_engine'
                and source.dp_size is not None
                and 0 <= rank < source.dp_size
            )
        ]
    if worker_id is not None:
        candidates = [source for source in candidates if source.worker_id == worker_id]
    if component is not None or rank is not None:
        if len(candidates) != 1:
            raise unavailable
        source = candidates[0]
        if target['attempt'] not in (None, source.attempt):
            raise unavailable
        scope.update(
            source_kind=source.kind,
            source_name=source.name,
            worker_id=source.worker_id,
            dp_rank=rank,
            component_attempt=source.attempt,
        )
    elif worker_id is not None:
        if not candidates:
            raise unavailable
        scope['worker_id'] = worker_id
    return scope


async def _validate_dashboard_owner(session, instance: ModelInstance, worker_id: int):
    if worker_id not in member_worker_ids(instance):
        raise NotFoundException(message='Dashboard source is unavailable')
    worker = await Worker.one_by_id(session, worker_id, refresh=True)
    if (
        worker is None
        or worker.deleted_at is not None
        or worker.id != worker_id
        or worker.cluster_id != instance.cluster_id
    ):
        raise NotFoundException(message='Dashboard source is unavailable')


@router.get("/{id}/dashboard")
async def get_model_instance_dashboard(
    session: SessionDep,
    ctx: TenantContextDep,
    id: int,
    request: Request,
    restart_count: Optional[str] = None,
    dp_rank: Optional[str] = None,
    worker_id: Optional[str] = None,
    component: Optional[str] = None,
    attempt: Optional[str] = None,
):
    model_instance = await ModelInstance.one_by_id(session, id, refresh=True)
    assert_resource_visible(
        ctx,
        model_instance,
        not_found_message="Model instance not found",
    )

    target = _dashboard_query_target(
        dict(
            restart_count=restart_count,
            dp_rank=dp_rank,
            worker_id=worker_id,
            component=component,
            attempt=attempt,
        )
    )
    scope = _dashboard_source_scope(model_instance, target)
    if scope.get('worker_id') is not None:
        await _validate_dashboard_owner(session, model_instance, scope['worker_id'])

    cfg = get_global_config()
    if not cfg.get_grafana_url() or not cfg.grafana_model_dashboard_uid:
        raise InternalServerErrorException(
            message="Grafana dashboard settings are not configured"
        )

    cluster = None
    if model_instance.cluster_id is not None:
        cluster = await Cluster.one_by_id(session, model_instance.cluster_id)

    query_params = model_dashboard_scope_params(
        cluster_id=model_instance.cluster_id,
        model_id=model_instance.model_id,
        model_instance_id=model_instance.id,
        cluster_name=cluster.name if cluster is not None else None,
        model_name=model_instance.model_name,
        model_instance_name=model_instance.name,
        **scope,
    )
    query_params['var-gpustack_base_url'] = resolve_server_base_url(cfg, request)

    grafana_base = resolve_grafana_base_url(cfg, request)
    slug = "gpustack-model"
    dashboard_url = f"{grafana_base}/d/{cfg.grafana_model_dashboard_uid}/{slug}"
    if query_params:
        dashboard_url = f"{dashboard_url}?{urlencode(query_params)}"

    return RedirectResponse(url=dashboard_url, status_code=302)


async def fetch_model_instance(session, ctx, id, *, require_worker: bool = True):
    model_instance = await ModelInstance.one_by_id_with_model_files(session, id)
    # Check visibility before the worker-assignment check so a missing
    # instance and a cross-tenant instance return the same "not found"
    # response instead of a distinguishable "not assigned to a worker" one.
    assert_resource_visible(
        ctx,
        model_instance,
        not_found_message="Model instance not found",
    )
    if require_worker and not model_instance.worker_id:
        raise NotFoundException(message="Model instance not assigned to a worker")
    return model_instance


async def fetch_worker(session, worker_id):
    worker = await Worker.one_by_id(session, worker_id)
    if not worker:
        raise NotFoundException(message="Model instance's worker not found")
    return worker


@router.get("/{id}/logs")
async def get_serving_logs(  # noqa: C901
    request: Request,
    ctx: TenantContextDep,
    id: int,
    log_options: LogOptionsDep,
    worker_id: Optional[int] = None,
    container_name: Optional[str] = None,
    source: Optional[str] = None,
    restart_count: LogRestartCount = None,
):
    # Inline session released after the initial lookups so a long-lived
    # follow-log stream doesn't hold a database connection for its duration.
    async with async_session() as session:
        model_instance = await fetch_model_instance(
            session, ctx, id, require_worker=False
        )
        current = model_instance.restart_count or 0
        target = select_log_restart(
            current, restart_count, log_options.previous, source
        )

        if source is not None:
            if worker_id is None or container_name or log_options.previous:
                raise BadRequestException(
                    message=(
                        "A source requires worker_id and cannot be combined"
                        " with container or previous"
                    )
                )
        if not model_instance.worker_id:
            if source is not None:
                raise NotFoundException(message="Log source is unavailable")
            raise log_round_unavailable(
                target != current, "Model instance not assigned to a worker"
            )
        valid_worker_ids = set(member_worker_ids(model_instance))
        # Determine target worker ID
        target_worker_id = model_instance.worker_id if worker_id is None else worker_id
        if target_worker_id not in valid_worker_ids:
            raise NotFoundException(
                message=f"Worker {target_worker_id} not found for model instance {id}"
            )

        worker = await fetch_worker(session, target_worker_id)
        if worker.cluster_id != model_instance.cluster_id:
            raise NotFoundException(
                message="Log Worker does not belong to this cluster"
            )
        if container_name and container_name != 'default':
            is_main = target_worker_id == model_instance.worker_id
            ray_subordinate = not is_main and await _is_vllm_ray_subordinate(
                session, model_instance
            )
            if container_name == _default_display_name(
                model_instance, is_main, ray_subordinate=ray_subordinate
            ):
                container_name = 'default'

        params = _build_serve_log_params(
            model_instance,
            tail=log_options.tail,
            follow=log_options.follow,
            previous=log_options.previous,
            container_name=container_name,
            offset=log_options.offset,
            limit=log_options.limit,
            source=source,
        )
        if restart_count is not None:
            params["restart_count"] = restart_count

    if source is not None:
        _, descriptor = await _resolve_visible_log_source(
            request, model_instance, worker, source, for_view=True
        )
        target = descriptor.restart_count

    # Historical and terminal streams are finite. Keep range parameters intact
    # so the Worker can reject offset combined with follow or a positive tail.
    if target != current or model_instance.state in (
        ModelInstanceStateEnum.ERROR,
        ModelInstanceStateEnum.UNREACHABLE,
    ):
        if log_options.offset is None:
            params["follow"] = False
    elif not log_options.offset:
        params["check_log_readiness"] = True

    timeout = build_log_stream_timeout(
        follow=params["follow"],
        timeout_seconds=(
            request.app.state.server_config.log_stream_timeout_seconds
            if params["follow"]
            else None
        ),
    )

    # Both modes stream. Reading the whole body first would hold an entire
    # serving log in the server process, and these run to gigabytes.
    proxy_client, no_proxy_client = get_worker_http_clients(request.app.state)
    stream = stream_to_worker(
        worker=worker,
        method="GET",
        path=f"serveLogs/{model_instance.id}",
        proxy_client=proxy_client,
        no_proxy_client=no_proxy_client,
        params=params,
        timeout=timeout,
        on_exception=format_log_stream_exception,
        raw=True,
        classify_log_connection_errors=True,
    )
    if restart_count is not None:
        stream = _verified_log_round(stream, restart_count)
    return StreamingResponseWithStatusCode(
        stream, media_type="application/octet-stream"
    )


async def _verified_log_round(stream, restart_count: int):
    """Old Workers can ignore unknown query parameters. Verify before sending bytes."""
    async with aclosing(stream):
        first = await anext(stream, None)
        if first is None:
            return
        _, headers, status = first
        if status < 400 and Headers(headers).get(LOG_RESTART_HEADER) != str(
            restart_count
        ):
            error = ErrorResponse(
                code=502,
                reason="BadGateway",
                message="Worker did not confirm the requested log round",
            )
            yield error.model_dump_json(exclude_none=True), {
                "content-type": "application/json"
            }, 502
            return
        yield first
        async for chunk in stream:
            yield chunk


@router.get(
    "/{id}/logs/download",
    response_class=StreamingResponse,
    responses={
        200: {
            "description": "Plain text for one log stream, a zip archive for several.",
            "content": {"text/plain": {}, "application/zip": {}},
        }
    },
)
async def download_serving_logs(
    request: Request,
    ctx: TenantContextDep,
    id: int,
    worker_id: Optional[int] = None,
    source: Optional[str] = None,
):
    """Download a model instance's complete current logs as a file.

    Collects every worker (main + subordinates) and every container per worker
    (the default main workload plus Ray-style sidecars). A single log stream
    downloads as a plain-text .log; multiple streams as a flat zip with one file
    per worker/container. Always the full current logs (no tail/follow/previous).
    Both shapes stream, so neither a log nor the archive is ever buffered whole.
    """
    # Session released before streaming so a download doesn't hold a connection.
    async with async_session() as session:
        model_instance = await fetch_model_instance(session, ctx, id)
        if worker_id is not None and source is None:
            raise BadRequestException(
                message="worker_id requires a source for downloads"
            )
        if source is not None:
            if worker_id is None:
                raise BadRequestException(message="A source requires worker_id")
            if worker_id not in member_worker_ids(model_instance):
                raise NotFoundException(message="Log source is unavailable")
            worker = await fetch_worker(session, worker_id)
        else:
            targets = await resolve_instance_log_worker_targets(session, model_instance)
            ray_subordinate = any(
                wid != model_instance.worker_id and worker is not None
                for wid, _, worker in targets
            ) and await _is_vllm_ray_subordinate(session, model_instance)

    if source is not None:
        _, descriptor = await _resolve_visible_log_source(
            request, model_instance, worker, source
        )
        return await _stream_single_worker_log(
            request,
            model_instance,
            dict(
                worker=worker,
                worker_label=worker.name or str(worker_id),
                container_internal=None,
                container_display=descriptor.label,
                kind=descriptor.kind,
                source=source,
                error=None,
            ),
        )

    # Discover every (worker, container) log stream once (one options call/worker).
    streams = await _plan_log_streams(
        request, model_instance, targets, ray_subordinate=ray_subordinate
    )

    # A dead end has to fail before streaming fixes the status. Only structural
    # ones qualify: a failed discovery still falls back to the main workload.
    if all(stream["worker"] is None for stream in streams):
        detail = "; ".join(
            f"{stream['worker_label']}: {stream['error']}" for stream in streams
        )
        raise HTTPException(
            status_code=502,
            detail=f"Failed to fetch logs from all workers: {detail}",
        )

    if len(streams) == 1:
        return await _stream_single_worker_log(request, model_instance, streams[0])
    return _stream_zipped_worker_logs(request, model_instance, streams)


async def _stream_single_worker_log(
    request: Request,
    model_instance: ModelInstance,
    stream: dict,
) -> StreamingResponse:
    """Stream one worker/container's logs straight through, without buffering.

    A stream the worker can measure is served with a Content-Length, which is
    what turns a browser's download into a progress bar instead of a growing
    byte count. The worker measures it on the same look at the files that its
    reads are pinned to, so output arriving meanwhile cannot move it.
    """
    filename = sanitize_filename(
        f"{model_instance.name or model_instance.id}.log", "logs"
    )
    headers = attachment_headers(filename)
    length, chunks = await _worker_log_download(request, model_instance, stream)
    if length is not None:
        headers["Content-Length"] = str(length)
        chunks = _exact_length_chunks(chunks, length)
    return StreamingResponse(
        chunks,
        media_type="text/plain; charset=utf-8",
        headers=headers,
    )


def _stream_zipped_worker_logs(
    request: Request,
    model_instance: ModelInstance,
    streams: List[dict],
) -> StreamingResponse:
    """Stream a flat zip with one member per log; peak memory is one chunk."""
    zip_name = sanitize_filename(
        f"{model_instance.name or model_instance.id}.logs.zip", "logs"
    )
    return StreamingResponse(
        stream_zip(_zip_members(request, model_instance, streams)),
        media_type="application/zip",
        headers=attachment_headers(zip_name),
    )


async def _zip_members(
    request: Request,
    model_instance: ModelInstance,
    streams: List[dict],
) -> AsyncIterator[Tuple[str, AsyncIterator[bytes]]]:
    """Name each stream, suffixing a repeated worker/container label."""
    seen: set[str] = set()
    for stream in streams:
        label = f"{stream['worker_label']}.{stream['container_display']}"
        name = sanitize_filename(f"{label}.log", "logs")
        index = 1
        while name in seen:
            name = sanitize_filename(f"{label}.{index}.log", "logs")
            index += 1
        seen.add(name)
        yield name, _worker_log_chunks(request, model_instance, stream)


async def _worker_log_download(
    request: Request,
    model_instance: ModelInstance,
    stream: dict,
) -> Tuple[Optional[int], AsyncIterator[bytes]]:
    """Start one stream's download, learning its length if the worker states it.

    The whole stream is asked for as one line range. The worker answers with
    its exact length on X-Log-Total-Bytes, measured when it planned the reads
    the body comes from. A length measured any earlier, in a separate call,
    would promise the files as they were then: a main log that grew meanwhile
    pushes the newest container lines past the end. An older worker ignores
    the range and sends the whole log, without a length.

    Args:
        request: The incoming request, for its HTTP clients.
        model_instance: The instance being downloaded.
        stream: One stream descriptor from _plan_log_streams.

    Returns:
        The length, or None when there is none to promise, and the body. With a
        length, a transfer failing midway raises, so the body stops short of
        what was promised; without one, the failure ends the file as a line.
    """
    # Nothing to ask, or a note of our own goes first: no length either way.
    if stream["worker"] is None or stream["error"]:
        return None, _worker_log_chunks(request, model_instance, stream)
    upstream = _stream_worker_log(
        request, model_instance, stream, offset=0, limit=_WHOLE_STREAM_LINES
    )
    try:
        chunk, headers, status_code = await anext(upstream)
    except Exception as e:
        return None, _chunks_of(f"Failed to fetch logs: {e}\n".encode())
    payload = chunk if isinstance(chunk, bytes) else chunk.encode()
    if status_code >= 400:
        failure = f"Failed to fetch logs: HTTP {status_code}: ".encode() + payload
        with suppress(Exception):
            await upstream.aclose()
        return None, _chunks_of(failure)
    declared = {name.lower(): value for name, value in headers.items()}.get(
        "x-log-total-bytes"
    )
    length = (
        int(declared)
        if declared and declared.isascii() and declared.isdigit()
        else None
    )
    note = _empty_log_note(stream)
    if length == 0 and not payload and note:
        with suppress(Exception):
            await upstream.aclose()
        return len(note), _chunks_of(note)
    body = _download_body(payload, upstream, label_failure=length is None)
    if note and length is None:
        body = _label_empty_log(body, note)
    return length, body


def _empty_log_note(stream: dict) -> bytes:
    if stream.get('kind') != 'workload':
        return b''
    return (
        f"No output has been captured for {stream['container_display']}; "
        "the log stream may not be available yet.\n"
    ).encode()


async def _label_empty_log(chunks: AsyncIterator[bytes], note: bytes):
    wrote = False
    async for chunk in chunks:
        wrote = wrote or bool(chunk)
        yield chunk
    if not wrote:
        yield note


async def _download_body(
    first: bytes, upstream: AsyncIterator, label_failure: bool
) -> AsyncIterator[bytes]:
    if first:
        yield first
    try:
        async for chunk, _, _ in upstream:
            yield chunk if isinstance(chunk, bytes) else chunk.encode()
    except Exception as e:
        if not label_failure:
            raise
        yield f"\nFailed to fetch logs: {e}\n".encode()


async def _chunks_of(*chunks: bytes) -> AsyncIterator[bytes]:
    for chunk in chunks:
        yield chunk


def _stream_worker_log(
    request: Request,
    model_instance: ModelInstance,
    stream: dict,
    offset: Optional[int] = None,
    limit: int = 1000,
):
    """The worker's (chunk, headers, status) stream of one log, for a download."""
    proxy_client, no_proxy_client = get_worker_http_clients(request.app.state)
    return stream_to_worker(
        worker=stream["worker"],
        method="GET",
        path=f"serveLogs/{model_instance.id}",
        proxy_client=proxy_client,
        no_proxy_client=no_proxy_client,
        params=_build_serve_log_params(
            model_instance,
            container_name=stream["container_internal"],
            source=stream.get("source"),
            offset=offset,
            limit=limit,
        ),
        timeout=aiohttp.ClientTimeout(
            total=None, sock_connect=5, sock_read=_LOG_DOWNLOAD_IDLE_TIMEOUT
        ),
        raw=True,
    )


async def _worker_log_chunks(
    request: Request,
    model_instance: ModelInstance,
    stream: dict,
) -> AsyncIterator[bytes]:
    """One stream's complete logs; its own failures become file content."""
    worker = stream["worker"]
    if worker is None:
        yield f"Failed to fetch logs: {stream['error']}\n".encode()
        return
    if stream.get('source') and stream['error']:
        yield f"Failed to fetch logs: {stream['error']}\n".encode()
        return

    # Discovery failed but the fallback still reads the main workload. Say so,
    # or a sidecar log missing from the archive looks like it never existed.
    if stream["error"]:
        yield (
            f"Note: container discovery failed ({stream['error']}); "
            "this log covers the main workload only.\n"
        ).encode()

    wrote = False
    try:
        async with aclosing(
            _stream_worker_log(request, model_instance, stream)
        ) as upstream:
            async for chunk, _, status_code in upstream:
                payload = chunk if isinstance(chunk, bytes) else chunk.encode()
                # Label an error body so it can't be read as real log output.
                if status_code >= 400:
                    with suppress(Exception):
                        await upstream.aclose()
                    yield f"Failed to fetch logs: HTTP {status_code}: ".encode() + payload
                    return
                wrote = wrote or bool(payload)
                yield payload
    except Exception as e:
        yield f"\nFailed to fetch logs: {e}\n".encode()
        return
    if not wrote:
        note = _empty_log_note(stream)
        if note:
            yield note


def _build_serve_log_params(
    model_instance: ModelInstance,
    tail: int = -1,
    follow: bool = False,
    previous: bool = False,
    container_name: Optional[str] = None,
    offset: Optional[int] = None,
    limit: int = 1000,
    source: Optional[str] = None,
) -> dict:
    """Proxy params for one container's logs; defaults to a full, non-follow read."""
    params = {
        "tail": tail,
        "follow": follow,
        "model_instance_name": model_instance.name,
        "previous": previous,
        "current_restart_count": model_instance.restart_count or 0,
    }
    if source is not None:
        params["source"] = source
    if container_name:
        params["container_name"] = container_name
    if offset is not None:
        params["offset"] = offset
        params["limit"] = limit
    model_file_id = _downloading_model_file_id(model_instance)
    if model_file_id is not None:
        params["model_file_id"] = model_file_id
    return params


# A download has no deadline: a log the size cap does not bound legitimately
# takes longer than any total timeout worth setting. What replaces it is a
# liveness check -- this long without a byte and the transfer is dead, not slow.
_LOG_DOWNLOAD_IDLE_TIMEOUT = 120

_DOWNLOAD_SHORTFALL_NOTE = b"\n... the log changed while it was downloading ...\n"

# Past this much missing, the transfer failed rather than the log moved, and
# padding out the rest would hand the client a whole-looking file of filler.
_MAX_SHORTFALL_PADDING = 64 * 1024

# The line limit that asks for a whole stream: a range has no other way to say
# it runs to the end.
_WHOLE_STREAM_LINES = sys.maxsize


def _downloading_model_file_id(model_instance: ModelInstance) -> Optional[int]:
    """The model file whose download log belongs in this instance's logs.

    Args:
        model_instance: The instance being read.

    Returns:
        The model file id, or None once the weights are in place and the
        download log has nothing left to say.
    """
    if (
        model_instance.state != ModelInstanceStateEnum.RUNNING
        and model_instance.model_files
        and model_instance.model_files[0].state != ModelFileStateEnum.READY
    ):
        return model_instance.model_files[0].id
    return None


async def _exact_length_chunks(chunks: AsyncIterator[bytes], expected: int):
    """Hold the body to the length Content-Length promised, within reason.

    The reads are pinned to the length, so the body can only fall short of it:
    a file the reads had not reached yet was cut or rewritten under them. That
    is a log that changed, not a broken connection, which is what a client
    reads a short body as. A shortfall too large to be movement is a transfer
    that failed, and there the broken connection is the honest answer -- as it
    is for a transfer that raises.

    Args:
        chunks: The stream's bytes.
        expected: The length already promised to the client.

    Yields:
        Exactly `expected` bytes, unless the stream fell so far short that the
        body is better left incomplete.
    """
    written = 0
    async for chunk in chunks:
        if written + len(chunk) > expected:
            chunk = chunk[: expected - written]
        if chunk:
            yield chunk
            written += len(chunk)
        if written >= expected:
            return
    shortfall = expected - written
    if 0 < shortfall <= _MAX_SHORTFALL_PADDING:
        note = _DOWNLOAD_SHORTFALL_NOTE[:shortfall]
        yield note + b" " * (shortfall - len(note))


async def _discover_worker_containers(
    request: Request, worker: Worker, model_instance_id: int
) -> Tuple[List[str], Optional[str]]:
    """Internal container names for one worker, plus any discovery error.

    A failed discovery still falls back to ["default"] (the main workload logs).
    """
    try:
        payload = await fetch_serve_log_options_from_worker(
            request, worker, model_instance_id
        )
    except Exception as e:
        return ["default"], str(e)
    current = next((entry for entry in payload.restarts if not entry.previous), None)
    containers = current.containers if current else []
    return list(containers) or ["default"], None


async def _plan_log_streams(
    request: Request,
    model_instance: ModelInstance,
    targets: List[Tuple[int, str, Optional[Worker]]],
    *,
    ray_subordinate: bool = False,
) -> List[dict]:
    """Discover every (worker, container) log stream, one options call per worker.

    Returns flat stream descriptors {"worker_label", "worker", "container_internal",
    "container_display", "error"}. A worker missing from the DB still yields one
    placeholder stream so its absence is reported instead of silently dropped.
    """

    async def per_worker(target: Tuple[int, str, Optional[Worker]]) -> List[dict]:
        worker_id, worker_name, worker = target
        label = worker_name or f"worker-{worker_id}"
        if worker is None:
            return [
                {
                    "worker_label": label,
                    "worker": None,
                    "container_internal": "default",
                    "container_display": "default",
                    "error": "Worker not found in database",
                }
            ]
        if worker.cluster_id != model_instance.cluster_id:
            return [
                dict(
                    worker_label=label,
                    worker=None,
                    container_internal=None,
                    container_display="Logs",
                    error="Log Worker does not belong to this cluster",
                )
            ]
        is_main = worker_id == model_instance.worker_id
        try:
            payload = await fetch_serve_log_options_from_worker(
                request,
                worker,
                model_instance.id,
                current_restart_count=model_instance.restart_count or 0,
            )
            current = next(
                (entry for entry in payload.restarts if not entry.previous), None
            )
            sources = (
                [
                    s
                    for s in current.sources
                    if s.kind in ("preparation", "workload")
                    and _log_source_visible(model_instance, worker_id, s)
                ]
                if current
                else []
            )
            if sources:
                return [
                    dict(
                        worker_label=label,
                        worker=worker,
                        container_internal=None,
                        container_display=s.label,
                        source=s.id,
                        kind=s.kind,
                        error=None if s.available else "Log source is unavailable",
                    )
                    for s in sources
                ] + _missing_workload_log_streams(
                    model_instance, worker_id, label, sources
                )
            if get_model_instance_workloads(model_instance) is not None:
                return [
                    dict(
                        worker_label=label,
                        worker=None,
                        container_internal=None,
                        container_display="Logs",
                        error="No trusted log sources are available",
                    )
                ]
            containers, error = (list(current.containers) if current else []) or [
                "default"
            ], None
        except Exception as exc:
            containers, error = ["default"], str(exc)
            if get_model_instance_workloads(model_instance) is not None:
                return [
                    dict(
                        worker_label=label,
                        worker=None,
                        container_internal=None,
                        container_display="Logs",
                        error=str(exc),
                    )
                ]
        default_display = _default_display_name(
            model_instance, is_main, ray_subordinate=ray_subordinate
        )
        return [
            {
                "worker_label": label,
                "worker": worker,
                "container_internal": container_internal,
                "kind": "workload",
                "container_display": (
                    default_display
                    if container_internal == 'default'
                    else container_internal
                ),
                "error": error,
            }
            for container_internal in containers
        ]

    grouped = await asyncio.gather(*[per_worker(t) for t in targets])
    return [stream for group in grouped for stream in group]


def _missing_workload_log_streams(instance, worker_id, label, sources):
    """Keep an expected Engine's absence visible beside preparation output."""
    tasks = get_model_instance_workloads(instance, worker_id)
    workloads = [s for s in sources if s.kind == 'workload']
    if tasks is None:
        missing = (
            []
            if any(
                s.component_kind != 'sglang_smg'
                and s.container_name in (None, 'default')
                for s in workloads
            )
            else [('Engine', 'Engine log source is unavailable')]
        )
    else:
        missing = []
        for task in tasks:
            if any(
                s.workload_name == task.name
                or (
                    task.component
                    and task.component.kind == 'sglang_smg'
                    and s.component_kind == 'sglang_smg'
                )
                for s in workloads
            ):
                continue
            kind = (
                'SMG'
                if task.component and task.component.kind == 'sglang_smg'
                else 'Engine'
            )
            missing.append(
                (
                    f'{kind} · {task.name}',
                    f'{kind} log source is unavailable for {task.name}',
                )
            )
    return [
        dict(
            worker_label=label,
            worker=None,
            container_internal=None,
            container_display=name,
            error=error,
        )
        for name, error in missing
    ]


async def resolve_instance_log_worker_targets(
    session, model_instance: ModelInstance
) -> List[Tuple[int, str, Optional[Worker]]]:
    """
    Ordered targets: main worker, then distributed subordinate workers.
    Worker may be None if the subordinate id is not present in DB (cannot proxy HTTP).
    """
    targets: List[Tuple[int, str, Optional[Worker]]] = []
    seen: set[int] = set()

    main_id = model_instance.worker_id
    if main_id is not None and main_id not in seen:
        main_worker = await fetch_worker(session, main_id)
        targets.append((main_id, main_worker.name or "", main_worker))
        seen.add(main_id)

    dservers = model_instance.distributed_servers
    if dservers and dservers.subordinate_workers:
        for sw in dservers.subordinate_workers:
            wid = sw.worker_id
            if wid is None or wid in seen:
                continue
            name = sw.worker_name or ""
            w = await Worker.one_by_id(session, wid)
            if not name:
                name = w.name if w else ""
            targets.append((wid, name or "", w))
            seen.add(wid)

    return targets


async def fetch_serve_log_options_from_worker(
    request: Request,
    worker: Worker,
    model_instance_id: int,
    current_restart_count: Optional[int] = None,
    *,
    for_view: bool = False,
) -> ServeLogOptionsResponse:
    timeout = aiohttp.ClientTimeout(total=envs.PROXY_TIMEOUT, sock_connect=5)
    proxy_client, no_proxy_client = get_worker_http_clients(request.app.state)
    try:
        resp, body = await request_to_worker(
            worker=worker,
            method="GET",
            path=f"serveLogOptions/{model_instance_id}",
            params=(
                {"current_restart_count": current_restart_count}
                if current_restart_count is not None
                else None
            ),
            proxy_client=proxy_client,
            no_proxy_client=no_proxy_client,
            timeout=timeout,
            raise_on_error=not for_view,
        )
        if for_view:
            raise_for_log_tunnel_disconnect(worker, resp)
    except Exception as e:
        raise ValueError(str(e)) from e

    if resp.status != 200:
        raise ValueError(
            f"HTTP {resp.status}: error fetching model instance log options"
        )

    try:
        data = json.loads(body) if body else {}
    except Exception as e:
        raise ValueError(str(e)) from e

    return ServeLogOptionsResponse.model_validate(
        data if isinstance(data, dict) else {}
    )


@router.get("/{id}/log-options", response_model=ModelInstanceLogOptions)
async def get_model_instance_log_options(
    request: Request,
    ctx: TenantContextDep,
    id: int,
):
    """Return per-worker restart_count values that exist on disk for this model instance."""
    async with async_session() as session:
        model_instance = await fetch_model_instance(session, ctx, id)
        targets = await resolve_instance_log_worker_targets(session, model_instance)
        ray_subordinate = any(
            wid != model_instance.worker_id and worker is not None
            for wid, _, worker in targets
        ) and await _is_vllm_ray_subordinate(session, model_instance)

    async def fetch_one(
        target: Tuple[int, str, Optional[Worker]],
    ) -> ModelInstanceLogWorkerOption:
        wid, name, worker = target
        display_name = name
        if worker is None:
            return ModelInstanceLogWorkerOption(
                worker_id=wid,
                name=display_name,
                restarts=[],
                error="Worker not found in database",
            )
        if worker.cluster_id != model_instance.cluster_id:
            return ModelInstanceLogWorkerOption(
                worker_id=wid,
                name=display_name,
                restarts=[],
                error="Log Worker does not belong to this cluster",
            )
        if not display_name:
            display_name = worker.name or ""
        try:
            payload = await fetch_serve_log_options_from_worker(
                request,
                worker,
                model_instance.id,
                current_restart_count=model_instance.restart_count or 0,
            )
            return ModelInstanceLogWorkerOption(
                worker_id=wid,
                name=display_name,
                current_restart_count=payload.current_restart_count,
                restarts=payload.restarts,
                error=None,
            )
        except Exception as e:
            return ModelInstanceLogWorkerOption(
                worker_id=wid,
                name=display_name,
                restarts=[],
                error=str(e),
            )

    worker_options = await asyncio.gather(
        *[fetch_one(t) for t in targets],
    )

    for wo in worker_options:
        is_main = wo.worker_id == model_instance.worker_id
        default_display = _default_display_name(
            model_instance, is_main, ray_subordinate=ray_subordinate
        )
        for entry in wo.restarts:
            entry.sources = [
                source
                for source in entry.sources
                if _log_source_visible(model_instance, wo.worker_id, source)
            ]
            entry.containers = [
                default_display if c == 'default' else c for c in entry.containers
            ]

    if worker_options and all(o.error for o in worker_options):
        detail = "; ".join(
            f"{o.worker_id}: {o.error}" for o in worker_options if o.error
        )
        raise HTTPException(
            status_code=502,
            detail=f"Failed to fetch log options from all workers: {detail}",
        )

    return ModelInstanceLogOptions(
        main_worker_id=model_instance.worker_id,
        workers=list(worker_options),
    )


_WORKER_ADDRESS_FIELDS = (
    "worker_name",
    "worker_ip",
    "worker_advertise_address",
    "worker_ifname",
)
_SUBORDINATE_ADDRESS_FIELDS = (
    "worker_name",
    "worker_ip",
    "worker_ifname",
)


def _referenced_worker_ids(
    worker_id: Optional[int],
    distributed_servers: Optional[DistributedServers],
) -> set[int]:
    """Return every primary or subordinate worker ID referenced by an instance payload."""
    worker_ids: set[int] = set()
    if worker_id is not None:
        worker_ids.add(worker_id)
    if distributed_servers is not None:
        for sub in distributed_servers.subordinate_workers or []:
            if sub.worker_id is not None:
                worker_ids.add(sub.worker_id)
    return worker_ids


def _subordinate_bindings(
    distributed_servers: Optional[DistributedServers],
) -> Tuple[Tuple[Optional[int], Optional[str], Optional[str], Optional[str]], ...]:
    if distributed_servers is None or not distributed_servers.subordinate_workers:
        return ()
    return tuple(
        sorted(
            (
                (sub.worker_id, sub.worker_name, sub.worker_ip, sub.worker_ifname)
                for sub in distributed_servers.subordinate_workers
            ),
            key=lambda item: (
                item[0] is None,
                item[0] or 0,
                item[1] or "",
                item[2] or "",
                item[3] or "",
            ),
        )
    )


def _assert_no_unassigned_worker_addresses(
    worker_id: Optional[int],
    payload,
    distributed_servers: Optional[DistributedServers],
    *,
    fields_to_check: Optional[set[str]] = None,
) -> None:
    """Reject caller-supplied worker address fields when no worker_id is bound."""
    if worker_id is None:
        for field in _WORKER_ADDRESS_FIELDS:
            if fields_to_check is not None and field not in fields_to_check:
                continue
            if getattr(payload, field, None):
                raise InvalidException(
                    message="Worker address fields require a valid worker_id"
                )
    if distributed_servers is not None:
        for sub in distributed_servers.subordinate_workers or []:
            if sub.worker_id is None and any(
                getattr(sub, field, None) for field in _SUBORDINATE_ADDRESS_FIELDS
            ):
                raise InvalidException(
                    message="Worker address fields require a valid worker_id"
                )


async def _load_validated_instance_workers(
    session,
    cluster_id: Optional[int],
    worker_ids: set[int],
) -> Dict[int, Worker]:
    """Verify every referenced worker is active and belongs to ``cluster_id``."""
    if not worker_ids:
        return {}
    if cluster_id is None or any(
        isinstance(wid, bool) or wid < 1 or wid > MAX_DATABASE_ID for wid in worker_ids
    ):
        raise InvalidException(
            message="Assigned workers must belong to the model instance's cluster"
        )
    workers = await Worker.all_by_fields(
        session,
        {"deleted_at": None, "cluster_id": cluster_id},
        extra_conditions=[Worker.id.in_(worker_ids)],
    )
    workers_by_id = {worker.id: worker for worker in workers if worker.id is not None}
    if set(workers_by_id) != worker_ids:
        raise InvalidException(
            message="Assigned workers must belong to the model instance's cluster"
        )
    return workers_by_id


_PREPARING_STATES = {
    ModelInstanceStateEnum.SCHEDULED,
    ModelInstanceStateEnum.INITIALIZING,
    ModelInstanceStateEnum.DOWNLOADING,
    ModelInstanceStateEnum.STARTING,
}

_ACTIVE_INSTANCE_STATES = _PREPARING_STATES | {ModelInstanceStateEnum.RUNNING}


async def _validate_and_sync_non_worker_update(
    session,
    model_instance: ModelInstance,
    model_instance_in: ModelInstanceUpdate,
) -> None:
    """Validate effective worker bindings and refresh authoritative addresses on PUT."""
    fields_set = model_instance_in.model_fields_set
    effective_worker_id = (
        model_instance_in.worker_id
        if "worker_id" in fields_set
        else model_instance.worker_id
    )
    subordinates_touched = "distributed_servers" in fields_set
    effective_distributed_servers = (
        model_instance_in.distributed_servers
        if subordinates_touched
        else model_instance.distributed_servers
    )
    effective_state = (
        model_instance_in.state if "state" in fields_set else model_instance.state
    )
    activating = effective_state in _ACTIVE_INSTANCE_STATES

    _assert_no_unassigned_worker_addresses(
        effective_worker_id,
        model_instance_in,
        model_instance_in.distributed_servers if subordinates_touched else None,
        fields_to_check=fields_set,
    )
    unassigning_worker = (
        "worker_id" in fields_set and model_instance_in.worker_id is None
    )
    if activating:
        effective_primary_addresses = any(
            getattr(model_instance_in if f in fields_set else model_instance, f, None)
            for f in _WORKER_ADDRESS_FIELDS
        )
        if (
            effective_worker_id is None
            and not unassigning_worker
            and effective_primary_addresses
        ):
            raise InvalidException(
                message="Worker address fields require a valid worker_id"
            )
        if effective_distributed_servers is not None:
            for sub in effective_distributed_servers.subordinate_workers or []:
                if sub.worker_id is None and any(
                    getattr(sub, field, None) for field in _SUBORDINATE_ADDRESS_FIELDS
                ):
                    raise InvalidException(
                        message="Worker address fields require a valid worker_id"
                    )

    primary_value_changed = any(
        field in fields_set
        and getattr(model_instance_in, field) != getattr(model_instance, field)
        for field in ("worker_id", *_WORKER_ADDRESS_FIELDS)
    )
    subordinates_changed = subordinates_touched and (
        _subordinate_bindings(model_instance_in.distributed_servers)
        != _subordinate_bindings(model_instance.distributed_servers)
    )
    effective_worker_ids = _referenced_worker_ids(
        effective_worker_id, effective_distributed_servers
    )
    if not (
        primary_value_changed
        or unassigning_worker
        or subordinates_changed
        or (activating and effective_worker_ids)
    ):
        return

    workers_by_id = await _load_validated_instance_workers(
        session, model_instance.cluster_id, effective_worker_ids
    )
    apply_primary = (
        primary_value_changed
        or unassigning_worker
        or (activating and effective_worker_id is not None)
    )
    has_subordinates = bool(
        effective_distributed_servers
        and effective_distributed_servers.subordinate_workers
    )
    apply_subordinates = subordinates_changed or (activating and has_subordinates)
    if apply_subordinates and effective_distributed_servers is not None:
        # Always detach from the ORM instance's JSON object so in-place subordinate
        # refreshes are detected as dirty by SQLAlchemy on flush.
        model_instance_in.distributed_servers = (
            effective_distributed_servers.model_copy(deep=True)
        )
    _apply_authoritative_worker_addresses(
        model_instance_in,
        workers_by_id,
        effective_worker_id=effective_worker_id,
        apply_primary=apply_primary,
        apply_subordinates=apply_subordinates,
    )


def _apply_authoritative_worker_addresses(
    payload,
    workers_by_id: Dict[int, Worker],
    *,
    effective_worker_id: Optional[int],
    apply_primary: bool = True,
    apply_subordinates: bool = True,
) -> None:
    """Populate worker identity and address fields from validated Worker rows."""
    if apply_primary:
        if effective_worker_id is not None:
            worker = workers_by_id[effective_worker_id]
            payload.worker_name = worker.name
            payload.worker_ip = worker.ip
            payload.worker_advertise_address = worker.advertise_address
            payload.worker_ifname = worker.ifname
        else:
            for field in _WORKER_ADDRESS_FIELDS:
                setattr(payload, field, None)
    if apply_subordinates and payload.distributed_servers is not None:
        for sub in payload.distributed_servers.subordinate_workers or []:
            if sub.worker_id is not None:
                sub_worker = workers_by_id[sub.worker_id]
                sub.worker_name = sub_worker.name
                sub.worker_ip = sub_worker.ip
                sub.worker_ifname = sub_worker.ifname
            else:
                for field in _SUBORDINATE_ADDRESS_FIELDS:
                    setattr(sub, field, None)


def _is_scoped_system_principal(user) -> bool:
    """Whether ``user`` is a scoped SYSTEM principal (worker or cluster),
    rather than a user or the legacy platform server token."""
    return getattr(user, "kind", None) == PrincipalType.SYSTEM and not (
        hasattr(user, "id")
        and user.id is None
        and isinstance(getattr(user, "name", None), str)
        and is_server_token_principal(user)
    )


@router.post("", response_model=ModelInstancePublic)
async def create_model_instance(
    session: SessionDep,
    ctx: TenantContextDep,
    model_instance_in: ModelInstanceCreate,
):
    if _is_scoped_system_principal(ctx.user):
        raise ForbiddenException(
            message="Service accounts cannot create model instances"
        )
    if model_instance_in.model_id is None:
        raise NotFoundException(message="Model not found")
    if model_instance_in.pd_revision_id is not None:
        raise BadRequestException(message="PD execution plans are bound by the Server")
    parent = await Model.one_by_id(session, model_instance_in.model_id)
    assert_resource_visible(ctx, parent, not_found_message="Model not found")
    if is_router_recovery_workload_name(model_instance_in.name):
        raise BadRequestException(message="Router recovery workload names are reserved")
    # Instances inherit the authorized model's tenant and cluster scope.
    # Explicit bindings must agree with the parent, including a NULL cluster.
    for field in ("owner_principal_id", "cluster_id"):
        value = getattr(parent, field)
        if (
            field in model_instance_in.model_fields_set
            and getattr(model_instance_in, field) != value
        ):
            raise InvalidException(message=f"{field} must match the parent model")
        setattr(model_instance_in, field, value)
    if (
        get_model_instance_workloads(model_instance_in) is not None
        or model_instance_legacy_stop(model_instance_in) is not None
        or (
            model_instance_in.distributed_servers is not None
            and (
                model_instance_in.distributed_servers.stop_requested
                or model_instance_in.distributed_servers.sglang_routing_plan is not None
                or model_instance_in.distributed_servers.smg_create_attempt is not None
                or model_instance_in.distributed_servers.router_cpu_rejection
                is not None
                or model_instance_in.distributed_servers.group_recovery is not None
                or model_instance_in.distributed_servers.recovery_backend is not None
                or model_instance_in.distributed_servers.vllm_executor_backend
                is not None
            )
        )
    ):
        raise BadRequestException(
            message="Managed workloads are initialized by the Server"
        )
    if (
        getattr(model_instance_in.computed_resource_claim, 'cpu_millicores', None)
        is not None
    ):
        raise BadRequestException(
            message="Router CPU reservations are made by the scheduler"
        )
    _assert_no_unassigned_worker_addresses(
        model_instance_in.worker_id,
        model_instance_in,
        model_instance_in.distributed_servers,
    )
    referenced_worker_ids = _referenced_worker_ids(
        model_instance_in.worker_id,
        model_instance_in.distributed_servers,
    )
    if referenced_worker_ids:
        workers_by_id = await _load_validated_instance_workers(
            session, model_instance_in.cluster_id, referenced_worker_ids
        )
        _apply_authoritative_worker_addresses(
            model_instance_in,
            workers_by_id,
            effective_worker_id=model_instance_in.worker_id,
            apply_primary=model_instance_in.worker_id is not None,
            apply_subordinates=True,
        )
    try:
        model_instance = await ModelInstance.create(session, model_instance_in)
    except Exception as e:
        raise InternalServerErrorException(
            message=f"Failed to create model instance: {e}"
        )
    return model_instance


def _validate_local_devices(
    instance: ModelInstance, worker_id: int, workloads: List[ModelInstanceWorkload]
) -> None:
    if workloads and workloads[0].component is not None:
        if workloads[0].component.kind == "vllm_hybrid":
            if len(workloads) != 1:
                raise BadRequestException(
                    message="A Worker must report exactly one Hybrid component"
                )
            return
        engines = [w for w in workloads if w.component.kind == "sglang_engine"]
        smgs = [w for w in workloads if w.component.kind == "sglang_smg"]
        primary = worker_id == instance.worker_id
        if (
            len(engines) != 1
            or len(smgs) != int(primary)
            or (engines[0].component.api_port is not None) != primary
        ):
            raise BadRequestException(
                message="Invalid local SGLang component allocation"
            )
        return
    match = get_model_instance_worker_match(instance, worker_id=worker_id)
    allocated = set(instance.gpu_indexes or []) if match.is_main_worker else set()
    for index in match.subordinate_worker_indexes:
        allocated.update(
            instance.distributed_servers.subordinate_workers[index].gpu_indexes or []
        )
    reported = {
        index
        for item in workloads
        for placement in item.dp_rank_placements
        for index in placement.gpu_indexes
    }
    if reported != allocated:
        raise BadRequestException(
            message="Rank devices must match the Worker's allocation"
        )


def _validate_complete_manifest(
    instance: ModelInstance, workloads: List[ModelInstanceWorkload]
) -> None:
    # Partial registration is expected: a headless Worker may report before
    # the Worker hosting its main API. Check completeness only once all report.
    if {item.worker_id for item in workloads} != set(member_worker_ids(instance)):
        return
    if workloads and workloads[0].component is not None:
        for worker_id in member_worker_ids(instance):
            _validate_local_devices(
                instance, worker_id, [w for w in workloads if w.worker_id == worker_id]
            )
        return
    nodes = {}
    for item in workloads:
        for placement in item.dp_rank_placements:
            nodes.setdefault(placement.dp_rank, set()).add(placement.node_rank)
    if set(nodes) != set(range(len(nodes))) or any(
        ranks != set(range(len(ranks))) for ranks in nodes.values()
    ):
        raise BadRequestException(
            message="Complete rank placements must be contiguous and include each main"
        )


def _merge_component_observation(instance, item, old) -> None:
    """Worker observations cannot replace the Server's component recovery intent."""
    component = item.component
    if component is None:
        return
    if old is None:
        if (
            component.attempt != 0
            or component.stop_requested
            or component.last_restart_time is not None
        ):
            raise ConflictException(
                message="Only the Server may initialize SMG recovery"
            )
    else:
        component.stop_requested = old.component.stop_requested
        component.last_restart_time = old.component.last_restart_time
    if component.api_port is not None and (
        instance.state == ModelInstanceStateEnum.ERROR
        or instance.draining_since is not None
    ):
        component.ready = False


def _apply_workload_observations(local, observations):
    observed = {item.name: item for item in observations}
    if len(observed) != len(observations) or set(observed) != {
        item.name for item in local
    }:
        raise ConflictException(
            message="Observations must match registered local workloads"
        )
    workloads = []
    for old in local:
        observation = observed[old.name]
        item = old.model_copy(deep=True)
        item.state = observation.state
        if item.component is not None:
            if observation.component_attempt != item.component.attempt:
                raise ConflictException(
                    message="Observation does not match the current component attempt"
                )
            if (
                observation.rank_readiness
                or (
                    item.component.api_port is None
                    and observation.component_ready is not None
                )
                or (
                    item.component.api_port is not None
                    and observation.component_ready is None
                )
            ):
                raise BadRequestException(
                    message="Invalid component readiness observation"
                )
            item.component.ready = observation.component_ready
        else:
            mains = {p.dp_rank for p in item.dp_rank_placements if p.node_rank == 0}
            if set(observation.rank_readiness) != mains or (
                observation.component_ready is not None
                or observation.component_attempt is not None
            ):
                raise BadRequestException(message="Invalid rank readiness observation")
            for placement in item.dp_rank_placements:
                if placement.node_rank == 0:
                    placement.ready = observation.rank_readiness[placement.dp_rank]
        workloads.append(item)
    try:
        return [
            ModelInstanceWorkload.model_validate(item.model_dump())
            for item in workloads
        ]
    except ValueError as exc:
        raise BadRequestException(message=str(exc)) from exc


def _validate_reported_workloads(worker_id, local, incoming, registration):
    if any(item.worker_id != worker_id for item in incoming):
        raise ForbiddenException(message="A Worker may only report its own workloads")
    if local and workload_topology(local) != workload_topology(incoming):
        raise ConflictException(
            message="Registered workload topology is immutable within a restart_count"
        )
    if not registration or not local:
        return
    exclude = {'component': {'stop_requested', 'last_restart_time'}}
    if [item.model_dump(exclude=exclude) for item in local] != [
        item.model_dump(exclude=exclude) for item in incoming
    ]:
        raise ConflictException(message="Use observations for registered workloads")


def _confirm_serving_path_observation(servers, worker, report, local_workloads):
    # A full registration may replay the stored readiness. Only a runtime
    # observation can confirm the registered owner's APIs after a disconnect.
    if (
        worker is not None
        and worker.id in servers.maintenance_pending_worker_ids
        and report.observations
        and report.state != ModelInstanceStateEnum.ERROR
        and not inference_proxy_unavailable(worker)
        and managed_worker_observed_ready(local_workloads, worker.id)
    ):
        servers.maintenance_pending_worker_ids.remove(worker.id)


def _claim_smg_create(instance, worker_id, local, attempt) -> DistributedServers:
    """Consume one pending Router attempt under the instance row lock."""
    servers = instance.distributed_servers
    if (
        worker_id != instance.worker_id
        or instance.state != ModelInstanceStateEnum.STARTING
        or instance.draining_since is not None
        or instance.deleted_at is not None
        or servers.stop_requested
        or servers.smg_create_attempt == attempt
        or not any(
            w.component is not None
            and w.component.kind == "sglang_smg"
            and w.component.attempt == attempt
            and not w.component.stop_requested
            and w.state == ModelInstanceWorkloadStateEnum.PENDING
            for w in local
        )
    ):
        raise ConflictException(message="SMG attempt is not available for creation")
    return servers.model_copy(update={"smg_create_attempt": attempt})


def _merge_workload_report(
    instance: ModelInstance,
    ctx: TenantContext,
    report: ModelInstanceMemberReport,
    current_worker: Optional[Worker] = None,
) -> DistributedServers:
    """Validate and merge a local report while the caller holds the instance row lock."""
    worker = ctx.user.worker
    if ctx.user.kind != PrincipalType.SYSTEM or worker is None:
        raise ForbiddenException(
            message="Workload reports require a bound Worker principal"
        )
    if worker.cluster_id != instance.cluster_id or worker.id not in member_worker_ids(
        instance
    ):
        raise ForbiddenException(
            message="Worker is not assigned to this instance and cluster"
        )
    stored = get_model_instance_workloads(instance)
    if stored is None:
        raise ConflictException(
            message="Legacy instances do not accept workload reports"
        )
    if report.restart_count != (instance.restart_count or 0):
        raise ConflictException(
            message="Workload report does not match the current restart_count"
        )
    local = get_model_instance_workloads(instance, worker.id)
    if report.workloads is not None:
        workloads = [
            ModelInstanceWorkload.model_validate(item.model_dump())
            for item in report.workloads
        ]
    elif report.observations is not None:
        workloads = _apply_workload_observations(local, report.observations)
    else:
        attempt = report.smg_create_attempt
        return (
            instance.distributed_servers
            if attempt is None
            else _claim_smg_create(instance, worker.id, local, attempt)
        )
    _validate_reported_workloads(
        worker.id, local, workloads, report.workloads is not None
    )
    terminal = {
        ModelInstanceWorkloadStateEnum.STOPPED,
        ModelInstanceWorkloadStateEnum.FAILED,
    }
    previous = {item.name: item for item in local}
    for item in workloads:
        old = previous.get(item.name)
        _merge_component_observation(instance, item, old)
        if (
            old
            and old.state in terminal
            and item.state not in (old.state, ModelInstanceWorkloadStateEnum.STOPPED)
        ):
            raise ConflictException(
                message="A terminal workload cannot restart within the same generation"
            )
        if (
            instance.state == ModelInstanceStateEnum.ERROR
            or instance.draining_since is not None
        ):
            for placement in item.dp_rank_placements:
                if placement.node_rank == 0:
                    placement.ready = False
    if local or workloads:
        _validate_local_devices(instance, worker.id, workloads)
    incoming = {item.name: item for item in workloads}
    merged = [
        incoming[item.name] if item.worker_id == worker.id else item for item in stored
    ]
    merged.extend(item for item in workloads if item.name not in previous)
    try:
        servers = DistributedServers.model_validate(
            {**instance.distributed_servers.model_dump(), "workloads": merged}
        )
    except ValueError as exc:
        raise BadRequestException(message=str(exc)) from exc
    _validate_complete_manifest(instance, servers.workloads)
    _confirm_serving_path_observation(servers, current_worker, report, workloads)
    return servers


def _managed_preparation_fields(instance, worker_id, preparation) -> dict:
    """Publish one Worker's preparation without replacing its allocation or tasks."""
    if (
        get_model_instance_workloads(instance, worker_id)
        or instance.draining_since is not None
        or instance.state
        not in (
            ModelInstanceStateEnum.SCHEDULED,
            ModelInstanceStateEnum.INITIALIZING,
            ModelInstanceStateEnum.DOWNLOADING,
            ModelInstanceStateEnum.STARTING,
        )
    ):
        raise ConflictException(
            message="Instance is no longer preparing this generation"
        )
    ports = {
        key: getattr(preparation, key)
        for key in ("port", "ports", "named_ports")
        if getattr(preparation, key) is not None
    }
    if worker_id != instance.worker_id:
        if not instance.ports:
            raise ConflictException(message="Wait for the primary port allocation")
        if ports:
            raise ForbiddenException(
                message="Only the primary may publish shared ports"
            )
        servers = instance.distributed_servers.model_copy(deep=True)
        subordinate = next(
            w for w in servers.subordinate_workers if w.worker_id == worker_id
        )
        subordinate.pid = preparation.pid
        subordinate.ports = list(instance.ports or [])
        subordinate.state = ModelInstanceStateEnum.INITIALIZING
        return {"distributed_servers": servers}
    if ports:
        if instance.ports and any(
            getattr(instance, key) != value for key, value in ports.items()
        ):
            raise ConflictException(message="Published preparation ports are immutable")
        if not instance.ports and (
            not preparation.ports or preparation.port not in preparation.ports
        ):
            raise BadRequestException(
                message="Preparation must publish a complete port allocation"
            )
    elif not instance.ports:
        raise BadRequestException(
            message="Preparation requires a published port allocation"
        )
    source = dict(ports)
    if preparation.pid is not None:
        source["pid"] = preparation.pid
    if instance.state == ModelInstanceStateEnum.SCHEDULED:
        source["state"] = ModelInstanceStateEnum.INITIALIZING
    return source


def _validate_sglang_component_layout(
    instance, model, workloads, *, backend_family: Optional[str] = None
) -> None:
    """Match component APIs and logical DP to the selected ordinary Engine."""
    from gpustack.utils.model_instance_workers import (
        sglang_routing_plan,
        sglang_smg_mode,
    )

    try:
        if instance.role is not None or not sglang_smg_mode(
            model, backend_family=backend_family, instance=instance
        ):
            raise ValueError("Components require ordinary multi-rank SGLang DP/DPA")
        expected_dp = sglang_routing_plan(
            model, instance=instance, backend_family=backend_family
        ).ranks
    except ValueError as exc:
        raise BadRequestException(message=str(exc)) from exc
    for workload in workloads:
        component = workload.component
        if component is None:
            raise BadRequestException(message="Mixed component/rank report")
        if component.kind == "sglang_engine" and component.api_port is not None:
            if component.api_port != instance.port or component.dp_size != expected_dp:
                raise BadRequestException(
                    message="Engine API/DP size differs from allocation"
                )
        if any(
            port is not None and port not in (instance.ports or [])
            for port in (component.api_port, component.metrics_port)
        ):
            raise BadRequestException(message="Component port was not reserved")


def _validate_hybrid_component_layout(
    instance, model, workloads, *, backend_family: Optional[str] = None
) -> None:
    """Match each shared API to its allocated rank owner and local DP count."""
    family = require_backend_family(
        get_backend(model), backend_family, role=instance.role
    )
    try:
        if (
            family != BackendEnum.VLLM
            or vllm_lb_mode(model.backend_parameters) != "hybrid"
        ):
            raise ValueError("Hybrid components require vLLM Hybrid-LB")
    except ValueError as exc:
        raise BadRequestException(message=str(exc)) from exc
    api = (instance.named_ports or {}).get("_vllm_external_api")
    if api is None or api.count != 1 or api.base not in (instance.ports or []):
        raise BadRequestException(message="Hybrid API port was not reserved")
    for workload in workloads:
        component = workload.component
        if component is None or component.kind != "vllm_hybrid":
            raise BadRequestException(message="Mixed Hybrid component report")
        members = [instance] + list(
            instance.distributed_servers.subordinate_workers or []
        )
        try:
            index = [member.worker_id for member in members].index(workload.worker_id)
            counts = [len(member.gpu_indexes or []) for member in members]
            topology = managed_lb_parallelism(model.backend_parameters, counts)
            fragments = external_lb_fragments(counts, topology, index)
        except ValueError as exc:
            raise BadRequestException(message=str(exc)) from exc
        owns_api = fragments[0].node_rank == 0
        expected = (api.base, len(fragments)) if owns_api else (None, None)
        if (component.api_port, component.dp_size) != expected:
            raise BadRequestException(
                message="Hybrid API/local DP differs from allocation"
            )


async def _validate_workload_layout(session, instance, workloads) -> None:
    """Validate a first registration against the allocated, deterministic layout."""
    if not workloads or get_model_instance_workloads(instance, workloads[0].worker_id):
        return
    model = await _launch_model(session, instance)
    revision_id = getattr(instance, "pd_revision_id", None)
    if revision_id is not None:
        model = await load_pd_execution_model(session, model, revision_id)
    elif await model_members_stale(session, model, [instance]):
        raise ConflictException(
            message="The deployment configuration changed before registration"
        )
    model = role_effective_model(model, instance.role)
    backend = get_backend(model)
    family = backend
    if instance.role != 'router':
        family = frozen_backend_family(model) or await resolve_backend_family_name(
            session, backend, model.owner_principal_id, cached=False
        )
    if (
        family == BackendEnum.VLLM
        and vllm_lb_mode(model.backend_parameters) == "hybrid"
    ):
        _validate_hybrid_component_layout(
            instance, model, workloads, backend_family=family
        )
        return
    if any(w.component is not None for w in workloads):
        if workloads[0].component.kind == "vllm_hybrid":
            _validate_hybrid_component_layout(
                instance, model, workloads, backend_family=family
            )
        else:
            _validate_sglang_component_layout(
                instance, model, workloads, backend_family=family
            )
        return
    _validate_external_rank_layout(instance, model, workloads, backend_family=family)


def _validate_external_rank_layout(
    instance, model, workloads, *, backend_family: Optional[str] = None
) -> None:
    """Match rank devices and APIs to the allocated External-LB layout."""
    family = require_backend_family(
        get_backend(model), backend_family, role=instance.role
    )
    if family != BackendEnum.VLLM or vllm_lb_mode(model.backend_parameters) not in (
        "external",
        "multi_port_external",
    ):
        if instance.role != 'router' and "_vllm_external_api" in (
            instance.named_ports or {}
        ):
            raise ConflictException(
                message="The vLLM configuration changed before rank registration"
            )
        return
    members = [instance] + list(instance.distributed_servers.subordinate_workers or [])
    counts = [len(w.gpu_indexes or []) for w in members]
    worker_id = workloads[0].worker_id
    index = [w.worker_id for w in members].index(worker_id)
    try:
        topology = managed_lb_parallelism(model.backend_parameters, counts)
        fragments = external_lb_fragments(counts, topology, index)
    except ValueError as exc:
        raise BadRequestException(message=str(exc)) from exc
    devices = sorted(members[index].gpu_indexes)
    api = (instance.named_ports or {}).get("_vllm_external_api")
    expected = {
        (f.dp_rank, f.node_rank): (
            [devices[i] for i in f.positions],
            api.base + f.dp_rank if api and f.node_rank == 0 else None,
        )
        for f in fragments
    }
    actual = {
        (p.dp_rank, p.node_rank): (p.gpu_indexes, p.api_port)
        for w in workloads
        for p in w.dp_rank_placements
    }
    if api is None or api.count != topology.dp or actual != expected:
        raise BadRequestException(
            message="Rank placements do not match the allocated External-LB layout"
        )


def _merge_legacy_stop_report(instance, ctx, report, current_worker):
    guard = model_instance_legacy_stop(instance)
    worker = ctx.user.worker
    if (
        ctx.user.kind != PrincipalType.SYSTEM
        or worker is None
        or current_worker is None
        or current_worker.deleted_at is not None
        or current_worker.system_principal_id != ctx.user.id
        or current_worker.cluster_id != instance.cluster_id
        or current_worker.state not in ("ready", "maintenance")
        or current_worker.unreachable
        or guard is None
        or worker.id not in guard.worker_ids
        or guard.worker_principal_ids.get(worker.id) != ctx.user.id
    ):
        raise ForbiddenException(
            message="Stop confirmation requires the frozen bound Worker identity"
        )
    if (
        report.token != guard.token
        or report.restart_count != guard.restart_count
        or (instance.restart_count or 0) != guard.restart_count
        or set(member_worker_ids(instance)) != set(guard.worker_ids)
        or (
            instance.draining_since is None
            and instance.state != ModelInstanceStateEnum.ERROR
        )
    ):
        raise ConflictException(
            message="Stop confirmation does not match the current stop barrier"
        )
    servers = instance.distributed_servers.model_copy(deep=True)
    if report.refused is not None:
        return servers
    servers.legacy_stop.confirmed_worker_ids = sorted(
        set(guard.confirmed_worker_ids) | {worker.id}
    )
    return servers


def _legacy_stop_fields(instance, ctx, report, current_worker):
    servers = _merge_legacy_stop_report(instance, ctx, report, current_worker)
    source = {"distributed_servers": servers}
    if report.refused is not None:
        message = report.refused
        if not message.startswith(STOP_OBSTACLES):
            message = f"{EVICTION_REFUSED}: {message}"
        source["state_message"] = message
    return source


def _preserve_router_identity(
    instance: ModelInstance,
    update: ModelInstanceUpdate,
    reporting_worker_id: Optional[int],
) -> None:
    if instance.role == RoleNameEnum.ROUTER.value:
        _validate_router_worker_update(instance, update, reporting_worker_id)
        if update.name != instance.name:
            raise ConflictException(message="Router workload name is server-owned")
        if update.role != instance.role:
            raise ConflictException(message="Router role is server-owned")
        update.computed_resource_claim = instance.computed_resource_claim
    elif instance.role == KV_CONDUCTOR_ROLE:
        if update.role != instance.role:
            raise ConflictException(message="KV Conductor role is server-owned")
        update.computed_resource_claim = instance.computed_resource_claim
    elif getattr(update.computed_resource_claim, 'cpu_millicores', None) is not None:
        raise BadRequestException(
            message="Router CPU reservations are made by the scheduler"
        )
    if update.name != instance.name and is_router_recovery_workload_name(update.name):
        raise BadRequestException(message="Router recovery workload names are reserved")


def _validate_worker_snapshot_assignment(
    instance: ModelInstance,
    update: ModelInstanceUpdate,
    reporting_worker,
) -> None:
    if reporting_worker is None:
        return
    worker_cluster_id = getattr(reporting_worker, "cluster_id", None)
    if (
        worker_cluster_id is not None
        and instance.cluster_id is not None
        and worker_cluster_id != instance.cluster_id
    ) or reporting_worker.id not in member_worker_ids(instance):
        raise ConflictException(message="Report does not match the active assignment")
    if (
        "worker_id" in update.model_fields_set
        and update.worker_id != instance.worker_id
    ):
        raise ConflictException(message="Worker assignment is server-owned")
    if _has_stale_restart_count(instance, update):
        raise ConflictException(
            message="Report does not match the current restart_count"
        )


def _has_stale_restart_count(
    instance: ModelInstance, update: ModelInstanceUpdate
) -> bool:
    return "restart_count" in update.model_fields_set and (
        update.restart_count or 0
    ) < (instance.restart_count or 0)


def _preserve_worker_identity_fields(
    instance: ModelInstance,
    update: ModelInstanceUpdate,
    reporting_worker_id: Optional[int] = None,
) -> None:
    if reporting_worker_id is None:
        return
    for field in (
        "worker_id",
        "worker_name",
        "worker_ip",
        "worker_advertise_address",
        "worker_ifname",
    ):
        setattr(update, field, getattr(instance, field))


_GPU_BINDING_FIELDS = (
    "gpu_type",
    "gpu_indexes",
    "gpu_addresses",
    "computed_resource_claim",
)


def _gpu_binding_fields_changed(stored, incoming) -> bool:
    return any(
        getattr(incoming, field) != getattr(stored, field)
        for field in _GPU_BINDING_FIELDS
    )


def _restore_gpu_binding_fields(stored, target) -> None:
    for field in _GPU_BINDING_FIELDS:
        setattr(target, field, getattr(stored, field))


def _take_over_start_without_sleep(target, reported) -> None:
    """Note in the stored claim that the Worker starts a replica without the options
    for sleep.

    Only the Worker learns that the engine does not know them. It never turns them on,
    so a report from before that does not take it back.
    """
    claim = target.computed_resource_claim
    if claim is None or reported is None:
        return
    if claim.pool_sleep and reported.pool_sleep is False:
        target.computed_resource_claim = claim.model_copy(update={"pool_sleep": False})
    elif target.gpu_type == "cann" and reported.native_sleep_disabled is True:
        target.computed_resource_claim = claim.model_copy(
            update={"native_sleep_disabled": True}
        )


def _has_valid_rekey_devices(target) -> bool:
    indexes = getattr(target, "gpu_indexes", None)
    addresses = getattr(target, "gpu_addresses", None)
    if not indexes or not addresses:
        return False
    if any(
        isinstance(index, bool) or not isinstance(index, int) or index < 0
        for index in indexes
    ) or len(set(indexes)) != len(indexes):
        return False
    return all(
        isinstance(addr, str) and bool(addr.strip()) for addr in addresses
    ) and len(set(addresses)) == len(addresses)


def _expected_per_card_vram_values(
    stored_vram: Dict[int, int], expected_cards: int
) -> List[int]:
    if len(stored_vram) == expected_cards:
        return [stored_vram[key] for key in sorted(stored_vram)]
    total_stored = sum(stored_vram.values())
    base, rem = divmod(total_stored, expected_cards)
    return [base + (1 if pos < rem else 0) for pos in range(expected_cards)]


def _vram_rekey_preserves_reservation(
    stored_vram: Dict[int, int],
    incoming_vram: Optional[Dict[int, int]],
    incoming_indexes: List[int],
    expected_cards: int,
) -> bool:
    if (
        not incoming_vram
        or len(incoming_indexes) != expected_cards
        or set(incoming_vram.keys()) != set(incoming_indexes)
    ):
        return False
    expected_values = _expected_per_card_vram_values(stored_vram, expected_cards)
    return sorted(incoming_vram.values()) == sorted(expected_values)


def _preserve_resource_snapshot(
    instance: ModelInstance, update: ModelInstanceUpdate | ModelInstanceMemberReport
) -> None:
    """Keep placement fields even when an older Worker reports a partial claim."""
    if instance.role is not None:
        return
    stored = instance.computed_resource_claim
    claim = update.computed_resource_claim
    if claim is None:
        if stored is not None and stored.non_model_workload is not None:
            update.model_fields_set.discard("computed_resource_claim")
        return

    claim.non_model_workload = getattr(stored, "non_model_workload", None)
    claim.cpu = getattr(stored, "cpu", None)
    claim.gpu_type_selector = getattr(stored, "gpu_type_selector", None)
    if claim.non_model_workload:
        claim.ram = stored.ram


def _claim_non_vram_matches(stored_claim, incoming_claim) -> bool:
    return incoming_claim is not None and incoming_claim.model_copy(
        update={"vram": None}
    ) == stored_claim.model_copy(update={"vram": None})


def _is_valid_gpu_type_selector_rekey(stored, incoming) -> bool:
    if incoming.gpu_type != stored.gpu_type or not _has_valid_rekey_devices(incoming):
        return False
    stored_claim = stored.computed_resource_claim
    incoming_claim = incoming.computed_resource_claim
    stored_addresses = getattr(stored, "gpu_addresses", None) or []
    if stored_claim is None:
        return (
            incoming_claim is None
            and (
                not stored_addresses
                or len(incoming.gpu_addresses) == len(stored_addresses)
            )
            and len(incoming.gpu_indexes) <= len(incoming.gpu_addresses)
        )
    if not _claim_non_vram_matches(stored_claim, incoming_claim):
        return False
    stored_vram = stored_claim.vram or {}
    if not stored_vram:
        return (
            incoming_claim.vram == stored_claim.vram
            and (
                not stored_addresses
                or len(incoming.gpu_addresses) == len(stored_addresses)
            )
            and len(incoming.gpu_indexes) <= len(incoming.gpu_addresses)
        )
    expected_cards = max(len(stored_vram), len(stored_addresses))
    if len(incoming.gpu_addresses) != expected_cards:
        return False
    return _vram_rekey_preserves_reservation(
        stored_vram, incoming_claim.vram, incoming.gpu_indexes, expected_cards
    )


def _is_collapsed_multi_card_rekey(stored, incoming) -> bool:
    incoming_indexes = getattr(incoming, "gpu_indexes", None) or []
    incoming_addresses = getattr(incoming, "gpu_addresses", None) or []
    if len(incoming_indexes) != 1 or len(incoming_addresses) <= 1:
        return False
    if incoming.gpu_type != stored.gpu_type or not _has_valid_rekey_devices(incoming):
        return False
    stored_claim = stored.computed_resource_claim
    incoming_claim = incoming.computed_resource_claim
    if stored_claim is None or not _claim_non_vram_matches(
        stored_claim, incoming_claim
    ):
        return False
    stored_vram = stored_claim.vram or {}
    if not stored_vram:
        return False
    stored_addresses = getattr(stored, "gpu_addresses", None) or []
    expected_cards = max(len(stored_vram), len(stored_addresses))
    return (
        expected_cards > 1
        and len(incoming_addresses) == expected_cards
        and incoming_claim.vram == {incoming_indexes[0]: sum(stored_vram.values())}
    )


def _resolve_rekey_device_indexes(
    gpu_devices, addresses: Sequence[str], gpu_type: Optional[str]
) -> Optional[List[int]]:
    devices = gpu_devices or []
    index_by_uuid = {
        d.uuid: d.index
        for d in devices
        if getattr(d, "uuid", None)
        and getattr(d, "index", None) is not None
        and not isinstance(d.index, bool)
        and d.index >= 0
        and (not gpu_type or not getattr(d, "type", None) or d.type == gpu_type)
    }
    resolved = [index_by_uuid[uuid] for uuid in addresses if uuid in index_by_uuid]
    if len(resolved) != len(addresses) or len(set(resolved)) != len(addresses):
        return None
    return resolved


async def _load_rekey_resolved_indexes(
    session,
    reporting_worker,
    current_worker,
    addresses: Sequence[str],
    gpu_type: Optional[str],
) -> Optional[List[int]]:
    worker = (
        current_worker
        if current_worker is not None
        else await Worker.one_by_id(session, reporting_worker.id, refresh=True)
    )
    devices = getattr(getattr(worker, "status", None), "gpu_devices", None)
    return _resolve_rekey_device_indexes(devices, addresses, gpu_type)


def _normalize_collapsed_rekey_target(
    stored, incoming, resolved_indexes: List[int]
) -> bool:
    expected_cards = max(
        len(stored.computed_resource_claim.vram),
        len(getattr(stored, "gpu_addresses", None) or []),
    )
    if (
        len(resolved_indexes) != expected_cards
        or incoming.gpu_indexes[0] not in resolved_indexes
    ):
        return False
    expected_values = _expected_per_card_vram_values(
        stored.computed_resource_claim.vram, expected_cards
    )
    incoming.gpu_indexes = resolved_indexes
    incoming.computed_resource_claim = incoming.computed_resource_claim.model_copy(
        update={"vram": dict(zip(resolved_indexes, expected_values))}
    )
    return True


def _reporting_worker_rekey_pair(
    instance: ModelInstance,
    update: ModelInstanceUpdate,
    reporting_worker_id: int,
) -> Tuple[Optional[object], Optional[object]]:
    if reporting_worker_id == instance.worker_id:
        return instance, update
    stored_subs = (
        instance.distributed_servers.subordinate_workers
        if instance.distributed_servers is not None
        else None
    )
    incoming_subs = (
        update.distributed_servers.subordinate_workers
        if update.distributed_servers is not None
        else None
    )
    if not stored_subs or not incoming_subs:
        return None, None
    if [sw.worker_id for sw in incoming_subs] != [sw.worker_id for sw in stored_subs]:
        return None, None
    for stored_sw, incoming_sw in zip(stored_subs, incoming_subs):
        if stored_sw.worker_id == reporting_worker_id:
            return stored_sw, incoming_sw
    return None, None


async def _resolve_effective_gpu_type_selector(
    session,
    model_instance: ModelInstance,
    model: Optional[Model],
) -> Tuple[Optional[Model], bool]:
    if model is None:
        model = await Model.one_by_id(session, model_instance.model_id, refresh=True)
    if model is None:
        return None, False
    effective_source = model
    revision_id = getattr(model_instance, "pd_revision_id", None)
    if revision_id is not None:
        try:
            effective_source = await load_pd_execution_model(
                session, model, revision_id
            )
        except ConflictException:
            return model, False
    effective = role_effective_model(effective_source, model_instance.role)
    return model, instance_gpu_type_selector(model_instance, effective) is not None


async def _resolve_allow_dynamic_vgpu_rekey(
    session,
    model_instance: ModelInstance,
    model_instance_in: ModelInstanceUpdate,
    reporting_worker,
    model: Optional[Model],
    *,
    current_worker=None,
) -> Tuple[Optional[Model], bool]:
    # Only models/roles with gpu_type_selector receive device-plugin GPU
    # assignments after scheduling and legitimately re-key their own devices.
    if _has_stale_restart_count(model_instance, model_instance_in):
        return model, False
    stored_target, incoming_target = _reporting_worker_rekey_pair(
        model_instance, model_instance_in, reporting_worker.id
    )
    if stored_target is None:
        return model, False
    collapsed = _is_collapsed_multi_card_rekey(stored_target, incoming_target)
    if not collapsed and not _gpu_binding_fields_changed(
        stored_target, incoming_target
    ):
        return model, False
    direct = not collapsed and _is_valid_gpu_type_selector_rekey(
        stored_target, incoming_target
    )
    if not direct and not collapsed:
        return model, False
    model, has_selector = await _resolve_effective_gpu_type_selector(
        session, model_instance, model
    )
    if not has_selector:
        return model, False
    resolved = await _load_rekey_resolved_indexes(
        session,
        reporting_worker,
        current_worker,
        incoming_target.gpu_addresses,
        stored_target.gpu_type,
    )
    if resolved is None:
        return model, False
    if collapsed:
        return model, _normalize_collapsed_rekey_target(
            stored_target, incoming_target, resolved
        )
    return model, set(incoming_target.gpu_indexes) == set(resolved)


def _preserve_subordinate_bindings(
    instance: ModelInstance,
    update: ModelInstanceUpdate,
    reporting_worker_id: int,
    *,
    allow_dynamic_vgpu_rekey: bool = False,
) -> None:
    stored_servers = instance.distributed_servers
    if stored_servers is None or not stored_servers.subordinate_workers:
        if update.distributed_servers is not None:
            if stored_servers is None:
                update.distributed_servers = None
            else:
                update.distributed_servers.subordinate_workers = (
                    [] if stored_servers.subordinate_workers is not None else None
                )
        return
    stored_subs = stored_servers.subordinate_workers
    if update.distributed_servers is None:
        if "distributed_servers" in update.model_fields_set:
            update.distributed_servers = stored_servers.model_copy(deep=True)
        return
    incoming_subs = update.distributed_servers.subordinate_workers
    if incoming_subs is None or [sw.worker_id for sw in incoming_subs] != [
        sw.worker_id for sw in stored_subs
    ]:
        update.distributed_servers.subordinate_workers = [
            sw.model_copy(deep=True) for sw in stored_subs
        ]
        return
    for stored_sw, incoming_sw in zip(stored_subs, incoming_subs):
        for field in ("worker_id", "worker_name", "worker_ip", "worker_ifname"):
            setattr(incoming_sw, field, getattr(stored_sw, field))
        if not (
            allow_dynamic_vgpu_rekey
            and reporting_worker_id == stored_sw.worker_id
            and _is_valid_gpu_type_selector_rekey(stored_sw, incoming_sw)
        ):
            _restore_gpu_binding_fields(stored_sw, incoming_sw)


def _preserve_worker_binding_fields(
    instance: ModelInstance,
    update: ModelInstanceUpdate,
    reporting_worker_id: Optional[int],
    *,
    allow_dynamic_vgpu_rekey: bool = False,
) -> None:
    """Keep bound Worker PUT snapshots from mutating scheduler-owned bindings."""
    if reporting_worker_id is None:
        return
    _preserve_worker_identity_fields(instance, update, reporting_worker_id)
    if not (
        allow_dynamic_vgpu_rekey
        and reporting_worker_id == instance.worker_id
        and _is_valid_gpu_type_selector_rekey(instance, update)
    ):
        reported = update.computed_resource_claim
        _restore_gpu_binding_fields(instance, update)
        if reporting_worker_id == instance.worker_id:
            _take_over_start_without_sleep(update, reported)

    _preserve_subordinate_bindings(
        instance,
        update,
        reporting_worker_id,
        allow_dynamic_vgpu_rekey=allow_dynamic_vgpu_rekey,
    )


def _preserve_managed_fields(
    instance: ModelInstance,
    update: ModelInstanceUpdate,
    *,
    legacy: bool = False,
    reporting_worker_id: Optional[int] = None,
    reporting_worker=None,
    allow_dynamic_vgpu_rekey: bool = False,
) -> None:
    """Keep ordinary instance snapshots from changing managed runtime ownership."""
    reporting_worker_id = (
        reporting_worker_id
        if reporting_worker_id is not None
        else getattr(reporting_worker, "id", None)
    )
    stored = get_model_instance_workloads(instance)
    incoming = get_model_instance_workloads(update)
    guard = model_instance_legacy_stop(instance)
    rejection = router_cpu_rejection(instance)
    _preserve_router_identity(instance, update, reporting_worker_id)
    _validate_worker_snapshot_assignment(instance, update, reporting_worker)
    if (
        update.distributed_servers is None
        and instance.distributed_servers is not None
        and (
            instance.distributed_servers.group_recovery is not None
            or instance.distributed_servers.sglang_routing_plan is not None
            or instance.distributed_servers.vllm_executor_backend is not None
        )
    ):
        update.distributed_servers = instance.distributed_servers.model_copy(deep=True)
    if update.distributed_servers is not None:
        for field, label in (
            ("group_recovery", "Recovery policy"),
            ("recovery_backend", "Recovery backend"),
            ("sglang_routing_plan", "SGLang routing plan"),
            ("vllm_executor_backend", "vLLM executor"),
        ):
            stored_value = getattr(instance.distributed_servers, field, None)
            reported = getattr(update.distributed_servers, field)
            if reported is not None and reported != stored_value:
                raise ConflictException(message=f"{label} is server-owned")
            setattr(update.distributed_servers, field, stored_value)
        update.distributed_servers.stop_epoch = getattr(
            instance.distributed_servers, "stop_epoch", None
        )
    if (
        update.distributed_servers is not None
        and update.distributed_servers.stop_requested
        and not (
            instance.distributed_servers is not None
            and instance.distributed_servers.stop_requested
        )
    ):
        raise ConflictException(message="Stop requests are server-owned")
    if (
        model_instance_legacy_stop(update) is not None
        and model_instance_legacy_stop(update) != guard
    ):
        raise ConflictException(message="Stop barriers are server-owned")
    if getattr(update.distributed_servers, 'router_cpu_rejection', None) not in (
        None,
        rejection,
    ):
        raise ConflictException(message="Router recovery is server-owned")
    if getattr(update.distributed_servers, 'smg_create_attempt', None) not in (
        None,
        getattr(instance.distributed_servers, 'smg_create_attempt', None),
    ):
        raise ConflictException(message="SMG creation requires a workload report")
    if incoming is not None and incoming != stored:
        raise ConflictException(
            message="Workloads can only be changed through workload_report"
        )
    if legacy:
        for field in (
            'restart_count',
            'last_restart_time',
            'state',
            'state_message',
            'pid',
            'port',
            'ports',
            'named_ports',
            'draining_since',
            'gpu_type',
            'gpu_indexes',
            'gpu_addresses',
            'computed_resource_claim',
        ):
            setattr(update, field, getattr(instance, field))
        _preserve_worker_identity_fields(instance, update, reporting_worker_id)
        update.distributed_servers = instance.distributed_servers
        update.model_fields_set.discard('model_config_snapshot')
        update.model_config_snapshot = None
        return
    if (
        stored is None
        and guard is None
        and (rejection is None or instance.worker_id is not None)
    ):
        _preserve_worker_binding_fields(
            instance,
            update,
            reporting_worker_id,
            allow_dynamic_vgpu_rekey=allow_dynamic_vgpu_rekey,
        )
        _preserve_router_recovery_history(
            instance, update, rejection, reporting_worker_id
        )
        # A snapshot may be older than the drain, or than its end. The Server
        # alone withdraws a replica and takes it back.
        update.draining_since = instance.draining_since
        return
    # A legacy snapshot may omit the manifest. Preserve it even if the snapshot
    # carries distributed_servers=null or an old subordinate status list.
    update.distributed_servers = instance.distributed_servers
    for field in update.model_fields_set - {"distributed_servers"}:
        if getattr(update, field) != getattr(instance, field):
            raise ConflictException(
                message=f"Managed instance field {field} cannot be changed by a snapshot"
            )


def _validate_router_worker_update(
    instance: ModelInstance,
    update: ModelInstanceUpdate,
    worker_id: Optional[int],
) -> None:
    changes_worker = (
        "worker_id" in update.model_fields_set
        and update.worker_id != instance.worker_id
    )
    current_generation = instance.restart_count or 0
    observed_generation = update.restart_count or 0
    if worker_id is None:
        if changes_worker or (
            "restart_count" in update.model_fields_set
            and observed_generation != current_generation
        ):
            raise ConflictException(message="Router assignment is server-owned")
        return
    if worker_id != instance.worker_id or changes_worker:
        raise ConflictException(message="Report does not match the active Router")

    scheduling = update.state == ModelInstanceStateEnum.SCHEDULED
    # A duplicate restart must not reset a Router that already left SCHEDULED.
    current_round = observed_generation == current_generation and (
        not scheduling or instance.state == ModelInstanceStateEnum.SCHEDULED
    )
    local_restart = (
        instance.state == ModelInstanceStateEnum.ERROR
        and scheduling
        and observed_generation == current_generation + 1
    )
    if not (current_round or local_restart):
        raise ConflictException(message="Report does not match the active Router")


def _preserve_router_recovery_history(
    instance: ModelInstance,
    update: ModelInstanceUpdate,
    rejection: Optional[RouterCPURejection],
    reporting_worker_id: Optional[int],
) -> None:
    if rejection is None:
        return

    servers = (update.distributed_servers or instance.distributed_servers).model_copy()
    running = (
        reporting_worker_id is not None
        and reporting_worker_id == instance.worker_id
        and update.state == ModelInstanceStateEnum.RUNNING
    )
    servers.router_cpu_rejection = None if running else rejection
    update.distributed_servers = servers


def _preserve_download_state(
    instance: ModelInstance, update: ModelInstanceUpdate
) -> None:
    """Preserve controller-owned download results across worker state reports."""
    for field in (
        "download_progress",
        "draft_model_download_progress",
        "resolved_path",
        "draft_model_resolved_path",
        "mounted_loras",
    ):
        setattr(update, field, getattr(instance, field))
    if instance.state in (
        ModelInstanceStateEnum.STARTING,
        ModelInstanceStateEnum.RUNNING,
        ModelInstanceStateEnum.ERROR,
    ) and update.state in (
        ModelInstanceStateEnum.INITIALIZING,
        ModelInstanceStateEnum.DOWNLOADING,
    ):
        # A download snapshot must not undo completion or erase a failure.
        # Runtime updates and explicit restarts (SCHEDULED) remain valid transitions.
        update.state = instance.state
        update.state_message = instance.state_message
    if not update.distributed_servers:
        return
    stored_progress = {
        worker.worker_id: worker.download_progress
        for worker in (
            instance.distributed_servers.subordinate_workers or []
            if instance.distributed_servers
            else []
        )
    }
    for worker in update.distributed_servers.subordinate_workers or []:
        worker.download_progress = stored_progress.get(worker.worker_id)


async def _preserve_model_config_snapshot(session, instance, update, source, ctx):
    """Keep absent startup inputs and fence managed snapshots to the main Worker."""
    snapshot = getattr(update, "model_config_snapshot", None)
    if snapshot is None:
        update.model_fields_set.discard("model_config_snapshot")
        return
    managed = get_model_instance_workloads(instance) is not None or isinstance(
        update, ModelInstanceMemberReport
    )
    worker_id = getattr(getattr(ctx.user, "worker", None), "id", None)
    if getattr(ctx.user, "kind", None) != PrincipalType.SYSTEM or (
        managed and worker_id != instance.worker_id
    ):
        raise ForbiddenException(
            message=(
                "Only the main system Worker can update managed configuration snapshots"
                if managed
                else "Only system principals can update model configuration snapshots"
            )
        )
    servers = instance.distributed_servers
    if has_group_recovery_layout(instance) and servers.group_recovery is not None:
        family = servers.recovery_backend
        if (
            family is None
            and instance.role != 'router'
            and instance.backend
            and not is_built_in_backend(instance.backend)
        ):
            model = await Model.one_by_id(session, instance.model_id, refresh=True)
            if model is None:
                raise ConflictException(
                    message='Model is unavailable for launch policy'
                )
            family = await resolve_backend_family_name(
                session, instance.backend, model.owner_principal_id, cached=False
            )
        if (
            calculate_group_recovery_policy(instance, snapshot, backend_family=family)
            != servers.group_recovery
        ):
            raise ConflictException(
                message='Launch configuration differs from recovery policy'
            )
    if isinstance(source, dict):
        source["model_config_snapshot"] = snapshot


def _member_launch_changed(member, update) -> bool:
    return (
        "state" in update.model_fields_set
        and update.state in _PREPARING_STATES
        and update.state != getattr(member, "state", None)
    ) or (
        (pid := getattr(update, "pid", None)) is not None
        and pid != getattr(member, "pid", None)
    )


def _snapshot_requests_launch(instance, update) -> bool:
    if (
        "restart_count" in update.model_fields_set
        and (update.restart_count or 0) != (instance.restart_count or 0)
    ) or _member_launch_changed(instance, update):
        return True
    old = {
        member.worker_id: member
        for member in (
            instance.distributed_servers.subordinate_workers or []
            if instance.distributed_servers
            else []
        )
    }
    return any(
        _member_launch_changed(old.get(member.worker_id), member)
        for member in (
            update.distributed_servers.subordinate_workers or []
            if update.distributed_servers
            else []
        )
    )


async def _check_runtime_report_launch_binding(
    session, instance, member, report
) -> None:
    if not instance.group_id and getattr(instance, "pd_revision_id", None) is None:
        return
    preparation = report.preparation
    if _member_launch_changed(member, report) or (
        preparation is not None
        and any(
            (value := getattr(preparation, field))
            and value != getattr(member, field, None)
            for field in preparation.model_fields_set
        )
    ):
        await _launch_model(session, instance)


async def _locked_reporting_worker(session, ctx):
    worker = getattr(ctx.user, "worker", None)
    if ctx.user.kind != PrincipalType.SYSTEM or worker is None:
        return None
    return await Worker.one_by_id(session, worker.id, for_update=True, refresh=True)


def _worker_health_snapshot(report, ctx) -> bool:
    """Identify worker health reports that require a locked assignment check."""
    return (
        isinstance(report, ModelInstanceUpdate)
        and (
            report.state == ModelInstanceStateEnum.RUNNING
            or (
                report.state == ModelInstanceStateEnum.ERROR
                and report.state_message == INFERENCE_HEALTH_CHECK_FAILED_MESSAGE
            )
        )
        and get_model_instance_workloads(report) is None
        and ctx.user.kind == PrincipalType.SYSTEM
        and getattr(ctx.user, "worker", None) is not None
    )


def _legacy_readiness_override(instance, worker, reported_state) -> dict:
    if reported_state != ModelInstanceStateEnum.RUNNING:
        return {}
    # A subordinate's full snapshot includes the parent's state, but only
    # the primary can confirm that the inference endpoint is serving. A replica
    # that drains does not come up again, but one whose Worker was away for a
    # moment goes on answering what it has left.
    ends = (
        instance.draining_since is not None
        and instance.state != ModelInstanceStateEnum.UNREACHABLE
    )
    if worker.id != instance.worker_id or ends:
        return {"state": instance.state, "state_message": instance.state_message}
    if inference_proxy_unavailable(worker):
        if instance.state == ModelInstanceStateEnum.ERROR:
            return {"state": instance.state, "state_message": instance.state_message}
        return {
            "state": ModelInstanceStateEnum.UNREACHABLE,
            "state_message": "Worker is unreachable from the server",
        }
    return {}


def _legacy_snapshot_readiness(instance, update, worker):
    if (
        "worker_id" in update.model_fields_set
        and update.worker_id != instance.worker_id
    ) or (
        "restart_count" in update.model_fields_set
        and (update.restart_count or 0) != (instance.restart_count or 0)
    ):
        raise ConflictException(
            message="Readiness report does not match the active assignment"
        )
    if update.state == ModelInstanceStateEnum.ERROR and (
        worker.id != instance.worker_id
        or instance.state != ModelInstanceStateEnum.RUNNING
        or instance.draining_since is not None
        or update.name != instance.name
    ):
        raise ConflictException(
            message="Health probe report does not match the active running instance"
        )
    for key, value in _legacy_readiness_override(
        instance, worker, update.state
    ).items():
        setattr(update, key, value)


def _guard_sleep(instance: ModelInstance, source) -> None:
    """Keep reports from changing whether an engine sleeps.

    The Server alone puts engines to sleep and wakes them. A report that
    changes a sleeping instance's state may only report container failure.
    """
    if isinstance(source, dict):
        state = source.get("state", instance.state)
        source.pop("sleep_status", None)
    else:
        state = source.state if "state" in source.model_fields_set else instance.state
        source.sleep_status = instance.sleep_status
    sleeping = instance.state == ModelInstanceStateEnum.SLEEPING
    if state == instance.state or state is None:
        return
    if sleeping and state != ModelInstanceStateEnum.ERROR:
        raise ConflictException(message="The Server wakes a sleeping instance")
    if state == ModelInstanceStateEnum.SLEEPING:
        raise ConflictException(message="The Server puts instances to sleep")


async def _persist_instance_update(service, instance, source):
    """Suppress duplicate reports after authorization and generation checks."""
    if isinstance(source, dict) and all(
        getattr(instance, key) == value for key, value in source.items()
    ):
        return
    await service.update(instance, source)


@router.put("/{id}", response_model=ModelInstancePublic)
async def update_model_instance(
    session: SessionDep,
    ctx: TenantContextDep,
    id: int,
    model_instance_in: ModelInstanceUpdate,
):
    return await _update_model_instance(session, ctx, id, model_instance_in)


@router.put("/{id}/workload-report", response_model=ModelInstancePublic)
async def report_model_instance_workloads(
    session: SessionDep,
    ctx: TenantContextDep,
    id: int,
    model_instance_in: ModelInstanceMemberReport,
):
    return await _update_model_instance(session, ctx, id, model_instance_in)


@router.post("/{id}/stop-confirmation", response_model=ModelInstancePublic)
async def confirm_model_instance_stop(
    session: SessionDep,
    ctx: TenantContextDep,
    id: int,
    model_instance_in: ModelInstanceStopReport,
):
    return await _update_model_instance(session, ctx, id, model_instance_in)


def _assert_reporting_worker_bound(ctx, worker, current_worker, model_instance) -> None:
    if (
        ctx.user.kind == PrincipalType.SYSTEM
        and worker is not None
        and (
            current_worker is None
            or current_worker.deleted_at is not None
            or current_worker.system_principal_id != ctx.user.id
            or current_worker.cluster_id != model_instance.cluster_id
        )
    ):
        raise ForbiddenException(
            message="Worker identity is no longer bound to this instance and cluster"
        )


async def _prepare_snapshot_update(
    session,
    ctx,
    model_instance: ModelInstance,
    model_instance_in: ModelInstanceUpdate,
    current_worker,
    health_snapshot: bool,
) -> ModelInstanceUpdate:
    _preserve_download_state(model_instance, model_instance_in)
    legacy = False
    model = None
    if requires_group_recovery(model_instance):
        model = await Model.one_by_id(session, model_instance.model_id, refresh=True)
        legacy = model is not None and requires_group_recovery(model_instance, model)
    unmanaged = (
        not legacy
        and get_model_instance_workloads(model_instance) is None
        and model_instance_legacy_stop(model_instance) is None
    )
    if not legacy:
        _preserve_resource_snapshot(model_instance, model_instance_in)
    if health_snapshot and unmanaged:
        _legacy_snapshot_readiness(model_instance, model_instance_in, current_worker)
    if _is_scoped_system_principal(ctx.user):
        reporting_worker = getattr(ctx.user, "worker", None)
        if (
            reporting_worker is None
            or getattr(reporting_worker, "deleted_at", None) is not None
        ):
            raise ForbiddenException(
                message="A bound Worker is required to update model instances"
            )
    else:
        reporting_worker = None
    allow_dynamic_vgpu_rekey = False
    if reporting_worker is not None and unmanaged:
        model, allow_dynamic_vgpu_rekey = await _resolve_allow_dynamic_vgpu_rekey(
            session,
            model_instance,
            model_instance_in,
            reporting_worker,
            model,
            current_worker=current_worker,
        )
    _preserve_managed_fields(
        model_instance,
        model_instance_in,
        legacy=legacy,
        reporting_worker=reporting_worker,
        allow_dynamic_vgpu_rekey=allow_dynamic_vgpu_rekey,
    )
    if reporting_worker is None:
        await _validate_and_sync_non_worker_update(
            session, model_instance, model_instance_in
        )
    if model_instance.group_id and _snapshot_requests_launch(
        model_instance, model_instance_in
    ):
        if model is None:
            await _launch_model(session, model_instance)
        else:
            _require_launch_binding(model, model_instance)
    return model_instance_in


async def _update_model_instance(session, ctx, id, model_instance_in):
    member_report = isinstance(model_instance_in, ModelInstanceMemberReport)
    stop_report = isinstance(model_instance_in, ModelInstanceStopReport)
    health_snapshot = _worker_health_snapshot(model_instance_in, ctx)
    cpu_rejection = (
        router_cpu_rejection_message(model_instance_in.state_message)
        if isinstance(model_instance_in, ModelInstanceUpdate)
        and model_instance_in.state == ModelInstanceStateEnum.ERROR
        else None
    )
    worker_report = (
        member_report or stop_report or health_snapshot or cpu_rejection is not None
    )
    worker = getattr(ctx.user, "worker", None) if worker_report else None
    current_worker = (
        await _locked_reporting_worker(session, ctx) if worker_report else None
    )
    model_instance = await ModelInstance.one_by_id(
        session, id, for_update=True, refresh=True
    )
    assert_resource_visible(
        ctx,
        model_instance,
        not_found_message="Model instance not found",
    )

    if member_report or health_snapshot:
        # Authentication can precede a concurrent Worker deletion or rebind.
        # The instance lock serializes registration with the deletion guard.
        _assert_reporting_worker_bound(ctx, worker, current_worker, model_instance)

    service = ModelInstanceService(session)
    router_failure = (
        cpu_rejection is not None and model_instance.role == RoleNameEnum.ROUTER.value
    )
    if router_failure:
        source = await service.prepare_router_cpu_recovery(
            model_instance,
            model_instance_in,
            cpu_rejection,
            current_worker,
            ctx.user.id,
        )
    elif stop_report:
        source = _legacy_stop_fields(
            model_instance, ctx, model_instance_in, current_worker
        )
    elif member_report:
        if get_model_instance_workloads(model_instance) is not None:
            source = await _managed_report_fields(
                session, model_instance, ctx, model_instance_in, current_worker
            )
        elif model_instance.role == KV_CONDUCTOR_ROLE:
            source = await _conductor_launch_failure_fields(
                session, model_instance, ctx, model_instance_in
            )
        else:
            source = await _legacy_runtime_fields(
                session, model_instance, ctx, model_instance_in, current_worker
            )
    else:
        source = await _prepare_snapshot_update(
            session,
            ctx,
            model_instance,
            model_instance_in,
            current_worker,
            health_snapshot,
        )
    if not router_failure:
        _guard_sleep(model_instance, source)
        await _preserve_model_config_snapshot(
            session, model_instance, model_instance_in, source, ctx
        )
    try:
        await _persist_instance_update(service, model_instance, source)
    except APIHTTPException:
        raise
    except Exception as e:
        raise InternalServerErrorException(
            message=f"Failed to update model instance: {e}"
        )
    return model_instance


async def _report_uses_group_recovery(session, instance) -> bool:
    if (
        has_group_recovery_layout(instance)
        and instance.distributed_servers.group_recovery is None
        and model_instance_legacy_stop(instance) is None
    ):
        model = await Model.one_by_id(session, instance.model_id, refresh=True)
        return model is not None and await requires_group_recovery_for_model(
            session, instance, model, cached=False
        )
    return requires_group_recovery(instance)


async def _legacy_runtime_fields(session, instance, ctx, report, current_worker):
    worker = ctx.user.worker
    if (
        ctx.user.kind != PrincipalType.SYSTEM
        or worker is None
        or worker.id not in member_worker_ids(instance)
        or worker.cluster_id != instance.cluster_id
    ):
        raise ForbiddenException(
            message='Runtime reports require an assigned bound Worker'
        )
    if not await _report_uses_group_recovery(session, instance):
        raise ConflictException(message='Instance does not use legacy group recovery')
    if (
        report.restart_count != (instance.restart_count or 0)
        or instance.draining_since is not None
        or model_instance_legacy_stop(instance) is not None
    ):
        raise ConflictException(
            message='Runtime report does not match the active round'
        )
    if (
        report.workloads is not None
        or report.observations is not None
        or report.smg_create_attempt is not None
    ):
        raise BadRequestException(message='Instance does not use managed workloads')
    main = worker.id == instance.worker_id
    if main:
        member = instance
        _preserve_resource_snapshot(instance, report)
    else:
        servers = instance.distributed_servers.model_copy(deep=True)
        member = next(
            w for w in servers.subordinate_workers if w.worker_id == worker.id
        )
    source = report.model_dump(
        exclude_unset=True,
        exclude={
            'restart_count',
            'model_config_snapshot',
            'workloads',
            'observations',
            'smg_create_attempt',
        },
    )
    source.update(source.pop('preparation', None) or {})
    if source.get('state') is None:
        source.pop('state', None)
    if main and 'arguments' in source:
        raise BadRequestException(message='Arguments belong to subordinate preparation')
    if not main and any(
        key in source for key in ('port', 'named_ports', 'injected_backend_parameters')
    ):
        raise ForbiddenException(
            message='Only the primary may publish shared startup fields'
        )
    if 'backend_version' in source:
        if instance.backend_version not in (None, source['backend_version']):
            raise ConflictException(message='Backend version differs within this round')
    await _check_runtime_report_launch_binding(session, instance, member, report)
    if (
        instance.state == ModelInstanceStateEnum.ERROR
        or member.state == ModelInstanceStateEnum.ERROR
    ) and report.state != ModelInstanceStateEnum.ERROR:
        raise ConflictException(
            message='An unhealthy round cannot be resumed by a runtime report'
        )
    order = {
        state: index
        for index, state in enumerate(
            (
                ModelInstanceStateEnum.PENDING,
                ModelInstanceStateEnum.SCHEDULED,
                ModelInstanceStateEnum.INITIALIZING,
                ModelInstanceStateEnum.DOWNLOADING,
                ModelInstanceStateEnum.STARTING,
                ModelInstanceStateEnum.RUNNING,
            )
        )
    }
    if report.state in order and order[report.state] < order.get(member.state, -1):
        source.pop('state', None)
        source.pop('state_message', None)
    if main:
        source.update(
            _legacy_readiness_override(instance, current_worker, source.get("state"))
        )
        return source
    version = source.pop('backend_version', None)
    for field, value in source.items():
        setattr(member, field, value)
    return {
        'distributed_servers': servers,
        **({'backend_version': version} if version else {}),
    }


async def _conductor_launch_failure_fields(session, instance, ctx, report):
    """Allow only the assigned Worker to fail the current bound startup."""
    worker = ctx.user.worker
    if (
        ctx.user.kind != PrincipalType.SYSTEM
        or worker is None
        or worker.id != instance.worker_id
        or worker.cluster_id != instance.cluster_id
    ):
        raise ForbiddenException(
            message='Only the assigned Worker may report Conductor startup'
        )
    if report.state != ModelInstanceStateEnum.ERROR or report.model_fields_set - {
        'restart_count',
        'state',
        'state_message',
    }:
        raise BadRequestException(
            message='Only Conductor startup failures are accepted'
        )
    if (
        instance.pd_revision_id is None
        or instance.state != ModelInstanceStateEnum.STARTING
        or report.restart_count != (instance.restart_count or 0)
        or instance.draining_since is not None
        or model_instance_legacy_stop(instance) is not None
        or (
            instance.distributed_servers and instance.distributed_servers.stop_requested
        )
    ):
        raise ConflictException(message='Conductor startup has changed')
    await _launch_model(session, instance)
    return {'state': report.state, 'state_message': report.state_message}


async def _managed_report_fields(
    session, model_instance, ctx, model_instance_in, current_worker
):
    if model_instance_in.state not in (None, ModelInstanceStateEnum.ERROR):
        raise BadRequestException(
            message='Managed instance state belongs to the Server'
        )
    if (
        model_instance_in.state == ModelInstanceStateEnum.ERROR
        and not model_instance_in.state_message
    ):
        raise BadRequestException(
            message='A rank health failure requires a diagnostic message'
        )
    if any(
        getattr(model_instance_in, field) is not None
        for field in (
            'arguments',
            'gpu_indexes',
            'gpu_addresses',
            'computed_resource_claim',
        )
    ):
        raise BadRequestException(
            message='Managed members report workload observations'
        )
    worker = ctx.user.worker
    source = {
        "distributed_servers": _merge_workload_report(
            model_instance, ctx, model_instance_in, current_worker
        )
    }
    if (
        model_instance_in.smg_create_attempt is not None
        and model_instance.state_message == SMG_SERVER_UPGRADE_MESSAGE
    ):
        source["state_message"] = ""
    await _validate_workload_layout(
        session, model_instance, model_instance_in.workloads
    )
    if model_instance_in.preparation is not None:
        if model_instance.group_id:
            await _launch_model(session, model_instance)
        source.update(
            _managed_preparation_fields(
                model_instance, worker.id, model_instance_in.preparation
            )
        )
    if model_instance_in.backend_version is not None:
        if model_instance.backend_version not in (
            None,
            model_instance_in.backend_version,
        ):
            raise ConflictException(
                message="Backend version differs within this generation"
            )
        source["backend_version"] = model_instance_in.backend_version
    if (
        model_instance_in.injected_backend_parameters is not None
        and worker.id == model_instance.worker_id
    ):
        source["injected_backend_parameters"] = (
            model_instance_in.injected_backend_parameters
        )
    # Diagnostics share the manifest's Worker and generation fence. A probe
    # can report failure, but cannot recover an ERROR or request RUNNING.
    maintenance_fault = (
        model_instance.state == ModelInstanceStateEnum.UNREACHABLE
        and model_instance_in.state == ModelInstanceStateEnum.ERROR
        and bool(model_instance.distributed_servers.maintenance_pending_worker_ids)
        and not model_instance.distributed_servers.stop_requested
    )
    if model_instance.draining_since is None and (
        maintenance_fault
        or model_instance.state
        in (
            ModelInstanceStateEnum.SCHEDULED,
            ModelInstanceStateEnum.INITIALIZING,
            ModelInstanceStateEnum.STARTING,
            ModelInstanceStateEnum.RUNNING,
        )
    ):
        if model_instance_in.state is not None:
            source["state"] = model_instance_in.state
        if model_instance_in.state_message is not None:
            source["state_message"] = model_instance_in.state_message
    elif (
        model_instance.draining_since is not None
        and model_instance.distributed_servers.stop_requested
        and (model_instance_in.state_message or "").startswith(STOP_OBSTACLES)
    ):
        source["state_message"] = model_instance_in.state_message
    return source


def _placement_changed(
    model_instance: ModelInstance,
    worker_id: Optional[int],
    worker_ip: Optional[str],
    worker_ifname: Optional[str],
) -> bool:
    """Whether the instance's placement differs from the one a conditional
    delete expects. Only the given fields are compared; an empty value
    expects the field to be unset."""
    return (
        (worker_id is not None and model_instance.worker_id != worker_id)
        or (worker_ip is not None and (model_instance.worker_ip or "") != worker_ip)
        or (
            worker_ifname is not None
            and (model_instance.worker_ifname or "") != worker_ifname
        )
    )


@router.delete(
    "/{id}",
    response_model=None,
    responses={
        202: {"description": "Cleanup is pending"},
        412: {"description": "The instance no longer has the expected placement"},
    },
)
async def delete_model_instance(
    session: SessionDep,
    ctx: TenantContextDep,
    id: int,
    response: Response = None,
    worker_id: Optional[int] = None,
    worker_ip: Optional[str] = None,
    worker_ifname: Optional[str] = None,
) -> None:
    """Delete a model instance.

    When ``worker_id``, ``worker_ip`` or ``worker_ifname`` is given, the
    instance is deleted only while its placement still matches them, and a
    412 leaves it in place otherwise. A worker uses this to delete instances
    it listed with an outdated address without deleting one the scheduler
    has placed again since.
    """
    model_instance = await ModelInstance.one_by_id(session, id, for_update=True)
    assert_resource_visible(
        ctx,
        model_instance,
        not_found_message="Model instance not found",
    )
    if _is_scoped_system_principal(ctx.user):
        worker = getattr(ctx.user, "worker", None)
        if (
            worker is None
            or getattr(worker, "deleted_at", None) is not None
            or worker.cluster_id != model_instance.cluster_id
        ):
            raise ForbiddenException(
                message="A Worker can only delete model instances assigned to itself"
            )
        if worker_id == worker.id and _placement_changed(
            model_instance, worker_id, worker_ip, worker_ifname
        ):
            raise PreconditionFailedException(
                message="Model instance placement has changed"
            )
        if model_instance.worker_id != worker.id:
            raise ForbiddenException(
                message="A Worker can only delete model instances assigned to itself"
            )
    # Compared with the row locked above: a placement committed after the
    # caller listed the instance is seen here, and no new one can be
    # committed before the delete.
    if _placement_changed(model_instance, worker_id, worker_ip, worker_ifname):
        raise PreconditionFailedException(
            message="Model instance placement has changed"
        )

    if (
        model_instance.group_id
        and getattr(model_instance, "pd_revision_id", None) is None
        and get_model_instance_workloads(model_instance) is not None
    ):
        model = await Model.one_by_id(session, model_instance.model_id, refresh=True)
        if model is not None:
            instances = await ModelInstance.all_by_field(
                session, "model_id", model_instance.model_id
            )
            if await model_members_stale(session, model, instances):
                raise BadRequestException(
                    message="The PD configuration has changed; restart the model instead."
                )

    try:
        deleted = await ModelInstanceService(session).delete(model_instance)
    except APIHTTPException:
        raise
    except Exception as e:
        raise InternalServerErrorException(
            message=f"Failed to delete model instance: {e}"
        )
    completed = deleted is not False
    if response is not None and not completed:
        response.status_code = 202


async def _resolve_visible_log_source(
    request, instance, worker, selector, *, for_view=False
):
    """Authorize a source identically for viewing and selected-source download."""
    worker_id = worker.id
    if (
        worker_id not in member_worker_ids(instance)
        or worker.cluster_id != instance.cluster_id
    ):
        raise NotFoundException(message="Log source is unavailable")
    try:
        payload = await fetch_serve_log_options_from_worker(
            request,
            worker,
            instance.id,
            current_restart_count=instance.restart_count or 0,
            for_view=for_view,
        )
    except Exception as exc:
        # Options discovery wraps transport failures in ValueError. The viewer
        # needs the same retry signal here as it gets when opening the stream.
        if for_view:
            cause = exc.__cause__ if isinstance(exc, ValueError) else None
            error = classify_log_connection_error(cause or exc)
            if error is not None:
                raise APIHTTPException(
                    error.code, error.reason, error.message, error.details
                ) from exc
        raise HTTPException(
            status_code=502, detail="Log sources are unavailable on this Worker"
        ) from exc
    for entry in payload.restarts:
        for source in entry.sources:
            if source.id == selector and _log_source_visible(
                instance, worker_id, source
            ):
                if not source.available:
                    if not for_view:
                        raise NotFoundException(message="Log source is unavailable")
                    # Download progress can precede creation of the startup file.
                    if (
                        source.kind == "preparation"
                        and not source.previous
                        and _downloading_model_file_id(instance) is not None
                    ):
                        return worker, source
                    raise log_round_unavailable(
                        source.previous, "Log source is unavailable"
                    )
                return worker, source
    raise NotFoundException(message="Log source is unavailable")


def _log_source_visible(instance, worker_id, source) -> bool:
    """Use one generation and task allowlist for options, reads and downloads."""
    current = instance.restart_count or 0
    if (
        source.worker_id != worker_id
        or source.restart_count < 0
        or source.restart_count not in (current, current - 1)
    ):
        return False
    if source.previous != (source.restart_count != current):
        return False
    if source.restart_count != current or source.kind == 'preparation':
        return True
    tasks = get_model_instance_workloads(instance, worker_id)
    if source.kind == 'rank':
        return any(
            task.name == source.workload_name
            and any(
                p.dp_rank == source.dp_rank and p.node_rank == source.node_rank
                for p in task.dp_rank_placements
            )
            for task in tasks or []
        )
    if source.component_kind == 'sglang_smg':
        return any(
            task.component and task.component.kind == 'sglang_smg'
            for task in tasks or []
        )
    if tasks is not None:
        return any(task.name == source.workload_name for task in tasks)
    return True
