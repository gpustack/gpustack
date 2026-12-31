import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlencode

from sqlalchemy.orm import selectinload
from fastapi import APIRouter, Request
from fastapi.responses import RedirectResponse, StreamingResponse
from gpustack_runtime.detector.ascend import get_ascend_cann_variant

from gpustack.policies.worker_filters.label_matching_filter import label_matching
from gpustack.api.streaming import tenant_streaming
from gpustack.api.exceptions import (
    AlreadyExistsException,
    BadRequestException,
    InternalServerErrorException,
    NotFoundException,
)
from gpustack.api.responses import StreamingResponseWithStatusCode
from gpustack.api.tenant import (
    assert_resource_visible,
    tenant_list_conditions,
)
from gpustack.routes.models import assert_cluster_belongs_to_org
from gpustack.routes.worker_identity import (
    fetch_worker_identities,
    fetch_worker_names,
)
from gpustack.schemas.cache_providers import (
    ASCEND_DEFAULT_VARIANT,
    CPU_BACKEND,
    CUSTOM_VERSION,
    CacheProvider,
    CacheProviderL2Backend,
    CacheProviderVersionConfig,
    localized_default,
    resolved_field_values,
)
from gpustack.schemas.cache_service_resources import cache_service_resource_claim
from gpustack.schemas.cache_services import (
    CacheServiceAttachedMetrics,
    CacheServiceMetricsPublic,
    CacheService,
    CacheServiceBase,
    CacheServiceCreate,
    CacheServiceInstance,
    CacheServiceInstancePublic,
    CacheServiceInstancesPublic,
    CacheServiceL2Storage,
    CacheServiceModelSummary,
    CacheServiceModelsPublic,
    CacheServicePublic,
    CacheServiceStateEnum,
    CacheServiceUpdate,
    CacheServicesPublic,
)
from gpustack.schemas.common import DatabaseId, Pagination
from gpustack.config.config import get_global_config
from gpustack.schemas.clusters import Cluster
from gpustack.schemas.models import (
    Model,
    ModelInstance,
    get_backend,
    shared_cache_service_ids_by_role,
)
from gpustack.schemas.principals import PrincipalType, platform_principal_id
from gpustack.schemas.workers import SystemReserved, Worker, WorkerStateEnum
from gpustack.server.cache_provider_catalog import (
    get_cache_provider,
    get_cache_providers,
)
from gpustack.server.cache_service_resources import load_resource_view
from gpustack.server.services import CacheServiceInstanceService, CacheServiceService
from gpustack.server.bus import EventType, is_id_only
from gpustack.server.db import async_session
from gpustack.schemas.principals import OrgRole
from gpustack.monitoring.prometheus import parse_window as parse_metrics_window
from gpustack.monitoring.cache import (
    collect_cache_service_metrics,
)
from gpustack.server.deps import ListParamsDep, SessionDep, TenantContextDep
from gpustack.server.worker_request import (
    build_log_stream_timeout,
    format_log_stream_exception,
    get_worker_http_clients,
    stream_to_worker,
)
from gpustack.utils.grafana import resolve_grafana_base_url
from gpustack.utils.unit import byte_to_gib
from gpustack.utils.url_security import (
    CredentialsInURLError,
    URLSecurityError,
    validate_http_url,
)
from gpustack.worker.logs import LogOptionsDep

logger = logging.getLogger(__name__)

router = APIRouter()

SECRET_PLACEHOLDER = "********"
"""Stands in for declared password-typed values on user-facing reads; an
update carrying it back means "unchanged"."""


def _system_caller(ctx) -> bool:
    """Workers and cluster service accounts authenticate as SYSTEM. They
    render the real credentials into the cache server container, so
    secret redaction applies only to user-facing reads."""
    return ctx.user is not None and ctx.user.kind == PrincipalType.SYSTEM


def _secret_param_slots(provider, service) -> List[Tuple[Dict[str, Any], str]]:
    """(params dict, field name) pairs holding a declared password-typed
    value: the service's declared field values, and each L2 storage
    entry's params. Both are user-supplied values a declaration can type
    as a password, and the redaction has to follow the declaration
    wherever it says so — a provider registered by a plugin declares
    fields core's catalog never sees."""
    slots: List[Tuple[Dict[str, Any], str]] = []
    config = getattr(service, "config", None)
    fields = (config.fields if config else None) or {}
    for field in provider.fields:
        if field.type == "password" and field.name in fields:
            slots.append((fields, field.name))
    for storage in (config.l2_storages if config else None) or []:
        backend = provider.l2_backends.get(storage.backend)
        if backend is None or not storage.params:
            continue
        for field in backend.fields:
            if field.type == "password" and field.name in storage.params:
                slots.append((storage.params, field.name))
    return slots


def _provider_name_of(cache_service) -> Optional[str]:
    """The provider a row names, read off whichever shape carries it: a stream
    hands out model instances, a payload rebuilt from an event a plain dict."""
    if isinstance(cache_service, dict):
        return cache_service.get("provider_name")
    return getattr(cache_service, "provider_name", None)


def _detached_public(
    cache_service, worker_name: Optional[str] = None
) -> CacheServicePublic:
    """A public copy nothing else holds a reference into.

    The dump-then-validate pair is the deep copy: validating from attributes
    passes nested objects through by reference, and redacting one of those
    would write the placeholder onto the row itself — and onto the event
    payload every other stream subscriber sees.
    """
    data = (
        cache_service.model_dump()
        if hasattr(cache_service, "model_dump")
        else cache_service
    )
    public = CacheServicePublic.model_validate(data, from_attributes=True).model_copy(
        deep=True
    )
    public.worker_name = worker_name
    return public


def _redacted_for_user(
    cache_service,
    provider: Optional[CacheProvider],
    worker_name: Optional[str] = None,
) -> CacheServicePublic:
    """A detached copy of the service with declared password-typed values
    replaced by the placeholder. Detached because redaction must never
    write through to the row (or to the event payload other stream
    subscribers see).

    The provider is passed in rather than looked up: a list redacts many
    services at once, and resolving the catalog per row would be a query per
    card.

    With no declaration — a provider the catalog no longer carries, which this
    feature makes an ordinary state — every configured value is masked
    instead: which of them are secrets is what the declaration says, so
    without one the only answer that cannot disclose a credential is all of
    them.
    """
    if provider is None:
        return _redacted_blindly(cache_service, worker_name=worker_name)
    public = _detached_public(cache_service, worker_name=worker_name)
    for params, name in _secret_param_slots(provider, public):
        if params.get(name):
            params[name] = SECRET_PLACEHOLDER
    return public


def _normalized_secret_context_value(
    value: Any, *, field_type: Optional[str] = None, default: Any = None
) -> Any:
    """Normalize omitted/empty optional values so equivalent states match."""
    if value == "":
        value = None
    if field_type == "boolean" and default is None and value is None:
        return False
    return value


def _normalized_parameters(
    parameters: Optional[Dict[str, List[str]]],
) -> Dict[str, List[str]]:
    """Drop empty per-component parameter lists ignored at container launch."""
    return {key: values for key, values in (parameters or {}).items() if values}


def _assert_runtime_context_unchanged_for_secret_reuse(
    incoming_config, existing_config, field_name: str
) -> None:
    """Reject reusing a stored secret when container runtime settings change.

    Changing the container image, environment variables (such as proxy or
    endpoint overrides), or extra command-line parameters could redirect or
    exfiltrate a restored secret.
    """
    incoming_image = (
        _normalized_secret_context_value(incoming_config.image)
        if incoming_config
        else None
    )
    existing_image = (
        _normalized_secret_context_value(existing_config.image)
        if existing_config
        else None
    )
    incoming_env = (incoming_config.env if incoming_config else None) or {}
    existing_env = (existing_config.env if existing_config else None) or {}
    incoming_params = _normalized_parameters(
        incoming_config.parameters if incoming_config else None
    )
    existing_params = _normalized_parameters(
        existing_config.parameters if existing_config else None
    )
    if (
        incoming_image != existing_image
        or incoming_env != existing_env
        or incoming_params != existing_params
    ):
        raise BadRequestException(
            message=(
                f"Cannot reuse stored secret '{field_name}' when changing "
                "container image, environment variables, or parameters; "
                "supply the actual secret value"
            )
        )


def _assert_fields_unchanged_for_secret_reuse(
    incoming: Dict[str, Any],
    stored: Dict[str, Any],
    declared_fields,
    secret_name: str,
    scope_label: str,
) -> None:
    """Ensure every non-secret field that does not declare
    ``allow_secret_reuse_on_change`` matches the stored value before restoring
    a placeholder secret."""
    declared_by_name = {f.name: f for f in declared_fields}
    skipped = {
        f.name
        for f in declared_fields
        if f.type == "password" or f.allow_secret_reuse_on_change
    }
    keys = sorted((set(declared_by_name) | set(incoming) | set(stored)) - skipped)
    for key in keys:
        field = declared_by_name.get(key)
        field_type = field.type if field is not None else None
        default = field.default if field is not None else None
        incoming_val = _normalized_secret_context_value(
            incoming.get(key, default), field_type=field_type, default=default
        )
        stored_val = _normalized_secret_context_value(
            stored.get(key, default), field_type=field_type, default=default
        )
        if incoming_val != stored_val:
            raise BadRequestException(
                message=(
                    f"Cannot reuse stored secret '{secret_name}' for {scope_label} "
                    f"when '{key}' is changed; supply the actual secret value"
                )
            )


def _restore_secret_params(
    cache_service_in: CacheServiceUpdate,
    existing: CacheService,
    provider: Optional[CacheProvider],
) -> None:
    """Placeholder values in an update mean "unchanged": put the stored
    secret back so a redacted GET round-trips through an edit. A
    placeholder with no stored counterpart (e.g. on a freshly added L2
    entry) is dropped rather than stored literally. L2 entries match
    their stored counterpart by backend, positionally among same-backend
    entries.

    Stored secrets are only restored when every non-secret field not marked
    ``allow_secret_reuse_on_change`` and container runtime settings (image,
    env, parameters) remain unchanged.
    """
    if provider is None:
        return

    incoming_config = cache_service_in.config
    existing_config = getattr(existing, "config", None)
    incoming_fields = (incoming_config.fields if incoming_config else None) or {}
    stored_fields = (existing_config.fields if existing_config else None) or {}

    def restore(
        params: Dict[str, Any],
        name: str,
        stored: Dict[str, Any],
        declared_fields,
        scope_label: str,
    ) -> None:
        if params.get(name) != SECRET_PLACEHOLDER:
            return
        if name in stored:
            _assert_runtime_context_unchanged_for_secret_reuse(
                incoming_config, existing_config, name
            )
            _assert_fields_unchanged_for_secret_reuse(
                incoming_fields,
                stored_fields,
                provider.fields,
                name,
                f"provider '{provider.name}'",
            )
            if params is not incoming_fields:
                _assert_fields_unchanged_for_secret_reuse(
                    params, stored, declared_fields, name, scope_label
                )
            params[name] = stored[name]
        else:
            params.pop(name, None)

    # The declared field values round-trip the same way the L2 params do:
    # a redacted GET carries the placeholder back, and it stands for what
    # is stored rather than for a new secret.
    for field in provider.fields:
        if field.type == "password":
            restore(
                incoming_fields,
                field.name,
                stored_fields,
                provider.fields,
                f"provider '{provider.name}'",
            )

    stored_by_backend: Dict[str, List[Dict[str, Any]]] = {}
    for storage in (existing_config.l2_storages if existing_config else None) or []:
        stored_by_backend.setdefault(storage.backend, []).append(storage.params or {})
    position: Dict[str, int] = {}
    for storage in (incoming_config.l2_storages if incoming_config else None) or []:
        index = position.get(storage.backend, 0)
        position[storage.backend] = index + 1
        backend = provider.l2_backends.get(storage.backend)
        if backend is None or not storage.params:
            continue
        stored_entries = stored_by_backend.get(storage.backend) or []
        stored_params = stored_entries[index] if index < len(stored_entries) else {}
        for field in backend.fields:
            if field.type == "password":
                restore(
                    storage.params,
                    field.name,
                    stored_params,
                    backend.fields,
                    f"L2 storage backend '{storage.backend}'",
                )


def _every_config_value(
    cache_service_in: CacheServiceBase,
) -> List[Tuple[Dict[str, Any], str]]:
    """(mapping, key) of every value a service configuration carries — the
    declared fields and every L2 backend's params. Used where there is no
    declaration to say which of them are secrets."""
    config = cache_service_in.config
    if config is None:
        return []
    slots: List[Tuple[Dict[str, Any], str]] = []
    for name in config.fields or {}:
        slots.append((config.fields, name))
    for storage in config.l2_storages or []:
        for name in storage.params or {}:
            slots.append((storage.params, name))
    return slots


def _redacted_blindly(
    cache_service, worker_name: Optional[str] = None
) -> CacheServicePublic:
    """A detached copy with every configured value replaced by the
    placeholder.

    For the one path that has to redact without a declaration: which values are
    secrets is what the declaration says, so with none in hand the only answer
    that cannot disclose one is to mask them all.
    """
    public = _detached_public(cache_service, worker_name=worker_name)
    for params, name in _every_config_value(public):
        if params.get(name) not in (None, ""):
            params[name] = SECRET_PLACEHOLDER
    return public


def _reject_placeholder_secrets(
    cache_service_in: CacheServiceBase, provider: Optional[CacheProvider]
) -> None:
    """A create has no stored value a placeholder could stand for;
    storing it literally would silently break the credential.

    With no declaration to say which values are secrets, every one is checked
    for the sentinel instead: a redacted read is provider-independent, so a
    service whose provider the catalog no longer carries still round-trips the
    placeholder through an edit — and the restore that would have swapped it
    back needs the declaration this case does not have."""
    if provider is None:
        for params, name in _every_config_value(cache_service_in):
            if params.get(name) == SECRET_PLACEHOLDER:
                raise BadRequestException(
                    message=(
                        f"'{name}' carries the redaction placeholder, and the "
                        f"cache provider "
                        f"'{cache_service_in.provider_name}' is no longer in "
                        f"the catalog, so its stored value cannot be restored. "
                        f"Enter the value again."
                    )
                )
        return
    for params, name in _secret_param_slots(provider, cache_service_in):
        if params.get(name) == SECRET_PLACEHOLDER:
            raise BadRequestException(
                message=(
                    f"'{name}' carries the redaction placeholder "
                    f"'{SECRET_PLACEHOLDER}'; supply the actual secret value"
                )
            )


def _worker_id_of(cache_service) -> Optional[int]:
    if isinstance(cache_service, dict):
        return cache_service.get("worker_id")
    return getattr(cache_service, "worker_id", None)


async def _resolve_event_worker_name(
    worker_id: Optional[int], session=None
) -> Optional[str]:
    if worker_id is None:
        return None
    try:
        if session is not None:
            worker_names = await fetch_worker_names(session, [worker_id])
        else:
            async with async_session() as lookup_session:
                worker_names = await fetch_worker_names(lookup_session, [worker_id])
        return worker_names.get(worker_id)
    except Exception as e:
        logger.warning(
            f"Could not resolve worker name for streamed cache service "
            f"(worker_id={worker_id}): {type(e).__name__}"
        )
        return None


async def _hydrate_cache_service_event(event) -> None:
    if event.type == EventType.DELETED:
        return
    row = event.data
    if isinstance(row, dict) and is_id_only(row):
        return
    worker_name = await _resolve_event_worker_name(_worker_id_of(row))
    if isinstance(row, CacheServicePublic):
        event.data = row.model_copy(update={"worker_name": worker_name})
    elif isinstance(row, dict):
        event.data = {**row, "worker_name": worker_name}
    else:
        event.data = _detached_public(row, worker_name=worker_name)


_hydrate_cache_service_event._cacheable = True  # caller-independent hydration


async def _redact_and_hydrate_cache_service_event(event) -> None:
    # A config diff carries both credential-bearing snapshots.
    event.changed_fields = {
        key: value
        for key, value in (event.changed_fields or {}).items()
        if key in CacheServicePublic.model_fields
        and not CacheServicePublic.model_fields[key].exclude
        and key != "config"
    }
    if event.type == EventType.DELETED and is_id_only(event.data):
        return
    # One read per event, which a cache service's own change rate
    # makes cheap; the stream has no session of its own to reuse.
    #
    # Neither failure mode is acceptable on its own: raising ends
    # the stream for every subscriber over one event's lookup, and
    # carrying on without the declaration streams the very values
    # this transform exists to mask. So a failed read masks
    # everything the configuration carries — a reader sees
    # placeholders where it cannot be told which values are
    # secrets, and the next event redacts properly.
    row = event.data
    # If both redaction paths fail, the formatter sends an ID-only
    # DELETED event and drops ID-only CREATED and UPDATED events.
    event.data = {"id": event.id}
    worker_id = _worker_id_of(row)
    worker_name: Optional[str] = None
    try:
        async with async_session() as session:
            provider = await get_cache_provider(session, _provider_name_of(row))
            if event.type != EventType.DELETED and worker_id is not None:
                worker_name = await _resolve_event_worker_name(
                    worker_id, session=session
                )
        event.data = _redacted_for_user(row, provider, worker_name=worker_name)
    except Exception as e:
        logger.warning(
            f"Could not read the cache provider catalog while "
            f"redacting a streamed cache service; masking every "
            f"configured value for this event: {type(e).__name__}"
        )
        event.data = _redacted_blindly(row)


@router.get("", response_model=CacheServicesPublic)
async def get_cache_services(
    ctx: TenantContextDep,
    params: ListParamsDep,
    id: Optional[DatabaseId] = None,
    cluster_id: Optional[DatabaseId] = None,
    worker_id: Optional[DatabaseId] = None,
    state: Optional[CacheServiceStateEnum] = None,
    provider_name: Optional[str] = None,
    search: Optional[str] = None,
):
    fields = {}
    search = search.strip() if search else None
    fuzzy_fields = {"name": search} if search else {}
    if id:
        fields["id"] = id

    if cluster_id:
        fields["cluster_id"] = cluster_id

    if worker_id:
        fields["worker_id"] = worker_id

    if state:
        fields["state"] = state

    if provider_name:
        fields["provider_name"] = provider_name

    if params.watch:
        event_transform = (
            _hydrate_cache_service_event
            if _system_caller(ctx)
            else _redact_and_hydrate_cache_service_event
        )
        return StreamingResponse(
            tenant_streaming(
                CacheService,
                ctx,
                fields=fields,
                fuzzy_fields=fuzzy_fields,
                event_transform=event_transform,
            ),
            media_type="text/event-stream",
        )

    async with async_session() as session:
        extra_conditions = tenant_list_conditions(ctx, CacheService)
        result = await CacheService.paginated_by_query(
            session=session,
            fields=fields,
            fuzzy_fields=fuzzy_fields,
            extra_conditions=extra_conditions,
            page=params.page,
            per_page=params.perPage,
        )
        worker_names = await fetch_worker_names(
            session, (getattr(item, "worker_id", None) for item in result.items)
        )
        if not _system_caller(ctx):
            providers = {
                provider.name.lower(): provider
                for provider in await get_cache_providers(session)
            }
            result.items = [
                _redacted_for_user(
                    item,
                    providers.get((item.provider_name or "").lower()),
                    worker_name=worker_names.get(getattr(item, "worker_id", None)),
                )
                for item in result.items
            ]
        else:
            result.items = [
                _detached_public(
                    item,
                    worker_name=worker_names.get(getattr(item, "worker_id", None)),
                )
                for item in result.items
            ]
        return result


async def _fetch_cache_service(session, ctx, id: int) -> CacheService:
    cache_service = await CacheService.one_by_id(session, id)
    assert_resource_visible(
        ctx, cache_service, not_found_message="Cache service not found"
    )
    return cache_service


async def _fetch_service_instance(
    session, cache_service: CacheService, instance_id: int
) -> CacheServiceInstance:
    instance = await CacheServiceInstance.one_by_id(session, instance_id)
    if instance is None or instance.cache_service_id != cache_service.id:
        raise NotFoundException(message="Cache service instance not found")
    return instance


@router.delete("/{id}/instances/{instance_id}")
async def delete_cache_service_instance(
    session: SessionDep,
    ctx: TenantContextDep,
    id: int,
    instance_id: int,
):
    """Delete one instance of the service, leaving siblings untouched.
    The owning worker tears down the cache server container on the
    delete event, and the controller immediately recreates a fresh
    PENDING row for the instance's worker (restart budget included), so
    deletion doubles as a relaunch from scratch."""
    cache_service = await _fetch_cache_service(session, ctx, id)
    instance = await _fetch_service_instance(session, cache_service, instance_id)

    try:
        await CacheServiceInstanceService(session).delete(instance)
    except Exception as e:
        raise InternalServerErrorException(
            message=f"Failed to delete cache service instance: {e}"
        )


@router.get("/{id}/instances", response_model=CacheServiceInstancesPublic)
async def get_cache_service_instances_of_service(
    session: SessionDep,
    ctx: TenantContextDep,
    id: int,
):
    """The service's instances ordered by worker, for the detail page."""
    cache_service = await CacheService.one_by_id(session, id)
    assert_resource_visible(
        ctx, cache_service, not_found_message="Cache service not found"
    )

    instances = await CacheServiceInstance.all_by_fields(
        session, {"cache_service_id": cache_service.id}
    )
    instances = sorted(instances, key=lambda instance: instance.worker_id)
    worker_identities = await fetch_worker_identities(
        session, (instance.worker_id for instance in instances)
    )
    items = [
        CacheServiceInstancePublic.model_validate(
            instance, from_attributes=True
        ).model_copy(
            update={
                "worker_name": worker_identities.get(instance.worker_id, (None, None))[
                    0
                ],
                "worker_ip": worker_identities.get(instance.worker_id, (None, None))[1],
            }
        )
        for instance in instances
    ]
    return CacheServiceInstancesPublic(
        items=items,
        pagination=Pagination(
            page=1,
            perPage=max(len(items), 1),
            total=len(items),
            totalPage=1,
        ),
    )


async def _proxy_instance_logs(
    request: Request,
    instance: CacheServiceInstance,
    worker: Worker,
    log_options,
):
    """Proxy the instance's container logs from its worker. The worker
    resolves the workload name from the (service, instance) id pair."""
    params = {
        "tail": log_options.tail,
        "follow": log_options.follow,
        "cache_service_id": instance.cache_service_id,
    }

    if log_options.previous:
        params["previous"] = True
    if log_options.offset is not None:
        if log_options.follow or log_options.tail > 0:
            raise BadRequestException(
                message="offset cannot be combined with tail or follow"
            )
        params.update(offset=log_options.offset, limit=log_options.limit)
    timeout = build_log_stream_timeout(
        follow=log_options.follow,
        timeout_seconds=(
            request.app.state.server_config.log_stream_timeout_seconds
            if log_options.follow
            else None
        ),
    )

    proxy_client, no_proxy_client = get_worker_http_clients(request.app.state)
    return StreamingResponseWithStatusCode(
        stream_to_worker(
            worker=worker,
            method="GET",
            path=f"cacheServiceInstanceLogs/{instance.id}",
            proxy_client=proxy_client,
            no_proxy_client=no_proxy_client,
            params=params,
            timeout=timeout,
            on_exception=format_log_stream_exception,
            raw=True,
        ),
        media_type="application/octet-stream",
    )


async def _fetch_instance_log_worker(session, instance: CacheServiceInstance) -> Worker:
    worker = await Worker.one_by_id(session, instance.worker_id)
    if not worker:
        raise NotFoundException(message="Cache service instance's worker not found")
    return worker


@router.get("/{id}/logs")
async def get_cache_service_logs(
    request: Request,
    ctx: TenantContextDep,
    id: int,
    log_options: LogOptionsDep,
):
    """Stream the managed cache server's container logs when the service
    runs a single instance; multi-instance services must be addressed per
    instance."""
    # Inline session released after the initial lookups so a long-lived
    # follow-log stream doesn't hold a database connection for its duration.
    async with async_session() as session:
        cache_service = await _fetch_cache_service(session, ctx, id)

        instances = await CacheServiceInstance.all_by_fields(
            session, {"cache_service_id": cache_service.id}
        )
        if not instances:
            raise BadRequestException(message="Cache service has no instances yet")
        if len(instances) > 1:
            raise BadRequestException(
                message=(
                    "Cache service runs multiple instances; use "
                    "/cache-services/{id}/instances/{instance_id}/logs"
                )
            )

        instance = instances[0]
        worker = await _fetch_instance_log_worker(session, instance)

    return await _proxy_instance_logs(request, instance, worker, log_options)


@router.get("/{id}/instances/{instance_id}/logs")
async def get_cache_service_instance_logs(
    request: Request,
    ctx: TenantContextDep,
    id: int,
    instance_id: int,
    log_options: LogOptionsDep,
):
    """Stream one instance's cache server container logs from its worker."""
    async with async_session() as session:
        cache_service = await _fetch_cache_service(session, ctx, id)
        instance = await _fetch_service_instance(session, cache_service, instance_id)
        worker = await _fetch_instance_log_worker(session, instance)

    return await _proxy_instance_logs(request, instance, worker, log_options)


@router.get("/{id}/models", response_model=CacheServiceModelsPublic)
async def get_cache_service_models(
    session: SessionDep,
    ctx: TenantContextDep,
    id: int,
):
    """Model deployments whose shared extended KV cache points at this
    service, for the service detail page."""
    cache_service = await CacheService.one_by_id(session, id)
    assert_resource_visible(
        ctx, cache_service, not_found_message="Cache service not found"
    )

    models = await _models_referencing_cache_service(session, cache_service)
    items = [
        CacheServiceModelSummary(
            id=model.id,
            name=model.name,
            replicas=model.replicas,
            ready_replicas=model.ready_replicas,
            backend=get_backend(model),
        )
        for model in sorted(models, key=lambda model: model.name)
    ]
    return CacheServiceModelsPublic(items=items)


@router.get("/{id}/dashboard")
async def get_cache_service_dashboard(
    session: SessionDep,
    ctx: TenantContextDep,
    id: int,
    request: Request,
):
    cache_service = await CacheService.one_by_id(session, id)
    assert_resource_visible(
        ctx, cache_service, not_found_message="Cache service not found"
    )

    cfg = get_global_config()
    # A provider may declare its own Grafana dashboard (provisioned
    # alongside the generic one); its services' Grafana entries land there
    # instead of the generic cache-service dashboard.
    provider = await get_cache_provider(session, cache_service.provider_name)
    dashboard_uid = (
        provider.dashboard_uid if provider and provider.dashboard_uid else None
    ) or cfg.grafana_cache_service_dashboard_uid
    if not cfg.get_grafana_url() or not dashboard_uid:
        raise InternalServerErrorException(
            message="Grafana dashboard settings are not configured"
        )

    cluster = None
    if cache_service.cluster_id is not None:
        cluster = await Cluster.one_by_id(session, cache_service.cluster_id)

    query_params = {}
    if cluster is not None:
        query_params["var-cluster_name"] = cluster.name
    query_params["var-cache_service_name"] = cache_service.name

    grafana_base = resolve_grafana_base_url(cfg, request)
    dashboard_url = f"{grafana_base}/d/{dashboard_uid}/{dashboard_uid}"
    if query_params:
        dashboard_url = f"{dashboard_url}?{urlencode(query_params)}"

    return RedirectResponse(url=dashboard_url, status_code=302)


@router.get("/{id}/metrics", response_model=CacheServiceMetricsPublic)
async def get_cache_service_metrics(
    request: Request,
    session: SessionDep,
    ctx: TenantContextDep,
    id: int,
    window: str = "1h",
    workers: Optional[str] = None,
):
    """Chartable semantic metric series for the service, translated from
    the provider's catalog declaration and queried from the built-in
    Prometheus with a server-injected service-label selector. The whole
    router mounts Org-owner-only; the explicit assertion below keeps
    this telemetry gated on its own, independent of the mount policy."""
    cache_service = await CacheService.one_by_id(session, id)
    assert_resource_visible(
        ctx, cache_service, not_found_message="Cache service not found"
    )
    ctx.assert_org_role(OrgRole.OWNER)
    try:
        window_seconds = parse_metrics_window(window)
    except ValueError as e:
        raise BadRequestException(message=str(e))
    provider = await get_cache_provider(session, cache_service.provider_name)
    # The database enumerates the attached deployments' instances (the
    # rows the UI shows); metrics only fill their numbers. The model-id
    # scope also bounds the Prometheus queries, so a caller only ever
    # reads the engines wired to this service. The cluster's models load
    # whole and filter in Python: extended_kv_cache is a JSON column and
    # the platform convention keeps JSON predicates out of SQL (the set
    # is bounded by one cluster's deployments).
    models = await Model.all_by_fields(
        session,
        fields={"cluster_id": cache_service.cluster_id},
        extra_conditions=[
            Model.deleted_at.is_(None),
            *tenant_list_conditions(ctx, Model),
        ],
    )
    attached_roles = {
        model.id: {
            role
            for role, service_id in shared_cache_service_ids_by_role(model).items()
            if service_id == cache_service.id
        }
        for model in models
    }
    attached_models = {model.id: model for model in models if attached_roles[model.id]}
    attached = []
    if attached_models:
        instances = await ModelInstance.all_by_fields(
            session,
            extra_conditions=[
                ModelInstance.model_id.in_(attached_models.keys()),
                ModelInstance.deleted_at.is_(None),
            ],
        )
        attached = [
            CacheServiceAttachedMetrics(
                model_id=instance.model_id,
                model_name=attached_models[instance.model_id].name,
                model_instance_name=instance.name,
                worker_name=instance.worker_name,
            )
            for instance in instances
            if instance.role in attached_roles[instance.model_id]
        ]
        # a stable row order regardless of how the batched query returns
        attached.sort(
            key=lambda row: (row.model_name or "", row.model_instance_name or "")
        )
    worker_names = (
        [name.strip() for name in workers.split(",") if name.strip()]
        if workers
        else None
    )
    if worker_names and len(worker_names) > 100:
        raise BadRequestException(message="workers filter accepts at most 100 names")
    if worker_names:
        # the worker scope applies to the whole response: charts filter
        # inside PromQL, the row set filters here
        selected = set(worker_names)
        attached = [row for row in attached if row.worker_name in selected]
    return await collect_cache_service_metrics(
        provider.metrics_for(cache_service.provider_version) if provider else None,
        cache_service.id,
        window_seconds,
        cluster_id=cache_service.cluster_id,
        attached=attached,
        worker_names=worker_names,
        client=getattr(request.app.state, "http_client_no_proxy", None),
    )


@router.get("/{id}", response_model=CacheServicePublic)
async def get_cache_service(
    session: SessionDep,
    ctx: TenantContextDep,
    id: int,
):
    cache_service = await CacheService.one_by_id(session, id)
    assert_resource_visible(
        ctx, cache_service, not_found_message="Cache service not found"
    )
    worker_id = getattr(cache_service, "worker_id", None)
    worker_names = await fetch_worker_names(session, [worker_id])
    worker_name = worker_names.get(worker_id)
    if _system_caller(ctx):
        return _detached_public(cache_service, worker_name=worker_name)
    provider = await get_cache_provider(session, cache_service.provider_name)
    return _redacted_for_user(cache_service, provider, worker_name=worker_name)


def _validate_resource_claims(service, provider) -> None:
    if provider is None:
        return
    config_fields = service.config.fields if service.config else None
    try:
        for component in provider.components or {"": None}:
            if component and not provider.component_enabled(component, config_fields):
                continue
            cache_service_resource_claim(service, provider, component)
    except ValueError as e:
        raise BadRequestException(message=str(e))


async def _validate_cache_service_memory(
    session: SessionDep,
    service: CacheServiceCreate,
    provider: Optional[CacheProvider],
) -> None:
    """Check initial placement against the current RAM reservation snapshot.

    This preflight does not reserve memory. Replica targets follow the
    controller's initial placement order: the pinned worker, then worker ID.
    """
    if provider is None:
        return
    fields = service.config.fields if service.config else None
    claims = {
        component: cache_service_resource_claim(service, provider, component)
        for component in provider.component_layouts()
        if provider.component_enabled(component, fields)
    }
    if not any(claim and claim.get("ram") for claim in claims.values()):
        return

    workers = await Worker.all_by_fields(
        session,
        {"cluster_id": service.cluster_id},
        extra_conditions=[Worker.deleted_at.is_(None)],
    )
    workers = sorted(
        (
            worker
            for worker in workers
            if label_matching(service.worker_selector or {}, worker.labels or {})
        ),
        key=lambda worker: (worker.id != service.worker_id, worker.id),
    )
    if not workers:
        raise BadRequestException(message="No workers available to validate cache RAM")

    required = {worker.id: 0 for worker in workers}
    for component, topology in provider.component_layouts().items():
        ram = (claims.get(component) or {}).get("ram", 0)
        targets = (
            workers
            if topology == "per_node"
            else workers[: provider.component_replica_count(component, fields)]
        )
        for worker in targets:
            required[worker.id] += ram

    models = await ModelInstance.all_by_fields(
        session, {"cluster_id": service.cluster_id}
    )
    resources = await load_resource_view(session, models, cluster_id=service.cluster_id)
    for worker in workers:
        if not required[worker.id]:
            continue
        memory = worker.status.memory if worker.status else None
        if memory is None or memory.total is None:
            raise BadRequestException(
                message=f"Memory capacity unavailable for worker '{worker.name}'"
            )
        reserved = worker.system_reserved or SystemReserved()
        # Match config defaults without changing the persisted worker snapshot.
        capacity_worker = worker.model_copy(
            update={
                "system_reserved": SystemReserved(
                    ram=reserved.ram or 0, vram=reserved.vram or 0
                )
            }
        )
        available = resources.allocatable(capacity_worker).ram
        if required[worker.id] > available:
            raise BadRequestException(
                message=(
                    f"Insufficient RAM on worker '{worker.name}': the cache service "
                    f"requires {byte_to_gib(required[worker.id])} GiB, but only "
                    f"{byte_to_gib(available)} GiB is available for allocation."
                )
            )


def _worker_runtimes(worker: Worker) -> List[Tuple[str, Optional[str]]]:
    """Derive reported (backend, variant) coordinates for a worker.

    Returns an empty list when the worker has not reported GPU inventory yet
    (``status is None``, ``status.gpu_devices is None``, or a provisioning
    placeholder with an empty device list and no reported host capacity), so
    unreported workers are not misclassified as CPU-only.
    """
    status = worker.status
    if status is None or status.gpu_devices is None:
        return []
    if status.gpu_devices:
        runtimes: List[Tuple[str, Optional[str]]] = []
        for device in status.gpu_devices:
            backend = (device.type or "").strip().lower()
            if not backend:
                continue
            variant = None
            if backend == "cann":
                arch_family = getattr(device, "arch_family", None)
                resolved = get_ascend_cann_variant(arch_family) if arch_family else None
                variant = (
                    resolved.lower() if resolved else None
                ) or ASCEND_DEFAULT_VARIANT
            runtimes.append((backend, variant))
        return runtimes
    state = getattr(worker, "state", None)
    if isinstance(state, WorkerStateEnum) and state.is_provisioning:
        return []
    cpu = getattr(status, "cpu", None)
    memory = getattr(status, "memory", None)
    if (cpu is not None and (cpu.total or 0) > 0) or (
        memory is not None and (memory.total or 0) > 0
    ):
        return [(CPU_BACKEND, None)]
    return []


def _select_target_workers(
    workers: Sequence[Worker],
    service: CacheServiceBase,
    provider: CacheProvider,
) -> List[Worker]:
    """Select the cluster workers that enabled components will place on.

    Matches placement in ``CacheServiceController``: workers are filtered by
    ``worker_selector`` and ordered with ``worker_id`` first; enabled
    ``per_node`` components run on every matching worker, while enabled
    ``replicas`` components take the first ``replica_count`` workers.
    """
    matched = sorted(
        (
            worker
            for worker in workers
            if label_matching(service.worker_selector or {}, worker.labels or {})
        ),
        key=lambda worker: (worker.id != service.worker_id, worker.id),
    )
    if not matched:
        return []

    fields = service.config.fields if service.config else None
    selected_ids = set()
    for component, topology in provider.component_layouts().items():
        if not provider.component_enabled(component, fields):
            continue
        if topology == "per_node":
            return matched
        replicas = provider.component_replica_count(component, fields)
        for worker in matched[:replicas]:
            selected_ids.add(worker.id)

    return [worker for worker in matched if worker.id in selected_ids]


def _has_runtime_version_split(
    provider: CacheProvider,
    default_config: CacheProviderVersionConfig,
) -> bool:
    """Whether another declared version covers a runtime the default does not."""
    if not provider.versions or len(provider.versions) <= 1:
        return False
    if not default_config.runtime_images:
        return False
    default_runtimes = set(default_config.runtime_images)
    return any(
        not cfg.runtime_images or bool(set(cfg.runtime_images) - default_runtimes)
        for cfg in provider.versions.values()
    )


async def _resolve_and_validate_provider_version(
    session: SessionDep,
    cache_service_in: CacheServiceCreate,
    provider: Optional[CacheProvider],
    *,
    omitted_version: bool,
) -> None:
    """Pin an omitted version and verify runtime compatibility on create.

    For providers whose accelerator families sit on different package versions,
    omitted versions are resolved against target workers' reported runtimes and
    deferred while GPU inventory is still unreported. Explicit (and resolved)
    versions carrying ``runtime_images`` are rejected when target workers have
    reported runtimes and none can run the version.
    """
    if provider is None or cache_service_in.provider_version == CUSTOM_VERSION:
        return

    version_config, resolved_version = provider.get_version_config(
        cache_service_in.provider_version
    )
    if version_config is None:
        return

    runtime_split = omitted_version and _has_runtime_version_split(
        provider, version_config
    )
    if not runtime_split and omitted_version:
        cache_service_in.provider_version = resolved_version

    if not runtime_split and not version_config.runtime_images:
        return

    workers = await Worker.all_by_fields(
        session,
        {"cluster_id": cache_service_in.cluster_id},
        extra_conditions=[Worker.deleted_at.is_(None)],
    )
    target_workers = _select_target_workers(workers, cache_service_in, provider)
    runtimes = [rt for worker in target_workers for rt in _worker_runtimes(worker)]

    if runtime_split:
        if not runtimes:
            cache_service_in.provider_version = None
            return
        resolved = provider.default_version_for_runtimes(runtimes)
        if resolved:
            cache_service_in.provider_version = resolved
            version_config, _ = provider.get_version_config(resolved)

    if (
        version_config is not None
        and version_config.runtime_images
        and runtimes
        and not any(
            version_config.supports_runtime(backend, variant)
            for backend, variant in runtimes
        )
    ):
        raise BadRequestException(
            message=(
                f"Cache provider '{provider.name}' version "
                f"'{cache_service_in.provider_version}' has no compatible image "
                "for the target workers"
            )
        )


def _validate_cache_service_provider(
    cache_service_in: CacheServiceCreate,
    provider: Optional[CacheProvider],
    creating: bool = True,
    pin_default: bool = True,
) -> None:
    """Reject provider/version combinations the catalog can't serve."""
    if provider is None:
        raise BadRequestException(
            message=f"Unknown cache provider '{cache_service_in.provider_name}'"
        )

    # The catalog lists a provider this installation cannot run so the
    # choice stays visible; the declaration holding a card's place carries
    # nothing to launch, so a service naming it could only fail later.
    # Only on the way in: a service that exists while its provider stops
    # being available still has instances writing their state back, and
    # refusing those writes loses the very reports that say what happened.
    if creating and provider.unavailable_reason:
        raise BadRequestException(
            message=(
                f"Cache provider '{provider.name}' is not available: "
                f"{localized_default(provider.unavailable_reason)}"
            )
        )

    # A provider declaring no versions publishes no image of its own, so
    # every service supplies one — which is what the reserved "custom"
    # identifier stands for. Naming it is then redundant: an omitted
    # version reads as it, instead of failing a version lookup that could
    # never resolve.
    if (
        not provider.versions
        and provider.custom_version
        and not cache_service_in.provider_version
    ):
        cache_service_in.provider_version = CUSTOM_VERSION

    # The reserved "custom" identifier is not a catalog version; it is
    # checked by _validate_cache_service_custom_version.
    if cache_service_in.provider_version == CUSTOM_VERSION:
        return

    version_config, resolved_version = provider.get_version_config(
        cache_service_in.provider_version
    )
    if version_config is None:
        # Nothing resolved at all: a provider reading its release line off the
        # runner images has none where no image this installation carries holds
        # the package, and there is no version name to quote back.
        raise BadRequestException(
            message=(
                f"Cache provider '{provider.name}' has no version "
                f"'{resolved_version}'"
                if resolved_version
                else f"Cache provider '{provider.name}' declares no versions"
            )
        )

    # An omitted version means the provider's default, and that default is
    # read again at every instance start: for a provider reading its release
    # line off the runner images it moves whenever those are upgraded, which
    # would change the image under a running service. The spec digest hashes
    # the stored version, so it would not even show the drift. Storing what
    # the default resolved to makes the version the service's own.
    #
    # On the way in only. An edit carries the fields it changes, so an absent
    # version means "unchanged" — assigning one here would enter
    # model_fields_set and write today's default over what the service pins.
    if creating and pin_default:
        cache_service_in.provider_version = resolved_version


def _validate_cache_service_custom_version(
    cache_service_in: CacheServiceBase, provider: Optional[CacheProvider]
) -> None:
    """The reserved provider_version "custom" pins a user-supplied container
    image: the provider must opt in and config.image carries the image.
    With any declared version the provider's image is rendered instead, so
    a supplied config.image would be silently ignored — reject it up
    front."""
    image = cache_service_in.config.image if cache_service_in.config else None

    if cache_service_in.provider_version != CUSTOM_VERSION:
        if image:
            raise BadRequestException(
                message=(
                    f"config.image is only applicable when provider_version "
                    f"is '{CUSTOM_VERSION}'"
                )
            )
        return

    if provider is None or not provider.custom_version:
        raise BadRequestException(
            message=(
                f"Cache provider '{cache_service_in.provider_name}' does not "
                f"allow the custom version"
            )
        )

    if not image or not image.strip():
        raise BadRequestException(
            message=(
                f"config.image is required when provider_version is "
                f"'{CUSTOM_VERSION}'"
            )
        )


def _validate_cache_service_config(
    cache_service_in: CacheServiceBase, provider: Optional[CacheProvider]
) -> None:
    """Config parameters are a free-form escape hatch passed to a
    component's command line; only items that can never form a valid
    command token are rejected. The component they are keyed by has to be
    one the provider declares, though — flags filed under a role that
    does not exist would simply never be passed to anything."""
    config = cache_service_in.config
    if config is None or config.parameters is None:
        return

    known = set(provider.components) if provider and provider.components else {""}
    for component, parameters in config.parameters.items():
        if component not in known:
            raise BadRequestException(
                message=(
                    f"config.parameters names component '{component}', which "
                    f"cache provider '{cache_service_in.provider_name}' does "
                    f"not declare"
                )
            )
        for parameter in parameters or []:
            if not isinstance(parameter, str) or not parameter.strip():
                raise BadRequestException(
                    message="config.parameters items must be non-empty strings"
                )


def _l2_adapter_enabled(
    storage: CacheServiceL2Storage,
    backend_key: str,
    backend_spec: CacheProviderL2Backend,
) -> bool:
    if not backend_spec.adapter_flag_optional:
        if storage.adapter_flag_enabled is not None:
            raise BadRequestException(
                message=(
                    f"adapter_flag_enabled is not applicable to L2 "
                    f"backend '{backend_key}'"
                )
            )
        return True

    enabled = (
        backend_spec.adapter_flag_default
        if storage.adapter_flag_enabled is None
        else storage.adapter_flag_enabled
    )
    if not enabled:
        # Hidden fields have no runtime meaning while the adapter is disabled.
        storage.params = {}
    return enabled


def _l2_required_fields(backend_spec: CacheProviderL2Backend):
    mapped_names = set(backend_spec.adapter_params.values())
    if backend_spec.adapter_backend and not mapped_names:
        mapped_names = {field.name for field in backend_spec.fields}
    if backend_spec.adapter_params or backend_spec.adapter_backend:
        return [
            field
            for field in backend_spec.fields
            if field.name in mapped_names or field.env_name
        ]
    return backend_spec.fields


def _validate_l2_storage_params(
    backend_key: str,
    backend_spec: CacheProviderL2Backend,
    params: Dict[str, Any],
) -> None:
    declared = {field.name: field for field in backend_spec.fields}
    unknown = sorted(set(params) - set(declared))
    if unknown:
        raise BadRequestException(
            message=(
                f"Unknown L2 storage parameter(s) for backend "
                f"'{backend_key}': " + ", ".join(unknown)
            )
        )

    missing = [
        field.name
        for field in _l2_required_fields(backend_spec)
        if field.required
        and (params.get(field.name) is None or params.get(field.name) == "")
    ]
    if missing:
        raise BadRequestException(
            message=(
                f"Missing required L2 storage parameter(s) for backend "
                f"'{backend_key}': " + ", ".join(missing)
            )
        )

    for name, value in params.items():
        field = declared[name]
        if (
            field.type == "number"
            and value is not None
            and (isinstance(value, bool) or not isinstance(value, (int, float)))
        ):
            raise BadRequestException(
                message=f"L2 storage parameter '{name}' must be a number"
            )


def _record_l2_env_sources(
    backend_key: str,
    backend_spec: CacheProviderL2Backend,
    params: Dict[str, Any],
    env_sources: Dict[str, str],
) -> None:
    for field in backend_spec.fields:
        if not field.env_name:
            continue
        value = params.get(field.name, field.default)
        if value is None or value == "":
            continue
        if field.env_name in env_sources:
            raise BadRequestException(
                message=(
                    f"L2 storage entries '{env_sources[field.env_name]}' "
                    f"and '{backend_key}' both deliver the env var "
                    f"'{field.env_name}'; only one entry may set it"
                )
            )
        env_sources[field.env_name] = backend_key


def _validate_cache_service_l2_storage(
    cache_service_in: CacheServiceBase, provider: Optional[CacheProvider]
) -> None:
    """L2 storage config only applies to managed services and must match the
    provider's declared adapter backends. Each entry is checked for a known
    backend key, all required fields set, no undeclared parameter names
    (typo guard), and numeric values for number-typed fields; optional adapter
    backends skip and clear their hidden fields while disabled. Across entries,
    no two may deliver a value through the same env var — env vars are
    process-global, so the values would clobber each other."""
    config = cache_service_in.config
    if config is None or config.l2_storages is None:
        return

    # An empty list means "no L2 storage"; store the canonical form.
    if not config.l2_storages:
        config.l2_storages = None
        return

    if provider is None or not provider.l2_adapter_flag:
        raise BadRequestException(
            message=(
                f"Cache provider '{cache_service_in.provider_name}' "
                f"does not support L2 storage"
            )
        )

    env_sources: Dict[str, str] = {}
    for l2_storage in config.l2_storages:
        backend_key = l2_storage.backend
        backend_spec = provider.l2_backends.get(backend_key)
        if backend_spec is None:
            raise BadRequestException(
                message=(
                    f"Cache provider '{provider.name}' has no L2 storage "
                    f"backend '{backend_key}'"
                )
            )

        if not _l2_adapter_enabled(l2_storage, backend_key, backend_spec):
            continue

        params = l2_storage.params or {}
        _validate_l2_storage_params(backend_key, backend_spec, params)
        _record_l2_env_sources(backend_key, backend_spec, params, env_sources)


def _validate_cache_service_worker_selector(
    cache_service_in: CacheServiceBase,
) -> None:
    """worker_selector narrows which cluster workers a service may place
    instances on, whatever its topology: per_node components run on the
    ones it matches, replicas components pick theirs from the same set.
    Nothing to reject, then — only the empty form to canonicalize, so
    "no selector" is one value rather than two."""
    selector = cache_service_in.worker_selector
    if not selector:
        # An empty selector means "every worker"; store the canonical form.
        cache_service_in.worker_selector = None
        return


def _validate_management_url(
    cache_service_in: CacheServiceCreate, provider: Optional[CacheProvider]
) -> None:
    """Validate the engine-management link and canonicalize blanks to None.

    Runs with the top-level validators, after
    ``_validate_cache_service_provider`` has rejected unknown providers.
    """
    if cache_service_in.config is None:
        return
    management_url = (cache_service_in.config.management_url or "").strip()
    cache_service_in.config.management_url = management_url or None
    if not management_url:
        return
    if provider is None or not provider.management_url:
        raise BadRequestException(
            message=(
                f"config.management_url is not supported by cache "
                f"provider '{cache_service_in.provider_name}'"
            )
        )
    if len(management_url) > 2048:
        raise BadRequestException(
            message="config.management_url must be at most 2048 characters"
        )
    try:
        validate_http_url(
            management_url,
            allowed_schemes=("http", "https"),
            allow_credentials=False,
            max_length=None,
        )
    except CredentialsInURLError:
        raise BadRequestException(
            message="config.management_url must not embed credentials"
        ) from None
    except URLSecurityError:
        raise BadRequestException(
            message="config.management_url must be a valid http(s) URL"
        ) from None


async def _validate_cache_service_placement(
    session,
    cache_service_in: CacheServiceCreate,
    provider: Optional[CacheProvider] = None,
) -> Optional[Worker]:
    """Enforce the placement contract.

    A replicas-topology service may pin one instance to an explicitly
    chosen worker (worker_id, validated against the cluster); without a
    pin the controller places instances itself. Per-node providers derive
    their placement from the cluster's workers, so a worker pick would be
    meaningless.
    """
    if provider is None:
        provider = await get_cache_provider(session, cache_service_in.provider_name)
    layouts = provider.component_layouts() if provider else {"": "replicas"}
    if all(topology == "per_node" for topology in layouts.values()):
        if cache_service_in.worker_id is not None:
            raise BadRequestException(
                message=(
                    f"worker_id is not applicable for cache provider "
                    f"'{cache_service_in.provider_name}': it runs one "
                    "instance per worker node, and instances follow "
                    "the cluster's workers"
                )
            )
        return None
    if cache_service_in.worker_id:
        worker = await Worker.one_by_id(session, cache_service_in.worker_id)
        if worker is None or worker.deleted_at is not None:
            raise BadRequestException(
                message=f"Worker {cache_service_in.worker_id} not found"
            )
        if worker.cluster_id != cache_service_in.cluster_id:
            raise BadRequestException(
                message="The selected worker does not belong to the selected cluster"
            )
        return worker
    return None


def _validate_required_fields(
    cache_service_in: CacheServiceBase, provider, values: Dict[str, Any]
) -> None:
    """A required field must resolve to something the templates can
    render — the configured value or the declared default. A field behind
    a visibility gate is required only while that gate matches: the form
    does not offer it otherwise, so demanding it would block every
    service that leaves the feature off."""
    # The gates read the values the launch would render, not the ones the
    # request carried: a gate behind a closed gate of its own resolves to
    # its gated default, and a field the form never offered must not be
    # demanded because a stale value makes its gate look open.
    resolved = resolved_field_values(provider.fields, values)
    for field in provider.fields:
        if not field.required:
            continue
        if field.visible_by:
            if resolved.get(field.visible_by) != field.visible_when:
                continue
        value = resolved.get(field.name)
        if value is None or value == "":
            raise BadRequestException(
                message=(
                    f"config.fields.{field.name} is required for "
                    f"provider '{cache_service_in.provider_name}'"
                )
            )


def _validate_fields(
    cache_service_in: CacheServiceBase,
    provider: Optional[CacheProvider],
    stored: Optional[Dict[str, Any]] = None,
    enforce_required: bool = True,
) -> None:
    """config.fields must match the provider's fields declaration:
    an unknown name is a typo (the worker would silently ignore it), and a
    non-numeric value or an off-list option would render into the cache
    server command and crash-loop the container through its restart
    budget."""
    config = cache_service_in.config
    values = (config.fields if config else None) or {}
    if provider is None:
        return
    # An update is a partial body — ``BaseModelMixin.update`` merges only the
    # fields it set — so a request that carries no config at all is not a
    # service with no fields. Requiredness is judged against what the service
    # will hold, which on create is the request alone.
    #
    # Judged only for a caller that decides the configuration. A worker
    # reporting instance state sets no fields at all, so the values judged
    # would be the stored row's: the moment a declaration gains a required
    # field the service predates, every one of those reports is refused, and
    # what is lost is the account of what happened to a service that already
    # cannot start. The edit that fills the field in is a user's to make.
    if enforce_required:
        _validate_required_fields(
            cache_service_in, provider, {**(stored or {}), **values}
        )
    if not values:
        return
    declared = {field.name: field for field in provider.fields}
    for name, value in values.items():
        field = declared.get(name)
        if field is None:
            raise BadRequestException(
                message=(
                    f"config.fields.{name} is not declared by provider "
                    f"'{cache_service_in.provider_name}'"
                )
            )
        if value is None or value == "":
            continue
        if field.type == "number":
            try:
                number = float(value)
            except (TypeError, ValueError):
                raise BadRequestException(
                    message=f"config.fields.{name} must be a number"
                )
            if (field.min is not None and number < field.min) or (
                field.max is not None and number > field.max
            ):
                raise BadRequestException(
                    message=(
                        f"config.fields.{name} must be between "
                        f"{field.min} and {field.max}"
                    )
                )
        elif field.type == "boolean":
            if not isinstance(value, bool):
                raise BadRequestException(
                    message=f"config.fields.{name} must be a boolean"
                )
        option_values = field.option_values() if field.options else []
        if option_values and str(value) not in option_values:
            raise BadRequestException(
                message=(
                    f"config.fields.{name} must be one of "
                    f"{', '.join(option_values)}"
                )
            )
        # String values reach shell tokens and JSON templates verbatim.
        if isinstance(value, str) and any(
            ch in value for ch in ('"', "\\", "\n", "\r")
        ):
            raise BadRequestException(
                message=(
                    f"config.fields.{name} must not contain quotes, "
                    "backslashes, or line breaks"
                )
            )


@router.post("", response_model=CacheServicePublic)
async def create_cache_service(
    session: SessionDep, ctx: TenantContextDep, cache_service_in: CacheServiceCreate
):
    # A cache service always lives on a concrete cluster — there is no
    # default-cluster resolution for it, so the caller must choose one.
    if not cache_service_in.cluster_id:
        raise BadRequestException(message="cluster_id is required")

    # Resolve the owning Org first — admin in "All" mode (no current
    # principal) inherits the chosen cluster's Org, or falls back to the
    # platform Org. The same value drives both the uniqueness pre-check
    # below and the row we stamp on insert.
    target_org_id = ctx.current_principal_id
    cluster = None
    if target_org_id is None:
        cluster = await Cluster.one_by_id(session, cache_service_in.cluster_id)
        if cluster is None:
            raise NotFoundException(
                message=f"Cluster {cache_service_in.cluster_id} not found"
            )
        target_org_id = cluster.owner_principal_id
    if target_org_id is None:
        target_org_id = platform_principal_id()

    # The chosen cluster must exist, be visible to the caller, and be owned
    # by the target Org.
    await assert_cluster_belongs_to_org(
        ctx, session, cache_service_in.cluster_id, target_org_id, cluster=cluster
    )

    # Cache service names are unique within their Org.
    existing = await CacheService.one_by_fields(
        session,
        {"name": cache_service_in.name, "owner_principal_id": target_org_id},
    )
    if existing:
        raise AlreadyExistsException(
            message=(
                f"Cache service with name '{cache_service_in.name}' already exists."
            )
        )

    # Resolved once and handed to every check below: they all judge the same
    # declaration, and the catalog is a table now.
    provider = await get_cache_provider(session, cache_service_in.provider_name)
    omitted_version = not cache_service_in.provider_version
    _validate_cache_service_provider(cache_service_in, provider, pin_default=False)
    _validate_cache_service_custom_version(cache_service_in, provider)
    _validate_cache_service_config(cache_service_in, provider)
    _validate_management_url(cache_service_in, provider)
    _validate_fields(cache_service_in, provider)
    _validate_cache_service_l2_storage(cache_service_in, provider)
    _validate_cache_service_worker_selector(cache_service_in)
    _reject_placeholder_secrets(cache_service_in, provider)
    worker = await _validate_cache_service_placement(
        session, cache_service_in, provider
    )
    await _resolve_and_validate_provider_version(
        session, cache_service_in, provider, omitted_version=omitted_version
    )
    _validate_resource_claims(cache_service_in, provider)
    await _validate_cache_service_memory(session, cache_service_in, provider)

    cache_service_dict = cache_service_in.model_dump()
    cache_service_dict["owner_principal_id"] = target_org_id
    cache_service_dict["state"] = CacheServiceStateEnum.PENDING

    try:
        cache_service = await CacheService.create(session, cache_service_dict)
    except Exception as e:
        raise InternalServerErrorException(
            message=f"Failed to create cache service: {e}"
        )

    worker_name = getattr(worker, "name", None) if worker is not None else None
    if _system_caller(ctx):
        return _detached_public(cache_service, worker_name=worker_name)
    return _redacted_for_user(cache_service, provider, worker_name=worker_name)


@router.put("/{id}", response_model=CacheServicePublic)
async def update_cache_service(
    session: SessionDep,
    ctx: TenantContextDep,
    id: int,
    cache_service_in: CacheServiceUpdate,
):
    cache_service = await CacheService.one_by_id(session, id)
    assert_resource_visible(
        ctx, cache_service, not_found_message="Cache service not found"
    )

    # Resolved once and handed to every check below. Read against the stored
    # row's provider: a user caller cannot re-point that field, and a system
    # caller writing state back has no business changing what the service is.
    provider = await get_cache_provider(session, cache_service.provider_name)

    # SYSTEM principals (workers writing back state / port / health) may
    # touch any field. User callers cannot re-point the identity fields
    # that drive deployment — a provider or cluster change is a different
    # service, not an edit. Config edits stay allowed.
    is_system = ctx.user is not None and ctx.user.kind == PrincipalType.SYSTEM
    if not is_system:
        immutable_fields = {
            "provider_name": cache_service.provider_name,
            "cluster_id": cache_service.cluster_id,
        }
        for field_name, current_value in immutable_fields.items():
            if getattr(cache_service_in, field_name) != current_value:
                raise BadRequestException(
                    message=f"Field '{field_name}' cannot be changed"
                )
        # Redacted reads round-trip through edits: placeholder values mean
        # "unchanged" and are restored from the stored row before the
        # validations below see them.
        _restore_secret_params(cache_service_in, cache_service, provider)

        # Renames stay unique per Org — without the pre-check the unique
        # constraint surfaces as a 500 instead of a conflict.
        if cache_service_in.name != cache_service.name:
            existing = await CacheService.one_by_fields(
                session,
                {
                    "name": cache_service_in.name,
                    "owner_principal_id": cache_service.owner_principal_id,
                },
            )
            if existing:
                raise AlreadyExistsException(
                    message=(
                        f"Cache service with name '{cache_service_in.name}' "
                        "already exists."
                    )
                )

    # Update runs the same validation set as create: without it, a
    # provider_version unknown to the catalog or a cleared required field
    # only surfaces as a worker-side start failure, and worker_id could
    # be re-pointed across clusters.
    #
    # Every one of them judges the service against its declaration, so a
    # service whose provider the catalog no longer carries — an extension
    # uninstalled, a configured document that dropped it — has nothing to be
    # judged against. Refusing the write instead would take the service's own
    # instances offline in the reports sense: the worker writing their state
    # back is a system caller updating this row, and losing those writes loses
    # the very account of what happened to a service that can no longer start.
    if provider is not None:
        _validate_cache_service_provider(cache_service_in, provider, creating=False)
        _validate_cache_service_custom_version(cache_service_in, provider)
        _validate_cache_service_config(cache_service_in, provider)
        _validate_management_url(cache_service_in, provider)
        _validate_fields(
            cache_service_in,
            provider,
            stored=(cache_service.config.fields if cache_service.config else None),
            enforce_required=not is_system,
        )
        # User edits always validate the effective spec; runtime-only worker
        # updates must still work when the stored declaration cannot be resolved.
        if (
            not is_system
            or {"config", "provider_version"} & cache_service_in.model_fields_set
        ):
            effective = CacheServiceBase.model_validate(
                cache_service, from_attributes=True
            )
            effective = CacheServiceBase.model_validate(
                {
                    **effective.model_dump(),
                    **cache_service_in.model_dump(exclude_unset=True),
                }
            )
            _validate_resource_claims(effective, provider)
        _validate_cache_service_l2_storage(cache_service_in, provider)
    elif is_system:
        # A worker reporting what happened to a service that can no longer
        # start is the one write worth taking without a declaration to judge
        # it against; losing it loses that account.
        logger.warning(
            f"Cache service {cache_service.name} names cache provider "
            f"'{cache_service.provider_name}', which the catalog no longer "
            f"carries; taking a system write without the checks that read a "
            f"declaration."
        )
    else:
        # A configuration edit is not: every value here is rendered into a
        # container command or a config file, and with no declaration there is
        # nothing to judge a field name, an option or a capacity against.
        raise BadRequestException(
            message=(
                f"Cache provider '{cache_service.provider_name}' is no longer "
                f"in the catalog, so this service's configuration cannot be "
                f"validated. Restore the provider to edit it, or delete the "
                f"service."
            )
        )
    _validate_cache_service_worker_selector(cache_service_in)
    # Restore resolved every placeholder above; anything still carrying
    # the literal sentinel would be stored as the secret itself.
    _reject_placeholder_secrets(cache_service_in, provider)
    worker = None
    if provider is not None:
        worker = await _validate_cache_service_placement(
            session, cache_service_in, provider
        )

    try:
        await cache_service.update(session, cache_service_in)
    except Exception as e:
        raise InternalServerErrorException(
            message=f"Failed to update cache service: {e}"
        )

    worker_id = getattr(cache_service, "worker_id", None)
    if worker is not None and worker.id == worker_id:
        worker_name = getattr(worker, "name", None)
    else:
        worker_names = await fetch_worker_names(session, [worker_id])
        worker_name = worker_names.get(worker_id)
    if is_system:
        return _detached_public(cache_service, worker_name=worker_name)
    return _redacted_for_user(cache_service, provider, worker_name=worker_name)


async def _models_referencing_cache_service(
    session, cache_service: CacheService
) -> List[Model]:
    """Models whose shared extended KV cache points at this service.
    ``extended_kv_cache`` is a JSON column, so the reference scan runs in
    Python over the owner Org's models rather than with dialect-specific
    JSON predicates."""
    models = await Model.all_by_fields(
        session, {"owner_principal_id": cache_service.owner_principal_id}
    )
    return [
        model
        for model in models
        if model.deleted_at is None
        and cache_service.id in shared_cache_service_ids_by_role(model).values()
    ]


@router.delete("/{id}")
async def delete_cache_service(session: SessionDep, ctx: TenantContextDep, id: int):
    cache_service = await CacheService.one_by_id(
        session, id, options=[selectinload(CacheService.instances)]
    )
    assert_resource_visible(
        ctx, cache_service, not_found_message="Cache service not found"
    )

    # A model whose shared extended KV cache points at this service would
    # silently lose its cache backend on delete.
    models = await _models_referencing_cache_service(session, cache_service)
    referencing = sorted(model.name for model in models)
    if referencing:
        raise BadRequestException(
            message=("Cache service is in use by model(s): " + ", ".join(referencing))
        )

    try:
        await CacheServiceService(session).delete(cache_service)
    except Exception as e:
        raise InternalServerErrorException(
            message=f"Failed to delete cache service: {e}"
        )
