import secrets
import datetime
import base64
import uuid
import logging
import asyncio
from typing import Annotated, Optional, List, Dict, Any, Set, Tuple
from sqlalchemy import and_, or_
from sqlmodel import col, select
from sqlmodel.ext.asyncio.session import AsyncSession
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import defer, selectinload
from urllib.parse import urlencode
from fastapi import APIRouter, Depends, Header, Query, Response, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse, RedirectResponse
from pydantic import StringConstraints, ValidationError

from gpustack import envs
from gpustack.api.streaming import tenant_streaming
from gpustack.mixins.immutable import allow_immutable_field_update
from gpustack.api.exceptions import (
    AlreadyExistsException,
    ConflictException,
    InternalServerErrorException,
    NotFoundException,
    ForbiddenException,
    InvalidException,
)
from gpustack.api.auth import is_server_token_principal
from gpustack.client.worker_manager_clients import REGISTRATION_IDEMPOTENCY_HEADER
from gpustack.config.config import get_global_config
from gpustack.api.tenant import (
    assert_resource_visible,
    assert_org_owned_writable,
    tenant_list_conditions,
)
from gpustack.server.deps import (
    SessionDep,
    CurrentUserDep,
    TenantContextDep,
)
from gpustack.server.db import async_session
from gpustack.server.settings.container_registry import effective_registry
from gpustack.server.worker_status_buffer import (
    heartbeat_flush_buffer,
    heartbeat_flush_buffer_lock,
    pending_proxy_ready_workers,
    request_worker_status_flush,
    worker_status_flush_buffer,
    worker_status_flush_buffer_lock,
)
from gpustack.schemas.models import ModelInstance
from gpustack.utils.model_instance_workers import (
    get_model_instance_worker_match,
)
from gpustack.schemas.workers import (
    Maintenance,
    WorkerCreate,
    WorkerListParams,
    WorkerPublic,
    WorkerUpdate,
    WorkerLabelsUpdate,
    WorkerLabelOption,
    WorkersPublic,
    Worker,
    WorkerRegistrationPublic,
    WorkerStatusStored,
    WorkerStateEnum,
)
from gpustack.policies.base import Allocated
from gpustack.policies.resource_view import compute_allocatable, gpu_vram_usage
from gpustack.server.bus import WORKER_STATUS_TOPIC, Event, EventType, event_field
from gpustack.server.cache import get_cache_by_key_sync, is_distributed_cache_enabled
from gpustack.server.worker_allocated_cache import (
    get_worker_allocated,
    get_workers_allocated,
)
from gpustack.schemas.clusters import (
    Cluster,
    ClusterProvider,
    Credential,
    ClusterStateEnum,
)
from gpustack.schemas.common import DatabaseId
from gpustack.schemas.principals import Principal, PrincipalType
from gpustack.schemas.api_keys import ApiKey
from gpustack.schemas.config import (
    ModelInstanceProxyModeEnum,
    SensitivePredefinedConfig,
    PredefinedConfig,
    PredefinedConfigNoDefaults,
)
from gpustack.security import (
    GENERATED_ACCESS_KEY_BYTES,
    generate_access_key,
    generate_secret_key,
    get_secret_hash,
    new_secret_key_digest,
    API_KEY_PREFIX,
)
from gpustack.server.cluster_load import populate_cluster_summary_counts
from gpustack.server.services import ClusterService, WorkerService
from gpustack.server.worker_tunnel import publish_worker_tunnel_release
from gpustack.cloud_providers.common import key_bytes_to_openssh_pem
from gpustack.utils.grafana import resolve_grafana_base_url
from gpustack.utils.labels import LabelFilter
from gpustack.utils.network import is_heartbeat_offline
from gpustack.utils.url_security import (
    URLSecurityError,
    validate_host_address,
    validate_port,
)

router = APIRouter()
system_name_prefix = "system/worker"
logger = logging.getLogger(__name__)


# Semaphore for creating workers to prevent db contention
# FIXME: replace with an optimized implementation
create_worker_semaphore = asyncio.Semaphore(10)

_REGISTRATION_UUID_NAMESPACE = uuid.UUID("5d0f6c1e-0f0b-4a86-9f0c-7a1c3b1d4792")
_REGISTRATION_ACCESS_KEY_NAMESPACE = uuid.UUID("b1f4a7f2-63c5-4a0e-8d5b-2e9d0c7a4792")


def _strip_topology_from_status_dict(status: Optional[dict]) -> None:
    """Drop the heavy single-node topology matrix from public worker status."""
    if isinstance(status, dict):
        status['topology'] = None


def _strip_topology_from_worker_public(worker: Any) -> None:
    """Clear status.topology on a WorkerPublic copy without mutating ORM state."""
    if (
        isinstance(worker, WorkerPublic)
        and worker.status is not None
        and worker.status.topology is not None
    ):
        worker.status = worker.status.model_copy(update={'topology': None})


def to_worker_public(
    input: Worker,
    me: bool,
    allocated: Optional[Allocated] = None,
) -> WorkerPublic:
    data = input.model_dump()
    if me:
        data['me'] = me

    _strip_topology_from_status_dict(data.get('status'))
    public = WorkerPublic.model_validate(data)
    _inject_allocated(public, allocated or Allocated(ram=0, vram={}))
    return public


def _inject_allocated(worker: WorkerPublic, allocated: Allocated):
    """Override the allocated and allocatable memory of the worker and its GPUs
    with values computed server-side from current ModelInstance assignments.

    The worker's self-reported values are ignored: they can lag arbitrarily
    when the worker is offline or its cache is stale. Following the K8s
    Node.Allocated pattern, the orchestrator's view of "what's scheduled
    here" is what the UI shows.
    """
    status = worker.status
    if status is None:
        return
    if status.memory is not None:
        status.memory.allocated = allocated.ram
        status.memory.allocatable = (
            compute_allocatable(worker, allocated).ram
            if status.memory.total is not None
            else None
        )
    usage = gpu_vram_usage(worker, allocated)
    for device in status.gpu_devices or []:
        if device.memory is None:
            continue
        vram = usage[(device.type or "", device.index)]
        device.memory.allocated = vram.allocated
        device.memory.allocatable = vram.allocatable


async def _lookup_allocated(worker_id: int) -> Allocated:
    """Cache-backed lookup for a worker. Per-worker cache key
    invalidated by ModelInstanceService on writes that touch this worker
    (see server.worker_allocated_cache)."""
    return await get_worker_allocated(worker_id)


async def _inject_allocated_into_event(event: Event):
    """Mutate a Worker watch event so its WorkerPublic omits heavy topology
    and carries the same server-computed allocated as the REST response.
    The persisted worker.status.*.allocated is None (workers don't report it
    anymore), so without this the UI would receive the watch event and flash
    to 0 right after the REST fetch showed the correct value.
    """
    _strip_topology_from_worker_public(event.data)
    # DELETED events arrive with data={"id": N} (ID-only) — nothing to mutate.
    if event.type == EventType.DELETED:
        return
    worker = event.data
    if (
        not isinstance(worker, WorkerPublic)
        or worker.id is None
        or worker.status is None
    ):
        return

    _inject_allocated(worker, await _lookup_allocated(worker.id))


def _build_worker_list_filters(name, uuid, cluster_id, search, state=None):
    fuzzy_fields = {"name": search} if search else {}
    fields = {}
    if name:
        fields["name"] = name
    if uuid:
        fields["worker_uuid"] = uuid
    if cluster_id:
        fields["cluster_id"] = cluster_id
    if state:
        fields["state"] = state
    return fields, fuzzy_fields


def _normalize_worker_order_by(order_by):
    if not order_by:
        return order_by
    out = []
    for field, direction in order_by:
        # maps gpus (gpu count) to internal JSON array length representation
        if field == "gpus":
            out.append(("status.gpu_devices[]", direction))
        else:
            out.append((field, direction))
    return out


def _worker_label_watch(label_filter_groups, fields, fuzzy_fields):
    """Track membership so label or state edits remove or add workers in a watched list."""
    matched_ids = set()

    def matches(worker):
        event = Event(type=EventType.UPDATED, data=worker)
        return (
            Worker._match_fields(event, fields)
            and Worker._match_fuzzy_fields(event, fuzzy_fields)
            and all(
                any(
                    label_filter.matches(event_field(worker, "labels"))
                    for label_filter in group
                )
                for group in label_filter_groups.values()
            )
        )

    def include(worker):
        return event_field(worker, "id") in matched_ids or matches(worker)

    async def transform(event):
        worker_id = event.id
        if not matches(event.data):
            matched_ids.discard(worker_id)
            event.type = EventType.DELETED
            event.data = {"id": worker_id}
            event.changed_fields = {}
            return
        if event.type == EventType.DELETED:
            matched_ids.discard(worker_id)
            _strip_topology_from_worker_public(event.data)
            return
        if worker_id not in matched_ids:
            event.type = EventType.CREATED
        matched_ids.add(worker_id)
        await _inject_allocated_into_event(event)

    return include, transform


@router.get("", response_model=WorkersPublic)
async def get_workers(
    user: CurrentUserDep,
    ctx: TenantContextDep,
    params: WorkerListParams = Depends(),
    name: str = None,
    search: str = None,
    uuid: str = None,
    me: Optional[bool] = None,
    cluster_id: Optional[DatabaseId] = None,
    state: Optional[WorkerStateEnum] = None,
    label: Annotated[
        Optional[
            List[Annotated[str, StringConstraints(pattern=r"^$|^[^=]+=[\s\S]*$")]]
        ],
        Query(
            description="Filter by exact, case-sensitive key=value label pairs. "
            "Repeat the label parameter to match any value for the same key (OR) "
            "and require every different key (AND), for example "
            "label=region=beijing&label=region=shanghai&label=env=production. "
            "Each key must be non-empty; "
            "values may be empty or contain '='. Keys and values are not trimmed. "
            "Empty entries are ignored; omit all entries to disable filtering. "
            "Any invalid non-empty entry returns HTTP 422.",
        ),
    ] = None,
):
    fields, fuzzy_fields = _build_worker_list_filters(
        name, uuid, cluster_id, search, state
    )
    label_filter_groups: Dict[str, List[LabelFilter]] = {}
    for value in label or []:
        if value:
            label_filter = LabelFilter.parse(value)
            label_filter_groups.setdefault(label_filter.key, []).append(label_filter)

    # Worker carries denormalized owner_principal_id (synced from cluster), so
    # tenant filtering scopes the list to the caller's own Org — a shared
    # cluster does not expose the owner's workers to the grantee.
    extra_conditions = tenant_list_conditions(ctx, Worker)

    if params.watch:
        watch_filter = None
        event_transform = _inject_allocated_into_event
        if label_filter_groups or state:
            watch_filter, event_transform = _worker_label_watch(
                label_filter_groups, fields, fuzzy_fields
            )
            # The membership filter also receives rows leaving the selection,
            # so it can turn their updates into removal events.
            fields, fuzzy_fields = {}, {}
        return StreamingResponse(
            tenant_streaming(
                Worker,
                ctx,
                fields=fields,
                fuzzy_fields=fuzzy_fields,
                filter_func=watch_filter,
                event_transform=event_transform,
                extra_topics=(WORKER_STATUS_TOPIC,),
                use_cache=not is_distributed_cache_enabled(),
            ),
            media_type="text/event-stream",
        )
    if me and user.worker is not None:
        # me query overrides all other filters
        fields = {"id": user.worker.id}
        fuzzy_fields = {}
        label_filter_groups = {}

    async with async_session() as session:
        if label_filter_groups:
            extra_conditions.extend(
                or_(
                    *(
                        label_filter.condition(
                            Worker.labels, session.get_bind().dialect.name
                        )
                        for label_filter in group
                    )
                )
                for group in label_filter_groups.values()
            )
        worker_list = await Worker.paginated_by_query(
            session=session,
            fields=fields,
            fuzzy_fields=fuzzy_fields,
            extra_conditions=extra_conditions,
            page=params.page,
            per_page=params.perPage,
            order_by=_normalize_worker_order_by(params.order_by),
        )
        me_id = user.worker.id if user.worker else None
        allocations = await get_workers_allocated(
            worker.id for worker in worker_list.items
        )
        public_list = [
            to_worker_public(worker, me_id == worker.id, allocations[worker.id])
            for worker in worker_list.items
        ]
        return WorkersPublic(items=public_list, pagination=worker_list.pagination)


@router.get("/label-options", response_model=List[WorkerLabelOption])
async def get_worker_label_options(
    ctx: TenantContextDep,
    session: SessionDep,
    cluster_id: Optional[DatabaseId] = None,
) -> List[WorkerLabelOption]:
    """Return existing label keys and values for the worker filter dropdown.

    Selecting only labels avoids loading complete worker status and computing
    resource allocations just to build filter options. Candidates follow worker
    list visibility and an optional cluster scope, independently of active name
    or label filters. Keys and values are deduplicated and sorted; empty values
    are preserved. Keys incompatible with key=value filtering are omitted.
    """
    statement = select(Worker.labels).where(
        Worker.deleted_at.is_(None), *tenant_list_conditions(ctx, Worker)
    )
    if cluster_id is not None:
        statement = statement.where(Worker.cluster_id == cluster_id)
    label_maps = (await session.exec(statement)).all()
    values_by_key: Dict[str, Set[str]] = {}
    for labels in label_maps:
        if not isinstance(labels, dict):
            continue
        for key, value in labels.items():
            if key and "=" not in key and isinstance(value, str):
                values_by_key.setdefault(key, set()).add(value)
    return [
        WorkerLabelOption(key=key, values=sorted(values))
        for key, values in sorted(values_by_key.items())
    ]


@router.post("/labels", status_code=204)
async def update_worker_labels(
    ctx: TenantContextDep,
    session: SessionDep,
    body: WorkerLabelsUpdate,
) -> Response:
    """Add or overwrite label keys on all targets in one transaction."""
    worker_ids = sorted(set(body.worker_ids))
    service = WorkerService(session)
    workers = await service.get_workers_for_update(
        worker_ids, extra_conditions=tenant_list_conditions(ctx, Worker)
    )
    by_id = {worker.id: worker for worker in workers}
    for worker_id in worker_ids:
        worker = by_id.get(worker_id)
        assert_resource_visible(ctx, worker, not_found_message="worker not found")
        assert_org_owned_writable(ctx, worker, resource_label="worker")

    changed = []
    for worker in workers:
        labels = {**(worker.labels or {}), **body.labels}
        if labels != (worker.labels or {}):
            worker.labels = labels
            changed.append(worker)
    if changed:
        try:
            await service.batch_update(changed)
        except Exception as e:
            raise InternalServerErrorException(
                message="Failed to update worker labels"
            ) from e
    return Response(status_code=204)


def _allocated_key(allocated: Allocated) -> tuple:
    """Identify the allocations that show in a projected ``WorkerPublic``."""
    return (
        allocated.ram,
        frozenset(allocated.vram.items()),
        frozenset(
            (gpu_type, frozenset(vram.items()))
            for gpu_type, vram in allocated.vram_by_type.items()
        ),
    )


def _cached_worker_public(
    worker: Worker,
    me: bool,
    allocated: Allocated,
    cluster_kv_transfer_ifname: Optional[str] = None,
) -> WorkerPublic:
    """Reuse projected ``WorkerPublic`` on a detached cached ``Worker`` when
    the caller scope, allocated view, and cluster KV-transfer default match."""
    cache_key = (me, _allocated_key(allocated), cluster_kv_transfer_ifname)
    pub_cache = getattr(worker, "_public_view_cache", None)
    if pub_cache is not None and cache_key in pub_cache:
        return pub_cache[cache_key]
    public = to_worker_public(worker, me, allocated)
    if cluster_kv_transfer_ifname is not None:
        public.cluster_kv_transfer_ifname = cluster_kv_transfer_ifname
    if pub_cache is None:
        pub_cache = {}
        worker._public_view_cache = pub_cache
    elif len(pub_cache) >= 8:
        pub_cache.clear()
    pub_cache[cache_key] = public
    return public


def _cached_worker_public_json(
    worker: Worker,
    me: bool,
    allocated: Allocated,
    cluster_kv_transfer_ifname: Optional[str] = None,
) -> bytes:
    """Reuse pre-serialized ``WorkerPublic`` JSON bytes on a detached cached
    ``Worker`` so frequent worker identity polls avoid repeated Pydantic
    projection and FastAPI ``jsonable_encoder`` work."""
    cache_key = (me, _allocated_key(allocated), cluster_kv_transfer_ifname)
    json_cache = getattr(worker, "_public_json_cache", None)
    if json_cache is not None and cache_key in json_cache:
        return json_cache[cache_key]
    public = _cached_worker_public(worker, me, allocated, cluster_kv_transfer_ifname)
    payload = public.model_dump_json(by_alias=True).encode("utf-8")
    if json_cache is None:
        json_cache = {}
        worker._public_json_cache = json_cache
    elif len(json_cache) >= 8:
        json_cache.clear()
    json_cache[cache_key] = payload
    return payload


@router.get("/{id}", response_model=WorkerPublic)
async def get_worker(
    user: CurrentUserDep,
    ctx: TenantContextDep,
    id: int,
):
    # Served from WorkerService.get_by_id's 15s-TTL cache (evicted locally on
    # ORM commit; status flushes write through with 15s TTL in HA / 35s on
    # single-node).
    worker = await WorkerService().get_by_id(id)
    assert_resource_visible(ctx, worker, not_found_message="worker not found")
    me = user.worker is not None and user.worker.id == worker.id
    cluster_kv_transfer_ifname = None
    if me and worker.deleted_at is None and worker.cluster_id is not None:
        cluster = await ClusterService().get_by_id(worker.cluster_id)
        if cluster is not None and cluster.deleted_at is None and cluster.worker_config:
            cluster_kv_transfer_ifname = cluster.worker_config.kv_transfer_ifname
    payload = _cached_worker_public_json(
        worker, me, await _lookup_allocated(worker.id), cluster_kv_transfer_ifname
    )
    return Response(content=payload, media_type="application/json")


@router.get("/{id}/dashboard")
async def get_worker_dashboard(
    session: SessionDep,
    ctx: TenantContextDep,
    id: int,
    request: Request,
):
    worker = await Worker.one_by_id(session, id)
    assert_resource_visible(ctx, worker, not_found_message="worker not found")

    cfg = get_global_config()
    if not cfg.get_grafana_url() or not cfg.grafana_worker_dashboard_uid:
        raise InternalServerErrorException(
            message="Grafana dashboard settings are not configured"
        )

    cluster = None
    if worker.cluster_id is not None:
        cluster = await Cluster.one_by_id(session, worker.cluster_id)

    query_params = {}
    if cluster is not None:
        query_params["var-cluster_name"] = cluster.name
    query_params["var-worker_name"] = worker.name

    grafana_base = resolve_grafana_base_url(cfg, request)
    slug = "gpustack-worker"
    dashboard_url = f"{grafana_base}/d/{cfg.grafana_worker_dashboard_uid}/{slug}"
    if query_params:
        dashboard_url = f"{dashboard_url}?{urlencode(query_params)}"

    return RedirectResponse(url=dashboard_url, status_code=302)


def _maintenance_with_server_liveness(
    maintenance: Optional[Maintenance],
    existing: Optional[Worker],
    proxy_mode: Optional[ModelInstanceProxyModeEnum],
) -> Optional[Maintenance]:
    if maintenance is None:
        return None
    heartbeat_lost = (
        True
        if existing is not None
        and existing.maintenance is not None
        and existing.maintenance.enabled
        and existing.maintenance.worker_proxy_heartbeat_lost is True
        and maintenance.enabled
        and proxy_mode == ModelInstanceProxyModeEnum.WORKER
        and is_heartbeat_offline(existing, envs.WORKER_HEARTBEAT_GRACE_PERIOD)[0]
        else None
    )
    if maintenance.worker_proxy_heartbeat_lost == heartbeat_lost:
        return maintenance
    return maintenance.model_copy(
        update={"worker_proxy_heartbeat_lost": heartbeat_lost}
    )


def update_worker_data(
    worker_in: WorkerCreate,
    existing: Optional[Worker] = None,
    **kwargs,
) -> Worker:
    to_create_worker = None
    cluster: Optional[Cluster] = kwargs.get("cluster")
    if existing is not None:
        # Preserve maintenance field from existing worker if not explicitly set in worker_in
        incoming_data = worker_in.model_dump()
        if (
            incoming_data.get("maintenance") is None
            and existing.maintenance is not None
        ):
            incoming_data["maintenance"] = existing.maintenance

        # A worker reports external_id by reading $data_dir/external_id, which
        # its cloud-init writes from the instance metadata service. Shuihua has
        # no such service, so its workers always report None and this full-dump
        # merge would erase the id provisioning recorded — after which deleting
        # the worker takes the hard-delete path, never tells the provider, and
        # leaks the instance.
        #
        # Scoped to this one provider deliberately: everywhere else the
        # reported value stays authoritative, which is what stops a worker
        # booted from a cloned OS image from inheriting another worker's
        # identity.
        if (
            cluster is not None
            and cluster.provider == ClusterProvider.Shuihua
            and incoming_data.get("external_id") is None
        ):
            incoming_data["external_id"] = existing.external_id

        to_create_worker = Worker.model_validate(
            {
                **existing.model_dump(),
                **incoming_data,
                "labels": {
                    **existing.labels,
                    **worker_in.labels,
                },
                "gpu_device_configs": existing.gpu_device_configs,
                "cluster_id": existing.cluster_id,
                # worker_uuid is server-assigned identity and the route
                # ownership key in the proxy plane. A re-registration may
                # look a record up by it, but the reported value must never
                # be written back: overwriting it would let one worker
                # adopt another worker's registrations.
                "worker_uuid": existing.worker_uuid,
                # Re-sync from cluster in case org ownership changed.
                "owner_principal_id": (
                    cluster.owner_principal_id
                    if cluster is not None
                    else existing.owner_principal_id
                ),
                "state": WorkerStateEnum.READY,
            }
        )
    else:
        # new worker should ignore the reported worker_uuid
        to_create_worker = Worker.model_validate(
            {
                **worker_in.model_dump(exclude={"name", "worker_uuid"}),
                "name": worker_in.name or worker_in.hostname,
                "worker_uuid": "",
                "state": WorkerStateEnum.READY,
                "owner_principal_id": (
                    cluster.owner_principal_id if cluster is not None else None
                ),
                **kwargs,
            }
        )
        if cluster is not None:
            to_create_worker.cluster = cluster
    to_create_worker.maintenance = _maintenance_with_server_liveness(
        to_create_worker.maintenance,
        existing,
        to_create_worker.proxy_mode,
    )
    to_create_worker.compute_state()
    return to_create_worker


def _matches_exact_fields(worker: Worker, fields: Optional[Dict[str, Any]]) -> bool:
    if not fields:
        return True
    return all(getattr(worker, k, None) == v for k, v in fields.items())


def _matches_fuzzy_fields(worker: Worker, fuzzy_fields: Dict[str, str]) -> bool:
    if not fuzzy_fields:
        return True
    for k, v in fuzzy_fields.items():
        attr = getattr(worker, k, None)
        if not isinstance(attr, str) or v.lower() not in attr.lower():
            return False
    return True


def filter_workers_by_fields(
    workers: List[Worker],
    fields: Optional[Dict[str, Any]],
    fuzzy_fields: Optional[Dict[str, str]] = None,
) -> List[Worker]:
    if fuzzy_fields is None:
        fuzzy_fields = {}
    if not fields and not fuzzy_fields:
        return workers

    to_return = []
    for worker in workers:
        match = _matches_exact_fields(worker, fields) and _matches_fuzzy_fields(
            worker, fuzzy_fields
        )

        if match:
            to_return.append(worker)
    return to_return


def _registration_identity(
    cluster_id: int, idempotency_key: Optional[str]
) -> Tuple[Optional[str], Optional[str]]:
    """Derive the worker_uuid and API access key of a keyed registration.

    Every attempt with the same key maps to the same worker on any server
    replica. Lookups use worker_uuid; the unique index on api_keys.access_key
    lets only one of several overlapping attempts commit. The values stay
    server-assigned: the client picks the key but cannot steer the hash to
    another worker's uuid, and the cluster scope keeps a key from resolving to a
    worker in another cluster.
    """
    if idempotency_key is None:
        return None, None
    scoped_key = f"{cluster_id}:{idempotency_key}"
    worker_uuid = uuid.uuid5(_REGISTRATION_UUID_NAMESPACE, scoped_key)
    access_key = uuid.uuid5(_REGISTRATION_ACCESS_KEY_NAMESPACE, scoped_key)
    return str(worker_uuid), access_key.hex[: GENERATED_ACCESS_KEY_BYTES * 2]


def get_existing_worker(
    cluster_id: int,
    worker_in: WorkerCreate,
    workers: List[Worker],
    registration_uuid: Optional[str] = None,
) -> Optional[Worker]:
    static_fields = {
        "deleted_at": None,
        "cluster_id": cluster_id,
    }

    # A retried registration matches even when the worker has no name yet.
    if registration_uuid is not None:
        fields = {**static_fields, "worker_uuid": registration_uuid}
        existing_worker = next(iter(filter_workers_by_fields(workers, fields)), None)
        if existing_worker is not None:
            return existing_worker

    if worker_in.name == "":
        return None

    # find existing worker by external_id or worker_uuid
    for field in ["external_id", "worker_uuid"]:
        value = getattr(worker_in, field, None)
        if value is None:
            continue
        fields = {**static_fields, field: value}
        existing_worker = next(iter(filter_workers_by_fields(workers, fields)), None)
        if existing_worker is not None:
            return existing_worker

    # find existing worker by name
    if worker_in.labels and worker_in.labels.get("gpustack.existence-check"):
        fields = {"name": worker_in.name}
        existing_worker = next(iter(filter_workers_by_fields(workers, fields)), None)
        if existing_worker is not None:
            if existing_worker.cluster_id != cluster_id:
                raise AlreadyExistsException(
                    message=(
                        f"Worker with name '{worker_in.name}' already exists "
                        "in another cluster."
                    )
                )
            return existing_worker

    return None


def check_existing_worker_ownership(user: Principal, existing_worker: Optional[Worker]):
    """A re-registration may only update the caller's own worker record.

    ``get_existing_worker`` matches caller-supplied keys (external_id,
    worker_uuid, name + the self-reported existence-check label); none of
    them proves the matched record belongs to the caller, so a worker
    credential could otherwise adopt -- and overwrite -- any record it can
    name. Platform admins, server tokens and cluster credentials keep
    cross-worker authority (their scope was resolved beforehand).
    """
    if existing_worker is None:
        return
    if user.is_admin or is_server_token_principal(user):
        return
    if user.worker is None:
        # Cluster-scoped credential, allowed for this cluster's workers by
        # _resolve_create_worker_cluster_id.
        return
    if existing_worker.id != user.worker.id:
        raise ForbiddenException(
            message="Cannot re-register a worker record other than your own"
        )


def check_worker_name_conflict(
    name: str, workers: List[Worker], existing_id: Optional[int] = None
):
    if name == "":
        if existing_id is not None:
            raise InvalidException(message="worker name cannot be empty")
        return
    workers = [worker for worker in workers if worker.id != existing_id]
    name_conflict_fields = {"name": name}
    name_conflict_worker = next(
        iter(filter_workers_by_fields(workers, name_conflict_fields)), None
    )
    if name_conflict_worker is not None:
        raise AlreadyExistsException(
            message=f"Worker with name '{name}' already exists."
        )


def find_available_worker_name(
    original_name: str, current_name: str, related_names: Set[str]
) -> str:
    if original_name not in related_names:
        return original_name

    index = 1
    if current_name.startswith(f"{original_name}-"):
        suffix = current_name[len(original_name) + 1 :]
        if suffix.isdigit():
            index = int(suffix) + 1

    new_name = f"{original_name}-{index}"
    while new_name in related_names:
        index += 1
        new_name = f"{original_name}-{index}"
    return new_name


async def retry_create_worker(
    session: AsyncSession, to_create: Worker, workers: List[Worker]
) -> Worker:
    related_workers = filter_workers_by_fields(
        workers,
        fields={
            "deleted_at": None,
        },
        fuzzy_fields={"name": to_create.name},
    )
    related_names = set(worker.name for worker in related_workers)
    original_name = to_create.name
    current_name = to_create.name
    for i in range(5):
        try:
            current_name = find_available_worker_name(
                original_name, current_name, related_names
            )
            to_create.name = current_name
            to_create.labels["worker-name"] = current_name
            new_worker = await Worker.create(session, to_create, auto_commit=False)
            return new_worker
        except IntegrityError:
            logger.warning(
                f"Worker name collision detected for worker name {to_create.name}, retrying... (attempt {i + 1}/5)"
            )
            related_names.add(current_name)
            await asyncio.sleep(0.1)  # small delay before retrying to reduce contention
    raise InternalServerErrorException(
        message="Failed to create worker with unique name after multiple attempts"
    )


def retry_create_unique_worker_uuid(workers: List[Worker]) -> str:
    current_uuids = set(
        worker.worker_uuid for worker in workers if worker.worker_uuid != ""
    )
    for i in range(5):
        new_uuid = str(uuid.uuid4())
        if new_uuid not in current_uuids:
            return new_uuid
        logger.warning(
            f"UUID collision detected for worker_uuid {new_uuid}, retrying... (attempt {i + 1}/5)"
        )
    # might not be necessary to retry so many times, but just in case, we want to make sure
    # the system can recover from such a rare event without manual intervention
    raise InternalServerErrorException(
        message="Failed to generate unique worker UUID after multiple attempts"
    )


def _resolve_create_worker_cluster_id(user: Principal, worker_in: WorkerCreate) -> int:
    if not (user.is_admin or is_server_token_principal(user)):
        if user.kind != PrincipalType.SYSTEM:
            raise ForbiddenException(message="Only platform admin can register workers")
        # Registration credentials are limited to the cluster that owns them.
        # An unlinked SYSTEM account does not carry platform-wide authority.
        scoped_cluster_id = None
        if user.worker is not None:
            scoped_cluster_id = user.worker.cluster_id
        elif user.cluster is not None:
            scoped_cluster_id = user.cluster.id
        if scoped_cluster_id is None:
            raise ForbiddenException(
                message="Missing cluster scope for worker registration"
            )
        if worker_in.cluster_id not in (None, scoped_cluster_id):
            raise ForbiddenException(
                message="Cannot register workers in another cluster"
            )
        return scoped_cluster_id

    fallback = user.cluster.id if user.cluster is not None else None
    cluster_id = worker_in.cluster_id if worker_in.cluster_id is not None else fallback
    if cluster_id is None:
        raise ForbiddenException(message="Missing cluster_id for worker registration")
    return cluster_id


def _build_worker_config_dict(cluster: Cluster) -> Dict[str, Any]:
    # Only startup settings belong in the configuration applied at registration.
    startup_fields = (
        PredefinedConfig.model_fields.keys()
        - SensitivePredefinedConfig.model_fields.keys()
    )
    worker_config = (
        {}
        if cluster.worker_config is None
        else cluster.worker_config.model_dump(include=startup_fields)
    )
    # ``system_default_container_registry`` now lives in its own column on
    # the cluster; inject the cluster value (then the server-wide default)
    # into the worker config dict so workers keep receiving the setting via
    # the existing PredefinedConfig channel.
    cfg = get_global_config()
    cluster_registry = (cluster.system_default_container_registry or "").strip()
    registry = cluster_registry or (effective_registry(cfg) or "").strip()
    if registry:
        worker_config["system_default_container_registry"] = registry
    # Standalone workers do not inherit the server process's Config. Resolve
    # the namespace fallback here so their inference images stay consistent
    # with the worker image named during registration.
    cluster_namespace = (
        cluster.worker_config.container_namespace if cluster.worker_config else None
    )
    effective_namespace = (
        cluster_namespace if cluster_namespace is not None else cfg.container_namespace
    )
    if effective_namespace is not None:
        worker_config["container_namespace"] = effective_namespace
    return worker_config


async def _resolve_existing_worker_principal(
    session, existing_worker: Optional[Worker]
) -> Optional[Principal]:
    if existing_worker is None or existing_worker.system_principal_id is None:
        return None
    return await Principal.one_by_id(
        session=session,
        id=existing_worker.system_principal_id,
        options=[selectinload(Principal.api_keys)],
    )


def _existing_api_key(existing_principal: Optional[Principal]) -> Optional[ApiKey]:
    if existing_principal is None or not existing_principal.api_keys:
        return None
    return existing_principal.api_keys[0]


async def _persist_worker_registration(
    session,
    *,
    existing_worker: Optional[Worker],
    new_worker: Worker,
    new_token: str,
    to_create_principal: Optional[Principal],
    existing_principal: Optional[Principal],
    to_create_apikey: Optional[ApiKey],
    all_workers: List[Worker],
    cluster: Cluster,
) -> Worker:
    if existing_worker is not None:
        if to_create_apikey is not None:
            new_worker.token = new_token
        new_worker.model_fields_set.discard("kv_transfer_ifname")
        # Registration reconciles only the owner derived from the worker's
        # authorized cluster; request fields cannot select the new owner.
        if existing_worker.cluster_id != cluster.id:
            raise InvalidException(
                message="worker must belong to the registration cluster"
            )
        with allow_immutable_field_update(
            existing_worker, "owner_principal_id", cluster.owner_principal_id
        ):
            await WorkerService(session).update(
                existing_worker, new_worker, auto_commit=False
            )
        worker = existing_worker
    else:
        worker = await retry_create_worker(session, new_worker, all_workers)
    created_principal = None
    if to_create_principal is not None:
        created_principal = await Principal.create(
            session, to_create_principal, auto_commit=False
        )
        # Inverse FK direction: the worker row records which SYSTEM
        # principal it claims, not the other way around.
        worker.system_principal_id = created_principal.id
        await worker.save(session=session, auto_commit=False)
    if to_create_apikey is not None:
        to_create_apikey.user = existing_principal or created_principal
        to_create_apikey.user_id = (existing_principal or created_principal).id
        await ApiKey.create(session=session, source=to_create_apikey, auto_commit=False)
    if cluster.state != ClusterStateEnum.READY:
        cluster.state = ClusterStateEnum.READY
        await populate_cluster_summary_counts(session, cluster)
        await cluster.update(session=session, auto_commit=False)
    await session.commit()
    return worker


async def _registration_instances(session, worker):
    """Lock related cohorts by instance ID after the caller locks the Worker."""
    if worker is None:
        return []
    discovery = await ModelInstance.all_by_field(
        session, 'cluster_id', worker.cluster_id, refresh=True
    )
    model_ids = sorted(
        {
            instance.model_id
            for instance in discovery
            if get_model_instance_worker_match(instance, worker_id=worker.id).matched
        }
    )
    if not model_ids:
        return []
    statement = (
        select(ModelInstance)
        .where(ModelInstance.model_id.in_(model_ids))
        .order_by(ModelInstance.id)
        .execution_options(populate_existing=True, autoflush=False)
        .with_for_update()
    )
    with session.no_autoflush:
        result = await session.exec(statement)
        return result.all()


async def _load_registration_candidate_workers(
    session: AsyncSession,
    cluster_id: int,
    worker_in: WorkerCreate,
    registration_uuid: Optional[str] = None,
) -> List[Worker]:
    """Fetch only workers that can match identity, name conflict, or suffix
    allocation for this registration, avoiding a full-table scan with GPU
    status payloads.

    Keep matching predicates in sync with ``get_existing_worker``,
    ``check_worker_name_conflict``, and ``retry_create_worker`` (name checks
    intentionally span all clusters).
    """
    candidate_conditions = []
    target_name = worker_in.name or worker_in.hostname
    if target_name:
        candidate_conditions.append(Worker.name == target_name)
        candidate_conditions.append(
            col(Worker.name).startswith(f"{target_name}-", autoescape=True)
        )
    if worker_in.external_id is not None:
        candidate_conditions.append(
            and_(
                Worker.cluster_id == cluster_id,
                Worker.external_id == worker_in.external_id,
            )
        )
    if worker_in.worker_uuid is not None:
        candidate_conditions.append(
            and_(
                Worker.cluster_id == cluster_id,
                Worker.worker_uuid == worker_in.worker_uuid,
            )
        )
    if registration_uuid is not None:
        candidate_conditions.append(
            and_(
                Worker.cluster_id == cluster_id,
                Worker.worker_uuid == registration_uuid,
            )
        )
    extra_conditions = [or_(*candidate_conditions)] if candidate_conditions else None
    return await Worker.all_by_fields(
        session,
        {"deleted_at": None},
        extra_conditions=extra_conditions,
        options=[defer(Worker.status)],
    )


def _validate_worker_network_fields(
    worker_in: WorkerStatusStored,
    *,
    partial: bool = False,
) -> None:
    """Validate worker-reported network addresses and ports at API ingress."""
    fields_set = worker_in.model_fields_set
    try:
        if not partial or "ip" in fields_set:
            validate_host_address(
                worker_in.ip,
                field_name="ip",
                block_metadata=True,
                block_private=False,
                block_loopback=True,
                block_unspecified=True,
                block_multicast=True,
            )
        if not partial or "advertise_address" in fields_set:
            if worker_in.advertise_address == "":
                worker_in.advertise_address = None
            elif worker_in.advertise_address is not None:
                validate_host_address(
                    worker_in.advertise_address,
                    field_name="advertise_address",
                    block_metadata=True,
                    block_private=False,
                    block_loopback=True,
                    block_unspecified=True,
                    block_multicast=True,
                )
        if not partial or "port" in fields_set:
            validate_port(worker_in.port, field_name="port")
        if (
            not partial or "metrics_port" in fields_set
        ) and worker_in.metrics_port is not None:
            validate_port(
                worker_in.metrics_port,
                field_name="metrics_port",
                allow_disabled_sentinel=True,
            )
    except URLSecurityError as e:
        raise InvalidException(message=str(e)) from None


def _validate_worker_status(worker_in: WorkerStatusStored) -> None:
    """Reject a null status at API ingress.

    The scheduler reads the status of every candidate worker. The schema has to
    keep allowing null, because it is also used to read stored workers.
    """
    if worker_in.status is None:
        raise InvalidException(message="status must not be null")


@router.post("", response_model=WorkerRegistrationPublic)
async def create_worker(
    user: CurrentUserDep,
    worker_in: WorkerCreate,
    idempotency_key: Annotated[
        Optional[str],
        Header(alias=REGISTRATION_IDEMPOTENCY_HEADER, min_length=1, max_length=128),
    ] = None,
):
    cluster_id = _resolve_create_worker_cluster_id(user, worker_in)
    registration_uuid, registration_access_key = _registration_identity(
        cluster_id, idempotency_key
    )
    _validate_worker_network_fields(worker_in)
    _validate_worker_status(worker_in)
    async with create_worker_semaphore:
        # End discovery before locking the Worker so MySQL repeatable reads
        # include assignments committed before that lock was acquired.
        async with async_session() as session:
            all_workers = await _load_registration_candidate_workers(
                session, cluster_id, worker_in, registration_uuid
            )
        async with async_session() as session:
            existing_worker = get_existing_worker(
                cluster_id, worker_in, all_workers, registration_uuid
            )
            check_existing_worker_ownership(user, existing_worker)
            if existing_worker is not None and worker_in.name == "":
                # Keep the name generated by the attempt that created the worker.
                worker_in.name = existing_worker.name
            check_worker_name_conflict(
                worker_in.name,
                all_workers,
                existing_id=existing_worker.id if existing_worker else None,
            )
            if existing_worker is None and worker_in.external_id is not None:
                # avoid creating a worker with a non-existent external_id
                raise NotFoundException(
                    message=f"worker with external_id {worker_in.external_id} not found"
                )
            if existing_worker is not None:
                existing_worker = await Worker.one_by_id(
                    session, existing_worker.id, for_update=True, refresh=True
                )
                if existing_worker is None or existing_worker.deleted_at is not None:
                    raise NotFoundException(message="Worker not found")
                check_existing_worker_ownership(user, existing_worker)
                if existing_worker.cluster_id != cluster_id:
                    raise ForbiddenException(
                        message="Worker no longer belongs to this cluster"
                    )

            cluster = await Cluster.one_by_id(session, cluster_id)
            if cluster is None or cluster.deleted_at is not None:
                raise NotFoundException(message="Cluster not found")

            instances = await _registration_instances(session, existing_worker)
            existing_principal = await _resolve_existing_worker_principal(
                session, existing_worker
            )
            if existing_worker is not None and existing_principal is None:
                WorkerService.assert_model_cohort_stopped(existing_worker, instances)

            worker_config = _build_worker_config_dict(cluster)

            hashed_suffix = secrets.token_hex(6)
            access_key = (
                registration_access_key if existing_worker is None else None
            ) or generate_access_key()
            secret_key = generate_secret_key()
            new_token = f"{API_KEY_PREFIX}_{access_key}_{secret_key}"

            new_worker = update_worker_data(
                worker_in,
                existing=existing_worker,
                # following args are only used when creating a new worker
                provider=cluster.provider,
                cluster=cluster,
                cluster_id=cluster_id,
                token=new_token,
            )
            if new_worker.worker_uuid == "":
                new_worker.worker_uuid = (
                    registration_uuid or retry_create_unique_worker_uuid(all_workers)
                )

            to_create_principal = (
                Principal(
                    name=f'{system_name_prefix}-{hashed_suffix}',
                    kind=PrincipalType.SYSTEM,
                )
                if existing_principal is None
                else None
            )
            existing_api_key = _existing_api_key(existing_principal)
            hashed_secret_key = (
                await asyncio.to_thread(get_secret_hash, secret_key)
                if existing_api_key is None
                else None
            )
            to_create_apikey = (
                ApiKey(
                    name=f'{system_name_prefix}-{hashed_suffix}',
                    access_key=access_key,
                    hashed_secret_key=hashed_secret_key,
                    secret_key_digest=new_secret_key_digest(
                        secret_key=secret_key, is_custom=False, access_key=access_key
                    ),
                )
                if existing_api_key is None
                else None
            )

            try:
                worker = await _persist_worker_registration(
                    session,
                    existing_worker=existing_worker,
                    new_worker=new_worker,
                    new_token=new_token,
                    to_create_principal=to_create_principal,
                    existing_principal=existing_principal,
                    to_create_apikey=to_create_apikey,
                    all_workers=all_workers,
                    cluster=cluster,
                )
                # Discard any buffered status from before this registration so
                # a delayed flush cannot overwrite fresh startup fields (such as
                # proxy_ready=False).
                async with worker_status_flush_buffer_lock:
                    worker_status_flush_buffer.pop(worker.id, None)
                    if worker.proxy_ready is False:
                        pending_proxy_ready_workers.add(worker.id)
                    else:
                        pending_proxy_ready_workers.discard(worker.id)
                worker_dump = worker.model_dump()
                _strip_topology_from_status_dict(worker_dump.get("status"))
                worker_dump["token"] = worker.token
                worker_dump["worker_config"] = (
                    PredefinedConfigNoDefaults.model_validate(worker_config)
                )
                global_config = get_global_config()
                worker_dump["trace_proxy_enabled"] = bool(
                    global_config and global_config.get_trace_ingest_url()
                )
                return WorkerRegistrationPublic.model_validate(worker_dump)
            except Exception as e:
                await session.rollback()
                if (
                    isinstance(e, IntegrityError)
                    and registration_uuid is not None
                    and await Worker.one_by_fields(
                        session,
                        {"worker_uuid": registration_uuid, "deleted_at": None},
                    )
                ):
                    # An overlapping attempt with the same key committed first.
                    # The next retry resolves to the worker it created.
                    raise ConflictException(
                        message="Worker registration is already in progress, retry later"
                    )
                raise InternalServerErrorException(
                    message=f"Failed to create worker: {e}"
                )


@router.put("/{id}", response_model=WorkerPublic)
async def update_worker(
    ctx: TenantContextDep,
    session: SessionDep,
    id: int,
    worker_in: WorkerUpdate,
):
    worker = await Worker.one_by_id(session, id, for_update=True, refresh=True)
    if worker is not None and worker.deleted_at is not None:
        worker = None
    assert_resource_visible(ctx, worker, not_found_message="worker not found")
    assert_org_owned_writable(ctx, worker, resource_label="worker")

    patch = worker_in.model_dump(exclude_unset=True)
    if worker_in.maintenance is not None:
        worker.maintenance = _maintenance_with_server_liveness(
            worker_in.maintenance, worker, worker.proxy_mode
        )
        worker.compute_state()
        patch["maintenance"] = worker.maintenance
        patch["state"] = worker.state
    try:
        await WorkerService(session).update(worker, patch)
    except Exception as e:
        raise InternalServerErrorException(message=f"Failed to update worker: {e}")

    status = getattr(worker, "status", None)
    if getattr(status, "topology", None) is not None:
        data = worker.model_dump()
        _strip_topology_from_status_dict(data.get("status"))
        return data

    return worker


@router.delete("/{id}")
async def delete_worker(
    request: Request, ctx: TenantContextDep, session: SessionDep, id: int
):
    # ``Worker.system_principal`` is a ``cascade="delete"`` relationship
    # declared ``lazy="noload"``; ``_handle_cascade_delete`` reads it off the
    # instance, so it must be eager loaded or the worker's bootstrap SYSTEM
    # principal is left dangling (the FK is inverted — ``ON DELETE SET NULL``
    # only fires the other direction, so the DB can't clean it up).
    worker = await Worker.one_by_id(
        session, id, for_update=True, options=[selectinload(Worker.system_principal)]
    )
    if worker is not None and worker.deleted_at is not None:
        worker = None
    assert_resource_visible(ctx, worker, not_found_message="worker not found")
    assert_org_owned_writable(ctx, worker, resource_label="worker")
    worker_uuid = worker.worker_uuid
    try:
        soft = worker.external_id is not None
        await WorkerService(session).delete(worker, soft=soft)
    except ConflictException:
        raise
    except Exception as e:
        raise InternalServerErrorException(message=f"Failed to delete worker: {e}")

    async with worker_status_flush_buffer_lock:
        worker_status_flush_buffer.pop(id, None)
        pending_proxy_ready_workers.discard(id)

    # The deleted worker's tunnel keeps its CIDR claims reserved until its
    # socket reports a disconnect, which a half-open tunnel may never do.
    # Free them now, or a re-registered worker on the same address is rejected
    # as a foreign claim until the server restarts.
    handler = getattr(request.app.state, "message_server_handler", None)
    if handler is not None:
        if not worker_uuid:
            logger.warning(
                f"Skipping tunnel claim release for deleted worker {id}: "
                "worker has no worker_uuid"
            )
        else:
            # Tell every replica first: the tunnel may be held by another
            # one, which only learns of the delete through the bus.
            try:
                await publish_worker_tunnel_release(worker_uuid)
            except Exception as e:
                logger.error(
                    f"Failed to announce tunnel release for worker "
                    f"{worker_uuid}: {e}"
                )
            try:
                await handler.force_release(uuid.UUID(worker_uuid))
            except Exception as e:
                logger.error(
                    f"Failed to release tunnel claims for worker {worker_uuid}: {e}"
                )


async def _parse_worker_status(request: Request) -> WorkerStatusStored:
    """Validate worker status directly from JSON bytes via pydantic-core."""
    body = await request.body()
    try:
        return WorkerStatusStored.model_validate_json(body)
    except ValidationError as exc:
        raise RequestValidationError(exc.errors()) from None


async def create_worker_status(
    user: CurrentUserDep,
    input: WorkerStatusStored = Depends(_parse_worker_status),
    include_identity: bool = False,
):
    if user.worker is None:
        raise ForbiddenException(message="Failed to find related worker")
    _validate_worker_network_fields(input, partial=True)
    _validate_worker_status(input)

    heartbeat_time = datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0)
    # Buffer the typed attribute values for the set fields (mirroring
    # ActiveRecordMixin.update) rather than model_dump()'d dicts. flush_worker_status
    # assigns each buffered value onto the worker via setattr; assigning a plain dict
    # to a Pydantic-typed JSON column (e.g. status -> WorkerStatus) leaves the
    # in-memory worker holding an untyped dict, which triggers
    # PydanticSerializationUnexpectedValue warnings when it is later serialized for
    # watch events / the API response (issue #5751).
    # worker_uuid is identity assigned by the server at registration; the
    # worker client echoes it back on every status sync. Accept the field
    # for compatibility but never let a status report rewrite it.
    input_dict = {
        key: getattr(input, key)
        for key in input.model_fields_set
        if key != "worker_uuid"
    }
    input_dict["heartbeat_time"] = heartbeat_time

    cached_worker = get_cache_by_key_sync(WorkerService.get_by_id, user.worker.id)
    old_proxy_ready = (
        cached_worker.proxy_ready
        if isinstance(cached_worker, Worker)
        else getattr(user.worker, "proxy_ready", None)
    )
    proxy_ready_changed = False

    # Add worker status to buffer for batch update
    async with worker_status_flush_buffer_lock:
        worker_status_flush_buffer[user.worker.id] = input_dict
        was_pending = user.worker.id in pending_proxy_ready_workers
        if "proxy_ready" in input.model_fields_set:
            new_proxy_ready = input.proxy_ready
            if new_proxy_ready is False:
                pending_proxy_ready_workers.add(user.worker.id)
                proxy_ready_changed = (not was_pending) and (
                    old_proxy_ready is not False
                )
            else:
                pending_proxy_ready_workers.discard(user.worker.id)
                proxy_ready_changed = was_pending or (old_proxy_ready is False)
        elif was_pending:
            pending_proxy_ready_workers.discard(user.worker.id)
            proxy_ready_changed = True

    if proxy_ready_changed:
        request_worker_status_flush()

    if include_identity:
        worker = await WorkerService().get_by_id(user.worker.id)
        if worker is not None and worker.deleted_at is None:
            return JSONResponse(
                status_code=200,
                content={
                    "id": worker.id,
                    "name": worker.name,
                    "ip": worker.ip,
                    "cluster_id": worker.cluster_id,
                    "owner_principal_id": worker.owner_principal_id,
                    "system_principal_id": worker.system_principal_id,
                    "me": True,
                },
            )

    return Response(status_code=204)


async def heartbeat(user: CurrentUserDep):
    if user.worker is None:
        raise ForbiddenException(message="Failed to find related worker")

    # Add worker ID to buffer for batch update
    async with heartbeat_flush_buffer_lock:
        heartbeat_flush_buffer.add(user.worker.id)

    return Response(status_code=204)


@router.get("/{id}/privatekey")
async def get_worker_privatekey(
    ctx: TenantContextDep,
    session: SessionDep,
    id: int,
):
    worker = await Worker.one_by_id(session, id)
    if worker is not None and worker.deleted_at is not None:
        worker = None
    assert_resource_visible(ctx, worker, not_found_message="worker not found")
    # Private key is a write-class secret (anyone holding it can SSH into the
    # host) — gate with the writable check, same as the cluster registration
    # token endpoint in routes/clusters.py.
    assert_org_owned_writable(ctx, worker, resource_label="worker")
    if worker.ssh_key_id is None:
        raise NotFoundException(message="worker ssh key not found")
    ssh_key = await Credential.one_by_id(session, worker.ssh_key_id)
    if not ssh_key:
        raise NotFoundException(message="worker ssh key not found")
    private_key_bytes = base64.b64decode(ssh_key.encoded_private_key)
    private_key_pem = key_bytes_to_openssh_pem(
        private_key_bytes, ssh_key.ssh_key_options.algorithm
    )

    return Response(
        content=private_key_pem,
        media_type="application/octet-stream",
        headers={
            "Content-Disposition": f"attachment; filename=worker-{id}-private_key.pem"
        },
    )
