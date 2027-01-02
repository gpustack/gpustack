import hashlib
import json
import logging
import random
import string
import asyncio
import time
from collections import defaultdict
from dataclasses import replace
from datetime import datetime, timezone
from importlib.resources import files
from functools import partial
from itertools import product
from typing import (
    AsyncIterator,
    Mapping,
    Any,
    Dict,
    FrozenSet,
    Iterable,
    List,
    NamedTuple,
    Sequence,
    Tuple,
    Optional,
    Set,
    Awaitable,
    Callable,
)
from pydantic import BaseModel
from gpustack.api.exceptions import ConflictException
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession
from sqlalchemy import Text, cast, delete, func, inspect as sa_inspect, or_
from sqlalchemy.orm import defer, selectinload
from sqlalchemy.orm.attributes import flag_modified, set_committed_value

from gpustack.server.cache_service_resources import load_resource_view
from gpustack.server.cluster_load import (
    load_cluster_summary_counts as _load_cluster_summary_counts,
    load_worker_pool_counts as _load_worker_pool_counts,
    populate_cluster_summary_counts,
    session_dialect_name,
)
from gpustack.server.cluster_load import (  # noqa: F401
    raw_gpu_device_count as _raw_gpu_device_count,
)
from gpustack.schemas.models import DistributedServers
from gpustack.utils.vllm_topology import vllm_lb_mode, manual_dp_enabled
from gpustack.config.config import (
    Config,
    get_cluster_image_name,
    worker_trace_endpoint,
)
from gpustack.policies.scorers.offload_layer_scorer import OffloadLayerScorer
from gpustack.policies.scorers.pairing_affinity_scorer import PairingRetentionScorer
from gpustack.policies.scorers.placement_scorer import PlacementScorer, ScaleTypeEnum
from gpustack.policies.scorers.score_chain import (
    ModelInstanceScoreChain,
)
from gpustack.policies.base import ModelInstanceScore, ModelInstanceScorer
from gpustack.policies.worker_filters.label_matching_filter import label_matching
from gpustack.policies.scorers.status_scorer import StatusScorer
from gpustack.schemas.inference_backend import (
    InferenceBackend,
    get_built_in_backend,
)
from gpustack.schemas.links import ModelRoutePrincipalLink
from gpustack.schemas.model_files import (
    ModelFile,
    ModelFileStateEnum,
    tokenizer_only_source_index,
)
from gpustack.schemas.model_revisions import ModelRevision
from gpustack.schemas.model_routes import (
    ModelRoute,
    ModelRouteTarget,
    MyModel,
    TargetStateEnum,
    effective_route_name,
)
from gpustack.schemas.principals import (
    Principal,
    PrincipalType,
    platform_principal_id,
)
from gpustack.utils.name import bounded_instance_name
from gpustack.utils.network import is_heartbeat_offline
from gpustack.schemas.models import (
    servable_instances,
    BackendEnum,
    BackendSourceEnum,
    DECISION_IMAGE_INPUT_META_KEY,
    DegradationReasonEnum,
    LoraListEntry,
    ModelSource,
    Model,
    RequestPriorityModeEnum,
    ROLE_BACKEND_FIELDS,
    SWITCHED_FIELDS,
    ModelInstance,
    ModelInstanceCreate,
    ModelInstanceStateEnum,
    ModelInstanceSubordinateWorker,
    ModelInstanceWorkloadStateEnum,
    ModelSpecBase,
    ModelBase,
    ModelStateEnum,
    RoleNameEnum,
    RoleSpec,
    RoleStatus,
    SourceEnum,
    get_backend,
    get_backend_family,
    find_role,
    is_decision_model,
    member_worker_ids,
    role_effective_model,
    shared_cache_service_ids_by_role,
    switched_role_settings,
    switched_settings,
)
from gpustack.schemas.gpu_instance_types import GPUInstanceType
from gpustack.utils.model_instance_workers import (
    accepts_routed_requests,
    fills_place,
    is_resting,
    get_model_instance_workloads,
    inference_proxy_unavailable,
    maintenance_inference_path_unavailable,
    managed_worker_observed_ready,
    managed_workload_serving_apis,
    model_instance_endpoints,
    has_model_instance_stop_barrier,
    requires_model_instance_stop_barrier,
    model_instance_legacy_stop,
    model_instance_workloads_stopped,
    router_cpu_rejection,
    requires_group_recovery_for_model,
)
from gpustack.utils.inference_backend import (
    load_model_backend_families,
    load_model_backend_seeds,
)
from gpustack.utils.url_security import URLSecurityError, validate_host_address
from gpustack.server.workqueue import WorkEvent, WorkEventType, WorkQueue
from gpustack.schemas.links import (
    ModelInstanceModelFileLink,
    ModelInstanceDraftModelFileLink,
)
from gpustack.utils.lora_model_source import (
    lora_entry_to_model_source,
    lora_route_name_for,
    lora_source_matches_base_model,
    normalize_local_path,
    normalized_lora_list,
    model_base_descriptor,
)
from gpustack.schemas.config import (
    GatewayModeEnum,
    SensitivePredefinedConfig,
)
from gpustack.schemas.cache_service_resources import cache_service_resource_claim
from gpustack.schemas.cache_services import (
    cache_service_spec_digest,
    CacheConfigSnapshot,
    CacheService,
    CacheServiceInstance,
    CacheServiceInstanceCreate,
    CacheServiceStateEnum,
)
from gpustack.schemas.cache_providers import (
    render_optional_template,
    resolved_field_values,
)
from gpustack.server.cache_provider_catalog import (
    builtin_catalog_text,
    get_cache_provider,
)
from gpustack.validation.pd.pairing import undecidable_factors
from gpustack.utils.device_pools import POOL_WAITS
from gpustack.validation.scheduler import (
    EngineValidation,
    skip_legacy_pairing,
    validation_mode,
)
from gpustack.utils.pd_router_command import router_peer_url_host
from gpustack.utils.hub import is_mmproj_file
from gpustack.server.pd import membership as pd_membership
from gpustack.server.pd.membership import outcome_for as membership_outcome_for
from gpustack.server.cache_services import (
    report_cache_warnings,
    resolve_instance_cache_config_safe,
)
from gpustack.schemas.workers import (
    PD_SGLANG_TOKENIZER_ONLY,
    Worker,
    WorkerStateEnum,
    WorkerStatus,
)
from gpustack.schemas.clusters import (
    Cluster,
    WorkerPool,
    CloudCredential,
    Credential,
    CredentialType,
    ClusterStateEnum,
    SSHKeyOptions,
    ClusterProvider,
)

from gpustack.schemas.users import (
    User,
    is_default_cluster_principal,
)
from gpustack.schemas.runner_source import (
    InferenceRunnerSource,
    reconcile_runner_overrides,
)
from gpustack.schemas.router_source import (
    RouterImageSource,
    reconcile_router_overrides,
)
from gpustack.schemas.cache_providers import CacheProvider
from gpustack.schemas.cache_provider_source import (
    BUILTIN_CACHE_PROVIDER_SOURCE_NAME,
    CacheProviderSource,
    reconcile_cache_providers,
)
from gpustack.schemas.catalog_source import (
    BUILTIN_CATALOG_SOURCE_NAME,
    CatalogSource,
    normalize_catalog_yaml,
    reconcile_catalog,
)
from gpustack.schemas.inference_backend_source import (
    BUILTIN_BACKEND_SOURCE_NAME,
    InferenceBackendSource,
    normalize_backend_yaml,
    reconcile_backend,
)
from gpustack.server.catalog import read_builtin_catalog_text
from gpustack.server.catalog_recipes import (
    NO_RECIPES,
    catalog_source_contents,
    inline_recipe_fields,
    read_packaged_recipes,
    recipe_fields,
    reconcile_recipe_entries,
)
from gpustack.schemas.source import SourceTypeEnum
from gpustack.server.sources.core import gather_and_merge, sha256_of
from gpustack.server.bus import (
    MODEL_RECONCILE_TOPIC,
    Event,
    EventType,
    changed_scalar,
    event_bus,
    event_changed,
    event_field,
    resolve_event_id,
)
from gpustack.server.cache import delete_cache_by_key
from gpustack.utils.model_source import get_draft_model_source
from gpustack import envs
from gpustack.server.db import async_session
from gpustack.server.settings.container_registry import effective_registry
from gpustack.server.model_revisions import pd_revision_status
from gpustack.server.pd.runtime import (
    bound_member_may_launch,
    bound_members_stale,
    execution_revision_id,
    load_pd_execution_model,
    pd_execution_model_from_revision,
    pd_state_after_reconcile,
)
from gpustack.server.replicas import cold_start
from gpustack.server.replicas.engine_sleep import (
    note_refused_sleep,
)
from gpustack.server.pd.router_handover import (
    _hand_over_routers,
    _replacement_router_failed,
    _router_creator,
    _router_retries,
    hands_over_routers,
)
from gpustack.server.replicas.replica_drain import is_replica_drain
from gpustack.server.replicas.replica_drain_ops import (
    _STOP_CONFIRMATION_RECHECK_SECONDS,
    _advance_replica_drains,
    _drain_surplus_replicas,
    _reap_fixed_drains,
    _remove_role_surplus,
    _replica_drain_changed,
    _replica_drains,
    _role_supply,
    _stop_deployment,
)
from gpustack.server.replicas.scaling_intent import displaced_replicas
from gpustack.server.services import (
    CacheServiceInstanceService,
    ModelFileService,
    ModelInstanceService,
    ModelService,
    WorkerService,
    ModelRouteService,
    collect_route_cache_names,
    revoke_model_access_cache,
)
from gpustack.server.replicas.sleep_reconcile import (
    _record_launch_spec,
    _settled_instances,
    _wake_for,
    _with_sleepers_due,
)

# Plugins import these from here.
from gpustack.server.replicas.sleep_reconcile import (  # noqa: F401
    is_at_rest,
    take_back_withdrawn,
)
from gpustack.server.lora_model_routes import cleanup_orphan_lora_routes
from gpustack.utils.model_instance_workers import get_model_instance_worker_match
from gpustack.cloud_providers.common import (
    get_client_from_provider,
    construct_cloud_instance,
    generate_ssh_key_pair,
    validate_cluster_credential,
)
from gpustack.cloud_providers.abstract import (
    ProviderClientBase,
    CloudInstance,
    InstanceProvisioningFailed,
    InstanceState,
)
from kubernetes_asyncio import client as k8s_client
from gpustack.gateway.client.networking_higress_io_v1_api import (
    NetworkingHigressIoV1Api,
    McpBridgeRegistry,
)
from gpustack.gateway.client.extensions_higress_io_v1_api import (
    ExtensionsHigressIoV1Api,
)
from gpustack.gateway.client.networking_istio_io_v1alpha3_api import (
    NetworkingIstioIoV1Alpha3Api,
)
from gpustack.envs import GATEWAY_ROUTE_RESYNC_INTERVAL_SECONDS
from gpustack.gateway import utils as mcp_handler
from gpustack.routes.plugins import (
    RouteArtifactCollector,
    RouteReconcileContext,
    dispatch_route_reconcile,
)
from gpustack.routes.plugins.decision_service.providers import (
    DECISION_PROVIDER_TYPES,
    decision_model_referencing_route_ids,
    derive_decision_image_input,
    ensure_decision_model_entry,
    refresh_decision_image_input,
    render_decision_model_entry,
    sync_decision_provider_entry,
)
from gpustack.routes.plugins.decision_service.plugin import (
    decision_referencing_route_ids,
)
from gpustack.routes.plugins.capability_policy import CapabilityPolicy
from gpustack.server.route_context_length import (
    derive_route_context_length,
    sync_target_routes_context_length,
)
from gpustack.utils.model_meta import (
    CONTEXT_LENGTH_META_KEYS,
    apply_route_context_length,
)
from gpustack.gateway import get_async_k8s_config
from gpustack.schemas.model_provider import (
    ModelProvider,
)

logger = logging.getLogger(__name__)


def _gateway_registrable_instances(
    model: Model, instances: List[ModelInstance], *, include_draining: bool = False
) -> List[ModelInstance]:
    """The members whose addresses may become gateway upstreams.

    For a role-bearing group that is the router alone. Every member of a PD
    group serves an OpenAI-shaped API on its own port, so registering them all
    is not a duplicate registration — it is a set of upstreams that answer the
    same requests *wrongly*: a request balanced onto a prefill returns after
    one token, and one onto a decode runs without the prefix its KV was
    supposed to carry. Both return 200 with plausible text, which is the
    failure mode PD is least able to absorb.

    A group with no router role registers nothing here rather than falling
    back to its GPU members, for the same reason: there is no member that can
    correctly answer a whole request on its own.

    A draining replica is withdrawn while it still runs, which is what lets
    its in-flight requests finish without new ones arriving. The gateway applies
    its routes and its upstreams separately, so the upstream itself must outlive
    the last route that names it: ``include_draining`` keeps it until the
    replica is stopped.
    """
    return servable_instances(
        model,
        [
            instance
            for instance in instances
            if fills_place(instance)
            or (instance.role and get_model_instance_workloads(instance) is None)
            or (include_draining and accepts_routed_requests(instance))
        ],
    )


# The bus speaks CREATED/UPDATED/DELETED and the work queue speaks
# ADDED/MODIFIED/DELETED. Mapped rather than unified because the queue's
# DELETED carries queue semantics — it jumps the ready queue and is sticky
# under coalescing — which the bus's has no opinion about.
_WORK_EVENT_TYPE_BY_BUS = {
    EventType.CREATED: WorkEventType.ADDED,
    EventType.UPDATED: WorkEventType.MODIFIED,
    EventType.DELETED: WorkEventType.DELETED,
}


async def _model_gateway_registry_inputs(session: AsyncSession, model: Model):
    model_instances = await ModelInstance.all_by_fields(
        session,
        fields={"model_id": model.id, "deleted_at": None},
    )
    model_instances = _gateway_registrable_instances(
        model, model_instances, include_draining=True
    )
    worker_by_id = None
    worker_ids = {
        worker_id
        for instance in model_instances
        for worker_id in member_worker_ids(instance)
    }
    if worker_ids:
        workers = await Worker.all_by_fields(
            session,
            fields={"cluster_id": model.cluster_id, "deleted_at": None},
            extra_conditions=[
                Worker.id.in_(worker_ids),
            ],
            options=[defer(Worker.status)],
        )
        worker_by_id = {worker.id: worker for worker in workers}

    return model_instances, worker_by_id


class ModelController:
    """Reconciles a model's replicas, status, routes and gateway registration.

    Events go through a per-model work queue rather than straight into
    `_reconcile`, and for a role-bearing model that is a correctness
    requirement rather than a throughput one. The trigger chain is "instance
    DELETED -> Model UPDATED -> reconcile", so retiring a 4P4D generation is
    nine deletions and nine reconciles — and each of the middle ones sees a
    group short of members. Reconciling on every one of them recreates what
    the deletion is still in the middle of removing.

    **What the queue actually guarantees is convergence, not one pass.** The
    debounce window is off (`dedup_window` defaults to 0), so the first event
    of a burst starts a reconcile immediately and that one does read a
    half-finished picture. Every event arriving while it runs coalesces into
    a single follow-up, which `done()` re-queues — and that one reads the
    settled state. So a burst costs two passes, and the recreation the first
    may perform is undone by the second rather than prevented.

    The window is deliberately left off: this controller carries every model,
    not only the role-bearing ones, so a debounce would delay every
    deployment's status and route publication to spare PD one wasted pass —
    and it would be charged twice on the drain path, whose self-scheduled
    re-queue is itself a MODIFIED event. Convergence in two passes is the
    cheaper side of that trade.
    """

    def __init__(self, cfg: Config):
        self._config = cfg
        self._k8s_config = get_async_k8s_config(cfg=cfg)
        self._disable_gateway = cfg.gateway_mode == GatewayModeEnum.disabled
        self._higress_network_api: Optional[NetworkingHigressIoV1Api] = None
        self._higress_extension_api: Optional[ExtensionsHigressIoV1Api] = None
        # Keyed by model id, so different models still reconcile concurrently
        # while one model's events serialise.
        self._queue: WorkQueue = WorkQueue(coalesce=self._merge_events)
        self._inflight: Dict[Any, asyncio.Task] = {}
        # Held for the length of a pass, which is where the session is held
        # too. The queue serialises one model against itself and says nothing
        # about how many models run at once -- and the answer without this is
        # "all of them": the subscription replays one CREATED per row on
        # start-up through a loop that never yields, so a fleet's worth of
        # tasks and sessions is created in a single tick. The pool is shared
        # with the API, so the bound is here rather than in the queue, which
        # has no business knowing what a pass costs.
        self._passes = asyncio.Semaphore(envs.MODEL_RECONCILE_CONCURRENCY)
        self._dispatch_task: Optional[asyncio.Task] = None
        # The last decision-catalogue entry this process rendered per model
        # — the notification gate: re-notifying the routes on every
        # ready-replica tick (which re-renders a byte-identical entry) is
        # pure churn. A restart forgets it, so the first event per model
        # (the startup replay delivers one CREATED per surviving row)
        # re-notifies once.
        self._decision_entry_cache: Dict[int, Optional[Dict[str, Any]]] = {}
        # The last ai-proxy entry digest synced to the gateway per model.
        # Skipping unchanged specs avoids re-reading and validating the full
        # shared WasmPlugin CR on every model/replica state transition.
        self._ai_proxy_cache: Dict[int, str] = {}

    @staticmethod
    def _merge_events(existing: WorkEvent, incoming: WorkEvent) -> WorkEvent:
        """Collapse a burst into one reconcile without losing what changed.

        Plain latest-wins would be wrong here even though the row it carries is
        the freshest one: `notify_model_route_target` decides whether to publish
        by asking which fields moved, so dropping an intermediate event's
        `changed_fields` drops the notification that event was carrying. A
        `state` transition followed by an unrelated edit would leave the gateway
        holding a target it was never told to update.

        So the row is the newest and the changed-field set is the union — which
        is what "one reconcile of everything that happened since the last one"
        actually means. Per field the oldest before-value and the newest
        after-value are kept, so the pair still describes the whole span rather
        than its last step.

        A pending DELETED stays sticky (the default policy): a model row that is
        gone must not be reconciled as if it were merely updated.
        """
        if (
            existing.type == WorkEventType.DELETED
            and incoming.type != WorkEventType.DELETED
        ):
            return existing

        old_event: Event = existing.object
        new_event: Event = incoming.object
        if old_event is None or new_event is None:
            return incoming
        # The bus hands every subscriber the same ``Event`` instance (the
        # API watch streams included), so the merge is returned as a copy;
        # writing onto ``new_event`` would rewrite what another subscriber
        # is about to serialize.
        #
        # Bare is sticky, in either direction: consumers treat an
        # empty/None field set as "unknown changes, act anyway" (the
        # coordinator drops the wire field and the status change-gate
        # absorbs the diff), so a coalesced pass that had any bare member
        # must stay bare -- merging in the other side's field delta would
        # narrow it back to "only these fields" and drop the
        # notification the bare event was carrying. ``changes_unknown`` is
        # the same signal in its bus spelling: the bus sets it when a
        # coalesced update lost a known history, and a fielded event can
        # carry it while the diff it does have is complete for unrelated
        # fields, so the flag is sticky here too rather than being
        # outvoted by a later complete diff.
        unknown = old_event.changes_unknown or new_event.changes_unknown
        if unknown or not old_event.changed_fields or not new_event.changed_fields:
            if not new_event.changed_fields:
                # Already bare: nothing to narrow, keep the event as-is.
                return incoming
            return replace(incoming, object=replace(new_event, changed_fields=None))

        merged = dict(new_event.changed_fields)
        for field, (before, after) in old_event.changed_fields.items():
            if field in merged:
                merged[field] = (before, merged[field][1])
            else:
                merged[field] = (before, after)
        return replace(incoming, object=replace(new_event, changed_fields=merged))

    async def start(self):
        """
        Start the controller.
        """
        # The API client owns an HTTP session, so a restarted start reuses it.
        if not self._disable_gateway and self._higress_network_api is None:
            base_client = k8s_client.ApiClient(configuration=self._k8s_config)
            self._higress_network_api = NetworkingHigressIoV1Api(base_client)
            self._higress_extension_api = ExtensionsHigressIoV1Api(base_client)

        self._dispatch_task = asyncio.create_task(self._dispatch())
        try:
            async for event in Model.subscribe(
                source="model_controller",
                extra_topics=(MODEL_RECONCILE_TOPIC,),
            ):
                if event.type == EventType.HEARTBEAT:
                    continue
                model_id = resolve_event_id(event)
                if model_id is None:
                    continue
                self._queue.add(
                    WorkEvent(
                        keys=(model_id,),
                        type=_WORK_EVENT_TYPE_BY_BUS.get(
                            event.type, WorkEventType.MODIFIED
                        ),
                        object=event,
                    )
                )
        finally:
            tasks: List[asyncio.Task] = []
            if self._dispatch_task is not None:
                self._dispatch_task.cancel()
                tasks.append(self._dispatch_task)
            for task in list(self._inflight.values()):
                task.cancel()
                tasks.append(task)
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)

    async def _dispatch(self):
        while True:
            event = await self._queue.get()
            self._inflight[event.keys] = asyncio.create_task(self._process(event))

    async def _process(self, event: WorkEvent):
        keys = event.keys
        try:
            async with self._passes:
                await self._reconcile(event.object)
            self._queue.forget(keys)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Failed to reconcile model %s", keys)
            self._queue.add_rate_limited(event)
        finally:
            self._queue.done(keys)
            _ = self._inflight.pop(keys, None)

    async def _ensure_model_mcp_bridge(
        self,
        session: AsyncSession,
        event_type: EventType,
        model: Model,
    ):
        if self._disable_gateway:
            return
        model_instances, worker_by_id = await _model_gateway_registry_inputs(
            session, model
        )
        await mcp_handler.ensure_model_mcp_bridge(
            event_type=event_type,
            model_id=model.id,
            model_instances=model_instances,
            networking_higress_api=self._higress_network_api,
            namespace=self._config.gateway_namespace,
            cluster_id=model.cluster_id,
            workers=worker_by_id,
            extra_registries=(
                [cold_start.entry_registry(model.id, self._config)]
                if cold_start.prepares(model)
                else None
            ),
        )

    async def _sync_model_gateway(self, session, model, event):
        event_type = EventType.DELETED if model.deleted_at is not None else event.type
        await sync_categories_and_meta(session, model, event)
        # Additive credentials and upstreams first, then the routes that may
        # start to name a new replica: a route applied ahead of its upstream
        # answers 503 (cluster_not_found), ahead of its credential 401.
        # Preserving existing services before notifying routes prevents a
        # scale-down or .static <-> .dns switch from stripping credentials
        # while routes still reference the old service; the exact pass
        # afterwards prunes retired services. A failed write still lets the
        # routes move, so a replica that went away is withdrawn from them
        # whatever happened to the rest.
        try:
            if event_type != EventType.DELETED:
                await self._sync_model_ai_proxy(
                    session,
                    model.id,
                    preserve_existing_services=True,
                )
            await self._ensure_model_mcp_bridge(
                session,
                event_type,
                model,
            )
        finally:
            await notify_model_route_target(session=session, model=model, event=event)
        await self._sync_model_ai_proxy(session, model.id)
        await self._sync_decision_catalogue(session, model, event)

    async def _reconcile(self, event: Event):
        """
        Reconcile the model.
        """
        model: Model = event.data
        # Every model that goes away takes its membership bookkeeping with it.
        # `pd_membership` keeps per-model dicts that only the status pass
        # clears, and that pass stops running the moment the row is gone -- so
        # a deleted group's outcome, failure streak and restart budget would
        # stay in memory for the life of the process, and a later model that
        # happened to reuse the id would inherit them. Done on the event rather
        # than inside the status pass because a delete is precisely the case
        # that pass does not get to see.
        deleted_id = resolve_event_id(event)
        if event.type == EventType.DELETED and deleted_id is not None:
            pd_membership.forget(deleted_id)
            _router_retries.forget(deleted_id)
        # Unhydrated means a delete whose row is gone (see Event), and every
        # callee below reads model fields. Leader-only controller, so nothing
        # else picks it up -- warn rather than drop it quietly.
        if not isinstance(model, Model):
            logger.warning(
                f"Model {deleted_id} {event.type} not reconciled: "
                f"the event carries only an id and the row is gone"
            )
            # Whether a deleted model was a decision deployment is exactly
            # what the gone row would tell — but the per-entry catalogue
            # does not need to know: removing ``gpustack-model-{id}`` is a
            # no-op for a model the catalogue never held, so the id alone
            # retires a deleted decision model's entry without rebuilding
            # anything from the surviving rows. Failure re-raises out of
            # the reconcile, which the work queue retries.
            # The credential entry in ai-proxy goes by the id as well.
            if (
                event.type == EventType.DELETED
                and deleted_id is not None
                and not self._disable_gateway
            ):
                async with async_session() as session:
                    await self._sync_model_ai_proxy(session, deleted_id)
                    await self._sync_decision_entry(
                        session, deleted_id, f"id {deleted_id}"
                    )
            return
        try:
            async with async_session() as session:
                # Delayed events are hints: a user may have stopped, edited or
                # deleted the deployment since this pass was scheduled.
                model_id = model.id
                attached = await Model.one_by_id(session, model_id)
                if attached is not None:
                    model = attached
                elif event.type != EventType.DELETED:
                    return
                recovery_due = (
                    await self._sync_managed_model_instances(session, model)
                    if attached is not None
                    else None
                )
                recovery_deadline = (
                    asyncio.get_running_loop().time() + recovery_due
                    if recovery_due is not None
                    else None
                )
                drain_due = await sync_replicas(session, model)
                # `sync_replicas` holds the Model row `FOR UPDATE` until the
                # transaction ends, and the status pass below dials routers
                # over the network. Ending the transaction here keeps every
                # deployment edit, restart and Worker report for this model
                # from queueing behind that I/O; the status pass re-reads
                # the row under the lock before it writes.
                await session.commit()
                if attached is not None:
                    attached = await _reload_if_expired(session, attached, model_id)
                    if attached is None:
                        return
                    model = attached
                # A rejected stop release must not spin the per-model queue.
                drain_deadline = (
                    asyncio.get_running_loop().time() + max(1.0, drain_due)
                    if drain_due is not None
                    else None
                )
                # The status owner has to run on the spec side too, not only on
                # instance events. `role_status.desired` is read straight off
                # `roles[].replicas`, so a spec edit changes it with no instance
                # changing — and a model with no instances at all (a group
                # parked at `replicas: 0`) would otherwise never have its status
                # computed even once, leaving the UI with no declared shape to
                # show. Safe to call from both sides: the change gate inside
                # means a pass that finds nothing new writes nothing, so the
                # update this may publish converges after one round.
                if attached is not None:
                    await sync_model_status(session, attached)
                    attached = await _reload_if_expired(
                        session, attached, model_id, commit=True
                    )
                    if attached is None:
                        return
                    model = attached
                membership_due = (
                    await _router_membership_due(session, model)
                    if attached is not None
                    else None
                )
                delays = [membership_due] if membership_due is not None else []
                if drain_deadline is not None:
                    delays.append(
                        max(0.0, drain_deadline - asyncio.get_running_loop().time())
                    )
                if recovery_deadline is not None:
                    delays.append(
                        max(0.0, recovery_deadline - asyncio.get_running_loop().time())
                    )
                if delays:
                    # One timer per model must preserve both the drain deadline
                    # and membership checks, even without another bus event.
                    self._queue.add_after(
                        WorkEvent(
                            keys=(model.id,),
                            type=WorkEventType.MODIFIED,
                            object=Event(type=EventType.UPDATED, data=model),
                        ),
                        min(delays),
                    )
                await self._sync_model_gateway(session, model, event)
        except Exception as e:
            logger.error(f"Failed to reconcile model {model.name}: {e}")
            raise

    async def _sync_managed_model_instances(
        self, session: AsyncSession, model: Model
    ) -> Optional[float]:
        """Reconcile failed model groups and retain the earliest retry deadline."""
        instances = await ModelInstance.all_by_field(session, "model_id", model.id)
        service = ModelInstanceService(session)
        terminal = {
            ModelInstanceWorkloadStateEnum.FAILED,
            ModelInstanceWorkloadStateEnum.STOPPED,
        }
        delays = []
        for instance in instances:
            workloads = get_model_instance_workloads(instance)
            if workloads is None:
                recovering_router = (
                    router_cpu_rejection(instance) is not None
                    and model_instance_legacy_stop(instance) is not None
                )
                if not (
                    recovering_router
                    or await requires_group_recovery_for_model(session, instance, model)
                ) or not (
                    instance.state == ModelInstanceStateEnum.ERROR
                    or any(
                        w.state == ModelInstanceStateEnum.ERROR
                        for w in instance.distributed_servers.subordinate_workers or []
                    )
                ):
                    continue
            elif instance.state not in (
                ModelInstanceStateEnum.ERROR,
                ModelInstanceStateEnum.STARTING,
                ModelInstanceStateEnum.UNREACHABLE,
            ) and not any(
                item.state in terminal
                or (
                    item.component is not None
                    and item.component.kind == "sglang_smg"
                    and (
                        item.component.stop_requested
                        or item.state == ModelInstanceWorkloadStateEnum.UNKNOWN
                    )
                )
                for item in workloads
            ):
                continue
            allow_restart = True
            if getattr(instance, "pd_revision_id", None) is not None:
                allow_restart = bound_member_may_launch(model, instance)
            elif instance.group_id and instance.state == ModelInstanceStateEnum.ERROR:
                legacy = [
                    i for i in instances if getattr(i, "pd_revision_id", None) is None
                ]
                allow_restart = not await model_members_stale(session, model, legacy)
            due = await service.reconcile_managed_instance(
                instance.id,
                instance.restart_count or 0,
                allow_restart=allow_restart,
            )
            if due is not None:
                delays.append(due)
        return min(delays) if delays else None

    async def _sync_model_ai_proxy(
        self,
        session: AsyncSession,
        model_id: int,
        *,
        preserve_existing_services: bool = False,
    ):
        """The Model controller owns the ai-proxy CR: the entry's content
        is a pure function of the deployment, and instance changes arrive
        here as model events (ready-replica sync). Route CRUD enqueues the
        affected models when a reference appears or disappears; a deleted
        or soft-deleted row strips the deployment's entry."""
        if self._disable_gateway:
            return
        await sync_model_ai_proxy(
            cfg=self._config,
            session=session,
            extensions_api=self._higress_extension_api,
            model_id=model_id,
            synced_cache=self._ai_proxy_cache,
            preserve_existing_services=preserve_existing_services,
        )

    def _affects_decision_catalogue(self, model: Model, event: Event) -> bool:
        """Whether this model event can move the decision-service
        catalogue: it is a decision deployment now, or it stopped being one
        (categories change), or it went away entirely. Instance liveness
        arrives here as model events too (ready-replica sync), so one gate
        covers both the entry's existence and its cluster target."""
        if is_decision_model(model):
            return True
        if not event.changed_fields or event.changes_unknown:
            # A bare event (empty or None) is coalesced from a pass whose
            # field deltas were lost -- the coordinator drops the wire
            # field, and ``_merge_events`` collapses to bare when any
            # member was bare. ``changes_unknown`` is the bus's record
            # that a coalesced update carries such a loss even when its
            # surviving diff names other fields. Either may carry the
            # categories removal that retired the entry's owner, so treat
            # it as "may have moved": rebuilding is idempotent, while
            # skipping leaves a stale entry nothing periodic rebuilds.
            return True
        changed = event.changed_fields
        if "categories" not in changed:
            return False
        categories_change = changed["categories"]
        old_side = categories_change[0] if categories_change else None
        if old_side is None:
            return False
        if isinstance(old_side, (list, tuple)):
            if not old_side:
                # detect_changes cannot attribute plain-string lists (no
                # ``id`` key to diff by): a changed ``categories`` column
                # arrives as the empty pair. Nothing decodable here, so
                # the change counts — rebuilding is idempotent, while
                # skipping leaves a stale entry. (find_history's empty
                # None-side shares the shape and can only be adding the
                # category, which the is_decision_model check above
                # already covers.)
                return True
            # find_history wraps the whole old value in a 1-tuple;
            # detect_changes stores the per-element removals when the
            # elements carry keys. Flatten one level so membership reads
            # the same either way — a scalar-only decode would miss the
            # per-element shape and a dropped decision category would
            # leave a stale entry behind.
            removed = [
                item
                for entry in old_side
                for item in (entry if isinstance(entry, (list, tuple)) else [entry])
            ]
            return "decision" in removed
        return old_side == "decision"

    async def _sync_decision_catalogue(
        self, session: AsyncSession, model: Model, event: Event
    ):
        """Reconcile the model's own decision-service catalogue entry when
        it may have moved, then re-reconcile the routes whose stored
        section pins this model. Mirrors the ModelProvider controller's
        decision pass on the other half of the catalogue."""
        if self._disable_gateway:
            return
        if not self._affects_decision_catalogue(model, event):
            return
        await self._sync_decision_entry(session, model.id, model.name)

    async def _sync_decision_entry(
        self, session: AsyncSession, model_id: int, label: str
    ) -> None:
        """Render the model's own catalogue entry, re-reconcile the routes
        pinning it when the render moved, then merge the entry into the CR.

        The notification runs BEFORE the CR write, gated on the render
        differing from the last one this process wrote (not on the CR
        diff): the routes' render gates read DB rows, so they converge
        whatever the write's outcome, and a failure between the two halves
        leaves an unreferenced catalogue entry — inert — instead of a
        stale active rule. A failure aborts before the cache updates, so
        the work-queue retry re-runs both halves (one extra route
        reconcile on a write retry, harmless).

        Both halves re-raise: the work queue retries a raised reconcile as
        a unit, while a swallowed failure would leave the catalogue and
        the routes' rules disagreeing until an unrelated event happened to
        touch them."""
        try:
            entry = await render_decision_model_entry(session, model_id)
        except Exception as e:
            logger.error(
                "Failed to render decision-service entry for model %s: %s",
                label,
                e,
            )
            raise
        if model_id not in self._decision_entry_cache or (
            self._decision_entry_cache[model_id] != entry
        ):
            await self._notify_decision_routes(session, model_id, label)
        try:
            await ensure_decision_model_entry(
                cfg=self._config,
                extensions_api=self._higress_extension_api,
                model_id=model_id,
                entry=entry,
            )
        except Exception as e:
            logger.error(
                "Failed to ensure decision-service entry for model %s: %s",
                label,
                e,
            )
            raise
        self._decision_entry_cache[model_id] = entry

    async def _notify_decision_routes(
        self, session: AsyncSession, model_id: int, label: str
    ) -> None:
        """Re-reconcile the routes whose stored decision-service section
        pins ``model_id``: their render gate recomputes against the current
        rows, so a pinned entry that went absent strips the rule."""
        try:
            policies = await CapabilityPolicy.all_by_fields(
                session, fields={"capability": "decision-service"}
            )
            route_ids = decision_model_referencing_route_ids(policies, model_id)
            for route_id in sorted(route_ids):
                route = await ModelRoute.one_by_id(session, route_id)
                if route is None:
                    continue
                route_copy = ModelRoute.model_validate(route.model_dump())
                await event_bus.publish(
                    route_copy.__class__.__name__.lower(),
                    Event(type=EventType.UPDATED, data=route_copy),
                )
        except Exception as e:
            logger.error(
                "Failed to notify decision-service routes for model %s: %s",
                label,
                e,
            )
            raise


def _model_instance_runtime_changed(event: Event) -> bool:
    """Wake orchestration and routing only for runtime identity/readiness changes."""
    runtime_fields = {
        "state",
        "distributed_servers",
        "restart_count",
        "draining_since",
        "sleep_status",
        "worker_id",
        "worker_ip",
        "worker_advertise_address",
        "port",
        "ports",
    }
    # A cold cross-Server change cache cannot supply a field delta.
    return (
        not event.changed_fields
        or event.type in (EventType.CREATED, EventType.DELETED)
        or bool(runtime_fields.intersection(event.changed_fields))
    )


def _replica_address_changed(event: Event) -> bool:
    """Whether a single-worker replica got a new address or port.

    The Model pass registers the replica's upstream and its ai-proxy
    credential as soon as it has an address, which happens while it is still
    starting. Waiting for its RUNNING count to move would leave both to be
    written at the same moment the route starts to name the replica, and the
    gateway applies the three in no fixed order.
    """
    instance = event.data
    return (
        event.type == EventType.UPDATED
        and get_model_instance_workloads(instance) is None
        and bool(
            {"port", "worker_id", "worker_ip", "worker_advertise_address"}.intersection(
                event.changed_fields or {}
            )
        )
    )


def _instance_identity_changed(event: Event) -> bool:
    """Whether an initializing instance gained or changed gateway identity."""
    if event.type == EventType.CREATED:
        instance = event.data
        return (
            get_model_instance_workloads(instance) is not None
            or getattr(instance, "worker_id", None) is not None
            or bool(getattr(instance, "worker_ip", None))
            or bool(getattr(instance, "worker_advertise_address", None))
        )
    if event.type != EventType.UPDATED:
        return False
    identity_fields = {
        "worker_id",
        "worker_ip",
        "worker_advertise_address",
        "port",
        "ports",
        "distributed_servers",
    }
    return not event.changed_fields or bool(
        identity_fields.intersection(event.changed_fields)
    )


async def _notify_model_instance_endpoints(
    session: AsyncSession, model: Model, event: Event
) -> None:
    """Wake ModelController on instance identity or readiness changes.

    Covers the swaps ``ready_replicas`` cannot see: a rolling replacement
    keeps the count constant while the member address changes. Applies to
    plain TP replicas too -- they carry no workloads, and skipping them
    here left ordinary scale-outs dependent on the replica-count edge
    alone.

    Routing the notification through ``MODEL_RECONCILE_TOPIC`` keeps
    ``ModelController`` as the single writer that updates additive ai-proxy
    credentials and McpBridge upstreams before notifying route targets.

    UPDATED only: the subscription replays a CREATED event per existing
    instance at startup, and that burst needs no per-target fan-out --
    the route resync covers convergence.
    """
    if event.type != EventType.UPDATED or not _model_instance_runtime_changed(event):
        return
    await notify_model_ai_proxy_change(
        session,
        {model.id},
        changed_fields={"instance_endpoints": (None, resolve_event_id(event))},
    )


class ModelInstanceController:
    def __init__(self, cfg: Config):
        self._config = cfg

        pass

    async def start(self):
        """
        Start the controller.
        """

        async for event in ModelInstance.subscribe(source="model_instance_controller"):
            if event.type == EventType.HEARTBEAT:
                continue

            await self._reconcile(event)

    async def _clear_deleted_instance_caches(
        self,
        session: AsyncSession,
        model_id: Optional[int],
        instance_id: Optional[int],
    ) -> None:
        instance_service = ModelInstanceService(session)
        if model_id is not None:
            await delete_cache_by_key(
                instance_service.get_running_instances,
                model_id,
            )
        if instance_id is not None:
            await delete_cache_by_key(instance_service.get_by_id, instance_id)
            _replica_drains.gone(instance_id)

    async def _reconcile(self, event: Event):
        """
        Reconcile the model.
        """

        model_instance: ModelInstance = event.data
        # A cross-instance DELETE may carry only the id (see Event), so take
        # what the payload can give: the id always resolves, model_id only
        # when the event is hydrated.
        instance_id = resolve_event_id(event)
        model_id = event_field(model_instance, "model_id")
        try:
            async with async_session() as session:
                if event.type == EventType.DELETED and model_instance is not None:
                    # Cover cascade deletes that bypass ModelInstanceService.
                    await self._clear_deleted_instance_caches(
                        session, model_id, instance_id
                    )

                # Everything past this point needs the row's fields, and
                # model_id is the way in. Return explicitly rather than
                # letting one_by_id take a None primary key: it warns today
                # ("fully NULL primary key identity cannot load any object")
                # and SQLAlchemy reserves the right to raise on it later.
                # Nothing is lost -- the replica sync is level-triggered, and
                # the deleting instance ran it against the hydrated row.
                if model_id is None:
                    return
                model = await Model.one_by_id(session, model_id)
                if not model:
                    return
                model_deleting = model.deleted_at is not None

                initializing_early_return = (
                    event.type != EventType.DELETED
                    and model_instance.state == ModelInstanceStateEnum.INITIALIZING
                    and model_instance_legacy_stop(model_instance) is None
                )
                if event.type == EventType.DELETED or (
                    _model_instance_runtime_changed(event)
                    and (
                        _replica_drain_changed(event)
                        or (
                            not initializing_early_return
                            and _replica_address_changed(event)
                        )
                        or _replacement_router_failed(event, model)
                        or has_model_instance_stop_barrier(model_instance)
                        or await requires_group_recovery_for_model(
                            session, model_instance, model
                        )
                    )
                ):
                    # trigger model replica sync, but only if model is not deleted
                    if not model_deleting or has_model_instance_stop_barrier(
                        model_instance
                    ):
                        copied_model = model.model_copy(deep=True)
                        asyncio.create_task(
                            event_bus.publish(
                                MODEL_RECONCILE_TOPIC,
                                Event(type=EventType.UPDATED, data=copied_model),
                            )
                        )
                if initializing_early_return:
                    if not model_deleting and _instance_identity_changed(event):
                        await notify_model_ai_proxy_change(session, {model.id})
                    await ensure_instance_model_file(session, model_instance)
                    return

                if model_deleting:
                    return

                should_cleanup_lora_routes = event.type == EventType.DELETED or (
                    event.type == EventType.UPDATED
                    and "state" in (event.changed_fields or {})
                    and model_instance.state != ModelInstanceStateEnum.RUNNING
                )
                lora_routes_changed = False
                if should_cleanup_lora_routes:
                    lora_routes_changed = await cleanup_orphan_lora_routes(
                        session, model
                    )

                if lora_routes_changed:
                    # Committed on its own: the status pass may dial routers
                    # and ends its read transaction before doing so.
                    await session.commit()
                await model.refresh(session)
                await sync_model_status(session, model)
                model = await _reload_if_expired(session, model, model_id, commit=True)
                if model is None:
                    return
                await _notify_model_instance_endpoints(session, model, event)
                if lora_routes_changed:
                    await revoke_model_access_cache(session=session)
        except Exception as e:
            logger.error(
                "Failed to reconcile model instance "
                f"{event_field(model_instance, 'name', instance_id)}: {e}"
            )


def _is_cache_worker_unreachable(worker: Worker) -> bool:
    return not worker.state.is_provisioning and (
        worker.unreachable
        or worker.state in (WorkerStateEnum.NOT_READY, WorkerStateEnum.UNREACHABLE)
    )


async def _sync_cache_instances_worker_states(
    session: AsyncSession,
    instances: List[CacheServiceInstance],
    workers: List[Worker],
) -> None:
    """Invalidate running cache instances until their workers can probe them."""
    unreachable_workers = {
        worker.id: worker for worker in workers if _is_cache_worker_unreachable(worker)
    }
    for instance in instances:
        worker = unreachable_workers.get(instance.worker_id)
        if worker is None or instance.state != CacheServiceStateEnum.RUNNING:
            continue
        await CacheServiceInstanceService(session).update(
            instance,
            {
                "state": CacheServiceStateEnum.UNREACHABLE,
                "healthy": False,
                "state_message": "Worker is unreachable from the server",
            },
        )
        logger.info(
            f"Marked cache service instance {instance.name} unreachable "
            f"since worker {worker.name} is unreachable from the server"
        )


def _serving_revision_id(model: Model, instances: List[ModelInstance]) -> Optional[int]:
    members = [
        instance for instance in instances if getattr(instance, "group_id", None)
    ]
    return execution_revision_id(model, members)


async def serving_model(
    session: AsyncSession, model: Model, instances: Optional[List[ModelInstance]] = None
) -> Optional[ModelBase]:
    """Read the generation serving traffic while a saved edit may be pending."""
    if getattr(model, "pd_revision_state", None) is None:
        return model
    if instances is None:
        instances = await ModelInstance.all_by_field(session, "model_id", model.id)
    try:
        return await load_pd_execution_model(
            session, model, _serving_revision_id(model, instances)
        )
    except ConflictException:
        return None


class CacheServiceController:
    """
    Reconciles managed cache services onto their desired CacheServiceInstance
    set and aggregates instance states back onto the service row.

    The provider declaration's topology dictates the desired set: replicas
    services run exactly one instance on the user-picked worker; per_node
    services run one instance per non-deleted worker of the service's cluster
    (narrowed to workers matching the service's worker_selector labels when
    one is set), following workers as they join and leave. Instances whose
    worker left the desired set are hard-deleted; their workloads are
    stopped by the workers consuming their deletion events. The orphan
    cleaner provides a fallback. External services are untouched.
    """

    RESYNC_INTERVAL_SECONDS = 60
    MIN_RESYNC_INTERVAL_SECONDS = 1

    def __init__(self, cfg: Config):
        self._config = cfg
        # Four drivers reconcile the same service — its own events, worker
        # events, instance events and the periodic pass — and each reads
        # the instance rows before deciding what is missing. Without a
        # turn each, two of them observe the same gap and both fill it.
        self._service_locks: Dict[int, asyncio.Lock] = {}
        self._resync_requested = asyncio.Event()

    def _service_lock(self, cache_service_id: int) -> asyncio.Lock:
        lock = self._service_locks.get(cache_service_id)
        if lock is None:
            lock = asyncio.Lock()
            self._service_locks[cache_service_id] = lock
        return lock

    async def start(self):
        """
        Start the controller.

        A task group, so one driver that raises stops the others instead of
        leaving them running beside the ones a restart creates.
        """
        async with asyncio.TaskGroup() as group:
            group.create_task(self._watch_cache_services())
            group.create_task(self._watch_workers())
            group.create_task(self._watch_instances())
            group.create_task(self._resync_loop())

    async def _watch_cache_services(self):
        async for event in CacheService.subscribe(source="cache_service_controller"):
            if event.type not in (EventType.CREATED, EventType.UPDATED):
                # ActiveRecord's cascade deletes the instances and publishes
                # their deletion events in the service's transaction.
                continue
            cache_service: CacheService = event.data
            if cache_service is None:
                continue
            await self._reconcile_service_by_id(cache_service.id)

    async def _watch_workers(self):
        # The resync loop covers startup, so the initial CREATED replay
        # would only duplicate it.
        async for event in Worker.subscribe(
            source="cache_service_controller_workers", replay_existing=False
        ):
            if event.type not in (
                EventType.CREATED,
                EventType.UPDATED,
                EventType.DELETED,
            ):
                continue
            cluster_id = event_field(event.data, "cluster_id")
            if cluster_id is None:
                if event.type == EventType.DELETED:
                    self._resync_requested.set()
                continue
            # Of the update stream, only (un)soft-deletion and label
            # changes (which move a worker in or out of per_node services'
            # selector scopes) change the desired instance set.
            if event.type == EventType.UPDATED and not event_changed(
                event, "deleted_at", "labels"
            ):
                continue
            await self._reconcile_cluster_services(cluster_id)

    async def _watch_instances(self):
        async for event in CacheServiceInstance.subscribe(
            source="cache_service_controller_instances", replay_existing=False
        ):
            if event.type not in (
                EventType.CREATED,
                EventType.UPDATED,
                EventType.DELETED,
            ):
                continue
            service_id = event_field(event.data, "cache_service_id")
            if service_id is None:
                if event.type == EventType.DELETED:
                    self._resync_requested.set()
                continue
            try:
                if event.type == EventType.DELETED:
                    # A deleted instance whose worker is still in the
                    # desired set gets a fresh PENDING replacement row
                    # right away instead of on the next resync pass, so
                    # instance deletion doubles as a relaunch from
                    # scratch.
                    reconcile = True
                else:
                    async with async_session() as session:
                        service = await CacheService.one_by_id(session, service_id)
                        if service is None or service.deleted_at is not None:
                            continue
                        provider = await get_cache_provider(
                            session, service.provider_name
                        )
                        await self._sync_service_aggregate(session, service, provider)
                    # A component turning RUNNING may unblock a dependent
                    # component's creation (the stores wait for the
                    # master's address), so state flips re-run the
                    # reconcile for multi-component providers.
                    reconcile = bool(
                        event_changed(event, "state")
                        and provider
                        and provider.components
                    )
                if reconcile:
                    # Through the id, which is where the per-service turn
                    # is taken: reconciling here directly is one of the
                    # four drivers the lock exists for. The pass commits
                    # in its own session while none is open here, so the
                    # refresh session below begins after it and reads its
                    # result even under REPEATABLE READ (MySQL/OceanBase).
                    await self._reconcile_service_by_id(service_id)
                # Deletion invalidates engines attached to the instance
                # (e.g. a narrowed worker_selector). Otherwise both
                # directions matter: turning RUNNING attaches waiting
                # engines, leaving RUNNING (or moving ports) invalidates
                # attached ones.
                if event.type == EventType.UPDATED and not event_changed(
                    event, "state", "port"
                ):
                    continue
                async with async_session() as session:
                    service = await CacheService.one_by_id(session, service_id)
                    if service is None or service.deleted_at is not None:
                        continue
                    await self._refresh_attached_snapshots(session, service)
            except Exception as e:
                logger.error(
                    f"Failed to reconcile cache service "
                    f"{service_id} on instance event: {e}"
                )

    _PRE_START_STATES = frozenset(
        {
            ModelInstanceStateEnum.SCHEDULED,
            ModelInstanceStateEnum.INITIALIZING,
            ModelInstanceStateEnum.DOWNLOADING,
        }
    )
    """Model-instance states whose engine has not consumed the snapshot
    yet: the serve process re-reads the row at the STARTING transition,
    so a rewrite made in any of these states still reaches the engine.
    STARTING itself is excluded — the container launch races the write."""

    _CACHE_READY_HINT = "cache service is now ready; restart the instance to attach"

    @staticmethod
    def _refresh_pre_start_snapshot(
        model: Model,
        instance: ModelInstance,
        snapshot: CacheConfigSnapshot,
        validation: EngineValidation,
    ) -> bool:
        changed = snapshot != instance.cache_config
        saved = getattr(instance, "scheduler_validation_result", None)
        if snapshot.injected and validation.warnings and (changed or saved):
            report_cache_warnings(
                model, validation, snapshot.cache_service_id, previous=saved
            )
            # A legacy instance without a decision must retain its Worker fallback.
            if saved:
                warnings = list(dict.fromkeys([*saved.warnings, *validation.warnings]))
                if warnings != saved.warnings:
                    instance.scheduler_validation_result = saved.model_copy(
                        update={"warnings": warnings}
                    )
                    changed = True
        if changed:
            instance.cache_config = snapshot
        return changed

    @staticmethod
    async def _cache_refresh_targets(
        session: AsyncSession, models: List[Model]
    ) -> AsyncIterator[Tuple[ModelBase, List[ModelInstance]]]:
        """Read instances and their serving revisions once per cache refresh."""
        by_model = defaultdict(list)
        model_ids = [model.id for model in models]
        for instance in await ModelInstance.all_by_fields(
            session, extra_conditions=[ModelInstance.model_id.in_(model_ids)]
        ):
            by_model[instance.model_id].append(instance)

        targets = []
        revision_ids = set()
        for model in models:
            instances = by_model.get(model.id)
            if not instances:
                continue
            try:
                revision_id = _serving_revision_id(model, instances)
            except ConflictException:
                continue
            if revision_id is not None:
                revision_ids.add(revision_id)
            targets.append((model, instances, revision_id))

        revisions = {}
        if revision_ids:
            statement = select(ModelRevision).where(
                ModelRevision.id.in_(revision_ids),
                ModelRevision.model_id.in_(model_ids),
            )
            revisions = {row.id: row for row in (await session.exec(statement)).all()}
        for model, instances, revision_id in targets:
            if revision_id is not None:
                try:
                    model = pd_execution_model_from_revision(
                        model, revisions.get(revision_id)
                    )
                except ConflictException:
                    continue
            yield model, instances

    async def _refresh_attached_snapshots(
        self, session: AsyncSession, service: CacheService
    ):
        """A cache instance changing (turning RUNNING, moving ports,
        stopping, being deleted) makes the cache_config snapshots
        resolved before it stale. The snapshot has no other owner, so
        this is the convergence point, in both directions:

        - degraded instances whose engine has not started yet get a
          fresh resolve written to the row, closing the
          create-service-then-model window (cache image pull and model
          download overlap);
        - RUNNING engines keep their snapshot — it records what the
          engine actually started with — but its endpoint_live view
          tracks the present: it flips off when the recorded endpoint is
          no longer what a fresh resolve yields (cache gone, or moved to
          another port), and back on upon recovery, so the "attached"
          indicators never report a cache that is not there. A degraded
          RUNNING engine gains a restart hint when a fresh resolve would
          now attach (never for takeover/incompatibility, which a
          restart would not fix)."""
        models = await Model.all_by_fields(
            session,
            fields={"cluster_id": service.cluster_id},
            extra_conditions=[Model.deleted_at.is_(None)],
        )
        # A pending edit can remove a cache still used by the serving revision.
        candidates = [
            model
            for model in models
            if getattr(model, "pd_revision_state", None) is not None
            or service.id in shared_cache_service_ids_by_role(model).values()
        ]
        if not candidates:
            return
        workers_by_id = {
            worker.id: worker
            for worker in await Worker.all_by_fields(
                session,
                fields={"cluster_id": service.cluster_id},
                extra_conditions=[Worker.deleted_at.is_(None)],
            )
        }
        async for model, instances in self._cache_refresh_targets(session, candidates):
            cache_ids = shared_cache_service_ids_by_role(model)
            for mi in instances:
                if mi.worker_id is None or cache_ids.get(mi.role) != service.id:
                    # Refresh only scheduled members referencing this service.
                    # Pre-scheduling instances resolve at placement.
                    continue
                refreshable = mi.state in self._PRE_START_STATES
                running = mi.state == ModelInstanceStateEnum.RUNNING
                if not (refreshable or running):
                    continue
                validation = EngineValidation.from_placement(mi) or EngineValidation(
                    mode=validation_mode(model, find_role(model, mi.role))
                )
                snapshot = await resolve_instance_cache_config_safe(
                    session,
                    model,
                    workers_by_id.get(mi.worker_id),
                    spans_workers=mi.spans_workers,
                    role=mi.role,
                    validation=validation,
                )
                if snapshot is None:
                    continue
                if refreshable:
                    if self._refresh_pre_start_snapshot(
                        model, mi, snapshot, validation
                    ):
                        await ModelInstanceService(session).update(mi)
                    continue
                current = mi.cache_config
                if current is None:
                    continue
                if current.injected:
                    live = bool(
                        snapshot.injected
                        and snapshot.endpoint is not None
                        and current.endpoint is not None
                        and snapshot.endpoint.host == current.endpoint.host
                        and snapshot.endpoint.port == current.endpoint.port
                    )
                    unchanged = (
                        current.endpoint_live is False
                        if not live
                        else current.endpoint_live in (None, True)
                    )
                    if unchanged:
                        continue
                    mi.cache_config = current.model_copy(update={"endpoint_live": live})
                    await ModelInstanceService(session).update(mi)
                elif snapshot.injected and self._CACHE_READY_HINT not in (
                    current.reason or ""
                ):
                    reason = current.reason
                    mi.cache_config = current.model_copy(
                        update={
                            "reason": (
                                f"{reason}; {self._CACHE_READY_HINT}"
                                if reason
                                else self._CACHE_READY_HINT
                            )
                        }
                    )
                    await ModelInstanceService(session).update(mi)

    async def _resync_loop(self):
        """Periodic full pass over managed services, catching drift the
        event paths missed (e.g. events dropped on a full queue)."""
        loop = asyncio.get_running_loop()
        next_allowed = loop.time()
        while True:
            try:
                await asyncio.wait_for(
                    self._resync_requested.wait(), timeout=self.RESYNC_INTERVAL_SECONDS
                )
            except asyncio.TimeoutError:
                pass
            # Keep the first wakeup immediate and batch requests between scans.
            if loop.time() < next_allowed:
                await asyncio.sleep(next_allowed - loop.time())
            self._resync_requested.clear()
            try:
                async with async_session() as session:
                    services = await CacheService.all_by_fields(
                        session,
                        fields={},
                        extra_conditions=[CacheService.deleted_at.is_(None)],
                    )
                for service in services:
                    await self._reconcile_service_by_id(service.id)
                    # The snapshot convergence path is event-driven; the
                    # resync exists to catch dropped events, so it must
                    # cover this path too (idempotent).
                    async with async_session() as session:
                        refreshed = await CacheService.one_by_id(session, service.id)
                        if refreshed is not None and refreshed.deleted_at is None:
                            await self._refresh_attached_snapshots(session, refreshed)
            except Exception as e:
                logger.error(f"Failed to resync cache services: {e}")
            next_allowed = loop.time() + self.MIN_RESYNC_INTERVAL_SECONDS

    async def _reconcile_cluster_services(self, cluster_id: int):
        try:
            async with async_session() as session:
                services = await CacheService.all_by_fields(
                    session,
                    fields={"cluster_id": cluster_id},
                    extra_conditions=[CacheService.deleted_at.is_(None)],
                )
            for service in services:
                await self._reconcile_service_by_id(service.id)
        except Exception as e:
            logger.error(
                f"Failed to reconcile cache services of cluster {cluster_id}: {e}"
            )

    async def _reconcile_service_by_id(self, cache_service_id: int):
        try:
            async with self._service_lock(cache_service_id):
                async with async_session() as session:
                    service = await CacheService.one_by_id(session, cache_service_id)
                    if service is None or service.deleted_at is not None:
                        # The lock stays: dropping it here, while holding
                        # it, hands a waiter a lock no later caller will
                        # look up — two reconciles for one service could
                        # then run at once. Ids are never reused, so what
                        # is left behind is one lock per service seen.
                        return
                    await self._reconcile_service(session, service)
        except Exception as e:
            logger.error(f"Failed to reconcile cache service {cache_service_id}: {e}")

    async def _reconcile_service(self, session: AsyncSession, service: CacheService):
        """Drive the service's instance rows to the desired per-component
        worker sets, then refresh the service-level aggregate state. A
        component depending on another (stores needing the master's
        address) only gets instances once a dependency instance is
        RUNNING with its port known; the dependency's RUNNING event
        re-runs this reconcile, so the gate converges without polling."""
        provider = await get_cache_provider(session, service.provider_name)
        instances = await CacheServiceInstance.all_by_fields(
            session, {"cache_service_id": service.id}
        )
        workers = await Worker.all_by_fields(
            session,
            fields={"cluster_id": service.cluster_id},
            extra_conditions=[Worker.deleted_at.is_(None)],
        )
        # Current worker rows let periodic reconciliation repair missed events
        # before component addresses and service availability use instance state.
        await _sync_cache_instances_worker_states(session, instances, workers)
        if provider is not None:
            for instance in instances:
                if (
                    instance.computed_resource_claim is None
                    and instance.spec_digest == cache_service_spec_digest(service)
                ):
                    claim = cache_service_resource_claim(
                        service, provider, instance.component
                    )
                    if claim is not None:
                        await CacheServiceInstanceService(session).update(
                            instance, {"computed_resource_claim": claim}
                        )
        desired_by_component, error_message, reconcile = (
            await self._desired_component_workers(
                session, service, instances, workers, provider
            )
        )
        if error_message is not None and not reconcile:
            await self._set_service_state(
                session,
                service,
                state=CacheServiceStateEnum.ERROR,
                state_message=error_message,
                healthy=False,
            )
            return

        # Dependency addresses stamp into dependent instances at creation
        # (the running process bakes them into its config), so they are
        # resolved once per pass: the dependency's RUNNING instance plus
        # its worker's IP.
        config_fields = service.config.fields if service.config else None
        addresses = await self._component_addresses(
            session, provider, instances, config_fields
        )

        surviving: List[CacheServiceInstance] = []
        # How many rows of each (component, worker) pair the desired
        # layout still has room for; a replica beyond that count is
        # surplus (the count dropped, or the pool moved elsewhere).
        room: Dict[Tuple[str, int], int] = {
            (component, worker_id): replicas
            for component, layout in desired_by_component.items()
            for worker_id, replicas in layout.items()
        }
        for instance in instances:
            component = instance.component or ""
            spec = provider.get_component(component) if provider else None
            stale_address = False
            if spec is not None and spec.depends_on:
                expected = {
                    name: address
                    for name, address in addresses.items()
                    if name == spec.depends_on
                }
                # No address to hand down reads two ways: the dependency has
                # not come up yet — leave the dependent alone — or it was
                # turned off, in which case an instance still carrying its
                # address is running against one that will never answer.
                dependency_off = not (
                    provider
                    and provider.component_enabled(spec.depends_on, config_fields)
                )
                stale_address = (
                    (instance.component_addresses or {}) != expected
                    if expected or dependency_off
                    else False
                )
            key = (component, instance.worker_id)
            surplus = room.get(key, 0) <= 0
            if surplus or stale_address:
                await CacheServiceInstanceService(session).delete(instance)
                reason = (
                    "its dependency's address changed"
                    if stale_address
                    else (
                        f"worker {instance.worker_id} holds no more replicas "
                        f"of component '{component}'"
                    )
                )
                logger.info(
                    f"Deleted instance {instance.id} of cache service "
                    f"{service.name}: {reason}"
                )
            else:
                surviving.append(instance)
                room[key] -= 1

        for component, layout in desired_by_component.items():
            spec = provider.get_component(component) if provider else None
            instance_addresses: Optional[Dict[str, str]] = None
            # A dependency turned off by its declared field is not something
            # to wait for: it will never run, so the dependent stands on
            # its own (stores need their master; LMCache's
            # servers only need a coordinator once P2P is on).
            if (
                spec is not None
                and spec.depends_on
                and provider is not None
                and provider.component_enabled(spec.depends_on, config_fields)
            ):
                if spec.depends_on not in addresses:
                    # Converges on the dependency's RUNNING event.
                    continue
                instance_addresses = {spec.depends_on: addresses[spec.depends_on]}
            # Whatever room the surviving rows left over is what to create.
            missing = [
                worker_id
                for worker_id in sorted(layout)
                for _ in range(room.get((component, worker_id), 0))
            ]
            for worker_id in missing:
                # Same display-name convention as model instances: the
                # parent's name (as of instance creation; a later service
                # rename does not rename instances), the component role
                # when there is one, and a short random suffix.
                name_role = f"-{component}" if component else ""
                await CacheServiceInstanceService(session).create(
                    CacheServiceInstanceCreate(
                        name=bounded_instance_name(service.name, component),
                        cache_service_id=service.id,
                        worker_id=worker_id,
                        cluster_id=service.cluster_id,
                        component=component,
                        component_addresses=instance_addresses,
                        state=CacheServiceStateEnum.PENDING,
                        spec_digest=cache_service_spec_digest(service),
                        computed_resource_claim=(
                            cache_service_resource_claim(service, provider, component)
                            if provider
                            else None
                        ),
                    ),
                )
                logger.info(
                    f"Created instance of cache service {service.name}"
                    f"{name_role} on worker {worker_id}"
                )

        if error_message is not None:
            await self._set_service_state(
                session,
                service,
                state=CacheServiceStateEnum.ERROR,
                state_message=error_message,
                healthy=False,
            )
            return
        await self._sync_service_aggregate(session, service, provider)

    async def _component_addresses(
        self,
        session: AsyncSession,
        provider,
        instances: List[CacheServiceInstance],
        config_fields: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, str]:
        """The address of every depended-on component that is up: the one
        RUNNING instance's host:port, or the component's rendered
        address_template where it declares one (an HA master pool is
        reached through its coordination backend, not through whichever
        replica answered first). A dependent still waits for an instance
        to run either way — the pool has to exist before it is useful."""
        if provider is None or not provider.components:
            return {}
        depended = {
            spec.depends_on for spec in provider.components.values() if spec.depends_on
        }
        resolved_fields = resolved_field_values(provider.fields, config_fields or {})
        addresses: Dict[str, str] = {}
        for name in depended:
            # Lowest worker id, not whatever the query returned first: the
            # address is stamped on every dependent, and a different pick
            # between two passes reads as the dependency having moved — which
            # deletes and recreates them all while the pool is still up.
            running = sorted(
                (
                    candidate
                    for candidate in instances
                    if (candidate.component or "") == name
                    and candidate.state == CacheServiceStateEnum.RUNNING
                    and candidate.port
                ),
                key=lambda candidate: (candidate.worker_id or 0, candidate.id or 0),
            )
            instance = running[0] if running else None
            if instance is None:
                continue
            spec = provider.get_component(name)
            templated = render_optional_template(
                spec.address_template if spec else None, resolved_fields
            )
            if templated:
                addresses[name] = templated
                continue
            worker = await Worker.one_by_id(session, instance.worker_id)
            if worker is None or not worker.ip:
                continue
            addresses[name] = f"{worker.ip}:{instance.port}"
        return addresses

    async def _desired_component_workers(
        self,
        session: AsyncSession,
        service: CacheService,
        instances: List[CacheServiceInstance],
        workers: List[Worker],
        provider: Optional[CacheProvider] = None,
    ) -> Tuple[Dict[str, Dict[int, int]], Optional[str], bool]:
        """How many instances each provider component should have on each
        worker ("" keys the sole component of single-component
        providers), an error message when a desired layout is
        unsatisfiable, and whether the instance rows should still be
        reconciled. A per_node selector matching nothing is
        an authoritative empty layout — labels change only by explicit
        edits, so the instances follow (the selector can scale the
        service to zero) and the service parks in ERROR to say why. A
        replicas component is scheduler-placed: an explicit service
        worker_id pins one replica, the rest stay sticky to where they
        already run and spread over the matching workers by lowest id,
        one per worker — a cluster smaller than the replica count runs
        what fits rather than stacking two on a node. A pinned worker
        vanishing is a fault that parks the service without touching its
        rows (the user chose it); an auto-placed replica just moves (pool
        reset — the provider self-heals by remounting)."""
        if provider is None:
            provider = await get_cache_provider(session, service.provider_name)
        layouts = provider.component_layouts() if provider else {"": "replicas"}
        multi_component = bool(provider and provider.components)

        selector = service.worker_selector
        matching = [
            worker
            for worker in workers
            if not selector or label_matching(selector, worker.labels or {})
        ]
        matching_ids = {worker.id for worker in matching}

        config_fields = service.config.fields if service.config else None
        desired: Dict[str, Dict[int, int]] = {}
        for component, topology in layouts.items():
            # A component turned off by its declared field keeps no
            # instances: its desired set is empty, and the diff below
            # deletes any leftovers from before the toggle.
            if provider and not provider.component_enabled(component, config_fields):
                desired[component] = {}
                continue
            if topology == "per_node":
                if not workers:
                    return (
                        {},
                        "Cluster has no active workers to run cache instances.",
                        True,
                    )
                if not matching:
                    return (
                        {},
                        f"No workers match the worker selector: {selector}.",
                        True,
                    )
                desired[component] = {worker_id: 1 for worker_id in matching_ids}
                continue

            count = (
                provider.component_replica_count(component, config_fields)
                if provider
                else 1
            )

            pinned: Set[int] = set()
            if service.worker_id:
                if service.worker_id in matching_ids:
                    pinned = {service.worker_id}
                elif not multi_component:
                    # The user chose this worker; its vanishing is a
                    # fault, not a narrowing.
                    return {}, "Assigned worker no longer exists.", False

            if not matching_ids:
                label = component or "cache"
                return (
                    {},
                    f"No workers available to place the '{label}' component.",
                    True,
                )

            current: Dict[int, int] = {}
            for instance in instances:
                if (instance.component or "") != component:
                    continue
                if instance.worker_id in matching_ids:
                    current[instance.worker_id] = current.get(instance.worker_id, 0) + 1

            # Sticky workers first (a moved replica resets its share of
            # the pool), then the rest by id. One replica per worker: a
            # component's instances share whatever the node holds for it
            # — a data directory, a device — so two of them on one worker
            # would collide over it. A cluster smaller than the replica
            # count therefore runs what fits rather than stacking the
            # remainder; the form warns before it comes to that.
            rotation = (
                sorted(pinned)
                + sorted(set(current) - pinned)
                + sorted(matching_ids - pinned - set(current))
            )
            desired[component] = {worker_id: 1 for worker_id in rotation[:count]}
        return desired, None, True

    async def _sync_service_aggregate(
        self,
        session: AsyncSession,
        service: CacheService,
        provider: Optional[CacheProvider] = None,
    ):
        """Fold the instances' states into the service row: all RUNNING →
        RUNNING/healthy; some RUNNING → RUNNING/unhealthy with an N/M
        breakdown; none RUNNING but a cache server already launching →
        STARTING; none launched yet → PENDING; otherwise ERROR.

        ``provider`` is the declaration the caller already resolved; reading
        the catalog is a query, and a reconcile pass would otherwise repeat it
        for the same service."""
        instances = await CacheServiceInstance.all_by_fields(
            session, {"cache_service_id": service.id}
        )

        if provider is None:
            provider = await get_cache_provider(session, service.provider_name)
        config_fields = service.config.fields if service.config else None
        components = (
            [
                name
                for name in provider.components
                if provider.component_enabled(name, config_fields)
            ]
            if provider
            else []
        )
        if provider and provider.components:
            # A component turned off still has its rows until the next
            # reconcile deletes them, and this aggregate also runs straight off
            # an instance event. Counting them would let an intentionally
            # disabled component's leftovers park the service in ERROR, or hold
            # it unhealthy for a container that is on its way out.
            enabled = set(components)
            instances = [
                instance
                for instance in instances
                if (instance.component or "") in enabled
            ]

        total = len(instances)
        running = sum(
            1
            for instance in instances
            if instance.state == CacheServiceStateEnum.RUNNING
        )
        starting = any(
            instance.state == CacheServiceStateEnum.STARTING for instance in instances
        )
        pending = any(
            instance.state == CacheServiceStateEnum.PENDING for instance in instances
        )
        if components:
            # Multi-component service: available means every component
            # has at least one RUNNING instance (a distributed pool serves
            # with the master and any store up); healthy means all of
            # them are. A component with no rows yet (its creation gated
            # on a dependency) reads as pending, not as a fault.
            tallies = {name: [0, 0] for name in components}
            for instance in instances:
                tally = tallies[instance.component or ""]
                tally[1] += 1
                if instance.state == CacheServiceStateEnum.RUNNING:
                    tally[0] += 1
            breakdown = " · ".join(
                f"{name} {tally[0]}/{tally[1]}" for name, tally in tallies.items()
            )
            # A component takes one worker per replica, so a cluster with
            # fewer matching workers than replicas runs a smaller pool.
            # It serves, and says so: a count that silently stops short
            # of what was asked for reads as the pool being at size.
            short = " · ".join(
                f"{name} {tallies[name][1]}/{requested}"
                for name, requested in (
                    (
                        name,
                        provider.component_replica_count(name, config_fields),
                    )
                    for name in components
                )
                if provider.component_layouts().get(name) != "per_node"
                and tallies[name][1] < requested
            )
            if all(tally[0] > 0 for tally in tallies.values()):
                healthy_all = running == total
                state, healthy, message = (
                    CacheServiceStateEnum.RUNNING,
                    healthy_all,
                    (
                        f"Fewer workers than replicas: {short}"
                        if short
                        else None if healthy_all else breakdown
                    ),
                )
            elif starting:
                state, healthy, message = CacheServiceStateEnum.STARTING, None, None
            elif (
                pending or any(tally[1] == 0 for tally in tallies.values())
            ) and not any(
                instance.state == CacheServiceStateEnum.ERROR for instance in instances
            ):
                # A component still without rows is waiting on the one it
                # depends on — unless that one failed, which is a fault to
                # report rather than a wait to keep showing.
                state, healthy, message = CacheServiceStateEnum.PENDING, None, None
            else:
                state, healthy, message = (
                    CacheServiceStateEnum.ERROR,
                    False,
                    breakdown if total else "no instances running",
                )
        elif total and running == total:
            state, healthy, message = CacheServiceStateEnum.RUNNING, True, None
        elif running:
            state, healthy, message = (
                CacheServiceStateEnum.RUNNING,
                False,
                f"{running}/{total} instances running",
            )
        elif starting:
            state, healthy, message = CacheServiceStateEnum.STARTING, None, None
        elif pending:
            state, healthy, message = CacheServiceStateEnum.PENDING, None, None
        else:
            state, healthy, message = (
                CacheServiceStateEnum.ERROR,
                False,
                f"0/{total} instances running" if total else "no instances running",
            )

        # A spec edit does not touch running containers (the controller
        # reconciles the instance set, not the spec; recovery is
        # delete-to-recreate) — say so instead of silently returning the
        # new spec from the API while containers run the old one.
        # A missing digest alone does not establish drift; resource claims
        # are compared separately against the current declaration.
        current_digest = cache_service_spec_digest(service)
        spec_drifted = any(
            instance.spec_digest and instance.spec_digest != current_digest
            for instance in instances
        )
        if spec_drifted or self._resource_claims_drifted(service, provider, instances):
            reason = (
                "configuration changed after instances started"
                if spec_drifted
                else "resource reservation is missing or differs from the current declaration"
            )
            drift_message = f"{reason}; delete instances to recreate them with the current configuration"
            message = f"{message}; {drift_message}" if message else drift_message

        await self._set_service_state(
            session, service, state=state, state_message=message, healthy=healthy
        )

    @staticmethod
    def _resource_claims_drifted(service, provider, instances) -> bool:
        """Keep running reservations fixed and surface declaration changes for recreation."""
        if provider is None:
            return False
        # TODO: Unified workloads should retain their resolved launch spec so
        # legacy reservations can be reconstructed without guessing capacity.
        claims = {}
        for instance in instances:
            if instance.computed_resource_claim is None and instance.state not in (
                CacheServiceStateEnum.RUNNING,
                CacheServiceStateEnum.ERROR,
            ):
                continue
            component = instance.component or ""
            if component not in claims:
                try:
                    claims[component] = cache_service_resource_claim(
                        service, provider, component
                    )
                except ValueError:
                    return True
            if instance.computed_resource_claim != claims[component]:
                return True
        return False

    async def _set_service_state(
        self,
        session: AsyncSession,
        service: CacheService,
        state: CacheServiceStateEnum,
        state_message: Optional[str],
        healthy: Optional[bool],
    ):
        """Write the aggregate only on change, so steady state produces no
        UPDATE events for watchers to churn on."""
        if (
            service.state == state
            and service.state_message == state_message
            and service.healthy == healthy
        ):
            return
        await service.update(
            session,
            {
                "state": state,
                "state_message": state_message,
                "healthy": healthy,
            },
        )


def _replica_sync_intent(model: Model) -> dict:
    intent = model.model_dump(
        include=(set(ModelBase.model_fields) - {'ready_replicas'})
        | {'deleted_at', 'restarting_since', 'pd_revision_state'}
    )
    # A replica that makes room while a pass is under way must not be replaced
    # by that pass.
    intent['displaced'] = [
        _displaced(model, role)
        for role in [None, *(role.name for role in model.roles or [])]
    ]
    return intent


def _displaced(model: Model, role: Optional[str] = None) -> int:
    return displaced_replicas(model.autoscaling_policy, model.scaling_status, role)


def _is_expired(obj: Any) -> bool:
    state = sa_inspect(obj, raiseerr=False)
    return bool(state is not None and state.expired)


async def _reload_if_expired(
    session: AsyncSession,
    model: Optional[Model],
    model_id: int,
    *,
    commit: bool = False,
) -> Optional[Model]:
    if model is None or not _is_expired(model):
        return model
    refreshed = await Model.one_by_id(session, model_id, refresh=True)
    if commit:
        await session.commit()
    return refreshed


async def _lock_replica_sync_intent(
    session: AsyncSession, model: Model, expected: dict
) -> bool:
    """Reacquire the parent lock after commits without reusing obsolete decisions."""
    current = await Model.one_by_id(session, model.id, for_update=True, refresh=True)
    if current is not None and _replica_sync_intent(current) == expected:
        return True
    has_pending = bool(
        getattr(session, "new", None)
        or getattr(session, "dirty", None)
        or getattr(session, "deleted", None)
    )
    if not has_pending and isinstance(session, AsyncSession):
        # Release the read-only FOR UPDATE row lock without expiring caller-held
        # ORM objects on sessions configured with expire_on_commit=False.
        await session.commit()
    else:
        await session.rollback()
    return False


async def sync_replicas(session: AsyncSession, model: Model) -> Optional[float]:
    """
    Synchronize the replicas.

    Returns the seconds until this model next needs a pass with nothing else
    prompting one, or None when it does not. Drain windows schedule a later
    pass; managed physical stopping then waits for Worker reports.

    Two convergence rules live behind this one name, and the switch between
    them is `model.roles`:

    - No roles: `model.replicas` interchangeable instances, converged by
      `_sync_replicas_legacy` below.
    - Roles: convergence is per role, because `Model.replicas` stops being a
      count and becomes a 0/1 deployment switch (the counts move to
      `roles[].replicas`). Running the legacy rule on a role-bearing model is
      an *active* bug, not merely a gap: a 3P1D+router deployment is five
      instance rows against `replicas == 1`, so `5 > 1` deletes four of them
      and the victims are whichever the scale-down scorer ranks lowest.
    """

    # Serialize every replica decision with deployment edits, including rows
    # already loaded in this session before a stop or restart was committed.
    fresh_model = await Model.one_by_id(
        session, model.id, for_update=True, refresh=True
    )
    if not fresh_model:
        return None
    model, model_id = fresh_model, fresh_model.id
    intent = _replica_sync_intent(model)

    if model.deleted_at is not None:
        deleted = await ModelService(session).delete(model)
        # Worker confirmations wake the controller; this covers a missed one, and
        # a Worker that is lost while it owes one.
        return None if deleted else _STOP_CONFIRMATION_RECHECK_SECONDS

    instances = await _settled_instances(session, model, intent)
    if instances is None:
        return 0
    await note_refused_sleep(session, model, instances)
    if model.replicas == 0:
        return await _stop_deployment(session, model, intent, instances)
    managed_draining = [
        instance
        for instance in instances
        if has_model_instance_stop_barrier(instance)
        and instance.draining_since is not None
        and not is_replica_drain(model, instance, instances)
    ]
    restart_due = await _continue_restart(
        session, model, intent, instances, managed_draining
    )
    if restart_due is not None:
        return restart_due
    if managed_draining:
        if any(
            instance.group_id for instance in managed_draining
        ) and await model_members_stale(session, model, instances):
            due = [
                instance
                for instance in managed_draining
                if _next_drain_due([instance]) == 0
            ]
            if due:
                await ModelService(session).stop_instances(model, due)
            return _next_drain_due(managed_draining)
        if await _reap_managed_instances(session, managed_draining):
            return 0
        if not await _lock_replica_sync_intent(session, model, intent):
            return 0

    if model.roles:
        due = await _sync_replicas_per_role(session, model)
        return await _with_sleepers_due(session, model, model_id, due)

    # Turning disaggregation off leaves the group's members behind, and they
    # cannot simply be handed to the role-less rule. Two reasons, and either
    # alone would be enough: that rule ranks every instance in one comparison,
    # which an eight-card prefill and a cpu_only router cannot share, so it
    # would pick a plausible-looking wrong victim; and the gateway filter keys
    # on `model.roles`, so the moment roles are gone every leftover member
    # becomes a registered upstream — and a request balanced onto a former
    # prefill returns after one token, with a 200.
    #
    # So the group is retired first and the plain replicas are built on the
    # next pass. Two passes rather than one because the deletion has to be
    # settled before anything counts what is left.
    orphans = [
        instance
        for instance in await ModelInstance.all_by_field(session, "model_id", model.id)
        if instance.role
    ]
    if orphans:
        logger.info(
            f"Model {model.name} no longer declares roles; retiring "
            f"{len(orphans)} group member(s) before rebuilding plain replicas"
        )
        await _release_and_delete(session, orphans)
        return None

    due = await _sync_replicas_legacy(session, model)
    return await _with_sleepers_due(session, model, model_id, due)


async def _continue_restart(
    session: AsyncSession,
    model: Model,
    intent: dict,
    instances: List[ModelInstance],
    managed_draining: List[ModelInstance],
) -> Optional[float]:
    """Take a restart one step further; returns like `sync_replicas`.

    None when the deployment is not restarting behind a stop barrier.
    """
    if model.restarting_since is None or not (
        managed_draining
        # An older save may have marked ordinary members for drain.
        or (
            model.pd_revision_state is not None
            and instances
            and all(instance.draining_since is not None for instance in instances)
        )
    ):
        return None
    if any(
        instance.draining_since is None
        or (
            get_model_instance_workloads(instance) is not None
            and not instance.distributed_servers.stop_requested
            and not model_instance_workloads_stopped(instance)
        )
        for instance in instances
    ):
        await ModelService(session).stop_instances(model, instances)
        if not await _lock_replica_sync_intent(session, model, intent):
            return 0
    if all(
        model_instance_workloads_stopped(instance)
        for instance in instances
        if has_model_instance_stop_barrier(instance)
    ):
        deleted = await _release_and_delete(
            session, instances, require_all_stopped=True
        )
        return 0 if len(deleted) == len(instances) else 5
    # Worker reports normally wake the controller. Periodically read
    # the barrier again so a missed event cannot strand a restart.
    return 5


async def _reap_managed_instances(
    session: AsyncSession, draining: List[ModelInstance]
) -> bool:
    """Release elapsed drains, retaining rows until all workloads confirm stopping."""
    now = datetime.now(timezone.utc)
    due = []
    for instance in draining:
        if not requires_model_instance_stop_barrier(
            instance
        ) or model_instance_workloads_stopped(instance):
            due.append(instance)
            continue
        if instance.distributed_servers.stop_requested:
            continue
        since = instance.draining_since
        if since is None:
            continue
        if since.tzinfo is None:
            since = since.replace(tzinfo=timezone.utc)
        if (now - since).total_seconds() >= max(0, envs.SCHEDULER_DRAIN_WINDOW_SECONDS):
            due.append(instance)
    if not due:
        return False
    return bool(await _release_and_delete(session, due))


async def _sync_replicas_legacy(session: AsyncSession, model: Model) -> Optional[float]:
    """Converge ordinary replicas with event-driven task cleanup.

    Every instance that is not draining fills one place, whatever its state. A
    failed one is being retried where it is and an unreachable one may still
    come back, so replacing either would add an instance on every pass that
    finds it unhealthy. A draining one never returns to service and fills none.

    Places of replicas that made room for another deployment are not filled
    until they are released (see `displaced_replicas`).
    """
    from gpustack.scheduler.evaluator import ordinary_replica_launch

    intent = _replica_sync_intent(model)
    instances = await ModelInstance.all_by_field(session, "model_id", model.id)
    supply = sum(fills_place(instance) for instance in instances)
    wanted = max(0, model.replicas - _displaced(model))
    woken = await _wake_for(session, model, intent, instances, wanted - supply)
    if woken is None:
        return 0
    supply += woken
    if supply < wanted:
        launch = await ordinary_replica_launch(session, model, cached=True)
        managed = (
            launch.family == BackendEnum.VLLM
            and not manual_dp_enabled(model.env)
            and vllm_lb_mode(model.backend_parameters)
            in ("external", "multi_port_external", "hybrid")
        ) or (launch.plan is not None and launch.plan.router is not None)
        for _ in range(wanted - supply):
            if not await _lock_replica_sync_intent(session, model, intent):
                return 0
            instance = ModelInstanceCreate(
                name=bounded_instance_name(model.name),
                model_id=model.id,
                model_name=model.name,
                source=model.source,
                huggingface_repo_id=model.huggingface_repo_id,
                huggingface_filename=model.huggingface_filename,
                model_scope_model_id=model.model_scope_model_id,
                model_scope_file_path=model.model_scope_file_path,
                local_path=model.local_path,
                state=(
                    ModelInstanceStateEnum.ERROR
                    if launch.error
                    else ModelInstanceStateEnum.PENDING
                ),
                state_message=launch.error,
                cluster_id=model.cluster_id,
                # Inherit the parent Model's tenant binding — the schema
                # default of platform_principal_id() would otherwise
                # land instances of a non-Default-Org Model in Default.
                owner_principal_id=model.owner_principal_id,
                draft_model_source=await get_draft_model_source(session, model),
                backend=get_backend(model),
                backend_version=model.backend_version,
            )

            if managed or launch.plan is not None:
                instance.distributed_servers = DistributedServers(
                    workloads=[] if managed else None,
                    sglang_routing_plan=launch.plan,
                )
            if managed:
                instance.spec_digest = await model_spec_digest(session, model)

            created = await ModelInstanceService(session).create(instance)
            await _record_launch_spec(session, model, [created])
            logger.debug(f"Created model instance for model {model.name}")

    elif supply > model.replicas and model.autoscaling_policy is not None:
        if not await _drain_surplus_replicas(session, model, intent):
            return 0

    elif supply > model.replicas:
        # Get instances for update lock, to avoid race condition with scheduler
        instances = await ModelInstance.all_by_field(
            session, "model_id", model.id, for_update=True
        )
        keep = [instance for instance in instances if instance.draining_since is None]
        candidates = await find_scale_down_candidates(keep, model)

        scale_down_count = len(keep) - model.replicas
        if scale_down_count > 0:
            scale_down_instances = []
            for candidate in candidates[:scale_down_count]:
                scale_down_instances.append(candidate.model_instance)

            scale_down_instance_names = await ModelInstanceService(
                session
            ).batch_delete(scale_down_instances)
            if scale_down_instance_names:
                logger.debug(f"Deleted model instances: {scale_down_instance_names}")

    return await _advance_replica_drains(session, model, intent)


# Spec fields that must NOT enter a generation's digest. Everything else on
# `ModelSpecBase` does, and that direction is deliberate: a field added later
# joins the digest by default, which errs toward restarting a group that did
# not need it rather than toward pairing two generations that must not meet.
# A wrong restart is visible and costs a reload; a cross-generation pair is
# silent and returns wrong answers (F7 3.3 — `max_model_len` mismatched across
# P and D handshakes fine, transfers fine, and only a long prompt reveals it,
# after prefill has already been paid for).
# Distinguishes "no override" from "override with None", which is exactly the
# case that matters here: an unset `backend_version` is a real spec value.
_UNSET = "\x00unset"

_DIGEST_EXCLUDED_SPEC_FIELDS = frozenset(
    {
        # Descriptive. Renaming the description must not restart a group.
        "description",
        "meta",
        "categories",
        # Counts, not shape. Convergence below handles them per role, and
        # folding them in would make scaling 1P1D to 2P1D a full-group
        # restart — exactly what per-role convergence exists to avoid.
        "replicas",
        "ready_replicas",
        "scaling_schedule",
        "autoscaling_policy",
        "resource_pool_id",
        # Supervisor behaviour and routing, not container shape.
        "restart_on_error",
        "generic_proxy",
        # Mounted at run time against a running engine.
        "lora_list",
        # Placement preference for the *next* scheduling decision, not
        # container shape. Folding it in would make tightening gather a
        # full-group restart that relocates nothing — the members already
        # hold their workers, and nothing re-places a running group. The
        # deployment form says so in as many words ("only affects later
        # scheduling; running groups are not moved"), and a digest bump would
        # make that sentence a lie.
        "gather",
        "scheduler_validation",
        # The rest of the placement preferences, excluded for the same reason
        # as `gather` and confirmed the same way: not one of them is read
        # anywhere under `gpustack/worker/`. They choose which worker the NEXT
        # member lands on -- a label filter, a scorer's strategy, a pin, an
        # admission gate -- and nothing re-places a member that is already
        # holding its cards. `gpu_selector` in particular never reaches a
        # container: what the engine is given comes from the instance's own
        # `gpu_indexes`, decided once when the member was placed, and editing
        # the model's selector does not rewrite it.
        #
        # `gpu_type_selector` is deliberately NOT here, and is the one that
        # looks like it belongs. It becomes the workload's resource keys --
        # whole card, sliced percentage, MIG profile -- so changing it while a
        # member runs leaves that member asking for the old ones.
        "placement_strategy",
        "worker_selector",
        "gpu_selector",
        "distributable",
        "distributed_inference_across_workers",
        # Whether the gateway translates `/v1/messages` or forwards it. A
        # statement about the server, as its own field says; the container is
        # byte-for-byte the same either way.
        "native_anthropic_api",
    }
)

# Three of those exclusions carry a second reason worth stating on its own:
# `distributable`, `distributed_inference_across_workers` and
# `gpu_selector.gpus_per_replica` are written by the SERVER, not by the user
# (`scheduler.py` sets each once it has worked the value out). In the digest
# they made a group go stale with nobody having edited anything, and the
# restart that clears the warning only confirms the value the platform had
# already chosen -- the shape `model_members_stale` warns about, where a false
# reading is indistinguishable from a true one because acting on it appears
# to work. `backend_version` has an explicit exemption for exactly this; these
# had none.


# A role can override the placement preferences too, and a preference is no
# more part of the container's shape for naming a role than for naming a
# model. `gpu_type_selector` stays for the same reason it stays above: a role
# picks its own pool with it, and the pool is in the workload's resource keys.
_ROLE_DIGEST_EXCLUDED_FIELDS = frozenset(
    {"replicas", "worker_selector", "gpu_selector", "scheduler_validation"}
)


def _role_digest_payload(role: RoleSpec) -> Dict[str, Any]:
    """A role's contribution to the digest, minus what does not shape it.

    `replicas` for the reason it is excluded at the model level: a role's
    count is what per-role convergence adjusts, so folding it in would turn
    every scale into a generation change. The selectors for the reason
    `gather` is excluded: they decide where the next member goes, and no
    member already placed is moved by editing one.
    """
    payload = role.model_dump(mode="json", exclude_none=True)
    for field in _ROLE_DIGEST_EXCLUDED_FIELDS:
        payload.pop(field, None)
    return payload


async def _instance_type_snapshots(
    session: AsyncSession, model: Model
) -> Dict[str, Optional[str]]:
    """The InstanceType identity snapshot behind every type name the model
    selects, keyed by name.

    A `gpu_type_selector` records only the type's *name*,
    while the catalog behind that name is versioned by retire-and-insert — so
    two members admitted at different moments can resolve one name to
    different card specs. Without this in the digest that drift is invisible:
    the group looks like one generation and is two.

    An unresolvable name maps to None rather than being dropped, so "the type
    is gone" is itself a digest input.
    """
    names = set()
    for role in model.roles or []:
        selector = role.gpu_type_selector or model.gpu_type_selector
        if selector is not None and selector.type:
            names.add(selector.type)
    if not names and model.gpu_type_selector and model.gpu_type_selector.type:
        names.add(model.gpu_type_selector.type)

    snapshots: Dict[str, Optional[str]] = {}
    for name in sorted(names):
        matched = await GPUInstanceType.all_by_fields(
            session,
            fields={
                "cluster_id": model.cluster_id,
                "deleted_at": None,
                "name": name,
            },
        )
        snapshots[name] = matched[0].snapshot if matched else None
    return snapshots


async def model_spec_digest(
    session: AsyncSession,
    model: Model,
    backend_version: Optional[str] = _UNSET,
) -> str:
    """The generation identity of `model`'s deployment shape.

    Shaped after `GPUInstanceType.compute_snapshot`: a content
    hash over the definitional spec with the mutable description fields
    excluded, so an unchanged spec keeps its digest across restarts and a
    changed one produces a new generation.

    `backend_version` substitutes for the model's own, and exists for one
    caller: asking whether a *particular member* is out of date with the spec.
    See `model_members_stale`.

    **One answer per reconcile pass, and that is a correctness property
    rather than a saving.** A Model event runs `sync_replicas` and
    `sync_model_status` inside one session, so the digest is computed twice
    against a catalog a *different* task may retire-and-insert into between
    them: `_sync_replicas_per_role` stamps a new member with what it computed,
    `model_members_stale` then compares against what it computed, and a member
    created moments earlier reads as out of date with the spec it was built
    from. Memoising on the session makes the two the same value by
    construction, because the session is exactly one pass.

    The memo deliberately dies with the pass. What `_instance_type_snapshots`
    exists to catch is drift *between* passes -- two members admitted at
    different moments resolving one type name to different cards -- and a
    cache outliving the pass would hide precisely that. `updated_at` is in
    the key so a model rewritten mid-pass recomputes; it can only cost an
    extra computation, never return a stale one.
    """
    current, _ = await _spec_digests(session, model, backend_version)
    return current


async def matches_model_spec(
    session: AsyncSession,
    model: Model,
    recorded: Optional[str],
    backend_version: Optional[str] = _UNSET,
) -> bool:
    """Whether `recorded` is a digest of what `model` starts now.

    Use this rather than comparing with `model_spec_digest`. Digests recorded by
    Servers that told a feature that is off from one that is not set stay on
    running members, and none of those members needs a restart for it.
    """
    current, former = await _spec_digests(session, model, backend_version)
    return recorded == current or recorded in former


async def _spec_digests(
    session: AsyncSession, model: Model, backend_version: Optional[str]
) -> Tuple[str, FrozenSet[str]]:
    """The digest of `model`, and those it may have been recorded under."""
    memo: Dict[Any, Tuple[str, FrozenSet[str]]] = session.info.setdefault(
        "model_spec_digests", {}
    )
    memo_key = (model.id, model.updated_at, backend_version)
    cached = memo.get(memo_key)
    if cached is not None:
        return cached

    written = await _spec_payload(session, model, backend_version)
    payload = {**written, **_switched_payload(written)}
    current = _payload_digest(payload)
    former = {
        _payload_digest({**written, "roles": roles, **dict(zip(SWITCHED_FIELDS, own))})
        for roles in (written["roles"], payload["roles"])
        for own in product(
            *(
                (written[field], payload[field], *_former_spellings(field, payload))
                for field in SWITCHED_FIELDS
            )
        )
    }
    memo[memo_key] = current, frozenset(former - {current})
    return memo[memo_key]


# How a deployment form writes a feature nobody has touched. A digest cannot be
# read back, so members recorded with these are recognized by trying them.
_UNTOUCHED_SPELLINGS: Dict[str, Tuple[Dict[str, Any], ...]] = {
    "extended_kv_cache": ({"enabled": False, "mode": "local", "ram_ratio": 1.2},),
    "speculative_config": (
        {"enabled": False},
        {
            "enabled": False,
            "num_draft_tokens": 4,
            "ngram_min_match_length": 1,
            "ngram_max_match_length": 10,
        },
    ),
}


def _former_spellings(
    field: str, payload: Mapping[str, Any]
) -> Tuple[Dict[str, Any], ...]:
    return _UNTOUCHED_SPELLINGS[field] if payload[field] is None else ()


def _switched_payload(written: Mapping[str, Any]) -> Dict[str, Any]:
    """The part of a digest's payload that depends on features with a switch.

    Equal for every way to write the same engine. What is not set stays out of
    a role and None in the deployment, as in digests recorded without this.
    """
    roles = []
    for role in written["roles"] or []:
        role = dict(role)
        for field in SWITCHED_FIELDS:
            own = switched_role_settings(field, role.pop(field, None), written[field])
            if own is not None:
                role[field] = own
        roles.append(role)
    return {
        "roles": roles or None,
        **{
            field: switched_settings(field, written[field]) for field in SWITCHED_FIELDS
        },
    }


def _payload_digest(payload: Mapping[str, Any]) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return f"sha1:{hashlib.sha1(blob.encode('utf-8')).hexdigest()}"


async def _spec_payload(
    session: AsyncSession, model: Model, backend_version: Optional[str]
) -> Dict[str, Any]:
    """What a digest is made of, with every value as it is written."""
    payload: Dict[str, Any] = {}
    independent_backends = bool(model.roles) and all(
        role.backend for role in model.roles
    )
    for field in ModelSpecBase.model_fields:
        if field in _DIGEST_EXCLUDED_SPEC_FIELDS:
            continue
        if independent_backends and field in ROLE_BACKEND_FIELDS:
            continue
        value = getattr(model, field, None)
        if field == "request_priority_mode" and value in (
            None,
            RequestPriorityModeEnum.OFF,
        ):
            # v2.4 added the mode, default OFF. A deployment left on OFF is
            # what every pre-v2.4 model is, so the field is left out there
            # to keep its spec_digest identical on upgrade. Any other value
            # reaches the engine's command -- the worker starts it on
            # priority scheduling -- and belongs in the digest.
            continue
        if field == "volume_mounts" and not value:
            # Empty mounts leave the deployment digest unchanged on upgrade.
            continue
        if field == "backend_version" and backend_version is not _UNSET:
            value = backend_version
        if field == "roles":
            value = [_role_digest_payload(role) for role in (value or [])] or None
        elif isinstance(value, BaseModel):
            value = value.model_dump(mode="json", exclude_none=True)
            if field == "disaggregation" and not value.get("features"):
                # v2.4 added `features: []` on DisaggregationSpec; omit the empty
                # default so v2.3.1 PD models keep an identical spec_digest on upgrade.
                value.pop("features", None)
        elif isinstance(value, list):
            value = [
                (
                    item.model_dump(mode="json", exclude_none=True)
                    if isinstance(item, BaseModel)
                    else item
                )
                for item in value
            ]
        payload[field] = value

    payload["_instance_types"] = await _instance_type_snapshots(session, model)
    return payload


async def model_members_stale(
    session: AsyncSession,
    model: Model,
    instances: Sequence[ModelInstance],
) -> Optional[bool]:
    """Whether any member's recorded spec predates the model configuration.

    None where nothing can be said: a member created before `spec_digest`
    existed carries None, and reading that as "differs" would mark every
    pre-upgrade model stale on the first pass after an upgrade.

    One exemption, and it is not a loophole -- it is the difference between
    a config change and a record of what is already running.

    The case it exists for is a model deployed with no version pinned. During
    startup, the worker resolves the engine image's version and writes it
    back to the Model. That write is deliberate: without it a later replica
    resolves its own, newer build and the group goes heterogeneous. But
    `backend_version` is in the digest -- also correctly, since a different
    engine build needs a new container -- so the digest changes and every
    running member reads as stale seconds after it started, with nobody having
    edited anything. Without the exemption the banner would tell the user to
    restart a group in order to adopt a value read off that very group, and
    restarting does clear it, so the advice appears to work and the reading is
    never questioned.

    So a member is excused when both hold:

    - its stamp matches the spec with `backend_version` unset. Not a guess at
      the old value -- the write-back only fires when the field was falsy, so
      unset is precisely what the member was stamped against.
    - the version now recorded is the one the member is actually running,
      or the member belongs to a group or managed deployment and is starting
      or retrying without a recorded version. Image resolution happens after
      STARTING, so these members can still adopt the pinned version. Pinning 0.5.14 onto a group
      running 0.5.15 still needs a restart. Running or unreachable members with
      unknown versions stay stale because their active build is unverified.

    The stamps are deliberately *not* rewritten to match. `group_id` is derived
    from the digest and is what the router matches its peers on, so re-stamping
    would rename a running group's generation underneath it.

    Args:
        session: The current read or reconciliation session.
        model: The deployment's current configuration.
        instances: The deployment's current instance records to compare.

    Returns:
        True if a stamped member differs from the current configuration, False
        if all stamped members match, or None if no member has a stamp.
    """
    stale = await bound_members_stale(session, model, instances)
    if stale is not None:
        return stale

    digested = [i for i in instances if i.spec_digest]
    if not digested:
        return None

    recorded = model.backend_version

    async def is_current(instance: ModelInstance) -> bool:
        if await matches_model_spec(session, model, instance.spec_digest):
            return True
        if recorded is None or not await matches_model_spec(
            session, model, instance.spec_digest, backend_version=None
        ):
            return False
        if instance.backend_version is not None:
            return instance.backend_version == recorded
        # Image resolution can still be pending in STARTING or after a failed
        # attempt. The unpinned digest proves that every other configuration
        # field matches, so these members can start or retry the pinned build.
        return bool(
            instance.group_id or get_model_instance_workloads(instance) is not None
        ) and instance.state in (
            ModelInstanceStateEnum.PENDING,
            ModelInstanceStateEnum.ANALYZING,
            ModelInstanceStateEnum.SCHEDULED,
            ModelInstanceStateEnum.INITIALIZING,
            ModelInstanceStateEnum.DOWNLOADING,
            ModelInstanceStateEnum.STARTING,
            ModelInstanceStateEnum.ERROR,
        )

    for instance in digested:
        if not await is_current(instance):
            return True
    return False


def _generation_group_id(model: Model, digest: str) -> str:
    """One `group_id` is one generation, and a generation is one digest.

    Scoped by model id so the value is unique fleet-wide: `group_id` is what
    the router matches its peers on, and two models that happen to share a
    spec must not be able to resolve each other's members.
    """
    revision_state = model.pd_revision_state
    if revision_state is not None and revision_state.execution_id:
        return f"{model.id}-{revision_state.execution_id}"
    return f"{model.id}-{digest.split(':')[-1][:16]}"


def _gpu_roles(model: Model) -> List[RoleSpec]:
    """Every role that occupies accelerators — that is, everything but the
    router.

    This is the set that forms atomically and the set Kueue's
    `pod-group-total-count` counts: a 4P4D is 8, not 9.
    """
    from gpustack.schemas.models import role_takes_no_accelerator

    return [
        role
        for role in (model.roles or [])
        if not role_takes_no_accelerator(model, role.name)
    ]


def _role_dependencies(model: Model, role: RoleSpec) -> List[str]:
    """Roles that must have a ready member before `role` may be created.

    An explicit `dependencies` wins. Absent one, the router depends on every
    GPU role — and that default is load-bearing rather than a convenience:
    the router's command line is rendered from its peers' `ip:port`, ports are
    assigned worker-side at start, so a router created alongside its peers has
    nothing to render (F4 3.6, F3 3.4 ④). Creating it early does not merely
    produce a slower start, it produces a router pointed at nothing.
    """
    if role.dependencies is not None:
        return list(role.dependencies)
    if role.name == RoleNameEnum.ROUTER.value:
        return [gpu_role.name for gpu_role in _gpu_roles(model)]
    return []


def _dependencies_ready(
    model: Model, role: RoleSpec, members: List[ModelInstance]
) -> bool:
    """Whether every role `role` depends on has at least one RUNNING member.

    RUNNING rather than merely created, because what the dependent needs is
    the *address*, and an instance only has one once its worker has assigned
    ports and started it.
    """
    required = _role_dependencies(model, role)
    if not required:
        return True
    running = {
        member.role
        for member in members
        if member.state == ModelInstanceStateEnum.RUNNING
        and member.role
        and member.draining_since is None
    }
    return all(name in running for name in required)


async def _build_instance_create(
    session: AsyncSession,
    model: Model,
    role: RoleSpec,
    group_id: str,
    digest: str,
    *,
    backend_families: Optional[Mapping[str, str]] = None,
    pd_revision_id: Optional[int] = None,
) -> ModelInstanceCreate:
    """One member row of `role` in the generation `group_id`.

    Everything outside the four PD columns is what `_sync_replicas_legacy`
    builds, deliberately: a role's overrides are applied by the read-path
    projection (`role_effective_model`), never written here, so that one
    intent keeps one source of truth.

    The exception is a column whose value is a *decision made once, at
    creation*, and which the read path therefore cannot revisit — `backend`,
    which picks the image, and `draft_model_source`, which picks the weights to
    download. Those are resolved against the role-effective model here because
    there is nowhere later to do it.
    """
    # Everything decided from a per-role override is decided from this, not
    # from `model`. Projecting only some of the overrides is what admits a
    # group that configures a draft model on decode alone: the engine argument
    # names the draft model while no draft weights reach the machine. MTP hides
    # that — its head travels inside the main weights — so only an eagle3 or an
    # external draft model shows it.
    effective = role_effective_model(model, role.name)
    if model.disaggregation is not None and role.name in ("prefill", "decode"):
        from gpustack.validation.pd.roles import validate_external_pd_membership

        validate_external_pd_membership(
            model.disaggregation.mode.value,
            get_backend_family(model, backend_families, role),
            effective.backend_parameters,
        )
    return ModelInstanceCreate(
        name=bounded_instance_name(model.name, role.name),
        model_id=model.id,
        model_name=model.name,
        source=model.source,
        huggingface_repo_id=model.huggingface_repo_id,
        huggingface_filename=model.huggingface_filename,
        model_scope_model_id=model.model_scope_model_id,
        model_scope_file_path=model.model_scope_file_path,
        local_path=model.local_path,
        state=ModelInstanceStateEnum.PENDING,
        cluster_id=model.cluster_id,
        owner_principal_id=model.owner_principal_id,
        draft_model_source=await get_draft_model_source(session, effective),
        # The backend is a per-role override, so it is resolved against the
        # role-effective model rather than the Model — a `custom` group may
        # legitimately mix engines.
        backend=get_backend(effective),
        backend_version=effective.backend_version,
        role=role.name,
        group_id=group_id,
        spec_digest=digest,
        pd_revision_id=pd_revision_id,
        distributed_servers=(
            DistributedServers(workloads=[])
            if model.disaggregation is not None
            and role.name in ("prefill", "decode")
            and get_backend_family(model, backend_families, role) == BackendEnum.VLLM
            and vllm_lb_mode(effective.backend_parameters)
            in ("external", "multi_port_external", "hybrid")
            else None
        ),
    )


async def _release_and_delete(
    session: AsyncSession,
    instances: List[ModelInstance],
    *,
    require_all_stopped: bool = False,
) -> List[str]:
    """The single exit for every member deletion — scale-down, generation
    teardown and full teardown all pass through here.

    The Kueue finalizer is NOT yet applied here. Deleting a member of an
    admitted pod-group without marking `kueue.x-k8s.io/retriable-in-group:
    "false"` leaves the Pod in Terminating and the Workload holding its quota.
    That marking belongs to the k8s deployment path, which has no PD wiring
    yet; collecting the deletions behind one function now is what makes adding
    it a one-place change rather than three.
    """
    if not instances:
        return []
    service = ModelInstanceService(session)
    names = (
        await service.batch_delete(instances, require_all_stopped=True)
        if require_all_stopped
        else await service.batch_delete(instances)
    )
    if names:
        # INFO because this is the other half of the `Formed group` line. A
        # group that loses every member re-forms from scratch, and the solver
        # is free to answer somewhere else -- so a group can move machines
        # with nothing on the model row to show for it. Neither `stale` nor a
        # degradation can carry that: one follows the spec digest, which did
        # not change, and the other reads current state, which looks correct
        # once the rebuild lands. The two log lines are the whole account
        # there is, and they are only an account if both are visible.
        logger.info(f"Deleted model instances: {names}")
    return names


async def _refresh_static_routers(
    session, model, generation, spec_moved, create_routers=None
) -> Optional[float]:
    """Replace static routers from the serialized per-model replica pass.

    Args:
        create_routers: Creates the given number of routers of the group with
            the given startup peers. Given when the deployment lets a router
            be replaced while it serves (see `hands_over_routers`).

    Returns:
        Seconds until a replacement needs another look, None when none does.
    """
    from gpustack.schemas.pd_modes import PDRouterMembershipUpdateEnum
    from gpustack.server.pd.router_membership import (
        expected_router_peers,
        membership_policy,
        recorded_router_peers,
        router_refresh_ready,
        tracks_startup_encoder,
    )

    if spec_moved:
        return
    if membership_policy(model) != PDRouterMembershipUpdateEnum.RESTART:
        return
    routers = pd_membership.router_instances(generation)
    if not routers and (create_routers is None or not generation):
        return
    include_encoder = tracks_startup_encoder(model)
    snapshot = await expected_router_peers(
        session,
        model,
        generation,
        generation[0].group_id,
        include_encoder=include_encoder,
    )
    changed = []
    for router in routers:
        previous = recorded_router_peers(router, include_encoder=include_encoder)
        if previous != snapshot and router_refresh_ready(
            model, snapshot, previous, include_encoder=include_encoder
        ):
            changed.append(router)
    if create_routers is not None:
        return await _hand_over_routers(
            session, model, generation, changed, snapshot, create_routers
        )
    if changed:
        logger.info(
            f"Rebuilding {len(changed)} router(s) of model {model.name} "
            "to refresh startup peer and bootstrap metadata"
        )
        await _release_and_delete(session, changed)


async def _form_model_group(
    session: AsyncSession,
    model: Model,
    group_id: str,
    digest: str,
    *,
    backend_families: Optional[Mapping[str, str]] = None,
    pd_revision_id: Optional[int] = None,
    roles: Optional[List[RoleSpec]] = None,
) -> None:
    """Create the initial GPU roles together while the caller holds the parent lock."""
    pending = []
    binding = {"pd_revision_id": pd_revision_id} if pd_revision_id is not None else {}
    for role in _gpu_roles(model) if roles is None else roles:
        for _ in range(role.replicas):
            pending.append(
                await _build_instance_create(
                    session,
                    model,
                    role,
                    group_id,
                    digest,
                    backend_families=backend_families,
                    **binding,
                )
            )
    if not pending:
        return
    created = await ModelInstanceService(session).batch_create(pending)
    await _record_launch_spec(session, model, created)
    # INFO rather than debug: a group forming is how a group also
    # re-forms. Nothing on the model row records that its members were
    # torn down and rebuilt elsewhere — not `stale`, which follows the
    # spec digest, and not a degradation, which reads current state —
    # so when an operator asks why a running group moved machines,
    # this line is the only first-hand evidence there is.
    logger.info(
        f"Formed group {group_id} for model {model.name} "
        f"with {len(pending)} members"
    )


def _forming_group_roles(
    model: Model, generation: Sequence[ModelInstance]
) -> Optional[List[RoleSpec]]:
    companion = next(
        (role for role in model.roles if role.name == "kv-conductor"), None
    )
    if not generation:
        return [companion] if companion is not None else _gpu_roles(model)
    if companion is None or any(member.role != companion.name for member in generation):
        return None
    gpu_roles = _gpu_roles(model)
    if all(_dependencies_ready(model, role, generation) for role in gpu_roles):
        return gpu_roles
    return None


def _select_active_generation(
    model: Model, instances: List[ModelInstance], digest: str
) -> tuple[str, List[ModelInstance], str]:
    members = [i for i in instances if i.group_id]
    if not members:
        return _generation_group_id(model, digest), [], digest
    group_id = max(
        {i.group_id for i in members},
        key=lambda gid: (
            len([i for i in members if i.group_id == gid]),
            max(i.created_at for i in members if i.group_id == gid),
        ),
    )
    generation = [i for i in members if i.group_id == group_id]
    generation_digest = next(
        (i.spec_digest for i in generation if i.spec_digest), digest
    )
    return group_id, generation, generation_digest


async def _load_replica_sync_execution_model(
    session: AsyncSession, model: Model, generation: List[ModelInstance]
):
    try:
        revision_id = execution_revision_id(model, generation)
        runtime_model = await load_pd_execution_model(session, model, revision_id)
    except ConflictException as exc:
        logger.warning(
            "Skipping replica sync for model %s (%s): %s",
            model.name,
            model.id,
            exc.message,
        )
        return None
    binding = {"pd_revision_id": revision_id} if revision_id is not None else {}
    return revision_id, runtime_model, binding


async def _ensure_group_formed(
    session: AsyncSession,
    model: Model,
    runtime_model,
    group_id: str,
    generation: List[ModelInstance],
    generation_digest: str,
    intent,
    backend_families: Dict[str, str],
    binding: Dict[str, Any],
) -> Optional[List[ModelInstance]]:
    forming = _forming_group_roles(runtime_model, generation)
    if forming is None:
        return generation
    await _form_model_group(
        session,
        runtime_model,
        group_id,
        generation_digest,
        backend_families=backend_families,
        roles=forming,
        **binding,
    )
    if not await _lock_replica_sync_intent(session, model, intent):
        return None
    generation = await ModelInstance.all_by_field(session, "model_id", model.id)
    return [i for i in generation if i.group_id == group_id]


async def _sync_replicas_per_role(
    session: AsyncSession, model: Model
) -> Optional[float]:
    """Converge a role-bearing model, one role at a time.

    Per role rather than per group because the group is not the unit of
    change: turning a 1P1D into a 2P1D under group semantics would mean
    deleting the group and recreating it — a full outage to add one prefill.

    Returns the seconds until the earliest drain window closes, or None when
    nothing is draining. The caller uses it to book the pass that reaps them:
    see `_next_drain_due`.
    """
    intent = _replica_sync_intent(model)
    instances = await ModelInstance.all_by_field(session, "model_id", model.id)

    if model.replicas == 0:
        # `Model.replicas` is a deployment switch for a role-bearing model,
        # so zero means the whole group is parked, not "zero of each role".
        await _release_and_delete(session, instances)
        return None

    digest = await model_spec_digest(session, model)

    # Turning disaggregation ON leaves the previous single-role deployment's
    # instances behind, and they cannot join a generation: they carry no role,
    # so nothing counts them toward any role's tally, and the gateway filter —
    # which registers only a group's router — has already stopped routing to
    # them. What is left is a member of nothing that still holds its GPUs, and
    # holding them is not passive: it is what keeps the new group's decode
    # from being schedulable. Observed exactly that way on a two-card host.
    #
    # Retired in the same pass rather than left for an explicit restart,
    # because enabling disaggregation is the most complete generation change
    # there is — the deployment's shape, not its parameters — and the new
    # generation is already being formed below.
    orphans = [i for i in instances if not i.group_id]
    if orphans:
        logger.info(
            f"Model {model.name} now declares roles; retiring "
            f"{len(orphans)} instance(s) that predate the group"
        )
        await _release_and_delete(session, orphans)
        if not await _lock_replica_sync_intent(session, model, intent):
            return 0
        if any(
            get_model_instance_workloads(instance) is not None for instance in orphans
        ):
            return _next_drain_due(orphans)
        instances = [i for i in instances if i.group_id]

    # The live members define the current generation, not the model's present
    # digest. A spec edit makes the running members stale; it does not by
    # itself retire them — F7 3.3 requires the switch to be an explicit
    # all-stop-then-all-start, because restarting members one at a time is
    # precisely how a cross-generation pair is produced. So new members join
    # the generation their peers are already in.
    group_id, generation, generation_digest = _select_active_generation(
        model, instances, digest
    )

    resolved = await _load_replica_sync_execution_model(session, model, generation)
    if resolved is None:
        return None
    revision_id, runtime_model, binding = resolved
    backend_families = await load_model_backend_families(
        session, runtime_model, getattr(model, "owner_principal_id", None)
    )

    generation = await _ensure_group_formed(
        session,
        model,
        runtime_model,
        group_id,
        generation,
        generation_digest,
        intent,
        backend_families,
        binding,
    )
    if generation is None:
        return 0

    # Before the per-role arithmetic, not after: a member whose window has
    # passed is gone as far as the ratio is concerned, and leaving it in the
    # count for one more pass would make the role look satisfied and stop the
    # replacement that a re-scale-up is waiting for.
    generation = await _reap_fixed_drains(session, model, generation)

    # A generation the spec has moved past gets no new members.
    #
    # `spec_digest` labels a member with the generation it belongs to; it does
    # not preserve what that generation was built from. Every field of a
    # replacement comes off the CURRENT model row -- see
    # `_build_instance_create` -- and the worker reads the live row again when
    # it starts the container, so a member created now runs the edited spec
    # whatever digest it is stamped with. Filling a gap here would therefore
    # produce the one thing this whole mechanism exists to prevent: a prefill
    # and a decode on opposite sides of an edit, which pair, transfer, and
    # fail only on the prompt long enough to reach the setting they disagree
    # about. F7 3.3 asks for the switch to be all-stop-then-all-start; a group
    # that lost a member mid-edit waits for that restart rather than healing
    # itself across the seam.
    #
    # Nothing new needs saying for it to be visible: every surviving member
    # carries the older digest, so `stale` is already true, and a role left
    # short raises `ratio_unmet` on its own. "Config changed" beside "not at
    # full count" is the state, and the restart the first asks for is what
    # clears both.
    #
    # It also holds back a router that has not been created yet, which is the
    # same answer to the same question -- a router rendered from peers that
    # predate the edit is a cross-generation pairing like any other.
    # Use the same version write-back exemption as the model's stale marker:
    # recording the build the members already run does not change their spec.
    spec_moved = revision_id is None and bool(
        await model_members_stale(session, model, generation)
    )
    # The saved counts belong to the pending v2.4 plan. Keep the old unbound
    # members in rotation until an explicit stop or restart applies that plan.
    pending_bound_plan = (
        revision_id is None
        and bool(generation)
        and await pd_revision_status(session, model) is not None
    )

    # Its routers are replaced and reduced by `_hand_over_routers`.
    handing_over = hands_over_routers(model, runtime_model)
    for role in runtime_model.roles:
        have = [i for i in generation if i.role == role.name]
        wanted = max(0, role.replicas - _displaced(model, role.name))
        supply = await _role_supply(
            session,
            model,
            intent,
            have,
            generation,
            0 if spec_moved or pending_bound_plan else wanted,
            handing_over,
        )
        if supply is None:
            return 0
        have = [i for i in have if not is_resting(i)]
        if supply < wanted:
            if spec_moved or pending_bound_plan:
                logger.info(
                    "Waiting for a reviewed or applied plan before replacing %s "
                    "%s member(s) of model %s in group %s.",
                    wanted - supply,
                    role.name,
                    model.name,
                    group_id,
                )
                continue
            if not _dependencies_ready(runtime_model, role, generation):
                continue
            pending = [
                await _build_instance_create(
                    session,
                    runtime_model,
                    role,
                    group_id,
                    generation_digest,
                    backend_families=backend_families,
                    **binding,
                )
                for _ in range(wanted - supply)
            ]
            from gpustack.server.pd.router_membership import seed_router_peer_snapshots

            await seed_router_peer_snapshots(
                session, runtime_model, generation, group_id, pending
            )
            created = await ModelInstanceService(session).batch_create(pending)
            await _record_launch_spec(session, model, created)
            logger.debug(
                f"Created {len(pending)} {role.name} instance(s) for "
                f"model {model.name} in group {group_id}"
            )
        elif (
            len(have) > role.replicas
            and not pending_bound_plan
            and not (role.name == "router" and handing_over)
        ):
            if not await _remove_role_surplus(
                session,
                model,
                runtime_model,
                role,
                have,
                generation,
                intent=intent,
                bound=revision_id is not None,
            ):
                return 0

    if not await _lock_replica_sync_intent(session, model, intent):
        return 0

    handover_due = await _refresh_static_routers(
        session,
        runtime_model,
        generation,
        spec_moved or pending_bound_plan,
        (
            _router_creator(
                session,
                model,
                runtime_model,
                group_id,
                generation_digest,
                backend_families,
                binding,
            )
            if handing_over
            else None
        ),
    )
    drain_due = await _advance_replica_drains(
        session, model, intent, handing_over=handing_over
    )
    due = [seconds for seconds in (handover_due, drain_due) if seconds is not None]
    return min(due) if due else None


def _next_drain_due(instances: List[ModelInstance]) -> Optional[float]:
    """Seconds until the earliest drain window closes, or None if none is open.

    **Without this the drain has no second half.** `_reap_drained` runs off
    the reconcile loop, and this controller is purely event-driven — nothing
    ticks. A member marked for drain changes no field that `sync_model_status`
    publishes, so the mark itself produces no further Model event, and a
    deployment that has settled produces none either. The window would then
    expire against a pass that never comes: the member stays out of the
    router's registry, serving nothing, holding its accelerators, for as long
    as the deployment goes unedited.

    Released managed stops wait for Worker reports. An elapsed, unreleased
    drain books a pass so the Server can authorize physical stopping.
    Legacy deadlines are floored at zero, so a window that already elapsed
    (a server that was down through it) books an immediate pass instead of a
    negative delay the queue would read as "now, unconditionally".
    """
    now = datetime.now(timezone.utc)
    window = envs.SCHEDULER_DRAIN_WINDOW_SECONDS
    deadlines = []
    for instance in instances:
        since = instance.draining_since
        if since is None:
            continue
        if since.tzinfo is None:
            since = since.replace(tzinfo=timezone.utc)
        if has_model_instance_stop_barrier(instance) and (
            instance.distributed_servers.stop_requested
            or instance.distributed_servers.legacy_stop is not None
        ):
            continue
        remaining = window - (now - since).total_seconds()
        deadlines.append(max(0.0, remaining))
    return min(deadlines) if deadlines else None


async def _scale_down_role(
    session: AsyncSession,
    model: Model,
    role: RoleSpec,
    have: List[ModelInstance],
    generation: Sequence[ModelInstance],
    *,
    expected_intent: Optional[dict] = None,
):
    """Take this role's surplus members out of rotation.

    The excess is measured against the ROLE's count, not the model's. The
    pre-PD line was `len(candidates) - model.replicas`, which assumed
    `candidates` held every instance of the model; scoped to one role of a
    4P4D that arithmetic deletes eight instances in one pass.

    **Marks rather than deletes.** Deleting a prefill outright drops the KV
    blocks the decodes are still fetching, and the engine has no shutdown that
    waits for them. `_reap_drained` deletes it once the window has passed;
    until then the member is out of the router's registry and still running.

    `generation` is the whole group, not just this role: choosing which prefill
    to drop is a question about the decodes beside it, and this role's members
    cannot answer it (`PairingRetentionScorer`).
    """
    draining = [i for i in have if i.draining_since is not None]
    excess = len(have) - len(draining) - role.replicas
    if excess <= 0:
        # Already enough on their way out. Picking a second victim while the
        # first is still draining is how a burst of reconciles scales a role
        # to zero one window at a time — the surplus has been acted on, it
        # just has not finished.
        return True

    keep = [i for i in have if i.draining_since is None]
    candidates = await find_scale_down_candidates(keep, model, peers=generation)
    if not candidates:
        # `find_scale_down_candidates` returns [] on its internal exception,
        # so an empty result is indistinguishable from a scoring failure.
        # Not deleting is the fail-safe reading of that ambiguity.
        return True

    if not _soft_scale_down_enabled(model):
        await _release_and_delete(
            session, [c.model_instance for c in candidates[:excess]]
        )
        return True

    now = datetime.now(timezone.utc)
    intent = (
        expected_intent if expected_intent is not None else _replica_sync_intent(model)
    )
    for candidate in candidates[:excess]:
        if not await _lock_replica_sync_intent(session, model, intent):
            return False
        instance = candidate.model_instance
        instance.draining_since = now
        await instance.update(session)
        logger.info(
            f"Draining {instance.name} (role '{role.name}') of model "
            f"{model.name}; it leaves the router now and is deleted in "
            f"{envs.SCHEDULER_DRAIN_WINDOW_SECONDS}s"
        )
    return True


def _soft_scale_down_enabled(model: Model) -> bool:
    """Whether per-role scale-down opens a configured drain window."""
    return bool(model.roles) and envs.SCHEDULER_DRAIN_WINDOW_SECONDS > 0


async def _reap_drained(
    session: AsyncSession, instances: List[ModelInstance]
) -> List[ModelInstance]:
    """Delete legacy members whose drain window has passed; return the rest.

    Returns the survivors rather than the reaped so the caller can assign
    straight through. What it must not do is hand back a list still containing
    a deleted member: the per-role arithmetic that follows would count it,
    find the role satisfied, and skip creating the replacement a re-scale-up
    is waiting for.

    Runs off the reconcile loop rather than a timer: a timer would have to be
    re-armed on restart for every draining member, and the row already says
    when each window ends.
    """
    window = envs.SCHEDULER_DRAIN_WINDOW_SECONDS
    if window <= 0:
        return list(instances)
    now = datetime.now(timezone.utc)
    due = []
    for instance in instances:
        if has_model_instance_stop_barrier(instance):
            continue
        since = instance.draining_since
        if since is None:
            continue
        if since.tzinfo is None:
            # `UTCDateTime` puts the zone back on the way out, so this is not
            # the path a stored row takes. Kept for a value that reached here
            # without passing through the column — it was written as UTC either
            # way, and the alternative is a TypeError on the subtraction below.
            since = since.replace(tzinfo=timezone.utc)
        if (now - since).total_seconds() >= window:
            due.append(instance)
    if not due:
        return list(instances)
    logger.info(
        f"Drain window elapsed for {len(due)} member(s): "
        f"{', '.join(i.name for i in due)}"
    )
    await _release_and_delete(session, due)
    return [i for i in instances if i not in due]


async def cancel_drain(session: AsyncSession, instance: ModelInstance):
    """Put a draining member back into rotation.

    One field: the next membership reconcile sees an ordinary RUNNING member and
    re-registers its address. Nothing has to be restarted because nothing was
    stopped — which is what would make a wrong scale-down recoverable rather
    than merely regrettable, *if* anything called this.

    **GPUStack ships no rollback, and this is not one.** There is no rollback
    feature anywhere in the product — not for a scale-down, not automatic, not
    manual — and this function does not add one: it is the mechanism a rollback
    would be built on, with no trigger attached. Read it as "the state is
    reversible in principle", never as "the operator can reverse it".

    No automatic trigger yet, and deliberately not one invented here. The
    obvious one — "roll back if the group's TTFT degrades during the window" —
    needs a threshold, and a threshold picked without data would fire on
    ordinary load variance and undo correct scale-downs. What exists is the
    mechanism and the audit trail; the judgement stays with the operator until
    there are measurements to set it from.

    **No caller in production code, and that is the shipped decision — not a
    route someone forgot to wire.** Nothing but the tests reaches this: there is
    no API endpoint, no UI, no controller path. The window is 60s by default,
    which is not long enough for a human to notice a mis-scale, find the member
    and press something; and the instance list does not surface
    `draining_since`, so such a button would be pressed blind.

    **Putting `replicas` back is not a rollback either.** It recovers the
    *ratio*: the anti-flap arithmetic in `_scale_down_role` will not pick a second victim,
    and the pass that reaps the drained member creates the replacement in the
    same reconcile. But it does not recover the member — that one is still
    deleted on schedule and the replacement is a cold start, which for a PD role
    means loading weights again. Re-scaling up is the only thing an operator can
    do; it is not undo.

    Keep this callable: when a data-backed threshold exists, the trigger
    attaches here.
    """
    if has_model_instance_stop_barrier(instance):
        raise ConflictException(message="A physical stop barrier cannot be cancelled")
    instance.draining_since = None
    await instance.update(session)
    logger.info(f"Cancelled the drain of {instance.name}; it rejoins the router")


async def distribute_models_to_user(
    session: AsyncSession, model: ModelRoute, event: Event
):
    if len(event.changed_fields) == 0 and event.type == EventType.CREATED:
        return
    model_dict = model.model_dump(exclude={"instances", "users", "cluster"})
    model_id = model.id
    to_delete_model_user_ids: Set[int] = set()
    to_update_model_user_ids: Set[int] = set()
    to_create_model_user_ids: Set[int] = set()
    if event.type == EventType.DELETED:
        users = await User.all_by_fields(
            session,
            fields={
                "kind": PrincipalType.USER,
                "deleted_at": None,
                "is_admin": False,
            },
        )
        for user in users:
            to_delete_model_user_ids.add(user.id)
    if event.type == EventType.UPDATED:
        changed_fields = event.changed_fields.copy()
        changed_users = changed_fields.pop("users", None)
        if changed_users is not None:
            old_users, new_users = changed_users
            old_user_ids = {user.id for user in old_users}
            new_user_ids = {user.id for user in new_users}
            to_create_model_user_ids = new_user_ids - old_user_ids
            to_delete_model_user_ids = old_user_ids - new_user_ids
        if len(changed_fields) > 0:
            users = await User.all_by_fields(
                session,
                fields={
                    "kind": PrincipalType.USER,
                    "deleted_at": None,
                    "is_admin": False,
                },
                extra_conditions=[
                    User.id.in_(
                        select(ModelRoutePrincipalLink.principal_id).where(
                            ModelRoutePrincipalLink.route_id == model.id
                        )
                    )
                ],
            )
            current_user_ids = {user.id for user in users}
            to_update_model_user_ids = current_user_ids - to_create_model_user_ids
    if event.type == EventType.CREATED:
        users = await User.all_by_fields(
            session,
            fields={
                "kind": PrincipalType.USER,
                "deleted_at": None,
                "is_admin": False,
            },
            extra_conditions=[
                User.id.in_(
                    select(ModelRoutePrincipalLink.principal_id).where(
                        ModelRoutePrincipalLink.route_id == model.id
                    )
                )
            ],
        )
        for user in users:
            to_create_model_user_ids.add(user.id)
    tasks = []
    for event_type, ids in [
        (EventType.CREATED, to_create_model_user_ids),
        (EventType.DELETED, to_delete_model_user_ids),
        (EventType.UPDATED, to_update_model_user_ids),
    ]:
        for user_id in ids:
            my_model = MyModel(
                # Match the view's pid layout (``route_id:user_id:via``).
                # The publisher doesn't know the granting chain, so the
                # via suffix is empty — same shape as the PUBLIC/AUTHED
                # branch of ``non_admin_user_models``.
                pid=f"{model_id}:{user_id}:",
                user_id=user_id,
                **model_dict,
            )
            tasks.append(
                event_bus.publish(
                    MyModel.__name__.lower(), Event(type=event_type, data=my_model)
                )
            )
    if tasks:
        await asyncio.gather(*tasks)


def _lora_model_files_complete(
    instance: ModelInstance,
    model: Optional[Model],
    existing: Sequence[ModelFile],
    primary_files: Sequence[ModelFile],
    worker_ids: Sequence[int],
) -> bool:
    """Return True when every valid configured LoRA has a linked file on every required worker."""
    entries = normalized_lora_list(model) if model else []
    if not entries:
        return True
    lora_files = [file for file in existing if file.is_lora]
    for entry in entries:
        try:
            lora_src = _instance_lora_source(entry, instance, primary_files)
        except ValueError:
            continue
        matched_worker_ids = {
            file.worker_id
            for file in lora_files
            if file.model_source_index == lora_src.model_source_index
        }
        if not all(wid in matched_worker_ids for wid in worker_ids):
            return False
    return True


def _instance_model_files_complete(
    instance: ModelInstance, model: Optional[Model]
) -> bool:
    """Check if all expected model files already exist and none need retry."""
    worker_ids = _get_worker_ids_for_file_download(instance)
    if not worker_ids:
        return False

    existing = instance.model_files or []
    # Re-enter acquisition to retry failed downloads, repair self-marked local
    # base files, or drop files that do not belong to the instance's cluster.
    if any(
        file.state == ModelFileStateEnum.ERROR
        or _is_self_marked_local_base(file, instance)
        or not _model_file_matches_instance_cluster(instance, file)
        for file in existing
    ):
        return False

    primary_files = [
        file for file in existing if _is_primary_instance_model_file(file, instance)
    ]
    primary_worker_ids = {file.worker_id for file in primary_files}
    if not all(wid in primary_worker_ids for wid in worker_ids):
        return False

    if not _lora_model_files_complete(
        instance, model, existing, primary_files, worker_ids
    ):
        return False

    # Draft model files
    if instance.draft_model_source:
        draft_files = instance.draft_model_files or []
        if any(
            f.state == ModelFileStateEnum.ERROR
            or not _model_file_matches_instance_cluster(instance, f)
            for f in draft_files
        ):
            return False
        draft_worker_ids = {f.worker_id for f in draft_files}
        if not all(wid in draft_worker_ids for wid in worker_ids):
            return False

    return True


async def _link_instance_primary_model_files(
    session: AsyncSession, instance_id: int, files: List[ModelFile]
):
    """Insert missing instance↔model_file links; caller's session will flush/commit."""
    for f in files:
        if f.id is None:
            continue
        stmt = select(ModelInstanceModelFileLink).where(
            ModelInstanceModelFileLink.model_instance_id == instance_id,
            ModelInstanceModelFileLink.model_file_id == f.id,
        )
        if (await session.exec(stmt)).first() is None:
            session.add(
                ModelInstanceModelFileLink(
                    model_instance_id=instance_id, model_file_id=f.id
                )
            )


async def _prune_invalid_instance_file_links(
    session: AsyncSession, instance: ModelInstance
) -> bool:
    """Remove instance-to-file link rows whose ModelFile is outside the instance's cluster.

    Also clears persisted resolved paths if they are not backed by the remaining
    valid files and updates the in-memory relationship collections without
    triggering duplicate ORM link deletes. Returns True if any links were pruned.
    """
    pruned = False
    existing_primary = list(instance.model_files or [])
    invalid_primary_ids = [
        f.id
        for f in existing_primary
        if f.id is not None and not _model_file_matches_instance_cluster(instance, f)
    ]
    if invalid_primary_ids:
        await session.exec(
            delete(ModelInstanceModelFileLink).where(
                ModelInstanceModelFileLink.model_instance_id == instance.id,
                ModelInstanceModelFileLink.model_file_id.in_(invalid_primary_ids),
            )
        )
        valid_primary = [
            f
            for f in existing_primary
            if _model_file_matches_instance_cluster(instance, f)
        ]
        set_committed_value(instance, "model_files", valid_primary)
        valid_primary_paths = {
            path
            for f in valid_primary
            if _is_primary_instance_model_file(f, instance)
            for path in f.resolved_paths or []
            if path and not is_mmproj_file(path)
        }
        if instance.resolved_path and instance.resolved_path not in valid_primary_paths:
            instance.resolved_path = None
        pruned = True

    existing_draft = list(instance.draft_model_files or [])
    invalid_draft_ids = [
        f.id
        for f in existing_draft
        if f.id is not None and not _model_file_matches_instance_cluster(instance, f)
    ]
    if invalid_draft_ids:
        await session.exec(
            delete(ModelInstanceDraftModelFileLink).where(
                ModelInstanceDraftModelFileLink.model_instance_id == instance.id,
                ModelInstanceDraftModelFileLink.model_file_id.in_(invalid_draft_ids),
            )
        )
        valid_draft = [
            f
            for f in existing_draft
            if _model_file_matches_instance_cluster(instance, f)
        ]
        set_committed_value(instance, "draft_model_files", valid_draft)
        valid_draft_paths = {
            path
            for f in valid_draft
            for path in f.resolved_paths or []
            if path and not is_mmproj_file(path)
        }
        if (
            instance.draft_model_resolved_path
            and instance.draft_model_resolved_path not in valid_draft_paths
        ):
            instance.draft_model_resolved_path = None
        pruned = True

    return pruned


async def _link_instance_draft_model_files(
    session: AsyncSession, instance_id: int, files: List[ModelFile]
):
    """Same as primary links but for draft-model file associations."""
    for f in files:
        if f.id is None:
            continue
        stmt = select(ModelInstanceDraftModelFileLink).where(
            ModelInstanceDraftModelFileLink.model_instance_id == instance_id,
            ModelInstanceDraftModelFileLink.model_file_id == f.id,
        )
        if (await session.exec(stmt)).first() is None:
            session.add(
                ModelInstanceDraftModelFileLink(
                    model_instance_id=instance_id, model_file_id=f.id
                )
            )


def _is_self_marked_local_base(file: ModelFile, instance: ModelInstance) -> bool:
    if not (file.is_lora and file.source == instance.source == SourceEnum.LOCAL_PATH):
        return False
    path = normalize_local_path(instance.local_path)
    return (
        path is not None
        and path == normalize_local_path(file.local_path)
        and path == normalize_local_path(file.base_model)
    )


def _matching_resolved_path(paths: Iterable[str], preferred_path: str) -> Optional[str]:
    """Return an exact path match, or the first POSIX-equivalent path."""
    normalized = normalize_local_path(preferred_path)
    equivalent = None
    for path in paths:
        if path == preferred_path:
            return path
        if equivalent is None and normalize_local_path(path) == normalized:
            equivalent = path
    return equivalent


def _is_primary_instance_model_file(file: ModelFile, instance: ModelInstance) -> bool:
    if not file.is_lora or _is_self_marked_local_base(file, instance):
        return True
    if instance.source != SourceEnum.LOCAL_PATH or not instance.local_path:
        return False

    paths = file.resolved_paths or []
    if file.source == SourceEnum.LOCAL_PATH:
        return instance.local_path in paths

    # A remote cache row can report an equivalent path after downloading.
    # Its shared LoRA metadata does not determine its role for this instance.
    return _matching_resolved_path(paths, instance.local_path) is not None


def _instance_lora_source(
    entry: LoraListEntry, instance: ModelInstance, primary_files: Sequence[ModelFile]
) -> ModelSource:
    source = lora_entry_to_model_source(entry)
    if lora_source_matches_base_model(source, instance) or any(
        lora_source_matches_base_model(source, file) for file in primary_files
    ):
        raise ValueError("matches the base model source")
    return source


def _lora_file_matches_base_model(
    file: ModelFile, instance: ModelInstance, primary_files: Sequence[ModelFile]
) -> bool:
    paths = {normalize_local_path(path) for path in file.resolved_paths or [] if path}
    if (
        instance.source == SourceEnum.LOCAL_PATH
        and instance.local_path
        and normalize_local_path(instance.local_path) in paths
    ):
        return True
    return any(
        (file.id is not None and file.id == primary.id)
        or (
            file.worker_id == primary.worker_id
            and any(
                normalize_local_path(path) in paths
                for path in primary.resolved_paths or []
            )
        )
        for primary in primary_files
    )


async def get_or_create_lora_model_files_for_instance(
    session: AsyncSession,
    instance: ModelInstance,
    model: Model,
    primary_files: Sequence[ModelFile],
) -> List[ModelFile]:
    """Ensure ModelFile rows exist for model.lora_list on the instance's workers (same session as caller)."""
    entries = normalized_lora_list(model)
    if not entries:
        return []
    worker_ids = _get_worker_ids_for_file_download(instance)
    base_desc = model_base_descriptor(model)
    worker_scopes = await _get_worker_tenant_scopes(session, worker_ids)
    out: List[ModelFile] = []
    seen_ids: Set[int] = set()

    for entry in entries:
        try:
            lora_src = _instance_lora_source(entry, instance, primary_files)
        except ValueError as e:
            logger.warning(
                "Skip invalid LoRA entry %r for instance %s; ModelFile will not be created: %s",
                entry.lora_name,
                instance.name,
                e,
            )
            continue
        # Query once per entry, reuse across workers
        existing_list = await ModelFileService(session).get_by_source_index(
            lora_src.model_source_index
        )
        existing_list = existing_list or []
        if any(
            _lora_file_matches_base_model(file, instance, primary_files)
            for file in existing_list
            if file.worker_id in worker_ids
            and _model_file_matches_instance_cluster(instance, file)
        ):
            logger.warning(
                "Skip LoRA %r for instance %s: resolves to the base model path",
                entry.lora_name,
                instance.name,
            )
            continue
        for worker_id in worker_ids:
            if not _worker_matches_instance_cluster(instance, worker_scopes, worker_id):
                logger.warning(
                    "Skipping LoRA model file for instance %s on worker %s: "
                    "worker is missing or outside cluster %s",
                    instance.name,
                    worker_id,
                    instance.cluster_id,
                )
                continue
            file = next(
                (
                    f
                    for f in existing_list
                    if f.worker_id == worker_id
                    and _model_file_matches_instance_cluster(instance, f)
                ),
                None,
            )
            if file:
                if not file.is_lora or file.base_model != base_desc:
                    file.is_lora = True
                    file.base_model = base_desc
                    await file.update(session, auto_commit=False)
            else:
                cluster_id, owner_principal_id = worker_scopes.get(
                    worker_id, (None, None)
                )
                nf = ModelFile(
                    source=lora_src.source,
                    huggingface_repo_id=lora_src.huggingface_repo_id,
                    huggingface_filename=lora_src.huggingface_filename,
                    model_scope_model_id=lora_src.model_scope_model_id,
                    model_scope_file_path=lora_src.model_scope_file_path,
                    local_path=lora_src.local_path,
                    is_lora=True,
                    base_model=base_desc,
                    state=ModelFileStateEnum.DOWNLOADING,
                    worker_id=worker_id,
                    source_index=lora_src.model_source_index,
                    cluster_id=cluster_id,
                    owner_principal_id=owner_principal_id,
                )
                file = await ModelFile.create(session, nf, auto_commit=False) or nf
            if file.id is not None and file.id not in seen_ids:
                out.append(file)
                seen_ids.add(file.id)
    return out


async def _required_workers_match_instance_cluster(
    session: AsyncSession,
    instance: ModelInstance,
    *,
    tokenizer_only: bool,
) -> bool:
    """Return True only when every required download worker is active in ``instance.cluster_id``."""
    required_worker_ids = (
        [instance.worker_id]
        if tokenizer_only and instance.worker_id is not None
        else _get_worker_ids_for_file_download(instance)
    )
    if (
        instance.cluster_id is None
        or instance.worker_id is None
        or not required_worker_ids
    ):
        logger.warning(
            "Aborting model file synchronization for instance %s: "
            "assigned workers %s are missing or outside cluster %s",
            instance.name,
            required_worker_ids,
            instance.cluster_id,
        )
        return False
    required_worker_scopes = await _get_worker_tenant_scopes(
        session, required_worker_ids
    )
    if any(
        not _worker_matches_instance_cluster(instance, required_worker_scopes, wid)
        for wid in required_worker_ids
    ):
        logger.warning(
            "Aborting model file synchronization for instance %s: "
            "assigned workers %s are missing or outside cluster %s",
            instance.name,
            required_worker_ids,
            instance.cluster_id,
        )
        return False
    return True


async def _reset_errored_model_files(
    session: AsyncSession,
    files: Sequence[ModelFile],
) -> List[str]:
    retry_model_files: List[str] = []
    for model_file in files:
        if model_file.state == ModelFileStateEnum.ERROR:
            retry_model_files.append(model_file.readable_source)
            model_file.state = ModelFileStateEnum.DOWNLOADING
            model_file.download_progress = 0
            model_file.state_message = ""
            await model_file.update(session, auto_commit=False)
    return retry_model_files


async def _prepare_instance_file_profile(
    session: AsyncSession,
    instance: ModelInstance,
    worker: Optional[Worker],
) -> Tuple[Optional[Model], Optional[bool]]:
    """Validate worker cluster membership and handle PD direct-start roles.

    Returns ``(model, tokenizer_only)`` when file acquisition should proceed,
    or ``(None, None)`` when aborted or promoted directly to STARTING.
    """
    if not await _required_workers_match_instance_cluster(
        session, instance, tokenizer_only=True
    ):
        return None, None

    if instance.role == "kv-conductor" and instance.pd_revision_id is not None:
        instance.state = ModelInstanceStateEnum.STARTING
        await ModelInstanceService(session).update(instance)
        return None, None

    model = await Model.one_by_id(session, instance.model_id)
    tokenizer_only = await _prepare_router_model_files(session, instance, model, worker)
    if tokenizer_only is None:
        return None, None

    if not tokenizer_only and len(_get_worker_ids_for_file_download(instance)) > 1:
        if not await _required_workers_match_instance_cluster(
            session, instance, tokenizer_only=False
        ):
            return None, None

    return model, tokenizer_only


async def ensure_instance_model_file(
    session: AsyncSession,
    instance: ModelInstance,
    *,
    force_acquire: bool = False,
):
    """
    Synchronize the model file of the model instance.
    """
    if instance.worker_id is None:
        # Not scheduled yet
        return

    worker_id = instance.worker_id
    restart_count = instance.restart_count or 0
    worker = None
    if instance.role == "router" and instance.pd_revision_id is not None:
        # Match scheduling's Worker-before-instance lock order. Two new Router
        # instances on this Worker can reuse one scoped file without racing.
        worker = await Worker.one_by_id(
            session, worker_id, for_update=True, refresh=True
        )
    instance = await ModelInstance.one_by_id(
        session,
        instance.id,
        for_update=True,
        refresh=True,
        options=[
            selectinload(ModelInstance.model_files),
            selectinload(ModelInstance.draft_model_files),
        ],
    )
    if (
        instance is None
        or instance.deleted_at is not None
        or instance.worker_id != worker_id
        or (instance.restart_count or 0) != restart_count
        or instance.state != ModelInstanceStateEnum.INITIALIZING
    ):
        return

    model, tokenizer_only = await _prepare_instance_file_profile(
        session, instance, worker
    )
    if tokenizer_only is None:
        return

    # Early-return: skip expensive get_or_create queries when all files are ready
    if (
        not force_acquire
        and not tokenizer_only
        and _instance_model_files_complete(instance, model)
    ):
        all_files = list(instance.model_files) + list(instance.draft_model_files)
        await sync_instance_files_state(session, instance, all_files)
        return

    if tokenizer_only:
        model_files = await get_or_create_model_files_for_instance(
            session, instance, tokenizer_only=True
        )
    else:
        model_files = await get_or_create_model_files_for_instance(session, instance)
        for file in model_files:
            # A local base file marked as its own adapter has no valid LoRA role.
            if _is_self_marked_local_base(file, instance):
                await file.update(
                    session, {"is_lora": False, "base_model": None}, auto_commit=False
                )
    draft_model_files = []
    if not tokenizer_only and instance.draft_model_source:
        draft_model_files = await get_or_create_model_files_for_instance(
            session, instance, is_draft_model=True
        )
    lora_model_files: List[ModelFile] = []
    if not tokenizer_only and model:
        lora_model_files = await get_or_create_lora_model_files_for_instance(
            session, instance, model, model_files
        )

    retry_model_files = await _reset_errored_model_files(
        session, model_files + draft_model_files + lora_model_files
    )

    await _link_instance_primary_model_files(
        session, instance.id, model_files + lora_model_files
    )
    await _link_instance_draft_model_files(session, instance.id, draft_model_files)
    await _prune_invalid_instance_file_links(session, instance)
    # Commit file creation, retry resets, and instance <--> file links in one
    # transaction.  ModelFile events are published by the after_commit hook,
    # so ModelFileController._reconcile will only see these files after the
    # links already exist — preventing a race where reconcile queries
    # file.instances before the links are committed.
    await session.commit()

    if retry_model_files:
        logger.info(
            f"Retrying download for model files {retry_model_files} for model instance {instance.name}"
        )

    await sync_instance_files_state(
        session,
        instance,
        model_files + draft_model_files + lora_model_files,
    )


async def _prepare_router_model_files(
    session: AsyncSession,
    instance: ModelInstance,
    model: Optional[Model],
    worker: Optional[Worker],
) -> Optional[bool]:
    """Select tokenizer-only acquisition, or return None after direct startup."""
    if not model or instance.role != "router" or instance.pd_revision_id is None:
        return False
    from gpustack.utils.pd_router_launch import standalone_router_model_files

    execution_model = await load_pd_execution_model(
        session, model, instance.pd_revision_id
    )
    # Every catalog CPU Router, not only sgl-router: none of them loads
    # weights, so each reads at most the tokenizer its launch names.
    needs = standalone_router_model_files(execution_model, instance.role)
    if needs == 'none':
        await _start_router_without_model_files(session, instance)
        return None
    tokenizer_only = needs == 'tokenizer' and PD_SGLANG_TOKENIZER_ONLY in (
        getattr(getattr(worker, "status", None), "pd_execution_features", None) or []
    )
    if tokenizer_only and instance.source == SourceEnum.LOCAL_PATH:
        await _start_router_without_model_files(
            session, instance, resolved_path=instance.local_path
        )
        return None
    if tokenizer_only:
        index = tokenizer_only_source_index(instance, instance.worker_id)
        _retain_router_model_files(
            instance,
            [file for file in instance.model_files if file.source_index == index],
        )
    elif any(file.tokenizer_only for file in instance.model_files):
        # A mixed-version fleet may schedule the Router on an older Worker.
        _retain_router_model_files(
            instance,
            [file for file in instance.model_files if not file.tokenizer_only],
        )
    return tokenizer_only


def _retain_router_model_files(instance: ModelInstance, files: List[ModelFile]) -> None:
    instance.model_files = files
    instance.draft_model_files = []
    instance.draft_model_resolved_path = None
    instance.draft_model_download_progress = None
    instance.mounted_loras = []
    if not instance.resolved_path or not any(
        instance.resolved_path in (file.resolved_paths or []) for file in files
    ):
        instance.resolved_path = None
        instance.download_progress = None


async def _start_router_without_model_files(
    session: AsyncSession,
    instance: ModelInstance,
    resolved_path: Optional[str] = None,
) -> None:
    _retain_router_model_files(instance, [])
    instance.resolved_path = resolved_path
    instance.state = ModelInstanceStateEnum.STARTING
    instance.state_message = ""
    await ModelInstanceService(session).update(instance)


async def get_or_create_model_files_for_instance(
    session: AsyncSession,
    instance: ModelInstance,
    is_draft_model: bool = False,
    *,
    tokenizer_only: bool = False,
) -> List[ModelFile]:
    """
    Get or create model files for the given model instance.
    If is_draft_model is True, get or create model files for the draft model.
    """

    model_files = await get_model_files_for_instance(
        session, instance, is_draft_model, tokenizer_only=tokenizer_only
    )
    worker_ids = (
        [instance.worker_id]
        if tokenizer_only
        else _get_worker_ids_for_file_download(instance)
    )

    # Return early if all model files are already created for the workers
    if len(model_files) == len(worker_ids):
        return model_files

    # Get the worker IDs that are missing model files.
    missing_worker_ids = set(worker_ids) - {
        model_file.worker_id for model_file in model_files
    }
    if not missing_worker_ids:
        return model_files

    model_source = instance
    if is_draft_model:
        model_source = instance.draft_model_source
    worker_scopes = await _get_worker_tenant_scopes(session, missing_worker_ids)
    # Create model files for the missing worker IDs.
    for worker_id in missing_worker_ids:
        if not _worker_matches_instance_cluster(instance, worker_scopes, worker_id):
            logger.warning(
                "Skipping model file creation for instance %s on worker %s: "
                "worker is missing or outside cluster %s",
                instance.name,
                worker_id,
                instance.cluster_id,
            )
            continue
        cluster_id, owner_principal_id = worker_scopes.get(worker_id, (None, None))
        model_file = ModelFile(
            source=model_source.source,
            huggingface_repo_id=model_source.huggingface_repo_id,
            huggingface_filename=model_source.huggingface_filename,
            model_scope_model_id=model_source.model_scope_model_id,
            model_scope_file_path=model_source.model_scope_file_path,
            local_path=model_source.local_path,
            state=ModelFileStateEnum.DOWNLOADING,
            worker_id=worker_id,
            source_index=(
                tokenizer_only_source_index(model_source, worker_id)
                if tokenizer_only
                else model_source.model_source_index
            ),
            cluster_id=cluster_id,
            owner_principal_id=owner_principal_id,
        )
        await ModelFile.create(session, model_file, auto_commit=False)
        logger.info(
            f"Created model file for model instance {instance.name} and worker {worker_id}"
        )

    # After creating the model files, fetch them again to return the complete list.
    return await get_model_files_for_instance(
        session, instance, is_draft_model, tokenizer_only=tokenizer_only
    )


async def get_model_files_for_instance(
    session: AsyncSession,
    instance: ModelInstance,
    is_draft_model: bool = False,
    *,
    tokenizer_only: bool = False,
) -> List[ModelFile]:
    """
    Get the model files for the given model instance.
    If draft_model is provided, get the model files for the draft model.
    """
    worker_ids = _get_worker_ids_for_file_download(instance)

    model_source: ModelSource = instance
    if is_draft_model:
        model_source = instance.draft_model_source

    if tokenizer_only:
        worker_id = instance.worker_id
        # Use a current read after serializing on the Worker row, even if the
        # caller previously read an older MySQL snapshot.
        model_files = await ModelFile.all_by_field(
            session,
            "source_index",
            tokenizer_only_source_index(model_source, worker_id),
            for_update=True,
        )
        return [
            model_file
            for model_file in model_files
            if model_file.worker_id == worker_id
            and _model_file_matches_instance_cluster(instance, model_file)
        ]

    model_files = await ModelFileService(session).get_by_source_index(
        model_source.model_source_index
    )
    model_files = [
        model_file
        for model_file in model_files
        if model_file.worker_id in worker_ids
        and _model_file_matches_instance_cluster(instance, model_file)
    ]

    if model_source.source == SourceEnum.LOCAL_PATH and model_source.local_path:
        # If the source is local path, get the model files with the same local path.
        local_path_model_files = await ModelFileService(session).get_by_resolved_path(
            model_source.local_path
        )
        local_path_model_files = [
            model_file
            for model_file in local_path_model_files
            if model_file.worker_id in worker_ids
            and _model_file_matches_instance_cluster(instance, model_file)
        ]
        existing_worker_ids = {mf.worker_id for mf in model_files}
        additional_files = [
            model_file
            for model_file in local_path_model_files
            if model_file.worker_id not in existing_worker_ids
        ]
        model_files.extend(additional_files)

    return model_files


async def find_scale_down_candidates(
    instances: List[ModelInstance],
    model: Model,
    *,
    peers: Optional[Sequence[ModelInstance]] = None,
    status_max_score: Optional[float] = None,
    offload_max_score: Optional[float] = None,
    placement_max_score: Optional[float] = None,
    pairing_max_score: Optional[float] = None,
    total_max_score: Optional[float] = None,
) -> List[ModelInstanceScore]:
    """Rank this role's members worst-first, so the caller can take from the front.

    `peers` is the generation the candidates belong to — every role, not just
    theirs. It is what `PairingRetentionScorer` counts the opposite role from,
    and omitting it drops that scorer: the candidate list itself is single-role
    by the check below, so it can never answer "how many decodes share this
    prefill's worker". A role-less model has no peers and no pairing scorer.
    """
    roles = {instance.role for instance in instances}
    if len(roles) > 1:
        # This is a selector WITHIN a comparable set, not across one. Its
        # `PlacementScorer` reads `_get_worker_model_instance_count()`, which
        # aggregates per worker by `model_id` — so a prefill holding eight
        # cards and a `cpu_only` router land in one distribution and their
        # scores are not comparable. Ranking them together does not fail, it
        # picks a plausible-looking wrong victim, which is the failure mode
        # PD is least able to absorb -- a PD failure must be a hard one.
        raise ValueError(
            "find_scale_down_candidates requires instances of a single role, "
            f"got {sorted(str(r) for r in roles)}"
        )
    try:
        if status_max_score is None:
            status_max_score = envs.SCHEDULER_SCALE_DOWN_STATUS_MAX_SCORE
        if offload_max_score is None:
            offload_max_score = envs.SCHEDULER_SCALE_DOWN_OFFLOAD_MAX_SCORE
        if placement_max_score is None:
            placement_max_score = envs.SCHEDULER_SCALE_DOWN_PLACEMENT_MAX_SCORE
        if pairing_max_score is None:
            pairing_max_score = envs.SCHEDULER_SCALE_DOWN_PAIRING_MAX_SCORE

        scorers: List[ModelInstanceScorer] = [
            StatusScorer(model, max_score=status_max_score),
            OffloadLayerScorer(model, max_score=offload_max_score),
        ]

        # One generation, so one group id — more than one means the caller
        # mixed generations, and a `d_j` counted across two of them would rank
        # a member by peers it can never pair with. Nothing is deleted on that
        # reading; the scorer is simply left off.
        group_ids = {i.group_id for i in instances if i.group_id}
        if peers is not None and len(group_ids) == 1:
            scorers.append(
                PairingRetentionScorer(
                    next(iter(group_ids)),
                    next(iter(roles)),
                    peers,
                    max_score=pairing_max_score,
                )
            )

        async with async_session() as session:
            resource_view = await load_resource_view(
                session, instances, cluster_id=model.cluster_id
            )
        scorers.append(
            PlacementScorer(
                model,
                instances,
                scale_type=ScaleTypeEnum.SCALE_DOWN,
                max_score=placement_max_score,
                resource_view=resource_view,
            )
        )

        chain = ModelInstanceScoreChain(
            scorers=scorers,
            total_max_score=total_max_score,
        )
        final_candidates = await chain.score(instances)
        final_candidates = sorted(
            final_candidates, key=lambda x: x.score, reverse=False
        )
        return final_candidates
    except Exception as e:
        state_message = (
            f"Failed to find scale down candidates for model {model.name}: {e}"
        )
        logger.error(state_message)
        return []


def upstream_registration_ready(model: Model) -> bool:
    """The second half of the RUNNING predicate: whether the group's router
    upstream is registered.

    The predicate has exactly one definition::

        Model.state == RUNNING  <=>  every role has >=1 ready
                                     AND the upstream registration succeeded

    Registration is a *precondition* of RUNNING rather than a consequence of
    it — deriving "group ready, therefore register" the other way round is a
    self-cycle. Every role gets a ready member, the server then tries to
    register the router upstream, and only a successful registration flips the
    group to RUNNING.

    A model with no router role has no upstream to register, so the predicate
    is vacuously true: a plain deployment and a role-less model are servable
    as soon as their members are ready. This seam is the one place the
    other half is decided — when the router registration step lands it
    reports its recorded outcome here, and a group whose registration failed
    stays PARTIAL with a message instead of silently claiming to serve.
    """
    has_router = any(
        role.name == RoleNameEnum.ROUTER.value for role in (model.roles or [])
    )
    if not has_router:
        return True
    outcome = membership_outcome_for(model.id)
    if outcome is None:
        # No attempt recorded yet, and the answer is "servable" rather than
        # "not yet" on purpose. A recipe that does not launch `--enable-igw`
        # has no membership step at all: the router already knows its peers
        # from the command line, so parking such a group in PARTIAL would
        # break every deployment that works today.
        #
        # Under igw the reconcile runs on the same pass that computes this, so
        # an unrecorded outcome there is the first pass only.
        return True
    return outcome.ok


def is_model_servable(model: Model) -> bool:
    """Whether requests may be routed to this model.

    This is the boolean servability gate, and `Model.state` is what it reads
    rather than `ready_replicas > 0`: under PD a count does not imply
    servability (3P1D with the router still down is four RUNNING instances and
    zero service). `ModelRouteTarget.state` is the only place
    in this repo that evaluates it; `ModelRoute.ready_targets`, `/v1/models`
    and `resolve_route_targets` all derive from that target state, so they
    follow from this one predicate.

    One predicate, no per-shape special case: RUNNING means servable and
    nothing else does. That holds because `state` was defined to answer
    exactly this question and running-but-worse-than-asked-for is expressed
    beside it, in `degradations`, rather than inside it — a role-less model
    with 2 of 3 replicas up is RUNNING with `ratio_unmet`, not PARTIAL. So
    PARTIAL keeps a single meaning everywhere: members are up and the
    deployment still cannot serve, which for a group is a role at zero and
    for a role-less model cannot happen at all.

    For a role-less model this is equivalent to `ready_replicas > 0`, which
    `derive_model_state` is what makes true.
    """
    if model.state is None:
        # A row carries NULL between its creation and the first
        # `sync_model_status` pass over it. The migration backfills existing
        # rows, so this is not about the upgrade — it is about newly created
        # models, and about any row a reconcile has not reached yet. For those
        # the replica counter gives the same answer.
        return model.ready_replicas > 0
    return model.state == ModelStateEnum.RUNNING


def derive_route_target_state(
    target: ModelRouteTarget, model: Optional[Model]
) -> TargetStateEnum:
    """The state a target should be in, from what it points at.

    A pure function of the target and its model, so the answer can be
    recomputed at any time from rows that are already loaded — which is what
    makes the state correctable rather than only updatable.

    A provider target is always ACTIVE: its availability belongs to the
    provider, not to us. A target that points at neither a model nor a
    provider is UNAVAILABLE rather than left as it was; the previous code left
    that case's variable unbound.
    """
    if target.provider_id is not None:
        return TargetStateEnum.ACTIVE
    if target.model_id is not None and model is not None:
        return (
            TargetStateEnum.ACTIVE
            if is_model_servable(model)
            # A backup is asked because something failed, and has to be ready.
            or (cold_start.covers(model) and not target.fallback_status_codes)
            else TargetStateEnum.UNAVAILABLE
        )
    return TargetStateEnum.UNAVAILABLE


async def reconcile_route_target_states(session: AsyncSession, model: Model) -> bool:
    """Bring this model's route targets in line with its servability.

    Level-triggered on purpose, and this is the point of the function.
    Transitions alone are not enough: `notify_model_route_target` publishes
    when `state` / `ready_replicas` / `replicas` change and
    `ModelRouteTargetController` reacts, which works right up until the
    transition and its consumer do not overlap in time. The bus does not
    replay, so a transition published while the controller was not subscribed
    is lost, and edge-triggered code never re-derives the answer.

    A worker that goes unreachable and recovers while the `modelroutetarget`
    subscription is being re-established loses its recovery event: the model
    is back at RUNNING with nothing left to transition, so the target sits
    UNAVAILABLE for good — `/v1/models` returns an empty list while the
    deployment serves fine when addressed directly.

    Called from `sync_model_status`, which already runs on every model and
    instance event, so any subsequent event repairs a lost one. Writes only on
    a difference, like every other gate here, so the common case costs one
    comparison.

    The targets are queried, not read off `model.model_route_targets`, and
    that is what makes the repair fire at all. `sync_model_status` is always
    reached with the Model already loaded in the session -- `_reconcile` fetches
    it plainly and hands it over -- so a fetch *with*
    `selectinload(model_route_targets)` hits SQLAlchemy's identity map, returns
    that same instance and never applies the loader option. The relationship
    stays unloaded, and an unloaded collection reads as `[]` rather than
    raising: the emptiness check below would then return early on every pass,
    silently, indistinguishably from "this model has no route targets". A
    query cannot be short-circuited by an object that is already in the
    session.
    """
    targets = await ModelRouteTarget.all_by_fields(
        session, fields={"model_id": model.id, "deleted_at": None}
    )
    if not targets:
        return False

    changed = False
    for target in targets:
        desired = derive_route_target_state(target, model)
        if target.state != desired:
            logger.info(
                "Route target %s of model %s: %s -> %s (re-derived from the "
                "model's state)",
                target.name,
                model.name,
                target.state,
                desired,
            )
            target.state = desired
            await target.update(session=session, auto_commit=True)
            changed = True
    return changed


class PairingLocality(NamedTuple):
    """The locality figure and why it reads the way it does.

    Two fields rather than one because `None` was already carrying two
    meanings and is about to carry a third, and they call for different
    things on screen: "not yet" becomes a number later, "never" does not.
    A code rather than a magic value, following `status` and
    `request_count_source` on the same response -- a reader should not have
    to know that -1 means anything.
    """

    value: Optional[float]
    source: str


#: The question has not been asked yet: no group, or a role with no running
#: member. It will have an answer once the members are up.
LOCALITY_UNKNOWN = "unknown"
#: Measured from where the members landed. `value` is the figure.
LOCALITY_MEASURED = "measured"
#: The roles hold disjoint machines *and* at least one member spans more than
#: one -- so the zero is a fact about the shape of the deployment rather than
#: a placement that could have gone better. Rendering it as a verdict would
#: put a permanent degradation on exactly the deployments that need to span,
#: and it is not one an operator can act on.
LOCALITY_SPANNING = "spanning_members"


def pairing_locality(
    model: Model, instances: Sequence[ModelInstance]
) -> PairingLocality:
    """The chance a request's KV transfer stays inside one host.

    Not "how many pairs are local", because nothing pairs them: the router
    picks a prefill and a decode *independently* (`--prefill-policy
    cache_aware --decode-policy round_robin`), and topology-aware pairing is
    an explicit non-goal of this phase. So the honest figure is the
    probability that two independent picks land on the same worker:

        P(local) = Σ_w  (prefill_w / prefill_total) × (decode_w / decode_total)

    **The driver is how many MACHINES the group landed on, not how many
    replicas it has.** Mixed evenly over `m` workers this comes out at `1/m`,
    so the same 4P4D packed from four hosts onto two goes from 0.25 to 0.5,
    and onto one host to 1.0. `1/x` is simply the case `m == x` — one prefill
    and one decode per host, the most spread-out arrangement that still pairs
    at all — which is why the deploy form, knowing only `x`, can offer it as a
    floor and nothing better.

    That floor holds only while the roles stay MIXED across those hosts.
    Spread further, so a host carries one role and not the other, and this
    falls below `1/x` all the way to 0 — which the group solver's round-robin
    dealing exists to prevent, and which manual card selection still reaches.

    `value` is None when the question does not apply — not a group, or a role
    with no running member, where 0 would read as a verdict rather than as
    silence — and `source` says which kind of silence it is.
    """
    if not model.roles:
        return PairingLocality(None, LOCALITY_UNKNOWN)

    by_role: Dict[str, Dict[int, int]] = {}
    for instance in instances:
        role = instance.role
        if role not in (RoleNameEnum.PREFILL.value, RoleNameEnum.DECODE.value):
            continue
        if instance.state != ModelInstanceStateEnum.RUNNING:
            continue
        for worker_id in member_worker_ids(instance):
            by_role.setdefault(role, {})
            by_role[role][worker_id] = by_role[role].get(worker_id, 0) + 1

    prefill = by_role.get(RoleNameEnum.PREFILL.value) or {}
    decode = by_role.get(RoleNameEnum.DECODE.value) or {}
    if not prefill or not decode:
        return PairingLocality(None, LOCALITY_UNKNOWN)

    prefill_total = sum(prefill.values())
    decode_total = sum(decode.values())
    value = sum(
        (count / prefill_total) * (decode.get(worker_id, 0) / decode_total)
        for worker_id, count in prefill.items()
    )

    # **The formula does not survive a member that spans machines**, and the
    # first cut of this guard only caught the case where it happened to bottom
    # out at zero. It is wrong more widely than that.
    #
    # The sum assumes the router's two picks are independent *and* that each
    # pick lands somewhere — true while an instance is one machine. KV is
    # sharded by TP rank, so a decode rank needs particular prefill ranks'
    # shards; once the ranks of one member are spread over several machines,
    # whether a pair is local depends on the rank mapping, which this sum
    # cannot see. Worked example: prefill on {1,2} and decode on {2,3} at equal
    # TP, ranks laid out in order — every rank pair is remote, and the sum says
    # 0.25.
    #
    # Absent beats wrong, and this figure is not decoration: `pairing_remote`
    # is derived from it. So a spanning member is reported as a kind of
    # silence, whatever the arithmetic came to.
    if _spans_machines(model, instances):
        return PairingLocality(None, LOCALITY_SPANNING)
    return PairingLocality(value, LOCALITY_MEASURED)


def _spans_machines(model: Model, instances: Sequence[ModelInstance]) -> bool:
    """Whether any weight-bearing member occupies more than one worker.

    Read through `member_worker_ids`, the one place that knows a member is not
    only the machine its row is filed under.
    """
    from gpustack.schemas.models import role_takes_no_accelerator

    for instance in instances:
        if role_takes_no_accelerator(model, instance.role):
            continue
        if len(member_worker_ids(instance)) > 1:
            return True
    return False


async def _gather_unmet(
    session: AsyncSession, model: Model, instances: Sequence[ModelInstance]
) -> bool:
    """Whether the group landed looser than the layer it asked for.

    Under `PreferGather` that pair means "aim for this, ship it either way",
    and without an answer afterwards the ask is recorded in the spec while the
    outcome is recorded nowhere.

    **`MustGather` reaches here too.** Admission refuses only the formation,
    which goes through the solver; a scaled-out member and the router are
    placed by the per-instance path, so excluding `MustGather` here would
    leave the one strategy whose point is strictness with no report at all.
    `GatherFloorFilter` is the enforcement; this is what
    catches the cases the filter deliberately declines to force — members
    already spread across domains, or sitting in the unclassified bucket, where
    refusing a new member would not put back a floor that is already gone.
    Under `MustGather` this should therefore always be false, which makes it an
    invariant check rather than a report.

    Computed from where the members actually are, not from what the solver
    decided. The solver's verdict is not kept, and it would go stale anyway:
    a rescheduled member can loosen a group that was placed tightly, and this
    runs on every reconcile.
    """
    from gpustack.schemas.models import GatherStrategyEnum, role_takes_no_accelerator
    from gpustack.topology.tree import ROOT_LAYER, common_layer, order_layers
    from gpustack.topology.view import build_view

    gather = getattr(model, "gather", None)
    layer = getattr(gather, "layer", None)
    strategy = getattr(gather, "strategy", None)
    if not layer or strategy not in (
        GatherStrategyEnum.PREFER_GATHER,
        GatherStrategyEnum.MUST_GATHER,
    ):
        return False

    # Accelerator-bearing members only, which for today's shapes means
    # prefill and decode. The router is excluded for the same reason the
    # solver excludes it (`role_demands`): it holds no weights, so it
    # "neither competes for cards nor constrains which domain the group lands
    # in". Counting it here would report a group as having missed its target
    # because the *proxy* landed on another host — a placement the solver
    # never constrained and would make again.
    worker_ids = {
        worker_id
        for instance in instances
        if instance.state == ModelInstanceStateEnum.RUNNING
        and not role_takes_no_accelerator(model, instance.role)
        for worker_id in member_worker_ids(instance)
    }
    # One member, or none placed yet: there is no distance between members to
    # be wrong about. Silence rather than a pass — the question has not been
    # asked yet.
    if len(worker_ids) < 2:
        return False

    cluster = await Cluster.one_by_id(session, model.cluster_id)
    if session_dialect_name(session) is not None:
        from gpustack.scheduler.scheduler import _load_topology_workers

        light_workers = await Worker.all_by_fields(
            session,
            fields={"cluster_id": model.cluster_id},
            options=[defer(Worker.status)],
        )
        workers = await _load_topology_workers(session, light_workers, {})
    else:
        workers = await Worker.all_by_field(session, "cluster_id", model.cluster_id)
    try:
        view = build_view(getattr(cluster, "topology", None), workers)
    except Exception:
        # A declaration that cannot become a tree is the cluster's problem and
        # is reported there. Claiming a placement degradation off the back of
        # it would point at the wrong thing.
        return False

    placed = [
        node
        for node in _leaves_of(view.root)
        if worker_ids.intersection(node.worker_ids)
    ]
    if len(placed) < 2:
        return False

    # The tightest layer containing every member: fold pairwise and keep the
    # LOOSEST answer, since a layer holding all of them has to hold each pair.
    #
    # `order_layers` is root-to-leaf, so index 0 is the LOOSEST rung and the
    # root belongs at the front rather than appended: sharing nothing is the
    # loosest placement there is. Ranked last it read as the tightest, and a
    # group spread across the whole cluster compared as tighter than the rack
    # it asked for — silence on the one placement this exists to report. The
    # bug hid while no topology was declared, where the root is the only entry
    # and ranks 0 either way.
    order = [ROOT_LAYER] + [spec.layer for spec in order_layers(view.specs)]
    rank = {name: index for index, name in enumerate(order)}
    # Anything unranked is the host leaf, which is tighter than every declared
    # rung. The same default on both reads, because they answer one question.
    tightest = len(order)
    actual = placed[0].layer
    for node in placed[1:]:
        shared = common_layer(placed[0], node) or ROOT_LAYER
        if rank.get(shared, tightest) < rank.get(actual, tightest):
            actual = shared

    # Looser means *earlier* in a root-to-leaf order.
    return rank.get(actual, tightest) < rank.get(layer, tightest)


def _gather_blocked_scale_out(model: Model, instances: Sequence[ModelInstance]) -> bool:
    """Whether a member is sitting unplaced under an active `MustGather` floor.

    **The successful refusal had no reporter at all.** `GatherFloorFilter`
    does exactly what `MustGather` asks -- it drops every worker outside the
    domain the group's running members occupy, so a scaled-out member is not
    placed rather than placed elsewhere -- and the entire trace of that is one
    pending instance's `state_message`. The model stays `running` with an empty
    `degradations` list, which is the same thing it says about a scale-up that
    is merely still in flight. Measured in an e2e round: a 1P1D told to grow to
    2P sat with a pending prefill and a model row that reported nothing, and
    the only way to learn why was to open each member in turn.

    `_gather_unmet` above is not this and cannot be made into it. It fires when
    the floor has already been BROKEN, which under `MustGather` is an invariant
    check -- the case where the filter deliberately declines to force. The case
    where the filter succeeds is the common one and was silent.

    **This does not prove the floor is the cause, and must not read as if it
    did.** A cluster with no free cards anywhere presents identically: a
    weight-bearing member placed, a sibling pending, nothing moving. Separating
    the two would mean re-running the filter chain against every worker from
    here, and the answer would be stale by the time it was published. So the
    marker states what is certainly true -- a member is unplaced, and this
    deployment would rather wait than spread -- and leaves the discrimination
    to the member's own `state_message`, which names whichever filter emptied
    the list.

    Three conditions, each excluding a case that would make the marker lie:

    * `MustGather` with a layer. `PreferGather` never refuses, so an unplaced
      member there is a capacity fact with nothing to do with gather.
    * A weight-bearing member already placed. That is what makes the floor
      *active*: the filter anchors on the group's placed members, so with none
      of them placed there is no domain to be kept inside. It is also what
      excludes formation, which is refused by the solver rather than the filter
      and fails scheduling with the shortfall named -- a different report.
    * An unplaced member older than the dwell, so an ordinary scale-up does not
      wear the marker during the seconds between its row being created and the
      scheduler reaching it.
    """
    from gpustack.schemas.models import GatherStrategyEnum, role_takes_no_accelerator

    gather = getattr(model, "gather", None)
    layer = getattr(gather, "layer", None)
    if not layer or getattr(gather, "strategy", None) != GatherStrategyEnum.MUST_GATHER:
        return False

    # Weight-bearing only, and for the same reason the filter anchors on
    # those alone (`role_demands` excludes the router): a router holds no
    # weights, so it is subject to the floor without being what defines it.
    # A group whose router happened to be placed first has established no
    # domain, and treating it as an anchor would arm the marker during
    # formation -- the one case this has to stay quiet through.
    #
    # Collected as generations rather than as a yes/no, because the scope of
    # the second question follows from it: a generation being torn down and
    # rebuilt has unplaced rows of its own, and counting those would put the
    # marker on a restart -- which is a group forming again, i.e. exactly the
    # case above. An orphan carrying no `group_id` anchors nothing for the same
    # reason it is not a member of anything.
    anchored_groups = {
        instance.group_id
        for instance in instances
        if instance.worker_id is not None
        and instance.group_id is not None
        and not role_takes_no_accelerator(model, instance.role)
    }
    if not anchored_groups:
        return False

    now = datetime.now(timezone.utc)
    dwell = envs.SCHEDULER_GATHER_BLOCKED_DWELL_SECONDS
    for instance in instances:
        if instance.worker_id is not None or instance.group_id not in anchored_groups:
            continue
        created = getattr(instance, "created_at", None)
        if created is None:
            # A row with no stamp cannot be shown to have waited. Silence is
            # the honest answer -- the alternative reports every such member as
            # blocked the instant it appears, which is the flashing this dwell
            # exists to prevent.
            continue
        if created.tzinfo is None:
            created = created.replace(tzinfo=timezone.utc)
        if (now - created).total_seconds() >= dwell:
            return True
    return False


def _engine_version_below_recipe_floor(model: Model) -> bool:
    """Whether a pinned engine version sits under the recipe's declared floor.

    `backend_versions` in `pd-modes.yaml` was carrying no weight at all: an
    e2e round created PD models pinned to SGLang 0.5.5, vLLM 0.19.0, a
    nonexistent 9.9.9 and the string `not-a-version`, and all four were
    accepted with HTTP 200 and nothing said afterwards.

    The `>=0.5.7` on the two SGLang recipes is a correctness floor, not a
    preference. A member's id stopped being its URL and became a UUID the
    registry mints at that version (2a098200), so on an older build
    `DELETE /workers/{url}` answers 400 -- a scaled-down member stays in the
    router's registry and keeps taking traffic while GPUStack reports it gone.

    **Reported, not refused**, which is the deliberate difference from the
    cache provider's `versions` next door in `create_model`. That one rejects
    with a 400 because an out-of-range engine there receives injected args it
    cannot parse (`--shutdown-timeout`) and never starts, so refusing costs a
    deployment that was not going to run anyway. Here the group runs, and the
    number may belong to a self-built image with a private version that
    carries the fix; a 400 would break those to prevent a failure they do not
    have.

    Same fail-open as that check, and for the same reason: only a version
    `version_in_range` positively reports as OUT of range counts. None,
    unparseable and unpinned all leave the marker unset -- an exotic version
    string must never be the thing that condemns a deployment. A local version
    or a pre-release is let through on top of that, for the reason
    `_is_self_described_build` gives.
    """
    from packaging.version import Version

    from gpustack.schemas.models import (
        role_takes_no_accelerator,
        role_backend_field,
        get_engine_version,
    )
    from gpustack.server.pd.mode_catalog import pd_mode_for_model
    from gpustack.utils.version import version_in_range

    def _is_self_described_build(pinned_version: str) -> bool:
        """Whether the number describes a build of the user's own, which the
        recipe's floor has no standing to rank.

        The self-built image this check promises not to condemn only gets
        that promise kept when its version fails to parse at all
        (`0.23.0-ascend-router-custom`, `latest`). Two forms that do parse are
        the same situation and were being marked anyway, and both say in PEP
        440's own vocabulary that the version is not the release it sorts next
        to: `+ourfix` means the official 0.5.6 with something of the packager's
        applied on top, and `0.5.7rc1` means a build handed out before 0.5.7
        exists. Either one may already carry the fix `>=0.5.7` is asking for --
        backporting it is exactly why someone cuts a `+local` -- and nothing in
        the string can say whether it does.

        So passing them is the platform admitting it cannot tell, not declaring
        them sound. The marker's claim is "below the declared floor", and a
        number that is not describing the floor's release line was never
        measured against it to begin with.

        `.dev0` lands here too, as a pre-release: packaging counts dev releases
        among them, and a build cut off someone's branch is the same
        unanswerable question an rc is.
        """
        try:
            parsed = Version(pinned_version)
        except Exception:
            # Unparseable already failed open a line below, so nothing that
            # cannot be parsed reaches this predicate. Swallowed regardless,
            # because this must never be the thing that turns a version string
            # the check has always tolerated into a raise mid-reconcile.
            return False
        return parsed.local is not None or parsed.is_prerelease

    disaggregation = getattr(model, "disaggregation", None)
    if disaggregation is None:
        return False

    mode = pd_mode_for_model(model)
    if mode is None or not mode.backend_versions:
        # `custom` declares no range because it injects nothing, and a recipe
        # that has not stated a floor has not claimed one. Both are "no answer",
        # never "compatible".
        return False

    # Engine version ranges describe P/D only. Preserve the deployment
    # baseline for legacy specs; independent engine roles own their version.
    engine_roles = [
        role
        for role in (model.roles or [])
        if not role_takes_no_accelerator(model, role.name)
    ]
    default_version = get_engine_version(model)
    default_image = getattr(model, "image_name", None)
    pinned = {
        get_engine_version(model, role)
        for role in engine_roles
        if not role_backend_field(role, "image_name", default_image)
    }
    if not engine_roles or any(role.backend is None for role in engine_roles):
        if not default_image:
            pinned.add(default_version)

    return any(
        version_in_range(version, mode.backend_versions) is False
        and not _is_self_described_build(version)
        for version in pinned
        if version
    )


def _pd_pairing_roles(model: Model) -> Tuple[Optional[RoleSpec], Optional[RoleSpec]]:
    """This deployment's prefill and decode, or two Nones for anything that is
    not a disaggregated group carrying both."""
    if getattr(model, "disaggregation", None) is None:
        return None, None
    roles = getattr(model, "roles", None) or []
    prefill = next((r for r in roles if r.name == RoleNameEnum.PREFILL.value), None)
    decode = next((r for r in roles if r.name == RoleNameEnum.DECODE.value), None)
    return prefill, decode


def _pairing_unverified(
    model: Model, *, backend_families: Optional[Mapping[str, str]] = None
) -> bool:
    """Whether a pairing factor has an unresolved effective value."""
    if skip_legacy_pairing(model):
        return False
    prefill, decode = _pd_pairing_roles(model)
    if prefill is None or decode is None:
        return False
    return bool(
        undecidable_factors(
            prefill,
            decode,
            getattr(model, "backend_parameters", None),
            model=model,
            backend_families=backend_families,
        )
    )


def _leaves_of(node) -> List:
    """Every host node under `node`."""
    if not node:
        return []
    if not node.children:
        return [node]
    return [leaf for child in node.children for leaf in _leaves_of(child)]


def _pairing_remote(model: Model, instances: Sequence[ModelInstance]) -> bool:
    """Whether *no* request can keep its KV off the network.

    The threshold is zero, not a fraction, and that is the whole design of
    this marker.

    A partial locality is not a misconfiguration — it is the arithmetic of a
    router that pairs at random, where an evenly spread xPxD tops out at 1/x
    however well it was placed. Warning at "below some fraction" would fire on
    every correctly placed 4P4D and teach people to ignore the marker.

    Zero is different in kind: prefill and decode share no host at all, so
    every single transfer crosses the network, and it is reachable by ordinary
    manual selection — pick host A's cards for prefill and host B's for
    decode and nothing today says a word. That is the case worth a marker,
    and on a link without RDMA it is the difference between PD helping and PD
    being strictly worse than not disaggregating.
    """
    locality = pairing_locality(model, instances)
    return locality.value is not None and locality.value == 0


async def _degradation_reasons(
    session: AsyncSession,
    model: Model,
    instances: Sequence[ModelInstance],
    *,
    state: ModelStateEnum,
    ready_replicas: int,
    role_status: Optional[Dict[str, RoleStatus]],
    cache_not_injected: bool,
    cache_reason: Optional[str],
    state_message: Optional[str],
) -> Tuple[List[str], Optional[str]]:
    """Every way this deployment is up but worse than it was asked for.

    Degradations coexist with RUNNING by construction -- `derive_model_state`
    looks at neither the cache nor the ratio -- which is the whole reason they
    are a separate list rather than a state.

    `state` is taken rather than re-derived, and only the ratio reads it.
    Cache degradation comes from running instances' startup snapshots;
    placement and configuration markers can apply before the deployment serves.

    Returns the reasons and a possibly-extended `state_message`: one of them
    (the cache) carries a detail worth putting in front of the user, and
    threading it back is cheaper than a second pass to recover it.
    """
    reasons: List[str] = []

    if _ratio_unmet(
        model, state=state, ready_replicas=ready_replicas, role_status=role_status
    ):
        reasons.append(DegradationReasonEnum.RATIO_UNMET.value)

    if cache_not_injected:
        # A resolved cache the instance could not attach to only makes it
        # slower, so it is a marker and never a lifecycle value.
        reasons.append(DegradationReasonEnum.CACHE_NOT_INJECTED.value)
        detail = "shared cache not injected"
        if cache_reason:
            detail = f"{detail}: {cache_reason}"
        state_message = "; ".join(m for m in (state_message, detail) if m) or None

    if _pairing_remote(model, instances):
        # Placement-only, so it is knowable the moment the members are placed
        # rather than after traffic has shown it. That is the point: on a link
        # without RDMA an all-remote pairing makes PD strictly worse than not
        # disaggregating, and the user should not have to learn that from a
        # TTFT regression.
        reasons.append(DegradationReasonEnum.PAIRING_REMOTE.value)

    if await _gather_unmet(session, model, instances):
        # Says what the spec cannot: the ask is stored, the outcome was not.
        reasons.append(DegradationReasonEnum.GATHER_UNMET.value)

    if _gather_blocked_scale_out(model, instances):
        # The complement of the marker above, and the case that actually
        # happens: `GatherFloorFilter` refusing a member *successfully*. That
        # refusal is the strategy working, which is why it is a marker and not
        # an error -- but it was reported nowhere on the model, so a scale-up
        # that will never complete looked exactly like one still in flight.
        reasons.append(DegradationReasonEnum.GATHER_BLOCKED_SCALE_OUT.value)

    if _engine_version_below_recipe_floor(model):
        # Placement has nothing to do with this one: it is true of the spec
        # from the moment the group is created. What it buys is that the
        # consequence is invisible until it
        # bites -- on SGLang below 0.5.7 a scaled-down member is never removed
        # from the router's registry and goes on taking traffic, which reads as
        # a routing bug and not as a version pin.
        reasons.append(DegradationReasonEnum.ENGINE_VERSION_BELOW_RECIPE_FLOOR.value)

    # Instance events can reach status sync without resolving the engine roles.
    backend_families = (
        await load_model_backend_families(session, model)
        if model.disaggregation is not None
        else {}
    )

    if _pairing_unverified(model, backend_families=backend_families):
        # Spec-only, like the floor above: true from the moment the group is
        # created. It reports an absence rather than a fault -- one role
        # declared a pairing factor, the other went silent, and the silent
        # side's default is not resolvable without the checkpoint or the
        # placement. Worth saying because the pre-check refuses the mismatches
        # it CAN see, so acceptance reads as verification.
        reasons.append(DegradationReasonEnum.PAIRING_UNVERIFIED.value)

    return reasons, state_message


def _ratio_unmet(
    model: Model,
    *,
    state: ModelStateEnum,
    ready_replicas: int,
    role_status: Optional[Dict[str, RoleStatus]],
) -> bool:
    """Whether the deployment is short of the shape it was asked for.

    Reported as a degradation rather than a state, because a deployment short
    of its count **is still serving** — reduced throughput, not an outage.
    That premise is the whole meaning of the marker, and it is why the gate is
    `state == RUNNING`: RUNNING is the one predicate in this module for "can
    this serve" (`_model_is_servable`), so asking it here is asking whether
    the sentence this marker renders is true at all.

    Gated on the state rather than on a count, because a count cannot answer
    it under PD. A 1P1D whose router is down is two RUNNING instances and zero
    service: `ready_replicas` is 2, every arithmetic guard passes, and the
    marker claimed reduced capacity for a group serving nothing — beside a
    PARTIAL state saying the opposite. Not an edge case either: the router is
    created only once every GPU role has a RUNNING member
    (`_role_dependencies`), so that window opens on every PD start.

    For a group the question is per role, since the declared ratio is what
    makes a group a 3P1D rather than a 4P4D, and one role at half staff is
    exactly the case the marker exists to surface.

    Unchanged for a role-less model: `derive_model_state` makes RUNNING
    exactly `ready_replicas > 0` there, which is the guard this replaces.
    """
    if state != ModelStateEnum.RUNNING:
        return False
    if role_status is not None:
        return any(status.ready < status.desired for status in role_status.values())
    return ready_replicas < model.replicas


def _requires_every_member(model: Model) -> bool:
    """Whether this group is servable only at full staffing.

    Guarded rather than read straight through: a role-only deployment
    (multi-role orchestration with no PD) has no `disaggregation` at all, and
    that must mean the default rather than raise.

    Not exposed in the deployment form yet. The semantics live here so that
    the value a user can already set through the API is the value the group
    is judged by -- a stored setting that changes nothing is worse than an
    absent one, because it reads back as if it took effect.
    """
    disaggregation = model.disaggregation
    if disaggregation is None:
        return False
    return disaggregation.readiness == "all"


def derive_model_state(
    model: Model,
    *,
    ready_replicas: int,
    instance_count: int,
    role_status: Optional[Dict[str, RoleStatus]],
    error_count: int,
) -> Tuple[ModelStateEnum, Optional[str]]:
    """Fold one instance scan into the model-level lifecycle value and its
    message (F7 3.1 / 3.2).

    This is an aggregate, not a copy of `ModelInstanceStateEnum`: there are no
    download or start phases here.

    `state` answers one question — can this serve — and nothing else. Being
    up but worse than asked for lives beside it in `degradations`, never
    inside it: a group serving without its shared cache is RUNNING with
    `cache_not_injected`, and a deployment short of its declared replica count
    or role ratio is RUNNING with `ratio_unmet`. That is what lets PARTIAL
    keep one meaning everywhere — members are up and it still cannot serve —
    and lets the servability gate be a plain `state == RUNNING` with no
    per-shape special case.

    Readiness is decided before failure: a deployment with members up is
    serving whatever else has failed, so ERROR is reserved for "nothing is
    ready and something failed". That ordering is what keeps
    `state == RUNNING` equivalent to `ready_replicas > 0` for a role-less
    model, which the servability gate and the `GET /v2/models?state=` filter
    both depend on.
    """
    if role_status is not None:
        # A group is servable when every role has at least one ready member,
        # not when every role is fully staffed: requiring the latter would
        # make a 2P3D deployment unservable for the whole duration of a
        # scale-up (F7 3.1). Falling short of the declared ratio while every
        # role is covered is a degradation, not a lifecycle value.
        #
        # `readiness: all` is the other answer to the same question, for a
        # deployment sized so that a partial group is worse than no group --
        # a ratio tuned to a known load degrades into queueing rather than
        # into reduced throughput. It moves the shortfall from `degradations`
        # into `state`, which is a real behaviour change: the endpoint stops
        # accepting traffic during a scale-up instead of serving through it.
        # Hence per-deployment and defaulting to the forgiving one.
        require_full = _requires_every_member(model)
        roles_missing = sorted(
            name
            for name, status in role_status.items()
            if (status.ready < status.desired if require_full else status.ready == 0)
        )
        if not roles_missing and upstream_registration_ready(model):
            return ModelStateEnum.RUNNING, None
        if ready_replicas > 0:
            # Members up, still not servable — the one meaning PARTIAL has.
            if roles_missing:
                return (
                    ModelStateEnum.PARTIAL,
                    f"roles not ready: {', '.join(roles_missing)}",
                )
            return ModelStateEnum.PARTIAL, "waiting for upstream registration"
        if error_count:
            return (
                ModelStateEnum.ERROR,
                f"{error_count}/{instance_count} members failed",
            )
        return ModelStateEnum.PENDING, None

    # No roles: the backward-compatibility baseline. The model is its own
    # single implicit role, so "every role has a ready member" degenerates to
    # `ready_replicas > 0` — which is therefore exactly when it is RUNNING.
    # PARTIAL is unreachable here on purpose: one ready replica serves, so
    # there is no state in which a role-less model has members up and cannot
    # serve. Short of the requested count is `ratio_unmet`, carried by
    # `sync_model_status`, with the count itself in the message.
    if ready_replicas == 0:
        if error_count:
            # Only ERROR is counted as a failure. UNREACHABLE is a worker
            # comms fault that clears when the worker comes back, so it reads
            # as not-ready-yet, the same way it does per instance today.
            return (
                ModelStateEnum.ERROR,
                f"{error_count}/{instance_count} instances failed",
            )
        return ModelStateEnum.PENDING, None
    if ready_replicas < model.replicas:
        return (
            ModelStateEnum.RUNNING,
            f"{ready_replicas}/{model.replicas} replicas ready",
        )
    return ModelStateEnum.RUNNING, None


def _validated_dial_target(
    host: Optional[str],
    proxy: Optional[str],
    token: Optional[str],
) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    if not host:
        return None, None, None
    try:
        validate_host_address(
            host,
            field_name="worker address",
            block_metadata=True,
            block_private=False,
            block_loopback=True,
            block_unspecified=True,
            block_multicast=True,
        )
    except URLSecurityError:
        logger.warning("Refusing to dial disallowed router host: %r", host)
        return None, None, None
    return host, proxy, token


def _dial_for_worker(
    worker: Optional[Worker], fallback: Optional[str]
) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    if worker is None:
        return _validated_dial_target(fallback, None, None)
    proxy = worker.get_proxy_address()
    if proxy:
        return _validated_dial_target(fallback, proxy, worker.token)
    return _validated_dial_target(worker.get_dial_address() or fallback, None, None)


async def _load_workers_by_id(
    session: AsyncSession, worker_ids: Set[int]
) -> Dict[int, Worker]:
    if not worker_ids:
        return {}
    try:
        rows = (
            await session.exec(select(Worker).where(Worker.id.in_(sorted(worker_ids))))
        ).all()
        return {worker.id: worker for worker in rows if worker.id is not None}
    except Exception as e:
        logger.debug(
            "Could not batch-load workers %s for router dialing: %s",
            sorted(worker_ids),
            e,
        )
        return {}


async def _router_dial(
    session: AsyncSession,
    router_instance: ModelInstance,
    workers_by_id: Optional[Mapping[int, Worker]] = None,
) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """`(host, proxy, token)`: how to reach this router.

    `host` is what goes in front of the port, and the two paths want different
    answers:

    - Through the tunnel proxy the request leaves from the WORKER's own side,
      so the worker's `ip` is exactly what resolves there.
    - Direct, the server has to route to the worker itself, and `ip` is
      routinely an address only that worker's network can reach. Measured on a
      cloud worker whose `ip` was a VPC address: every `GET /workers` failed
      to read the registry while the same router answered on the worker's
      `advertise_address`, so the group never got its members registered and
      served 503s while every member reported RUNNING.

    Direct is also the answer for a worker not in `tunnel` mode and for a
    worker row that cannot be loaded — dialling direct is what the product did
    before the proxy existed, so an unreadable row degrades to the old
    behaviour rather than to no attempt at all. Such a row falls back to the
    instance's own `worker_ip`, the only address left once the worker is
    unreadable.

    The token comes back with the address because the proxy authenticates
    every request it forwards. Returning the address alone would produce a
    hop that answers 401, which `reconcile` cannot tell apart from a router
    whose registry is unreadable — and that reading is what orders a router
    restart, so a missing credential would present as a restart loop.
    """
    fallback = router_instance.worker_ip
    if not router_instance.worker_id:
        return _validated_dial_target(fallback, None, None)
    if workers_by_id is not None:
        return _dial_for_worker(workers_by_id.get(router_instance.worker_id), fallback)
    try:
        worker = await Worker.one_by_id(session, router_instance.worker_id)
    except Exception as e:
        logger.debug(
            "Could not load worker %s for the router's address: %s",
            router_instance.worker_id,
            e,
        )
        return _validated_dial_target(fallback, None, None)
    return _dial_for_worker(worker, fallback)


async def _record_static_router_membership(
    session, model, instances, encoder_reason=None, *, policy_model=None
):
    """Keep stale startup metadata out of the deployment's RUNNING state."""
    from gpustack.server.pd.router_membership import (
        expected_router_peers,
        MEMBERSHIP_REFRESH_REASON,
        recorded_router_peers,
        router_refresh_ready,
        router_worker_ips,
        tracks_startup_encoder,
    )

    routers = pd_membership.router_instances(instances)
    reason = "waiting for router startup after membership update"
    ok = bool(routers)
    worker_ips = await router_worker_ips(session, model.cluster_id) if routers else {}
    include_encoder = tracks_startup_encoder(model)
    owner_model = policy_model if policy_model is not None else model
    handover = hands_over_routers(owner_model, model)
    live_peers = (
        {
            (i.id, i.restart_count or 0)
            for i in instances
            if i.state == ModelInstanceStateEnum.RUNNING and i.deleted_at is None
        }
        if handover
        else set()
    )
    stale: Optional[bool] = None
    for router in routers:
        snapshot = await expected_router_peers(
            session,
            model,
            instances,
            router.group_id,
            worker_ip_by_id=worker_ips,
            include_encoder=include_encoder,
        )
        previous = recorded_router_peers(router, include_encoder=include_encoder)
        if previous != snapshot:
            if (
                previous is not None
                and all(peer in snapshot for peer in previous)
                and not router_refresh_ready(
                    model, snapshot, previous, include_encoder=include_encoder
                )
            ):
                # The existing peers still serve while pure scale-out waits.
                continue
            if stale is None:
                stale = bool(await model_members_stale(session, model, instances))
            if (
                handover
                and previous
                and not stale
                and all(
                    (peer.get("id"), peer.get("restart_count", 0)) in live_peers
                    for peer in previous
                )
            ):
                # With allow_router_restart enabled, this router keeps serving
                # its still-running (or draining) peers while its successor starts.
                continue
            ok = False
            reason = MEMBERSHIP_REFRESH_REASON
            if stale:
                reason = (
                    "router membership changed; stop the deployment, wait for "
                    "all instances to be removed, then start it to apply configuration"
                )
            break
    pd_membership.record(
        model.id,
        _with_encoder_wait(
            pd_membership.MembershipOutcome(ok=ok, reason=None if ok else reason),
            encoder_reason,
        ),
    )


def _with_encoder_wait(
    outcome: "pd_membership.MembershipOutcome", encoder_reason: Optional[str]
) -> "pd_membership.MembershipOutcome":
    """Hold the group back while SGLang Encoders are still being registered.

    The P/D outcome is kept underneath rather than replaced: its stale-member
    reason and, above all, its `unreadable` streak are what the router
    restart path reads, and an Encoder wait says nothing about whether the
    router itself answers.
    """
    if not encoder_reason:
        return outcome
    return pd_membership.MembershipOutcome(
        ok=False,
        reason="; ".join(
            reason for reason in (encoder_reason, outcome.reason) if reason
        ),
        registered=outcome.registered,
        unreadable=outcome.unreadable,
        unreadable_router_ids=outcome.unreadable_router_ids,
        retry_encoder_registration=True,
    )


async def _reconcile_router_membership(
    session: AsyncSession,
    model: Model,
    instances: List[ModelInstance],
    *,
    policy_model: Optional[Model] = None,
) -> None:
    """Tell every running router of this group who its members are.

    Records the outcome for `upstream_registration_ready`, which is what keeps
    a group whose registration failed out of RUNNING — it stays PARTIAL with
    the router's own words instead of claiming to serve.

    Router transport failures are recorded and retried on the next pass.
    Database lookup errors propagate so the caller can roll back its transaction.
    """
    from gpustack.server.pd.mode_catalog import pd_mode_for_model

    if model.disaggregation is None:
        pd_membership.forget(model.id)
        return

    from gpustack.schemas.pd_modes import PDRouterMembershipUpdateEnum
    from gpustack.server.pd.router_membership import membership_policy

    mode = pd_mode_for_model(model)
    # An Encoder still waiting for registration keeps the group out of
    # RUNNING, but does not stop the P/D side from being reconciled: a stale
    # Prefill or Decode must still leave the router, and the router's own
    # read-back is what the restart streak is measured on.
    encoder_reason = None
    if (
        model.disaggregation.topology == "epd"
        and mode
        and mode.name in ("sglang-mooncake", "sglang-nixl")
    ):
        from gpustack.server.pd.sglang_epd import reconcile_sglang_encoders

        prefill_worker_ids = {
            worker_id
            for instance in instances
            if getattr(instance, "group_id", None)
            and instance.role == "prefill"
            and (worker_id := getattr(instance, "worker_id", None)) is not None
        }
        prefill_workers = (
            await _load_workers_by_id(session, prefill_worker_ids)
            if session is not None and prefill_worker_ids
            else {}
        )

        async def _prefill_dial(
            dial_session: AsyncSession, prefill_instance: ModelInstance
        ) -> Tuple[Optional[str], Optional[str], Optional[str]]:
            worker_id = getattr(prefill_instance, "worker_id", None)
            return await _router_dial(
                dial_session,
                prefill_instance,
                workers_by_id=prefill_workers if worker_id in prefill_workers else None,
            )

        encoder_reason = await reconcile_sglang_encoders(
            session, model, instances, _prefill_dial
        )
    if mode and mode.router and mode.router.adapter == "motor_v1":
        from gpustack.server.pd.motor_membership import reconcile_motor_router

        await reconcile_motor_router(session, model, instances, _router_dial)
        return

    policy = membership_policy(model)
    if policy == PDRouterMembershipUpdateEnum.RESTART:
        await _record_static_router_membership(
            session,
            model,
            instances,
            encoder_reason=encoder_reason,
            policy_model=policy_model,
        )
        return
    if policy == PDRouterMembershipUpdateEnum.MANUAL:
        if encoder_reason:
            pd_membership.record(
                model.id,
                _with_encoder_wait(
                    pd_membership.MembershipOutcome(ok=True), encoder_reason
                ),
            )
        else:
            pd_membership.forget(model.id)
        return

    await _reconcile_dynamic_router_membership(
        session, model, instances, mode, encoder_reason=encoder_reason
    )


async def _router_membership_due(
    session: AsyncSession, model: Model
) -> Optional[float]:
    if (
        model.replicas == 0
        or model.disaggregation is None
        or model.deleted_at is not None
    ):
        return None
    if model.pd_revision_state is not None:
        instances = await ModelInstance.all_by_field(session, "model_id", model.id)
        members = [instance for instance in instances if instance.group_id]
        try:
            model = await load_pd_execution_model(
                session, model, execution_revision_id(model, members)
            )
        except ConflictException:
            return None
    return pd_membership.reconcile_after(model)


async def _reconcile_dynamic_router_membership(
    session: AsyncSession,
    model: Model,
    instances: List[ModelInstance],
    mode,
    encoder_reason: Optional[str] = None,
) -> None:
    from gpustack.server.pd.router_membership import router_worker_ips

    mode_name = model.disaggregation.mode.value
    routers = pd_membership.router_instances(instances)
    if not routers:
        pd_membership.record(
            model.id,
            _with_encoder_wait(
                pd_membership.MembershipOutcome(
                    ok=False, reason="no router is running yet"
                ),
                encoder_reason,
            ),
        )
        return

    # `sync_model_status` runs on every Model event AND every ModelInstance
    # event, so a group coming up fires this several times per member while
    # the answer changes once. `reconcile` is built to cost one read when
    # nothing has changed, but that read rides the same forward proxy the
    # gateway uses on a `tunnel` worker and waits up to `_TIMEOUT_SECONDS` per
    # router -- so the cheap case is still seconds on the critical path of
    # status convergence, repeated per event. Skipped only on what was
    # OBSERVED: `note_settled` runs after a read-back that agreed, never after
    # a failure, and the confirmation ages out so a router that came back
    # empty is still found. Skipping records nothing, which leaves the last
    # observed outcome standing -- the right answer, since it is still the
    # last thing anyone actually saw.
    managed = mode_name.startswith("vllm-") and any(
        getattr(getattr(item, "distributed_servers", None), "workloads", None)
        is not None
        for item in instances
    )
    worker_ips = await router_worker_ips(session, model.cluster_id) if managed else None
    members_by_group = defaultdict(list)
    routers_by_group = defaultdict(list)
    for instance in instances:
        members_by_group[getattr(instance, "group_id", None)].append(instance)
    for router in routers:
        routers_by_group[getattr(router, "group_id", None)].append(router)

    fingerprint = "\n".join(
        sorted(
            pd_membership.membership_fingerprint(
                mode_name,
                pd_membership.desired_members(
                    model, members_by_group[group], worker_ips
                ),
                group_routers,
                instances=members_by_group[group],
                worker_ip_by_id=worker_ips,
            )
            for group, group_routers in routers_by_group.items()
        )
    )
    # An Encoder wait has to be recorded even when the P/D side is settled.
    if not encoder_reason and pd_membership.settled(model.id, fingerprint):
        return

    # Every router, and the worst outcome wins: one router with an empty
    # registry serves 503s while another serves fine, and a group is only
    # servable when the thing in front of it is.
    worst = None
    unreadable_router_ids = []
    for router_instance in routers:
        # Per router, because both the proxy and the address belong to the
        # WORKER the router runs on: a `tunnel` worker only ever dials out, so
        # the server cannot reach the router's port directly and every call in
        # `reconcile` has to ride the same forward proxy the gateway uses for
        # that worker's model instances. Off the tunnel the server dials the
        # worker itself, where the address it has to use is the one the worker
        # publishes for outside access rather than the one it sees itself at.
        host, proxy, proxy_token = await _router_dial(session, router_instance)
        address = (
            f"{router_peer_url_host(host)}:{router_instance.port}" if host else None
        )
        model_identity = (model.id, getattr(model, "updated_at", None))
        router_identity = (
            router_instance.id,
            router_instance.worker_id,
            getattr(router_instance, "restart_count", 0) or 0,
            router_instance.port,
            getattr(router_instance, "group_id", None),
        )
        try:
            if session is not None:
                await session.commit()
            outcome = await pd_membership.reconcile(
                model,
                mode,
                members_by_group[router_identity[-1]],
                address,
                proxy=proxy,
                proxy_token=proxy_token,
                **(
                    {
                        "peer_snapshot": router_instance.router_peer_snapshot,
                        "worker_ip_by_id": worker_ips,
                    }
                    if managed
                    else {}
                ),
            )
            if outcome.ok and outcome.peer_snapshot is not None:
                if not await _persist_router_peer_snapshot(
                    session, model_identity, router_identity, outcome.peer_snapshot
                ):
                    outcome = pd_membership.MembershipOutcome(
                        ok=False, reason="PD membership changed during router read-back"
                    )
        except Exception as e:
            logger.warning(
                "Router membership reconcile failed for model %s at %s: %s",
                model.name,
                address,
                e,
            )
            outcome = pd_membership.MembershipOutcome(
                ok=False, reason=f"membership reconcile raised: {e}"
            )
        if outcome.unreadable:
            unreadable_router_ids.append(router_instance.id)
        if worst is None or (outcome.ok, not outcome.unreadable, not outcome.reason) < (
            worst.ok,
            not worst.unreadable,
            not worst.reason,
        ):
            worst = outcome
    if worst is not None:
        worst.unreadable_router_ids = unreadable_router_ids
        if worst.ok and not worst.reason:
            pd_membership.note_settled(model.id, fingerprint)
        pd_membership.record(
            model.id,
            _with_encoder_wait(_explain_unreadable(model, worst), encoder_reason),
        )


async def _persist_router_peer_snapshot(
    session, model_identity, router_identity, snapshot
):
    """Write an HTTP observation only while its model, router and peers still match.

    Replacement routers publish readiness before the deployment restart guard clears.
    A stopping router is fenced by its drain marker and runtime identity.
    """
    from gpustack.server.pd.router_membership import router_worker_ips

    try:
        model = await Model.one_by_id(
            session, model_identity[0], for_update=True, refresh=True
        )
        members = await ModelInstance.all_by_field(
            session, "model_id", model_identity[0], for_update=True, refresh=True
        )
        current = next(
            (item for item in members if item.id == router_identity[0]), None
        )
        if (
            model is None
            or model.deleted_at is not None
            or model.updated_at != model_identity[1]
            or model.replicas == 0
            or current is None
            or current.deleted_at is not None
            or current.role != RoleNameEnum.ROUTER.value
            or current.draining_since is not None
            or current.state != ModelInstanceStateEnum.RUNNING
            or (
                current.id,
                current.worker_id,
                current.restart_count or 0,
                current.port,
                current.group_id,
            )
            != router_identity
        ):
            await session.commit()
            return False
        worker_ips = await router_worker_ips(session, model.cluster_id)
        group_members = [
            member for member in members if member.group_id == current.group_id
        ]
        if pd_membership.desired_member_snapshot(group_members, worker_ips) != snapshot:
            await session.commit()
            return False
        if current.router_peer_snapshot != snapshot:
            await ModelInstanceService(session).update(
                current, {"router_peer_snapshot": snapshot}
            )
        else:
            await session.commit()
        return True
    except Exception:
        await session.rollback()
        raise


def _explain_unreadable(
    model: Model, outcome: "pd_membership.MembershipOutcome"
) -> "pd_membership.MembershipOutcome":
    """Re-word an unreadable registry according to what happens next.

    The bare reason — "the member list could not be read" — is the same
    sentence whether the platform is about to recreate the router, has already
    tried and got nowhere, or has been told not to try at all. Those are three
    different situations for whoever is watching the deployment, so each gets
    its own account; anything else is returned untouched.
    """
    if not outcome.unreadable:
        return outcome

    if pd_membership.restarts_exhausted(model.id):
        # The message changes because the suspicion does. Up to here
        # "unreadable" could have been a wedged router, and the repair was to
        # restart it. Having restarted it and read nothing, what is left is
        # the path: the server cannot reach the router's port. On a
        # `tunnel`-mode worker that is the proxy — the only route inward —
        # and no further restart can discover that for the operator.
        reason = (
            "the router's member list cannot be read from the server, "
            "and restarting the router did not change that — so the "
            "router's port is not reachable rather than the process "
            "being stuck. On a worker in `tunnel` proxy mode the only "
            "route inward is the server's proxy port; check that it is "
            "running and that the worker's tunnel is connected."
        )
    elif not model.restart_on_error:
        # Say that the repair exists and was not taken, rather than leaving
        # a group parked with no account of why. Without this the deployment
        # reads the same whether the platform is about to recreate the router
        # or has decided not to.
        reason = (
            "the router's member list could not be read. Recreating the "
            "router is what usually repairs this, and the platform did NOT "
            "do it because this deployment has «restart on error» off — so "
            "the group stays as it is. After inspecting it, stop the deployment, "
            "wait for all instances to be removed, then start it."
        )
    else:
        return outcome

    return pd_membership.MembershipOutcome(
        ok=False,
        unreadable=True,
        unreadable_router_ids=outcome.unreadable_router_ids,
        reason=reason,
        registered=outcome.registered,
    )


async def _restart_unreachable_routers(
    session: AsyncSession, model: Model, instances: Sequence[ModelInstance]
) -> None:
    """Delete the router members so convergence recreates them.

    Deleting rather than restarting in place: the router's command line is
    rendered from its peers' live addresses at creation, so a recreated router
    picks up the current ones — which is also the repair for the case this
    path exists for, a member whose port changed under a router that still
    holds its previous address.
    """
    eligible = [
        instance
        for instance in instances
        if instance.role == RoleNameEnum.ROUTER.value
        and instance.state == ModelInstanceStateEnum.RUNNING
        and instance.draining_since is None
        and pd_membership.should_restart_router(model.id, instance.id)
        and (
            instance.pd_revision_id is None or bound_member_may_launch(model, instance)
        )
    ]
    if not eligible:
        return
    for instance in eligible:
        logger.warning(
            "Router %s of model %s has been unreachable for %d passes; "
            "deleting it so a fresh one is created with the group's current "
            "member addresses.",
            instance.name,
            model.name,
            pd_membership.RESTART_AFTER_UNREADABLE_PASSES,
        )
        try:
            await ModelInstanceService(session).delete(instance)
            # Only the recreated routers start a fresh streak; another router still
            # counting toward its own threshold keeps its count.
            pd_membership.note_restart_ordered(model.id, [instance.id])
        except Exception as e:
            logger.warning("Could not delete router %s: %s", instance.name, e)


async def sync_model_status(session: AsyncSession, model: Model) -> bool:  # noqa: C901
    """
    Synchronize the model's server-owned status from its instances.

    The single owner of every status field on the Model row: the
    counter, the lifecycle, the per-role detail and the degradation markers
    are four different questions about the same scan, so one scan answers
    them, one change gate writes them and one transaction commits them.
    Nothing else writes them.

    Returns True if the model row was updated (and the session was committed).
    """

    if model.deleted_at is not None:
        return False

    # Any PD deployment dials its routers below, so its row can change under
    # this pass; the intent is rechecked under the row lock before writing.
    intent = (
        _replica_sync_intent(model)
        if model.disaggregation is not None
        or model.pd_revision_state is not None
        or model.restarting_since is not None
        else None
    )
    instances = await ModelInstance.all_by_field(session, "model_id", model.id)

    members = [i for i in instances if getattr(i, "group_id", None)]
    plan_conflict: Optional[str] = None
    try:
        runtime_model = await load_pd_execution_model(
            session, model, execution_revision_id(model, members)
        )
    except ConflictException as exc:
        runtime_model = model
        plan_conflict = exc.message

    # `ready_replicas` keeps its exact pre-PD meaning: a plain count of
    # RUNNING instances, router included. `exporter.py` publishes it as
    # `model_running_instances`, so it is a counter and nothing else —
    # servability is `state`, per-role detail is `role_status`.
    ready_replicas: int = 0
    ready_by_role: Dict[str, int] = {}
    draining_by_role: Dict[str, int] = {}
    error_count: int = 0
    cache_not_injected: bool = False
    cache_reason: Optional[str] = None
    for instance in instances:
        draining = instance.draining_since is not None
        if instance.role and draining:
            draining_by_role[instance.role] = draining_by_role.get(instance.role, 0) + 1
        if instance.state == ModelInstanceStateEnum.RUNNING:
            # For a group the model-level count is a plain count of RUNNING
            # instances, router and draining members included:
            # `model_running_instances` publishes it. For a role-less model
            # `derive_model_state` reads it as servability, and a draining
            # replica receives no requests.
            if instance.role or not draining:
                ready_replicas += 1
            # The per-role one does not: a draining member left the router's
            # member list when its window opened, so it is running without
            # being reachable. Counting it as ready is what made a role scaled
            # from 3 to 2 report `3 / 2` until the window closed.
            if instance.role and not draining:
                ready_by_role[instance.role] = ready_by_role.get(instance.role, 0) + 1
        elif instance.state == ModelInstanceStateEnum.ERROR:
            error_count += 1
        # Only a running engine can be degraded by missing its shared cache.
        # Before startup, the snapshot is provisional: placement supplies the
        # worker, and cache readiness can refresh it before the engine starts.
        if (
            instance.state == ModelInstanceStateEnum.RUNNING
            and instance.cache_config is not None
            and not instance.cache_config.injected
        ):
            cache_not_injected = True
            if cache_reason is None:
                cache_reason = instance.cache_config.reason

    role_status: Optional[Dict[str, RoleStatus]] = None
    if runtime_model.roles:
        # `desired` can only come from `roles[].replicas`: an instance that was
        # never created has no state, so the ratio is not derivable from the
        # scan alone (F7 3.2). `ready` is counted per role out of the same
        # scan.
        #
        # A group is one generation at a time -- no blue-green -- so
        # counting a role across the model's instances is counting it within
        # the live `group_id`. If that ever stops being true, scoping the
        # count to a generation belongs right here.
        role_status = {
            role.name: RoleStatus(
                desired=role.replicas,
                ready=ready_by_role.get(role.name, 0),
                draining=draining_by_role.get(role.name, 0),
            )
            for role in runtime_model.roles
        }

    # Reconcile BEFORE deriving the state. A router process that is up is
    # not the same as a router that can serve: what its registry already holds
    # is version-dependent and has to be read rather than assumed (see fact 2
    # in `pd_membership`), and a member this group adds through the API takes
    # traffic only once the router's own read-back reports it. Deriving RUNNING
    # first and registering after would publish an upstream that cannot serve.
    #
    # The catalog chooses API read-back or comparison with startup peers.
    # Static membership changes stay PARTIAL until a replacement router starts.
    #
    # Router reconciliation is network I/O, and Motor control runs on its own
    # sessions that lock this Model row. So no transaction stays open across
    # it: everything above only read, and callers commit their own writes
    # before handing over the session.
    if plan_conflict is not None:
        pd_membership.record(
            model.id,
            pd_membership.MembershipOutcome(ok=False, reason=plan_conflict),
        )
    else:
        if runtime_model.disaggregation is not None:
            await session.commit()
        await _reconcile_router_membership(
            session, runtime_model, instances, policy_model=model
        )

    # The one failure a restart can fix, and only after it has persisted.
    #
    # The shipped recipes run ONE router per group and it is the gateway's only
    # upstream, so recreating it interrupts the whole group until the
    # replacement is up and has finished probing its peers. That price is worth
    # paying only when the router is not answering at all, which is what
    # `unreadable` means; a router that refuses a member is alive and
    # disagreeing, and the replacement would be handed the same members to
    # refuse again.
    #
    # And only when the deployment asked to be repaired at all.
    # `restart_on_error` is the deployment's answer to "recover by yourself or
    # stop and let me look", and recreating the router is a recovery like any
    # other — more disruptive than most, since the replacement is a NEW member
    # with a fresh name and a zeroed restart count, which is precisely why a
    # group with the switch off looked like it was restarting forever and
    # never settled into a state anyone could inspect. With it off the group
    # stays where it failed and says why; `POST /{id}/restart` is the manual
    # way out.
    if runtime_model.restart_on_error and pd_membership.should_restart_router(model.id):
        if intent is not None and not await _lock_replica_sync_intent(
            session, model, intent
        ):
            return False
        await _restart_unreachable_routers(session, model, instances)

    state, state_message = derive_model_state(
        runtime_model,
        ready_replicas=ready_replicas,
        instance_count=len(instances),
        role_status=role_status,
        error_count=error_count,
    )

    membership = membership_outcome_for(model.id)
    router_role = find_role(runtime_model, RoleNameEnum.ROUTER)
    if (
        state == ModelStateEnum.PARTIAL
        and membership
        and not membership.ok
        and router_role is not None
        and _dependencies_ready(runtime_model, router_role, instances)
    ):
        state_message = (
            "; ".join(
                message for message in (state_message, membership.reason) if message
            )
            or None
        )
    if (
        plan_conflict
        and model.replicas > 0
        and plan_conflict not in (state_message or "")
    ):
        state_message = (
            "; ".join(message for message in (state_message, plan_conflict) if message)
            or None
        )

    reasons, state_message = await _degradation_reasons(
        session,
        model,
        instances,
        state=state,
        ready_replicas=ready_replicas,
        role_status=role_status,
        cache_not_injected=cache_not_injected,
        cache_reason=cache_reason,
        state_message=state_message,
    )
    degradations = reasons or None

    # `stale`: the running members predate the config they are shown with.
    # Orthogonal to `state` — a stale group is usually still serving, which is
    # exactly what makes it worth surfacing: without it, a user who edits a
    # config and sees the model still RUNNING has no way to learn the edit has
    # not taken effect: changing `Model.env` returns the new value from the
    # API while `StartedAt` never moves.
    #
    # Only members that carry a digest count. A row created before this column
    # existed has None, and reading that as "differs" would mark every
    # pre-upgrade model stale on the first pass after an upgrade.
    stale = await model_members_stale(session, model, instances)

    # Old managed rows retain the guard until their stop barrier is retired.
    # With no pending stop, serving or disabling the deployment releases it.
    restarting_since = model.restarting_since
    pending_stop = any(
        has_model_instance_stop_barrier(instance)
        and instance.draining_since is not None
        and not is_replica_drain(model, instance, instances)
        for instance in instances
    )
    if not pending_stop and (model.replicas == 0 or state == ModelStateEnum.RUNNING):
        restarting_since = None

    pd_state = pd_state_after_reconcile(model, instances, state)
    if (
        model.ready_replicas != ready_replicas
        or model.state != state
        or model.state_message != state_message
        or model.role_status != role_status
        or model.stale != stale
        or model.degradations != degradations
        or model.restarting_since != restarting_since
        or model.pd_revision_state != pd_state
    ):
        # Router reconciliation can await network I/O. Recheck deployment
        # intent under the parent lock before updating lifecycle fields.
        if intent is not None and not await _lock_replica_sync_intent(
            session, model, intent
        ):
            return False
        model.ready_replicas = ready_replicas
        model.state = state
        model.state_message = state_message
        model.role_status = role_status
        model.stale = stale
        model.degradations = degradations
        model.restarting_since = restarting_since
        model.pd_revision_state = pd_state
        await ModelService(session).update(model)
        updated = True
    else:
        updated = False

    # After the state is settled, not inside the gate above: the target has
    # to be corrected even on a pass that found the model unchanged, because
    # the case this exists for is exactly "the model is right and the target
    # is not". Gating it on `updated` would reproduce the edge-triggered
    # behaviour it replaces.
    try:
        await reconcile_route_target_states(session, model)
    except Exception as e:
        # A target left stale is a routing outage, but so is a status pass that
        # raises: this is a repair, and it must not be able to break the thing
        # it rides on.
        logger.warning(
            "Could not re-derive route target states for model %s: %s",
            model.name,
            e,
        )

    return updated


async def get_cluster_registry(
    session: AsyncSession, cluster_id: int
) -> Optional[McpBridgeRegistry]:
    # Resolve the cluster's SYSTEM principal via the inverse FK
    # (``Cluster.system_principal_id``) — that link replaces the old
    # ``User.cluster_id`` lookup after the FK direction was inverted.
    cluster = await Cluster.one_by_id(session, cluster_id)
    if cluster is None or cluster.system_principal_id is None:
        return None
    cluster_principal = await Principal.one_by_id(session, cluster.system_principal_id)
    if cluster_principal is None or is_default_cluster_principal(cluster_principal):
        return None
    cluster_registry = mcp_handler.cluster_registry(cluster)
    if cluster_registry is None:
        return None
    return cluster_registry


async def ensure_route_generic_proxy_router_config(
    cfg: Config,
    model_route: ModelRoute,
    effective_name: str,
    extensions_api: ExtensionsHigressIoV1Api,
    alias_enabled: bool,
):
    """
    Reconcile the single aliasNameMapping entry that maps this route's id to
    its effective model name. The entry is what ``/model/proxy/<route_id>/...``
    resolves through, and what the route-id half of a self-routing video job
    id resolves through (``mcp_handler.async_video_regexes``); the caller
    decides whether either applies (``mcp_handler.route_alias_enabled``).
    When ``alias_enabled`` is False the entry is removed and other routes are
    untouched.

    ``effective_name`` is the fully-qualified model name including the
    Org name prefix (e.g. ``org1/qwen3-0.6b``) for non-platform Orgs;
    platform Org keeps the unprefixed ``model_route.name``.
    """
    route_name = effective_name if alias_enabled else None
    await mcp_handler.ensure_wasm_plugin(
        api=extensions_api,
        name=mcp_handler.gpustack_generic_proxy_router_name,
        namespace=cfg.gateway_namespace,
        spec_diff=partial(
            mcp_handler.generic_proxy_router_diff_spec,
            route_id=model_route.id,
            route_name=route_name,
        ),
    )


def model_served_names(model: Model) -> Set[str]:
    """Every name a deployment serves: its own, and each LoRA adapter's.

    The LoRA names are the ``<base>:<lora>`` form the LoRA child route's
    target carries as its ``overridden_model_name``, which is what the
    gateway's own rewrite writes into the request body — so they are the
    names the deployment's ai-proxy entry has to map to themselves.
    """
    names = {model.name}
    names.update(
        lora_route_name_for(model.name, entry.lora_name)
        for entry in normalized_lora_list(model)
    )
    return names


_AI_PROXY_DIGEST_SECONDS = 300


async def sync_model_ai_proxy(
    cfg: Config,
    session: AsyncSession,
    extensions_api: ExtensionsHigressIoV1Api,
    model_id: int,
    synced_cache: Optional[Dict[int, str]] = None,
    preserve_existing_services: bool = False,
) -> None:
    """Reconcile ONE deployment's ai-proxy entry.

    The content is a pure function of the deployment — its instances'
    registries, its cluster's registration token, its anthropic selector,
    and the names it serves. Those names enter as the entry's
    ``modelMapping``: ai-proxy picks the entry by the cluster the request is
    delivered to, so the mapping is what makes the model name follow
    delivery instead of the version of the rewrite the gateway happened to
    apply. The rewrite itself stays on the mapper/lb CR — the entry only
    decides what a name that reached this deployment becomes.

    The route reference read is an EXISTENCE gate only: no non-deleted
    target means no rule (and the provider goes unreferenced); one target or
    many, aliased or not, produce the identical rule. Legacy per-route
    entries never ride this write — the startup cleanup pass retires
    them wholesale, which trades a bounded upgrade window for the
    absence of retirement races between sibling deployments.

    The caller is the Model controller: model and instance events own
    the ai-proxy CR, and route CRUD enqueues the affected models when a
    reference appears or disappears (see notify_model_ai_proxy_change).
    A deployment edit that changes the names it serves — an adapter added,
    removed or renamed — arrives as a model event, so the entry is rebuilt
    with it.
    """
    owned_provider_ids = {mcp_handler.model_ai_proxy_provider_id(model_id)}

    group: Optional[mcp_handler.ModelAIProxyGroup] = None
    model = await Model.one_by_id(session, model_id)
    targets = await ModelRouteTarget.all_by_field(session, "model_id", model_id)
    # Any non-deleted target counts as a reference: the route controller can
    # add an UNAVAILABLE target's service to the ingress before the target
    # flips ACTIVE, so the rule has to exist by then or requests reaching the
    # new service pass through without upstream credential injection.
    referenced_targets = [target for target in targets if target.deleted_at is None]
    # The legacy per-route ids are retired wholesale by the startup
    # cleanup pass (see cleanup_ai_proxy_config); retiring them here
    # instead would race sibling deployments' reconciles on shared
    # routes.
    if model is not None and model.deleted_at is None:
        if referenced_targets:
            service_names = await calculate_model_ai_proxy_services(session, model)
            if service_names:
                # The engine dialect and priority direction must describe the same
                # running generation, even when priority translation is disabled.
                execution_model = await serving_model(session, model) or model
                backend_families = await load_model_backend_families(
                    session, execution_model
                )
                backend_seeds = None
                if (
                    execution_model is model
                    and model.request_priority_mode != RequestPriorityModeEnum.OFF
                ):
                    backend_seeds = await load_model_backend_seeds(session, model)
                mcp_handler.log_request_priority_warnings(
                    execution_model, backend_families, backend_seeds
                )
                group = mcp_handler.ModelAIProxyGroup(
                    model_id=model.id,
                    api_tokens=await cluster_registration_tokens(
                        session, model.cluster_id
                    ),
                    native_anthropic_api=model.native_anthropic_api,
                    engine=mcp_handler.model_ai_proxy_engine(
                        execution_model, backend_families
                    ),
                    request_priority_target=mcp_handler.request_priority_target(
                        execution_model, backend_families, backend_seeds
                    ),
                    base_model_name=model.name,
                    served_names=model_served_names(model),
                )
                group.service_names.update(service_names)

    expected_providers, expected_match_rules = mcp_handler.model_ai_proxy_plugin_spec(
        groups=[group] if group is not None else [],
    )
    is_gone = model is None or model.deleted_at is not None
    digest: Optional[str] = None
    if synced_cache is not None:
        digest = json.dumps(
            {
                # Someone else may change the plugin as well, so a write is only
                # relied on for a while.
                "period": int(time.monotonic() // _AI_PROXY_DIGEST_SECONDS),
                "providers": expected_providers,
                "rules": [
                    r.model_dump(exclude_none=True) if hasattr(r, "model_dump") else r
                    for r in expected_match_rules
                ],
            },
            sort_keys=True,
        )
        if synced_cache.get(model_id) == digest:
            if is_gone:
                synced_cache.pop(model_id)
            return
        # What the gateway holds is unknown until the write went through.
        synced_cache.pop(model_id, None)
    await mcp_handler.ensure_wasm_plugin(
        api=extensions_api,
        name=mcp_handler.gpustack_ai_proxy_name,
        namespace=cfg.gateway_namespace,
        spec_diff=partial(
            mcp_handler.ai_proxy_diff_spec,
            expected_providers=expected_providers,
            expected_match_rules=expected_match_rules,
            owned_provider_ids=owned_provider_ids,
            cfg=cfg,
            preserve_existing_services=preserve_existing_services,
        ),
    )
    # Nothing is remembered of a deployment that is gone: its id could come back
    # with a restored database, and the entries would pile up. Additive passes
    # also leave the cache unset because they may preserve retired services that
    # the exact pass afterwards still needs to prune.
    if digest is not None and not is_gone and not preserve_existing_services:
        synced_cache[model_id] = digest


async def sync_gateway(
    session: AsyncSession,
    event: Event,
    cfg: Config,
    model_route: ModelRoute,
    networking_api: k8s_client.NetworkingV1Api,
    extensions_api: ExtensionsHigressIoV1Api,
    istio_networking_api: NetworkingIstioIoV1Alpha3Api,
    schedule_reconcile: Optional[Callable[[int, float], None]] = None,
):
    event_type = event.type
    model_route_from_db = await ModelRoute.one_by_id(
        session,
        model_route.id,
        options=[selectinload(ModelRoute.route_targets)],
    )
    if model_route_from_db is not None and event.type != EventType.DELETED:
        # The reconcile-side refresh of the decision image contract: the
        # writes that have no route API path of their own (a provider
        # deleted or retyped under its targets, a target cascading away)
        # land here through the route event, and the periodic resync covers
        # the rest. Write-on-difference, so a healthy route is left alone.
        await refresh_decision_image_input(session, model_route.id)
    destinations = []
    fallback_destinations = []
    if not model_route_from_db:
        event_type = EventType.DELETED
    if event.type != EventType.DELETED:
        destinations, fallback_destinations = await calculate_destinations(
            session, model_route
        )
    # Effective model name = `<owner-name>/<route.name>` for non-platform
    # Orgs (so two Orgs can use the same `route.name` without colliding
    # in Higress's AI proxy match rules), unprefixed for the platform Org
    # (backward compatible for existing clients).
    route_owner = await Principal.one_by_id(session, model_route.owner_principal_id)
    effective_name = effective_route_name(
        model_route.name,
        getattr(route_owner, "name", None),
        getattr(route_owner, "id", None) == platform_principal_id(),
    )
    ingress_name = mcp_handler.model_route_ingress_name(model_route.id)
    # The backups count too: the LB rule may pick one that the ingress leaves out.
    retry_elsewhere = cold_start.may_ask_another_server(
        cfg, destinations + fallback_destinations
    )
    if destinations and event_type != EventType.DELETED:
        # The ingress is what makes the gateway build a replica's cluster;
        # it has to name a new replica before the LB rule written below can.
        from gpustack.routes.plugins.lb.reconciler import route_lb_enabled

        await mcp_handler.add_model_ingress_destinations(
            ingress_name=ingress_name,
            namespace=cfg.get_namespace(),
            destinations=destinations,
            networking_api=networking_api,
            only_if=partial(route_lb_enabled, cfg, session, model_route),
            retry_elsewhere=retry_elsewhere,
        )
    # One collector across every route plugin: the flush after dispatch turns
    # all their declarations into a single read-modify-write per shared CR.
    # The mapper's fallback rules and the fallback ingress/filter are the
    # fallback plugin's; this function keeps the shared inputs (the
    # destinations pass, the effective name) and the core-path artifacts.
    collector = RouteArtifactCollector()
    # FIXME: Copy the fallback destination to the main ingress for now to make sure the fallback
    # route is always hit when fallback is configured, even if the main route has no valid
    # destination. This is to avoid potential misconfiguration that causes the main route to
    # have no destination and the fallback route is not hit at all.
    ingress_destinations = (
        destinations if len(destinations) > 0 else fallback_destinations
    )
    ingress_kwargs = dict(
        ingress_class_name=cfg.gateway_ingress_class,
        event_type=event_type,
        ingress_name=ingress_name,
        route_name=effective_name,
        namespace=cfg.get_namespace(),
        destinations=ingress_destinations,
        networking_api=networking_api,
        included_generic_route=False,
        included_proxy_route=model_route.generic_proxy,
        retry_elsewhere=retry_elsewhere,
    )
    # Order by direction: when the ingress is going away (route deleted, or
    # no usable destination left), remove it BEFORE the plugins strip the LB
    # rule and delete the cluster_header EnvoyFilter — traffic then falls
    # through to the server, which answers a route with no ACTIVE target with
    # a retryable 503. Deleting the filter while the ingress still serves
    # would let Envoy roll weighted_clusters independently of the finisher's
    # rewrite (a wrong-model 404). On create/update the ingress stays LAST:
    # the rule and the filter are written before the route can serve.
    ingress_teardown = event_type == EventType.DELETED or not ingress_destinations
    if ingress_teardown:
        await mcp_handler.ensure_model_ingress(**ingress_kwargs)
    await dispatch_route_reconcile(
        RouteReconcileContext(
            cfg=cfg,
            session=session,
            model_route=model_route,
            ingress_name=ingress_name,
            event_is_delete=event_type == EventType.DELETED,
            extensions_api=extensions_api,
            istio_networking_api=istio_networking_api,
            collector=collector,
            networking_api=networking_api,
            effective_name=effective_name,
            fallback_destinations=fallback_destinations,
            destinations=destinations,
            schedule_reconcile=schedule_reconcile,
        )
    )
    if not ingress_teardown:
        await mcp_handler.ensure_model_ingress(**ingress_kwargs)
    # Generic-proxy router: inject x-higress-llm-model when /model/proxy/<id>/
    # is hit, so the existing main ingress header matcher + fallback chain apply.
    # A video route needs the same entry for its job follow-ups, whose
    # self-routing id names the route by id and carries no model of its own.
    # Read off the fresh row: the category sync that makes a route a video
    # route lands as a route update the event payload may predate.
    await ensure_route_generic_proxy_router_config(
        cfg=cfg,
        model_route=model_route,
        effective_name=effective_name,
        extensions_api=extensions_api,
        alias_enabled=(
            event_type != EventType.DELETED
            and mcp_handler.route_alias_enabled(model_route_from_db)
        ),
    )


def flatten_destinations(
    weight_to_count: List[Tuple[int, int, mcp_handler.DestinationTupleList]],
    max_weight: Optional[int] = 0,
) -> mcp_handler.DestinationTupleList:
    persentage_list = mcp_handler.hamilton_calculate_weight(
        [(weight, count) for weight, count, _ in weight_to_count],
        max_weight=max_weight,
    )
    flatten_registry_list: mcp_handler.DestinationTupleList = []
    index = 0
    for _, _, registry_list_part in weight_to_count:
        for count, model_name, registry in registry_list_part:
            total_percentage = sum(persentage_list[index : index + count])
            index += count
            if total_percentage != 0:
                flatten_registry_list.append((total_percentage, model_name, registry))
    return flatten_registry_list


async def calculate_destinations(
    session: AsyncSession,
    model_route: ModelRoute,
) -> Tuple[
    mcp_handler.DestinationTupleList,
    mcp_handler.DestinationTupleList,
]:
    """
    Return the percentage tuple for each registry with model name and the
    fallback registry. The ai-proxy provider config is per deployment and
    is refreshed by ``sync_model_ai_proxy`` from the model's full
    reference set, not from this route's pass.
    """
    weight_to_count: List[Tuple[int, int, mcp_handler.DestinationTupleList]] = []
    fallback_weight_to_count: List[
        Tuple[int, int, mcp_handler.DestinationTupleList]
    ] = []
    targets = await ModelRouteTarget.all_by_field(session, "route_id", model_route.id)
    if await cold_start.withholds_route(session, targets):
        return [], []
    rendered: List[Tuple[ModelRouteTarget, mcp_handler.DestinationTupleList]] = []
    for target in targets:
        if target.state != TargetStateEnum.ACTIVE:
            continue
        to_extend: mcp_handler.DestinationTupleList = []
        if target.model_id is not None:
            model = await Model.one_by_id(session, target.model_id)
            if model is None:
                continue
            to_extend = await calculate_model_destinations(
                session, model, target.overridden_model_name
            )
        elif target.provider_id is not None:
            to_extend = await provider_destinations(
                session=session,
                provider_id=target.provider_id,
                provider_model_name=target.overridden_model_name,
            )
        if to_extend is None or len(to_extend) == 0:
            # no valid destination found
            continue
        rendered.append((target, to_extend))
    main = [item for item in rendered if not item[0].fallback_status_codes]
    chosen = cold_start.choose_targets(main)
    for item in rendered:
        target, to_extend = item
        is_fallback_target = bool(target.fallback_status_codes)
        if not is_fallback_target and item not in chosen:
            continue
        count = sum([count for count, _, _ in to_extend])
        # A fallback target is the fallback tier, not a share of normal
        # traffic. Its registries belong to the fallback ingress only: the
        # main ingress's destinations are what Envoy load-balances over, so
        # listing a fallback target there hands it a share of every healthy
        # request and, while it is down, a share of the route's 503s.
        if is_fallback_target:
            fallback_weight_to_count.append((target.weight, count, to_extend))
        else:
            weight_to_count.append((target.weight, count, to_extend))
    if len(weight_to_count) == 0 and len(fallback_weight_to_count) == 0:
        return [], []

    # All-zero weights are the LB scoring / round-robin mode: candidate
    # selection is the gateway plugin's job (the cluster_header
    # EnvoyFilter displaces Envoy's weighted_clusters), but the ingress
    # still needs a destination entry to exist at all — flatten with
    # max_weight=1 so every registry gets an equal placeholder share,
    # the same trick the fallback list already uses for its zero-weight
    # members. Dropping them (a plain flatten) deletes the route's
    # ingress entirely.
    flatten_registry_list: mcp_handler.DestinationTupleList = []
    if len(weight_to_count) > 0:
        all_zero = all(
            weight == 0 or weight is None for weight, _, _ in weight_to_count
        )
        flatten_registry_list = flatten_destinations(
            weight_to_count, max_weight=1 if all_zero else 0
        )
    fallback_registry_list = []
    if len(fallback_weight_to_count) > 0:
        # fallback might have 0 weight, so set max_weight to 1
        fallback_registry_list = flatten_destinations(
            fallback_weight_to_count, max_weight=1
        )

    return flatten_registry_list, fallback_registry_list


async def cluster_registration_tokens(
    session: AsyncSession, cluster_id: Optional[int]
) -> List[str]:
    """The cluster's registration token as an ai-proxy ``apiTokens`` list.

    Empty when the cluster or its token is missing, which leaves ai-proxy on its
    pre-existing behavior of reading the inbound ``Authorization`` header.
    """
    if cluster_id is None:
        return []
    cluster = await Cluster.one_by_id(session, cluster_id)
    if cluster is None or not cluster.registration_token:
        logger.warning(
            "Cluster %s has no registration token; gateway requests will forward "
            "user credentials and Worker-managed endpoints may reject them",
            cluster_id,
        )
        return []
    return [cluster.registration_token]


async def provider_destinations(
    session: AsyncSession,
    provider_id: int,
    provider_model_name: str,
) -> mcp_handler.DestinationTupleList:
    """
    return count dict for provider registry
    """
    provider = await ModelProvider.one_by_id(session, provider_id)
    if provider is None:
        return []
    return [(1, provider_model_name, mcp_handler.provider_registry(provider))]


async def _load_model_destination_inputs(
    session: AsyncSession,
    model: Model,
    *,
    include_draining: bool = False,
    running_only: bool = True,
) -> Tuple[
    Optional[mcp_handler.McpBridgeRegistry],
    List[ModelInstance],
    Dict[int, Worker],
]:
    """The inputs a deployment's gateway destinations are built from.

    ``running_only=False`` also returns replicas that have an address but are
    not RUNNING (starting, asleep, unreachable): the ones a route may name
    next. Managed replicas publish their endpoints only once
    RUNNING either way (see ``model_instance_endpoints``).
    """
    cluster_registry = await get_cluster_registry(session, model.cluster_id)
    if cluster_registry is not None:
        return cluster_registry, [], {}

    instances = await ModelInstance.all_by_field(session, "model_id", model.id)
    # Ingress destinations stay RUNNING-only, but an ai-proxy rule may cover a
    # starting or recovering instance as soon as its registry is resolvable:
    # the route ingress is written before the plugin match rule, and a request
    # reaching the new service in that window must still have the upstream
    # credential injected. Soft-deleted rows never name a service.
    instances = [
        instance
        for instance in instances
        if instance.deleted_at is None
        and (not running_only or instance.state == ModelInstanceStateEnum.RUNNING)
        and (
            get_model_instance_workloads(instance) is not None
            or (
                instance.worker_ip and instance.port is not None
                if running_only
                else (
                    instance.worker_id is not None
                    or bool(instance.worker_ip)
                    or bool(instance.worker_advertise_address)
                )
            )
        )
    ]
    # Same narrowing as the registry side in `_ensure_model_mcp_bridge` for
    # live routing. For ai-proxy (`running_only=False`), keep all servable
    # instances — including draining ones — until deleted so upstream
    # credentials outlive every in-flight or transitioning route reference.
    if running_only:
        instances = _gateway_registrable_instances(
            model, instances, include_draining=include_draining
        )
    else:
        instances = servable_instances(model, instances)
    worker_ids = [
        worker_id for instance in instances for worker_id in member_worker_ids(instance)
    ]
    worker_list = (
        await Worker.all_by_fields(
            session=session,
            fields={
                "cluster_id": model.cluster_id,
                "deleted_at": None,
            },
            extra_conditions=[Worker.id.in_(worker_ids)],
            options=[defer(Worker.status)],
        )
        if worker_ids
        else []
    )
    return None, instances, {worker.id: worker for worker in worker_list}


async def calculate_model_ai_proxy_services(
    session: AsyncSession,
    model: Model,
) -> Set[str]:
    """Return all gateway service names for which ai-proxy should inject this
    deployment's upstream credentials, including instances on maintenance or
    disconnected TUNNEL workers, draining instances until deleted, and
    starting or initializing instances as soon as their worker identity is set.

    The gateway applies this rule, the replica's upstream and the route that
    picks it as separate pieces of configuration, in no fixed order. Were the
    credential added only when the replica turns RUNNING -- the moment the
    route starts to name it -- or stripped during transient outages, a request
    could reach the replica carrying the caller's own key, and the Worker or
    tunnel proxy would answer 401/403.
    """
    cluster_registry, instances, workers = await _load_model_destination_inputs(
        session, model, include_draining=True, running_only=False
    )
    if cluster_registry is not None:
        return {cluster_registry.get_service_name()}
    service_names = mcp_handler.model_instances_ai_proxy_service_names(
        instances,
        workers,
    )
    if cold_start.prepares(model):
        service_names.add(cold_start.entry_registry(model.id).get_service_name())
    return service_names


async def calculate_model_destinations(
    session: AsyncSession,
    model: Model,
    overridden_model_name: Optional[str] = None,
) -> mcp_handler.DestinationTupleList:
    """Build destinations for a local-model target. LoRA child routes pass
    ``overridden_model_name=<base>:<lora>`` so the gateway's modelMapping
    becomes a self-map (skipped at the fallback rule render), letting the
    LoRA module name reach vLLM intact.
    """
    downstream_model_name = overridden_model_name or model.name
    if cold_start.covers(model):
        return [(1, downstream_model_name, cold_start.entry_registry(model.id))]
    # The model name rides the destination tuple and is expressed on the
    # mapper/lb CR (candidate.modelName, modelMappers) — never as a
    # distinct service name. Every name a deployment serves, LoRA
    # included, routes over the deployment's own registries; the wasm
    # plugin weights and rewrites per candidate, so per-name alias
    # clusters are not needed.
    cluster_registry, instances, workers = await _load_model_destination_inputs(
        session, model
    )
    if cluster_registry is not None:
        return [(1, downstream_model_name, cluster_registry)]
    return mcp_handler.model_instances_registry_list(
        instances,
        workers,
        downstream_model_name=downstream_model_name,
    )


WORKER_UNREACHABLE_MESSAGE = "Worker is unreachable from the server"
# A replica on its way to RUNNING, whose progress only its Worker reports.
_COMING_UP_STATES = (
    ModelInstanceStateEnum.SCHEDULED,
    ModelInstanceStateEnum.INITIALIZING,
    ModelInstanceStateEnum.DOWNLOADING,
    ModelInstanceStateEnum.STARTING,
)


async def _worker_still_unreachable(session, worker: Worker) -> bool:
    """False only when the Worker an unreachable event names is back.

    Each instance update commits and releases the row, so it is read again
    before every write. A row that is gone or moved leaves the event to apply.
    """
    current = await Worker.one_by_id(session, worker.id, for_update=True, refresh=True)
    if not isinstance(current, Worker) or current.deleted_at is not None:
        return True
    return current.unreachable or current.state in (
        WorkerStateEnum.UNREACHABLE,
        WorkerStateEnum.NOT_READY,
    )


class WorkerController:
    _PARENT_NOTIFY_DEBOUNCE_SECONDS = 1.0
    _PARENT_NOTIFY_MAX_RETRIES = 3

    def __init__(self, cfg: Config):
        self._provisioning = WorkerProvisioningController(cfg)
        self._parent_notify_debounce_seconds = self._PARENT_NOTIFY_DEBOUNCE_SECONDS
        self._pending_pool_ids: Set[int] = set()
        self._pending_cluster_ids: Set[int] = set()
        self._parent_notify_failures: Dict[Tuple[str, int], int] = {}
        self._parent_notify_task: Optional[asyncio.Task] = None

    def _schedule_parent_notify(
        self, pool_id: Optional[int], cluster_id: Optional[int]
    ) -> None:
        if pool_id is not None:
            self._pending_pool_ids.add(pool_id)
            self._parent_notify_failures.pop(("pool", pool_id), None)
        if cluster_id is not None:
            self._pending_cluster_ids.add(cluster_id)
            self._parent_notify_failures.pop(("cluster", cluster_id), None)
        if not self._pending_pool_ids and not self._pending_cluster_ids:
            return
        if self._parent_notify_task is None or self._parent_notify_task.done():
            self._parent_notify_task = asyncio.create_task(
                self._flush_parent_notifications()
            )

    async def _flush_single_parent(
        self,
        kind: str,
        parent_id: int,
        pending_ids: Set[int],
        publish_fn: Callable[[AsyncSession, int], Awaitable[None]],
    ) -> int:
        key = (kind, parent_id)
        try:
            async with async_session() as session:
                await publish_fn(session, parent_id)
            self._parent_notify_failures.pop(key, None)
            return 0
        except Exception as e:
            attempts = self._parent_notify_failures.get(key, 0) + 1
            if attempts <= self._PARENT_NOTIFY_MAX_RETRIES:
                self._parent_notify_failures[key] = attempts
                pending_ids.add(parent_id)
                logger.error(
                    f"Failed to flush {kind} {parent_id} notification "
                    f"(attempt {attempts}/{self._PARENT_NOTIFY_MAX_RETRIES}): {e}"
                )
                return attempts
            self._parent_notify_failures.pop(key, None)
            logger.error(
                f"Dropping {kind} {parent_id} notification after "
                f"{self._PARENT_NOTIFY_MAX_RETRIES} failed retries: {e}"
            )
            return 0

    async def _flush_parent_notifications(self) -> None:
        retry_backoff = 0.0
        try:
            while self._pending_pool_ids or self._pending_cluster_ids:
                delay = max(self._parent_notify_debounce_seconds, retry_backoff)
                if delay > 0:
                    await asyncio.sleep(delay)
                pool_ids = sorted(self._pending_pool_ids)
                cluster_ids = sorted(self._pending_cluster_ids)
                self._pending_pool_ids.clear()
                self._pending_cluster_ids.clear()
                if not pool_ids and not cluster_ids:
                    retry_backoff = 0.0
                    continue
                max_failed_attempt = 0
                for pool_id in pool_ids:
                    attempt = await self._flush_single_parent(
                        "pool",
                        pool_id,
                        self._pending_pool_ids,
                        self._publish_worker_pool_update,
                    )
                    if attempt > max_failed_attempt:
                        max_failed_attempt = attempt
                for cluster_id in cluster_ids:
                    attempt = await self._flush_single_parent(
                        "cluster",
                        cluster_id,
                        self._pending_cluster_ids,
                        self._publish_cluster_update,
                    )
                    if attempt > max_failed_attempt:
                        max_failed_attempt = attempt
                if max_failed_attempt > 0:
                    base = self._parent_notify_debounce_seconds
                    retry_backoff = min(5.0, base * (2**max_failed_attempt))
                else:
                    retry_backoff = 0.0
        except asyncio.CancelledError:
            raise
        finally:
            self._parent_notify_task = None

    @staticmethod
    async def _publish_worker_pool_update(
        session: AsyncSession, worker_pool_id: int
    ) -> None:
        worker_pool = await WorkerPool.one_by_id(session, worker_pool_id)
        if worker_pool is None:
            return
        pool_workers, pool_ready = await _load_worker_pool_counts(
            session, worker_pool_id
        )
        copied_pool = WorkerPool(
            **worker_pool.model_dump(exclude={"workers", "ready_workers"}),
            workers=pool_workers,
            ready_workers=pool_ready,
        )
        await event_bus.publish(
            copied_pool.__class__.__name__.lower(),
            Event(
                type=EventType.UPDATED,
                data=copied_pool,
            ),
        )

    @staticmethod
    async def _publish_cluster_update(session: AsyncSession, cluster_id: int) -> None:
        cluster = await Cluster.one_by_id(session, cluster_id)
        if cluster is None:
            return
        (
            cluster_workers,
            cluster_ready,
            cluster_gpus,
            cluster_models,
        ) = await _load_cluster_summary_counts(session, cluster_id, use_cache=False)
        copied_cluster = Cluster(
            **cluster.model_dump(
                exclude={"workers", "ready_workers", "gpus", "models"}
            ),
            workers=cluster_workers,
            ready_workers=cluster_ready,
            gpus=cluster_gpus,
            models=cluster_models,
        )
        await event_bus.publish(
            copied_cluster.__class__.__name__.lower(),
            Event(
                type=EventType.UPDATED,
                data=copied_cluster,
            ),
        )

    @classmethod
    async def _publish_parent_updates(
        cls, session: AsyncSession, worker: Worker
    ) -> None:
        if worker.worker_pool_id is not None:
            await cls._publish_worker_pool_update(session, worker.worker_pool_id)
        if worker.cluster_id is not None:
            await cls._publish_cluster_update(session, worker.cluster_id)

    async def start(self):
        """
        Start the controller.
        """
        self._provisioning.start()
        try:
            async for event in Worker.subscribe(source="worker_controller"):
                if event.type == EventType.HEARTBEAT:
                    continue
                # All three handlers below branch on worker fields (state,
                # cluster_id, name), none of which survive an unhydrated payload
                # (see Event). Guarding once keeps one the first handler cannot
                # read from costing the other two as well.
                if not isinstance(event.data, Worker):
                    logger.warning(
                        f"Worker {resolve_event_id(event)} {event.type} not "
                        f"reconciled: the event carries only an id and the row is "
                        f"gone"
                    )
                    continue
                try:
                    await self._reconcile(event)
                    await self._announce_unreachable_instances(event)
                    self._provisioning.enqueue(event)
                    await self._notify_relatives(event, defer_parents=True)
                except Exception as e:
                    logger.error(f"Failed to reconcile worker: {e}")
        finally:
            await self._provisioning.stop()
            if (
                self._parent_notify_task is not None
                and not self._parent_notify_task.done()
            ):
                self._parent_notify_task.cancel()
                await asyncio.gather(self._parent_notify_task, return_exceptions=True)

    def _reconcile_needs(
        self, event: Event, worker: Worker
    ) -> Tuple[bool, bool, bool, bool, bool]:
        needs_cache_reconcile = event.type == EventType.UPDATED and (
            _is_cache_worker_unreachable(worker)
        )
        changed = (event.changed_fields or {}).keys()
        availability_changed = event.type == EventType.DELETED or (
            event.type == EventType.UPDATED and bool({"state", "unreachable"} & changed)
        )
        unavailable = event.type == EventType.DELETED or (
            self._managed_worker_unavailable(worker)
        )
        maintenance = worker.state == WorkerStateEnum.MAINTENANCE
        needs_instance_reconcile = availability_changed or unavailable or maintenance
        return (
            needs_cache_reconcile,
            needs_instance_reconcile,
            availability_changed,
            unavailable,
            maintenance,
        )

    async def _reconcile(self, event: Event):
        """
        Propagate worker availability and deletion to its instances.
        """
        if event.type not in (EventType.CREATED, EventType.UPDATED, EventType.DELETED):
            return
        worker: Worker = event.data
        if not worker:
            return

        legacy_allowed = not (
            worker.state.is_provisioning and worker.state != WorkerStateEnum.DELETING
        )
        (
            needs_cache_reconcile,
            needs_instance_reconcile,
            availability_changed,
            unavailable,
            maintenance,
        ) = self._reconcile_needs(event, worker)
        if not needs_cache_reconcile and not needs_instance_reconcile:
            return

        async with async_session() as session:
            # Coalesced updates can hide availability fields behind a label edit.
            # Managed availability is rechecked against current persisted state.
            await self._reconcile_cache_instances(session, worker, event.type)
            # A later update may replace the field delta for a reconnect.
            if not needs_instance_reconcile:
                return
            legacy_unreachable = worker.unreachable or worker.state in (
                WorkerStateEnum.UNREACHABLE,
                WorkerStateEnum.NOT_READY,
            )
            reconcile_legacy = legacy_allowed and (
                event.type == EventType.DELETED
                or maintenance_inference_path_unavailable(worker)
                or (not maintenance and availability_changed and legacy_unreachable)
            )

            all_instances = await ModelInstance.all_by_field(
                session, "cluster_id", worker.cluster_id
            )
            if not all_instances:
                return
            matched_instances = []
            for instance in all_instances:
                match = get_model_instance_worker_match(
                    instance,
                    worker_name=worker.name,
                    worker_id=worker.id,
                )
                if match.matched:
                    if model_instance_legacy_stop(instance) is not None:
                        continue
                    if get_model_instance_workloads(instance) is not None:
                        await self._mark_managed_instance_unreachable(
                            session,
                            instance,
                            worker,
                            deleted=event.type == EventType.DELETED,
                        )
                        if not unavailable:
                            # Task reports can precede the Worker Ready event.
                            # Recheck current readiness without authorizing restarts.
                            await ModelInstanceService(
                                session
                            ).reconcile_managed_instance(
                                instance.id,
                                instance.restart_count or 0,
                                allow_restart=False,
                            )
                    elif reconcile_legacy or (
                        match.is_main_worker
                        and instance.state in _COMING_UP_STATES
                        and instance.state_message == WORKER_UNREACHABLE_MESSAGE
                    ):
                        matched_instances.append((instance, match))
            if not matched_instances:
                return
            if not (
                reconcile_legacy or unavailable or maintenance or legacy_unreachable
            ):
                await self._clear_unreachable_messages(
                    session, [instance for instance, _ in matched_instances]
                )
                return
            if event.type == EventType.DELETED:
                await self._delete_instances_of(session, worker, matched_instances)
                return

            await self.update_impacted_instance_states_to_unreachable(
                session, matched_instances, worker
            )

    @staticmethod
    async def _announce_unreachable_instances(event: Event) -> None:
        """Send out the replicas still unreachable on a Worker that is back.

        Only the Worker can tell whether they serve, and it looks at those that
        its copy of them does not call running. That copy follows the events,
        so one lost on the way would leave a replica unreachable for good. The
        rows are not changed: the Worker's report is what brings a replica
        back, under the checks every report passes.

        A new leader is told of every Worker as it starts, which covers one
        that returned while nobody led.
        """
        worker = event.data
        if (
            event.type not in (EventType.CREATED, EventType.UPDATED)
            or worker.unreachable
            or worker.state not in (WorkerStateEnum.READY, WorkerStateEnum.MAINTENANCE)
            or (
                event.type == EventType.UPDATED
                and not event_changed(event, "state", "unreachable")
            )
        ):
            return

        def is_waiting(instance: Optional[ModelInstance]) -> bool:
            return (
                instance is not None
                and instance.state == ModelInstanceStateEnum.UNREACHABLE
                and model_instance_legacy_stop(instance) is None
                # The Worker reads these from the Server on every pass.
                and get_model_instance_workloads(instance) is None
                and get_model_instance_worker_match(
                    instance, worker_name=worker.name, worker_id=worker.id
                ).matched
            )

        async with async_session() as session:
            unreachable = await ModelInstance.all_by_fields(
                session,
                {
                    "cluster_id": worker.cluster_id,
                    "state": ModelInstanceStateEnum.UNREACHABLE,
                },
                extra_conditions=[
                    or_(
                        ModelInstance.worker_id == worker.id,
                        ModelInstance.worker_name == worker.name,
                        # The JSON column can store null independently of SQL NULL.
                        cast(ModelInstance.distributed_servers, Text) != "null",
                    )
                ],
            )
            candidate_ids = [
                instance.id for instance in unreachable if is_waiting(instance)
            ]
            if not candidate_ids:
                return
            # Lock all the replicas in primary key order, keeping each replay
            # ordered before any newer report about the same replica.
            locked = await ModelInstance.all_by_ids(
                session, candidate_ids, for_update=True, refresh=True
            )
            for current in locked:
                if is_waiting(current):
                    ModelInstance.publish_unchanged(session, current)
            await session.commit()

    @staticmethod
    async def _delete_instances_of(session, worker: Worker, matched_instances) -> None:
        instance_names = await ModelInstanceService(session).batch_delete(
            [instance for instance, _ in matched_instances]
        )
        if instance_names:
            logger.info(
                f"Delete instance {', '.join(instance_names)} "
                f"since worker {worker.name} is deleted"
            )

    @staticmethod
    def _managed_worker_unavailable(worker: Optional[Worker]) -> bool:
        if worker is None or worker.deleted_at is not None:
            return True
        if worker.state == WorkerStateEnum.MAINTENANCE:
            return maintenance_inference_path_unavailable(worker)
        return (
            worker.deleted_at is not None
            or worker.unreachable
            or worker.state != WorkerStateEnum.READY
            or is_heartbeat_offline(worker, envs.WORKER_HEARTBEAT_GRACE_PERIOD)[0]
        )

    async def _mark_managed_instance_unreachable(
        self,
        session: AsyncSession,
        instance: ModelInstance,
        worker: Worker,
        *,
        deleted: bool = False,
    ) -> None:
        """Retain the current generation and mark only the lost Worker's facts unknown."""
        expected = instance.restart_count or 0
        live_worker = await Worker.one_by_id(
            session, worker.id, for_update=True, refresh=True
        )
        current = await ModelInstance.one_by_id(
            session, instance.id, for_update=True, refresh=True
        )
        if (
            current is None
            or (current.restart_count or 0) != expected
            or current.cluster_id != worker.cluster_id
            or get_model_instance_workloads(current) is None
        ):
            await session.commit()
            return
        match = get_model_instance_worker_match(current, worker_id=worker.id)
        if not match.matched or (
            deleted and live_worker is not None and live_worker.deleted_at is None
        ):
            await session.commit()
            return
        if not deleted and not self._managed_worker_unavailable(live_worker):
            await self._restore_observed_maintenance_path(session, current, live_worker)
            return
        if (
            not deleted
            and live_worker is not None
            and live_worker.deleted_at is None
            and live_worker.state == WorkerStateEnum.MAINTENANCE
        ):
            await self._check_managed_maintenance_paths(session, current, live_worker)
            return
        patch = {}
        message = f"Worker {worker.id} is unavailable."
        if current.state not in (
            ModelInstanceStateEnum.ERROR,
            ModelInstanceStateEnum.UNREACHABLE,
        ):
            patch.update(
                state=ModelInstanceStateEnum.UNREACHABLE, state_message=message
            )
        servers = current.distributed_servers.model_copy(deep=True)
        terminal = {
            ModelInstanceWorkloadStateEnum.FAILED,
            ModelInstanceWorkloadStateEnum.STOPPED,
        }
        for index in match.workload_indexes:
            task = servers.workloads[index]
            if task.state not in terminal:
                task.state = ModelInstanceWorkloadStateEnum.UNKNOWN
            if task.component is not None and task.component.api_port is not None:
                task.component.ready = False
            for placement in task.dp_rank_placements:
                if placement.node_rank == 0:
                    placement.ready = False
        for index in match.subordinate_worker_indexes:
            subordinate = servers.subordinate_workers[index]
            if subordinate.state not in (
                ModelInstanceStateEnum.ERROR,
                ModelInstanceStateEnum.UNREACHABLE,
            ):
                subordinate.state = ModelInstanceStateEnum.UNREACHABLE
                subordinate.state_message = message
        if servers != current.distributed_servers:
            patch["distributed_servers"] = servers
        if patch:
            await ModelInstanceService(session).update(current, patch)
        else:
            await session.commit()

    @staticmethod
    async def _restore_observed_maintenance_path(session, instance, worker):
        # A fresh runtime observation and the restored connection can arrive
        # in either order. Consume the stored observation under the same locks.
        servers = instance.distributed_servers
        if (
            servers is not None
            and servers.workloads
            and worker.id in servers.maintenance_pending_worker_ids
            and not inference_proxy_unavailable(worker)
            and managed_worker_observed_ready(servers.workloads, worker.id)
        ):
            servers = servers.model_copy(deep=True)
            servers.maintenance_pending_worker_ids.remove(worker.id)
            await ModelInstanceService(session).update(
                instance, {"distributed_servers": servers}
            )
        else:
            await session.commit()

    @staticmethod
    async def _check_managed_maintenance_paths(session, instance, worker):
        service = ModelInstanceService(session)
        servers = instance.distributed_servers
        owners = {endpoint.worker_id for endpoint in model_instance_endpoints(instance)}
        if servers is None or not servers.workloads or worker.id not in owners:
            await session.commit()
            return

        servers = servers.model_copy(deep=True)
        patch = {"distributed_servers": servers}
        lost = {worker.id}
        if await service.managed_maintenance_paths_unavailable(instance, worker):
            lost = owners
            patch.update(
                state=ModelInstanceStateEnum.UNREACHABLE,
                state_message="No inference endpoint is reachable during worker maintenance",
            )
        # Preserve process and headless-member facts. Only the withdrawn API
        # owners must confirm local readiness before those paths rejoin routing.
        for workload in servers.workloads:
            if workload.worker_id in lost:
                for api in managed_workload_serving_apis(workload):
                    api.ready = False
        servers.maintenance_pending_worker_ids = sorted(
            lost.union(servers.maintenance_pending_worker_ids)
        )
        await service.update(instance, patch)

    async def _reconcile_cache_instances(
        self, session: AsyncSession, worker: Worker, event_type: EventType
    ) -> None:
        """Mark running cache instances unreachable until their worker probes them."""
        if event_type != EventType.UPDATED or not _is_cache_worker_unreachable(worker):
            return

        instances = await CacheServiceInstance.all_by_field(
            session, "worker_id", worker.id
        )
        await _sync_cache_instances_worker_states(session, instances, [worker])

    @staticmethod
    async def _clear_unreachable_messages(
        session: AsyncSession, instances: List[ModelInstance]
    ) -> None:
        """Take back the note left on replicas still coming up on a Worker
        that was unreachable, now that it is back."""
        for instance in instances:
            if (
                instance.state in _COMING_UP_STATES
                and instance.state_message == WORKER_UNREACHABLE_MESSAGE
            ):
                await ModelInstanceService(session).update(
                    instance, {"state_message": ""}
                )

    async def update_impacted_instance_states_to_unreachable(
        self,
        session,
        matched_instances,
        worker: Worker,
    ):
        worker_name = worker.name
        maintenance = worker.state == WorkerStateEnum.MAINTENANCE
        instance_names = set()
        subordinate_worker_names = set()
        for instance, match in matched_instances:
            if maintenance:
                if not match.is_main_worker:
                    continue
                # Each instance update commits and releases the worker lock.
                # Recheck the shared path before writing the next instance.
                current = await Worker.one_by_id(
                    session, worker.id, for_update=True, refresh=True
                )
                if (
                    current is None
                    or current.deleted_at is not None
                    or current.cluster_id != worker.cluster_id
                    or not maintenance_inference_path_unavailable(current)
                ):
                    # This worker event no longer applies to any remaining instance.
                    break
                restart_count = instance.restart_count
                instance = await ModelInstance.one_by_id(
                    session, instance.id, for_update=True, refresh=True
                )
                if (
                    instance is None
                    or instance.deleted_at is not None
                    or instance.cluster_id != current.cluster_id
                    or instance.restart_count != restart_count
                    or instance.worker_id != current.id
                    or model_instance_legacy_stop(instance) is not None
                    or get_model_instance_workloads(instance) is not None
                ):
                    continue
            elif not await _worker_still_unreachable(session, worker):
                # Events queue up behind a busy controller: one handled after
                # its Worker reconnected would mark replicas that serve again
                # unreachable, and nothing reports them back as running.
                break
            patch = {}
            distributed_servers_changed = False
            if (
                match.is_main_worker
                and instance.state == ModelInstanceStateEnum.RUNNING
            ):
                patch["state"] = ModelInstanceStateEnum.UNREACHABLE
                patch["state_message"] = WORKER_UNREACHABLE_MESSAGE
                instance_names.add(instance.name)
            elif (
                match.is_main_worker
                and not maintenance
                and instance.state in _COMING_UP_STATES
                and instance.state_message != WORKER_UNREACHABLE_MESSAGE
            ):
                # Its state is the last its Worker reported and stays; the
                # message says why it does not move.
                patch["state_message"] = WORKER_UNREACHABLE_MESSAGE
                instance_names.add(instance.name)

            for index in match.subordinate_worker_indexes:
                subordinate_worker = instance.distributed_servers.subordinate_workers[
                    index
                ]
                if subordinate_worker.state == ModelInstanceStateEnum.UNREACHABLE:
                    continue
                subordinate_worker.state = ModelInstanceStateEnum.UNREACHABLE
                subordinate_worker.state_message = (
                    "Worker is unreachable from the server"
                )
                subordinate_worker_names.add(
                    f"{instance.name}:{subordinate_worker.worker_name}"
                )
                distributed_servers_changed = True

            if distributed_servers_changed:
                patch["distributed_servers"] = instance.distributed_servers
                flag_modified(instance, "distributed_servers")

            if patch:
                await ModelInstanceService(session).update(instance, patch)
        if instance_names:
            logger.info(
                f"Marked instance {', '.join(instance_names)} unreachable "
                f"since worker {worker_name} is unreachable from the server"
            )
        if subordinate_worker_names:
            logger.info(
                f"Marked subordinate workers {', '.join(subordinate_worker_names)} unreachable "
                f"since worker {worker_name} is unreachable from the server"
            )

    async def _notify_relatives(self, event: Event, *, defer_parents: bool = False):
        if event.type not in (EventType.UPDATED, EventType.DELETED):
            return
        worker: Worker = event.data
        changed_fields = event.changed_fields or {}
        if not worker:
            return
        state_changed: Optional[Tuple[Any, Any]] = (changed_fields or {}).get(
            "state", None
        )
        # Losing or restoring one serving path can leave the replica count
        # unchanged. Rebuild from live workers even after coalesced updates.
        maintenance_path = worker.state == WorkerStateEnum.MAINTENANCE or (
            state_changed is not None and WorkerStateEnum.MAINTENANCE in state_changed
        )
        proxy_mode_changed: Optional[Tuple[Any, Any]] = (changed_fields or {}).get(
            "proxy_mode", None
        )
        should_notify_parents = (
            state_changed is not None
            or proxy_mode_changed is not None
            or event.type == EventType.DELETED
        )
        proxy_address_changed: Optional[Tuple[Any, Any]] = (changed_fields or {}).get(
            "proxy_address", None
        )
        address_changes = {
            field: changed_fields[field]
            for field in ("ip", "advertise_address", "port")
            if field in (changed_fields or {})
        }
        # Rank readiness can settle before Worker availability. Its recovery
        # event must wake the model even when no rank facts change afterward.
        should_notify_children = (
            maintenance_path
            or state_changed is not None
            or "unreachable" in (changed_fields or {})
            or proxy_address_changed is not None
            or proxy_mode_changed is not None
            or bool(address_changes)
            or event.type == EventType.DELETED
        )

        if not should_notify_parents and not should_notify_children:
            return
        if should_notify_parents and defer_parents:
            self._schedule_parent_notify(worker.worker_pool_id, worker.cluster_id)
            if not should_notify_children:
                return
        async with async_session() as session:
            if should_notify_parents and not defer_parents:
                await self._publish_parent_updates(session, worker)

            if should_notify_children:
                instances = await ModelInstance.all_by_fields(
                    session,
                    fields={"cluster_id": worker.cluster_id, "deleted_at": None},
                )
                instances = [
                    instance
                    for instance in instances
                    if get_model_instance_worker_match(
                        instance, worker_id=worker.id
                    ).matched
                ]
                model_ids = sorted({instance.model_id for instance in instances})
                models = (
                    await Model.all_by_fields(
                        session, extra_conditions=[Model.id.in_(model_ids)]
                    )
                    if model_ids
                    else []
                )
                # The worker's proxy or availability change is not a column on
                # Model, so it is carried on ``MODEL_RECONCILE_TOPIC`` as a
                # synthetic ``worker_*`` field. Routing through ModelController
                # ensures additive ai-proxy credentials and McpBridge upstreams
                # are reconciled before route targets learn of the change; on
                # cross-instance stateless delivery the event arrives bare,
                # which ``notify_model_route_target`` also treats as eligible.
                worker_changed_fields = {}
                if maintenance_path:
                    worker_changed_fields["worker_inference_path"] = (
                        None,
                        maintenance_inference_path_unavailable(worker),
                    )
                if address_changes or event.type == EventType.DELETED:
                    worker_changed_fields["worker_address"] = (None, address_changes)
                if proxy_address_changed is not None:
                    worker_changed_fields["worker_proxy_address"] = (
                        proxy_address_changed
                    )
                if proxy_mode_changed is not None:
                    worker_changed_fields["worker_proxy_mode"] = proxy_mode_changed
                for model in models:
                    copied_model = Model(**model.model_dump())
                    await event_bus.publish(
                        MODEL_RECONCILE_TOPIC,
                        Event(
                            type=EventType.UPDATED,
                            data=copied_model,
                            changed_fields=worker_changed_fields,
                        ),
                    )


class InferenceBackendController:
    """
    Leader-only controller that seeds the built-in inference engines and the
    BUILTIN community-backend source, then materializes the Platform-NULL
    community backends from all enabled InferenceBackendSource rows.

    On start it seeds the packaged community-inference-backends.yaml as the
    BUILTIN source, then (like RunnerSourceController) subscribes and
    smart-merges on any source change; the initial replay of existing sources
    drives the first reconcile.
    """

    async def start(self):
        async with async_session() as session:
            await self._init_built_in_backends(session)
        await self._seed_builtin_source()
        async for event in InferenceBackendSource.subscribe(
            source="inference_backend_source_controller"
        ):
            if event.type in (
                EventType.CREATED,
                EventType.UPDATED,
                EventType.DELETED,
            ):
                await self._reconcile()

    async def _init_built_in_backends(self, session: AsyncSession):
        """Initialize built-in backends in the database."""
        for built_in_backend in get_built_in_backend():
            if built_in_backend.backend_name == BackendEnum.CUSTOM.value:
                continue

            # Built-in backends always seed as Platform (owner_principal_id IS NULL).
            # Per-Org overrides live in additional rows created by Org owners /
            # managers; those are managed via the inference_backend routes.
            backend = await InferenceBackend.one_by_fields(
                session,
                {
                    "backend_name": built_in_backend.backend_name,
                    "owner_principal_id": None,
                },
            )

            if not backend:
                # Create new built-in backend with backend_source
                built_in_backend.backend_source = BackendSourceEnum.BUILT_IN
                built_in_backend.enabled = True
                await InferenceBackend.create(session, built_in_backend)
                logger.info(
                    f"Init built-in backend {built_in_backend.backend_name} in database"
                )
            elif backend.backend_source is None:
                # Update existing backend without backend_source
                backend.backend_source = BackendSourceEnum.BUILT_IN
                if backend.enabled is None:
                    backend.enabled = True
                    await backend.update(
                        session,
                        {
                            "backend_source": BackendSourceEnum.BUILT_IN,
                            "enabled": (
                                backend.enabled if backend.enabled is not None else True
                            ),
                        },
                    )
                    logger.info(
                        f"Updated backend_source for existing built-in backend {backend.backend_name}"
                    )

    async def _reconcile(self):
        try:
            async with async_session() as session:
                await gather_and_merge(
                    session, InferenceBackendSource, reconcile_backend
                )
        except Exception as e:
            logger.error(f"Failed to reconcile community backends: {e}")

    async def _seed_builtin_source(self):
        """Upsert the BUILTIN InferenceBackendSource from the packaged
        community-inference-backends.yaml.

        The content is refreshed to the newest packaged catalog on every start
        (so a GPUStack upgrade ships it), while the user's ``enabled`` toggle on
        the built-in source is left untouched.
        """
        try:
            yaml_file = files("gpustack.assets").joinpath(
                "community-inference-backends.yaml"
            )
            if not yaml_file.is_file():
                logger.debug(
                    "community-inference-backends.yaml not found, skipping seed"
                )
                return
            raw = await asyncio.to_thread(yaml_file.read_text)
            content = normalize_backend_yaml(raw)
        except Exception as e:
            logger.error(f"Failed to seed built-in inference backend source: {e}")
            return

        content_hash = sha256_of(content)
        async with async_session() as session:
            existing = await InferenceBackendSource.one_by_field(
                session, "name", BUILTIN_BACKEND_SOURCE_NAME
            )
            if existing:
                # Skip the write (and its UPDATED event → redundant reconcile)
                # when a restart re-seeds the same packaged content. Judged by
                # the same hash every other writer in the source layer uses, so
                # "did this change" has one answer everywhere.
                if (
                    existing.content_hash == content_hash
                    and existing.source_type == SourceTypeEnum.BUILTIN
                ):
                    return
                await existing.update(
                    session,
                    {
                        "content": content,
                        "content_hash": content_hash,
                        "source_type": SourceTypeEnum.BUILTIN,
                    },
                )
            else:
                await InferenceBackendSource.create(
                    session,
                    InferenceBackendSource(
                        name=BUILTIN_BACKEND_SOURCE_NAME,
                        source_type=SourceTypeEnum.BUILTIN,
                        content=content,
                        content_hash=content_hash,
                        enabled=True,
                    ),
                )


class ModelFileController:
    """
    Model file controller syncs the model file download status to related model instances.
    """

    async def start(self):
        """
        Start the controller.
        """

        async for event in ModelFile.subscribe(source="model_file_controller"):
            if event.type == EventType.CREATED or event.type == EventType.UPDATED:
                await self._reconcile(event)

    async def _reconcile(self, event: Event):
        """
        Reconcile the model file.
        """

        file: ModelFile = event.data
        try:
            async with async_session() as session:
                file = await ModelFile.one_by_id(
                    session,
                    file.id,
                    options=[
                        selectinload(ModelFile.instances),
                        selectinload(ModelFile.draft_instances),
                    ],
                )

            if not file:
                # In case the file is deleted
                return

            for instance in file.instances + file.draft_instances:
                async with async_session() as session:
                    if (
                        instance.role == "router"
                        and instance.pd_revision_id is not None
                        and instance.state == ModelInstanceStateEnum.INITIALIZING
                    ):
                        # Reconcile the current acquisition profile before an
                        # event from an older linked file can advance this attempt.
                        await ensure_instance_model_file(session, instance)
                    else:
                        await sync_instance_files_state(session, instance, [file])
        except Exception as e:
            logger.error(f"Failed to reconcile model file {file.id}: {e}")


class RunnerSourceController:
    """
    Leader-only controller that materializes RunnerOverrideEntry from
    InferenceRunnerSource. On any source change (and the initial replay), it
    gathers all enabled sources, merges them in a stable order, and
    full-rewrites the override table (pure derived materialization).

    ``on_materialized`` is awaited once the table holds the new set, for a
    reader that has to be current with it rather than with the source it came
    from. Both would see the same source event, and nothing orders two
    subscribers — this says when the rows are actually there.
    """

    def __init__(self, on_materialized: Optional[Callable[[], Awaitable]] = None):
        self._on_materialized = on_materialized

    async def start(self):
        async for event in InferenceRunnerSource.subscribe(
            source="runner_source_controller"
        ):
            if event.type in (
                EventType.CREATED,
                EventType.UPDATED,
                EventType.DELETED,
            ):
                await self._reconcile()

    async def _reconcile(self):
        try:
            async with async_session() as session:
                await gather_and_merge(
                    session, InferenceRunnerSource, reconcile_runner_overrides
                )
        except Exception as e:
            logger.error(f"Failed to reconcile runner override entries: {e}")
            # The table is as it was, so a reader current with it still is.
            return
        if self._on_materialized is not None:
            await self._on_materialized()


class RouterSourceController:
    """
    Leader-only controller that materializes RouterOverrideEntry from
    RouterImageSource. On any source change (and the initial replay), it
    gathers all enabled sources, merges them in a stable order, and
    full-rewrites the router override table (pure derived materialization).
    """

    async def start(self):
        async for event in RouterImageSource.subscribe(
            source="router_source_controller"
        ):
            if event.type in (
                EventType.CREATED,
                EventType.UPDATED,
                EventType.DELETED,
            ):
                await self._reconcile()

    async def _reconcile(self):
        try:
            async with async_session() as session:
                await gather_and_merge(
                    session, RouterImageSource, reconcile_router_overrides
                )
        except Exception as e:
            logger.error(f"Failed to reconcile router override entries: {e}")


class CatalogSourceController:
    """
    Leader-only controller that materializes CatalogModelEntry from
    CatalogSource. On start it seeds the BUILTIN source from the packaged
    model-catalog.yaml, then (like RunnerSourceController) subscribes and
    full-rewrites the materialized table on any source change; the initial
    replay of existing sources drives the first reconcile.
    """

    def __init__(self, config: Config):
        self._config = config

    async def start(self):
        await self._seed_builtin_source()
        async for event in CatalogSource.subscribe(source="catalog_source_controller"):
            if event.type in (
                EventType.CREATED,
                EventType.UPDATED,
                EventType.DELETED,
            ):
                await self._reconcile()

    async def _reconcile(self):
        try:
            async with async_session() as session:
                # Ordered as every kind is, but with the platform's catalog
                # beneath an admin's that includes its entries.
                contents = await catalog_source_contents(
                    await CatalogSource.all(session)
                )
                await reconcile_catalog(session, contents)
        except Exception as e:
            logger.error(f"Failed to reconcile catalog model entries: {e}")
        try:
            async with async_session() as session:
                await reconcile_recipe_entries(session)
        except Exception as e:
            logger.error(f"Failed to reconcile deployment recipes: {e}")

    async def _seed_builtin_source(self):
        """Upsert the BUILTIN CatalogSource from the packaged catalog and the
        packaged recipe document beside it — or the recipes a catalog file the
        server is configured with lists itself.

        The content is refreshed to the newest packaged catalog on every start
        (so a GPUStack upgrade ships it), while the user's ``enabled`` toggle on
        the built-in source is left untouched.
        """
        try:
            raw = await asyncio.to_thread(
                read_builtin_catalog_text, self._config.model_catalog_file
            )
            content = normalize_catalog_yaml(raw)
        except Exception as e:
            logger.error(f"Failed to seed built-in catalog source: {e}")
            return
        try:
            recipes = await inline_recipe_fields(content)
            if recipes["recipe_content"] is None:
                recipes = recipe_fields(await asyncio.to_thread(read_packaged_recipes))
        except Exception as e:
            # The catalog still seeds and keeps the recipes it had; seeded for
            # the first time, it has none, and its models deploy without.
            logger.error(f"Failed to read the built-in deployment recipes: {e}")
            recipes = None

        content_hash = sha256_of(content)
        async with async_session() as session:
            existing = await CatalogSource.one_by_field(
                session, "name", BUILTIN_CATALOG_SOURCE_NAME
            )
            if recipes is None:
                recipes = (
                    {k: getattr(existing, k) for k in NO_RECIPES}
                    if existing
                    else dict(NO_RECIPES)
                )
            if existing:
                # Skip the write (and its UPDATED event → redundant reconcile)
                # when a restart re-seeds the same packaged content. Judged by
                # the same hash every other writer in the source layer uses, so
                # "did this change" has one answer everywhere.
                if (
                    existing.content_hash == content_hash
                    and existing.recipe_content_hash == recipes["recipe_content_hash"]
                    and existing.source_type == SourceTypeEnum.BUILTIN
                ):
                    return
                await existing.update(
                    session,
                    {
                        "content": content,
                        "content_hash": content_hash,
                        "source_type": SourceTypeEnum.BUILTIN,
                        **recipes,
                    },
                )
            else:
                await CatalogSource.create(
                    session,
                    CatalogSource(
                        name=BUILTIN_CATALOG_SOURCE_NAME,
                        source_type=SourceTypeEnum.BUILTIN,
                        content=content,
                        content_hash=content_hash,
                        enabled=True,
                        **recipes,
                    ),
                )


class CacheProviderSourceController:
    """
    Leader-only controller that materializes CacheProviderEntry from
    CacheProviderSource. On start it seeds the BUILTIN source from the packaged
    asset merged with every asset an installed plugin ships, then (like
    CatalogSourceController) subscribes and full-rewrites the materialized table
    on any source change; the initial replay of existing sources drives the
    first reconcile.
    """

    def __init__(self):
        # Two drivers rewrite this table -- a source change, and the runner
        # overrides landing -- and on a first start they arrive together. Each
        # reads the sources, then writes every row; interleaved, one of them
        # loses its inserts to the name uniqueness constraint, which is caught
        # and logged rather than retried. The loser being the runner one would
        # leave the table holding what was derived from the packaged catalog,
        # with nothing to come back for it: a source that did not move
        # publishes no event, so the next round is 12 hours away at best.
        # (SourceRefresher._round_lock exists for the same reason.)
        self._rewrite_lock = asyncio.Lock()

    async def start(self):
        await self._seed_builtin_source()
        async for event in CacheProviderSource.subscribe(
            source="cache_provider_source_controller"
        ):
            if event.type in (
                EventType.CREATED,
                EventType.UPDATED,
                EventType.DELETED,
            ):
                await self.rebuild()

    async def rebuild(self) -> None:
        """Rewrite the materialized catalog from the sources as they stand.

        Also what the runner materialization calls when it has finished: a
        provider reading its release line off the runner images reads the
        admin's additions to those too, and the version they add appears here
        only once this runs. Driven from there rather than from the source
        those overrides come from, which both controllers see at once with
        nothing to order them — this catalog would read the rows as they were
        before the rewrite, and nothing would come back for it.
        """
        await self._reconcile()

    async def _reconcile(self):
        async with self._rewrite_lock:
            try:
                async with async_session() as session:
                    await gather_and_merge(
                        session, CacheProviderSource, reconcile_cache_providers
                    )
            except Exception as e:
                logger.error(f"Failed to reconcile cache provider entries: {e}")

    async def _seed_builtin_source(self):
        """Upsert the BUILTIN row from the assets this release carries.

        Refreshed on every start, so an upgrade — or a newly installed plugin
        carrying a provider — ships its declarations; the user's ``enabled``
        toggle on the row is left untouched.
        """
        try:
            content = await asyncio.to_thread(builtin_catalog_text)
        except Exception as e:
            logger.error(f"Failed to seed the built-in cache provider source: {e}")
            return

        content_hash = sha256_of(content)
        async with async_session() as session:
            existing = await CacheProviderSource.one_by_field(
                session, "name", BUILTIN_CACHE_PROVIDER_SOURCE_NAME
            )
            if existing:
                # Skip the write when a restart re-seeds the same assets, judged
                # by the same hash every other writer in the source layer uses.
                if (
                    existing.content_hash == content_hash
                    and existing.source_type == SourceTypeEnum.BUILTIN
                ):
                    return
                await existing.update(
                    session,
                    {
                        "content": content,
                        "content_hash": content_hash,
                        "source_type": SourceTypeEnum.BUILTIN,
                    },
                )
            else:
                await CacheProviderSource.create(
                    session,
                    CacheProviderSource(
                        name=BUILTIN_CACHE_PROVIDER_SOURCE_NAME,
                        source_type=SourceTypeEnum.BUILTIN,
                        content=content,
                        content_hash=content_hash,
                        enabled=True,
                    ),
                )


async def sync_instance_files_state(
    session: AsyncSession, instance: ModelInstance, files: List[ModelFile]
):
    restart_count = instance.restart_count or 0
    instance_id = instance.id
    for file in files:
        # Each progress update may commit, releasing the preceding row lock.
        instance = await ModelInstance.one_by_id_with_model_files(
            session, instance_id, for_update=True
        )
        if (
            instance is None
            or instance.deleted_at is not None
            or (instance.restart_count or 0) != restart_count
        ):
            return
        if not any(
            linked.id == file.id
            for linked in instance.model_files + instance.draft_model_files
        ):
            continue
        if not _model_file_matches_instance_cluster(instance, file):
            logger.warning(
                "Skipping model file %s state sync for instance %s: "
                "file cluster %s does not match instance cluster %s",
                file.id,
                instance.name,
                file.cluster_id,
                instance.cluster_id,
            )
            continue
        if file.worker_id == instance.worker_id:
            is_draft_model = _is_draft_model_file(file, instance)
            if is_draft_model:
                await sync_main_worker_model_file_state(
                    session, file, instance, is_draft_model=True
                )
            else:
                await sync_main_worker_model_file_state(session, file, instance)
        else:
            await sync_distributed_model_file_state(session, file, instance)


def _is_draft_model_file(file: ModelFile, instance: ModelInstance) -> bool:
    """
    Check if the model file is the draft model file for the given model instance.
    """
    if file.tokenizer_only or not instance.draft_model_source:
        return False

    if file.model_source_index == instance.draft_model_source.model_source_index:
        return True

    # The model uses a local path as its draft source, but the model file may come from a remote source.
    # Match by resolved path.
    if (
        instance.draft_model_source.source == SourceEnum.LOCAL_PATH
        and file.resolved_paths
        and file.resolved_paths[0] == instance.draft_model_source.local_path
    ):
        return True

    return False


def _aggregate_instance_download_progress(
    instance: ModelInstance,
    current_file: ModelFile,
    override_progress: Optional[float] = None,
    override_state: Optional[ModelFileStateEnum] = None,
) -> Optional[float]:
    """
    Average progress over the main worker's not-yet-READY files. Subordinate
    files are excluded: instance.download_progress is the main worker's bar (the
    UI shows subordinate progress separately). 100.0 if all READY, None if none.
    override_* = a transition not yet persisted to the DB row.
    """
    # Main worker only; subordinate progress is tracked per-worker elsewhere.
    files = [f for f in instance.model_files or [] if f.worker_id == instance.worker_id]
    if not files:
        return None
    active_values: List[float] = []
    for f in files:
        if current_file.id is not None and f.id == current_file.id:
            p = (
                override_progress
                if override_progress is not None
                else current_file.download_progress
            )
            s = override_state if override_state is not None else current_file.state
        else:
            p = f.download_progress
            s = f.state
        if s == ModelFileStateEnum.READY:
            continue
        active_values.append(float(p) if p is not None else 0.0)
    if not active_values:
        return 100.0
    return sum(active_values) / len(active_values)


def _refresh_instance_download_progress(
    instance: ModelInstance, file: ModelFile, *, file_ready: bool = False
) -> bool:
    """Re-aggregate per-file progress into instance.download_progress (the
    overall bar). `file_ready` treats `file` as 100%/READY so it drops out of
    the active set and the bar can reach 100. Returns True if it changed."""
    if instance.download_progress == 100:
        return False
    if file_ready:
        aggregate = _aggregate_instance_download_progress(
            instance,
            file,
            override_progress=100.0,
            override_state=ModelFileStateEnum.READY,
        )
    else:
        aggregate = _aggregate_instance_download_progress(instance, file)
    if aggregate is not None and aggregate != instance.download_progress:
        instance.download_progress = aggregate
        return True
    return False


def _first_resolved_path(
    files: Optional[List[ModelFile]], *, preferred_cached_path: Optional[str] = None
) -> Optional[str]:
    """Choose a non-projector path, honoring an explicit remote cache selection."""
    if preferred_cached_path:
        preferred = _matching_resolved_path(
            (
                path
                for file in files or []
                if file.source != SourceEnum.LOCAL_PATH
                for path in file.resolved_paths or []
                if path and not is_mmproj_file(path)
            ),
            preferred_cached_path,
        )
        if preferred is not None:
            return preferred

    for file in files or []:
        for path in file.resolved_paths or []:
            if path and not is_mmproj_file(path):
                return path
    return None


async def _promote_to_starting_if_complete(
    session: AsyncSession, instance: ModelInstance
) -> bool:
    """When all files are ready, attach the LoRA mount list, backfill the
    resolved paths, and move to STARTING. The caller loads the instance's files
    before modifying it so completion checks preserve pending updates.
    Returns True if promoted."""
    if not _download_completed(instance):
        return False
    tokenizer_only = any(file.tokenizer_only for file in instance.model_files or [])
    if not await _required_workers_match_instance_cluster(
        session, instance, tokenizer_only=tokenizer_only
    ):
        return False
    # Promotion is the single choke point into STARTING, so ensure the resolved
    # paths always come from the current validated model files: the subordinate
    # path never sets them, concurrent events may carry a None snapshot, and
    # pruned cross-cluster links can leave stale paths behind.
    primary_files = [
        file
        for file in instance.model_files or []
        if _is_primary_instance_model_file(file, instance)
    ]
    valid_primary_paths = {
        path
        for file in primary_files
        for path in file.resolved_paths or []
        if path and not is_mmproj_file(path)
    }
    if not instance.resolved_path or instance.resolved_path not in valid_primary_paths:
        instance.resolved_path = _first_resolved_path(
            primary_files,
            preferred_cached_path=(
                instance.local_path
                if instance.source == SourceEnum.LOCAL_PATH
                else None
            ),
        )
    lora_skipped = []
    if not tokenizer_only:
        if instance.draft_model_source:
            valid_draft_paths = {
                path
                for file in instance.draft_model_files or []
                for path in file.resolved_paths or []
                if path and not is_mmproj_file(path)
            }
            if (
                not instance.draft_model_resolved_path
                or instance.draft_model_resolved_path not in valid_draft_paths
            ):
                instance.draft_model_resolved_path = _first_resolved_path(
                    instance.draft_model_files
                )
        mounted, lora_skipped = await _build_mounted_loras_payload(session, instance)
        if mounted is not None:
            instance.mounted_loras = mounted
    instance.state = ModelInstanceStateEnum.STARTING
    if lora_skipped:
        instance.state_message = "; ".join(lora_skipped)
    elif not _waits_for_pool_gpu(instance):
        instance.state_message = ""
    return True


def _waits_for_pool_gpu(instance: ModelInstance) -> bool:
    """Whether a replica says that its Pod waits for the GPU of its pool.

    Each Pod that is refused is followed by another start, and the wait goes on.
    Whoever sees a Pod run, or fail for another reason, takes the message back.
    """
    claim = instance.computed_resource_claim
    return (
        claim is not None
        and claim.device_pool is not None
        and instance.state_message in POOL_WAITS
    )


def _sync_main_worker_downloading(
    instance: ModelInstance, file: ModelFile, is_draft_model: bool
) -> bool:
    """Handle a main-worker file's DOWNLOADING event. Returns need_update."""
    # First file to start: flip to DOWNLOADING and seed the bar. Draft seeds 0
    # (tracked separately); primary/LoRA seeds the active-file aggregate.
    if instance.state == ModelInstanceStateEnum.INITIALIZING:
        instance.state = ModelInstanceStateEnum.DOWNLOADING
        instance.state_message = ""
        if is_draft_model:
            instance.download_progress = 0
        else:
            aggregate = _aggregate_instance_download_progress(instance, file)
            instance.download_progress = aggregate if aggregate is not None else 0
        return True

    if instance.state != ModelInstanceStateEnum.DOWNLOADING:
        return False

    if is_draft_model:
        if (
            file.download_progress != instance.draft_model_download_progress
            and instance.draft_model_download_progress != 100
        ):
            instance.draft_model_download_progress = file.download_progress
            return True
        return False

    # Primary/LoRA file: feed the aggregate bar.
    return _refresh_instance_download_progress(instance, file)


async def _sync_main_worker_ready(
    session: AsyncSession,
    instance: ModelInstance,
    file: ModelFile,
    is_draft_model: bool,
) -> bool:
    """Handle a main-worker file's READY event. Returns need_update."""
    need_update = False

    if is_draft_model:
        if (
            instance.draft_model_download_progress != 100
            or not instance.draft_model_resolved_path
        ):
            instance.draft_model_download_progress = 100
            if file.resolved_paths:
                instance.draft_model_resolved_path = file.resolved_paths[0]
            need_update = True
    else:
        # Only the primary file owns resolved_path; LoRA files use mounted_loras.
        if (
            _is_primary_instance_model_file(file, instance)
            and not instance.resolved_path
        ):
            # _first_resolved_path skips projector files so a file list that
            # arrives with the mmproj first cannot seed `-m` with CLIP weights.
            # Guard on a non-None result: a projector-only file leaves
            # resolved_path unset, and an unconditional need_update would
            # re-run the DB update on every subsequent READY sync.
            resolved = _first_resolved_path(
                [file],
                preferred_cached_path=(
                    instance.local_path
                    if instance.source == SourceEnum.LOCAL_PATH
                    else None
                ),
            )
            if resolved:
                instance.resolved_path = resolved
                need_update = True
        if _refresh_instance_download_progress(instance, file, file_ready=True):
            need_update = True

    if await _promote_to_starting_if_complete(session, instance):
        need_update = True
    elif instance.state == ModelInstanceStateEnum.INITIALIZING:
        # Some but not all files done.
        instance.state = ModelInstanceStateEnum.DOWNLOADING
        instance.state_message = ""
        need_update = True

    return need_update


async def sync_main_worker_model_file_state(
    session: AsyncSession,
    file: ModelFile,
    instance: ModelInstance,
    is_draft_model: bool = False,
):
    """Sync a main-worker model file's state onto its model instance."""

    # Re-load (with model_files) to avoid identity-map conflicts with a detached
    # instance from the caller, and to let progress aggregation read sibling rows.
    instance = await ModelInstance.one_by_id_with_model_files(session, instance.id)
    if not instance or instance.state == ModelInstanceStateEnum.ERROR:
        return
    if not _model_file_matches_instance_cluster(instance, file):
        logger.warning(
            "Skipping main worker model file %s state sync for instance %s: "
            "file cluster %s does not match instance cluster %s",
            file.id,
            instance.name,
            file.cluster_id,
            instance.cluster_id,
        )
        return

    logger.trace(
        f"Syncing model file {file.id} with model instance {instance.id}, file state: {file.state}, "
        f"progress: {file.download_progress}, message: {file.state_message}, instance state: {instance.state}"
    )

    if (
        file.state != ModelFileStateEnum.ERROR
        and instance.worker_id is not None
        and instance.state
        in (ModelInstanceStateEnum.INITIALIZING, ModelInstanceStateEnum.DOWNLOADING)
        and await _prune_invalid_instance_file_links(session, instance)
    ):
        instance.state = ModelInstanceStateEnum.INITIALIZING
        await ModelInstanceService(session).update(instance)
        await ensure_instance_model_file(session, instance, force_acquire=True)
        return

    need_update = False
    if file.state == ModelFileStateEnum.DOWNLOADING:
        need_update = _sync_main_worker_downloading(instance, file, is_draft_model)
    elif file.state == ModelFileStateEnum.READY and instance.state in (
        ModelInstanceStateEnum.DOWNLOADING,
        ModelInstanceStateEnum.INITIALIZING,
    ):
        need_update = await _sync_main_worker_ready(
            session, instance, file, is_draft_model
        )
    elif file.state == ModelFileStateEnum.ERROR:
        instance.state = ModelInstanceStateEnum.ERROR
        instance.state_message = file.state_message
        need_update = True

    if need_update:
        await ModelInstanceService(session).update(instance)


async def _sync_subordinate_worker(
    session: AsyncSession,
    instance: ModelInstance,
    subordinate: ModelInstanceSubordinateWorker,
    file: ModelFile,
) -> bool:
    """
    Sync one subordinate worker's file state. subordinate.download_progress is
    display-only (completion is decided by ModelFile state, not this field).
    Returns need_update.
    """
    if file.state == ModelFileStateEnum.DOWNLOADING:
        if file.download_progress == subordinate.download_progress:
            return False
        subordinate.download_progress = file.download_progress
        return True

    if file.state == ModelFileStateEnum.READY:
        # progress may already be 100 from the final DOWNLOADING report, so a
        # READY event must still re-check completion — gating on the progress
        # value would skip the STARTING transition and stick at 100%.
        need_update = subordinate.download_progress != 100
        subordinate.download_progress = 100
        if instance.state in (
            ModelInstanceStateEnum.DOWNLOADING,
            ModelInstanceStateEnum.INITIALIZING,
        ):
            if await _promote_to_starting_if_complete(session, instance):
                need_update = True
        return need_update

    if file.state == ModelFileStateEnum.ERROR:
        instance.state = ModelInstanceStateEnum.ERROR
        instance.state_message = file.state_message
        return True

    return False


async def sync_distributed_model_file_state(
    session: AsyncSession, file: ModelFile, instance: ModelInstance
):
    """Sync a subordinate-worker model file's state onto its model instance."""

    instance = await ModelInstance.one_by_id(session, instance.id)
    if (
        instance
        and file.state == ModelFileStateEnum.READY
        and instance.state
        in (ModelInstanceStateEnum.INITIALIZING, ModelInstanceStateEnum.DOWNLOADING)
    ):
        # Completion needs sibling files. Refresh before modifying nested progress
        # so pending JSON updates are not replaced by their persisted values.
        instance = await ModelInstance.one_by_id_with_model_files(session, instance.id)
    if not instance or instance.state == ModelInstanceStateEnum.ERROR:
        return
    if not _model_file_matches_instance_cluster(instance, file):
        logger.warning(
            "Skipping distributed model file %s state sync for instance %s: "
            "file cluster %s does not match instance cluster %s",
            file.id,
            instance.name,
            file.cluster_id,
            instance.cluster_id,
        )
        return

    if (
        not instance.distributed_servers
        or not instance.distributed_servers.download_model_files
    ):
        return

    subordinate = next(
        (
            item
            for item in instance.distributed_servers.subordinate_workers or []
            if item.worker_id == file.worker_id
        ),
        None,
    )
    if subordinate is None:
        return

    logger.trace(
        f"Syncing distributed model file {file.id} with model instance {instance.name}, file state: {file.state}, "
        f"progress: {file.download_progress}, message: {file.state_message}, instance state: {instance.state}"
    )

    if (
        file.state == ModelFileStateEnum.READY
        and instance.worker_id is not None
        and instance.state
        in (ModelInstanceStateEnum.INITIALIZING, ModelInstanceStateEnum.DOWNLOADING)
        and await _prune_invalid_instance_file_links(session, instance)
    ):
        instance.state = ModelInstanceStateEnum.INITIALIZING
        await ModelInstanceService(session).update(instance)
        await ensure_instance_model_file(session, instance, force_acquire=True)
        return

    if await _sync_subordinate_worker(session, instance, subordinate, file):
        flag_modified(instance, "distributed_servers")
        await ModelInstanceService(session).update(instance)


async def _build_mounted_loras_payload(
    session: AsyncSession, instance: ModelInstance
) -> Tuple[Optional[List[LoraListEntry]], List[str]]:
    """
    Build LoraListEntry list for Model.lora_list entries whose LoRA ModelFile
    is READY on this instance. Uses the caller's eagerly loaded model files
    when transitioning to STARTING to preserve pending instance updates.

    Returns (mounted_loras, skip_messages). skip_messages collects per-entry
    reasons for any LoRA that could not be resolved (invalid source config),
    so callers can surface them via instance.state_message.
    """
    model = await Model.one_by_id(session, instance.model_id)
    if not model:
        return None, []
    entries = normalized_lora_list(model)
    if not entries:
        return [], []
    out: List[LoraListEntry] = []
    skipped: List[str] = []
    files = [
        file
        for file in instance.model_files or []
        if _model_file_matches_instance_cluster(instance, file)
    ]
    primary_files = [
        file for file in files if _is_primary_instance_model_file(file, instance)
    ]
    for entry in entries:
        try:
            src = _instance_lora_source(entry, instance, primary_files)
            candidates = [
                file
                for file in files
                if file.model_source_index == src.model_source_index
            ]
            if any(
                _lora_file_matches_base_model(file, instance, primary_files)
                for file in candidates
            ):
                raise ValueError("resolves to the base model path")
        except ValueError as e:
            msg = f"LoRA {entry.lora_name!r} skipped: {e}"
            logger.warning("%s (instance=%s, entry=%s)", msg, instance.name, entry)
            skipped.append(msg)
            continue
        for f in candidates:
            if not f.is_lora:
                continue
            if f.state != ModelFileStateEnum.READY or not f.resolved_paths:
                continue
            out.append(
                LoraListEntry(
                    lora_name=lora_route_name_for(model.name, entry.lora_name),
                    lora_repo_name=entry.lora_repo_name,
                    source=entry.source,
                    huggingface_filename=entry.huggingface_filename,
                    model_scope_file_path=entry.model_scope_file_path,
                    local_path=entry.local_path,
                    path=f.resolved_paths[0],
                    model_file_id=f.id,
                )
            )
            break
    return out, skipped


def _download_completed(instance: Optional[ModelInstance]) -> bool:
    """True when every required ModelFile (primary, LoRA, draft) is READY and
    belongs to ``instance.cluster_id``. Pure check over an already-loaded
    instance — the caller owns the single eager load."""
    if instance is None or instance.worker_id is None:
        return False

    model_files = instance.model_files or []
    if not model_files and not instance.draft_model_source:
        return False

    if any(file.tokenizer_only for file in model_files):
        return (
            instance.worker_id is not None
            and any(file.worker_id == instance.worker_id for file in model_files)
            and all(
                file.tokenizer_only
                and file.state == ModelFileStateEnum.READY
                and file.resolved_paths
                and _model_file_matches_instance_cluster(instance, file)
                for file in model_files
            )
        )

    required_worker_ids = _get_worker_ids_for_file_download(instance)
    if not required_worker_ids:
        return False

    for model_file in model_files:
        if model_file.state != ModelFileStateEnum.READY or not (
            _model_file_matches_instance_cluster(instance, model_file)
        ):
            return False

    primary_worker_ids = {
        model_file.worker_id
        for model_file in model_files
        if _is_primary_instance_model_file(model_file, instance)
    }
    if not all(wid in primary_worker_ids for wid in required_worker_ids):
        return False

    if instance.draft_model_source:
        draft_files = instance.draft_model_files or []
        if not draft_files:
            return False
        for draft_file in draft_files:
            if draft_file.state != ModelFileStateEnum.READY or not (
                _model_file_matches_instance_cluster(instance, draft_file)
            ):
                return False
        draft_worker_ids = {draft_file.worker_id for draft_file in draft_files}
        if not all(wid in draft_worker_ids for wid in required_worker_ids):
            return False

    # Subordinate files are in instance.model_files (checked above) — the single
    # source of truth. The old subordinate_workers progress check raced with the
    # distributed sync path and could stick at DOWNLOADING after all hit 100%.
    return True


def _get_worker_ids_for_file_download(
    instance: ModelInstance,
) -> List[str]:
    """
    Get the all worker IDs of the model instance that are
    responsible for downloading the model files,
    including the main worker and distributed workers.
    """
    if instance.worker_id is None:
        return []

    worker_ids = [instance.worker_id]

    if (
        instance.distributed_servers
        and instance.distributed_servers.download_model_files
    ):
        worker_ids += [
            item.worker_id
            for item in instance.distributed_servers.subordinate_workers or []
            if item.worker_id
        ]

    return worker_ids


def _worker_matches_instance_cluster(
    instance: ModelInstance,
    worker_scopes: Dict[int, Tuple[Optional[int], Optional[int]]],
    worker_id: int,
) -> bool:
    """Return True only when ``worker_id`` is an active worker in ``instance.cluster_id``."""
    if instance.cluster_id is None:
        return False
    scope = worker_scopes.get(worker_id)
    if scope is None:
        return False
    worker_cluster_id, _ = scope
    return worker_cluster_id == instance.cluster_id


def _model_file_matches_instance_cluster(
    instance: ModelInstance,
    model_file: ModelFile,
) -> bool:
    """Require both instance and model file to belong to the same non-NULL cluster."""
    if instance.cluster_id is None or model_file.cluster_id is None:
        return False
    return model_file.cluster_id == instance.cluster_id


async def _get_worker_tenant_scopes(
    session: AsyncSession, worker_ids: Iterable[int]
) -> Dict[int, Tuple[Optional[int], Optional[int]]]:
    """Resolve ``(cluster_id, owner_principal_id)`` for each worker so newly
    created ModelFiles inherit the same tenant scope as their host worker —
    matching the route-side derivation in ``routes/model_files.create_model_file``.
    Without this, ModelFiles created by the controller come back with NULL
    tenant columns and are invisible to org principals."""
    scopes: Dict[int, Tuple[Optional[int], Optional[int]]] = {}
    unique_worker_ids = {wid for wid in worker_ids if wid is not None}
    if not unique_worker_ids:
        return scopes
    workers = await Worker.all_by_fields(
        session,
        {"deleted_at": None},
        extra_conditions=[Worker.id.in_(unique_worker_ids)],
        options=[defer(Worker.status)],
    )
    for worker in workers:
        scopes[worker.id] = (
            worker.cluster_id,
            getattr(worker, "owner_principal_id", None),
        )
    return scopes


async def new_workers_from_pool(
    session: AsyncSession, pool: WorkerPool
) -> List[Worker]:
    fields = {"deleted_at": None, "worker_pool_id": pool.id}
    current_workers = await Worker.all_by_fields(session, fields=fields)
    current_workers = [
        worker
        for worker in current_workers
        if worker.state not in [WorkerStateEnum.DELETING]
    ]
    # if has enough workers, no need to create more
    if len(current_workers) >= pool.replicas:
        return []
    delta = pool.replicas - len(current_workers)
    if pool.batch_size is not None and delta > pool.batch_size:
        delta = pool.batch_size
    provisioning_workers = [
        worker
        for worker in current_workers
        if worker.state in [WorkerStateEnum.PROVISIONING]
    ]
    # if has enough provisioning workers, no need to create more
    #
    # ``batch_size`` is optional and means "provision at most this many at a
    # time", so an unset one caps nothing -- exactly as the delta above already
    # reads it. Comparing it anyway raises TypeError on ``None <= 0``, which
    # the caller catches as a failed reconcile: the pool logs one line and then
    # never creates a worker, for any provider, because the retry hits the same
    # comparison.
    if pool.batch_size is not None and pool.batch_size <= len(provisioning_workers):
        return []
    new_workers = []
    for _ in range(delta):
        new_worker = Worker(
            hostname="",
            ip="",
            ifname="",
            port=0,
            worker_uuid="",
            cluster=pool.cluster,
            worker_pool=pool,
            provider=pool.cluster.provider,
            # Denormalize from cluster so tenant_list_conditions can match
            # without joining clusters. Mirrors the worker registration
            # path in routes/workers.update_worker_data.
            owner_principal_id=pool.cluster.owner_principal_id,
            name=f"pool-{pool.id}-"
            + ''.join(random.choices(string.ascii_lowercase + string.digits, k=8)),
            labels={
                "provider": pool.cluster.provider.value,
                "instance_type": pool.instance_type or "unknown",
                **pool.labels,
            },
            state=WorkerStateEnum.PENDING,
            status=WorkerStatus.get_default_status(),
        )
        new_workers.append(new_worker)
    return new_workers


class WorkerPoolController:
    """Worker pool controller creates new workers based on the worker pool configuration."""

    async def start(self):
        async for event in WorkerPool.subscribe(source="worker_pool_controller"):
            if event.type == EventType.HEARTBEAT:
                continue
            try:
                await self._reconcile(event)
            except Exception:
                # With the traceback: a pool that cannot reconcile creates no
                # workers at all, and the message alone ("'<=' not supported
                # between instances of 'NoneType' and 'int'") says nothing
                # about which pool or which line refused. ``logger.exception``
                # appends the exception itself, so interpolating it here would
                # only print it twice.
                logger.exception("Failed to reconcile worker pool")

    async def _reconcile(self, event: Event):
        """
        Reconcile the worker pool state with the current event.
        """
        # Only the id is needed -- the pool is re-read below either way -- so
        # an id-only payload (see Event) is as good as a hydrated one here.
        # On a DELETE the row is gone and one_by_id returns None.
        pool_event_id = resolve_event_id(event)
        if pool_event_id is None:
            # No row to reconcile. Return rather than passing None to
            # one_by_id, which warns ("fully NULL primary key identity cannot
            # load any object") and may raise in a future SQLAlchemy.
            return
        logger.info(f"Reconcile worker pool {pool_event_id} with event {event.type}")
        async with async_session() as session:
            pool = await WorkerPool.one_by_id(
                session, pool_event_id, options=[selectinload(WorkerPool.cluster)]
            )
            if pool is None or pool.deleted_at is not None:
                return
            # mark the data to avoid read after commit
            cluster_name = pool.cluster.name
            cluster = pool.cluster
            pool_id = pool.id
            workers = await new_workers_from_pool(session, pool)
            if len(workers) == 0:
                return
            ids = []
            for worker in workers:
                created_worker: Worker = await Worker.create(
                    session=session, source=worker, auto_commit=False
                )
                ids.append(created_worker.id)
            if cluster.state == ClusterStateEnum.PENDING:
                cluster.state = ClusterStateEnum.PROVISIONING
                cluster.state_message = None
                await populate_cluster_summary_counts(session, cluster)
                await cluster.update(session=session, auto_commit=False)
            await session.commit()
            logger.info(
                f"Created {len(ids)} new workers {ids} for cluster {cluster_name} worker pool {pool_id}"
            )


def _record_ssh_endpoint(
    provider_config: Dict[str, Any], instance: Optional[CloudInstance]
) -> bool:
    """Note where SSH answers, when the provider doesn't serve it on the
    instance's own address. Returns whether anything was written.

    Only providers that publish instances behind a mapped address report one;
    for the rest ``advertise_address:22`` is the answer and nothing is stored.
    Already-recorded endpoints are left alone so a later poll that happens to
    come back without the mapping can't erase it.
    """
    if instance is None or not instance.ssh_endpoint:
        return False
    if "ssh_endpoint" in provider_config:
        return False
    host, port = instance.ssh_endpoint
    ssh_endpoint: Dict[str, Any] = {"host": host, "port": port}
    # Omit an unknown user rather than storing "": the provider only fills it
    # in once the instance is up, and a consumer shouldn't have to tell an
    # empty string apart from an absent key.
    if instance.ssh_user:
        ssh_endpoint["user"] = instance.ssh_user
    provider_config["ssh_endpoint"] = ssh_endpoint
    return True


class CloudInstanceDeletionRetryError(Exception):
    """Raised when cloud VM or SSH key deletion fails transiently and must retry."""


class CloudProvisioningPendingError(Exception):
    """Raised when a cloud wait ends with nothing to persist and must retry.

    Each persisted provisioning step publishes the event that drives the next
    one. A wait that changed nothing publishes none, so it has to be re-queued.
    """


class WorkerProvisioningController:
    _PROVISIONING_CONCURRENCY = 8

    def __init__(self, cfg: Config):
        self._cfg = cfg
        self._queue: WorkQueue = WorkQueue()
        self._passes = asyncio.Semaphore(self._PROVISIONING_CONCURRENCY)
        self._dispatch_task: Optional[asyncio.Task] = None
        self._inflight: Dict[Any, asyncio.Task] = {}
        # Keys whose deletion is queued, running or backing off.
        self._deleting: Set[Any] = set()

    def start(self) -> None:
        if self._dispatch_task is None or self._dispatch_task.done():
            self._dispatch_task = asyncio.create_task(self._dispatch())

    async def stop(self) -> None:
        tasks: List[asyncio.Task] = []
        if self._dispatch_task is not None:
            self._dispatch_task.cancel()
            tasks.append(self._dispatch_task)
            self._dispatch_task = None
        for task in list(self._inflight.values()):
            task.cancel()
            tasks.append(task)
        self._inflight.clear()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        # A cancelled pass is not re-queued, so the replay after a restart has
        # to be let through.
        self._deleting.clear()

    def enqueue(self, event: Event) -> None:
        worker: Optional[Worker] = (
            event.data if isinstance(event.data, Worker) else None
        )
        if worker is None or worker.id is None:
            return
        if worker.state not in (
            WorkerStateEnum.PENDING,
            WorkerStateEnum.PROVISIONING,
            WorkerStateEnum.DELETING,
        ):
            return
        keys = (worker.id,)
        if worker.state == WorkerStateEnum.DELETING:
            # A deletion re-reads the row on every attempt, so further events
            # carry nothing new. Queueing them would skip the retry backoff,
            # including for the event published by recording the failure itself.
            if keys in self._deleting:
                return
            self._deleting.add(keys)
        self._queue.add(
            WorkEvent(
                keys=keys,
                type=_WORK_EVENT_TYPE_BY_BUS.get(event.type, WorkEventType.MODIFIED),
                object=event,
            )
        )

    async def _dispatch(self) -> None:
        while True:
            try:
                event = await self._queue.get()
                self._inflight[event.keys] = asyncio.create_task(self._process(event))
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Failed to dispatch provisioning worker event")

    async def _process(self, event: WorkEvent) -> None:
        keys = event.keys
        try:
            async with self._passes:
                await self._reconcile(event.object)
            self._queue.forget(keys)
            if event.object.data.state == WorkerStateEnum.DELETING:
                self._deleting.discard(keys)
        except asyncio.CancelledError:
            raise
        except CloudProvisioningPendingError as e:
            logger.warning(
                "Cloud instance for worker %s is not ready, retrying: %s", keys, e
            )
            self._queue.add_rate_limited(event)
        except CloudInstanceDeletionRetryError as e:
            logger.warning(
                "Failed to delete cloud instance for worker %s, retrying: %s",
                keys,
                e,
            )
            self._queue.add_rate_limited(event)
        except Exception:
            logger.exception("Failed to reconcile provisioning worker %s", keys)
            self._queue.add_rate_limited(event)
        finally:
            self._queue.done(keys)
            _ = self._inflight.pop(keys, None)

    @classmethod
    async def _create_ssh_key(
        cls,
        session: AsyncSession,
        client: ProviderClientBase,
        worker: Worker,
    ) -> int:
        """
        Generate a new ssh key pair,
        And Create ssh_key in cloud provider.
        Create SSHKey record without commit and returns it.
        """
        logger.info(f"Creating ssh key for worker {worker.name}")
        private_key, public_key = generate_ssh_key_pair()
        ssh_key = Credential(
            credential_type=CredentialType.SSH,
            public_key=public_key,
            encoded_private_key=private_key,
            ssh_key_options=SSHKeyOptions(
                algorithm="ED25519",
                length=0,
            ),
        )
        ssh_key_id = await client.create_ssh_key(worker.name, public_key)
        # None means the provider registered nothing (no SSH key API); leave
        # external_id NULL rather than storing the string "None", so teardown
        # knows there is no upstream key to delete.
        ssh_key.external_id = str(ssh_key_id) if ssh_key_id is not None else None
        ssh_key_rtn = await Credential.create(session, ssh_key, auto_commit=False)
        return ssh_key_rtn.id

    @classmethod
    async def _create_instances(
        cls,
        session: AsyncSession,
        client: ProviderClientBase,
        worker: Worker,
        cfg: Config,
    ) -> str:
        secret_fields = set(SensitivePredefinedConfig.model_fields.keys())
        secret_configs = (
            worker.cluster.worker_config.model_dump(include=secret_fields)
            if worker.cluster.worker_config
            else {}
        )
        ssh_key = await Credential.one_by_id(session, worker.ssh_key_id)
        if ssh_key is None:
            raise ValueError(f"SSH key {worker.ssh_key_id} not found")
        server_url = worker.cluster.server_url or cfg.server_external_url
        user_data = await client.construct_user_data(
            server_url=server_url,
            token=worker.cluster.registration_token,
            image_name=get_cluster_image_name(
                worker.cluster.worker_config,
                worker.cluster.system_default_container_registry,
                effective_registry,
            ),
            os_image=worker.worker_pool.os_image,
            secret_configs=secret_configs,
            worker_name=worker.name,
            # Providers with no SSH key API embed this in the cloud-config;
            # the ones that have one attach it by id instead and ignore it.
            ssh_public_key=ssh_key.public_key,
            trace_otlp_endpoint=worker_trace_endpoint(cfg),
        )
        to_create = construct_cloud_instance(worker, ssh_key, user_data.format())
        logger.info(f"Creating cloud instance for worker {worker.name}")
        logger.debug(f"Cloud instance configuration: {to_create}")
        return await client.create_instance(to_create)

    @classmethod
    async def _provisioning_started(
        cls,
        session: AsyncSession,
        client: ProviderClientBase,
        worker: Worker,
        instance: CloudInstance,
    ) -> bool:
        changed = True
        # Copy rather than alias: provider_config is a plain JSON column, so
        # SQLAlchemy only notices a write when the attribute is set to a
        # different object. Mutating the loaded dict in place and assigning it
        # back would leave the change unsaved.
        provider_config = dict(worker.provider_config or {})
        volumes = list(
            (getattr(worker.worker_pool.cloud_options, "volumes", None) or [])
        )
        volume_ids = provider_config.get("volume_ids", [])
        # Backfill a mapping that wasn't published yet the first time round.
        # wait_for_public_ip returns as soon as an address appears, which for a
        # provider that maps SSH elsewhere can be before the mapping exists —
        # and the branch below only runs while advertise_address is still
        # empty, so without this the hint would stay missing for good.
        backfilled = _record_ssh_endpoint(provider_config, instance)
        if backfilled:
            worker.provider_config = provider_config
        if worker.advertise_address is None or worker.advertise_address == "":
            try:
                instance = await client.wait_for_public_ip(worker.external_id)
                worker.advertise_address = (
                    instance.ip_address if instance.ip_address else ""
                )
                worker.state_message = "Waiting for volumes to attach"
                # Last in the branch on purpose: this is a display aid, and
                # failing to read it must not hold back the state machine.
                if _record_ssh_endpoint(provider_config, instance):
                    worker.provider_config = provider_config
            except InstanceProvisioningFailed:
                # Terminal on the provider side; see _provisioning_before_started.
                raise
            except Exception as e:
                logger.warning(
                    f"Failed to wait for instance {worker.external_id} to get public ip: {e}"
                )
        elif len(volumes) != len(volume_ids) and len(volumes) > 0:
            volume_ids = await client.create_volumes_and_attach(
                worker.id, worker.external_id, worker.cluster.region, *volumes
            )
            provider_config["volume_ids"] = volume_ids
            worker.provider_config = provider_config
        elif (
            len(volumes) == len(volume_ids)
            and worker.state == WorkerStateEnum.PROVISIONING
        ):
            # Membership, not hasattr: provider_config is a dict, so hasattr
            # was always False and this overwrote the ids of volumes that had
            # just been created -- losing the only record of them, so teardown
            # could never find the volumes to delete.
            if "volume_ids" not in provider_config:
                provider_config["volume_ids"] = []
            worker.provider_config = provider_config
            worker.state = WorkerStateEnum.INITIALIZING
            if worker.cluster.state != ClusterStateEnum.PROVISIONED:
                worker.cluster.state = ClusterStateEnum.PROVISIONED
                await populate_cluster_summary_counts(session, worker.cluster)
                await worker.cluster.update(session=session, auto_commit=False)
            worker.state_message = "Initializing: installing required drivers and software. The worker will start automatically after setup."
        else:
            changed = backfilled
        return changed

    @classmethod
    async def _provisioning_before_started(
        cls,
        session: AsyncSession,
        client: ProviderClientBase,
        worker: Worker,
        cfg: Config,
    ) -> Tuple[Optional[CloudInstance], bool]:
        """
        return started and changed
        """
        instance = None
        changed = False
        if worker.external_id is not None:
            instance = await client.get_instance(worker.external_id)
            # TODO should handle instance not exist problem
            if instance is None or instance.status == InstanceState.RUNNING:
                return instance, changed
        changed = True
        if worker.state == WorkerStateEnum.PENDING:
            worker.state = WorkerStateEnum.PROVISIONING
            worker.state_message = "Creating SSH key"
        elif worker.ssh_key_id is None:
            worker.ssh_key_id = await cls._create_ssh_key(session, client, worker)
            worker.state_message = "Creating cloud instance"
        elif worker.external_id is None:
            worker.external_id = await cls._create_instances(
                session, client, worker, cfg
            )
            worker.state_message = "Waiting for cloud instance started"
        elif worker.external_id is not None:
            try:
                # depress the timeout exception
                instance = await client.wait_for_started(worker.external_id)
                worker.state_message = "Waiting for instance's public ip"
            except InstanceProvisioningFailed:
                # The provider gave up on the instance, so polling it again on
                # the next reconcile would spin forever. Let it through to the
                # caller, which parks the worker in ERROR.
                raise
            except Exception as e:
                logger.warning(
                    f"Failed to wait for instance {worker.external_id} to start: {e}"
                )
        return instance, changed

    @classmethod
    async def _provisioning_instance(
        cls,
        session: AsyncSession,
        client: ProviderClientBase,
        worker: Worker,
        cfg: Config,
    ):
        # provider_config = worker.provider_config or {}
        # Phase I is to ensure instance running.
        instance, changed = await cls._provisioning_before_started(
            session, client, worker, cfg
        )
        if (
            not changed
            and instance is not None
            and instance.status == InstanceState.RUNNING
        ):
            # Phase II is to wait for instance infomation and attach volume.
            changed = await cls._provisioning_started(session, client, worker, instance)
        if changed:
            await WorkerService(session).update(
                worker=worker, source=None, auto_commit=False
            )

    @classmethod
    async def _delete_upstream_cloud_resources(
        cls,
        client: ProviderClientBase,
        worker: Worker,
        ssh_key: Optional[Credential],
    ) -> None:
        if worker.external_id is None:
            return
        try:
            await client.delete_instance(worker.external_id)
            if ssh_key and ssh_key.external_id:
                await client.delete_ssh_key(ssh_key.external_id)
        except Exception as e:
            logger.error(f"Failed to delete instance {worker.external_id}: {e}")
            raise CloudInstanceDeletionRetryError(
                f"Failed to delete instance {worker.external_id}: {e}"
            ) from e

    @classmethod
    async def _deleting_instance(
        cls,
        session: AsyncSession,
        client: ProviderClientBase,
        worker: Worker,
    ):
        if worker.external_id is None:
            return
        ssh_key = (
            await Credential.one_by_id(session, worker.ssh_key_id)
            if worker.ssh_key_id is not None
            else None
        )
        await cls._delete_upstream_cloud_resources(client, worker, ssh_key)
        # Remove local tracking only after upstream deletion is confirmed.
        if ssh_key:
            await ssh_key.delete(session, auto_commit=False)
        if worker.deleted_at is not None:
            await WorkerService(session).delete(worker, auto_commit=False)
        else:
            worker.external_id = None
            await WorkerService(session).update(
                worker=worker, source=None, auto_commit=False
            )

    @staticmethod
    async def _poll_public_ip(
        client: ProviderClientBase,
        worker: Worker,
        provider_config: Dict[str, Any],
        updates: Dict[str, Any],
    ) -> None:
        """Wait for the instance's address and add it to ``updates``.

        Raises:
            CloudProvisioningPendingError: The wait failed and ``updates`` holds
                nothing whose write would trigger another pass.
        """
        try:
            instance = await client.wait_for_public_ip(worker.external_id)
        except InstanceProvisioningFailed:
            raise
        except Exception as e:
            message = (
                f"Failed to wait for instance {worker.external_id} "
                f"to get public ip: {e}"
            )
            if not updates:
                raise CloudProvisioningPendingError(message) from e
            logger.warning(message)
            return
        updates["advertise_address"] = instance.ip_address or ""
        updates["state_message"] = "Waiting for volumes to attach"
        if _record_ssh_endpoint(provider_config, instance):
            updates["provider_config"] = provider_config

    @classmethod
    async def _poll_cloud_provisioning(
        cls,
        client: ProviderClientBase,
        worker: Worker,
    ) -> Tuple[Dict[str, Any], bool]:
        """Run long-lived cloud readiness/IP/volume operations outside a DB session.

        Returns:
            Tuple of ``(field_updates, cluster_provisioned)`` containing only
            the provisioning attributes modified during the cloud poll so
            concurrent worker updates are not overwritten when persisted.

        Raises:
            CloudProvisioningPendingError: The wait failed without any update
                to persist.
        """
        updates: Dict[str, Any] = {}
        instance = await client.get_instance(worker.external_id)
        if instance is None:
            # TODO should handle instance not exist problem
            return updates, False
        if instance.status == InstanceState.RUNNING:
            provider_config = dict(worker.provider_config or {})
            volumes = list(
                (getattr(worker.worker_pool.cloud_options, "volumes", None) or [])
            )
            volume_ids = provider_config.get("volume_ids", [])
            backfilled = _record_ssh_endpoint(provider_config, instance)
            if backfilled:
                updates["provider_config"] = provider_config
            if worker.advertise_address is None or worker.advertise_address == "":
                await cls._poll_public_ip(client, worker, provider_config, updates)
                return updates, False
            if len(volumes) != len(volume_ids) and len(volumes) > 0:
                volume_ids = await client.create_volumes_and_attach(
                    worker.id, worker.external_id, worker.cluster.region, *volumes
                )
                provider_config["volume_ids"] = volume_ids
                updates["provider_config"] = provider_config
                return updates, False
            if (
                len(volumes) == len(volume_ids)
                and worker.state == WorkerStateEnum.PROVISIONING
            ):
                if "volume_ids" not in provider_config:
                    provider_config["volume_ids"] = []
                updates["provider_config"] = provider_config
                updates["state"] = WorkerStateEnum.INITIALIZING
                updates["state_message"] = (
                    "Initializing: installing required drivers and software. "
                    "The worker will start automatically after setup."
                )
                cluster_provisioned = (
                    worker.cluster is not None
                    and worker.cluster.state != ClusterStateEnum.PROVISIONED
                )
                return updates, cluster_provisioned
            return updates, False

        try:
            await client.wait_for_started(worker.external_id)
            updates["state_message"] = "Waiting for instance's public ip"
            return updates, False
        except InstanceProvisioningFailed:
            raise
        except Exception as e:
            raise CloudProvisioningPendingError(
                f"Failed to wait for instance {worker.external_id} to start: {e}"
            ) from e

    async def check_server_external_url(self, cluster_server_url: Optional[str] = None):
        server_url = cluster_server_url or self._cfg.server_external_url
        if server_url is None or server_url == "":
            raise ValueError(
                "Cluster's server_url is not configured, Please edit cluster first."
            )
        import aiohttp
        from yarl import URL

        healthz_url = str(URL(server_url) / "healthz")
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(healthz_url, timeout=10) as resp:
                    if resp.status != 200:
                        raise ValueError(
                            f"External server healthz url {healthz_url} is not reachable, status code: {resp.status}"
                        )
        except Exception as e:
            raise ValueError(
                f"Failed to check external server healthz url {healthz_url}: {e}"
            )

    def _is_seam_overridden(self, method_name: str, default_func: Any) -> bool:
        """Return True when unit tests patch a provisioning/deletion seam."""
        if method_name in self.__dict__:
            return True
        cls_attr = getattr(type(self), method_name, None)
        return getattr(cls_attr, "__func__", cls_attr) is not default_func

    async def _load_reconcile_inputs(
        self, worker_id: int
    ) -> Optional[Tuple[Worker, CloudCredential, Optional[Credential]]]:
        preloaded_ssh_key: Optional[Credential] = None
        async with async_session() as session:
            worker = await Worker.one_by_id(
                session,
                worker_id,
                options=[
                    selectinload(Worker.cluster),
                    selectinload(Worker.worker_pool),
                ],
            )
            if not worker or worker.state not in (
                WorkerStateEnum.PENDING,
                WorkerStateEnum.PROVISIONING,
                WorkerStateEnum.DELETING,
            ):
                return None
            try:
                credential = await CloudCredential.one_by_id(
                    session, worker.cluster.credential_id
                )
                validate_cluster_credential(worker.cluster, credential)
                if (
                    worker.state == WorkerStateEnum.DELETING
                    and getattr(worker, "ssh_key_id", None) is not None
                    and not self._is_seam_overridden(
                        "_deleting_instance", _DEFAULT_DELETING_INSTANCE
                    )
                ):
                    preloaded_ssh_key = await Credential.one_by_id(
                        session, worker.ssh_key_id
                    )
            except Exception as e:
                await self._mark_worker_error(session, worker, e, rollback=True)
                return None
            return worker, credential, preloaded_ssh_key

    @staticmethod
    async def _persist_polled_provisioning(
        worker_id: int, updates: Dict[str, Any], cluster_provisioned: bool
    ) -> None:
        async with async_session() as session:
            current = await Worker.one_by_id(
                session,
                worker_id,
                options=[selectinload(Worker.cluster)],
            )
            if current is None or current.state not in (
                WorkerStateEnum.PENDING,
                WorkerStateEnum.PROVISIONING,
            ):
                return
            for field_name, value in updates.items():
                if field_name == "provider_config" and isinstance(value, dict):
                    merged_cfg = dict(current.provider_config or {})
                    for cfg_key, cfg_val in value.items():
                        if (
                            cfg_key == "volume_ids"
                            and not cfg_val
                            and merged_cfg.get("volume_ids")
                        ):
                            continue
                        merged_cfg[cfg_key] = cfg_val
                    current.provider_config = merged_cfg
                else:
                    setattr(current, field_name, value)
            cluster = getattr(current, "cluster", None)
            if cluster_provisioned and cluster is not None:
                if cluster.state != ClusterStateEnum.PROVISIONED:
                    cluster.state = ClusterStateEnum.PROVISIONED
                    await populate_cluster_summary_counts(session, cluster)
                    await cluster.update(session=session, auto_commit=False)
            await WorkerService(session).update(
                worker=current, source=None, auto_commit=False
            )
            await session.commit()

    @staticmethod
    async def _persist_completed_deletion(worker_id: int) -> None:
        async with async_session() as session:
            current = await Worker.one_by_id(
                session,
                worker_id,
                options=[
                    # Needed by the hard delete branch below: cascading to the
                    # worker's SYSTEM principal reads that ``lazy="noload"``
                    # relationship off the attached instance.
                    selectinload(Worker.system_principal),
                ],
            )
            if current is None:
                return
            if getattr(current, "ssh_key_id", None) is not None:
                ssh_key = await Credential.one_by_id(session, current.ssh_key_id)
                if ssh_key is not None:
                    await ssh_key.delete(session, auto_commit=False)
            if getattr(current, "deleted_at", None) is not None:
                await WorkerService(session).delete(current, auto_commit=False)
            elif getattr(current, "external_id", None) is not None:
                current.external_id = None
                await WorkerService(session).update(
                    worker=current, source=None, auto_commit=False
                )
            await session.commit()

    @staticmethod
    async def _close_provider_client(client: Any) -> None:
        close_fn = getattr(client, "aclose", None)
        if callable(close_fn):
            result = close_fn()
            if asyncio.iscoroutine(result):
                await result

    async def _record_retryable_delete_error(
        self, worker_id: int, exc: CloudInstanceDeletionRetryError
    ) -> None:
        async with async_session() as session:
            current = await Worker.one_by_id(session, worker_id)
            if current is not None and current.state == WorkerStateEnum.DELETING:
                current.state_message = str(exc)
                await WorkerService(session).update(
                    worker=current, source=None, auto_commit=True
                )

    async def _reconcile_in_session(
        self, client: ProviderClientBase, worker_id: int
    ) -> None:
        async with async_session() as session:
            current = await Worker.one_by_id(
                session,
                worker_id,
                options=[
                    selectinload(Worker.cluster),
                    selectinload(Worker.worker_pool),
                    selectinload(Worker.system_principal),
                ],
            )
            if current is None:
                return
            try:
                if current.state in (
                    WorkerStateEnum.PENDING,
                    WorkerStateEnum.PROVISIONING,
                ):
                    await self._provisioning_instance(
                        session, client, current, self._cfg
                    )
                elif current.state == WorkerStateEnum.DELETING:
                    await self._deleting_instance(session, client, current)
                await session.commit()
            except CloudInstanceDeletionRetryError:
                await session.rollback()
                raise
            except Exception as e:
                await self._mark_worker_error(session, current, e, rollback=True)

    async def _reconcile(self, event: Event):
        """
        When provisioning a worker, the state will transition from following steps:
        - PENDING - initial state for worker created by pool, the next state is PROVISIONING
        - PROVISIONING - begin provisioning with related info updated in worker object, the next state is PROVISIONED
        - PROVISIONED - done provisioning and waiting for worker to register
        - DELETING - worker is being deleted
        - ERROR - an error occurred during provisioning
        """
        worker: Worker = event.data
        if not worker or worker.state not in (
            WorkerStateEnum.PENDING,
            WorkerStateEnum.PROVISIONING,
            WorkerStateEnum.DELETING,
        ):
            return
        logger.info(
            f"Reconcile provisioning worker {event.data.name} with event {event.type}"
        )
        loaded = await self._load_reconcile_inputs(worker.id)
        if loaded is None:
            return
        worker, credential, preloaded_ssh_key = loaded
        client: Optional[ProviderClientBase] = None
        try:
            client = get_client_from_provider(
                worker.cluster.provider,
                credential=credential,
            )
            if worker.state == WorkerStateEnum.PENDING:
                await self.check_server_external_url(worker.cluster.server_url)

            if (
                not self._is_seam_overridden(
                    "_provisioning_instance", _DEFAULT_PROVISIONING_INSTANCE
                )
                and worker.state
                in (WorkerStateEnum.PENDING, WorkerStateEnum.PROVISIONING)
                and getattr(worker, "ssh_key_id", None) is not None
                and getattr(worker, "external_id", None) is not None
            ):
                updates, cluster_provisioned = await self._poll_cloud_provisioning(
                    client, worker
                )
                if updates:
                    await self._persist_polled_provisioning(
                        worker.id, updates, cluster_provisioned
                    )
                return

            if (
                not self._is_seam_overridden(
                    "_deleting_instance", _DEFAULT_DELETING_INSTANCE
                )
                and worker.state == WorkerStateEnum.DELETING
            ):
                await self._delete_upstream_cloud_resources(
                    client, worker, preloaded_ssh_key
                )
                await self._persist_completed_deletion(worker.id)
                return

            await self._reconcile_in_session(client, worker.id)
        except CloudInstanceDeletionRetryError as e:
            await self._record_retryable_delete_error(worker.id, e)
            raise
        except CloudProvisioningPendingError:
            raise
        except Exception as e:
            async with async_session() as session:
                current = await Worker.one_by_id(session, worker.id)
                if current is not None:
                    await self._mark_worker_error(session, current, e)
        finally:
            if client is not None:
                await self._close_provider_client(client)

    @staticmethod
    async def _mark_worker_error(
        session: AsyncSession,
        worker: Worker,
        exc: Exception,
        *,
        rollback: bool = False,
    ) -> None:
        message = f"Failed to provision or delete worker {worker.name}: {exc}"
        logger.exception(message)
        target = worker
        if rollback:
            # Rollback expires the instance, and reading an expired attribute
            # needs IO that an AsyncSession cannot do implicitly.
            worker_id = worker.id
            await session.rollback()
            target = await Worker.one_by_id(session, worker_id)
            if target is None:
                return
        target.state = WorkerStateEnum.ERROR
        target.state_message = message
        await WorkerService(session).update(
            worker=target, source=None, auto_commit=True
        )


_DEFAULT_PROVISIONING_INSTANCE = (
    WorkerProvisioningController._provisioning_instance.__func__
)
_DEFAULT_DELETING_INSTANCE = WorkerProvisioningController._deleting_instance.__func__


class ClusterController:
    def __init__(self, cfg: Config):
        self._cfg = cfg
        self._disable_gateway = cfg.gateway_mode == GatewayModeEnum.disabled
        self._k8s_config = get_async_k8s_config(cfg=cfg)
        self._higress_network_api: Optional[NetworkingHigressIoV1Api] = None

    async def start(self):
        """
        Start the controller.
        """
        # The API client owns an HTTP session, so a restarted start reuses it.
        if (
            self._cfg.gateway_mode != GatewayModeEnum.disabled
            and self._higress_network_api is None
        ):
            base_client = k8s_client.ApiClient(configuration=self._k8s_config)
            self._higress_network_api = NetworkingHigressIoV1Api(base_client)

        async for event in Cluster.subscribe(source="cluster_controller"):
            if event.type == EventType.HEARTBEAT:
                continue
            try:
                await self._reconcile(event)
            except Exception as e:
                logger.error(f"Failed to reconcile cluster: {e}")

    async def _reconcile(self, event: Event):
        """
        Reconcile the cluster state.
        """
        await self._sync_cluster_state(event)
        if self._disable_gateway:
            return
        await self._ensure_worker_mcp_bridge(event)

    async def _sync_cluster_state(self, event: Event):
        if event.type == EventType.DELETED:
            return
        cluster: Cluster = event.data
        if not cluster:
            return
        if cluster.provider in (
            ClusterProvider.Kubernetes,
            ClusterProvider.Docker,
        ):
            return
        async with async_session() as session:
            cluster: Cluster = await Cluster.one_by_id(session, cluster.id)
            if not cluster or cluster.provider in (
                ClusterProvider.Kubernetes,
                ClusterProvider.Docker,
            ):
                return
            result = await session.exec(
                select(func.count(Worker.id)).where(Worker.cluster_id == cluster.id)
            )
            worker_count = result.one()
            if (
                isinstance(worker_count, int)
                and worker_count == 0
                and cluster.state != ClusterStateEnum.PENDING
            ):
                cluster.state = ClusterStateEnum.PENDING
                cluster.state_message = (
                    "No workers have been provisioned for this cluster yet."
                )
                await populate_cluster_summary_counts(session, cluster)
                await cluster.update(session=session, auto_commit=True)

    async def _ensure_worker_mcp_bridge(self, event: Event):
        """
        The worker registry list for cluster is no longer needed.
        Use empty list to trigger MCPBridge controller to clean up the worker registries
        and proxies when cluster is created or deleted.
        """
        if self._cfg.gateway_mode == GatewayModeEnum.disabled:
            return
        if event.type not in (EventType.CREATED, EventType.DELETED):
            return
        # This runs on DELETED too -- cleaning up after a deleted cluster is
        # the point -- and the id is all it needs, so an id-only payload
        # (see Event) serves it just as well as a hydrated row.
        cluster_id = resolve_event_id(event)
        if cluster_id is None:
            return
        mcp_resource_name = mcp_handler.default_mcp_bridge_name
        desired_registries = []
        to_delete_prefix = mcp_handler.cluster_worker_prefix(cluster_id)
        try:
            await mcp_handler.ensure_mcp_bridge(
                client=self._higress_network_api,
                namespace=self._cfg.gateway_namespace,
                mcp_bridge_name=mcp_resource_name,
                desired_registries=desired_registries,
                to_delete_prefix=to_delete_prefix,
            )
        except Exception as e:
            logger.error(
                "Failed to ensure MCPBridge for cluster "
                f"{event_field(event.data, 'name', cluster_id)}: {e}"
            )
            raise


async def notify_model_ai_proxy_change(
    session: AsyncSession,
    model_ids: "Set[int]",
    *,
    changed_fields: Optional[Dict[str, Tuple[Any, Any]]] = None,
) -> None:
    """Enqueue the models whose ai-proxy reference set or runtime endpoints
    may have changed.

    Route CRUD does not write the ai-proxy CR — the Model controller owns
    it — so when a target appears or disappears (route create/update/
    delete, target add/remove, a state flip through the ACTIVE gate), or
    when an instance's runtime identity changes, the affected models are
    enqueued here and reconciled in gateway order. Deleted models need no
    event: their own delete event strips the entry.
    """
    for model_id in model_ids:
        if model_id is None:
            continue
        model = await Model.one_by_id(session, model_id)
        if model is None or model.deleted_at is not None:
            continue
        copied = Model.model_validate(model.model_dump())
        await event_bus.publish(
            MODEL_RECONCILE_TOPIC,
            Event(
                type=EventType.UPDATED,
                data=copied,
                changed_fields=dict(changed_fields) if changed_fields else {},
            ),
        )


async def notify_model_route_target(session: AsyncSession, model: Model, event: Event):
    # DELETED needs no route-target notification (the delete paths
    # publish their own events), and CREATED is the subscription replay
    # burst -- one per existing row at startup -- which the route resync
    # covers without a per-target fan-out.
    if event.type != EventType.UPDATED:
        return
    # A bare event is not evidence that nothing changed. The coordinator
    # drops ``changed_fields`` on the wire and ``Event`` defaults it to an
    # empty dict, so a cross-instance arrival is None-or-empty; either
    # way no field delta will ever appear again, because by the time this
    # runs the status change-gate has usually absorbed the diff already
    # -- ``sync_model_status`` wrote ``ready_replicas`` in an earlier
    # pass. The downstream write is diff-gated (``sync_gateway`` compares
    # against the live CR), so an extra notification costs one
    # comparison, not a CR rewrite. ``changes_unknown`` is the same
    # "the diff is incomplete" signal once the bus has coalesced the bare
    # event with a later fielded one, so it notifies on the same terms.
    should_notify = not event.changed_fields or event.changes_unknown
    if not should_notify and event.changed_fields:
        # ``native_anthropic_api`` is read where the route's ai-proxy provider
        # entry is built, and that only runs off a route event -- so without it
        # here, flipping the selector would change nothing until the deployment
        # happened to scale.
        #
        # `state` is what the target's ACTIVE gate reads, so a state change
        # has to reach the target even when the RUNNING count did not move
        # (a group whose upstream registration flips, for instance).
        #
        # WorkerController._notify_relatives synthesizes the worker_* fields.
        # In particular, worker_inference_path signals a change in serving
        # reachability that can affect routing even with the same replica count.
        related_fields = [
            "state",
            "ready_replicas",
            "replicas",
            "native_anthropic_api",
            "worker_proxy_address",
            "worker_proxy_mode",
            "worker_address",
            "worker_inference_path",
            "instance_endpoints",
        ]
        if cold_start.gate_installed():
            # Whether requests go to the cold-start entry hangs on both.
            related_fields += ["autoscaling_policy", "scaling_status"]
        for field in related_fields:
            if field in event.changed_fields:
                should_notify = True
                break
    if not should_notify:
        return
    model: Model = await Model.one_by_id(
        session=session,
        id=model.id,
    )
    if not model:
        return
    # The model may already be in the session's identity map, where get()
    # skips loader options and a noload relationship stays empty.
    targets = await ModelRouteTarget.all_by_fields(
        session, fields={"model_id": model.id, "deleted_at": None}
    )
    for target in targets:
        target_copy = ModelRouteTarget(**target.model_dump())
        await event_bus.publish(
            target_copy.__class__.__name__.lower(),
            Event(
                type=EventType.UPDATED,
                data=target_copy,
                changed_fields={
                    "model": (
                        {},
                        {
                            "id": model.id,
                            "name": model.name,
                            "state": model.state,
                            "ready_replicas": model.ready_replicas,
                            "replicas": model.replicas,
                        },
                    )
                },
            ),
        )


async def sync_categories_and_meta(
    session: AsyncSession, model: Model, event: Event
) -> Set[int]:
    """Propagate a model's derived ``categories`` / ``meta`` onto the route it
    created.

    Neither field is known when the route is born: `POST /models` copies
    whatever the caller sent (the UI sends neither, they are auto-detected)
    and the scheduler fills them in a second later, off `evaluate_gguf_model`
    / `evaluate_pretrained_config`. Only the Model is written there, so
    without this the route keeps the empty list it was created with -- and
    `/v1/models?categories=llm` filters on `ModelRoute.categories`, so the
    deployment silently stops being listed as an LLM.

    Queries `ModelRoute` directly rather than walking `model.model_routes`,
    for the reason `reconcile_route_target_states` spells out at length:
    `_reconcile` has already loaded this Model row twice by the time we get
    here (plainly for `sync_model_status`, then with
    `selectinload(model_route_targets)` inside `notify_model_route_target`),
    so a third fetch asking for `selectinload(model_routes)` hits the
    identity map, returns that same instance and never applies the loader
    option. `model_routes` is `lazy="noload"`, and an unloaded collection
    reads as `[]` rather than raising -- so the loop below found nothing to
    do, every time, for every model, without a single log line. Confirmed
    against a live database: a clean session yields the route, a session in
    `_reconcile`'s state yields none.

    `created_model_id` is also the more honest filter. The relationship goes
    through `ModelRouteTarget`, so a multi-target route reached from model A
    would have had A's categories written onto it even when B created it.

    Returns:
        Set of route IDs handled by this sync pass.
    """
    if event.type == EventType.DELETED:
        return set()
    model: Model = await Model.one_by_id(session=session, id=model.id)
    if not model:
        return set()
    routes = await ModelRoute.all_by_fields(
        session,
        fields={"created_model_id": model.id, "deleted_at": None},
    )
    # Plugins keep per-route state in meta under their registered names
    # and any extra keys they declare (the lb base capability's derived
    # ``lb_mode``). The model-sync wholesale meta replace would clobber
    # those keys, so they are carried over from the current row — model
    # metadata owns the rest.
    from gpustack.routes.plugins import route_plugin_meta_keys

    plugin_meta_keys = route_plugin_meta_keys()
    synced_route_ids: Set[int] = set()
    for route in routes:
        synced_route_ids.add(route.id)
        merged_meta = {
            # A plugin-named key in model.meta is ordinary user data,
            # not plugin state — it must not be able to forge or
            # resurrect plugin-owned keys on the route row.
            **{
                k: v for k, v in (model.meta or {}).items() if k not in plugin_meta_keys
            },
            **{k: v for k, v in (route.meta or {}).items() if k in plugin_meta_keys},
        }
        # The decision image spelling is a property of the route's live
        # targets, not of the creator model alone: a typesafe provider
        # target publishes the hosted spelling (it has no Model row), and a
        # creator that no longer targets its own route must not impose its
        # spelling. Derived from the targets so the replace publishes what
        # the route currently adds up to -- including nothing.
        merged_meta.pop(DECISION_IMAGE_INPUT_META_KEY, None)
        declared = await derive_decision_image_input(session, route.id)
        if declared is not None:
            merged_meta[DECISION_IMAGE_INPUT_META_KEY] = declared
        # Context length is a property of the route's live deployment targets,
        # not of the creator model alone. Derive it from live targets so this
        # sync and the target-side refresh always agree; when no selected
        # deployment target reports a context length, preserve the route's
        # existing context keys rather than copying a stale creator value or
        # erasing an operator-configured limit.
        derived_ctx = await derive_route_context_length(session, route.id)
        if derived_ctx is not None:
            merged_meta, _ = apply_route_context_length(merged_meta, derived_ctx)
        else:
            for key in CONTEXT_LENGTH_META_KEYS:
                merged_meta.pop(key, None)
                if route.meta and key in route.meta:
                    merged_meta[key] = route.meta[key]
        if route.categories != model.categories or route.meta != merged_meta:
            await ModelRouteService(session).update(
                model_route=route,
                source={"categories": model.categories, "meta": merged_meta},
                auto_commit=True,
            )
    await sync_target_routes_context_length(
        session, model.id, exclude_route_ids=synced_route_ids, event=event
    )
    return synced_route_ids


def _is_decision_payload(value: Any) -> bool:
    """Whether a provider config value -- a pydantic model, the raw dict an
    event payload can carry, or a bare type value -- names a decision
    provider type."""
    if isinstance(value, BaseModel):
        type_value = getattr(value, "type", None)
    elif isinstance(value, dict):
        type_value = value.get("type")
    else:
        type_value = value
    return type_value in DECISION_PROVIDER_TYPES


class ModelProviderController:
    def __init__(self, cfg: Config):
        self._config = cfg
        self._disable_gateway = cfg.gateway_mode == GatewayModeEnum.disabled
        self._k8s_config = get_async_k8s_config(cfg=cfg)
        self._higress_network_api: Optional[NetworkingHigressIoV1Api] = None
        self._higress_extension_api: Optional[ExtensionsHigressIoV1Api] = None
        # Provider ids whose decision entry changed but whose route
        # re-notification failed: the next reconcile re-runs the entry sync
        # (a no-op once written) and must still notify.
        self._decision_notify_owed: set = set()

    async def start(self):
        if self._disable_gateway:
            return
        # The API client owns an HTTP session, so a restarted start reuses it.
        if self._higress_network_api is None:
            base_client = k8s_client.ApiClient(configuration=self._k8s_config)
            self._higress_network_api = NetworkingHigressIoV1Api(base_client)
            self._higress_extension_api = ExtensionsHigressIoV1Api(base_client)

        async for event in ModelProvider.subscribe(source="model_provider_controller"):
            try:
                await self._reconcile(event)
            except Exception as e:
                logger.exception(f"Failed to reconcile model provider: {e}")

    async def _ensure_provider_registry(
        self,
        model_provider: ModelProvider,
        event: Event,
    ):
        # On DELETED both desired sets are empty and only the id is read, so
        # this path works off an id-only payload (see Event) -- which is what
        # a cross-instance delete carries, and skipping it would strand the
        # registry and proxy of a provider that no longer exists. Deriving
        # the two specs first would defeat that: they need a hydrated row and
        # their values are discarded here anyway.
        deleted = event.type == EventType.DELETED
        provider_id = resolve_event_id(event)
        provider_registry = (
            None if deleted else mcp_handler.provider_registry(model_provider)
        )
        registry_to_remove = provider_registry is None or deleted
        # Match by exact name (not prefix) so that deleting provider id "1" does
        # not also drop other providers whose id shares that numeric prefix
        # (e.g. "provider-10", "provider-11").
        to_delete_names = (
            [mcp_handler.provider_registry_name(provider_id)]
            if registry_to_remove
            else None
        )
        desired_registries = [] if registry_to_remove else [provider_registry]

        provider_proxy = None if deleted else mcp_handler.provider_proxy(model_provider)
        proxy_to_remove = provider_proxy is None or deleted
        to_delete_proxy_names = (
            [mcp_handler.provider_proxy_name(provider_id)] if proxy_to_remove else None
        )
        desired_proxies = [] if proxy_to_remove else [provider_proxy]

        try:
            await mcp_handler.ensure_mcp_bridge(
                client=self._higress_network_api,
                namespace=self._config.gateway_namespace,
                mcp_bridge_name=mcp_handler.default_mcp_bridge_name,
                desired_registries=desired_registries,
                desired_proxies=desired_proxies,
                to_delete_names=to_delete_names,
                to_delete_proxies_names=to_delete_proxy_names,
            )
        except Exception as e:
            logger.error(
                "Failed to ensure MCPRegistry for model provider "
                f"{event_field(model_provider, 'name', provider_id)}: {e}"
            )
            raise

    async def _ensure_provider_ai_proxy_config(self):
        try:
            async with async_session() as session:
                providers = await ModelProvider.all_by_field(
                    session,
                    "deleted_at",
                    None,
                )
                provider_config_list, match_rules = (
                    mcp_handler.provider_proxy_plugin_spec(*providers)
                )
                await mcp_handler.ensure_wasm_plugin(
                    api=self._higress_extension_api,
                    name=mcp_handler.gpustack_ai_proxy_name,
                    namespace=self._config.gateway_namespace,
                    spec_diff=partial(
                        mcp_handler.ai_proxy_diff_spec,
                        expected_providers=provider_config_list,
                        expected_match_rules=match_rules,
                        operating_id_prefix=mcp_handler.provider_id_prefix,
                        cfg=self._config,
                    ),
                )
        except Exception as e:
            logger.error(f"Failed to ensure provider's ai_proxy config: {e}")
            raise

    async def _ensure_decision_service_config(self, provider_id: int) -> bool:
        """Reconcile this provider's own entry in the gpustack-lb-decision-
        service providers catalogue (the gpustack-lb-typesafe type
        ModelProviders — per-entry, the ai-proxy discipline). Separate
        from the ai-proxy pass: a different CR, a different set of
        providers, and a failure in one must not mask the other.

        Returns whether the entry changed — the caller's route
        re-notification gate."""
        try:
            async with async_session() as session:
                return await sync_decision_provider_entry(
                    cfg=self._config,
                    session=session,
                    extensions_api=self._higress_extension_api,
                    provider_id=provider_id,
                )
        except Exception as e:
            logger.error(
                "Failed to ensure decision-service entry for provider %s: %s",
                provider_id,
                e,
            )
            raise

    async def _notify_decision_service_routes(
        self, event: Event, entry_changed: bool = False
    ) -> None:
        """Re-reconcile routes whose decision-service section is affected by
        a provider change: a deletion (row or id-only payload -- it cannot
        be ruled out that the deleted row was a decision provider), a type
        move off or back onto the decision types, a ``models`` cache
        refresh, or a change of the provider's default ``model`` -- any of
        these can flip what the render guard decides. The reconcile then
        strips or restores each matchRule while the stored policy is left
        untouched.

        ``entry_changed`` (this reconcile's catalogue entry sync) notifies
        too, as does an id owed by a previously failed notification: the
        next reconcile's entry sync is a no-op after the write, and
        without the bridge the routes' stale rules would linger.

        Field access goes through ``event_field``/``resolve_event_id``:
        cross-instance events can carry an id-only payload where attribute
        access would raise before any notification went out."""
        provider_id = resolve_event_id(event)
        if provider_id is None:
            return
        changed = event.changed_fields or {}
        owed = provider_id in self._decision_notify_owed
        if event.type == EventType.DELETED:
            payload_config = event_field(event.data, "config")
            if not (entry_changed or owed):
                if payload_config is not None and not _is_decision_payload(
                    payload_config
                ):
                    return
        else:
            config_change = changed.get("config")
            # changed_scalar normalizes both producer shapes: the local
            # find_history path stores ([old], [new]) and the cross-instance
            # detect_changes path stores a flat (old, new).
            old_value = (
                changed_scalar(config_change[0])
                if config_change and len(config_change) > 0
                else None
            )
            new_value = (
                changed_scalar(config_change[1])
                if config_change and len(config_change) > 1
                else None
            )
            was_decision = old_value is not None and _is_decision_payload(old_value)
            is_decision = new_value is not None and _is_decision_payload(new_value)

            def _payload_model(value) -> Optional[Any]:
                if isinstance(value, BaseModel):
                    return getattr(value, "model", None)
                if isinstance(value, dict):
                    return value.get("model")
                return None

            model_changed = _payload_model(old_value) != _payload_model(new_value)
            # notify when the provider left or re-entered the decision
            # types (a stripped rule can come back), when its default model
            # changed (the effective alias a route renders may be valid
            # again), or when the pulled models cache changed (an alias may
            # have gone)
            if not (
                entry_changed
                or owed
                or was_decision != is_decision
                or (is_decision and model_changed)
                or "models" in changed
            ):
                return
        try:
            async with async_session() as session:
                policies = await CapabilityPolicy.all_by_fields(
                    session, fields={"capability": "decision-service"}
                )
                route_ids = decision_referencing_route_ids(policies, provider_id)
                for route_id in sorted(route_ids):
                    route = await ModelRoute.one_by_id(session, route_id)
                    if route is None:
                        continue
                    route_copy = ModelRoute.model_validate(route.model_dump())
                    await event_bus.publish(
                        route_copy.__class__.__name__.lower(),
                        Event(type=EventType.UPDATED, data=route_copy),
                    )
            self._decision_notify_owed.discard(provider_id)
        except Exception as e:
            # The owed id is what makes the next provider event retry this
            # notification: its entry sync will report unchanged, and the
            # routes' rules would otherwise stay stale.
            self._decision_notify_owed.add(provider_id)
            logger.error(
                "Failed to notify decision-service routes for provider %s: %s",
                provider_id,
                e,
            )

    async def _notify_provider_model_routes(
        self, session: AsyncSession, model_provider: ModelProvider, event: Event
    ):
        if event.type != EventType.UPDATED:
            return
        changed_fields = event.changed_fields or {}
        should_notify = False
        if "config" not in changed_fields:
            return

        old_config, new_config = (
            changed_scalar(side) for side in changed_fields["config"]
        )
        old_config = (
            old_config.model_dump()
            if isinstance(old_config, BaseModel)
            else old_config or {}
        )
        new_config = (
            new_config.model_dump()
            if isinstance(new_config, BaseModel)
            else new_config or {}
        )

        # use hardcoded fields to determine whether to notify.
        # For ProviderConfigType, including:
        # - openaiCustomUrl
        # - ollamaServerHost
        # - difyApiUrl
        # - claudeCustomUrl
        # - qwenDomain
        # The above fields will affect the registry type of the provider_registry,
        # it requires notifying ingress to regenerate registry destination.
        related_fields = [
            "openaiCustomUrl",
            "ollamaServerHost",
            "difyApiUrl",
            "claudeCustomUrl",
            "qwenDomain",
            # a typesafe endpoint decides the same registry attributes
            "endpoint",
        ]
        for field in related_fields:
            if old_config.get(field) != new_config.get(field):
                should_notify = True
                break
        if not should_notify:
            return
        targets = await ModelRouteTarget.all_by_fields(
            session=session,
            fields={"provider_id": model_provider.id},
            options=[selectinload(ModelRouteTarget.model_route)],
        )
        unique_routes = {
            target.model_route.id: target.model_route
            for target in targets
            if target.model_route is not None
        }
        for route in unique_routes.values():
            route_copy = ModelRoute.model_validate(route.model_dump())
            await event_bus.publish(
                route_copy.__class__.__name__.lower(),
                Event(type=EventType.UPDATED, data=route_copy),
            )

    async def _ensure_catalogues_and_notify(self, event: Event) -> None:
        """Run the ai-proxy and decision-service passes independently: both
        log-and-reraise on failure, so sequencing them directly would let an
        ai-proxy failure mask the decision-service catalogue sync and the
        route re-notification. Each runs regardless of the other; the first
        error (ai-proxy wins only because it is checked first) is re-raised
        after both had their chance."""
        ai_proxy_error: Optional[BaseException] = None
        decision_error: Optional[BaseException] = None
        try:
            await self._ensure_provider_ai_proxy_config()
        except Exception as e:
            ai_proxy_error = e
        entry_changed = False
        try:
            provider_id = resolve_event_id(event)
            if provider_id is not None:
                entry_changed = await self._ensure_decision_service_config(provider_id)
        except Exception as e:
            decision_error = e
        try:
            await self._notify_decision_service_routes(
                event, entry_changed=entry_changed
            )
        except Exception as e:
            # the notifier already logs its own errors; recorded so the
            # failure surfaces with the others instead of disappearing
            if decision_error is None:
                decision_error = e
        if ai_proxy_error is not None:
            raise ai_proxy_error
        if decision_error is not None:
            raise decision_error

    async def _reconcile(self, event: Event):
        """
        Reconcile the model provider.
        """
        model_provider: ModelProvider = event.data
        if not model_provider:
            return
        if event.type == EventType.DELETED:
            await self._ensure_provider_registry(model_provider, event)
            await self._ensure_catalogues_and_notify(event)
            return
        async with async_session() as session:
            model_provider: ModelProvider = await ModelProvider.one_by_id(
                session, model_provider.id
            )
            if not model_provider:
                return
            await self._ensure_provider_registry(model_provider, event)
            await self._ensure_catalogues_and_notify(event)
            await self._notify_provider_model_routes(session, model_provider, event)


class ModelRouteTargetController:
    def __init__(self, config: Config):
        self._config = config

    async def start(self):
        # Before the subscription, because the gap between them is the hole
        # this closes. The bus does not replay: a model that changed state
        # while this controller was down published an event nobody consumed,
        # and since the state then stops changing there is nothing left to
        # react to. A target can therefore sit UNAVAILABLE against a RUNNING
        # model indefinitely, with `/v1/models` empty.
        #
        # One sweep at startup answers it for every target at once, and costs
        # one pass over a table with as many rows as there are route targets.
        await self._resync_all_targets()

        async for event in ModelRouteTarget.subscribe(
            source="model_route_target_controller"
        ):
            try:
                await self._reconcile(event)
            except Exception as e:
                logger.exception(f"Failed to reconcile model route target: {e}")

    async def _resync_all_targets(self):
        """Re-derive every target's state from what it points at.

        Idempotent and write-on-difference, so a healthy fleet logs nothing
        and writes nothing.
        """
        try:
            async with async_session() as session:
                targets = await ModelRouteTarget.all(session)
                repaired = 0
                for target in targets:
                    model = None
                    if target.model_id is not None:
                        model = await Model.one_by_id(session, target.model_id)
                    desired = derive_route_target_state(target, model)
                    if target.state != desired:
                        logger.info(
                            "Startup resync: route target %s %s -> %s",
                            target.name,
                            target.state,
                            desired,
                        )
                        target.state = desired
                        await target.update(session=session, auto_commit=True)
                        repaired += 1
                if repaired:
                    logger.info(
                        "Startup resync corrected %d route target(s) whose "
                        "state had drifted from their model's.",
                        repaired,
                    )
        except Exception as e:
            # Never fatal: the controller's steady-state job is more important
            # than this repair, and the per-model pass in `sync_model_status`
            # is a second chance at the same correction.
            logger.warning("Route target startup resync failed: %s", e)

    async def _notify_parents(
        self, session: AsyncSession, target: ModelRouteTarget, event: Event
    ):
        if event.type not in (EventType.UPDATED, EventType.DELETED):
            return
        changed_fields = event.changed_fields
        if not target or (not changed_fields and event.type != EventType.DELETED):
            return
        should_notify_fields = [
            "state",
            "provider_id",
            "model_id",
            "overridden_model_name",
            "model",
            # LB candidate-shaping columns — a change here must re-render
            # the gateway candidates config, same as a weight or name edit
            "weight",
            "max_running_requests",
            "groups",
            # The fallback path (fallback ingress, filter, mapper rules)
            # turns on and off with a target's fallback codes
            "fallback_status_codes",
        ]
        should_notify = event.type == EventType.DELETED
        if not should_notify:
            for field in should_notify_fields:
                if field in (changed_fields or {}):
                    should_notify = True
                    break
        if not should_notify:
            return
        try:
            model_route: ModelRoute = await ModelRoute.one_by_id(
                session,
                target.route_id,
                options=[selectinload(ModelRoute.route_targets)],
            )
            if not model_route:
                return
            copied_route = ModelRoute.model_validate(model_route.model_dump())
            # Stamp the derived counters from the target rows this very
            # notification is about. The route row itself is only corrected
            # one reconcile later (``ModelRouteController._sync_targets``,
            # triggered by this event), and a snapshot taken before that
            # carries pre-reconcile counters — publishing it would let a
            # stale ``ready_targets`` regress watch-stream clients past the
            # value the REST API already returns. Soft-deleted targets are
            # excluded: they linger in the table but no longer count.
            live_targets = [
                t for t in (model_route.route_targets or []) if t.deleted_at is None
            ]
            copied_route.targets = len(live_targets)
            copied_route.ready_targets = len(
                [t for t in live_targets if t.state == TargetStateEnum.ACTIVE]
            )
            await event_bus.publish(
                ModelRoute.__name__.lower(),
                Event(type=EventType.UPDATED, data=copied_route),
            )
            # A state flip crosses the ai-proxy existence gate, and a
            # model_id change crosses it for both models — enqueue them
            # so the Model controller rebuilds their entries from the new
            # reference set.
            if event.type == EventType.DELETED:
                await notify_model_ai_proxy_change(session, {target.model_id})
            else:
                changed = changed_fields or {}
                if "state" in changed:
                    await notify_model_ai_proxy_change(session, {target.model_id})
                if "model_id" in changed:
                    old_model_id, new_model_id = changed["model_id"]
                    await notify_model_ai_proxy_change(
                        session,
                        {
                            changed_scalar(old_model_id),
                            changed_scalar(new_model_id),
                        },
                    )
        except Exception as e:
            logger.error(f"Failed to notify model route for target {target.name}: {e}")

    async def _sync_state(
        self, session: AsyncSession, target: ModelRouteTarget, event: Event
    ):
        if event.type == EventType.DELETED:
            return
        # Handle ID-only events from distributed mode
        target_id = (
            target.id
            if hasattr(target, 'id')
            else target.get('id') if isinstance(target, dict) else None
        )
        if not target_id:
            return
        target: ModelRouteTarget = await ModelRouteTarget.one_by_id(session, target_id)
        if not target:
            return
        if target.provider_id is not None:
            target_state = TargetStateEnum.ACTIVE
        if target.model_id is not None:
            model = await Model.one_by_id(session, target.model_id)
            if not model:
                return
            # The servability gate: `Model.state`, not the RUNNING count.
            # `ModelRoute.ready_targets`, `/v1/models` and
            # `resolve_route_targets` are all defined off this target state,
            # so they follow from here. The route's weight / fallback / alias
            # mechanics are untouched.
            target_state = derive_route_target_state(target, model)
        if target.state != target_state:
            target.state = target_state
            await target.update(session=session, auto_commit=True)

    async def _update_orphan_route(
        self, session: AsyncSession, target: ModelRouteTarget, event: Event
    ) -> bool:
        """Release an orphaned route and return whether to notify its parents."""
        if event.type != EventType.DELETED or target.model_id is None:
            return True
        # Route writers lock the parent before editing its targets. Check the
        # committed bindings under that lock, including targets not yet ready.
        orphan_route = await ModelRoute.one_by_id(
            session, target.route_id, for_update=True
        )
        if (
            not orphan_route
            or orphan_route.deleted_at is not None
            or orphan_route.created_model_id is None
        ):
            return True
        if await ModelRouteTarget.exist_by_fields(
            session,
            {
                "route_id": orphan_route.id,
                "model_id": orphan_route.created_model_id,
                "deleted_at": None,
            },
        ):
            return True

        model = await Model.one_by_id(session, target.model_id)
        if not model or model.deleted_at is not None:
            return True
        # A manual detachment must keep the route available to other deployments.
        try:
            route_service = ModelRouteService(session=session)
            await route_service.update(
                orphan_route, source={"created_model_id": None}, auto_commit=True
            )
        except Exception as e:
            logger.error(f"Failed to transfer model route {orphan_route.id}: {e}")
            return True
        return False

    async def _reconcile(self, event: Event):
        target: ModelRouteTarget = event.data
        if not target:
            return
        # Every branch below keys off target fields (route_name, route_id,
        # model_id, state), none of which an unhydrated payload has (see
        # Event). Known gap: this controller exists to cover cascades that
        # bypass ModelRouteService, and it is leader-only, so nothing else
        # invalidates the route caches or transfers an orphaned route.
        # Closing it needs the deleted row's route_name, which no event can
        # carry, so it belongs in a periodic pass.
        if not isinstance(target, ModelRouteTarget):
            logger.warning(
                f"Model route target {resolve_event_id(event)} {event.type} "
                f"not reconciled: the event carries only an id and the row is "
                f"gone; route caches may be stale until the next write"
            )
            return
        async with async_session() as session:
            # Lock before any snapshot reads so the binding check also sees
            # concurrent target edits on databases using repeatable read.
            should_notify_parents = await self._update_orphan_route(
                session, target, event
            )
            # Cover cascade create/delete that bypass ModelRouteService.
            # UPDATED is skipped — it cannot change the resolved target set.
            if event.type in (EventType.CREATED, EventType.DELETED):
                route_service = ModelRouteService(session=session)
                if target.route_id is not None:
                    await delete_cache_by_key(
                        route_service.get_live_target_model_ids, target.route_id
                    )
                    await delete_cache_by_key(
                        route_service.get_model_auth_info_by_id, target.route_id
                    )
                route_name = target.route_name
                if route_name:
                    names = await collect_route_cache_names(
                        session, target.route_id, route_name
                    )
                    for name in names:
                        await delete_cache_by_key(
                            route_service.resolve_route_targets, name
                        )
                        await delete_cache_by_key(
                            route_service.get_model_auth_info_by_name, name
                        )

            if should_notify_parents:
                await self._notify_parents(session, target, event)
            await self._sync_state(session, target, event)


class ModelRouteController:
    def __init__(self, cfg: Config):
        self._config = cfg
        self._gateway_namespace = cfg.gateway_namespace
        self._k8s_config = get_async_k8s_config(cfg=cfg)
        self._disable_gateway = cfg.gateway_mode == GatewayModeEnum.disabled
        self._networking_api: Optional[k8s_client.NetworkingV1Api] = None
        self._higress_extension_api: Optional[ExtensionsHigressIoV1Api] = None
        self._networking_istio_api: Optional[NetworkingIstioIoV1Alpha3Api] = None
        self._resync_task: Optional[asyncio.Task] = None
        self._delayed_reconcile_tasks: Dict[int, Tuple[float, asyncio.Task]] = {}
        self._active_delayed_reconcile_tasks: Set[asyncio.Task] = set()
        # One reconcile at a time: the resync task and the subscription
        # loop below both drive ``_reconcile``, whose diff-gated writes
        # are read-compare-write on the shared gateway CRs. Interleaving
        # two passes lets a stale comparison clobber a fresher write.
        self._reconcile_lock = asyncio.Lock()

    def _cancel_delayed_reconcile(self, route_id: int) -> None:
        tasks = getattr(self, "_delayed_reconcile_tasks", None)
        if not tasks:
            return
        entry = tasks.pop(route_id, None)
        if entry is not None:
            entry[1].cancel()

    def _schedule_route_reconcile(self, route_id: int, delay_seconds: float) -> None:
        """Schedule a single follow-up reconcile for ``route_id`` after
        ``delay_seconds`` without blocking the active reconcile loop."""
        delay = max(0.0, delay_seconds)
        tasks = getattr(self, "_delayed_reconcile_tasks", None)
        if tasks is None:
            tasks = {}
            self._delayed_reconcile_tasks = tasks
        active = getattr(self, "_active_delayed_reconcile_tasks", None)
        if active is None:
            active = set()
            self._active_delayed_reconcile_tasks = active
        loop = asyncio.get_running_loop()
        fire_at = loop.time() + delay
        existing = tasks.get(route_id)
        if existing is not None:
            existing_fire_at, existing_task = existing
            if not existing_task.done() and existing_fire_at <= fire_at:
                return
            existing_task.cancel()

        async def _run_delayed() -> None:
            current_task = asyncio.current_task()
            try:
                await asyncio.sleep(delay)
                # Clear the pending slot before reconciling so a follow-up
                # schedule from inside _reconcile (e.g. timer wake-up slightly
                # before the wall-clock deadline) can arm a fresh timer.
                current = tasks.get(route_id)
                if current is not None and current[1] is current_task:
                    tasks.pop(route_id, None)
                async with self._reconcile_lock:
                    async with async_session() as session:
                        route = await ModelRoute.one_by_id(session, route_id)
                    if route is None or route.deleted_at is not None:
                        return
                    await self._reconcile(Event(type=EventType.UPDATED, data=route))
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.warning(
                    "Delayed gateway route reconcile failed for route %s: %s",
                    route_id,
                    e,
                )
            finally:
                current = tasks.get(route_id)
                if current is not None and current[1] is current_task:
                    tasks.pop(route_id, None)

        task = asyncio.create_task(_run_delayed())
        tasks[route_id] = (fire_at, task)
        active.add(task)
        # Done callbacks run even when a task is cancelled before its first
        # step, so cancelled tasks never leak in the active set.
        task.add_done_callback(active.discard)

    async def _cancel_all_delayed_reconciles(self) -> None:
        tasks = getattr(self, "_delayed_reconcile_tasks", None)
        active = getattr(self, "_active_delayed_reconcile_tasks", None)
        pending: Set[asyncio.Task] = set()
        if tasks:
            pending.update(task for _, task in tasks.values())
            tasks.clear()
        if active:
            pending.update(active)
            active.clear()
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    async def start(self):
        if not self._disable_gateway:
            # The API client owns an HTTP session, so a restarted start
            # reuses it.
            if self._networking_api is None:
                base_client = k8s_client.ApiClient(configuration=self._k8s_config)
                self._networking_api = k8s_client.NetworkingV1Api(base_client)
                self._higress_extension_api = ExtensionsHigressIoV1Api(base_client)
                self._networking_istio_api = NetworkingIstioIoV1Alpha3Api(base_client)
            # No synchronous first pass: the subscription below replays a
            # CREATED event per existing route, and the server's startup
            # cleanup retires orphaned artifacts -- only the periodic
            # repair loop is added here.
            self._resync_task = asyncio.create_task(self._resync_loop())

        try:
            async for event in ModelRoute.subscribe(source="model_route_controller"):
                try:
                    async with self._reconcile_lock:
                        await self._reconcile(event)
                except Exception as e:
                    logger.exception(f"Failed to reconcile model route: {e}")
        finally:
            if self._resync_task is not None:
                self._resync_task.cancel()
                await asyncio.gather(self._resync_task, return_exceptions=True)
                self._resync_task = None
            await self._cancel_all_delayed_reconciles()

    async def _resync_loop(self):
        interval = GATEWAY_ROUTE_RESYNC_INTERVAL_SECONDS
        if interval <= 0:
            return
        while True:
            await asyncio.sleep(interval)
            try:
                await self._resync_all_routes()
            except Exception as e:
                logger.warning("Periodic gateway route resync failed: %s", e)

    async def _resync_all_routes(self):
        """Reconcile every live route once; the periodic loop drives it.

        Write-on-difference like ``ModelRouteTargetController._resync_all_targets``:
        each pass rides the ordinary ``_reconcile``, whose gateway writes
        compare against the live CRs, so a healthy fleet reads and writes
        nothing.
        """
        try:
            # The id snapshot only seeds the sweep. Each row is re-read
            # under the reconcile lock below, so a rename or a config
            # edit that lands mid-sweep is written with its new values
            # rather than the stale snapshot.
            async with async_session() as session:
                route_ids = [
                    route.id
                    for route in await ModelRoute.all_by_fields(
                        session, fields={"deleted_at": None}
                    )
                ]
            for route_id in route_ids:
                try:
                    async with self._reconcile_lock:
                        async with async_session() as session:
                            route = await ModelRoute.one_by_id(session, route_id)
                        if route is None or route.deleted_at is not None:
                            continue
                        await self._reconcile(Event(type=EventType.UPDATED, data=route))
                except Exception as e:
                    logger.error(
                        "Gateway route resync failed for route %s: %s",
                        route_id,
                        e,
                    )
            await self._cleanup_orphan_gateway_artifacts()
        except Exception as e:
            # Never fatal: the event-driven path keeps working regardless.
            logger.warning("Gateway route resync failed: %s", e)

    async def _cleanup_orphan_gateway_artifacts(self) -> None:
        """Retire gateway artifacts whose route row no longer exists.

        A DELETED event lost to a restart or a subscription gap leaves
        the ingress, the fallback filter, the mapper match rules and the
        generic-proxy entries behind with no row left for any sweep to
        reference; enumerating what this controller manages on the
        gateway retires them. The same set as the server's startup
        cleanup, on an interval.
        """
        try:
            async with self._reconcile_lock:
                async with async_session() as session:
                    routes = await ModelRoute.all_by_fields(
                        session, fields={"deleted_at": None}
                    )
                live = [route for route in routes if route.deleted_at is None]
                expected = [
                    mcp_handler.model_route_ingress_name(route.id) for route in live
                ]
                # FallbackPlugin creates a companion "...fallback.internal"
                # ingress per route that shares the route ingress prefix
                # and the managed labels; keep it out of the orphan set
                # the same way the startup cleanup does. Listing the
                # fallback name for every live route is conservative: a
                # name with no ingress behind it never matches.
                expected += [mcp_handler.fallback_ingress_name(n) for n in expected]
                await mcp_handler.cleanup_ingresses(
                    namespace=self._config.get_namespace(),
                    expected_names=expected,
                    config=self._k8s_config,
                    cleanup_prefix=mcp_handler.model_route_ingress_prefix,
                    reason="orphaned",
                    networking_api=self._networking_api,
                )
                await mcp_handler.cleanup_orphaned_fallback_filters(
                    resource_namespace=self._config.get_namespace(),
                    gateway_namespace=self._config.gateway_namespace,
                    expected_names=expected,
                    networking_istio_api=self._networking_istio_api,
                )
                await mcp_handler.cleanup_model_mapper(
                    namespace=self._config.gateway_namespace,
                    expected_ingresses=mcp_handler.route_rule_ingress_names(
                        [route.id for route in live],
                        resource_namespace=self._config.get_namespace(),
                        gateway_namespace=self._config.gateway_namespace,
                    ),
                    config=self._k8s_config,
                    api=self._higress_extension_api,
                )
                await mcp_handler.cleanup_generic_proxy_router(
                    routes=live,
                    k8s_config=self._k8s_config,
                    namespace=self._config.gateway_namespace,
                    api=self._higress_extension_api,
                )
        except Exception as e:
            # Never fatal: the next interval retries.
            logger.warning("Gateway orphan artifact cleanup failed: %s", e)

    async def _sync_targets(self, session: AsyncSession, event: Event) -> bool:
        if event.type == EventType.DELETED:
            return False
        model_route: ModelRoute = event.data
        if not model_route:
            return False
        # Reached only with a hydrated route -- the caller guards, and a
        # DELETE returned above -- so this is just the canonical way to read
        # the id, not id-only handling.
        model_route_id = resolve_event_id(event)
        if not model_route_id:
            return False
        model_route: ModelRoute = await ModelRoute.one_by_id(
            session,
            model_route_id,
        )
        if not model_route or model_route.deleted_at is not None:
            return False
        # Query targets directly rather than relying on selectinload over a
        # lazy="noload" relationship (which an identity-map hit leaves empty),
        # and exclude soft-deleted rows the same way ``_recount_route_targets``
        # does so the two writers can never fight over a diverging row.
        targets = await ModelRouteTarget.all_by_field(
            session, "route_id", model_route_id
        )
        live_targets = [t for t in targets if t.deleted_at is None]
        target_total = len(live_targets)
        ready_target_total = len(
            [t for t in live_targets if t.state == TargetStateEnum.ACTIVE]
        )
        model_route_service = ModelRouteService(session=session)
        if target_total == 0 and model_route.created_model_id is not None:
            await model_route_service.delete(model_route, auto_commit=True)
            return True

        derived_ctx = await derive_route_context_length(
            session, model_route.id, live_targets=live_targets
        )
        _, meta_changed = apply_route_context_length(
            model_route.meta,
            derived_ctx,
        )
        if (
            model_route.targets != target_total
            or model_route.ready_targets != ready_target_total
            or meta_changed
        ):
            # Lock the single route row and re-read its latest meta before
            # writing so concurrent route meta edits are not clobbered.
            locked = await ModelRoute.one_by_id(
                session, model_route_id, for_update=True, refresh=True
            )
            if not locked or locked.deleted_at is not None:
                return False
            updated_meta, locked_meta_changed = apply_route_context_length(
                locked.meta,
                derived_ctx,
            )
            if (
                locked.targets == target_total
                and locked.ready_targets == ready_target_total
                and not locked_meta_changed
            ):
                return False
            locked.targets = target_total
            locked.ready_targets = ready_target_total
            if locked_meta_changed:
                locked.meta = updated_meta

            await model_route_service.update(locked, auto_commit=True)
            return True
        return False

    async def _reconcile(self, event: Event):
        """
        Reconcile the model route.
        """
        if event.type == EventType.DELETED:
            deleted_route_id = resolve_event_id(event)
            if deleted_route_id is not None:
                self._cancel_delayed_reconcile(deleted_route_id)
        model_route: ModelRoute = event.data
        if not model_route:
            return
        # sync_gateway and distribute_models_to_user both need the row's
        # fields (name for the ingress names, model_dump for the per-user
        # copies), which an unhydrated payload does not have (see Event).
        # Known gap, not a safe skip: re-reading is not an option either
        # (ModelRouteService.delete takes the default hard-delete path), and
        # this controller is leader-only. Deletes through the API are still
        # covered -- the service drops the route caches itself, and that
        # invalidation is broadcast -- so what is uncovered is the cascade
        # path this controller exists for.
        if not isinstance(model_route, ModelRoute):
            logger.warning(
                f"Model route {resolve_event_id(event)} {event.type} not "
                f"reconciled: the event carries only an id and the row is "
                f"gone; gateway config for it may be stale"
            )
            return
        async with async_session() as session:
            # sync targets will update model route record so make sure to do it before other operations
            updated = await self._sync_targets(session, event)
            if not self._disable_gateway and not updated:
                await sync_gateway(
                    cfg=self._config,
                    session=session,
                    event=event,
                    networking_api=self._networking_api,
                    extensions_api=self._higress_extension_api,
                    model_route=model_route,
                    istio_networking_api=self._networking_istio_api,
                    schedule_reconcile=self._schedule_route_reconcile,
                )
            await distribute_models_to_user(session, model_route, event)
