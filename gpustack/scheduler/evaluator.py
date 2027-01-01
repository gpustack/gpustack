import asyncio
from contextvars import ContextVar
import hashlib
import json
import logging
import os
from collections import defaultdict
from dataclasses import dataclass, field
from functools import partial
from typing import (
    Any,
    Awaitable,
    Callable,
    Dict,
    Iterator,
    List,
    Mapping,
    Optional,
    Set,
    Tuple,
)

from gpustack_runtime.detector import ManufacturerEnum
from sqlalchemy.orm import selectinload
from sqlmodel.ext.asyncio.session import AsyncSession
from sqlmodel.sql.expression import SelectOfScalar
from cachetools import TTLCache
from aiolimiter import AsyncLimiter

from gpustack.utils.inference_backend import (
    ScopedBackendFamilies,
    backend_family_from_definition,
    load_backend_definition,
    load_model_backend_families,
)
from gpustack.schemas.inference_backend import (
    BackendSourceEnum,
    is_built_in_backend,
)
from gpustack.api.exceptions import HTTPException
from gpustack.client.worker_filesystem_client import WorkerFilesystemClient
from gpustack.config.config import Config
from gpustack.policies.base import ModelInstanceScheduleCandidate, WorkerFilter
from gpustack.policies.worker_filters.backend_framework_filter import (
    BackendFrameworkFilter,
)
from gpustack.policies.candidate_selectors.vllm_resource_fit_selector import (
    ray_occupied_worker_ids,
)
from gpustack.policies.worker_filters.gpu_schedulability_filter import (
    GPUSchedulabilityFilter,
)
from gpustack.policies.worker_filters.cluster_filter import ClusterFilter
from gpustack.policies.worker_filters.label_matching_filter import (
    LabelMatchingFilter,
)
from gpustack.policies.worker_filters.local_path_filter import (
    cached_path_diagnostics,
    reuse_path_checks,
)
from gpustack import envs
from gpustack.routes.models import validate_model_in
from gpustack.policies.utils import _CACHED_ESTIMATE_VRAM, gpu_pool_width
from gpustack.scheduler import port_budget, scheduler
from gpustack.scheduler.metadata_errors import (
    VLLMBackendUnavailable,
    transient_metadata_error,
)
from gpustack.scheduler.group_schedule import (
    end_read_transaction,
    hold_read_transaction,
)
from gpustack.scheduler.calculator import (
    _CACHED_PRETRAINED_CONFIG,
    get_pretrained_config_with_workers,
)
from gpustack.server.cache import evaluation_defaults_revision
from gpustack.server.catalog import get_catalog_spec_by_source_key
from gpustack.server.cache_provider_catalog import (
    cache_provider_catalog_revision,
    get_cache_provider,
)
from gpustack.server.cache_services import cache_engine_version_issue
from gpustack.schemas.cache_services import CacheService, CacheServiceInstance
from gpustack.schemas.clusters import Cluster
from gpustack.policies.base import MemberResourceClaim
from gpustack.schemas.model_evaluations import (
    InstancePlacement,
    PlacementPreview,
    PlacementWorker,
    ModelEvaluationResult,
    ModelSpec,
    ResourceClaim,
    RoleResourceClaim,
    RoleResourceDemand,
)
from gpustack.schemas.models import (
    get_backend,
    ModelInstance,
    member_worker_ids,
    ModelSpecBase,
    SGLangRoutingPlan,
    BackendEnum,
    RoleNameEnum,
    SourceEnum,
    find_role,
    get_backend_family,
    get_engine_version,
    is_frozen_pd_role,
    is_gguf_model,
    is_image_or_video_model,
    is_audio_model,
    is_llm_model,
    is_omni_model,
    role_container_resources,
    role_effective_model,
    role_takes_no_accelerator,
    shared_cache_service_ids_by_role,
    require_backend_family,
)
from gpustack.schemas.principals import _platform_principal_id
from gpustack.server.cache_service_resources import (
    cache_resource_reservations,
)
from gpustack.policies.resource_view import ResourceView, compute_workers_allocated
from gpustack.scheduler.group_capacity import (
    GroupCapacity,
    attendant_demands,
    role_demands,
)
from gpustack.scheduler.group_schedule import (
    cache_instances_in,
    gather_request,
    stand_in,
)
from gpustack.scheduler.group_solver import (
    GroupPlacement,
    RoleDemand,
    solve_group_placement,
)
from gpustack.topology.tree import TopologyError
from gpustack.topology.view import build_view
from gpustack.schemas.workers import GPUDeviceStatus, Worker, WorkerStateEnum
from gpustack.server.worker_selector import WorkerPathCheckError, WorkerSelector

from gpustack.utils.gpu import (
    all_gpu_match,
    copy_worker_with_gpu_devices,
    any_gpu_match,
    find_one_gpu,
    compare_compute_capability,
)
from gpustack.scheduler.offer_slot import _stand_in_for
from gpustack.utils.command import flatten_to_argv, sglang_run_command_args
from gpustack.utils.model_instance_workers import (
    sglang_routing_plan,
    sglang_runner_for_image,
)
from gpustack.utils.context_length import (
    MIN_CONTEXT_LENGTH,
    default_context_length_cap,
    estimate_available_kv_bytes_per_gpu,
    get_context_length_param_name,
    has_explicit_context_length,
    is_context_length_applicable,
    recommend_context_length,
    resolve_kv_cache_dtype_from_parameters,
    split_command_arguments,
    vllm_placement_arguments,
)
from gpustack.utils.template import (
    command_variables,
    deployment_variables,
    placeholders as template_placeholders,
    render as render_template,
)
from gpustack.utils.envs import should_skip_model_evaluation
from gpustack.utils.redaction import collect_secrets, redact_text
from gpustack.utils.hybrid_attention import (
    HYBRID_MODEL_DOC_URL,
    is_hybrid_attention,
)
from gpustack.validation.pd.common import pairing_metadata_model
from gpustack.validation.pd.environment import PDPairingError
from gpustack.validation.pd.pairing import hybrid_mtp_error, one_sided_mtp_role
from gpustack.validation.scheduler import (
    EngineCompatibilityError,
    EngineValidation,
    pair_validation,
    server_validation,
    skip_legacy_pairing,
    validation_mode,
)
from gpustack.utils.vllm_kv_cache import (
    VLLM_SIMPLE_CPU_OFFLOAD_MIN_VERSION,
    candidate_gpu_targets,
    is_vllm_local_kv_cache_vendor_supported,
    is_vllm_prefix_caching_disabled,
    resolve_vllm_target_version,
    uses_vllm_native_cpu_offload,
    vllm_local_kv_cache_unsupported_reason,
    worker_platform_arch,
)
from gpustack.utils.hub import (
    auth_check,
    get_hugging_face_model_min_gguf_path,
    get_model_scope_model_min_gguf_path,
    is_repo_cached,
)
from gpustack.utils.task import run_in_thread
from gpustack.utils.profiling import time_decorator
from gpustack.utils.model_resources import non_model_workload_enabled

# Tracks whether the incoming evaluation spec already carried backend_parameters
# before set_default_spec ran, without changing evaluate_model's signature.
_EVAL_USER_SUPPLIED_BACKEND_PARAMS: ContextVar[Optional[bool]] = ContextVar(
    "_eval_user_supplied_backend_params", default=None
)
_EVAL_EXTERNAL_METADATA_FAILED: ContextVar[Optional[List[bool]]] = ContextVar(
    "_eval_external_metadata_failed", default=None
)


def _mark_external_metadata_failed(model: Optional[ModelSpecBase] = None) -> None:
    if model is not None and model.source != SourceEnum.LOCAL_PATH:
        return
    flag = _EVAL_EXTERNAL_METADATA_FAILED.get()
    if flag is not None:
        flag[0] = True


logger = logging.getLogger(__name__)

evaluate_cache = TTLCache(
    maxsize=envs.MODEL_EVALUATION_CACHE_MAX_SIZE, ttl=envs.MODEL_EVALUATION_CACHE_TTL
)

# To reduce the likelihood of hitting the Hugging Face API rate limit (600 RPM)
# Limit the number of concurrent evaluations to 50 per 10 seconds
evaluate_model_limiter = AsyncLimiter(50, 10)

LMCACHE_PROVIDER_NAME = "LMCache"
"""The cache provider whose connector constrains hybrid models: vLLM
raises the attention block size until an attention page holds a whole
recurrent-state page, and the cache server registers a chunk only when
its own chunk size is a multiple of that block size."""

LMCACHE_HYBRID_SERVICE_FIELD = "chunk_size"
LMCACHE_HYBRID_SERVICE_PARAMETER = "--separate-object-groups"
"""What an LMCache service needs before a hybrid model can attach to it.
Neither is a default, so a service created and left alone fails the
engine's chunk/block assertion at startup."""


def _doc_link(text: str = "documentation") -> str:
    """The hybrid-model procedure as a link a message can carry.

    An anchor rather than a bare URL, the way worker state messages carry
    theirs: the address is long enough to be cut off where a message is
    rendered, and it is the words around it the reader acts on.
    """
    return f"<a href='{HYBRID_MODEL_DOC_URL}'>{text}</a>"


LMCACHE_HYBRID_SERVICE_NOTE = (
    "Set the cache service's 'Chunk Size' to a multiple of the model's vLLM "
    f"attention block size, and add '{LMCACHE_HYBRID_SERVICE_PARAMETER}' to "
    "the cache server's parameters."
)
"""What to do about it, quoted the way the message quotes the service's
name: what the reader types or picks out of a form is a literal."""


async def _load_evaluation_workers(
    session: AsyncSession,
    fields: Dict[str, Any],
    extra_conditions: List[Any],
    worker_conditions: Optional[List[Any]],
    visible_clusters: Optional[SelectOfScalar[int]],
) -> List[Worker]:
    """Load non-terminal workers for evaluation via lightweight summaries and
    cache/snapshot-backed hydration, returning a deterministic ID-sorted list."""
    from gpustack.server.cluster_load import session_dialect_name

    if not session_dialect_name(session):
        return await Worker.all_by_fields(
            session, fields=fields, extra_conditions=extra_conditions
        )

    if not worker_conditions:
        excluded_states = (
            WorkerStateEnum.PROVISIONING,
            WorkerStateEnum.DELETING,
            WorkerStateEnum.ERROR,
        )
        raw_light = await scheduler._load_light_worker_summaries(
            session,
            fields=fields,
            extra_conditions=[],
        )
        visible_cluster_ids = (
            set((await session.exec(visible_clusters)).all())
            if visible_clusters is not None
            else None
        )
        light_workers = [
            w
            for w in raw_light
            if getattr(w, "state", None) not in excluded_states
            and (
                visible_cluster_ids is None
                or getattr(w, "cluster_id", None) in visible_cluster_ids
            )
        ]
    else:
        light_workers = await scheduler._load_light_worker_summaries(
            session,
            fields=fields,
            extra_conditions=extra_conditions,
        )

    light_by_id = {w.id: w for w in light_workers if getattr(w, "id", None) is not None}
    workers = await scheduler._hydrate_workers_by_ids(
        session, list(light_by_id.keys()), light_by_id=light_by_id
    )
    # Deterministic worker order keeps evaluate_cache keys stable across
    # cache/snapshot/DB hydration splits and PostgreSQL MVCC tuple updates.
    workers.sort(key=lambda w: w.id if getattr(w, "id", None) is not None else -1)
    return workers


@time_decorator
async def evaluate_models(
    config: Config,
    session: AsyncSession,
    model_specs: List[ModelSpec],
    cluster_id: Optional[int] = None,
    visible_clusters: Optional[SelectOfScalar[int]] = None,
    replacement_model_id: Optional[int] = None,
    *,
    include_placement: bool = False,
    worker_conditions: Optional[List[Any]] = None,
    worker_visible: Optional[Callable[[Worker], bool]] = None,
) -> List[ModelEvaluationResult]:
    """
    Evaluate the compatibility of a list of model specs with the available workers.
    """
    fields = {
        "deleted_at": None,
    }
    if cluster_id is not None:
        fields["cluster_id"] = cluster_id
    extra_conditions = [
        ~(
            Worker.state.in_(
                [
                    WorkerStateEnum.PROVISIONING,
                    WorkerStateEnum.DELETING,
                    WorkerStateEnum.ERROR,
                ]
            )
        )
    ]
    extra_conditions.extend(worker_conditions or [])
    instance_conditions = []
    if visible_clusters is not None:
        extra_conditions.append(Worker.cluster_id.in_(visible_clusters))
        # A shared cluster's other reservations still consume capacity.
        instance_conditions.append(ModelInstance.cluster_id.in_(visible_clusters))
    workers = await _load_evaluation_workers(
        session,
        fields,
        extra_conditions,
        worker_conditions,
        visible_clusters,
    )
    private_worker_ids = (
        frozenset(worker.id for worker in workers if not worker_visible(worker))
        if worker_visible is not None
        else frozenset()
    )

    model_instances = await ModelInstance.all_by_fields(
        session,
        fields=fields,
        extra_conditions=instance_conditions,
        options=[selectinload(ModelInstance.model)],
    )
    families_by_owner = await scheduler.resolve_scheduling_backend_families(
        session, model_instances, targets=model_specs
    )
    retiring_by_worker: Dict[int, Set[int]] = defaultdict(set)
    if replacement_model_id is not None:
        for instance in model_instances:
            if instance.model_id == replacement_model_id:
                for worker_id in member_worker_ids(instance):
                    retiring_by_worker[worker_id].add(instance.id)
        model_instances = [
            instance
            for instance in model_instances
            if instance.model_id != replacement_model_id
        ]

    if len(model_specs) == 1:
        # Sort worker for single-model evaluation only. No need for batch evaluation.
        workers = await scheduler.prioritize_workers_with_model_files(
            session, model_specs[0], workers
        )

    async def evaluate(model: ModelSpec):
        return await evaluate_model_with_cache(
            config,
            session,
            model,
            workers,
            model_instances,
            cluster_id=cluster_id,
            families_by_owner=families_by_owner,
            include_placement=include_placement,
            private_worker_ids=private_worker_ids,
            retiring_by_worker=retiring_by_worker,
        )

    if len(model_specs) <= 1:
        await end_read_transaction(session)
        tasks = [evaluate(model) for model in model_specs]
        return await asyncio.gather(*tasks)
    with hold_read_transaction():
        tasks = [evaluate(model) for model in model_specs]
        return await asyncio.gather(*tasks)


def _has_router(model: ModelSpec) -> bool:
    return any(role_takes_no_accelerator(model, r.name) for r in (model.roles or []))


def _has_uncacheable_external_failure(
    result: ModelEvaluationResult,
    path_checks: Mapping[Any, Optional[bool]],
    external_metadata_failed: bool,
) -> bool:
    """Return True when an evaluation failed due to external state outside the
    cache key (missing/unreadable LOCAL_PATH or Hugging Face auth denial)."""
    if result.compatible:
        return False
    if external_metadata_failed:
        return True
    return any(exists is not True for exists in path_checks.values())


def _has_user_supplied_backend_parameters(model: ModelSpecBase) -> bool:
    if model.backend_parameters is not None:
        return True
    return any(
        role.backend_parameters is not None
        for role in (model.roles or [])
        if not role_takes_no_accelerator(model, role.name)
    )


_WORKER_EVAL_KEY_EXCLUDE_WITH_ROUTER = {
    "status": {
        "cpu": {"utilization_rate"},
        "swap": True,
        "filesystem": True,
        "os": True,
        # Name and architecture decide which image platforms a Worker can run.
        "kernel": {"release", "version"},
        "uptime": True,
        "memory": {"utilization_rate", "used"},
        "gpu_devices": {
            "__all__": {
                "temperature": True,
                "power_used": True,
                "core": {"utilization_rate"},
                "memory": {"utilization_rate", "used"},
            },
        },
    },
    "heartbeat_time": True,
    "created_at": True,
    "updated_at": True,
}
_WORKER_EVAL_KEY_EXCLUDE_NO_ROUTER = {
    **_WORKER_EVAL_KEY_EXCLUDE_WITH_ROUTER,
    "status": {
        **_WORKER_EVAL_KEY_EXCLUDE_WITH_ROUTER["status"],
        "cpu": True,
    },
}


def _worker_eval_digest(worker: Worker, has_router: bool) -> str:
    """Hash the non-volatile evaluation-relevant fields of a Worker.

    Detached immutable cache copies (tagged by ``_detach_worker_for_cache``)
    memoize their digest on ``__dict__`` so repeated evaluations across large
    fleets avoid re-dumping thousands of Worker Pydantic models.
    """
    is_immutable = bool(worker.__dict__.get("_eval_cache_immutable", False))
    cache_attr = "_eval_key_digest_router" if has_router else "_eval_key_digest"
    if is_immutable:
        cached = worker.__dict__.get(cache_attr)
        if cached is not None:
            return cached

    exclude = (
        _WORKER_EVAL_KEY_EXCLUDE_WITH_ROUTER
        if has_router
        else _WORKER_EVAL_KEY_EXCLUDE_NO_ROUTER
    )
    dumped_json = json.dumps(
        worker.model_dump(mode="json", exclude=exclude), sort_keys=True
    )
    digest = hashlib.md5(dumped_json.encode()).hexdigest()
    if is_immutable:
        worker.__dict__[cache_attr] = digest
    return digest


def make_hashable_key(
    model: ModelSpec,
    workers: List[Worker],
    extra: Optional[Dict[str, Any]] = None,
    *,
    backend_families: Optional[Mapping[str, str]] = None,
) -> str:
    has_router = _has_router(model)
    key_data = json.dumps(
        {
            "model": model.model_dump(mode="json"),
            "scheduler_validation": server_validation(),
            # State outside the spec and the workers that a verdict depends
            # on, rendered by the caller.
            "extra": extra,
            # Excluded from model_dump (response-hidden field), but it
            # changes which Org-scoped backend versions the evaluation
            # sees — without it cached results would leak across Orgs.
            "owner_principal_id": getattr(model, "owner_principal_id", None),
            "backend_family": get_backend_family(model, backend_families),
            "role_backend_families": {
                role.name: get_backend_family(model, backend_families, role)
                for role in model.roles or []
                if not role_takes_no_accelerator(model, role.name)
            },
            "workers": [_worker_eval_digest(w, has_router) for w in workers],
        },
        sort_keys=True,
    )
    return hashlib.md5(key_data.encode()).hexdigest()


async def visible_cache_service(
    session: AsyncSession, model: ModelSpec, *, cache_service_id: Optional[int] = None
) -> Optional[CacheService]:
    """The cache service a spec attaches to, as the spec's Org may see it.

    The Org is a condition on the query rather than a test on the row, so
    another Org's service is never loaded at all: evaluation runs no
    shared-cache validation of its own, and what is built from this row
    carries the service's name back to the caller. A spec with no owner
    resolved is the platform admin's, and matches by id alone.

    Returns:
        The service, or None when the spec attaches to none, when it is
        deleted, or when it belongs to another Org.
    """
    if cache_service_id is None:
        ext = model.extended_kv_cache
        if not (ext and ext.is_shared() and ext.cache_service_id):
            return None
        cache_service_id = ext.cache_service_id

    fields: Dict[str, Any] = {"id": cache_service_id, "deleted_at": None}
    owner_principal_id = getattr(model, "owner_principal_id", None)
    if owner_principal_id is not None:
        fields["owner_principal_id"] = owner_principal_id
    return await CacheService.one_by_fields(session, fields)


def _cache_evaluation_models(model: ModelSpec) -> Iterator[ModelSpecBase]:
    """Project the cache settings of each engine that can use them."""
    if not model.roles:
        yield model
        return
    # A draft can omit the fields required by the runtime projection.
    projection_input = model.model_copy(
        update={
            "name": model.name or "model-evaluation",
            "owner_principal_id": model.owner_principal_id or _platform_principal_id(),
        }
    )
    for role in model.roles:
        if role_takes_no_accelerator(model, role.name):
            continue
        ext = (
            role.extended_kv_cache
            if role.extended_kv_cache is not None
            else model.extended_kv_cache
        )
        if ext and ext.enabled:
            yield role_effective_model(projection_input, role.name)


async def _visible_cache_services(
    session: AsyncSession, model: ModelSpec
) -> Dict[int, Optional[CacheService]]:
    services = {}
    for effective in _cache_evaluation_models(model):
        ext = effective.extended_kv_cache
        if (
            ext
            and ext.is_shared()
            and ext.cache_service_id
            and ext.cache_service_id not in services
        ):
            services[ext.cache_service_id] = await visible_cache_service(
                session, model, cache_service_id=ext.cache_service_id
            )
    return services


def cache_service_verdict_key(service: Optional[CacheService]) -> Optional[str]:
    """Everything a verdict about the attached cache service reads, for the
    evaluation cache key.

    The model spec carries none of it, so without this a user who acts on a
    verdict — configures the service, renames it, moves it to another
    provider — gets the stale one back until the entry expires. The one
    case where the cache would answer a question the user has just changed
    the answer to.
    """
    if service is None:
        return None
    return json.dumps(
        {
            # Carried in the message the verdict produces.
            "name": service.name,
            # Decides whether the service is one whose connector constrains
            # hybrid models at all.
            "provider_name": service.provider_name,
            # The settings the verdict is about.
            "config": (
                service.config.model_dump(mode="json") if service.config else None
            ),
        },
        sort_keys=True,
    )


def _active_allocation_worker_ids(
    model_instances: List[ModelInstance], workers_by_id: Mapping[int, Worker]
) -> Set[int]:
    active_ids: Set[int] = set()
    for mi in model_instances:
        if mi.worker_id in workers_by_id:
            active_ids.add(mi.worker_id)
        dist = getattr(mi, "distributed_servers", None)
        for sw in getattr(dist, "subordinate_workers", None) or []:
            if sw.worker_id in workers_by_id:
                active_ids.add(sw.worker_id)
    return active_ids


def _model_allocations_key(
    workers: List[Worker], model_instances: List[ModelInstance], *, include_cpu: bool
) -> Dict[int, Dict[str, Any]]:
    if not model_instances or not workers:
        return {}
    workers_by_id = {w.id: w for w in workers}
    active_ids = _active_allocation_worker_ids(model_instances, workers_by_id)
    if not active_ids:
        return {}

    allocated = compute_workers_allocated(model_instances, active_ids)
    vram_by_worker: Dict[int, Dict[str, int]] = {wid: {} for wid in active_ids}
    # Refusal messages name the instances that hold VRAM.
    holders_by_worker: Dict[int, Dict[str, List[Any]]] = {wid: {} for wid in active_ids}

    def _record_vram(
        mi: ModelInstance, wid: Optional[int], gpu_type: Optional[str], claim: Any
    ) -> None:
        if wid not in vram_by_worker or claim is None or not claim.vram:
            return
        bucket = vram_by_worker[wid]
        prefix = gpu_type or ""
        for idx, used in claim.vram.items():
            if used:
                slot = f"{prefix}:{idx}"
                bucket[slot] = bucket.get(slot, 0) + int(used)
                holders_by_worker[wid][f"{slot}:{getattr(mi, 'id', None)}"] = [
                    getattr(mi, "name", None),
                    getattr(mi, "owner_principal_id", None),
                    int(used),
                ]

    for mi in model_instances:
        mi_gpu_type = getattr(mi, "gpu_type", None)
        _record_vram(
            mi, mi.worker_id, mi_gpu_type, getattr(mi, "computed_resource_claim", None)
        )
        dist = getattr(mi, "distributed_servers", None)
        for sw in getattr(dist, "subordinate_workers", None) or []:
            _record_vram(
                mi,
                sw.worker_id,
                getattr(sw, "gpu_type", None) or mi_gpu_type,
                getattr(sw, "computed_resource_claim", None),
            )

    key: Dict[int, Dict[str, Any]] = {}
    for wid in active_ids:
        worker = workers_by_id[wid]
        claim = allocated[wid]
        worker_vram = vram_by_worker[wid]
        fields: Dict[str, Any] = {}
        if claim.ram:
            fields["ram"] = claim.ram
        if worker_vram:
            fields["vram"] = worker_vram
            fields["vram_holders"] = holders_by_worker[wid]
            memory = getattr(getattr(worker, "status", None), "memory", None)
            if getattr(memory, "is_unified_memory", False):
                fields["unified_vram"] = sum(claim.vram.values())
        if include_cpu and claim.cpu_millicores:
            fields["cpu_millicores"] = claim.cpu_millicores
        if fields:
            key[wid] = fields
    return key


async def evaluate_model_with_cache(
    config: Config,
    session: AsyncSession,
    model: ModelSpec,
    workers: List[Worker],
    model_instances: List[ModelInstance],
    cluster_id: Optional[int] = None,
    *,
    families_by_owner: Optional[ScopedBackendFamilies] = None,
    include_placement: bool = False,
    private_worker_ids: frozenset[int] = frozenset(),
    retiring_by_worker: Optional[Mapping[int, Set[int]]] = None,
) -> ModelEvaluationResult:
    # Everything that can fail belongs inside: specs are evaluated
    # concurrently over one session, so a query raising here would take the
    # whole request down instead of reporting the one spec it belongs to.
    prepared = model
    try:
        if families_by_owner is None:
            families_by_owner = await scheduler.resolve_scheduling_backend_families(
                session, model_instances, target=model
            )
        families_by_owner, families = await scheduler.scheduling_backend_context(
            session, model, model_instances, families_by_owner
        )
        backend_families = dict(families)
        # Share the role-effective service lookups between the key and verdict.
        cache_services = await _visible_cache_services(session, model)
        cache_instances = await cache_instances_in(
            session, cluster_id, worker_ids=[worker.id for worker in workers]
        )
        resource_view = ResourceView(
            model_instances, cache_resource_reservations(cache_instances)
        )
        # Live Worker port probes and retiring reservations are outside the cache key.
        cacheable = not include_placement and not retiring_by_worker
        cache_key: Optional[str] = None
        if cacheable:
            key_extra = {
                "cache_services": {
                    service_id: cache_service_verdict_key(service)
                    for service_id, service in cache_services.items()
                },
                "cache_provider_revision": (
                    await cache_provider_catalog_revision()
                    if any(cache_services.values())
                    else None
                ),
                "reservations": resource_view.reservation_key(),
                "private_worker_ids": sorted(private_worker_ids),
                "defaults_revision": await evaluation_defaults_revision(),
                "distributed_inference_defaulted": (
                    "distributed_inference_across_workers" not in model.model_fields_set
                ),
                "distributed_engines": {
                    instance.id: get_backend_family(
                        instance.model,
                        families_by_owner.get(
                            getattr(instance.model, "owner_principal_id", None)
                        ),
                        find_role(instance.model, instance.role),
                    )
                    for instance in model_instances
                    if instance.distributed_servers
                    and instance.distributed_servers.subordinate_workers
                    and instance.model is not None
                },
                "ray_workers": sorted(
                    ray_occupied_worker_ids(workers, model_instances, families_by_owner)
                ),
                "model_allocations": _model_allocations_key(
                    workers, model_instances, include_cpu=_has_router(model)
                ),
            }
            if len(workers) > 100:
                cache_key = await asyncio.to_thread(
                    make_hashable_key,
                    model,
                    workers,
                    key_extra,
                    backend_families=backend_families,
                )
            else:
                cache_key = make_hashable_key(
                    model,
                    workers,
                    key_extra,
                    backend_families=backend_families,
                )
            if cache_key in evaluate_cache:
                logger.trace(
                    f"Evaluation cache hit for model: {model.name or model.readable_source}"
                )
                return evaluate_cache[cache_key]

        async with evaluate_model_limiter:
            path_checks: Dict[Any, Optional[bool]] = {}
            external_metadata_failed = [False]
            with reuse_path_checks(path_checks):
                user_supplied = _has_user_supplied_backend_parameters(model)
                prepared = model.model_copy(deep=True)
                try:
                    defaults_applied = await set_default_spec(
                        session, prepared, workers, backend_families=backend_families
                    )
                except EngineCompatibilityError as exc:
                    # Manual GPU sizing can reject engine arguments before selection.
                    secrets = _evaluation_secrets(config, model, prepared)
                    return ModelEvaluationResult(
                        compatible=False,
                        error=False,
                        compatibility_messages=[redact_text(str(exc), secrets)],
                    )
                token = _EVAL_USER_SUPPLIED_BACKEND_PARAMS.set(user_supplied)
                external_failure_token = _EVAL_EXTERNAL_METADATA_FAILED.set(
                    external_metadata_failed
                )
                try:
                    result = await evaluate_model(
                        config,
                        session,
                        prepared,
                        workers,
                        model_instances,
                        cluster_id=cluster_id,
                        cache_services=cache_services,
                        resource_view=resource_view,
                        cache_instances=cache_instances,
                        defaults_applied=defaults_applied,
                        include_placement=include_placement,
                        backend_families=backend_families,
                        families_by_owner=families_by_owner,
                        **(
                            {"private_worker_ids": private_worker_ids}
                            if private_worker_ids
                            else {}
                        ),
                        retiring_by_worker=retiring_by_worker,
                    )
                finally:
                    _EVAL_EXTERNAL_METADATA_FAILED.reset(external_failure_token)
                    _EVAL_USER_SUPPLIED_BACKEND_PARAMS.reset(token)
            secrets = _evaluation_secrets(config, model, prepared)
            for messages in (
                result.compatibility_messages,
                result.scheduling_messages,
                result.validation_warnings,
            ):
                if messages:
                    messages[:] = [
                        redact_text(message, secrets) for message in messages
                    ]
            if result.error_message:
                result.error_message = redact_text(result.error_message, secrets)
            if cacheable and not _has_uncacheable_external_failure(
                result, path_checks, external_metadata_failed[0]
            ):
                evaluate_cache[cache_key] = result
    except Exception as e:
        secrets = _evaluation_secrets(config, model, prepared)
        error_message = redact_text(str(e), secrets)
        logger.error(
            "Model evaluation failed for %s (%s): %s",
            redact_text(model.name or model.readable_source, secrets),
            type(e).__name__,
            error_message,
        )
        result = ModelEvaluationResult(
            compatible=False,
            error=True,
            error_message=(
                "Failed to evaluate model compatibility."
                if private_worker_ids or not error_message
                else error_message
            ),
        )

    return result


def _evaluation_secrets(config: Config, *specs: ModelSpec) -> Tuple[str, ...]:
    return collect_secrets(
        [spec.model_dump() for spec in specs],
        credentials=(getattr(config, "huggingface_token", None) or "",),
    )


@time_decorator
async def evaluate_model(
    config: Config,
    session: AsyncSession,
    model: ModelSpec,
    workers: List[Worker],
    model_instances: List[ModelInstance],
    cluster_id: Optional[int] = None,
    cache_services: Optional[Dict[int, Optional[CacheService]]] = None,
    resource_view: Optional[ResourceView] = None,
    cache_instances: Optional[List[CacheServiceInstance]] = None,
    defaults_applied: Optional[bool] = None,
    *,
    backend_families: Optional[Dict[str, str]] = None,
    families_by_owner: Optional[ScopedBackendFamilies] = None,
    include_placement: bool = False,
    private_worker_ids: frozenset[int] = frozenset(),
    retiring_by_worker: Optional[Mapping[int, Set[int]]] = None,
) -> ModelEvaluationResult:
    result = ModelEvaluationResult()

    user_supplied_backend_parameters = _EVAL_USER_SUPPLIED_BACKEND_PARAMS.get()
    if user_supplied_backend_parameters is None:
        user_supplied_backend_parameters = _has_user_supplied_backend_parameters(model)

    families_by_owner, families = await scheduler.scheduling_backend_context(
        session, model, model_instances, families_by_owner, backend_families
    )
    backend_families = dict(families)
    if defaults_applied is None:
        defaults_applied = await set_default_spec(
            session, model, workers, backend_families=backend_families
        )
    if defaults_applied:
        result.default_spec = model.model_copy()

    await set_gguf_model_file_path(config, model)

    runner_overrides = await _load_vllm_local_cache_runner_overrides(
        session, model, backend_families=backend_families
    )

    if not await _run_pre_placement_evaluations(
        config=config,
        session=session,
        model=model,
        workers=workers,
        cluster_id=cluster_id,
        cache_services=cache_services,
        backend_families=backend_families,
        runner_overrides=runner_overrides,
        private_worker_ids=private_worker_ids,
        result=result,
    ):
        return result

    workers_by_cluster: Dict[int, List[Worker]] = defaultdict(list)
    for worker in workers:
        workers_by_cluster[worker.cluster_id].append(worker)

    (
        role_claims_by_cluster_id,
        role_demands_by_cluster_id,
        candidate_by_cluster_id,
        group_candidates_by_cluster_id,
    ) = await _evaluate_cluster_placements(
        config=config,
        session=session,
        model=model,
        result=result,
        workers_by_cluster=workers_by_cluster,
        include_placement=include_placement,
        model_instances=model_instances,
        resource_view=resource_view,
        cache_instances=cache_instances,
        backend_families=backend_families,
        families_by_owner=families_by_owner,
        private_worker_ids=private_worker_ids,
        retiring_by_worker=retiring_by_worker,
    )

    placed_incompatibility = await _filter_placed_vllm_local_kv_cache_clusters(
        session=session,
        model=model,
        result=result,
        workers_by_cluster=workers_by_cluster,
        role_claims_by_cluster_id=role_claims_by_cluster_id,
        candidate_by_cluster_id=candidate_by_cluster_id,
        group_candidates_by_cluster_id=group_candidates_by_cluster_id,
        backend_families=backend_families,
        runner_overrides=runner_overrides,
    )
    if placed_incompatibility:
        result.resource_claim = None
        result.compatible = False
        result.compatibility_messages.append(placed_incompatibility)
        return result

    if result.resource_claim_by_cluster_id:
        first_cluster_id = next(iter(result.resource_claim_by_cluster_id))
        result.resource_claim = result.resource_claim_by_cluster_id[first_cluster_id]
        if role_claims_by_cluster_id:
            # Kept in step with `resource_claim` above rather than derived
            # separately: the two describe the same cluster's placement, and a
            # reader that took the total from one cluster and the breakdown
            # from another would show a breakdown that does not add up.
            result.role_resource_claims_by_cluster_id = role_claims_by_cluster_id
            result.role_resource_claims = role_claims_by_cluster_id.get(
                first_cluster_id
            )
        first_candidate = candidate_by_cluster_id.get(first_cluster_id)
        grouped = group_candidates_by_cluster_id.get(first_cluster_id)
        simulate_replicas = None
        simulated = None
        if first_candidate and model.replicas > 1:
            simulate_replicas = partial(
                _simulate_replica_candidates,
                config=config,
                session=session,
                model=model,
                first_candidate=first_candidate,
                cluster_workers=workers_by_cluster[first_cluster_id],
                cluster_model_instances=[
                    inst
                    for inst in model_instances
                    if inst.cluster_id == first_cluster_id
                ],
                resource_view=resource_view,
                backend_families=backend_families,
                families_by_owner=families_by_owner,
                retiring_by_worker=retiring_by_worker,
            )
        if include_placement and model.replicas:
            if first_candidate and first_candidate.gpu_indexes:
                simulated = (
                    await simulate_replicas(require_all=True)
                    if simulate_replicas
                    else [first_candidate]
                )
                if simulated[-1] is None:
                    result.error = True
                    result.compatible = False
                    result.error_message = (
                        f"Placement simulation limit reached after {len(simulated) - 1} "
                        f"of {model.replicas} replicas. Remaining capacity is unknown."
                    )
                    return result
                simulate_replicas = None
            _record_placement(
                result, model, grouped, simulated, workers_by_cluster[first_cluster_id]
            )
            if not result.compatible:
                return result
        placements = simulated or ([first_candidate] if first_candidate else [])
        await _record_cache_version_warnings(
            session,
            model,
            grouped or {None: placements},
            cache_services,
            backend_families,
        )
        _record_validation_warnings(result, grouped, placements)
        await _apply_context_length_evaluation(
            model=model,
            candidates=simulated,
            result=result,
            candidate=first_candidate,
            candidates_by_role=grouped,
            user_supplied_backend_parameters=user_supplied_backend_parameters,
            backend_families=backend_families,
            workers=workers_by_cluster.get(first_cluster_id),
            session=session,
            simulate_replicas=simulate_replicas,
        )
    else:
        result.resource_claim = None
        result.compatible = False
        result.compatibility_messages.append(
            "Unable to find a schedulable worker for the model."
        )
        if role_demands_by_cluster_id:
            # Only when nothing fit anywhere. A cluster that refused the group
            # while another accepted it is not the deployment's problem, and a
            # breakdown of the refusing one beside a claim for the accepting
            # one would be two answers to one question.
            result.role_resource_demands_by_cluster_id = role_demands_by_cluster_id
    return result


async def _run_pre_placement_evaluations(
    *,
    config: Config,
    session: AsyncSession,
    model: ModelSpec,
    workers: List[Worker],
    cluster_id: Optional[int],
    cache_services: Optional[Dict[int, Optional[CacheService]]],
    backend_families: Mapping[str, str],
    runner_overrides: Optional[List],
    private_worker_ids: frozenset[int],
    result: ModelEvaluationResult,
) -> bool:
    """Run input, metadata, environment, and hybrid KV checks before placement."""
    initial_width = gpu_pool_width(model)
    evaluations = [
        (evaluate_model_input, (session, model, cluster_id), {}),
        (evaluate_model_metadata, (config, model, workers), {"session": session}),
        (
            evaluate_environment,
            (model, workers),
            {"runner_overrides": runner_overrides},
        ),
        # Last: the metadata step has proven the pretrained config readable.
        (
            evaluate_hybrid_model_kv_cache,
            (session, model, workers, None, cache_services),
            {"runner_overrides": runner_overrides},
        ),
    ]
    for evaluation, args, kwargs in evaluations:
        if evaluation is evaluate_model_metadata:
            await end_read_transaction(session)
        compatible, messages = await evaluation(
            *args, backend_families=backend_families, **kwargs
        )
        if compatible and messages:
            result.validation_warnings = list(
                dict.fromkeys([*result.validation_warnings, *messages])
            )
        if not compatible:
            result.compatible = False
            result.compatibility_messages = (
                ["Unable to verify model compatibility on the available workers."]
                if private_worker_ids and evaluation is evaluate_model_metadata
                else messages
            )
            return False
    if initial_width is None and gpu_pool_width(model) is not None:
        result.default_spec = model.model_copy()
    return True


async def _record_cache_version_warnings(
    session, model, by_role, services, families
) -> None:
    # PD engine ranges are advisory. Only use services visible to the owner.
    if model.disaggregation or not services:
        return
    providers = {}
    for name, service_id in shared_cache_service_ids_by_role(model).items():
        candidates = by_role.get(name)
        service = services.get(service_id)
        role = find_role(model, name)
        version = get_engine_version(model, role)
        if (
            not candidates
            or not service
            or not version
            or validation_mode(model, role) != "warn"
        ):
            continue
        if service_id not in providers:
            providers[service_id] = await get_cache_provider(
                session, service.provider_name
            )
        provider = providers[service_id]
        if not provider:
            continue
        backend = get_backend_family(model, families, role)
        for candidate in candidates:
            integration = provider.integration_for(backend, candidate.gpu_type)
            if issue := cache_engine_version_issue(backend, version, integration):
                candidate.validation_warnings.append(issue)


def _record_validation_warnings(result, grouped, candidates) -> None:
    """Only report the selected cluster and admitted placements, never search probes."""
    for role, members in (grouped or {None: candidates}).items():
        for candidate in members:
            for message in getattr(candidate, "validation_warnings", []):
                result.validation_warnings.append(
                    f"{role}: {message}" if role else message
                )
    result.validation_warnings = list(dict.fromkeys(result.validation_warnings))


def _record_placement(result, model, grouped, simulated, workers):
    if not grouped and not simulated:
        return
    names = {w.id: w.name for w in workers}
    by_role = grouped or {None: simulated}
    instances = []
    for role, candidates in by_role.items():
        for candidate in candidates:
            members = [(candidate.worker.id, candidate)]
            members.extend(
                (sw.worker_id, sw) for sw in candidate.subordinate_workers or []
            )
            instances.append(
                InstancePlacement(
                    role=role,
                    workers=[
                        PlacementWorker(
                            worker_name=names[worker_id],
                            gpu_indexes=member.gpu_indexes or [],
                            gpu_type=member.gpu_type,
                        )
                        for worker_id, member in members
                    ],
                    parallelism=candidate.parallelism,
                    vram=summarize_candidate_resource_claim(candidate).vram,
                )
            )
    requested = len(instances) if grouped else model.replicas
    placed = len(instances)
    result.placement_preview = PlacementPreview(
        requested_replicas=requested,
        placeable_replicas=placed,
        instances=instances,
    )
    if placed < requested:
        result.compatible = False
        result.scheduling_messages.append(
            f"Placement verified for only {placed} of {requested} requested replicas."
        )
    if model.distributed_inference_across_workers is False and any(
        len(instance.workers) > 1 for instance in instances
    ):
        result.compatible = False
        result.scheduling_messages.append(
            "The selected GPUs require distributed inference across workers."
        )


def _cluster_diagnostics(
    workers: List[Worker], private_worker_ids: frozenset[int], messages: List[str]
) -> List[str]:
    visible = [worker for worker in workers if worker.id not in private_worker_ids]
    if len(visible) == len(workers):
        return messages
    # Filter, topology, selector and port messages can describe multiple
    # workers at once. Only publish diagnostics with visible provenance.
    return cached_path_diagnostics(visible)


def _narrow_worker_gpus(
    worker: Worker,
    gpu_indexes: Optional[List[int]],
    gpu_type: Optional[str] = None,
) -> Worker:
    if not worker.status or not worker.status.gpu_devices:
        return worker
    all_devices = list(worker.status.gpu_devices)
    selected = set(gpu_indexes) if gpu_indexes else None
    devices = all_devices
    if gpu_type and selected is not None:
        matched = [
            g
            for g in all_devices
            if (g.type == gpu_type or g.name == gpu_type) and g.index in selected
        ]
        if matched:
            devices = matched
        else:
            by_index = [g for g in all_devices if g.index in selected]
            if by_index:
                devices = by_index
    elif selected is not None:
        matched = [g for g in all_devices if g.index in selected]
        if matched:
            devices = matched
    elif gpu_type:
        matched = [g for g in all_devices if g.type == gpu_type or g.name == gpu_type]
        if matched:
            devices = matched
    if len(devices) == len(all_devices):
        return worker
    return worker.model_copy(
        update={"status": worker.status.model_copy(update={"gpu_devices": devices})}
    )


def _placed_workers_for_candidate(
    candidate: ModelInstanceScheduleCandidate,
    cluster_workers: List[Worker],
) -> List[Worker]:
    placed = [
        _narrow_worker_gpus(candidate.worker, candidate.gpu_indexes, candidate.gpu_type)
    ]
    if candidate.subordinate_workers:
        workers_by_id = {w.id: w for w in cluster_workers}
        for sub in candidate.subordinate_workers:
            sub_worker = workers_by_id.get(sub.worker_id)
            if sub_worker is not None:
                sub_gpu_type = sub.gpu_type or candidate.gpu_type
                placed.append(
                    _narrow_worker_gpus(sub_worker, sub.gpu_indexes, sub_gpu_type)
                )
    return placed


async def _resolve_placed_launch_extra_args(
    session: Optional[AsyncSession],
    effective: ModelSpecBase,
    role_name: Optional[str],
    candidate: ModelInstanceScheduleCandidate,
) -> Optional[List[str]]:
    """Render entrypoint and run_command args ahead of user backend_parameters."""
    template = await _load_launch_template(session, effective, role_name=role_name)
    extra_args, resolvable = _render_launch_command(template, effective, candidate)
    return extra_args if resolvable and extra_args else None


def _placed_vllm_local_cache_checks(
    model: ModelSpec,
    cluster_workers: List[Worker],
    candidate: Optional[ModelInstanceScheduleCandidate],
    candidates_by_role: Optional[Dict[str, List[ModelInstanceScheduleCandidate]]],
    backend_families: Mapping[str, str],
) -> List[
    Tuple[ModelSpecBase, Optional[str], ModelInstanceScheduleCandidate, List[Worker]]
]:
    """Pair each vLLM local-cache effective spec with its placed worker(s)."""
    checks: List[
        Tuple[
            ModelSpecBase, Optional[str], ModelInstanceScheduleCandidate, List[Worker]
        ]
    ] = []
    if not model.roles:
        ext = model.extended_kv_cache
        if (
            candidate is not None
            and ext
            and ext.is_local()
            and get_backend_family(model, backend_families) == BackendEnum.VLLM
        ):
            checks.append(
                (
                    model,
                    None,
                    candidate,
                    _placed_workers_for_candidate(candidate, cluster_workers),
                )
            )
        return checks

    if not candidates_by_role:
        return checks

    projection_input = model.model_copy(
        update={
            "name": model.name or "model-evaluation",
            "owner_principal_id": model.owner_principal_id or _platform_principal_id(),
        }
    )
    for role in model.roles:
        if role_takes_no_accelerator(model, role.name):
            continue
        effective = role_effective_model(projection_input, role.name)
        ext = effective.extended_kv_cache
        if (
            not (ext and ext.is_local())
            or get_backend_family(effective, backend_families) != BackendEnum.VLLM
        ):
            continue
        for role_candidate in candidates_by_role.get(role.name) or []:
            checks.append(
                (
                    effective,
                    role.name,
                    role_candidate,
                    _placed_workers_for_candidate(role_candidate, cluster_workers),
                )
            )
    return checks


async def _check_placed_vllm_local_kv_cache(
    *,
    model: ModelSpec,
    cluster_workers: List[Worker],
    candidate: Optional[ModelInstanceScheduleCandidate],
    candidates_by_role: Optional[Dict[str, List[ModelInstanceScheduleCandidate]]],
    backend_families: Mapping[str, str],
    runner_overrides: Optional[List] = None,
    session: Optional[AsyncSession] = None,
) -> Optional[str]:
    """Re-verify local vLLM KV cache compatibility against placed devices.

    Pre-placement checks see the unfiltered cluster so they do not duplicate
    scheduler filters (``worker_selector``, ``gpu_type_selector``, resource
    fit). Re-running the same local and hybrid checks against the scheduler's
    selected worker(s) catches mixed-cluster placements that land on an
    incompatible device or runtime.
    """
    checks = _placed_vllm_local_cache_checks(
        model, cluster_workers, candidate, candidates_by_role, backend_families
    )
    if not checks:
        return None

    hybrid_targets: List[
        Tuple[ModelSpecBase, Worker, ModelInstanceScheduleCandidate]
    ] = []
    for effective, role_name, placed_candidate, placed_workers in checks:
        extra_arguments = await _resolve_placed_launch_extra_args(
            session, effective, role_name, placed_candidate
        )
        for placed_worker in placed_workers:
            validation = EngineValidation.for_model(effective)
            message = evaluate_local_extended_kv_cache(
                effective,
                [placed_worker],
                runner_overrides=runner_overrides,
                extra_arguments=extra_arguments,
                validation=validation,
            )
            if message:
                return message
            if validation.warnings:
                placed_candidate.validation_warnings.extend(validation.warnings)
            if hybrid_verdict_possible(
                effective,
                None,
                backend_family=BackendEnum.VLLM,
                workers=[placed_worker],
                runner_overrides=runner_overrides,
            ):
                hybrid_targets.append((effective, placed_worker, placed_candidate))

    if not hybrid_targets:
        return None

    pretrained_config = next(
        (
            c.pretrained_config
            for _, _, c in hybrid_targets
            if c.pretrained_config is not None
        ),
        None,
    )
    if pretrained_config is None:
        try:
            pretrained_config = await get_pretrained_config_with_workers(
                model,
                workers=cluster_workers,
                backend_family=get_backend_family(model, backend_families),
            )
        except Exception as e:
            logger.debug(
                f"Skipping placed hybrid-model KV cache check for "
                f"{model.name or model.readable_source}: {e}"
            )
            return None

    if not is_hybrid_attention(pretrained_config):
        return None

    for effective, placed_worker, placed_candidate in hybrid_targets:
        message = evaluate_local_hybrid_kv_cache(
            effective, [placed_worker], runner_overrides=runner_overrides
        )
        if message:
            if not EngineValidation.for_model(effective).warn(message):
                return message
            placed_candidate.validation_warnings.append(message)
    return None


async def _filter_placed_vllm_local_kv_cache_clusters(
    *,
    session: Optional[AsyncSession],
    model: ModelSpec,
    result: ModelEvaluationResult,
    workers_by_cluster: Mapping[int, List[Worker]],
    role_claims_by_cluster_id: Dict[int, Dict[str, ResourceClaim]],
    candidate_by_cluster_id: Dict[int, ModelInstanceScheduleCandidate],
    group_candidates_by_cluster_id: Dict[
        int, Dict[str, List[ModelInstanceScheduleCandidate]]
    ],
    backend_families: Mapping[str, str],
    runner_overrides: Optional[List] = None,
) -> Optional[str]:
    """Drop clusters whose placed devices fail local vLLM KV cache checks.

    Returns the first incompatibility message only when every previously
    placeable cluster was eliminated.
    """
    incompatibilities: List[str] = []
    for cid in list(result.resource_claim_by_cluster_id):
        incompatibility = await _check_placed_vllm_local_kv_cache(
            session=session,
            model=model,
            cluster_workers=workers_by_cluster.get(cid, []),
            candidate=candidate_by_cluster_id.get(cid),
            candidates_by_role=group_candidates_by_cluster_id.get(cid),
            backend_families=backend_families,
            runner_overrides=runner_overrides,
        )
        if incompatibility:
            incompatibilities.append(incompatibility)
            result.resource_claim_by_cluster_id.pop(cid, None)
            role_claims_by_cluster_id.pop(cid, None)
            candidate_by_cluster_id.pop(cid, None)
            group_candidates_by_cluster_id.pop(cid, None)

    if not result.resource_claim_by_cluster_id and incompatibilities:
        return incompatibilities[0]
    return None


async def _evaluate_cluster_placements(
    *,
    config: Config,
    session: AsyncSession,
    model: ModelSpec,
    result: ModelEvaluationResult,
    workers_by_cluster: Dict[int, List[Worker]],
    include_placement: bool,
    model_instances: List[ModelInstance],
    resource_view: Optional[ResourceView],
    cache_instances: Optional[List[CacheServiceInstance]],
    backend_families: Dict[str, str],
    families_by_owner: ScopedBackendFamilies,
    private_worker_ids: frozenset[int],
    retiring_by_worker: Optional[Mapping[int, Set[int]]],
) -> Tuple[
    Dict[int, List[RoleResourceClaim]],
    Dict[int, List[RoleResourceDemand]],
    Dict[int, ModelInstanceScheduleCandidate],
    Dict[int, Dict[str, List[ModelInstanceScheduleCandidate]]],
]:
    """Run candidate/group placement across each cluster and record resource claims."""
    result.resource_claim_by_cluster_id = {}
    role_claims_by_cluster_id: Dict[int, List[RoleResourceClaim]] = {}
    role_demands_by_cluster_id: Dict[int, List[RoleResourceDemand]] = {}
    candidate_by_cluster_id: Dict[int, ModelInstanceScheduleCandidate] = {}
    group_candidates_by_cluster_id: Dict[
        int, Dict[str, List[ModelInstanceScheduleCandidate]]
    ] = {}

    for cluster_id, cluster_workers in workers_by_cluster.items():
        cluster_model_instances = [
            inst for inst in model_instances if inst.cluster_id == cluster_id
        ]

        # A role-bearing deployment is a group, and a group is placed all at
        # once. Asking `find_candidate` instead answers a question the
        # deployment never asks -- "where would ONE instance of the model-level
        # spec go" -- and its answer is wrong in three directions at the same
        # time: it ignores the role overrides (a decode's tensor parallelism is
        # not the model's), it counts one member where the group has x+y+1, and
        # it never checks that prefill and decode fit *together*.
        if model.roles:
            group = await evaluate_group(
                config,
                session,
                model,
                cluster_workers,
                cluster_model_instances,
                cluster_id,
                check_ports=include_placement and bool(model.disaggregation),
                resource_view=resource_view,
                cache_instances=(
                    [i for i in cache_instances if i.cluster_id == cluster_id]
                    if cache_instances is not None
                    else None
                ),
                backend_families=backend_families,
                families_by_owner=families_by_owner,
                retiring_by_worker=retiring_by_worker,
            )
            if group.total is None:
                result.scheduling_messages.extend(
                    _cluster_diagnostics(
                        cluster_workers, private_worker_ids, group.messages
                    )
                )
                if group.demands:
                    role_demands_by_cluster_id[cluster_id] = group.demands
                continue
            result.resource_claim_by_cluster_id[cluster_id] = group.total
            role_claims_by_cluster_id[cluster_id] = group.claims
            group_candidates_by_cluster_id[cluster_id] = group.candidates_by_role
            continue

        candidate, schedule_messages = await scheduler.find_candidate(
            session,
            config,
            model,
            cluster_workers,
            cluster_model_instances,
            resource_view=resource_view,
            backend_families=backend_families,
            families_by_owner=families_by_owner,
            retiring_by_worker=retiring_by_worker,
        )
        if not candidate or candidate.overcommit:
            result.scheduling_messages.extend(
                _cluster_diagnostics(
                    cluster_workers, private_worker_ids, schedule_messages
                )
            )
            continue
        candidate_by_cluster_id[cluster_id] = candidate
        result.resource_claim_by_cluster_id[cluster_id] = (
            summarize_candidate_resource_claim(candidate)
        )

    return (
        role_claims_by_cluster_id,
        role_demands_by_cluster_id,
        candidate_by_cluster_id,
        group_candidates_by_cluster_id,
    )


@dataclass
class GroupEvaluation:
    """What one cluster's evaluation of a role-bearing deployment found.

    ``total`` and ``claims`` are filled when the group fits, and are read off
    the placement that was proved. ``demands`` is filled when it does not: the
    same breakdown, priced by each role's own selector before anything is
    placed, so a refusal describes the group in the units an approval does
    rather than only counting the members it is short of.
    """

    total: Optional[ResourceClaim] = None
    claims: List[RoleResourceClaim] = field(default_factory=list)
    messages: List[str] = field(default_factory=list)
    demands: List[RoleResourceDemand] = field(default_factory=list)
    candidates_by_role: Dict[str, List[ModelInstanceScheduleCandidate]] = field(
        default_factory=dict
    )


async def evaluate_group(
    config: Config,
    session: AsyncSession,
    model: ModelSpec,
    workers: List[Worker],
    model_instances: List[ModelInstance],
    cluster_id: int,
    resource_view: Optional[ResourceView] = None,
    cache_instances: Optional[List[CacheServiceInstance]] = None,
    *,
    backend_families: Optional[Mapping[str, str]] = None,
    families_by_owner: Optional[ScopedBackendFamilies] = None,
    check_ports: bool = False,
    retiring_by_worker: Optional[Mapping[int, Set[int]]] = None,
) -> GroupEvaluation:
    """What the whole group would claim in this cluster, or why it cannot land.

    A ``None`` total means the group does not fit, and ``messages`` then
    carries the solver's own refusal -- which names the shortfall, the role the
    walk stopped on and the roomiest domain -- rather than a generic "no
    suitable worker", with ``demands`` carrying what each role asked for.

    **The scheduler's own solver, asked the feasibility half of its question.**
    An answer computed a different way can be right and still disagree with
    what happens at deploy time, and the one thing an evaluation must not do is
    promise a placement the scheduler then refuses. So this goes through
    `solve_group_placement` over the cluster's own topology, with the group's
    gather requirement applied, and reads the claim off the candidates
    `GroupCapacity.commit` produces -- the very objects the group scheduler
    writes onto instance rows.

    What it does not pass is the ranking the scheduler adds: no warm-worker
    preference, no locality score, no candidate limit. Those choose *among* the
    domains that fit, and this answers whether any does. So the domain proved
    here can differ from the one a deployment then lands in. Placement
    previews describe candidates in this snapshot and reserve no resources.

    **The router is priced here and checked, but still not placed.** It
    stays out of `role_demands` -- counting it among the gang would make a 4P4D
    need nine placements in one domain -- so this function adds its container
    memory to the total afterwards. What changed is that it now travels as an
    `attendant`: the solver verifies a worker can host it before calling the
    group placeable. Until then a cluster with room for the GPU members and
    none for the router evaluated as compatible, in both places for the same
    reason, and the deployment it promised then sat with a router that could
    not be scheduled -- which is a group that serves nothing, since a router
    answers every request.
    """
    # A `ModelSpec` is not quite a `Model`, and the role projection
    # revalidates it through `ModelBase` — where two of these fields are not
    # optional. Left as they arrive, `role_effective_model` raises and the
    # whole evaluation reports "invalid role specification" for a spec that is
    # perfectly valid:
    #
    # - `name` is optional on a spec, because the deployment form evaluates
    #   while it is still being filled in;
    # - `owner_principal_id` is stamped by the route from the caller's context
    #   and is legitimately None there — that is the Platform-only view (an
    #   admin in "All" mode) — while `ModelBase` declares it a plain int.
    #
    # `cluster_id` is stamped for a different reason: `ClusterFilter` reads it,
    # and this call is already scoped to the cluster whose workers we hold.
    group_model = model.model_copy(
        update={
            "cluster_id": cluster_id,
            "name": model.name or "model-evaluation",
            "owner_principal_id": (
                model.owner_principal_id or _platform_principal_id()
            ),
        }
    )

    # Ordered like the deployment declares them, so the breakdown reads
    # prefill, decode, router rather than in whatever order the solver found
    # convenient (it sorts by weight) or a dict happened to keep.
    order = {spec.name: index for index, spec in enumerate(group_model.roles or [])}

    try:
        demands = [RoleDemand(**d) for d in role_demands(group_model)]
    except Exception as e:
        return GroupEvaluation(messages=[f"Invalid role specification: {e}"])

    free_claims = _accelerator_free_claims(group_model)
    attendants = [RoleDemand(**d) for d in attendant_demands(group_model)]
    if not demands and not attendants:
        if not free_claims:
            return GroupEvaluation(
                messages=["The group has no member that occupies an accelerator."]
            )
        return GroupEvaluation(total=_total_claim(free_claims), claims=free_claims)

    cluster = await Cluster.one_by_id(session, cluster_id) if cluster_id else None
    try:
        view = build_view(cluster.topology if cluster else None, workers)
    except TopologyError as e:
        return GroupEvaluation(messages=[f"Cluster topology is invalid: {e}"])

    if cache_instances is None:
        cache_instances = await cache_instances_in(
            session, cluster_id, worker_ids=[worker.id for worker in workers]
        )
    if resource_view is None:
        resource_view = ResourceView(
            model_instances, cache_resource_reservations(cache_instances)
        )
    else:
        resource_view = resource_view.with_model_instances(model_instances)
    await end_read_transaction(session)
    capacity = GroupCapacity(
        config,
        group_model,
        workers,
        model_instances,
        cache_instances,
        session=session,
        port_snapshots=(
            await port_budget.worker_port_snapshots(
                workers, retiring_by_worker=retiring_by_worker
            )
            if check_ports
            else None
        ),
        resource_view=resource_view,
        backend_families=backend_families,
        families_by_owner=families_by_owner,
    )
    placement = await solve_group_placement(
        view.root,
        demands,
        capacity,
        view.scopes() if demands else view.layers,
        gather_request(group_model),
        attendants=attendants,
    )
    if not isinstance(placement, GroupPlacement):
        reason = getattr(placement, "reason", "The group does not fit.")
        blocked = getattr(placement, "role", None)
        notes = capacity.notes_for(blocked)
        demands = await _role_asks(group_model, capacity, view, order)
        # Two answers to one question, and they do not agree. `reason` counts
        # the whole group -- "needs 2 placements and the cluster has room for
        # 0" -- while `demands` breaks the same refusal down role by role, and
        # the two are not measured the same way: `needed` leaves out the roles
        # that take no accelerator, `available` is the running total at the
        # point the solve gave up rather than the cluster's free room, and each
        # role's own figure is that role measured alone against everything
        # free. Put side by side they read as arithmetic that does not add up.
        # The breakdown is the better answer and says more, so it is the one
        # sent -- but only when there is something left to say afterwards.
        # `reason` stays whenever nothing else would name what went wrong,
        # because an empty message list is read downstream as "no explanation"
        # and takes the breakdown down with it.
        messages = [] if (demands and blocked) else [reason]
        if blocked:
            # The notes below are one role's and they name no role themselves:
            # they come from the selectors, which are shared with the
            # single-instance path and speak of "the model". In a group of
            # three roles that reads as the whole deployment's footprint --
            # the one number it is not -- and the figure they quote is what
            # the model's *weights* want, not what a member reserves. So this
            # line has to scope them on both counts.
            messages.append(
                f"Blocked on the '{blocked}' role; the lines below describe "
                f"one of its members, and the VRAM they quote is what the "
                f"model's weights need rather than what the member reserves."
            )
        return GroupEvaluation(
            messages=messages + notes,
            demands=demands,
        )

    # `already` accumulates across roles for the same reason the capacity count
    # does: the second role has to see what the first one took, or both are
    # priced against the same free cards.
    already: List[object] = []
    claims: List[RoleResourceClaim] = []
    candidates_by_role: Dict[str, List[ModelInstanceScheduleCandidate]] = {}
    for role, worker_ids in placement.assignments.items():
        candidates = await capacity.commit(role, worker_ids, already)
        if len(candidates) != len(worker_ids):
            return GroupEvaluation(
                messages=[
                    "The group's placement could not be turned into GPU "
                    f"assignments for role '{role}'."
                ]
            )
        candidates_by_role[role] = candidates
        claims.append(
            _role_claim(
                role, [summarize_candidate_resource_claim(c) for c in candidates]
            )
        )
        already.extend(
            stand_in(
                c,
                role_effective_model(group_model, role),
                backend_family=get_backend_family(
                    group_model, backend_families, find_role(group_model, role)
                ),
            )
            for c in candidates
        )

    if check_ports:
        error = capacity.check_port_layout(
            [
                (name, c)
                for name, candidates in candidates_by_role.items()
                for c in candidates
            ]
        )
        if error:
            return GroupEvaluation(messages=[error])
    claims.extend(free_claims)
    claims.sort(key=lambda claim: order.get(claim.role, len(order)))
    return GroupEvaluation(
        total=_total_claim(claims),
        claims=claims,
        candidates_by_role=candidates_by_role,
    )


async def _role_asks(
    model,
    capacity: GroupCapacity,
    view,
    order: Dict[str, int],
) -> List[RoleResourceDemand]:
    """What every role of a refused group asked for, and how much of it fits.

    The refusal's counterpart to the breakdown an approval shows. Each role is
    priced by its own selector and measured on its own in this cluster, which
    is the one question still answerable once the solve has failed -- the
    placement that would have carried the real claims is precisely what does
    not exist.

    Best-effort by design: a breakdown is an explanation, and losing it must
    never cost the refusal itself, which is what the deployment form acts on.

    Runs only after the solve has been abandoned. `demand_for` re-measures
    against an empty placement set, so a `commit` afterwards would be handing
    out cards priced for a different solve.
    """
    worker_ids = view.root.descendant_worker_ids()
    asks: List[RoleResourceDemand] = []
    try:
        for spec in model.roles or []:
            replicas = max(int(spec.replicas or 0), 0)
            claim, placeable = await capacity.demand_for(spec.name, worker_ids)
            if claim is None and role_takes_no_accelerator(model, spec.name):
                # No worker was eligible, so no selector ever ran and priced it
                # -- but an accelerator-free role is a declared floor rather
                # than a computed size, so the declaration still answers. Same
                # source the selector would have read.
                memory = role_container_resources(model, spec.name).memory or 0
                claim = MemberResourceClaim(vram=0, ram=memory)
            asks.append(
                RoleResourceDemand(
                    role=spec.name,
                    replicas=replicas,
                    placeable=placeable,
                    ram=(claim.ram if claim else 0) * replicas,
                    vram=(claim.vram if claim else 0) * replicas,
                    per_replica=(
                        ResourceClaim(ram=claim.ram, vram=claim.vram) if claim else None
                    ),
                )
            )
    except Exception as e:
        logger.warning(
            "Could not break down what the group's roles asked for; the "
            "refusal stands without it: %s",
            e,
        )
        return []
    asks.sort(key=lambda ask: order.get(ask.role, len(order)))
    return asks


def _accelerator_free_claims(model) -> List[RoleResourceClaim]:
    """The roles the solver does not place, priced from what they declare.

    Today that is the router alone, and its claim is a declared floor rather
    than an estimate -- it holds no weights, so there is nothing to size.
    """
    claims: List[RoleResourceClaim] = []
    for spec in model.roles or []:
        if not role_takes_no_accelerator(model, spec.name):
            continue
        replicas = max(int(spec.replicas or 0), 0)
        ram = role_container_resources(model, spec.name).memory or 0
        claims.append(
            RoleResourceClaim(
                role=spec.name,
                replicas=replicas,
                ram=ram * replicas,
                vram=0,
                per_replica=ResourceClaim(ram=ram, vram=0),
            )
        )
    return claims


def _role_claim(role: str, per_member: List[ResourceClaim]) -> RoleResourceClaim:
    first = per_member[0] if per_member else None
    uniform = first is not None and all(
        claim.ram == first.ram and claim.vram == first.vram for claim in per_member
    )
    return RoleResourceClaim(
        role=role,
        replicas=len(per_member),
        ram=sum(claim.ram for claim in per_member),
        vram=sum(claim.vram for claim in per_member),
        # None rather than the first member's numbers when the members
        # disagree: a heterogeneous role has no "per replica" figure, and
        # showing one member's as if it were every member's is how a 2P4D on
        # mixed cards would read as half its real size.
        per_replica=first if uniform else None,
    )


def _total_claim(claims: List[RoleResourceClaim]) -> ResourceClaim:
    return ResourceClaim(
        ram=sum(claim.ram for claim in claims),
        vram=sum(claim.vram for claim in claims),
    )


def summarize_candidate_resource_claim(
    candidate: ModelInstanceScheduleCandidate,
) -> ResourceClaim:
    """
    Summarize the computed resource claim for a schedule candidate.
    """
    computed_resource_claims = [candidate.computed_resource_claim]

    if candidate.subordinate_workers:
        computed_resource_claims.extend(
            sw.computed_resource_claim
            for sw in candidate.subordinate_workers
            if sw.computed_resource_claim is not None
        )

    ram, vram = 0, 0
    for computed_resource_claim in computed_resource_claims:
        ram += computed_resource_claim.ram or 0
        if computed_resource_claim.vram:
            vram += sum(
                v for v in computed_resource_claim.vram.values() if v is not None
            )

    return ResourceClaim(ram=ram, vram=vram)


def _needs_gguf_file_path(model: ModelSpec) -> bool:
    if model.source == SourceEnum.HUGGING_FACE:
        return (
            not model.huggingface_filename
            and "gguf" in (model.huggingface_repo_id or "").lower()
        )
    if model.source == SourceEnum.MODEL_SCOPE:
        return (
            not model.model_scope_file_path
            and "gguf" in (model.model_scope_model_id or "").lower()
        )
    return False


async def _set_default_pool_width(model: ModelSpec, family: str) -> bool:
    # File discovery can select GGUF and its metadata can still select Omni.
    # A width inferred before then would look like an explicit pin.
    if family == BackendEnum.VLLM and model.gpu_selector:
        if _needs_gguf_file_path(model):
            return False
        if is_gguf_model(model) and not is_omni_model(model, backend_family=family):
            if not model.categories:
                return False
            return await scheduler.set_gguf_pool_width(model, family)
    return await scheduler.set_placement_gpus_per_replica(model, backend_family=family)


async def set_gguf_model_file_path(config: Config, model: ModelSpec):
    if not _needs_gguf_file_path(model):
        return
    if model.source == SourceEnum.HUGGING_FACE:
        model.huggingface_filename = await run_in_thread(
            get_hugging_face_model_min_gguf_path,
            timeout=15,
            model_id=model.huggingface_repo_id,
            token=config.huggingface_token,
        )
    else:
        model.model_scope_file_path = await run_in_thread(
            get_model_scope_model_min_gguf_path,
            timeout=15,
            model_id=model.model_scope_model_id,
        )


async def _schedulable_environment_workers(
    model: ModelSpec, workers: List[Worker]
) -> List[Worker]:
    """Project workers to the schedulable GPU subset considered by environment checks."""
    gpu_roles = [
        role
        for role in (model.roles or [])
        if not role_takes_no_accelerator(model, role.name)
    ]
    if not gpu_roles:
        filtered, _ = await GPUSchedulabilityFilter(model).filter(workers)
        return filtered

    allowed_by_worker: Dict[int, Dict[tuple, GPUDeviceStatus]] = {}
    id_to_idx: Dict[int, int] = {}
    can_batch = True
    for idx, worker in enumerate(workers):
        wid = getattr(worker, "id", None)
        if wid is None or wid in id_to_idx:
            can_batch = False
            break
        id_to_idx[wid] = idx

    for role in gpu_roles:
        role_selector = (
            role.gpu_selector if role.gpu_selector is not None else model.gpu_selector
        )
        effective = model.model_copy(update={"gpu_selector": role_selector})
        role_filter = GPUSchedulabilityFilter(effective)
        if can_batch:
            role_workers, _ = await role_filter.filter(workers)
            role_pairs = [
                (id_to_idx[role_worker.id], role_worker) for role_worker in role_workers
            ]
        else:
            role_pairs = []
            for idx, worker in enumerate(workers):
                role_workers, _ = await role_filter.filter([worker])
                if role_workers:
                    role_pairs.append((idx, role_workers[0]))
        for idx, role_worker in role_pairs:
            devices = (role_worker.status and role_worker.status.gpu_devices) or []
            slot_map = allowed_by_worker.setdefault(idx, {})
            for gpu in devices:
                gpu_type = getattr(gpu, "type", None)
                gpu_index = getattr(gpu, "index", None)
                slot_key = (
                    (gpu_type, gpu_index)
                    if gpu_type is not None or gpu_index is not None
                    else (id(gpu),)
                )
                slot_map[slot_key] = gpu

    result: List[Worker] = []
    for idx, worker in enumerate(workers):
        if idx not in allowed_by_worker:
            continue
        original_devices = (worker.status and worker.status.gpu_devices) or []
        merged_devices = list(allowed_by_worker[idx].values())
        if (
            worker.status is None
            or not merged_devices
            or len(merged_devices) == len(original_devices)
        ):
            result.append(worker)
        elif hasattr(worker, "model_copy") and hasattr(worker.status, "model_copy"):
            result.append(
                worker.model_copy(
                    update={
                        "status": worker.status.model_copy(
                            update={"gpu_devices": merged_devices}
                        )
                    }
                )
            )
        else:
            result.append(worker)
    return result


async def _load_vllm_local_cache_runner_overrides(
    session: Optional[AsyncSession],
    model: ModelSpec,
    *,
    backend_families: Optional[Mapping[str, str]] = None,
) -> Optional[List]:
    """Load runner overrides only when evaluating an Auto built-in vLLM local cache."""
    if session is None:
        return None
    needs_auto_lookup = any(
        effective.extended_kv_cache
        and effective.extended_kv_cache.is_local()
        and get_backend(effective) == BackendEnum.VLLM
        and get_backend_family(effective, backend_families) == BackendEnum.VLLM
        and not getattr(effective, "image_name", None)
        and not get_engine_version(effective)
        for effective in _cache_evaluation_models(model)
    )
    if not needs_auto_lookup:
        return None
    from gpustack.schemas.runner_source import RunnerOverrideEntry

    return await RunnerOverrideEntry.all(session)


async def evaluate_environment(
    model: ModelSpec,
    workers: List[Worker],
    *,
    backend_families: Optional[Mapping[str, str]] = None,
    runner_overrides: Optional[List] = None,
) -> Tuple[bool, List[str]]:
    roles = model.roles or [None]
    families = {
        get_backend_family(model, backend_families, role)
        for role in roles
        if role is None or not role_takes_no_accelerator(model, role.name)
    }
    effective_workers: Optional[List[Worker]] = None
    if BackendEnum.ASCEND_MINDIE in families or BackendEnum.SGLANG in families:
        effective_workers = await _schedulable_environment_workers(model, workers)

    if BackendEnum.ASCEND_MINDIE in families and not any_gpu_match(
        effective_workers, lambda gpu: gpu.vendor == ManufacturerEnum.ASCEND.value
    ):
        return False, [
            "The Ascend MindIE backend requires Ascend NPUs but none are available."
        ]

    if (
        BackendEnum.SGLANG in families
        and all_gpu_match(
            effective_workers, lambda gpu: gpu.vendor == ManufacturerEnum.NVIDIA.value
        )
        and not any_gpu_match(
            effective_workers,
            lambda gpu: compare_compute_capability(gpu.compute_capability, "8.0") >= 0,
        )
    ):
        # Ref: https://github.com/sgl-project/sglang/issues/6006
        gpu = find_one_gpu(effective_workers)
        return False, [
            "The SGLang backend requires NVIDIA GPUs with compute capability 8.0 or higher "
            "(e.g., A100/SM80, H100/SM90, RTX 3090/SM86). "
            + (
                f"Available GPU: {gpu.name} (compute capability: {gpu.compute_capability})"
                if gpu
                else ""
            )
        ]

    if BackendEnum.VLLM in families:
        for effective in _cache_evaluation_models(model):
            if get_backend_family(effective, backend_families) == BackendEnum.VLLM:
                message = evaluate_local_extended_kv_cache(
                    effective, workers, runner_overrides=runner_overrides
                )
                if message:
                    return False, [message]

    return True, []


def _candidate_gpu_targets(
    model: ModelSpecBase, workers: List[Worker]
) -> List[Tuple[Worker, GPUDeviceStatus]]:
    return candidate_gpu_targets(model.gpu_selector, workers)


def _resolve_target_vllm_version(
    model: ModelSpecBase,
    worker: Worker,
    gpu: GPUDeviceStatus,
    runner_overrides: Optional[List] = None,
) -> Optional[str]:
    return resolve_vllm_target_version(
        get_backend(model),
        get_engine_version(model),
        getattr(model, "image_name", None),
        worker,
        gpu,
        runner_overrides=runner_overrides,
    )


def _make_target_vllm_version_resolver(
    model: ModelSpecBase,
    runner_overrides: Optional[List] = None,
) -> Callable[[Worker, GPUDeviceStatus], Optional[str]]:
    cache: Dict[
        Tuple[Optional[str], Optional[str], Optional[str], Optional[str]],
        Optional[str],
    ] = {}

    def resolve(worker: Worker, gpu: GPUDeviceStatus) -> Optional[str]:
        key = (
            gpu.vendor,
            gpu.arch_family,
            getattr(gpu, "runtime_version", None),
            worker_platform_arch(worker),
        )
        if key not in cache:
            cache[key] = _resolve_target_vllm_version(
                model, worker, gpu, runner_overrides
            )
        return cache[key]

    return resolve


class VLLMLocalCacheFilter(WorkerFilter):
    """Remove incompatible GPUs before scoring and counting PD role capacity."""

    def __init__(self, model: ModelSpecBase, framework: BackendFrameworkFilter):
        self._model = model
        self._framework = framework

    async def filter(self, workers: List[Worker]) -> Tuple[List[Worker], List[str]]:
        model = self._model
        # Use the same catalog snapshot as the preceding framework filter.
        resolve = _make_target_vllm_version_resolver(
            model, self._framework.runner_overrides
        )
        # Dynamic commands need the final placement to render their arguments.
        command = model.run_command
        prefix_disabled = is_vllm_prefix_caching_disabled(
            model.backend_parameters,
            (
                split_command_arguments(command)
                if not template_placeholders(command)
                else None
            ),
        )
        validation = EngineValidation.for_model(model)
        eligible = defaultdict(list)
        native = defaultdict(list)
        reasons = set()
        has_legacy = False
        for worker, gpu in _candidate_gpu_targets(model, workers):
            version = resolve(worker, gpu)
            issue = vllm_local_kv_cache_unsupported_reason(
                gpu.vendor,
                gpu.arch_family,
                version,
                prefix_caching_disabled=prefix_disabled,
                advisory_version_floor=bool(model.disaggregation),
                validation=validation,
            )
            if issue:
                reasons.add(issue)
                continue
            eligible[worker.id].append(gpu)
            if uses_vllm_native_cpu_offload(gpu.vendor, version):
                native[worker.id].append(gpu)
            else:
                has_legacy = True

        # Only a mixed fleet can offer an alternative to the legacy connector.
        # Final placement verifies the rendered argv and records actual waivers.
        if (
            native
            and has_legacy
            and validation.mode == "strict"
            and not is_gguf_model(model)
            and await self._hybrid(workers)
        ):
            eligible = native

        kept = []
        for worker in workers:
            devices = eligible[worker.id]
            if not devices:
                continue
            if len(devices) != len(worker.status.gpu_devices):
                worker = copy_worker_with_gpu_devices(worker, devices)
            kept.append(worker)
        return kept, [] if kept else sorted(reasons)

    async def _hybrid(self, workers: List[Worker]) -> bool:
        try:
            config = await get_pretrained_config_with_workers(
                self._model, workers=workers, backend_family=BackendEnum.VLLM
            )
        except Exception as exc:
            logger.debug(
                "Deferring hybrid cache compatibility to placement: %s",
                type(exc).__name__,
            )
            return False
        return is_hybrid_attention(config)


def candidate_gpus(
    model: ModelSpecBase, workers: List[Worker]
) -> List[GPUDeviceStatus]:
    """The GPUs a deployment could land on.

    A manual GPU selection narrows this to the picked devices, so a
    deployment pinned to one accelerator is not judged by another one
    elsewhere in the cluster. The label / GPU-type / backend-framework
    filters are not replayed here — they run in ``find_candidate``, further
    down the evaluation.
    """
    return [gpu for _, gpu in _candidate_gpu_targets(model, workers)]


def evaluate_local_extended_kv_cache(
    model: ModelSpecBase,
    workers: List[Worker],
    *,
    runner_overrides: Optional[List] = None,
    extra_arguments: Optional[List[str]] = None,
    validation: Optional[EngineValidation] = None,
) -> Optional[str]:
    """Check vLLM's local extended KV cache on candidate or allocated GPUs.

    When recording a placement decision, every allocated GPU must pass and
    only those devices contribute warnings. Before placement, any compatible
    GPU is enough. The provider catalog handles shared caches.
    """
    extended_kv_cache = model.extended_kv_cache
    if not (extended_kv_cache and extended_kv_cache.is_local()):
        return None
    # Only the worker sees the final parallelism. It can skip unsafe
    # automatic offload without rejecting a viable deployment.
    mode = validation.mode if validation is not None else validation_mode(model)
    disaggregation = getattr(model, "disaggregation", None)
    backend_parameters = getattr(model, "backend_parameters", None)
    prefix_caching_disabled = is_vllm_prefix_caching_disabled(
        backend_parameters, extra_arguments
    )

    targets = _candidate_gpu_targets(model, workers)
    if not targets:
        # Nothing to judge: a pinned GPU whose worker was filtered out, or a
        # fleet with no GPUs at all. Scheduling reports either accurately,
        # and this check runs before it — a verdict here would take its place.
        return None

    resolve_version = _make_target_vllm_version_resolver(model, runner_overrides)
    reasons = set()
    warnings = []
    for worker, gpu in targets:
        device_validation = EngineValidation(mode=mode)
        reason = vllm_local_kv_cache_unsupported_reason(
            gpu.vendor,
            gpu.arch_family,
            resolve_version(worker, gpu),
            prefix_caching_disabled=prefix_caching_disabled,
            advisory_version_floor=bool(disaggregation),
            validation=device_validation,
        )
        if reason is None:
            if validation is None:
                # Before placement any compatible device suffices. Its
                # warnings belong to the winning allocation, once known.
                return None
            warnings.extend(device_validation.warnings)
        elif validation is not None or is_vllm_local_kv_cache_vendor_supported(
            gpu.vendor
        ):
            reasons.add(reason)
    if reasons:
        return " ".join(sorted(reasons))
    if validation is not None:
        for warning in warnings:
            validation.warn(warning)
        return None

    return (
        "Extended KV cache with the vLLM backend requires NVIDIA, AMD or "
        "Ascend devices but none are available."
    )


async def evaluate_hybrid_model_kv_cache(
    session: AsyncSession,
    model: ModelSpec,
    workers: List[Worker],
    cache_service: Optional[CacheService] = None,
    cache_services: Optional[Dict[int, Optional[CacheService]]] = None,
    *,
    backend_families: Optional[Mapping[str, str]] = None,
    runner_overrides: Optional[List] = None,
) -> Tuple[bool, List[str]]:
    """Report hybrid-attention compatibility risks for extended cache and PD.

    Hybrid models (recurrent Mamba / linear-attention layers beside full
    attention) require HMA-capable connectors. Both native vLLM CPU
    offload connectors support HMA, while legacy
    ``LMCacheConnectorV1`` (used on CUDA/ROCm vLLM < 0.33.0) does not, and a
    shared LMCache service needs to be configured for the model's block size.

    The verdict errs toward silence — an unreadable config, a backend or
    accelerator this was never observed on, a provider declaring no caveat,
    or a service already carrying what its provider asks for all report
    nothing.
    """
    if cache_services is None:
        cache_services = {cache_service.id: cache_service} if cache_service else {}
    candidates = []
    for effective in _cache_evaluation_models(model):
        ext = effective.extended_kv_cache
        service = cache_services.get(ext.cache_service_id) if ext else None
        if hybrid_verdict_possible(
            effective,
            service,
            backend_family=get_backend_family(effective, backend_families),
            workers=workers,
            runner_overrides=runner_overrides,
        ):
            candidates.append((effective, service))
    mtp_role = None
    if model.disaggregation and not skip_legacy_pairing(model):
        mtp_role = one_sided_mtp_role(model)
    if not candidates and not mtp_role:
        return True, []

    try:
        # Preserve the cache check's worker scope for worker-local sources.
        # An MTP-only check follows the prefill role used by model evaluation.
        metadata_model = model if candidates else pairing_metadata_model(model)
        pretrained_config = await get_pretrained_config_with_workers(
            metadata_model,
            workers=workers,
            backend_family=get_backend_family(metadata_model, backend_families),
        )
    except Exception as e:
        logger.debug(
            f"Skipping the hybrid-model KV cache check for "
            f"{model.name or model.readable_source}: {e}"
        )
        return True, []

    if not is_hybrid_attention(pretrained_config):
        return True, []

    messages = []
    for effective, service in candidates:
        if (
            effective.extended_kv_cache.is_local()
            and EngineValidation.for_model(effective).mode == "warn"
        ):
            # The check on the selected worker records any actual incompatibility.
            continue
        message = (
            evaluate_local_hybrid_kv_cache(
                effective, workers, runner_overrides=runner_overrides
            )
            if effective.extended_kv_cache.is_local()
            else await evaluate_shared_hybrid_kv_cache(session, service)
        )
        if message:
            messages.append(message)
            break
    if mtp_role and (message := hybrid_mtp_error(model, pretrained_config)):
        if not pair_validation(model).warn(message):
            messages.append(message)
        elif not messages:
            return True, [message]
    return not messages, messages


def hybrid_verdict_possible(
    model: ModelSpecBase,
    cache_service: Optional[CacheService],
    *,
    backend_family: Optional[str] = None,
    workers: Optional[List[Worker]] = None,
    runner_overrides: Optional[List] = None,
) -> bool:
    """Whether a verdict could come out of this deployment at all.

    Answered from the spec and the already-resolved service, ahead of
    reading the model's config: that read is a local cache hit on the happy
    path but a hub round-trip on a cold or evicted one, and a deployment
    the checks below can only stay silent about — a native CPU offload connector,
    an SGLang backend, a service from another provider — should not pay for it on
    every evaluation that misses the cache.
    """
    family = require_backend_family(get_backend(model), backend_family)
    ext = model.extended_kv_cache
    if not (ext and ext.enabled) or is_gguf_model(model):
        return False

    if family != BackendEnum.VLLM:
        return False

    if ext.is_local():
        if workers is not None:
            resolve_version = _make_target_vllm_version_resolver(
                model, runner_overrides
            )
            return any(
                is_vllm_local_kv_cache_vendor_supported(gpu.vendor)
                and not uses_vllm_native_cpu_offload(
                    gpu.vendor,
                    resolve_version(worker, gpu),
                )
                for worker, gpu in _candidate_gpu_targets(model, workers)
            )
        version = get_engine_version(model)
        return bool(
            version
            and not uses_vllm_native_cpu_offload(ManufacturerEnum.NVIDIA.value, version)
        )

    # None means the spec names no service, or names one its Org cannot see
    # (``visible_cache_service`` resolves both). Another provider's
    # connector has not been run against a hybrid model.
    return (
        cache_service is not None
        and (cache_service.provider_name or "").lower() == LMCACHE_PROVIDER_NAME.lower()
    )


def evaluate_local_hybrid_kv_cache(
    model: ModelSpecBase,
    workers: List[Worker],
    *,
    runner_overrides: Optional[List] = None,
) -> Optional[str]:
    """Why a hybrid-attention model cannot run vLLM's legacy LMCacheConnectorV1.

    ``None`` when at least one candidate GPU uses a native CPU offload
    connector with hybrid memory allocator support.
    """
    targets = _candidate_gpu_targets(model, workers)
    if not targets:
        return None

    resolve_version = _make_target_vllm_version_resolver(model, runner_overrides)
    if any(
        uses_vllm_native_cpu_offload(
            gpu.vendor,
            resolve_version(worker, gpu),
        )
        for worker, gpu in targets
    ):
        return None

    return (
        "Hybrid-attention models (recurrent layers beside full attention) "
        "cannot run with the local extended KV cache on vLLM versions earlier "
        f"than {VLLM_SIMPLE_CPU_OFFLOAD_MIN_VERSION}: LMCacheConnectorV1 does "
        "not support vLLM's hybrid memory allocator, so the engine turns "
        "the allocator off and fails to start. Upgrade to vLLM "
        f"{VLLM_SIMPLE_CPU_OFFLOAD_MIN_VERSION} or later, attach the deployment "
        "to a cache service configured for the model, or turn extended "
        f"KV cache off. See the {_doc_link()}."
    )


async def evaluate_shared_hybrid_kv_cache(
    session: AsyncSession,
    service: CacheService,
) -> Optional[str]:
    """Why the attached LMCache service cannot serve this hybrid-attention
    model. ``None`` when it can.

    LMCache is named here rather than declared in the provider catalog:
    it is the only provider whose connector has been run against a hybrid
    model, and the catalog is a document admins write — a field added
    there is a schema every later version has to keep reading. The cost
    is that a provider an extension ships cannot state a caveat of its
    own; it stays silent, which is what an unverified provider should do
    anyway.
    """
    if await lmcache_service_serves_hybrid_models(session, service):
        return None

    return (
        f"Cache service '{service.name}' is not configured for "
        f"hybrid-attention models, and the deployment would fail to start. "
        f"{LMCACHE_HYBRID_SERVICE_NOTE} See the {_doc_link()}."
    )


async def lmcache_service_serves_hybrid_models(
    session: AsyncSession,
    service: CacheService,
) -> bool:
    """Whether an LMCache service carries what a hybrid model needs.

    Read from what the user set, never from a declared default: the
    question is whether someone configured this service for a hybrid
    model, and a value the catalog supplies on its own is no evidence of
    that. Whether the chunk size is the right multiple is not answerable
    here — the block size comes out of the engine's own startup — so a
    service carrying both settings is taken at its word.
    """
    config = service.config
    fields = (config.fields if config else None) or {}
    if not fields.get(LMCACHE_HYBRID_SERVICE_FIELD):
        return False

    # The flag belongs to the component engines attach to: the cache
    # server, whose parser is the one that takes it. The catalog names
    # that component, so a renamed one is followed rather than guessed.
    provider = await get_cache_provider(session, service.provider_name)
    if provider is None:
        # An admin's own catalog no longer declaring the provider, or an
        # extension's that is not installed here. Which component the
        # parameters belong to is then unknown, and reading the wrong one
        # reports a configured service as unconfigured — so the service is
        # taken at its word, as everywhere else this cannot tell.
        return True

    component = provider.attach_component()
    parameters = ((config.parameters if config else None) or {}).get(component) or []
    argv = flatten_to_argv(list(parameters))
    return any(
        token == LMCACHE_HYBRID_SERVICE_PARAMETER
        or token.startswith(f"{LMCACHE_HYBRID_SERVICE_PARAMETER}=")
        for token in argv
    )


def _ignore_metadata_error(model, error: Exception) -> bool:
    # The compatibility checks themselves have already applied the server
    # policy. A failed launch lookup must remain retryable even when the
    # deployment allows skipping unrelated metadata reads.
    return should_skip_model_evaluation(model.env) and not isinstance(
        error,
        (
            EngineCompatibilityError,
            PDPairingError,
            VLLMBackendUnavailable,
            scheduler.SGLangLaunchUnavailable,
        ),
    )


async def _scope_workers_to_model_cluster(
    model: ModelSpec, workers: List[Worker]
) -> List[Worker]:
    if getattr(model, "cluster_id", None) is None:
        return workers
    filtered_workers, _ = await ClusterFilter(model).filter(workers)
    return filtered_workers


async def _check_remote_repo_auth(config: Config, model: ModelSpec) -> None:
    repo_id = (
        model.model_scope_model_id
        if model.source == SourceEnum.MODEL_SCOPE
        else model.huggingface_repo_id
    )
    if is_repo_cached(repo_id, model.source):
        return
    try:
        await run_in_thread(
            auth_check,
            timeout=15,
            model=model,
            huggingface_token=config.huggingface_token,
        )
    except Exception:
        if model.source == SourceEnum.HUGGING_FACE:
            _mark_external_metadata_failed()
        raise


async def _evaluate_model_architecture(
    model: ModelSpec,
    workers: List[Worker],
    backend_families: Optional[Mapping[str, str]],
    *,
    session: Optional[AsyncSession],
    validation_warnings: List[str],
) -> None:
    """Only inference workloads need an architecture or a weight-based estimate."""
    if non_model_workload_enabled(model):
        return
    if is_gguf_model(model):
        await scheduler.evaluate_gguf_model(
            model,
            workers=workers,
            backend_family=get_backend_family(model, backend_families),
        )
    elif not is_audio_model(model):
        await scheduler.evaluate_pretrained_config(
            model,
            workers=workers,
            session=session,
            backend_families=backend_families,
            validation_warnings=validation_warnings,
        )


async def evaluate_model_metadata(
    config: Config,
    model: ModelSpec,
    workers: List[Worker],
    *,
    session: Optional[AsyncSession] = None,
    backend_families: Optional[Mapping[str, str]] = None,
) -> Tuple[bool, List[str]]:
    warnings = []
    workers = await _scope_workers_to_model_cluster(model, workers)
    try:
        if model.source == SourceEnum.LOCAL_PATH:
            # Check if local path exists on server
            path_exists_on_server = os.path.exists(model.local_path)

            if not path_exists_on_server:
                # Try to check if path exists on any worker
                try:
                    async with WorkerFilesystemClient() as filesystem_client:
                        selector = WorkerSelector(filesystem_client)

                        found_worker = await selector.find_worker_with_path(
                            workers, path=model.local_path
                        )

                        if found_worker:
                            logger.info(
                                f"Found path {model.local_path} on worker {found_worker.id}"
                            )
                        else:
                            # Path not found on any worker
                            _mark_external_metadata_failed()
                            return False, [
                                "The model file path you specified does not exist."
                                "Please ensure the model file is accessible from at least one node."
                            ]
                except Exception as e:
                    logger.warning(
                        "Failed to check path on workers: %s",
                        redact_text(str(e), _evaluation_secrets(config, model)),
                    )
                    raise WorkerPathCheckError(
                        "The model file path could not be checked on workers. "
                        "Please check Worker connectivity and logs."
                    ) from e

        if model.source in [
            SourceEnum.HUGGING_FACE,
            SourceEnum.MODEL_SCOPE,
        ]:
            await _check_remote_repo_auth(config, model)

        await _evaluate_model_architecture(
            model,
            workers,
            backend_families,
            session=session,
            validation_warnings=warnings,
        )
    except Exception as e:
        unavailable = (
            e
            if isinstance(e, scheduler.SGLangLaunchUnavailable)
            else transient_metadata_error(e)
        )
        if _ignore_metadata_error(model, e):
            secrets = _evaluation_secrets(config, model)
            logger.warning(
                "Ignore model evaluation error for model %s: %s",
                redact_text(model.name or model.readable_source, secrets),
                redact_text(str(unavailable or e), secrets),
            )
            return True, []

        if unavailable is not None:
            # Unavailable checks must not become cached compatibility results.
            raise unavailable from None

        _mark_external_metadata_failed(model)
        return False, [str(e)]

    return True, warnings


async def evaluate_model_input(
    session: AsyncSession,
    model: ModelSpec,
    cluster_id: Optional[int] = None,
    *,
    backend_families: Optional[Mapping[str, str]] = None,
) -> Tuple[bool, List[str]]:
    warnings = []
    try:
        await validate_model_in(
            session,
            model,
            cluster_id=cluster_id,
            owner_principal_id=getattr(model, "owner_principal_id", None),
            backend_families=backend_families,
            for_evaluation=True,
            validation_warnings=warnings,
        )
    except HTTPException as e:
        return False, [e.message]
    except Exception as e:
        return False, [str(e)]

    return True, warnings


def _catalog_candidate_gpus(
    model: ModelSpecBase, workers: List[Worker]
) -> List[GPUDeviceStatus]:
    """Deduplicate candidate GPUs by catalog profile signature so large fleets
    avoid scanning thousands of identical devices."""
    seen: Set[Tuple[str, Optional[str], Optional[str]]] = set()
    unique: List[GPUDeviceStatus] = []
    for gpu in candidate_gpus(model, workers):
        sig = (
            (getattr(gpu, "vendor", None) or "").strip().lower(),
            getattr(gpu, "compute_capability", None),
            getattr(gpu, "arch_family", None),
        )
        if sig not in seen:
            seen.add(sig)
            unique.append(gpu)
    return unique


def _apply_catalog_defaults(
    model: ModelSpec, model_spec_in_catalog: Optional[ModelSpec]
) -> bool:
    modified = False
    if model_spec_in_catalog:
        if model.backend is None and model_spec_in_catalog.backend is not None:
            model.backend = model_spec_in_catalog.backend
            modified = True

        if model_spec_in_catalog.meta:
            merged_meta = {**model_spec_in_catalog.meta, **(model.meta or {})}
            if merged_meta != model.meta:
                model.meta = merged_meta
                modified = True

        if (
            model_spec_in_catalog.backend_parameters
            and model.backend_parameters is None
        ):
            model.backend_parameters = model_spec_in_catalog.backend_parameters.copy()
            modified = True

        if model_spec_in_catalog.env and model.env is None:
            model.env = model_spec_in_catalog.env.copy()
            modified = True

        if model_spec_in_catalog.categories and not model.categories:
            model.categories = model_spec_in_catalog.categories
            modified = True
    return modified


async def set_default_spec(
    session: AsyncSession,
    model: ModelSpec,
    workers: List[Worker],
    *,
    backend_families: Optional[Dict[str, str]] = None,
) -> bool:
    """
    Set the default spec for the model if it matches the catalog spec.
    """
    if non_model_workload_enabled(model):
        return False

    if backend_families is None:
        backend_families = await load_model_backend_families(session, model)
    original_backend = get_backend(model)
    family = get_backend_family(model, backend_families)
    selected_workers, _ = await LabelMatchingFilter(
        model, backend_family=family
    ).filter(workers)
    model_spec_in_catalog = await get_catalog_spec_by_source_key(
        session,
        model.model_source_key,
        gpus=_catalog_candidate_gpus(model, selected_workers),
        backend=model.backend,
    )

    modified = _apply_catalog_defaults(model, model_spec_in_catalog)
    if get_backend(model) != original_backend:
        backend_families.update(await load_model_backend_families(session, model))
        family = get_backend_family(model, backend_families)
    sglang_width = await scheduler.set_sglang_manual_width(
        session, model, backend_families, before_metadata=True
    )
    if sglang_width:
        modified = True
    before = model.distributed_inference_across_workers
    if (
        "distributed_inference_across_workers" not in model.model_fields_set
        or model.distributed_inference_across_workers is None
    ):
        object.__setattr__(
            model,
            "distributed_inference_across_workers",
            family in (BackendEnum.VLLM, BackendEnum.ASCEND_MINDIE, BackendEnum.SGLANG),
        )
    modified = modified or before != model.distributed_inference_across_workers
    version_width = await scheduler.set_vllm_version_width(
        session, model, family, before_metadata=True
    )
    if version_width is scheduler.VLLMVersionWidth.DEFERRED:
        return modified
    if version_width is scheduler.VLLMVersionWidth.UPDATED:
        return True
    # Metadata can still select Omni, whose manual GPU pool may be smaller
    # than the declared parallelism. Do not pin a text-model width before then.
    if sglang_width is None or (
        not model.backend
        and not model.categories
        and (model.backend_parameters or model.run_command)
        and family == BackendEnum.VLLM
        and not is_omni_model(model, backend_family=family)
    ):
        return modified
    gpus_per_replica_modified = await _set_default_pool_width(model, family)
    return modified or gpus_per_replica_modified


_MAX_CONTEXT_REPLICA_SIMULATIONS = 64
_MAX_PLACEMENT_REPLICA_SIMULATIONS = 100
_SYNTHETIC_EVAL_MODEL_ID = -1
_RUNTIME_ONLY_PLACEHOLDER_PREFIXES = ("ports.", "roles.")
_RUNTIME_ONLY_PLACEHOLDERS = frozenset({"net_device", "role", "group_id"})


def _cluster_gpu_floor_info(
    workers: List[Worker],
) -> Tuple[Optional[int], Optional[Tuple[int, Optional[str]]]]:
    """Return ``(min_total, uniform_gpu_spec)`` across ``workers``.

    ``uniform_gpu_spec`` is ``(total, gpu_type)`` only when every worker reports
    GPUs and every GPU across the cluster shares the exact same memory total and
    ``gpu_type``; otherwise ``None``.
    """
    min_total: Optional[int] = None
    distinct_specs: set = set()
    complete = bool(workers)
    for worker in workers:
        gpus = getattr(getattr(worker, "status", None), "gpu_devices", None) or []
        if not gpus:
            complete = False
            continue
        for gpu in gpus:
            total = getattr(getattr(gpu, "memory", None), "total", None)
            if not total:
                complete = False
                continue
            total_int = int(total)
            if min_total is None or total_int < min_total:
                min_total = total_int
            distinct_specs.add((total_int, getattr(gpu, "type", None)))
    uniform_spec = (
        next(iter(distinct_specs)) if complete and len(distinct_specs) == 1 else None
    )
    return min_total, uniform_spec


def _candidate_single_gpu_info(
    candidate: ModelInstanceScheduleCandidate,
) -> Optional[Tuple[int, Optional[str]]]:
    """Return ``(total_vram, gpu_type)`` of a single-GPU candidate, or None."""
    if getattr(candidate, "subordinate_workers", None):
        return None
    gpu_indexes = getattr(candidate, "gpu_indexes", None) or []
    if len(gpu_indexes) != 1:
        return None
    target_idx = gpu_indexes[0]
    target_gpu_type = getattr(candidate, "gpu_type", None)
    gpus = getattr(getattr(candidate.worker, "status", None), "gpu_devices", None) or []
    for gpu in gpus:
        if getattr(gpu, "index", None) != target_idx:
            continue
        if (
            target_gpu_type is not None
            and getattr(gpu, "type", None) != target_gpu_type
        ):
            continue
        total = getattr(getattr(gpu, "memory", None), "total", None)
        if total:
            return int(total), getattr(gpu, "type", None)
    return None


def _is_single_gpu_cluster_floor(
    candidate_info: Optional[Tuple[int, Optional[str]]],
    min_gpu_total: Optional[int],
    uniform_gpu_spec: Optional[Tuple[int, Optional[str]]],
    backend_family: Optional[str],
) -> bool:
    if candidate_info is None:
        return False
    if backend_family == BackendEnum.SGLANG:
        # SGLang's MemFractionStaticCalculator has non-monotonic step jumps
        # across GPU sizes and types, so only a cluster where every GPU shares
        # the exact same (total, gpu_type) guarantees an equal single-GPU floor.
        return uniform_gpu_spec is not None and candidate_info == uniform_gpu_spec
    return min_gpu_total is not None and candidate_info[0] <= min_gpu_total


def _candidate_assigned_gpu_counts(
    candidate: ModelInstanceScheduleCandidate,
) -> Optional[Dict[int, int]]:
    """Map each worker ID touched by ``candidate`` to the GPU count it assigned."""
    primary_id = getattr(candidate.worker, "id", None)
    if primary_id is None:
        return None
    counts: Dict[int, int] = {
        primary_id: len(set(getattr(candidate, "gpu_indexes", None) or []))
    }
    for sw in getattr(candidate, "subordinate_workers", None) or []:
        sw_id = getattr(sw, "worker_id", None)
        if sw_id is None:
            return None
        counts[sw_id] = counts.get(sw_id, 0) + len(
            set(getattr(sw, "gpu_indexes", None) or [])
        )
    return counts


def _is_idle_homogeneous_full_node_cluster(
    cluster_workers: List[Worker],
    cluster_model_instances: List[Any],
    first_candidate: ModelInstanceScheduleCandidate,
    resource_view: Optional[ResourceView] = None,
) -> bool:
    """Return True when the cluster is completely idle, homogeneous, and ``first_candidate`` fills whole nodes.

    Under these strict preconditions (no pre-existing model instances, no
    external reservations, identical GPU signatures across every worker, and
    ``first_candidate`` consuming all GPUs on every node it touches), every
    subsequent replica can only repeat the exact same full-node placement.
    """
    if cluster_model_instances or not cluster_workers:
        return False

    worker_sigs: Dict[int, Tuple[Tuple[int, Optional[str]], ...]] = {}
    gpu_count_by_worker: Dict[int, int] = {}
    for worker in cluster_workers:
        wid = getattr(worker, "id", None)
        if wid is None:
            return False
        if resource_view is not None and resource_view.has_reservation(wid):
            return False
        gpus = getattr(getattr(worker, "status", None), "gpu_devices", None) or []
        if not gpus:
            return False
        sig_items: List[Tuple[int, Optional[str]]] = []
        for gpu in gpus:
            total = getattr(getattr(gpu, "memory", None), "total", None)
            if not total:
                return False
            sig_items.append((int(total), getattr(gpu, "type", None)))
        worker_sigs[wid] = tuple(sorted(sig_items))
        gpu_count_by_worker[wid] = len(gpus)

    if len(set(worker_sigs.values())) != 1:
        return False

    assigned_counts = _candidate_assigned_gpu_counts(first_candidate)
    if not assigned_counts:
        return False
    return all(
        assigned_count == gpu_count_by_worker.get(wid)
        for wid, assigned_count in assigned_counts.items()
    )


def _context_stand_in(
    candidate: ModelInstanceScheduleCandidate,
    model: ModelSpecBase,
    *,
    backend_family: Optional[str] = None,
) -> Any:
    """Wrap a simulated candidate with the attributes PlacementScorer reads."""
    stand_in_instance = _stand_in_for(candidate, model, backend_family=backend_family)
    stand_in_instance.model_id = getattr(model, "id", None)
    stand_in_instance.ports = getattr(candidate, "planned_ports", None)
    return stand_in_instance


async def _simulate_replica_candidates(
    is_at_floor: Optional[Callable[[ModelInstanceScheduleCandidate], bool]] = None,
    *,
    config: Config,
    session: AsyncSession,
    model: ModelSpec,
    first_candidate: ModelInstanceScheduleCandidate,
    cluster_workers: List[Worker],
    cluster_model_instances: List[ModelInstance],
    resource_view: Optional[ResourceView],
    backend_families: Dict[str, str],
    families_by_owner: ScopedBackendFamilies,
    require_all: bool = False,
    retiring_by_worker: Optional[Mapping[int, Set[int]]] = None,
) -> List[Optional[ModelInstanceScheduleCandidate]]:
    """Replay placement for capacity or stop at a proven context-length floor."""
    replicas = int(model.replicas or 1)
    candidates: List[Optional[ModelInstanceScheduleCandidate]] = [first_candidate]
    if replicas <= 1 or not getattr(first_candidate, "gpu_indexes", None):
        # vGPU / GPU Instance Type pools have uniform slice VRAM and do not
        # consume simulated stand-in slots inside VGPUResourceFitSelector.
        return candidates

    if is_at_floor is not None and is_at_floor(first_candidate):
        return candidates

    family = get_backend_family(model, backend_families)
    min_gpu_total: Optional[int] = None
    uniform_gpu_spec = False
    first_gpu_info = None
    if not require_all:
        min_gpu_total, uniform_gpu_spec = _cluster_gpu_floor_info(cluster_workers)
        first_gpu_info = _candidate_single_gpu_info(first_candidate)
        if _is_single_gpu_cluster_floor(
            first_gpu_info, min_gpu_total, uniform_gpu_spec, family
        ):
            # Single-GPU placement already landed on the cluster floor, so
            # additional single-GPU replicas cannot tighten per-GPU KV headroom.
            # Multi-GPU placements still simulate unless the cluster is strictly
            # idle and homogeneous with full-node consumption below.
            return candidates

        if not getattr(
            getattr(model, "gpu_selector", None), "gpu_ids", None
        ) and _is_idle_homogeneous_full_node_cluster(
            cluster_workers,
            cluster_model_instances,
            first_candidate,
            resource_view=resource_view,
        ):
            return candidates

    # PlacementScorer skips instance counting when model.id is None (which is
    # always true for unsaved ModelSpec evaluations), causing SPREAD to tie all
    # candidates at 100. Assign a synthetic negative id on a shallow copy so
    # SPREAD/BINPACK distinguish simulated replicas from existing workloads.
    sim_model: ModelSpec = model
    if getattr(model, "id", None) is None:
        sim_model = model.model_copy(deep=False)
        object.__setattr__(sim_model, "id", _SYNTHETIC_EVAL_MODEL_ID)

    hypothetical: List[Any] = list(cluster_model_instances)
    hypothetical.append(
        _context_stand_in(first_candidate, sim_model, backend_family=family)
    )

    source_key = getattr(sim_model, "model_source_key", None)
    cached_cfg = getattr(first_candidate, "pretrained_config", None)
    cached_vram = getattr(first_candidate, "estimated_vram_claim", None)
    cfg_token = (
        _CACHED_PRETRAINED_CONFIG.set((source_key, cached_cfg))
        if cached_cfg is not None
        else None
    )
    vram_token = (
        _CACHED_ESTIMATE_VRAM.set((source_key, int(cached_vram)))
        if cached_vram and int(cached_vram) > 0
        else None
    )
    try:
        limit = (
            _MAX_PLACEMENT_REPLICA_SIMULATIONS
            if require_all
            else _MAX_CONTEXT_REPLICA_SIMULATIONS
        )
        remaining = min(replicas, limit) - 1
        truncated = replicas > limit
        for _ in range(remaining):
            next_view = (
                resource_view.with_model_instances(hypothetical)
                if resource_view is not None
                else None
            )
            next_candidate, _ = await scheduler.find_candidate(
                session,
                config,
                sim_model,
                cluster_workers,
                hypothetical,
                resource_view=next_view,
                backend_families=backend_families,
                families_by_owner=families_by_owner,
                retiring_by_worker=retiring_by_worker,
            )
            if next_candidate is None or next_candidate.overcommit:
                truncated = False
                break
            candidates.append(next_candidate)
            if is_at_floor is not None and is_at_floor(next_candidate):
                truncated = False
                break
            if (
                not require_all
                and first_gpu_info is not None
                and _is_single_gpu_cluster_floor(
                    _candidate_single_gpu_info(next_candidate),
                    min_gpu_total,
                    uniform_gpu_spec,
                    family,
                )
            ):
                truncated = False
                break
            hypothetical.append(
                _context_stand_in(next_candidate, sim_model, backend_family=family)
            )
        if truncated:
            # An unsimulated tail limits context sizing and leaves full
            # placement unverified, even when every sampled replica fits.
            candidates.append(None)
    finally:
        if cfg_token is not None:
            _CACHED_PRETRAINED_CONFIG.reset(cfg_token)
        if vram_token is not None:
            _CACHED_ESTIMATE_VRAM.reset(vram_token)
    return candidates


def _is_runtime_only_placeholder(name: str) -> bool:
    return name in _RUNTIME_ONLY_PLACEHOLDERS or name.startswith(
        _RUNTIME_ONLY_PLACEHOLDER_PREFIXES
    )


def _has_unresolved_command_placeholders(text: Optional[str]) -> bool:
    if not text:
        return False
    return any(
        not _is_runtime_only_placeholder(name) for name in template_placeholders(text)
    )


def _runtime_placeholder_passthrough(
    texts: Tuple[Optional[str], ...],
    variables: Mapping[str, Any],
) -> Dict[str, str]:
    passthrough: Dict[str, str] = {}
    for text in texts:
        if not text:
            continue
        for name in template_placeholders(text):
            if name not in variables and _is_runtime_only_placeholder(name):
                passthrough[name] = f"{{{{{name}}}}}"
    return passthrough


_UNSET = object()


@dataclass(frozen=True)
class _ResolvedLaunchTemplate:
    entrypoint_args: List[str]
    run_command: Optional[str]
    render_env: Dict[str, Any]
    effective_env: Dict[str, Any]
    backend_parameters: List[str]
    role_name: Optional[str] = None
    resolvable: bool = True
    resolved_version: Optional[str] = None
    version_image: Optional[str] = None

    def sglang_view(self, model: ModelSpecBase) -> Tuple[ModelSpecBase, List[str]]:
        """Bind the selected image and routing dimensions only on a launch copy."""
        args = sglang_run_command_args(self.run_command, self.render_env)
        if not self.entrypoint_args and not args and not self.version_image:
            return model, args
        updates = {}
        if self.version_image and (
            not model.backend_version or sglang_runner_for_image(self.version_image)
        ):
            updates["image_name"] = self.version_image
        view = model.model_copy(update=updates)
        view._sglang_routing_plan = sglang_routing_plan(
            view,
            command_prefix=[*self.entrypoint_args, *args],
            backend_family=BackendEnum.SGLANG,
        )
        return view, args


@dataclass(frozen=True)
class OrdinaryReplicaLaunch:
    """A malformed command must stay distinct from a valid Engine-only launch."""

    family: str
    plan: Optional[SGLangRoutingPlan] = None
    error: Optional[str] = None


async def ordinary_replica_launch(
    session: AsyncSession, model: ModelSpecBase, *, cached: bool
) -> OrdinaryReplicaLaunch:
    """Resolve the family and multi-rank plan from one owner-scoped definition."""
    backend = get_backend(model)
    if is_built_in_backend(backend) and backend != BackendEnum.SGLANG:
        return OrdinaryReplicaLaunch(backend)
    definition = await load_backend_definition(
        session, backend, model.owner_principal_id, cached=cached
    )
    family = backend_family_from_definition(backend, definition)
    if (
        family != BackendEnum.SGLANG
        or model.disaggregation is not None
        or is_image_or_video_model(model)
    ):
        return OrdinaryReplicaLaunch(family)
    try:
        template = await _load_launch_template(session, model, definition=definition)
        view, _ = template.sglang_view(model)
        plan = sglang_routing_plan(view, backend_family=family)
    except ValueError as exc:
        return OrdinaryReplicaLaunch(
            family,
            error=f"Invalid SGLang launch configuration: {exc}. "
            "Correct the configuration and use Restart Model.",
        )
    return OrdinaryReplicaLaunch(family, plan if plan.ranks > 1 else None)


def _extract_definition_launch_config(
    definition: Any,
    backend_name: str,
    version: Optional[str],
    family_backend: bool,
    image_name: Optional[str] = None,
    *,
    use_worker_entrypoint: bool = False,
) -> Tuple[List[str], Optional[str], Dict[str, Any], Optional[str]]:
    """Extract ``(entrypoint_args, run_command, backend_env, resolved_custom_version)``."""
    version_config = None
    resolved_version = version
    try:
        version_config, resolved_version = definition.get_version_config(version)
    except Exception as exc:
        logger.debug(
            "Falling back to raw version_configs for backend %s version %s: %s",
            backend_name,
            version,
            exc,
        )
        if getattr(definition, "version_configs", None) and version:
            version_config = definition.version_configs.root.get(version)

    entrypoint_args: List[str] = []
    get_entrypoint = getattr(definition, "get_container_entrypoint", None)
    if callable(get_entrypoint):
        entrypoint_args = list(get_entrypoint(resolved_version) or [])
    # The Worker uses its own entrypoint if the version lookup returns
    # none. A raw catalog default may describe a different GPU layout.
    sglang = (
        backend_name == BackendEnum.SGLANG
        or getattr(definition, "backend_family", None) == BackendEnum.SGLANG
    )
    if not entrypoint_args and not (
        (sglang or use_worker_entrypoint) and callable(get_entrypoint)
    ):
        raw_entrypoint = (
            getattr(version_config, "entrypoint", None) if version_config else None
        ) or getattr(definition, "default_entrypoint", None)
        entrypoint_args = split_command_arguments(raw_entrypoint)

    backend_env: Dict[str, Any] = {}
    get_env = getattr(definition, "get_backend_env", None)
    if callable(get_env):
        # A removed pin can still select the latest image and entrypoint.
        # The Worker renders the command with backend defaults in that case.
        env_version = resolved_version if version_config is not None else None
        try:
            backend_env = dict(get_env(env_version) or {})
        except Exception as exc:
            logger.warning(
                "Failed to load backend env for %s (%s): %s",
                backend_name,
                f"version {env_version}" if env_version else "backend defaults",
                exc,
            )
            backend_env = {}

    run_command: Optional[str] = None
    is_custom_version = bool(
        version_config
        and (
            version_config.built_in_frameworks is None
            or family_backend
            or getattr(definition, "backend_source", None)
            == BackendSourceEnum.COMMUNITY
        )
    )
    if (
        version or family_backend or (resolved_version and not image_name)
    ) and is_custom_version:
        run_command = version_config.run_command
    if not run_command and family_backend:
        run_command = getattr(definition, "default_run_command", None)

    resolved_custom_version = (
        resolved_version
        if (not version and not image_name and resolved_version and is_custom_version)
        else None
    )
    return entrypoint_args, run_command, backend_env, resolved_custom_version


async def vllm_version_placement_model(
    session: Optional[AsyncSession],
    model: ModelSpecBase,
    family: str,
    role: Optional[str] = None,
    *,
    cached_catalog: bool = False,
) -> ModelSpecBase:
    """Project ordinary vLLM commands and check managed rank sizes before placement."""
    from gpustack.utils.vllm_topology import (
        manual_dp_enabled,
        validate_managed_lb_command,
        vllm_lb_mode,
    )

    if (
        family != BackendEnum.VLLM
        or role is not None
        or model.roles
        or model.disaggregation
        or getattr(model, "_frozen_pd_mode", None)
        or is_omni_model(model, backend_family=BackendEnum.VLLM)
    ):
        return model

    spec = model
    # Only image resolution replaces an empty version with the catalog default.
    if model.backend_version == "" and not model.image_name:
        spec = model.model_copy(update={"backend_version": None})
    # Model commands and explicit images can still use a catalog entrypoint.
    template = await _load_launch_template(
        session, spec, cached_catalog=cached_catalog, use_worker_entrypoint=True
    )
    if not template.resolvable:
        raise VLLMBackendUnavailable(
            "Could not resolve the vLLM backend version command. Please retry."
        )
    if not template.run_command and not any(
        arg.startswith("-") for arg in template.entrypoint_args
    ):
        return model

    placement = model.model_copy(update={"run_command": template.run_command})
    placement._vllm_entrypoint_args = template.entrypoint_args
    placement._vllm_command_env = template.render_env
    if (
        not manual_dp_enabled(model.env)
        and vllm_lb_mode(model.backend_parameters) != "internal"
    ):
        validate_managed_lb_command(
            vllm_placement_arguments(placement), template.backend_parameters
        )
        return model
    return placement


async def sglang_launch_template(
    session: Optional[AsyncSession],
    spec: ModelSpecBase,
    role_name: Optional[str],
    *,
    owner_principal_id: Any = _UNSET,
) -> _ResolvedLaunchTemplate:
    """Use the saved role inputs or resolve the same version as the Worker."""
    if is_frozen_pd_role(spec, role_name):
        env = dict(spec.env or {})
        return _ResolvedLaunchTemplate(
            entrypoint_args=getattr(spec, "_frozen_pd_entrypoints", {}).get(role_name)
            or [],
            run_command=spec.run_command,
            render_env=env,
            effective_env=env,
            backend_parameters=list(spec.backend_parameters or []),
            role_name=role_name,
        )
    # Only image resolution replaces an empty version with the catalog default.
    if spec.backend_version == "" and not spec.image_name:
        spec = spec.model_copy(update={"backend_version": None})
    return await _load_launch_template(
        session, spec, role_name=role_name, owner_principal_id=owner_principal_id
    )


async def _load_launch_template(
    session: Optional[AsyncSession],
    spec: ModelSpecBase,
    *,
    role_name: Optional[str] = None,
    owner_principal_id: Any = _UNSET,
    cached_catalog: bool = False,
    use_worker_entrypoint: bool = False,
    definition: Any = _UNSET,
) -> _ResolvedLaunchTemplate:
    """Load backend entrypoint, command template, and merged env for ``spec``."""
    backend_name = get_backend(spec)
    family_backend = not is_built_in_backend(backend_name)
    version = getattr(spec, "backend_version", None)
    if backend_name == BackendEnum.SGLANG and version == "" and not spec.image_name:
        version = None
    version_image = None
    run_command = getattr(spec, "run_command", None)
    entrypoint_args: List[str] = []
    backend_env: Dict[str, Any] = {}
    resolved_version: Optional[str] = None
    spec_env = dict(getattr(spec, "env", None) or {})
    resolved_owner = (
        getattr(spec, "owner_principal_id", None)
        if owner_principal_id is _UNSET
        else owner_principal_id
    )

    # Real AsyncSession objects expose `exec`; stub sessions in unit tests still
    # load definitions when a version or independent family backend is targeted.
    should_load_def = cached_catalog or (
        session is not None
        and (hasattr(session, "exec") or family_backend or bool(version))
    )
    if definition is _UNSET and should_load_def:
        try:
            definition = await load_backend_definition(
                session,
                backend_name,
                resolved_owner,
                cached=True,
            )
        except Exception as exc:
            logger.warning(
                "Failed to load backend definition %s while resolving launch args: %s",
                backend_name,
                exc,
            )
            return _ResolvedLaunchTemplate(
                entrypoint_args=[],
                run_command=run_command,
                render_env=spec_env,
                effective_env=spec_env,
                backend_parameters=list(spec.backend_parameters or []),
                role_name=role_name,
                resolvable=False,
            )

    if definition is not _UNSET and definition is not None:
        if (
            not getattr(spec, "image_name", None)
            and hasattr(definition, "get_image_name")
            and backend_family_from_definition(backend_name, definition)
            == BackendEnum.SGLANG
        ):
            version_image, _ = definition.get_image_name(version)
        entrypoint_args, def_run_command, backend_env, resolved_version = (
            _extract_definition_launch_config(
                definition,
                backend_name,
                version,
                family_backend,
                image_name=getattr(spec, "image_name", None),
                use_worker_entrypoint=use_worker_entrypoint,
            )
        )
        if not run_command:
            run_command = def_run_command

    merged_env = {**backend_env, **spec_env}
    effective_env = merged_env if family_backend else spec_env
    return _ResolvedLaunchTemplate(
        entrypoint_args=entrypoint_args,
        run_command=run_command,
        render_env=effective_env,
        effective_env=effective_env,
        backend_parameters=list(spec.backend_parameters or []),
        role_name=role_name,
        resolvable=True,
        resolved_version=resolved_version,
        version_image=version_image,
    )


def _render_launch_command(
    template: _ResolvedLaunchTemplate,
    spec: ModelSpecBase,
    candidate: Optional[ModelInstanceScheduleCandidate] = None,
) -> Tuple[List[str], bool]:
    """Render the entrypoint and command before user backend parameters."""
    if candidate is not None:
        raw_gpu_indexes = getattr(candidate, "gpu_indexes", None)
        if raw_gpu_indexes:
            gpu_ids = list(raw_gpu_indexes)
        else:
            primary_claim = getattr(candidate, "computed_resource_claim", None)
            claim_vram = getattr(primary_claim, "vram", None) if primary_claim else None
            gpu_ids = sorted(claim_vram.keys()) if claim_vram else [0]
        gpu_count = max(1, len(gpu_ids))
    else:
        gpu_count = 1
        gpu_ids = [0]

    deployment = deployment_variables(
        model_path=getattr(spec, "local_path", None) or "/model",
        port=8000,
        worker_ip="127.0.0.1",
        model_name=getattr(spec, "name", None) or "model",
        gpu_count=gpu_count,
        gpu_ids=gpu_ids,
        role=template.role_name,
        group_id="eval" if template.role_name else None,
    )
    variables = {**template.render_env, **deployment}
    passthrough = _runtime_placeholder_passthrough(
        (*template.entrypoint_args, template.run_command), variables
    )
    variables.update(passthrough)

    resolvable = template.resolvable
    rendered_entrypoint: List[str] = []
    for token in template.entrypoint_args:
        rendered_token = render_template(token, variables, context="entrypoint") or ""
        if _has_unresolved_command_placeholders(rendered_token):
            resolvable = False
        # The backend definition already split the entrypoint into argv.
        rendered_entrypoint.append(rendered_token)

    command_args: List[str] = []
    if template.run_command:
        command_vars = command_variables(
            template.run_command, template.render_env, deployment
        )
        command_vars.update(passthrough)
        rendered_cmd = render_template(
            template.run_command, command_vars, context="run command"
        )
        if _has_unresolved_command_placeholders(rendered_cmd):
            resolvable = False
        command_args = split_command_arguments(rendered_cmd)

    return rendered_entrypoint + command_args, resolvable


def _render_launch_args(
    template: _ResolvedLaunchTemplate,
    spec: ModelSpecBase,
    candidate: Optional[ModelInstanceScheduleCandidate] = None,
) -> Tuple[List[str], bool]:
    """Build argv in launch order. Only stored parameters can contain packed flags."""
    argv, resolvable = _render_launch_command(template, spec, candidate)
    return argv + flatten_to_argv(template.backend_parameters), resolvable


_ContextLengthEntry = Tuple[
    ModelSpecBase,
    Optional[str],
    Optional[ModelInstanceScheduleCandidate],
    _ResolvedLaunchTemplate,
    List[str],
]


async def _collect_role_context_length_entries(
    model: ModelSpecBase,
    candidates_by_role: Optional[Dict[str, List[ModelInstanceScheduleCandidate]]],
    backend_families: Optional[Mapping[str, str]],
    session: Optional[AsyncSession],
) -> Tuple[Optional[str], List[_ContextLengthEntry], bool]:
    """Collect context-sizing entries for accelerator-bearing PD roles."""
    group_model = model.model_copy(
        update={
            "name": model.name or "model-evaluation",
            "owner_principal_id": (
                model.owner_principal_id or _platform_principal_id()
            ),
        }
    )
    entries: List[_ContextLengthEntry] = []
    param_name: Optional[str] = None
    any_explicit = False
    for role in group_model.roles or []:
        if role_takes_no_accelerator(group_model, role.name):
            continue
        if role.name == RoleNameEnum.ENCODER.value:
            continue
        if int(role.replicas or 0) <= 0:
            continue
        effective = role_effective_model(group_model, role.name)
        role_family = get_backend_family(group_model, backend_families, role)
        load_template = (
            sglang_launch_template
            if role_family == BackendEnum.SGLANG
            else _load_launch_template
        )
        template = await load_template(
            session,
            effective,
            role_name=role.name,
            owner_principal_id=model.owner_principal_id,
        )
        if candidates_by_role is None:
            role_candidates: List[Optional[ModelInstanceScheduleCandidate]] = [None]
        else:
            role_candidates = list(candidates_by_role.get(role.name) or [])
            if not role_candidates:
                continue
        role_param = get_context_length_param_name(role_family)
        if param_name is None:
            param_name = role_param
        elif param_name != role_param:
            return None, [], False
        for role_candidate in role_candidates:
            role_args, resolvable = _render_launch_args(
                template, effective, role_candidate
            )
            if not resolvable:
                return None, [], True
            if not is_context_length_applicable(
                effective, role_family, launch_args=role_args
            ):
                return None, [], False
            if has_explicit_context_length(role_args, role_family, tokenized=True):
                any_explicit = True
            entries.append(
                (effective, role_family, role_candidate, template, role_args)
            )
    return param_name, entries, any_explicit


async def _collect_context_length_entries(
    model: ModelSpecBase,
    candidate: Optional[ModelInstanceScheduleCandidate],
    candidates_by_role: Optional[Dict[str, List[ModelInstanceScheduleCandidate]]],
    backend_families: Optional[Mapping[str, str]],
    *,
    candidates: Optional[List[ModelInstanceScheduleCandidate]] = None,
    session: Optional[AsyncSession] = None,
) -> Tuple[Optional[str], List[_ContextLengthEntry], bool]:
    """Collect (effective_spec, backend_family, candidate, template, launch_args)."""
    if model.roles:
        return await _collect_role_context_length_entries(
            model, candidates_by_role, backend_families, session
        )

    family = get_backend_family(model, backend_families)
    template = await _load_launch_template(session, model)
    effective_candidates: List[Optional[ModelInstanceScheduleCandidate]] = (
        list(candidates) if candidates else [candidate]
    )
    entries: List[_ContextLengthEntry] = []
    any_explicit = False
    for cand in effective_candidates:
        launch_args, resolvable = _render_launch_args(template, model, cand)
        if not resolvable:
            return None, [], True
        if not is_context_length_applicable(model, family, launch_args=launch_args):
            return None, [], False
        if has_explicit_context_length(launch_args, family, tokenized=True):
            any_explicit = True
        entries.append((model, family, cand, template, launch_args))
    param_name = get_context_length_param_name(family)
    return param_name, entries, any_explicit


def _recommend_from_entries(
    shared_pretrained_config: Any,
    entries: List[
        Tuple[
            ModelSpecBase,
            Optional[str],
            Optional[ModelInstanceScheduleCandidate],
            _ResolvedLaunchTemplate,
            List[str],
        ]
    ],
    *,
    workers: Optional[List[Worker]] = None,
) -> Optional[int]:
    """Return the tightest recommended context length across all candidate entries."""
    recommended: Optional[int] = None
    for spec, family, cand, template, launch_args in entries:
        entry_config = (
            getattr(cand, "pretrained_config", None) if cand is not None else None
        )
        cfg = entry_config if entry_config is not None else shared_pretrained_config
        effective_env = template.effective_env or None
        if cand is not None:
            avail_kv, tp, pp = estimate_available_kv_bytes_per_gpu(
                cand,
                launch_args,
                family,
                env=effective_env,
                backend=getattr(spec, "backend", None),
                backend_version=(
                    getattr(spec, "backend_version", None) or template.resolved_version
                ),
                image_name=getattr(spec, "image_name", None),
                workers=workers,
                executor_parameters=getattr(spec, "backend_parameters", None),
                is_llm=is_llm_model(spec),
                tokenized=True,
            )
        else:
            avail_kv, tp, pp = None, 1, 1
        kv_dtype = resolve_kv_cache_dtype_from_parameters(launch_args, tokenized=True)
        value = recommend_context_length(
            cfg,
            available_kv_bytes_per_gpu=avail_kv,
            tp_size=tp,
            pp_size=pp,
            kv_cache_dtype=kv_dtype,
            cap=default_context_length_cap(spec),
            backend_family=family,
            env=effective_env,
            backend_parameters=launch_args,
            tokenized=True,
        )
        if value is None:
            return None
        recommended = value if recommended is None else min(recommended, value)
    return recommended


async def _apply_context_length_evaluation(
    *,
    model: ModelSpec,
    result: ModelEvaluationResult,
    candidate: Optional[ModelInstanceScheduleCandidate],
    candidates_by_role: Optional[Dict[str, List[ModelInstanceScheduleCandidate]]],
    user_supplied_backend_parameters: bool,
    backend_families: Optional[Mapping[str, str]],
    workers: Optional[List[Worker]] = None,
    candidates: Optional[List[ModelInstanceScheduleCandidate]] = None,
    session: Optional[AsyncSession] = None,
    simulate_replicas: Optional[
        Callable[
            [Optional[Callable[[ModelInstanceScheduleCandidate], bool]]],
            Awaitable[List[ModelInstanceScheduleCandidate]],
        ]
    ] = None,
) -> None:
    """Populate default context length in ``result.default_spec`` when omitted."""
    if user_supplied_backend_parameters or should_skip_model_evaluation(model.env):
        return

    param_name, entries, any_explicit = await _collect_context_length_entries(
        model,
        candidate,
        candidates_by_role,
        backend_families,
        candidates=candidates,
        session=session,
    )
    if not param_name or any_explicit or not entries:
        return

    if not model.roles and not candidates and simulate_replicas is not None:
        _, family, first_cand, template, _ = entries[0]
        shared_cfg = (
            getattr(first_cand, "pretrained_config", None)
            if first_cand is not None
            else None
        )

        def _is_at_floor(cand: ModelInstanceScheduleCandidate) -> bool:
            cfg = getattr(cand, "pretrained_config", None) or shared_cfg
            if cfg is None:
                return False
            cand_args, cand_resolvable = _render_launch_args(template, model, cand)
            if (
                not cand_resolvable
                or not is_context_length_applicable(
                    model, family, launch_args=cand_args
                )
                or has_explicit_context_length(cand_args, family, tokenized=True)
            ):
                return True
            rec = _recommend_from_entries(
                cfg,
                [(model, family, cand, template, cand_args)],
                workers=workers,
            )
            return rec is None or rec <= MIN_CONTEXT_LENGTH

        simulated = await simulate_replicas(_is_at_floor)
        if len(simulated) > 1:
            sim_entries = []
            for cand in simulated:
                cand_args, cand_resolvable = _render_launch_args(template, model, cand)
                if (
                    not cand_resolvable
                    or not is_context_length_applicable(
                        model, family, launch_args=cand_args
                    )
                    or has_explicit_context_length(cand_args, family, tokenized=True)
                ):
                    return
                sim_entries.append((model, family, cand, template, cand_args))
            entries = sim_entries

    pretrained_config = next(
        (
            getattr(cand, "pretrained_config", None)
            for _, _, cand, _, _ in entries
            if cand is not None and getattr(cand, "pretrained_config", None) is not None
        ),
        None,
    )
    if (
        pretrained_config is None
        and workers
        and any(
            cand is not None and getattr(cand, "gpu_indexes", None) is None
            for _, _, cand, _, _ in entries
        )
    ):
        # vGPU and GPU Instance Type selectors skip config fetching during
        # scheduling; load it lazily here for evaluation defaulting.
        try:
            pretrained_config = await get_pretrained_config_with_workers(
                model,
                workers=workers,
                backend_family=entries[0][1],
            )
        except Exception as e:
            logger.debug(
                "Skipping default context length evaluation for %s: %s",
                model.name or model.readable_source,
                e,
            )
            return
    if pretrained_config is None:
        return

    recommended = _recommend_from_entries(pretrained_config, entries, workers=workers)
    if recommended is not None:
        default_spec = result.default_spec or model.model_copy(deep=True)
        params = list(default_spec.backend_parameters or [])
        params.append(f"--{param_name}={recommended}")
        default_spec.backend_parameters = params
        result.default_spec = default_spec
