import asyncio
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum
import json
import logging
import os
import queue
from types import SimpleNamespace
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)
from weakref import WeakValueDictionary
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession
from sqlalchemy import Text, cast, or_
from sqlalchemy.exc import DBAPIError
from sqlalchemy.exc import TimeoutError as SQLAlchemyTimeoutError
from sqlalchemy.orm import defer, load_only, selectinload, undefer
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.interval import IntervalTrigger
from asyncmy.constants.ER import LOCK_WAIT_TIMEOUT
from asyncmy.errors import OperationalError as MySQLOperationalError

from gpustack.api.exceptions import BadRequestException, ConflictException
from gpustack.policies.event_recorder.recorder import EventCollector, EventLevelEnum
from gpustack.validation.scheduler import (
    EngineCompatibilityError,
    EngineValidation,
    pair_validation,
    server_validation,
    skip_legacy_architecture,
    skip_legacy_pairing,
)
from gpustack.validation.pd.pairing import hybrid_mtp_error, validate_role_pairing
from gpustack.validation.pd.common import pairing_metadata_model
from gpustack.policies.candidate_selectors.base_candidate_selector import (
    ScheduleCandidatesSelector,
)
from gpustack.policies.scorers.pairing_affinity_scorer import PairingAffinityScorer
from gpustack.policies.scorers.placement_scorer import PlacementScorer
from gpustack.server.cache_service_resources import load_resource_view
from gpustack.policies.resource_view import (
    ResourceView,
    cpu_allocated_by_worker,
    worker_cpu_millicores,
)
from gpustack.policies.scorers.topology_proximity_scorer import (
    TopologyProximityScorer,
)
from gpustack.policies.scorers.model_file_locality_scorer import (
    ModelFileLocalityScorer,
    ready_worker_ids,
)
from gpustack.policies.scorers.score_chain import CandidateScoreChain
from gpustack.config.config import Config
from gpustack.policies.base import (
    ModelInstanceScheduleCandidate,
    ScheduleCandidatesScorer,
    WorkerFilterChain,
)
from gpustack.policies.candidate_selectors import (
    AscendMindIEResourceFitSelector,
    GGUFResourceFitSelector,
    SGLangResourceFitSelector,
    VGPUResourceFitSelector,
    VLLMOmniResourceFitSelector,
    VLLMResourceFitSelector,
)
from gpustack.policies.candidate_selectors.gguf_resource_fit_selector import (
    vllm_gguf_pool_width,
)
from gpustack.policies.candidate_selectors.instance_type_whole_card_selector import (
    InstanceTypeWholeCardSelector,
    is_whole_card_claim,
)
from gpustack.policies.candidate_selectors.custom_backend_resource_fit_selector import (
    CustomBackendResourceFitSelector,
)
from gpustack.policies.candidate_selectors.sglang_resource_fit_selector import (
    IncompatibleLocalTP,
    LocalTPStages,
    get_local_tp_stages,
    project_sglang_command,
)
from gpustack.policies.omni_profiles import (
    declared_omni_arguments,
    omni_placement_model,
    parse_explicit_omni_parallelism,
    should_skip_auto_omni_tp,
)
from gpustack.policies.utils import (
    ListMessageBuilder,
    default_manual_gpu_count,
    gpu_pool_width,
    should_skip_gpu_count_check,
)
from gpustack.policies.worker_filters.backend_framework_filter import (
    BackendFrameworkFilter,
)
from gpustack.policies.worker_filters.label_matching_filter import (
    LabelMatchingFilter,
    label_matching,
)
from gpustack.policies.worker_filters.gpu_matching_filter import GPUMatchingFilter
from gpustack.policies.worker_filters.gpu_schedulability_filter import (
    GPUSchedulabilityFilter,
    candidate_gpus_admitted,
)
from gpustack.policies.worker_filters.local_path_filter import LocalPathFilter
from gpustack.policies.worker_filters.pd_mode_filter import PDModeRuntimeFilter
from gpustack.policies.worker_filters.cluster_filter import ClusterFilter
from gpustack.policies.worker_filters.gather_floor_filter import GatherFloorFilter
from gpustack.scheduler.model_registry import detect_model_type
from gpustack.scheduler.meta_registry import get_model_meta
from gpustack.scheduler.metadata_errors import (
    VLLMBackendUnavailable,
    transient_metadata_error,
)
from gpustack.scheduler.policy import RankedQueue, ScheduleHolds, SchedulingPolicy
from gpustack.scheduler.queue import AsyncUniqueQueue
from gpustack.scheduler.pd_artifact_platform import (
    filter_pd_artifact_workers,
    role_artifact_platform,
    worker_matches_artifact_platform,
    worker_for_bound_engine,
    worker_matches_kv_conductor,
)
from gpustack.policies.worker_filters.status_filter import (
    ReportedStatusFilter,
    StatusFilter,
)
from gpustack import envs
from gpustack.schemas.inference_backend import is_built_in_backend
from gpustack.server.pd.mode_catalog import pd_mode_for_model
from gpustack.schemas.clusters import Cluster, GatherStrategyEnum
from gpustack.schemas.pd_mode_resolution import PD_EXECUTION_SCHEMA_VERSION
from gpustack.schemas.workers import Worker, WorkerStateEnum
from gpustack.schemas.models import (
    ROUTER_DEFAULT_MEMORY,
    RoleNameEnum,
    BackendEnum,
    CategoryEnum,
    ComputedResourceClaim,
    DistributedServers,
    Model,
    ModelInstance,
    ModelInstanceStateEnum,
    SourceEnum,
    apply_decision_image_input_meta,
    get_backend_family,
    get_backend,
    find_role,
    is_audio_model,
    is_gguf_model,
    DistributedServerCoordinateModeEnum,
    is_omni_model,
    is_image_or_video_model,
    role_effective_model,
    role_container_resources,
    role_takes_no_accelerator,
    member_worker_ids,
    require_backend_family,
)
from gpustack.schemas.model_files import ModelFileStateEnum
from gpustack.schemas.model_sets import ModelSpec
from gpustack.utils.unit import cores_to_millicores
from gpustack.utils.model_resources import non_model_workload_enabled
from gpustack.validation.non_model_workload import validate_non_model_workload
from gpustack.utils.model_instance_workers import (
    bound_sglang_pd_launch,
    bound_sglang_routing_plan,
    get_model_instance_workloads,
    model_instance_legacy_stop,
    model_requires_managed_worker_binding,
    router_cpu_rejection,
    sglang_routing_plan,
    sglang_smg_mode,
    worker_supports_model_instance_workloads,
    worker_supports_non_model_workload,
)

from gpustack.server.bus import Event, EventType
from gpustack.server.worker_derived_cache import WorkerDerivedCache
from gpustack.server.db import async_session
from gpustack.scheduler.group_schedule import (
    end_read_transaction,
    is_group_forming,
    schedule_group,
)
from gpustack.topology.view import TopologyView, build_view
from gpustack.scheduler.calculator import (
    GPUOffloadEnum,
    calculate_gguf_model_resource_claim,
    get_diffusers_model_index_with_workers,
)
from gpustack.server.cache_services import resolve_instance_cache_config_safe
from gpustack.validation.pd.effective import apply_default_vllm_encoder_parallelism
from gpustack.validation.pd.parameters import DIFFER
from gpustack.validation.pd.roles import EPD_ENGINE_ROLES
from gpustack.validation.pd.environment import (
    PDPairingError,
    environment_pairing_factors,
    environment_pairing_needs_config,
)
from gpustack.server.pd.runtime import (
    bound_member_may_launch,
    load_pd_execution_model,
)
from gpustack.server.services import (
    ModelInstanceService,
    ModelService,
    ModelFileService,
)
from gpustack.utils.command import (
    GGUF_GPU_LAYER_ALIASES,
    SGLangPDLaunch,
    find_last_int_parameter,
    find_last_parameter,
    find_parameter,
    flatten_to_argv,
    sglang_diffusion_width,
    sglang_run_command_args,
)
from gpustack.utils.engine_sleep import POOL_SLEEP_ADAPTER
from gpustack.utils.envs import should_skip_model_evaluation
from gpustack.utils.gpu import copy_worker_with_gpu_devices, group_gpu_ids_by_worker
from gpustack.utils.diffusion import diffusion_model_category
from gpustack.utils.inference_backend import (
    ScopedBackendFamilies,
    load_model_backend_families,
    load_scoped_backend_families,
)
from gpustack.utils.model_source import get_draft_model_source
from gpustack.utils.name import router_recovery_workload_name
from gpustack.utils.vllm_topology import manual_dp_enabled, vllm_lb_mode
from gpustack.scheduler.calculator import get_pretrained_config_with_workers
from sqlalchemy.orm.attributes import flag_modified, set_committed_value

logger = logging.getLogger(__name__)

SCHEDULING_POLICY_TIMEOUT_SECONDS = 20

# Shared by every rejection that a custom runtime can resolve, so the ways out
# stay listed in one place.
UNSUPPORTED_MODEL_REMEDY = (
    "To proceed with deployment, ensure the model is supported by backend, or "
    "deploy it using a custom backend version, a custom image, or a custom backend."
)


class Scheduler:
    _policy: Optional[SchedulingPolicy] = None

    def __init__(
        self,
        cfg: Config,
        check_interval: int = 180,
        policy: Optional[SchedulingPolicy] = None,
    ):
        """
        Init the scheduler with queue and interval.
        Args:
            policy: Ranks the waiting instances and withholds resources. Without
                one they are served in arrival order.
        """

        self._id = "model-instance-scheduler"
        self._config = cfg
        self._check_interval = check_interval
        self._policy = policy
        self._queue = (
            AsyncUniqueQueue() if policy is None else RankedQueue(policy.prioritize)
        )
        self._evaluation_locks: WeakValueDictionary[int, asyncio.Lock] = (
            WeakValueDictionary()
        )
        self._cache_dir = None
        self._schedule_cycle_task: Optional[asyncio.Task] = None
        self._periodic_scheduler: Optional[AsyncIOScheduler] = None

        if self._config.cache_dir is not None:
            self._cache_dir = os.path.join(self._config.cache_dir, "gguf-parser")
            os.makedirs(self._cache_dir, exist_ok=True)

    async def start(self):
        """
        Start the scheduler.

        Safe to call again after it raised: the schedule cycle and the periodic
        job are each started once per scheduler, a periodic job that failed to
        start is started by the next call, and a repeated call otherwise only
        redoes the bootstrap scan and the event subscription.
        """

        if self._policy is not None:
            self._policy.attach(self._schedule_now)

        if self._schedule_cycle_task is None:
            # scheduler queue.
            self._schedule_cycle_task = asyncio.create_task(self._schedule_cycle())

        if self._periodic_scheduler is None:
            # scheduler job trigger by time interval. A setup failure is raised
            # so the caller retries it, and the scheduler is kept only once it
            # runs: a retry neither skips the full-scan fallback nor starts it
            # twice.
            trigger = IntervalTrigger(
                seconds=self._check_interval, timezone=timezone.utc
            )
            scheduler = AsyncIOScheduler(timezone=timezone.utc)
            scheduler.add_job(
                self._enqueue_pending_instances,
                trigger=trigger,
                id=self._id,
                max_instances=1,
            )
            scheduler.start()
            self._periodic_scheduler = scheduler
            logger.info("Scheduler started.")

        # Bootstrap pending state once at startup; replaces the bus replay
        # of every existing instance which would flood the queue (#4794).
        await self._enqueue_pending_instances(taking_over=True)

        # Only creations and committed Router recovery handoffs use the fast path.
        eval_sem = asyncio.Semaphore(_EVENT_EVALUATION_CONCURRENCY)
        eval_tasks: set[asyncio.Task] = set()

        async def _run_event_eval(instance_data: Optional[ModelInstance]):
            async with eval_sem:
                await self._enqueue_event_instance(instance_data)

        try:
            async for event in ModelInstance.subscribe(
                source="scheduler",
                event_types={EventType.CREATED, EventType.UPDATED},
                replay_existing=False,
                event_filter=_scheduler_instance_event,
            ):
                if event.type == EventType.HEARTBEAT:
                    continue
                # Single-instance path; the IntervalTrigger above is still the
                # full-scan fallback for anything missed here.
                task = asyncio.create_task(_run_event_eval(event.data))
                eval_tasks.add(task)
                task.add_done_callback(eval_tasks.discard)
            if eval_tasks:
                await asyncio.gather(*list(eval_tasks), return_exceptions=True)
        except BaseException:
            for task in list(eval_tasks):
                task.cancel()
            if eval_tasks:
                await asyncio.gather(*list(eval_tasks), return_exceptions=True)
            raise

    async def _enqueue_pending_instances(self, taking_over: bool = False):
        """
        Periodic / bootstrap full scan of pending model instances.

        Args:
            taking_over: This scheduler has just started, so no instance is
                being analyzed by it (see ``_should_schedule``).
        """
        try:
            async with async_session() as session:
                instances = await ModelInstance.all(session)
                pending = [
                    instance
                    for instance in instances
                    if self._should_schedule(instance, taking_over=taking_over)
                ]

            if pending:
                options = {"taking_over": True} if taking_over else {}
                tasks = [
                    asyncio.create_task(self._evaluate(instance, **options))
                    for instance in self._announce(pending, reset_retry=False)
                ]
                await asyncio.gather(*tasks)
        except Exception as e:
            logger.error(f"Failed to enqueue pending model instances: {e}")

    async def _enqueue_event_instance(self, instance: Optional[ModelInstance]):
        """Event-driven single-instance path. ``_evaluate`` re-fetches from
        DB, so the event payload is used only for ``_should_schedule``."""
        if instance is None or instance.id is None:
            return
        try:
            if self._should_schedule(instance):
                for announced in self._announce([instance]):
                    await self._evaluate(announced)
        except Exception as e:
            logger.error(f"Failed to evaluate instance {instance.id} from event: {e}")

    async def _schedule_now(self, instance_ids: Iterable[int]) -> None:
        """Have pending instances placed without waiting for the next scan."""
        ids = set(instance_ids)
        if not ids:
            return
        if self._policy is not None:
            self._queue.reset_admission_retry(ids)
        async with async_session() as session:
            instances = await ModelInstance.all_by_fields(
                session, extra_conditions=[ModelInstance.id.in_(ids)]
            )
        due = [i for i in instances if self._should_schedule(i, retry_now=True)]
        announced = self._announce(due, reset_retry=False)
        results = await asyncio.gather(
            *(self._evaluate(i, retry_now=True) for i in announced),
            return_exceptions=True,
        )
        for instance, result in zip(announced, results, strict=True):
            if isinstance(result, Exception):
                logger.error(
                    "Failed to evaluate instance %s from wake: %s", instance.id, result
                )

    def _announce(
        self, instances: List[ModelInstance], *, reset_retry: bool = True
    ) -> List[ModelInstance]:
        """Let a ranked queue know what may follow, dropping what it has."""
        if self._policy is None:
            return instances
        return self._queue.announce(instances, reset_retry=reset_retry)

    async def _evaluate(
        self,
        instance: ModelInstance,
        retry_now: bool = False,
        taking_over: bool = False,
    ):
        try:
            await self._evaluate_in_turn(instance, retry_now, taking_over)
        finally:
            if self._policy is not None:
                self._queue.evaluated(instance.id)

    async def _evaluate_in_turn(
        self, instance: ModelInstance, retry_now: bool, taking_over: bool = False
    ):
        """Serialize PD members' shared model metadata reads and writes."""
        options = {"taking_over": True} if taking_over else {}
        if getattr(instance, "role", None) not in EPD_ENGINE_ROLES:
            await self._evaluate_instance(instance, retry_now, **options)
            return
        lock = self._evaluation_locks.get(instance.model_id)
        if lock is None:
            lock = asyncio.Lock()
            self._evaluation_locks[instance.model_id] = lock
        async with lock:
            await self._evaluate_instance(instance, retry_now, **options)

    async def _evaluate_instance(  # noqa: C901
        self,
        instance: ModelInstance,
        retry_now: bool = False,
        taking_over: bool = False,
    ):
        """
        Evaluate the model instance's metadata.

        Args:
            taking_over: The takeover scan picked the instance; see
                ``_should_schedule``.
        """
        instance_id = instance.id
        is_router = getattr(instance, 'role', None) == RoleNameEnum.ROUTER.value
        recovering_router = _is_unassigned_recovering_router(instance)
        bound_retry = (
            instance.worker_id is not None
            and instance.state == ModelInstanceStateEnum.SCHEDULED
        )
        bound_router_retry = is_router and bound_retry
        evaluation_identity = None
        async with async_session() as session:
            try:
                if is_router:
                    instance = await ModelInstance.one_by_id(
                        session, instance.id, for_update=True, refresh=True
                    )
                else:
                    instance = await ModelInstance.one_by_id(session, instance.id)
                # Re-check against the freshly-fetched row: the caller's
                # snapshot may be stale (event payload, last full scan, etc.)
                # and the user may have deleted or transitioned the instance
                # between dispatch and now.
                if instance is None or not self._should_schedule(
                    instance, retry_now, taking_over=taking_over
                ):
                    return
                recovering_router = _is_unassigned_recovering_router(instance)
                bound_retry = (
                    instance.worker_id is not None
                    and instance.state == ModelInstanceStateEnum.SCHEDULED
                )
                bound_router_retry = is_router and bound_retry

                model = await Model.one_by_id(session, instance.model_id)
                if model is None:
                    raise Exception("Model not found.")
                backend_families = await load_model_backend_families(session, model)

                if bound_retry:
                    # Keep the binding and its retryable SCHEDULED state until
                    # placement commits or explicitly clears it.
                    if is_router:
                        await session.commit()
                    else:
                        await end_read_transaction(session)
                elif instance.state != ModelInstanceStateEnum.ANALYZING:
                    instance.state = ModelInstanceStateEnum.ANALYZING
                    rejection = router_cpu_rejection(instance)
                    if rejection is None:
                        instance.state_message = "Evaluating resource requirements"
                    elif rejection.retry_pending:
                        servers = instance.distributed_servers.model_copy()
                        servers.router_cpu_rejection = rejection.model_copy(
                            update={"retry_pending": False}
                        )
                        instance.distributed_servers = servers
                    await ModelInstanceService(session).update(instance)
                elif is_router:
                    # The retry is already claimed. Release its row lock before
                    # querying Workers or parsing remote model metadata.
                    await session.commit()
                if is_router or bound_retry:
                    evaluation_identity = _scheduling_identity(instance)

                if getattr(instance, "pd_revision_id", None) is not None:
                    # Evaluation already resolved the deployable plan before saving.
                    if await _claim_forming_group_siblings(session, model, instance):
                        await self._queue.put(instance)
                    return

                validate_non_model_workload(model)
                if non_model_workload_enabled(model):
                    # Services still need their source files, but have no model
                    # architecture or weights to evaluate before placement.
                    await self._queue.put(instance)
                    return

                # Only query cluster workers when metadata may need remote worker reads.
                if (
                    _needs_remote_worker_evaluation(model)
                    and model.cluster_id is not None
                ):
                    sorted_workers = await _load_remote_eval_workers(session, model)
                else:
                    sorted_workers = []
                await end_read_transaction(session)

                should_update_model = False
                try:
                    if is_gguf_model(model):
                        should_update_model = await evaluate_gguf_model(
                            model,
                            sorted_workers,
                            backend_family=get_backend_family(model, backend_families),
                        )
                        if await self.check_model_distributability(
                            session, model, instance, evaluation_identity
                        ):
                            return
                    else:
                        should_update_model = await evaluate_pretrained_config(
                            model,
                            workers=sorted_workers,
                            raise_raw=True,
                            session=session,
                            backend_families=backend_families,
                            for_enqueue=True,
                        )
                except SGLangLaunchUnavailable as exc:
                    # Retry on the periodic scan without saving the whole pool as width.
                    logger.warning("Deferring evaluation of %s: %s", instance_id, exc)
                    return
                except (PDPairingError, EngineCompatibilityError):
                    raise
                except VLLMBackendUnavailable as exc:
                    # Leave the pool unpinned for the periodic evaluation retry.
                    logger.warning("Deferring evaluation of %s: %s", instance_id, exc)
                    return
                except Exception as e:
                    # Even if the evaluation failed, we still want to proceed to deployment.
                    # Cases can be:
                    # 1. Model config is not valid, but is overridable by backend parameters.
                    # 2. It may not be required to be transformer-compatible for certain backends.
                    logger.error(
                        f"Failed to evaluate model {model.name or model.readable_source}: {e}"
                    )

                # Pin the conservative layout when pretrained metadata evaluation
                # fails or returns without choosing a connector, before enqueueing.
                should_update_model = (
                    _record_pd_connector_variant(model, None, []) or should_update_model
                )
                if should_update_model:
                    await ModelService(session).update(model)

                if await _claim_forming_group_siblings(session, model, instance):
                    await self._queue.put(instance)
            except Exception as e:
                if (
                    recovering_router or bound_router_retry
                ) and _is_transient_evaluation_error(e):
                    # The periodic scan can retry the persisted pending or analyzing row.
                    logger.warning(
                        "Deferring evaluation of recovering Router %s (%s)",
                        instance_id,
                        type(e).__name__,
                    )
                    return
                logger.error("Failed to evaluate instance %s: %s", instance_id, e)
                try:
                    rejection = router_cpu_rejection(instance)
                    await self._record_evaluation_error(
                        session,
                        instance,
                        f"{rejection.message}\n{e}" if rejection else str(e),
                        evaluation_identity,
                    )
                except Exception as ue:
                    logger.error(
                        f"Failed to update model instance: {ue}. Original error: {e}"
                    )

    async def _record_evaluation_error(self, session, instance, message, identity):
        if identity is not None:
            current = await ModelInstance.one_by_id(
                session, instance.id, for_update=True, refresh=True
            )
            if (
                current is None
                or current.deleted_at is not None
                or _scheduling_identity(current) != identity
                or current.draining_since is not None
                or model_instance_legacy_stop(current) is not None
            ):
                return
            instance = current
        instance.state = ModelInstanceStateEnum.ERROR
        instance.state_message = message
        await ModelInstanceService(session).update(instance)

    async def check_model_distributability(
        self,
        session: AsyncSession,
        model: Model,
        instance: ModelInstance,
        evaluation_identity=None,
    ):
        if (
            not model.distributable
            and model.gpu_selector
            and model.gpu_selector.gpu_ids
        ):
            worker_gpu_ids = group_gpu_ids_by_worker(model.gpu_selector.gpu_ids)
            if len(worker_gpu_ids) > 1:
                await self._record_evaluation_error(
                    session,
                    instance,
                    "The model is not distributable to multiple workers.",
                    evaluation_identity,
                )
                return True
        return False

    def _should_schedule(
        self,
        instance: ModelInstance,
        retry_now: bool = False,
        taking_over: bool = False,
    ) -> bool:
        """
        Check if the model instance should be scheduled.
        Args:
            instance: ModelInstance to check.
            retry_now: Whether an unplaced instance may skip its retry delay.
            taking_over: The scheduler has just started. An instance left in
                ANALYZING was being placed by a scheduler that is gone -- a
                Server that restarted, or a leader that lost its lease -- and
                is placed again at once rather than after it has aged.
        """
        if (
            getattr(instance, "draining_since", None) is not None
            or model_instance_legacy_stop(instance) is not None
            or get_model_instance_workloads(instance)
        ):
            return False
        newly_created = (instance.updated_at - instance.created_at) < timedelta(
            seconds=1
        )
        update_delta = datetime.now(timezone.utc) - instance.updated_at.replace(
            tzinfo=timezone.utc
        )
        return (
            (
                # Creations and Router recovery handoffs can run immediately.
                # Other pending instances wait for the periodic retry window.
                instance.worker_id is None
                and instance.state == ModelInstanceStateEnum.PENDING
                and (
                    newly_created
                    or retry_now
                    or _router_cpu_retry_pending(instance)
                    or update_delta > timedelta(seconds=90)
                )
            )
            or (
                # Reschedule while it stays in analyzing state for too long,
                # maybe the server restarted or a bound evaluation did not commit.
                instance.state == ModelInstanceStateEnum.ANALYZING
                and (retry_now or taking_over or update_delta > timedelta(minutes=3))
            )
            or (
                # Reschedule while it stays in scheduled state for too long,
                # maybe the worker is down.
                instance.worker_id is not None
                and instance.state == ModelInstanceStateEnum.SCHEDULED
                and update_delta > timedelta(minutes=3)
            )
        )

    async def _schedule_cycle(self):
        while True:
            try:
                item = await self._queue.get()
                try:
                    await self._schedule_one(item)
                except Exception as e:
                    logger.error(f"Failed to schedule model instance: {e}")
                finally:
                    self._queue.task_done()
            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"Failed to get item from schedule queue: {e}")

    async def _try_schedule_group(
        self,
        session: AsyncSession,
        model: Model,
        model_instance: ModelInstance,
        workers: List[Worker],
        model_instances: List[ModelInstance],
        *,
        families_by_owner: Optional[ScopedBackendFamilies] = None,
        topology_workers: Optional[Sequence[Worker]] = None,
        metadata_workers: Optional[List[Worker]] = None,
        holds: Optional[ScheduleHolds] = None,
    ) -> bool:
        """Place the whole group if this instance is the one that forms it.

        Returns True when the group path owned this item — either it placed
        every member, or it refused the group as a whole. False means "not a
        forming group", and the caller continues down the per-instance path
        unchanged.

        The queue hands over one instance at a time, so the first member of an
        unplaced group solves for all of them and writes every row. Once that
        batch commit binds every member, any sibling already queued earlier is
        dropped as stale by `_schedule_one`; any unplaced sibling dequeued
        before the commit is serialized by the queue and fenced by
        `_lock_scheduling_admission`, and a later scale-out finds an
        already-placed member and falls through to the per-instance path.
        """
        group_instances = [
            i
            for i in model_instances
            if i.model_id == model.id
            and i.group_id == model_instance.group_id
            and i.group_id is not None
        ]
        if not is_group_forming(model, group_instances):
            return False

        all_workers = workers
        if families_by_owner is None:
            families_by_owner = await resolve_scheduling_backend_families(
                session, model_instances, target=model
            )
        backend_families = families_by_owner.get(
            getattr(model, "owner_principal_id", None)
        )
        required = model_requires_managed_worker_binding(model_instances, model.id)
        admission_message = _incompatible_cohort_message(
            model, workers, model_instances, required
        )
        if admission_message:
            by_instance, messages = None, [admission_message]
        else:
            if metadata_workers is not None:
                meta_kept, admission_messages = await StatusFilter(
                    model, required
                ).filter(metadata_workers)
                kept_ids = {
                    w.id for w in meta_kept if getattr(w, "id", None) is not None
                }
                workers = [w for w in workers if getattr(w, "id", None) in kept_ids]
            else:
                workers, admission_messages = await StatusFilter(
                    model, required
                ).filter(workers)
            by_instance, messages = await schedule_group(
                session,
                self._config,
                model,
                workers,
                model_instances,
                group_instances,
                backend_families=backend_families,
                families_by_owner=families_by_owner,
                **(
                    {"topology_workers": topology_workers}
                    if topology_workers is not None
                    else {}
                ),
                withheld=holds.resources if holds is not None else None,
            )
            messages = admission_messages + messages
        if by_instance and (
            error := await _validate_placements(
                session, model, group_instances, by_instance, workers, backend_families
            )
        ):
            by_instance, messages = None, [error]
        if by_instance and (refusal := _group_refusal(by_instance.values(), holds)):
            by_instance, messages = None, [refusal]
        model_name, group_id = model.name, model_instance.group_id
        reasons: List[str] = []
        if by_instance is None:
            locked = await _lock_scheduling_instances(
                session, group_instances, reasons=reasons
            )
        else:
            admission = await _lock_scheduling_admission(
                session,
                model,
                group_instances,
                by_instance,
                instances=model_instances,
                holds=holds,
                reasons=reasons,
            )
            locked = list(admission.values()) if admission is not None else None
        if locked is None:
            reason_text = "; ".join(reasons) if reasons else "unspecified"
            logger.info(
                "Group placement was fenced by a concurrent lifecycle or Worker change "
                "for model %s, group %s (%s)",
                model_name,
                group_id,
                reason_text,
            )
            return True
        group_instances = locked
        model_instance = next(row for row in locked if row.id == model_instance.id)
        if by_instance is None:
            await _fail_forming_group(
                session, model, model_instance, group_instances, all_workers, messages
            )
            return True

        # Written in one transaction, not row by row. A failure partway
        # through a per-row commit leaves some members on workers and the rest
        # PENDING -- which the next reconcile reads as a scale-out against a
        # stale picture rather than as a group still forming, and which is the
        # state solve-then-commit exists to make unreachable.
        placed: List[ModelInstance] = []
        for instance_id, candidate in by_instance.items():
            row = next((i for i in group_instances if i.id == instance_id), None)
            if row is None:
                continue
            if not await apply_candidate_to_instance(
                session,
                model,
                row,
                candidate,
                commit=False,
                admission=admission,
                backend_families=backend_families,
                holds=holds,
            ):
                await session.rollback()
                return True
            placed.append(row)

        # One commit for the whole group, and the log comes after it: saying a
        # member was scheduled before the transaction lands would leave a
        # record of a placement a rollback then took away.
        await ModelInstanceService(session).batch_update(placed)
        for row in placed:
            _log_validation_warnings(model, row)
            # INFO, unlike the single-instance path's debug: a group forms
            # once per generation and its member-to-card mapping is the thing
            # anyone diagnosing a disaggregated deployment asks for first.
            # The per-instance path logs at debug because it runs constantly.
            logger.info(
                "Scheduled group member %s (role %s) to worker %s gpu %s",
                row.name,
                row.role,
                row.worker_name,
                row.gpu_indexes,
            )
        return True

    async def _schedule_one(self, instance: ModelInstance):  # noqa: C901
        """
        Schedule a model instance by picking one candidate.
        Args:
            item: Model instance to schedule.
        """
        logger.debug(f"Scheduling model instance {instance.name}")

        state_message = ""

        async with async_session() as session:
            model = await Model.one_by_id(session, instance.model_id)
            if model is None:
                state_message = "Model not found"

            model_instance = await ModelInstance.one_by_id(session, instance.id)
            if model_instance is None:
                logger.debug(
                    f"Model instance(ID: {instance.id}) was deleted before scheduling due"
                )
                return
            if _is_stale_queued_instance(instance, model_instance) or (
                getattr(model_instance, "worker_id", None) is not None
                and getattr(model_instance, "state", None)
                == ModelInstanceStateEnum.SCHEDULED
                and not self._should_schedule(model_instance)
            ):
                logger.debug(
                    "Model instance %s changed since enqueueing; skipping stale queue item",
                    model_instance.name,
                )
                return

            revision_id = getattr(model_instance, "pd_revision_id", None)
            if model is not None and revision_id is not None:
                try:
                    model = await load_pd_execution_model(session, model, revision_id)
                except ConflictException as error:
                    if model_instance.state not in (
                        ModelInstanceStateEnum.ANALYZING,
                        ModelInstanceStateEnum.SCHEDULED,
                    ):
                        return
                    locked = await _lock_scheduling_instances(session, [model_instance])
                    if locked is not None:
                        model_instance = locked[0]
                        model_instance.state = ModelInstanceStateEnum.ERROR
                        model_instance.state_message = error.message
                        await ModelInstanceService(session).update(model_instance)
                    return

            model_instances = await ModelInstance.all(
                session, options=[selectinload(ModelInstance.model)]
            )

            workers: List[Worker] = []
            retry_workers: List[Worker] = []
            metadata_workers: Optional[List[Worker]] = None
            topology_workers: Optional[List[Worker]] = None
            candidate = None
            messages: List[str] = []
            if model is not None:
                loaded = await _load_scheduling_workers(
                    session,
                    model,
                    model_instance,
                    model_instances,
                    revision_id=revision_id,
                )
                workers = loaded.workers
                retry_workers = loaded.retry_workers
                metadata_workers = loaded.metadata_workers
                topology_workers = loaded.topology_workers
                if loaded.state_message:
                    state_message = loaded.state_message
                if loaded.prefilter_messages:
                    messages = loaded.prefilter_messages
            try:
                holds = await self._hold(
                    session, model, model_instance, model_instances
                )
            except TimeoutError:
                logger.warning(
                    "Timed out reading scheduling holds for instance %s; deferring placement",
                    instance.id,
                )
                await session.rollback()
                return
            workers, hold_messages = _open_workers(workers, holds)
            messages.extend(hold_messages)
            if model and (workers or loaded.remaining_hydrate_ids):
                group_path = bool(model.roles)
                try:
                    families_by_owner = await resolve_scheduling_backend_families(
                        session, model_instances, target=model
                    )
                    await end_read_transaction(session)
                    extra_context = {}
                    if topology_workers is not None:
                        extra_context["topology_workers"] = topology_workers
                    if metadata_workers is not None:
                        extra_context["metadata_workers"] = metadata_workers
                    if group_path and await self._try_schedule_group(
                        session,
                        model,
                        model_instance,
                        workers,
                        model_instances,
                        families_by_owner=families_by_owner,
                        holds=holds,
                        **extra_context,
                    ):
                        await self._retry_superseded(instance, holds)
                        return
                    group_path = False
                    candidate, messages = await self._find_and_validate_candidate(
                        session,
                        model,
                        model_instance,
                        workers,
                        model_instances,
                        families_by_owner=families_by_owner,
                        extra_context=extra_context,
                        holds=holds,
                        remaining_hydrate_ids=loaded.remaining_hydrate_ids,
                        light_by_id=loaded.light_by_id,
                    )
                except Exception as e:
                    if group_path:
                        # Group setup and solver failures are handled by the queue.
                        raise
                    state_message = f"Failed to find candidate: {e}"

            if candidate is None:
                locked = await _lock_scheduling_instances(session, [model_instance])
                if locked is None:
                    return
                model_instance = locked[0]
                # update model instance.
                if model_instance.state in (
                    ModelInstanceStateEnum.SCHEDULED,
                    ModelInstanceStateEnum.ANALYZING,
                ):
                    if not _retry_failed_placement(
                        model_instance, workers or retry_workers
                    ):
                        logger.debug(
                            "Router %s placement is still pending: %s",
                            model_instance.name,
                            state_message or _join_messages(messages),
                        )
                        return
                    model_instance.state_message = (
                        "No suitable workers.\nDetails:\n" + _join_messages(messages)
                    )
                if messages and (
                    revision_id is not None
                    or model_requires_managed_worker_binding(
                        _model_cohort(model_instances, model.id), model.id
                    )
                ):
                    model_instance.state_message = (
                        "No suitable workers.\nDetails:\n" + _join_messages(messages)
                    )
                if state_message != "":
                    model_instance.state_message = state_message
                if rejection := router_cpu_rejection(model_instance):
                    detail = (
                        state_message
                        or _join_messages(messages)
                        or "No suitable workers."
                    )
                    model_instance.state_message = f"{rejection.message}\n{detail}"

                await ModelInstanceService(session).update(model_instance)
                logger.debug(
                    f"No suitable workers for model instance {model_instance.name}, state: {model_instance.state}"
                )
            else:
                instance_id = model_instance.id
                if not await apply_candidate_to_instance(
                    session,
                    model,
                    model_instance,
                    candidate,
                    backend_families=families_by_owner.get(
                        getattr(model, "owner_principal_id", None)
                    ),
                    holds=holds,
                ):
                    logger.debug(
                        "Scheduling admission was refused for instance %s",
                        instance_id,
                    )
                    await self._retry_superseded(instance, holds)
                    return

                logger.debug(
                    f"Scheduled model instance {model_instance.name} to worker "
                    f"{model_instance.worker_name} gpu {candidate.gpu_indexes}"
                )

    async def _find_and_validate_candidate(
        self,
        session: AsyncSession,
        model: Model,
        model_instance: ModelInstance,
        workers: List[Worker],
        model_instances: List[ModelInstance],
        *,
        families_by_owner: ScopedBackendFamilies,
        extra_context: Dict[str, Any],
        holds: Optional[ScheduleHolds] = None,
        remaining_hydrate_ids: Sequence[int] = (),
        light_by_id: Optional[Mapping[int, Worker]] = None,
    ) -> Tuple[Optional[ModelInstanceScheduleCandidate], List[str]]:
        resource_view = await _held_resource_view(
            session, model, model_instances, holds
        )

        async def _try_with(
            fleet: List[Worker],
            *,
            allow_unscoped_sample: bool,
        ) -> Tuple[Optional[ModelInstanceScheduleCandidate], List[str]]:
            cand, msgs = await find_candidate(
                session,
                self._config,
                model,
                fleet,
                model_instances,
                role=model_instance.role,
                exclude_instance_id=model_instance.id,
                managed_sglang=get_model_instance_workloads(model_instance) is not None,
                group_id=getattr(model_instance, "group_id", None),
                families_by_owner=families_by_owner,
                allow_unscoped_sample=allow_unscoped_sample,
                resource_view=resource_view,
                **extra_context,
            )
            if holds and cand and (refusal := holds.refusal(cand)):
                return None, [refusal]
            if cand and (
                error := await _validate_placements(
                    session,
                    model,
                    [model_instance],
                    {model_instance.id: cand},
                    fleet,
                    families_by_owner.get(getattr(model, "owner_principal_id", None)),
                )
            ):
                return None, [error]
            return cand, msgs

        candidate, messages = await _try_with(
            workers, allow_unscoped_sample=not remaining_hydrate_ids
        )
        if remaining_hydrate_ids:
            owner_families = (
                families_by_owner.get(getattr(model, "owner_principal_id", None))
                if isinstance(families_by_owner, Mapping)
                else None
            )
            backend_family = None
            if getattr(model, "backend", None):
                try:
                    backend_family = get_backend_family(
                        model, owner_families, find_role(model, model_instance.role)
                    )
                except ValueError:
                    backend_family = None
            expected_gpus = _expected_best_tier_gpu_count(
                model,
                backend_family=backend_family,
                cpu_only=role_takes_no_accelerator(model, model_instance.role),
            )
            if not _sample_candidates_acceptable(
                model,
                model_instances,
                [candidate],
                remaining_hydrate_ids,
                expected_gpu_count=expected_gpus,
            ):
                extra_workers = await _hydrate_workers_by_ids(
                    session, remaining_hydrate_ids, light_by_id=light_by_id
                )
                await end_read_transaction(session)
                extra_workers, hold_messages = _open_workers(extra_workers, holds)
                if not extra_workers:
                    return candidate, messages + hold_messages
                workers.extend(extra_workers)
                candidate, messages = await _try_with(
                    workers, allow_unscoped_sample=False
                )
        return candidate, messages

    async def _hold(
        self,
        session: AsyncSession,
        model: Optional[Model],
        instance: ModelInstance,
        model_instances: List[ModelInstance],
    ) -> Optional[ScheduleHolds]:
        """What the policy withholds from ``instance``, or from its whole group
        while that is still unplaced."""
        if self._policy is None or model is None:
            return None
        placed_together = [instance]
        if instance.group_id is not None:
            group = [
                i
                for i in model_instances
                if i.model_id == model.id and i.group_id == instance.group_id
            ]
            if is_group_forming(model, group):
                placed_together = group
        return await asyncio.wait_for(
            self._policy.hold(session, placed_together, model_instances),
            SCHEDULING_POLICY_TIMEOUT_SECONDS,
        )

    async def _retry_superseded(
        self, instance: ModelInstance, holds: Optional[ScheduleHolds]
    ) -> None:
        """Decide again when what is withheld changed during the decision."""
        if holds is not None and holds.stale:
            await self._queue.retry_admission(instance)


def _open_workers(
    workers: List[Worker], holds: Optional[ScheduleHolds]
) -> Tuple[List[Worker], List[str]]:
    """The Workers the policy leaves open, and why there are none if so."""
    closed = holds.closed_workers if holds is not None else None
    if not closed:
        return workers, []
    left = [worker for worker in workers if worker.id not in closed]
    if left:
        return left, []
    reasons = {closed[worker.id]: None for worker in workers}
    return [], [f"{reason}\n" for reason in reasons]


def _join_messages(messages: Sequence[str]) -> str:
    """All messages in one text, each of them starting on its own line."""
    return "\n".join(message.rstrip("\n") for message in messages)


def _group_refusal(
    candidates: Iterable[ModelInstanceScheduleCandidate],
    holds: Optional[ScheduleHolds],
) -> Optional[str]:
    """Why the policy does not let a group be placed like this, if it does not."""
    if holds is None:
        return None
    return next(filter(None, map(holds.refusal, candidates)), None)


async def _held_resource_view(
    session: AsyncSession,
    model: Model,
    model_instances: List[ModelInstance],
    holds: Optional[ScheduleHolds],
) -> Optional[ResourceView]:
    """The accounting view including what is withheld, None for the usual one."""
    if holds is None or not holds.resources:
        return None
    view = await load_resource_view(
        session, model_instances, cluster_id=model.cluster_id
    )
    return view.with_reservations(holds.resources)


_WORKER_HYDRATE_CHUNK_SIZE = 200
_UNSCOPED_CANDIDATE_SAMPLE_SIZE = 128
_METADATA_FILTER_TYPES = (
    ClusterFilter,
    GPUMatchingFilter,
    LabelMatchingFilter,
    StatusFilter,
)


@dataclass
class _LoadedSchedulingWorkers:
    workers: List[Worker]
    retry_workers: List[Worker]
    metadata_workers: Optional[List[Worker]] = None
    topology_workers: Optional[List[Worker]] = None
    state_message: str = ""
    prefilter_messages: List[str] = None
    remaining_hydrate_ids: List[int] = None
    light_by_id: Optional[Dict[int, Worker]] = None

    def __post_init__(self):
        if self.prefilter_messages is None:
            self.prefilter_messages = []
        if self.remaining_hydrate_ids is None:
            self.remaining_hydrate_ids = []


def _needs_remote_worker_evaluation(model: Union[Model, ModelSpec]) -> bool:
    """Return True when metadata evaluation may need to read a LOCAL_PATH from workers."""
    is_gguf = is_gguf_model(model)
    may_check_diffusers = not is_gguf and (
        not getattr(model, "categories", None) or is_image_or_video_model(model)
    )
    candidates = [model, *(getattr(model, "roles", None) or [])]
    for entry in candidates:
        if getattr(entry, "source", None) != SourceEnum.LOCAL_PATH:
            continue
        local_path = getattr(entry, "local_path", None)
        if not local_path or not os.path.exists(local_path):
            return True
        if os.path.isdir(local_path):
            if not is_gguf and not os.path.isfile(
                os.path.join(local_path, "config.json")
            ):
                return True
            if may_check_diffusers and not os.path.isfile(
                os.path.join(local_path, "model_index.json")
            ):
                return True
    return False


def _role_selector_specs(
    model: Union[Model, ModelSpec], role: Optional[str]
) -> List[Tuple[Optional[Dict[str, str]], Optional[Set[str]]]]:
    if getattr(model, "roles", None):
        role_names = [r.name for r in model.roles]
        if role is not None and role not in role_names:
            role_names.append(role)
        effective_models = [role_effective_model(model, name) for name in role_names]
    else:
        effective_models = [model]

    specs: List[Tuple[Optional[Dict[str, str]], Optional[Set[str]]]] = []
    for eff in effective_models:
        gpu_names = (
            set(group_gpu_ids_by_worker(eff.gpu_selector.gpu_ids).keys())
            if eff.gpu_selector and eff.gpu_selector.gpu_ids
            else None
        )
        specs.append((eff.worker_selector, gpu_names))
    return specs


def _select_scheduling_worker_ids(
    light_workers: Sequence[Worker],
    model: Union[Model, ModelSpec],
    model_instance: ModelInstance,
    model_instances: Sequence[ModelInstance],
) -> Tuple[List[int], List[int]]:
    """Return ``(eligible_ids, hydrate_ids)``.

    ``eligible_ids`` contains READY cluster workers matching at least one role's
    selectors. ``hydrate_ids`` also includes existing cohort/current workers so
    admission checks and retry policies have hydrated ``Worker.status``.
    """
    specs = _role_selector_specs(model, getattr(model_instance, "role", None))
    eligible: Set[int] = set()
    for worker in light_workers:
        wid = getattr(worker, "id", None)
        if wid is None or getattr(worker, "state", None) != WorkerStateEnum.READY:
            continue
        labels = getattr(worker, "labels", None) or {}
        name = getattr(worker, "name", None)
        for worker_selector, gpu_names in specs:
            if gpu_names is not None and name not in gpu_names:
                continue
            if worker_selector and not label_matching(worker_selector, labels):
                continue
            eligible.add(wid)
            break

    hydrate = set(eligible)
    model_id = getattr(model, "id", None)
    if model_id is not None:
        hydrate.update(_cohort_worker_ids(_model_cohort(model_instances, model_id)))
    if getattr(model_instance, "worker_id", None) is not None:
        hydrate.add(model_instance.worker_id)

    return sorted(eligible), sorted(hydrate)


def _extract_raw_topology_facts(raw_status: object) -> Optional[Dict[str, str]]:
    if raw_status is None:
        return None
    if isinstance(raw_status, (str, bytes, bytearray)):
        try:
            raw_status = json.loads(raw_status)
        except (TypeError, ValueError):
            return None
    if isinstance(raw_status, dict):
        facts = raw_status.get("topology_facts")
        return facts if isinstance(facts, dict) else None
    facts = getattr(raw_status, "topology_facts", None)
    return facts if isinstance(facts, dict) else None


def _extract_raw_topology_facts_batch(
    rows: Sequence[Tuple[int, object]],
) -> Dict[int, Optional[Dict[str, str]]]:
    return {wid: _extract_raw_topology_facts(raw_status) for wid, raw_status in rows}


async def _load_topology_workers(
    session: AsyncSession,
    light_workers: Sequence[Worker],
    hydrated_by_id: Mapping[int, Worker],
    *,
    strict: bool = False,
) -> List[Worker]:
    """Build a cluster-wide worker list for topology resolution without
    hydrating full ``WorkerStatus`` on non-candidate workers."""
    from gpustack.server.cache import (
        fast_memory_cache_dict_and_affixes,
        get_cache_by_key_sync,
    )
    from gpustack.server.cluster_load import (
        raw_worker_status_text_column,
        session_dialect_name,
    )
    from gpustack.server.services import WorkerService

    facts_by_id: Dict[int, Optional[Dict[str, str]]] = {}
    missing_ids: List[int] = []
    has_real_session = session_dialect_name(session) is not None
    fast_dict, key_prefix, key_suffix = (
        fast_memory_cache_dict_and_affixes(WorkerService.get_by_id)
        if has_real_session
        else (None, "", "")
    )
    for worker in light_workers:
        wid = getattr(worker, "id", None)
        if wid is None or wid in hydrated_by_id:
            continue
        cached = (
            (
                fast_dict.get(f"{key_prefix}{wid}{key_suffix}")
                if fast_dict is not None
                else get_cache_by_key_sync(WorkerService.get_by_id, wid)
            )
            if has_real_session
            else None
        )
        if _cached_worker_matches_light(cached, worker):
            facts = getattr(cached.status, "topology_facts", None)
            facts_by_id[wid] = facts if isinstance(facts, dict) else None
        else:
            missing_ids.append(wid)
    missing_ids = sorted(set(missing_ids))

    if missing_ids and callable(getattr(session, "exec", None)):
        try:
            for start in range(0, len(missing_ids), _WORKER_HYDRATE_CHUNK_SIZE):
                chunk = missing_ids[start : start + _WORKER_HYDRATE_CHUNK_SIZE]
                res = await session.exec(
                    select(Worker.id, raw_worker_status_text_column())
                    .where(Worker.id.in_(chunk))
                    .execution_options(autoflush=False)
                )
                rows = res.all() if res is not None else []
                if isinstance(rows, list) and rows:
                    if len(rows) > 100:
                        facts_by_id.update(
                            await asyncio.to_thread(
                                _extract_raw_topology_facts_batch, rows
                            )
                        )
                    else:
                        facts_by_id.update(_extract_raw_topology_facts_batch(rows))
                if start + _WORKER_HYDRATE_CHUNK_SIZE < len(missing_ids):
                    await asyncio.sleep(0)
        except Exception as e:
            if strict:
                raise
            logger.warning(
                "Falling back to worker labels for cluster topology view: %s", e
            )

    topology_workers: List[Worker] = []
    for worker in light_workers:
        wid = getattr(worker, "id", None)
        if wid in hydrated_by_id:
            topology_workers.append(hydrated_by_id[wid])
            continue
        topology_workers.append(
            SimpleNamespace(
                id=wid,
                name=getattr(worker, "name", None),
                cluster_id=getattr(worker, "cluster_id", None),
                labels=getattr(worker, "labels", None) or {},
                status=SimpleNamespace(topology_facts=facts_by_id.get(wid)),
            )
        )
    return topology_workers


async def _prefilter_metadata_messages(
    session: AsyncSession,
    light_workers: List[Worker],
    model: Union[Model, ModelSpec],
    model_instance: ModelInstance,
    model_instances: List[ModelInstance],
) -> List[str]:
    """Run non-status filters on deferred-status workers to produce exact diagnostics."""
    role = getattr(model_instance, "role", None)
    effective = role_effective_model(model, role) if role else model
    model_id = getattr(model, "id", None)
    require_managed = get_model_instance_workloads(model_instance) is not None or (
        model_id is not None
        and model_requires_managed_worker_binding(
            _model_cohort(model_instances, model_id), model_id
        )
    )
    backend_family = None
    backend = get_backend(effective)
    if backend and not is_built_in_backend(backend):
        families = await load_model_backend_families(session, model)
        backend_family = get_backend_family(model, families, find_role(model, role))

    filters = [
        ClusterFilter(effective),
        GPUMatchingFilter(effective),
        LabelMatchingFilter(effective, backend_family=backend_family),
        StatusFilter(effective, require_managed),
    ]
    _, filter_messages = await WorkerFilterChain(filters).filter(light_workers)
    return [str(ListMessageBuilder(filter_messages)) + "\n"] if filter_messages else []


def _utc_timestamp(value: Any) -> Optional[datetime]:
    if value is None:
        return None
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    if not isinstance(value, datetime):
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _cached_worker_matches_light(cached: Any, light: Worker) -> bool:
    if cached is None:
        return False
    cd = getattr(cached, "__dict__", None)
    if cd is not None and "_eval_cache_immutable" in cd:
        if cd.get("status") is None or cd.get("deleted_at") is not None:
            return False
        cached_updated = cd.get("updated_at")
        cached_state = cd.get("state")
        cached_labels = cd.get("labels")
        cached_unreachable = cd.get("unreachable", False)
        cached_maintenance = cd.get("maintenance")
        cached_version = cd.get("worker_version")
    else:
        if (
            getattr(cached, "status", None) is None
            or getattr(cached, "deleted_at", None) is not None
        ):
            return False
        cached_updated = getattr(cached, "updated_at", None)
        cached_state = getattr(cached, "state", None)
        cached_labels = getattr(cached, "labels", None)
        cached_unreachable = getattr(cached, "unreachable", False)
        cached_maintenance = getattr(cached, "maintenance", None)
        cached_version = getattr(cached, "worker_version", None)

    light_ts = _utc_timestamp(getattr(light, "updated_at", None))
    cached_ts = _utc_timestamp(cached_updated)
    if light_ts is None or cached_ts is None or cached_ts < light_ts:
        return False
    return (
        cached_state == getattr(light, "state", None)
        and cached_labels == getattr(light, "labels", None)
        and bool(cached_unreachable) == bool(getattr(light, "unreachable", False))
        and cached_maintenance == getattr(light, "maintenance", None)
        and cached_version == getattr(light, "worker_version", None)
    )


async def _hydrate_deferred_status_chunks(
    session: AsyncSession,
    snapshot_by_id: Mapping[int, Tuple[datetime, Any]],
    ttl: int,
    workers: List[Worker],
    cache_version: Optional[int],
) -> List[int]:
    """Load worker rows without ``status`` JSON and re-attach verified snapshots."""
    from gpustack.server.cache import set_cache_by_key_sync
    from gpustack.server.cluster_load import _cached_ts_not_older, worker_cache_version
    from gpustack.server.services import WorkerService, get_worker_commit_gen
    from gpustack.server.worker_status_buffer import _detach_worker_for_cache

    fallback_ids: List[int] = []
    deferred_ids = list(snapshot_by_id.keys())
    for start in range(0, len(deferred_ids), _WORKER_HYDRATE_CHUNK_SIZE):
        chunk = deferred_ids[start : start + _WORKER_HYDRATE_CHUNK_SIZE]
        commit_gens_before = {wid: get_worker_commit_gen(wid) for wid in chunk}
        batch = await Worker.all_by_ids(session, chunk, options=[defer(Worker.status)])
        for worker in batch:
            wid = getattr(worker, "id", None)
            snap = snapshot_by_id.get(wid) if wid is not None else None
            if snap is None or not _cached_ts_not_older(snap[0], worker.updated_at):
                if wid is not None:
                    fallback_ids.append(wid)
                continue
            set_committed_value(worker, "status", snap[1])
            cached = None
            if (
                cache_version is not None
                and worker_cache_version() == cache_version
                and wid is not None
                and get_worker_commit_gen(wid) == commit_gens_before.get(wid, 0)
            ):
                cached = _detach_worker_for_cache(session, worker)
                if cached is not None:
                    set_cache_by_key_sync(
                        WorkerService.get_by_id, wid, value=cached, ttl=ttl
                    )
            workers.append(cached if cached is not None else worker)
        if start + _WORKER_HYDRATE_CHUNK_SIZE < len(deferred_ids):
            await asyncio.sleep(0)
    return fallback_ids


async def _hydrate_workers_by_ids(
    session: AsyncSession,
    worker_ids: Sequence[int],
    light_by_id: Optional[Mapping[int, Worker]] = None,
) -> List[Worker]:
    from gpustack.server.cache import (
        fast_memory_cache_dict_and_affixes,
        get_cache_by_key_sync,
        is_distributed_cache_enabled,
        set_cache_by_key_sync,
    )
    from gpustack.server.cluster_load import (
        get_worker_status_snapshot,
        prepare_worker_cache_read,
        record_worker_status_snapshot,
        session_dialect_name,
        worker_cache_version,
    )
    from gpustack.server.services import WorkerService, get_worker_commit_gen
    from gpustack.server.worker_status_buffer import (
        _HA_STATUS_CACHE_TTL_SECONDS,
        _SINGLE_NODE_STATUS_CACHE_TTL_SECONDS,
        _detach_worker_for_cache,
    )

    workers: List[Worker] = []
    missing_ids: List[int] = []
    snapshot_by_id: Dict[int, Tuple[datetime, Any]] = {}
    has_real_session = session_dialect_name(session) is not None
    if light_by_id and has_real_session:
        fast_dict, key_prefix, key_suffix = fast_memory_cache_dict_and_affixes(
            WorkerService.get_by_id
        )
        for wid in worker_ids:
            light = light_by_id.get(wid)
            if light is None:
                missing_ids.append(wid)
                continue
            cached = (
                fast_dict.get(f"{key_prefix}{wid}{key_suffix}")
                if fast_dict is not None
                else get_cache_by_key_sync(WorkerService.get_by_id, wid)
            )
            if _cached_worker_matches_light(cached, light):
                workers.append(cached)
                continue
            snap = get_worker_status_snapshot(
                wid, getattr(light, "updated_at", None), require_model=True
            )
            if snap is not None:
                snapshot_by_id[wid] = snap
            else:
                missing_ids.append(wid)
    else:
        missing_ids = list(worker_ids)

    ttl = (
        _HA_STATUS_CACHE_TTL_SECONDS
        if is_distributed_cache_enabled()
        else _SINGLE_NODE_STATUS_CACHE_TTL_SECONDS
    )
    cache_version = (
        await prepare_worker_cache_read(session, allow_commit=False)
        if has_real_session and (snapshot_by_id or missing_ids)
        else None
    )
    if snapshot_by_id:
        missing_ids.extend(
            await _hydrate_deferred_status_chunks(
                session, snapshot_by_id, ttl, workers, cache_version
            )
        )

    for start in range(0, len(missing_ids), _WORKER_HYDRATE_CHUNK_SIZE):
        chunk = missing_ids[start : start + _WORKER_HYDRATE_CHUNK_SIZE]
        commit_gens_before = {wid: get_worker_commit_gen(wid) for wid in chunk}
        batch = await Worker.all_by_ids(
            session, chunk, options=[undefer(Worker.status)]
        )
        for worker in batch:
            wid = getattr(worker, "id", None)
            cached = None
            if (
                cache_version is not None
                and worker_cache_version() == cache_version
                and wid is not None
                and get_worker_commit_gen(wid) == commit_gens_before.get(wid, 0)
            ):
                cached = _detach_worker_for_cache(session, worker)
                if cached is not None:
                    set_cache_by_key_sync(
                        WorkerService.get_by_id, wid, value=cached, ttl=ttl
                    )
                    record_worker_status_snapshot(wid, cached.updated_at, cached.status)
            workers.append(cached if cached is not None else worker)
        if start + _WORKER_HYDRATE_CHUNK_SIZE < len(missing_ids):
            await asyncio.sleep(0)
    return _order_workers_by_ids(workers, worker_ids)


def _order_workers_by_ids(
    workers: List[Worker], worker_ids: Sequence[int]
) -> List[Worker]:
    order: Dict[int, int] = {}
    for wid in worker_ids:
        order.setdefault(wid, len(order))
    workers.sort(key=lambda w: order.get(getattr(w, "id", None), len(order)))
    return workers


def _expected_best_tier_gpu_count(
    model: Union[Model, ModelSpec],
    *,
    backend_family: Optional[str] = None,
    cpu_only: bool = False,
) -> int:
    """Return the single-worker GPU count that constitutes the best placement
    tier for ``model`` when evaluating a worker sample."""
    if cpu_only:
        return 0
    if getattr(model, "backend_parameters", None) and is_gguf_model(model):
        if (
            find_last_int_parameter(model.backend_parameters, GGUF_GPU_LAYER_ALIASES)
            == 0
        ):
            return 0
    try:
        width = model_gpus_per_replica(model, backend_family=backend_family)
    except Exception:
        width = None
    if width and width > 0:
        return width
    return 1


def _is_best_tier_candidate(
    candidate: Optional[ModelInstanceScheduleCandidate],
    *,
    expected_gpu_count: int = 1,
) -> bool:
    """Return True only when a sampled candidate reaches the highest placement
    tier (non-overcommit single-worker with ``expected_gpu_count`` GPUs and
    full offload). Any lower tier falls back to the full fleet so a better
    placement outside the sample is never skipped."""
    if candidate is None or getattr(candidate, "overcommit", False):
        return False
    if getattr(candidate, "subordinate_workers", None):
        return False
    gpu_indexes = getattr(candidate, "gpu_indexes", None) or ()
    if len(gpu_indexes) != expected_gpu_count:
        return False
    if expected_gpu_count == 0:
        return True
    claim = getattr(candidate, "computed_resource_claim", None)
    if claim is not None:
        offload_layers = getattr(claim, "offload_layers", None)
        total_layers = getattr(claim, "total_layers", None)
        if offload_layers is not None and offload_layers <= 0:
            return False
        if (
            offload_layers is not None
            and total_layers is not None
            and offload_layers < total_layers
        ):
            return False
    return True


async def _load_ready_model_file_worker_ids(
    session: AsyncSession, model: Union[Model, ModelSpec]
) -> Set[int]:
    """Return worker IDs holding READY main or draft model files for locality."""
    if envs.SCHEDULER_SCALE_UP_LOCALITY_MAX_SCORE <= 0:
        return set()
    try:
        ready_ids = set(await ready_worker_ids(session, model))
        draft_source = await get_draft_model_source(session, model)
        if draft_source is not None:
            ready_ids.update(await ready_worker_ids(session, draft_source))
        return ready_ids
    except Exception as exc:
        logger.debug("Failed to load ready model file workers for sampling: %s", exc)
        return set()


def _add_claim_allocation(
    wid: Optional[int],
    claim: Any,
    allocated_vram: Dict[int, int],
    allocated_gpu_vram: Dict[Tuple[int, Any], int],
    allocated_ram: Dict[int, int],
) -> None:
    if wid is None or claim is None:
        return
    vram = getattr(claim, "vram", None)
    if isinstance(vram, Mapping):
        vram_sum = 0
        for gpu_idx, amount in vram.items():
            if amount:
                vram_sum += amount
                key = (wid, gpu_idx)
                allocated_gpu_vram[key] = allocated_gpu_vram.get(key, 0) + amount
        if vram_sum:
            allocated_vram[wid] = allocated_vram.get(wid, 0) + vram_sum
    ram = getattr(claim, "ram", None)
    if ram:
        allocated_ram[wid] = allocated_ram.get(wid, 0) + ram


def _worker_placement_stats(
    model: Union[Model, ModelSpec],
    model_instances: Sequence[ModelInstance],
) -> Tuple[
    Dict[int, int],
    Dict[int, int],
    Dict[int, int],
    Dict[int, int],
    Dict[int, int],
]:
    model_id = getattr(model, "id", None)
    current_counts: Dict[int, int] = {}
    total_counts: Dict[int, int] = {}
    allocated_vram: Dict[int, int] = {}
    allocated_gpu_vram: Dict[Tuple[int, Any], int] = {}
    allocated_ram: Dict[int, int] = {}
    for mi in model_instances:
        for wid in member_worker_ids(mi):
            total_counts[wid] = total_counts.get(wid, 0) + 1
            if model_id is not None and mi.model_id == model_id:
                current_counts[wid] = current_counts.get(wid, 0) + 1
        _add_claim_allocation(
            getattr(mi, "worker_id", None),
            getattr(mi, "computed_resource_claim", None),
            allocated_vram,
            allocated_gpu_vram,
            allocated_ram,
        )
        dist = getattr(mi, "distributed_servers", None)
        for sw in getattr(dist, "subordinate_workers", None) or ():
            _add_claim_allocation(
                getattr(sw, "worker_id", None),
                getattr(sw, "computed_resource_claim", None),
                allocated_vram,
                allocated_gpu_vram,
                allocated_ram,
            )
    max_gpu_vram: Dict[int, int] = {}
    for (wid, _gpu_idx), amount in allocated_gpu_vram.items():
        if amount > max_gpu_vram.get(wid, 0):
            max_gpu_vram[wid] = amount
    return current_counts, total_counts, max_gpu_vram, allocated_vram, allocated_ram


def _rank_unscoped_items(
    model: Union[Model, ModelSpec],
    items: Sequence[Any],
    model_instances: Sequence[ModelInstance],
    *,
    key_worker_id: Callable[[Any], int],
    key_gpu_count: Optional[Callable[[Any], int]] = None,
    sample_size: int = _UNSCOPED_CANDIDATE_SAMPLE_SIZE,
    ready_file_worker_ids: Optional[Set[int]] = None,
) -> Tuple[List[Any], List[Any]]:
    """Split unscoped worker candidates into a priority sample (capped at
    ``sample_size``) and remainder using READY model file locality (at most
    half the sample budget so placement strategy always retains priority),
    per-GPU and total allocated VRAM/RAM, and placement counts."""
    (
        current_counts,
        total_counts,
        max_gpu_vram,
        allocated_vram,
        allocated_ram,
    ) = _worker_placement_stats(model, model_instances)
    strategy = getattr(model, "placement_strategy", None)
    is_binpack = getattr(strategy, "value", strategy) == "binpack"

    def _sort_key(item: Any) -> Tuple[int, ...]:
        wid = key_worker_id(item)
        gpus = key_gpu_count(item) if key_gpu_count is not None else 0
        cur = current_counts.get(wid, 0)
        tot = total_counts.get(wid, 0)
        max_gpu = max_gpu_vram.get(wid, 0)
        vram = allocated_vram.get(wid, 0)
        ram = allocated_ram.get(wid, 0)
        if is_binpack:
            busy = 0 if (max_gpu > 0 or vram > 0 or ram > 0 or tot > 0) else 1
            return (busy, -max_gpu, -vram, -ram, -tot, -gpus, wid)
        return (cur, tot, vram, ram, -gpus, wid)

    ready_set = set(ready_file_worker_ids or ())
    if ready_set:
        ready_cap = max(1, sample_size // 2) if sample_size > 0 else 0
        ready_items = sorted(
            (item for item in items if key_worker_id(item) in ready_set),
            key=_sort_key,
        )
        selected_ready = ready_items[:ready_cap]
        selected_ids = {key_worker_id(item) for item in selected_ready}
        remaining = sorted(
            (item for item in items if key_worker_id(item) not in selected_ids),
            key=_sort_key,
        )
        fill = max(0, sample_size - len(selected_ready))
        return selected_ready + remaining[:fill], remaining[fill:]

    ordered = sorted(items, key=_sort_key)
    return ordered[:sample_size], ordered[sample_size:]


def _sample_matches_best_strategy_rank(
    model: Union[Model, ModelSpec],
    model_instances: Sequence[ModelInstance],
    candidate_worker_ids: Sequence[int],
    overflow_worker_ids: Sequence[int],
) -> bool:
    """Return True if at least one selected candidate matches or beats the best
    placement-strategy rank outside the sample (ignoring worker ID tie-breakers).
    """
    if not overflow_worker_ids:
        return True
    if not candidate_worker_ids:
        return False
    current_counts, total_counts, max_gpu_vram, allocated_vram, allocated_ram = (
        _worker_placement_stats(model, model_instances)
    )
    strategy = getattr(model, "placement_strategy", None)
    is_binpack = getattr(strategy, "value", strategy) == "binpack"

    def _strategy_rank(wid: int) -> Tuple[int, ...]:
        if is_binpack:
            max_gpu = max_gpu_vram.get(wid, 0)
            vram = allocated_vram.get(wid, 0)
            ram = allocated_ram.get(wid, 0)
            tot = total_counts.get(wid, 0)
            busy = 0 if (max_gpu > 0 or vram > 0 or ram > 0 or tot > 0) else 1
            return (busy, -max_gpu, -vram)
        return (current_counts.get(wid, 0), total_counts.get(wid, 0))

    best_candidate_rank = min(_strategy_rank(wid) for wid in candidate_worker_ids)
    best_overflow_rank = min(_strategy_rank(wid) for wid in overflow_worker_ids)
    return best_candidate_rank <= best_overflow_rank


def _sample_candidates_acceptable(
    model: Union[Model, ModelSpec],
    model_instances: Sequence[ModelInstance],
    candidates: Sequence[Optional[ModelInstanceScheduleCandidate]],
    overflow_worker_ids: Sequence[int],
    *,
    expected_gpu_count: int = 1,
) -> bool:
    """Accept a sampled placement only when at least one candidate reaches both
    the best placement tier and a placement-strategy rank no worse than the best
    worker outside the sample."""
    best_tier_wids = [
        wid
        for cand in candidates
        if _is_best_tier_candidate(cand, expected_gpu_count=expected_gpu_count)
        and (wid := getattr(getattr(cand, "worker", None), "id", None)) is not None
    ]
    if not best_tier_wids:
        return False
    return _sample_matches_best_strategy_rank(
        model, model_instances, best_tier_wids, overflow_worker_ids
    )


def _pre_rank_unscoped_worker_ids(
    model: Union[Model, ModelSpec],
    eligible_ids: Sequence[int],
    model_instances: Sequence[ModelInstance],
    sample_size: int = _UNSCOPED_CANDIDATE_SAMPLE_SIZE,
    ready_file_worker_ids: Optional[Set[int]] = None,
) -> Tuple[List[int], List[int]]:
    """Split large unscoped candidate IDs into a priority sample and remainder
    avoiding full ``Worker.status`` hydration for the rest of the fleet unless
    the top sample fails to reach the best placement tier."""
    return _rank_unscoped_items(
        model,
        eligible_ids,
        model_instances,
        key_worker_id=lambda wid: wid,
        sample_size=sample_size,
        ready_file_worker_ids=ready_file_worker_ids,
    )


def _can_presample_scheduling_workers(
    model: Union[Model, ModelSpec],
    model_instance: ModelInstance,
    eligible_ids: Sequence[int],
    revision_id: Optional[int],
) -> bool:
    return (
        revision_id is None
        and len(eligible_ids) > _UNSCOPED_CANDIDATE_SAMPLE_SIZE
        and not model.gpu_selector
        and not model.worker_selector
        and not getattr(model, "roles", None)
        and getattr(model_instance, "role", None) is None
        and not getattr(model, "gather", None)
    )


_EVENT_EVALUATION_CONCURRENCY = 8
_REMOTE_EVAL_WORKER_HYDRATE_LIMIT = 64
_LIGHT_WORKER_SUMMARY_CACHE_TTL_SECONDS = 1.5
_LIGHT_WORKER_SUMMARY_STORE: WorkerDerivedCache[
    Tuple[int, Optional[int]], List[Any]
] = WorkerDerivedCache(
    ttl=_LIGHT_WORKER_SUMMARY_CACHE_TTL_SECONDS,
    max_entries=32,
)
_LIGHT_WORKER_SUMMARY_CACHE = _LIGHT_WORKER_SUMMARY_STORE.entries


def clear_light_worker_summary_cache() -> None:
    """Clear the short-lived scheduler worker metadata snapshot cache."""
    _LIGHT_WORKER_SUMMARY_STORE.invalidate()


def _light_worker_summary_cache_key(
    session: AsyncSession,
    fields: Optional[Dict[str, Any]],
    extra_conditions: Optional[Sequence[Any]],
) -> Optional[Tuple[int, Optional[int]]]:
    """Return a cache key for standard active-worker scans, or None otherwise."""
    bind = getattr(session, "bind", None)
    if bind is None:
        return None
    fdict = fields or {}
    if set(fdict.keys()) - {"cluster_id", "deleted_at"}:
        return None
    if "deleted_at" in fdict and fdict["deleted_at"] is not None:
        return None
    conds = list(extra_conditions or ())
    if "deleted_at" in fdict:
        if conds:
            return None
    else:
        if len(conds) != 1 or str(conds[0]) != "workers.deleted_at IS NULL":
            return None
    return (id(bind), fdict.get("cluster_id"))


_REMOTE_EVAL_WORKER_OPTIONS = [
    load_only(
        Worker.id,
        Worker.name,
        Worker.cluster_id,
        Worker.state,
        Worker.ip,
        Worker.advertise_address,
        Worker.port,
        Worker.proxy_mode,
        Worker.proxy_address,
        Worker.token,
        Worker.unreachable,
        Worker.maintenance,
        Worker.labels,
        Worker.deleted_at,
    )
]


async def _load_remote_eval_workers(
    session: AsyncSession, model: Model
) -> List[Worker]:
    """Load candidate workers for remote metadata probing without hydrating
    ``Worker.status`` or the entire fleet on large clusters."""
    from gpustack.server.cluster_load import session_dialect_name

    if model.cluster_id is None:
        return []
    worker_fields = {"cluster_id": model.cluster_id}
    if not session_dialect_name(session):
        workers = await Worker.all_by_fields(
            session,
            fields=worker_fields,
            extra_conditions=[Worker.deleted_at.is_(None)],
            options=_REMOTE_EVAL_WORKER_OPTIONS,
        )
        return await prioritize_workers_with_model_files(session, model, workers)

    light_workers = await _load_light_worker_summaries(
        session,
        fields=worker_fields,
        extra_conditions=[Worker.deleted_at.is_(None)],
    )
    if not light_workers:
        return []

    ready_file_worker_ids: Set[int] = set()
    source_index = getattr(model, "model_source_index", None)
    if source_index:
        model_files = await ModelFileService(session).get_by_source_index(source_index)
        ready_file_worker_ids = {
            mf.worker_id
            for mf in (model_files or ())
            if mf.state == ModelFileStateEnum.READY
        }

    def _eval_rank(w: Any) -> Tuple[int, int, int]:
        has_file = 0 if w.id in ready_file_worker_ids else 1
        is_ready = 0 if getattr(w, "state", None) == WorkerStateEnum.READY else 1
        return (has_file, is_ready, w.id or 0)

    ordered = sorted(light_workers, key=_eval_rank)
    is_local_path = getattr(model, "source", None) == SourceEnum.LOCAL_PATH
    if is_local_path:
        # Local paths may reside on any worker in the fleet; keep every worker
        # in rank order while loading only connection fields (no Worker.status).
        ordered_ids = [w.id for w in ordered if getattr(w, "id", None) is not None]
        by_id: Dict[int, Worker] = {}
        for start in range(0, len(ordered_ids), _WORKER_HYDRATE_CHUNK_SIZE):
            chunk = ordered_ids[start : start + _WORKER_HYDRATE_CHUNK_SIZE]
            batch = await Worker.all_by_ids(
                session, chunk, options=_REMOTE_EVAL_WORKER_OPTIONS
            )
            for worker in batch:
                if worker.id is not None:
                    by_id[worker.id] = worker
            if start + _WORKER_HYDRATE_CHUNK_SIZE < len(ordered_ids):
                await asyncio.sleep(0)
        return [by_id[wid] for wid in ordered_ids if wid in by_id]

    if len(ordered) > _REMOTE_EVAL_WORKER_HYDRATE_LIMIT:
        # Always include every READY-file worker plus enough READY fallbacks.
        file_workers = [w for w in ordered if w.id in ready_file_worker_ids]
        rest = [w for w in ordered if w.id not in ready_file_worker_ids][
            : max(0, _REMOTE_EVAL_WORKER_HYDRATE_LIMIT - len(file_workers))
        ]
        selected = file_workers + rest
    else:
        selected = ordered

    light_by_id = {w.id: w for w in selected if getattr(w, "id", None) is not None}
    return await _hydrate_workers_by_ids(
        session,
        list(light_by_id.keys()),
        light_by_id=light_by_id,
    )


def _build_light_worker_summaries(rows) -> List[Any]:
    from gpustack.server.cluster_load import (
        parse_raw_labels,
        parse_raw_maintenance,
    )

    return [
        SimpleNamespace(
            id=row[0],
            name=row[1],
            cluster_id=row[2],
            state=row[3],
            labels=parse_raw_labels(row[4]),
            unreachable=row[5],
            maintenance=parse_raw_maintenance(row[6]),
            worker_version=row[7],
            updated_at=row[8],
            deleted_at=row[9],
            system_principal_id=row[10],
            owner_principal_id=row[11],
            provider=row[12],
        )
        for row in rows
    ]


async def _load_light_worker_summaries(
    session: AsyncSession,
    *,
    fields: Optional[Dict[str, Any]] = None,
    extra_conditions: Optional[Sequence[Any]] = None,
) -> List[Any]:
    """Query lightweight worker metadata rows without ORM hydration or heavy
    JSON/Pydantic column decoding, falling back to ``Worker.all_by_fields`` for
    mocked sessions."""
    from gpustack.server.cluster_load import (
        raw_worker_labels_text_column,
        raw_worker_maintenance_text_column,
        session_dialect_name,
    )

    if session_dialect_name(session) is None:
        return await Worker.all_by_fields(
            session,
            fields=fields or {},
            extra_conditions=list(extra_conditions or []),
            options=[defer(Worker.status)],
        )

    async def _query_summaries() -> List[Any]:
        stmt = select(
            Worker.id,
            Worker.name,
            Worker.cluster_id,
            Worker.state,
            raw_worker_labels_text_column(),
            Worker.unreachable,
            raw_worker_maintenance_text_column(),
            Worker.worker_version,
            Worker.updated_at,
            Worker.deleted_at,
            Worker.system_principal_id,
            Worker.owner_principal_id,
            Worker.provider,
        )
        for key, value in (fields or {}).items():
            col_attr = getattr(Worker, key)
            stmt = stmt.where(
                col_attr.is_(None) if value is None else col_attr == value
            )
        for cond in extra_conditions or ():
            stmt = stmt.where(cond)

        conn = await session.connection()
        rows = (await conn.execute(stmt)).fetchall()
        if len(rows) > 100:
            return await asyncio.to_thread(_build_light_worker_summaries, rows)
        return _build_light_worker_summaries(rows)

    cache_key = _light_worker_summary_cache_key(session, fields, extra_conditions)
    if cache_key is None:
        return list(await _query_summaries())

    async def _load() -> Tuple[List[Any], bool]:
        return await _query_summaries(), True

    summaries = await _LIGHT_WORKER_SUMMARY_STORE.get_or_load(
        session,
        cache_key,
        _load,
        allow_commit=False,
        singleflight=False,
    )
    return list(summaries)


async def _load_scheduling_workers(
    session: AsyncSession,
    model: Union[Model, ModelSpec],
    model_instance: ModelInstance,
    model_instances: List[ModelInstance],
    *,
    revision_id: Optional[int] = None,
) -> _LoadedSchedulingWorkers:
    """Two-phase worker loader for scheduling: query cluster metadata via a
    lightweight column projection, then hydrate full ``Worker.status`` only for
    READY selector-matching candidates (and existing cohort workers) in bounded
    chunks that yield between batches."""
    cluster_id = getattr(model, "cluster_id", None)
    worker_fields: Dict[str, Any] = {"deleted_at": None}
    if cluster_id is not None:
        worker_fields["cluster_id"] = cluster_id
    light_workers = await _load_light_worker_summaries(
        session,
        fields=worker_fields,
        extra_conditions=[],
    )
    if not light_workers:
        return _LoadedSchedulingWorkers(
            workers=[], retry_workers=[], state_message="No available workers"
        )

    light_by_id = {w.id: w for w in light_workers if getattr(w, "id", None) is not None}
    eligible_ids, hydrate_ids = _select_scheduling_worker_ids(
        light_workers, model, model_instance, model_instances
    )
    if not eligible_ids:
        messages = await _prefilter_metadata_messages(
            session, light_workers, model, model_instance, model_instances
        )
        retry_ids = (
            [model_instance.worker_id]
            if getattr(model_instance, "worker_id", None) is not None
            else []
        )
        retry_workers = (
            await _hydrate_workers_by_ids(session, retry_ids, light_by_id=light_by_id)
            if retry_ids
            else []
        )
        return _LoadedSchedulingWorkers(
            workers=[],
            retry_workers=retry_workers,
            prefilter_messages=messages,
        )

    remaining_hydrate_ids: List[int] = []
    initial_hydrate_ids = hydrate_ids
    if _can_presample_scheduling_workers(
        model, model_instance, eligible_ids, revision_id
    ):
        ready_file_worker_ids = await _load_ready_model_file_worker_ids(session, model)
        sampled_ids, overflow_ids = _pre_rank_unscoped_worker_ids(
            model,
            eligible_ids,
            model_instances,
            ready_file_worker_ids=ready_file_worker_ids,
        )
        eligible_set = set(eligible_ids)
        cohort_extra_ids = [wid for wid in hydrate_ids if wid not in eligible_set]
        initial_hydrate_ids = list(dict.fromkeys([*sampled_ids, *cohort_extra_ids]))
        initial_set = set(initial_hydrate_ids)
        remaining_hydrate_ids = [wid for wid in overflow_ids if wid not in initial_set]

    workers = await _hydrate_workers_by_ids(
        session, initial_hydrate_ids, light_by_id=light_by_id
    )

    if revision_id is not None:
        workers = [
            worker
            for worker in workers
            if PD_EXECUTION_SCHEMA_VERSION
            in (getattr(worker.status, "pd_execution_versions", None) or [])
        ]
        if not workers:
            return _LoadedSchedulingWorkers(
                workers=[],
                retry_workers=[],
                state_message=(
                    f"No Worker supports PD execution plan schema "
                    f"{PD_EXECUTION_SCHEMA_VERSION}"
                ),
            )

    metadata_workers = None
    topology_workers = None
    if len(light_workers) > len(workers):
        metadata_workers = light_workers
        if getattr(model, "roles", None) or getattr(model, "gather", None):
            hydrated_map = {
                w.id: w for w in workers if getattr(w, "id", None) is not None
            }
            gather = getattr(model, "gather", None)
            strict_topology = (
                getattr(gather, "strategy", None) == GatherStrategyEnum.MUST_GATHER
            )
            topology_workers = await _load_topology_workers(
                session,
                light_workers,
                hydrated_map,
                strict=strict_topology,
            )

    return _LoadedSchedulingWorkers(
        workers=workers,
        retry_workers=workers,
        metadata_workers=metadata_workers,
        topology_workers=topology_workers,
        remaining_hydrate_ids=remaining_hydrate_ids,
        light_by_id=light_by_id if remaining_hydrate_ids else None,
    )


async def resolve_scheduling_backend_families(
    session: AsyncSession,
    model_instances: List[ModelInstance],
    *,
    target: Optional[Union[Model, ModelSpec]] = None,
    targets: Sequence[ModelSpec] = (),
) -> ScopedBackendFamilies:
    """Resolve the target and existing distributed placements by owner."""
    models: List[Union[Model, ModelSpec]] = list(targets)
    if target is not None:
        models.append(target)
    for instance in model_instances:
        servers = getattr(instance, "distributed_servers", None)
        if servers and servers.subordinate_workers and instance.model is not None:
            models.append(instance.model)
    return await load_scoped_backend_families(session, models)


async def scheduling_backend_context(
    session: AsyncSession,
    model: Union[Model, ModelSpec],
    model_instances: List[ModelInstance],
    families_by_owner: Optional[ScopedBackendFamilies],
    backend_families: Optional[Mapping[str, str]] = None,
) -> Tuple[ScopedBackendFamilies, Mapping[str, str]]:
    if families_by_owner is None:
        families_by_owner = await resolve_scheduling_backend_families(
            session, model_instances, target=model if backend_families is None else None
        )
    if backend_families is None:
        backend_families = families_by_owner.get(
            getattr(model, "owner_principal_id", None)
        )
    if backend_families is None:
        backend_families = await load_model_backend_families(session, model)
    return families_by_owner, backend_families


_MANAGED_WORKER_MESSAGE = (
    "Managed workloads require READY candidate Workers and bound identities for "
    "every candidate and assigned cohort Worker; re-register unbound Workers."
)


def _router_cpu_retry_pending(instance: Optional[ModelInstance]) -> bool:
    rejection = router_cpu_rejection(instance)
    return (
        rejection is not None
        and rejection.retry_pending
        and instance.state == ModelInstanceStateEnum.PENDING
        and instance.worker_id is None
    )


def _is_unassigned_recovering_router(instance: ModelInstance) -> bool:
    return router_cpu_rejection(instance) is not None and instance.worker_id is None


async def _fail_forming_group(
    session: AsyncSession,
    model: Model,
    model_instance: ModelInstance,
    group_instances: List[ModelInstance],
    all_workers: List[Worker],
    messages: List[str],
) -> None:
    """Reset the retryable trigger and unplaced forming-group GPU siblings."""
    joined = _join_messages(messages)
    failure_message = "The group could not be placed.\nDetails:\n" + joined
    sibling_retryable_states = (
        ModelInstanceStateEnum.PENDING,
        ModelInstanceStateEnum.ANALYZING,
    )
    trigger_retryable_states = (
        *sibling_retryable_states,
        ModelInstanceStateEnum.SCHEDULED,
    )
    targets = [
        row
        for row in group_instances
        if (row.id == model_instance.id and row.state in trigger_retryable_states)
        or (
            row.worker_id is None
            and row.state in sibling_retryable_states
            and not role_takes_no_accelerator(model, getattr(row, "role", None))
        )
    ]
    failed: List[ModelInstance] = []
    for row in targets:
        if _retry_failed_placement(row, all_workers):
            row.state_message = failure_message
            failed.append(row)
    if len(failed) == 1:
        await ModelInstanceService(session).update(failed[0])
    elif failed:
        await ModelInstanceService(session).batch_update(failed)
    else:
        await session.rollback()
    logger.info("Group %s not placeable: %s", model.name, joined)


def _retry_failed_placement(instance: ModelInstance, workers: List[Worker]) -> bool:
    """Keep failed placements eligible for the periodic scheduler scan."""
    if instance.role == RoleNameEnum.ROUTER.value and instance.worker_id is not None:
        worker = next((w for w in workers if w.id == instance.worker_id), None)
        if (
            instance.state == ModelInstanceStateEnum.SCHEDULED
            and worker is not None
            and not getattr(worker.status, "supports_router_cpu_recovery", False)
        ):
            # Keep the legacy binding without emitting an update that starts it.
            return False
        _advance_router_workload_generation(instance)
    instance.state = ModelInstanceStateEnum.PENDING
    instance.computed_resource_claim = None
    instance.worker_id = None
    instance.worker_name = None
    instance.worker_advertise_address = None
    instance.worker_ip = None
    instance.worker_ifname = None
    instance.pid = None
    instance.port = None
    instance.ports = None
    instance.named_ports = None
    instance.router_peer_snapshot = None
    instance.model_config_snapshot = None
    instance.scheduler_validation_result = None
    instance.gpu_type = None
    instance.gpu_indexes = None
    instance.gpu_addresses = None
    return True


def _advance_router_workload_generation(instance: ModelInstance) -> None:
    # Late cleanup on the old Worker must never address the new workload.
    instance.restart_count = (instance.restart_count or 0) + 1
    instance.name = router_recovery_workload_name(instance.id, instance.restart_count)


def _is_transient_evaluation_error(exc: Exception) -> bool:
    if isinstance(exc, DBAPIError):
        return (
            exc.connection_invalidated
            or isinstance(exc.orig, (TimeoutError, ConnectionError))
            or (
                isinstance(exc.orig, MySQLOperationalError)
                and exc.orig.args[:1] == (LOCK_WAIT_TIMEOUT,)
            )
        )
    return isinstance(exc, (TimeoutError, ConnectionError, SQLAlchemyTimeoutError))


def _scheduler_instance_event(event: Event) -> bool:
    return event.type == EventType.CREATED or (
        event.type == EventType.UPDATED and _router_cpu_retry_pending(event.data)
    )


def _model_cohort(instances, model_id):
    return [row for row in instances if getattr(row, 'model_id', None) == model_id]


def _cohort_worker_ids(instances):
    return {wid for row in instances for wid in member_worker_ids(row)}


def _candidate_worker_ids(candidates):
    return {
        wid
        for candidate in candidates
        for wid in (
            [candidate.worker.id]
            + [w.worker_id for w in candidate.subordinate_workers or []]
        )
        if wid is not None
    }


_SCHEDULING_IDENTITY_FIELDS = (
    "restart_count",
    "worker_id",
    "model_id",
    "group_id",
    "pd_revision_id",
    "spec_digest",
    "managed_workloads",
    "member_worker_ids",
    "state",
)


def _scheduling_identity(row):
    return (
        row.restart_count or 0,
        row.worker_id,
        row.model_id,
        row.group_id,
        getattr(row, 'pd_revision_id', None),
        row.spec_digest,
        get_model_instance_workloads(row) is not None,
        tuple(sorted(member_worker_ids(row))),
        row.state,
    )


def _describe_identity_diff(label: str, snapshot: tuple, current: tuple) -> str:
    diffs = [
        f"{field}={before!r}->{after!r}"
        for field, before, after in zip(_SCHEDULING_IDENTITY_FIELDS, snapshot, current)
        if before != after
    ]
    detail = ", ".join(diffs) if diffs else "identity mismatch"
    return f"instance {label} changed: {detail}"


def _check_locked_instance_state(
    snapshot: tuple, current_row: Optional[ModelInstance], label: str
) -> Optional[str]:
    if current_row is None:
        return f"instance {label} is missing"
    if current_row.deleted_at is not None:
        return f"instance {label} was deleted"
    if current_row.draining_since is not None:
        return f"instance {label} is draining"
    if model_instance_legacy_stop(current_row) is not None:
        return f"instance {label} has active stop barrier"
    if get_model_instance_workloads(current_row):
        return f"instance {label} has registered managed workloads"
    current_identity = _scheduling_identity(current_row)
    if not _scheduling_identity_compatible(snapshot, current_identity):
        return _describe_identity_diff(label, snapshot, current_identity)
    return None


def _scheduling_identity_compatible(snapshot, current) -> bool:
    """Allow an unplaced row's PENDING -> ANALYZING transition during placement."""
    if current == snapshot:
        return True
    return (
        current[:-1] == snapshot[:-1]
        and snapshot[1] is None
        and snapshot[-1] == ModelInstanceStateEnum.PENDING
        and current[-1] == ModelInstanceStateEnum.ANALYZING
    )


def _is_stale_queued_instance(queued, current) -> bool:
    """Return True when the persisted row moved on after `queued` was enqueued."""
    if not hasattr(queued, "state"):
        return False
    if getattr(queued, "role", None) == RoleNameEnum.ROUTER.value:
        return _scheduling_identity(current) != _scheduling_identity(queued)
    if (
        getattr(queued, "worker_id", None) is not None
        and queued.state == ModelInstanceStateEnum.SCHEDULED
        and (
            getattr(queued, "updated_at", None) != getattr(current, "updated_at", None)
            or tuple(getattr(queued, "gpu_indexes", None) or ())
            != tuple(getattr(current, "gpu_indexes", None) or ())
        )
    ):
        return True
    return not _scheduling_identity_compatible(
        _scheduling_identity(queued), _scheduling_identity(current)
    )


def _needs_group_claim(row: ModelInstance) -> bool:
    if row.state == ModelInstanceStateEnum.PENDING:
        return True
    if row.state != ModelInstanceStateEnum.ANALYZING:
        return False
    if row.updated_at is None:
        return False
    return datetime.now(timezone.utc) - row.updated_at.replace(
        tzinfo=timezone.utc
    ) > timedelta(minutes=3)


async def _claim_forming_group_siblings(
    session: AsyncSession, model: Model, instance: ModelInstance
) -> bool:
    """Claim unplaced forming-group GPU siblings as ANALYZING before enqueueing one."""
    group_id = getattr(instance, "group_id", None)
    if (
        not model.roles
        or group_id is None
        or instance.worker_id is not None
        or instance.state != ModelInstanceStateEnum.ANALYZING
        or role_takes_no_accelerator(model, getattr(instance, "role", None))
    ):
        return True

    cohort = await ModelInstance.all_by_field(
        session, "model_id", model.id, for_update=True, refresh=True
    )
    group_rows = [
        row
        for row in cohort
        if getattr(row, "group_id", None) == group_id
        and getattr(row, "deleted_at", None) is None
        and not role_takes_no_accelerator(model, getattr(row, "role", None))
    ]
    current_self = next((row for row in group_rows if row.id == instance.id), None)
    if (
        current_self is None
        or current_self.worker_id is not None
        or current_self.state != ModelInstanceStateEnum.ANALYZING
        or getattr(current_self, "draining_since", None) is not None
        or model_instance_legacy_stop(current_self) is not None
        or get_model_instance_workloads(current_self)
    ):
        await session.commit()
        return False
    if not is_group_forming(model, group_rows):
        await session.commit()
        return True

    siblings = [
        row
        for row in group_rows
        if row.id != instance.id
        and row.worker_id is None
        and _needs_group_claim(row)
        and getattr(row, "draining_since", None) is None
        and model_instance_legacy_stop(row) is None
        and not get_model_instance_workloads(row)
    ]
    if not siblings:
        await session.commit()
        return True

    now = datetime.now(timezone.utc)
    for sibling in siblings:
        sibling.state = ModelInstanceStateEnum.ANALYZING
        sibling.state_message = "Evaluating resource requirements"
        sibling.updated_at = now
    await ModelInstanceService(session).batch_update(siblings)
    return True


def _worker_admitted(worker, model, requires_managed, *, require_ready=True):
    return (
        worker is not None
        and worker.deleted_at is None
        and (not require_ready or worker.state == WorkerStateEnum.READY)
        and worker.cluster_id == model.cluster_id
        and (not requires_managed or worker_supports_model_instance_workloads(worker))
    )


def _incompatible_cohort_message(model, workers, instances, required):
    model_id = getattr(model, 'id', None)
    if not required or model_id is None:
        return None
    indexed = {worker.id: worker for worker in workers}
    if any(
        not _worker_admitted(indexed.get(wid), model, True, require_ready=False)
        for wid in _cohort_worker_ids(_model_cohort(instances, model_id))
    ):
        return _MANAGED_WORKER_MESSAGE
    return None


def _describe_worker_admission_failure(
    worker_ids: Set[int],
    indexed: Mapping[int, Worker],
    model: Model,
    required: bool,
    candidate_ids: Set[int],
) -> Optional[str]:
    missing = sorted(wid for wid in worker_ids if wid not in indexed)
    if missing:
        return f"missing workers: {missing}"
    failures = []
    for wid in sorted(indexed):
        w = indexed[wid]
        if _worker_admitted(w, model, required, require_ready=wid in candidate_ids):
            continue
        parts = []
        if w.deleted_at is not None:
            parts.append("deleted")
        if wid in candidate_ids and w.state != WorkerStateEnum.READY:
            parts.append(f"state={w.state}")
        if w.cluster_id != model.cluster_id:
            parts.append(f"cluster_id={w.cluster_id}")
        if required and not worker_supports_model_instance_workloads(w):
            parts.append("managed workloads unsupported")
        detail = ", ".join(parts) if parts else "not admitted"
        name = getattr(w, "name", None) or str(wid)
        failures.append(f"worker {name}({wid}) [{detail}]")
    if failures:
        return "worker admission failed: " + "; ".join(failures)
    return None


def _describe_candidate_platform_failure(
    indexed: Mapping[int, Worker],
    model: Model,
    role_by_id: Mapping[int, Optional[str]],
    bound_ids: Set[int],
    candidates: Mapping[int, ModelInstanceScheduleCandidate],
) -> Optional[str]:
    for identity, candidate in candidates.items():
        role = role_by_id.get(identity)
        expected_platform = role_artifact_platform(model, role)
        engine = getattr(model, "_frozen_pd_engine_roles", {}).get(role)
        claim = getattr(candidate, "computed_resource_claim", None)
        non_model_workload = getattr(claim, "non_model_workload", None) is True
        for wid in _candidate_worker_ids((candidate,)):
            w = indexed[wid]
            if non_model_workload and not worker_supports_non_model_workload(w):
                return (
                    f"worker {getattr(w, 'name', wid)} lacks non-model workload "
                    f"support for instance {identity}"
                )
            if not worker_matches_artifact_platform(w, expected_platform):
                return (
                    f"worker {getattr(w, 'name', wid)} artifact platform mismatch "
                    f"for instance {identity}"
                )
            if role == RoleNameEnum.KV_CONDUCTOR and not worker_matches_kv_conductor(
                model, w
            ):
                return (
                    f"worker {getattr(w, 'name', wid)} lacks KV Conductor support "
                    f"for instance {identity}"
                )
            if engine and worker_for_bound_engine(w, engine) is None:
                return (
                    f"worker {getattr(w, 'name', wid)} lacks engine family or framework "
                    f"support for instance {identity}"
                )
            if identity in bound_ids and PD_EXECUTION_SCHEMA_VERSION not in (
                getattr(getattr(w, "status", None), "pd_execution_versions", None) or []
            ):
                return (
                    f"worker {getattr(w, 'name', wid)} lacks PD execution schema "
                    f"{PD_EXECUTION_SCHEMA_VERSION} for instance {identity}"
                )
    return None


def _worker_has_vram_capacity_info(worker) -> bool:
    status = getattr(worker, "status", None)
    memory = getattr(status, "memory", None)
    reserved = getattr(worker, "system_reserved", None)
    gpu_devices = getattr(status, "gpu_devices", None)
    return bool(
        gpu_devices
        and memory is not None
        and getattr(memory, "total", None) is not None
        and getattr(memory, "is_unified_memory", None) is not None
        and reserved is not None
        and getattr(reserved, "vram", None) is not None
        and getattr(reserved, "ram", None) is not None
    )


def _collect_requested_vram(
    candidates: Mapping[int, ModelInstanceScheduleCandidate],
) -> Dict[int, Dict[Optional[str], Dict[int, int]]]:
    requested: Dict[int, Dict[Optional[str], Dict[int, int]]] = {}
    for candidate in candidates.values():
        if getattr(candidate, "overcommit", False):
            continue
        if getattr(candidate, "gpu_indexes", None):
            claim = getattr(candidate, "computed_resource_claim", None)
            vram = getattr(claim, "vram", None)
            if vram:
                by_type = requested.setdefault(candidate.worker.id, {})
                by_gpu = by_type.setdefault(getattr(candidate, "gpu_type", None), {})
                for gpu_idx, amount in vram.items():
                    if amount:
                        by_gpu[gpu_idx] = by_gpu.get(gpu_idx, 0) + amount
        for sw in getattr(candidate, "subordinate_workers", None) or []:
            if not getattr(sw, "gpu_indexes", None):
                continue
            claim = getattr(sw, "computed_resource_claim", None)
            vram = getattr(claim, "vram", None)
            if vram:
                gpu_type = getattr(sw, "gpu_type", None) or getattr(
                    candidate, "gpu_type", None
                )
                by_type = requested.setdefault(sw.worker_id, {})
                by_gpu = by_type.setdefault(gpu_type, {})
                for gpu_idx, amount in vram.items():
                    if amount:
                        by_gpu[gpu_idx] = by_gpu.get(gpu_idx, 0) + amount
    return requested


def _vram_reservations_fit(
    workers: Mapping[int, Worker],
    requested_vram: Dict[int, Dict[Optional[str], Dict[int, int]]],
    current: Sequence[ModelInstance],
    replaced: Mapping[int, object],
    *,
    resource_view: Optional[ResourceView] = None,
    reasons: Optional[List[str]] = None,
) -> bool:
    """Check requested VRAM against the locked model rows.

    ``resource_view`` supplies non-model reservations, such as cache-service
    RAM that shares unified memory; its model bindings are replaced by the
    active ``current`` rows.
    """
    active = [
        row
        for row in current
        if getattr(row, "id", None) not in replaced
        and getattr(row, "deleted_at", None) is None
    ]

    view = (
        resource_view.with_model_instances(active)
        if resource_view is not None
        else ResourceView(active)
    )
    for worker_id in sorted(requested_vram):
        worker = workers.get(worker_id)
        if not _worker_has_vram_capacity_info(worker):
            continue
        for gpu_type, gpu_claims in requested_vram[worker_id].items():
            allocatable = view.allocatable(worker, gpu_type)
            for gpu_idx in sorted(gpu_claims):
                needed = gpu_claims[gpu_idx]
                available = allocatable.vram.get(gpu_idx)
                if available is None or needed > available:
                    if reasons is not None:
                        reasons.append(
                            f"worker {getattr(worker, 'name', worker_id)} "
                            f"gpu {gpu_idx} VRAM insufficient "
                            f"(requested={needed}, available={available})"
                        )
                    return False
    return True


def _describe_post_lock_failure(
    *,
    model: Model,
    required: bool,
    current: Sequence[ModelInstance],
    worker_ids: Set[int],
    indexed: Mapping[int, Worker],
    candidate_ids: Set[int],
    identities: Mapping[int, tuple],
    rows: Mapping[int, ModelInstance],
    labels: Mapping[int, str],
    candidates: Mapping[int, ModelInstanceScheduleCandidate],
) -> Optional[str]:
    if required and not _cohort_worker_ids(current).issubset(worker_ids):
        return f"model {model.id} cohort workers changed concurrently"
    if msg := _describe_worker_admission_failure(
        worker_ids, indexed, model, required, candidate_ids
    ):
        return msg
    for identity, snapshot in identities.items():
        if msg := _check_locked_instance_state(
            snapshot, rows.get(identity), labels[identity]
        ):
            return msg
    for instance_id, candidate in candidates.items():
        if not candidate_gpus_admitted(
            indexed,
            model,
            candidate,
            role=getattr(rows.get(instance_id), "role", None),
        ):
            return (
                f"GPU eligibility changed for instance "
                f"{labels.get(instance_id, str(instance_id))} on worker "
                f"{getattr(candidate.worker, 'name', candidate.worker.id)}"
            )
    if not set(candidates).issubset(identities):
        return "candidate keys do not match locked instances"
    return None


def _subordinate_vram_owner_clause(cluster_id, vram_worker_ids):
    """Match rows whose subordinate_workers JSON lists any locked VRAM Worker."""
    subordinate_json = cast(ModelInstance.distributed_servers, Text)
    worker_matches = [
        pattern
        for wid in sorted(vram_worker_ids)
        for pattern in (
            subordinate_json.like(f'%"worker_id":{wid},%'),
            subordinate_json.like(f'%"worker_id":{wid}}}%'),
            subordinate_json.like(f'%"worker_id": {wid},%'),
            subordinate_json.like(f'%"worker_id": {wid}}}%'),
        )
    ]
    return (
        (ModelInstance.cluster_id == cluster_id)
        & ModelInstance.deleted_at.is_(None)
        & ModelInstance.distributed_servers.is_not(None)
        & (
            subordinate_json.like('%"subordinate_workers":[{%')
            | subordinate_json.like('%"subordinate_workers": [{%')
        )
        & or_(*worker_matches)
    )


async def _lock_scheduling_rows(session, model, cpu_worker_ids, vram_worker_ids=None):
    if not cpu_worker_ids and not vram_worker_ids:
        return await ModelInstance.all_by_field(
            session, 'model_id', model.id, for_update=True, refresh=True
        )

    # A locking read sees placements committed while we waited for the Worker
    # lock, even under repeatable read. Take the instance locks in one order.
    clauses = [ModelInstance.model_id == model.id]
    if cpu_worker_ids:
        clauses.append(
            (ModelInstance.role == RoleNameEnum.ROUTER.value)
            & (ModelInstance.cluster_id == model.cluster_id)
            & ModelInstance.worker_id.in_(sorted(cpu_worker_ids))
            & ModelInstance.deleted_at.is_(None)
        )
    if vram_worker_ids:
        clauses.append(
            (ModelInstance.cluster_id == model.cluster_id)
            & ModelInstance.worker_id.in_(sorted(vram_worker_ids))
            & ModelInstance.deleted_at.is_(None)
        )
        clauses.append(
            _subordinate_vram_owner_clause(model.cluster_id, vram_worker_ids)
        )
    statement = (
        select(ModelInstance)
        .where(or_(*clauses))
        .order_by(ModelInstance.id)
        .with_for_update()
        .execution_options(populate_existing=True, autoflush=False)
    )
    return (await session.exec(statement)).all()


def _cpu_reservations_fit(workers, requested, current, replaced):
    allocated = cpu_allocated_by_worker(
        row for row in current if row.id not in replaced
    )
    for worker_id, cpu in requested.items():
        total = worker_cpu_millicores(workers[worker_id])
        if total is None or allocated.get(worker_id, 0) + cpu > total:
            return False
    return True


def _reject_admission(reasons: Optional[List[str]], reason: str) -> None:
    if reasons is not None:
        reasons.append(reason)


async def _load_vram_reservations(
    session: AsyncSession,
    model: Model,
    workers: Mapping[int, Worker],
    worker_ids: Set[int],
) -> ResourceView:
    """Read the non-model reservations that bound VRAM on the locked Workers.

    Cache services reserve only host RAM, which limits VRAM solely on unified
    memory, so discrete-GPU Workers need no read.
    """
    unified = sorted(
        worker_id
        for worker_id in worker_ids
        if (status := workers[worker_id].status) is not None
        and status.memory is not None
        and status.memory.is_unified_memory
    )
    return await load_resource_view(
        session, [], cluster_id=model.cluster_id, worker_ids=unified
    )


async def _lock_scheduling_admission(  # noqa: C901
    session,
    model,
    expected,
    candidates,
    instances=None,
    holds=None,
    *,
    reasons=None,
):
    """Lock Workers before current-reading the complete instance cohort."""
    labels = {row.id: getattr(row, "name", None) or str(row.id) for row in expected}
    identities = {row.id: _scheduling_identity(row) for row in expected}
    discovery = (
        await ModelInstance.all_by_field(session, 'model_id', model.id, refresh=True)
        if instances is None
        else _model_cohort(instances, model.id)
    )
    discovery = list(discovery) + [
        row for row in expected if row.id not in {i.id for i in discovery}
    ]
    required = model_requires_managed_worker_binding(discovery, model.id)
    candidate_ids = _candidate_worker_ids(candidates.values())
    worker_ids = set(candidate_ids)
    if required:
        worker_ids |= _cohort_worker_ids(discovery)
    workers = await Worker.all_by_ids(
        session, worker_ids, for_update=True, refresh=True
    )
    indexed = {worker.id: worker for worker in workers}
    if reason := _describe_worker_admission_failure(
        worker_ids, indexed, model, required, candidate_ids
    ):
        _reject_admission(reasons, reason)
        await session.rollback()
        return None
    role_by_id = {row.id: row.role for row in expected}
    bound_ids = {
        row.id for row in expected if getattr(row, 'pd_revision_id', None) is not None
    }
    if reason := _describe_candidate_platform_failure(
        indexed, model, role_by_id, bound_ids, candidates
    ):
        _reject_admission(reasons, reason)
        await session.rollback()
        return None
    requested_cpu = {}
    for candidate in candidates.values():
        if cpu := getattr(
            getattr(candidate, 'computed_resource_claim', None), 'cpu_millicores', None
        ):
            wid = candidate.worker.id
            requested_cpu[wid] = requested_cpu.get(wid, 0) + cpu
    requested_vram = _collect_requested_vram(candidates)
    vram_worker_ids = {
        wid
        for wid in requested_vram
        if _worker_has_vram_capacity_info(indexed.get(wid))
    }
    locked = await _lock_scheduling_rows(
        session, model, set(requested_cpu), vram_worker_ids
    )
    current = _model_cohort(locked, model.id)
    if requested_cpu and not _cpu_reservations_fit(
        indexed, requested_cpu, locked, candidates
    ):
        _reject_admission(
            reasons, f"CPU reservation failed on workers {sorted(requested_cpu)}"
        )
        await session.rollback()
        return None
    if vram_worker_ids:
        # Read after the Worker locks so cache reservations committed since
        # candidate selection count against the shared memory they consume.
        reservations = await _load_vram_reservations(
            session, model, indexed, vram_worker_ids
        )
        if not _vram_reservations_fit(
            indexed,
            requested_vram,
            locked,
            candidates,
            resource_view=reservations,
            reasons=reasons,
        ):
            await session.rollback()
            return None
    required = model_requires_managed_worker_binding(current, model.id)
    rows = {row.id: row for row in current}
    if reason := _describe_post_lock_failure(
        model=model,
        required=required,
        current=current,
        worker_ids=worker_ids,
        indexed=indexed,
        candidate_ids=candidate_ids,
        identities=identities,
        rows=rows,
        labels=labels,
        candidates=candidates,
    ):
        _reject_admission(reasons, reason)
        await session.rollback()
        return None
    if bound_ids:
        # The Worker gate re-reads the deployment before launch; placing a
        # member it will refuse would hold its cards until the next reconcile.
        current_model = await Model.one_by_id(session, model.id, refresh=True)
        if current_model is None or any(
            not bound_member_may_launch(current_model, rows[identity])
            for identity in bound_ids
        ):
            _reject_admission(
                reasons, f"bound launch gate rejected model {model.id} placement"
            )
            await session.rollback()
            return None
    if holds is not None:
        reason = "what the scheduling policy withholds has changed"
        try:
            admitted = await asyncio.wait_for(
                holds.admit(session, rows, indexed), SCHEDULING_POLICY_TIMEOUT_SECONDS
            )
        except TimeoutError:
            admitted = False
            reason = "timed out confirming scheduling holds"
            logger.warning(
                "Timed out confirming scheduling holds for model %s", model.id
            )
        if not admitted:
            _reject_admission(reasons, reason)
            await session.rollback()
            holds.stale = True
            return None
    for candidate in candidates.values():
        candidate.worker = indexed[candidate.worker.id]
        for subordinate in candidate.subordinate_workers or []:
            worker = indexed[subordinate.worker_id]
            subordinate.worker_name, subordinate.worker_ip = worker.name, worker.ip
            subordinate.worker_ifname = worker.ifname
    return {identity: rows[identity] for identity in identities}


async def _lock_scheduling_instances(session, expected, *, reasons=None):
    """Fence every candidate against stop intent and ownership before any write."""
    labels = {row.id: getattr(row, "name", None) or str(row.id) for row in expected}
    identities = {row.id: _scheduling_identity(row) for row in expected}
    locked = []
    for identity in sorted(identities):
        current = await ModelInstance.one_by_id(
            session, identity, for_update=True, refresh=True
        )
        if reason := _check_locked_instance_state(
            identities[identity], current, labels[identity]
        ):
            _reject_admission(reasons, reason)
            await session.rollback()
            return None
        locked.append(current)
    return locked


def _log_validation_warnings(model, instance) -> None:
    result = getattr(instance, "scheduler_validation_result", None)
    if not result or not result.warnings:
        return
    collector = EventCollector(model, logger)
    for message in result.warnings:
        collector.add(
            EventLevelEnum.WARNING,
            "scheduler_validation",
            message,
            instance=instance.name,
            role=instance.role,
            worker=instance.worker_name,
        )


async def _validate_placements(
    session, model, instances, candidates, workers, backend_families
) -> Optional[str]:
    """Check only the winning placement before locking the allocation rows."""
    from gpustack.scheduler.evaluator import (
        _check_placed_vllm_local_kv_cache,
        _load_vllm_local_cache_runner_overrides,
    )

    by_role = {}
    check_cache = False
    for row in instances:
        candidate = candidates.get(row.id)
        if candidate is None:
            continue
        by_role.setdefault(row.role, []).append(candidate)
        effective = role_effective_model(model, row.role)
        cache = effective.extended_kv_cache
        if cache and cache.is_local():
            check_cache = True

    # Prefill owns both checks when placed as a group. During single-role
    # placement, check only the pairs the arriving instance participates in.
    pairing_roles = ("prefill",) if "prefill" in by_role else ("decode", "encoder")
    for role in pairing_roles:
        for candidate in by_role.get(role, []):
            if error := _validate_scheduled_pair(
                model, candidate, backend_families, role
            ):
                return error
    if check_cache:
        return await _check_placed_vllm_local_kv_cache(
            session=session,
            model=model,
            cluster_workers=workers,
            candidate=next(iter(candidates.values())) if not model.roles else None,
            candidates_by_role=by_role,
            backend_families=backend_families,
            runner_overrides=await _load_vllm_local_cache_runner_overrides(
                session, model, backend_families=backend_families
            ),
        )
    return None


def _validate_scheduled_pair(
    model, candidate, backend_families, role: str
) -> Optional[str]:
    """Recheck the bound launch parameters, including previously saved PD plans."""
    if not model.disaggregation:
        return None
    legacy_skip = skip_legacy_pairing(model)
    config = getattr(candidate, "pretrained_config", None)
    warnings = []
    try:
        validate_role_pairing(
            model,
            backend_families=backend_families,
            pretrained_config=config,
            skip_compatibility=legacy_skip,
            warnings=warnings,
            role=role,
        )
    except BadRequestException as exc:
        return exc.message
    if (
        role != RoleNameEnum.ENCODER
        and not legacy_skip
        and (message := hybrid_mtp_error(model, config))
    ):
        if not pair_validation(model).warn(message):
            return message
        warnings.append(message)
    if warnings:
        candidate.validation_warnings.extend(warnings)
    return None


def _placement_validation(
    model, model_instance, effective, candidate, backend_families
) -> EngineValidation:
    validation = EngineValidation.for_model(effective)
    for warning in getattr(candidate, "validation_warnings", []):
        validation.warn(warning)
    if validation.mode == "warn" and model_instance.role in (None, "prefill"):
        config = getattr(candidate, "pretrained_config", None)
        if config is not None and not is_image_or_video_model(effective):
            architectures = (
                get_vllm_override_architectures(
                    effective,
                    backend_family=get_backend_family(
                        model, backend_families, find_role(model, model_instance.role)
                    ),
                )
                or getattr(config, "architectures", None)
                or []
            )
            if issue := _architecture_issue(effective, architectures):
                validation.warn(issue)
    return validation


async def apply_candidate_to_instance(
    session: AsyncSession,
    model: Model,
    model_instance: ModelInstance,
    candidate: ModelInstanceScheduleCandidate,
    *,
    backend_families: Optional[Mapping[str, str]] = None,
    commit: bool = True,
    admission: Optional[Dict[int, ModelInstance]] = None,
    holds: Optional[ScheduleHolds] = None,
) -> bool:
    """Write a chosen candidate onto its instance row.

    Returns whether placement was accepted. A caller passing ``commit=False``
    must lock and validate the complete group before changing any member.

    Extracted verbatim from `_schedule_one` so the group path writes members
    the same way the single path writes one. The alternative was a second
    write-back that starts identical and drifts: this block sets ten fields,
    two of which (`distributed_servers.mode`, the shared-cache re-resolve)
    are conditional on things a reader of the group path would not think to
    check.
    """
    if admission is None:
        admission = await _lock_scheduling_admission(
            session,
            model,
            [model_instance],
            {model_instance.id: candidate},
            holds=holds,
        )
        if admission is None:
            return False
    if model_instance.id not in admission:
        return False
    model_instance = admission[model_instance.id]
    # Recovery retires a registered manifest before its allocation can change.
    if (
        model_instance.draining_since is not None
        or model_instance_legacy_stop(model_instance) is not None
        or get_model_instance_workloads(model_instance)
    ):
        return False
    model_instance.state = ModelInstanceStateEnum.SCHEDULED
    model_instance.state_message = ""
    if (
        model_instance.role == RoleNameEnum.ROUTER.value
        and model_instance.worker_id is not None
        and model_instance.worker_id != candidate.worker.id
    ):
        _advance_router_workload_generation(model_instance)
        model_instance.pid = None
        model_instance.port = None
        model_instance.ports = None
        model_instance.named_ports = None
        model_instance.router_peer_snapshot = None
        model_instance.model_config_snapshot = None
    model_instance.worker_id = candidate.worker.id
    model_instance.worker_name = candidate.worker.name
    model_instance.worker_ip = candidate.worker.ip
    model_instance.worker_advertise_address = candidate.worker.advertise_address
    model_instance.worker_ifname = candidate.worker.ifname
    model_instance.computed_resource_claim = _pinned_claim(
        model, candidate, model_instance
    )
    if holds is not None:
        model_instance.computed_resource_claim = holds.bind(
            candidate, model_instance.computed_resource_claim
        )
    model_instance.gpu_type = candidate.gpu_type
    model_instance.gpu_indexes = candidate.gpu_indexes
    model_instance.gpu_addresses = candidate.gpu_addresses
    rejection = router_cpu_rejection(model_instance)
    if rejection is not None and candidate.worker.id in rejection.worker_ids:
        # Placement fell back to a tried Worker after exhausting eligible ones.
        rejection = None
    model_instance.distributed_servers = DistributedServers(
        subordinate_workers=candidate.subordinate_workers,
        router_cpu_rejection=rejection,
        sglang_routing_plan=getattr(
            model_instance.distributed_servers, "sglang_routing_plan", None
        ),
        workloads=(
            model_instance.distributed_servers.workloads
            if model_instance.distributed_servers is not None
            else None
        ),
    )
    effective = role_effective_model(model, model_instance.role)
    if backend_families is None:
        backend_families = await load_model_backend_families(session, model)
    validation = _placement_validation(
        model, model_instance, effective, candidate, backend_families
    )
    if model_instance.role != 'router' and get_backend_family(
        model, backend_families, find_role(model, model_instance.role)
    ) in (
        BackendEnum.VLLM,
        BackendEnum.ASCEND_MINDIE,
        BackendEnum.SGLANG,
    ):
        model_instance.distributed_servers.mode = (
            DistributedServerCoordinateModeEnum.INITIALIZE_LATER
        )

    # Role-effective, not the Model's: attaching a cache to prefill alone is a
    # normal disaggregated configuration, and reading the deployment's value
    # would skip the re-resolve for exactly the member that asked for one.
    scheduled_cache = effective.extended_kv_cache
    if scheduled_cache and scheduled_cache.is_shared():
        # The assigned worker is known now; re-resolve the shared-cache
        # snapshot so worker-dependent injection (e.g. the client's own
        # local_hostname) binds to this instance's node.
        model_instance.cache_config = await resolve_instance_cache_config_safe(
            session,
            model,
            worker=candidate.worker,
            spans_workers=model_instance.spans_workers,
            role=model_instance.role,
            validation=validation,
        )

    validation.redact_warnings(model)
    model_instance.scheduler_validation_result = validation
    if commit:
        await ModelInstanceService(session).update(model_instance)
        _log_validation_warnings(model, model_instance)
    return True


async def omni_whole_card_width(
    model: Model, backend_family: Optional[str], *, cpu_only: bool
) -> Optional[int]:
    """Resolve a version's flat Omni width before building a whole-card selector."""
    if (
        cpu_only
        or backend_family != BackendEnum.VLLM
        or not is_whole_card_claim(model.gpu_type_selector)
        or not is_omni_model(model, backend_family=backend_family)
    ):
        return None

    placement = await omni_placement_model(model)
    if placement is model:
        return None

    # Only render with the version env. Resource policy stays on the model,
    # and a stage-local TP does not describe the width of the whole member.
    args = declared_omni_arguments(placement)
    if should_skip_auto_omni_tp(model, args):
        return None
    try:
        width, _, _ = parse_explicit_omni_parallelism(args)
    except ValueError as err:
        logger.warning(
            "Cannot size the Omni version command for %s, using model settings: %s",
            model.name,
            err,
        )
        return None
    return width


def _pinned_claim(
    model: Model,
    candidate: ModelInstanceScheduleCandidate,
    instance: ModelInstance,
) -> Optional[ComputedResourceClaim]:
    """The claim of a candidate, bound to the very GPUs in a resource pool.

    An index may come to mean another GPU before the Worker gets to load the
    model, and that one need not belong to the pool. One whose uuid is not known
    gets an empty one, which the Worker refuses to load the model onto.
    """
    claim = candidate.computed_resource_claim
    if model.resource_pool_id is None or claim is None:
        return claim
    status = candidate.worker.status
    devices = (status.gpu_devices or []) if status is not None else []
    uuids = {device.index: device.uuid for device in devices}
    return claim.model_copy(
        update={
            "gpu_uuids": {
                index: uuids.get(index) or "" for index in candidate.gpu_indexes or []
            },
            "pool_sleep": (
                True if POOL_SLEEP_ADAPTER in (instance.adapter_state or {}) else None
            ),
        }
    )


def _cards_per_member(model: Model, *, backend_family: Optional[str] = None) -> int:
    """How many whole cards one member of this deployment wants.

    Read off the engine's world size rather than `gpu_selector.gpus_per_replica`
    — on this path that field is `None`. `set_model_gpus_per_replica` returns
    early unless `gpu_selector.gpu_ids` is set, and manual card ids are
    mutually exclusive with `gpu_type_selector`, so it is never computed for an
    InstanceType claim. That is also why the admission check keyed on it never
    fires.
    """
    try:
        world_size = _backend_world_size(model, backend_family)
    except Exception as e:
        logger.warning(
            "Could not read the world size of %s from its backend parameters; "
            "assuming one card per member: %s",
            model.name,
            e,
        )
        return 1
    return max(int(world_size or 1), 1)


def build_candidate_selector(
    config: Config,
    model: Model,
    model_instances: List[ModelInstance],
    cpu_only: bool = False,
    ram_claim: Optional[int] = None,
    *,
    backend_family: Optional[str] = None,
    resource_view: ResourceView,
    managed_sglang: bool = False,
    sglang_local_tp_stages: LocalTPStages = "auto",
    families_by_owner: Optional[ScopedBackendFamilies] = None,
    cpu_millicores: Optional[int] = None,
    whole_card_width: Optional[int] = None,
) -> ScheduleCandidatesSelector:
    """Which resource-fit selector answers "does one more member fit here".

    Extracted from `find_candidate` so the group scheduler's capacity count can
    ask the *same* question the placement path asks. `count_offer_slots` works
    by running a selector repeatedly against a growing instance list, and a
    second, separately-chosen selector would let the count and the placement
    disagree about the same worker — which is the one defect a capacity number
    must not have, because the disagreement surfaces as a group admitted into a
    domain that then cannot take it.

    `model` is expected to be role-projected already (`role_effective_model`):
    every branch here reads Model-level fields and none of them knows about
    roles.

    The CPU and RAM requests are resolved before projection because `resources`
    belongs to the role. Only the `cpu_only` branch uses them.
    """
    family = require_backend_family(get_backend(model), backend_family)
    if cpu_only:
        # Ahead of every backend branch, because the backend a router inherits
        # is the group's engine and every one of those selectors sizes the
        # model's weights. The router never loads them; asking for their VRAM
        # is what leaves it unschedulable on a host whose cards its own peers
        # have just filled.
        return CustomBackendResourceFitSelector(
            config,
            model,
            model_instances,
            cpu_only=True,
            ram_claim=ram_claim,
            cpu_millicores=cpu_millicores,
            resource_view=resource_view,
            backend_family=family,
            families_by_owner=families_by_owner,
        )
    if model.gpu_type_selector:
        # Whole cards and slices are two different questions on the same field.
        # A slice is a fraction of a card the node's device plugin picks, so
        # "one per worker" is a real limit there; whole cards have no such
        # difficulty and the operator hands out several at once. Branching here
        # rather than inside the selector keeps the slicing path byte-for-byte
        # unchanged — see policies/.../instance_type_whole_card_selector.py.
        if is_whole_card_claim(model.gpu_type_selector):
            return InstanceTypeWholeCardSelector(
                config,
                model,
                model_instances,
                cards_per_member=whole_card_width
                or _cards_per_member(model, backend_family=family),
                resource_view=resource_view,
                backend_family=family,
                families_by_owner=families_by_owner,
            )
        return VGPUResourceFitSelector(
            config,
            model,
            model_instances,
            resource_view=resource_view,
            backend_family=family,
            families_by_owner=families_by_owner,
        )
    if is_gguf_model(model):
        return GGUFResourceFitSelector(
            model,
            model_instances,
            config.cache_dir,
            resource_view=resource_view,
            backend_family=family,
            families_by_owner=families_by_owner,
        )
    if model.backend == BackendEnum.ASCEND_MINDIE:
        return AscendMindIEResourceFitSelector(
            config,
            model,
            model_instances,
            resource_view=resource_view,
            backend_family=family,
            families_by_owner=families_by_owner,
        )
    if family == BackendEnum.VLLM and is_omni_model(model, backend_family=family):
        return VLLMOmniResourceFitSelector(
            config,
            model,
            model_instances,
            resource_view=resource_view,
            backend_family=family,
            families_by_owner=families_by_owner,
        )
    if family == BackendEnum.VLLM:
        return VLLMResourceFitSelector(
            config,
            model,
            model_instances,
            resource_view=resource_view,
            backend_family=family,
            families_by_owner=families_by_owner,
        )
    if family == BackendEnum.SGLANG:
        return SGLangResourceFitSelector(
            config,
            model,
            model_instances,
            resource_view=resource_view,
            managed_sglang=managed_sglang,
            local_tp_stages=sglang_local_tp_stages,
            backend_family=family,
            families_by_owner=families_by_owner,
        )
    return CustomBackendResourceFitSelector(
        config,
        model,
        model_instances,
        resource_view=resource_view,
        backend_family=family,
        families_by_owner=families_by_owner,
    )


def _pairing_affinity_max_score(
    configured: float, rest: Sequence[ScheduleCandidatesScorer]
) -> float:
    """What one opposite-role sibling has to be worth, on THIS chain.

    **Derived, because no constant stays true.** `CandidateScoreChain` sums,
    and `PairingAffinityScorer` deliberately pays a full `max_score` per
    sibling rather than normalising (see its own note), so "affinity first,
    capacity and topology only among equals" holds exactly while one sibling
    outweighs everything the rest of the chain can add. The configured 200 was
    chosen when the rest was `PlacementScorer` (100) plus the file-locality
    tiebreaker (5); `TopologyProximityScorer` then joined with a ceiling of
    150 x 3 = 450 on the built-in zone/rack/host chain, and 100 + 5 + 450 = 555
    quietly outranked it -- a scale-out went to the empty host in the group's
    own rack instead of to the host already holding two decodes. Writing a
    bigger number down would only postpone the next replay of that.

    Summed over `rest` -- the scorers actually appended, not the ones that
    could exist. `ModelFileLocalityScorer` is skipped when its weight is 0 and
    `TopologyProximityScorer` when the cluster declares no topology, and a
    chain that short should not have its affinity weight inflated on account of
    scorers that are not on it.

    The configured value is a floor, so raising
    `GPUSTACK_SCHEDULER_PAIRING_AFFINITY_MAX_SCORE` still raises it. 0 is not a
    floor but the documented off switch -- the scorer returns candidates
    untouched at `max_score <= 0` -- so it is handed back unchanged.
    """
    if configured <= 0:
        return configured
    return max(configured, sum(scorer.score_ceiling for scorer in rest) + 1)


def _group_scorer(
    group_id: Optional[str],
    role: Optional[str],
    cpu_only: bool,
    model_instances: List[ModelInstance],
    rest: Sequence[ScheduleCandidatesScorer] = (),
) -> Optional[ScheduleCandidatesScorer]:
    """The one extra scorer a group member gets, or None for everything else.

    **The whole PD placement policy on the per-instance path lives behind
    this single `group_id` check.** A model without `roles` has no `group_id`
    on any of its instances, so it returns None and the scoring chain is
    byte-for-byte what it was — which is the argument that none of this needs
    a compatibility case for existing deployments.

    Which scorer follows from which member this is, and the two are exclusive:

    - **The accelerator-free member** — the router today. It is deliberately
      outside the gang (`schedule_group` excludes it), and that left it
      outside everything: placed across the whole cluster, possibly a rack
      away from the members whose every token it forwards.
    - **A weight-holding member**, which on this path can only be a scale-out.
      Forming a group never reaches here — the solver places all of them at
      once — so a prefill or decode arriving alone means the group is already
      running and this is one more replica of one role. The solver cannot help
      with that, because it may not move what is already placed.

    `rest` is the chain this scorer is about to join, and only the pairing
    branch reads it -- the two branches being exclusive is also why the group
    locality weight never enters the sum that sizes pairing.
    """
    if not group_id:
        return None
    if cpu_only:
        # The router. `TopologyProximityScorer` already pulls it toward the
        # members it forwards for, and does it by the declared tree rather than
        # by host identity, so a second same-host bonus here would only restate
        # the tightest rung of an answer the chain already has.
        return None
    return PairingAffinityScorer(
        group_id,
        role,
        model_instances,
        max_score=_pairing_affinity_max_score(
            envs.SCHEDULER_PAIRING_AFFINITY_MAX_SCORE, rest
        ),
    )


async def _group_topology(
    session: AsyncSession,
    model: Model,
    group_id: Optional[str],
    workers: List[Worker],
) -> Optional[TopologyView]:
    """The cluster's tree, read only when a group member is being placed.

    Gated on `group_id` because that is the only thing the tree is used for
    here, and it is None for every deployment without roles -- so the read this
    costs is never paid by the models that were being scheduled before any of
    this existed. The worker list is the caller's, already in hand; only the
    cluster row is fetched.
    """
    if not group_id or not model.roles:
        return None
    try:
        cluster = await Cluster.one_by_id(session, model.cluster_id)
        return build_view(
            getattr(cluster, "topology", None),
            [w for w in workers if w.cluster_id == model.cluster_id],
        )
    except Exception as e:
        # A tree that cannot be read is not a floor of zero and not a distance
        # of infinity. Placing without it is the answer this path gave before
        # either policy existed, and the outcome is still reported by
        # `_gather_unmet`.
        logger.warning("Could not read the topology for model %s: %s", model.name, e)
        return None


def _gather_floor(
    model: Model,
    group_id: Optional[str],
    model_instances: List[ModelInstance],
    view: Optional[TopologyView],
    anchors: List[str],
) -> Optional[GatherFloorFilter]:
    """The floor filter for this member, or None when no floor was asked for.

    `PreferGather` gets none: it is a target, not a floor -- it is allowed to
    end up looser and says so on the model afterwards. Filtering for it would
    turn "aim for this" into "refuse below this", which is the other option and
    the one the operator did not pick.
    """
    if view is None:
        return None
    gather = getattr(model, "gather", None)
    if getattr(gather, "strategy", None) != GatherStrategyEnum.MUST_GATHER:
        return None
    return GatherFloorFilter(
        layer=getattr(gather, "layer", None),
        group_id=group_id,
        model_instances=model_instances,
        view=view,
        weight_bearing=anchors,
    )


class SGLangLaunchUnavailable(ConnectionError):
    """A sanitized diagnostic for a failed SGLang backend lookup."""

    def __init__(self) -> None:
        super().__init__("Could not resolve the SGLang backend launch configuration.")


def _sglang_local_tp_pool(
    model: Union[Model, ModelSpec], stages: int
) -> Union[Model, ModelSpec]:
    """Project a whole, equally split manual pool for one pipeline replica."""
    selector = model.gpu_selector
    if (
        not selector
        or not selector.gpu_ids
        or selector.gpus_per_replica
        or (model.replicas or 1) != 1
        or should_skip_gpu_count_check(model, backend_family=BackendEnum.SGLANG)
    ):
        return model
    groups = group_gpu_ids_by_worker(selector.gpu_ids)
    if len(groups) != stages or len({len(ids) for ids in groups.values()}) != 1:
        return model
    # Whole local TP groups can use a non-power-of-two stage count.
    sized = selector.model_copy(update={"gpus_per_replica": len(selector.gpu_ids)})
    return model.model_copy(update={"gpu_selector": sized})


def _project_sglang_diffusion_placement(
    model: Union[Model, ModelSpec],
    argv: List[str],
    backend_parameters: List[str],
    *,
    for_selection: bool,
) -> Union[Model, ModelSpec]:
    """Project SGLang diffusion launch width onto a scheduling view."""
    width, strategy = sglang_diffusion_width(argv, backend_parameters)
    if width is None or strategy is None:
        return model
    param_width, param_strategy = sglang_diffusion_width((), backend_parameters)
    if (param_width, param_strategy) == (width, strategy):
        projected = model
    else:
        projected = model.model_copy(
            update={
                "backend_parameters": [f"--{strategy}={width}", *backend_parameters]
            }
        )
    selector = model.gpu_selector
    if (
        for_selection
        and selector
        and selector.gpu_ids
        and not selector.gpus_per_replica
        and width <= len(selector.gpu_ids)
    ):
        sized = selector.model_copy(update={"gpus_per_replica": width})
        projected = projected.model_copy(update={"gpu_selector": sized})
    return projected


async def _sglang_placement_command(
    session, model, role, for_selection
) -> Tuple[Union[Model, ModelSpec], List[str], Optional[int]]:
    """Resolve launch order once for sizing, memory estimation and port demand."""
    from gpustack.scheduler.evaluator import sglang_launch_template

    template = await sglang_launch_template(session, model, role)
    if not template.resolvable:
        raise SGLangLaunchUnavailable()
    entrypoint = template.entrypoint_args
    if role is None and for_selection and not is_image_or_video_model(model):
        model, command_args = template.sglang_view(model)
    else:
        command_args = sglang_run_command_args(
            template.run_command, template.render_env
        )
    argv = [*entrypoint, *command_args]
    if role is not None:
        model = model.model_copy()
        model._sglang_pd_launch = SGLangPDLaunch(
            [*argv, *flatten_to_argv(model.backend_parameters)], template.effective_env
        )
    stages = get_local_tp_stages(
        model, command_args=command_args, entrypoint_args=entrypoint
    )
    return model, argv, stages


async def _sglang_placement_model(
    session: Optional[AsyncSession],
    model: Union[Model, ModelSpec],
    family: str,
    role: Optional[str] = None,
    *,
    for_selection: bool = False,
) -> Tuple[Union[Model, ModelSpec], Optional[int]]:
    """Resolve static placement and Worker-local TP stages from one command."""
    if (
        family != BackendEnum.SGLANG
        or (role is not None and is_image_or_video_model(model))
        or is_gguf_model(model)
    ):
        return model, None
    if role is None and model.roles:
        return model, None
    if role_takes_no_accelerator(model, role):
        return model, None
    model, argv, stages = await _sglang_placement_command(
        session, model, role, for_selection
    )
    overrides = model.backend_parameters or []
    if is_image_or_video_model(model):
        return (
            _project_sglang_diffusion_placement(
                model, argv, overrides, for_selection=for_selection
            ),
            None,
        )
    if stages is not None:
        model = _sglang_local_tp_pool(model, stages)

    projected, inherited = project_sglang_command(
        model, argv, for_selection=for_selection, role=role
    )
    if not inherited:
        return projected, stages
    selector = model.gpu_selector
    if (
        for_selection
        and selector
        and selector.gpu_ids
        and not selector.gpus_per_replica
    ):
        # Metadata checks may have been skipped. Keep the inferred width local
        # to selection and never shrink an unclassified diffusion allocation.
        if not model.categories and (
            find_last_parameter(argv, ["num-gpus"], tokenized=True)
            or find_last_parameter(overrides, ["num-gpus"])
        ):
            return projected, None
        width = model_gpus_per_replica(projected, backend_family=family)
        sized = selector.model_copy(update={"gpus_per_replica": width})
        projected = projected.model_copy(update={"gpu_selector": sized})
    return projected, None


async def _placement_models(
    session: Optional[AsyncSession],
    model: Union[Model, ModelSpec],
    family: str,
    role: Optional[str],
    instance: Optional[ModelInstance] = None,
) -> Tuple[
    Union[Model, ModelSpec], Optional[Union[Model, ModelSpec]], Optional[int], List[str]
]:
    """Resolve the launch model and any selector-only projection before placement."""
    from gpustack.scheduler.evaluator import vllm_version_placement_model

    try:
        launch = await vllm_version_placement_model(session, model, family, role)
    except ValueError as exc:
        # Invalid command flags are a placement refusal. A catalog lookup
        # failure still propagates as VLLMBackendUnavailable for retry.
        return model, None, None, [str(exc)]
    selector, stages, errors = await _sglang_selector_model(
        session, launch, family, role
    )
    if selector is None or family != BackendEnum.SGLANG:
        return launch, selector, stages, errors
    if role is not None:
        # Port admission needs the original argv, without selector-only options.
        launch = launch.model_copy()
        launch._sglang_pd_launch = bound_sglang_pd_launch(selector)
        return launch, selector, stages, errors
    plan = bound_sglang_routing_plan(selector)
    if instance is not None and not is_image_or_video_model(launch):
        # A catalog edit can change the command without changing the model.
        # Never price a different layout from the one the Worker will receive.
        selected = getattr(instance.distributed_servers, "sglang_routing_plan", None)
        plan = plan or sglang_routing_plan(launch, backend_family=family)
        if selected is not None and selected != plan:
            return (
                launch,
                None,
                None,
                ["SGLang routing changed after replica creation. Use Restart Model."],
            )
        if selected is not None:
            plan = selected
        elif get_model_instance_workloads(instance) is None:
            plan = plan.model_copy(update={"router": None})
    if plan:
        launch = launch.model_copy()
        launch._sglang_routing_plan = plan
    return launch, selector, stages, errors


async def _sglang_selector_model(
    session: Optional[AsyncSession],
    model: Union[Model, ModelSpec],
    family: str,
    role: Optional[str],
) -> Tuple[Optional[Union[Model, ModelSpec]], Optional[int], List[str]]:
    """Report launch configuration failures as placement refusals before selection."""
    try:
        projected, stages = await _sglang_placement_model(
            session, model, family, role, for_selection=True
        )
        return projected, stages, []
    except SGLangLaunchUnavailable as exc:
        # A preview caches placement refusals. Only live instances can retry
        # an ordinary refusal on the next scheduling cycle.
        if isinstance(model, ModelSpec):
            raise
        return None, None, [str(exc)]
    except IncompatibleLocalTP as exc:
        return None, None, [str(exc)]
    except Exception as exc:
        message = f"Failed to resolve the SGLang backend launch configuration: {exc}"
        return None, None, [message]


async def set_sglang_manual_width(
    session: Optional[AsyncSession],
    model: Union[Model, ModelSpec],
    backend_families: Optional[Mapping[str, str]],
    *,
    before_metadata: bool = False,
) -> Optional[bool]:
    """Return whether the width changed, or None to defer until classification."""
    selector = model.gpu_selector
    if not selector or not selector.gpu_ids or selector.gpus_per_replica:
        return False
    family = get_backend_family(model, backend_families)
    try:
        projected, _ = await _sglang_placement_model(session, model, family)
    except IncompatibleLocalTP:
        # Classification can still select diffusion. Report text launch
        # incompatibilities at candidate selection, not during pool defaulting.
        return None
    if projected is model:
        return False
    if before_metadata and not model.categories:
        # Diffusion launches use --num-gpus independently of text parallelism.
        return None
    width = model_gpus_per_replica(projected, backend_family=family)
    if is_image_or_video_model(model) and width and width > len(selector.gpu_ids):
        return False
    model.gpu_selector = selector.model_copy(update={"gpus_per_replica": width})
    return True


def _instance_scheduling_model(
    model: Model,
    instance: Optional[ModelInstance],
    *,
    backend_family: Optional[str] = None,
) -> Model:
    """Keep placement checks aligned with the instance's persisted launcher."""
    family = require_backend_family(get_backend(model), backend_family)
    if instance is None or family != BackendEnum.VLLM:
        return model
    if (
        not manual_dp_enabled(model.env)
        and vllm_lb_mode(model.backend_parameters) == 'internal'
    ):
        return model
    # Only the scheduling view changes; the desired env applies to replacements.
    return model.model_copy(
        update={
            'env': {
                **(model.env or {}),
                'GPUSTACK_MANUAL_DP': (
                    '0' if get_model_instance_workloads(instance) is not None else '1'
                ),
            }
        }
    )


def _snapshot_container_resources(
    model: Union[Model, ModelSpec],
    role: Optional[str],
    candidate: Optional[ModelInstanceScheduleCandidate],
) -> None:
    """Keep standalone container requirements with their scheduled allocation."""
    if candidate is None or role is not None or model.roles:
        return
    non_model = role_takes_no_accelerator(model, role)
    declared = role_container_resources(model, role) if non_model else None
    candidate.computed_resource_claim = candidate.computed_resource_claim.model_copy(
        update={
            "non_model_workload": non_model,
            "cpu": declared.cpu if declared else None,
            "gpu_type_selector": (
                model.gpu_type_selector.model_copy(deep=True)
                if model.gpu_type_selector is not None
                else None
            ),
        }
    )


def _prefer_cpu_retry_candidates(
    candidates: List[ModelInstanceScheduleCandidate], instance: Optional[ModelInstance]
) -> List[ModelInstanceScheduleCandidate]:
    rejection = router_cpu_rejection(instance)
    if rejection is None:
        return candidates
    tried = set(rejection.worker_ids)
    return [c for c in candidates if c.worker.id not in tried] or candidates


_RUNNER_IMAGE_TEMPLATE = "{{runner_image}}"


def _unbound_router_image(model, role) -> Optional[str]:
    """Return the recipe Router image for an unbound model, if known."""
    if role.backend and role.backend.casefold() == "mindie-motor":
        from gpustack.utils.motor_kv_conductor import MOTOR_IMAGE

        return MOTOR_IMAGE
    mode = pd_mode_for_model(model)
    if mode is None:
        return None
    if getattr(model, "_frozen_pd_mode", None) is None and role.backend:
        from gpustack.server.pd.mode_catalog import load_pd_mode_catalog

        topology = "epd" if find_role(model, RoleNameEnum.ENCODER) is not None else "pd"
        for recipe in load_pd_mode_catalog().recipes.get(mode.name, ()):
            if (
                recipe.topology == topology
                and recipe.router.casefold() == role.backend.casefold()
            ):
                router = recipe.mode_spec.router
                return router.image if router is not None else None
    return mode.router.image if mode.router is not None else None


def router_image_is_standalone(model) -> bool:
    """Whether the Router's image is independent of its Worker's accelerator.

    An embedded Router launches the engine's Runner image: a bound plan
    records it with `image_source == "engine"`, and an unbound recipe names it
    `{{runner_image}}`, which the Worker resolves from its own GPU vendor and
    runtime. Such a Router needs a Worker the engine filters accept, even
    though it claims no card. Every other Router image is CPU-only or named
    explicitly, and only its platform constrains placement.
    """
    role = find_role(model, RoleNameEnum.ROUTER)
    if role is None:
        return False
    frozen = getattr(model, "_frozen_pd_router", None)
    if frozen is not None:
        return frozen.image_source not in (None, "engine")
    if role.image_name or role.backend == BackendEnum.CUSTOM:
        return True
    image = _unbound_router_image(model, role)
    return bool(image) and _RUNNER_IMAGE_TEMPLATE not in image


def placement_worker_filters(
    model,
    role,
    require_managed_worker: bool = False,
    *,
    backend_family: Optional[str] = None,
    cpu_only: bool = False,
):
    """Use the appropriate worker filters for live placement and estimates."""
    family = (
        backend_family
        if backend_family is not None
        else (
            get_backend(model)
            if role in (RoleNameEnum.ROUTER, RoleNameEnum.KV_CONDUCTOR)
            else None
        )
    )
    gpu_selector = getattr(model, "gpu_selector", None)
    common = [
        LabelMatchingFilter(model, backend_family=family),
        StatusFilter(
            model,
            require_managed_worker,
            require_non_model_workload_support=role is None and cpu_only,
        ),
        ReportedStatusFilter(
            gpu_selector.gpu_ids if gpu_selector and not cpu_only else None
        ),
    ]
    if role == RoleNameEnum.KV_CONDUCTOR:
        return [ClusterFilter(model), *common]
    router = find_role(model, role) if role == RoleNameEnum.ROUTER else None
    if router is not None and not router_image_is_standalone(model):
        # The embedded Runner image is the engine's, so the engine's
        # accelerator and local-path requirements apply as well.
        return [
            ClusterFilter(model),
            *common,
            BackendFrameworkFilter(model),
            LocalPathFilter(model),
            PDModeRuntimeFilter(model),
        ]
    if router is not None:
        from gpustack.utils.pd_router_launch import standalone_router_model_files

        filters = [
            ClusterFilter(model),
            *common,
            BackendFrameworkFilter(model, accelerator_free=True),
        ]
        if standalone_router_model_files(model, role) == "tokenizer":
            filters.append(LocalPathFilter(model, require_local_path=True))
        return filters
    framework = BackendFrameworkFilter(model)
    filters = [
        ClusterFilter(model),
        GPUMatchingFilter(model),
        *common,
        GPUSchedulabilityFilter(model, cpu_only=cpu_only),
        framework,
        LocalPathFilter(model, require_local_path=True),
        PDModeRuntimeFilter(model),
    ]
    cache = getattr(model, "extended_kv_cache", None)
    if (
        not cpu_only
        and cache
        and cache.is_local()
        and (family or get_backend(model)) == BackendEnum.VLLM
    ):
        from gpustack.scheduler.evaluator import VLLMLocalCacheFilter

        filters.append(VLLMLocalCacheFilter(model, framework))
    return filters


_GPU_MEMORY_BAND_TOLERANCE = 0.9


def _worker_gpu_memory_totals(
    worker: Optional[Worker], gpu_type: Optional[str] = None
) -> Dict[int, int]:
    """Map GPU index to positive total VRAM in bytes for a Worker."""
    devices = (getattr(worker, "status", None) and worker.status.gpu_devices) or []
    return {
        gpu.index: gpu.memory.total
        for gpu in devices
        if getattr(gpu, "index", None) is not None
        and getattr(gpu, "memory", None)
        and getattr(gpu.memory, "total", None)
        and (not gpu_type or getattr(gpu, "type", None) == gpu_type)
    }


def _worker_all_gpu_memory_totals(worker: Optional[Worker]) -> List[int]:
    """Return positive per-GPU VRAM totals reported by a Worker."""
    devices = (getattr(worker, "status", None) and worker.status.gpu_devices) or []
    return [
        gpu.memory.total
        for gpu in devices
        if getattr(gpu, "memory", None) and getattr(gpu.memory, "total", None)
    ]


def _assigned_gpu_memory_sizes(
    worker: Optional[Worker],
    gpu_indexes: Optional[Sequence[int]],
    gpu_type: Optional[str] = None,
) -> List[int]:
    """Resolve total VRAM of the GPUs bound to or selected for a placement."""
    if worker is None:
        return []
    totals = _worker_gpu_memory_totals(worker, gpu_type=gpu_type)
    if gpu_indexes:
        selected = [totals[idx] for idx in gpu_indexes if idx in totals]
        if selected:
            return selected
    devices = (getattr(worker, "status", None) and worker.status.gpu_devices) or []
    candidate_sizes = [
        gpu.memory.total
        for gpu in devices
        if getattr(gpu, "memory", None)
        and getattr(gpu.memory, "total", None)
        and (not gpu_type or getattr(gpu, "type", None) == gpu_type)
    ]
    if len(_band_gpu_memory_sizes(candidate_sizes)) == 1:
        return candidate_sizes
    return []


def _band_gpu_memory_sizes(
    sizes: Sequence[int], tolerance: float = _GPU_MEMORY_BAND_TOLERANCE
) -> List[Tuple[int, int]]:
    """Group positive GPU VRAM totals into (min, max) tolerance bands."""
    ordered = sorted(size for size in sizes if size > 0)
    if not ordered:
        return []
    bands: List[Tuple[int, int]] = []
    band_min = band_max = ordered[0]
    for size in ordered[1:]:
        if band_min < size * tolerance:
            bands.append((band_min, band_max))
            band_min = band_max = size
        else:
            band_max = size
    bands.append((band_min, band_max))
    return bands


def _sizes_match_gpu_memory_bands(
    sizes: Sequence[int],
    bands: Sequence[Tuple[int, int]],
    tolerance: float = _GPU_MEMORY_BAND_TOLERANCE,
) -> bool:
    """Return True when all positive sizes fit within at least one placed band."""
    positive = [size for size in sizes if size > 0]
    if not positive:
        return False
    cmin, cmax = min(positive), max(positive)
    return any(min(bmin, cmin) >= max(bmax, cmax) * tolerance for bmin, bmax in bands)


def _pd_role_placed_gpu_memory_bands(
    model: Union[Model, ModelSpec],
    role: Optional[str],
    group_id: Optional[str],
    cpu_only: bool,
    all_workers: Sequence[Worker],
    model_instances: Sequence[ModelInstance],
) -> List[Tuple[int, int]]:
    """Compute GPU memory size bands from already-placed PD siblings of the role."""
    if (
        not getattr(model, "roles", None)
        or group_id is None
        or role is None
        or cpu_only
    ):
        return []
    model_id = getattr(model, "id", None)
    workers_by_id = {w.id: w for w in all_workers if getattr(w, "id", None) is not None}
    sizes: List[int] = []
    for mi in model_instances:
        if (
            getattr(mi, "group_id", None) != group_id
            or getattr(mi, "role", None) != role
            or getattr(mi, "worker_id", None) is None
            or (model_id is not None and getattr(mi, "model_id", None) != model_id)
        ):
            continue
        sizes.extend(
            _assigned_gpu_memory_sizes(
                workers_by_id.get(mi.worker_id),
                getattr(mi, "gpu_indexes", None),
                getattr(mi, "gpu_type", None),
            )
        )
        subs = (
            mi.distributed_servers.subordinate_workers
            if getattr(mi, "distributed_servers", None)
            else None
        )
        for sw in subs or []:
            sizes.extend(
                _assigned_gpu_memory_sizes(
                    workers_by_id.get(sw.worker_id),
                    getattr(sw, "gpu_indexes", None),
                    getattr(sw, "gpu_type", None) or getattr(mi, "gpu_type", None),
                )
            )
    return _band_gpu_memory_sizes(sizes)


def _filter_pd_role_gpu_memory_homogeneity(
    model: Union[Model, ModelSpec],
    role: Optional[str],
    group_id: Optional[str],
    cpu_only: bool,
    workers: List[Worker],
    all_workers: Sequence[Worker],
    model_instances: Sequence[ModelInstance],
) -> Tuple[List[Worker], List[Tuple[int, int]], List[str]]:
    """Keep single-instance PD role scaling in the placed siblings' GPU memory band."""
    placed_bands = _pd_role_placed_gpu_memory_bands(
        model, role, group_id, cpu_only, all_workers, model_instances
    )
    if not placed_bands or not workers:
        return workers, [], []
    kept = [
        worker
        for worker in workers
        if any(
            _sizes_match_gpu_memory_bands((total,), placed_bands)
            for total in _worker_all_gpu_memory_totals(worker)
        )
    ]
    if len(kept) < len(workers):
        return (
            kept,
            placed_bands,
            [
                f"Matched {len(kept)} of {len(workers)} workers by GPU memory size "
                f"for PD role '{role}'."
            ],
        )
    return kept, placed_bands, []


def _narrow_workers_for_gpu_memory_bands(
    workers: List[Worker],
    placed_bands: Sequence[Tuple[int, int]],
) -> List[Worker]:
    """Restrict mixed-card Workers' visible GPUs to devices in the placed band."""
    if not placed_bands:
        return workers
    narrowed: List[Worker] = []
    for worker in workers:
        devices = (getattr(worker, "status", None) and worker.status.gpu_devices) or []
        if not devices:
            narrowed.append(worker)
            continue
        matched = [
            gpu
            for gpu in devices
            if getattr(gpu, "memory", None)
            and getattr(gpu.memory, "total", None)
            and _sizes_match_gpu_memory_bands((gpu.memory.total,), placed_bands)
        ]
        if len(matched) == len(devices):
            narrowed.append(worker)
        elif matched:
            narrowed.append(copy_worker_with_gpu_devices(worker, matched))
    return narrowed


def _candidate_gpu_memory_sizes(
    candidate: ModelInstanceScheduleCandidate,
    workers_by_id: Mapping[int, Worker],
) -> List[int]:
    eligible_by_worker = (
        getattr(candidate, "eligible_gpu_indexes_by_worker", None) or {}
    )
    worker_id = getattr(getattr(candidate, "worker", None), "id", None)
    sizes = _assigned_gpu_memory_sizes(
        workers_by_id.get(worker_id, getattr(candidate, "worker", None)),
        getattr(candidate, "gpu_indexes", None) or eligible_by_worker.get(worker_id),
        getattr(candidate, "gpu_type", None),
    )
    for sw in getattr(candidate, "subordinate_workers", None) or []:
        sizes.extend(
            _assigned_gpu_memory_sizes(
                workers_by_id.get(sw.worker_id),
                getattr(sw, "gpu_indexes", None)
                or eligible_by_worker.get(sw.worker_id),
                getattr(sw, "gpu_type", None) or getattr(candidate, "gpu_type", None),
            )
        )
    return sizes


def _filter_candidates_by_gpu_memory_bands(
    candidates: List[ModelInstanceScheduleCandidate],
    placed_bands: Sequence[Tuple[int, int]],
    all_workers: Sequence[Worker],
    role: Optional[str],
) -> Tuple[List[ModelInstanceScheduleCandidate], List[str]]:
    """Restore full Worker objects on candidates and enforce placed VRAM bands."""
    if not candidates:
        return candidates, []
    workers_by_id = {w.id: w for w in all_workers if getattr(w, "id", None) is not None}
    kept: List[ModelInstanceScheduleCandidate] = []
    for candidate in candidates:
        worker = getattr(candidate, "worker", None)
        if worker is not None and getattr(worker, "id", None) in workers_by_id:
            candidate.worker = workers_by_id[worker.id]
        if not placed_bands:
            kept.append(candidate)
            continue
        sizes = _candidate_gpu_memory_sizes(candidate, workers_by_id)
        if _sizes_match_gpu_memory_bands(sizes, placed_bands):
            kept.append(candidate)
    if not kept:
        return [], [
            f"No candidate GPUs matched the GPU memory size band for PD role '{role}'."
        ]
    return kept, []


def _sample_unscoped_workers(
    model: Union[Model, ModelSpec],
    workers: List[Worker],
    model_instances: Sequence[ModelInstance],
    sample_size: int = _UNSCOPED_CANDIDATE_SAMPLE_SIZE,
    ready_file_worker_ids: Optional[Set[int]] = None,
) -> List[Worker]:
    """Pre-rank workers according to placement strategy, allocated resources,
    and READY model file locality for fast-path selection on large fleets."""
    sampled, _ = _rank_unscoped_items(
        model,
        workers,
        model_instances,
        key_worker_id=lambda w: getattr(w, "id", 0) or 0,
        key_gpu_count=lambda w: len(
            getattr(getattr(w, "status", None), "gpu_devices", None) or ()
        ),
        sample_size=sample_size,
        ready_file_worker_ids=ready_file_worker_ids,
    )
    return sampled


async def _select_candidates_for_fleet(
    session: AsyncSession,
    candidates_selector: ScheduleCandidatesSelector,
    model: Union[Model, ModelSpec],
    workers: List[Worker],
    model_instances: Sequence[ModelInstance],
    managed_sglang: bool,
    messages: List[str],
    *,
    allow_overcommit: bool,
    placed_bands: Sequence[Tuple[int, int]],
    all_workers: Sequence[Worker],
    role: Optional[str],
    topology: Any,
    proximity: Any,
    exclude_instance_id: Optional[int],
    backend_family: Optional[str],
    retiring_by_worker: Optional[Mapping[int, Set[int]]],
    cpu_only: bool = False,
    allow_unscoped_sample: bool = True,
    defer_port_filter_out: Optional[List[bool]] = None,
) -> Optional[List[ModelInstanceScheduleCandidate]]:
    from gpustack.scheduler import port_budget

    async def _run_pass(
        fleet: List[Worker],
        target_messages: List[str],
        *,
        skip_port_filter: bool = False,
    ) -> Optional[List[ModelInstanceScheduleCandidate]]:
        candidates = await _select_candidates(
            candidates_selector,
            fleet,
            managed_sglang,
            target_messages,
            allow_overcommit=allow_overcommit,
            placed_bands=placed_bands,
            all_workers=all_workers,
            role=role,
        )
        if candidates is None:
            return None
        if proximity is not None:
            # Before scoring, and by removal rather than by weight: "do not split
            # this member across machines more than it has to be" is the FIRST key
            # of the ordering, and a summing chain cannot hold two strict
            # priorities. `PairingAffinityScorer` already claims the other one and
            # is unbounded (`max_score` per opposite sibling), so two siblings
            # outweigh the split penalty and buy a member spread over two machines
            # -- trading an all-reduce that runs once per layer per token for a KV
            # transfer that runs once per request.
            #
            # A no-op unless the question actually arises: no topology, no group,
            # or -- the ordinary case -- every candidate on a single machine, where
            # they all tie at the tightest rung. It never empties the set, so a
            # role wider than any one machine still schedules.
            candidates = proximity.narrow_to_tightest_internal_spread(candidates)
        if skip_port_filter and len(candidates) > 64:
            if defer_port_filter_out is not None:
                defer_port_filter_out.append(True)
            return candidates
        candidates, port_messages = await port_budget.filter_candidates(
            session,
            model,
            role,
            candidates,
            workers,
            model_instances,
            exclude_instance_id,
            backend_family=backend_family,
            **(
                {"retiring_by_worker": retiring_by_worker} if retiring_by_worker else {}
            ),
        )
        target_messages.extend(port_messages)
        return candidates

    use_unscoped_sample = (
        allow_unscoped_sample
        and len(workers) > _UNSCOPED_CANDIDATE_SAMPLE_SIZE
        and not model.gpu_selector
        and not model.worker_selector
        and role is None
        and topology is None
        and not placed_bands
    )
    if use_unscoped_sample:
        ready_file_worker_ids = await _load_ready_model_file_worker_ids(session, model)
        sampled_workers, overflow_workers = _rank_unscoped_items(
            model,
            workers,
            model_instances,
            key_worker_id=lambda w: getattr(w, "id", 0) or 0,
            key_gpu_count=lambda w: len(
                getattr(getattr(w, "status", None), "gpu_devices", None) or ()
            ),
            ready_file_worker_ids=ready_file_worker_ids,
        )
        if overflow_workers:
            expected_gpus = _expected_best_tier_gpu_count(
                model, backend_family=backend_family, cpu_only=cpu_only
            )
            overflow_ids = [
                w.id for w in overflow_workers if getattr(w, "id", None) is not None
            ]
            sample_messages: List[str] = []
            candidates = await _run_pass(sampled_workers, sample_messages)
            if candidates is None or _sample_candidates_acceptable(
                model,
                model_instances,
                candidates,
                overflow_ids,
                expected_gpu_count=expected_gpus,
            ):
                messages.extend(sample_messages)
                return candidates

            # Sample did not reach the best placement tier or strategy rank
            # after port checks; reset selector diagnostics and evaluate the
            # full fleet.
            if hasattr(candidates_selector, "_messages"):
                candidates_selector._messages = []
            if hasattr(candidates_selector, "_event_messages"):
                candidates_selector._event_messages = []

    return await _run_pass(
        workers, messages, skip_port_filter=defer_port_filter_out is not None
    )


async def _select_candidates(
    candidates_selector: ScheduleCandidatesSelector,
    workers: List[Worker],
    managed_sglang: bool,
    messages: List[str],
    *,
    allow_overcommit: bool,
    placed_bands: Sequence[Tuple[int, int]],
    all_workers: Sequence[Worker],
    role: Optional[str],
) -> Optional[List[ModelInstanceScheduleCandidate]]:
    workers = _narrow_workers_for_gpu_memory_bands(workers, placed_bands)
    # A known engine incompatibility is a placement refusal. Parsing and
    # resource errors must retain their own failure semantics.
    try:
        candidates = await candidates_selector.select_candidates(workers)
    except EngineCompatibilityError as exc:
        messages.append(str(exc))
        return None
    candidates, candidate_band_messages = _filter_candidates_by_gpu_memory_bands(
        candidates, placed_bands, all_workers, role
    )
    messages.extend(candidate_band_messages)
    # Architecture, pairing and cache warnings can arrive after selection.
    # Only strict mode can use the manual overcommit fallback.
    if candidates and not allow_overcommit:
        candidates = [candidate for candidate in candidates if not candidate.overcommit]
        if not candidates:
            messages.append(
                "The selected GPUs would overcommit resources. "
                "The engine compatibility policy only relaxes argument checks."
            )
    if (
        managed_sglang
        and candidates
        and not isinstance(candidates_selector, SGLangResourceFitSelector)
    ):
        from gpustack.policies.candidate_selectors.sglang_resource_fit_selector import (
            format_sglang_smg_ram_message,
            reserve_sglang_smg_ram,
        )

        rejected = candidates
        candidates = reserve_sglang_smg_ram(candidates, candidates_selector)
        if not candidates:
            messages.append(
                format_sglang_smg_ram_message(
                    rejected,
                    candidates_selector,
                    router_memory=ROUTER_DEFAULT_MEMORY,
                )
            )

    return candidates


async def _sglang_preview_placement(session, model, family, role, exclude_instance_id):
    """Resolve the preview once so Worker admission and pricing use the same plan."""
    if (
        exclude_instance_id is not None
        or role is not None
        or family != BackendEnum.SGLANG
    ):
        return None, False
    placement = await _placement_models(session, model, family, role)
    launch, selector, _, _ = placement
    return placement, selector is not None and sglang_smg_mode(
        launch, backend_family=family
    )


async def find_candidate(
    session: AsyncSession,
    config: Config,
    model: Union[Model, ModelSpec],
    workers: List[Worker],
    model_instances: List[ModelInstance],
    role: Optional[str] = None,
    exclude_instance_id: Optional[int] = None,
    group_id: Optional[str] = None,
    resource_view: Optional[ResourceView] = None,
    managed_sglang: bool = False,
    *,
    backend_families: Optional[Mapping[str, str]] = None,
    families_by_owner: Optional[ScopedBackendFamilies] = None,
    retiring_by_worker: Optional[Mapping[int, Set[int]]] = None,
    release_read_tx: bool = True,
    topology_workers: Optional[List[Worker]] = None,
    metadata_workers: Optional[List[Worker]] = None,
    allow_unscoped_sample: bool = True,
) -> Tuple[Optional[ModelInstanceScheduleCandidate], List[str]]:
    """
    Find a schedule candidate for the model instance.
    :param config: GPUStack configuration.
    :param model: Model to schedule.
    :param workers: List of workers to consider.
    :param role: Which role of a multi-role model is being placed. None for a
                 single-role deployment.
    :param exclude_instance_id: The instance being placed, if any. Its own
                 `computed_resource_claim` must not count against the GPUs it
                 is asking for -- see below.
    :param group_id: The generation this instance belongs to, when it is a
                 member of a role group. Used to place an accelerator-free
                 member near the siblings it forwards to, and to pull a
                 scaled-out prefill or decode toward the opposite role.
    :return: A tuple containing:
                - The schedule candidate.
                - A list of messages for the scheduling process.
    """

    families_by_owner, backend_families = await scheduling_backend_context(
        session, model, model_instances, families_by_owner, backend_families
    )
    backend_family = get_backend_family(model, backend_families, find_role(model, role))

    preview, preview_smg = await _sglang_preview_placement(
        session, model, backend_family, role, exclude_instance_id
    )

    # A retry can retain its previous resource claim. Counting that claim would
    # make the instance compete with its own reservation and reject otherwise
    # available workers. Exclude its main and subordinate bindings from both
    # placement rules and resource accounting.
    # Keep the caller's instance list intact for group membership checks.
    model_id = getattr(model, 'id', None)
    require_managed = (
        managed_sglang
        or preview_smg
        or (
            model_id is not None
            and model_requires_managed_worker_binding(
                _model_cohort(model_instances, model_id), model_id
            )
        )
    )
    admission_message = _incompatible_cohort_message(
        model, workers, model_instances, require_managed
    )
    if admission_message:
        return None, [admission_message]
    instance = None
    if exclude_instance_id is not None:
        instance = next(
            (mi for mi in model_instances if mi.id == exclude_instance_id), None
        )
        model_instances = [mi for mi in model_instances if mi.id != exclude_instance_id]
    resource_view = (
        resource_view.with_model_instances(model_instances)
        if resource_view is not None
        else await load_resource_view(
            session, model_instances, cluster_id=model.cluster_id
        )
    )

    # Resolve service resources and topology before projecting role overrides.
    cpu_only = role_takes_no_accelerator(model, role)
    role_resources = role_container_resources(model, role) if cpu_only else None
    all_workers = workers
    topology = await _group_topology(
        session,
        model,
        group_id,
        topology_workers if topology_workers is not None else workers,
    )
    await end_read_transaction(session, enabled=release_read_tx)
    workers, platform_messages = filter_pd_artifact_workers(model, role, workers)
    workers, placed_gpu_memory_bands, gpu_memory_messages = (
        _filter_pd_role_gpu_memory_homogeneity(
            model, role, group_id, cpu_only, workers, all_workers, model_instances
        )
    )
    platform_messages = platform_messages + gpu_memory_messages
    anchors = [
        spec.name
        for spec in (model.roles or [])
        if not role_takes_no_accelerator(model, spec.name)
    ]
    floor = (
        None
        if role == RoleNameEnum.KV_CONDUCTOR
        else _gather_floor(model, group_id, model_instances, topology, anchors)
    )
    proximity = (
        TopologyProximityScorer(
            group_id,
            model_instances,
            topology,
            anchors,
            max_score=envs.SCHEDULER_TOPOLOGY_PROXIMITY_MAX_SCORE,
        )
        if topology is not None
        else None
    )

    # Apply the role's overrides once, here. Every filter, selector and scorer
    # below is constructed from `model` and reads Model-level fields directly;
    # none of them knows about roles. A role-less model comes back unchanged.
    parent_model = model
    model = role_effective_model(parent_model, role)
    apply_default_vllm_encoder_parallelism(parent_model, model, role, backend_family)
    model = _instance_scheduling_model(model, instance, backend_family=backend_family)

    # Filter workers.
    filters = placement_worker_filters(
        model,
        role,
        require_managed,
        backend_family=backend_family,
        cpu_only=cpu_only,
    )
    if floor is not None:
        # Last, so its message names the workers the cheaper filters left --
        # "kept 0 of 1" after a label selector has already cut the fleet to one
        # host says something different from "kept 0 of 40".
        filters.append(floor)

    if metadata_workers is not None:
        # Only hydrated Workers report non-model workload support.
        defer_status = role is None and cpu_only
        split_at = 0
        while (
            split_at < len(filters)
            and isinstance(filters[split_at], _METADATA_FILTER_TYPES)
            and not (defer_status and isinstance(filters[split_at], StatusFilter))
        ):
            split_at += 1
        meta_kept, meta_messages = await WorkerFilterChain(filters[:split_at]).filter(
            metadata_workers
        )
        kept_ids = {w.id for w in meta_kept if getattr(w, "id", None) is not None}
        workers = [w for w in workers if getattr(w, "id", None) in kept_ids]
        workers, rest_messages = await WorkerFilterChain(filters[split_at:]).filter(
            workers
        )
        filter_messages = platform_messages + meta_messages + rest_messages
    else:
        worker_filter_chain = WorkerFilterChain(filters)
        workers, filter_messages = await worker_filter_chain.filter(workers)
        filter_messages = platform_messages + filter_messages
    messages = (
        [str(ListMessageBuilder(filter_messages)) + "\n"] if filter_messages else []
    )
    if len(workers) == 0:
        return None, messages

    launch_model, model, stages, errors = preview or await _placement_models(
        session, model, backend_family, role, instance
    )
    if model is None:
        return None, errors
    managed_sglang = preview_smg or (
        managed_sglang
        and role is None
        and sglang_smg_mode(launch_model, backend_family=backend_family)
    )
    whole_card_width = await omni_whole_card_width(
        launch_model, backend_family, cpu_only=cpu_only
    )

    try:
        candidates_selector = build_candidate_selector(
            config,
            model,
            model_instances,
            whole_card_width=whole_card_width,
            cpu_only=cpu_only,
            ram_claim=role_resources.memory if role_resources is not None else None,
            # Standalone services declare CPU only on the container.
            cpu_millicores=(
                cores_to_millicores(role_resources.cpu)
                if role is not None and role_resources is not None
                else None
            ),
            resource_view=resource_view,
            managed_sglang=managed_sglang,
            sglang_local_tp_stages=stages,
            backend_family=backend_family,
            families_by_owner=families_by_owner,
        )
    except Exception as e:
        return None, [f"Failed to initialize {model.backend} candidates selector: {e}"]

    # Inherited parallelism only sizes the selector. Admission and scoring use
    # the deployment's original parameters.
    model = launch_model
    validation = EngineValidation.for_model(model, config=config)
    port_filter_deferred: List[bool] = []
    candidates = await _select_candidates_for_fleet(
        session,
        candidates_selector,
        model,
        workers,
        model_instances,
        managed_sglang,
        messages,
        allow_overcommit=validation.mode == "strict",
        placed_bands=placed_gpu_memory_bands,
        all_workers=all_workers,
        role=role,
        topology=topology,
        proximity=proximity,
        exclude_instance_id=exclude_instance_id,
        backend_family=backend_family,
        retiring_by_worker=retiring_by_worker,
        cpu_only=cpu_only,
        allow_unscoped_sample=allow_unscoped_sample,
        defer_port_filter_out=(
            port_filter_deferred if (model.disaggregation or role is not None) else None
        ),
    )
    if candidates is None:
        return None, messages

    candidates = _prefer_cpu_retry_candidates(candidates, instance)
    candidate_scorers = [
        PlacementScorer(
            model,
            model_instances,
            resource_view=resource_view,
            workers=all_workers,
        ),
    ]
    locality_max_score = envs.SCHEDULER_SCALE_UP_LOCALITY_MAX_SCORE
    if locality_max_score > 0:
        candidate_scorers.append(
            ModelFileLocalityScorer(
                model,
                draft_model_source=await get_draft_model_source(session, model),
                max_score=locality_max_score,
            )
        )
    if proximity is not None:
        # Beside the group scorer rather than instead of it: that one answers
        # "which host has the most of the opposite role" -- the odds a
        # request's two ends land together -- and this one answers "how far is
        # this host from the group at all". Under 3P1D the first deliberately
        # prefers the host holding the single decode over the one holding two
        # prefills, which no notion of distance would produce.
        candidate_scorers.append(proximity)
    # Last, and that is not cosmetic: `_group_scorer` sizes pairing affinity
    # against the ceilings of the scorers already on the chain, so every other
    # scorer has to be appended by now. The chain resets `candidate.score`
    # between scorers and sums the results, so the position itself changes no
    # score.
    group_scorer = _group_scorer(
        group_id, role, cpu_only, model_instances, candidate_scorers
    )
    if group_scorer is not None:
        candidate_scorers.append(group_scorer)
    await end_read_transaction(session, enabled=release_read_tx)
    candidates = await CandidateScoreChain(candidate_scorers).score(candidates)

    if port_filter_deferred and candidates:
        candidate, port_messages = await _pick_port_verified_candidate(
            session,
            model,
            role,
            candidates,
            workers,
            model_instances,
            exclude_instance_id,
            backend_family=backend_family,
            retiring_by_worker=retiring_by_worker,
        )
        messages.extend(port_messages)
    else:
        # Pick the highest score candidate.
        candidate = pick_highest_score_candidate(candidates)
    _snapshot_container_resources(model, role, candidate)

    messages.extend(_placement_messages(candidate, candidates_selector, cpu_only))
    return candidate, messages


async def _pick_port_verified_candidate(
    session: AsyncSession,
    model: Union[Model, ModelSpec],
    role: Optional[str],
    scored_candidates: List[ModelInstanceScheduleCandidate],
    workers: List[Worker],
    model_instances: Sequence[ModelInstance],
    exclude_instance_id: Optional[int],
    *,
    backend_family: Optional[str],
    retiring_by_worker: Optional[Mapping[int, Set[int]]],
    chunk_size: int = 32,
) -> Tuple[Optional[ModelInstanceScheduleCandidate], List[str]]:
    """Verify port layouts in score-descending chunks so large fleets probe only
    the highest-scoring candidates instead of every eligible worker."""
    from gpustack.scheduler import port_budget

    ranked = sorted(
        scored_candidates,
        key=lambda c: float("inf") if c.score is None else -c.score,
    )
    all_messages: List[str] = []
    for start in range(0, len(ranked), chunk_size):
        chunk = ranked[start : start + chunk_size]
        accepted, port_messages = await port_budget.filter_candidates(
            session,
            model,
            role,
            chunk,
            workers,
            model_instances,
            exclude_instance_id,
            backend_family=backend_family,
            **(
                {"retiring_by_worker": retiring_by_worker} if retiring_by_worker else {}
            ),
        )
        all_messages.extend(port_messages)
        if accepted:
            return accepted[0], all_messages
    return None, all_messages


def _placement_messages(
    candidate: Optional[ModelInstanceScheduleCandidate],
    selector: ScheduleCandidatesSelector,
    cpu_only: bool,
) -> List[str]:
    """Report placement failures and warnings after the worker filters pass."""
    if candidate is None:
        return selector.get_messages() or ["No workers meet the resource requirements."]
    if candidate.overcommit or cpu_only:
        return selector.get_messages()
    return []


def pick_highest_score_candidate(candidates: List[ModelInstanceScheduleCandidate]):
    """
    Pick the most offload layers from candidates.
    Args:
        candidates: List of ModelInstanceScheduleCandidate.
    """

    logger.debug(f"Pick highest score candidate from {len(candidates)} candidates")

    if len(candidates) == 0:
        return None

    candidate = candidates[0]
    for i in range(1, len(candidates)):
        if candidates[i].score > candidate.score:
            candidate = candidates[i]

    return candidate


# The single categories this module's derived ladder writes (see
# ``evaluate_gguf_model``). The parser's ``decision`` flag is
# presence-based truth of the artifact, so it outranks a single one of
# these guesses — including one hand-written to the same value: a GGUF
# carrying the decision metadata key IS a decision deployment by
# construction. Multi-category rows and categories the ladder never
# writes are declarations and stay untouched.
_LADDER_DERIVED_CATEGORIES = frozenset(
    {
        CategoryEnum.LLM,
        CategoryEnum.EMBEDDING,
        CategoryEnum.IMAGE,
        CategoryEnum.RERANKER,
    }
)


def _is_ladder_guess(categories: List[str]) -> bool:
    return len(categories) == 1 and categories[0] in _LADDER_DERIVED_CATEGORIES


async def evaluate_gguf_model(
    model: Model,
    workers: Optional[List[Worker]] = None,
    *,
    backend_family: Optional[str] = None,
) -> bool:

    task_output = await calculate_gguf_model_resource_claim(
        model,
        offload=GPUOffloadEnum.Full,
        workers=workers,
        backend_family=backend_family,
    )
    if (
        task_output.resource_architecture
        and not task_output.resource_architecture.is_deployable()
    ):
        raise ValueError(
            "Unsupported model. To proceed with deployment, ensure the model is supported by backend, or deploy it using a custom backend version or custom backend."
        )

    should_update = False
    if task_output.resource_claim_estimate.decision and (
        not model.categories or _is_ladder_guess(model.categories)
    ):
        # Decision GGUFs ride generic backbones (qwen35, modern-bert, llama)
        # that the parser files under reranker/embedding. The parser's
        # ``decision`` flag is the only signal that outranks those guesses,
        # so it runs before them; an absent flag falls through to the
        # derived-category ladder unchanged. The ladder-guess clause
        # reclassifies a row the pre-0.27.0 parser had filed under one of
        # the guesses: without it the ``not model.categories`` gates below
        # keep the stale category forever, the deployment misses the
        # decision probe skip, and its /v1/chat/completions health check
        # marks it unavailable.
        should_update = True
        model.categories = [CategoryEnum.DECISION]

    if task_output.resource_claim_estimate.reranking and not model.categories:
        should_update = True
        model.categories = [CategoryEnum.RERANKER]

    if task_output.resource_claim_estimate.embeddingOnly and not model.categories:
        should_update = True
        model.categories = [CategoryEnum.EMBEDDING]

    if task_output.resource_claim_estimate.imageOnly and not model.categories:
        should_update = True
        model.categories = [CategoryEnum.IMAGE]

    if not model.categories:
        should_update = True
        model.categories = [CategoryEnum.LLM]

    if task_output.resource_claim_estimate.distributable and not model.distributable:
        should_update = True
        model.distributable = True

    if model.gpu_selector and model.gpu_selector.gpu_ids:
        worker_gpu_ids = group_gpu_ids_by_worker(model.gpu_selector.gpu_ids)
        if (
            len(worker_gpu_ids) > 1
            and model.distributable
            and not model.distributed_inference_across_workers
        ):
            should_update = True
            model.distributed_inference_across_workers = True

        gpus_per_replica_modified = await set_gguf_pool_width(
            model, require_backend_family(get_backend(model), backend_family)
        )
        should_update = should_update or gpus_per_replica_modified

    # The GGUF ladder settles categories too (decision GGUFs exist), so the
    # decision-API image-parameter contract is published/cleared on this
    # path as well — a vLLM-served decision GGUF must reach the route with
    # the key, and a reclassified one must lose it.
    return apply_decision_image_input_meta(model) or should_update


async def evaluate_diffusion_model(
    model: Model,
    workers: Optional[List[Worker]] = None,
    *,
    backend_family: Optional[str] = None,
) -> bool:
    """Classify generation artifacts while retaining explicit video declarations."""
    from gpustack.utils.video import get_video_capabilities, update_video_metadata

    if model.categories and not is_image_or_video_model(model):
        return False
    update_video_metadata(model, backend_family=backend_family)
    if get_video_capabilities(model, backend_family=backend_family) is not None:
        if not model.categories:
            model.categories = [CategoryEnum.VIDEO]
        return True
    if CategoryEnum.VIDEO in (model.categories or []):
        return True
    index = await get_diffusers_model_index_with_workers(
        model, workers, backend_family=backend_family
    )
    if index is None:
        return False
    update_video_metadata(model, index, backend_family=backend_family)
    if not model.categories:
        model.categories = [diffusion_model_category(index)]
    return True


async def prioritize_workers_with_model_files(
    session: AsyncSession, model: Model, workers: List[Worker]
) -> List[Worker]:
    """
    Prioritize workers that have the model files. This helps optimization for getting model config from remote worker local paths.

    Args:
        session: Database session for querying worker files.
        model: Model to check for.
        workers: List of workers to prioritize.

    Returns:
        List of prioritized workers.
    """
    if not workers:
        return []

    source_index = model.model_source_index
    if not source_index:
        return workers

    model_files = await ModelFileService(session).get_by_source_index(source_index)
    if not model_files:
        return workers

    worker_ids_with_ready_files = {
        mf.worker_id for mf in model_files if mf.state == ModelFileStateEnum.READY
    }

    # Put workers with ready model files at the front
    sorted_workers = sorted(
        workers,
        key=lambda w: 0 if w.id in worker_ids_with_ready_files else 1,
    )
    return sorted_workers


async def evaluate_pretrained_config(
    model: Union[Model, ModelSpec],
    workers: Optional[List[Worker]] = None,
    raise_raw: bool = False,
    *,
    session: Optional[AsyncSession] = None,
    backend_families: Optional[Mapping[str, str]] = None,
    validation_warnings: Optional[List[str]] = None,
    for_enqueue: bool = False,
) -> bool:
    """
    evaluate the model's pretrained config to determine its categories, meta and gpus_per_replica.
    Args:
        model: Model to evaluate.
        workers: Optional list of workers (for LOCAL_PATH).
        raise_raw: If True, raise the raw exception.
        session: Backend catalog session for inherited launch arguments.
        for_enqueue: Keep the metadata fallback for deployments without an
            explicit architecture validation policy.
    Returns:
        True if the model's categories are updated, False otherwise.
    """
    modified = await _evaluate_pretrained_config_core(
        model,
        workers,
        raise_raw,
        backend_families=backend_families,
        validation_warnings=validation_warnings,
        for_enqueue=for_enqueue,
    )
    modified = (
        await set_sglang_manual_width(session, model, backend_families) or modified
    )

    family = get_backend_family(model, backend_families)
    version_width = await set_vllm_version_width(None, model, family)
    modified = version_width is VLLMVersionWidth.UPDATED or modified
    try:
        width_changed = await set_placement_gpus_per_replica(
            model, backend_family=family
        )
    except EngineCompatibilityError:
        # MindIE parses engine rules while inferring a manual pool's width.
        # Let its selector report the same retryable refusal as for automatic sizing.
        if not for_enqueue or model.backend != BackendEnum.ASCEND_MINDIE:
            raise
        width_changed = False
    # Runs on every successful evaluation path — including the core's early
    # returns (diffusion classification, skipped architecture check): a
    # category change down one of those must still publish or clear the
    # decision-API image-parameter contract.
    return apply_decision_image_input_meta(model) or width_changed or modified


def _unavailable_diffusers_metadata(fallback_reason: str) -> ConnectionError:
    # Neither the index nor the config exception is safe to echo verbatim.
    logger.debug(
        "Diffusers index unavailable, config fallback failed (%s)", fallback_reason
    )
    return ConnectionError("Unable to fetch model metadata. Please retry.")


def _pretrained_config_error(
    model: Union[Model, ModelSpec], error: Exception
) -> Exception:
    name = model.name or model.readable_source
    if isinstance(error, ValueError):
        logger.debug("Failed to get config for model %s (ValueError)", name)
        return simplify_auto_config_value_error(error)
    if isinstance(error, (TimeoutError, asyncio.TimeoutError)):
        return Exception(f"Timeout while getting config for model {name}: {error}.")
    return Exception(f"Failed to get config for model {name}: {error}")


def _architecture_issue(model, architectures) -> Optional[str]:
    if is_audio_model(model) or should_skip_architecture_check(model):
        return None
    if not architectures:
        return f"Unrecognized architecture. {UNSUPPORTED_MODEL_REMEDY}"
    if (
        model.backend == BackendEnum.VLLM
        and detect_model_type(architectures) == CategoryEnum.UNKNOWN
    ):
        return f"Unsupported architecture: {architectures}. {UNSUPPORTED_MODEL_REMEDY}"
    return None


def _check_architecture(
    model, effective, architectures, validation_warnings, *, for_enqueue: bool
) -> None:
    issue = _architecture_issue(effective, architectures)
    if not issue or skip_legacy_architecture(effective):
        return
    if for_enqueue and not (server_validation() or effective.scheduler_validation):
        # Metadata preview still reports unrecognized architectures, but a
        # deployment can launch with backend-specific inputs.
        raise ValueError(issue)
    EngineValidation.for_model(effective).check(issue)
    if validation_warnings is not None:
        validation_warnings.append(
            f"prefill: {issue}" if model.disaggregation else issue
        )


def _check_pairing_metadata(
    model, layout_config, backend_families, validation_warnings
) -> None:
    pairing_factors = (
        []
        if skip_legacy_pairing(model)
        else environment_pairing_factors(
            model, pretrained_config=layout_config, backend_families=backend_families
        )
    )
    for factor in pairing_factors:
        if factor.verdict == DIFFER:
            if not pair_validation(model).warn(factor.message):
                raise PDPairingError(factor.message)
            if validation_warnings is not None:
                validation_warnings.append(factor.message)


async def _evaluate_pretrained_config_core(
    model: Union[Model, ModelSpec],
    workers: Optional[List[Worker]] = None,
    raise_raw: bool = False,
    *,
    backend_families: Optional[Mapping[str, str]] = None,
    validation_warnings: Optional[List[str]] = None,
    for_enqueue: bool = False,
) -> bool:
    original_meta = model.meta
    family = get_backend_family(model, backend_families)
    prefill_family = get_backend_family(
        model, backend_families, find_role(model, "prefill")
    )
    # A valid root config can still establish compatibility when the optional
    # Diffusers index is unavailable. Keep the outage if neither source works.
    index_unavailable = False
    try:
        if await evaluate_diffusion_model(
            model, workers=workers, backend_family=family
        ):
            return True
    except Exception as e:
        index_unavailable = (
            not raise_raw
            and not should_skip_model_evaluation(model.env)
            and transient_metadata_error(e) is not None
        )

    # Prefer explicit architecture overrides over the root config.
    effective = pairing_metadata_model(model)
    pretrained_config = None
    architectures = get_vllm_override_architectures(
        effective, backend_family=prefill_family
    )
    if not architectures:
        try:
            pretrained_config = await get_pretrained_config_with_workers(
                effective,
                workers=workers,
                backend_family=prefill_family,
            )
        except Exception as e:
            if index_unavailable:
                raise _unavailable_diffusers_metadata(type(e).__name__) from None
            if isinstance(e, ValueError) and (
                not effective.backend or should_skip_architecture_check(effective)
            ):
                model.categories = model.categories or [CategoryEnum.LLM]
                return True
            if raise_raw and isinstance(e, ValueError):
                raise
            raise _pretrained_config_error(model, e)

        architectures = getattr(pretrained_config, "architectures", []) or []
        if not architectures and index_unavailable:
            raise _unavailable_diffusers_metadata("missing architecture")

    _check_architecture(
        model, effective, architectures, validation_warnings, for_enqueue=for_enqueue
    )
    model_type = detect_model_type(architectures)

    meta_modified = model.meta != original_meta
    if not model.meta and (known_meta := get_model_meta(pretrained_config)):
        model.meta = known_meta
        meta_modified = True

    layout_config = await pd_layout_config(
        model, pretrained_config, workers, backend_families=backend_families
    )
    _check_pairing_metadata(model, layout_config, backend_families, validation_warnings)
    meta_modified = (
        _record_pd_connector_variant(model, layout_config, architectures)
        or meta_modified
    )

    categories_modified = set_model_categories(model, model_type)
    return categories_modified or meta_modified


async def pd_layout_config(
    model: Union[Model, ModelSpec],
    config,
    workers: Optional[List[Worker]],
    *,
    backend_families: Optional[Mapping[str, str]] = None,
):
    """Inspect source KV layout even when an architecture override supplies categories."""
    from gpustack.server.pd.mode_catalog import get_pd_mode

    if config is not None or not model.disaggregation:
        return config
    mode = get_pd_mode(model.disaggregation.mode)
    if not mode or (
        not mode.connector_variants
        and (
            skip_legacy_pairing(model)
            or not environment_pairing_needs_config(
                model, backend_families=backend_families
            )
        )
    ):
        return config
    effective = pairing_metadata_model(model)
    family = get_backend_family(model, backend_families, find_role(model, "prefill"))
    try:
        return await get_pretrained_config_with_workers(
            effective, workers=workers, backend_family=family
        )
    except Exception:
        logger.warning(
            "Source KV layout unavailable for model %s; using the PD recipe fallback",
            model.name or model.readable_source,
        )
        return None


def _record_pd_connector_variant(
    model: Union[Model, ModelSpec], config, architectures: List[str]
) -> bool:
    """Pin a layout, including conservative fallbacks, to the deployment inputs."""
    import hashlib

    from gpustack.server.pd.mode_catalog import get_pd_mode

    if not model.disaggregation:
        return False
    mode = get_pd_mode(model.disaggregation.mode)
    if not mode or not mode.connector_variants:
        return False
    effective = pairing_metadata_model(model)
    inputs = {
        key: getattr(effective, key, None)
        for key in (
            "source",
            "huggingface_repo_id",
            "huggingface_filename",
            "model_scope_model_id",
            "model_scope_file_path",
            "local_path",
            "backend_parameters",
        )
    }
    signature = hashlib.sha256(
        json.dumps(inputs, sort_keys=True, default=str).encode()
    ).hexdigest()
    meta = model.meta or {}
    if (
        meta.get("pd_connector_variant_source") == signature
        and meta.get("pd_connector_variant") in mode.connector_variants
    ):
        return False
    variant = detect_pd_connector_variant(
        config, effective.backend_parameters, architectures
    )
    # Members must keep one connector even if metadata becomes readable after
    # another member starts. The Ascend fallback supports both KV layouts.
    model.meta = {
        **meta,
        "pd_connector_variant": variant or mode.default_connector_variant,
        "pd_connector_variant_source": signature,
    }
    return True


def detect_pd_connector_variant(
    config,
    backend_parameters: Optional[List[str]],
    architectures: Optional[List[str]] = None,
    *,
    tokenized: bool = False,
) -> Optional[str]:
    """Resolve the source KV layout with the engine's effective HF overrides."""
    from gpustack.utils.pd_connector import pd_connector_variant

    layout_config = config
    overrides = find_last_parameter(
        backend_parameters, ["hf-overrides", "hf_overrides"], tokenized=tokenized
    )
    if overrides:
        if isinstance(layout_config, dict):
            base = layout_config
        elif layout_config is None:
            base = {}
        else:
            base = vars(layout_config)
        parsed = _parse_hf_overrides(overrides)
        layout_config = (
            {"architectures": architectures or [], **base, **parsed}
            if parsed is not None
            else None
        )
    variant = pd_connector_variant(layout_config)
    # Override fragments cannot rule out hybrid fields in an unreadable source.
    if config is None and variant == "standard":
        return None
    return variant


def _parse_hf_overrides(raw: str) -> Optional[Dict]:
    """Return interpretable JSON overrides without rejecting other syntax."""
    try:
        values = json.loads(raw)
    except (TypeError, ValueError):
        return None
    return values if isinstance(values, dict) else None


def get_vllm_override_architectures(
    model: Model, *, backend_family: Optional[str] = None
) -> List[str]:
    """
    Get the vLLM override architectures from the model's backend parameters.
    Args:
        model: Model to check.
    Returns:
        List of override architectures.
    """
    backend = require_backend_family(get_backend(model), backend_family)
    if backend != BackendEnum.VLLM:
        return []

    hf_overrides = find_last_parameter(
        model.backend_parameters, ["hf-overrides", "hf_overrides"]
    )
    if hf_overrides:
        overrides_dict = _parse_hf_overrides(hf_overrides)
        architectures = (overrides_dict or {}).get("architectures")
        if isinstance(architectures, list):
            return architectures
    return []


def should_skip_architecture_check(model: Model) -> bool:
    """
    Check if the model should skip architecture check.
    Args:
        model: Model to check.
    Returns:
        True if the model should skip architecture check, False otherwise.
    """

    if (
        model.backend == BackendEnum.CUSTOM
        or (model.backend and not is_built_in_backend(model.backend))
        or model.backend_version
        or model.image_name
    ):
        # New model architectures may be added with a custom backend, version or image.
        return True

    if model.backend_parameters and find_parameter(
        model.backend_parameters, ["tokenizer-mode"]
    ):
        # Models like Pixtral may not provide compatible config but still work with custom parameters.
        return True

    return False


def simplify_auto_config_value_error(e: ValueError) -> ValueError:
    """
    Simplify the error message for ValueError exceptions.
    """
    message = str(e)
    if "pip install --upgrade transformers" in message:
        return ValueError(f"Unsupported model. {UNSUPPORTED_MODEL_REMEDY}")

    return ValueError(f"Not a supported model.\n\n{message}")


def set_model_categories(model: Model, model_type: CategoryEnum) -> bool:
    if model.categories:
        return False

    if model_type == CategoryEnum.UNKNOWN:
        # Default to LLM for unknown architectures
        model.categories = [CategoryEnum.LLM]
    else:
        model.categories = [model_type]

    return True


class VLLMVersionWidth(Enum):
    UNCHANGED = "unchanged"
    DEFERRED = "deferred"
    UPDATED = "updated"


async def set_vllm_version_width(
    session: Optional[AsyncSession],
    model: Union[Model, ModelSpec],
    family: str,
    *,
    before_metadata: bool = False,
) -> VLLMVersionWidth:
    """Size an unpinned manual pool once the command layout is known."""
    selector = model.gpu_selector
    if (
        family != BackendEnum.VLLM
        or not selector
        or not selector.gpu_ids
        or selector.gpus_per_replica
    ):
        return VLLMVersionWidth.UNCHANGED

    from gpustack.scheduler.evaluator import vllm_version_placement_model

    # Enqueue and metadata evaluation size the pool without a database session.
    placement = await vllm_version_placement_model(
        session, model, family, cached_catalog=session is None
    )
    if placement is model:
        return VLLMVersionWidth.UNCHANGED
    if before_metadata and not model.categories:
        # Metadata may still identify an Omni model with a different stage layout.
        return VLLMVersionWidth.DEFERRED
    width = model_gpus_per_replica(placement, backend_family=family)
    model.gpu_selector = selector.model_copy(update={"gpus_per_replica": width})
    return VLLMVersionWidth.UPDATED


def _backend_world_size(model, backend_family):
    family = require_backend_family(get_backend(model), backend_family)
    selector = {
        BackendEnum.VLLM: VLLMResourceFitSelector,
        BackendEnum.ASCEND_MINDIE: AscendMindIEResourceFitSelector,
        BackendEnum.SGLANG: SGLangResourceFitSelector,
    }.get(family)
    if selector and (model.backend_parameters or family == BackendEnum.VLLM):
        result = selector.get_world_size_from_backend_parameters(model)
        if result:
            return result[0]
    return None


def model_gpus_per_replica(
    model: Model,
    *,
    backend_family: Optional[str] = None,
    omni_args: Optional[Sequence[str]] = None,
) -> Optional[int]:
    """Return the requested width, or None for capacity-based automatic sizing."""
    family = require_backend_family(get_backend(model), backend_family)
    selector = model.gpu_selector
    if width := gpu_pool_width(model):
        return width
    if family == BackendEnum.VOX_BOX:
        return 1
    is_vllm_omni = family == BackendEnum.VLLM and is_omni_model(
        model, backend_family=family
    )
    if omni_args is None:
        omni_args = declared_omni_arguments(model) if is_vllm_omni else []
    if is_vllm_omni and should_skip_auto_omni_tp(model, omni_args):
        # Explicit stage topologies and unmodeled advanced omni configs own
        # their GPU layout and must not be clamped by a flat per-stage TP flag.
        if selector and selector.gpu_ids:
            replicas = model.replicas or 1
            return max(1, len(selector.gpu_ids) // replicas)
        return None
    if not should_skip_gpu_count_check(model, backend_family=family):
        if is_vllm_omni:
            width, _, _ = parse_explicit_omni_parallelism(omni_args)
            if (
                width
                and width > 0
                and selector
                and selector.gpu_ids
                and (model.replicas or 1) == 1
            ):
                # Cap inferred width to the selected pool for single-replica
                # manual selection so pre-validation admits it and the selector
                # can emit an overcommit=True warning instead of blocking.
                width = min(width, len(selector.gpu_ids))
        else:
            width = _backend_world_size(model, family)
        if width and width > 0:
            return width
    if selector and selector.gpu_ids:
        if is_vllm_omni:
            # vLLM-Omni models (including renamed checkpoints whose profile only
            # resolves after loading config.json) may use non-power-of-2 stage
            # counts such as 3 Ascend NPUs, so preserve the selected count.
            replicas = model.replicas or 1
            return max(1, len(selector.gpu_ids) // replicas)
        return default_manual_gpu_count(model, backend_family=family)
    return None


async def set_gguf_pool_width(model: Model, family: str) -> bool:
    """Size an unpinned GGUF pool once the model's category is known."""
    selector = model.gpu_selector
    if selector and not selector.gpus_per_replica:
        width = await vllm_gguf_pool_width(model, family)
        if width:
            model.gpu_selector = selector.model_copy(update={"gpus_per_replica": width})
            return True
    return set_model_gpus_per_replica(model, backend_family=family)


async def set_placement_gpus_per_replica(model: Model, *, backend_family: str) -> bool:
    """Use the same backend defaults as candidate selection for manual pools."""
    selector = model.gpu_selector
    if (
        selector
        and selector.gpu_ids
        and not selector.gpus_per_replica
        and backend_family == BackendEnum.VLLM
        and is_omni_model(model, backend_family=backend_family)
    ):
        placement = await omni_placement_model(model)
        if placement is not model:
            # Backend defaults render the command. Only the deployment can
            # opt out of GPU count checks for a manually selected pool.
            return set_model_gpus_per_replica(
                model,
                backend_family=backend_family,
                omni_args=declared_omni_arguments(placement),
            )
    return set_model_gpus_per_replica(model, backend_family=backend_family)


def set_model_gpus_per_replica(
    model: Model,
    *,
    backend_family: Optional[str] = None,
    omni_args: Optional[Sequence[str]] = None,
) -> bool:
    """Persist the inferred width only for a manually selected GPU pool."""
    if not model.gpu_selector or not model.gpu_selector.gpu_ids:
        return False

    if model.gpu_selector.gpus_per_replica and model.gpu_selector.gpus_per_replica > 0:
        return False

    gpus_per_replica = model_gpus_per_replica(
        model, backend_family=backend_family, omni_args=omni_args
    )
    model.gpu_selector.gpus_per_replica = gpus_per_replica
    try:
        flag_modified(model, "gpu_selector")
    except AttributeError:
        # Ignore if the given model is not a SQLModel instance.
        pass
    return True
