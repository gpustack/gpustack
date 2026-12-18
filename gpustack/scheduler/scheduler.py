import asyncio
import copy
from datetime import datetime, timedelta, timezone
import json
import logging
import os
import queue
from typing import Dict, List, Mapping, Sequence, Set, Tuple, Optional, Union
from weakref import WeakValueDictionary
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession
from sqlalchemy import Text, cast, or_
from sqlalchemy.exc import DBAPIError
from sqlalchemy.exc import TimeoutError as SQLAlchemyTimeoutError
from sqlalchemy.orm import selectinload
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.interval import IntervalTrigger
from asyncmy.constants.ER import LOCK_WAIT_TIMEOUT
from asyncmy.errors import OperationalError as MySQLOperationalError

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
)
from gpustack.policies.scorers.score_chain import CandidateScoreChain
from gpustack.config.config import Config, get_global_config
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
    VLLMResourceFitSelector,
)
from gpustack.policies.candidate_selectors.instance_type_whole_card_selector import (
    InstanceTypeWholeCardSelector,
    is_whole_card_claim,
)
from gpustack.policies.candidate_selectors.custom_backend_resource_fit_selector import (
    CustomBackendResourceFitSelector,
)
from gpustack.policies.utils import (
    ListMessageBuilder,
    should_skip_gpu_count_check,
)
from gpustack.policies.worker_filters.backend_framework_filter import (
    BackendFrameworkFilter,
)
from gpustack.policies.worker_filters.label_matching_filter import LabelMatchingFilter
from gpustack.policies.worker_filters.gpu_matching_filter import GPUMatchingFilter
from gpustack.policies.worker_filters.local_path_filter import LocalPathFilter
from gpustack.policies.worker_filters.pd_mode_filter import PDModeRuntimeFilter
from gpustack.policies.worker_filters.cluster_filter import ClusterFilter
from gpustack.policies.worker_filters.gather_floor_filter import GatherFloorFilter
from gpustack.scheduler.model_registry import detect_model_type
from gpustack.scheduler.meta_registry import get_model_meta
from gpustack.scheduler.queue import AsyncUniqueQueue
from gpustack.policies.worker_filters.status_filter import StatusFilter
from gpustack import envs
from gpustack.schemas.inference_backend import is_built_in_backend
from gpustack.schemas.clusters import Cluster, GatherStrategyEnum
from gpustack.schemas.workers import Worker, WorkerStateEnum
from gpustack.schemas.models import (
    ROUTER_DEFAULT_MEMORY,
    BackendEnum,
    CategoryEnum,
    DistributedServers,
    Model,
    ModelInstance,
    ModelInstanceStateEnum,
    RoleNameEnum,
    get_backend,
    is_gguf_model,
    DistributedServerCoordinateModeEnum,
    SourceEnum,
    is_omni_model,
    role_effective_model,
    role_container_resources,
    role_takes_no_accelerator,
    member_worker_ids,
)
from gpustack.schemas.model_files import ModelFileStateEnum
from gpustack.schemas.model_sets import ModelSpec
from gpustack.schemas.principals import _platform_principal_id
from gpustack.utils.unit import byte_to_gib, cores_to_millicores
from gpustack.utils.model_instance_workers import (
    get_model_instance_workloads,
    model_instance_legacy_stop,
    model_requires_managed_worker_binding,
    router_cpu_rejection,
    sglang_smg_mode,
    worker_supports_model_instance_workloads,
)

from gpustack.server.bus import Event, EventType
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
    check_diffusers_model_index_from_workers,
)
from gpustack.server.cache_services import resolve_instance_cache_config_safe
from gpustack.validation.pd.parameters import DIFFER
from gpustack.validation.pd.environment import (
    PDPairingError,
    environment_pairing_factors,
    environment_pairing_needs_config,
)
from gpustack.server.services import (
    ModelInstanceService,
    ModelService,
    ModelFileService,
)
from gpustack.utils.command import find_last_parameter, find_parameter
from gpustack.utils.envs import should_skip_model_evaluation
from gpustack.utils.gpu import group_gpu_ids_by_worker
from gpustack.utils.hub import has_diffusers_model_index
from gpustack.utils.math import largest_power_of_2_leq
from gpustack.utils.model_source import get_draft_model_source
from gpustack.utils.name import router_recovery_workload_name
from gpustack.utils.vllm_topology import manual_dp_enabled, vllm_lb_mode
from gpustack.scheduler.calculator import get_pretrained_config_with_workers
from sqlalchemy.orm.attributes import flag_modified

logger = logging.getLogger(__name__)

# Shared by every rejection that a custom runtime can resolve, so the ways out
# stay listed in one place.
UNSUPPORTED_MODEL_REMEDY = (
    "To proceed with deployment, ensure the model is supported by backend, or "
    "deploy it using a custom backend version, a custom image, or a custom backend."
)


class Scheduler:
    def __init__(self, cfg: Config, check_interval: int = 180):
        """
        Init the scheduler with queue and interval.
        """

        self._id = "model-instance-scheduler"
        self._config = cfg
        self._check_interval = check_interval
        self._queue = AsyncUniqueQueue()
        self._evaluation_locks: WeakValueDictionary[int, asyncio.Lock] = (
            WeakValueDictionary()
        )
        self._cache_dir = None

        if self._config.cache_dir is not None:
            self._cache_dir = os.path.join(self._config.cache_dir, "gguf-parser")
            os.makedirs(self._cache_dir, exist_ok=True)

    async def start(self):
        """
        Start the scheduler.
        """

        try:
            # scheduler queue.
            asyncio.create_task(self._schedule_cycle())

            # scheduler job trigger by time interval.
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
        except Exception as e:
            logger.error(f"Failed to start scheduler: {e}")

        logger.info("Scheduler started.")

        # Bootstrap pending state once at startup; replaces the bus replay
        # of every existing instance which would flood the queue (#4794).
        await self._enqueue_pending_instances()

        # Only creations and committed Router recovery handoffs use the fast path.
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
            await self._enqueue_event_instance(event.data)

    async def _enqueue_pending_instances(self):
        """
        Periodic / bootstrap full scan of pending model instances.
        """
        try:
            async with async_session() as session:
                instances = await ModelInstance.all(session)
                pending = [
                    instance
                    for instance in instances
                    if self._should_schedule(instance)
                ]

            if pending:
                tasks = [
                    asyncio.create_task(self._evaluate(instance))
                    for instance in pending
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
                await self._evaluate(instance)
        except Exception as e:
            logger.error(f"Failed to evaluate instance {instance.id} from event: {e}")

    async def _evaluate(self, instance: ModelInstance):
        """Serialize PD members' shared model metadata reads and writes."""
        if getattr(instance, "role", None) not in ("prefill", "decode"):
            await self._evaluate_instance(instance)
            return
        lock = self._evaluation_locks.get(instance.model_id)
        if lock is None:
            lock = asyncio.Lock()
            self._evaluation_locks[instance.model_id] = lock
        async with lock:
            await self._evaluate_instance(instance)

    async def _evaluate_instance(self, instance: ModelInstance):  # noqa: C901
        """
        Evaluate the model instance's metadata.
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
                if instance is None or not self._should_schedule(instance):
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

                # Get available workers for potential remote parsing
                workers = await Worker.all(session)
                sorted_workers = await prioritize_workers_with_model_files(
                    session, model, workers
                )
                await end_read_transaction(session)

                should_update_model = False
                try:
                    if is_gguf_model(model):
                        should_update_model = await evaluate_gguf_model(
                            model, sorted_workers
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
                        )
                except PDPairingError:
                    raise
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

    def _should_schedule(self, instance: ModelInstance) -> bool:
        """
        Check if the model instance should be scheduled.
        Args:
            instance: ModelInstance to check.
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
                    or _router_cpu_retry_pending(instance)
                    or update_delta > timedelta(seconds=90)
                )
            )
            or (
                # Reschedule while it stays in analyzing state for too long,
                # maybe the server restarted or a bound evaluation did not commit.
                instance.state == ModelInstanceStateEnum.ANALYZING
                and update_delta > timedelta(minutes=3)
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
                    self._queue.task_done()
                except Exception as e:
                    logger.error(f"Failed to schedule model instance: {e}")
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
        required = model_requires_managed_worker_binding(model_instances, model.id)
        admission_message = _incompatible_cohort_message(
            model, workers, model_instances, required
        )
        if admission_message:
            by_instance, messages = None, [admission_message]
        else:
            workers, admission_messages = await StatusFilter(model, required).filter(
                workers
            )
            by_instance, messages = await schedule_group(
                session,
                self._config,
                model,
                workers,
                model_instances,
                group_instances,
            )
            messages = admission_messages + messages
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
            if not _retry_failed_placement(model_instance, all_workers):
                logger.debug(
                    "Group %s not placeable: %s", model.name, "".join(messages)
                )
                return True
            # All-or-nothing: not one member is placed, and the reason
            # is put on the instance that triggered the solve so it surfaces
            # somewhere rather than only in the log.
            model_instance.state_message = (
                "The group could not be placed.\nDetails:\n" + "".join(messages)
            )
            await ModelInstanceService(session).update(model_instance)
            logger.debug("Group %s not placeable: %s", model.name, "".join(messages))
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
                session, model, row, candidate, commit=False, admission=admission
            ):
                await session.rollback()
                return True
            placed.append(row)

        # One commit for the whole group, and the log comes after it: saying a
        # member was scheduled before the transaction lands would leave a
        # record of a placement a rollback then took away.
        await ModelInstanceService(session).batch_update(placed)
        for row in placed:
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
            workers = await Worker.all(session)
            if not workers:
                state_message = "No available workers"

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

            model_instances = await ModelInstance.all(
                session, options=[selectinload(ModelInstance.model)]
            )
            await end_read_transaction(session)

            # The group gate, and it is the whole safety argument. Only a
            # model with `roles` whose generation has no placed GPU member
            # gets here; a role-less deployment can never satisfy
            # `is_group_forming`, so the path below is byte-for-byte the one it
            # always took. See scheduler/group_schedule.py.
            if workers and model and model.roles:
                handled = await self._try_schedule_group(
                    session, model, model_instance, workers, model_instances
                )
                if handled:
                    return

            candidate = None
            messages = []
            if workers and model:
                try:
                    candidate, messages = await find_candidate(
                        session,
                        self._config,
                        model,
                        workers,
                        model_instances,
                        role=model_instance.role,
                        exclude_instance_id=model_instance.id,
                        managed_sglang=get_model_instance_workloads(model_instance)
                        is not None,
                        group_id=getattr(model_instance, "group_id", None),
                    )
                except Exception as e:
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
                    if not _retry_failed_placement(model_instance, workers):
                        logger.debug(
                            "Router %s placement is still pending: %s",
                            model_instance.name,
                            state_message or "".join(messages),
                        )
                        return
                    model_instance.state_message = (
                        "No suitable workers.\nDetails:\n" + "".join(messages)
                    )
                if messages and model_requires_managed_worker_binding(
                    _model_cohort(model_instances, model.id), model.id
                ):
                    model_instance.state_message = (
                        "No suitable workers.\nDetails:\n" + "".join(messages)
                    )
                if state_message != "":
                    model_instance.state_message = state_message
                if rejection := router_cpu_rejection(model_instance):
                    detail = (
                        state_message or "".join(messages) or "No suitable workers."
                    )
                    model_instance.state_message = f"{rejection.message}\n{detail}"

                await ModelInstanceService(session).update(model_instance)
                logger.debug(
                    f"No suitable workers for model instance {model_instance.name}, state: {model_instance.state}"
                )
            else:
                instance_id = model_instance.id
                if not await apply_candidate_to_instance(
                    session, model, model_instance, candidate
                ):
                    logger.debug(
                        "Scheduling admission changed for instance %s; retrying on the next pending scan",
                        instance_id,
                    )
                    return

                logger.debug(
                    f"Scheduled model instance {model_instance.name} to worker "
                    f"{model_instance.worker_name} gpu {candidate.gpu_indexes}"
                )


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
    reasons: Optional[List[str]] = None,
) -> bool:
    active = [
        row
        for row in current
        if getattr(row, "id", None) not in replaced
        and getattr(row, "deleted_at", None) is None
    ]

    view = ResourceView(active)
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


async def _lock_scheduling_admission(
    session, model, expected, candidates, instances=None, *, reasons=None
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
    requested_cpu = {}
    for candidate in candidates.values():
        if cpu := getattr(candidate.computed_resource_claim, 'cpu_millicores', None):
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
    if vram_worker_ids and not _vram_reservations_fit(
        indexed,
        requested_vram,
        locked,
        candidates,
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


async def apply_candidate_to_instance(
    session: AsyncSession,
    model: Model,
    model_instance: ModelInstance,
    candidate: ModelInstanceScheduleCandidate,
    *,
    commit: bool = True,
    admission: Optional[Dict[int, ModelInstance]] = None,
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
            session, model, [model_instance], {model_instance.id: candidate}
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
    model_instance.computed_resource_claim = candidate.computed_resource_claim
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
        workloads=(
            model_instance.distributed_servers.workloads
            if model_instance.distributed_servers is not None
            else None
        ),
    )
    if get_backend(model) in (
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
    scheduled_cache = role_effective_model(model, model_instance.role).extended_kv_cache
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
        )

    if commit:
        await ModelInstanceService(session).update(model_instance)
    return True


def _cards_per_member(model: Model) -> int:
    """How many whole cards one member of this deployment wants.

    Read off the engine's world size rather than `gpu_selector.gpus_per_replica`
    — on this path that field is `None`. `set_model_gpus_per_replica` returns
    early unless `gpu_selector.gpu_ids` is set, and manual card ids are
    mutually exclusive with `gpu_type_selector`, so it is never computed for an
    InstanceType claim. That is also why the admission check keyed on it never
    fires.
    """
    selector_map = {
        BackendEnum.VLLM.value: VLLMResourceFitSelector,
        BackendEnum.ASCEND_MINDIE.value: AscendMindIEResourceFitSelector,
        BackendEnum.SGLANG.value: SGLangResourceFitSelector,
    }
    selector = selector_map.get(model.backend)
    if selector is None:
        return 1
    try:
        result = selector.get_world_size_from_backend_parameters(model)
    except Exception as e:
        logger.warning(
            "Could not read the world size of %s from its backend parameters; "
            "assuming one card per member: %s",
            model.name,
            e,
        )
        return 1
    world_size, _ = result if result is not None else (None, None)
    return max(int(world_size or 1), 1)


def build_candidate_selector(
    config: Config,
    model: Model,
    model_instances: List[ModelInstance],
    cpu_only: bool = False,
    ram_claim: Optional[int] = None,
    *,
    resource_view: ResourceView,
    managed_sglang: bool = False,
    cpu_millicores: Optional[int] = None,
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
                cards_per_member=_cards_per_member(model),
                resource_view=resource_view,
            )
        return VGPUResourceFitSelector(
            config, model, model_instances, resource_view=resource_view
        )
    if is_gguf_model(model):
        return GGUFResourceFitSelector(
            model, model_instances, config.cache_dir, resource_view=resource_view
        )
    if model.backend == BackendEnum.ASCEND_MINDIE:
        return AscendMindIEResourceFitSelector(
            config, model, model_instances, resource_view=resource_view
        )
    if model.backend == BackendEnum.VLLM and not is_omni_model(model):
        # Note: Route omni categories to CustomSelector for vLLM-Omni.
        return VLLMResourceFitSelector(
            config, model, model_instances, resource_view=resource_view
        )
    if model.backend == BackendEnum.SGLANG:
        return SGLangResourceFitSelector(
            config,
            model,
            model_instances,
            resource_view=resource_view,
            managed_sglang=managed_sglang,
        )
    return CustomBackendResourceFitSelector(
        config, model, model_instances, resource_view=resource_view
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


def _instance_scheduling_model(
    model: Model, instance: Optional[ModelInstance]
) -> Model:
    """Keep placement checks aligned with the instance's persisted launcher."""
    if instance is None or get_backend(model) != BackendEnum.VLLM:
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


def _prefer_cpu_retry_candidates(
    candidates: List[ModelInstanceScheduleCandidate], instance: Optional[ModelInstance]
) -> List[ModelInstanceScheduleCandidate]:
    rejection = router_cpu_rejection(instance)
    if rejection is None:
        return candidates
    tried = set(rejection.worker_ids)
    return [c for c in candidates if c.worker.id not in tried] or candidates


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


def _copy_worker_with_gpu_devices(worker: Worker, devices: List) -> Worker:
    status = worker.status
    new_status = (
        status.model_copy(update={"gpu_devices": devices})
        if hasattr(status, "model_copy")
        else copy.copy(status)
    )
    if not hasattr(status, "model_copy"):
        new_status.gpu_devices = devices
    if hasattr(worker, "model_copy"):
        return worker.model_copy(update={"status": new_status})
    copied = copy.copy(worker)
    copied.status = new_status
    return copied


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
            narrowed.append(_copy_worker_with_gpu_devices(worker, matched))
    return narrowed


def _candidate_gpu_memory_sizes(
    candidate: ModelInstanceScheduleCandidate,
    workers_by_id: Mapping[int, Worker],
    narrowed_workers_by_id: Optional[Mapping[int, Worker]] = None,
) -> List[int]:
    eligible_by_worker = (
        getattr(candidate, "eligible_gpu_indexes_by_worker", None) or {}
    )
    selected_worker = getattr(candidate, "worker", None)
    worker_id = getattr(selected_worker, "id", None)
    primary_indexes = getattr(candidate, "gpu_indexes", None) or eligible_by_worker.get(
        worker_id
    )
    primary_worker = (
        workers_by_id.get(worker_id, selected_worker)
        if primary_indexes
        else (narrowed_workers_by_id or {}).get(worker_id, selected_worker)
    )
    sizes = _assigned_gpu_memory_sizes(
        primary_worker,
        primary_indexes,
        getattr(candidate, "gpu_type", None),
    )
    for sw in getattr(candidate, "subordinate_workers", None) or []:
        sub_indexes = getattr(sw, "gpu_indexes", None) or eligible_by_worker.get(
            sw.worker_id
        )
        sub_worker = (
            workers_by_id.get(sw.worker_id)
            if sub_indexes
            else (narrowed_workers_by_id or {}).get(
                sw.worker_id, workers_by_id.get(sw.worker_id)
            )
        )
        sizes.extend(
            _assigned_gpu_memory_sizes(
                sub_worker,
                sub_indexes,
                getattr(sw, "gpu_type", None) or getattr(candidate, "gpu_type", None),
            )
        )
    return sizes


def _filter_candidates_by_gpu_memory_bands(
    candidates: List[ModelInstanceScheduleCandidate],
    placed_bands: Sequence[Tuple[int, int]],
    all_workers: Sequence[Worker],
    role: Optional[str],
    *,
    narrowed_workers: Optional[Sequence[Worker]] = None,
) -> Tuple[List[ModelInstanceScheduleCandidate], List[str]]:
    """Restore full Worker objects on candidates and enforce placed VRAM bands."""
    if not candidates:
        return candidates, []
    workers_by_id = {w.id: w for w in all_workers if getattr(w, "id", None) is not None}
    narrowed_by_id = {
        w.id: w for w in (narrowed_workers or ()) if getattr(w, "id", None) is not None
    }
    kept: List[ModelInstanceScheduleCandidate] = []
    for candidate in candidates:
        worker = getattr(candidate, "worker", None)
        sizes = (
            _candidate_gpu_memory_sizes(candidate, workers_by_id, narrowed_by_id)
            if placed_bands
            else []
        )
        if worker is not None and getattr(worker, "id", None) in workers_by_id:
            candidate.worker = workers_by_id[worker.id]
        if not placed_bands:
            kept.append(candidate)
            continue
        if _sizes_match_gpu_memory_bands(sizes, placed_bands):
            kept.append(candidate)
    if not kept:
        return [], [
            f"No candidate GPUs matched the GPU memory size band for PD role '{role}'."
        ]
    return kept, []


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
    release_read_tx: bool = True,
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

    # A retry can retain its previous resource claim. Counting that claim would
    # make the instance compete with its own reservation and reject otherwise
    # available workers. Exclude its main and subordinate bindings from both
    # placement rules and resource accounting.
    # Keep the caller's instance list intact for group membership checks.
    model_id = getattr(model, 'id', None)
    require_managed = managed_sglang or (
        model_id is not None
        and model_requires_managed_worker_binding(
            _model_cohort(model_instances, model_id), model_id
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

    # Read before projecting: the answer is a property of the ROLE — the router
    # is a proxy and loads no weights — and the projection flattens the role's
    # overrides onto the model, after which there is no role left to ask.
    cpu_only = role_takes_no_accelerator(model, role)
    # Same reason, same moment: `resources` is role-OWN too, and only the
    # accelerator-free branch consumes it.
    role_resources = role_container_resources(model, role) if cpu_only else None
    # Read here too, and for the third time for the same reason: both of these
    # are properties of the MODEL and its ROLES, and the projection below
    # flattens the roles away.
    all_workers = workers
    topology = await _group_topology(session, model, group_id, workers)
    await end_read_transaction(session, enabled=release_read_tx)
    workers, placed_gpu_memory_bands, gpu_memory_messages = (
        _filter_pd_role_gpu_memory_homogeneity(
            model, role, group_id, cpu_only, workers, all_workers, model_instances
        )
    )
    anchors = [
        spec.name
        for spec in (model.roles or [])
        if not role_takes_no_accelerator(model, spec.name)
    ]
    floor = _gather_floor(model, group_id, model_instances, topology, anchors)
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
    model = role_effective_model(model, role)
    model = _instance_scheduling_model(model, instance)

    managed_sglang = managed_sglang and role is None and sglang_smg_mode(model)

    # Filter workers.
    filters = [
        ClusterFilter(model),
        GPUMatchingFilter(model),
        LabelMatchingFilter(model),
        StatusFilter(model, require_managed),
        BackendFrameworkFilter(model),
        LocalPathFilter(model),
        PDModeRuntimeFilter(model),
    ]
    if floor is not None:
        # Last, so its message names the workers the cheaper filters left --
        # "kept 0 of 1" after a label selector has already cut the fleet to one
        # host says something different from "kept 0 of 40".
        filters.append(floor)

    worker_filter_chain = WorkerFilterChain(filters)
    workers, filter_messages = await worker_filter_chain.filter(workers)
    filter_messages = gpu_memory_messages + filter_messages
    messages = (
        [str(ListMessageBuilder(filter_messages)) + "\n"] if filter_messages else []
    )
    if len(workers) == 0:
        return None, messages

    # Initialize candidate selector.
    try:
        candidates_selector = build_candidate_selector(
            config,
            model,
            model_instances,
            cpu_only=cpu_only,
            ram_claim=role_resources.memory if role_resources is not None else None,
            cpu_millicores=(
                cores_to_millicores(role_resources.cpu)
                if role_resources is not None
                else None
            ),
            resource_view=resource_view,
            managed_sglang=managed_sglang,
        )
    except Exception as e:
        return None, [f"Failed to initialize {model.backend} candidates selector: {e}"]

    # Select candidates.
    narrowed_workers = _narrow_workers_for_gpu_memory_bands(
        workers, placed_gpu_memory_bands
    )
    candidates = await candidates_selector.select_candidates(narrowed_workers)
    candidates, candidate_band_messages = _filter_candidates_by_gpu_memory_bands(
        candidates,
        placed_gpu_memory_bands,
        all_workers,
        role,
        narrowed_workers=narrowed_workers,
    )
    messages.extend(candidate_band_messages)
    if (
        managed_sglang
        and candidates
        and not isinstance(candidates_selector, SGLangResourceFitSelector)
    ):
        from gpustack.policies.candidate_selectors.sglang_resource_fit_selector import (
            reserve_sglang_smg_ram,
        )

        candidates = reserve_sglang_smg_ram(candidates, candidates_selector)
        if not candidates:
            messages.append(
                f"The primary Worker requires an additional "
                f"{byte_to_gib(ROUTER_DEFAULT_MEMORY):g} GiB of RAM for SMG."
            )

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

    # Score candidates.
    from gpustack.scheduler import port_budget

    candidates, port_messages = await port_budget.filter_candidates(
        session, model, role, candidates, workers, model_instances, exclude_instance_id
    )
    messages.extend(port_messages)
    candidates = _prefer_cpu_retry_candidates(candidates, instance)
    candidate_scorers = [
        PlacementScorer(model, model_instances, resource_view=resource_view),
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

    # Pick the highest score candidate.
    candidate = pick_highest_score_candidate(candidates)

    # Collect messages.
    if candidate is None and len(workers) > 0:
        resource_fit_messages = candidates_selector.get_messages() or [
            "No workers meet the resource requirements."
        ]
        messages.extend(resource_fit_messages)
    elif candidate and (candidate.overcommit or cpu_only):
        messages.extend(candidates_selector.get_messages())

    # Return the candidate and messages.
    return candidate, messages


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
) -> bool:

    task_output = await calculate_gguf_model_resource_claim(
        model, offload=GPUOffloadEnum.Full, workers=workers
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

        gpus_per_replica_modified = set_model_gpus_per_replica(model)
        should_update = should_update or gpus_per_replica_modified

    return should_update


async def evaluate_diffusion_model(
    model: Model,
    workers: Optional[List[Worker]] = None,
):
    """
    Evaluate diffusion model and update model categories.

    Args:
        model: Model to evaluate
        workers: Optional list of workers (for LOCAL_PATH remote read)

    Returns:
        True if the model is a diffusion model, False otherwise
    """
    # vLLM/SGLang support Diffusers (image) models.
    # If the source (HF/ModelScope/Local Path) contains model_index.json with "_diffusers_version",
    # classify as IMAGE directly.
    if model.categories and CategoryEnum.IMAGE not in model.categories:
        return False

    hf_token = get_global_config().huggingface_token

    # For Hub sources and local files, use hub.py function
    if model.source in (SourceEnum.HUGGING_FACE, SourceEnum.MODEL_SCOPE):
        is_diffusers = await asyncio.wait_for(
            asyncio.to_thread(has_diffusers_model_index, model, token=hf_token),
            timeout=10,
        )
    # For LOCAL_PATH, try local first, then workers
    elif model.source == SourceEnum.LOCAL_PATH:
        # Try local read first
        is_diffusers = await asyncio.wait_for(
            asyncio.to_thread(has_diffusers_model_index, model, token=hf_token),
            timeout=10,
        )
        # If not found locally and workers are provided, query workers
        if not is_diffusers and workers:
            is_diffusers = await asyncio.wait_for(
                check_diffusers_model_index_from_workers(model, workers),
                timeout=10,
            )
    else:
        return False

    if is_diffusers:
        model.categories = [CategoryEnum.IMAGE]
        return True
    return False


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
) -> bool:
    """
    evaluate the model's pretrained config to determine its categories, meta and gpus_per_replica.
    Args:
        model: Model to evaluate.
        workers: Optional list of workers (for LOCAL_PATH).
        raise_raw: If True, raise the raw exception.
    Returns:
        True if the model's categories are updated, False otherwise.
    """
    # 1) try to evaluate as diffusion model
    try:
        is_image_category = await evaluate_diffusion_model(model, workers=workers)
        if is_image_category:
            return True
    except Exception:
        pass
    # 2) Check overrided architectures if specified in backend parameters.
    pretrained_config = None
    architectures = get_vllm_override_architectures(model)
    if not architectures:
        try:
            pretrained_config = await get_pretrained_config_with_workers(
                model,
                workers=workers,
            )
        except ValueError as e:
            # Skip value error exceptions and defaults to LLM catagory for certain cases.
            if should_skip_architecture_check(model):
                model.categories = model.categories or [CategoryEnum.LLM]
                return True

            if raise_raw:
                raise

            logger.debug(
                f"Failed to get config for model {model.name or model.readable_source}, ValueError: {e}"
            )
            raise simplify_auto_config_value_error(e)
        except (TimeoutError, asyncio.TimeoutError) as e:
            raise Exception(
                f"Timeout while getting config for model {model.name or model.readable_source}: {e}."
            )
        except Exception as e:
            raise Exception(
                f"Failed to get config for model {model.name or model.readable_source}: {e}"
            )

        architectures = getattr(pretrained_config, "architectures", []) or []
        if not architectures and not model.backend_version and not model.image_name:
            raise ValueError(f"Unrecognized architecture. {UNSUPPORTED_MODEL_REMEDY}")

    model_type = detect_model_type(architectures)

    # An unselected backend leaves custom deployment options open during search.
    # Apply the builtin architecture list only when vLLM is explicitly selected.
    # TODO : Additional checks for unsupported architectures for other backends.
    if (
        model.backend == BackendEnum.VLLM
        and model_type == CategoryEnum.UNKNOWN
        and not model.backend_version
        and not model.image_name
    ):
        raise ValueError(
            f"Unsupported architecture: {architectures}. {UNSUPPORTED_MODEL_REMEDY}"
        )

    meta_modified = False
    if not model.meta and (known_meta := get_model_meta(pretrained_config)):
        model.meta = known_meta
        meta_modified = True

    layout_config = await _pd_layout_config(model, pretrained_config, workers)
    pairing_factors = (
        []
        if should_skip_model_evaluation(model.env)
        else environment_pairing_factors(model, pretrained_config=layout_config)
    )
    pairing_error = next(
        (factor.message for factor in pairing_factors if factor.verdict == DIFFER),
        None,
    )
    if pairing_error:
        raise PDPairingError(pairing_error)
    meta_modified = (
        _record_pd_connector_variant(model, layout_config, architectures)
        or meta_modified
    )

    categories_modified = set_model_categories(model, model_type)
    gpus_per_replica_modified = set_model_gpus_per_replica(model)
    return categories_modified or gpus_per_replica_modified or meta_modified


def _pd_prefill_model(model: Union[Model, ModelSpec]):
    """Project metadata inputs without requiring a persisted deployment identity."""
    return role_effective_model(
        model.model_copy(
            update={
                "name": model.name or "model-evaluation",
                "owner_principal_id": (
                    model.owner_principal_id or _platform_principal_id()
                ),
            }
        ),
        "prefill",
    )


async def _pd_layout_config(
    model: Union[Model, ModelSpec], config, workers: Optional[List[Worker]]
):
    """Inspect source KV layout even when an architecture override supplies categories."""
    from gpustack.server.pd_mode_catalog import get_pd_mode

    if config is not None or not model.disaggregation:
        return config
    mode = get_pd_mode(model.disaggregation.mode)
    if not mode or (
        not mode.connector_variants
        and (
            should_skip_model_evaluation(model.env)
            or not environment_pairing_needs_config(model)
        )
    ):
        return config
    effective = _pd_prefill_model(model)
    try:
        return await get_pretrained_config_with_workers(
            effective,
            workers=workers,
        )
    except Exception:
        logger.debug(
            "Source KV layout unavailable for model %s; using the PD recipe fallback",
            model.name or model.readable_source,
        )
        return None


def _record_pd_connector_variant(
    model: Union[Model, ModelSpec], config, architectures: List[str]
) -> bool:
    """Pin a layout, including conservative fallbacks, to the deployment inputs."""
    import hashlib

    from gpustack.server.pd_mode_catalog import get_pd_mode
    from gpustack.utils.pd_connector import pd_connector_variant

    if not model.disaggregation:
        return False
    mode = get_pd_mode(model.disaggregation.mode)
    if not mode or not mode.connector_variants:
        return False
    effective = _pd_prefill_model(model)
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
    layout_config = config
    overrides = find_last_parameter(
        effective.backend_parameters, ["hf-overrides", "hf_overrides"]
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
            {"architectures": architectures, **base, **parsed}
            if parsed is not None
            else None
        )
    variant = pd_connector_variant(layout_config)
    # Override fragments cannot rule out hybrid fields in an unreadable source.
    if config is None and variant == "standard":
        variant = None
    # Members must keep one connector even if metadata becomes readable after
    # another member starts. The Ascend fallback supports both KV layouts.
    model.meta = {
        **meta,
        "pd_connector_variant": variant or mode.default_connector_variant,
        "pd_connector_variant_source": signature,
    }
    return True


def _parse_hf_overrides(raw: str) -> Optional[Dict]:
    """Return interpretable JSON overrides without rejecting other syntax."""
    try:
        values = json.loads(raw)
    except (TypeError, ValueError):
        return None
    return values if isinstance(values, dict) else None


def get_vllm_override_architectures(model: Model) -> List[str]:
    """
    Get the vLLM override architectures from the model's backend parameters.
    Args:
        model: Model to check.
    Returns:
        List of override architectures.
    """
    backend = get_backend(model)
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
        or not is_built_in_backend(model.backend)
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


def set_model_gpus_per_replica(model: Model) -> bool:
    """
    Set the model's gpu_selector.gpus_per_replica based on its gpu_selector.gpu_ids and backend parameters.
    Args:
        model: Model to set.
    Returns:
        True if the model's gpu_selector.gpus_per_replica is updated, False otherwise.
    """

    def calculate_gpus_per_replica(model: Model) -> int:
        if model.backend == BackendEnum.VOX_BOX.value:
            return 1

        replicas = model.replicas or 1
        gpus_per_replica = len(model.gpu_selector.gpu_ids) // replicas

        if should_skip_gpu_count_check(model):
            return gpus_per_replica

        # User-specified world size from backend parameters takes precedence.
        if model.backend_parameters is not None:
            selector_map = {
                BackendEnum.VLLM.value: VLLMResourceFitSelector,
                BackendEnum.ASCEND_MINDIE.value: AscendMindIEResourceFitSelector,
                BackendEnum.SGLANG.value: SGLangResourceFitSelector,
            }
            selector = selector_map.get(model.backend)
            world_size = None
            if selector:
                result = selector.get_world_size_from_backend_parameters(model)
                world_size, _ = result if result is not None else (None, None)
            if world_size and world_size > 0:
                return world_size

        # The largest power of 2 less than or equal to (total GPUs / replicas), used as the initial per-replica GPU count.
        return largest_power_of_2_leq(gpus_per_replica)

    if not model.gpu_selector or not model.gpu_selector.gpu_ids:
        return False

    if model.gpu_selector.gpus_per_replica and model.gpu_selector.gpus_per_replica > 0:
        return False

    gpus_per_replica = calculate_gpus_per_replica(model)
    model.gpu_selector.gpus_per_replica = gpus_per_replica
    try:
        flag_modified(model, "gpu_selector")
    except AttributeError:
        # Ignore if the given model is not a SQLModel instance.
        pass
    return True
