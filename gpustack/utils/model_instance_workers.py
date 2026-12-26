from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Set, Union

from gpustack_runner.runner import Runner, list_runners
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.validation.scheduler import EngineValidation
from gpustack.schemas.inference_backend import (
    is_built_in_backend,
    is_built_in_backend_custom_version,
)
from gpustack.schemas.models import (
    BackendEnum,
    DPRankPlacement,
    DistributedServerCoordinateModeEnum,
    Model,
    ModelBase,
    ModelConfigSnapshot,
    ModelInstance,
    ModelInstanceComponent,
    ModelInstanceLegacyStop,
    ModelInstanceBase,
    ModelInstanceWorkload,
    ModelInstanceWorkloadStateEnum,
    ModelInstanceMemberReport,
    ModelInstanceWorkloadObservation,
    ModelInstancePreparation,
    ModelInstanceStateEnum,
    ModelSpecBase,
    SGLangRoutingPlan,
    find_role,
    get_backend,
    get_engine_version,
    is_image_or_video_model,
    RoleNameEnum,
    RouterCPURejection,
    SleepPhaseEnum,
    SleepReasonEnum,
    SpeculativeAlgorithmEnum,
    member_worker_ids,
    role_effective_model,
    require_backend_family,
)
from gpustack.utils.command import (
    SGLangPDLaunch,
    find_bool_parameter,
    find_last_int_parameter,
    find_last_parameter,
    find_parameter,
    flatten_to_argv,
    sglang_run_command_args,
)
from gpustack.utils.motor_kv_conductor import KV_CONDUCTOR_ROLE

from gpustack.utils.inference_backend import resolve_backend_family_name
from gpustack.utils.vllm_topology import (
    normalize_vllm_parameters,
    vllm_executor_parameter,
)
from gpustack.schemas.config import ModelInstanceProxyModeEnum
from gpustack.schemas.workers import Worker, WorkerStateEnum

WORKLOAD_RESTART_COUNT_LABEL = "gpustack.ai/restart-count"
INFERENCE_HEALTH_CHECK_FAILED_MESSAGE = "Inference health check failed."
SMG_SERVER_UPGRADE_MESSAGE = (
    "SMG creation is blocked. Upgrade the Server to support Router attempts."
)


def maintenance_inference_path_unavailable(
    worker: Worker, *, via_worker_proxy: bool = False
) -> bool:
    """Check planned downtime against the transport the caller actually uses.

    The built-in inference API uses the Worker HTTP proxy even in DIRECT mode.
    """
    return worker.state == WorkerStateEnum.MAINTENANCE and (
        inference_proxy_unavailable(worker) or (via_worker_proxy and worker.unreachable)
    )


def inference_proxy_unavailable(worker: Worker) -> bool:
    """Check the proxy or tunnel on the worker's configured serving path."""
    proxy_mode = getattr(worker, "proxy_mode", None)
    if proxy_mode == ModelInstanceProxyModeEnum.TUNNEL:
        return worker.proxy_address is None or worker.unreachable
    if proxy_mode != ModelInstanceProxyModeEnum.WORKER:
        return False
    is_worker_proxy_ready = getattr(worker, "is_worker_proxy_ready", None)
    proxy_ready = (
        is_worker_proxy_ready()
        if callable(is_worker_proxy_ready)
        else getattr(getattr(worker, "status", None), "proxy_ready", None) is not False
    )
    return (
        worker.unreachable
        or not proxy_ready
        or (
            worker.state == WorkerStateEnum.MAINTENANCE
            and worker.maintenance is not None
            and worker.maintenance.worker_proxy_heartbeat_lost is True
        )
    )


def managed_workload_serving_apis(
    workload: ModelInstanceWorkload,
) -> List[Union[ModelInstanceComponent, DPRankPlacement]]:
    """Local APIs that admit inference traffic through this workload's worker."""
    component = workload.component
    if component is None:
        return [p for p in workload.dp_rank_placements if p.node_rank == 0]
    if component.kind in ("vllm_hybrid", "sglang_smg") and component.api_port:
        return [component]
    return []


def managed_worker_observed_ready(
    workloads: List[ModelInstanceWorkload], worker_id: int
) -> bool:
    local = [task for task in workloads if task.worker_id == worker_id]
    apis = [api for task in local for api in managed_workload_serving_apis(task)]
    return (
        bool(apis)
        and all(task.state == ModelInstanceWorkloadStateEnum.RUNNING for task in local)
        and all(api.ready for api in apis)
    )


def _int_worker_id(value: Any) -> Optional[int]:
    return value if type(value) is int else None


def distributed_servers_worker_ids(servers: Any) -> Set[int]:
    """Return all subordinate and managed-workload worker IDs in ``servers``."""
    if servers is None:
        return set()
    ids: Set[int] = set()
    if isinstance(servers, dict):
        subordinates = servers.get("subordinate_workers")
        workloads = servers.get("workloads")
    else:
        subordinates = getattr(servers, "subordinate_workers", None)
        workloads = getattr(servers, "workloads", None)
    for item in subordinates or ():
        wid = (
            item.get("worker_id")
            if isinstance(item, dict)
            else getattr(item, "worker_id", None)
        )
        wid = _int_worker_id(wid)
        if wid is not None:
            ids.add(wid)
    for item in workloads or ():
        wid = (
            item.get("worker_id")
            if isinstance(item, dict)
            else getattr(item, "worker_id", None)
        )
        wid = _int_worker_id(wid)
        if wid is not None:
            ids.add(wid)
    return ids


def model_instance_assigned_worker_ids(instance: Any) -> FrozenSet[int]:
    """Return every worker ID that owns a workload on ``instance``.

    Covers primary ``worker_id`` plus any subordinate or managed-workload
    entries inside ``distributed_servers``.
    """
    if instance is None:
        return frozenset()
    ids: Set[int] = set()
    if isinstance(instance, dict):
        worker_id = instance.get("worker_id")
        servers = instance.get("distributed_servers")
    else:
        worker_id = getattr(instance, "worker_id", None)
        servers = getattr(instance, "distributed_servers", None)
    worker_id = _int_worker_id(worker_id)
    if worker_id is not None:
        ids.add(worker_id)
    if servers is not None:
        ids.update(distributed_servers_worker_ids(servers))
    return frozenset(ids)


@dataclass(frozen=True)
class ModelInstanceWorkerMatch:
    is_main_worker: bool = False
    subordinate_worker_indexes: tuple[int, ...] = ()
    workload_indexes: tuple[int, ...] = ()

    @property
    def matched(self) -> bool:
        return (
            self.is_main_worker
            or bool(self.subordinate_worker_indexes)
            or bool(self.workload_indexes)
        )


def get_model_instance_worker_match(
    instance: ModelInstance,
    *,
    worker_name: Optional[str] = None,
    worker_id: Optional[int] = None,
) -> ModelInstanceWorkerMatch:
    workloads = get_model_instance_workloads(instance)
    # Managed ownership is fenced by persistent Worker IDs, not reusable names.
    if workloads is not None or model_instance_legacy_stop(instance) is not None:
        worker_name = None
    is_main_worker = False
    if worker_name is not None and instance.worker_name == worker_name:
        is_main_worker = True
    if worker_id is not None and instance.worker_id == worker_id:
        is_main_worker = True

    subordinate_worker_indexes = []
    subordinate_workers = (
        instance.distributed_servers.subordinate_workers
        if instance.distributed_servers
        and instance.distributed_servers.subordinate_workers
        else []
    )
    for index, subordinate_worker in enumerate(subordinate_workers):
        if worker_name is not None and subordinate_worker.worker_name == worker_name:
            subordinate_worker_indexes.append(index)
            continue
        if worker_id is not None and subordinate_worker.worker_id == worker_id:
            subordinate_worker_indexes.append(index)

    return ModelInstanceWorkerMatch(
        is_main_worker=is_main_worker,
        subordinate_worker_indexes=tuple(subordinate_worker_indexes),
        workload_indexes=tuple(
            index
            for index, item in enumerate(workloads or [])
            if item.worker_id == worker_id
        ),
    )


def get_model_instance_workloads(
    instance: ModelInstanceBase, worker_id: Optional[int] = None
) -> Optional[List[ModelInstanceWorkload]]:
    """Read the manifest without turning an empty managed list into legacy mode."""
    servers = instance.distributed_servers
    if (
        servers is None
        or getattr(
            servers,
            "orchestration_mode",
            "managed" if servers.workloads is not None else "legacy",
        )
        == "legacy"
    ):
        return None
    if worker_id is None:
        return servers.workloads
    return [item for item in servers.workloads if item.worker_id == worker_id]


def workload_topology(workloads: List[ModelInstanceWorkload]) -> Dict:
    return {
        item.name: (
            item.worker_id,
            (
                (
                    item.component.kind,
                    item.component.api_port,
                    item.component.metrics_port,
                    item.component.dp_size,
                    item.component.image,
                    item.component.router_version,
                    item.component.attempt,
                )
                if item.component
                else None
            ),
            {
                (placement.dp_rank, placement.node_rank): (
                    tuple(placement.gpu_indexes),
                    placement.api_port,
                )
                for placement in item.dp_rank_placements
            },
        )
        for item in workloads
    }


def has_group_recovery_layout(instance: ModelInstanceBase) -> bool:
    """Whether the allocation can carry a legacy recovery policy."""
    servers = instance.distributed_servers
    if (
        instance.role == 'router'
        or get_model_instance_workloads(instance) is not None
        or servers is None
        or servers.mode != DistributedServerCoordinateModeEnum.INITIALIZE_LATER
        or not servers.subordinate_workers
    ):
        return False
    backend = instance.backend
    return backend in (
        BackendEnum.VLLM,
        BackendEnum.SGLANG,
        BackendEnum.ASCEND_MINDIE,
    ) or (bool(backend) and not is_built_in_backend(backend))


def independent_recovery_backend(
    instance: ModelInstanceBase, model: Model, *, backend_family: Optional[str] = None
) -> BackendEnum:
    """Select the recovery rules for the independent backend assigned to this member."""
    role = find_role(model, instance.role)
    backend = get_backend(model, role)
    if backend != instance.backend or instance.role == RoleNameEnum.ROUTER.value:
        return BackendEnum.CUSTOM
    family = require_backend_family(backend, backend_family)
    if family in (BackendEnum.VLLM, BackendEnum.SGLANG):
        return BackendEnum(family)
    return BackendEnum.CUSTOM


def needs_recovery_launch_check(
    instance: ModelInstanceBase,
    model: Optional[Model] = None,
    *,
    backend_family: Optional[str] = None,
) -> bool:
    """Keep launch fences for supported engines and unclassified legacy rounds."""
    if not has_group_recovery_layout(instance):
        return False
    servers = instance.distributed_servers
    if (
        servers.recovery_backend == BackendEnum.CUSTOM
        and servers.group_recovery is False
        and servers.legacy_stop is None
    ):
        # A family edit on an existing allocation must still reach the launch check.
        return (
            model is not None
            and independent_recovery_backend(
                instance, model, backend_family=backend_family
            )
            != BackendEnum.CUSTOM
        )
    return True


async def requires_group_recovery_for_model(
    session: AsyncSession,
    instance: ModelInstanceBase,
    model: Model,
    *,
    cached: bool = True,
) -> bool:
    """Resolve the scoped engine for legacy rounds without a stored policy."""
    family = None
    if (
        has_group_recovery_layout(instance)
        and instance.distributed_servers.group_recovery is None
        and model_instance_legacy_stop(instance) is None
        and not is_built_in_backend(instance.backend)
    ):
        role = find_role(model, instance.role)
        backend = get_backend(model, role)
        if instance.role != "router" and backend == instance.backend:
            family = await resolve_backend_family_name(
                session,
                backend,
                getattr(model, "owner_principal_id", None),
                cached=cached,
            )
    return requires_group_recovery(instance, model, backend_family=family)


def requires_group_recovery(
    instance: ModelInstanceBase,
    model: Optional[Model] = None,
    *,
    backend_family: Optional[str] = None,
) -> bool:
    """Identify fixed-topology groups whose members must initialize together."""
    if not has_group_recovery_layout(instance):
        return False
    if model_instance_legacy_stop(instance) is not None:
        return True
    if instance.distributed_servers.group_recovery is not None:
        return instance.distributed_servers.group_recovery
    config = getattr(instance, 'model_config_snapshot', None)
    identity = getattr(config, 'launch_identity', None)
    if identity is not None and (
        identity.instance_id,
        identity.worker_id,
        identity.restart_count,
    ) != (instance.id, instance.worker_id, instance.restart_count or 0):
        config = None
    effective = (
        role_effective_model(model, instance.role) if model is not None else None
    )
    if config is None:
        config = effective
    if effective is not None and get_backend(effective) != instance.backend:
        backend_family = instance.backend
    if (
        model is None
        and backend_family is None
        and not is_built_in_backend(instance.backend)
    ):
        # Without a model or a recorded policy this caller cannot classify the engine.
        return False
    return calculate_group_recovery_policy(
        instance, config, backend_family=backend_family
    )


def calculate_group_recovery_policy(
    instance: ModelInstanceBase,
    config: Optional[Union[ModelBase, ModelConfigSnapshot]],
    *,
    backend_family: Optional[str] = None,
) -> bool:
    """Calculate the engine's policy for an eligible layout and launch config."""
    backend = instance.backend
    if backend not in (BackendEnum.VLLM, BackendEnum.SGLANG, BackendEnum.ASCEND_MINDIE):
        backend = require_backend_family(backend, backend_family)
        if backend not in (BackendEnum.VLLM, BackendEnum.SGLANG):
            return False
    parameters = config.backend_parameters if config is not None else []
    if backend == BackendEnum.VLLM:
        parameters = normalize_vllm_parameters(parameters)
        if any(
            find_bool_parameter(parameters, [flag], last_wins=True, tokenized=True)
            for flag in ('enable-fault-tolerance', 'enable-elastic-ep')
        ):
            return False
        return vllm_executor_parameter(parameters, tokenized=True) in (
            None,
            'mp',
            'ray',
        )
    return not (
        backend == BackendEnum.SGLANG
        and find_parameter(parameters, ['elastic-ep-backend'])
    )


def build_member_state_report(
    instance: ModelInstanceBase, worker_id: int, **fields
) -> ModelInstanceMemberReport:
    """Report explicit local runtime fields against the observed instance round."""
    for key in list(fields):
        if key.startswith('distributed_servers.subordinate_workers.'):
            subordinate = fields.pop(key)
            if subordinate.worker_id != worker_id:
                raise ValueError('A Worker may only report its own state')
            fields.update(
                {
                    name: getattr(subordinate, name)
                    for name in ('state', 'state_message', 'pid', 'ports', 'arguments')
                }
            )
    preparation = {
        key: fields.pop(key)
        for key in list(fields)
        if key in ModelInstancePreparation.model_fields
    }
    if preparation:
        fields['preparation'] = ModelInstancePreparation(**preparation)
    return ModelInstanceMemberReport(
        restart_count=instance.restart_count or 0, **fields
    )


def worker_workload_report(instance, worker_id, workloads, **fields):
    """Send topology only for registration; retain Server intent in its snapshot."""
    local = get_model_instance_workloads(instance, worker_id) or []
    if local and workload_topology(local) == workload_topology(workloads):
        return ModelInstanceMemberReport(
            restart_count=instance.restart_count or 0,
            observations=[
                ModelInstanceWorkloadObservation(
                    name=item.name,
                    state=item.state,
                    rank_readiness={
                        p.dp_rank: p.ready
                        for p in item.dp_rank_placements
                        if p.node_rank == 0
                    },
                    component_ready=item.component.ready if item.component else None,
                    component_attempt=(
                        item.component.attempt if item.component else None
                    ),
                )
                for item in workloads
            ],
            **fields,
        )
    payload = []
    for item in workloads:
        value = item.model_dump()
        if value['component'] is not None:
            for key in ('stop_requested', 'last_restart_time'):
                value['component'].pop(key)
        payload.append(value)
    return ModelInstanceMemberReport(
        restart_count=instance.restart_count or 0, workloads=payload, **fields
    )


def model_instance_legacy_stop(
    instance: ModelInstanceBase,
) -> Optional[ModelInstanceLegacyStop]:
    servers = getattr(instance, "distributed_servers", None)
    return getattr(servers, "legacy_stop", None)


def router_cpu_rejection(
    instance: Optional[ModelInstanceBase],
) -> Optional[RouterCPURejection]:
    if getattr(instance, "role", None) != RoleNameEnum.ROUTER.value:
        return None
    return getattr(
        getattr(instance, "distributed_servers", None), "router_cpu_rejection", None
    )


def router_cpu_rejection_message(message: Optional[str]) -> Optional[str]:
    """Recognize kubelet CPU admission failures in a runtime state message."""
    if not message:
        return None
    if message == "OutOfcpu" or message.startswith("OutOfcpu:"):
        return message
    # The Kubernetes runtime exposes the Pod's message, not its reason field.
    detail = message.removeprefix("Pod was rejected: ")
    if detail.startswith("Node didn't have enough resource: cpu,"):
        return f"OutOfcpu: {message}"
    return None


def has_model_instance_stop_barrier(instance: ModelInstanceBase) -> bool:
    return (
        get_model_instance_workloads(instance) is not None
        or model_instance_legacy_stop(instance) is not None
    )


def requires_model_instance_stop_barrier(instance: ModelInstanceBase) -> bool:
    """Retain physical stop confirmation for PD groups and guarded legacy peers."""
    return bool(
        instance.group_id or instance.role or model_instance_legacy_stop(instance)
    ) and (has_model_instance_stop_barrier(instance))


def worker_supports_model_instance_workloads(worker: Worker) -> bool:
    """Require a bound Worker identity for managed workloads."""
    return bool(worker.system_principal_id)


def worker_supports_non_model_workload(worker: Worker) -> bool:
    """Require explicit support for non-model container resource settings."""
    status = getattr(worker, "status", None)
    return getattr(status, "supports_non_model_workload", False) is True


def model_requires_managed_worker_binding(
    instances: Iterable[ModelInstanceBase], model_id: int
) -> bool:
    """Include legacy members when their model participates in managed stopping."""
    return any(
        instance.model_id == model_id and has_model_instance_stop_barrier(instance)
        for instance in instances
    )


def assigned_managed_workload_worker_ids(
    instances: Iterable[ModelInstanceBase],
) -> Set[int]:
    """Find assigned cohorts without treating unplaced pending rows as admission."""
    instances = list(instances)
    models = {
        instance.model_id
        for instance in instances
        if has_model_instance_stop_barrier(instance) and member_worker_ids(instance)
    }
    return {
        worker_id
        for instance in instances
        if instance.model_id in models
        for worker_id in member_worker_ids(instance)
    }


def model_instance_workloads_stopped(
    instance: ModelInstanceBase,
    *,
    retired_worker_ids: Optional[Set[int]] = None,
) -> bool:
    """Check stop reports, allowing explicitly retired Worker ownership."""
    retired_worker_ids = retired_worker_ids or set()
    guard = model_instance_legacy_stop(instance)
    if guard is not None:
        confirmed = set(guard.confirmed_worker_ids) | (
            retired_worker_ids & set(guard.worker_ids)
        )
        return (
            (instance.restart_count or 0) == guard.restart_count
            and set(member_worker_ids(instance)) == set(guard.worker_ids)
            and confirmed == set(guard.worker_ids)
        )
    workloads = get_model_instance_workloads(instance)
    return workloads is not None and all(
        item.state == ModelInstanceWorkloadStateEnum.STOPPED
        or item.worker_id in retired_worker_ids
        for item in workloads
    )


def managed_instance_update(
    instance: ModelInstance, **fields
) -> ModelInstanceMemberReport:
    """Build a narrow Worker report rather than rewriting an instance snapshot."""
    preparation = None
    if fields.get("state") == ModelInstanceStateEnum.INITIALIZING:
        fields.pop("state")
        preparation = ModelInstancePreparation(
            **{
                key: fields.pop(key)
                for key in list(fields)
                if key in ModelInstancePreparation.model_fields
            }
        )
    return ModelInstanceMemberReport(
        restart_count=instance.restart_count or 0,
        preparation=preparation,
        **fields,
    )


@dataclass(frozen=True)
class ModelInstanceTarget:
    model_id: int
    instance_id: int
    dp_rank: Optional[int] = None
    worker_id: Optional[int] = None


@dataclass(frozen=True)
class ModelInstanceEndpoint:
    model_id: int
    instance_id: int
    worker_id: int
    port: int
    restart_count: Optional[int] = None
    dp_rank: Optional[int] = None
    component: Optional[str] = None
    attempt: Optional[int] = None
    instance_name: Optional[str] = field(default=None, compare=False)
    local_host: Optional[str] = field(default=None, compare=False)
    restrict_paths: bool = field(default=False, compare=False)

    @property
    def registry_name(self) -> str:
        name = f"model-{self.model_id}-{self.instance_id}"
        if self.component == "vllm_hybrid":
            return name + f"-w{self.worker_id}"
        if self.dp_rank is not None:
            name += f"-dp{self.dp_rank}"
        return name


@dataclass(frozen=True)
class ModelInstanceMetricsSource:
    """One real exposition listener and its current task ownership."""

    instance_id: int
    model_id: int
    worker_id: int
    restart_count: int
    workload_name: str
    kind: str
    api_port: int
    metrics_port: int
    dp_rank: Optional[int] = None
    attempt: Optional[int] = None
    gpu_indexes: tuple[int, ...] = ()
    workload_state: Optional[str] = None
    ready: Optional[bool] = None
    stop_requested: bool = False
    dp_size: Optional[int] = None

    @property
    def name(self) -> str:
        if self.dp_rank is not None:
            return f"{self.workload_name}/main-{self.dp_rank}"
        return self.workload_name or self.kind


def is_motor_metrics_router(instance: ModelInstanceBase) -> bool:
    return (
        getattr(instance, 'role', None) == 'router'
        and getattr(instance, 'backend', None) == 'MindIE-Motor'
    )


def model_instance_metrics_source_inventory(
    instance: ModelInstanceBase,
) -> List[ModelInstanceMetricsSource]:
    """Describe registered listeners, including tasks not currently scrape-ready."""
    if model_instance_legacy_stop(instance) is not None:
        return []
    common = dict(
        instance_id=instance.id,
        model_id=instance.model_id,
        restart_count=instance.restart_count or 0,
    )
    if instance.role == KV_CONDUCTOR_ROLE or is_motor_metrics_router(instance):
        kind = 'kv_conductor' if instance.role == KV_CONDUCTOR_ROLE else 'motor_router'
        band = (instance.named_ports or {}).get('prometheus')
        prometheus_port = (
            band.get('base') if isinstance(band, dict) else getattr(band, 'base', None)
        )
        metrics_port = instance.port if kind == 'kv_conductor' else prometheus_port
        if (
            not instance.worker_id
            or not instance.port
            or type(metrics_port) is not int
            or not 0 < metrics_port <= 65535
        ):
            return []
        return [
            ModelInstanceMetricsSource(
                **common,
                worker_id=instance.worker_id,
                workload_name='',
                kind=kind,
                api_port=instance.port,
                metrics_port=metrics_port,
            )
        ]
    workloads = get_model_instance_workloads(instance)
    if workloads is None and (not instance.worker_id or not instance.ports):
        return []
    if workloads is None:
        band = (instance.named_ports or {}).get("prometheus")
        metrics_port = (
            band.get("base") if isinstance(band, dict) else getattr(band, "base", None)
        ) or instance.ports[0]
        return [
            ModelInstanceMetricsSource(
                **common,
                worker_id=instance.worker_id,
                workload_name="",
                kind="legacy",
                api_port=instance.port or instance.ports[0],
                metrics_port=metrics_port,
            )
        ]
    sources = []
    for task in workloads:
        component = task.component
        task_fields = dict(
            worker_id=task.worker_id,
            workload_name=task.name,
            workload_state=getattr(task.state, "value", task.state),
        )
        if component is not None:
            if component.api_port is None:
                continue
            sources.append(
                ModelInstanceMetricsSource(
                    **common,
                    **task_fields,
                    kind=component.kind,
                    api_port=component.api_port,
                    metrics_port=component.metrics_port or component.api_port,
                    attempt=(
                        component.attempt if component.kind == "sglang_smg" else None
                    ),
                    ready=component.ready,
                    stop_requested=component.stop_requested,
                    dp_size=component.dp_size,
                )
            )
            continue
        sources.extend(
            ModelInstanceMetricsSource(
                **common,
                **task_fields,
                kind="vllm_engine",
                api_port=placement.api_port,
                metrics_port=placement.api_port,
                dp_rank=placement.dp_rank,
                gpu_indexes=tuple(sorted(placement.gpu_indexes)),
                ready=placement.ready,
            )
            for placement in task.dp_rank_placements
            if placement.node_rank == 0 and placement.api_port
        )
    return sources


def model_instance_metrics_sources(
    instance: ModelInstanceBase,
) -> List[ModelInstanceMetricsSource]:
    """Read only current scrape-ready main APIs, independently of group health."""
    if (
        instance.state
        not in (
            ModelInstanceStateEnum.RUNNING,
            ModelInstanceStateEnum.STARTING,
            ModelInstanceStateEnum.ERROR,
        )
        or instance.draining_since is not None
    ):
        return []
    return [
        source
        for source in model_instance_metrics_source_inventory(instance)
        if (
            instance.state == ModelInstanceStateEnum.RUNNING
            if source.kind in ("legacy", "motor_router", "kv_conductor")
            else source.workload_state == ModelInstanceWorkloadStateEnum.RUNNING
            and source.ready
            and not source.stop_requested
        )
    ]


@dataclass(frozen=True)
class ModelInstanceMetricsPlacement:
    source: ModelInstanceMetricsSource
    worker_id: int
    workload_name: str
    gpu_index: int
    node_rank: Optional[int] = None


def model_instance_metrics_placements(
    instance: ModelInstanceBase,
    sources: List[ModelInstanceMetricsSource],
    model: Optional[Model] = None,
) -> List[ModelInstanceMetricsPlacement]:
    """Associate allocated devices with real sources, never with token samples."""
    workloads = get_model_instance_workloads(instance)
    hybrid = {s.worker_id: s for s in sources if s.kind == "vllm_hybrid"}
    if hybrid:
        return _hybrid_metrics_placements(instance, workloads, hybrid)
    ranks = {s.dp_rank: s for s in sources if s.kind == "vllm_engine"}
    if ranks:
        return [
            ModelInstanceMetricsPlacement(
                ranks[p.dp_rank], task.worker_id, task.name, index, p.node_rank
            )
            for task in workloads
            for p in task.dp_rank_placements
            if p.dp_rank in ranks
            for index in sorted(set(p.gpu_indexes))
        ]
    shared = [s for s in sources if s.kind in ("legacy", "sglang_engine")]
    if len(shared) != 1:
        return []
    source = shared[0]
    allocations = {instance.worker_id: set(instance.gpu_indexes or [])}
    servers = instance.distributed_servers
    for worker in (servers.subordinate_workers or []) if servers else []:
        if worker.worker_id is not None:
            allocations.setdefault(worker.worker_id, set()).update(
                worker.gpu_indexes or []
            )
    task_names = {
        w.worker_id: w.name
        for w in workloads or []
        if w.component is not None and w.component.kind == "sglang_engine"
    }
    return [
        ModelInstanceMetricsPlacement(
            source, worker_id, task_names.get(worker_id, ""), index
        )
        for worker_id, indexes in allocations.items()
        if worker_id is not None
        for index in sorted(indexes)
    ]


def _hybrid_metrics_placements(instance, workloads, sources):
    """Reuse the launch topology to attach every device to its shared API."""
    from gpustack.utils.vllm_topology import (
        managed_lb_parallelism,
        external_lb_fragments,
        vllm_lb_mode,
    )

    from gpustack.schemas.models import ModelInstanceLaunchIdentity

    snapshot = instance.model_config_snapshot
    launch = ModelInstanceLaunchIdentity.from_instance(instance)
    if snapshot is None or launch is None or snapshot.launch_identity != launch:
        return []
    members = [instance] + list(instance.distributed_servers.subordinate_workers or [])
    counts = [len(member.gpu_indexes or []) for member in members]
    try:
        parameters = snapshot.backend_parameters
        if vllm_lb_mode(parameters) != "hybrid":
            return []
        topology = managed_lb_parallelism(parameters, counts)
    except ValueError:
        return []
    tasks = {task.worker_id: task.name for task in workloads or []}
    return [
        ModelInstanceMetricsPlacement(
            sources[members[fragment.main_worker_index].worker_id],
            member.worker_id,
            tasks.get(member.worker_id, ""),
            member.gpu_indexes[position],
            fragment.node_rank,
        )
        for worker_index, member in enumerate(members)
        for fragment in external_lb_fragments(counts, topology, worker_index)
        if members[fragment.main_worker_index].worker_id in sources
        for position in fragment.positions
    ]


def parse_model_instance_target(destination: str) -> ModelInstanceTarget:
    """Parse a registry identity, never a user-supplied IP or port."""
    match = re.fullmatch(
        r"model-(\d+)-(\d+)(?:-dp(\d+)|-w([1-9]\d*))?\.(?:static|dns)",
        destination,
    )
    if match is None:
        raise ValueError("Invalid model destination")
    return ModelInstanceTarget(
        *[int(v) if v is not None else None for v in match.groups()]
    )


def is_resting(instance: ModelInstanceBase) -> bool:
    """Whether an instance sleeps and nobody is waking it.

    It still has its devices, but its deployment does not count on it. One that
    was lost in its sleep stays in this state until it is removed.
    """
    status = getattr(instance, "sleep_status", None)
    return status is not None and status.phase != SleepPhaseEnum.WAKING


def residual_claim(instance: ModelInstanceBase) -> Optional[int]:
    """GPU memory an engine holds that sleeps for the others of its pool.

    Until its Worker has measured that, it counts with all it claimed, and so it
    does from the moment it is woken.

    Returns:
        The bytes, None for every instance that holds what it claims.
    """
    status = getattr(instance, "sleep_status", None)
    if (
        status is None
        or status.reason != SleepReasonEnum.POOL
        or status.phase != SleepPhaseEnum.ASLEEP
    ):
        return None
    return status.residual_vram_bytes


def fills_place(instance: ModelInstanceBase) -> bool:
    """Whether an instance counts towards the replicas its deployment wants."""
    return instance.draining_since is None and not is_resting(instance)


def accepts_routed_requests(instance: ModelInstanceBase) -> bool:
    """Whether an instance serves requests that were already sent its way.

    A draining instance takes no new traffic and still finishes requests; one
    whose stop was requested does not.
    """
    if instance.draining_since is None:
        return True
    servers = instance.distributed_servers
    return servers is None or not (
        servers.stop_requested or servers.legacy_stop is not None
    )


def model_instance_endpoints(
    instance: ModelInstanceBase, *, include_draining: bool = False
) -> List[ModelInstanceEndpoint]:
    """Publish a complete managed generation as one serving/recovery unit.

    External mode exposes multiple APIs, but its surviving tasks are stopped
    together when the generation fails. Withdraw all APIs during that recovery
    so requests cannot enter siblings that are about to stop.

    Args:
        instance: The instance to read.
        include_draining: Also return the endpoints of a draining instance (see
            `accepts_routed_requests`).
    """
    if (
        instance.state != ModelInstanceStateEnum.RUNNING
        or (instance.draining_since is not None and not include_draining)
        or not accepts_routed_requests(instance)
    ):
        return []
    workloads = get_model_instance_workloads(instance)
    if workloads is None:
        # The reservation list may start with a connector port.
        port = instance.port or (instance.ports or [None])[0]
        return (
            [
                ModelInstanceEndpoint(
                    instance.model_id, instance.id, instance.worker_id, port
                )
            ]
            if port and instance.worker_id
            else []
        )
    pending = (
        set(instance.distributed_servers.maintenance_pending_worker_ids)
        if instance.distributed_servers is not None
        else set()
    )
    if workloads and workloads[0].component is not None:
        if workloads[0].component.kind == "vllm_hybrid":
            members = set(member_worker_ids(instance))
            if (
                len(workloads) != len(members)
                or {w.worker_id for w in workloads} != members
                or any(
                    w.component is None
                    or w.component.kind != "vllm_hybrid"
                    or w.state != ModelInstanceWorkloadStateEnum.RUNNING
                    for w in workloads
                )
            ):
                return []
            apis = [w for w in workloads if w.component.api_port is not None]
            if not apis or any(
                not w.component.ready and w.worker_id not in pending for w in apis
            ):
                return []
            return [
                ModelInstanceEndpoint(
                    instance.model_id,
                    instance.id,
                    w.worker_id,
                    w.component.api_port,
                    instance.restart_count or 0,
                    component="vllm_hybrid",
                )
                for w in apis
                if w.worker_id not in pending
            ]
        # Engine failure retires the full generation; SMG-only recovery retains
        # the Engines but withholds the router until its complete set is ready.
        engines = ready_sglang_engine_workloads(instance)
        smgs = [
            w
            for w in workloads
            if w.component is not None and w.component.kind == "sglang_smg"
        ]
        if (
            not engines
            or len(smgs) != 1
            or smgs[0].worker_id != instance.worker_id
            or smgs[0].worker_id in pending
            or smgs[0].state != ModelInstanceWorkloadStateEnum.RUNNING
            or not smgs[0].component.ready
            or smgs[0].component.stop_requested
        ):
            return []
        smg = smgs[0].component
        return [
            ModelInstanceEndpoint(
                instance.model_id,
                instance.id,
                instance.worker_id,
                smg.api_port,
                instance.restart_count or 0,
                component="sglang_smg",
                attempt=smg.attempt,
            )
        ]
    if (
        not workloads
        or {w.worker_id for w in workloads} != set(member_worker_ids(instance))
        or any(w.state != ModelInstanceWorkloadStateEnum.RUNNING for w in workloads)
    ):
        return []
    mains = [
        (w.worker_id, p)
        for w in workloads
        for p in w.dp_rank_placements
        if p.node_rank == 0
    ]
    ranks = {p.dp_rank for w in workloads for p in w.dp_rank_placements}
    if (
        {p.dp_rank for _, p in mains} != ranks
        or len(mains) != len(ranks)
        or any(not p.ready and worker_id not in pending for worker_id, p in mains)
    ):
        return []
    return [
        ModelInstanceEndpoint(
            instance.model_id,
            instance.id,
            worker_id,
            p.api_port,
            instance.restart_count or 0,
            p.dp_rank,
        )
        for worker_id, p in sorted(mains, key=lambda item: item[1].dp_rank)
        if worker_id not in pending
    ]


def resolve_model_instance_endpoint(
    instance: ModelInstanceBase,
    target: ModelInstanceTarget,
    *,
    worker_id: Optional[int] = None,
) -> ModelInstanceEndpoint:
    """Resolve a stable identity against the currently available endpoints.

    The sender has chosen the instance already, and learns of a withdrawal later
    than this side does. A draining instance therefore still resolves: it serves
    until its stop is requested.
    """
    if instance.id != target.instance_id or instance.model_id != target.model_id:
        raise ValueError("Model destination identity mismatch")
    endpoints = model_instance_endpoints(instance, include_draining=True)
    if target.dp_rank is None and target.worker_id is None:
        endpoints = endpoints if len(endpoints) == 1 else []
    elif target.worker_id is not None:
        endpoints = [
            endpoint
            for endpoint in endpoints
            if endpoint.component == "vllm_hybrid"
            and endpoint.worker_id == target.worker_id
        ]
    else:
        endpoints = [
            endpoint for endpoint in endpoints if endpoint.dp_rank == target.dp_rank
        ]
    for endpoint in endpoints:
        if worker_id is None or endpoint.worker_id == worker_id:
            return endpoint
    raise ValueError(
        "Model destination is unavailable, ambiguous or belongs to another Worker"
    )


SGLANG_SMG_POLICIES = frozenset(
    ('random', 'round_robin', 'cache_aware', 'power_of_two', 'manual')
)
_SGLANG_RANK_ALIASES = frozenset(('least_in_flight', 'round_robin'))
SGLANG_NATIVE_RANK_POLICIES = _SGLANG_RANK_ALIASES | {'least_tokens'}
_SGLANG_ENGINE_POLICIES = frozenset(('cache_aware', 'session_aware'))
_SGLANG_ROUTER_OPTIONS = frozenset(
    ('--policy', '--dp-rank-policy', '--chat-routing', '--session-id-header')
)
SGLANG_ROUTING_PUBLISHER_NODE_ERROR = (
    'SGLang cache_aware and least_tokens routing require all publishing ranks '
    'on one worker. Use a single worker per instance or choose a rank policy '
    'without KV Events.'
)
SGLANG_MULTI_NODE_DP_ERROR = (
    'SGLang does not support multi-node data parallelism with independent DP ranks. '
    'Use one worker per instance or set --dp-size=1 and increase the replica count.'
)
SGLANG_UNKNOWN_COMMAND_ROUTER = (
    'GPUStack cannot identify the Router in this custom SGLang image. '
    'With DP ranks declared only in the command, the Engine handles routing '
    'without a managed Router or Router metrics. Select a known GPUStack Runner '
    'image to use managed routing.'
)


def sglang_parallelism(parameters: Optional[List[str]]) -> tuple[int, int, bool]:
    """Read routing-rank count, EP size and DPA intent from native options."""
    return _sglang_parallelism(flatten_to_argv(parameters), include_ep=True)


def sglang_routing_ranks(argv: List[str]) -> tuple[int, bool]:
    """Read only the routing dimensions of an already tokenized launch command."""
    ranks, _, attention = _sglang_parallelism(argv, include_ep=False)
    return ranks, attention


def _sglang_parallelism(
    tokens: List[str], *, include_ep: bool, allow_placeholders: bool = False
) -> tuple[int, int, bool]:
    aliases = {
        '--data-parallel-size': 'dp',
        '--dp-size': 'dp',
        '--dp': 'dp',
        '--attn-dp-size': 'attention_dp',
        '--attention-data-parallel-size': 'attention_dp',
        '--expert-parallel-size': 'ep',
        '--ep-size': 'ep',
        '--ep': 'ep',
    }
    options = []
    attention = False
    index = 0
    while index < len(tokens):
        key, separator, value = tokens[index].partition('=')
        if key in aliases:
            if not separator:
                index += 1
                value = tokens[index] if index < len(tokens) else ''
            options.append((aliases[key], (key, value)))
        elif key == '--enable-dp-attention':
            if separator:
                raise ValueError('--enable-dp-attention is a flag without a value')
            attention = True
        index += 1
    # Validate every explicit size for ordinary callers. When sizing a publisher
    # band, only the effective DP widths must be known before placement.
    if not include_ep:
        effective = dict(options)
        effective.pop('ep', None)
        options = effective.items()
    values = {'dp': 1, 'attention_dp': 1, 'ep': 1}
    for name, (key, value) in options:
        if allow_placeholders and '{{' in value:
            # Worker-local variables have no value before GPU selection.
            continue
        try:
            number = int(value)
        except ValueError as exc:
            raise ValueError(f'{key} requires a positive integer') from exc
        if number < 1:
            raise ValueError(f'{key} requires a positive integer')
        values[name] = number
    return (
        values['dp'] * values['attention_dp'],
        values['ep'],
        attention or values['attention_dp'] > 1,
    )


SGLANG_SPECULATIVE_ALGORITHM_MAPPING = {
    SpeculativeAlgorithmEnum.EAGLE3: "EAGLE3",
    SpeculativeAlgorithmEnum.MTP: "EAGLE",  # SGLang uses "EAGLE" for MTP
    SpeculativeAlgorithmEnum.NGRAM: "NGRAM",
}


def sglang_algorithm_name(algorithm: Optional[str]) -> Optional[str]:
    """Use the same algorithm name for SGLang memory estimates and launch."""
    if not algorithm:
        return None
    return SGLANG_SPECULATIVE_ALGORITHM_MAPPING.get(algorithm, algorithm.upper())


def sglang_speculative_algorithm(model: ModelBase) -> Optional[str]:
    """Resolve the effective SGLang speculative algorithm name.

    User ``--speculative-algorithm`` flags in ``backend_parameters`` take
    precedence over ``speculative_config``, matching launch-time argv ordering
    where user parameters are appended last. Returns an uppercased algorithm
    name, or ``None`` when speculative decoding is not enabled.
    """
    algorithm = find_last_parameter(model.backend_parameters, ["speculative-algorithm"])
    if algorithm:
        return algorithm.upper()
    speculative_config = getattr(model, "speculative_config", None)
    if not speculative_config or not speculative_config.enabled:
        return None
    return sglang_algorithm_name(speculative_config.algorithm)


def explicit_sglang_runner(
    model: Model, *, backend_family: Optional[str] = None
) -> Optional[Runner]:
    """Use an exact catalog image only when platforms agree on SMG support."""
    if (
        not model.image_name
        or (backend_family or get_backend(model)).lower() != BackendEnum.SGLANG.lower()
        or model.disaggregation is not None
        or is_image_or_video_model(model)
    ):
        return None
    return sglang_runner_for_image(model.image_name)


def sglang_runner_for_image(image: str) -> Optional[Runner]:
    """Match an original image reference before the Worker maps its registry."""
    reference = image.removeprefix("docker.io/")
    matches = [
        row
        for row in list_runners(service="sglang")
        if row.docker_image and row.docker_image.removeprefix("docker.io/") == reference
    ]
    # An unprobed image (None) differs from a probe with no Router package.
    packages = ("sglang", "sgl-router", "sglang-router")
    signatures = {
        (
            row.service_version,
            (
                None
                if row.dependencies is None
                else tuple(row.dependencies.get(k) for k in packages)
            ),
        )
        for row in matches
    }
    return matches[0] if len(signatures) == 1 else None


def sglang_runner_version(
    model: Model, *, backend_family: Optional[str] = None
) -> Optional[str]:
    """Use the explicit image's version without changing the deployment spec."""
    if runner := explicit_sglang_runner(model, backend_family=backend_family):
        return runner.service_version
    version = get_engine_version(model)
    if not version:
        return None
    image = model.image_name
    if image == getattr(model, "_frozen_pd_runner_image", None):
        image = None
    if is_built_in_backend_custom_version(BackendEnum.SGLANG, version, image):
        return None
    return version


def is_native_sglang_version(version: Optional[str]) -> bool:
    """SGLang 1.0 Runner images bundle the standalone sgl-router binary."""
    from gpustack.utils.version import version_in_range

    return bool(version) and version_in_range(version, '>=1.0.0') is True


def uses_native_sglang_router(
    model: Model, *, backend_family: Optional[str] = None
) -> bool:
    """Plan for native routing only for a known Runner version."""
    return (
        model.disaggregation is None
        and not is_image_or_video_model(model)
        and is_native_sglang_version(
            sglang_runner_version(model, backend_family=backend_family)
        )
    )


def validate_sglang_diffusion_version(
    model: Model, validation: EngineValidation
) -> None:
    from gpustack.utils.version import version_in_range

    version = sglang_runner_version(model)
    if version is not None and version_in_range(version, "<0.5.5") is True:
        validation.check(
            "SGLang versions before 0.5.5 do not support Diffusion models."
        )


def _sglang_attention_sizes(
    argv: List[str], *, native: bool, validation: EngineValidation
) -> tuple[int, int, int]:
    """Read independent replicas and the attention DP and CP widths within TP."""
    dp = (
        find_last_int_parameter(
            argv, ['dp', 'dp-size', 'data-parallel-size'], tokenized=True
        )
        or 1
    )
    attn_dp = find_last_int_parameter(
        argv, ['attn-dp-size', 'attention-data-parallel-size'], tokenized=True
    )
    if attn_dp is None:
        attn_dp = 1
    if any(arg.partition('=')[0] == '--enable-dp-attention' for arg in argv):
        if native:
            hint = (
                f'Replace --dp-size {dp} --enable-dp-attention with --attn-dp-size {dp}.'
                if dp > 1 and attn_dp == 1
                else 'Remove --enable-dp-attention.'
            )
            validation.check(f'SGLang 1.0 no longer accepts this flag. {hint}')
        elif attn_dp == 1:
            # Before 1.0 the legacy flag moves replicas into the TP group.
            dp, attn_dp = 1, dp

    # With prefill CP, model-specific Engine hooks may replace the supplied
    # CP width. Only attention DP is then known to constrain TP.
    if find_bool_parameter(argv, ['enable-prefill-cp'], tokenized=True):
        return dp, attn_dp, 1
    attn_cp = find_last_int_parameter(
        argv, ['attn-cp-size', 'attention-context-parallel-size'], tokenized=True
    )
    return dp, attn_dp, attn_cp if attn_cp is not None else 1


def sglang_attention_tp_error(
    tp: Optional[int], attention_dp: int, attention_cp: int
) -> Optional[str]:
    """Check a declared or allocated TP against the Engine's attention groups."""
    if attention_dp < 1 or attention_cp < 1:
        return 'SGLang --attn-dp-size and --attn-cp-size must be positive.'
    if tp and tp % (attention_dp * attention_cp):
        divisor = f'--attn-dp-size ({attention_dp})'
        if attention_cp > 1:
            divisor += f' × --attn-cp-size ({attention_cp})'
        return f'SGLang --tp-size ({tp}) must be divisible by {divisor}.'
    return None


def bound_sglang_pd_launch(model: ModelSpecBase) -> Optional[SGLangPDLaunch]:
    """Read the projected PD launch even when SQLAlchemy skipped private defaults."""
    private = getattr(model, '__pydantic_private__', None) or {}
    return private.get('_sglang_pd_launch')


def validate_sglang_dpa_version(
    model: Model,
    *,
    backend_family: Optional[str] = None,
    validation: Optional[EngineValidation] = None,
    distributed: bool = False,
    launch_args: Optional[List[str]] = None,
    command_prefix: Optional[List[str]] = None,
) -> tuple[int, int]:
    """Validate the Engine arguments and return attention divisors for TP search.

    Admission supplies the entrypoint and command before user parameters.
    The Worker supplies the full launch argv including its inferred widths.
    """
    from gpustack.utils.template import deployment_variables, placeholders
    from gpustack.utils.version import version_in_range

    family = require_backend_family(get_backend(model), backend_family)
    if family != BackendEnum.SGLANG or is_image_or_video_model(model):
        return 1, 1
    version = sglang_runner_version(model, backend_family=family)
    validation = validation or EngineValidation.for_model(model)
    template_args = command_prefix
    if launch_args is not None:
        argv = launch_args
    elif command_prefix is None and (launch := bound_sglang_pd_launch(model)):
        # The selector can carry inferred widths and graph options. Validate
        # the role's actual flags in their original override order.
        argv = launch.argv
        template_args = argv
    else:
        argv = [*(command_prefix or []), *flatten_to_argv(model.backend_parameters)]
    dp, attn_dp, attn_cp = _sglang_attention_sizes(
        argv, native=is_native_sglang_version(version), validation=validation
    )
    # The independent replica count constrains placement even before Auto
    # resolves an image. Legacy attention DP has already moved inside TP.
    if dp > 1 and (
        distributed
        or (find_last_int_parameter(argv, ['nnodes'], tokenized=True) or 1) > 1
    ):
        validation.check(SGLANG_MULTI_NODE_DP_ERROR)
    if not version:
        return 1, 1
    supports_attention_dp = version_in_range(version, '>=0.5.22')
    if not supports_attention_dp:
        value = find_last_parameter(
            argv, ['attn-dp-size', 'attention-data-parallel-size'], tokenized=True
        )
        if (
            supports_attention_dp is False
            and value is not None
            and (launch_args is not None or not placeholders(value))
        ):
            validation.check(
                '--attn-dp-size and --attention-data-parallel-size require SGLang '
                '0.5.22 or later; use --dp-size N --enable-dp-attention on older Runners.'
            )
        return 1, 1
    if dp > 1 and attn_dp > 1:
        validation.check('SGLang cannot combine --dp-size > 1 with --attn-dp-size > 1.')
    tp_aliases = ['tp', 'tp-size', 'tensor-parallel-size']
    tp = find_last_int_parameter(argv, tp_aliases, tokenized=True)
    # TP is still undecided before placement. Once the Worker has rendered
    # its command, omission means the Engine default of one.
    if launch_args is not None and tp is None:
        tp = 1
    # A not-yet-expanded option may enable prefill CP. Ordinary deployment
    # variables such as model_path cannot change the CP strategy.
    if template_args and any(
        name not in deployment_variables()
        for arg in template_args
        if arg.startswith('{{')
        for name in placeholders(arg)
    ):
        attn_cp = 1
    if message := sglang_attention_tp_error(tp, attn_dp, attn_cp):
        validation.check(message)
    return attn_dp, attn_cp


def bound_sglang_routing_plan(model: Model) -> Optional[SGLangRoutingPlan]:
    """Read a launch projection, including on rows hydrated by SQLAlchemy."""
    private = getattr(model, '__pydantic_private__', None) or {}
    return private.get('_sglang_routing_plan')


def sglang_routing_plan(
    model: Model,
    *,
    backend_family: Optional[str] = None,
    command_prefix: Optional[List[str]] = None,
    instance: Optional[ModelInstanceBase] = None,
    native_router: Optional[bool] = None,
) -> SGLangRoutingPlan:
    """Use the instance's allocation or resolve an ordinary launch in argv order."""
    if is_image_or_video_model(model):
        return SGLangRoutingPlan(ranks=1, attention=False, router=None)
    if instance is not None:
        plan = getattr(instance.distributed_servers, 'sglang_routing_plan', None)
        if plan is not None:
            return plan
    if plan := bound_sglang_routing_plan(model):
        return plan
    if command_prefix is None:
        command_prefix = sglang_run_command_args(
            getattr(model, 'run_command', None), getattr(model, 'env', None)
        )
    parameters = flatten_to_argv(model.backend_parameters)
    ranks, _, attention = _sglang_parallelism(
        [*command_prefix, *parameters],
        include_ep=False,
        allow_placeholders=True,
    )
    router = None
    if ranks > 1:
        if native_router is None:
            native_router = sglang_native_router_mode(
                model, backend_family=backend_family
            )
            # A custom image might have only the standalone binary. Preserve
            # explicit legacy SMG deployments, but never introduce a Python
            # Router solely from command flags without identifying the image.
            if (
                native_router is False
                and command_prefix
                and sglang_runner_version(model, backend_family=backend_family) is None
                and sglang_routing_ranks(parameters)[0] == 1
            ):
                return SGLangRoutingPlan(ranks=ranks, attention=attention, router=None)
        router = {None: 'auto', True: 'native', False: 'legacy'}[native_router]
    return SGLangRoutingPlan(ranks=ranks, attention=attention, router=router)


def sglang_smg_mode(
    model,
    *,
    backend_family: Optional[str] = None,
    instance: Optional[ModelInstanceBase] = None,
    command_prefix: Optional[List[str]] = None,
) -> bool:
    """Use a DP-aware SMG only when the Engine has multiple routing ranks."""
    family = require_backend_family(get_backend(model), backend_family)
    if (
        family != BackendEnum.SGLANG
        or model.disaggregation is not None
        or is_image_or_video_model(model)
    ):
        return False
    plan = sglang_routing_plan(
        model, instance=instance, command_prefix=command_prefix, backend_family=family
    )
    return plan.router is not None


def sglang_native_router_mode(
    model: Model, *, backend_family: Optional[str] = None
) -> Optional[bool]:
    """Return None while Auto can still select either Router generation."""
    if (
        is_built_in_backend(get_backend(model))
        and not model.backend_version
        and not model.image_name
    ):
        return None
    return uses_native_sglang_router(model, backend_family=backend_family)


@dataclass(frozen=True)
class SGLangRouting:
    """Separate Engine selection from the fallback among its logical ranks."""

    policy: Optional[str] = None
    rank_policy: Optional[str] = None
    session_id_header: Optional[str] = None
    chat_routing: Optional[str] = None
    requested: bool = False

    @property
    def needs_tokenizer(self) -> bool:
        # Legacy SMG uses the same policy name without an Engine event feed.
        return self.rank_policy is not None and self.policy == 'cache_aware'

    @property
    def needs_load(self) -> bool:
        return self.rank_policy == 'least_tokens'

    @property
    def needs_kv_events(self) -> bool:
        # /server_info advertises load sockets inside its kv_events block.
        return self.needs_tokenizer or self.needs_load


def _native_sglang_routing(options: List[tuple[str, str]]) -> SGLangRouting:
    settings = dict(options)
    policy = None
    rank_policy = 'least_in_flight'
    alias = False
    for key, value in options:
        if key == '--policy':
            if value in _SGLANG_RANK_ALIASES:
                alias = True
                rank_policy = value
            elif value in _SGLANG_ENGINE_POLICIES:
                if policy and policy != value:
                    raise ValueError('Choose only one SGLang --policy for the Engine')
                policy = value
            elif value == 'least_tokens':
                raise ValueError('Use --dp-rank-policy=least_tokens for token routing')
            else:
                raise ValueError(
                    f'SGLang 1.0+ managed routing does not support --policy={value}. '
                    'Use cache_aware or session_aware, or select SGLang 0.5.23 '
                    'for legacy SMG policies.'
                )
        elif key == '--dp-rank-policy':
            if value in _SGLANG_ENGINE_POLICIES:
                raise ValueError(f'Use --policy={value} for Engine selection')
            if value not in SGLANG_NATIVE_RANK_POLICIES:
                raise ValueError(f'Unsupported SGLang --dp-rank-policy={value}')
            rank_policy = value
    if alias and policy:
        raise ValueError(
            'Use --dp-rank-policy for the rank fallback alongside an Engine --policy'
        )
    header = settings.get('--session-id-header')
    if header and policy != 'session_aware':
        raise ValueError('--session-id-header requires --policy=session_aware')
    if header and not re.fullmatch(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+", header):
        raise ValueError('--session-id-header requires a valid HTTP header name')
    chat = settings.get('--chat-routing')
    if chat not in (None, 'legacy', 'reorg') or (policy and chat == 'legacy'):
        raise ValueError('Use --chat-routing=reorg for managed SGLang routing')
    if policy or rank_policy == 'least_tokens':
        chat = chat or 'reorg'
    return SGLangRouting(
        policy=policy,
        rank_policy=rank_policy,
        session_id_header=header,
        chat_routing=chat,
        requested=bool(options),
    )


def parse_sglang_routing(
    parameters: Optional[List[str]],
    *,
    native: Optional[bool],
    tokenized: bool = False,
) -> tuple[List[str], SGLangRouting]:
    """Extract managed Router options without re-splitting launch argv."""
    tokens = iter((parameters or []) if tokenized else flatten_to_argv(parameters))
    engine, options = [], []
    for token in tokens:
        key, separator, value = token.partition('=')
        if key not in _SGLANG_ROUTER_OPTIONS:
            engine.append(token)
            continue
        if not separator:
            value = next(tokens, '')
        if not value or value.startswith('-'):
            raise ValueError(f'{key} requires a nonempty value')
        options.append((key, value))

    if native is None:
        # Auto budgets the native event feed for explicit cache_aware, but
        # must still admit complete legacy-only sets of --policy overrides.
        legacy = all(
            key == '--policy' and value in SGLANG_SMG_POLICIES for key, value in options
        )
        native = not legacy or all(value == 'cache_aware' for _, value in options)
    if native:
        return engine, _native_sglang_routing(options)
    policy = 'cache_aware'
    for key, value in options:
        if key != '--policy':
            raise ValueError(f'{key} requires a SGLang 1.0+ Runner')
        if value not in SGLANG_SMG_POLICIES:
            raise ValueError(f'Unsupported SGLang SMG policy: {value}')
        policy = value
    return engine, SGLangRouting(policy=policy, requested=bool(options))


def validate_sglang_routing_engine(
    routing: SGLangRouting, argv: List[str], *, model_path: Optional[str] = None
) -> None:
    """Check the tokenized Engine command before injecting managed publishers."""
    flags = {token.partition('=')[0] for token in argv}
    if misplaced := flags & _SGLANG_ROUTER_OPTIONS:
        raise ValueError(f'Move {min(misplaced)} to SGLang Backend Parameters')
    if not routing.needs_kv_events:
        return
    if (find_last_int_parameter(argv, ['nnodes'], tokenized=True) or 1) > 1:
        raise ValueError(SGLANG_ROUTING_PUBLISHER_NODE_ERROR)
    if overlap := flags & {'--kv-events-config', '--load-publish-endpoint'}:
        raise ValueError(
            f'GPUStack manages {min(overlap)} for SGLang routing. '
            'Remove the explicit publisher configuration or disable managed event routing.'
        )
    incompatible = flags & {
        '--disable-radix-cache',
        '--skip-tokenizer-init',
        '--tokenizer',
        '--tokenizer-path',
        '--tokenizer-revision',
        '--no-tokenizer',
    }
    if routing.needs_tokenizer and incompatible:
        raise ValueError(
            'SGLang --policy=cache_aware requires the deployment tokenizer and radix '
            f'cache. Remove {min(incompatible)} or select another routing policy.'
        )
    if routing.needs_tokenizer and model_path:
        actual = find_last_parameter(argv, ['model-path', 'model'], tokenized=True)
        if actual is not None and Path(actual) != Path(model_path):
            raise ValueError(
                'SGLang cache_aware routing requires the Engine and Router to use '
                'the same deployment model path. Remove the --model-path or --model override.'
            )


def validate_sglang_smg_policy(
    model,
    *,
    backend_family: Optional[str] = None,
    command_prefix: Optional[List[str]] = None,
    validation_warnings: Optional[List[str]] = None,
) -> None:
    """Reject a policy without an ordinary paired SMG; PD retains its own argv."""
    family = require_backend_family(get_backend(model), backend_family)
    if family != BackendEnum.SGLANG or model.disaggregation is not None:
        return
    plan = sglang_routing_plan(
        model, command_prefix=command_prefix, backend_family=family
    )
    engine, routing = parse_sglang_routing(
        model.backend_parameters, native=plan.native_router if plan.router else None
    )
    if plan.ranks > 1 and plan.router is None:
        if routing.requested:
            raise ValueError(
                'Router options in backend_parameters require a known SGLang Runner '
                'when DP ranks are declared only in the command.'
            )
        if validation_warnings is not None:
            validation_warnings.append(SGLANG_UNKNOWN_COMMAND_ROUTER)
    if routing.requested and plan.router is None:
        raise ValueError(
            'Router options such as --policy and --dp-rank-policy require an '
            'ordinary multi-rank SGLang DP/DPA SMG component'
        )
    validate_sglang_routing_engine(routing, [*(command_prefix or []), *engine])


def ready_sglang_engine_workloads(
    instance: ModelInstanceBase,
) -> List[ModelInstanceWorkload]:
    """Require all allocated Engine tasks, including their shared main API."""
    workloads = get_model_instance_workloads(instance) or []
    if not workloads or any(w.component is None for w in workloads):
        return []
    engines = [w for w in workloads if w.component.kind == "sglang_engine"]
    mains = [w for w in engines if w.component.api_port is not None]
    if (
        len(engines) != len(member_worker_ids(instance))
        or {w.worker_id for w in engines} != set(member_worker_ids(instance))
        or len(mains) != 1
        or mains[0].worker_id != instance.worker_id
        or not mains[0].component.ready
        or any(w.state != ModelInstanceWorkloadStateEnum.RUNNING for w in engines)
    ):
        return []
    return engines
