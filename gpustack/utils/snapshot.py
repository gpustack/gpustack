from typing import List, Optional, Tuple

from gpustack.schemas.benchmark import (
    GPUSnapshot,
    GPUSnapshots,
    ModelInstanceRuntimeInfo,
    ModelInstanceSnapshot,
    WorkerSnapshot,
)
from gpustack.schemas.models import (
    Model,
    ModelConfigSnapshot,
    ModelInstance,
    ModelInstanceLaunchIdentity,
    role_effective_model,
)
from gpustack.schemas.workers import Worker
from gpustack.utils.command import (
    run_command_trust_remote_code,
    trust_remote_code_enabled,
)
from gpustack.utils.gpu import make_gpu_id
from gpustack.utils.redaction import (
    credential_env_values,
    mask_env_values,
    redact_parameters,
)


def create_model_instance_snapshot(
    model_instance: ModelInstance,
    model: Model,
    cache_service_name: Optional[str] = None,
) -> ModelInstanceSnapshot:
    """Create a snapshot of the model instance. ``cache_service_name``
    names the attached shared cache service (resolved by the caller,
    which holds the session): the config carries only the id, and the
    snapshot keeps the name after the service is deleted."""

    config = model_instance.model_config_snapshot
    config_source = "instance_snapshot"
    launch = ModelInstanceLaunchIdentity.from_instance(model_instance)
    if config is None or launch is None or config.launch_identity != launch:
        # Only inputs recorded for this process generation are authoritative.
        # Reference configuration keeps unrecorded or stale launches benchmarkable.
        effective = role_effective_model(model, model_instance.role)
        config = ModelConfigSnapshot.model_validate(effective, from_attributes=True)
        config_source = "current_model"
    config = config.model_copy(deep=True)

    subordinate_workers_snapshots: Optional[List[ModelInstanceRuntimeInfo]] = None
    if (
        model_instance.distributed_servers
        and model_instance.distributed_servers.subordinate_workers
    ):
        subordinate_workers_snapshots = []
        for subworker in model_instance.distributed_servers.subordinate_workers:
            subordinate_workers_snapshots.append(
                ModelInstanceRuntimeInfo(
                    worker_id=subworker.worker_id,
                    worker_name=subworker.worker_name,
                    worker_ip=subworker.worker_ip,
                    ports=subworker.ports,
                    gpu_type=subworker.gpu_type,
                    gpu_indexes=subworker.gpu_indexes,
                    gpu_ids=[
                        make_gpu_id(subworker.worker_name, subworker.gpu_type, idx)
                        for idx in (subworker.gpu_indexes or [])
                    ],
                    computed_resource_claim=subworker.computed_resource_claim,
                )
            )

    # Preserve cross-field masking even when the report copy of env no
    # longer contains the original configured credential values.
    injected_parameters = model_instance.injected_backend_parameters
    injected_trust = config.injected_trust_remote_code
    if injected_trust is None:
        injected_trust = trust_remote_code_enabled(injected_parameters)
    trust_remote_code = (
        trust_remote_code_enabled(config.backend_parameters)
        or injected_trust
        or run_command_trust_remote_code(config.run_command)
    )
    if config.report_env is not None and injected_parameters:
        injected_parameters = redact_parameters(
            injected_parameters, credential_env_values(config.env or {})
        )

    return ModelInstanceSnapshot(
        id=model_instance.id,
        name=model_instance.name,
        config_source=config_source,
        model_name=model_instance.model_name,
        model_source_index=model_instance.model_source_index,
        state=model_instance.state,
        state_message=model_instance.state_message,
        worker_id=model_instance.worker_id,
        worker_name=model_instance.worker_name,
        worker_ip=model_instance.worker_ip,
        ports=model_instance.ports,
        gpu_type=model_instance.gpu_type,
        gpu_indexes=model_instance.gpu_indexes,
        gpu_ids=[
            make_gpu_id(model_instance.worker_name, model_instance.gpu_type, idx)
            for idx in (model_instance.gpu_indexes or [])
        ],
        computed_resource_claim=model_instance.computed_resource_claim,
        resolved_path=model_instance.resolved_path,
        role=getattr(model_instance, "role", None),
        subordinate_workers=subordinate_workers_snapshots,
        backend=model_instance.backend,
        backend_version=model_instance.backend_version,
        api_detected_backend_version=model_instance.api_detected_backend_version,
        backend_parameters=(
            config.report_backend_parameters
            if config.report_backend_parameters is not None
            else config.backend_parameters
        ),
        injected_backend_parameters=injected_parameters,
        trust_remote_code=trust_remote_code,
        env=config.report_env if config.report_env is not None else config.env,
        injected_env=mask_env_values(config.injected_env or {}) or None,
        image_name=config.image_name,
        run_command=config.run_command,
        extended_kv_cache=config.extended_kv_cache,
        cache_service_name=cache_service_name,
        speculative_config=config.speculative_config,
    )


def create_worker_snapshot(
    worker: Worker, gpu_type: str, gpu_indexes: List[int]
) -> Tuple[Optional[WorkerSnapshot], Optional[GPUSnapshots]]:
    worker_snapshot = WorkerSnapshot(
        id=worker.id,
        name=worker.name,
        os=worker.status.os if worker.status and worker.status.os else None,
        cpu_total=(
            worker.status.cpu.total if worker.status and worker.status.cpu else None
        ),
        memory_total=(
            worker.status.memory.total
            if worker.status and worker.status.memory
            else None
        ),
    )

    gpu_snapshots = None
    if worker.status and worker.status.gpu_devices:
        gpu_snapshots = {}
        for gpu_device in worker.status.gpu_devices:
            if gpu_device.type != gpu_type or gpu_device.index not in gpu_indexes:
                continue
            gpu_id = make_gpu_id(worker.name, gpu_device.type, gpu_device.index)
            gpu_snapshot = GPUSnapshot(
                id=gpu_id,
                worker_id=worker.id,
                worker_name=worker.name,
                vendor=gpu_device.vendor,
                type=gpu_device.type,
                index=gpu_device.index,
                device_index=gpu_device.device_index,
                device_chip_index=gpu_device.device_chip_index,
                arch_family=gpu_device.arch_family,
                name=gpu_device.name,
                uuid=gpu_device.uuid,
                driver_version=gpu_device.driver_version,
                runtime_version=gpu_device.runtime_version,
                compute_capability=gpu_device.compute_capability,
                core_total=gpu_device.core.total if gpu_device.core else None,
                memory_total=gpu_device.memory.total if gpu_device.memory else None,
            )
            gpu_snapshots[gpu_id] = gpu_snapshot

    return worker_snapshot, gpu_snapshots
