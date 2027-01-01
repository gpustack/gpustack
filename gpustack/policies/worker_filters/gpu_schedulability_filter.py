import logging
from typing import Dict, List, Mapping, Optional, Tuple

from gpustack.policies.base import ModelInstanceScheduleCandidate, WorkerFilter
from gpustack.policies.worker_filters.label_matching_filter import label_matching
from gpustack.schemas.models import Model, role_effective_model
from gpustack.schemas.workers import GPUDeviceStatus, Worker
from gpustack.utils.gpu import group_gpu_ids_by_worker, make_gpu_id
from gpustack.utils.gpu_config import (
    get_gpu_labels,
    get_gpu_maintenance,
    is_gpu_in_maintenance,
)

logger = logging.getLogger(__name__)


def _format_maintenance_reason(gpu_id: str, message: Optional[str]) -> str:
    if message:
        return f"Selected GPU {gpu_id} is in maintenance mode ({message})."
    return f"Selected GPU {gpu_id} is in maintenance mode."


def filter_worker_schedulable_gpus(
    worker: Worker,
    model: Model,
    *,
    selected_gpu_ids_by_worker: Optional[Dict[str, List[str]]] = None,
) -> Tuple[List[GPUDeviceStatus], int, int, List[str]]:
    """Filter a worker's GPUs by maintenance mode and GPU label selector.

    Returns:
        (eligible_gpus, maintenance_excluded_count, label_excluded_count,
         selected_maintenance_messages)
    """
    devices = (worker.status and worker.status.gpu_devices) or []
    selector = getattr(model, "gpu_selector", None)
    label_selector = getattr(selector, "label_selector", None) if selector else None
    worker_name = getattr(worker, "name", None)
    selected_for_worker = set(
        (selected_gpu_ids_by_worker or {}).get(worker_name, []) if worker_name else []
    )

    eligible: List[GPUDeviceStatus] = []
    maintenance_excluded = 0
    label_excluded = 0
    selected_maintenance_messages: List[str] = []

    for gpu in devices:
        gpu_type = getattr(gpu, "type", None)
        gpu_index = getattr(gpu, "index", None)
        gpu_id = (
            make_gpu_id(worker_name, gpu_type, gpu_index)
            if worker_name and gpu_type and gpu_index is not None
            else None
        )
        maintenance = get_gpu_maintenance(worker, gpu)
        if maintenance and maintenance.enabled:
            maintenance_excluded += 1
            if gpu_id and gpu_id in selected_for_worker:
                selected_maintenance_messages.append(
                    _format_maintenance_reason(gpu_id, maintenance.message)
                )
            continue

        if label_selector and not label_matching(
            label_selector, get_gpu_labels(worker, gpu)
        ):
            label_excluded += 1
            continue

        eligible.append(gpu)

    return (
        eligible,
        maintenance_excluded,
        label_excluded,
        selected_maintenance_messages,
    )


def _required_gpu_count_from_claim(claim: object) -> int:
    vram = getattr(claim, "vram", None) if claim is not None else None
    if vram:
        return max(len(vram), 1)
    return 1


def _worker_gpu_indexes_admitted(
    worker: Worker,
    gpu_indexes: Optional[List[int]],
    gpu_type: Optional[str],
    label_selector: Optional[Dict[str, str]],
    *,
    required_gpu_count: int = 0,
    eligible_gpu_indexes: Optional[List[int]] = None,
    operator_gpu_allowlist: Optional[Mapping[int, str]] = None,
) -> bool:
    if operator_gpu_allowlist is not None:
        if len(operator_gpu_allowlist) < max(1, required_gpu_count):
            return False
        gpu_indexes = list(operator_gpu_allowlist)
    if not gpu_indexes and required_gpu_count <= 0:
        return not label_selector
    if not isinstance(worker, Worker) and not hasattr(worker, "status"):
        return (
            operator_gpu_allowlist is None
            and not label_selector
            and not getattr(worker, "gpu_device_configs", None)
        )
    status = getattr(worker, "status", None)
    devices = getattr(status, "gpu_devices", None) if status is not None else None
    if devices is None:
        return False
    if not gpu_indexes:
        allowed_indexes = (
            set(eligible_gpu_indexes) if eligible_gpu_indexes is not None else None
        )
        eligible_count = sum(
            1
            for gpu in devices
            if (gpu_type is None or gpu.type == gpu_type)
            and (allowed_indexes is None or gpu.index in allowed_indexes)
            and not is_gpu_in_maintenance(worker, gpu)
            and (
                not label_selector
                or label_matching(label_selector, get_gpu_labels(worker, gpu))
            )
        )
        return eligible_count >= required_gpu_count
    matched = []
    for gpu in devices:
        if gpu.index not in gpu_indexes:
            continue
        if gpu_type is not None and gpu.type != gpu_type:
            continue
        expected_uuid = (operator_gpu_allowlist or {}).get(gpu.index)
        if expected_uuid and expected_uuid != gpu.uuid:
            return False
        if is_gpu_in_maintenance(worker, gpu):
            return False
        if label_selector and not label_matching(
            label_selector, get_gpu_labels(worker, gpu)
        ):
            return False
        matched.append(gpu.index)
    return set(gpu_indexes).issubset(set(matched))


def candidate_gpus_admitted(
    workers_by_id: Mapping[int, Worker],
    model: Model,
    candidate: ModelInstanceScheduleCandidate,
    *,
    role: Optional[str] = None,
) -> bool:
    """Re-verify every GPU chosen by ``candidate`` against freshly-locked Workers."""
    effective = role_effective_model(model, role)
    selector = getattr(effective, "gpu_selector", None)
    label_selector = getattr(selector, "label_selector", None) if selector else None
    has_gpu_type_selector = getattr(effective, "gpu_type_selector", None) is not None
    eligible_by_worker = getattr(candidate, "eligible_gpu_indexes_by_worker", None)

    primary = workers_by_id.get(candidate.worker.id)
    if primary is None:
        return False
    candidate_gpu_indexes = getattr(candidate, "gpu_indexes", None)
    candidate_gpu_type = getattr(candidate, "gpu_type", None)
    primary_claim = getattr(candidate, "computed_resource_claim", None)
    primary_required = (
        _required_gpu_count_from_claim(primary_claim) if has_gpu_type_selector else 0
    )
    if not _worker_gpu_indexes_admitted(
        primary,
        candidate_gpu_indexes,
        candidate_gpu_type,
        label_selector,
        required_gpu_count=primary_required,
        eligible_gpu_indexes=(
            eligible_by_worker.get(primary.id)
            if isinstance(eligible_by_worker, Mapping)
            else None
        ),
        operator_gpu_allowlist=getattr(primary_claim, "operator_gpu_allowlist", None),
    ):
        return False

    for subordinate in getattr(candidate, "subordinate_workers", None) or []:
        sub_worker = workers_by_id.get(subordinate.worker_id)
        if sub_worker is None:
            return False
        sub_gpu_type = getattr(subordinate, "gpu_type", None) or candidate_gpu_type
        sub_claim = getattr(subordinate, "computed_resource_claim", None)
        sub_required = (
            _required_gpu_count_from_claim(sub_claim) if has_gpu_type_selector else 0
        )
        if not _worker_gpu_indexes_admitted(
            sub_worker,
            getattr(subordinate, "gpu_indexes", None),
            sub_gpu_type,
            label_selector,
            required_gpu_count=sub_required,
            eligible_gpu_indexes=(
                eligible_by_worker.get(sub_worker.id)
                if isinstance(eligible_by_worker, Mapping)
                else None
            ),
            operator_gpu_allowlist=getattr(sub_claim, "operator_gpu_allowlist", None),
        ):
            return False

    return True


class GPUSchedulabilityFilter(WorkerFilter):
    """Exclude GPUs in maintenance mode and GPUs not matching GPU label selector."""

    def __init__(self, model: Model, *, cpu_only: bool = False):
        self._model = model
        self._cpu_only = cpu_only

    async def filter(self, workers: List[Worker]) -> Tuple[List[Worker], List[str]]:
        selector = getattr(self._model, "gpu_selector", None)
        label_selector = getattr(selector, "label_selector", None) if selector else None
        selected_by_worker = (
            group_gpu_ids_by_worker(selector.gpu_ids)
            if selector and getattr(selector, "gpu_ids", None)
            else {}
        )

        candidates: List[Worker] = []
        messages: List[str] = []
        total_schedulable_before_label = 0
        total_gpus_after = 0
        total_maintenance_excluded = 0
        total_label_excluded = 0

        for worker in workers:
            devices = (worker.status and worker.status.gpu_devices) or []
            if not devices:
                if label_selector and not self._cpu_only:
                    continue
                candidates.append(worker)
                continue

            if not getattr(worker, "gpu_device_configs", None) and not label_selector:
                device_count = len(devices)
                total_schedulable_before_label += device_count
                total_gpus_after += device_count
                candidates.append(worker)
                continue

            (
                eligible_gpus,
                maintenance_excluded,
                label_excluded,
                selected_maint_msgs,
            ) = filter_worker_schedulable_gpus(
                worker,
                self._model,
                selected_gpu_ids_by_worker=selected_by_worker,
            )
            total_schedulable_before_label += len(devices) - maintenance_excluded
            total_gpus_after += len(eligible_gpus)
            total_maintenance_excluded += maintenance_excluded
            total_label_excluded += label_excluded
            messages.extend(selected_maint_msgs)

            if not eligible_gpus and not self._cpu_only:
                continue

            if len(eligible_gpus) == len(devices):
                candidates.append(worker)
            else:
                projected = worker.model_copy(
                    update={
                        "status": worker.status.model_copy(
                            update={"gpu_devices": eligible_gpus}
                        )
                    }
                )
                candidates.append(projected)

        if total_maintenance_excluded > 0 and not messages:
            messages.append(
                f"Excluded {total_maintenance_excluded} "
                f"{'GPU' if total_maintenance_excluded == 1 else 'GPUs'} "
                "in maintenance mode."
            )
        if label_selector and (
            total_label_excluded > 0
            or (total_gpus_after == 0 and total_maintenance_excluded == 0)
        ):
            messages.append(
                f"Matched {total_gpus_after}/{total_schedulable_before_label} "
                f"GPUs by GPU label selector: {label_selector}."
            )

        return candidates, messages
