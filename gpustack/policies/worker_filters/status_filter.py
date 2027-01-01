import logging
from typing import List, Optional, Tuple

from gpustack.policies.base import WorkerFilter
from gpustack.schemas.models import Model
from gpustack.schemas.workers import Worker, WorkerStateEnum
from gpustack.utils.gpu import group_gpu_ids_by_worker
from gpustack.utils.model_instance_workers import (
    worker_supports_model_instance_workloads,
    worker_supports_non_model_workload,
)

logger = logging.getLogger(__name__)


class ReportedStatusFilter(WorkerFilter):
    def __init__(self, gpu_ids: Optional[List[str]] = None):
        self._gpu_ids = gpu_ids

    async def filter(self, workers: List[Worker]) -> Tuple[List[Worker], List[str]]:
        candidates = [worker for worker in workers if worker.status is not None]
        if len(candidates) == len(workers):
            return candidates, []
        messages = [
            f"Matched {len(candidates)}/{len(workers)} workers with reported status."
        ]
        if self._gpu_ids:
            selected = group_gpu_ids_by_worker(self._gpu_ids)
            unreported = sorted(
                worker.name
                for worker in workers
                if worker.status is None and worker.name in selected
            )
            if unreported:
                messages.append(
                    "Selected workers without reported status or GPU inventory: "
                    f"{', '.join(unreported)}."
                )
        return candidates, messages


class StatusFilter:
    def __init__(
        self,
        model: Model,
        require_managed_worker_binding: bool = False,
        require_non_model_workload_support: bool = False,
    ):
        self._model = model
        self._require_managed_worker_binding = require_managed_worker_binding
        self._require_non_model_workload_support = require_non_model_workload_support

    async def filter(self, workers: List[Worker]) -> Tuple[List[Worker], List[str]]:
        """
        Filter the workers with the worker selector.
        """

        candidates = []
        incompatible = False
        for worker in workers:
            if worker.state != WorkerStateEnum.READY:
                continue
            if (
                self._require_managed_worker_binding
                and not worker_supports_model_instance_workloads(worker)
            ):
                incompatible = True
                continue
            candidates.append(worker)

        messages = []
        if len(candidates) != len(workers):
            criterion = (
                "READY status and bound Worker identity"
                if self._require_managed_worker_binding
                else "READY status"
            )
            messages = [
                f"Matched {len(candidates)}/{len(workers)} workers by {criterion}."
            ]
        if incompatible:
            messages.append(
                "Managed workloads require a bound Worker identity; "
                "re-register unbound Workers."
            )
        if self._require_non_model_workload_support:
            supported = [w for w in candidates if worker_supports_non_model_workload(w)]
            if len(supported) != len(candidates):
                messages.append(
                    f"Matched {len(supported)}/{len(candidates)} workers with "
                    "non-model workload support. Upgrade unsupported workers "
                    "to apply container CPU and memory settings."
                )
            candidates = supported
        return candidates, messages
