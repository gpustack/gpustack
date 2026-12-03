import logging
from typing import Dict, List, Tuple, Optional
from gpustack.policies.base import WorkerFilter
from gpustack.schemas.models import (
    BackendEnum,
    Model,
    get_backend,
    require_backend_family,
)
from gpustack.schemas.workers import Worker

logger = logging.getLogger(__name__)


class LabelMatchingFilter(WorkerFilter):
    def __init__(self, model: Model, *, backend_family: Optional[str] = None):
        self._model = model
        self._backend_family = require_backend_family(
            get_backend(model), backend_family
        )

    async def filter(self, workers: List[Worker]) -> Tuple[List[Worker], List[str]]:
        """
        Filter the workers with the worker selector.
        """

        if self._model.worker_selector is None:
            return workers, []

        candidates = []
        for worker in workers:
            if label_matching(self._model.worker_selector, worker.labels):
                candidates.append(worker)

        messages = []
        if len(candidates) != len(workers):
            messages = [
                f"Matched {len(candidates)}/{len(workers)} workers by label selector: {self._model.worker_selector}."
            ]
            if self._backend_family == BackendEnum.VLLM:
                messages[0] += " (Note: The vLLM backend supports Linux only.)"
            elif self._backend_family == BackendEnum.ASCEND_MINDIE:
                messages[0] += " (Note: The Ascend MindIE backend supports Linux only.)"

        return candidates, messages


def label_matching(required_labels: Dict[str, str], current_labels) -> bool:
    """
    Check if the current labels matched the required labels.
    """

    for key, value in required_labels.items():
        if key not in current_labels or current_labels[key] != value:
            return False
    return True
