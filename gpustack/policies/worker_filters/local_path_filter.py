import asyncio
from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
import logging
from typing import Any, Dict, List, Optional, Set, Tuple

from gpustack.client.worker_filesystem_client import WorkerFilesystemClient
from gpustack.policies.base import WorkerFilter
from gpustack.schemas.models import Model, SourceEnum
from gpustack.schemas.workers import Worker

logger = logging.getLogger(__name__)


_path_checks = ContextVar("placement_path_checks", default=None)


@contextmanager
def reuse_path_checks(checks: Optional[Dict[Any, Optional[bool]]] = None):
    """Reuse worker replies only while evaluating one placement snapshot."""
    if checks is not None and _path_checks.get() is not None:
        # Preserve an outer snapshot (such as evaluation diagnostics) so
        # nested placement calls still record failed checks into it.
        yield
        return
    token = _path_checks.set({} if checks is None else checks)
    try:
        yield
    finally:
        _path_checks.reset(token)


class LocalPathFilter(WorkerFilter):
    """
    Filter workers based on whether the local path exists on them.
    Only applies to LOCAL_PATH models.
    """

    def __init__(self, model: Model, *, require_local_path: bool = False):
        self._model = model
        self._require_local_path = require_local_path

    async def filter(self, workers: List[Worker]) -> Tuple[List[Worker], List[str]]:
        """
        Filter workers by validating that the local path exists on each worker.
        For non-LOCAL_PATH models, all workers pass through unchanged.
        """

        # Skip filtering for non-LOCAL_PATH models
        if self._model.source != SourceEnum.LOCAL_PATH:
            return workers, []

        # Router placement needs a direct path check without a GPU selector.
        if not self._require_local_path and not (
            self._model.gpu_selector and self._model.gpu_selector.gpu_ids
        ):
            return workers, []

        if not workers:
            return [], []

        candidates = []
        invalid_workers = []
        unchecked_workers = []

        checks = _path_checks.get()
        limit = asyncio.Semaphore(32)
        async with WorkerFilesystemClient() as filesystem_client:

            async def check(worker):
                key = (getattr(worker, "id", None), worker.name, self._model.local_path)
                if checks is not None and checks.get(key) is not None:
                    return checks[key]
                try:
                    async with limit:
                        response = await filesystem_client.path_exists(
                            worker, self._model.local_path
                        )
                except Exception as e:
                    logger.warning(
                        f"Failed to check path {self._model.local_path} "
                        f"on worker {worker.name}: {e}"
                    )
                    if checks is not None:
                        checks[key] = None
                    return None
                if checks is not None:
                    checks[key] = response.exists
                return response.exists

            results = await asyncio.gather(*(check(worker) for worker in workers))

        for worker, exists in zip(workers, results):
            if exists is None:
                unchecked_workers.append(worker.name)
            elif exists:
                candidates.append(worker)
            else:
                invalid_workers.append(worker.name)

        return candidates, _path_messages(
            self._model.local_path, invalid_workers, unchecked_workers
        )


def unanswered_path_checks() -> Set[int]:
    """The ids of the Workers that could not be asked, within ``reuse_path_checks``.

    ``LocalPathFilter`` drops them like those without the path, but nothing is known
    about them.
    """
    return {
        worker_id
        for (worker_id, _, _), exists in (_path_checks.get() or {}).items()
        if exists is None
    }


def workers_without_path(path: Optional[str]) -> Set[int]:
    """The ids of the Workers that said they do not have a path, within
    ``reuse_path_checks``."""
    if path is None:
        return set()
    return {
        worker_id
        for (worker_id, _, asked), exists in (_path_checks.get() or {}).items()
        if asked == path and exists is False
    }


def cached_path_diagnostics(workers: List[Worker]) -> List[str]:
    """Describe only failed checks on workers whose identities may be shared."""
    worker_ids = {worker.id for worker in workers}
    failures = defaultdict(lambda: ([], []))
    for (worker_id, name, path), exists in (_path_checks.get() or {}).items():
        if worker_id in worker_ids and exists is not True:
            failures[path][exists is None].append(name)
    return [
        message
        for path, (invalid, unchecked) in failures.items()
        for message in _path_messages(path, invalid, unchecked)
    ]


def _path_messages(
    path: str, invalid_workers: List[str], unchecked_workers: List[str]
) -> List[str]:
    messages = []
    for worker_names, reason, action in (
        (
            invalid_workers,
            "does not exist",
            "Please ensure the model file is accessible on all workers.",
        ),
        (
            unchecked_workers,
            "could not be checked",
            "Please check Worker connectivity and logs.",
        ),
    ):
        if not worker_names:
            continue
        sorted_workers = sorted(worker_names)
        if len(sorted_workers) > 3:
            display_workers = sorted_workers[:3]
            worker_list = (
                f"{', '.join(display_workers)}... " f"(+{len(sorted_workers) - 3} more)"
            )
        else:
            worker_list = ', '.join(sorted_workers)

        messages.append(
            f"The model file path '{path}' {reason} "
            f"on the following workers: {worker_list}. {action}"
        )

    return messages
