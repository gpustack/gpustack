import asyncio
import logging
import time
from typing import List, Optional

from gpustack.client.worker_filesystem_client import WorkerFilesystemClient
from gpustack.schemas.workers import Worker, WorkerStateEnum

logger = logging.getLogger(__name__)

_PATH_PROBE_CONCURRENCY = 32
_PATH_PROBE_DEADLINE_SECONDS = 30.0


def _order_workers_ready_first(workers: List[Worker]) -> List[Worker]:
    ready: List[Worker] = []
    other: List[Worker] = []
    for worker in workers:
        state = getattr(worker, "state", None)
        if (
            state is None
            or getattr(state, "value", state) == WorkerStateEnum.READY.value
        ):
            ready.append(worker)
        else:
            other.append(worker)
    return ready + other


class WorkerPathCheckError(RuntimeError):
    """No accessible path was confirmed because a worker check failed."""


class WorkerSelector:
    """Service for selecting workers based on various criteria."""

    def __init__(self, filesystem_client: WorkerFilesystemClient):
        self._filesystem_client = filesystem_client

    async def find_worker_with_path(
        self,
        workers: List[Worker],
        worker_id: Optional[int] = None,
        path: Optional[str] = None,
    ) -> Optional[Worker]:
        """
        Find a worker that has access to the specified path.

        Args:
            workers: List of workers to search
            worker_id: Optional specific worker ID to use
            path: Optional path to check for existence

        Returns:
            Worker that has access to the path, or None if not found

        Raises:
            ValueError: If worker_id is specified but worker not found
            WorkerPathCheckError: If no path is confirmed and a worker check failed
        """
        # If worker_id is specified, use that worker
        if worker_id is not None:
            worker = next((w for w in workers if w.id == worker_id), None)
            if worker is None:
                logger.error(f"Worker with id {worker_id} not found")
                raise ValueError(f"Worker with id {worker_id} not found")

            # If path is specified, check if it exists on this worker
            if path is not None:
                try:
                    exists_response = await self._filesystem_client.path_exists(
                        worker, path
                    )
                    if not exists_response.exists:
                        logger.warning(
                            f"Path {path} does not exist on worker {worker.id}"
                        )
                        return None
                except Exception as e:
                    logger.error(
                        f"Failed to check path {path} on worker {worker.id}: {e}"
                    )
                    raise WorkerPathCheckError(
                        f"Failed to check path {path} on worker {worker.id}"
                    ) from e

            return worker

        # If no worker_id is specified, find a worker that has the path
        if path is not None:
            return await self._find_worker_with_path_concurrent(workers, path)

        return None

    async def _probe_worker_path(
        self, worker: Worker, path: str
    ) -> tuple[Worker, Optional[bool]]:
        try:
            exists_response = await self._filesystem_client.path_exists(worker, path)
            return worker, exists_response.exists
        except Exception as e:
            logger.warning(f"Failed to check path {path} on worker {worker.id}: {e}")
            return worker, None

    async def _find_worker_with_path_concurrent(
        self,
        workers: List[Worker],
        path: str,
    ) -> Optional[Worker]:
        """
        Concurrently check multiple workers for the existence of a path.

        Args:
            workers: List of workers to check
            path: Path to check for existence

        Returns:
            First worker that has the path, or None if not found
        """
        if not workers:
            raise WorkerPathCheckError("No workers are available to check the path")

        ordered = _order_workers_ready_first(workers)
        worker_iter = iter(ordered)
        in_flight: set[asyncio.Task] = set()
        failed_workers: List[str] = []
        deadline = time.monotonic() + _PATH_PROBE_DEADLINE_SECONDS
        timed_out = False

        def _refill() -> None:
            while len(in_flight) < _PATH_PROBE_CONCURRENCY:
                nxt = next(worker_iter, None)
                if nxt is None:
                    break
                in_flight.add(asyncio.create_task(self._probe_worker_path(nxt, path)))

        try:
            _refill()
            while in_flight:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    timed_out = True
                    break
                done, in_flight = await asyncio.wait(
                    in_flight,
                    timeout=remaining,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if not done:
                    timed_out = True
                    break
                for completed_task in done:
                    worker, exists = completed_task.result()
                    if exists:
                        logger.info(f"Found path {path} on worker {worker.id}")
                        return worker
                    if exists is None:
                        failed_workers.append(worker.name)
                _refill()
        finally:
            await _cancel_tasks(in_flight)

        if timed_out:
            raise WorkerPathCheckError(
                f"Timed out checking path {path} after "
                f"{_PATH_PROBE_DEADLINE_SECONDS:g}s"
            )

        if failed_workers:
            raise WorkerPathCheckError(
                f"Failed to check path {path} on workers: "
                f"{', '.join(sorted(failed_workers))}"
            )

        # No worker has the path
        logger.warning(f"Path {path} not found on any worker")
        return None


async def _cancel_tasks(tasks: set[asyncio.Task]) -> None:
    """Cancel and drain pending probe tasks before closing the HTTP client."""
    for task in tasks:
        if not task.done():
            task.cancel()
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)
