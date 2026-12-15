import asyncio
from datetime import datetime, timezone
import logging
import aiohttp
from typing import Callable, Optional

from gpustack.schemas.workers import Worker, WorkerStateEnum
from gpustack.schemas.config import ModelInstanceProxyModeEnum
from gpustack.server.db import async_session
from gpustack.server.services import WorkerService
from gpustack.server.worker_request import is_worker_reachable
from gpustack import envs
from gpustack.utils.network import is_heartbeat_offline

logger = logging.getLogger(__name__)


class WorkerSyncer:
    """
    WorkerSyncer syncs worker status periodically.
    1. Performs worker reachability checks.
    2. Performs readiness checks based on heartbeats.
    """

    def __init__(
        self,
        http_client_getter: Callable[[], Optional[aiohttp.ClientSession]],
        http_client_no_proxy_getter: Callable[[], Optional[aiohttp.ClientSession]],
        interval=15,
        worker_unreachable_timeout=20,
    ):
        self._interval = interval
        self._worker_unreachable_timeout = worker_unreachable_timeout
        self._http_client_getter = http_client_getter
        self._http_client_no_proxy_getter = http_client_no_proxy_getter
        self._recovery_probe_cursor = 0

        logger.debug(
            f"WorkerSyncer initialized with unreachable check mode: {envs.WORKER_UNREACHABLE_CHECK_MODE}"
        )

    async def start(self):
        client = self._http_client_getter()
        while True:
            await asyncio.sleep(self._interval)
            try:
                client = client or self._http_client_getter()
                if client is None:
                    logger.debug("HTTP client not available, skipping worker sync")
                    continue
                await self._sync_workers_states()
            except Exception as e:
                logger.error(f"Failed to sync workers: {e}")

    async def _sync_workers_states(self):
        """
        Sync workers' states by checking their reachability and readiness.
        """
        async with async_session() as session:
            all_workers = await Worker.all(session)

        if not all_workers:
            return

        identities = {worker.id: _probe_identity(worker) for worker in all_workers}

        original_unreachable = {worker.id: worker.unreachable for worker in all_workers}

        check_unreachable = self._should_check_unreachable(len(all_workers))
        probed_ids = set()
        if check_unreachable:
            now = datetime.now(timezone.utc)
            to_probe = [
                worker
                for worker in all_workers
                if worker.deleted_at is None
                and not worker.state.is_provisioning
                and not _is_in_unreachable_startup_grace(worker, now)
            ]
        elif self._should_probe_unreachable_recovery():
            # When auto mode pauses full sweeps above the threshold, probe a
            # bounded batch of already-unreachable workers each cycle so they
            # recover once reachable without unbounded fan-out during outages.
            to_probe = self._select_recovery_probe_batch(all_workers)
        else:
            to_probe = []

        if to_probe:
            probed_ids = {worker.id for worker in to_probe}
            await asyncio.gather(
                *(self._set_worker_unreachable(worker) for worker in to_probe)
            )

        maintenance_changed_ids = {
            worker.id
            for worker in all_workers
            if _set_maintenance_proxy_heartbeat(worker, check_unreachable)
        }
        state_changed_workers = self.filter_state_change_workers(all_workers)
        # Maintenance can hold state constant while endpoint reachability changes.
        changed_ids = {worker.id for worker in state_changed_workers}
        state_changed_workers.extend(
            worker
            for worker in all_workers
            if worker.id not in changed_ids
            and (
                worker.unreachable != original_unreachable[worker.id]
                or worker.id in maintenance_changed_ids
            )
        )

        should_update_workers = []
        state_to_worker_name = {
            WorkerStateEnum.NOT_READY: [],
            WorkerStateEnum.UNREACHABLE: [],
            WorkerStateEnum.READY: [],
            WorkerStateEnum.MAINTENANCE: [],
        }
        for worker in state_changed_workers:
            if worker and worker.state in state_to_worker_name:
                should_update_workers.append(worker)

        async with async_session() as session:
            current = await Worker.all_by_ids(
                session,
                [worker.id for worker in should_update_workers],
                for_update=True,
                refresh=True,
            )
            observed = {worker.id: worker for worker in should_update_workers}
            changed = []
            for worker in current:
                if (
                    worker.deleted_at is not None
                    or worker.state.is_provisioning
                    or _probe_identity(worker) != identities.get(worker.id)
                ):
                    continue
                prior = (worker.unreachable, worker.state, worker.state_message)
                if worker.id in probed_ids:
                    worker.unreachable = observed[worker.id].unreachable
                heartbeat_changed = _set_maintenance_proxy_heartbeat(
                    worker, check_unreachable
                )
                worker.compute_state()
                if (
                    heartbeat_changed
                    or (worker.unreachable, worker.state, worker.state_message) != prior
                ):
                    changed.append(worker)
                    state_to_worker_name[worker.state].append(worker.name)
            await WorkerService(session).batch_update(changed)

        for state, worker_names in state_to_worker_name.items():
            if worker_names:
                logger.info(f"Marked worker {', '.join(worker_names)} as {state}")

    _AUTO_UNREACHABLE_THRESHOLD = 50

    def _should_check_unreachable(self, worker_count: int) -> bool:
        """
        Determine if unreachable check should be performed based on mode and worker count.

        Args:
            worker_count: Total number of workers

        Returns:
            True if unreachable check should be performed, False otherwise
        """
        mode = envs.WORKER_UNREACHABLE_CHECK_MODE
        auto_threshold = self._AUTO_UNREACHABLE_THRESHOLD

        if mode == "disabled":
            return False
        elif mode == "enabled":
            return True
        elif mode == "auto":
            if worker_count > auto_threshold:
                return False
            return True
        else:
            logger.warning(
                f"Invalid WORKER_UNREACHABLE_CHECK_MODE: {mode}, defaulting to 'auto'"
            )
            # Default to auto behavior
            return worker_count <= auto_threshold

    def _should_probe_unreachable_recovery(self) -> bool:
        """Probe already-unreachable workers when auto mode pauses full sweeps."""
        return envs.WORKER_UNREACHABLE_CHECK_MODE != "disabled"

    def _select_recovery_probe_batch(self, workers: list[Worker]) -> list[Worker]:
        """Select up to _AUTO_UNREACHABLE_THRESHOLD unreachable workers round-robin."""
        candidates = sorted(
            (
                w
                for w in workers
                if w.deleted_at is None
                and not w.state.is_provisioning
                and w.unreachable
            ),
            key=lambda w: w.id or 0,
        )
        limit = self._AUTO_UNREACHABLE_THRESHOLD
        if len(candidates) <= limit:
            self._recovery_probe_cursor = 0
            return candidates
        start = self._recovery_probe_cursor % len(candidates)
        batch = [candidates[(start + i) % len(candidates)] for i in range(limit)]
        self._recovery_probe_cursor = (start + limit) % len(candidates)
        return batch

    async def _set_worker_unreachable(self, worker: Worker):
        worker.unreachable = not await is_worker_reachable(
            worker=worker,
            proxy_client=self._http_client_getter(),
            no_proxy_client=self._http_client_no_proxy_getter(),
            timeout_in_second=self._worker_unreachable_timeout,
        )

    @staticmethod
    def filter_state_change_workers(workers: list[Worker]) -> list[Worker]:
        """
        Filter workers whose state has changed.

        Args:
            workers: List of workers to check

        Returns:
            List of workers whose state has changed
        """
        state_changed_workers = []
        for worker in workers:
            original_worker_state = worker.state
            original_worker_state_message = worker.state_message

            worker.compute_state()

            if (
                worker.state != original_worker_state
                or worker.state_message != original_worker_state_message
            ):
                state_changed_workers.append(worker)
        return state_changed_workers


def _is_in_unreachable_startup_grace(worker: Worker, now: datetime) -> bool:
    """Give newly registered workers time to bind /healthz before probing."""
    grace = envs.WORKER_UNREACHABLE_STARTUP_GRACE_PERIOD
    if (
        grace <= 0
        or worker.unreachable
        or worker.heartbeat_time is not None
        or worker.created_at is None
    ):
        return False
    created_at = worker.created_at
    if created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=timezone.utc)
    return (now - created_at).total_seconds() < grace


def _probe_identity(worker: Worker) -> tuple:
    """Bind a network observation to the registration that was actually probed."""
    return (
        worker.cluster_id,
        worker.system_principal_id,
        worker.worker_uuid,
        worker.ip,
        worker.advertise_address,
        worker.port,
        worker.proxy_mode,
        worker.proxy_address,
        worker.token,
    )


def _set_maintenance_proxy_heartbeat(worker: Worker, check_unreachable: bool) -> bool:
    maintenance = worker.maintenance
    if maintenance is None:
        return False
    heartbeat_lost = (
        not check_unreachable
        and maintenance.enabled
        and worker.proxy_mode == ModelInstanceProxyModeEnum.WORKER
        and is_heartbeat_offline(worker, envs.WORKER_HEARTBEAT_GRACE_PERIOD)[0]
    )
    value = True if heartbeat_lost else None
    if maintenance.worker_proxy_heartbeat_lost == value:
        return False
    worker.maintenance = maintenance.model_copy(
        update={"worker_proxy_heartbeat_lost": value}
    )
    return True
