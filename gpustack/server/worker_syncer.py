import asyncio
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Optional

import aiohttp
from sqlalchemy import and_, func, or_
from sqlalchemy.orm import load_only
from sqlmodel import select

from gpustack.schemas.workers import Maintenance, Worker, WorkerStateEnum
from gpustack.schemas.config import ModelInstanceProxyModeEnum
from gpustack.server.replicas import engine_sleep
from gpustack.server.cluster_load import (
    parse_raw_maintenance,
    raw_worker_maintenance_text_column,
    session_dialect_name,
)
from gpustack.server.db import async_session
from gpustack.server.services import WorkerService
from gpustack.server.worker_request import is_worker_reachable
from gpustack import envs
from gpustack.utils.network import is_heartbeat_offline

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class _SyncWorkerRow:
    """Lightweight projection of Worker columns inspected by WorkerSyncer.

    Avoids instantiating full SQLModel Worker ORM objects for every worker in
    the fleet on each periodic state-sync pass; rows that actually change state
    are reloaded as locked Worker ORM instances before writing.
    """

    id: int
    name: str
    cluster_id: Optional[int]
    system_principal_id: Optional[int]
    worker_uuid: Optional[str]
    ip: Optional[str]
    advertise_address: Optional[str]
    port: Optional[int]
    proxy_mode: Optional[ModelInstanceProxyModeEnum]
    proxy_address: Optional[str]
    token: Optional[str]
    state: WorkerStateEnum
    state_message: Optional[str]
    heartbeat_time: Optional[datetime]
    unreachable: bool
    maintenance: Optional[Maintenance]
    deleted_at: Optional[datetime]

    def get_dial_address(self) -> Optional[str]:
        return Worker.get_dial_address(self)

    def get_proxy_address(self) -> Optional[str]:
        return Worker.get_proxy_address(self)

    def compute_state(self) -> None:
        Worker.compute_state(self)


def _build_sync_worker_rows(rows) -> list[_SyncWorkerRow]:
    return [
        _SyncWorkerRow(
            row[0],
            row[1],
            row[2],
            row[3],
            row[4],
            row[5],
            row[6],
            row[7],
            row[8],
            row[9],
            row[10],
            row[11],
            row[12],
            row[13],
            row[14],
            parse_raw_maintenance(row[15]),
            row[16],
        )
        for row in rows
    ]


_HEARTBEAT_SQL_SAFETY_MARGIN_SECONDS = 2

_SYNCABLE_STATES = (
    WorkerStateEnum.NOT_READY,
    WorkerStateEnum.UNREACHABLE,
    WorkerStateEnum.READY,
    WorkerStateEnum.MAINTENANCE,
)


def _build_sync_worker_stmt(*, candidates_only: bool = False):
    stmt = select(
        Worker.id,
        Worker.name,
        Worker.cluster_id,
        Worker.system_principal_id,
        Worker.worker_uuid,
        Worker.ip,
        Worker.advertise_address,
        Worker.port,
        Worker.proxy_mode,
        Worker.proxy_address,
        Worker.token,
        Worker.state,
        Worker.state_message,
        Worker.heartbeat_time,
        Worker.unreachable,
        raw_worker_maintenance_text_column(),
        Worker.deleted_at,
    )
    if candidates_only:
        grace = max(
            0,
            envs.WORKER_HEARTBEAT_GRACE_PERIOD - _HEARTBEAT_SQL_SAFETY_MARGIN_SECONDS,
        )
        cutoff = datetime.now(timezone.utc) - timedelta(seconds=grace)
        raw_maint = raw_worker_maintenance_text_column()
        stmt = stmt.where(
            or_(
                Worker.state != WorkerStateEnum.READY,
                Worker.state_message.is_not(None),
                Worker.unreachable.is_(True),
                and_(Worker.maintenance.is_not(None), raw_maint != "null"),
                Worker.heartbeat_time.is_(None),
                Worker.heartbeat_time <= cutoff,
            )
        )
    return stmt


async def _load_sync_workers(
    session,
    *,
    should_check_unreachable: Optional[Callable[[int], bool]] = None,
    candidates_only: Optional[bool] = None,
) -> tuple[list[Any], Optional[bool]]:
    """Load the columns needed for reachability and heartbeat state checks.

    When active reachability probing is disabled (explicitly or via the ``auto``
    fleet-size threshold), or when ``candidates_only=True`` is requested by the
    heartbeat-only loop, push the conservative state-transition filter into SQL
    so steady-state READY workers with fresh heartbeats are skipped without
    transferring or materializing the full fleet every tick.
    """
    if not session_dialect_name(session):
        workers = await Worker.all(
            session,
            options=[
                load_only(
                    Worker.id,
                    Worker.name,
                    Worker.cluster_id,
                    Worker.system_principal_id,
                    Worker.worker_uuid,
                    Worker.ip,
                    Worker.advertise_address,
                    Worker.port,
                    Worker.proxy_mode,
                    Worker.proxy_address,
                    Worker.token,
                    Worker.state,
                    Worker.state_message,
                    Worker.heartbeat_time,
                    Worker.unreachable,
                    Worker.maintenance,
                    Worker.deleted_at,
                )
            ],
        )
        return workers, None

    conn = await session.connection()
    check_unreachable: Optional[bool] = None
    if candidates_only is None:
        if should_check_unreachable is not None:
            mode = envs.WORKER_UNREACHABLE_CHECK_MODE
            if mode in ("disabled", "enabled"):
                check_unreachable = should_check_unreachable(0)
            else:
                total_count = int(
                    (await conn.execute(select(func.count(Worker.id)))).scalar_one()
                    or 0
                )
                if total_count == 0:
                    return [], False
                check_unreachable = should_check_unreachable(total_count)
        candidates_only = check_unreachable is False

    stmt = _build_sync_worker_stmt(candidates_only=candidates_only)
    rows = (await conn.execute(stmt)).fetchall()
    if not rows:
        return [], check_unreachable
    if len(rows) > 100:
        return await asyncio.to_thread(_build_sync_worker_rows, rows), check_unreachable
    return _build_sync_worker_rows(rows), check_unreachable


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
        heartbeat_interval=5,
    ):
        self._interval = interval
        self._worker_unreachable_timeout = worker_unreachable_timeout
        self._heartbeat_interval = heartbeat_interval
        self._http_client_getter = http_client_getter
        self._http_client_no_proxy_getter = http_client_no_proxy_getter

        logger.debug(
            f"WorkerSyncer initialized with unreachable check mode: {envs.WORKER_UNREACHABLE_CHECK_MODE}"
        )

    async def start(self):
        await asyncio.gather(
            self._run_heartbeat_loop(),
            self._run_reachability_loop(),
        )

    async def _run_heartbeat_loop(self):
        while True:
            await asyncio.sleep(self._heartbeat_interval)
            try:
                await self._sync_workers_heartbeats()
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.error(f"Failed to sync worker heartbeats: {e}")

    async def _run_reachability_loop(self):
        client = self._http_client_getter()
        while True:
            await asyncio.sleep(self._interval)
            try:
                client = client or self._http_client_getter()
                if client is None:
                    logger.debug("HTTP client not available, skipping worker sync")
                    continue
                await self._sync_workers_states()
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.error(f"Failed to sync workers: {e}")

    async def _sync_workers_heartbeats(self):
        """
        Sync workers' readiness based solely on persisted heartbeat timestamps.
        """
        async with async_session() as session:
            all_workers, _ = await _load_sync_workers(
                session,
                candidates_only=True,
            )

        if not all_workers:
            return

        state_changed_workers = self.filter_state_change_workers(all_workers)
        should_update_workers = [
            worker
            for worker in state_changed_workers
            if worker and worker.state in _SYNCABLE_STATES
        ]
        if not should_update_workers:
            return

        state_to_worker_name = {state: [] for state in _SYNCABLE_STATES}
        async with async_session() as session:
            current = await Worker.all_by_ids(
                session,
                [worker.id for worker in should_update_workers],
                for_update=True,
                refresh=True,
            )
            changed = []
            for worker in current:
                if worker.deleted_at is not None or worker.state.is_provisioning:
                    continue
                prior = (worker.state, worker.state_message)
                worker.compute_state()
                if (worker.state, worker.state_message) != prior:
                    changed.append(worker)
                    state_to_worker_name[worker.state].append(worker.name)
            await WorkerService(session).batch_update(changed, sync_coordinator=False)

        for state, worker_names in state_to_worker_name.items():
            if worker_names:
                logger.info(f"Marked worker {', '.join(worker_names)} as {state}")

    async def _sync_workers_states(self):
        """
        Sync workers' states by checking their reachability and readiness.
        """
        async with async_session() as session:
            all_workers, check_unreachable = await _load_sync_workers(
                session,
                should_check_unreachable=self._should_check_unreachable,
            )

        if not all_workers:
            return

        identities = {worker.id: _probe_identity(worker) for worker in all_workers}

        original_unreachable = {worker.id: worker.unreachable for worker in all_workers}

        if check_unreachable is None:
            check_unreachable = self._should_check_unreachable(len(all_workers))
        workers_to_probe = []
        if check_unreachable:
            workers_to_probe = [
                worker for worker in all_workers if _should_probe_worker(worker)
            ]
        elif envs.WORKER_UNREACHABLE_CHECK_MODE != "disabled":
            # Only a probe clears the flag, so keep probing workers marked before
            # the fleet outgrew the auto threshold. No worker is newly marked
            # above it, which bounds this set. Select by the flag rather than the
            # state: maintenance mode hides it from the state, but the flag still
            # blocks the inference path.
            workers_to_probe = [
                worker
                for worker in all_workers
                if worker.unreachable
                and worker.deleted_at is None
                and _should_probe_worker(worker)
            ]
        probed_ids = {worker.id for worker in workers_to_probe}
        await asyncio.gather(
            *(self._set_worker_unreachable(worker) for worker in workers_to_probe)
        )

        maintenance_changed_ids = {
            worker.id
            for worker in all_workers
            if _set_maintenance_proxy_heartbeat(worker, check_unreachable)
        }
        state_changed_workers = self.filter_state_change_workers(all_workers)
        engine_sleep.note_workers(all_workers)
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
        state_to_worker_name = {state: [] for state in _SYNCABLE_STATES}
        for worker in state_changed_workers:
            if worker and worker.state in state_to_worker_name:
                should_update_workers.append(worker)

        if not should_update_workers:
            return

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
                    or (
                        worker.id in probed_ids
                        and not _probe_observation_matches(
                            worker,
                            identities.get(worker.id),
                            observed[worker.id].unreachable,
                        )
                    )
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
            # Fleet-wide state flips (e.g. restart or partition heal) can update
            # hundreds of workers in one tick; skip per-worker coordinator
            # broadcasts and rely on WorkerService.get_by_id's 15s TTL in HA.
            await WorkerService(session).batch_update(changed, sync_coordinator=False)

        for state, worker_names in state_to_worker_name.items():
            if worker_names:
                logger.info(f"Marked worker {', '.join(worker_names)} as {state}")

    def _should_check_unreachable(self, worker_count: int) -> bool:
        """
        Determine if unreachable check should be performed based on mode and worker count.

        Args:
            worker_count: Total number of workers

        Returns:
            True if unreachable check should be performed, False otherwise
        """
        mode = envs.WORKER_UNREACHABLE_CHECK_MODE
        auto_threshold = 50  # Auto-disable threshold for worker count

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


def _should_probe_worker(worker: Worker) -> bool:
    """Return whether a worker should be actively probed over HTTP.

    Non-maintenance workers whose heartbeat is already past the grace period
    are marked NOT_READY from DB state alone; skipping their probe avoids
    burning the reachability timeout budget on suspended or dead workers.
    Maintenance workers keep being probed because gateway inference routing
    relies on ``unreachable`` while ``state`` remains ``MAINTENANCE``.
    """
    if worker.state.is_provisioning:
        return False
    if worker.maintenance and worker.maintenance.enabled:
        return True
    return not is_heartbeat_offline(worker, envs.WORKER_HEARTBEAT_GRACE_PERIOD)[0]


def _probe_registration_identity(worker: Worker) -> tuple:
    """Registration fields that remain constant across a tunnel disconnect."""
    return (
        worker.cluster_id,
        worker.system_principal_id,
        worker.worker_uuid,
        worker.ip,
        worker.advertise_address,
        worker.port,
        worker.proxy_mode,
        worker.token,
    )


def _probe_identity(worker: Worker) -> tuple:
    """Bind a network observation to the registration that was actually probed."""
    return (*_probe_registration_identity(worker), worker.proxy_address)


def _probe_observation_matches(
    worker: Worker,
    probed_identity: Optional[tuple],
    observed_unreachable: bool,
) -> bool:
    """Return whether a probe observation still applies to the locked row.

    Normally every field of ``_probe_identity`` must match so a late probe
    cannot overwrite a re-registered worker. When a TUNNEL worker's disconnect
    callback clears ``proxy_address`` to ``None`` while a probe is in flight, a
    failed probe (``observed_unreachable=True``) with all other identity fields
    unchanged still describes that disconnected worker and must not be dropped.
    """
    if _probe_identity(worker) == probed_identity:
        return True
    if (
        not observed_unreachable
        or probed_identity is None
        or worker.proxy_mode != ModelInstanceProxyModeEnum.TUNNEL
        or worker.proxy_address is not None
    ):
        return False
    return _probe_registration_identity(worker) == probed_identity[:-1]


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
