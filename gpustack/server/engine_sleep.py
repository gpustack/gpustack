"""Engines that keep their container while their deployment does not need them.

``gpustack.server.replica_drain_ops`` decides which replicas go to sleep, and
``gpustack.server.sleep_reconcile`` which wake. This module records such a
decision on the instance, has the owning Worker carry it out, and records the
outcome:

    RUNNING, draining -> SLEEPING(falling_asleep) -> SLEEPING(asleep)
                         SLEEPING(waking) -> RUNNING

An engine of a pool refuses new requests soon after it was withdrawn, once the
gateway had time to follow. See ``hold_to_drain``. So it is known to be idle as soon
as it is.

Every change of phase happens under the row locks of the deployment and the
instance, so of two decisions about the same engine -- waking it, or removing it
to free its devices -- only one can be taken. The Worker is asked after the
phase is committed, and asked again until it answers: a Server that takes over
continues from the row.

An engine that cannot go to sleep or does not come back properly is removed like
any other replica. Its deployment then starts a new one if it needs one.

The engines of a resource pool sleep under stricter rules, because others use
their GPU meanwhile. The pool alone says which may sleep, how many, and when one
may wake, and their Worker is asked for a ``guarded`` change.
"""

import asyncio
import logging
import time
from datetime import datetime, timezone
from typing import (
    Awaitable,
    Callable,
    Collection,
    Dict,
    Iterable,
    List,
    Optional,
    Protocol,
    Sequence,
    Tuple,
)

import aiohttp
from pydantic import ValidationError
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.schemas.models import (
    Model,
    ModelInstance,
    ModelInstanceLifecycleRequest,
    ModelInstanceLifecycleResult,
    ModelInstanceSleepStatus,
    ModelInstanceStateEnum,
    PoolSleepRefusal,
    ScalingRunIntentEnum,
    ScalingStatus,
    SleepPhaseEnum,
    SleepReasonEnum,
)
from gpustack.schemas.workers import Worker, WorkerStateEnum
from gpustack.server.coordinator.base import Coordinator
from gpustack.server.db import async_session
from gpustack.server.services import ModelInstanceService, ModelService
from gpustack.server.worker_request import request_to_worker
from gpustack.utils.model_instance_workers import (
    fills_place,
    get_model_instance_workloads,
    has_model_instance_stop_barrier,
    is_resting,
)
from gpustack.utils.engine_sleep import (
    FIRST_ANSWER_SECONDS,
    POOL_OBSTACLE_START,
    POOL_OBSTACLE_WAKING,
    POOL_SLEEP_ADAPTER,
    answered_differently,
    answers_slowly_at_first,
    drop_outdated_sleep,
    launched_for_sleep,
    pool_sleep_failed,
    pool_sleep_refused,
    refuse_pool_sleep,
    sleep_enabled,
    tells_of_pool_sleep,
)

logger = logging.getLogger(__name__)

DEFAULT_MAX_WARM_REPLICAS = 4

_ATTEMPT_SECONDS = 300
_RETRY_SECONDS = 3
# The Worker asks an engine that runs beside it.
_HOLD_SECONDS = 5
# How long the Worker may take before the container is given up. Waking may have
# to read the weights of a large model from disk.
_DEADLINE_SECONDS = {
    SleepPhaseEnum.FALLING_ASLEEP: 300,
    SleepPhaseEnum.WAKING: 1200,
}
# An unreachable Worker may come back, but a deployment that needs the replica
# should not wait for that for long.
_UNREACHABLE_SECONDS = 60
# Where others wait for the GPU, a new replica soon beats an old one that hangs.
_GUARDED_DEADLINE_SECONDS = {
    SleepPhaseEnum.FALLING_ASLEEP: 90,
    SleepPhaseEnum.WAKING: 120,
}


class SleepKeeper(Protocol):
    """Says which idle replicas are worth keeping. Provided by a plugin."""

    async def may_keep(
        self, session: AsyncSession, model: Model, instance_ids: Collection[int]
    ) -> Collection[int]:
        """The ones among idle replicas whose devices nobody was promised."""

    async def may_return(
        self, session: AsyncSession, instance_ids: Collection[int]
    ) -> Collection[int]:
        """The ones among leaving replicas whose devices nobody was promised.

        Asked for every deployment, also where no engine sleeps.
        """

    async def pool_sleeps(self, session: AsyncSession, model: Model) -> bool:
        """Whether the pool of a deployment lets its engines sleep."""

    async def pool_turn(self, session: AsyncSession, model: Model) -> Optional[str]:
        """The UUID of the GPU a deployment of a pool may use now, None for none."""

    async def make_room(
        self,
        session: AsyncSession,
        instance: ModelInstance,
        may_write: Callable[[AsyncSession], Awaitable[bool]],
    ) -> bool:
        """Stop another engine that sleeps on the GPU of one that is to wake.

        Returns:
            Whether one is on its way out, False if there is none.
        """


_keeper: Optional[SleepKeeper] = None


def install_keeper(keeper: Optional[SleepKeeper]) -> None:
    """Set the keeper of this process; without one no engine is kept."""
    global _keeper
    _keeper = keeper


def keeps_engines(model: Model) -> bool:
    """Whether replicas the deployment gives up may sleep instead.

    For one in a resource pool that is up to the pool, see ``pool_sleeps``.
    """
    return _keeper is not None and (sleep_enabled(model) or in_pool(model))


def in_pool(model: Model) -> bool:
    return getattr(model, "resource_pool_id", None) is not None


async def pool_sleeps(session: AsyncSession, model: Model) -> bool:
    """Whether new replicas of a pool's deployment are to be able to sleep."""
    return (
        _keeper is not None
        and pool_sleep_refused(model) is None
        and await _keeper.pool_sleeps(session, model)
    )


async def note_refused_sleep(
    session: AsyncSession, model: Model, instances: Iterable[ModelInstance]
) -> None:
    """Remember that a deployment only started without the options for sleep, and
    forget what was remembered of it before an edit.

    Its Worker tries that where the image may not know them. The caller holds the
    deployment's row lock, and commits.
    """
    if (status := drop_outdated_sleep(model)) is not None:
        await ModelService(session).update(
            model, {"scaling_status": status}, auto_commit=False
        )
    if not in_pool(model) or pool_sleep_refused(model) is not None:
        return
    for instance in instances:
        claim = instance.computed_resource_claim
        if (
            instance.state == ModelInstanceStateEnum.RUNNING
            and claim is not None
            and claim.pool_sleep is False
            and POOL_SLEEP_ADAPTER in (instance.adapter_state or {})
            and tells_of_pool_sleep(model, instance)
        ):
            await _refuse_sleep(session, model, POOL_OBSTACLE_START)
            return


async def _forget_failed_sleep(session: AsyncSession, model: Optional[Model]) -> None:
    """Take back that an engine could not sleep, now that one does."""
    if model is None or pool_sleep_failed(model) is None:
        return
    status = model.scaling_status.model_copy(update={"pool_sleep_refusal": None})
    await ModelService(session).update(
        model, {"scaling_status": status}, auto_commit=False
    )


async def _note_different_answer(session: AsyncSession, model: Model) -> None:
    """Have the engines stop from now on if the last one to wake was no better.

    A healthy engine may be off once. What stands in the way already is kept.
    """
    if pool_sleep_refused(model) is not None:
        return
    if answered_differently(model):
        await _refuse_sleep(session, model, POOL_OBSTACLE_WAKING)
        await _set_mismatch(session, model, None)
        return
    seen = refuse_pool_sleep(model, POOL_OBSTACLE_WAKING)
    await _set_mismatch(session, model, seen)


async def _set_mismatch(
    session: AsyncSession, model: Model, seen: Optional[PoolSleepRefusal]
) -> None:
    status = model.scaling_status or ScalingStatus()
    if status.pool_wake_mismatch == seen:
        return
    status = status.model_copy(update={"pool_wake_mismatch": seen})
    await ModelService(session).update(
        model, {"scaling_status": status}, auto_commit=False
    )


async def _note_resumed(
    session: AsyncSession, model: Model, instance_id: int, now: datetime
) -> None:
    """Note that a replica woke, if a request is waiting for the deployment."""
    status = model.scaling_status
    if status is None or status.wake_deadline_at is None:
        return
    resumed = {**(status.resumed_replicas or {}), str(instance_id): now}
    status = status.model_copy(update={"resumed_replicas": resumed})
    await ModelService(session).update(
        model, {"scaling_status": status}, auto_commit=False
    )


async def _refuse_sleep(session: AsyncSession, model: Model, code: str) -> None:
    status = (model.scaling_status or ScalingStatus()).model_copy(
        update={"pool_sleep_refusal": refuse_pool_sleep(model, code)}
    )
    await ModelService(session).update(
        model, {"scaling_status": status}, auto_commit=False
    )
    logger.warning("Engines of model %s stop instead of sleeping: %s", model.name, code)


async def on_its_turn(
    session: AsyncSession, model: Model, instances: Sequence[ModelInstance]
) -> Optional[List[ModelInstance]]:
    """The replicas of a pool's deployment that may be woken now.

    Waking one takes a GPU that another deployment may be on, so it waits for
    the pool like a new replica does.

    Returns:
        Those on the GPU the pool gave it, None while it has been given none.
    """
    uuid = await _keeper.pool_turn(session, model) if _keeper is not None else None
    if uuid is None:
        return None
    return [
        i
        for i in instances
        if i.computed_resource_claim is not None
        and uuid in (i.computed_resource_claim.gpu_uuids or {}).values()
    ]


async def not_promised(
    session: AsyncSession, leaving: Sequence[ModelInstance]
) -> List[ModelInstance]:
    """The leaving replicas that do not make room for somebody else."""
    if _keeper is None or not leaving:
        return list(leaving)
    ids = set(await _keeper.may_return(session, [i.id for i in leaving]))
    return [i for i in leaving if i.id in ids]


def can_fall_asleep(instance: ModelInstance) -> bool:
    return (
        instance.state == ModelInstanceStateEnum.RUNNING
        and instance.worker_id is not None
        and launched_for_sleep(instance)
        and not has_model_instance_stop_barrier(instance)
        and get_model_instance_workloads(instance) is None
        and not instance.spans_workers
    )


def max_warm_replicas(model: Model) -> int:
    limit = model.autoscaling_policy.sleep.max_warm_cache_replicas
    return DEFAULT_MAX_WARM_REPLICAS if limit is None else limit


def _aware(value: Optional[datetime]) -> datetime:
    if value is None:
        return datetime.min.replace(tzinfo=timezone.utc)
    return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)


def rested_since(instance: ModelInstance) -> Tuple[datetime, int]:
    """Sort key, the engine that has been asleep the longest first."""
    status = instance.sleep_status
    return _aware(status.last_slept_at or status.phase_since), instance.id


def is_held(model: Model) -> bool:
    """Whether a user holds the deployment asleep."""
    status = model.scaling_status
    return status is not None and status.run_intent == ScalingRunIntentEnum.SLEEP_HELD


def _is_warm(model: Model, instance: ModelInstance) -> bool:
    """Whether it counts towards the sleepers the deployment keeps.

    Those the user put to sleep do not, for as long as the deployment is held.
    """
    reason = instance.sleep_status.reason
    return reason == SleepReasonEnum.WARM_CACHE or not is_held(model)


async def _locked(
    session: AsyncSession, instance_ids: Iterable[int]
) -> List[ModelInstance]:
    rows = []
    for instance_id in sorted(instance_ids):
        row = await ModelInstance.one_by_id(
            session, instance_id, for_update=True, refresh=True
        )
        if row is not None:
            rows.append(row)
    return rows


async def put_to_sleep(
    session: AsyncSession,
    model: Model,
    idle_ids: Collection[int],
    *,
    held: bool = False,
) -> List[int]:
    """Let idle replicas sleep instead of stopping them.

    The caller holds the deployment's row lock and has proven that the replicas
    hold no request, and that nothing routes requests to them any more; the
    lock is released.

    Args:
        session: The reconcile pass's session.
        model: The deployment.
        idle_ids: Replicas without any work left.
        held: The user put the deployment to sleep, so the number of engines
            kept in reserve does not limit it.

    Returns:
        The ids that sleep from now on. The others are to be stopped.
    """
    if not idle_ids or not keeps_engines(model):
        return []
    if in_pool(model) and pool_sleep_refused(model) is not None:
        return []
    allowed = set(idle_ids) & set(await _keeper.may_keep(session, model, idle_ids))
    siblings = await ModelInstance.all_by_field(session, "model_id", model.id)
    warm: Dict[Optional[str], int] = {}
    for sibling in siblings:
        if is_resting(sibling) and sibling.draining_since is None:
            if _is_warm(model, sibling):
                warm[sibling.role] = warm.get(sibling.role, 0) + 1
    now = datetime.now(timezone.utc)
    if in_pool(model):
        # The keeper has counted them, by GPU.
        limit, reason, level = len(allowed), SleepReasonEnum.POOL, "L1"
        warm = {}
    else:
        limit = max_warm_replicas(model)
        reason = SleepReasonEnum.HELD if held else SleepReasonEnum.WARM_CACHE
        level = "L2" if model.autoscaling_policy.sleep.level == "L2" else "L1"
    kept = []
    for row in await _locked(session, allowed):
        if not can_fall_asleep(row):
            continue
        if not held:
            if warm.get(row.role, 0) >= limit:
                continue
            warm[row.role] = warm.get(row.role, 0) + 1
        await row.update(
            session,
            {
                "state": ModelInstanceStateEnum.SLEEPING,
                "state_message": "",
                "draining_since": None,
                "sleep_status": ModelInstanceSleepStatus(
                    phase=SleepPhaseEnum.FALLING_ASLEEP,
                    max_level=level,
                    reason=reason,
                    phase_since=now,
                ),
            },
            auto_commit=False,
        )
        kept.append(row)
    await session.commit()
    if kept:
        await ModelInstanceService(session).invalidate_instances(kept)
        logger.info(
            "Putting idle replicas of model %s to sleep: %s",
            model.name,
            [row.name for row in kept],
        )
        driver.ensure(kept)
    return [row.id for row in kept]


def _wake_order(instance: ModelInstance):
    """Sort key, descending: the ones the user put to sleep come first, then
    those that are back the fastest."""
    return (
        instance.sleep_status.reason == SleepReasonEnum.HELD,
        instance.sleep_status.current_level != "L2",
        rested_since(instance),
    )


# When each Worker that is out of reach was first seen so, on the monotonic clock.
# Kept by the server that leads; one that takes over counts from its own start.
_unreachable_since: Dict[int, float] = {}


def note_workers(workers: Iterable[Worker]) -> None:
    """Remember since when Workers are out of reach, given all of them."""
    now = time.monotonic()
    away = {
        worker.id: _unreachable_since.get(worker.id, now)
        for worker in workers
        if worker.state == WorkerStateEnum.UNREACHABLE
    }
    _unreachable_since.clear()
    _unreachable_since.update(away)


def can_be_woken(instance: ModelInstance) -> bool:
    return (
        is_resting(instance)
        and instance.draining_since is None
        and instance.state == ModelInstanceStateEnum.SLEEPING
    )


async def out_of_reach(
    session: AsyncSession, instances: Iterable[ModelInstance]
) -> List[int]:
    """Sleeping replicas whose Worker went out of reach a moment ago.

    A Worker that restarts is back within seconds and its engines with it, long
    before a new replica would serve. So for ``_UNREACHABLE_SECONDS`` these are
    worth waiting for.
    """
    resting = [i for i in instances if can_be_woken(i)]
    if not resting:
        return []
    now = time.monotonic()
    away = {
        worker.id
        for worker in await Worker.all_by_ids(session, {i.worker_id for i in resting})
        if worker.state == WorkerStateEnum.UNREACHABLE
        and now - _unreachable_since.setdefault(worker.id, now) < _UNREACHABLE_SECONDS
    }
    return [i.id for i in resting if i.worker_id in away]


async def wake(
    session: AsyncSession,
    model: Model,
    instances: Sequence[ModelInstance],
    count: int,
) -> List[int]:
    """Wake up to ``count`` sleeping replicas of one role.

    The caller holds the deployment's row lock; it is released only if a
    replica is woken.

    The ones the user put to sleep come first, then those that are back the
    fastest.

    Returns:
        The ids that will serve again.
    """
    resting = [i for i in instances if can_be_woken(i)]
    if count <= 0 or not resting:
        return []
    workers = {
        worker.id
        for worker in await Worker.all_by_ids(session, {i.worker_id for i in resting})
        if worker.state == WorkerStateEnum.READY
    }
    ranked = sorted(
        (i for i in resting if i.worker_id in workers), key=_wake_order, reverse=True
    )
    woken = []
    now = datetime.now(timezone.utc)
    for row in await _locked(session, [i.id for i in ranked[:count]]):
        if (
            row.draining_since is not None
            or row.state != ModelInstanceStateEnum.SLEEPING
            or not is_resting(row)
        ):
            # Taken for its devices in the meantime.
            continue
        status = row.sleep_status.model_copy(
            update={"phase": SleepPhaseEnum.WAKING, "phase_since": now}
        )
        await row.update(session, {"sleep_status": status}, auto_commit=False)
        woken.append(row)
    if woken:
        await session.commit()
        await ModelInstanceService(session).invalidate_instances(woken)
        logger.info(
            "Waking replicas of model %s: %s", model.name, [row.name for row in woken]
        )
        driver.ensure(woken)
    return [row.id for row in woken]


async def remove_resting(
    session: AsyncSession,
    instance_ids: Collection[int],
    why: str,
    may_write: Optional[Callable[[AsyncSession], Awaitable[bool]]] = None,
) -> List[int]:
    """Stop sleeping replicas and release their devices.

    Their rows, and with them their claims, stay until the Workers confirm that
    the containers are gone. Those that are being woken are left alone: waking
    one and removing it are decided under the same row lock.

    Args:
        may_write: Asked with the rows locked whether this server still may
            decide; nothing is removed if not.

    Returns:
        The ids that are being removed.
    """
    now = datetime.now(timezone.utc)
    removed = []
    # The order every writer of a deployment and its instances follows.
    seen = await ModelInstance.all_by_ids(session, instance_ids)
    for model_id in sorted({row.model_id for row in seen}):
        await Model.one_by_id(session, model_id, for_update=True)
    rows = await _locked(session, instance_ids)
    if may_write is not None and not await may_write(session):
        await session.rollback()
        return []
    for row in rows:
        if not is_resting(row):
            continue
        if row.draining_since is None:
            await row.update(session, {"draining_since": now}, auto_commit=False)
        removed.append(row)
    await session.commit()
    if not removed:
        return []
    service = ModelInstanceService(session)
    await service.invalidate_instances(removed)
    logger.info("Removing sleeping replicas %s: %s", [r.name for r in removed], why)
    ids = [row.id for row in removed]
    await service.stop_drained(ids)
    return ids


def _places_wanted(model: Model, role: Optional[str]) -> int:
    if model.replicas == 0:
        return 0
    for spec in model.roles or []:
        if spec.name == role:
            return spec.replicas
    return model.replicas


async def next_look_at_sleepers(
    session: AsyncSession, model: Model, instances: Sequence[ModelInstance]
) -> Optional[float]:
    """Seconds until a deployment with empty places should ask again whether the
    Workers of its sleepers are back, None when it waits for none."""
    missing = {
        role
        for role in {i.role for i in instances if can_be_woken(i)}
        if sum(fills_place(i) for i in instances if i.role == role)
        < _places_wanted(model, role)
    }
    waiting = await out_of_reach(session, [i for i in instances if i.role in missing])
    return _RETRY_SECONDS if waiting else None


def surplus_resting(model: Model, instances: Iterable[ModelInstance]) -> List[int]:
    """Sleeping replicas beyond what the deployment keeps, oldest first out.

    Those about to be woken for places the deployment wants filled are not
    counted: they are kept whatever the limit. A resource pool counts for itself.
    """
    if in_pool(model):
        return []
    instances = list(instances)
    by_role: Dict[Optional[str], List[ModelInstance]] = {}
    for instance in instances:
        if is_resting(instance) and instance.draining_since is None:
            by_role.setdefault(instance.role, []).append(instance)
    limit = max_warm_replicas(model)
    surplus = []
    for role, members in by_role.items():
        filled = sum(fills_place(i) for i in instances if i.role == role)
        missing = max(0, _places_wanted(model, role) - filled)
        woken = sorted(members, key=_wake_order, reverse=True)[:missing]
        warm = [i for i in members if i not in woken and _is_warm(model, i)]
        surplus.extend(
            i.id for i in sorted(warm, key=rested_since)[: max(0, len(warm) - limit)]
        )
    return surplus


def _attempt_seconds(
    request: ModelInstanceLifecycleRequest, worker: Optional[Worker] = None
) -> float:
    if request.action == "HOLD":
        return _HOLD_SECONDS
    return _guarded_deadline(request, worker) if request.guarded else _ATTEMPT_SECONDS


def _guarded_deadline(
    request: ModelInstanceLifecycleRequest, worker: Optional[Worker]
) -> float:
    if request.action == "WAKE":
        return _GUARDED_DEADLINE_SECONDS[SleepPhaseEnum.WAKING]
    seconds = _GUARDED_DEADLINE_SECONDS[SleepPhaseEnum.FALLING_ASLEEP]
    status = worker.status if worker is not None else None
    devices = (status.gpu_devices if status is not None else None) or []
    if any(answers_slowly_at_first(device.type) for device in devices):
        # The Worker has the engine answer something before its sleep.
        seconds += FIRST_ANSWER_SECONDS
    return seconds


class _SleepDriver:
    """Has the Workers carry out what the rows say, one task per instance.

    Only the server that leads may do so. One that lost its lease neither asks a
    Worker for anything nor records an answer, even before it notices.
    """

    # Without one there is no other server.
    _coordinator: Optional[Coordinator] = None

    def __init__(self):
        self._tasks: Dict[int, asyncio.Task] = {}
        self._client: Optional[aiohttp.ClientSession] = None

    def start(self, coordinator: Coordinator) -> None:
        """Fence everything from now on with the coordinator's lease."""
        self._coordinator = coordinator

    async def close(self) -> None:
        """End every task and connection.

        The rows keep what is unfinished, and the next leader goes on from there.
        """
        tasks = list(self._tasks.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._tasks.clear()
        client, self._client = self._client, None
        if client is not None and not client.closed:
            await client.close()

    async def _leads(self, session: AsyncSession, for_write: bool = True) -> bool:
        """Whether this server leads, as part of the session's transaction.

        Args:
            for_write: False if that transaction writes nothing.
        """
        if self._coordinator is None:
            return True
        return await self._coordinator.leader_epoch(session, for_write) is not None

    def ensure(self, instances: Iterable[ModelInstance]) -> None:
        """See to it that every unfinished change among these is pursued."""
        for instance in instances:
            status = instance.sleep_status
            if (
                status is None
                or status.phase == SleepPhaseEnum.ASLEEP
                or instance.state != ModelInstanceStateEnum.SLEEPING
                or instance.draining_since is not None
                or instance.id in self._tasks
            ):
                continue
            task = asyncio.create_task(self._pursue(instance.id))
            self._tasks[instance.id] = task
            task.add_done_callback(lambda _, id=instance.id: self._tasks.pop(id, None))

    async def _pursue(self, instance_id: int) -> None:
        """Ask until the instance has reached the state its row asks for."""
        started: Dict[SleepPhaseEnum, float] = {}
        while True:
            try:
                async with async_session() as session:
                    instance = await ModelInstance.one_by_id(session, instance_id)
                    status = instance.sleep_status if instance is not None else None
                    if (
                        status is None
                        or status.phase == SleepPhaseEnum.ASLEEP
                        or instance.state != ModelInstanceStateEnum.SLEEPING
                        or instance.draining_since is not None
                    ):
                        return
                    leads = await self._leads(session, for_write=False)
                    phase = status.phase
                    worker = await Worker.one_by_id(session, instance.worker_id)
                    request = ModelInstanceLifecycleRequest(
                        action=("WAKE" if phase == SleepPhaseEnum.WAKING else "SLEEP"),
                        sleep_level=status.max_level,
                        restart_count=instance.restart_count or 0,
                        guarded=status.reason == SleepReasonEnum.POOL,
                    )
                deadline = (
                    _guarded_deadline(request, worker)
                    if request.guarded
                    else _DEADLINE_SECONDS[phase]
                )
                if not leads:
                    # It may only be late to renew its lease.
                    await asyncio.sleep(_RETRY_SECONDS)
                    continue
                since = started.setdefault(phase, time.monotonic())
                result, reachable = await self._ask(worker, instance_id, request)
                spent = time.monotonic() - since
                if result is None and (
                    spent >= deadline
                    or (not reachable and spent >= _UNREACHABLE_SECONDS)
                ):
                    result = ModelInstanceLifecycleResult(
                        outcome="failed", detail="the Worker did not answer in time"
                    )
                if result is not None and result.outcome == "no_room":
                    if spent < deadline and await self._make_room(instance_id):
                        await asyncio.sleep(_RETRY_SECONDS)
                        continue
                    result = result.model_copy(update={"outcome": "failed"})
                if result is not None:
                    await self._record(instance_id, request, phase, result)
                    continue
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Cannot change the sleep of instance %s", instance_id)
            await asyncio.sleep(_RETRY_SECONDS)

    async def _make_room(self, instance_id: int) -> bool:
        """Have another sleeper leave the GPU of one that does not fit there."""
        if _keeper is None:
            return False
        async with async_session() as session:
            instance = await ModelInstance.one_by_id(session, instance_id)
            return instance is not None and await _keeper.make_room(
                session, instance, self._leads
            )

    async def _ask(
        self,
        worker: Optional[Worker],
        instance_id: int,
        request: ModelInstanceLifecycleRequest,
    ) -> Tuple[Optional[ModelInstanceLifecycleResult], bool]:
        """One request to the Worker: its answer, and whether it was there."""
        if worker is None:
            return (
                ModelInstanceLifecycleResult(outcome="failed", detail="no Worker"),
                False,
            )
        if self._client is None or self._client.closed:
            self._client = aiohttp.ClientSession()
        try:
            response, body = await request_to_worker(
                worker=worker,
                method="POST",
                path=f"worker/model-instances/{instance_id}/lifecycle",
                proxy_client=self._client,
                no_proxy_client=self._client,
                data=request.model_dump_json().encode(),
                headers={"Content-Type": "application/json"},
                timeout=aiohttp.ClientTimeout(
                    total=_attempt_seconds(request, worker),
                    sock_connect=5,
                ),
                raise_on_error=False,
            )
            if response.status == 200:
                return ModelInstanceLifecycleResult.model_validate_json(body), True
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as e:
            logger.warning("Cannot reach worker %s: %s", worker.name, type(e).__name__)
            # A timeout after the connection was made means the Worker got the
            # request and is slow. A connect timeout is also a TimeoutError,
            # but it is what a Worker whose network is down looks like, and
            # one that is not there must not be given the slow one's time.
            return None, isinstance(e, asyncio.TimeoutError) and not isinstance(
                e, aiohttp.ConnectionTimeoutError
            )
        except ValidationError:
            logger.warning("Worker %s answered in an unknown form", worker.name)
            return None, True
        if response.status == 404:
            # It does not run the instance, or is too old to know the request.
            return (
                ModelInstanceLifecycleResult(
                    outcome="failed", detail="not known to its Worker"
                ),
                True,
            )
        logger.debug(
            "Worker %s answered %s for instance %s",
            worker.name,
            response.status,
            instance_id,
        )
        return None, True

    async def _record(
        self,
        instance_id: int,
        request: ModelInstanceLifecycleRequest,
        phase: SleepPhaseEnum,
        result: ModelInstanceLifecycleResult,
    ) -> None:
        async with async_session() as session:
            seen = await ModelInstance.one_by_id(session, instance_id)
            if seen is None:
                return
            # The order every writer of a deployment and its instances follows.
            model = await Model.one_by_id(
                session, seen.model_id, for_update=True, refresh=True
            )
            row = await ModelInstance.one_by_id(
                session, instance_id, for_update=True, refresh=True
            )
            if (
                row is None
                or row.state != ModelInstanceStateEnum.SLEEPING
                or row.draining_since is not None
                or row.sleep_status is None
                or row.sleep_status.phase != phase
                or (row.restart_count or 0) != request.restart_count
                or not await self._leads(session)
            ):
                await session.rollback()
                return
            now = datetime.now(timezone.utc)
            service = ModelInstanceService(session)
            if result.outcome == "asleep" and phase == SleepPhaseEnum.FALLING_ASLEEP:
                status = row.sleep_status.model_copy(
                    update={
                        "phase": SleepPhaseEnum.ASLEEP,
                        "phase_since": now,
                        "last_slept_at": now,
                        "current_level": result.sleep_level,
                        "residual_vram_bytes": result.residual_vram_bytes,
                        "locked_ram_bytes": result.locked_ram_bytes,
                    }
                )
                await _forget_failed_sleep(session, model)
                await service.update(row, {"sleep_status": status})
            elif result.outcome == "awake" and phase == SleepPhaseEnum.WAKING:
                if model is not None:
                    await _set_mismatch(session, model, None)
                    await _note_resumed(session, model, row.id, now)
                await service.update(
                    row,
                    {
                        "state": ModelInstanceStateEnum.RUNNING,
                        "state_message": "",
                        "sleep_status": None,
                    },
                )
                logger.info("Model instance %s is awake again", row.name)
            else:
                logger.warning(
                    "Model instance %s could not %s, removing it: %s",
                    row.name,
                    "wake" if phase == SleepPhaseEnum.WAKING else "fall asleep",
                    result.detail,
                )
                if result.code and model is not None and in_pool(model):
                    await self._note_problem(session, model, row, result.code)
                status = row.sleep_status.model_copy(update={"failed": True})
                await row.update(
                    session,
                    {"draining_since": now, "sleep_status": status},
                    auto_commit=False,
                )
                await session.commit()
                await service.invalidate_instances([row])
                await service.stop_drained([instance_id])

    async def _note_problem(
        self, session: AsyncSession, model: Model, row: ModelInstance, code: str
    ) -> None:
        if not tells_of_pool_sleep(model, row):
            return
        if code == POOL_OBSTACLE_WAKING:
            await _note_different_answer(session, model)
        else:
            await _refuse_sleep(session, model, code)


driver = _SleepDriver()


async def hold_to_drain(
    session: AsyncSession, instances: Sequence[ModelInstance]
) -> Optional[bool]:
    """Have withdrawn engines refuse new requests, and ask if they have any left.

    A request that still arrives over the withdrawn route is refused, and the engine
    never sees it. So nobody has to prove that none arrives any more.
    The hold lapses unless this is called again, and ends when a replica is
    returned to service.

    Ends the transaction, and with it every row lock, before it asks.

    Returns:
        Whether all of them are done with their requests, None if that is not
        known of one of them.
    """
    workers = {
        worker.id: worker
        for worker in await Worker.all_by_ids(session, {i.worker_id for i in instances})
    }
    asked = [
        (
            workers.get(i.worker_id),
            i.id,
            ModelInstanceLifecycleRequest(
                action="HOLD", restart_count=i.restart_count or 0, guarded=True
            ),
        )
        for i in instances
    ]
    await session.commit()
    outcomes = set()
    for answer in await asyncio.gather(
        *(driver._ask(*each) for each in asked), return_exceptions=True
    ):
        if isinstance(answer, BaseException):
            logger.warning("Cannot ask an engine to finish: %s", type(answer).__name__)
            return None
        outcomes.add(answer[0].outcome if answer[0] is not None else None)
    if not outcomes <= {"quiet", "busy"}:
        return None
    return "busy" not in outcomes
