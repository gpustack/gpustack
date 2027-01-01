"""The seam through which a plugin takes part in scheduling.

A policy ranks the instances waiting to be placed and withholds resources that
are promised to one of them. It never places anything: filters, selectors and
the write of a placement stay with the scheduler. Without a policy the
scheduler serves instances in arrival order and withholds nothing.
"""

import asyncio
import logging
from asyncio import wait_for
from dataclasses import dataclass
from typing import (
    Awaitable,
    Callable,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.policies.base import Allocated, ModelInstanceScheduleCandidate
from gpustack.schemas.models import ComputedResourceClaim, ModelInstance
from gpustack.schemas.workers import Worker

logger = logging.getLogger(__name__)

# How long a waiting instance is held back for a more important one that is
# still being evaluated. Evaluating may download metadata, so it is bounded.
EVALUATION_GRACE_SECONDS = 15
PRIORITIZE_TIMEOUT_SECONDS = 5
ADMISSION_RETRY_INITIAL_SECONDS = 1
ADMISSION_RETRY_MAX_SECONDS = 30


@dataclass(frozen=True)
class _AdmissionRetry:
    delay: float
    ready_at: float


@dataclass(frozen=True)
class DispatchPriority:
    """Where an instance stands among those waiting to be placed."""

    level: int
    """Class of importance. Never changes while the instance waits."""
    score: int
    """Order among all waiting instances, highest first. One of a higher level needs
    the higher score, or it is waited for and then not served first."""
    arrival_order: bool = False
    """Whether it is served in arrival order among the instances like it."""


class ScheduleHolds:
    """Resources withheld from the instances one scheduling pass places.

    This base class withholds nothing.
    """

    stale: bool = False
    """Set when a placement was abandoned because ``admit`` refused it."""

    @property
    def resources(self) -> Mapping[int, Allocated]:
        """What to count as occupied on top of the actual claims, by Worker."""
        return {}

    @property
    def closed_workers(self) -> Mapping[int, str]:
        """Workers the instances must not be placed on at all, and why.

        Unlike ``resources`` this also keeps off an instance that needs no GPU.
        """
        return {}

    def refusal(self, candidate: ModelInstanceScheduleCandidate) -> Optional[str]:
        """Why a candidate must not be used, for the user of the instance.

        Selectors may offer an overcommitted candidate, which ignores what is
        counted as occupied.
        """
        return None

    def bind(
        self,
        candidate: ModelInstanceScheduleCandidate,
        claim: Optional[ComputedResourceClaim],
    ) -> Optional[ComputedResourceClaim]:
        """The claim to store for a candidate that is being placed.

        Args:
            claim: What the scheduler would store.
        """
        return claim

    async def admit(
        self,
        session: AsyncSession,
        instances: Mapping[int, ModelInstance],
        workers: Mapping[int, Worker],
    ) -> bool:
        """Confirm the placement in its own transaction.

        The rows are locked by then, first those of the Workers and then those
        of the instances. Returning False abandons the placement; what this writes
        is committed together with it.
        """
        return True


Wake = Callable[[Iterable[int]], Awaitable[None]]


class SchedulingPolicy:
    """Base class of a policy; the defaults change nothing."""

    def attach(self, wake: Wake) -> None:
        """Receive the function that has instances scheduled without delay.

        It takes the ids of waiting instances and may be called at any time
        from the event loop the scheduler runs on.
        """

    async def prioritize(
        self, instances: Sequence[ModelInstance]
    ) -> Dict[int, DispatchPriority]:
        """Rank waiting instances by id. Those left out rank lowest."""
        return {}

    async def hold(
        self,
        session: AsyncSession,
        instances: Sequence[ModelInstance],
        model_instances: Sequence[ModelInstance],
    ) -> ScheduleHolds:
        """What to withhold while ``instances`` are placed.

        Args:
            instances: The instances being placed, all of one deployment.
            model_instances: Every instance, as seen by this pass.
        """
        return ScheduleHolds()


class RankedQueue:
    """Hands out the most important waiting instance first.

    The ranking is read when an instance is taken, so it reflects settings
    changed and time passed since it was put. Meant for a single consumer.
    """

    def __init__(
        self,
        prioritize: Callable[
            [Sequence[ModelInstance]], Awaitable[Dict[int, DispatchPriority]]
        ],
        grace: float = EVALUATION_GRACE_SECONDS,
    ):
        self._prioritize = prioritize
        self._grace = grace
        # Insertion order is arrival order.
        self._waiting: Dict[int, ModelInstance] = {}
        self._evaluating: Dict[int, ModelInstance] = {}
        self._changed = asyncio.Event()
        self._retries: Dict[int, _AdmissionRetry] = {}
        self._current_retry: Optional[Tuple[int, _AdmissionRetry]] = None

    async def put(self, instance: ModelInstance) -> None:
        if instance.id in self._waiting:
            logger.debug("Instance %s is already in the queue.", instance.id)
            return
        self._waiting[instance.id] = instance
        self._changed.set()

    async def retry_admission(self, instance: ModelInstance) -> None:
        """Requeue a stale admission. Repeated refusals give other items a turn."""
        delay = 0.0
        if self._current_retry is not None and self._current_retry[0] == instance.id:
            previous = self._current_retry[1]
            delay = min(
                ADMISSION_RETRY_MAX_SECONDS,
                max(ADMISSION_RETRY_INITIAL_SECONDS, previous.delay * 2),
            )
        self._retries[instance.id] = _AdmissionRetry(
            delay, asyncio.get_running_loop().time() + delay
        )
        await self.put(instance)

    def reset_admission_retry(self, instance_ids: Iterable[int]) -> None:
        """Make retried instances eligible for immediate placement."""
        for instance_id in instance_ids:
            if self._retries.pop(instance_id, None) is not None:
                self._changed.set()
            if self._current_retry and self._current_retry[0] == instance_id:
                self._current_retry = None

    def announce(
        self, instances: Iterable[ModelInstance], *, reset_retry: bool = True
    ) -> List[ModelInstance]:
        """Register instances that are about to be evaluated and may be put.

        Returns:
            Those that were neither announced nor waiting already.
        """
        if reset_retry:
            instances = list(instances)
            self.reset_admission_retry(instance.id for instance in instances)
        new = {
            i.id: i
            for i in instances
            if i.id not in self._evaluating and i.id not in self._waiting
        }
        self._evaluating.update(new)
        if new:
            self._changed.set()
        return list(new.values())

    def evaluated(self, instance_id: int) -> None:
        """End what ``announce`` registered, whether or not it was put."""
        if self._evaluating.pop(instance_id, None) is not None:
            self._changed.set()

    async def get(self) -> ModelInstance:
        loop = asyncio.get_running_loop()
        deadlines: Dict[int, float] = {}
        while True:
            self._changed.clear()
            now = loop.time()
            deferred = {
                id: r.ready_at for id, r in self._retries.items() if r.ready_at > now
            }
            ready = {
                id: instance
                for id, instance in self._waiting.items()
                if id not in deferred
            }
            next_retry = min(deferred.values(), default=None)
            deadline = next_retry
            if ready:
                best, outranked = await self._choose(ready)
                if not outranked:
                    return self._take(best)
                # An evaluation can add a different best waiting instance.
                # Each candidate gets one window within this dequeue.
                now = loop.time()
                grace = deadlines.setdefault(best, now + self._grace)
                if grace <= now:
                    return self._take(best)
                deadline = min(grace, next_retry) if next_retry is not None else grace
            else:
                deadlines.clear()
            timeout = max(0, deadline - loop.time()) if deadline is not None else None
            try:
                await asyncio.wait_for(self._changed.wait(), timeout)
            except asyncio.TimeoutError:
                pass

    def _take(self, identity: int) -> ModelInstance:
        retry = self._retries.pop(identity, None)
        self._current_retry = (identity, retry) if retry is not None else None
        return self._waiting.pop(identity)

    async def _choose(self, waiting: Dict[int, ModelInstance]) -> Tuple[int, bool]:
        """The instance to serve next, and whether a more important one is
        still being evaluated."""
        coming = [i for i in self._evaluating.values() if i.id not in self._waiting]
        try:
            ranks = await wait_for(
                self._prioritize([*waiting.values(), *coming]),
                PRIORITIZE_TIMEOUT_SECONDS,
            )
        except TimeoutError:
            logger.warning("Timed out ranking waiting instances; using arrival order")
            ranks = {}
        except Exception as e:
            logger.error("Cannot rank waiting instances; using arrival order: %s", e)
            ranks = {}
        unranked = DispatchPriority(0, 0, arrival_order=True)
        # ``max`` keeps the first of equals, which is the one that came first.
        best = max(waiting, key=lambda id: ranks.get(id, unranked).score)
        rank = ranks.get(best, unranked)
        if rank.arrival_order:
            best = next(
                id
                for id in waiting
                if ranks.get(id, unranked).arrival_order
                and ranks.get(id, unranked).level == rank.level
            )
        return best, any(ranks.get(i.id, unranked).level > rank.level for i in coming)

    def qsize(self) -> int:
        return len(self._waiting)

    def task_done(self) -> None:
        self._current_retry = None
