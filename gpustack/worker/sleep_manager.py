"""Putting engines to sleep and waking them, one at a time on a GPU.

The part of ``gpustack.worker.serve_manager.ServeManager`` that has replicas take turns
on their GPUs. What is asked of one engine is in ``gpustack.worker.engine_sleep``.

The locks are always taken in this order: the lifecycle lock of the instance, which
``ServeManager`` holds around ``_change_sleep`` and ``_let_requests_in``; the turn on its
GPUs; for a moment, host memory. After each wait the Server is asked again before an
engine is changed or removed.
"""

import contextlib
import logging
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
from typing import Any, Dict, Iterator, List, Optional, Tuple

from gpustack_runtime.deployer import (
    WorkloadStatus,
    WorkloadStatusStateEnum,
    delete_workload,
    get_workload,
)

from gpustack.api.exceptions import NotFoundException
from gpustack.config import registration
from gpustack.schemas.models import (
    GPU_MEMORY_NOT_RELEASED,
    POOL_GPU_IN_USE,
    Model,
    ModelInstance,
    ModelInstanceLifecycleRequest,
    ModelInstanceLifecycleResult,
    ModelInstanceStateEnum,
    SleepPhaseEnum,
)
from gpustack.utils.device_pools import POOL_WAITS, finds_no_device, refuses_own_gpu
from gpustack.utils.engine_sleep import (
    answers_slowly_at_first,
    launched_for_sleep,
    limits_engines_on_gpu,
    reads_weights_twice,
    sleeps_in_pool,
)
from gpustack.utils.model_instance_workers import (
    has_model_instance_stop_barrier,
    residual_claim,
)
from gpustack.worker import eviction, gpu_memory
from gpustack.worker.engine_sleep import (
    DRAIN_LEASE_SECONDS,
    HOLD_TIMEOUT_SECONDS,
    GUARDED_SLEEP_TIMEOUT_SECONDS,
    GUARDED_WAKE_TIMEOUT_SECONDS,
    ChangedAnswersError,
    EngineSilentError,
    EngineSleepControl,
    EngineSleepError,
    UnprovenAdaptersError,
    adapters_answer_like_base,
    gpu_memory_used,
    container_shortage,
    has_host_memory_for,
    residual_vram,
    runs_on_ascend,
    same_answer,
    same_answers,
    shared_residual_vram,
    sleep_control_token,
    weights_size,
)

# It logs under the name of the manager it is part of.
logger = logging.getLogger("gpustack.worker.serve_manager")

# How long one look at a GPU waits for the driver to take memory back.
_GPU_MEMORY_WAIT_SECONDS = 5.0
# The driver of Ascend takes the memory of an engine that fell asleep back bit by bit.
# What the engine keeps is known once the memory in use has stayed the same for a
# while, give or take a little. That is waited for up to the limit.
_NPU_MEMORY_STEADY_SECONDS = 2.0
_NPU_MEMORY_NOISE_BYTES = 16 * 1024**2
_NPU_MEMORY_WAIT_SECONDS = 10.0
# How long an engine that is to sleep waits for host memory that others may take, and
# how often it looks in between. Where a pool waits for its GPU, the Server gives the
# whole sleep 90 seconds.
_HOST_MEMORY_WAIT_SECONDS = 60.0
_GUARDED_HOST_MEMORY_WAIT_SECONDS = 30.0
_HOST_MEMORY_LOOK_SECONDS = 1.0
# How long the Pod of an engine that failed to sleep or wake may take to leave by
# itself, and how long that is waited for.
_FAILED_POD_GRACE_SECONDS = 5
_FAILED_POD_WAIT_SECONDS = 20.0
_FAILED_POD_POLL_SECONDS = 0.5
# How long a Pod that was refused the GPU of its pool stays before the next one is
# made, and how long there may be no sign yet of that next one.
_POOL_RETRY_SECONDS = 5.0
_POOL_LAUNCH_SECONDS = 15.0
# How long the kubelet may take to notice that a GPU is given out in another way. If
# it still has no GPU then, the GPU itself has a problem.
_KUBELET_LAG_SECONDS = 60.0


@dataclass
class _PoolRefusals:
    """What became of the Pods of a replica that waits for the GPU of its pool."""

    noticed: Optional[float] = None
    """When the refusal of the Pod that is there now was seen."""
    launched: Optional[float] = None
    """When the next Pod was asked for, None while a refused one is there."""
    _kubelet: Optional[Tuple[float, float]] = None
    """When the kubelet first and last had no GPU, of the refusals in a row."""

    def is_launching(self, now: float) -> bool:
        return self.launched is not None and now - self.launched < _POOL_LAUNCH_SECONDS

    def last_for(self, now: float, by_kubelet: bool) -> float:
        """Take note of a refusal, and tell how long the kubelet has had no GPU."""
        if not by_kubelet:
            self._kubelet = None
            return 0.0
        first, last = self._kubelet or (now, now)
        if now - last > _KUBELET_LAG_SECONDS:
            first = now
        self._kubelet = (first, now)
        return now - first


def _sleep_level(
    requested: Optional[str],
    only: Optional[int],
    reloads: bool,
    fits: bool,
    name: str,
) -> Optional[int]:
    """Where a sleeping engine keeps its weights.

    Args:
        requested: What the deployment asks for, "L1" or "L2".
        only: The level the engine was started for, None if it can do both.
        reloads: Whether it can be trusted to read its weights from disk again.
        fits: Whether its weights may go to host memory.
        name: Name of the model instance.

    Returns:
        1 for host memory, 2 for nowhere, None when neither will do.
    """
    if only == 2:
        return 2 if reloads else None
    if only is None and requested != "L1" and reloads:
        return 2
    if fits:
        return 1
    if only == 1 or not reloads:
        return None
    logger.info(
        "Too little memory to keep the weights of %s; they will be read from "
        "disk again",
        name,
    )
    return 2


class _CalledOff(Exception):
    """The Server no longer wants the change of an engine that it had asked for."""


def _memory_shortage(size: int, status: Dict[str, Any]) -> Optional[EngineSleepError]:
    """Why an engine cannot keep its weights in host memory, None if it can.

    Args:
        size: What they take.
        status: What the sleep control of the engine says.
    """
    shortage = container_shortage(size, status, in_pod=eviction.applies())
    if (
        shortage is None
        and not status.get("host_copy")
        and not has_host_memory_for(size)
    ):
        shortage = EngineSleepError("not enough host memory")
    return shortage


def _has_left(name: str) -> bool:
    try:
        return get_workload(name) is None
    except Exception as e:
        logger.debug("Cannot tell whether the Pod of %s has left: %s", name, e)
        return False


def _remove_failed_engine(name: str) -> None:
    """Remove the container of an engine that did not sleep or wake as it should.

    A Pod is only asked to leave. One that hangs ignores that and holds its GPU
    until its time is up, so it gets little, and is waited for. It is never
    dropped from the records of its cluster while it may still run: whoever has to
    know that it is gone looks for itself.
    """
    if not eviction.applies():
        delete_workload(name)
        return
    delete_workload(name, grace_period_seconds=_FAILED_POD_GRACE_SECONDS)
    until = time.monotonic() + _FAILED_POD_WAIT_SECONDS
    while not _has_left(name):
        if time.monotonic() >= until:
            logger.warning("The Pod of %s has not left yet", name)
            return
        time.sleep(_FAILED_POD_POLL_SECONDS)


class SleepManager:
    """Has the engines of a Worker sleep, wake and take turns on its GPUs.

    ``ServeManager`` builds on it, and brings the instances, their locks and the
    connection to the Server.
    """

    def __init__(self):
        # Host memory that engines on their way to sleep are about to take, by
        # instance, see `_turn_to_sleep`. Notified when one of them is there.
        self._host_memory_promised: Dict[int, int] = {}
        self._host_memory_changed = threading.Condition()
        # By UUID, or by index outside of pools, see `_gpu_turn`.
        self._gpu_locks: Dict[str, threading.Lock] = {}
        # Engines that may refuse requests because their replicas are withdrawn, and
        # until when at the latest, on the monotonic clock.
        self._held_to_drain: Dict[int, float] = {}
        # The launch of each replica that is the first of its image with the
        # options for sleep, until it serves.
        self._first_with_sleep: Dict[int, int] = {}
        # Replicas whose Pods were refused the GPU of their pool.
        self._refused_by_pool: Dict[int, _PoolRefusals] = {}

    def _change_sleep(
        self, mi: ModelInstance, request: ModelInstanceLifecycleRequest
    ) -> Optional[ModelInstanceLifecycleResult]:
        """See `change_sleep`, which holds the lifecycle lock of the instance."""
        if request.action == "HOLD":
            return self._hold_to_drain(mi, request)
        self._held_to_drain.pop(mi.id, None)
        current = self._clientset.model_instances.get(id=mi.id, use_cache=False)
        if not self._asks_for(current, request):
            return None
        try:
            control = self._sleep_control(current, request.guarded)
            workload = get_workload(current.name)
            if workload is None or workload.state != WorkloadStatusStateEnum.RUNNING:
                raise EngineSleepError("the container is not running")
            model = self._refresh_model(current)
            if request.action == "SLEEP":
                fall_asleep = (
                    self._let_go_of_gpu if request.guarded else self._fall_asleep
                )
                return fall_asleep(current, model, control, request)
            if not request.guarded:
                return self._wake_up(current, model, control)
            with self._gpu_turn(current):
                self._check_still_asked(current, request)
                return self._take_gpu_back(current, model, control, request)
        except _CalledOff:
            return self._leave_as_it_is(current, request)
        except EngineSleepError as e:
            if not self._still_asks_for(current, request):
                logger.info(
                    "Leaving model instance %s, which is not to %s any more: %s",
                    current.name,
                    request.action.lower(),
                    e,
                )
                return self._leave_as_it_is(current, request)
            logger.warning(
                "Cannot %s model instance %s, removing its container: %s",
                request.action.lower(),
                current.name,
                e,
            )
            self._stop_container_log_persistence(current.id)
            _remove_failed_engine(current.name)
            return ModelInstanceLifecycleResult(
                outcome="failed", detail=str(e), code=e.code
            )

    def _asks_for(
        self, current: ModelInstance, request: ModelInstanceLifecycleRequest
    ) -> bool:
        """Whether a row of the Server still says what a request asks for."""
        wanted = (
            SleepPhaseEnum.FALLING_ASLEEP
            if request.action == "SLEEP"
            else SleepPhaseEnum.WAKING
        )
        return (
            current.worker_id == self._worker_id
            and current.state == ModelInstanceStateEnum.SLEEPING
            and current.draining_since is None
            and not has_model_instance_stop_barrier(current)
            and (current.restart_count or 0) == request.restart_count
            and current.sleep_status is not None
            and current.sleep_status.phase == wanted
        )

    def _still_asks_for(
        self, mi: ModelInstance, request: ModelInstanceLifecycleRequest
    ) -> bool:
        """The same after a wait, in which the replica may have been stopped."""
        try:
            current = self._clientset.model_instances.get(id=mi.id, use_cache=False)
        except NotFoundException:
            return False
        return self._asks_for(current, request)

    def _check_still_asked(
        self, mi: ModelInstance, request: ModelInstanceLifecycleRequest
    ) -> None:
        """To be called after every wait, before anything that can go wrong.

        An engine that is not to change any more must not be removed because the
        change would not have worked.

        Raises:
            _CalledOff: The Server wants something else by now.
        """
        if not self._still_asks_for(mi, request):
            raise _CalledOff()

    def _leave_as_it_is(
        self, mi: ModelInstance, request: ModelInstanceLifecycleRequest
    ) -> None:
        """Give an engine back whose change was called off."""
        if request.guarded:
            # It may have been closed to requests before its sleep.
            self._return_to_service(mi)

    def _hold_to_drain(
        self, mi: ModelInstance, request: ModelInstanceLifecycleRequest
    ) -> Optional[ModelInstanceLifecycleResult]:
        """Have a withdrawn engine refuse new requests; tell if it has any left.

        Whatever goes wrong, the engine is left to itself: it is still in order,
        and the Server can wait for it to become idle without this.
        """
        # Before the row is read: if the replica is wanted back right after that,
        # the news of it has to find the engine here.
        before = self._held_to_drain.get(mi.id)
        self._note_hold(mi.id, HOLD_TIMEOUT_SECONDS + DRAIN_LEASE_SECONDS)
        current = self._clientset.model_instances.get(id=mi.id, use_cache=False)
        if (
            current.worker_id != self._worker_id
            or current.state != ModelInstanceStateEnum.RUNNING
            or current.draining_since is None
            or has_model_instance_stop_barrier(current)
            or (current.restart_count or 0) != request.restart_count
        ):
            self._restore_hold(mi.id, before)
            return None
        try:
            try:
                control = self._sleep_control(current)
                control.hold(lease=DRAIN_LEASE_SECONDS)
            except EngineSilentError:
                # The engine may have closed all the same.
                self._note_hold(mi.id, DRAIN_LEASE_SECONDS)
                raise
            except EngineSleepError:
                self._restore_hold(mi.id, before)
                raise
            self._note_hold(mi.id, DRAIN_LEASE_SECONDS)
            quiet = control.is_quiet()
            if quiet is None:
                raise EngineSleepError("it does not tell whether it has requests")
        except EngineSleepError as e:
            logger.warning(
                "Cannot tell from its engine whether model instance %s is idle: %s",
                current.name,
                e,
            )
            return ModelInstanceLifecycleResult(outcome="refused", detail=str(e))
        return ModelInstanceLifecycleResult(outcome="quiet" if quiet else "busy")

    def _note_hold(self, instance_id: int, seconds: float) -> None:
        self._held_to_drain[instance_id] = time.monotonic() + seconds

    def _restore_hold(self, instance_id: int, until: Optional[float]) -> None:
        """Go back to what was known before a hold that did not come about."""
        if until is None:
            self._held_to_drain.pop(instance_id, None)
        else:
            self._held_to_drain[instance_id] = until

    def _may_be_held(self, instance_id: int) -> bool:
        """Whether an engine that was withdrawn may still refuse all requests."""
        until = self._held_to_drain.get(instance_id)
        return until is not None and time.monotonic() < until

    def _let_requests_in(self, mi: ModelInstance) -> None:
        """See `_return_to_service`, which holds the lifecycle lock of the instance."""
        try:
            current = self._clientset.model_instances.get(id=mi.id, use_cache=False)
            if (
                current.state != ModelInstanceStateEnum.RUNNING
                or current.draining_since is not None
            ):
                return
            self._sleep_control(current).release()
            self._held_to_drain.pop(mi.id, None)
        except Exception as e:
            # The hold ends by itself.
            logger.warning(
                "Cannot return model instance %s to service at once: %s",
                mi.name,
                type(e).__name__,
            )

    def _sleep_control(
        self, mi: ModelInstance, guarded: bool = True
    ) -> EngineSleepControl:
        token = sleep_control_token(
            registration.read_worker_token(self._config.data_dir),
            mi.id,
            mi.restart_count,
        )
        if token is None:
            raise EngineSleepError("the Worker has no token")
        return EngineSleepControl(mi, token, guarded=guarded)

    @contextlib.contextmanager
    def _gpu_turn(self, mi: ModelInstance, by_index: bool = False) -> Iterator[None]:
        """Let one replica at a time free or take the GPUs of a resource pool.

        Several GPUs are always taken in the same order, so that no two replicas
        wait for each other.

        Args:
            by_index: Outside a pool, where a replica is not bound to the UUIDs of
                its GPUs, go by their indexes. Without it there is no turn there.
        """
        claim = mi.computed_resource_claim
        gpus = set(((claim and claim.gpu_uuids) or {}).values())
        if not gpus and by_index:
            gpus = {f"index {index}" for index in mi.gpu_indexes or []}
        with self._model_instance_start_lock:
            locks = [
                self._gpu_locks.setdefault(gpu, threading.Lock())
                for gpu in sorted(gpus)
            ]
        with contextlib.ExitStack() as held:
            for lock in locks:
                held.enter_context(lock)
            yield

    @contextlib.contextmanager
    def _promise_host_memory(self, mi: ModelInstance, size: int) -> Iterator[None]:
        """Have no other engine count on host memory that this one may be taking."""
        with self._host_memory_changed:
            self._host_memory_promised[mi.id] = size
        try:
            yield
        finally:
            self._end_promise(mi)

    def _end_promise(self, mi: ModelInstance) -> None:
        with self._host_memory_changed:
            self._host_memory_promised.pop(mi.id, None)
            self._host_memory_changed.notify_all()

    @contextlib.contextmanager
    def _turn_to_sleep(
        self,
        mi: ModelInstance,
        request: ModelInstanceLifecycleRequest,
        size: int,
        control: EngineSleepControl,
        by_index: bool = False,
    ) -> Iterator[Optional[EngineSleepError]]:
        """Take the turn on the GPUs of an engine, with host memory for its weights.

        What is free is measured, and an engine takes its part only bit by bit. So
        two of them must not count on the same memory. Where it is not enough for
        this one and those that are falling asleep already, it waits for them: they
        may turn out to need less. They may be on other GPUs and take long, so
        meanwhile its own GPUs are left to whoever needs them.

        Args:
            size: What the weights take, 0 if the engine is not to keep them.
            control: Tells what its container uses. That grows with its first answer
                and while it waits, so it is asked on each look.
            by_index: See `_gpu_turn`.

        Yields:
            Why the weights do not fit, None if they do. The memory stays set aside
            until the turn ends, or until `_end_promise`.

        Raises:
            _CalledOff: The Server wants something else by now.
            EngineSleepError: The engine does not tell how it is.
        """
        limit = (
            _GUARDED_HOST_MEMORY_WAIT_SECONDS
            if request.guarded
            else _HOST_MEMORY_WAIT_SECONDS
        )
        since = None
        while True:
            with self._gpu_turn(mi, by_index):
                status = control.status()
                self._check_still_asked(mi, request)
                # Time spent on the turn before the first look does not count.
                since = time.monotonic() if since is None else since
                may_wait = time.monotonic() - since < limit
                is_settled, shortage = self._set_host_memory_aside(
                    mi, size, status, may_wait
                )
                if is_settled:
                    try:
                        yield shortage
                    finally:
                        self._end_promise(mi)
                    return
            with self._host_memory_changed:
                self._host_memory_changed.wait(_HOST_MEMORY_LOOK_SECONDS)

    def _set_host_memory_aside(
        self, mi: ModelInstance, size: int, status: Dict[str, Any], may_wait: bool
    ) -> Tuple[bool, Optional[EngineSleepError]]:
        """Set host memory aside for an engine, unless it should wait for others.

        Returns:
            Whether that is settled, and why the weights do not fit, None if they do.
        """
        needed = 0 if status.get("host_copy") else size
        with self._host_memory_changed:
            shortage = _memory_shortage(size, status)
            promised = sum(self._host_memory_promised.values())
            if (
                shortage is None
                and needed
                and promised
                and not has_host_memory_for(needed + promised)
            ):
                if may_wait:
                    return False, None
                shortage = EngineSleepError("not enough host memory")
            self._host_memory_promised[mi.id] = 0 if shortage else needed
        return True, shortage

    def _let_go_of_gpu(
        self,
        mi: ModelInstance,
        model: Model,
        control: EngineSleepControl,
        request: ModelInstanceLifecycleRequest,
    ) -> ModelInstanceLifecycleResult:
        """Put an engine to sleep whose GPU another deployment is to get.

        Raises:
            _CalledOff: The Server wants something else by now.
            EngineSleepError: Any step did not go as it should. The engine is not
                to be used again then.
        """
        size = weights_size(mi)
        before = answer = None
        # A sleep that an earlier Worker asked for may still be under way.
        with self._promise_host_memory(mi, size):
            status = control.status()
        if status["level"] is None:
            # Its answer may take minutes, and is in nobody's way.
            answer = self._answer_before_sleep(mi, model, control)
        # One that sleeps already takes no more host memory.
        needed = 0 if answer is None else size
        with self._turn_to_sleep(mi, request, needed, control) as shortage:
            if answer is not None:
                if shortage is not None:
                    raise shortage
                before = gpu_memory_used(mi.gpu_indexes)
                control.sleep(1, answer, timeout=GUARDED_SLEEP_TIMEOUT_SECONDS)
                self._end_promise(mi)
            return ModelInstanceLifecycleResult(
                outcome="asleep",
                sleep_level="L1",
                residual_vram_bytes=self._residual_once_released(mi, before),
                locked_ram_bytes=size,
            )

    def _answer_before_sleep(
        self, mi: ModelInstance, model: Model, control: EngineSleepControl
    ) -> Dict[str, List[Any]]:
        """Close an engine to requests, and have it answer what it is asked again
        after its sleep.

        Raises:
            EngineSleepError: It does not finish, or its answers prove nothing.
        """
        control.hold()
        control.wait_until_quiet()
        slow = answers_slowly_at_first(mi.gpu_type)
        answer = control.probe_guarded(model, slow and not control.has_answered())
        if answer is None:
            raise EngineSleepError("its answers cannot be compared")
        if unproven := adapters_answer_like_base(answer):
            raise UnprovenAdaptersError(
                "adapters answer like the model without them: " + ", ".join(unproven)
            )
        return answer

    def _residual_once_released(self, mi: ModelInstance, before: Optional[int]) -> int:
        """GPU memory a sleeping engine keeps, once it has let go of the rest.

        Args:
            before: Bytes in use on its GPU while it was awake, None if unknown.

        Raises:
            EngineSleepError: It does not let go of it, or that is not known.
        """
        claimed = sum((mi.computed_resource_claim.vram or {}).values())
        others = self._others_on_gpu(mi)
        steady, limit = 0.0, _GPU_MEMORY_WAIT_SECONDS
        if runs_on_ascend(mi):
            steady, limit = _NPU_MEMORY_STEADY_SECONDS, _NPU_MEMORY_WAIT_SECONDS
        until = time.monotonic() + limit
        seen, since = None, until
        while True:
            after, now = gpu_memory_used(mi.gpu_indexes), time.monotonic()
            if None in (after, seen) or abs(after - seen) > _NPU_MEMORY_NOISE_BYTES:
                seen, since = after, now
            residual = shared_residual_vram(mi, before, after, others)
            has_let_go = residual is not None and residual <= claimed / 2
            if has_let_go and (now - since >= steady or now >= until):
                break
            if now >= until:
                raise EngineSleepError(
                    "the GPU memory in use is not known"
                    if residual is None
                    else f"it still holds {residual} bytes of GPU memory"
                )
            time.sleep(0.2)
        return residual

    def _others_on_gpu(self, mi: ModelInstance) -> List[ModelInstance]:
        """The other replicas on the GPUs of one, as the Server has them now."""
        gpus = set(mi.gpu_indexes or [])
        with self._model_instance_start_lock:
            known = list(self._model_instance_by_instance_id.values())
        others = []
        for other in known:
            if (
                other.id == mi.id
                or other.worker_id != self._worker_id
                or not gpus.intersection(other.gpu_indexes or [])
            ):
                continue
            try:
                others.append(
                    self._clientset.model_instances.get(id=other.id, use_cache=False)
                )
            except NotFoundException:
                continue
        return others

    def _take_gpu_back(
        self,
        mi: ModelInstance,
        model: Model,
        control: EngineSleepControl,
        request: ModelInstanceLifecycleRequest,
    ) -> ModelInstanceLifecycleResult:
        """Wake an engine on the GPU that others used, and see that it is intact.

        Without room for it, it goes on sleeping, and may be asked again.

        It refuses requests until it has answered like before its sleep. That it
        calls itself healthy proves nothing.

        Raises:
            _CalledOff: The Server wants something else by now.
            EngineSleepError: It is not to be used again; a new replica takes its
                place.
        """
        status = control.status()
        is_awake = status["level"] is None
        if not is_awake:
            claim, residual = mi.computed_resource_claim, None
            if mi.sleep_status is not None:
                residual = mi.sleep_status.residual_vram_bytes
            missing = claim.model_copy(
                update={
                    "vram": {
                        index: max(0, vram - (residual or 0))
                        for index, vram in (claim.vram or {}).items()
                    }
                }
            )
            obstacle = gpu_memory.wait_until_clear(
                gpu_memory.loading_obstacle, missing, _GPU_MEMORY_WAIT_SECONDS
            )
            self._check_still_asked(mi, request)
            if obstacle:
                if obstacle.startswith(GPU_MEMORY_NOT_RELEASED):
                    return ModelInstanceLifecycleResult(
                        outcome="no_room", detail=obstacle
                    )
                raise EngineSleepError(obstacle)
            status = control.wake(timeout=GUARDED_WAKE_TIMEOUT_SECONDS)
        else:
            control.hold()
        family = self._get_engine_family(mi, model)
        if not self._engine_is_ready(mi, model, family):
            raise EngineSleepError("not healthy after waking")
        before, after = status["note"], control.probe_guarded(model)
        if before is None and is_awake:
            # Its sleep was called off in time, so there is nothing it could have lost.
            before = after
        if not same_answers(before, after):
            if not isinstance(before, dict) or not after:
                raise EngineSleepError("its answers cannot be compared")
            raise ChangedAnswersError("answers differently after waking")
        control.release()
        self._last_health_check_time.pop(mi.id, None)
        self._inference_health_check_failures.pop(mi.id, None)
        return ModelInstanceLifecycleResult(outcome="awake")

    def _fall_asleep(
        self,
        mi: ModelInstance,
        model: Model,
        control: EngineSleepControl,
        request: ModelInstanceLifecycleRequest,
    ) -> ModelInstanceLifecycleResult:
        """Put an engine to sleep that its deployment does not need.

        Raises:
            _CalledOff: The Server wants something else by now.
            EngineSleepError: The engine is not to be used again.
        """
        size = weights_size(mi)
        before = answer = None
        # A sleep that an earlier Worker asked for may still be under way.
        with self._promise_host_memory(mi, size):
            status = control.status()
        level = status["level"]
        is_awake = level is None
        if is_awake:
            answer = control.probe(model)
        # The weights come back from disk only where a wrong result shows.
        reloads = is_awake and reads_weights_twice(model, mi) and answer is not None
        level_if = partial(
            _sleep_level,
            request.sleep_level,
            status.get("only_level"),
            reloads,
            name=mi.name,
        )
        kept = size if is_awake and level_if(fits=True) == 1 else 0
        # One at a time on a GPU: what each gives back is measured there.
        with self._turn_to_sleep(mi, request, kept, control, by_index=True) as shortage:
            if is_awake:
                level = level_if(fits=shortage is None)
                if level is None:
                    return ModelInstanceLifecycleResult(
                        outcome="refused",
                        detail=(
                            str(shortage)
                            if status.get("only_level") != 2
                            else "the engine does not keep its weights"
                        ),
                    )
                before = gpu_memory_used(mi.gpu_indexes)
                control.sleep(level, answer)
                self._end_promise(mi)
            residual = residual_vram(
                mi, before, gpu_memory_used(mi.gpu_indexes), self._is_alone_on_gpu(mi)
            )
        return ModelInstanceLifecycleResult(
            outcome="asleep",
            sleep_level=f"L{level}",
            residual_vram_bytes=residual,
            locked_ram_bytes=size if level == 1 else 0,
        )

    def _is_alone_on_gpu(self, mi: ModelInstance) -> bool:
        gpus = set(mi.gpu_indexes or [])
        with self._model_instance_start_lock:
            others = list(self._model_instance_by_instance_id.values())
        return not any(
            gpus.intersection(other.gpu_indexes or [])
            for other in others
            if other.id != mi.id and other.worker_id == self._worker_id
        )

    def _wake_up(
        self, mi: ModelInstance, model: Model, control: EngineSleepControl
    ) -> ModelInstanceLifecycleResult:
        status = control.status()
        if status["level"] is not None:
            status = control.wake()
        family = self._get_engine_family(mi, model)
        if not self._engine_is_ready(mi, model, family):
            raise EngineSleepError("not healthy after waking")
        if status["note"] is not None:
            if not same_answer(status["note"], control.probe(model)):
                raise EngineSleepError("answers differently after waking")
        elif not self._engine_infers(mi, model, family):
            raise EngineSleepError("no inference after waking")
        # What it did before its sleep says nothing about its health now.
        self._last_health_check_time.pop(mi.id, None)
        self._inference_health_check_failures.pop(mi.id, None)
        return ModelInstanceLifecycleResult(outcome="awake")

    def _waits_for_pool_gpu(
        self, mi: ModelInstance, workload: Optional[WorkloadStatus]
    ) -> bool:
        """Have the next Pod made for a replica that was refused the GPU of its pool.

        Others still use the GPU, so the engine never ran. That is neither an error
        nor a restart, and it is tried again at a steady pace until there is room.

        Returns:
            Whether the replica waits. Otherwise its workload failed.
        """
        claim = mi.computed_resource_claim
        if (
            claim is None
            or claim.device_pool is None
            or mi.state
            not in (
                ModelInstanceStateEnum.INITIALIZING,
                ModelInstanceStateEnum.STARTING,
            )
        ):
            return False
        now = time.monotonic()
        known = self._refused_by_pool.get(mi.id)
        if workload is None:
            # The refused Pod is gone, and the next one is on its way.
            return known is not None and known.is_launching(now)
        message = getattr(workload, "state_message", "") or ""
        by_kubelet = finds_no_device(message)
        if workload.state != WorkloadStatusStateEnum.FAILED or not (
            by_kubelet or refuses_own_gpu(message)
        ):
            return False
        known = self._refused_by_pool.setdefault(mi.id, _PoolRefusals())
        if known.last_for(now, by_kubelet) > _KUBELET_LAG_SECONDS:
            # Its engine never ran, so the options for sleep are not at fault.
            self._first_with_sleep.pop(mi.id, None)
            return False
        if mi.draining_since is not None:
            return True
        told = mi.state_message in POOL_WAITS
        fields = {} if told else {"state_message": POOL_GPU_IN_USE}
        if known.noticed is None:
            known.noticed, known.launched = now, None
            logger.info("Model instance %s waits for its GPU: %s", mi.name, message)
        elif now - known.noticed >= _POOL_RETRY_SECONDS:
            known.noticed, known.launched = None, now
            fields["state"] = ModelInstanceStateEnum.SCHEDULED
        if fields:
            with contextlib.suppress(NotFoundException):
                self._report_model_instance(mi, **fields)
        return True

    def _start_without_sleep(self, mi: ModelInstance) -> bool:
        """Start a replica again as if its pool let nothing sleep.

        For one whose image may not know the options for that, and which failed
        before it ever served. If it serves now, the Server remembers it for the
        deployment. Any other failure shows on this second start.

        Returns:
            Whether it is started again.
        """
        generation = self._first_with_sleep.pop(mi.id, None)
        if (
            generation is None
            or generation != (mi.restart_count or 0)
            or mi.state == ModelInstanceStateEnum.RUNNING
            or mi.worker_id != self._worker_id
            or not sleeps_in_pool(mi)
            # Nothing would change for an engine that was started without them.
            or not launched_for_sleep(mi)
            or self._may_lack_streams(mi)
        ):
            return False
        logger.warning(
            "Model instance %s did not start with the options for sleep, "
            "starting it without them",
            mi.name,
        )
        claim = mi.computed_resource_claim.model_copy(update={"pool_sleep": False})
        with contextlib.suppress(NotFoundException):
            self._report_model_instance(
                mi,
                computed_resource_claim=claim,
                restart_count=generation + 1,
                last_restart_time=datetime.now(timezone.utc),
                state=ModelInstanceStateEnum.SCHEDULED,
                state_message="",
            )
        return True

    def _may_lack_streams(self, mi: ModelInstance) -> bool:
        """Whether an engine may have failed because of others that sleep on its GPU.

        One asleep leaves enough for another. The pool removes the oldest of several
        before the next try, so its options for sleep are not to blame until then.
        """
        if not limits_engines_on_gpu(mi.gpu_type):
            return False
        asleep = [o for o in self._others_on_gpu(mi) if residual_claim(o) is not None]
        return len(asleep) > 1
