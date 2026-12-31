"""Putting engines to sleep and waking them, one at a time on a GPU.

The part of ``gpustack.worker.serve_manager.ServeManager`` that has replicas take turns
on their GPUs. What is asked of one engine is in ``gpustack.worker.engine_sleep``.

The locks are always taken in this order: the lifecycle lock of the instance, which
``ServeManager`` holds around ``_change_sleep``; the turn on its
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
    POOL_OBSTACLE_POD_MEMORY,
    POOL_OBSTACLE_POD_MEMORY_UNKNOWN,
    reads_weights_twice,
    sleeps_in_pool,
)
from gpustack.utils.model_instance_workers import (
    has_model_instance_stop_barrier,
    residual_claim,
)
from gpustack.worker import eviction, gpu_memory, pod_memory
from gpustack.worker.engine_sleep import (
    GUARDED_SLEEP_TIMEOUT_SECONDS,
    GUARDED_WAKE_TIMEOUT_SECONDS,
    ChangedAnswersError,
    EngineSleepControl,
    EngineSleepError,
    UnprovenAdaptersError,
    adapters_answer_like_base,
    gpu_memory_used,
    has_host_memory_for,
    residual_vram,
    runs_on_ascend,
    same_answer,
    same_answers,
    shared_residual_vram,
    sleep_record_path,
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


class _PodMemoryUnknown(EngineSleepError):
    code = POOL_OBSTACLE_POD_MEMORY_UNKNOWN


class _PodMemoryShortage(EngineSleepError):
    code = POOL_OBSTACLE_POD_MEMORY


def _check_pod_memory(workload: WorkloadStatus, size: int) -> None:
    if not eviction.applies():
        return
    try:
        available = pod_memory.available_pod_memory(workload)
    except (OSError, ValueError) as e:
        raise _PodMemoryUnknown(f"cannot check the engine Pod's memory: {e}") from e
    if available < size:
        raise _PodMemoryShortage(
            f"the engine Pod has {available} bytes of memory available "
            f"but needs {size} bytes for the weights"
        )


class _CalledOff(Exception):
    """The Server no longer wants the change of an engine that it had asked for."""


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
        # The launch of each replica that is the first of its image with the
        # options for sleep, until it serves.
        self._first_with_sleep: Dict[int, int] = {}
        # Replicas whose Pods were refused the GPU of their pool.
        self._refused_by_pool: Dict[int, _PoolRefusals] = {}

    def _change_sleep(
        self, mi: ModelInstance, request: ModelInstanceLifecycleRequest
    ) -> Optional[ModelInstanceLifecycleResult]:
        """See `change_sleep`, which holds the lifecycle lock of the instance."""
        try:
            current = self._clientset.model_instances.get(id=mi.id, use_cache=False)
        except NotFoundException:
            return None
        except Exception:
            # Without an authoritative row, the Worker cannot remove an engine.
            logger.exception("Cannot read lifecycle intent for %s", mi.name)
            return ModelInstanceLifecycleResult(
                outcome="failed", detail="Cannot confirm the engine lifecycle request"
            )
        if not self._asks_for(current, request):
            return None
        try:
            if request.guarded and current.computed_resource_claim is None:
                # Without it nobody can tell what the engine has to give back.
                raise EngineSleepError("its GPU memory is not on record")
            workload = get_workload(current.name)
            if workload is None or workload.state != WorkloadStatusStateEnum.RUNNING:
                raise EngineSleepError("the container is not running")
            model = self._refresh_model(current)
            control = EngineSleepControl(
                current,
                model,
                sleep_record_path(self._config.data_dir, current.id),
                workload=workload,
            )
            if request.action == "SLEEP":
                if request.guarded:
                    return self._let_go_of_gpu(
                        current, model, control, request, workload
                    )
                return self._fall_asleep(current, model, control, request, workload)
            if not request.guarded:
                return self._wake_up(current, model, control)
            with self._gpu_turn(current):
                self._check_still_asked(current, request)
                return self._take_gpu_back(current, model, control, request)
        except _CalledOff:
            return None
        except Exception as error:
            return self._failed_sleep(current, request, error)

    def _failed_sleep(
        self,
        instance: ModelInstance,
        request: ModelInstanceLifecycleRequest,
        error: Exception,
    ) -> Optional[ModelInstanceLifecycleResult]:
        detail, code = (
            (str(error), error.code)
            if isinstance(error, EngineSleepError)
            else (f"Engine lifecycle operation failed ({type(error).__name__})", None)
        )
        result = ModelInstanceLifecycleResult(
            outcome="failed", detail=detail, code=code
        )
        try:
            if not self._still_asks_for(instance, request):
                return None
        except Exception:
            # We cannot prove that this Worker still owns this generation.
            logger.exception("Cannot confirm lifecycle intent for %s", instance.name)
            return result
        logger.warning(
            "Cannot %s model instance %s, removing its container: %s",
            request.action.lower(),
            instance.name,
            detail,
            exc_info=not isinstance(error, EngineSleepError),
        )
        try:
            self._stop_container_log_persistence(instance.id)
        except Exception:
            logger.exception("Cannot stop log persistence for %s", instance.name)
        try:
            _remove_failed_engine(instance.name)
        except Exception:
            logger.exception("Cannot remove failed engine %s", instance.name)
        return result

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

    def _discard_sleep_record(self, instance_id: int) -> None:
        try:
            sleep_record_path(self._config.data_dir, instance_id).unlink(
                missing_ok=True
            )
        except OSError:
            logger.warning(
                "Cannot remove the Sleep checkpoint of instance %s", instance_id
            )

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
                self._check_still_asked(mi, request)
                # Time spent on the turn before the first look does not count.
                since = time.monotonic() if since is None else since
                may_wait = time.monotonic() - since < limit
                is_settled, shortage = self._set_host_memory_aside(mi, size, may_wait)
                if is_settled:
                    try:
                        yield shortage
                    finally:
                        self._end_promise(mi)
                    return
            with self._host_memory_changed:
                self._host_memory_changed.wait(_HOST_MEMORY_LOOK_SECONDS)

    def _set_host_memory_aside(
        self, mi: ModelInstance, size: int, may_wait: bool
    ) -> Tuple[bool, Optional[EngineSleepError]]:
        """Set host memory aside for an engine, unless it should wait for others.

        Returns:
            Whether that is settled, and why the weights do not fit, None if they do.
        """
        with self._host_memory_changed:
            shortage = None
            promised = sum(self._host_memory_promised.values())
            if size and not has_host_memory_for(size):
                shortage = EngineSleepError("not enough host memory")
            elif size and promised and not has_host_memory_for(size + promised):
                if may_wait:
                    return False, None
                shortage = EngineSleepError("not enough host memory")
            self._host_memory_promised[mi.id] = 0 if shortage else size
        return True, shortage

    def _let_go_of_gpu(
        self,
        mi: ModelInstance,
        model: Model,
        control: EngineSleepControl,
        request: ModelInstanceLifecycleRequest,
        workload: WorkloadStatus,
    ) -> ModelInstanceLifecycleResult:
        """Put an engine to sleep whose GPU another deployment is to get.

        Raises:
            _CalledOff: The Server wants something else by now.
            EngineSleepError: Any step did not go as it should. The engine is not
                to be used again then.
        """
        size = weights_size(mi)
        if size <= 0:
            raise EngineSleepError('cannot estimate host memory for the weights')
        before = answer = None
        # A sleep that an earlier Worker asked for may still be under way.
        with self._promise_host_memory(mi, size):
            status = control.status()
        already_asleep = status["level"] is not None
        if not already_asleep:
            # Its answer may take minutes, and is in nobody's way.
            answer = self._answer_before_sleep(mi, model, control)
        # One that sleeps already takes no more host memory.
        needed = 0 if answer is None else max(0, size - status.get("backup_bytes", 0))
        with self._turn_to_sleep(mi, request, needed) as shortage:
            if answer is not None:
                if shortage is not None:
                    raise shortage
                _check_pod_memory(workload, needed)
                before = gpu_memory_used(mi.gpu_indexes)
                control.sleep(
                    1, answer, timeout=GUARDED_SLEEP_TIMEOUT_SECONDS, weight_bytes=size
                )
                self._end_promise(mi)
            residual = (
                mi.sleep_status.residual_vram_bytes
                if already_asleep and mi.sleep_status is not None
                else None
            )
            if residual is None:
                residual = self._residual_once_released(
                    mi, before, already_asleep=already_asleep
                )
            return ModelInstanceLifecycleResult(
                outcome="asleep",
                sleep_level="L1",
                residual_vram_bytes=residual,
                locked_ram_bytes=size,
            )

    def _answer_before_sleep(
        self, mi: ModelInstance, model: Model, control: EngineSleepControl
    ) -> Dict[str, List[Any]]:
        """Check withdrawn engine metrics and capture an answer for wake verification.

        Raises:
            EngineSleepError: It does not finish, or its answers prove nothing.
        """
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

    def _residual_once_released(
        self,
        mi: ModelInstance,
        before: Optional[int],
        *,
        guarded: bool = True,
        already_asleep: bool = False,
    ) -> Optional[int]:
        """GPU memory a sleeping engine keeps, once it has let go of the rest.

        Args:
            before: Bytes in use on its GPU while it was awake, None if unknown.
            guarded: Require evidence of release when another deployment needs the GPU.
            already_asleep: The engine confirmed an earlier sleep. An unknown
                residual keeps the full GPU claim reserved.

        Raises:
            EngineSleepError: A new guarded sleep did not show memory release.
        """
        claimed = (
            sum((mi.computed_resource_claim.vram or {}).values()) if guarded else 0
        )
        others = self._others_on_gpu(mi) if guarded else []
        alone = not guarded and self._is_alone_on_gpu(mi)
        steady, limit = 0.0, _GPU_MEMORY_WAIT_SECONDS
        if runs_on_ascend(mi):
            steady, limit = _NPU_MEMORY_STEADY_SECONDS, _NPU_MEMORY_WAIT_SECONDS
        until = time.monotonic() + limit
        seen, since = None, until
        while True:
            after, now = gpu_memory_used(mi.gpu_indexes), time.monotonic()
            if None in (after, seen) or abs(after - seen) > _NPU_MEMORY_NOISE_BYTES:
                seen, since = after, now
            if guarded:
                residual = shared_residual_vram(mi, before, after, others)
                has_let_go = residual is not None and residual <= claimed / 2
            else:
                has_let_go = after is not None and (
                    before is None or before - after > _NPU_MEMORY_NOISE_BYTES
                )
                if now >= until or (has_let_go and now - since >= steady):
                    return residual_vram(mi, before, after, alone)
                time.sleep(0.2)
                continue
            if has_let_go and (now - since >= steady or now >= until):
                break
            if now >= until:
                if already_asleep:
                    return None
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

        Its route stays withdrawn until a probe confirms the same answers.

        Raises:
            _CalledOff: The Server wants something else by now.
            EngineSleepError: It is not to be used again; a new replica takes its
                place.
        """
        status = control.status()
        is_awake = status["level"] is None
        if not is_awake:
            claim = mi.computed_resource_claim
            missing = claim
            # A total is safe to credit only when all of it belongs to one GPU.
            if len(mi.gpu_indexes or ()) == 1 and len(claim.vram or {}) == 1:
                residual = mi.sleep_status.residual_vram_bytes if mi.sleep_status else 0
                missing = claim.model_copy(
                    update={
                        "vram": {
                            index: max(0, vram - (residual or 0))
                            for index, vram in claim.vram.items()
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
            control.wake(
                status["level"], status["note"], timeout=GUARDED_WAKE_TIMEOUT_SECONDS
            )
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
        self._last_health_check_time.pop(mi.id, None)
        self._inference_health_check_failures.pop(mi.id, None)
        return ModelInstanceLifecycleResult(outcome="awake")

    def _fall_asleep(
        self,
        mi: ModelInstance,
        model: Model,
        control: EngineSleepControl,
        request: ModelInstanceLifecycleRequest,
        workload: WorkloadStatus,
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
        # Only drop weights when both the engine and the verification probe
        # can support restoring them.
        reloads = (
            is_awake
            and status.get("only_level") != 1
            and reads_weights_twice(model, mi)
            and answer is not None
        )
        l2_problem = control.l2_obstacle() if reloads else None
        level_if = partial(
            _sleep_level,
            request.sleep_level,
            status.get("only_level"),
            reloads and l2_problem is None,
            name=mi.name,
        )
        kept = (
            max(0, size - status.get("backup_bytes", 0))
            if is_awake and level_if(fits=True) == 1
            else 0
        )
        # One at a time on a GPU: what each gives back is measured there.
        with self._turn_to_sleep(mi, request, kept, by_index=True) as shortage:
            if is_awake:
                level = level_if(fits=size > 0 and shortage is None)
                if level == 1:
                    try:
                        _check_pod_memory(workload, kept)
                    except EngineSleepError as error:
                        shortage = error
                        level = level_if(fits=False)
                if level is None:
                    detail = ". ".join(
                        reason
                        for reason in (str(shortage) if shortage else None, l2_problem)
                        if reason
                    )
                    return ModelInstanceLifecycleResult(
                        outcome="refused",
                        detail=detail or "the engine cannot keep its weights",
                        code=shortage.code if shortage is not None else None,
                    )
                before = gpu_memory_used(mi.gpu_indexes)
                control.sleep(level, answer, weight_bytes=size)
                self._end_promise(mi)
            if runs_on_ascend(mi):
                residual = self._residual_once_released(mi, before, guarded=False)
            else:
                residual = residual_vram(
                    mi,
                    before,
                    gpu_memory_used(mi.gpu_indexes),
                    self._is_alone_on_gpu(mi),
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
            control.wake(status["level"], status["note"])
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
        """Retry a replica once with native Sleep disabled.

        For one whose image may not know the options for that, and which failed
        before it ever served. If it serves now, the Server remembers it for the
        deployment. Any other failure shows on this second start.

        Returns:
            Whether it is started again.
        """
        generation = self._first_with_sleep.pop(mi.id, None)
        claim = mi.computed_resource_claim
        pooled = sleeps_in_pool(mi)
        if (
            generation is None
            or generation != (mi.restart_count or 0)
            or mi.state == ModelInstanceStateEnum.RUNNING
            or mi.worker_id != self._worker_id
            or claim is None
            or (not pooled and (not runs_on_ascend(mi) or claim.native_sleep_disabled))
            # Nothing would change for an engine that was started without them.
            or not launched_for_sleep(mi)
            or self._may_lack_streams(mi)
        ):
            return False
        logger.warning(
            "Model instance %s did not start with the options for sleep, "
            "retrying without Sleep so scale-down uses Stop",
            mi.name,
        )
        disabled = {"pool_sleep": False} if pooled else {"native_sleep_disabled": True}
        claim = claim.model_copy(update=disabled)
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
