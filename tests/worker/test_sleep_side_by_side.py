"""Several engines of a Worker that change their sleep at the same time."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from gpustack.api.exceptions import NotFoundException
from gpustack.schemas.models import (
    ComputedResourceClaim,
    ModelInstanceLifecycleRequest,
    ModelInstanceSleepStatus,
    ModelInstanceStateEnum,
    SleepPhaseEnum,
    SleepReasonEnum,
)
from gpustack.worker import sleep_manager
from gpustack.worker.serve_manager import ServeManager
from tests.utils.model import new_model, new_model_instance

GiB = 1024**3
WEIGHTS = 28 * GiB
LONG = 5


class Engine:
    """An engine as its sleep control shows it, which tells when it does what."""

    def __init__(self, host, name):
        self.host, self.name = host, name
        self.level = None
        self.held = False
        self.container = None
        self.before_answer = lambda: None
        self.while_falling_asleep = lambda: None
        self.before_release = lambda: None

    def status(self):
        status = {"level": self.level, "note": ["Paris", -0.1]}
        if self.container is not None:
            status["container_memory_checked"] = True
            status["container_memory"] = dict(self.container)
        return status

    def hold(self, lease=None):
        self.held = True

    def release(self):
        self.before_release()
        self.held = False

    def wait_until_quiet(self):
        pass

    def has_answered(self):
        return True

    def probe(self, model):
        self.before_answer()
        return ["Paris", -0.1]

    def probe_guarded(self, model, is_first=False):
        return {"": self.probe(model)}

    def sleep(self, level, note, timeout=None):
        self.host.log.append(("sleep", self.name))
        self.while_falling_asleep()
        if level == 1:
            self.host.free -= WEIGHTS
        self.level = level


@pytest.fixture(params=[True, False], ids=["pool", "idle"])
def host(request, monkeypatch, tmp_path):
    guarded = request.param
    host = SimpleNamespace(free=1000 * GiB, log=[], rows={}, engines={}, deleted=[])
    host.gpus = {}

    def get(id, **_):
        if id not in host.rows:
            raise NotFoundException("gone")
        return host.rows[id].model_copy(deep=True)

    clientset = MagicMock()
    clientset.model_instances.get.side_effect = get
    manager = object.__new__(ServeManager)
    manager._worker_id_getter = lambda: 1
    manager._config = SimpleNamespace(data_dir=str(tmp_path))
    manager._clientset_getter = lambda: clientset
    manager._model_instance_start_lock = threading.Lock()
    manager._model_lifecycle_locks = {}
    manager._host_memory_promised = {}
    manager._host_memory_changed = threading.Condition()
    manager._gpu_locks = {}
    manager._held_to_drain = {}
    manager._model_instance_by_instance_id = host.rows
    manager._last_health_check_time = {}
    manager._inference_health_check_failures = {}
    manager._stop_container_log_persistence = MagicMock()
    manager._refresh_model = lambda _: new_model(1, "m", huggingface_repo_id="org/m")
    monkeypatch.setattr(
        sleep_manager, "EngineSleepControl", lambda mi, *_, **__: host.engines[mi.id]
    )
    monkeypatch.setattr(sleep_manager.registration, "read_worker_token", lambda _: "w")
    monkeypatch.setattr(
        sleep_manager,
        "get_workload",
        lambda _: SimpleNamespace(state=sleep_manager.WorkloadStatusStateEnum.RUNNING),
    )
    monkeypatch.setattr(sleep_manager, "_remove_failed_engine", host.deleted.append)
    monkeypatch.setattr(sleep_manager, "weights_size", lambda _: WEIGHTS)
    monkeypatch.setattr(
        sleep_manager, "has_host_memory_for", lambda size: 0 < size <= host.free
    )

    def gpu_memory_used(indexes):
        host.log.append(("read", tuple(indexes)))
        return sum(
            (40 if host.engines[id].level is None else 1) * GiB
            for id, gpus in host.gpus.items()
            for gpu in gpus
            if gpu in indexes
        )

    monkeypatch.setattr(sleep_manager, "gpu_memory_used", gpu_memory_used)
    monkeypatch.setattr(sleep_manager, "_GPU_MEMORY_WAIT_SECONDS", 0)

    def add(id, *gpus):
        mi = new_model_instance(
            id,
            f"m-{id}",
            1,
            worker_id=1,
            state=ModelInstanceStateEnum.SLEEPING,
            gpu_indexes=list(gpus),
        )
        mi.computed_resource_claim = ComputedResourceClaim(
            vram={gpu: 40 * GiB for gpu in gpus},
            gpu_uuids={gpu: f"GPU-{gpu}" for gpu in gpus} if guarded else None,
        )
        mi.sleep_status = ModelInstanceSleepStatus(
            phase=SleepPhaseEnum.FALLING_ASLEEP,
            reason=SleepReasonEnum.POOL if guarded else SleepReasonEnum.WARM_CACHE,
            max_level="L1",
        )
        host.rows[id], host.gpus[id] = mi, gpus
        host.engines[id] = Engine(host, id)
        return host.engines[id]

    def ask(id, action="SLEEP"):
        return manager.change_sleep(
            host.rows[id],
            ModelInstanceLifecycleRequest(
                action=action, sleep_level="L1", guarded=guarded
            ),
        )

    host.manager, host.guarded, host.add, host.ask = manager, guarded, add, ask
    with ThreadPoolExecutor(4) as pool:
        host.start = lambda *args: pool.submit(ask, *args)
        yield host


def _pause():
    """Something to wait in, which tells that it was reached."""
    reached, go_on = threading.Event(), threading.Event()

    def wait():
        reached.set()
        assert go_on.wait(LONG)

    return wait, reached, go_on


def _outcomes(*futures):
    return [f.result(LONG).outcome for f in futures]


def test_engines_on_different_gpus_fall_asleep_at_the_same_time(host):
    both = threading.Barrier(2, timeout=LONG)
    for id in (1, 2):
        host.add(id, id).while_falling_asleep = both.wait
    assert _outcomes(host.start(1), host.start(2)) == ["asleep", "asleep"]


@pytest.mark.parametrize("gpu", [0, 1])
def test_an_engine_that_is_slow_to_answer_delays_nobody(host, gpu):
    wait, reached, go_on = _pause()
    host.add(1, 0).before_answer = wait
    host.add(2, gpu)
    slow = host.start(1)
    assert reached.wait(LONG)
    assert _outcomes(host.start(2)) == ["asleep"]
    assert not slow.done()
    go_on.set()
    assert _outcomes(slow) == ["asleep"]


@pytest.mark.parametrize("first, second", [((0,), (0,)), ((0, 1), (1, 0))])
def test_engines_on_the_same_gpu_fall_asleep_one_after_the_other(host, first, second):
    """What each gives back is measured before the next one begins."""
    for id, gpus in ((1, first), (2, second)):
        host.add(id, *gpus).while_falling_asleep = lambda: time.sleep(0.05)
    assert _outcomes(host.start(1), host.start(2)) == ["asleep", "asleep"]
    kinds = [kind for kind, _ in host.log]
    assert kinds == ["read", "sleep", "read"] * 2


def _stop(host):
    host.rows[2].draining_since = "2026-01-01T00:00:00Z"


def _delete(host):
    # The Server keeps the row until the container is gone.
    del host.rows[2], host.gpus[2]


def _want_awake(host):
    host.rows[2].sleep_status.phase = SleepPhaseEnum.WAKING


def _restart(host):
    host.rows[2].restart_count = 1


def _serve(host):
    host.rows[2].state = ModelInstanceStateEnum.RUNNING


@pytest.mark.parametrize("change", [_stop, _delete, _want_awake, _restart, _serve])
@pytest.mark.parametrize("waits_for", ["answer", "gpu", "memory", "memory in vain"])
def test_an_engine_that_is_not_to_sleep_after_the_wait_stays_awake(
    host, waits_for, change
):
    wait, reached, go_on = _pause()
    engine = host.add(2, 0)
    engine.before_release = lambda: _assert_nothing_is_taken(host)
    if waits_for == "answer":
        engine.before_answer = wait
        future = host.start(2)
        assert reached.wait(LONG)
    else:
        host.add(1, 0 if waits_for == "gpu" else 1).while_falling_asleep = wait
        if waits_for != "gpu":
            # Enough for either of them.
            host.free = 2 * WEIGHTS - 1
        first = host.start(1)
        assert reached.wait(LONG)
        answered = threading.Event()
        engine.before_answer = answered.set
        future = host.start(2)
        assert answered.wait(LONG)
        time.sleep(0.05)
        assert not future.done()
        if waits_for == "memory":
            # The first one takes less than it was thought to need.
            host.free = 1000 * GiB
    change(host)
    go_on.set()
    assert future.result(LONG) is None
    assert engine.level is None and host.deleted == []
    if waits_for != "answer":
        assert _outcomes(first) == ["asleep"]
    if change is _serve:
        assert not engine.held
    _assert_nothing_is_taken(host)


def _assert_nothing_is_taken(host):
    assert host.manager._host_memory_promised == {}
    assert not any(lock.locked() for lock in host.manager._gpu_locks.values())


@pytest.mark.parametrize("change", [_stop, _delete, _want_awake, _restart, _serve])
def test_a_sleeper_that_is_asked_again_is_kept_when_it_is_to_do_something_else(
    host, change
):
    """Beside another engine nothing tells what it holds."""
    wait, reached, go_on = _pause()
    host.add(1, 0).while_falling_asleep = wait
    host.add(2, 0).level = 1
    host.add(3, 0)
    first = host.start(1)
    assert reached.wait(LONG)
    again = host.start(2)
    time.sleep(0.05)
    assert not again.done()
    change(host)
    go_on.set()
    assert again.result(LONG) is None
    assert _outcomes(first) == ["asleep"]
    assert (host.engines[2].level, host.deleted) == (1, [])


@pytest.mark.parametrize("change", [_stop, _delete, _want_awake, _restart, _serve])
@pytest.mark.parametrize("step", ["status", "answer", "sleep", "reading"])
def test_what_goes_wrong_removes_no_engine_that_is_not_to_sleep_any_more(
    host, monkeypatch, step, change
):
    if step == "reading" and not host.guarded:
        pytest.skip("it does not matter there")
    engine = host.add(2, 0)

    def fail():
        change(host)
        raise sleep_manager.EngineSleepError("no answer")

    if step == "status":
        engine.status = fail
    elif step == "answer":
        engine.before_answer = fail
    elif step == "sleep":
        engine.while_falling_asleep = fail
    else:
        monkeypatch.setattr(sleep_manager, "gpu_memory_used", lambda _: None)
        engine.while_falling_asleep = lambda: change(host)
    assert host.ask(2) is None
    assert host.deleted == []
    _assert_nothing_is_taken(host)


@pytest.mark.parametrize("obstacle", [None, "GPU_MEMORY_NOT_RELEASED: x", "gone"])
def test_a_sleeper_is_kept_when_its_wake_is_called_off_while_it_waits_for_room(
    host, monkeypatch, obstacle
):
    if not host.guarded:
        pytest.skip("it waits for no room")
    host.add(2, 0).level = 1
    _want_awake(host)

    def wait_until_clear(*_):
        _stop(host)
        return obstacle

    monkeypatch.setattr(sleep_manager.gpu_memory, "wait_until_clear", wait_until_clear)
    assert host.ask(2, "WAKE") is None
    assert (host.engines[2].level, host.deleted) == (1, [])


def test_no_gpu_stays_taken_if_another_one_cannot_be(host):
    host.add(1, 0, 1)
    names = ["GPU-0", "GPU-1"] if host.guarded else ["index 0", "index 1"]
    broken = MagicMock()
    broken.__enter__.side_effect = broken.acquire.side_effect = RuntimeError("broken")
    first = threading.Lock()
    host.manager._gpu_locks = dict(zip(names, (first, broken)))
    with pytest.raises(RuntimeError, match="broken"):
        host.ask(1)
    assert not first.locked()


def test_a_wake_that_is_not_wanted_after_the_wait_is_not_carried_out(host):
    if not host.guarded:
        pytest.skip("it takes no turn on its GPU")
    wait, reached, go_on = _pause()
    host.add(1, 0).while_falling_asleep = wait
    first = host.start(1)
    assert reached.wait(LONG)
    host.add(2, 0).level = 1
    _want_awake(host)
    future = host.start(2, "WAKE")
    time.sleep(0.05)
    assert not future.done()
    _stop(host)
    go_on.set()
    assert future.result(LONG) is None
    assert (_outcomes(first), host.engines[2].level) == (["asleep"], 1)


@pytest.mark.parametrize("room", [1, 2])
def test_two_engines_do_not_count_on_the_same_host_memory(host, room):
    host.free = room * WEIGHTS
    wait, reached, go_on = _pause()
    host.add(1, 0).while_falling_asleep = wait
    host.add(2, 1)
    first = host.start(1)
    assert reached.wait(LONG)
    second = host.start(2)
    time.sleep(0.05)
    # With room for both, the second one is there before the first.
    assert second.done() == (room == 2)
    go_on.set()
    assert first.result(LONG).sleep_level == "L1"
    if room == 2:
        assert second.result(LONG).sleep_level == "L1"
    elif host.guarded:
        assert second.result(LONG).detail == "not enough host memory"
    else:
        # It reads its weights from disk again.
        assert second.result(LONG).sleep_level == "L2"
    assert host.free == 0


@pytest.fixture
def waiting(host):
    """Engine 2 on GPU 1 waits for the memory engine 1 may need, on GPU 0."""
    host.free = 2 * WEIGHTS - 1
    wait, reached, go_on = _pause()
    host.add(1, 0).while_falling_asleep = wait
    first = host.start(1)
    assert reached.wait(LONG)
    engine, answered = host.add(2, 1), threading.Event()
    engine.before_answer = answered.set
    second = host.start(2)
    assert answered.wait(LONG)
    time.sleep(0.05)
    assert not second.done()
    yield SimpleNamespace(engine=engine, first=first, second=second, go_on=go_on)
    go_on.set()


def test_an_engine_that_waits_for_host_memory_keeps_nobody_from_its_gpu(host, waiting):
    with ThreadPoolExecutor(1) as other:

        def take():
            with host.manager._gpu_turn(host.rows[2], by_index=True):
                return True

        turn = other.submit(take)
        try:
            assert turn.result(LONG - 2)
        finally:
            waiting.go_on.set()


@pytest.mark.parametrize("change", [_stop, _delete, _want_awake, _restart, _serve])
def test_a_sleep_called_off_ends_while_others_still_take_host_memory(
    host, waiting, change
):
    change(host)
    assert waiting.second.result(LONG) is None
    assert not waiting.first.done()
    assert waiting.engine.level is None and host.deleted == []


def test_host_memory_is_not_waited_for_without_end(host, monkeypatch):
    monkeypatch.setattr(sleep_manager, "_HOST_MEMORY_WAIT_SECONDS", 0.2, False)
    monkeypatch.setattr(sleep_manager, "_GUARDED_HOST_MEMORY_WAIT_SECONDS", 0.2, False)
    host.free = 2 * WEIGHTS - 1
    wait, reached, go_on = _pause()
    host.add(1, 0).while_falling_asleep = wait
    host.add(2, 1)
    first = host.start(1)
    assert reached.wait(LONG)
    try:
        result = host.start(2).result(LONG - 1)
        assert not first.done()
    finally:
        go_on.set()
    if host.guarded:
        assert (result.outcome, result.detail) == ("failed", "not enough host memory")
    else:
        assert result.sleep_level == "L2"


@pytest.mark.parametrize("grows", ["answer", "wait"])
def test_the_memory_of_the_container_is_the_one_right_before_the_sleep(host, grows):
    """Its first answer may have an engine take much more than it had."""
    host.free = 2 * WEIGHTS - 1
    engine = host.add(2, 1)
    engine.container = {"limit": 40 * GiB, "used": 2 * GiB}

    def grow():
        engine.container["used"] = 20 * GiB

    if grows == "answer":
        engine.before_answer = grow
        result = host.ask(2)
    else:
        wait, reached, go_on = _pause()
        host.add(1, 0).while_falling_asleep = wait
        first = host.start(1)
        assert reached.wait(LONG)
        second = host.start(2)
        time.sleep(0.05)
        assert not second.done()
        grow()
        host.free = 1000 * GiB
        go_on.set()
        assert _outcomes(first) == ["asleep"]
        result = second.result(LONG)
    if host.guarded:
        assert result.outcome == "failed" and "its Pod is too low" in result.detail
        assert engine.level is None
    else:
        assert result.sleep_level == "L2"


def test_an_engine_that_fails_gives_its_host_memory_back(host):
    host.free = WEIGHTS
    wait, reached, go_on = _pause()

    def fail():
        wait()
        raise sleep_manager.EngineSleepError("out of memory")

    host.add(1, 0).while_falling_asleep = fail
    host.add(2, 1)
    first = host.start(1)
    assert reached.wait(LONG)
    second = host.start(2)
    go_on.set()
    assert first.result(LONG).outcome == "failed"
    assert second.result(LONG).sleep_level == "L1"
