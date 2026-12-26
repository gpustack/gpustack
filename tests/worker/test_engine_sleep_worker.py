"""Putting one engine to sleep and waking it, as its Worker does."""

import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from gpustack.schemas.models import (
    ComputedResourceClaim,
    ModelInstanceLifecycleRequest,
    ModelInstanceSleepStatus,
    ModelInstanceStateEnum,
    SleepPhaseEnum,
)
from gpustack.utils.engine_sleep import (
    POOL_OBSTACLE_POD_MEMORY,
    POOL_OBSTACLE_POD_MEMORY_UNKNOWN,
)
from gpustack.worker import engine_sleep, serve_manager, sleep_manager
from gpustack.worker.engine_sleep import (
    EngineSleepError,
    has_host_memory_for,
    residual_vram,
    same_answer,
    sleep_control_token,
    weights_size,
)
from gpustack.worker.serve_manager import ServeManager
from tests.utils.model import new_model, new_model_instance

GiB = 1024**3


def test_each_container_has_a_secret_of_its_own():
    first = sleep_control_token("worker", 7, 0)
    assert first == sleep_control_token("worker", 7, None)
    assert first not in (
        sleep_control_token("worker", 7, 1),
        sleep_control_token("worker", 8, 0),
        sleep_control_token("other", 7, 0),
    )
    assert "worker" not in first
    assert sleep_control_token(None, 7, 0) is None


@pytest.mark.parametrize(
    "before, after, same",
    [
        (None, None, True),
        (None, ["x", -1.0], True),
        (["Paris", -0.2], ["Paris", -0.3], True),
        (["Paris", -0.2], ["Paris", -2.0], False),
        (["Paris", -0.2], [" London", -0.2], False),
        (["Paris", -0.2], None, False),
        ([1.0, 0.0, 0.5], [0.99, 0.01, 0.5], True),
        ([1.0, 0.0, 0.5], [0.0, 1.0, 0.0], False),
        ([0.0, 0.0], [0.0, 0.0], False),
        ([0.9, 0.1], [0.9, 0.1, 0.0], False),
        ([], [], False),
        ([], [0.9], False),
    ],
)
def test_an_engine_answers_the_same_with_the_same_weights(before, after, same):
    assert same_answer(before, after) is same


def _claimed(vram):
    instance = new_model_instance(1, "m-1", 1, gpu_indexes=list(vram))
    instance.computed_resource_claim = ComputedResourceClaim(vram=vram)
    return instance


@pytest.mark.parametrize(
    "before, after, alone, residual",
    [
        (None, None, True, None),
        (None, 2 * GiB, True, 2 * GiB),
        (40 * GiB, 30 * GiB, False, 10 * GiB),
        (40 * GiB, 50 * GiB, False, 20 * GiB),
        (None, 30 * GiB, False, None),
        # Another program keeps 6 GiB on the same GPU.
        (26 * GiB, 7 * GiB, True, 1 * GiB),
        (20 * GiB, 1 * GiB, True, 1 * GiB),
    ],
)
def test_what_a_sleeping_engine_still_holds(before, after, alone, residual):
    assert residual_vram(_claimed({0: 20 * GiB}), before, after, alone) == residual


@pytest.mark.parametrize(
    "body",
    [
        {
            "results": [
                {"index": 1, "relevance_score": 0.2},
                {"index": 0, "relevance_score": 0.9},
            ]
        },
        [{"index": 1, "score": 0.2}, {"index": 0, "score": 0.9}],
    ],
)
def test_rerank_scores_are_read_from_either_engine(body):
    model = new_model(1, "m", huggingface_repo_id="org/m", categories=["reranker"])
    _, _, read = engine_sleep._question(model, "m")
    assert read(body) == [0.9, 0.2]


def test_weights_are_measured_by_their_files(tmp_path):
    (tmp_path / "a.safetensors").write_bytes(b"x" * 10)
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.safetensors").write_bytes(b"x" * 5)
    (tmp_path / "c.bin").write_bytes(b"x" * 100)
    instance = _claimed({0: 7})
    instance.resolved_path = str(tmp_path)
    assert weights_size(instance) == 15
    instance.resolved_path = str(tmp_path / "missing")
    assert weights_size(instance) == 7


@pytest.mark.parametrize(
    "total, available, size, fits",
    [
        (100 * GiB, 30 * GiB, 15 * GiB, True),
        (100 * GiB, 30 * GiB, 21 * GiB, False),
        (16 * GiB, 6 * GiB, 2 * GiB, True),
        (16 * GiB, 6 * GiB, 3 * GiB, False),
        (100 * GiB, 30 * GiB, 0, False),
    ],
)
def test_host_memory_keeps_a_reserve(monkeypatch, total, available, size, fits):
    memory = SimpleNamespace(total=total, available=available)
    monkeypatch.setattr(engine_sleep.psutil, "virtual_memory", lambda: memory)
    assert has_host_memory_for(size) is fits


class FakeControl:
    """The engine's sleep control, as `EngineSleepControl` reaches it."""

    def __init__(self, level=None, note=None, answer=("Paris", -0.1)):
        self.level, self.note, self.answer = level, note, answer
        self.only_level = None
        self.host_copy = False
        self.container = None
        self.calls = []

    def __call__(self, instance, token, guarded=False):
        self.token = token
        return self

    def status(self):
        status = {"level": self.level, "note": self.note}
        if self.only_level:
            status["only_level"] = self.only_level
        if self.host_copy:
            status["host_copy"] = True
        if self.container:
            status["container_memory_checked"] = True
            status["container_memory"] = self.container
        return status

    def probe(self, model):
        self.calls.append("probe")
        return list(self.answer) if self.answer else None

    def sleep(self, level, note):
        self.calls.append(("sleep", level))
        self.level, self.note = level, note
        return self.status()

    def wake(self):
        self.calls.append("wake")
        self.level = None
        return self.status()


@pytest.fixture
def manager(monkeypatch, tmp_path):
    instance = new_model_instance(
        3, "m-3", 1, worker_id=1, state=ModelInstanceStateEnum.SLEEPING, gpu_indexes=[1]
    )
    instance.worker_ip, instance.port = "127.0.0.1", 40000
    manager = object.__new__(ServeManager)
    manager._worker_id_getter = lambda: 1
    manager._config = SimpleNamespace(data_dir=str(tmp_path))
    clientset = MagicMock()
    clientset.model_instances.get.side_effect = lambda **_: instance
    manager._clientset_getter = lambda: clientset
    manager._model_instance_start_lock = threading.Lock()
    manager._model_lifecycle_locks = {}
    manager._host_memory_promised = {}
    manager._host_memory_changed = threading.Condition()
    manager._gpu_locks = {}
    manager._held_to_drain = {}
    manager._model_instance_by_instance_id = {}
    manager._last_health_check_time = {3: 1.0}
    manager._inference_health_check_failures = {3: 2}
    manager._stop_container_log_persistence = MagicMock()
    manager._refresh_model = MagicMock(
        return_value=new_model(1, "m", huggingface_repo_id="org/m")
    )
    manager._get_engine_family = MagicMock(return_value="vllm")
    manager.instance = instance
    manager.control = FakeControl()
    manager.deleted = []
    manager.memory = {"fits": True}
    monkeypatch.setattr(sleep_manager, "EngineSleepControl", manager.control)
    monkeypatch.setattr(
        sleep_manager.registration, "read_worker_token", lambda _: "worker-token"
    )
    monkeypatch.setattr(
        sleep_manager,
        "get_workload",
        lambda name: SimpleNamespace(
            state=sleep_manager.WorkloadStatusStateEnum.RUNNING
        ),
    )
    monkeypatch.setattr(sleep_manager, "delete_workload", manager.deleted.append)
    monkeypatch.setattr(sleep_manager, "weights_size", lambda _: 4 * GiB)
    monkeypatch.setattr(
        sleep_manager, "has_host_memory_for", lambda _: manager.memory["fits"]
    )
    monkeypatch.setattr(sleep_manager, "gpu_memory_used", lambda _: 1 * GiB)
    monkeypatch.setattr(serve_manager, "is_ready", lambda *a, **k: True)
    monkeypatch.setattr(serve_manager, "is_inference_ready", lambda *a, **k: True)
    return manager


def _ask(manager, action, level="L1", phase=None, restart_count=0):
    manager.instance.sleep_status = ModelInstanceSleepStatus(
        phase=phase
        or (
            SleepPhaseEnum.FALLING_ASLEEP
            if action == "SLEEP"
            else SleepPhaseEnum.WAKING
        ),
        max_level=level,
    )
    return manager.change_sleep(
        manager.instance,
        ModelInstanceLifecycleRequest(
            action=action, sleep_level=level, restart_count=restart_count
        ),
    )


@pytest.mark.parametrize(
    "level, fits, loras, outcome, slept",
    [
        ("L1", True, [], "asleep", 1),
        ("L1", False, [], "asleep", 2),
        ("L2", True, [], "asleep", 2),
        ("L2", True, ["adapter"], "asleep", 1),
        ("L1", False, ["adapter"], "refused", None),
    ],
)
def test_weights_go_to_host_memory_only_where_they_fit(
    manager, level, fits, loras, outcome, slept
):
    manager.memory["fits"] = fits
    manager.instance.mounted_loras = loras
    result = _ask(manager, "SLEEP", level)
    assert result.outcome == outcome
    assert manager.control.level == slept
    if slept:
        assert result.sleep_level == f"L{slept}"
        assert result.locked_ram_bytes == (4 * GiB if slept == 1 else 0)
        assert result.residual_vram_bytes == 1 * GiB
        assert manager.control.note == ["Paris", -0.1]


@pytest.mark.parametrize(
    "level, only, fits, loras, slept",
    [
        ("L1", 1, True, [], 1),
        ("L2", 1, True, [], 1),
        ("L2", 1, False, [], None),
        ("L1", 2, True, [], 2),
        ("L2", 2, False, [], 2),
        ("L2", 2, True, ["adapter"], None),
    ],
)
def test_an_engine_started_for_one_level_is_never_asked_for_the_other(
    manager, level, only, fits, loras, slept
):
    manager.control.only_level = only
    manager.memory["fits"] = fits
    manager.instance.mounted_loras = loras

    result = _ask(manager, "SLEEP", level)

    assert result.outcome == ("asleep" if slept else "refused")
    assert manager.control.level == slept
    assert manager.deleted == []


def test_an_engine_whose_answer_cannot_be_checked_keeps_its_weights(manager):
    manager.control.answer = None
    manager.memory["fits"] = False
    assert _ask(manager, "SLEEP", "L2").outcome == "refused"
    manager.memory["fits"] = True
    assert _ask(manager, "SLEEP", "L2").sleep_level == "L1"


def test_asking_again_reports_the_sleep_that_was_reached(manager):
    _ask(manager, "SLEEP", "L2")
    calls = list(manager.control.calls)
    result = _ask(manager, "SLEEP", "L2")
    assert result.outcome == "asleep" and result.sleep_level == "L2"
    assert manager.control.calls == calls


def test_a_woken_engine_must_answer_as_before(manager):
    _ask(manager, "SLEEP", "L2")
    result = _ask(manager, "WAKE")
    assert result.outcome == "awake"
    assert manager.deleted == []
    assert 3 not in manager._last_health_check_time
    assert 3 not in manager._inference_health_check_failures


def test_wrong_answers_remove_the_container(manager):
    _ask(manager, "SLEEP", "L2")
    manager.control.answer = ("London", -0.1)
    result = _ask(manager, "WAKE")
    assert result.outcome == "failed" and "differently" in result.detail
    assert manager.deleted == ["m-3"]


def test_an_engine_that_never_slept_is_woken_without_a_question(manager):
    result = _ask(manager, "WAKE")
    assert result.outcome == "awake"
    assert manager.control.calls == []


@pytest.mark.parametrize(
    "change",
    [
        {"worker_id": 2},
        {"state": ModelInstanceStateEnum.RUNNING},
        {"restart_count": 1},
    ],
)
def test_a_request_that_is_out_of_date_is_not_carried_out(manager, change):
    for field, value in change.items():
        setattr(manager.instance, field, value)
    assert _ask(manager, "SLEEP") is None
    assert manager.control.calls == []


def test_a_request_for_another_phase_is_not_carried_out(manager):
    assert _ask(manager, "SLEEP", phase=SleepPhaseEnum.WAKING) is None
    assert manager.control.calls == []


def test_a_container_that_stopped_is_reported_lost(manager, monkeypatch):
    monkeypatch.setattr(sleep_manager, "get_workload", lambda name: None)
    result = _ask(manager, "WAKE")
    assert result.outcome == "failed" and "not running" in result.detail


def test_the_engine_is_given_its_own_secret(manager):
    _ask(manager, "SLEEP")
    assert manager.control.token == sleep_control_token("worker-token", 3, 0)
    assert isinstance(EngineSleepError("x"), Exception)


def _control(monkeypatch, *answers, guarded=False):
    """A control whose engine gives these answers, the last one for ever."""
    answers, waits = list(answers), []
    control = engine_sleep.EngineSleepControl(
        SimpleNamespace(model_name="m", worker_ip="127.0.0.1", port=1),
        "token",
        guarded=guarded,
    )
    monkeypatch.setattr(
        control,
        "_call",
        lambda *_, **__: answers.pop(0) if len(answers) > 1 else answers[0],
    )
    clock = SimpleNamespace(
        monotonic=lambda: float(sum(waits)), sleep=lambda s: waits.append(s)
    )
    monkeypatch.setattr(engine_sleep, "time", clock)
    return control, waits


def test_a_change_under_way_is_waited_for(monkeypatch):
    """A Worker that asks again must not take half a sleep for a whole one."""
    pending = {"level": None, "note": None, "in_progress": "sleep"}
    control, waits = _control(monkeypatch, pending, pending, {"level": 1, "note": [1]})
    assert control.status() == {"level": 1, "note": [1]}
    assert len(waits) == 2


@pytest.mark.parametrize("last", [{"broken": True}, {"in_progress": "sleep"}])
def test_a_change_that_fails_or_never_ends_is_an_error(monkeypatch, last):
    control, waits = _control(monkeypatch, {"in_progress": "sleep"}, last)
    with pytest.raises(EngineSleepError):
        control.status()
    assert sum(waits) <= engine_sleep._SLEEP_TIMEOUT_SECONDS


@pytest.mark.parametrize(
    "guarded, change, limit",
    [
        (True, "sleep", engine_sleep.GUARDED_SLEEP_TIMEOUT_SECONDS),
        (True, "wake", engine_sleep.GUARDED_WAKE_TIMEOUT_SECONDS),
        (False, "sleep", engine_sleep._SLEEP_TIMEOUT_SECONDS),
        (False, "wake", engine_sleep.WAKE_TIMEOUT_SECONDS),
    ],
)
def test_a_change_others_wait_for_is_given_up_sooner(
    monkeypatch, guarded, change, limit
):
    """Whoever polls holds the GPU of the pool until then."""
    control, waits = _control(monkeypatch, {"in_progress": change}, guarded=guarded)
    with pytest.raises(EngineSleepError):
        control.status()
    assert sum(waits) == limit


def test_the_engine_is_told_how_long_a_wake_may_take(monkeypatch):
    control, _ = _control(monkeypatch, {"level": None})
    asked = []
    monkeypatch.setattr(
        control, "_call", lambda _, timeout, json: asked.append((timeout, json))
    )
    control.wake(timeout=60)
    ((patience, order),) = asked
    assert order == {"action": "wake", "timeout": 60}
    assert patience > 60, "the engine has to be able to say that it failed"


@pytest.mark.parametrize(
    "host_copy, level, slept", [(True, "L1", 1), (False, "L1", 2), (True, "L2", 2)]
)
def test_weights_that_are_in_host_memory_need_no_more_of_it(
    manager, host_copy, level, slept
):
    manager.control.host_copy = host_copy
    manager.memory["fits"] = False

    result = _ask(manager, "SLEEP", level)

    assert (result.outcome, manager.control.level) == ("asleep", slept)


def _memory(limit, used, **status):
    container = {"limit": limit and limit * GiB, "used": used * GiB}
    return {
        "container_memory_checked": True,
        "container_memory": container,
        **status,
    }


@pytest.mark.parametrize(
    "status, in_pod, code",
    [
        (_memory(None, 90), True, None),
        # A tenth of it stays free.
        (_memory(100, 62), True, None),
        (_memory(100, 63), True, POOL_OBSTACLE_POD_MEMORY),
        (_memory(35, 3), True, None),
        (_memory(35, 4), True, POOL_OBSTACLE_POD_MEMORY),
        # The copy it kept is part of what it uses. No less than 2 GiB stay free.
        (_memory(10, 8, host_copy=True), True, None),
        (_memory(10, 9, host_copy=True), True, POOL_OBSTACLE_POD_MEMORY),
        # An engine from before, or one that cannot read it.
        ({}, True, POOL_OBSTACLE_POD_MEMORY_UNKNOWN),
        ({"host_copy": True}, True, POOL_OBSTACLE_POD_MEMORY_UNKNOWN),
        ({}, False, None),
    ],
)
def test_weights_have_to_fit_into_the_container(status, in_pod, code):
    shortage = engine_sleep.container_shortage(28 * GiB, status, in_pod)
    assert (shortage and shortage.code) == code


@pytest.mark.parametrize(
    "loras, only, slept",
    [
        ([], None, 2),
        ([], 1, None),
        ([], 2, 2),
        (["adapter"], None, None),
    ],
)
def test_an_engine_whose_pod_is_too_small_does_not_keep_its_weights(
    manager, monkeypatch, loras, only, slept
):
    """The deployment is in no pool, and its host has memory left."""
    monkeypatch.setattr(sleep_manager.eviction, "applies", lambda: True)
    manager.instance.mounted_loras = loras
    manager.control.only_level = only
    manager.control.container = {"limit": 8 * GiB, "used": 3 * GiB}

    result = _ask(manager, "SLEEP", "L1")

    assert manager.control.level == slept
    assert result.outcome == ("asleep" if slept else "refused")
    if not slept:
        assert "limit of its Pod is too low" in result.detail


@pytest.mark.parametrize("busy", [False, True])
def test_a_sleeping_engine_without_its_container_is_an_error(
    manager, monkeypatch, busy
):
    """Unless something else works on it just then, which reports by itself."""
    monkeypatch.setattr(serve_manager, "get_workload", lambda _: None)
    manager._update_model_instance = MagicMock()
    lock = manager._model_lifecycle_locks[3] = threading.RLock()
    if busy:
        lock.acquire()

    sync = threading.Thread(
        target=manager._sync_sleeping_instance, args=(manager.instance,)
    )
    sync.start()
    sync.join(10)

    assert not sync.is_alive()
    states = [
        call.kwargs["state"] for call in manager._update_model_instance.mock_calls
    ]
    assert states == ([] if busy else [ModelInstanceStateEnum.ERROR])


def test_a_sleeping_engine_cannot_be_woken_while_it_is_inspected(manager, monkeypatch):
    held = []

    def inspect(_):
        other = threading.Thread(
            target=lambda: held.append(
                not manager._model_lifecycle_locks[3].acquire(blocking=False)
            )
        )
        other.start()
        other.join(10)

    monkeypatch.setattr(serve_manager, "get_workload", inspect)
    manager._update_model_instance = MagicMock()

    manager._sync_sleeping_instance(manager.instance)

    assert held == [True]
