"""Freeing the GPU of a resource pool by sleep, as its Worker does.

The Worker talks to the very middleware that runs in the engine's container, in
front of an engine made up here.
"""

import asyncio
import json
import threading
import time
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest
from gpustack_runtime.detector import ManufacturerEnum

from gpustack.detectors.runtime import runtime
from gpustack.schemas.models import (
    ComputedResourceClaim,
    ModelInstanceLifecycleRequest,
    ModelInstanceSleepStatus,
    ModelInstanceStateEnum,
    SleepPhaseEnum,
    SleepReasonEnum,
)
from gpustack.server.bus import Event, EventType
from gpustack.utils.engine_sleep import (
    POOL_OBSTACLE_POD_MEMORY,
    POOL_OBSTACLE_POD_MEMORY_UNKNOWN,
)
from gpustack.worker import engine_sleep, gpu_memory, serve_manager, sleep_manager
from gpustack.worker.backends import sleep_control
from gpustack.worker.backends.sleep_control import SleepControlMiddleware
from gpustack.worker.engine_sleep import (
    EngineSilentError,
    EngineSleepControl,
    EngineSleepError,
    sleep_control_token,
)
from gpustack.worker.serve_manager import ServeManager
from tests.utils.model import new_model, new_model_instance

GiB = 1024**3
CARD, CLAIM, RESIDUAL = 48 * GiB, 43 * GiB, 1 * GiB


class Engine:
    """vLLM as far as sleep goes: its GPU memory, its answers and its metrics."""

    def __init__(self):
        self.asleep = False
        self.served = []
        self.crashed = False
        self.stuck_requests = 0
        self.metrics = True
        self.healthy_but_dead = False
        self.garbled = False
        # How likely each token is, by adapter.
        self.adapters = {}
        self.lost = set()
        self.names = lambda name: name
        self.fails = None
        self.keeps_memory = False
        self.finished = {}
        # How many seconds its next answer takes.
        self.takes = lambda: 0
        self.before_metrics = lambda: None
        self.before_probe = lambda: None

    # What the middleware calls.
    async def sleep(self, level=1, mode="abort"):
        if self.fails == "sleep":
            raise RuntimeError("out of memory")
        if self.fails == "hang":
            await asyncio.sleep(60)
        self.asleep = True

    async def wake_up(self, tags=None):
        if self.fails == "wake":
            raise RuntimeError("out of memory")
        if self.fails == "hang":
            await asyncio.sleep(60)
        self.asleep = False

    @property
    def memory(self):
        return RESIDUAL if self.asleep and not self.keeps_memory else CLAIM

    async def __call__(self, scope, receive, send):
        body = b"{}"
        status = 200
        if scope["path"] == "/metrics":
            self.before_metrics()
            body = (
                "# TYPE vllm:num_requests_running gauge\n"
                f"vllm:num_requests_running {self.stuck_requests}\n"
                "# TYPE vllm:num_requests_waiting gauge\n"
                "vllm:num_requests_waiting 0\n"
                "# TYPE vllm:request_success counter\n"
                + "".join(
                    f'vllm:request_success_total{{finished_reason="{reason}"}} {n}\n'
                    for reason, n in self.finished.items()
                )
                if self.metrics
                else "# nothing\n"
            ).encode()
        elif scope["path"] == "/v1/models":
            served = [{"id": name, "parent": "m"} for name in self.adapters]
            body = json.dumps({"data": [{"id": "m"}, *served]}).encode()
        elif scope["path"] == "/v1/completions":
            if self.asleep:
                # It would use memory that is gone.
                self.crashed = True
            self.before_probe()
            if self.healthy_but_dead:
                status = 500
            message = await receive()
            self.served.append(json.loads(message["body"]))
            asked = self.names(self.served[-1]["model"])
            likely = -0.1 if asked in self.lost else self.adapters.get(asked, -0.1)
            words = ["!"] * 8 if self.garbled else [" Paris", ",", " the", " city"] * 2
            body = json.dumps(
                {
                    "choices": [
                        {"logprobs": {"tokens": words, "token_logprobs": [likely] * 8}}
                    ]
                }
            ).encode()
        await send({"type": "http.response.start", "status": status, "headers": []})
        await send({"type": "http.response.body", "body": body})


class Container:
    """The engine behind its middleware, reached over HTTP."""

    def __init__(self, engine):
        self.engine = engine
        self.middleware = SleepControlMiddleware(engine)
        self.app_state = SimpleNamespace(
            state=SimpleNamespace(engine_client=self.engine)
        )

    async def _app(self, scope, receive, send):
        await self.middleware({**scope, "app": self.app_state}, receive, send)

    def call(self, method, path, body=None, headers=None):
        async def ask():
            transport = httpx.ASGITransport(app=self._app)
            async with httpx.AsyncClient(transport=transport) as client:
                return await client.request(
                    method, f"http://engine{path}", json=body, headers=headers
                )

        result = []

        # Also from within a request that the engine is just answering.
        def run():
            result.append(asyncio.run(ask()))

        thread = threading.Thread(target=run)
        thread.start()
        thread.join()
        return result[0]

    def stray(self):
        """A request that was on its way when the route was taken away."""
        return self.call(
            "POST", "/v1/completions", {"model": "m", "prompt": "hi"}
        ).status_code

    def session(self):
        container = self

        class Session:
            def __enter__(self):
                return self

            def __exit__(self, *_):
                return False

            def request(self, method, url, headers=None, json=None, **_):
                path = "/" + url.split("/", 3)[3]
                return container.call(method, path, json, headers)

            def get(self, url, **kwargs):
                return self.request("GET", url, **kwargs)

            def post(self, url, timeout=None, **kwargs):
                if timeout is not None and timeout < container.engine.takes():
                    raise engine_sleep.requests.ReadTimeout()
                return self.request("POST", url, **kwargs)

        return Session()


def _unreadable():
    raise OSError("no such file")


@pytest.fixture
def world(monkeypatch, tmp_path):
    monkeypatch.setenv(sleep_control.TOKEN_ENV, sleep_control_token("w", 3, 0))
    engine = Engine()
    container = Container(engine)
    instance = new_model_instance(
        3, "m-3", 1, worker_id=1, state=ModelInstanceStateEnum.SLEEPING, gpu_indexes=[0]
    )
    instance.worker_ip, instance.port = "127.0.0.1", 40000
    instance.computed_resource_claim = ComputedResourceClaim(
        vram={0: CLAIM}, gpu_uuids={0: "GPU-a"}, pool_sleep=True
    )
    others = {}
    clientset = MagicMock()
    clientset.model_instances.get.side_effect = lambda id, **_: (
        instance if id == instance.id else others[id]
    )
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
    manager._model_instance_by_instance_id = others
    manager._last_health_check_time = {}
    manager._inference_health_check_failures = {}
    manager._stop_container_log_persistence = MagicMock()
    manager._refresh_model = lambda _: new_model(1, "m", huggingface_repo_id="org/m")
    manager._get_engine_family = lambda *_: "vLLM"
    world = SimpleNamespace(
        manager=manager,
        engine=engine,
        container=container,
        instance=instance,
        others=others,
        others_use=0,
        host_memory=True,
        deleted=[],
    )

    def used(_=None):
        return engine.memory + world.others_use

    monkeypatch.setattr(engine_sleep.requests, "Session", container.session)
    monkeypatch.setattr(engine_sleep, "_QUIET_SAMPLE_SECONDS", 0)
    monkeypatch.setattr(engine_sleep, "_QUIET_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr(sleep_manager, "_GPU_MEMORY_WAIT_SECONDS", 0)
    monkeypatch.setattr(sleep_manager, "GUARDED_SLEEP_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr(sleep_manager, "GUARDED_WAKE_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr(sleep_manager.registration, "read_worker_token", lambda _: "w")
    monkeypatch.setattr(
        sleep_manager,
        "get_workload",
        lambda _: SimpleNamespace(state=sleep_manager.WorkloadStatusStateEnum.RUNNING),
    )
    monkeypatch.setattr(sleep_manager, "delete_workload", world.deleted.append)
    # Nothing is known of the memory of the container the tests run in.
    monkeypatch.setattr(sleep_control, "_container_memory", _unreadable)
    monkeypatch.setattr(sleep_manager, "weights_size", lambda _: 28 * GiB)
    monkeypatch.setattr(
        sleep_manager, "has_host_memory_for", lambda _: world.host_memory
    )
    monkeypatch.setattr(sleep_manager, "gpu_memory_used", used)
    monkeypatch.setattr(
        gpu_memory,
        "read_gpu_memory",
        lambda: {0: gpu_memory.GPUMemory("GPU-a", CARD, CARD - used())},
    )
    monkeypatch.setattr(serve_manager, "is_ready", lambda *a, **k: True)
    return world


def ask(world, action):
    status = world.instance.sleep_status
    waking = action == "WAKE"
    world.instance.sleep_status = ModelInstanceSleepStatus(
        phase=SleepPhaseEnum.WAKING if waking else SleepPhaseEnum.FALLING_ASLEEP,
        reason=SleepReasonEnum.POOL,
        residual_vram_bytes=status.residual_vram_bytes if status else None,
    )
    result = world.manager.change_sleep(
        world.instance, ModelInstanceLifecycleRequest(action=action, guarded=True)
    )
    if result.outcome == "asleep":
        world.instance.sleep_status.residual_vram_bytes = result.residual_vram_bytes
    return result


def _sleeper(id, residual):
    other = new_model_instance(id, f"m-{id}", 1, worker_id=1, gpu_indexes=[0])
    other.sleep_status = ModelInstanceSleepStatus(
        phase=SleepPhaseEnum.ASLEEP,
        reason=SleepReasonEnum.POOL,
        residual_vram_bytes=residual,
    )
    return other


def test_it_sleeps_and_wakes_as_it_was(world):
    result = ask(world, "SLEEP")
    assert result.outcome == "asleep" and result.sleep_level == "L1"
    assert result.residual_vram_bytes == RESIDUAL
    assert result.locked_ram_bytes == 28 * GiB
    assert world.container.stray() == 503
    assert ask(world, "WAKE").outcome == "awake"
    assert world.container.stray() == 200
    assert world.deleted == [] and not world.engine.crashed


def test_an_engine_whose_sleep_was_called_off_serves_again(world):
    """It never slept, so there is no answer from before."""
    assert ask(world, "WAKE").outcome == "awake"
    assert world.container.stray() == 200 and world.deleted == []


def test_an_engine_that_never_slept_has_to_answer_all_the_same(world):
    world.engine.healthy_but_dead = True
    assert ask(world, "WAKE").outcome == "failed"


@pytest.fixture
def npu(world, monkeypatch):
    """The replica claims a tenth of a 910B2, whose driver keeps 3440 MiB."""
    total, kept, claimed = 65536, 3440, 6553
    # ``freeing`` is what the sleeping engine holds in the first readings.
    state = SimpleNamespace(awake=claimed, asleep=700, others=0, freeing=[])
    world.instance.gpu_type = "cann"
    world.instance.computed_resource_claim.vram = {0: claimed * 1024**2}

    def used():
        own = state.awake
        if world.engine.asleep:
            own = state.freeing.pop(0) if state.freeing else state.asleep
        return kept + own + state.others

    def detect_devices(fast=True):
        return [
            SimpleNamespace(
                index=0,
                uuid="GPU-a",
                memory=total,
                memory_used=used(),
                manufacturer=ManufacturerEnum.ASCEND,
            )
        ]

    monkeypatch.setattr(sleep_manager, "_NPU_MEMORY_STEADY_SECONDS", 0.3, False)
    monkeypatch.setattr(sleep_manager, "_NPU_MEMORY_WAIT_SECONDS", 3, False)
    monkeypatch.setattr(runtime, "detect_devices", detect_devices)
    monkeypatch.setattr(sleep_manager, "gpu_memory_used", engine_sleep.gpu_memory_used)
    monkeypatch.setattr(
        gpu_memory,
        "read_gpu_memory",
        lambda: {
            0: gpu_memory.GPUMemory(
                "GPU-a", total * 1024**2, (total - used()) * 1024**2, 4 * GiB
            )
        },
    )
    return state


def test_what_the_driver_keeps_is_not_put_down_to_a_sleeper(world, npu):
    """A small claim is less than twice of it."""
    result = ask(world, "SLEEP")
    assert (result.outcome, result.detail) == ("asleep", None)
    first = result.residual_vram_bytes
    # Within what was measured of the driver of a 910B2, 3397 to 3449 MiB.
    assert 600 * 1024**2 <= first <= 760 * 1024**2

    # It is taken off once, not again for each of those asleep.
    npu.others = 5000
    world.others[4] = _sleeper(4, 2000 * 1024**2)
    world.others[5] = _sleeper(5, 3000 * 1024**2)
    assert ask(world, "SLEEP").residual_vram_bytes == first, "measured again"


def test_what_an_engine_keeps_is_measured_once_its_memory_is_free(world, npu):
    """The driver of Ascend takes it back bit by bit, the last half of it as well."""
    npu.freeing = [5000, 3000, 2000, 1200]
    held = ask(world, "SLEEP").residual_vram_bytes
    assert 600 * 1024**2 <= held <= 760 * 1024**2


def test_memory_that_never_settles_is_taken_as_it_is_after_a_while(
    world, npu, monkeypatch
):
    monkeypatch.setattr(sleep_manager, "_NPU_MEMORY_WAIT_SECONDS", 0.5, False)
    npu.freeing = [600 + 100 * (i % 2) for i in range(100)]
    assert ask(world, "SLEEP").outcome == "asleep"


@pytest.mark.parametrize(
    "finished, takes, outcome",
    [
        ({}, 100, "asleep"),
        # Its client went away before the answer.
        ({"abort": 1, "stop": 0}, 100, "asleep"),
        # It hangs.
        ({}, 200, "failed"),
    ],
)
def test_the_first_answer_of_an_engine_may_take_long_on_ascend(
    world, npu, finished, takes, outcome
):
    """It builds its graphs then."""
    world.engine.finished = finished
    world.engine.takes = lambda: 0.13 if world.engine.served else takes
    assert ask(world, "SLEEP").outcome == outcome


@pytest.mark.parametrize("kind, finished", [("cann", {"length": 1}), ("cuda", {})])
def test_every_other_answer_has_to_come_soon(world, npu, kind, finished):
    world.instance.gpu_type, world.engine.finished = kind, finished
    world.engine.takes = lambda: 25
    result = ask(world, "SLEEP")
    assert (result.outcome, result.detail) == ("failed", "probe: ReadTimeout")


def test_a_change_waits_for_nothing_where_memory_is_free_at_once(world, monkeypatch):
    def wait(seconds):
        assert not seconds, f"waited {seconds} s"

    monkeypatch.setattr(sleep_manager.time, "sleep", wait)
    assert ask(world, "SLEEP").outcome == "asleep"


def test_no_engine_sleeps_on_an_npu_without_holding_anything(world, npu):
    """What was measured of another one may be too much."""
    npu.others = 700
    world.others[4] = _sleeper(4, 5245 * 1024**2)
    held = ask(world, "SLEEP").residual_vram_bytes
    assert held == (3440 + 700 + 700 - 3397) * 1024**2 // 2


@pytest.mark.parametrize("room, outcome", [(100, "awake"), (-100, "no_room")])
def test_memory_of_the_driver_is_no_room_to_wake(world, npu, room, outcome):
    assert ask(world, "SLEEP").outcome == "asleep"
    residual = world.instance.sleep_status.residual_vram_bytes // 1024**2
    missing = 6553 - residual
    npu.others = 65536 - 3440 - npu.asleep - missing - room
    assert ask(world, "WAKE").outcome == outcome


def test_memory_of_drivers_is_taken_off_each_gpu(monkeypatch):
    def gpu(index, used, vendor="ascend"):
        return SimpleNamespace(
            index=index,
            uuid=f"GPU-{index}",
            memory=65536,
            memory_used=used,
            manufacturer=ManufacturerEnum(vendor),
        )

    found = [gpu(0, 5000), gpu(1, 3390), gpu(2, 3440, "nvidia"), gpu(3, None)]
    monkeypatch.setattr(runtime, "detect_devices", lambda fast=True: found)
    used = engine_sleep.gpu_memory_used
    assert used([0]) == 1603 * 1024**2
    assert used([1]) == 0, "never less than nothing"
    assert used([0, 1]) == 1603 * 1024**2
    assert used([2]) == 3440 * 1024**2
    assert used([0, 3]) is None and used([7]) is None and used([]) is None


def test_a_request_that_comes_late_is_refused_before_the_engine_sees_it(world):
    """From before the engine proves to be idle until it has proven intact."""
    late = []

    def stray():
        late.append(world.container.stray())

    world.engine.before_metrics = stray
    assert ask(world, "SLEEP").outcome == "asleep"
    stray()

    def during_the_question():
        # Not for the stray request itself, were it let through.
        world.engine.before_probe = lambda: None
        stray()

    world.engine.before_probe = during_the_question
    assert ask(world, "WAKE").outcome == "awake"
    assert len(late) >= 4 and set(late) == {503}
    # Two questions from the Worker, and nothing else.
    assert [r["prompt"] for r in world.engine.served] == [
        engine_sleep._PROBE_PROMPT
    ] * 2
    assert not world.engine.crashed


@pytest.mark.parametrize(
    "problem, detail",
    [
        ({"fails": "sleep"}, "out of memory"),
        ({"fails": "hang"}, "TimeoutError"),
        ({"stuck_requests": 1}, "still has requests"),
        ({"metrics": False}, "does not tell"),
        ({"keeps_memory": True}, "still holds"),
        ({"healthy_but_dead": True}, "answered 500"),
    ],
)
def test_whatever_goes_wrong_ends_the_container(world, problem, detail):
    for name, value in problem.items():
        setattr(world.engine, name, value)
    result = ask(world, "SLEEP")
    assert result.outcome == "failed" and detail in result.detail
    assert world.deleted == ["m-3"]


def _withdraw(world):
    world.instance.state = ModelInstanceStateEnum.RUNNING
    world.instance.draining_since = datetime.now(timezone.utc)


def _hold(world, restart_count=0):
    result = world.manager.change_sleep(
        world.instance,
        ModelInstanceLifecycleRequest(
            action="HOLD", restart_count=restart_count, guarded=True
        ),
    )
    return result and result.outcome


def test_a_withdrawn_engine_finishes_what_it_has_and_takes_nothing_new(world):
    """What it let in counts from before the engine itself knows of it."""
    _withdraw(world)
    seen = []

    def while_it_answers():
        world.engine.before_probe = lambda: None
        # The engine's own metrics still show nothing.
        seen.append((_hold(world), world.container.stray()))

    world.engine.before_probe = while_it_answers
    assert world.container.stray() == 200, "a request that runs is not cut off"
    assert seen == [("busy", 503)]
    world.engine.stuck_requests = 1
    assert _hold(world) == "busy", "its client went away, the engine goes on"
    world.engine.stuck_requests = 0
    assert _hold(world) == "quiet"
    assert world.container.stray() == 503

    world.instance.state = ModelInstanceStateEnum.SLEEPING
    world.instance.draining_since = None
    assert ask(world, "SLEEP").outcome == "asleep"
    assert world.container.stray() == 503
    assert ask(world, "WAKE").outcome == "awake"
    assert world.container.stray() == 200


def test_an_engine_that_does_not_confirm_is_left_alone(world, monkeypatch):
    _withdraw(world)
    world.engine.metrics = False
    assert _hold(world) == "refused"
    monkeypatch.setattr(sleep_manager.registration, "read_worker_token", lambda _: None)
    assert _hold(world) == "refused"
    assert world.deleted == []


@pytest.mark.parametrize(
    "change",
    [
        {"draining_since": None},
        {"restart_count": 1},
        {"state": ModelInstanceStateEnum.SLEEPING},
        {"worker_id": 2},
    ],
)
def test_only_a_withdrawn_engine_is_held(world, change):
    _withdraw(world)
    for name, value in change.items():
        setattr(world.instance, name, value)
    assert _hold(world) is None
    assert world.container.stray() == 200
    assert not world.manager._held_to_drain


def _tell(world):
    """The news of the replica as the Server has it now."""
    before = set(threading.enumerate())
    world.manager._handle_model_instance_event(
        Event(
            type=EventType.UPDATED,
            data={
                **world.instance.model_dump(mode="json"),
                "source": "huggingface",
                "huggingface_repo_id": "org/m",
            },
            id=world.instance.id,
        )
    )
    for thread in set(threading.enumerate()) - before:
        while thread.ident is None:
            time.sleep(0.001)
        thread.join(10)


def test_a_replica_that_is_wanted_back_serves_at_once(world):
    world.manager._error_model_instances = {}
    world.manager._pending_model_instance_errors = {}
    _withdraw(world)
    assert _hold(world) == "quiet"
    _tell(world)
    assert world.container.stray() == 503, "it is still being withdrawn"
    world.instance.draining_since = None
    _tell(world)
    assert world.container.stray() == 200
    assert not world.manager._held_to_drain


@pytest.fixture
def checked(world, monkeypatch):
    """The inference check of the replica, which is due every second."""
    manager = world.manager
    manager._model_instance_by_instance_id = {3: world.instance}
    model = new_model(1, "m", huggingface_repo_id="org/m")
    model.env = {
        "GPUSTACK_MODEL_INFERENCE_HEALTH_CHECK_ENABLED": "true",
        "GPUSTACK_MODEL_INFERENCE_HEALTH_CHECK_INTERVAL": "1",
    }
    manager._get_model = lambda _: model
    manager._last_successful_inference = {}
    manager._rank_health_last_dispatch = {}
    manager._is_provisioning = lambda _: False
    manager._probe_running_instance = MagicMock(return_value=True)
    now = [1000.0]
    monkeypatch.setattr(sleep_manager.time, "monotonic", lambda: now[0])
    checks = manager._probe_running_instance

    def check(after=0):
        now[0] += after
        manager._last_health_check_time.clear()
        manager.sync_model_instances_inference_health()
        asked = checks.call_count
        checks.reset_mock()
        return asked

    return check


def test_a_held_engine_is_not_taken_for_a_sick_one(world, checked):
    _withdraw(world)
    assert _hold(world) == "quiet"
    assert checked() == 0
    assert checked(after=engine_sleep.DRAIN_LEASE_SECONDS + 1) == 1


def test_an_engine_that_was_not_released_is_checked_again(world, checked, monkeypatch):
    """The hold ends by itself, and with it the reason to leave it alone."""
    world.manager._error_model_instances = {}
    world.manager._pending_model_instance_errors = {}
    _withdraw(world)
    assert _hold(world) == "quiet"
    monkeypatch.setattr(
        EngineSleepControl, "release", MagicMock(side_effect=EngineSleepError("no"))
    )
    world.instance.draining_since = None
    _tell(world)
    assert checked() == 0, "it still refuses requests"
    assert checked(after=engine_sleep.DRAIN_LEASE_SECONDS + 1) == 1


@pytest.mark.parametrize(
    "error, asked",
    [
        (EngineSleepError("engine answered 500"), 1),
        # Nobody knows whether it closed.
        (EngineSilentError("ReadTimeout"), 0),
    ],
)
def test_an_engine_that_was_not_held_is_checked(
    world, checked, monkeypatch, error, asked
):
    _withdraw(world)
    monkeypatch.setattr(EngineSleepControl, "hold", MagicMock(side_effect=error))
    assert _hold(world) == "refused"
    assert checked() == asked
    assert checked(after=engine_sleep.DRAIN_LEASE_SECONDS + 1) == 1


def test_a_hold_that_is_not_renewed_goes_on_until_its_end(world, checked, monkeypatch):
    _withdraw(world)
    assert _hold(world) == "quiet"
    monkeypatch.setattr(
        EngineSleepControl, "hold", MagicMock(side_effect=EngineSleepError("no"))
    )
    assert _hold(world) == "refused"
    assert checked() == 0


def test_a_check_that_meets_a_hold_does_not_count(world, checked):
    """It was asked just before the engine closed."""
    _withdraw(world)

    def held_meanwhile(*_, **__):
        _hold(world)
        return False

    world.manager._probe_running_instance.side_effect = held_meanwhile
    assert checked() == 1
    assert world.manager._inference_health_check_failures == {}


@pytest.mark.parametrize(
    "error, silent",
    [
        (engine_sleep.requests.ReadTimeout(), True),
        (engine_sleep.requests.ConnectionError(), True),
        (engine_sleep.requests.ConnectTimeout(), False),
    ],
)
def test_a_request_that_was_sent_may_have_been_carried_out(
    world, monkeypatch, error, silent
):
    def fail(*_, **__):
        raise error

    monkeypatch.setattr(engine_sleep.requests, "Session", lambda: _session_that(fail))
    with pytest.raises(EngineSleepError) as raised:
        world.manager._sleep_control(world.instance).hold()
    assert isinstance(raised.value, EngineSilentError) is silent


def _session_that(request):
    session = MagicMock()
    session.__enter__.return_value.request = request
    return session


def test_without_host_memory_for_its_weights_it_stops(world):
    """They are not read from disk again: others may wait for that."""
    world.host_memory = False
    result = ask(world, "SLEEP")
    assert (result.outcome, result.detail) == ("failed", "not enough host memory")
    assert world.deleted == ["m-3"] and not world.engine.asleep


@pytest.mark.parametrize(
    "problem, detail, code",
    [
        ({"garbled": True}, "differently", "answers_change_after_waking"),
        # These say nothing about its answers.
        ({"healthy_but_dead": True}, "answered 500", None),
        ({"fails": "wake"}, "out of memory", None),
        ({"fails": "hang"}, "TimeoutError", None),
    ],
)
def test_an_engine_that_only_calls_itself_healthy_never_serves(
    world, problem, detail, code
):
    ask(world, "SLEEP")
    for name, value in problem.items():
        setattr(world.engine, name, value)
    result = ask(world, "WAKE")
    assert (result.outcome, result.code) == ("failed", code)
    assert detail in result.detail
    assert world.deleted == ["m-3"]
    # Not even while its container is still going.
    assert world.container.stray() == 503


@pytest.mark.parametrize("change, action", [("wake", "WAKE"), ("sleep", "SLEEP")])
def test_a_restarted_worker_gives_the_gpu_back_soon(world, monkeypatch, change, action):
    """The change the Worker before it asked for hangs."""
    ask(world, "SLEEP")
    world.container.middleware._changing = change
    monkeypatch.setattr(engine_sleep, "_POLL_SECONDS", 0.01)
    for name in ("GUARDED_SLEEP_TIMEOUT_SECONDS", "GUARDED_WAKE_TIMEOUT_SECONDS"):
        monkeypatch.setattr(engine_sleep, name, 0.05)
    result = ask(world, action)
    assert (result.outcome, result.detail) == (
        "failed",
        f"an earlier {change} does not end",
    )
    assert world.deleted == ["m-3"]
    assert not any(lock.locked() for lock in world.manager._gpu_locks.values())


def test_it_does_not_wake_onto_a_gpu_that_is_in_use(world):
    ask(world, "SLEEP")
    world.others_use = 20 * GiB
    result = ask(world, "WAKE")
    assert result.outcome == "no_room" and "MiB free" in result.detail
    assert world.engine.asleep, "it must not have been asked to"
    assert world.deleted == [], "it can be asked again"
    world.others_use = 0
    assert ask(world, "WAKE").outcome == "awake"


def test_it_does_not_wake_on_another_gpu(world, monkeypatch):
    """Waiting would not change that."""
    ask(world, "SLEEP")
    monkeypatch.setattr(
        gpu_memory,
        "read_gpu_memory",
        lambda: {0: gpu_memory.GPUMemory("GPU-b", CARD, CARD)},
    )
    assert ask(world, "WAKE").outcome == "failed"
    assert world.deleted == ["m-3"]


def test_each_adapter_answers_as_before_or_the_engine_stops(world):
    world.engine.adapters = {"a": -0.7, "b": -0.3}
    assert ask(world, "SLEEP").outcome == "asleep"
    assert ask(world, "WAKE").outcome == "awake"
    assert [r["model"] for r in world.engine.served] == ["m", "a", "b"] * 2
    assert ask(world, "SLEEP").outcome == "asleep"
    # Its answer is now that of the model alone, a little off from its own.
    world.engine.lost = {"b"}
    result = ask(world, "WAKE")
    assert (result.outcome, result.code) == ("failed", "answers_change_after_waking")
    assert "differently" in result.detail
    assert world.container.stray() == 503


def test_an_adapter_that_answers_like_the_model_keeps_it_from_sleeping(world):
    world.engine.adapters = {"a": -0.7, "b": -0.11}
    result = ask(world, "SLEEP")
    assert (result.outcome, result.code) == ("failed", "adapters_look_like_base")
    assert result.detail.endswith(": b")
    assert not world.engine.asleep


def test_sglang_is_asked_for_an_adapter_by_both_names(world):
    """It takes the adapter's name alone for one of the model."""
    world.engine.adapters = {"a": -0.7}
    world.engine.names = lambda name: name.partition(":")[2] or "m"
    world.manager._refresh_model = lambda _: new_model(
        1, "m", huggingface_repo_id="org/m", backend="SGLang"
    )
    assert ask(world, "SLEEP").outcome == "asleep"
    assert [r["model"] for r in world.engine.served] == ["m", "m:a"]


def test_all_adapters_together_get_no_more_time_than_one_answer(world, monkeypatch):
    world.engine.adapters = {"a": -0.7, "b": -0.3}
    monkeypatch.setattr(engine_sleep, "_GUARDED_PROBE_TIMEOUT_SECONDS", 0.05)
    world.engine.before_probe = lambda: time.sleep(0.06)
    result = ask(world, "SLEEP")
    assert result.outcome == "failed" and "in time" in result.detail


def test_what_each_of_several_sleepers_holds_is_told_apart(world):
    world.others.update({8: _sleeper(8, 2 * GiB), 9: _sleeper(9, 1 * GiB)})
    world.others_use = 3 * GiB
    assert ask(world, "SLEEP").residual_vram_bytes == RESIDUAL


def test_asking_again_changes_nothing(world):
    first = ask(world, "SLEEP")
    asked = len(world.engine.served)
    assert ask(world, "SLEEP") == first
    assert len(world.engine.served) == asked


@pytest.mark.parametrize(
    "status, confirmed",
    [
        ((SleepPhaseEnum.ASLEEP, SleepReasonEnum.POOL), True),
        ((SleepPhaseEnum.WAKING, SleepReasonEnum.POOL), False),
        ((SleepPhaseEnum.ASLEEP, SleepReasonEnum.WARM_CACHE), False),
        (None, False),
    ],
)
def test_a_sleeper_is_gone_although_another_uses_its_gpu(world, status, confirmed):
    """Everyone else has to give back what it claimed first."""
    world.others_use = 40 * GiB
    if status:
        phase, reason = status
        world.instance.sleep_status = ModelInstanceSleepStatus(
            phase=phase, reason=reason, residual_vram_bytes=RESIDUAL
        )
    assert world.manager._gpu_memory_returned(world.instance) is confirmed


@pytest.fixture
def host(world, monkeypatch):
    """A host with room for one copy of the weights, and vLLM 0.34.0."""
    monkeypatch.setattr(
        sleep_control.importlib.metadata, "version", lambda name: "0.34.0"
    )
    host = SimpleNamespace(free=28 * GiB)
    monkeypatch.setattr(
        sleep_manager, "has_host_memory_for", lambda size: host.free >= size
    )
    fall_asleep, taken = world.engine.sleep, []

    async def sleep(level=1, mode="abort"):
        await fall_asleep(level, mode)
        if not taken:
            taken.append(28 * GiB)
            host.free -= taken[0]

    monkeypatch.setattr(world.engine, "sleep", sleep)
    return host


def test_an_engine_sleeps_again_in_the_memory_it_kept(world, host):
    for _ in range(3):
        result = ask(world, "SLEEP")
        assert (result.outcome, result.locked_ram_bytes) == ("asleep", 28 * GiB)
        assert ask(world, "WAKE").outcome == "awake"
    assert (host.free, world.deleted) == (0, [])


def test_the_copy_of_an_awake_engine_is_not_free_for_another(world, host):
    assert ask(world, "SLEEP").outcome == "asleep"
    assert ask(world, "WAKE").outcome == "awake"

    # Another engine, or this one started anew: nothing of it is there yet.
    world.container.middleware = SleepControlMiddleware(world.engine)
    result = ask(world, "SLEEP")

    assert (result.outcome, result.detail) == ("failed", "not enough host memory")
    assert world.deleted == ["m-3"]


@pytest.fixture
def cluster(world, monkeypatch):
    """The engine runs in a Pod, which may use 40 GiB and leaves within a second."""
    pod = SimpleNamespace(limit=40 * GiB, used=2 * GiB, asked=[], leaves_after=1.0)
    now = SimpleNamespace(seconds=100.0)

    def delete(name, grace_period_seconds=None):
        world.deleted.append(name)
        pod.asked.append((now.seconds, grace_period_seconds))

    def get(_):
        if pod.asked and now.seconds == pod.asked[0][0]:
            raise RuntimeError("the cluster does not answer")
        if pod.asked and now.seconds - pod.asked[0][0] >= pod.leaves_after:
            return None
        return SimpleNamespace(state=sleep_manager.WorkloadStatusStateEnum.RUNNING)

    def sleep(seconds):
        now.seconds += seconds

    clock = SimpleNamespace(monotonic=lambda: now.seconds, sleep=sleep)
    monkeypatch.setattr(sleep_manager.eviction, "applies", lambda: True)
    monkeypatch.setattr(sleep_manager, "time", clock)
    monkeypatch.setattr(sleep_manager, "delete_workload", delete)
    monkeypatch.setattr(sleep_manager, "get_workload", get)
    monkeypatch.setattr(
        sleep_control, "_container_memory", lambda: (pod.limit, pod.used)
    )
    pod.now = now
    return pod


@pytest.mark.parametrize(
    "pod, host, code, detail",
    [
        ({}, True, None, None),
        ({"limit": None, "used": 90 * GiB}, True, None, None),
        ({"used": 9 * GiB}, True, POOL_OBSTACLE_POD_MEMORY, "its Pod is too low"),
        ({}, False, None, "not enough host memory"),
    ],
)
def test_both_the_pod_and_its_host_need_room(world, cluster, pod, host, code, detail):
    world.host_memory = host
    for name, value in pod.items():
        setattr(cluster, name, value)
    result = ask(world, "SLEEP")
    assert result.outcome == ("failed" if detail else "asleep")
    assert result.code == code and (detail or "") in (result.detail or "")
    assert world.engine.asleep is (detail is None)
    assert world.deleted == (["m-3"] if detail else [])


def test_a_pod_whose_limit_is_unknown_stops(world, cluster, monkeypatch):
    monkeypatch.setattr(sleep_control, "_container_memory", _unreadable)
    result = ask(world, "SLEEP")
    assert (result.outcome, result.code) == ("failed", POOL_OBSTACLE_POD_MEMORY_UNKNOWN)
    assert world.deleted == ["m-3"] and not world.engine.asleep


def test_weights_of_unknown_size_say_nothing_about_the_pod(world, cluster, monkeypatch):
    """What a Pod does not allow is remembered for the whole deployment."""
    monkeypatch.setattr(sleep_manager, "weights_size", lambda _: 0)
    world.host_memory = False
    result = ask(world, "SLEEP")
    assert (result.outcome, result.code) == ("failed", None)
    assert result.detail == "not enough host memory"


def test_a_copy_that_was_kept_is_not_counted_twice(world, cluster, monkeypatch):
    monkeypatch.setattr(
        sleep_control.importlib.metadata, "version", lambda name: "0.34.0"
    )
    assert ask(world, "SLEEP").outcome == "asleep"
    cluster.used += 28 * GiB
    assert ask(world, "WAKE").outcome == "awake"
    assert ask(world, "SLEEP").outcome == "asleep"
    assert ask(world, "WAKE").outcome == "awake"
    # Now the engine itself takes what has to stay free.
    cluster.used = 37 * GiB
    assert ask(world, "SLEEP").code == POOL_OBSTACLE_POD_MEMORY


@pytest.mark.parametrize("leaves_after, waited", [(1, 1), (7, 7), (1000, 20)])
@pytest.mark.parametrize("action", ["SLEEP", "WAKE"])
def test_the_pod_of_a_failed_engine_leaves_soon(
    world, cluster, action, leaves_after, waited
):
    if action == "WAKE":
        ask(world, "SLEEP")
    world.engine.fails = action.lower()
    cluster.leaves_after = leaves_after
    # Not more than that: it says nothing about whether the Pod is gone.
    assert ask(world, action).outcome == "failed"
    ((asked, grace),) = cluster.asked
    assert (grace, cluster.now.seconds - asked) == (5, waited)
