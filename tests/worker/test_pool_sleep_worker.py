"""Freeing the GPU of a resource pool by sleep, as its Worker does.

The Worker talks to a fake engine through its native HTTP paths.
"""

import asyncio
import json
import math
import threading
import time
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock
from urllib.parse import parse_qs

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
from gpustack.utils.engine_sleep import (
    POOL_OBSTACLE_POD_MEMORY,
    POOL_OBSTACLE_POD_MEMORY_UNKNOWN,
)
from gpustack.worker import engine_sleep, gpu_memory, serve_manager, sleep_manager
from gpustack.worker.engine_sleep import EngineSleepControl, sleep_record_path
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
        path = scope["path"]
        if path == "/is_sleeping":
            body = json.dumps({"is_sleeping": self.asleep}).encode()
        elif path in (
            "/sleep",
            "/release_memory_occupation",
            "/wake_up",
            "/resume_memory_occupation",
        ):
            operation = (
                self.sleep
                if path in ("/sleep", "/release_memory_occupation")
                else self.wake_up
            )
            options = parse_qs(scope["query_string"].decode())
            try:
                await asyncio.wait_for(
                    operation(
                        **(
                            {
                                "level": int(options["level"][0]),
                                "mode": options["mode"][0],
                            }
                            if path == "/sleep"
                            else {}
                        )
                    ),
                    0.1,
                )
            except asyncio.TimeoutError:
                raise engine_sleep.requests.ReadTimeout() from None
            except RuntimeError:
                status = 500
        elif path == "/metrics":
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
    """The native HTTP listener of the test engine."""

    def __init__(self, engine):
        self.engine = engine

    def call(self, method, path, body=None, headers=None, params=None):
        async def ask():
            transport = httpx.ASGITransport(app=self.engine)
            async with httpx.AsyncClient(transport=transport) as client:
                return await client.request(
                    method,
                    f"http://engine{path}",
                    json=body,
                    headers=headers,
                    params=params,
                )

        result = []

        # Also from within a request that the engine is just answering.
        def run():
            try:
                result.append(asyncio.run(ask()))
            except Exception as e:
                result.append(e)

        thread = threading.Thread(target=run)
        thread.start()
        thread.join()
        if isinstance(result[0], Exception):
            raise result[0]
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

            def request(self, method, url, headers=None, json=None, params=None, **_):
                path = "/" + url.split("/", 3)[3]
                return container.call(method, path, json, headers, params)

            def get(self, url, **kwargs):
                return self.request("GET", url, **kwargs)

            def post(self, url, timeout=None, **kwargs):
                if timeout is not None and timeout < container.engine.takes():
                    raise engine_sleep.requests.ReadTimeout()
                return self.request("POST", url, **kwargs)

        return Session()


@pytest.fixture
def world(monkeypatch, tmp_path):
    engine = Engine()
    container = Container(engine)
    instance = new_model_instance(
        3, "m-3", 1, worker_id=1, state=ModelInstanceStateEnum.SLEEPING, gpu_indexes=[0]
    )
    instance.model_name = "m"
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
    manager._memory_waits = {}
    manager._model_instance_by_instance_id = others
    manager._last_health_check_time = {}
    manager._inference_health_check_failures = {}
    manager._stop_container_log_persistence = MagicMock()
    manager._refresh_model = lambda _: new_model(
        1, "m", huggingface_repo_id="org/m", backend="vLLM"
    )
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
    monkeypatch.setattr(engine_sleep, "_QUIET_TIMEOUT_SECONDS", 1)
    monkeypatch.setattr(sleep_manager, "_GPU_MEMORY_WAIT_SECONDS", 0)
    monkeypatch.setattr(sleep_manager, "GUARDED_SLEEP_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr(sleep_manager, "GUARDED_WAKE_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr(
        sleep_manager,
        "get_workload",
        lambda _: SimpleNamespace(state=sleep_manager.WorkloadStatusStateEnum.RUNNING),
    )
    monkeypatch.setattr(sleep_manager, "delete_workload", world.deleted.append)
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
        current_level=status.current_level if status else None,
    )
    result = world.manager.change_sleep(
        world.instance, ModelInstanceLifecycleRequest(action=action, guarded=True)
    )
    if result.outcome == "asleep":
        world.instance.sleep_status.residual_vram_bytes = result.residual_vram_bytes
        world.instance.sleep_status.current_level = result.sleep_level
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


@pytest.mark.parametrize(
    "problem, detail",
    [
        ({"fails": "sleep"}, "answered HTTP 500"),
        ({"fails": "hang"}, "ReadTimeout"),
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


def test_worker_skips_sleeping_and_withdrawn_instances(world, checked):
    assert checked() == 0
    _withdraw(world)
    assert checked() == 0
    world.instance.draining_since = None
    assert checked(after=1) == 1


def test_an_engine_whose_memory_is_not_on_record_does_not_sleep(world):
    world.instance.computed_resource_claim = None
    result = ask(world, "SLEEP")
    assert result.outcome == "failed" and "not on record" in result.detail
    assert not world.engine.asleep and not world.engine.crashed


@pytest.mark.parametrize(
    "available, host_memory, outcome, code",
    [
        (28 * GiB, True, "asleep", None),
        (2 * GiB, True, "failed", POOL_OBSTACLE_POD_MEMORY),
        (math.inf, True, "asleep", None),
        (math.inf, False, "failed", None),
        (None, True, "failed", POOL_OBSTACLE_POD_MEMORY_UNKNOWN),
    ],
)
def test_kubernetes_checks_the_engine_pod_before_guarded_sleep(
    world, monkeypatch, available, host_memory, outcome, code
):
    workload = SimpleNamespace(state=sleep_manager.WorkloadStatusStateEnum.RUNNING)
    monkeypatch.setattr(sleep_manager, "get_workload", lambda _: workload)
    monkeypatch.setattr(sleep_manager.eviction, "applies", lambda: True)
    monkeypatch.setattr(sleep_manager, "_remove_failed_engine", world.deleted.append)
    reader = (
        MagicMock(side_effect=FileNotFoundError("memory.max"))
        if available is None
        else MagicMock(return_value=available)
    )
    monkeypatch.setattr(sleep_manager.pod_memory, "available_pod_memory", reader)
    world.host_memory = host_memory

    result = ask(world, "SLEEP")
    assert (result.outcome, result.code) == (outcome, code)
    assert world.engine.asleep is (outcome == "asleep")
    assert world.deleted == ([world.instance.name] if outcome == "failed" else [])
    assert not world.manager._host_memory_promised
    if host_memory:
        reader.assert_called_once_with(workload)
    else:
        reader.assert_not_called()


def test_kubernetes_does_not_need_extra_memory_for_a_sleep_retry(world, monkeypatch):
    assert ask(world, "SLEEP").outcome == "asleep"
    monkeypatch.setattr(sleep_manager.eviction, "applies", lambda: True)
    reader = MagicMock(side_effect=FileNotFoundError("memory.max"))
    monkeypatch.setattr(sleep_manager.pod_memory, "available_pod_memory", reader)
    assert ask(world, "SLEEP").outcome == "asleep"
    reader.assert_not_called()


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
        ({"fails": "wake"}, "answered HTTP 500", None),
        ({"fails": "hang"}, "ReadTimeout", None),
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


@pytest.mark.parametrize("change, action", [("wake", "WAKE"), ("sleep", "SLEEP")])
def test_a_restarted_worker_gives_the_gpu_back_soon(world, change, action):
    """An interrupted mutation is never sent to the engine again."""
    ask(world, "SLEEP")
    control = EngineSleepControl(
        world.instance,
        world.manager._refresh_model(world.instance),
        sleep_record_path(world.manager._config.data_dir, world.instance.id),
    )
    control._save(1, None, changing=True)
    result = ask(world, action)
    assert result.outcome == "failed" and "without confirmation" in result.detail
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


def test_multi_gpu_wake_requires_room_on_each_gpu(world, monkeypatch):
    world.instance.gpu_indexes = [0, 1]
    world.instance.computed_resource_claim = ComputedResourceClaim(
        vram={0: CLAIM, 1: CLAIM},
        gpu_uuids={0: "GPU-a", 1: "GPU-b"},
        pool_sleep=True,
    )
    monkeypatch.setattr(
        sleep_manager,
        "gpu_memory_used",
        lambda _: 2 * (RESIDUAL if world.engine.asleep else CLAIM),
    )
    assert ask(world, "SLEEP").residual_vram_bytes == 2 * RESIDUAL
    # Having 2 GiB left across the GPUs doesn't prove that GPU 1 holds any of it.
    free = {0: CLAIM, 1: CLAIM - RESIDUAL}
    monkeypatch.setattr(
        gpu_memory,
        "read_gpu_memory",
        lambda: {
            0: gpu_memory.GPUMemory("GPU-a", CARD, free[0]),
            1: gpu_memory.GPUMemory("GPU-b", CARD, free[1]),
        },
    )

    result = ask(world, "WAKE")

    assert result.outcome == "no_room" and "GPU 1" in result.detail
    assert world.engine.asleep and not world.deleted
    free[1] = CLAIM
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
        1,
        "m",
        huggingface_repo_id="org/m",
        backend="SGLang",
        backend_version="0.5.12.post1",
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
    monkeypatch.setattr(
        sleep_manager.pod_memory, "available_pod_memory", lambda _: pod.limit - pod.used
    )
    monkeypatch.setattr(sleep_manager, "time", clock)
    monkeypatch.setattr(sleep_manager, "delete_workload", delete)
    monkeypatch.setattr(sleep_manager, "get_workload", get)
    pod.now = now
    return pod


def test_weights_of_unknown_size_say_nothing_about_the_pod(world, cluster, monkeypatch):
    """What a Pod does not allow is remembered for the whole deployment."""
    monkeypatch.setattr(sleep_manager, "weights_size", lambda _: 0)
    world.host_memory = False
    result = ask(world, "SLEEP")
    assert (result.outcome, result.code) == ("failed", None)
    assert result.detail == "cannot estimate host memory for the weights"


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


@pytest.mark.parametrize("known_residual", [None, RESIDUAL])
def test_a_retried_sleep_preserves_an_asleep_engine_beside_an_unmeasured_peer(
    world, known_residual
):
    # The engine's native Sleep finished before the Worker lost its reply.
    assert ask(world, "SLEEP").outcome == "asleep"
    world.instance.sleep_status.residual_vram_bytes = known_residual
    world.others[4] = _sleeper(4, None)
    world.others_use = 3 * GiB

    result = ask(world, "SLEEP")

    assert result.outcome == "asleep"
    # Without a measurement of its share, retain the full reservation.
    assert result.residual_vram_bytes == known_residual
    assert world.engine.asleep and world.deleted == []
