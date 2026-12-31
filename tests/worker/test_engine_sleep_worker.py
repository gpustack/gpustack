"""Putting one engine to sleep and waking it, as its Worker does."""

import json
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from gpustack.schemas.models import (
    ComputedResourceClaim,
    ModelInstanceLifecycleRequest,
    ModelInstanceLifecycleResult,
    ModelInstanceSleepStatus,
    ModelInstanceStateEnum,
    SleepPhaseEnum,
)
from gpustack.worker import engine_sleep, serve_manager, sleep_manager
from gpustack.worker.engine_sleep import (
    has_host_memory_for,
    residual_vram,
    same_answer,
    weights_size,
)
from gpustack.worker.serve_manager import ServeManager
from tests.utils.model import new_model, new_model_instance

GiB = 1024**3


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
        self.backup_bytes = 0
        self.l2_problem = None
        self.calls = []

    def __call__(self, instance, model, checkpoint, **kwargs):
        return self

    def status(self):
        return {
            "level": self.level,
            "note": self.note,
            "only_level": self.only_level,
            "backup_bytes": self.backup_bytes,
        }

    def l2_obstacle(self):
        return self.l2_problem

    def probe(self, model):
        self.calls.append("probe")
        return list(self.answer) if self.answer else None

    def sleep(self, level, note, **kwargs):
        self.calls.append(("sleep", level))
        self.level, self.note = level, note
        return self.status()

    def wake(self, level, answer):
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


def test_a_late_wake_leaves_the_running_replica_available_to_its_local_proxy(manager):
    replica = manager.instance
    replica.state = ModelInstanceStateEnum.RUNNING
    replica.ports = [replica.port]
    manager._model_instance_by_instance_id[replica.id] = replica
    manager._clientset.model_instances.get_cached.return_value = replica
    endpoint = manager.get_instance_endpoint_by_model_instance_id(replica.id)
    assert endpoint is not None

    assert (
        manager.change_sleep(replica, ModelInstanceLifecycleRequest(action="WAKE"))
        is None
    )
    assert manager.get_instance_endpoint_by_model_instance_id(replica.id) == endpoint
    assert manager.control.calls == []


@pytest.mark.parametrize("action", ["SLEEP", "WAKE"])
def test_a_refused_lifecycle_request_restores_its_previous_local_fence(
    manager, monkeypatch, action
):
    replica = manager.instance
    previous = (replica.name, 1)
    manager._sleeping_locally = {replica.id: previous}
    refused = ModelInstanceLifecycleResult(outcome="refused")
    monkeypatch.setattr(manager, "_change_sleep", lambda *_: refused)

    assert (
        manager.change_sleep(replica, ModelInstanceLifecycleRequest(action=action))
        is refused
    )
    assert manager._sleeping_locally == {replica.id: previous}


class NativeHTTP:
    """Record the Worker requests and answer with the engine's native payloads."""

    def __init__(self, monkeypatch):
        self.calls = []
        self.answers = iter(())
        self.headers = []
        self.sglang_served_name = None
        monkeypatch.setattr(engine_sleep.requests, "Session", self.session)

    def session(self):
        session = MagicMock()
        session.__enter__.return_value.request.side_effect = self.request
        session.__enter__.return_value.get.side_effect = lambda url, **kw: self.request(
            'GET', url, **kw
        )
        return session

    def request(self, method, url, **kwargs):
        path = "/" + url.split("/", 3)[3]
        self.calls.append((method, path, kwargs.get("params"), kwargs.get("json")))
        assert kwargs["allow_redirects"] is False
        self.headers.append(kwargs.get("headers"))
        status, payload = next(self.answers)
        if self.sglang_served_name is not None:
            if path == "/update_weights_from_disk" and status == 200:
                self.sglang_served_name = kwargs["json"]["model_path"]
            elif path == "/v1/models" and status == 200:
                payload = {"data": [{"id": self.sglang_served_name}]}
        if isinstance(payload, Exception):
            raise payload
        response = engine_sleep.requests.Response()
        response.status_code = status
        response._content = json.dumps(payload).encode() if payload is not None else b""
        return response


def _native_control(
    path,
    backend="vLLM",
    flags=(),
    parameters=None,
    *,
    version=None,
    env=None,
    gpu_type=None,
    workload=None,
):
    instance = new_model_instance(1, "m-1", 1)
    instance.model_name = "m"
    instance.worker_ip, instance.port = "::1", 8000
    instance.injected_backend_parameters = list(flags)
    model = new_model(1, "m", huggingface_repo_id="org/m", backend=backend)
    model.backend_parameters = parameters
    model.backend_version = version or (
        "0.35.0" if backend == "vLLM" else "0.5.12.post1"
    )
    model.env = env
    instance.gpu_type = gpu_type
    return engine_sleep.EngineSleepControl(instance, model, path, workload=workload)


@pytest.mark.parametrize("backend", ["vLLM", "SGLang"])
@pytest.mark.parametrize(
    "flags,parameters",
    [
        ((), ["--served-model-name=custom-name"]),
        (("--served-model-name", "custom-name"), None),
    ],
)
def test_sleep_probes_keep_the_configured_serving_name(
    monkeypatch, tmp_path, backend, flags, parameters
):
    http = NativeHTTP(monkeypatch)
    configured = {"id": "custom-name"}
    other = {"id": "other"}
    adapter = {"id": "adapter", "parent": "custom-name"}
    http.answers = iter(
        [
            (200, {"data": [other, configured, adapter]}),
            (200, {"data": [configured, adapter, other]}),
            (200, {"data": [other, adapter]}),
            (200, {"data": []}),
        ]
    )
    path = tmp_path / "sleep.json"
    assert _native_control(path, backend, flags, parameters)._served() == (
        "custom-name",
        ["adapter"],
    )
    assert _native_control(path, backend, flags, parameters)._served() == (
        "custom-name",
        ["adapter"],
    )
    for _ in range(2):
        with pytest.raises(engine_sleep.EngineSleepError, match="configured name"):
            _native_control(path, backend, flags, parameters)._served()


@pytest.mark.parametrize(
    "version, device, supported",
    [
        ("0.10.0", "cuda", False),
        ("0.10.1", "cuda", False),
        ("0.10.2", "cuda", False),
        ("0.11.0", "cuda", True),
        ("0.23.0", "cann", False),
        ("0.35.0", "cann", True),
    ],
)
@pytest.mark.parametrize("requested", ["L1", "L2"])
def test_vllm_does_not_drop_weights_on_unsupported_accelerators_or_versions(
    manager, tmp_path, version, device, supported, requested
):
    control = _native_control(
        tmp_path / "native.json", version=version, gpu_type=device
    )
    manager.control.l2_obstacle = control.l2_obstacle
    manager.memory["fits"] = False
    result = _ask(manager, "SLEEP", requested)

    assert manager.control.level == (2 if supported else None)
    assert result.outcome == ("asleep" if supported else "refused")
    if not supported:
        assert "cannot reload discarded weights" in result.detail


@pytest.mark.parametrize("with_l2", [False, True])
def test_idle_l1_checks_the_kubernetes_pod_before_offloading(
    manager, monkeypatch, with_l2
):
    checked = []
    monkeypatch.setattr(sleep_manager.eviction, "applies", lambda: True)

    def available(workload):
        checked.append(workload.state)
        return 2 * GiB

    if not with_l2:
        manager.control.l2_problem = "engine cannot reload weights"
    monkeypatch.setattr(sleep_manager.pod_memory, "available_pod_memory", available)

    result = _ask(manager, "SLEEP")

    assert checked == [sleep_manager.WorkloadStatusStateEnum.RUNNING]
    assert manager.control.level == (2 if with_l2 else None)
    assert result.outcome == ("asleep" if with_l2 else "refused")
    if not with_l2:
        assert result.code == "pod_memory_limit"


def test_l1_can_reuse_the_weight_backup_already_counted_in_host_memory(manager):
    manager.memory["fits"] = False
    manager.control.backup_bytes = 4 * GiB

    result = _ask(manager, "SLEEP")

    assert result.sleep_level == "L1"
    assert result.locked_ram_bytes == 4 * GiB


@pytest.mark.parametrize("source", ["get_workload", "model"])
def test_unexpected_lifecycle_errors_stop_the_failed_engine(
    manager, monkeypatch, source
):
    broken = MagicMock(side_effect=RuntimeError("unavailable"))
    if source == "get_workload":
        monkeypatch.setattr(sleep_manager, "get_workload", broken)
    else:
        manager._refresh_model = broken

    result = _ask(manager, "SLEEP")

    assert result.outcome == "failed"
    assert "RuntimeError" in result.detail
    manager._stop_container_log_persistence.assert_called_once_with(manager.instance.id)
    assert manager.deleted == [manager.instance.name]


def test_an_engine_is_not_removed_without_an_authoritative_lifecycle_intent(manager):
    get = manager._clientset.model_instances.get
    get.side_effect = RuntimeError("server unavailable")

    result = _ask(manager, "SLEEP")

    assert result.outcome == "failed"
    assert manager.deleted == []
    manager._stop_container_log_persistence.assert_not_called()


def test_sglang_refuses_l2_before_releasing_weights_when_the_served_name_differs(
    monkeypatch, tmp_path
):
    http = NativeHTTP(monkeypatch)
    http.answers = iter([(200, {"model_path": "/container/m"})])
    control = _native_control(tmp_path / "sleep.json", "SGLang")

    with pytest.raises(
        engine_sleep.EngineSleepError, match="change the configured serving name"
    ):
        control.sleep(2, None)

    assert [item[1] for item in http.calls] == ["/model_info"]
    assert not (tmp_path / "sleep.json").exists()


def test_sglang_force_admin_sleep_does_not_send_a_mutating_request_without_a_key(
    monkeypatch, tmp_path
):
    http = NativeHTTP(monkeypatch)
    control = _native_control(
        tmp_path / "sleep.json",
        "SGLang",
        version="1.0.1",
        parameters=["--api-key normal-api"],
    )

    with pytest.raises(engine_sleep.EngineSleepError, match="administrator key"):
        control.sleep(1, None)

    assert http.calls == []


@pytest.mark.parametrize("ordinary", [None, "ordinary"])
def test_sglang_uses_the_credential_for_each_endpoint(monkeypatch, tmp_path, ordinary):
    http = NativeHTTP(monkeypatch)
    http.answers = iter(
        [
            (200, {"model_path": "m"}),
            (200, None),
            (200, None),
            (200, {"data": [{"id": "m"}]}),
            (200, None),
            (200, {"model_path": "m"}),
            (200, {"success": True}),
            (200, None),
            (200, None),
            (200, {"data": [{"id": "m"}]}),
        ]
    )
    control = _native_control(
        tmp_path / "sleep.json",
        "SGLang",
        version="1.0.1",
        parameters=[f"--api-key {ordinary}"] if ordinary else [],
        env={"SGLANG_ADMIN_API_KEY": "worker-admin"},
    )

    control.sleep(2, None)
    control.wake(2, None)

    for (_, path, _, _), headers in zip(http.calls, http.headers):
        expected = (
            ({"Authorization": f"Bearer {ordinary}"} if ordinary else {})
            if path in ("/model_info", "/v1/models")
            else {"Authorization": "Bearer worker-admin"}
        )
        assert headers == expected


@pytest.mark.parametrize("runtime", ["pod", "container"])
def test_sglang_sleep_uses_the_admin_key_inherited_by_the_running_engine(
    monkeypatch, tmp_path, runtime
):
    http = NativeHTTP(monkeypatch)
    http.answers = iter([(200, None), (200, None)])
    monkeypatch.setenv("SGLANG_ADMIN_API_KEY", "worker-key-after-launch")
    if runtime == "pod":
        workload = SimpleNamespace(
            _k_pod=SimpleNamespace(
                spec=SimpleNamespace(
                    containers=[
                        SimpleNamespace(
                            name="default",
                            env=[
                                SimpleNamespace(
                                    name="SGLANG_ADMIN_API_KEY", value="inherited-key"
                                )
                            ],
                        )
                    ]
                )
            )
        )
    else:
        workload = SimpleNamespace(
            executable=[SimpleNamespace(name="default", token="engine-container")],
            _d_containers=[
                SimpleNamespace(
                    id="engine-container",
                    attrs={"Config": {"Env": ["SGLANG_ADMIN_API_KEY=inherited-key"]}},
                )
            ],
        )
    control = _native_control(
        tmp_path / "sleep.json", "SGLang", version="1.0.1", workload=workload
    )

    control.sleep(1, None)

    assert http.headers == [{"Authorization": "Bearer inherited-key"}] * 2


def test_legacy_sglang_does_not_use_an_unsupported_admin_environment_key(
    monkeypatch, tmp_path
):
    http = NativeHTTP(monkeypatch)
    http.answers = iter([(200, None), (200, None)])
    control = _native_control(
        tmp_path / "sleep.json",
        "SGLang",
        version="0.5.12.post1",
        parameters=["--api-key ordinary"],
        env={"SGLANG_ADMIN_API_KEY": "unused"},
    )
    control.sleep(1, None)
    assert http.headers == [{"Authorization": "Bearer ordinary"}] * 2


@pytest.mark.parametrize("version, backed_up", [("0.33.0", False), ("0.34.0", True)])
def test_vllm_checkpoint_credits_a_backup_only_to_its_original_container_execution(
    monkeypatch, tmp_path, version, backed_up
):
    http = NativeHTTP(monkeypatch)
    http.answers = iter(
        [
            (200, None),
            (200, {"is_sleeping": True}),
            (200, None),
            (200, {"is_sleeping": False}),
            (200, {"is_sleeping": False}),
            (200, {"is_sleeping": False}),
        ]
    )
    path = tmp_path / "sleep.json"
    current = SimpleNamespace(
        container_statuses=[
            SimpleNamespace(name="default", container_id="containerd://initial")
        ]
    )
    workload = SimpleNamespace(_k_pod=SimpleNamespace(status=current))

    def control():
        return _native_control(
            path, version=version, gpu_type="cuda", workload=workload
        )

    control().sleep(1, None, weight_bytes=4 * GiB)
    control().wake(1, None)
    assert control().status()["backup_bytes"] == (4 * GiB if backed_up else 0)
    current.container_statuses[0].container_id = "containerd://new"
    assert control().status()["backup_bytes"] == 0


def test_vllm_native_level_two_sequence_and_recovery(monkeypatch, tmp_path):
    http = NativeHTTP(monkeypatch)
    path = tmp_path / "sleep.json"
    http.answers = iter(
        [
            (200, None),
            (200, {"is_sleeping": True}),
            (200, {"is_sleeping": True}),
            (200, None),
            (200, {"results": [None]}),
            (200, None),
            (200, None),
            (200, {"is_sleeping": False}),
        ]
    )
    _native_control(path).sleep(2, ["Paris", -0.1])
    restarted = _native_control(path)
    status = restarted.status()
    assert status["level"] == 2
    assert status["note"] == ["Paris", -0.1]
    restarted.wake(status["level"], status["note"])
    assert http.calls == [
        ("POST", "/sleep", {"level": 2, "mode": "wait"}, None),
        ("GET", "/is_sleeping", None, None),
        ("GET", "/is_sleeping", None, None),
        ("POST", "/wake_up", {"tags": "weights"}, None),
        ("POST", "/collective_rpc", None, {"method": "reload_weights"}),
        ("POST", "/wake_up", {"tags": "kv_cache"}, None),
        ("POST", "/reset_prefix_cache", None, None),
        ("GET", "/is_sleeping", None, None),
    ]


def test_vllm_retries_legacy_sleep_only_after_mode_validation_error(
    monkeypatch, tmp_path
):
    http = NativeHTTP(monkeypatch)
    http.answers = iter(
        [
            (422, {"detail": [{"loc": ["query", "mode"]}]}),
            (200, None),
            (200, {"is_sleeping": True}),
        ]
    )
    _native_control(tmp_path / "sleep.json").sleep(1, None)
    assert http.calls[:2] == [
        ("POST", "/sleep", {"level": 1, "mode": "wait"}, None),
        ("POST", "/sleep", {"level": 1}, None),
    ]


def test_native_timeout_does_not_repeat_a_mutation(monkeypatch, tmp_path):
    http = NativeHTTP(monkeypatch)
    path = tmp_path / "sleep.json"
    http.answers = iter([(None, engine_sleep.requests.ReadTimeout())])
    with pytest.raises(engine_sleep.EngineSleepError, match="ReadTimeout"):
        _native_control(path).sleep(1, None)
    with pytest.raises(engine_sleep.EngineSleepError, match="without confirmation"):
        _native_control(path).status()
    assert len(http.calls) == 1


@pytest.mark.parametrize("level", [1, 2])
def test_sglang_native_release_and_resume(monkeypatch, tmp_path, level):
    http = NativeHTTP(monkeypatch)
    path = tmp_path / "sleep.json"
    flags = ["--enable-memory-saver"]
    if level == 1:
        flags.append("--enable-weights-cpu-backup")
    else:
        flags.append("--served-model-name=/container/m")
        http.sglang_served_name = "/container/m"
    http.answers = iter(
        ([(200, {"model_path": "/container/m"})] if level == 2 else [])
        + [(200, None), (200, None)]
        + ([(200, {"data": [{"id": "m"}]})] if level == 2 else [])
        + [(200, None)]
        + (
            [(200, {"model_path": "/container/m"}), (200, {"success": True})]
            if level == 2
            else []
        )
        + [(200, None), (200, None)]
        + ([(200, {"data": [{"id": "m"}]})] if level == 2 else [])
    )
    control = _native_control(path, "SGLang", flags)
    assert control.status()["only_level"] == level
    control.sleep(level, None)
    restarted = _native_control(path, "SGLang", flags)
    assert restarted.status()["level"] == level
    restarted.wake(level, None)
    assert restarted.status()["level"] is None
    assert [call[1] for call in http.calls] == (
        (["/model_info"] if level == 2 else [])
        + ["/flush_cache", "/release_memory_occupation"]
        + (["/v1/models"] if level == 2 else [])
        + ["/resume_memory_occupation"]
        + (["/model_info", "/update_weights_from_disk"] if level == 2 else [])
        + ["/resume_memory_occupation", "/flush_cache"]
        + (["/v1/models"] if level == 2 else [])
    )
    assert (
        "POST",
        "/resume_memory_occupation",
        None,
        {"tags": ["weights", "cuda_graph"]},
    ) in http.calls
    assert (
        "POST",
        "/resume_memory_occupation",
        None,
        {"tags": ["kv_cache"]},
    ) in http.calls
    if level == 2:
        assert (
            "POST",
            "/update_weights_from_disk",
            None,
            {"model_path": "/container/m", "flush_cache": False},
        ) in http.calls


@pytest.mark.parametrize("level", ["L1", "L2"])
@pytest.mark.parametrize("indexes", [[1], [1, 2]])
def test_ascend_standard_sleep_waits_for_hbm_to_settle(
    manager, monkeypatch, level, indexes
):
    instance = manager.instance
    instance.gpu_type = "cann"
    instance.gpu_indexes = indexes
    instance.computed_resource_claim = ComputedResourceClaim(
        vram={index: 20 * GiB for index in indexes}
    )
    now = 0.0

    def sleep(seconds):
        nonlocal now
        now += seconds

    def read_hbm(gpu_indexes):
        assert gpu_indexes == indexes
        # The driver returns memory in steps after the native HTTP call.
        used = 20 if now < 0.3 else 10 if now < 0.7 else 1
        return used * GiB * len(indexes)

    monkeypatch.setattr(
        sleep_manager, "time", SimpleNamespace(monotonic=lambda: now, sleep=sleep)
    )
    monkeypatch.setattr(sleep_manager, "gpu_memory_used", read_hbm)
    result = _ask(manager, "SLEEP", level)
    assert result.outcome == "asleep"
    assert result.sleep_level == level
    assert result.residual_vram_bytes == GiB * len(indexes)
    assert now >= 0.7 + sleep_manager._NPU_MEMORY_STEADY_SECONDS
    assert _ask(manager, "WAKE", level).outcome == "awake"


@pytest.mark.parametrize(
    "kind, answered, extra",
    [("cann", False, 120), ("cann", True, 0), ("cuda", False, 0)],
)
def test_standard_probe_uses_slow_first_answer_budget(kind, answered, extra):
    instance = new_model_instance(1, "m-1", 1)
    instance.gpu_type = kind
    instance.worker_ip, instance.port = "192.0.2.1", 40000
    model = new_model(1, "m", huggingface_repo_id="org/m")
    control = engine_sleep.EngineSleepControl(instance, model, MagicMock())
    control._served = MagicMock(return_value=("m", []))
    control._ask = MagicMock()
    control.has_answered = MagicMock(return_value=answered)
    control.probe(model)
    control._ask.assert_called_once_with(
        model, "m", 1, engine_sleep._PROBE_TIMEOUT_SECONDS + extra
    )
    assert control.has_answered.called is (kind == "cann")


@pytest.mark.parametrize(
    "gpu_type, launched, retried",
    [
        ("cann", True, True),
        ("cann", False, False),
        ("cuda", True, False),
    ],
)
def test_standard_ascend_failed_sleep_launch_retries_once(
    manager, gpu_type, launched, retried
):
    instance = manager.instance
    instance.gpu_type = gpu_type
    instance.state = ModelInstanceStateEnum.INITIALIZING
    instance.computed_resource_claim = ComputedResourceClaim(vram={1: 20 * GiB})
    instance.injected_backend_parameters = ["--enable-sleep-mode"] if launched else []
    manager._first_with_sleep = {instance.id: 0}
    manager._report_model_instance = MagicMock()

    assert manager._start_without_sleep(instance) is retried
    if retried:
        update = manager._report_model_instance.call_args.kwargs
        assert update["computed_resource_claim"].native_sleep_disabled is True
        assert update["state"] == ModelInstanceStateEnum.SCHEDULED
        assert update["restart_count"] == 1
    else:
        manager._report_model_instance.assert_not_called()
    assert not manager._start_without_sleep(instance)
