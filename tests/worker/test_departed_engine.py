"""A GPU of a resource pool goes to a new engine only after the old one has ended,
also where the Server has forgotten the old one and the Worker has not yet."""

import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from gpustack.schemas.models import (
    GPU_MEMORY_NOT_RELEASED,
    ComputedResourceClaim,
    ModelInstanceLegacyStop,
    DistributedServers,
    ModelInstanceStateEnum as State,
    SourceEnum,
)
from gpustack.schemas.workers import WorkerStateEnum
from gpustack.worker import serve_manager, workload_cleaner
from gpustack.worker.serve_manager import ServeManager
from gpustack.worker.workload_cleaner import POOL_REPLICA_LABEL
from tests.utils.model import new_model, new_model_instance

UUID = "0f6b1c52-7a0e-4f5e-9d55-6a1f0e3a7c11"


def _replica(instance_id, gpu="GPU-a", state=State.SCHEDULED):
    replica = new_model_instance(
        instance_id, f"replica-{instance_id}", 1, worker_id=1, state=state
    )
    replica.source, replica.local_path = SourceEnum.LOCAL_PATH, "/m"
    replica.computed_resource_claim = ComputedResourceClaim(
        ram=0, vram={0: 1}, gpu_uuids={0: gpu}
    )
    return replica


class Runtime:
    """Containers that take a moment to end, and what happened to them in order."""

    def __init__(self):
        self.containers, self.events, self.seconds = {}, [], 0.0
        self.stubborn = False
        self.returns_at_once = False
        self.leaving = []

    def create(self, name, **labels):
        self.containers[name] = SimpleNamespace(name=name, labels=labels, state=None)

    def delete(self, name):
        if name not in self.containers:
            return
        if self.returns_at_once:
            if name not in self.leaving:
                self.leaving.append(name)
                threading.Timer(self.seconds, self.end, [name]).start()
            return
        time.sleep(self.seconds)
        if not self.stubborn:
            self.end(name)

    def end(self, name):
        del self.containers[name]
        self.events.append(f"ended {name}")

    def list(self):
        return list(self.containers.values())


@pytest.fixture
def world(tmp_path, monkeypatch):
    runtime, rows = Runtime(), {}
    client = MagicMock()
    client.model_instances.list.side_effect = lambda **_: SimpleNamespace(
        items=list(rows.values())
    )

    def get(id, use_cache=True):
        if id not in rows:
            raise serve_manager.NotFoundException("gone")
        return rows[id]

    client.model_instances.get.side_effect = get
    client.workers.get.return_value = SimpleNamespace(
        state=WorkerStateEnum.READY, unreachable=False
    )
    client.cache_service_instances.list.return_value = SimpleNamespace(items=[])
    client.models.get.return_value = new_model(1, "model", huggingface_repo_id="org/m")
    (tmp_path / "worker_uuid").write_text(UUID)
    manager = ServeManager(
        lambda: 1,
        lambda: client,
        SimpleNamespace(
            log_dir=str(tmp_path),
            data_dir=str(tmp_path),
            service_port_range="40000-40063",
            system_default_container_registry=None,
        ),
    )
    manager._inference_backend_manager = MagicMock()
    for name in (
        "_start_container_log_persistence",
        "_stop_container_log_persistence",
        "_update_model_instance",
    ):
        monkeypatch.setattr(manager, name, MagicMock())
    for module in (serve_manager, workload_cleaner):
        monkeypatch.setattr(module, "delete_workload", runtime.delete)
        monkeypatch.setattr(module, "list_workloads", runtime.list)
    monkeypatch.setattr(serve_manager, "get_workload", runtime.containers.get)
    monkeypatch.setattr(serve_manager.gpu_memory, "read_gpu_memory", lambda: None)
    monkeypatch.setattr(serve_manager.gpu_memory, "loading_obstacle", lambda _: None)
    monkeypatch.setattr(workload_cleaner, "get_legacy_uuid", lambda _: UUID)
    monkeypatch.setattr(serve_manager, "get_legacy_uuid", lambda _: UUID)
    monkeypatch.setattr(serve_manager.psutil, "process_iter", lambda *_, **__: [])

    def process(target, args):
        def start():
            runtime.events.append(f"started {args[0].name}")
            runtime.create(args[0].name, **{POOL_REPLICA_LABEL: f"{UUID}.{args[0].id}"})

        return MagicMock(start=start, pid=1, is_alive=lambda: False)

    monkeypatch.setattr(serve_manager.multiprocessing, "Process", process)
    return SimpleNamespace(manager=manager, runtime=runtime, rows=rows, client=client)


def _start(world, replica):
    world.rows[replica.id] = replica
    world.manager._start_model_instance(replica)


@pytest.mark.parametrize("is_reaped_meanwhile", [False, True])
def test_a_new_engine_waits_for_one_the_server_gave_up(world, is_reaped_meanwhile):
    old, new = _replica(1), _replica(2)
    _start(world, old)
    del world.rows[old.id]
    world.runtime.seconds = 0.3
    reaper = threading.Thread(target=world.manager.sync_model_instances_state)
    if is_reaped_meanwhile:
        reaper.start()
        time.sleep(0.1)
    _start(world, new)
    if is_reaped_meanwhile:
        reaper.join()
    assert world.runtime.events == [
        "started replica-1",
        "ended replica-1",
        "started replica-2",
    ]


@pytest.mark.parametrize("other", ["on another GPU", "still has its record"])
def test_a_new_engine_leaves_the_others_alone(world, other):
    """Replicas of a pool sleep on the GPU that another one of them uses."""
    first = _replica(1, gpu="GPU-b" if other == "on another GPU" else "GPU-a")
    _start(world, first)
    if other == "on another GPU":
        del world.rows[first.id]
    _start(world, _replica(2))
    assert world.runtime.events == ["started replica-1", "started replica-2"]


def test_a_new_engine_waits_for_one_of_an_earlier_run_of_the_worker(world):
    world.runtime.create("orphan", **{POOL_REPLICA_LABEL: f"{UUID}.1"})
    _start(world, _replica(2))
    assert world.runtime.events == ["ended orphan", "started replica-2"]


@pytest.mark.parametrize("old_is", ["tracked", "reaped", "of an earlier run"])
def test_a_new_engine_waits_where_a_stop_is_only_asked_for(world, old_is):
    """Kubernetes takes the order at once, and the Pod its grace period."""
    world.runtime.returns_at_once, world.runtime.seconds = True, 0.5
    if old_is == "of an earlier run":
        world.runtime.create("replica-1", **{POOL_REPLICA_LABEL: f"{UUID}.1"})
    else:
        _start(world, _replica(1))
        del world.rows[1]
    if old_is == "reaped":
        world.manager.sync_model_instances_state()
        assert not world.manager.is_tracked(1)
        assert "replica-1" in world.runtime.containers
    _start(world, _replica(2))
    assert world.runtime.events[-2:] == ["ended replica-1", "started replica-2"]


@pytest.mark.parametrize("problem", ["does not end", "cannot be asked about"])
def test_a_new_engine_does_not_start_beside_a_container_in_doubt(
    world, monkeypatch, problem
):
    monkeypatch.setattr(serve_manager, "_DEPARTED_ENGINE_WAIT_SECONDS", 0)
    world.runtime.create("orphan", **{POOL_REPLICA_LABEL: f"{UUID}.1"})
    if problem == "does not end":
        world.runtime.stubborn = True
    else:

        def answer(params=None, use_cache=True):
            if not use_cache:
                raise ConnectionError("no Server")
            return SimpleNamespace(items=[])

        world.client.model_instances.list.side_effect = answer
    _start(world, _replica(2))
    assert world.runtime.events == []
    assert "orphan" in world.runtime.containers
    reported = world.manager._update_model_instance.call_args.kwargs
    assert reported["state"] == State.ERROR
    assert GPU_MEMORY_NOT_RELEASED in reported["state_message"]


def test_a_new_engine_does_not_start_beside_one_that_does_not_end(world, monkeypatch):
    monkeypatch.setattr(serve_manager, "_DEPARTED_ENGINE_WAIT_SECONDS", 0)
    old, new = _replica(1), _replica(2)
    _start(world, old)
    del world.rows[old.id]
    world.runtime.stubborn = True
    _start(world, new)
    assert world.runtime.events == ["started replica-1"]
    reported = world.manager._update_model_instance.call_args
    assert reported.args == (new.id,)
    assert reported.kwargs["state"] == State.ERROR
    # The pool tries it again when it is the memory that is in the way.
    assert GPU_MEMORY_NOT_RELEASED in reported.kwargs["state_message"]


@pytest.mark.parametrize("had_container", [False, True])
def test_only_what_had_a_container_waits_for_the_memory_of_others(
    world, monkeypatch, had_container
):
    """Somebody else may use the GPU for as long as they like."""
    clock = SimpleNamespace(now=1000.0)
    monkeypatch.setattr(
        serve_manager,
        "time",
        SimpleNamespace(
            monotonic=lambda: clock.now, time=time.time, sleep=lambda _: None
        ),
    )
    monkeypatch.setattr(serve_manager, "_GPU_MEMORY_WAIT_SECONDS", 0)
    monkeypatch.setattr(
        serve_manager.gpu_memory, "release_obstacle", lambda _: "GPU 0 has 1 MiB free"
    )
    replica = _replica(1, state=State.ERROR)
    replica.draining_since = serve_manager.datetime.now(serve_manager.timezone.utc)
    replica.distributed_servers = DistributedServers(
        legacy_stop=ModelInstanceLegacyStop(
            token="7d8e3f0a-0f3c-4f0e-8d39-0f8f0d7a5a11",
            restart_count=0,
            worker_ids=[1],
            worker_principal_ids={1: 7},
        )
    )
    replica.restart_count = 0
    world.rows[1] = replica
    if had_container:
        world.runtime.create(replica.name)
    confirmed = []

    def confirm(id, report):
        if report.refused is None:
            confirmed.append(id)
            del world.rows[id]

    world.client.model_instances.confirm_stop.side_effect = confirm
    world.manager._stop_model_instance(replica)
    clock.now += serve_manager._NO_CONTAINER_MEMORY_WAIT_SECONDS - 1
    world.manager._stop_model_instance(replica)
    assert confirmed == []
    clock.now += 2
    world.manager._stop_model_instance(replica)
    assert confirmed == ([] if had_container else [1])
