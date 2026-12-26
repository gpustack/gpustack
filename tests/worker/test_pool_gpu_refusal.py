"""A replica whose Pod is refused the GPU of its pool waits, and does not fail."""

import os
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from gpustack_runtime.deployer import WorkloadStatusStateEnum

from gpustack.schemas.models import (
    POOL_GPU_IN_USE,
    POOL_GPU_UNHEALTHY,
    ComputedResourceClaim,
    DevicePoolClaim,
    ModelInstanceStateEnum,
)
from gpustack.worker import serve_manager
from gpustack.worker.serve_manager import ServeManager
from tests.utils.model import new_model_instance

REJECTED = "Pod was rejected: Allocate failed due to "
IN_USE = REJECTED + (
    "rpc error: code = FailedPrecondition desc = pod ns/mi may take only accelerators "
    '[GPU-a] of resource pool "p", cannot allocate card c:GPU-b: it does not belong to '
    "it, which is unexpected"
)
NOT_HEALTHY = REJECTED + (
    "no healthy devices present; cannot allocate unhealthy devices "
    "nvidia.com/gpu.shared, which is unexpected"
)
NONE_LEFT = REJECTED + (
    "requested number of devices unavailable for nvidia.com/gpu. Requested: 1, "
    "Available: 0, which is unexpected"
)


@pytest.fixture
def world(tmp_path, monkeypatch):
    """One replica on this Worker, and what the Server and the cluster hold of it."""
    mi = new_model_instance(
        1, "mi", 1, worker_id=1, state=ModelInstanceStateEnum.STARTING
    )
    mi.computed_resource_claim = ComputedResourceClaim(
        vram={0: 1},
        gpu_uuids={0: "GPU-a"},
        pool_sleep=True,
        device_pool=DevicePoolClaim(pool="p", instance_type="t", shared=True),
    )
    clientset = MagicMock()
    clientset.model_instances.list.side_effect = lambda **_: SimpleNamespace(items=[mi])
    # Whether a failed start is tried again plays no part in waiting.
    clientset.models.get.return_value.restart_on_error = False
    cfg = SimpleNamespace(
        log_dir=str(tmp_path),
        service_port_range="40000-40063",
        system_default_container_registry=None,
    )
    os.makedirs(tmp_path / "serve", exist_ok=True)
    manager = ServeManager(lambda: 1, lambda: clientset, cfg)
    manager._inference_backend_manager = MagicMock()
    world = SimpleNamespace(
        mi=mi, manager=manager, now=1000.0, workload=None, reports=[]
    )

    def report(_, **fields):
        world.reports.append(fields)
        for name, value in fields.items():
            setattr(mi, name, value)

    manager._update_model_instance = report
    monkeypatch.setattr(serve_manager, "get_workload", lambda name: world.workload)
    monkeypatch.setattr(serve_manager.time, "monotonic", lambda: world.now)

    def refuse(message):
        world.workload = SimpleNamespace(
            state=WorkloadStatusStateEnum.FAILED,
            state_message=message,
            exits=[],
            labels={},
        )

    def look(seconds=3):
        world.now += seconds
        manager.sync_model_instances_state()

    def launch():
        """What the Worker does as the replica is scheduled again."""
        assert mi.state == ModelInstanceStateEnum.SCHEDULED
        mi.state = ModelInstanceStateEnum.STARTING

    world.refuse, world.look, world.launch = refuse, look, launch
    return world


@pytest.mark.parametrize("message", [IN_USE, NOT_HEALTHY, NONE_LEFT])
def test_the_next_pod_comes_soon_and_nothing_counts_as_a_failure(world, message):
    world.manager._first_with_sleep[1] = 0
    world.refuse(message)
    launches = []
    for _ in range(18):
        world.look()
        assert world.mi.state_message == POOL_GPU_IN_USE
        if world.mi.state == ModelInstanceStateEnum.SCHEDULED:
            launches.append(world.now)
            world.launch()
    gaps = [b - a for a, b in zip(launches, launches[1:])]
    assert len(launches) >= 5 and min(gaps) >= 5 and max(gaps) <= 10
    assert not world.mi.restart_count
    assert world.mi.computed_resource_claim.pool_sleep is True
    assert not world.manager._error_model_instances
    assert not world.manager._restart_backoff_counts


@pytest.mark.parametrize("message", [NOT_HEALTHY, NONE_LEFT])
def test_a_gpu_that_the_kubelet_does_not_get_back_is_a_fault(world, message):
    world.manager._first_with_sleep[1] = 0
    world.refuse(message)
    for _ in range(30):
        world.look()
        if world.mi.state == ModelInstanceStateEnum.SCHEDULED:
            world.launch()
    assert world.mi.state == ModelInstanceStateEnum.ERROR
    assert message in world.mi.state_message
    # The engine never ran, so its options are not to blame.
    assert world.mi.computed_resource_claim.pool_sleep is True


def test_refusals_far_apart_are_not_one_long_fault(world):
    for _ in range(3):
        world.refuse(NONE_LEFT)
        world.look()
        world.look(6)
        world.launch()
        world.workload.state = WorkloadStatusStateEnum.PENDING
        world.look(200)
        assert world.mi.state == ModelInstanceStateEnum.STARTING


def test_no_pod_yet_is_no_failure_right_after_a_launch(world):
    world.refuse(IN_USE)
    world.look()
    world.look(6)
    world.launch()
    world.workload = None
    world.look()
    assert world.mi.state == ModelInstanceStateEnum.STARTING
    world.look(20)
    assert world.mi.state == ModelInstanceStateEnum.ERROR


def test_what_the_server_found_out_about_the_gpu_stays(world):
    world.mi.state_message = POOL_GPU_UNHEALTHY
    world.refuse(NOT_HEALTHY)
    for _ in range(5):
        world.look()
    assert world.mi.state_message == POOL_GPU_UNHEALTHY


def test_a_replica_that_is_to_leave_gets_no_other_pod(world):
    world.mi.draining_since = datetime.now(timezone.utc)
    world.refuse(IN_USE)
    for _ in range(5):
        world.look()
    assert world.reports == []


@pytest.mark.parametrize("message", [NOT_HEALTHY, NONE_LEFT])
def test_outside_of_a_pool_it_is_an_error_like_any_other(world, message):
    world.mi.computed_resource_claim.device_pool = None
    world.refuse(message)
    world.look()
    assert world.mi.state == ModelInstanceStateEnum.ERROR
    assert message in world.mi.state_message
