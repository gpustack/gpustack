"""Recognising a crash loop instead of calling it "still launching".

The sync loop skips a workload in PENDING or INITIALIZING as slow to start. A
container that binds, fails and is restarted never leaves those states, so the
instance sits at `starting` for as long as anyone leaves it — and that is the
shape every port-level failure in a disaggregated deployment takes. Nothing
marked it failed, so nothing surfaced it and nothing stopped it.

These pin the two halves: that the loop is recognised at all, and that the
reason attached to it comes from the log's first error rather than from the
workload (which has none — a restarted container reports no message and no
useful exit code).
"""

import os
import time
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from gpustack_runtime.deployer import WorkloadStatusStateEnum

from gpustack.schemas.models import (
    ComputedResourceClaim,
    DistributedServers,
    DPRankPlacement,
    ModelInstanceComponent,
    ModelInstanceSleepStatus,
    ModelInstanceStateEnum,
    ModelInstanceSubordinateWorker,
    ModelInstanceWorkload,
    ModelInstanceWorkloadStateEnum,
    PortBand,
    SleepPhaseEnum,
    SleepReasonEnum,
    SourceEnum,
)
from gpustack.utils.engine_sleep import SLEEP_CONTROL_MIDDLEWARE
from gpustack.worker.fast_load import failed_before
from gpustack.worker.serve_manager import ServeManager
from tests.utils.model import new_model_instance


def _manager(tmp_path, worker_id: int = 1) -> ServeManager:
    clientset = MagicMock()
    cfg = SimpleNamespace(
        log_dir=str(tmp_path),
        service_port_range="40000-40063",
        system_default_container_registry=None,
    )
    os.makedirs(f"{tmp_path}/serve", exist_ok=True)
    manager = ServeManager(lambda: worker_id, lambda: clientset, cfg)
    manager._inference_backend_manager = MagicMock()
    manager._update_model_instance = MagicMock()
    return manager


def _instance(state=ModelInstanceStateEnum.STARTING, named_ports=None):
    mi = new_model_instance(1, "mi", 1, worker_id=1, state=state)
    mi.named_ports = named_ports
    return mi


def _workload(restart_count: int):
    return SimpleNamespace(
        exits=[SimpleNamespace(restart_count=restart_count, exit_code=1)]
    )


def _write_log(tmp_path, text: str, restart: int = 0):
    path = f"{tmp_path}/serve/1.container.{restart}.log"
    with open(path, "w") as f:
        f.write(text)
    return path


def _first_with_sleep(manager, state=ModelInstanceStateEnum.STARTING):
    mi = _instance(state)
    mi.restart_count = 2
    mi.computed_resource_claim = ComputedResourceClaim(
        vram={0: 1}, gpu_uuids={0: "GPU-a"}, pool_sleep=True
    )
    mi.gpu_indexes = [0]
    mi.injected_backend_parameters = ["--middleware", SLEEP_CONTROL_MIDDLEWARE]
    manager._first_with_sleep[mi.id] = 2
    return mi


def test_an_image_that_may_not_know_sleep_is_started_again_without(tmp_path):
    """Nobody sees an error, which would send the deployment back to zero."""
    manager = _manager(tmp_path)
    mi = _first_with_sleep(manager)
    for count in (0, 1, 2, 3):
        manager._mark_crash_loop(mi, _workload(count), True)

    (_, kwargs), *more = manager._update_model_instance.call_args_list
    assert kwargs["state"] == ModelInstanceStateEnum.SCHEDULED
    assert kwargs["restart_count"] == 3
    assert kwargs["computed_resource_claim"].pool_sleep is False
    assert kwargs["computed_resource_claim"].gpu_uuids == {0: "GPU-a"}
    # Whatever goes wrong next is an error like any other.
    assert manager._start_without_sleep(mi) is False


@pytest.mark.parametrize(
    "change",
    [
        {"state": ModelInstanceStateEnum.RUNNING},
        {"restart_count": 3},
        {"computed_resource_claim": ComputedResourceClaim(pool_sleep=False)},
        # It was not started with the options, so they are not to blame.
        {"injected_backend_parameters": ["--port=40000"]},
    ],
)
def test_one_that_served_with_sleep_keeps_it(tmp_path, change):
    manager = _manager(tmp_path)
    mi = _first_with_sleep(manager)
    for name, value in change.items():
        setattr(mi, name, value)
    assert manager._start_without_sleep(mi) is False
    manager._update_model_instance.assert_not_called()


@pytest.mark.parametrize(
    "gpu_type, asleep, again",
    [("cann", 2, False), ("cann", 1, True), ("cuda", 2, True)],
)
def test_the_options_for_sleep_are_not_blamed_for_too_many_asleep_on_an_npu(
    tmp_path, gpu_type, asleep, again
):
    """They hold what the engine lacks. The pool has one of them leave."""
    manager = _manager(tmp_path)
    mi = _first_with_sleep(manager)
    mi.gpu_type = gpu_type
    others = {}
    for id in range(2, 2 + asleep):
        others[id] = other = new_model_instance(
            id, f"o{id}", 2, worker_id=1, gpu_indexes=[0]
        )
        other.sleep_status = ModelInstanceSleepStatus(
            phase=SleepPhaseEnum.ASLEEP,
            reason=SleepReasonEnum.POOL,
            residual_vram_bytes=1,
        )
    manager._model_instance_by_instance_id = others
    manager._clientset.model_instances.get.side_effect = lambda id, **_: others[id]
    assert manager._start_without_sleep(mi) is again


# --- recognising the loop -------------------------------------------------- #


def test_a_few_restarts_are_still_launching(tmp_path):
    manager = _manager(tmp_path)
    mi = _instance()

    for count in (0, 1, 2):
        assert manager._mark_crash_loop(mi, _workload(count), True) is False
    manager._update_model_instance.assert_not_called()


def test_repeated_restarts_become_an_error(tmp_path):
    manager = _manager(tmp_path)
    mi = _instance()

    for count in (0, 1, 2):
        manager._mark_crash_loop(mi, _workload(count), True)
    assert manager._mark_crash_loop(mi, _workload(3), True) is True

    _, kwargs = manager._update_model_instance.call_args
    assert kwargs["state"] == ModelInstanceStateEnum.ERROR
    assert "Restarted 3 times without serving" in kwargs["state_message"]


def test_a_loop_while_loading_with_fastsafetensors_is_not_repeated(tmp_path):
    manager = _manager(tmp_path)
    mi = _instance()
    mi.injected_backend_parameters = ["--load-format=fastsafetensors"]

    for count in (0, 1, 2, 3):
        manager._mark_crash_loop(mi, _workload(count), True)

    assert failed_before(f"{tmp_path}/serve", mi.id)


def test_a_member_that_served_is_left_alone(tmp_path):
    """It ran, so its configuration is not the problem — a later loop is a
    different failure and the existing restart-on-error path owns it."""
    manager = _manager(tmp_path)
    mi = _instance()
    manager._restart_tracker.observe_restart_count(mi.id, 0, datetime.now(timezone.utc))
    manager._restart_tracker.observe_running(mi.id)

    for count in (1, 2, 3, 9):
        assert manager._mark_crash_loop(mi, _workload(count), True) is False


def test_a_subordinate_worker_is_not_written_here(tmp_path):
    """Its state lives inside `distributed_servers`, and the existing failure
    path already owns that shape. Two writers for one field is worse than a
    missed loop."""
    manager = _manager(tmp_path)
    mi = _instance()

    for count in range(6):
        assert manager._mark_crash_loop(mi, _workload(count), False) is False


def test_an_instance_already_in_error_is_not_rewritten(tmp_path):
    manager = _manager(tmp_path)
    mi = _instance(state=ModelInstanceStateEnum.ERROR)

    for count in range(6):
        assert manager._mark_crash_loop(mi, _workload(count), True) is False


# --- the reason ------------------------------------------------------------ #


def test_the_reason_is_the_logs_first_error_not_its_last(tmp_path):
    """The measured case: `IndexError` is what ends the process, and it says
    nothing a user can act on."""
    manager = _manager(tmp_path)
    mi = _instance()
    _write_log(
        tmp_path,
        "INFO loading\n"
        "ERROR NIXL_ERR_BACKEND: could not load remote metadata\n"
        "ERROR IndexError: list index out of range\n",
    )

    for count in range(4):
        manager._mark_crash_loop(mi, _workload(count), True)

    _, kwargs = manager._update_model_instance.call_args
    assert "kv_transfer_ifname" in kwargs["state_message"]
    assert "IndexError" not in kwargs["state_message"]


def test_a_taken_port_is_named_by_its_band(tmp_path):
    manager = _manager(tmp_path)
    mi = _instance(named_ports={"kv_side_channel": PortBand(base=40031, count=1)})
    _write_log(tmp_path, "ERROR Address already in use: 0.0.0.0:40031\n")

    for count in range(4):
        manager._mark_crash_loop(mi, _workload(count), True)

    _, kwargs = manager._update_model_instance.call_args
    assert "kv_side_channel" in kwargs["state_message"]


def test_an_unreadable_log_still_marks_the_failure(tmp_path):
    """A missing log makes the diagnosis less specific. It must not stop the
    instance being marked failed — "forever starting" is the thing being
    fixed."""
    manager = _manager(tmp_path)
    mi = _instance()

    for count in range(4):
        manager._mark_crash_loop(mi, _workload(count), True)

    _, kwargs = manager._update_model_instance.call_args
    assert kwargs["state"] == ModelInstanceStateEnum.ERROR
    assert "first error, not the last" in kwargs["state_message"]


def test_the_newest_container_log_is_read(tmp_path):
    """Restart N's log is where the current failure is; restart 0's is where
    the first one was."""
    manager = _manager(tmp_path)
    mi = _instance()
    _write_log(tmp_path, "ERROR rdma_create_event_channel failed\n", restart=0)
    time.sleep(0.01)
    _write_log(tmp_path, "ERROR NIXL_ERR_BACKEND: unreachable\n", restart=3)

    text = manager._read_container_log(mi)
    assert "NIXL_ERR_BACKEND" in text
    assert "rdma_create_event_channel" not in text


def test_container_exit_diagnoses_memory_from_current_segmented_archive(tmp_path):
    from gpustack.worker.log_sources import container_log_path

    manager = _manager(tmp_path)
    mi = _instance()
    mi.restart_count = 1
    older = container_log_path(tmp_path / "serve", mi.name, mi.id, 0)
    older.parent.mkdir(parents=True)
    older.write_text("ERROR NIXL_ERR_BACKEND: unreachable\n")
    current = container_log_path(tmp_path / "serve", mi.name, mi.id, 1)
    current.parent.mkdir(parents=True)
    current.write_text("ValueError: No available memory for the cache blocks\n")

    message = manager._append_log_diagnosis(mi, "Error (exit code 1)")

    assert "nothing was left for the KV cache" in message
    assert "NIXL_ERR_BACKEND" not in message


def test_a_large_log_is_tailed(tmp_path):
    """An engine's startup log carries a full config dump; the signatures being
    looked for are startup-time and near the end of what matters."""
    manager = _manager(tmp_path)
    mi = _instance()
    _write_log(tmp_path, ("x" * 1000 + "\n") * 500 + "ERROR NIXL_ERR_BACKEND\n")

    text = manager._read_container_log(mi, limit=2000)

    assert "NIXL_ERR_BACKEND" in text
    assert len(text) <= 2000


# --- lifecycle ------------------------------------------------------------- #


@pytest.mark.parametrize("clear", [True, False])
def test_stopping_clears_the_verdict_only_with_the_backoff(tmp_path, clear):
    """The two answer the same question — is this one still worth retrying —
    so a stop that keeps the backoff has to keep the loop history, or a member
    being restarted for the fourth time looks like one starting for the
    first."""
    manager = _manager(tmp_path)
    mi = _instance()
    for count in range(4):
        manager._mark_crash_loop(mi, _workload(count), True)

    if clear:
        manager._restart_tracker.forget(mi.id)
        assert (
            manager._restart_tracker.observe_restart_count(
                mi.id, 0, datetime.now(timezone.utc)
            )
            is False
        )
    else:
        # History retained: the next observation still reports the loop.
        assert manager._mark_crash_loop(_instance(), _workload(5), True) is True


@pytest.mark.parametrize("worker_id", [1, 2])
@pytest.mark.parametrize(
    "entry", ["_restart_model_instance", "_restart_error_model_instance"]
)
def test_managed_generation_is_never_restarted_by_a_worker(tmp_path, worker_id, entry):
    manager = _manager(tmp_path, worker_id=worker_id)
    mi = _instance(state=ModelInstanceStateEnum.ERROR)
    mi.distributed_servers = DistributedServers(workloads=[])
    manager._sync_managed_model_instance = MagicMock()
    manager._stop_model_instance = MagicMock()
    manager._start_model_instance = MagicMock()

    getattr(manager, entry)(mi)

    manager._sync_managed_model_instance.assert_called_once_with(mi)
    manager._update_model_instance.assert_not_called()
    manager._stop_model_instance.assert_not_called()
    manager._start_model_instance.assert_not_called()
    assert mi.restart_count == 0


def test_append_log_diagnosis_surfaces_enospc_guidance(tmp_path):
    manager = _manager(tmp_path)
    mi = _instance()
    _write_log(
        tmp_path,
        "shm-alloc: FAILED after 31 GiB: [Errno 28] No space left on device\n",
    )

    message = manager._append_log_diagnosis(mi, "Error (exit code 1)")

    assert "ENOSPC" in message
    assert "GPUSTACK_MODEL_RUNTIME_SHM_SIZE_GIB" in message
    assert "Log: shm-alloc: FAILED after 31 GiB" in message


def test_append_log_diagnosis_surfaces_sigbus_without_log_file(tmp_path):
    manager = _manager(tmp_path)
    mi = _instance()

    message = manager._append_log_diagnosis(mi, "Error (exit code 135)")

    assert "SIGBUS" in message
    assert "GPUSTACK_MODEL_RUNTIME_SHM_SIZE_GIB" in message
    assert "Log:" not in message


def test_crash_loop_surfaces_sigbus_without_log_file(tmp_path):
    manager = _manager(tmp_path)
    mi = _instance()

    for count in range(4):
        workload = SimpleNamespace(
            exits=[SimpleNamespace(restart_count=count, exit_code=135)]
        )
        manager._mark_crash_loop(mi, workload, True)

    _, kwargs = manager._update_model_instance.call_args
    assert kwargs["state"] == ModelInstanceStateEnum.ERROR
    assert "SIGBUS" in kwargs["state_message"]
    assert "GPUSTACK_MODEL_RUNTIME_SHM_SIZE_GIB" in kwargs["state_message"]
    assert "Log:" not in kwargs["state_message"]


def test_managed_workload_diagnostic_surfaces_enospc_without_raw_log(tmp_path):
    from gpustack.worker.log_sources import container_log_path

    manager = _manager(tmp_path)
    mi = _instance()
    mi.distributed_servers = DistributedServers(
        workloads=[
            ModelInstanceWorkload(
                name="mi-dp0",
                worker_id=1,
                state=ModelInstanceWorkloadStateEnum.FAILED,
                dp_rank_placements=[
                    DPRankPlacement(
                        dp_rank=0, node_rank=0, gpu_indexes=[0], api_port=40000
                    )
                ],
            )
        ]
    )
    log_path = container_log_path(tmp_path / "serve", mi.name, mi.id, 0)
    log_path.parent.mkdir(parents=True)
    log_path.write_text(
        "shm-alloc: FAILED after 64 GiB: [Errno 28] No space left on device\n"
    )
    manager._managed_runtime_workloads = MagicMock(return_value={})

    diagnostic = manager._managed_workload_diagnostic(
        mi, mi.distributed_servers.workloads
    )

    assert diagnostic["state"] == ModelInstanceStateEnum.ERROR
    assert "ENOSPC" in diagnostic["state_message"]
    assert "GPUSTACK_MODEL_RUNTIME_SHM_SIZE_GIB" in diagnostic["state_message"]
    assert "shm-alloc: FAILED" not in diagnostic["state_message"]


def test_managed_workload_diagnostic_surfaces_sigbus_from_runtime_exit_code(tmp_path):
    manager = _manager(tmp_path)
    mi = _instance()
    mi.distributed_servers = DistributedServers(
        workloads=[
            ModelInstanceWorkload(
                name="mi-dp0",
                worker_id=1,
                state=ModelInstanceWorkloadStateEnum.FAILED,
                dp_rank_placements=[
                    DPRankPlacement(
                        dp_rank=0, node_rank=0, gpu_indexes=[0], api_port=40000
                    )
                ],
            )
        ]
    )
    manager._managed_runtime_workloads = MagicMock(
        return_value={
            "mi-dp0": [
                SimpleNamespace(exits=[SimpleNamespace(exit_code=135, restart_count=0)])
            ]
        }
    )

    diagnostic = manager._managed_workload_diagnostic(
        mi, mi.distributed_servers.workloads
    )

    assert diagnostic["state"] == ModelInstanceStateEnum.ERROR
    assert "SIGBUS" in diagnostic["state_message"]
    assert "GPUSTACK_MODEL_RUNTIME_SHM_SIZE_GIB" in diagnostic["state_message"]


@pytest.mark.parametrize(
    "warning_line",
    [
        "W0828 11:00:00.000000 1234 transport.cpp:42] No RDMA devices found\n",
        "WARNING: CUDA out of memory. Retrying with smaller batch size\n",
        "WARNING: cache write failed: [Errno 28] No space left on device\n",
    ],
)
def test_managed_workload_diagnostic_surfaces_sigbus_past_startup_warning(
    tmp_path, warning_line
):
    from gpustack.worker.log_sources import container_log_path

    manager = _manager(tmp_path)
    mi = _instance()
    mi.distributed_servers = DistributedServers(
        workloads=[
            ModelInstanceWorkload(
                name="mi-dp0",
                worker_id=1,
                state=ModelInstanceWorkloadStateEnum.FAILED,
                dp_rank_placements=[
                    DPRankPlacement(
                        dp_rank=0, node_rank=0, gpu_indexes=[0], api_port=40000
                    )
                ],
            )
        ]
    )
    log_path = container_log_path(tmp_path / "serve", mi.name, mi.id, 0)
    log_path.parent.mkdir(parents=True)
    log_path.write_text(warning_line)
    manager._managed_runtime_workloads = MagicMock(
        return_value={
            "mi-dp0": [
                SimpleNamespace(exits=[SimpleNamespace(exit_code=135, restart_count=0)])
            ]
        }
    )

    diagnostic = manager._managed_workload_diagnostic(
        mi, mi.distributed_servers.workloads
    )

    assert diagnostic["state"] == ModelInstanceStateEnum.ERROR
    assert "SIGBUS" in diagnostic["state_message"]


def test_image_pull_block_ignores_stale_sigbus_exit_code_and_logs(tmp_path):
    from gpustack.worker.log_sources import container_log_path

    manager = _manager(tmp_path)
    mi = _instance()
    _write_log(tmp_path, "Fatal Python error: Bus error\n")
    pull_message = "ImagePullBackOff: Back-off pulling image (exit code 135)"

    assert manager._append_log_diagnosis(mi, pull_message) == pull_message

    mi.distributed_servers = DistributedServers(
        workloads=[
            ModelInstanceWorkload(
                name="mi-dp0",
                worker_id=1,
                state=ModelInstanceWorkloadStateEnum.FAILED,
                dp_rank_placements=[
                    DPRankPlacement(
                        dp_rank=0, node_rank=0, gpu_indexes=[0], api_port=40000
                    )
                ],
            )
        ]
    )
    log_path = container_log_path(tmp_path / "serve", mi.name, mi.id, 0)
    log_path.parent.mkdir(parents=True)
    log_path.write_text("Fatal Python error: Bus error\n")
    manager._managed_runtime_workloads = MagicMock(
        return_value={
            "mi-dp0": [
                SimpleNamespace(
                    state_message="ImagePullBackOff: Back-off pulling image",
                    exits=[SimpleNamespace(exit_code=135, restart_count=0)],
                )
            ]
        }
    )

    assert (
        manager._managed_workload_diagnostic(mi, mi.distributed_servers.workloads) == {}
    )


def test_sync_registered_workloads_reuses_runtime_snapshot_for_sigbus(tmp_path):
    manager = _manager(tmp_path)
    mi = _instance()
    mi.distributed_servers = DistributedServers(
        workloads=[
            ModelInstanceWorkload(
                name="mi-dp0",
                worker_id=1,
                state=ModelInstanceWorkloadStateEnum.RUNNING,
                dp_rank_placements=[
                    DPRankPlacement(
                        dp_rank=0, node_rank=0, gpu_indexes=[0], api_port=40000
                    )
                ],
            )
        ]
    )
    manager._managed_runtime_workloads = MagicMock(
        side_effect=[
            {
                "mi-dp0": [
                    SimpleNamespace(
                        state=WorkloadStatusStateEnum.FAILED,
                        state_message="",
                        exits=[SimpleNamespace(exit_code=135, restart_count=0)],
                    )
                ]
            },
            {},
        ]
    )
    manager._report_managed_workloads = MagicMock(return_value=mi)
    manager._hold_managed_instance = MagicMock()
    manager._schedule_managed_stop = MagicMock()

    manager._sync_registered_workloads(mi, mi)

    manager._managed_runtime_workloads.assert_called_once_with(mi)
    _, kwargs = manager._report_managed_workloads.call_args
    assert kwargs["state"] == ModelInstanceStateEnum.ERROR
    assert "SIGBUS" in kwargs["state_message"]


def test_subordinate_group_recovery_appends_log_diagnosis(tmp_path):
    manager = _manager(tmp_path, worker_id=2)
    mi = new_model_instance(
        1, "mi", 1, worker_id=1, state=ModelInstanceStateEnum.STARTING
    )
    mi.group_id = "grp-1"
    mi.distributed_servers = DistributedServers(
        subordinate_workers=[
            ModelInstanceSubordinateWorker(
                worker_id=2,
                pid=1234,
                state=ModelInstanceStateEnum.STARTING,
            )
        ]
    )
    _write_log(
        tmp_path,
        "OSError: [Errno 28] No space left on device\n",
    )
    workload = SimpleNamespace(
        state=WorkloadStatusStateEnum.FAILED,
        state_message="",
        exits=[SimpleNamespace(name="default", reason="Error", exit_code=1)],
    )
    manager._uses_group_recovery = MagicMock(return_value=True)
    manager._is_provisioning = MagicMock(return_value=False)
    manager._report_model_instance = MagicMock()

    with patch("gpustack.worker.serve_manager.get_workload", return_value=workload):
        manager._start_or_restart_subordinate(mi)

    manager._report_model_instance.assert_called_once()
    _, kwargs = manager._report_model_instance.call_args
    subordinate = kwargs["distributed_servers.subordinate_workers.0"]
    assert subordinate.state == ModelInstanceStateEnum.ERROR
    assert "ENOSPC" in subordinate.state_message
    assert "GPUSTACK_MODEL_RUNTIME_SHM_SIZE_GIB" in subordinate.state_message


@pytest.mark.parametrize(
    "failed_kind,expect_diagnostic",
    [
        ("sglang_engine", True),
        ("sglang_smg", False),
    ],
)
def test_sglang_components_diagnose_only_failed_engine(
    tmp_path, failed_kind, expect_diagnostic
):
    manager = _manager(tmp_path)
    mi = _instance()
    mi.source = SourceEnum.HUGGING_FACE
    mi.huggingface_repo_id = "org/model"
    engine = ModelInstanceWorkload(
        name="mi-engine",
        worker_id=1,
        state=ModelInstanceWorkloadStateEnum.RUNNING,
        component=ModelInstanceComponent(
            kind="sglang_engine", api_port=40000, dp_size=1
        ),
    )
    smg = ModelInstanceWorkload(
        name="mi-smg",
        worker_id=1,
        state=ModelInstanceWorkloadStateEnum.RUNNING,
        component=ModelInstanceComponent(
            kind="sglang_smg", api_port=40001, metrics_port=40002
        ),
    )
    mi.distributed_servers = DistributedServers(workloads=[engine, smg])
    manager._clientset.model_instances.get.return_value = mi
    failed_report = [
        item.model_copy(
            update=(
                {"state": ModelInstanceWorkloadStateEnum.FAILED}
                if item.component.kind == failed_kind
                else {}
            )
        )
        for item in (engine, smg)
    ]
    manager._observe_managed_workloads = MagicMock(return_value=failed_report)
    manager._managed_runtime_workloads = MagicMock(
        return_value={
            "mi-engine": [
                SimpleNamespace(exits=[SimpleNamespace(exit_code=135, restart_count=0)])
            ],
            "mi-smg": [
                SimpleNamespace(exits=[SimpleNamespace(exit_code=135, restart_count=0)])
            ],
        }
    )
    manager._report_managed_workloads = MagicMock(return_value=mi)
    manager._hold_managed_instance = MagicMock()
    manager._schedule_managed_stop = MagicMock()
    manager._schedule_managed_task = MagicMock()
    manager._sync_managed_rank_health = MagicMock()

    manager._sync_sglang_components(mi, mi)

    _, kwargs = manager._report_managed_workloads.call_args
    if expect_diagnostic:
        assert kwargs["state"] == ModelInstanceStateEnum.ERROR
        assert "SIGBUS" in kwargs["state_message"]
        manager._schedule_managed_stop.assert_called_once_with(mi)
    else:
        assert "state" not in kwargs
        assert "state_message" not in kwargs
        manager._schedule_managed_stop.assert_not_called()
        manager._schedule_managed_task.assert_called_once()


@pytest.mark.parametrize(
    "log_line,expected_fragment",
    [
        (
            "RuntimeError: aclrtHostRegisterV2 failed: rc=107017 size=24576643584\n",
            "GPUSTACK_MODEL_RUNTIME_SHM_SIZE_GIB",
        ),
        (
            "RuntimeError: aclrtHostRegisterV2 failed: rc=207001 size=98308270592\n",
            "huge=advise",
        ),
    ],
)
def test_managed_workload_surfaces_ascend_host_register_diagnosis(
    tmp_path, log_line, expected_fragment
):
    manager = _manager(tmp_path)
    mi = _instance()
    mi.distributed_servers = DistributedServers(
        workloads=[
            ModelInstanceWorkload(
                name="mi-dp0",
                worker_id=1,
                state=ModelInstanceWorkloadStateEnum.RUNNING,
                dp_rank_placements=[
                    DPRankPlacement(
                        dp_rank=0,
                        node_rank=0,
                        gpu_indexes=[0],
                        api_port=40000,
                    )
                ],
            )
        ]
    )
    manager._read_container_log = MagicMock(return_value=log_line)
    manager._clientset.model_instances.get.return_value = mi
    manager._observe_managed_workloads = MagicMock(
        return_value=[
            ModelInstanceWorkload(
                name="mi-dp0",
                worker_id=1,
                state=ModelInstanceWorkloadStateEnum.FAILED,
                dp_rank_placements=[
                    DPRankPlacement(
                        dp_rank=0,
                        node_rank=0,
                        gpu_indexes=[0],
                        api_port=40000,
                    )
                ],
            )
        ]
    )
    manager._managed_runtime_workloads = MagicMock(
        return_value={
            "mi-dp0": [
                SimpleNamespace(
                    state=WorkloadStatusStateEnum.FAILED,
                    state_message="",
                    exits=[SimpleNamespace(exit_code=1, restart_count=0)],
                )
            ]
        }
    )
    manager._report_managed_workloads = MagicMock(return_value=mi)
    manager._hold_managed_instance = MagicMock()
    manager._schedule_managed_stop = MagicMock()

    manager._sync_registered_workloads(mi, mi)

    _, kwargs = manager._report_managed_workloads.call_args
    assert kwargs["state"] == ModelInstanceStateEnum.ERROR
    assert expected_fragment in kwargs["state_message"]
