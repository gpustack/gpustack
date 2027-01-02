import asyncio
from datetime import datetime, timezone
import io
from pathlib import Path
import re
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import ANY, MagicMock, patch

import pytest

from gpustack.api.exceptions import BadRequestException, NotFoundException
from gpustack.routes.worker.logs import (
    combined_log_generator,
    get_all_log_files,
    get_serve_log_options,
    get_serve_logs,
    merged_log_generator,
    resolve_restart_count,
)
from gpustack.schemas.inference_backend import InferenceBackend
from gpustack.schemas.models import (
    BackendEnum,
    CategoryEnum,
    DistributedServerCoordinateModeEnum,
    DistributedServers,
    ModelInstanceSubordinateWorker,
    ModelInstanceStateEnum,
    POOL_GPU_IN_USE,
    ModelInstanceWorkload,
    SourceEnum,
)
from gpustack.server.bus import Event, EventType
from gpustack.worker import log_sources
from gpustack.worker.fast_load import failed_before as fast_load_failed_before
from gpustack.worker.log_export import EngineLogExport
from gpustack.worker.log_sources import (
    CappedLogWriter,
    ServeLogKind,
    ServeLogName,
    ServeLogSegment,
    container_log_path,
    extract_restart_count,
    find_instance_log_dir,
    instance_log_dir,
    instance_log_files,
    main_log_path,
    marker_log_path,
    newest_segment_log_path,
    parse_serve_log_path,
    restart_log_dir,
    restart_log_dirs,
    sanitize_instance_name,
    sidecar_container_log_path,
    stream_log_files,
    surviving_segment_log_path,
    tail_shard_log_path,
    tail_shard_log_paths,
)
from gpustack.worker.logs import (
    LogOptions,
    index_log_file,
    line_window_generator,
    log_generator,
    plan_line_window,
    read_line_slice,
    tail_log_generator,
)
from gpustack.worker.serve_manager import (
    ServeManager,
    is_ready,
    _describe_workload_failure,
    _LogPersistence,
)
from gpustack_runtime.deployer import WorkloadStatusStateEnum
from tests.utils.model import new_model, new_model_instance, new_model_instance_workload


def _fake_stop_event(max_waits: int = 100):
    """A stop event whose wait() returns instantly (tests aren't driven by real
    time) and stays unset, so the log persistence loop is driven purely by the
    get_workload state sequence. It auto-sets after max_waits waits so a
    mis-sized mock or a runaway loop fails the test fast instead of hanging CI."""
    state = {"waits": 0, "stopped": False}

    def is_set():
        return state["stopped"]

    def wait(timeout=None):
        state["waits"] += 1
        if state["waits"] >= max_waits:
            state["stopped"] = True
        return state["stopped"]

    stop_event = MagicMock()
    stop_event.is_set.side_effect = is_set
    stop_event.wait.side_effect = wait
    return stop_event


@pytest.mark.parametrize('existing_log', [False, True])
@pytest.mark.parametrize('family', [None, BackendEnum.VLLM, BackendEnum.SGLANG])
def test_new_round_keeps_main_logs_independent(tmp_path, existing_log, family):
    manager, clients = _build_serve_manager()
    manager._serve_log_dir = str(tmp_path)
    manager._config = MagicMock()
    instance = new_model_instance(42, 'model', 1, worker_id=1)
    model = new_model(
        1, 'model', huggingface_repo_id='test/model', backend='vendor-engine'
    )
    clients.models.get.return_value = model
    definition = InferenceBackend(backend_name=model.backend, backend_family=family)
    manager._inference_backend_manager.get_backend_by_name.return_value = definition
    server = MagicMock()
    server_class = MagicMock(return_value=server)
    server.start.side_effect = lambda: print(
        f'startup round {instance.restart_count}: command args'
    )

    def start_process(*, target, args):
        process = MagicMock()
        process.start.side_effect = lambda: target(*args)
        return process

    with (
        patch.object(manager, '_is_provisioning', return_value=False),
        patch.object(manager, '_assign_ports'),
        patch.object(manager, '_start_container_log_persistence'),
        patch.object(manager, '_report_model_instance'),
        patch('gpustack.worker.serve_manager.multiprocessing.Process', start_process),
        patch('gpustack.worker.serve_manager.setproctitle.setproctitle'),
        patch('gpustack.worker.serve_manager.add_signal_handlers'),
        patch('gpustack.worker.serve_manager.ClientSet'),
        patch.dict(
            'gpustack.worker.serve_manager._SERVER_CLASS_MAPPING',
            {family: server_class} if family else {},
        ),
        patch(
            'gpustack.worker.serve_manager.CustomServer',
            server_class if not family else MagicMock(),
        ),
    ):
        for count in range(3):
            instance.restart_count = count
            target = Path(manager._get_numbered_log_path(instance))
            if existing_log:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text('stale startup\n')
            manager._launch_model_instance(instance)
            assert target.read_text() == f'startup round {count}: command args\n'
            if count:
                previous = main_log_path(
                    tmp_path, instance.name, instance.id, count - 1
                )
                assert previous.read_text() == (
                    f'startup round {count - 1}: command args\n'
                )

    assert sorted(p.name for p in target.parent.parent.iterdir()) == ['1', '2']
    assert server.start.call_count == 3
    assert server_class.call_args.args[4] is definition


def _fake_thread(alive: bool, ends_on_join: bool = True):
    """A stand-in thread. Joining one ends it, the way a real log thread back
    from the runtime does -- unless it is the kind that outlasts the wait."""
    thread = MagicMock()
    thread.is_alive.return_value = alive
    if ends_on_join:
        thread.join.side_effect = lambda timeout=None: setattr(
            thread.is_alive, "return_value", False
        )
    return thread


def _log_persistence(main_alive: bool):
    """A generation with the given main-thread liveness, always beside a live
    (forever-polling) sidecar discovery thread."""
    persistence = _LogPersistence(MagicMock(), _fake_thread(main_alive), 0)
    persistence.start_aux_thread(_fake_thread(True))
    return persistence


def _get_workload_sequence(states):
    """side_effect for a patched get_workload. The recovery grace-poll queries
    get_workload several times per stream EOF, so once the sequence reaches its
    terminal state it must keep returning it: a list that runs dry would raise
    IndexError, which _container_still_running treats as "still alive", spinning
    the reconnect loop forever."""
    remaining = list(states)

    def next_state(name, **kwargs):
        return remaining.pop(0) if len(remaining) > 1 else remaining[0]

    return next_state


def test_invalid_log_endpoint_skips_engine_archives(tmp_path):
    cfg = SimpleNamespace(
        log_dir=str(tmp_path), log_otlp_endpoint="http://collector:4318"
    )
    manager = ServeManager(lambda: 1, MagicMock(), cfg)
    assert manager._log_export is None
    assert not (tmp_path / "engine-export").exists()


def _build_serve_manager(worker_id: int = 1):
    clientset = MagicMock()
    clientset.model_instances.list.return_value = SimpleNamespace(items=[])
    clientset.cache_service_instances.list.return_value = SimpleNamespace(items=[])
    cfg = SimpleNamespace(log_dir="/tmp")
    manager = ServeManager(lambda: worker_id, lambda: clientset, cfg)
    manager._inference_backend_manager = MagicMock()
    return manager, clientset


@pytest.mark.parametrize(
    "stale,revision_id,can_launch",
    [(False, None, True), (True, None, False), (True, 12, True)],
)
def test_worker_allows_unbound_v23_pd_launches_unless_stale(
    stale, revision_id, can_launch
):
    manager, clients = _build_serve_manager()
    instance = new_model_instance(
        1, "old-prefill", 1, worker_id=1, state=ModelInstanceStateEnum.SCHEDULED
    )
    instance.group_id = "1-group"
    instance.role = "prefill"
    instance.pd_revision_id = revision_id
    model = SimpleNamespace(
        restart_on_error=True,
        stale=stale,
    )
    clients.model_instances.get.return_value = instance
    clients.models.get.return_value = model

    assert manager._auto_restart_enabled(instance, use_cache=False) is can_launch
    clients.models.get.assert_called_once_with(instance.model_id, use_cache=False)
    with (
        patch.object(manager, "_read_instance_model", return_value=model) as read,
        patch.object(manager, "_launch_model_instance") as launch,
        patch.object(manager, "_stop_model_instance") as stop,
        patch.object(manager, "_handle_model_instance_launch_failure") as fail,
    ):
        manager._start_model_instance(instance)
    read.assert_called_once_with(instance, use_cache=False)
    assert launch.called is can_launch
    assert fail.called is (not can_launch)
    stop.assert_not_called()


@pytest.mark.parametrize(
    "member_state",
    [
        ModelInstanceStateEnum.PENDING,
        ModelInstanceStateEnum.SCHEDULED,
        ModelInstanceStateEnum.DOWNLOADING,
        ModelInstanceStateEnum.INITIALIZING,
    ],
)
def test_unlaunched_follower_absence_is_not_a_failure(member_state):
    """A follower waiting for its turn owns no workload yet.

    The instance is already STARTING when the main worker publishes its ports,
    which is exactly when the followers further down the list have not been
    launched. A missing workload before this member's turn is not evidence of a
    dead engine.
    """
    manager, clientset = _build_serve_manager(worker_id=2)
    instance = new_model_instance(
        1, "distributed", 1, worker_id=1, state=ModelInstanceStateEnum.STARTING
    )
    instance.distributed_servers = DistributedServers(
        mode=DistributedServerCoordinateModeEnum.INITIALIZE_LATER,
        subordinate_workers=[
            ModelInstanceSubordinateWorker(worker_id=2, state=member_state)
        ],
    )
    clientset.model_instances.list.return_value = SimpleNamespace(items=[instance])
    with (
        patch("gpustack.worker.serve_manager.get_workload", return_value=None),
        patch.object(manager, "_is_provisioning", return_value=False),
        patch.object(manager, "_append_log_diagnosis", side_effect=lambda mi, msg: msg),
        patch.object(manager, "_start_model_instance") as start,
        patch.object(manager, "_update_model_instance") as update,
    ):
        manager.sync_model_instances_state()

    # Its turn has come, so the member is launched and nothing is reported.
    start.assert_called_once()
    update.assert_not_called()
    assert instance.distributed_servers.subordinate_workers[0].state == member_state


@pytest.mark.parametrize(
    "member_state",
    [
        ModelInstanceStateEnum.PENDING,
        ModelInstanceStateEnum.SCHEDULED,
        ModelInstanceStateEnum.DOWNLOADING,
        ModelInstanceStateEnum.INITIALIZING,
    ],
)
def test_run_first_follower_absence_is_still_a_failure(member_state):
    """RUN_FIRST launches followers before the main worker.

    Nothing waits for a turn there, so a member without a workload never ran.
    """
    manager, clientset = _build_serve_manager(worker_id=2)
    instance = new_model_instance(
        1, "distributed", 1, worker_id=1, state=ModelInstanceStateEnum.STARTING
    )
    instance.distributed_servers = DistributedServers(
        mode=DistributedServerCoordinateModeEnum.RUN_FIRST,
        subordinate_workers=[
            ModelInstanceSubordinateWorker(worker_id=2, state=member_state)
        ],
    )
    clientset.model_instances.list.return_value = SimpleNamespace(items=[instance])
    with (
        patch("gpustack.worker.serve_manager.get_workload", return_value=None),
        patch.object(manager, "_is_provisioning", return_value=False),
        patch.object(manager, "_append_log_diagnosis", side_effect=lambda mi, msg: msg),
        patch.object(manager, "_update_model_instance") as update,
    ):
        manager.sync_model_instances_state()

    update.assert_called_once()
    assert (
        instance.distributed_servers.subordinate_workers[0].state
        == ModelInstanceStateEnum.ERROR
    )


@pytest.mark.parametrize(
    "instance_state",
    [
        ModelInstanceStateEnum.PENDING,
        ModelInstanceStateEnum.INITIALIZING,
        ModelInstanceStateEnum.DOWNLOADING,
    ],
)
def test_follower_waits_before_the_main_worker_reaches_starting(instance_state):
    """Nothing is looked up while the main worker is still initializing.

    The follower cannot be launched before the main worker publishes its ports,
    so its absence there is not a failure to report and the lookup is not
    performed.
    """
    manager, clientset = _build_serve_manager(worker_id=2)
    instance = new_model_instance(
        1, "distributed", 1, worker_id=1, state=instance_state
    )
    instance.distributed_servers = DistributedServers(
        mode=DistributedServerCoordinateModeEnum.INITIALIZE_LATER,
        subordinate_workers=[ModelInstanceSubordinateWorker(worker_id=2)],
    )
    clientset.model_instances.list.return_value = SimpleNamespace(items=[instance])
    with (
        patch("gpustack.worker.serve_manager.get_workload", return_value=None) as get,
        patch.object(manager, "_is_provisioning", return_value=False),
        patch.object(manager, "_append_log_diagnosis", side_effect=lambda mi, msg: msg),
        patch.object(manager, "_update_model_instance") as update,
    ):
        manager.sync_model_instances_state()

    get.assert_not_called()
    update.assert_not_called()
    assert (
        instance.distributed_servers.subordinate_workers[0].state
        == ModelInstanceStateEnum.PENDING
    )


def test_launched_follower_with_missing_workload_still_fails():
    """Once a launch is recorded, a missing workload is a real failure.

    The pid is that record: the start path writes it as the process is spawned,
    before any container exists, and the Server clears it for a new generation.
    """
    manager, clientset = _build_serve_manager(worker_id=2)
    instance = new_model_instance(
        1, "distributed", 1, worker_id=1, state=ModelInstanceStateEnum.STARTING
    )
    instance.distributed_servers = DistributedServers(
        mode=DistributedServerCoordinateModeEnum.INITIALIZE_LATER,
        subordinate_workers=[
            ModelInstanceSubordinateWorker(
                worker_id=2,
                pid=4242,
                state=ModelInstanceStateEnum.INITIALIZING,
            )
        ],
    )
    clientset.model_instances.list.return_value = SimpleNamespace(items=[instance])
    with (
        patch("gpustack.worker.serve_manager.get_workload", return_value=None),
        patch.object(manager, "_is_provisioning", return_value=False),
        patch.object(manager, "_append_log_diagnosis", side_effect=lambda mi, msg: msg),
        patch.object(manager, "_update_model_instance") as update,
    ):
        manager.sync_model_instances_state()

    update.assert_called_once()
    assert (
        instance.distributed_servers.subordinate_workers[0].state
        == ModelInstanceStateEnum.ERROR
    )


@pytest.mark.parametrize(
    "instance_state",
    [
        ModelInstanceStateEnum.RUNNING,
        ModelInstanceStateEnum.ERROR,
        ModelInstanceStateEnum.UNREACHABLE,
    ],
)
def test_absent_follower_past_the_start_window_is_still_a_failure(instance_state):
    """Only the main worker's STARTING means the turn has not come yet.

    A RUNNING instance has every member RUNNING, so a member that never launched
    is an inconsistency that must surface instead of being skipped forever.
    """
    manager, clientset = _build_serve_manager(worker_id=2)
    instance = new_model_instance(
        1, "distributed", 1, worker_id=1, state=instance_state
    )
    instance.distributed_servers = DistributedServers(
        mode=DistributedServerCoordinateModeEnum.INITIALIZE_LATER,
        subordinate_workers=[
            ModelInstanceSubordinateWorker(
                worker_id=2, state=ModelInstanceStateEnum.INITIALIZING
            )
        ],
    )
    clientset.model_instances.list.return_value = SimpleNamespace(items=[instance])
    with (
        patch("gpustack.worker.serve_manager.get_workload", return_value=None),
        patch.object(manager, "_is_provisioning", return_value=False),
        patch.object(manager, "_append_log_diagnosis", side_effect=lambda mi, msg: msg),
        patch.object(manager, "_update_model_instance") as update,
    ):
        manager.sync_model_instances_state()

    if instance_state == ModelInstanceStateEnum.ERROR:
        # An errored instance is terminal: the member is not rewritten.
        update.assert_not_called()
    else:
        update.assert_called_once()
        assert (
            instance.distributed_servers.subordinate_workers[0].state
            == ModelInstanceStateEnum.ERROR
        )


def test_awaits_first_launch_needs_a_distributed_follower():
    """Only an INITIALIZE_LATER member can be waiting for its turn."""
    manager, clientset = _build_serve_manager(worker_id=2)
    plain = new_model_instance(
        1, "plain", 1, worker_id=1, state=ModelInstanceStateEnum.STARTING
    )
    assert manager._awaits_first_launch(plain) is False

    delegated = new_model_instance(
        2, "delegated", 1, worker_id=1, state=ModelInstanceStateEnum.STARTING
    )
    delegated.distributed_servers = DistributedServers(
        mode=DistributedServerCoordinateModeEnum.DELEGATED,
        subordinate_workers=[ModelInstanceSubordinateWorker(worker_id=2)],
    )
    assert manager._awaits_first_launch(delegated) is False

    run_first = new_model_instance(
        3, "run-first", 1, worker_id=1, state=ModelInstanceStateEnum.STARTING
    )
    run_first.distributed_servers = DistributedServers(
        mode=DistributedServerCoordinateModeEnum.RUN_FIRST,
        subordinate_workers=[ModelInstanceSubordinateWorker(worker_id=2)],
    )
    assert manager._awaits_first_launch(run_first) is False

    member_elsewhere = new_model_instance(
        4, "elsewhere", 1, worker_id=1, state=ModelInstanceStateEnum.STARTING
    )
    member_elsewhere.distributed_servers = DistributedServers(
        mode=DistributedServerCoordinateModeEnum.INITIALIZE_LATER,
        subordinate_workers=[ModelInstanceSubordinateWorker(worker_id=3)],
    )
    assert manager._awaits_first_launch(member_elsewhere) is False


def test_sync_model_instances_state_marks_main_unreachable_when_subordinate_unreachable():
    manager, clientset = _build_serve_manager()

    model_instance = new_model_instance(
        1,
        "distributed-instance",
        1,
        worker_id=1,
        state=ModelInstanceStateEnum.RUNNING,
    )
    model_instance.worker_ip = "127.0.0.1"
    model_instance.port = 8000
    model_instance.distributed_servers = DistributedServers(
        mode=DistributedServerCoordinateModeEnum.RUN_FIRST,
        subordinate_workers=[
            ModelInstanceSubordinateWorker(
                worker_id=2,
                worker_name="worker-2",
                worker_ip="10.0.0.2",
                state=ModelInstanceStateEnum.UNREACHABLE,
                state_message="Worker is unreachable from the server",
            )
        ],
    )
    clientset.model_instances.list.return_value = SimpleNamespace(
        items=[model_instance]
    )

    model = new_model(1, "test", 1, huggingface_repo_id="Qwen/Qwen2.5-0.5B-Instruct")
    model.backend = BackendEnum.VLLM
    model.backend_version = "0.8.0"

    with (
        patch(
            "gpustack.worker.serve_manager.get_workload",
            return_value=SimpleNamespace(state="running"),
        ),
        patch.object(manager, "_is_provisioning", return_value=False),
        patch.object(manager, "_get_model", return_value=model),
        patch.object(manager, "_ensure_container_log_persistence"),
        patch.object(manager, "_update_model_instance") as update_model_instance,
    ):
        manager.sync_model_instances_state()

    update_model_instance.assert_called_once_with(
        model_instance.id,
        state=ModelInstanceStateEnum.UNREACHABLE,
        state_message=(
            "Distributed serving unreachable in subordinate worker "
            "10.0.0.2: Worker is unreachable from the server."
        ),
    )
    assert manager._log_persistence == {}


@pytest.mark.parametrize("answers", [True, False])
def test_news_of_an_unreachable_replica_has_the_worker_look_at_it(answers):
    """The Server sends the replicas that still are unreachable once the Worker
    is back. The Worker leaves the engine alone and reports what it finds."""
    manager, clientset = _build_serve_manager()
    instance = new_model_instance(
        1, "replica", 1, worker_id=1, state=ModelInstanceStateEnum.UNREACHABLE
    )
    instance.worker_ip = "127.0.0.1"
    instance.port = 8000
    clientset.model_instances.list.return_value = SimpleNamespace(items=[instance])
    model = new_model(1, "test", 1, huggingface_repo_id="Qwen/Qwen2.5-0.5B-Instruct")
    model.backend = BackendEnum.VLLM
    model.backend_version = "0.8.0"

    with (
        patch(
            "gpustack.worker.serve_manager.get_workload",
            return_value=SimpleNamespace(state="running"),
        ),
        patch("gpustack.worker.serve_manager.is_ready", return_value=answers),
        patch.object(manager, "_is_provisioning", return_value=False),
        patch.object(manager, "_get_model", return_value=model),
        patch.object(manager, "_get_health_check_path", return_value="/health"),
        patch.object(manager, "_ensure_container_log_persistence"),
        patch.object(manager, "_sync_observed_model_meta"),
        patch.object(manager, "_start_model_instance") as start,
        patch.object(manager, "_restart_model_instance") as restart,
        patch.object(manager, "_stop_model_instance") as stop,
        patch.object(manager, "_report_model_instance") as report,
    ):
        manager._handle_model_instance_event(
            Event(type=EventType.UPDATED, data=instance)
        )
        report.assert_not_called()
        manager.sync_model_instances_state()

    start.assert_not_called()
    restart.assert_not_called()
    stop.assert_not_called()
    if answers:
        report.assert_called_once()
        assert report.call_args.kwargs["state"] == ModelInstanceStateEnum.RUNNING
    else:
        report.assert_not_called()


def test_restart_error_model_instance_uses_transient_backoff_count():
    manager, clientset = _build_serve_manager()
    model_instance = new_model_instance(
        1,
        "restarted-instance",
        1,
        worker_id=1,
        state=ModelInstanceStateEnum.ERROR,
    )
    model_instance.restart_count = 20
    model_instance.last_restart_time = datetime.now(timezone.utc)
    clientset.model_instances.get.return_value = model_instance

    with (
        patch.object(manager, "_is_provisioning", return_value=False),
        patch.object(manager, "_update_model_instance") as update_model_instance,
        patch("gpustack.worker.serve_manager.logger"),
    ):
        manager._restart_error_model_instance(model_instance)

    update_model_instance.assert_called_once_with(
        model_instance.id,
        restart_count=21,
        last_restart_time=ANY,
        state=ModelInstanceStateEnum.SCHEDULED,
        state_message="",
    )


def test_restart_model_instance_preserves_transient_backoff_count():
    manager, _ = _build_serve_manager()
    model_instance = new_model_instance(
        1,
        "restarted-instance",
        1,
        worker_id=1,
        state=ModelInstanceStateEnum.SCHEDULED,
    )
    manager._restart_backoff_counts[model_instance.id] = 1

    with (
        patch.object(manager, "_is_provisioning", return_value=False),
        patch.object(manager, "_start_model_instance"),
        # _stop_model_instance runs for real to exercise clear_restart_backoff=
        # False, but its delete_workload side effect would hit the runtime socket.
        patch("gpustack.worker.serve_manager.delete_workload"),
    ):
        manager._restart_model_instance(model_instance)

    assert manager._restart_backoff_counts[model_instance.id] == 1


# --- serve log discovery across the pre-v2.2.0 {id}.log naming ---


SIDECAR_LOG = "container.ray-head.log"


def _write_serve_logs(tmp_path: Path, *names: str) -> Path:
    """Write flat logs, the shape earlier releases left behind."""
    serve_dir = tmp_path / "serve"
    serve_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        (serve_dir / name).write_text("x", encoding="utf-8")
    return serve_dir


def _write_restart_logs(
    serve_dir: Path,
    instance_name: str,
    model_instance_id: int,
    restart_count: int,
    *names: str,
) -> Path:
    """Write logs into one restart's directory, the shape written today."""
    directory = restart_log_dir(
        serve_dir, instance_name, model_instance_id, restart_count
    )
    directory.mkdir(parents=True, exist_ok=True)
    for name in names:
        (directory / name).write_text("x", encoding="utf-8")
    return directory


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "on_disk, expected_main_logs, expected_restart_count",
    [
        # Only a pre-v2.2.0 main log: discovered, and restart 0 by convention.
        (["1.log"], ["1.log"], 0),
        # Legacy and numbered coexist: both kept as restart 0, legacy first.
        (["1.log", "1.0.log"], ["1.log", "1.0.log"], 0),
        # Numbered only: unchanged behavior.
        (["1.5.log", "1.3.log"], ["1.3.log", "1.5.log"], 5),
        # Container and sidecar logs never leak into the main log branch.
        (["1.log", "1.container.0.log", "1.container.ray-head.0.log"], ["1.log"], 0),
        # No main log at all: restart count stays unresolvable.
        (["1.container.0.log"], [], None),
    ],
)
async def test_main_log_discovery_includes_legacy_file(
    tmp_path: Path, on_disk, expected_main_logs, expected_restart_count
):
    """The {id}.*.log glob cannot match the pre-v2.2.0 {id}.log name, so
    discovery has to add it back."""
    serve_dir = _write_serve_logs(tmp_path, *on_disk)

    files = await get_all_log_files(serve_dir, 1, container=False)

    assert [f.name for f in files] == expected_main_logs
    assert (
        await resolve_restart_count(serve_dir, 1, previous=False)
        == expected_restart_count
    )


@pytest.mark.asyncio
async def test_serve_log_options_after_upgrade_from_legacy_naming(tmp_path: Path):
    """The upgrade case from #5988: a legacy-only main log next to container logs
    the new worker wrote still yields one restart entry, and the container and
    sidecar branches keep returning only their own files."""
    serve_dir = _write_serve_logs(
        tmp_path,
        "1.log",
        "1.container.0.log",
        "1.container.ray-head.0.log",
    )
    config = SimpleNamespace(log_dir=str(tmp_path))
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(config=config)))

    response = await get_serve_log_options(request, 1)
    container_logs = await get_all_log_files(serve_dir, 1, container=True)
    sidecar_logs = await get_all_log_files(
        serve_dir, 1, container=True, container_name="ray-head"
    )

    assert len(response.restarts) == 1
    assert response.restarts[0].previous is False
    assert response.restarts[0].containers == ["default", "ray-head"]
    assert [f.name for f in container_logs] == ["1.container.0.log"]
    assert [f.name for f in sidecar_logs] == ["1.container.ray-head.0.log"]


@pytest.mark.asyncio
async def test_serve_log_options_orders_restarts_newest_first(tmp_path: Path):
    """Newest restart first, one "previous", and containers listed per restart
    so a sidecar that ran once does not appear under the other restart."""
    serve_dir = _write_serve_logs(
        tmp_path,
        "1.0.log",
        "1.1.log",
        "1.2.log",
        "1.container.1.log",
        "1.container.2.log",
        "1.container.ray-head.2.log",
    )
    config = SimpleNamespace(log_dir=str(tmp_path))
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(config=config)))

    response = await get_serve_log_options(request, 1)

    assert [r.previous for r in response.restarts] == [False, True, True]
    assert [r.containers for r in response.restarts] == [
        ["default", "ray-head"],
        ["default"],
        [],
    ]
    assert serve_dir.exists()


async def _collect(generator) -> str:
    return "".join([line async for line in generator])


def _log_request(tmp_path: Path):
    config = SimpleNamespace(log_dir=str(tmp_path))
    return SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(config=config)))


async def _read_range(
    tmp_path: Path,
    model_instance_id: int,
    model_file_id=None,
    container_name=None,
    **options,
):
    # Every query parameter is passed: called outside FastAPI, an omitted one
    # keeps its Query() default object rather than resolving to None.
    response = await get_serve_logs(
        _log_request(tmp_path),
        model_instance_id,
        LogOptions(**options),
        model_instance_name="",
        model_file_id=model_file_id,
        container_name=container_name,
    )
    chunks = [chunk async for chunk in response.body_iterator]
    body = "".join(c if isinstance(c, str) else c.decode() for c in chunks)
    return body, response.headers


@pytest.mark.asyncio
async def test_a_line_range_reads_one_deterministic_stream(tmp_path: Path):
    """Page numbers only mean something if the same offset names the same line
    every time. The follow path merges download and main concurrently, so the
    range path has to concatenate instead of merge."""
    serve_dir = tmp_path / "serve"
    directory = restart_log_dir(serve_dir, "qwen", 1, 0)
    directory.mkdir(parents=True)
    (directory / "main.log").write_text("m1\nm2\n", encoding="utf-8")
    (directory / "main.log.truncated").write_text("... omitted ...\n", encoding="utf-8")
    (directory / "main.log.1").write_text("m3\n", encoding="utf-8")
    (directory / "container.log").write_text("c1\nc2\n", encoding="utf-8")
    (serve_dir / "model_file_9.download.log").write_text("d1\n", encoding="utf-8")

    first, headers = await _read_range(tmp_path, 1, 9, offset=0, limit=10)
    again, _ = await _read_range(tmp_path, 1, 9, offset=0, limit=10)

    assert first == again
    assert first == "d1\nm1\nm2\n... omitted ...\nm3\nc1\nc2\n"
    assert headers["X-Log-Total-Lines"] == "7"

    page, headers = await _read_range(tmp_path, 1, 9, offset=4, limit=2)
    assert page == "m3\nc1\n"
    assert (headers["X-Log-Offset"], headers["X-Log-Line-Count"]) == ("4", "2")


@pytest.mark.asyncio
async def test_a_whole_stream_read_states_its_exact_length(tmp_path: Path):
    """What a download promises as its Content-Length. Only a range covering
    the whole stream can state one, and not once the cap has dropped part of
    it: the marker may be rewritten, longer, before its read opens it -- or be
    caught half written, which still makes it a marker."""
    serve_dir = tmp_path / "serve"
    directory = restart_log_dir(serve_dir, "qwen", 1, 0)
    directory.mkdir(parents=True)
    (directory / "main.log").write_text("m1\n", encoding="utf-8")
    (directory / "container.log").write_text("c1 加载\n", encoding="utf-8")
    (serve_dir / "model_file_9.download.log").write_text("d1\n", encoding="utf-8")

    whole, headers = await _read_range(tmp_path, 1, 9, offset=0, limit=sys.maxsize)
    _, page_headers = await _read_range(tmp_path, 1, 9, offset=1, limit=1)
    capped = []
    for marker in [
        "... 3 bytes / 1 lines omitted here by the serving log size cap "
        "(GPUSTACK_SERVE_LOG_MAX_BYTES), through container.log.1 ...\n",
        "... 3 byt",
    ]:
        (directory / "container.log.truncated").write_text(marker, encoding="utf-8")
        capped.append(
            (await _read_range(tmp_path, 1, 9, offset=0, limit=sys.maxsize))[1]
        )

    assert headers["X-Log-Total-Bytes"] == str(len(whole.encode()))
    assert "X-Log-Total-Bytes" not in page_headers
    assert all("X-Log-Total-Bytes" not in headers for headers in capped)


@pytest.mark.asyncio
@pytest.mark.parametrize("conflicting", [{"follow": True}, {"tail": 50}])
async def test_a_line_range_refuses_to_follow_or_tail(tmp_path: Path, conflicting):
    """Both name a different line for the same offset on the next request, so
    they cannot be combined with one."""
    with pytest.raises(BadRequestException):
        await _read_range(tmp_path, 1, offset=0, limit=10, **conflicting)


@pytest.mark.asyncio
async def test_combined_log_generator_streams_download_and_main_before_container(
    tmp_path: Path,
):
    """Only the restart being viewed is streamed, and the container output
    trails the rest. Download and main are merged concurrently, so asserting an
    order between those two would be asserting a race."""
    serve_dir = _write_serve_logs(tmp_path)
    (serve_dir / "1.0.log").write_text("older-main\n", encoding="utf-8")
    (serve_dir / "1.1.log").write_text("current-main\n", encoding="utf-8")
    (serve_dir / "1.container.1.log").write_text(
        "current-container\n", encoding="utf-8"
    )
    download_log = tmp_path / "download.log"
    download_log.write_text("downloading\n", encoding="utf-8")

    output = await _collect(
        combined_log_generator(serve_dir, 1, str(download_log), LogOptions(), "inst")
    )

    assert sorted(output.splitlines()) == [
        "current-container",
        "current-main",
        "downloading",
    ]
    assert output.splitlines()[-1] == "current-container"


@pytest.mark.asyncio
async def test_combined_log_generator_serves_the_previous_restart(tmp_path: Path):
    """``previous`` selects the second highest restart_count, not the file
    written second."""
    serve_dir = _write_serve_logs(tmp_path)
    (serve_dir / "1.0.log").write_text("older-main\n", encoding="utf-8")
    (serve_dir / "1.1.log").write_text("current-main\n", encoding="utf-8")
    (serve_dir / "1.container.0.log").write_text("older-container\n", encoding="utf-8")

    output = await _collect(
        combined_log_generator(
            serve_dir,
            1,
            str(tmp_path / "absent.log"),
            LogOptions(previous=True),
            "inst",
        )
    )

    assert output == "older-main\nolder-container\n"


@pytest.mark.asyncio
async def test_combined_log_generator_streams_only_the_named_sidecar(tmp_path: Path):
    """Asking for a sidecar by name skips the download and main logs entirely,
    and must not pick up the workload container's own log."""
    serve_dir = _write_serve_logs(tmp_path)
    (serve_dir / "1.0.log").write_text("main\n", encoding="utf-8")
    (serve_dir / "1.container.0.log").write_text(
        "default-container\n", encoding="utf-8"
    )
    (serve_dir / "1.container.ray-head.0.log").write_text("ray\n", encoding="utf-8")

    output = await _collect(
        combined_log_generator(
            serve_dir,
            1,
            str(tmp_path / "absent.log"),
            LogOptions(),
            "inst",
            container_name="ray-head",
        )
    )

    assert output == "ray\n"


@pytest.mark.asyncio
async def test_combined_log_generator_reports_not_found_on_an_empty_directory(
    tmp_path: Path,
):
    """No file of any kind is a 404, not an empty stream: "nothing was logged"
    has to be distinguishable from "this instance is unknown here"."""
    serve_dir = _write_serve_logs(tmp_path)

    with pytest.raises(NotFoundException):
        await _collect(
            combined_log_generator(
                serve_dir, 1, str(tmp_path / "absent.log"), LogOptions(), "inst"
            )
        )


@pytest.mark.parametrize(
    "relative_path, expected",
    [
        # The layout a current worker writes: identity in the directories, so
        # the file name only has to say which stream it is.
        (
            "qwen3-6-35b-sn20w.42/7/main.log",
            ServeLogName(42, 7, ServeLogKind.MAIN, instance_name="qwen3-6-35b-sn20w"),
        ),
        (
            "qwen3-6-35b-sn20w.42/7/container.log",
            ServeLogName(
                42, 7, ServeLogKind.CONTAINER, instance_name="qwen3-6-35b-sn20w"
            ),
        ),
        (
            "qwen3-6-35b-sn20w.42/7/container.ray-head.log",
            ServeLogName(
                42,
                7,
                ServeLogKind.SIDECAR,
                container_name="ray-head",
                instance_name="qwen3-6-35b-sn20w",
            ),
        ),
        # An instance whose name sanitizes to nothing keeps a bare id.
        ("42/7/main.log", ServeLogName(42, 7, ServeLogKind.MAIN)),
        # A size-capped log's other pieces carry the head's identity. Their
        # suffix sits after ".log", on the other side of the name from a
        # sidecar's container name -- which is what keeps the next two apart.
        (
            "qwen3-6-35b-sn20w.42/7/main.log.3",
            ServeLogName(
                42,
                7,
                ServeLogKind.MAIN,
                instance_name="qwen3-6-35b-sn20w",
                segment=ServeLogSegment.TAIL,
                shard=3,
            ),
        ),
        (
            "qwen3-6-35b-sn20w.42/7/container.3.log",
            ServeLogName(
                42,
                7,
                ServeLogKind.SIDECAR,
                container_name="3",
                instance_name="qwen3-6-35b-sn20w",
            ),
        ),
        (
            "qwen3-6-35b-sn20w.42/7/container.ray-head.log.truncated",
            ServeLogName(
                42,
                7,
                ServeLogKind.SIDECAR,
                container_name="ray-head",
                instance_name="qwen3-6-35b-sn20w",
                segment=ServeLogSegment.MARKER,
            ),
        ),
        # Anything else after ".log" is not a segment.
        ("qwen3-6-35b-sn20w.42/7/main.log.tmp", None),
        # The three flat namings earlier releases wrote, still read so they can
        # be migrated.
        ("42.log", ServeLogName(42, 0, ServeLogKind.MAIN, flat=True, legacy=True)),
        ("42.7.log", ServeLogName(42, 7, ServeLogKind.MAIN, flat=True)),
        ("42.container.7.log", ServeLogName(42, 7, ServeLogKind.CONTAINER, flat=True)),
        (
            "42.container.ray-head.7.log",
            ServeLogName(
                42, 7, ServeLogKind.SIDECAR, container_name="ray-head", flat=True
            ),
        ),
        # An all-digit container name is unambiguous once both ends are anchored:
        # a sidecar carries two segments after "container", never one.
        (
            "42.container.2.7.log",
            ServeLogName(42, 7, ServeLogKind.SIDECAR, container_name="2", flat=True),
        ),
        # Names that are not serve logs at all, and must stay unreadable rather
        # than degrade to restart 0 -- retention deletes whatever sits outside
        # the kept window, and restart 0 is outside it from restart 2 onwards.
        ("model_file_42.download.log", None),
        ("benchmark.log", None),
        ("42.log.tmp", None),
        # An unanchored pattern accepts trailing junk; this one must not.
        ("42.7.logXYZ", None),
        ("42.container.7.logXYZ", None),
        # Inside a restart directory the parser is anchored to the known names,
        # so anything else sharing the directory is not read as a log.
        ("qwen3-6-35b-sn20w.42/7/unknown.json", None),
        # A directory that is not an instance's, or a level that is not a
        # restart, says nothing about any instance.
        ("not-an-instance/7/main.log", None),
        ("qwen3-6-35b-sn20w.42/latest/main.log", None),
    ],
)
def test_serve_log_layout(relative_path, expected):
    assert parse_serve_log_path(Path("/serve") / relative_path) == expected


# A budget small enough to rotate within a test: a 20-byte head, 20-byte
# shards and room for four of them.
_TINY_CAP = {"max_bytes": 100, "head_bytes": 20}


def _numbered_lines(start: int, stop: int) -> list:
    return [f"line{i:03d}\n" for i in range(start, stop)]  # 8 bytes each


def _omitted_bytes(head: Path) -> int:
    return int(re.search(r'\.\.\. (\d+) bytes', marker_log_path(head).read_text())[1])


def _restart_dir(tmp_path: Path) -> Path:
    directory = restart_log_dir(tmp_path, "qwen", 42, 7)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


@pytest.mark.parametrize(
    "build_head, kind",
    [
        (lambda d: main_log_path(d, "qwen", 42, 7), ServeLogKind.MAIN),
        (lambda d: container_log_path(d, "qwen", 42, 7), ServeLogKind.CONTAINER),
        (
            lambda d: sidecar_container_log_path(d, "qwen", 42, "ray-head", 7),
            ServeLogKind.SIDECAR,
        ),
    ],
    ids=["main", "container", "sidecar"],
)
def test_a_capped_log_freezes_its_head_and_rotates_its_tail(
    build_head, kind, tmp_path: Path
):
    """All three kinds are budgeted the same way: the earliest output is kept
    verbatim, the newest keeps arriving, the disk stays inside the budget."""
    _restart_dir(tmp_path)
    head = build_head(tmp_path)

    with CappedLogWriter(head, **_TINY_CAP) as writer:
        writer.writelines(_numbered_lines(0, 40))

    shards = tail_shard_log_paths(head)
    assert head.read_text() == "line000\nline001\nline002\n"
    assert shards and shards[-1].read_text().endswith("line039\n")
    assert sum(p.stat().st_size for p in [head, *shards]) <= 100 + 20
    assert {parse_serve_log_path(p).kind for p in [head, *shards]} == {kind}


@pytest.mark.asyncio
async def test_a_capped_log_reads_back_as_head_then_marker_then_tail(tmp_path: Path):
    """Discovery hands the reader the parts in writing order, the marker
    between them saying how much went missing."""
    serve_dir = tmp_path / "serve"
    head = main_log_path(serve_dir, "qwen", 42, 7)
    head.parent.mkdir(parents=True)

    with CappedLogWriter(head, **_TINY_CAP) as writer:
        writer.writelines(_numbered_lines(0, 40))

    files = await get_all_log_files(serve_dir, 42)
    lines = "".join(f.read_text() for f in files).splitlines()

    markers = [line for line in lines if "omitted here" in line]
    assert len(markers) == 1
    assert "216 bytes / 27 lines omitted" in markers[0]
    marked = lines.index(markers[0])
    assert lines[:marked] == ["line000", "line001", "line002"]
    assert lines[marked + 1] == "line030" and lines[-1] == "line039"
    # 3 kept at the front + 27 dropped + 10 kept at the back is the whole log.
    assert len(lines[:marked]) + 27 + len(lines[marked + 1 :]) == 40


def test_a_line_keeps_its_number_while_the_cap_drops_older_ones(tmp_path: Path):
    """A page number names the same lines on every request. A drop that
    renumbered what follows would have a reader paging forward skip a shard's
    worth of lines still on disk, and watch the total shrink."""
    serve_dir = tmp_path / "serve"
    head = main_log_path(serve_dir, "qwen", 42, 7)
    head.parent.mkdir(parents=True)

    def page(offset: int, limit: int):
        paths = stream_log_files(instance_log_files(serve_dir, 42), 7)
        window = plan_line_window(paths, offset, limit)
        body = b"".join(c for read in window.reads for c in read_line_slice(*read))
        return body.decode(), window.total_lines

    with CappedLogWriter(head, **_TINY_CAP) as writer:
        writer.writelines(_numbered_lines(0, 20))
        before, total = page(15, 3)
        totals = [total]
        for start in range(20, 80, 10):
            writer.writelines(_numbered_lines(start, start + 10))
            totals.append(page(0, 0)[1])

    assert before == "line015\nline016\nline017\n"
    assert page(76, 3)[0] == "line076\nline077\nline078\n"
    assert totals == sorted(totals) and totals[-1] == 80
    # Dropped since: the marker answers for them, and says so.
    assert "omitted here" in page(15, 3)[0]
    # The marker takes over as many numbers as the index gave the dropped
    # shard, a line the shard ended in the middle of included.
    fragment = tmp_path / "fragment.log"
    fragment.write_bytes(b"a\nb")
    assert log_sources._count_lines(fragment) == index_log_file(fragment).line_count


def test_a_plan_racing_the_cap_keeps_every_number(tmp_path: Path):
    """The cap drops shards while a page is being planned from a listing taken
    a moment before. A shard is counted into the marker before it goes, so
    whatever the plan finds on disk -- a listing older than the marker, a shard
    the marker covers that could not be removed yet, a marker rewritten longer
    before its read -- every line keeps its number and the marker its line."""
    serve_dir = tmp_path / "serve"
    head = main_log_path(serve_dir, "qwen", 42, 7)
    head.parent.mkdir(parents=True)

    def listing():
        return stream_log_files(instance_log_files(serve_dir, 42), 7)

    async def collect(window) -> str:
        return b"".join([c async for c in line_window_generator(window)]).decode()

    def read(window) -> str:
        return asyncio.run(collect(window))

    def read_marker_then_drop(path):
        counts = log_sources.read_marker_counts(path)
        if not dropped_mid_plan:
            dropped_mid_plan.append(path)
            writer.writelines(_numbered_lines(21, 22))
        return counts

    dropped_mid_plan = []
    with CappedLogWriter(head, **_TINY_CAP) as writer:
        writer.writelines(_numbered_lines(0, 15))
        before_any_drop = listing()
        with patch.object(Path, "unlink", side_effect=OSError("busy")):
            writer.writelines(_numbered_lines(15, 18))
        assert tail_shard_log_paths(head)[0].name == "main.log.1"
        assert "main.log.1" not in [p.name for p in listing()]
        assert surviving_segment_log_path(head).name == "main.log.2"
        leftover = read(plan_line_window(listing(), 12, 3))
        writer.writelines(_numbered_lines(18, 21))
        stale = read(plan_line_window(before_any_drop, 9, 3))
        with patch(
            "gpustack.worker.logs.read_marker_counts", side_effect=read_marker_then_drop
        ):
            mid_plan = read(plan_line_window(listing(), 15, 3))
        planned = plan_line_window(listing(), 0, 20)
        writer.writelines(_numbered_lines(22, 25))
        lines = read(planned).splitlines()

    assert leftover == "line012\nline013\nline014\n"
    assert stale == "line009\nline010\nline011\n"
    assert dropped_mid_plan and mid_plan == "line015\nline016\nline017\n"
    assert lines[:3] == ["line000", "line001", "line002"]
    assert "omitted here" in lines[3] and lines[3].endswith(" ...")
    assert lines[4:] == [line.strip() for line in _numbered_lines(15, 20)]


def test_a_restart_removed_mid_listing_is_left_out(tmp_path: Path):
    """Retention removes the oldest restart as a new one starts, which is when
    the logs are most likely open. A listing racing it leaves that restart out
    rather than failing the request."""
    serve_dir = tmp_path / "serve"
    _write_restart_logs(serve_dir, "qwen", 1, 3, "main.log")
    listed = {
        **restart_log_dirs(serve_dir, 1),
        2: restart_log_dir(serve_dir, "qwen", 1, 2),
    }

    with patch.object(log_sources, "restart_log_dirs", return_value=listed):
        found = instance_log_files(serve_dir, 1)
    renamed_away = serve_dir / "qwen-old.1"
    with patch.object(log_sources, "find_instance_log_dir", return_value=renamed_away):
        restarts = restart_log_dirs(serve_dir, 1)

    assert [(p.parent.name, p.name) for p, _ in found] == [("3", "main.log")]
    assert restarts == {}


def test_an_uncapped_log_is_written_exactly_as_before(tmp_path: Path):
    """A budget of 0 leaves no trace of the mechanism: one file, byte for byte
    what the plain line-buffered open it stands in for would write."""
    written = ["a\n", "b" * 5000 + "\n", "no newline at the end"]
    plain = tmp_path / "plain.log"
    with open(plain, "w", buffering=1, encoding="utf-8") as f:
        f.writelines(written)

    head = _restart_dir(tmp_path) / "main.log"
    with CappedLogWriter(head, max_bytes=0) as writer:
        writer.writelines(written)

    assert head.read_bytes() == plain.read_bytes()
    assert [p.name for p in head.parent.iterdir()] == ["main.log"]


def test_reopening_a_capped_log_continues_where_it_stopped(tmp_path: Path):
    """A worker restart adopts the log: the frozen head stays frozen, new
    output lands in the shard being written, and the dropped-bytes tally keeps
    counting up from where the previous process left it."""
    head = _restart_dir(tmp_path) / "main.log"
    with CappedLogWriter(head, **_TINY_CAP) as writer:
        writer.writelines(_numbered_lines(0, 40))
    newest = newest_segment_log_path(head)
    omitted = _omitted_bytes(head)

    with CappedLogWriter(head, append=True, **_TINY_CAP) as writer:
        writer.write("after\n")
    assert newest.read_text().endswith("line039\nafter\n")
    # What a resume reads back has to come from here too: the head's last line
    # stopped being the log's last line long ago.
    assert newest_segment_log_path(head).read_text().endswith("line039\nafter\n")

    with CappedLogWriter(head, append=True, **_TINY_CAP) as writer:
        writer.writelines(_numbered_lines(40, 80))
    assert head.read_text() == "line000\nline001\nline002\n"
    assert _omitted_bytes(head) > omitted

    # Every byte ever written is either still on disk or counted as dropped.
    # A tally that restarted at zero on reopening would lose the difference,
    # and the marker would understate the hole it describes.
    written = sum(
        len(line)
        for line in _numbered_lines(0, 40) + ["after\n"] + _numbered_lines(40, 80)
    )
    kept = head.stat().st_size + sum(
        p.stat().st_size for p in tail_shard_log_paths(head)
    )
    assert kept + _omitted_bytes(head) == written


def test_a_rewritten_log_does_not_begin_in_the_middle(tmp_path: Path):
    """Starting a log over retires the previous one's parts too: a fresh head
    beside an older run's tail reads as a log missing its first page."""
    head = _restart_dir(tmp_path) / "main.log"
    with CappedLogWriter(head, **_TINY_CAP) as writer:
        writer.writelines(_numbered_lines(0, 40))

    with CappedLogWriter(head, **_TINY_CAP) as writer:
        writer.write("fresh\n")

    assert [p.name for p in head.parent.iterdir()] == ["main.log"]
    assert head.read_text() == "fresh\n"


@pytest.mark.parametrize("head_bytes", [0, 1])
def test_a_small_head_does_not_cut_the_tail_into_a_file_per_write(
    head_bytes, tmp_path: Path
):
    """Shards sized by so small a head would each take one write, so the tail
    is cut by the budget instead: never more than 64. Even a head of 0 keeps
    the first line, since an empty head reads as an empty log."""
    head = _restart_dir(tmp_path) / "main.log"
    with CappedLogWriter(head, max_bytes=6400, head_bytes=head_bytes) as writer:
        writer.writelines(_numbered_lines(0, 1000))

    shards = tail_shard_log_paths(head)
    assert head.read_text() == "line000\n"
    assert 1 < len(shards) <= 64
    assert shards[-1].read_text().endswith("line999\n")
    # Each segment rolls on the write after it fills, so may hold one more line.
    assert sum(p.stat().st_size for p in [head, *shards]) <= 6400 + 65 * 8


def test_a_capped_log_rolls_between_lines_and_stays_closed(tmp_path: Path):
    """print() writes a line and its newline separately, and a runtime sends a
    long line in pieces: a roll between them counts one line twice, in two
    files. A line that never ends -- a progress bar redrawn with '\\r' -- still
    rolls, a bounded way past the size. And a late write to a closed log raises
    as a closed file's would, rather than opening a shard behind it."""
    head = _restart_dir(tmp_path) / "main.log"
    with patch.object(log_sources, "_MAX_OPEN_LINE_BYTES", 40):
        writer = CappedLogWriter(head, **_TINY_CAP)
        for line in _numbered_lines(0, 30):
            writer.write(line[:-1])
            writer.write("\n")
        assert all(
            p.read_text().endswith("\n") for p in [head, *tail_shard_log_paths(head)]
        )

        for percent in range(100):
            writer.write(f"\r{percent:02d}%")
        # A shard's 20 bytes, the 40 it may run on, and the write that crossed.
        assert all(p.stat().st_size <= 64 for p in tail_shard_log_paths(head))

        writer.write("\r" + "9" * 70)
        shards = tail_shard_log_paths(head)
        writer.close()
        with pytest.raises(ValueError):
            writer.write("late\n")
    assert tail_shard_log_paths(head) == shards


@pytest.mark.parametrize(
    "failing, cap",
    # Opening is tried under a budget that drops nothing, so a gap would stay.
    [
        ("count", _TINY_CAP),
        ("remove", _TINY_CAP),
        ("open", {"max_bytes": 1000, "head_bytes": 20}),
    ],
    ids=["count", "remove", "open"],
)
def test_a_capped_log_numbers_its_shards_without_a_gap(failing, cap, tmp_path: Path):
    """A follower moves on to the next shard number, and the marker stands in
    for one unbroken run of dropped lines. A shard that fails to go keeps every
    newer one with it, and one that fails to open keeps its number for the
    next try, so the numbers never skip and every byte is kept or counted."""
    head = _restart_dir(tmp_path) / "main.log"
    count_lines, open_file = log_sources._count_lines, CappedLogWriter._open
    unlink = Path.unlink
    refused = []

    def count_refusing_the_first(path):
        if path.name == "main.log.1":
            raise OSError("busy")
        return count_lines(path)

    def remove_refusing_the_first(path, missing_ok=False):
        if path.name == "main.log.1":
            raise OSError("busy")
        return unlink(path, missing_ok=missing_ok)

    def open_refusing_once(writer, path, append):
        if path.name == "main.log.3" and not refused:
            refused.append(path)
            raise OSError("too many open files")
        return open_file(writer, path, append)

    failure = {
        "count": patch.object(log_sources, "_count_lines", count_refusing_the_first),
        "remove": patch.object(Path, "unlink", remove_refusing_the_first),
        "open": patch.object(CappedLogWriter, "_open", open_refusing_once),
    }[failing]
    raised = 0
    with failure, CappedLogWriter(head, **cap) as writer:
        for line in _numbered_lines(0, 60):
            try:
                writer.write(line)
            except OSError:
                raised += 1

    numbers = [int(p.name.rsplit(".", 1)[1]) for p in tail_shard_log_paths(head)]
    assert numbers == list(range(numbers[0], numbers[0] + len(numbers)))
    assert raised == (1 if failing == "open" else 0)
    # Nothing leaves uncounted, whichever step refused. A shard counted in is
    # no longer part of the log, even while its removal keeps failing.
    counts = log_sources.read_marker_counts(marker_log_path(head))
    dropped, omitted = (
        (counts.dropped_shards, counts.omitted_bytes) if counts else (0, 0)
    )
    shards = zip(numbers, tail_shard_log_paths(head))
    kept = head.stat().st_size
    kept += sum(p.stat().st_size for number, p in shards if number > dropped)
    assert kept + omitted == (60 - raised) * 8


def test_a_capped_log_stands_in_for_the_streams_it_replaces(tmp_path: Path):
    """It becomes sys.stdout and sys.stderr of a serving process: any thread
    may print while another's write rotates the file, and some libraries write
    bytes to .buffer, splitting a character across two writes. Every byte is
    still kept or counted, and every character arrives whole."""
    head = _restart_dir(tmp_path) / "main.log"
    batches = [
        [f"加{line}" for line in _numbered_lines(i * 250, (i + 1) * 250)]
        for i in range(8)
    ]
    encoded = "加载完成\n".encode()
    errors = []
    # A batch is over within a thread's first time slice unless they all start
    # together.
    start = threading.Barrier(len(batches))

    def emit(writer, batch):
        try:
            start.wait()
            # Bytes, each line split inside its first character; they land
            # through the text side, so its rotation is raced all the same.
            for line in batch:
                data = line.encode()
                writer.buffer.write(data[:1])
                writer.buffer.write(data[1:])
        except Exception as e:
            errors.append(e)

    switch_interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        with CappedLogWriter(head, max_bytes=2000, head_bytes=100) as writer:
            assert isinstance(writer, io.TextIOBase)
            writer.buffer.write(encoded[:2])
            writer.buffer.write(encoded[2:])
            threads = [
                threading.Thread(target=emit, args=(writer, batch)) for batch in batches
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
    finally:
        sys.setswitchinterval(switch_interval)

    assert errors == []
    segments = [head, *tail_shard_log_paths(head)]
    assert head.read_text(encoding="utf-8").startswith("加载完成\n")
    assert all("\ufffd" not in p.read_text(encoding="utf-8") for p in segments)
    written = len(encoded) + sum(
        len(line.encode()) for batch in batches for line in batch
    )
    kept = sum(p.stat().st_size for p in segments)
    assert kept + _omitted_bytes(head) == written


def test_a_capped_log_takes_writes_that_come_back_while_it_rotates(tmp_path: Path):
    """A spawned serving process sets up logging inside the redirect, so the
    root handler writes to this very object, and so does a signal handler that
    logs from inside the write it interrupted. Neither may deadlock or recurse,
    and the warning a failed rotation logs must not wait on the writer's lock,
    which a handler on another thread may be queued for."""
    head = _restart_dir(tmp_path) / "main.log"
    writer = CappedLogWriter(head, max_bytes=200, head_bytes=20)
    writer.writelines(_numbered_lines(0, 100))
    writer.write("prepare segment rollover\n")
    lock_free_while_logging = []
    probing = threading.Event()

    def warning(message):
        lock_free_while_logging.append(not writer._lock._is_owned())
        if not probing.is_set():
            probing.set()
            other = threading.Thread(
                target=writer.write, args=("other\n",), daemon=True
            )
            other.start()
            other.join(timeout=2)
            lock_free_while_logging.append(not other.is_alive())
        # What a handler bound to the writer does with a record, minus the
        # handler's own lock, which a stuck thread would hold at exit too.
        writer.write(f"{message}\n")

    def interrupted_count(path):
        # Two writes, so the second finds the fresh shard already full.
        writer.write("interrupted, and written past the shard size\n")
        writer.write("interrupted again\n")
        raise OSError("gone")

    open_shard = writer._open

    def interrupted_open(path, append):
        if not interrupted_opens:
            interrupted_opens.append(path)
            writer.write("interrupted while the next shard opens\n")
        return open_shard(path, append)

    interrupted_opens = []

    thread = threading.Thread(target=writer.write, args=("line100\n",), daemon=True)
    with (
        patch("gpustack.worker.log_sources.logger.warning", side_effect=warning),
        patch(
            "gpustack.worker.log_sources._count_lines", side_effect=interrupted_count
        ),
        patch.object(writer, "_open", side_effect=interrupted_open),
    ):
        thread.start()
        thread.join(timeout=10)

    stuck = thread.is_alive()
    if stuck:
        # The stuck thread holds the lock for good; closing on finalization
        # would wait on it and hang the run instead of failing this test.
        writer.close = lambda: None
    assert not stuck
    writer.close()
    assert lock_free_while_logging and all(lock_free_while_logging)
    logged = "".join(p.read_text() for p in [head, *tail_shard_log_paths(head)])
    assert "Failed to drop tail shard" in logged and "interrupted again\n" in logged
    assert "interrupted while the next shard opens\n" in logged
    assert "line100\n" in logged


def test_a_write_interrupting_a_flush_leaves_its_warnings_for_later(tmp_path: Path):
    """A signal handler can write while a flush holds the writer's lock. A
    warning still queued then waits for the lock to go, like any other."""
    head = _restart_dir(tmp_path) / "main.log"
    writer = CappedLogWriter(head, **_TINY_CAP)
    writer._warnings.append("a warning still queued")
    shard = writer._file
    held = []

    class InterruptedWhileFlushing:
        def flush(self):
            writer.write("written from a signal handler\n")
            shard.flush()

        def __getattr__(self, name):
            return getattr(shard, name)

    with patch(
        "gpustack.worker.log_sources.logger.warning",
        side_effect=lambda message: held.append(writer._lock._is_owned()),
    ):
        with patch.object(writer, "_file", InterruptedWhileFlushing()):
            writer.flush()
        writer.close()

    assert held == [False]


def test_a_capped_log_loses_no_warning_to_a_write_that_fails(tmp_path: Path):
    """A rotation's warning waits for the lock to be released. The write that
    rotated failing after it -- a disk full once the drop failed -- must not
    take the warning down with it."""
    head = _restart_dir(tmp_path) / "main.log"
    writer = CappedLogWriter(head, **_TINY_CAP)
    writer.writelines(_numbered_lines(0, 15))

    with (
        patch("gpustack.worker.log_sources.logger.warning") as warning,
        patch("gpustack.worker.log_sources._count_lines", side_effect=OSError("gone")),
        pytest.raises(UnicodeEncodeError),
    ):
        # Rolls, fails to drop the oldest shard, then fails to encode.
        writer.write("\ud800\n")
    writer.close()

    assert "Failed to drop tail shard" in warning.call_args.args[0]


@pytest.mark.asyncio
async def test_following_a_capped_log_crosses_a_rotation(tmp_path: Path):
    """A follower pinned to one shard goes quiet exactly when the log is
    busiest. Every line has to arrive, once, in order, across the rotations."""
    head = _restart_dir(tmp_path) / "main.log"
    # Room for nine shards, so the rotations under test drop nothing.
    writer = CappedLogWriter(head, max_bytes=200, head_bytes=20)
    writer.writelines(_numbered_lines(0, 5))

    stop_event = asyncio.Event()
    received = []

    async def follow():
        options = LogOptions(tail=-1, follow=True, stop_event=stop_event)
        async for line in log_generator(str(head), options):
            received.append(line)

    async def until(count: int):
        for _ in range(100):
            if len(received) >= count:
                return
            await asyncio.sleep(0.05)

    task = asyncio.create_task(follow())
    try:
        await until(5)
        writer.writelines(_numbered_lines(5, 20))
        await until(20)
        # Asserted while the stream is still open: a follower that only catches
        # up once the log is closed is not following it.
        assert received == _numbered_lines(0, 20)
    finally:
        stop_event.set()
        writer.close()
        await task


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "written, start, first",
    [
        (5, lambda head: tail_shard_log_paths(head)[0], "line003\n"),
        # Never removed, so it cannot tell by itself that its successor went.
        (2, lambda head: head, "line000\n"),
        # A listing that caught the cap mid-roll can end at the marker.
        (20, marker_log_path, "... 48 bytes / 6 lines omitted"),
    ],
    ids=["shard", "head", "marker"],
)
async def test_a_follower_left_behind_by_the_cap_catches_up(
    tmp_path: Path, written, start, first
):
    """A follower a whole budget behind -- a slow client -- finds the shards
    after its own already dropped. It goes on from the oldest one left rather
    than waiting forever for one that will never exist again."""
    head = _restart_dir(tmp_path) / "main.log"
    writer = CappedLogWriter(head, **_TINY_CAP)
    writer.writelines(_numbered_lines(0, written))
    stop_event = asyncio.Event()
    follower = log_generator(
        str(start(head)), LogOptions(tail=-1, follow=True, stop_event=stop_event)
    )

    received = [await asyncio.wait_for(follower.__anext__(), 1)]
    writer.writelines(_numbered_lines(written, 60))
    try:
        while received[-1] != "line059\n":
            received.append(await asyncio.wait_for(follower.__anext__(), 2))
    finally:
        stop_event.set()
        writer.close()
        await follower.aclose()

    assert received[0].startswith(first) and received[-1] == "line059\n"


@pytest.mark.asyncio
async def test_a_tail_reaches_back_across_a_roll(tmp_path: Path):
    """Right after a roll the newest shard holds a line or two, and the rest of
    the tail is behind it. Followed, the tail goes on exactly where it stopped:
    nothing twice, nothing skipped."""
    head = _restart_dir(tmp_path) / "main.log"
    writer = CappedLogWriter(head, max_bytes=1000, head_bytes=20)
    writer.writelines(_numbered_lines(0, 10))
    assert tail_shard_log_paths(head)[-1].read_text() == "line009\n"
    stop_event = asyncio.Event()
    tail = tail_log_generator(
        [head, *tail_shard_log_paths(head)],
        LogOptions(tail=5, follow=True, stop_event=stop_event),
    )
    received = []

    async def until(lines: int):
        while "".join(received).count("\n") < lines:
            item = await asyncio.wait_for(tail.__anext__(), 2)
            received.append(item.decode() if isinstance(item, bytes) else item)

    try:
        await until(5)
        writer.writelines(_numbered_lines(10, 12))
        await until(7)
    finally:
        stop_event.set()
        writer.close()
        await tail.aclose()

    assert "".join(received) == "".join(_numbered_lines(5, 12))


@pytest.mark.asyncio
async def test_a_source_is_followed_only_where_it_is_still_being_written(
    tmp_path: Path,
):
    """A group is read in order, so following a file that is already finished
    never ends and starves the rest of the group."""
    older = tmp_path / "1.log"
    older.write_text("old0\nold1\n", encoding="utf-8")
    newer = tmp_path / "1.0.log"
    newer.write_text("new0\n", encoding="utf-8")

    stop_event = asyncio.Event()
    received = []

    async def read():
        options = LogOptions(tail=-1, follow=True, stop_event=stop_event)
        group = [str(older), str(newer)]
        async for line in merged_log_generator([group], options, stop_event):
            received.append(line)

    task = asyncio.create_task(read())
    try:
        for _ in range(60):
            if len(received) >= 3:
                break
            await asyncio.sleep(0.05)
        assert received == ["old0\n", "old1\n", "new0\n"]
    finally:
        stop_event.set()
        await task


def test_a_sidecar_named_with_digits_is_not_read_as_another_instance():
    """`1.container.2.3.log` ends in `.2.3.log`; a pattern anchored only at the
    tail reads it as instance 2's main log, crossing instances."""
    path = Path("/serve/1.container.2.3.log")
    parsed = parse_serve_log_path(path)

    assert parsed.model_instance_id == 1
    assert parsed.kind is ServeLogKind.SIDECAR
    assert extract_restart_count(path) is None


@pytest.mark.asyncio
async def test_log_discovery_spans_both_layouts_and_rejects_id_prefixes(
    tmp_path: Path,
):
    """Both layouts are found together, and neither 12945 nor 29450 leaks in:
    their ids contain 2945's digits, so only the parsed id decides."""
    serve_dir = _write_serve_logs(
        tmp_path,
        "2945.log",
        "2945.1.log",
        "2945.container.1.log",
        "2945.container.ray-head.1.log",
        "12945.2.log",
        "29450.2.log",
        "12945.container.2.log",
    )
    _write_restart_logs(
        serve_dir, "qwen3-6-35b", 2945, 2, "main.log", "container.log", SIDECAR_LOG
    )
    _write_restart_logs(serve_dir, "other", 12945, 2, "main.log")

    main_logs = await get_all_log_files(serve_dir, 2945, container=False)
    container_logs = await get_all_log_files(serve_dir, 2945, container=True)
    sidecar_logs = await get_all_log_files(
        serve_dir, 2945, container=True, container_name="ray-head"
    )

    assert [str(f.relative_to(serve_dir)) for f in main_logs] == [
        "2945.log",
        "2945.1.log",
        "qwen3-6-35b.2945/2/main.log",
    ]
    assert [str(f.relative_to(serve_dir)) for f in container_logs] == [
        "2945.container.1.log",
        "qwen3-6-35b.2945/2/container.log",
    ]
    assert [str(f.relative_to(serve_dir)) for f in sidecar_logs] == [
        "2945.container.ray-head.1.log",
        f"qwen3-6-35b.2945/2/{SIDECAR_LOG}",
    ]
    assert await resolve_restart_count(serve_dir, 2945, previous=False) == 2
    assert await resolve_restart_count(serve_dir, 2945, previous=True) == 1


@pytest.mark.parametrize(
    "instance_name, expected",
    [
        ("qwen3-0-6b-ab12x", "qwen3-0-6b-ab12x"),
        # A model name may hold a dot; leaving it in would add a segment and
        # make the file name impossible to read back.
        ("qwen3.6-35b-a3b-fp8-3-sn20w", "qwen3-6-35b-a3b-fp8-3-sn20w"),
        ("has space", "has-space"),
        ("has/slash", "has-slash"),
        ("中文模型-ab12x", "-----ab12x"),
        # No length limit of its own, so the file name imposes one.
        ("z" * 300, "z" * 96),
    ],
)
def test_instance_name_sanitizing(instance_name, expected):
    sanitized = sanitize_instance_name(instance_name)

    assert sanitized == expected
    assert "." not in sanitized
    assert len(sanitized) <= 96


def test_a_sidecar_name_cannot_lead_out_of_the_restart_directory(tmp_path: Path):
    """The runtime names a sidecar, so its name is not this process's to trust:
    interpolated raw, one holding a separator would place the log elsewhere."""
    restart_dir = restart_log_dir(tmp_path, "qwen", 1, 0)

    path = sidecar_container_log_path(tmp_path, "qwen", 1, "../../etc/ray", 0)

    assert path.parent == restart_dir
    assert path.name == "container.------etc-ray.log"


def test_a_name_with_nothing_usable_falls_back_to_a_bare_id(tmp_path: Path):
    """An empty name would leave a leading dot the grammar rejects, so such an
    instance is filed under its id alone."""
    assert instance_log_dir(tmp_path, "...", 42).name == "---.42"

    path = main_log_path(tmp_path, "", 42, 7)
    assert path.parent.parent.name == "42"
    assert parse_serve_log_path(path) is not None


def test_write_side_files_logs_under_a_directory_named_for_the_instance(
    tmp_path: Path,
):
    """The point of #5858: `ls` on the serve directory alone says which
    deployment is which, one line each however many logs it has."""
    serve_dir = tmp_path / "serve"
    manager, _clients = _build_serve_manager()
    manager._serve_log_dir = str(serve_dir)
    model_instance = new_model_instance(
        1, "qwen3.6-35b-sn20w", 1, worker_id=1, state=ModelInstanceStateEnum.RUNNING
    )
    model_instance.restart_count = 5

    main = Path(manager._get_numbered_log_path(model_instance))
    container = container_log_path(serve_dir, model_instance.name, 1, 5)
    sidecar = sidecar_container_log_path(serve_dir, model_instance.name, 1, "ray", 5)

    for path, expected in (
        (main, "qwen3-6-35b-sn20w.1/5/main.log"),
        (container, "qwen3-6-35b-sn20w.1/5/container.log"),
        (sidecar, "qwen3-6-35b-sn20w.1/5/container.ray.log"),
    ):
        assert str(path.relative_to(serve_dir)) == expected
        assert parse_serve_log_path(path).model_instance_id == 1


def test_adoption_migrates_flat_logs_into_the_instance_directory(tmp_path: Path):
    """Adoption is where an earlier release's files catch up with the layout.
    Another instance's files, and names the grammar cannot read, stay put."""
    serve_dir = _write_serve_logs(
        tmp_path,
        "1.4.log",
        "1.container.4.log",
        "1.container.ray-head.4.log",
        "2.4.log",
        "1.log.tmp",
    )
    manager, _clients = _build_serve_manager()
    manager._serve_log_dir = str(serve_dir)
    model_instance = new_model_instance(
        1, "qwen3-0.6b", 1, worker_id=1, state=ModelInstanceStateEnum.RUNNING
    )
    model_instance.restart_count = 5

    with patch.object(manager, "_start_container_log_persistence"):
        manager._ensure_container_log_persistence(model_instance)

    assert sorted(p.name for p in serve_dir.iterdir()) == [
        "1.log.tmp",
        "2.4.log",
        "qwen3-0-6b.1",
    ]
    moved = restart_log_dir(serve_dir, "qwen3-0.6b", 1, 4)
    assert sorted(p.name for p in moved.iterdir()) == [
        "container.log",
        SIDECAR_LOG,
        "main.log",
    ]


def test_adoption_renames_the_directory_when_the_instance_is_renamed(tmp_path: Path):
    """One rename moves every restart with it, so history does not split
    across the name the instance used to have -- including when a pre-v2.2.0
    log is filed under the new name on the same pass."""
    serve_dir = _write_serve_logs(tmp_path, "1.log")
    _write_restart_logs(serve_dir, "old-name", 1, 4, "main.log")
    _write_restart_logs(serve_dir, "old-name", 1, 5, "main.log")
    manager, _clients = _build_serve_manager()
    manager._serve_log_dir = str(serve_dir)
    model_instance = new_model_instance(
        1, "new-name", 1, worker_id=1, state=ModelInstanceStateEnum.RUNNING
    )
    model_instance.restart_count = 6

    with patch.object(manager, "_start_container_log_persistence"):
        manager._ensure_container_log_persistence(model_instance)

    assert [p.name for p in serve_dir.iterdir()] == ["new-name.1"]
    assert sorted(p.name for p in (serve_dir / "new-name.1").iterdir()) == [
        "4",
        "5",
        "6",
    ]


def test_adoption_leaves_a_move_target_that_already_exists(tmp_path: Path):
    """Moving onto an existing file would destroy it, so the flat one stays
    where it is; the reader finds both."""
    serve_dir = _write_serve_logs(tmp_path, "1.4.log")
    _write_restart_logs(serve_dir, "qwen3-0-6b", 1, 4, "main.log")
    target = restart_log_dir(serve_dir, "qwen3-0-6b", 1, 4) / "main.log"
    target.write_text("newer", encoding="utf-8")
    manager, _clients = _build_serve_manager()
    manager._serve_log_dir = str(serve_dir)
    model_instance = new_model_instance(
        1, "qwen3-0.6b", 1, worker_id=1, state=ModelInstanceStateEnum.RUNNING
    )
    model_instance.restart_count = 5

    with patch.object(manager, "_start_container_log_persistence"):
        manager._ensure_container_log_persistence(model_instance)

    assert sorted(p.name for p in serve_dir.iterdir()) == ["1.4.log", "qwen3-0-6b.1"]
    assert target.read_text(encoding="utf-8") == "newer"


@pytest.mark.parametrize("restart_count", [0, 3], ids=["purge", "retention"])
def test_a_log_directory_that_cannot_be_listed_does_not_stop_a_start(
    restart_count, tmp_path: Path
):
    """Cleanup runs ahead of every start. A listing that fails -- a directory
    removed underneath it, a stale NFS handle -- costs an error line, not the
    start."""
    manager, _clients = _build_serve_manager()
    manager._serve_log_dir = str(_write_serve_logs(tmp_path, "1.2.log"))

    with patch(
        "gpustack.worker.serve_manager.flat_instance_logs",
        side_effect=OSError("stale file handle"),
    ):
        manager._cleanup_old_logs(1, restart_count)


def test_cleanup_leaves_unreadable_and_other_instances_names_alone(tmp_path: Path):
    """Retention only removes what it can place in a restart; another
    instance, a download log or an unreadable name is not ours to delete."""
    serve_dir = _write_serve_logs(
        tmp_path,
        "2945.0.log",
        "2945.1.log",
        "12945.0.log",
        "model_file_2945.download.log",
        "2945.log.tmp",
    )
    _write_restart_logs(serve_dir, "qwen3-6-35b", 2945, 0, "main.log")
    _write_restart_logs(serve_dir, "qwen3-6-35b", 2945, 2, "main.log")
    _write_restart_logs(serve_dir, "other", 12945, 0, "main.log")
    # A directory that names no restart cannot be outside the window either.
    (serve_dir / "qwen3-6-35b.2945" / "scratch").mkdir()

    manager, _clients = _build_serve_manager()
    manager._serve_log_dir = str(serve_dir)

    manager._cleanup_old_logs(2945, 2)

    assert sorted(p.name for p in serve_dir.iterdir()) == [
        "12945.0.log",
        "2945.1.log",
        "2945.log.tmp",
        "model_file_2945.download.log",
        "other.12945",
        "qwen3-6-35b.2945",
    ]
    assert sorted(p.name for p in (serve_dir / "qwen3-6-35b.2945").iterdir()) == [
        "2",
        "scratch",
    ]


def test_purge_leaves_unreadable_and_other_instances_names_alone(tmp_path: Path):
    """The fresh-start purge takes everything for the id, in either layout, and
    nothing else."""
    serve_dir = _write_serve_logs(
        tmp_path,
        "2945.log",
        "2945.0.log",
        "2945.container.0.log",
        "12945.0.log",
        "model_file_2945.download.log",
        "2945.log.tmp",
    )
    _write_restart_logs(serve_dir, "qwen3-6-35b", 2945, 0, "main.log", SIDECAR_LOG)
    _write_restart_logs(serve_dir, "other", 12945, 0, "main.log")

    manager, _clients = _build_serve_manager()
    manager._serve_log_dir = str(serve_dir)

    manager._cleanup_old_logs(2945, 0)

    assert sorted(p.name for p in serve_dir.iterdir()) == [
        "12945.0.log",
        "2945.log.tmp",
        "model_file_2945.download.log",
        "other.12945",
    ]


def test_cleanup_old_logs_keeps_only_current_and_previous_restart(tmp_path: Path):
    """Keep main/container logs for R and R-1; delete older restart_count files.
    A pre-v2.2.0 {id}.log counts as restart 0, so it goes with the rest."""
    serve_dir = tmp_path / "serve"
    serve_dir.mkdir(parents=True)
    mid = 42
    for name in (
        f"{mid}.log",
        f"{mid}.0.log",
        f"{mid}.1.log",
        f"{mid}.2.log",
        f"{mid}.container.0.log",
        f"{mid}.container.1.log",
        f"{mid}.container.2.log",
    ):
        (serve_dir / name).write_text("x", encoding="utf-8")

    manager, _clients = _build_serve_manager()
    manager._serve_log_dir = str(serve_dir)

    manager._cleanup_old_logs(mid, 2)

    remaining = sorted(p.name for p in serve_dir.iterdir())
    assert remaining == [
        f"{mid}.1.log",
        f"{mid}.2.log",
        f"{mid}.container.1.log",
        f"{mid}.container.2.log",
    ]


@pytest.mark.parametrize("delete_instance", [False, True])
def test_worker_registers_and_retires_managed_engine_archives(
    tmp_path, delete_instance
):
    manager, _clients = _build_serve_manager(worker_id=1)
    serve_dir = tmp_path / "serve"
    manager._serve_log_dir = str(serve_dir)
    manager._log_export = EngineLogExport(tmp_path)
    instance = new_model_instance(19, "managed", 5, worker_id=1)
    instance.cluster_id = 2
    instance.restart_count = 4
    instance.distributed_servers = DistributedServers(
        orchestration_mode="managed", workloads=[]
    )
    manager._record_log_sources(instance)
    aliases = tmp_path / "engine-export/archives"
    assert not aliases.exists()

    instance.distributed_servers.workloads = [
        ModelInstanceWorkload(**new_model_instance_workload(name=name, dp_rank=rank))
        for rank, name in enumerate(("engine-a", "engine-b"))
    ]
    manager._record_log_sources(instance)
    alias = next(aliases.iterdir())
    assert alias.name.startswith("2.1.5.19.4.engine.")
    for name, archive in log_sources.engine_log_targets(instance, 1):
        path = (
            container_log_path(serve_dir, instance.name, instance.id, 4)
            if archive is None
            else sidecar_container_log_path(
                serve_dir, instance.name, instance.id, archive, 4
            )
        )
        path.write_text(name)
        assert (alias / path.name).read_text() == name

    manager._cleanup_old_logs(instance.id, 5)
    assert 4 in restart_log_dirs(serve_dir, instance.id)
    engine_log = container_log_path(serve_dir, instance.name, instance.id, 4)
    with engine_log.open("a") as stream:
        stream.write("\nERROR final engine error\n")
    if delete_instance:
        manager._purge_instance_logs(instance.id)
    else:
        manager._cleanup_old_logs(instance.id, 6)
    assert not restart_log_dirs(serve_dir, instance.id)
    assert not engine_log.exists()
    assert (
        alias / "container.log"
    ).read_text() == "engine-a\nERROR final engine error\n"


def test_cleanup_old_logs_restart_zero_purges_all(tmp_path: Path):
    """Fresh start (restart_count 0) removes every log for the id, incl. sidecar
    and {id}.log, but leaves other instances' and model-file download logs."""
    serve_dir = tmp_path / "serve"
    serve_dir.mkdir(parents=True)
    mid, other = 7, 8
    for name in (
        f"{mid}.log",
        f"{mid}.0.log",
        f"{mid}.container.1.log",
        f"{mid}.container.ray-head.0.log",
        f"{other}.log",
        f"{other}.0.log",
        f"model_file_{mid}.download.log",
    ):
        (serve_dir / name).write_text("x", encoding="utf-8")

    manager, _clients = _build_serve_manager()
    manager._serve_log_dir = str(serve_dir)

    manager._cleanup_old_logs(mid, 0)

    remaining = sorted(p.name for p in serve_dir.iterdir())
    assert remaining == [
        f"{other}.0.log",
        f"{other}.log",
        f"model_file_{mid}.download.log",
    ]


def test_cleanup_old_logs_keeps_legacy_main_log_as_previous_restart(tmp_path: Path):
    """At R==1 the kept window is {1, 0}, so a legacy {id}.log survives as the
    previous restart alongside the numbered logs."""
    serve_dir = _write_serve_logs(tmp_path, "1.log", "1.1.log", "1.container.1.log")

    manager, _clients = _build_serve_manager()
    manager._serve_log_dir = str(serve_dir)

    manager._cleanup_old_logs(1, 1)

    remaining = sorted(p.name for p in serve_dir.iterdir())
    assert remaining == ["1.1.log", "1.container.1.log", "1.log"]


def test_permanent_teardown_purges_logs_but_restart_keeps_them(tmp_path: Path):
    """A permanent teardown (delete_logs=True, used by the reap) removes the
    instance's serve logs so a reused id can't inherit them; a restart (default
    stop) keeps them for the log viewer."""
    serve_dir = tmp_path / "serve"
    serve_dir.mkdir(parents=True)
    log = serve_dir / "1.container.ray-head.0.log"
    log.write_text("x", encoding="utf-8")

    manager, _clients = _build_serve_manager(worker_id=1)
    manager._serve_log_dir = str(serve_dir)
    manager._config.data_dir = str(tmp_path)
    checkpoint = tmp_path / "engine-sleep" / "1.json"
    checkpoint.parent.mkdir()
    checkpoint.write_text("old generation", encoding="utf-8")
    model_instance = new_model_instance(
        1, "qwen3-0.6b", 1, worker_id=1, state=ModelInstanceStateEnum.RUNNING
    )

    with (
        patch("gpustack.worker.serve_manager.logger"),
        patch("gpustack.worker.serve_manager.delete_workload"),
        patch.object(manager, "_stop_container_log_persistence"),
        patch.object(manager, "_is_provisioning", return_value=False),
    ):
        # Restart-style stop keeps the logs.
        manager._stop_model_instance(model_instance)
        assert log.exists()
        assert not checkpoint.exists()

        # Permanent teardown removes them.
        manager._stop_model_instance(model_instance, delete_logs=True)
        assert not log.exists()


def test_reap_stale_instance_purges_logs(tmp_path: Path):
    """Reaping an instance the server no longer reports (a dropped DELETED) must
    also remove its serve logs, {id}.log included, mirroring the DELETED
    handler."""
    serve_dir = _write_serve_logs(tmp_path, "1.container.ray-head.0.log", "1.log")

    manager, clientset = _build_serve_manager(worker_id=1)
    manager._serve_log_dir = str(serve_dir)
    stale = new_model_instance(
        1, "qwen3-0.6b", 1, worker_id=1, state=ModelInstanceStateEnum.RUNNING
    )
    manager._model_instance_by_instance_id[stale.id] = stale
    clientset.model_instances.list.return_value = SimpleNamespace(items=[])

    with (
        patch("gpustack.worker.serve_manager.logger"),
        patch("gpustack.worker.serve_manager.delete_workload"),
        patch.object(manager, "_stop_container_log_persistence"),
        patch.object(manager, "_is_provisioning", return_value=False),
    ):
        manager.sync_model_instances_state()

    assert sorted(p.name for p in serve_dir.iterdir()) == []


def test_reap_confirmation_skips_when_authoritative_fetch_still_has_instance():
    """A cache read momentarily missing an instance (e.g. mid-reconnect, before
    the watch replay repopulates) must not reap it: the authoritative
    confirmation fetch still lists it, so it is a false positive and the live
    workload is left alone."""
    manager, clientset = _build_serve_manager(worker_id=1)
    mi = new_model_instance(
        1, "qwen3-0.6b", 1, worker_id=1, state=ModelInstanceStateEnum.RUNNING
    )
    manager._model_instance_by_instance_id[mi.id] = mi
    # First (cache) read misses it -> reap candidate; the authoritative
    # confirmation fetch still has it -> not stale.
    clientset.model_instances.list.side_effect = [
        SimpleNamespace(items=[]),
        SimpleNamespace(items=[mi]),
    ]

    with (
        patch("gpustack.worker.serve_manager.logger"),
        patch.object(manager, "_stop_model_instance") as stop_model_instance,
        patch.object(manager, "_is_provisioning", return_value=False),
        patch(
            "gpustack.worker.serve_manager.get_workload",
            return_value=SimpleNamespace(state=WorkloadStatusStateEnum.INITIALIZING),
        ),
    ):
        manager.sync_model_instances_state()

    stop_model_instance.assert_not_called()
    # Cache read plus exactly one authoritative confirmation fetch.
    assert clientset.model_instances.list.call_count == 2
    confirm_call = clientset.model_instances.list.call_args_list[1]
    assert confirm_call.kwargs.get("params") == {
        "assigned_worker_id": 1,
        "page": -1,
    }
    assert confirm_call.kwargs.get("use_cache") is False


def test_reap_confirmation_reaps_when_missing_from_authoritative_fetch():
    """When an instance is absent from both the cache read and the authoritative
    confirmation fetch, it is genuinely gone and gets reaped."""
    manager, clientset = _build_serve_manager(worker_id=1)
    stale = new_model_instance(
        1, "qwen3-0.6b", 1, worker_id=1, state=ModelInstanceStateEnum.RUNNING
    )
    manager._model_instance_by_instance_id[stale.id] = stale
    clientset.model_instances.list.side_effect = [
        SimpleNamespace(items=[]),
        SimpleNamespace(items=[]),
    ]

    with (
        patch("gpustack.worker.serve_manager.logger"),
        patch.object(manager, "_stop_model_instance") as stop_model_instance,
        patch.object(manager, "_is_provisioning", return_value=False),
    ):
        manager.sync_model_instances_state()

    stop_model_instance.assert_called_once_with(stale, delete_logs=True)
    # Cache read plus the authoritative confirmation fetch before reaping.
    assert clientset.model_instances.list.call_count == 2


def test_ghost_in_cache_not_reconciled_when_backstop_disabled():
    """With the periodic reconciliation disabled (default), an instance present
    in both local state and the watch cache but gone from DB is not a
    `local - cache` reap candidate, so the sync trusts the cache and takes no
    DB round trip."""
    manager, clientset = _build_serve_manager(worker_id=1)
    ghost = new_model_instance(
        1, "qwen3-0.6b", 1, worker_id=1, state=ModelInstanceStateEnum.RUNNING
    )
    manager._model_instance_by_instance_id[ghost.id] = ghost
    clientset.model_instances.list.return_value = SimpleNamespace(items=[ghost])

    with (
        patch("gpustack.worker.serve_manager.logger"),
        patch(
            "gpustack.worker.serve_manager.envs.MODEL_INSTANCE_STATE_RECONCILE_INTERVAL",
            0,
        ),
        patch.object(manager, "_stop_model_instance") as stop_model_instance,
        patch.object(manager, "_is_provisioning", return_value=False),
        patch(
            "gpustack.worker.serve_manager.get_workload",
            return_value=SimpleNamespace(state=WorkloadStatusStateEnum.INITIALIZING),
        ),
    ):
        manager.sync_model_instances_state()

    stop_model_instance.assert_not_called()
    # Cache read only; no authoritative DB fetch when the backstop is off.
    assert clientset.model_instances.list.call_count == 1


def test_ghost_in_cache_reaped_when_backstop_interval_elapsed():
    """When the reconciliation backstop is enabled and its interval has elapsed,
    the forced authoritative DB read reaps a ghost living in both local state
    and the cache — the case `local - cache` can never flag on its own."""
    manager, clientset = _build_serve_manager(worker_id=1)
    ghost = new_model_instance(
        1, "qwen3-0.6b", 1, worker_id=1, state=ModelInstanceStateEnum.RUNNING
    )
    manager._model_instance_by_instance_id[ghost.id] = ghost
    # Last reconciliation is far enough in the past to be due.
    manager._last_state_reconcile_time = 0
    # Cache still lists the ghost; the authoritative DB fetch does not.
    clientset.model_instances.list.side_effect = [
        SimpleNamespace(items=[ghost]),
        SimpleNamespace(items=[]),
    ]

    with (
        patch("gpustack.worker.serve_manager.logger"),
        patch(
            "gpustack.worker.serve_manager.envs.MODEL_INSTANCE_STATE_RECONCILE_INTERVAL",
            60,
        ),
        patch.object(manager, "_stop_model_instance") as stop_model_instance,
        patch.object(manager, "_is_provisioning", return_value=False),
    ):
        manager.sync_model_instances_state()

    stop_model_instance.assert_called_once_with(ghost, delete_logs=True)
    # Cache read plus the forced authoritative fetch.
    assert clientset.model_instances.list.call_count == 2
    confirm_call = clientset.model_instances.list.call_args_list[1]
    assert confirm_call.kwargs.get("params") == {
        "assigned_worker_id": 1,
        "page": -1,
    }
    assert confirm_call.kwargs.get("use_cache") is False


def test_empty_instance_list_retires_stale_log_persistence():
    """An idle worker with no assigned instances must still retire lingering
    log-persistence tasks left behind by a mid-pass delete."""
    manager, clientset = _build_serve_manager(worker_id=1)
    manager._log_persistence[42] = object()
    clientset.model_instances.list.return_value = SimpleNamespace(items=[])

    with patch.object(manager, "_stop_container_log_persistence") as stop_logs:
        manager.sync_model_instances_state()

    stop_logs.assert_called_once_with(42)


def test_delete_event_defers_teardown_to_reap():
    """The DELETED handler no longer tears down directly; teardown is left to the
    periodic reap so there is a single teardown path (no reap-vs-event race)."""
    manager, _ = _build_serve_manager(worker_id=1)
    mi = new_model_instance(
        4, "qwen3-0.6b-kqkco", 1, worker_id=1, state=ModelInstanceStateEnum.RUNNING
    )
    mi.source = SourceEnum.HUGGING_FACE
    mi.huggingface_repo_id = "Qwen/Qwen3-0.6B"
    manager._model_instance_by_instance_id[mi.id] = mi

    with (
        patch("gpustack.worker.serve_manager.logger"),
        patch.object(manager, "_stop_model_instance") as stop_model_instance,
    ):
        manager._handle_model_instance_event(Event(type=EventType.DELETED, data=mi))

    stop_model_instance.assert_not_called()


def test_updated_event_error_does_not_crash_watch():
    """A failure on any event path (not just DELETED) must be swallowed so it
    never escapes the awatch callback. Here an UPDATED->restart raises."""
    manager, _ = _build_serve_manager(worker_id=1)
    mi = new_model_instance(
        5, "qwen3-0.6b", 1, worker_id=1, state=ModelInstanceStateEnum.SCHEDULED
    )
    mi.source = SourceEnum.HUGGING_FACE
    mi.huggingface_repo_id = "Qwen/Qwen3-0.6B"

    with (
        patch("gpustack.worker.serve_manager.logger"),
        patch.object(
            manager,
            "_restart_model_instance",
            side_effect=RuntimeError("start failed"),
        ),
    ):
        # Must not raise.
        manager._handle_model_instance_event(Event(type=EventType.UPDATED, data=mi))


# Stream timestamps are written as offsets from here. They have to sit in the
# present: a copier with no cursor resumes at the current second, and lines
# stamped in 1970 would silently be older than that.
_STREAM_EPOCH = int(time.time())


@pytest.fixture(autouse=True)
def _stream_epoch_of_this_test():
    """Rebase the stamped streams on each test's own start.

    A cursor with nothing recorded behind it is invented from the wall clock,
    so streams pinned to import time drift from it by however long the suite
    took to reach this file -- and past 90s the drift flips which branch runs.
    """
    global _STREAM_EPOCH
    _STREAM_EPOCH = int(time.time())


def _moment(offset: int) -> str:
    """One RFC3339Nano stamp, the shape the runtime puts in front of a line."""
    stamp = datetime.fromtimestamp(_STREAM_EPOCH + offset, tz=timezone.utc)
    return stamp.strftime("%Y-%m-%dT%H:%M:%S.%f000Z")


def _stamped(*lines) -> list:
    """A stream of chunks: one (offset, text) pair becomes one prefixed chunk."""
    return [f"{_moment(offset)} {text}" for offset, text in lines]


def _cursor_of(log_path) -> tuple:
    record = Path(f"{log_path}.cursor").read_text(encoding="utf-8").split()
    return int(record[0]) - _STREAM_EPOCH, int(record[1])


def test_a_reconnect_resumes_at_the_cursor_and_drops_the_replay(tmp_path: Path):
    """The runtime replays from the cursor's whole second, so lines of that
    second the archive already holds have to be counted off -- including ones
    repeated verbatim, which no content match could tell apart."""
    manager, _clients = _build_serve_manager()
    log_path = str(tmp_path / "1.container.0.log")
    asked = []

    streams = [
        _stamped((10, "a\n"), (11, "dup\n"), (11, "dup\n")),
        # The whole of second 11 comes back, plus what followed it.
        _stamped((11, "dup\n"), (11, "dup\n"), (11, "late\n"), (12, "b\n")),
    ]
    states = [
        SimpleNamespace(state=WorkloadStatusStateEnum.RUNNING),
        SimpleNamespace(state=WorkloadStatusStateEnum.FAILED),
    ]

    def fake_logs_workload(**kwargs):
        asked.append((kwargs["since"], kwargs["timestamps"]))
        return iter(streams.pop(0))

    with (
        patch(
            "gpustack.worker.container_logs._read_runtime_logs",
            side_effect=fake_logs_workload,
        ),
        patch(
            "gpustack.worker.container_logs.get_workload",
            side_effect=_get_workload_sequence(states),
        ),
    ):
        manager._persist_container_logs("wl", log_path, _fake_stop_event())

    assert asked == [(None, True), (_STREAM_EPOCH + 11, True)]
    assert Path(log_path).read_text(encoding="utf-8") == "a\ndup\ndup\nlate\nb\n"
    assert _cursor_of(log_path) == (12, 1)


def test_a_runtime_that_stamps_nothing_does_not_pin_the_cursor(tmp_path: Path):
    """Without timestamps no line moves the cursor. Left where it was, every
    reconnect would ask for the same second and the archive would take the
    same stretch again each time; it moves to the end of each connection."""
    manager, _clients = _build_serve_manager()
    log_path = str(tmp_path / "1.container.0.log")
    now = [1000.0]
    asked = []
    streams = [["a\n", "b\n"], ["c\n"], ["d\n"]]
    states = [
        SimpleNamespace(state=WorkloadStatusStateEnum.RUNNING),
        SimpleNamespace(state=WorkloadStatusStateEnum.RUNNING),
        SimpleNamespace(state=WorkloadStatusStateEnum.FAILED),
    ]

    def fake_logs_workload(**kwargs):
        asked.append(kwargs["since"])
        now[0] += 10
        return iter(streams.pop(0))

    with (
        patch("gpustack.worker.container_logs.time.time", lambda: now[0]),
        patch(
            "gpustack.worker.container_logs._read_runtime_logs",
            side_effect=fake_logs_workload,
        ),
        patch(
            "gpustack.worker.container_logs.get_workload",
            side_effect=_get_workload_sequence(states),
        ),
    ):
        manager._persist_container_logs("wl", log_path, _fake_stop_event())

    assert asked == [None, 1010, 1020]


def test_output_still_short_of_a_newline_reaches_the_archive(tmp_path: Path):
    """A progress bar redraws in place for the whole of a weight load without
    ever ending a line. Held back until the newline, the log viewer shows
    nothing for exactly as long -- the phase a starting instance is watched."""
    manager, _clients = _build_serve_manager()
    log_path = str(tmp_path / "1.container.0.log")
    midway = []

    def one_stream():
        yield from _stamped((10, "loading  0%\r"), (10, "loading 50%\r"))
        # Read as bytes: universal newlines would rewrite the bare '\r'.
        midway.append(Path(log_path).read_bytes().decode("utf-8"))
        yield from _stamped((10, "loading done\n"))

    with (
        patch(
            "gpustack.worker.container_logs._read_runtime_logs",
            return_value=one_stream(),
        ),
        patch(
            "gpustack.worker.container_logs.get_workload",
            side_effect=_get_workload_sequence(
                [SimpleNamespace(state=WorkloadStatusStateEnum.FAILED)]
            ),
        ),
    ):
        manager._persist_container_logs("wl", log_path, _fake_stop_event())

    assert midway == ["loading  0%\rloading 50%\r"]
    assert (
        Path(log_path).read_bytes().decode("utf-8")
        == "loading  0%\rloading 50%\rloading done\n"
    )
    assert _cursor_of(log_path) == (10, 1)


def test_one_uninterrupted_stream_neither_reconnects_nor_marks(tmp_path: Path):
    """A runtime-side rotation does not end a followed stream, so nothing about
    it reaches the copier: one connection, no gap marker."""
    manager, _clients = _build_serve_manager()
    log_path = str(tmp_path / "1.container.0.log")
    # A cursor into an archive retention has already taken points nowhere; it
    # must not send this connection looking for a second that never existed.
    Path(f"{log_path}.cursor").write_text(
        f"{_STREAM_EPOCH + 10:020d} {3:012d}\n", encoding="utf-8"
    )
    connections = []

    def fake_logs_workload(**kwargs):
        connections.append(kwargs["since"])
        return iter(_stamped(*[(10 + i, f"l{i}\n") for i in range(6)]))

    with (
        patch(
            "gpustack.worker.container_logs._read_runtime_logs",
            side_effect=fake_logs_workload,
        ),
        patch("gpustack.worker.container_logs.get_workload", return_value=None),
    ):
        manager._persist_container_logs("wl", log_path, _fake_stop_event(), resume=True)

    assert connections == [None]
    written = Path(log_path).read_text(encoding="utf-8")
    assert written == "".join(f"l{i}\n" for i in range(6))
    assert "may be missing" not in written


def test_persist_container_logs_exits_when_workload_gone(tmp_path: Path):
    """EOF while the workload no longer exists -> exit immediately, no reconnect."""
    manager, _clients = _build_serve_manager()
    log_path = str(tmp_path / "1.container.0.log")
    tails = []

    def fake_logs_workload(**kwargs):
        tails.append(kwargs["tail"])
        return iter(_stamped((10, "a\n")))

    with (
        patch(
            "gpustack.worker.container_logs._read_runtime_logs",
            side_effect=fake_logs_workload,
        ),
        patch("gpustack.worker.container_logs.get_workload", return_value=None),
    ):
        manager._persist_container_logs("wl", log_path, _fake_stop_event())

    assert tails == [-1]  # only one connection, no reconnect
    assert Path(log_path).read_text(encoding="utf-8") == "a\n"


def test_a_line_the_stream_cut_short_is_completed_by_the_reconnect(tmp_path: Path):
    """A connection can end in the middle of a line. That half is on disk but
    not behind the cursor, so the reconnect replaces it with the whole line
    instead of counting it off and dropping the rest."""
    manager, _clients = _build_serve_manager()
    log_path = tmp_path / "1.container.0.log"

    streams = [
        _stamped((10, "a\n"), (10, "half-lin")),
        _stamped((10, "a\n"), (10, "half-line-whole\n"), (11, "b\n")),
    ]
    states = [
        SimpleNamespace(state=WorkloadStatusStateEnum.RUNNING),
        SimpleNamespace(state=WorkloadStatusStateEnum.FAILED),
    ]

    with (
        patch(
            "gpustack.worker.container_logs._read_runtime_logs",
            side_effect=lambda **kwargs: iter(streams.pop(0)),
        ),
        patch(
            "gpustack.worker.container_logs.get_workload",
            side_effect=_get_workload_sequence(states),
        ),
    ):
        manager._persist_container_logs("wl", str(log_path), _fake_stop_event())

    assert log_path.read_text(encoding="utf-8") == "a\nhalf-line-whole\nb\n"


@pytest.mark.parametrize(
    "reconnects, resume",
    [
        # The runtime no longer has the cursor's second: nothing to relocate.
        ([_stamped((90, "far-later\n"))], False),
        # Nothing came back at all.
        ([[], _stamped((11, "more\n"))], False),
        # A worker restart with no cursor beside the archive, as an upgrade
        # from a release that did not write one leaves it.
        ([_stamped((90, "far-later\n"))], True),
    ],
    ids=["unrelocatable", "empty-reconnect", "no-cursor"],
)
def test_an_archive_with_content_is_never_truncated(tmp_path: Path, reconnects, resume):
    """The invariant the whole feature exists for: whatever a reconnect does
    with the runtime's replay, it may only ever add to what is on disk -- and
    where it cannot prove the two join up, it says so rather than start over."""
    manager, _clients = _build_serve_manager()
    log_path = tmp_path / "1.container.0.log"
    history = "".join(f"kept-{i}\n" for i in range(5))
    log_path.write_text(history, encoding="utf-8")

    streams = [iter(s) for s in reconnects]
    states = [SimpleNamespace(state=WorkloadStatusStateEnum.RUNNING)] * len(streams)
    states.append(SimpleNamespace(state=WorkloadStatusStateEnum.FAILED))

    with (
        patch(
            "gpustack.worker.container_logs._read_runtime_logs",
            side_effect=lambda **kwargs: streams.pop(0),
        ),
        patch(
            "gpustack.worker.container_logs.get_workload",
            side_effect=_get_workload_sequence(states),
        ),
    ):
        manager._persist_container_logs(
            "wl", str(log_path), _fake_stop_event(), resume=resume
        )

    written = log_path.read_text(encoding="utf-8")
    assert written.startswith(history)
    # None of these can prove what follows continues what is already there.
    assert "may be missing" in written


@pytest.mark.parametrize(
    "stored_cursor",
    [
        None,
        # Unreadable: taken as no cursor at all, not as the thread's end.
        b"\xff\xfe not a cursor",
        # An invented one a previous process stored: nothing counted behind it.
        lambda: f"{_STREAM_EPOCH - 60:020d} {0:012d}\n".encode(),
    ],
    ids=["none", "corrupt", "stored-invented"],
)
def test_a_cursor_invented_from_the_clock_always_marks_the_seam(
    tmp_path: Path, stored_cursor
):
    """An archive from before the cursor existed resumes at "now", so every
    line a replay skips is one the archive never held: skipping proves no seam,
    and the downtime it hides is what the marker exists to announce."""
    manager, _clients = _build_serve_manager()
    log_path = tmp_path / "1.container.0.log"
    log_path.write_text("before-the-restart\n", encoding="utf-8")
    if stored_cursor is not None:
        record = stored_cursor() if callable(stored_cursor) else stored_cursor
        Path(f"{log_path}.cursor").write_bytes(record)

    with (
        patch(
            "gpustack.worker.container_logs._read_runtime_logs",
            return_value=iter(
                _stamped((-3600, "long-before\n"), (-1800, "also-before\n"))
            ),
        ),
        patch(
            "gpustack.worker.container_logs.get_workload",
            side_effect=_get_workload_sequence(
                [SimpleNamespace(state=WorkloadStatusStateEnum.FAILED)]
            ),
        ),
    ):
        manager._persist_container_logs(
            "wl", str(log_path), _fake_stop_event(), resume=True
        )

    written = log_path.read_text(encoding="utf-8")
    assert written.startswith("before-the-restart\n")
    assert "may be missing" in written


@pytest.mark.parametrize(
    "replay, kept",
    [
        # The replay is a prefix: once one line is new, so is every later one,
        # whatever the clock stamps on it after an NTP step or a resumed VM.
        (
            lambda: _stamped((10, "a\n"), (11, "b\n"), (-50, "after-the-step\n")),
            ["a", "b", "after-the-step"],
        ),
        # A line with no timestamp says nothing about where the replay is.
        (
            lambda: ["unstamped\n", *_stamped((10, "a\n"), (11, "b\n"))],
            ["a", "unstamped", "b"],
        ),
    ],
    ids=["clock-step", "unstamped"],
)
def test_only_the_replay_is_skipped(tmp_path: Path, replay, kept):
    """A reconnect skips what the archive already holds, and nothing else."""
    manager, _clients = _build_serve_manager()
    log_path = tmp_path / "1.container.0.log"
    log_path.write_text("a\n", encoding="utf-8")
    Path(f"{log_path}.cursor").write_text(
        f"{_STREAM_EPOCH + 10:020d} {1:012d}\n", encoding="utf-8"
    )

    with (
        patch(
            "gpustack.worker.container_logs._read_runtime_logs",
            return_value=iter(replay()),
        ),
        patch("gpustack.worker.container_logs.get_workload", return_value=None),
    ):
        manager._persist_container_logs(
            "wl", str(log_path), _fake_stop_event(), resume=True
        )

    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert [line for line in lines if "reconnected here" not in line] == kept


def test_a_copier_stopped_while_connecting_writes_nothing(tmp_path: Path):
    """Stopped while the runtime was still connecting -- the instance deleted
    and its logs purged -- the copier must not come back and recreate them."""
    manager, _clients = _build_serve_manager()
    log_path = restart_log_dir(tmp_path, "qwen", 1, 0) / "container.log"
    stop_event = threading.Event()

    def connect_after_the_stop(**kwargs):
        stop_event.set()
        return iter(_stamped((10, "late\n")))

    with (
        patch(
            "gpustack.worker.container_logs._read_runtime_logs",
            side_effect=connect_after_the_stop,
        ),
        patch("gpustack.worker.container_logs.get_workload", return_value=None),
    ):
        manager._persist_container_logs("wl", str(log_path), stop_event)

    assert not log_path.parent.exists()


@pytest.mark.parametrize(
    "listing_fails, kept_name", [(False, "new-name.1"), (True, "old-name.1")]
)
def test_a_renamed_instance_starts_in_its_renamed_log_directory(
    tmp_path: Path, listing_fails, kept_name
):
    """The next start writes under the instance's current name. Were the
    directory not renamed first, its logs would split across two directories
    and discovery by id would find only one of them. The rename is a courtesy:
    a directory that cannot be listed keeps its name, and the start goes on."""
    manager, _clients = _build_serve_manager()
    serve_dir = tmp_path / "serve"
    manager._serve_log_dir = str(serve_dir)
    _write_restart_logs(serve_dir, "old-name", 1, 0, "main.log")
    model_instance = new_model_instance(1, "new-name", 1, worker_id=1)
    model_instance.restart_count = 1
    _clients.model_instances.get.return_value = model_instance

    with (
        patch.object(manager, "_is_provisioning", return_value=False),
        patch(
            "gpustack.worker.serve_manager.find_instance_log_dir",
            side_effect=(
                OSError("I/O error") if listing_fails else find_instance_log_dir
            ),
        ),
        # Reached only if the start went on past the rename.
        patch.object(
            manager, "_get_numbered_log_path", side_effect=RuntimeError("stop here")
        ),
        pytest.raises(RuntimeError, match="stop here"),
    ):
        manager._start_model_instance(model_instance)

    assert [p.name for p in serve_dir.iterdir()] == [kept_name]


def test_a_reconnect_that_cannot_relocate_appends_behind_a_marker(tmp_path: Path):
    """The runtime has dropped the cursor's second, so what follows does not
    continue what is on disk. The archive says so and keeps both halves."""
    manager, _clients = _build_serve_manager()
    log_path = tmp_path / "1.container.0.log"

    streams = [
        _stamped((10, "early\n")),
        _stamped((90, "much-later\n")),
    ]
    states = [
        SimpleNamespace(state=WorkloadStatusStateEnum.RUNNING),
        SimpleNamespace(state=WorkloadStatusStateEnum.FAILED),
    ]

    with (
        patch(
            "gpustack.worker.container_logs._read_runtime_logs",
            side_effect=lambda **kwargs: iter(streams.pop(0)),
        ),
        patch(
            "gpustack.worker.container_logs.get_workload",
            side_effect=_get_workload_sequence(states),
        ),
    ):
        manager._persist_container_logs("wl", str(log_path), _fake_stop_event())

    written = log_path.read_text(encoding="utf-8").splitlines()
    assert written[0] == "early\n".strip()
    assert "may be missing" in written[1] and _moment(10)[:19] in written[1]
    assert written[2] == "much-later"


@pytest.mark.parametrize("head_bytes", [20, 0])
def test_a_worker_restart_resumes_from_the_cursor_on_disk(tmp_path: Path, head_bytes):
    """The restart path reads the same cursor a reconnect keeps in memory, and
    reads it beside the newest shard once the size cap has rotated the log.
    The runtime has rotated away everything before the cursor's second, so an
    archive taken for empty and started over could never be rebuilt."""
    manager, _clients = _build_serve_manager()
    head = container_log_path(tmp_path, "qwen", 1, 0)
    head.parent.mkdir(parents=True)
    history = [(10, f"l{i:02d}\n") for i in range(18)] + [(11, "l18\n")]
    replay = _stamped((11, "l18\n"), (11, "l19\n"), (12, "l20\n"))

    with (
        patch("gpustack.worker.log_sources.envs.SERVE_LOG_MAX_BYTES", 1000),
        patch("gpustack.worker.log_sources.envs.SERVE_LOG_HEAD_BYTES", head_bytes),
        patch(
            "gpustack.worker.container_logs._read_runtime_logs",
            side_effect=[iter(_stamped(*history)), iter(replay)],
        ),
        patch("gpustack.worker.container_logs.get_workload", return_value=None),
    ):
        manager._persist_container_logs("wl", str(head), _fake_stop_event())
        # A second thread, as a restarted worker starts one, over the same
        # archive and the cursor the first one left behind.
        manager._persist_container_logs(
            "wl", str(head), _fake_stop_event(), resume=True
        )

    written = [head, *tail_shard_log_paths(head)]
    assert "".join(p.read_text() for p in written) == "".join(
        text for _epoch, text in history + [(11, "l19\n"), (12, "l20\n")]
    )


@pytest.mark.parametrize(
    "adopted_tail, adopted_shard, replayed_tail, written_lines",
    [
        # A progress bar is one streamed line carrying bare '\r'; the cursor
        # counted it, and it must reach the archive as the runtime framed it.
        (
            "shards:  0%\rshards: 50%\rshards: 100%\n",
            None,
            "shards:  0%\rshards: 50%\rshards: 100%\n",
            8,
        ),
        # A worker killed mid-write leaves a fragment the cursor never counted;
        # the runtime replays that line whole, so the fragment has to go.
        ("INFO star", None, "INFO starting engine\n", 7),
        # The runtime sends a long line in 16 KiB pieces, so a fragment can be
        # any length at all.
        ("y" * 20000, None, "y" * 20000 + "\n", 7),
        # A line that never ends rolls over mid-line, so a fragment can begin
        # in the segment before the last one.
        ("y" * 100, "z" * 100, "y" * 100 + "z" * 100 + "\n", 7),
    ],
    ids=["progress-bar", "fragment", "long-fragment", "fragment-across-a-roll"],
)
def test_a_resumed_archive_keeps_the_runtime_line_framing(
    tmp_path: Path, adopted_tail, adopted_shard, replayed_tail, written_lines
):
    """Resuming trims whatever the previous process left half-written and no
    more, so it still resumes at the cursor rather than asking for everything
    again, and the replay's own framing -- bare '\r' included -- reaches disk
    untouched."""
    manager, _clients = _build_serve_manager()
    log_path = tmp_path / "1.container.0.log"
    head = "".join(f"l{i}\n" for i in range(1, 8))
    log_path.write_text(head + adopted_tail, encoding="utf-8")
    if adopted_shard is not None:
        tail_shard_log_path(log_path, 1).write_text(adopted_shard, encoding="utf-8")
    Path(f"{log_path}.cursor").write_text(
        f"{_STREAM_EPOCH + 10:020d} {written_lines:012d}\n", encoding="utf-8"
    )

    replay = _stamped(
        *[(10, f"l{i}\n") for i in range(1, 8)], (10, replayed_tail), (11, "l8-NEW\n")
    )

    with (
        patch(
            "gpustack.worker.container_logs._read_runtime_logs",
            return_value=iter(replay),
        ) as logs_workload,
        patch("gpustack.worker.container_logs.get_workload", return_value=None),
    ):
        manager._persist_container_logs(
            "wl", str(log_path), _fake_stop_event(), resume=True
        )

    assert logs_workload.call_args.kwargs["since"] == _STREAM_EPOCH + 10
    # Read as bytes: universal newlines would rewrite the bare '\r' under test.
    segments = [log_path, *tail_shard_log_paths(log_path)]
    written = b"".join(p.read_bytes() for p in segments).decode("utf-8")
    assert written == head + replayed_tail + "l8-NEW\n"


def test_an_archive_of_nothing_but_a_fragment_is_replayed_in_full(tmp_path: Path):
    """A container whose first line was still open when its connection ended
    leaves an archive of one fragment and no cursor. Trimmed, that archive is
    empty, so the runtime is asked for everything, not for what follows now."""
    manager, _clients = _build_serve_manager()
    log_path = tmp_path / "1.container.0.log"
    log_path.write_text("Downloading:  12%", encoding="utf-8")
    replay = _stamped((10, "Downloading: 100%\n"), (11, "INFO serving\n"))

    with (
        patch(
            "gpustack.worker.container_logs._read_runtime_logs",
            return_value=iter(replay),
        ) as logs_workload,
        patch("gpustack.worker.container_logs.get_workload", return_value=None),
    ):
        manager._persist_container_logs(
            "wl", str(log_path), _fake_stop_event(), resume=True
        )

    assert logs_workload.call_args.kwargs["since"] is None
    assert log_path.read_text(encoding="utf-8") == "Downloading: 100%\nINFO serving\n"


def test_a_line_split_across_chunks_reaches_the_archive_whole(tmp_path: Path):
    """A line past 16 KiB arrives in several chunks, each carrying the same
    prefix. Every piece lands as it arrives, none of them leaves a timestamp
    inside the line, and the line is whole once the last one has."""
    manager, _clients = _build_serve_manager()
    log_path = tmp_path / "1.container.0.log"
    long_line = "x" * 40000
    chunks = _stamped(
        (10, "first\n"),
        (10, long_line[:16384]),
        (10, long_line[16384:32768]),
        (10, long_line[32768:] + "\n"),
        # A stream cut mid-line still lands what it has, at the very end.
        (11, "tail-with-no-newline"),
    )
    midway = []

    def stream():
        for index, chunk in enumerate(chunks):
            if index == 3:
                midway.append(log_path.read_text(encoding="utf-8"))
            yield chunk

    with (
        patch(
            "gpustack.worker.container_logs._read_runtime_logs",
            return_value=stream(),
        ),
        patch("gpustack.worker.container_logs.get_workload", return_value=None),
    ):
        manager._persist_container_logs("wl", str(log_path), _fake_stop_event())

    assert midway == [f"first\n{long_line[:32768]}"]
    assert log_path.read_text(encoding="utf-8") == (
        f"first\n{long_line}\ntail-with-no-newline"
    )


def test_adoption_reattaches_container_log_persistence(tmp_path: Path):
    """A worker restart kills the log persistence threads while the workload
    keeps running, and the replayed CREATED event returns early for an
    already-running instance. The periodic sync has to re-attach them, without
    restarting the instance and without disturbing a thread still alive."""
    manager, clientset = _build_serve_manager()
    manager._serve_log_dir = str(_write_serve_logs(tmp_path))

    model_instance = new_model_instance(
        1, "qwen3-0.6b", 1, worker_id=1, state=ModelInstanceStateEnum.RUNNING
    )
    clientset.model_instances.list.return_value = SimpleNamespace(
        items=[model_instance]
    )
    model = new_model(1, "test", 1, huggingface_repo_id="Qwen/Qwen2.5-0.5B-Instruct")
    model.backend = BackendEnum.VLLM
    model.backend_version = "0.8.0"

    def sync():
        with (
            patch(
                "gpustack.worker.serve_manager.get_workload",
                return_value=SimpleNamespace(state="running"),
            ),
            patch.object(manager, "_is_provisioning", return_value=False),
            patch.object(manager, "_get_model", return_value=model),
            patch.object(manager, "_start_container_log_persistence") as start_logs,
            patch.object(manager, "_start_model_instance") as start_instance,
        ):
            manager.sync_model_instances_state()
        return start_logs, start_instance

    # A fresh worker process has no threads registered: re-attach, don't restart.
    start_logs, start_instance = sync()
    start_logs.assert_called_once_with(model_instance, resume=True)
    start_instance.assert_not_called()

    # A live main log thread is left alone: two would interleave their appends.
    manager._log_persistence[1] = _log_persistence(main_alive=True)
    start_logs, _ = sync()
    start_logs.assert_not_called()

    # A dead main thread beside the forever-polling discovery thread re-attaches;
    # folding the two together would never fire here.
    manager._log_persistence[1] = _log_persistence(main_alive=False)
    start_logs, _ = sync()
    start_logs.assert_called_once_with(model_instance, resume=True)


@pytest.mark.parametrize('chunks', [[], [b''], ['']])
def test_empty_runtime_stream_does_not_create_an_engine_archive(tmp_path, chunks):
    from gpustack.worker.container_logs import ContainerLogPersister, _LogCursor

    path = tmp_path / 'container.log'
    ContainerLogPersister()._copy_container_log_stream(
        iter(chunks), str(path), _LogCursor(str(path)), threading.Event()
    )
    assert not path.exists()


@pytest.mark.parametrize('runtime', ['urllib3', 'podman'])
@pytest.mark.parametrize('phase', ['connecting', 'reading'])
def test_blocked_runtime_stream_does_not_block_log_stop(tmp_path, runtime, phase):
    from gpustack.worker.container_logs import ContainerLogPersister

    entered, released = threading.Event(), threading.Event()
    stop = threading.Event()

    class BlockingInput(io.RawIOBase):
        def readable(self):
            return True

        def readinto(self, buffer):
            entered.set()
            assert released.wait(3)
            return 0

    raw = io.BufferedReader(BlockingInput())
    if runtime == 'urllib3':
        from urllib3.response import HTTPResponse

        stream = HTTPResponse(body=raw, preload_content=False)
    else:
        from podman.api.parse_utils import stream_frames

        stream = stream_frames(SimpleNamespace(raw=raw))
    thread = threading.Thread(
        target=ContainerLogPersister()._persist_container_logs,
        args=('engine', str(tmp_path / 'container.log'), stop),
        daemon=True,
    )
    persistence = _LogPersistence(stop, thread, 0)

    def logs(**kwargs):
        if phase == 'connecting':
            entered.set()
            assert released.wait(3)
        return stream

    with patch('gpustack.worker.container_logs._read_runtime_logs', side_effect=logs):
        thread.start()
        try:
            assert entered.wait(3)
            before = time.monotonic()
            assert not persistence.stop(1, 0.05)
            assert time.monotonic() - before < 0.5
            assert thread.is_alive()
            # Runtime deletion can now proceed and end the blocking input.
            released.set()
            thread.join(timeout=3)
            assert not thread.is_alive()
        finally:
            stop.set()
            released.set()
            thread.join(timeout=3)
            stream.close()
            raw.close()


def test_parallel_log_reads_do_not_starve_nested_runtime_lookups(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from gpustack_runtime.deployer import DockerDeployer
    from gpustack.worker.container_logs import _read_runtime_logs

    with patch.object(DockerDeployer, '_get_client', return_value=None):
        deployer = DockerDeployer()
    deployer._pool = ThreadPoolExecutor(max_workers=2)
    callers = ThreadPoolExecutor(max_workers=2)
    barrier = threading.Barrier(2)

    def read(*args):
        barrier.wait(timeout=2)
        return deployer.get(name='engine')

    monkeypatch.setattr(
        'gpustack.worker.container_logs.supported_list', lambda: [deployer]
    )
    monkeypatch.setattr(deployer, '_logs', read)
    monkeypatch.setattr(deployer, '_get', lambda *args: None)
    try:
        futures = [callers.submit(_read_runtime_logs, name='engine') for _ in range(2)]
        assert [f.result(timeout=2) for f in futures] == [None, None]
    finally:
        deployer._pool.shutdown(wait=False, cancel_futures=True)
        callers.shutdown(wait=True)
        deployer.close()


def test_persistent_runtime_log_errors_warn_without_stopping_retries(tmp_path, caplog):
    from gpustack.worker.container_logs import ContainerLogPersister

    stop = threading.Event()
    attempts = []

    def fail(**kwargs):
        attempts.append(kwargs)
        if len(attempts) == 7:
            stop.set()
        raise RuntimeError('runtime unavailable')

    with (
        patch('gpustack.worker.container_logs._read_runtime_logs', side_effect=fail),
        patch.object(stop, 'wait'),
        caplog.at_level('WARNING', logger='gpustack.worker.container_logs'),
    ):
        ContainerLogPersister()._persist_container_logs(
            'engine-workload', str(tmp_path / 'container.log'), stop
        )
    assert len(attempts) == 7
    assert len(caplog.records) == 1
    assert 'engine-workload' in caplog.text
    assert 'runtime unavailable' in caplog.text


def test_stop_container_log_persistence_tears_down_the_whole_generation():
    """The main thread is tracked apart from the sidecar ones, but stopping still
    has to signal and join every one of them."""
    manager, _clients = _build_serve_manager()
    main_stop_event, sidecar_stop_event = MagicMock(), MagicMock()
    main_log_thread, sidecar_thread = _fake_thread(True), _fake_thread(True)
    persistence = _LogPersistence(main_stop_event, main_log_thread, 0)
    persistence.start_aux_thread(sidecar_thread, sidecar_stop_event)
    manager._log_persistence[1] = persistence

    with patch(
        'gpustack.worker.serve_manager.time', SimpleNamespace(monotonic=lambda: 0)
    ):
        manager._stop_container_log_persistence(1)

    main_stop_event.set.assert_called_once()
    sidecar_stop_event.set.assert_called_once()
    main_log_thread.join.assert_called_once_with(timeout=2.0)
    sidecar_thread.join.assert_called_once_with(timeout=2.0)
    assert manager._log_persistence == {}

    # A sidecar discovered after teardown began is never started, so it can
    # neither be orphaned nor slip past the join above.
    late_thread = _fake_thread(False)
    assert persistence.start_aux_thread(late_thread, MagicMock()) is False
    late_thread.start.assert_not_called()


def test_log_stop_uses_one_budget_for_all_threads():
    clock = SimpleNamespace(now=0.0)
    budgets = []

    def join(timeout):
        budgets.append(timeout)
        clock.now += timeout

    threads = [
        SimpleNamespace(is_alive=lambda: True, join=join, name='reader')
        for _ in range(3)
    ]
    persistence = _LogPersistence(threading.Event(), threads[0], 0)
    persistence._aux_threads = threads[1:]
    with patch(
        'gpustack.worker.serve_manager.time',
        SimpleNamespace(monotonic=lambda: clock.now),
    ):
        assert not persistence.stop(1, 2)
        assert not persistence.stop(1, 2)
    assert budgets == [2, 0, 0, 0, 0, 0]


def test_starting_log_persistence_retires_the_previous_generation(tmp_path: Path):
    """Starts arrive from both the watch thread and the periodic sync thread. Were
    the registry swap and the teardown it replaces not one critical section, the
    loser's threads would keep running with nothing able to signal them."""
    manager, _clients = _build_serve_manager()
    manager._serve_log_dir = str(_write_serve_logs(tmp_path))
    model_instance = new_model_instance(
        1, "qwen3-0.6b", 1, worker_id=1, state=ModelInstanceStateEnum.RUNNING
    )

    retire = manager._retire_log_persistence
    held_while_retiring = []

    def probe_lock(model_instance_id, timeout=2.0):
        # A non-reentrant lock refuses its own holder, so failing to take it here
        # proves the caller is already inside the critical section.
        acquired = manager._log_persistence_lock.acquire(blocking=False)
        if acquired:
            manager._log_persistence_lock.release()
        held_while_retiring.append(not acquired)
        return retire(model_instance_id, timeout)

    with (
        patch(
            "gpustack.worker.container_logs._read_runtime_logs", return_value=iter([])
        ),
        patch("gpustack.worker.container_logs.get_workload", return_value=None),
        patch("gpustack.worker.serve_manager.get_workload", return_value=None),
        patch.object(manager, "_retire_log_persistence", side_effect=probe_lock),
    ):
        manager._start_container_log_persistence(model_instance)
        first = manager._log_persistence[1]
        manager._start_container_log_persistence(model_instance)
        second = manager._log_persistence[1]

        assert held_while_retiring == [True, True]
        assert first is not second
        assert first.stop_event.is_set()
        assert not second.stop_event.is_set()

        manager._stop_container_log_persistence(1)

    assert second.stop_event.is_set()
    assert manager._log_persistence == {}


def test_sync_retires_log_persistence_the_server_no_longer_assigns(tmp_path: Path):
    """A DELETED event landing mid-pass leaves a generation nothing will ever
    stop, and the persistence loop retries a missing workload forever rather than
    winding down, so the reconciler has to retire it."""
    manager, clientset = _build_serve_manager()
    manager._serve_log_dir = str(_write_serve_logs(tmp_path))

    kept = new_model_instance(
        1, "qwen3-0.6b", 1, worker_id=1, state=ModelInstanceStateEnum.RUNNING
    )
    clientset.model_instances.list.return_value = SimpleNamespace(items=[kept])
    manager._log_persistence[1] = _log_persistence(main_alive=True)
    manager._log_persistence[99] = _log_persistence(main_alive=True)
    orphan_stop_event = manager._log_persistence[99].stop_event

    model = new_model(1, "test", 1, huggingface_repo_id="Qwen/Qwen2.5-0.5B-Instruct")
    model.backend = BackendEnum.VLLM
    model.backend_version = "0.8.0"

    with (
        patch(
            "gpustack.worker.serve_manager.get_workload",
            return_value=SimpleNamespace(state="running"),
        ),
        # Provisioning: still assigned, so its generation must be left alone.
        patch.object(manager, "_is_provisioning", return_value=True),
        patch.object(manager, "_get_model", return_value=model),
    ):
        manager.sync_model_instances_state()

    assert set(manager._log_persistence) == {1}
    orphan_stop_event.set.assert_called_once()


def test_adoption_aligns_legacy_main_log_with_restart_count(tmp_path: Path):
    """A legacy main log counts as restart 0, so without the rename the viewer
    would file it under a different restart than the container log."""
    serve_dir = _write_serve_logs(tmp_path, "1.log")
    manager, _clients = _build_serve_manager()
    manager._serve_log_dir = str(serve_dir)

    model_instance = new_model_instance(
        1, "qwen3-0.6b", 1, worker_id=1, state=ModelInstanceStateEnum.RUNNING
    )
    model_instance.restart_count = 5

    with patch.object(manager, "_start_container_log_persistence") as start_logs:
        manager._ensure_container_log_persistence(model_instance)
        # A later adoption with the target already in place must not overwrite it.
        (serve_dir / "1.log").write_text("newer owner", encoding="utf-8")
        manager._ensure_container_log_persistence(model_instance)

    assert start_logs.call_count == 2
    start_logs.assert_called_with(model_instance, resume=True)
    # The instance name holds a dot, which sanitizing turns into a dash so that
    # the directory name keeps exactly two segments.
    assert sorted(p.name for p in serve_dir.iterdir()) == ["1.log", "qwen3-0-6b.1"]
    moved = restart_log_dir(serve_dir, "qwen3-0.6b", 1, 5) / "main.log"
    assert moved.read_text(encoding="utf-8") == "x"


# --- vGPU allocation read-back (gpu_type_selector) ---

from gpustack.schemas.models import (  # noqa: E402
    ComputedResourceClaim,
    GPUTypeSelector,
)
from gpustack.worker.serve_manager import (  # noqa: E402
    _ALLOCATED_ACCELERATORS_ANNOTATION,
    _parse_allocated_accelerators,
)

_VGPU_ANNOTATION_VALUE = (
    '{"run-0": {"devices": {"groups": [{"id": "a100", "manufacturer": "nvidia",'
    ' "accelerators": [{"id": "GPU-uuid-1", "index": 1, "mode": 3,'
    ' "allocated": 640000}]}]}, "deviceIDs": ["a100:GPU-uuid-1:0124"]}}'
)


def test_parse_allocated_accelerators():
    accelerators = _parse_allocated_accelerators(
        {_ALLOCATED_ACCELERATORS_ANNOTATION: _VGPU_ANNOTATION_VALUE}
    )
    assert [a["id"] for a in accelerators] == ["GPU-uuid-1"]
    assert accelerators[0]["index"] == 1


def test_parse_allocated_accelerators_tolerates_skew():
    assert _parse_allocated_accelerators(None) == []
    assert _parse_allocated_accelerators({}) == []
    assert (
        _parse_allocated_accelerators({_ALLOCATED_ACCELERATORS_ANNOTATION: "not json"})
        == []
    )
    assert (
        _parse_allocated_accelerators({_ALLOCATED_ACCELERATORS_ANNOTATION: '["x"]'})
        == []
    )
    assert (
        _parse_allocated_accelerators(
            {_ALLOCATED_ACCELERATORS_ANNOTATION: '{"c": "unexpected"}'}
        )
        == []
    )


def _build_vgpu_manager(worker_id=1, device_index=1):
    clientset = MagicMock()
    clientset.model_instances.list.return_value = SimpleNamespace(items=[])
    clientset.workers.get.return_value = SimpleNamespace(
        status=SimpleNamespace(
            gpu_devices=[SimpleNamespace(uuid="GPU-uuid-1", index=device_index)]
        )
    )
    cfg = SimpleNamespace(log_dir="/tmp")
    manager = ServeManager(lambda: worker_id, lambda: clientset, cfg)
    manager._inference_backend_manager = MagicMock()
    # Allocation and failure reporting tests must not attach background log writers.
    manager._ensure_container_log_persistence = MagicMock()
    return manager, clientset


def _vgpu_model():
    model = new_model(1, "test", 1, huggingface_repo_id="Qwen/Qwen2.5-0.5B-Instruct")
    model.backend = BackendEnum.VLLM
    model.backend_version = "0.8.0"
    model.gpu_type_selector = GPUTypeSelector(
        type="pool-a100",
        accelerator_sliced_memory_percentage=50,
        accelerator_sliced_cores_percentage=50,
    )
    return model


def test_sync_vgpu_allocation_patches_main_addresses_and_rekeys_claim():
    manager, clientset = _build_vgpu_manager(worker_id=1, device_index=1)
    model = _vgpu_model()
    claim = ComputedResourceClaim(
        cpu=1.5,
        ram=2 * 1024**3,
        vram={0: 42949672960},
        non_model_workload=False,
        gpu_type_selector=model.gpu_type_selector,
    )

    model_instance = new_model_instance(
        1,
        "vgpu-instance",
        1,
        worker_id=1,
        state=ModelInstanceStateEnum.RUNNING,
        computed_resource_claim=claim,
    )
    clientset.model_instances.list.return_value = SimpleNamespace(
        items=[model_instance]
    )

    workload = SimpleNamespace(
        state="Running",
        annotations={_ALLOCATED_ACCELERATORS_ANNOTATION: _VGPU_ANNOTATION_VALUE},
    )

    with (
        patch("gpustack.worker.serve_manager.get_workload", return_value=workload),
        patch.object(manager, "_is_provisioning", return_value=False),
        patch.object(manager, "_get_model", return_value=model),
        patch.object(manager, "_update_model_instance") as update_model_instance,
    ):
        manager.sync_model_instances_state()

    update_model_instance.assert_called_once()
    _, kwargs = update_model_instance.call_args
    assert kwargs["gpu_addresses"] == ["GPU-uuid-1"]
    # The allocated card's index is backfilled for display and accounting.
    assert kwargs["gpu_indexes"] == [1]
    # Placeholder key 0 re-keyed to the allocated card index 1.
    assert kwargs["computed_resource_claim"].vram == {1: 42949672960}
    assert kwargs["computed_resource_claim"].model_dump(
        exclude={"vram"}
    ) == claim.model_dump(exclude={"vram"})


@pytest.mark.parametrize("non_model", [False, True], ids=["vgpu", "non-model"])
def test_state_sync_uses_scheduled_gpu_type_selection(non_model):
    manager, clientset = _build_vgpu_manager()
    model = _vgpu_model()
    model.backend = BackendEnum.CUSTOM
    selector = model.gpu_type_selector
    model.env = {"GPUSTACK_NON_MODEL_WORKLOAD": str(not non_model).lower()}
    model.gpu_type_selector = selector if non_model else None
    instance = new_model_instance(
        1,
        "custom-instance",
        1,
        worker_id=1,
        state=ModelInstanceStateEnum.RUNNING,
        computed_resource_claim=ComputedResourceClaim(
            vram={} if non_model else {0: 42949672960},
            non_model_workload=non_model,
            ram=2 * 1024**3,
            gpu_type_selector=None if non_model else selector,
        ),
    )
    clientset.model_instances.list.return_value = SimpleNamespace(items=[instance])
    workload = SimpleNamespace(state=WorkloadStatusStateEnum.RUNNING)

    with (
        patch("gpustack.worker.serve_manager.get_workload", return_value=workload),
        patch.object(manager, "_is_provisioning", return_value=False),
        patch.object(manager, "_get_model", return_value=model),
        patch.object(manager, "_sync_vgpu_allocation") as sync_allocation,
    ):
        manager.sync_model_instances_state()

    if non_model:
        sync_allocation.assert_not_called()
    else:
        sync_allocation.assert_called_once_with(instance, workload, True)


@pytest.mark.parametrize('coordinated', [False, True])
def test_sync_vgpu_allocation_patches_subordinate_worker(coordinated):
    manager, clientset = _build_vgpu_manager(worker_id=2, device_index=3)

    claim = ComputedResourceClaim(
        ram=2 * 1024**3,
        cpu=1.5,
        vram={0: 42949672960},
        non_model_workload=False,
        gpu_type_selector=_vgpu_model().gpu_type_selector,
    )
    sw = ModelInstanceSubordinateWorker(
        worker_id=2,
        worker_name="worker-2",
        worker_ip="10.0.0.2",
        state=ModelInstanceStateEnum.RUNNING,
        computed_resource_claim=claim,
    )
    model_instance = new_model_instance(
        1,
        "vgpu-distributed",
        1,
        worker_id=1,
        state=ModelInstanceStateEnum.RUNNING,
    )
    model_instance.distributed_servers = DistributedServers(
        mode=(
            DistributedServerCoordinateModeEnum.INITIALIZE_LATER
            if coordinated
            else DistributedServerCoordinateModeEnum.RUN_FIRST
        ),
        subordinate_workers=[sw],
    )
    if coordinated:
        model_instance.backend = BackendEnum.VLLM
        model_instance.distributed_servers.group_recovery = True
    clientset.model_instances.list.return_value = SimpleNamespace(
        items=[model_instance]
    )

    workload = SimpleNamespace(
        state="Running",
        annotations={_ALLOCATED_ACCELERATORS_ANNOTATION: _VGPU_ANNOTATION_VALUE},
    )

    with (
        patch("gpustack.worker.serve_manager.get_workload", return_value=workload),
        patch.object(manager, "_is_provisioning", return_value=False),
        patch.object(manager, "_get_model", return_value=_vgpu_model()),
        patch.object(manager, "_update_model_instance") as update_model_instance,
    ):
        manager.sync_model_instances_state()

    if coordinated:
        report = clientset.model_instances.report_workloads.call_args.kwargs['report']
        assert report.gpu_addresses == ['GPU-uuid-1']
        assert report.gpu_indexes == [3]
        assert report.computed_resource_claim.vram == {3: 42949672960}
        assert report.computed_resource_claim.model_dump(
            exclude={"vram"}
        ) == claim.model_dump(exclude={"vram"})
        return
    update_model_instance.assert_called_once()
    args, _ = update_model_instance.call_args
    assert args[0] == model_instance.id
    patched_sw = update_model_instance.call_args.kwargs[
        "distributed_servers.subordinate_workers.0"
    ]
    assert patched_sw.gpu_addresses == ["GPU-uuid-1"]
    assert patched_sw.gpu_indexes == [3]
    assert patched_sw.computed_resource_claim.vram == {3: 42949672960}
    assert patched_sw.computed_resource_claim.model_dump(
        exclude={"vram"}
    ) == claim.model_dump(exclude={"vram"})


def test_sync_vgpu_allocation_noop_without_annotation():
    manager, clientset = _build_vgpu_manager(worker_id=1)

    model_instance = new_model_instance(
        1,
        "vgpu-instance",
        1,
        worker_id=1,
        state=ModelInstanceStateEnum.RUNNING,
        computed_resource_claim=ComputedResourceClaim(vram={0: 42949672960}),
    )
    clientset.model_instances.list.return_value = SimpleNamespace(
        items=[model_instance]
    )

    workload = SimpleNamespace(state="Running", annotations={})

    with (
        patch("gpustack.worker.serve_manager.get_workload", return_value=workload),
        patch.object(manager, "_is_provisioning", return_value=False),
        patch.object(manager, "_get_model", return_value=_vgpu_model()),
        patch.object(manager, "_update_model_instance") as update_model_instance,
    ):
        manager.sync_model_instances_state()

    update_model_instance.assert_not_called()
    assert manager._log_persistence == {}


def test_error_state_surfaces_workload_state_message():
    manager, clientset = _build_vgpu_manager(worker_id=1)

    model_instance = new_model_instance(
        1,
        "vgpu-instance",
        1,
        worker_id=1,
        state=ModelInstanceStateEnum.INITIALIZING,
    )
    clientset.model_instances.list.return_value = SimpleNamespace(
        items=[model_instance]
    )

    workload = SimpleNamespace(
        state="Failed",
        state_message="Allocate failed due to no enough sliced units",
    )

    with (
        patch("gpustack.worker.serve_manager.get_workload", return_value=workload),
        patch.object(manager, "_is_provisioning", return_value=False),
        patch.object(manager, "_update_model_instance") as update_model_instance,
    ):
        manager.sync_model_instances_state()

    update_model_instance.assert_called_once_with(
        model_instance.id,
        state=ModelInstanceStateEnum.ERROR,
        state_message="Allocate failed due to no enough sliced units",
    )


def test_error_state_removes_the_compile_cache_that_failed_the_start(tmp_path):
    manager, clientset = _build_serve_manager()
    manager._config.cache_dir = str(tmp_path / "cache")
    manager._serve_log_dir = str(tmp_path / "logs")
    instance = new_model_instance(
        1, "qwen", 1, worker_id=1, state=ModelInstanceStateEnum.STARTING
    )
    clientset.model_instances.list.return_value = SimpleNamespace(items=[instance])
    entry = tmp_path / "cache/vllm/torch_compile_cache/torch_aot_compile/1041b8afcd"
    entry.mkdir(parents=True)
    log = container_log_path(Path(manager._serve_log_dir), "qwen", 1, 0)
    log.parent.mkdir(parents=True)
    log.write_text(f"InductorError: RuntimeError: Failed to import {entry}/a.py\n")

    with (
        patch(
            "gpustack.worker.serve_manager.get_workload",
            return_value=SimpleNamespace(state="Failed", state_message=""),
        ),
        patch.object(manager, "_is_provisioning", return_value=False),
        patch.object(manager, "_update_model_instance") as update,
    ):
        manager.sync_model_instances_state()

    assert not entry.exists()
    assert update.call_args.kwargs["state"] == ModelInstanceStateEnum.ERROR


@pytest.mark.parametrize(
    "state, injected, stops",
    [
        (ModelInstanceStateEnum.STARTING, ["--load-format=fastsafetensors"], True),
        (ModelInstanceStateEnum.STARTING, ["--host", "h"], False),
        # A replica that served had read its weights before it failed.
        (ModelInstanceStateEnum.RUNNING, ["--load-format=fastsafetensors"], False),
    ],
)
def test_a_failed_start_with_fastsafetensors_is_not_repeated(
    tmp_path, state, injected, stops
):
    manager, clientset = _build_serve_manager()
    manager._config.cache_dir = str(tmp_path / "cache")
    manager._serve_log_dir = str(tmp_path / "logs")
    instance = new_model_instance(1, "qwen", 1, worker_id=1, state=state)
    instance.injected_backend_parameters = injected
    clientset.model_instances.list.return_value = SimpleNamespace(items=[instance])

    with (
        patch(
            "gpustack.worker.serve_manager.get_workload",
            return_value=SimpleNamespace(state="Failed", state_message=""),
        ),
        patch.object(manager, "_is_provisioning", return_value=False),
        patch.object(manager, "_update_model_instance") as update,
    ):
        manager.sync_model_instances_state()

    assert fast_load_failed_before(manager._serve_log_dir, 1) == stops
    assert update.call_args.kwargs["state"] == ModelInstanceStateEnum.ERROR


def test_error_state_falls_back_to_generic_message():
    manager, clientset = _build_vgpu_manager(worker_id=1)

    model_instance = new_model_instance(
        1,
        "vgpu-instance",
        1,
        worker_id=1,
        state=ModelInstanceStateEnum.INITIALIZING,
    )
    clientset.model_instances.list.return_value = SimpleNamespace(
        items=[model_instance]
    )

    with (
        patch(
            "gpustack.worker.serve_manager.get_workload",
            return_value=SimpleNamespace(state="Failed"),
        ),
        patch.object(manager, "_is_provisioning", return_value=False),
        patch.object(manager, "_update_model_instance") as update_model_instance,
    ):
        manager.sync_model_instances_state()

    update_model_instance.assert_called_once_with(
        model_instance.id,
        state=ModelInstanceStateEnum.ERROR,
        state_message="Inference server exited or unhealthy.",
    )


def _workload_exit(name="default", exit_code=None, reason="", started_at=""):
    return SimpleNamespace(
        name=name, exit_code=exit_code, reason=reason, started_at=started_at
    )


def test_error_state_surfaces_the_container_exit_code():
    """gpustack/gpustack#4217: the exit code must reach the instance, not just
    the runtime's workload status."""
    manager, clientset = _build_vgpu_manager(worker_id=1)

    model_instance = new_model_instance(
        1,
        "vgpu-instance",
        1,
        worker_id=1,
        state=ModelInstanceStateEnum.INITIALIZING,
    )
    clientset.model_instances.list.return_value = SimpleNamespace(
        items=[model_instance]
    )

    workload = SimpleNamespace(
        state="Failed",
        state_message="Error",
        exits=[
            _workload_exit(
                exit_code=7, reason="Error", started_at="2026-01-01T00:00:01Z"
            )
        ],
    )

    with (
        patch("gpustack.worker.serve_manager.get_workload", return_value=workload),
        patch.object(manager, "_is_provisioning", return_value=False),
        patch.object(manager, "_update_model_instance") as update_model_instance,
    ):
        manager.sync_model_instances_state()

    update_model_instance.assert_called_once_with(
        model_instance.id,
        state=ModelInstanceStateEnum.ERROR,
        state_message="Inference workload stopped serving. Error (exit code 7)",
    )


@pytest.mark.parametrize(
    "stuck_restart, deferred", [(1, True), (0, False)], ids=["same", "earlier"]
)
def test_a_generation_that_will_not_stop_holds_off_only_its_own_files(
    tmp_path: Path, stuck_restart, deferred
):
    """Two writers on one log truncate each other's shards, so a generation
    still holding the files keeps the next one out -- and keeps its place in
    the registry while it does, because that record is all the sync after it
    has to recognise that there is still something to wait for. One stuck on
    an earlier restart writes other files: holding the new restart back would
    lose its logs, as nothing retries a start for a container not yet running."""
    manager, _clients = _build_serve_manager()
    manager._serve_log_dir = str(tmp_path / "serve")
    blocked_in_the_runtime = SimpleNamespace(
        name="log-persist-qwen", is_alive=lambda: True, join=lambda timeout: None
    )
    stuck = _LogPersistence(threading.Event(), blocked_in_the_runtime, stuck_restart)
    manager._log_persistence[1] = stuck
    model_instance = new_model_instance(1, "qwen", 1)
    model_instance.restart_count = 1

    with patch.object(threading.Thread, "start") as started:
        manager._start_container_log_persistence(model_instance)

    assert started.call_count == (0 if deferred else 2)
    assert (manager._log_persistence[1] is stuck) is deferred


@pytest.mark.asyncio
async def test_listing_the_restarts_does_not_walk_once_per_stream(tmp_path: Path):
    """The listing reads each retained restart and the streams it has. A walk
    per restart or per stream multiplies its cost by restarts times containers,
    so it walks the instance's logs once, however many there are."""

    async def walks(serve_dir: Path, restarts, names) -> int:
        for restart_count in restarts:
            _write_restart_logs(serve_dir, "qwen", 1, restart_count, *names)
        config = SimpleNamespace(log_dir=str(serve_dir.parent))
        request = SimpleNamespace(
            app=SimpleNamespace(state=SimpleNamespace(config=config))
        )
        # Counted at both names: the route holds its own reference to the walk.
        counted = MagicMock(side_effect=instance_log_files)
        with (
            patch("gpustack.routes.worker.logs.instance_log_files", counted),
            patch("gpustack.worker.log_sources.instance_log_files", counted),
        ):
            await get_serve_log_options(request, 1)
        return counted.call_count

    one = await walks(tmp_path / "one" / "serve", [2], ["main.log", "container.log"])
    many = await walks(
        tmp_path / "many" / "serve",
        [2, 3, 4],
        ["main.log", "container.log", "container.ray-head.log"],
    )

    assert (one, many) == (1, 1)


def test_workload_failure_appends_the_exit_code():
    """Both backends must answer gpustack/gpustack#4217, and they arrive at it
    differently: Docker names the reason on state_message, Kubernetes leaves it
    empty and the exits are the only source."""
    assert (
        _describe_workload_failure(
            SimpleNamespace(
                state_message="OOMKilled",
                exits=[_workload_exit(exit_code=137, reason="OOMKilled")],
            )
        )
        == "OOMKilled (exit code 137)"
    )
    assert (
        _describe_workload_failure(
            SimpleNamespace(
                state_message="",
                exits=[_workload_exit(exit_code=1, reason="Error")],
            )
        )
        == "Error (exit code 1)"
    )


@pytest.mark.parametrize(
    "claim, tells_pool_wait",
    [
        ("required accelerators [GPU-1]", True),
        ("required accelerators []", True),
        (
            'accelerators outside every resource pool: it belongs to resource pool "p"',
            False,
        ),
    ],
)
def test_workload_failure_identifies_refused_required_ids(claim, tells_pool_wait):
    message = (
        "Pod was rejected: Allocate failed due to rpc error: code = "
        f"FailedPrecondition desc = pod ns/a may take only {claim}, "
        "cannot allocate card rtx:GPU-2, which is unexpected"
    )
    workload = SimpleNamespace(state_message=message, exits=[])
    ordinary = SimpleNamespace(computed_resource_claim=None)
    pooled = SimpleNamespace(computed_resource_claim=SimpleNamespace(device_pool=True))
    assert _describe_workload_failure(workload, ordinary) == message
    assert _describe_workload_failure(workload, pooled) == (
        POOL_GPU_IN_USE if tells_pool_wait else message
    )


def test_workload_failure_keeps_the_image_pull_diagnosis():
    """gpustack/gpustack#5869: a container blocked on its image pull never
    terminated, so it has no exit code, and its state message already carries
    the registry error the Pod's Events explain it with. Nothing may displace
    or pad it."""
    message = (
        'ImagePullBackOff: Back-off pulling image "registry.invalid/nope:latest"; '
        "Failed to pull image: not found"
    )

    assert (
        _describe_workload_failure(
            SimpleNamespace(
                state_message=message,
                exits=[_workload_exit(reason="ImagePullBackOff")],
            )
        )
        == message
    )


def test_workload_failure_names_each_container_when_several_exit():
    assert (
        _describe_workload_failure(
            SimpleNamespace(
                state_message="",
                exits=[
                    _workload_exit(exit_code=1, reason="Error"),
                    _workload_exit(name="ray-head", exit_code=137, reason="OOMKilled"),
                ],
            )
        )
        == "Error, OOMKilled (default exit code 1, ray-head exit code 137)"
    )


def test_workload_failure_falls_back_when_the_workload_explains_nothing():
    # A workload reaped out from under the sync, and one that failed without a
    # message or any exit entry (the pre-0.2.3 shape, which has no `exits` at
    # all) both land on the generic message.
    assert _describe_workload_failure(None) == "Inference server exited or unhealthy."
    assert (
        _describe_workload_failure(SimpleNamespace(state="Failed"))
        == "Inference server exited or unhealthy."
    )
    assert (
        _describe_workload_failure(
            SimpleNamespace(state_message="", exits=[_workload_exit(exit_code=2)])
        )
        == "Inference server exited or unhealthy. (exit code 2)"
    )


def test_sync_vgpu_allocation_defers_when_card_not_in_reported_devices():
    """M6: an allocated UUID missing from the worker's reported devices must
    not leave the claim charged to a wrong placeholder index — defer instead
    of patching."""
    manager, clientset = _build_vgpu_manager(worker_id=1, device_index=1)
    # The reported device carries a different UUID than the annotation's.
    clientset.workers.get.return_value = SimpleNamespace(
        status=SimpleNamespace(gpu_devices=[SimpleNamespace(uuid="GPU-other", index=1)])
    )

    model_instance = new_model_instance(
        1,
        "vgpu-instance",
        1,
        worker_id=1,
        state=ModelInstanceStateEnum.RUNNING,
        computed_resource_claim=ComputedResourceClaim(vram={0: 42949672960}),
    )
    clientset.model_instances.list.return_value = SimpleNamespace(
        items=[model_instance]
    )

    workload = SimpleNamespace(
        state="Running",
        annotations={_ALLOCATED_ACCELERATORS_ANNOTATION: _VGPU_ANNOTATION_VALUE},
    )

    with (
        patch("gpustack.worker.serve_manager.get_workload", return_value=workload),
        patch.object(manager, "_is_provisioning", return_value=False),
        patch.object(manager, "_get_model", return_value=_vgpu_model()),
        patch.object(manager, "_update_model_instance") as update_model_instance,
    ):
        manager.sync_model_instances_state()

    for call in update_model_instance.call_args_list:
        _, kwargs = call
        assert "gpu_addresses" not in kwargs
        assert "gpu_indexes" not in kwargs
        assert "computed_resource_claim" not in kwargs


def test_sync_vgpu_allocation_steady_state_skips_worker_fetch():
    """M7: once addresses, indexes and the re-keyed claim agree with the
    annotation, the sync must not call the workers API again."""
    manager, clientset = _build_vgpu_manager(worker_id=1, device_index=1)

    model_instance = new_model_instance(
        1,
        "vgpu-instance",
        1,
        worker_id=1,
        state=ModelInstanceStateEnum.RUNNING,
        computed_resource_claim=ComputedResourceClaim(vram={1: 42949672960}),
    )
    model_instance.gpu_addresses = ["GPU-uuid-1"]
    model_instance.gpu_indexes = [1]
    clientset.model_instances.list.return_value = SimpleNamespace(
        items=[model_instance]
    )

    workload = SimpleNamespace(
        state="Running",
        annotations={_ALLOCATED_ACCELERATORS_ANNOTATION: _VGPU_ANNOTATION_VALUE},
    )

    with (
        patch("gpustack.worker.serve_manager.get_workload", return_value=workload),
        patch.object(manager, "_is_provisioning", return_value=False),
        patch.object(manager, "_get_model", return_value=_vgpu_model()),
        patch.object(manager, "_update_model_instance"),
    ):
        manager.sync_model_instances_state()

    clientset.workers.get.assert_not_called()


@pytest.mark.parametrize(
    "case", ["fresh_two_cards", "legacy_collapsed", "partial_missing"]
)
def test_sync_vgpu_allocation_multi_card_per_card_heal_and_defer(case):
    per_card = 80 * 1024**3
    manager, clientset = _build_vgpu_manager(worker_id=1, device_index=3)
    devices = [
        SimpleNamespace(uuid="GPU-uuid-3", index=3, type="cuda"),
        SimpleNamespace(uuid="GPU-uuid-4", index=4, type="cuda"),
    ]
    if case == "partial_missing":
        devices = devices[:1]
    clientset.workers.get.return_value = SimpleNamespace(
        status=SimpleNamespace(gpu_devices=devices)
    )

    model_instance = new_model_instance(
        1,
        "vgpu-multi",
        1,
        worker_id=1,
        state=ModelInstanceStateEnum.RUNNING,
        computed_resource_claim=ComputedResourceClaim(vram={0: per_card, 1: per_card}),
    )
    model_instance.gpu_type = "cuda"
    if case == "legacy_collapsed":
        model_instance.gpu_addresses = ["GPU-uuid-3", "GPU-uuid-4"]
        model_instance.gpu_indexes = [3]
        model_instance.computed_resource_claim = ComputedResourceClaim(
            vram={3: per_card * 2}
        )
    clientset.model_instances.list.return_value = SimpleNamespace(
        items=[model_instance]
    )

    two_card_annotation = (
        '{"run-0": {"devices": {"groups": [{"id": "h100", "manufacturer": "nvidia",'
        ' "accelerators": ['
        '{"id": "GPU-uuid-3", "index": 3, "mode": 0, "allocated": 800000},'
        '{"id": "GPU-uuid-4", "index": 4, "mode": 0, "allocated": 800000}'
        ']}]}}}'
    )
    workload = SimpleNamespace(
        state="Running",
        annotations={_ALLOCATED_ACCELERATORS_ANNOTATION: two_card_annotation},
    )

    model = _vgpu_model()
    model.gpu_type_selector = GPUTypeSelector(type="h100-whole")

    with (
        patch("gpustack.worker.serve_manager.get_workload", return_value=workload),
        patch.object(manager, "_is_provisioning", return_value=False),
        patch.object(manager, "_get_model", return_value=model),
        patch.object(manager, "_update_model_instance") as update_model_instance,
    ):
        manager.sync_model_instances_state()

    if case == "partial_missing":
        for call in update_model_instance.call_args_list:
            _, kwargs = call
            assert "gpu_addresses" not in kwargs
            assert "gpu_indexes" not in kwargs
            assert "computed_resource_claim" not in kwargs
    else:
        update_model_instance.assert_called_once()
        _, kwargs = update_model_instance.call_args
        if case == "fresh_two_cards":
            assert kwargs["gpu_addresses"] == ["GPU-uuid-3", "GPU-uuid-4"]
        assert kwargs["gpu_indexes"] == [3, 4]
        assert kwargs["computed_resource_claim"].vram == {3: per_card, 4: per_card}


@pytest.mark.parametrize("is_main_worker", [True, False])
def test_sync_vgpu_allocation_fences_stale_restart_round_while_starting(
    is_main_worker,
):
    per_card = 80 * 1024**3
    worker_id = 1 if is_main_worker else 2
    manager, clientset = _build_vgpu_manager(worker_id=worker_id, device_index=5)
    clientset.workers.get.return_value = SimpleNamespace(
        status=SimpleNamespace(
            gpu_devices=[
                SimpleNamespace(uuid="GPU-uuid-5", index=5, type="cuda"),
                SimpleNamespace(uuid="GPU-uuid-6", index=6, type="cuda"),
            ]
        )
    )

    two_card_annotation = (
        '{"run-0": {"devices": {"groups": [{"id": "h100", "manufacturer": "nvidia",'
        ' "accelerators": ['
        '{"id": "GPU-uuid-5", "index": 5, "mode": 0, "allocated": 800000},'
        '{"id": "GPU-uuid-6", "index": 6, "mode": 0, "allocated": 800000}'
        ']}]}}}'
    )
    workload = SimpleNamespace(
        state="Running",
        annotations={_ALLOCATED_ACCELERATORS_ANNOTATION: two_card_annotation},
    )

    observed = new_model_instance(
        7,
        "vgpu-fenced",
        1,
        worker_id=1,
        state=ModelInstanceStateEnum.STARTING,
        gpu_indexes=None,
        computed_resource_claim=ComputedResourceClaim(vram={0: per_card, 1: per_card}),
    )
    observed.gpu_type = "cuda"
    observed.restart_count = 1
    if not is_main_worker:
        observed.distributed_servers = DistributedServers(
            subordinate_workers=[
                ModelInstanceSubordinateWorker(
                    worker_id=2,
                    worker_name="worker-2",
                    worker_ip="10.0.0.2",
                    state=ModelInstanceStateEnum.STARTING,
                    gpu_type="cuda",
                    gpu_indexes=None,
                    computed_resource_claim=ComputedResourceClaim(
                        vram={0: per_card, 1: per_card}
                    ),
                )
            ]
        )

    newer_round = observed.model_copy(
        deep=True,
        update={
            "restart_count": 2,
            "gpu_addresses": ["GPU-uuid-3", "GPU-uuid-4"],
            "gpu_indexes": [3, 4],
            "computed_resource_claim": ComputedResourceClaim(
                vram={3: per_card, 4: per_card}
            ),
        },
    )
    clientset.model_instances.get.return_value = newer_round

    with pytest.raises(
        RuntimeError, match="Instance assignment changed during readiness check"
    ):
        manager._sync_vgpu_allocation(observed, workload, is_main_worker=is_main_worker)

    clientset.model_instances.get.assert_called_with(id=7, use_cache=False)
    clientset.model_instances.update.assert_not_called()
    assert manager._refresh_after_readiness_conflict.is_set()


# --- inference health probe: which member of a group answers for it -------- #


def _group_model():
    """A 1P1D group with a managed router, as the worker sees the Model row."""
    from gpustack.schemas.models import DisaggregationSpec, PDModeEnum, RoleSpec
    from gpustack.server.pd.mode_catalog import load_pd_modes

    load_pd_modes()
    model = new_model(
        1,
        "qwen3-0.6b",
        1,
        huggingface_repo_id="Qwen/Qwen3-0.6B",
        backend=BackendEnum.VLLM,
    )
    model.roles = [
        RoleSpec(name="prefill", replicas=1),
        RoleSpec(name="decode", replicas=1),
        RoleSpec(name="router", replicas=1),
    ]
    model.disaggregation = DisaggregationSpec(mode=PDModeEnum.VLLM_NIXL)
    model.env = {"GPUSTACK_MODEL_INFERENCE_HEALTH_CHECK_ENABLED": "true"}
    return model


def _member(instance_id: int, role: str):
    mi = new_model_instance(
        instance_id,
        f"qwen3-{role}",
        1,
        worker_id=1,
        state=ModelInstanceStateEnum.RUNNING,
    )
    mi.role = role
    return mi


def test_an_engine_role_is_probed_but_not_with_a_real_request():
    """Every RUNNING member needs an answer — the readiness probe is asked once
    on the way into RUNNING and never again, so this is the only thing that
    finds an engine that is listening and no longer answering.

    A prefill and a decode get the cheap question: the same GET the readiness
    probe uses. Measured on a live 1P1D, each answers a chat completion on its
    own in ~0.1s, so a real request there costs a generation and the KV cache
    behind it and still only reports on that member."""
    manager, _ = _build_serve_manager()
    model = _group_model()

    members = {
        "prefill": _member(1, "prefill"),
        "decode": _member(2, "decode"),
        "router": _member(3, "router"),
    }
    for mi in members.values():
        manager._model_instance_by_instance_id[mi.id] = mi
        manager._model_cache_by_instance[mi.id] = model

    inferred, probed = [], []
    with (
        patch(
            "gpustack.worker.serve_manager.is_inference_ready",
            side_effect=lambda mi, m, timeout=15, **kwargs: inferred.append(mi.role)
            or True,
        ),
        patch(
            "gpustack.worker.serve_manager.is_ready",
            side_effect=lambda b, mi, p=None, m=None, timeout=1, **kwargs: (
                probed.append(mi.role) or True
            ),
        ),
    ):
        manager.sync_model_instances_inference_health()

    # The router carries the real request: it is where a request meets both
    # roles, so its answer covers the KV path between them.
    assert inferred == ["router"]
    # The engine roles are still checked, just not with a generation.
    assert sorted(probed) == ["decode", "prefill"]


def test_an_engine_role_that_stops_answering_is_marked_error():
    """The failure this exists for: the container is healthy, the process is
    alive, and the server behind it has stopped answering. Nothing else in the
    worker notices that on a member that already reached RUNNING."""
    manager, _ = _build_serve_manager()
    model = _group_model()
    model.env["GPUSTACK_MODEL_INFERENCE_HEALTH_CHECK_FAILURE_THRESHOLD"] = "1"

    prefill = _member(1, "prefill")
    manager._model_instance_by_instance_id[prefill.id] = prefill
    manager._model_cache_by_instance[prefill.id] = model

    with (
        patch("gpustack.worker.serve_manager.is_ready", return_value=False),
        patch.object(manager, "_update_model_instance") as update,
    ):
        manager.sync_model_instances_inference_health()

    update.assert_called_once()
    assert update.call_args.kwargs["state"] == ModelInstanceStateEnum.ERROR


def test_a_role_less_instance_is_still_probed():
    """A plain LLM deployment can answer the minimal inference request."""
    manager, _ = _build_serve_manager()
    model = new_model(
        1,
        "qwen3-0.6b",
        1,
        huggingface_repo_id="Qwen/Qwen3-0.6B",
        backend=BackendEnum.VLLM,
    )
    model.env = {"GPUSTACK_MODEL_INFERENCE_HEALTH_CHECK_ENABLED": "true"}

    mi = new_model_instance(
        1, "plain", 1, worker_id=1, state=ModelInstanceStateEnum.RUNNING
    )
    manager._model_instance_by_instance_id[mi.id] = mi
    manager._model_cache_by_instance[mi.id] = model

    probed = []
    with patch(
        "gpustack.worker.serve_manager.is_inference_ready",
        side_effect=lambda mi, m, timeout=15, **kwargs: probed.append(mi.name) or True,
    ):
        manager.sync_model_instances_inference_health()

    assert probed == ["plain"]


@pytest.mark.parametrize(
    "category, backend, backend_path, model_path, expected_path",
    [
        (CategoryEnum.TEXT_TO_SPEECH, BackendEnum.VLLM, None, None, "/health"),
        (CategoryEnum.TEXT_TO_SPEECH, BackendEnum.VOX_BOX, None, None, "/v1/models"),
        (CategoryEnum.SPEECH_TO_TEXT, BackendEnum.VLLM, None, None, "/health"),
        (
            CategoryEnum.IMAGE,
            BackendEnum.VLLM,
            "/backend-health",
            None,
            "/backend-health",
        ),
        (CategoryEnum.VIDEO, BackendEnum.VLLM, "/backend-health", "/ready", "/ready"),
        (CategoryEnum.UNKNOWN, BackendEnum.VLLM, None, None, "/health"),
        (CategoryEnum.DECISION, BackendEnum.VLLM, None, None, "/health"),
    ],
)
def test_running_probe_uses_health_endpoint_for_unsupported_categories(
    category, backend, backend_path, model_path, expected_path
):
    manager, _ = _build_serve_manager()
    model = new_model(
        1,
        "plain",
        huggingface_repo_id="example/model",
        backend=backend,
        categories=[category],
        owner_principal_id=42,
    )
    model.env = {
        "GPUSTACK_MODEL_INFERENCE_HEALTH_CHECK_ENABLED": "true",
        "GPUSTACK_MODEL_INFERENCE_HEALTH_CHECK_INTERVAL": "60",
        "GPUSTACK_MODEL_INFERENCE_HEALTH_CHECK_TIMEOUT": "23",
        "GPUSTACK_MODEL_INFERENCE_HEALTH_CHECK_FAILURE_THRESHOLD": "2",
    }
    if model_path is not None:
        model.env["GPUSTACK_MODEL_HEALTH_CHECK_PATH"] = model_path
    lookup = manager._inference_backend_manager.get_backend_by_name
    lookup.return_value = InferenceBackend(
        backend_name=backend, health_check_path=backend_path
    )
    mi = _member(1, None)
    mi.worker_ip, mi.port = "10.0.0.1", 8000
    manager._model_instance_by_instance_id[mi.id] = mi
    manager._model_cache_by_instance[mi.id] = model

    with (
        patch("gpustack.worker.serve_manager.requests.get") as get,
        patch("gpustack.worker.serve_manager.requests.post") as post,
        patch("gpustack.worker.serve_manager.time.time", return_value=100) as clock,
        patch.object(manager, "_update_model_instance") as update,
    ):
        get.return_value.status_code = 503
        manager.sync_model_instances_inference_health()
        get.assert_called_once_with(f"http://10.0.0.1:8000{expected_path}", timeout=23)
        update.assert_not_called()

        clock.return_value += 60
        manager.sync_model_instances_inference_health()

    post.assert_not_called()
    lookup.assert_called_with(backend, 42)
    assert get.call_count == 2
    update.assert_called_once_with(
        mi.id,
        readiness_observation=mi,
        state=ModelInstanceStateEnum.ERROR,
        state_message="Inference health check failed.",
    )


@pytest.mark.parametrize("category", [CategoryEnum.LLM, CategoryEnum.TEXT_TO_SPEECH])
@pytest.mark.parametrize(
    "change",
    [
        {"restart_count": 2},
        {"state": ModelInstanceStateEnum.STARTING},
        {"worker_id": 2},
        {"name": "replacement"},
        None,
        "provisioning",
    ],
)
def test_running_probe_discards_failure_after_local_assignment_changes(
    category, change
):
    manager, _ = _build_serve_manager()
    model = new_model(
        1, "plain", huggingface_repo_id="example/model", categories=[category]
    )
    model.env = {
        "GPUSTACK_MODEL_INFERENCE_HEALTH_CHECK_ENABLED": "true",
        "GPUSTACK_MODEL_INFERENCE_HEALTH_CHECK_FAILURE_THRESHOLD": "1",
    }
    mi = _member(1, None)
    mi.worker_ip, mi.port = "10.0.0.1", 8000
    mi.restart_count = 1
    manager._model_instance_by_instance_id[mi.id] = mi
    manager._model_cache_by_instance[mi.id] = model
    manager._inference_backend_manager.get_backend_by_name.return_value = None

    def fail_probe(*args, **kwargs):
        with manager._model_instance_start_lock:
            if change is None:
                manager._model_instance_by_instance_id.pop(mi.id)
            elif change == "provisioning":
                process = MagicMock()
                process.is_alive.return_value = True
                manager._provisioning_processes[mi.id] = process
            else:
                manager._model_instance_by_instance_id[mi.id] = mi.model_copy(
                    update=change
                )
        return SimpleNamespace(status_code=503)

    method = "get" if category == CategoryEnum.TEXT_TO_SPEECH else "post"
    with (
        patch(
            f"gpustack.worker.serve_manager.requests.{method}", side_effect=fail_probe
        ) as probe,
        patch.object(manager, "_report_model_instance") as report,
    ):
        manager.sync_model_instances_inference_health()

    probe.assert_called_once()
    report.assert_not_called()
    assert mi.id not in manager._inference_health_check_failures


@pytest.mark.parametrize(
    "change", [{"state": ModelInstanceStateEnum.ERROR}, {"worker_id": 2}]
)
def test_running_probe_clears_failures_when_assignment_changes_during_error_report(
    change,
):
    manager, _ = _build_serve_manager()
    model = new_model(1, "plain", huggingface_repo_id="example/model")
    model.env = {
        "GPUSTACK_MODEL_INFERENCE_HEALTH_CHECK_ENABLED": "true",
        "GPUSTACK_MODEL_INFERENCE_HEALTH_CHECK_FAILURE_THRESHOLD": "1",
    }
    mi = _member(1, None)
    manager._model_instance_by_instance_id[mi.id] = mi
    manager._model_cache_by_instance[mi.id] = model

    def report_error(instance, **fields):
        with manager._model_instance_start_lock:
            manager._model_instance_by_instance_id[instance.id] = instance.model_copy(
                update=change
            )

    with (
        patch.object(manager, "_probe_running_instance", return_value=False),
        patch.object(
            manager, "_report_model_instance", side_effect=report_error
        ) as report,
    ):
        manager.sync_model_instances_inference_health()

    report.assert_called_once_with(
        mi,
        fence_assignment=True,
        state=ModelInstanceStateEnum.ERROR,
        state_message="Inference health check failed.",
    )
    assert mi.id not in manager._inference_health_check_failures


@pytest.mark.parametrize("server_restart_count", [1, 2])
def test_running_probe_reports_error_only_to_observed_server_round(
    server_restart_count,
):
    manager, clients = _build_serve_manager()
    model = new_model(1, "plain", huggingface_repo_id="example/model")
    model.env = {
        "GPUSTACK_MODEL_INFERENCE_HEALTH_CHECK_ENABLED": "true",
        "GPUSTACK_MODEL_INFERENCE_HEALTH_CHECK_FAILURE_THRESHOLD": "1",
    }
    mi = _member(1, None)
    mi.source, mi.local_path = SourceEnum.LOCAL_PATH, "/model"
    mi.restart_count = 1
    manager._model_instance_by_instance_id[mi.id] = mi
    manager._model_cache_by_instance[mi.id] = model
    clients.model_instances.get.return_value = mi.model_copy(
        update={"restart_count": server_restart_count}
    )

    with patch.object(manager, "_probe_running_instance", return_value=False):
        manager.sync_model_instances_inference_health()

    if server_restart_count == mi.restart_count:
        clients.model_instances.update.assert_called_once()
        update = clients.model_instances.update.call_args.kwargs["model_update"]
        assert update.restart_count == mi.restart_count
        assert update.state == ModelInstanceStateEnum.ERROR
    else:
        clients.model_instances.get.assert_called_with(id=mi.id, use_cache=False)
        clients.model_instances.update.assert_not_called()
        assert manager._refresh_after_readiness_conflict.is_set()


@pytest.mark.parametrize(
    "backend, backend_path, model_path, expected_path",
    [
        (BackendEnum.CUSTOM, "/backend-health", None, "/backend-health"),
        ("vendor-engine", "/backend-health", None, "/backend-health"),
        ("vendor-engine", None, "/ready", "/ready"),
        (BackendEnum.CUSTOM, None, None, None),
        ("vendor-engine", None, None, None),
    ],
)
def test_running_probe_uses_configured_custom_backend_health_endpoint(
    backend, backend_path, model_path, expected_path
):
    manager, _ = _build_serve_manager()
    model = new_model(1, "custom", huggingface_repo_id="example/model", backend=backend)
    if model_path is not None:
        model.env = {"GPUSTACK_MODEL_HEALTH_CHECK_PATH": model_path}
    manager._inference_backend_manager.get_backend_by_name.return_value = (
        InferenceBackend(backend_name=backend, health_check_path=backend_path)
    )
    mi = _member(1, None)
    mi.worker_ip, mi.port = "10.0.0.1", 8000

    with (
        patch("gpustack.worker.serve_manager.requests.get") as get,
        patch("gpustack.worker.serve_manager.requests.post") as post,
    ):
        get.return_value.status_code = 200
        assert manager._probe_running_instance(mi, model, timeout=23) is True

    post.assert_not_called()
    if expected_path is None:
        get.assert_not_called()
    else:
        get.assert_called_once_with(f"http://10.0.0.1:8000{expected_path}", timeout=23)


def test_the_managed_router_is_not_skipped_as_a_custom_backend():
    """The router is only *launched* as a custom backend; it serves the group's
    OpenAI API, which is precisely what this probe calls. Reading it as "custom,
    so there is no standard API" would skip the one member worth probing."""
    from gpustack.worker.pd_router import apply_managed_router
    from gpustack.worker.serve_manager import is_inference_ready

    projected = apply_managed_router(_group_model(), "router")
    assert projected.backend == BackendEnum.CUSTOM

    router = _member(3, "router")
    router.worker_ip = "192.168.13.3"
    router.port = 40054

    with patch("gpustack.worker.serve_manager.requests.post") as post:
        post.return_value = SimpleNamespace(status_code=200)
        assert is_inference_ready(router, projected) is True

    assert post.called, "a managed router must actually be probed"
    assert post.call_args[0][0].endswith("/v1/chat/completions")


@pytest.mark.parametrize("backend", [BackendEnum.CUSTOM, "vendor-engine"])
def test_a_genuinely_custom_backend_is_still_skipped(backend):
    """Nothing here claims to know what a user's own binary serves."""
    from gpustack.worker.serve_manager import is_inference_ready

    model = new_model(
        1,
        "custom-thing",
        1,
        huggingface_repo_id="org/repo",
        backend=backend,
        categories=[CategoryEnum.LLM],
    )
    mi = new_model_instance(
        1, "custom-thing", 1, worker_id=1, state=ModelInstanceStateEnum.RUNNING
    )
    mi.worker_ip, mi.port = "192.168.13.3", 40054

    with patch("gpustack.worker.serve_manager.requests.post") as post:
        assert is_inference_ready(mi, model, backend_family=backend) is True
    post.assert_not_called()


@pytest.mark.parametrize("health_check_path", ["/ready", None])
def test_running_probe_uses_health_endpoint_for_implicit_custom_gguf(health_check_path):
    from gpustack.worker.serve_manager import is_inference_ready

    manager, _ = _build_serve_manager()
    model = new_model(
        1,
        "gguf",
        huggingface_repo_id="example/model",
        huggingface_filename="model.gguf",
    )
    assert model.backend is None
    manager._inference_backend_manager.get_backend_by_name.return_value = (
        InferenceBackend(
            backend_name=BackendEnum.CUSTOM, health_check_path=health_check_path
        )
    )
    mi = _member(1, None)
    mi.worker_ip, mi.port = "10.0.0.1", 8000

    with (
        patch("gpustack.worker.serve_manager.requests.get") as get,
        patch("gpustack.worker.serve_manager.requests.post") as post,
    ):
        get.return_value.status_code = 200
        assert manager._probe_running_instance(mi, model, timeout=23) is True
        assert is_inference_ready(mi, model) is True

    post.assert_not_called()
    if health_check_path is None:
        get.assert_not_called()
    else:
        get.assert_called_once_with(
            f"http://10.0.0.1:8000{health_check_path}", timeout=23
        )


@pytest.mark.parametrize("family", [BackendEnum.VLLM, BackendEnum.SGLANG])
@pytest.mark.parametrize("status, ready", [(200, True), (503, False)])
def test_independent_backend_posts_inference_health_probe(family, status, ready):
    from gpustack.worker.serve_manager import is_inference_ready

    manager, clientset = _build_serve_manager()
    model = new_model(
        1,
        "vendor-model",
        huggingface_repo_id="org/repo",
        backend="vendor-engine",
        categories=[CategoryEnum.LLM],
    )
    clientset.models.get.return_value = model
    manager._inference_backend_manager.get_backend_by_name.return_value = (
        InferenceBackend(backend_name=model.backend, backend_family=family)
    )
    mi = new_model_instance(
        1, model.name, model.id, worker_id=1, state=ModelInstanceStateEnum.RUNNING
    )
    mi.worker_ip, mi.port = "192.168.13.3", 40054

    with patch("gpustack.worker.serve_manager.requests.post") as post:
        post.return_value.status_code = status
        assert (
            is_inference_ready(
                mi,
                manager._get_model(mi),
                timeout=23,
                allow_redirects=False,
                backend_family=family,
            )
            is ready
        )

    post.assert_called_once_with(
        "http://192.168.13.3:40054/v1/chat/completions",
        json={
            "model": model.name,
            "messages": [{"role": "user", "content": "ping"}],
            "max_tokens": 1,
            "max_completion_tokens": 1,
        },
        timeout=23,
        allow_redirects=False,
    )


def test_the_probe_does_not_inherit_the_readiness_timeout():
    """One second suits a member on its way into RUNNING, where a slow answer
    costs another pass. Here a failure retires the member, so the probe carries
    its own patience — a busy engine answering late is working, not broken."""
    manager, _ = _build_serve_manager()
    model = _group_model()
    model.env["GPUSTACK_MODEL_INFERENCE_HEALTH_CHECK_TIMEOUT"] = "20"

    prefill = _member(1, "prefill")
    manager._model_instance_by_instance_id[prefill.id] = prefill
    manager._model_cache_by_instance[prefill.id] = model

    with patch("gpustack.worker.serve_manager.is_ready", return_value=True) as ready:
        manager.sync_model_instances_inference_health()

    assert ready.call_args.kwargs["timeout"] == 20


@pytest.mark.parametrize(
    "backend, role, pd_mode, category, configured_timeout, expected_timeout",
    [
        (BackendEnum.SGLANG, "prefill", True, CategoryEnum.LLM, None, 25),
        (BackendEnum.SGLANG, "decode", True, CategoryEnum.LLM, "12", 12),
        (BackendEnum.SGLANG, "router", True, CategoryEnum.LLM, None, 15),
        (BackendEnum.SGLANG, "prefill", False, CategoryEnum.LLM, None, 15),
        (BackendEnum.SGLANG, None, False, CategoryEnum.LLM, None, 15),
        (BackendEnum.SGLANG, None, False, CategoryEnum.TEXT_TO_SPEECH, None, 25),
        (BackendEnum.SGLANG, None, False, CategoryEnum.IMAGE, None, 25),
        (BackendEnum.SGLANG, None, False, CategoryEnum.IMAGE, "12", 12),
        (BackendEnum.VLLM, "prefill", True, CategoryEnum.LLM, None, 15),
    ],
)
def test_running_probe_timeout(
    backend, role, pd_mode, category, configured_timeout, expected_timeout
):
    from gpustack.schemas.models import DisaggregationSpec, PDModeEnum

    manager, _ = _build_serve_manager()
    model = new_model(
        1,
        "test",
        huggingface_repo_id="example/model",
        backend=backend,
        categories=[category],
    )
    if pd_mode:
        mode = (
            PDModeEnum.SGLANG_MOONCAKE
            if backend == BackendEnum.SGLANG
            else PDModeEnum.VLLM_NIXL
        )
        model.disaggregation = DisaggregationSpec(mode=mode)
    model.env = {"GPUSTACK_MODEL_INFERENCE_HEALTH_CHECK_ENABLED": "true"}
    if configured_timeout is not None:
        model.env["GPUSTACK_MODEL_INFERENCE_HEALTH_CHECK_TIMEOUT"] = configured_timeout
    mi = _member(1, role)
    manager._model_instance_by_instance_id[mi.id] = mi
    manager._model_cache_by_instance[mi.id] = model

    with patch.object(manager, "_probe_running_instance", return_value=True) as probe:
        manager.sync_model_instances_inference_health()

    assert probe.call_args.args[2] == expected_timeout


def test_running_probe_continues_after_model_is_deleted():
    manager, clientset = _build_serve_manager()
    deleted = _member(1, "prefill")
    ready = _member(2, "prefill")
    model = _group_model()
    manager._model_instance_by_instance_id[deleted.id] = deleted
    manager._model_instance_by_instance_id[ready.id] = ready
    manager._model_cache_by_instance[ready.id] = model
    clientset.models.get.side_effect = NotFoundException("Model deleted")

    with patch.object(manager, "_probe_running_instance", return_value=True) as probe:
        manager.sync_model_instances_inference_health()

    probe.assert_called_once_with(ready, model, 15, backend_family=BackendEnum.VLLM)


def test_readiness_keeps_its_own_fast_timeout():
    """The polling caller is unchanged: it is asked every pass and a slow
    answer there is free."""
    mi = new_model_instance(
        1, "plain", 1, worker_id=1, state=ModelInstanceStateEnum.STARTING
    )
    mi.worker_ip = "10.0.0.1"
    mi.port = 8000

    with patch("gpustack.worker.serve_manager.requests.get") as get:
        get.return_value = SimpleNamespace(status_code=200)
        assert is_ready(BackendEnum.VLLM, mi) is True

    assert get.call_args.kwargs["timeout"] == 1


@pytest.mark.parametrize(
    "backend, expected_path, expected_timeout",
    [
        (BackendEnum.VLLM, "/health", 1),
        (BackendEnum.SGLANG, "/health", 5),
        (BackendEnum.VOX_BOX, "/v1/models", 1),
        (BackendEnum.ASCEND_MINDIE, "/info", 1),
    ],
)
@pytest.mark.parametrize("status_code, expected_ready", [(200, True), (503, False)])
def test_built_in_readiness_paths(
    backend, expected_path, expected_timeout, status_code, expected_ready
):
    mi = new_model_instance(1, "plain", 1, worker_id=1)
    mi.worker_ip = "10.0.0.1"
    mi.port = 8000

    with patch("gpustack.worker.serve_manager.requests.get") as get:
        get.return_value = SimpleNamespace(status_code=status_code)
        assert is_ready(backend, mi) is expected_ready

    get.assert_called_once_with(
        f"http://10.0.0.1:8000{expected_path}", timeout=expected_timeout
    )


@pytest.mark.parametrize(
    "backend, image_name, backend_version",
    [
        (BackendEnum.VLLM, "vllm/custom:latest", None),
        (BackendEnum.VLLM, None, "0.11.0-custom"),
        (BackendEnum.SGLANG, "sglang/custom:latest", None),
        (BackendEnum.SGLANG, None, "0.5.4-custom"),
    ],
)
def test_custom_builtin_without_health_route_is_ready_with_warning(
    backend, image_name, backend_version, caplog
):
    model = new_model(
        1,
        "custom-image",
        huggingface_repo_id="example/model",
        backend=backend,
        image_name=image_name,
        backend_version=backend_version,
    )
    mi = new_model_instance(1, "custom-image", 1, worker_id=1)
    mi.worker_ip = "10.0.0.1"
    mi.port = 8000

    with patch("gpustack.worker.serve_manager.requests.get") as get:
        get.return_value = SimpleNamespace(status_code=404)
        assert is_ready(backend, mi, model=model) is True

    assert "does not confirm model readiness" in caplog.text
    assert "GPUSTACK_MODEL_HEALTH_CHECK_PATH" in caplog.text
    get.assert_called_once_with(
        "http://10.0.0.1:8000/health",
        timeout=5 if backend == BackendEnum.SGLANG else 1,
    )


@pytest.mark.parametrize(
    "backend, image_name, backend_version, path, status_code",
    [
        (BackendEnum.VLLM, None, "0.11.0", None, 404),
        (BackendEnum.SGLANG, None, "0.5.18", None, 404),
        (BackendEnum.VLLM, "vllm/custom:latest", None, "/ready", 404),
        (BackendEnum.SGLANG, None, "0.5.4-custom", "/ready", 404),
        (BackendEnum.VLLM, "vllm/custom:latest", None, None, 503),
        (BackendEnum.SGLANG, None, "0.5.4-custom", None, 503),
    ],
)
def test_unhealthy_builtin_is_not_ready(
    backend, image_name, backend_version, path, status_code
):
    model = new_model(
        1,
        "test",
        huggingface_repo_id="example/model",
        backend=backend,
        image_name=image_name,
        backend_version=backend_version,
    )
    mi = new_model_instance(1, "test", 1, worker_id=1)
    mi.worker_ip = "10.0.0.1"
    mi.port = 8000

    with patch("gpustack.worker.serve_manager.requests.get") as get:
        get.return_value = SimpleNamespace(status_code=status_code)
        assert is_ready(backend, mi, path, model) is False


def test_health_connection_failure_is_not_ready():
    mi = new_model_instance(1, "test", 1, worker_id=1)
    mi.worker_ip = "10.0.0.1"
    mi.port = 8000

    with patch("gpustack.worker.serve_manager.requests.get") as get:
        get.side_effect = ConnectionError("server unavailable")
        assert is_ready(BackendEnum.SGLANG, mi) is False


def test_sglang_explicit_probe_timeout_is_preserved():
    mi = new_model_instance(1, "test", 1, worker_id=1)
    mi.worker_ip = "10.0.0.1"
    mi.port = 8000

    with patch("gpustack.worker.serve_manager.requests.get") as get:
        get.return_value = SimpleNamespace(status_code=200)
        assert is_ready(BackendEnum.SGLANG, mi, timeout=12) is True

    get.assert_called_once_with("http://10.0.0.1:8000/health", timeout=12)


@pytest.mark.parametrize(
    "backend, health_check_path, first_status_code",
    [
        (BackendEnum.SGLANG, None, 503),
        (BackendEnum.SGLANG, None, 404),
        (BackendEnum.SGLANG, "/ready", 404),
        ("vendor-sglang", None, 503),
        ("vendor-sglang", "/ready", 404),
    ],
)
def test_state_sync_waits_for_sglang_health_before_running(
    backend, health_check_path, first_status_code
):
    manager, clientset = _build_serve_manager()
    model = new_model(
        1,
        "test",
        huggingface_repo_id="example/model",
        backend=backend,
        backend_version="nightly" if backend == "vendor-sglang" else "0.5.18",
    )
    mi = new_model_instance(
        1, "test", 1, worker_id=1, state=ModelInstanceStateEnum.STARTING
    )
    mi.worker_ip = "10.0.0.1"
    mi.port = 8000
    clientset.model_instances.list.return_value = SimpleNamespace(items=[mi])
    clientset.models.get.return_value = model
    manager._inference_backend_manager.get_backend_by_name.return_value = (
        InferenceBackend(
            backend_name=backend,
            backend_family=BackendEnum.SGLANG if backend == "vendor-sglang" else None,
            health_check_path=health_check_path,
        )
    )

    with (
        patch(
            "gpustack.worker.serve_manager.get_workload",
            return_value=SimpleNamespace(state=WorkloadStatusStateEnum.RUNNING),
        ),
        patch.object(manager, "_is_provisioning", return_value=False),
        patch.object(manager, "_ensure_container_log_persistence"),
        patch.object(manager, "_get_health_check_path", return_value=health_check_path),
        patch.object(manager, "_report_model_instance") as update,
        patch(
            "gpustack.worker.serve_manager.get_meta_from_running_instance",
            return_value={},
        ),
        patch("gpustack.worker.serve_manager.requests.get") as get,
    ):
        get.side_effect = [
            SimpleNamespace(status_code=first_status_code),
            SimpleNamespace(status_code=200),
        ]
        manager.sync_model_instances_state()
        update.assert_not_called()
        manager.sync_model_instances_state()

    update.assert_called_once_with(
        mi, state=ModelInstanceStateEnum.RUNNING, state_message=""
    )
    requested_path = health_check_path or "/health"
    assert [call.args[0] for call in get.call_args_list] == [
        f"http://10.0.0.1:8000{requested_path}",
        f"http://10.0.0.1:8000{requested_path}",
    ]


@pytest.mark.parametrize("cache_deleted_model", [True, False])
def test_state_sync_continues_after_model_is_deleted(cache_deleted_model):
    manager, clientset = _build_serve_manager()
    deleted_model = new_model(
        1,
        "deleted",
        huggingface_repo_id="example/deleted",
        backend=BackendEnum.SGLANG,
    )
    ready_model = new_model(
        2,
        "ready",
        huggingface_repo_id="example/ready",
        backend=BackendEnum.SGLANG,
        backend_version="0.5.18",
    )
    deleted = new_model_instance(
        1, "deleted", 1, worker_id=1, state=ModelInstanceStateEnum.STARTING
    )
    ready = new_model_instance(
        2, "ready", 2, worker_id=1, state=ModelInstanceStateEnum.STARTING
    )
    ready.worker_ip = "10.0.0.1"
    ready.port = 8000
    clientset.model_instances.list.return_value = SimpleNamespace(
        items=[deleted, ready]
    )
    clientset.models.get.side_effect = NotFoundException("Model deleted")
    if cache_deleted_model:
        manager._model_cache_by_instance[deleted.id] = deleted_model
    manager._model_cache_by_instance[ready.id] = ready_model

    with (
        patch(
            "gpustack.worker.serve_manager.get_workload",
            return_value=SimpleNamespace(state=WorkloadStatusStateEnum.RUNNING),
        ),
        patch.object(manager, "_is_provisioning", return_value=False),
        patch.object(manager, "_ensure_container_log_persistence"),
        patch.object(manager, "_get_health_check_path", return_value=None),
        patch.object(manager, "_report_model_instance") as update,
        patch(
            "gpustack.worker.serve_manager.get_meta_from_running_instance",
            return_value={},
        ),
        patch("gpustack.worker.serve_manager.requests.get") as get,
    ):
        get.return_value = SimpleNamespace(status_code=200)
        manager.sync_model_instances_state()

    update.assert_called_once_with(
        ready, state=ModelInstanceStateEnum.RUNNING, state_message=""
    )


def test_refreshed_model_keeps_role_and_router_configuration():
    from gpustack.schemas.models import RoleSpec

    manager, clientset = _build_serve_manager()
    model = new_model(
        1,
        "test",
        huggingface_repo_id="example/model",
        backend=BackendEnum.VLLM,
        roles=[
            RoleSpec(
                name="prefill",
                backend=BackendEnum.SGLANG,
                env={"GPUSTACK_MODEL_HEALTH_CHECK_PATH": "/prefill-ready"},
            )
        ],
    )
    clientset.models.get.return_value = model

    prefill = _member(1, "prefill")
    projected = manager._refresh_model(prefill)
    assert projected.backend == BackendEnum.SGLANG
    assert projected.env["GPUSTACK_MODEL_HEALTH_CHECK_PATH"] == "/prefill-ready"
    assert manager._model_cache_by_instance[prefill.id] is projected

    clientset.models.get.return_value = _group_model()
    router = _member(2, "router")
    projected_router = manager._refresh_model(router)
    assert projected_router.backend == BackendEnum.CUSTOM
    assert manager._model_cache_by_instance[router.id] is projected_router


@pytest.mark.parametrize(
    "image_name, backend_version, expected_ready, expected_path",
    [
        ("sglang/diffusion:custom", None, True, "/health"),
        (None, None, False, None),
        (None, "0.5.5.post2", True, None),
        (None, "0.5.8", True, "/health"),
    ],
)
def test_sglang_diffusion_readiness_with_unknown_or_known_version(
    image_name, backend_version, expected_ready, expected_path
):
    model = new_model(
        1,
        "diffusion",
        huggingface_repo_id="example/diffusion",
        backend=BackendEnum.SGLANG,
        categories=[CategoryEnum.IMAGE],
        image_name=image_name,
        backend_version=backend_version,
    )
    mi = new_model_instance(1, "diffusion", 1, worker_id=1)
    mi.worker_ip = "10.0.0.1"
    mi.port = 8000

    with patch("gpustack.worker.serve_manager.requests.get") as get:
        get.return_value = SimpleNamespace(status_code=200)
        assert is_ready(BackendEnum.SGLANG, mi, None, model) is expected_ready

    if expected_path:
        get.assert_called_once_with(f"http://10.0.0.1:8000{expected_path}", timeout=5)
    else:
        get.assert_not_called()


@pytest.mark.parametrize(
    "version,expected_path",
    [
        ("0.5.5.post2", None),
        ("0.5.5.post3", "/health"),
        ("0.5.8", "/health"),
    ],
)
def test_auto_role_readiness_uses_the_resolved_instance_version(version, expected_path):
    model = new_model(
        1,
        "diffusion",
        huggingface_repo_id="example/diffusion",
        backend=BackendEnum.SGLANG,
        categories=[CategoryEnum.IMAGE],
        backend_version=None,
    )
    mi = new_model_instance(1, "diffusion", 1, worker_id=1)
    mi.worker_ip, mi.port, mi.backend_version = "10.0.0.1", 8000, version
    with patch("gpustack.worker.serve_manager.requests.get") as get:
        get.return_value = SimpleNamespace(status_code=200)
        assert is_ready(BackendEnum.SGLANG, mi, None, model) is True
    if expected_path:
        get.assert_called_once_with("http://10.0.0.1:8000/health", timeout=5)
    else:
        get.assert_not_called()
    assert model.backend_version is None


@pytest.mark.parametrize("status_code, expected_ready", [(200, True), (404, False)])
def test_sglang_diffusion_custom_image_uses_explicit_health_path(
    status_code, expected_ready
):
    model = new_model(
        1,
        "diffusion",
        huggingface_repo_id="example/diffusion",
        backend=BackendEnum.SGLANG,
        categories=[CategoryEnum.IMAGE],
        image_name="sglang/diffusion:custom",
        env={"GPUSTACK_MODEL_HEALTH_CHECK_PATH": "/ready"},
    )
    mi = new_model_instance(1, "diffusion", 1, worker_id=1)
    mi.worker_ip = "10.0.0.1"
    mi.port = 8000

    with patch("gpustack.worker.serve_manager.requests.get") as get:
        get.return_value = SimpleNamespace(status_code=status_code)
        assert is_ready(BackendEnum.SGLANG, mi, "/ready", model) is expected_ready

    get.assert_called_once_with("http://10.0.0.1:8000/ready", timeout=1)


@pytest.mark.parametrize("status_code, expected_ready", [(404, True), (503, False)])
def test_sglang_diffusion_custom_image_without_health_route(
    status_code, expected_ready
):
    model = new_model(
        1,
        "diffusion",
        huggingface_repo_id="example/diffusion",
        backend=BackendEnum.SGLANG,
        categories=[CategoryEnum.IMAGE],
        image_name="sglang/diffusion:custom",
    )
    mi = new_model_instance(1, "diffusion", 1, worker_id=1)
    mi.worker_ip = "10.0.0.1"
    mi.port = 8000

    with patch("gpustack.worker.serve_manager.requests.get") as get:
        get.return_value = SimpleNamespace(status_code=status_code)
        assert is_ready(BackendEnum.SGLANG, mi, None, model) is expected_ready

    get.assert_called_once_with("http://10.0.0.1:8000/health", timeout=5)


@pytest.mark.parametrize("status_code, expected_ready", [(404, True), (503, False)])
def test_sglang_diffusion_custom_version_uses_health_path(
    status_code, expected_ready, caplog
):
    model = new_model(
        1,
        "diffusion",
        huggingface_repo_id="example/diffusion",
        backend=BackendEnum.SGLANG,
        categories=[CategoryEnum.IMAGE],
        backend_version="0.5.4-custom",
    )
    mi = new_model_instance(1, "diffusion", 1, worker_id=1)
    mi.worker_ip = "10.0.0.1"
    mi.port = 8000

    with patch("gpustack.worker.serve_manager.requests.get") as get:
        get.return_value = SimpleNamespace(status_code=status_code)
        assert is_ready(BackendEnum.SGLANG, mi, None, model) is expected_ready

    get.assert_called_once_with("http://10.0.0.1:8000/health", timeout=5)
    if status_code == 404:
        assert "does not confirm model readiness" in caplog.text


@pytest.mark.parametrize("backend_version", ["0.5.5.post2", "0.5.8", "0.5.4-custom"])
def test_sglang_diffusion_explicit_path_precedes_version_handling(backend_version):
    model = new_model(
        1,
        "diffusion",
        huggingface_repo_id="example/diffusion",
        backend=BackendEnum.SGLANG,
        categories=[CategoryEnum.IMAGE],
        backend_version=backend_version,
    )
    mi = new_model_instance(1, "diffusion", 1, worker_id=1)
    mi.worker_ip = "10.0.0.1"
    mi.port = 8000

    with patch("gpustack.worker.serve_manager.requests.get") as get:
        get.return_value = SimpleNamespace(status_code=404)
        assert is_ready(BackendEnum.SGLANG, mi, "/ready", model) is False

    get.assert_called_once_with("http://10.0.0.1:8000/ready", timeout=1)


def test_decision_models_skip_the_inference_probe():
    # A decision-only deployment answers the Jev /v1/systemone contract; the
    # inference probe imitates the OpenAI generation/embedding/rerank
    # endpoints, so probing it would mark a healthy deployment down.
    from gpustack.schemas.models import Model
    from gpustack.worker.serve_manager import _get_inference_endpoint_and_payload

    model = Model(id=1, name="laya", categories=["decision"])
    assert _get_inference_endpoint_and_payload(model) is None


@pytest.mark.parametrize(
    "categories",
    [
        ["llm", "decision"],
        ["decision", "llm"],
    ],
)
def test_llm_and_decision_models_keep_the_chat_inference_probe(categories):
    # A model carrying both llm and decision serves /v1/chat/completions
    # alongside /v1/systemone, so the inference health probe remains enabled.
    from gpustack.schemas.models import Model
    from gpustack.worker.serve_manager import _get_inference_endpoint_and_payload

    model = Model(id=1, name="qwen-dual", categories=categories)
    result = _get_inference_endpoint_and_payload(model)
    assert result is not None
    endpoint, payload = result
    assert endpoint == "/v1/chat/completions"
    assert payload["model"] == "qwen-dual"


@pytest.fixture
def rank_health(monkeypatch):
    from concurrent.futures import Future
    from gpustack.schemas.models import ModelInstanceWorkload
    from tests.utils.model import new_model_instance_workload

    manager, client = _build_serve_manager(worker_id=2)
    # Health checks exercise adoption without opening runtime log streams.
    manager._start_container_log_persistence = MagicMock()
    mi = new_model_instance(
        7, 'external', 1, worker_id=1, state=ModelInstanceStateEnum.STARTING
    )
    mi.worker_ip = '10.0.0.1'
    mi.source = SourceEnum.LOCAL_PATH
    mi.local_path = '/model'
    mi.restart_count = 3
    mi.distributed_servers = DistributedServers(
        subordinate_workers=[ModelInstanceSubordinateWorker(worker_id=2)],
        workloads=[
            ModelInstanceWorkload.model_validate(
                new_model_instance_workload(
                    worker_id=2,
                    dp_rank=rank,
                    name=f'local-{rank}',
                    state='running',
                    dp_rank_placements=[
                        dict(
                            dp_rank=rank,
                            node_rank=0,
                            gpu_indexes=[rank],
                            api_port=41000 + rank,
                            ready=False,
                        )
                    ],
                )
            )
            for rank in range(2)
        ],
    )
    model = new_model(
        1,
        'external',
        huggingface_repo_id='org/moe',
        backend=BackendEnum.VLLM,
        backend_parameters=['--data-parallel-external-lb'],
    )
    state = SimpleNamespace(
        manager=manager,
        client=client,
        mi=mi,
        model=model,
        jobs=[],
        now=1000.0,
        reports=[],
    )
    manager._hold_managed_instance(mi)
    manager._model_cache_by_instance[mi.id] = model
    client.model_instances.get.side_effect = lambda **kw: state.mi.model_copy(deep=True)
    client.workers.get.return_value = SimpleNamespace(ip='10.0.0.2')
    manager._get_health_check_path = MagicMock(return_value=None)
    manager._stop_model_instance = MagicMock()

    def report(*, id, report):
        model_update = report
        state.reports.append(model_update)
        from gpustack.routes.model_instances import _apply_workload_observations
        from gpustack.schemas.models import ModelInstanceWorkload
        from gpustack.utils.model_instance_workers import get_model_instance_workloads

        local = get_model_instance_workloads(state.mi, manager._worker_id)
        if model_update.workloads is not None:
            local = [
                ModelInstanceWorkload.model_validate(w.model_dump())
                for w in model_update.workloads
            ]
        elif model_update.observations is not None:
            local = _apply_workload_observations(local, model_update.observations)
        state.mi.distributed_servers.workloads = local
        state.mi.distributed_servers.orchestration_mode = (
            "managed"
            if state.mi.distributed_servers.workloads is not None
            else "legacy"
        )
        if model_update.state is not None:
            state.mi.state = model_update.state
        if model_update.state_message is not None:
            state.mi.state_message = model_update.state_message
        return state.mi.model_copy(deep=True)

    client.model_instances.report_workloads.side_effect = report

    def submit(fn, *args, **kwargs):
        future = Future()
        state.jobs.append((future, fn, args, kwargs))
        return future

    executor = MagicMock()
    executor.submit.side_effect = submit
    monkeypatch.setattr(
        'gpustack.worker.serve_manager.ThreadPoolExecutor',
        MagicMock(return_value=executor),
        raising=False,
    )
    monkeypatch.setattr(
        'gpustack.worker.serve_manager.time.monotonic', lambda: state.now
    )
    state.get = MagicMock(
        return_value=SimpleNamespace(status_code=200, close=lambda: None)
    )
    monkeypatch.setattr('gpustack.worker.serve_manager.requests.get', state.get)

    def finish():
        jobs, state.jobs = state.jobs, []
        for future, fn, args, kwargs in jobs:
            if not future.cancelled():
                future.set_result(fn(*args, **kwargs))

    state.finish = finish
    state.sync = lambda: manager._sync_managed_rank_health(state.mi)
    return state


def test_managed_rank_startup_targets_owner_and_every_main(rank_health):
    s = rank_health
    s.sync()
    assert len(s.jobs) == 2
    s.finish()
    s.sync()
    assert [call.args[0] for call in s.get.call_args_list] == [
        'http://10.0.0.2:41000/health',
        'http://10.0.0.2:41001/health',
    ]
    assert all(
        call.kwargs == dict(timeout=1, allow_redirects=False)
        for call in s.get.call_args_list
    )
    assert all(
        p.ready
        for w in s.mi.distributed_servers.workloads
        for p in w.dp_rank_placements
    )
    assert s.mi.state == ModelInstanceStateEnum.STARTING


def test_managed_runtime_health_requires_three_failures(rank_health):
    s = rank_health
    s.mi.state = ModelInstanceStateEnum.RUNNING
    for w in s.mi.distributed_servers.workloads:
        w.dp_rank_placements[0].ready = True
    s.get.side_effect = lambda url, **kw: SimpleNamespace(
        status_code=503 if ':41001/' in url else 200, close=lambda: None
    )
    for count in range(1, 4):
        s.sync()
        s.finish()
        s.sync()
        assert s.mi.state == (
            ModelInstanceStateEnum.ERROR
            if count == 3
            else ModelInstanceStateEnum.RUNNING
        )
        if count < 3:
            assert not s.mi.state_message
            assert all(report.state_message is None for report in s.reports)
        s.now += 10
    assert all(call.kwargs['timeout'] == 15 for call in s.get.call_args_list)
    assert s.mi.distributed_servers.workloads[1].state.value == 'running'
    assert not s.mi.distributed_servers.workloads[1].dp_rank_placements[0].ready
    assert 'dp_rank=1' in s.mi.state_message
    assert '503' in s.mi.state_message


@pytest.mark.parametrize('failure', [404, 302, 'timeout', 'connection'])
def test_managed_startup_waits_without_total_timeout(rank_health, failure, caplog):
    import requests

    s = rank_health
    caplog.set_level('DEBUG', logger='gpustack.worker.serve_manager')
    s.model.image_name = 'custom/image'
    if isinstance(failure, int):
        s.get.return_value.status_code = failure
    else:
        s.get.side_effect = (
            requests.Timeout if failure == 'timeout' else requests.ConnectionError
        )
    for _ in range(5):
        s.sync()
        s.finish()
        s.sync()
        assert s.mi.state == ModelInstanceStateEnum.STARTING
        assert not any(
            p.ready
            for w in s.mi.distributed_servers.workloads
            for p in w.dp_rank_placements
        )
        s.now += 86400
    assert not s.mi.state_message
    assert all(report.state_message is None for report in s.reports)
    assert 'waiting for readiness' in caplog.text
    if failure == 404:
        assert 'GPUSTACK_MODEL_HEALTH_CHECK_PATH' in caplog.text
    s.manager._stop_model_instance.assert_not_called()


def test_managed_startup_success_is_not_latched(rank_health):
    s = rank_health
    s.sync()
    s.finish()
    s.sync()
    assert s.mi.distributed_servers.workloads[0].dp_rank_placements[0].ready
    s.get.return_value.status_code = 503
    s.now += 3
    s.sync()
    s.finish()
    s.sync()
    assert not s.mi.distributed_servers.workloads[0].dp_rank_placements[0].ready
    assert s.mi.state == ModelInstanceStateEnum.STARTING


@pytest.mark.parametrize(
    'env_path, backend_path, expected',
    [
        ('/custom', '/backend', '/custom'),
        ('', '/backend', '/backend'),
        ('', None, '/health'),
        (None, '/backend', '/backend'),
    ],
)
def test_managed_rank_path_resolves_tenant_backend(
    rank_health, env_path, backend_path, expected
):
    s = rank_health
    s.model.env = (
        {'GPUSTACK_MODEL_HEALTH_CHECK_PATH': env_path} if env_path is not None else {}
    )
    s.manager._get_health_check_path.return_value = backend_path
    s.sync()
    s.finish()
    s.sync()
    assert all(call.args[0].endswith(expected) for call in s.get.call_args_list)
    if not env_path:
        s.manager._get_health_check_path.assert_called_with(
            BackendEnum.VLLM, s.model.owner_principal_id
        )


def test_managed_optional_inference_does_not_mask_get_failures(
    rank_health, monkeypatch
):
    s = rank_health
    s.mi.state = ModelInstanceStateEnum.RUNNING
    s.model.env = {'GPUSTACK_MODEL_INFERENCE_HEALTH_CHECK_ENABLED': 'true'}
    s.manager._last_successful_inference[s.mi.id] = s.now
    post = MagicMock(return_value=SimpleNamespace(status_code=200))
    monkeypatch.setattr('gpustack.worker.serve_manager.requests.post', post)
    s.get.return_value.status_code = 503
    for _ in range(3):
        s.sync()
        s.finish()
        s.sync()
        s.now += 10
    assert post.call_count == 2
    assert [call.args[0] for call in post.call_args_list] == [
        'http://10.0.0.2:41000/v1/chat/completions',
        'http://10.0.0.2:41001/v1/chat/completions',
    ]
    assert all(
        call.kwargs['timeout'] == 15 and call.kwargs['allow_redirects'] is False
        for call in post.call_args_list
    )
    assert s.mi.state == ModelInstanceStateEnum.ERROR


def test_managed_get_200_cannot_detect_stalled_inference(rank_health, monkeypatch):
    """A responding health route is the accepted blind spot when POST is off."""
    s = rank_health
    s.mi.state = ModelInstanceStateEnum.RUNNING
    post = MagicMock(return_value=SimpleNamespace(status_code=503))
    monkeypatch.setattr('gpustack.worker.serve_manager.requests.post', post)
    for _ in range(4):
        s.sync()
        s.finish()
        s.sync()
        s.now += 10
    assert s.mi.state == ModelInstanceStateEnum.RUNNING
    post.assert_not_called()
    s.model.env = {
        'GPUSTACK_MODEL_INFERENCE_HEALTH_CHECK_ENABLED': 'true',
        'GPUSTACK_MODEL_INFERENCE_HEALTH_CHECK_INTERVAL': '10',
    }
    for _ in range(3):
        s.sync()
        s.finish()
        s.sync()
        s.now += 10
    assert s.mi.state == ModelInstanceStateEnum.ERROR
    assert 'inference' in s.mi.state_message


def test_managed_failures_reset_per_rank_and_probe_kind(rank_health, monkeypatch):
    s = rank_health
    s.mi.state = ModelInstanceStateEnum.RUNNING
    s.model.env = {
        'GPUSTACK_MODEL_INFERENCE_HEALTH_CHECK_ENABLED': 'true',
        'GPUSTACK_MODEL_INFERENCE_HEALTH_CHECK_INTERVAL': '10',
    }
    post = MagicMock(return_value=SimpleNamespace(status_code=503))
    monkeypatch.setattr('gpustack.worker.serve_manager.requests.post', post)
    for round_number in range(3):
        s.get.side_effect = (
            lambda url, round_number=round_number, **kw: SimpleNamespace(
                status_code=503 if ':41001/' in url and round_number != 1 else 200,
                close=lambda: None,
            )
        )
        s.sync()
        s.finish()
        s.sync()
        s.now += 10
    assert s.mi.state == ModelInstanceStateEnum.ERROR
    assert 'inference' in s.mi.state_message
    assert '3/3' in s.mi.state_message


@pytest.mark.parametrize('change', ['error', 'epoch', 'draining', 'removed'])
def test_managed_late_200_is_discarded(rank_health, change):
    s = rank_health
    s.sync()
    s.finish()
    if change == 'error':
        s.mi.state = ModelInstanceStateEnum.ERROR
    elif change == 'epoch':
        s.mi.restart_count += 1
    elif change == 'draining':
        s.mi.draining_since = datetime.now(timezone.utc)
    else:
        s.mi.distributed_servers.workloads = []
        s.mi.distributed_servers.orchestration_mode = "managed"
    s.sync()
    assert not s.reports
    assert not any(
        p.ready
        for w in s.mi.distributed_servers.workloads
        for p in w.dp_rank_placements
    )


def test_managed_headless_worker_never_probes_remote_main(rank_health):
    s = rank_health
    for item in s.mi.distributed_servers.workloads:
        placement = item.dp_rank_placements[0]
        placement.node_rank, placement.api_port, placement.ready = 1, None, None
    s.sync()
    assert not s.jobs
    s.get.assert_not_called()


def test_managed_probes_are_bounded_and_do_not_wait_for_slow_rank(rank_health):
    s = rank_health
    for rank in range(2, 6):
        item = s.mi.distributed_servers.workloads[0].model_copy(deep=True)
        item.name = f'local-{rank}'
        p = item.dp_rank_placements[0]
        p.dp_rank, p.gpu_indexes, p.api_port = rank, [rank], 41000 + rank
        s.mi.distributed_servers.workloads.append(item)
    s.sync()
    s.sync()
    assert len(s.jobs) == 4
    slow, *others = s.jobs
    slow[0].set_running_or_notify_cancel()
    s.jobs = others
    s.finish()
    s.sync()
    assert len(s.jobs) == 2
    assert s.mi.distributed_servers.workloads[1].dp_rank_placements[0].ready
    # Runtime cleanup discards results and does not join the slow HTTP task.
    s.manager._managed_runtime_workloads = MagicMock(return_value={})
    assert s.manager._delete_managed_workloads(s.mi)
    assert not s.manager._rank_health_checks
    assert not slow[0].done()
    slow[0].set_result((True, ''))
    s.manager._managed_stopping[(s.mi.id, s.mi.restart_count)] = False
    before = len(s.reports)
    s.sync()
    assert len(s.reports) == before


def test_managed_report_retry_does_not_double_count(rank_health):
    s = rank_health
    s.mi.state = ModelInstanceStateEnum.RUNNING
    s.get.return_value.status_code = 503
    for _ in range(2):
        s.sync()
        s.finish()
        s.sync()
        s.now += 10
    s.sync()
    s.finish()
    report = s.client.model_instances.report_workloads.side_effect
    s.client.model_instances.report_workloads.side_effect = RuntimeError(
        'temporarily unavailable'
    )
    s.sync()
    s.sync()
    s.client.model_instances.report_workloads.side_effect = report
    s.sync()
    assert s.mi.state == ModelInstanceStateEnum.ERROR
    assert all(check.failures == 3 for check in s.manager._rank_health_checks.values())


@pytest.mark.parametrize('running', [False, True])
def test_managed_rank_health_uses_existing_periodic_entrypoints(rank_health, running):
    s = rank_health
    if running:
        s.mi.state = ModelInstanceStateEnum.RUNNING
        s.manager._hold_managed_instance(s.mi)
        s.manager.sync_model_instances_inference_health()
    else:
        s.client.model_instances.list.return_value = SimpleNamespace(items=[s.mi])
        s.manager._observe_managed_workloads = MagicMock(
            side_effect=lambda mi: mi.distributed_servers.workloads
        )
        with patch.object(s.manager, '_is_provisioning', return_value=True):
            s.manager.sync_model_instances_state()
    assert len(s.jobs) == 2
    s.finish()
    assert all(
        call.kwargs['timeout'] == (15 if running else 1)
        for call in s.get.call_args_list
    )


@pytest.mark.parametrize('role', [None, 'prefill', 'decode'])
@pytest.mark.parametrize('mode', ['external', 'internal', 'hybrid'])
@pytest.mark.parametrize('backend', [BackendEnum.VLLM, 'Modular MAX'])
def test_managed_worker_adoption_immediately_rechecks_without_restart(
    rank_health, role, mode, backend
):
    s = rank_health
    s.mi.state = ModelInstanceStateEnum.RUNNING
    s.mi.backend = BackendEnum.VLLM
    s.mi.role = role
    for workload in s.mi.distributed_servers.workloads:
        workload.dp_rank_placements[0].ready = True
    s.model.backend_parameters = (
        [] if mode == 'internal' else [f'--data-parallel-{mode}-lb']
    )
    s.model.backend = backend
    s.manager._get_health_check_path.side_effect = lambda backend, owner: (
        '/health' if backend == BackendEnum.VLLM else '/v1/health'
    )
    s.get.side_effect = lambda url, **kw: SimpleNamespace(
        status_code=200 if url.endswith('/health') and '/v1/' not in url else 404,
        close=lambda: None,
    )
    s.client.models.get.return_value = s.model
    s.manager._model_cache_by_instance.clear()
    s.manager._model_instance_by_instance_id.clear()
    s.manager._observe_managed_workloads = MagicMock(
        side_effect=lambda mi: mi.distributed_servers.workloads
    )
    s.manager._sync_managed_model_instance(s.mi)
    assert len(s.jobs) == 2
    assert s.mi.restart_count == 3
    s.manager._stop_model_instance.assert_not_called()

    for _ in range(3):
        s.finish()
        s.sync()
        s.now += 10
        s.sync()
    assert s.mi.state == ModelInstanceStateEnum.RUNNING
    s.manager._get_health_check_path.assert_called_with(
        BackendEnum.VLLM, s.model.owner_principal_id
    )
    assert all(call.args[0].endswith('/health') for call in s.get.call_args_list)
    s.manager._stop_model_instance.assert_not_called()

    s.get.side_effect = None
    s.get.return_value.status_code = 503
    for _ in range(3):
        s.finish()
        s.sync()
        s.now += 10
        s.sync()
    assert s.mi.state == ModelInstanceStateEnum.ERROR
    assert not any(
        p.ready
        for w in s.mi.distributed_servers.workloads
        for p in w.dp_rank_placements
    )


def test_managed_runtime_success_resets_only_its_rank(rank_health):
    s = rank_health
    s.mi.state = ModelInstanceStateEnum.RUNNING
    for w in s.mi.distributed_servers.workloads:
        w.dp_rank_placements[0].ready = True
    for index in range(3):
        s.get.side_effect = lambda url, index=index, **kw: SimpleNamespace(
            status_code=200 if ':41001/' in url and index == 1 else 503,
            close=lambda: None,
        )
        s.sync()
        s.finish()
        s.sync()
        s.now += 10
    assert s.mi.state == ModelInstanceStateEnum.ERROR
    assert 'dp_rank=0' in s.mi.state_message
    assert '3/3' in s.mi.state_message
    assert s.mi.distributed_servers.workloads[1].dp_rank_placements[0].ready


def test_managed_phase_change_does_not_overlap_same_rank_get(rank_health):
    s = rank_health
    s.sync()
    for future, *_ in s.jobs:
        future.set_running_or_notify_cancel()
    s.mi.state = ModelInstanceStateEnum.RUNNING
    s.sync()
    assert len(s.jobs) == 2
    s.finish()
    s.sync()
    assert not s.reports
    assert len(s.jobs) == 2
    s.finish()
    assert [call.kwargs['timeout'] for call in s.get.call_args_list] == [1, 1, 15, 15]


def test_managed_runtime_dispatch_rotates_between_instances(rank_health):
    s = rank_health
    s.mi.state = ModelInstanceStateEnum.RUNNING
    first = s.mi.model_copy(deep=True)
    for rank in (2, 3):
        w = first.distributed_servers.workloads[0].model_copy(deep=True)
        w.name = f'extra-{rank}'
        p = w.dp_rank_placements[0]
        p.dp_rank, p.gpu_indexes, p.api_port = rank, [rank], 41000 + rank
        first.distributed_servers.workloads.append(w)
    second = first.model_copy(deep=True)
    second.id = 8
    current = {first.id: first, second.id: second}
    s.client.model_instances.get.side_effect = lambda **kw: current[
        kw['id']
    ].model_copy(deep=True)
    s.manager._hold_managed_instance(first)
    s.manager._hold_managed_instance(second)
    s.manager._model_cache_by_instance[second.id] = s.model
    s.manager.sync_model_instances_inference_health()
    assert len(s.jobs) == 4
    assert {args[0].id for _, _, args, _ in s.jobs} == {first.id}
    s.finish()
    s.now += 10
    s.manager.sync_model_instances_inference_health()
    assert len(s.jobs) == 4
    assert {args[0].id for _, _, args, _ in s.jobs} == {second.id}


def test_managed_runtime_uncertainty_does_not_erase_failures(rank_health):
    from gpustack.schemas.models import ModelInstanceWorkloadStateEnum

    s = rank_health
    s.mi.state = ModelInstanceStateEnum.RUNNING
    s.get.side_effect = lambda url, **kw: SimpleNamespace(
        status_code=503 if ':41000/' in url else 200, close=lambda: None
    )
    for _ in range(2):
        s.sync()
        s.finish()
        s.sync()
        s.now += 10
    workload = s.mi.distributed_servers.workloads[0]
    workload.state = ModelInstanceWorkloadStateEnum.UNKNOWN
    workload.dp_rank_placements[0].ready = False
    s.sync()
    assert (
        next(
            check for key, check in s.manager._rank_health_checks.items() if key[3] == 0
        ).failures
        == 2
    )
    workload.state = ModelInstanceWorkloadStateEnum.RUNNING
    s.sync()
    s.finish()
    s.sync()
    assert s.mi.state == ModelInstanceStateEnum.ERROR
    assert '3/3' in s.mi.state_message


@pytest.mark.parametrize('threshold', ['0', '-1'])
def test_managed_successful_optional_probe_never_reports_failure(
    rank_health, monkeypatch, threshold
):
    s = rank_health
    s.mi.state = ModelInstanceStateEnum.RUNNING
    s.model.env = {
        'GPUSTACK_MODEL_INFERENCE_HEALTH_CHECK_ENABLED': 'true',
        'GPUSTACK_MODEL_INFERENCE_HEALTH_CHECK_FAILURE_THRESHOLD': threshold,
    }
    monkeypatch.setattr(
        'gpustack.worker.serve_manager.requests.post',
        MagicMock(return_value=SimpleNamespace(status_code=200)),
    )
    s.sync()
    s.finish()
    s.sync()
    assert s.mi.state == ModelInstanceStateEnum.RUNNING


def test_multi_port_external_health_checks_each_child_and_excludes_supervisor(
    rank_health,
):
    from gpustack.schemas.models import PortBand

    s = rank_health
    s.model.backend_parameters = ['-dpm', '--dp=2']
    s.mi.named_ports = {'_vllm_multi_port_external_supervisor': PortBand(base=41999)}
    s.sync()
    assert len(s.jobs) == 2
    s.finish()
    s.sync()
    assert {call.args[0] for call in s.get.call_args_list} == {
        'http://10.0.0.2:41000/health',
        'http://10.0.0.2:41001/health',
    }
    assert all(
        p.ready
        for w in s.mi.distributed_servers.workloads
        for p in w.dp_rank_placements
    )


@pytest.mark.parametrize('role', ['prefill', 'decode'])
def test_managed_pd_rank_health_keeps_engine_probes_get_only(rank_health, role):
    s = rank_health
    s.mi.role, s.mi.group_id = role, 'g1'
    s.mi.state = ModelInstanceStateEnum.RUNNING
    s.model.env = {'GPUSTACK_MODEL_INFERENCE_HEALTH_CHECK_ENABLED': 'true'}
    s.sync()
    assert len(s.jobs) == 2
    assert all(args[3] == 'get' for _, _, args, _ in s.jobs)


@pytest.fixture
def component_health(rank_health):
    from gpustack.schemas.models import ModelInstanceWorkload

    s = rank_health
    s.mi.worker_id = 2
    s.mi.worker_ip = '10.0.0.2'
    s.mi.port = 41000
    s.mi.distributed_servers.subordinate_workers = []
    s.mi.distributed_servers.workloads = [
        ModelInstanceWorkload(
            name='engine',
            worker_id=2,
            state='running',
            component=dict(kind='sglang_engine', api_port=41000, dp_size=2),
        ),
        ModelInstanceWorkload(
            name='smg-a0',
            worker_id=2,
            state='running',
            component=dict(kind='sglang_smg', api_port=41002, metrics_port=41003),
        ),
    ]
    s.mi.distributed_servers.orchestration_mode = "managed"
    s.model.backend = BackendEnum.SGLANG
    s.model.backend_parameters = ['--dp=2']
    s.json = {
        '/server_info': {'dp_size': 2},
        '/readiness': {'status': 'ready', 'healthy_workers': 2, 'total_workers': 2},
        '/workers': {
            'workers': [
                dict(
                    url=f'http://10.0.0.2:41000@{r}',
                    worker_type='regular',
                    connection_mode='HTTP',
                    is_healthy=True,
                )
                for r in (0, 1)
            ],
            'total': 2,
        },
    }

    def get(url, **kwargs):
        from urllib.parse import urlsplit

        path = urlsplit(url).path
        return SimpleNamespace(
            status_code=200, json=lambda: s.json.get(path, {}), close=lambda: None
        )

    s.get.side_effect = get
    return s


def test_component_health_checks_engine_actual_dp_and_full_smg_discovery(
    component_health,
):
    s = component_health
    s.sync()
    assert len(s.jobs) == 2
    s.finish()
    s.sync()
    assert all(w.component.ready for w in s.mi.distributed_servers.workloads)
    assert {call.args[0] for call in s.get.call_args_list} == {
        'http://10.0.0.2:41000/health',
        'http://10.0.0.2:41000/server_info',
        'http://10.0.0.2:41002/readiness',
        'http://10.0.0.2:41002/workers',
    }


@pytest.mark.parametrize('status', [200, 503, 302])
@pytest.mark.parametrize('dp_size', [2, 1])
def test_native_smg_uses_status_only_readyz_and_checks_engine_ranks(
    component_health, status, dp_size
):
    s = component_health
    engine, smg = s.mi.distributed_servers.workloads
    engine.component.image = 'sglang:1.0.0'
    engine.component.router_version = '0.1.0'
    smg.component.metrics_port = None
    s.json['/server_info'] = {'dp_size': 1, 'attn_dp_size': dp_size}
    original = s.get.side_effect
    ready = MagicMock(status_code=status)

    def get(url, **kwargs):
        if url.endswith('/readyz'):
            return ready
        return original(url, **kwargs)

    s.get.side_effect = get
    s.sync()
    s.finish()
    s.sync()
    engine, smg = s.mi.distributed_servers.workloads
    assert engine.component.ready is (dp_size == 2)
    assert smg.component.ready is (status == 200)
    assert {call.args[0] for call in s.get.call_args_list} == {
        'http://10.0.0.2:41000/health',
        'http://10.0.0.2:41000/server_info',
        'http://10.0.0.2:41002/readyz',
    }
    ready.json.assert_not_called()
    ready.close.assert_called_once()


@pytest.mark.parametrize(
    'field,value',
    [
        ('publisher', 'null'),
        ('endpoint_host', '0.0.0.0'),
        ('endpoint_port_base', 42001),
        ('dp_size', 1),
        ('topic', 'other'),
        ('block_size', True),
        ('block_size', 0),
        ('load_endpoint_port_base', 42004),
        ('load_topic', None),
    ],
)
def test_native_smg_publisher_readiness_reports_and_clears_mismatch(
    component_health, field, value
):
    from gpustack.schemas.models import ModelInstanceWorkloadStateEnum, PortBand

    s = component_health
    engine, smg = s.mi.distributed_servers.workloads
    engine.component.image = 'gpustack/runner:cuda13.0-sglang1.0.0'
    engine.component.router_version = '0.1.0'
    smg.component.metrics_port = None
    smg.state = ModelInstanceWorkloadStateEnum.PENDING
    s.mi.named_ports = {'_sglang_kv_events': PortBand(base=42000, count=2)}
    events = dict(
        publisher='zmq',
        endpoint_host='127.0.0.1',
        endpoint_port_base=42000,
        topic='',
        dp_size=2,
        block_size=32,
    )
    if field.startswith('load_'):
        s.mi.named_ports['_sglang_load'] = PortBand(base=42002, count=2)
        events.update(load_endpoint_port_base=42002, load_topic='load')
    s.json['/server_info'] = dict(
        dp_size=1, attn_dp_size=2, kv_events={**events, field: value}
    )
    s.sync()
    s.finish()
    s.sync()
    assert not s.mi.distributed_servers.workloads[0].component.ready
    assert f'kv_events.{field}' in s.mi.state_message
    assert s.mi.state == ModelInstanceStateEnum.STARTING
    s.now += 100
    s.sync()
    s.finish()
    s.sync()
    assert len(s.reports) == 1
    s.json['/server_info']['kv_events'] = events
    s.now += 100
    s.sync()
    s.finish()
    s.sync()
    assert s.mi.distributed_servers.workloads[0].component.ready
    assert not s.mi.state_message


def test_legacy_smg_does_not_probe_unused_auto_publisher_band(component_health):
    from gpustack.schemas.models import PortBand

    s = component_health
    s.mi.named_ports = {'_sglang_kv_events': PortBand(base=42000, count=2)}
    s.sync()
    s.finish()
    s.sync()
    assert all(w.component.ready for w in s.mi.distributed_servers.workloads)


@pytest.mark.parametrize(
    'fault',
    [
        'missing_rank',
        'duplicate',
        'wrong_base',
        'unhealthy',
        'wrong_mode',
        'partial',
        'bool_size',
    ],
)
def test_component_discovery_is_strict_and_startup_waits(component_health, fault):
    s = component_health
    workers = s.json['/workers']['workers']
    if fault == 'missing_rank':
        workers.pop()
    elif fault == 'duplicate':
        workers[1]['url'] = workers[0]['url']
    elif fault == 'wrong_base':
        workers[1]['url'] = 'http://other:41000@1'
    elif fault == 'unhealthy':
        workers[1]['is_healthy'] = False
    elif fault == 'wrong_mode':
        workers[1]['connection_mode'] = 'http'
    elif fault == 'partial':
        s.json['/readiness']['healthy_workers'] = 1
    else:
        s.json['/readiness']['total_workers'] = True
    s.sync()
    s.finish()
    s.sync()
    assert s.mi.distributed_servers.workloads[0].component.ready
    assert not s.mi.distributed_servers.workloads[1].component.ready
    assert s.mi.distributed_servers.workloads[1].state.value == 'running'
    s.manager._stop_model_instance.assert_not_called()


def test_component_smg_running_failure_never_sets_instance_error(component_health):
    s = component_health
    s.mi.state = ModelInstanceStateEnum.RUNNING
    for w in s.mi.distributed_servers.workloads:
        w.component.ready = True
    s.json['/workers']['workers'][1]['is_healthy'] = False
    for _ in range(3):
        s.sync()
        s.finish()
        s.sync()
        s.now += 11
    smg = s.mi.distributed_servers.workloads[1]
    assert smg.state.value == 'failed'
    assert not smg.component.ready
    assert s.mi.state != ModelInstanceStateEnum.ERROR
    assert s.mi.distributed_servers.workloads[0].state.value == 'running'
    s.manager._stop_model_instance.assert_not_called()


@pytest.mark.parametrize('actual', [True, 0, '2', 3, None])
def test_component_engine_actual_dp_rejects_invalid_values(component_health, actual):
    s = component_health
    s.json['/server_info']['dp_size'] = actual
    s.sync()
    s.finish()
    s.sync()
    assert not s.mi.distributed_servers.workloads[0].component.ready
    assert s.mi.distributed_servers.workloads[0].state.value == 'running'


@pytest.mark.parametrize(
    'replica_dp, attention_dp, ready',
    [
        (1, 2, True),
        (2, 1, True),
        (2, 2, False),
        (1, 1, False),
        (1, True, False),
        (1, '2', False),
        (1, None, False),
        (1, 0, False),
        (1, -2, False),
    ],
)
def test_component_engine_checks_all_attention_dp_routing_targets(
    component_health, replica_dp, attention_dp, ready
):
    s = component_health
    s.json['/server_info'] = {
        'dp_size': replica_dp,
        'attn_dp_size': attention_dp,
    }
    s.sync()
    s.finish()
    s.sync()
    assert s.mi.distributed_servers.workloads[0].component.ready is ready
    assert s.mi.distributed_servers.workloads[0].state.value == 'running'


def test_component_engine_keeps_running_health_threshold_during_cpu_recovery(
    component_health,
):
    s = component_health
    s.mi.distributed_servers.workloads[0].component.ready = True
    s.json['/server_info']['dp_size'] = 3
    for count in range(1, 4):
        s.sync()
        s.finish()
        s.sync()
        engine = s.mi.distributed_servers.workloads[0]
        assert (engine.state.value == 'failed') == (count == 3)
        s.now += 11
    assert s.mi.state == ModelInstanceStateEnum.STARTING
    assert s.mi.distributed_servers.workloads[1].state.value == 'running'


def test_component_old_attempt_http_success_is_discarded(component_health):
    s = component_health
    s.sync()
    s.finish()
    smg = s.mi.distributed_servers.workloads[1]
    smg.name = 'smg-a1'
    smg.component.attempt = 1
    s.sync()
    assert not smg.component.ready
    assert not s.mi.distributed_servers.workloads[1].component.ready
    assert s.mi.distributed_servers.workloads[0].component.ready
    assert len(s.manager._rank_health_futures) <= 4


def test_component_startup_accepts_engine_health_above_one_second(component_health):
    s = component_health
    get = s.get.side_effect

    def delayed_health(url, **kwargs):
        response = get(url, **kwargs)
        if url.endswith('/health'):
            s.now += 1.1
        return response

    s.get.side_effect = delayed_health
    s.sync()
    s.finish()
    s.sync()
    assert all(w.component.ready for w in s.mi.distributed_servers.workloads)


def test_component_multiget_uses_one_absolute_timeout_budget(component_health):
    s = component_health
    get = s.get.side_effect

    def delayed(url, **kwargs):
        response = get(url, **kwargs)
        s.now += 3
        return response

    s.get.side_effect = delayed
    s.sync()
    s.finish()
    s.sync()
    assert not any(w.component.ready for w in s.mi.distributed_servers.workloads)
    assert all(call.kwargs['timeout'] <= 5 for call in s.get.call_args_list)
    assert (
        s.get.call_args_list[1].kwargs['timeout']
        < s.get.call_args_list[0].kwargs['timeout']
    )


@pytest.mark.parametrize(
    'status, native, fallback',
    [(404, False, True), (503, False, False), (404, True, False)],
)
def test_component_engine_server_info_fallback_only_on_legacy_404(
    component_health, status, native, fallback
):
    s = component_health
    if native:
        engine, smg = s.mi.distributed_servers.workloads
        engine.component.image = 'sglang:1.0.0'
        engine.component.router_version = '0.1.0'
        smg.component.metrics_port = None
    get = s.get.side_effect

    def response(url, **kwargs):
        if url.endswith('/server_info'):
            return SimpleNamespace(status_code=status, close=lambda: None)
        if url.endswith('/get_server_info'):
            return SimpleNamespace(
                status_code=200, json=lambda: {'dp_size': 2}, close=lambda: None
            )
        return get(url, **kwargs)

    s.get.side_effect = response
    s.sync()
    s.finish()
    s.sync()
    assert s.mi.distributed_servers.workloads[0].component.ready is fallback
    assert (
        any(call.args[0].endswith('/get_server_info') for call in s.get.call_args_list)
        is fallback
    )


def test_component_log_cursor_is_bound_to_runtime_lineage(tmp_path):
    from gpustack.worker.container_logs import _LogCursor

    path = str(tmp_path / 'component.sglang_smg.log')
    old = _LogCursor(path, 'model-r3-smg-a0')
    old.note(100)
    old.store()
    resumed = _LogCursor(path, 'model-r3-smg-a0')
    resumed.load()
    assert (resumed.epoch, resumed.count) == (100, 1)
    replacement = _LogCursor(path, 'model-r3-smg-a1')
    replacement.load()
    assert replacement.epoch is None
    assert replacement.changed_lineage


@pytest.mark.parametrize('payload', ['null', '[]', '"broken"', '42'])
def test_component_log_cursor_discards_non_mapping_records(tmp_path, payload):
    from gpustack.worker.container_logs import _LogCursor

    cursor = _LogCursor(str(tmp_path / 'component.log'), 'current-lineage')
    cursor.path.write_text(payload)
    cursor.load()
    assert cursor.changed_lineage
    assert cursor.epoch is None
    assert cursor.count == 0


def test_smg_source_metadata_is_fixed_size_across_component_attempts(tmp_path):
    from tests.utils.model import new_model_instance
    from gpustack.worker.log_sources import (
        write_log_sources,
        restart_log_dir,
        list_log_sources,
    )
    from gpustack.schemas.models import DistributedServers, ModelInstanceWorkload
    import json

    mi = new_model_instance(42, 'model', model_id=1, worker_id=7)
    mi.restart_count = 3
    for attempt in (0, 1, 99, 1):
        mi.distributed_servers = DistributedServers(
            workloads=[
                ModelInstanceWorkload(
                    name=f'model-r3-smg-a{attempt}',
                    worker_id=7,
                    state='running',
                    component=dict(
                        kind='sglang_smg',
                        api_port=8000,
                        metrics_port=9000,
                        attempt=attempt,
                    ),
                )
            ]
        )
        write_log_sources(tmp_path, mi, 7)
    directory = restart_log_dir(tmp_path, 'model', 42, 3)
    (directory / 'component.sglang_smg.log').write_text('smg\n')
    metadata = json.loads((directory / 'sources.json').read_text())
    assert len(metadata['streams']) == 2
    assert [
        s['active_attempt'] for s in metadata['streams'] if s['key'] == 'sglang_smg'
    ] == [99]
    sources = list_log_sources(tmp_path, 42, 7, 3)
    component = next(
        s.descriptor for s in sources if s.descriptor.component_kind == 'sglang_smg'
    )
    assert component.workload_name is None
    assert component.active_attempt == 99
    assert 'all attempts' in component.label


def test_smg_log_switch_waits_for_old_writer_without_stopping_engine(
    tmp_path, monkeypatch
):
    from gpustack.worker.serve_manager import _LogPersistence
    from gpustack.schemas.models import DistributedServers, ModelInstanceWorkload
    from tests.utils.model import new_model_instance
    import threading

    manager, _ = _build_serve_manager(worker_id=7)
    manager._serve_log_dir = str(tmp_path)
    mi = new_model_instance(42, 'model', model_id=1, worker_id=7)
    mi.restart_count = 3
    main = MagicMock()
    main.is_alive.return_value = True
    persistence = _LogPersistence(threading.Event(), main, 3)
    manager._log_persistence[42] = persistence
    created = []

    class Writer:
        def __init__(self, **kwargs):
            self.live = False
            self.kwargs = kwargs
            created.append(self)

        def start(self):
            self.live = True

        def is_alive(self):
            return self.live

        def join(self, timeout):
            pass

    monkeypatch.setattr('gpustack.worker.serve_manager.threading.Thread', Writer)

    def task(attempt):
        mi.distributed_servers = DistributedServers(
            workloads=[
                ModelInstanceWorkload(
                    name=f'model-r3-smg-a{attempt}',
                    worker_id=7,
                    state='running',
                    component=dict(
                        kind='sglang_smg',
                        api_port=8000,
                        metrics_port=9000,
                        attempt=attempt,
                    ),
                )
            ]
        )

    task(0)
    manager._sync_component_log_persistence(mi, persistence)
    assert len(created) == 1
    task(1)
    manager._sync_component_log_persistence(mi, persistence)
    assert len(created) == 1
    assert persistence.component_writer[2].is_set()
    assert not persistence.stop_event.is_set()
    created[0].live = False
    manager._sync_component_log_persistence(mi, persistence)
    assert len(created) == 2
    assert len(persistence._aux_threads) == 1
    assert created[0].kwargs['args'][1] == created[1].kwargs['args'][1]
    assert created[1].kwargs['kwargs']['lineage'] == 'model-r3-smg-a1'
    task(0)
    manager._sync_component_log_persistence(mi, persistence)
    assert len(created) == 2
    assert not persistence.component_writer[2].is_set()
    main.join.assert_not_called()


def test_smg_lineage_switch_appends_a_boundary_and_replays_new_runtime_from_start(
    tmp_path,
):
    import json

    manager, _ = _build_serve_manager()
    path = str(tmp_path / 'component.sglang_smg.log')
    first = 'model-r3-smg-a0'
    second = 'model-r3-smg-a1'
    streams = [
        (first, _stamped((10, 'old\n')), None, _STREAM_EPOCH + 10),
        (second, _stamped((-10, 'new\n')), None, _STREAM_EPOCH - 10),
        (
            second,
            _stamped((-10, 'new\n'), (-9, 'tail\n')),
            _STREAM_EPOCH - 10,
            _STREAM_EPOCH - 9,
        ),
    ]
    for lineage, chunks, since, epoch in streams:
        stopped = threading.Event()

        def stream(chunks=chunks, stopped=stopped):
            yield from chunks
            stopped.set()

        with patch(
            'gpustack.worker.container_logs._read_runtime_logs', return_value=stream()
        ) as logs:
            manager._persist_container_logs(
                lineage, path, stopped, resume=True, lineage=lineage
            )
        logs.assert_called_once_with(
            name=lineage, token=None, tail=-1, timestamps=True, since=since, follow=True
        )
        cursor = json.loads(Path(path + '.cursor').read_text())
        assert cursor == dict(lineage=lineage, epoch=epoch, count=1)
    data = Path(path).read_text()
    assert data.startswith('old\n')
    assert data.endswith('new\ntail\n')
    assert data.count('[GPUStack log source]') == 1
    assert json.loads(Path(path + '.cursor').read_text())['lineage'] == second
    assert not list(tmp_path.glob('*a0*')) and not list(tmp_path.glob('*a1*'))


@pytest.mark.parametrize('multi_port_external', [True, False, None])
def test_log_launcher_comes_from_registered_generation_not_desired_model(
    tmp_path, multi_port_external
):
    from gpustack.schemas.models import (
        DistributedServers,
        ModelInstanceWorkload,
        PortBand,
    )
    from gpustack.worker.log_sources import list_log_sources
    from tests.utils.model import new_model_instance

    manager, _ = _build_serve_manager(worker_id=7)
    manager._serve_log_dir = str(tmp_path)
    manager._get_model = MagicMock(
        return_value=SimpleNamespace(
            backend_parameters=[
                (
                    '--data-parallel-external-lb'
                    if multi_port_external
                    else '--data-parallel-multi-port-external-lb'
                )
            ]
        )
    )
    mi = new_model_instance(42, 'model', model_id=1, worker_id=7)
    mi.restart_count = 3
    mi.distributed_servers = DistributedServers(
        workloads=[
            ModelInstanceWorkload(
                name='model',
                worker_id=7,
                state='running',
                dp_rank_placements=[
                    dict(dp_rank=0, node_rank=0, api_port=8000, gpu_indexes=[0])
                ],
            )
        ]
    )
    if multi_port_external is True:
        mi.named_ports = {'_vllm_multi_port_external_supervisor': PortBand(base=8100)}
    elif multi_port_external is False:
        mi.named_ports = {
            name: PortBand(base=8100 + i)
            for i, name in enumerate(
                ('_vllm_external_api', '_vllm_external_rpc', '_vllm_mp_connecting')
            )
        }
    manager._record_log_sources(mi)
    sources = list_log_sources(tmp_path, 42, 7, 3)
    ranks = [s for s in sources if s.descriptor.kind == 'rank']
    if multi_port_external is None:
        assert ranks == []
    else:
        assert ranks[0].descriptor.attribution == (
            'multi_port_external_api_rank' if multi_port_external else 'supervisor_rank'
        )
        mi.named_ports = {}
        manager._record_log_sources(mi)
        retained = [
            s
            for s in list_log_sources(tmp_path, 42, 7, 3)
            if s.descriptor.kind == 'rank'
        ]
        assert retained[0].descriptor.id == ranks[0].descriptor.id
    manager._get_model.assert_not_called()


def test_stopped_component_writer_cannot_append_a_new_lineage_boundary(tmp_path):
    import threading

    manager, _ = _build_serve_manager()
    path = tmp_path / 'component.sglang_smg.log'
    path.write_text('existing\n')
    stopped = threading.Event()
    stopped.set()
    manager._persist_container_logs(
        'model-r3-smg-a1', str(path), stopped, resume=True, lineage='model-r3-smg-a1'
    )
    assert path.read_text() == 'existing\n'


def test_late_old_generation_cannot_touch_new_log_writers_or_metadata(tmp_path):
    from gpustack.schemas.models import DistributedServers, ModelInstanceWorkload
    from gpustack.worker.log_sources import restart_log_dir

    manager, _ = _build_serve_manager(worker_id=7)
    manager._serve_log_dir = str(tmp_path)

    def instance(restart, attempt):
        mi = new_model_instance(42, 'model', model_id=1, worker_id=7)
        mi.restart_count = restart
        mi.distributed_servers = DistributedServers(
            workloads=[
                ModelInstanceWorkload(
                    name=f'model-r{restart}-smg-a{attempt}',
                    worker_id=7,
                    state='running',
                    component=dict(
                        kind='sglang_smg',
                        api_port=8000,
                        metrics_port=9000,
                        attempt=attempt,
                    ),
                )
            ]
        )
        return mi

    current = instance(4, 0)
    main = MagicMock()
    main.is_alive.return_value = True
    smg = MagicMock()
    smg.is_alive.return_value = True
    p = _LogPersistence(threading.Event(), main, 4)
    p.component_writer = ('model-r4-smg-a0', smg, threading.Event())
    p.component_attempt = 0
    manager._log_persistence[42] = p
    manager._record_log_sources(current)
    metadata = restart_log_dir(tmp_path, 'model', 42, 4) / 'sources.json'
    before = metadata.read_bytes()
    old = instance(3, 5)
    manager._ensure_container_log_persistence(old)
    assert not p.component_writer[2].is_set()
    manager._sync_component_log_persistence(old, p)
    manager._record_log_sources(old)
    with patch.object(threading.Thread, 'start') as start:
        manager._start_container_log_persistence(old)
    start.assert_not_called()
    assert manager._log_persistence[42] is p
    assert not p.stop_event.is_set()
    assert not p.component_writer[2].is_set()
    main.join.assert_not_called()
    smg.join.assert_not_called()
    assert metadata.read_bytes() == before
    assert not restart_log_dir(tmp_path, 'model', 42, 3).exists()


def test_new_generation_adopts_its_own_engine_and_smg_log_writers(tmp_path):
    from gpustack.schemas.models import DistributedServers, ModelInstanceWorkload
    from gpustack.worker.log_sources import restart_log_dir

    manager, _ = _build_serve_manager(worker_id=7)
    manager._serve_log_dir = str(tmp_path)
    old_engine = MagicMock()
    old_engine.is_alive.return_value = True
    old = _LogPersistence(threading.Event(), old_engine, 3)
    manager._log_persistence[42] = old
    mi = new_model_instance(42, 'model', model_id=1, worker_id=7)
    mi.restart_count = 4
    mi.distributed_servers = DistributedServers(
        workloads=[
            ModelInstanceWorkload(
                name='model-r4-engine',
                worker_id=7,
                state='running',
                component=dict(kind='sglang_engine', api_port=8001, dp_size=1),
            ),
            ModelInstanceWorkload(
                name='model-r4-smg-a0',
                worker_id=7,
                state='running',
                component=dict(
                    kind='sglang_smg', api_port=8000, metrics_port=9000, attempt=0
                ),
            ),
        ]
    )
    with patch.object(threading.Thread, 'start') as start:
        manager._sync_component_log_persistence(mi, old)
        start.assert_not_called()
        assert not old.stop_event.is_set()
        assert old.component_writer is None
        manager._ensure_container_log_persistence(mi)
    current = manager._log_persistence[42]
    assert current is not old and current.restart_count == 4
    assert current.component_attempt == 0
    assert current.component_writer[0] == 'model-r4-smg-a0'
    assert old.stop_event.is_set()
    assert not current.stop_event.is_set()
    assert start.call_count == 3
    assert (restart_log_dir(tmp_path, 'model', 42, 4) / 'sources.json').exists()
    assert not restart_log_dir(tmp_path, 'model', 42, 3).exists()


@pytest.mark.parametrize('component', ['engine', 'smg'])
@pytest.mark.parametrize('running', [False, True])
def test_component_transient_failure_keeps_status_message_empty(
    component_health, component, running, caplog
):
    import requests

    s = component_health
    caplog.set_level('DEBUG', logger='gpustack.worker.serve_manager')
    if running:
        s.mi.state = ModelInstanceStateEnum.RUNNING
        for workload in s.mi.distributed_servers.workloads:
            workload.component.ready = True
    get = s.get.side_effect
    port = 41000 if component == 'engine' else 41002

    def fail(url, **kwargs):
        if f':{port}/' in url:
            raise requests.ConnectionError()
        return get(url, **kwargs)

    s.get.side_effect = fail
    s.sync()
    s.finish()
    s.sync()
    assert not s.mi.state_message
    assert 'connection failed' in caplog.text
    s.get.side_effect = get
    s.now += 11
    s.sync()
    s.finish()
    s.sync()
    assert all(w.component.ready for w in s.mi.distributed_servers.workloads)
    assert not s.mi.state_message


def test_component_health_waits_for_main_engine_manifest(component_health, caplog):
    state = component_health
    original = state.mi.distributed_servers.workloads
    state.mi.distributed_servers.workloads = [
        w
        for w in state.mi.distributed_servers.workloads
        if w.component.kind != 'sglang_engine' or w.component.api_port is None
    ]
    state.mi.distributed_servers.orchestration_mode = "managed"
    state.sync()
    assert not state.jobs
    state.get.assert_not_called()
    assert 'Cannot check managed rank health' not in caplog.text
    state.mi.distributed_servers.workloads = original
    state.mi.distributed_servers.orchestration_mode = (
        "managed" if state.mi.distributed_servers.workloads is not None else "legacy"
    )
    state.sync()
    assert len(state.jobs) == 2


def test_running_sglang_engine_component_health_allows_25s_and_honors_override(
    component_health, monkeypatch
):
    """Running sglang_engine component health probes grant at least 25s for
    SGLang's 20s /health budget + /server_info, and honor larger model overrides."""
    import requests
    from gpustack.worker import serve_manager

    s = component_health
    # Startup probes keep the fast 5s timeout before readiness is established.
    startup_targets = s.manager._component_health_targets(s.mi, s.model)
    by_kind_startup = {key[3]: val[2] for key, val in startup_targets.items()}
    assert by_kind_startup == {'sglang_engine': 5, 'sglang_smg': 5}

    # Transition to steady-state running workloads.
    s.mi.state = ModelInstanceStateEnum.RUNNING
    for workload in s.mi.distributed_servers.workloads:
        workload.component.ready = True

    running_targets = s.manager._component_health_targets(s.mi, s.model)
    by_kind_running = {key[3]: val[2] for key, val in running_targets.items()}
    assert by_kind_running == {'sglang_engine': 25, 'sglang_smg': 15}

    # Simulate /health taking 18s under prefill load (within SGLang's 20s budget)
    # followed by 1s for /server_info on a deterministic clock.
    clock = [100.0]
    monkeypatch.setattr(serve_manager.time, 'monotonic', lambda: clock[0])

    def timed_get(url, timeout=None, **kwargs):
        duration = 18.0 if url.endswith('/health') else 1.0
        if timeout is not None and duration > timeout:
            clock[0] += timeout
            raise requests.Timeout(f'timed out after {timeout}s')
        clock[0] += duration
        return SimpleNamespace(
            status_code=200,
            json=lambda: {'dp_size': 2},
            close=lambda: None,
        )

    monkeypatch.setattr(serve_manager.requests, 'get', timed_get)
    healthy, reason = serve_manager._probe_sglang_component_health(
        s.mi,
        'sglang_engine',
        2,
        'http://10.0.0.2:41000',
        by_kind_running['sglang_engine'],
    )
    assert (healthy, reason) == (True, '')

    # Larger per-model health check timeouts raise the running engine budget,
    # while smaller values never undercut the 25s SGLang floor.
    s.model.env = {'GPUSTACK_MODEL_INFERENCE_HEALTH_CHECK_TIMEOUT': '45'}
    override_targets = s.manager._component_health_targets(s.mi, s.model)
    assert {key[3]: val[2] for key, val in override_targets.items()}[
        'sglang_engine'
    ] == 45

    s.model.env = {'GPUSTACK_MODEL_INFERENCE_HEALTH_CHECK_TIMEOUT': '10'}
    floored_targets = s.manager._component_health_targets(s.mi, s.model)
    assert {key[3]: val[2] for key, val in floored_targets.items()}[
        'sglang_engine'
    ] == 25


@pytest.mark.parametrize(
    'kind', ['missing_mode', 'no_router', 'missing_custom_command']
)
def test_router_without_a_resolved_launch_keeps_the_generic_probe(monkeypatch, kind):
    from gpustack.schemas.models import DisaggregationSpec
    from gpustack.schemas.pd_modes import PDMode
    from gpustack.worker.serve_manager import is_inference_ready

    model = _group_model()
    model.backend = BackendEnum.CUSTOM
    if kind == 'missing_custom_command':
        model.disaggregation = DisaggregationSpec(mode='custom')
    else:
        monkeypatch.setattr(
            'gpustack.server.pd.mode_catalog.get_pd_mode',
            lambda name: None if kind == 'missing_mode' else PDMode(name='custom'),
        )
    router = _member(3, 'router')
    router.worker_ip, router.port = '10.0.0.3', 9000
    with patch('gpustack.worker.serve_manager.requests.post') as post:
        post.return_value = SimpleNamespace(status_code=200)
        assert is_inference_ready(router, model) is True
    post.assert_not_called()


@pytest.mark.parametrize("status, ready", [(503, False), (404, True), (200, True)])
@pytest.mark.parametrize(
    "family, categories, path, timeout",
    [
        (BackendEnum.VLLM, [CategoryEnum.LLM], None, 1),
        (BackendEnum.SGLANG, [CategoryEnum.LLM], None, 5),
        (BackendEnum.SGLANG, [CategoryEnum.IMAGE], None, 5),
        (BackendEnum.SGLANG, [CategoryEnum.IMAGE], "/ready", 1),
    ],
)
def test_independent_backend_readiness_uses_the_engine_route(
    status, ready, family, categories, path, timeout
):
    manager, clientset = _build_serve_manager()
    model = new_model(
        1,
        "model",
        backend="vendor-engine",
        categories=categories,
        huggingface_repo_id="test/model",
        backend_version="nightly",
    )
    clientset.models.get.return_value = model
    manager._inference_backend_manager.get_backend_by_name.return_value = (
        InferenceBackend(backend_name=model.backend, backend_family=family)
    )
    instance = new_model_instance(1, "model", 1, worker_id=1)
    instance.port = 8000
    instance.worker_ip = "10.0.0.1"

    projected = manager._get_model(instance)
    with patch("gpustack.worker.serve_manager.requests.get") as request:
        request.return_value.status_code = status
        expected = ready and not (path and status == 404)
        assert (
            is_ready(
                model.backend,
                instance,
                path,
                model=projected,
                backend_family=manager._get_engine_family(instance, projected),
            )
            is expected
        )
        request.assert_called_once_with(
            f"http://10.0.0.1:8000{path or '/health'}", timeout=timeout
        )
    manager._inference_backend_manager.get_backend_by_name.assert_called_once_with(
        model.backend, model.owner_principal_id
    )
    manager._inference_backend_manager.get_backend_by_name.return_value = None
    projected = manager._get_model(instance)
    assert is_ready(
        model.backend,
        instance,
        model=projected,
        backend_family=manager._get_engine_family(instance, projected),
    )


@pytest.mark.parametrize("has_revision_status", [False, True])
@pytest.mark.parametrize("role", [None, "prefill"])
def test_legacy_disaggregated_model_sends_merged_meta_unless_server_merges(
    has_revision_status,
    role,
):
    from gpustack.schemas.models import (
        DisaggregationSpec,
        ModelPublic,
        PDModeEnum,
        PDRevisionStatus,
        RoleSpec,
    )

    manager, clientset = _build_serve_manager()
    raw_model = new_model(
        1,
        "pd-legacy",
        huggingface_repo_id="example/model",
        backend=BackendEnum.VLLM,
        disaggregation=DisaggregationSpec(mode=PDModeEnum.VLLM_NIXL),
        roles=(
            [RoleSpec(name="prefill"), RoleSpec(name="decode")]
            if role is not None
            else None
        ),
        meta={"existing": "from-other-worker"},
    )
    mi = new_model_instance(
        1, "pd-legacy-1", 1, worker_id=1, state=ModelInstanceStateEnum.STARTING
    )
    mi.worker_ip = "10.0.0.1"
    mi.port = 8000
    mi.role = role
    base_payload = {
        **raw_model.model_dump(),
        "created_at": "2026-12-09T00:00:00Z",
        "updated_at": "2026-12-09T00:00:00Z",
    }
    # Watch-cached entries never populate pd_revision_status; only uncached
    # GET /v2/models/{id} does.
    cached_model = ModelPublic.model_validate(
        {**base_payload, "pd_revision_status": None}
    )
    fresh_model = ModelPublic.model_validate(
        {
            **base_payload,
            "pd_revision_status": (
                PDRevisionStatus(saved_revision=1) if has_revision_status else None
            ),
        }
    )
    clientset.model_instances.list.return_value = SimpleNamespace(items=[mi])
    clientset.models.get.side_effect = lambda id, use_cache=True: (
        cached_model if use_cache else fresh_model
    )

    with (
        patch(
            "gpustack.worker.serve_manager.get_workload",
            return_value=SimpleNamespace(state=WorkloadStatusStateEnum.RUNNING),
        ),
        patch.object(manager, "_is_provisioning", return_value=False),
        patch.object(manager, "_ensure_container_log_persistence"),
        patch.object(manager, "_get_health_check_path", return_value="/health"),
        patch.object(manager, "_report_model_instance"),
        patch(
            "gpustack.worker.serve_manager.get_meta_from_running_instance",
            return_value={"n_ctx": 4096},
        ),
        patch("gpustack.worker.serve_manager.requests.get") as get,
    ):
        get.return_value = SimpleNamespace(status_code=200)
        manager.sync_model_instances_state()

    expected = (
        {"n_ctx": 4096}
        if has_revision_status
        else {"existing": "from-other-worker", "n_ctx": 4096}
    )
    clientset.models.update.assert_called_once()
    assert clientset.models.update.call_args.kwargs["id"] == cached_model.id
    assert clientset.models.update.call_args.kwargs["model_update"].meta == expected
    # Exactly one uncached GET is performed and reused for the update
    # (no follow-up models.get call inside _update_model).
    uncached_gets = [
        c
        for c in clientset.models.get.call_args_list
        if c.kwargs.get("use_cache") is False
    ]
    assert len(uncached_gets) == 1
    assert clientset.models.get.call_args_list[-1].kwargs == {
        "id": cached_model.id,
        "use_cache": False,
    }


def test_motor_process_ready_bypasses_proxy_env():
    from gpustack.schemas.models import PortBand
    from gpustack.worker.serve_manager import _motor_process_ready

    instance = new_model_instance(1, "motor-router", 1, worker_id=1)
    instance.worker_ip = "10.0.0.9"
    instance.port = 8000
    instance.named_ports = {"management": PortBand(base=8081, count=1)}

    created = []

    class _FakeSession:
        def __init__(self):
            self.trust_env = True
            self.calls = []
            created.append(self)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url, timeout=None):
            self.calls.append((url, timeout, self.trust_env))
            return SimpleNamespace(status_code=200, json=lambda: {"ready": True})

    with patch("gpustack.worker.serve_manager.requests.Session", _FakeSession):
        assert _motor_process_ready(instance, timeout=3) is True

    assert len(created) == 1
    assert created[0].trust_env is False
    assert created[0].calls == [("http://10.0.0.9:8081/readiness", 3, False)]


def test_sleep_fences_the_local_endpoint_and_probe_until_wake(monkeypatch):
    import threading
    from gpustack.schemas.autoscaling import (
        ModelInstanceLifecycleRequest,
        ModelInstanceLifecycleResult,
    )
    from tests.utils.model import new_model_instance

    replica = new_model_instance(7, "model-7", 1, worker_id=1)
    replica.state = ModelInstanceStateEnum.RUNNING
    replica.port, replica.ports = 9900, [9900]
    manager = object.__new__(ServeManager)
    manager._worker_id_getter = lambda: 1
    manager._model_instance_start_lock = threading.Lock()
    manager._model_lifecycle_locks = {}
    manager._provisioning_processes = {}
    manager._model_instance_by_instance_id = {replica.id: replica}
    client = SimpleNamespace(
        model_instances=SimpleNamespace(get_cached=lambda _: replica)
    )
    manager._clientset_getter = lambda: client

    assert manager.get_instance_endpoint_by_model_instance_id(replica.id) is not None

    def change(observed, action):
        assert observed is replica
        assert manager.get_instance_endpoint_by_model_instance_id(replica.id) is None
        assert manager.is_instance_asleep(replica.id, replica.model_id)
        assert manager._record_running_probe_result(replica, False) == 0
        return ModelInstanceLifecycleResult(
            outcome="asleep" if action.action == "SLEEP" else "awake"
        )

    monkeypatch.setattr(manager, "_change_sleep", change)
    manager.change_sleep(replica, ModelInstanceLifecycleRequest(action="SLEEP"))
    assert manager.get_instance_endpoint_by_model_instance_id(replica.id) is None
    manager.change_sleep(replica, ModelInstanceLifecycleRequest(action="WAKE"))
    assert manager.get_instance_endpoint_by_model_instance_id(replica.id) is not None
