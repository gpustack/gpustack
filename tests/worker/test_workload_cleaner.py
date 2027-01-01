from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import pytest

from gpustack.schemas.benchmark import BenchmarkStateEnum

from gpustack.schemas.cache_services import CacheServiceInstance
from gpustack.schemas.models import (
    ComputedResourceClaim,
    DistributedServers,
    ModelInstanceSubordinateWorker,
    ModelInstanceWorkload,
)
from gpustack.utils.uuid import set_legacy_uuid
from tests.utils.model import new_model_instance, new_model_instance_workload
from gpustack.worker.workload_cleaner import WorkloadCleaner, pool_replica_labels
from gpustack_runtime.deployer import WorkloadStatusStateEnum
from gpustack_runtime.deployer.__types__ import validate_label_value


def _build_cleaner(worker_id: int = 1):
    clientset = MagicMock()
    clientset.model_instances.list.return_value = SimpleNamespace(items=[])
    clientset.benchmarks.list.return_value = SimpleNamespace(items=[])
    clientset.cache_service_instances.list.return_value = SimpleNamespace(items=[])
    cleaner = WorkloadCleaner(lambda: worker_id, lambda: clientset)
    return cleaner, clientset


def _cache_workload(name: str):
    return SimpleNamespace(
        name=name,
        labels={"type": "cache-service"},
        # Far past the orphan grace period.
        created_at="2020-01-01T00:00:00Z",
        state=WorkloadStatusStateEnum.RUNNING,
    )


@pytest.mark.parametrize("index", [0, 9, 99, 100])
def test_cleanup_preserves_existing_follower_at_name_length_limit(index):
    cleaner, client = _build_cleaner(worker_id=index + 2)
    suffix = f"-f{index}"
    instance_name = "m" * (63 - len(suffix) - 6) + "-abc12"
    instance = new_model_instance(7, instance_name, 1, worker_id=1)
    instance.distributed_servers = DistributedServers(
        subordinate_workers=[
            ModelInstanceSubordinateWorker(worker_id=i + 2) for i in range(index + 1)
        ]
    )
    client.model_instances.list.return_value = SimpleNamespace(items=[instance])
    workload = SimpleNamespace(
        name=instance_name + suffix,
        labels={},
        created_at="2020-01-01T00:00:00Z",
    )
    with (
        patch(
            "gpustack.worker.workload_cleaner.list_workloads", return_value=[workload]
        ),
        patch("gpustack.worker.workload_cleaner.delete_workload") as delete,
    ):
        cleaner.cleanup_orphan_workloads()
    delete.assert_not_called()


@pytest.mark.parametrize("worker_id", [1, 2])
def test_cleanup_preserves_every_registered_local_managed_workload(worker_id):
    cleaner, client = _build_cleaner(worker_id)
    instance = new_model_instance(7, "model", 1, worker_id=1)
    instance.distributed_servers = DistributedServers(
        workloads=[
            ModelInstanceWorkload.model_validate(
                new_model_instance_workload(worker_id=1)
            ),
            ModelInstanceWorkload.model_validate(
                new_model_instance_workload(worker_id=2, node_rank=1)
            ),
        ]
    )
    client.model_instances.list.return_value = SimpleNamespace(items=[instance])
    name = f"instance-worker-{worker_id}"
    workload = SimpleNamespace(name=name, labels={}, created_at="2020-01-01T00:00:00Z")
    with (
        patch(
            "gpustack.worker.workload_cleaner.list_workloads", return_value=[workload]
        ),
        patch("gpustack.worker.workload_cleaner.delete_workload") as delete,
    ):
        cleaner.cleanup_orphan_workloads()
    delete.assert_not_called()
    client.model_instances.list.assert_called_once_with(
        params={"assigned_worker_id": worker_id, "page": -1}, use_cache=False
    )


@pytest.mark.parametrize('worker_id', [1, 2])
def test_reconnected_worker_removes_retired_tasks_and_preserves_replacements(worker_id):
    cleaner, client = _build_cleaner(worker_id)
    replacement = new_model_instance(8, 'replacement', 1, worker_id=worker_id)
    current_name = f'replacement-worker-{worker_id}'
    replacement.distributed_servers = DistributedServers(
        workloads=[new_model_instance_workload(worker_id=worker_id, name=current_name)]
    )
    client.model_instances.list.return_value = SimpleNamespace(items=[replacement])
    retired_name = f'retired-worker-{worker_id}'
    workloads = [
        SimpleNamespace(name=name, labels={}, created_at='2020-01-01T00:00:00Z')
        for name in (retired_name, current_name)
    ]
    with (
        patch(
            'gpustack.worker.workload_cleaner.list_workloads', return_value=workloads
        ),
        patch('gpustack.worker.workload_cleaner.delete_workload') as delete,
    ):
        cleaner.cleanup_orphan_workloads()
    delete.assert_called_once_with(retired_name)
    client.model_instances.list.assert_called_once_with(
        params={'assigned_worker_id': worker_id, 'page': -1}, use_cache=False
    )


def test_empty_managed_manifest_does_not_protect_a_legacy_workload_name():
    cleaner, client = _build_cleaner()
    instance = new_model_instance(7, "model", 1, worker_id=1)
    instance.distributed_servers = DistributedServers(workloads=[])
    client.model_instances.list.return_value = SimpleNamespace(items=[instance])
    workload = SimpleNamespace(
        name="model", labels={}, created_at="2020-01-01T00:00:00Z"
    )
    with (
        patch(
            "gpustack.worker.workload_cleaner.list_workloads", return_value=[workload]
        ),
        patch("gpustack.worker.workload_cleaner.delete_workload") as delete,
    ):
        cleaner.cleanup_orphan_workloads()
    delete.assert_called_once_with("model")


def test_cleanup_keeps_workloads_of_this_workers_instances():
    """The live set of cache-service workload names comes from this
    worker's instance rows; only workloads outside it are orphans."""
    cleaner, clientset = _build_cleaner(worker_id=1)
    instance = CacheServiceInstance(
        id=11, name="svc-a1b2c", cache_service_id=5, worker_id=1, cluster_id=1
    )
    clientset.cache_service_instances.list.return_value = SimpleNamespace(
        items=[instance]
    )

    workloads = [
        _cache_workload(instance.name),
        _cache_workload("cache-svc-5-i99"),
    ]
    with (
        patch(
            "gpustack.worker.workload_cleaner.list_workloads",
            return_value=workloads,
        ),
        patch("gpustack.worker.workload_cleaner.delete_workload") as delete,
    ):
        cleaner.cleanup_orphan_workloads()

    assert clientset.cache_service_instances.list.call_args[1]["params"] == {
        "worker_id": 1,
        "page": -1,
    }
    delete.assert_called_once_with("cache-svc-5-i99")


def test_cleanup_spares_recent_cache_service_workloads():
    """An unmatched cache-service workload inside the grace period is left
    alone: its instance row may simply not have landed yet."""
    cleaner, _ = _build_cleaner(worker_id=1)

    workload = _cache_workload("cache-svc-5-i99")
    with (
        patch(
            "gpustack.worker.workload_cleaner.list_workloads",
            return_value=[workload],
        ),
        patch(
            "gpustack.worker.workload_cleaner.network.is_offline",
            return_value=(False, None),
        ),
        patch("gpustack.worker.workload_cleaner.delete_workload") as delete,
    ):
        cleaner.cleanup_orphan_workloads()

    delete.assert_not_called()


@pytest.mark.parametrize(
    "kinds",
    [
        [],
        ["model"],
        ["benchmark"],
        ["cache-service"],
        ["model", "benchmark", "cache-service"],
    ],
)
def test_cleanup_only_lists_resources_for_local_workload_types(kinds):
    cleaner, clientset = _build_cleaner()
    workloads = []
    for kind in kinds:
        workload = _cache_workload(kind)
        workload.labels = {"type": kind}
        workloads.append(workload)
    with (
        patch(
            "gpustack.worker.workload_cleaner.list_workloads", return_value=workloads
        ),
        patch("gpustack.worker.workload_cleaner.delete_workload") as delete,
    ):
        cleaner.cleanup_orphan_workloads()

    for kind, resource in (
        ("model", "model_instances"),
        ("benchmark", "benchmarks"),
        ("cache-service", "cache_service_instances"),
    ):
        listing = getattr(clientset, resource).list
        assert listing.call_count == int(kind in kinds)
    assert delete.call_args_list == [call(kind) for kind in kinds]
    if "benchmark" in kinds:
        clientset.benchmarks.list.assert_called_once_with(
            params={"worker_id": 1, "page": -1}
        )
    if "cache-service" in kinds:
        clientset.cache_service_instances.list.assert_called_once_with(
            params={"worker_id": 1, "page": -1}
        )


@pytest.mark.parametrize("fail_read", [False, True])
def test_cleanup_preserves_live_benchmarks_and_failed_reads(fail_read):
    cleaner, clientset = _build_cleaner()
    workload = _cache_workload("live-benchmark")
    workload.labels = {"type": "benchmark"}
    if fail_read:
        clientset.benchmarks.list.side_effect = RuntimeError("unavailable")
    else:
        clientset.benchmarks.list.return_value = SimpleNamespace(
            items=[
                SimpleNamespace(
                    state=BenchmarkStateEnum.RUNNING,
                    get_deployment_metadata=lambda: SimpleNamespace(name=workload.name),
                )
            ]
        )
    with (
        patch(
            "gpustack.worker.workload_cleaner.list_workloads", return_value=[workload]
        ),
        patch("gpustack.worker.workload_cleaner.delete_workload") as delete,
    ):
        cleaner.cleanup_orphan_workloads()
    delete.assert_not_called()


# --- pool replicas the Server gave up ---

POOL_WORKER = "0f6b1c52-7a0e-4f5e-9d55-6a1f0e3a7c11"


def _pool_workload(instance_id, worker_uuid=POOL_WORKER, name=None):
    """A container that was started a moment ago, as its replica had it made."""
    return SimpleNamespace(
        name=name or f"pooled-{instance_id}",
        labels={"gpustack.ai/pool-replica": f"{worker_uuid}.{instance_id}"},
        created_at=datetime.now(timezone.utc).isoformat(),
    )


def _clean_pool(workloads, answers, tracked=(), delete=None):
    """One pass. ``answers`` are the replica ids of each list the Server gives."""
    clientset = MagicMock()
    clientset.model_instances.list.side_effect = [
        (
            answer
            if isinstance(answer, Exception)
            else SimpleNamespace(items=[SimpleNamespace(id=id) for id in answer])
        )
        for answer in answers
    ]
    cleaner = WorkloadCleaner(
        lambda: 1, lambda: clientset, lambda: POOL_WORKER, lambda id: id in tracked
    )
    module = "gpustack.worker.workload_cleaner"
    with (
        patch(f"{module}.list_workloads", return_value=workloads),
        patch(f"{module}.delete_workload", side_effect=delete) as deleted,
    ):
        result = cleaner.cleanup_departed_pool_replicas()
    return [c.args[0] for c in deleted.call_args_list], clientset, result


def test_the_container_of_a_departed_pool_replica_goes_however_young_it_is():
    removed, clientset, _ = _clean_pool(
        [_pool_workload(7), _pool_workload(8)], [[8], [8]]
    )
    assert removed == ["pooled-7"]
    # Not only the cache said so.
    assert clientset.model_instances.list.call_args == call(
        params={"assigned_worker_id": 1, "page": -1}, use_cache=False
    )


@pytest.mark.parametrize(
    "workload, answers, tracked",
    [
        (_pool_workload(7), [[7]], ()),
        (_pool_workload(7), [[], [7]], ()),
        (_pool_workload(7), [[], ConnectionError()], ()),
        (_pool_workload(7), [[], []], (7,)),
        (_pool_workload(7, worker_uuid="another-worker"), [[], []], ()),
        (_pool_workload(7, worker_uuid=""), [[], []], ()),
        (SimpleNamespace(name="other", labels=None, created_at=""), [[], []], ()),
        (_cache_workload("cache"), [[], []], ()),
    ],
    ids=[
        "live",
        "live though missing from the cache",
        "server cannot be asked",
        "being stopped here",
        "another worker's",
        "no worker known",
        "not from a pool",
        "cache service",
    ],
)
def test_no_other_container_is_taken_for_a_departed_pool_replica(
    workload, answers, tracked
):
    assert _clean_pool([workload], answers, tracked)[0] == []


@pytest.mark.parametrize("answers", [[ConnectionError()], [[], ConnectionError()]])
def test_unreachable_server_leaves_pool_containers_in_the_cleanup_result(answers):
    removed, _, result = _clean_pool([_pool_workload(7)], answers)

    assert removed == result.told == []
    assert result.left == ["pooled-7"]


def test_a_pool_container_that_cannot_be_removed_does_not_keep_the_others():
    removed, _, _ = _clean_pool(
        [_pool_workload(7), _pool_workload(8)],
        [[], [], []],
        delete=[RuntimeError("busy"), None],
    )
    assert removed == ["pooled-7", "pooled-8"]


def test_a_replica_that_returns_during_the_removal_of_another_keeps_its_container():
    removed, _, _ = _clean_pool([_pool_workload(7), _pool_workload(8)], [[], [], [8]])
    assert removed == ["pooled-7"]


def test_a_replica_that_starts_here_again_keeps_its_container():
    tracked = set()

    def start_the_other(_name):
        tracked.add(8)

    removed, _, _ = _clean_pool(
        [_pool_workload(7), _pool_workload(8)],
        [[], [], []],
        tracked,
        delete=start_the_other,
    )
    assert removed == ["pooled-7"]


def test_only_replicas_of_a_pool_are_marked(tmp_path):
    set_legacy_uuid(str(tmp_path), POOL_WORKER)
    config = SimpleNamespace(data_dir=str(tmp_path))
    instance = new_model_instance(7, "model", 1, worker_id=1)
    assert pool_replica_labels(instance, config) == {}
    instance.computed_resource_claim = ComputedResourceClaim(ram=0, vram={0: 1})
    assert pool_replica_labels(instance, config) == {}


def _pool_labels(tmp_path):
    instance = new_model_instance(7, "pooled", 1, worker_id=1)
    instance.computed_resource_claim = ComputedResourceClaim(
        ram=0, vram={0: 1}, gpu_uuids={0: "GPU-a"}
    )
    return pool_replica_labels(instance, SimpleNamespace(data_dir=str(tmp_path)))


@pytest.mark.parametrize(
    "content",
    [
        None,
        b"",
        b"\xff\xfe\x00",
        b"two words",
        b"two\nlines",
        b"../etc",
        b"-dash",
        "\u0661\u0662".encode(),
        b"a" * 62,
    ],
    ids=[
        "no file",
        "empty",
        "not text",
        "blank inside",
        "line break inside",
        "slash",
        "leading dash",
        "digits of another script",
        "one character too long",
    ],
)
def test_a_model_starts_unmarked_if_the_uuid_of_the_worker_is_unusable(
    tmp_path, caplog, content
):
    if content is not None:
        (tmp_path / "worker_uuid").write_bytes(content)
    assert _pool_labels(tmp_path) == {}
    assert "pooled is not marked" in caplog.text


@pytest.mark.parametrize("error", [PermissionError("denied"), OSError(5, "I/O error")])
def test_a_model_starts_unmarked_if_the_uuid_cannot_be_read(tmp_path, caplog, error):
    with patch("gpustack.worker.workload_cleaner.get_legacy_uuid", side_effect=error):
        assert _pool_labels(tmp_path) == {}
    assert "pooled is not marked" in caplog.text


@pytest.mark.parametrize("uuid", [POOL_WORKER, "a" * 61])
def test_a_usable_uuid_is_taken_as_it_is(tmp_path, uuid):
    set_legacy_uuid(str(tmp_path), f"{uuid}\n")
    labels = _pool_labels(tmp_path)
    assert labels == {"gpustack.ai/pool-replica": f"{uuid}.7"}
    # The runtime checks it once more when it creates the container.
    validate_label_value(labels["gpustack.ai/pool-replica"])
