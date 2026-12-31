import logging
import re
from typing import Callable, Dict, List, NamedTuple, Optional
from gpustack_runtime.deployer import (
    WorkloadStatus,
    list_workloads,
    delete_workload,
)

from gpustack import envs
from gpustack.client.generated_clientset import ClientSet
from gpustack.config.config import Config
from gpustack.utils import network
from gpustack.utils.datetimex import parse_iso8601_to_utc
from gpustack.schemas.benchmark import BenchmarkStateEnum
from gpustack.schemas.models import ModelInstance
from gpustack.utils.uuid import get_legacy_uuid
from gpustack.utils.runtime import is_benchmark_workload, is_cache_service_workload
from gpustack.utils.model_instance_workers import get_model_instance_workloads

logger = logging.getLogger(__name__)

POOL_REPLICA_LABEL = "gpustack.ai/pool-replica"
"""On the engine container of a replica that has its GPU from a resource pool:
which Worker started it, and for which replica."""

_LABEL_VALUE = re.compile(r"[A-Za-z0-9]([A-Za-z0-9_.-]{0,61}[A-Za-z0-9])?")
"""What Kubernetes takes as the value of a label. It refuses a Pod with another."""

_TERMINAL_BENCHMARK_STATES = frozenset(
    {
        BenchmarkStateEnum.COMPLETED,
        BenchmarkStateEnum.STOPPED,
        BenchmarkStateEnum.ERROR,
    }
)


def pool_replica_labels(instance: ModelInstance, config: Config) -> Dict[str, str]:
    """What tells the container of a pool replica from any other one.

    The Worker is named by the uuid that it keeps from its registration. The
    Server leaves that uuid out of the Worker records it answers with. A model
    starts without the mark if the uuid cannot be used.
    """
    claim = getattr(instance, "computed_resource_claim", None)
    if claim is None or not claim.gpu_uuids:
        return {}
    try:
        worker_uuid = get_legacy_uuid(config.data_dir)
        problem = None if worker_uuid else "is not known"
    except (OSError, UnicodeError) as e:
        worker_uuid, problem = None, f"cannot be read: {e}"
    mark = f"{worker_uuid}.{instance.id}"
    if problem is None and not _LABEL_VALUE.fullmatch(mark):
        problem = "does not fit into a label"
    if problem is not None:
        logger.warning(
            f"The container of pool replica {instance.name} is not marked, and may "
            f"outlive its replica for minutes. The uuid of this worker {problem}"
        )
        return {}
    return {POOL_REPLICA_LABEL: mark}


def _pool_replica_id(workload: WorkloadStatus, worker_uuid: str) -> Optional[int]:
    """The replica a container was started for by this very Worker, if it says so."""
    label = (getattr(workload, "labels", None) or {}).get(POOL_REPLICA_LABEL, "")
    owner, _, number = label.rpartition(".")
    if not worker_uuid or owner != worker_uuid or not number.isdecimal():
        return None
    return int(number)


class DepartedContainers(NamedTuple):
    """Containers of pool replicas that are gone, which may still hold their GPU."""

    told: List[str]
    """Those that were told to go. In Kubernetes they still take their grace period."""
    left: List[str]
    """Those that could not be removed, or that the Server could not be asked about."""


class WorkloadCleaner:
    @property
    def _worker_id(self) -> int:
        return self._worker_id_getter()

    @property
    def _clientset(self) -> ClientSet:
        return self._clientset_getter()

    _clientset_getter: Callable[[], ClientSet]
    _worker_id_getter: Callable[[], int]

    def __init__(
        self,
        worker_id_getter: Callable[[], int],
        clientset_getter: Callable[[], ClientSet],
        worker_uuid_getter: Callable[[], str] = lambda: "",
        is_tracked: Callable[[int], bool] = lambda instance_id: False,
    ):
        """
        Args:
            worker_uuid_getter: What this Worker marks its pool replicas with.
            is_tracked: Whether the replica of an id is still looked after here,
                so that its container is stopped along with it.
        """
        self._worker_id_getter = worker_id_getter
        self._clientset_getter = clientset_getter
        self._worker_uuid_getter = worker_uuid_getter
        self._is_tracked = is_tracked

    def _current_model_instance_names(self, workloads: List[WorkloadStatus]) -> set:
        if not any(
            not is_benchmark_workload(w) and not is_cache_service_workload(w)
            for w in workloads
        ):
            return set()

        names = set()
        model_instances_page = self._clientset.model_instances.list(
            params={"assigned_worker_id": self._worker_id, "page": -1},
            use_cache=False,
        )
        for model_instance in model_instances_page.items or []:
            managed = get_model_instance_workloads(model_instance, self._worker_id)
            if managed is not None:
                names.update(item.name for item in managed)
                continue
            deployment_metadata = model_instance.get_deployment_metadata(
                self._worker_id,
            )
            if deployment_metadata:
                names.add(deployment_metadata.name)
        return names

    def _live_benchmark_names(self, workloads: List[WorkloadStatus]) -> set:
        """Names of benchmarks whose row is still non-terminal.

        Deliberately *not* "every benchmark name": a workload whose row already
        reached COMPLETED/ERROR/STOPPED is garbage and should be swept, while a
        workload whose row is PENDING/QUEUED/RUNNING is a live run and must be
        left alone no matter what the container's momentary state says.

        `page=-1` for the same reason `_current_cache_service_instance_names`
        uses it: a truncated page would make live runs look orphaned.
        """
        if not any(is_benchmark_workload(w) for w in workloads):
            return set()

        names = set()
        benchmarks_page = self._clientset.benchmarks.list(
            params={"worker_id": self._worker_id, "page": -1}
        )
        for benchmark in benchmarks_page.items or []:
            if benchmark.state in _TERMINAL_BENCHMARK_STATES:
                continue
            deployment_metadata = benchmark.get_deployment_metadata()
            if deployment_metadata:
                names.add(deployment_metadata.name)
        return names

    def _current_cache_service_instance_names(
        self, workloads: List[WorkloadStatus]
    ) -> set:
        if not any(is_cache_service_workload(w) for w in workloads):
            return set()

        names = set()
        instances_page = self._clientset.cache_service_instances.list(
            # page=-1 disables pagination: a truncated page would make the
            # cleaner treat live instances as orphans and delete their
            # running cache servers.
            params={"worker_id": self._worker_id, "page": -1}
        )
        for instance in instances_page.items or []:
            deployment_metadata = instance.get_deployment_metadata()
            if deployment_metadata:
                names.add(deployment_metadata.name)
        return names

    def cleanup_departed_pool_replicas(self) -> DepartedContainers:
        """Remove the containers of pool replicas that the Server has no more here.

        The Server gives up a replica whose Worker it cannot reach. When that
        Worker is back, the container still holds the GPU the next deployment of
        the pool waits for. A replica is assigned to this Worker before its
        container exists, so one that is missing from a list read after the
        container was seen is gone or belongs to another Worker by now, however
        young the container is.
        """
        worker_uuid = self._worker_uuid_getter()
        found = {}
        for workload in list_workloads() or []:
            instance_id = _pool_replica_id(workload, worker_uuid)
            if instance_id is not None and not self._is_tracked(instance_id):
                found[workload.name] = instance_id
        if not found:
            return DepartedContainers([], [])
        # The cache is cheap to ask, but may be about to be filled again. Only
        # what the Server itself says allows a container to be removed.
        try:
            known = self._clientset.model_instances.list().items or []
        except Exception as e:
            logger.warning(
                "Cannot ask the Server about pool replicas yet: %s", type(e).__name__
            )
            return DepartedContainers([], list(found))
        present = {instance.id for instance in known}
        told, left = [], []
        for name, instance_id in found.items():
            if instance_id in present:
                continue
            # Asked for each container: the removal of the one before may take long
            # enough for this replica to be assigned here again.
            departed = self._has_departed(instance_id)
            if departed is None:
                left.append(name)
            if not departed:
                continue
            try:
                delete_workload(name)
            except Exception as e:
                logger.warning("Cannot remove pool workload %s yet: %s", name, e)
                left.append(name)
                continue
            told.append(name)
            logger.info(
                "Deleted workload %s: its pool replica %s is gone.", name, instance_id
            )
        return DepartedContainers(told, left)

    def _has_departed(self, instance_id: int) -> Optional[bool]:
        """Whether the Server says right now that a replica is not on this Worker.

        None if it cannot be asked.
        """
        try:
            page = self._clientset.model_instances.list(
                params={"assigned_worker_id": self._worker_id, "page": -1},
                use_cache=False,
            )
        except Exception as e:
            logger.warning(f"Cannot check pool replica {instance_id} yet: {e}")
            return None
        assigned = {instance.id for instance in page.items or []}
        return instance_id not in assigned and not self._is_tracked(instance_id)

    def cleanup_orphan_workloads(self):
        workloads = list_workloads()
        if not workloads:
            return

        current_instance_names = self._current_model_instance_names(workloads)
        current_cache_service_names = self._current_cache_service_instance_names(
            workloads
        )

        # Fail closed on the benchmark list. A worker can reach the server over
        # a lossy link, and a failed read must not surface as "no benchmarks
        # exist" -- every benchmark workload past the 300 s grace period would
        # then look orphaned, and deleting a live run mid-flight loses its last
        # stage and wedges the worker's benchmark queue, because the deletion
        # bypasses the manager's teardown.
        try:
            live_benchmark_names = self._live_benchmark_names(workloads)
        except Exception as e:
            logger.warning(
                f"Skipping benchmark orphan cleanup this round; "
                f"could not read the benchmark list: {e}"
            )
            live_benchmark_names = None

        for w in workloads:
            create_at = parse_iso8601_to_utc(w.created_at)
            should_clean_orphan = False
            if is_benchmark_workload(w):
                if live_benchmark_names is None:
                    continue
                should_clean_orphan, _ = network.is_offline(
                    create_at,
                    envs.WORKER_ORPHAN_BENCHMARK_WORKLOAD_CLEANUP_GRACE_PERIOD,
                )
                # Past the grace period and no live row owns it. The row's state
                # is the authority, not the container's: a long multi-stage run
                # can read FAILED/INACTIVE between stages, and deleting on that
                # alone killed runs that were still producing results.
                if should_clean_orphan and w.name not in live_benchmark_names:
                    delete_workload(w.name)
                    logger.info(
                        f"Deleted orphan benchmark workload {w.name}, "
                        f"created at {w.created_at}."
                    )
            elif is_cache_service_workload(w):
                should_clean_orphan, _ = network.is_offline(
                    create_at, envs.WORKER_ORPHAN_WORKLOAD_CLEANUP_GRACE_PERIOD
                )
                if w.name not in current_cache_service_names and should_clean_orphan:
                    delete_workload(w.name)
                    logger.info(
                        f"Deleted orphan cache service workload {w.name}, "
                        f"created at {w.created_at}."
                    )
            else:
                should_clean_orphan, _ = network.is_offline(
                    create_at, envs.WORKER_ORPHAN_WORKLOAD_CLEANUP_GRACE_PERIOD
                )
                if w.name not in current_instance_names and should_clean_orphan:
                    delete_workload(w.name)
                    logger.info(
                        f"Deleted orphan workload {w.name}, created at {w.created_at}."
                    )
